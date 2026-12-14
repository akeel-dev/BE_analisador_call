"""Etapa 4: avaliar a transcrição contra a rubrica.

Três avaliadores (variável AVALIADOR):
- claude_cli: Claude pelo Claude Code instalado e logado nesta máquina (`claude -p`).
- openrouter: LLM via OpenRouter.
  Os dois LLMs recebem a rubrica, os casos revisados parecidos e a transcrição com os sinais de voz.
- demo: regras simples por palavra-chave, sem LLM. Existe só para testar o fluxo inteiro sem chave de API;
  não serve para avaliar calls reais.

Os dois devolvem desvios com o TRECHO citado. O minuto é calculado depois, na verificação.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import httpx

from ..config import config
from .texto import normalizar, transcricao_para_prompt

GRAVIDADES = ("baixa", "media", "alta")


@dataclass
class DesvioBruto:
    etapa: str
    tipo: str
    gravidade: str
    trecho: str
    problema: str
    esperado: str
    confianca: float = 0.5


@dataclass
class ResultadoAvaliacao:
    modelo: str
    falante_aluno: str | None
    desvios: list[DesvioBruto]
    notas_etapas: list[dict] = field(default_factory=list)
    resumo: str = ""


class ErroAvaliacao(RuntimeError):
    pass


def avaliar(
    segmentos: list[dict],
    rubrica: str,
    etapas: list[str],
    exemplos: str,
    contexto_aluno: str | None = None,
) -> ResultadoAvaliacao:
    if config.avaliador in ("claude_cli", "openrouter"):
        return _avaliar_llm(segmentos, rubrica, etapas, exemplos, contexto_aluno)
    if config.avaliador == "demo":
        return _avaliar_demo(segmentos, etapas)
    raise ErroAvaliacao(f"AVALIADOR desconhecido: {config.avaliador}")


# ---------------------------------------------------------------- OpenRouter

INSTRUCOES = """Você é um avaliador de calls de vendas. Avalie a call de um ALUNO que está aprendendo a vender o próprio negócio.
Compare o que o aluno fez com a RUBRICA (o framework ensinado pelos mentores) e liste cada momento em que ele fugiu do framework.

Regras:
1. Use somente as etapas que existem na rubrica, com o nome exatamente igual.
2. Cada desvio precisa do campo "trecho": uma CÓPIA EXATA, palavra por palavra, de 6 a 25 palavras da transcrição, do momento em que o desvio acontece. Não corrija, não resuma, não junte falas diferentes. Se o desvio é uma ausência (o aluno deixou de fazer algo), cite a fala em que ele seguiu adiante sem fazer.
3. Não informe minutos: o sistema localiza o trecho sozinho.
4. Um desvio por momento. Não repita o mesmo desvio em vários trechos parecidos; cite o primeiro.
5. Os CASOS REVISADOS são decisões dos mentores. Siga o critério deles: se um caso diz que algo NÃO é desvio, não aponte situações parecidas; se diz que a IA deixou passar algo, procure situações parecidas.
6. "gravidade" é "baixa", "media" ou "alta", conforme a rubrica. "confianca" vai de 0 a 1.
7. Escreva "problema" e "esperado" em português, em uma frase cada, falando diretamente do que o aluno fez.
8. O aluno é sempre o vendedor ou consultor; o cliente é quem compra o serviço ou é entrevistado.
9. Algumas falas terminam com sinais medidos no áudio, entre chaves: {voz: ...}. Use-os junto com as palavras para avaliar a forma de falar e a emoção (pressa, hesitação, insegurança, monotonia, interrupções). O "trecho" cita só o que foi falado, nunca o conteúdo entre chaves. Compare com a média do próprio aluno, não com um padrão absoluto.

Responda SOMENTE com um JSON neste formato:
{
  "falante_aluno": "<rótulo do falante que é o aluno, como aparece na transcrição>",
  "desvios": [
    {"etapa": "...", "tipo": "<rótulo curto em snake_case>", "gravidade": "alta", "trecho": "...", "problema": "...", "esperado": "...", "confianca": 0.8}
  ],
  "notas_etapas": [{"etapa": "...", "nota": 0, "comentario": "..."}],
  "resumo": "<2 ou 3 frases sobre a call>"
}
"notas_etapas" traz uma nota de 0 a 10 para cada etapa da rubrica."""


def montar_prompt(segmentos: list[dict], rubrica: str, exemplos: str, contexto_aluno: str | None) -> str:
    partes = [
        "## RUBRICA\n\n" + rubrica.strip(),
        "## CASOS REVISADOS PELOS MENTORES\n\n" + exemplos.strip(),
    ]
    if contexto_aluno:
        partes.append("## CONTEXTO DO ALUNO\n\n" + contexto_aluno.strip())
    partes.append("## TRANSCRIÇÃO\n\n" + transcricao_para_prompt(segmentos))
    return "\n\n".join(partes)


def _chamar_openrouter(mensagens: list[dict]) -> str:
    if not config.openrouter_api_key:
        raise ErroAvaliacao("AVALIADOR=openrouter exige OPENROUTER_API_KEY.")
    corpo: dict = {
        "model": config.openrouter_modelo,
        "messages": mensagens,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    if config.openrouter_sem_retencao:
        # Só usa provedores que não guardam nem treinam com os dados enviados.
        corpo["provider"] = {"data_collection": "deny"}
    resposta = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {config.openrouter_api_key}",
            "X-Title": "Call Review",
        },
        json=corpo,
        timeout=300,
    )
    if resposta.status_code >= 400:
        raise ErroAvaliacao(f"OpenRouter respondeu {resposta.status_code}: {resposta.text[:500]}")
    return resposta.json()["choices"][0]["message"]["content"]


def _chamar_claude_cli(mensagens: list[dict]) -> str:
    """Chama o Claude Code instalado nesta máquina (`claude -p`), sem ferramentas e sem salvar sessão."""
    sistema, conversa = mensagens[0]["content"], mensagens[1:]
    if len(conversa) == 1:
        texto = conversa[0]["content"]
    else:
        texto = "\n\n".join(
            f"### {'SUA RESPOSTA ANTERIOR' if m['role'] == 'assistant' else 'PEDIDO'}\n\n{m['content']}"
            for m in conversa
        )
    comando = [
        "claude", "-p", "--model", config.claude_modelo, "--output-format", "json", "--tools", "",
        "--no-session-persistence", "--setting-sources", "", "--system-prompt", sistema,
    ]
    try:
        processo = subprocess.run(
            comando, input=texto, capture_output=True, text=True, timeout=900, cwd=tempfile.gettempdir()
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as erro:
        raise ErroAvaliacao(f"Claude CLI falhou: {erro}") from erro
    try:
        saida = json.loads(processo.stdout)
    except json.JSONDecodeError as erro:
        detalhe = (processo.stderr or processo.stdout)[:500]
        raise ErroAvaliacao(f"Claude CLI saiu com código {processo.returncode}: {detalhe}") from erro
    if saida.get("is_error") or "result" not in saida:
        raise ErroAvaliacao(f"Claude CLI devolveu erro: {str(saida.get('result'))[:500]}")
    return saida["result"]


def _chamar_llm(mensagens: list[dict]) -> str:
    if config.avaliador == "claude_cli":
        return _chamar_claude_cli(mensagens)
    return _chamar_openrouter(mensagens)


def _nome_modelo() -> str:
    if config.avaliador == "claude_cli":
        return f"claude_cli/{config.claude_modelo}"
    return f"openrouter/{config.openrouter_modelo}"


def _extrair_json(texto: str) -> dict:
    texto = texto.strip()
    cerca = re.search(r"```(?:json)?\s*(\{.*\})\s*```", texto, re.DOTALL)
    if cerca:
        texto = cerca.group(1)
    inicio, fim = texto.find("{"), texto.rfind("}")
    if inicio < 0 or fim < 0:
        raise ValueError("resposta sem objeto JSON")
    return json.loads(texto[inicio : fim + 1])


def _pedir_json(sistema: str, pedido: str, converter):  # noqa: ANN001, ANN202
    """Pede um JSON ao LLM e converte; se a resposta não serve, pede de novo uma vez."""
    mensagens = [{"role": "system", "content": sistema}, {"role": "user", "content": pedido}]
    ultimo_erro = ""
    for _ in range(2):
        conteudo = _chamar_llm(mensagens)
        try:
            return converter(_extrair_json(conteudo))
        except (ValueError, KeyError, TypeError) as erro:
            ultimo_erro = str(erro)
            mensagens += [
                {"role": "assistant", "content": conteudo},
                {"role": "user", "content": f"A resposta não é um JSON válido no formato pedido ({erro}). Responda de novo, só com o JSON."},
            ]
    raise ErroAvaliacao(f"O modelo não devolveu JSON válido: {ultimo_erro}")


def _avaliar_llm(segmentos, rubrica, etapas, exemplos, contexto_aluno) -> ResultadoAvaliacao:  # noqa: ANN001
    pedido = montar_prompt(segmentos, rubrica, exemplos, contexto_aluno)
    return _pedir_json(INSTRUCOES, pedido, lambda dados: _validar(dados, etapas, _nome_modelo()))


ROTULOS_FALANTE = ("VENDEDOR", "CLIENTE")

INSTRUCOES_REVISAO = """Você recebe a transcrição automática de uma call de vendas, em trechos numerados, sem a indicação de quem fala.
Há duas pessoas: o VENDEDOR (o consultor ou vendedor, que conduz a conversa e oferece o serviço; é o aluno) e o CLIENTE (quem compra o serviço ou é entrevistado).

Faça duas coisas:
1. Diga quem fala em cada trecho, pelo contexto: quem pergunta e quem responde, quem apresenta a solução, quem conta o próprio problema.
2. Corrija SOMENTE palavras que o reconhecimento de voz claramente ouviu errado, quando o contexto deixa a palavra certa evidente.
   Exemplo: "fiz uma oportunidade de mulheres, a gente chegou a 500 mulheres" -> "fiz uma comunidade de mulheres, a gente chegou a 500 mulheres".
   NÃO corrija o jeito de falar das pessoas: mantenha vícios ("né", "tipo", "é..."), repetições, hesitações, gírias e erros de português. Eles são avaliados depois.
   Não resuma, não reescreva, não junte nem separe trechos. Na dúvida, não mude.

Responda SOMENTE com um JSON:
{"falantes": {"0": "VENDEDOR", "1": "CLIENTE"}, "correcoes": {"<id>": "<o trecho inteiro, já corrigido>"}}
"falantes" traz todos os ids. "correcoes" traz só os trechos que mudaram (pode ser vazio)."""


def realinhar_palavras(palavras: list[dict], texto: str) -> list[dict]:
    """Tempos das palavras para um texto corrigido: as que não mudaram mantêm o tempo original;
    as trocadas ou incluídas dividem o tempo das que substituíram."""
    novas = texto.split()
    antigas = [normalizar(p["p"]) for p in palavras]
    saida: list[dict] = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, antigas, [normalizar(w) for w in novas], autojunk=False).get_opcodes():
        if op == "equal":
            saida += [{**palavras[i1 + k], "p": novas[j1 + k]} for k in range(j2 - j1)]
        elif j2 > j1:
            if i2 > i1:
                inicio, fim = palavras[i1]["inicio"], palavras[i2 - 1]["fim"]
            else:  # inclusão entre duas palavras
                inicio = palavras[i1 - 1]["fim"] if i1 else palavras[0]["inicio"]
                fim = palavras[i1]["inicio"] if i1 < len(palavras) else palavras[-1]["fim"]
            passo = (fim - inicio) / (j2 - j1)
            saida += [{"p": novas[j1 + k], "inicio": round(inicio + k * passo, 3), "fim": round(inicio + (k + 1) * passo, 3)}
                      for k in range(j2 - j1)]
    return saida


def revisar_transcricao(segmentos: list[dict], rotular: bool = True) -> list[dict]:
    """Uma chamada ao LLM que separa VENDEDOR e CLIENTE pelo contexto e corrige palavras mal reconhecidas.

    O texto original de um trecho corrigido fica em "texto_asr", para conferência.
    Com rotular=False (falantes já vieram da diarização) só as correções são aplicadas.
    """
    pedido = "\n".join(f"[{s['id']}] {s['texto']}" for s in segmentos)

    def aplicar(dados: dict) -> list[dict]:
        falantes = dict(dados["falantes"])
        correcoes = dict(dados.get("correcoes") or {})
        saida = []
        for s in segmentos:
            novo = dict(s)
            rotulo = falantes.get(str(s["id"]))
            if rotular and rotulo in ROTULOS_FALANTE:
                novo["falante"] = rotulo
            corrigido = str(correcoes.get(str(s["id"]), "")).strip()
            if corrigido and corrigido != s["texto"] and s["palavras"]:
                novo.update(texto=corrigido, texto_asr=s["texto"], palavras=realinhar_palavras(s["palavras"], corrigido))
            saida.append(novo)
        return saida

    return _pedir_json(INSTRUCOES_REVISAO, pedido, aplicar)


def _etapa_canonica(nome: str, etapas: list[str]) -> str | None:
    alvo = normalizar(nome)
    for etapa in etapas:
        if normalizar(etapa) == alvo:
            return etapa
    return None


def _gravidade(valor: str) -> str:
    v = normalizar(str(valor))
    return v if v in GRAVIDADES else "media"


def _validar(dados: dict, etapas: list[str], modelo: str) -> ResultadoAvaliacao:
    desvios = []
    for d in dados.get("desvios", []):
        etapa = _etapa_canonica(str(d.get("etapa", "")), etapas)
        trecho = str(d.get("trecho", "")).strip()
        if not etapa or not trecho:
            continue
        try:
            confianca = min(1.0, max(0.0, float(d.get("confianca", 0.5))))
        except (TypeError, ValueError):
            confianca = 0.5
        desvios.append(
            DesvioBruto(
                etapa=etapa,
                tipo=str(d.get("tipo", "desvio"))[:100],
                gravidade=_gravidade(d.get("gravidade", "media")),
                trecho=trecho,
                problema=str(d.get("problema", "")).strip(),
                esperado=str(d.get("esperado", "")).strip(),
                confianca=confianca,
            )
        )
    notas = []
    for n in dados.get("notas_etapas", []):
        etapa = _etapa_canonica(str(n.get("etapa", "")), etapas)
        if etapa:
            try:
                nota = min(10.0, max(0.0, float(n.get("nota", 0))))
            except (TypeError, ValueError):
                continue
            notas.append({"etapa": etapa, "nota": nota, "comentario": str(n.get("comentario", ""))})
    return ResultadoAvaliacao(
        modelo=modelo,
        falante_aluno=dados.get("falante_aluno"),
        desvios=desvios,
        notas_etapas=notas,
        resumo=str(dados.get("resumo", "")),
    )


# ---------------------------------------------------------------- Demo (sem LLM)

_PITCH = ("nosso produto", "nossa solucao", "a gente oferece", "nossa plataforma", "nosso sistema", "nosso servico")
_OBJECAO = ("caro", "preco", "orcamento", "vou pensar", "nao sei se")
_DESCONTO = ("desconto", "baixar o preco", "consigo fazer por", "faco por")
_PROXIMO_PASSO = ("agendar", "agenda", "proxima reuniao", "proposta ate", "horario", "contrato", "segunda", "terca", "quarta", "quinta", "sexta")
_VAGO = ("qualquer coisa", "me chama", "fico no aguardo", "pensa com calma", "me avisa")
_PAUTA = ("objetivo", "a ideia hoje", "minutos", "pauta", "combinar")


def _contem(texto: str, marcadores: tuple[str, ...]) -> str | None:
    norm = normalizar(texto)
    for m in marcadores:
        if re.search(rf"\b{re.escape(m)}\b", norm):
            return m
    return None


_CORTESIA = ("tudo bem", "tudo certo", "tudo bom", "como vai", "pode ser", "ok")


def _perguntas_de_descoberta(texto: str) -> int:
    """Perguntas de verdade: ignora cortesias como 'tudo bem?' e perguntas de uma ou duas palavras."""
    perguntas = re.findall(r"[^.!?]*\?", texto)
    return sum(1 for p in perguntas if len(p.split()) >= 4 and not _contem(p, _CORTESIA))


def _frase_com(texto: str, marcador: str | None, max_palavras: int = 16) -> str:
    frases = [f.strip() for f in re.split(r"(?<=[.!?])\s+", texto) if f.strip()]
    escolhida = frases[0] if frases else texto
    if marcador:
        for f in frases:
            if marcador in normalizar(f):
                escolhida = f
                break
    return " ".join(escolhida.split()[:max_palavras])


def _avaliar_demo(segmentos: list[dict], etapas: list[str]) -> ResultadoAvaliacao:
    falantes = [s["falante"] for s in segmentos]
    aluno = "ALUNO" if "ALUNO" in falantes else (falantes[0] if falantes else None)
    do_aluno = [s for s in segmentos if s["falante"] == aluno]

    def etapa(nome: str) -> str:
        return _etapa_canonica(nome, etapas) or nome

    desvios: list[DesvioBruto] = []

    # Abertura sem combinar a pauta
    if do_aluno and not any(_contem(s["texto"], _PAUTA) for s in do_aluno[:2]):
        desvios.append(DesvioBruto(etapa("Abertura"), "sem_pauta", "media", _frase_com(do_aluno[0]["texto"], None),
                                   "Não combinou o objetivo e a duração da conversa na abertura.",
                                   "Combinar a pauta: o que vão conversar e quanto tempo leva.", 0.6))

    # Apresentou a solução antes de fazer perguntas suficientes
    perguntas = 0
    for s in do_aluno:
        marcador = _contem(s["texto"], _PITCH)
        if marcador and perguntas < 3:
            desvios.append(DesvioBruto(etapa("Descoberta"), "pitch_antes_da_descoberta", "alta", _frase_com(s["texto"], marcador),
                                       f"Começou a apresentar a solução depois de só {perguntas} pergunta(s), sem entender a dor do cliente.",
                                       "Fazer pelo menos três perguntas abertas sobre a situação e o problema antes de apresentar.", 0.8))
            break
        perguntas += _perguntas_de_descoberta(s["texto"])

    # Desconto logo na primeira objeção
    for i, s in enumerate(segmentos):
        if s["falante"] != aluno and _contem(s["texto"], _OBJECAO):
            resposta = next((r for r in segmentos[i + 1 :] if r["falante"] == aluno), None)
            marcador = resposta and _contem(resposta["texto"], _DESCONTO)
            if marcador:
                desvios.append(DesvioBruto(etapa("Objeções"), "desconto_na_primeira_objecao", "alta", _frase_com(resposta["texto"], marcador),
                                           "Ofereceu desconto logo na primeira objeção de preço, sem entender a objeção.",
                                           "Perguntar o que o cliente está comparando e reconectar ao impacto levantado na descoberta.", 0.75))
            break

    # Encerrou sem próximo passo
    finais = do_aluno[-3:]
    if finais and not any(_contem(s["texto"], _PROXIMO_PASSO) for s in finais):
        vago = next((s for s in reversed(finais) if _contem(s["texto"], _VAGO)), finais[-1])
        desvios.append(DesvioBruto(etapa("Fechamento"), "sem_proximo_passo", "alta", _frase_com(vago["texto"], _contem(vago["texto"], _VAGO)),
                                   "Encerrou a call sem um próximo passo com data.",
                                   "Propor um próximo passo concreto (reunião, proposta) com data e hora antes de desligar.", 0.7))

    penalidade = {"alta": 4, "media": 2, "baixa": 1}
    notas = []
    for e in etapas:
        perdas = sum(penalidade[d.gravidade] for d in desvios if d.etapa == e)
        notas.append({"etapa": e, "nota": float(max(0, 10 - perdas)), "comentario": "Nota calculada pelas regras de demonstração."})
    resumo = f"{len(desvios)} desvio(s) encontrados pelas regras de demonstração (sem LLM)."
    return ResultadoAvaliacao("demo/regras", aluno, desvios, notas, resumo)
