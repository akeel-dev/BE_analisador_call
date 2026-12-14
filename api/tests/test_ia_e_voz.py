"""Avaliador pelo Claude CLI, rótulo de falantes pelo LLM, sinais da voz e acesso pelo túnel do n8n.

O `claude` de verdade nunca é chamado: o subprocess é trocado por um dublê que responde como o CLI
(`--output-format json` devolve {"result": "<texto do modelo>", "is_error": false}).
"""

import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import config
from app.main import app
from app.pipeline import avaliacao, voz
from app.pipeline.texto import transcricao_para_prompt

AMOSTRAS = Path(__file__).resolve().parents[2] / "amostras"
cliente = TestClient(app)

DESVIOS_OK = {
    "falante_aluno": "VENDEDOR",
    "desvios": [{
        "etapa": "Descoberta", "tipo": "pitch_cedo", "gravidade": "alta",
        "trecho": "deixa eu te mostrar o nosso produto", "problema": "Apresentou cedo.",
        "esperado": "Perguntar mais.", "confianca": 0.9,
    }],
    "notas_etapas": [{"etapa": "Descoberta", "nota": 4, "comentario": "fraca"}],
    "resumo": "ok",
}


class ClaudeFalso:
    """Dublê do `claude -p`: guarda os comandos e devolve as respostas na ordem; ffmpeg e ffprobe rodam de verdade."""

    _run_real = staticmethod(subprocess.run)

    def __init__(self, *respostas):
        self.respostas = list(respostas)
        self.chamadas = []

    def __call__(self, comando, input=None, **opcoes):  # noqa: A002 - mesmo nome do subprocess.run
        if comando[0] != "claude":
            return self._run_real(comando, input=input, **opcoes)
        self.chamadas.append({"comando": comando, "entrada": input})
        resposta = self.respostas.pop(0)
        if isinstance(resposta, dict) and "is_error" in resposta:
            return SimpleNamespace(stdout=json.dumps(resposta), stderr="", returncode=1)
        texto = resposta if isinstance(resposta, str) else json.dumps(resposta)
        return SimpleNamespace(stdout=json.dumps({"result": texto, "is_error": False}), stderr="", returncode=0)


@pytest.fixture
def claude_cli(monkeypatch):
    monkeypatch.setattr(config, "avaliador", "claude_cli")
    monkeypatch.setattr(config, "claude_modelo", "sonnet")

    def instalar(*respostas):
        falso = ClaudeFalso(*respostas)
        monkeypatch.setattr(avaliacao.subprocess, "run", falso)
        return falso

    return instalar


SEGMENTOS = [
    {"id": 0, "inicio": 0.0, "fim": 3.0, "falante": "FALANTE_0", "texto": "Oi, tudo bem? Qual o seu maior problema hoje?"},
    {"id": 1, "inicio": 3.5, "fim": 6.0, "falante": "FALANTE_0", "texto": "Perco muitos clientes por falta de agenda."},
    {"id": 2, "inicio": 6.5, "fim": 9.0, "falante": "FALANTE_0", "texto": "Entendi, deixa eu te mostrar o nosso produto agora."},
]


# ---------------------------------------------------------------- Claude CLI


def test_claude_cli_avalia_sem_ferramentas_e_com_a_rubrica_no_pedido(claude_cli):
    falso = claude_cli(DESVIOS_OK)
    resultado = avaliacao.avaliar(SEGMENTOS, "## Etapa: Descoberta\nperguntar antes", ["Descoberta"], "nenhum", None)

    assert resultado.modelo == "claude_cli/sonnet"
    assert [d.tipo for d in resultado.desvios] == ["pitch_cedo"]
    comando = falso.chamadas[0]["comando"]
    assert comando[:2] == ["claude", "-p"]
    assert comando[comando.index("--tools") + 1] == ""
    assert comando[comando.index("--model") + 1] == "sonnet"
    assert "--no-session-persistence" in comando
    assert "avaliador de calls" in comando[comando.index("--system-prompt") + 1]
    assert "## RUBRICA" in falso.chamadas[0]["entrada"]
    assert "nosso produto" in falso.chamadas[0]["entrada"]


def test_claude_cli_pede_de_novo_quando_a_resposta_nao_e_json(claude_cli):
    falso = claude_cli("não sei responder em JSON", "```json\n" + json.dumps(DESVIOS_OK) + "\n```")
    resultado = avaliacao.avaliar(SEGMENTOS, "## Etapa: Descoberta", ["Descoberta"], "", None)

    assert len(resultado.desvios) == 1
    segunda = falso.chamadas[1]["entrada"]
    assert "SUA RESPOSTA ANTERIOR" in segunda and "não sei responder em JSON" in segunda


def test_claude_cli_desiste_depois_de_duas_respostas_invalidas(claude_cli):
    claude_cli("nada", "de novo nada")
    with pytest.raises(avaliacao.ErroAvaliacao, match="JSON válido"):
        avaliacao.avaliar(SEGMENTOS, "## Etapa: Descoberta", ["Descoberta"], "", None)


def test_erro_do_claude_cli_vira_erro_de_avaliacao(claude_cli):
    claude_cli({"is_error": True, "result": "Not logged in"})
    with pytest.raises(avaliacao.ErroAvaliacao, match="Not logged in"):
        avaliacao.avaliar(SEGMENTOS, "## Etapa: Descoberta", ["Descoberta"], "", None)


def test_claude_cli_ausente_vira_erro_de_avaliacao(monkeypatch):
    monkeypatch.setattr(config, "avaliador", "claude_cli")

    def sem_claude(*_, **__):
        raise FileNotFoundError("claude")

    monkeypatch.setattr(avaliacao.subprocess, "run", sem_claude)
    with pytest.raises(avaliacao.ErroAvaliacao, match="Claude CLI falhou"):
        avaliacao.avaliar(SEGMENTOS, "## Etapa: Descoberta", ["Descoberta"], "", None)


# ---------------------------------------------------------------- Falantes


def _com_palavras(segmentos):
    from app.pipeline.texto import completar_palavras

    return completar_palavras(segmentos)


def test_rotulo_de_falantes_usa_o_contexto_e_ignora_rotulos_invalidos(claude_cli):
    falso = claude_cli({"falantes": {"0": "VENDEDOR", "1": "CLIENTE", "2": "ALIENIGENA"}})
    rotulados = avaliacao.revisar_transcricao(_com_palavras(SEGMENTOS))

    assert [s["falante"] for s in rotulados] == ["VENDEDOR", "CLIENTE", "FALANTE_0"]
    assert [s["texto"] for s in rotulados] == [s["texto"] for s in SEGMENTOS]
    assert "[1] Perco muitos clientes" in falso.chamadas[0]["entrada"]
    assert SEGMENTOS[0]["falante"] == "FALANTE_0", "não altera a lista original"


def test_rotulo_de_falantes_com_id_faltando_mantem_o_falante(claude_cli):
    claude_cli({"falantes": {"0": "VENDEDOR"}})
    assert [s["falante"] for s in avaliacao.revisar_transcricao(_com_palavras(SEGMENTOS))] == ["VENDEDOR", "FALANTE_0", "FALANTE_0"]


# ---------------------------------------------------------------- Sinais da voz


def _wav(caminho: Path, trechos: list[tuple[float, float, float]], duracao: float, taxa: int = 16000) -> Path:
    """WAV com tons puros (inicio, fim, frequência) e silêncio no resto."""
    amostras = []
    for i in range(int(duracao * taxa)):
        t = i / taxa
        freq = next((f for a, b, f in trechos if a <= t < b), None)
        amostras.append(int(8000 * math.sin(2 * math.pi * freq * t)) if freq else 0)
    with wave.open(str(caminho), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(taxa)
        w.writeframes(struct.pack(f"<{len(amostras)}h", *amostras))
    return caminho


def _seg(i, inicio, fim, falante, texto, pausa_apos=None):
    """Segmento com palavras em sequência; pausa_apos=(k, s) deixa s segundos de silêncio depois da palavra k."""
    palavras = texto.split()
    k, pausa = pausa_apos or (None, 0.0)
    passo = (fim - inicio - pausa) / len(palavras)
    lista, t = [], inicio
    for j, p in enumerate(palavras):
        lista.append({"p": p, "inicio": t, "fim": t + passo})
        t += passo + (pausa if j == k else 0)
    return {"id": i, "inicio": inicio, "fim": fim, "falante": falante, "texto": texto, "palavras": lista}


def test_sinais_da_voz_apontam_o_que_foge_da_media_do_falante(tmp_path):
    normal = "uma frase comum com dez palavras para medir o ritmo"
    segmentos = [
        _seg(0, 0, 4, "VENDEDOR", normal),
        _seg(1, 4.5, 8.5, "VENDEDOR", normal),
        _seg(2, 9, 13, "VENDEDOR", normal),
        # O dobro de palavras no mesmo tempo, com vícios e voz mais aguda
        _seg(3, 13.5, 17.5, "VENDEDOR", "né tipo o preço é esse né tipo dá para fazer um valor especial para você hoje mesmo"),
        _seg(4, 18, 22, "CLIENTE", normal),
        # Entra logo depois do cliente, com uma pausa longa no meio
        _seg(5, 22.05, 30, "VENDEDOR", "então vamos combinar o próximo passo para a semana que vem", pausa_apos=(3, 1.5)),
    ]
    trechos = [(0, 13, 150), (13.5, 17.5, 230), (18, 22, 120), (22.05, 30, 150)]
    audio = _wav(tmp_path / "a.wav", trechos, 30)

    anotados = voz.anotar(audio, segmentos)
    notas = [s["voz"]["notas"] for s in anotados]

    assert notas[0] == "" and notas[1] == "" and notas[2] == ""
    assert "ritmo +" in notas[3]
    assert "tom +" in notas[3]
    assert "vícios: ne, tipo (4x)" in notas[3]
    assert "começou a falar sem esperar" in notas[5]
    assert "1 pausa(s)" in notas[5]
    assert anotados[3]["voz"]["tom_hz"] > anotados[0]["voz"]["tom_hz"]
    assert anotados[4]["voz"]["notas"] == "", "o cliente é comparado com a média dele, não com a do vendedor"


def test_sinais_da_voz_entram_no_prompt_so_quando_ha_notas():
    segmentos = [
        {"inicio": 0, "falante": "VENDEDOR", "texto": "Oi", "voz": {"notas": "ritmo +40% da média"}},
        {"inicio": 5, "falante": "CLIENTE", "texto": "Olá", "voz": {"notas": ""}},
        {"inicio": 9, "falante": "CLIENTE", "texto": "Tudo"},
    ]
    linhas = transcricao_para_prompt(segmentos).splitlines()
    assert linhas == [
        "[00:00] VENDEDOR: Oi {voz: ritmo +40% da média}",
        "[00:05] CLIENTE: Olá",
        "[00:09] CLIENTE: Tudo",
    ]


# ---------------------------------------------------------------- Fluxo com o Claude CLI


def _enviar_com_transcricao(segmentos: list[dict], aluno: str = "Teste Claude") -> int:
    transcricao = json.dumps({"segmentos": segmentos}).encode()
    with (AMOSTRAS / "call-exemplo.mp4").open("rb") as v:
        resposta = cliente.post(
            "/api/calls",
            data={"aluno": aluno, "titulo": "Call de teste"},
            files={"video": ("call.mp4", v, "video/mp4"), "transcricao": ("t.json", transcricao, "application/json")},
        )
    assert resposta.status_code == 201, resposta.text
    return resposta.json()["id"]


def test_fluxo_com_claude_cli_rotula_falantes_mede_a_voz_e_corta_o_video(claude_cli):
    falso = claude_cli({"falantes": {"0": "VENDEDOR", "1": "CLIENTE", "2": "VENDEDOR"}}, DESVIOS_OK)
    call_id = _enviar_com_transcricao(SEGMENTOS)
    call = cliente.get(f"/api/calls/{call_id}").json()

    assert call["status"] == "pronta", call["erro"]
    assert [s["falante"] for s in call["transcricao"]] == ["VENDEDOR", "CLIENTE", "VENDEDOR"]
    assert call["modelo_asr"] == "fixture + revisão pelo LLM"
    assert call["avaliacao"]["modelo_llm"] == "claude_cli/sonnet"
    [desvio] = call["avaliacao"]["desvios"]
    assert 6 <= desvio["inicio_s"] < 9, "o minuto vem da transcrição, não do modelo"
    assert cliente.get(call["resumo_url"]).status_code == 200
    # A avaliação recebeu a transcrição já com os rótulos
    assert "VENDEDOR: Entendi, deixa eu te mostrar" in falso.chamadas[1]["entrada"]


def test_transcricao_com_dois_falantes_nao_gasta_chamada_de_rotulo(claude_cli):
    falso = claude_cli(DESVIOS_OK)
    com_falantes = [{**s, "falante": "VENDEDOR" if s["id"] != 1 else "CLIENTE"} for s in SEGMENTOS]
    call_id = _enviar_com_transcricao(com_falantes, aluno="Teste dois falantes")

    assert cliente.get(f"/api/calls/{call_id}").json()["status"] == "pronta"
    assert len(falso.chamadas) == 1


# ---------------------------------------------------------------- n8n pelo túnel


def _enviar_amostra(aluno: str) -> int:
    with (AMOSTRAS / "call-exemplo.mp4").open("rb") as v, (AMOSTRAS / "call-exemplo.transcricao.json").open("rb") as t:
        return cliente.post(
            "/api/calls", data={"aluno": aluno},
            files={"video": ("c.mp4", v, "video/mp4"), "transcricao": ("t.json", t, "application/json")},
        ).json()["id"]


def test_etapa_em_segundo_plano_responde_202_com_o_status_esperado():
    call_id = _enviar_amostra("Teste 202")

    resposta = cliente.post(f"/api/calls/{call_id}/etapas/avaliar?aguardar=false")
    assert resposta.status_code == 202
    assert resposta.json() == {"id": call_id, "etapa": "avaliar", "status_esperado": "avaliada"}
    # O TestClient roda a tarefa em segundo plano antes de devolver: a etapa terminou.
    assert cliente.get(f"/api/calls/{call_id}").json()["status"] == "avaliada"


def test_etapa_em_segundo_plano_que_falha_deixa_a_call_com_erro(monkeypatch):
    call_id = _enviar_amostra("Teste erro")
    monkeypatch.setattr(config, "avaliador", "nao_existe")

    assert cliente.post(f"/api/calls/{call_id}/etapas/avaliar?aguardar=false").status_code == 202
    call = cliente.get(f"/api/calls/{call_id}").json()
    assert call["status"] == "erro" and "nao_existe" in call["erro"]


@pytest.mark.parametrize(
    ("base", "cabecalhos", "esperado"),
    [
        ("http://abc.trycloudflare.com", {}, 401),
        ("http://abc.trycloudflare.com", {"X-Api-Token": "errado"}, 401),
        ("http://abc.trycloudflare.com", {"X-Api-Token": "segredo"}, 200),
        ("http://localhost:8000", {}, 200),
        ("http://127.0.0.1:8000", {}, 200),
        # Pelo túnel o Host pode ser qualquer um; o cabeçalho da Cloudflare denuncia a origem
        ("http://localhost:8000", {"CF-Connecting-IP": "203.0.113.9"}, 401),
    ],
)
def test_com_api_token_so_pedidos_locais_dispensam_a_senha(monkeypatch, base, cabecalhos, esperado):
    monkeypatch.setattr(config, "api_token", "segredo")
    resposta = TestClient(app, base_url=base).get("/api/saude", headers=cabecalhos)
    assert resposta.status_code == esperado


def test_sem_api_token_nada_muda():
    assert TestClient(app, base_url="http://abc.trycloudflare.com").get("/api/saude").status_code == 200


# ---------------------------------------------------------------- Áudio para o Whisper


def test_wav_do_ffmpeg_vira_amostras_float_sem_passar_pelo_pyav(tmp_path):
    from app.pipeline.transcricao import _ler_wav

    amostras = _ler_wav(_wav(tmp_path / "a.wav", [(0, 1, 440)], 1))
    assert amostras.dtype.name == "float32" and len(amostras) == 16000
    assert 0.2 < float(abs(amostras).max()) <= 1.0


def test_wav_em_outro_formato_e_recusado(tmp_path):
    from app.pipeline.transcricao import ErroTranscricao, _ler_wav

    with pytest.raises(ErroTranscricao, match="16 kHz"):
        _ler_wav(_wav(tmp_path / "a.wav", [(0, 1, 440)], 1, taxa=44100))


# ---------------------------------------------------------------- Progresso


def test_progresso_soma_os_pesos_dos_passos_e_guarda_o_inicio_do_passo():
    from app.pipeline import orquestrador

    orquestrador.avancar(9999, "audio")
    assert orquestrador.PROGRESSO[9999]["geral"] == 0.0
    orquestrador.avancar(9999, "transcricao")
    inicio = orquestrador.PROGRESSO[9999]["passo_iniciado_em"]
    orquestrador.avancar(9999, "transcricao", 0.5)
    p = orquestrador.PROGRESSO[9999]
    assert p["geral"] == 0.31  # 2 (áudio) + metade de 58 (transcrição), de 100
    assert (p["passo"], p["numero"], p["total_passos"], p["fracao_passo"]) == ("transcricao", 2, 6, 0.5)
    assert p["passo_iniciado_em"] == inicio, "o início só muda quando o passo muda"
    assert p["rotulo"].startswith("Transcrevendo")
    orquestrador.avancar(9999, "video", 1.0)
    assert orquestrador.PROGRESSO.pop(9999)["geral"] == 1.0


def test_whisper_informa_ate_onde_ja_transcreveu(monkeypatch, tmp_path):
    from app.pipeline import transcricao

    palavra = lambda p, a, b: SimpleNamespace(word=p, start=a, end=b)  # noqa: E731
    frases = [
        SimpleNamespace(end=5.0, words=[palavra("Oi", 0, 1), palavra("Carlos", 1, 2)]),
        SimpleNamespace(end=10.0, words=[palavra("tudo", 6, 7), palavra("bem", 7, 8)]),
    ]
    modelo = SimpleNamespace(transcribe=lambda *_, **__: (iter(frases), SimpleNamespace(duration=10.0)))
    monkeypatch.setattr(transcricao, "_modelo_whisper", lambda: modelo)
    avancos = []

    palavras = transcricao._faster_whisper(_wav(tmp_path / "a.wav", [], 1), avancos.append)

    assert avancos == [0.5, 1.0]
    assert [p["p"] for p in palavras] == ["Oi", "Carlos", "tudo", "bem"]
    assert [p["quebra"] for p in palavras] == [True, False, True, False]


def test_call_processada_mostra_progresso_completo():
    call_id = _enviar_amostra("Teste progresso")
    call = cliente.get(f"/api/calls/{call_id}").json()
    assert call["status"] == "pronta"
    assert call["progresso"]["geral"] == 1.0 and call["progresso"]["passo"] == "video"


# ---------------------------------------------------------------- Revisão da transcrição pelo Claude


def test_revisao_corrige_palavra_mal_ouvida_e_guarda_o_original(claude_cli):
    segmentos = _com_palavras([
        {"id": 0, "inicio": 0.0, "fim": 4.0, "falante": "FALANTE_0", "texto": "eu fiz uma oportunidade de mulheres né"},
        {"id": 1, "inicio": 4.5, "fim": 6.0, "falante": "FALANTE_0", "texto": "que legal"},
    ])
    falso = claude_cli({"falantes": {"0": "VENDEDOR", "1": "CLIENTE"},
                        "correcoes": {"0": "eu fiz uma comunidade de mulheres né", "1": "que legal"}})

    revisados = avaliacao.revisar_transcricao(segmentos)

    assert revisados[0]["texto"] == "eu fiz uma comunidade de mulheres né"
    assert revisados[0]["texto_asr"] == "eu fiz uma oportunidade de mulheres né"
    assert [p["p"] for p in revisados[0]["palavras"]][3] == "comunidade"
    assert "texto_asr" not in revisados[1], "correção igual ao original não conta como correção"
    assert [s["falante"] for s in revisados] == ["VENDEDOR", "CLIENTE"]
    sistema = falso.chamadas[0]["comando"][falso.chamadas[0]["comando"].index("--system-prompt") + 1]
    assert "NÃO corrija o jeito de falar" in sistema and "né" in sistema


def test_revisao_sem_rotular_mantem_os_falantes_da_diarizacao(claude_cli):
    segmentos = _com_palavras([{**s, "falante": "SPEAKER_0" if s["id"] != 1 else "SPEAKER_1"} for s in SEGMENTOS])
    claude_cli({"falantes": {"0": "CLIENTE", "1": "VENDEDOR", "2": "CLIENTE"}, "correcoes": {}})
    assert [s["falante"] for s in avaliacao.revisar_transcricao(segmentos, rotular=False)] == ["SPEAKER_0", "SPEAKER_1", "SPEAKER_0"]


def test_palavras_que_nao_mudaram_mantem_o_tempo_e_as_trocadas_herdam_o_intervalo():
    palavras = [{"p": p, "inicio": float(i), "fim": i + 0.5} for i, p in enumerate("eu fiz uma oportunidade de mulheres".split())]

    novas = avaliacao.realinhar_palavras(palavras, "eu fiz uma comunidade linda de mulheres")

    assert [p["p"] for p in novas] == ["eu", "fiz", "uma", "comunidade", "linda", "de", "mulheres"]
    assert (novas[0]["inicio"], novas[5]["inicio"], novas[6]["fim"]) == (0.0, 4.0, 5.5)
    # "comunidade linda" divide o tempo de "oportunidade" (3.0 a 3.5)
    assert (novas[3]["inicio"], novas[4]["fim"]) == (3.0, 3.5)
    assert all(a["fim"] <= b["inicio"] + 1e-9 for a, b in zip(novas, novas[1:]))


def test_palavra_incluida_no_fim_fica_no_fim_do_trecho():
    palavras = [{"p": "tudo", "inicio": 0.0, "fim": 0.4}, {"p": "bem", "inicio": 0.5, "fim": 0.9}]
    novas = avaliacao.realinhar_palavras(palavras, "tudo bem né")
    assert novas[-1]["p"] == "né" and novas[-1]["inicio"] == 0.9


def test_trecho_corrigido_e_localizado_pela_verificacao(claude_cli):
    from app.pipeline import verificacao

    segmentos = _com_palavras([{"id": 0, "inicio": 0.0, "fim": 6.0, "falante": "FALANTE_0",
                                "texto": "em 2021 eu fiz uma oportunidade de mulheres e chegamos a 500"}])
    claude_cli({"falantes": {"0": "VENDEDOR"},
                "correcoes": {"0": "em 2021 eu fiz uma comunidade de mulheres e chegamos a 500"}})
    revisados = avaliacao.revisar_transcricao(segmentos)
    local = verificacao.localizar_trecho(revisados, "eu fiz uma comunidade de mulheres")
    assert local is not None and local.trecho == "eu fiz uma comunidade de mulheres"


# ---------------------------------------------------------------- Whisper na GPU do Mac (mlx)


def test_mlx_whisper_devolve_palavras_com_tempo_e_informa_o_progresso(monkeypatch, tmp_path):
    import sys
    import types

    from app.pipeline import transcricao

    modulo_transcribe = types.ModuleType("mlx_whisper.transcribe")
    modulo_transcribe.tqdm = "tqdm original"
    recebido = {}

    def transcribe(audio, **opcoes):
        recebido.update(opcoes, tipo=audio.dtype.name)
        with modulo_transcribe.tqdm.tqdm(total=3000, unit="frames", disable=False) as barra:
            barra.update(1500)
            barra.update(1500)
        return {"segments": [
            {"words": [{"word": " Oi", "start": 0.0, "end": 0.4}, {"word": " Carlos", "start": 0.4, "end": 0.9}]},
            {"words": [{"word": " tudo", "start": 1.5, "end": 1.8}, {"word": " ", "start": 1.8, "end": 1.8}]},
        ]}

    pacote = types.ModuleType("mlx_whisper")
    pacote.transcribe = transcribe
    pacote.__path__ = []
    monkeypatch.setitem(sys.modules, "mlx_whisper", pacote)
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", modulo_transcribe)
    pacote.transcribe = transcribe
    avancos = []

    palavras = transcricao._mlx_whisper(_wav(tmp_path / "a.wav", [], 1), avancos.append)

    assert avancos == [0.5, 1.0]
    assert [(p["p"], p["quebra"]) for p in palavras] == [("Oi", True), ("Carlos", False), ("tudo", True)]
    assert recebido["language"] == "pt" and recebido["word_timestamps"] is True and recebido["tipo"] == "float32"
    assert recebido["path_or_hf_repo"] == config.whisper_mlx_modelo
    assert modulo_transcribe.tqdm == "tqdm original", "o tqdm do mlx-whisper volta ao normal depois"


def test_fluxo_com_mlx_whisper_revisa_e_rotula(claude_cli, monkeypatch):
    from app.pipeline import transcricao

    monkeypatch.setattr(config, "transcricao", "mlx_whisper")
    monkeypatch.setattr(transcricao, "_mlx_whisper", lambda audio, ao_avancar=None: [
        {"p": p, "inicio": i * 0.5, "fim": i * 0.5 + 0.4, "falante": "FALANTE_0", "quebra": i in (0, 4)}
        for i, p in enumerate("Oi tudo bem Carlos? Tudo ótimo, obrigado.".split())
    ])
    claude_cli({"falantes": {"0": "VENDEDOR", "1": "CLIENTE"}, "correcoes": {}}, DESVIOS_OK)
    call_id = _enviar_com_transcricao([], aluno="Teste mlx")
    call = cliente.get(f"/api/calls/{call_id}").json()

    assert call["modelo_asr"] == "mlx-whisper/whisper-large-v3-turbo + revisão pelo LLM"
    assert [s["falante"] for s in call["transcricao"]] == ["VENDEDOR", "CLIENTE"]
