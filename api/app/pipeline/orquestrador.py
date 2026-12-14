"""Junta as etapas. Cada etapa pode ser chamada sozinha (pelo n8n) ou todas em sequência."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from sqlalchemy.orm import Session

from ..config import config
from ..db import Avaliacao, Call, Desvio, Revisao, Sessao, Transcricao
from ..rubrica import carregar_rubrica
from . import audio, avaliacao, memoria, transcricao, verificacao, video, voz

log = logging.getLogger("call_review")

# Uma call por vez: a transcrição usa a GPU inteira (ou a CPU inteira).
_trava = threading.Lock()

ARQUIVO_FIXTURE = "transcricao_enviada.json"

# Passos do processamento, com o peso aproximado de cada um no tempo total (a transcrição domina).
PASSOS = {
    "audio": ("Extraindo o áudio", 2),
    "transcricao": ("Transcrevendo o áudio (Whisper)", 58),
    "falantes": ("Revisando a transcrição e separando vendedor e cliente (Claude)", 8),
    "voz": ("Medindo os sinais da voz", 3),
    "avaliacao": ("Avaliando contra a rubrica (Claude)", 22),
    "video": ("Montando o vídeo com os cortes", 7),
}
# Em memória: o progresso só interessa enquanto a call processa, e a API roda num processo só.
PROGRESSO: dict[int, dict] = {}


def avancar(call_id: int, passo: str, fracao: float = 0.0) -> None:
    """Registra em que passo a call está e quanto dele já foi feito (0 a 1)."""
    chaves = list(PASSOS)
    feito = sum(PASSOS[k][1] for k in chaves[: chaves.index(passo)])
    anterior = PROGRESSO.get(call_id, {})
    PROGRESSO[call_id] = {
        "passo": passo,
        "rotulo": PASSOS[passo][0],
        "numero": chaves.index(passo) + 1,
        "total_passos": len(chaves),
        "fracao_passo": round(fracao, 3),
        "geral": round((feito + PASSOS[passo][1] * fracao) / sum(p[1] for p in PASSOS.values()), 3),
        "passo_iniciado_em": anterior["passo_iniciado_em"] if anterior.get("passo") == passo else time.time(),
    }


class ErroEtapa(RuntimeError):
    pass


def _call(sessao: Session, call_id: int) -> Call:
    call = sessao.get(Call, call_id)
    if call is None:
        raise ErroEtapa(f"Call {call_id} não existe")
    return call


def etapa_transcrever(call_id: int) -> None:
    with Sessao() as sessao:
        call = _call(sessao, call_id)
        pasta = config.pasta_call(call_id)
        video_path = Path(call.arquivo_video)
        avancar(call_id, "audio")
        call.duracao_s = audio.duracao_s(video_path)
        wav = audio.extrair_audio(video_path, pasta / "audio.wav")
        avancar(call_id, "transcricao")
        segmentos, modelo = transcricao.transcrever(
            wav, pasta / ARQUIVO_FIXTURE, lambda fracao: avancar(call_id, "transcricao", fracao)
        )
        # Sem diarização todos saem como o mesmo falante: o LLM separa vendedor e cliente pelo contexto.
        # Na mesma chamada ele corrige palavras mal reconhecidas (transcrição real; a de demonstração já vem certa).
        sem_falantes = len({s["falante"] for s in segmentos}) == 1
        if config.avaliador != "demo" and (sem_falantes or config.transcricao != "fixture"):
            avancar(call_id, "falantes")
            segmentos = avaliacao.revisar_transcricao(segmentos, rotular=sem_falantes)
            modelo += " + revisão pelo LLM"
        avancar(call_id, "voz")
        segmentos = voz.anotar(wav, segmentos)
        if call.transcricao:
            call.transcricao.segmentos = segmentos
            call.transcricao.modelo_asr = modelo
        else:
            sessao.add(Transcricao(call_id=call_id, segmentos=segmentos, modelo_asr=modelo))
        call.status, call.erro = "transcrita", None
        sessao.commit()


def _sem_duplicados(desvios: list[Desvio]) -> list[Desvio]:
    """Dois desvios da mesma etapa sobrepostos no tempo viram um só (fica o de maior confiança)."""
    mantidos: list[Desvio] = []
    for d in sorted(desvios, key=lambda d: -d.confianca):
        if any(m.etapa == d.etapa and d.inicio_s <= m.fim_s and m.inicio_s <= d.fim_s for m in mantidos):
            continue
        mantidos.append(d)
    return sorted(mantidos, key=lambda d: d.inicio_s)


def etapa_avaliar(call_id: int) -> int:
    """Devolve o id da avaliação criada."""
    with Sessao() as sessao:
        call = _call(sessao, call_id)
        if not call.transcricao:
            raise ErroEtapa("A call ainda não foi transcrita")
        segmentos = call.transcricao.segmentos
        avancar(call_id, "avaliacao")
        rubrica = carregar_rubrica(sessao)
        casos = memoria.casos_parecidos(sessao, segmentos, call_id, rubrica.versao, config.exemplos_no_prompt)
        resultado = avaliacao.avaliar(
            segmentos, rubrica.conteudo, rubrica.etapas, memoria.exemplos_para_prompt(casos), call.aluno.negocio
        )

        verificados, descartados = [], []
        for bruto in resultado.desvios:
            local = verificacao.localizar_trecho(segmentos, bruto.trecho)
            if local is None:
                descartados.append({**bruto.__dict__, "motivo": "trecho não encontrado na transcrição"})
                continue
            verificados.append(Desvio(
                etapa=bruto.etapa, tipo=bruto.tipo, gravidade=bruto.gravidade,
                inicio_s=local.inicio, fim_s=local.fim, trecho=local.trecho,
                problema=bruto.problema, esperado=bruto.esperado, confianca=bruto.confianca,
            ))

        registro = Avaliacao(
            call_id=call_id, rubrica_versao=rubrica.versao, modelo_llm=resultado.modelo,
            casos_usados=[c.id for c in casos], notas_etapas=resultado.notas_etapas,
            resumo=resultado.resumo, descartados=descartados, desvios=_sem_duplicados(verificados),
        )
        sessao.add(registro)
        call.status, call.erro = "avaliada", None
        sessao.commit()
        if descartados:
            log.warning("Call %s: %d desvio(s) descartado(s) por trecho não encontrado", call_id, len(descartados))
        return registro.id


def etapa_montar(call_id: int) -> Path:
    with Sessao() as sessao:
        call = _call(sessao, call_id)
        aval = call.avaliacao_atual
        if aval is None:
            raise ErroEtapa("A call ainda não foi avaliada")
        itens = [video.ItemCorte(d.inicio_s, d.fim_s, d.etapa, d.gravidade, d.problema, d.esperado)
                 for d in aval.desvios]
        destino = config.pasta_call(call_id) / f"resumo_avaliacao_{aval.id}.mp4"
        avancar(call_id, "video")
        video.montar_resumo(Path(call.arquivo_video), itens, destino, f"Call de {call.aluno.nome} · análise da IA")
        call.arquivo_resumo = str(destino)
        call.status, call.erro = "pronta", None
        sessao.commit()
        avancar(call_id, "video", 1.0)
        return destino


def montar_resumo_aluno(call_id: int) -> Path:
    """Vídeo para o aluno: só o que o mentor confirmou ou marcou, com o comentário dele."""
    with Sessao() as sessao:
        call = _call(sessao, call_id)
        itens = []
        for r in itens_confirmados(call):
            problema = (r.desvio.problema if r.desvio else None) or r.comentario or ""
            esperado = (r.desvio.esperado if r.desvio else None) or r.esperado or "Ver o comentário do mentor."
            nota = r.comentario if r.desvio and r.comentario else None
            itens.append(video.ItemCorte(r.inicio_s, r.fim_s, r.etapa, r.gravidade, problema, esperado, nota))
        destino = config.pasta_call(call_id) / "resumo_aluno.mp4"
        video.montar_resumo(Path(call.arquivo_video), itens, destino, f"Sua call · feedback de {call.mentor or 'mentor'}")
        call.arquivo_resumo_aluno = str(destino)
        sessao.commit()
        return destino


def itens_confirmados(call: Call) -> list[Revisao]:
    """Revisões que viram feedback para o aluno: confirmadas, reclassificadas ou marcadas pelo mentor."""
    aval = next((a for a in call.avaliacoes if a.id == call.avaliacao_publicada_id), None) or call.avaliacao_atual
    ids_atuais = {d.id for d in aval.desvios} if aval else set()
    return sorted(
        (r for r in call.revisoes
         if r.veredito in ("concordo", "outra_coisa", "faltou") and (r.desvio_id is None or r.desvio_id in ids_atuais)),
        key=lambda r: r.inicio_s,
    )


def _marcar_erro(call_id: int, erro: Exception) -> None:
    with Sessao() as sessao:
        call = sessao.get(Call, call_id)
        if call:
            call.status, call.erro = "erro", f"{type(erro).__name__}: {erro}"
            sessao.commit()


def processar(call_id: int) -> None:
    """Pipeline completo. Usado quando não há n8n configurado."""
    with _trava:
        try:
            etapa_transcrever(call_id)
            etapa_avaliar(call_id)
            etapa_montar(call_id)
        except Exception as erro:  # noqa: BLE001 - o erro vai para a tela do mentor
            log.exception("Falha ao processar a call %s", call_id)
            _marcar_erro(call_id, erro)


def rodar_etapa(call_id: int, funcao) -> None:  # noqa: ANN001
    """Para as rotas chamadas pelo n8n: executa uma etapa e registra o erro na call se falhar."""
    with _trava:
        try:
            funcao(call_id)
        except Exception as erro:
            _marcar_erro(call_id, erro)
            raise
