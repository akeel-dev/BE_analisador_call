"""API do Call Review.

Rodar:  uvicorn app.main:app --reload --port 8000   (dentro da pasta api/)
Docs interativas: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import secrets
import shutil
import time
from pathlib import Path
from typing import Literal

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from . import metricas
from .config import RAIZ, config
from .db import Aluno, Call, Desvio, Revisao, Sessao, agora, criar_tabelas
from .pipeline import orquestrador, verificacao
from .pipeline.texto import mmss
from .rubrica import carregar_rubrica

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("call_review")

criar_tabelas()

app = FastAPI(title="Call Review", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

EXTENSOES_VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".m4a", ".mp3", ".wav"}
HOSTS_LOCAIS = {"localhost", "127.0.0.1"}


@app.middleware("http")
async def exigir_token_fora_de_localhost(pedido: Request, seguir):  # noqa: ANN001, ANN201
    """Com API_TOKEN definido, pedidos de fora (ex.: o n8n pelo túnel da Cloudflare) precisam do cabeçalho X-Api-Token.

    As páginas e o uso local continuam sem senha.
    """
    host = (pedido.headers.get("host") or "").split(":")[0]
    de_fora = host not in HOSTS_LOCAIS or "cf-connecting-ip" in pedido.headers
    token = pedido.headers.get("x-api-token", "")
    if config.api_token and de_fora and not secrets.compare_digest(token, config.api_token):
        return JSONResponse({"detail": "X-Api-Token ausente ou inválido"}, status_code=401)
    return await seguir(pedido)


# ------------------------------------------------------------------ serialização


def _url(call_id: int, nome: str) -> str:
    return f"/api/calls/{call_id}/{nome}"


def _revisao_json(r: Revisao | None) -> dict | None:
    if r is None:
        return None
    return {
        "id": r.id, "veredito": r.veredito, "mentor": r.mentor, "etapa": r.etapa, "gravidade": r.gravidade,
        "comentario": r.comentario, "esperado": r.esperado, "trecho": r.trecho,
        "inicio_s": r.inicio_s, "fim_s": r.fim_s, "minuto": mmss(r.inicio_s), "criada_em": r.criada_em,
    }


def _progresso(call_id: int) -> dict | None:
    """Progresso com o relógio da API, para a página calcular o tempo decorrido sem depender do relógio do navegador."""
    progresso = orquestrador.PROGRESSO.get(call_id)
    return {**progresso, "agora": time.time()} if progresso else None


def _resumo_call(c: Call) -> dict:
    aval = c.avaliacao_atual
    desvios = aval.desvios if aval else []
    return {
        "id": c.id, "aluno": c.aluno.nome, "titulo": c.titulo, "status": c.status, "erro": c.erro,
        "enviada_em": c.enviada_em, "duracao_s": c.duracao_s, "holdout": c.holdout,
        "desvios": len(desvios), "revisados": sum(1 for d in desvios if d.revisao),
        "publicada_em": c.publicada_em,
        "progresso": _progresso(c.id),
    }


def _detalhe_call(c: Call) -> dict:
    aval = c.avaliacao_atual
    return {
        **_resumo_call(c),
        "negocio": c.aluno.negocio,
        "video_url": _url(c.id, "video"),
        "resumo_url": _url(c.id, "resumo") if c.arquivo_resumo else None,
        "resumo_aluno_url": _url(c.id, "resumo-aluno") if c.arquivo_resumo_aluno else None,
        "mentor": c.mentor, "nota_final": c.nota_final, "feedback_mentor": c.feedback_mentor,
        "transcricao": [
            {"id": s["id"], "inicio": s["inicio"], "fim": s["fim"], "falante": s["falante"], "texto": s["texto"]}
            for s in (c.transcricao.segmentos if c.transcricao else [])
        ],
        "modelo_asr": c.transcricao.modelo_asr if c.transcricao else None,
        "avaliacao": None if aval is None else {
            "id": aval.id, "rubrica_versao": aval.rubrica_versao, "modelo_llm": aval.modelo_llm,
            "notas_etapas": aval.notas_etapas, "resumo": aval.resumo, "casos_usados": aval.casos_usados,
            "descartados": len(aval.descartados), "criada_em": aval.criada_em,
            "desvios": [
                {
                    "id": d.id, "etapa": d.etapa, "tipo": d.tipo, "gravidade": d.gravidade,
                    "inicio_s": d.inicio_s, "fim_s": d.fim_s, "minuto": mmss(d.inicio_s),
                    "trecho": d.trecho, "problema": d.problema, "esperado": d.esperado,
                    "confianca": d.confianca, "revisao": _revisao_json(d.revisao),
                }
                for d in aval.desvios
            ],
        },
        "faltou": [_revisao_json(r) for r in sorted(c.revisoes, key=lambda r: r.inicio_s) if r.veredito == "faltou"],
    }


def _carregar_call(sessao, call_id: int) -> Call:  # noqa: ANN001
    call = sessao.get(Call, call_id)
    if call is None:
        raise HTTPException(404, f"Call {call_id} não encontrada")
    return call


def _disparar(call_id: int, tarefas: BackgroundTasks) -> str:
    if config.n8n_webhook_url:
        try:
            httpx.post(config.n8n_webhook_url, json={"call_id": call_id, "api_url": config.api_url_publica}, timeout=10)
            return "n8n"
        except httpx.HTTPError as erro:
            log.warning("n8n indisponível (%s); processando direto na API", erro)
    tarefas.add_task(orquestrador.processar, call_id)
    return "api"


# ------------------------------------------------------------------ geral


@app.get("/api/saude")
def saude() -> dict:
    return {"ok": True, "transcricao": config.transcricao, "avaliador": config.avaliador,
            "modelo": {"openrouter": config.openrouter_modelo, "claude_cli": config.claude_modelo}.get(config.avaliador),
            "orquestracao": "n8n" if config.n8n_webhook_url else "api"}


@app.get("/api/rubrica")
def rubrica() -> dict:
    with Sessao() as sessao:
        try:
            r = carregar_rubrica(sessao)
        except (FileNotFoundError, ValueError) as erro:
            raise HTTPException(500, str(erro)) from erro
        return {"versao": r.versao, "etapas": r.etapas, "conteudo": r.conteudo}


# ------------------------------------------------------------------ envio (aluno)


@app.post("/api/calls", status_code=201)
def enviar_call(
    tarefas: BackgroundTasks,
    aluno: str = Form(..., min_length=1),
    video: UploadFile = File(...),
    titulo: str | None = Form(None),
    negocio: str | None = Form(None),
    transcricao: UploadFile | None = File(None),
) -> dict:
    extensao = Path(video.filename or "").suffix.lower()
    if extensao not in EXTENSOES_VIDEO:
        raise HTTPException(400, f"Formato não suportado: {extensao or 'sem extensão'}")
    with Sessao() as sessao:
        registro = sessao.scalar(select(Aluno).where(Aluno.nome == aluno.strip()))
        if registro is None:
            registro = Aluno(nome=aluno.strip())
            sessao.add(registro)
        if negocio:
            registro.negocio = negocio.strip()
        call = Call(aluno=registro, titulo=titulo, arquivo_video="")
        sessao.add(call)
        sessao.flush()
        pasta = config.pasta_call(call.id)
        destino = pasta / f"original{extensao}"
        with destino.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        if transcricao is not None and transcricao.filename:
            with (pasta / orquestrador.ARQUIVO_FIXTURE).open("wb") as f:
                shutil.copyfileobj(transcricao.file, f)
        call.arquivo_video = str(destino)
        sessao.commit()
        call_id = call.id
    via = _disparar(call_id, tarefas)
    return {"id": call_id, "status": "recebida", "processamento": via}


# ------------------------------------------------------------------ mentor


@app.get("/api/calls")
def listar_calls() -> list[dict]:
    with Sessao() as sessao:
        calls = sessao.scalars(select(Call).order_by(Call.enviada_em.desc()))
        return [_resumo_call(c) for c in calls]


@app.get("/api/calls/{call_id}")
def detalhar_call(call_id: int) -> dict:
    with Sessao() as sessao:
        return _detalhe_call(_carregar_call(sessao, call_id))


class AtualizacaoCall(BaseModel):
    holdout: bool | None = None


@app.patch("/api/calls/{call_id}")
def atualizar_call(call_id: int, dados: AtualizacaoCall) -> dict:
    with Sessao() as sessao:
        call = _carregar_call(sessao, call_id)
        if dados.holdout is not None:
            call.holdout = dados.holdout
        sessao.commit()
        return _resumo_call(call)


@app.post("/api/calls/{call_id}/processar", status_code=202)
def reprocessar(call_id: int, tarefas: BackgroundTasks) -> dict:
    with Sessao() as sessao:
        call = _carregar_call(sessao, call_id)
        if call.publicada_em:
            raise HTTPException(409, "Call já publicada para o aluno")
        call.status, call.erro = "recebida", None
        sessao.commit()
    orquestrador.PROGRESSO.pop(call_id, None)
    tarefas.add_task(orquestrador.processar, call_id)
    return {"id": call_id, "status": "recebida"}


ETAPAS = {
    "transcrever": orquestrador.etapa_transcrever,
    "avaliar": orquestrador.etapa_avaliar,
    "montar": orquestrador.etapa_montar,
}


STATUS_AO_TERMINAR = {"transcrever": "transcrita", "avaliar": "avaliada", "montar": "pronta"}


def _etapa_em_segundo_plano(call_id: int, etapa: str) -> None:
    try:
        orquestrador.rodar_etapa(call_id, ETAPAS[etapa])
    except Exception:  # noqa: BLE001 - o erro já ficou registrado na call
        log.exception("Etapa %s da call %s falhou", etapa, call_id)


@app.post("/api/calls/{call_id}/etapas/{etapa}")
def rodar_etapa(
    call_id: int,
    etapa: Literal["transcrever", "avaliar", "montar"],
    tarefas: BackgroundTasks,
    resposta: Response,
    aguardar: bool = True,
) -> dict:
    """Usada pelo n8n: roda uma etapa e só responde quando ela termina.

    Com aguardar=false responde 202 na hora e roda em segundo plano: o n8n consulta GET /api/calls/{id}
    até o status virar "status_esperado" (ou "erro"). Serve para quem chama por um túnel com limite de tempo.
    """
    with Sessao() as sessao:
        call = _carregar_call(sessao, call_id)
        if call.publicada_em and etapa != "transcrever":
            raise HTTPException(409, "Call já publicada para o aluno")
    if not aguardar:
        tarefas.add_task(_etapa_em_segundo_plano, call_id, etapa)
        resposta.status_code = 202
        return {"id": call_id, "etapa": etapa, "status_esperado": STATUS_AO_TERMINAR[etapa]}
    try:
        orquestrador.rodar_etapa(call_id, ETAPAS[etapa])
    except Exception as erro:
        raise HTTPException(500, f"{etapa} falhou: {erro}") from erro
    with Sessao() as sessao:
        call = _carregar_call(sessao, call_id)
        return {**_resumo_call(call), "mentor_url": f"{config.web_url}/mentor.html?call={call_id}"}


def _arquivo(caminho: str | None) -> FileResponse:
    if not caminho or not Path(caminho).exists():
        raise HTTPException(404, "Arquivo ainda não disponível")
    return FileResponse(caminho, media_type="video/mp4" if caminho.endswith(".mp4") else None)


@app.get("/api/calls/{call_id}/video")
def baixar_video(call_id: int) -> FileResponse:
    with Sessao() as sessao:
        return _arquivo(_carregar_call(sessao, call_id).arquivo_video)


@app.get("/api/calls/{call_id}/resumo")
def baixar_resumo(call_id: int) -> FileResponse:
    with Sessao() as sessao:
        return _arquivo(_carregar_call(sessao, call_id).arquivo_resumo)


@app.get("/api/calls/{call_id}/resumo-aluno")
def baixar_resumo_aluno(call_id: int) -> FileResponse:
    with Sessao() as sessao:
        return _arquivo(_carregar_call(sessao, call_id).arquivo_resumo_aluno)


GRAVIDADE = Literal["baixa", "media", "alta"]


class NovaRevisao(BaseModel):
    mentor: str = Field(min_length=1)
    veredito: Literal["concordo", "discordo", "outra_coisa"]
    comentario: str | None = None
    etapa: str | None = None  # obrigatório em "outra_coisa" se a etapa mudou
    gravidade: GRAVIDADE | None = None


@app.post("/api/desvios/{desvio_id}/revisao")
def revisar_desvio(desvio_id: int, dados: NovaRevisao) -> dict:
    with Sessao() as sessao:
        desvio = sessao.get(Desvio, desvio_id)
        if desvio is None:
            raise HTTPException(404, "Desvio não encontrado")
        call = desvio.avaliacao.call
        if call.publicada_em:
            raise HTTPException(409, "Call já publicada para o aluno")
        if dados.veredito == "discordo" and not (dados.comentario or "").strip():
            raise HTTPException(422, "Ao discordar, escreva em uma frase por quê: é isso que ensina a IA.")
        etapa = dados.etapa or desvio.etapa
        if dados.etapa:
            etapas = carregar_rubrica(sessao).etapas
            if etapa not in etapas:
                raise HTTPException(422, f"Etapa desconhecida: {etapa}")
        revisao = desvio.revisao or Revisao(desvio=desvio, call_id=call.id)
        revisao.mentor = dados.mentor
        revisao.veredito = dados.veredito
        revisao.etapa = etapa
        revisao.gravidade = dados.gravidade or desvio.gravidade
        revisao.comentario = (dados.comentario or "").strip() or None
        revisao.trecho, revisao.inicio_s, revisao.fim_s = desvio.trecho, desvio.inicio_s, desvio.fim_s
        revisao.rubrica_versao = desvio.avaliacao.rubrica_versao
        revisao.criada_em = agora()
        sessao.add(revisao)
        if call.revisao_iniciada_em is None:
            call.revisao_iniciada_em = agora()
        sessao.commit()
        return _revisao_json(revisao)


class NovoFaltou(BaseModel):
    mentor: str = Field(min_length=1)
    inicio_s: float = Field(ge=0)
    etapa: str
    gravidade: GRAVIDADE = "media"
    comentario: str = Field(min_length=3)
    esperado: str | None = None


@app.post("/api/calls/{call_id}/faltou", status_code=201)
def marcar_faltou(call_id: int, dados: NovoFaltou) -> dict:
    """O mentor marca um erro que a IA deixou passar, no minuto em que pausou o vídeo."""
    with Sessao() as sessao:
        call = _carregar_call(sessao, call_id)
        if call.publicada_em:
            raise HTTPException(409, "Call já publicada para o aluno")
        if not call.transcricao or not call.avaliacao_atual:
            raise HTTPException(409, "A call ainda não foi avaliada")
        if dados.etapa not in carregar_rubrica(sessao).etapas:
            raise HTTPException(422, f"Etapa desconhecida: {dados.etapa}")
        segmento = verificacao.trecho_no_tempo(call.transcricao.segmentos, dados.inicio_s)
        if segmento is None:
            raise HTTPException(422, "Transcrição vazia")
        revisao = Revisao(
            call_id=call.id, mentor=dados.mentor, veredito="faltou", etapa=dados.etapa, gravidade=dados.gravidade,
            trecho=segmento["texto"], inicio_s=segmento["inicio"], fim_s=segmento["fim"],
            comentario=dados.comentario.strip(), esperado=(dados.esperado or "").strip() or None,
            rubrica_versao=call.avaliacao_atual.rubrica_versao,
        )
        sessao.add(revisao)
        if call.revisao_iniciada_em is None:
            call.revisao_iniciada_em = agora()
        sessao.commit()
        return _revisao_json(revisao)


@app.delete("/api/revisoes/{revisao_id}", status_code=204)
def desfazer_revisao(revisao_id: int) -> None:
    with Sessao() as sessao:
        revisao = sessao.get(Revisao, revisao_id)
        if revisao is None:
            raise HTTPException(404, "Revisão não encontrada")
        if revisao.call.publicada_em:
            raise HTTPException(409, "Call já publicada para o aluno")
        sessao.delete(revisao)
        sessao.commit()


class Publicacao(BaseModel):
    mentor: str = Field(min_length=1)
    nota_final: float = Field(ge=0, le=10)
    feedback: str = Field(min_length=3)


@app.post("/api/calls/{call_id}/publicar")
def publicar(call_id: int, dados: Publicacao, tarefas: BackgroundTasks) -> dict:
    with Sessao() as sessao:
        call = _carregar_call(sessao, call_id)
        aval = call.avaliacao_atual
        if aval is None:
            raise HTTPException(409, "A call ainda não foi avaliada")
        pendentes = [d.id for d in aval.desvios if d.revisao is None]
        if pendentes:
            raise HTTPException(409, f"Faltam {len(pendentes)} desvio(s) sem revisão")
        call.mentor, call.nota_final, call.feedback_mentor = dados.mentor, dados.nota_final, dados.feedback.strip()
        call.avaliacao_publicada_id = aval.id
        call.publicada_em = agora()
        call.status = "publicada"
        call.arquivo_resumo_aluno = None
        sessao.commit()
    tarefas.add_task(orquestrador.montar_resumo_aluno, call_id)
    return {"id": call_id, "status": "publicada"}


# ------------------------------------------------------------------ aluno (só o que o mentor publicou)


@app.get("/api/alunos")
def listar_alunos() -> list[str]:
    with Sessao() as sessao:
        return list(sessao.scalars(select(Aluno.nome).order_by(Aluno.nome)))


@app.get("/api/aluno/{nome}/calls")
def calls_do_aluno(nome: str) -> list[dict]:
    with Sessao() as sessao:
        aluno = sessao.scalar(select(Aluno).where(Aluno.nome == nome))
        if aluno is None:
            raise HTTPException(404, "Aluno não encontrado")
        saida = []
        for c in sorted(aluno.calls, key=lambda c: c.enviada_em, reverse=True):
            if not c.publicada_em:
                saida.append({"id": c.id, "titulo": c.titulo, "enviada_em": c.enviada_em, "publicada": False})
                continue
            itens = []
            for r in orquestrador.itens_confirmados(c):
                d = r.desvio
                itens.append({
                    "minuto": mmss(r.inicio_s), "inicio_s": r.inicio_s, "etapa": r.etapa, "gravidade": r.gravidade,
                    "o_que_aconteceu": (d.problema if d else r.comentario),
                    "o_esperado": (d.esperado if d else r.esperado),
                    "comentario_mentor": r.comentario if d else None,
                })
            saida.append({
                "id": c.id, "titulo": c.titulo, "enviada_em": c.enviada_em, "publicada": True,
                "publicada_em": c.publicada_em, "mentor": c.mentor, "nota_final": c.nota_final,
                "feedback": c.feedback_mentor, "itens": itens,
                "video_url": _url(c.id, "resumo-aluno") if c.arquivo_resumo_aluno else None,
            })
        return saida


# ------------------------------------------------------------------ qualidade


@app.get("/api/metricas")
def ver_metricas() -> dict:
    return metricas.metricas_gerais()


@app.post("/api/holdout/rodar")
def rodar_holdout() -> dict:
    """Reavalia o conjunto de teste. Pode demorar: chamada pelo fluxo mensal do n8n."""
    return metricas.rodar_holdout()


# ------------------------------------------------------------------ páginas web já compiladas (opcional)

_DIST = RAIZ / "web" / "dist"
if _DIST.exists():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="web")
