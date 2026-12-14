"""Fluxo completo pela API, no modo de demonstração: envio -> avaliação -> revisão -> publicação -> aluno."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.pipeline import orquestrador

AMOSTRAS = Path(__file__).resolve().parents[2] / "amostras"
VIDEO = AMOSTRAS / "call-exemplo.mp4"
TRANSCRICAO = AMOSTRAS / "call-exemplo.transcricao.json"

cliente = TestClient(app)


def _enviar(aluno="Marina Souza"):
    with VIDEO.open("rb") as v, TRANSCRICAO.open("rb") as t:
        resposta = cliente.post(
            "/api/calls",
            data={"aluno": aluno, "titulo": "Call com Carlos", "negocio": "Software de agenda para clínicas"},
            files={"video": ("call.mp4", v, "video/mp4"), "transcricao": ("t.json", t, "application/json")},
        )
    assert resposta.status_code == 201, resposta.text
    return resposta.json()["id"]


def test_fluxo_completo():
    call_id = _enviar()
    # O TestClient roda as tarefas em segundo plano antes de devolver a resposta.
    call = cliente.get(f"/api/calls/{call_id}").json()
    assert call["status"] == "pronta", call["erro"]
    desvios = call["avaliacao"]["desvios"]
    etapas = {d["etapa"] for d in desvios}
    assert etapas == {"Descoberta", "Objeções", "Fechamento"}
    # Os minutos vêm da transcrição: o pitch começa por volta de 0:34
    pitch = next(d for d in desvios if d["etapa"] == "Descoberta")
    assert 30 < pitch["inicio_s"] < 45
    assert "nosso produto" in pitch["trecho"].lower()
    assert cliente.get(call["resumo_url"]).status_code == 200

    # Aluno ainda não vê nada da IA
    antes = cliente.get("/api/aluno/Marina Souza/calls").json()
    assert antes[0]["publicada"] is False and "itens" not in antes[0]

    # Publicar com desvios pendentes é bloqueado
    pub = cliente.post(f"/api/calls/{call_id}/publicar", json={"mentor": "Ana", "nota_final": 6, "feedback": "ok ok"})
    assert pub.status_code == 409

    # Mentor revisa: concorda com um, discorda de outro (com motivo), reclassifica o terceiro
    por_etapa = {d["etapa"]: d for d in desvios}
    sem_motivo = cliente.post(f"/api/desvios/{por_etapa['Fechamento']['id']}/revisao",
                              json={"mentor": "Ana", "veredito": "discordo"})
    assert sem_motivo.status_code == 422
    assert cliente.post(f"/api/desvios/{por_etapa['Descoberta']['id']}/revisao",
                        json={"mentor": "Ana", "veredito": "concordo"}).status_code == 200
    assert cliente.post(f"/api/desvios/{por_etapa['Objeções']['id']}/revisao",
                        json={"mentor": "Ana", "veredito": "outra_coisa", "gravidade": "media",
                              "comentario": "Desconto cedo, mas ela ao menos ouviu a objeção."}).status_code == 200
    assert cliente.post(f"/api/desvios/{por_etapa['Fechamento']['id']}/revisao",
                        json={"mentor": "Ana", "veredito": "concordo",
                              "comentario": "Faltou marcar a reunião com a sócia."}).status_code == 200

    # Mentor marca o erro que a IA deixou passar (nunca perguntou o impacto)
    faltou = cliente.post(f"/api/calls/{call_id}/faltou", json={
        "mentor": "Ana", "inicio_s": 30.0, "etapa": "Descoberta", "gravidade": "media",
        "comentario": "Não perguntou quanto a confusão na agenda custa para a clínica.",
        "esperado": "Perguntar o impacto: quantos horários se perdem por mês e quanto isso custa.",
    })
    assert faltou.status_code == 201, faltou.text
    # Ancorado no início da fala que estava no ar em 0:30 (a resposta do cliente, que começa em 0:27,8)
    assert faltou.json()["minuto"] == "00:28"

    # Publica: o aluno passa a ver só o que o mentor confirmou
    pub = cliente.post(f"/api/calls/{call_id}/publicar",
                       json={"mentor": "Ana", "nota_final": 6.5, "feedback": "Boa abertura. Foque na descoberta."})
    assert pub.status_code == 200, pub.text
    visao = cliente.get("/api/aluno/Marina Souza/calls").json()[0]
    assert visao["publicada"] and visao["nota_final"] == 6.5
    assert len(visao["itens"]) == 4  # 3 confirmados/reclassificados + 1 marcado pelo mentor
    objecao = next(i for i in visao["itens"] if i["etapa"] == "Objeções")
    assert objecao["gravidade"] == "media"
    assert objecao["comentario_mentor"].startswith("Desconto cedo")
    assert visao["video_url"] and cliente.get(visao["video_url"]).status_code == 200

    # Depois de publicada, a call fica travada
    assert cliente.post(f"/api/calls/{call_id}/faltou", json={
        "mentor": "Ana", "inicio_s": 5, "etapa": "Abertura", "comentario": "teste"}).status_code == 409

    # Métricas: 3 acertos da IA, 1 erro que ela deixou passar, nenhum alarme falso
    geral = cliente.get("/api/metricas").json()["geral"]
    assert (geral["vp"], geral["fn"], geral["fp"]) == (3, 1, 0)
    assert geral["cobertura"] == 0.75 and geral["precisao"] == 1.0


def test_casos_revisados_entram_no_prompt_da_proxima_call():
    call_id = _enviar(aluno="Pedro Lima")
    with orquestrador.Sessao() as sessao:
        from app.db import Call
        aval = sessao.get(Call, call_id).avaliacao_atual
        # A call do teste anterior foi revisada: os casos dela são usados como exemplo
        assert len(aval.casos_usados) >= 1


def test_holdout_nao_vira_exemplo_e_e_reavaliado():
    calls = cliente.get("/api/calls").json()
    marina = next(c for c in calls if c["aluno"] == "Marina Souza")
    assert cliente.patch(f"/api/calls/{marina['id']}", json={"holdout": True}).json()["holdout"] is True

    nova = _enviar(aluno="Joana Reis")
    with orquestrador.Sessao() as sessao:
        from app.db import Call, Revisao
        aval = sessao.get(Call, nova).avaliacao_atual
        ids_marina = {r.id for r in sessao.query(Revisao).filter(Revisao.call_id == marina["id"])}
        assert not ids_marina & set(aval.casos_usados)

    resultado = cliente.post("/api/holdout/rodar").json()
    # Reavaliada com o mesmo avaliador de demonstração: acha os 3 que achou antes e perde o mesmo 1
    assert (resultado["vp"], resultado["fn"]) == (3, 1)
    # O que o aluno vê não muda com a reavaliação
    visao = cliente.get("/api/aluno/Marina Souza/calls").json()[0]
    assert len(visao["itens"]) == 4
