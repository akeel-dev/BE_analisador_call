"""Métricas de qualidade da IA e reavaliação do conjunto de teste (holdout).

- Cobertura: dos desvios reais (confirmados + marcados como "faltou"), quantos a IA tinha apontado.
- Precisão: dos desvios apontados pela IA e revisados, quantos o mentor confirmou.
"""

from __future__ import annotations

from collections import defaultdict

from sqlalchemy import select

from .db import Call, Revisao, Sessao
from .pipeline import orquestrador

JANELA_CORRESPONDENCIA_S = 15.0


def _taxa(acertos: int, total: int) -> float | None:
    return round(acertos / total, 3) if total else None


def _contagem_por_revisoes(revisoes: list[Revisao]) -> dict:
    por_etapa: dict[str, dict[str, int]] = defaultdict(lambda: {"vp": 0, "fp": 0, "fn": 0})
    for r in revisoes:
        if r.veredito in ("concordo", "outra_coisa"):
            por_etapa[r.etapa]["vp"] += 1
        elif r.veredito == "discordo":
            etapa = r.desvio.etapa if r.desvio else r.etapa
            por_etapa[etapa]["fp"] += 1
        elif r.veredito == "faltou":
            por_etapa[r.etapa]["fn"] += 1
    return por_etapa


def _resumo(por_etapa: dict) -> dict:
    total = {"vp": 0, "fp": 0, "fn": 0}
    linhas = []
    for etapa, c in sorted(por_etapa.items()):
        for k in total:
            total[k] += c[k]
        linhas.append({
            "etapa": etapa, **c,
            "cobertura": _taxa(c["vp"], c["vp"] + c["fn"]),
            "precisao": _taxa(c["vp"], c["vp"] + c["fp"]),
        })
    return {
        **total,
        "cobertura": _taxa(total["vp"], total["vp"] + total["fn"]),
        "precisao": _taxa(total["vp"], total["vp"] + total["fp"]),
        "por_etapa": linhas,
    }


def metricas_gerais() -> dict:
    with Sessao() as sessao:
        revisoes = list(sessao.scalars(select(Revisao)))
        calls = list(sessao.scalars(select(Call)))
        tempos = []
        for c in calls:
            if c.publicada_em and c.revisao_iniciada_em and c.duracao_s:
                minutos = (c.publicada_em - c.revisao_iniciada_em).total_seconds() / 60
                tempos.append({"call_id": c.id, "minutos_revisao": round(minutos, 1),
                               "minutos_call": round(c.duracao_s / 60, 1),
                               "fracao_da_call": round(minutos / (c.duracao_s / 60), 2)})
        por_versao: dict[str, list[Revisao]] = defaultdict(list)
        for r in revisoes:
            por_versao[r.rubrica_versao].append(r)
        return {
            "geral": _resumo(_contagem_por_revisoes(revisoes)),
            "por_versao_da_rubrica": {v: _resumo(_contagem_por_revisoes(rs)) for v, rs in sorted(por_versao.items())},
            "tempo_do_mentor": tempos,
            "calls": {"total": len(calls), "publicadas": sum(1 for c in calls if c.publicada_em),
                      "holdout": sum(1 for c in calls if c.holdout)},
        }


def _gabarito(call: Call) -> list[Revisao]:
    """Desvios reais segundo os mentores, independente de qual avaliação da IA foi revisada."""
    return [r for r in call.revisoes if r.veredito in ("concordo", "outra_coisa", "faltou")]


def _correspondem(etapa_a: str, ini_a: float, fim_a: float, etapa_b: str, ini_b: float, fim_b: float) -> bool:
    return etapa_a == etapa_b and ini_a - JANELA_CORRESPONDENCIA_S <= fim_b and ini_b - JANELA_CORRESPONDENCIA_S <= fim_a


def rodar_holdout() -> dict:
    """Reavalia as calls do conjunto de teste com a rubrica, o modelo e a base de casos atuais,
    e compara com o gabarito dos mentores. Rode sempre que algo mudar."""
    with Sessao() as sessao:
        ids = list(sessao.scalars(select(Call.id).where(Call.holdout.is_(True))))
    por_etapa: dict[str, dict[str, int]] = defaultdict(lambda: {"vp": 0, "fp": 0, "fn": 0})
    detalhes = []
    for call_id in ids:
        orquestrador.rodar_etapa(call_id, orquestrador.etapa_avaliar)
        with Sessao() as sessao:
            call = sessao.get(Call, call_id)
            gabarito = _gabarito(call)
            if not gabarito:
                detalhes.append({"call_id": call_id, "aviso": "sem revisões dos mentores; ignorada"})
                continue
            novos = call.avaliacao_atual.desvios
            usados: set[int] = set()
            for g in gabarito:
                par = next((d for d in novos if d.id not in usados
                            and _correspondem(g.etapa, g.inicio_s, g.fim_s, d.etapa, d.inicio_s, d.fim_s)), None)
                if par:
                    usados.add(par.id)
                    por_etapa[g.etapa]["vp"] += 1
                else:
                    por_etapa[g.etapa]["fn"] += 1
            for d in novos:
                if d.id not in usados:
                    por_etapa[d.etapa]["fp"] += 1
            detalhes.append({"call_id": call_id, "gabarito": len(gabarito), "apontados": len(novos),
                             "acertos": len(usados), "avaliacao_id": call.avaliacao_atual.id})
    return {**_resumo(por_etapa), "calls": detalhes}
