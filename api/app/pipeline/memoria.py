"""Memória de correções: busca os casos revisados pelos mentores mais parecidos com a call atual.

Esses casos entram no prompt como exemplos. É assim que a IA "aprende" sem ser retreinada.

A similaridade aqui é lexical (TF-IDF com cosseno), em Python puro, para rodar em qualquer banco.
Em produção com muitos casos, troque por embeddings no Postgres com pgvector.
"""

from __future__ import annotations

import math
from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import Call, Revisao
from .texto import tokens

# Palavras muito comuns que não ajudam a comparar trechos
_PARADAS = set(
    "a o e de do da dos das que em um uma para com no na nos nas por se mais mas como eu voce ce "
    "isso esse essa ai la ja nao sim ne entao tipo assim tem ter ta to foi ser vai pra pro os as ao "
    "me te lhe meu minha seu sua gente a gente".split()
)

# Peso por veredito: casos em que a IA errou ensinam mais que os acertos
_PESO_VEREDITO = {"faltou": 1.5, "discordo": 1.4, "outra_coisa": 1.2, "concordo": 1.0}

DESCRICAO_VEREDITO = {
    "faltou": "Desvio real que a IA NÃO tinha apontado (o mentor marcou).",
    "discordo": "A IA apontou como desvio, mas o mentor disse que NÃO é desvio.",
    "outra_coisa": "Desvio real, mas a IA errou a etapa ou a gravidade; abaixo está a classificação correta.",
    "concordo": "Desvio apontado pela IA e confirmado pelo mentor.",
}


def _vetor(texto: str) -> Counter:
    return Counter(t for t in tokens(texto) if t not in _PARADAS and len(t) > 2)


def _cosseno(a: Counter, b: Counter, idf: dict[str, float]) -> float:
    comuns = set(a) & set(b)
    if not comuns:
        return 0.0
    produto = sum(a[t] * b[t] * idf.get(t, 1.0) ** 2 for t in comuns)
    norma_a = math.sqrt(sum((v * idf.get(t, 1.0)) ** 2 for t, v in a.items()))
    norma_b = math.sqrt(sum((v * idf.get(t, 1.0)) ** 2 for t, v in b.items()))
    return produto / (norma_a * norma_b) if norma_a and norma_b else 0.0


def casos_parecidos(
    sessao: Session,
    segmentos: list[dict],
    call_id: int,
    rubrica_versao: str,
    limite: int,
    max_por_etapa: int = 2,
) -> list[Revisao]:
    if limite <= 0:
        return []
    candidatos = list(
        sessao.scalars(
            select(Revisao)
            .join(Call, Revisao.call_id == Call.id)
            .where(Call.holdout.is_(False), Revisao.call_id != call_id)
        )
    )
    if not candidatos:
        return []

    vetores = {r.id: _vetor(f"{r.trecho} {r.comentario or ''}") for r in candidatos}
    documentos = len(vetores) + 1
    frequencia = Counter(t for v in vetores.values() for t in v)
    idf = {t: math.log(documentos / (1 + f)) + 1 for t, f in frequencia.items()}
    alvo = _vetor(" ".join(s["texto"] for s in segmentos))

    pontuados = []
    for r in candidatos:
        nota = _cosseno(vetores[r.id], alvo, idf) * _PESO_VEREDITO.get(r.veredito, 1.0)
        if r.rubrica_versao == rubrica_versao:
            nota *= 1.1
        pontuados.append((nota, r.id, r))
    pontuados.sort(key=lambda x: (-x[0], -x[1]))

    escolhidos: list[Revisao] = []
    por_etapa: Counter = Counter()
    for _, _, r in pontuados:
        if por_etapa[r.etapa] >= max_por_etapa:
            continue
        escolhidos.append(r)
        por_etapa[r.etapa] += 1
        if len(escolhidos) >= limite:
            break
    return escolhidos


def exemplos_para_prompt(casos: list[Revisao]) -> str:
    if not casos:
        return "(Ainda não há casos revisados pelos mentores.)"
    blocos = []
    for r in casos:
        linhas = [
            f"Caso {r.id} · etapa: {r.etapa} · gravidade: {r.gravidade}",
            f"Veredito do mentor: {DESCRICAO_VEREDITO.get(r.veredito, r.veredito)}",
            f'Trecho: "{r.trecho}"',
        ]
        if r.comentario:
            linhas.append(f"Comentário do mentor: {r.comentario}")
        blocos.append("\n".join(linhas))
    return "\n\n".join(blocos)
