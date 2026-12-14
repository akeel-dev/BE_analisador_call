"""Etapa 5: verificar cada desvio na transcrição.

O LLM pode inventar minutos. Por isso o minuto NUNCA vem do modelo: o código procura o trecho
citado na transcrição e pega o tempo das palavras encontradas. Trecho não encontrado = desvio descartado.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from .texto import normalizar

LIMIAR_SIMILARIDADE = 0.80


@dataclass
class Localizacao:
    inicio: float
    fim: float
    falante: str
    trecho: str  # palavras originais da transcrição (não as do modelo)
    similaridade: float


@dataclass
class _Palavra:
    norm: str
    original: str
    indice_original: int
    inicio: float
    fim: float
    falante: str


def _palavras(segmentos: list[dict]) -> list[_Palavra]:
    lista = []
    indice = 0
    for seg in segmentos:
        for p in seg["palavras"]:
            for parte in normalizar(p["p"]).split():
                lista.append(_Palavra(parte, p["p"], indice, float(p["inicio"]), float(p["fim"]), seg["falante"]))
            indice += 1
    return lista


def _montar(janela: list[_Palavra], similaridade: float) -> Localizacao:
    originais: list[str] = []
    vistos: set[int] = set()
    for p in janela:  # uma palavra original pode ter virado várias normalizadas
        if p.indice_original not in vistos:
            vistos.add(p.indice_original)
            originais.append(p.original)
    falantes = [p.falante for p in janela]
    return Localizacao(
        inicio=janela[0].inicio,
        fim=janela[-1].fim,
        falante=max(set(falantes), key=falantes.count),
        trecho=" ".join(originais),
        similaridade=round(similaridade, 3),
    )


def localizar_trecho(segmentos: list[dict], trecho: str) -> Localizacao | None:
    alvo = normalizar(trecho).split()
    if len(alvo) < 2:
        return None
    palavras = _palavras(segmentos)
    normas = [p.norm for p in palavras]
    n = len(alvo)

    # 1) Correspondência exata
    for i in range(len(normas) - n + 1):
        if normas[i : i + n] == alvo:
            return _montar(palavras[i : i + n], 1.0)

    # 2) Correspondência aproximada (o modelo às vezes troca uma palavra ou a pontuação)
    texto_alvo = " ".join(alvo)
    iniciais = set(alvo[:3])
    melhor: tuple[float, int, int] | None = None
    for i, norma in enumerate(normas):
        if norma not in iniciais:
            continue
        for tamanho in {max(2, int(n * 0.8)), n, int(n * 1.2) + 1}:
            j = min(i + tamanho, len(normas))
            razao = SequenceMatcher(None, texto_alvo, " ".join(normas[i:j]), autojunk=False).ratio()
            if melhor is None or razao > melhor[0]:
                melhor = (razao, i, j)
    if melhor and melhor[0] >= LIMIAR_SIMILARIDADE:
        return _montar(palavras[melhor[1] : melhor[2]], melhor[0])
    return None


def trecho_no_tempo(segmentos: list[dict], segundo: float) -> dict | None:
    """Segmento falado no instante indicado (ou o mais próximo antes dele)."""
    anterior = None
    for seg in segmentos:
        if seg["inicio"] <= segundo <= seg["fim"]:
            return seg
        if seg["inicio"] <= segundo:
            anterior = seg
    return anterior or (segmentos[0] if segmentos else None)
