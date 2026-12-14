"""Utilidades de texto e de formato de transcrição."""

from __future__ import annotations

import re
import unicodedata

_NAO_PALAVRA = re.compile(r"[^\w\s]", re.UNICODE)


def normalizar(texto: str) -> str:
    """Minúsculas, sem acento, sem pontuação, espaços simples."""
    sem_acento = unicodedata.normalize("NFKD", texto)
    sem_acento = "".join(c for c in sem_acento if not unicodedata.combining(c))
    return " ".join(_NAO_PALAVRA.sub(" ", sem_acento.lower()).split())


def tokens(texto: str) -> list[str]:
    return normalizar(texto).split()


def mmss(segundos: float) -> str:
    segundos = max(0, int(round(segundos)))
    h, resto = divmod(segundos, 3600)
    m, s = divmod(resto, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def completar_palavras(segmentos: list[dict]) -> list[dict]:
    """Garante id, falante e tempo por palavra em cada segmento.

    Quando o reconhecedor não dá tempo por palavra, distribui as palavras igualmente
    dentro do segmento (precisão de segundos, suficiente para os cortes).
    """
    saida = []
    for i, seg in enumerate(segmentos):
        inicio, fim = float(seg["inicio"]), float(seg["fim"])
        palavras = seg.get("palavras")
        if not palavras:
            partes = seg["texto"].split()
            passo = (fim - inicio) / max(len(partes), 1)
            palavras = [
                {"p": p, "inicio": round(inicio + j * passo, 3), "fim": round(inicio + (j + 1) * passo, 3)}
                for j, p in enumerate(partes)
            ]
        saida.append(
            {
                "id": seg.get("id", i),
                "inicio": inicio,
                "fim": fim,
                "falante": seg.get("falante") or "FALANTE_0",
                "texto": seg["texto"].strip(),
                "palavras": palavras,
            }
        )
    return saida


def transcricao_para_prompt(segmentos: list[dict]) -> str:
    def linha(s: dict) -> str:
        notas = (s.get("voz") or {}).get("notas")
        return f"[{mmss(s['inicio'])}] {s['falante']}: {s['texto']}" + (f" {{voz: {notas}}}" if notas else "")

    return "\n".join(linha(s) for s in segmentos)
