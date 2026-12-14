"""Sinais da voz medidos no áudio (CPU, Praat via parselmouth): ritmo, pausas, tom, volume, vícios e interrupções.

Cada segmento ganha o campo "voz" com os números e, em "notas", só o que foge da média de quem fala.
As notas vão para o prompt; o LLM as interpreta como indícios de pressa, hesitação ou insegurança.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import median

import numpy as np
import parselmouth  # type: ignore

from .texto import tokens

VICIOS = ("ne", "tipo", "ahn", "ah", "eh", "hum", "ee", "eee", "ha")
PAUSA_LONGA_S = 1.0
ENTRADA_SEM_PAUSA_S = 0.15


def _semitons(hz: float, referencia: float) -> float:
    return 12 * math.log2(hz / referencia)


def _janela(tempos: np.ndarray, valores: np.ndarray, inicio: float, fim: float) -> np.ndarray:
    a, b = np.searchsorted(tempos, [inicio, fim])
    return valores[a:b]


def _medidas(segmento: dict, tempos_tom, tons, tempos_vol, volumes) -> dict:  # noqa: ANN001
    inicio, fim = segmento["inicio"], segmento["fim"]
    palavras = segmento["palavras"]
    duracao = max(fim - inicio, 0.01)
    tom = [float(f) for f in _janela(tempos_tom, tons, inicio, fim) if f > 0]
    vol = [float(v) for v in _janela(tempos_vol, volumes, inicio, fim)]
    tom_mediano = median(tom) if tom else None
    return {
        "ppm": round(len(palavras) / duracao * 60) if duracao >= 2 and len(palavras) >= 5 else None,
        "pausas": sum(1 for a, b in zip(palavras, palavras[1:]) if b["inicio"] - a["fim"] > PAUSA_LONGA_S),
        "tom_hz": round(tom_mediano) if tom_mediano else None,
        "variacao_tom_st": round(
            median(abs(_semitons(f, tom_mediano)) for f in tom), 2
        ) if tom_mediano and len(tom) >= 20 else None,
        "volume_db": round(median(vol), 1) if vol else None,
        "vicios": [t for t in tokens(segmento["texto"]) if t in VICIOS],
    }


def _notas(m: dict, base: dict, duracao: float, sem_pausa: bool) -> str:
    notas = []
    if m["ppm"] and base["ppm"] and abs(m["ppm"] / base["ppm"] - 1) >= 0.2:
        notas.append(f"ritmo {m['ppm'] / base['ppm'] - 1:+.0%} da média")
    if m["tom_hz"] and base["tom_hz"] and abs(_semitons(m["tom_hz"], base["tom_hz"])) >= 2:
        notas.append(f"tom {_semitons(m['tom_hz'], base['tom_hz']):+.1f} semitons da média")
    if m["variacao_tom_st"] is not None and duracao >= 8 and m["variacao_tom_st"] < 1.0:
        notas.append("voz monótona")
    if m["volume_db"] and base["volume_db"] and abs(m["volume_db"] - base["volume_db"]) >= 4:
        notas.append(f"volume {m['volume_db'] - base['volume_db']:+.0f} dB da média")
    if m["pausas"]:
        notas.append(f"{m['pausas']} pausa(s) de mais de {PAUSA_LONGA_S:.0f}s")
    if m["vicios"]:
        notas.append("vícios: " + ", ".join(sorted(set(m["vicios"]))) + f" ({len(m['vicios'])}x)")
    if sem_pausa:
        notas.append("começou a falar sem esperar o outro terminar")
    return "; ".join(notas)


def anotar(audio: Path, segmentos: list[dict]) -> list[dict]:
    """Devolve os segmentos com o campo "voz"; a média de referência é a de cada falante na própria call."""
    som = parselmouth.Sound(str(audio))
    tom = som.to_pitch(time_step=0.02, pitch_floor=75, pitch_ceiling=500)
    intensidade = som.to_intensity(time_step=0.02)
    tempos_tom, tons = tom.xs(), tom.selected_array["frequency"]
    tempos_vol, volumes = intensidade.xs(), intensidade.values[0]

    medidas = [_medidas(s, tempos_tom, tons, tempos_vol, volumes) for s in segmentos]
    bases = {}
    for falante in {s["falante"] for s in segmentos}:
        do_falante = [m for m, s in zip(medidas, segmentos) if s["falante"] == falante]
        bases[falante] = {
            chave: median(valores) if (valores := [m[chave] for m in do_falante if m[chave]]) else None
            for chave in ("ppm", "tom_hz", "volume_db")
        }

    saida = []
    for i, (s, m) in enumerate(zip(segmentos, medidas)):
        anterior = segmentos[i - 1] if i else None
        sem_pausa = bool(
            anterior and anterior["falante"] != s["falante"] and s["inicio"] - anterior["fim"] < ENTRADA_SEM_PAUSA_S
        )
        notas = _notas(m, bases[s["falante"]], s["fim"] - s["inicio"], sem_pausa)
        saida.append({**s, "voz": {**m, "sem_pausa": sem_pausa, "notas": notas}})
    return saida
