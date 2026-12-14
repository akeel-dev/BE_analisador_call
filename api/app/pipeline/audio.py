"""Etapa 1: extrair o áudio do vídeo e medir a duração (ffmpeg/ffprobe)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def duracao_s(arquivo: Path) -> float:
    saida = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(arquivo)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return float(json.loads(saida)["format"]["duration"])


def extrair_audio(video: Path, destino: Path) -> Path:
    """WAV 16 kHz mono: o formato que Whisper, Parakeet e pyannote esperam."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destino)],
        check=True,
    )
    return destino
