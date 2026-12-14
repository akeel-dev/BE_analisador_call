"""Etapa 6: cortar os trechos críticos e montar o vídeo resumido.

Para cada desvio: um cartão de poucos segundos (minuto, etapa, o que aconteceu, o esperado)
e depois o trecho da call, com contexto antes e depois, e uma faixa no topo. Tudo com ffmpeg.

Os cartões aqui são simples (texto sobre fundo liso). Para cartões com layout e animação,
o próximo passo é gerar cada cartão com HyperFrames e concatenar do mesmo jeito.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from ..config import config
from .audio import duracao_s
from .texto import mmss

LARGURA, ALTURA, FPS = 1280, 720, 30
FUNDO = "0x1d2433"
DESTAQUE = "0xf5b942"
ROTULO_GRAVIDADE = {"baixa": "baixa", "media": "média", "alta": "alta"}
CODIFICACAO = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
               "-r", str(FPS), "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]


@dataclass
class ItemCorte:
    inicio: float
    fim: float
    etapa: str
    gravidade: str
    problema: str
    esperado: str
    nota_extra: str | None = None  # ex.: comentário do mentor


def _esc(caminho: Path | str) -> str:
    """Escapa um caminho para uso dentro de um filtro do ffmpeg."""
    return str(caminho).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _fonte() -> str:
    return f"fontfile='{_esc(config.fonte)}':" if config.fonte else ""


def _texto(pasta: Path, nome: str, conteudo: str) -> Path:
    arquivo = pasta / f"{nome}.txt"
    arquivo.write_text(conteudo, encoding="utf-8")
    return arquivo


def _drawtext(arquivo: Path, x: str, y: str, tamanho: int, cor: str = "white", extra: str = "") -> str:
    return (f"drawtext={_fonte()}textfile='{_esc(arquivo)}':expansion=none:fontcolor={cor}:"
            f"fontsize={tamanho}:line_spacing=12:x={x}:y={y}{extra}")


def _tem_audio(video: Path) -> bool:
    saida = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout
    return bool(json.loads(saida).get("streams"))


def _rodar(args: list[str]) -> None:
    resultado = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True)
    if resultado.returncode != 0:
        raise RuntimeError(f"ffmpeg falhou: {resultado.stderr[-1500:]}")


def _cartao(pasta: Path, nome: str, blocos: list[tuple[str, int, str]], duracao: float) -> Path:
    """blocos: (texto, tamanho da fonte, cor). Empilhados de cima para baixo."""
    filtros, y = [], 90
    for i, (texto, tamanho, cor) in enumerate(blocos):
        if not texto:
            continue
        largura_chars = int(1100 / (tamanho * 0.56))
        quebrado = "\n".join(textwrap.fill(par, largura_chars) for par in texto.split("\n"))
        filtros.append(_drawtext(_texto(pasta, f"{nome}_{i}", quebrado), "90", str(y), tamanho, cor))
        y += (quebrado.count("\n") + 1) * (tamanho + 12) + 28
    saida = pasta / f"{nome}.mp4"
    _rodar([
        "-f", "lavfi", "-i", f"color=c={FUNDO}:s={LARGURA}x{ALTURA}:d={duracao}:r={FPS}",
        "-f", "lavfi", "-t", str(duracao), "-i", "anullsrc=r=48000:cl=stereo",
        "-vf", ",".join(filtros) if filtros else "null", "-shortest", *CODIFICACAO, str(saida),
    ])
    return saida


def _trecho(pasta: Path, nome: str, video: Path, com_audio: bool, item: ItemCorte, total: float) -> Path:
    a = max(0.0, item.inicio - config.contexto_antes_s)
    b = min(total, item.fim + config.contexto_depois_s)
    faixa = _texto(pasta, f"{nome}_faixa", f"{mmss(item.inicio)}  ·  {item.etapa}  ·  gravidade {ROTULO_GRAVIDADE.get(item.gravidade, item.gravidade)}")
    aviso = _texto(pasta, f"{nome}_aviso", "momento do desvio")
    filtros = [
        f"scale={LARGURA}:{ALTURA}:force_original_aspect_ratio=decrease",
        f"pad={LARGURA}:{ALTURA}:(ow-iw)/2:(oh-ih)/2:color=black",
        "setsar=1",
        "drawbox=x=0:y=0:w=iw:h=64:color=black@0.65:t=fill",
        _drawtext(faixa, "24", "18", 28),
        _drawtext(aviso, "w-tw-24", "18", 28, DESTAQUE,
                  f":enable='between(t,{item.inicio - a:.2f},{item.fim - a:.2f})'"),
    ]
    entradas = ["-ss", f"{a:.2f}", "-t", f"{b - a:.2f}", "-i", str(video)]
    mapa = ["-map", "0:v:0"]
    if com_audio:
        mapa += ["-map", "0:a:0"]
    else:
        entradas += ["-f", "lavfi", "-t", f"{b - a:.2f}", "-i", "anullsrc=r=48000:cl=stereo"]
        mapa += ["-map", "1:a:0"]
    saida = pasta / f"{nome}.mp4"
    _rodar([*entradas, "-vf", ",".join(filtros), *mapa, "-shortest", *CODIFICACAO, str(saida)])
    return saida


def montar_resumo(video: Path, itens: list[ItemCorte], destino: Path, titulo: str) -> Path:
    total = duracao_s(video)
    com_audio = _tem_audio(video)
    itens = sorted(itens, key=lambda i: i.inicio)
    with tempfile.TemporaryDirectory(prefix="resumo_") as tmp:
        pasta = Path(tmp)
        partes = []
        n = len(itens)
        subtitulo = (f"{n} momento{'s' if n != 1 else ''} fora do framework" if n
                     else "Nenhum desvio do framework nesta call")
        partes.append(_cartao(pasta, "abertura", [(titulo, 44, "white"), (subtitulo, 32, DESTAQUE)],
                              config.duracao_cartao_s))
        for k, item in enumerate(itens):
            blocos = [
                (f"{k + 1}/{n}  ·  {mmss(item.inicio)}  ·  {item.etapa}  ·  gravidade {ROTULO_GRAVIDADE.get(item.gravidade, item.gravidade)}", 34, DESTAQUE),
                ("O que aconteceu: " + item.problema, 30, "white"),
                ("O esperado: " + item.esperado, 30, "0xb8c4d6"),
            ]
            if item.nota_extra:
                blocos.append(("Mentor: " + item.nota_extra, 28, "0x9fe0b5"))
            duracao_cartao = config.duracao_cartao_s + (2 if item.nota_extra else 0)
            partes.append(_cartao(pasta, f"cartao_{k}", blocos, duracao_cartao))
            partes.append(_trecho(pasta, f"trecho_{k}", video, com_audio, item, total))

        lista = pasta / "lista.txt"
        linhas = ("file '" + str(p).replace("\\", "/").replace("'", "'\\''") + "'\n" for p in partes)
        lista.write_text("".join(linhas), encoding="utf-8")
        destino.parent.mkdir(parents=True, exist_ok=True)
        _rodar(["-f", "concat", "-safe", "0", "-i", str(lista), "-c", "copy", "-movflags", "+faststart", str(destino)])
    return destino
