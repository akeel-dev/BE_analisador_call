"""Etapas 2 e 3: transcrição com tempo por palavra e diarização (quem fala).

Três modos (variável TRANSCRICAO):
- fixture: usa a transcrição em JSON enviada junto com o vídeo. Serve para demonstração e testes,
  sem GPU e sem baixar modelos.
- parakeet: NVIDIA Parakeet TDT 0.6B v3 (pip install "nemo_toolkit[asr]").
- faster_whisper: Whisper via faster-whisper (pip install faster-whisper).

Com DIARIZACAO=true, o pyannote separa os falantes e cada palavra recebe o falante de maior sobreposição.
Os imports pesados ficam dentro das funções para a API subir sem essas bibliotecas instaladas.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from ..config import config
from .texto import completar_palavras

# Pausa (s) que quebra um segmento mesmo sem troca de falante
PAUSA_NOVO_SEGMENTO = 1.2


class ErroTranscricao(RuntimeError):
    pass


def transcrever(audio: Path, fixture: Path | None = None, ao_avancar=None) -> tuple[list[dict], str]:  # noqa: ANN001
    """Devolve (segmentos, nome_do_modelo). ao_avancar(fração de 0 a 1) é chamado durante o faster-whisper."""
    modo = config.transcricao
    if modo == "fixture":
        if fixture is None or not fixture.exists():
            raise ErroTranscricao(
                "TRANSCRICAO=fixture exige o JSON de transcrição enviado junto com o vídeo. "
                "Para transcrever áudio de verdade, use TRANSCRICAO=parakeet ou TRANSCRICAO=faster_whisper."
            )
        return _ler_fixture(fixture), "fixture"
    if modo == "parakeet":
        palavras = _parakeet(audio)
        nome = config.parakeet_modelo
    elif modo == "faster_whisper":
        palavras = _faster_whisper(audio, ao_avancar)
        nome = f"faster-whisper/{config.whisper_modelo}"
    elif modo == "mlx_whisper":
        palavras = _mlx_whisper(audio, ao_avancar)
        nome = f"mlx-whisper/{config.whisper_mlx_modelo.split('/')[-1]}"
    else:
        raise ErroTranscricao(f"TRANSCRICAO desconhecida: {modo}")

    if config.diarizacao:
        turnos = _diarizar(audio)
        _atribuir_falantes(palavras, turnos)
        nome += " + pyannote"
    return _agrupar_em_segmentos(palavras), nome


def _ler_fixture(caminho: Path) -> list[dict]:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    segmentos = dados["segmentos"] if isinstance(dados, dict) else dados
    return completar_palavras(segmentos)


# ---------- Reconhecedores ----------


@lru_cache(maxsize=1)
def _modelo_parakeet():
    import nemo.collections.asr as nemo_asr  # type: ignore

    modelo = nemo_asr.models.ASRModel.from_pretrained(model_name=config.parakeet_modelo)
    # Atenção local: permite áudios longos (até ~3 h) em vez do limite de ~24 min da atenção completa.
    modelo.change_attention_model("rel_pos_local_attn", [256, 256])
    return modelo


def _parakeet(audio: Path) -> list[dict]:
    saida = _modelo_parakeet().transcribe([str(audio)], timestamps=True)
    hipotese = saida[0]
    return [
        {"p": w["word"], "inicio": float(w["start"]), "fim": float(w["end"]), "falante": "FALANTE_0"}
        for w in hipotese.timestamp["word"]
    ]


@lru_cache(maxsize=1)
def _modelo_whisper():
    from faster_whisper import WhisperModel  # type: ignore

    try:
        import torch  # type: ignore

        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        dispositivo = "cpu"
    tipo = "float16" if dispositivo == "cuda" else "int8"
    return WhisperModel(config.whisper_modelo, device=dispositivo, compute_type=tipo)


def _ler_wav(audio: Path):  # noqa: ANN202
    """WAV 16 kHz mono 16 bits (o que audio.extrair_audio gera) como float32 em [-1, 1].

    Entregar as amostras prontas evita o decodificador PyAV do faster-whisper, que quebra com o PyAV 19+.
    """
    import wave

    import numpy as np

    with wave.open(str(audio), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ErroTranscricao(f"Áudio deveria ser WAV 16 kHz mono 16 bits: {audio}")
        bruto = w.readframes(w.getnframes())
    return np.frombuffer(bruto, dtype=np.int16).astype(np.float32) / 32768.0


def _faster_whisper(audio: Path, ao_avancar=None) -> list[dict]:  # noqa: ANN001
    segmentos, info = _modelo_whisper().transcribe(_ler_wav(audio), language="pt", word_timestamps=True, vad_filter=True)
    palavras = []
    for seg in segmentos:  # gerador: cada frase sai quando fica pronta
        if ao_avancar and info.duration:
            ao_avancar(min(1.0, seg.end / info.duration))
        for j, w in enumerate(seg.words or []):
            # "quebra": cada frase do Whisper abre um segmento novo, para a troca de falante não cair no meio de um.
            palavras.append({"p": w.word.strip(), "inicio": float(w.start), "fim": float(w.end),
                             "falante": "FALANTE_0", "quebra": j == 0})
    return palavras


class _BarraDeProgresso:
    """Fica no lugar do tqdm do mlx-whisper (a única forma de ele contar quanto já transcreveu)."""

    def __init__(self, total: int, ao_avancar) -> None:  # noqa: ANN001
        self.total, self.feito, self.ao_avancar = max(total, 1), 0, ao_avancar

    def __enter__(self):  # noqa: ANN204
        return self

    def __exit__(self, *_) -> None:  # noqa: ANN002
        pass

    def update(self, n: int) -> None:
        self.feito += n
        if self.ao_avancar:
            self.ao_avancar(min(1.0, self.feito / self.total))


def _mlx_whisper(audio: Path, ao_avancar=None) -> list[dict]:  # noqa: ANN001
    import importlib

    import mlx_whisper  # type: ignore

    # "mlx_whisper.transcribe" é também o nome da função exportada; import_module devolve o módulo.
    modulo = importlib.import_module("mlx_whisper.transcribe")

    # shortcut: troca o tqdm do módulo enquanto transcreve (uma call por vez, pela trava do orquestrador);
    # rever se o mlx-whisper ganhar um callback de progresso.
    tqdm_original = modulo.tqdm
    modulo.tqdm = SimpleNamespace(tqdm=lambda total, **_: _BarraDeProgresso(total, ao_avancar))
    try:
        resultado = mlx_whisper.transcribe(
            _ler_wav(audio),
            path_or_hf_repo=config.whisper_mlx_modelo,
            language="pt",
            word_timestamps=True,
            verbose=False,
            # Sem herdar o texto anterior o Whisper entra menos em laços de repetição em calls longas.
            condition_on_previous_text=False,
        )
    finally:
        modulo.tqdm = tqdm_original
    palavras = []
    for seg in resultado["segments"]:
        for j, w in enumerate(seg.get("words") or []):
            palavras.append({"p": w["word"].strip(), "inicio": float(w["start"]), "fim": float(w["end"]),
                             "falante": "FALANTE_0", "quebra": j == 0})
    return [p for p in palavras if p["p"]]


# ---------- Diarização ----------


@lru_cache(maxsize=1)
def _pipeline_pyannote():
    from pyannote.audio import Pipeline  # type: ignore

    if not config.hf_token:
        raise ErroTranscricao("DIARIZACAO=true exige HF_TOKEN (e aceitar os termos do modelo no Hugging Face).")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=config.hf_token)
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except ImportError:
        pass
    return pipeline


def _diarizar(audio: Path) -> list[tuple[float, float, str]]:
    saida = _pipeline_pyannote()(str(audio))
    # pyannote 4.x devolve um objeto com .speaker_diarization; a 3.x devolve a Annotation direto.
    anotacao = getattr(saida, "speaker_diarization", saida)
    if hasattr(anotacao, "itertracks"):
        return [(t.start, t.end, rotulo) for t, _, rotulo in anotacao.itertracks(yield_label=True)]
    return [(t.start, t.end, rotulo) for t, rotulo in anotacao]


def _atribuir_falantes(palavras: list[dict], turnos: list[tuple[float, float, str]]) -> None:
    for p in palavras:
        melhor, sobreposicao = None, 0.0
        for inicio, fim, rotulo in turnos:
            s = min(p["fim"], fim) - max(p["inicio"], inicio)
            if s > sobreposicao:
                melhor, sobreposicao = rotulo, s
        if melhor:
            p["falante"] = melhor


def _agrupar_em_segmentos(palavras: list[dict]) -> list[dict]:
    segmentos: list[dict] = []
    atual: dict | None = None
    for p in palavras:
        novo = (
            atual is None
            or p["falante"] != atual["falante"]
            or p["inicio"] - atual["fim"] > PAUSA_NOVO_SEGMENTO
            or p.get("quebra", False)
        )
        if novo:
            atual = {"inicio": p["inicio"], "fim": p["fim"], "falante": p["falante"], "palavras": []}
            segmentos.append(atual)
        atual["palavras"].append({"p": p["p"], "inicio": p["inicio"], "fim": p["fim"]})
        atual["fim"] = p["fim"]
    for i, s in enumerate(segmentos):
        s["id"] = i
        s["texto"] = " ".join(w["p"] for w in s["palavras"])
    return completar_palavras(segmentos)
