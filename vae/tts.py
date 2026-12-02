"""Text-to-speech: the simulated caller's voice and the agent's reply voice.

Backed by sherpa-onnx, so Piper (VITS) and Kokoro voices run locally on CPU.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import sherpa_onnx

from .models import MODELS_DIR, REGISTRY, download, model_dir

# Kokoro v0.19 speaker ids (see the model's README): 0 af, 1 af_bella, 2 af_nicole,
# 3 af_sarah, 4 af_sky, 5 am_adam, 6 am_michael, 7 bf_emma, 8 bf_isabella,
# 9 bm_george, 10 bm_lewis.


@dataclass(frozen=True)
class Voice:
    """A named voice: a TTS model plus a speaker id. Config form: 'kokoro:3' or 'piper-amy'."""

    model: str
    speaker: int = 0

    @classmethod
    def parse(cls, spec: str) -> "Voice":
        model, _, sid = spec.partition(":")
        return cls(model, int(sid) if sid else 0)

    @property
    def name(self) -> str:
        return f"{self.model}:{self.speaker}" if self.speaker else self.model


def _threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


@lru_cache(maxsize=None)
def load(model: str, root: Path = MODELS_DIR) -> sherpa_onnx.OfflineTts:
    spec = REGISTRY[model]
    if spec.kind != "tts":
        raise ValueError(f"{model} is not a TTS model")
    d = download(model, root)
    if spec.family == "piper":
        onnx = next(p for p in d.glob("*.onnx"))
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(onnx), tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"))
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=_threads())
    elif spec.family == "kokoro":
        kokoro = sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(d / "model.int8.onnx"), voices=str(d / "voices.bin"),
            tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"))
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(kokoro=kokoro, num_threads=_threads())
    else:
        raise ValueError(f"unsupported TTS family {spec.family}")
    cfg = sherpa_onnx.OfflineTtsConfig(model=model_cfg, max_num_sentences=1)
    if not cfg.validate():
        raise RuntimeError(f"invalid TTS config for {model} in {model_dir(model, root)}")
    return sherpa_onnx.OfflineTts(cfg)


@dataclass
class Speech:
    samples: np.ndarray
    sample_rate: int
    first_audio_s: float    # time until the first sentence's audio was ready
    total_s: float

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


def synthesize(text: str, voice: Voice, root: Path = MODELS_DIR) -> Speech:
    """Synthesize text, timing how long the first sentence takes (streaming TTFA)."""
    tts = load(voice.model, root)
    start = time.perf_counter()
    first: list[float] = []

    def on_chunk(_samples, _progress) -> int:
        if not first:
            first.append(time.perf_counter() - start)
        return 1

    audio = tts.generate(text, sid=voice.speaker, speed=1.0, callback=on_chunk)
    total = time.perf_counter() - start
    samples = np.asarray(audio.samples, dtype=np.float32)
    return Speech(samples, audio.sample_rate, first[0] if first else total, total)
