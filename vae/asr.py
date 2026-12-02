"""Speech-to-text backends (all open models, run locally through sherpa-onnx)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import sherpa_onnx

from .channel import resample
from .models import MODELS_DIR, REGISTRY, download


def _threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _pick(d: Path, pattern: str) -> str:
    """Prefer an int8 file when a model ships both precisions."""
    hits = sorted(d.glob(pattern))
    int8 = [h for h in hits if ".int8." in h.name]
    chosen = (int8 or hits)
    if not chosen:
        raise FileNotFoundError(f"no {pattern} in {d}")
    return str(chosen[0])


@lru_cache(maxsize=None)
def load(model: str, root: Path = MODELS_DIR) -> sherpa_onnx.OfflineRecognizer:
    recognizer = _build(model, root)
    warm = recognizer.create_stream()                   # first decode is slow; keep it out of timings
    warm.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
    recognizer.decode_stream(warm)
    return recognizer


def _build(model: str, root: Path) -> sherpa_onnx.OfflineRecognizer:
    spec = REGISTRY[model]
    if spec.kind != "asr":
        raise ValueError(f"{model} is not an ASR model")
    d = download(model, root)
    n = _threads()
    if spec.family == "whisper":
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=_pick(d, "*encoder*.onnx"), decoder=_pick(d, "*decoder*.onnx"),
            tokens=_pick(d, "*tokens.txt"), language="en", task="transcribe", num_threads=n)
    if spec.family == "moonshine":
        return sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(d / "preprocess.onnx"), encoder=_pick(d, "encode*.onnx"),
            uncached_decoder=_pick(d, "uncached_decode*.onnx"),
            cached_decoder=_pick(d, "cached_decode*.onnx"),
            tokens=str(d / "tokens.txt"), num_threads=n)
    if spec.family == "parakeet":
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=_pick(d, "encoder*.onnx"), decoder=_pick(d, "decoder*.onnx"),
            joiner=_pick(d, "joiner*.onnx"), tokens=str(d / "tokens.txt"),
            num_threads=n, model_type="nemo_transducer")
    raise ValueError(f"unsupported ASR family {spec.family}")


@dataclass
class Transcript:
    text: str
    decode_s: float
    audio_s: float

    @property
    def rtf(self) -> float:
        """Real-time factor: decode time / audio duration (lower is faster)."""
        return self.decode_s / self.audio_s if self.audio_s else 0.0


def transcribe(samples: np.ndarray, sample_rate: int, model: str, root: Path = MODELS_DIR) -> Transcript:
    recognizer = load(model, root)
    audio_s = len(samples) / sample_rate
    # Models expect 16 kHz; upsampling phone audio adds no information back.
    x = resample(samples, sample_rate, 16000)
    # Pad with 0.3 s of silence so the last word isn't clipped by the decoder.
    padded = np.concatenate([x, np.zeros(4800, dtype=np.float32)])
    start = time.perf_counter()
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, padded)
    recognizer.decode_stream(stream)
    elapsed = time.perf_counter() - start
    return Transcript(stream.result.text.strip(), elapsed, audio_s)
