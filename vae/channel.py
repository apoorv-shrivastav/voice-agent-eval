"""Simulate what a phone line does to a caller's voice.

Order of effects, as on a real call: background noise at the caller's end, then
the telephone band (300-3400 Hz), then 8 kHz sampling, then the G.711 mu-law
codec used by most phone networks.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class Channel:
    name: str
    kind: str = "clean"            # "clean" or "phone"
    snr_db: float | None = None    # None = no added noise
    noise: str = "pink"            # "pink" (street/cafe-like) or "white"

    @property
    def noisy(self) -> bool:
        return self.snr_db is not None


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return signal.resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise via spectral shaping of white noise."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.arange(len(spec))
    freqs[0] = 1
    spec /= np.sqrt(freqs)
    pink = np.fft.irfft(spec, n)
    return pink / (np.std(pink) + 1e-12)


def _speech_power(x: np.ndarray) -> float:
    """Mean power over the louder half of 20 ms frames, so pauses don't dilute it."""
    frame = max(1, len(x) // 200)
    frames = x[: len(x) // frame * frame].reshape(-1, frame)
    power = (frames**2).mean(axis=1)
    active = power[power >= np.median(power)]
    return float(active.mean()) if active.size else float((x**2).mean())


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator, kind: str = "pink") -> np.ndarray:
    noise = _pink_noise(len(x), rng) if kind == "pink" else rng.standard_normal(len(x))
    p_speech = _speech_power(x)
    p_noise = float((noise**2).mean())
    scale = np.sqrt(p_speech / (p_noise * 10 ** (snr_db / 10)))
    return (x + scale * noise).astype(np.float32)


def mu_law(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711 mu-law: compress to 8 bits and expand back (quantization is the loss)."""
    x = np.clip(x, -1.0, 1.0)
    compressed = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quantized = np.round((compressed + 1) / 2 * mu) / mu * 2 - 1
    return (np.sign(quantized) * np.expm1(np.abs(quantized) * np.log1p(mu)) / mu).astype(np.float32)


def apply(x: np.ndarray, sr: int, channel: Channel, seed: int = 0) -> tuple[np.ndarray, int]:
    """Return (samples, sample_rate) as the agent's speech recognizer would hear them."""
    rng = np.random.default_rng(seed)
    y = x.astype(np.float32)
    peak = np.max(np.abs(y)) or 1.0
    y = 0.5 * y / peak                                   # consistent input level
    if channel.noisy:
        y = add_noise(y, channel.snr_db, rng, channel.noise)
    if channel.kind == "clean":
        return resample(y, sr, 16000), 16000
    if channel.kind != "phone":
        raise ValueError(f"unknown channel kind {channel.kind!r}")
    sos = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, y).astype(np.float32)
    y = resample(y, sr, 8000)
    y = y / (np.max(np.abs(y)) or 1.0) * 0.7            # phone networks normalize levels
    return mu_law(y), 8000
