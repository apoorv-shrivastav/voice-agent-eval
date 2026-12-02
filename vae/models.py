"""Registry of open speech models and a downloader.

Every model here is served from the sherpa-onnx GitHub releases, so the harness
needs no Hugging Face access and runs on CPU (Linux, macOS, Windows).
"""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
MODELS_DIR = Path("models")


@dataclass(frozen=True)
class ModelSpec:
    key: str          # name used in configs
    kind: str         # "asr" or "tts"
    family: str       # whisper | moonshine | parakeet | piper | kokoro
    archive: str      # file under RELEASES
    dirname: str      # folder the archive unpacks to
    size_mb: int
    notes: str = ""


REGISTRY: dict[str, ModelSpec] = {
    s.key: s
    for s in [
        # --- speech-to-text -------------------------------------------------
        ModelSpec("whisper-tiny.en", "asr", "whisper",
                  "asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2",
                  "sherpa-onnx-whisper-tiny.en", 118, "OpenAI Whisper tiny, English, 39M params"),
        ModelSpec("whisper-base.en", "asr", "whisper",
                  "asr-models/sherpa-onnx-whisper-base.en.tar.bz2",
                  "sherpa-onnx-whisper-base.en", 209, "OpenAI Whisper base, English, 74M params"),
        ModelSpec("moonshine-tiny", "asr", "moonshine",
                  "asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2",
                  "sherpa-onnx-moonshine-tiny-en-int8", 108, "Useful Sensors Moonshine tiny, int8, built for edge"),
        ModelSpec("parakeet-tdt-0.6b", "asr", "parakeet",
                  "asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
                  "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", 482, "NVIDIA Parakeet TDT 0.6B v2, int8"),
        # --- text-to-speech -------------------------------------------------
        ModelSpec("piper-amy", "tts", "piper",
                  "tts-models/vits-piper-en_US-amy-low.tar.bz2",
                  "vits-piper-en_US-amy-low", 67, "US English, female"),
        ModelSpec("piper-ryan", "tts", "piper",
                  "tts-models/vits-piper-en_US-ryan-medium.tar.bz2",
                  "vits-piper-en_US-ryan-medium", 67, "US English, male"),
        ModelSpec("piper-alan", "tts", "piper",
                  "tts-models/vits-piper-en_GB-alan-medium.tar.bz2",
                  "vits-piper-en_GB-alan-medium", 67, "British English, male"),
        ModelSpec("kokoro", "tts", "kokoro",
                  "tts-models/kokoro-int8-en-v0_19.tar.bz2",
                  "kokoro-int8-en-v0_19", 103, "Kokoro 82M, int8, 11 English voices"),
    ]
}


def model_dir(key: str, root: Path = MODELS_DIR) -> Path:
    spec = REGISTRY[key]
    return root / spec.dirname


def is_downloaded(key: str, root: Path = MODELS_DIR) -> bool:
    return model_dir(key, root).is_dir()


def download(key: str, root: Path = MODELS_DIR, quiet: bool = False) -> Path:
    """Download and unpack one model; a no-op if it is already there."""
    if key not in REGISTRY:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(sorted(REGISTRY))}")
    spec = REGISTRY[key]
    target = model_dir(key, root)
    if target.is_dir():
        return target
    root.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASES}/{spec.archive}"
    archive = root / Path(spec.archive).name
    if not quiet:
        print(f"  downloading {key} (~{spec.size_mb} MB) ...", flush=True)
    tmp = archive.with_suffix(archive.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(archive)
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(root, filter="data")
    archive.unlink()
    if not target.is_dir():
        raise RuntimeError(f"{archive.name} did not unpack to {target}")
    return target
