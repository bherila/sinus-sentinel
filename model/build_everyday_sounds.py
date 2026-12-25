#!/usr/bin/env python3
"""Build crates/core/assets/everyday_sounds.bin: what ordinary sounds have in
common to YAMNet, so taught classes can be told apart from them (docs/SPEC.md §5
Phase B-lite).

The asset holds no audio and no per-clip data. It is 33 vectors of 1024
little-endian f32: the mean of the clips' normalized YAMNet embeddings, then the
32 orthonormal directions along which those embeddings vary most.

The clips are listed by id, with their licence (CC0), in everyday_sounds_clips.txt.
They are downloaded one by one from a mirror of FSD50K (Fonseca et al.,
https://zenodo.org/records/4060432) and cached.

The asset belongs to one set of YAMNet weights. Rebuild it if model/yamnet.onnx is
ever converted from others.

Usage:
    pip install -r model/requirements-head.txt
    python model/build_everyday_sounds.py [--model model/yamnet.onnx]
        [--output crates/core/assets/everyday_sounds.bin] [--cache-dir DIR]
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr

MODEL_DIR = Path(__file__).resolve().parent
CLIP_LIST = MODEL_DIR / "everyday_sounds_clips.txt"
CLIP_URL = (
    "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/"
    "ccf1acaff12f3f4a4c10052dddafbb6d22152c9b/clips/dev/{}.wav"
)

DIRECTIONS = 32
SAMPLE_RATE = 16_000
MAX_CLIP_S = 10
# A quiet room around and under each clip, as the detector would hear it. Digital
# silence is something no microphone produces.
ROOM_DBFS = -65.0
ROOM_S = 0.5
# Windows this far below the clip's loudest 50 ms hold the room, not the sound.
QUIET_DB = 20.0

# The log-mel recipe of crates/core/src/mel.rs.
FRAME, FFT, HOP, BANDS, PATCH, PATCH_HOP = 400, 512, 160, 64, 96, 50


def filterbank() -> np.ndarray:
    def mel(hz):
        return 1127.0 * np.log1p(np.asarray(hz) / 700.0)

    bins = mel(np.linspace(0, SAMPLE_RATE / 2, FFT // 2 + 1))
    edges = np.linspace(mel(125.0), mel(7500.0), BANDS + 2)
    rising = (bins[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - bins[:, None]) / (edges[2:] - edges[1:-1])
    weights = np.maximum(0.0, np.minimum(rising, falling))
    weights[0] = 0.0
    return weights


FILTERBANK = filterbank()
WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)


def patches(samples: np.ndarray) -> np.ndarray:
    """Log-mel patches, shape (n, 96, 64), of the windows that hold the sound."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP]
    log_mel = np.log(np.abs(np.fft.rfft(frames * WINDOW, FFT)) @ FILTERBANK + 0.001)
    hops = samples[: len(samples) // 800 * 800].reshape(-1, 800)
    level = 20 * np.log10(np.sqrt((hops**2).mean(1)) + 1e-9)
    out = []
    for start in range(0, len(log_mel) - PATCH + 1, PATCH_HOP):
        first = start * HOP // 800
        if level[first : first + PATCH * HOP // 800].max() >= level.max() - QUIET_DB:
            out.append(log_mel[start : start + PATCH])
    return np.asarray(out, dtype=np.float32).reshape(-1, PATCH, BANDS)


def fetch(clip: str, cache: Path) -> bytes:
    path = cache / f"{clip}.wav"
    if not path.exists():
        for attempt in range(5):
            try:
                with urllib.request.urlopen(CLIP_URL.format(clip), timeout=60) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.rename(path)
    return path.read_bytes()


def load(clip: str, cache: Path) -> np.ndarray:
    samples, rate = sf.read(io.BytesIO(fetch(clip, cache)), dtype="float32", always_2d=True)
    samples = soxr.resample(samples.mean(1), rate, SAMPLE_RATE)[: MAX_CLIP_S * SAMPLE_RATE]
    samples = np.pad(samples, int(ROOM_S * SAMPLE_RATE))
    room = np.random.default_rng(int(clip)).normal(0, 10 ** (ROOM_DBFS / 20), len(samples))
    return np.clip(samples + room, -1, 1).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "yamnet.onnx")
    parser.add_argument(
        "--output",
        type=Path,
        default=MODEL_DIR.parent / "crates/core/assets/everyday_sounds.bin",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "sinus-sentinel-fsd50k",
        help="download cache for the clips (outside the repo)",
    )
    args = parser.parse_args()

    lines = CLIP_LIST.read_text().splitlines()
    clips = [clip for line in lines if not line.startswith("#") for clip in line.split()]
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])

    windows = []
    with ThreadPoolExecutor(8) as pool:
        for samples in pool.map(lambda clip: load(clip, args.cache_dir), clips):
            batch = patches(samples)
            if len(batch):
                windows.append(session.run(["embeddings"], {"input": batch})[0])
    embeddings = np.concatenate(windows).astype(np.float64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = (embeddings / np.maximum(norms, 1e-12))[norms[:, 0] > 0]

    mean = embeddings.mean(0)
    values, vectors = np.linalg.eigh(np.cov(embeddings.T))
    directions = vectors[:, np.argsort(-values)[:DIRECTIONS]].T
    # An eigenvector's sign is arbitrary; fix it so that rebuilds agree.
    peaks = directions[np.arange(DIRECTIONS), np.abs(directions).argmax(1)]
    directions *= np.sign(peaks)[:, None]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.vstack([mean, directions]).astype("<f4").tofile(args.output)
    share = np.sort(values)[::-1][:DIRECTIONS].sum() / values.sum()
    print(f"{len(clips)} clips, {len(embeddings)} windows -> {args.output}")
    print(f"{DIRECTIONS} directions carry {share:.0%} of the variance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
