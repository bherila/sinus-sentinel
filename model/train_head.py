#!/usr/bin/env python3
"""Train the small label head that sits on YAMNet's 1024-d embedding.

YAMNet hears most sniffs as sneezes and most throat clears as coughs, but its
embedding separates them well. This fits one linear layer (a multinomial
logistic regression) that `crates/core/src/classify/head.rs` embeds and
evaluates in plain Rust. See model/README.md for the data, the licences and the
measured results, and docs/SPEC.md section 5 for how the app uses it.

Usage (needs model/yamnet.onnx, see model/CONVERSION.md):
    python -m pip install -r model/requirements-head.txt
    python model/train_head.py

The shipped weights come from FSD50K clips whose own licence is CC0; no other
clip is fetched. `--with-vocalsound` adds the speakers of VocalSound's `val`
split. That is for comparison: VocalSound is CC BY-SA 4.0, so weights trained on
it must not be committed here as part of the MIT-licensed code.

Everything is downloaded at pinned revisions into --cache-dir, outside the
repository. ESC-50 is licensed for non-commercial use only: never train on it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = MODEL_DIR / "head.json"

FSD50K = (
    "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/"
    "ccf1acaff12f3f4a4c10052dddafbb6d22152c9b"
)
VOCALSOUND = (
    "https://huggingface.co/datasets/lmms-lab-audio/vocalsound/resolve/"
    "f7a3562aa7841fabebfecf9df435160c8d55cb0c/data/val-00000-of-00001.parquet"
)
VOCALSOUND_SHA256 = "da002d3ffee26c676c502ac89440324b2b5fb68116c9e84f5ffb0d32c5e054c9"
CC0 = "http://creativecommons.org/publicdomain/zero/1.0/"

# Output order. `none` is everything the app should stay silent about.
CLASSES = ["cough", "throat_clearing", "sniffle", "sneeze", "none"]
SEED = 20
RATE = 16_000
PATCH = 400 + 95 * 160  # samples one YAMNet patch covers
FSD_CLIPS = 3000

# Inverse regularisation strength of the logistic regression.
C = 0.5
# Added to the `none` logit: classes are weighted equally in training, but nearly
# everything a microphone hears is `none`. Chosen on the tuning set (README).
NONE_BIAS = 3.5


# --- data -------------------------------------------------------------------


def fetch(url: str, dest: Path, sha256: str | None = None) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    part.write_bytes(response.read())
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2 * 2**attempt)
        part.rename(dest)
    if sha256 and hashlib.sha256(dest.read_bytes()).hexdigest() != sha256:
        raise RuntimeError(f"{dest} does not match its pinned sha256")
    return dest


def decode(blob: bytes, seconds: int) -> np.ndarray:
    import soundfile as sf
    import soxr

    audio, rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    return soxr.resample(audio.mean(axis=1), rate, RATE)[: RATE * seconds]


def fetch_clip(job: tuple[str, str]) -> None:
    url, dest = job
    fetch(url, Path(dest))


THROAT = re.compile(r"clear\w*\W+(\w+\W+)?throat|throat\W*_?clear|cleaningthroat|\bahem")
SNIFF = re.compile(r"\bsniff")
ANIMAL = re.compile(r"dog|horse|pig|raptor|monster|zombie")
# Text that says a clip has a sound the head would otherwise learn as `none`.
NASAL = re.compile(r"sniff|snort|throat|\bahem|\bspit|phlegm|\bhawk|\bhock|mucus|nose")
HUMAN = {"Breathing", "Sigh", "Gasp", "Laughter", "Respiratory_sounds", "Human_voice"}


def fsd_class(labels: set[str], title: str, text: str) -> str | None:
    """Our class for an FSD50K clip, or None if its labels leave it unclear.

    FSD50K has no sniff or throat-clearing label (both are filed under a broader
    one), so those two come from the uploader's own title.
    """
    if ANIMAL.search(title) or "Animal" in labels:
        return "none"
    if "Sneeze" in labels:
        return "sneeze" if "Cough" not in labels and not SNIFF.search(title) else None
    if THROAT.search(title):
        return "throat_clearing" if "cough" not in title else None
    if SNIFF.search(title):
        return "sniffle" if "Cough" not in labels else None
    if "Cough" in labels:
        return "cough" if not NASAL.search(text) else None
    if labels & HUMAN and NASAL.search(text):
        return None
    if labels == {"Respiratory_sounds"}:
        return None
    return "none"


def fsd_clips(cache: Path, workers: int) -> list[tuple[np.ndarray, str, str]]:
    """(audio, class, uploader) for the CC0 clips of FSD50K's dev split."""
    info = json.loads(fetch(f"{FSD50K}/metadata/dev_clips_info_FSD50K.json",
                            cache / "fsd50k" / "dev_clips_info.json").read_text())
    table = fetch(f"{FSD50K}/labels/dev.csv", cache / "fsd50k" / "dev.csv")
    picked, background = [], defaultdict(list)
    for row in csv.DictReader(table.open()):
        clip = info.get(row["fname"])
        if clip is None or clip["license"] != CC0:
            continue
        labels = row["labels"].split(",")
        title = clip["title"].lower()
        text = " ".join([title, *clip["tags"]]).lower()
        kind = fsd_class(set(labels), title, text)
        entry = (row["fname"], kind, clip["uploader"])
        if kind in CLASSES[:4] or (kind and set(labels) & HUMAN):
            picked.append(entry)
        elif kind:
            background[labels[0]].append(entry)
    # Other sounds: the same number of clips per label as far as they go, so
    # `none` is not mostly music.
    rng = random.Random(SEED)
    for clips in background.values():
        rng.shuffle(clips)
    while len(picked) < FSD_CLIPS and any(background.values()):
        for label in sorted(background):
            if background[label] and len(picked) < FSD_CLIPS:
                picked.append(background[label].pop())

    folder = cache / "fsd50k" / "clips"
    jobs = [(f"{FSD50K}/clips/dev/{name}.wav", str(folder / f"{name}.wav"))
            for name, _, _ in picked]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(fetch_clip, jobs, chunksize=4))
    return [(decode(Path(path).read_bytes(), 10), kind, f"fsd:{who}")
            for (_, path), (_, kind, who) in zip(jobs, picked)]


def vocalsound_clips(cache: Path) -> list[tuple[np.ndarray, str, str]]:
    """(audio, class, speaker) for VocalSound's `val` split."""
    import pyarrow.parquet as pq

    path = fetch(VOCALSOUND, cache / "vocalsound" / "val.parquet", VOCALSOUND_SHA256)
    table = pq.read_table(path, columns=["audio", "spk_id", "answer"])
    kinds = {"Cough": "cough", "Throat clearing": "throat_clearing", "Sniff": "sniffle",
             "Sneeze": "sneeze", "Sigh": "none", "Laughter": "none"}
    return [(decode(row["audio"]["bytes"], 8), kinds[row["answer"]], f"vs:{row['spk_id']}")
            for batch in table.to_batches(64) for row in batch.to_pylist()]


# --- features ---------------------------------------------------------------


def log_mel_patches(patches: np.ndarray) -> np.ndarray:
    """[N, PATCH] samples -> [N, 96, 64], as `sinus_core::mel` computes them."""
    mel = lambda hz: 1127.0 * np.log(1.0 + hz / 700.0)  # noqa: E731
    bins = mel(np.arange(257) * RATE / 512)
    edges = np.linspace(mel(125.0), mel(7500.0), 66)
    up = (bins[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - bins[:, None]) / (edges[2:] - edges[1:-1])
    bank = np.maximum(np.minimum(up, down), 0.0)
    bank[0] = 0.0
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    frames = np.lib.stride_tricks.sliding_window_view(patches, 400, axis=1)[:, ::160]
    spectrum = np.abs(np.fft.rfft(frames * hann, 512)).reshape(-1, 257)
    return np.log(spectrum @ bank + 0.001).astype("f4").reshape(-1, 96, 64)


def rms_db(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return 10 * np.log10(np.mean(np.square(x, dtype=np.float64), axis=axis) + 1e-12)


def windows(audio: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """The patches of one clip that hold its sound, in the room the app hears it.

    The clip is set in quiet noise, because the app always has the moments before
    and after a sound. Patches within 15 dB of the loudest are taken at random
    offsets: once as recorded, then twice quieter and in a noisier room.
    """
    padded = np.concatenate([np.zeros(RATE, "f4"), audio, np.zeros(RATE, "f4")])
    noise = rng.standard_normal(len(padded)).astype("f4")
    starts = np.arange(rng.integers(0, 2000), len(padded) - PATCH, 4000)
    level = rms_db(np.stack([padded[s : s + PATCH] for s in starts]))
    loud = starts[level >= level.max() - 15]
    out = []
    for copy in range(3):
        gain, room = (1.0, 10 ** (-65 / 20)) if copy == 0 else (
            10 ** (rng.uniform(-24, 3) / 20), 10 ** (rng.uniform(-70, -45) / 20))
        for s in rng.permutation(loud)[: 6 if copy == 0 else 3]:
            s = int(np.clip(s + rng.integers(-1000, 1000), 0, len(padded) - PATCH))
            patch = gain * padded[s : s + PATCH] + room * noise[s : s + PATCH]
            # The gate would not have opened on it.
            if rms_db(patch) > 20 * np.log10(room) + 6:
                out.append(np.clip(patch, -1, 1))
    return np.array(out, "f4").reshape(-1, PATCH)


def embed(clips, yamnet: Path):
    """Unit-length embeddings, with their class and source, for every window."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(yamnet), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(SEED)
    x, y, who = [], [], []
    for audio, kind, source in clips:
        if len(audio) == 0:
            continue
        patches = windows(audio, kind, rng)
        if len(patches):
            (e,) = session.run(["embeddings"], {"input": log_mel_patches(patches)})
            x.append(e / np.linalg.norm(e, axis=1, keepdims=True))
            y += [CLASSES.index(kind)] * len(patches)
            who += [source] * len(patches)
    return np.concatenate(x), np.array(y), np.array(who)


# --- training ---------------------------------------------------------------


def balance(y: np.ndarray, who: np.ndarray) -> np.ndarray:
    """Window weights: every class counts the same, and within a class a source
    counts by the square root of its windows, so no single uploader decides what
    a throat clear sounds like."""
    windows_by = Counter(zip(y, who))
    weight = np.array([windows_by[key] ** -0.5 for key in zip(y, who)])
    for k in range(len(CLASSES)):
        weight[y == k] *= len(y) / len(CLASSES) / weight[y == k].sum()
    return weight


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yamnet", type=Path, default=MODEL_DIR / "yamnet.onnx")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--with-vocalsound", action="store_true")
    parser.add_argument("--workers", type=int, default=16, help="parallel downloads")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path.home() / ".cache" / "sinus-sentinel-head")
    args = parser.parse_args()
    if args.with_vocalsound and args.output.resolve() == DEFAULT_OUTPUT:
        parser.error("--with-vocalsound needs its own --output (CC BY-SA 4.0 data)")

    from sklearn.linear_model import LogisticRegression

    x, y, who = embed(fsd_clips(args.cache_dir, args.workers), args.yamnet)
    trained_on = "FSD50K dev split, CC0 clips"
    if args.with_vocalsound:
        more = embed(vocalsound_clips(args.cache_dir), args.yamnet)
        x, y, who = (np.concatenate(pair) for pair in zip((x, y, who), more))
        trained_on += "; VocalSound val split (CC BY-SA 4.0)"
    for k, name in enumerate(CLASSES):
        print(f"{name:16} {(y == k).sum():6} windows from {len(set(who[y == k])):4} sources")

    fit = LogisticRegression(C=C, max_iter=2000).fit(x, y, sample_weight=balance(y, who))
    bias = fit.intercept_ + NONE_BIAS * (np.arange(len(CLASSES)) == CLASSES.index("none"))
    rows = ",\n".join(
        "  " + json.dumps([round(float(w), 3) for w in row], separators=(",", ":"))
        for row in fit.coef_)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "{\n"
        f' "trained_on": {json.dumps(trained_on)},\n'
        f' "classes": {json.dumps(CLASSES)},\n'
        f' "bias": {json.dumps([round(float(b), 3) for b in bias])},\n'
        f' "weights": [\n{rows}\n ]\n}}\n')
    print(f"wrote {args.output} ({args.output.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
