# Model artifacts

Sinus Sentinel runs [YAMNet](https://tfhub.dev/google/yamnet/1) (AudioSet,
MobileNet-v1 backbone, ~3.7 M params) on-device via ONNX Runtime. **No binary is
committed** (size + provenance); everything builds and tests without it. When the
model file is absent, `YamnetOnnx::load` returns `Error::ModelUnavailable` and the
app surfaces a "model missing" state — it never panics (SPEC §4 stage ③).

Expected location: `model/yamnet.onnx` (override via the loader path). The `onnx`
Cargo feature is **off by default** and uses `ort`'s `load-dynamic`, so building it
requires no network download; at runtime it loads the ONNX Runtime shared library
(`ORT_DYLIB_PATH` or a system install).

## Contract (what the code expects)

Our log-mel frontend (`sinus_core::mel`, SPEC §4.1 stage ②) computes features and
feeds YAMNet the **features** variant — not raw waveform:

| Tensor | Name (default, overridable via `TensorNames`) | Shape | Notes |
|---|---|---|---|
| input | `input` | `[1, 96, 64]` f32 | 0.96 s log-mel patch, 96 frames × 64 mel bands, `log(mel + 0.001)`, no normalization |
| output | `scores` | `[1, 521]` or `[N, 521]` f32 | AudioSet class scores; per-frame matrices are averaged |
| output | `embeddings` | `[1, 1024]` or `[N, 1024]` f32 | 1024-d embedding for the prototype matcher (SPEC §5) |

AudioSet indices consumed by the native head (`AudiosetMap`, overridable):
`Speech=0, Cough=42, Throat clearing=43, Sneeze=44, Sniff=45`.

If your export renumbers classes or names tensors differently, pass a custom
`AudiosetMap` / `TensorNames` — no code change required.

## Converting YAMNet → ONNX

YAMNet ships as a TensorFlow SavedModel / TF-Hub module. Convert with
[`tf2onnx`](https://github.com/onnx/tensorflow-onnx):

```bash
python -m pip install tensorflow tensorflow-hub tf2onnx onnx

# 1. Export the TF-Hub module to a SavedModel that takes a log-mel patch and
#    returns (scores, embeddings). See model/export_yamnet.py (write to taste):
#    - input:  float32 [1, 96, 64] log-mel patch
#    - outputs: scores [1, 521], embeddings [1, 1024]
python model/export_yamnet.py --out saved_model/

# 2. Convert SavedModel → ONNX (opset 17).
python -m tf2onnx.convert \
  --saved-model saved_model/ \
  --output model/yamnet.onnx \
  --opset 17

# 3. Sanity-check the shapes.
python -c "import onnx; m=onnx.load('model/yamnet.onnx'); print(m.graph.input, m.graph.output)"
```

The stock TF-Hub YAMNet takes a 1-D waveform and computes mel internally. Because
this app computes the *exact* YAMNet log-mel itself (to keep the CLI/tests and the
live app on one code path), export the **features-in** variant above, or adapt
`TensorNames`/pre-processing to whatever your export exposes.

## `head.json`: the trained head (SPEC §5, Phase B-full)

One linear layer on the 1024-d embedding that tells coughs, throat clears, sniffs,
sneezes and everything else (`none`) apart. It is committed, and compiled into
`crates/core`. Reproduce it from `model/yamnet.onnx` (seeded, with pinned data and
packages; two runs on one machine wrote the same bytes):

```bash
python -m pip install -r model/requirements-head.txt   # Python 3.11
python model/train_head.py                             # downloads ~2 GB, ~10 min
```

If the weights or a constant in `crates/core/src/classify/head.rs` change, raise
`VERSION` there: it is recorded on every event.

### What it was trained on, and the licences

| Data | Clips | Licence |
|---|---|---|
| [FSD50K](https://zenodo.org/records/4060432), `dev` split | 3,000: 70 cough, 28 sneeze, 25 throat clearing, 20 sniff, 2,857 other sounds, among them breathing, sighs, laughter and speech | each clip is CC0; no clip under another licence is used |

FSD50K has no label for sniffs or throat clears, so those come from the uploaders'
titles; `fsd_class` in the script has the rules. FSD50K as a collection, with the
labels, is CC BY 4.0: E. Fonseca, X. Favory, J. Pons, F. Font, X. Serra, *FSD50K:
an Open Dataset of Human-Labeled Sound Events*, IEEE/ACM TASLP 30, 2022. No audio
is committed. The weights are part of this repository under its MIT licence.

Do not commit weights trained on **VocalSound** (CC BY-SA 4.0) as part of the MIT
code, nor any trained on **ESC-50** (non-commercial). Both serve for measuring.

### How well it works

Share of clips through the whole Rust pipeline, without → with the head. No
constant was chosen on these 300 VocalSound speakers or on ESC-50, and the ESC-50
clips cut from a recording in the training set are left out.

| Clips | n | Right type | Nothing logged | Main wrong type |
|---|---|---|---|---|
| VocalSound sniff | 315 | 2% → 65% | 28% → 27% | sneeze 67% → 16% |
| VocalSound throat clearing | 315 | 0% → 14% | 36% → 42% | cough 60% → 41% |
| VocalSound cough | 315 | 90% → 86% | 9% → 10% | sneeze 5% → 6% |
| VocalSound sneeze | 315 | 54% → 52% | 37% → 39% | cough 12% → 7% |

| Should log nothing | n | Clips that log something |
|---|---|---|
| VocalSound sigh | 315 | 43% → 25% |
| VocalSound laughter | 315 | 27% → 21% |
| ESC-50 breathing | 38 | 21 → 17, most as sniffs instead of sneezes |
| ESC-50, all but coughs, sneezes and breathing | 1,842 | 38 → 11 |
| LibriSpeech, two hours of reading | 40 speakers | 5 events → 0 |

The constants (`NONE_BIAS` in the script, those in `head.rs`) were chosen on 274
*other* VocalSound speakers, on half the uploaders of FSD50K's `eval` split, and on
LibriSpeech, so the speech row is not independent. VocalSound volunteers perform
the sounds on request; real ones will be harder. To measure your own clips, sort them into a folder per label:

```bash
cargo run --release -p sinus-cli --features onnx -- evaluate clips --model model/yamnet.onnx
cargo run --release -p sinus-cli --features onnx -- evaluate clips --model model/yamnet.onnx --no-head
```

## `everyday_sounds.bin`: telling taught sounds from everyday ones (SPEC §5, Phase B-lite)

What everyday sounds have in common to YAMNet, so that a taught class does not fire
on them: the mean of their unit-length embeddings and the 32 directions along which
those vary most. 33 × 1024 little-endian `f32` (132 KB) in `crates/core/assets/`,
compiled into `crates/core`. It holds no audio and nothing about any single clip.

```bash
python -m pip install -r model/requirements-head.txt   # Python 3.11
python model/build_everyday_sounds.py                  # downloads the clips by id
```

It belongs to one set of YAMNet weights: rebuild it if `model/yamnet.onnx` is
converted from others.

**Data and licence.** 2,255 clips from the `dev` split of
[FSD50K](https://zenodo.org/records/4060432) (cited above): the ids are listed in
`everyday_sounds_clips.txt`. Every one is CC0 1.0 according to FSD50K's own metadata;
no clip under another licence is used. Clips of or mentioning coughs, sneezes,
sniffs, throats, noses and the like are left out. Speech, laughter, breathing and
domestic, street and nature sounds are in.

**How well it works.** Share of clips on which a class taught with 3 / 10 examples by
*other* people fires, through the whole Rust pipeline, before → after. The constants
in `crates/core/src/classify/proto.rs` were chosen on other speakers and clips.

| Taught | Same sound, new speakers | Unrelated sounds | Breathing |
|---|---|---|---|
| sniffs, as `sniffle` | 95 → 80 / 98 → 89 | 16 → 3 / 24 → 4 | 56 → 20 / 68 → 33 |
| sniffs, as `snort_suck` | 95 → 41 / 98 → 78 | 16 → 3 / 24 → 4 | 73 → 30 / 85 → 47 |
| throat clearing, as `hawk` | 83 → 42 / 96 → 71 | 12 → 4 / 20 → 5 | 55 → 16 / 74 → 26 |

Three examples of one's own voice recognize 77% of that person's later sniffs as
`snort_suck` (96% before) and 67% of their throat clears as `hawk` (76% before).
Measured on 150 VocalSound speakers (53 later sniffs, 21 later throat clears, performed on
request), ESC-50 folds 3–5 and FSD50K's `eval` split, which serve for measuring only.

## `labels.json`

Optional map of AudioSet index → human label, for debugging `cli classify`
output. Not consumed by the runtime.
