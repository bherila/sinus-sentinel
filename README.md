# Sinus Sentinel

On-device respiratory-event detector with a desktop tray client and an in-progress
native SwiftUI client for macOS + iPhone. It detects sinus-related sounds —
cough, throat clearing, sniffle, sneeze, nose blow, hawk, snort/suck — via the
microphone, classifies them **entirely on-device**, and logs structured events to
a personal health record (PHR) backend.

**No raw audio is ever persisted or transmitted.** Classification runs locally
(YAMNet ONNX + few-shot prototype matching); what leaves the device is event
metadata (type, timestamp, duration, confidence, burst count, loudness, and how
close the runner-up was) and — only once you connect a PHR — the derived
embeddings behind Teach mode and your feedback on events, so your personalized
detector follows you between machines. Embeddings are opaque float
vectors from which audio cannot be reconstructed, and they never leave the device
in offline modes. Offline-first, with a strict mode that is structurally
incapable of network I/O.

📄 **[docs/SPEC.md](docs/SPEC.md)** is the source of truth for architecture,
event taxonomy, sync modes, and milestones.

## Quick start

```bash
# Prerequisites: stable Rust (rustup), and for the real model path on macOS:
brew install onnxruntime

# Build and run the desktop app with the full feature set
cargo run --release -p sinus-desktop --features live-audio,onnx,keyring
```

Grant microphone permission on first launch. The app lives in the menu bar/tray:
closing the window hides it, monitoring keeps running, and only the tray **Quit**
exits. Launching a second copy just focuses the running one.

Tray states: 🟢 listening · ⏸ paused · ⚠ model unavailable · 📴 offline-strict.

### The macOS and iPhone SwiftUI client

SwiftUI is the client on macOS and iPhone; the tray app above is the Windows
client and still builds on macOS. On the Mac the SwiftUI app is menu-bar-first
like the tray app — a History window, a `MenuBarExtra`, and Settings under ⌘, —
and on iPhone the same views become a History / Train / Settings tab bar.

On a Mac with Xcode, an installed iOS 17+ Simulator, and Rustup:

```bash
make apple-ios-run
```

That one command compiles the Rust static library for the current Simulator
architecture, regenerates its UniFFI Swift/C bindings, links the SwiftUI app,
boots or selects a simulator, installs the app, and launches it with `xcrun
simctl`. For the native Mac shell:

```bash
make apple-macos-run
```

Only one Sinus Sentinel may run per Mac: both shells share one database, and two
detectors on one microphone would log every cough twice. Whichever starts first
owns the machine and the other refuses, so quit the menu-bar app before running
the SwiftUI one.

Both shells use an explicit monitoring-session model. On iPhone, the active
recording session declares the audio background mode so it can continue through
screen lock; this still needs real-device and App Review validation. Backgrounding
the app *without* a session stops the sync driver and rebuilds it on return,
rather than leaving a socket blocked across suspension. As on the desktop,
monitoring releases the microphone while the OS is in Low Power Mode and resumes
by itself afterwards — both shells read the same setting. Until a compiled
`apps/apple/Resources/yamnet.mlmodelc` is supplied, the UI uses a neutral preview
model and deliberately emits no detections. See
[the Apple architecture notes](docs/APPLE_ARCHITECTURE.md).

### The model file

`model/yamnet.onnx` is **not committed** (size + provenance). Reproduce it from
the upstream TF-Hub module with `model/fetch.sh` (needs `python3` with
`tensorflow`, `tensorflow-hub`, `tf2onnx` — see [model/README.md](model/README.md)
for the exact tensor contract). Everything builds, tests, and runs **without**
it: the app falls back to a deterministic band-heuristic backbone and shows the
⚠ tray state.

At runtime the `onnx` feature loads the ONNX Runtime shared library dynamically.
Homebrew's install is found automatically on macOS; elsewhere point
`ORT_DYLIB_PATH` at `libonnxruntime.{dylib,so}` / `onnxruntime.dll`.

## Install

Prebuilt archives for macOS (arm64) and Windows (x64) are published on
[GitHub Releases](https://github.com/bherila/sinus-sentinel/releases) from `v*`
tags. Unpack and run the binary; there is no installer yet (a signed/notarized
macOS bundle is tracked in issue #5).

From source:

```bash
cargo build --release -p sinus-desktop --features live-audio,onnx,keyring
# → target/release/sinus-desktop  (copy wherever you like)
```

## Connecting to a PHR backend

In **Settings** set the server URL and patient id, and paste an API token (stored
in the OS keychain — requires the `keyring` feature; never written to disk or
displayed). Failures back off exponentially (30 s → 30 min, jittered).

A flush syncs, in order:

| What | Endpoint (under `{server}/api/phr/patients/{patient_id}/`) |
|---|---|
| Events, idempotent batches of ≤500 | `respiratory-events/batch` |
| Tombstones | `respiratory-events/batch` (DELETE) |
| Feedback on events, one document each, batches of ≤100 | `sinus-event-feedback/batch` |
| False-positive / correction flags, for a PHR without the row above | `respiratory-events/flag-batch` |
| Feedback given on your other devices | `sinus-event-feedback` |
| Sensitivity + quiet hours, last-write-wins | `sinus-settings` |
| Teach-mode enrollments, batches of ≤100 | `sinus-enrollments/batch` |

If two devices give feedback on the same event, the later one stands on both.

A PHR that predates the feedback/settings/enrollment endpoints answers 404; those
steps are skipped rather than failing the flush, so events keep uploading. Feedback
then stays on the device, except for the flags, until the PHR is updated.

Three sync modes (tray menu): **auto-batch** (flushes on a pending-count
threshold, a timer, or quit), **offline-first** (metered-friendly: a longer
scheduled interval or an explicit "Sync now" — never on threshold or quit), and
**offline-strict** — in which no HTTP client is ever constructed, so no network
I/O path exists at all.

## Using the app

- **History** shows today's per-class counts, a congestion score, a stacked
  7-day trend chart (per-class colors, hover for exact counts), and recent
  events with their peak loudness in dBFS and, when the noise floor is known, in
  dB over the room. While a sound is being analyzed a
  **🔊 heard something** line appears, so the app is not silent during the
  second or two before a classification lands.
- **Browse by Day** (SwiftUI app) lists every event of one day, to confirm, report
  or correct ones that are no longer recent. Selecting a day in the trend chart
  opens it too.
- **Needs review** lists the past week's detections the app was least sure of,
  the most uncertain first, with what else each could have been. Confirm, report
  or correct one and it leaves the list; **Undo** puts it back. Events recorded
  before this was measured never appear.
- **✕ Report false positive** on any recent event stops it counting — here and
  in the PHR — and enrolls the sound's embedding as a negative for the class
  that fired, so the detector stops applying that label to near-identical
  sounds, except ones closer still to a sound you confirmed or taught. The event is flagged rather than deleted: the record that the
  classifier got something wrong is worth keeping, and **↺** undoes it. Learned
  suppressions are listed in Teach mode and can be forgotten there.
- **Recharacterize** an event (the **…** picker beside it) if you know what the
  sound really was. It enrolls the embedding as a negative for the wrong class
  *and* a positive for the right one, and relabels the event so it keeps
  counting — as the corrected class — locally and in the PHR. The wrong label
  stops firing immediately; teach the correct class a few more times for it to
  be recognized on its own.
- **Teach mode** (Settings) trains personalized classes: pick a class, make one
  clear sound after the countdown, repeat with 3–5 varied takes until the UI
  shows good repeat similarity and separation. Raw audio is discarded; only
  1024-value YAMNet embeddings and metadata such as each take's loudness are
  stored. With a PHR connected the takes sync, so a second machine inherits your
  trained detector. A take nearly identical to an earlier one is not saved until
  you choose to keep both, replace the earlier one or discard it (what happens if
  you never answer), because near-identical takes count as one toward the three a
  class needs before it can fire. This applies to takes you already have: a class
  whose takes are nearly all the same sound shows how many varied ones it still
  needs. A class holds 50 takes; one more replaces the most redundant.
- **Pause** (15 min / 1 h / until resumed) from the tray releases the microphone
  and stops analysis entirely, then opens a fresh capture session on resume.
  Quiet hours do the same, but only once you have actually left the machine —
  after five minutes without keyboard or mouse input. The window exists because
  a computer left running overnight logs a housemate, the television and the
  street rather than your own coughs; if you are awake at your desk inside it,
  you are still monitored. iPhone has no honest idle signal, so there the whole
  window is quiet. The default battery policy automatically pauses
  while macOS/Windows low-power mode is active (toggleable in Settings).
  A sensitivity slider
  in Settings scales all detection thresholds, takes effect immediately, and —
  along with quiet hours — syncs across your machines via the PHR. Server URL,
  patient id and sync mode stay device-local.

### Data locations

| Platform | Path |
|---|---|
| macOS | `~/Library/Application Support/SinusSentinel/events.db` |
| Windows | `%APPDATA%\SinusSentinel\events.db` |

SQLite in WAL mode; events survive kill/relaunch. Detection embeddings kept so a
recent event can be reported or recharacterized are local-only and pruned after
30 days. Giving feedback on an event keeps its embedding, which then syncs like a
Teach-mode enrollment when a PHR is connected.

Three device-local rows in the `settings` table tune how redundant takes are
handled; without a valid value the default applies:

| Key | Default | Meaning |
|---|---|---|
| `teach_duplicate_similarity` | `0.98` | Takes with a higher cosine similarity (0–1) count as one example; `1` turns near-duplicate handling off |
| `teach_duplicate_snr_db` | `3` | Saving such a take asks first only if the peaks over room noise are within this many dB, or either is unknown |
| `teach_max_takes_per_class` | `50` | Takes a class holds before a new one replaces the most redundant (at least 3) |

## CLI

A headless harness over the identical pipeline (same code path as live capture):

```bash
cargo run -p sinus-cli -- gen-testdata testdata     # synthesize the golden WAVs
cargo run -p sinus-cli -- classify testdata/cough.wav
cargo run -p sinus-cli -- soak --secs 10            # long-running stability run
cargo run -p sinus-cli -- calibrate testdata        # per-class threshold sweep
cargo run -p sinus-cli -- evaluate clips            # what clips/<label>/*.wav log; add --no-head to compare

# With the real model (requires ONNX Runtime):
cargo run -p sinus-cli --features onnx -- \
  classify sample.wav --model model/yamnet.onnx

# Enroll a WAV as a Teach-mode example straight into the app's database:
cargo run -p sinus-cli --features onnx -- \
  enroll "$HOME/Library/Application Support/SinusSentinel/events.db" \
  sniffle sample.wav --model model/yamnet.onnx
```

## Development

Install stable Rust, then run these from the repository root. Make uses Cargo
from your PATH first. If Homebrew links only `rustup`, Make also checks for
Cargo beside the linked executable.

```bash
make          # show help without launching an app or simulator
make build    # build the native SwiftUI app on Mac, the Rust workspace elsewhere
make test     # run the Rust workspace tests and, on Mac, the Swift model tests
```

On macOS, the Swift steps need Xcode. The built app is at
`.build/apple/macos/SinusSentinel.app`. Use `make apple-ios-build` to build
for the simulator or the explicit [run commands](#the-macos-and-iphone-swiftui-client)
to launch a client. On Linux both shortcuts skip the tray app so they work
without a desktop stack. For Rust-only development, use Cargo directly.

```bash
cargo test --workspace          # includes the golden-WAV corpus test
cargo clippy --workspace --all-targets --all-features
```

Features are **off by default** so CI and plain builds need no system libraries
or model file:

| Feature | Crate(s) | Enables |
|---|---|---|
| `live-audio` | desktop, core | cpal microphone capture |
| `onnx` | desktop, cli, core | real YAMNet backbone via ONNX Runtime (`load-dynamic`) |
| `keyring` | desktop, core | API token in the OS keychain |

### Layout

- `crates/core` — audio pipeline (gate → log-mel → embed → decision →
  sessionizer), store, sync engine; no UI deps
- `crates/app` — UI-independent monitoring-session and history application layer
- `crates/apple` — UniFFI boundary consumed by native Swift
- `crates/cli` — headless harness: classify, soak, calibrate, evaluate, enroll
- `apps/desktop` — tray + egui app, live capture, Teach mode, sync scheduler
- `apps/apple` — shared macOS/iPhone SwiftUI prototype and generated bindings
- `model/` — ONNX model artifacts (fetched, not committed)
- `testdata/` — synthetic golden-corpus WAVs
- `docs/SPEC.md` — the spec

A key invariant, enforced by test: feeding a signal to the streaming pipeline in
arbitrary chunks yields **exactly** the same events as one batch call — the CLI,
tests, and live capture share one engine.

The quiet path is gate-only: raw audio is retained just long enough to supply
pre-roll if the gate opens, while log-mel FFTs and model inference are skipped.
Audio callbacks wake the worker in 50 ms batches; the hidden UI and sync worker
sleep until an event or real deadline rather than polling.

## Status

Alpha (`v0.6.0-alpha`). Core pipeline complete and tested end-to-end; desktop
shell with live capture, Teach mode, false-positive training, sync, and releases
working. The macOS SwiftUI client is at feature parity with the tray app, and the
iPhone shell reaches the same features through a tab bar — but it has only ever
been compiled, never run on a device or a Simulator. Remaining: real-device iOS
validation, signed/notarized macOS bundle (#5), real-world accuracy corpus +
evaluation (#4), CSV/JSON export in the UI.

## License

MIT
