# Sinus Sentinel — Acoustic Sinus-Event Monitor (Spec v0.3)

**Status:** Draft for review · **Date:** 2026-07-13
**Scope:** Cross-platform menubar/tray desktop app (macOS + Windows) that passively detects sinus-related sounds via microphone, classifies them **entirely on-device**, and logs structured events to the owner's PHR system (the `bherila/phr` Laravel backend). Stretch: a mobile companion built from the same core.

> **v0.2:** desktop UI switched from Tauri 2 webview to **pure-Rust egui** (single process, no webview) after resource-usage review; Tauri 2 demoted to one of three candidate *mobile* shells (§10). Core crate unchanged.
> **v0.3:** custom-class recognition restructured around **user enrollment ("teach mode") + few-shot prototype matching** (§5 Phase B-lite) — record your own sniffs/hawks/blows and recognize them by embedding similarity, no training loop; the fine-tuned MLP head becomes an optional later upgrade (Phase B-full).

---

## 1. Goals & non-goals

### Goals
1. **Passive acoustic detection** of sinus/airway events while the app runs: throat clearing, sniffling, hawking, nose blowing, snort/suck-back, coughing (sneeze as a freebie — the base model detects it well).
2. **Log every instance** with timestamp, type, confidence, and duration to the PHR (`phr` patient records), so congestion patterns can be charted over time and correlated with medications, weather, and the sinus CT already in the PHR imaging module.
3. **Low resource usage**: idle CPU ≈ 0 when quiet (energy-gated), single-digit % CPU during classification bursts, <100 MB RSS, no GPU required.
4. **Privacy by construction**: raw audio never leaves the device and is never written to disk (except short opt-in clips for model improvement, stored locally only).
5. **Offline-first**: events queue locally in SQLite and upload in **batches** when connectivity allows. Killing/relaunching the app never loses events.
6. **Offline mode (strict)**: a user-selectable mode in which the app **never uploads anything** and instead provides an in-app history UX (daily counts, timeline, trends). Leaving offline mode offers — but does not force — a backfill upload.
7. **Menubar/tray-first UX**: at-a-glance status, today's counts, pause/mute, mode switch. A real window exists only for settings/history.

### Non-goals (v1)
- Diagnosing anything. This is a symptom diary, not a medical device. No alerts, no health claims.
- Multi-user / multi-patient. v1 hardcodes one PHR patient binding per device (configurable).
- Speech recognition or retention of any intelligible audio. The classifier consumes log-mel frames; no transcript path exists.
- Background (screen-off) capture on iOS. See §10.

---

## 2. Event taxonomy

| `event_type` | Sound | Semantic bucket | Base-model coverage (AudioSet/YAMNet) |
|---|---|---|---|
| `cough` | Single or burst cough | irritation | ✅ native class |
| `throat_clearing` | "Ahem" | clearing action | ✅ native class |
| `sniffle` | Short nasal inhale | **blockage indicator** | ✅ native class ("Sniff") |
| `sneeze` | Sneeze | irritation | ✅ native class |
| `nose_blow` | Blowing nose into tissue | clearing action | ⚠️ weak/absent — needs fine-tune |
| `hawk` | Deep forceful mucus clear ("hocking") | clearing action | ❌ custom class |
| `snort_suck` | Backward suction/snort of mucus | **blockage indicator** | ❌ custom class |

Two-phase model strategy (§5): ship v1 with the four native classes; add the three custom classes via a fine-tuned head trained on self-labeled clips.

**Derived metric — daily congestion score (v1, deliberately simple):**
`score = 2·(sniffle + snort_suck) + 1·(nose_blow + hawk + throat_clearing) + 0.5·cough`, normalized per monitored-hour. Blockage indicators weigh double because they indicate the state; clearing actions indicate the response. Rendered as a 7/30-day trend both in-app and later in the PHR web UI.

Today’s rate uses the time this device processed microphone samples for detection. Silence counts. Pauses, gaps and Teach recordings do not. The device saves only the start and end times of these intervals in local SQLite, checkpointing every 30 seconds and on stop. History clips them to the current local day and counts overlapping intervals once. Events from before time tracking remain visible in the daily totals. Only events inside measured intervals contribute to the rate, which appears after six minutes of monitoring.

---

## 3. Technology choice

### Decision matrix

| | **Pure Rust: tray-icon + winit + egui** (recommended) | Rust + Tauri 2 | Go (systray + fyne) | C++ / Qt |
|---|---|---|---|---|
| Menubar/tray Mac+Win | ✅ (`tray-icon` crate) | ✅ first-class | ✅ | ✅ |
| Extra processes | **none — single process** | WebContent (macOS) / `msedgewebview2.exe` family (Windows) while a window is open | none | none |
| Idle footprint (tray only) | ~20–35 MB | ~30–50 MB | ~50 MB | ~40 MB |
| Window-open footprint | +~30 MB in-process (renderer torn down on close) | +100–300 MB webview processes | +~40 MB | +~40 MB |
| On-device ML | ✅ `ort` (ONNX Runtime) | ✅ `ort` | ⚠️ cgo bindings, weak story | ✅ ONNX RT C++ |
| Audio capture | ✅ `cpal` | ✅ `cpal` | ⚠️ portaudio/malgo | ✅ Qt Multimedia |
| Mobile from same core | core ✅ / UI shell per §10 | ✅ core + webview UI | ❌ | ⚠️ Qt mobile ($$, heavy) |
| Settings/history UI cost | Medium (immediate-mode, `egui_plot` for charts) | Low (web UI) | Medium | High |
| Toolchain | cargo only | cargo + Node/JS bundler | go | cmake/qmake |

**Recommendation (v0.2): pure Rust — `tray-icon` + `winit` + `egui`/`eframe`, single process, no webview.**
The always-on part (audio → gate → classifier → queue → sync) is a **pure-Rust core crate with no UI dependency** in every option — that's where the low-resource requirement lives. The differentiator is the occasionally-open settings/history window: egui renders in-process (GPU-accelerated via glow/wgpu, event-driven repaint — no continuous render loop), so opening the history view never spawns webview helper processes, and the repo carries no JS toolchain. The costs are honest but acceptable for a personal utility: utilitarian aesthetics, and charts hand-built with `egui_plot` instead of a JS chart library. Tauri 2 remains the fallback if the UI ambitions grow, and one of three candidate shells for mobile (§10) — the core crate is identical either way. C++/Qt would be similarly performant but costs far more development effort; Go's on-device ML and audio stories are the weakest of the four.

### Core dependencies
- `cpal` — cross-platform audio capture (CoreAudio / WASAPI / AAudio / iOS CoreAudio) + `ringbuf` (lock-free SPSC between audio callback and analysis thread) + `rubato` (resampling to 16 kHz when the device won't open at 16 kHz natively)
- `realfft`/`rustfft` — STFT for the log-mel frontend (§5.1)
- `ort` — ONNX Runtime inference (CPU EP; CoreML/DirectML optional, not required)
- `rusqlite` — event store + upload queue (WAL mode)
- `reqwest` (rustls) — batch uploader
- `tray-icon` + `winit` + `eframe`/`egui` + `egui_plot` — tray, event loop, settings/history window
- `keyring` (OS keychain), `auto-launch` (login item / registry autostart), `notify-rust` (optional notifications)
- Releases via `cargo-dist` (signed/notarized macOS bundle, Windows installer)
- Model artifacts: YAMNet ONNX (~4 MB) bundled in-app; trained head (33 KB, `model/head.json`) and everyday sounds (132 KB, `crates/core/assets/everyday_sounds.bin`) compiled into the core

---

## 4. Architecture

```
┌─────────────────────────── desktop app ────────────────────────────┐
│                                                                    │
│  mic ──► cpal stream (16 kHz mono f32)                             │
│            │                                                       │
│            ▼                                                       │
│      ring buffer (3 s)                                             │
│            │                                                       │
│            ▼                                                       │
│   ①  energy + spectral-flux gate        (~0 CPU when quiet)        │
│            │  trips                                                │
│            ▼                                                       │
│   ②  log-mel frontend (0.975 s window, 0.5 s hop)                  │
│            ▼                                                       │
│   ③  YAMNet embedding (ONNX, CPU, ~ms)                             │
│            ▼                                                       │
│   ④  class head: 4 native + 3 custom classes + calibration         │
│            ▼                                                       │
│   ⑤  debounce/sessionizer (merge <1.5 s gaps, per-class cooldown,  │
│       confidence threshold w/ user sensitivity)                    │
│            ▼                                                       │
│   ⑥  SQLite event store (uuid, type, t, dur, conf, model_ver)      │
│            │                                    ▲                  │
│            ▼                                    │                  │
│   ⑦  sync engine ──► batch POST /api/phr/.../respiratory-events   │
│       (modes: auto-batch | offline-first | offline-strict)         │
│                                                                    │
│  tray icon/menu ◄── status bus ──► settings+history window (egui)  │
└────────────────────────────────────────────────────────────────────┘
```

Stages ①–⑦ live in `crates/core` (no UI imports) so they compile unchanged into the mobile shells and into a headless CLI used for tests/benchmarks.

### 4.1 Audio analysis, specifically

**Capture & transport.** `cpal` opens the selected input in shared mode, mono. If the device opens at 16 kHz natively, use it; otherwise capture at the device rate (typically 44.1/48 kHz) and resample to 16 kHz with `rubato` (fixed-ratio polyphase). The audio callback is real-time-safe: it only copies samples into a lock-free SPSC ring buffer (`ringbuf`, 3 s capacity) — no allocation, no locks, no inference. A dedicated analysis thread drains it in 50 ms hops.

**Important platform caveat:** OS "voice processing" (macOS Voice Isolation, Windows audio enhancements, echo cancellation) is tuned to *remove* exactly the non-speech sounds we detect. Open the raw input stream (no VPIO on macOS; raw mode on WASAPI where available) and document "disable mic enhancements" for Windows devices that force them.

**Stage ① — energy gate (runs always, ≈0 CPU).** Per 50 ms hop compute RMS — no FFT. Finite clips and explicit mobile sessions detect immediately. Passive desktop monitoring visibly calibrates for one second, adopting a room estimate only after a complete, valid, sufficiently stable window; digital silence and variable foreground audio are not calibration evidence. After startup, a closed-gate EMA follows short-term quiet while a lower robust quantile observes a 10 s horizon, including open-gate audio. Stable elevated audio may be promoted sooner, but ordinary quiet gaps keep frequent symptom bursts from becoming “the room.” Raising the ambient floor requires sustained evidence; after the gate closes, persistent quieter evidence lowers it within about one to two seconds. Ordinary pause/resume resets event timing while preserving the learned ambient state. Gate opens at floor + ~10 dB with hysteresis; it stays open until energy sits below threshold for 1 s. Everything downstream runs **only while the gate is open** plus a 1 s pre-roll pulled from the ring buffer (so the *onset* of the sound is always analyzed, not just its tail).

**Stage ② — log-mel frontend (YAMNet's exact recipe — do not improvise).** 16 kHz mono → STFT with 25 ms Hann window, 10 ms hop → 64 mel bands spanning 125–7500 Hz → `log(mel + 0.001)`. A classifier window is 0.975 s = 96 mel frames × 64 bands. Windows hop 0.5 s while the gate is open. No per-window normalization, no AGC in the feature path — YAMNet was trained on this exact scaling, and "improving" it silently wrecks calibration. (`realfft` + a precomputed mel filterbank; microseconds per window.)

**Stage ③ — model inference.** YAMNet (AudioSet-pretrained, MobileNet-v1, ~3.7 M params) exported to ONNX, run with `ort` on CPU: ~2–5 ms per window on Apple Silicon, similar on modern x86. Two outputs per window: 521 AudioSet class scores *and* the 1024-d embedding. Phase A uses the scores directly (Cough, Throat clearing, Sniff, Sneeze, Speech); Phase B feeds the same embedding to the custom head (§5) in the same pass — one backbone run serves both.

**Stage ④ — decision logic.**
- The trained head (§5 Phase B-full) first corrects which native class YAMNet's score belongs to, or lowers it for a sound that is none of them.
- Per-class calibrated thresholds θ_c (defaults set from the golden corpus, scaled by the user sensitivity slider).
- Transient classes (`cough`, `sneeze`, `nose_blow`, `hawk`): a single window ≥ θ_c fires.
- Weak/short classes (`sniffle`, `snort_suck`, `throat_clearing`): require score ≥ θ_c **coincident with** a gate-energy peak, which suppresses the classic false positive of breathy speech scoring low-grade "Sniff" for minutes.
- **Speech guard:** if the Speech score dominates the window (Speech > 0.5 and > 1.5× the candidate class), suppress everything except a very-high-confidence cough — plosives and inhales during talking are the main false-positive source.
- **Loudness ranking (built, disabled):** how loud a sound is over the room can separate classes the model confuses. When a class has at least three positive examples captured on *this* device, its median and MAD of peak SNR (peak dBFS − adaptive floor) form a loudness profile. After the rules above, prototype matching and vetoes (§5) have settled on a winner, other candidates that passed the same rules on the same head (native, or personalized, including what a personalized match needs to replace a native label) and score within 0.15 of it compete again with an adjustment of `0.06 × (compat − 0.5)`, where `compat = exp(−z²/2)`, `z = min(|SNR − median| / max(1.4826 × MAD, 4 dB), 3)`. A class without a profile gets no adjustment. It can therefore only swap the winner for another eligible class: it never fires a silent window, revives a vetoed or below-threshold class, or changes the stored confidence scale. Every constant is a field of `LoudnessConfig`; `enabled` is false and no client turns it on. Enablement waits for a real-world corpus evaluation. When it runs, each window record (and `cli classify`) lists every candidate's base score, compatibility and adjustment, plus the decision without and with loudness.
- When another app grabs the mic (call detected) and auto-pause is on, the gate is forced closed (§4.1 last ¶).

**Stage ⑤ — sessionizer.** Two steps:

1. *One sound, one label.* Windows are 0.975 s long and 0.5 s apart, so one sound fires several, not always under the same label. A run of fired windows in which each shares audio with the next is held until it ends (or reaches 30 s), then settled: the label with the highest summed confidence takes the windows that fired it and every window sharing audio with one of those; the first heard wins a tie. Windows left over were heard clear of the winner and are settled again the same way, so a cough and a sniff 1.2 s later can still be two events. Two sounds closer than the windows can separate become one. Confidences are summed as they are, although a native score and a similarity to a taught example are different scales: a personalized match outranks the native head within a window (§5), but letting it also win across windows mislabeled more sounds than it fixed, since the quiet tail of a cough resembles a taught sniff.
2. *Merging.* Sounds of one class with gaps <1.5 s merge into one event: `duration_ms` = merged span, `confidence` = max score among the windows that fired the event's class, `burst_count` = count of distinct energy peaks inside the span (a 5-cough fit = one event, burst_count 5). Outvoted windows count toward the span, bursts and loudness, but the confidence, embedding, winning-window loudness and uncertainty all come from one window that fired the event's class. Per-class cooldowns after an event closes (e.g. 10 s for `nose_blow` — one blow with re-grips is still one blow; 2 s for `cough`). A sound that starts during its class's cooldown is dropped whole, not logged under a label it outvoted.

An event closes, and is logged, as soon as no further window could join it, about four seconds after the sound, whether or not another sound follows; only while windows go on firing without a break is that held up, until their run is settled. Events come out in the order they ended.

**"I just made a sound."** When the detector missed one, the user names its type and the app finds the sound. For this the pipeline remembers its last 12 s of analysed windows *in memory*: time, embedding, scores and levels, never audio, and only windows the gate opened for (about 25 at most). They are forgotten when monitoring stops or pauses. `sinus_app::missed` decides everything; shells ask, wait and show its wording.
- *Waiting.* A window is analysed about two seconds after it begins, so the answer waits until analysis has caught up with the tap.
- *Which sound.* Only windows whose loudest moment lies in the 10 s before the tap and stands out from the room. Those where the detector gave the named type at least 0.05 come first, then the furthest above the room on average, less 1 dB per second of age. If nothing stood out, the user is told so and nothing is logged. The same if only speech did (the speech guard's rule): personalized matching ignores such windows, and an example from one would teach talking. A Teach take in progress refuses, and its sounds cannot be reported afterwards.
- *Already logged.* An event still open is closed first. If the detector logged the sound as that type, the event is confirmed instead, unless the user has already answered about it, or another sound has no event and scored at least 0.05 for the type. Otherwise a sound no event accounts for is logged, even beside a louder one that was: the user is reporting what is missing. Only if every sound has an event is the latest corrected to the named type.
- *Logged* like a detection of that window, with its embedding, then confirmed (§4.2), so it teaches one example and the running matcher picks it up at once. The same sound cannot be detected as a second event.

**Accuracy loop.** A golden WAV corpus lives in the repo: recorded positives per class plus hard negatives (speech with plosives, keyboard, chair squeak, kettle, packaging crinkle). The `cli` crate replays them through the *identical* pipeline (`cli classify file.wav`) in CI and emits a per-class precision/recall table per release; threshold defaults are derived from this corpus, and every model/threshold change shows its scorecard in the PR. Live "test detection" mode in settings shows the raw per-class scores as you sniff at the mic — used for personal calibration.

- Mic contention: capture uses shared mode; the app keeps working during calls but a settings toggle "auto-pause when another app uses the mic" (default **on**, detected via OS APIs) avoids logging your Zoom cough-track twice… and avoids the perception problem of listening during meetings.

### 4.2 Event store (SQLite, WAL)
```sql
CREATE TABLE events (
  uuid          TEXT PRIMARY KEY,       -- client_event_uuid, idempotency key
  event_type    TEXT NOT NULL,
  occurred_at   TEXT NOT NULL,          -- UTC ISO-8601
  tz_offset_min INTEGER NOT NULL,       -- local context for "morning vs night" charts
  duration_ms   INTEGER NOT NULL,
  confidence    REAL NOT NULL,
  burst_count   INTEGER NOT NULL DEFAULT 1,
  peak_dbfs        REAL NULL,           -- loudest 50 ms hop in the event
  mean_dbfs        REAL NULL,           -- power-domain mean across the event
  noise_floor_dbfs REAL NULL,           -- adaptive floor at onset; peak - floor = loudness vs the room
  runner_up_class  TEXT NULL,           -- strongest alternative: an event class, speech or breathing
  runner_up_score  REAL NULL,
  decision_margin  REAL NULL,           -- confidence - runner_up_score, when both are on one scale
  win_source       TEXT NULL,           -- native | prototype; NULL = recorded before this existed
  user_reported    INTEGER NOT NULL DEFAULT 0, -- a missed sound the user reported (§4.1); local only
  model_version TEXT NOT NULL,
  source        TEXT NOT NULL,          -- desktop-mac | desktop-win | mobile-ios | mobile-android
  device_id     TEXT NOT NULL,          -- stable per-install UUID
  uploaded_at   TEXT NULL,              -- NULL = pending; never uploaded in offline-strict
  deleted       INTEGER NOT NULL DEFAULT 0, -- hard local removal (tombstone syncs as DELETE)
  false_positive_at TEXT NULL,          -- reported misdetection: retained, but never counted
  corrected_to      TEXT NULL,          -- recharacterized: still counts, as this class
  corrected_at      TEXT NULL,
  flag_updated_at   TEXT NULL,          -- last flag mutation, incl. clearing one
  flag_synced_at    TEXT NULL           -- pending when < flag_updated_at
);
CREATE INDEX idx_events_pending ON events (uploaded_at) WHERE uploaded_at IS NULL;
CREATE INDEX idx_events_day ON events (occurred_at);
CREATE INDEX idx_events_flag_pending ON events (flag_updated_at) WHERE flag_updated_at IS NOT NULL;
```

**Loudness.** The gate (stage ①) already computes per-hop RMS and an adaptive
noise floor; these three columns retain them so a quiet throat-clear and a
violent one are distinguishable. `mean_dbfs` is averaged in the **linear power**
domain over hops that tile the event without overlap — averaging dB values, or
averaging per-window means across overlapping patches, would both be wrong.

**Winning-window loudness.** Those columns describe the whole event, whose
loudest hop may lie outside the window the classifier was most confident about.
So `event_embeddings` separately keeps the peak, full-window mean and noise floor
of the exact window its embedding came from, with the embedding dimension, model
version and `capture_device_id`; `event_feedback` copies them along with the
embedding. A guided Teach take stores the peak of its embedded window as
`peak_dbfs` (absolute, so diagnostic only) and `peak_snr_db` over the floor in
effect just before the take, since a sustained take can itself be adopted as the
room. Both cover every sample of the embedded window, including the 25 ms it
runs into its last 50 ms hop, which the event-wide columns do not count. The
floor before a take is known only once startup calibration has adopted a stable
room or, failing that, half the 10 s ambient horizon has held usable audio;
until then `peak_snr_db` is left NULL rather than measured from the default
floor. Unknown values, including every row from before these columns, stay NULL.
The levels and device in `event_feedback` sync with it, and a take's `peak_dbfs`
with the enrollment (§7); the rest is local. Two things
read them: the disabled loudness ranking (§4.1 ④), and only rows whose
`capture_device_id` is this device; and the question asked before a
near-duplicate take is saved (§5), which uses `peak_snr_db`.

**Decision uncertainty.** `runner_up_class`, `runner_up_score`, `decision_margin`
and `win_source` say how contested the decision was in the window that supplied
`confidence`. They are measured after stage ④ decides and never feed back into
it. YAMNet scores and similarities to taught examples are different scales, so
the runner-up is looked for on the scale the winner won on:

- *Native win*: the highest other native score among the four native classes (as
  the trained head shared it out, §5), speech and breathing.
- *Prototype win*: the nearest other taught class with enough examples to fire.
  If there is none, the highest YAMNet score names the runner-up, but there is no
  margin.

Rivals are compared before stage ④'s guards, so the margin is negative when a
guard held back a class that scored higher, or loudness ranking (if enabled)
preferred the winner over one.

**False positive vs. correction.** A false positive is a misdetection: retained
(a health record should keep the fact that the classifier erred) but excluded
from every count, chart and score. A correction is a real event under the wrong
label: it keeps counting, as `corrected_to`. `flag_updated_at` is stamped by
every flag mutation *including clearing one*, which is what makes an undo
syncable — a queue keyed on "is currently flagged" cannot represent a cleared
flag and would leave the PHR marked forever.

**Feedback.** `event_feedback` holds one canonical document per event: `none`,
`confirmed`, `corrected` (with a target class) or `false_positive`, the event's
original class, the embedding it was given about, and who gave it when. Classifier
examples and the Training list are derived from these documents on read, and the
flag columns above follow them. Undo stores `none` rather than deleting, for the
same reason clearing a flag is stamped. A document can describe an event another
device recorded: it then trains the matcher and appears under Training, but has no
row in `events`, so it is in no history, count or score. A trigger removes a
document with its event.

**Reported sounds.** An event the user reported as missed (§4.1) is `user_reported`
and starts out confirmed. Its `confidence` is what the detector gave that type in the
window, so usually below the threshold, and 0 for a type it could not score: a
truthful number in the range the PHR accepts, where 1 would claim that the detector
was sure. Its decision-uncertainty columns are NULL. The user's word is all that supports the
event, so undoing the confirmation removes it, with a tombstone, rather than leaving a
detection nobody made. Undoing a later correction or false-positive report goes back to
the confirmation. Removing its example under Training only stops it from teaching. The
column is not synced: undo on another device clears the feedback and keeps the event.

`feedback_updated_at` is always UTC with six fractional digits, and always later
than the answer it replaces, so that comparing the bytes compares the times.
`synced_at` is NULL while the PHR has not seen a document; `sync_hold` and
`sync_retry_at` keep one it refused from being sent, or counted as pending, on every
flush (§7).

### 4.3 Sync engine — three modes
| Mode | Behavior |
|---|---|
| **Auto-batch** (default) | Flush pending events when: 50 pending **or** 5 min elapsed **or** app quitting. Exponential backoff on failure (30 s → 30 min cap), jittered. |
| **Offline-first** | Same queue, but flush only on explicit "Sync now" or on a schedule (e.g. hourly) — for flaky/metered connections. |
| **Offline-strict** | **Never uploads.** No network I/O at all (feature-flagged out at the sync layer, not just a toggle). History lives entirely in the in-app UX. Switching back to a syncing mode prompts: "Upload 1,214 stored events? [Upload all] [Upload from today] [Keep local]". |

Batches are ≤500 events per request, idempotent via `uuid`; server replies per-event `accepted | duplicate | rejected` so a half-applied batch just re-sends (duplicates no-op). Locally `deleted` events sync as a small `DELETE` batch (same idempotency) and are purged once the server confirms it. That includes events with no confirmed upload: one deleted while its batch was in flight, or whose response was lost, may exist server-side all the same, and a `DELETE` for an unknown uuid is a no-op. A PHR that predates the decision-uncertainty fields rejects events carrying them as having unsupported fields; those are sent once more without them, and only that answer counts as a rejection.

---

## 5. Classifier

### Phase A (ship first): pretrained YAMNet
- YAMNet (AudioSet, 521 classes, ~3.7 M params, MobileNet-v1 backbone) → ONNX. CPU inference is ~2–5 ms per 0.975 s frame on Apple Silicon / modern x86 — nothing else needed.
- Map native classes: Cough, Throat clearing, Sniff, Sneeze (+ Speech for the guard). Per-class thresholds calibrated on the developer's own environment; a "sensitivity" slider scales all thresholds.

### Phase B-lite (ships early): enrollment + few-shot prototype matching for `nose_blow`, `hawk`, `snort_suck`
The user **records their own examples** and the app recognizes those sounds later by similarity — no training loop at all.

- **Teach mode (settings window)**: a guided flow — "perform a hawk … again … again" — captures 10–20 deliberate examples per class (plus the same for sniffle/blow to *personalize* the native classes). Each example is stored as its **1024-d YAMNet embedding** (raw clip kept locally only if the user opts in, for later Phase-B-full training).
- **Negative enrollment**: same flow for "sounds that must NOT count" — your keyboard, your espresso machine, a plosive-heavy spoken phrase. False-positive ✕ clicks in history also add negatives automatically.
- **Runtime**: every gate-triggered window already produces an embedding (§4.1 stage ③, same forward pass). Classify by cosine similarity: the nearest enrolled example must exceed a similarity threshold (0.65) **and** beat the nearest enrolled negative and the runner-up class by a margin (0.05). Cost: a few dot products — microseconds.
- **Told from everyday sounds**: any two sounds are fairly similar to YAMNet, so the threshold alone let a class with three examples fire on one in five unrelated clips, and more examples made it worse. A match must therefore also follow what is *particular* to its class. From each unit-length embedding the part shared with everyday sounds is taken out: their mean, and the 32 directions along which they vary most (a 132 KB asset computed offline from CC0 clips, compiled into the core; `model/README.md`). What is left of the window must have a cosine of at least 0.22 with the mean of what is left of the class's examples. A window 0.90 or more similar to one example is that sound again and needs no more, so every example is recognized however unlike the others it is. This decides only whether a match stands: its confidence is still the similarity to the nearest example. It depends on the synced embeddings alone, in any order, so devices holding the same examples agree. The asset is tied to the YAMNet weights and applies to backbones whose version starts with `yamnet-`; on any other a match needs only the threshold and margins.
- **Against a native label**: a match agreeing with the native head, or meeting silence from it, stands as is. To replace another native label it must follow its class by 0.30 + 0.40 × that label's confidence (or be the same sound, as above), unless the user reported that label wrong for this sound. Without this, sneezes corrected to sniffs made the taught sniff take over most real coughs and every sneeze.
- **Veto**: a reported false positive also blocks the native head, under every label (the negative half of a correction only under the label it corrected). A window is vetoed when its cosine similarity to the nearest applicable negative is at least 0.80, or 0.90 if the detection scores 0.60 or more, unless it is strictly nearer to a positive example *of the class it would fire as*. One confirmed event or take is enough for that, even though a class needs three to match by itself. The reported sound itself stays vetoed even if it was also confirmed, and the positive half of a correction never revives the label it replaced. Different people's coughs, sneezes, laughs and sighs are often 0.80–0.90 alike, so a flat 0.80 let a few reports silence most real coughs and sneezes. The price is that a confident false alarm may need more than one report. A personalized match that beats its nearest negative by the margin above is never vetoed.
- **Instant improvement loop**: a missed event or false positive is fixed by one tap ("I just made a sound" and its type, §4.1 / "✕ not me") — the prototype updates immediately, no retrain, no model file, no version bump. The SwiftUI app has the missed-sound action; the egui tray does not yet. Enrollment data lives in SQLite next to events.
- **Redundant takes**: guided takes with cosine similarity above 0.98 are near-duplicates. Saving one whose peak SNR is also within 3 dB of the earlier take's (or when either SNR is unknown, as for takes from another device) asks first: keep both, replace the earlier take, or discard the new one. The question warns if replacing would leave an active class with too few examples, which can happen because the new take may also repeat a third one. Until answered only its embedding is held, in memory; starting another take, resetting training or quitting discards it. A class counts as many takes toward the three-example activation threshold as can be picked with no near-duplicate pair among them, so whether it is active does not depend on the order takes were recorded or pulled in and another take never deactivates it. That count uses the synced embeddings alone, not the SNR, which stays on the recording device, so devices holding the same examples agree; the matcher and every badge use this one count, for takes recorded before the rule too. Every take still takes part in matching. A class holds 50 guided takes: saving one more deletes the most redundant (never one the class needs to stay active). Only recording deletes, one take at a time, through the normal tombstone path; a pull never trims, so devices cannot delete and re-sync in a loop, and a class can sit above 50 after one. Examples from event feedback always count as themselves and are never evicted. The limits are settings rows (`teach_duplicate_similarity`, `teach_duplicate_snr_db`, `teach_max_takes_per_class`).
- **Personalization as a feature**: prototypes are of *your* sounds, so matching is biased toward you and against housemates/officemates polluting the log. (Honest limit: embeddings aren't a speaker-ID system — a very similar-sounding person can still match. §12.)
- **Deliberate-vs-spontaneous caveat**: performed hawks differ acoustically from reflexive ones (well documented for voluntary vs. reflex cough). Enrollment **bootstraps**; the passive labeling loop below refines with real events. Expect to add a handful of organic examples in week one before precision settles.

### Phase B-full: trained head
- **What it is**: one linear layer (1024 → 5: the four native classes and `none`) on YAMNet's unit-length embedding, trained offline by `model/train_head.py` and evaluated in plain Rust (`crates/core/src/classify/head.rs`), so it behaves the same behind ONNX Runtime and Core ML. A small MLP was no better on held-out speakers. Data, licences and results: `model/README.md`.
- **What it does**: YAMNet's scores say reliably *that* there was a cough, sneeze, sniff or throat clear, and poorly *which*. The highest of the four scores goes to the class the head finds likeliest; each other class gets that score × how much less likely it is, but never more than YAMNet's own score for it. If `none` is likeliest, all four are scaled down that way, which is what keeps sighs, laughter and speech from firing. Speech and breathing scores stay YAMNet's own.
- **Alone**: YAMNet gives many sniffs and throat clears next to nothing. For those two only, the head's log-odds over `none` × 0.25, at most 0.40, stands in when it is higher than YAMNet's score.
- **What stays the same**: this happens before stage ④, so thresholds, sensitivity, enable flags, the energy-peak rule, the speech guard, personalized matches, vetoes and loudness ranking all apply as before. A native event's confidence is YAMNet's highest score for the window, less when the head leans to `none`, and at most 0.40 where the head speaks alone. So the 0.60 veto tier (above), the review rules (§6) and the PHR read it on the scale they did before. Its margin is measured against these scores: a class only the head considered is not a rival. Because only the likeliest class can gain, a window whose likeliest class may not fire (turned off, no energy peak, speech) can fire as another only on YAMNet's own score for that one.
- **When it applies**: only to a backbone whose version starts with `yamnet-`. The deterministic test backbone and the Swift preview runner are left alone.
- **Next**: `nose_blow`, `hawk` and `snort_suck` have no openly licensed training data, so they stay with prototype matching. When organic labeled clips accumulate (≥100–200/class) they can become classes of the head, **only if** that beats the prototype matcher on held-out recordings.
- **Labeling loop built into the app** (feeds both B-lite negatives/examples and the B-full training set): opt-in retention of gate-triggered 2 s clips **locally only**; history UI offers one-tap "was this a hawk / blow / suck / other / not-me?" labeling.
- Every event records `model_version`, the backbone plus the head when it applies (`yamnet-onnx+head@1`), so charts can be re-interpreted after recognizer changes. It is descriptive: nothing compares it. A Teach take records the backbone alone, because the head does not change embeddings: takes from before and after it match each other.

---

## 6. Desktop UX

### Tray / menubar
- Icon states: 🟢 listening · ⏸ paused · 📴 offline-strict (distinct glyph) · ⚠ mic permission missing / sync failing.
- Menu: today's counts by type ("👃 12 sniffles · 🤧 2 blows · 😤 1 hawk"), congestion-score sparkline (last 7 d), Pause 15 min / 1 h / until resumed, Mode selector, Sync now (+ pending count), Open History, Settings, Quit.
- macOS: `NSStatusItem` via `tray-icon`, LSUIElement (no Dock icon). Windows: notification-area icon; autostart via `auto-launch` (login item / Run registry key).

### Settings window (egui, created on demand — renderer torn down on close)
- PHR connection: server URL + API token (§7), patient binding, "Test connection".
- Input device picker + live level meter + "test detection" (make a sniff, see it classify).
- **Teach mode** (§5 Phase B-lite): guided enrollment of your own sniffs/hawks/blows (+ negatives like your keyboard); shows per-class example counts and lets you audition/delete individual examples. A class with enough takes to fire (near-duplicates counting once) reads "ready" once most of its scored takes are good (similar to its earlier takes, distinct from other classes), otherwise "active"; this is guidance only and does not affect matching.
- Sensitivity slider; per-class enable/disable; quiet hours; auto-pause-on-call toggle.
- Privacy panel: exactly what is stored/sent (event metadata only — show a sample JSON), clip-retention opt-in for labeling, "wipe local data".

### History window (egui + `egui_plot`; the offline-mode UX, but available in every mode)
- **Today**: timeline strip (dots colored by type, hover = time/confidence/duration), counts by type.
- **Trends**: 7/30-day stacked bars by type + congestion-score line; monitored-hours overlay so a quiet *unmonitored* day isn't a "good" day.
- **Event list**: filter by type/date; per-event ✕ false-positive (feeds Phase B, tombstones).
- **Day list** (SwiftUI): one local day's events, newest first, all types or one, opened from a bar of the 7-day chart or from Browse by Day, with previous/next day controls. It has the same actions as the recent list, so an event of any age can be corrected. The rules live in `day_events_at_offset` (`crates/app/src/state.rs`): the day starts at the same UTC offset as its bar; the type is the corrected one; reported misdetections are listed and deleted events are not; events judged while the list is open stay on it even when their type no longer matches; a list cut at its limit says how many events there are.
- **Needs review**: a filter over the past week's events that carry decision uncertainty and have no feedback yet, most uncertain first, at most 50. The rules live in `crates/app/src/review.rs`:
  1. margin under 0.10, smallest first;
  2. then confidence under 0.40 (native) or 0.72 (prototype), furthest below first;
  3. then a commonly confused pair — cough/sniffle, sneeze/nose blow, hawk/throat clearing, hawk/speech, snort-suck/breathing — with a margin under 0.25 or, without a margin, a runner-up YAMNet scored at least 0.25.

  Confirming, reporting or correcting an event takes it off the list; undoing that puts it back.
- **Export**: CSV / JSON of any date range — works in offline-strict mode (the escape hatch if the user never wants the network path at all).

---

## 7. PHR backend integration (`bherila/phr`)

> Implemented in the `bherila/phr` repo; summary here so this spec stands alone.

### Auth
- Most of the PHR API (`/api/phr/*`) is session-cookie only (`['web','auth']`). The endpoints below instead sit behind `AuthenticateWebOrMcpRequest`, which accepts a browser session or `Authorization: Bearer <token>`.
- The bearer token is either a per-device key (`phr_device_keys`, stored as a hash, individually revocable) or the older per-user key (`users.mcp_api_key`). Expired and revoked tokens are refused.
- The Apple app gets its device key through "Sign in with PHR" (browser device pairing: `/device-pairing`, then `POST /api/device-pairing/exchange`); pasting a token works too. The app keeps it in the OS keychain (via the `keyring` crate on desktop — Keychain on macOS, Credential Manager on Windows).

### Endpoints
```
POST   /api/phr/patients/{patient}/respiratory-events/batch
       { events: [ {client_event_uuid, event_type, occurred_at, tz_offset_min,
         duration_ms, confidence, burst_count, peak_dbfs?, mean_dbfs?,
         noise_floor_dbfs?, runner_up_class?, runner_up_score?,
         decision_margin?, win_source?, source, device_id, model_version}, ≤500 ] }
  →    { results: [ {uuid, status: accepted|duplicate|rejected, reason?} ] }

DELETE /api/phr/patients/{patient}/respiratory-events/batch   { uuids: [ ..., ≤500 ] }
  →    { deleted, results: [ {uuid, status: deleted|not_found} ] }
POST   /api/phr/patients/{patient}/respiratory-events/flag-batch
       { items: [ {uuid, false_positive, corrected_to}, ≤500 ] }
  →    { flagged, results: [ {uuid, status: flagged|not_found} ] }
GET    /api/phr/patients/{patient}/sinus-event-feedback       (ETag / If-None-Match)
  →    { sinus_event_feedback: [ document ] }
PUT    /api/phr/patients/{patient}/sinus-event-feedback/batch   { documents: [ document, ≤100 ] }
  →    { results: [ {source_event_uuid, status: applied|stale|conflict|rejected,
         code?, reason?, document} ] }
       document: { source_event_uuid, event_type (response only), state, target_class,
         embedding, embedding_dim, model_version, peak_dbfs, mean_dbfs,
         noise_floor_dbfs, capture_device_id, actor_device_id, feedback_updated_at,
         server_revision (response only) }
GET    /api/phr/patients/{patient}/respiratory-events?from=&to=&type=&include_false_positives=
GET    /api/phr/patients/{patient}/respiratory-events/summary?from=&to=   (daily buckets)

GET    /api/phr/patients/{patient}/sinus-settings
PUT    /api/phr/patients/{patient}/sinus-settings
       { settings: {...}, updated_at, device_id }
  →    { applied, sinus_settings: { settings, updated_at, ... } }

GET    /api/phr/patients/{patient}/sinus-enrollments
POST   /api/phr/patients/{patient}/sinus-enrollments/batch    { enrollments: [ ..., ≤100 ] }
DELETE /api/phr/patients/{patient}/sinus-enrollments/batch    { uuids: [...] }
```

`flag-batch` is declarative — the current state, not a delta — so clearing a
flag is `false_positive: false` with a null `corrected_to`. `not_found` is
terminal client-side, so a flag on an event the server never accepted cannot
retry forever. Reads exclude false positives by default and bucket by
`COALESCE(corrected_to_event_type, event_type)`.

**Event feedback** is last-write-wins on (`feedback_updated_at`,
`actor_device_id`), compared bytewise by the PHR and every client. The PHR returns
the document that stands whether or not it was the one sent, and the client adopts
it unless the user has answered later in the meantime. Events go first, so feedback
finds its event. Examples derived from feedback are never uploaded as enrollments;
the client says so with `X-Sinus-Sentinel-Sync-Version: 2`, and the PHR then refuses
enrollments with a `source_event_uuid`. A pull reloads the live matcher only if it
changed an example. Feedback on another device's event is dropped once the PHR no
longer lists it.

A refused document is held back: 15 minutes for `clock_skew` (dated more than five
minutes ahead; redated if this device's clock turns out to have been wrong), and 24
hours for `event_missing` (or until the event uploads) and `invalid`.

A server predating the settings/enrollment endpoints answers 404; the client
skips those steps rather than failing the flush. Without the feedback endpoint, all
feedback works on the device alone, flags use `flag-batch`, and the client asks again
every six hours and at each launch.

### Table `phr_respiratory_events`
Mirrors the client store: `id`, `phr_patient_id` FK, `client_event_uuid` (unique per patient — the idempotency key), `event_type` (string, validated against the taxonomy), `occurred_at` datetime + `tz_offset_min`, `duration_ms`, `confidence`, `burst_count`, `peak_dbfs`/`mean_dbfs`/`noise_floor_dbfs`, `runner_up_class`/`runner_up_score`/`decision_margin`/`win_source`, `source`, `device_id`, `model_version`, `false_positive_at`, `corrected_to_event_type`, `corrected_at`, timestamps. Model uses `SerializesDatesAsLocal`, `BelongsTo` PhrPatient, follows existing `Phr*` conventions; patient authorization mirrors the other PHR controllers (owner/access grants).

### Tables `phr_sinus_settings`, `phr_sinus_enrollments`
`phr_sinus_settings`: one row per patient — a JSON `settings` document plus the client's `settings_updated_at` (the last-write-wins comparand, rejected if more than 5 minutes in the future) and the server's own `received_at`. Only detection-shaping keys sync (`sensitivity`, `quiet_start`, `quiet_end`); `server_url`, `patient_id`, `device_id`, `model_path` and `mode` are device-local — sync mode is per-machine network policy, and pulling `offline-strict` onto a second machine would silently disable its sync.

`phr_sinus_enrollments`: Teach-mode examples keyed on `client_enrollment_uuid`. Both `client_enrollment_uuid` (`BINARY(16)`) and `embedding` (`VARBINARY(16384)`) are raw binary — byte-identical to the device's SQLite BLOBs, so no float is reformatted in the round trip — carried over the wire as base64. A negative may set `source_event_uuid`, linking it to the event whose misdetection produced it; older clients did, and current ones only delete such rows, since event feedback replaces them.

The routes in `routes/api.php` of `bherila/phr`, with their form requests under `app/Http/Requests/PHR/`, are the authoritative contract.

### Web UI (later, separate PR)
A "Respiratory" card on the PHR patient page: trend chart (reuse the vitals-trend chart pattern), correlation with medication start/stop dates. Not required for the desktop app to ship.

---

## 8. Privacy & security posture

1. **No raw audio persistence, no raw audio egress** — the network layer can only serialize the event and enrollment schemas; there is no code path that uploads audio. Opt-in labeling clips are local-only files, wiped by "wipe local data". Reporting a missed sound needs none either: it looks through at most 12 s of analysis results (embeddings, scores, levels) held in memory while the microphone is live, and stores one window's, only when the user names a sound in it (§4.1).
1a. **Derived embeddings do egress, and only to a PHR the user connected.** Teach-mode enrollments, and the embeddings of events the user gave feedback on, sync so a personalized detector follows the user between machines. These are opaque 1024-value YAMNet vectors from which audio cannot be reconstructed; they never leave the device in offline-first-without-sync or offline-strict. The embeddings of all other events are retained only so that feedback can still be given on them: a separate, strictly local set, pruned after 30 days. The mic-permission string and the Settings footer must both describe this accurately — "only event metadata is ever sent" is no longer a true statement of the system.
2. On-device inference only. No cloud ASR/classification of any kind.
3. macOS mic-permission usage string states plainly: "detects coughs/sniffles locally; no audio is recorded or sent." The OS mic indicator (orange dot) is on while listening. Pause, quiet hours, and the default OS low-power-mode policy release the microphone completely and open a fresh capture session on resume. Quiet hours release it once the machine has been idle for `IDLE_FOR_QUIET_HOURS` (5 min), not for the whole window: the window is a proxy for the user being away (§13 q4), and someone awake at 3am at their own keyboard is monitored like any other hour. The guarantee is therefore "the microphone is released while you are away from the machine", and the orange dot can appear inside the window — which is the honest reading, since the alternative is holding the mic open all night to discard what it hears. Whether the guarantee is in force is never inferred from the clock alone; a platform with no honest idle signal (iOS, where the device is in the user's pocket and there is no absence to detect) falls back to the literal window.
4. Event payloads contain no free text and no identifiers beyond `device_id` (random UUID) and the patient id.
5. Token in OS keychain, never in config files. TLS only (rustls); server URL pinned in settings.
6. SQLite DB in the platform app-data dir with user-only permissions. (SQLCipher considered; deferred — the threat model is a personal machine.)

---

## 9. Resource budget (acceptance targets — single process, no helper processes ever)
| State | CPU | RSS |
|---|---|---|
| Quiet room (gate closed) | <0.5 % of one core | <50 MB |
| Active classification burst | <8 % of one core | <70 MB |
| Settings/history window open | event-driven repaint only | +~30 MB, released on close |
Battery-relevant: the callback coalesces worker wakes into 50 ms gate hops; quiet
audio retains bounded raw pre-roll but performs no FFT or inference. There is no
busy polling or continuous render loop: worker status changes request egui
repaints, hidden history performs no database/chart work, and sync sleeps until a
queue signal or exact flush/quiet-hours deadline. ONNX CPU fallback is
single-threaded; macOS prefers CoreML on CPU + Neural Engine. CI drives the
complete streaming pipeline through a 10-minute quiet-room soak.

---

## 10. Mobile companion (stretch, same core)

- `crates/core` (pipeline, store, sync, offline-strict) compiles for iOS/Android regardless of shell. **Shell chosen at M6** from three candidates:
  1. **Tauri 2 mobile shell** — webview UI. On mobile a webview is idiomatic and WKWebView is cheap; the resource argument against desktop webviews doesn't transfer. Lowest-effort path; UI written in web tech for mobile only.
  2. **egui via winit on Android** (works today; iOS support is experimental) — maximum code share with the desktop window.
  3. **Slint** — native-rendered declarative UI, royalty-free license, Android supported / iOS maturing.
- **Foreground-only capture v1**, with **keep-awake** (`FLAG_KEEP_SCREEN_ON` / `isIdleTimerDisabled`, or the shell's plugin) holding the screen on while the session runs (matches the "keeps phone awake while running" idea) — a deliberate dodge of iOS background-audio entitlement review and Android foreground-service policy for the personal-use MVP.
  - Android later: `FOREGROUND_SERVICE_MICROPHONE` service → true background monitoring is feasible.
  - iOS later: `audio` background mode technically works but is App Store-fragile; personal sideload (free dev profile / TestFlight) doesn't care.
- Sync/queue/offline-strict behave identically (same crate). `source` = `mobile-ios|mobile-android`.
- Distribution: personal use only — sideload iOS via Xcode/TestFlight; Android via direct APK. No store submission planned.
- Explicit non-goal: always-on wearable-style monitoring on phone. Desktop is the primary sensor; mobile is for on-the-go sessions (commute, bedside).

## 11. Repo & delivery plan

**Repo:** `sinus-sentinel` (name confirmed 2026-07-13; github.com/bherila/sinus-sentinel, private):
```
sinus-sentinel/
├── crates/
│   ├── core/          # audio, gate, dsp, inference, sessionizer, store, sync (no UI deps)
│   └── cli/           # headless: run pipeline on wav files; bench; calibrate thresholds
├── apps/desktop/      # eframe app: tray-icon + winit + egui settings/history window
├── apps/mobile/       # M6; shell TBD per §10 (Tauri 2 / egui-android / Slint)
├── model/             # yamnet.onnx, trained head + training script
├── testdata/          # golden WAV corpus (positives per class + hard negatives)
├── docs/SPEC.md       # this document, kept current
└── .github/workflows/ # fmt+clippy+test+golden-corpus scorecard; cargo-dist releases
```
CI: `cargo fmt --check`, `clippy -D warnings`, `cargo test` (core runs the golden-wav corpus and emits the precision/recall scorecard), `cargo-dist` release jobs for macOS (signed + notarized) and Windows. Pure-cargo toolchain — no Node.

### Milestones
| | Deliverable | Acceptance |
|---|---|---|
| **M0** | Repo bootstrap, CI, tray skeleton (tray-icon + winit) w/ pause toggle | icon runs on both OSes |
| **M1** | Audio pipeline + YAMNet 4-class detection, CLI harness + golden corpus | golden-wav scorecard in CI; live sniff detected E2E |
| **M2** | SQLite store + sessionizer + history window (egui_plot) | events survive restart; false-positive ✕ works |
| **M3** | Sync engine + backend endpoints live (`bherila/phr`) | batch upload idempotent; backoff verified by yanking Wi-Fi |
| **M4** | Offline-strict mode + export; settings polish; signed builds | offline-strict provably makes zero network calls (test: DNS-blackhole run) |
| **M5** | Teach mode + Phase B-lite prototype recognition (hawk / nose_blow / snort_suck) + labeling loop | enrolled classes detected live; ≥80 % precision on a held-out self-labeled set; B-full head only if it beats prototypes |
| **M6** | Mobile shell (path chosen per §10) w/ keep-awake (stretch) | session on phone logs to same PHR patient |

## 12. Risks & mitigations
- **False positives during speech** → YAMNet speech-guard suppression (§4.1); per-class thresholds; ✕ feedback loop.
- **AudioSet coverage gaps for hawk/suck** → enrollment + prototype matching (Phase B-lite) rather than hoping; sniffle/cough/throat-clear alone already produce a useful congestion signal in v1.
- **Enrolled prototypes aren't speaker-ID** → personalization biases toward the enrolled user but a similar-sounding housemate can still match; mitigations: negatives enrollment, ✕ feedback, and honesty in the UI ("events near others may include them").
- **Deliberate enrollment samples ≠ spontaneous events** → treat enrollment as bootstrap; refine with organic one-tap examples during week one (§5).
- **Quiet events (sniffle at 3 m)** → detection radius is honestly ~arm's-length-to-desk; document it; mobile companion covers away-from-desk.
- **"Monitored hours" bias** (fewer events because app was off) → history charts always normalize per monitored-hour (§2, §6).
- **macOS notarization friction for mic apps** → standard entitlements + usage string; budgeted in M4, not an afterthought.
- **Scope creep toward medical claims** → taxonomy + score stay descriptive; no thresholds framed as diagnoses.

## 13. Open questions
1. Repo name — `sinus-sentinel` acceptable?
2. Should the PHR web UI card (§7) land with M3 or wait for real data volume?
3. Sneeze: log by default or keep off (allergy noise vs sinus signal)?
4. Quiet-hours default (e.g. suppress 23:00–07:00 when the machine is on but you're likely elsewhere/asleep)?
5. Scoped device tokens: worth doing before mobile (which multiplies stored-token copies)?
6. Mobile shell (§10): decide Tauri 2 vs egui-android vs Slint at M6 — default lean is Tauri 2 for lowest effort, since webview economics on mobile differ from desktop.
