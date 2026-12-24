# Apple client architecture

## Direction

Apple clients use native SwiftUI, AVFoundation, Core ML, Charts, and platform
lifecycle APIs. Rust remains the shared source of truth for:

- energy gate, log-mel frontend, decision rules, and sessionization;
- event persistence and settings;
- personalized prototype matching;
- history buckets and congestion scoring;
- which events need review, in what order and why.

SwiftUI is the client on macOS and iPhone. **egui is the Windows client.** The
tray app still builds and runs on macOS and is still the binary the releases
ship, but it is no longer where macOS features are added: anything that would
otherwise be written twice belongs in `sinus-app`, and the second copy of it in
`apps/desktop` exists to serve Windows. Retiring the macOS egui build is a
separate change and no Windows code is removed for it.

That split is why the parity work moved policy rather than reimplementing it.
The flag rules, Teach scoring and the sync scheduler now live in `sinus-app`;
`apps/desktop` is a renderer over them and `crates/apple` is a marshaller. A
rule that exists in only one of the two shells is a bug, not a platform
difference — the deliberate platform differences are listed below and are all
about what the OS can honestly tell us.

## Boundary

`crates/app` is a UI-independent application library. A platform starts an
explicit monitoring session, converts microphone input to 16 kHz mono float PCM,
and pushes chunks into `MonitoringEngine`. Rust returns only structured events.
Stopping a session flushes its tail, resets detector clocks/cooldowns, and rejects
later PCM until another session starts.

`crates/apple` exposes that layer with UniFFI. Swift implements `ModelRunner`
using Core ML and receives gate-active `[96, 64]` log-mel patches. Keeping Core ML
native avoids shipping ONNX Runtime on iPhone and keeps quiet audio entirely on
the Rust gate-only path.

The Swift shell owns:

- microphone permission and user-visible session controls;
- `AVAudioSession` / `AVAudioEngine`;
- sample-rate/channel conversion;
- background, interruption, and route lifecycle;
- Core ML execution;
- the PHR bearer token, in the Keychain;
- Swift Charts and all accessibility/presentation behavior.

No raw PCM crosses into persistence or networking.

## Shell shape

One SwiftUI target, two shells. `#if os(macOS)` / `#if os(iOS)` appears only in
`SinusSentinelApp`, `AppDelegate`, `MenuBarContent`, `RootTabView`, and a
handful of marked lines where a control has no home on the other platform.
Every model, and the whole Rust surface, is shared.

macOS is menu-bar-first, matching the tray app it replaces: a `Window` (not a
`WindowGroup` — there is one history per machine, and a group would let the user
open several views of it that then have to be kept in agreement), a
`MenuBarExtra`, and a `Settings` scene. `LSUIElement` puts the process in
`.accessory` activation policy, which means no Dock icon *and no application
menu* — so `Settings…` and its ⌘, have nowhere to attach and silently do
nothing. `AppDelegate` therefore makes the activation policy track whether an
ordinary window is open, raising to `.regular` immediately before showing one
and dropping back when the last one closes. It toggles on window open/close
only, never on activation, or the menu-bar item flickers.

iOS has neither a menu bar nor a `Settings` scene, so `RootTabView` gives it a
`TabView` of History / Train / Settings, each in its own `NavigationStack`, and
the settings pane is a list pushing to the same General/PHR/About forms macOS
shows as tabs. Two controls that live in the macOS menu bar have no menu bar to
live in and are re-sited rather than dropped: pause moves next to Start/Stop in
the History tab, and "Sync now" into Settings › PHR.

The lifecycle rule is iOS-only. On `scenePhase == .background` with **no active
monitoring session**, the shell calls `SyncController::shutdown(3000)` and
releases the controller. A flush blocks on a socket for up to the HTTP client's
30-second timeout, and a process suspended mid-flush resumes holding a
connection the network has long since moved on from; `SyncDriver` is cheap to
rebuild on `.active`. The "no active session" condition is what keeps this from
being wrong in the one case that matters: a session declares the audio
background mode and keeps the process running, so there is nothing to be
suspended mid-flush and no reason to stop syncing.

## Who owns the token

On Apple platforms Rust never stores the bearer token. The Keychain item is
bound to the app's code signature, which is something only the shell can
satisfy, so Swift implements the `TokenProvider` foreign trait over
Security.framework and Rust reaches the token through it. The `keyring` feature
in `sinus-core` and `sinus-desktop` stays for the Windows tray app;
`sinus-apple` does not reference it.

`ForeignTokenStore` adapts that trait to `sinus_core::token::TokenStore` and
caches. `SyncEngine::bearer()` runs once per HTTP request and a flush makes up
to five, so an uncached provider turns a backoff storm into a Keychain-prompt
storm — the same reason `KeyringTokenStore` caches. Token writes therefore go
through `SyncController::set_token` rather than Swift writing the Keychain
directly; a direct write would leave that cache serving a stale token until
relaunch.

Two failures the shell distinguishes by message text, because they need
different remedies: `"no API token configured"` means send the user to
Settings › PHR, and anything containing `"keychain"` means the read itself
failed.

## Who schedules sync

Rust. `SyncController` runs `sinus_app::sync::SyncDriver` on its own thread
against a third `Store` connection — `Store` is not `Sync`, `tick` needs
`&mut Store`, and a flush blocks on HTTP for up to 30 seconds, so it can share
neither the writer nor the reader. Reimplementing the backoff and rebuild rules
in Swift would have meant two schedulers to keep in agreement.

Status is pushed to a `SyncObserver`, not polled: the thread sleeps between
ticks, so a poll would be either stale or a reason to wake it. The observer is
called on the driver thread, so Swift implementations hop to the main actor
before touching UI state.

When a flush brings down new Teach takes, or feedback from another device that
changes a classifier example, the driver thread reloads the engine's live matcher
itself; Swift has nothing to forward.

`SyncController::new` takes `Arc<AppleEngine>`, which is what makes it
structurally impossible to sync a database this process does not own — the
engine holds the `InstanceGuard`. The driver thread holds its own reference for
the same reason: `Drop` signals stop without joining, so the thread can outlive
the controller, and releasing the guard mid-flush would let another shell take
the machine. `shutdown(timeout_ms)` is the bounded, deterministic stop; `Drop`
deliberately does not block, since a 30-second flush would otherwise hang
whatever released the last reference.

## Who enforces quiet hours and pause

The shell, on both platforms, and for the same reason each time: the engine
holds no clock.

Quiet hours release the microphone, like pause and the battery policy — SPEC
§8.3 makes that a privacy guarantee, and a mic held open for hours to discard
everything it hears is the one thing that guarantee exists to rule out. So
quiet hours are not a `suppress_persistence` variant; they are a fourth input
to the one place that decides whether the mic should be live.

*When* they apply is the interesting part. The window is a proxy for the user
being **away** (SPEC §13 q4) — a machine left running overnight logs a
housemate and the street, not the user's coughs. Someone awake at 3am at their
own keyboard should still be monitored. So the rule is
`sinus_app::sync::suppress_for_quiet_hours(in_window, idle)`: a pure function,
shared with the tray app, because this is policy and policy lives in
`sinus-app`. The window syncs through the PHR; "am I at *this* keyboard"
cannot and must not.

`UserIdleMonitor` supplies the idle half, mirroring
`apps/desktop/src/power.rs::user_idle`. It returns an optional on purpose:
`nil` means "no honest signal" and falls back to the literal window, whereas a
zero fallback would read as "the user just touched the machine" and hold the
mic open all night on any query failure. **iOS always returns `nil`** — the
device is in the user's pocket, so there is no absence to detect, and deriving
a proxy from app-active or screen-lock state would quietly redefine quiet
hours as "whenever your screen is off". The asymmetry is deliberate.

That release creates a problem worth naming: the status poll that feeds the
gate indicator only runs *while capturing*, so once quiet hours release the
mic it stops, and nothing would notice the user coming back. A second, slower
timer therefore runs for as long as a session is *requested* — the opposite
lifetime rule — at the 30 s cadence the tray app's capture worker also uses.
The tray app's `suspension_wait` was shortened from an hour to match: idle can
lift at any moment, and an hour-scale park would mean sitting back down at your
desk and not being monitored until the next check.

`set_pause` persists the pause and nothing else. The shell releases the
microphone, exactly as the tray app drops its stream — the same reasoning as
the battery policy, since skipping analysis alone leaves the audio hardware
awake. Pause is therefore the third input to the one place that decides
whether the mic should be live, alongside the user's session intent and Low
Power Mode. A timed pause ends by wall clock with nothing to call back, so the
shell arms a one-shot timer for its deadline; `PauseSnapshot.paused` is
re-derived on read, so a pause that expired while the app was closed is
already over by the time it is restored at launch.

## One app per machine

Both macOS shells read `~/Library/Application Support/SinusSentinel/events.db`,
which is the point — one history, one set of settings, one device identity in the
PHR. It also means two of them listening at once would run two independent
detectors over one microphone and log every cough twice.

So `sinus_app::instance` is now shared rather than desktop-private, and the lock
is scoped to the *data directory*, not to a shell or a bundle id. The OS owns the
file lock, so it is released on a crash with no stale-PID handling. Whichever app
starts first owns the machine:

- the tray app losing the race writes an activation marker and exits, as before;
- the Apple shell losing the race fails `AppleEngine::new` with `AlreadyRunning`
  *before* opening the database or the microphone, and shows an explanatory
  screen instead of a half-live UI.

`AppleEngine::take_activation_request` consumes that marker, so a SwiftUI owner
can now raise its window when a second launch bounces off the lock. The Swift
shell has yet to poll it — until it does, launching the tray app against a
SwiftUI owner still exits silently.

Everything that is not platform knowledge now comes from that shared database.
`AppleEngineConfig` carries only the database path and the platform;
sensitivity, the battery policy and the device id are read from the store, so a
shell cannot reset a synced setting just by launching (it previously forced
sensitivity back to 0.5 and minted a second device id in `UserDefaults`).

Both Apple bundles use `com.bherila.sinus-sentinel`, matching the shipped tray
app: one product identity for the microphone grant, the keychain item and any
future notarized replacement. `open -n` launches the built prototype by path so
LaunchServices cannot substitute the other bundle registered under that id.

## Battery policy

`ProcessInfo.isLowPowerModeEnabled` is the one signal both Apple platforms share
(iOS 9+, macOS 12+), and the system posts `NSProcessInfoPowerStateDidChange` on
every transition, so `LowPowerMonitor` never polls. When Low Power Mode turns on
and the `pause_low_power` setting is enabled — the default, and the same store
row the desktop tray uses, so a Mac running both shells agrees with itself — the
shell tears down the `AVAudioEngine` tap and deactivates the audio session. That
releases the microphone rather than merely skipping analysis, which is what
actually lets the audio hardware and its 20-per-second wake-ups idle.

The user's intent is kept separately from whether capture is running
(`sessionRequested` vs `isCapturing`), so a session suspended for battery resumes
by itself when the device leaves Low Power Mode instead of silently ending.

## Cost of the hot path

Two things run continuously while a session is active, and both are kept off the
allocator:

- the converted 16 kHz buffer is allocated once per session and reused across
  the ~20 tap callbacks a second, not rebuilt per callback;
- Core ML outputs are copied out through `withUnsafeBufferPointer`, because the
  `MLMultiArray` subscript boxes each element in an `NSNumber` — roughly 1,500
  allocations per inference, on every gate-active window.

Projections (`history`, `day_events`) read through a second SQLite connection
rather than the mutex that serializes the detector. WAL readers never block on
the writer, so a UI refresh cannot stall behind a Core ML inference holding the
engine lock.

## Monitoring through screen lock

The iOS shell declares `UIBackgroundModes = audio`, activates an
`AVAudioSession` recording category only after the user starts monitoring, and
deactivates it when monitoring stops. This is the intended mechanism for an
active recording session to continue when the app backgrounds or the phone
locks. Apple explicitly recommends that recording apps keep the session active
only while they are recording.

This behavior cannot be proven on Linux or fully represented by Simulator
testing. The Mac handoff must verify it on a physical iPhone, including phone
calls, alarms, Siri, Bluetooth route changes, media-service resets, thermal
pressure, and low-power mode.

Apple references:

- [Audio playback, recording, and processing](https://developer.apple.com/documentation/avfoundation/audio-playback-recording-and-processing)
- [Requesting microphone permission](https://developer.apple.com/documentation/avfaudio/avaudioapplication/requestrecordpermission(completionhandler:))
- [Audio session activation and background recording](https://developer.apple.com/library/archive/documentation/Audio/Conceptual/AudioSessionProgrammingGuide/ConfiguringanAudioSession/ConfiguringanAudioSession.html)
- [Swift Charts](https://developer.apple.com/documentation/Charts)

## Build contract

On a Mac:

```bash
make apple-ios-run       # or apple-ios-build
make apple-macos-run     # or apple-macos-build
make apple-test          # no-XCTest model-layer tests, apps/apple/Tests/
```

Both build commands compile Rust first, generate bindings from that exact
binary, and then invoke Swift. There is no stale/prebuilt library fallback.
`apple-test` does the same, then compiles `apps/apple/Tests/` — a curated
subset of `Sources/Models/` plus a plain `swiftc`-driven top-level-code binary,
no Xcode project or XCTest bundle required — and runs it.

The iOS half needs a full Xcode with an iOS 17+ Simulator runtime, not just the
Command Line Tools: without one, `xcrun --sdk iphonesimulator` cannot resolve an
SDK and `make apple-ios-build` fails before it reaches any Swift. A Mac with
Command Line Tools only can still build and run the macOS shell, and CI's
`apple-native` job builds both, plus `apple-test` — so an iOS-only compile
error is caught there rather than locally.

On Linux:

```bash
cargo test -p sinus-app -p sinus-apple
make apple-bindings-check
```

CI regenerates the committed Swift/header files and fails on any diff. UniFFI
generates Swift sources, a C header, and a module map; it does not build or sign
the Apple binaries, which is why the Mac continuation remains mandatory.
