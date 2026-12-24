import Foundation
import Observation
import SinusAppleFFI

/// Owns everything that must exist exactly once per process: the `AppleEngine`
/// (and with it this machine's instance lock), the audio capture service, and
/// the models built on top of them.
@MainActor
@Observable
final class EngineHost {
    let monitor: MonitorModel
    let history: HistoryModel
    let sync: SyncModel
    let training: TrainingModel
    let missedSound: MissedSoundModel
    var errorMessage: String?

    init() {
        let monitor = MonitorModel()
        let history = HistoryModel()
        let sync = SyncModel()
        let training = TrainingModel()
        let missedSound = MissedSoundModel()
        self.monitor = monitor
        self.history = history
        self.sync = sync
        self.training = training
        self.missedSound = missedSound
        monitor.onError = { [weak self] in self?.errorMessage = $0 }
        history.onError = { [weak self] in self?.errorMessage = $0 }
        training.onError = { [weak self] in self?.errorMessage = $0 }
        // Closes chunk 12's gap: the tray app requests a sync after every
        // flag, and Swift did not. A hook rather than a reference to
        // `SyncModel`, so `HistoryModel` keeps not knowing what else exists.
        // Fires only when the feedback result actually requires a sync —
        // not on every flag, since a device-local confirm need not upload.
        history.onSyncRequired = { [weak self] in self?.sync.syncNow() }
        sync.onStatusChanged = { [weak history] in history?.refresh() }
        missedSound.onSyncRequired = { [weak self] in self?.sync.syncNow() }
        missedSound.onHistoryChanged = { [weak history] in history?.refresh() }
        missedSound.onTrainingChanged = { [weak training] in training?.refresh() }
        training.onTrainingChanged = { [weak self] in self?.sync.syncNow() }
        monitor.onCaptureStopped = { [weak training] in training?.cancelTake() }

        do {
            let support = try Self.applicationSupportDirectory()
            let database = support.appendingPathComponent("events.db")
            let (runner, modelReady) = Self.modelRunner()
            let engine = try AppleEngine(
                config: AppleEngineConfig(
                    databasePath: database.path,
                    platform: Self.platform
                ),
                model: runner
            )
            let audio = AudioMonitoringService(engine: engine)
            history.attach(engine: engine)
            monitor.attach(engine: engine, audio: audio)
            training.attach(engine: engine, audio: audio, modelReady: modelReady)
            missedSound.attach(engine: engine, modelReady: modelReady)
            monitor.onHistoryChanged = { [weak history] in history?.refresh() }
            history.refresh()

            do {
                try sync.start(engine: engine, tokens: KeychainTokenProvider())
            } catch {
                // Offline is a legitimate steady state: monitoring and
                // history keep working with no PHR connection, and every
                // `SyncModel` write below no-ops without a controller — the
                // same shape `MonitorModel`/`HistoryModel` use for a nil
                // engine.
                errorMessage = error.localizedDescription
            }
        } catch AppleEngineError.AlreadyRunning {
            monitor.markBlockedByOtherInstance()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    /// Why "I just made a sound" cannot be used right now, or nil when it can.
    var missedSoundUnavailableReason: String? {
        missedSound.unavailableReason(
            capturing: monitor.isCapturing,
            recordingTake: training.phase == .armed || training.phase == .recording
        )
    }

    /// Called from `SinusSentinelApp`'s `scenePhase` observer when iOS
    /// backgrounds the app.
    func enterBackground() {
        // An active session declares the audio background mode and keeps the
        // process running, so tearing sync down under it would be wrong —
        // only suspend when there is no live session to keep the process
        // alive. A suspended process holding a blocked reqwest socket wakes
        // badly, and `SyncDriver` is cheap to recreate on `enterForeground`.
        guard !monitor.isCapturing else { return }
        sync.suspend()
    }

    /// Called from `SinusSentinelApp`'s `scenePhase` observer when iOS
    /// foregrounds the app.
    func enterForeground() {
        sync.resume()
    }

    private static var platform: ApplePlatform {
        #if os(iOS)
        return .ios
        #else
        return .macos
        #endif
    }

    private static func applicationSupportDirectory() throws -> URL {
        let root = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first!
        let directory = root.appendingPathComponent("SinusSentinel", isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true
        )
        return directory
    }

    /// `modelReady` reports whether the compiled Core ML model was actually
    /// found, rather than leaving Training to guess from the fallback runner's
    /// behavior — the fallback stays exactly what it was, just now labeled.
    private static func modelRunner() -> (runner: ModelRunner, modelReady: Bool) {
        if let compiled = Bundle.main.url(forResource: "yamnet", withExtension: "mlmodelc"),
           let runner = try? CoreMLYamnetRunner(compiledModelURL: compiled) {
            return (runner, true)
        }
        return (PreviewModelRunner(), false)
    }
}
