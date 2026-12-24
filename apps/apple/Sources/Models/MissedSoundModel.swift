import Foundation
import Observation
import SinusAppleFFI

/// "I just made a sound": the user names a sound the detector missed. Which
/// sound that was, whether it is logged or corrects an event, and how the answer
/// is worded are all decided in Rust (`sinus_app::missed`). This model asks, waits
/// as long as it is told to, and shows the answer.
@MainActor
@Observable
final class MissedSoundModel {
    /// The answer to the last report, or to undoing it.
    private(set) var message: String?
    /// A report is still being looked up.
    private(set) var isListening = false
    /// Without a real model the engine stores neutral embeddings, and learning from
    /// those would be worse than not learning. See `EngineHost.modelRunner()`.
    private(set) var modelReady = false

    var canUndo: Bool { undoUuid != nil && !isListening }

    var onHistoryChanged: () -> Void = {}
    var onTrainingChanged: () -> Void = {}
    var onSyncRequired: () -> Void = {}

    private var engine: MissedSoundEngineProtocol?
    private var undoUuid: String?

    func attach(engine: MissedSoundEngineProtocol, modelReady: Bool) {
        self.engine = engine
        self.modelReady = modelReady
    }

    /// Why the action is unavailable, or nil when it can be used. Rust refuses too,
    /// so this only saves the user a tap that cannot work.
    func unavailableReason(capturing: Bool, recordingTake: Bool) -> String? {
        guard engine != nil, modelReady else {
            return "This needs the YAMNet model, which is missing from this build."
        }
        if !capturing {
            return "Available while the microphone is on. Use it when a sound you made was not logged."
        }
        if recordingTake {
            return "Available again when the training take is finished."
        }
        return nil
    }

    func report(_ eventType: AppleEventType) async {
        guard let engine, !isListening else { return }
        isListening = true
        message = nil
        undoUuid = nil
        defer { isListening = false }
        do {
            // The engine may be in the middle of an inference, so every call waits
            // for it off the main actor, as in `TrainingModel.finishTake`.
            var reply = try await Task.detached {
                try engine.reportMissedSound(eventType: eventType)
            }.value
            while true {
                switch reply {
                case .finished(let result):
                    apply(result)
                    return
                case .listening(let retryAfterMs):
                    try await Task.sleep(nanoseconds: UInt64(retryAfterMs) * 1_000_000)
                    reply = try await Task.detached {
                        try engine.missedSoundReply()
                    }.value
                }
            }
        } catch {
            message = "Could not log the sound: \(error.localizedDescription)"
        }
    }

    func undo() async {
        guard let engine, let uuid = undoUuid, !isListening else { return }
        // Cleared first, so a second tap cannot undo twice.
        undoUuid = nil
        do {
            apply(try await Task.detached {
                try engine.undoMissedSound(eventUuid: uuid)
            }.value)
        } catch {
            undoUuid = uuid
            message = "Could not undo: \(error.localizedDescription)"
        }
    }

    private func apply(_ result: MissedSoundResult) {
        message = result.message
        undoUuid = result.undoEventUuid
        if result.historyChanged {
            onHistoryChanged()
        }
        if result.trainingChanged {
            onTrainingChanged()
        }
        if result.syncRequired {
            onSyncRequired()
        }
    }
}
