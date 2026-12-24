import Foundation

/// A fake `MissedSoundEngineProtocol` that plays back canned replies. The model
/// calls it off the main actor, one call at a time.
private final class MockMissedSoundEngine: MissedSoundEngineProtocol, @unchecked Sendable {
    var replies: [Result<MissedSoundReply, Error>] = []
    var undoResult: Result<MissedSoundResult, Error> = .success(makeMissedSoundResult())
    var calls: [String] = []

    func reportMissedSound(eventType: AppleEventType) throws -> MissedSoundReply {
        calls.append("report \(eventType.displayName)")
        return try replies.removeFirst().get()
    }

    func missedSoundReply() throws -> MissedSoundReply {
        calls.append("reply")
        return try replies.removeFirst().get()
    }

    func undoMissedSound(eventUuid: String) throws -> MissedSoundResult {
        calls.append("undo \(eventUuid)")
        return try undoResult.get()
    }
}

private func makeMissedSoundResult(
    message: String = "answer",
    undoEventUuid: String? = nil,
    historyChanged: Bool = false,
    trainingChanged: Bool = false,
    syncRequired: Bool = false
) -> MissedSoundResult {
    MissedSoundResult(
        message: message,
        undoEventUuid: undoEventUuid,
        historyChanged: historyChanged,
        trainingChanged: trainingChanged,
        syncRequired: syncRequired
    )
}

@MainActor
private func makeModel(_ engine: MockMissedSoundEngine) -> MissedSoundModel {
    let model = MissedSoundModel()
    model.attach(engine: engine, modelReady: true)
    return model
}

@MainActor
func testMissedSoundModel() async {
    // The model asks until Rust has an answer, and shows that answer as it came.
    do {
        let engine = MockMissedSoundEngine()
        engine.replies = [
            .success(.listening(retryAfterMs: 1)),
            .success(.listening(retryAfterMs: 1)),
            .success(.finished(result: makeMissedSoundResult(message: "Logged a sniffle.", undoEventUuid: "event-1"))),
        ]
        let model = makeModel(engine)
        await model.report(.sniffle)
        expect(engine.calls == ["report Sniffle", "reply", "reply"], "polls until the answer is there")
        expect(model.message == "Logged a sniffle.", "shows Rust's wording")
        expect(model.canUndo, "an answer with an event can be undone")
        expect(!model.isListening, "stops listening once answered")
    }

    // Each hook fires only for its own bit.
    do {
        let engine = MockMissedSoundEngine()
        let model = makeModel(engine)
        var fired: [String] = []
        model.onHistoryChanged = { fired.append("history") }
        model.onTrainingChanged = { fired.append("training") }
        model.onSyncRequired = { fired.append("sync") }

        engine.replies = [.success(.finished(result: makeMissedSoundResult()))]
        await model.report(.cough)
        expect(fired.isEmpty, "a refusal changes nothing")
        expect(!model.canUndo, "a refusal has no undo")

        engine.replies = [.success(.finished(result: makeMissedSoundResult(historyChanged: true)))]
        await model.report(.cough)
        expect(fired == ["history"], "historyChanged alone refreshes history alone")

        fired = []
        engine.replies = [.success(.finished(result: makeMissedSoundResult(trainingChanged: true, syncRequired: true)))]
        await model.report(.cough)
        expect(fired == ["training", "sync"], "training and sync have their own hooks")
    }

    // Undo names the event, reports back, and is offered once.
    do {
        let engine = MockMissedSoundEngine()
        engine.replies = [.success(.finished(result: makeMissedSoundResult(undoEventUuid: "event-1")))]
        engine.undoResult = .success(makeMissedSoundResult(message: "Removed the event.", historyChanged: true, syncRequired: true))
        let model = makeModel(engine)
        var refreshes = 0
        var syncs = 0
        model.onHistoryChanged = { refreshes += 1 }
        model.onSyncRequired = { syncs += 1 }
        await model.report(.sneeze)
        await model.undo()
        await model.undo()
        expect(engine.calls == ["report Sneeze", "undo event-1"], "a second undo does nothing")
        expect(model.message == "Removed the event.", "says what undo did")
        expect(refreshes == 1 && syncs == 1, "undo refreshes and syncs like a report")
    }

    // Failures end the wait and are shown; a failed undo can be tried again.
    do {
        let engine = MockMissedSoundEngine()
        let failure = AppleEngineError.Engine(message: "disk full")
        engine.replies = [.success(.listening(retryAfterMs: 1)), .failure(failure)]
        let model = makeModel(engine)
        await model.report(.cough)
        expect(model.message?.hasPrefix("Could not log the sound: ") == true, "a failed report says so")
        expect(!model.isListening, "a failed report stops listening")

        engine.replies = [.success(.finished(result: makeMissedSoundResult(undoEventUuid: "event-2")))]
        await model.report(.cough)
        engine.undoResult = .failure(failure)
        await model.undo()
        expect(model.message?.hasPrefix("Could not undo: ") == true, "a failed undo says so")
        expect(model.canUndo, "a failed undo can be tried again")
    }

    // The control explains itself whenever it is disabled.
    do {
        let model = makeModel(MockMissedSoundEngine())
        expect(model.unavailableReason(capturing: true, recordingTake: false) == nil, "available while capturing")
        expect(model.unavailableReason(capturing: false, recordingTake: false)?.contains("microphone") == true, "says the microphone is off")
        expect(model.unavailableReason(capturing: true, recordingTake: true)?.contains("training take") == true, "says a take is recording")

        let withoutModel = MissedSoundModel()
        withoutModel.attach(engine: MockMissedSoundEngine(), modelReady: false)
        expect(withoutModel.unavailableReason(capturing: true, recordingTake: false)?.contains("YAMNet") == true, "says the model is missing")
    }
}
