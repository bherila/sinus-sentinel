import Foundation

/// A fake `HistoryEngineProtocol` that records which method fired and
/// returns a canned result/error, so `testHistoryModel` can drive
/// `HistoryModel` without a real `AppleEngine`.
private final class MockHistoryEngine: HistoryEngineProtocol {
    var feedbackResult: Result<AppleFeedbackResult, Error> = .success(makeFeedbackResult())
    var historySnapshot = makeEmptyHistorySnapshot()
    var historyCallCount = 0
    var calledMethods: [String] = []
    var dayError: Error?
    var dayQueries: [DayQuery] = []

    func history(days: UInt32, nowEpochMs: Int64, timezoneOffsetMinutes: Int32) throws -> HistorySnapshot {
        historyCallCount += 1
        return historySnapshot
    }

    func dayEvents(query: DayQuery, nowEpochMs: Int64, timezoneOffsetMinutes: Int32) throws -> DayEvents {
        dayQueries.append(query)
        if let dayError { throw dayError }
        return makeDayEvents(dateIso8601: query.dateIso8601 ?? "2026-07-23")
    }

    func reportFalsePositive(eventUuid: String) throws -> AppleFeedbackResult {
        calledMethods.append("reportFalsePositive")
        return try feedbackResult.get()
    }

    func confirmEvent(eventUuid: String) throws -> AppleFeedbackResult {
        calledMethods.append("confirmEvent")
        return try feedbackResult.get()
    }

    func recharacterize(eventUuid: String, corrected: AppleEventType) throws -> AppleFeedbackResult {
        calledMethods.append("recharacterize")
        return try feedbackResult.get()
    }

    func clearFlag(eventUuid: String) throws -> AppleFeedbackResult {
        calledMethods.append("clearFlag")
        return try feedbackResult.get()
    }
}

@MainActor
func testHistoryModel() {
    // refresh() runs only when the result says the event changed.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)

        engine.feedbackResult = .success(makeFeedbackResult(eventChanged: false))
        model.reportFalsePositive(makeEvent())
        expect(engine.historyCallCount == 0, "eventChanged=false does not refresh")

        engine.feedbackResult = .success(makeFeedbackResult(eventChanged: true))
        model.reportFalsePositive(makeEvent())
        expect(engine.historyCallCount == 1, "eventChanged=true refreshes")
    }

    // onSyncRequired fires only when the result says a sync is required.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        var syncCount = 0
        model.onSyncRequired = { syncCount += 1 }

        engine.feedbackResult = .success(makeFeedbackResult(syncRequired: false))
        model.confirm(makeEvent())
        expect(syncCount == 0, "confirm with syncRequired=false does not request a sync")

        engine.feedbackResult = .success(makeFeedbackResult(syncRequired: true))
        model.confirm(makeEvent())
        expect(syncCount == 1, "confirm with syncRequired=true requests a sync")
    }

    // Each action produces the right message family.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)

        engine.feedbackResult = .success(makeFeedbackResult(effect: .applied))
        model.reportFalsePositive(makeEvent(eventType: .cough))
        expect(
            model.message == "Reported the Cough: it no longer counts here or in the PHR, and detection was updated from this event.",
            "reportFalsePositive uses the report message family"
        )

        model.confirm(makeEvent(eventType: .sneeze))
        expect(
            model.message == "Confirmed the Sneeze and updated detection immediately.",
            "confirm uses the confirm message family"
        )

        model.recharacterize(makeEvent(eventType: .cough), to: .sneeze)
        expect(
            model.message == "Corrected to Sneeze and updated detection immediately.",
            "recharacterize uses the correct message family"
        )

        engine.feedbackResult = .success(makeFeedbackResult(eventChanged: true))
        model.clearFlag(makeEvent())
        expect(
            model.message == "Restored the original event and removed the training derived from this feedback.",
            "clearFlag uses the undo message family"
        )
    }

    // An event judged from Needs Review leaves that list, so the model keeps
    // it for Undo until it is undone or turns out not to exist.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)

        model.confirm(makeEvent())
        expect(model.lastJudged?.uuid == "test-uuid", "a judged event can be undone")
        model.clearFlag(makeEvent())
        expect(model.lastJudged == nil, "an undone event cannot be undone again")

        engine.feedbackResult = .success(makeFeedbackResult(eventChanged: false))
        model.confirm(makeEvent())
        expect(model.lastJudged == nil, "feedback that changed nothing has no undo")

        engine.feedbackResult = .success(makeFeedbackResult())
        model.reportFalsePositive(makeEvent())
        engine.feedbackResult = .failure(AppleEngineError.NotFound(uuid: "test-uuid"))
        model.clearFlag(makeEvent())
        expect(model.lastJudged == nil, "an event that is gone has no undo")
    }

    // A stale uuid produces the distinct NotFound message and still
    // refreshes, so the row that no longer exists disappears from the list.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        engine.feedbackResult = .failure(AppleEngineError.NotFound(uuid: "missing"))

        model.reportFalsePositive(makeEvent())
        expect(model.message == "That event is no longer on this device.", "NotFound produces the stale-row message")
        expect(engine.historyCallCount == 1, "NotFound still refreshes")
    }

    // Recharacterizing back to the class the detector originally recorded is
    // a client-side undo shortcut — it must route through clearFlag rather
    // than calling Rust's recharacterize, matching flag::recharacterize's own
    // rule, so the message comes out in the undo family.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        engine.feedbackResult = .success(makeFeedbackResult(eventChanged: true))

        model.recharacterize(makeEvent(eventType: .cough), to: .cough)
        expect(engine.calledMethods == ["clearFlag"], "recharacterize to the original class routes through clearFlag")

        // On an already-corrected event (original cough, shown as sneeze),
        // picking cough is the undo; picking a third class is a correction.
        engine.calledMethods = []
        model.recharacterize(makeEvent(eventType: .sneeze, originalEventType: .cough), to: .cough)
        expect(engine.calledMethods == ["clearFlag"], "the original class stays the undo even after a correction")

        engine.calledMethods = []
        model.recharacterize(makeEvent(eventType: .sneeze, originalEventType: .cough), to: .hawk)
        expect(engine.calledMethods == ["recharacterize"], "a third class is a real correction")
    }
}

@MainActor
func testHistoryModelDays() {
    // Opening loads that day; opening without one loads today, and then sticks
    // to the date it got rather than following the clock past midnight.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        model.refresh()
        expect(engine.dayQueries.isEmpty, "no day is loaded until one is opened")

        model.openDay("2026-07-20")
        expect(model.isDayOpen, "openDay opens the day view")
        expect(model.day?.dateIso8601 == "2026-07-20", "openDay loads the chosen day")

        model.openDay()
        expect(engine.dayQueries.last?.dateIso8601 == nil, "openDay without a date asks for today")
        model.refresh()
        expect(engine.dayQueries.last?.dateIso8601 == "2026-07-23", "a reload asks for the day that was opened")

        let loads = engine.dayQueries.count
        model.closeDay()
        model.refresh()
        expect(engine.dayQueries.count == loads, "a closed day is not reloaded")
    }

    // Previous and next go where the engine says, and nowhere when it says nil.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        model.openDay()

        model.showNextDay()
        expect(engine.dayQueries.count == 1, "there is no day after today")
        model.filterDay(by: .sneeze)
        model.showPreviousDay()
        expect(engine.dayQueries.last?.dateIso8601 == "2026-07-22", "previous asks for the engine's previous day")
        expect(engine.dayQueries.last?.eventType == .sneeze, "the type filter survives a change of day")
        model.openDay()
        expect(model.dayEventType == nil, "opening a day starts unfiltered")
    }

    // Feedback given from a day keeps the judged event listed, until the user
    // moves to another list.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        model.confirm(makeEvent())
        model.openDay("2026-07-20")
        expect(model.message == nil, "an earlier outcome does not carry over to the day")
        expect(engine.dayQueries.last?.keepUuids == [], "nothing is kept before it is judged there")

        model.filterDay(by: .cough)
        model.recharacterize(makeEvent(), to: .hawk)
        expect(engine.dayQueries.last?.keepUuids == ["test-uuid"], "a corrected event is kept on the filtered list")
        expect(engine.dayQueries.last?.eventType == .cough, "feedback leaves the filter alone")
        expect(model.message != nil, "feedback from a day reports its outcome")

        model.filterDay(by: .hawk)
        expect(engine.dayQueries.last?.keepUuids == [], "a new filter starts over")
        expect(engine.dayQueries.last?.dateIso8601 == "2026-07-20", "a new filter stays on the same day")

        model.confirm(makeEvent())
        model.closeDay()
        expect(model.message == nil && model.lastJudged == nil, "closing the day leaves its outcome behind")
    }

    // Show more asks for a longer list, and a reload keeps its length.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        model.openDay()
        model.showMoreOfDay()
        model.refresh()
        expect(
            engine.dayQueries.map(\.limit) == [1, 2, 2].map { $0 * HistoryModel.dayPageSize },
            "showing more raises the limit and a reload keeps it"
        )
    }

    // A day that fails to load must not show another day's events under its
    // name, while a failed reload keeps what is there.
    do {
        let engine = MockHistoryEngine()
        let model = HistoryModel()
        model.attach(engine: engine)
        model.openDay()
        engine.dayError = AppleEngineError.Engine(message: "busy")
        model.refresh()
        expect(model.day != nil && model.dayError != nil, "a failed reload keeps the list and says so")
        model.showPreviousDay()
        expect(model.day == nil && model.dayError != nil, "a failed day shows no events")

        engine.dayError = nil
        model.loadDay()
        expect(model.day?.dateIso8601 == "2026-07-22" && model.dayError == nil, "retrying loads the day that failed")
    }
}

func testDayName() {
    let locale = Locale(identifier: "en_US")
    func name(_ isoDate: String, _ daysAgo: UInt32) -> String {
        DayName.text(isoDate: isoDate, daysAgo: daysAgo, locale: locale)
    }
    expect(name("2026-07-23", 0) == "Today", "today is named")
    expect(name("2026-07-22", 1) == "Yesterday", "yesterday is named")
    expect(name("2026-07-21", 2) == "Tuesday, July 21", "other days read as a weekday and date")
    expect(name("2025-07-23", 365) == "Wednesday, July 23, 2025", "a day over a year back names its year")
    expect(name("not-a-date", 2) == "not-a-date", "an unreadable date is shown as it is")
}
