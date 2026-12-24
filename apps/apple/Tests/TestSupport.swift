/// Shared fixture builders for the model tests. Kept in one place so a test
/// only has to override the field it actually cares about.

func makeEvent(
    eventType: AppleEventType = .cough,
    originalEventType: AppleEventType = .cough
) -> AppleEvent {
    AppleEvent(
        uuid: "test-uuid",
        eventType: eventType,
        originalEventType: originalEventType,
        correctedTo: nil,
        occurredAtEpochMs: 0,
        timezoneOffsetMinutes: 0,
        durationMs: 0,
        confidence: 1,
        burstCount: 1,
        peakDbfs: nil,
        meanDbfs: nil,
        noiseFloorDbfs: nil,
        peakSnrDb: nil,
        modelVersion: "test",
        falsePositive: false,
        synced: false,
        confirmed: false
    )
}

func makeFeedbackResult(
    event: AppleEvent = makeEvent(),
    eventChanged: Bool = true,
    eventRemoved: Bool = false,
    classifierChanged: Bool = false,
    syncRequired: Bool = true,
    effect: AppleTrainingEffect = .applied,
    progress: AppleTrainingProgress? = nil
) -> AppleFeedbackResult {
    AppleFeedbackResult(
        event: event,
        eventChanged: eventChanged,
        eventRemoved: eventRemoved,
        classifierChanged: classifierChanged,
        syncRequired: syncRequired,
        effect: effect,
        progress: progress
    )
}

func makeEmptyHistorySnapshot() -> HistorySnapshot {
    HistorySnapshot(
        today: [],
        days: [],
        recentEvents: [],
        needsReview: [],
        congestionScorePerMonitoredHour: 0,
        monitoredHours: 0
    )
}

func makeDayEvents(dateIso8601: String) -> DayEvents {
    DayEvents(
        dateIso8601: dateIso8601,
        daysAgo: 0,
        previousDateIso8601: "2026-07-22",
        nextDateIso8601: nil,
        events: [],
        total: 0,
        hasMore: false
    )
}

func makeEmptyTrainingSnapshot() -> TrainingSnapshot {
    TrainingSnapshot(classes: [], negativeCount: 0, groups: [])
}
