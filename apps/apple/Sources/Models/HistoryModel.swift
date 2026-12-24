import Foundation
import Observation
import SinusAppleFFI

@MainActor
@Observable
final class HistoryModel {
    private(set) var snapshot: HistorySnapshot?
    /// Result of the last report/confirm/recharacterize/undo, for the History
    /// window to render under the list — mirrors `app.rs`'s `history_message`.
    private(set) var message: String?
    /// The event the last action judged, while that can still be undone. Any
    /// feedback takes an event off the Needs Review list at once, so its row's
    /// own Undo is not there to use.
    private(set) var lastJudged: AppleEvent?

    /// Whether the user is browsing one day's events. Separate from `day` so
    /// that a view on its way out keeps showing what it showed.
    private(set) var isDayOpen = false
    /// The day being browsed, or `nil` until it has loaded.
    private(set) var day: DayEvents?
    /// Why the day could not be loaded, or reloaded when `day` is still set.
    private(set) var dayError: String?
    /// The type `day` is filtered to, or `nil` for every type.
    private(set) var dayEventType: AppleEventType?

    /// How many more events each "Show More" adds.
    static let dayPageSize: UInt32 = 200
    /// The day asked for, or `nil` for today.
    private var dayDate: String?
    private var dayLimit = HistoryModel.dayPageSize
    /// Events judged on the list being shown. Correcting one can take it out of
    /// the type being shown; it stays listed so the correction can be seen and
    /// undone.
    private var dayJudged: Set<String> = []

    var onError: (String?) -> Void = { _ in }
    /// Raised only when a feedback operation actually requires a sync, so the
    /// host can request one without this model knowing `SyncModel` exists.
    /// Distinct from `eventChanged`/`classifierChanged`: undoing feedback that was
    /// never given, for instance, leaves nothing to send, so this must not fire
    /// for it.
    var onSyncRequired: () -> Void = {}

    private var engine: HistoryEngineProtocol?

    func attach(engine: HistoryEngineProtocol) {
        self.engine = engine
    }

    func refresh() {
        guard let engine else { return }
        do {
            snapshot = try engine.history(
                days: 7,
                nowEpochMs: Self.nowMilliseconds,
                timezoneOffsetMinutes: Self.timezoneOffsetMinutes
            )
        } catch {
            onError(error.localizedDescription)
        }
        if isDayOpen {
            loadDay()
        }
    }

    /// Browse the events of one day of `snapshot`, or of today.
    func openDay(_ isoDate: String? = nil) {
        isDayOpen = true
        showDay(isoDate, eventType: nil)
    }

    func closeDay() {
        guard isDayOpen else { return }
        isDayOpen = false
        // The outcome was about a row that is no longer in sight.
        message = nil
        lastJudged = nil
    }

    func showPreviousDay() {
        guard let date = day?.previousDateIso8601 else { return }
        showDay(date, eventType: dayEventType)
    }

    func showNextDay() {
        guard let date = day?.nextDateIso8601 else { return }
        showDay(date, eventType: dayEventType)
    }

    func filterDay(by eventType: AppleEventType?) {
        guard eventType != dayEventType else { return }
        showDay(dayDate, eventType: eventType)
    }

    func showMoreOfDay() {
        dayLimit += Self.dayPageSize
        loadDay()
    }

    /// Also the way to retry a day that failed to load.
    func loadDay() {
        guard let engine else { return }
        do {
            let loaded = try engine.dayEvents(
                query: DayQuery(
                    dateIso8601: dayDate,
                    eventType: dayEventType,
                    keepUuids: Array(dayJudged),
                    limit: dayLimit
                ),
                nowEpochMs: Self.nowMilliseconds,
                timezoneOffsetMinutes: Self.timezoneOffsetMinutes
            )
            day = loaded
            dayError = nil
            // "Today" stays the day it was opened on when midnight passes.
            dayDate = loaded.dateIso8601
        } catch {
            dayError = error.localizedDescription
        }
    }

    /// A different list, so nothing about the previous one carries over: not
    /// its rows if this one fails to load, nor its outcome message.
    private func showDay(_ isoDate: String?, eventType: AppleEventType?) {
        dayDate = isoDate
        dayEventType = eventType
        dayLimit = Self.dayPageSize
        dayJudged = []
        day = nil
        message = nil
        lastJudged = nil
        loadDay()
    }

    /// Report a misdetection. Wording mirrors `app.rs::report_false_positive`.
    func reportFalsePositive(_ event: AppleEvent) {
        guard let engine else { return }
        do {
            let result = try engine.reportFalsePositive(eventUuid: event.uuid)
            apply(result, action: .report, originalClass: event.eventType.displayName, targetClass: nil)
        } catch AppleEngineError.NotFound(_) {
            reportStale()
        } catch {
            message = "Could not flag the event: \(error.localizedDescription)"
        }
    }

    /// Confirm that the detector's current effective label was correct.
    func confirm(_ event: AppleEvent) {
        guard let engine else { return }
        do {
            let result = try engine.confirmEvent(eventUuid: event.uuid)
            apply(result, action: .confirm, originalClass: event.eventType.displayName, targetClass: nil)
        } catch AppleEngineError.NotFound(_) {
            reportStale()
        } catch {
            message = "Could not confirm the event: \(error.localizedDescription)"
        }
    }

    /// Record what a misdetected sound actually was. Choosing the class the
    /// detector originally recorded is an undo, not a correction — the same
    /// rule `sinus_app::flag::recharacterize` applies — and routing it to
    /// `clearFlag` here, as `app.rs:315-320` does, keeps the undo message
    /// written once instead of a "Corrected to…" that actually restored.
    func recharacterize(_ event: AppleEvent, to corrected: AppleEventType) {
        if corrected == event.originalEventType {
            clearFlag(event)
            return
        }
        guard let engine else { return }
        do {
            let result = try engine.recharacterize(eventUuid: event.uuid, corrected: corrected)
            apply(result, action: .correct, originalClass: event.eventType.displayName, targetClass: corrected.displayName)
        } catch AppleEngineError.NotFound(_) {
            reportStale()
        } catch {
            message = "Could not update the event: \(error.localizedDescription)"
        }
    }

    /// Undo a false-positive report or a correction. See `reportFalsePositive`
    /// for why the rules live on the Rust side.
    func clearFlag(_ event: AppleEvent) {
        guard let engine else { return }
        do {
            let result = try engine.clearFlag(eventUuid: event.uuid)
            apply(result, action: .undo, originalClass: event.eventType.displayName, targetClass: nil)
        } catch AppleEngineError.NotFound(_) {
            reportStale()
        } catch {
            message = "Could not restore the event: \(error.localizedDescription)"
        }
    }

    /// Common tail of every feedback action: format the message, refresh the
    /// list only when the row actually changed, and ask for a sync only when
    /// one is actually required. `classifierChanged` needs nothing here —
    /// matcher reload is Rust-internal.
    private func apply(_ result: AppleFeedbackResult, action: FeedbackAction, originalClass: String, targetClass: String?) {
        message = FeedbackMessageFormatter.message(
            action: action,
            result: result,
            originalClass: originalClass,
            targetClass: targetClass
        )
        lastJudged = action != .undo && result.eventChanged ? result.event : nil
        if result.eventChanged {
            if isDayOpen {
                dayJudged.insert(result.event.uuid)
            }
            refresh()
        }
        if result.syncRequired {
            onSyncRequired()
        }
    }

    /// The uuid a feedback call was given no longer resolves to a row — a
    /// stale list, or a row the PHR sync removed between render and tap.
    /// Refresh anyway so that stale row disappears instead of sitting there
    /// looking actionable.
    private func reportStale() {
        message = "That event is no longer on this device."
        lastJudged = nil
        refresh()
    }

    private static var timezoneOffsetMinutes: Int32 {
        Int32(TimeZone.current.secondsFromGMT() / 60)
    }

    private static var nowMilliseconds: Int64 {
        Int64(Date().timeIntervalSince1970 * 1_000)
    }
}
