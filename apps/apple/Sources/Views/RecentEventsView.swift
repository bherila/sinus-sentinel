import SwiftUI

private enum EventFilter: Hashable {
    case recent, needsReview
}

private struct ListedEvent {
    let event: AppleEvent
    /// Why the event needs review, when that is why it is listed.
    var explanation: String?
}

/// Mirrors `app.rs`'s "Recent events" list: detail per row plus the flag
/// actions, and the "heard something" indicator while the gate is open. The
/// Needs Review filter lists the detections the engine was least sure of, with
/// the same actions; the engine decides which, and in what order.
struct RecentEventsView: View {
    @Environment(EngineHost.self) private var host
    @State private var filter = EventFilter.recent

    private var needsReview: [AppleReviewItem] {
        host.history.snapshot?.needsReview ?? []
    }

    private func events(at date: Date) -> [AppleEvent] {
        let cutoff = Int64(date.addingTimeInterval(-5 * 60).timeIntervalSince1970 * 1_000)
        return (host.history.snapshot?.recentEvents ?? []).filter {
            $0.occurredAtEpochMs >= cutoff
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Events")
                    .font(.title2.bold())
                Spacer()
                Button {
                    host.history.openDay()
                } label: {
                    Label("Browse by Day", systemImage: "calendar")
                }
                .keyboardShortcut("d", modifiers: .command)
                .help("See and fix any day's events (⌘D)")
            }

            Picker("Show", selection: $filter) {
                Text("Recent").tag(EventFilter.recent)
                Text("Needs Review (\(needsReview.count))").tag(EventFilter.needsReview)
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if host.monitor.status?.gateOpen == true {
                Text("heard something at \(heardTimeText) — classifying…")
                    .foregroundStyle(.blue)
            }

            switch filter {
            case .recent:
                TimelineView(.periodic(from: .now, by: 1)) { context in
                    eventList(
                        events(at: context.date).map { ListedEvent(event: $0) },
                        emptyText: "No events in the last 5 minutes"
                    )
                }
            case .needsReview:
                eventList(
                    needsReview.map { ListedEvent(event: $0.event, explanation: $0.explanation) },
                    emptyText: "Nothing to review"
                )
            }

            if let message = host.history.message {
                HStack {
                    Text(message)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    if filter == .needsReview, let event = host.history.lastJudged {
                        Button("Undo") {
                            host.history.clearFlag(event)
                        }
                        .help("Undo, and put the event back on this list")
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func eventList(_ rows: [ListedEvent], emptyText: String) -> some View {
        if rows.isEmpty {
            Text(emptyText)
                .foregroundStyle(.secondary)
        } else {
            #if os(iOS)
            // Swipe actions only exist on `List` rows; macOS keeps the
            // ScrollView/LazyVStack below with its labeled buttons.
            List(rows, id: \.event.uuid) { row in
                RecentEventRow(event: row.event, explanation: row.explanation)
            }
            .listStyle(.plain)
            .frame(height: min(CGFloat(rows.count) * 48, 260))
            #else
            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(rows, id: \.event.uuid) { row in
                        RecentEventRow(event: row.event, explanation: row.explanation)
                    }
                }
            }
            .frame(height: min(CGFloat(rows.count) * 48, 260))
            #endif
        }
    }

    private var heardTimeText: String {
        let epochMs = host.monitor.status?.lastHeardEpochMs
        let date = epochMs.map { Date(timeIntervalSince1970: Double($0) / 1_000) } ?? Date()
        return Self.timeFormatter.string(from: date)
    }

    private static let timeFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss"
        return formatter
    }()
}

/// One event with its feedback actions, shared with `DayEventsView`.
struct RecentEventRow: View {
    @Environment(EngineHost.self) private var host
    let event: AppleEvent
    var explanation: String?

    /// A report, a correction, and a confirmation are all undoable — each is
    /// a user judgement recorded with one tap, and any of them can be a
    /// mistake worth taking back.
    private var isUndoable: Bool {
        event.falsePositive || event.correctedTo != nil || event.confirmed
    }

    /// Confirming endorses the event's current effective label, so it only
    /// makes sense while nothing else has already spoken for this event —
    /// the feedback states are mutually exclusive.
    private var canConfirm: Bool {
        !event.confirmed && !event.falsePositive && event.correctedTo == nil
    }

    /// Filters out the current effective type only. The original type stays
    /// selectable — picking it is the undo path, routed through `clearFlag`
    /// by `HistoryModel.recharacterize`, and that is intended.
    private var recharacterizeOptions: [AppleEventType] {
        AppleEventType.allCases.filter { $0 != event.eventType }
    }

    private var undoHelpText: String {
        if event.falsePositive {
            "Undo: count this event again, here and in the PHR"
        } else if event.correctedTo != nil {
            "Undo the correction, here and in the PHR"
        } else {
            "Undo the confirmation, here and in the PHR"
        }
    }

    var body: some View {
        HStack(spacing: 8) {
            #if os(macOS)
            // macOS has room for discoverable, labeled affordances instead of
            // bare icons — iOS gets the same actions as swipe actions below.
            if canConfirm {
                Button {
                    host.history.confirm(event)
                } label: {
                    Label("Confirm", systemImage: "checkmark.seal")
                }
                .help("Confirm: endorse this event's current label, here and in the PHR")
            }

            if !event.falsePositive {
                Button(role: .destructive) {
                    host.history.reportFalsePositive(event)
                } label: {
                    Label("Not an event", systemImage: "xmark")
                }
                .help(
                    "Report false positive: stops this counting (here and in the PHR) and teaches the detector not to label that sound this way"
                )
            }

            if isUndoable {
                Button {
                    host.history.clearFlag(event)
                } label: {
                    Label("Undo", systemImage: "arrow.uturn.backward")
                }
                .help(undoHelpText)
            }
            #endif

            Text("\(primaryText)\(Text(detailText).foregroundStyle(.secondary))")
                .strikethrough(event.falsePositive)
                .opacity(event.falsePositive ? 0.6 : 1.0)
                // VoiceOver does not announce a strikethrough.
                .accessibilityValue(event.falsePositive ? "Reported as not an event" : "")

            Spacer()

            if event.confirmed {
                Image(systemName: "checkmark.seal.fill")
                    .foregroundStyle(.green)
                    .frame(width: 18)
                    .help("Confirmed: you endorsed this event's current label")
                    .accessibilityLabel("Confirmed")
            }

            Image(systemName: event.synced ? "cloud.fill" : "arrow.triangle.2.circlepath")
                .foregroundStyle(event.synced ? .green : .secondary)
                .frame(width: 18)
                .help(
                    event.synced
                        ? "Uploaded to the PHR"
                        : "Waiting to upload the event or its latest change"
                )
                .accessibilityLabel(event.synced ? "Uploaded" : "Upload pending")

            #if os(macOS)
            if !event.falsePositive {
                Menu {
                    // The prompt is a section header rather than the button's
                    // label: it belongs to the list of classes, and repeating it
                    // on every row would crowd out the event it describes.
                    Section("Actually this was:") {
                        ForEach(recharacterizeOptions, id: \.self) { type in
                            Button(type.displayName) {
                                host.history.recharacterize(event, to: type)
                            }
                        }
                    }
                } label: {
                    Label("Correct", systemImage: "ellipsis.circle")
                }
                .help("Recharacterize: record what this sound really was")
                .fixedSize()
            }
            #endif
        }
        .padding(.vertical, 4)
        #if os(iOS)
        .swipeActions(edge: .leading, allowsFullSwipe: true) {
            if canConfirm {
                Button {
                    host.history.confirm(event)
                } label: {
                    Label("Confirm", systemImage: "checkmark.seal")
                }
                .tint(.green)
            }
        }
        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
            if !event.falsePositive {
                // Tinted rather than given the destructive role, which makes the
                // list animate the row away. A reported event stays, struck out.
                Button {
                    host.history.reportFalsePositive(event)
                } label: {
                    Label("Not an event", systemImage: "xmark")
                }
                .tint(.red)
            }
            if isUndoable {
                Button {
                    host.history.clearFlag(event)
                } label: {
                    Label("Undo", systemImage: "arrow.uturn.backward")
                }
                .tint(.gray)
            }
        }
        .contextMenu {
            if !event.falsePositive {
                Section("Actually this was:") {
                    ForEach(recharacterizeOptions, id: \.self) { type in
                        Button(type.displayName) {
                            host.history.recharacterize(event, to: type)
                        }
                    }
                }
            }
        }
        #endif
    }

    private var primaryText: String {
        let time = Self.dateFormatter.string(
            from: Date(timeIntervalSince1970: Double(event.occurredAtEpochMs) / 1_000)
        )
        var text = "\(time)  \(event.eventType.displayName)"
        if event.correctedTo != nil {
            text += " (was \(event.originalEventType.displayName))"
        }
        return text
    }

    private var detailText: String {
        var text = "  conf \(String(format: "%.2f", event.confidence))  x\(event.burstCount)"
        if let loudness = loudnessLabel(peakDbfs: event.peakDbfs, peakSnrDb: event.peakSnrDb) {
            text += "  \(loudness)"
        }
        if let explanation {
            text += "  \(explanation)"
        }
        return text
    }

    private static let dateFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "MM-dd HH:mm:ss"
        return formatter
    }()
}
