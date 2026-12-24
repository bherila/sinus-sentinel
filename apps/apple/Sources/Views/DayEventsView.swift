import SwiftUI

/// Every event of one day, with the same feedback actions as the Recent list —
/// the way to fix an event that has left it. Reached from a bar in the 7-day
/// chart or from Browse by Day.
struct DayEventsView: View {
    @Environment(EngineHost.self) private var host

    private var dayName: String {
        guard let day = host.history.day else {
            return host.history.dayError == nil ? "Loading…" : "Unavailable"
        }
        return DayName.text(isoDate: day.dateIso8601, daysAgo: day.daysAgo)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            controls
                .padding(.horizontal)

            content
                .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let message = host.history.message {
                Text(message)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal)
            }
        }
        .padding(.vertical)
        .navigationTitle("Events by Day")
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Button {
                    host.history.showPreviousDay()
                } label: {
                    Label("Previous day", systemImage: "chevron.left")
                }
                .keyboardShortcut(.leftArrow, modifiers: .command)
                .disabled(host.history.day?.previousDateIso8601 == nil)
                .accessibilityValue(dayName)
                .help("Previous day (⌘←)")

                Text(dayName)
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .accessibilityAddTraits(.isHeader)

                Button {
                    host.history.showNextDay()
                } label: {
                    Label("Next day", systemImage: "chevron.right")
                }
                .keyboardShortcut(.rightArrow, modifiers: .command)
                .disabled(host.history.day?.nextDateIso8601 == nil)
                .accessibilityValue(dayName)
                .help("Next day (⌘→)")
            }
            .labelStyle(.iconOnly)
            .buttonStyle(.bordered)

            Picker("Type", selection: Binding(
                get: { host.history.dayEventType },
                set: { host.history.filterDay(by: $0) }
            )) {
                Text("All types").tag(AppleEventType?.none)
                ForEach(AppleEventType.allCases, id: \.self) { type in
                    Text(type.displayName).tag(AppleEventType?.some(type))
                }
            }
            .pickerStyle(.menu)
            .fixedSize()
        }
    }

    @ViewBuilder
    private var content: some View {
        if let day = host.history.day {
            if day.events.isEmpty {
                empty
            } else {
                list(day)
            }
        } else if let error = host.history.dayError {
            ContentUnavailableView {
                Label("Could not load this day", systemImage: "exclamationmark.triangle")
            } description: {
                Text(error)
            } actions: {
                Button("Try Again") {
                    host.history.loadDay()
                }
            }
        } else {
            ProgressView()
        }
    }

    @ViewBuilder
    private var empty: some View {
        if let type = host.history.dayEventType {
            ContentUnavailableView(
                "No events of this type",
                systemImage: "calendar",
                description: Text("Nothing on this day is labelled \(type.displayName). Choose All types to see the rest of the day.")
            )
        } else {
            ContentUnavailableView(
                "No events on this day",
                systemImage: "calendar",
                description: Text("Nothing was detected.")
            )
        }
    }

    private func list(_ day: DayEvents) -> some View {
        List {
            ForEach(day.events, id: \.uuid) { event in
                RecentEventRow(event: event)
            }

            if let error = host.history.dayError {
                Text("Could not update this list: \(error)")
                    .foregroundStyle(.secondary)
            }

            if day.hasMore {
                HStack {
                    Text("Showing the newest \(day.events.count) of \(day.total) events")
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Show More") {
                        host.history.showMoreOfDay()
                    }
                }
            }
        }
        .listStyle(.plain)
        // Another day or type is another list, so it starts from the top.
        .id([day.dateIso8601, host.history.dayEventType?.displayName ?? ""])
    }
}
