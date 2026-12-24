import Charts
import SwiftUI

struct HistoryChartView: View {
    let snapshot: HistorySnapshot?
    /// Called with the date of the day whose bar was tapped.
    let onSelectDay: (String) -> Void

    private var points: [HistoryPoint] {
        snapshot?.days.flatMap { day in
            day.counts.map { count in
                HistoryPoint(
                    date: day.dateIso8601,
                    eventType: count.eventType,
                    count: count.count
                )
            }
        } ?? []
    }

    private var hasEvents: Bool {
        points.contains { $0.count > 0 }
    }

    var body: some View {
        Group {
            if !hasEvents {
                ContentUnavailableView(
                    "No events this week",
                    systemImage: "chart.bar",
                    description: Text("Detected events will appear here.")
                )
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    Chart(points) { point in
                        BarMark(
                            x: .value("Day", point.date),
                            y: .value("Events", point.count),
                            stacking: .standard
                        )
                        .foregroundStyle(by: .value("Type", point.eventType.displayName))
                        .accessibilityLabel("\(point.eventType.displayName), \(point.date)")
                        .accessibilityValue("\(point.count) events")
                    }
                    // Domain is the full taxonomy, in fixed order — not whatever
                    // subset of classes happened to occur this week. `foregroundStyle(by:)`
                    // otherwise assigns colors from the data present, so a week
                    // without sneezes would shift every other class's color.
                    .chartForegroundStyleScale(
                        domain: AppleEventType.allCases.map(\.displayName),
                        range: AppleEventType.allCases.map(\.color)
                    )
                    .chartLegend(position: .bottom, alignment: .leading)
                    // The whole column counts as the day, so a short bar is as easy
                    // to hit as a tall one. Pointer and touch only: the Browse by Day
                    // button reaches the same list from the keyboard or VoiceOver.
                    .chartOverlay { proxy in
                        GeometryReader { geometry in
                            Rectangle()
                                .fill(.clear)
                                .contentShape(Rectangle())
                                .onTapGesture { location in
                                    selectDay(at: location, proxy: proxy, geometry: geometry)
                                }
                        }
                        .accessibilityHidden(true)
                    }

                    Text("Select a day to see and fix its events.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(minHeight: 240)
    }

    private func selectDay(at location: CGPoint, proxy: ChartProxy, geometry: GeometryProxy) {
        guard let anchor = proxy.plotFrame else { return }
        let plot = geometry[anchor]
        guard plot.contains(location),
              let date = proxy.value(atX: location.x - plot.minX, as: String.self)
        else { return }
        onSelectDay(date)
    }
}

private struct HistoryPoint: Identifiable {
    let date: String
    let eventType: AppleEventType
    let count: UInt64

    var id: String { "\(date)-\(eventType.displayName)" }
}

extension AppleEventType {
    /// Bound to the class, not derived from the data — see the fixed
    /// `chartForegroundStyleScale` domain above.
    var color: Color {
        switch self {
        case .cough: .blue
        case .throatClearing: .green
        case .sniffle: .pink
        case .sneeze: .orange
        case .noseBlow: .teal
        case .hawk: .red
        case .snortSuck: .purple
        }
    }
}
