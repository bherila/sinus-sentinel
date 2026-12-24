import SwiftUI

struct ContentView: View {
    @Environment(EngineHost.self) private var host

    var body: some View {
        NavigationStack {
            if host.monitor.blockedByOtherInstance {
                alreadyRunning
            } else {
                main
            }
        }
        #if os(macOS)
        .frame(minWidth: 480, minHeight: 540)
        #endif
    }

    private var alreadyRunning: some View {
        ContentUnavailableView {
            Label("Sinus Sentinel is already running", systemImage: "exclamationmark.triangle")
        } description: {
            Text(
                "Another copy of Sinus Sentinel owns this computer's history. Quit it from the menu bar, then reopen this app — two apps listening at once would record every cough twice."
            )
        }
        .navigationTitle("Sinus Sentinel")
    }

    private var main: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                monitoringCard

                MissedSoundView()

                todaySection

                VStack(alignment: .leading, spacing: 8) {
                    Text("Last 7 days")
                        .font(.title2.bold())
                    HistoryChartView(snapshot: host.history.snapshot) { date in
                        host.history.openDay(date)
                    }
                }

                RecentEventsView()
            }
            .padding()
        }
        .navigationTitle("Sinus Sentinel")
        .navigationDestination(
            isPresented: Binding(
                get: { host.history.isDayOpen },
                set: { if !$0 { host.history.closeDay() } }
            )
        ) {
            DayEventsView()
        }
        .alert(
            "Sinus Sentinel",
            isPresented: Binding(
                get: { host.errorMessage != nil },
                set: { if !$0 { host.errorMessage = nil } }
            )
        ) {
            Button("OK") { host.errorMessage = nil }
        } message: {
            Text(host.errorMessage ?? "")
        }
    }

    private var monitoringCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(status.title, systemImage: status.symbol)
                .font(.title2.bold())
                .foregroundStyle(status.tint)

            Text(status.detail)
                .foregroundStyle(.secondary)

            HStack {
                Button(host.monitor.sessionRequested ? "Stop monitoring" : "Start monitoring") {
                    host.monitor.toggleMonitoring()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)

                #if os(iOS)
                // The menu bar's Pause menu (`MenuBarContent.swift`) is
                // unreachable on iOS, which has no menu bar — offer the same
                // four actions here instead. `status` above already renders
                // the paused state, so this menu carries no status text of
                // its own.
                Menu("Pause") {
                    Button("Pause 15 min") {
                        host.monitor.setPause(kind: .timed, until: Date().addingTimeInterval(15 * 60))
                    }
                    Button("Pause 1 hour") {
                        host.monitor.setPause(kind: .timed, until: Date().addingTimeInterval(60 * 60))
                    }
                    Button("Pause until resumed") {
                        host.monitor.setPause(kind: .indefinite, until: nil)
                    }
                    if host.monitor.pause?.paused == true {
                        Button("Resume") {
                            host.monitor.setPause(kind: .running, until: nil)
                        }
                    }
                }
                .controlSize(.large)
                #endif
            }
        }
        .padding()
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var status: (title: String, detail: String, symbol: String, tint: Color) {
        // Ahead of the Low Power case: a pause and a battery suspension both
        // release the microphone, but they end on different conditions, and a
        // user who paused deliberately should not be told the battery did it.
        if host.monitor.pause?.paused == true {
            return (
                "Paused",
                "The microphone is released until you resume, or until the pause you set runs out. Pause and resume from the menu bar.",
                "pause.circle.fill",
                .orange
            )
        }
        if host.monitor.suspendedForLowPower {
            return (
                "Paused for Low Power Mode",
                "The microphone is released while the device saves power. Monitoring resumes on its own when Low Power Mode turns off.",
                "battery.25",
                .orange
            )
        }
        if host.monitor.suppressedForQuietHours {
            return (
                "Quiet hours",
                "The microphone is released because you appear to be away. Monitoring resumes as soon as you use the machine again, even inside the window.",
                "moon.zzz.fill",
                .orange
            )
        }
        if host.monitor.isCapturing && host.monitor.status?.calibrating == true {
            return (
                "Calibrating room…",
                "Listening briefly for a stable background level. Detection starts automatically when calibration finishes.",
                "waveform.badge.magnifyingglass",
                .orange
            )
        }
        if host.monitor.isCapturing {
            return (
                "Monitoring is active",
                "The session continues when the iPhone locks. Audio is analyzed locally and is never stored.",
                "waveform.circle.fill",
                .green
            )
        }
        return (
            "Ready to monitor",
            "Start an explicit session when you want Sinus Sentinel to listen.",
            "waveform.circle",
            .primary
        )
    }

    @ViewBuilder
    private var todaySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Today")
                .font(.title2.bold())

            let counts = (host.history.snapshot?.today ?? []).filter { $0.count > 0 }
            if counts.isEmpty {
                Text("no events yet today")
                    .foregroundStyle(.secondary)
            } else {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 120), alignment: .leading)],
                    alignment: .leading,
                    spacing: 6
                ) {
                    ForEach(counts, id: \.eventType) { count in
                        HStack(spacing: 4) {
                            Rectangle()
                                .fill(count.eventType.color)
                                .frame(width: 10, height: 10)
                            Text("\(count.eventType.displayName): \(count.count)")
                        }
                    }
                }
            }

            if let snapshot = host.history.snapshot {
                Text(
                    "Congestion score: \(snapshot.congestionScorePerMonitoredHour, specifier: "%.2f") per monitored hour (\(snapshot.monitoredHours, specifier: "%.1f") monitored hours)"
                )
                .font(.subheadline)
                .foregroundStyle(.secondary)
            }
        }
    }
}
