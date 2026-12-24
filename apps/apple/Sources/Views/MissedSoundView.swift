import SwiftUI

/// "I just made a sound", for one the detector missed. The type is picked from a
/// menu, and the answer appears below it with an Undo.
struct MissedSoundView: View {
    @Environment(EngineHost.self) private var host

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Menu {
                Section("What was it?") {
                    MissedSoundButtons()
                }
            } label: {
                Label("I just made a sound", systemImage: "hand.tap")
                    .frame(maxWidth: .infinity, minHeight: 44)
            }
            .menuStyle(.button)
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(host.missedSound.isListening || host.missedSoundUnavailableReason != nil)

            if host.missedSound.isListening {
                HStack(spacing: 8) {
                    ProgressView()
                        .controlSize(.small)
                    Text("Listening back…")
                        .foregroundStyle(.secondary)
                }
            } else if let message = host.missedSound.message {
                HStack(alignment: .firstTextBaseline) {
                    Text(message)
                        .fixedSize(horizontal: false, vertical: true)
                    if host.missedSound.canUndo {
                        Spacer()
                        Button("Undo") {
                            Task { await host.missedSound.undo() }
                        }
                        .buttonStyle(.bordered)
                    }
                }
                .font(.callout)
            }

            // Below an earlier answer rather than instead of it: the answer keeps its
            // Undo after monitoring stops.
            if let reason = host.missedSoundUnavailableReason {
                Text(reason)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else if host.missedSound.message == nil, !host.missedSound.isListening {
                Text("Not logged? Tap within 10 seconds and say what it was. It is logged, and detection learns from it.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

/// One button per type, for this view's menu and the menu bar's.
struct MissedSoundButtons: View {
    @Environment(EngineHost.self) private var host

    var body: some View {
        ForEach(AppleEventType.allCases, id: \.self) { eventType in
            Button(eventType.displayName) {
                Task { await host.missedSound.report(eventType) }
            }
        }
    }
}
