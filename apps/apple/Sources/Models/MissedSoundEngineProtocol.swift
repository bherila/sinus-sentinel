/// The slice of `AppleEngineProtocol` that `MissedSoundModel` calls. See
/// `HistoryEngineProtocol` for why this is narrower than the generated
/// protocol rather than reusing it directly, and `TrainingEngineProtocol` for
/// why it is `Sendable`.
protocol MissedSoundEngineProtocol: AnyObject, Sendable {
    func reportMissedSound(eventType: AppleEventType) throws -> MissedSoundReply
    func missedSoundReply() throws -> MissedSoundReply
    func undoMissedSound(eventUuid: String) throws -> MissedSoundResult
}

extension AppleEngine: MissedSoundEngineProtocol {}
