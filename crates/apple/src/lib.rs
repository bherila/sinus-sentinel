//! UniFFI boundary for native Apple clients.
//!
//! Swift owns capture, lifecycle, Core ML, and presentation. Rust accepts
//! converted 16 kHz mono PCM and owns the detector, persistence, and projections.

use std::fmt;
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use chrono::{DateTime, NaiveDate, Utc};
use sinus_app::instance::InstanceGuard;
use sinus_app::monitor::{MonitoringConfig, MonitoringEngine};
use sinus_app::sync::{FlushPolicy, SyncDriver, TickInput};
use sinus_core::classify::embed::{Embedder, WindowFeatures, AUDIOSET_CLASSES, EMBED_DIM};
use sinus_core::error::{Error as CoreError, Result as CoreResult};
use sinus_core::mel::MelPatch;
use sinus_core::store::{EventWithSyncStatus, Store};
use sinus_core::token::TokenStore;
use sinus_core::types::{Event, EventType, Source};
use thiserror::Error;

uniffi::setup_scaffolding!();

#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum ApplePlatform {
    Macos,
    Ios,
}

impl ApplePlatform {
    fn source(self) -> Source {
        match self {
            Self::Macos => Source::DesktopMac,
            Self::Ios => Source::MobileIos,
        }
    }
}

#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum AppleEventType {
    Cough,
    ThroatClearing,
    Sniffle,
    Sneeze,
    NoseBlow,
    Hawk,
    SnortSuck,
}

impl From<EventType> for AppleEventType {
    fn from(value: EventType) -> Self {
        match value {
            EventType::Cough => Self::Cough,
            EventType::ThroatClearing => Self::ThroatClearing,
            EventType::Sniffle => Self::Sniffle,
            EventType::Sneeze => Self::Sneeze,
            EventType::NoseBlow => Self::NoseBlow,
            EventType::Hawk => Self::Hawk,
            EventType::SnortSuck => Self::SnortSuck,
        }
    }
}

impl From<AppleEventType> for EventType {
    fn from(value: AppleEventType) -> Self {
        match value {
            AppleEventType::Cough => Self::Cough,
            AppleEventType::ThroatClearing => Self::ThroatClearing,
            AppleEventType::Sniffle => Self::Sniffle,
            AppleEventType::Sneeze => Self::Sneeze,
            AppleEventType::NoseBlow => Self::NoseBlow,
            AppleEventType::Hawk => Self::Hawk,
            AppleEventType::SnortSuck => Self::SnortSuck,
        }
    }
}

/// Only what the platform knows. The device identity, sensitivity and battery
/// policy all live in the database, which this machine's other Sinus Sentinel
/// shell reads too.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AppleEngineConfig {
    pub database_path: String,
    pub platform: ApplePlatform,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct ModelOutput {
    pub audioset_scores: Vec<f32>,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Error, uniffi::Error)]
pub enum ModelError {
    #[error("model inference failed: {message}")]
    Failed { message: String },
}

impl From<uniffi::UnexpectedUniFFICallbackError> for ModelError {
    fn from(value: uniffi::UnexpectedUniFFICallbackError) -> Self {
        Self::Failed {
            message: value.reason,
        }
    }
}

/// Implemented in Swift with Core ML. Calls happen only for gate-active patches,
/// not continuously for quiet audio.
#[uniffi::export(foreign)]
pub trait ModelRunner: Send + Sync {
    fn model_version(&self) -> Result<String, ModelError>;

    fn infer(
        &self,
        log_mel: Vec<f32>,
        frames: u32,
        bands: u32,
        energy_peak: bool,
    ) -> Result<ModelOutput, ModelError>;
}

struct ForeignEmbedder {
    runner: Arc<dyn ModelRunner>,
    version: String,
}

impl fmt::Debug for ForeignEmbedder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ForeignEmbedder")
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

impl Embedder for ForeignEmbedder {
    fn model_version(&self) -> String {
        self.version.clone()
    }

    fn embed(&self, patch: &MelPatch, energy_peak: bool) -> CoreResult<WindowFeatures> {
        let output = self
            .runner
            .infer(
                patch.data.clone(),
                patch.frames as u32,
                patch.bands as u32,
                energy_peak,
            )
            .map_err(|error| CoreError::ModelUnavailable(error.to_string()))?;
        if output.audioset_scores.len() != AUDIOSET_CLASSES {
            return Err(CoreError::ModelUnavailable(format!(
                "Core ML returned {} scores; expected {AUDIOSET_CLASSES}",
                output.audioset_scores.len()
            )));
        }
        if output.embedding.len() != EMBED_DIM {
            return Err(CoreError::ModelUnavailable(format!(
                "Core ML returned an {}-value embedding; expected {EMBED_DIM}",
                output.embedding.len()
            )));
        }
        Ok(WindowFeatures {
            audioset_scores: Some(output.audioset_scores),
            embedding: output.embedding,
            energy_peak,
        })
    }
}

#[derive(Debug, Error, uniffi::Error)]
pub enum TokenError {
    #[error("keychain failure: {message}")]
    Keychain { message: String },
}

impl From<uniffi::UnexpectedUniFFICallbackError> for TokenError {
    fn from(value: uniffi::UnexpectedUniFFICallbackError) -> Self {
        Self::Keychain {
            message: value.reason,
        }
    }
}

/// Implemented in Swift over Security.framework. Rust never stores the PHR
/// bearer token itself on Apple platforms — the Keychain is the only copy, and
/// it is bound to the app's code signature rather than to a file Rust could read.
#[uniffi::export(foreign)]
pub trait TokenProvider: Send + Sync {
    fn get_token(&self) -> Result<Option<String>, TokenError>;
    fn set_token(&self, token: String) -> Result<(), TokenError>;
    fn clear_token(&self) -> Result<(), TokenError>;
}

/// Adapts a Swift [`TokenProvider`] to [`sinus_core::token::TokenStore`].
///
/// `SyncEngine::bearer()` is called once per HTTP request, and a flush makes
/// up to five of those; without a cache, each one becomes a Keychain round
/// trip, turning a backoff storm into a Keychain-prompt storm. This is the
/// same reason `KeyringTokenStore` caches (see `crates/core/src/token.rs`) —
/// mirrored here because the source of truth on Apple platforms is a Swift
/// callback rather than a local `keyring::Entry`.
struct ForeignTokenStore {
    provider: Arc<dyn TokenProvider>,
    /// Outer `None` means "not yet read from the provider"; `Some(None)` is a
    /// cached "provider has no token" answer.
    cached: Mutex<Option<Option<String>>>,
}

impl ForeignTokenStore {
    fn new(provider: Arc<dyn TokenProvider>) -> Self {
        ForeignTokenStore {
            provider,
            cached: Mutex::new(None),
        }
    }
}

impl TokenStore for ForeignTokenStore {
    fn get_token(&self) -> CoreResult<Option<String>> {
        // A poisoned cache is not fatal: the token is still readable straight
        // from the provider, and failing a sync because a lock was poisoned
        // would be a worse outcome than a redundant Keychain read.
        match self.cached.lock() {
            Ok(mut cache) => {
                if let Some(token) = cache.as_ref() {
                    return Ok(token.clone());
                }
                let token = self
                    .provider
                    .get_token()
                    .map_err(|error| CoreError::Token(error.to_string()))?;
                *cache = Some(token.clone());
                Ok(token)
            }
            Err(_) => self
                .provider
                .get_token()
                .map_err(|error| CoreError::Token(error.to_string())),
        }
    }

    fn set_token(&self, token: &str) -> CoreResult<()> {
        self.provider
            .set_token(token.to_string())
            .map_err(|error| CoreError::Token(error.to_string()))?;
        // Only updated once the provider has actually accepted the write, so a
        // failed write cannot leave the cache claiming a token it never stored.
        if let Ok(mut cache) = self.cached.lock() {
            *cache = Some(Some(token.to_string()));
        }
        Ok(())
    }

    fn clear(&self) -> CoreResult<()> {
        self.provider
            .clear_token()
            .map_err(|error| CoreError::Token(error.to_string()))?;
        if let Ok(mut cache) = self.cached.lock() {
            *cache = Some(None);
        }
        Ok(())
    }
}

#[derive(Debug, Error, uniffi::Error)]
pub enum AppleEngineError {
    #[error("invalid argument: {message}")]
    InvalidArgument { message: String },
    #[error("engine failure: {message}")]
    Engine { message: String },
    #[error("model failure: {message}")]
    Model { message: String },
    /// Another Sinus Sentinel — the menu-bar app, or a second copy of this one —
    /// already owns this machine's database. Two detectors on one microphone
    /// would log every event twice, so the second one refuses to start.
    #[error("another Sinus Sentinel is already running on this computer")]
    AlreadyRunning,
    /// The event uuid the UI holds no longer exists — a stale list, or a row the
    /// PHR sync removed between render and tap.
    #[error("no such event: {uuid}")]
    NotFound { uuid: String },
}

impl From<CoreError> for AppleEngineError {
    fn from(value: CoreError) -> Self {
        Self::Engine {
            message: value.to_string(),
        }
    }
}

/// `event_type` is the effective type — what every list should render by
/// default, and what a correction overrides. `original_event_type` and
/// `corrected_to` are the audit trail behind it: what the classifier said,
/// and, if the user corrected it, what they said instead. A UI wanting to
/// render "Sniffle (was Cough)" needs both.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AppleEvent {
    pub uuid: String,
    pub event_type: AppleEventType,
    /// What the classifier originally decided, before any correction.
    pub original_event_type: AppleEventType,
    /// What the user corrected the event to, if they did.
    pub corrected_to: Option<AppleEventType>,
    pub occurred_at_epoch_ms: i64,
    pub timezone_offset_minutes: i32,
    pub duration_ms: i64,
    pub confidence: f32,
    pub burst_count: i64,
    pub peak_dbfs: Option<f32>,
    pub mean_dbfs: Option<f32>,
    pub noise_floor_dbfs: Option<f32>,
    /// Peak over the room floor at onset, dB.
    pub peak_snr_db: Option<f32>,
    pub model_version: String,
    pub false_positive: bool,
    /// True only when the PHR has the event and its latest flag/correction.
    pub synced: bool,
    /// True once the user has explicitly confirmed the detector's current
    /// effective label. Distinguishes a confirmed event from an untouched one
    /// so a UI can render a confirmed badge and offer Undo on either.
    pub confirmed: bool,
}

impl From<Event> for AppleEvent {
    fn from(value: Event) -> Self {
        // Direct conversions are newly-created events, which cannot yet carry
        // feedback, and freshly-mutated ones, whose callers compute `confirmed`
        // themselves and go through `from_event_and_sync_status` directly. The
        // history projection is the only path that has enough SQLite metadata
        // to prove the latest state reached the PHR.
        Self::from_event_and_sync_status(value, false, false)
    }
}

impl From<EventWithSyncStatus> for AppleEvent {
    fn from(value: EventWithSyncStatus) -> Self {
        Self::from_event_and_sync_status(value.event, value.synced, value.confirmed)
    }
}

impl AppleEvent {
    fn from_event_and_sync_status(value: Event, synced: bool, confirmed: bool) -> Self {
        let event_type = value.effective_type().into();
        let original_event_type = value.event_type.into();
        let corrected_to = value.corrected_to.map(Into::into);
        let peak_snr_db = value.peak_snr_db();
        Self {
            uuid: value.uuid,
            event_type,
            original_event_type,
            corrected_to,
            occurred_at_epoch_ms: value.occurred_at.timestamp_millis(),
            timezone_offset_minutes: value.tz_offset_min,
            duration_ms: value.duration_ms,
            confidence: value.confidence,
            burst_count: value.burst_count,
            peak_dbfs: value.peak_dbfs,
            mean_dbfs: value.mean_dbfs,
            noise_floor_dbfs: value.noise_floor_dbfs,
            peak_snr_db,
            model_version: value.model_version,
            false_positive: value.false_positive_at.is_some(),
            synced,
            confirmed,
        }
    }
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct EventCount {
    pub event_type: AppleEventType,
    pub count: u64,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct DayBucket {
    pub date_iso8601: String,
    pub counts: Vec<EventCount>,
}

/// An event the detector was unsure of and the user has not judged yet.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AppleReviewItem {
    pub event: AppleEvent,
    /// Why it is listed, e.g. "close call with sniffle".
    pub explanation: String,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct HistorySnapshot {
    pub today: Vec<EventCount>,
    pub days: Vec<DayBucket>,
    pub recent_events: Vec<AppleEvent>,
    /// The past week's events most worth reviewing, most uncertain first. Which
    /// events qualify, and in what order, is `sinus_app::review`'s decision.
    pub needs_review: Vec<AppleReviewItem>,
    pub congestion_score_per_monitored_hour: f64,
    /// Hours of audio monitored today on this device, excluding pauses and training.
    pub monitored_hours: f64,
}

/// Which events of a day `AppleEngine::day_events` lists.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DayQuery {
    /// A `DayBucket` or `DayEvents` date; `None` for today.
    pub date_iso8601: Option<String>,
    /// Only events currently labelled as this type; `None` for every type.
    pub event_type: Option<AppleEventType>,
    /// Uuids to list whatever their type, so that an event corrected from a
    /// filtered list stays on it.
    pub keep_uuids: Vec<String>,
    /// Most events to return. Raise it to see more of a long day.
    pub limit: u32,
}

/// One local day's events, newest first. Reported false positives are listed, so
/// they can be undone; deleted events are not.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DayEvents {
    pub date_iso8601: String,
    /// 0 for today, 1 for yesterday.
    pub days_ago: u32,
    /// `None` when nothing was recorded before this day.
    pub previous_date_iso8601: Option<String>,
    /// `None` when this is today.
    pub next_date_iso8601: Option<String>,
    pub events: Vec<AppleEvent>,
    /// How many events matched, including any `limit` left out.
    pub total: u64,
    /// Whether `limit` left any out.
    pub has_more: bool,
}

/// "-12 dBFS (+43 dB over room)", dropping whatever was not recorded; `None`
/// when no level was. Exported so every shell words loudness identically.
#[uniffi::export]
pub fn loudness_label(peak_dbfs: Option<f32>, peak_snr_db: Option<f32>) -> Option<String> {
    sinus_core::types::loudness_label(peak_dbfs, peak_snr_db)
}

/// Samples of lead-in the shell should discard before it starts buffering a
/// take, exported so Swift's countdown and Rust's expectations cannot drift.
#[uniffi::export]
pub fn teach_countdown_samples() -> u32 {
    sinus_app::teach::TEACH_COUNTDOWN_SAMPLES as u32
}

/// Samples one take must contain. Swift buffers exactly this many before calling
/// `enroll_take`.
#[uniffi::export]
pub fn teach_take_samples() -> u32 {
    sinus_app::teach::TEACH_TAKE_SAMPLES as u32
}

/// Takes a class needs before it can fire on its own, near-duplicates counting
/// once — what "2 more takes" counts down to in the UI.
#[uniffi::export]
pub fn teach_min_takes() -> u32 {
    sinus_app::teach::MIN_TAKES as u32
}

/// Where a class stands in Settings. Mirrors `sinus_app::teach::ClassStatus`.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum TrainingStatus {
    /// No takes recorded.
    Untrained,
    /// Some takes, but fewer than `teach_min_takes()` that count — near-duplicates
    /// count once — so there may be more takes than `needed` suggests.
    Inactive { needed: u32 },
    /// Enough takes to fire, but at most half of the scored ones are clean.
    Active,
    /// Enough takes, and most of the scored ones are clean.
    Ready,
}

impl From<sinus_app::teach::ClassStatus> for TrainingStatus {
    fn from(value: sinus_app::teach::ClassStatus) -> Self {
        match value {
            sinus_app::teach::ClassStatus::Untrained => Self::Untrained,
            sinus_app::teach::ClassStatus::Inactive { needed } => Self::Inactive {
                needed: needed as u32,
            },
            sinus_app::teach::ClassStatus::Active => Self::Active,
            sinus_app::teach::ClassStatus::Ready => Self::Ready,
        }
    }
}

/// One recorded take, as the Training list renders it.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TeachTake {
    /// Row id — the handle `delete_take` takes.
    pub id: i64,
    /// RFC3339, as stored.
    pub created_at: String,
    /// Similarity to the class's existing prototype when this take was recorded.
    /// `None` for a class's first take, which had nothing to score against.
    pub similarity: Option<f32>,
    /// Same-class similarity minus the closest other class. `None` alongside `similarity`.
    pub separation: Option<f32>,
    pub peak_dbfs: Option<f32>,
    /// Peak over the room floor before the take, dB. `None` for older takes and
    /// ones taught on another device.
    pub peak_snr_db: Option<f32>,
    pub model_version: Option<String>,
    /// Whether the PHR has this example.
    pub synced: bool,
}

impl From<sinus_core::store::EnrollmentSummary> for TeachTake {
    fn from(value: sinus_core::store::EnrollmentSummary) -> Self {
        Self {
            id: value.id,
            created_at: value.created_at,
            similarity: value.similarity,
            separation: value.separation,
            peak_dbfs: value.peak_dbfs,
            peak_snr_db: value.peak_snr_db,
            model_version: value.model_version,
            synced: value.synced,
        }
    }
}

/// One class's training, in `EventType::ALL` order.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ClassTraining {
    pub event_type: AppleEventType,
    pub status: TrainingStatus,
    /// Positive takes, oldest first, so the last entry is the newest.
    pub takes: Vec<TeachTake>,
}

/// The whole Training pane in one read.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TrainingSnapshot {
    pub classes: Vec<ClassTraining>,
    /// Learned false-positive suppressions, across all classes.
    pub negative_count: u32,
    /// User-visible training units. A correction is one group even though it
    /// derives both a scoped negative and a positive classifier example.
    pub groups: Vec<TrainingGroup>,
}

/// The outcome of enrolling one take.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TeachResult {
    pub event_type: AppleEventType,
    /// Positive examples counting toward activation for this class, including the
    /// take just recorded. Near-duplicate takes count once.
    pub examples: u32,
    /// Negative when this was the class's first take — nothing existed to score against.
    pub similarity: f32,
    pub separation: f32,
    pub peak_dbfs: Option<f32>,
    /// Whether the class is `TrainingStatus::Ready` with this take included, so
    /// this and `ClassTraining::status` cannot disagree.
    pub good: bool,
    /// What saving it did beyond adding it, worded for the user: an earlier take
    /// it replaced, or one it only counts together with.
    pub note: Option<String>,
}

impl From<sinus_app::teach::TeachResult> for TeachResult {
    fn from(value: sinus_app::teach::TeachResult) -> Self {
        let good = value.is_good();
        Self {
            event_type: value.class.into(),
            examples: value.examples as u32,
            similarity: value.similarity,
            separation: value.separation,
            peak_dbfs: value.peak_dbfs,
            good,
            note: value.note.map(|note| note.text().to_string()),
        }
    }
}

/// What became of a recorded take.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum TeachOutcome {
    Saved {
        result: TeachResult,
    },
    /// Nothing was stored: the take nearly repeats an earlier one. The engine
    /// holds its embedding — never its audio — until `resolve_duplicate_take`,
    /// `discard_duplicate_take` or the next take, and quitting discards it.
    NearDuplicate {
        duplicate: DuplicateTake,
    },
}

/// The question a near-duplicate take puts to the user.
#[derive(Debug, Clone, uniffi::Record)]
pub struct DuplicateTake {
    pub event_type: AppleEventType,
    /// Asks whether to keep, replace or discard, in the wording every shell uses.
    pub question: String,
    /// When the earlier take was recorded, RFC3339.
    pub earlier_created_at: String,
    pub similarity: f32,
}

impl From<sinus_app::teach::TakeOutcome> for TeachOutcome {
    fn from(value: sinus_app::teach::TakeOutcome) -> Self {
        match value {
            sinus_app::teach::TakeOutcome::Saved(result) => Self::Saved {
                result: result.into(),
            },
            sinus_app::teach::TakeOutcome::NearDuplicate(pending) => Self::NearDuplicate {
                duplicate: DuplicateTake {
                    event_type: pending.class().into(),
                    question: pending.question(),
                    similarity: pending.similarity,
                    earlier_created_at: pending.duplicate_created_at,
                },
            },
        }
    }
}

/// How to save a near-duplicate take. Mirrors `sinus_app::teach::DuplicateChoice`.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum DuplicateChoice {
    /// Store it beside the earlier take; together they count as one example.
    KeepBoth,
    /// Store it and delete the earlier take.
    Replace,
}

impl From<DuplicateChoice> for sinus_app::teach::DuplicateChoice {
    fn from(value: DuplicateChoice) -> Self {
        match value {
            DuplicateChoice::KeepBoth => Self::KeepBoth,
            DuplicateChoice::Replace => Self::Replace,
        }
    }
}

/// How a feedback mutation affected personalized detection. These variants are
/// intentionally independent of `classifier_changed`: replacing old feedback
/// with an unavailable new embedding both removes classifier state and reports
/// `Unavailable`.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum AppleTrainingEffect {
    Applied,
    Removed,
    Unavailable,
    Unchanged,
}

/// Positive-class progress after feedback was applied.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AppleTrainingProgress {
    pub event_type: AppleEventType,
    pub positive_count: u32,
    pub activation_threshold: u32,
}

/// What an event-feedback operation changed. Swift must use each independent
/// bit directly rather than deriving reload or sync behavior from `effect`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AppleFeedbackResult {
    /// The event as it now stands, so the caller can replace its row without refetching.
    pub event: AppleEvent,
    pub event_changed: bool,
    /// The event is gone: undoing the user's own report of a missed sound takes the
    /// whole report back. `event` is then as it was, and has no row any more.
    pub event_removed: bool,
    pub classifier_changed: bool,
    pub sync_required: bool,
    pub effect: AppleTrainingEffect,
    pub progress: Option<AppleTrainingProgress>,
}

/// Aggregate result for resetting every feedback-derived Training group.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AppleBulkFeedbackResult {
    pub groups_changed: u32,
    pub classifier_changed: bool,
    pub sync_required: bool,
}

/// Where a report of a missed sound stands. Mirrors `sinus_app::missed::MissedReply`.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum MissedSoundReply {
    /// Audio from before the tap is still being analysed. Call `missed_sound_reply`
    /// again after this long.
    Listening {
        retry_after_ms: u32,
    },
    Finished {
        result: MissedSoundResult,
    },
}

/// What a report of a missed sound, or undoing it, came to. Swift must use each
/// bit directly rather than deriving it from the message.
#[derive(Debug, Clone, uniffi::Record)]
pub struct MissedSoundResult {
    /// In the wording every shell uses.
    pub message: String,
    /// What to pass to `undo_missed_sound`. Nil when there is nothing to undo.
    pub undo_event_uuid: Option<String>,
    pub history_changed: bool,
    pub training_changed: bool,
    pub sync_required: bool,
}

impl From<sinus_app::missed::MissedReply> for MissedSoundReply {
    fn from(value: sinus_app::missed::MissedReply) -> Self {
        match value {
            sinus_app::missed::MissedReply::Listening => Self::Listening {
                retry_after_ms: sinus_app::missed::RETRY.as_millis() as u32,
            },
            sinus_app::missed::MissedReply::Finished(report) => Self::Finished {
                result: MissedSoundResult {
                    message: report.message(),
                    undo_event_uuid: report.undo_uuid().map(str::to_string),
                    history_changed: report.history_changed,
                    training_changed: report.training_changed,
                    sync_required: report.sync_required,
                },
            },
        }
    }
}

impl From<sinus_app::missed::MissedUndo> for MissedSoundResult {
    fn from(value: sinus_app::missed::MissedUndo) -> Self {
        Self {
            message: value.message().to_string(),
            undo_event_uuid: None,
            history_changed: value.feedback.event_changed,
            training_changed: value.feedback.classifier_changed,
            sync_required: value.feedback.sync_required,
        }
    }
}

/// The durable origin of one user-visible training group.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum EnrollmentProvenance {
    GuidedTake,
    ConfirmedEvent,
    CorrectedEvent,
    FalsePositiveSuppression,
}

/// One removable unit in Training. Feedback-derived virtual classifier members
/// are deliberately not exposed individually: `group_id` is the event UUID and
/// removing it clears the whole canonical feedback document's classifier effect.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TrainingGroup {
    pub group_id: String,
    pub provenance: EnrollmentProvenance,
    pub event_type: AppleEventType,
    pub original_event_type: Option<AppleEventType>,
    pub created_at: String,
    /// Loudness of the exact window this training came from.
    pub peak_dbfs: Option<f32>,
    /// That peak over the room floor, dB.
    pub peak_snr_db: Option<f32>,
    pub model_version: Option<String>,
    pub synced: bool,
}

impl From<sinus_app::flag::TrainingEffect> for AppleTrainingEffect {
    fn from(value: sinus_app::flag::TrainingEffect) -> Self {
        match value {
            sinus_app::flag::TrainingEffect::Applied => Self::Applied,
            sinus_app::flag::TrainingEffect::Removed => Self::Removed,
            sinus_app::flag::TrainingEffect::Unavailable => Self::Unavailable,
            sinus_app::flag::TrainingEffect::Unchanged => Self::Unchanged,
        }
    }
}

impl From<sinus_app::flag::TrainingProgress> for AppleTrainingProgress {
    fn from(value: sinus_app::flag::TrainingProgress) -> Self {
        Self {
            event_type: value.class.into(),
            positive_count: value.positive_examples,
            activation_threshold: value.activation_threshold,
        }
    }
}

impl From<sinus_core::store::EnrollmentProvenance> for EnrollmentProvenance {
    fn from(value: sinus_core::store::EnrollmentProvenance) -> Self {
        match value {
            sinus_core::store::EnrollmentProvenance::GuidedTake => Self::GuidedTake,
            sinus_core::store::EnrollmentProvenance::ConfirmedEvent => Self::ConfirmedEvent,
            sinus_core::store::EnrollmentProvenance::CorrectedEvent => Self::CorrectedEvent,
            sinus_core::store::EnrollmentProvenance::FalsePositiveSuppression => {
                Self::FalsePositiveSuppression
            }
        }
    }
}

impl From<sinus_core::store::TrainingGroup> for TrainingGroup {
    fn from(value: sinus_core::store::TrainingGroup) -> Self {
        Self {
            group_id: value.group_id,
            provenance: value.provenance.into(),
            event_type: value.class.into(),
            original_event_type: value.original_class.map(Into::into),
            created_at: value.created_at,
            peak_dbfs: value.peak_dbfs,
            peak_snr_db: value.peak_snr_db,
            model_version: value.model_version,
            synced: value.synced,
        }
    }
}

/// How aggressively this device uploads. Device-local: a laptop on metered
/// wifi and a desktop on ethernet reasonably want different answers for the
/// same patient. Mirrors `sinus_core::sync::Mode`.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum SyncMode {
    AutoBatch,
    OfflineFirst,
    OfflineStrict,
}

impl From<sinus_core::sync::Mode> for SyncMode {
    fn from(value: sinus_core::sync::Mode) -> Self {
        match value {
            sinus_core::sync::Mode::AutoBatch => Self::AutoBatch,
            sinus_core::sync::Mode::OfflineFirst => Self::OfflineFirst,
            sinus_core::sync::Mode::OfflineStrict => Self::OfflineStrict,
        }
    }
}

impl From<SyncMode> for sinus_core::sync::Mode {
    fn from(value: SyncMode) -> Self {
        match value {
            SyncMode::AutoBatch => Self::AutoBatch,
            SyncMode::OfflineFirst => Self::OfflineFirst,
            SyncMode::OfflineStrict => Self::OfflineStrict,
        }
    }
}

/// A local-time window during which detections are not recorded. Both bounds
/// are hours, 0–23. `start == end` is not a zero-length window but "no window",
/// which is why the accessors use `Option` rather than encoding that here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct QuietHours {
    pub start_hour: u32,
    pub end_hour: u32,
}

/// Whether capture is suspended, and until when.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum PauseKind {
    Running,
    /// Paused until an absolute instant; `until_epoch_ms` on the snapshot says when.
    Timed,
    /// Paused until the user resumes.
    Indefinite,
}

#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct PauseSnapshot {
    pub kind: PauseKind,
    /// Set only for `Timed`.
    pub until_epoch_ms: Option<i64>,
    /// Whether the pause is in force *now* — a timed pause whose deadline has
    /// passed reports `Timed` with a past deadline but `paused == false`, so a
    /// UI need not re-derive expiry.
    pub paused: bool,
}

/// Converts stored pause state into the wire snapshot. `is_paused` and the
/// variant are derived from the same `state` and `now`, so the two fields on
/// `PauseSnapshot` cannot disagree with each other the way two independent FFI
/// calls taken moments apart could.
fn pause_snapshot(state: sinus_app::state::PauseState, now: DateTime<Utc>) -> PauseSnapshot {
    let paused = state.is_paused(now);
    match state {
        sinus_app::state::PauseState::Running => PauseSnapshot {
            kind: PauseKind::Running,
            until_epoch_ms: None,
            paused,
        },
        sinus_app::state::PauseState::PausedIndefinite => PauseSnapshot {
            kind: PauseKind::Indefinite,
            until_epoch_ms: None,
            paused,
        },
        sinus_app::state::PauseState::PausedUntil(until) => PauseSnapshot {
            kind: PauseKind::Timed,
            until_epoch_ms: Some(until.timestamp_millis()),
            paused,
        },
    }
}

/// Everything the PHR pane shows except the token, which never crosses this
/// boundary — Swift owns it in the Keychain.
#[derive(Debug, Clone, uniffi::Record)]
pub struct PhrSettings {
    pub server_url: String,
    pub patient_id: Option<i64>,
    pub mode: SyncMode,
    /// This machine's stable identity in the PHR.
    pub device_id: String,
}

/// Everything the menu bar renders, in one read, so a UI refresh is one FFI
/// call rather than six.
#[derive(Debug, Clone, uniffi::Record)]
pub struct EngineStatus {
    pub monitoring: bool,
    /// Passive desktop capture is intentionally holding detection closed while
    /// it validates the initial room estimate. Mobile sessions start immediately.
    pub calibrating: bool,
    /// The energy gate is open — a sound is arriving and is being classified.
    /// Drives the "heard something — classifying…" indicator.
    pub gate_open: bool,
    pub short_floor_dbfs: f32,
    pub ambient_floor_dbfs: f32,
    pub effective_floor_dbfs: f32,
    pub current_rms_dbfs: f32,
    /// When the gate last opened, for a UI that wants "last heard 4s ago"
    /// rather than a flicker. `None` if it has not opened this session.
    pub last_heard_epoch_ms: Option<i64>,
    pub sensitivity: f32,
    pub pause: PauseSnapshot,
    pub quiet_hours: Option<QuietHours>,
    /// Whether *now* falls inside the quiet-hours window.
    pub in_quiet_hours: bool,
    pub pause_on_low_power: bool,
    pub model_version: String,
}

/// How many events the "recent" list carries across the FFI boundary. The UI
/// shows a handful; fetching a whole week would copy every row on every refresh.
const RECENT_EVENT_LIMIT: usize = 50;
const RECENT_EVENT_WINDOW: chrono::Duration = chrono::Duration::minutes(5);

#[derive(uniffi::Object)]
pub struct AppleEngine {
    inner: Mutex<MonitoringEngine<ForeignEmbedder>>,
    coverage: sinus_app::coverage::Coverage,
    /// A second, read-only connection to the same database. Projections are read
    /// from the UI thread while `inner` can be held for the length of a Core ML
    /// inference on the audio queue; sharing one lock would stall the UI behind
    /// the model. SQLite's WAL mode is built for exactly this — concurrent
    /// readers never block on the writer.
    reader: Mutex<Store>,
    /// Published from `push_pcm_16k` so the UI can poll the gate without touching
    /// the writer mutex, which the audio thread can hold across a Core ML
    /// inference. A frame-late answer is fine for an indicator; a stalled UI is not.
    ///
    /// The same reasoning covers `monitoring` and `model_version`: between them
    /// these four fields are the whole of `status()` that does not come from the
    /// read connection, which is what lets a UI poll several times a second
    /// without ever contending with the audio thread.
    gate_open: AtomicBool,
    calibrating: AtomicBool,
    short_floor_dbfs: AtomicU32,
    ambient_floor_dbfs: AtomicU32,
    effective_floor_dbfs: AtomicU32,
    current_rms_dbfs: AtomicU32,
    /// Epoch milliseconds when the gate was last observed open; 0 for "never".
    last_heard_epoch_ms: AtomicI64,
    /// Mirrors `MonitoringEngine::is_monitoring`, updated on the transitions.
    monitoring: AtomicBool,
    /// Fixed for the engine's lifetime — the embedder is constructed once, from
    /// one Core ML model — so it needs no lock and no interior mutability.
    model_version: String,
    /// Held for the engine's lifetime. Dropping it — including on a crash, since
    /// the OS owns the underlying file lock — hands this machine back to whichever
    /// shell the user opens next.
    instance: InstanceGuard,
    /// Kept so `SyncController::new` can open its own connection to the same
    /// database without Swift threading the path through a second time.
    database_path: String,
    /// Lets bridge tests prove that insertion, replacement and removal all
    /// traverse the live-reload branch without exposing test state over UniFFI.
    #[cfg(test)]
    feedback_reload_count: AtomicU64,
}

#[uniffi::export]
impl AppleEngine {
    #[uniffi::constructor]
    pub fn new(
        config: AppleEngineConfig,
        model: Arc<dyn ModelRunner>,
    ) -> Result<Arc<Self>, AppleEngineError> {
        if config.database_path.trim().is_empty() {
            return Err(AppleEngineError::InvalidArgument {
                message: "database_path cannot be empty".to_string(),
            });
        }
        let database_path = std::path::Path::new(&config.database_path);
        let data_dir = database_path
            .parent()
            .ok_or_else(|| AppleEngineError::InvalidArgument {
                message: "database_path must name a file inside a data directory".to_string(),
            })?;
        // Claim the machine before touching the microphone or the database, so a
        // refusal costs nothing and leaves no partially-initialized state.
        let instance = InstanceGuard::try_acquire(data_dir)
            .map_err(|error| AppleEngineError::Engine {
                message: format!("could not establish single-instance ownership: {error}"),
            })?
            .ok_or(AppleEngineError::AlreadyRunning)?;

        let version = model
            .model_version()
            .map_err(|error| AppleEngineError::Model {
                message: error.to_string(),
            })?;
        let embedder = ForeignEmbedder {
            runner: model,
            version,
        };
        let engine = MonitoringEngine::open(
            &config.database_path,
            embedder,
            MonitoringConfig::new(config.platform.source()),
        )?;
        let model_version = engine.model_version();
        let diagnostics = engine.gate_diagnostics();
        let reader = Store::open(&config.database_path)?;
        let database_path = config.database_path.clone();
        Ok(Arc::new(Self {
            coverage: engine.coverage(),
            inner: Mutex::new(engine),
            reader: Mutex::new(reader),
            gate_open: AtomicBool::new(false),
            calibrating: AtomicBool::new(diagnostics.calibrating),
            short_floor_dbfs: AtomicU32::new(diagnostics.short_floor_db.to_bits()),
            ambient_floor_dbfs: AtomicU32::new(diagnostics.ambient_floor_db.to_bits()),
            effective_floor_dbfs: AtomicU32::new(diagnostics.effective_floor_db.to_bits()),
            current_rms_dbfs: AtomicU32::new(diagnostics.current_rms_db.to_bits()),
            last_heard_epoch_ms: AtomicI64::new(0),
            monitoring: AtomicBool::new(false),
            model_version,
            instance,
            database_path,
            #[cfg(test)]
            feedback_reload_count: AtomicU64::new(0),
        }))
    }

    pub fn start_monitoring(
        &self,
        started_at_epoch_ms: i64,
        timezone_offset_minutes: i32,
    ) -> Result<(), AppleEngineError> {
        let started_at = timestamp(started_at_epoch_ms)?;
        check_timezone_offset(timezone_offset_minutes)?;
        let mut engine = self.lock()?;
        engine.start_session(started_at, timezone_offset_minutes);
        let diagnostics = engine.gate_diagnostics();
        self.gate_open.store(false, Ordering::Relaxed);
        self.calibrating
            .store(diagnostics.calibrating, Ordering::Relaxed);
        self.monitoring.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub fn push_pcm_16k(&self, samples: Vec<f32>) -> Result<Vec<AppleEvent>, AppleEngineError> {
        let mut engine = self.lock()?;
        let events = engine.push_pcm_16k(&samples)?;
        // Read while still holding the lock we already have, rather than taking
        // it a second time: the audio thread calls this several times a second,
        // and a second acquisition would be a needless contention point against
        // any UI thread waiting on `status()`.
        let gate_open = engine.gate_open();
        let diagnostics = engine.gate_diagnostics();
        self.gate_open.store(gate_open, Ordering::Relaxed);
        self.calibrating
            .store(diagnostics.calibrating, Ordering::Relaxed);
        self.short_floor_dbfs
            .store(diagnostics.short_floor_db.to_bits(), Ordering::Relaxed);
        self.ambient_floor_dbfs
            .store(diagnostics.ambient_floor_db.to_bits(), Ordering::Relaxed);
        self.effective_floor_dbfs
            .store(diagnostics.effective_floor_db.to_bits(), Ordering::Relaxed);
        self.current_rms_dbfs
            .store(diagnostics.current_rms_db.to_bits(), Ordering::Relaxed);
        if gate_open {
            self.last_heard_epoch_ms
                .store(Utc::now().timestamp_millis(), Ordering::Relaxed);
        }
        Ok(events.into_iter().map(AppleEvent::from).collect())
    }

    pub fn stop_monitoring(&self) -> Result<Vec<AppleEvent>, AppleEngineError> {
        let mut engine = self.lock()?;
        let stopped = engine.stop_session();
        // Published from what the engine actually did, not from the fact that
        // stop was called: a failed flush leaves the session open, and an
        // indicator that claimed otherwise would be lying about a live mic.
        self.monitoring
            .store(engine.is_monitoring(), Ordering::Relaxed);
        // `last_heard_epoch_ms` is left untouched: it is "last heard this
        // session or before", not "last heard while monitoring", so a UI
        // checked after the mic closes can still show how long ago the last
        // sound arrived instead of the indicator vanishing.
        self.gate_open.store(false, Ordering::Relaxed);
        Ok(stopped?.into_iter().map(AppleEvent::from).collect())
    }

    /// Reads the published mirror rather than the engine, so a UI asking while a
    /// Core ML inference is in flight gets an answer instead of a stall.
    pub fn is_monitoring(&self) -> Result<bool, AppleEngineError> {
        Ok(self.monitoring.load(Ordering::Relaxed))
    }

    pub fn set_sensitivity(&self, sensitivity: f32) -> Result<(), AppleEngineError> {
        if !sensitivity.is_finite() {
            return Err(AppleEngineError::InvalidArgument {
                message: "sensitivity must be finite".to_string(),
            });
        }
        self.lock()?.set_sensitivity(sensitivity)?;
        Ok(())
    }

    pub fn history(
        &self,
        days: u32,
        now_epoch_ms: i64,
        timezone_offset_minutes: i32,
    ) -> Result<HistorySnapshot, AppleEngineError> {
        if !(1..=90).contains(&days) {
            return Err(AppleEngineError::InvalidArgument {
                message: "history days must be between 1 and 90".to_string(),
            });
        }
        check_timezone_offset(timezone_offset_minutes)?;
        let now = timestamp(now_epoch_ms)?;
        let store = self.reader()?;
        let today =
            sinus_app::state::today_summary(&store, &self.coverage, now, timezone_offset_minutes)?;
        let histogram = sinus_app::state::daily_histogram_at_offset(
            &store,
            days as i64,
            now,
            timezone_offset_minutes,
        );
        let recent_events = store
            .recent_events_with_sync_status_limited(
                now - RECENT_EVENT_WINDOW,
                now,
                RECENT_EVENT_LIMIT,
            )?
            .into_iter()
            .map(Into::into)
            .collect();
        let needs_review = sinus_app::review::needs_review(&store, now)?
            .into_iter()
            .map(|item| AppleReviewItem {
                explanation: item.explanation(),
                event: item.stored.into(),
            })
            .collect();
        Ok(HistorySnapshot {
            today: event_counts(&today.counts),
            days: histogram
                .into_iter()
                .map(|day| DayBucket {
                    date_iso8601: day.date.to_string(),
                    counts: event_counts(&day.counts),
                })
                .collect(),
            recent_events,
            needs_review,
            congestion_score_per_monitored_hour: today.score,
            monitored_hours: today.monitored_hours,
        })
    }

    /// One local day's events, for browsing and correcting anything older than
    /// `HistorySnapshot::recent_events`. Uses the same day boundaries as
    /// `history`, so pass the same offset.
    pub fn day_events(
        &self,
        query: DayQuery,
        now_epoch_ms: i64,
        timezone_offset_minutes: i32,
    ) -> Result<DayEvents, AppleEngineError> {
        check_timezone_offset(timezone_offset_minutes)?;
        let now = timestamp(now_epoch_ms)?;
        let date = query
            .date_iso8601
            .map(|date| {
                date.parse::<NaiveDate>()
                    .map_err(|_| AppleEngineError::InvalidArgument {
                        message: format!("invalid date: {date}"),
                    })
            })
            .transpose()?;
        let limit = query.limit as usize;
        let day = sinus_app::state::day_events_at_offset(
            &*self.reader()?,
            &sinus_app::state::DayQuery {
                date,
                event_type: query.event_type.map(Into::into),
                keep: query.keep_uuids,
                limit,
            },
            now,
            timezone_offset_minutes,
        )?;
        Ok(DayEvents {
            date_iso8601: day.date.to_string(),
            days_ago: day.days_ago as u32,
            previous_date_iso8601: day.previous.map(|date| date.to_string()),
            next_date_iso8601: day.next.map(|date| date.to_string()),
            events: day.events.into_iter().map(Into::into).collect(),
            total: day.total as u64,
            has_more: day.total > limit,
        })
    }

    /// Whether the shell should release the microphone while the OS reports Low
    /// Power Mode. Same row, same default as the desktop tray's battery policy,
    /// so a Mac running both shells behaves consistently.
    pub fn pause_on_low_power(&self) -> Result<bool, AppleEngineError> {
        let store = self.reader()?;
        Ok(sinus_app::settings::pause_on_low_power(&store))
    }

    pub fn set_pause_on_low_power(&self, enabled: bool) -> Result<(), AppleEngineError> {
        sinus_app::settings::set_pause_on_low_power(self.lock()?.store(), enabled)?;
        Ok(())
    }

    pub fn get_setting(&self, key: String) -> Result<Option<String>, AppleEngineError> {
        Ok(self.reader()?.setting_get(&key)?)
    }

    pub fn set_setting(&self, key: String, value: String) -> Result<(), AppleEngineError> {
        self.lock()?.store().setting_set(&key, &value)?;
        Ok(())
    }

    /// Report a misdetection: the event stops counting here and in the PHR, and,
    /// if its embedding was retained, the detector is trained not to call that
    /// sound the class it fired as. Policy lives in `sinus_app::flag`; see there
    /// for the rules.
    pub fn report_false_positive(
        &self,
        event_uuid: String,
    ) -> Result<AppleFeedbackResult, AppleEngineError> {
        self.flag(event_uuid, |store, uuid| {
            sinus_app::flag::report_false_positive(store, uuid)
        })
    }

    /// Confirm that the detector's current effective label was correct. This
    /// does not alter the counted event type; it only updates canonical feedback
    /// and, when an embedding is available, personalized detection.
    pub fn confirm_event(
        &self,
        event_uuid: String,
    ) -> Result<AppleFeedbackResult, AppleEngineError> {
        self.flag(event_uuid, sinus_app::flag::confirm_event)
    }

    /// Record what a misdetected sound actually was. Correcting an event back to
    /// the class the classifier originally fired is treated as an undo, not a
    /// correction — see `sinus_app::flag::recharacterize`.
    pub fn recharacterize(
        &self,
        event_uuid: String,
        corrected: AppleEventType,
    ) -> Result<AppleFeedbackResult, AppleEngineError> {
        let corrected: EventType = corrected.into();
        self.flag(event_uuid, move |store, uuid| {
            sinus_app::flag::recharacterize(store, uuid, corrected)
        })
    }

    /// Undo feedback and remove every virtual classifier example derived from
    /// this event. Guided Teach takes are independent and remain untouched.
    pub fn clear_flag(&self, event_uuid: String) -> Result<AppleFeedbackResult, AppleEngineError> {
        self.flag(event_uuid, |store, uuid| {
            sinus_app::flag::clear_flag(store, uuid)
        })
    }

    /// "I just made a sound": log and learn from a sound of this type that the
    /// detector missed. Usually answers `Listening` first, as a sound takes about two
    /// seconds to analyse. Monitoring must keep running until the answer is there.
    pub fn report_missed_sound(
        &self,
        event_type: AppleEventType,
    ) -> Result<MissedSoundReply, AppleEngineError> {
        Ok(self.lock()?.report_missed_sound(event_type.into())?.into())
    }

    /// Where the last report stands.
    pub fn missed_sound_reply(&self) -> Result<MissedSoundReply, AppleEngineError> {
        Ok(self.lock()?.missed_sound_reply()?.into())
    }

    /// Take back what a report did, by the uuid it gave. An event the report created
    /// is removed; one the detector had logged gets its earlier feedback back.
    pub fn undo_missed_sound(
        &self,
        event_uuid: String,
    ) -> Result<MissedSoundResult, AppleEngineError> {
        Ok(self.lock()?.undo_missed_sound(&event_uuid)?.into())
    }

    /// Remove one Training group by the id `training_groups` gave it:
    /// `guided:{id}` for a physical Teach take, or an event uuid for canonical
    /// feedback. Policy for telling the two apart lives in
    /// `sinus_app::flag::remove_training_group` rather than here, so this is
    /// the same Rust-owned mapping every shell gets instead of exposing either
    /// virtual classifier member to Swift.
    pub fn remove_training_group(
        &self,
        group_id: String,
    ) -> Result<AppleBulkFeedbackResult, AppleEngineError> {
        let mut engine = self.lock()?;
        let outcome = sinus_app::flag::remove_training_group(engine.store(), &group_id)?
            .ok_or_else(|| AppleEngineError::NotFound {
                uuid: group_id.clone(),
            })?;
        if outcome.classifier_changed {
            engine.reload_enrollments()?;
            #[cfg(test)]
            self.feedback_reload_count.fetch_add(1, Ordering::Relaxed);
        }
        Ok(AppleBulkFeedbackResult {
            groups_changed: outcome.groups_changed as u32,
            classifier_changed: outcome.classifier_changed,
            sync_required: outcome.sync_required,
        })
    }

    /// Clear every canonical feedback document back to `none`, preserving all
    /// guided Teach takes. The bulk policy returns its own aggregate because no
    /// single updated event can represent the operation.
    pub fn remove_all_feedback_training(
        &self,
    ) -> Result<AppleBulkFeedbackResult, AppleEngineError> {
        let mut engine = self.lock()?;
        let outcome = sinus_app::flag::clear_all_feedback(engine.store())?;
        if outcome.classifier_changed {
            engine.reload_enrollments()?;
            #[cfg(test)]
            self.feedback_reload_count.fetch_add(1, Ordering::Relaxed);
        }
        Ok(AppleBulkFeedbackResult {
            groups_changed: outcome.groups_changed as u32,
            classifier_changed: outcome.classifier_changed,
            sync_required: outcome.sync_required,
        })
    }

    /// The whole Training pane. Read through the read connection, not the writer,
    /// so refreshing Settings cannot queue behind a Core ML inference.
    pub fn training(&self) -> Result<TrainingSnapshot, AppleEngineError> {
        let store = self.reader()?;
        let (classes, negative_count) = sinus_app::teach::training_snapshot(&store)?;
        let groups = store
            .training_groups()?
            .into_iter()
            .map(TrainingGroup::from)
            .collect();
        Ok(TrainingSnapshot {
            classes: classes
                .into_iter()
                .map(|class| ClassTraining {
                    event_type: class.class.into(),
                    status: class.status.into(),
                    takes: class.takes.into_iter().map(TeachTake::from).collect(),
                })
                .collect(),
            negative_count: negative_count as u32,
            groups,
        })
    }

    /// Suppress persistence for the duration of a take. Detections keep running —
    /// the gate, noise floor and cooldowns stay continuous — but the coughs the
    /// user deliberately performs for training must not also be logged as events.
    /// Discards a near-duplicate take still waiting for an answer.
    pub fn begin_teach_take(&self) -> Result<(), AppleEngineError> {
        self.lock()?.begin_take();
        Ok(())
    }

    /// Abandon a take in progress and resume persisting.
    pub fn cancel_teach_take(&self) -> Result<(), AppleEngineError> {
        self.lock()?.cancel_take();
        Ok(())
    }

    /// Score and store one take of exactly `teach_take_samples()` samples, then
    /// reload the live detector's prototypes — or, if it nearly repeats an earlier
    /// take, store nothing and return the question to ask. Always resumes persistence, including
    /// on failure — `MonitoringEngine::enroll_take` clears `suppress_persistence`
    /// on both the success and error paths, so there is nothing left to reset here.
    pub fn enroll_take(
        &self,
        event_type: AppleEventType,
        samples: Vec<f32>,
    ) -> Result<TeachOutcome, AppleEngineError> {
        // A short buffer would still produce a take — Rust just picks the loudest
        // window out of whatever it got — so a Swift bug that hands over, say, one
        // second instead of three would silently degrade scores instead of failing
        // loudly. Reject anything but exactly the agreed length.
        let expected = sinus_app::teach::TEACH_TAKE_SAMPLES;
        if samples.len() != expected {
            return Err(AppleEngineError::InvalidArgument {
                message: format!(
                    "teach take must contain exactly {expected} samples, got {}",
                    samples.len()
                ),
            });
        }
        let outcome = self.lock()?.enroll_take(event_type.into(), &samples)?;
        Ok(outcome.into())
    }

    /// Save the take `enroll_take` last returned as a near-duplicate, and reload
    /// the live detector's prototypes. Fails if none is waiting; if storing it
    /// fails, it stays waiting so the call can be repeated.
    pub fn resolve_duplicate_take(
        &self,
        choice: DuplicateChoice,
    ) -> Result<TeachResult, AppleEngineError> {
        Ok(self.lock()?.resolve_duplicate(choice.into())?.into())
    }

    /// Drop the take waiting for an answer, if any. Training is left as it was.
    pub fn discard_duplicate_take(&self) -> Result<(), AppleEngineError> {
        self.lock()?.discard_duplicate();
        Ok(())
    }

    /// Remove one take by its `TeachTake::id` — the "delete this recording" row
    /// action. Returns how many rows went, so the caller need not assume.
    pub fn delete_take(&self, id: i64) -> Result<u32, AppleEngineError> {
        self.delete_training(sinus_app::teach::Deletion::One(id))
    }

    /// Remove every take of one class, returning the class to untrained.
    pub fn delete_class_training(
        &self,
        event_type: AppleEventType,
    ) -> Result<u32, AppleEngineError> {
        self.delete_training(sinus_app::teach::Deletion::Class(event_type.into()))
    }

    /// Remove every negative enrollment — everything the detector learned from
    /// false-positive reports and corrections — while keeping the taught takes.
    pub fn delete_learned_suppressions(&self) -> Result<u32, AppleEngineError> {
        self.delete_training(sinus_app::teach::Deletion::Negatives)
    }

    /// Remove all personalization, positive and negative alike. The detector
    /// falls back to the generic decision rules.
    pub fn delete_all_training(&self) -> Result<u32, AppleEngineError> {
        self.delete_training(sinus_app::teach::Deletion::All)
    }

    /// Everything the menu bar renders, in one read, so a UI refresh is one FFI
    /// call rather than six.
    ///
    /// Deliberately never takes the writer lock. This is the call a menu bar
    /// polls several times a second, and the audio thread holds that lock across
    /// a Core ML inference — so everything here comes either from the read
    /// connection, which WAL lets run concurrently with the writer, or from the
    /// atomics the audio thread publishes as it goes.
    pub fn status(&self) -> Result<EngineStatus, AppleEngineError> {
        let store = self.reader()?;
        let now = Utc::now();
        let pause = pause_snapshot(sinus_app::settings::pause_state(&store), now);
        let quiet_hours =
            sinus_app::settings::quiet_hours(&store).map(|(start_hour, end_hour)| QuietHours {
                start_hour,
                end_hour,
            });
        let last_heard = self.last_heard_epoch_ms.load(Ordering::Relaxed);
        let monitoring = self.monitoring.load(Ordering::Relaxed);
        Ok(EngineStatus {
            monitoring,
            calibrating: monitoring && self.calibrating.load(Ordering::Relaxed),
            gate_open: self.gate_open.load(Ordering::Relaxed),
            short_floor_dbfs: f32::from_bits(self.short_floor_dbfs.load(Ordering::Relaxed)),
            ambient_floor_dbfs: f32::from_bits(self.ambient_floor_dbfs.load(Ordering::Relaxed)),
            effective_floor_dbfs: f32::from_bits(self.effective_floor_dbfs.load(Ordering::Relaxed)),
            current_rms_dbfs: f32::from_bits(self.current_rms_dbfs.load(Ordering::Relaxed)),
            last_heard_epoch_ms: if last_heard == 0 {
                None
            } else {
                Some(last_heard)
            },
            sensitivity: sinus_app::settings::sensitivity(&store),
            pause,
            quiet_hours,
            in_quiet_hours: sinus_app::sync::in_quiet_hours_now(&store),
            pause_on_low_power: sinus_app::settings::pause_on_low_power(&store),
            model_version: self.model_version.clone(),
        })
    }

    pub fn sensitivity(&self) -> Result<f32, AppleEngineError> {
        let store = self.reader()?;
        Ok(sinus_app::settings::sensitivity(&store))
    }

    pub fn quiet_hours(&self) -> Result<Option<QuietHours>, AppleEngineError> {
        let store = self.reader()?;
        Ok(
            sinus_app::settings::quiet_hours(&store).map(|(start_hour, end_hour)| QuietHours {
                start_hour,
                end_hour,
            }),
        )
    }

    /// Passing `None` clears the window. Written unsynced-dirty so the next flush
    /// carries it to the PHR — quiet hours follow the patient between machines.
    pub fn set_quiet_hours(&self, hours: Option<QuietHours>) -> Result<(), AppleEngineError> {
        if let Some(QuietHours {
            start_hour,
            end_hour,
        }) = hours
        {
            for (name, hour) in [("start_hour", start_hour), ("end_hour", end_hour)] {
                if hour > 23 {
                    return Err(AppleEngineError::InvalidArgument {
                        message: format!("{name} must be 0..=23, got {hour}"),
                    });
                }
            }
        }
        sinus_app::settings::set_quiet_hours(
            self.lock()?.store(),
            hours.map(|window| (window.start_hour, window.end_hour)),
        )?;
        Ok(())
    }

    pub fn in_quiet_hours(&self) -> Result<bool, AppleEngineError> {
        let store = self.reader()?;
        Ok(sinus_app::sync::in_quiet_hours_now(&store))
    }

    pub fn phr_settings(&self) -> Result<PhrSettings, AppleEngineError> {
        let store = self.reader()?;
        Ok(PhrSettings {
            server_url: sinus_app::settings::server_url(&store),
            patient_id: sinus_app::settings::patient_id(&store),
            mode: sinus_app::settings::mode(&store).into(),
            // Read directly rather than through `ensure_device_id`, which can
            // write: this is a read path, and by the time an engine exists the
            // id was already minted when `MonitoringEngine::from_store` opened
            // the writer connection.
            device_id: store
                .setting_get(sinus_app::settings::DEVICE_ID)?
                .unwrap_or_default(),
        })
    }

    pub fn set_server_url(&self, url: String) -> Result<(), AppleEngineError> {
        sinus_app::settings::set_server_url(self.lock()?.store(), &url)?;
        Ok(())
    }

    pub fn set_patient_id(&self, patient_id: Option<i64>) -> Result<(), AppleEngineError> {
        sinus_app::settings::set_patient_id(self.lock()?.store(), patient_id)?;
        Ok(())
    }

    pub fn set_sync_mode(&self, mode: SyncMode) -> Result<(), AppleEngineError> {
        sinus_app::settings::set_mode(self.lock()?.store(), mode.into())?;
        Ok(())
    }

    pub fn pause(&self) -> Result<PauseSnapshot, AppleEngineError> {
        let store = self.reader()?;
        let state = sinus_app::settings::pause_state(&store);
        Ok(pause_snapshot(state, Utc::now()))
    }

    /// `until_epoch_ms` is `Some` only for `PauseKind::Timed`; supplying it with any
    /// other kind, or omitting it for `Timed`, is an `InvalidArgument`.
    pub fn set_pause(
        &self,
        kind: PauseKind,
        until_epoch_ms: Option<i64>,
    ) -> Result<(), AppleEngineError> {
        let state = match (kind, until_epoch_ms) {
            (PauseKind::Running, None) => sinus_app::state::PauseState::Running,
            (PauseKind::Indefinite, None) => sinus_app::state::PauseState::PausedIndefinite,
            (PauseKind::Timed, Some(ms)) => {
                sinus_app::state::PauseState::PausedUntil(timestamp(ms)?)
            }
            _ => {
                return Err(AppleEngineError::InvalidArgument {
                    message:
                        "until_epoch_ms must be set for Timed and omitted for every other kind"
                            .to_string(),
                })
            }
        };
        sinus_app::settings::set_pause_state(self.lock()?.store(), state)?;
        Ok(())
    }

    /// Whether another Sinus Sentinel asked this one to show itself. A second
    /// launch cannot take the machine, so it leaves a marker and exits; polling
    /// this is how the running app learns to raise its window instead of the user
    /// seeing nothing happen. Consumes the request.
    pub fn take_activation_request(&self) -> bool {
        self.instance.take_activation_request()
    }
}

impl AppleEngine {
    fn lock(&self) -> Result<MutexGuard<'_, MonitoringEngine<ForeignEmbedder>>, AppleEngineError> {
        self.inner.lock().map_err(|_| AppleEngineError::Engine {
            message: "engine state lock was poisoned".to_string(),
        })
    }

    /// Waits for the writer, which an inference may hold briefly.
    fn reload_synced_enrollments(&self) -> Result<(), AppleEngineError> {
        self.lock()?.reload_enrollments()?;
        #[cfg(test)]
        self.feedback_reload_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn reader(&self) -> Result<MutexGuard<'_, Store>, AppleEngineError> {
        self.reader.lock().map_err(|_| AppleEngineError::Engine {
            message: "engine read lock was poisoned".to_string(),
        })
    }

    /// Shared body of the feedback methods: resolve the uuid, run `op`, reload
    /// the matcher's prototypes whenever the classifier view changed, then
    /// re-read the event so the caller gets back exactly what changed.
    ///
    /// Everything happens under the writer lock and on the writer's connection,
    /// including the existence check. Checking on the read connection first
    /// would be a wasted round trip in the common case and, worse, would report
    /// `NotFound` for an event this very engine had just written but not yet
    /// checkpointed.
    fn flag(
        &self,
        event_uuid: String,
        op: impl FnOnce(&Store, &str) -> CoreResult<sinus_app::flag::FeedbackOutcome>,
    ) -> Result<AppleFeedbackResult, AppleEngineError> {
        let mut engine = self.lock()?;
        // Resolved here rather than left to `sinus_app::flag`, which reports a
        // missing uuid as `Error::Config` — the blanket `From<CoreError>` would
        // flatten that into `Engine`, which Swift cannot tell apart from a real
        // failure. A stale list needs a different message than a broken engine.
        if engine.store().get_event(&event_uuid)?.is_none() {
            return Err(AppleEngineError::NotFound { uuid: event_uuid });
        }
        let outcome = op(engine.store(), &event_uuid)?;
        if outcome.classifier_changed {
            // The running matcher's prototypes are built at load time. Insert,
            // replacement and removal all make that cached view stale; in
            // particular Undo must remove a veto before the next sound arrives.
            engine.reload_enrollments()?;
            #[cfg(test)]
            self.feedback_reload_count.fetch_add(1, Ordering::Relaxed);
        }
        let updated =
            engine
                .store()
                .get_event(&event_uuid)?
                .ok_or_else(|| AppleEngineError::NotFound {
                    uuid: event_uuid.clone(),
                })?;
        // `From<Event>` always reports `confirmed: false` — it has no feedback
        // table to read. This is the one caller that both has a live feedback
        // document to check and needs the real answer, since a UI reacting to
        // `confirm_event`'s own result must see the confirmation it just made.
        let confirmed = engine
            .store()
            .event_feedback(&event_uuid)?
            .is_some_and(|feedback| {
                feedback.state == sinus_core::store::EventFeedbackState::Confirmed
            });
        Ok(AppleFeedbackResult {
            event: AppleEvent::from_event_and_sync_status(updated, false, confirmed),
            event_changed: outcome.event_changed,
            event_removed: outcome.event_removed,
            classifier_changed: outcome.classifier_changed,
            sync_required: outcome.sync_required,
            effect: outcome.training_effect.into(),
            progress: outcome.progress.map(Into::into),
        })
    }

    /// Shared body of the four delete methods: remove rows, then reload the live
    /// detector's prototypes unconditionally. Unlike `flag`, this does not check
    /// whether anything was actually trained on those rows first — deleting a
    /// class's training while monitoring is running must not leave the stale
    /// matcher in place, and a reload against an unchanged prototype set is cheap.
    fn delete_training(&self, what: sinus_app::teach::Deletion) -> Result<u32, AppleEngineError> {
        let mut engine = self.lock()?;
        let removed = sinus_app::teach::delete(engine.store(), what)?;
        // A question about training that was just reset is no longer worth asking.
        engine.discard_duplicate();
        engine.reload_enrollments()?;
        Ok(removed as u32)
    }
}

/// Sync health, mirroring `sinus_app::sync::SyncState`. A separate type so this
/// crate's FFI surface has no dependency on any shell's UI types, matching why
/// `sinus_app::sync` keeps its own `SyncState` rather than reusing the desktop
/// tray's.
#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum SyncState {
    Idle,
    Syncing,
    Failed,
}

impl From<sinus_app::sync::SyncState> for SyncState {
    fn from(value: sinus_app::sync::SyncState) -> Self {
        match value {
            sinus_app::sync::SyncState::Idle => Self::Idle,
            sinus_app::sync::SyncState::Syncing => Self::Syncing,
            sinus_app::sync::SyncState::Failed => Self::Failed,
        }
    }
}

/// Mirrors `sinus_core::sync::ConnectionCheck` — see its doc for the incident
/// ("Check token" proved only that a token existed, never that the server
/// still accepted it) and for what each variant means. `Http`/`Unreachable`
/// carry data, so this is a struct-variant enum rather than the fieldless
/// ones elsewhere in this file (mirrors `TrainingStatus::Inactive`).
#[derive(Debug, Clone, uniffi::Enum)]
pub enum AppleConnectionCheck {
    Ok,
    Unauthenticated,
    PatientNotFound,
    Forbidden,
    Http { status: u16 },
    Unreachable { detail: String },
    NoServerUrl,
    NoPatientId,
    NoToken,
    OfflineStrict,
}

impl From<sinus_core::sync::ConnectionCheck> for AppleConnectionCheck {
    fn from(value: sinus_core::sync::ConnectionCheck) -> Self {
        use sinus_core::sync::ConnectionCheck;
        match value {
            ConnectionCheck::Ok => Self::Ok,
            ConnectionCheck::Unauthenticated => Self::Unauthenticated,
            ConnectionCheck::PatientNotFound => Self::PatientNotFound,
            ConnectionCheck::Forbidden => Self::Forbidden,
            ConnectionCheck::Http(status) => Self::Http { status },
            ConnectionCheck::Unreachable(detail) => Self::Unreachable { detail },
            ConnectionCheck::NoServerUrl => Self::NoServerUrl,
            ConnectionCheck::NoPatientId => Self::NoPatientId,
            ConnectionCheck::NoToken => Self::NoToken,
            ConnectionCheck::OfflineStrict => Self::OfflineStrict,
        }
    }
}

/// One tick's worth of sync state, pushed to the shell rather than polled —
/// the driver thread sleeps between ticks, so a poll would either be stale or
/// force it awake.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SyncStatusSnapshot {
    pub state: SyncState,
    pub mode: SyncMode,
    /// Badge count — events only, which is what "pending" means to a user.
    pub pending_events: u32,
    /// The flush gate: events plus tombstones, flags and enrollments.
    pub pending_work: u32,
    /// Whether the current local hour falls in the quiet-hours window.
    pub quiet: bool,
    /// The failure text from the last attempt, if it failed. Before this
    /// existed the reason only reached stderr, so a user saw "sync failing"
    /// with no way to learn why.
    ///
    /// The shell distinguishes exactly two failures by substring rather than
    /// by a structured error code: text containing "no API token configured"
    /// (see `sinus_core::sync::SyncEngine::bearer`) means the PHR API token
    /// has not been set and the user should be sent to Settings › PHR; text
    /// containing "keychain" (see `TokenError::Keychain`) means the Keychain
    /// read itself failed. This comment is the contract — do not add parsing
    /// or error-code plumbing in Rust for it.
    pub error: Option<String>,
    /// Epoch milliseconds of the last successful flush; `None` if none yet.
    pub last_success_epoch_ms: Option<i64>,
}

impl SyncStatusSnapshot {
    /// What `SyncController::status()` returns before the driver thread has
    /// completed its first tick.
    fn idle() -> Self {
        SyncStatusSnapshot {
            state: SyncState::Idle,
            mode: SyncMode::AutoBatch,
            pending_events: 0,
            pending_work: 0,
            quiet: false,
            error: None,
            last_success_epoch_ms: None,
        }
    }
}

/// Implemented in Swift to receive sync status pushes.
#[uniffi::export(foreign)]
pub trait SyncObserver: Send + Sync {
    /// Called on the driver thread, not the main thread — Swift implementations
    /// must hop to the main actor before touching UI state.
    fn on_status(&self, status: SyncStatusSnapshot);
}

/// Runs [`sinus_app::sync::SyncDriver`] on its own thread against its own
/// database connection, pushing every tick's result to a Swift-side
/// [`SyncObserver`].
///
/// Takes `Arc<AppleEngine>` rather than the raw config the engine was built
/// from, and holds onto it for as long as the controller lives: a
/// `SyncController` can then structurally not exist unless this process holds
/// the machine's `InstanceGuard` (owned by `AppleEngine`), so two shells can
/// never sync the same database concurrently, and dropping the caller's own
/// `Arc<AppleEngine>` while keeping the controller cannot release the guard
/// out from under it.
#[derive(uniffi::Object)]
pub struct SyncController {
    /// Kept alive only for its `InstanceGuard` — the controller opens its own
    /// `Store` connection below rather than sharing the engine's, since
    /// `Store` is not `Sync` and `SyncDriver::tick` needs `&mut Store`.
    _engine: Arc<AppleEngine>,
    /// The same object the driver thread reads from, so `set_token` /
    /// `clear_token` update the one cache the thread sees. A Swift caller that
    /// wrote the Keychain directly instead would leave that cache serving a
    /// stale token until relaunch.
    tokens: Arc<dyn TokenStore>,
    /// Wakes the driver thread immediately for a manual sync or a shutdown,
    /// rather than letting it sleep through the request until its next
    /// scheduled tick.
    wake: Arc<(Mutex<u64>, Condvar)>,
    manual_requested: Arc<AtomicBool>,
    quitting: Arc<AtomicBool>,
    /// The last snapshot the driver thread pushed, for a caller that reads
    /// `status()` before the first tick or between ticks.
    status: Arc<Mutex<SyncStatusSnapshot>>,
    /// Taken by `shutdown`; `None` once a shutdown has run, so a second call
    /// finds nothing left to join instead of panicking.
    thread: Mutex<Option<JoinHandle<()>>>,
}

#[uniffi::export]
impl SyncController {
    #[uniffi::constructor]
    pub fn new(
        engine: Arc<AppleEngine>,
        tokens: Arc<dyn TokenProvider>,
        observer: Arc<dyn SyncObserver>,
    ) -> Result<Arc<SyncController>, AppleEngineError> {
        let store = Store::open(&engine.database_path)?;
        let token_store: Arc<dyn TokenStore> = Arc::new(ForeignTokenStore::new(tokens));
        let wake = Arc::new((Mutex::new(0u64), Condvar::new()));
        let manual_requested = Arc::new(AtomicBool::new(false));
        let quitting = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(SyncStatusSnapshot::idle()));

        let handle = {
            let tokens = Arc::clone(&token_store);
            let wake = Arc::clone(&wake);
            let manual_requested = Arc::clone(&manual_requested);
            let quitting = Arc::clone(&quitting);
            let status = Arc::clone(&status);
            // The thread holds its own reference to the engine, not just the
            // controller does. `Drop` signals stop without joining, so the
            // thread can outlive the controller; without this the engine — and
            // with it the machine's `InstanceGuard` — could be released while
            // this thread was still writing to the database, letting another
            // shell take the machine mid-flush.
            let engine = Arc::clone(&engine);
            let publish = move |snapshot: SyncStatusSnapshot| {
                if let Ok(mut slot) = status.lock() {
                    *slot = snapshot.clone();
                }
                observer.on_status(snapshot);
            };
            std::thread::spawn(move || {
                run_sync_driver(
                    &engine,
                    store,
                    tokens,
                    publish,
                    wake,
                    manual_requested,
                    quitting,
                );
                drop(engine);
            })
        };

        Ok(Arc::new(SyncController {
            _engine: engine,
            tokens: token_store,
            wake,
            manual_requested,
            quitting,
            status,
            thread: Mutex::new(Some(handle)),
        }))
    }

    /// Ask for a flush now, regardless of schedule. Returns immediately; the
    /// result arrives via the observer.
    pub fn sync_now(&self) {
        self.manual_requested.store(true, Ordering::Relaxed);
        signal_wake(&self.wake);
    }

    /// Routes through the controller's `TokenStore` rather than letting Swift
    /// write the Keychain directly, so the `ForeignTokenStore` cache the
    /// driver thread reads from stays coherent instead of serving a stale
    /// token until relaunch.
    pub fn set_token(&self, token: String) -> Result<(), AppleEngineError> {
        self.tokens.set_token(&token)?;
        Ok(())
    }

    /// See [`Self::set_token`] — routes through the same store for the same reason.
    pub fn clear_token(&self) -> Result<(), AppleEngineError> {
        self.tokens.clear()?;
        Ok(())
    }

    pub fn has_token(&self) -> Result<bool, AppleEngineError> {
        Ok(self
            .tokens
            .get_token()?
            .is_some_and(|token| !token.is_empty()))
    }

    /// Validate the PHR connection live — Settings › PHR "Test connection".
    /// `has_token` above only ever proved a token was stored; this asks the
    /// server whether it is still good, using exactly the token the driver
    /// thread would (this controller's `ForeignTokenStore`), against exactly
    /// the settings that thread reads.
    ///
    /// Performs blocking network I/O (up to the HTTP client's 30-second
    /// timeout) — Swift must call this off the main thread.
    pub fn check_connection(&self) -> AppleConnectionCheck {
        let store = match Store::open(&self._engine.database_path) {
            Ok(store) => store,
            Err(error) => {
                // Opening the local database failed, not the network — still
                // "could not check" from the user's point of view, and
                // `Unreachable`'s free-text detail is the variant built for that.
                return AppleConnectionCheck::Unreachable {
                    detail: format!("could not open the local database: {error}"),
                };
            }
        };
        sinus_app::sync::check_connection(&store, Arc::clone(&self.tokens)).into()
    }

    /// The last snapshot pushed to the observer, for a view that appears after
    /// a tick rather than before it.
    pub fn status(&self) -> SyncStatusSnapshot {
        self.status
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_else(|_| SyncStatusSnapshot::idle())
    }

    /// Stop the driver thread and wait up to `timeout_ms` for it to finish its
    /// final flush. The deterministic counterpart to `Drop`, which signals stop
    /// but does not join.
    pub fn shutdown(&self, timeout_ms: u64) {
        self.quitting.store(true, Ordering::Relaxed);
        signal_wake(&self.wake);

        let Ok(mut slot) = self.thread.lock() else {
            return;
        };
        let Some(handle) = slot.take() else {
            // Already shut down — nothing left to join.
            return;
        };
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        // `JoinHandle` has no timed join, so poll `is_finished` instead of
        // blocking on `join` outright.
        while !handle.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        if handle.is_finished() {
            let _ = handle.join();
        }
        // Otherwise the deadline passed with a flush still in flight. Dropping
        // the handle here lets the thread finish in the background rather than
        // blocking the caller — typically the UI thread — indefinitely.
    }
}

impl Drop for SyncController {
    /// Signals the driver thread to stop but does not join it: `Drop` running
    /// on whatever thread drops the last `Arc` must not block on a flush that
    /// can take up to the HTTP client's 30-second timeout. `shutdown` is the
    /// deterministic, bounded way to stop and wait.
    fn drop(&mut self) {
        self.quitting.store(true, Ordering::Relaxed);
        signal_wake(&self.wake);
    }
}

/// The driver thread body: tick `SyncDriver` in a loop, `publish` each result to
/// the observer and the shared status cell, and sleep on `wake` between ticks.
/// Mirrors `apps/desktop/src/sync.rs::run_sync`; the difference is that state
/// reaches the shell via a push (`SyncObserver::on_status`) instead of a
/// shared-memory struct the UI polls.
fn run_sync_driver(
    engine: &AppleEngine,
    mut store: Store,
    tokens: Arc<dyn TokenStore>,
    publish: impl Fn(SyncStatusSnapshot),
    wake: Arc<(Mutex<u64>, Condvar)>,
    manual_requested: Arc<AtomicBool>,
    quitting: Arc<AtomicBool>,
) {
    let mut driver = SyncDriver::new(FlushPolicy::default(), tokens);
    let mut last_success_epoch_ms: Option<i64> = None;
    let mut observed = wake_generation(&wake);

    loop {
        let input = TickInput {
            manual: manual_requested.swap(false, Ordering::Relaxed),
            quitting: quitting.load(Ordering::Relaxed),
        };
        let output = driver.tick(&mut store, input);

        if let Some(outcome) = &output.flushed {
            last_success_epoch_ms = Some(Utc::now().timestamp_millis());
            // What was learned on another device has to reach the live matcher.
            if outcome.reload_enrollments {
                if let Err(error) = engine.reload_synced_enrollments() {
                    eprintln!("sync: could not reload the matcher: {error}");
                }
            }
        }

        let snapshot = SyncStatusSnapshot {
            state: output.state.into(),
            mode: output.mode.into(),
            pending_events: output.pending_events as u32,
            pending_work: output.pending_work as u32,
            quiet: output.quiet,
            error: output.error,
            last_success_epoch_ms,
        };
        publish(snapshot);

        if output.done {
            break;
        }
        if output.next_wait == Duration::ZERO {
            // A flush just succeeded; there may be more pending work to drain.
            continue;
        }
        observed = wait_for_wake(&wake, observed, output.next_wait);
    }
}

fn wake_generation(wake: &(Mutex<u64>, Condvar)) -> u64 {
    wake.0.lock().map_or(0, |generation| *generation)
}

fn signal_wake(wake: &(Mutex<u64>, Condvar)) {
    if let Ok(mut generation) = wake.0.lock() {
        *generation = generation.wrapping_add(1);
        wake.1.notify_one();
    }
}

fn wait_for_wake(wake: &(Mutex<u64>, Condvar), observed: u64, timeout: Duration) -> u64 {
    let (generation, condvar) = wake;
    let Ok(generation) = generation.lock() else {
        // Practically unreachable — nothing inside this lock can panic — but the
        // fallback still has to sleep. Returning straight away would turn a
        // poisoned mutex into a loop that ticks the driver as fast as it can,
        // hammering the database and the server instead of degrading quietly.
        std::thread::sleep(timeout);
        return observed;
    };
    if *generation != observed {
        return *generation;
    }
    condvar
        .wait_timeout_while(generation, timeout, |current| *current == observed)
        .map_or(observed, |(current, _)| *current)
}

fn check_timezone_offset(offset_minutes: i32) -> Result<(), AppleEngineError> {
    if (-1_439..=1_439).contains(&offset_minutes) {
        Ok(())
    } else {
        Err(AppleEngineError::InvalidArgument {
            message: "timezone offset must be between -1439 and 1439 minutes".to_string(),
        })
    }
}

fn timestamp(epoch_ms: i64) -> Result<DateTime<Utc>, AppleEngineError> {
    DateTime::from_timestamp_millis(epoch_ms).ok_or_else(|| AppleEngineError::InvalidArgument {
        message: format!("invalid epoch timestamp: {epoch_ms}"),
    })
}

fn event_counts(counts: &std::collections::HashMap<EventType, i64>) -> Vec<EventCount> {
    EventType::ALL
        .into_iter()
        .map(|event_type| EventCount {
            event_type: event_type.into(),
            count: counts.get(&event_type).copied().unwrap_or(0).max(0) as u64,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sinus_core::classify::embed::BandHeuristicEmbedder;

    #[derive(Debug)]
    struct TestModel;

    impl ModelRunner for TestModel {
        fn model_version(&self) -> Result<String, ModelError> {
            Ok("test-model@1".to_string())
        }

        fn infer(
            &self,
            log_mel: Vec<f32>,
            frames: u32,
            bands: u32,
            energy_peak: bool,
        ) -> Result<ModelOutput, ModelError> {
            let patch = MelPatch {
                frames: frames as usize,
                bands: bands as usize,
                data: log_mel,
            };
            let output = BandHeuristicEmbedder
                .embed(&patch, energy_peak)
                .map_err(|error| ModelError::Failed {
                    message: error.to_string(),
                })?;
            Ok(ModelOutput {
                audioset_scores: output.audioset_scores.unwrap(),
                embedding: output.embedding,
            })
        }
    }

    /// A private data directory per test: the engine takes a single-instance lock
    /// on the database's parent, so tests sharing one would contend.
    fn temp_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("sinus-apple-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn engine_in(dir: &std::path::Path) -> Result<Arc<AppleEngine>, AppleEngineError> {
        AppleEngine::new(
            AppleEngineConfig {
                database_path: dir.join("events.db").to_string_lossy().into_owned(),
                platform: ApplePlatform::Ios,
            },
            Arc::new(TestModel),
        )
    }

    fn temp_engine() -> (Arc<AppleEngine>, std::path::PathBuf) {
        let dir = temp_dir();
        let engine = engine_in(&dir).unwrap();
        (engine, dir)
    }

    #[test]
    fn battery_policy_defaults_on_and_round_trips() {
        let (engine, dir) = temp_engine();
        assert!(engine.pause_on_low_power().unwrap());
        engine.set_pause_on_low_power(false).unwrap();
        assert!(!engine.pause_on_low_power().unwrap());
        engine.set_pause_on_low_power(true).unwrap();
        assert!(engine.pause_on_low_power().unwrap());
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn bridge_rejects_an_impossible_timezone_offset() {
        let (engine, dir) = temp_engine();
        let error = engine.start_monitoring(0, 5_000).unwrap_err();
        assert!(error.to_string().contains("timezone offset"));
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn bridge_rejects_pcm_before_session_start() {
        let (engine, dir) = temp_engine();
        let error = engine.push_pcm_16k(vec![0.0; 800]).unwrap_err();
        assert!(error.to_string().contains("start a monitoring session"));
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_second_shell_on_the_same_machine_is_refused() {
        let dir = temp_dir();
        let first = engine_in(&dir).unwrap();
        assert!(matches!(
            engine_in(&dir),
            Err(AppleEngineError::AlreadyRunning)
        ));
        // Quitting the owner hands the machine back.
        drop(first);
        let second = engine_in(&dir).unwrap();
        drop(second);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn sensitivity_comes_from_the_shared_store_not_the_shell() {
        let dir = temp_dir();
        let engine = engine_in(&dir).unwrap();
        engine.set_sensitivity(0.8).unwrap();
        drop(engine);

        // A fresh launch must not reset what the user (or a PHR sync) chose.
        let engine = engine_in(&dir).unwrap();
        assert_eq!(
            engine
                .get_setting("sensitivity".to_string())
                .unwrap()
                .as_deref(),
            Some("0.8")
        );
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn bridge_session_emits_and_projects_an_event() {
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        let event = emit_one_event(&engine, now);

        assert!(matches!(event.event_type, AppleEventType::Cough));
        let history = engine
            .history(
                7,
                (now + chrono::Duration::minutes(1)).timestamp_millis(),
                0,
            )
            .unwrap();
        assert_eq!(
            history
                .today
                .iter()
                .find(|count| matches!(count.event_type, AppleEventType::Cough))
                .unwrap()
                .count,
            1
        );
        assert_eq!(history.recent_events.len(), 1);
        assert!(!history.recent_events[0].synced);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn history_recent_list_only_keeps_the_last_five_minutes() {
        let (engine, dir) = temp_engine();
        let occurred_at = Utc::now();
        emit_one_event(&engine, occurred_at);

        let inside = engine
            .history(
                7,
                (occurred_at + chrono::Duration::minutes(4)).timestamp_millis(),
                0,
            )
            .unwrap();
        assert_eq!(inside.recent_events.len(), 1);

        let expired = engine
            .history(
                7,
                (occurred_at + chrono::Duration::minutes(6)).timestamp_millis(),
                0,
            )
            .unwrap();
        assert!(expired.recent_events.is_empty());

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_event_that_left_the_recent_list_can_be_fixed_from_its_day() {
        let (engine, dir) = temp_engine();
        let occurred_at = "2026-07-23T12:00:00Z".parse::<DateTime<Utc>>().unwrap();
        let event = emit_one_event(&engine, occurred_at);
        let now = (occurred_at + chrono::Duration::days(1)).timestamp_millis();
        let list = |date: Option<&str>, event_type, keep_uuids, limit| {
            let query = DayQuery {
                date_iso8601: date.map(str::to_string),
                event_type,
                keep_uuids,
                limit,
            };
            engine.day_events(query, now, 0)
        };
        let history = engine.history(2, now, 0).unwrap();
        assert!(history.recent_events.is_empty());
        let date = Some(history.days[0].date_iso8601.as_str());

        let today = list(None, None, vec![], 10).unwrap();
        assert!(today.events.is_empty());
        assert_eq!(today.previous_date_iso8601.as_deref(), date);

        let day = list(date, None, vec![], 10).unwrap();
        assert_eq!(day.events[0].uuid, event.uuid);
        assert_eq!((day.days_ago, day.total, day.has_more), (1, 1, false));
        let cut = list(date, None, vec![], 0).unwrap();
        assert_eq!((cut.events.len(), cut.total, cut.has_more), (0, 1, true));

        engine.report_false_positive(event.uuid.clone()).unwrap();
        let day = list(date, Some(AppleEventType::Cough), vec![], 10).unwrap();
        assert!(day.events[0].false_positive);
        engine
            .recharacterize(event.uuid.clone(), AppleEventType::Sneeze)
            .unwrap();
        let coughs = |keep| list(date, Some(AppleEventType::Cough), keep, 10).unwrap();
        assert!(coughs(vec![]).events.is_empty());
        let kept = coughs(vec![event.uuid.clone()]);
        assert!(matches!(kept.events[0].event_type, AppleEventType::Sneeze));

        assert!(matches!(
            list(Some("yesterday"), None, vec![], 10),
            Err(AppleEngineError::InvalidArgument { .. })
        ));

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn history_lists_uncertain_events_for_review_until_judged() {
        use sinus_core::types::{DecisionUncertainty, RunnerUpClass, ScoreSource};
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        {
            let store = engine.reader().unwrap();
            for (uuid, margin) in [("clear", 0.9), ("contested", 0.05)] {
                store
                    .insert_event(&Event {
                        uuid: uuid.to_string(),
                        event_type: EventType::Cough,
                        occurred_at: now - chrono::Duration::days(1),
                        tz_offset_min: 0,
                        duration_ms: 500,
                        confidence: 0.95,
                        burst_count: 1,
                        peak_dbfs: None,
                        mean_dbfs: None,
                        noise_floor_dbfs: None,
                        uncertainty: Some(DecisionUncertainty {
                            win_source: ScoreSource::Native,
                            runner_up: Some(RunnerUpClass::Event(EventType::Sniffle)),
                            runner_up_score: Some(0.95 - margin),
                            margin: Some(margin),
                        }),
                        model_version: "test@0".to_string(),
                        source: Source::DesktopMac,
                        device_id: "dev".to_string(),
                        uploaded_at: None,
                        deleted: false,
                        false_positive_at: None,
                        corrected_to: None,
                        corrected_at: None,
                        reject_count: 0,
                        rejected_at: None,
                    })
                    .unwrap();
            }
        }
        let needs_review = || {
            engine
                .history(7, now.timestamp_millis(), 0)
                .unwrap()
                .needs_review
        };

        let listed = needs_review();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].event.uuid, "contested");
        assert_eq!(listed[0].explanation, "close call with sniffle");

        engine.confirm_event("contested".to_string()).unwrap();
        assert!(needs_review().is_empty());

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Drives a synthetic session that produces exactly one detected cough, and
    /// returns it — the starting point for every test that needs a real,
    /// persisted row rather than a hand-built one.
    fn emit_one_event(engine: &Arc<AppleEngine>, now: DateTime<Utc>) -> AppleEvent {
        engine.start_monitoring(now.timestamp_millis(), 0).unwrap();
        let mut signal = sinus_core::synth::white_noise(16_000, 0.003, 1);
        signal.extend(sinus_core::synth::sine(32_000, 16_000, 300.0, 0.6));
        signal.extend(sinus_core::synth::white_noise(16_000, 0.003, 2));
        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk.to_vec()).unwrap());
        }
        emitted.extend(engine.stop_monitoring().unwrap());
        assert_eq!(emitted.len(), 1);
        emitted.into_iter().next().unwrap()
    }

    /// Poll as Swift does, feeding quiet audio meanwhile.
    fn missed_sound(engine: &Arc<AppleEngine>, class: AppleEventType) -> MissedSoundResult {
        let mut reply = engine.report_missed_sound(class).unwrap();
        for seed in 0..20 {
            match reply {
                MissedSoundReply::Finished { result } => return result,
                MissedSoundReply::Listening { retry_after_ms } => assert!(retry_after_ms > 0),
            }
            let quiet = sinus_core::synth::white_noise(3_200, 0.003, seed);
            engine.push_pcm_16k(quiet).unwrap();
            reply = engine.missed_sound_reply().unwrap();
        }
        panic!("no answer after four seconds of audio");
    }

    #[test]
    fn a_missed_sound_is_logged_corrected_and_undone_over_the_bridge() {
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        let off = missed_sound(&engine, AppleEventType::Cough);
        assert!(off.message.contains("microphone is off"));
        assert!(!off.history_changed && !off.training_changed && !off.sync_required);
        assert_eq!(off.undo_event_uuid, None);

        // The tone is detected as a cough, still an open session when tapped.
        let started = now.timestamp_millis() - 60_000;
        engine.start_monitoring(started, 0).unwrap();
        let mut signal = sinus_core::synth::white_noise(32_000, 0.003, 1);
        signal.extend(sinus_core::synth::sine(6_400, 16_000, 300.0, 0.6));
        assert!(engine.push_pcm_16k(signal).unwrap().is_empty());
        let corrected = missed_sound(&engine, AppleEventType::Hawk);
        assert!(corrected.history_changed && corrected.training_changed);
        assert!(corrected.sync_required);
        let detected = corrected.undo_event_uuid.unwrap();
        let events = engine.history(1, now.timestamp_millis(), 0).unwrap();
        assert_eq!(events.recent_events.len(), 1);
        assert_eq!(events.recent_events[0].uuid, detected);

        // With the detection deleted the sound counts as missed after all.
        engine
            .lock()
            .unwrap()
            .store()
            .mark_deleted(&detected)
            .unwrap();
        let logged = missed_sound(&engine, AppleEventType::Sniffle);
        let reported = logged.undo_event_uuid.unwrap();
        assert_ne!(reported, detected);
        let undone = engine.undo_missed_sound(reported.clone()).unwrap();
        assert!(undone.history_changed && undone.training_changed && undone.sync_required);
        assert_eq!(undone.undo_event_uuid, None);
        let events = engine.history(1, now.timestamp_millis(), 0).unwrap();
        assert!(events.recent_events.is_empty());

        // The events list can undo it too, and says that the event is gone.
        let logged = missed_sound(&engine, AppleEventType::Sniffle);
        let removed = engine.clear_flag(logged.undo_event_uuid.unwrap()).unwrap();
        assert!(removed.event_changed && removed.event_removed);
        assert!(engine.stop_monitoring().unwrap().is_empty());
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn reporting_an_unknown_uuid_is_distinguishable_from_a_real_failure() {
        let (engine, dir) = temp_engine();
        assert!(matches!(
            engine.report_false_positive("not-a-real-uuid".to_string()),
            Err(AppleEngineError::NotFound { uuid }) if uuid == "not-a-real-uuid"
        ));
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn recharacterize_updates_the_effective_type_and_keeps_the_audit_trail() {
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        let event = emit_one_event(&engine, now);
        assert!(matches!(event.event_type, AppleEventType::Cough));

        let result = engine
            .recharacterize(event.uuid.clone(), AppleEventType::Sniffle)
            .unwrap();

        assert!(matches!(result.event.event_type, AppleEventType::Sniffle));
        assert!(matches!(
            result.event.original_event_type,
            AppleEventType::Cough
        ));
        assert!(matches!(
            result.event.corrected_to,
            Some(AppleEventType::Sniffle)
        ));
        assert!(result.event_changed);
        assert!(result.classifier_changed);
        assert!(result.sync_required);
        assert!(matches!(result.effect, AppleTrainingEffect::Applied));
        assert!(matches!(
            result.progress,
            Some(AppleTrainingProgress {
                event_type: AppleEventType::Sniffle,
                positive_count: 1,
                activation_threshold,
            })
                if activation_threshold
                    == sinus_core::classify::proto::MIN_POSITIVE_EXAMPLES as u32
        ));

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn clear_flag_after_a_report_restores_the_event() {
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        let event = emit_one_event(&engine, now);

        let reported = engine.report_false_positive(event.uuid.clone()).unwrap();
        assert!(reported.event.false_positive);

        let restored = engine.clear_flag(event.uuid.clone()).unwrap();
        assert!(!restored.event.false_positive);
        assert!(restored.event_changed);
        assert!(restored.classifier_changed);
        assert!(restored.sync_required);
        assert!(matches!(restored.effect, AppleTrainingEffect::Removed));
        assert!(restored.progress.is_none());

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn confirm_event_marks_the_event_confirmed_until_undone() {
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        let event = emit_one_event(&engine, now);

        let confirmed = engine.confirm_event(event.uuid.clone()).unwrap();
        assert!(confirmed.event.confirmed);
        let history = engine
            .history(
                7,
                (now + chrono::Duration::minutes(1)).timestamp_millis(),
                0,
            )
            .unwrap();
        assert!(history.recent_events[0].confirmed);

        let undone = engine.clear_flag(event.uuid.clone()).unwrap();
        assert!(!undone.event.confirmed);
        let history = engine
            .history(
                7,
                (now + chrono::Duration::minutes(1)).timestamp_millis(),
                0,
            )
            .unwrap();
        assert!(!history.recent_events[0].confirmed);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn feedback_insert_replacement_and_removal_each_reload_the_live_matcher() {
        let (engine, dir) = temp_engine();
        let event = emit_one_event(&engine, Utc::now());

        let confirmed = engine.confirm_event(event.uuid.clone()).unwrap();
        assert!(confirmed.classifier_changed);
        assert!(matches!(confirmed.effect, AppleTrainingEffect::Applied));
        assert_eq!(engine.feedback_reload_count.load(Ordering::Relaxed), 1);

        let repeated = engine.confirm_event(event.uuid.clone()).unwrap();
        assert!(!repeated.event_changed);
        assert!(!repeated.classifier_changed);
        assert!(repeated.sync_required, "nothing has been uploaded yet");
        assert!(matches!(repeated.effect, AppleTrainingEffect::Unchanged));
        assert_eq!(engine.feedback_reload_count.load(Ordering::Relaxed), 1);

        let corrected = engine
            .recharacterize(event.uuid.clone(), AppleEventType::Sniffle)
            .unwrap();
        assert!(corrected.classifier_changed);
        assert!(matches!(corrected.effect, AppleTrainingEffect::Applied));
        assert_eq!(engine.feedback_reload_count.load(Ordering::Relaxed), 2);

        let removed = engine.clear_flag(event.uuid.clone()).unwrap();
        assert!(removed.classifier_changed);
        assert!(matches!(removed.effect, AppleTrainingEffect::Removed));
        assert_eq!(engine.feedback_reload_count.load(Ordering::Relaxed), 3);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn training_groups_feedback_as_one_provenance_unit() {
        let (engine, dir) = temp_engine();
        let event = emit_one_event(&engine, Utc::now());

        engine
            .recharacterize(event.uuid.clone(), AppleEventType::Sniffle)
            .unwrap();
        let training = engine.training().unwrap();
        assert_eq!(training.groups.len(), 1);
        let group = &training.groups[0];
        assert_eq!(group.group_id, event.uuid);
        assert!(matches!(
            group.provenance,
            EnrollmentProvenance::CorrectedEvent
        ));
        assert!(matches!(group.event_type, AppleEventType::Sniffle));
        assert!(matches!(
            group.original_event_type,
            Some(AppleEventType::Cough)
        ));

        let removed = engine.remove_training_group(event.uuid.clone()).unwrap();
        assert_eq!(removed.groups_changed, 1);
        assert!(removed.classifier_changed);
        assert!(removed.sync_required);
        assert!(engine.training().unwrap().groups.is_empty());

        engine.confirm_event(event.uuid.clone()).unwrap();
        let cleared = engine.remove_all_feedback_training().unwrap();
        assert_eq!(cleared.groups_changed, 1);
        assert!(cleared.classifier_changed);
        assert!(cleared.sync_required);
        assert!(engine.training().unwrap().groups.is_empty());

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn remove_training_group_deletes_the_guided_take_it_names() {
        let (engine, dir) = temp_engine();
        engine
            .enroll_take(
                AppleEventType::Hawk,
                vec![0.2; sinus_app::teach::TEACH_TAKE_SAMPLES],
            )
            .unwrap();
        let training = engine.training().unwrap();
        assert_eq!(training.groups.len(), 1);
        let group_id = training.groups[0].group_id.clone();
        assert!(group_id.starts_with("guided:"));
        let reloads_before = engine.feedback_reload_count.load(Ordering::Relaxed);

        let removed = engine.remove_training_group(group_id).unwrap();
        assert_eq!(removed.groups_changed, 1);
        assert!(removed.classifier_changed);
        assert!(
            !removed.sync_required,
            "the take was never synced, so there is no tombstone to push"
        );
        assert!(engine.training().unwrap().groups.is_empty());
        assert_eq!(
            engine.feedback_reload_count.load(Ordering::Relaxed),
            reloads_before + 1,
            "the live matcher must drop the deleted take's prototype"
        );

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn remove_training_group_rejects_an_id_it_never_advertised() {
        let (engine, dir) = temp_engine();

        assert!(matches!(
            engine.remove_training_group("guided:999999".to_string()),
            Err(AppleEngineError::NotFound { uuid }) if uuid == "guided:999999"
        ));
        assert!(matches!(
            engine.remove_training_group("not-a-real-uuid".to_string()),
            Err(AppleEngineError::NotFound { uuid }) if uuid == "not-a-real-uuid"
        ));

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn monitored_hours_follow_audio_across_teaching_pauses_and_relaunch() {
        let (engine, dir) = temp_engine();
        let start = "2026-07-23T12:00:00Z"
            .parse::<DateTime<Utc>>()
            .unwrap()
            .timestamp_millis();
        let history = |engine: &AppleEngine| engine.history(1, start + 3_600_000, 0).unwrap();
        let seconds = |engine: &AppleEngine| history(engine).monitored_hours * 3600.0;
        assert_eq!(seconds(&engine), 0.0);
        assert_eq!(
            history(&engine)
                .congestion_score_per_monitored_hour
                .to_bits(),
            0
        );
        engine.start_monitoring(start, 0).unwrap();
        assert_eq!(seconds(&engine), 0.0);
        engine.push_pcm_16k(vec![0.0; 16_000]).unwrap();
        // History must not wait for the inference lock, even during a live session.
        {
            let _guard = engine.lock().unwrap();
            assert_eq!(seconds(&engine), 1.0);
        }
        engine.begin_teach_take().unwrap();
        engine.push_pcm_16k(vec![0.0; 32_000]).unwrap();
        engine.cancel_teach_take().unwrap();
        engine.push_pcm_16k(vec![0.0; 16_000]).unwrap();
        engine.stop_monitoring().unwrap();
        assert_eq!(seconds(&engine), 2.0);
        engine.start_monitoring(start + 1_800_000, 0).unwrap();
        engine.push_pcm_16k(vec![0.0; 32_000]).unwrap();
        engine.stop_monitoring().unwrap();
        drop(engine);
        let reopened = engine_in(&dir).unwrap();
        assert_eq!(seconds(&reopened), 4.0);
        drop(reopened);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn monitored_hours_split_at_the_viewers_local_midnight() {
        let (engine, dir) = temp_engine();
        let midnight = "2026-07-23T07:00:00Z"
            .parse::<DateTime<Utc>>()
            .unwrap()
            .timestamp_millis();
        engine.start_monitoring(midnight - 1000, 0).unwrap();
        engine.push_pcm_16k(vec![0.0; 48_000]).unwrap();
        let seconds =
            |now, offset| engine.history(1, now, offset).unwrap().monitored_hours * 3600.0;
        assert_eq!(seconds(midnight, -420), 0.0);
        assert_eq!(seconds(midnight + 1000, -420), 1.0);
        assert_eq!(seconds(midnight + 2000, -420), 2.0);
        assert_eq!(seconds(midnight + 2000, 0), 3.0);
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A take loud enough for `loudest_patch` to select, exactly
    /// `teach_take_samples()` long.
    fn take_signal(hz: f32) -> Vec<f32> {
        sinus_core::synth::sine(teach_take_samples() as usize, 16_000, hz, 0.6)
    }

    fn save_take(engine: &AppleEngine, hz: f32) -> TeachResult {
        let outcome = engine.enroll_take(AppleEventType::Hawk, take_signal(hz));
        match outcome.unwrap() {
            TeachOutcome::Saved { result } => result,
            TeachOutcome::NearDuplicate { duplicate } => panic!("{}", duplicate.question),
        }
    }

    #[test]
    fn a_near_duplicate_take_is_asked_about_before_it_is_stored() {
        let (engine, dir) = temp_engine();
        let takes = || engine.training().unwrap().groups.len();
        let repeat = || {
            let outcome = engine.enroll_take(AppleEventType::Hawk, take_signal(300.0));
            match outcome.unwrap() {
                TeachOutcome::Saved { result } => panic!("saved without asking: {result:?}"),
                TeachOutcome::NearDuplicate { duplicate } => duplicate,
            }
        };
        assert_eq!(save_take(&engine, 300.0).note, None);

        let duplicate = repeat();
        assert!(matches!(duplicate.event_type, AppleEventType::Hawk));
        assert!(duplicate.similarity > 0.98);
        assert_eq!(takes(), 1);
        engine.discard_duplicate_take().unwrap();
        assert!(engine
            .resolve_duplicate_take(DuplicateChoice::KeepBoth)
            .is_err());
        assert_eq!(takes(), 1);

        repeat();
        let kept = engine
            .resolve_duplicate_take(DuplicateChoice::KeepBoth)
            .unwrap();
        assert_eq!(kept.examples, 1);
        assert!(kept.note.is_some());
        assert_eq!(takes(), 2);

        // Resetting the class withdraws the question.
        repeat();
        engine.delete_class_training(AppleEventType::Hawk).unwrap();
        assert!(engine
            .resolve_duplicate_take(DuplicateChoice::Replace)
            .is_err());

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn enroll_take_rejects_the_wrong_sample_count() {
        let (engine, dir) = temp_engine();
        let error = engine
            .enroll_take(AppleEventType::Hawk, vec![0.0; 100])
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(&teach_take_samples().to_string()),
            "expected message to name the expected count, got: {message}"
        );
        assert!(
            message.contains("100"),
            "expected message to name the actual count, got: {message}"
        );
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_fresh_engine_reports_every_class_untrained() {
        let (engine, dir) = temp_engine();
        let training = engine.training().unwrap();
        assert_eq!(training.negative_count, 0);
        assert_eq!(training.classes.len(), EventType::ALL.len());
        for class in &training.classes {
            assert!(matches!(class.status, TrainingStatus::Untrained));
            assert!(class.takes.is_empty());
        }
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn enrolling_takes_moves_a_class_off_untrained() {
        let (engine, dir) = temp_engine();

        let first = save_take(&engine, 300.0);
        assert_eq!(first.examples, 1);
        let second = save_take(&engine, 600.0);
        assert_eq!(second.examples, 2);
        let third = save_take(&engine, 1000.0);
        assert_eq!(third.examples, 3);

        let training = engine.training().unwrap();
        for class in &training.classes {
            match class.event_type {
                AppleEventType::Hawk => {
                    assert_eq!(class.takes.len(), 3);
                    assert!(!matches!(class.status, TrainingStatus::Untrained));
                }
                _ => assert!(matches!(class.status, TrainingStatus::Untrained)),
            }
        }

        let removed = engine.delete_class_training(AppleEventType::Hawk).unwrap();
        assert_eq!(removed, 3);
        let training = engine.training().unwrap();
        let hawk = training
            .classes
            .iter()
            .find(|class| matches!(class.event_type, AppleEventType::Hawk))
            .unwrap();
        assert!(matches!(hawk.status, TrainingStatus::Untrained));
        assert!(hawk.takes.is_empty());

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_take_in_progress_suppresses_persistence_until_cancelled() {
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        engine.start_monitoring(now.timestamp_millis(), 0).unwrap();

        engine.begin_teach_take().unwrap();
        let mut signal = sinus_core::synth::white_noise(16_000, 0.003, 1);
        signal.extend(sinus_core::synth::sine(32_000, 16_000, 300.0, 0.6));
        signal.extend(sinus_core::synth::white_noise(16_000, 0.003, 2));
        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk.to_vec()).unwrap());
        }
        assert!(emitted.is_empty());

        engine.cancel_teach_take().unwrap();
        let event = emit_one_event(&engine, now + chrono::Duration::seconds(10));
        assert!(matches!(event.event_type, AppleEventType::Cough));

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn quiet_hours_round_trip_and_reject_bad_hours() {
        let (engine, dir) = temp_engine();
        assert!(engine.quiet_hours().unwrap().is_none());

        engine
            .set_quiet_hours(Some(QuietHours {
                start_hour: 22,
                end_hour: 7,
            }))
            .unwrap();
        assert_eq!(
            engine.quiet_hours().unwrap(),
            Some(QuietHours {
                start_hour: 22,
                end_hour: 7
            })
        );

        // `start == end` is the documented "disabled" encoding, not a
        // zero-length window.
        engine
            .set_quiet_hours(Some(QuietHours {
                start_hour: 9,
                end_hour: 9,
            }))
            .unwrap();
        assert!(engine.quiet_hours().unwrap().is_none());

        let error = engine
            .set_quiet_hours(Some(QuietHours {
                start_hour: 24,
                end_hour: 7,
            }))
            .unwrap_err();
        assert!(matches!(error, AppleEngineError::InvalidArgument { .. }));

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn set_pause_validates_kind_and_deadline_pairing() {
        let (engine, dir) = temp_engine();

        assert!(matches!(
            engine.set_pause(PauseKind::Timed, None),
            Err(AppleEngineError::InvalidArgument { .. })
        ));
        assert!(matches!(
            engine.set_pause(PauseKind::Indefinite, Some(1)),
            Err(AppleEngineError::InvalidArgument { .. })
        ));
        assert!(matches!(
            engine.set_pause(PauseKind::Running, Some(1)),
            Err(AppleEngineError::InvalidArgument { .. })
        ));

        let now = Utc::now();
        let future = (now + chrono::Duration::hours(1)).timestamp_millis();
        engine.set_pause(PauseKind::Timed, Some(future)).unwrap();
        let snapshot = engine.pause().unwrap();
        assert!(matches!(snapshot.kind, PauseKind::Timed));
        assert_eq!(snapshot.until_epoch_ms, Some(future));
        assert!(snapshot.paused);

        let past = (now - chrono::Duration::hours(1)).timestamp_millis();
        engine.set_pause(PauseKind::Timed, Some(past)).unwrap();
        let snapshot = engine.pause().unwrap();
        assert!(matches!(snapshot.kind, PauseKind::Timed));
        assert!(!snapshot.paused);

        engine.set_pause(PauseKind::Running, None).unwrap();
        let snapshot = engine.pause().unwrap();
        assert!(matches!(snapshot.kind, PauseKind::Running));
        assert!(!snapshot.paused);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_pause_survives_a_relaunch() {
        let dir = temp_dir();
        let engine = engine_in(&dir).unwrap();
        engine.set_pause(PauseKind::Indefinite, None).unwrap();
        drop(engine);

        // The `pause_until` row is device-local settings, not session state —
        // this is the whole point of storing it rather than holding it in
        // memory, so a relaunch mid-pause does not silently resume capture.
        let engine = engine_in(&dir).unwrap();
        let snapshot = engine.pause().unwrap();
        assert!(matches!(snapshot.kind, PauseKind::Indefinite));
        assert!(snapshot.paused);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn phr_settings_default_and_round_trip_through_a_relaunch() {
        let dir = temp_dir();
        let engine = engine_in(&dir).unwrap();
        let defaults = engine.phr_settings().unwrap();
        // A fresh install defaults to the production PHR root rather than an
        // empty field; `patient_id` (asserted below) is what actually gates
        // sync for an unconfigured install, not this URL.
        assert_eq!(defaults.server_url, sinus_app::settings::DEFAULT_SERVER_URL);
        assert_eq!(defaults.patient_id, None);
        assert!(matches!(defaults.mode, SyncMode::AutoBatch));
        assert!(!defaults.device_id.is_empty());

        engine
            .set_server_url("https://phr.example".to_string())
            .unwrap();
        engine.set_patient_id(Some(42)).unwrap();
        engine.set_sync_mode(SyncMode::OfflineFirst).unwrap();
        drop(engine);

        // A shell must not reset settings a previous launch (or the user) chose.
        let engine = engine_in(&dir).unwrap();
        let settings = engine.phr_settings().unwrap();
        assert_eq!(settings.server_url, "https://phr.example");
        assert_eq!(settings.patient_id, Some(42));
        assert!(matches!(settings.mode, SyncMode::OfflineFirst));
        assert_eq!(settings.device_id, defaults.device_id);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn status_on_a_fresh_engine_reports_defaults() {
        let (engine, dir) = temp_engine();
        let status = engine.status().unwrap();
        assert!(!status.monitoring);
        assert!(!status.calibrating);
        assert!(!status.gate_open);
        assert_eq!(status.short_floor_dbfs, -60.0);
        assert_eq!(status.ambient_floor_dbfs, -60.0);
        assert_eq!(status.effective_floor_dbfs, -60.0);
        assert_eq!(status.current_rms_dbfs, -60.0);
        assert_eq!(status.last_heard_epoch_ms, None);
        assert_eq!(status.sensitivity, sinus_app::settings::DEFAULT_SENSITIVITY);
        assert!(matches!(status.pause.kind, PauseKind::Running));
        assert!(!status.pause.paused);
        assert!(status.quiet_hours.is_none());
        assert!(!status.in_quiet_hours);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn macos_status_exposes_live_calibration_and_floor_diagnostics() {
        let dir = temp_dir();
        let engine = AppleEngine::new(
            AppleEngineConfig {
                database_path: dir.join("events.db").to_string_lossy().into_owned(),
                platform: ApplePlatform::Macos,
            },
            Arc::new(TestModel),
        )
        .unwrap();
        assert!(!engine.status().unwrap().calibrating);
        engine
            .start_monitoring(Utc::now().timestamp_millis(), 0)
            .unwrap();
        assert!(engine.status().unwrap().calibrating);

        engine
            .push_pcm_16k(sinus_core::synth::white_noise(16_000, 0.003, 241))
            .unwrap();
        let status = engine.status().unwrap();
        assert!(!status.calibrating);
        assert!(status.ambient_floor_dbfs < -45.0);
        assert_eq!(status.effective_floor_dbfs, status.ambient_floor_dbfs);

        engine.stop_monitoring().unwrap();
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn status_reports_the_gate_opening_from_a_real_session() {
        let (engine, dir) = temp_engine();
        let now = Utc::now();
        emit_one_event(&engine, now);

        let status = engine.status().unwrap();
        assert!(status.last_heard_epoch_ms.is_some());
        // The mic is closed again, but "last heard" is history, not live state.
        assert!(!status.gate_open);

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// `is_monitoring` and `status().monitoring` read a mirror of the engine's
    /// own flag rather than the engine itself, so that a UI poll never waits on
    /// the audio thread. A mirror can drift; this checks it does not.
    #[test]
    fn the_published_monitoring_flag_tracks_the_engine() {
        let (engine, dir) = temp_engine();
        assert!(!engine.is_monitoring().unwrap());

        engine
            .start_monitoring(Utc::now().timestamp_millis(), 0)
            .unwrap();
        assert!(engine.is_monitoring().unwrap());
        assert!(engine.status().unwrap().monitoring);
        assert_eq!(
            engine.is_monitoring().unwrap(),
            engine.lock().unwrap().is_monitoring()
        );

        engine.stop_monitoring().unwrap();
        assert!(!engine.is_monitoring().unwrap());
        assert!(!engine.status().unwrap().monitoring);
        assert_eq!(
            engine.is_monitoring().unwrap(),
            engine.lock().unwrap().is_monitoring()
        );

        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    // --- Sync bridge ----------------------------------------------------

    use std::sync::atomic::AtomicUsize;

    /// A `TokenProvider` over an in-memory cell, counting `get_token` calls so
    /// tests can assert `ForeignTokenStore` actually caches rather than
    /// forwarding every read.
    #[derive(Debug, Default)]
    struct TestTokenProvider {
        token: Mutex<Option<String>>,
        get_calls: AtomicUsize,
        fail_writes: AtomicBool,
    }

    impl TestTokenProvider {
        fn new(initial: Option<&str>) -> Self {
            TestTokenProvider {
                token: Mutex::new(initial.map(str::to_string)),
                get_calls: AtomicUsize::new(0),
                fail_writes: AtomicBool::new(false),
            }
        }
    }

    impl TokenProvider for TestTokenProvider {
        fn get_token(&self) -> Result<Option<String>, TokenError> {
            self.get_calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.token.lock().unwrap().clone())
        }

        fn set_token(&self, token: String) -> Result<(), TokenError> {
            if self.fail_writes.load(Ordering::Relaxed) {
                return Err(TokenError::Keychain {
                    message: "write denied".to_string(),
                });
            }
            *self.token.lock().unwrap() = Some(token);
            Ok(())
        }

        fn clear_token(&self) -> Result<(), TokenError> {
            if self.fail_writes.load(Ordering::Relaxed) {
                return Err(TokenError::Keychain {
                    message: "write denied".to_string(),
                });
            }
            *self.token.lock().unwrap() = None;
            Ok(())
        }
    }

    /// A `SyncObserver` that records every pushed snapshot for later inspection.
    #[derive(Debug, Default)]
    struct TestObserver {
        snapshots: Mutex<Vec<SyncStatusSnapshot>>,
    }

    impl SyncObserver for TestObserver {
        fn on_status(&self, status: SyncStatusSnapshot) {
            self.snapshots.lock().unwrap().push(status);
        }
    }

    impl TestObserver {
        fn count(&self) -> usize {
            self.snapshots.lock().unwrap().len()
        }
    }

    #[test]
    fn foreign_token_store_caches_reads_and_absorbs_a_write() {
        let provider = Arc::new(TestTokenProvider::new(Some("first")));
        let store = ForeignTokenStore::new(Arc::clone(&provider) as Arc<dyn TokenProvider>);

        // The important assertion: three reads, one provider call.
        assert_eq!(store.get_token().unwrap().as_deref(), Some("first"));
        assert_eq!(store.get_token().unwrap().as_deref(), Some("first"));
        assert_eq!(store.get_token().unwrap().as_deref(), Some("first"));
        assert_eq!(provider.get_calls.load(Ordering::Relaxed), 1);

        store.set_token("second").unwrap();
        assert_eq!(store.get_token().unwrap().as_deref(), Some("second"));
        // The write updated the cache directly; no extra provider read needed.
        assert_eq!(provider.get_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn foreign_token_store_caches_an_absent_token() {
        let provider = Arc::new(TestTokenProvider::new(None));
        let store = ForeignTokenStore::new(Arc::clone(&provider) as Arc<dyn TokenProvider>);

        assert_eq!(store.get_token().unwrap(), None);
        assert_eq!(store.get_token().unwrap(), None);
        assert_eq!(provider.get_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_failed_write_leaves_the_cache_untouched() {
        let provider = Arc::new(TestTokenProvider::new(Some("old")));
        let store = ForeignTokenStore::new(Arc::clone(&provider) as Arc<dyn TokenProvider>);
        assert_eq!(store.get_token().unwrap().as_deref(), Some("old"));

        provider.fail_writes.store(true, Ordering::Relaxed);
        assert!(store.set_token("new").is_err());

        // The failed write must not have poisoned the cache with the rejected
        // value, and reading it back must not have cost a second provider call.
        assert_eq!(store.get_token().unwrap().as_deref(), Some("old"));
        assert_eq!(provider.get_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn sync_controller_token_round_trip_and_repeated_shutdown() {
        let (engine, dir) = temp_engine();
        let provider: Arc<dyn TokenProvider> = Arc::new(TestTokenProvider::new(None));
        let observer: Arc<dyn SyncObserver> = Arc::new(TestObserver::default());
        let controller = SyncController::new(engine, provider, observer).unwrap();

        assert!(!controller.has_token().unwrap());
        controller.set_token("a-token".to_string()).unwrap();
        assert!(controller.has_token().unwrap());
        controller.clear_token().unwrap();
        assert!(!controller.has_token().unwrap());

        controller.shutdown(2_000);
        // A second shutdown, after the thread has already stopped, must not panic.
        controller.shutdown(2_000);

        let _ = std::fs::remove_dir_all(dir);
    }

    /// No network: a fresh engine has the default (non-empty) server URL but
    /// no patient id, so `check_connection` must report that specific
    /// missing ingredient rather than attempting a request.
    #[test]
    fn check_connection_reports_a_missing_ingredient_without_touching_the_network() {
        let (engine, dir) = temp_engine();
        let provider: Arc<dyn TokenProvider> = Arc::new(TestTokenProvider::new(None));
        let observer: Arc<dyn SyncObserver> = Arc::new(TestObserver::default());
        let controller = SyncController::new(Arc::clone(&engine), provider, observer).unwrap();

        match controller.check_connection() {
            AppleConnectionCheck::NoPatientId => {}
            other => panic!("expected NoPatientId, got {other:?}"),
        }

        controller.shutdown(2_000);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The one case an FFI-level test can exercise without a real network: a
    /// closed local port, so the probe fails fast with connection-refused
    /// instead of hanging on the client's 30-second timeout.
    #[test]
    fn check_connection_is_unreachable_against_a_closed_port() {
        let (engine, dir) = temp_engine();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        engine.set_server_url(url).unwrap();
        engine.set_patient_id(Some(7)).unwrap();

        let provider: Arc<dyn TokenProvider> = Arc::new(TestTokenProvider::new(Some("secret")));
        let observer: Arc<dyn SyncObserver> = Arc::new(TestObserver::default());
        let controller = SyncController::new(Arc::clone(&engine), provider, observer).unwrap();

        match controller.check_connection() {
            AppleConnectionCheck::Unreachable { .. } => {}
            other => panic!("expected Unreachable, got {other:?}"),
        }

        controller.shutdown(2_000);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Feedback given on another device changes the matcher that is already running,
    /// and only when there is something new in it.
    #[test]
    fn feedback_pulled_from_the_phr_reloads_the_live_matcher_once() {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}", server.server_addr());
        let stop = Arc::new(AtomicBool::new(false));
        let serving = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let Ok(Some(request)) = server.recv_timeout(Duration::from_millis(20)) else {
                        continue;
                    };
                    let is_feedback = request.url().ends_with("/sinus-event-feedback");
                    let body = r#"{"sinus_event_feedback":[{
                        "source_event_uuid":"11111111-2222-4333-8444-555555555555",
                        "event_type":"cough","state":"confirmed","target_class":null,
                        "embedding":"AACAPwAAAAA=","embedding_dim":2,
                        "model_version":"model@1","peak_dbfs":null,"mean_dbfs":null,
                        "noise_floor_dbfs":null,"capture_device_id":"phone",
                        "actor_device_id":"phone","server_revision":1,
                        "feedback_updated_at":"2026-07-01T09:00:00.000000Z"}]}"#;
                    let response = if is_feedback {
                        tiny_http::Response::from_string(body)
                    } else {
                        tiny_http::Response::from_string("{}").with_status_code(404)
                    };
                    request.respond(response).ok();
                }
            })
        };

        let (engine, dir) = temp_engine();
        engine.set_server_url(url).unwrap();
        engine.set_patient_id(Some(7)).unwrap();
        let controller = SyncController::new(
            Arc::clone(&engine),
            Arc::new(TestTokenProvider::new(Some("secret"))),
            Arc::new(TestObserver::default()),
        )
        .unwrap();

        let flush = || {
            let before = controller.status().last_success_epoch_ms;
            controller.sync_now();
            let deadline = Instant::now() + Duration::from_secs(5);
            while controller.status().last_success_epoch_ms == before {
                assert!(Instant::now() < deadline, "{:?}", controller.status());
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        flush();
        assert_eq!(engine.feedback_reload_count.load(Ordering::Relaxed), 1);
        assert_eq!(engine.training().unwrap().groups.len(), 1);
        flush();
        assert_eq!(engine.feedback_reload_count.load(Ordering::Relaxed), 1);

        controller.shutdown(2_000);
        stop.store(true, Ordering::Relaxed);
        serving.join().unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Before the driver thread has run a tick with real PHR settings
    /// configured, its output is indistinguishable from the seeded idle
    /// default — no server URL means no flush is ever attempted — so this
    /// holds whether or not a tick has actually landed by the time `status()`
    /// is called, without asserting on any network outcome.
    #[test]
    fn status_never_panics_and_starts_idle() {
        let (engine, dir) = temp_engine();
        let provider: Arc<dyn TokenProvider> = Arc::new(TestTokenProvider::new(None));
        let observer: Arc<dyn SyncObserver> = Arc::new(TestObserver::default());
        let controller = SyncController::new(engine, provider, observer).unwrap();

        let status = controller.status();
        assert!(matches!(status.state, SyncState::Idle));
        assert_eq!(status.pending_events, 0);
        assert_eq!(status.last_success_epoch_ms, None);

        controller.shutdown(2_000);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Exercises the whole thread wiring end to end: the driver spawns, ticks,
    /// and pushes its result to the Swift-side observer. Everything else here
    /// tests the pieces; nothing else tests that they are actually connected.
    #[test]
    fn the_driver_thread_pushes_status_to_the_observer() {
        let (engine, dir) = temp_engine();
        let observer = Arc::new(TestObserver::default());
        let controller = SyncController::new(
            engine,
            Arc::new(TestTokenProvider::new(None)),
            Arc::clone(&observer) as Arc<dyn SyncObserver>,
        )
        .unwrap();

        controller.sync_now();
        // Polled rather than slept on a fixed delay: the first tick is
        // near-immediate, and a fixed sleep would be either flaky or slow.
        let deadline = Instant::now() + Duration::from_secs(5);
        while observer.count() == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(observer.count() > 0, "the observer was never called");

        controller.shutdown(2_000);
        let _ = std::fs::remove_dir_all(dir);
    }
}
