//! Event store (SPEC §4.2) — rusqlite in WAL mode. Holds the `events` table
//! exactly as specified, plus tables for enrollment examples (SPEC §5 Phase
//! B-lite) and key/value settings. A `schema_migrations` table tracks applied
//! migrations from day one. Killing/relaunching the app never loses events.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use rusqlite::{
    params, params_from_iter, types::Value, Connection, OptionalExtension, Transaction,
    TransactionBehavior,
};

use crate::classify::loudness::LoudnessSample;
use crate::classify::proto::{Enrollment, PrototypeMatcher};
use crate::classify::takes::{
    independent_takes, nearest_duplicate, Take, TakePolicy, TEACH_DUPLICATE_SIMILARITY,
    TEACH_DUPLICATE_SNR_DB, TEACH_MAX_TAKES_PER_CLASS,
};
use crate::error::{Error, Result};
use crate::session::DetectedEvent;
use crate::types::{
    peak_snr_db, DecisionUncertainty, Event, EventType, RunnerUpClass, ScoreSource, Source,
    WindowLoudness,
};

mod feedback;

pub use feedback::{FeedbackHold, FeedbackReconciliation};

/// The migration that makes feedback syncable. Named because it also rewrites
/// timestamps, which SQL cannot do.
const FEEDBACK_SYNC_MIGRATION: i64 = 13;

/// "Now", truncated to whole seconds.
///
/// The PHR stores timestamps as MySQL `DATETIME` (second precision) and echoes
/// them back truncated. Stamping sub-second precision locally would make a
/// device's own `updated_at` compare strictly newer than the copy the server
/// just confirmed, so it would re-push the identical document on every flush,
/// forever. Truncating here makes the comparison converge.
fn now_stamp() -> String {
    truncate_to_second(Utc::now()).to_rfc3339()
}

/// Full-precision "now", for timestamps that never round-trip through the
/// server.
///
/// Flag timestamps are only ever compared against themselves (`flag_synced_at`
/// vs `flag_updated_at`), and two flag changes can easily land inside the same
/// second — reporting a false positive and immediately undoing it. Truncating
/// those would make the undo look already-synced and strand it.
fn flag_stamp() -> String {
    Utc::now().to_rfc3339()
}

/// Drop sub-second precision so local and server timestamps are comparable.
pub fn truncate_to_second(t: DateTime<Utc>) -> DateTime<Utc> {
    t - chrono::Duration::nanoseconds(t.timestamp_subsec_nanos() as i64)
}

/// Encode an f32 vector as little-endian bytes for BLOB storage.
fn f32_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Decode a little-endian BLOB back into an f32 vector.
fn blob_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// A stored enrollment example with its row id.
#[derive(Debug, Clone)]
pub struct StoredEnrollment {
    pub id: i64,
    /// Raw 16-byte uuid keying this example against the PHR.
    pub uuid: Vec<u8>,
    pub enrollment: Enrollment,
    pub created_at: String,
    /// Similarity to a previous take of the same class when this example was
    /// recorded. `None` for the first take and pre-quality-metadata rows.
    pub similarity: Option<f32>,
    /// Same-class similarity minus the closest other enrolled class.
    pub separation: Option<f32>,
    /// How loud the take was, dBFS — helps explain a take that matches poorly.
    /// Absolute level depends on the microphone; compare takes by
    /// `peak_snr_db` instead.
    pub peak_dbfs: Option<f32>,
    /// Peak of the embedded window over the room floor before the take, dB.
    /// `None` for legacy takes and ones recorded on another device.
    pub peak_snr_db: Option<f32>,
    /// Device whose microphone captured the take, when recorded.
    pub capture_device_id: Option<String>,
    pub model_version: Option<String>,
    /// For a negative: the event whose misdetection produced it.
    pub source_event_uuid: Option<String>,
    /// Whether the server has this example.
    pub synced: bool,
}

/// A stored enrollment without its embedding: everything a training list or a
/// readiness badge shows, cheap enough to read on every repaint.
#[derive(Debug, Clone, PartialEq)]
pub struct EnrollmentSummary {
    pub id: i64,
    pub class: EventType,
    pub is_negative: bool,
    pub created_at: String,
    /// See [`StoredEnrollment::similarity`].
    pub similarity: Option<f32>,
    /// See [`StoredEnrollment::separation`].
    pub separation: Option<f32>,
    pub peak_dbfs: Option<f32>,
    /// See [`StoredEnrollment::peak_snr_db`].
    pub peak_snr_db: Option<f32>,
    pub model_version: Option<String>,
    pub source_event_uuid: Option<String>,
    pub synced: bool,
}

impl StoredEnrollment {
    /// The part redundancy between takes is judged on.
    pub fn as_take(&self) -> Take<'_> {
        Take {
            uuid: &self.uuid,
            embedding: &self.enrollment.embedding,
            peak_snr_db: self.peak_snr_db,
        }
    }
}

/// One matcher example with what [`activation_counts`] needs to know about it.
struct ClassifierExample {
    enrollment: Enrollment,
    /// Set for guided takes; `None` for examples derived from event feedback.
    guided_uuid: Option<Vec<u8>>,
}

/// See [`Store::classifier_enrollment_counts`].
fn activation_counts(
    examples: &[ClassifierExample],
    policy: &TakePolicy,
) -> HashMap<EventType, i64> {
    let mut counts = HashMap::new();
    for class in EventType::ALL {
        // Examples are only comparable at one embedding size. Taking the best
        // represented size, not the first one stored, keeps the count the same
        // on devices that received the same examples in a different order.
        let mut by_size: HashMap<usize, Vec<&ClassifierExample>> = HashMap::new();
        for example in examples {
            let enrollment = &example.enrollment;
            if enrollment.class == class && !enrollment.is_negative {
                let size = enrollment.embedding.len();
                by_size.entry(size).or_default().push(example);
            }
        }
        let count = by_size.values().map(|positives| {
            let takes: Vec<Take<'_>> = positives
                .iter()
                .filter_map(|e| {
                    Some(Take {
                        uuid: e.guided_uuid.as_deref()?,
                        embedding: &e.enrollment.embedding,
                        peak_snr_db: None,
                    })
                })
                .collect();
            positives.len() - takes.len() + independent_takes(&takes, policy)
        });
        if let Some(count) = count.max() {
            counts.insert(class, count as i64);
        }
    }
    counts
}

/// Outcome of removing one physical enrollment row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnrollmentDeletion {
    /// Whether a row actually went — a stale or already-removed id deletes nothing.
    pub removed: bool,
    /// Whether the PHR still needs to hear about the removal: a row it had
    /// already seen leaves a tombstone behind even though the deletion itself
    /// happened entirely locally.
    pub sync_required: bool,
}

/// Fields for a new enrollment example.
#[derive(Debug, Clone)]
pub struct EnrollmentInsert<'a> {
    pub class: EventType,
    pub embedding: &'a [f32],
    pub is_negative: bool,
    pub similarity: Option<f32>,
    pub separation: Option<f32>,
    pub peak_dbfs: Option<f32>,
    pub peak_snr_db: Option<f32>,
    pub capture_device_id: Option<&'a str>,
    pub model_version: Option<&'a str>,
    pub source_event_uuid: Option<&'a str>,
    /// See [`Enrollment::negative_scoped`] — false (unscoped) for a plain
    /// false-positive report, true for the negative half of a correction.
    pub negative_scoped: bool,
}

/// An event embedding to retain, with what is known about the exact window and
/// device that produced it.
#[derive(Debug, Clone, Copy)]
pub struct EventEmbeddingInsert<'a> {
    pub event_uuid: &'a str,
    pub embedding: &'a [f32],
    /// The embedded window's own loudness — never the event-wide levels.
    pub loudness: Option<WindowLoudness>,
    pub model_version: Option<&'a str>,
    pub capture_device_id: Option<&'a str>,
}

impl<'a> EventEmbeddingInsert<'a> {
    /// Everything to retain for a detection persisted as `event`.
    pub fn from_detection(event: &'a Event, detected: &'a DetectedEvent) -> Self {
        EventEmbeddingInsert {
            event_uuid: &event.uuid,
            embedding: &detected.embedding,
            loudness: detected.embedding_loudness,
            model_version: Some(&event.model_version),
            capture_device_id: Some(&event.device_id),
        }
    }
}

/// A retained event embedding and its window metadata. Rows written before the
/// metadata existed have `None` throughout.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredEventEmbedding {
    pub embedding: Vec<f32>,
    pub loudness: Option<WindowLoudness>,
    pub model_version: Option<String>,
    pub capture_device_id: Option<String>,
}

/// The one canonical feedback state owned by an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventFeedbackState {
    None,
    Confirmed,
    Corrected,
    FalsePositive,
}

impl EventFeedbackState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Confirmed => "confirmed",
            Self::Corrected => "corrected",
            Self::FalsePositive => "false_positive",
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
            "confirmed" => Some(Self::Confirmed),
            "corrected" => Some(Self::Corrected),
            "false_positive" => Some(Self::FalsePositive),
            _ => None,
        }
    }
}

/// The canonical feedback document of one event. The event may belong to another of
/// the user's devices, in which case only its feedback is known here.
#[derive(Debug, Clone, PartialEq)]
pub struct EventFeedback {
    pub event_uuid: String,
    /// What the detector called the event.
    pub original_class: EventType,
    pub state: EventFeedbackState,
    pub target_class: Option<EventType>,
    pub embedding: Option<Vec<f32>>,
    pub embedding_dim: Option<usize>,
    pub model_version: Option<String>,
    /// Loudness of the exact window behind `embedding`, not of the whole event.
    pub peak_dbfs: Option<f32>,
    pub mean_dbfs: Option<f32>,
    pub noise_floor_dbfs: Option<f32>,
    pub capture_device_id: Option<String>,
    pub actor_device_id: String,
    pub feedback_updated_at: String,
    pub synced_at: Option<String>,
    pub server_revision: i64,
}

/// Desired state for one atomic feedback mutation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedbackMutationInput {
    pub desired_state: EventFeedbackState,
    pub target_class: Option<EventType>,
    pub actor_device_id: String,
}

/// Storage-level facts returned to the Rust policy layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeedbackMutationResult {
    pub event_changed: bool,
    pub classifier_changed: bool,
    pub sync_required: bool,
    pub embedding_available: bool,
    pub positive_class: Option<EventType>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BulkFeedbackMutationResult {
    pub groups_changed: usize,
    pub classifier_changed: bool,
    pub sync_required: bool,
}

/// Why a user-visible training unit exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnrollmentProvenance {
    GuidedTake,
    ConfirmedEvent,
    CorrectedEvent,
    FalsePositiveSuppression,
}

/// One removable/displayable unit in Training. A correction is one group even
/// though it derives both a scoped negative and a positive matcher example.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingGroup {
    pub group_id: String,
    pub provenance: EnrollmentProvenance,
    pub class: EventType,
    pub original_class: Option<EventType>,
    pub created_at: String,
    pub peak_dbfs: Option<f32>,
    /// Peak over the room floor, dB.
    pub peak_snr_db: Option<f32>,
    pub model_version: Option<String>,
    pub synced: bool,
}

/// A flag change the PHR has not confirmed.
const FLAG_PENDING: &str = "events.flag_updated_at IS NOT NULL
    AND (events.flag_synced_at IS NULL OR events.flag_synced_at < events.flag_updated_at)";

struct FeedbackEventRow {
    original_class: String,
    false_positive_at: Option<String>,
    corrected_to: Option<String>,
    model_version: String,
    device_id: String,
}

/// An enrollment example pulled down from the PHR.
#[derive(Debug, Clone)]
pub struct RemoteEnrollment {
    pub uuid: Vec<u8>,
    pub class: EventType,
    pub embedding: Vec<f32>,
    pub is_negative: bool,
    pub created_at: String,
    pub similarity: Option<f32>,
    pub separation: Option<f32>,
    pub peak_dbfs: Option<f32>,
    pub model_version: Option<String>,
    pub source_event_uuid: Option<String>,
    pub negative_scoped: bool,
}

/// Settings that follow the user between machines.
///
/// Everything else is deliberately device-local: `server_url`, `patient_id`,
/// `device_id` and `model_path` describe *this* install, and `mode` is a
/// per-machine network policy — a metered laptop and a desktop legitimately
/// differ, and pulling `offline-strict` onto a second machine would silently
/// disable its sync.
pub const SYNCED_SETTING_KEYS: &[&str] = &["sensitivity", "quiet_start", "quiet_end"];

/// The synced settings, plus the newest edit time among them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SettingsDoc {
    pub values: std::collections::BTreeMap<String, String>,
    /// `None` when nothing has ever been written locally.
    pub updated_at: Option<DateTime<Utc>>,
}

impl SettingsDoc {
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// A false-positive / correction flag whose current state has not reached the
/// server yet.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingFlag {
    pub uuid: String,
    pub false_positive: bool,
    pub corrected_to: Option<EventType>,
    /// The `flag_updated_at` value observed when this was queued; used to detect
    /// a concurrent re-flag when the result comes back.
    pub updated_at: String,
}

/// An event together with whether the PHR has both the event itself and the
/// latest user edit to it. Keeping this projection beside the SQLite query
/// avoids making UI shells infer sync truth from aggregate queue counts.
#[derive(Debug, Clone, PartialEq)]
pub struct EventWithSyncStatus {
    pub event: Event,
    pub synced: bool,
    /// Whether canonical feedback for this event is currently `confirmed` —
    /// distinct from an untouched event, so a UI can render a confirmed badge
    /// and route Undo instead of treating the two the same.
    pub confirmed: bool,
}

/// After this many server rejections an event stops being re-sent and is left for
/// the history UI to surface (SPEC §4.3). Rejections are permanent verdicts, not
/// transient failures, so re-sending forever is pointless.
pub const MAX_REJECTIONS: i64 = 3;

/// The SQLite-backed store.
pub struct Store {
    conn: Connection,
}

impl Store {
    /// Open (creating if needed) a store at `path` and run migrations.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let conn = Connection::open(path)?;
        Self::init(conn)
    }

    /// Open an in-memory store (tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        // Three threads (capture, sync, UI) each hold their own Connection to
        // this file. WAL allows a single writer at a time, and the default
        // busy_timeout of 0 turns any collision into an immediate SQLITE_BUSY —
        // which, at call sites that discard write errors, silently drops an
        // event or a setting. Wait instead.
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let mut store = Store { conn };
        store.migrate()?;
        Ok(store)
    }

    /// Idempotent, ordered migrations tracked in `schema_migrations`.
    fn migrate(&mut self) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );",
        )?;

        let migrations: &[(i64, &str)] = &[
            (
                1,
                "CREATE TABLE events (
                    uuid          TEXT PRIMARY KEY,
                    event_type    TEXT NOT NULL,
                    occurred_at   TEXT NOT NULL,
                    tz_offset_min INTEGER NOT NULL,
                    duration_ms   INTEGER NOT NULL,
                    confidence    REAL NOT NULL,
                    burst_count   INTEGER NOT NULL DEFAULT 1,
                    model_version TEXT NOT NULL,
                    source        TEXT NOT NULL,
                    device_id     TEXT NOT NULL,
                    uploaded_at   TEXT NULL,
                    deleted       INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX idx_events_pending ON events (uploaded_at) WHERE uploaded_at IS NULL;
                CREATE INDEX idx_events_day ON events (occurred_at);",
            ),
            (
                2,
                "CREATE TABLE enrollment_examples (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    class       TEXT NOT NULL,
                    embedding   BLOB NOT NULL,
                    is_negative INTEGER NOT NULL DEFAULT 0,
                    created_at  TEXT NOT NULL
                );
                CREATE INDEX idx_enroll_class ON enrollment_examples (class);",
            ),
            (
                3,
                "CREATE TABLE settings (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );",
            ),
            (
                4,
                "ALTER TABLE events ADD COLUMN reject_count INTEGER NOT NULL DEFAULT 0;
                 ALTER TABLE events ADD COLUMN rejected_at TEXT NULL;",
            ),
            (
                5,
                "ALTER TABLE enrollment_examples ADD COLUMN similarity REAL NULL;
                 ALTER TABLE enrollment_examples ADD COLUMN separation REAL NULL;",
            ),
            (
                // Local-only backbone embeddings of detected events, so a false
                // positive can be enrolled as a negative example after the fact.
                // Never uploaded; pruned once the event ages out of the UI.
                6,
                "CREATE TABLE event_embeddings (
                    uuid      TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL
                );",
            ),
            (
                // Loudness, plus false-positive / recharacterisation state.
                //
                // `flag_updated_at` is what makes Undo syncable. A queue keyed
                // on `false_positive_at IS NOT NULL` cannot represent a
                // *cleared* flag — clearing nulls that very column, so the row
                // would drop silently out of the queue and leave the PHR marked
                // forever while the local row reverted. Keying on
                // `flag_synced_at IS NULL` alone is worse: every never-flagged
                // row matches. So every flag mutation stamps `flag_updated_at`,
                // and pending means "changed since it was last synced".
                7,
                "ALTER TABLE events ADD COLUMN peak_dbfs REAL NULL;
                 ALTER TABLE events ADD COLUMN mean_dbfs REAL NULL;
                 ALTER TABLE events ADD COLUMN noise_floor_dbfs REAL NULL;
                 ALTER TABLE events ADD COLUMN false_positive_at TEXT NULL;
                 ALTER TABLE events ADD COLUMN corrected_to TEXT NULL;
                 ALTER TABLE events ADD COLUMN corrected_at TEXT NULL;
                 ALTER TABLE events ADD COLUMN flag_updated_at TEXT NULL;
                 ALTER TABLE events ADD COLUMN flag_synced_at TEXT NULL;
                 CREATE INDEX idx_events_flag_pending ON events (flag_updated_at)
                     WHERE flag_updated_at IS NOT NULL;",
            ),
            (
                // Enrollments become syncable: a stable id, provenance, and a
                // soft-delete so a removal can be propagated rather than just
                // vanishing locally.
                //
                // `uuid` is a raw 16-byte BLOB, matching the PHR's BINARY(16)
                // exactly — the same bytes on both sides, base64 only on the
                // wire. `randomblob` backfills existing rows without needing a
                // Rust-side migration hook.
                8,
                "ALTER TABLE enrollment_examples ADD COLUMN uuid BLOB NULL;
                 ALTER TABLE enrollment_examples ADD COLUMN model_version TEXT NULL;
                 ALTER TABLE enrollment_examples ADD COLUMN source_event_uuid TEXT NULL;
                 ALTER TABLE enrollment_examples ADD COLUMN peak_dbfs REAL NULL;
                 ALTER TABLE enrollment_examples ADD COLUMN synced_at TEXT NULL;
                 ALTER TABLE enrollment_examples ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0;
                 UPDATE enrollment_examples SET uuid = randomblob(16) WHERE uuid IS NULL;
                 CREATE UNIQUE INDEX idx_enroll_uuid ON enrollment_examples (uuid);",
            ),
            (
                // Settings get a clock so they can be reconciled last-write-wins
                // against the PHR. `synced_at` records the server timestamp we
                // last agreed on, so adopting a server value does not look like
                // a fresh local edit and bounce back up.
                9,
                "ALTER TABLE settings ADD COLUMN updated_at TEXT NULL;
                 ALTER TABLE settings ADD COLUMN synced_at TEXT NULL;",
            ),
            (
                // How far a negative reaches. Default 0 = unscoped, which is
                // both the old behaviour and the right one for a plain
                // false-positive report: a borderline sound that YAMNet wobbles
                // between cough/sneeze/throat-clearing must not simply re-fire
                // under a sibling label. Only the negative half of a
                // *correction* is scoped, because a positive for the corrected
                // class carries the same embedding.
                10,
                "ALTER TABLE enrollment_examples
                     ADD COLUMN negative_scoped INTEGER NOT NULL DEFAULT 0;",
            ),
            (
                // Event-derived classifier examples are a virtual projection of
                // one canonical document, not independently synced enrollment
                // rows. Preserve one recoverable legacy embedding before cleaning
                // up the obsolete physical rows.
                11,
                "CREATE TABLE event_feedback (
                    event_uuid          TEXT PRIMARY KEY
                                        REFERENCES events(uuid) ON DELETE CASCADE,
                    state               TEXT NOT NULL
                                        CHECK (state IN ('none','confirmed','corrected','false_positive')),
                    target_class        TEXT NULL,
                    embedding           BLOB NULL,
                    embedding_dim       INTEGER NULL,
                    model_version       TEXT NULL,
                    peak_dbfs           REAL NULL,
                    mean_dbfs           REAL NULL,
                    noise_floor_dbfs    REAL NULL,
                    capture_device_id   TEXT NULL,
                    actor_device_id     TEXT NOT NULL,
                    feedback_updated_at TEXT NOT NULL,
                    synced_at           TEXT NULL,
                    server_revision     INTEGER NOT NULL DEFAULT 0,
                    CHECK ((state = 'corrected' AND target_class IS NOT NULL)
                        OR (state != 'corrected' AND target_class IS NULL)),
                    CHECK ((embedding IS NULL AND embedding_dim IS NULL)
                        OR (embedding IS NOT NULL AND embedding_dim > 0
                            AND length(embedding) = embedding_dim * 4))
                );
                CREATE INDEX idx_event_feedback_state ON event_feedback (state);
                CREATE INDEX idx_enroll_source_event
                    ON enrollment_examples (source_event_uuid);

                INSERT INTO event_feedback
                    (event_uuid, state, target_class, embedding, embedding_dim,
                     model_version, peak_dbfs, mean_dbfs, noise_floor_dbfs,
                     capture_device_id, actor_device_id, feedback_updated_at,
                     synced_at, server_revision)
                SELECT e.uuid,
                       CASE WHEN e.false_positive_at IS NOT NULL THEN 'false_positive'
                            ELSE 'corrected' END,
                       CASE WHEN e.false_positive_at IS NOT NULL THEN NULL
                            ELSE e.corrected_to END,
                       COALESCE(ee.embedding, le.embedding),
                       CASE WHEN COALESCE(ee.embedding, le.embedding) IS NULL THEN NULL
                            ELSE length(COALESCE(ee.embedding, le.embedding)) / 4 END,
                       CASE WHEN ee.embedding IS NOT NULL THEN e.model_version
                            ELSE COALESCE(le.model_version, e.model_version) END,
                       NULL, NULL, NULL,
                       e.device_id,
                       e.device_id,
                       COALESCE(e.flag_updated_at, e.corrected_at,
                                e.false_positive_at, e.occurred_at),
                       NULL,
                       0
                FROM events e
                LEFT JOIN event_embeddings ee ON ee.uuid = e.uuid
                    AND length(ee.embedding) > 0
                    AND length(ee.embedding) % 4 = 0
                LEFT JOIN enrollment_examples le ON le.id = (
                    SELECT candidate.id
                    FROM enrollment_examples candidate
                    WHERE candidate.source_event_uuid = e.uuid
                      AND candidate.deleted = 0
                      AND length(candidate.embedding) > 0
                      AND length(candidate.embedding) % 4 = 0
                    ORDER BY candidate.id
                    LIMIT 1
                )
                WHERE e.false_positive_at IS NOT NULL OR e.corrected_to IS NOT NULL;

                DELETE FROM enrollment_examples
                 WHERE synced_at IS NULL
                   AND (deleted = 1 OR source_event_uuid IS NOT NULL);
                UPDATE enrollment_examples
                   SET deleted = 1
                 WHERE source_event_uuid IS NOT NULL
                   AND synced_at IS NOT NULL
                   AND deleted = 0;",
            ),
            (
                // Loudness, model and device of the exact window behind each
                // retained embedding, and peak SNR for guided takes.
                //
                // Existing rows keep NULLs. The levels on `events` describe the
                // whole event, not the embedded window, so copying them here
                // would invent provenance. Only the dimension is derivable.
                12,
                "ALTER TABLE event_embeddings ADD COLUMN embedding_dim INTEGER NULL;
                 ALTER TABLE event_embeddings ADD COLUMN model_version TEXT NULL;
                 ALTER TABLE event_embeddings ADD COLUMN peak_dbfs REAL NULL;
                 ALTER TABLE event_embeddings ADD COLUMN mean_dbfs REAL NULL;
                 ALTER TABLE event_embeddings ADD COLUMN noise_floor_dbfs REAL NULL;
                 ALTER TABLE event_embeddings ADD COLUMN capture_device_id TEXT NULL;
                 UPDATE event_embeddings SET embedding_dim = length(embedding) / 4
                  WHERE length(embedding) > 0 AND length(embedding) % 4 = 0;
                 ALTER TABLE enrollment_examples ADD COLUMN peak_snr_db REAL NULL;
                 ALTER TABLE enrollment_examples ADD COLUMN capture_device_id TEXT NULL;",
            ),
            (
                // Feedback becomes syncable, so a device also holds documents for
                // events other devices recorded and it never will. The foreign key
                // has to go, which in SQLite means rebuilding the table: a trigger
                // takes over its cascade, and `original_class` what the matcher read
                // from `events`. The join can drop nothing, as the key being removed
                // made every document have its event.
                FEEDBACK_SYNC_MIGRATION,
                "CREATE TABLE event_feedback_rebuilt (
                    event_uuid          TEXT PRIMARY KEY,
                    original_class      TEXT NOT NULL,
                    state               TEXT NOT NULL
                                        CHECK (state IN ('none','confirmed','corrected','false_positive')),
                    target_class        TEXT NULL,
                    embedding           BLOB NULL,
                    embedding_dim       INTEGER NULL,
                    model_version       TEXT NULL,
                    peak_dbfs           REAL NULL,
                    mean_dbfs           REAL NULL,
                    noise_floor_dbfs    REAL NULL,
                    capture_device_id   TEXT NULL,
                    actor_device_id     TEXT NOT NULL,
                    feedback_updated_at TEXT NOT NULL,
                    synced_at           TEXT NULL,
                    server_revision     INTEGER NOT NULL DEFAULT 0,
                    sync_hold           TEXT NULL
                                        CHECK (sync_hold IN ('event_missing','clock_skew','rejected','unsupported')),
                    sync_retry_at       TEXT NULL,
                    CHECK ((state = 'corrected' AND target_class IS NOT NULL)
                        OR (state != 'corrected' AND target_class IS NULL)),
                    CHECK ((embedding IS NULL AND embedding_dim IS NULL)
                        OR (embedding IS NOT NULL AND embedding_dim > 0
                            AND length(embedding) = embedding_dim * 4))
                );
                INSERT INTO event_feedback_rebuilt
                    (event_uuid, original_class, state, target_class, embedding,
                     embedding_dim, model_version, peak_dbfs, mean_dbfs, noise_floor_dbfs,
                     capture_device_id, actor_device_id, feedback_updated_at, synced_at,
                     server_revision)
                SELECT f.event_uuid, e.event_type, f.state, f.target_class, f.embedding,
                       f.embedding_dim, f.model_version, f.peak_dbfs, f.mean_dbfs,
                       f.noise_floor_dbfs, f.capture_device_id, f.actor_device_id,
                       f.feedback_updated_at, f.synced_at, f.server_revision
                  FROM event_feedback f
                  JOIN events e ON e.uuid = f.event_uuid
                 ORDER BY e.rowid;
                DROP TABLE event_feedback;
                ALTER TABLE event_feedback_rebuilt RENAME TO event_feedback;
                CREATE INDEX idx_event_feedback_state ON event_feedback (state);
                CREATE TRIGGER event_feedback_goes_with_its_event
                 AFTER DELETE ON events
                 BEGIN DELETE FROM event_feedback WHERE event_uuid = OLD.uuid; END;",
            ),
            (
                // How contested each decision was, from the window that supplied
                // its confidence. `win_source` is set whenever the rest was
                // measured, so NULL there marks an event from before this.
                14,
                "ALTER TABLE events ADD COLUMN runner_up_class TEXT NULL;
                 ALTER TABLE events ADD COLUMN runner_up_score REAL NULL;
                 ALTER TABLE events ADD COLUMN decision_margin REAL NULL;
                 ALTER TABLE events ADD COLUMN win_source TEXT NULL;",
            ),
            (
                // Whether the user reported this sound rather than the detector
                // hearing it. Local: the PHR is not told. Undoing the feedback on
                // such an event has to remove it, as nothing else vouches for it.
                15,
                "ALTER TABLE events ADD COLUMN user_reported INTEGER NOT NULL DEFAULT 0;",
            ),
            (
                // Only local clock bounds, never audio or synced settings.
                16,
                "CREATE TABLE monitoring_intervals (
                    start_ms INTEGER PRIMARY KEY,
                    end_ms INTEGER NOT NULL CHECK (end_ms > start_ms)
                 );
                 CREATE INDEX idx_monitoring_end ON monitoring_intervals(end_ms);",
            ),
        ];

        // The three worker threads each open their own Store at startup, so on
        // the first launch after an upgrade they race here. Read the applied
        // version *inside* an IMMEDIATE transaction — a DEFERRED one (rusqlite's
        // default) takes its write lock too late, letting two threads both see
        // the old version and the loser fail with "duplicate column name",
        // killing capture or sync for the whole session.
        for (version, sql) in migrations {
            let tx = self
                .conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

            let current: i64 = tx.query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |r| r.get(0),
            )?;
            if *version <= current {
                continue;
            }

            tx.execute_batch(sql)?;
            if *version == FEEDBACK_SYNC_MIGRATION {
                feedback::canonicalize_stamps(&tx)?;
            }
            tx.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?1, ?2)",
                params![version, Utc::now().to_rfc3339()],
            )?;
            tx.commit()?;
        }
        Ok(())
    }

    /// Extend a local monitoring interval, including a retry of the same checkpoint.
    pub fn save_monitoring_interval(&self, span: std::ops::Range<i64>) -> Result<()> {
        self.conn.execute(
            "INSERT INTO monitoring_intervals(start_ms, end_ms) VALUES (?1, ?2)
             ON CONFLICT(start_ms) DO UPDATE SET end_ms = MAX(end_ms, excluded.end_ms)",
            params![span.start, span.end],
        )?;
        Ok(())
    }

    /// UTC millisecond intervals intersecting the requested window.
    pub fn monitoring_intervals(
        &self,
        window: std::ops::Range<i64>,
    ) -> Result<Vec<std::ops::Range<i64>>> {
        let mut stmt = self.conn.prepare(
            "SELECT start_ms, end_ms FROM monitoring_intervals WHERE end_ms > ?1 AND start_ms < ?2",
        )?;
        let rows = stmt.query_map(params![window.start, window.end], |r| {
            Ok(r.get(0)?..r.get(1)?)
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Current schema version (highest applied migration).
    pub fn schema_version(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |r| r.get(0),
        )?)
    }

    // ----- events -------------------------------------------------------------

    /// Insert an event. Ignores a duplicate uuid (idempotent local write).
    pub fn insert_event(&self, e: &Event) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO events
                (uuid, event_type, occurred_at, tz_offset_min, duration_ms, confidence,
                 burst_count, model_version, source, device_id, uploaded_at, deleted,
                 peak_dbfs, mean_dbfs, noise_floor_dbfs,
                 runner_up_class, runner_up_score, decision_margin, win_source)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)",
            params![
                e.uuid,
                e.event_type.as_str(),
                e.occurred_at.to_rfc3339(),
                e.tz_offset_min,
                e.duration_ms,
                e.confidence,
                e.burst_count,
                e.model_version,
                e.source.as_str(),
                e.device_id,
                e.uploaded_at.map(|t| t.to_rfc3339()),
                e.deleted as i64,
                e.peak_dbfs,
                e.mean_dbfs,
                e.noise_floor_dbfs,
                e.uncertainty
                    .and_then(|u| u.runner_up)
                    .map(RunnerUpClass::as_str),
                e.uncertainty.and_then(|u| u.runner_up_score),
                e.uncertainty.and_then(|u| u.margin),
                e.uncertainty.map(|u| u.win_source.as_str()),
            ],
        )?;
        Ok(())
    }

    /// Insert an event the user reported and the detector did not, with the
    /// embedding of the window it was heard in.
    pub fn insert_reported_event(
        &self,
        event: &Event,
        embedding: EventEmbeddingInsert<'_>,
    ) -> Result<()> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        self.insert_event(event)?;
        tx.execute(
            "UPDATE events SET user_reported = 1 WHERE uuid = ?1",
            params![event.uuid],
        )?;
        self.put_event_embedding_full(embedding)?;
        tx.commit()?;
        Ok(())
    }

    /// Whether the user reported this event, as opposed to the detector.
    pub fn is_user_reported(&self, uuid: &str) -> Result<bool> {
        Ok(self
            .conn
            .query_row(
                "SELECT user_reported FROM events WHERE uuid = ?1",
                params![uuid],
                |row| row.get(0),
            )
            .optional()?
            .unwrap_or(false))
    }

    /// Decode a row into an [`Event`], or `Ok(None)` if it is unparseable. A health
    /// diary must never *misreport* a corrupt row (unknown `event_type`, malformed
    /// `occurred_at`), so instead of silently coercing to a default we skip the row
    /// and log it (SPEC §4 — fail loud, not silently wrong). Genuine column-type
    /// errors still propagate as `Err`.
    fn row_to_event(row: &rusqlite::Row) -> rusqlite::Result<Option<Event>> {
        let uuid: String = row.get("uuid")?;
        let occurred: String = row.get("occurred_at")?;
        let uploaded: Option<String> = row.get("uploaded_at")?;
        let etype: String = row.get("event_type")?;
        let src: String = row.get("source")?;
        let rejected: Option<String> = row.get("rejected_at")?;
        let false_positive: Option<String> = row.get("false_positive_at")?;
        let corrected_to: Option<String> = row.get("corrected_to")?;
        let corrected: Option<String> = row.get("corrected_at")?;
        let win_source: Option<String> = row.get("win_source")?;
        let runner_up: Option<String> = row.get("runner_up_class")?;
        let uncertainty = match win_source.as_deref().and_then(ScoreSource::parse) {
            Some(win_source) => Some(DecisionUncertainty {
                win_source,
                runner_up: runner_up.as_deref().and_then(RunnerUpClass::parse),
                runner_up_score: row.get("runner_up_score")?,
                margin: row.get("decision_margin")?,
            }),
            None => None,
        };

        let Some(event_type) = EventType::parse(&etype) else {
            eprintln!("store: skipping event {uuid}: unknown event_type {etype:?}");
            return Ok(None);
        };
        let Ok(occurred_at) = DateTime::parse_from_rfc3339(&occurred) else {
            eprintln!("store: skipping event {uuid}: unparseable occurred_at {occurred:?}");
            return Ok(None);
        };

        Ok(Some(Event {
            uuid,
            event_type,
            occurred_at: occurred_at.with_timezone(&Utc),
            tz_offset_min: row.get("tz_offset_min")?,
            duration_ms: row.get("duration_ms")?,
            confidence: row.get("confidence")?,
            burst_count: row.get("burst_count")?,
            peak_dbfs: row.get("peak_dbfs")?,
            mean_dbfs: row.get("mean_dbfs")?,
            noise_floor_dbfs: row.get("noise_floor_dbfs")?,
            uncertainty,
            model_version: row.get("model_version")?,
            source: parse_source(&src),
            device_id: row.get("device_id")?,
            uploaded_at: uploaded
                .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
                .map(|d| d.with_timezone(&Utc)),
            deleted: row.get::<_, i64>("deleted")? != 0,
            false_positive_at: false_positive
                .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
                .map(|d| d.with_timezone(&Utc)),
            corrected_to: corrected_to.as_deref().and_then(EventType::parse),
            corrected_at: corrected
                .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
                .map(|d| d.with_timezone(&Utc)),
            reject_count: row.get("reject_count")?,
            rejected_at: rejected
                .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
                .map(|d| d.with_timezone(&Utc)),
        }))
    }

    /// Fetch one event by uuid.
    pub fn get_event(&self, uuid: &str) -> Result<Option<Event>> {
        Ok(self
            .conn
            .query_row(
                "SELECT * FROM events WHERE uuid = ?1",
                params![uuid],
                Self::row_to_event,
            )
            .optional()?
            .flatten())
    }

    /// Events awaiting upload: not yet uploaded, not deleted, and not yet rejected
    /// past [`MAX_REJECTIONS`], oldest first. Corrupt rows are skipped (logged).
    pub fn pending_events(&self, limit: usize) -> Result<Vec<Event>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM events
             WHERE uploaded_at IS NULL AND deleted = 0 AND reject_count < ?2
             ORDER BY occurred_at ASC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64, MAX_REJECTIONS], Self::row_to_event)?;
        Ok(rows
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect())
    }

    /// Uuids of locally deleted events, each needing a server-side DELETE before
    /// its row can be purged (tombstone sync, SPEC §4.3).
    ///
    /// A null `uploaded_at` does not exempt a row: it only means no response
    /// confirmed the upload. The event may have been deleted while its batch was
    /// in flight, or the server may have stored it and the response been lost.
    /// The DELETE is idempotent (an unknown uuid is a `not_found`, not an
    /// error), so asking about an event the server never had is harmless, while
    /// dropping the row unasked could leave a deleted event in the PHR for good.
    pub fn pending_tombstones(&self, limit: usize) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT uuid FROM events
             WHERE deleted = 1
             ORDER BY occurred_at ASC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| r.get::<_, String>(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Mark events uploaded at `at`.
    pub fn mark_uploaded(&self, uuids: &[String], at: DateTime<Utc>) -> Result<()> {
        let ts = at.to_rfc3339();
        for uuid in uuids {
            self.conn.execute(
                "UPDATE events SET uploaded_at = ?2 WHERE uuid = ?1",
                params![uuid, ts],
            )?;
            // Feedback the PHR refused for want of this event can go now.
            self.conn.execute(
                "UPDATE event_feedback SET sync_hold = NULL, sync_retry_at = NULL
                  WHERE event_uuid = ?1 AND sync_hold = 'event_missing'",
                params![uuid],
            )?;
        }
        Ok(())
    }

    /// Record a server rejection: bumps `reject_count` and stamps `rejected_at`.
    /// Once `reject_count` reaches [`MAX_REJECTIONS`] the event drops out of
    /// [`Store::pending_events`] and is left for the history UI (SPEC §4.3).
    pub fn mark_rejected(&self, uuids: &[String], at: DateTime<Utc>) -> Result<()> {
        let ts = at.to_rfc3339();
        for uuid in uuids {
            self.conn.execute(
                "UPDATE events SET reject_count = reject_count + 1, rejected_at = ?2
                 WHERE uuid = ?1",
                params![uuid, ts],
            )?;
        }
        Ok(())
    }

    // ----- false positives and corrections ------------------------------------

    /// Report an event as a misdetection. The row is kept — a health record
    /// should retain the fact that the classifier got it wrong — but it stops
    /// counting everywhere, and the flag is queued for the PHR.
    pub fn mark_false_positive(&self, uuid: &str) -> Result<()> {
        let now = flag_stamp();
        self.conn.execute(
            "UPDATE events
             SET false_positive_at = ?2, corrected_to = NULL, corrected_at = NULL,
                 flag_updated_at = ?2
             WHERE uuid = ?1",
            params![uuid, now],
        )?;
        Ok(())
    }

    /// Record what a misdetected sound actually was. Unlike a false positive the
    /// event still happened, so it keeps counting — under `class`.
    pub fn recharacterize(&self, uuid: &str, class: EventType) -> Result<()> {
        let now = flag_stamp();
        self.conn.execute(
            "UPDATE events
             SET false_positive_at = NULL, corrected_to = ?3, corrected_at = ?2,
                 flag_updated_at = ?2
             WHERE uuid = ?1",
            params![uuid, now, class.as_str()],
        )?;
        Ok(())
    }

    /// Undo a false-positive report or a correction. Stamping `flag_updated_at`
    /// is what keeps the cleared state in the sync queue — without it the row
    /// would drop out and the PHR would stay flagged forever.
    pub fn clear_flag(&self, uuid: &str) -> Result<()> {
        let now = flag_stamp();
        self.conn.execute(
            "UPDATE events
             SET false_positive_at = NULL, corrected_to = NULL, corrected_at = NULL,
                 flag_updated_at = ?2
             WHERE uuid = ?1",
            params![uuid, now],
        )?;
        Ok(())
    }

    fn row_to_event_feedback(row: &rusqlite::Row<'_>) -> rusqlite::Result<EventFeedback> {
        let state_text: String = row.get("state")?;
        let state = EventFeedbackState::parse(&state_text).ok_or_else(|| {
            rusqlite::Error::FromSqlConversionFailure(
                1,
                rusqlite::types::Type::Text,
                format!("unknown event feedback state {state_text:?}").into(),
            )
        })?;
        let original_text: String = row.get("original_class")?;
        let original_class = EventType::parse(&original_text).ok_or_else(|| {
            rusqlite::Error::FromSqlConversionFailure(
                1,
                rusqlite::types::Type::Text,
                format!("unknown event class {original_text:?}").into(),
            )
        })?;
        let target_text: Option<String> = row.get("target_class")?;
        let embedding_blob: Option<Vec<u8>> = row.get("embedding")?;
        let embedding_dim: Option<i64> = row.get("embedding_dim")?;
        Ok(EventFeedback {
            event_uuid: row.get("event_uuid")?,
            original_class,
            state,
            target_class: target_text.as_deref().and_then(EventType::parse),
            embedding: embedding_blob.as_deref().map(blob_to_f32),
            embedding_dim: embedding_dim.map(|dimension| dimension as usize),
            model_version: row.get("model_version")?,
            peak_dbfs: row.get("peak_dbfs")?,
            mean_dbfs: row.get("mean_dbfs")?,
            noise_floor_dbfs: row.get("noise_floor_dbfs")?,
            capture_device_id: row.get("capture_device_id")?,
            actor_device_id: row.get("actor_device_id")?,
            feedback_updated_at: row.get("feedback_updated_at")?,
            synced_at: row.get("synced_at")?,
            server_revision: row.get("server_revision")?,
        })
    }

    fn event_feedback_from(conn: &Connection, event_uuid: &str) -> Result<Option<EventFeedback>> {
        Ok(conn
            .query_row(
                "SELECT * FROM event_feedback WHERE event_uuid = ?1",
                params![event_uuid],
                Self::row_to_event_feedback,
            )
            .optional()?)
    }

    /// Fetch the canonical local feedback document for one event.
    pub fn event_feedback(&self, event_uuid: &str) -> Result<Option<EventFeedback>> {
        Self::event_feedback_from(&self.conn, event_uuid)
    }

    /// Atomically replace one event's feedback state. The transaction also
    /// maintains the legacy event-flag projection and retires any physical
    /// source-derived enrollment rows left by an older client.
    pub fn apply_event_feedback(
        &self,
        event_uuid: &str,
        input: FeedbackMutationInput,
    ) -> Result<FeedbackMutationResult> {
        if input.actor_device_id.is_empty() {
            return Err(Error::Config(
                "feedback actor device id is empty".to_string(),
            ));
        }
        match (input.desired_state, input.target_class) {
            (EventFeedbackState::Corrected, None) => {
                return Err(Error::Config(
                    "corrected feedback requires a target class".to_string(),
                ));
            }
            (EventFeedbackState::Corrected, Some(_)) => {}
            (_, Some(_)) => {
                return Err(Error::Config(
                    "only corrected feedback may have a target class".to_string(),
                ));
            }
            (_, None) => {}
        }

        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let event: Option<FeedbackEventRow> = tx
            .query_row(
                "SELECT event_type, false_positive_at, corrected_to, model_version, device_id
                   FROM events WHERE uuid = ?1",
                params![event_uuid],
                |row| {
                    Ok(FeedbackEventRow {
                        original_class: row.get(0)?,
                        false_positive_at: row.get(1)?,
                        corrected_to: row.get(2)?,
                        model_version: row.get(3)?,
                        device_id: row.get(4)?,
                    })
                },
            )
            .optional()?;
        let previous = Self::event_feedback_from(&tx, event_uuid)?;
        // Another device's event is known here only by its feedback, and has no flags
        // of its own to keep in step.
        let is_foreign = event.is_none();
        let event = match (event, &previous) {
            (Some(event), _) => event,
            (None, Some(feedback)) => FeedbackEventRow {
                original_class: feedback.original_class.as_str().to_string(),
                false_positive_at: None,
                corrected_to: None,
                model_version: feedback.model_version.clone().unwrap_or_default(),
                device_id: feedback.capture_device_id.clone().unwrap_or_default(),
            },
            (None, None) => return Err(Error::Config(format!("no such event: {event_uuid}"))),
        };
        let original_class = EventType::parse(&event.original_class)
            .ok_or_else(|| Error::Config(format!("event {event_uuid} has invalid class")))?;
        if input.desired_state == EventFeedbackState::Corrected
            && input.target_class == Some(original_class)
        {
            return Err(Error::Config(
                "correcting to the original class must be represented as none".to_string(),
            ));
        }

        // Lookup order is contractual: the still-retained event embedding wins,
        // then the canonical document, then a legacy source-derived row.
        let retained = Self::event_embedding_from(&tx, event_uuid)?;
        let legacy_embedding: Option<(Vec<u8>, Option<String>)> = tx
            .query_row(
                "SELECT embedding, model_version FROM enrollment_examples
                  WHERE source_event_uuid = ?1 AND deleted = 0
                    AND length(embedding) > 0 AND length(embedding) % 4 = 0
                  ORDER BY id LIMIT 1",
                params![event_uuid],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let previous_blob = previous
            .as_ref()
            .and_then(|feedback| feedback.embedding.as_deref().map(f32_to_blob));
        let embedding_blob = retained
            .as_ref()
            .map(|retained| f32_to_blob(&retained.embedding))
            .or(previous_blob)
            .or_else(|| legacy_embedding.as_ref().map(|(blob, _)| blob.clone()));
        // Model, levels and capture device describe the embedding, so all of
        // them follow whichever source supplied it — never a mix. The event row
        // backstops only what holds for the whole event (model, device).
        let previous_with_embedding = previous
            .as_ref()
            .filter(|feedback| feedback.embedding.is_some());
        let (model_version, levels, capture_device_id) = if let Some(retained) = retained {
            let loudness = retained.loudness;
            (
                retained.model_version.or(Some(event.model_version)),
                [
                    loudness.map(|l| l.peak_dbfs),
                    loudness.map(|l| l.mean_dbfs),
                    loudness.map(|l| l.noise_floor_dbfs),
                ],
                retained.capture_device_id,
            )
        } else if let Some(feedback) = previous_with_embedding {
            (
                feedback.model_version.clone(),
                [
                    feedback.peak_dbfs,
                    feedback.mean_dbfs,
                    feedback.noise_floor_dbfs,
                ],
                feedback.capture_device_id.clone(),
            )
        } else {
            let version = legacy_embedding
                .as_ref()
                .and_then(|(_, version)| version.clone());
            let device = previous
                .as_ref()
                .and_then(|feedback| feedback.capture_device_id.clone());
            (version, [None; 3], device)
        };
        let capture_device_id = capture_device_id.or((!is_foreign).then_some(event.device_id));

        let canonical_changed = previous.as_ref().is_none_or(|feedback| {
            feedback.state != input.desired_state || feedback.target_class != input.target_class
        });
        let previous_projection = (
            event.false_positive_at.is_some(),
            event.corrected_to.as_deref().and_then(EventType::parse),
        );
        let desired_projection = match input.desired_state {
            EventFeedbackState::FalsePositive => (true, None),
            EventFeedbackState::Corrected => (false, input.target_class),
            EventFeedbackState::None | EventFeedbackState::Confirmed => (false, None),
        };
        let legacy_changed = !is_foreign && previous_projection != desired_projection;
        let embedding_changed = previous.as_ref().is_some_and(|feedback| {
            feedback.embedding.as_deref().map(f32_to_blob) != embedding_blob
        });
        let should_write_document =
            previous.is_some() || input.desired_state != EventFeedbackState::None || legacy_changed;
        let document_changed =
            should_write_document && (previous.is_none() || canonical_changed || embedding_changed);
        let now = flag_stamp();

        if should_write_document && document_changed {
            let feedback_updated_at = feedback::next_stamp(&tx, event_uuid)?;
            tx.execute(
                "INSERT INTO event_feedback
                    (event_uuid, state, target_class, embedding, embedding_dim,
                     model_version, peak_dbfs, mean_dbfs, noise_floor_dbfs,
                     capture_device_id, actor_device_id, feedback_updated_at,
                     synced_at, server_revision, original_class)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,NULL,
                         COALESCE((SELECT server_revision FROM event_feedback
                                   WHERE event_uuid = ?1), 0), ?13)
                 ON CONFLICT(event_uuid) DO UPDATE SET
                    state = excluded.state,
                    target_class = excluded.target_class,
                    embedding = excluded.embedding,
                    embedding_dim = excluded.embedding_dim,
                    model_version = excluded.model_version,
                    peak_dbfs = excluded.peak_dbfs,
                    mean_dbfs = excluded.mean_dbfs,
                    noise_floor_dbfs = excluded.noise_floor_dbfs,
                    capture_device_id = excluded.capture_device_id,
                    actor_device_id = excluded.actor_device_id,
                    feedback_updated_at = excluded.feedback_updated_at,
                    synced_at = NULL,
                    sync_hold = NULL,
                    sync_retry_at = NULL",
                params![
                    event_uuid,
                    input.desired_state.as_str(),
                    input.target_class.map(EventType::as_str),
                    embedding_blob,
                    embedding_blob.as_ref().map(|blob| (blob.len() / 4) as i64),
                    model_version,
                    levels[0],
                    levels[1],
                    levels[2],
                    capture_device_id,
                    input.actor_device_id,
                    feedback_updated_at,
                    original_class.as_str(),
                ],
            )?;
        }

        if legacy_changed {
            match input.desired_state {
                EventFeedbackState::FalsePositive => {
                    tx.execute(
                        "UPDATE events
                            SET false_positive_at = ?2, corrected_to = NULL,
                                corrected_at = NULL, flag_updated_at = ?2
                          WHERE uuid = ?1",
                        params![event_uuid, now],
                    )?;
                }
                EventFeedbackState::Corrected => {
                    tx.execute(
                        "UPDATE events
                            SET false_positive_at = NULL, corrected_to = ?3,
                                corrected_at = ?2, flag_updated_at = ?2
                          WHERE uuid = ?1",
                        params![event_uuid, now, input.target_class.map(EventType::as_str)],
                    )?;
                }
                EventFeedbackState::None | EventFeedbackState::Confirmed => {
                    tx.execute(
                        "UPDATE events
                            SET false_positive_at = NULL, corrected_to = NULL,
                                corrected_at = NULL, flag_updated_at = ?2
                          WHERE uuid = ?1",
                        params![event_uuid, now],
                    )?;
                }
            }
        }

        let _deleted_legacy = tx.execute(
            "DELETE FROM enrollment_examples
              WHERE source_event_uuid = ?1 AND synced_at IS NULL",
            params![event_uuid],
        )?;
        let _tombstoned_legacy = tx.execute(
            "UPDATE enrollment_examples SET deleted = 1
              WHERE source_event_uuid = ?1 AND synced_at IS NOT NULL AND deleted = 0",
            params![event_uuid],
        )?;

        let current = if should_write_document {
            Self::event_feedback_from(&tx, event_uuid)?
        } else {
            None
        };
        let old_effect = previous
            .as_ref()
            .map_or_else(Vec::new, feedback_classifier_effect);
        let new_effect = current
            .as_ref()
            .map_or_else(Vec::new, feedback_classifier_effect);
        let classifier_changed = old_effect != new_effect;
        let sync_required: bool = tx.query_row(
            "SELECT EXISTS(
                SELECT 1 FROM event_feedback WHERE event_uuid = ?1 AND synced_at IS NULL
                UNION ALL
                SELECT 1 FROM events
                 WHERE uuid = ?1 AND flag_updated_at IS NOT NULL
                   AND (flag_synced_at IS NULL OR flag_synced_at < flag_updated_at)
                UNION ALL
                SELECT 1 FROM enrollment_examples
                 WHERE source_event_uuid = ?1 AND deleted = 1 AND synced_at IS NOT NULL
             )",
            params![event_uuid],
            |row| row.get(0),
        )?;
        tx.commit()?;

        let positive_class = match input.desired_state {
            EventFeedbackState::Confirmed => Some(original_class),
            EventFeedbackState::Corrected => input.target_class,
            EventFeedbackState::None | EventFeedbackState::FalsePositive => None,
        };
        Ok(FeedbackMutationResult {
            event_changed: document_changed || legacy_changed,
            classifier_changed,
            sync_required,
            embedding_available: embedding_blob.is_some(),
            positive_class,
        })
    }

    /// Clear every active feedback unit in one transaction, preserving each
    /// document and retained embedding as `none` so a later canonical sync can
    /// propagate the removal.
    pub fn clear_all_event_feedback(
        &self,
        actor_device_id: &str,
    ) -> Result<BulkFeedbackMutationResult> {
        if actor_device_id.is_empty() {
            return Err(Error::Config(
                "feedback actor device id is empty".to_string(),
            ));
        }
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let groups_changed: usize = tx.query_row(
            "SELECT COUNT(*) FROM event_feedback WHERE state != 'none'",
            [],
            |row| row.get::<_, i64>(0),
        )? as usize;
        let active_effects: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM event_feedback
                            WHERE state != 'none' AND embedding IS NOT NULL)",
            [],
            |row| row.get(0),
        )?;
        let now = flag_stamp();
        if groups_changed > 0 {
            let active = tx
                .prepare("SELECT event_uuid FROM event_feedback WHERE state != 'none'")?
                .query_map([], |row| row.get(0))?
                .collect::<rusqlite::Result<Vec<String>>>()?;
            for uuid in active {
                tx.execute(
                    "UPDATE event_feedback
                        SET state = 'none', target_class = NULL,
                            actor_device_id = ?2, feedback_updated_at = ?3,
                            synced_at = NULL, sync_hold = NULL, sync_retry_at = NULL
                      WHERE event_uuid = ?1",
                    params![uuid, actor_device_id, feedback::next_stamp(&tx, &uuid)?],
                )?;
            }
            // Only an actual legacy projection change is durable work for the
            // legacy flag endpoint. Confirmation has no legacy representation.
            tx.execute(
                "UPDATE events
                    SET false_positive_at = NULL, corrected_to = NULL,
                        corrected_at = NULL, flag_updated_at = ?1
                  WHERE uuid IN (SELECT event_uuid FROM event_feedback)
                    AND (false_positive_at IS NOT NULL OR corrected_to IS NOT NULL)",
                params![now],
            )?;
        }
        let _deleted_legacy = tx.execute(
            "DELETE FROM enrollment_examples
              WHERE source_event_uuid IS NOT NULL AND synced_at IS NULL",
            [],
        )?;
        let _tombstoned_legacy = tx.execute(
            "UPDATE enrollment_examples SET deleted = 1
              WHERE source_event_uuid IS NOT NULL
                AND synced_at IS NOT NULL AND deleted = 0",
            [],
        )?;
        let sync_required: bool = tx.query_row(
            "SELECT EXISTS(
                SELECT 1 FROM event_feedback WHERE synced_at IS NULL
                UNION ALL
                SELECT 1 FROM events
                 WHERE flag_updated_at IS NOT NULL
                   AND (flag_synced_at IS NULL OR flag_synced_at < flag_updated_at)
                UNION ALL
                SELECT 1 FROM enrollment_examples
                 WHERE source_event_uuid IS NOT NULL
                   AND deleted = 1 AND synced_at IS NOT NULL
             )",
            [],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(BulkFeedbackMutationResult {
            groups_changed,
            classifier_changed: active_effects,
            sync_required,
        })
    }

    /// Flags whose current state has not reached the server yet.
    pub fn pending_flags(&self, limit: usize) -> Result<Vec<PendingFlag>> {
        self.pending_flags_where("TRUE", limit)
    }

    fn pending_flags_where(&self, condition: &str, limit: usize) -> Result<Vec<PendingFlag>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT uuid, false_positive_at, corrected_to, flag_updated_at FROM events
             WHERE {FLAG_PENDING} AND {condition}
             ORDER BY flag_updated_at ASC LIMIT ?1"
        ))?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            let corrected: Option<String> = row.get("corrected_to")?;
            let false_positive: Option<String> = row.get("false_positive_at")?;
            Ok(PendingFlag {
                uuid: row.get("uuid")?,
                false_positive: false_positive.is_some(),
                corrected_to: corrected.as_deref().and_then(EventType::parse),
                updated_at: row.get("flag_updated_at")?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Record that the server now agrees with the flag state we sent.
    ///
    /// Stamps the `flag_updated_at` value read when the batch was built, not
    /// `now` and not the column's current value: if the user changed the flag
    /// again while the request was in flight, the row's `flag_updated_at` has
    /// moved past what we sent and it must stay pending. `WHERE flag_updated_at
    /// = ?2` also skips the row entirely in that case.
    pub fn mark_flags_synced(&self, flags: &[PendingFlag]) -> Result<()> {
        for flag in flags {
            self.conn.execute(
                "UPDATE events SET flag_synced_at = ?2
                 WHERE uuid = ?1 AND flag_updated_at = ?2",
                params![flag.uuid, flag.updated_at],
            )?;
        }
        Ok(())
    }

    /// Tombstone an event locally (user removed a false positive).
    pub fn mark_deleted(&self, uuid: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE events SET deleted = 1 WHERE uuid = ?1",
            params![uuid],
        )?;
        Ok(())
    }

    /// Physically remove rows, once the server has confirmed their tombstones.
    pub fn purge(&self, uuids: &[String]) -> Result<()> {
        for uuid in uuids {
            self.conn
                .execute("DELETE FROM events WHERE uuid = ?1", params![uuid])?;
        }
        Ok(())
    }

    /// Events with `occurred_at` in `[from, to)`, newest first, **excluding
    /// reported misdetections** — this is what counts, charts, and the
    /// congestion score are built from. Use [`Store::recent_events`] for the
    /// history list, which must still show flagged rows so they can be undone.
    pub fn events_in_range(&self, from: DateTime<Utc>, to: DateTime<Utc>) -> Result<Vec<Event>> {
        self.events_in_range_inner(from, to, false, None)
    }

    /// Events in `[from, to)`, newest first, **including** reported
    /// misdetections so the UI can render them struck through with an undo.
    pub fn recent_events(&self, from: DateTime<Utc>, to: DateTime<Utc>) -> Result<Vec<Event>> {
        self.events_in_range_inner(from, to, true, None)
    }

    /// The newest `limit` events in `[from, to)`. Clients that render a short
    /// "recent" list use this so a heavy week is bounded in SQLite rather than
    /// materialized in full and then truncated — on the Apple bridge every row
    /// would otherwise be copied across the FFI boundary on each refresh.
    pub fn recent_events_limited(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
        limit: usize,
    ) -> Result<Vec<Event>> {
        self.events_in_range_inner(from, to, true, Some(limit))
    }

    /// The newest events plus their current PHR sync status. An event is only
    /// current when its initial upload completed and, if the user gave feedback on
    /// it, the PHR has that too, or has no endpoint that could take it.
    pub fn recent_events_with_sync_status_limited(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
        limit: usize,
    ) -> Result<Vec<EventWithSyncStatus>> {
        self.events_with_sync_status(from, to, "1", &[], limit as i64)
    }

    /// Like [`Store::recent_events_with_sync_status_limited`], for one class
    /// (`None` for all) as currently labelled, plus how many events matched
    /// before `limit` cut them. Events in `keep` are listed whatever their class
    /// has become.
    pub fn events_of_type_with_sync_status(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
        event_type: Option<EventType>,
        keep: &[String],
        limit: usize,
    ) -> Result<(Vec<EventWithSyncStatus>, usize)> {
        const CONDITION: &str = "?3 IS NULL
             OR COALESCE(events.corrected_to, events.event_type) = ?3
             OR events.uuid IN (SELECT value FROM json_each(?4))";
        let event_type = event_type.map(|class| class.as_str().to_string());
        let keep = serde_json::to_string(keep)?;
        let total: i64 = self.conn.query_row(
            &format!(
                "SELECT COUNT(*) FROM events
                 WHERE occurred_at >= ?1 AND occurred_at < ?2 AND deleted = 0
                   AND ({CONDITION})"
            ),
            params![from.to_rfc3339(), to.to_rfc3339(), event_type, keep],
            |row| row.get(0),
        )?;
        let events = self.events_with_sync_status(
            from,
            to,
            CONDITION,
            &[event_type.into(), keep.into()],
            limit as i64,
        )?;
        Ok((events, total as usize))
    }

    /// Live events that carry decision uncertainty and that the user has not
    /// given feedback on, newest first — the candidates for "Needs Review".
    /// An undone report, correction or confirmation counts as no feedback.
    pub fn unreviewed_events_with_uncertainty(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    ) -> Result<Vec<EventWithSyncStatus>> {
        self.events_with_sync_status(
            from,
            to,
            "events.win_source IS NOT NULL
             AND events.false_positive_at IS NULL
             AND events.corrected_to IS NULL
             AND COALESCE(event_feedback.state, 'none') = 'none'",
            &[],
            -1, // no limit
        )
    }

    /// `condition` may refer to `condition_params` as `?3` onwards.
    fn events_with_sync_status(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
        condition: &'static str,
        condition_params: &[Value],
        limit: i64,
    ) -> Result<Vec<EventWithSyncStatus>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT events.*,
                    events.uploaded_at IS NOT NULL
                    AND (
                        events.flag_updated_at IS NULL
                        OR (events.flag_synced_at IS NOT NULL
                            AND events.flag_synced_at >= events.flag_updated_at)
                    )
                    AND (
                        event_feedback.event_uuid IS NULL
                        OR event_feedback.synced_at IS NOT NULL
                        OR COALESCE(event_feedback.sync_hold, '') = 'unsupported'
                    ) AS sync_current,
                    COALESCE(event_feedback.state, 'none') = 'confirmed' AS confirmed
             FROM events
             LEFT JOIN event_feedback ON event_feedback.event_uuid = events.uuid
             WHERE events.occurred_at >= ?1 AND events.occurred_at < ?2 AND events.deleted = 0
               AND ({condition})
             ORDER BY events.occurred_at DESC, events.uuid
             LIMIT {limit}"
        ))?;
        let range = [from.to_rfc3339().into(), to.to_rfc3339().into()];
        let params = params_from_iter(range.iter().chain(condition_params));
        let rows = stmt.query_map(params, |row| {
            let Some(event) = Self::row_to_event(row)? else {
                return Ok(None);
            };
            Ok(Some(EventWithSyncStatus {
                event,
                synced: row.get::<_, i64>("sync_current")? != 0,
                confirmed: row.get::<_, i64>("confirmed")? != 0,
            }))
        })?;
        Ok(rows
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect())
    }

    fn events_in_range_inner(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
        include_false_positives: bool,
        limit: Option<usize>,
    ) -> Result<Vec<Event>> {
        // SQLite treats a negative LIMIT as unbounded, which is exactly the
        // "no limit" case, so one prepared statement covers both callers.
        let limit = limit.map_or(-1i64, |n| n as i64);
        let mut stmt = self.conn.prepare(
            "SELECT * FROM events
             WHERE occurred_at >= ?1 AND occurred_at < ?2 AND deleted = 0
               AND (?3 OR false_positive_at IS NULL)
             ORDER BY occurred_at DESC
             LIMIT ?4",
        )?;
        let rows = stmt.query_map(
            params![
                from.to_rfc3339(),
                to.to_rfc3339(),
                include_false_positives,
                limit
            ],
            Self::row_to_event,
        )?;
        Ok(rows
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect())
    }

    /// Everything waiting to reach the server, not just events.
    ///
    /// The flush scheduler gates on this: a flag, a teach take, an enrollment
    /// deletion or a settings edit made while offline would otherwise never
    /// retry, because a count of events alone is zero and the scheduler would
    /// never wake the engine again.
    pub fn pending_work_count(&self) -> Result<i64> {
        let events = self.pending_count()?;

        let tombstones: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM events WHERE deleted = 1", [], |r| {
                    r.get(0)
                })?;

        // Only what a flush could send now. A document held back, or one whose event
        // is not in the PHR, would otherwise keep the scheduler flushing for nothing.
        let feedback = self.due_feedback_count()?;
        let flags = self.pending_legacy_flag_count()?;

        // A take of a class this build does not know never uploads
        // (`pending_enrollments` skips it), so counting it would keep the
        // scheduler flushing for work that can never finish.
        let known_classes = EventType::ALL
            .map(|class| format!("'{}'", class.as_str()))
            .join(", ");
        let enrollments: i64 = self.conn.query_row(
            &format!(
                "SELECT COUNT(*) FROM enrollment_examples
                 WHERE ((deleted = 0 AND synced_at IS NULL AND source_event_uuid IS NULL
                         AND class IN ({known_classes}))
                    OR (deleted = 1 AND synced_at IS NOT NULL))"
            ),
            [],
            |r| r.get(0),
        )?;

        let settings: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM settings
             WHERE updated_at IS NOT NULL
               AND (synced_at IS NULL OR synced_at < updated_at)",
            [],
            |r| r.get(0),
        )?;

        Ok(events + tombstones + feedback + flags + enrollments + settings)
    }

    /// Count of events that count: not deleted, not a reported misdetection.
    pub fn event_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM events WHERE deleted = 0 AND false_positive_at IS NULL",
            [],
            |r| r.get(0),
        )?)
    }

    /// Count of events awaiting upload (same predicate as [`Store::pending_events`]).
    /// Cheap for the tray's pending badge (SPEC §6) without materializing rows.
    pub fn pending_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM events
             WHERE uploaded_at IS NULL AND deleted = 0 AND reject_count < ?1",
            params![MAX_REJECTIONS],
            |r| r.get(0),
        )?)
    }

    // ----- event embeddings ---------------------------------------------------

    /// Retain the backbone embedding that produced an event (local-only; enables
    /// enrolling a reported false positive as a negative example). Skips empty
    /// embeddings — the heuristic backbone can produce none worth keeping.
    pub fn put_event_embedding(&self, uuid: &str, embedding: &[f32]) -> Result<()> {
        self.put_event_embedding_full(EventEmbeddingInsert {
            event_uuid: uuid,
            embedding,
            loudness: None,
            model_version: None,
            capture_device_id: None,
        })
    }

    /// Retain an event embedding together with its window's loudness, model and
    /// capture device. Skips empty embeddings, as above.
    pub fn put_event_embedding_full(&self, insert: EventEmbeddingInsert<'_>) -> Result<()> {
        if insert.embedding.is_empty() {
            return Ok(());
        }
        self.conn.execute(
            "INSERT OR REPLACE INTO event_embeddings
                (uuid, embedding, embedding_dim, model_version, peak_dbfs, mean_dbfs,
                 noise_floor_dbfs, capture_device_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                insert.event_uuid,
                f32_to_blob(insert.embedding),
                insert.embedding.len() as i64,
                insert.model_version,
                insert.loudness.map(|l| l.peak_dbfs),
                insert.loudness.map(|l| l.mean_dbfs),
                insert.loudness.map(|l| l.noise_floor_dbfs),
                insert.capture_device_id,
            ],
        )?;
        Ok(())
    }

    /// The retained embedding for an event with its window metadata.
    pub fn event_embedding(&self, uuid: &str) -> Result<Option<StoredEventEmbedding>> {
        Self::event_embedding_from(&self.conn, uuid)
    }

    fn event_embedding_from(conn: &Connection, uuid: &str) -> Result<Option<StoredEventEmbedding>> {
        Ok(conn
            .query_row(
                "SELECT embedding, model_version, peak_dbfs, mean_dbfs, noise_floor_dbfs,
                        capture_device_id
                   FROM event_embeddings
                  WHERE uuid = ?1 AND length(embedding) > 0 AND length(embedding) % 4 = 0",
                params![uuid],
                |row| {
                    let blob: Vec<u8> = row.get("embedding")?;
                    let peak: Option<f32> = row.get("peak_dbfs")?;
                    let mean: Option<f32> = row.get("mean_dbfs")?;
                    let floor: Option<f32> = row.get("noise_floor_dbfs")?;
                    Ok(StoredEventEmbedding {
                        embedding: blob_to_f32(&blob),
                        loudness: peak.zip(mean).zip(floor).map(
                            |((peak_dbfs, mean_dbfs), noise_floor_dbfs)| WindowLoudness {
                                peak_dbfs,
                                mean_dbfs,
                                noise_floor_dbfs,
                            },
                        ),
                        model_version: row.get("model_version")?,
                        capture_device_id: row.get("capture_device_id")?,
                    })
                },
            )
            .optional()?)
    }

    /// The stored embedding for an event, if one was retained.
    pub fn get_event_embedding(&self, uuid: &str) -> Result<Option<Vec<f32>>> {
        Ok(self
            .conn
            .query_row(
                "SELECT embedding FROM event_embeddings WHERE uuid = ?1",
                params![uuid],
                |r| r.get::<_, Vec<u8>>(0),
            )
            .optional()?
            .map(|blob| blob_to_f32(&blob)))
    }

    /// Drop one event's stored embedding (after it is consumed by a report).
    pub fn delete_event_embedding(&self, uuid: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM event_embeddings WHERE uuid = ?1",
            params![uuid],
        )?;
        Ok(())
    }

    /// Drop embeddings whose event is gone or occurred before `cutoff` — the
    /// event is no longer reportable in the UI, so its embedding is dead weight.
    pub fn prune_event_embeddings(&self, cutoff: DateTime<Utc>) -> Result<usize> {
        Ok(self.conn.execute(
            "DELETE FROM event_embeddings WHERE uuid NOT IN (
                SELECT uuid FROM events WHERE occurred_at >= ?1 AND deleted = 0
             )",
            params![cutoff.to_rfc3339()],
        )?)
    }

    // ----- settings -----------------------------------------------------------

    pub fn setting_get(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT value FROM settings WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?)
    }

    /// Write a setting as a *local* edit: stamps `updated_at = now`, which is
    /// what makes it win the next last-write-wins reconciliation with the PHR.
    pub fn setting_set(&self, key: &str, value: &str) -> Result<()> {
        let now = now_stamp();
        self.conn.execute(
            "INSERT INTO settings (key, value, updated_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value,
                                            updated_at = excluded.updated_at",
            params![key, value, now],
        )?;
        Ok(())
    }

    /// Adopt a value that came *from* the server.
    ///
    /// Records the server's timestamp as `updated_at`, not `now`. Stamping local
    /// time here would make the value we just accepted look like a fresh local
    /// edit, so the loser of a race would immediately re-push its adopted copy
    /// with a newer timestamp and the two machines would ping-pong forever.
    pub fn setting_set_synced(&self, key: &str, value: &str, server_time: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO settings (key, value, updated_at, synced_at) VALUES (?1, ?2, ?3, ?3)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value,
                                            updated_at = excluded.updated_at,
                                            synced_at = excluded.synced_at",
            params![key, value, server_time],
        )?;
        Ok(())
    }

    /// When a setting was last written, for last-write-wins comparison.
    pub fn setting_updated_at(&self, key: &str) -> Result<Option<DateTime<Utc>>> {
        let raw: Option<Option<String>> = self
            .conn
            .query_row(
                "SELECT updated_at FROM settings WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(raw
            .flatten()
            .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
            .map(|d| d.with_timezone(&Utc)))
    }

    /// The settings that sync to the PHR, with the newest local edit time among
    /// them. Deliberately excludes device-local keys — `server_url`,
    /// `patient_id`, `device_id`, `model_path` — and `mode`, which is per-machine
    /// network policy: pulling `offline-strict` onto a second machine would
    /// silently disable its sync.
    pub fn settings_doc(&self) -> Result<SettingsDoc> {
        let mut values = std::collections::BTreeMap::new();
        let mut updated_at: Option<DateTime<Utc>> = None;

        for key in SYNCED_SETTING_KEYS {
            if let Some(value) = self.setting_get(key)? {
                values.insert(key.to_string(), value);
            }
            if let Some(stamp) = self.setting_updated_at(key)? {
                updated_at = Some(updated_at.map_or(stamp, |current| current.max(stamp)));
            }
        }

        Ok(SettingsDoc { values, updated_at })
    }

    /// Adopt a server settings document, per key, skipping any key edited more
    /// recently here.
    ///
    /// The per-key check matters because the UI thread writes settings on its
    /// own connection: between the sync thread's GET and this apply, the user
    /// can move the sensitivity slider, and an unconditional write would clobber
    /// an edit made a second ago. Returns the keys actually changed.
    pub fn apply_settings_doc(&mut self, doc: &SettingsDoc) -> Result<Vec<String>> {
        let Some(server_time) = doc.updated_at else {
            return Ok(Vec::new());
        };
        let server_stamp = server_time.to_rfc3339();
        let mut changed = Vec::new();

        let tx = self.conn.transaction()?;
        for (key, value) in &doc.values {
            if !SYNCED_SETTING_KEYS.contains(&key.as_str()) {
                continue;
            }

            let local: Option<(String, Option<String>)> = tx
                .query_row(
                    "SELECT value, updated_at FROM settings WHERE key = ?1",
                    params![key],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;

            if let Some((local_value, local_stamp)) = &local {
                let local_time = local_stamp
                    .as_deref()
                    .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                    .map(|d| d.with_timezone(&Utc));
                if local_time.is_some_and(|t| t > server_time) {
                    continue;
                }
                if local_value == value {
                    continue;
                }
            }

            tx.execute(
                "INSERT INTO settings (key, value, updated_at, synced_at) VALUES (?1, ?2, ?3, ?3)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value,
                                                updated_at = excluded.updated_at,
                                                synced_at = excluded.synced_at",
                params![key, value, server_stamp],
            )?;
            changed.push(key.clone());
        }
        tx.commit()?;

        Ok(changed)
    }

    // ----- enrollment ---------------------------------------------------------

    /// Add an enrollment example; returns its row id.
    pub fn add_enrollment(
        &self,
        class: EventType,
        embedding: &[f32],
        is_negative: bool,
    ) -> Result<i64> {
        self.add_enrollment_with_quality(class, embedding, is_negative, None, None)
    }

    /// Add an enrollment and retain the quality observed against earlier takes.
    pub fn add_enrollment_with_quality(
        &self,
        class: EventType,
        embedding: &[f32],
        is_negative: bool,
        similarity: Option<f32>,
        separation: Option<f32>,
    ) -> Result<i64> {
        self.add_enrollment_full(EnrollmentInsert {
            class,
            embedding,
            is_negative,
            similarity,
            separation,
            peak_dbfs: None,
            peak_snr_db: None,
            capture_device_id: None,
            model_version: None,
            source_event_uuid: None,
            negative_scoped: false,
        })
    }

    /// Add an enrollment with full provenance. Generates the uuid that keys it
    /// against the PHR.
    pub fn add_enrollment_full(&self, insert: EnrollmentInsert<'_>) -> Result<i64> {
        Self::insert_enrollment(&self.conn, insert)
    }

    /// Add an enrollment in place of the live row `replaced`, atomically: the
    /// old row goes the way [`Store::delete_enrollment`] would send it, and is
    /// kept if the new one cannot be stored.
    pub fn replace_enrollment(&self, replaced: i64, insert: EnrollmentInsert<'_>) -> Result<i64> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        Self::remove_enrollment(&tx, replaced)?;
        let id = Self::insert_enrollment(&tx, insert)?;
        tx.commit()?;
        Ok(id)
    }

    fn insert_enrollment(conn: &Connection, insert: EnrollmentInsert<'_>) -> Result<i64> {
        let uuid = uuid::Uuid::new_v4();
        conn.execute(
            "INSERT INTO enrollment_examples
                (uuid, class, embedding, is_negative, created_at, similarity, separation,
                 peak_dbfs, model_version, source_event_uuid, negative_scoped, peak_snr_db,
                 capture_device_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                uuid.as_bytes().as_slice(),
                insert.class.as_str(),
                f32_to_blob(insert.embedding),
                insert.is_negative as i64,
                now_stamp(),
                insert.similarity,
                insert.separation,
                insert.peak_dbfs,
                insert.model_version,
                insert.source_event_uuid,
                insert.negative_scoped as i64,
                insert.peak_snr_db,
                insert.capture_device_id,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// All live enrollments, embeddings included. Rows with an unknown class are
    /// skipped (logged). Use [`Store::enrollment_summaries`] for display.
    pub fn enrollments(&self) -> Result<Vec<StoredEnrollment>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, uuid, class, embedding, is_negative, created_at, similarity, separation,
                    peak_dbfs, model_version, source_event_uuid, synced_at, negative_scoped,
                    peak_snr_db, capture_device_id
             FROM enrollment_examples WHERE deleted = 0 ORDER BY id",
        )?;
        let rows = stmt.query_map([], Self::row_to_enrollment)?;
        Ok(rows
            .filter_map(rusqlite::Result::transpose)
            .collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// All live enrollments without their embeddings, oldest first. Rows with an
    /// unknown class are skipped — silently, since this runs per UI repaint;
    /// [`Store::classifier_enrollments`] logs them when the matcher is rebuilt.
    pub fn enrollment_summaries(&self) -> Result<Vec<EnrollmentSummary>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, class, is_negative, created_at, similarity, separation, peak_dbfs,
                    model_version, source_event_uuid, synced_at IS NOT NULL,
                    peak_snr_db
             FROM enrollment_examples WHERE deleted = 0 ORDER BY id",
        )?;
        let rows = stmt.query_map([], |row| {
            let Some(class) = EventType::parse(&row.get::<_, String>(1)?) else {
                return Ok(None);
            };
            Ok(Some(EnrollmentSummary {
                id: row.get(0)?,
                class,
                is_negative: row.get(2)?,
                created_at: row.get(3)?,
                similarity: row.get(4)?,
                separation: row.get(5)?,
                peak_dbfs: row.get(6)?,
                model_version: row.get(7)?,
                source_event_uuid: row.get(8)?,
                synced: row.get(9)?,
                peak_snr_db: row.get(10)?,
            }))
        })?;
        Ok(rows
            .filter_map(rusqlite::Result::transpose)
            .collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// The exact live matcher view: physical guided Teach rows plus virtual
    /// examples derived from canonical event feedback. Legacy physical rows
    /// carrying `source_event_uuid` never participate.
    pub fn classifier_enrollments(&self) -> Result<Vec<Enrollment>> {
        Ok(self
            .classifier_examples()?
            .into_iter()
            .map(|example| example.enrollment)
            .collect())
    }

    fn classifier_examples(&self) -> Result<Vec<ClassifierExample>> {
        let mut stmt = self.conn.prepare(
            "SELECT class, embedding, is_negative, negative_scoped, uuid FROM (
                SELECT class, embedding, is_negative, negative_scoped, uuid,
                       id AS ordering
                  FROM enrollment_examples
                 WHERE deleted = 0 AND source_event_uuid IS NULL
                UNION ALL
                SELECT CASE feedback.state
                           WHEN 'corrected' THEN feedback.target_class
                           ELSE feedback.original_class
                       END,
                       feedback.embedding, 0, 0, NULL,
                       1000000000000 + feedback.rowid * 2
                  FROM event_feedback feedback
                 WHERE feedback.embedding IS NOT NULL
                   AND feedback.state IN ('confirmed', 'corrected')
                UNION ALL
                SELECT feedback.original_class, feedback.embedding, 1,
                       CASE feedback.state WHEN 'corrected' THEN 1 ELSE 0 END, NULL,
                       1000000000001 + feedback.rowid * 2
                  FROM event_feedback feedback
                 WHERE feedback.embedding IS NOT NULL
                   AND feedback.state IN ('corrected', 'false_positive')
             ) ORDER BY ordering",
        )?;
        let rows = stmt.query_map([], |row| {
            let class: String = row.get(0)?;
            let blob: Vec<u8> = row.get(1)?;
            let Some(class) = EventType::parse(&class) else {
                eprintln!("store: skipping matcher example: unknown class {class:?}");
                return Ok(None);
            };
            let is_negative = row.get::<_, i64>(2)? != 0;
            let negative_scoped = row.get::<_, i64>(3)? != 0;
            Ok(Some(ClassifierExample {
                enrollment: Enrollment {
                    class,
                    embedding: blob_to_f32(&blob),
                    is_negative,
                    negative_scoped,
                },
                guided_uuid: row.get(4)?,
            }))
        })?;
        Ok(rows
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect())
    }

    /// Loudness of every positive in [`classifier_enrollments`], from the exact
    /// window that was embedded. Includes feedback on events another device
    /// recorded. Levels and device are `None` where they were never recorded or
    /// not synced, as for takes pulled from another machine: unknown is left to
    /// the reader to reject, never presumed to be this device.
    ///
    /// [`classifier_enrollments`]: Self::classifier_enrollments
    pub fn classifier_loudness_samples(&self) -> Result<Vec<LoudnessSample>> {
        let mut stmt = self.conn.prepare(
            "SELECT class, peak_snr_db, capture_device_id
               FROM enrollment_examples
              WHERE deleted = 0 AND source_event_uuid IS NULL AND is_negative = 0
             UNION ALL
             SELECT CASE feedback.state
                        WHEN 'corrected' THEN feedback.target_class
                        ELSE feedback.original_class
                    END,
                    feedback.peak_dbfs - feedback.noise_floor_dbfs,
                    feedback.capture_device_id
               FROM event_feedback feedback
              WHERE feedback.embedding IS NOT NULL
                AND feedback.state IN ('confirmed', 'corrected')",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get(1)?, row.get(2)?))
        })?;
        let mut samples = Vec::new();
        for row in rows {
            let (class, peak_snr_db, capture_device_id) = row?;
            // An unknown class is reported when the matcher itself is loaded.
            if let Some(class) = EventType::parse(&class) {
                samples.push(LoudnessSample {
                    class,
                    peak_snr_db,
                    capture_device_id,
                });
            }
        }
        Ok(samples)
    }

    /// Positive examples per class that count toward activation, including
    /// virtual feedback-derived positives and excluding obsolete physical source
    /// rows. Near-duplicate guided takes count once — see
    /// [`independent_takes`]. Exactly what [`Store::prototype_matcher`] uses.
    pub fn classifier_enrollment_counts(
        &self,
    ) -> Result<std::collections::HashMap<EventType, i64>> {
        Ok(activation_counts(
            &self.classifier_examples()?,
            &self.take_policy()?,
        ))
    }

    /// What [`Store::classifier_enrollment_counts`] would report for `class` if
    /// the guided take `replaced` had this embedding instead.
    pub fn classifier_count_after_replacing(
        &self,
        class: EventType,
        replaced: &[u8],
        embedding: &[f32],
    ) -> Result<i64> {
        let mut examples = self.classifier_examples()?;
        for example in &mut examples {
            if example.guided_uuid.as_deref() == Some(replaced) {
                example.enrollment.embedding = embedding.to_vec();
            }
        }
        let counts = activation_counts(&examples, &self.take_policy()?);
        Ok(counts.get(&class).copied().unwrap_or(0))
    }

    /// The personalized matcher over everything taught so far, or `None` when
    /// that is nothing.
    pub fn prototype_matcher(
        &self,
        sim_threshold: f32,
        negative_margin: f32,
    ) -> Result<Option<PrototypeMatcher>> {
        let examples = self.classifier_examples()?;
        if examples.is_empty() {
            return Ok(None);
        }
        let counts = activation_counts(&examples, &self.take_policy()?);
        let enrollments: Vec<Enrollment> = examples.into_iter().map(|e| e.enrollment).collect();
        Ok(Some(
            PrototypeMatcher::from_enrollments(&enrollments, sim_threshold, negative_margin)
                .with_example_counts(&counts),
        ))
    }

    /// Near-duplicate and size limits for guided takes, from settings rows.
    pub fn take_policy(&self) -> Result<TakePolicy> {
        let mut rows = std::collections::HashMap::new();
        for key in [
            TEACH_DUPLICATE_SIMILARITY,
            TEACH_DUPLICATE_SNR_DB,
            TEACH_MAX_TAKES_PER_CLASS,
        ] {
            rows.insert(key, self.setting_get(key)?);
        }
        Ok(TakePolicy::from_settings(|key| rows.get(key)?.clone()))
    }

    /// Live guided Teach takes of one class, oldest first.
    pub fn guided_takes(&self, class: EventType) -> Result<Vec<StoredEnrollment>> {
        let mut takes = self.enrollments()?;
        takes.retain(|stored| {
            stored.enrollment.class == class
                && !stored.enrollment.is_negative
                && stored.source_event_uuid.is_none()
        });
        Ok(takes)
    }

    /// The guided take that `embedding` nearly repeats, if any, and how similar
    /// the two are.
    pub fn near_duplicate_take(
        &self,
        class: EventType,
        embedding: &[f32],
        peak_snr_db: Option<f32>,
    ) -> Result<Option<(StoredEnrollment, f32)>> {
        let mut takes = self.guided_takes(class)?;
        let candidate = Take {
            uuid: &[],
            embedding,
            peak_snr_db,
        };
        let compared: Vec<Take<'_>> = takes.iter().map(StoredEnrollment::as_take).collect();
        let nearest = nearest_duplicate(&compared, candidate, &self.take_policy()?);
        Ok(nearest.map(|(index, similarity)| (takes.swap_remove(index), similarity)))
    }

    /// Changes whenever the database does, through this connection or another,
    /// so a caller can tell that something it derived may be stale.
    pub fn change_stamp(&self) -> Result<(i64, i64)> {
        Ok((
            self.conn
                .query_row("PRAGMA data_version", [], |row| row.get(0))?,
            self.conn
                .query_row("SELECT total_changes()", [], |row| row.get(0))?,
        ))
    }

    /// Whether `id` names a live guided Teach take — the same filter
    /// `training_groups` applies before it mints that row's `guided:{id}`
    /// group id. Lets `remove_training_group` tell a stale or foreign id
    /// apart from one it can actually delete, the same way it checks an event
    /// uuid's existence before clearing canonical feedback.
    pub fn guided_take_exists(&self, id: i64) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM enrollment_examples
               WHERE id = ?1 AND deleted = 0 AND is_negative = 0
                 AND source_event_uuid IS NULL)",
            params![id],
            |row| row.get(0),
        )?)
    }

    /// Rust-owned training provenance. Guided takes are individual units;
    /// feedback is grouped by event even when it derives two matcher examples.
    pub fn training_groups(&self) -> Result<Vec<TrainingGroup>> {
        let mut groups = Vec::new();
        for stored in self.enrollment_summaries()? {
            if stored.source_event_uuid.is_some() || stored.is_negative {
                continue;
            }
            groups.push(TrainingGroup {
                group_id: format!("guided:{}", stored.id),
                provenance: EnrollmentProvenance::GuidedTake,
                class: stored.class,
                original_class: None,
                created_at: stored.created_at,
                peak_dbfs: stored.peak_dbfs,
                peak_snr_db: stored.peak_snr_db,
                model_version: stored.model_version,
                synced: stored.synced,
            });
        }

        let mut stmt = self.conn.prepare(
            "SELECT feedback.event_uuid, feedback.state, feedback.target_class,
                    feedback.original_class, feedback.feedback_updated_at,
                    feedback.peak_dbfs, feedback.model_version, feedback.synced_at,
                    feedback.noise_floor_dbfs
               FROM event_feedback feedback
              WHERE feedback.state != 'none'
              ORDER BY feedback.feedback_updated_at, feedback.event_uuid",
        )?;
        let rows = stmt.query_map([], |row| {
            let state: String = row.get(1)?;
            let target: Option<String> = row.get(2)?;
            let original: String = row.get(3)?;
            let Some(original_class) = EventType::parse(&original) else {
                return Ok(None);
            };
            let (provenance, class, group_original) = match state.as_str() {
                "confirmed" => (EnrollmentProvenance::ConfirmedEvent, original_class, None),
                "corrected" => {
                    let Some(class) = target.as_deref().and_then(EventType::parse) else {
                        return Ok(None);
                    };
                    (
                        EnrollmentProvenance::CorrectedEvent,
                        class,
                        Some(original_class),
                    )
                }
                "false_positive" => (
                    EnrollmentProvenance::FalsePositiveSuppression,
                    original_class,
                    None,
                ),
                _ => return Ok(None),
            };
            let peak_dbfs: Option<f32> = row.get(5)?;
            Ok(Some(TrainingGroup {
                group_id: row.get(0)?,
                provenance,
                class,
                original_class: group_original,
                created_at: row.get(4)?,
                peak_dbfs,
                peak_snr_db: peak_snr_db(peak_dbfs, row.get(8)?),
                model_version: row.get(6)?,
                synced: row.get::<_, Option<String>>(7)?.is_some(),
            }))
        })?;
        groups.extend(
            rows.collect::<rusqlite::Result<Vec<_>>>()?
                .into_iter()
                .flatten(),
        );
        Ok(groups)
    }

    /// Decode a row, or `Ok(None)` (logged) if its class is unknown — corrupt, or
    /// written by a newer build. As with [`Store::row_to_event`], coercing it to
    /// some default would misreport it: here, as training for the wrong class.
    fn row_to_enrollment(row: &rusqlite::Row) -> rusqlite::Result<Option<StoredEnrollment>> {
        let id: i64 = row.get("id")?;
        let class: String = row.get("class")?;
        let Some(class) = EventType::parse(&class) else {
            eprintln!("store: skipping enrollment {id}: unknown class {class:?}");
            return Ok(None);
        };
        let blob: Vec<u8> = row.get("embedding")?;
        let synced_at: Option<String> = row.get("synced_at")?;
        Ok(Some(StoredEnrollment {
            id,
            uuid: row.get("uuid")?,
            enrollment: Enrollment {
                class,
                embedding: blob_to_f32(&blob),
                is_negative: row.get::<_, i64>("is_negative")? != 0,
                negative_scoped: row.get::<_, i64>("negative_scoped")? != 0,
            },
            created_at: row.get("created_at")?,
            similarity: row.get("similarity")?,
            separation: row.get("separation")?,
            peak_dbfs: row.get("peak_dbfs")?,
            peak_snr_db: row.get("peak_snr_db")?,
            capture_device_id: row.get("capture_device_id")?,
            model_version: row.get("model_version")?,
            source_event_uuid: row.get("source_event_uuid")?,
            synced: synced_at.is_some(),
        }))
    }

    /// Delete one enrollment example. Unsynced rows vanish immediately; rows the
    /// server has seen become tombstones so the removal can be propagated.
    pub fn delete_enrollment(&self, id: i64) -> Result<EnrollmentDeletion> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let removed = Self::remove_enrollment(&tx, id)?;
        let sync_required = Self::enrollment_tombstone_pending(&tx, id)?;
        tx.commit()?;
        Ok(EnrollmentDeletion {
            removed,
            sync_required,
        })
    }

    fn remove_enrollment(conn: &Connection, id: i64) -> Result<bool> {
        let deleted = conn.execute(
            "DELETE FROM enrollment_examples WHERE id = ?1 AND synced_at IS NULL",
            params![id],
        )?;
        let tombstoned = conn.execute(
            "UPDATE enrollment_examples SET deleted = 1
              WHERE id = ?1 AND synced_at IS NOT NULL AND deleted = 0",
            params![id],
        )?;
        Ok(deleted > 0 || tombstoned > 0)
    }

    /// Whether a tombstoned enrollment row still owes the PHR a deletion.
    /// Mirrors the enrollment half of the `sync_required` EXISTS check
    /// `apply_event_feedback` and `clear_all_event_feedback` run for the same
    /// question, scoped to one row's id rather than to an event uuid — a
    /// guided Teach take has no owning event, so there is nothing else for
    /// its removal to depend on.
    fn enrollment_tombstone_pending(conn: &Connection, id: i64) -> Result<bool> {
        Ok(conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM enrollment_examples
               WHERE id = ?1 AND deleted = 1 AND synced_at IS NOT NULL)",
            params![id],
            |row| row.get(0),
        )?)
    }

    /// Delete all positive and negative physical examples for one class.
    pub fn delete_enrollments_for_class(&self, class: EventType) -> Result<usize> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let deleted = tx.execute(
            "DELETE FROM enrollment_examples
              WHERE class = ?1 AND deleted = 0 AND synced_at IS NULL",
            params![class.as_str()],
        )?;
        let tombstoned = tx.execute(
            "UPDATE enrollment_examples SET deleted = 1
              WHERE class = ?1 AND deleted = 0 AND synced_at IS NOT NULL",
            params![class.as_str()],
        )?;
        tx.commit()?;
        Ok(deleted + tombstoned)
    }

    /// Delete every physical enrollment example. Event history and canonical
    /// feedback documents are untouched.
    pub fn delete_all_enrollments(&self) -> Result<usize> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let deleted = tx.execute(
            "DELETE FROM enrollment_examples WHERE deleted = 0 AND synced_at IS NULL",
            [],
        )?;
        let tombstoned = tx.execute(
            "UPDATE enrollment_examples SET deleted = 1
              WHERE deleted = 0 AND synced_at IS NOT NULL",
            [],
        )?;
        tx.commit()?;
        Ok(deleted + tombstoned)
    }

    /// Count of negative examples (learned false-positive suppressions).
    pub fn negative_enrollment_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM enrollment_examples WHERE is_negative = 1 AND deleted = 0",
            [],
            |r| r.get(0),
        )?)
    }

    /// Forget every learned false-positive suppression, keeping taught takes.
    pub fn delete_negative_enrollments(&self) -> Result<usize> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let deleted = tx.execute(
            "DELETE FROM enrollment_examples
              WHERE is_negative = 1 AND deleted = 0 AND synced_at IS NULL",
            [],
        )?;
        let tombstoned = tx.execute(
            "UPDATE enrollment_examples SET deleted = 1
              WHERE is_negative = 1 AND deleted = 0 AND synced_at IS NOT NULL",
            [],
        )?;
        tx.commit()?;
        Ok(deleted + tombstoned)
    }

    // ----- enrollment sync ----------------------------------------------------

    /// Live enrollments the server has not seen yet. Rows with an unknown class
    /// are skipped (logged) and do not use up `limit`; a `LIMIT` in SQL would let
    /// a full page of them hide every uploadable take queued behind it.
    pub fn pending_enrollments(&self, limit: usize) -> Result<Vec<StoredEnrollment>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, uuid, class, embedding, is_negative, created_at, similarity, separation,
                    peak_dbfs, model_version, source_event_uuid, synced_at, negative_scoped,
                    peak_snr_db, capture_device_id
             FROM enrollment_examples
             WHERE deleted = 0 AND synced_at IS NULL AND source_event_uuid IS NULL
             ORDER BY id",
        )?;
        let rows = stmt.query_map([], Self::row_to_enrollment)?;
        Ok(rows
            .filter_map(rusqlite::Result::transpose)
            .take(limit)
            .collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Uuids of enrollments deleted here that the server still has.
    pub fn pending_enrollment_deletions(&self, limit: usize) -> Result<Vec<Vec<u8>>> {
        let mut stmt = self.conn.prepare(
            "SELECT uuid FROM enrollment_examples
             WHERE deleted = 1 AND synced_at IS NOT NULL
             ORDER BY id LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| r.get::<_, Vec<u8>>(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn mark_enrollments_synced(&self, uuids: &[Vec<u8>]) -> Result<()> {
        let now = now_stamp();
        for uuid in uuids {
            self.conn.execute(
                "UPDATE enrollment_examples SET synced_at = ?2 WHERE uuid = ?1",
                params![uuid, now],
            )?;
        }
        Ok(())
    }

    /// Drop rows whose deletion the server has confirmed — the tombstone has
    /// done its job.
    pub fn purge_enrollments(&self, uuids: &[Vec<u8>]) -> Result<()> {
        for uuid in uuids {
            self.conn.execute(
                "DELETE FROM enrollment_examples WHERE uuid = ?1 AND deleted = 1",
                params![uuid],
            )?;
        }
        Ok(())
    }

    /// Insert an enrollment pulled from the server, ignoring one already known
    /// (including one deleted here — a local delete must not be resurrected by
    /// the next pull). Returns whether a row was actually added.
    pub fn upsert_remote_enrollment(&self, remote: &RemoteEnrollment) -> Result<bool> {
        let changed = self.conn.execute(
            "INSERT OR IGNORE INTO enrollment_examples
                (uuid, class, embedding, is_negative, created_at, similarity, separation,
                 peak_dbfs, model_version, source_event_uuid, synced_at, negative_scoped, deleted)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                remote.uuid,
                remote.class.as_str(),
                f32_to_blob(&remote.embedding),
                remote.is_negative as i64,
                remote.created_at,
                remote.similarity,
                remote.separation,
                remote.peak_dbfs,
                remote.model_version,
                remote.source_event_uuid,
                now_stamp(),
                remote.negative_scoped as i64,
                remote.source_event_uuid.is_some() as i64,
            ],
        )?;
        Ok(changed > 0)
    }

    /// Count of positive (non-negative) examples per class.
    pub fn enrollment_counts(&self) -> Result<std::collections::HashMap<EventType, i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT class, COUNT(*) FROM enrollment_examples
             WHERE is_negative = 0 AND deleted = 0 GROUP BY class",
        )?;
        let rows = stmt.query_map([], |row| {
            let class: String = row.get(0)?;
            let count: i64 = row.get(1)?;
            Ok((class, count))
        })?;
        let mut out = std::collections::HashMap::new();
        for r in rows {
            let (class, count) = r?;
            if let Some(et) = EventType::parse(&class) {
                out.insert(et, count);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
impl Store {
    /// A live, unsynced take as a newer build with a larger taxonomy leaves it.
    pub(crate) fn add_enrollment_with_unknown_class(&self) {
        let id = self
            .add_enrollment(EventType::Cough, &[1.0, 0.0], false)
            .unwrap();
        self.conn
            .execute(
                "UPDATE enrollment_examples SET class = 'future_class' WHERE id = ?1",
                params![id],
            )
            .unwrap();
    }
}

fn feedback_classifier_effect(feedback: &EventFeedback) -> Vec<(EventType, bool, bool, Vec<u8>)> {
    let original_class = feedback.original_class;
    let Some(embedding) = feedback.embedding.as_deref() else {
        return Vec::new();
    };
    let blob = f32_to_blob(embedding);
    match feedback.state {
        EventFeedbackState::None => Vec::new(),
        EventFeedbackState::Confirmed => {
            vec![(original_class, false, false, blob)]
        }
        EventFeedbackState::Corrected => {
            let Some(target) = feedback.target_class else {
                return Vec::new();
            };
            vec![
                (original_class, true, true, blob.clone()),
                (target, false, false, blob),
            ]
        }
        EventFeedbackState::FalsePositive => {
            vec![(original_class, true, false, blob)]
        }
    }
}

fn parse_source(s: &str) -> Source {
    match s {
        "desktop-win" => Source::DesktopWin,
        "mobile-ios" => Source::MobileIos,
        "mobile-android" => Source::MobileAndroid,
        _ => Source::DesktopMac,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn sample_event(uuid: &str) -> Event {
        Event {
            uuid: uuid.to_string(),
            event_type: EventType::Sniffle,
            occurred_at: Utc::now(),
            tz_offset_min: -420,
            duration_ms: 900,
            confidence: 0.7,
            burst_count: 2,
            peak_dbfs: Some(-12.0),
            mean_dbfs: Some(-24.0),
            noise_floor_dbfs: Some(-55.0),
            uncertainty: Some(DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: Some(RunnerUpClass::Event(EventType::Cough)),
                runner_up_score: Some(0.5),
                margin: Some(0.2),
            }),
            model_version: "band-heuristic@0".to_string(),
            source: Source::DesktopMac,
            device_id: "dev-1".to_string(),
            uploaded_at: None,
            deleted: false,
            false_positive_at: None,
            corrected_to: None,
            corrected_at: None,
            reject_count: 0,
            rejected_at: None,
        }
    }

    pub(super) fn feedback_input(
        desired_state: EventFeedbackState,
        target_class: Option<EventType>,
    ) -> FeedbackMutationInput {
        FeedbackMutationInput {
            desired_state,
            target_class,
            actor_device_id: "actor-device".to_string(),
        }
    }

    /// Recreate the on-disk schema as it was after migration `version`. Undoes
    /// newest-first, so a new migration needs only its own entry at the top.
    fn rewind_schema_to(store: &Store, version: i64) {
        let undo: &[(i64, &str)] = &[
            (16, "DROP TABLE monitoring_intervals;"),
            (15, "ALTER TABLE events DROP COLUMN user_reported;"),
            (
                14,
                "ALTER TABLE events DROP COLUMN runner_up_class;
                 ALTER TABLE events DROP COLUMN runner_up_score;
                 ALTER TABLE events DROP COLUMN decision_margin;
                 ALTER TABLE events DROP COLUMN win_source;",
            ),
            (
                13,
                "DROP TRIGGER event_feedback_goes_with_its_event;
                 ALTER TABLE event_feedback RENAME TO event_feedback_13;
                 DROP INDEX idx_event_feedback_state;
                 CREATE TABLE event_feedback (
                    event_uuid          TEXT PRIMARY KEY
                                        REFERENCES events(uuid) ON DELETE CASCADE,
                    state               TEXT NOT NULL
                                        CHECK (state IN ('none','confirmed','corrected','false_positive')),
                    target_class        TEXT NULL,
                    embedding           BLOB NULL,
                    embedding_dim       INTEGER NULL,
                    model_version       TEXT NULL,
                    peak_dbfs           REAL NULL,
                    mean_dbfs           REAL NULL,
                    noise_floor_dbfs    REAL NULL,
                    capture_device_id   TEXT NULL,
                    actor_device_id     TEXT NOT NULL,
                    feedback_updated_at TEXT NOT NULL,
                    synced_at           TEXT NULL,
                    server_revision     INTEGER NOT NULL DEFAULT 0,
                    CHECK ((state = 'corrected' AND target_class IS NOT NULL)
                        OR (state != 'corrected' AND target_class IS NULL)),
                    CHECK ((embedding IS NULL AND embedding_dim IS NULL)
                        OR (embedding IS NOT NULL AND embedding_dim > 0
                            AND length(embedding) = embedding_dim * 4))
                 );
                 INSERT INTO event_feedback
                 SELECT event_uuid, state, target_class, embedding, embedding_dim,
                        model_version, peak_dbfs, mean_dbfs, noise_floor_dbfs,
                        capture_device_id, actor_device_id, feedback_updated_at,
                        synced_at, server_revision
                   FROM event_feedback_13;
                 DROP TABLE event_feedback_13;
                 CREATE INDEX idx_event_feedback_state ON event_feedback (state);",
            ),
            (
                12,
                "ALTER TABLE event_embeddings DROP COLUMN embedding_dim;
                 ALTER TABLE event_embeddings DROP COLUMN model_version;
                 ALTER TABLE event_embeddings DROP COLUMN peak_dbfs;
                 ALTER TABLE event_embeddings DROP COLUMN mean_dbfs;
                 ALTER TABLE event_embeddings DROP COLUMN noise_floor_dbfs;
                 ALTER TABLE event_embeddings DROP COLUMN capture_device_id;
                 ALTER TABLE enrollment_examples DROP COLUMN peak_snr_db;
                 ALTER TABLE enrollment_examples DROP COLUMN capture_device_id;",
            ),
            (
                11,
                "DROP TABLE event_feedback;
                 DROP INDEX idx_enroll_source_event;",
            ),
        ];
        for (undone, sql) in undo.iter().filter(|(v, _)| *v > version) {
            store.conn.execute_batch(sql).unwrap();
            store
                .conn
                .execute(
                    "DELETE FROM schema_migrations WHERE version = ?1",
                    params![undone],
                )
                .unwrap();
        }
        assert_eq!(store.schema_version().unwrap(), version);
    }

    #[test]
    fn migrations_apply_and_are_idempotent() {
        let mut store = Store::open_in_memory().unwrap();
        let latest = store.schema_version().unwrap();
        // Contiguous: a gap would mean a migration was skipped.
        let applied: i64 = store
            .conn
            .query_row("SELECT COUNT(*) FROM schema_migrations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(applied, latest);
        // Re-running migrate on the same connection is a no-op.
        store.migrate().unwrap();
        assert_eq!(store.schema_version().unwrap(), latest);
    }

    const WINDOW: WindowLoudness = WindowLoudness {
        peak_dbfs: -21.5,
        mean_dbfs: -29.25,
        noise_floor_dbfs: -52.75,
    };

    fn levels_of(feedback: &EventFeedback) -> [Option<f32>; 3] {
        [
            feedback.peak_dbfs,
            feedback.mean_dbfs,
            feedback.noise_floor_dbfs,
        ]
    }

    /// Window levels, model and capture device reach the canonical feedback
    /// document unchanged, distinct from the event-wide levels, and outlive the
    /// short-lived event embedding through a later re-correction.
    #[test]
    fn window_metadata_survives_persistence_and_feedback_derivation() {
        let store = Store::open_in_memory().unwrap();
        let event = sample_event("measured");
        store.insert_event(&event).unwrap();
        store
            .put_event_embedding_full(EventEmbeddingInsert {
                event_uuid: &event.uuid,
                embedding: &[0.1, 0.2],
                loudness: Some(WINDOW),
                model_version: Some("backbone@7"),
                capture_device_id: Some("mic-device"),
            })
            .unwrap();
        let retained = store.event_embedding(&event.uuid).unwrap().unwrap();
        assert_eq!(retained.embedding, vec![0.1, 0.2]);
        assert_eq!(retained.loudness, Some(WINDOW));

        let measured = [Some(-21.5), Some(-29.25), Some(-52.75)];
        let check = |target| {
            store
                .apply_event_feedback(
                    &event.uuid,
                    feedback_input(EventFeedbackState::Corrected, Some(target)),
                )
                .unwrap();
            let feedback = store.event_feedback(&event.uuid).unwrap().unwrap();
            assert_eq!(feedback.target_class, Some(target));
            assert_eq!(levels_of(&feedback), measured);
            assert_eq!(feedback.embedding_dim, Some(2));
            assert_eq!(feedback.model_version.as_deref(), Some("backbone@7"));
            assert_eq!(feedback.capture_device_id.as_deref(), Some("mic-device"));
            assert_eq!(feedback.actor_device_id, "actor-device");
        };
        check(EventType::Hawk);
        store.delete_event_embedding(&event.uuid).unwrap();
        check(EventType::NoseBlow);

        let group = &store.training_groups().unwrap()[0];
        assert_eq!(group.peak_dbfs, Some(-21.5));
        assert_eq!(group.peak_snr_db, Some(31.25));

        store.clear_all_event_feedback("actor-device").unwrap();
        let cleared = store.event_feedback(&event.uuid).unwrap().unwrap();
        assert_eq!(levels_of(&cleared), measured);
        // The event keeps its own, session-wide levels.
        let stored = store.get_event(&event.uuid).unwrap().unwrap();
        assert_eq!(stored.peak_dbfs, event.peak_dbfs);
    }

    /// The loudness samples cover exactly the matcher's positives, each with its
    /// own window's level and device, and nothing filled in where none is known.
    #[test]
    fn loudness_samples_follow_the_matchers_positives() {
        let store = Store::open_in_memory().unwrap();
        let take = |class, is_negative, peak_snr_db, capture_device_id| {
            store
                .add_enrollment_full(EnrollmentInsert {
                    class,
                    embedding: &[0.1, 0.2],
                    is_negative,
                    similarity: None,
                    separation: None,
                    peak_dbfs: Some(-20.0),
                    peak_snr_db,
                    capture_device_id,
                    model_version: None,
                    source_event_uuid: None,
                    negative_scoped: false,
                })
                .unwrap()
        };
        take(EventType::Hawk, false, Some(24.5), Some("here"));
        take(EventType::Hawk, false, Some(30.0), Some("elsewhere"));
        take(EventType::Hawk, false, None, None);
        take(EventType::Hawk, true, Some(50.0), Some("here"));

        for (uuid, state, target) in [
            ("ok", EventFeedbackState::Confirmed, None),
            (
                "fix",
                EventFeedbackState::Corrected,
                Some(EventType::NoseBlow),
            ),
            ("bad", EventFeedbackState::FalsePositive, None),
        ] {
            let event = sample_event(uuid);
            store.insert_event(&event).unwrap();
            store
                .put_event_embedding_full(EventEmbeddingInsert {
                    event_uuid: uuid,
                    embedding: &[0.1, 0.2],
                    loudness: Some(WINDOW),
                    model_version: None,
                    capture_device_id: Some("mic-device"),
                })
                .unwrap();
            store
                .apply_event_feedback(uuid, feedback_input(state, target))
                .unwrap();
        }

        // Feedback on events another device recorded has no event here.
        let remote = |uuid: &str, state, target_class| EventFeedback {
            event_uuid: uuid.to_string(),
            original_class: EventType::Cough,
            state,
            target_class,
            embedding: Some(vec![0.1, 0.2]),
            embedding_dim: Some(2),
            model_version: None,
            peak_dbfs: Some(-20.0),
            mean_dbfs: Some(-30.0),
            noise_floor_dbfs: Some(-60.0),
            capture_device_id: Some("phone".to_string()),
            actor_device_id: "phone".to_string(),
            feedback_updated_at: "2026-07-01T09:00:00.000001Z".to_string(),
            synced_at: None,
            server_revision: 1,
        };
        store
            .reconcile_feedback(
                &[
                    remote("remote-ok", EventFeedbackState::Confirmed, None),
                    remote(
                        "remote-fix",
                        EventFeedbackState::Corrected,
                        Some(EventType::Sniffle),
                    ),
                    remote("remote-bad", EventFeedbackState::FalsePositive, None),
                ],
                None,
            )
            .unwrap();
        assert!(store.get_event("remote-ok").unwrap().is_none());

        let sample = |class, peak_snr_db, device: Option<&str>| LoudnessSample {
            class,
            peak_snr_db,
            capture_device_id: device.map(str::to_string),
        };
        let mut samples = store.classifier_loudness_samples().unwrap();
        samples.sort_by_key(|s| (s.class.as_str(), s.capture_device_id.clone()));
        let confirmed = sample_event("ok").event_type;
        let mut expected = vec![
            sample(EventType::Hawk, Some(24.5), Some("here")),
            sample(EventType::Hawk, Some(30.0), Some("elsewhere")),
            sample(EventType::Hawk, None, None),
            sample(confirmed, Some(31.25), Some("mic-device")),
            sample(EventType::NoseBlow, Some(31.25), Some("mic-device")),
            sample(EventType::Cough, Some(40.0), Some("phone")),
            sample(EventType::Sniffle, Some(40.0), Some("phone")),
        ];
        expected.sort_by_key(|s| (s.class.as_str(), s.capture_device_id.clone()));
        assert_eq!(samples, expected);

        let positives = store.classifier_enrollments().unwrap();
        let positives = positives.iter().filter(|e| !e.is_negative).count();
        assert_eq!(samples.len(), positives);
    }

    /// Rows from before migration 12 gain no invented levels, and remain fully
    /// usable for feedback even though their event has event-wide levels.
    #[test]
    fn migration_leaves_unknown_window_metadata_null() {
        let mut store = Store::open_in_memory().unwrap();
        let event = sample_event("legacy");
        assert!(event.peak_dbfs.is_some());
        store.insert_event(&event).unwrap();
        store
            .add_enrollment(EventType::Hawk, &[0.8, 0.2, 0.0], false)
            .unwrap();
        rewind_schema_to(&store, 11);
        store
            .conn
            .execute(
                "INSERT INTO event_embeddings (uuid, embedding) VALUES (?1, ?2)",
                params![event.uuid, f32_to_blob(&[0.1, 0.2, 0.3])],
            )
            .unwrap();
        store.migrate().unwrap();

        assert_eq!(
            store.event_embedding(&event.uuid).unwrap().unwrap(),
            StoredEventEmbedding {
                embedding: vec![0.1, 0.2, 0.3],
                loudness: None,
                model_version: None,
                capture_device_id: None,
            }
        );
        let dimension: Option<i64> = store
            .conn
            .query_row("SELECT embedding_dim FROM event_embeddings", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(dimension, Some(3));
        let take = &store.enrollments().unwrap()[0];
        assert_eq!(take.peak_snr_db, None);
        assert_eq!(take.capture_device_id, None);

        let result = store
            .apply_event_feedback(
                &event.uuid,
                feedback_input(EventFeedbackState::FalsePositive, None),
            )
            .unwrap();
        assert!(result.embedding_available && result.classifier_changed);
        let feedback = store.event_feedback(&event.uuid).unwrap().unwrap();
        assert_eq!(levels_of(&feedback), [None; 3]);
        // Both hold for the whole event, so the event row can supply them.
        assert_eq!(
            feedback.model_version.as_deref(),
            Some(event.model_version.as_str())
        );
        assert_eq!(
            feedback.capture_device_id.as_deref(),
            Some(event.device_id.as_str())
        );
        let groups = store.training_groups().unwrap();
        assert!(groups.iter().all(|group| group.peak_snr_db.is_none()));
    }

    #[test]
    fn canonical_feedback_derives_virtual_classifier_examples_idempotently() {
        let store = Store::open_in_memory().unwrap();
        let mut event = sample_event("feedback");
        event.event_type = EventType::Cough;
        store.insert_event(&event).unwrap();
        store
            .put_event_embedding(&event.uuid, &[0.1, 0.2, 0.3])
            .unwrap();
        store
            .add_enrollment(EventType::Hawk, &[0.8, 0.1, 0.0], false)
            .unwrap();

        let applied = store
            .apply_event_feedback(
                &event.uuid,
                feedback_input(EventFeedbackState::Corrected, Some(EventType::Sniffle)),
            )
            .unwrap();
        assert!(applied.event_changed);
        assert!(applied.classifier_changed);
        assert!(applied.sync_required);
        assert!(applied.embedding_available);
        assert_eq!(applied.positive_class, Some(EventType::Sniffle));
        assert_eq!(
            store.enrollments().unwrap().len(),
            1,
            "only guided rows are physical"
        );

        let classifier = store.classifier_enrollments().unwrap();
        assert_eq!(classifier.len(), 3);
        assert!(classifier.iter().any(|example| {
            example.class == EventType::Cough && example.is_negative && example.negative_scoped
        }));
        assert!(classifier
            .iter()
            .any(|example| { example.class == EventType::Sniffle && !example.is_negative }));
        assert_eq!(
            store.classifier_enrollment_counts().unwrap()[&EventType::Sniffle],
            1
        );

        let repeated = store
            .apply_event_feedback(
                &event.uuid,
                feedback_input(EventFeedbackState::Corrected, Some(EventType::Sniffle)),
            )
            .unwrap();
        assert!(!repeated.event_changed);
        assert!(!repeated.classifier_changed);
        assert!(
            repeated.sync_required,
            "the earlier flag mutation is still pending"
        );
        assert_eq!(store.classifier_enrollments().unwrap().len(), 3);

        // Re-correction survives expiry of the short-lived event embedding by
        // reusing the copy retained in the canonical document.
        store.delete_event_embedding(&event.uuid).unwrap();
        let replaced = store
            .apply_event_feedback(
                &event.uuid,
                feedback_input(EventFeedbackState::Corrected, Some(EventType::NoseBlow)),
            )
            .unwrap();
        assert!(replaced.classifier_changed);
        assert!(replaced.embedding_available);
        let classifier = store.classifier_enrollments().unwrap();
        assert!(!classifier
            .iter()
            .any(|example| { example.class == EventType::Sniffle && !example.is_negative }));
        assert!(classifier
            .iter()
            .any(|example| { example.class == EventType::NoseBlow && !example.is_negative }));

        let removed = store
            .apply_event_feedback(&event.uuid, feedback_input(EventFeedbackState::None, None))
            .unwrap();
        assert!(removed.event_changed);
        assert!(removed.classifier_changed);
        let document = store.event_feedback(&event.uuid).unwrap().unwrap();
        assert_eq!(document.state, EventFeedbackState::None);
        assert_eq!(document.embedding, Some(vec![0.1, 0.2, 0.3]));
        assert_eq!(store.classifier_enrollments().unwrap().len(), 1);
    }

    #[test]
    fn confirmation_is_durable_sync_work_and_unavailable_feedback_still_persists() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("confirmed")).unwrap();
        let confirmed = store
            .apply_event_feedback(
                "confirmed",
                feedback_input(EventFeedbackState::Confirmed, None),
            )
            .unwrap();
        assert!(confirmed.event_changed);
        assert!(!confirmed.classifier_changed);
        assert!(
            confirmed.sync_required,
            "the document itself is what syncs, with or without a flag"
        );
        assert!(!confirmed.embedding_available);
        assert!(store.classifier_enrollments().unwrap().is_empty());
        let groups = store.training_groups().unwrap();
        assert_eq!(
            groups.len(),
            1,
            "unavailable feedback remains visible and removable"
        );
        assert_eq!(groups[0].provenance, EnrollmentProvenance::ConfirmedEvent);

        let cleared = store
            .apply_event_feedback("confirmed", feedback_input(EventFeedbackState::None, None))
            .unwrap();
        assert!(cleared.event_changed);
        assert!(!cleared.classifier_changed);
        assert!(cleared.sync_required);
        assert_eq!(
            store.event_feedback("confirmed").unwrap().unwrap().state,
            EventFeedbackState::None
        );
    }

    #[test]
    fn feedback_mutation_rolls_back_document_event_and_legacy_cleanup() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("rollback")).unwrap();
        store.put_event_embedding("rollback", &[0.1, 0.2]).unwrap();
        store
            .add_enrollment_full(EnrollmentInsert {
                class: EventType::Sniffle,
                embedding: &[0.1, 0.2],
                is_negative: false,
                similarity: None,
                separation: None,
                peak_dbfs: None,
                peak_snr_db: None,
                capture_device_id: None,
                model_version: Some("legacy"),
                source_event_uuid: Some("rollback"),
                negative_scoped: false,
            })
            .unwrap();
        store
            .conn
            .execute_batch(
                "CREATE TRIGGER fail_feedback_event_update
                 BEFORE UPDATE OF corrected_to ON events
                 WHEN NEW.corrected_to IS NOT NULL
                 BEGIN SELECT RAISE(ABORT, 'forced rollback'); END;",
            )
            .unwrap();

        assert!(store
            .apply_event_feedback(
                "rollback",
                feedback_input(EventFeedbackState::Corrected, Some(EventType::Hawk)),
            )
            .is_err());
        assert!(store.event_feedback("rollback").unwrap().is_none());
        assert!(store
            .get_event("rollback")
            .unwrap()
            .unwrap()
            .corrected_to
            .is_none());
        assert_eq!(
            store.enrollments().unwrap().len(),
            1,
            "legacy cleanup rolled back"
        );
    }

    #[test]
    fn bulk_clear_preserves_documents_and_guided_take_isolation() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("one")).unwrap();
        store.insert_event(&sample_event("two")).unwrap();
        store.put_event_embedding("one", &[0.1, 0.2]).unwrap();
        store.put_event_embedding("two", &[0.3, 0.4]).unwrap();
        store
            .add_enrollment(EventType::Hawk, &[0.8, 0.2], false)
            .unwrap();
        store
            .apply_event_feedback(
                "one",
                feedback_input(EventFeedbackState::FalsePositive, None),
            )
            .unwrap();
        store
            .apply_event_feedback("two", feedback_input(EventFeedbackState::Confirmed, None))
            .unwrap();
        assert_eq!(store.training_groups().unwrap().len(), 3);

        let result = store.clear_all_event_feedback("bulk-actor").unwrap();
        assert_eq!(result.groups_changed, 2);
        assert!(result.classifier_changed);
        assert!(
            result.sync_required,
            "clearing the false positive is pending"
        );
        assert_eq!(store.enrollments().unwrap().len(), 1);
        assert_eq!(store.training_groups().unwrap().len(), 1);
        for uuid in ["one", "two"] {
            let feedback = store.event_feedback(uuid).unwrap().unwrap();
            assert_eq!(feedback.state, EventFeedbackState::None);
            assert!(feedback.embedding.is_some());
        }
    }

    #[test]
    fn migration_backfills_feedback_then_hard_deletes_or_tombstones_legacy_rows() {
        let dir =
            std::env::temp_dir().join(format!("sinus-feedback-migrate-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.db");
        let synced_uuid;
        {
            let store = Store::open(&path).unwrap();
            store.insert_event(&sample_event("legacy-event")).unwrap();
            store
                .put_event_embedding("legacy-event", &[0.9, 0.8])
                .unwrap();
            store
                .recharacterize("legacy-event", EventType::Hawk)
                .unwrap();

            store
                .add_enrollment_full(EnrollmentInsert {
                    class: EventType::Hawk,
                    embedding: &[0.1, 0.2],
                    is_negative: false,
                    similarity: None,
                    separation: None,
                    peak_dbfs: None,
                    peak_snr_db: None,
                    capture_device_id: None,
                    model_version: Some("legacy-unsynced"),
                    source_event_uuid: Some("legacy-event"),
                    negative_scoped: false,
                })
                .unwrap();
            store
                .add_enrollment_full(EnrollmentInsert {
                    class: EventType::Sniffle,
                    embedding: &[0.3, 0.4],
                    is_negative: true,
                    similarity: None,
                    separation: None,
                    peak_dbfs: None,
                    peak_snr_db: None,
                    capture_device_id: None,
                    model_version: Some("legacy-synced"),
                    source_event_uuid: Some("legacy-event"),
                    negative_scoped: true,
                })
                .unwrap();
            let source_rows: Vec<_> = store
                .enrollments()
                .unwrap()
                .into_iter()
                .filter(|row| row.source_event_uuid.is_some())
                .collect();
            synced_uuid = source_rows[1].uuid.clone();
            store
                .mark_enrollments_synced(std::slice::from_ref(&synced_uuid))
                .unwrap();

            let guided = store
                .add_enrollment(EventType::NoseBlow, &[0.5, 0.6], false)
                .unwrap();
            let stranded = store
                .add_enrollment(EventType::Cough, &[0.7, 0.8], false)
                .unwrap();
            store
                .conn
                .execute(
                    "UPDATE enrollment_examples SET deleted = 1 WHERE id = ?1",
                    params![stranded],
                )
                .unwrap();
            assert!(guided > 0);

            rewind_schema_to(&store, 10);
        }
        {
            let store = Store::open(&path).unwrap();
            let feedback = store.event_feedback("legacy-event").unwrap().unwrap();
            assert_eq!(feedback.state, EventFeedbackState::Corrected);
            assert_eq!(feedback.target_class, Some(EventType::Hawk));
            assert_eq!(feedback.embedding, Some(vec![0.9, 0.8]));
            assert_eq!(
                store.pending_enrollment_deletions(10).unwrap(),
                vec![synced_uuid]
            );
            let physical = store.enrollments().unwrap();
            assert_eq!(physical.len(), 1, "only the live guided take survives");
            assert!(physical[0].source_event_uuid.is_none());
            assert_eq!(store.pending_enrollments(10).unwrap().len(), 1);
            // The event itself predates uncertainty metadata, and says so.
            let legacy = store.get_event("legacy-event").unwrap().unwrap();
            assert_eq!(legacy.uncertainty, None);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Every connection migrates on opening, and the app opens several at once. A
    /// populated v11 database has to come through that whole.
    #[test]
    fn feedback_sync_migration_keeps_every_document_when_opened_concurrently() {
        let dir = std::env::temp_dir().join(format!("sinus-migrate-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.db");

        // Stamps as earlier versions wrote them, oldest first, and what each becomes.
        let stamps = [
            ("not a time", "1970-01-01T00:00:00.000000Z"),
            ("2026-07-01T09:00:00+00:00", "2026-07-01T09:00:00.000000Z"),
            (
                "2026-07-01T09:00:00.123456789+00:00",
                "2026-07-01T09:00:00.123456Z",
            ),
            (
                "2026-07-01T09:00:00.123457+00:00",
                "2026-07-01T09:00:00.123457Z",
            ),
            ("2026-07-01T11:00:01.5+02:00", "2026-07-01T09:00:01.500000Z"),
        ];
        let states = [
            (EventFeedbackState::None, None),
            (EventFeedbackState::Confirmed, None),
            (EventFeedbackState::FalsePositive, None),
            (EventFeedbackState::Corrected, Some(EventType::Hawk)),
            (EventFeedbackState::Confirmed, None),
        ];
        let before: Vec<EventFeedback> = {
            let store = Store::open(&path).unwrap();
            for (i, (state, target)) in states.into_iter().enumerate() {
                let uuid = format!("event-{i}");
                store.insert_event(&sample_event(&uuid)).unwrap();
                // One without an embedding, the rest with levels of their own.
                if i != 2 {
                    store
                        .put_event_embedding_full(EventEmbeddingInsert {
                            event_uuid: &uuid,
                            embedding: &[i as f32, 0.5],
                            loudness: Some(WindowLoudness {
                                peak_dbfs: -10.0 - i as f32,
                                mean_dbfs: -20.0,
                                noise_floor_dbfs: -50.0,
                            }),
                            model_version: Some("model@1"),
                            capture_device_id: Some("microphone"),
                        })
                        .unwrap();
                }
                store
                    .apply_event_feedback(
                        &uuid,
                        feedback_input(EventFeedbackState::FalsePositive, None),
                    )
                    .unwrap();
                store
                    .apply_event_feedback(&uuid, feedback_input(state, target))
                    .unwrap();
            }
            rewind_schema_to(&store, 11);
            for (i, (stamp, _)) in stamps.iter().enumerate() {
                store
                    .conn
                    .execute(
                        "UPDATE event_feedback SET feedback_updated_at = ?2,
                                synced_at = ?3, server_revision = ?4
                          WHERE event_uuid = ?1",
                        params![
                            format!("event-{i}"),
                            stamp,
                            (i == 4).then_some("2026-07-02T00:00:00+00:00"),
                            i as i64,
                        ],
                    )
                    .unwrap();
            }
            let mut read = store
                .conn
                .prepare(
                    "SELECT f.*, e.event_type AS original_class
                       FROM event_feedback f JOIN events e ON e.uuid = f.event_uuid
                      ORDER BY f.event_uuid",
                )
                .unwrap();
            let rows = read
                .query_map([], Store::row_to_event_feedback)
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            rows
        };
        assert_eq!(before.len(), stamps.len());

        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    barrier.wait();
                    Store::open(&path).unwrap();
                });
            }
        });

        let store = Store::open(&path).unwrap();
        for (old, (_, canonical)) in before.iter().zip(stamps) {
            let migrated = store.event_feedback(&old.event_uuid).unwrap().unwrap();
            assert_eq!(
                migrated,
                EventFeedback {
                    feedback_updated_at: canonical.to_string(),
                    ..old.clone()
                }
            );
        }
        assert!(stamps.is_sorted_by_key(|(_, canonical)| canonical));

        // Everything the PHR has not seen goes up as soon as its event has.
        let uuids: Vec<String> = before.iter().map(|f| f.event_uuid.clone()).collect();
        assert!(store.due_feedback().unwrap().is_empty());
        store.mark_uploaded(&uuids, Utc::now()).unwrap();
        let due: Vec<String> = store
            .due_feedback()
            .unwrap()
            .into_iter()
            .map(|(uuid, _)| uuid)
            .collect();
        assert_eq!(due, uuids[..4]);

        // The rebuilt table still refuses what the old one did.
        for assignment in [
            "state = 'unheard of'",
            "state = NULL",
            "state = 'corrected', target_class = NULL",
            "state = 'none', target_class = 'hawk'",
            "embedding_dim = 3",
            "embedding = NULL",
            "actor_device_id = NULL",
            "feedback_updated_at = NULL",
            "server_revision = NULL",
            "event_uuid = 'event-0'",
        ] {
            assert!(
                store
                    .conn
                    .execute(
                        &format!(
                            "UPDATE event_feedback SET {assignment} WHERE event_uuid = 'event-3'"
                        ),
                        [],
                    )
                    .is_err(),
                "{assignment}"
            );
        }
        let has_index: bool = store
            .conn
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM sqlite_master
                  WHERE type = 'index' AND name = 'idx_event_feedback_state'
                    AND tbl_name = 'event_feedback')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(has_index);

        // And a document still goes with its event.
        store.purge(&uuids[..1]).unwrap();
        assert!(store.event_feedback(&uuids[0]).unwrap().is_none());
        assert!(store.event_feedback(&uuids[1]).unwrap().is_some());

        drop(store);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn remote_legacy_source_enrollment_is_immediately_tombstoned() {
        let store = Store::open_in_memory().unwrap();
        let remote = RemoteEnrollment {
            uuid: uuid::Uuid::new_v4().as_bytes().to_vec(),
            class: EventType::Cough,
            embedding: vec![0.1, 0.2],
            is_negative: true,
            created_at: Utc::now().to_rfc3339(),
            similarity: None,
            separation: None,
            peak_dbfs: None,
            model_version: Some("legacy".to_string()),
            source_event_uuid: Some("old-event".to_string()),
            negative_scoped: false,
        };
        assert!(store.upsert_remote_enrollment(&remote).unwrap());
        assert!(store.enrollments().unwrap().is_empty());
        assert_eq!(
            store.pending_enrollment_deletions(10).unwrap(),
            vec![remote.uuid]
        );
    }

    #[test]
    fn event_roundtrips() {
        let store = Store::open_in_memory().unwrap();
        let e = sample_event("u1");
        store.insert_event(&e).unwrap();
        let got = store.get_event("u1").unwrap().unwrap();
        assert_eq!(got.event_type, EventType::Sniffle);
        assert_eq!(got.burst_count, 2);
        assert_eq!(got.tz_offset_min, -420);
        assert!(got.uploaded_at.is_none());
    }

    #[test]
    fn duplicate_uuid_is_ignored() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("dup")).unwrap();
        store.insert_event(&sample_event("dup")).unwrap();
        assert_eq!(store.event_count().unwrap(), 1);
    }

    #[test]
    fn pending_query_excludes_uploaded_and_deleted() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("a")).unwrap();
        store.insert_event(&sample_event("b")).unwrap();
        store.insert_event(&sample_event("c")).unwrap();
        store.mark_uploaded(&["a".to_string()], Utc::now()).unwrap();
        store.mark_deleted("b").unwrap();
        let pending = store.pending_events(100).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].uuid, "c");
    }

    #[test]
    fn tombstones_are_uploaded_then_deleted() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("x")).unwrap();
        // Not deleted → no tombstone, uploaded or not.
        store.mark_uploaded(&["x".to_string()], Utc::now()).unwrap();
        assert!(store.pending_tombstones(100).unwrap().is_empty());
        assert_eq!(store.pending_work_count().unwrap(), 0);
        // Uploaded then deleted → tombstone.
        store.mark_deleted("x").unwrap();
        let tomb = store.pending_tombstones(100).unwrap();
        assert_eq!(tomb, vec!["x".to_string()]);
        store.purge(&tomb).unwrap();
        assert!(store.get_event("x").unwrap().is_none());
        // Deleted with no confirmed upload → still a tombstone: the server may
        // hold it all the same, and the row must not linger forever.
        store.insert_event(&sample_event("y")).unwrap();
        store.mark_deleted("y").unwrap();
        assert_eq!(store.pending_work_count().unwrap(), 1);
        let tomb = store.pending_tombstones(100).unwrap();
        assert_eq!(tomb, vec!["y".to_string()]);
        store.purge(&tomb).unwrap();
        assert!(store.get_event("y").unwrap().is_none());
        assert_eq!(store.pending_work_count().unwrap(), 0);
    }

    #[test]
    fn unknown_enrollment_classes_are_skipped_not_coerced() {
        let store = Store::open_in_memory().unwrap();
        // More unknown rows than the upload page below, all queued first.
        for _ in 0..3 {
            store.add_enrollment_with_unknown_class();
        }
        assert!(store.enrollments().unwrap().is_empty());
        assert!(store.enrollment_summaries().unwrap().is_empty());
        assert!(store.training_groups().unwrap().is_empty());
        assert!(store.pending_enrollments(2).unwrap().is_empty());
        assert_eq!(
            store.pending_work_count().unwrap(),
            0,
            "a take that can never upload must not keep the scheduler flushing"
        );

        let good = store
            .add_enrollment(EventType::Hawk, &[0.0, 1.0], false)
            .unwrap();
        let pending = store.pending_enrollments(2).unwrap();
        assert_eq!(pending.len(), 1, "unknown rows must not starve the queue");
        assert_eq!(pending[0].id, good);
        assert_eq!(pending[0].enrollment.class, EventType::Hawk);
        assert_eq!(store.pending_work_count().unwrap(), 1);
    }

    #[test]
    fn enrollment_summaries_match_the_full_rows() {
        let store = Store::open_in_memory().unwrap();
        store
            .add_enrollment_with_quality(EventType::Hawk, &[1.0, 0.0], false, Some(0.8), Some(0.2))
            .unwrap();
        store
            .add_enrollment(EventType::Cough, &[0.0, 1.0], true)
            .unwrap();
        let gone = store
            .add_enrollment(EventType::Sneeze, &[0.5, 0.5], false)
            .unwrap();
        let synced: Vec<_> = store.enrollments().unwrap()[1..]
            .iter()
            .map(|stored| stored.uuid.clone())
            .collect();
        store.mark_enrollments_synced(&synced).unwrap();
        store.delete_enrollment(gone).unwrap();

        let expected: Vec<_> = store
            .enrollments()
            .unwrap()
            .into_iter()
            .map(|stored| EnrollmentSummary {
                id: stored.id,
                class: stored.enrollment.class,
                is_negative: stored.enrollment.is_negative,
                created_at: stored.created_at,
                similarity: stored.similarity,
                separation: stored.separation,
                peak_dbfs: stored.peak_dbfs,
                peak_snr_db: stored.peak_snr_db,
                model_version: stored.model_version,
                source_event_uuid: stored.source_event_uuid,
                synced: stored.synced,
            })
            .collect();
        assert_eq!(expected.len(), 2);
        assert_eq!(store.enrollment_summaries().unwrap(), expected);
    }

    #[test]
    fn rejected_events_drop_out_of_pending_after_max_rejections() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("r")).unwrap();
        assert_eq!(store.pending_events(10).unwrap().len(), 1);

        // Two rejections: still pending (below the cap).
        for _ in 0..(MAX_REJECTIONS - 1) {
            store.mark_rejected(&["r".to_string()], Utc::now()).unwrap();
        }
        assert_eq!(store.pending_events(10).unwrap().len(), 1);

        // The MAX_REJECTIONS-th rejection removes it from the pending set, but the
        // row is retained (with its count/timestamp) for the history UI.
        store.mark_rejected(&["r".to_string()], Utc::now()).unwrap();
        assert!(store.pending_events(10).unwrap().is_empty());
        let got = store.get_event("r").unwrap().unwrap();
        assert_eq!(got.reject_count, MAX_REJECTIONS);
        assert!(got.rejected_at.is_some());
    }

    #[test]
    fn corrupt_rows_are_skipped_not_coerced() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("good")).unwrap();
        // Hand-insert two corrupt rows: an unknown event_type and a malformed
        // occurred_at. Neither should surface as a (mis-typed) event.
        store
            .conn
            .execute(
                "INSERT INTO events (uuid, event_type, occurred_at, tz_offset_min, duration_ms,
                    confidence, burst_count, model_version, source, device_id, deleted)
                 VALUES ('bad_type','not_a_class','2026-01-01T00:00:00Z',0,1,0.5,1,'m','desktop-mac','d',0)",
                [],
            )
            .unwrap();
        store
            .conn
            .execute(
                "INSERT INTO events (uuid, event_type, occurred_at, tz_offset_min, duration_ms,
                    confidence, burst_count, model_version, source, device_id, deleted)
                 VALUES ('bad_date','cough','not-a-date',0,1,0.5,1,'m','desktop-mac','d',0)",
                [],
            )
            .unwrap();

        // Only the good row comes back; the corrupt ones are skipped (and logged).
        let pending = store.pending_events(10).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].uuid, "good");
        assert!(store.get_event("bad_type").unwrap().is_none());
        assert!(store.get_event("bad_date").unwrap().is_none());
    }

    /// A reported misdetection is retained but stops counting; a correction
    /// keeps counting, under the new class. Both stay visible in the history
    /// list so the user can undo them.
    #[test]
    fn false_positives_stop_counting_but_stay_visible() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("fp")).unwrap();
        store.insert_event(&sample_event("fix")).unwrap();
        store.insert_event(&sample_event("keep")).unwrap();

        store.mark_false_positive("fp").unwrap();
        store.recharacterize("fix", EventType::NoseBlow).unwrap();

        let from = Utc::now() - chrono::Duration::days(1);
        let to = Utc::now() + chrono::Duration::days(1);

        // Counts exclude the misdetection but keep the correction.
        let counted = store.events_in_range(from, to).unwrap();
        assert_eq!(counted.len(), 2);
        assert!(counted.iter().all(|e| e.uuid != "fp"));
        assert_eq!(store.event_count().unwrap(), 2);

        // History still shows all three, so the report can be undone.
        let recent = store.recent_events(from, to).unwrap();
        assert_eq!(recent.len(), 3);

        // A correction relabels rather than erases.
        let fixed = store.get_event("fix").unwrap().unwrap();
        assert_eq!(fixed.effective_type(), EventType::NoseBlow);
        assert!(fixed.counts());

        // Undo restores it to the counted set.
        store.clear_flag("fp").unwrap();
        assert_eq!(store.events_in_range(from, to).unwrap().len(), 3);
    }

    #[test]
    fn events_of_type_follow_corrections_and_count_past_the_limit() {
        let store = Store::open_in_memory().unwrap();
        let from = Utc::now() - chrono::Duration::days(1);
        let to = Utc::now() + chrono::Duration::days(1);
        for uuid in ["a", "b", "corrected", "deleted", "reported"] {
            store.insert_event(&sample_event(uuid)).unwrap();
        }
        let detected = sample_event("a").event_type;
        store
            .recharacterize("corrected", EventType::Sneeze)
            .unwrap();
        store.mark_false_positive("reported").unwrap();
        store.mark_deleted("deleted").unwrap();
        let list = |event_type, keep: &[String], limit| {
            let (events, total) = store
                .events_of_type_with_sync_status(from, to, event_type, keep, limit)
                .unwrap();
            let mut uuids: Vec<String> = events.into_iter().map(|e| e.event.uuid).collect();
            uuids.sort();
            (uuids.join(" "), total)
        };

        assert_eq!(list(None, &[], 10), ("a b corrected reported".into(), 4));
        assert_eq!(list(Some(detected), &[], 10), ("a b reported".into(), 3));
        assert_eq!(
            list(Some(EventType::Sneeze), &[], 10),
            ("corrected".into(), 1)
        );
        // Kept by uuid, but a deleted event stays gone.
        let keep = ["corrected".to_string(), "deleted".to_string()];
        assert_eq!(
            list(Some(detected), &keep, 10),
            ("a b corrected reported".into(), 4)
        );
        assert_eq!(list(None, &[], 0), (String::new(), 4));
    }

    #[test]
    fn recent_sync_status_waits_for_upload_and_latest_flag() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("event")).unwrap();
        let from = Utc::now() - chrono::Duration::days(1);
        let to = Utc::now() + chrono::Duration::days(1);

        let recent = store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap();
        assert!(!recent[0].synced, "a new event is still pending upload");

        store
            .mark_uploaded(&["event".to_string()], Utc::now())
            .unwrap();
        let recent = store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap();
        assert!(recent[0].synced, "the initial upload is current");

        store.recharacterize("event", EventType::NoseBlow).unwrap();
        let pending = store.pending_flags(10).unwrap();
        let recent = store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap();
        assert!(
            !recent[0].synced,
            "a reclassification makes the row pending again"
        );

        store.mark_flags_synced(&pending).unwrap();
        let recent = store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap();
        assert!(recent[0].synced, "the latest edit reached the PHR");
    }

    #[test]
    fn recent_sync_status_reports_confirmation_until_undone() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("event")).unwrap();
        let from = Utc::now() - chrono::Duration::days(1);
        let to = Utc::now() + chrono::Duration::days(1);

        let recent = store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap();
        assert!(!recent[0].confirmed, "an untouched event is not confirmed");

        store
            .apply_event_feedback("event", feedback_input(EventFeedbackState::Confirmed, None))
            .unwrap();
        let recent = store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap();
        assert!(recent[0].confirmed);

        store
            .apply_event_feedback("event", feedback_input(EventFeedbackState::None, None))
            .unwrap();
        let recent = store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap();
        assert!(
            !recent[0].confirmed,
            "undo must be indistinguishable from never having confirmed"
        );
    }

    #[test]
    fn intensity_round_trips_and_tolerates_older_rows() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("loud")).unwrap();
        let got = store.get_event("loud").unwrap().unwrap();
        assert_eq!(got.peak_dbfs, Some(-12.0));
        assert_eq!(got.mean_dbfs, Some(-24.0));
        assert_eq!(got.noise_floor_dbfs, Some(-55.0));

        // Rows written before loudness existed simply have none.
        let mut quiet = sample_event("legacy");
        quiet.peak_dbfs = None;
        quiet.mean_dbfs = None;
        quiet.noise_floor_dbfs = None;
        store.insert_event(&quiet).unwrap();
        assert_eq!(store.get_event("legacy").unwrap().unwrap().peak_dbfs, None);
    }

    #[test]
    fn decision_uncertainty_round_trips() {
        let store = Store::open_in_memory().unwrap();
        let cases = [
            sample_event("x").uncertainty,
            Some(DecisionUncertainty {
                win_source: ScoreSource::Prototype,
                runner_up: Some(RunnerUpClass::Speech),
                runner_up_score: Some(0.25),
                margin: None,
            }),
            Some(DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: None,
                runner_up_score: None,
                margin: None,
            }),
            None,
        ];
        for (i, uncertainty) in cases.into_iter().enumerate() {
            let mut event = sample_event(&format!("event-{i}"));
            event.uncertainty = uncertainty;
            store.insert_event(&event).unwrap();
            let got = store.get_event(&event.uuid).unwrap().unwrap();
            assert_eq!(got.uncertainty, uncertainty);
        }
    }

    /// Deletes are soft so they can be propagated to the PHR, and a pull must
    /// not resurrect something deleted here.
    #[test]
    fn enrollment_deletes_are_soft_and_sync() {
        let store = Store::open_in_memory().unwrap();
        let id = store
            .add_enrollment(EventType::Hawk, &[0.1, 0.2], false)
            .unwrap();

        let pending = store.pending_enrollments(10).unwrap();
        assert_eq!(pending.len(), 1);
        let uuid = pending[0].uuid.clone();
        assert_eq!(uuid.len(), 16, "uuid must be raw 16 bytes");

        store
            .mark_enrollments_synced(std::slice::from_ref(&uuid))
            .unwrap();
        assert!(store.pending_enrollments(10).unwrap().is_empty());

        store.delete_enrollment(id).unwrap();
        assert!(store.enrollments().unwrap().is_empty());
        assert_eq!(
            store.pending_enrollment_deletions(10).unwrap(),
            vec![uuid.clone()]
        );

        // A pull must not resurrect it while the tombstone is still in flight.
        let resurrect = RemoteEnrollment {
            uuid: uuid.clone(),
            class: EventType::Hawk,
            embedding: vec![0.1, 0.2],
            is_negative: false,
            created_at: Utc::now().to_rfc3339(),
            similarity: None,
            separation: None,
            peak_dbfs: None,
            model_version: None,
            source_event_uuid: None,
            negative_scoped: false,
        };
        assert!(!store.upsert_remote_enrollment(&resurrect).unwrap());
        assert!(store.enrollments().unwrap().is_empty());

        store.purge_enrollments(&[uuid]).unwrap();
        assert!(store.pending_enrollment_deletions(10).unwrap().is_empty());
    }

    #[test]
    fn settings_doc_carries_only_synced_keys() {
        let store = Store::open_in_memory().unwrap();
        store.setting_set("sensitivity", "0.7").unwrap();
        store.setting_set("quiet_start", "22").unwrap();
        // Device-local: must never travel.
        store
            .setting_set("server_url", "https://example.test")
            .unwrap();
        store.setting_set("patient_id", "42").unwrap();
        store.setting_set("mode", "offline-strict").unwrap();

        let doc = store.settings_doc().unwrap();
        assert_eq!(doc.values.len(), 2);
        assert_eq!(
            doc.values.get("sensitivity").map(String::as_str),
            Some("0.7")
        );
        assert_eq!(
            doc.values.get("quiet_start").map(String::as_str),
            Some("22")
        );
        assert!(!doc.values.contains_key("server_url"));
        assert!(!doc.values.contains_key("mode"));
        assert!(doc.updated_at.is_some());
    }

    #[test]
    fn settings_roundtrip() {
        let store = Store::open_in_memory().unwrap();
        assert!(store.setting_get("mode").unwrap().is_none());
        store.setting_set("mode", "auto-batch").unwrap();
        store.setting_set("mode", "offline-strict").unwrap();
        assert_eq!(
            store.setting_get("mode").unwrap().unwrap(),
            "offline-strict"
        );
    }

    #[test]
    fn enrollment_crud() {
        let store = Store::open_in_memory().unwrap();
        let id = store
            .add_enrollment(EventType::Hawk, &[0.1, 0.2, 0.3], false)
            .unwrap();
        store
            .add_enrollment(EventType::Hawk, &[0.4, 0.5, 0.6], false)
            .unwrap();
        store
            .add_enrollment(EventType::Hawk, &[0.0, 0.0, 1.0], true)
            .unwrap();
        let all = store.enrollments().unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].enrollment.embedding, vec![0.1, 0.2, 0.3]);
        assert!(!all[0].created_at.is_empty());
        assert_eq!(all[0].similarity, None);
        let counts = store.enrollment_counts().unwrap();
        assert_eq!(counts[&EventType::Hawk], 2); // negatives excluded
        store.delete_enrollment(id).unwrap();
        assert_eq!(store.enrollments().unwrap().len(), 2);
        assert_eq!(
            store.delete_enrollments_for_class(EventType::Hawk).unwrap(),
            2
        );
        assert!(store.enrollments().unwrap().is_empty());
        store
            .add_enrollment_with_quality(
                EventType::Sniffle,
                &[0.2, 0.3],
                false,
                Some(0.88),
                Some(0.12),
            )
            .unwrap();
        let quality = store.enrollments().unwrap();
        assert_eq!(quality[0].similarity, Some(0.88));
        assert_eq!(quality[0].separation, Some(0.12));
        assert_eq!(store.delete_all_enrollments().unwrap(), 1);
    }

    #[test]
    fn event_embeddings_roundtrip_and_prune() {
        let store = Store::open_in_memory().unwrap();
        let mut recent = sample_event("recent");
        recent.occurred_at = Utc::now();
        let mut old = sample_event("old");
        old.occurred_at = Utc::now() - chrono::Duration::days(60);
        store.insert_event(&recent).unwrap();
        store.insert_event(&old).unwrap();

        store.put_event_embedding("recent", &[0.1, 0.2]).unwrap();
        store.put_event_embedding("old", &[0.3, 0.4]).unwrap();
        // Empty embeddings are not stored.
        store.put_event_embedding("recent2", &[]).unwrap();
        assert_eq!(store.get_event_embedding("recent2").unwrap(), None);
        assert_eq!(
            store.get_event_embedding("recent").unwrap().unwrap(),
            vec![0.1, 0.2]
        );

        // Prune drops the aged-out event's embedding, keeps the recent one.
        let cutoff = Utc::now() - chrono::Duration::days(30);
        assert_eq!(store.prune_event_embeddings(cutoff).unwrap(), 1);
        assert!(store.get_event_embedding("old").unwrap().is_none());
        assert!(store.get_event_embedding("recent").unwrap().is_some());

        // A tombstoned event's embedding is also prunable.
        store.mark_deleted("recent").unwrap();
        assert_eq!(store.prune_event_embeddings(cutoff).unwrap(), 1);

        store.put_event_embedding("recent", &[0.5]).unwrap();
        store.delete_event_embedding("recent").unwrap();
        assert!(store.get_event_embedding("recent").unwrap().is_none());
    }

    #[test]
    fn negative_enrollments_count_and_reset_independently() {
        let store = Store::open_in_memory().unwrap();
        store
            .add_enrollment(EventType::Hawk, &[0.1, 0.2], false)
            .unwrap();
        store
            .add_enrollment(EventType::Cough, &[0.3, 0.4], true)
            .unwrap();
        store
            .add_enrollment(EventType::Sniffle, &[0.5, 0.6], true)
            .unwrap();
        assert_eq!(store.negative_enrollment_count().unwrap(), 2);
        assert_eq!(store.delete_negative_enrollments().unwrap(), 2);
        assert_eq!(store.negative_enrollment_count().unwrap(), 0);
        // The positive take survives.
        assert_eq!(store.enrollments().unwrap().len(), 1);
    }

    #[test]
    fn events_survive_reopen_on_disk() {
        let dir = std::env::temp_dir().join(format!("sinus-store-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.db");
        {
            let store = Store::open(&path).unwrap();
            store.insert_event(&sample_event("persist")).unwrap();
        }
        {
            let store = Store::open(&path).unwrap();
            assert!(store.get_event("persist").unwrap().is_some());
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
