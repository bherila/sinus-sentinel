//! The sync half of event feedback (SPEC §7): which canonical documents still owe
//! the PHR an upload, what holds one back, and how documents that come back are
//! adopted.
//!
//! The PHR and every device order documents the same way, by the bytes of
//! (`feedback_updated_at`, `actor_device_id`). That only works while every stored
//! timestamp has the one fixed-width form [`canonical_stamp`] produces.

use std::collections::HashSet;

use chrono::{DateTime, Duration, Utc};
use rusqlite::{params, Connection, OptionalExtension, Transaction, TransactionBehavior};

use super::{
    f32_to_blob, feedback_classifier_effect, EventFeedback, EventFeedbackState, PendingFlag, Store,
    FLAG_PENDING,
};
use crate::error::Result;
use crate::types::EventType;

/// How far ahead of its own clock the PHR lets a document be dated.
const MAX_CLOCK_SKEW: Duration = Duration::minutes(5);

/// No hold asks for a longer wait, so a retry time further away than this means the
/// clock has been set back since, and the document is due.
const MAX_HOLD: Duration = Duration::hours(24);

/// Why the PHR turned a document away, and so why it waits before it is sent again.
/// The `sync_hold` column has one more value, `unsupported`: the PHR predates the
/// feedback endpoint (see [`Store::set_feedback_supported`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedbackHold {
    /// The PHR does not have the event. Ends early when the event uploads.
    EventMissing,
    /// The document is dated too far in the future.
    ClockSkew,
    /// The PHR refused the document itself.
    Rejected,
}

impl FeedbackHold {
    fn as_str(self) -> &'static str {
        match self {
            Self::EventMissing => "event_missing",
            Self::ClockSkew => "clock_skew",
            Self::Rejected => "rejected",
        }
    }

    fn wait(self) -> Duration {
        match self {
            Self::ClockSkew => Duration::minutes(15),
            Self::EventMissing | Self::Rejected => MAX_HOLD,
        }
    }
}

/// What adopting documents from the PHR changed here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FeedbackReconciliation {
    /// Documents that now say something else, or are new or gone.
    pub changed: usize,
    /// Whether any derived classifier example changed, so a live matcher must reload.
    pub classifier_changed: bool,
}

fn format_stamp(at: DateTime<Utc>) -> String {
    at.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

fn parse_stamp(stamp: &str) -> Option<DateTime<Utc>> {
    let parsed = DateTime::parse_from_rfc3339(stamp).ok()?;
    // Through whole microseconds, which also folds a leap second into the next one.
    DateTime::from_timestamp_micros(parsed.timestamp_micros())
}

/// `stamp` as UTC with exactly six fractional digits. Truncating, so stamps never
/// change places. An unreadable one becomes the epoch, which loses to every other.
pub(super) fn canonical_stamp(stamp: &str) -> String {
    format_stamp(parse_stamp(stamp).unwrap_or(DateTime::UNIX_EPOCH))
}

/// Rewrite the timestamps stored before they had to be canonical.
pub(super) fn canonicalize_stamps(conn: &Connection) -> Result<()> {
    let mut select = conn.prepare("SELECT event_uuid, feedback_updated_at FROM event_feedback")?;
    let stamps = select
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<Vec<(String, String)>>>()?;
    let mut update =
        conn.prepare("UPDATE event_feedback SET feedback_updated_at = ?2 WHERE event_uuid = ?1")?;
    for (uuid, stamp) in stamps {
        update.execute(params![uuid, canonical_stamp(&stamp)])?;
    }
    Ok(())
}

/// The timestamp for a change made now to an event's document. Always after the one
/// it replaces, which may come from a device whose clock is ahead: the person changed
/// what they saw, so their change has to win.
pub(super) fn next_stamp(conn: &Connection, event_uuid: &str) -> Result<String> {
    // A document refused as too far ahead was never seen by the PHR, and following it
    // would keep every later change too far ahead as well.
    let previous: Option<String> = conn
        .query_row(
            "SELECT feedback_updated_at FROM event_feedback
              WHERE event_uuid = ?1 AND COALESCE(sync_hold, '') != 'clock_skew'",
            params![event_uuid],
            |row| row.get(0),
        )
        .optional()?;
    let now = Utc::now();
    let after_previous = previous
        .and_then(|stamp| parse_stamp(&stamp))
        .map(|previous| previous + Duration::microseconds(1));
    Ok(format_stamp(after_previous.map_or(now, |at| at.max(now))))
}

/// Documents that could upload now: changed since the PHR last agreed, no hold still
/// running, and the event is there for them to attach to. An event this device never
/// recorded can only have come from the PHR. `?1` is now and `?2` the furthest a hold
/// can reach.
const DUE_FEEDBACK: &str = "
    FROM event_feedback feedback
    LEFT JOIN events ON events.uuid = feedback.event_uuid
   WHERE feedback.synced_at IS NULL
     AND (events.uuid IS NULL OR (events.uploaded_at IS NOT NULL AND events.deleted = 0))
     AND (feedback.sync_hold IS NULL OR feedback.sync_hold = 'unsupported'
          OR feedback.sync_retry_at NOT BETWEEN ?1 AND ?2)";

/// A pending flag the legacy endpoint should carry. While the event has a document
/// waiting to upload, that carries the flag too, with the time and device the flag
/// endpoint cannot express; sending both would let the lesser one win. If the PHR
/// will not take the document, the flag is all it can be told.
const LEGACY_FLAG: &str = "NOT EXISTS (
    SELECT 1 FROM event_feedback feedback
     WHERE feedback.event_uuid = events.uuid AND feedback.synced_at IS NULL
       AND COALESCE(feedback.sync_hold, '') NOT IN ('unsupported', 'rejected'))";

impl Store {
    /// The documents to upload now, oldest change first, each as its event's uuid and
    /// its timestamp.
    pub fn due_feedback(&self) -> Result<Vec<(String, String)>> {
        let now = Utc::now();
        let mut stmt = self.conn.prepare(&format!(
            "SELECT feedback.event_uuid, feedback.feedback_updated_at {DUE_FEEDBACK}
             ORDER BY feedback.feedback_updated_at, feedback.event_uuid"
        ))?;
        let rows = stmt.query_map(
            params![format_stamp(now), format_stamp(now + MAX_HOLD)],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// As [`Store::due_feedback`], without what only waits for the PHR to gain the
    /// endpoint: that must not wake the scheduler.
    pub(super) fn due_feedback_count(&self) -> Result<i64> {
        let now = Utc::now();
        Ok(self.conn.query_row(
            &format!(
                "SELECT COUNT(*) {DUE_FEEDBACK}
                 AND COALESCE(feedback.sync_hold, '') != 'unsupported'"
            ),
            params![format_stamp(now), format_stamp(now + MAX_HOLD)],
            |row| row.get(0),
        )?)
    }

    /// The flags the legacy endpoint should carry: [`Store::pending_flags`] without
    /// those an event's own feedback document will deliver.
    pub fn pending_legacy_flags(&self, limit: usize) -> Result<Vec<PendingFlag>> {
        self.pending_flags_where(LEGACY_FLAG, limit)
    }

    pub(super) fn pending_legacy_flag_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            &format!("SELECT COUNT(*) FROM events WHERE {FLAG_PENDING} AND {LEGACY_FLAG}"),
            [],
            |row| row.get(0),
        )?)
    }

    /// Keep a refused document back for a while. `sent` is the timestamp it was sent
    /// with: if the person changed their answer meanwhile, the new one is not held.
    ///
    /// Feedback on another device's event that the PHR no longer has is dropped, as the
    /// event itself was. Returns what that changed.
    pub fn hold_feedback(
        &self,
        event_uuid: &str,
        sent: &str,
        hold: FeedbackHold,
    ) -> Result<FeedbackReconciliation> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let mut outcome = FeedbackReconciliation::default();
        if hold == FeedbackHold::EventMissing {
            let is_foreign: bool = tx.query_row(
                "SELECT NOT EXISTS (SELECT 1 FROM events WHERE uuid = ?1)",
                params![event_uuid],
                |row| row.get(0),
            )?;
            if is_foreign {
                remove_document(&tx, event_uuid, sent, &mut outcome)?;
                tx.commit()?;
                return Ok(outcome);
            }
        }
        tx.execute(
            "UPDATE event_feedback SET sync_hold = ?3, sync_retry_at = ?4
              WHERE event_uuid = ?1 AND feedback_updated_at = ?2 AND synced_at IS NULL",
            params![
                event_uuid,
                sent,
                hold.as_str(),
                format_stamp(Utc::now() + hold.wait()),
            ],
        )?;
        tx.commit()?;
        Ok(outcome)
    }

    /// Record whether the PHR has the feedback endpoint. Without it, documents wait
    /// without counting as unfinished work.
    pub fn set_feedback_supported(&self, supported: bool) -> Result<()> {
        self.conn.execute(
            if supported {
                "UPDATE event_feedback SET sync_hold = NULL WHERE sync_hold = 'unsupported'"
            } else {
                "UPDATE event_feedback SET sync_hold = 'unsupported', sync_retry_at = NULL
                  WHERE synced_at IS NULL"
            },
            [],
        )?;
        Ok(())
    }

    /// Redate documents made while this device's clock was wrong, once it is right.
    /// They would otherwise be refused until the wrong date comes round.
    pub fn redate_skewed_feedback(&self) -> Result<()> {
        let now = Utc::now();
        self.conn.execute(
            "UPDATE event_feedback
                SET feedback_updated_at = ?1, sync_hold = NULL, sync_retry_at = NULL
              WHERE synced_at IS NULL AND sync_hold = 'clock_skew' AND feedback_updated_at > ?2",
            params![format_stamp(now), format_stamp(now + MAX_CLOCK_SKEW)],
        )?;
        Ok(())
    }

    /// Adopt canonical documents from the PHR. One replaces what is here unless the
    /// person has since answered later on this device; that answer stays pending.
    ///
    /// `listed`, when the PHR returned every document it has, names them all. Feedback
    /// on another device's event that is not among them is dropped: the event was
    /// deleted.
    pub fn reconcile_feedback(
        &self,
        remote: &[EventFeedback],
        listed: Option<&HashSet<String>>,
    ) -> Result<FeedbackReconciliation> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let mut outcome = FeedbackReconciliation::default();

        for document in remote {
            let local = Self::event_feedback_from(&tx, &document.event_uuid)?;
            if let Some(local) = &local {
                if local.synced_at.is_none() {
                    if order(local) > order(document) {
                        continue;
                    }
                } else if (EventFeedback {
                    synced_at: local.synced_at.clone(),
                    ..document.clone()
                }) == *local
                {
                    continue;
                }
            }

            write_document(&tx, document)?;
            if local.as_ref().map(order) != Some(order(document)) {
                outcome.changed += 1;
            }
            outcome.classifier_changed |= local
                .as_ref()
                .map_or_else(Vec::new, feedback_classifier_effect)
                != feedback_classifier_effect(document);
        }

        if let Some(listed) = listed {
            let foreign = tx
                .prepare(
                    "SELECT event_uuid, feedback_updated_at FROM event_feedback
                      WHERE synced_at IS NOT NULL
                        AND NOT EXISTS (SELECT 1 FROM events WHERE uuid = event_uuid)",
                )?
                .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<rusqlite::Result<Vec<(String, String)>>>()?;
            for (uuid, stamp) in foreign {
                if !listed.contains(&uuid) {
                    remove_document(&tx, &uuid, &stamp, &mut outcome)?;
                }
            }
        }

        tx.commit()?;
        Ok(outcome)
    }
}

/// What last-write-wins compares. The PHR compares the same bytes.
fn order(feedback: &EventFeedback) -> (&str, &str) {
    (&feedback.feedback_updated_at, &feedback.actor_device_id)
}

fn remove_document(
    tx: &Transaction<'_>,
    event_uuid: &str,
    stamp: &str,
    outcome: &mut FeedbackReconciliation,
) -> Result<()> {
    let Some(document) = Store::event_feedback_from(tx, event_uuid)? else {
        return Ok(());
    };
    if document.feedback_updated_at != stamp {
        return Ok(());
    }
    tx.execute(
        "DELETE FROM event_feedback WHERE event_uuid = ?1",
        params![event_uuid],
    )?;
    outcome.changed += 1;
    outcome.classifier_changed |= !feedback_classifier_effect(&document).is_empty();
    Ok(())
}

/// Store a document the PHR holds, and make the event's own flags agree with it.
fn write_document(tx: &Transaction<'_>, document: &EventFeedback) -> Result<()> {
    let now = format_stamp(Utc::now());
    tx.execute(
        "INSERT INTO event_feedback
            (event_uuid, original_class, state, target_class, embedding, embedding_dim,
             model_version, peak_dbfs, mean_dbfs, noise_floor_dbfs, capture_device_id,
             actor_device_id, feedback_updated_at, synced_at, server_revision)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)
         ON CONFLICT(event_uuid) DO UPDATE SET
            original_class = excluded.original_class,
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
            synced_at = excluded.synced_at,
            server_revision = excluded.server_revision,
            sync_hold = NULL,
            sync_retry_at = NULL",
        params![
            document.event_uuid,
            document.original_class.as_str(),
            document.state.as_str(),
            document.target_class.map(EventType::as_str),
            document.embedding.as_deref().map(f32_to_blob),
            document.embedding_dim.map(|dim| dim as i64),
            document.model_version,
            document.peak_dbfs,
            document.mean_dbfs,
            document.noise_floor_dbfs,
            document.capture_device_id,
            document.actor_device_id,
            document.feedback_updated_at,
            now,
            document.server_revision,
        ],
    )?;
    let at = &document.feedback_updated_at;
    let is_false_positive = document.state == EventFeedbackState::FalsePositive;
    // The PHR wrote its own copy of these with the document, so nothing is left to send.
    tx.execute(
        "UPDATE events
            SET false_positive_at = ?2, corrected_to = ?3, corrected_at = ?4,
                flag_synced_at = flag_updated_at
          WHERE uuid = ?1",
        params![
            document.event_uuid,
            is_false_positive.then_some(at),
            document.target_class.map(EventType::as_str),
            document.target_class.map(|_| at),
        ],
    )?;
    Ok(())
}
