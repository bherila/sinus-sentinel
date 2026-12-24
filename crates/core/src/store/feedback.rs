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

#[cfg(test)]
mod tests {
    use super::super::tests::{feedback_input, sample_event};
    use super::*;

    const EARLIER: &str = "2026-07-01T09:00:00.000001Z";
    const LATER: &str = "2026-07-01T09:00:00.000002Z";

    /// A document as the PHR returns it, about an event the detector called a sniffle.
    fn remote(uuid: &str, state: EventFeedbackState, stamp: &str) -> EventFeedback {
        EventFeedback {
            event_uuid: uuid.to_string(),
            original_class: EventType::Sniffle,
            state,
            target_class: (state == EventFeedbackState::Corrected).then_some(EventType::Hawk),
            embedding: Some(vec![0.25, 0.5]),
            embedding_dim: Some(2),
            model_version: Some("model@1".into()),
            peak_dbfs: Some(-12.0),
            mean_dbfs: Some(-24.0),
            noise_floor_dbfs: Some(-55.0),
            capture_device_id: Some("other-device".into()),
            actor_device_id: "other-device".into(),
            feedback_updated_at: stamp.to_string(),
            synced_at: None,
            server_revision: 1,
        }
    }

    /// An uploaded event whose feedback, given now, is waiting to upload.
    fn store_with_pending(uuid: &str, state: EventFeedbackState) -> Store {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event(uuid)).unwrap();
        store
            .mark_uploaded(&[uuid.to_string()], Utc::now())
            .unwrap();
        store
            .apply_event_feedback(uuid, feedback_input(state, None))
            .unwrap();
        store
    }

    fn set_stamp(store: &Store, stamp: DateTime<Utc>) {
        store
            .conn
            .execute(
                "UPDATE event_feedback SET feedback_updated_at = ?1",
                params![format_stamp(stamp)],
            )
            .unwrap();
    }

    fn stamp_of(store: &Store, uuid: &str) -> String {
        let feedback = store.event_feedback(uuid).unwrap().unwrap();
        feedback.feedback_updated_at
    }

    #[test]
    fn stamps_have_one_width_and_keep_their_order() {
        let ordered = [
            "garbage",
            "2026-07-01T09:00:00Z",
            "2026-07-01T09:00:00.000001999+00:00",
            "2026-07-01T09:00:00.1+00:00",
            "2026-07-01T04:00:00.2-05:00",
        ]
        .map(canonical_stamp);
        assert!(ordered.is_sorted());
        assert!(ordered.iter().all(|stamp| stamp.len() == 27));
        assert_eq!(ordered[2], EARLIER);
    }

    #[test]
    fn a_change_is_always_after_the_answer_it_replaces() {
        let store = store_with_pending("event", EventFeedbackState::Confirmed);
        // The answer came from a device whose clock is ahead of this one's.
        let ahead = Utc::now() + Duration::minutes(4);
        set_stamp(&store, ahead);

        store
            .apply_event_feedback("event", feedback_input(EventFeedbackState::None, None))
            .unwrap();

        assert_eq!(
            stamp_of(&store, "event"),
            format_stamp(ahead + Duration::microseconds(1))
        );
    }

    #[test]
    fn feedback_on_another_devices_event_trains_but_is_not_history() {
        let store = Store::open_in_memory().unwrap();
        let documents = [
            remote("confirmed", EventFeedbackState::Confirmed, EARLIER),
            remote("corrected", EventFeedbackState::Corrected, LATER),
        ];
        let outcome = store.reconcile_feedback(&documents, None).unwrap();
        assert_eq!((outcome.changed, outcome.classifier_changed), (2, true));

        let examples: Vec<_> = store
            .classifier_enrollments()
            .unwrap()
            .into_iter()
            .map(|e| (e.class, e.is_negative, e.negative_scoped))
            .collect();
        assert_eq!(
            examples,
            [
                (EventType::Sniffle, false, false),
                (EventType::Hawk, false, false),
                (EventType::Sniffle, true, true),
            ]
        );
        assert_eq!(store.training_groups().unwrap().len(), 2);

        let (from, to) = (DateTime::UNIX_EPOCH, Utc::now() + Duration::days(1));
        assert!(store.events_in_range(from, to).unwrap().is_empty());
        assert!(store
            .recent_events_with_sync_status_limited(from, to, 10)
            .unwrap()
            .is_empty());
        assert_eq!(store.event_count().unwrap(), 0);
        assert_eq!(store.pending_work_count().unwrap(), 0);

        // The person can still take the lesson back from here.
        let cleared = store
            .apply_event_feedback("corrected", feedback_input(EventFeedbackState::None, None))
            .unwrap();
        assert!(cleared.classifier_changed && cleared.sync_required);
        let pending = store.event_feedback("corrected").unwrap().unwrap();
        assert_eq!(pending.original_class, EventType::Sniffle);
        assert_eq!(pending.embedding, Some(vec![0.25, 0.5]));
        assert_eq!(pending.capture_device_id.as_deref(), Some("other-device"));
        assert_eq!(store.due_feedback().unwrap().len(), 1);
        store.clear_all_event_feedback("this-device").unwrap();
        assert!(store.classifier_enrollments().unwrap().is_empty());
        assert_eq!(store.due_feedback().unwrap().len(), 2);
    }

    #[test]
    fn a_document_waits_for_its_event_and_goes_with_its_deletion() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("event")).unwrap();
        store
            .apply_event_feedback(
                "event",
                feedback_input(EventFeedbackState::FalsePositive, None),
            )
            .unwrap();
        assert!(store.due_feedback().unwrap().is_empty());
        assert_eq!(store.pending_work_count().unwrap(), 1, "only the event");

        let uuids = ["event".to_string()];
        store.mark_uploaded(&uuids, Utc::now()).unwrap();
        assert_eq!(store.due_feedback().unwrap().len(), 1);
        assert_eq!(store.pending_work_count().unwrap(), 1, "the document");
        assert!(
            store.pending_legacy_flags(10).unwrap().is_empty(),
            "the document carries the flag"
        );

        store.mark_deleted("event").unwrap();
        assert!(store.due_feedback().unwrap().is_empty());
        store.purge(&uuids).unwrap();
        assert!(store.event_feedback("event").unwrap().is_none());
    }

    #[test]
    fn a_refused_document_is_neither_sent_nor_counted_until_its_hold_ends() {
        for (hold, still_waiting) in [
            (FeedbackHold::ClockSkew, Duration::minutes(14)),
            (FeedbackHold::EventMissing, Duration::hours(23)),
            (FeedbackHold::Rejected, Duration::hours(23)),
        ] {
            let store = store_with_pending("event", EventFeedbackState::Confirmed);
            let sent = stamp_of(&store, "event");
            let held = || {
                store.hold_feedback("event", &sent, hold).unwrap();
                assert!(store.due_feedback().unwrap().is_empty(), "{hold:?}");
                assert_eq!(store.pending_work_count().unwrap(), 0, "{hold:?}");
            };
            let let_time_pass = |time: Duration| {
                store
                    .conn
                    .execute(
                        "UPDATE event_feedback SET sync_retry_at = ?1",
                        params![format_stamp(Utc::now() + hold.wait() - time)],
                    )
                    .unwrap();
            };

            held();
            let_time_pass(still_waiting);
            assert!(store.due_feedback().unwrap().is_empty(), "{hold:?}");
            let_time_pass(hold.wait());
            assert_eq!(store.due_feedback().unwrap().len(), 1, "{hold:?}");
            // The clock was a year ahead when the hold began.
            held();
            let_time_pass(Duration::days(-365));
            assert_eq!(store.due_feedback().unwrap().len(), 1, "{hold:?}");
            // A new answer is not the refused one.
            held();
            store
                .apply_event_feedback("event", feedback_input(EventFeedbackState::None, None))
                .unwrap();
            assert_eq!(store.due_feedback().unwrap().len(), 1, "{hold:?}");
            // And the refusal of an old answer does not hold it.
            store.hold_feedback("event", &sent, hold).unwrap();
            assert_eq!(store.due_feedback().unwrap().len(), 1, "{hold:?}");
        }
    }

    #[test]
    fn uploading_the_event_releases_feedback_the_server_missed_it_for() {
        let store = store_with_pending("event", EventFeedbackState::Confirmed);
        let sent = stamp_of(&store, "event");
        store
            .hold_feedback("event", &sent, FeedbackHold::EventMissing)
            .unwrap();
        store
            .mark_uploaded(&["event".to_string()], Utc::now())
            .unwrap();
        assert_eq!(store.due_feedback().unwrap().len(), 1);
    }

    #[test]
    fn feedback_dated_by_a_wrong_clock_recovers_once_the_clock_is_right() {
        let store = store_with_pending("event", EventFeedbackState::Confirmed);
        let hold = |stamp: DateTime<Utc>| {
            set_stamp(&store, stamp);
            store
                .hold_feedback("event", &format_stamp(stamp), FeedbackHold::ClockSkew)
                .unwrap();
        };

        // The clock still disagrees with the server's: the date is not in its future.
        hold(Utc::now());
        store.redate_skewed_feedback().unwrap();
        assert!(store.due_feedback().unwrap().is_empty());

        let next_year = Utc::now() + Duration::days(365);
        hold(next_year);
        store.redate_skewed_feedback().unwrap();
        assert_eq!(store.due_feedback().unwrap().len(), 1);
        assert!(stamp_of(&store, "event") <= format_stamp(Utc::now()));

        // Nor does a new answer follow the date nobody accepted.
        hold(next_year);
        store
            .apply_event_feedback("event", feedback_input(EventFeedbackState::None, None))
            .unwrap();
        assert!(stamp_of(&store, "event") <= format_stamp(Utc::now()));
    }

    #[test]
    fn without_the_endpoint_flags_go_the_old_way_and_nothing_is_outstanding() {
        let store = store_with_pending("event", EventFeedbackState::FalsePositive);
        store.set_feedback_supported(false).unwrap();

        let flags = store.pending_legacy_flags(10).unwrap();
        assert_eq!(flags.len(), 1);
        store.mark_flags_synced(&flags).unwrap();
        assert_eq!(store.pending_work_count().unwrap(), 0);
        let recent = store
            .recent_events_with_sync_status_limited(
                DateTime::UNIX_EPOCH,
                Utc::now() + Duration::days(1),
                1,
            )
            .unwrap();
        assert!(recent[0].synced, "the PHR has all it can take");

        // Still sent whenever the endpoint is asked for again.
        assert_eq!(store.due_feedback().unwrap().len(), 1);
        store.set_feedback_supported(true).unwrap();
        assert_eq!(store.pending_work_count().unwrap(), 1);
    }

    #[test]
    fn a_later_local_answer_survives_and_an_earlier_or_equal_one_is_replaced() {
        let store = store_with_pending("event", EventFeedbackState::Confirmed);
        let mine = store.event_feedback("event").unwrap().unwrap();

        // An equal time is settled by the device id, bytewise: "Z…" sorts before "a…".
        for (actor, stands) in [("Zebra", false), ("zebra", true)] {
            let mut theirs = remote(
                "event",
                EventFeedbackState::FalsePositive,
                &mine.feedback_updated_at,
            );
            theirs.actor_device_id = actor.to_string();
            let outcome = store.reconcile_feedback(&[theirs], None).unwrap();
            assert_eq!(outcome.changed, usize::from(stands), "{actor}");
            let now = store.event_feedback("event").unwrap().unwrap();
            assert_eq!(now.synced_at.is_some(), stands, "{actor}");
        }

        let event = store.get_event("event").unwrap().unwrap();
        assert!(event.false_positive_at.is_some());
        assert!(store.pending_flags(10).unwrap().is_empty());
        assert_eq!(store.pending_work_count().unwrap(), 0);
    }

    #[test]
    fn only_a_changed_example_asks_for_a_reload() {
        let store = Store::open_in_memory().unwrap();
        let mut document = remote("event", EventFeedbackState::Confirmed, EARLIER);
        let adopt = |document: &EventFeedback| {
            let outcome = store
                .reconcile_feedback(std::slice::from_ref(document), None)
                .unwrap();
            (outcome.changed, outcome.classifier_changed)
        };
        assert_eq!(adopt(&document), (1, true));
        assert_eq!(adopt(&document), (0, false));

        // The same answer given again elsewhere.
        document.feedback_updated_at = LATER.into();
        document.server_revision = 2;
        assert_eq!(adopt(&document), (1, false));

        document.state = EventFeedbackState::FalsePositive;
        document.server_revision = 3;
        document.actor_device_id = "third-device".into();
        assert_eq!(adopt(&document), (1, true));

        // Without an embedding there is no example to change.
        let mut silent = remote("silent", EventFeedbackState::Confirmed, EARLIER);
        silent.embedding = None;
        silent.embedding_dim = None;
        assert_eq!(adopt(&silent), (1, false));
    }

    #[test]
    fn feedback_whose_event_is_gone_everywhere_goes_too() {
        let store = store_with_pending("own", EventFeedbackState::Confirmed);
        let own = store.event_feedback("own").unwrap().unwrap();
        let kept = remote("kept", EventFeedbackState::Confirmed, EARLIER);
        let gone = remote("gone", EventFeedbackState::Confirmed, EARLIER);
        store
            .reconcile_feedback(&[own, kept.clone(), gone.clone()], None)
            .unwrap();

        let listed = HashSet::from(["kept".to_string()]);
        let outcome = store.reconcile_feedback(&[kept], Some(&listed)).unwrap();
        assert_eq!((outcome.changed, outcome.classifier_changed), (1, true));
        assert!(store.event_feedback("gone").unwrap().is_none());
        assert!(store.event_feedback("kept").unwrap().is_some());
        assert!(
            store.event_feedback("own").unwrap().is_some(),
            "this device's own events are its own to delete"
        );

        // An answer given here before hearing of the deletion finds no event.
        store.reconcile_feedback(&[gone], None).unwrap();
        store
            .apply_event_feedback("gone", feedback_input(EventFeedbackState::None, None))
            .unwrap();
        let sent = stamp_of(&store, "gone");
        store
            .hold_feedback("gone", &sent, FeedbackHold::EventMissing)
            .unwrap();
        assert!(store.event_feedback("gone").unwrap().is_none());
    }
}
