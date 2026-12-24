//! "Needs Review": the recent events most worth the user's judgement (issue #26).
//!
//! Works from the decision uncertainty stored with each event, never from its
//! class or history, so events recorded before that was captured never appear.
//! Neither do events the user has already confirmed, reported or corrected;
//! undoing that feedback makes the event eligible again.

use std::cmp::Ordering;

use chrono::{DateTime, Duration, Utc};
use sinus_core::error::Result;
use sinus_core::store::{EventWithSyncStatus, Store};
use sinus_core::types::{DecisionUncertainty, Event, EventType, RunnerUpClass, ScoreSource};

/// How far back the filter looks. Long enough to catch up on a week, and well
/// inside the 30 days an event keeps the embedding that lets feedback teach.
const REVIEW_WINDOW: Duration = Duration::days(7);
/// Most events offered at once.
const REVIEW_LIMIT: usize = 50;

/// Below this lead over the runner-up, the two were a close call.
const SMALL_MARGIN: f32 = 0.10;
/// Winning YAMNet scores below this only just cleared the default thresholds
/// (0.25-0.30).
const LOW_NATIVE_CONFIDENCE: f32 = 0.40;
/// Likewise for similarity to the user's examples, which has to reach 0.65.
const LOW_PROTOTYPE_CONFIDENCE: f32 = 0.72;
/// How close the other half of a [`CONFUSED_PAIRS`] pair has to be to count.
/// YAMNet gives every class some score, so being second is not enough.
const PAIR_MARGIN: f32 = 0.25;
/// Without a margin: the YAMNet score at which the other half was really heard.
const PAIR_NATIVE_SCORE: f32 = 0.25;

/// Sounds that are commonly mistaken for each other, in either order.
const CONFUSED_PAIRS: [(EventType, RunnerUpClass); 5] = [
    (EventType::Cough, RunnerUpClass::Event(EventType::Sniffle)),
    (EventType::Sneeze, RunnerUpClass::Event(EventType::NoseBlow)),
    (
        EventType::Hawk,
        RunnerUpClass::Event(EventType::ThroatClearing),
    ),
    (EventType::Hawk, RunnerUpClass::Speech),
    (EventType::SnortSuck, RunnerUpClass::Breathing),
];

/// Why an event is worth reviewing, most pressing first. An event is listed under
/// the first that applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReviewReason {
    /// The runner-up scored nearly as high, or higher.
    SmallMargin,
    /// Nothing scored close, but the winner itself was weak.
    LowConfidence,
    /// A confident win over a sound it is commonly confused with.
    ConfusedPair,
}

#[derive(Debug, Clone)]
pub struct ReviewItem {
    pub stored: EventWithSyncStatus,
    pub reason: ReviewReason,
}

impl ReviewItem {
    /// Why the event is listed, to show beside it.
    pub fn explanation(&self) -> String {
        let runner_up = self
            .stored
            .event
            .uncertainty
            .and_then(|uncertainty| uncertainty.runner_up)
            .map(|class| class.as_str().replace('_', " "));
        match (self.reason, runner_up) {
            (ReviewReason::SmallMargin, Some(class)) => format!("close call with {class}"),
            (ReviewReason::ConfusedPair, Some(class)) => format!("could be {class}"),
            (_, Some(class)) => format!("low confidence, next was {class}"),
            (_, None) => "low confidence".to_string(),
        }
    }
}

/// Events from the last week that need review, the most uncertain first: small
/// margins, then weak wins, then confusable pairs (see [`ReviewReason`]).
pub fn needs_review(store: &Store, now: DateTime<Utc>) -> Result<Vec<ReviewItem>> {
    let mut items: Vec<ReviewItem> = store
        .unreviewed_events_with_uncertainty(now - REVIEW_WINDOW, now)?
        .into_iter()
        .filter_map(|stored| {
            let reason = reason(&stored.event)?;
            Some(ReviewItem { stored, reason })
        })
        .collect();
    items.sort_by(compare);
    items.truncate(REVIEW_LIMIT);
    Ok(items)
}

fn reason(event: &Event) -> Option<ReviewReason> {
    let uncertainty = event.uncertainty?;
    if uncertainty
        .margin
        .is_some_and(|margin| margin < SMALL_MARGIN)
    {
        Some(ReviewReason::SmallMargin)
    } else if spare_confidence(event) < 0.0 {
        Some(ReviewReason::LowConfidence)
    } else if is_confused_pair(event.event_type, &uncertainty) {
        Some(ReviewReason::ConfusedPair)
    } else {
        None
    }
}

/// Confidence relative to its own scale's "low" mark, so native and prototype
/// wins can be ranked together.
fn spare_confidence(event: &Event) -> f32 {
    let low = match event.uncertainty.map(|u| u.win_source) {
        Some(ScoreSource::Prototype) => LOW_PROTOTYPE_CONFIDENCE,
        _ => LOW_NATIVE_CONFIDENCE,
    };
    event.confidence - low
}

fn is_confused_pair(winner: EventType, uncertainty: &DecisionUncertainty) -> bool {
    let Some(runner_up) = uncertainty.runner_up else {
        return false;
    };
    let paired = CONFUSED_PAIRS.iter().any(|&(a, b)| {
        (winner == a && runner_up == b)
            || (RunnerUpClass::Event(winner) == b && runner_up == RunnerUpClass::Event(a))
    });
    let plausible = match uncertainty.margin {
        Some(margin) => margin < PAIR_MARGIN,
        None => uncertainty
            .runner_up_score
            .is_some_and(|score| score >= PAIR_NATIVE_SCORE),
    };
    paired && plausible
}

/// Reason first; then the smaller margin (none sorts last), the weaker win, the
/// newer event, and the uuid so equal events keep a stable order.
fn compare(a: &ReviewItem, b: &ReviewItem) -> Ordering {
    let margin = |item: &ReviewItem| {
        item.stored
            .event
            .uncertainty
            .and_then(|uncertainty| uncertainty.margin)
            .unwrap_or(f32::INFINITY)
    };
    let confidence = |item: &ReviewItem| spare_confidence(&item.stored.event);
    let by_margin = margin(a).total_cmp(&margin(b));
    let by_confidence = confidence(a).total_cmp(&confidence(b));
    a.reason
        .cmp(&b.reason)
        .then(match a.reason {
            ReviewReason::LowConfidence => by_confidence.then(by_margin),
            _ => by_margin.then(by_confidence),
        })
        .then_with(|| b.stored.event.occurred_at.cmp(&a.stored.event.occurred_at))
        .then_with(|| a.stored.event.uuid.cmp(&b.stored.event.uuid))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flag;
    use sinus_core::store::{EventFeedback, EventFeedbackState};
    use sinus_core::types::Source;

    const SNIFFLE: RunnerUpClass = RunnerUpClass::Event(EventType::Sniffle);

    fn event(
        uuid: &str,
        event_type: EventType,
        confidence: f32,
        uncertainty: Option<DecisionUncertainty>,
    ) -> Event {
        Event {
            uuid: uuid.to_string(),
            event_type,
            occurred_at: Utc::now() - Duration::hours(1),
            tz_offset_min: 0,
            duration_ms: 500,
            confidence,
            burst_count: 1,
            peak_dbfs: None,
            mean_dbfs: None,
            noise_floor_dbfs: None,
            uncertainty,
            model_version: "test@0".into(),
            source: Source::DesktopMac,
            device_id: "dev".into(),
            uploaded_at: None,
            deleted: false,
            false_positive_at: None,
            corrected_to: None,
            corrected_at: None,
            reject_count: 0,
            rejected_at: None,
        }
    }

    /// A native win whose confidence is `runner_up_score + margin`.
    fn native(
        uuid: &str,
        event_type: EventType,
        runner_up: RunnerUpClass,
        runner_up_score: f32,
        margin: f32,
    ) -> Event {
        event(
            uuid,
            event_type,
            runner_up_score + margin,
            Some(DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: Some(runner_up),
                runner_up_score: Some(runner_up_score),
                margin: Some(margin),
            }),
        )
    }

    /// A win by the only taught class, over a class only YAMNet scored.
    fn lone_prototype(
        uuid: &str,
        event_type: EventType,
        confidence: f32,
        runner_up: RunnerUpClass,
        runner_up_score: f32,
    ) -> Event {
        event(
            uuid,
            event_type,
            confidence,
            Some(DecisionUncertainty {
                win_source: ScoreSource::Prototype,
                runner_up: Some(runner_up),
                runner_up_score: Some(runner_up_score),
                margin: None,
            }),
        )
    }

    fn store_with(events: &[Event]) -> Store {
        let store = Store::open_in_memory().unwrap();
        for event in events {
            store.insert_event(event).unwrap();
        }
        store
    }

    fn listed(store: &Store) -> Vec<(String, ReviewReason)> {
        needs_review(store, Utc::now())
            .unwrap()
            .into_iter()
            .map(|item| (item.stored.event.uuid, item.reason))
            .collect()
    }

    fn uuids(store: &Store) -> Vec<String> {
        listed(store).into_iter().map(|(uuid, _)| uuid).collect()
    }

    #[test]
    fn orders_by_margin_then_confidence_then_confused_pair() {
        use ReviewReason::*;
        let speech = RunnerUpClass::Speech;
        // Inserted out of order on purpose.
        let store = store_with(&[
            native("pair-wide", EventType::Cough, SNIFFLE, 0.5, 0.2),
            native("weak", EventType::Cough, speech, 0.1, 0.25),
            native("close", EventType::Cough, speech, 0.6, 0.05),
            lone_prototype("weak-taught", EventType::Hawk, 0.66, speech, 0.1),
            native("held-back", EventType::Cough, SNIFFLE, 0.6, -0.1),
            native("pair", EventType::Cough, SNIFFLE, 0.5, 0.15),
            lone_prototype("pair-taught", EventType::Hawk, 0.9, speech, 0.4),
            native("clear", EventType::Cough, speech, 0.1, 0.8),
        ]);
        let expected = [
            // Beaten by a class a guard held back, then a narrow win.
            ("held-back", SmallMargin),
            ("close", SmallMargin),
            // 0.66 is 0.06 under the taught mark; 0.35 is 0.05 under the native.
            ("weak-taught", LowConfidence),
            ("weak", LowConfidence),
            ("pair", ConfusedPair),
            ("pair-wide", ConfusedPair),
            ("pair-taught", ConfusedPair),
        ]
        .map(|(uuid, reason)| (uuid.to_string(), reason));
        assert_eq!(listed(&store), expected);
    }

    #[test]
    fn every_documented_pair_counts_in_both_directions() {
        use EventType::*;
        for (a, b) in [(Cough, Sniffle), (Sneeze, NoseBlow), (Hawk, ThroatClearing)] {
            for (winner, runner_up) in [(a, b), (b, a)] {
                let event = native("e", winner, RunnerUpClass::Event(runner_up), 0.5, 0.2);
                assert_eq!(reason(&event), Some(ReviewReason::ConfusedPair));
            }
        }
        for (winner, runner_up) in [
            (Hawk, RunnerUpClass::Speech),
            (SnortSuck, RunnerUpClass::Breathing),
        ] {
            let event = lone_prototype("e", winner, 0.9, runner_up, 0.3);
            assert_eq!(reason(&event), Some(ReviewReason::ConfusedPair));
            // Barely heard at all: second only because something has to be.
            let event = lone_prototype("e", winner, 0.9, runner_up, 0.05);
            assert_eq!(reason(&event), None);
        }
        // Just as close, but not a pair anyone confuses.
        let event = native("e", Cough, RunnerUpClass::Speech, 0.5, 0.2);
        assert_eq!(reason(&event), None);
        // A pair, but nowhere near each other.
        let event = native("e", Cough, SNIFFLE, 0.1, 0.8);
        assert_eq!(reason(&event), None);
    }

    /// However weak an event from before the metadata existed was, there is no
    /// evidence it was contested.
    #[test]
    fn events_without_metadata_never_need_review() {
        let store = store_with(&[event("legacy", EventType::Cough, 0.26, None)]);
        assert!(uuids(&store).is_empty());
    }

    #[test]
    fn an_uncontested_weak_event_is_listed_without_a_runner_up() {
        let store = store_with(&[event(
            "alone",
            EventType::Cough,
            0.31,
            Some(DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: None,
                runner_up_score: None,
                margin: None,
            }),
        )]);
        let items = needs_review(&store, Utc::now()).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].explanation(), "low confidence");
    }

    #[test]
    fn feedback_takes_an_event_off_the_list_and_undo_returns_it() {
        type Feedback = fn(&Store) -> Result<flag::FeedbackOutcome>;
        let kinds: [Feedback; 3] = [
            |store| flag::confirm_event(store, "e"),
            |store| flag::report_false_positive(store, "e"),
            |store| flag::recharacterize(store, "e", EventType::Sniffle),
        ];
        for give_feedback in kinds {
            let store = store_with(&[native("e", EventType::Cough, SNIFFLE, 0.5, 0.05)]);
            assert_eq!(uuids(&store), ["e"]);
            give_feedback(&store).unwrap();
            assert!(uuids(&store).is_empty());
            flag::clear_flag(&store, "e").unwrap();
            assert_eq!(uuids(&store), ["e"]);
        }
    }

    /// Feedback given on another device counts too, and feedback about an event
    /// only another device recorded does not bring that event here.
    #[test]
    fn synced_feedback_takes_an_event_off_the_list_and_adds_none() {
        let store = store_with(&[
            native("e", EventType::Cough, SNIFFLE, 0.5, 0.05),
            native("other", EventType::Cough, SNIFFLE, 0.5, 0.06),
        ]);
        let document = |uuid: &str, state| EventFeedback {
            event_uuid: uuid.to_string(),
            original_class: EventType::Cough,
            state,
            target_class: None,
            embedding: None,
            embedding_dim: None,
            model_version: None,
            peak_dbfs: None,
            mean_dbfs: None,
            noise_floor_dbfs: None,
            capture_device_id: None,
            actor_device_id: "elsewhere".to_string(),
            feedback_updated_at: "2026-01-02T03:04:05.000000Z".to_string(),
            synced_at: Some("2026-01-02T03:04:06.000000Z".to_string()),
            server_revision: 1,
        };
        store
            .reconcile_feedback(
                &[
                    document("e", EventFeedbackState::Confirmed),
                    document("foreign", EventFeedbackState::None),
                ],
                None,
            )
            .unwrap();
        assert_eq!(uuids(&store), ["other"]);
    }

    #[test]
    fn deleted_and_older_events_are_left_out_and_the_list_is_bounded() {
        let mut old = native("old", EventType::Cough, SNIFFLE, 0.5, 0.0);
        old.occurred_at = Utc::now() - REVIEW_WINDOW - Duration::hours(1);
        let store = store_with(&[old, native("deleted", EventType::Cough, SNIFFLE, 0.5, 0.0)]);
        store.mark_deleted("deleted").unwrap();
        assert!(uuids(&store).is_empty());

        // The most uncertain survive the cut, not the newest.
        for i in 0..REVIEW_LIMIT + 5 {
            let mut event = native(
                &format!("e{i:03}"),
                EventType::Cough,
                SNIFFLE,
                0.5,
                0.001 * i as f32,
            );
            event.occurred_at = Utc::now() - Duration::hours(100 - i as i64);
            store.insert_event(&event).unwrap();
        }
        let listed = uuids(&store);
        assert_eq!(listed.len(), REVIEW_LIMIT);
        assert_eq!(listed[0], "e000");
        assert_eq!(listed[REVIEW_LIMIT - 1], "e049");
    }

    #[test]
    fn explanations_name_the_runner_up() {
        let explain = |event: Event| {
            needs_review(&store_with(&[event]), Utc::now()).unwrap()[0].explanation()
        };
        assert_eq!(
            explain(native("e", EventType::Cough, SNIFFLE, 0.5, 0.05)),
            "close call with sniffle"
        );
        assert_eq!(
            explain(native("e", EventType::Cough, SNIFFLE, 0.1, 0.2)),
            "low confidence, next was sniffle"
        );
        assert_eq!(
            explain(lone_prototype(
                "e",
                EventType::Hawk,
                0.9,
                RunnerUpClass::Event(EventType::ThroatClearing),
                0.4
            )),
            "could be throat clearing"
        );
    }
}
