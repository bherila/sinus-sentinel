//! UI-independent application state (SPEC §6). Handles today's counts, the
//! seven-day histogram, congestion score, and pause state machine.

use std::collections::HashMap;

use chrono::{DateTime, Duration, FixedOffset, NaiveDate, TimeZone, Utc};
use sinus_core::error::Result;
use sinus_core::store::{EventWithSyncStatus, Store};
use sinus_core::types::EventType;

/// Count events per class in `[from, to)`.
pub fn counts_in_range(
    store: &Store,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> HashMap<EventType, i64> {
    let mut counts: HashMap<EventType, i64> = HashMap::new();
    // `events_in_range` already drops reported misdetections. Corrections do
    // still count — under the class the user corrected them to, matching the
    // PHR's `COALESCE(corrected_to_event_type, event_type)`.
    if let Ok(events) = store.events_in_range(from, to) {
        for e in events {
            *counts.entry(e.effective_type()).or_insert(0) += 1;
        }
    }
    counts
}

/// Counts for the local day containing `now` at a fixed UTC offset. Every shell
/// passes its own offset: "today" is the user's day, not UTC's, so an evening
/// cough west of Greenwich must not land on tomorrow's bar.
pub fn today_counts_at_offset(
    store: &Store,
    now: DateTime<Utc>,
    offset_minutes: i32,
) -> HashMap<EventType, i64> {
    let offset = fixed_offset(offset_minutes);
    let date = now.with_timezone(&offset).date_naive();
    let start = local_midnight_utc(date, offset);
    let end = start + Duration::days(1);
    counts_in_range(store, start, end)
}

/// One day's per-class counts for the trend chart.
#[derive(Debug, Clone, PartialEq)]
pub struct DayCount {
    pub date: NaiveDate,
    pub counts: HashMap<EventType, i64>,
}

impl DayCount {
    // The chart now stacks per-class series, so only tests still sum a day.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn total(&self) -> i64 {
        self.counts.values().sum()
    }
}

/// The last `days` local days at a fixed UTC offset, oldest first, each with
/// per-class counts. The final entry is the day containing `now`.
pub fn daily_histogram_at_offset(
    store: &Store,
    days: i64,
    now: DateTime<Utc>,
    offset_minutes: i32,
) -> Vec<DayCount> {
    let offset = fixed_offset(offset_minutes);
    let today = now.with_timezone(&offset).date_naive();
    (0..days)
        .rev()
        .map(|d| {
            let date = today - Duration::days(d);
            let start = local_midnight_utc(date, offset);
            let end = start + Duration::days(1);
            DayCount {
                date,
                counts: counts_in_range(store, start, end),
            }
        })
        .collect()
}

/// Which events of a day to list.
#[derive(Debug, Clone, Default)]
pub struct DayQuery {
    /// `None`, or a day that has not started yet, means the day containing `now`.
    pub date: Option<NaiveDate>,
    /// Only events currently labelled as this class.
    pub event_type: Option<EventType>,
    /// Events to list whatever their class: those judged while the list was
    /// open, so that correcting one does not make it vanish from a filtered list.
    pub keep: Vec<String>,
    /// Most events to return, newest first.
    pub limit: usize,
}

/// One local day's events, newest first, reported misdetections included so
/// they can be undone.
#[derive(Debug, Clone)]
pub struct DayEvents {
    pub date: NaiveDate,
    /// 0 for the day containing `now`.
    pub days_ago: i64,
    /// `None` when nothing was recorded before this day.
    pub previous: Option<NaiveDate>,
    /// `None` when this is the day containing `now`.
    pub next: Option<NaiveDate>,
    pub events: Vec<EventWithSyncStatus>,
    /// How many events matched, including those `limit` left out.
    pub total: usize,
}

/// The events behind one bar of [`daily_histogram_at_offset`], using the same
/// fixed offset so that a bar and its list agree on where the day starts.
pub fn day_events_at_offset(
    store: &Store,
    query: &DayQuery,
    now: DateTime<Utc>,
    offset_minutes: i32,
) -> Result<DayEvents> {
    let offset = fixed_offset(offset_minutes);
    let today = now.with_timezone(&offset).date_naive();
    let date = query.date.map_or(today, |date| date.min(today));
    let start = local_midnight_utc(date, offset);
    let end = start + Duration::days(1);
    let (events, total) = store.events_of_type_with_sync_status(
        start,
        end,
        query.event_type,
        &query.keep,
        query.limit,
    )?;
    let has_earlier = !store
        .recent_events_limited(DateTime::UNIX_EPOCH, start, 1)?
        .is_empty();
    Ok(DayEvents {
        date,
        days_ago: (today - date).num_days(),
        previous: has_earlier.then(|| date - Duration::days(1)),
        next: (date < today).then(|| date + Duration::days(1)),
        events,
        total,
    })
}

/// This machine's current UTC offset in minutes. Shells that have a richer
/// notion of the local zone (Swift's `TimeZone.current`) pass their own instead.
pub fn local_offset_minutes() -> i32 {
    chrono::Local::now().offset().local_minus_utc() / 60
}

fn fixed_offset(offset_minutes: i32) -> FixedOffset {
    FixedOffset::east_opt(offset_minutes.clamp(-1_439, 1_439) * 60)
        .expect("clamped timezone offset is valid")
}

pub fn local_midnight_at_offset(now: DateTime<Utc>, offset_minutes: i32) -> DateTime<Utc> {
    let offset = fixed_offset(offset_minutes);
    local_midnight_utc(now.with_timezone(&offset).date_naive(), offset)
}

fn local_midnight_utc(date: NaiveDate, offset: FixedOffset) -> DateTime<Utc> {
    offset
        .from_local_datetime(&date.and_hms_opt(0, 0, 0).expect("midnight is valid"))
        .single()
        .expect("fixed offsets have no ambiguous local times")
        .with_timezone(&Utc)
}

#[derive(Default)]
pub struct Today {
    pub counts: HashMap<EventType, i64>,
    pub monitored_hours: f64,
    pub score: f64,
}

/// Keep every event visible. Only sounds inside measured intervals belong
/// in the rate, especially on the day of an upgrade from an untimed build.
pub fn today_summary(
    store: &Store,
    coverage: &crate::coverage::Coverage,
    now: DateTime<Utc>,
    offset_minutes: i32,
) -> Result<Today> {
    let start = local_midnight_at_offset(now, offset_minutes);
    let spans = coverage.intervals(store, start, now)?;
    let monitored_hours = spans.iter().map(|r| r.end - r.start).sum::<i64>() as f64 / 3_600_000.0;
    let mut counts = HashMap::new();
    let mut measured = HashMap::new();
    for event in store.events_in_range(start, start + Duration::days(1))? {
        let class = event.effective_type();
        *counts.entry(class).or_default() += 1;
        let at = event.occurred_at.timestamp_millis();
        let i = spans.partition_point(|r| r.end <= at);
        if spans.get(i).is_some_and(|r| r.contains(&at)) {
            *measured.entry(class).or_default() += 1;
        }
    }
    Ok(Today {
        counts,
        monitored_hours,
        score: congestion_score(&measured, monitored_hours),
    })
}

/// Daily congestion score (SPEC §2): weighted event sum normalized per monitored
/// hour. Blockage indicators weigh double, clearing actions 1, cough 0.5.
pub fn congestion_score(counts: &HashMap<EventType, i64>, monitored_hours: f64) -> f64 {
    let weighted: f64 = counts
        .iter()
        .map(|(et, &n)| et.congestion_weight() * n as f64)
        .sum();
    if monitored_hours <= 0.0 || weighted == 0.0 {
        return 0.0;
    }
    weighted / monitored_hours
}

/// Pause state (SPEC §6 tray: pause 15 min / 1 h / until resumed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseState {
    Running,
    PausedUntil(DateTime<Utc>),
    PausedIndefinite,
}

impl PauseState {
    /// Whether capture is currently paused at `now`.
    pub fn is_paused(&self, now: DateTime<Utc>) -> bool {
        match self {
            PauseState::Running => false,
            PauseState::PausedIndefinite => true,
            PauseState::PausedUntil(t) => now < *t,
        }
    }

    /// Remaining pause duration, if any.
    pub fn remaining(&self, now: DateTime<Utc>) -> Option<Duration> {
        match self {
            PauseState::PausedUntil(t) if now < *t => Some(*t - now),
            _ => None,
        }
    }

    /// Auto-clears an expired timed pause back to `Running`.
    pub fn normalized(self, now: DateTime<Utc>) -> PauseState {
        match self {
            PauseState::PausedUntil(t) if now >= t => PauseState::Running,
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sinus_core::types::Source;

    fn event(et: EventType, at: DateTime<Utc>) -> sinus_core::types::Event {
        sinus_core::types::Event {
            uuid: uuid::Uuid::new_v4().to_string(),
            event_type: et,
            occurred_at: at,
            tz_offset_min: 0,
            duration_ms: 500,
            confidence: 0.7,
            burst_count: 1,
            peak_dbfs: Some(-15.0),
            mean_dbfs: Some(-28.0),
            noise_floor_dbfs: Some(-55.0),
            uncertainty: None,
            model_version: "test@0".into(),
            source: Source::DesktopMac,
            device_id: "d".into(),
            uploaded_at: None,
            deleted: false,
            false_positive_at: None,
            corrected_to: None,
            corrected_at: None,
            reject_count: 0,
            rejected_at: None,
        }
    }

    #[test]
    fn checkpoint_and_live_tail_count_once_and_legacy_events_stay_out_of_the_rate() {
        let store = Store::open_in_memory().unwrap();
        let coverage = crate::coverage::Coverage::default();
        let start = "2026-07-24T12:00:00Z".parse::<DateTime<Utc>>().unwrap();
        for seconds in [-1, 0, 1799, 1800] {
            store
                .insert_event(&event(EventType::Cough, start + Duration::seconds(seconds)))
                .unwrap();
        }
        let now = start + Duration::hours(2);
        let summary = || today_summary(&store, &coverage, now, 0).unwrap();
        assert_eq!(summary().counts[&EventType::Cough], 4);
        assert_eq!(summary().score, 0.0);
        coverage.record(&store, start, 0, 30_000);
        assert_eq!(
            today_summary(&store, &Default::default(), now, 0)
                .unwrap()
                .monitored_hours,
            30.0 / 3600.0
        );
        coverage.record(&store, start, 30_000, 1_799_000);
        coverage.record(&store, start, 1_799_000, 1_800_000);
        assert_eq!(summary().monitored_hours, 0.5);
        assert_eq!(summary().score, 2.0);
        coverage.finish(&store);
        coverage.record(&store, start, 60_000, 120_000);
        assert_eq!(summary().monitored_hours, 0.5);
        assert_eq!(summary().score, 2.0);
    }

    #[test]
    fn today_counts_group_by_class() {
        let store = Store::open_in_memory().unwrap();
        let now = Utc::now();
        store.insert_event(&event(EventType::Cough, now)).unwrap();
        store.insert_event(&event(EventType::Cough, now)).unwrap();
        store.insert_event(&event(EventType::Sniffle, now)).unwrap();
        let counts = today_counts_at_offset(&store, now, 0);
        assert_eq!(counts[&EventType::Cough], 2);
        assert_eq!(counts[&EventType::Sniffle], 1);
    }

    #[test]
    fn histogram_buckets_by_day() {
        let store = Store::open_in_memory().unwrap();
        let now = Utc::now();
        let yesterday = now - Duration::days(1);
        store.insert_event(&event(EventType::Cough, now)).unwrap();
        store
            .insert_event(&event(EventType::Hawk, yesterday))
            .unwrap();
        let hist = daily_histogram_at_offset(&store, 7, now, 0);
        assert_eq!(hist.len(), 7);
        assert_eq!(hist[6].total(), 1); // today
        assert_eq!(hist[5].total(), 1); // yesterday
        assert_eq!(hist[0].total(), 0); // 6 days ago
    }

    #[test]
    fn local_day_uses_the_supplied_offset() {
        let store = Store::open_in_memory().unwrap();
        let now = "2026-07-24T01:00:00Z".parse::<DateTime<Utc>>().unwrap();
        store
            .insert_event(&event(EventType::Cough, now - Duration::hours(2)))
            .unwrap();

        assert_eq!(
            today_counts_at_offset(&store, now, -7 * 60)
                .get(&EventType::Cough)
                .copied(),
            Some(1)
        );
        assert!(today_counts_at_offset(&store, now, 0).is_empty());
    }

    fn named(uuid: &str, et: EventType, at: &str) -> sinus_core::types::Event {
        sinus_core::types::Event {
            uuid: uuid.into(),
            ..event(et, at.parse().unwrap())
        }
    }

    fn uuids(day: &DayEvents) -> Vec<&str> {
        day.events.iter().map(|e| e.event.uuid.as_str()).collect()
    }

    #[test]
    fn day_events_match_the_bar_at_the_same_offset() {
        let store = Store::open_in_memory().unwrap();
        // UTC-7: the local 23rd runs from 07:00Z on the 23rd to 07:00Z on the 24th.
        let now = "2026-07-24T20:00:00Z".parse::<DateTime<Utc>>().unwrap();
        let offset = -7 * 60;
        for (uuid, at) in [
            ("before", "2026-07-23T06:59:59Z"),
            ("first", "2026-07-23T07:00:00Z"),
            ("last", "2026-07-24T06:59:59Z"),
            ("after", "2026-07-24T07:00:00Z"),
        ] {
            store
                .insert_event(&named(uuid, EventType::Cough, at))
                .unwrap();
        }
        let bars = daily_histogram_at_offset(&store, 3, now, offset);
        let list = |date| {
            let query = DayQuery {
                date,
                limit: 10,
                ..Default::default()
            };
            day_events_at_offset(&store, &query, now, offset).unwrap()
        };

        let yesterday = list(Some(bars[1].date));
        assert_eq!(uuids(&yesterday), ["last", "first"]);
        assert_eq!(yesterday.total as i64, bars[1].total());
        assert_eq!(yesterday.days_ago, 1);
        assert_eq!(yesterday.previous, Some(bars[0].date));
        assert_eq!(yesterday.next, Some(bars[2].date));

        // Nothing is older than the oldest day, or newer than today.
        assert_eq!(list(Some(bars[0].date)).previous, None);
        let today = list(None);
        assert_eq!(uuids(&today), ["after"]);
        assert_eq!((today.date, today.days_ago), (bars[2].date, 0));
        assert_eq!(today.next, None);
        assert_eq!(list(today.date.succ_opt()).date, today.date);
    }

    #[test]
    fn day_events_keep_reports_and_say_when_there_are_more() {
        let store = Store::open_in_memory().unwrap();
        let now = "2026-07-24T20:00:00Z".parse::<DateTime<Utc>>().unwrap();
        for (uuid, et, at) in [
            ("cough", EventType::Cough, "2026-07-24T10:00:00Z"),
            ("reported", EventType::Cough, "2026-07-24T11:00:00Z"),
            ("deleted", EventType::Cough, "2026-07-24T12:00:00Z"),
            ("sneeze", EventType::Sneeze, "2026-07-24T13:00:00Z"),
        ] {
            store.insert_event(&named(uuid, et, at)).unwrap();
        }
        store.mark_deleted("deleted").unwrap();
        crate::flag::report_false_positive(&store, "reported").unwrap();
        let list = |event_type, keep: &[&str], limit| {
            let query = DayQuery {
                event_type,
                keep: keep.iter().map(|uuid| uuid.to_string()).collect(),
                limit,
                ..Default::default()
            };
            day_events_at_offset(&store, &query, now, 0).unwrap()
        };

        assert_eq!(uuids(&list(None, &[], 10)), ["sneeze", "reported", "cough"]);
        let cut = list(None, &[], 2);
        assert_eq!(uuids(&cut), ["sneeze", "reported"]);
        assert_eq!(cut.total, 3);

        // A correction moves an event to its new class, unless it is kept.
        let coughs = Some(EventType::Cough);
        crate::flag::recharacterize(&store, "cough", EventType::Hawk).unwrap();
        assert_eq!(uuids(&list(coughs, &[], 10)), ["reported"]);
        assert_eq!(uuids(&list(coughs, &["cough"], 10)), ["reported", "cough"]);
        assert_eq!(uuids(&list(Some(EventType::Hawk), &[], 10)), ["cough"]);
    }

    #[test]
    fn congestion_weights_blockage_double() {
        let mut counts = HashMap::new();
        counts.insert(EventType::Sniffle, 2); // 2 * 2.0 = 4.0
        counts.insert(EventType::Cough, 4); // 4 * 0.5 = 2.0
                                            // total weighted 6.0 over 3 monitored hours = 2.0
        assert_eq!(congestion_score(&counts, 3.0), 2.0);
        assert_eq!(congestion_score(&counts, 0.0), 0.0);
    }

    #[test]
    fn pause_state_machine() {
        let now = Utc::now();
        assert!(!PauseState::Running.is_paused(now));
        assert!(PauseState::PausedIndefinite.is_paused(now));

        let future = PauseState::PausedUntil(now + Duration::minutes(15));
        assert!(future.is_paused(now));
        assert!(future.remaining(now).is_some());
        assert_eq!(future.normalized(now), future);

        let past = PauseState::PausedUntil(now - Duration::minutes(1));
        assert!(!past.is_paused(now));
        assert_eq!(past.normalized(now), PauseState::Running);
    }
}
