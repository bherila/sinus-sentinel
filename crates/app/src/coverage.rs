//! Local monitoring time. Each capture worker publishes one continuous run of
//! scored audio. A reader can see the tail without waiting on model inference.
use std::ops::Range;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use sinus_core::error::Result;
use sinus_core::store::Store;

/// The one capture worker writes, history reads through a clone. The lock
/// protects only a pair of sample-clock timestamps, never a database write.
#[derive(Clone, Default)]
pub struct Coverage(Arc<Mutex<Option<Range<i64>>>>);

impl Coverage {
    /// Both offsets come from the pipeline's cumulative 16 kHz clock. Rounding
    /// each callback separately would lose time on non-integral millisecond reads.
    pub fn record(&self, store: &Store, base: DateTime<Utc>, before_ms: i64, after_ms: i64) {
        if before_ms >= after_ms {
            return;
        }
        let start = base.timestamp_millis() + before_ms;
        let end = base.timestamp_millis() + after_ms;
        let mut live = self.0.lock().unwrap();
        // Persist a completed span before replacing it so concurrent readers
        // can always see it, even across a gap from Teach or failed inference.
        if let Some(previous) = live.as_ref().filter(|span| span.end != start).cloned() {
            drop(live);
            save(store, previous);
            live = self.0.lock().unwrap();
            *live = None;
        }
        let span = live.get_or_insert(start..start);
        span.end = end;
        // Checkpoint the same row every 30 s of continuous audio. A crash can
        // lose the tail, never count time offline.
        if (end - span.start) / 30_000 != (start - span.start) / 30_000 {
            let checkpoint = span.clone();
            drop(live);
            save(store, checkpoint);
        }
    }

    pub fn finish(&self, store: &Store) {
        let span = self.0.lock().unwrap().clone();
        if let Some(span) = span {
            save(store, span);
            *self.0.lock().unwrap() = None;
        }
    }

    /// Clip to [local midnight, now) and union the live tail with checkpoints.
    /// An overlapping session after a clock adjustment counts only once.
    pub fn intervals(
        &self,
        store: &Store,
        from: DateTime<Utc>,
        now: DateTime<Utc>,
    ) -> Result<Vec<Range<i64>>> {
        let live = self.0.lock().unwrap().clone();
        let from = from.timestamp_millis();
        let to = now.timestamp_millis();
        let mut spans = store.monitoring_intervals(from..to)?;
        spans.extend(live);
        spans.sort_unstable_by_key(|span| span.start);
        let mut merged: Vec<Range<i64>> = Vec::new();
        for span in spans {
            let clipped = span.start.max(from)..span.end.min(to);
            if clipped.is_empty() {
                continue;
            }
            if let Some(last) = merged.last_mut().filter(|last| last.end >= clipped.start) {
                last.end = last.end.max(clipped.end);
            } else {
                merged.push(clipped);
            }
        }
        Ok(merged)
    }
}

fn save(store: &Store, span: Range<i64>) {
    // A failed timing write must not prevent event persistence or mic shutdown.
    if let Err(error) = store.save_monitoring_interval(span) {
        eprintln!("could not save monitoring time: {error}");
    }
}
