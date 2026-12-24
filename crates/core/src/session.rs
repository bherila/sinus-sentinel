//! Stage ⑤ — sessionizer (SPEC §4.1). Consecutive same-class windows with gaps
//! under 1.5 s merge into one event: `duration_ms` is the merged span,
//! `confidence` is the max window score, and `burst_count` is the number of
//! distinct energy peaks inside the span (a 5-cough fit is one event, burst 5).
//! Per-class cooldowns after an event closes suppress re-grips (e.g. 10 s for
//! `nose_blow`, 2 s for `cough`).

use std::collections::HashMap;

use crate::types::{DecisionUncertainty, EventType, WindowLoudness};

/// Sessionizer tuning (SPEC §4.1 ⑤).
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Same-class windows closer than this merge (SPEC: 1.5 s).
    pub merge_gap_ms: i64,
    /// Nominal window length added to a single-window span so a lone detection
    /// has a sensible duration (the 0.5 s patch hop).
    pub window_ms: i64,
    /// Minimum spacing between energy peaks to count them as distinct bursts.
    pub peak_min_gap_ms: i64,
    /// Per-class cooldown after an event closes.
    pub cooldowns_ms: HashMap<EventType, i64>,
}

impl Default for SessionConfig {
    fn default() -> Self {
        let mut cooldowns_ms = HashMap::new();
        cooldowns_ms.insert(EventType::NoseBlow, 10_000);
        cooldowns_ms.insert(EventType::Hawk, 5_000);
        cooldowns_ms.insert(EventType::Cough, 2_000);
        cooldowns_ms.insert(EventType::Sneeze, 2_000);
        cooldowns_ms.insert(EventType::ThroatClearing, 3_000);
        cooldowns_ms.insert(EventType::Sniffle, 2_000);
        cooldowns_ms.insert(EventType::SnortSuck, 3_000);
        SessionConfig {
            merge_gap_ms: 1_500,
            window_ms: 500,
            peak_min_gap_ms: 150,
            cooldowns_ms,
        }
    }
}

impl SessionConfig {
    fn cooldown(&self, et: EventType) -> i64 {
        self.cooldowns_ms.get(&et).copied().unwrap_or(2_000)
    }
}

/// Mean of accumulated linear power over what it was accumulated from, whether
/// `count` is hops or samples, back in dBFS.
pub(crate) fn power_to_dbfs(power_sum: f64, count: usize) -> f32 {
    let mean_power = power_sum / count as f64;
    (10.0 * mean_power.max(1e-30).log10()) as f32
}

/// Loudness measured over one analysis window (SPEC §4.1 ①). Built by the
/// pipeline from the gate's per-hop RMS and adaptive noise floor.
///
/// `power_sum` / `mean_hops` are carried in the linear power domain rather than
/// pre-averaged in dB so a session can combine several windows into one honest
/// mean: averaging dB values, or averaging per-window means, would both be
/// wrong. The pipeline guarantees the hops behind these two fields tile the
/// timeline without overlap, so summing across a session's windows counts each
/// hop exactly once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowLevels {
    /// Loudest whole hop in the window, dBFS. For the event-wide peak.
    pub peak_dbfs: f32,
    /// Sum of linear power over `mean_hops` non-overlapping hops.
    pub power_sum: f64,
    pub mean_hops: u32,
    /// Peak and power-domain mean, dBFS, over exactly the audio behind this
    /// window's embedding: every whole hop, plus the partial one the patch ends
    /// in. Windows share that audio with their neighbours, so these must not be
    /// combined across windows.
    pub window_peak_dbfs: f32,
    pub window_mean_dbfs: f32,
    /// Adaptive noise floor at the window's start, dBFS.
    pub floor_dbfs: f32,
}

impl WindowLevels {
    /// This window's own loudness, for retention beside its embedding.
    pub fn loudness(&self) -> WindowLoudness {
        WindowLoudness {
            peak_dbfs: self.window_peak_dbfs,
            mean_dbfs: self.window_mean_dbfs,
            noise_floor_dbfs: self.floor_dbfs,
        }
    }
}

/// A per-window firing observation fed to the sessionizer.
#[derive(Debug, Clone)]
pub struct WindowObservation {
    pub event_type: EventType,
    pub confidence: f32,
    /// Window start time, ms (monotonic within a stream).
    pub timestamp_ms: i64,
    pub energy_peak: bool,
    /// Loudness of this window, when the gate retained the hops behind it.
    pub levels: Option<WindowLevels>,
    /// How contested this window's decision was, when the pipeline measured it.
    pub uncertainty: Option<DecisionUncertainty>,
    /// Backbone embedding of the window (empty when unavailable). The closed
    /// event carries the embedding of its highest-confidence window so a false
    /// positive can later be enrolled as a negative example.
    pub embedding: Vec<f32>,
}

/// A merged, sessionized detection (pre-persistence; the pipeline stamps uuid /
/// occurred_at / model_version onto it).
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedEvent {
    pub event_type: EventType,
    pub start_ms: i64,
    pub end_ms: i64,
    pub duration_ms: i64,
    pub confidence: f32,
    pub burst_count: i64,
    /// Loudest hop anywhere in the event, dBFS. `None` when no window carried
    /// levels.
    pub peak_dbfs: Option<f32>,
    /// Power-domain mean level across the event, dBFS.
    pub mean_dbfs: Option<f32>,
    /// The adaptive noise floor when the event started, dBFS. `peak - floor` is
    /// how loud the sound was relative to the room.
    pub noise_floor_dbfs: Option<f32>,
    /// How contested the decision was in the highest-confidence window.
    pub uncertainty: Option<DecisionUncertainty>,
    /// Embedding of the highest-confidence window in the session (empty when the
    /// backbone produced none). Kept locally only — never uploaded.
    pub embedding: Vec<f32>,
    /// Loudness of the exact window `embedding` came from. The three fields
    /// above aggregate the whole session and may describe other windows.
    pub embedding_loudness: Option<WindowLoudness>,
}

/// What is retained from the highest-confidence window. Always replaced as a
/// unit, so the embedding, its loudness and how contested it was cannot drift
/// onto different windows.
#[derive(Debug, Clone)]
struct BestWindow {
    embedding: Vec<f32>,
    loudness: Option<WindowLoudness>,
    uncertainty: Option<DecisionUncertainty>,
}

impl BestWindow {
    fn of(obs: &WindowObservation) -> Self {
        BestWindow {
            embedding: obs.embedding.clone(),
            loudness: obs.levels.as_ref().map(WindowLevels::loudness),
            uncertainty: obs.uncertainty,
        }
    }
}

#[derive(Debug, Clone)]
struct OpenSession {
    start_ms: i64,
    last_ms: i64,
    max_conf: f32,
    bursts: i64,
    last_peak_ms: Option<i64>,
    best: BestWindow,
    /// Running loudness. Peak is a max; the mean accumulates linear power over
    /// non-overlapping hops; the floor is captured once, at onset.
    peak_dbfs: Option<f32>,
    power_sum: f64,
    mean_hops: u32,
    noise_floor_dbfs: Option<f32>,
}

impl OpenSession {
    fn absorb_levels(&mut self, levels: Option<WindowLevels>) {
        let Some(levels) = levels else {
            return;
        };
        self.peak_dbfs = Some(match self.peak_dbfs {
            Some(current) => current.max(levels.peak_dbfs),
            None => levels.peak_dbfs,
        });
        self.power_sum += levels.power_sum;
        self.mean_hops += levels.mean_hops;
        self.noise_floor_dbfs.get_or_insert(levels.floor_dbfs);
    }

    /// Power-domain mean converted back to dBFS.
    fn mean_dbfs(&self) -> Option<f32> {
        (self.mean_hops > 0).then(|| power_to_dbfs(self.power_sum, self.mean_hops as usize))
    }
}

/// The sessionizer. Feed it window observations in non-decreasing time order;
/// it emits [`DetectedEvent`]s as sessions close, plus any still-open sessions on
/// [`Sessionizer::flush`].
#[derive(Debug, Clone)]
pub struct Sessionizer {
    cfg: SessionConfig,
    open: HashMap<EventType, OpenSession>,
    cooldown_until: HashMap<EventType, i64>,
}

impl Sessionizer {
    pub fn new(cfg: SessionConfig) -> Self {
        Sessionizer {
            cfg,
            open: HashMap::new(),
            cooldown_until: HashMap::new(),
        }
    }

    pub fn with_defaults() -> Self {
        Sessionizer::new(SessionConfig::default())
    }

    fn close(&mut self, et: EventType) -> DetectedEvent {
        let s = self.open.remove(&et).expect("close: session exists");
        let event = DetectedEvent {
            event_type: et,
            start_ms: s.start_ms,
            end_ms: s.last_ms,
            duration_ms: (s.last_ms - s.start_ms) + self.cfg.window_ms,
            confidence: s.max_conf,
            burst_count: s.bursts.max(1),
            peak_dbfs: s.peak_dbfs,
            mean_dbfs: s.mean_dbfs(),
            noise_floor_dbfs: s.noise_floor_dbfs,
            uncertainty: s.best.uncertainty,
            embedding: s.best.embedding,
            embedding_loudness: s.best.loudness,
        };
        self.cooldown_until
            .insert(et, event.end_ms + self.cfg.cooldown(et));
        event
    }

    /// Close the sessions that no window from `now_ms` on can extend. Without it a
    /// session only closes when the next detection arrives, however long that takes.
    pub fn close_stale(&mut self, now_ms: i64) -> Vec<DetectedEvent> {
        let mut out = Vec::new();
        self.flush_stale(now_ms, &mut out);
        out
    }

    /// Keep windows that begin before `until_ms` from opening a session, and
    /// windows of `et` until its usual cooldown after `from_ms` is over.
    pub fn hold(&mut self, et: EventType, from_ms: i64, until_ms: i64) {
        for class in EventType::ALL {
            let mut until = until_ms;
            if class == et {
                until = until.max(from_ms + self.cfg.cooldown(et));
            }
            let current = self.cooldown_until.entry(class).or_insert(until);
            *current = (*current).max(until);
        }
    }

    /// Close any open sessions whose last window is older than `now - merge_gap`.
    fn flush_stale(&mut self, now_ms: i64, out: &mut Vec<DetectedEvent>) {
        let stale: Vec<EventType> = self
            .open
            .iter()
            .filter(|(_, s)| s.last_ms + self.cfg.merge_gap_ms < now_ms)
            .map(|(&et, _)| et)
            .collect();
        for et in stale {
            let ev = self.close(et);
            out.push(ev);
        }
    }

    fn record_peak(session: &mut OpenSession, obs: &WindowObservation, min_gap: i64) {
        if !obs.energy_peak {
            return;
        }
        let distinct = match session.last_peak_ms {
            None => true,
            Some(prev) => obs.timestamp_ms - prev >= min_gap,
        };
        if distinct {
            session.bursts += 1;
            session.last_peak_ms = Some(obs.timestamp_ms);
        }
    }

    /// Feed one observation; returns any events that closed as a result.
    pub fn observe(&mut self, obs: WindowObservation) -> Vec<DetectedEvent> {
        let mut out = Vec::new();
        self.flush_stale(obs.timestamp_ms, &mut out);

        let et = obs.event_type;

        // Respect the per-class cooldown: drop observations that arrive while the
        // class is cooling down and has no currently-open session.
        if !self.open.contains_key(&et) {
            if let Some(&until) = self.cooldown_until.get(&et) {
                if obs.timestamp_ms < until {
                    return out;
                }
            }
        }

        match self.open.get_mut(&et) {
            Some(session) => {
                session.last_ms = obs.timestamp_ms;
                if obs.confidence > session.max_conf {
                    session.max_conf = obs.confidence;
                    session.best = BestWindow::of(&obs);
                }
                Self::record_peak(session, &obs, self.cfg.peak_min_gap_ms);
                session.absorb_levels(obs.levels);
            }
            None => {
                let mut session = OpenSession {
                    start_ms: obs.timestamp_ms,
                    last_ms: obs.timestamp_ms,
                    max_conf: obs.confidence,
                    bursts: 0,
                    last_peak_ms: None,
                    best: BestWindow::of(&obs),
                    peak_dbfs: None,
                    power_sum: 0.0,
                    mean_hops: 0,
                    noise_floor_dbfs: None,
                };
                Self::record_peak(&mut session, &obs, self.cfg.peak_min_gap_ms);
                session.absorb_levels(obs.levels);
                self.open.insert(et, session);
            }
        }
        out
    }

    /// Close all still-open sessions (call at end of stream / gate close).
    pub fn flush(&mut self) -> Vec<DetectedEvent> {
        let ets: Vec<EventType> = self.open.keys().copied().collect();
        ets.into_iter().map(|et| self.close(et)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(et: EventType, t: i64, conf: f32, peak: bool) -> WindowObservation {
        WindowObservation {
            levels: None,
            event_type: et,
            confidence: conf,
            timestamp_ms: t,
            energy_peak: peak,
            uncertainty: None,
            embedding: Vec::new(),
        }
    }

    #[test]
    fn a_session_closes_once_nothing_can_extend_it() {
        let mut s = Sessionizer::with_defaults();
        s.observe(obs(EventType::Cough, 0, 0.4, false));
        assert!(s.close_stale(1_500).is_empty(), "a window now would merge");
        let events = s.close_stale(1_501);
        assert_eq!(events.len(), 1);
        assert!(s.flush().is_empty());
    }

    #[test]
    fn a_hold_covers_every_class_briefly_and_its_own_for_the_cooldown() {
        let mut s = Sessionizer::with_defaults();
        s.hold(EventType::Hawk, 1_000, 1_975);
        for (class, at, held) in [
            (EventType::Cough, 1_500, true),
            (EventType::Cough, 2_000, false),
            (EventType::Hawk, 5_500, true),
            (EventType::Hawk, 6_000, false),
        ] {
            s.observe(obs(class, at, 0.9, false));
            assert_eq!(s.flush().is_empty(), held, "{class:?} at {at}");
        }

        // It never shortens a cooldown already running.
        let mut s = Sessionizer::with_defaults();
        s.hold(EventType::NoseBlow, 0, 975);
        s.hold(EventType::Cough, 1_000, 1_975);
        s.observe(obs(EventType::NoseBlow, 9_500, 0.9, false));
        assert!(s.flush().is_empty());
    }

    #[test]
    fn merges_same_class_windows_within_gap() {
        let mut s = Sessionizer::with_defaults();
        assert!(s.observe(obs(EventType::Cough, 0, 0.4, false)).is_empty());
        assert!(s.observe(obs(EventType::Cough, 500, 0.7, false)).is_empty());
        assert!(s
            .observe(obs(EventType::Cough, 1000, 0.5, false))
            .is_empty());
        let events = s.flush();
        assert_eq!(events.len(), 1);
        let e = &events[0];
        assert_eq!(e.event_type, EventType::Cough);
        assert_eq!(e.start_ms, 0);
        assert_eq!(e.end_ms, 1000);
        assert_eq!(e.duration_ms, 1500); // span 1000 + one window
        assert!((e.confidence - 0.7).abs() < 1e-6);
    }

    #[test]
    fn splits_when_gap_exceeds_merge_window() {
        let mut s = Sessionizer::with_defaults();
        s.observe(obs(EventType::Cough, 0, 0.6, false));
        // 3 s later — beyond both the 1.5 s merge gap and the 2 s cough cooldown.
        let closed = s.observe(obs(EventType::Cough, 3_000, 0.6, false));
        assert_eq!(closed.len(), 1, "first session should have closed");
        let rest = s.flush();
        assert_eq!(rest.len(), 1, "second session closes on flush");
    }

    #[test]
    fn counts_distinct_energy_peaks_as_bursts() {
        let mut s = Sessionizer::with_defaults();
        for t in [0, 200, 400, 600, 800] {
            s.observe(obs(EventType::Cough, t, 0.8, true));
        }
        let events = s.flush();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].burst_count, 5);
    }

    #[test]
    fn merged_peaks_too_close_do_not_overcount() {
        let mut s = Sessionizer::with_defaults();
        // Peaks 50 ms apart (< 150 ms min gap) count as one burst.
        for t in [0, 50, 100] {
            s.observe(obs(EventType::Cough, t, 0.8, true));
        }
        let events = s.flush();
        assert_eq!(events[0].burst_count, 1);
    }

    #[test]
    fn per_class_cooldown_suppresses_regrips() {
        let mut s = Sessionizer::with_defaults();
        // One nose blow, then a re-grip 2 s later. Nose-blow cooldown is 10 s, so
        // the re-grip after the first session closes must be dropped.
        s.observe(obs(EventType::NoseBlow, 0, 0.9, true));
        // Force the first session to close via a stale flush at t=2000.
        let closed = s.observe(obs(EventType::NoseBlow, 2_000, 0.9, true));
        assert_eq!(closed.len(), 1, "first nose blow closed");
        // t=2000 < cooldown_until (0 + 10000) → dropped, nothing open.
        assert!(s.flush().is_empty(), "re-grip within cooldown suppressed");

        // After the cooldown, a new blow is accepted.
        s.observe(obs(EventType::NoseBlow, 11_000, 0.9, true));
        assert_eq!(s.flush().len(), 1);
    }

    #[test]
    fn event_carries_embedding_of_highest_confidence_window() {
        let mut s = Sessionizer::with_defaults();
        let mut low = obs(EventType::Cough, 0, 0.4, false);
        low.embedding = vec![1.0, 0.0];
        let mut high = obs(EventType::Cough, 500, 0.9, false);
        high.embedding = vec![0.0, 1.0];
        let mut later_low = obs(EventType::Cough, 1000, 0.5, false);
        later_low.embedding = vec![0.5, 0.5];
        s.observe(low);
        s.observe(high);
        s.observe(later_low);
        let events = s.flush();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].embedding, vec![0.0, 1.0]);
    }

    fn levels(peak: f32, mean: f32, floor: f32) -> WindowLevels {
        WindowLevels {
            peak_dbfs: peak,
            power_sum: 10f64.powf(peak as f64 / 10.0),
            mean_hops: 1,
            window_peak_dbfs: peak,
            window_mean_dbfs: mean,
            floor_dbfs: floor,
        }
    }

    fn leveled(t: i64, conf: f32, tag: f32, levels: Option<WindowLevels>) -> WindowObservation {
        let mut o = obs(EventType::Cough, t, conf, false);
        o.embedding = vec![tag];
        o.levels = levels;
        o
    }

    /// The retained loudness belongs to the winning window even though quieter
    /// and louder windows surround it; the event-wide fields keep describing
    /// the whole session.
    #[test]
    fn embedding_loudness_comes_from_the_winning_window() {
        let mut s = Sessionizer::with_defaults();
        s.observe(leveled(0, 0.4, 1.0, Some(levels(-40.0, -45.0, -60.0))));
        s.observe(leveled(500, 0.9, 2.0, Some(levels(-20.0, -26.0, -58.0))));
        // Later, much louder, less confident — and an equal-confidence tie,
        // which does not displace the first winner's embedding either.
        s.observe(leveled(1000, 0.5, 3.0, Some(levels(-3.0, -5.0, -50.0))));
        s.observe(leveled(1500, 0.9, 4.0, Some(levels(-2.0, -4.0, -49.0))));
        let event = s.flush().remove(0);

        assert_eq!(event.embedding, vec![2.0]);
        assert_eq!(
            event.embedding_loudness,
            Some(WindowLoudness {
                peak_dbfs: -20.0,
                mean_dbfs: -26.0,
                noise_floor_dbfs: -58.0,
            })
        );
        assert_eq!(event.peak_dbfs, Some(-2.0), "session-wide peak");
        assert_eq!(event.noise_floor_dbfs, Some(-60.0), "onset floor");
    }

    /// A winner without levels reports none, rather than keeping the levels of
    /// the window it displaced.
    #[test]
    fn a_winning_window_without_levels_retains_none() {
        let mut s = Sessionizer::with_defaults();
        s.observe(leveled(0, 0.4, 1.0, Some(levels(-40.0, -45.0, -60.0))));
        s.observe(leveled(500, 0.9, 2.0, None));
        let event = s.flush().remove(0);
        assert_eq!(event.embedding, vec![2.0]);
        assert_eq!(event.embedding_loudness, None);
        assert_eq!(event.peak_dbfs, Some(-40.0));
    }

    #[test]
    fn event_carries_uncertainty_of_highest_confidence_window() {
        use crate::types::{RunnerUpClass, ScoreSource};
        let contested = |margin: f32| {
            Some(DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: Some(RunnerUpClass::Event(EventType::Sniffle)),
                runner_up_score: Some(0.3),
                margin: Some(margin),
            })
        };
        let mut s = Sessionizer::with_defaults();
        for (t, confidence, margin) in [(0, 0.4, 0.1), (500, 0.9, 0.6), (1000, 0.5, 0.2)] {
            let mut window = obs(EventType::Cough, t, confidence, false);
            window.uncertainty = contested(margin);
            s.observe(window);
        }
        let events = s.flush();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].uncertainty, contested(0.6));
    }

    #[test]
    fn interleaved_classes_form_separate_sessions() {
        let mut s = Sessionizer::with_defaults();
        s.observe(obs(EventType::Cough, 0, 0.6, true));
        s.observe(obs(EventType::Sniffle, 500, 0.5, true));
        s.observe(obs(EventType::Cough, 1000, 0.7, true));
        let events = s.flush();
        assert_eq!(events.len(), 2);
        let cough = events
            .iter()
            .find(|e| e.event_type == EventType::Cough)
            .unwrap();
        // The two coughs (0 and 1000, gap 1000 < 1500) merged.
        assert_eq!(cough.start_ms, 0);
        assert_eq!(cough.end_ms, 1000);
        assert!(events.iter().any(|e| e.event_type == EventType::Sniffle));
    }
}
