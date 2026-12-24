//! Stage ⑤ — sessionizer (SPEC §4.1). Analysis windows overlap, so one sound
//! fires several of them, not always under the same label. Windows that share
//! audio are first settled into one label per sound; then same-class sounds with
//! gaps under 1.5 s merge into one event: `duration_ms` is the merged span,
//! `confidence` is the max window score, and `burst_count` is the number of
//! distinct energy peaks inside the span (a 5-cough fit is one event, burst 5).
//! Per-class cooldowns after an event closes suppress re-grips (e.g. 10 s for
//! `nose_blow`, 2 s for `cough`).

use std::collections::HashMap;

use crate::pipeline::WINDOW_MS;
use crate::types::{DecisionUncertainty, EventType, WindowLoudness};

/// Sessionizer tuning (SPEC §4.1 ⑤).
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Same-class windows closer than this merge (SPEC: 1.5 s).
    pub merge_gap_ms: i64,
    /// Nominal window length added to a single-window span so a lone detection
    /// has a sensible duration (the 0.5 s patch hop).
    pub window_ms: i64,
    /// Audio behind one window. Windows starting closer together than this share
    /// some of it, and so may be hearing the same sound.
    pub window_audio_ms: i64,
    /// Longest unbroken stretch of overlapping windows settled at once. Bounds
    /// what is held back while something sounds continuously; labels either side
    /// of the cut are not weighed against each other.
    pub max_pending_ms: i64,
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
            window_audio_ms: WINDOW_MS,
            max_pending_ms: 30_000,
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
    /// event carries the embedding of the highest-confidence window that fired
    /// its class, so a false positive can later be enrolled as a negative example.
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
    /// How contested the decision was in the window `confidence` came from.
    pub uncertainty: Option<DecisionUncertainty>,
    /// Embedding of the window `confidence` came from, which fired `event_type`
    /// itself (empty when the backbone produced none). Kept locally only — never
    /// uploaded.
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
    confidence: f32,
    embedding: Vec<f32>,
    loudness: Option<WindowLoudness>,
    uncertainty: Option<DecisionUncertainty>,
}

impl BestWindow {
    fn of(obs: &WindowObservation) -> Self {
        BestWindow {
            confidence: obs.confidence,
            embedding: obs.embedding.clone(),
            loudness: obs.levels.as_ref().map(WindowLevels::loudness),
            uncertainty: obs.uncertainty,
        }
    }
}

/// One sound under one label: consecutive windows, at least one of which fired
/// that label. The others fired something else over the same audio. They count
/// toward the sound's span, bursts and level, but never supply its confidence or
/// anything retained in [`BestWindow`].
struct Sound {
    label: EventType,
    windows: Vec<WindowObservation>,
}

impl Sound {
    /// Settle a run of windows, each sharing audio with the next, into sounds in
    /// time order.
    ///
    /// The label with the highest summed confidence takes the windows that fired
    /// it and every window sharing audio with one of those. Whatever is left was
    /// heard clear of the winner, so it is settled again the same way: a sniff
    /// right after a cough stays an event of its own even though the windows
    /// between them form an unbroken run.
    ///
    /// Confidences are summed as they are, although a native score and a
    /// similarity to taught examples are different scales. Which of the two wins
    /// *within* a window is decided in stage ④. Across windows, letting any
    /// personalized match win outright took more sounds from their right label
    /// than it gave: the quiet tail of a cough resembles a taught sniff.
    fn settle(run: Vec<WindowObservation>, window_audio_ms: i64, out: &mut Vec<Sound>) {
        let Some(label) = heaviest_label(&run) else {
            return;
        };
        let won: Vec<i64> = run
            .iter()
            .filter(|w| w.event_type == label)
            .map(|w| w.timestamp_ms)
            .collect();
        let taken = |w: &WindowObservation| {
            won.iter()
                .any(|t| (w.timestamp_ms - t).abs() < window_audio_ms)
        };

        let mut windows = run.into_iter().peekable();
        while let Some(first) = windows.next() {
            let is_taken = taken(&first);
            let mut stretch = vec![first];
            while let Some(next) = windows.next_if(|w| taken(w) == is_taken) {
                stretch.push(next);
            }
            if is_taken {
                out.push(Sound {
                    label,
                    windows: stretch,
                });
            } else {
                Sound::settle(stretch, window_audio_ms, out);
            }
        }
    }
}

/// The label with the highest summed confidence; the first heard wins a tie.
fn heaviest_label(windows: &[WindowObservation]) -> Option<EventType> {
    let mut sums: Vec<(EventType, f32)> = Vec::new();
    for w in windows {
        match sums.iter_mut().find(|(label, _)| *label == w.event_type) {
            Some((_, sum)) => *sum += w.confidence,
            None => sums.push((w.event_type, w.confidence)),
        }
    }
    sums.into_iter()
        .reduce(|best, next| if next.1 > best.1 { next } else { best })
        .map(|(label, _)| label)
}

#[derive(Debug, Clone)]
struct OpenSession {
    start_ms: i64,
    last_ms: i64,
    bursts: i64,
    last_peak_ms: Option<i64>,
    best: Option<BestWindow>,
    /// Running loudness. Peak is a max; the mean accumulates linear power over
    /// non-overlapping hops; the floor is captured once, at onset.
    peak_dbfs: Option<f32>,
    power_sum: f64,
    mean_hops: u32,
    noise_floor_dbfs: Option<f32>,
}

impl OpenSession {
    fn starting_at(start_ms: i64) -> Self {
        OpenSession {
            start_ms,
            last_ms: start_ms,
            bursts: 0,
            last_peak_ms: None,
            best: None,
            peak_dbfs: None,
            power_sum: 0.0,
            mean_hops: 0,
            noise_floor_dbfs: None,
        }
    }

    fn absorb(&mut self, obs: &WindowObservation, label: EventType, peak_min_gap_ms: i64) {
        self.last_ms = obs.timestamp_ms;
        let improves = match &self.best {
            Some(best) => obs.confidence > best.confidence,
            None => true,
        };
        if obs.event_type == label && improves {
            self.best = Some(BestWindow::of(obs));
        }
        self.record_peak(obs, peak_min_gap_ms);
        self.absorb_levels(obs.levels);
    }

    fn record_peak(&mut self, obs: &WindowObservation, min_gap: i64) {
        if !obs.energy_peak {
            return;
        }
        let distinct = match self.last_peak_ms {
            None => true,
            Some(prev) => obs.timestamp_ms - prev >= min_gap,
        };
        if distinct {
            self.bursts += 1;
            self.last_peak_ms = Some(obs.timestamp_ms);
        }
    }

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
    /// The latest run of windows, each sharing audio with the next. What it is
    /// called is settled only once the run has ended.
    pending: Vec<WindowObservation>,
    open: HashMap<EventType, OpenSession>,
    cooldown_until: HashMap<EventType, i64>,
    /// Windows beginning before this hear a sound already accounted for.
    held_until: i64,
}

impl Sessionizer {
    pub fn new(cfg: SessionConfig) -> Self {
        Sessionizer {
            cfg,
            pending: Vec::new(),
            open: HashMap::new(),
            cooldown_until: HashMap::new(),
            held_until: i64::MIN,
        }
    }

    pub fn with_defaults() -> Self {
        Sessionizer::new(SessionConfig::default())
    }

    fn close(&mut self, et: EventType) -> DetectedEvent {
        let s = self.open.remove(&et).expect("close: session exists");
        let mean_dbfs = s.mean_dbfs();
        let best = s.best.expect("close: a window fired the session's label");
        let event = DetectedEvent {
            event_type: et,
            start_ms: s.start_ms,
            end_ms: s.last_ms,
            duration_ms: (s.last_ms - s.start_ms) + self.cfg.window_ms,
            confidence: best.confidence,
            burst_count: s.bursts.max(1),
            peak_dbfs: s.peak_dbfs,
            mean_dbfs,
            noise_floor_dbfs: s.noise_floor_dbfs,
            uncertainty: best.uncertainty,
            embedding: best.embedding,
            embedding_loudness: best.loudness,
        };
        self.cooldown_until
            .insert(et, event.end_ms + self.cfg.cooldown(et));
        event
    }

    /// Close every open session `ready` selects, in the order they ended: the
    /// order they come out in if [`close_stale`](Self::close_stale) is called
    /// often enough to close them one at a time.
    fn close_where(&mut self, ready: impl Fn(&OpenSession) -> bool, out: &mut Vec<DetectedEvent>) {
        let mut closing: Vec<(i64, i64, EventType)> = self
            .open
            .iter()
            .filter(|(_, s)| ready(s))
            .map(|(&et, s)| (s.last_ms, s.start_ms, et))
            .collect();
        closing.sort_by_key(|&(last_ms, start_ms, et)| (last_ms, start_ms, et.as_str()));
        for (_, _, et) in closing {
            let event = self.close(et);
            out.push(event);
        }
    }

    /// Close the sessions that a sound starting at `start_ms` is too late to join.
    fn close_before(&mut self, start_ms: i64, out: &mut Vec<DetectedEvent>) {
        let merge_gap_ms = self.cfg.merge_gap_ms;
        self.close_where(|s| s.last_ms + merge_gap_ms < start_ms, out);
    }

    /// Close the sessions that no window from `now_ms` on can extend. Without it a
    /// session only closes when the next detection arrives, however long that takes.
    ///
    /// While a run of windows can still grow, nothing closes: what the run is
    /// called, and so which session it extends, is not known yet.
    pub fn close_stale(&mut self, now_ms: i64) -> Vec<DetectedEvent> {
        let mut out = Vec::new();
        if let Some(last) = self.pending.last() {
            if now_ms - last.timestamp_ms < self.cfg.window_audio_ms {
                return out;
            }
            self.settle_pending(&mut out);
        }
        self.close_before(now_ms, &mut out);
        out
    }

    /// Ignore windows that begin before `until_ms`, whatever they fire, and sounds
    /// of `et` until its usual cooldown after `from_ms` is over.
    pub fn hold(&mut self, et: EventType, from_ms: i64, until_ms: i64) {
        self.held_until = self.held_until.max(until_ms);
        let until = from_ms + self.cfg.cooldown(et);
        let current = self.cooldown_until.entry(et).or_insert(until);
        *current = (*current).max(until);
    }

    /// Settle the pending run and add its sounds to their sessions. Whether the
    /// last of them joined one, rather than being dropped by a cooldown.
    fn settle_pending(&mut self, out: &mut Vec<DetectedEvent>) -> bool {
        let mut logged = false;
        let mut sounds = Vec::new();
        Sound::settle(
            std::mem::take(&mut self.pending),
            self.cfg.window_audio_ms,
            &mut sounds,
        );
        for Sound { label, windows } in sounds {
            let start_ms = windows[0].timestamp_ms;
            self.close_before(start_ms, out);

            // A sound that starts while its class is cooling down is dropped
            // whole. Its tail must not fire when the cooldown runs out halfway,
            // nor under the labels it was settled against.
            let cooling = self
                .cooldown_until
                .get(&label)
                .is_some_and(|&until| start_ms < until);
            logged = !cooling || self.open.contains_key(&label);
            if !logged {
                continue;
            }
            let session = self
                .open
                .entry(label)
                .or_insert_with(|| OpenSession::starting_at(start_ms));
            for window in &windows {
                session.absorb(window, label, self.cfg.peak_min_gap_ms);
            }
        }
        logged
    }

    /// Feed one observation; returns any events that closed as a result.
    pub fn observe(&mut self, obs: WindowObservation) -> Vec<DetectedEvent> {
        let mut out = self.close_stale(obs.timestamp_ms);
        if obs.timestamp_ms < self.held_until {
            return out;
        }
        if let Some(first) = self.pending.first() {
            if obs.timestamp_ms - first.timestamp_ms >= self.cfg.max_pending_ms {
                self.settle_pending(&mut out);
            }
        }
        self.pending.push(obs);
        out
    }

    /// Close all still-open sessions (call at end of stream / gate close). If the
    /// stream goes on, windows that share audio with the last one are ignored:
    /// their sound has just been logged.
    pub fn flush(&mut self) -> Vec<DetectedEvent> {
        let mut out = Vec::new();
        let last_ms = self.pending.last().map(|w| w.timestamp_ms);
        let logged = self.settle_pending(&mut out);
        if let Some(last_ms) = last_ms.filter(|_| logged) {
            let heard_until = last_ms + self.cfg.window_audio_ms;
            self.held_until = self.held_until.max(heard_until);
        }
        self.close_where(|_| true, &mut out);
        out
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

    /// The events that windows of `(class, start, confidence)` become, each with
    /// a peak, a level and an embedding naming its start. The pipeline also tells
    /// the sessionizer the time at every window, fired or not, which may only
    /// change how early an event comes out.
    fn replay(windows: &[(EventType, i64, f32)]) -> Vec<DetectedEvent> {
        let run = |clock: bool| {
            let mut s = Sessionizer::with_defaults();
            let mut events = Vec::new();
            let mut now = 0;
            for &(et, t, confidence) in windows {
                while clock && now <= t {
                    events.extend(s.close_stale(now));
                    now += 500;
                }
                let mut window = obs(et, t, confidence, true);
                window.embedding = vec![t as f32];
                window.levels = Some(levels(-20.0 - t as f32 / 1000.0, -30.0, -60.0));
                events.extend(s.observe(window));
            }
            events.extend(s.flush());
            events
        };
        let events = run(false);
        assert_eq!(run(true), events, "{windows:?}");
        events
    }

    fn spans(events: &[DetectedEvent]) -> Vec<(EventType, i64, i64)> {
        events
            .iter()
            .map(|e| (e.event_type, e.start_ms, e.end_ms))
            .collect()
    }

    use EventType::{Cough, Hawk, Sneeze, Sniffle, ThroatClearing};

    /// One sound whose windows disagree is one event, whichever comes first.
    #[test]
    fn overlapping_windows_with_different_labels_are_one_event() {
        for windows in [
            [(Cough, 0, 0.6), (Sneeze, 500, 0.5), (Cough, 1000, 0.7)],
            [(Sneeze, 0, 0.5), (Cough, 500, 0.6), (Cough, 1000, 0.7)],
            [(Cough, 0, 0.6), (Cough, 500, 0.7), (Sneeze, 1000, 0.9)],
        ] {
            assert_eq!(spans(&replay(&windows)), [(Cough, 0, 1000)], "{windows:?}");
        }
    }

    /// Two windows that agree outweigh a stronger one that does not.
    #[test]
    fn the_label_with_the_most_confidence_in_total_wins() {
        let events = replay(&[(Cough, 0, 0.4), (Sneeze, 500, 0.7), (Cough, 1000, 0.4)]);
        assert_eq!(spans(&events), [(Cough, 0, 1000)]);
        let events = replay(&[(Cough, 0, 0.3), (Sneeze, 500, 0.7), (Cough, 1000, 0.3)]);
        assert_eq!(spans(&events), [(Sneeze, 0, 1000)]);
        // On a tie, the first heard.
        let events = replay(&[(Sneeze, 0, 0.5), (Cough, 500, 0.5)]);
        assert_eq!(spans(&events), [(Sneeze, 0, 500)]);
    }

    /// The outvoted window counts toward span, bursts and level, but confidence
    /// and everything retained for training come from a window that fired the
    /// event's class, even though the outvoted one was surer and came first.
    #[test]
    fn retained_metadata_never_comes_from_an_outvoted_window() {
        use crate::types::ScoreSource;
        let mut s = Sessionizer::with_defaults();
        for (et, t, confidence) in [(Sneeze, 0, 0.7), (Cough, 500, 0.4), (Cough, 1000, 0.45)] {
            let mut window = obs(et, t, confidence, true);
            window.embedding = vec![t as f32];
            window.levels = Some(levels(-20.0 - t as f32 / 100.0, -40.0, -60.0));
            window.uncertainty = Some(DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: None,
                runner_up_score: None,
                margin: Some(t as f32),
            });
            s.observe(window);
        }
        let event = s.flush().remove(0);

        assert_eq!(event.event_type, Cough);
        assert_eq!(event.confidence, 0.45);
        assert_eq!(event.embedding, [1000.0]);
        assert_eq!(event.embedding_loudness.unwrap().peak_dbfs, -30.0);
        assert_eq!(event.uncertainty.unwrap().margin, Some(1000.0));

        assert_eq!((event.start_ms, event.duration_ms), (0, 1500));
        assert_eq!(event.burst_count, 3);
        assert_eq!(event.peak_dbfs, Some(-20.0));
        let mean = (0.01 + 10f64.powf(-2.5) + 0.001) / 3.0;
        assert!((event.mean_dbfs.unwrap() as f64 - 10.0 * mean.log10()).abs() < 1e-4);
    }

    /// The boundary is shared audio: 0.975 s windows 0.5 s apart overlap, 1 s
    /// apart they do not.
    #[test]
    fn windows_that_share_no_audio_are_separate_sounds() {
        let audio_ms = SessionConfig::default().window_audio_ms;
        assert_eq!(audio_ms, 975);
        let apart = |ms| replay(&[(Cough, 0, 0.6), (Sniffle, ms, 0.5)]).len();
        assert_eq!(apart(audio_ms - 1), 1);
        assert_eq!(apart(audio_ms), 2);
        assert_eq!(apart(1000), 2);
    }

    /// A cough and then a sniff 1.2 s later fire an unbroken run of windows. The
    /// sniff's last window shares no audio with the cough's, so both are kept,
    /// and the windows between go to the stronger sound.
    #[test]
    fn different_sounds_close_together_stay_separate() {
        let events = replay(&[
            (Cough, 0, 0.8),
            (Cough, 500, 0.7),
            (Sniffle, 1000, 0.5),
            (Sniffle, 1500, 0.4),
        ]);
        assert_eq!(spans(&events), [(Cough, 0, 1000), (Sniffle, 1500, 1500)]);
        assert_eq!(events[1].confidence, 0.4);
        // Each window counts toward exactly one event.
        assert_eq!(events[0].burst_count + events[1].burst_count, 4);
    }

    /// Settling holds windows back, which must not split or close a session the
    /// held-back run goes on to extend.
    #[test]
    fn a_session_survives_while_a_run_that_extends_it_is_pending() {
        let run: Vec<_> = (2..8).map(|i| (Cough, i * 500, 0.5)).collect();
        let mut windows = vec![(Cough, 0, 0.6)];
        windows.extend(&run);
        assert_eq!(spans(&replay(&windows)), [(Cough, 0, 3500)]);
        // The same when the run opens under another label.
        windows[1].0 = Sneeze;
        assert_eq!(spans(&replay(&windows)), [(Cough, 0, 3500)]);
    }

    /// A sound dropped by its class's cooldown is dropped whole: not logged under
    /// the label it outvoted, nor again when the cooldown runs out halfway.
    #[test]
    fn a_cooling_sound_does_not_fire_again_under_any_label() {
        // Closes at 0, so hawk cools down until 5000.
        let regrip = [
            (Hawk, 0, 0.8),
            (Hawk, 4000, 0.8),
            (ThroatClearing, 4500, 0.4),
            (Hawk, 5000, 0.8),
            (Hawk, 5500, 0.8),
        ];
        assert_eq!(spans(&replay(&regrip)), [(Hawk, 0, 0)]);
        // One that starts after it is a new event.
        let mut later = regrip;
        later[1..].iter_mut().for_each(|w| w.1 += 1000);
        assert_eq!(spans(&replay(&later)), [(Hawk, 0, 0), (Hawk, 5000, 6500)]);
    }

    /// Something that never stops sounding is settled in bounded pieces, and is
    /// still one event.
    #[test]
    fn a_continuous_sound_is_settled_in_bounded_pieces() {
        let mut s = Sessionizer::with_defaults();
        let mut closed = Vec::new();
        for i in 0..1_000 {
            closed.extend(s.observe(obs(Cough, i * 500, 0.5, false)));
            assert!(s.pending.len() <= 60);
        }
        closed.extend(s.flush());
        assert_eq!(spans(&closed), [(Cough, 0, 499_500)]);
    }

    /// Sessions that close together come out in the order they ended, not in the
    /// order of a hash map.
    #[test]
    fn simultaneous_closes_come_out_in_time_order() {
        let windows = [
            (Sniffle, 0, 0.5),
            (ThroatClearing, 1000, 0.5),
            (Cough, 2000, 0.5),
            (Sneeze, 3000, 0.5),
        ];
        let cfg = SessionConfig {
            merge_gap_ms: 10_000,
            ..Default::default()
        };
        // A fresh map each time hashes in its own order.
        for _ in 0..32 {
            let mut s = Sessionizer::new(cfg.clone());
            for (et, t, confidence) in windows {
                assert!(s.observe(obs(et, t, confidence, true)).is_empty());
            }
            let mut stale = s.clone();
            let expected = windows.map(|(et, t, _)| (et, t, t));
            assert_eq!(spans(&s.flush()), expected);
            assert_eq!(
                spans(&stale.observe(obs(Hawk, 60_000, 0.5, true))),
                expected
            );
        }
    }

    /// The clock closes a cough's session while a run that began under another
    /// label is still pending. The two overlap in time but not in audio, and the
    /// run's own windows of both classes are still one event.
    #[test]
    fn one_class_closing_early_does_not_split_an_overlapping_run() {
        let mut s = Sessionizer::with_defaults();
        s.observe(obs(Cough, 0, 0.9, true));
        // No window at 500: the next one starts a run of its own.
        for (et, t) in [
            (Sneeze, 1000),
            (Cough, 1500),
            (Sneeze, 2000),
            (Sneeze, 2500),
        ] {
            assert!(
                s.close_stale(t).is_empty(),
                "the run may yet extend the cough"
            );
            assert!(s.observe(obs(et, t, 0.5, true)).is_empty());
        }
        assert!(s.close_stale(3000).is_empty(), "shares audio with 2500");
        // Settled: the sneeze took the run, so the cough ended at 0.
        assert_eq!(spans(&s.close_stale(3500)), [(Cough, 0, 0)]);
        assert!(s.close_stale(4000).is_empty());
        assert_eq!(spans(&s.close_stale(4500)), [(Sneeze, 1000, 2500)]);
        assert!(s.flush().is_empty());
    }

    /// However labels, gaps and scores fall, telling the sessionizer the time
    /// changes no event, no window is counted twice, and no two events rest on
    /// windows that share audio.
    #[test]
    fn the_clock_never_changes_what_is_logged() {
        let mut state = 7u64;
        let mut below = |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % n
        };
        let mut several = 0;
        for _ in 0..2_000 {
            let mut windows = Vec::new();
            for i in 0..24 {
                if below(3) > 0 {
                    let class = [Cough, Sneeze, Sniffle, Hawk][below(4) as usize];
                    windows.push((class, i * 500, 0.3 + below(60) as f32 / 100.0));
                }
            }
            let events = replay(&windows);
            several += usize::from(events.len() > 2);
            let bursts: i64 = events.iter().map(|e| e.burst_count).sum();
            assert!(bursts <= windows.len() as i64);
            for (i, a) in events.iter().enumerate() {
                let retained = (a.event_type, a.embedding[0] as i64, a.confidence);
                assert!(windows.contains(&retained), "{a:?}");
                for b in &events[i + 1..] {
                    let apart = (a.embedding[0] - b.embedding[0]).abs();
                    assert!(apart >= 975.0, "{a:?} and {b:?}");
                }
            }
        }
        assert!(several > 500, "{several}");
    }

    /// Closing early, as looking for a missed sound does, must not let the rest
    /// of the sound become a second event under either label.
    #[test]
    fn a_sound_cut_short_by_a_flush_is_not_logged_again() {
        let mut s = Sessionizer::with_defaults();
        s.observe(obs(Sneeze, 0, 0.3, true));
        s.observe(obs(Cough, 500, 0.8, true));
        assert_eq!(spans(&s.flush()), [(Cough, 0, 500)], "spans both windows");
        s.observe(obs(Sneeze, 1000, 0.7, true));
        assert!(s.flush().is_empty(), "the same sound's tail");
        // What shares no audio with it is heard again.
        s.observe(obs(Sneeze, 1500, 0.7, true));
        assert_eq!(spans(&s.flush()), [(Sneeze, 1500, 1500)]);
    }

    /// A hold only ignores the windows it covers. A new sound that begins before
    /// they end is logged from where it is clear of them.
    #[test]
    fn a_hold_does_not_swallow_the_sound_after_it() {
        let mut s = Sessionizer::with_defaults();
        s.hold(Hawk, 1000, 1975);
        for t in [1500, 2000, 2500] {
            s.observe(obs(Cough, t, 0.9, true));
        }
        assert_eq!(spans(&s.flush()), [(Cough, 2000, 2500)]);
    }

    /// Different classes far enough apart to share no audio still interleave.
    #[test]
    fn interleaved_classes_form_separate_sessions() {
        let events = replay(&[(Cough, 0, 0.6), (Sniffle, 1000, 0.5), (Cough, 1500, 0.6)]);
        assert_eq!(
            spans(&events),
            [(Cough, 0, 1500)],
            "overlaps the second cough"
        );
        let mut s = Sessionizer::new(SessionConfig {
            merge_gap_ms: 2_000,
            ..Default::default()
        });
        for (et, t) in [(Cough, 0), (Sniffle, 1000), (Cough, 2000)] {
            s.observe(obs(et, t, 0.6, true));
        }
        let events = s.flush();
        assert_eq!(spans(&events), [(Sniffle, 1000, 1000), (Cough, 0, 2000)]);
    }
}
