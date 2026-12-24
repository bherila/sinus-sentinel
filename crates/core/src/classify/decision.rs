//! Stage ④ — decision logic (SPEC §4.1). Per-class calibrated thresholds scaled
//! by a user sensitivity slider; transient classes fire on a single window ≥ θ_c;
//! weak/short classes additionally require a coincident gate energy peak; and a
//! speech guard suppresses everything except very-high-confidence cough when the
//! Speech score dominates the window.

use std::collections::HashMap;

use crate::classify::native::NativeScores;
use crate::types::EventType;

/// Per-window scores fed to the decision engine: a merged view of the native head
/// and the prototype matcher, plus the Speech score and the energy-peak flag.
#[derive(Debug, Clone)]
pub struct WindowScores {
    pub scores: HashMap<EventType, f32>,
    pub speech: f32,
    pub energy_peak: bool,
}

impl WindowScores {
    /// Merge native head scores with prototype-matcher similarities into one view.
    /// If both produce a score for a class, the larger wins.
    pub fn merge(native: &NativeScores, proto: &[(EventType, f32)], energy_peak: bool) -> Self {
        let mut scores: HashMap<EventType, f32> = HashMap::new();
        for et in [
            EventType::Cough,
            EventType::ThroatClearing,
            EventType::Sniffle,
            EventType::Sneeze,
        ] {
            scores.insert(et, native.score_for(et));
        }
        for &(et, sim) in proto {
            let entry = scores.entry(et).or_insert(0.0);
            *entry = entry.max(sim);
        }
        WindowScores {
            scores,
            speech: native.speech,
            energy_peak,
        }
    }
}

/// Decision tuning (SPEC §4.1 ④).
#[derive(Debug, Clone)]
pub struct DecisionConfig {
    /// Per-class base thresholds θ_c.
    pub thresholds: HashMap<EventType, f32>,
    /// Sensitivity in [0,1]; 0.5 is neutral. Higher lowers all thresholds.
    pub sensitivity: f32,
    /// Speech is "dominant" above this score.
    pub speech_dominant: f32,
    /// …and when it exceeds `speech_ratio` × the candidate class score.
    pub speech_ratio: f32,
    /// A cough this confident survives the speech guard.
    pub high_cough: f32,
    /// Per-class enable flags (disabled classes never fire).
    pub enabled: HashMap<EventType, bool>,
}

impl Default for DecisionConfig {
    fn default() -> Self {
        // Placeholder defaults; real θ_c come from `cli calibrate` on the golden
        // corpus (SPEC §4.1 accuracy loop).
        let mut thresholds = HashMap::new();
        thresholds.insert(EventType::Cough, 0.30);
        thresholds.insert(EventType::ThroatClearing, 0.30);
        thresholds.insert(EventType::Sniffle, 0.25);
        thresholds.insert(EventType::Sneeze, 0.30);
        thresholds.insert(EventType::NoseBlow, 0.55);
        thresholds.insert(EventType::Hawk, 0.55);
        thresholds.insert(EventType::SnortSuck, 0.50);
        let enabled = EventType::ALL.into_iter().map(|e| (e, true)).collect();
        DecisionConfig {
            thresholds,
            sensitivity: 0.5,
            speech_dominant: 0.5,
            speech_ratio: 1.5,
            high_cough: 0.8,
            enabled,
        }
    }
}

impl DecisionConfig {
    /// Effective threshold for a class after sensitivity scaling. Sensitivity 0 →
    /// ×1.5 (stricter), 0.5 → ×1.0, 1.0 → ×0.5 (looser).
    pub fn effective_threshold(&self, et: EventType) -> f32 {
        let base = self.thresholds.get(&et).copied().unwrap_or(0.5);
        let factor = (1.5 - self.sensitivity).clamp(0.25, 1.5);
        base * factor
    }

    pub(crate) fn is_enabled(&self, et: EventType) -> bool {
        self.enabled.get(&et).copied().unwrap_or(true)
    }
}

/// A firing decision for one window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowHit {
    pub event_type: EventType,
    pub confidence: f32,
}

/// The stage-④ decision engine.
#[derive(Debug, Clone, Default)]
pub struct DecisionEngine {
    pub config: DecisionConfig,
}

impl DecisionEngine {
    pub fn new(config: DecisionConfig) -> Self {
        DecisionEngine { config }
    }

    /// Decide whether any class fires for this window; returns the highest-scoring
    /// qualifying class, or `None`.
    pub fn decide(&self, w: &WindowScores) -> Option<WindowHit> {
        // An explicit fold rather than `max_by`: on an exact tie the first
        // candidate enumerated wins, and a NaN score never holds the lead.
        self.eligible(w).fold(None, |best, hit| match best {
            Some(b) if b.confidence >= hit.confidence => Some(b),
            _ => Some(hit),
        })
    }

    /// Every class that qualifies for this window on its own merits: enabled, at
    /// or above its effective threshold, with an energy peak if it is weak, and
    /// not suppressed by the speech guard. In no particular order.
    ///
    /// [`decide`](Self::decide) picks from exactly this set, so anything that
    /// ranks these candidates differently still cannot admit a class the
    /// thresholds or guards rejected.
    pub fn eligible<'a>(&'a self, w: &'a WindowScores) -> impl Iterator<Item = WindowHit> + 'a {
        w.scores
            .iter()
            .filter(|&(&et, &score)| self.qualifies(et, score, w))
            .map(|(&event_type, &confidence)| WindowHit {
                event_type,
                confidence,
            })
    }

    fn qualifies(&self, et: EventType, score: f32, w: &WindowScores) -> bool {
        if !self.config.is_enabled(et) {
            return false;
        }
        if score < self.config.effective_threshold(et) {
            return false;
        }
        // Weak/short classes need a coincident energy peak.
        if et.is_weak() && !w.energy_peak {
            return false;
        }
        // Speech guard: when speech dominates and out-scores the candidate,
        // suppress it — except a very-high-confidence cough.
        let speech_dominates = w.speech > self.config.speech_dominant;
        if speech_dominates && w.speech > self.config.speech_ratio * score {
            return et == EventType::Cough && score >= self.config.high_cough;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(pairs: &[(EventType, f32)], speech: f32, peak: bool) -> WindowScores {
        WindowScores {
            scores: pairs.iter().copied().collect(),
            speech,
            energy_peak: peak,
        }
    }

    #[test]
    fn transient_fires_on_single_window() {
        let eng = DecisionEngine::default();
        let w = scores(&[(EventType::Cough, 0.5)], 0.0, false);
        assert_eq!(eng.decide(&w).unwrap().event_type, EventType::Cough);
    }

    #[test]
    fn weak_class_requires_energy_peak() {
        let eng = DecisionEngine::default();
        let no_peak = scores(&[(EventType::Sniffle, 0.5)], 0.0, false);
        assert!(eng.decide(&no_peak).is_none());
        let with_peak = scores(&[(EventType::Sniffle, 0.5)], 0.0, true);
        assert_eq!(
            eng.decide(&with_peak).unwrap().event_type,
            EventType::Sniffle
        );
    }

    #[test]
    fn speech_guard_suppresses_weak_candidates() {
        let eng = DecisionEngine::default();
        // Speech dominant and >1.5× the sniffle score → suppressed.
        let w = scores(&[(EventType::Sniffle, 0.4)], 0.9, true);
        assert!(eng.decide(&w).is_none());
    }

    #[test]
    fn very_high_cough_survives_speech_guard() {
        let eng = DecisionEngine::default();
        let w = scores(&[(EventType::Cough, 0.85)], 0.95, false);
        assert_eq!(eng.decide(&w).unwrap().event_type, EventType::Cough);
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn sensitivity_scales_thresholds() {
        let mut cfg = DecisionConfig::default();
        // A score of 0.2 is below the cough default (0.30) at neutral sensitivity.
        cfg.sensitivity = 0.5;
        let eng = DecisionEngine::new(cfg.clone());
        assert!(eng
            .decide(&scores(&[(EventType::Cough, 0.2)], 0.0, false))
            .is_none());
        // Crank sensitivity up → threshold drops below 0.2 and it fires.
        cfg.sensitivity = 1.0;
        let eng = DecisionEngine::new(cfg);
        assert!(eng
            .decide(&scores(&[(EventType::Cough, 0.2)], 0.0, false))
            .is_some());
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn disabled_class_never_fires() {
        let mut cfg = DecisionConfig::default();
        cfg.enabled.insert(EventType::Cough, false);
        let eng = DecisionEngine::new(cfg);
        assert!(eng
            .decide(&scores(&[(EventType::Cough, 0.9)], 0.0, false))
            .is_none());
    }

    #[test]
    fn picks_highest_scoring_candidate() {
        let eng = DecisionEngine::default();
        let w = scores(
            &[(EventType::Cough, 0.6), (EventType::Sneeze, 0.9)],
            0.0,
            false,
        );
        assert_eq!(eng.decide(&w).unwrap().event_type, EventType::Sneeze);
    }

    /// The decision logic exactly as it was before candidate enumeration was
    /// split out of [`DecisionEngine::decide`]. Kept verbatim as the oracle for
    /// the equivalence sweep below: do not "fix" or simplify it.
    fn decide_before_refactor(config: &DecisionConfig, w: &WindowScores) -> Option<WindowHit> {
        let speech_dominates = w.speech > config.speech_dominant;
        let mut best: Option<WindowHit> = None;

        for (&et, &score) in &w.scores {
            if !config.is_enabled(et) {
                continue;
            }
            let thr = config.effective_threshold(et);
            if score < thr {
                continue;
            }
            if et.is_weak() && !w.energy_peak {
                continue;
            }
            if speech_dominates && w.speech > config.speech_ratio * score {
                let survives = et == EventType::Cough && score >= config.high_cough;
                if !survives {
                    continue;
                }
            }
            let hit = WindowHit {
                event_type: et,
                confidence: score,
            };
            best = match best {
                Some(b) if b.confidence >= hit.confidence => Some(b),
                _ => Some(hit),
            };
        }
        best
    }

    /// Compare by bits, so NaN equals itself and 0.0 differs from -0.0.
    fn bits(hit: Option<WindowHit>) -> Option<(EventType, u32)> {
        hit.map(|h| (h.event_type, h.confidence.to_bits()))
    }

    /// SplitMix64: a deterministic input generator with no extra dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    #[test]
    fn enumerating_candidates_did_not_change_any_decision() {
        let mut rng = Rng(24);
        let (mut fired, mut quiet, mut contested, mut tied) = (0, 0, 0, 0);

        for _ in 0..50_000 {
            let mut config = DecisionConfig {
                sensitivity: [0.0, 0.5, 1.0, rng.unit()][rng.below(4)],
                ..Default::default()
            };
            for et in EventType::ALL {
                match rng.below(12) {
                    0 => {
                        config.enabled.insert(et, false);
                    }
                    1 => {
                        config.enabled.remove(&et);
                    }
                    2 => {
                        config.thresholds.remove(&et);
                    }
                    3 => {
                        config.thresholds.insert(et, rng.unit());
                    }
                    _ => {}
                }
            }

            // Mix ordinary scores with the values comparisons get wrong: exact
            // thresholds, the guard constants, ties and non-finite numbers.
            let shared = rng.unit();
            let mut map = HashMap::new();
            for et in EventType::ALL {
                let score = match rng.below(16) {
                    0 => continue,
                    1 => config.effective_threshold(et),
                    2 => config.high_cough,
                    3 | 4 => shared,
                    5 => 0.0,
                    6 if rng.below(8) == 0 => f32::NAN,
                    7 if rng.below(8) == 0 => f32::INFINITY,
                    _ => rng.unit(),
                };
                map.insert(et, score);
            }
            let speech = match rng.below(6) {
                0 => 0.0,
                1 => config.speech_dominant,
                2 => config.speech_ratio * shared,
                _ => rng.unit(),
            };
            let w = WindowScores {
                scores: map,
                speech,
                energy_peak: rng.below(3) > 0,
            };

            // The same map instance on both sides, so exact ties (which follow
            // the map's iteration order) are comparable too.
            let expected = decide_before_refactor(&config, &w);
            let engine = DecisionEngine::new(config);
            assert_eq!(bits(engine.decide(&w)), bits(expected), "{w:?}");

            let eligible: Vec<WindowHit> = engine.eligible(&w).collect();
            assert_eq!(eligible.is_empty(), expected.is_none(), "{w:?}");
            // A class is enumerated exactly when the old logic would have fired
            // it had it been the only class in the window.
            for (&et, &score) in &w.scores {
                let alone = WindowScores {
                    scores: HashMap::from([(et, score)]),
                    ..w.clone()
                };
                let fires_alone = decide_before_refactor(&engine.config, &alone).is_some();
                let enumerated = eligible.iter().any(|hit| hit.event_type == et);
                assert_eq!(enumerated, fires_alone, "{et:?} in {w:?}");
            }

            match expected {
                Some(_) => fired += 1,
                None => quiet += 1,
            }
            contested += usize::from(eligible.len() > 1);
            tied += usize::from(expected.is_some_and(|best| {
                eligible
                    .iter()
                    .filter(|hit| hit.confidence == best.confidence)
                    .count()
                    > 1
            }));
        }

        // The sweep is only evidence if it reached each interesting case often.
        for (case, count) in [
            ("fired", fired),
            ("quiet", quiet),
            ("contested", contested),
            ("tied", tied),
        ] {
            assert!(count > 1_000, "only {count} {case} windows");
        }
    }

    #[test]
    fn enumerates_every_qualifying_class_and_no_others() {
        let eng = DecisionEngine::default();
        let w = scores(
            &[
                (EventType::Cough, 0.6),
                (EventType::Sneeze, 0.9),
                (EventType::ThroatClearing, 0.29), // below its threshold
                (EventType::Sniffle, 0.7),         // weak, and there is no peak
            ],
            0.0,
            false,
        );
        let mut classes: Vec<&str> = eng.eligible(&w).map(|h| h.event_type.as_str()).collect();
        classes.sort_unstable();
        assert_eq!(classes, ["cough", "sneeze"]);
    }
}
