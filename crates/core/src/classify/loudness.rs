//! Relative-loudness ranking (SPEC §4.1 ④). **Disabled by default.**
//!
//! How loud a sound is relative to the room can separate classes the backbone
//! confuses, so a class's learned loudness may *reorder candidates that already
//! qualified*. It has no other power:
//!
//! - it never sees a class the thresholds, guards or vetoes rejected, so it
//!   cannot create an event or rescue an ineligible class;
//! - it never drops the event either: with a winner in, a winner comes out;
//! - it leaves the winner alone unless another candidate is within
//!   [`LoudnessConfig::max_base_margin`] of it, and then the bounded adjustment
//!   still has to overcome the gap.
//!
//! Loudness always means peak level *over the adaptive noise floor*, in dB. Raw
//! dBFS depends on microphone gain, and even the relative figure depends on the
//! device, so profiles are built from the current device's examples only.

use crate::classify::decision::WindowHit;
use crate::classify::proto::MIN_POSITIVE_EXAMPLES;
use crate::types::EventType;

/// Tuning for the loudness ranker. The values are starting points to calibrate
/// against a real-world corpus, not measured optima.
#[derive(Debug, Clone, PartialEq)]
pub struct LoudnessConfig {
    /// Master switch. Off, the pipeline's decisions are exactly those of the
    /// thresholds, guards and prototypes.
    pub enabled: bool,
    /// Only candidates whose base score is within this of the winner's compete.
    pub max_base_margin: f32,
    /// Examples a class needs before its profile counts. Raising it demands more
    /// evidence; [`LoudnessProfiles`] never holds one built from fewer than
    /// [`MIN_POSITIVE_EXAMPLES`], so lowering it below that has no effect.
    pub min_samples: usize,
    /// Scales a median absolute deviation to a standard deviation.
    pub mad_to_sigma: f32,
    /// Floor on a class's spread, so a few near-identical takes do not make the
    /// profile implausibly strict.
    pub min_scale_db: f32,
    /// Cap on the normalized distance from the class's median.
    pub max_z: f32,
    /// Adjustment per unit of compatibility above or below neutral.
    pub weight: f32,
    /// Compatibility that earns no adjustment, as for a class with no profile.
    pub neutral_compatibility: f32,
}

impl Default for LoudnessConfig {
    fn default() -> Self {
        LoudnessConfig {
            enabled: false,
            max_base_margin: 0.15,
            min_samples: MIN_POSITIVE_EXAMPLES,
            mad_to_sigma: 1.4826,
            min_scale_db: 4.0,
            max_z: 3.0,
            weight: 0.06,
            neutral_compatibility: 0.5,
        }
    }
}

impl LoudnessConfig {
    /// How typical `peak_snr_db` is of `profile`: 1 at its median, falling
    /// toward 0 with distance.
    fn compatibility(&self, profile: &LoudnessProfile, peak_snr_db: f32) -> f32 {
        let scale = (self.mad_to_sigma * profile.mad_peak_snr_db).max(self.min_scale_db);
        let z = ((peak_snr_db - profile.median_peak_snr_db).abs() / scale).min(self.max_z);
        (-0.5 * z * z).exp()
    }
}

/// The loudness of one enrolled example, as recorded.
#[derive(Debug, Clone, PartialEq)]
pub struct LoudnessSample {
    pub class: EventType,
    /// Peak over the noise floor, dB. `None` when it was not measured.
    pub peak_snr_db: Option<f32>,
    /// Install that captured the example. `None` when unknown.
    pub capture_device_id: Option<String>,
    pub is_negative: bool,
}

/// How loud one class usually is on this device. Median and median absolute
/// deviation, so one stray take does not move it far.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessProfile {
    pub examples: usize,
    pub median_peak_snr_db: f32,
    pub mad_peak_snr_db: f32,
}

/// The profiles learned on the current device, at most one per class.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoudnessProfiles(Vec<(EventType, LoudnessProfile)>);

impl LoudnessProfiles {
    /// Build from positive examples captured on `current_device_id`. Examples
    /// from other devices or of unknown origin, and those with no usable level,
    /// are ignored; a class left with fewer than [`MIN_POSITIVE_EXAMPLES`] gets
    /// no profile.
    pub fn from_samples(samples: &[LoudnessSample], current_device_id: &str) -> Self {
        LoudnessProfiles(
            EventType::ALL
                .into_iter()
                .filter_map(|class| {
                    let levels: Vec<f32> = samples
                        .iter()
                        .filter(|s| s.class == class && !s.is_negative)
                        .filter(|s| s.capture_device_id.as_deref() == Some(current_device_id))
                        .filter_map(|s| s.peak_snr_db)
                        .filter(|db| db.is_finite())
                        .collect();
                    if levels.len() < MIN_POSITIVE_EXAMPLES {
                        return None;
                    }
                    let examples = levels.len();
                    let median_peak_snr_db = median(levels.clone());
                    let mad_peak_snr_db = median(
                        levels
                            .into_iter()
                            .map(|db| (db - median_peak_snr_db).abs())
                            .collect(),
                    );
                    Some((
                        class,
                        LoudnessProfile {
                            examples,
                            median_peak_snr_db,
                            mad_peak_snr_db,
                        },
                    ))
                })
                .collect(),
        )
    }

    pub fn get(&self, class: EventType) -> Option<&LoudnessProfile> {
        self.0.iter().find(|(c, _)| *c == class).map(|(_, p)| p)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Median of a non-empty list.
fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

/// Which scale a window's candidates were scored on. A personalized match
/// outranks the native head, so the two are never ranked against each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateSource {
    Native,
    Personalized,
}

impl CandidateSource {
    pub fn as_str(self) -> &'static str {
        match self {
            CandidateSource::Native => "native",
            CandidateSource::Personalized => "personalized",
        }
    }
}

/// One eligible candidate, as the ranker saw it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankedCandidate {
    pub event_type: EventType,
    /// The score it qualified with.
    pub base_score: f32,
    /// How well the window's loudness fits the class, 0 to 1. `None` when the
    /// class has no profile or the window has no level. Reported even when it
    /// was not allowed to count.
    pub compatibility: Option<f32>,
    /// What loudness actually added to the score; 0 when it had no say.
    pub adjustment: f32,
}

impl RankedCandidate {
    pub fn final_score(&self) -> f32 {
        self.base_score + self.adjustment
    }
}

/// The audit record of one ranking: enough to say what the decision was without
/// loudness, what it is with it, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct LoudnessRanking {
    pub source: CandidateSource,
    /// This window's peak over the noise floor, dB.
    pub peak_snr_db: Option<f32>,
    /// Every eligible candidate, highest base score first after the baseline.
    pub candidates: Vec<RankedCandidate>,
    /// The decision without loudness.
    pub baseline: WindowHit,
    /// The decision with it. Its confidence is the class's own base score: the
    /// adjustment orders candidates and never leaks into stored confidences.
    pub selected: WindowHit,
}

impl LoudnessRanking {
    pub fn changed_decision(&self) -> bool {
        self.baseline.event_type != self.selected.event_type
    }
}

/// Rank `baseline` against the `rivals` that were also eligible.
///
/// The caller vouches that every rival passed the same thresholds, guards and
/// vetoes as the baseline; nothing here can tell.
pub fn rank(
    config: &LoudnessConfig,
    profiles: &LoudnessProfiles,
    source: CandidateSource,
    peak_snr_db: Option<f32>,
    baseline: WindowHit,
    rivals: impl IntoIterator<Item = WindowHit>,
) -> LoudnessRanking {
    let peak_snr_db = peak_snr_db.filter(|db| db.is_finite());
    let mut hits: Vec<WindowHit> = rivals
        .into_iter()
        .filter(|hit| hit.event_type != baseline.event_type)
        .collect();
    // Rivals can arrive in hash order. Fix it, so equal inputs rank equally.
    hits.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.event_type.as_str().cmp(b.event_type.as_str()))
    });
    hits.insert(0, baseline);

    // Written so that a NaN on either side means "not close".
    let close = |hit: &WindowHit| baseline.confidence - hit.confidence <= config.max_base_margin;
    let contested = close(&baseline) && hits[1..].iter().any(close);

    let candidates: Vec<RankedCandidate> = hits
        .iter()
        .map(|hit| {
            let compatibility = profiles
                .get(hit.event_type)
                .filter(|profile| profile.examples >= config.min_samples)
                .zip(peak_snr_db)
                .map(|(profile, db)| config.compatibility(profile, db));
            let adjustment = compatibility
                .filter(|_| contested && close(hit))
                .map_or(0.0, |c| config.weight * (c - config.neutral_compatibility));
            RankedCandidate {
                event_type: hit.event_type,
                base_score: hit.confidence,
                compatibility,
                adjustment,
            }
        })
        .collect();

    // The baseline keeps the lead unless a close rival strictly beats it.
    let mut best = 0;
    if contested {
        for (i, hit) in hits.iter().enumerate().skip(1) {
            if close(hit) && candidates[i].final_score() > candidates[best].final_score() {
                best = i;
            }
        }
    }

    LoudnessRanking {
        source,
        peak_snr_db,
        candidates,
        baseline,
        selected: hits[best],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HERE: &str = "this-device";
    use EventType::{Cough, NoseBlow, Sneeze, Sniffle};

    fn sample(class: EventType, peak_snr_db: f32) -> LoudnessSample {
        LoudnessSample {
            class,
            peak_snr_db: Some(peak_snr_db),
            capture_device_id: Some(HERE.to_string()),
            is_negative: false,
        }
    }

    fn samples(class: EventType, levels: &[f32]) -> Vec<LoudnessSample> {
        levels.iter().map(|&db| sample(class, db)).collect()
    }

    /// Coughs around 35 dB over the room, sneezes around 12.
    fn profiles() -> LoudnessProfiles {
        let mut all = samples(Cough, &[34.0, 35.0, 36.0]);
        all.extend(samples(Sneeze, &[11.0, 12.0, 13.0]));
        LoudnessProfiles::from_samples(&all, HERE)
    }

    fn hit(event_type: EventType, confidence: f32) -> WindowHit {
        WindowHit {
            event_type,
            confidence,
        }
    }

    fn rank_with(
        config: &LoudnessConfig,
        profiles: &LoudnessProfiles,
        snr: Option<f32>,
        baseline: WindowHit,
        rivals: &[WindowHit],
    ) -> LoudnessRanking {
        rank(
            config,
            profiles,
            CandidateSource::Native,
            snr,
            baseline,
            rivals.iter().copied(),
        )
    }

    fn rank_default(
        profiles: &LoudnessProfiles,
        snr: Option<f32>,
        baseline: WindowHit,
        rivals: &[WindowHit],
    ) -> LoudnessRanking {
        rank_with(&LoudnessConfig::default(), profiles, snr, baseline, rivals)
    }

    fn assert_untouched(ranking: &LoudnessRanking) {
        assert!(!ranking.changed_decision(), "{ranking:?}");
        assert_eq!(ranking.selected, ranking.baseline);
        assert!(
            ranking.candidates.iter().all(|c| c.adjustment == 0.0),
            "{ranking:?}"
        );
    }

    #[test]
    fn is_disabled_by_default() {
        assert!(!LoudnessConfig::default().enabled);
    }

    #[test]
    fn profile_is_the_median_and_its_absolute_deviation() {
        let p = LoudnessProfiles::from_samples(&samples(Cough, &[30.0, 90.0, 20.0, 24.0]), HERE);
        let cough = p.get(Cough).unwrap();
        assert_eq!(cough.examples, 4);
        assert_eq!(cough.median_peak_snr_db, 27.0); // unmoved by the 90 dB outlier
        assert_eq!(cough.mad_peak_snr_db, 5.0); // deviations 3, 63, 7, 3
        assert!(p.get(Sneeze).is_none());
    }

    #[test]
    fn fewer_than_three_valid_samples_make_no_profile() {
        assert!(LoudnessProfiles::from_samples(&samples(Cough, &[30.0, 31.0]), HERE).is_empty());

        // Rows without a usable level do not count toward the three.
        let mut padded = samples(Cough, &[30.0, 31.0, f32::NAN, f32::INFINITY]);
        padded.push(LoudnessSample {
            peak_snr_db: None,
            ..sample(Cough, 0.0)
        });
        assert!(LoudnessProfiles::from_samples(&padded, HERE).is_empty());

        padded.push(sample(Cough, 32.0));
        let p = LoudnessProfiles::from_samples(&padded, HERE);
        assert_eq!(p.get(Cough).unwrap().examples, 3);
    }

    #[test]
    fn only_positive_examples_from_this_device_count() {
        let mut all = samples(Cough, &[30.0, 31.0]);
        for (device, is_negative) in [
            (Some("other-device"), false),
            (None, false),
            (Some(HERE), true),
        ] {
            all.extend((0..5).map(|_| LoudnessSample {
                capture_device_id: device.map(str::to_string),
                is_negative,
                ..sample(Cough, 60.0)
            }));
        }
        assert!(LoudnessProfiles::from_samples(&all, HERE).is_empty());

        // One more local take activates it, from the local takes alone.
        all.push(sample(Cough, 32.0));
        let p = LoudnessProfiles::from_samples(&all, HERE);
        assert_eq!(p.get(Cough).unwrap().median_peak_snr_db, 31.0);
        assert_eq!(p.get(Cough).unwrap().examples, 3);
    }

    #[test]
    fn default_adjustment_follows_the_documented_formula() {
        let config = LoudnessConfig::default();
        let p = |mad| LoudnessProfile {
            examples: 3,
            median_peak_snr_db: 30.0,
            mad_peak_snr_db: mad,
        };
        assert_eq!(config.compatibility(&p(0.0), 30.0), 1.0);
        // Spread floors at 4 dB, so 4 dB off is one deviation either way…
        let one_sigma = (-0.5f32).exp();
        assert!((config.compatibility(&p(0.0), 34.0) - one_sigma).abs() < 1e-6);
        assert!((config.compatibility(&p(0.0), 26.0) - one_sigma).abs() < 1e-6);
        // …until the takes themselves vary more: 1.4826 x 10 dB.
        assert!((config.compatibility(&p(10.0), 44.826) - one_sigma).abs() < 1e-6);
        // Distance stops counting at three deviations.
        assert_eq!(
            config.compatibility(&p(0.0), 42.0),
            config.compatibility(&p(0.0), 400.0)
        );
    }

    #[test]
    fn loudness_reorders_two_close_eligible_candidates() {
        // Quiet, like this user's sneezes and nothing like their coughs.
        let r = rank_default(
            &profiles(),
            Some(12.0),
            hit(Cough, 0.52),
            &[hit(Sneeze, 0.50)],
        );
        assert!(r.changed_decision());
        // The confidence stays the class's own score.
        assert_eq!(r.selected, hit(Sneeze, 0.50));

        // The same scores at cough loudness stay a cough.
        let r = rank_default(
            &profiles(),
            Some(35.0),
            hit(Cough, 0.52),
            &[hit(Sneeze, 0.50)],
        );
        assert_eq!(r.selected, hit(Cough, 0.52));
    }

    #[test]
    fn a_sole_candidate_is_untouched() {
        // Far off its profile, which must neither demote nor drop it.
        assert_untouched(&rank_default(
            &profiles(),
            Some(90.0),
            hit(Cough, 0.31),
            &[],
        ));
    }

    #[test]
    fn no_profile_or_no_level_changes_nothing() {
        let (baseline, rival) = (hit(Cough, 0.500_001), hit(Sneeze, 0.5));
        assert_untouched(&rank_default(
            &LoudnessProfiles::default(),
            Some(12.0),
            baseline,
            &[rival],
        ));
        for snr in [None, Some(f32::NAN), Some(f32::NEG_INFINITY)] {
            assert_untouched(&rank_default(&profiles(), snr, baseline, &[rival]));
        }
    }

    #[test]
    fn configured_minimum_can_demand_more_samples() {
        let config = LoudnessConfig {
            min_samples: 4,
            ..Default::default()
        };
        assert_untouched(&rank_with(
            &config,
            &profiles(),
            Some(12.0),
            hit(Cough, 0.52),
            &[hit(Sneeze, 0.50)],
        ));
    }

    #[test]
    fn a_margin_over_the_gate_is_never_reversed() {
        // Even with a weight that would overturn anything it touched.
        for weight in [0.06, 100.0] {
            let config = LoudnessConfig {
                weight,
                ..Default::default()
            };
            let r = rank_with(
                &config,
                &profiles(),
                Some(12.0),
                hit(Cough, 0.66),
                &[hit(Sneeze, 0.50)],
            );
            assert_untouched(&r);
        }

        // A close third party does not open the gate for a distant one. Sniffle
        // is contested here but has no profile; sneeze matches and is too far.
        let config = LoudnessConfig {
            weight: 100.0,
            ..Default::default()
        };
        let r = rank_with(
            &config,
            &profiles(),
            Some(12.0),
            hit(Cough, 0.80),
            &[hit(Sneeze, 0.50), hit(Sniffle, 0.75)],
        );
        assert_eq!(r.selected.event_type, Sniffle);
        assert_eq!(r.candidates[2].event_type, Sneeze);
        assert_eq!(r.candidates[2].adjustment, 0.0);
    }

    #[test]
    fn default_adjustment_cannot_reverse_more_than_its_bound() {
        // Inside the 0.15 gate, but wider than the largest possible swing.
        let r = rank_default(
            &profiles(),
            Some(12.0),
            hit(Cough, 0.57),
            &[hit(Sneeze, 0.50)],
        );
        assert!(!r.changed_decision());
        assert!(r.candidates.iter().any(|c| c.adjustment != 0.0));
        assert!(r.candidates.iter().all(|c| c.adjustment.abs() <= 0.03));
    }

    #[test]
    fn moving_peak_and_floor_together_changes_nothing() {
        let classes = [Cough, Sneeze];
        let rank_shifted = |shift: f32, peak: f32, baseline, rival| {
            let floor = -50.0 + shift;
            let taught: Vec<LoudnessSample> = classes
                .into_iter()
                .zip([[-16.0, -15.0, -14.0], [-39.0, -38.0, -37.0]])
                .flat_map(|(class, peaks)| peaks.map(|p| sample(class, p + shift - floor)))
                .collect();
            rank_default(
                &LoudnessProfiles::from_samples(&taught, HERE),
                Some(peak + shift - floor),
                baseline,
                &[rival],
            )
        };
        let (mut changed, mut kept) = (0, 0);
        for step in 0..60 {
            let peak = -50.0 + step as f32;
            let (baseline, rival) = (hit(Cough, 0.52), hit(Sneeze, 0.50));
            let quiet = rank_shifted(0.0, peak, baseline, rival);
            assert_eq!(quiet, rank_shifted(10.0, peak, baseline, rival));
            if quiet.changed_decision() {
                changed += 1;
            } else {
                kept += 1;
            }
        }
        assert!(changed > 0 && kept > 0, "{changed} changed, {kept} kept");
    }

    #[test]
    fn diagnostics_account_for_the_decision() {
        let rivals = [hit(NoseBlow, 0.30), hit(Sneeze, 0.50), hit(Sniffle, 0.45)];
        let r = rank_default(&profiles(), Some(12.0), hit(Cough, 0.52), &rivals);

        assert_eq!(r.source, CandidateSource::Native);
        assert_eq!(r.peak_snr_db, Some(12.0));
        assert_eq!(r.baseline, hit(Cough, 0.52));
        let order: Vec<_> = r.candidates.iter().map(|c| c.event_type).collect();
        assert_eq!(order, [Cough, Sneeze, Sniffle, NoseBlow]);

        let [cough, sneeze, sniffle, nose_blow] = r.candidates[..] else {
            panic!("expected all four candidates");
        };
        assert_eq!(cough.base_score, 0.52);
        assert!(cough.compatibility.unwrap() < 0.02 && cough.adjustment < -0.028);
        assert_eq!(sneeze.compatibility, Some(1.0));
        assert!((sneeze.adjustment - 0.03).abs() < 1e-6);
        // No profile is distinguishable from a poor fit.
        assert_eq!((sniffle.compatibility, sniffle.adjustment), (None, 0.0));
        assert_eq!((nose_blow.compatibility, nose_blow.adjustment), (None, 0.0));

        // The recorded numbers reproduce the outcome.
        let top = r
            .candidates
            .iter()
            .max_by(|a, b| a.final_score().total_cmp(&b.final_score()))
            .unwrap();
        assert_eq!(top.event_type, r.selected.event_type);
        assert_eq!(top.base_score, r.selected.confidence);
    }

    #[test]
    fn compatibility_is_reported_even_when_the_gate_is_shut() {
        let r = rank_default(
            &profiles(),
            Some(12.0),
            hit(Cough, 0.90),
            &[hit(Sneeze, 0.50)],
        );
        assert_untouched(&r);
        assert_eq!(r.candidates[1].compatibility, Some(1.0));
    }

    #[test]
    fn degenerate_numbers_keep_the_baseline() {
        for (a, b) in [
            (f32::NAN, 0.5),
            (0.5, f32::NAN),
            (f32::INFINITY, 0.5),
            (f32::INFINITY, f32::INFINITY),
        ] {
            let r = rank_default(&profiles(), Some(12.0), hit(Cough, a), &[hit(Sneeze, b)]);
            assert_eq!(r.selected.event_type, Cough, "{a} vs {b}");
        }
        for config in [
            LoudnessConfig {
                weight: f32::NAN,
                ..Default::default()
            },
            LoudnessConfig {
                max_base_margin: f32::NAN,
                ..Default::default()
            },
            LoudnessConfig {
                min_scale_db: f32::NAN,
                mad_to_sigma: f32::NAN,
                ..Default::default()
            },
        ] {
            let r = rank_with(
                &config,
                &profiles(),
                Some(12.0),
                hit(Cough, 0.52),
                &[hit(Sneeze, 0.50)],
            );
            assert_eq!(r.selected.event_type, Cough, "{config:?}");
        }
    }

    #[test]
    fn the_order_rivals_arrive_in_does_not_matter() {
        let all = [hit(Sneeze, 0.5), hit(Sniffle, 0.5), hit(NoseBlow, 0.5)];
        let mut reversed = all;
        reversed.reverse();
        let run =
            |rivals: &[WindowHit]| rank_default(&profiles(), Some(20.0), hit(Cough, 0.5), rivals);
        assert_eq!(run(&all), run(&reversed));
    }
}
