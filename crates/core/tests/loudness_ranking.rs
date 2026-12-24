//! The loudness ranker inside the whole pipeline (issue #24): gate, log-mel,
//! thresholds, prototypes, vetoes and sessionizer, driven by synthetic audio and
//! a scripted backbone.
//!
//! The central test replays the decision logic the pipeline had before the ranker
//! existed and checks two things against it, window by window: with the ranker
//! off nothing differs by a bit, and with it on every difference is one the
//! design allows.

use std::cell::Cell;
use std::collections::HashMap;

use sinus_core::classify::decision::{DecisionConfig, WindowHit, WindowScores};
use sinus_core::classify::embed::{Embedder, MockEmbedder, WindowFeatures, AUDIOSET_CLASSES};
use sinus_core::classify::loudness::{
    CandidateSource, LoudnessConfig, LoudnessProfiles, LoudnessSample,
};
use sinus_core::classify::native::{AudiosetMap, NativeScores};
use sinus_core::classify::proto::{Enrollment, PrototypeMatcher, MIN_POSITIVE_EXAMPLES};
use sinus_core::error::Result;
use sinus_core::gate::GateStartupMode;
use sinus_core::mel::MelPatch;
use sinus_core::pipeline::{Pipeline, PipelineConfig, PipelineResult, WindowRecord};
use sinus_core::session::DetectedEvent;
use sinus_core::synth;
use sinus_core::types::EventType;

const HERE: &str = "this-device";
const SIM_THRESHOLD: f32 = 0.65;
const MARGIN: f32 = 0.05;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn enabled() -> PipelineConfig {
    PipelineConfig {
        loudness: LoudnessConfig {
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Profiles whose three examples all sit at the given level.
fn profiles(levels: &[(EventType, f32)]) -> LoudnessProfiles {
    let samples: Vec<LoudnessSample> = levels
        .iter()
        .flat_map(|&(class, db)| {
            (0..MIN_POSITIVE_EXAMPLES).map(move |_| LoudnessSample {
                class,
                peak_snr_db: Some(db),
                capture_device_id: Some(HERE.to_string()),
            })
        })
        .collect();
    LoudnessProfiles::from_samples(&samples, HERE)
}

fn positives(class: EventType, embedding: &[f32]) -> Vec<Enrollment> {
    vec![
        Enrollment {
            class,
            embedding: embedding.to_vec(),
            is_negative: false,
            negative_scoped: false,
        };
        MIN_POSITIVE_EXAMPLES
    ]
}

fn negative(class: EventType, embedding: &[f32], scoped: bool) -> Enrollment {
    Enrollment {
        class,
        embedding: embedding.to_vec(),
        is_negative: true,
        negative_scoped: scoped,
    }
}

fn matcher(enrollments: &[Enrollment]) -> PrototypeMatcher {
    PrototypeMatcher::from_enrollments(enrollments, SIM_THRESHOLD, MARGIN)
}

/// Native scores for a window, as the backbone reports them.
fn audioset(scores: &[(EventType, f32)], speech: f32) -> Vec<f32> {
    let map = AudiosetMap::default();
    let mut out = vec![0.0; AUDIOSET_CLASSES];
    out[map.speech] = speech;
    for &(class, score) in scores {
        let index = match class {
            EventType::Cough => map.cough,
            EventType::ThroatClearing => map.throat_clearing,
            EventType::Sneeze => map.sneeze,
            EventType::Sniffle => map.sniff,
            other => panic!("{other:?} has no native score"),
        };
        out[index] = score;
    }
    out
}

fn constant(native: &[(EventType, f32)], speech: f32, embedding: &[f32]) -> MockEmbedder {
    MockEmbedder {
        features: WindowFeatures {
            audioset_scores: Some(audioset(native, speech)),
            embedding: embedding.to_vec(),
            energy_peak: true,
        },
        version: "test".to_string(),
    }
}

/// Quiet room, one two-second sound, quiet room.
fn burst(amplitude: f32) -> Vec<f32> {
    let mut signal = synth::white_noise(16_000 * 3, 0.003, 1);
    signal.extend(synth::sine(16_000 * 2, 16_000, 500.0, amplitude));
    signal.extend(synth::white_noise(16_000 * 2, 0.003, 2));
    signal
}

fn fired(result: &PipelineResult) -> Vec<&WindowRecord> {
    result.windows.iter().filter(|w| w.hit.is_some()).collect()
}

/// The class decided for the windows lying wholly inside the sound in [`burst`].
/// The gate also admits a second of room tone on either side, whose loudness is
/// not the sound's.
fn during_burst(result: &PipelineResult) -> Option<EventType> {
    let mut hits = result
        .windows
        .iter()
        .filter(|w| (3_000..=4_000).contains(&w.time_ms))
        .map(|w| w.hit.map(|h| h.event_type));
    let first = hits.next().expect("the burst spans several windows");
    assert!(hits.all(|hit| hit == first), "{:?}", result.windows);
    first
}

/// Peak over the noise floor of the sound in [`burst`], as the ranker sees it.
fn burst_snr(amplitude: f32) -> f32 {
    let result = Pipeline::new(
        enabled(),
        constant(&[(EventType::Cough, 0.9)], 0.0, &[1.0, 0.0]),
    )
    .process(&burst(amplitude))
    .unwrap();
    fired(&result)
        .iter()
        .filter_map(|w| w.loudness.as_ref().expect("ranker is on").peak_snr_db)
        .fold(f32::NEG_INFINITY, f32::max)
}

fn run(
    cfg: PipelineConfig,
    embedder: MockEmbedder,
    matcher: PrototypeMatcher,
    signal: &[f32],
) -> PipelineResult {
    Pipeline::new(cfg, embedder)
        .with_prototypes(matcher)
        .process(signal)
        .unwrap()
}

// ---------------------------------------------------------------------------
// The sweep against the previous logic
// ---------------------------------------------------------------------------

/// A backbone whose n-th window is a deterministic function of n: every kind of
/// native score, embeddings that wander between enrolled classes, and speech.
struct Scripted {
    next: Cell<u64>,
}

impl Scripted {
    fn new() -> Self {
        Scripted { next: Cell::new(0) }
    }

    fn features(n: u64) -> WindowFeatures {
        let mut rng = synth::Rng::new(n + 1);
        let mut unit = || (rng.next_bipolar() + 1.0) / 2.0;
        // Warm up: the first draws of nearby seeds are correlated.
        for _ in 0..4 {
            unit();
        }
        // Strictly inside (0, 1), so two classes never tie: an exact tie is
        // settled by hash order, which differs from run to run.
        let level = 0.15 + 0.7 * unit();
        let mut close = || level + 0.3 * (unit() - 0.5);
        let native = [
            (EventType::Cough, close()),
            (EventType::ThroatClearing, close()),
            (EventType::Sneeze, close()),
            (EventType::Sniffle, close()),
        ];
        let speech = if unit() < 0.25 { unit() } else { 0.1 };
        // Half the sounds resemble two enrolled classes, one a little more than
        // the other; the rest point anywhere.
        let mut embedding: Vec<f32> = (0..6).map(|_| unit() * unit()).collect();
        if unit() < 0.5 {
            let first = (unit() * 3.0) as usize;
            let second = (first + 1 + (unit() * 2.0) as usize) % 3;
            let near = 0.70 + 0.02 * unit();
            let nearly = near - 0.045 - 0.025 * unit();
            embedding = vec![0.0; 6];
            embedding[first] = near;
            embedding[second] = nearly;
            embedding[3] = (1.0 - near * near - nearly * nearly).sqrt();
        }
        WindowFeatures {
            audioset_scores: Some(audioset(&native, speech)),
            embedding,
            energy_peak: false,
        }
    }
}

impl Embedder for Scripted {
    fn model_version(&self) -> String {
        "scripted".to_string()
    }

    fn embed(&self, _patch: &MelPatch, energy_peak: bool) -> Result<WindowFeatures> {
        let n = self.next.get();
        self.next.set(n + 1);
        Ok(WindowFeatures {
            energy_peak,
            ..Self::features(n)
        })
    }
}

/// `DecisionEngine::decide` as it was before issue #24, verbatim in substance.
/// Deliberately independent of the code under test.
fn old_decide(config: &DecisionConfig, w: &WindowScores) -> Option<WindowHit> {
    let speech_dominates = w.speech > config.speech_dominant;
    let mut best: Option<WindowHit> = None;
    for (&et, &score) in &w.scores {
        if !config.enabled.get(&et).copied().unwrap_or(true) {
            continue;
        }
        if score < config.effective_threshold(et) {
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

/// What the pipeline used to do with one active window: the personalized winner,
/// else the native one, then the veto. Also says which head won.
fn old_window(
    config: &DecisionConfig,
    m: &PrototypeMatcher,
    features: &WindowFeatures,
    energy_peak: bool,
) -> Option<(WindowHit, CandidateSource)> {
    let native = AudiosetMap::default().native_scores(features.audioset_scores.as_ref().unwrap());
    let proto_hit = (native.speech <= config.speech_dominant)
        .then(|| m.best_match(&features.embedding))
        .flatten();
    let proto_vec: Vec<(EventType, f32)> = proto_hit.into_iter().collect();
    let scores = WindowScores::merge(&native, &proto_vec, energy_peak);
    let native_hit = old_decide(config, &scores);
    proto_hit
        .and_then(|personalized| {
            let personalized_scores = WindowScores::merge(
                &NativeScores {
                    speech: native.speech,
                    ..Default::default()
                },
                &[personalized],
                energy_peak,
            );
            old_decide(config, &personalized_scores)
        })
        .map(|hit| (hit, CandidateSource::Personalized))
        .or(native_hit.map(|hit| (hit, CandidateSource::Native)))
        .filter(|(hit, _)| !m.vetoes(&features.embedding, hit.event_type))
}

/// Would the previous logic have fired this class with this score, on its own?
fn old_fires_alone(
    config: &DecisionConfig,
    features: &WindowFeatures,
    hit: WindowHit,
    energy_peak: bool,
) -> bool {
    let native = AudiosetMap::default().native_scores(features.audioset_scores.as_ref().unwrap());
    old_decide(
        config,
        &WindowScores {
            scores: HashMap::from([(hit.event_type, hit.confidence)]),
            speech: native.speech,
            energy_peak,
        },
    )
    .is_some()
}

fn sweep_matcher() -> PrototypeMatcher {
    // One axis each, so a unit embedding's cosines are its own coordinates.
    let mut enrollments = positives(EventType::NoseBlow, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    enrollments.extend(positives(EventType::Hawk, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]));
    enrollments.extend(positives(
        EventType::SnortSuck,
        &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ));
    enrollments.push(negative(
        EventType::Hawk,
        &[0.2, 0.0, 0.0, 0.0, 1.0, 0.3],
        false,
    ));
    enrollments.push(negative(
        EventType::Cough,
        &[0.0, 0.3, 0.0, 0.2, 0.3, 1.0],
        true,
    ));
    matcher(&enrollments).with_loudness_profiles(profiles(&[
        (EventType::Cough, 45.0),
        (EventType::Sneeze, 12.0),
        (EventType::Sniffle, 20.0),
        (EventType::ThroatClearing, 30.0),
        (EventType::NoseBlow, 45.0),
        (EventType::Hawk, 15.0),
        (EventType::SnortSuck, 25.0),
    ]))
}

/// A minute and a half of bursts at many loudnesses, with room to breathe between.
fn sweep_signal() -> Vec<f32> {
    let mut signal = Vec::new();
    for i in 0..30u64 {
        signal.extend(synth::white_noise(16_000, 0.002, i));
        let amplitude = 0.012 * 1.9f32.powi((i % 7) as i32);
        signal.extend(synth::sine(16_000 * 2, 16_000, 500.0, amplitude.min(0.9)));
    }
    signal
}

/// Class scores in a fixed order. `WindowRecord::scores` is sorted by score only.
fn score_bits(w: &WindowRecord) -> Vec<(&'static str, u32)> {
    let mut scores: Vec<_> = w
        .scores
        .iter()
        .map(|(class, score)| (class.as_str(), score.to_bits()))
        .collect();
    scores.sort_unstable();
    scores
}

/// Events in a fixed order: sessions that close together come out in any.
fn sorted_events(result: &PipelineResult) -> Vec<DetectedEvent> {
    let mut events = result.events.clone();
    events.sort_by_key(|e| (e.start_ms, e.event_type.as_str()));
    events
}

fn hit_bits(hit: Option<WindowHit>) -> Option<(EventType, u32)> {
    hit.map(|h| (h.event_type, h.confidence.to_bits()))
}

#[test]
fn off_is_bit_for_bit_the_previous_pipeline_and_on_only_reorders() {
    let signal = sweep_signal();
    let decision = DecisionConfig::default();
    let plain = sweep_matcher().with_loudness_profiles(LoudnessProfiles::default());
    let process = |cfg: PipelineConfig, m: PrototypeMatcher| {
        Pipeline::new(cfg, Scripted::new())
            .with_prototypes(m)
            .process(&signal)
            .unwrap()
    };

    // Off: profiles are loaded and the tuning would overturn everything.
    let off_config = PipelineConfig {
        loudness: LoudnessConfig {
            enabled: false,
            max_base_margin: 10.0,
            weight: 100.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let off = process(off_config, sweep_matcher());
    // On, but nothing has been learned.
    let unprofiled = process(enabled(), plain);
    // On, with a weight that could overturn anything the margin gate lets it
    // reach, so that the gate is what is being tested.
    let mut on_config = enabled();
    on_config.loudness.weight = 0.4;
    let gate = on_config.loudness.max_base_margin;
    let on = process(on_config, sweep_matcher());

    let mut active = 0;
    let (mut quiet, mut native, mut personalized, mut vetoed) = (0, 0, 0, 0);
    let mut changed = HashMap::from([
        (CandidateSource::Native.as_str(), 0),
        (CandidateSource::Personalized.as_str(), 0),
    ]);

    assert_eq!(off.windows.len(), on.windows.len());
    for (i, w) in off.windows.iter().enumerate() {
        assert_eq!(w.loudness, None, "off must do no ranking at all");
        if !w.active {
            assert_eq!(hit_bits(w.hit), None);
            continue;
        }
        let features = Scripted::features(active);
        active += 1;
        let m = sweep_matcher();
        let before = old_window(&decision, &m, &features, w.energy_peak);
        let before_hit = before.map(|(hit, _)| hit);

        assert_eq!(hit_bits(w.hit), hit_bits(before_hit), "window {i}, off");
        assert_eq!(
            hit_bits(unprofiled.windows[i].hit),
            hit_bits(before_hit),
            "window {i}, no profiles"
        );

        // On: something fires exactly when it did before.
        let ranked = &on.windows[i];
        assert_eq!(score_bits(ranked), score_bits(w));
        assert_eq!(ranked.hit.is_some(), before.is_some(), "window {i}, on");
        let Some((baseline, source)) = before else {
            assert_eq!(ranked.loudness, None);
            quiet += 1;
            if m.nearest_negative(&features.embedding, EventType::Hawk) >= 0.80 {
                vetoed += 1;
            }
            continue;
        };
        match source {
            CandidateSource::Native => native += 1,
            CandidateSource::Personalized => personalized += 1,
        }

        // The record reproduces the decision it explains.
        let selected = ranked.hit.unwrap();
        let ranking = ranked.loudness.as_ref().expect("every fired window");
        assert_eq!(ranking.baseline, baseline);
        assert_eq!(ranking.selected, selected);
        assert_eq!(ranking.source, source);
        assert!(ranking.peak_snr_db.is_some());
        assert_eq!(ranking.candidates[0].event_type, baseline.event_type);

        for candidate in &ranking.candidates {
            // Every candidate qualified under the old rules by itself.
            let hit = WindowHit {
                event_type: candidate.event_type,
                confidence: candidate.base_score,
            };
            assert!(
                old_fires_alone(&decision, &features, hit, w.energy_peak),
                "window {i}: {candidate:?} was never eligible"
            );
            assert!(!m.vetoes(&features.embedding, candidate.event_type));
            if source == CandidateSource::Personalized {
                assert!(candidate.base_score >= SIM_THRESHOLD);
                let neg = m.nearest_negative(&features.embedding, candidate.event_type);
                assert!(candidate.base_score >= neg + MARGIN);
            }
            assert!(candidate.adjustment.abs() <= 0.2 + 1e-6);
        }

        if ranking.changed_decision() {
            *changed.get_mut(source.as_str()).unwrap() += 1;
            assert!(baseline.confidence - selected.confidence <= gate);
        } else {
            assert_eq!(hit_bits(ranked.hit), hit_bits(before_hit));
        }
    }

    // Whole events too: times, durations, levels, embeddings.
    assert_eq!(sorted_events(&off), sorted_events(&unprofiled));
    assert_ne!(sorted_events(&off), sorted_events(&on));

    // The sweep is only evidence if it reached each case.
    let cases = [
        ("quiet", quiet),
        ("vetoed", vetoed),
        ("native", native),
        ("personalized", personalized),
        ("native reorder", changed["native"]),
        ("personalized reorder", changed["personalized"]),
    ];
    for (case, count) in cases {
        assert!(count >= 5, "only {count} {case} windows: {cases:?}");
    }
}

// ---------------------------------------------------------------------------
// One property at a time
// ---------------------------------------------------------------------------

#[test]
fn every_shipped_configuration_leaves_ranking_off() {
    for cfg in [
        PipelineConfig::batch(),
        PipelineConfig::passive_live_monitoring(),
        PipelineConfig::user_initiated_live_monitoring(),
    ] {
        assert!(!cfg.loudness.enabled);
    }
}

/// Two native candidates 0.02 apart, where the user's sneezes are as loud as the
/// test sound and their coughs are nothing like it.
fn native_contest() -> (MockEmbedder, LoudnessProfiles) {
    let snr = burst_snr(0.5);
    (
        constant(
            &[(EventType::Cough, 0.52), (EventType::Sneeze, 0.50)],
            0.0,
            &[1.0, 0.0],
        ),
        profiles(&[(EventType::Cough, snr - 40.0), (EventType::Sneeze, snr)]),
    )
}

#[test]
fn a_learned_difference_reorders_close_native_candidates() {
    let (embedder, learned) = native_contest();
    let m = matcher(&[]).with_loudness_profiles(learned);
    let off = run(
        PipelineConfig::default(),
        embedder.clone(),
        m.clone(),
        &burst(0.5),
    );
    let on = run(enabled(), embedder, m, &burst(0.5));

    assert_eq!(during_burst(&off), Some(EventType::Cough));
    assert_eq!(during_burst(&on), Some(EventType::Sneeze));
    // The stored confidence is the sneeze's own score, not an adjusted one.
    let sneeze = on
        .events
        .iter()
        .find(|e| e.event_type == EventType::Sneeze)
        .unwrap();
    assert_eq!(sneeze.confidence, 0.50);
}

#[test]
fn a_veto_beats_a_perfect_loudness_match() {
    let (embedder, learned) = native_contest();
    // The user corrected this very sound away from sneeze.
    let on = run(
        enabled(),
        embedder.clone(),
        matcher(&[negative(EventType::Sneeze, &[1.0, 0.0], true)])
            .with_loudness_profiles(learned.clone()),
        &burst(0.5),
    );
    assert_eq!(during_burst(&on), Some(EventType::Cough));
    assert_eq!(fired(&on)[0].loudness.as_ref().unwrap().candidates.len(), 1);

    // Vetoing the winner silences the window, as it does without the ranker:
    // the runner-up does not inherit it.
    let vetoed_winner =
        matcher(&[negative(EventType::Cough, &[1.0, 0.0], true)]).with_loudness_profiles(learned);
    for cfg in [PipelineConfig::default(), enabled()] {
        let result = run(cfg, embedder.clone(), vetoed_winner.clone(), &burst(0.5));
        assert!(result.events.is_empty(), "{:?}", result.events);
    }
}

#[test]
fn the_speech_guard_still_removes_a_candidate() {
    let snr = burst_snr(0.5);
    // Speech at 0.9 suppresses anything under 0.6; only the high-confidence
    // cough survives it. (The scores are close enough for the ranker to act.)
    let mut cfg = enabled();
    cfg.decision.speech_ratio = 1.1;
    let embedder = constant(
        &[(EventType::Cough, 0.81), (EventType::Sneeze, 0.80)],
        0.9,
        &[1.0, 0.0],
    );
    let m = matcher(&[]).with_loudness_profiles(profiles(&[
        (EventType::Cough, snr - 40.0),
        (EventType::Sneeze, snr),
    ]));
    let on = run(cfg.clone(), embedder.clone(), m.clone(), &burst(0.5));
    assert_eq!(during_burst(&on), Some(EventType::Cough));

    // Lift the guard and the same window does reorder, so it was the guard.
    cfg.decision.speech_dominant = 1.0;
    let unguarded = run(cfg, embedder, m, &burst(0.5));
    assert_eq!(during_burst(&unguarded), Some(EventType::Sneeze));
}

#[test]
fn a_weak_class_still_needs_an_energy_peak() {
    // A long hum opens the gate and then becomes the room, so its later windows
    // are active without a peak.
    let mut signal = synth::white_noise(16_000 * 3, 0.003, 1);
    signal.extend(synth::sine(16_000 * 20, 16_000, 500.0, 0.05));
    let m = matcher(&[]).with_loudness_profiles(profiles(&[
        (EventType::Cough, 100.0),
        (EventType::Sniffle, 0.0),
    ]));
    let embedder = constant(
        &[(EventType::Cough, 0.52), (EventType::Sniffle, 0.51)],
        0.0,
        &[1.0, 0.0],
    );
    let on = run(enabled(), embedder, m, &signal);

    let (peaked, flat): (Vec<_>, Vec<_>) = fired(&on).into_iter().partition(|w| w.energy_peak);
    assert!(!peaked.is_empty() && !flat.is_empty());
    for w in flat {
        assert_eq!(w.hit.unwrap().event_type, EventType::Cough);
        assert_eq!(w.loudness.as_ref().unwrap().candidates.len(), 1);
    }
    for w in peaked {
        assert_eq!(w.loudness.as_ref().unwrap().candidates.len(), 2);
    }
}

#[test]
fn a_class_under_its_threshold_is_not_promoted() {
    let snr = burst_snr(0.5);
    let m = matcher(&[]).with_loudness_profiles(profiles(&[
        (EventType::Cough, snr - 40.0),
        (EventType::Sneeze, snr),
    ]));
    let native = |cough, sneeze| {
        constant(
            &[(EventType::Cough, cough), (EventType::Sneeze, sneeze)],
            0.0,
            &[1.0, 0.0],
        )
    };
    // Sneeze is a hair under its 0.30 threshold and a perfect loudness match.
    let on = run(enabled(), native(0.301, 0.299), m.clone(), &burst(0.5));
    assert_eq!(during_burst(&on), Some(EventType::Cough));
    // With neither over the line, nothing fires.
    let on = run(enabled(), native(0.299, 0.299), m, &burst(0.5));
    assert!(on.events.is_empty());
    assert!(on.windows.iter().all(|w| w.loudness.is_none()));
}

/// Hawk and nose-blow enrolled at chosen cosines to the probe `[1, 0, 0]`.
fn personalized_contest(hawk: f32, nose_blow: f32, extra: &[Enrollment]) -> PrototypeMatcher {
    let snr = burst_snr(0.5);
    let mut enrollments = positives(EventType::Hawk, &[hawk, (1.0 - hawk * hawk).sqrt(), 0.0]);
    enrollments.extend(positives(
        EventType::NoseBlow,
        &[nose_blow, 0.0, (1.0 - nose_blow * nose_blow).sqrt()],
    ));
    enrollments.extend_from_slice(extra);
    matcher(&enrollments).with_loudness_profiles(profiles(&[
        (EventType::Hawk, snr - 40.0),
        (EventType::NoseBlow, snr),
        (EventType::Sneeze, snr),
    ]))
}

#[test]
fn personalized_candidates_keep_every_matcher_gate() {
    let probe = [1.0, 0.0, 0.0];
    let silent = || constant(&[], 0.0, &probe);
    let go = |m: PrototypeMatcher| during_burst(&run(enabled(), silent(), m, &burst(0.5)));

    // Both qualify and the leader is clear by the margin: loudness may choose.
    let m = personalized_contest(0.80, 0.745, &[]);
    assert_eq!(m.best_match(&probe).unwrap().0, EventType::Hawk);
    assert_eq!(go(m), Some(EventType::NoseBlow));

    // Under the raw cosine threshold: not a candidate.
    assert_eq!(
        go(personalized_contest(0.70, 0.645, &[])),
        Some(EventType::Hawk)
    );
    // Within the margin of its own negative (which is too far to veto).
    let near_negative = negative(EventType::NoseBlow, &[0.72, 0.0, -0.694], true);
    assert_eq!(
        go(personalized_contest(0.80, 0.745, &[near_negative])),
        Some(EventType::Hawk)
    );
    // Too close to call without loudness stays uncalled with it.
    assert_eq!(go(personalized_contest(0.80, 0.77, &[])), None);
}

#[test]
fn a_personalized_match_is_not_ranked_against_native_scores() {
    // A native sneeze scores higher and fits the loudness; hawk is enrolled.
    let embedder = constant(&[(EventType::Sneeze, 0.99)], 0.0, &[1.0, 0.0, 0.0]);
    let on = run(
        enabled(),
        embedder,
        personalized_contest(0.80, 0.30, &[]),
        &burst(0.5),
    );
    assert_eq!(during_burst(&on), Some(EventType::Hawk));
    let ranking = fired(&on)[0].loudness.as_ref().unwrap();
    assert_eq!(ranking.source, CandidateSource::Personalized);
    assert_eq!(ranking.candidates.len(), 1);
}

/// Turning the microphone gain up 10 dB raises the sound and the room alike.
#[test]
fn ten_decibels_of_gain_change_no_decision() {
    let gain = 10f32.powf(10.0 / 20.0);
    let mut cfg = enabled();
    // Learn the room from the lead-in rather than from a fixed initial floor.
    cfg.gate.startup_mode = GateStartupMode::Calibrate { duration_ms: 1000 };
    let embedder = constant(
        &[(EventType::Cough, 0.52), (EventType::Sneeze, 0.50)],
        0.0,
        &[1.0, 0.0],
    );

    let mut chosen = Vec::new();
    for amplitude in [0.02, 0.05, 0.1, 0.2, 0.3] {
        let m = matcher(&[]).with_loudness_profiles(profiles(&[
            (EventType::Cough, 40.0),
            (EventType::Sneeze, 20.0),
        ]));
        let quiet = burst(amplitude);
        let loud: Vec<f32> = quiet.iter().map(|s| s * gain).collect();
        let a = run(cfg.clone(), embedder.clone(), m.clone(), &quiet);
        let b = run(cfg.clone(), embedder.clone(), m, &loud);

        // The levels really did move…
        let peak = |r: &PipelineResult| sorted_events(r)[0].peak_dbfs.unwrap();
        let moved = peak(&b) - peak(&a);
        assert!((moved - 10.0).abs() < 0.01, "{moved}");
        // …and nothing the ranker decides from did.
        assert_eq!(during_burst(&a), during_burst(&b));
        assert_eq!(a.windows.len(), b.windows.len());
        for (x, y) in a.windows.iter().zip(&b.windows) {
            assert_eq!(hit_bits(x.hit), hit_bits(y.hit));
            if let (Some(x), Some(y)) = (&x.loudness, &y.loudness) {
                let drift = x.peak_snr_db.unwrap() - y.peak_snr_db.unwrap();
                assert!(drift.abs() < 0.01, "{drift}");
            }
        }
        chosen.push(during_burst(&a).unwrap());
    }
    assert!(chosen.contains(&EventType::Cough) && chosen.contains(&EventType::Sneeze));
}
