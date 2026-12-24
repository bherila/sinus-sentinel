//! Teach-mode policy (SPEC §5 Phase B-lite): the recording countdown, take
//! scoring against the personalized matcher, and the per-class training status
//! shown in Settings. Owned here rather than in a platform shell because the
//! SwiftUI client needs identical scoring — a divergent reimplementation would
//! mislabel training quality (calling a class "ready" on one platform and not
//! the other) even though both read the same store.

use sinus_core::classify::embed::Embedder;
use sinus_core::classify::proto::PrototypeMatcher;
use sinus_core::error::{Error, Result};
use sinus_core::mel::{loudest_patch, loudest_window};
use sinus_core::pipeline::StreamingPipeline;
use sinus_core::store::{EnrollmentInsert, EnrollmentSummary, Store};
use sinus_core::types::{peak_snr_db, EventType, SAMPLE_RATE};

use crate::monitor::{PROTOTYPE_NEGATIVE_MARGIN, PROTOTYPE_SIM_THRESHOLD};

/// Silent lead-in before recording starts, giving the user a beat to react to
/// "get ready" before the mic starts counting toward the take.
pub const TEACH_COUNTDOWN_SAMPLES: usize = SAMPLE_RATE as usize;
/// Length of one recorded take.
pub const TEACH_TAKE_SAMPLES: usize = SAMPLE_RATE as usize * 3;
/// Takes needed before a personalized class is eligible to fire on its own —
/// matches `proto::MIN_POSITIVE_EXAMPLES`, kept as its own constant here so
/// Teach-mode UI copy doesn't have to reach into the matcher internals.
pub const MIN_TAKES: usize = 3;
/// Same-class repeat similarity a take must clear to count as "good".
pub const GOOD_SIMILARITY: f32 = 0.75;
/// Margin over the closest other class a take must clear to count as "good".
pub const GOOD_SEPARATION: f32 = 0.05;

/// Buffers one Teach-mode take: discards the countdown lead-in, then keeps
/// exactly `TEACH_TAKE_SAMPLES` of microphone audio.
pub struct TakeBuffer {
    class: EventType,
    samples: Vec<f32>,
    countdown_remaining: usize,
    room_floor_dbfs: Option<f32>,
}

impl TakeBuffer {
    /// `room_floor_dbfs` is the noise floor as the take begins — see
    /// [`enroll_take`] for why it is not read afterwards.
    pub fn new(class: EventType, room_floor_dbfs: Option<f32>) -> Self {
        TakeBuffer {
            class,
            room_floor_dbfs,
            samples: Vec::with_capacity(TEACH_TAKE_SAMPLES),
            countdown_remaining: TEACH_COUNTDOWN_SAMPLES,
        }
    }

    /// Consume microphone samples, returning true exactly when the countdown
    /// crosses into recording. Samples before that edge are discarded.
    pub fn push(&mut self, input: &[f32]) -> bool {
        let was_counting_down = self.countdown_remaining > 0;
        let countdown_samples = self.countdown_remaining.min(input.len());
        self.countdown_remaining -= countdown_samples;
        let started_recording = was_counting_down && self.countdown_remaining == 0;

        if self.countdown_remaining == 0 {
            let remaining = TEACH_TAKE_SAMPLES.saturating_sub(self.samples.len());
            let available = input.len().saturating_sub(countdown_samples).min(remaining);
            self.samples.extend_from_slice(
                &input[countdown_samples..countdown_samples.saturating_add(available)],
            );
        }
        started_recording
    }

    pub fn is_complete(&self) -> bool {
        self.samples.len() >= TEACH_TAKE_SAMPLES
    }

    pub fn class(&self) -> EventType {
        self.class
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn room_floor_dbfs(&self) -> Option<f32> {
        self.room_floor_dbfs
    }
}

/// The outcome of enrolling one take.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TeachResult {
    pub class: EventType,
    pub examples: usize,
    /// Negative when this was the class's first take — no validation possible
    /// against a prototype that does not exist yet.
    pub similarity: f32,
    pub separation: f32,
    /// Peak of the embedded window, dBFS.
    pub peak_dbfs: Option<f32>,
    /// That peak over the room floor, dB. `None` when no floor was known.
    pub peak_snr_db: Option<f32>,
    /// Where the class stands now that this take is stored.
    pub status: ClassStatus,
}

impl TeachResult {
    /// Whether the class is trained with this take included. The class badge's
    /// own verdict rather than a second rule about this take alone, so the
    /// message after a recording cannot contradict the badge next to it.
    pub fn is_good(&self) -> bool {
        self.status == ClassStatus::Ready
    }
}

/// Enroll one recorded take: pick its loudest analysis window, embed it, score
/// it against the existing prototypes, and store it. Does not reload the live
/// detector's prototypes — that needs `&mut StreamingPipeline` and is the
/// caller's job once the store write lands.
///
/// `room_floor_dbfs` must be the adaptive floor from *before* the take: a sound
/// held for the whole three seconds can itself be adopted as the room, which
/// would make a loud take look quiet. Pass `None` when the room is not known
/// yet, which leaves the take's dB over the room unrecorded. Loudness does not
/// influence scoring.
pub fn enroll_take<E: Embedder>(
    store: &Store,
    pipeline: &StreamingPipeline<E>,
    class: EventType,
    samples: &[f32],
    room_floor_dbfs: Option<f32>,
) -> Result<TeachResult> {
    // Embed and measure the same window: the loudest hop of the whole take can
    // fall outside the patch that was selected.
    let no_window = || Error::Config("no complete analysis window captured".to_string());
    let window = loudest_window(samples).ok_or_else(no_window)?;
    let patch = loudest_patch(window).ok_or_else(no_window)?;
    let embedding = pipeline.embed_patch(&patch, true)?;
    let (similarity, separation) = score_embedding(store, class, &embedding)?;

    // The very first take of a class has nothing to score against; leave the
    // quality columns null rather than recording a meaningless -1/0 pair that
    // would otherwise look like a real (and terrible) score.
    let quality = similarity >= 0.0;
    let peak = peak_dbfs(window);
    let snr = peak_snr_db(peak, room_floor_dbfs);
    let device_id = crate::settings::ensure_device_id(store);
    let model_version = pipeline.model_version();
    store.add_enrollment_full(EnrollmentInsert {
        class,
        embedding: &embedding,
        is_negative: false,
        similarity: quality.then_some(similarity),
        separation: quality.then_some(separation),
        peak_dbfs: peak,
        peak_snr_db: snr,
        capture_device_id: Some(&device_id),
        model_version: Some(&model_version),
        source_event_uuid: None,
        // Irrelevant for a positive take; scoping only governs how far a
        // negative's veto reaches.
        negative_scoped: false,
    })?;

    let examples = store
        .classifier_enrollment_counts()?
        .get(&class)
        .copied()
        .unwrap_or(0) as usize;
    let takes = positive_takes(&store.enrollment_summaries()?, class);

    Ok(TeachResult {
        class,
        examples,
        similarity,
        separation,
        peak_dbfs: peak,
        peak_snr_db: snr,
        status: class_status_with_count(examples, &takes),
    })
}

/// Same-class score and separation for an already-computed embedding, against
/// every non-deleted enrollment in the store. `(-1.0, 0.0)` when no positive
/// example of `class` is enrolled yet — there is nothing to compare against.
pub fn score_embedding(store: &Store, class: EventType, embedding: &[f32]) -> Result<(f32, f32)> {
    let all_enrollments = store.classifier_enrollments()?;
    let has_same_class = all_enrollments
        .iter()
        .any(|example| example.class == class && !example.is_negative);
    if !has_same_class {
        return Ok((-1.0, 0.0));
    }

    let matcher = PrototypeMatcher::from_enrollments(
        &all_enrollments,
        PROTOTYPE_SIM_THRESHOLD,
        PROTOTYPE_NEGATIVE_MARGIN,
    );
    let similarities = matcher.similarities(embedding);
    let same = similarities
        .iter()
        .find(|(candidate, _)| *candidate == class)
        .map(|(_, score)| *score)
        .unwrap_or(-1.0);
    let other = similarities
        .iter()
        .filter(|(candidate, _)| *candidate != class)
        .map(|(_, score)| *score)
        .fold(-1.0f32, f32::max);
    Ok((same, same - other))
}

/// Loudest 50 ms hop in a buffer, dBFS — the same measure a detection retains
/// for its embedded window, so takes and detections can be compared. A shorter
/// piece left at the end is measured on its own, so no audio goes unheard.
/// `None` for a buffer shorter than one hop.
pub fn peak_dbfs(samples: &[f32]) -> Option<f32> {
    const HOP: usize = SAMPLE_RATE as usize / 20;

    if samples.len() < HOP {
        return None;
    }
    samples
        .chunks(HOP)
        .map(|hop| {
            let sum_sq: f64 = hop.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let rms = (sum_sq / hop.len() as f64).sqrt();
            20.0 * (rms + 1e-9).log10() as f32
        })
        .fold(None, |best: Option<f32>, db| {
            Some(best.map_or(db, |b| b.max(db)))
        })
}

/// Where a class stands in Settings — how many takes it has and whether it is
/// good enough to fire on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassStatus {
    Untrained,
    Inactive { needed: usize },
    Active,
    Ready,
}

/// One class's positive takes, oldest first (as `Store` returns them).
pub fn positive_takes(
    enrollments: &[EnrollmentSummary],
    class: EventType,
) -> Vec<EnrollmentSummary> {
    enrollments
        .iter()
        .filter(|stored| stored.class == class && !stored.is_negative)
        .cloned()
        .collect()
}

/// Whether a take's recorded scores clear the quality bar, or `None` for a take
/// that was never scored (a class's first one had nothing to compare against).
fn take_is_good(take: &EnrollmentSummary) -> Option<bool> {
    let (similarity, separation) = take.similarity.zip(take.separation)?;
    Some(similarity >= GOOD_SIMILARITY && separation >= GOOD_SEPARATION)
}

/// Status for one class from its positive takes. Shared by the per-class badge,
/// `training_snapshot` and `TeachResult` so they cannot disagree.
///
/// A class with enough takes is ready once most of its scored takes are good.
/// The matcher uses every take, so the badge must reflect all of them: one good
/// take does not redeem a poor set, and one poor take does not undo a good one.
/// This is display policy only; it has no effect on what the matcher fires on.
pub fn class_status(takes: &[EnrollmentSummary]) -> ClassStatus {
    class_status_with_count(takes.len(), takes)
}

fn class_status_with_count(count: usize, guided_takes: &[EnrollmentSummary]) -> ClassStatus {
    if count == 0 {
        return ClassStatus::Untrained;
    }
    if count < MIN_TAKES {
        return ClassStatus::Inactive {
            needed: MIN_TAKES - count,
        };
    }
    let scored: Vec<bool> = guided_takes.iter().filter_map(take_is_good).collect();
    let good = scored.iter().filter(|good| **good).count();
    if good * 2 > scored.len() {
        ClassStatus::Ready
    } else {
        ClassStatus::Active
    }
}

pub struct ClassTraining {
    pub class: EventType,
    pub status: ClassStatus,
    pub takes: Vec<EnrollmentSummary>,
}

/// Every class in `EventType::ALL` order, with its positive takes and derived
/// status, plus the count of learned false-positive suppressions.
pub fn training_snapshot(store: &Store) -> Result<(Vec<ClassTraining>, usize)> {
    let enrollments = store.enrollment_summaries()?;
    let classifier_enrollments = store.classifier_enrollments()?;
    let positive_counts = store.classifier_enrollment_counts()?;
    let mut classes = Vec::with_capacity(EventType::ALL.len());
    for class in EventType::ALL {
        let takes = positive_takes(&enrollments, class);
        let status = class_status_with_count(
            positive_counts.get(&class).copied().unwrap_or(0) as usize,
            &takes,
        );
        classes.push(ClassTraining {
            class,
            status,
            takes,
        });
    }
    let negative_count = classifier_enrollments
        .iter()
        .filter(|enrollment| enrollment.is_negative)
        .count();
    Ok((classes, negative_count))
}

/// What to remove from stored training.
#[derive(Debug, Clone, Copy)]
pub enum Deletion {
    One(i64),
    Class(EventType),
    Negatives,
    All,
}

/// Remove enrollments per `what`, returning how many rows were removed.
pub fn delete(store: &Store, what: Deletion) -> Result<usize> {
    match what {
        Deletion::One(id) => Ok(store.delete_enrollment(id)?.removed as usize),
        Deletion::Class(class) => store.delete_enrollments_for_class(class),
        // Event feedback is one canonical unit. The legacy "forget reports"
        // action must remove the whole unit rather than leaving a correction's
        // positive half behind after deleting only its negative half.
        Deletion::Negatives => {
            let feedback = crate::flag::clear_all_feedback(store)?;
            Ok(feedback.groups_changed + store.delete_negative_enrollments()?)
        }
        Deletion::All => {
            let feedback = crate::flag::clear_all_feedback(store)?;
            Ok(feedback.groups_changed + store.delete_all_enrollments()?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sinus_core::classify::embed::BandHeuristicEmbedder;
    use sinus_core::pipeline::PipelineConfig;
    use sinus_core::synth;

    fn pipeline() -> StreamingPipeline<BandHeuristicEmbedder> {
        StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder)
    }

    /// A clean tone loud enough for `loudest_patch` to select, long enough to
    /// cover one full analysis patch.
    fn take_signal() -> Vec<f32> {
        synth::sine(TEACH_TAKE_SAMPLES, SAMPLE_RATE, 300.0, 0.6)
    }

    #[test]
    fn take_buffer_discards_countdown_and_keeps_exactly_one_take() {
        let mut buf = TakeBuffer::new(EventType::Sniffle, Some(-55.0));
        assert!(!buf.push(&vec![0.1; TEACH_COUNTDOWN_SAMPLES - 1]));
        assert!(buf.samples().is_empty());
        assert!(buf.push(&[0.2, 0.3]));
        assert_eq!(buf.samples(), &[0.3]);

        assert!(!buf.push(&vec![0.4; TEACH_TAKE_SAMPLES + 100]));
        assert!(buf.is_complete());
        assert_eq!(buf.samples().len(), TEACH_TAKE_SAMPLES);
    }

    #[test]
    fn first_take_has_no_baseline_to_score_against() {
        let store = Store::open_in_memory().unwrap();
        let pipeline = pipeline();

        let result = enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
        assert_eq!(result.examples, 1);
        assert!(result.similarity < 0.0);

        let stored = store.enrollments().unwrap();
        assert_eq!(stored.len(), 1);
        assert!(stored[0].similarity.is_none());
        assert!(stored[0].separation.is_none());
    }

    #[test]
    fn second_take_scores_against_the_first() {
        let store = Store::open_in_memory().unwrap();
        let pipeline = pipeline();

        enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
        let result = enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();

        assert_eq!(result.examples, 2);
        assert!(result.similarity >= 0.0);

        let stored = store.enrollments().unwrap();
        let second = &stored[1];
        assert_eq!(second.similarity, Some(result.similarity));
        assert_eq!(second.separation, Some(result.separation));
    }

    #[test]
    fn class_status_transitions_as_takes_accumulate() {
        let store = Store::open_in_memory().unwrap();
        let pipeline = pipeline();

        let status_of = |store: &Store| {
            let (classes, _) = training_snapshot(store).unwrap();
            classes
                .into_iter()
                .find(|c| c.class == EventType::Hawk)
                .unwrap()
                .status
        };

        assert_eq!(status_of(&store), ClassStatus::Untrained);

        enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
        assert_eq!(status_of(&store), ClassStatus::Inactive { needed: 2 });

        enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
        assert_eq!(status_of(&store), ClassStatus::Inactive { needed: 1 });

        enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
        // Three identical takes score a near-perfect repeat similarity against
        // each other with no competing class enrolled, so the class reads ready.
        assert_eq!(status_of(&store), ClassStatus::Ready);
    }

    #[test]
    fn readiness_follows_most_scored_takes_not_the_latest_one() {
        // Status after recording takes with these (similarity, separation) scores.
        let status = |scores: &[Option<(f32, f32)>]| {
            let store = Store::open_in_memory().unwrap();
            for score in scores {
                store
                    .add_enrollment_with_quality(
                        EventType::Hawk,
                        &[1.0, 0.0],
                        false,
                        score.map(|(similarity, _)| similarity),
                        score.map(|(_, separation)| separation),
                    )
                    .unwrap();
            }
            class_status(&store.enrollment_summaries().unwrap())
        };
        let good = Some((GOOD_SIMILARITY, GOOD_SEPARATION));
        let unlike = Some((0.2, 0.5));
        let ambiguous = Some((0.9, 0.0));

        // One good final take does not redeem poor ones, on either measure.
        assert_eq!(status(&[None, unlike, good]), ClassStatus::Active);
        assert_eq!(status(&[None, ambiguous, good]), ClassStatus::Active);
        assert_eq!(
            status(&[None, unlike, unlike, unlike, good]),
            ClassStatus::Active
        );
        // Nor does one poor final take undo a good set.
        assert_eq!(status(&[None, good, good, unlike]), ClassStatus::Ready);
        // More good takes always get there.
        assert_eq!(status(&[None, unlike, good, good]), ClassStatus::Ready);
        // Takes from before scores were recorded prove nothing either way.
        assert_eq!(status(&[None, None, None]), ClassStatus::Active);
        assert_eq!(status(&[None, good]), ClassStatus::Inactive { needed: 1 });
    }

    /// The verdict shown after a recording and the class badge read the same rule.
    #[test]
    fn take_result_agrees_with_the_class_badge() {
        let store = Store::open_in_memory().unwrap();
        let pipeline = pipeline();
        let badge = |store: &Store| {
            let (classes, _) = training_snapshot(store).unwrap();
            classes
                .iter()
                .find(|c| c.class == EventType::Hawk)
                .unwrap()
                .status
        };
        // Two poor takes on record, then clean ones until the majority is good.
        for _ in 0..2 {
            store
                .add_enrollment_with_quality(EventType::Hawk, &[1.0], false, Some(0.1), Some(0.0))
                .unwrap();
        }
        let mut verdicts = Vec::new();
        for _ in 0..5 {
            let result =
                enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
            assert_eq!(result.status, badge(&store));
            verdicts.push(result.is_good());
        }
        assert_eq!(verdicts.first(), Some(&false));
        assert_eq!(verdicts.last(), Some(&true));
    }

    #[test]
    fn deleting_a_class_leaves_others_untouched() {
        let store = Store::open_in_memory().unwrap();
        let pipeline = pipeline();

        enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
        enroll_take(&store, &pipeline, EventType::Hawk, &take_signal(), None).unwrap();
        enroll_take(
            &store,
            &pipeline,
            EventType::SnortSuck,
            &take_signal(),
            None,
        )
        .unwrap();

        let removed = delete(&store, Deletion::Class(EventType::Hawk)).unwrap();
        assert_eq!(removed, 2);

        let remaining = store.enrollments().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].enrollment.class, EventType::SnortSuck);
    }

    /// Loudness is measured on the window that was embedded, against the floor
    /// from before the take, without changing which embedding is stored.
    #[test]
    fn a_take_records_the_embedded_windows_snr_and_device() {
        let store = Store::open_in_memory().unwrap();
        let pipeline = pipeline();
        // One 50 ms click is the loudest hop, but the sustained tone after it
        // is the loudest window — and does not contain the click.
        let mut samples = synth::white_noise(TEACH_TAKE_SAMPLES, 0.001, 1);
        samples[..800].fill(0.9);
        let tone = synth::sine(16_000 * 3 / 2, SAMPLE_RATE, 300.0, 0.5);
        samples[24_000..].copy_from_slice(&tone);

        let result =
            enroll_take(&store, &pipeline, EventType::Hawk, &samples, Some(-50.0)).unwrap();
        let peak = result.peak_dbfs.unwrap();
        assert!((peak - -9.03).abs() < 0.1, "0.5 sine RMS, got {peak}");
        assert!(peak_dbfs(&samples).unwrap() > peak + 5.0);
        assert_eq!(result.peak_snr_db, Some(peak + 50.0));

        let stored = &store.enrollments().unwrap()[0];
        assert_eq!(stored.peak_dbfs, result.peak_dbfs);
        assert_eq!(stored.peak_snr_db, result.peak_snr_db);
        assert_eq!(
            stored.capture_device_id,
            Some(crate::settings::ensure_device_id(&store))
        );
        let expected = pipeline
            .embed_patch(&loudest_patch(&samples).unwrap(), true)
            .unwrap();
        assert_eq!(stored.enrollment.embedding, expected);
    }

    /// The embedded window ends 25 ms into a hop; sound there is measured too.
    #[test]
    fn peak_includes_a_partial_last_hop() {
        let mut samples = vec![0.01; 15_600];
        samples[15_200..].fill(0.5);
        let expected = 20.0 * 0.5f32.log10();
        assert!((peak_dbfs(&samples).unwrap() - expected).abs() < 1e-3);
        assert_eq!(peak_dbfs(&samples[..799]), None);
    }

    /// An unknown floor yields no SNR and otherwise the same training result.
    #[test]
    fn a_take_without_a_floor_scores_identically() {
        let run = |floor| {
            let store = Store::open_in_memory().unwrap();
            let results = [EventType::Hawk, EventType::Cough, EventType::Hawk].map(|class| {
                enroll_take(&store, &pipeline(), class, &take_signal(), floor).unwrap()
            });
            let scores = results.map(|r| (r.similarity.to_bits(), r.separation.to_bits()));
            let snrs = results.map(|r| r.peak_snr_db.is_some());
            (scores, snrs, store.classifier_enrollments().unwrap())
        };
        let (with, with_snr, with_examples) = run(Some(-50.0));
        let (without, without_snr, without_examples) = run(None);
        assert_eq!(with, without);
        assert_eq!((with_snr, without_snr), ([true; 3], [false; 3]));
        assert_eq!(
            format!("{with_examples:?}"),
            format!("{without_examples:?}")
        );
    }
}
