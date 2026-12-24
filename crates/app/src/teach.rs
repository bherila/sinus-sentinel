//! Teach-mode policy (SPEC §5 Phase B-lite): the recording countdown, take
//! scoring against the personalized matcher, and the per-class training status
//! shown in Settings. Owned here rather than in a platform shell because the
//! SwiftUI client needs identical scoring — a divergent reimplementation would
//! mislabel training quality (calling a class "ready" on one platform and not
//! the other) even though both read the same store.

use std::collections::HashMap;

use sinus_core::classify::embed::Embedder;
use sinus_core::classify::proto::PrototypeMatcher;
use sinus_core::classify::takes::{most_redundant, nearest_duplicate, Take};
use sinus_core::error::{Error, Result};
use sinus_core::mel::{loudest_patch, loudest_window};
use sinus_core::pipeline::StreamingPipeline;
use sinus_core::store::{EnrollmentInsert, EnrollmentSummary, Store, StoredEnrollment};
use sinus_core::types::{peak_snr_db, EventType, SAMPLE_RATE};

use crate::monitor::{PROTOTYPE_NEGATIVE_MARGIN, PROTOTYPE_SIM_THRESHOLD};

/// Silent lead-in before recording starts, giving the user a beat to react to
/// "get ready" before the mic starts counting toward the take.
pub const TEACH_COUNTDOWN_SAMPLES: usize = SAMPLE_RATE as usize;
/// Length of one recorded take.
pub const TEACH_TAKE_SAMPLES: usize = SAMPLE_RATE as usize * 3;
/// Takes needed before a personalized class is eligible to fire on its own,
/// near-duplicates counting once — matches `proto::MIN_POSITIVE_EXAMPLES`, kept as its own constant here so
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
    /// Positive examples of the class that count toward activation, this take
    /// included. Near-duplicate takes count once.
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
    /// What else saving it did, when it was not simply added.
    pub note: Option<TakeNote>,
}

/// What saving a take did beyond adding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeNote {
    /// It took the place of the earlier take it nearly repeats.
    ReplacedDuplicate,
    /// The class was full, so its most redundant earlier take was removed.
    ReplacedMostRedundant,
    /// An earlier take is nearly identical, so the two count as one example:
    /// the user kept both, or was not asked because their levels differ.
    CountsOnce,
}

impl TakeNote {
    /// How every shell words it, after the saved message.
    pub fn text(self) -> &'static str {
        match self {
            TakeNote::ReplacedDuplicate => "It replaced the earlier, nearly identical take.",
            TakeNote::ReplacedMostRedundant => {
                "This class was full, so its most redundant earlier take was removed."
            }
            TakeNote::CountsOnce => {
                "It and the nearly identical earlier take count as one example."
            }
        }
    }
}

impl TeachResult {
    /// Whether the class is trained with this take included. The class badge's
    /// own verdict rather than a second rule about this take alone, so the
    /// message after a recording cannot contradict the badge next to it.
    pub fn is_good(&self) -> bool {
        self.status == ClassStatus::Ready
    }
}

/// An embedded take, ready to store. Holds no audio: the samples are gone once
/// the embedding exists.
#[derive(Debug, Clone)]
struct RecordedTake {
    class: EventType,
    embedding: Vec<f32>,
    peak_dbfs: Option<f32>,
    peak_snr_db: Option<f32>,
    model_version: String,
}

/// A take that nearly repeats one already saved, held in memory until the user
/// decides. Nothing has been stored, so dropping it — dismissing the question,
/// starting another take, or quitting — leaves the training as it was. That is
/// the safe default: the earlier take already covers this sound.
#[derive(Debug, Clone)]
pub struct PendingTake {
    take: RecordedTake,
    duplicate_uuid: Vec<u8>,
    /// When the earlier take was recorded, RFC3339.
    pub duplicate_created_at: String,
    /// Cosine similarity to that take.
    pub similarity: f32,
    /// Whether replacing that take would leave an active class with too few
    /// examples to fire: the new take can also nearly repeat a third one.
    replacing_deactivates: bool,
}

impl PendingTake {
    pub fn class(&self) -> EventType {
        self.take.class
    }

    /// How every shell asks, above the keep/replace/discard buttons.
    pub fn question(&self) -> String {
        let warning = if self.replacing_deactivates {
            "Replacing the earlier take would turn off personalized detection for this class until \
             you add a more varied one. "
        } else {
            ""
        };
        format!(
            "This {} take is nearly identical to one you already saved (similarity {:.2}), so it \
             would not count as another example. {warning}Keep both, replace the earlier take, or \
             discard this one?",
            self.class().as_str().replace('_', " "),
            self.similarity
        )
    }
}

/// What to do with a [`PendingTake`]. Discarding needs no call: drop it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplicateChoice {
    /// Store it beside the earlier take; together they count as one example.
    KeepBoth,
    /// Store it and delete the earlier take.
    Replace,
}

/// What became of a recorded take.
#[derive(Debug, Clone)]
pub enum TakeOutcome {
    Saved(TeachResult),
    /// Not stored; answer with [`resolve_duplicate`].
    NearDuplicate(PendingTake),
}

/// Enroll one recorded take: pick its loudest analysis window, embed it, score
/// it against the existing prototypes, and store it — unless it nearly repeats
/// an earlier guided take of the class, which is the user's call to make. Does
/// not reload the live detector's prototypes — that needs
/// `&mut StreamingPipeline` and is the caller's job once the store write lands.
///
/// `room_floor_dbfs` must be the adaptive floor from *before* the take: a sound
/// held for the whole three seconds can itself be adopted as the room, which
/// would make a loud take look quiet. Pass `None` when the room is not known
/// yet, which leaves the take's dB over the room unrecorded. Loudness only tells
/// a careless repeat from a deliberate variation; it does not influence scoring.
pub fn enroll_take<E: Embedder>(
    store: &Store,
    pipeline: &StreamingPipeline<E>,
    class: EventType,
    samples: &[f32],
    room_floor_dbfs: Option<f32>,
) -> Result<TakeOutcome> {
    // Embed and measure the same window: the loudest hop of the whole take can
    // fall outside the patch that was selected.
    let no_window = || Error::Config("no complete analysis window captured".to_string());
    let window = loudest_window(samples).ok_or_else(no_window)?;
    let patch = loudest_patch(window).ok_or_else(no_window)?;
    let peak = peak_dbfs(window);
    let take = RecordedTake {
        class,
        embedding: pipeline.embed_patch(&patch, true)?,
        peak_dbfs: peak,
        peak_snr_db: peak_snr_db(peak, room_floor_dbfs),
        model_version: pipeline.backbone_version(),
    };

    match store.near_duplicate_take(class, &take.embedding, take.peak_snr_db)? {
        Some((earlier, similarity)) => {
            let active = |examples: i64| examples >= MIN_TAKES as i64;
            let counts = store.classifier_enrollment_counts()?;
            let after =
                store.classifier_count_after_replacing(class, &earlier.uuid, &take.embedding)?;
            Ok(TakeOutcome::NearDuplicate(PendingTake {
                replacing_deactivates: active(counts.get(&class).copied().unwrap_or(0))
                    && !active(after),
                take,
                duplicate_uuid: earlier.uuid,
                duplicate_created_at: earlier.created_at,
                similarity,
            }))
        }
        None => save_take(store, &take, None).map(TakeOutcome::Saved),
    }
}

/// Store a near-duplicate take the way the user chose. The earlier take may be
/// gone by now — removed here or replaced by another take — in which case this
/// one is simply added. As with [`enroll_take`], reloading the live detector is
/// the caller's job.
pub fn resolve_duplicate(
    store: &Store,
    pending: &PendingTake,
    choice: DuplicateChoice,
) -> Result<TeachResult> {
    save_take(
        store,
        &pending.take,
        Some((&pending.duplicate_uuid, choice)),
    )
}

/// Store a take. One saved take removes at most one other, and only here, when
/// the user records: a pull from the PHR never trims a class, so two devices
/// holding different sets cannot take turns deleting and re-adding rows. A class
/// already over the limit stops growing instead of losing takes in bulk.
fn save_take(
    store: &Store,
    take: &RecordedTake,
    duplicate: Option<(&[u8], DuplicateChoice)>,
) -> Result<TeachResult> {
    let class = take.class;
    let guided = store.guided_takes(class)?;
    let duplicate = duplicate.and_then(|(uuid, choice)| {
        let earlier = guided.iter().find(|stored| stored.uuid == uuid)?;
        Some((earlier, choice))
    });
    let policy = store.take_policy()?;
    let takes: Vec<Take<'_>> = guided.iter().map(StoredEnrollment::as_take).collect();
    // Without a level, so compared on what every device counts by.
    let incoming = Take {
        uuid: &[],
        embedding: &take.embedding,
        peak_snr_db: None,
    };
    let (removed, note) = match duplicate {
        Some((earlier, DuplicateChoice::Replace)) => {
            (Some(earlier), Some(TakeNote::ReplacedDuplicate))
        }
        _ if guided.len() >= policy.max_takes_per_class => {
            let index = most_redundant(&takes, incoming, &policy);
            (
                index.map(|index| &guided[index]),
                Some(TakeNote::ReplacedMostRedundant),
            )
        }
        _ => {
            let repeats = nearest_duplicate(&takes, incoming, &policy).is_some();
            (None, repeats.then_some(TakeNote::CountsOnce))
        }
    };

    let (similarity, separation) = match (duplicate, removed) {
        // Scoring against the very take being replaced would flatter this one.
        // It stands in for that take, so it inherits its scores.
        (Some((earlier, DuplicateChoice::Replace)), _) => (
            earlier.similarity.unwrap_or(-1.0),
            earlier.separation.unwrap_or(0.0),
        ),
        _ => score_embedding(store, class, &take.embedding)?,
    };
    // The very first take of a class has nothing to score against; leave the
    // quality columns null rather than recording a meaningless -1/0 pair that
    // would otherwise look like a real (and terrible) score.
    let quality = similarity >= 0.0;
    let device_id = crate::settings::ensure_device_id(store);
    let insert = EnrollmentInsert {
        class,
        embedding: &take.embedding,
        is_negative: false,
        similarity: quality.then_some(similarity),
        separation: quality.then_some(separation),
        peak_dbfs: take.peak_dbfs,
        peak_snr_db: take.peak_snr_db,
        capture_device_id: Some(&device_id),
        model_version: Some(&take.model_version),
        source_event_uuid: None,
        // Irrelevant for a positive take; scoping only governs how far a
        // negative's veto reaches.
        negative_scoped: false,
    };
    match removed {
        Some(stored) => store.replace_enrollment(stored.id, insert)?,
        None => store.add_enrollment_full(insert)?,
    };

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
        peak_dbfs: take.peak_dbfs,
        peak_snr_db: take.peak_snr_db,
        status: class_status(examples, &takes),
        note,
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

/// Status for one class from the examples that count toward activation and its
/// positive takes. Shared by the per-class badge, `training_snapshot` and
/// `TeachResult` so they cannot disagree.
///
/// `examples` must come from [`Store::classifier_enrollment_counts`], which the
/// matcher activates on, so a class never reads active while it cannot fire.
/// Counting `guided_takes` instead would count near-duplicates each.
///
/// A class with enough examples is ready once most of its scored takes are good.
/// The matcher uses every take, so the badge must reflect all of them: one good
/// take does not redeem a poor set, and one poor take does not undo a good one.
/// This is display policy only; it has no effect on what the matcher fires on.
fn class_status(examples: usize, guided_takes: &[EnrollmentSummary]) -> ClassStatus {
    if examples == 0 {
        return ClassStatus::Untrained;
    }
    if examples < MIN_TAKES {
        return ClassStatus::Inactive {
            needed: MIN_TAKES - examples,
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
        let status = class_status(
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

/// Class statuses for a shell that repaints continuously: working out which
/// takes are near-duplicates reads every embedding, so it is redone only when
/// the database has changed.
#[derive(Default)]
pub struct StatusCache {
    stamp: Option<(i64, i64)>,
    statuses: HashMap<EventType, ClassStatus>,
}

impl StatusCache {
    /// The same statuses [`training_snapshot`] reports.
    pub fn get(&mut self, store: &Store) -> Result<&HashMap<EventType, ClassStatus>> {
        // Taken before the read: a write landing in between leaves an old stamp,
        // which costs one more refresh rather than a stale badge.
        let stamp = store.change_stamp()?;
        if self.stamp != Some(stamp) {
            let (classes, _) = training_snapshot(store)?;
            self.statuses = classes.iter().map(|c| (c.class, c.status)).collect();
            self.stamp = Some(stamp);
        }
        Ok(&self.statuses)
    }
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
    use sinus_core::classify::embed::{BandHeuristicEmbedder, MockEmbedder, WindowFeatures};
    use sinus_core::classify::proto::MIN_POSITIVE_EXAMPLES;
    use sinus_core::classify::takes::{TEACH_DUPLICATE_SIMILARITY, TEACH_MAX_TAKES_PER_CLASS};
    use sinus_core::pipeline::PipelineConfig;
    use sinus_core::store::{EventFeedback, EventFeedbackState, RemoteEnrollment};
    use sinus_core::synth;

    fn pipeline() -> StreamingPipeline<BandHeuristicEmbedder> {
        StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder)
    }

    /// A clean tone loud enough for `loudest_patch` to select, long enough to
    /// cover one full analysis patch.
    fn take_signal() -> Vec<f32> {
        tone(300.0)
    }

    /// Tones this far apart embed well below the near-duplicate threshold.
    fn tone(hz: f32) -> Vec<f32> {
        synth::sine(TEACH_TAKE_SAMPLES, SAMPLE_RATE, hz, 0.6)
    }

    /// Enroll a take that is expected to be stored without asking.
    fn save(store: &Store, class: EventType, samples: &[f32], floor: Option<f32>) -> TeachResult {
        saved(enroll_take(store, &pipeline(), class, samples, floor).unwrap())
    }

    fn saved(outcome: TakeOutcome) -> TeachResult {
        match outcome {
            TakeOutcome::Saved(result) => result,
            TakeOutcome::NearDuplicate(pending) => panic!("asked instead: {}", pending.question()),
        }
    }

    fn duplicate(outcome: TakeOutcome) -> PendingTake {
        match outcome {
            TakeOutcome::Saved(result) => panic!("saved without asking: {result:?}"),
            TakeOutcome::NearDuplicate(pending) => pending,
        }
    }

    /// A Hawk take whose embedding points `degrees` from a reference direction
    /// and whose peak sits `snr` dB over the room, so a test can place it either
    /// side of a threshold. cos 11.4° is a near-duplicate, cos 11.6° is not.
    fn take_at(store: &Store, degrees: f32, snr: Option<f32>) -> TakeOutcome {
        let embedder = MockEmbedder {
            features: WindowFeatures {
                audioset_scores: None,
                embedding: vec![degrees.to_radians().cos(), degrees.to_radians().sin()],
                energy_peak: true,
            },
            version: "mock@0".to_string(),
        };
        let pipeline = StreamingPipeline::new(PipelineConfig::default(), embedder);
        let samples = take_signal();
        let floor = snr.map(|snr| peak_dbfs(&samples).unwrap() - snr);
        enroll_take(store, &pipeline, EventType::Hawk, &samples, floor).unwrap()
    }

    fn badge(store: &Store) -> ClassStatus {
        let (classes, _) = training_snapshot(store).unwrap();
        let hawk = classes.iter().find(|c| c.class == EventType::Hawk).unwrap();
        // What a repainting shell shows is the same thing.
        assert_eq!(
            StatusCache::default().get(store).unwrap()[&EventType::Hawk],
            hawk.status
        );
        hawk.status
    }

    /// Whether the live matcher can fire Hawk at all.
    fn detects_hawk(store: &Store) -> bool {
        let example = &store.guided_takes(EventType::Hawk).unwrap()[0];
        crate::monitor::prototypes_from_store(store)
            .unwrap()
            .unwrap()
            .best_match(&example.enrollment.embedding)
            .is_some()
    }

    /// A stored take as another device pulls it from the PHR.
    fn remote(row: &StoredEnrollment) -> RemoteEnrollment {
        RemoteEnrollment {
            uuid: row.uuid.clone(),
            class: row.enrollment.class,
            embedding: row.enrollment.embedding.clone(),
            is_negative: row.enrollment.is_negative,
            created_at: row.created_at.clone(),
            similarity: row.similarity,
            separation: row.separation,
            peak_dbfs: row.peak_dbfs,
            model_version: row.model_version.clone(),
            source_event_uuid: None,
            negative_scoped: false,
        }
    }

    /// A Hawk event confirmed on another device, as this one pulls it.
    fn confirmed_hawk(embedding: Vec<f32>) -> EventFeedback {
        EventFeedback {
            event_uuid: uuid::Uuid::new_v4().to_string(),
            original_class: EventType::Hawk,
            state: EventFeedbackState::Confirmed,
            target_class: None,
            embedding_dim: Some(embedding.len()),
            embedding: Some(embedding),
            model_version: None,
            peak_dbfs: None,
            mean_dbfs: None,
            noise_floor_dbfs: None,
            capture_device_id: None,
            actor_device_id: "other-device".into(),
            feedback_updated_at: "2026-07-01T09:00:00.000001Z".into(),
            synced_at: None,
            server_revision: 1,
        }
    }

    fn uuids(store: &Store) -> Vec<Vec<u8>> {
        let takes = store.guided_takes(EventType::Hawk).unwrap();
        takes.into_iter().map(|take| take.uuid).collect()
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

        let result = save(&store, EventType::Hawk, &take_signal(), None);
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

        save(&store, EventType::Hawk, &take_signal(), None);
        let result = save(&store, EventType::Hawk, &tone(200.0), None);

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
        assert_eq!(badge(&store), ClassStatus::Untrained);

        save(&store, EventType::Hawk, &take_signal(), None);
        assert_eq!(badge(&store), ClassStatus::Inactive { needed: 2 });

        save(&store, EventType::Hawk, &tone(200.0), None);
        assert_eq!(badge(&store), ClassStatus::Inactive { needed: 1 });

        save(&store, EventType::Hawk, &tone(600.0), None);
        // Each take repeats an earlier one closely enough, with no competing
        // class enrolled, so the class reads ready.
        assert_eq!(badge(&store), ClassStatus::Ready);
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
            let takes = store.enrollment_summaries().unwrap();
            class_status(takes.len(), &takes)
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
        // Two poor takes on record, then clean ones until the majority is good.
        for embedding in [[-1.0, 0.0], [0.0, -1.0]] {
            store
                .add_enrollment_with_quality(
                    EventType::Hawk,
                    &embedding,
                    false,
                    Some(0.1),
                    Some(0.0),
                )
                .unwrap();
        }
        let mut verdicts = Vec::new();
        for degrees in [45.0, 65.0, 85.0, 25.0, 5.0] {
            let result = saved(take_at(&store, degrees, None));
            assert_eq!(result.status, badge(&store));
            verdicts.push(result.is_good());
        }
        assert_eq!(verdicts.first(), Some(&false));
        assert_eq!(verdicts.last(), Some(&true));
    }

    #[test]
    fn deleting_a_class_leaves_others_untouched() {
        let store = Store::open_in_memory().unwrap();

        save(&store, EventType::Hawk, &take_signal(), None);
        save(&store, EventType::Hawk, &tone(600.0), None);
        // Another class may sound the same without being a near-duplicate.
        save(&store, EventType::SnortSuck, &take_signal(), None);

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

        let result = save(&store, EventType::Hawk, &samples, Some(-50.0));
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
            let results = [
                (EventType::Hawk, 300.0),
                (EventType::Cough, 300.0),
                (EventType::Hawk, 600.0),
            ]
            .map(|(class, hz)| save(&store, class, &tone(hz), floor));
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

    /// With no near-duplicate and no full class, everything must be exactly what
    /// it was before either existed: scores, rows, counts and matching.
    #[test]
    fn distinct_takes_behave_exactly_as_without_the_checks() {
        let store = Store::open_in_memory().unwrap();
        // The store as the previous release left it: score, then insert.
        let before = Store::open_in_memory().unwrap();
        let pipeline = pipeline();
        let previous = |store: &Store| {
            PrototypeMatcher::from_enrollments(
                &store.classifier_enrollments().unwrap(),
                PROTOTYPE_SIM_THRESHOLD,
                PROTOTYPE_NEGATIVE_MARGIN,
            )
        };
        for target in [&store, &before] {
            target
                .add_enrollment(EventType::Cough, &[1.0; 1024], true)
                .unwrap();
        }

        for (class, hz) in [
            (EventType::Hawk, 300.0),
            (EventType::Hawk, 600.0),
            (EventType::SnortSuck, 300.0),
            (EventType::Hawk, 1000.0),
            (EventType::SnortSuck, 2000.0),
            (EventType::Hawk, 4000.0),
            (EventType::SnortSuck, 4000.0),
        ] {
            let samples = tone(hz);
            let result = save(&store, class, &samples, Some(-50.0));

            let embedding = pipeline
                .embed_patch(&loudest_patch(&samples).unwrap(), true)
                .unwrap();
            let (similarity, separation) = score_embedding(&before, class, &embedding).unwrap();
            let scored = similarity >= 0.0;
            before
                .add_enrollment_with_quality(
                    class,
                    &embedding,
                    false,
                    scored.then_some(similarity),
                    scored.then_some(separation),
                )
                .unwrap();
            let raw = before.enrollment_counts().unwrap()[&class] as usize;

            assert_eq!(result.note, None);
            assert_eq!(result.examples, raw);
            assert_eq!(result.similarity.to_bits(), similarity.to_bits());
            assert_eq!(result.separation.to_bits(), separation.to_bits());

            let rows = |store: &Store| {
                let rows = store.enrollments().unwrap().into_iter();
                rows.map(|r| format!("{:?} {:?} {:?}", r.enrollment, r.similarity, r.separation))
                    .collect::<Vec<_>>()
            };
            assert_eq!(rows(&store), rows(&before));
            let matcher = store
                .prototype_matcher(PROTOTYPE_SIM_THRESHOLD, PROTOTYPE_NEGATIVE_MARGIN)
                .unwrap()
                .unwrap();
            assert_eq!(format!("{matcher:?}"), format!("{:?}", previous(&before)));
        }
        assert!(store.pending_enrollment_deletions(10).unwrap().is_empty());
    }

    #[test]
    fn a_near_duplicate_is_asked_about_and_not_stored() {
        let store = Store::open_in_memory().unwrap();
        saved(take_at(&store, 0.0, Some(20.0)));
        // Either side of the similarity threshold, then of the SNR one.
        saved(take_at(&store, 11.6, Some(20.0)));
        let louder = saved(take_at(&store, -11.4, Some(23.5)));
        // Not worth a question, but it does not count as another example, on
        // this device or on one that cannot know the level.
        assert_eq!(louder.note, Some(TakeNote::CountsOnce));
        assert_eq!(louder.examples, 2);
        let before = uuids(&store);
        let status = badge(&store);

        let pending = duplicate(take_at(&store, -10.0, Some(22.0)));
        assert_eq!(pending.class(), EventType::Hawk);
        assert!((pending.similarity - 1.4f32.to_radians().cos()).abs() < 1e-5);
        assert_eq!(
            pending.duplicate_created_at,
            store.guided_takes(EventType::Hawk).unwrap()[2].created_at
        );
        assert!(pending.question().contains("hawk"));
        // Unknown loudness on either side leaves similarity to decide.
        duplicate(take_at(&store, -11.4, None));

        // Dropping the pending takes is all that discarding, dismissing and
        // quitting do.
        drop(pending);
        assert_eq!(uuids(&store), before);
        assert_eq!(badge(&store), status);
        assert!(store.pending_enrollment_deletions(10).unwrap().is_empty());
    }

    #[test]
    fn keeping_both_stores_the_take_without_advancing_activation() {
        let store = Store::open_in_memory().unwrap();
        saved(take_at(&store, 0.0, None));
        for kept in 1..=4 {
            let pending = duplicate(take_at(&store, kept as f32, None));
            let result = resolve_duplicate(&store, &pending, DuplicateChoice::KeepBoth).unwrap();
            assert_eq!(result.note, Some(TakeNote::CountsOnce));
            assert_eq!(result.examples, 1);
            assert_eq!(result.status, ClassStatus::Inactive { needed: 2 });
            assert_eq!(badge(&store), result.status);
            assert_eq!(uuids(&store).len(), 1 + kept);
            assert!(!detects_hawk(&store));
        }
        saved(take_at(&store, 40.0, None));
        assert!(!detects_hawk(&store));
        assert_eq!(saved(take_at(&store, 80.0, None)).examples, 3);
        assert_eq!(badge(&store), ClassStatus::Ready);
        assert!(detects_hawk(&store));
    }

    /// Near-duplication is not transitive, so replacing one take can make the new
    /// one repeat a third. The question says so exactly when that stops detection.
    #[test]
    fn the_question_warns_when_replacing_would_deactivate_the_class() {
        // Taught angles, confirmed events, the new take, whether to warn.
        let cases: [(&[f32], usize, f32, bool); 5] = [
            // 11 is nearest to 12, but repeats 0 as well.
            (&[0.0, 12.0, 24.0], 0, 11.0, true),
            // Confirmed events count toward staying active, either way.
            (&[0.0, 12.0], 1, 11.0, true),
            (&[0.0, 12.0, 24.0], 1, 11.0, false),
            // 13 repeats only the take it would replace.
            (&[0.0, 12.0, 40.0], 0, 13.0, false),
            // Nothing to switch off.
            (&[0.0, 12.0], 0, 11.0, false),
        ];
        for (taught, events, degrees, warns) in cases {
            let store = Store::open_in_memory().unwrap();
            for &earlier in taught {
                saved(take_at(&store, earlier, None));
            }
            for _ in 0..events {
                store
                    .reconcile_feedback(&[confirmed_hawk(vec![1.0, 0.0])], None)
                    .unwrap();
            }
            let was_active = !matches!(badge(&store), ClassStatus::Inactive { .. });

            let pending = duplicate(take_at(&store, degrees, None));
            let question = pending.question();
            let similarity = pending.similarity;
            let warning = "Replacing the earlier take would turn off personalized detection for \
                           this class until you add a more varied one. ";
            assert_eq!(
                question,
                format!(
                    "This hawk take is nearly identical to one you already saved (similarity \
                     {similarity:.2}), so it would not count as another example. {}Keep both, \
                     replace the earlier take, or discard this one?",
                    if warns { warning } else { "" }
                ),
                "{taught:?} + {events}, then {degrees}"
            );

            // And it is right about what replacing does.
            resolve_duplicate(&store, &pending, DuplicateChoice::Replace).unwrap();
            let is_active = !matches!(badge(&store), ClassStatus::Inactive { .. });
            assert_eq!(was_active && !is_active, warns);
            assert_eq!(detects_hawk(&store), is_active);
        }
    }

    #[test]
    fn replacing_swaps_the_earlier_take_through_the_delete_path() {
        let store = Store::open_in_memory().unwrap();
        saved(take_at(&store, 0.0, Some(20.0)));
        saved(take_at(&store, 40.0, Some(20.0)));
        let before = store.guided_takes(EventType::Hawk).unwrap();
        let synced = before[1].uuid.clone();
        store
            .mark_enrollments_synced(std::slice::from_ref(&synced))
            .unwrap();

        let pending = duplicate(take_at(&store, 43.0, Some(21.0)));
        let result = resolve_duplicate(&store, &pending, DuplicateChoice::Replace).unwrap();
        assert_eq!(result.note, Some(TakeNote::ReplacedDuplicate));
        assert_eq!(result.examples, 2);

        let after = store.guided_takes(EventType::Hawk).unwrap();
        assert_eq!(after.len(), 2);
        assert_eq!(after[0].uuid, before[0].uuid);
        assert!((after[1].peak_snr_db.unwrap() - 21.0).abs() < 1e-3);
        // It stands in for the take it replaced instead of scoring against it.
        assert_eq!(after[1].similarity, before[1].similarity);
        assert!(after[1].similarity.unwrap() < 0.8);
        // The PHR had the old take, so its removal still has to get there.
        assert_eq!(store.pending_enrollment_deletions(10).unwrap(), [synced]);
        assert_eq!(store.pending_enrollments(10).unwrap().len(), 2);
    }

    #[test]
    fn replacing_a_take_that_is_already_gone_just_adds() {
        let store = Store::open_in_memory().unwrap();
        saved(take_at(&store, 0.0, None));
        for choice in [DuplicateChoice::Replace, DuplicateChoice::KeepBoth] {
            let pending = duplicate(take_at(&store, 1.0, None));
            delete(&store, Deletion::Class(EventType::Hawk)).unwrap();
            let result = resolve_duplicate(&store, &pending, choice).unwrap();
            assert_eq!(result.note, None);
            assert!(result.similarity < 0.0);
            assert_eq!(uuids(&store).len(), 1);
        }
    }

    /// Takes stored before near-duplicates were handled count by the same rule,
    /// in the matcher and the badge alike.
    #[test]
    fn already_stored_near_duplicates_count_once() {
        let store = Store::open_in_memory().unwrap();
        let add = |x: f32, y: f32| {
            store
                .add_enrollment(EventType::Hawk, &[x, y], false)
                .unwrap()
        };
        for _ in 0..5 {
            add(1.0, 0.0);
        }
        assert_eq!(badge(&store), ClassStatus::Inactive { needed: 2 });
        assert!(!detects_hawk(&store));
        add(0.7, 0.7);
        add(0.0, 1.0);
        assert_eq!(badge(&store), ClassStatus::Active);
        assert!(detects_hawk(&store));
        assert_eq!(uuids(&store).len(), 7, "counting deletes nothing");
    }

    #[test]
    fn thresholds_come_from_settings() {
        let store = Store::open_in_memory().unwrap();
        saved(take_at(&store, 0.0, None));
        store
            .setting_set(TEACH_DUPLICATE_SIMILARITY, "0.9")
            .unwrap();
        duplicate(take_at(&store, 25.0, None));
        saved(take_at(&store, 27.0, None));
        assert_eq!(badge(&store), ClassStatus::Inactive { needed: 1 });

        // Off: identical takes are stored, and each counts.
        store.setting_set(TEACH_DUPLICATE_SIMILARITY, "1").unwrap();
        saved(take_at(&store, 0.0, None));
        assert_eq!(badge(&store), ClassStatus::Ready);
        store
            .setting_set(TEACH_DUPLICATE_SIMILARITY, "0.98")
            .unwrap();
        assert_eq!(badge(&store), ClassStatus::Inactive { needed: 1 });
    }

    /// Fill Hawk to a cap of four: 0, 40, 60 and 100 degrees.
    fn full_store() -> Store {
        let store = Store::open_in_memory().unwrap();
        store.setting_set(TEACH_MAX_TAKES_PER_CLASS, "4").unwrap();
        for degrees in [0.0, 40.0, 60.0, 100.0] {
            assert_eq!(saved(take_at(&store, degrees, None)).note, None);
        }
        store
    }

    #[test]
    fn a_full_class_trades_its_most_redundant_take() {
        let store = full_store();
        let before = uuids(&store);
        store.mark_enrollments_synced(&before).unwrap();
        let result = saved(take_at(&store, 150.0, None));
        assert_eq!(result.note, Some(TakeNote::ReplacedMostRedundant));
        assert_eq!(result.examples, 4);

        // 40 and 60 are the closest pair, and one of the two went.
        let after = uuids(&store);
        assert_eq!(after.len(), 4);
        let gone: Vec<_> = before.iter().filter(|b| !after.contains(b)).collect();
        assert_eq!(gone.len(), 1);
        assert!(before[1..3].contains(gone[0]));
        assert_eq!(
            store.pending_enrollment_deletions(10).unwrap(),
            [gone[0].clone()]
        );

        // Replacing a near-duplicate needs no further room.
        let pending = duplicate(take_at(&store, 1.0, None));
        let result = resolve_duplicate(&store, &pending, DuplicateChoice::Replace).unwrap();
        assert_eq!(result.note, Some(TakeNote::ReplacedDuplicate));
        assert_eq!(uuids(&store).len(), 4);
        // Keeping it does, and gives up its near-identical twin.
        let pending = duplicate(take_at(&store, 2.0, None));
        let result = resolve_duplicate(&store, &pending, DuplicateChoice::KeepBoth).unwrap();
        assert_eq!(result.note, Some(TakeNote::ReplacedMostRedundant));
        assert_eq!(result.examples, 4);
        assert_eq!(uuids(&store).len(), 4);
    }

    /// Other classes and suppressions do not fill a class.
    #[test]
    fn only_guided_takes_of_the_class_fill_it() {
        let store = full_store();
        store
            .add_enrollment(EventType::Hawk, &[0.0, -1.0], true)
            .unwrap();
        save(&store, EventType::Cough, &take_signal(), None);
        store.setting_set(TEACH_MAX_TAKES_PER_CLASS, "5").unwrap();
        assert_eq!(saved(take_at(&store, 150.0, None)).note, None);
        assert_eq!(store.enrollments().unwrap().len(), 7);
    }

    /// Two devices at the cap exchange takes until nothing is left to send. Only
    /// recording removes anything, one row at a time, so they settle.
    #[test]
    fn devices_at_the_cap_do_not_trade_deletions() {
        let (a, b) = (full_store(), Store::open_in_memory().unwrap());
        b.setting_set(TEACH_MAX_TAKES_PER_CLASS, "4").unwrap();
        // The PHR's rows, by uuid.
        let mut server = std::collections::BTreeMap::new();
        // One flush in the sync engine's order. Returns how much it moved.
        let mut flush = |store: &Store| {
            let pushed = store.pending_enrollments(100).unwrap();
            let gone = store.pending_enrollment_deletions(100).unwrap();
            for row in &pushed {
                server.insert(row.uuid.clone(), remote(row));
                store
                    .mark_enrollments_synced(std::slice::from_ref(&row.uuid))
                    .unwrap();
            }
            for uuid in &gone {
                server.remove(uuid);
            }
            store.purge_enrollments(&gone).unwrap();
            let pulled = server
                .values()
                .filter(|remote| store.upsert_remote_enrollment(remote).unwrap())
                .count();
            pushed.len() + gone.len() + pulled
        };

        flush(&a);
        assert_eq!(flush(&b), 4, "b inherits a's takes");
        // Both record while full, so each now holds a take the other lacks.
        saved(take_at(&a, 150.0, None));
        saved(take_at(&b, 200.0, None));
        for store in [&a, &b, &a] {
            flush(store);
        }
        let settled = (uuids(&a), uuids(&b));
        for _ in 0..3 {
            assert_eq!(flush(&a) + flush(&b), 0, "nothing left to trade");
        }
        assert_eq!((uuids(&a), uuids(&b)), settled);

        // A pull put a over its cap. The next take still removes exactly one.
        let held = uuids(&a).len();
        assert!(held > 4);
        saved(take_at(&a, 250.0, None));
        assert_eq!(uuids(&a).len(), held);
        assert_eq!(a.pending_enrollment_deletions(100).unwrap().len(), 1);
    }

    /// The same examples must activate the same classes on every device. One
    /// that received them, in any order, knows neither the takes' levels nor the
    /// order they were made in, and an example may have another embedding size.
    #[test]
    fn every_device_counts_the_same_examples_alike() {
        let recorder = Store::open_in_memory().unwrap();
        for (degrees, snr) in [(0.0, Some(10.0)), (3.0, Some(30.0)), (18.0, None)] {
            saved(take_at(&recorder, degrees, snr));
        }
        let takes = recorder.guided_takes(EventType::Hawk).unwrap();
        let feedback = [vec![1.0, 0.0], vec![1.0; 7]].map(confirmed_hawk);
        recorder.reconcile_feedback(&feedback, None).unwrap();

        // The takes at 0 and 3 degrees are one, whatever their levels; feedback
        // counts as itself even where it repeats a take.
        let counts = recorder.classifier_enrollment_counts().unwrap();
        assert_eq!(counts[&EventType::Hawk], 3);
        assert!(detects_hawk(&recorder));
        for start in 0..5 {
            for step in [1, 2, 3, 4] {
                let receiver = Store::open_in_memory().unwrap();
                for arrival in (0..5).map(|i| (start + i * step) % 5) {
                    match takes.get(arrival) {
                        Some(row) => {
                            assert!(receiver.upsert_remote_enrollment(&remote(row)).unwrap())
                        }
                        None => {
                            let document = &feedback[arrival - takes.len()];
                            receiver
                                .reconcile_feedback(std::slice::from_ref(document), None)
                                .unwrap();
                        }
                    }
                }
                assert_eq!(receiver.classifier_enrollment_counts().unwrap(), counts);
                assert!(detects_hawk(&receiver));
            }
        }
    }

    #[test]
    fn the_status_cache_follows_every_writer() {
        let dir = std::env::temp_dir().join(format!("sinus-status-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.db");
        let (ours, theirs) = (Store::open(&path).unwrap(), Store::open(&path).unwrap());
        let mut cache = StatusCache::default();
        let mut hawk = || cache.get(&ours).unwrap()[&EventType::Hawk];

        assert_eq!(hawk(), ClassStatus::Untrained);
        theirs
            .add_enrollment(EventType::Hawk, &[1.0, 0.0], false)
            .unwrap();
        assert_eq!(hawk(), ClassStatus::Inactive { needed: 2 });
        ours.add_enrollment(EventType::Hawk, &[0.0, 1.0], false)
            .unwrap();
        assert_eq!(hawk(), ClassStatus::Inactive { needed: 1 });
        drop((ours, theirs));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn ui_and_matcher_agree_on_the_activation_threshold() {
        assert_eq!(MIN_TAKES, MIN_POSITIVE_EXAMPLES);
    }
}
