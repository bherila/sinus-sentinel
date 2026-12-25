//! Few-shot personalized matcher (SPEC §5 Phase B-lite). The user enrolls their own
//! `hawk` / `nose_blow` / `snort_suck` (and personalized native) examples; each is
//! stored as its 1024-d YAMNet embedding. At runtime, nearest-example cosine
//! similarity preserves multimodal sounds better than one averaged centroid; the
//! winner must clear a threshold and beat competing classes/enrolled negatives.
//! No training loop — updates are instant.

use std::collections::HashMap;

use crate::classify::everyday::EverydaySounds;
use crate::classify::loudness::LoudnessProfiles;
use crate::types::EventType;

/// A personalized class stays inactive until it has enough independent examples
/// to avoid turning one unusual sound (or a bit of speech) into a broad template.
pub const MIN_POSITIVE_EXAMPLES: usize = 3;

/// A window this cosine-similar to an applicable enrolled negative is vetoed,
/// along every path including the native YAMNet one, not just personalized
/// prototypes. Deliberately tighter than the personalized accept threshold so
/// one report suppresses near-repeats of the same sound without swallowing
/// genuinely different events. See [`PrototypeMatcher::vetoes`] for what spares a
/// window this close.
///
/// Which negatives apply depends on how they were enrolled — see
/// [`Enrollment::negative_scoped`].
pub const NEGATIVE_VETO_THRESHOLD: f32 = 0.80;

/// The similarity it takes instead to veto a detection scoring at least
/// [`CONFIDENT_DETECTION`]. Different people's coughs, sneezes, laughs and sighs
/// are often 0.80 to 0.90 alike, so at the lower threshold a handful of reports
/// silences most clear coughs and sneezes too. False alarms score lower, so most
/// repeats of one still meet the lower threshold.
pub const CONFIDENT_NEGATIVE_VETO_THRESHOLD: f32 = 0.90;

/// The confidence from which [`CONFIDENT_NEGATIVE_VETO_THRESHOLD`] applies.
pub const CONFIDENT_DETECTION: f32 = 0.60;

/// How closely a window must follow what is particular to a taught class: the
/// cosine similarity between the two once the part both share with everyday sounds
/// is taken out ([`EverydaySounds::remainder`]).
///
/// The nearest-example similarity alone does not tell a taught sound from an
/// unrelated one, and does worse the more examples there are to be near to. This
/// compares against the class as a whole, so more examples only sharpen it.
pub const DISTINCT_THRESHOLD: f32 = 0.22;

/// From this similarity to an example a window is a repeat of that very sound, so
/// it matches even if the example is unlike the rest of its class. It also means a
/// class always recognizes every example it was given.
pub const SAME_SOUND_THRESHOLD: f32 = 0.90;

/// How closely a window that the native head gives another label must follow the
/// taught class instead: this, plus [`OVERRULE_PER_CONFIDENCE`] times the native
/// score. The surer the native head, the clearer the match has to be, or a taught
/// sniff takes over real coughs and sneezes.
pub const OVERRULE_BASE: f32 = 0.30;
pub const OVERRULE_PER_CONFIDENCE: f32 = 0.40;

/// L2-normalize a vector (returns zeros if the input is all-zero).
pub(crate) fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm <= f32::EPSILON {
        return vec![0.0; v.len()];
    }
    v.iter().map(|&x| x / norm).collect()
}

/// Cosine similarity between two vectors (assumes equal length).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let na = normalize(a);
    let nb = normalize(b);
    na.iter().zip(&nb).map(|(x, y)| x * y).sum()
}

/// A class prototype: the mean of the enrolled (normalized) embeddings.
#[derive(Debug, Clone)]
pub struct Prototype {
    pub class: EventType,
    pub centroid: Vec<f32>,
    /// Examples counted toward [`MIN_POSITIVE_EXAMPLES`].
    pub examples: usize,
}

/// One enrolled example.
#[derive(Debug, Clone)]
pub struct Enrollment {
    pub class: EventType,
    pub embedding: Vec<f32>,
    pub is_negative: bool,
    /// How far a negative reaches.
    ///
    /// A plain false-positive report ("that wasn't a cough — it wasn't anything")
    /// is **unscoped**: it suppresses the sound under every label, because a
    /// borderline sound that YAMNet wobbles between cough/sneeze/throat-clearing
    /// would otherwise just re-fire under a sibling label.
    ///
    /// A negative enrolled as half of a *correction* is **scoped** to `class`:
    /// there is a positive for the corrected class carrying the same embedding,
    /// and an unscoped veto would suppress that too — silencing the sound
    /// entirely, which is worse than the original mistake.
    ///
    /// Ignored when `is_negative` is false.
    pub negative_scoped: bool,
}

/// The prototype matcher.
#[derive(Debug, Clone)]
pub struct PrototypeMatcher {
    prototypes: Vec<Prototype>,
    /// Normalized positives retained for nearest-example matching. A centroid can
    /// blur a multimodal class, such as a short sniff and a longer inhale.
    positives: Vec<(EventType, Vec<f32>)>,
    /// Normalized negative embeddings, each paired with the class it suppresses
    /// — `None` meaning "every class" (see [`Enrollment::negative_scoped`]).
    negatives: Vec<(Option<EventType>, Vec<f32>)>,
    /// Minimum cosine similarity to accept a match.
    pub sim_threshold: f32,
    /// The best-class similarity must beat the nearest negative by this margin.
    /// The same margin is required over the runner-up positive class so similar
    /// nasal sounds do not get forced into an arbitrary enrolled label.
    pub negative_margin: f32,
    /// How loud the enrolled classes usually are on this device. Carried here so
    /// it is replaced together with the examples it was learned from; matching
    /// itself never reads it.
    loudness: LoudnessProfiles,
    /// Present when the embeddings are from a backbone it is known for. Without it
    /// a class is matched on the nearest example alone.
    everyday: Option<&'static EverydaySounds>,
    /// What is particular to each class: the mean direction of its examples with
    /// the everyday part taken out of each.
    particular: Vec<(EventType, Vec<f32>)>,
}

impl PrototypeMatcher {
    /// Build a matcher from enrolled examples. Positive examples are normalized
    /// and retained for nearest-example matching; class centroids are also kept
    /// for counts/inspection. Negatives are stored individually for the
    /// must-beat-negative gate.
    pub fn from_enrollments(
        enrollments: &[Enrollment],
        sim_threshold: f32,
        negative_margin: f32,
    ) -> Self {
        use std::collections::BTreeMap;
        let mut sums: BTreeMap<&'static str, (EventType, Vec<f32>, usize)> = BTreeMap::new();
        let mut positives = Vec::new();
        let mut negatives = Vec::new();

        for e in enrollments {
            if e.is_negative {
                let scope = e.negative_scoped.then_some(e.class);
                negatives.push((scope, normalize(&e.embedding)));
                continue;
            }
            let norm = normalize(&e.embedding);
            positives.push((e.class, norm.clone()));
            let entry = sums
                .entry(e.class.as_str())
                .or_insert_with(|| (e.class, vec![0.0; norm.len()], 0));
            if entry.1.len() != norm.len() {
                // Skip mismatched-dimension enrollments defensively.
                continue;
            }
            for (acc, x) in entry.1.iter_mut().zip(&norm) {
                *acc += x;
            }
            entry.2 += 1;
        }

        let prototypes = sums
            .into_values()
            .map(|(class, sum, count)| Prototype {
                class,
                centroid: normalize(&sum), // mean direction
                examples: count,
            })
            .collect();

        PrototypeMatcher {
            prototypes,
            positives,
            negatives,
            sim_threshold,
            negative_margin,
            loudness: LoudnessProfiles::default(),
            everyday: None,
            particular: Vec::new(),
        }
    }

    /// Tell taught sounds from everyday ones. The pipeline attaches what is known
    /// about its own backbone, so nothing that builds a matcher has to.
    pub fn with_everyday_sounds(mut self, everyday: Option<&'static EverydaySounds>) -> Self {
        self.everyday = everyday;
        self.particular = everyday.map_or_else(Vec::new, |everyday| {
            let of_class = |class: EventType| {
                // f64, so that the order the examples are stored in, which differs
                // between devices, does not show in the f32 result.
                let mut sum: Vec<f64> = Vec::new();
                for (_, example) in self.positives.iter().filter(|(c, _)| *c == class) {
                    let rest = everyday.remainder(example).unwrap_or_default();
                    sum.resize(rest.len().max(sum.len()), 0.0);
                    for (acc, x) in sum.iter_mut().zip(rest) {
                        *acc += f64::from(x);
                    }
                }
                normalize(&sum.into_iter().map(|x| x as f32).collect::<Vec<_>>())
            };
            self.prototypes
                .iter()
                .map(|prototype| (prototype.class, of_class(prototype.class)))
                .collect()
        });
        self
    }

    /// Replace how many examples each class counts toward activation. Every
    /// example still takes part in matching. [`crate::store::Store`] supplies
    /// counts in which near-duplicate takes are one example.
    pub fn with_example_counts(mut self, counts: &HashMap<EventType, i64>) -> Self {
        for prototype in &mut self.prototypes {
            if let Some(count) = counts.get(&prototype.class) {
                prototype.examples = *count as usize;
            }
        }
        self
    }

    /// Attach the loudness profiles learned from the same enrollments.
    pub fn with_loudness_profiles(mut self, loudness: LoudnessProfiles) -> Self {
        self.loudness = loudness;
        self
    }

    pub fn loudness_profiles(&self) -> &LoudnessProfiles {
        &self.loudness
    }

    pub fn is_empty(&self) -> bool {
        !self
            .prototypes
            .iter()
            .any(|prototype| prototype.examples >= MIN_POSITIVE_EXAMPLES)
    }

    pub fn prototypes(&self) -> &[Prototype] {
        &self.prototypes
    }

    /// Similarity of an embedding to every prototype, in prototype order.
    pub fn similarities(&self, embedding: &[f32]) -> Vec<(EventType, f32)> {
        self.prototypes
            .iter()
            .map(|prototype| {
                let similarity = self.nearest_positive(embedding, prototype.class);
                (prototype.class, similarity)
            })
            .collect()
    }

    /// [`similarities`](Self::similarities) for the classes with enough examples
    /// to fire ([`MIN_POSITIVE_EXAMPLES`]) — the ones a match is contested by.
    pub fn active_similarities(&self, embedding: &[f32]) -> Vec<(EventType, f32)> {
        let mut similarities = self.similarities(embedding);
        similarities.retain(|(class, _)| {
            self.prototypes.iter().any(|prototype| {
                prototype.class == *class && prototype.examples >= MIN_POSITIVE_EXAMPLES
            })
        });
        similarities
    }

    /// Cosine similarity to the nearest negative that applies to `class` — an
    /// unscoped one (a plain false-positive report) or one scoped to this class
    /// (half of a correction). −1 if none applies.
    pub fn nearest_negative(&self, embedding: &[f32], class: EventType) -> f32 {
        self.negatives
            .iter()
            .filter(|(scope, _)| scope.is_none_or(|scoped| scoped == class))
            .map(|(_, n)| cosine(n, embedding))
            .fold(-1.0f32, f32::max)
    }

    /// Cosine similarity to the nearest positive example of `class`, whether or
    /// not the class has enough of them to fire. −1 if it has none.
    fn nearest_positive(&self, embedding: &[f32], class: EventType) -> f32 {
        self.positives
            .iter()
            .filter(|(positive, _)| *positive == class)
            .map(|(_, example)| cosine(example, embedding))
            .fold(-1.0f32, f32::max)
    }

    /// Whether a window is close enough to a false positive reported *for this
    /// class* that it may not fire — along any path, native or personalized.
    /// `confidence` is the score it would fire with.
    ///
    /// A window nearer to something the user confirmed or taught as this class
    /// than to anything they reported is spared.
    ///
    /// - One example is enough. The window has already qualified on its own; the
    ///   example only has to say the report was about something else.
    /// - The example must be of *this* class. A correction stores the same
    ///   embedding as a negative for the wrong label and a positive for the right
    ///   one, and the latter must not revive the former.
    /// - It must be strictly nearer, so the reported sound itself stays vetoed
    ///   even if it was also confirmed.
    ///
    /// A match that clears its own gates beats its nearest negative by
    /// `negative_margin`, so it is always spared: [`best_match`](Self::best_match)
    /// never proposes what this then refuses.
    pub fn vetoes(&self, embedding: &[f32], class: EventType, confidence: f32) -> bool {
        let threshold = if confidence >= CONFIDENT_DETECTION {
            CONFIDENT_NEGATIVE_VETO_THRESHOLD
        } else {
            NEGATIVE_VETO_THRESHOLD
        };
        let negative = self.nearest_negative(embedding, class);
        negative >= threshold && self.nearest_positive(embedding, class) <= negative
    }

    /// Whether a window follows what is particular to `class` by at least
    /// `threshold`, or repeats one of its examples. Always true when everyday
    /// sounds are not known for these embeddings.
    fn is_distinct(
        &self,
        embedding: &[f32],
        class: EventType,
        similarity: f32,
        threshold: f32,
    ) -> bool {
        if similarity >= SAME_SOUND_THRESHOLD {
            return true;
        }
        let Some(rest) = self.everyday.map(|everyday| everyday.remainder(embedding)) else {
            return true;
        };
        self.particular
            .iter()
            .find(|(particular, _)| *particular == class)
            .zip(rest)
            .is_some_and(|((_, particular), rest)| cosine(particular, &rest) >= threshold)
    }

    /// Whether a match is clear enough to replace the label the native head gave
    /// the same window with this confidence.
    pub fn overrules(
        &self,
        embedding: &[f32],
        (class, similarity): (EventType, f32),
        native_confidence: f32,
    ) -> bool {
        let threshold = OVERRULE_BASE + OVERRULE_PER_CONFIDENCE * native_confidence;
        self.is_distinct(embedding, class, similarity, threshold)
    }

    /// Whether a class clears the similarity threshold, beats its nearest negative
    /// by the margin, and is told from everyday sounds.
    fn clears_own_gates(&self, embedding: &[f32], class: EventType, similarity: f32) -> bool {
        // Compared against negatives for *this* class only, so a correction's
        // negative (recorded against the wrong class) cannot block the positive
        // it was enrolled alongside.
        let neg = self.nearest_negative(embedding, class);
        similarity >= self.sim_threshold
            && similarity >= neg + self.negative_margin
            && self.is_distinct(embedding, class, similarity, DISTINCT_THRESHOLD)
    }

    /// Best matching class for an embedding, applying both gates: the similarity
    /// must clear `sim_threshold` and beat both the nearest same-class negative
    /// and the runner-up positive class by `negative_margin`. Returns `None` if
    /// nothing qualifies.
    pub fn best_match(&self, embedding: &[f32]) -> Option<(EventType, f32)> {
        let mut similarities = self.active_similarities(embedding);
        similarities.sort_by(|a, b| b.1.total_cmp(&a.1));
        let &(class, best) = similarities.first()?;
        let runner_up = similarities.get(1).map(|(_, sim)| *sim).unwrap_or(-1.0);
        (self.clears_own_gates(embedding, class, best) && best >= runner_up + self.negative_margin)
            .then_some((class, best))
    }

    /// Every active class that clears the threshold and its own negatives, in no
    /// particular order. Unlike [`best_match`](Self::best_match) this says
    /// nothing about whether the leader is clear of the runner-up, so on its own
    /// it is not grounds to fire.
    pub fn qualifying_matches(&self, embedding: &[f32]) -> Vec<(EventType, f32)> {
        let mut matches = self.active_similarities(embedding);
        matches.retain(|&(class, sim)| self.clears_own_gates(embedding, class, sim));
        matches
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a length-8 embedding from a small seed pattern, so clusters are easy
    /// to reason about.
    fn emb(pattern: [f32; 4]) -> Vec<f32> {
        vec![
            pattern[0], pattern[1], pattern[2], pattern[3], pattern[0], pattern[1], pattern[2],
            pattern[3],
        ]
    }

    fn matcher() -> PrototypeMatcher {
        let enrollments = vec![
            // Hawk cluster ≈ direction [1,0,0,0].
            Enrollment {
                class: EventType::Hawk,
                embedding: emb([1.0, 0.1, 0.0, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::Hawk,
                embedding: emb([0.9, 0.0, 0.1, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::Hawk,
                embedding: emb([1.0, 0.0, 0.1, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            // Nose-blow cluster ≈ direction [0,0,1,0].
            Enrollment {
                class: EventType::NoseBlow,
                embedding: emb([0.0, 0.1, 1.0, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::NoseBlow,
                embedding: emb([0.1, 0.0, 0.9, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::NoseBlow,
                embedding: emb([0.0, 0.0, 1.0, 0.1]),
                is_negative: false,
                negative_scoped: false,
            },
            // Negative (keyboard-like) ≈ direction [0,0,0,1].
            Enrollment {
                class: EventType::Hawk,
                embedding: emb([0.0, 0.0, 0.0, 1.0]),
                is_negative: true,
                negative_scoped: false,
            },
        ];
        PrototypeMatcher::from_enrollments(&enrollments, 0.6, 0.1)
    }

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn prototype_is_mean_direction_and_counts_examples() {
        let m = matcher();
        let hawk = m.prototypes().iter().find(|p| p.class == EventType::Hawk);
        assert_eq!(hawk.unwrap().examples, 3);
    }

    #[test]
    fn matches_nearest_prototype() {
        let m = matcher();
        let probe = emb([0.95, 0.05, 0.0, 0.0]); // near hawk
        assert_eq!(m.best_match(&probe).unwrap().0, EventType::Hawk);
        let probe = emb([0.0, 0.0, 1.0, 0.0]); // near nose-blow
        assert_eq!(m.best_match(&probe).unwrap().0, EventType::NoseBlow);
    }

    #[test]
    fn rejects_when_below_threshold() {
        let m = matcher();
        // Orthogonal-ish to every prototype.
        let probe = emb([0.0, 1.0, 0.0, 0.0]);
        assert!(m.best_match(&probe).is_none());
    }

    #[test]
    fn rejects_when_a_negative_is_closer() {
        let m = matcher();
        // Close to the negative [0,0,0,1]; must be rejected despite any weak
        // prototype similarity.
        let probe = emb([0.2, 0.0, 0.1, 0.95]);
        assert!(
            m.best_match(&probe).is_none(),
            "should be blocked by the nearest negative"
        );
    }

    #[test]
    fn veto_fires_only_near_a_negative() {
        let m = matcher();
        // Nearly identical to the negative enrolled against Hawk → vetoed.
        assert!(m.vetoes(&emb([0.0, 0.0, 0.05, 1.0]), EventType::Hawk, 0.99));
        // Similar-ish but below the veto threshold → not vetoed.
        assert!(!m.vetoes(&emb([1.0, 0.0, 0.0, 0.6]), EventType::Hawk, 0.99));
        // No negatives enrolled → never vetoes.
        let no_neg = PrototypeMatcher::from_enrollments(&[], 0.6, 0.1);
        assert!(!no_neg.vetoes(&emb([0.0, 0.0, 0.0, 1.0]), EventType::Hawk, 0.99));
    }

    /// A plain false-positive report is unscoped: it suppresses the sound under
    /// *every* label. Scoping it would just let a borderline sound re-fire as a
    /// sibling class, which is the regime YAMNet actually wobbles in.
    #[test]
    fn a_plain_false_positive_report_suppresses_every_class() {
        let m = matcher();
        let probe = emb([0.0, 0.0, 0.05, 1.0]);

        assert!(m.vetoes(&probe, EventType::Hawk, 0.99));
        assert!(
            m.vetoes(&probe, EventType::NoseBlow, 0.99),
            "an unscoped report must not be dodged by re-firing under another label"
        );
        assert!(m.vetoes(&probe, EventType::Cough, 0.99));
    }

    /// The negative half of a *correction* is scoped, because a positive for the
    /// corrected class carries the same embedding. An unscoped veto there would
    /// silence the sound entirely.
    #[test]
    fn a_scoped_negative_only_suppresses_its_own_class() {
        let sound = emb([0.0, 0.0, 0.05, 1.0]);
        let m = PrototypeMatcher::from_enrollments(
            &[Enrollment {
                class: EventType::Hawk,
                embedding: sound.clone(),
                is_negative: true,
                negative_scoped: true,
            }],
            0.6,
            0.1,
        );

        assert!(m.vetoes(&sound, EventType::Hawk, 0.99));
        assert!(
            !m.vetoes(&sound, EventType::NoseBlow, 0.99),
            "the corrected class must remain free to fire"
        );
    }

    /// End to end: recharacterizing a sound suppresses the wrong label without
    /// suppressing the corrected one.
    #[test]
    fn a_correction_leaves_the_corrected_class_matchable() {
        let sound = emb([0.3, 0.9, 0.1, 0.0]);

        let mut enrollments = vec![
            // The user said "that was not a cough" — scoped, because they also
            // said what it *was*.
            Enrollment {
                class: EventType::Cough,
                embedding: sound.clone(),
                is_negative: true,
                negative_scoped: true,
            },
        ];
        // ...it was a nose blow. Three takes so the class becomes active.
        enrollments.extend((0..MIN_POSITIVE_EXAMPLES).map(|_| Enrollment {
            class: EventType::NoseBlow,
            embedding: sound.clone(),
            is_negative: false,
            negative_scoped: false,
        }));

        let m = PrototypeMatcher::from_enrollments(&enrollments, 0.65, 0.05);

        assert!(
            m.vetoes(&sound, EventType::Cough, 0.99),
            "wrong label suppressed"
        );
        assert!(
            !m.vetoes(&sound, EventType::NoseBlow, 0.99),
            "corrected label must survive"
        );
        assert_eq!(
            m.best_match(&sound).map(|(class, _)| class),
            Some(EventType::NoseBlow),
            "the corrected class must still be matchable"
        );
    }

    /// Example whose cosine to the probe `[1, 0, 0]` is `similarity`.
    fn at(class: EventType, similarity: f32, is_negative: bool, scoped: bool) -> Enrollment {
        // Positives and negatives lie on different axes away from the probe.
        let off = (1.0 - similarity * similarity).sqrt();
        Enrollment {
            class,
            embedding: match is_negative {
                true => vec![similarity, off, 0.0],
                false => vec![similarity, 0.0, off],
            },
            is_negative,
            negative_scoped: scoped,
        }
    }

    const PROBE: [f32; 3] = [1.0, 0.0, 0.0];

    fn vetoed(enrollments: &[Enrollment], class: EventType, confidence: f32) -> bool {
        PrototypeMatcher::from_enrollments(enrollments, 0.65, 0.05)
            .vetoes(&PROBE, class, confidence)
    }

    /// With nothing confirmed, how sure the detection is decides how close a
    /// report has to be.
    #[test]
    fn a_confident_detection_needs_a_closer_report() {
        let report = |similarity| [at(EventType::Cough, similarity, true, false)];
        for (similarity, confidence, expected) in [
            (0.79, 0.35, false),
            (0.81, 0.35, true),
            (0.81, 0.59, true),
            (0.81, 0.60, false),
            (0.89, 0.95, false),
            (0.91, 0.95, true),
            (1.00, 1.00, true),
        ] {
            assert_eq!(
                vetoed(&report(similarity), EventType::Cough, confidence),
                expected,
                "{similarity} at {confidence}"
            );
        }
    }

    /// One confirmed example, too few for the class to match on its own, spares
    /// what it is nearer to than the report is, and nothing else.
    #[test]
    fn a_nearer_positive_of_the_class_spares_a_window() {
        let with = |positive| {
            [
                at(EventType::Cough, 0.92, true, false),
                at(EventType::Cough, positive, false, false),
            ]
        };
        for confidence in [0.35, 0.95] {
            assert!(!vetoed(&with(0.94), EventType::Cough, confidence));
            assert!(vetoed(&with(0.90), EventType::Cough, confidence));
        }
        assert!(
            vetoed(&with(0.94), EventType::Sneeze, 0.95),
            "a confirmed cough says nothing about a sneeze"
        );
    }

    /// A sound both confirmed and reported, say on two devices, stays silent.
    #[test]
    fn a_report_of_the_very_same_sound_beats_its_confirmation() {
        let same = [
            at(EventType::Cough, 1.0, true, false),
            at(EventType::Cough, 1.0, false, false),
        ];
        assert!(vetoed(&same, EventType::Cough, 0.99));
    }

    /// The positive half of a correction carries the embedding of the negative
    /// half. It must not bring the wrong label back, for that sound or a near
    /// repeat, while a real example of the wrong class still can.
    #[test]
    fn a_correction_does_not_undo_itself() {
        let correction = |similarity| {
            let positive = Enrollment {
                class: EventType::ThroatClearing,
                is_negative: false,
                ..at(EventType::Cough, similarity, true, true)
            };
            vec![at(EventType::Cough, similarity, true, true), positive]
        };
        for similarity in [0.92, 1.0] {
            let mut enrolled = correction(similarity);
            assert!(vetoed(&enrolled, EventType::Cough, 0.95));
            assert!(!vetoed(&enrolled, EventType::ThroatClearing, 0.95));
            enrolled.push(at(EventType::Cough, 0.95, false, false));
            assert_eq!(vetoed(&enrolled, EventType::Cough, 0.95), similarity > 0.95);
        }
    }

    /// The matcher's own negative gate and the veto agree: what one proposes the
    /// other never refuses, at any distance and confidence.
    #[test]
    fn a_match_that_clears_its_own_gates_is_never_vetoed() {
        let (mut matched, mut near_a_report) = (0, 0);
        for positive in (60..=100).map(|p| p as f32 / 100.0) {
            for negative in (60..=100).map(|n| n as f32 / 100.0) {
                for scoped in [false, true] {
                    let mut enrolled = vec![at(EventType::Hawk, negative, true, scoped)];
                    enrolled.extend(vec![
                        at(EventType::Hawk, positive, false, false);
                        MIN_POSITIVE_EXAMPLES
                    ]);
                    let m = PrototypeMatcher::from_enrollments(&enrolled, 0.65, 0.05);
                    for (class, similarity) in m.qualifying_matches(&PROBE) {
                        matched += 1;
                        near_a_report += usize::from(negative >= NEGATIVE_VETO_THRESHOLD);
                        assert!(
                            !m.vetoes(&PROBE, class, similarity),
                            "positive {positive}, negative {negative}"
                        );
                    }
                }
            }
        }
        assert!(matched > 1_000 && near_a_report > 100);
    }

    #[test]
    fn rejects_ambiguous_positive_classes() {
        let enrollments = [
            (EventType::Hawk, [1.0, 0.0, 0.0, 0.0]),
            (EventType::SnortSuck, [0.98, 0.2, 0.0, 0.0]),
        ]
        .into_iter()
        .flat_map(|(class, pattern)| {
            (0..MIN_POSITIVE_EXAMPLES).map(move |_| Enrollment {
                class,
                embedding: emb(pattern),
                is_negative: false,
                negative_scoped: false,
            })
        })
        .collect::<Vec<_>>();
        let matcher = PrototypeMatcher::from_enrollments(&enrollments, 0.6, 0.05);
        assert!(matcher.best_match(&emb([1.0, 0.1, 0.0, 0.0])).is_none());
    }

    #[test]
    fn nearest_example_preserves_a_multimodal_class() {
        let enrollments = vec![
            Enrollment {
                class: EventType::Sniffle,
                embedding: emb([1.0, 0.0, 0.0, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::Sniffle,
                embedding: emb([0.0, 1.0, 0.0, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::Sniffle,
                embedding: emb([0.05, 0.95, 0.0, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::Hawk,
                embedding: emb([0.0, 0.0, 1.0, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::Hawk,
                embedding: emb([0.0, 0.0, 1.0, 0.05]),
                is_negative: false,
                negative_scoped: false,
            },
            Enrollment {
                class: EventType::Hawk,
                embedding: emb([0.0, 0.05, 1.0, 0.0]),
                is_negative: false,
                negative_scoped: false,
            },
        ];
        let matcher = PrototypeMatcher::from_enrollments(&enrollments, 0.8, 0.1);
        assert_eq!(
            matcher.best_match(&emb([0.0, 1.0, 0.0, 0.0])),
            Some((EventType::Sniffle, 1.0))
        );
    }

    #[test]
    fn class_stays_inactive_until_three_positive_examples() {
        let matcher = PrototypeMatcher::from_enrollments(
            &[
                Enrollment {
                    class: EventType::Hawk,
                    embedding: emb([1.0, 0.0, 0.0, 0.0]),
                    is_negative: false,
                    negative_scoped: false,
                },
                Enrollment {
                    class: EventType::Hawk,
                    embedding: emb([0.9, 0.1, 0.0, 0.0]),
                    is_negative: false,
                    negative_scoped: false,
                },
            ],
            0.6,
            0.05,
        );

        assert!(matcher.is_empty());
        assert!(matcher.best_match(&emb([1.0, 0.0, 0.0, 0.0])).is_none());
    }

    #[test]
    fn qualifying_matches_apply_every_per_class_gate() {
        let take = |class, embedding: [f32; 4], is_negative| Enrollment {
            class,
            embedding: embedding.to_vec(),
            is_negative,
            negative_scoped: is_negative,
        };
        // The probe is [1, 0, 0, 0], so each class's cosine is its first entry.
        let mut enrollments = Vec::new();
        for _ in 0..MIN_POSITIVE_EXAMPLES {
            enrollments.push(take(EventType::Hawk, [0.8, 0.6, 0.0, 0.0], false));
            enrollments.push(take(
                EventType::NoseBlow,
                [0.7, 0.51f32.sqrt(), 0.0, 0.0],
                false,
            ));
            enrollments.push(take(EventType::SnortSuck, [0.6, 0.8, 0.0, 0.0], false));
            enrollments.push(take(
                EventType::Sneeze,
                [0.75, 0.0, 0.4375f32.sqrt(), 0.0],
                false,
            ));
        }
        // One short of active, however similar.
        for _ in 1..MIN_POSITIVE_EXAMPLES {
            enrollments.push(take(EventType::Cough, [1.0, 0.0, 0.0, 0.0], false));
        }
        // Scoped to sneeze and closer than its margin allows.
        enrollments.push(take(
            EventType::Sneeze,
            [0.72, 0.0, 0.0, 0.4816f32.sqrt()],
            true,
        ));
        let m = PrototypeMatcher::from_enrollments(&enrollments, 0.65, 0.05);

        let probe = [1.0, 0.0, 0.0, 0.0];
        let classes: Vec<_> = m.qualifying_matches(&probe).iter().map(|c| c.0).collect();
        // SnortSuck is under the raw threshold, Sneeze too near its negative,
        // Cough has too few examples.
        assert_eq!(classes, [EventType::Hawk, EventType::NoseBlow]);
        // The decision to fire at all still needs a clear leader.
        assert_eq!(m.best_match(&probe).unwrap().0, EventType::Hawk);
        let strict = PrototypeMatcher {
            negative_margin: 0.2,
            ..m
        };
        assert!(strict.best_match(&probe).is_none());
    }

    fn everyday() -> &'static EverydaySounds {
        EverydaySounds::for_model("yamnet-test").unwrap()
    }

    fn taught(class: EventType, embedding: &[f32]) -> Enrollment {
        Enrollment {
            class,
            embedding: embedding.to_vec(),
            is_negative: false,
            negative_scoped: false,
        }
    }

    /// An unrelated sound is similar to a taught one on the whole, but not in what
    /// is particular to it.
    #[test]
    fn a_match_must_be_told_from_everyday_sounds() {
        let take = taught(EventType::Hawk, &everyday().example(1.0));
        let plain = PrototypeMatcher::from_enrollments(&vec![take; 3], 0.65, 0.05);
        let m = plain.clone().with_everyday_sounds(Some(everyday()));
        let (unrelated, alike) = (everyday().example(0.15), everyday().example(0.35));

        let (class, similarity) = plain.best_match(&unrelated).unwrap();
        assert_eq!(class, EventType::Hawk);
        assert!((0.74..0.76).contains(&similarity), "{similarity}");
        assert_eq!(m.best_match(&unrelated), None);
        assert!(m.qualifying_matches(&unrelated).is_empty());
        // The score of a match that stands is the one it always was.
        assert_eq!(m.best_match(&alike), plain.best_match(&alike));
        assert!(m.best_match(&alike).is_some());

        // Another backbone's embeddings: nearest example only.
        let unknown = m.with_everyday_sounds(None);
        assert_eq!(unknown.best_match(&unrelated), plain.best_match(&unrelated));
        assert!(unknown.overrules(&unrelated, (class, similarity), 1.0));
    }

    /// So no example a user gave is dead weight, whatever the others are like.
    #[test]
    fn a_class_recognizes_each_of_its_examples() {
        let odd = everyday().example(-1.0);
        let mut enrollments = vec![taught(EventType::Hawk, &everyday().example(1.0)); 5];
        enrollments.push(taught(EventType::Hawk, &odd));
        let m = PrototypeMatcher::from_enrollments(&enrollments, 0.65, 0.05)
            .with_everyday_sounds(Some(everyday()));
        assert_eq!(m.best_match(&odd).unwrap().0, EventType::Hawk);
        assert!(m.overrules(&odd, (EventType::Hawk, 1.0), 1.0));
        // Near it, but a sound of its own, and unlike the class as a whole.
        assert_eq!(m.best_match(&everyday().example(-0.5)), None);
    }

    /// Devices pull the same examples in different orders.
    #[test]
    fn what_is_particular_to_a_class_does_not_depend_on_example_order() {
        let mut enrollments: Vec<_> = (0..40)
            .map(|i| {
                let mut embedding = everyday().example(1.0 - i as f32 / 20.0);
                embedding[i * 7] += 0.1;
                taught(EventType::Hawk, &embedding)
            })
            .collect();
        let particular = |enrollments: &[Enrollment]| {
            PrototypeMatcher::from_enrollments(enrollments, 0.65, 0.05)
                .with_everyday_sounds(Some(everyday()))
                .particular
        };
        let one_way = particular(&enrollments);
        enrollments.reverse();
        assert_eq!(particular(&enrollments), one_way);
        enrollments.rotate_left(13);
        assert_eq!(particular(&enrollments), one_way);
    }
}
