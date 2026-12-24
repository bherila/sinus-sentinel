//! Few-shot personalized matcher (SPEC §5 Phase B-lite). The user enrolls their own
//! `hawk` / `nose_blow` / `snort_suck` (and personalized native) examples; each is
//! stored as its 1024-d YAMNet embedding. At runtime, nearest-example cosine
//! similarity preserves multimodal sounds better than one averaged centroid; the
//! winner must clear a threshold and beat competing classes/enrolled negatives.
//! No training loop — updates are instant.

use std::collections::HashMap;

use crate::classify::loudness::LoudnessProfiles;
use crate::types::EventType;

/// A personalized class stays inactive until it has enough independent examples
/// to avoid turning one unusual sound (or a bit of speech) into a broad template.
pub const MIN_POSITIVE_EXAMPLES: usize = 3;

/// A window this cosine-similar to an applicable enrolled negative is vetoed,
/// along every path including the native YAMNet one, not just personalized
/// prototypes. Deliberately tighter than the personalized accept threshold so
/// one report suppresses near-repeats of the same sound without swallowing
/// genuinely different events.
///
/// Which negatives apply depends on how they were enrolled — see
/// [`Enrollment::negative_scoped`].
pub const NEGATIVE_VETO_THRESHOLD: f32 = 0.80;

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
        }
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
                let similarity = self
                    .positives
                    .iter()
                    .filter(|(class, _)| *class == prototype.class)
                    .map(|(_, example)| cosine(example, embedding))
                    .fold(-1.0f32, f32::max);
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

    /// Whether a window is close enough to a false positive reported *for this
    /// class* that it may not fire — along any path, native or personalized.
    pub fn vetoes(&self, embedding: &[f32], class: EventType) -> bool {
        self.nearest_negative(embedding, class) >= NEGATIVE_VETO_THRESHOLD
    }

    /// Whether a class clears the similarity threshold and beats its nearest
    /// negative by the margin.
    fn clears_own_gates(&self, embedding: &[f32], class: EventType, similarity: f32) -> bool {
        // Compared against negatives for *this* class only, so a correction's
        // negative (recorded against the wrong class) cannot block the positive
        // it was enrolled alongside.
        let neg = self.nearest_negative(embedding, class);
        similarity >= self.sim_threshold && similarity >= neg + self.negative_margin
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
        assert!(m.vetoes(&emb([0.0, 0.0, 0.05, 1.0]), EventType::Hawk));
        // Similar-ish but below the veto threshold → not vetoed.
        assert!(!m.vetoes(&emb([1.0, 0.0, 0.0, 0.6]), EventType::Hawk));
        // No negatives enrolled → never vetoes.
        let no_neg = PrototypeMatcher::from_enrollments(&[], 0.6, 0.1);
        assert!(!no_neg.vetoes(&emb([0.0, 0.0, 0.0, 1.0]), EventType::Hawk));
    }

    /// A plain false-positive report is unscoped: it suppresses the sound under
    /// *every* label. Scoping it would just let a borderline sound re-fire as a
    /// sibling class, which is the regime YAMNet actually wobbles in.
    #[test]
    fn a_plain_false_positive_report_suppresses_every_class() {
        let m = matcher();
        let probe = emb([0.0, 0.0, 0.05, 1.0]);

        assert!(m.vetoes(&probe, EventType::Hawk));
        assert!(
            m.vetoes(&probe, EventType::NoseBlow),
            "an unscoped report must not be dodged by re-firing under another label"
        );
        assert!(m.vetoes(&probe, EventType::Cough));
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

        assert!(m.vetoes(&sound, EventType::Hawk));
        assert!(
            !m.vetoes(&sound, EventType::NoseBlow),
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

        assert!(m.vetoes(&sound, EventType::Cough), "wrong label suppressed");
        assert!(
            !m.vetoes(&sound, EventType::NoseBlow),
            "corrected label must survive"
        );
        assert_eq!(
            m.best_match(&sound).map(|(class, _)| class),
            Some(EventType::NoseBlow),
            "the corrected class must still be matchable"
        );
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
}
