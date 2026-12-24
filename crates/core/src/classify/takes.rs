//! Redundancy among guided Teach takes (SPEC §5 Phase B-lite).
//!
//! Recording the same sound over and over adds rows without adding information,
//! so near-duplicate takes count once toward activation, and a full class gives
//! up its most redundant take rather than an arbitrary one. Examples derived
//! from event feedback are outside this module: each belongs to one canonical
//! feedback document and always counts as itself.

use std::cmp::Ordering;

use super::proto::{normalize, MIN_POSITIVE_EXAMPLES};

/// Settings row overriding [`TakePolicy::duplicate_similarity`].
pub const TEACH_DUPLICATE_SIMILARITY: &str = "teach_duplicate_similarity";
/// Settings row overriding [`TakePolicy::duplicate_snr_db`].
pub const TEACH_DUPLICATE_SNR_DB: &str = "teach_duplicate_snr_db";
/// Settings row overriding [`TakePolicy::max_takes_per_class`].
pub const TEACH_MAX_TAKES_PER_CLASS: &str = "teach_max_takes_per_class";

pub const DEFAULT_DUPLICATE_SIMILARITY: f32 = 0.98;
pub const DEFAULT_DUPLICATE_SNR_DB: f32 = 3.0;
pub const DEFAULT_MAX_TAKES_PER_CLASS: usize = 50;

/// When two takes are the same take twice, and how many a class may hold.
/// Device-local; read through [`crate::store::Store::take_policy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TakePolicy {
    /// Two takes are near-duplicates when their cosine similarity is strictly
    /// above this. `1.0` turns near-duplicate handling off.
    pub duplicate_similarity: f32,
    /// ...and their peak SNRs differ by at most this many dB. A take without an
    /// SNR (legacy, or pulled from another device) is judged on similarity alone.
    pub duplicate_snr_db: f32,
    /// Guided takes per class at which saving one more removes the most
    /// redundant existing one.
    pub max_takes_per_class: usize,
}

impl Default for TakePolicy {
    fn default() -> Self {
        TakePolicy {
            duplicate_similarity: DEFAULT_DUPLICATE_SIMILARITY,
            duplicate_snr_db: DEFAULT_DUPLICATE_SNR_DB,
            max_takes_per_class: DEFAULT_MAX_TAKES_PER_CLASS,
        }
    }
}

impl TakePolicy {
    /// Build from settings rows. A missing, malformed or out-of-range value
    /// falls back to its default, except that a cap below the activation
    /// threshold is raised to it: a class must always be able to activate.
    pub fn from_settings(get: impl Fn(&str) -> Option<String>) -> Self {
        let number = |key, valid: std::ops::RangeInclusive<f32>, default| {
            get(key)
                .and_then(|value| value.trim().parse::<f32>().ok())
                .filter(|value| valid.contains(value))
                .unwrap_or(default)
        };
        TakePolicy {
            duplicate_similarity: number(
                TEACH_DUPLICATE_SIMILARITY,
                0.0..=1.0,
                DEFAULT_DUPLICATE_SIMILARITY,
            ),
            duplicate_snr_db: number(
                TEACH_DUPLICATE_SNR_DB,
                0.0..=f32::MAX,
                DEFAULT_DUPLICATE_SNR_DB,
            ),
            max_takes_per_class: get(TEACH_MAX_TAKES_PER_CLASS)
                .and_then(|value| value.trim().parse::<usize>().ok())
                .map_or(DEFAULT_MAX_TAKES_PER_CLASS, |max| {
                    max.max(MIN_POSITIVE_EXAMPLES)
                }),
        }
    }

    pub fn is_near_duplicate(
        &self,
        similarity: f32,
        snr_a: Option<f32>,
        snr_b: Option<f32>,
    ) -> bool {
        // Rounding can put the cosine of identical vectors just above 1, so
        // "off" is tested on the threshold rather than on the comparison.
        self.duplicate_similarity < 1.0
            && similarity > self.duplicate_similarity
            && snr_a
                .zip(snr_b)
                .is_none_or(|(a, b)| (a - b).abs() <= self.duplicate_snr_db)
    }
}

/// What redundancy is judged on.
#[derive(Debug, Clone, Copy)]
pub struct Take<'a> {
    /// The take's identity on every device, used only to break ties so that all
    /// of them reach the same answer.
    pub uuid: &'a [u8],
    pub embedding: &'a [f32],
    pub peak_snr_db: Option<f32>,
}

/// How many of `takes` count toward activation: as many as can be picked with no
/// two of them near-duplicates of each other.
///
/// Up to [`MIN_POSITIVE_EXAMPLES`], the only part that decides whether a class
/// may fire, this is exact. It therefore depends on neither the order of `takes`
/// nor a choice of cluster centres, and recording another take can never lower
/// it — unlike merging everything reachable through a chain of near-duplicates,
/// where one take in the middle could fuse two distinct ones. Beyond that the
/// count is informational and greedy: takes with the fewest near-duplicates
/// first, ties by uuid. Without near-duplicates it is simply `takes.len()`.
pub fn independent_takes(takes: &[Take<'_>], policy: &TakePolicy) -> usize {
    let all: Vec<usize> = (0..takes.len()).collect();
    Comparison::new(takes, policy).independent(&all)
}

/// The nearest near-duplicate of `candidate` among `takes`, with its similarity.
pub fn nearest_duplicate(
    takes: &[Take<'_>],
    candidate: Take<'_>,
    policy: &TakePolicy,
) -> Option<(usize, f32)> {
    let candidate_direction = normalize(candidate.embedding);
    takes
        .iter()
        .enumerate()
        .map(|(index, take)| {
            let similarity = dot(&normalize(take.embedding), &candidate_direction);
            (index, similarity, take.peak_snr_db)
        })
        .filter(|&(_, similarity, snr)| {
            policy.is_near_duplicate(similarity, snr, candidate.peak_snr_db)
        })
        .map(|(index, similarity, _)| (index, similarity))
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Which of `takes` to give up so that `incoming` fits, keeping the rest as
/// varied as possible. `None` only when there is nothing to give up.
///
/// In order of preference: a take the class does not need to stay active, one
/// that has a near-duplicate, then the one most similar to its nearest
/// neighbour — compared on the next-nearest when that ties, as it always does
/// between the two members of the closest pair.
pub fn most_redundant(
    takes: &[Take<'_>],
    incoming: Take<'_>,
    policy: &TakePolicy,
) -> Option<usize> {
    let with_incoming: Vec<Take<'_>> = takes.iter().copied().chain([incoming]).collect();
    let comparison = Comparison::new(&with_incoming, policy);
    let existing: Vec<usize> = (0..takes.len()).collect();
    let needed = comparison.independent(&existing).min(MIN_POSITIVE_EXAMPLES);

    existing
        .iter()
        .map(|&index| {
            let others: Vec<usize> = (0..with_incoming.len()).filter(|&i| i != index).collect();
            let expendable = comparison.independent(&others) >= needed;
            let duplicated = others.iter().any(|&i| comparison.duplicate[index][i]);
            let mut nearest: Vec<f32> = others
                .iter()
                .map(|&i| comparison.similarity[index][i])
                .collect();
            nearest.sort_by(|a, b| b.total_cmp(a));
            (index, (expendable, duplicated), nearest)
        })
        .max_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal))
                .then_with(|| takes[b.0].uuid.cmp(takes[a.0].uuid))
        })
        .map(|(index, ..)| index)
}

/// Every pair of takes, compared once.
struct Comparison<'a> {
    uuids: Vec<&'a [u8]>,
    similarity: Vec<Vec<f32>>,
    duplicate: Vec<Vec<bool>>,
}

impl<'a> Comparison<'a> {
    fn new(takes: &[Take<'a>], policy: &TakePolicy) -> Self {
        let directions: Vec<Vec<f32>> = takes.iter().map(|t| normalize(t.embedding)).collect();
        let mut similarity = vec![vec![-1.0; takes.len()]; takes.len()];
        let mut duplicate = vec![vec![false; takes.len()]; takes.len()];
        for a in 0..takes.len() {
            for b in 0..a {
                let value = dot(&directions[a], &directions[b]);
                let same =
                    policy.is_near_duplicate(value, takes[a].peak_snr_db, takes[b].peak_snr_db);
                (similarity[a][b], similarity[b][a]) = (value, value);
                (duplicate[a][b], duplicate[b][a]) = (same, same);
            }
        }
        Comparison {
            uuids: takes.iter().map(|take| take.uuid).collect(),
            similarity,
            duplicate,
        }
    }

    /// See [`independent_takes`].
    fn independent(&self, members: &[usize]) -> usize {
        let mut order = members.to_vec();
        order.sort_by_cached_key(|&i| {
            let duplicates = members.iter().filter(|&&j| self.duplicate[i][j]).count();
            (duplicates, self.uuids[i])
        });
        let mut counted: Vec<usize> = Vec::new();
        for i in order {
            if !counted.iter().any(|&j| self.duplicate[i][j]) {
                counted.push(i);
            }
        }
        let mut count = counted.len();
        while count < MIN_POSITIVE_EXAMPLES && self.has_independent(members, count + 1) {
            count += 1;
        }
        count
    }

    /// Whether `size` of `members` can be picked with no near-duplicate pair.
    fn has_independent(&self, members: &[usize], size: usize) -> bool {
        size == 0
            || members.iter().enumerate().any(|(position, &i)| {
                let rest: Vec<usize> = members[position + 1..]
                    .iter()
                    .copied()
                    .filter(|&j| !self.duplicate[i][j])
                    .collect();
                self.has_independent(&rest, size - 1)
            })
    }
}

/// Dot product of two unit vectors, or −1 (nothing alike) when they come from
/// backbones with different embedding sizes.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return -1.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit vector `degrees` from the x axis: cosine is cos(angle between).
    fn at(degrees: f32) -> Vec<f32> {
        vec![degrees.to_radians().cos(), degrees.to_radians().sin()]
    }

    /// Similarity-only takes at these angles, with uuids in list order.
    fn count(degrees: &[f32]) -> usize {
        count_with(
            &degrees.iter().map(|d| (*d, None)).collect::<Vec<_>>(),
            &TakePolicy::default(),
        )
    }

    fn count_with(spec: &[(f32, Option<f32>)], policy: &TakePolicy) -> usize {
        with_takes(spec, |takes| independent_takes(takes, policy))
    }

    fn with_takes<T>(spec: &[(f32, Option<f32>)], run: impl FnOnce(&[Take<'_>]) -> T) -> T {
        let rows: Vec<_> = spec
            .iter()
            .enumerate()
            .map(|(i, (degrees, snr))| ([i as u8], at(*degrees), *snr))
            .collect();
        let takes: Vec<_> = rows
            .iter()
            .map(|(uuid, embedding, snr)| Take {
                uuid,
                embedding,
                peak_snr_db: *snr,
            })
            .collect();
        run(&takes)
    }

    #[test]
    fn near_duplicates_need_similarity_above_and_snr_within_the_thresholds() {
        let policy = TakePolicy::default();
        let above = f32::from_bits(0.98f32.to_bits() + 1);
        assert!(!policy.is_near_duplicate(0.98, None, None));
        assert!(policy.is_near_duplicate(above, None, None));

        assert!(policy.is_near_duplicate(above, Some(20.0), Some(23.0)));
        assert!(!policy.is_near_duplicate(above, Some(20.0), Some(23.01)));
        assert!(!policy.is_near_duplicate(above, Some(23.01), Some(20.0)));
        // Without both SNRs only similarity can speak.
        assert!(policy.is_near_duplicate(above, Some(20.0), None));
        assert!(policy.is_near_duplicate(above, None, Some(90.0)));
        // An SNR match never rescues a dissimilar pair.
        assert!(!policy.is_near_duplicate(0.9, Some(20.0), Some(20.0)));
    }

    #[test]
    fn settings_override_each_threshold_and_bad_values_fall_back() {
        let policy = |key: &'static str, value: &'static str| {
            TakePolicy::from_settings(|asked| (asked == key).then(|| value.to_string()))
        };
        let default = TakePolicy::default();
        assert_eq!(TakePolicy::from_settings(|_| None), default);
        assert_eq!(
            policy(TEACH_DUPLICATE_SIMILARITY, "0.9").duplicate_similarity,
            0.9
        );
        assert_eq!(policy(TEACH_DUPLICATE_SNR_DB, "6").duplicate_snr_db, 6.0);
        assert_eq!(
            policy(TEACH_MAX_TAKES_PER_CLASS, "25").max_takes_per_class,
            25
        );
        for (key, value) in [
            (TEACH_DUPLICATE_SIMILARITY, "1.5"),
            (TEACH_DUPLICATE_SIMILARITY, "NaN"),
            (TEACH_DUPLICATE_SIMILARITY, "strict"),
            (TEACH_DUPLICATE_SNR_DB, "-1"),
            (TEACH_DUPLICATE_SNR_DB, "inf"),
            (TEACH_MAX_TAKES_PER_CLASS, "-5"),
            (TEACH_MAX_TAKES_PER_CLASS, ""),
        ] {
            assert_eq!(policy(key, value), default, "{key}={value:?}");
        }
        // A smaller cap could keep a class inactive forever.
        assert_eq!(
            policy(TEACH_MAX_TAKES_PER_CLASS, "1").max_takes_per_class,
            MIN_POSITIVE_EXAMPLES
        );
        // 1.0 turns it off even for identical takes.
        let off = policy(TEACH_DUPLICATE_SIMILARITY, "1");
        assert_eq!(count_with(&[(0.0, None); 3], &off), 3);
    }

    // cos 11.4° ≈ 0.9803 is a near-duplicate; cos 11.6° ≈ 0.9796 is not.
    #[test]
    fn near_duplicates_count_once() {
        assert_eq!(count(&[]), 0);
        assert_eq!(count(&[0.0, 0.0, 0.0, 0.0]), 1);
        assert_eq!(count(&[0.0, 11.4]), 1);
        assert_eq!(count(&[0.0, 11.6]), 2);
        assert_eq!(count(&[0.0, 1.0, 45.0, 46.0, 90.0]), 3);
        // Distinct takes all count, past the threshold too.
        assert_eq!(count(&[0.0, 30.0, 60.0, 90.0, 120.0]), 5);
        // The same sound at clearly different loudness is a different example.
        let policy = TakePolicy::default();
        let by_level = [(0.0, Some(10.0)), (0.0, Some(20.0)), (0.0, Some(30.0))];
        assert_eq!(count_with(&by_level, &policy), 3);
    }

    /// Neither the order takes arrive in nor their uuids may change whether a
    /// class is active, even where near-duplication is not transitive.
    #[test]
    fn activation_does_not_depend_on_order_or_uuids() {
        // A hub that duplicates three mutually distinct takes, and a chain.
        let sets: [(&[f32], usize); 3] = [
            (&[0.0, 10.0, 20.0, 30.0], 2),
            (&[0.0, 10.0, 20.0, 30.0, 40.0], 3),
            (&[0.0, 5.0, 10.0, 15.0, 20.0], 2),
        ];
        for (angles, expected) in sets {
            let mut order = angles.to_vec();
            for rotation in 0..order.len() {
                order.rotate_left(1);
                assert_eq!(count(&order), expected, "{order:?}");
                let reversed: Vec<f32> = order.iter().rev().copied().collect();
                assert_eq!(count(&reversed), expected, "rotation {rotation}");
            }
        }
        // A greedy pass that starts from the hub would stop at one.
        let hub = [vec![1.0, 0.0, 0.0, 0.0]];
        let spoke = |axis: usize| {
            let mut v = vec![0.985, 0.0, 0.0, 0.0];
            v[axis] = 0.1725;
            v
        };
        let rows: Vec<Vec<f32>> = hub.into_iter().chain([1, 2, 3].map(spoke)).collect();
        let takes: Vec<Take<'_>> = rows
            .iter()
            .map(|embedding| Take {
                uuid: &[0],
                embedding,
                peak_snr_db: None,
            })
            .collect();
        assert_eq!(independent_takes(&takes, &TakePolicy::default()), 3);
    }

    #[test]
    fn another_take_never_lowers_the_count() {
        let mut angles = vec![0.0, 20.0, 40.0];
        assert_eq!(count(&angles), 3);
        // Each of these bridges two takes that were counted separately.
        for bridge in [10.0, 30.0] {
            angles.push(bridge);
            assert_eq!(count(&angles), 3);
        }
    }

    #[test]
    fn embeddings_of_different_sizes_are_never_duplicates() {
        let policy = TakePolicy::default();
        let short = Take {
            uuid: &[0],
            embedding: &[1.0],
            peak_snr_db: None,
        };
        let long = Take {
            uuid: &[1],
            embedding: &[1.0, 0.0],
            peak_snr_db: None,
        };
        assert_eq!(independent_takes(&[short, long], &policy), 2);
        assert!(nearest_duplicate(&[short], long, &policy).is_none());
    }

    #[test]
    fn the_nearest_duplicate_is_the_one_offered() {
        with_takes(&[(0.0, None), (8.0, None), (60.0, None)], |takes| {
            let near = at(6.0);
            let probe = |embedding| Take {
                uuid: &[],
                embedding,
                peak_snr_db: None,
            };
            let policy = TakePolicy::default();
            let (index, similarity) = nearest_duplicate(takes, probe(&near), &policy).unwrap();
            assert_eq!(index, 1);
            assert!((similarity - 2f32.to_radians().cos()).abs() < 1e-6);
            assert!(nearest_duplicate(takes, probe(&at(30.0)), &policy).is_none());
        });
    }

    /// The take given up by a full class, by angle.
    fn victim(existing: &[(f32, Option<f32>)], incoming: f32) -> f32 {
        let index = with_takes(existing, |takes| {
            let embedding = at(incoming);
            let incoming = Take {
                uuid: &[255],
                embedding: &embedding,
                peak_snr_db: None,
            };
            most_redundant(takes, incoming, &TakePolicy::default()).unwrap()
        });
        existing[index].0
    }

    #[test]
    fn a_full_class_gives_up_its_most_redundant_take() {
        let set = |angles: &[f32]| angles.iter().map(|a| (*a, None)).collect::<Vec<_>>();
        // 40 and 55 are the closest pair, and 55 is also closer to 80.
        assert_eq!(victim(&set(&[0.0, 40.0, 55.0, 80.0, 120.0]), 160.0), 55.0);
        // The incoming take is a neighbour like any other, but never the one refused.
        assert_eq!(victim(&set(&[0.0, 40.0, 80.0, 120.0]), 78.0), 80.0);
        // Order does not matter.
        assert_eq!(victim(&set(&[120.0, 80.0, 55.0, 40.0, 0.0]), 160.0), 55.0);

        // 0 and 5 are closer, but differ in level; 90 and 100 are the same take twice.
        let levels = [
            (0.0, Some(10.0)),
            (5.0, Some(30.0)),
            (45.0, Some(10.0)),
            (90.0, Some(10.0)),
            (100.0, Some(10.0)),
        ];
        assert!([90.0, 100.0].contains(&victim(&levels, 150.0)));
    }

    /// Making room must not switch off a class that was detecting.
    #[test]
    fn making_room_keeps_an_active_class_active() {
        // 0 and 0.5 are the closest pair, told apart by level, and 0.5 is the
        // most redundant of all once the incoming take duplicates it. But three
        // distinct takes remain only if 10, between 0 and 20, is the one to go.
        let existing = [
            (0.0, Some(10.0)),
            (0.5, Some(40.0)),
            (10.0, Some(10.0)),
            (20.0, Some(10.0)),
        ];
        let policy = TakePolicy::default();
        assert_eq!(count_with(&existing, &policy), 3);
        assert_eq!(victim(&existing, -10.6), 10.0);
        let without = |angle| {
            let mut left = existing.to_vec();
            left.retain(|(kept, _)| *kept != angle);
            left.push((-10.6, None));
            count_with(&left, &policy)
        };
        assert_eq!([0.0, 0.5, 10.0, 20.0].map(without), [2, 2, 3, 2]);
    }

    /// Repeatedly making room converges on the varied takes, not the crowd.
    #[test]
    fn replacement_keeps_the_most_diverse_set() {
        let spread = [0.0, 40.0, 80.0, 120.0, 160.0];
        let mut kept: Vec<(f32, Option<f32>)> =
            [20.0, 21.0, 22.0, 23.0, 24.0].map(|a| (a, None)).to_vec();
        for incoming in spread {
            let removed = victim(&kept, incoming);
            kept.retain(|(angle, _)| *angle != removed);
            kept.push((incoming, None));
        }
        let mut angles: Vec<f32> = kept.iter().map(|(angle, _)| *angle).collect();
        angles.sort_by(f32::total_cmp);
        assert_eq!(angles, spread);
    }
}
