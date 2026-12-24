//! The trained label head (SPEC §5 Phase B-full): one linear layer on YAMNet's
//! embedding, fitted offline by `model/train_head.py`.
//!
//! YAMNet's own scores say reliably *that* somebody coughed, sneezed, sniffed or
//! cleared their throat, and poorly *which*: most sniffs score as sneezes, most
//! throat clears as coughs. The head knows the difference, and also what to stay
//! silent about, so it shares YAMNet's score out again between the four classes
//! ([`LabelHead::rescore`]). Everything after that — thresholds, sensitivity,
//! enable flags, guards, personalized matching, vetoes — runs unchanged on scores
//! that mean what they did before.

use std::sync::OnceLock;

use serde::Deserialize;

use crate::classify::embed::EMBED_DIM;
use crate::classify::native::NativeScores;
use crate::types::EventType;

/// Recorded in `model_version` on every event the head had a say in. Raise it
/// whenever `model/head.json` or a constant here changes.
pub const VERSION: &str = "head@1";

/// The order of the logits. The last one is every other sound.
const CLASSES: [&str; 5] = ["cough", "throat_clearing", "sniffle", "sneeze", "none"];
const NONE: usize = 4;

/// YAMNet leaves many sniffs and throat clears without any score worth the name.
/// For those two the head can stand in for it: every unit of log-odds over `none`
/// counts as this much score, so the sensitivity slider moves how sure it has to
/// be. The two are weak classes, so they still need an energy peak.
const SCORE_PER_LOG_ODDS: f32 = 0.25;
/// The most the head can claim alone. Low on YAMNet's scale: the less certain
/// half of these events belongs in Needs Review.
const MAX_SCORE_ALONE: f32 = 0.40;

/// Whether the head applies to a backbone, by its `model_version`. The weights
/// mean nothing on another model's embedding, so the test backbones
/// ([`BandHeuristicEmbedder`], mocks) and the Swift preview runner go without.
///
/// [`BandHeuristicEmbedder`]: crate::classify::embed::BandHeuristicEmbedder
pub fn applies_to(backbone_version: &str) -> bool {
    backbone_version.starts_with("yamnet-")
}

#[derive(Debug, Deserialize)]
pub struct LabelHead {
    classes: Vec<String>,
    bias: Vec<f32>,
    /// One row of [`EMBED_DIM`] weights per class.
    weights: Vec<Vec<f32>>,
}

impl LabelHead {
    /// The weights shipped with the app.
    pub fn shipped() -> &'static LabelHead {
        static HEAD: OnceLock<LabelHead> = OnceLock::new();
        HEAD.get_or_init(|| {
            LabelHead::parse(include_str!("../../../../model/head.json"))
                .expect("model/head.json is checked by a test")
        })
    }

    fn parse(json: &str) -> Result<LabelHead, String> {
        let head: LabelHead = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let shaped = head.classes == CLASSES
            && head.bias.len() == CLASSES.len()
            && head.weights.len() == CLASSES.len()
            && head.weights.iter().all(|row| row.len() == EMBED_DIM);
        shaped
            .then_some(head)
            .ok_or_else(|| "unexpected classes or dimensions".to_string())
    }

    /// Unnormalized log-probability of each of [`CLASSES`], or `None` for an
    /// embedding the head cannot read.
    fn logits(&self, embedding: &[f32]) -> Option<[f32; CLASSES.len()]> {
        let norm = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if embedding.len() != EMBED_DIM || !norm.is_finite() || norm <= f32::EPSILON {
            return None;
        }
        Some(std::array::from_fn(|k| {
            let dot: f32 = self.weights[k]
                .iter()
                .zip(embedding)
                .map(|(w, x)| w * x)
                .sum();
            self.bias[k] + dot / norm
        }))
    }

    /// Share YAMNet's score out again by what the head hears.
    ///
    /// The highest of the four native scores is how much the window sounds like
    /// *any* of them, and the class the head finds likeliest gets it. Every other
    /// class gets it scaled down by how much less likely it is. When the head
    /// favours `none`, all four are scaled down that way.
    ///
    /// Only the likeliest class can gain. The others never rise above what YAMNet
    /// gave them: if the likeliest may not fire (it is turned off, needs an energy
    /// peak, or is speech), its evidence must not fire a close second instead.
    ///
    /// So a renamed event keeps the confidence YAMNet had in the sound, and no
    /// score rises above YAMNet's highest except to [`MAX_SCORE_ALONE`]. Speech and
    /// breathing stay YAMNet's own.
    pub fn rescore(&self, native: &NativeScores, embedding: &[f32]) -> NativeScores {
        let Some(logits) = self.logits(embedding) else {
            return *native;
        };
        let (likeliest, likeliest_logit) =
            (0..NONE)
                .map(|k| (k, logits[k]))
                .fold((0, f32::NEG_INFINITY), |best, next| {
                    if next.1 > best.1 {
                        next
                    } else {
                        best
                    }
                });
        let heard = [
            native.cough,
            native.throat_clearing,
            native.sniffle,
            native.sneeze,
        ]
        .into_iter()
        .fold(0.0, f32::max);
        let alone = match EventType::parse(CLASSES[likeliest]) {
            Some(EventType::Sniffle | EventType::ThroatClearing) => {
                (SCORE_PER_LOG_ODDS * (likeliest_logit - logits[NONE])).min(MAX_SCORE_ALONE)
            }
            _ => 0.0,
        };
        let evidence = heard.max(alone);
        let top = likeliest_logit.max(logits[NONE]);
        let share = |k: usize, own: f32| {
            let share = evidence * (logits[k] - top).exp();
            if k == likeliest {
                share
            } else {
                share.min(own)
            }
        };
        NativeScores {
            cough: share(0, native.cough),
            throat_clearing: share(1, native.throat_clearing),
            sniffle: share(2, native.sniffle),
            sneeze: share(3, native.sneeze),
            ..*native
        }
    }
}

#[cfg(test)]
impl LabelHead {
    /// An embedding this head is sure belongs to one of [`CLASSES`].
    pub(crate) fn clear_example(&self, class: &str) -> Vec<f32> {
        let k = CLASSES.iter().position(|c| *c == class).unwrap();
        (0..EMBED_DIM)
            .map(|i| {
                let others: f32 = self.weights.iter().map(|row| row[i]).sum();
                self.weights[k][i] * CLASSES.len() as f32 - others
            })
            .collect()
    }

    /// An embedding between two classes, the first of them just ahead.
    pub(crate) fn close_example(&self, first: &str, second: &str) -> Vec<f32> {
        let index = |class: &str| CLASSES.iter().position(|c| *c == class).unwrap();
        let (a, b) = (self.clear_example(first), self.clear_example(second));
        (0..=1000)
            .map(|step| step as f32 / 1000.0)
            .map(|t| (a.iter().zip(&b)).map(move |(a, b)| t * a + (1.0 - t) * b))
            .map(Iterator::collect::<Vec<f32>>)
            .find(|mix| {
                let logits = self.logits(mix).unwrap();
                logits[index(first)] > logits[index(second)]
            })
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::decision::{DecisionEngine, WindowScores};

    /// A head whose logits are read straight off the first five dimensions of a
    /// unit-length embedding, times ten.
    fn toy() -> LabelHead {
        let row = |k: usize| (0..EMBED_DIM).map(|i| f32::from(i == k) * 10.0).collect();
        LabelHead {
            classes: CLASSES.map(str::to_string).to_vec(),
            bias: vec![0.0; CLASSES.len()],
            weights: (0..CLASSES.len()).map(row).collect(),
        }
    }

    /// An embedding with those logits (their squares must not sum past 100).
    fn embedding(logits: [f32; 5]) -> Vec<f32> {
        let mut e = vec![0.0; EMBED_DIM];
        for (slot, logit) in e.iter_mut().zip(logits) {
            *slot = logit / 10.0;
        }
        // The rest of the unit length goes where no class looks.
        e[EMBED_DIM - 1] = (1.0 - e.iter().map(|x| x * x).sum::<f32>()).sqrt();
        e
    }

    fn sneeze(score: f32) -> NativeScores {
        NativeScores {
            sneeze: score,
            speech: 0.3,
            breathing: 0.2,
            ..Default::default()
        }
    }

    #[test]
    fn the_shipped_weights_load() {
        LabelHead::parse(include_str!("../../../../model/head.json")).unwrap();
        assert!(LabelHead::parse(r#"{"classes":[],"bias":[],"weights":[]}"#).is_err());
    }

    #[test]
    fn only_yamnet_embeddings_qualify() {
        assert!(applies_to("yamnet-onnx"));
        assert!(applies_to("yamnet-coreml@prototype"));
        for other in ["band-heuristic@0", "preview-noop@1", "test", ""] {
            assert!(!applies_to(other), "{other}");
        }
    }

    #[test]
    fn a_renamed_class_takes_over_the_score_of_the_one_yamnet_heard() {
        let got = toy().rescore(&sneeze(0.8), &embedding([-5.0, -5.0, 3.0, 2.0, -5.0]));
        assert!((got.sniffle - 0.8).abs() < 1e-5, "{got:?}");
        // e^-1 as likely, so that share of the score.
        assert!((got.sneeze - 0.8 * (-1.0f32).exp()).abs() < 1e-5, "{got:?}");
        assert!(got.cough < 0.001 && got.throat_clearing < 0.001);
        assert_eq!((got.speech, got.breathing), (0.3, 0.2), "left to YAMNet");
    }

    #[test]
    fn a_sound_that_is_none_of_them_loses_its_score() {
        let got = toy().rescore(&sneeze(0.8), &embedding([-4.0, -4.0, -4.0, 2.0, 5.0]));
        assert!((got.sneeze - 0.8 * (-3.0f32).exp()).abs() < 1e-5, "{got:?}");
        assert!(got.sniffle < got.sneeze);
    }

    /// Only the classes YAMNet is deaf to, only as far as the head is sure, and
    /// never past the cap.
    #[test]
    fn the_head_speaks_up_alone_for_sniffles_and_throat_clears_only() {
        let silent = NativeScores::default();
        let alone = |logits| toy().rescore(&silent, &embedding(logits));
        let got = alone([-1.0, -1.0, 1.0, -1.0, 0.0]);
        assert!((got.sniffle - SCORE_PER_LOG_ODDS).abs() < 1e-5, "{got:?}");
        assert_eq!(alone([-1.0, 5.0, 0.0, 0.0, -5.0]).throat_clearing, 0.4);
        assert_eq!(alone([5.0, 0.0, 0.0, 0.0, -5.0]).cough, 0.0);
        assert_eq!(alone([0.0, 0.0, 0.0, 5.0, -5.0]).sneeze, 0.0);
        assert!(
            alone([0.0, 0.0, 1.0, 0.0, 2.0]).sniffle <= 0.0,
            "`none` led"
        );
        // YAMNet's own score wins when it is higher.
        let got = toy().rescore(&sneeze(0.6), &embedding([0.0, 0.0, 5.0, 0.0, -5.0]));
        assert!((got.sniffle - 0.6).abs() < 1e-5, "{got:?}");
    }

    /// Whatever keeps the likeliest class from firing, a close second does not get
    /// its evidence, but keeps what YAMNet heard of it.
    #[test]
    fn only_the_likeliest_class_gains() {
        let cough = |sneeze| NativeScores {
            cough: 0.8,
            sneeze,
            ..Default::default()
        };
        let close = embedding([3.0, -4.0, -4.0, 2.06, -4.0]);
        let shared = 0.8 * (-0.94f32).exp();
        let sneeze = |own| toy().rescore(&cough(own), &close).sneeze;
        assert_eq!(sneeze(0.0), 0.0);
        assert_eq!(sneeze(0.2), 0.2);
        assert!((sneeze(0.5) - shared).abs() < 1e-5, "but still lowered");

        // The same when `none` leads.
        let unsure = embedding([1.0, -4.0, -4.0, 0.9, 1.1]);
        assert_eq!(toy().rescore(&cough(0.0), &unsure).sneeze, 0.0);
    }

    /// A sound YAMNet does not hear can fire as the likeliest of the two classes
    /// the head speaks up for, given an energy peak, and as nothing else.
    #[test]
    fn the_heads_own_evidence_does_not_reach_other_classes() {
        let decide = |logits, energy_peak| {
            let scores = toy().rescore(&NativeScores::default(), &embedding(logits));
            DecisionEngine::default()
                .decide(&WindowScores::merge(&scores, &[], energy_peak))
                .map(|hit| (hit.event_type, hit.confidence))
        };
        let near_cough = [1.9, -4.0, 2.0, -4.0, 0.0];
        assert_eq!(decide(near_cough, false), None);
        assert_eq!(decide(near_cough, true), Some((EventType::Sniffle, 0.4)));
        let near_throat = [-4.0, 1.9, 2.0, -4.0, 0.0];
        assert_eq!(decide(near_throat, false), None);
        assert_eq!(decide(near_throat, true), Some((EventType::Sniffle, 0.4)));
        let near_sniffle = [-4.0, 2.0, 1.9, -4.0, 0.0];
        let cleared = Some((EventType::ThroatClearing, 0.4));
        assert_eq!(decide(near_sniffle, true), cleared);
    }

    #[test]
    fn an_unreadable_embedding_leaves_the_scores_alone() {
        let native = sneeze(0.8);
        for bad in [
            vec![],
            vec![1.0; 4],
            vec![0.0; EMBED_DIM],
            vec![f32::NAN; EMBED_DIM],
        ] {
            let got = toy().rescore(&native, &bad);
            assert_eq!((got.sneeze, got.sniffle), (0.8, 0.0));
        }
    }
}
