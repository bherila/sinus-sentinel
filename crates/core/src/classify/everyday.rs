//! What everyday sounds have in common to YAMNet (SPEC §5 Phase B-lite).
//!
//! Any two sounds score a fairly high cosine similarity on the raw embedding:
//! most of it is whatever makes both of them *sounds*. Taking that shared part
//! out first leaves what is particular to a taught class, so a match can be told
//! from an unrelated noise that merely resembles one of its examples.
//!
//! The shared part is a mean and the few directions along which ordinary sounds
//! vary most, learned offline from public-domain clips by
//! `model/build_everyday_sounds.py`. It is the same on every device.

use std::sync::OnceLock;

use super::embed::EMBED_DIM;
use super::proto::normalize;

/// The mean, then the directions, as little-endian `f32`.
static YAMNET: &[u8] = include_bytes!("../../assets/everyday_sounds.bin");

#[derive(Debug, Clone, PartialEq)]
pub struct EverydaySounds {
    mean: Vec<f32>,
    /// Orthonormal.
    directions: Vec<Vec<f32>>,
}

impl EverydaySounds {
    pub fn new(mean: Vec<f32>, directions: Vec<Vec<f32>>) -> Self {
        EverydaySounds { mean, directions }
    }

    /// What is known about the embedding space of this
    /// [`model_version`](super::embed::Embedder::model_version).
    ///
    /// The ONNX and Core ML runners (`yamnet-onnx`, `yamnet-coreml@…`) load the
    /// same weights, so they share one answer. Any other backbone puts sounds
    /// elsewhere, and gets `None`.
    pub fn for_model(model_version: &str) -> Option<&'static Self> {
        static PARSED: OnceLock<EverydaySounds> = OnceLock::new();
        model_version
            .starts_with("yamnet-")
            .then(|| PARSED.get_or_init(|| Self::parse(YAMNET)))
    }

    fn parse(bytes: &[u8]) -> Self {
        let (values, _) = bytes.as_chunks::<4>();
        let values: Vec<f32> = values.iter().map(|&b| f32::from_le_bytes(b)).collect();
        let (rows, _) = values.as_chunks::<EMBED_DIM>();
        let mut rows = rows.iter().map(|row| row.to_vec());
        let mean = rows.next().unwrap_or_else(|| vec![0.0; EMBED_DIM]);
        EverydaySounds::new(mean, rows.collect())
    }

    /// What is left of an embedding once the part shared with everyday sounds is
    /// taken out, normalized. `None` if it is not from this embedding space.
    pub fn remainder(&self, embedding: &[f32]) -> Option<Vec<f32>> {
        if embedding.len() != self.mean.len() {
            return None;
        }
        let mut rest = normalize(embedding);
        for (x, mean) in rest.iter_mut().zip(&self.mean) {
            *x -= mean;
        }
        for direction in &self.directions {
            let along: f32 = rest.iter().zip(direction).map(|(x, d)| x * d).sum();
            for (x, d) in rest.iter_mut().zip(direction) {
                *x -= along * d;
            }
        }
        Some(normalize(&rest))
    }
}

#[cfg(test)]
impl EverydaySounds {
    /// An embedding this similar to `example(1.0)` in what is particular to it,
    /// and far more similar than that on the whole: 0.7 + 0.3 × `likeness`.
    pub(crate) fn example(&self, likeness: f32) -> Vec<f32> {
        let axis = |i: usize| {
            let mut axis = vec![0.0; EMBED_DIM];
            axis[i] = 1.0;
            for shared in self.directions.iter().chain([&normalize(&self.mean)]) {
                let along: f32 = axis.iter().zip(shared).map(|(x, d)| x * d).sum();
                for (x, d) in axis.iter_mut().zip(shared) {
                    *x -= along * d;
                }
            }
            normalize(&axis)
        };
        let (own, other) = (axis(0), axis(1));
        // As far along the first direction as makes the shared part 0.7 of the whole.
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let along = dot(&self.mean, &self.directions[0]);
        let shared = (along * along + 0.7 - dot(&self.mean, &self.mean)).sqrt() - along;
        (0..EMBED_DIM)
            .map(|i| {
                let particular = likeness * own[i] + (1.0 - likeness * likeness).sqrt() * other[i];
                self.mean[i] + shared * self.directions[0][i] + 0.3f32.sqrt() * particular
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::proto::cosine;

    #[test]
    fn the_shipped_asset_is_a_mean_and_orthonormal_directions() {
        assert_eq!(YAMNET.len(), 33 * EMBED_DIM * 4);
        let everyday = EverydaySounds::for_model("yamnet-onnx").unwrap();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        // A mean of unit vectors.
        let length = dot(&everyday.mean, &everyday.mean).sqrt();
        assert!((0.1..1.0).contains(&length), "{length}");
        assert_eq!(everyday.directions.len(), 32);
        for (i, a) in everyday.directions.iter().enumerate() {
            for (j, b) in everyday.directions.iter().enumerate() {
                let expected = f32::from(u8::from(i == j));
                assert!((dot(a, b) - expected).abs() < 1e-4, "{i} {j}");
            }
        }
    }

    #[test]
    fn only_yamnet_embeddings_are_known() {
        let known = EverydaySounds::for_model("yamnet-onnx").unwrap();
        assert!(std::ptr::eq(
            known,
            EverydaySounds::for_model("yamnet-coreml@prototype").unwrap()
        ));
        for other in ["band-heuristic", "test-model@1", ""] {
            assert_eq!(EverydaySounds::for_model(other), None);
        }
    }

    #[test]
    fn the_shared_part_is_removed() {
        let everyday =
            EverydaySounds::new(vec![0.5, 0.0, 0.0, 0.0], vec![vec![0.0, 1.0, 0.0, 0.0]]);
        // Alike only along the everyday axes, so nothing alike is left.
        let (a, b) = ([0.7, 0.7, 0.1, 0.0], [0.7, 0.7, 0.0, 0.1]);
        assert!(cosine(&a, &b) > 0.95);
        let left = |v: &[f32]| everyday.remainder(v).unwrap();
        assert!(left(&a)[1].abs() < 1e-6);
        assert!((cosine(&left(&a), &left(&a)) - 1.0).abs() < 1e-6);
        assert!(cosine(&left(&a), &left(&b)) < 0.9);
        // Loudness of the embedding is not a feature.
        assert!(cosine(&left(&a), &left(&a.map(|x| x * 3.0))) > 0.999_99);
        assert_eq!(everyday.remainder(&[1.0, 0.0]), None);
        assert_eq!(left(&[0.0; 4]).len(), 4);
    }
}
