//! Stage ③/④ — classification (SPEC §4.1, §5).
//!
//! - [`embed`]: the [`Embedder`] backbone trait (ONNX YAMNet + model-free test
//!   backbones) producing per-window features.
//! - [`native`]: Phase A native head mapping AudioSet scores to our classes.
//! - [`head`]: Phase B-full trained head that corrects those scores' labels.
//! - [`everyday`]: what everyday sounds have in common, for telling taught ones
//!   apart from them.
//! - [`proto`]: Phase B-lite few-shot [`PrototypeMatcher`].
//! - [`takes`]: which guided Teach takes are redundant.
//! - [`decision`]: stage-④ [`DecisionEngine`] (thresholds, weak-class coincidence,
//!   speech guard).
//! - [`loudness`]: disabled-by-default ranking of the candidates [`decision`]
//!   already admitted, by how loud they are over the room.
//! - [`uncertainty`]: how contested a firing decision was, for later review.

pub mod decision;
pub mod embed;
pub mod everyday;
pub mod head;
pub mod loudness;
pub mod native;
pub mod proto;
pub mod takes;
pub mod uncertainty;

#[cfg(feature = "onnx")]
pub mod yamnet;

pub use decision::{DecisionConfig, DecisionEngine, WindowHit, WindowScores};
pub use embed::{BandHeuristicEmbedder, Embedder, MockEmbedder, WindowFeatures, EMBED_DIM};
pub use everyday::EverydaySounds;
pub use loudness::{
    LoudnessConfig, LoudnessProfile, LoudnessProfiles, LoudnessRanking, LoudnessSample,
};
pub use native::{AudiosetMap, NativeScores};
pub use proto::{cosine, Enrollment, Prototype, PrototypeMatcher};
pub use takes::TakePolicy;
