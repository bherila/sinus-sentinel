//! How contested a firing decision was (issue #26). Pure measurement taken after
//! stage ④ has decided: nothing here can change which class fires.
//!
//! The two score scales do not compare — a YAMNet class score is a confidence, a
//! prototype score is a cosine similarity — so the runner-up is looked for on the
//! scale the winner won on, and a margin exists only when both scores are on it.

use crate::classify::decision::WindowHit;
use crate::classify::native::NativeScores;
use crate::types::{DecisionUncertainty, EventType, RunnerUpClass, ScoreSource};

/// Measure how contested `hit` was, for the window it fired in.
///
/// - **Native win**: the runner-up is the highest other YAMNet score among the
///   four native event classes, speech and breathing.
/// - **Prototype win**: the runner-up is the nearest other *active* enrolled
///   class in `taught` (see [`PrototypeMatcher::active_similarities`]). When
///   there is none, the highest other YAMNet score still names what the sound
///   resembles, but on another scale, so there is no margin.
///
/// The margin is `hit.confidence - runner_up_score`. Rivals are compared as
/// scored, before stage ④'s threshold, energy-peak, speech and enable guards, so
/// a margin is negative when a guard held back a class that scored higher, or
/// when loudness ranking preferred the winner over one.
///
/// [`PrototypeMatcher::active_similarities`]: crate::classify::proto::PrototypeMatcher::active_similarities
pub fn assess(
    hit: &WindowHit,
    win_source: ScoreSource,
    native: &NativeScores,
    taught: &[(EventType, f32)],
) -> DecisionUncertainty {
    let taught_rival = match win_source {
        ScoreSource::Native => None,
        ScoreSource::Prototype => strongest(
            taught
                .iter()
                .map(|&(class, score)| (RunnerUpClass::Event(class), score)),
            hit.event_type,
        ),
    };
    let comparable = win_source == ScoreSource::Native || taught_rival.is_some();
    let rival = taught_rival.or_else(|| {
        // YAMNet reports every class, so a zero is "not heard", not a rival.
        strongest(
            native_candidates(native).filter(|&(_, score)| score > 0.0),
            hit.event_type,
        )
    });

    DecisionUncertainty {
        win_source,
        runner_up: rival.map(|(class, _)| class),
        runner_up_score: rival.map(|(_, score)| score),
        margin: rival
            .filter(|_| comparable)
            .map(|(_, score)| hit.confidence - score),
    }
}

fn native_candidates(native: &NativeScores) -> impl Iterator<Item = (RunnerUpClass, f32)> + '_ {
    [
        EventType::Cough,
        EventType::ThroatClearing,
        EventType::Sniffle,
        EventType::Sneeze,
    ]
    .into_iter()
    .map(|class| (RunnerUpClass::Event(class), native.score_for(class)))
    .chain([
        (RunnerUpClass::Speech, native.speech),
        (RunnerUpClass::Breathing, native.breathing),
    ])
}

/// The highest finite score that is not the winner's; the first listed wins a tie.
fn strongest(
    candidates: impl Iterator<Item = (RunnerUpClass, f32)>,
    winner: EventType,
) -> Option<(RunnerUpClass, f32)> {
    candidates
        .filter(|&(class, score)| class != RunnerUpClass::Event(winner) && score.is_finite())
        .fold(None, |best, candidate| match best {
            Some((_, score)) if score >= candidate.1 => best,
            _ => Some(candidate),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(event_type: EventType, confidence: f32) -> WindowHit {
        WindowHit {
            event_type,
            confidence,
        }
    }

    #[test]
    fn a_native_win_is_measured_against_the_next_yamnet_score() {
        let native = NativeScores {
            cough: 0.5,
            sniffle: 0.375,
            sneeze: 0.125,
            speech: 0.25,
            ..Default::default()
        };
        // A taught class's similarity is on another scale, so it is not a rival
        // here however high it is.
        let got = assess(
            &hit(EventType::Cough, 0.5),
            ScoreSource::Native,
            &native,
            &[(EventType::Hawk, 0.625)],
        );
        assert_eq!(
            got,
            DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: Some(RunnerUpClass::Event(EventType::Sniffle)),
                runner_up_score: Some(0.375),
                margin: Some(0.125),
            }
        );
    }

    #[test]
    fn speech_and_breathing_can_stand_second() {
        let mut native = NativeScores {
            cough: 0.5,
            sniffle: 0.25,
            speech: 0.4375,
            ..Default::default()
        };
        let win = hit(EventType::Cough, 0.5);
        let got = assess(&win, ScoreSource::Native, &native, &[]);
        assert_eq!(got.runner_up, Some(RunnerUpClass::Speech));
        assert_eq!(got.margin, Some(0.0625));

        native.breathing = 0.46875;
        let got = assess(&win, ScoreSource::Native, &native, &[]);
        assert_eq!(got.runner_up, Some(RunnerUpClass::Breathing));
    }

    #[test]
    fn a_guarded_class_that_scored_higher_makes_the_margin_negative() {
        let native = NativeScores {
            cough: 0.375,
            sniffle: 0.5,
            ..Default::default()
        };
        let got = assess(
            &hit(EventType::Cough, 0.375),
            ScoreSource::Native,
            &native,
            &[],
        );
        assert_eq!(
            got.runner_up,
            Some(RunnerUpClass::Event(EventType::Sniffle))
        );
        assert_eq!(got.margin, Some(-0.125));
    }

    #[test]
    fn a_prototype_win_is_measured_against_the_next_taught_class() {
        // YAMNet is certain it was a sneeze, which is exactly what the taught
        // class exists to override; that is not a close call between examples.
        let native = NativeScores {
            sneeze: 0.9,
            ..Default::default()
        };
        let got = assess(
            &hit(EventType::NoseBlow, 0.875),
            ScoreSource::Prototype,
            &native,
            &[
                (EventType::NoseBlow, 0.875),
                (EventType::Hawk, 0.25),
                (EventType::Sneeze, 0.75),
            ],
        );
        assert_eq!(
            got,
            DecisionUncertainty {
                win_source: ScoreSource::Prototype,
                runner_up: Some(RunnerUpClass::Event(EventType::Sneeze)),
                runner_up_score: Some(0.75),
                margin: Some(0.125),
            }
        );
    }

    #[test]
    fn a_lone_taught_class_names_the_native_rival_without_a_margin() {
        let native = NativeScores {
            throat_clearing: 0.125,
            speech: 0.375,
            ..Default::default()
        };
        let got = assess(
            &hit(EventType::Hawk, 0.75),
            ScoreSource::Prototype,
            &native,
            &[(EventType::Hawk, 0.75)],
        );
        assert_eq!(
            got,
            DecisionUncertainty {
                win_source: ScoreSource::Prototype,
                runner_up: Some(RunnerUpClass::Speech),
                runner_up_score: Some(0.375),
                margin: None,
            }
        );
    }

    #[test]
    fn an_uncontested_win_has_no_runner_up() {
        let native = NativeScores {
            cough: 0.5,
            speech: f32::NAN,
            ..Default::default()
        };
        assert_eq!(
            assess(
                &hit(EventType::Cough, 0.5),
                ScoreSource::Native,
                &native,
                &[]
            ),
            DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: None,
                runner_up_score: None,
                margin: None,
            }
        );
    }
}
