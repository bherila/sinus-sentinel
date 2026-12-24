//! "I just made a sound": the user says the detector missed something, and what
//! it was. The sound is looked up among the windows the pipeline analysed in the
//! last few seconds, logged, and learned from.
//!
//! This needs no audio beyond what detection already holds. The pipeline keeps a
//! dozen seconds of *results* in memory ([`RecentWindow`]: embedding, scores,
//! levels), and only for windows loud enough to open the gate. One window's
//! embedding is stored, and only when the user names a sound in it.
//!
//! A shell calls [`MissedSounds::report`] when the user picks a type, then
//! [`MissedSounds::reply`] until it says [`MissedReply::Finished`]. The wait is
//! there because a window is analysed two seconds after it begins, and a tap
//! usually comes sooner than that.

use std::time::{Duration, Instant};

use sinus_core::classify::embed::Embedder;
use sinus_core::error::Result;
use sinus_core::pipeline::{EventContext, RecentWindow, StreamingPipeline, WINDOW_MS};
use sinus_core::session::DetectedEvent;
use sinus_core::store::{EventEmbeddingInsert, EventFeedbackState, Store};
use sinus_core::types::{Event, EventType};

use crate::flag::{self, FeedbackOutcome, TrainingEffect};
use crate::monitor::prototypes_from_store;

/// How far back from the tap a sound may lie.
pub const LISTEN_BACK_MS: i64 = 10_000;
/// How long a shell should wait before asking again.
pub const RETRY: Duration = Duration::from_millis(250);
/// Give up waiting for a microphone that stopped delivering, and answer from what
/// has arrived. Analysis catches up with the tap within about two seconds.
const GIVE_UP: Duration = Duration::from_secs(5);

/// The least detector score that counts in favour of a window. See [`most_likely`].
const HINT_SCORE: f32 = 0.05;
/// What a second between the sound and the tap costs a window.
const RECENCY_DB_PER_S: f32 = 1.0;

/// What reporting a missed sound came to.
#[derive(Debug, Clone, PartialEq)]
pub enum MissedOutcome {
    /// A new event, confirmed and learned from.
    Logged { event: Event, progress: String },
    /// The detector had logged this sound as this type after all. `confirmed`
    /// when that was news, so the event has now been learned from.
    AlreadyLogged { event: Event, confirmed: bool },
    /// The sound had been logged as another type, or reported as a mistake.
    Corrected {
        event: Event,
        was: EventType,
        progress: String,
    },
    /// Nothing opened the gate, so there is no window to learn from.
    NothingHeard,
    /// Only speech did. Personalized matching ignores windows dominated by speech,
    /// so an example from one could never fire, and would teach talking.
    OnlySpeech,
    /// A Teach take is being recorded: the sound is already an example.
    TeachInProgress,
    /// The microphone is not live, whether stopped, paused or in quiet hours.
    NotMonitoring,
    /// Monitoring stopped, or a Teach take began, before the sound was found.
    Interrupted,
}

/// The answer to a report, for a shell to show.
#[derive(Debug, Clone, PartialEq)]
pub struct MissedReport {
    pub outcome: MissedOutcome,
    /// History has changed. Not implied by the outcome: looking for the sound also
    /// logs a detection that was still open to further windows.
    pub history_changed: bool,
    /// Training has changed. The live matcher has been reloaded already.
    pub training_changed: bool,
    /// Something now has to reach the PHR.
    pub sync_required: bool,
}

impl MissedReport {
    fn refused(outcome: MissedOutcome) -> Self {
        MissedReport {
            outcome,
            history_changed: false,
            training_changed: false,
            sync_required: false,
        }
    }

    /// The event [`MissedSounds::undo`] takes back, when there is anything to undo.
    pub fn undo_uuid(&self) -> Option<&str> {
        match &self.outcome {
            MissedOutcome::Logged { event, .. }
            | MissedOutcome::Corrected { event, .. }
            | MissedOutcome::AlreadyLogged {
                event,
                confirmed: true,
            } => Some(&event.uuid),
            _ => None,
        }
    }

    /// How every shell words it.
    pub fn message(&self) -> String {
        match &self.outcome {
            MissedOutcome::Logged { event, progress } => format!(
                "Logged a {} at {} and {progress}.",
                name(event.event_type),
                clock(event)
            ),
            MissedOutcome::AlreadyLogged { event, confirmed } => format!(
                "That {} was already logged, at {}.{}",
                name(event.effective_type()),
                clock(event),
                if *confirmed {
                    " Confirmed it, so detection learns from it."
                } else {
                    ""
                }
            ),
            MissedOutcome::Corrected {
                event,
                was,
                progress,
            } => format!(
                "That sound was already logged, at {} as a {}. Changed it to {} and {progress}.",
                clock(event),
                name(*was),
                name(event.effective_type()),
            ),
            MissedOutcome::NothingHeard => format!(
                "Nothing loud enough to learn from in the last {} seconds, so nothing was logged.",
                LISTEN_BACK_MS / 1000
            ),
            MissedOutcome::OnlySpeech => format!(
                "Only speech stood out in the last {} seconds. Learning from that would make \
                 talking look like a symptom, so nothing was logged.",
                LISTEN_BACK_MS / 1000
            ),
            MissedOutcome::TeachInProgress => {
                "A training take is being recorded, so this sound was not logged.".to_string()
            }
            MissedOutcome::NotMonitoring => {
                "The microphone is off, so there is nothing to listen back to.".to_string()
            }
            MissedOutcome::Interrupted => {
                "Monitoring was interrupted before the sound was found, so nothing was logged."
                    .to_string()
            }
        }
    }
}

/// Where a report stands.
#[derive(Debug, Clone, PartialEq)]
pub enum MissedReply {
    /// Ask again after [`RETRY`]: audio from before the tap is still being analysed.
    Listening,
    Finished(Box<MissedReport>),
}

impl MissedReply {
    pub(crate) fn refused(outcome: MissedOutcome) -> Self {
        MissedReply::Finished(Box::new(MissedReport::refused(outcome)))
    }
}

/// What an undo did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissedUndo {
    pub feedback: FeedbackOutcome,
}

impl MissedUndo {
    pub fn message(&self) -> &'static str {
        if self.feedback.event_removed {
            "Removed the event, and what was learned from it."
        } else if self.feedback.event_changed {
            "Put the event back as it was."
        } else {
            "There was nothing left to undo."
        }
    }
}

fn name(class: EventType) -> String {
    class.as_str().replace('_', " ")
}

fn clock(event: &Event) -> String {
    let local = event.occurred_at + chrono::Duration::minutes(event.tz_offset_min.into());
    local.format("%H:%M:%S").to_string()
}

fn progress(outcome: &FeedbackOutcome) -> String {
    match (outcome.training_effect, outcome.progress) {
        (TrainingEffect::Applied, Some(p)) if p.positive_examples < p.activation_threshold => {
            format!(
                "learned from it: {} of {} examples, {} more needed",
                p.positive_examples,
                p.activation_threshold,
                p.activation_threshold - p.positive_examples
            )
        }
        (TrainingEffect::Applied, _) => "updated detection immediately".to_string(),
        _ => "left detection as it was, as there is no local embedding".to_string(),
    }
}

/// An event of this session, and the part of the stream it accounts for.
#[derive(Debug)]
struct Logged {
    uuid: String,
    from_ms: i64,
    to_ms: i64,
    /// When the user tapped, for their own report rather than a detection.
    tapped_ms: Option<i64>,
}

impl Logged {
    fn covers(&self, window: &RecentWindow) -> bool {
        (self.from_ms..self.to_ms).contains(&window.loudest_ms)
    }

    /// Whether this accounts for `window` when the user reports a sound of the
    /// type `same_type` compares it with. Reporting one type twice means the same
    /// sound until there is a new one, so that an impatient second tap does not log
    /// some other noise. Another type may well be another sound.
    fn accounts_for(&self, window: &RecentWindow, same_type: bool) -> bool {
        self.covers(window)
            || (same_type && self.tapped_ms.is_some_and(|tap| window.loudest_ms <= tap))
    }
}

#[derive(Debug)]
struct Request {
    class: EventType,
    tapped_ms: i64,
    since: Instant,
}

/// The state behind the action, one per audio stream. Holds no audio and no
/// embeddings; those stay in the pipeline, which forgets them by itself.
#[derive(Debug, Default)]
pub struct MissedSounds {
    request: Option<Request>,
    /// Oldest first, no further back than a report can reach.
    logged: Vec<Logged>,
    /// Windows beginning before this were a Teach take.
    not_before_ms: i64,
    /// The last event changed, and the feedback it had before. `None` for one that
    /// a report created.
    undo: Option<(String, Option<Answer>)>,
}

type Answer = (EventFeedbackState, Option<EventType>);

impl MissedSounds {
    /// The stream was reset: its clock starts over, and nothing heard before counts.
    pub fn reset(&mut self) {
        *self = MissedSounds {
            undo: self.undo.take(),
            ..Default::default()
        };
    }

    /// A Teach take begins, so a report being looked up is abandoned.
    pub fn take_began(&mut self) {
        self.request = None;
    }

    /// A Teach take ended. What was performed for it is not a missed sound.
    pub fn take_ended<E: Embedder>(&mut self, pipeline: &StreamingPipeline<E>) {
        self.not_before_ms = pipeline.stream_ms();
    }

    /// Remember a detection just stored as `event`.
    pub fn detected(&mut self, event: &Event, detected: &DetectedEvent) {
        self.remember(Logged {
            uuid: event.uuid.clone(),
            from_ms: detected.start_ms,
            to_ms: detected.end_ms + WINDOW_MS,
            tapped_ms: None,
        });
    }

    fn remember(&mut self, logged: Logged) {
        self.logged
            .retain(|earlier| earlier.to_ms > logged.to_ms - 3 * LISTEN_BACK_MS);
        self.logged.push(logged);
    }

    /// The user says they just made a sound of this class.
    pub fn report<E: Embedder>(&mut self, pipeline: &StreamingPipeline<E>, class: EventType) {
        self.request = Some(Request {
            class,
            tapped_ms: pipeline.stream_ms(),
            since: Instant::now(),
        });
    }

    /// Look the reported sound up, once every window that began before the tap has
    /// been analysed. `context` is the session's, as used for detections. Reloads
    /// the pipeline's matcher if anything was learned.
    pub fn reply<E: Embedder>(
        &mut self,
        store: &Store,
        pipeline: &mut StreamingPipeline<E>,
        context: &EventContext,
    ) -> Result<MissedReply> {
        let Some(request) = &self.request else {
            return Ok(MissedReply::refused(MissedOutcome::Interrupted));
        };
        if pipeline.analysed_ms() < request.tapped_ms && request.since.elapsed() < GIVE_UP {
            return Ok(MissedReply::Listening);
        }
        let (class, tapped_ms) = (request.class, request.tapped_ms);
        self.request = None;

        // A sound this recent may have been detected and still be waiting for more
        // of itself. It has to be an event before it can be told apart from a miss.
        let mut history_changed = false;
        for detected in pipeline.close_sessions() {
            let event = store_detection(store, pipeline, context, &detected)?;
            self.detected(&event, &detected);
            history_changed = true;
        }

        let mut report = self.look_up(store, pipeline, context, class, tapped_ms)?;
        report.history_changed |= history_changed;
        Ok(MissedReply::Finished(Box::new(report)))
    }

    fn look_up<E: Embedder>(
        &mut self,
        store: &Store,
        pipeline: &mut StreamingPipeline<E>,
        context: &EventContext,
        class: EventType,
        tapped_ms: i64,
    ) -> Result<MissedReport> {
        // Read afresh: the user may have deleted or judged one of these since.
        let mut events = Vec::new();
        for logged in &self.logged {
            if let Some(event) = store.get_event(&logged.uuid)?.filter(|e| !e.deleted) {
                events.push((logged, event));
            }
        }
        let same_type = |event: &Event| event.counts() && event.effective_type() == class;
        let covered = |w: &RecentWindow| {
            let mut events = events.iter();
            events.any(|(logged, event)| logged.accounts_for(w, same_type(event)))
        };

        // The loudest moment has to lie before the tap, or a window could be chosen
        // for the click that made the report.
        let recent: Vec<&RecentWindow> = pipeline
            .recent_windows()
            .filter(|w| w.time_ms >= self.not_before_ms)
            .filter(|w| (tapped_ms - LISTEN_BACK_MS..=tapped_ms).contains(&w.loudest_ms))
            .filter(|w| w.stands_out || covered(w))
            .collect();
        let candidates: Vec<&RecentWindow> = recent
            .iter()
            .copied()
            .filter(|w| !w.speech_dominant || covered(w))
            .collect();
        let Some(heard) = most_likely(candidates.iter().copied(), class, tapped_ms) else {
            return Ok(MissedReport::refused(if recent.is_empty() {
                MissedOutcome::NothingHeard
            } else {
                MissedOutcome::OnlySpeech
            }));
        };

        let unaccounted = candidates.iter().copied().filter(|w| !covered(w));
        let missed = most_likely(unaccounted, class, tapped_ms);

        // 1. The detector logged that sound as this very type, and the user had not
        //    seen it. Not so if they have answered about the event, or it is their own
        //    earlier report: they have seen those, so this is about another sound, if
        //    there is one. The same if the detector heard a hint of this type in a
        //    sound that has no event: that one is what is missing. Without a hint it
        //    is far more often some noise.
        let noticed = events.iter().rev().find(|(logged, event)| {
            logged.tapped_ms.is_none() && logged.covers(heard) && same_type(event)
        });
        if let Some((_, event)) = noticed {
            let hinted = missed.is_some_and(|w| w.score(class) >= HINT_SCORE);
            if !hinted && answer(store, &event.uuid)?.0 == EventFeedbackState::None {
                let event = event.clone();
                return self.already_logged(store, pipeline, event);
            }
        }

        // 2. Something stood out that no event accounts for. This comes before
        //    correcting an event, even a louder one: the user reports a sound that
        //    is missing, and turning a cough that was logged correctly into the
        //    sniffle that followed it would spoil two labels at once.
        if let Some(window) = missed {
            let detected = window.as_detection(class);
            return self.log(store, pipeline, context, &detected, tapped_ms);
        }

        // 3. Every sound is accounted for, so one of the events is what they mean.
        //    One of this type if there is any, otherwise the last one.
        let time_ms = heard.time_ms;
        let mut meant: Vec<&Event> = events
            .iter()
            .filter(|(logged, event)| {
                let mut windows = candidates.iter();
                windows.any(|w| logged.accounts_for(w, same_type(event)))
            })
            .map(|(_, event)| event)
            .collect();
        meant.sort_by_key(|event| (same_type(event), event.occurred_at));
        let event = (*meant.last().expect("an event covers every window left")).clone();
        if same_type(&event) {
            return self.already_logged(store, pipeline, event);
        }
        pipeline.hold_detections(class, time_ms);
        self.correct(store, pipeline, event, class)
    }

    /// Insert the event and confirm it, so that it teaches one positive example and
    /// syncs like any detection the user confirmed.
    fn log<E: Embedder>(
        &mut self,
        store: &Store,
        pipeline: &mut StreamingPipeline<E>,
        context: &EventContext,
        detected: &DetectedEvent,
        tapped_ms: i64,
    ) -> Result<MissedReport> {
        let event = pipeline.to_event(detected, context);
        store.insert_reported_event(
            &event,
            EventEmbeddingInsert::from_detection(&event, detected),
        )?;
        let feedback = match flag::confirm_event(store, &event.uuid) {
            Ok(feedback) => feedback,
            Err(error) => {
                // Never leave a detection behind that nobody made.
                store.mark_deleted(&event.uuid)?;
                return Err(error);
            }
        };
        self.remember(Logged {
            uuid: event.uuid.clone(),
            // As far as windows with a part of the same sound reach.
            from_ms: detected.start_ms - WINDOW_MS,
            to_ms: detected.end_ms + 2 * WINDOW_MS,
            tapped_ms: Some(tapped_ms),
        });
        self.undo = Some((event.uuid.clone(), None));
        pipeline.hold_detections(event.event_type, detected.start_ms);
        reload_if_changed(store, pipeline, &feedback)?;
        Ok(MissedReport {
            outcome: MissedOutcome::Logged {
                progress: progress(&feedback),
                event,
            },
            history_changed: true,
            training_changed: feedback.classifier_changed,
            sync_required: true,
        })
    }

    /// The label is right, which the user just said themselves: confirm it, unless
    /// they already answered.
    fn already_logged<E: Embedder>(
        &mut self,
        store: &Store,
        pipeline: &mut StreamingPipeline<E>,
        event: Event,
    ) -> Result<MissedReport> {
        let previous = answer(store, &event.uuid)?;
        if previous.0 != EventFeedbackState::None {
            return Ok(MissedReport::refused(MissedOutcome::AlreadyLogged {
                event,
                confirmed: false,
            }));
        }
        let feedback = flag::confirm_event(store, &event.uuid)?;
        self.undo = Some((event.uuid.clone(), Some(previous)));
        reload_if_changed(store, pipeline, &feedback)?;
        Ok(MissedReport {
            outcome: MissedOutcome::AlreadyLogged {
                event,
                confirmed: true,
            },
            history_changed: true,
            training_changed: feedback.classifier_changed,
            sync_required: feedback.sync_required,
        })
    }

    fn correct<E: Embedder>(
        &mut self,
        store: &Store,
        pipeline: &mut StreamingPipeline<E>,
        event: Event,
        class: EventType,
    ) -> Result<MissedReport> {
        let previous = answer(store, &event.uuid)?;
        let was = event.effective_type();
        // Back to what the detector called it is not a correction, but it is the
        // user's own word for the sound, so it confirms.
        let feedback = if class == event.event_type {
            flag::confirm_event(store, &event.uuid)?
        } else {
            flag::recharacterize(store, &event.uuid, class)?
        };
        self.undo = Some((event.uuid.clone(), Some(previous)));
        reload_if_changed(store, pipeline, &feedback)?;
        let event = store.get_event(&event.uuid)?.unwrap_or(event);
        Ok(MissedReport {
            outcome: MissedOutcome::Corrected {
                event,
                was,
                progress: progress(&feedback),
            },
            history_changed: true,
            training_changed: feedback.classifier_changed,
            sync_required: feedback.sync_required,
        })
    }

    /// Take back what the last report did to this event. An event the report created
    /// goes, with what it taught: the user's word was all there was to it. One the
    /// detector had logged returns to the feedback it had before.
    pub fn undo<E: Embedder>(
        &mut self,
        store: &Store,
        pipeline: &mut StreamingPipeline<E>,
        event_uuid: &str,
    ) -> Result<MissedUndo> {
        let previous = self
            .undo
            .take_if(|(uuid, _)| uuid == event_uuid)
            .and_then(|(_, previous)| previous);
        let feedback = match previous {
            Some((state, target)) => flag::apply_feedback(store, event_uuid, state, target)?,
            None => flag::clear_flag(store, event_uuid)?,
        };
        reload_if_changed(store, pipeline, &feedback)?;
        Ok(MissedUndo { feedback })
    }
}

/// The window most likely to hold a sound of this class made just before the tap.
///
/// Windows the detector gave the class any credit for come first, even if far too
/// little to log it. Among those it is the window furthest above the room, less
/// [`RECENCY_DB_PER_S`]. Its mean counts, not its peak: neighbours share the
/// loudest hop while catching less of the sound, and the click of a mouse is all
/// peak.
///
/// Both constants were chosen on recordings of half the speakers in VocalSound,
/// each mixed with an unrelated noise up to 6 dB louder and a click. On the other
/// half, of the sounds the detector had missed, this finds the right one in 81%;
/// loudness alone in 69%.
fn most_likely<'a>(
    windows: impl Iterator<Item = &'a RecentWindow>,
    class: EventType,
    tapped_ms: i64,
) -> Option<&'a RecentWindow> {
    let rank = |w: &RecentWindow| {
        let seconds_ago = (tapped_ms - w.loudest_ms) as f32 / 1000.0;
        let over_room = w.levels.window_mean_dbfs - w.levels.floor_dbfs;
        (
            w.score(class) >= HINT_SCORE,
            over_room - RECENCY_DB_PER_S * seconds_ago,
        )
    };
    windows.max_by(|a, b| {
        let (a, b) = (rank(a), rank(b));
        a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
    })
}

/// The user's current answer about an event.
fn answer(store: &Store, event_uuid: &str) -> Result<Answer> {
    Ok(store
        .event_feedback(event_uuid)?
        .map_or((EventFeedbackState::None, None), |feedback| {
            (feedback.state, feedback.target_class)
        }))
}

fn reload_if_changed<E: Embedder>(
    store: &Store,
    pipeline: &mut StreamingPipeline<E>,
    feedback: &FeedbackOutcome,
) -> Result<()> {
    if feedback.classifier_changed {
        pipeline.set_prototypes(prototypes_from_store(store)?);
    }
    Ok(())
}

/// Store a detection with its embedding, as every detection is.
pub(crate) fn store_detection<E: Embedder>(
    store: &Store,
    pipeline: &StreamingPipeline<E>,
    context: &EventContext,
    detected: &DetectedEvent,
) -> Result<Event> {
    let event = pipeline.to_event(detected, context);
    store.insert_event(&event)?;
    store.put_event_embedding_full(EventEmbeddingInsert::from_detection(&event, detected))?;
    Ok(event)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monitor::{MonitoringConfig, MonitoringEngine};
    use chrono::Utc;
    use sinus_core::classify::embed::BandHeuristicEmbedder;
    use sinus_core::classify::{AudiosetMap, WindowFeatures};
    use sinus_core::mel::MelPatch;
    use sinus_core::synth;
    use sinus_core::types::Source;

    /// Tones the detector logs as a cough, scores too low to log as a cough or a
    /// sniffle, and takes for speech.
    const COUGH: f32 = 300.0;
    const FAINT: f32 = 1500.0;
    const SPEECH: f32 = 4500.0;
    /// A noise it gives no type any score for.
    const NOISE: f32 = 700.0;

    const LOUD: f32 = 0.5;
    const SOFT: f32 = 0.05;

    struct Tones;

    impl Embedder for Tones {
        fn embed(&self, patch: &MelPatch, energy_peak: bool) -> Result<WindowFeatures> {
            let mut features = BandHeuristicEmbedder.embed(patch, energy_peak)?;
            let map = AudiosetMap::default();
            let scores = features.audioset_scores.as_mut().unwrap();
            if scores[map.cough] < 0.5 {
                let is_speech = scores[map.sniff] > 0.5;
                let is_faint = scores[map.sneeze] > 0.5;
                scores.fill(0.0);
                scores[map.speech] = if is_speech { 0.9 } else { 0.0 };
                scores[map.sniff] = if is_faint { 0.1 } else { 0.0 };
                scores[map.cough] = scores[map.sniff];
            }
            Ok(features)
        }

        fn model_version(&self) -> String {
            "tones@1".to_string()
        }
    }

    type Engine = MonitoringEngine<Tones>;

    fn engine() -> Engine {
        let mut engine = MonitoringEngine::from_store(
            Store::open_in_memory().unwrap(),
            Tones,
            MonitoringConfig::new(Source::MobileIos),
        )
        .unwrap();
        engine.start_session(Utc::now(), 0);
        quiet(&mut engine, 3.0);
        engine
    }

    fn push(engine: &mut Engine, samples: &[f32]) {
        for chunk in samples.chunks(777) {
            engine.push_pcm_16k(chunk).unwrap();
        }
    }

    fn quiet(engine: &mut Engine, seconds: f32) {
        let samples = (seconds * 16_000.0) as usize;
        push(engine, &synth::white_noise(samples, 0.003, 7));
    }

    fn tone(engine: &mut Engine, hz: f32, amplitude: f32) {
        push(engine, &synth::sine(6_400, 16_000, hz, amplitude));
    }

    /// Tap, and let the room go on until there is an answer.
    fn report(engine: &mut Engine, class: EventType) -> MissedReport {
        let mut reply = engine.report_missed_sound(class).unwrap();
        for _ in 0..40 {
            match reply {
                MissedReply::Finished(report) => return *report,
                MissedReply::Listening => quiet(engine, 0.1),
            }
            reply = engine.missed_sound_reply().unwrap();
        }
        panic!("no answer within four seconds of audio");
    }

    /// Live events as (type they count as, whether the user reported them).
    fn events(engine: &Engine) -> Vec<(EventType, bool)> {
        let store = engine.store();
        let day = chrono::Duration::days(1);
        let mut events = store
            .events_in_range(Utc::now() - day, Utc::now() + day)
            .unwrap();
        events.reverse();
        events
            .iter()
            .map(|e| (e.effective_type(), store.is_user_reported(&e.uuid).unwrap()))
            .collect()
    }

    fn examples(engine: &Engine) -> Vec<(EventType, bool)> {
        let all = engine.store().classifier_enrollments().unwrap();
        all.iter().map(|e| (e.class, e.is_negative)).collect()
    }

    fn logged(report: &MissedReport) -> &Event {
        match &report.outcome {
            MissedOutcome::Logged { event, .. } => event,
            other => panic!("not logged: {other:?}"),
        }
    }

    #[test]
    fn a_missed_sound_becomes_a_confirmed_event_that_teaches() {
        let mut engine = engine();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 1.0);
        let report = report(&mut engine, EventType::Sniffle);
        let event = logged(&report).clone();
        assert!(report.history_changed && report.training_changed && report.sync_required);
        assert_eq!(report.undo_uuid(), Some(event.uuid.as_str()));
        assert!(
            report
                .message()
                .ends_with("and learned from it: 1 of 3 examples, 2 more needed."),
            "{}",
            report.message()
        );

        assert_eq!(events(&engine), [(EventType::Sniffle, true)]);
        assert_eq!(examples(&engine), [(EventType::Sniffle, false)]);
        // Stored as a detection is, with the score the detector gave the class.
        assert!((event.confidence - 0.1).abs() < 1e-6);
        assert_eq!(event.uncertainty, None);
        assert!(event.peak_snr_db().unwrap() > 20.0);
        let kept = engine
            .store()
            .event_embedding(&event.uuid)
            .unwrap()
            .unwrap();
        assert_eq!(kept.embedding.len(), 1024);
        assert!(kept.loudness.is_some());
        assert_eq!(kept.model_version.as_deref(), Some("tones@1"));
        assert_eq!(kept.capture_device_id, Some(event.device_id));
        let feedback = engine.store().event_feedback(&event.uuid).unwrap().unwrap();
        assert_eq!(feedback.state, EventFeedbackState::Confirmed);

        // It reaches the PHR like any other: the event first, then the feedback.
        let store = engine.store();
        assert_eq!(store.pending_events(10).unwrap()[0].uuid, event.uuid);
        assert!(store.due_feedback().unwrap().is_empty());
        store
            .mark_uploaded(std::slice::from_ref(&event.uuid), Utc::now())
            .unwrap();
        assert_eq!(store.due_feedback().unwrap()[0].0, event.uuid);

        // Nothing is made of the sound a second time.
        quiet(&mut engine, 5.0);
        engine.stop_session().unwrap();
        assert_eq!(engine.store().event_count().unwrap(), 1);
    }

    #[test]
    fn the_event_is_dated_to_the_sound_not_the_tap() {
        let mut engine = engine();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 6.0);
        let tapped = engine.pipeline().stream_ms();
        let event = logged(&report(&mut engine, EventType::Sniffle)).clone();
        let started = engine.session_started_at().unwrap();
        let at = (event.occurred_at - started).num_milliseconds();
        // The tone ran from 3.0 to 3.4 s.
        assert!((2_400..=3_000).contains(&at), "{at} (tap at {tapped})");
    }

    #[test]
    fn three_reports_teach_the_running_detector() {
        let mut engine = engine();
        for _ in 0..3 {
            tone(&mut engine, FAINT, LOUD);
            quiet(&mut engine, 1.0);
            logged(&report(&mut engine, EventType::Hawk));
            quiet(&mut engine, 8.0);
        }
        assert_eq!(engine.store().event_count().unwrap(), 3);
        // The same sound is now detected, without a restart.
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 5.0);
        assert_eq!(events(&engine)[3], (EventType::Hawk, false));
    }

    #[test]
    fn a_tap_waits_for_the_windows_that_began_before_it() {
        let mut engine = engine();
        tone(&mut engine, FAINT, LOUD);
        // Right as the sound ends, nothing about it has been analysed yet.
        assert_eq!(
            engine.report_missed_sound(EventType::Sniffle).unwrap(),
            MissedReply::Listening
        );
        assert_eq!(engine.store().event_count().unwrap(), 0);
        let mut waited = 0;
        let report = loop {
            quiet(&mut engine, 0.05);
            waited += 50;
            if let MissedReply::Finished(report) = engine.missed_sound_reply().unwrap() {
                break *report;
            }
        };
        assert!((1_000..=2_100).contains(&waited), "{waited} ms");
        logged(&report);
        quiet(&mut engine, 5.0);
        assert_eq!(engine.store().event_count().unwrap(), 1);
    }

    /// The answer cannot depend on how the audio was cut up.
    #[test]
    fn chunk_size_does_not_change_the_answer() {
        let answers: Vec<_> = [160, 777, 1600, 16_000, 64_000]
            .into_iter()
            .map(|chunk| {
                let mut engine = MonitoringEngine::from_store(
                    Store::open_in_memory().unwrap(),
                    Tones,
                    MonitoringConfig::new(Source::MobileIos),
                )
                .unwrap();
                let start = chrono::DateTime::UNIX_EPOCH;
                engine.start_session(start, 0);
                let mut signal = synth::white_noise(48_000, 0.003, 7);
                signal.extend(synth::sine(6_400, 16_000, FAINT, SOFT));
                signal.extend(synth::white_noise(16_000, 0.003, 8));
                signal.extend(synth::sine(6_400, 16_000, FAINT, LOUD));
                signal.extend(synth::white_noise(51_200, 0.003, 9));
                assert_eq!(signal.len(), 128_000);
                for part in signal.chunks(chunk) {
                    engine.push_pcm_16k(part).unwrap();
                }
                let event = logged(&report(&mut engine, EventType::Sniffle)).clone();
                let embedding = engine.store().get_event_embedding(&event.uuid).unwrap();
                (event.occurred_at, event.peak_dbfs, embedding)
            })
            .collect();
        assert!(answers.windows(2).all(|pair| pair[0] == pair[1]));
    }

    /// Between two misses the louder is taken, and its window rather than a
    /// neighbour that only caught the edge of it.
    #[test]
    fn the_sound_that_stood_out_most_is_chosen() {
        let mut engine = engine();
        tone(&mut engine, FAINT, SOFT);
        quiet(&mut engine, 2.0);
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 2.0);
        tone(&mut engine, FAINT, SOFT);
        quiet(&mut engine, 1.0);
        let event = logged(&report(&mut engine, EventType::Sniffle)).clone();
        let whole = 20.0 * (LOUD / 2f32.sqrt()).log10();
        assert!((event.peak_dbfs.unwrap() - whole).abs() < 0.5);
        // All 0.4 s of it, in a window of 0.975 s.
        let loudness = engine
            .store()
            .event_embedding(&event.uuid)
            .unwrap()
            .unwrap();
        let mean = loudness.loudness.unwrap().mean_dbfs;
        assert!((mean - (whole - 3.9)).abs() < 0.5, "{mean} vs {whole}");
    }

    /// Loudness gives way to a hint of the type, and to the time since.
    #[test]
    fn a_louder_noise_is_not_mistaken_for_the_sound() {
        let mut engine = engine();
        tone(&mut engine, NOISE, LOUD);
        quiet(&mut engine, 2.0);
        tone(&mut engine, FAINT, SOFT);
        quiet(&mut engine, 1.0);
        let report = report(&mut engine, EventType::Sniffle);
        assert!(logged(&report).peak_dbfs.unwrap() < -25.0);

        for (gap, chosen) in [(1.0, 0.1), (7.0, 0.07)] {
            let mut engine = self::engine();
            tone(&mut engine, NOISE, 0.1);
            quiet(&mut engine, gap);
            tone(&mut engine, NOISE, 0.07); // 3 dB less
            quiet(&mut engine, 1.0);
            let peak = logged(&self::report(&mut engine, EventType::Hawk)).peak_dbfs;
            let expected = 20.0 * (chosen / 2f32.sqrt()).log10();
            assert!((peak.unwrap() - expected).abs() < 0.5, "after {gap} s");
        }
    }

    #[test]
    fn a_sound_the_detector_logged_is_not_logged_again() {
        for wait in [0.5, 1.5, 4.5] {
            let mut engine = engine();
            tone(&mut engine, COUGH, LOUD);
            quiet(&mut engine, wait);
            let report = report(&mut engine, EventType::Cough);
            assert!(
                matches!(
                    report.outcome,
                    MissedOutcome::AlreadyLogged {
                        confirmed: true,
                        ..
                    }
                ),
                "after {wait} s: {:?}",
                report.outcome
            );
            assert!(report.history_changed);
            quiet(&mut engine, 5.0);
            engine.stop_session().unwrap();
            assert_eq!(events(&engine), [(EventType::Cough, false)]);
            assert_eq!(examples(&engine), [(EventType::Cough, false)]);

            // It was the detector's event, so undoing keeps it.
            engine
                .undo_missed_sound(report.undo_uuid().unwrap())
                .unwrap();
            assert_eq!(events(&engine), [(EventType::Cough, false)]);
            assert!(examples(&engine).is_empty());
        }
    }

    #[test]
    fn an_event_already_confirmed_is_left_alone() {
        let mut engine = engine();
        tone(&mut engine, COUGH, LOUD);
        quiet(&mut engine, 5.0);
        let first = report(&mut engine, EventType::Cough);
        let again = report(&mut engine, EventType::Cough);
        assert!(first.undo_uuid().is_some());
        assert_eq!(again.undo_uuid(), None);
        assert!(!again.history_changed && !again.sync_required);
        assert_eq!(examples(&engine).len(), 1);
    }

    /// The cough that was logged is louder, but the user reports the one that was not.
    #[test]
    fn a_missed_sound_is_found_beside_a_louder_logged_one_of_its_type() {
        let mut engine = engine();
        tone(&mut engine, COUGH, LOUD);
        quiet(&mut engine, 2.5);
        tone(&mut engine, FAINT, SOFT);
        quiet(&mut engine, 1.0);
        let first = report(&mut engine, EventType::Cough);
        assert!(logged(&first).peak_dbfs.unwrap() < -25.0);
        let both = [(EventType::Cough, false), (EventType::Cough, true)];
        assert_eq!(events(&engine), both);
        assert_eq!(examples(&engine).len(), 1, "the logged one is left alone");

        // An impatient second tap finds nothing more to log.
        let again = report(&mut engine, EventType::Cough);
        assert!(matches!(again.outcome, MissedOutcome::AlreadyLogged { .. }));
        assert_eq!(events(&engine), both);
    }

    /// Without a hint of the type the logged event is the better guess, but only
    /// until the user, having been told of it, reports the sound again.
    #[test]
    fn repeating_a_report_reaches_a_sound_without_a_hint() {
        let mut engine = engine();
        tone(&mut engine, COUGH, LOUD);
        quiet(&mut engine, 2.5);
        tone(&mut engine, NOISE, SOFT);
        quiet(&mut engine, 1.0);
        let first = report(&mut engine, EventType::Cough);
        assert!(matches!(
            first.outcome,
            MissedOutcome::AlreadyLogged {
                confirmed: true,
                ..
            }
        ));
        let second = report(&mut engine, EventType::Cough);
        assert!(logged(&second).peak_dbfs.unwrap() < -25.0);
        // And that is as far as repeating it goes.
        let third = report(&mut engine, EventType::Cough);
        assert_eq!(third.undo_uuid(), None);
        assert_eq!(
            events(&engine),
            [(EventType::Cough, false), (EventType::Cough, true)]
        );
    }

    #[test]
    fn tapping_twice_for_one_logged_sound_adds_nothing() {
        let mut engine = engine();
        tone(&mut engine, COUGH, LOUD);
        quiet(&mut engine, 1.0);
        report(&mut engine, EventType::Cough);
        let again = report(&mut engine, EventType::Cough);
        assert!(matches!(
            again.outcome,
            MissedOutcome::AlreadyLogged {
                confirmed: false,
                ..
            }
        ));
        quiet(&mut engine, 5.0);
        engine.stop_session().unwrap();
        assert_eq!(events(&engine), [(EventType::Cough, false)]);
        assert_eq!(examples(&engine).len(), 1);
    }

    #[test]
    fn another_type_corrects_the_event_and_undo_restores_the_answer_before() {
        for confirmed_before in [false, true] {
            let mut engine = engine();
            tone(&mut engine, COUGH, LOUD);
            quiet(&mut engine, 5.0);
            if confirmed_before {
                report(&mut engine, EventType::Cough);
            }
            let report = report(&mut engine, EventType::Hawk);
            assert!(matches!(
                report.outcome,
                MissedOutcome::Corrected {
                    was: EventType::Cough,
                    ..
                }
            ));
            assert!(report.message().contains("Changed it to hawk"));
            assert_eq!(events(&engine), [(EventType::Hawk, false)]);
            assert_eq!(examples(&engine).len(), 2, "a positive and a negative");

            let undone = engine
                .undo_missed_sound(report.undo_uuid().unwrap())
                .unwrap();
            assert_eq!(undone.message(), "Put the event back as it was.");
            assert_eq!(events(&engine), [(EventType::Cough, false)]);
            assert_eq!(examples(&engine).len(), usize::from(confirmed_before));
        }
    }

    /// A louder event of another type, logged correctly, is not what was missed.
    #[test]
    fn a_miss_after_a_logged_event_leaves_that_event_alone() {
        let mut engine = engine();
        tone(&mut engine, COUGH, LOUD);
        quiet(&mut engine, 2.5);
        tone(&mut engine, FAINT, SOFT);
        quiet(&mut engine, 1.0);
        logged(&report(&mut engine, EventType::Sniffle));
        assert_eq!(
            events(&engine),
            [(EventType::Cough, false), (EventType::Sniffle, true)]
        );
        assert_eq!(examples(&engine), [(EventType::Sniffle, false)]);
    }

    #[test]
    fn reporting_the_same_sound_again_does_not_repeat_it() {
        let mut engine = engine();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 1.0);
        logged(&report(&mut engine, EventType::Sniffle));
        let again = report(&mut engine, EventType::Sniffle);
        assert!(matches!(
            again.outcome,
            MissedOutcome::AlreadyLogged {
                confirmed: false,
                ..
            }
        ));
        // A slip of the finger is put right by picking the right type.
        let fixed = report(&mut engine, EventType::Hawk);
        assert!(matches!(fixed.outcome, MissedOutcome::Corrected { .. }));
        assert_eq!(events(&engine), [(EventType::Hawk, true)]);
        // Undo returns to the first report, and undoing that removes it.
        let uuid = fixed.undo_uuid().unwrap().to_string();
        engine.undo_missed_sound(&uuid).unwrap();
        assert_eq!(events(&engine), [(EventType::Sniffle, true)]);
        engine.undo_missed_sound(&uuid).unwrap();
        assert!(events(&engine).is_empty());

        // Nor does tapping twice settle for some other noise.
        let mut engine = self::engine();
        tone(&mut engine, NOISE, SOFT);
        quiet(&mut engine, 3.0);
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 1.0);
        logged(&report(&mut engine, EventType::Sniffle));
        report(&mut engine, EventType::Sniffle);
        assert_eq!(events(&engine).len(), 1);
        // Reporting the other type finds the other sound.
        logged(&report(&mut engine, EventType::Hawk));
        assert_eq!(
            events(&engine),
            [(EventType::Hawk, true), (EventType::Sniffle, true)]
        );

        // And the next sound of the first type is another event.
        let mut engine = self::engine();
        for amplitude in [LOUD, SOFT] {
            tone(&mut engine, FAINT, amplitude);
            quiet(&mut engine, 1.0);
            logged(&report(&mut engine, EventType::Sniffle));
        }
        assert_eq!(events(&engine).len(), 2);
    }

    #[test]
    fn undo_removes_the_event_and_what_it_taught() {
        let mut engine = engine();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 1.0);
        let first = report(&mut engine, EventType::Sniffle);
        let uuid = first.undo_uuid().unwrap().to_string();
        // Undo still works once monitoring has stopped.
        engine.stop_session().unwrap();
        let undone = engine.undo_missed_sound(&uuid).unwrap();
        assert!(undone.feedback.event_removed && undone.feedback.sync_required);
        assert!(undone.feedback.classifier_changed);
        assert!(events(&engine).is_empty());
        assert!(examples(&engine).is_empty());
        // Queued for the PHR, which may already have been sent the event.
        assert_eq!(
            engine.store().pending_tombstones(10).unwrap(),
            std::slice::from_ref(&uuid)
        );
        assert!(engine.store().due_feedback().unwrap().is_empty());

        let again = engine.undo_missed_sound(&uuid).unwrap();
        assert_eq!(again.message(), "There was nothing left to undo.");
    }

    #[test]
    fn an_undone_report_can_be_made_again() {
        let mut engine = engine();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 1.0);
        let first = report(&mut engine, EventType::Sniffle);
        engine
            .undo_missed_sound(first.undo_uuid().unwrap())
            .unwrap();
        logged(&report(&mut engine, EventType::Hawk));
        assert_eq!(events(&engine), [(EventType::Hawk, true)]);
    }

    #[test]
    fn nothing_heard_logs_nothing() {
        let mut engine = engine();
        let silent = report(&mut engine, EventType::Cough);
        assert_eq!(silent.outcome, MissedOutcome::NothingHeard);
        assert_eq!(
            silent.message(),
            "Nothing loud enough to learn from in the last 10 seconds, so nothing was logged."
        );
        assert_eq!(silent.undo_uuid(), None);

        // Nor does a sound from longer ago than that.
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 10.5);
        let late = report(&mut engine, EventType::Cough);
        assert_eq!(late.outcome, MissedOutcome::NothingHeard);
        assert_eq!(engine.store().event_count().unwrap(), 0);
        // And the pipeline soon forgets it.
        quiet(&mut engine, 4.0);
        assert_eq!(engine.pipeline().recent_windows().count(), 0);
    }

    #[test]
    fn a_sound_made_after_the_tap_is_not_chosen() {
        let mut engine = engine();
        engine.report_missed_sound(EventType::Cough).unwrap();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 2.0);
        assert_eq!(
            engine.missed_sound_reply().unwrap(),
            MissedReply::refused(MissedOutcome::NothingHeard)
        );
    }

    #[test]
    fn speech_is_never_learned_from() {
        let mut engine = engine();
        tone(&mut engine, SPEECH, LOUD);
        quiet(&mut engine, 1.0);
        let refused = report(&mut engine, EventType::Sniffle);
        assert_eq!(refused.outcome, MissedOutcome::OnlySpeech);
        assert!(examples(&engine).is_empty());

        // A quieter sound beside it still is.
        quiet(&mut engine, 1.0);
        tone(&mut engine, FAINT, SOFT);
        quiet(&mut engine, 1.0);
        let event = logged(&report(&mut engine, EventType::Sniffle)).clone();
        assert!(event.peak_dbfs.unwrap() < -25.0);
    }

    #[test]
    fn a_teach_take_is_not_a_missed_sound() {
        let mut engine = engine();
        engine.begin_take();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 1.0);
        let during = report(&mut engine, EventType::Hawk);
        assert_eq!(during.outcome, MissedOutcome::TeachInProgress);
        engine.cancel_take();
        // Performed for the take, so not to be reported afterwards either.
        let after = report(&mut engine, EventType::Hawk);
        assert_eq!(after.outcome, MissedOutcome::NothingHeard);

        // A take that begins while a report is being looked up ends the report.
        tone(&mut engine, FAINT, LOUD);
        engine.report_missed_sound(EventType::Hawk).unwrap();
        engine.begin_take();
        quiet(&mut engine, 2.5);
        engine.cancel_take();
        assert_eq!(
            engine.missed_sound_reply().unwrap(),
            MissedReply::refused(MissedOutcome::Interrupted)
        );
        assert_eq!(engine.store().event_count().unwrap(), 0);
    }

    #[test]
    fn stopping_forgets_what_was_heard() {
        let mut engine = engine();
        tone(&mut engine, FAINT, LOUD);
        quiet(&mut engine, 2.0);
        assert!(engine.pipeline().recent_windows().count() > 0);
        engine.report_missed_sound(EventType::Sniffle).unwrap();
        tone(&mut engine, FAINT, LOUD);
        engine.report_missed_sound(EventType::Sniffle).unwrap();
        engine.stop_session().unwrap();
        assert_eq!(engine.pipeline().recent_windows().count(), 0);
        let logged_before = engine.store().event_count().unwrap();

        let interrupted = MissedReply::refused(MissedOutcome::Interrupted);
        assert_eq!(engine.missed_sound_reply().unwrap(), interrupted.clone());
        assert_eq!(
            report(&mut engine, EventType::Sniffle).outcome,
            MissedOutcome::NotMonitoring
        );

        engine.start_session(Utc::now(), 0);
        assert_eq!(engine.missed_sound_reply().unwrap(), interrupted);
        quiet(&mut engine, 1.0);
        assert_eq!(
            report(&mut engine, EventType::Sniffle).outcome,
            MissedOutcome::NothingHeard
        );
        assert_eq!(engine.store().event_count().unwrap(), logged_before);
    }
}
