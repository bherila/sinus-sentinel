//! A platform-neutral monitoring session.
//!
//! The host captures and converts microphone audio to 16 kHz mono `f32` PCM,
//! then feeds it here. Keeping device APIs outside this crate lets macOS and iOS
//! use `AVAudioSession`/`AVAudioEngine` while the detector and persistence remain
//! identical across clients.

use std::path::Path;

use chrono::{DateTime, Utc};
use sinus_core::classify::embed::Embedder;
use sinus_core::classify::loudness::LoudnessProfiles;
use sinus_core::classify::proto::PrototypeMatcher;
use sinus_core::error::{Error, Result};
use sinus_core::gate::GateDiagnostics;
use sinus_core::pipeline::{EventContext, PipelineConfig, StreamingPipeline};
use sinus_core::store::Store;
use sinus_core::types::{Event, EventType, Source};

use crate::missed::{self, MissedOutcome, MissedReply, MissedSounds, MissedUndo};
use crate::teach::{self, DuplicateChoice, PendingTake, TakeOutcome, TeachResult};

/// Cosine similarity a personalized prototype must reach to fire, and how far a
/// negative prototype must beat the positive to veto it. Shared so the desktop
/// capture thread, the Apple bridge and Teach-mode scoring cannot drift apart —
/// a take enrolled under one threshold and matched under another would score
/// differently in the UI than in the detector.
pub const PROTOTYPE_SIM_THRESHOLD: f32 = 0.65;
pub const PROTOTYPE_NEGATIVE_MARGIN: f32 = 0.05;

/// What the *platform* contributes. Everything else — sensitivity, the device
/// identity, the battery policy — is read from the store the shells share, so
/// two clients on one machine cannot disagree about it.
#[derive(Debug, Clone)]
pub struct MonitoringConfig {
    pub source: Source,
}

impl MonitoringConfig {
    pub fn new(source: Source) -> Self {
        Self { source }
    }
}

/// Owns one store connection and one streaming detector. It deliberately does
/// not open a microphone or spawn a thread; those are platform lifecycle
/// responsibilities.
pub struct MonitoringEngine<E: Embedder> {
    store: Store,
    pipeline: StreamingPipeline<E>,
    coverage: crate::coverage::Coverage,
    config: MonitoringConfig,
    device_id: String,
    context: Option<EventContext>,
    suppress_persistence: bool,
    /// Room floor when the Teach take in progress began.
    take_floor_dbfs: Option<f32>,
    /// A near-duplicate take waiting for the user's answer. In memory only, so
    /// quitting discards it.
    pending_duplicate: Option<PendingTake>,
    missed: MissedSounds,
}

impl<E: Embedder> Drop for MonitoringEngine<E> {
    fn drop(&mut self) {
        self.coverage.finish(&self.store);
    }
}

impl<E: Embedder> MonitoringEngine<E> {
    pub fn open(db_path: impl AsRef<Path>, embedder: E, config: MonitoringConfig) -> Result<Self> {
        Self::from_store(Store::open(db_path)?, embedder, config)
    }

    pub fn from_store(store: Store, embedder: E, config: MonitoringConfig) -> Result<Self> {
        let pipeline_config = match config.source {
            Source::DesktopMac | Source::DesktopWin => PipelineConfig::passive_live_monitoring(),
            Source::MobileIos | Source::MobileAndroid => {
                PipelineConfig::user_initiated_live_monitoring()
            }
        };
        let mut pipeline = StreamingPipeline::new(pipeline_config, embedder);
        // Sensitivity is a synced, user-visible setting: honor whatever the store
        // holds instead of letting each shell impose its own starting value.
        pipeline.set_sensitivity(crate::settings::sensitivity(&store));
        if let Some(prototypes) = prototypes_from_store(&store)? {
            pipeline = pipeline.with_prototypes(prototypes);
        }
        let device_id = crate::settings::ensure_device_id(&store);
        Ok(Self {
            store,
            pipeline,
            coverage: Default::default(),
            config,
            device_id,
            context: None,
            suppress_persistence: false,
            take_floor_dbfs: None,
            pending_duplicate: None,
            missed: MissedSounds::default(),
        })
    }

    pub fn start_session(&mut self, started_at: DateTime<Utc>, tz_offset_min: i32) {
        self.coverage.finish(&self.store);
        self.pipeline.reset_stream();
        self.missed.reset();
        self.context = Some(EventContext {
            base_time: started_at,
            tz_offset_min,
            device_id: self.device_id.clone(),
            source: self.config.source,
            model_version: self.pipeline.model_version(),
        });
    }

    pub fn is_monitoring(&self) -> bool {
        self.context.is_some()
    }

    pub fn push_pcm_16k(&mut self, samples: &[f32]) -> Result<Vec<Event>> {
        let Some(context) = &self.context else {
            return Err(Error::Config(
                "start a monitoring session before pushing audio".to_string(),
            ));
        };
        let before = self.pipeline.stream_ms();
        let detected = self.pipeline.push(samples)?;
        if !self.suppress_persistence {
            self.coverage.record(
                &self.store,
                context.base_time,
                before,
                self.pipeline.stream_ms(),
            );
        }
        self.persist(detected)
    }

    /// Flush tail state, persist any final event, and make subsequent PCM invalid
    /// until a new session is explicitly started.
    pub fn stop_session(&mut self) -> Result<Vec<Event>> {
        self.coverage.finish(&self.store);
        let result = self.stop_session_inner();
        // Cleared unconditionally, even on the error path above: a crash or a
        // forgotten un-suppress must not leave the *next* session permanently mute.
        self.cancel_take();
        result
    }

    fn stop_session_inner(&mut self) -> Result<Vec<Event>> {
        if self.context.is_none() {
            return Ok(Vec::new());
        }
        let detected = self.pipeline.flush()?;
        let events = self.persist(detected)?;
        self.context = None;
        self.pipeline.reset_stream();
        self.missed.reset();
        Ok(events)
    }

    pub fn set_sensitivity(&mut self, sensitivity: f32) -> Result<()> {
        let sensitivity = sensitivity.clamp(0.0, 1.0);
        self.pipeline.set_sensitivity(sensitivity);
        crate::settings::set_sensitivity(&self.store, sensitivity)
    }

    pub fn reload_enrollments(&mut self) -> Result<()> {
        self.pipeline
            .set_prototypes(prototypes_from_store(&self.store)?);
        Ok(())
    }

    pub fn coverage(&self) -> crate::coverage::Coverage {
        self.coverage.clone()
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// The energy gate is open — a sound is arriving and is being classified.
    /// Drives the UI's "heard something" indicator.
    pub fn gate_open(&self) -> bool {
        self.pipeline.gate_open()
    }

    pub fn gate_diagnostics(&self) -> GateDiagnostics {
        self.pipeline.gate_diagnostics()
    }

    pub fn model_version(&self) -> String {
        self.pipeline.model_version()
    }

    /// While set, detections are still computed — so the gate, the noise floor and
    /// the sessionizer's cooldowns stay continuous — but nothing is persisted.
    /// A Teach take needs exactly this: the user performs the sound on purpose,
    /// and tearing the stream down instead would reset the sample clock and skew
    /// the timestamps of every event after it.
    ///
    /// Not what quiet hours use. Those release the microphone entirely
    /// (SPEC §8.3), because the reason to be silent then is that nobody is at the
    /// machine — and a mic held open for hours to discard everything it hears is
    /// the one thing that privacy guarantee exists to rule out.
    pub fn set_suppress_persistence(&mut self, suppress: bool) {
        self.suppress_persistence = suppress;
    }

    pub fn suppress_persistence(&self) -> bool {
        self.suppress_persistence
    }

    /// Start a Teach take: suppress persistence and remember the room floor now,
    /// before the take's own sound can move it. Starting another take discards
    /// one still waiting for [`MonitoringEngine::resolve_duplicate`].
    pub fn begin_take(&mut self) {
        self.pending_duplicate = None;
        self.missed.take_began();
        self.suppress_persistence = true;
        self.take_floor_dbfs = self.pipeline.gate_diagnostics().room_floor_dbfs();
    }

    /// Resume persisting and forget the take in progress, if any.
    pub fn cancel_take(&mut self) {
        if self.suppress_persistence {
            self.missed.take_ended(&self.pipeline);
        }
        self.suppress_persistence = false;
        self.take_floor_dbfs = None;
    }

    /// Re-read the settings a PHR pull can change under us (today: sensitivity).
    pub fn reload_settings(&mut self) -> Result<()> {
        self.pipeline
            .set_sensitivity(crate::settings::sensitivity(&self.store));
        Ok(())
    }

    /// Score and persist a Teach take against this engine's own pipeline and store,
    /// then reload prototypes so the new example takes effect immediately. A
    /// near-duplicate is not stored: it waits for
    /// [`MonitoringEngine::resolve_duplicate`] while monitoring carries on.
    /// Always clears `suppress_persistence` — a take that fails must not leave the
    /// detector permanently mute.
    pub fn enroll_take(&mut self, class: EventType, samples: &[f32]) -> Result<TakeOutcome> {
        self.pending_duplicate = None;
        let result = teach::enroll_take(
            &self.store,
            &self.pipeline,
            class,
            samples,
            self.take_floor_dbfs,
        )
        .and_then(|outcome| {
            match &outcome {
                TakeOutcome::Saved(_) => self.reload_enrollments()?,
                TakeOutcome::NearDuplicate(pending) => {
                    self.pending_duplicate = Some(pending.clone())
                }
            }
            Ok(outcome)
        });
        // Cleared on both branches: a take that fails must not leave the detector
        // permanently mute (see `set_suppress_persistence` doc comment).
        self.cancel_take();
        result
    }

    /// Save the near-duplicate take the user was asked about. The question stays
    /// open if storing it fails, so it can be answered again.
    pub fn resolve_duplicate(&mut self, choice: DuplicateChoice) -> Result<TeachResult> {
        let pending = self
            .pending_duplicate
            .as_ref()
            .ok_or_else(|| Error::Config("no take is waiting for a decision".to_string()))?;
        let result = teach::resolve_duplicate(&self.store, pending, choice)?;
        self.pending_duplicate = None;
        self.reload_enrollments()?;
        Ok(result)
    }

    /// Drop the take the user was asked about; existing training is untouched.
    pub fn discard_duplicate(&mut self) {
        self.pending_duplicate = None;
    }

    /// The user says they just made a sound of this class that was not logged. Ask
    /// [`missed_sound_reply`](Self::missed_sound_reply) for the outcome if this
    /// answers [`MissedReply::Listening`]. See [`crate::missed`].
    pub fn report_missed_sound(&mut self, class: EventType) -> Result<MissedReply> {
        let refusal = if self.context.is_none() {
            Some(MissedOutcome::NotMonitoring)
        } else if self.suppress_persistence {
            Some(MissedOutcome::TeachInProgress)
        } else {
            None
        };
        if let Some(refusal) = refusal {
            return Ok(MissedReply::refused(refusal));
        }
        self.missed.report(&self.pipeline, class);
        self.missed_sound_reply()
    }

    /// Where the last report stands. Monitoring must keep running meanwhile.
    pub fn missed_sound_reply(&mut self) -> Result<MissedReply> {
        let Some(context) = &self.context else {
            return Ok(MissedReply::refused(MissedOutcome::Interrupted));
        };
        self.missed.reply(&self.store, &mut self.pipeline, context)
    }

    /// Take back what a report did to an event. Works after monitoring has stopped.
    pub fn undo_missed_sound(&mut self, event_uuid: &str) -> Result<MissedUndo> {
        self.missed
            .undo(&self.store, &mut self.pipeline, event_uuid)
    }

    #[cfg(test)]
    pub(crate) fn pipeline(&self) -> &StreamingPipeline<E> {
        &self.pipeline
    }

    #[cfg(test)]
    pub(crate) fn session_started_at(&self) -> Option<DateTime<Utc>> {
        self.context.as_ref().map(|context| context.base_time)
    }

    fn persist(&mut self, detected: Vec<sinus_core::session::DetectedEvent>) -> Result<Vec<Event>> {
        // The pipeline must run regardless of suppression (see push_pcm_16k) so the
        // gate, noise floor and cooldowns stay continuous; only the store write is
        // skipped here.
        if self.suppress_persistence {
            return Ok(Vec::new());
        }
        let context = self
            .context
            .as_ref()
            .ok_or_else(|| Error::Config("monitoring session is not active".to_string()))?;
        let mut events = Vec::with_capacity(detected.len());
        for detected in detected {
            let event = missed::store_detection(&self.store, &self.pipeline, context, &detected)?;
            self.missed.detected(&event, &detected);
            events.push(event);
        }
        Ok(events)
    }
}

/// Build the personalized matcher from every stored Teach-mode enrollment, or
/// `None` when the user has taught nothing yet (in which case the pipeline runs
/// the generic decision rules alone).
pub fn prototypes_from_store(store: &Store) -> Result<Option<PrototypeMatcher>> {
    let Some(matcher) =
        store.prototype_matcher(PROTOTYPE_SIM_THRESHOLD, PROTOTYPE_NEGATIVE_MARGIN)?
    else {
        return Ok(None);
    };
    // Levels are only comparable on one microphone, so the profiles are this
    // machine's own. The pipeline ignores them while loudness ranking is off.
    let loudness = LoudnessProfiles::from_samples(
        &store.classifier_loudness_samples()?,
        &crate::settings::ensure_device_id(store),
    );
    Ok(Some(matcher.with_loudness_profiles(loudness)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sinus_core::classify::embed::BandHeuristicEmbedder;
    use sinus_core::synth;

    fn engine() -> MonitoringEngine<BandHeuristicEmbedder> {
        MonitoringEngine::from_store(
            Store::open_in_memory().unwrap(),
            BandHeuristicEmbedder,
            MonitoringConfig::new(Source::MobileIos),
        )
        .unwrap()
    }

    fn desktop_engine() -> MonitoringEngine<BandHeuristicEmbedder> {
        MonitoringEngine::from_store(
            Store::open_in_memory().unwrap(),
            BandHeuristicEmbedder,
            MonitoringConfig::new(Source::DesktopMac),
        )
        .unwrap()
    }

    #[test]
    fn pcm_requires_an_explicit_session() {
        let mut engine = engine();
        let error = engine.push_pcm_16k(&[0.0; 800]).unwrap_err();
        assert!(error.to_string().contains("start a monitoring session"));
    }

    #[test]
    fn session_persists_events_and_stops_cleanly() {
        let mut engine = engine();
        let now = Utc::now();
        engine.start_session(now, 0);

        let mut signal = synth::white_noise(16_000, 0.003, 1);
        signal.extend(synth::sine(32_000, 16_000, 300.0, 0.6));
        signal.extend(synth::white_noise(16_000, 0.003, 2));

        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk).unwrap());
        }
        emitted.extend(engine.stop_session().unwrap());

        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].event_type, EventType::Cough);
        assert_eq!(emitted[0].source, Source::MobileIos);
        assert_eq!(engine.store().event_count().unwrap(), 1);
        assert!(!engine.is_monitoring());
    }

    #[test]
    fn mobile_session_detects_an_event_that_begins_at_sample_zero() {
        let mut engine = engine();
        let mut signal = synth::sine(32_000, 16_000, 300.0, 0.6);
        signal.extend(synth::white_noise(16_000, 0.003, 211));
        engine.start_session(Utc::now(), 0);
        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk).unwrap());
        }
        emitted.extend(engine.stop_session().unwrap());
        assert_eq!(emitted.len(), 1, "events: {emitted:?}");
    }

    #[test]
    fn desktop_resume_preserves_room_floor_without_recalibrating() {
        let mut engine = desktop_engine();
        engine.start_session(Utc::now(), 0);
        engine
            .push_pcm_16k(&synth::white_noise(16_000, 0.003, 221))
            .unwrap();
        assert!(!engine.gate_diagnostics().calibrating);
        let learned = engine.gate_diagnostics().ambient_floor_db;
        engine.stop_session().unwrap();

        engine.start_session(Utc::now(), 0);
        assert!(!engine.gate_diagnostics().calibrating);
        assert_eq!(engine.gate_diagnostics().ambient_floor_db, learned);
        engine
            .push_pcm_16k(&synth::sine(800, 16_000, 300.0, 0.6))
            .unwrap();
        assert!(engine.gate_open(), "the first resumed hop must be heard");
    }

    #[test]
    fn sustained_ambient_adaptation_persists_at_most_one_false_session() {
        let mut engine = mock_cough_engine_for(Source::DesktopMac, 0.99);
        engine.start_session(Utc::now(), 0);
        let mut signal = synth::white_noise(16_000, 0.003, 231);
        signal.extend(synth::sine(16_000 * 12, 16_000, 120.0, 0.014));

        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk).unwrap());
        }
        emitted.extend(engine.stop_session().unwrap());
        assert!(
            emitted.len() <= 1,
            "one stationary ambient onset must not create repeated persisted events: {emitted:?}"
        );
        assert!(engine.gate_diagnostics().ambient_floor_db > -43.0);
    }

    /// The cough signal `session_persists_events_and_stops_cleanly` relies on —
    /// factored out so the suppression test can push it twice.
    fn cough_signal() -> Vec<f32> {
        let mut signal = synth::white_noise(16_000, 0.003, 1);
        signal.extend(synth::sine(32_000, 16_000, 300.0, 0.6));
        signal.extend(synth::white_noise(16_000, 0.003, 2));
        signal
    }

    #[test]
    fn suppressed_pcm_still_advances_the_pipeline_but_persists_nothing() {
        let mut engine = engine();
        let signal = cough_signal();

        engine.start_session(Utc::now(), 0);
        engine.set_suppress_persistence(true);
        assert!(engine.suppress_persistence());
        for chunk in signal.chunks(777) {
            // The pipeline still runs — and returns its usual detections — under
            // suppression; only the store write is skipped.
            engine.push_pcm_16k(chunk).unwrap();
        }
        engine.stop_session().unwrap();
        assert_eq!(engine.store().event_count().unwrap(), 0);

        // Clearing suppression and feeding the identical signal again must now
        // persist, proving the flag alone gated the write, not some broken state
        // left over from the suppressed pass.
        engine.set_suppress_persistence(false);
        assert!(!engine.suppress_persistence());
        engine.start_session(Utc::now(), 0);
        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk).unwrap());
        }
        emitted.extend(engine.stop_session().unwrap());
        assert_eq!(emitted.len(), 1);
        assert_eq!(engine.store().event_count().unwrap(), 1);
    }

    #[test]
    fn stop_session_clears_suppression_defensively() {
        let mut active_engine = engine();
        active_engine.start_session(Utc::now(), 0);
        active_engine.set_suppress_persistence(true);
        active_engine.stop_session().unwrap();
        assert!(!active_engine.suppress_persistence());

        // Also clears when no session was active — a stray cancel-before-start
        // must not leave a future session muted.
        let mut idle_engine = engine();
        idle_engine.set_suppress_persistence(true);
        idle_engine.stop_session().unwrap();
        assert!(!idle_engine.suppress_persistence());
    }

    /// A cough score that only clears the effective threshold at neutral-or-higher
    /// sensitivity: cough's base threshold is 0.30, and the sensitivity factor
    /// ranges ×0.5 (loosest) to ×1.5 (strictest), so 0.35 clears 0.30 (neutral)
    /// but not 0.45 (sensitivity 0.0). `MockEmbedder` fixes the score regardless
    /// of the audio fed in, which is what lets a plain amplitude signal (needed
    /// to open the real energy gate) drive a controlled decision score.
    fn mock_cough_engine(cough_score: f32) -> MonitoringEngine<sinus_core::classify::MockEmbedder> {
        mock_cough_engine_for(Source::MobileIos, cough_score)
    }

    fn mock_cough_engine_for(
        source: Source,
        cough_score: f32,
    ) -> MonitoringEngine<sinus_core::classify::MockEmbedder> {
        use sinus_core::classify::{
            embed::AUDIOSET_CLASSES, AudiosetMap, MockEmbedder, WindowFeatures, EMBED_DIM,
        };

        let mut audioset_scores = vec![0.0f32; AUDIOSET_CLASSES];
        audioset_scores[AudiosetMap::default().cough] = cough_score;
        let embedder = MockEmbedder {
            features: WindowFeatures {
                audioset_scores: Some(audioset_scores),
                embedding: vec![0.0; EMBED_DIM],
                energy_peak: false,
            },
            version: "mock@test".to_string(),
        };
        MonitoringEngine::from_store(
            Store::open_in_memory().unwrap(),
            embedder,
            MonitoringConfig::new(source),
        )
        .unwrap()
    }

    #[test]
    fn reload_settings_picks_up_a_sensitivity_written_directly_to_the_store() {
        let mut engine = mock_cough_engine(0.35);
        let signal = cough_signal();

        // At the store's default sensitivity (0.5, neutral factor) 0.35 clears
        // cough's 0.30 threshold and fires.
        engine.start_session(Utc::now(), 0);
        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk).unwrap());
        }
        emitted.extend(engine.stop_session().unwrap());
        assert_eq!(
            emitted.len(),
            1,
            "0.35 should clear cough's threshold at neutral sensitivity"
        );

        // Written straight to the store, bypassing `set_sensitivity`, the way a
        // PHR pull lands a synced value: the live pipeline must not see it until
        // `reload_settings` is called.
        crate::settings::set_sensitivity(engine.store(), 0.0).unwrap();
        engine.start_session(Utc::now(), 0);
        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk).unwrap());
        }
        emitted.extend(engine.stop_session().unwrap());
        assert_eq!(
            emitted.len(),
            1,
            "unreloaded pipeline should still be at the old sensitivity"
        );

        engine.reload_settings().unwrap();
        engine.start_session(Utc::now(), 0);
        let mut emitted = Vec::new();
        for chunk in signal.chunks(777) {
            emitted.extend(engine.push_pcm_16k(chunk).unwrap());
        }
        emitted.extend(engine.stop_session().unwrap());
        assert!(
            emitted.is_empty(),
            "reload_settings should have applied sensitivity=0.0, raising the \
             threshold above 0.35"
        );
    }

    #[test]
    fn enroll_take_scores_a_live_take_and_clears_suppression() {
        let mut engine = engine();
        engine.set_suppress_persistence(true);

        let samples = synth::sine(48_000, 16_000, 300.0, 0.6);
        let result = saved(engine.enroll_take(EventType::Cough, &samples).unwrap());

        assert_eq!(result.class, EventType::Cough);
        assert_eq!(result.examples, 1);
        assert!(!engine.suppress_persistence());
    }

    #[test]
    fn persisted_events_retain_window_loudness_and_device() {
        let mut engine = engine();
        engine.start_session(Utc::now(), 0);
        let mut signal = synth::white_noise(16_000, 0.003, 1);
        signal.extend(synth::sine(32_000, 16_000, 300.0, 0.6));
        signal.extend(synth::white_noise(16_000, 0.003, 2));
        let mut events = engine.push_pcm_16k(&signal).unwrap();
        events.extend(engine.stop_session().unwrap());

        let retained = engine
            .store()
            .event_embedding(&events[0].uuid)
            .unwrap()
            .unwrap();
        let loudness = retained.loudness.expect("levels retained");
        assert!(loudness.peak_dbfs > loudness.noise_floor_dbfs + 20.0);
        assert_eq!(
            retained.capture_device_id.as_ref(),
            Some(&events[0].device_id)
        );
        assert_eq!(retained.model_version, Some(engine.model_version()));

        crate::flag::confirm_event(engine.store(), &events[0].uuid).unwrap();
        let feedback = engine
            .store()
            .event_feedback(&events[0].uuid)
            .unwrap()
            .unwrap();
        assert_eq!(feedback.peak_dbfs, Some(loudness.peak_dbfs));
        assert_eq!(feedback.mean_dbfs, Some(loudness.mean_dbfs));
        assert_eq!(feedback.noise_floor_dbfs, Some(loudness.noise_floor_dbfs));
    }

    /// Takes recorded here teach this machine a loudness profile; the same rows
    /// read on another machine do not.
    #[test]
    fn loudness_profiles_come_from_this_devices_takes() {
        let mut engine = engine();
        engine.start_session(Utc::now(), 0);
        engine
            .push_pcm_16k(&synth::white_noise(16_000 * 5, 0.003, 3))
            .unwrap();
        let mut snr = 0.0;
        // Distinct sounds at one level, so that all three count.
        for (taken, hz) in [(1, 300.0), (2, 600.0), (3, 1000.0)] {
            let tone = synth::sine(teach::TEACH_TAKE_SAMPLES, 16_000, hz, 0.3);
            engine.begin_take();
            let result = saved(engine.enroll_take(EventType::Hawk, &tone).unwrap());
            snr = result.peak_snr_db.unwrap();
            let matcher = prototypes_from_store(engine.store()).unwrap().unwrap();
            assert_eq!(matcher.loudness_profiles().is_empty(), taken < 3);
        }

        let profile = |store: &Store| {
            let matcher = prototypes_from_store(store).unwrap().unwrap();
            assert!(!matcher.is_empty(), "the embeddings themselves carry over");
            matcher.loudness_profiles().get(EventType::Hawk).copied()
        };
        let learned = profile(engine.store()).unwrap();
        assert_eq!(learned.examples, 3);
        assert!((learned.median_peak_snr_db - snr).abs() < 0.01);

        engine
            .store()
            .setting_set(crate::settings::DEVICE_ID, "another-machine")
            .unwrap();
        assert_eq!(profile(engine.store()), None);
    }

    /// A take started before any room was heard is still learned from, but does
    /// not record a dB-over-room figure made up from the default floor.
    #[test]
    fn take_snr_is_unknown_until_the_room_has_been_heard() {
        let mut engine = engine();
        engine.start_session(Utc::now(), 0);
        engine.push_pcm_16k(&vec![0.0; 16_000 * 8]).unwrap();
        engine.begin_take();
        let tone = synth::sine(teach::TEACH_TAKE_SAMPLES, 16_000, 300.0, 0.3);
        let result = saved(engine.enroll_take(EventType::Hawk, &tone).unwrap());
        assert!(result.peak_dbfs.is_some());
        assert_eq!(result.peak_snr_db, None);
        assert_eq!(engine.store().enrollments().unwrap()[0].peak_snr_db, None);
    }

    /// A sound held for the whole take gets adopted as the room by the time the
    /// take ends; the recorded SNR must still use the floor from before it.
    #[test]
    fn take_snr_uses_the_floor_from_before_the_take() {
        let mut engine = engine();
        engine.start_session(Utc::now(), 0);
        engine
            .push_pcm_16k(&synth::white_noise(16_000 * 5, 0.003, 3))
            .unwrap();
        let before = engine.gate_diagnostics().room_floor_dbfs().unwrap();
        engine.begin_take();
        let tone = synth::sine(teach::TEACH_TAKE_SAMPLES, 16_000, 300.0, 0.3);
        engine
            .push_pcm_16k(&synth::sine(16_000 * 8, 16_000, 300.0, 0.3))
            .unwrap();
        let after = engine.gate_diagnostics().room_floor_dbfs().unwrap();
        assert!(after > before + 10.0, "the tone polluted the floor");

        let result = saved(engine.enroll_take(EventType::Hawk, &tone).unwrap());
        assert_eq!(result.peak_snr_db, Some(result.peak_dbfs.unwrap() - before));
        assert!(!engine.suppress_persistence());

        // The remembered floor belongs to that take alone.
        let other = synth::sine(teach::TEACH_TAKE_SAMPLES, 16_000, 1000.0, 0.3);
        let unannounced = saved(engine.enroll_take(EventType::Hawk, &other).unwrap());
        assert_eq!(unannounced.peak_snr_db, None);
    }

    fn saved(outcome: TakeOutcome) -> TeachResult {
        match outcome {
            TakeOutcome::Saved(result) => result,
            TakeOutcome::NearDuplicate(pending) => panic!("asked instead: {}", pending.question()),
        }
    }

    /// A near-duplicate waits across the end of the session it was recorded in,
    /// without holding up monitoring, until it is answered or superseded.
    #[test]
    fn a_near_duplicate_waits_for_the_user() {
        let mut engine = engine();
        engine.start_session(Utc::now(), 0);
        let tone = synth::sine(teach::TEACH_TAKE_SAMPLES, 16_000, 300.0, 0.6);
        let takes = |engine: &MonitoringEngine<BandHeuristicEmbedder>| {
            let takes = engine.store().guided_takes(EventType::Hawk).unwrap();
            takes.into_iter().map(|take| take.uuid).collect::<Vec<_>>()
        };
        // Without a floor, so that similarity alone decides.
        let repeat = |engine: &mut MonitoringEngine<BandHeuristicEmbedder>| {
            engine.set_suppress_persistence(true);
            let outcome = engine.enroll_take(EventType::Hawk, &tone).unwrap();
            assert!(matches!(outcome, TakeOutcome::NearDuplicate(_)));
            assert!(!engine.suppress_persistence(), "monitoring carries on");
        };
        saved(engine.enroll_take(EventType::Hawk, &tone).unwrap());
        let first = takes(&engine);
        assert!(engine.resolve_duplicate(DuplicateChoice::KeepBoth).is_err());

        repeat(&mut engine);
        engine.discard_duplicate();
        assert!(engine.resolve_duplicate(DuplicateChoice::Replace).is_err());

        // Starting another take discards the one still waiting.
        repeat(&mut engine);
        engine.begin_take();
        engine.cancel_take();
        assert!(engine.resolve_duplicate(DuplicateChoice::Replace).is_err());
        assert_eq!(takes(&engine), first);

        repeat(&mut engine);
        engine.stop_session().unwrap();
        let result = engine.resolve_duplicate(DuplicateChoice::Replace).unwrap();
        assert_eq!(result.examples, 1);
        assert_eq!(takes(&engine).len(), 1);
        assert_ne!(takes(&engine), first);
        // Answered once.
        assert!(engine.resolve_duplicate(DuplicateChoice::Replace).is_err());
    }
}
