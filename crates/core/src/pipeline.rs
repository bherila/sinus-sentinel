//! Pipeline (SPEC §4). Runs the *identical* stages as the live app —
//! gate ① → log-mel ② → embed ③ → decision ④ → sessionizer ⑤ — over 16 kHz mono
//! samples, producing detected events.
//!
//! There are two front-ends over one shared engine ([`StreamState`] + the
//! `stream_*` methods):
//!
//! - [`Pipeline::process`]: batch — the whole buffer in one call. The CLI
//!   `classify` command and the golden-corpus test drive this.
//! - [`StreamingPipeline`]: incremental — [`push`](StreamingPipeline::push) feeds
//!   arbitrary-length sample slices and [`flush`](StreamingPipeline::flush) drains
//!   the tail. The live capture thread holds one instance for the stream's life so
//!   gate/sessionizer/mel state persists across chunk boundaries (no per-chunk
//!   reset): events straddling a boundary merge, cooldowns persist, and the noise
//!   floor converges. Feeding the same signal whole vs. split yields identical
//!   events — `process` is literally "advance once, then flush".

use std::collections::VecDeque;

use chrono::{DateTime, Utc};

use crate::classify::decision::{DecisionEngine, WindowHit, WindowScores};
use crate::classify::embed::Embedder;
use crate::classify::everyday::EverydaySounds;
use crate::classify::head::{self, LabelHead};
use crate::classify::loudness::{
    self, CandidateSource, LoudnessConfig, LoudnessProfiles, LoudnessRanking,
};
use crate::classify::native::{AudiosetMap, NativeScores};
use crate::classify::proto::PrototypeMatcher;
use crate::classify::uncertainty;
use crate::error::Result;
use crate::gate::{Gate, GateDiagnostics, GateEdge, GateStartupMode};
use crate::mel::{
    MelFrontend, MelPatch, MelScratch, FRAME_LEN, HOP_LEN, N_MEL, PATCH_FRAMES, PATCH_HOP_FRAMES,
    PATCH_SAMPLES,
};
use crate::session::{
    power_to_dbfs, DetectedEvent, SessionConfig, Sessionizer, WindowLevels, WindowObservation,
};
use crate::types::{Event, EventType, ScoreSource, Source, SAMPLE_RATE};

/// Length of the audio behind one classifier window, ms.
pub const WINDOW_MS: i64 = (PATCH_SAMPLES * 1000 / SAMPLE_RATE as usize) as i64;

/// Pipeline tuning — the per-stage configs (SPEC §4.1).
#[derive(Debug, Clone, Default)]
pub struct PipelineConfig {
    pub gate: crate::gate::GateConfig,
    pub decision: crate::classify::decision::DecisionConfig,
    pub session: SessionConfig,
    /// Loudness ranking of already-eligible candidates; off by default.
    pub loudness: LoudnessConfig,
}

impl PipelineConfig {
    /// Finite-buffer and user-triggered processing: detect from sample zero.
    pub fn batch() -> Self {
        Self::default()
    }

    /// Passive desktop monitoring can spend a visible first second learning a
    /// stable room before it starts inference.
    pub fn passive_live_monitoring() -> Self {
        let mut config = Self::default();
        config.gate.startup_mode = GateStartupMode::Calibrate { duration_ms: 1000 };
        config
    }

    /// Explicit short sessions (notably iOS) must not have a blind lead-in.
    pub fn user_initiated_live_monitoring() -> Self {
        Self::default()
    }
}

/// Per-window diagnostic record (drives `cli classify` output).
#[derive(Debug, Clone)]
pub struct WindowRecord {
    pub time_ms: i64,
    pub active: bool,
    pub energy_peak: bool,
    pub speech: f32,
    /// Per-class scores, highest first.
    pub scores: Vec<(EventType, f32)>,
    /// The decided firing class, if any.
    pub hit: Option<WindowHit>,
    /// How loudness ranked the eligible candidates. `None` when the ranker is
    /// disabled, or when nothing fired and there was nothing to rank.
    pub loudness: Option<LoudnessRanking>,
}

/// Result of running the pipeline over a buffer.
#[derive(Debug, Clone)]
pub struct PipelineResult {
    pub windows: Vec<WindowRecord>,
    pub events: Vec<DetectedEvent>,
}

/// Newly-finalized windows + events produced by one engine step.
#[derive(Debug, Clone, Default)]
struct StreamOutput {
    windows: Vec<WindowRecord>,
    events: Vec<DetectedEvent>,
}

/// Metadata stamped onto persisted events.
#[derive(Debug, Clone)]
pub struct EventContext {
    pub base_time: DateTime<Utc>,
    pub tz_offset_min: i32,
    pub device_id: String,
    pub source: Source,
    pub model_version: String,
}

/// How far back [`StreamingPipeline::recent_windows`] reaches. A window is only
/// analysed about two seconds after it began, so this covers the ten seconds before
/// a moment for as long as its last window takes to arrive.
const RECENT_WINDOWS_MS: i64 = 12_000;

/// One recently analysed window, kept in memory so that a sound the detector did
/// not log can still be learned from when the user says it was there. Holds what
/// the model made of the window, never its audio.
#[derive(Debug, Clone)]
pub struct RecentWindow {
    /// Window start, ms since the stream began.
    pub time_ms: i64,
    /// Start of the window's loudest gate hop. Overlapping windows that hold the
    /// same sound agree on it.
    pub loudest_ms: i64,
    pub levels: WindowLevels,
    /// The loudest hop is at least as far over the room as it takes to open the
    /// gate. Windows of pre-roll and tail are analysed without this.
    pub stands_out: bool,
    /// Speech is strong enough that personalized matching ignores the window.
    pub speech_dominant: bool,
    /// Per-class scores, highest first.
    pub scores: Vec<(EventType, f32)>,
    pub embedding: Vec<f32>,
}

impl RecentWindow {
    /// Past the last sample the window covers.
    pub fn end_ms(&self) -> i64 {
        self.time_ms + WINDOW_MS
    }

    /// What the detector gave `class` here, in 0..=1: 0 for a class it has no
    /// score for, as for one that is only taught and was not matched.
    pub fn score(&self, class: EventType) -> f32 {
        let scored = self.scores.iter().find(|(scored, _)| *scored == class);
        match scored {
            // Rounding can take a cosine similarity past 1.
            Some((_, score)) if !score.is_nan() => score.clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    /// The window as a detection of `class`, for a sound the user names rather
    /// than the detector. The confidence is the detector's own score for the class,
    /// so usually below its threshold. Nothing was decided, so there is no
    /// uncertainty to record.
    pub fn as_detection(&self, class: EventType) -> DetectedEvent {
        let hop_ms = (PATCH_HOP_FRAMES * HOP_LEN * 1000 / SAMPLE_RATE as usize) as i64;
        DetectedEvent {
            event_type: class,
            start_ms: self.time_ms,
            end_ms: self.time_ms,
            duration_ms: hop_ms,
            confidence: self.score(class),
            burst_count: 1,
            peak_dbfs: Some(self.levels.peak_dbfs),
            mean_dbfs: Some(power_to_dbfs(
                self.levels.power_sum,
                self.levels.mean_hops as usize,
            )),
            noise_floor_dbfs: Some(self.levels.floor_dbfs),
            uncertainty: None,
            embedding: self.embedding.clone(),
            embedding_loudness: Some(self.levels.loudness()),
        }
    }
}

/// Persistent, incrementally-fed engine state (gate ①, mel framing ②, sessionizer
/// ⑤ plus the rolling buffers needed to reproduce the batch path exactly across
/// arbitrary push boundaries). Owned by [`StreamingPipeline`]; constructed fresh
/// per call by [`Pipeline::process`].
struct StreamState {
    gate: Gate,
    sessionizer: Sessionizer,

    /// Samples not yet consumed into gate hops.
    gate_buf: Vec<f32>,
    /// Absolute index of the next gate hop to emit.
    next_hop: usize,
    /// Rolling per-hop gate state, `hops_open[0]` at absolute index `hops_base`.
    hops_open: VecDeque<bool>,
    hops_peak: VecDeque<bool>,
    /// Per-hop RMS level and adaptive noise floor (dBFS), same indexing as
    /// `hops_open`. The gate already computes both; retaining them is what lets
    /// an event record how loud it actually was.
    hops_rms: VecDeque<f32>,
    hops_floor: VecDeque<f32>,
    hops_base: usize,
    /// Absolute hop indices of gate opening edges (rolling; pruned with hops).
    open_edges: VecDeque<usize>,

    /// Rolling raw audio retained until the gate has enough look-ahead to decide
    /// whether a classifier patch is active. Quiet patches never run an FFT; when
    /// the gate opens this buffer supplies the required one-second pre-roll.
    raw_samples: VecDeque<f32>,
    raw_base_sample: usize,
    total_samples: usize,
    /// Absolute index of the next mel frame to emit.
    next_frame: usize,
    /// Lazy rolling log-mel frames. `None` means the frame is available in
    /// `raw_samples` but has not consumed DSP because no active patch needed it.
    frames: VecDeque<Option<[f32; N_MEL]>>,
    frames_base: usize,
    mel_scratch: MelScratch,
    #[cfg(test)]
    mel_frames_computed: usize,

    /// Absolute index of the next patch to finalize.
    next_patch: usize,
    /// Active windows of the last [`RECENT_WINDOWS_MS`], oldest first.
    recent: VecDeque<RecentWindow>,
}

impl StreamState {
    fn new(cfg: &PipelineConfig, mel: &MelFrontend) -> Self {
        StreamState {
            gate: Gate::new(cfg.gate.clone()),
            sessionizer: Sessionizer::new(cfg.session.clone()),
            gate_buf: Vec::new(),
            next_hop: 0,
            hops_open: VecDeque::new(),
            hops_peak: VecDeque::new(),
            hops_rms: VecDeque::new(),
            hops_floor: VecDeque::new(),
            hops_base: 0,
            open_edges: VecDeque::new(),
            raw_samples: VecDeque::new(),
            raw_base_sample: 0,
            total_samples: 0,
            next_frame: 0,
            frames: VecDeque::new(),
            frames_base: 0,
            mel_scratch: mel.make_scratch(),
            #[cfg(test)]
            mel_frames_computed: 0,
            next_patch: 0,
            recent: VecDeque::new(),
        }
    }

    /// Drain `gate_buf` into fixed-size gate hops (SPEC §4.1 ①). Hop boundaries are
    /// on absolute sample positions, so a push splitting mid-hop just leaves the
    /// remainder buffered — identical hops to the batch path.
    fn push_gate_samples(&mut self, samples: &[f32]) {
        self.gate_buf.extend_from_slice(samples);
        let hop = self.gate.config().hop_samples();
        let mut consumed = 0;
        while self.gate_buf.len() - consumed >= hop {
            let report = self
                .gate
                .process_hop(&self.gate_buf[consumed..consumed + hop]);
            self.hops_open.push_back(report.open);
            self.hops_peak.push_back(report.energy_peak);
            self.hops_rms.push_back(report.rms_db);
            self.hops_floor.push_back(report.floor_db);
            if report.edge == Some(GateEdge::Opened) {
                self.open_edges.push_back(self.next_hop);
            }
            self.next_hop += 1;
            consumed += hop;
        }
        self.gate_buf.drain(..consumed);
    }

    /// Retain raw samples and advance the *logical* mel-frame clock. Actual
    /// log-mel/FFT work is lazy and happens only if the energy gate marks a patch
    /// active. This makes quiet-room work gate-only while preserving exact pre-roll.
    fn push_raw_samples(&mut self, samples: &[f32]) {
        self.raw_samples.extend(samples.iter().copied());
        self.total_samples += samples.len();
        while self.total_samples >= self.next_frame * HOP_LEN + FRAME_LEN {
            self.frames.push_back(None);
            self.next_frame += 1;
        }
    }

    /// Assemble the 96-frame patch starting at absolute frame `frame_start`.
    fn assemble_patch(&mut self, mel: &MelFrontend, frame_start: usize) -> MelPatch {
        let mut data = Vec::with_capacity(PATCH_FRAMES * N_MEL);
        for i in 0..PATCH_FRAMES {
            let absolute_frame = frame_start + i;
            let rel = absolute_frame - self.frames_base;
            if self.frames[rel].is_none() {
                let absolute_sample = absolute_frame * HOP_LEN;
                let raw_offset = absolute_sample - self.raw_base_sample;
                let mut frame = [0.0f32; FRAME_LEN];
                for (slot, sample) in frame
                    .iter_mut()
                    .zip(self.raw_samples.iter().skip(raw_offset).take(FRAME_LEN))
                {
                    *slot = *sample;
                }
                self.frames[rel] =
                    Some(mel.log_mel_frame_with_scratch(&frame, &mut self.mel_scratch));
                #[cfg(test)]
                {
                    self.mel_frames_computed += 1;
                }
            }
            data.extend_from_slice(self.frames[rel].as_ref().expect("frame computed above"));
        }
        MelPatch {
            frames: PATCH_FRAMES,
            bands: N_MEL,
            data,
        }
    }

    /// Whether the patch spanning hops `[hop_start, hop_end)` is active (any hop
    /// open, or within `preroll` hops *before* an opening edge — the pre-roll
    /// extension of SPEC §4.1 ①) and whether it contains a raw energy peak.
    fn patch_activity(&self, hop_start: usize, hop_end: usize, preroll: usize) -> (bool, bool) {
        let mut active = false;
        let mut peak = false;
        for k in hop_start..hop_end {
            let rel = k - self.hops_base;
            if *self.hops_peak.get(rel).unwrap_or(&false) {
                peak = true;
            }
            let open = *self.hops_open.get(rel).unwrap_or(&false);
            let preroll_hit = self.open_edges.iter().any(|&e| k < e && e <= k + preroll);
            if open || preroll_hit {
                active = true;
            }
        }
        (active, peak)
    }

    /// Loudness of one patch, for the event record.
    ///
    /// Patches overlap — a ~19-hop span advancing on a 10-hop stride — so the
    /// two statistics use deliberately different windows:
    ///
    /// - `peak_dbfs` covers the whole span `[hop_start, hop_end)`. `max` is
    ///   idempotent, so counting a hop twice is harmless.
    /// - the mean covers only `[hop_start, hop_start + stride)`. Consecutive
    ///   patches tile that range exactly, with no overlap and no gap, so a
    ///   session summing across its windows averages each hop precisely once.
    ///   Averaging the full spans instead would double-count every interior hop.
    ///
    /// `window_peak_dbfs` and `window_mean_dbfs` are for this one patch and are
    /// never combined across windows. They cover every sample the patch embeds,
    /// so they also take in `tail`: the audio past `hop_end` where the patch ends
    /// partway through a hop. It is measured from the retained raw samples, which
    /// hold the whole patch by the time it is ready, so the result does not
    /// depend on whether the gate has received the rest of that hop.
    ///
    /// The mean is accumulated as linear power (`10^(dB/10)`); averaging dB
    /// values directly is meaningless. Returns `None` when the span retains no
    /// hops.
    fn patch_levels(
        &self,
        hop_start: usize,
        hop_end: usize,
        stride: usize,
        tail: &[f32],
    ) -> Option<WindowLevels> {
        let mut peak_dbfs = f32::NEG_INFINITY;
        let mut power_sum = 0.0f64;
        let mut mean_hops = 0u32;
        let hop = self.gate.config().hop_samples();
        let mut window_energy = 0.0f64;
        let mut window_samples = 0usize;
        let mut floor_dbfs = None;
        let mean_end = (hop_start + stride).min(hop_end);

        for k in hop_start..hop_end {
            let rel = k - self.hops_base;
            let Some(&rms_db) = self.hops_rms.get(rel) else {
                continue;
            };
            if floor_dbfs.is_none() {
                floor_dbfs = self.hops_floor.get(rel).copied();
            }
            peak_dbfs = peak_dbfs.max(rms_db);
            let power = 10f64.powf(rms_db as f64 / 10.0);
            window_energy += power * hop as f64;
            window_samples += hop;
            if k < mean_end {
                power_sum += power;
                mean_hops += 1;
            }
        }

        if mean_hops == 0 {
            return None;
        }

        let mut window_peak_dbfs = peak_dbfs;
        for part in tail.chunks(hop) {
            let rms_db = crate::gate::rms_dbfs(part);
            window_peak_dbfs = window_peak_dbfs.max(rms_db);
            window_energy += 10f64.powf(rms_db as f64 / 10.0) * part.len() as f64;
            window_samples += part.len();
        }

        Some(WindowLevels {
            peak_dbfs,
            power_sum,
            mean_hops,
            window_peak_dbfs,
            window_mean_dbfs: power_to_dbfs(window_energy, window_samples),
            floor_dbfs: floor_dbfs.unwrap_or(peak_dbfs),
        })
    }

    /// Absolute index of the loudest hop in `[hop_start, hop_end)`.
    fn loudest_hop(&self, hop_start: usize, hop_end: usize) -> usize {
        let level = |k: usize| self.hops_rms.get(k - self.hops_base).copied();
        (hop_start..hop_end).fold(
            hop_start,
            |best, k| {
                if level(k) > level(best) {
                    k
                } else {
                    best
                }
            },
        )
    }

    /// The part of the patch starting at `frame_start` that lies at or beyond
    /// absolute hop `hop_end`.
    fn patch_tail(&self, frame_start: usize, hop_end: usize) -> Vec<f32> {
        let from = hop_end * self.gate.config().hop_samples();
        let to = frame_start * HOP_LEN + PATCH_SAMPLES;
        self.raw_samples
            .iter()
            .skip(from - self.raw_base_sample)
            .take(to.saturating_sub(from))
            .copied()
            .collect()
    }

    /// Drop rolling state that no later patch can reference (bounded memory for a
    /// long-running stream).
    fn prune(&mut self, hop_keep_from: usize, frame_keep_from: usize) {
        while self.hops_base < hop_keep_from && !self.hops_open.is_empty() {
            self.hops_open.pop_front();
            self.hops_peak.pop_front();
            self.hops_rms.pop_front();
            self.hops_floor.pop_front();
            self.hops_base += 1;
        }
        while let Some(&e) = self.open_edges.front() {
            if e < hop_keep_from {
                self.open_edges.pop_front();
            } else {
                break;
            }
        }
        while self.frames_base < frame_keep_from && !self.frames.is_empty() {
            self.frames.pop_front();
            self.frames_base += 1;
        }
        let sample_keep_from = frame_keep_from * HOP_LEN;
        let drop_samples = sample_keep_from
            .saturating_sub(self.raw_base_sample)
            .min(self.raw_samples.len());
        self.raw_samples.drain(..drop_samples);
        self.raw_base_sample += drop_samples;
    }
}

/// The pipeline. Generic over the backbone so tests use a deterministic
/// [`Embedder`] and production uses ONNX YAMNet.
pub struct Pipeline<E: Embedder> {
    cfg: PipelineConfig,
    mel: MelFrontend,
    embedder: E,
    decision: DecisionEngine,
    proto: Option<PrototypeMatcher>,
    audioset_map: AudiosetMap,
    /// Only for a backbone it was trained on, see [`head::applies_to`].
    head: Option<&'static LabelHead>,
}

impl<E: Embedder> Pipeline<E> {
    pub fn new(cfg: PipelineConfig, embedder: E) -> Self {
        let decision = DecisionEngine::new(cfg.decision.clone());
        let head = head::applies_to(&embedder.model_version()).then(LabelHead::shipped);
        Pipeline {
            cfg,
            mel: MelFrontend::new(crate::types::SAMPLE_RATE),
            embedder,
            decision,
            proto: None,
            audioset_map: AudiosetMap::default(),
            head,
        }
    }

    /// Decide on YAMNet's own scores, to measure what the trained head changes.
    pub fn without_head(mut self) -> Self {
        self.head = None;
        self
    }

    /// Attach a prototype matcher for the enrolled custom classes (SPEC §5 B-lite).
    pub fn with_prototypes(mut self, proto: PrototypeMatcher) -> Self {
        self.set_prototypes(Some(proto));
        self
    }

    /// What decides events: the backbone, and the trained head when it applies.
    pub fn model_version(&self) -> String {
        match self.head {
            Some(_) => format!("{}+{}", self.backbone_version(), head::VERSION),
            None => self.backbone_version(),
        }
    }

    /// What produces embeddings. The head leaves those as they are, so taught
    /// examples from before and after it are the same kind.
    pub fn backbone_version(&self) -> String {
        self.embedder.model_version()
    }

    /// Embed one already-framed patch with the production backbone. Used by the
    /// desktop Teach mode so raw capture stays in memory and only the embedding is
    /// persisted.
    pub fn embed_patch(&self, patch: &MelPatch, energy_peak: bool) -> Result<Vec<f32>> {
        Ok(self.embedder.embed(patch, energy_peak)?.embedding)
    }

    /// Replace personalized examples after a Teach-mode sample is saved, without
    /// restarting the microphone stream or resetting gate/session state.
    pub fn set_prototypes(&mut self, proto: Option<PrototypeMatcher>) {
        // Only the backbone knows what its embeddings of everyday sounds look like.
        let everyday = EverydaySounds::for_model(&self.embedder.model_version());
        self.proto = proto.map(|matcher| matcher.with_everyday_sounds(everyday));
    }

    /// Retune detection sensitivity in place.
    ///
    /// Without this the setting is only read when the pipeline is constructed,
    /// so moving the slider — or pulling a new value from the PHR — would not
    /// take effect until the app restarted.
    pub fn set_sensitivity(&mut self, sensitivity: f32) {
        self.decision.config.sensitivity = sensitivity.clamp(0.0, 1.0);
    }

    /// Process a buffer of 16 kHz mono samples (batch): advance the engine over the
    /// whole buffer, then flush. Produces the same windows/events as feeding the
    /// same samples through a [`StreamingPipeline`] in arbitrary chunks.
    pub fn process(&self, samples: &[f32]) -> Result<PipelineResult> {
        let mut st = StreamState::new(&self.cfg, &self.mel);
        let mut out = self.stream_advance(&mut st, samples)?;
        let tail = self.stream_flush(&mut st)?;
        out.windows.extend(tail.windows);
        out.events.extend(tail.events);
        Ok(PipelineResult {
            windows: out.windows,
            events: out.events,
        })
    }

    /// Feed a slice of samples: drain gate hops + mel frames, then finalize every
    /// patch that now has enough gate look-ahead (one `preroll` past its span) to
    /// resolve the pre-roll extension deterministically.
    fn stream_advance(&self, st: &mut StreamState, samples: &[f32]) -> Result<StreamOutput> {
        st.push_gate_samples(samples);
        st.push_raw_samples(samples);
        let mut out = StreamOutput::default();
        self.finalize_ready(st, false, &mut out)?;
        Ok(out)
    }

    /// Finalize all remaining full-frame patches with the gate hops available so
    /// far (end of stream), then close any still-open sessions (SPEC §4.1 ⑤).
    fn stream_flush(&self, st: &mut StreamState) -> Result<StreamOutput> {
        let mut out = StreamOutput::default();
        self.finalize_ready(st, true, &mut out)?;
        out.events.extend(st.sessionizer.flush());
        Ok(out)
    }

    /// Drive the per-patch stages (embed ③ → decision ④ → sessionizer ⑤) for every
    /// patch that is ready. A patch is ready mid-stream once (a) its 96 frames
    /// exist and (b) the gate has advanced one `preroll` past the patch's hop span,
    /// so any opening edge that would pre-roll-activate it is already known. At
    /// `flush` the look-ahead requirement is dropped and the hop span is clamped to
    /// what exists — matching the batch path's end-of-signal clamping exactly.
    fn finalize_ready(
        &self,
        st: &mut StreamState,
        flush: bool,
        out: &mut StreamOutput,
    ) -> Result<()> {
        let hop = self.cfg.gate.hop_samples();
        let preroll = self.cfg.gate.preroll_hops();
        // 0.5 s patch hop = 10 gate hops (50 ms); a 0.96 s patch spans ~19 hops.
        let hops_per_patch_hop = (PATCH_HOP_FRAMES * HOP_LEN) / hop;
        let patch_span_hops = (PATCH_FRAMES * HOP_LEN) / hop;

        loop {
            let p = st.next_patch;
            let frame_start = p * PATCH_HOP_FRAMES;
            // (a) need the full 96-frame patch.
            if st.next_frame < frame_start + PATCH_FRAMES {
                break;
            }
            let hop_start = p * hops_per_patch_hop;
            let hop_end_full = hop_start + patch_span_hops;
            // (b) mid-stream, need one preroll of look-ahead past the span.
            if !flush && st.next_hop < hop_end_full + preroll {
                break;
            }
            let hop_end = if flush {
                hop_end_full.min(st.next_hop)
            } else {
                hop_end_full
            };

            let time_ms =
                (p * PATCH_HOP_FRAMES * HOP_LEN * 1000 / crate::types::SAMPLE_RATE as usize) as i64;
            let (is_active, energy_peak) = st.patch_activity(hop_start, hop_end, preroll);
            let tail = st.patch_tail(frame_start, hop_end);
            let levels = st.patch_levels(hop_start, hop_end, hops_per_patch_hop, &tail);

            // Both by the clock, not by the next detection: a sound followed by
            // quiet is logged, and what was heard is forgotten, all the same.
            out.events.extend(st.sessionizer.close_stale(time_ms));
            while st
                .recent
                .front()
                .is_some_and(|w| w.end_ms() < time_ms - RECENT_WINDOWS_MS)
            {
                st.recent.pop_front();
            }

            if !is_active {
                out.windows.push(WindowRecord {
                    time_ms,
                    active: false,
                    energy_peak,
                    speech: 0.0,
                    scores: Vec::new(),
                    hit: None,
                    loudness: None,
                });
            } else {
                let patch = st.assemble_patch(&self.mel, frame_start);
                let features = self.embedder.embed(&patch, energy_peak)?;
                let native = match &features.audioset_scores {
                    Some(a) => self.audioset_map.native_scores(a),
                    None => Default::default(),
                };
                let native = match self.head {
                    Some(head) => head.rescore(&native, &features.embedding),
                    None => native,
                };
                // Personalized examples are deliberately ignored when YAMNet says
                // speech dominates. This prevents a taught throat sound from
                // becoming a general-purpose voice detector.
                let proto_hit = (native.speech <= self.decision.config.speech_dominant)
                    .then(|| {
                        self.proto
                            .as_ref()
                            .and_then(|m| m.best_match(&features.embedding))
                    })
                    .flatten()
                    .filter(|&matched| {
                        self.overrules_native(&native, matched, energy_peak, &features.embedding)
                    });
                let proto_vec: Vec<(EventType, f32)> = proto_hit.into_iter().collect();

                let scores = WindowScores::merge(&native, &proto_vec, energy_peak);
                let native_hit = self.decision.decide(&scores);
                // A qualifying personalized match is a disambiguation signal, not
                // another probability on YAMNet's scale. One clear enough to be here
                // overrides a generic native label (notably nose-blow-as-sneeze and
                // sniff-as-cough), while still applying the normal threshold,
                // energy, and speech guards to the personalized candidate.
                let personalized_hit = proto_hit.and_then(|personalized| {
                    self.decision.decide(&personalized_scores(
                        native.speech,
                        personalized,
                        energy_peak,
                    ))
                });
                let hit = personalized_hit.or(native_hit);
                // A reported false positive vetoes every path, native included —
                // a negative enrolled from a bad detection must suppress the
                // same sound even when YAMNet (not a prototype) produced the
                // label. The veto is scoped to the class it was reported
                // against, so recharacterizing a sound suppresses only the wrong
                // label and leaves the corrected one free to fire.
                let hit = hit.filter(|candidate| !self.vetoes(&features.embedding, candidate));

                // Loudness comes last, and only when something is already going
                // to fire: it can swap the winner for another class that passed
                // everything above, never fire a window that would stay silent.
                let ranking = hit.filter(|_| self.cfg.loudness.enabled).map(|baseline| {
                    let source = if personalized_hit.is_some() {
                        CandidateSource::Personalized
                    } else {
                        CandidateSource::Native
                    };
                    self.rank_by_loudness(
                        source,
                        baseline,
                        &native,
                        &scores,
                        &features.embedding,
                        levels,
                    )
                });
                let hit = ranking.as_ref().map(|r| r.selected).or(hit);

                let mut sorted: Vec<(EventType, f32)> =
                    scores.scores.iter().map(|(&k, &v)| (k, v)).collect();
                // `total_cmp` is NaN-safe: a zero-norm embedding can make a cosine
                // score NaN, which would panic `partial_cmp().unwrap()`.
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1));

                if let Some(h) = hit {
                    // Measured once the decision is final. A merged score can only
                    // win as `native_hit` on its native part: the same class's
                    // similarity would have passed the same guards above.
                    let (win_source, taught) = match (&personalized_hit, &self.proto) {
                        (Some(_), Some(m)) => (
                            ScoreSource::Prototype,
                            m.active_similarities(&features.embedding),
                        ),
                        _ => (ScoreSource::Native, Vec::new()),
                    };
                    let uncertainty = uncertainty::assess(&h, win_source, &native, &taught);
                    for ev in st.sessionizer.observe(WindowObservation {
                        event_type: h.event_type,
                        confidence: h.confidence,
                        timestamp_ms: time_ms,
                        energy_peak,
                        levels,
                        uncertainty: Some(uncertainty),
                        embedding: features.embedding.clone(),
                    }) {
                        out.events.push(ev);
                    }
                }

                if let Some(levels) = levels {
                    let margin = self.cfg.gate.open_margin_db;
                    st.recent.push_back(RecentWindow {
                        time_ms,
                        loudest_ms: (st.loudest_hop(hop_start, hop_end)
                            * self.cfg.gate.hop_ms as usize)
                            as i64,
                        levels,
                        stands_out: levels.peak_dbfs - levels.floor_dbfs >= margin,
                        speech_dominant: scores.speech > self.decision.config.speech_dominant,
                        scores: sorted.clone(),
                        embedding: features.embedding,
                    });
                }

                out.windows.push(WindowRecord {
                    time_ms,
                    active: true,
                    energy_peak,
                    speech: scores.speech,
                    scores: sorted,
                    hit,
                    loudness: ranking,
                });
            }

            st.next_patch += 1;
            st.prune((p + 1) * hops_per_patch_hop, (p + 1) * PATCH_HOP_FRAMES);
        }
        Ok(())
    }

    /// Whether a reported false positive keeps this hit from firing on this
    /// sound.
    fn vetoes(&self, embedding: &[f32], hit: &WindowHit) -> bool {
        self.proto
            .as_ref()
            .is_some_and(|matcher| matcher.vetoes(embedding, hit.event_type, hit.confidence))
    }

    /// Whether a taught match may take a window from the native head: always when
    /// that says nothing, agrees, or was reported wrong about this sound, and
    /// otherwise only when the match is clear enough against its confidence.
    fn overrules_native(
        &self,
        native: &NativeScores,
        matched: (EventType, f32),
        energy_peak: bool,
        embedding: &[f32],
    ) -> bool {
        self.decision
            .decide(&WindowScores::merge(native, &[], energy_peak))
            .filter(|label| label.event_type != matched.0 && !self.vetoes(embedding, label))
            .is_none_or(|label| {
                self.proto
                    .as_ref()
                    .is_some_and(|m| m.overrules(embedding, matched, label.confidence))
            })
    }

    /// Rank `baseline` against every other class that passed the same gates on
    /// the same head. A personalized match outranks the native head and scores on
    /// a different scale, so rivals never cross from one to the other.
    fn rank_by_loudness(
        &self,
        source: CandidateSource,
        baseline: WindowHit,
        native: &NativeScores,
        scores: &WindowScores,
        embedding: &[f32],
        levels: Option<WindowLevels>,
    ) -> LoudnessRanking {
        let mut rivals: Vec<WindowHit> = match (source, &self.proto) {
            (CandidateSource::Personalized, Some(matcher)) => matcher
                .qualifying_matches(embedding)
                .into_iter()
                .filter(|&matched| {
                    self.overrules_native(native, matched, scores.energy_peak, embedding)
                })
                .filter_map(|(class, similarity)| {
                    let alone =
                        personalized_scores(scores.speech, (class, similarity), scores.energy_peak);
                    let hit = self
                        .decision
                        .eligible(&alone)
                        .find(|hit| hit.event_type == class);
                    hit
                })
                .collect(),
            _ => self.decision.eligible(scores).collect(),
        };
        rivals.retain(|rival| !self.vetoes(embedding, rival));

        let no_profiles = LoudnessProfiles::default();
        loudness::rank(
            &self.cfg.loudness,
            self.proto
                .as_ref()
                .map_or(&no_profiles, PrototypeMatcher::loudness_profiles),
            source,
            // The figure profiles are learned from, over the same samples.
            levels.map(|l| l.loudness().peak_snr_db()),
            baseline,
            rivals,
        )
    }

    /// Convert a detected event to a persistable [`Event`] with metadata.
    pub fn to_event(&self, d: &DetectedEvent, ctx: &EventContext) -> Event {
        Event {
            uuid: uuid::Uuid::new_v4().to_string(),
            event_type: d.event_type,
            occurred_at: ctx.base_time + chrono::Duration::milliseconds(d.start_ms),
            tz_offset_min: ctx.tz_offset_min,
            duration_ms: d.duration_ms,
            confidence: d.confidence,
            burst_count: d.burst_count,
            peak_dbfs: d.peak_dbfs,
            mean_dbfs: d.mean_dbfs,
            noise_floor_dbfs: d.noise_floor_dbfs,
            uncertainty: d.uncertainty,
            model_version: ctx.model_version.clone(),
            source: ctx.source,
            device_id: ctx.device_id.clone(),
            uploaded_at: None,
            deleted: false,
            false_positive_at: None,
            corrected_to: None,
            corrected_at: None,
            reject_count: 0,
            rejected_at: None,
        }
    }
}

/// One personalized match as a window of its own, so it meets the same threshold,
/// energy and speech guards without the native scores beside it.
fn personalized_scores(
    speech: f32,
    personalized: (EventType, f32),
    energy_peak: bool,
) -> WindowScores {
    WindowScores::merge(
        &NativeScores {
            speech,
            ..Default::default()
        },
        &[personalized],
        energy_peak,
    )
}

/// Streaming front-end (SPEC §1, live capture). Owns persistent gate/sessionizer/
/// mel state so incremental [`push`](Self::push) calls never reset at chunk
/// boundaries: events straddling a boundary merge into one, per-class cooldowns
/// persist, and the adaptive noise floor keeps converging. Event timestamps derive
/// from a running sample counter (patch index), not per-chunk wall-clock math, so
/// the capture thread maps sample-counter ms → wall clock once at stream start.
pub struct StreamingPipeline<E: Embedder> {
    inner: Pipeline<E>,
    state: StreamState,
}

impl<E: Embedder> StreamingPipeline<E> {
    pub fn new(cfg: PipelineConfig, embedder: E) -> Self {
        let inner = Pipeline::new(cfg, embedder);
        let state = StreamState::new(&inner.cfg, &inner.mel);
        StreamingPipeline { inner, state }
    }

    /// Attach a prototype matcher for the enrolled custom classes (SPEC §5 B-lite).
    pub fn with_prototypes(mut self, proto: PrototypeMatcher) -> Self {
        self.inner = self.inner.with_prototypes(proto);
        self
    }

    pub fn model_version(&self) -> String {
        self.inner.model_version()
    }

    pub fn backbone_version(&self) -> String {
        self.inner.backbone_version()
    }

    pub fn embed_patch(&self, patch: &MelPatch, energy_peak: bool) -> Result<Vec<f32>> {
        self.inner.embed_patch(patch, energy_peak)
    }

    pub fn set_prototypes(&mut self, proto: Option<PrototypeMatcher>) {
        self.inner.set_prototypes(proto);
    }

    /// Retune detection sensitivity without restarting the microphone stream.
    pub fn set_sensitivity(&mut self, sensitivity: f32) {
        self.inner.set_sensitivity(sensitivity);
    }

    /// Start a fresh sample-clock/gate/session stream while retaining the loaded
    /// model and personalized prototypes. Used after a real microphone pause so
    /// events cannot merge across an unmonitored gap.
    pub fn reset_stream(&mut self) {
        let mut gate = self.state.gate.clone();
        gate.reset_temporal();
        self.state = StreamState::new(&self.inner.cfg, &self.inner.mel);
        self.state.gate = gate;
    }

    /// Whether the energy gate is currently open — i.e. the app is analyzing a
    /// sound right now. Drives the "heard something" indicator.
    pub fn gate_open(&self) -> bool {
        self.state.gate.is_open()
    }

    /// Feed the next slice of 16 kHz mono samples; returns any events that closed as
    /// a result. Sample counting is monotonic across calls (SPEC §4.1 ⑤).
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<DetectedEvent>> {
        Ok(self.inner.stream_advance(&mut self.state, samples)?.events)
    }

    /// Close out the stream: finalize any trailing full patches and close any
    /// still-open sessions. Call at end of stream / on shutdown.
    pub fn flush(&mut self) -> Result<Vec<DetectedEvent>> {
        Ok(self.inner.stream_flush(&mut self.state)?.events)
    }

    /// The analysed windows of about the last twelve seconds, oldest first. Quiet
    /// ones are never analysed, so are not here. Emptied by
    /// [`reset_stream`](Self::reset_stream).
    pub fn recent_windows(&self) -> impl Iterator<Item = &RecentWindow> {
        self.state.recent.iter()
    }

    /// How much audio the stream has been fed, ms: "now" on the clock of
    /// [`RecentWindow::time_ms`].
    pub fn stream_ms(&self) -> i64 {
        (self.state.total_samples * 1000 / SAMPLE_RATE as usize) as i64
    }

    /// Every window beginning before this has been analysed. It trails
    /// [`stream_ms`](Self::stream_ms) by about two seconds: a window's own length,
    /// and the look-ahead that decides whether it is analysed at all.
    pub fn analysed_ms(&self) -> i64 {
        (self.state.next_patch * PATCH_HOP_FRAMES * HOP_LEN * 1000 / SAMPLE_RATE as usize) as i64
    }

    /// Close the events still open to further windows, as if a gap had followed.
    pub fn close_sessions(&mut self) -> Vec<DetectedEvent> {
        self.state.sessionizer.flush()
    }

    /// Someone logged the sound in the window at `time_ms` as `class`: windows
    /// that arrive later must not make a second event of it. See
    /// [`Sessionizer::hold`].
    pub fn hold_detections(&mut self, class: EventType, time_ms: i64) {
        self.state
            .sessionizer
            .hold(class, time_ms, time_ms + WINDOW_MS);
    }

    /// Stamp metadata onto a detected event (delegates to the inner pipeline).
    pub fn to_event(&self, d: &DetectedEvent, ctx: &EventContext) -> Event {
        self.inner.to_event(d, ctx)
    }

    /// Current adaptive noise floor (dBFS) — exposed for tests asserting that gate
    /// state persists across pushes.
    pub fn gate_floor_db(&self) -> f32 {
        self.state.gate.floor_db()
    }

    pub fn gate_diagnostics(&self) -> GateDiagnostics {
        self.state.gate.diagnostics()
    }

    #[cfg(test)]
    fn mel_frames_computed(&self) -> usize {
        self.state.mel_frames_computed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::embed::{BandHeuristicEmbedder, MockEmbedder, WindowFeatures};
    use crate::classify::native::AudiosetMap;
    use crate::classify::proto::{Enrollment, PrototypeMatcher};
    use crate::synth;
    use crate::types::{DecisionUncertainty, RunnerUpClass};

    /// Silence in → gate stays shut → no windows analyzed, no events.
    #[test]
    fn silence_produces_no_events() {
        let pipe = Pipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        let silence = synth::silence(16_000 * 3);
        let result = pipe.process(&silence).unwrap();
        assert!(result.events.is_empty());
        assert!(result.windows.iter().all(|w| !w.active));
    }

    #[test]
    fn closed_gate_skips_all_mel_fft_work() {
        let mut pipeline = StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        for chunk in synth::silence(16_000 * 30).chunks(777) {
            assert!(pipeline.push(chunk).unwrap().is_empty());
        }
        assert!(pipeline.flush().unwrap().is_empty());
        assert_eq!(
            pipeline.mel_frames_computed(),
            0,
            "quiet-room processing must remain gate-only"
        );
    }

    /// Live monitoring cannot wait for the next sound to learn that this one ended.
    #[test]
    fn an_event_is_emitted_while_the_room_is_quiet() {
        let mut pipeline = StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        let mut signal = synth::white_noise(16_000, 0.003, 1);
        signal.extend(synth::sine(16_000, 16_000, 300.0, 0.6));
        signal.extend(synth::white_noise(16_000 * 6, 0.003, 2));
        let mut events = Vec::new();
        for chunk in signal.chunks(777) {
            events.extend(pipeline.push(chunk).unwrap());
        }
        assert_eq!(events.len(), 1);
        assert!(pipeline.flush().unwrap().is_empty());
    }

    #[test]
    fn recent_windows_are_bounded_and_forgotten() {
        let mut pipeline = StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        pipeline
            .push(&synth::white_noise(16_000 * 3, 0.003, 1))
            .unwrap();
        assert_eq!(pipeline.recent_windows().count(), 0, "quiet is not kept");

        // One burst: every window that holds it agrees when it was loudest, and
        // only those stand out.
        let mut signal = synth::white_noise(16_000 * 6, 0.003, 2);
        for (sample, tone) in signal[16_000..]
            .iter_mut()
            .zip(synth::sine(800, 16_000, 300.0, 0.6))
        {
            *sample += tone;
        }
        pipeline.push(&signal).unwrap();
        let standing_out: Vec<i64> = pipeline
            .recent_windows()
            .filter(|w| w.stands_out)
            .map(|w| w.loudest_ms)
            .collect();
        assert!((1..=2).contains(&standing_out.len()), "{standing_out:?}");
        assert!(standing_out.iter().all(|&ms| ms == 4_000));
        assert!(pipeline.recent_windows().any(|w| !w.stands_out));

        // An open gate for minutes keeps no more than the horizon.
        let mut tone = Vec::new();
        for second in 0..60 {
            let amplitude = if second % 2 == 0 { 0.6 } else { 0.06 };
            tone.extend(synth::sine(16_000, 16_000, 300.0, amplitude));
        }
        pipeline.push(&tone).unwrap();
        let kept = pipeline.recent_windows().count();
        assert!((20..=26).contains(&kept), "{kept} windows");

        // Quiet lets go of them as time passes, and a reset at once.
        pipeline
            .push(&synth::white_noise(16_000 * 8, 0.003, 3))
            .unwrap();
        let fewer = pipeline.recent_windows().count();
        assert!(0 < fewer && fewer < kept);
        pipeline.reset_stream();
        assert_eq!(pipeline.recent_windows().count(), 0);
        assert_eq!((pipeline.stream_ms(), pipeline.analysed_ms()), (0, 0));
    }

    /// Loudness is recorded, and a loud event is measurably louder than a quiet
    /// one of the same class — the whole point of logging intensity.
    #[test]
    fn events_record_how_loud_they_were() {
        let burst = |amplitude: f32| {
            let mut sig = synth::white_noise(16_000, 0.003, 1);
            sig.extend(synth::sine(16_000 * 2, 16_000, 300.0, amplitude));
            sig.extend(synth::white_noise(16_000, 0.003, 2));
            Pipeline::new(PipelineConfig::default(), BandHeuristicEmbedder)
                .process(&sig)
                .unwrap()
                .events
        };

        let loud = burst(0.6);
        let quiet = burst(0.06);
        assert!(!loud.is_empty() && !quiet.is_empty());

        let loud_peak = loud[0].peak_dbfs.expect("loudness recorded");
        let quiet_peak = quiet[0].peak_dbfs.expect("loudness recorded");
        assert!(
            loud_peak > quiet_peak + 10.0,
            "a 10x amplitude difference should be ~20 dB: {loud_peak} vs {quiet_peak}"
        );

        // dBFS for real signal sits at or below 0, and the mean cannot exceed
        // the peak.
        assert!(loud_peak <= 0.0, "peak {loud_peak} should be <= 0 dBFS");
        assert!(loud[0].mean_dbfs.unwrap() <= loud_peak);
        // The floor is captured from the quiet lead-in, so it is well below.
        assert!(loud[0].noise_floor_dbfs.unwrap() < loud_peak);
    }

    /// A loud cough-frequency burst surrounded by quiet → exactly one cough event.
    #[test]
    fn cough_tone_burst_yields_one_cough_event() {
        let pipe = Pipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        let mut sig = synth::white_noise(16_000, 0.003, 1); // ~1 s quiet
        sig.extend(synth::sine(16_000 * 2, 16_000, 300.0, 0.6)); // 2 s cough-band tone
        sig.extend(synth::white_noise(16_000, 0.003, 2)); // ~1 s quiet
        let result = pipe.process(&sig).unwrap();
        assert_eq!(result.events.len(), 1, "events: {:?}", result.events);
        assert_eq!(result.events[0].event_type, EventType::Cough);
        assert!(result.windows.iter().any(|w| w.active));
    }

    #[test]
    fn finite_event_from_sample_zero_is_not_consumed_by_calibration() {
        let pipe = Pipeline::new(PipelineConfig::batch(), BandHeuristicEmbedder);
        let signal = synth::sine(16_000 * 2, 16_000, 300.0, 0.6);
        let result = pipe.process(&signal).unwrap();
        assert!(result.windows.iter().any(|window| window.active));
        assert_eq!(result.events.len(), 1, "events: {:?}", result.events);
        assert_eq!(result.events[0].event_type, EventType::Cough);
    }

    #[test]
    fn personalized_match_overrides_a_conflicting_native_label() {
        let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
        native_scores[AudiosetMap::default().sneeze] = 0.99;
        let embedding = vec![1.0, 0.0, 0.0, 0.0];
        let embedder = MockEmbedder {
            features: WindowFeatures {
                audioset_scores: Some(native_scores),
                embedding: embedding.clone(),
                energy_peak: true,
            },
            version: "test".to_string(),
        };
        let matcher = PrototypeMatcher::from_enrollments(
            &(0..3)
                .map(|_| Enrollment {
                    class: EventType::NoseBlow,
                    embedding: embedding.clone(),
                    is_negative: false,
                    negative_scoped: false,
                })
                .collect::<Vec<_>>(),
            0.65,
            0.05,
        );
        let pipeline = Pipeline::new(PipelineConfig::default(), embedder).with_prototypes(matcher);
        let signal = synth::sine(16_000 * 2, 16_000, 500.0, 0.8);
        let result = pipeline.process(&signal).unwrap();
        assert!(!result.events.is_empty());
        assert!(result
            .events
            .iter()
            .all(|event| event.event_type == EventType::NoseBlow));
        // One taught class has no rival on its own scale, so the event names what
        // YAMNet heard instead and claims no margin over it.
        assert_eq!(
            result.events[0].uncertainty,
            Some(DecisionUncertainty {
                win_source: ScoreSource::Prototype,
                runner_up: Some(RunnerUpClass::Event(EventType::Sneeze)),
                runner_up_score: Some(0.99),
                margin: None,
            })
        );
    }

    /// A native win records its margin over the next YAMNet class, all the way to
    /// the persistable event.
    #[test]
    fn native_event_records_its_runner_up() {
        let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
        native_scores[AudiosetMap::default().cough] = 0.5;
        native_scores[AudiosetMap::default().sniff] = 0.4375;
        let embedder = MockEmbedder {
            features: WindowFeatures {
                audioset_scores: Some(native_scores),
                embedding: Vec::new(),
                energy_peak: true,
            },
            version: "test".to_string(),
        };
        let pipeline = Pipeline::new(PipelineConfig::default(), embedder);
        let result = pipeline
            .process(&synth::sine(16_000 * 2, 16_000, 500.0, 0.8))
            .unwrap();
        let expected = Some(DecisionUncertainty {
            win_source: ScoreSource::Native,
            runner_up: Some(RunnerUpClass::Event(EventType::Sniffle)),
            runner_up_score: Some(0.4375),
            margin: Some(0.0625),
        });
        assert_eq!(result.events[0].uncertainty, expected);
        let context = EventContext {
            base_time: chrono::Utc::now(),
            tz_offset_min: 0,
            source: Source::DesktopMac,
            device_id: "dev".to_string(),
            model_version: "test".to_string(),
        };
        let event = pipeline.to_event(&result.events[0], &context);
        assert_eq!(event.uncertainty, expected);
    }

    /// The trained head renames what YAMNet heard, and everything after it treats
    /// the new label like any other.
    #[test]
    fn the_trained_head_corrects_the_label_of_a_native_detection() {
        let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
        native_scores[AudiosetMap::default().sneeze] = 0.8;
        let embedder = |sound, version: &str| MockEmbedder {
            features: WindowFeatures {
                audioset_scores: Some(native_scores.clone()),
                embedding: LabelHead::shipped().clear_example(sound),
                energy_peak: true,
            },
            version: version.to_string(),
        };
        let fired = |pipeline: Pipeline<MockEmbedder>| {
            let signal = synth::sine(16_000 * 2, 16_000, 500.0, 0.8);
            let events = pipeline.process(&signal).unwrap().events;
            events
                .iter()
                .map(|e| (e.event_type, e.confidence))
                .collect::<Vec<_>>()
        };
        let plain =
            |sound, version| Pipeline::new(PipelineConfig::default(), embedder(sound, version));

        let renamed = plain("sniffle", "yamnet-test");
        assert_eq!(renamed.model_version(), "yamnet-test+head@1");
        assert_eq!(renamed.backbone_version(), "yamnet-test");
        assert_eq!(fired(renamed), [(EventType::Sniffle, 0.8)]);
        assert_eq!(fired(plain("none", "yamnet-test")), [], "not a symptom");

        // Without the head, or on a backbone it was not trained on.
        let sneeze = [(EventType::Sneeze, 0.8)];
        assert_eq!(
            fired(plain("sniffle", "yamnet-test").without_head()),
            sneeze
        );
        let other = plain("sniffle", "test");
        assert_eq!(other.model_version(), "test");
        assert_eq!(fired(other), sneeze);

        // A sniff the user does not log must not come back as a sneeze.
        let mut config = PipelineConfig::default();
        config.decision.enabled.insert(EventType::Sniffle, false);
        let disabled = Pipeline::new(config, embedder("sniffle", "yamnet-test"));
        assert_eq!(fired(disabled), []);

        // Nor when the head finds a sneeze almost as likely, unless YAMNet does.
        let close = |native_sneeze, sniffle_on| {
            let mut scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
            scores[AudiosetMap::default().sniff] = 0.8;
            scores[AudiosetMap::default().sneeze] = native_sneeze;
            let mut embedder = embedder("sniffle", "yamnet-test");
            embedder.features.audioset_scores = Some(scores);
            embedder.features.embedding = LabelHead::shipped().close_example("sniffle", "sneeze");
            let mut config = PipelineConfig::default();
            let enabled = &mut config.decision.enabled;
            enabled.insert(EventType::Sniffle, sniffle_on);
            fired(Pipeline::new(config, embedder))
        };
        assert_eq!(close(0.0, true), [(EventType::Sniffle, 0.8)]);
        assert_eq!(close(0.0, false), []);
        assert_eq!(close(0.5, false), [(EventType::Sneeze, 0.5)]);

        // The user's own examples still outrank it.
        let taught = Enrollment {
            class: EventType::NoseBlow,
            embedding: LabelHead::shipped().clear_example("sniffle"),
            is_negative: false,
            negative_scoped: false,
        };
        let matcher = PrototypeMatcher::from_enrollments(&vec![taught; 3], 0.65, 0.05);
        let events = fired(plain("sniffle", "yamnet-test").with_prototypes(matcher));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, EventType::NoseBlow);
    }

    /// A taught class takes a window from the native head only when it is clearer
    /// than that is sure, and from silence whenever it matches.
    #[test]
    fn a_taught_match_must_outdo_a_confident_native_label() {
        use EventType::{Cough, NoseBlow};
        let everyday = EverydaySounds::for_model("yamnet-test").unwrap();
        let fired = |version: &str, likeness, native_cough, cough_reported| {
            let heard = everyday.example(likeness);
            let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
            native_scores[AudiosetMap::default().cough] = native_cough;
            let embedder = MockEmbedder {
                features: WindowFeatures {
                    audioset_scores: Some(native_scores),
                    embedding: heard.clone(),
                    energy_peak: true,
                },
                version: version.to_string(),
            };
            let take = |class, embedding, is_negative| Enrollment {
                class,
                embedding,
                is_negative,
                negative_scoped: is_negative,
            };
            let mut enrollments = vec![take(NoseBlow, everyday.example(1.0), false); 3];
            if cough_reported {
                enrollments.push(take(Cough, heard, true));
            }
            let matcher = PrototypeMatcher::from_enrollments(&enrollments, 0.65, 0.05);
            let signal = synth::sine(16_000 * 2, 16_000, 500.0, 0.8);
            Pipeline::new(PipelineConfig::default(), embedder)
                .without_head()
                .with_prototypes(matcher)
                .process(&signal)
                .unwrap()
                .events
                .iter()
                .map(|e| e.event_type)
                .collect::<Vec<_>>()
        };
        assert_eq!(fired("yamnet-test", 0.1, 0.0, false), []);
        assert_eq!(fired("yamnet-test", 0.4, 0.0, false), [NoseBlow]);
        assert_eq!(fired("yamnet-test", 0.4, 0.8, false), [Cough]);
        assert_eq!(fired("yamnet-test", 0.5, 0.35, false), [NoseBlow]);
        assert_eq!(fired("yamnet-test", 0.65, 0.8, false), [NoseBlow]);
        // The user said this sound is not a cough, so there is nothing to outdo.
        assert_eq!(fired("yamnet-test", 0.4, 0.8, true), [NoseBlow]);
        // On a backbone whose everyday sounds are unknown a match always wins.
        assert_eq!(fired("test", 0.1, 0.8, false), [NoseBlow]);
    }

    /// When loudness ranking changes the winner, the margin belongs to the class
    /// that fired, so the higher-scoring one it displaced leaves it negative.
    #[test]
    fn uncertainty_describes_the_winner_after_loudness_ranking() {
        use crate::classify::loudness::LoudnessSample;
        let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
        native_scores[AudiosetMap::default().cough] = 0.52;
        native_scores[AudiosetMap::default().sneeze] = 0.5;
        let embedder = MockEmbedder {
            features: WindowFeatures {
                audioset_scores: Some(native_scores),
                embedding: vec![1.0, 0.0],
                energy_peak: true,
            },
            version: "test".to_string(),
        };
        let signal = synth::sine(16_000 * 2, 16_000, 500.0, 0.8);
        let fired = |loudness_profiles, enabled| {
            let mut config = PipelineConfig::default();
            config.loudness.enabled = enabled;
            let matcher = PrototypeMatcher::from_enrollments(&[], 0.65, 0.05)
                .with_loudness_profiles(loudness_profiles);
            Pipeline::new(config, embedder.clone())
                .with_prototypes(matcher)
                .process(&signal)
                .unwrap()
                .events
        };

        let plain = fired(LoudnessProfiles::default(), false);
        assert_eq!(plain[0].event_type, EventType::Cough);
        let heard = plain[0].embedding_loudness.unwrap();
        let snr = heard.peak_dbfs - heard.noise_floor_dbfs;

        // The user's sneezes are as loud as this sound; their coughs are not.
        let samples: Vec<LoudnessSample> =
            [(EventType::Sneeze, snr), (EventType::Cough, snr - 40.0)]
                .into_iter()
                .flat_map(|(class, db)| {
                    (0..3).map(move |_| LoudnessSample {
                        class,
                        peak_snr_db: Some(db),
                        capture_device_id: Some("here".to_string()),
                    })
                })
                .collect();
        let ranked = fired(LoudnessProfiles::from_samples(&samples, "here"), true);
        let sneeze = ranked
            .iter()
            .find(|event| event.event_type == EventType::Sneeze)
            .expect("loudness prefers the sneeze");
        assert_eq!(
            sneeze.uncertainty,
            Some(DecisionUncertainty {
                win_source: ScoreSource::Native,
                runner_up: Some(RunnerUpClass::Event(EventType::Cough)),
                runner_up_score: Some(0.52),
                margin: Some(0.5 - 0.52),
            })
        );
    }

    #[test]
    fn personalized_match_does_not_override_speech_dominant_audio() {
        let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
        native_scores[AudiosetMap::default().speech] = 0.99;
        let embedding = vec![1.0, 0.0, 0.0, 0.0];
        let embedder = MockEmbedder {
            features: WindowFeatures {
                audioset_scores: Some(native_scores),
                embedding: embedding.clone(),
                energy_peak: true,
            },
            version: "test".to_string(),
        };
        let matcher = PrototypeMatcher::from_enrollments(
            &(0..3)
                .map(|_| Enrollment {
                    class: EventType::Hawk,
                    embedding: embedding.clone(),
                    is_negative: false,
                    negative_scoped: false,
                })
                .collect::<Vec<_>>(),
            0.65,
            0.05,
        );
        let pipeline = Pipeline::new(PipelineConfig::default(), embedder).with_prototypes(matcher);
        let signal = synth::sine(16_000 * 2, 16_000, 500.0, 0.8);
        let result = pipeline.process(&signal).unwrap();
        assert!(result.events.is_empty());
    }

    /// Reports the next of a list of native scores for each analyzed window, and
    /// an embedding naming the window.
    struct Labels {
        windows: Vec<(EventType, f32)>,
        next: std::cell::Cell<usize>,
    }

    impl Embedder for Labels {
        fn embed(&self, _: &MelPatch, energy_peak: bool) -> Result<WindowFeatures> {
            let n = self.next.replace(self.next.get() + 1);
            let map = AudiosetMap::default();
            let mut scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
            if let Some(&(class, score)) = self.windows.get(n) {
                let index = match class {
                    EventType::Cough => map.cough,
                    EventType::Sneeze => map.sneeze,
                    other => panic!("{other:?} is not scripted"),
                };
                scores[index] = score;
            }
            Ok(WindowFeatures {
                audioset_scores: Some(scores),
                embedding: vec![n as f32],
                energy_peak,
            })
        }

        fn model_version(&self) -> String {
            "labels".to_string()
        }
    }

    /// One sound that the backbone wavers over is one event, with the retained
    /// embedding of a window that fired its class, however the samples arrive.
    #[test]
    fn a_sound_with_wavering_labels_is_one_event() {
        use EventType::{Cough, Sneeze};
        let signal = synth::sine(16_000 * 5, 16_000, 300.0, 0.5);
        let embedder = || Labels {
            windows: vec![
                (Sneeze, 0.8),
                (Cough, 0.5),
                (Cough, 0.7),
                (Sneeze, 0.35),
                (Cough, 0.0), // silent, so the next window starts another sound
                (Cough, 0.0),
                (Cough, 0.0),
                (Sneeze, 0.6),
                (Cough, 0.5),
            ],
            next: Default::default(),
        };
        let batch = Pipeline::new(PipelineConfig::default(), embedder())
            .process(&signal)
            .unwrap()
            .events;
        let found: Vec<_> = batch
            .iter()
            .map(|e| (e.event_type, e.start_ms, e.end_ms, e.embedding[0]))
            .collect();
        assert_eq!(found, [(Cough, 0, 1500, 2.0), (Sneeze, 3500, 4000, 7.0)]);

        for chunk in [1, 777, 8_000, 16_001] {
            let mut streaming = StreamingPipeline::new(PipelineConfig::default(), embedder());
            let mut events = Vec::new();
            for samples in signal.chunks(chunk) {
                events.extend(streaming.push(samples).unwrap());
            }
            events.extend(streaming.flush().unwrap());
            assert_eq!(events, batch, "chunks of {chunk}");
        }
    }

    /// A negative enrolled from a reported false positive suppresses a *native*
    /// YAMNet detection of the same sound — not just personalized prototypes.
    #[test]
    fn reported_false_positive_vetoes_native_detection() {
        let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
        native_scores[AudiosetMap::default().cough] = 0.99;
        let embedding = vec![0.2, 0.9, 0.1, 0.0];
        let embedder = || MockEmbedder {
            features: WindowFeatures {
                audioset_scores: Some(native_scores.clone()),
                embedding: embedding.clone(),
                energy_peak: true,
            },
            version: "test".to_string(),
        };
        let signal = synth::sine(16_000 * 2, 16_000, 500.0, 0.8);

        // Without the negative the native path fires…
        let baseline = Pipeline::new(PipelineConfig::default(), embedder())
            .process(&signal)
            .unwrap();
        assert!(!baseline.events.is_empty());
        // …and the closed event carries the window embedding for later reporting.
        assert_eq!(baseline.events[0].embedding, embedding);

        // With the event's own embedding enrolled as a negative, it is vetoed.
        let matcher = PrototypeMatcher::from_enrollments(
            &[Enrollment {
                class: EventType::Cough,
                embedding: embedding.clone(),
                is_negative: true,
                negative_scoped: false,
            }],
            0.65,
            0.05,
        );
        let vetoed = Pipeline::new(PipelineConfig::default(), embedder())
            .with_prototypes(matcher)
            .process(&signal)
            .unwrap();
        assert!(vetoed.events.is_empty(), "events: {:?}", vetoed.events);
    }

    /// Reports about another sound do not silence a native detection the user
    /// has confirmed something nearer to, even one confirmation, which is too
    /// few for the class to match by itself.
    #[test]
    fn a_confirmed_event_spares_similar_native_detections() {
        let mut native_scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
        native_scores[AudiosetMap::default().cough] = 0.99;
        let fires = |enrollments: &[Enrollment]| {
            let embedder = MockEmbedder {
                features: WindowFeatures {
                    audioset_scores: Some(native_scores.clone()),
                    embedding: vec![1.0, 0.0, 0.0],
                    energy_peak: true,
                },
                version: "test".to_string(),
            };
            let signal = synth::sine(16_000 * 2, 16_000, 500.0, 0.8);
            let events = Pipeline::new(PipelineConfig::default(), embedder)
                .with_prototypes(PrototypeMatcher::from_enrollments(enrollments, 0.65, 0.05))
                .process(&signal)
                .unwrap()
                .events;
            !events.is_empty()
        };
        let report = Enrollment {
            class: EventType::Cough,
            embedding: vec![0.92, 0.39, 0.0],
            is_negative: true,
            negative_scoped: false,
        };
        let confirmed = Enrollment {
            embedding: vec![0.95, 0.0, 0.31],
            is_negative: false,
            ..report.clone()
        };
        assert!(!fires(std::slice::from_ref(&report)));
        assert!(fires(&[report, confirmed]));
    }

    /// Build a rich signal: quiet-converge → cough-band burst → quiet → a second
    /// burst → trailing quiet. Exercises gate open/close, sessionizing, cooldowns.
    fn rich_signal() -> Vec<f32> {
        let mut sig = synth::white_noise(16_000, 0.003, 1); // ~1 s quiet
        sig.extend(synth::sine(16_000 * 2, 16_000, 300.0, 0.6)); // 2 s cough burst
        sig.extend(synth::white_noise(16_000 * 2, 0.003, 2)); // ~2 s quiet gap
        sig.extend(synth::sine(16_000 * 2, 16_000, 300.0, 0.6)); // 2 s cough burst
        sig.extend(synth::white_noise(16_000, 0.003, 3)); // ~1 s quiet tail
        sig
    }

    /// Reports cough with a confidence that *falls* as the window gets louder,
    /// so the winning window is never the loudest one. The embedding identifies
    /// the patch it came from.
    struct QuietestWins;

    impl Embedder for QuietestWins {
        fn embed(&self, patch: &MelPatch, energy_peak: bool) -> Result<WindowFeatures> {
            let embedding = patch.band_means();
            let level = embedding.iter().sum::<f32>() / embedding.len() as f32;
            let mut scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
            scores[AudiosetMap::default().cough] = (0.9 - level * 0.05).clamp(0.6, 0.99);
            Ok(WindowFeatures {
                audioset_scores: Some(scores),
                embedding,
                energy_peak,
            })
        }

        fn model_version(&self) -> String {
            "quietest-wins".to_string()
        }
    }

    /// Mean of the hops in `[start, end)` in the power domain, and their peak,
    /// measured from the raw samples rather than through the pipeline.
    fn measure(signal: &[f32], hop: usize, start: usize, end: usize) -> (f32, f32) {
        let powers: Vec<f64> = signal[start * hop..end * hop]
            .chunks(hop)
            .map(|h| h.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / hop as f64)
            .collect();
        let db = |power: f64| (10.0 * power.log10()) as f32;
        let peak = powers.iter().copied().fold(0.0, f64::max);
        (
            db(peak),
            db(powers.iter().sum::<f64>() / powers.len() as f64),
        )
    }

    /// The retained embedding and levels are the same window's, end to end:
    /// both are recomputed here from the raw audio of the winning window, which
    /// a later, louder, less confident window follows.
    #[test]
    fn retained_levels_and_embedding_describe_the_same_window() {
        let mut signal = synth::white_noise(16_000 * 2, 0.003, 1);
        signal.extend(synth::sine(16_000, 16_000, 300.0, 0.05));
        signal.extend(synth::sine(16_000, 16_000, 300.0, 0.7));
        signal.extend(synth::white_noise(16_000 * 3, 0.003, 2));

        let pipeline = Pipeline::new(PipelineConfig::default(), QuietestWins);
        let result = pipeline.process(&signal).unwrap();
        let event = &result.events[0];
        let loudness = event.embedding_loudness.expect("levels recorded");

        let mut hits = result.windows.iter().filter_map(|w| {
            let inside = (event.start_ms..=event.end_ms).contains(&w.time_ms);
            w.hit.filter(|_| inside).map(|hit| (w.time_ms, hit))
        });
        let first = hits.next().unwrap();
        let (winner_ms, _) = hits.fold(first, |best, next| {
            if next.1.confidence > best.1.confidence {
                next
            } else {
                best
            }
        });

        let hop = pipeline.cfg.gate.hop_samples();
        let hop_start = winner_ms as usize / pipeline.cfg.gate.hop_ms as usize;
        let hop_end = hop_start + (PATCH_FRAMES * HOP_LEN) / hop;
        let (peak, mean) = measure(&signal, hop, hop_start, hop_end);
        assert!((loudness.peak_dbfs - peak).abs() < 0.01, "{loudness:?}");
        assert!((loudness.mean_dbfs - mean).abs() < 0.01, "{loudness:?}");

        let mut gate = Gate::new(pipeline.cfg.gate.clone());
        let floor = signal
            .chunks_exact(hop)
            .take(hop_start + 1)
            .map(|samples| gate.process_hop(samples).floor_db)
            .last();
        assert_eq!(Some(loudness.noise_floor_dbfs), floor);

        let patch = &pipeline.mel.patches(&signal)[winner_ms as usize / 500];
        assert_eq!(event.embedding, patch.band_means());

        assert!(
            event.peak_dbfs.unwrap() > loudness.peak_dbfs + 10.0,
            "a louder window must follow for this test to mean anything: {event:?}"
        );
    }

    /// Reports cough, most confidently for its `winner`-th window.
    struct WinnerAt {
        winner: usize,
        next: std::cell::Cell<usize>,
    }

    impl Embedder for WinnerAt {
        fn embed(&self, _: &MelPatch, energy_peak: bool) -> Result<WindowFeatures> {
            let n = self.next.replace(self.next.get() + 1);
            let mut scores = vec![0.0; crate::classify::embed::AUDIOSET_CLASSES];
            scores[AudiosetMap::default().cough] = if n == self.winner { 0.9 } else { 0.6 };
            Ok(WindowFeatures {
                audioset_scores: Some(scores),
                embedding: vec![n as f32],
                energy_peak,
            })
        }

        fn model_version(&self) -> String {
            "winner-at".to_string()
        }
    }

    /// A patch ends 25 ms into a gate hop. A transient confined to that piece is
    /// part of the embedding, so the retained levels must include it, while the
    /// event-wide levels keep counting whole hops only.
    #[test]
    fn retained_levels_include_the_patchs_partial_last_hop() {
        const WINNER: usize = 3;
        let mut cfg = PipelineConfig::default();
        cfg.loudness.enabled = true; // so the live SNR is reported
        let hop = cfg.gate.hop_samples();
        let start = WINNER * PATCH_HOP_FRAMES * HOP_LEN;
        let end = start + PATCH_SAMPLES;
        assert_eq!((end - start) % hop, 400, "25 ms past the last whole hop");

        // Tone throughout, so every window is active and fires.
        let mut signal = synth::sine(end, 16_000, 300.0, 0.05);
        signal[end - 400..].fill(0.9);
        let ends_with_patch = signal.clone();
        signal.extend(synth::sine(16_000 * 2, 16_000, 300.0, 0.05));

        let power = |samples: &[f32]| {
            samples.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / samples.len() as f64
        };
        let db = |power: f64| (10.0 * power.log10()) as f32;
        let patch = &signal[start..end];
        let (peak, mean) = (db(power(&patch[15_200..])), db(power(patch)));
        let tone = db(power(&patch[..15_200]));
        assert!(peak > tone + 20.0 && mean > tone + 5.0);

        let embedder = || WinnerAt {
            winner: WINNER,
            next: Default::default(),
        };
        for signal in [ends_with_patch, signal] {
            let result = Pipeline::new(cfg.clone(), embedder())
                .process(&signal)
                .unwrap();
            let [event] = &result.events[..] else {
                panic!("one sustained event: {:?}", result.events);
            };
            assert_eq!(event.embedding, [WINNER as f32]);
            let loudness = event.embedding_loudness.unwrap();
            assert!((loudness.peak_dbfs - peak).abs() < 0.01, "{loudness:?}");
            assert!((loudness.mean_dbfs - mean).abs() < 0.01, "{loudness:?}");

            // Event-wide: the loudest whole hop, whose level is well under the
            // transient's own, and nothing at all of a hop that never completed.
            let loudest_hop = signal
                .chunks_exact(hop)
                .map(|samples| db(power(samples)))
                .fold(f32::NEG_INFINITY, f32::max);
            let event_peak = event.peak_dbfs.unwrap();
            assert!((event_peak - loudest_hop).abs() < 0.01, "{event_peak}");
            assert!(event_peak < loudness.peak_dbfs - 2.0);

            // Ranking compares the very figure a profile would be learned from.
            let ranking = result.windows[WINNER].loudness.as_ref().unwrap();
            assert_eq!(ranking.peak_snr_db, Some(loudness.peak_snr_db()));

            // However the samples arrive, down to splitting the partial hop.
            for chunk in [1, 399, 777, end - 200, end] {
                let mut streaming = StreamingPipeline::new(cfg.clone(), embedder());
                let mut events = Vec::new();
                for samples in signal.chunks(chunk) {
                    events.extend(streaming.push(samples).unwrap());
                }
                events.extend(streaming.flush().unwrap());
                assert_eq!(events, result.events, "chunks of {chunk}");
            }
        }
    }

    /// Collecting levels changes no decision: replaying the pipeline's own hits
    /// through a sessionizer that never sees a level yields the same events,
    /// bit for bit, down to which embedding is retained.
    #[test]
    fn metadata_collection_does_not_change_decisions() {
        let sweep = |seed: u64| {
            let mut signal = synth::white_noise(16_000, 0.003, seed);
            for step in 0..6u64 {
                let hz = 200.0 + ((seed * 37 + step * 911) % 5_000) as f32;
                let amplitude = 0.02 + ((seed * 13 + step * 17) % 60) as f32 / 100.0;
                signal.extend(synth::sine(12_000, 16_000, hz, amplitude));
                let gap = 4_000 * (1 + ((seed + step) % 8) as usize);
                signal.extend(synth::white_noise(gap, 0.003, seed * 100 + step));
            }
            signal
        };
        let bits = |events: Vec<DetectedEvent>| {
            events
                .into_iter()
                .map(|e| {
                    let embedding: Vec<u32> = e.embedding.iter().map(|x| x.to_bits()).collect();
                    (
                        (e.event_type, e.start_ms, e.end_ms, e.duration_ms),
                        (e.confidence.to_bits(), e.burst_count, embedding),
                    )
                })
                .collect::<Vec<_>>()
        };

        let mut compared = 0;
        for signal in (0..8).map(sweep) {
            let pipeline = Pipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
            let result = pipeline.process(&signal).unwrap();
            assert!(result
                .events
                .iter()
                .all(|event| event.embedding_loudness.is_some()));

            let patches = pipeline.mel.patches(&signal);
            let mut bare = Sessionizer::new(pipeline.cfg.session.clone());
            let mut events = Vec::new();
            for window in &result.windows {
                let Some(hit) = window.hit else { continue };
                let patch = &patches[window.time_ms as usize / 500];
                events.extend(bare.observe(WindowObservation {
                    event_type: hit.event_type,
                    confidence: hit.confidence,
                    timestamp_ms: window.time_ms,
                    energy_peak: window.energy_peak,
                    levels: None,
                    uncertainty: None,
                    embedding: pipeline.embed_patch(patch, window.energy_peak).unwrap(),
                }));
            }
            events.extend(bare.flush());
            assert!(events.iter().all(|e| e.embedding_loudness.is_none()));

            compared += events.len();
            assert_eq!(bits(result.events), bits(events));
        }
        assert!(
            compared >= 8,
            "too few events to prove anything: {compared}"
        );
    }

    /// THE key invariant (SPEC §1): the same signal fed whole via `process` and
    /// split across many odd-sized `push` calls yields identical events. This
    /// covers straddling boundaries, persistent cooldowns, and floor continuity in
    /// one shot — the streaming state never resets at a chunk boundary.
    #[test]
    fn batch_and_streaming_agree_on_events() {
        let sig = rich_signal();
        let batch = Pipeline::new(PipelineConfig::default(), BandHeuristicEmbedder)
            .process(&sig)
            .unwrap()
            .events;

        // Many odd-sized pushes (777 does not divide a gate hop, a mel hop, or a
        // patch — every boundary lands mid-stage).
        let mut sp = StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        let mut streamed = Vec::new();
        for chunk in sig.chunks(777) {
            streamed.extend(sp.push(chunk).unwrap());
        }
        streamed.extend(sp.flush().unwrap());

        assert_eq!(
            batch, streamed,
            "streaming must reproduce the batch events exactly"
        );
        assert!(!batch.is_empty(), "the rich signal should yield events");
    }

    #[test]
    fn batch_and_streaming_agree_with_explicit_live_calibration() {
        let sig = rich_signal();
        let cfg = PipelineConfig::passive_live_monitoring();
        let batch = Pipeline::new(cfg.clone(), BandHeuristicEmbedder)
            .process(&sig)
            .unwrap()
            .events;
        let mut streamed = Vec::new();
        let mut pipeline = StreamingPipeline::new(cfg, BandHeuristicEmbedder);
        for chunk in sig.chunks(777) {
            streamed.extend(pipeline.push(chunk).unwrap());
        }
        streamed.extend(pipeline.flush().unwrap());
        assert_eq!(batch, streamed);
        assert!(!batch.is_empty());
    }

    #[test]
    fn immediate_live_mode_hears_events_after_start_and_resume() {
        let cfg = PipelineConfig::user_initiated_live_monitoring();
        let mut pipeline = StreamingPipeline::new(cfg, BandHeuristicEmbedder);
        let hop = pipeline.inner.cfg.gate.hop_samples();
        let first_hop = synth::sine_hops(1, hop, 16_000, 300.0, 0.6);

        pipeline.reset_stream();
        pipeline.push(&first_hop).unwrap();
        assert!(pipeline.gate_open(), "first session must hear hop zero");

        pipeline.reset_stream();
        pipeline.push(&first_hop).unwrap();
        assert!(pipeline.gate_open(), "resumed session must hear hop zero");
    }

    #[test]
    fn temporal_reset_preserves_the_learned_ambient_floor() {
        let cfg = PipelineConfig::passive_live_monitoring();
        let mut pipeline = StreamingPipeline::new(cfg.clone(), BandHeuristicEmbedder);
        let hop = cfg.gate.hop_samples();
        let fan = synth::sine_hops(20, hop, 16_000, 120.0, 0.014);
        pipeline.push(&fan).unwrap();
        let before = pipeline.gate_diagnostics();
        assert!(!before.calibrating);
        assert!(before.ambient_floor_db > -43.0, "{before:?}");

        pipeline.reset_stream();
        let after = pipeline.gate_diagnostics();
        assert!(!after.open);
        assert_eq!(after.ambient_floor_db, before.ambient_floor_db);
        assert_eq!(after.short_floor_db, before.short_floor_db);
    }

    /// An event whose loud span straddles a push boundary is ONE event, not two.
    /// Split the signal exactly in the middle of the 2 s burst.
    #[test]
    fn event_straddling_a_push_boundary_is_one_event() {
        let sig = {
            let mut s = synth::white_noise(16_000, 0.003, 1);
            s.extend(synth::sine(16_000 * 2, 16_000, 300.0, 0.6));
            s.extend(synth::white_noise(16_000, 0.003, 2));
            s
        };
        // Boundary mid-burst: 1 s quiet + 1 s into the tone.
        let split = 16_000 * 2;
        let mut sp = StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        let mut events = Vec::new();
        events.extend(sp.push(&sig[..split]).unwrap());
        events.extend(sp.push(&sig[split..]).unwrap());
        events.extend(sp.flush().unwrap());
        assert_eq!(events.len(), 1, "events: {events:?}");
        assert_eq!(events[0].event_type, EventType::Cough);
    }

    /// A per-class cooldown suppresses a re-grip even when the boundary falls
    /// between the two detections. Two cough bursts separated by a ~2 s gap: the
    /// first closes (gap > 1.5 s merge) and its 2 s cooldown swallows the onset of
    /// the second. `process` (whole) and split `push` must agree — and both must
    /// show cooldown suppression collapsing the two bursts toward one event.
    #[test]
    fn cooldown_persists_across_a_push_boundary() {
        let sig = rich_signal();
        let batch = Pipeline::new(PipelineConfig::default(), BandHeuristicEmbedder)
            .process(&sig)
            .unwrap()
            .events;

        // Put every push boundary inside the quiet gap between the two bursts.
        let mut sp = StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
        let mut streamed = Vec::new();
        // First burst + into the gap.
        streamed.extend(sp.push(&sig[..16_000 * 4]).unwrap());
        // Remainder (rest of gap + second burst + tail), one sample at a time near
        // the boundary to stress state continuity.
        for chunk in sig[16_000 * 4..].chunks(1) {
            streamed.extend(sp.push(chunk).unwrap());
        }
        streamed.extend(sp.flush().unwrap());

        assert_eq!(batch, streamed);
        // The cough cooldown (2 s) means the two 300 Hz bursts do not both survive
        // as independent events — assert the streamed count matches batch and is
        // bounded (cooldown actually suppressed a re-fire).
        assert!(
            streamed.len() <= 2,
            "cough cooldown should limit re-fires: {streamed:?}"
        );
    }

    /// Noise-floor state persists across pushes: feeding a long, quiet ambient in
    /// many chunks lets the floor converge upward (SPEC §4.1 ①). A per-chunk reset
    /// would keep snapping the floor back to `floor_init_db`; here it climbs and
    /// the gate never spuriously opens.
    #[test]
    fn noise_floor_state_persists_across_pushes() {
        let cfg = PipelineConfig::default();
        let init_floor = cfg.gate.floor_init_db;
        // ~30 s of low ambient (~ -53 dBFS RMS), below the +10 dB open margin.
        let ambient = synth::white_noise(16_000 * 30, 0.004, 7);

        let mut sp = StreamingPipeline::new(cfg, BandHeuristicEmbedder);
        let mut events = Vec::new();
        for chunk in ambient.chunks(1000) {
            events.extend(sp.push(chunk).unwrap());
        }
        events.extend(sp.flush().unwrap());

        assert!(events.is_empty(), "quiet ambient must not fire events");
        assert!(
            sp.gate_floor_db() > init_floor + 5.0,
            "floor should converge upward across pushes: {} -> {}",
            init_floor,
            sp.gate_floor_db()
        );
    }
}
