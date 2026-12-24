//! Headless harness (SPEC §4.1 accuracy loop, §9). Runs the *identical* core
//! pipeline on WAV files and synthetic signals:
//!
//! - `classify <file.wav>` — per-window scores + final sessionized events.
//! - `enroll <db> <class> <file.wav>` — store local prototype embeddings.
//! - `soak [--secs N]` — quiet-room CPU soak: the complete streaming pipeline
//!   over N s of silence must remain gate-only (SPEC §9).
//! - `calibrate <dir>` — derive per-class thresholds from a labeled corpus.
//! - `evaluate <dir>` — what the detector makes of a folder of labeled clips.
//! - `gen-testdata <dir>` — write the synthetic golden corpus (clearly synthetic).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use sinus_core::audio::{write_wav_16k_mono, AudioSource, BufferedAudioSource};
use sinus_core::classify::embed::{BandHeuristicEmbedder, Embedder, WindowFeatures};
use sinus_core::classify::loudness::{LoudnessProfiles, LoudnessRanking};
use sinus_core::gate::GateConfig;
use sinus_core::mel::{loudest_patch, MelPatch};
use sinus_core::pipeline::{Pipeline, PipelineConfig, PipelineResult, StreamingPipeline};
use sinus_core::store::Store;
use sinus_core::synth;
use sinus_core::types::{loudness_label, peak_snr_db, EventType};

const PROTOTYPE_SIM_THRESHOLD: f32 = 0.65;
const PROTOTYPE_NEGATIVE_MARGIN: f32 = 0.05;

enum CliEmbedder {
    Heuristic(BandHeuristicEmbedder),
    #[cfg(feature = "onnx")]
    Yamnet(sinus_core::classify::yamnet::YamnetOnnx),
}

impl Embedder for CliEmbedder {
    fn model_version(&self) -> String {
        match self {
            CliEmbedder::Heuristic(embedder) => embedder.model_version(),
            #[cfg(feature = "onnx")]
            CliEmbedder::Yamnet(embedder) => embedder.model_version(),
        }
    }

    fn embed(
        &self,
        patch: &MelPatch,
        energy_peak: bool,
    ) -> sinus_core::error::Result<WindowFeatures> {
        match self {
            CliEmbedder::Heuristic(embedder) => embedder.embed(patch, energy_peak),
            #[cfg(feature = "onnx")]
            CliEmbedder::Yamnet(embedder) => embedder.embed(patch, energy_peak),
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str);
    let rest: &[String] = args.get(1..).unwrap_or(&[]);

    let result = match cmd {
        Some("classify") => cmd_classify(rest),
        Some("enroll") => cmd_enroll(rest),
        Some("keyring-status") => cmd_keyring_status(rest),
        Some("keyring-set") => cmd_keyring_set(rest),
        Some("soak") => cmd_soak(rest),
        Some("calibrate") => cmd_calibrate(rest),
        Some("evaluate") => cmd_evaluate(rest),
        Some("gen-testdata") => cmd_gen_testdata(rest),
        Some("--help") | Some("-h") | Some("help") | None => {
            print_usage();
            Ok(())
        }
        Some(other) => Err(format!("unknown command: {other}")),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!(
        "sinus-cli (core {})\n\n\
         USAGE:\n  \
         sinus-cli classify <file.wav> [--model <yamnet.onnx>] [--enrollments <events.db>]\n  \
         sinus-cli enroll <events.db> <class> <file.wav> --model <yamnet.onnx>\n  \
         sinus-cli keyring-status\n  \
         sinus-cli keyring-set  # reads the token from stdin\n  \
         sinus-cli soak [--secs N]\n  \
         sinus-cli calibrate <dir>\n  \
         sinus-cli evaluate <dir> [--model <yamnet.onnx>] [--no-head]  # <dir>/<label>/*.wav\n  \
         sinus-cli gen-testdata <dir>\n",
        sinus_core::CORE_VERSION
    );
}

fn build_embedder(model_path: Option<&Path>) -> Result<CliEmbedder, String> {
    let Some(model_path) = model_path else {
        return Ok(CliEmbedder::Heuristic(BandHeuristicEmbedder));
    };

    #[cfg(feature = "onnx")]
    {
        let embedder = sinus_core::classify::yamnet::YamnetOnnx::load(model_path)
            .map_err(|e| e.to_string())?;
        Ok(CliEmbedder::Yamnet(embedder))
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = model_path;
        Err("--model requires building sinus-cli with --features onnx".to_string())
    }
}

fn read_wav(path: &Path) -> Result<Vec<f32>, String> {
    let mut src = BufferedAudioSource::open_wav(path).map_err(|e| format!("open {path:?}: {e}"))?;
    let mut samples = Vec::new();
    let mut buf = vec![0.0f32; 16_000];
    loop {
        let n = src.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        samples.extend_from_slice(&buf[..n]);
    }
    Ok(samples)
}

fn build_pipeline(
    model_path: Option<&Path>,
    enrollments_path: Option<&Path>,
) -> Result<Pipeline<CliEmbedder>, String> {
    let mut pipeline = Pipeline::new(PipelineConfig::default(), build_embedder(model_path)?);
    if let Some(path) = enrollments_path {
        let store = Store::open(path).map_err(|e| format!("open enrollments {path:?}: {e}"))?;
        let matcher = store
            .prototype_matcher(PROTOTYPE_SIM_THRESHOLD, PROTOTYPE_NEGATIVE_MARGIN)
            .map_err(|e| e.to_string())?;
        if let Some(matcher) = matcher {
            // The device the database belongs to, not the one replaying it.
            let device_id = store.setting_get("device_id").map_err(|e| e.to_string())?;
            let samples = store
                .classifier_loudness_samples()
                .map_err(|e| e.to_string())?;
            let loudness = device_id.map_or_else(LoudnessProfiles::default, |id| {
                LoudnessProfiles::from_samples(&samples, &id)
            });
            pipeline = pipeline.with_prototypes(matcher.with_loudness_profiles(loudness));
        }
    }
    Ok(pipeline)
}

fn run_wav(
    path: &Path,
    model_path: Option<&Path>,
    enrollments_path: Option<&Path>,
) -> Result<PipelineResult, String> {
    let samples = read_wav(path)?;
    build_pipeline(model_path, enrollments_path)?
        .process(&samples)
        .map_err(|e| e.to_string())
}

fn cmd_classify(args: &[String]) -> Result<(), String> {
    let path = PathBuf::from(args.first().ok_or("usage: classify <file.wav>")?);
    let mut model_path: Option<PathBuf> = None;
    let mut enrollments_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_path = Some(PathBuf::from(
                    args.get(i + 1).ok_or("--model needs a path")?,
                ));
                i += 2;
            }
            "--enrollments" => {
                enrollments_path = Some(PathBuf::from(
                    args.get(i + 1).ok_or("--enrollments needs a path")?,
                ));
                i += 2;
            }
            other => return Err(format!("unexpected arg: {other}")),
        }
    }
    let result = run_wav(&path, model_path.as_deref(), enrollments_path.as_deref())?;

    println!("== per-window scores ({}) ==", path.display());
    for w in &result.windows {
        if !w.active {
            continue;
        }
        let top: Vec<String> = w
            .scores
            .iter()
            .take(3)
            .map(|(et, s)| format!("{}={:.2}", et.as_str(), s))
            .collect();
        let hit = w
            .hit
            .map(|h| format!(" -> {}", h.event_type.as_str()))
            .unwrap_or_default();
        println!(
            "  t={:>6}ms peak={} speech={:.2} [{}]{}",
            w.time_ms,
            if w.energy_peak { "Y" } else { "n" },
            w.speech,
            top.join(" "),
            hit
        );
        if let Some(ranking) = &w.loudness {
            println!("             {}", describe_loudness(ranking));
        }
    }

    println!("== events ==");
    if result.events.is_empty() {
        println!("  (none)");
    }
    for e in &result.events {
        println!(
            "  {:<15} start={:>6}ms dur={:>5}ms conf={:.2} bursts={}",
            e.event_type.as_str(),
            e.start_ms,
            e.duration_ms,
            e.confidence,
            e.burst_count
        );
        let event_loudness =
            loudness_label(e.peak_dbfs, peak_snr_db(e.peak_dbfs, e.noise_floor_dbfs));
        let window_loudness = e.embedding_loudness.and_then(|w| {
            let peak = Some(w.peak_dbfs);
            loudness_label(peak, peak_snr_db(peak, Some(w.noise_floor_dbfs)))
        });
        if let Some((event, window)) = event_loudness.zip(window_loudness) {
            println!("    loudness: event {event}, best window {window}");
        }
    }
    Ok(())
}

/// One line that accounts for a loudness ranking: each candidate's base score,
/// compatibility and adjustment, then the decision without loudness and with it.
fn describe_loudness(ranking: &LoudnessRanking) -> String {
    let level = ranking
        .peak_snr_db
        .map_or("unknown".to_string(), |db| format!("{db:+.1}dB"));
    let candidates: Vec<String> = ranking
        .candidates
        .iter()
        .map(|c| {
            let fit = c
                .compatibility
                .map_or("none".to_string(), |fit| format!("{fit:.2}"));
            format!(
                "{} base={:.3} fit={fit} adj={:+.3}",
                c.event_type.as_str(),
                c.base_score,
                c.adjustment
            )
        })
        .collect();
    format!(
        "loudness {level} over room, {}: {} | {} -> {}",
        ranking.source.as_str(),
        candidates.join("; "),
        ranking.baseline.event_type.as_str(),
        ranking.selected.event_type.as_str()
    )
}

fn cmd_enroll(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err(
            "usage: enroll <events.db> <class> <file.wav> --model <yamnet.onnx>".to_string(),
        );
    }
    let db_path = PathBuf::from(&args[0]);
    let class = EventType::parse(&args[1]).ok_or_else(|| {
        format!(
            "unknown class `{}`; expected one of: {}",
            args[1],
            EventType::ALL
                .iter()
                .map(|event_type| event_type.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    let wav_path = PathBuf::from(&args[2]);
    let mut model_path: Option<PathBuf> = None;
    let mut is_negative = false;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_path = Some(PathBuf::from(
                    args.get(i + 1).ok_or("--model needs a path")?,
                ));
                i += 2;
            }
            "--negative" => {
                is_negative = true;
                i += 1;
            }
            other => return Err(format!("unexpected arg: {other}")),
        }
    }
    let model_path = model_path.ok_or("enroll requires --model <yamnet.onnx>")?;
    let embedder = build_embedder(Some(&model_path))?;
    let samples = read_wav(&wav_path)?;
    let patch = loudest_patch(&samples)
        .ok_or("recording is shorter than one 0.96-second analysis window")?;

    let store = Store::open(&db_path).map_err(|e| format!("open {db_path:?}: {e}"))?;
    let features = embedder.embed(&patch, true).map_err(|e| e.to_string())?;
    // Nothing here can ask the user, so say so and let the example count once.
    let duplicate = if is_negative {
        None
    } else {
        store
            .near_duplicate_take(class, &features.embedding, None)
            .map_err(|e| e.to_string())?
    };
    if let Some((earlier, similarity)) = duplicate {
        eprintln!(
            "warning: nearly identical (similarity {similarity:.3}) to the {} take saved {}; \
             the two count as one example",
            class.as_str(),
            earlier.created_at
        );
    }
    store
        .add_enrollment(class, &features.embedding, is_negative)
        .map_err(|e| e.to_string())?;
    println!(
        "enrolled 1 {} embedding for {} from {}",
        if is_negative { "negative" } else { "positive" },
        class.as_str(),
        wav_path.display()
    );
    Ok(())
}

fn cmd_keyring_status(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err("usage: keyring-status".to_string());
    }
    #[cfg(feature = "keyring")]
    {
        use sinus_core::token::{KeyringTokenStore, TokenStore};
        let store = KeyringTokenStore::new("SinusSentinel", "phr-api-token");
        let present = store.get_token().map_err(|e| e.to_string())?.is_some();
        println!("{}", if present { "present" } else { "missing" });
        Ok(())
    }
    #[cfg(not(feature = "keyring"))]
    {
        Err("keyring-status requires building sinus-cli with --features keyring".to_string())
    }
}

fn cmd_keyring_set(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err("usage: keyring-set (token is read from stdin)".to_string());
    }
    #[cfg(feature = "keyring")]
    {
        use std::io::Read;

        use sinus_core::token::{KeyringTokenStore, TokenStore};
        let mut token = String::new();
        std::io::stdin()
            .read_to_string(&mut token)
            .map_err(|e| e.to_string())?;
        let token = token.trim();
        if token.is_empty() {
            return Err("stdin contained an empty token".to_string());
        }
        KeyringTokenStore::new("SinusSentinel", "phr-api-token")
            .set_token(token)
            .map_err(|e| e.to_string())?;
        println!("saved");
        Ok(())
    }
    #[cfg(not(feature = "keyring"))]
    {
        Err("keyring-set requires building sinus-cli with --features keyring".to_string())
    }
}

fn cmd_soak(args: &[String]) -> Result<(), String> {
    let mut secs = 600u64;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--secs" {
            secs = args
                .get(i + 1)
                .and_then(|s| s.parse().ok())
                .ok_or("--secs needs a number")?;
            i += 2;
        } else {
            return Err(format!("unexpected arg: {}", args[i]));
        }
    }

    let cfg = GateConfig::default();
    let hop = cfg.hop_samples();
    let mut pipeline = StreamingPipeline::new(PipelineConfig::default(), BandHeuristicEmbedder);
    // Very-low-level noise stands in for a "quiet room" (not digital-zero).
    let silence_hop = synth::white_noise(hop, 0.0005, 12345);

    let total_hops = (secs * cfg.sample_rate as u64) / hop as u64;
    let start = std::time::Instant::now();
    let mut open_hops = 0u64;
    let mut events = Vec::new();
    for _ in 0..total_hops {
        events.extend(pipeline.push(&silence_hop).map_err(|e| e.to_string())?);
        if pipeline.gate_open() {
            open_hops += 1;
        }
    }
    events.extend(pipeline.flush().map_err(|e| e.to_string())?);
    let elapsed = start.elapsed();

    println!("soak: {secs}s silence, {total_hops} hops");
    println!("  gate-open hops: {open_hops} (want 0)");
    println!("  events: {} (want 0)", events.len());
    println!(
        "  processing wall time: {:.3}s ({:.0} hops/s)",
        elapsed.as_secs_f64(),
        total_hops as f64 / elapsed.as_secs_f64().max(1e-9)
    );
    if open_hops > 0 || !events.is_empty() {
        return Err(format!(
            "quiet-room budget violated: {open_hops} open hops, {} events",
            events.len()
        ));
    }
    println!("  OK: full pipeline stayed gate-only for the entire soak");
    Ok(())
}

/// Extract the leading class label from a filename like `cough_01.wav` or
/// `throat_clearing.wav`.
fn label_from_filename(path: &Path) -> Option<EventType> {
    let stem = path.file_stem()?.to_str()?;
    for et in EventType::ALL {
        if stem == et.as_str() || stem.starts_with(&format!("{}_", et.as_str())) {
            return Some(et);
        }
    }
    None
}

fn cmd_calibrate(args: &[String]) -> Result<(), String> {
    let dir = PathBuf::from(args.first().ok_or("usage: calibrate <dir>")?);
    let mut positives: BTreeMap<&'static str, Vec<f32>> = BTreeMap::new();

    let entries = std::fs::read_dir(&dir).map_err(|e| format!("read {dir:?}: {e}"))?;
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("wav") {
            continue;
        }
        let Some(label) = label_from_filename(&path) else {
            continue;
        };
        let result = run_wav(&path, None, None)?;
        // Highest confidence among events of the labeled class in this file.
        let conf = result
            .events
            .iter()
            .filter(|e| e.event_type == label)
            .map(|e| e.confidence)
            .fold(0.0f32, f32::max);
        positives.entry(label.as_str()).or_default().push(conf);
    }

    if positives.is_empty() {
        return Err(format!(
            "no labeled *.wav files in {dir:?} (name them e.g. cough_01.wav)"
        ));
    }

    // Suggest θ_c = 70% of the weakest true positive, floored at 0.1.
    let mut thresholds: BTreeMap<String, f32> = BTreeMap::new();
    for (class, confs) in &positives {
        let min = confs.iter().cloned().fold(f32::INFINITY, f32::min);
        let thr = (min * 0.7).max(0.1);
        thresholds.insert(class.to_string(), (thr * 100.0).round() / 100.0);
    }

    println!("{}", serde_json::to_string_pretty(&thresholds).unwrap());
    Ok(())
}

/// Run every `<dir>/<label>/*.wav` and print, per label, the share of clips that
/// logged each event type (one clip can log several) or nothing, and how many
/// events a clip logs. The labels are whatever the folders are called, so sounds
/// that should stay silent get rows of their own.
///
/// Any corpus works; none is committed (issue #4). Clips the head was trained on
/// or its constants were chosen on say nothing about its accuracy.
fn cmd_evaluate(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: evaluate <dir> [--model <yamnet.onnx>] [--no-head]";
    let dir = PathBuf::from(args.first().ok_or(USAGE)?);
    let mut model_path: Option<PathBuf> = None;
    let mut with_head = true;
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--model" => model_path = Some(rest.next().ok_or("--model needs a path")?.into()),
            "--no-head" => with_head = false,
            other => return Err(format!("unexpected arg: {other}")),
        }
    }
    let mut pipeline = build_pipeline(model_path.as_deref(), None)?;
    if !with_head {
        pipeline = pipeline.without_head();
    }

    println!("model {}", pipeline.model_version());
    print!("{:<18}{:>6}", "label", "clips");
    for class in EventType::ALL {
        print!("{:>17}", class.as_str());
    }
    println!("{:>9}{:>13}", "nothing", "events/clip");
    for folder in sorted_entries(&dir)? {
        if !folder.is_dir() {
            continue;
        }
        let tally = tally_folder(&pipeline, &folder)?;
        if tally.clips == 0 {
            continue;
        }
        let clips = tally.clips as f64;
        let share = |n: usize| format!("{:.0}%", 100.0 * n as f64 / clips);
        let label = folder.file_name().unwrap_or_default().to_string_lossy();
        print!("{label:<18}{:>6}", tally.clips);
        for class in EventType::ALL {
            print!("{:>17}", share(tally.fired(class)));
        }
        let per_clip = tally.events as f64 / clips;
        println!("{:>9}{per_clip:>13.2}", share(tally.silent));
    }
    Ok(())
}

/// What the detector logged for the clips under one label.
#[derive(Default)]
struct Tally {
    clips: usize,
    events: usize,
    silent: usize,
    /// Clips that logged each event type.
    fired: BTreeMap<&'static str, usize>,
}

impl Tally {
    fn fired(&self, class: EventType) -> usize {
        self.fired.get(class.as_str()).copied().unwrap_or(0)
    }
}

fn tally_folder(pipeline: &Pipeline<CliEmbedder>, folder: &Path) -> Result<Tally, String> {
    // A clip may start or end on its sound; the app always hears the room too.
    let room = |seed| synth::white_noise(sinus_core::types::SAMPLE_RATE as usize * 2, 0.0006, seed);
    let mut tally = Tally::default();
    for clip in sorted_entries(folder)? {
        if clip.extension().is_none_or(|e| e != "wav") {
            continue;
        }
        let samples = [room(1), read_wav(&clip)?, room(2)].concat();
        let events = pipeline
            .process(&samples)
            .map_err(|e| e.to_string())?
            .events;
        let classes: BTreeSet<_> = events.iter().map(|e| e.event_type.as_str()).collect();
        tally.clips += 1;
        tally.events += events.len();
        tally.silent += usize::from(classes.is_empty());
        for class in classes {
            *tally.fired.entry(class).or_default() += 1;
        }
    }
    Ok(tally)
}

fn sorted_entries(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths = std::fs::read_dir(dir)
        .and_then(|entries| {
            entries
                .map(|entry| Ok(entry?.path()))
                .collect::<std::io::Result<Vec<_>>>()
        })
        .map_err(|e| format!("read {dir:?}: {e}"))?;
    paths.sort();
    Ok(paths)
}

fn cmd_gen_testdata(args: &[String]) -> Result<(), String> {
    let dir = PathBuf::from(args.first().ok_or("usage: gen-testdata <dir>")?);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let files = generate_corpus(&dir)?;
    for f in &files {
        println!("wrote {}", f.display());
    }
    Ok(())
}

/// Write the synthetic golden corpus. Positive tone bursts map deterministically
/// to classes via [`BandHeuristicEmbedder`]; quiet negatives keep the gate shut.
/// Clearly synthetic — real recordings come from the user later.
pub fn generate_corpus(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let sr = sinus_core::types::SAMPLE_RATE;
    let mut written = Vec::new();
    let mut write = |name: &str, samples: &[f32]| -> Result<(), String> {
        let path = dir.join(name);
        write_wav_16k_mono(&path, samples).map_err(|e| e.to_string())?;
        written.push(path);
        Ok(())
    };

    // Positives: ~1 s quiet, 1.5 s loud tone in the class band, ~1 s quiet.
    let positives = [
        ("cough.wav", 300.0f32),
        ("throat_clearing.wav", 700.0),
        ("sneeze.wav", 1500.0),
        ("sniffle.wav", 4500.0),
    ];
    for (name, freq) in positives {
        let mut sig = synth::white_noise(sr as usize, 0.003, 1);
        sig.extend(synth::sine((sr as usize) * 3 / 2, sr, freq, 0.6));
        sig.extend(synth::white_noise(sr as usize, 0.003, 2));
        write(name, &sig)?;
    }

    // Quiet negatives: gate should never open → zero events.
    write("silence.wav", &synth::silence((sr as usize) * 2))?;
    write(
        "quiet_room.wav",
        &synth::white_noise((sr as usize) * 2, 0.0006, 9),
    )?;

    // Hard negative (loud broadband) — kept for real-model precision scoring; the
    // deterministic backbone can't reject it (that is YAMNet's job, plus enrolled
    // negatives + the speech guard, covered by unit tests).
    let mut noise = synth::white_noise(sr as usize, 0.003, 3);
    noise.extend(synth::white_noise(sr as usize, 0.5, 4));
    noise.extend(synth::white_noise(sr as usize, 0.003, 5));
    write("noise_burst.wav", &noise)?;

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_parse_from_filenames() {
        assert_eq!(
            label_from_filename(Path::new("cough_01.wav")),
            Some(EventType::Cough)
        );
        assert_eq!(
            label_from_filename(Path::new("throat_clearing.wav")),
            Some(EventType::ThroatClearing)
        );
        assert_eq!(
            label_from_filename(Path::new("nose_blow_3.wav")),
            Some(EventType::NoseBlow)
        );
        assert_eq!(label_from_filename(Path::new("random.wav")), None);
    }

    #[test]
    fn evaluate_tallies_what_each_clip_logged() {
        let dir = std::env::temp_dir().join(format!("sinus-evaluate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        generate_corpus(&dir).unwrap();
        std::fs::write(dir.join("notes.txt"), "not a clip").unwrap();
        let pipeline = build_pipeline(None, None).unwrap();
        let tally = tally_folder(&pipeline, &dir);
        std::fs::remove_dir_all(&dir).unwrap();

        // Four tones, two quiet clips, and a noise burst the backbone also names.
        let tally = tally.unwrap();
        assert_eq!((tally.clips, tally.silent), (7, 2));
        assert_eq!(tally.fired(EventType::Cough), 1);
        assert_eq!(tally.fired(EventType::ThroatClearing), 1);
        assert_eq!(tally.fired(EventType::Hawk), 0);
        assert!(tally.events >= 5);
        assert!(tally_folder(&pipeline, &dir).is_err(), "the folder is gone");
    }

    #[test]
    fn loudness_line_accounts_for_the_decision() {
        use sinus_core::classify::decision::WindowHit;
        use sinus_core::classify::loudness::{CandidateSource, RankedCandidate};

        let candidate = |event_type, base_score, compatibility, adjustment| RankedCandidate {
            event_type,
            base_score,
            compatibility,
            adjustment,
        };
        let hit = |event_type, confidence| WindowHit {
            event_type,
            confidence,
        };
        let mut ranking = LoudnessRanking {
            source: CandidateSource::Native,
            peak_snr_db: Some(12.0),
            candidates: vec![
                candidate(EventType::Cough, 0.52, Some(0.011), -0.029),
                candidate(EventType::Sneeze, 0.5, Some(1.0), 0.03),
                candidate(EventType::Sniffle, 0.4, None, 0.0),
            ],
            baseline: hit(EventType::Cough, 0.52),
            selected: hit(EventType::Sneeze, 0.5),
        };
        assert_eq!(
            describe_loudness(&ranking),
            "loudness +12.0dB over room, native: cough base=0.520 fit=0.01 adj=-0.029; \
             sneeze base=0.500 fit=1.00 adj=+0.030; sniffle base=0.400 fit=none adj=+0.000 \
             | cough -> sneeze"
        );
        ranking.peak_snr_db = None;
        assert!(describe_loudness(&ranking).starts_with("loudness unknown over room"));
    }
}
