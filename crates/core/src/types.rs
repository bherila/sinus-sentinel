//! Core domain types: the event taxonomy (SPEC §2) and the stored event record
//! (SPEC §4.2).

use serde::{Deserialize, Serialize};

/// Target sample rate for the whole pipeline (SPEC §4.1).
pub const SAMPLE_RATE: u32 = 16_000;

/// The seven sinus/airway event types (SPEC §2). Serialized form matches the
/// `event_type` strings used by the store and the PHR API contract (SPEC §7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventType {
    Cough,
    ThroatClearing,
    Sniffle,
    Sneeze,
    NoseBlow,
    Hawk,
    SnortSuck,
}

impl EventType {
    /// All variants, in taxonomy order.
    pub const ALL: [EventType; 7] = [
        EventType::Cough,
        EventType::ThroatClearing,
        EventType::Sniffle,
        EventType::Sneeze,
        EventType::NoseBlow,
        EventType::Hawk,
        EventType::SnortSuck,
    ];

    /// The stable snake_case identifier (matches serde + the API taxonomy).
    pub fn as_str(self) -> &'static str {
        match self {
            EventType::Cough => "cough",
            EventType::ThroatClearing => "throat_clearing",
            EventType::Sniffle => "sniffle",
            EventType::Sneeze => "sneeze",
            EventType::NoseBlow => "nose_blow",
            EventType::Hawk => "hawk",
            EventType::SnortSuck => "snort_suck",
        }
    }

    /// Parse from the snake_case identifier.
    pub fn parse(s: &str) -> Option<EventType> {
        EventType::ALL.into_iter().find(|e| e.as_str() == s)
    }

    /// Weight in the daily congestion score (SPEC §2). Blockage indicators
    /// (`sniffle`, `snort_suck`) weigh double; clearing actions weigh 1; cough 0.5.
    pub fn congestion_weight(self) -> f64 {
        match self {
            EventType::Sniffle | EventType::SnortSuck => 2.0,
            EventType::NoseBlow | EventType::Hawk | EventType::ThroatClearing => 1.0,
            EventType::Cough => 0.5,
            EventType::Sneeze => 0.0,
        }
    }

    /// Transient classes fire on a single window ≥ θ_c (SPEC §4.1 stage ④).
    pub fn is_transient(self) -> bool {
        matches!(
            self,
            EventType::Cough | EventType::Sneeze | EventType::NoseBlow | EventType::Hawk
        )
    }

    /// Weak/short classes require a coincident gate-energy peak (SPEC §4.1 ④).
    pub fn is_weak(self) -> bool {
        matches!(
            self,
            EventType::Sniffle | EventType::SnortSuck | EventType::ThroatClearing
        )
    }
}

/// Origin platform tag stored with each event (SPEC §4.2 `source`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Source {
    DesktopMac,
    DesktopWin,
    MobileIos,
    MobileAndroid,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::DesktopMac => "desktop-mac",
            Source::DesktopWin => "desktop-win",
            Source::MobileIos => "mobile-ios",
            Source::MobileAndroid => "mobile-android",
        }
    }

    /// The source for the host this build runs on.
    pub fn current_desktop() -> Source {
        #[cfg(target_os = "windows")]
        {
            Source::DesktopWin
        }
        #[cfg(not(target_os = "windows"))]
        {
            Source::DesktopMac
        }
    }
}

/// Which score scale a detection won on. The two do not compare: a native score
/// is a YAMNet class confidence, a prototype score is a cosine similarity to the
/// user's own examples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreSource {
    Native,
    Prototype,
}

impl ScoreSource {
    pub fn as_str(self) -> &'static str {
        match self {
            ScoreSource::Native => "native",
            ScoreSource::Prototype => "prototype",
        }
    }

    pub fn parse(s: &str) -> Option<ScoreSource> {
        [ScoreSource::Native, ScoreSource::Prototype]
            .into_iter()
            .find(|source| source.as_str() == s)
    }
}

/// What can stand second to a detection: another event class, or one of the two
/// background sounds these events are commonly confused with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunnerUpClass {
    Speech,
    Breathing,
    #[serde(untagged)]
    Event(EventType),
}

impl RunnerUpClass {
    pub fn as_str(self) -> &'static str {
        match self {
            RunnerUpClass::Speech => "speech",
            RunnerUpClass::Breathing => "breathing",
            RunnerUpClass::Event(class) => class.as_str(),
        }
    }

    pub fn parse(s: &str) -> Option<RunnerUpClass> {
        match s {
            "speech" => Some(RunnerUpClass::Speech),
            "breathing" => Some(RunnerUpClass::Breathing),
            _ => EventType::parse(s).map(RunnerUpClass::Event),
        }
    }
}

/// How contested an event's decision was, taken from the window that supplied its
/// confidence. Metadata only: it is measured after the decision and never feeds
/// back into one. See [`crate::classify::uncertainty`] for the exact definition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecisionUncertainty {
    pub win_source: ScoreSource,
    /// The strongest alternative, or `None` when nothing else scored.
    pub runner_up: Option<RunnerUpClass>,
    pub runner_up_score: Option<f32>,
    /// `confidence - runner_up_score`, only when both are on the `win_source`
    /// scale. Negative when a class that scored higher was held back by a guard
    /// or outranked on loudness.
    pub margin: Option<f32>,
}

/// A stored respiratory event — mirrors the `events` table (SPEC §4.2) and the
/// per-event payload of the batch upload contract (SPEC §7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// `client_event_uuid` — idempotency key.
    pub uuid: String,
    pub event_type: EventType,
    /// UTC ISO-8601.
    pub occurred_at: chrono::DateTime<chrono::Utc>,
    /// Local UTC offset in minutes, for "morning vs night" charts.
    pub tz_offset_min: i32,
    pub duration_ms: i64,
    pub confidence: f32,
    pub burst_count: i64,
    /// Loudest 50 ms hop in the event, dBFS. `None` for events recorded before
    /// loudness was captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_dbfs: Option<f32>,
    /// Power-domain mean level across the event, dBFS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_dbfs: Option<f32>,
    /// Adaptive noise floor at onset, dBFS — `peak_dbfs - noise_floor_dbfs` is
    /// the sound's loudness relative to the room.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_floor_dbfs: Option<f32>,
    /// How contested the decision was. `None` for events recorded before it was
    /// captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<DecisionUncertainty>,
    pub model_version: String,
    pub source: Source,
    /// Stable per-install UUID.
    pub device_id: String,
    /// `None` = pending upload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uploaded_at: Option<chrono::DateTime<chrono::Utc>>,
    /// User removed a local false positive.
    #[serde(default)]
    pub deleted: bool,
    /// When the user reported this as a misdetection. The row is kept — a health
    /// record should retain the fact that the classifier got it wrong — but it
    /// is excluded from every count and chart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub false_positive_at: Option<chrono::DateTime<chrono::Utc>>,
    /// What the sound actually was, when the user recharacterized it. Unlike a
    /// false positive this event still counts; it just counts as this class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrected_to: Option<EventType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrected_at: Option<chrono::DateTime<chrono::Utc>>,
    /// Number of times the server has `rejected` this event on upload. After a
    /// small cap it stops being re-sent and is surfaced in history instead
    /// (SPEC §4.3 — a rejected event is a permanent no-op, not a retry loop).
    #[serde(default)]
    pub reject_count: i64,
    /// When the most recent rejection was recorded (`None` = never rejected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_at: Option<chrono::DateTime<chrono::Utc>>,
}

/// Loudness of one exact analysis window — the window whose embedding is kept.
///
/// Deliberately separate from the peak/mean/floor on [`Event`], which describe
/// the whole merged event: its loudest hop may belong to a different window
/// than the one the classifier was most confident about. Only the
/// disabled-by-default loudness ranking learns from it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowLoudness {
    /// Loudest 50 ms hop in the window, dBFS. The window ends partway through a
    /// hop; that shorter piece is measured on its own.
    pub peak_dbfs: f32,
    /// Power-domain mean over the whole window, dBFS.
    pub mean_dbfs: f32,
    /// Adaptive noise floor at the window's start, dBFS.
    pub noise_floor_dbfs: f32,
}

impl WindowLoudness {
    /// The window's peak relative to the room, dB.
    pub fn peak_snr_db(&self) -> f32 {
        self.peak_dbfs - self.noise_floor_dbfs
    }
}

/// `peak - floor`: how far a sound rose above the room, in dB. `None` when
/// either side was never recorded.
pub fn peak_snr_db(peak_dbfs: Option<f32>, noise_floor_dbfs: Option<f32>) -> Option<f32> {
    Some(peak_dbfs? - noise_floor_dbfs?)
}

/// How every shell words loudness: absolute level first, then dB over the room
/// when the floor is known. `None` when no level was recorded, so a legacy row
/// shows nothing rather than an invented zero.
pub fn loudness_label(peak_dbfs: Option<f32>, peak_snr_db: Option<f32>) -> Option<String> {
    let peak = peak_dbfs?;
    Some(match peak_snr_db {
        Some(snr) => format!("{peak:.0} dBFS ({snr:+.0} dB over room)"),
        None => format!("{peak:.0} dBFS"),
    })
}

impl Event {
    /// The event's peak relative to the room, dB.
    pub fn peak_snr_db(&self) -> Option<f32> {
        peak_snr_db(self.peak_dbfs, self.noise_floor_dbfs)
    }

    /// The class this event counts as: the correction when the user supplied
    /// one, otherwise what the classifier decided. Mirrors the PHR's
    /// `COALESCE(corrected_to_event_type, event_type)`.
    pub fn effective_type(&self) -> EventType {
        self.corrected_to.unwrap_or(self.event_type)
    }

    /// Whether this event should be counted. A reported misdetection is
    /// retained but never contributes to counts, charts, or the congestion
    /// score.
    pub fn counts(&self) -> bool {
        self.false_positive_at.is_none() && !self.deleted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_type_roundtrips_through_str() {
        for et in EventType::ALL {
            assert_eq!(EventType::parse(et.as_str()), Some(et));
        }
        assert_eq!(EventType::parse("nope"), None);
    }

    #[test]
    fn loudness_label_tolerates_missing_levels() {
        assert_eq!(
            loudness_label(Some(-12.4), peak_snr_db(Some(-12.4), Some(-55.0))).as_deref(),
            Some("-12 dBFS (+43 dB over room)")
        );
        assert_eq!(
            loudness_label(Some(-12.4), peak_snr_db(Some(-12.4), None)).as_deref(),
            Some("-12 dBFS")
        );
        assert_eq!(loudness_label(None, peak_snr_db(None, Some(-55.0))), None);
    }

    #[test]
    fn serde_uses_snake_case() {
        let j = serde_json::to_string(&EventType::SnortSuck).unwrap();
        assert_eq!(j, "\"snort_suck\"");
    }

    #[test]
    fn runner_up_and_source_names_roundtrip() {
        let mut classes: Vec<_> = EventType::ALL
            .into_iter()
            .map(RunnerUpClass::Event)
            .collect();
        classes.extend([RunnerUpClass::Speech, RunnerUpClass::Breathing]);
        for class in classes {
            assert_eq!(RunnerUpClass::parse(class.as_str()), Some(class));
            let json = serde_json::to_string(&class).unwrap();
            assert_eq!(json, format!("\"{}\"", class.as_str()));
            assert_eq!(serde_json::from_str::<RunnerUpClass>(&json).unwrap(), class);
        }
        assert_eq!(RunnerUpClass::parse("keyboard"), None);
        for source in [ScoreSource::Native, ScoreSource::Prototype] {
            assert_eq!(ScoreSource::parse(source.as_str()), Some(source));
        }
        assert_eq!(ScoreSource::parse("nope"), None);
    }

    #[test]
    fn transient_and_weak_partition_matches_spec() {
        // Every class is exactly one of transient or weak (sneeze counts transient).
        for et in EventType::ALL {
            assert_ne!(et.is_transient(), et.is_weak(), "{et:?}");
        }
    }

    #[test]
    fn congestion_weights_match_spec_formula() {
        assert_eq!(EventType::Sniffle.congestion_weight(), 2.0);
        assert_eq!(EventType::SnortSuck.congestion_weight(), 2.0);
        assert_eq!(EventType::Cough.congestion_weight(), 0.5);
        assert_eq!(EventType::Hawk.congestion_weight(), 1.0);
    }

    #[test]
    fn source_strings_match_schema() {
        assert_eq!(Source::DesktopMac.as_str(), "desktop-mac");
        assert_eq!(
            serde_json::to_string(&Source::MobileAndroid).unwrap(),
            "\"mobile-android\""
        );
    }
}
