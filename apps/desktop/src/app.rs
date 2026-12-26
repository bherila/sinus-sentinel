//! egui app + tray integration (SPEC §6). The tray gives at-a-glance status and
//! quick actions; a single egui window hosts the History and Settings views. All
//! data logic lives in [`crate::state`] (unit-tested); this file is the renderer.
//!
//! Mic permission and interactive tray behaviour can't be verified in CI — this
//! layer is kept compiling and clippy-clean, with the testable logic factored out.

use chrono::Utc;
use eframe::egui;
use egui_plot::{Bar, BarChart, Legend, Plot};
use sinus_core::store::Store;
use sinus_core::sync::Mode;
use sinus_core::types::{loudness_label, Event, EventType};

use crate::shared::{ModelStatus, SharedStatus, TeachState};
use sinus_app::instance::InstanceGuard;
use sinus_app::review::{self, ReviewItem};
use sinus_app::settings;
use sinus_app::state::{self, local_offset_minutes, PauseState};
use sinus_app::teach::{self, ClassStatus, DuplicateChoice, PendingTake, StatusCache};

/// Menu item ids.
#[cfg_attr(test, allow(dead_code))]
mod ids {
    pub const PAUSE_15: &str = "pause_15";
    pub const PAUSE_60: &str = "pause_60";
    pub const PAUSE_INDEF: &str = "pause_indef";
    pub const RESUME: &str = "resume";
    pub const MODE_AUTO: &str = "mode_auto";
    pub const MODE_OFFLINE_FIRST: &str = "mode_offline_first";
    pub const MODE_OFFLINE_STRICT: &str = "mode_offline_strict";
    pub const SYNC_NOW: &str = "sync_now";
    pub const OPEN_HISTORY: &str = "open_history";
    pub const OPEN_SETTINGS: &str = "open_settings";
    pub const QUIT: &str = "quit";
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    History,
    Settings,
}

/// Which events the History list shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HistoryFilter {
    Recent,
    NeedsReview,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrayState {
    Listening,
    Calibrating,
    Paused,
    Warning,
    Offline,
}

impl TrayState {
    fn glyph(self) -> &'static str {
        match self {
            TrayState::Listening => "🟢",
            TrayState::Calibrating => "⏳",
            TrayState::Paused => "⏸",
            TrayState::Warning => "⚠",
            TrayState::Offline => "📴",
        }
    }

    #[cfg(not(test))]
    fn color(self) -> [u8; 3] {
        match self {
            TrayState::Listening => [0x2e, 0xa0, 0x43],
            TrayState::Calibrating => [0xf0, 0xad, 0x4e],
            TrayState::Paused => [0xf0, 0xad, 0x4e],
            TrayState::Warning => [0xd9, 0x53, 0x4f],
            TrayState::Offline => [0x77, 0x77, 0x77],
        }
    }

    #[cfg(not(test))]
    fn tooltip(self) -> &'static str {
        match self {
            TrayState::Listening => "Sinus Sentinel — listening",
            TrayState::Calibrating => "Sinus Sentinel — Calibrating room…",
            TrayState::Paused => "Sinus Sentinel — paused",
            TrayState::Warning => "Sinus Sentinel — model unavailable",
            TrayState::Offline => "Sinus Sentinel — offline-strict",
        }
    }
}

/// The tray decision, free of `App`'s eframe plumbing so tests can pin the
/// priority order without constructing an `eframe::CreationContext`.
fn tray_state(mode: Mode, paused: bool, shared: &SharedStatus) -> TrayState {
    // A missing model (fail-soft fallback in the capture thread) is a warning
    // state (SPEC §6 tray "⚠"), shown ahead of the plain listening glyph.
    match mode {
        Mode::OfflineStrict => TrayState::Offline,
        _ if paused || shared.low_power() || shared.quiet() => TrayState::Paused,
        _ if shared.model() == ModelStatus::Missing => TrayState::Warning,
        _ if shared.calibrating() => TrayState::Calibrating,
        _ => TrayState::Listening,
    }
}

/// A pending action from the recent-events list, applied after the row loop so
/// the store is not mutated while it is being iterated.
enum HistoryAction {
    Confirm(Event),
    Report(Event),
    Recharacterize(Event, EventType),
    Restore(Event),
}

/// Human-readable class name.
fn label(class: EventType) -> String {
    class.as_str().replace('_', " ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnrollmentAction {
    One {
        id: i64,
        class: EventType,
    },
    Class(EventType),
    /// Forget learned false-positive suppressions, keeping taught takes.
    Negatives,
    All,
}

/// Editable settings mirrored into the store.
#[derive(Debug, Clone, Default)]
struct SettingsForm {
    server_url: String,
    patient_id: String,
    token: String,
    token_message: String,
    sensitivity: f32,
    pause_on_low_power: bool,
    token_status: String,
    enrollment_message: String,
}

#[derive(Default)]
struct HistorySnapshot {
    generation: usize,
    day: Option<chrono::NaiveDate>,
    refreshed_at: Option<std::time::Instant>,
    today: state::Today,
    histogram: Vec<state::DayCount>,
    recent: Vec<Event>,
    needs_review: Vec<ReviewItem>,
}

pub struct SinusApp {
    store: Store,
    pause: PauseState,
    mode: Mode,
    tab: Tab,
    form: SettingsForm,
    // The tray icon is held for its lifetime; menu events are polled globally.
    #[cfg(not(test))]
    tray: Option<tray_icon::TrayIcon>,
    #[cfg(not(test))]
    tray_state: TrayState,
    device_id: String,
    shared: SharedStatus,
    instance: InstanceGuard,
    pending_enrollment_action: Option<EnrollmentAction>,
    class_statuses: StatusCache,
    history_message: String,
    history_filter: HistoryFilter,
    /// The event last judged from Needs Review. It leaves that list at once, so
    /// this is what its Undo acts on.
    last_reviewed: Option<Event>,
    history: HistorySnapshot,
    window_visible: bool,
    #[cfg(not(test))]
    menu_events: std::sync::mpsc::Receiver<tray_icon::menu::MenuEvent>,
}

impl SinusApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        store: Store,
        shared: SharedStatus,
        instance: InstanceGuard,
    ) -> Self {
        shared.attach_repaint_context(cc.egui_ctx.clone());
        #[cfg(not(test))]
        let menu_events = {
            let (sender, receiver) = std::sync::mpsc::channel();
            let context = cc.egui_ctx.clone();
            tray_icon::menu::MenuEvent::set_event_handler(Some(move |event| {
                let _ = sender.send(event);
                context.request_repaint();
            }));
            receiver
        };
        let sensitivity = settings::sensitivity(&store);
        let server_url = settings::server_url(&store);
        let pause_on_low_power = settings::pause_on_low_power(&store);
        // The form field is a `String` for editing; the typed accessor's
        // `None` (absent/invalid) just becomes an empty field.
        let patient_id = settings::patient_id(&store)
            .map(|id| id.to_string())
            .unwrap_or_default();
        let mode = settings::mode(&store);
        let device_id = settings::ensure_device_id(&store);

        SinusApp {
            store,
            pause: PauseState::Running,
            mode,
            tab: Tab::History,
            form: SettingsForm {
                server_url,
                patient_id,
                token: String::new(),
                token_message: String::new(),
                sensitivity,
                pause_on_low_power,
                token_status: "Token status not checked.".to_string(),
                enrollment_message: String::new(),
            },
            #[cfg(not(test))]
            tray: build_tray().ok(),
            #[cfg(not(test))]
            tray_state: TrayState::Listening,
            device_id,
            shared,
            instance,
            pending_enrollment_action: None,
            class_statuses: StatusCache::default(),
            history_message: String::new(),
            history_filter: HistoryFilter::Recent,
            last_reviewed: None,
            history: HistorySnapshot::default(),
            window_visible: false,
            #[cfg(not(test))]
            menu_events,
        }
    }

    fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
        let _ = settings::set_mode(&self.store, mode);
        self.shared.notify_sync();
    }

    fn show_window(&mut self, ctx: &egui::Context) {
        self.window_visible = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
    }

    fn apply_enrollment_action(&mut self, action: EnrollmentAction) {
        let deletion = match action {
            EnrollmentAction::One { id, .. } => teach::Deletion::One(id),
            EnrollmentAction::Class(class) => teach::Deletion::Class(class),
            EnrollmentAction::Negatives => teach::Deletion::Negatives,
            EnrollmentAction::All => teach::Deletion::All,
        };

        match teach::delete(&self.store, deletion) {
            Ok(deleted) => {
                let noun = match action {
                    EnrollmentAction::Negatives => "false-positive report",
                    _ => "saved take",
                };
                self.form.enrollment_message = format!(
                    "Removed {deleted} {noun}{}. Detection updated immediately.",
                    if deleted == 1 { "" } else { "s" }
                );
                self.shared.reset_teach_feedback();
                self.shared.request_enrollment_reload();
                // The removal has to reach the PHR too, or another machine
                // re-teaches this device on its next pull.
                self.shared.request_sync_now();
            }
            Err(error) => {
                self.form.enrollment_message = format!("Could not update training: {error}");
            }
        }
    }

    /// Save the near-duplicate take the user was asked about, or drop it when
    /// `choice` is `None`.
    fn answer_duplicate(&mut self, pending: &PendingTake, choice: Option<DuplicateChoice>) {
        let Some(choice) = choice else {
            self.shared.reset_teach_feedback();
            self.form.enrollment_message =
                "Discarded the take. Your training is unchanged.".to_string();
            return;
        };
        match teach::resolve_duplicate(&self.store, pending, choice) {
            Ok(result) => {
                self.form.enrollment_message.clear();
                self.shared.reset_teach_feedback();
                self.shared.finish_teach(&result);
                self.shared.request_enrollment_reload();
                self.shared.request_sync_now();
            }
            // The question stays up, so it can be answered again.
            Err(error) => {
                self.form.enrollment_message = format!("Could not update training: {error}");
            }
        }
    }

    /// Confirm that the detector's current label is right. See
    /// `report_false_positive` for why the rules live in `sinus_app::flag`.
    fn confirm(&mut self, event: &Event) {
        let outcome = match sinus_app::flag::confirm_event(&self.store, &event.uuid) {
            Ok(outcome) => outcome,
            Err(error) => {
                self.history_message = format!("Could not confirm the event: {error}");
                return;
            }
        };
        if outcome.classifier_changed {
            self.shared.request_enrollment_reload();
        }
        if outcome.event_changed {
            self.shared.notify_history_changed();
        }
        if outcome.sync_required {
            self.shared.request_sync_now();
        }

        // Same wording as the SwiftUI client's `FeedbackMessageFormatter`.
        let class = label(event.effective_type());
        self.history_message = match (outcome.training_effect, outcome.progress) {
            (sinus_app::flag::TrainingEffect::Applied, Some(progress))
                if progress.positive_examples < progress.activation_threshold =>
            {
                let needed = progress.activation_threshold - progress.positive_examples;
                format!(
                    "Confirmed the {class} — learning from this event: {} of {} examples; \
                     {needed} more needed.",
                    progress.positive_examples, progress.activation_threshold
                )
            }
            (sinus_app::flag::TrainingEffect::Applied, _) => {
                format!("Confirmed the {class} and updated detection immediately.")
            }
            (sinus_app::flag::TrainingEffect::Unavailable, _) => format!(
                "Confirmed the {class}. No local embedding was available, so detection was \
                 not retrained."
            ),
            (sinus_app::flag::TrainingEffect::Unchanged, _) => {
                format!("This {class} was already confirmed; no duplicate training was added.")
            }
            (sinus_app::flag::TrainingEffect::Removed, _) => format!("Confirmed the {class}."),
        };
    }

    /// Report a misdetection. Policy lives in `sinus_app::flag` so every shell
    /// (this one and the SwiftUI client) applies the same rules; this wrapper
    /// only owns the user-facing message and the UI-refresh side effects.
    fn report_false_positive(&mut self, event: &Event) {
        let outcome = match sinus_app::flag::report_false_positive(&self.store, &event.uuid) {
            Ok(outcome) => outcome,
            Err(error) => {
                self.history_message = format!("Could not flag the event: {error}");
                return;
            }
        };
        if outcome.classifier_changed {
            self.shared.request_enrollment_reload();
        }
        if outcome.event_changed {
            self.shared.notify_history_changed();
        }
        if outcome.sync_required {
            self.shared.request_sync_now();
        }

        let class = label(event.event_type);
        self.history_message = match outcome.training_effect {
            sinus_app::flag::TrainingEffect::Applied => format!(
                "Reported the {class}: it no longer counts here or in the PHR, and detection \
                 was updated from this event."
            ),
            sinus_app::flag::TrainingEffect::Unavailable => format!(
                "Reported the {class}: it no longer counts here or in the PHR. No local \
                 embedding was available, so detection was not retrained."
            ),
            sinus_app::flag::TrainingEffect::Unchanged => {
                format!("This {class} was already reported; no duplicate training was added.")
            }
            sinus_app::flag::TrainingEffect::Removed => {
                format!("Reported the {class} and removed its obsolete training.")
            }
        };
    }

    /// Record what a misdetected sound actually was. See `report_false_positive`
    /// for why the rules live in `sinus_app::flag`.
    fn recharacterize(&mut self, event: &Event, corrected: EventType) {
        // `flag::recharacterize` treats this as an undo; take the same branch
        // here so the undo message is written in exactly one place.
        if corrected == event.event_type {
            self.clear_flag(event);
            return;
        }
        let outcome = match sinus_app::flag::recharacterize(&self.store, &event.uuid, corrected) {
            Ok(outcome) => outcome,
            Err(error) => {
                self.history_message = format!("Could not update the event: {error}");
                return;
            }
        };
        if outcome.classifier_changed {
            self.shared.request_enrollment_reload();
        }
        if outcome.event_changed {
            self.shared.notify_history_changed();
        }
        if outcome.sync_required {
            self.shared.request_sync_now();
        }

        let now = label(corrected);
        self.history_message = match (outcome.training_effect, outcome.progress) {
            (sinus_app::flag::TrainingEffect::Applied, Some(progress))
                if progress.positive_examples < progress.activation_threshold =>
            {
                let needed = progress.activation_threshold - progress.positive_examples;
                format!(
                    "Corrected to {now} and learned from this event — {} of {} examples; \
                     {needed} more needed.",
                    progress.positive_examples, progress.activation_threshold
                )
            }
            (sinus_app::flag::TrainingEffect::Applied, _) => {
                format!("Corrected to {now} and updated detection immediately.")
            }
            (sinus_app::flag::TrainingEffect::Unavailable, _) => format!(
                "Corrected to {now}, but this event no longer has a local embedding, so \
                 detection was not retrained."
            ),
            (sinus_app::flag::TrainingEffect::Unchanged, _) => {
                format!(
                    "This event was already corrected to {now}; no duplicate training was added."
                )
            }
            (sinus_app::flag::TrainingEffect::Removed, _) => {
                format!("Corrected to {now} and removed obsolete training.")
            }
        };
    }

    /// Undo a false-positive report or a correction. See
    /// `report_false_positive` for why the rules live in `sinus_app::flag`.
    fn clear_flag(&mut self, event: &Event) {
        let outcome = match sinus_app::flag::clear_flag(&self.store, &event.uuid) {
            Ok(outcome) => outcome,
            Err(error) => {
                self.history_message = format!("Could not restore the event: {error}");
                return;
            }
        };
        if outcome.classifier_changed {
            self.shared.request_enrollment_reload();
        }
        if outcome.event_changed {
            self.shared.notify_history_changed();
        }
        if outcome.sync_required {
            self.shared.request_sync_now();
        }
        self.history_message = if outcome.event_removed {
            "Removed the sound you reported, and the training derived from it.".to_string()
        } else if outcome.event_changed {
            "Restored the original event and removed the training derived from this feedback."
                .to_string()
        } else {
            "This event had no feedback to undo; detection was unchanged.".to_string()
        };
    }

    #[cfg(not(test))]
    fn handle_menu_events(&mut self, ctx: &egui::Context) {
        while let Ok(event) = self.menu_events.try_recv() {
            let id = event.id.as_ref();
            let now = Utc::now();
            match id {
                ids::PAUSE_15 => {
                    let until = now + chrono::Duration::minutes(15);
                    self.pause = PauseState::PausedUntil(until);
                    self.shared.pause_until(until);
                }
                ids::PAUSE_60 => {
                    let until = now + chrono::Duration::minutes(60);
                    self.pause = PauseState::PausedUntil(until);
                    self.shared.pause_until(until);
                }
                ids::PAUSE_INDEF => {
                    self.pause = PauseState::PausedIndefinite;
                    self.shared.pause_indefinitely();
                }
                ids::RESUME => {
                    self.pause = PauseState::Running;
                    self.shared.resume_capture();
                }
                ids::MODE_AUTO => self.set_mode(Mode::AutoBatch),
                ids::MODE_OFFLINE_FIRST => self.set_mode(Mode::OfflineFirst),
                ids::MODE_OFFLINE_STRICT => self.set_mode(Mode::OfflineStrict),
                ids::SYNC_NOW => self.shared.request_sync_now(),
                ids::OPEN_HISTORY => {
                    self.tab = Tab::History;
                    self.show_window(ctx);
                }
                ids::OPEN_SETTINGS => {
                    self.tab = Tab::Settings;
                    self.show_window(ctx);
                }
                ids::QUIT => {
                    // Signal the sync thread to attempt a final flush (auto-batch
                    // flushes on quit, SPEC §4.3) before the window closes.
                    self.shared.set_quitting(true);
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                _ => {}
            }
        }
    }

    #[cfg(test)]
    fn handle_menu_events(&mut self, _ctx: &egui::Context) {}

    fn current_tray_state(&mut self) -> TrayState {
        let now = Utc::now();
        self.pause = self.pause.normalized(now);
        tray_state(self.mode, self.pause.is_paused(now), &self.shared)
    }

    #[cfg(not(test))]
    fn update_tray_status(&mut self) {
        let state = self.current_tray_state();
        if state == self.tray_state {
            return;
        }
        if let Some(tray) = &self.tray {
            let _ = tray.set_icon(Some(status_icon(state.color())));
            let _ = tray.set_tooltip(Some(state.tooltip()));
        }
        self.tray_state = state;
    }

    #[cfg(test)]
    fn update_tray_status(&mut self) {}

    fn refresh_history_if_needed(&mut self, now: chrono::DateTime<Utc>) {
        let generation = self.shared.history_generation();
        // Bucket by the *local* day, and invalidate on the local rollover: a UTC
        // day boundary would move an evening cough onto tomorrow's bar for every
        // user west of Greenwich, and disagree with the Apple clients reading the
        // same database.
        let offset = local_offset_minutes();
        let day = now
            .with_timezone(&chrono::FixedOffset::east_opt(offset * 60).expect("valid offset"))
            .date_naive();
        let stale = self
            .history
            .refreshed_at
            .is_none_or(|at| at.elapsed() >= std::time::Duration::from_secs(60));
        if self.history.generation == generation && self.history.day == Some(day) && !stale {
            return;
        }

        self.history.today = state::today_summary(&self.store, &self.shared.coverage, now, offset)
            .unwrap_or_default();
        self.history.histogram = state::daily_histogram_at_offset(&self.store, 7, now, offset);
        self.history.recent = self
            .store
            .recent_events(now - chrono::Duration::days(7), now)
            .unwrap_or_default();
        self.history.needs_review = review::needs_review(&self.store, now).unwrap_or_default();
        self.history.generation = generation;
        self.history.day = Some(day);
        self.history.refreshed_at = Some(std::time::Instant::now());
    }

    fn draw_history(&mut self, ui: &mut egui::Ui) {
        let now = Utc::now();
        self.refresh_history_if_needed(now);
        let today = &self.history.today.counts;

        ui.heading("Today");
        ui.horizontal_wrapped(|ui| {
            let dark = ui.visuals().dark_mode;
            for et in EventType::ALL {
                let n = today.get(&et).copied().unwrap_or(0);
                if n > 0 {
                    // The colored square ties the count to its series in the
                    // chart below; the text itself stays in normal ink.
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("■").color(class_color(et, dark)));
                        ui.label(format!("{}: {n}", et.as_str().replace('_', " ")));
                    });
                    ui.separator();
                }
            }
            if today.values().all(|&n| n == 0) {
                ui.label("no events yet today");
            }
        });
        let hours = self.history.today.monitored_hours;
        if hours == 0.0 {
            ui.label("No monitoring time recorded today");
        } else if hours < 0.1 {
            ui.label(format!(
                "Monitored for {:.0} seconds today. Score available after 6 minutes.",
                (hours * 3600.0).max(1.0)
            ));
        } else {
            ui.label(format!(
                "congestion score: {:.2} / monitored hour ({hours:.1} hours monitored)",
                self.history.today.score
            ));
        }

        ui.separator();
        ui.heading("Last 7 days");
        let hist = &self.history.histogram;
        let dark = ui.visuals().dark_mode;
        let surface = ui.visuals().panel_fill;

        // One stacked series per class that occurred this week, in fixed class
        // order with class-bound colors — a week without sneezes must not
        // recolor the remaining series.
        let mut charts: Vec<BarChart> = Vec::new();
        for class in EventType::ALL {
            let counts: Vec<i64> = hist
                .iter()
                .map(|day| day.counts.get(&class).copied().unwrap_or(0))
                .collect();
            if counts.iter().all(|&count| count == 0) {
                continue;
            }
            let color = class_color(class, dark);
            let bars: Vec<Bar> = counts
                .iter()
                .enumerate()
                .map(|(i, &count)| {
                    let bar = Bar::new(i as f64, count as f64).width(0.72).fill(color);
                    // A surface-colored hairline separates stacked segments;
                    // zero-height bars get none so empty days stay blank.
                    if count > 0 {
                        bar.stroke(egui::Stroke::new(1.5_f32, surface))
                    } else {
                        bar
                    }
                })
                .collect();
            let label = class.as_str().replace('_', " ");
            let dates: Vec<String> = hist
                .iter()
                .map(|day| day.date.format("%b %-d").to_string())
                .collect();
            let mut chart = BarChart::new(bars)
                .name(&label)
                .color(color)
                .element_formatter(Box::new(move |bar, _| {
                    let date = dates
                        .get(bar.argument.round() as usize)
                        .cloned()
                        .unwrap_or_default();
                    format!("{label}: {} — {date}", bar.value.round() as i64)
                }));
            let stacked_below: Vec<&BarChart> = charts.iter().collect();
            chart = chart.stack_on(&stacked_below);
            charts.push(chart);
        }

        if charts.is_empty() {
            ui.label("no events in the last 7 days");
        } else {
            let day_labels: Vec<String> = hist
                .iter()
                .map(|day| day.date.format("%a").to_string())
                .collect();
            Plot::new("trend_7d")
                .legend(Legend::default())
                .height(180.0)
                // A fixed 7-day window has nothing to pan or zoom; leaving the
                // defaults on makes the chart eat window-scroll gestures.
                .allow_drag(false)
                .allow_zoom(false)
                .allow_scroll(false)
                .allow_boxed_zoom(false)
                .allow_double_click_reset(false)
                .include_y(0.0)
                .x_axis_formatter(move |mark, _range| {
                    let index = mark.value;
                    if index.fract().abs() < f64::EPSILON && index >= 0.0 {
                        day_labels.get(index as usize).cloned().unwrap_or_default()
                    } else {
                        String::new()
                    }
                })
                // Event counts are integers; suppress fractional gridline labels.
                .y_axis_formatter(|mark, _range| {
                    if mark.value.fract().abs() < f64::EPSILON && mark.value >= 0.0 {
                        format!("{}", mark.value as i64)
                    } else {
                        String::new()
                    }
                })
                .show(ui, |plot_ui| {
                    for chart in charts {
                        plot_ui.bar_chart(chart);
                    }
                });
        }

        ui.separator();
        ui.heading("Recent events");

        // The gate can be open for a second or two before a classification
        // lands. Say so, rather than looking idle while the app is working.
        if self.shared.calibrating() {
            ui.colored_label(egui::Color32::YELLOW, "⏳ Calibrating room…");
        } else if self.shared.analyzing() {
            let heard = self
                .shared
                .last_heard()
                .map(|t| {
                    t.with_timezone(&chrono::Local)
                        .format("%H:%M:%S")
                        .to_string()
                })
                .unwrap_or_else(|| "now".to_string());
            ui.colored_label(
                egui::Color32::LIGHT_BLUE,
                format!("🔊 heard something at {heard} — classifying…"),
            );
        }

        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.history_filter, HistoryFilter::Recent, "Recent");
            ui.selectable_value(
                &mut self.history_filter,
                HistoryFilter::NeedsReview,
                format!("Needs review ({})", self.history.needs_review.len()),
            )
            .on_hover_text("The past week's least certain detections, most uncertain first");
        });
        let reviewing = self.history_filter == HistoryFilter::NeedsReview;

        // Flagged events stay in the recent list (struck through, with an undo)
        // even though they are excluded from every count above. Events that need
        // review have no feedback yet, so any feedback takes them off that list.
        let events: Vec<(&Event, Option<String>)> = if reviewing {
            let items = self.history.needs_review.iter();
            items
                .map(|item| (&item.stored.event, Some(item.explanation())))
                .collect()
        } else {
            let recent = self.history.recent.iter().take(200);
            recent.map(|event| (event, None)).collect()
        };
        if reviewing && events.is_empty() {
            ui.label("nothing to review");
        }
        let mut action: Option<HistoryAction> = None;
        egui::ScrollArea::vertical()
            .max_height(220.0)
            .show(ui, |ui| {
                for (e, explanation) in events {
                    let flagged = e.false_positive_at.is_some();
                    let corrected = e.corrected_to.is_some();
                    ui.horizontal(|ui| {
                        if reviewing
                            && ui
                                .button("✔")
                                .on_hover_text(
                                    "Confirm: this label is right. Teaches the detector \
                                     from this event",
                                )
                                .clicked()
                        {
                            action = Some(HistoryAction::Confirm(e.clone()));
                        }
                        // Both a report and a correction are undoable — a
                        // correction is just as much a user judgement that can
                        // be wrong.
                        if flagged || corrected {
                            let hint = if flagged {
                                "Undo: count this event again, here and in the PHR"
                            } else {
                                "Undo the correction, here and in the PHR"
                            };
                            if ui.button("↺").on_hover_text(hint).clicked() {
                                action = Some(HistoryAction::Restore(e.clone()));
                            }
                        }
                        if !flagged
                            && ui
                                .button("✕")
                                .on_hover_text(
                                    "Report false positive: stops this counting (here and in \
                                 the PHR) and teaches the detector not to label that sound \
                                 this way",
                                )
                                .clicked()
                        {
                            action = Some(HistoryAction::Report(e.clone()));
                        }

                        let shown = e.effective_type();
                        let mut text = format!(
                            "{}  {}",
                            e.occurred_at.format("%m-%d %H:%M:%S"),
                            label(shown),
                        );
                        if let Some(original) = e.corrected_to.map(|_| e.event_type) {
                            text.push_str(&format!(" (was {})", label(original)));
                        }
                        text.push_str(&format!("  conf {:.2}  x{}", e.confidence, e.burst_count));
                        if let Some(loudness) = loudness_label(e.peak_dbfs, e.peak_snr_db()) {
                            text.push_str(&format!("  {loudness}"));
                        }
                        if let Some(explanation) = explanation {
                            text.push_str(&format!("  {explanation}"));
                        }

                        let mut rich = egui::RichText::new(text);
                        if flagged {
                            rich = rich.strikethrough().weak();
                        }
                        ui.label(rich);

                        // Recharacterize: say what the sound actually was.
                        if !flagged {
                            egui::ComboBox::from_id_salt(("recharacterize", &e.uuid))
                                .selected_text("…")
                                .width(30.0)
                                .show_ui(ui, |ui| {
                                    ui.label("Actually this was:");
                                    for class in EventType::ALL {
                                        if class == shown {
                                            continue;
                                        }
                                        if ui.selectable_label(false, label(class)).clicked() {
                                            action = Some(HistoryAction::Recharacterize(
                                                e.clone(),
                                                class,
                                            ));
                                        }
                                    }
                                })
                                .response
                                .on_hover_text("Recharacterize: record what this sound really was");
                        }
                    });
                }
            });

        if let Some(action) = &action {
            self.last_reviewed = match action {
                HistoryAction::Confirm(event)
                | HistoryAction::Report(event)
                | HistoryAction::Recharacterize(event, _)
                    if reviewing =>
                {
                    Some(event.clone())
                }
                _ => None,
            };
        }
        match action {
            Some(HistoryAction::Confirm(event)) => self.confirm(&event),
            Some(HistoryAction::Report(event)) => self.report_false_positive(&event),
            Some(HistoryAction::Recharacterize(event, class)) => self.recharacterize(&event, class),
            Some(HistoryAction::Restore(event)) => self.clear_flag(&event),
            None => {}
        }
        if !self.history_message.is_empty() {
            let mut undo = false;
            ui.horizontal(|ui| {
                ui.label(&self.history_message);
                undo = reviewing
                    && self.last_reviewed.is_some()
                    && ui
                        .button("↺ Undo")
                        .on_hover_text("Undo, and put the event back on this list")
                        .clicked();
            });
            if undo {
                if let Some(event) = self.last_reviewed.take() {
                    self.clear_flag(&event);
                }
            }
        }
    }

    fn draw_settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("PHR connection");
        ui.horizontal(|ui| {
            ui.label("Server URL");
            if ui
                .text_edit_singleline(&mut self.form.server_url)
                .lost_focus()
            {
                let _ = settings::set_server_url(&self.store, &self.form.server_url);
                self.shared.notify_sync();
            }
        });
        ui.horizontal(|ui| {
            ui.label("Patient id");
            if ui
                .add(egui::TextEdit::singleline(&mut self.form.patient_id).desired_width(80.0))
                .on_hover_text("The PHR patient these events belong to")
                .lost_focus()
            {
                let trimmed = self.form.patient_id.trim().to_string();
                let parsed = trimmed.parse::<i64>().ok().filter(|id| *id > 0);
                if trimmed.is_empty() || parsed.is_some() {
                    self.form.patient_id = trimmed;
                    let _ = settings::set_patient_id(&self.store, parsed);
                    self.shared.notify_sync();
                    self.form.token_message.clear();
                } else {
                    self.form.token_message =
                        "Patient id must be a number — nothing will sync until it is.".to_string();
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("API token");
            ui.add(egui::TextEdit::singleline(&mut self.form.token).password(true));
            if ui.button("Save token").clicked() {
                self.form.token_message = match save_api_token(self.form.token.trim()) {
                    Ok(()) => {
                        self.form.token_status = "Token stored in the OS keychain.".to_string();
                        "Saved in the OS keychain.".to_string()
                    }
                    Err(error) => format!("Could not save token: {error}"),
                };
                self.form.token.clear();
            }
            if ui
                .button("Check token")
                .on_hover_text("Checks only whether a token exists; never displays it")
                .clicked()
            {
                self.form.token_status = match api_token_status() {
                    Ok(true) => "Token stored in the OS keychain.".to_string(),
                    Ok(false) => "No API token is stored.".to_string(),
                    Err(error) => format!("Could not check token: {error}"),
                };
            }
        });
        ui.label(&self.form.token_status);
        if !self.form.token_message.is_empty() {
            ui.label(&self.form.token_message);
        }

        ui.separator();
        ui.heading("Detection");
        let slider = ui
            .add(egui::Slider::new(&mut self.form.sensitivity, 0.0..=1.0).text("sensitivity"))
            .on_hover_text("Shared with your other machines through the PHR");
        if slider.changed() {
            let _ = settings::set_sensitivity(&self.store, self.form.sensitivity);
            // Apply it to the running detector: without this the slider would
            // only take effect on the next launch.
            self.shared.request_settings_reload();
        }
        if slider.drag_stopped() || slider.lost_focus() {
            // Only once the drag settles — syncing on every tick would push a
            // document per frame.
            self.shared.request_sync_now();
        }
        if ui
            .checkbox(
                &mut self.form.pause_on_low_power,
                "Pause microphone while OS low-power mode is active",
            )
            .on_hover_text("Releases the microphone and resumes automatically")
            .changed()
        {
            let _ = settings::set_pause_on_low_power(&self.store, self.form.pause_on_low_power);
            self.shared.request_settings_reload();
        }
        ui.label(
            "Sensitivity and quiet hours sync with the PHR, so they follow you between \
             machines. Server URL, patient id and sync mode stay on this device.",
        );

        ui.separator();
        ui.heading("Mode");
        let mut mode = self.mode;
        ui.radio_value(&mut mode, Mode::AutoBatch, "Auto-batch");
        ui.radio_value(&mut mode, Mode::OfflineFirst, "Offline-first");
        ui.radio_value(
            &mut mode,
            Mode::OfflineStrict,
            "Offline-strict (never uploads)",
        );
        if mode != self.mode {
            self.set_mode(mode);
        }

        ui.separator();
        ui.heading("Teach mode");
        ui.label("Teach your own sounds. Raw audio is discarded; only an embedding is saved — and synced to the PHR, if connected, so other machines inherit your training.");
        ui.label("Record one clear sound after the short get-ready countdown. Add 3–5 varied takes per class; nearly identical takes count as one.");

        let feedback = self.shared.teach_feedback();
        let busy = matches!(feedback.state, TeachState::Armed | TeachState::Recording);
        let model_ready = self.shared.model() == ModelStatus::Onnx;
        let enrollments = self.store.enrollment_summaries().unwrap_or_default();
        let statuses = self
            .class_statuses
            .get(&self.store)
            .cloned()
            .unwrap_or_default();
        let status_of = |class| {
            statuses
                .get(&class)
                .copied()
                .unwrap_or(ClassStatus::Untrained)
        };

        egui::ScrollArea::vertical()
            .id_salt("teach_classes")
            .max_height(360.0)
            .show(ui, |ui| {
                for class in EventType::ALL {
                    let class_examples = teach::positive_takes(&enrollments, class);
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            ui.strong(class.as_str().replace('_', " "));
                            ui.label(enrollment_status(status_of(class), class_examples.len()));
                            if ui
                                .add_enabled(model_ready && !busy, egui::Button::new("Record take"))
                                .clicked()
                            {
                                self.form.enrollment_message.clear();
                                self.shared.request_teach(class);
                            }
                            if ui
                                .add_enabled(
                                    !busy && !class_examples.is_empty(),
                                    egui::Button::new("Reset class"),
                                )
                                .clicked()
                            {
                                self.pending_enrollment_action =
                                    Some(EnrollmentAction::Class(class));
                            }
                        });

                        for (index, stored) in class_examples.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!(
                                    "Take {} • {}",
                                    index + 1,
                                    format_enrollment_time(&stored.created_at)
                                ));
                                match (stored.similarity, stored.separation) {
                                    (Some(similarity), Some(separation)) => {
                                        ui.label(format!(
                                            "repeat {similarity:.2} • separation {separation:+.2}"
                                        ));
                                    }
                                    _ => {
                                        ui.label("baseline take");
                                    }
                                }
                                if let Some(loudness) =
                                    loudness_label(stored.peak_dbfs, stored.peak_snr_db)
                                {
                                    ui.weak(loudness);
                                }
                                if ui.add_enabled(!busy, egui::Button::new("Remove")).clicked() {
                                    self.pending_enrollment_action = Some(EnrollmentAction::One {
                                        id: stored.id,
                                        class,
                                    });
                                }
                            });
                        }
                    });
                }
            });

        let negative_count = enrollments
            .iter()
            .filter(|stored| stored.is_negative)
            .count();
        if negative_count > 0 {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "{negative_count} reported false positive{} teaching the detector what to ignore.",
                    if negative_count == 1 { " is" } else { "s are" }
                ));
                if ui
                    .add_enabled(!busy, egui::Button::new("Forget reports"))
                    .clicked()
                {
                    self.pending_enrollment_action = Some(EnrollmentAction::Negatives);
                }
            });
        }

        if ui
            .add_enabled(
                !busy && !enrollments.is_empty(),
                egui::Button::new("Reset all training"),
            )
            .clicked()
        {
            self.pending_enrollment_action = Some(EnrollmentAction::All);
        }

        if let Some(action) = self.pending_enrollment_action {
            let mut confirm = false;
            let mut cancel = false;
            ui.group(|ui| {
                ui.colored_label(egui::Color32::YELLOW, enrollment_confirmation(action));
                ui.label("Only local embeddings and their metadata will be removed; event history is unchanged.");
                ui.horizontal(|ui| {
                    confirm = ui.button("Confirm removal").clicked();
                    cancel = ui.button("Cancel").clicked();
                });
            });
            if confirm {
                self.apply_enrollment_action(action);
                self.pending_enrollment_action = None;
            } else if cancel {
                self.pending_enrollment_action = None;
            }
        }

        if !self.form.enrollment_message.is_empty() {
            ui.label(&self.form.enrollment_message);
        }

        if !model_ready {
            ui.colored_label(
                egui::Color32::YELLOW,
                "Teach mode needs the YAMNet model; restart after fixing a ‘model missing’ status.",
            );
        }
        match (feedback.state, feedback.class) {
            (TeachState::Armed, Some(class)) => {
                ui.label(format!(
                    "Get ready — {} recording starts in about one second…",
                    class.as_str()
                ));
            }
            (TeachState::Recording, Some(class)) => {
                ui.colored_label(
                    egui::Color32::LIGHT_GREEN,
                    format!("Recording {} now — make the sound once.", class.as_str()),
                );
            }
            (TeachState::Saved, Some(class)) if feedback.similarity < 0.0 => {
                ui.label(format!(
                    "Saved the first {} sample. Add at least two more for validation.",
                    class.as_str()
                ));
            }
            (TeachState::Saved, Some(class)) => {
                // The badge's own rule, so this line cannot contradict it.
                let verdict = if status_of(class) == ClassStatus::Ready {
                    "good"
                } else {
                    "keep adding varied samples"
                };
                ui.label(format!(
                    "Saved {} sample #{} — repeat similarity {:.2}, class separation {:+.2}: {}.",
                    class.as_str(),
                    feedback.examples,
                    feedback.similarity,
                    feedback.separation,
                    verdict
                ));
            }
            (TeachState::Failed, Some(class)) => {
                ui.colored_label(
                    egui::Color32::RED,
                    format!(
                        "Could not save the {} sample; try again in a quieter moment.",
                        class.as_str()
                    ),
                );
            }
            _ => {}
        }
        if let (TeachState::Saved, Some(note)) = (feedback.state, feedback.note) {
            ui.label(note.text());
        }
        if let Some(pending) = self.shared.pending_duplicate() {
            let mut answer = None;
            ui.group(|ui| {
                ui.colored_label(egui::Color32::YELLOW, pending.question());
                ui.label(format!(
                    "Earlier take: {}",
                    format_enrollment_time(&pending.duplicate_created_at)
                ));
                ui.horizontal(|ui| {
                    if ui.button("Keep both").clicked() {
                        answer = Some(Some(DuplicateChoice::KeepBoth));
                    }
                    if ui.button("Replace earlier take").clicked() {
                        answer = Some(Some(DuplicateChoice::Replace));
                    }
                    if ui.button("Discard this take").clicked() {
                        answer = Some(None);
                    }
                });
            });
            if let Some(choice) = answer {
                self.answer_duplicate(&pending, choice);
            }
        }

        ui.separator();
        ui.label(
            "Menu-bar status: 🟢 listening • ⏳ calibrating room • ⏸ paused • ⚠ model unavailable • 📴 offline-strict.",
        );
        ui.label("macOS: Sinus Sentinel stays in the menu bar without a Dock icon. Closing this window hides it; use the menu-bar icon to reopen or quit.");
        ui.label(format!("device id: {}", self.device_id));
        ui.label(
            "Privacy: never audio. Event metadata is stored and synced; the embeddings \
             of Teach-mode takes and of events you gave feedback on sync too when a PHR \
             is connected, so your training follows you between machines. Embeddings are opaque vectors — audio cannot be \
             reconstructed from them.",
        );
    }
}

/// Fixed per-class chart colors. Bound to the class, never the visible-series
/// index, so a week without some class never repaints the others. Slots follow
/// the classes' declaration order; both mode variants were validated (CVD
/// adjacent-pair separation, normal-vision floor, chroma/lightness bands)
/// against the actual egui panel surfaces — light #f8f8f8, dark #1b1b1b.
fn class_color(class: EventType, dark: bool) -> egui::Color32 {
    match (class, dark) {
        (EventType::Cough, false) => egui::Color32::from_rgb(0x2a, 0x78, 0xd6),
        (EventType::Cough, true) => egui::Color32::from_rgb(0x39, 0x87, 0xe5),
        (EventType::ThroatClearing, _) => egui::Color32::from_rgb(0x00, 0x83, 0x00),
        (EventType::Sniffle, false) => egui::Color32::from_rgb(0xe8, 0x7b, 0xa4),
        (EventType::Sniffle, true) => egui::Color32::from_rgb(0xd5, 0x51, 0x81),
        (EventType::Sneeze, false) => egui::Color32::from_rgb(0xed, 0xa1, 0x00),
        (EventType::Sneeze, true) => egui::Color32::from_rgb(0xc9, 0x85, 0x00),
        (EventType::NoseBlow, false) => egui::Color32::from_rgb(0x1b, 0xaf, 0x7a),
        (EventType::NoseBlow, true) => egui::Color32::from_rgb(0x19, 0x9e, 0x70),
        (EventType::Hawk, false) => egui::Color32::from_rgb(0xeb, 0x68, 0x34),
        (EventType::Hawk, true) => egui::Color32::from_rgb(0xd9, 0x59, 0x26),
        (EventType::SnortSuck, false) => egui::Color32::from_rgb(0x4a, 0x3a, 0xa7),
        (EventType::SnortSuck, true) => egui::Color32::from_rgb(0x90, 0x85, 0xe9),
    }
}

/// Renders a class's `ClassStatus` — decided in `sinus_app` so the SwiftUI
/// client's badge and this one cannot disagree about what "ready" means.
fn enrollment_status(status: ClassStatus, count: usize) -> String {
    match status {
        ClassStatus::Untrained => "not trained".to_string(),
        // Enough takes by number but not by variety needs saying, or the badge
        // looks wrong next to the list.
        ClassStatus::Inactive { needed } if count >= teach::MIN_TAKES => {
            format!("inactive • {count} takes, some nearly identical • needs {needed} more varied")
        }
        ClassStatus::Inactive { needed } => format!("inactive • needs {needed} more"),
        ClassStatus::Ready => format!("ready • {count} takes"),
        ClassStatus::Active => format!("active • {count} takes • add varied takes"),
    }
}

fn format_enrollment_time(created_at: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(created_at)
        .map(|time| {
            time.with_timezone(&chrono::Local)
                .format("%b %-d, %-I:%M %p")
                .to_string()
        })
        .unwrap_or_else(|_| "saved previously".to_string())
}

fn enrollment_confirmation(action: EnrollmentAction) -> String {
    match action {
        EnrollmentAction::One { class, .. } => {
            format!("Remove this {} take?", class.as_str().replace('_', " "))
        }
        EnrollmentAction::Class(class) => {
            format!("Reset every {} take?", class.as_str().replace('_', " "))
        }
        EnrollmentAction::Negatives => {
            "Forget every reported false positive? Previously suppressed sounds may be \
             detected again."
                .to_string()
        }
        EnrollmentAction::All => "Reset every saved Teach-mode take?".to_string(),
    }
}

#[cfg(feature = "keyring")]
fn save_api_token(token: &str) -> Result<(), String> {
    use sinus_core::token::{KeyringTokenStore, TokenStore};

    if token.is_empty() {
        return Err("token is empty".to_string());
    }
    KeyringTokenStore::new("SinusSentinel", "phr-api-token")
        .set_token(token)
        .map_err(|error| error.to_string())
}

#[cfg(feature = "keyring")]
fn api_token_status() -> Result<bool, String> {
    use sinus_core::token::{KeyringTokenStore, TokenStore};

    KeyringTokenStore::new("SinusSentinel", "phr-api-token")
        .get_token()
        .map(|token| token.is_some())
        .map_err(|error| error.to_string())
}

#[cfg(not(feature = "keyring"))]
fn save_api_token(_token: &str) -> Result<(), String> {
    Err("this build has no OS keychain support".to_string())
}

#[cfg(not(feature = "keyring"))]
fn api_token_status() -> Result<bool, String> {
    Err("this build has no OS keychain support".to_string())
}

impl eframe::App for SinusApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_menu_events(ctx);

        if self.instance.take_activation_request() {
            self.tab = Tab::History;
            self.show_window(ctx);
        }
        self.update_tray_status();

        // Closing the accessory window hides it but leaves monitoring and the
        // menu-bar item alive. Only the explicit Quit menu action exits.
        if ctx.input(|input| input.viewport().close_requested()) && !self.shared.quitting() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            self.window_visible = false;
        }

        // The tray and workers are event-driven. While hidden, avoid constructing
        // panels/charts or touching SQLite; this slow tick only preserves the
        // file-based second-instance activation fallback.
        if !self.window_visible {
            ctx.request_repaint_after(std::time::Duration::from_secs(5));
            return;
        }

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                let tray_state = self.current_tray_state();
                ui.label(tray_state.glyph());
                if tray_state == TrayState::Calibrating {
                    ui.label("Calibrating room…");
                }
                ui.selectable_value(&mut self.tab, Tab::History, "History");
                ui.selectable_value(&mut self.tab, Tab::Settings, "Settings");
                ui.separator();
                ui.label(format!("mode: {}", self.mode.as_str()));
                ui.separator();
                ui.label(format!("model: {}", self.shared.model().label()));
                ui.separator();
                ui.label(format!(
                    "sync: {} ({} pending)",
                    self.shared.sync().label(),
                    self.shared.pending()
                ));
                if ui
                    .button("Sync now")
                    .on_hover_text("flush pending events to the PHR now")
                    .clicked()
                {
                    self.shared.request_sync_now();
                }
                if self.shared.quiet() {
                    ui.separator();
                    ui.label("🌙 quiet hours");
                }
                if self.shared.low_power() {
                    ui.separator();
                    ui.label("🔋 low-power pause");
                }
                if let Some(rem) = self.pause.remaining(Utc::now()) {
                    ui.separator();
                    ui.label(format!("paused {}m", rem.num_minutes() + 1));
                }
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| match self.tab {
            Tab::History => self.draw_history(ui),
            Tab::Settings => {
                egui::ScrollArea::vertical()
                    .id_salt("settings_page")
                    .show(ui, |ui| self.draw_settings(ui));
            }
        });

        // Data changes request repaint through SharedStatus. A minute tick keeps
        // the monitored-hours label/date boundary fresh without a render loop;
        // timed pause expiry gets one precise wake at its deadline.
        let mut next = std::time::Duration::from_secs(60);
        if let Some(remaining) = self.pause.remaining(Utc::now()) {
            if let Ok(remaining) = remaining.to_std() {
                next = next.min(remaining);
            }
        }
        ctx.request_repaint_after(next.max(std::time::Duration::from_millis(1)));
    }
}

/// Ensure a stable per-install device id exists in settings.
/// Build the tray icon + menu (SPEC §6). Not exercised in tests.
#[cfg(not(test))]
fn build_tray() -> Result<tray_icon::TrayIcon, Box<dyn std::error::Error>> {
    use tray_icon::menu::{Menu, MenuItem, PredefinedMenuItem};
    use tray_icon::TrayIconBuilder;

    let menu = Menu::new();
    let pause15 = MenuItem::with_id(ids::PAUSE_15, "Pause 15 min", true, None);
    let pause60 = MenuItem::with_id(ids::PAUSE_60, "Pause 1 hour", true, None);
    let pause_indef = MenuItem::with_id(ids::PAUSE_INDEF, "Pause until resumed", true, None);
    let resume = MenuItem::with_id(ids::RESUME, "Resume", true, None);
    let mode_auto = MenuItem::with_id(ids::MODE_AUTO, "Mode: Auto-batch", true, None);
    let mode_of = MenuItem::with_id(ids::MODE_OFFLINE_FIRST, "Mode: Offline-first", true, None);
    let mode_os = MenuItem::with_id(ids::MODE_OFFLINE_STRICT, "Mode: Offline-strict", true, None);
    let sync_now = MenuItem::with_id(ids::SYNC_NOW, "Sync now", true, None);
    let history = MenuItem::with_id(ids::OPEN_HISTORY, "Open History", true, None);
    let settings = MenuItem::with_id(ids::OPEN_SETTINGS, "Settings", true, None);
    let quit = MenuItem::with_id(ids::QUIT, "Quit", true, None);

    menu.append_items(&[
        &pause15,
        &pause60,
        &pause_indef,
        &resume,
        &PredefinedMenuItem::separator(),
        &mode_auto,
        &mode_of,
        &mode_os,
        &PredefinedMenuItem::separator(),
        &sync_now,
        &history,
        &settings,
        &PredefinedMenuItem::separator(),
        &quit,
    ])?;

    let icon = status_icon([0x2e, 0xa0, 0x43]); // listening green
    let tray = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip("Sinus Sentinel")
        .with_icon(icon)
        .build()?;
    Ok(tray)
}

/// A simple filled-circle status icon in the given RGB color.
#[cfg(not(test))]
fn status_icon(rgb: [u8; 3]) -> tray_icon::Icon {
    let size = 32usize;
    let r = size as f32 / 2.0;
    let mut rgba = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 + 0.5 - r;
            let dy = y as f32 + 0.5 - r;
            let inside = dx * dx + dy * dy <= (r - 1.0) * (r - 1.0);
            let i = (y * size + x) * 4;
            if inside {
                rgba[i] = rgb[0];
                rgba[i + 1] = rgb[1];
                rgba[i + 2] = rgb[2];
                rgba[i + 3] = 0xff;
            }
        }
    }
    tray_icon::Icon::from_rgba(rgba, size as u32, size as u32).expect("valid rgba icon")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrating_is_shown_while_otherwise_listening() {
        let shared = SharedStatus::default();
        shared.set_calibrating(true);
        assert_eq!(
            tray_state(Mode::AutoBatch, false, &shared),
            TrayState::Calibrating
        );
        shared.set_calibrating(false);
        assert_eq!(
            tray_state(Mode::AutoBatch, false, &shared),
            TrayState::Listening
        );
    }

    #[test]
    fn calibration_never_masks_a_higher_priority_state() {
        // The blind interval matters only if the app would otherwise look
        // active; offline, paused, and a missing model all already say the app
        // is not listening normally, so they keep precedence.
        let shared = SharedStatus::default();
        shared.set_calibrating(true);
        assert_eq!(
            tray_state(Mode::OfflineStrict, false, &shared),
            TrayState::Offline
        );
        assert_eq!(
            tray_state(Mode::AutoBatch, true, &shared),
            TrayState::Paused
        );
        shared.set_low_power(true);
        assert_eq!(
            tray_state(Mode::AutoBatch, false, &shared),
            TrayState::Paused
        );
        shared.set_low_power(false);
        shared.set_model(ModelStatus::Missing);
        assert_eq!(
            tray_state(Mode::AutoBatch, false, &shared),
            TrayState::Warning
        );
    }
}
