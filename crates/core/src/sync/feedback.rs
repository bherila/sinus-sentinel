//! Event feedback, one canonical document per event (SPEC §7).
//!
//! The PHR decides which of two devices' answers stands and returns that document
//! whether or not it was the one sent, so every path here ends in adopting what it
//! returned. Classifier examples are derived from the documents on each device and
//! are never uploaded themselves.

use std::collections::{HashMap, HashSet};
use std::sync::MutexGuard;
use std::time::{Duration, Instant};

use reqwest::header::{ACCEPT, ETAG, IF_NONE_MATCH};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};

use super::{b64, bytes_to_f32, f32_to_bytes, unb64, SyncEngine};
use crate::error::{Error, Result};
use crate::store::{
    EventFeedback, EventFeedbackState, FeedbackHold, FeedbackReconciliation, Store,
};
use crate::token::TokenStore;
use crate::types::EventType;

/// Each document carries an embedding, about 5.5 KB of base64 at YAMNet's 1024
/// dimensions, so the batch is as small as the enrollment one. The PHR allows no more.
const BATCH_SIZE: usize = 100;

/// How long to leave a PHR without the endpoint alone before asking again. A
/// relaunch or a change of server or patient asks at once.
const UNSUPPORTED_RETRY: Duration = Duration::from_secs(6 * 60 * 60);

/// What the engine remembers about the PHR's feedback endpoint between flushes.
#[derive(Debug, Default)]
pub(super) struct EndpointState {
    /// Set while the PHR is known not to have the endpoint.
    ask_again_at: Option<Instant>,
    /// Names the set of documents last adopted in full, so that an unchanged one,
    /// embeddings and all, is not downloaded on every flush.
    etag: Option<String>,
    /// Adopted feedback changed a classifier example and no flush has reported it. A
    /// flush that fails later on reports nothing, and the next one finds the document
    /// already adopted, so without this the matcher would never hear of it.
    classifier_changed: bool,
}

#[derive(Debug, Default)]
pub(super) struct FeedbackSync {
    pub pushed: usize,
    pub pulled: usize,
}

impl FeedbackSync {
    fn absorb(&mut self, state: &mut EndpointState, change: FeedbackReconciliation) {
        self.pulled += change.changed;
        state.classifier_changed |= change.classifier_changed;
    }
}

#[derive(Debug, Serialize)]
struct UploadDocument {
    source_event_uuid: String,
    state: &'static str,
    target_class: Option<&'static str>,
    embedding: Option<String>,
    embedding_dim: Option<usize>,
    model_version: Option<String>,
    peak_dbfs: Option<f32>,
    mean_dbfs: Option<f32>,
    noise_floor_dbfs: Option<f32>,
    capture_device_id: Option<String>,
    actor_device_id: String,
    feedback_updated_at: String,
}

#[derive(Debug, Serialize)]
struct UploadRequest {
    documents: Vec<UploadDocument>,
}

#[derive(Debug, Deserialize)]
struct Document {
    source_event_uuid: String,
    event_type: String,
    state: String,
    target_class: Option<String>,
    embedding: Option<String>,
    embedding_dim: Option<usize>,
    model_version: Option<String>,
    peak_dbfs: Option<f32>,
    mean_dbfs: Option<f32>,
    noise_floor_dbfs: Option<f32>,
    capture_device_id: Option<String>,
    actor_device_id: String,
    feedback_updated_at: String,
    server_revision: i64,
}

#[derive(Debug, Deserialize)]
struct UploadResult {
    source_event_uuid: Option<String>,
    code: Option<String>,
    reason: Option<String>,
    document: Option<Document>,
}

#[derive(Debug, Deserialize)]
struct UploadResponse {
    results: Vec<UploadResult>,
}

#[derive(Debug, Deserialize)]
struct IndexResponse {
    sinus_event_feedback: Vec<Document>,
}

impl<T: TokenStore> SyncEngine<T> {
    /// Push this device's pending feedback, then adopt everything the PHR holds. A PHR
    /// that predates the endpoint changes nothing: feedback stays on this device.
    pub(super) fn sync_feedback(&self, store: &Store) -> Result<FeedbackSync> {
        let mut state = self.endpoint_state();
        if state.ask_again_at.is_none_or(|at| Instant::now() >= at) {
            if let Some(synced) = self.exchange_feedback(store, &mut state)? {
                state.ask_again_at = None;
                store.set_feedback_supported(true)?;
                return Ok(synced);
            }
            state.ask_again_at = Some(Instant::now() + UNSUPPORTED_RETRY);
        }
        // Also while not asking, to cover feedback given since the PHR was last asked.
        store.set_feedback_supported(false)?;
        Ok(FeedbackSync::default())
    }

    /// Whether adopted feedback changed a classifier example since this was last asked.
    pub(super) fn take_classifier_changed(&self) -> bool {
        std::mem::take(&mut self.endpoint_state().classifier_changed)
    }

    fn endpoint_state(&self) -> MutexGuard<'_, EndpointState> {
        self.feedback
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// `None` if the PHR predates the endpoint.
    fn exchange_feedback(
        &self,
        store: &Store,
        state: &mut EndpointState,
    ) -> Result<Option<FeedbackSync>> {
        let mut sync = FeedbackSync::default();
        store.redate_skewed_feedback()?;
        // Listed once: a document this flush cannot settle must not be sent again by it.
        for batch in store.due_feedback()?.chunks(BATCH_SIZE) {
            if !self.push_feedback(store, batch, state, &mut sync)? {
                return Ok(None);
            }
        }
        let supported = self.pull_feedback(store, state, &mut sync)?;
        Ok(supported.then_some(sync))
    }

    /// `false` if the PHR predates the endpoint.
    fn push_feedback(
        &self,
        store: &Store,
        batch: &[(String, String)],
        state: &mut EndpointState,
        sync: &mut FeedbackSync,
    ) -> Result<bool> {
        let mut documents = Vec::with_capacity(batch.len());
        // The timestamps actually sent, by event.
        let mut unanswered = HashMap::new();
        for (uuid, stamp) in batch {
            match store.event_feedback(uuid) {
                Ok(Some(feedback)) => {
                    unanswered.insert(uuid.clone(), feedback.feedback_updated_at.clone());
                    documents.push(upload_document(feedback));
                }
                Ok(None) => {}
                Err(e) => {
                    eprintln!("sync: skipping unreadable feedback on event {uuid}: {e}");
                    store.hold_feedback(uuid, stamp, FeedbackHold::Rejected)?;
                }
            }
        }
        if documents.is_empty() {
            return Ok(true);
        }

        let resp = self
            .client
            .put(self.cfg.feedback_batch_url())
            .header(ACCEPT, "application/json")
            .bearer_auth(self.bearer()?)
            .json(&UploadRequest { documents })
            .send()
            .map_err(|e| Error::Http(e.to_string()))?;
        if Self::is_unsupported(resp.status()) {
            return Ok(false);
        }
        if !resp.status().is_success() {
            return Err(Error::Http(format!(
                "feedback batch HTTP {}",
                resp.status()
            )));
        }
        let response: UploadResponse = resp.json().map_err(|e| Error::Http(e.to_string()))?;

        let mut canonical = Vec::new();
        for result in response.results {
            let Some((uuid, sent)) = result
                .source_event_uuid
                .and_then(|uuid| unanswered.remove_entry(&uuid))
            else {
                continue;
            };
            if let Some(document) = result.document.as_ref().and_then(parse_document) {
                canonical.push(document);
                continue;
            }
            eprintln!(
                "sync: the server did not take feedback on event {uuid}: {}",
                result.reason.as_deref().unwrap_or("unreadable answer")
            );
            let hold = match result.code.as_deref() {
                Some("event_missing") => FeedbackHold::EventMissing,
                Some("clock_skew") => FeedbackHold::ClockSkew,
                _ => FeedbackHold::Rejected,
            };
            sync.absorb(state, store.hold_feedback(&uuid, &sent, hold)?);
        }
        for (uuid, sent) in unanswered {
            store.hold_feedback(&uuid, &sent, FeedbackHold::Rejected)?;
        }

        sync.pushed += canonical.len();
        sync.absorb(state, store.reconcile_feedback(&canonical, None)?);
        Ok(true)
    }

    /// `false` if the PHR predates the endpoint.
    fn pull_feedback(
        &self,
        store: &Store,
        state: &mut EndpointState,
        sync: &mut FeedbackSync,
    ) -> Result<bool> {
        let mut request = self
            .client
            .get(self.cfg.feedback_url())
            .header(ACCEPT, "application/json")
            .bearer_auth(self.bearer()?);
        if let Some(etag) = &state.etag {
            request = request.header(IF_NONE_MATCH, etag);
        }
        let resp = request.send().map_err(|e| Error::Http(e.to_string()))?;
        if resp.status() == StatusCode::NOT_MODIFIED {
            return Ok(true);
        }
        if Self::is_unsupported(resp.status()) {
            return Ok(false);
        }
        if !resp.status().is_success() {
            return Err(Error::Http(format!(
                "feedback index HTTP {}",
                resp.status()
            )));
        }
        let etag = resp
            .headers()
            .get(ETAG)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let index: IndexResponse = resp.json().map_err(|e| Error::Http(e.to_string()))?;

        let listed: HashSet<String> = index
            .sinus_event_feedback
            .iter()
            .map(|document| document.source_event_uuid.clone())
            .collect();
        let documents: Vec<EventFeedback> = index
            .sinus_event_feedback
            .iter()
            .filter_map(parse_document)
            .collect();
        if documents.len() < listed.len() {
            eprintln!(
                "sync: skipped feedback on {} events that this version cannot read",
                listed.len() - documents.len()
            );
        }
        sync.absorb(state, store.reconcile_feedback(&documents, Some(&listed))?);
        state.etag = etag;
        Ok(true)
    }
}

fn upload_document(feedback: EventFeedback) -> UploadDocument {
    // As for enrollments: a very quiet window is not worth a refusal.
    let level = |level: Option<f32>| level.map(|dbfs| dbfs.clamp(-120.0, 20.0));
    UploadDocument {
        source_event_uuid: feedback.event_uuid,
        state: feedback.state.as_str(),
        target_class: feedback.target_class.map(EventType::as_str),
        embedding: feedback
            .embedding
            .as_deref()
            .map(|embedding| b64(&f32_to_bytes(embedding))),
        embedding_dim: feedback.embedding_dim,
        model_version: feedback.model_version,
        peak_dbfs: level(feedback.peak_dbfs),
        mean_dbfs: level(feedback.mean_dbfs),
        noise_floor_dbfs: level(feedback.noise_floor_dbfs),
        capture_device_id: feedback.capture_device_id,
        actor_device_id: feedback.actor_device_id,
        feedback_updated_at: feedback.feedback_updated_at,
    }
}

/// `None` for a document this build cannot represent, such as a class a newer one
/// added. What is here stays as it is.
fn parse_document(document: &Document) -> Option<EventFeedback> {
    let state = EventFeedbackState::parse(&document.state)?;
    let target_class = match &document.target_class {
        Some(class) => Some(EventType::parse(class)?),
        None => None,
    };
    if (state == EventFeedbackState::Corrected) != target_class.is_some() {
        return None;
    }
    let embedding = match &document.embedding {
        Some(text) => Some(unb64(text)?),
        None => None,
    };
    let bytes = embedding.as_ref().map(Vec::len);
    if bytes == Some(0) || bytes != document.embedding_dim.map(|dim| dim.saturating_mul(4)) {
        return None;
    }
    Some(EventFeedback {
        event_uuid: document.source_event_uuid.clone(),
        original_class: EventType::parse(&document.event_type)?,
        state,
        target_class,
        embedding: embedding.as_deref().map(bytes_to_f32),
        embedding_dim: document.embedding_dim,
        model_version: document.model_version.clone(),
        peak_dbfs: document.peak_dbfs,
        mean_dbfs: document.mean_dbfs,
        noise_floor_dbfs: document.noise_floor_dbfs,
        capture_device_id: document.capture_device_id.clone(),
        actor_device_id: document.actor_device_id.clone(),
        feedback_updated_at: document.feedback_updated_at.clone(),
        synced_at: None,
        server_revision: document.server_revision,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use chrono::{DateTime, Utc};
    use serde_json::{json, Value};

    use super::super::tests::{
        accept_all_response, engine_for, sample_event, Captured, Mock, Reply,
    };
    use super::*;
    use crate::store::FeedbackMutationInput;
    use crate::token::InMemoryTokenStore;

    const FEEDBACK: &str = "/api/phr/patients/7/sinus-event-feedback";
    const FEEDBACK_BATCH: &str = "/api/phr/patients/7/sinus-event-feedback/batch";
    const FLAG_BATCH: &str = "/api/phr/patients/7/respiratory-events/flag-batch";

    /// The parts of the PHR that feedback meets: it knows events by uuid, keeps one
    /// document for each, and lets the later (time, device) stand.
    #[derive(Default)]
    struct Phr {
        event_classes: BTreeMap<String, String>,
        documents: BTreeMap<String, Value>,
        revision: i64,
        /// Refuse every document this way.
        refusal: Option<&'static str>,
        fail_settings: bool,
        predates_feedback: bool,
    }

    impl Phr {
        fn respond(&mut self, request: &Captured) -> Reply {
            let body: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            let (_, resource) = request.path.split_once("/patients/7/").unwrap();
            match (request.method.as_str(), resource) {
                (_, path) if path.starts_with("sinus-event-feedback") && self.predates_feedback => {
                    Reply::status(404)
                }
                ("PUT", "sinus-event-feedback/batch") => {
                    let documents = body["documents"].as_array().unwrap();
                    assert!((1..=100).contains(&documents.len()));
                    let results: Vec<Value> = documents.iter().map(|d| self.put(d)).collect();
                    Reply::ok(json!({ "results": results }).to_string())
                }
                ("GET", "sinus-event-feedback") => {
                    let etag = format!("\"{}-{}\"", self.revision, self.documents.len());
                    if request.headers.get("if-none-match") == Some(&etag) {
                        return Reply::status(304);
                    }
                    let documents: Vec<&Value> = self.documents.values().collect();
                    Reply {
                        etag: Some(etag),
                        ..Reply::ok(json!({ "sinus_event_feedback": documents }).to_string())
                    }
                }
                ("POST", "respiratory-events/batch") => {
                    let mut results = Vec::new();
                    for event in body["events"].as_array().unwrap() {
                        let uuid = event["client_event_uuid"].as_str().unwrap();
                        let class = event["event_type"].as_str().unwrap();
                        self.event_classes.insert(uuid.into(), class.into());
                        results.push(json!({ "uuid": uuid, "status": "accepted" }));
                    }
                    Reply::ok(json!({ "results": results }).to_string())
                }
                ("DELETE", "respiratory-events/batch") => {
                    for uuid in body["uuids"].as_array().unwrap() {
                        self.event_classes.remove(uuid.as_str().unwrap());
                        self.documents.remove(uuid.as_str().unwrap());
                    }
                    Reply::ok("{}".into())
                }
                ("GET", "sinus-settings") if self.fail_settings => Reply::status(500),
                ("GET", "sinus-settings") => Reply::ok(r#"{"sinus_settings":null}"#.into()),
                ("GET", "sinus-enrollments") => Reply::ok(r#"{"sinus_enrollments":[]}"#.into()),
                ("POST" | "DELETE", "sinus-enrollments/batch") => {
                    Reply::ok(accept_all_response(&request.body))
                }
                ("POST", "respiratory-events/flag-batch") => Reply::ok(r#"{"results":[]}"#.into()),
                other => panic!("unexpected request {other:?}"),
            }
        }

        fn put(&mut self, sent: &Value) -> Value {
            let uuid = sent["source_event_uuid"].as_str().unwrap();
            let refuse = |code: &str| {
                json!({
                    "source_event_uuid": uuid, "status": "rejected", "applied": false,
                    "code": code, "reason": code, "document": null,
                })
            };
            if let Some(code) = self.refusal {
                return refuse(code);
            }
            let Some(class) = self.event_classes.get(uuid) else {
                return refuse("event_missing");
            };
            let order = |document: &Value| {
                ["feedback_updated_at", "actor_device_id"]
                    .map(|field| document[field].as_str().unwrap().to_string())
            };
            let applies = self
                .documents
                .get(uuid)
                .is_none_or(|current| order(current) < order(sent));
            if applies {
                self.revision += 1;
                let mut document = sent.clone();
                document["event_type"] = json!(class);
                document["server_revision"] = json!(self.revision);
                self.documents.insert(uuid.into(), document);
            }
            json!({
                "source_event_uuid": uuid,
                "status": if applies { "applied" } else { "stale" },
                "applied": applies, "retryable": false, "document": self.documents[uuid],
            })
        }
    }

    fn serve(phr: Phr) -> (Arc<Mutex<Phr>>, Mock) {
        let phr = Arc::new(Mutex::new(phr));
        let server = Arc::clone(&phr);
        let mock = Mock::serve(move |request| server.lock().unwrap().respond(request));
        (phr, mock)
    }

    struct Device {
        name: &'static str,
        store: Store,
        engine: SyncEngine<InMemoryTokenStore>,
    }

    impl Device {
        fn new(name: &'static str, mock: &Mock) -> Device {
            Device {
                name,
                store: Store::open_in_memory().unwrap(),
                engine: engine_for(mock.url.clone()),
            }
        }

        /// Record a cough, with an embedding for feedback to teach from.
        fn hears(&self, uuid: &str) {
            self.store.insert_event(&sample_event(uuid)).unwrap();
            self.store
                .put_event_embedding(uuid, &[0.1, -0.25, 1e-7])
                .unwrap();
        }

        fn answers(&self, uuid: &str, state: EventFeedbackState, target: Option<EventType>) {
            self.store
                .apply_event_feedback(
                    uuid,
                    FeedbackMutationInput {
                        desired_state: state,
                        target_class: target,
                        actor_device_id: self.name.into(),
                    },
                )
                .unwrap();
        }

        fn flush(&mut self) -> super::super::SyncOutcome {
            self.engine.flush(&mut self.store).unwrap()
        }

        /// What the document says, wherever it is held.
        fn answer(&self, uuid: &str) -> (EventFeedbackState, Option<EventType>, String) {
            let document = self.store.event_feedback(uuid).unwrap().unwrap();
            (
                document.state,
                document.target_class,
                document.actor_device_id,
            )
        }

        fn pending_work(&self) -> i64 {
            self.store.pending_work_count().unwrap()
        }
    }

    fn requests_to(mock: &Mock, method: &str, path: &str) -> Vec<Captured> {
        mock.requests()
            .into_iter()
            .filter(|r| r.method == method && r.path == path)
            .collect()
    }

    #[test]
    fn feedback_goes_up_after_its_event_as_one_whole_document() {
        let (_phr, mock) = serve(Phr::default());
        let mut device = Device::new("desk", &mock);
        device.hears("event");
        device.answers(
            "event",
            EventFeedbackState::Corrected,
            Some(EventType::Hawk),
        );
        let given = device.store.event_feedback("event").unwrap().unwrap();

        let outcome = device.flush();
        assert_eq!((outcome.accepted, outcome.feedback_pushed), (1, 1));
        assert_eq!(outcome.flagged, 0, "the document carried the flag");
        assert!(!outcome.reload_enrollments, "nothing new to this device");
        assert_eq!(device.pending_work(), 0);

        let sent = &requests_to(&mock, "PUT", FEEDBACK_BATCH)[0];
        assert_eq!(sent.headers["x-sinus-sentinel-sync-version"], "2");
        let body: Value = serde_json::from_str(&sent.body).unwrap();
        let document = &body["documents"][0];
        assert_eq!(document["state"], "corrected");
        assert_eq!(document["target_class"], "hawk");
        assert_eq!(document["embedding_dim"], 3);
        assert_eq!(document["actor_device_id"], "desk");
        assert_eq!(
            document["feedback_updated_at"],
            given.feedback_updated_at.as_str()
        );
        assert!(document.get("event_type").is_none(), "the PHR knows it");
        assert!(!sent.body.contains("audio"));

        // The examples derived from it are not uploaded beside it.
        assert!(mock
            .requests()
            .iter()
            .all(|r| !(r.method == "POST" && r.path.ends_with("sinus-enrollments/batch"))));

        // It comes back bit for bit.
        let kept = device.store.event_feedback("event").unwrap().unwrap();
        assert_eq!(kept.embedding, given.embedding);
        assert!(kept.synced_at.is_some());
        assert_eq!(kept.server_revision, 1);
    }

    #[test]
    fn a_yamnet_document_is_about_five_and_a_half_kilobytes() {
        let store = Store::open_in_memory().unwrap();
        store.insert_event(&sample_event("event")).unwrap();
        store.put_event_embedding("event", &[0.1; 1024]).unwrap();
        store
            .apply_event_feedback(
                "event",
                FeedbackMutationInput {
                    desired_state: EventFeedbackState::Confirmed,
                    target_class: None,
                    actor_device_id: "desk".into(),
                },
            )
            .unwrap();
        let document = upload_document(store.event_feedback("event").unwrap().unwrap());
        let size = serde_json::to_string(&document).unwrap().len();
        assert!((5_400..6_200).contains(&size), "{size}");
    }

    #[test]
    fn two_devices_that_were_offline_converge_on_the_later_answer() {
        let (_phr, mock) = serve(Phr::default());
        let mut desk = Device::new("desk", &mock);
        let mut phone = Device::new("phone", &mock);

        desk.hears("event");
        desk.answers("event", EventFeedbackState::Confirmed, None);
        desk.flush();
        let outcome = phone.flush();
        assert_eq!(outcome.feedback_pulled, 1);
        assert!(outcome.reload_enrollments);
        assert_eq!(phone.store.classifier_enrollments().unwrap().len(), 1);

        // Both change their minds before either syncs; the phone last.
        desk.answers(
            "event",
            EventFeedbackState::Corrected,
            Some(EventType::Hawk),
        );
        phone.answers("event", EventFeedbackState::FalsePositive, None);
        let phones = (EventFeedbackState::FalsePositive, None, "phone".to_string());

        phone.flush();
        let outcome = desk.flush();
        assert_eq!(outcome.feedback_pulled, 1, "its own answer lost");
        assert!(outcome.reload_enrollments);
        assert_eq!(desk.answer("event"), phones);
        assert_eq!(phone.answer("event"), phones);

        // The losing device's History agrees, and neither has anything left to say.
        let event = desk.store.get_event("event").unwrap().unwrap();
        assert!(event.false_positive_at.is_some());
        assert_eq!(event.corrected_to, None);
        assert_eq!((desk.pending_work(), phone.pending_work()), (0, 0));
        for device in [&mut desk, &mut phone] {
            let outcome = device.flush();
            assert_eq!((outcome.feedback_pushed, outcome.feedback_pulled), (0, 0));
            assert!(!outcome.reload_enrollments);
        }
    }

    #[test]
    fn an_answer_given_while_the_last_one_uploads_is_sent_next() {
        let dir = std::env::temp_dir().join(format!("sinus-feedback-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.db");
        // Created before the server's thread opens it.
        let store = Store::open(&path).unwrap();

        // The person changes their answer while the first is on its way.
        let phr = Arc::new(Mutex::new(Phr::default()));
        let behind = Arc::clone(&phr);
        let changed = Mutex::new(false);
        let app = path.clone();
        let mock = Mock::serve(move |request| {
            let mut changed = changed.lock().unwrap();
            if request.path == FEEDBACK_BATCH && !*changed {
                *changed = true;
                Store::open(&app)
                    .unwrap()
                    .apply_event_feedback(
                        "event",
                        FeedbackMutationInput {
                            desired_state: EventFeedbackState::None,
                            target_class: None,
                            actor_device_id: "desk".into(),
                        },
                    )
                    .unwrap();
            }
            behind.lock().unwrap().respond(request)
        });
        let mut desk = Device::new("desk", &mock);
        desk.store = store;
        desk.hears("event");
        desk.answers("event", EventFeedbackState::Confirmed, None);

        desk.flush();
        assert_eq!(desk.answer("event").0, EventFeedbackState::None);
        assert_eq!(desk.pending_work(), 1);
        desk.flush();
        assert_eq!(desk.pending_work(), 0);
        assert_eq!(
            phr.lock().unwrap().documents["event"]["state"],
            json!("none")
        );

        drop(desk);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_unchanged_set_of_documents_is_not_downloaded_again() {
        let (phr, mock) = serve(Phr::default());
        let mut desk = Device::new("desk", &mock);
        desk.hears("event");
        desk.answers("event", EventFeedbackState::Confirmed, None);
        desk.flush();
        desk.flush();

        let pulls = requests_to(&mock, "GET", FEEDBACK);
        assert!(!pulls[0].headers.contains_key("if-none-match"));
        assert_eq!(pulls[1].headers["if-none-match"], "\"1-1\"");
        assert_eq!(desk.store.classifier_enrollments().unwrap().len(), 1);
        assert_eq!(phr.lock().unwrap().revision, 1);
    }

    #[test]
    fn deleting_an_event_takes_its_feedback_off_every_device() {
        let (_phr, mock) = serve(Phr::default());
        let mut desk = Device::new("desk", &mock);
        let mut phone = Device::new("phone", &mock);
        desk.hears("event");
        desk.answers("event", EventFeedbackState::Confirmed, None);
        desk.flush();
        phone.flush();

        desk.store.mark_deleted("event").unwrap();
        desk.flush();
        assert!(desk.store.event_feedback("event").unwrap().is_none());

        let outcome = phone.flush();
        assert!(outcome.reload_enrollments);
        assert!(phone.store.classifier_enrollments().unwrap().is_empty());
    }

    #[test]
    fn a_reload_survives_the_flush_that_found_it_failing_later() {
        let (phr, mock) = serve(Phr::default());
        let mut desk = Device::new("desk", &mock);
        let mut phone = Device::new("phone", &mock);
        desk.hears("event");
        desk.answers("event", EventFeedbackState::Confirmed, None);
        desk.flush();

        phr.lock().unwrap().fail_settings = true;
        assert!(phone.engine.flush(&mut phone.store).is_err());
        phr.lock().unwrap().fail_settings = false;
        assert!(phone.flush().reload_enrollments);
        assert!(!phone.flush().reload_enrollments);
    }

    #[test]
    fn a_refused_document_is_sent_once_and_leaves_the_rest_alone() {
        for code in ["event_missing", "clock_skew", "invalid"] {
            let (_phr, mock) = serve(Phr {
                refusal: Some(code),
                ..Phr::default()
            });
            let mut desk = Device::new("desk", &mock);
            // As many as make the scheduler flush at once if they counted.
            for i in 0..60 {
                let uuid = format!("event-{i}");
                desk.hears(&uuid);
                desk.answers(&uuid, EventFeedbackState::Confirmed, None);
            }
            desk.flush();
            assert_eq!(desk.pending_work(), 0, "{code}");
            desk.flush();
            assert_eq!(requests_to(&mock, "PUT", FEEDBACK_BATCH).len(), 1, "{code}");
            assert_eq!(
                desk.store.classifier_enrollments().unwrap().len(),
                60,
                "{code}: still trains here"
            );
        }
    }

    #[test]
    fn a_server_without_feedback_keeps_everything_else_and_is_not_asked_every_time() {
        let (phr, mock) = serve(Phr {
            predates_feedback: true,
            ..Phr::default()
        });
        let mut desk = Device::new("desk", &mock);
        desk.hears("event");
        desk.answers("event", EventFeedbackState::FalsePositive, None);

        let outcome = desk.flush();
        assert_eq!((outcome.accepted, outcome.flagged), (1, 1));
        assert_eq!(
            requests_to(&mock, "GET", "/api/phr/patients/7/sinus-enrollments").len(),
            1
        );
        assert_eq!(desk.pending_work(), 0);

        // Feedback given later also goes the old way, without asking again.
        desk.answers("event", EventFeedbackState::None, None);
        assert_eq!(desk.pending_work(), 1);
        assert_eq!(desk.flush().flagged, 1);
        assert_eq!(desk.pending_work(), 0);
        let asked = mock
            .requests()
            .iter()
            .filter(|r| r.path.starts_with(FEEDBACK))
            .count();
        assert_eq!(asked, 1);
        assert_eq!(requests_to(&mock, "POST", FLAG_BATCH).len(), 2);

        // The PHR is updated, and the app asks again when it is next started.
        phr.lock().unwrap().predates_feedback = false;
        desk.engine = engine_for(mock.url.clone());
        assert_eq!(desk.flush().feedback_pushed, 1);
        assert_eq!(phr.lock().unwrap().documents["event"]["state"], "none");
    }

    #[test]
    fn feedback_this_version_cannot_read_is_left_alone() {
        let (phr, mock) = serve(Phr::default());
        let document = |uuid: &str| {
            json!({
                "source_event_uuid": uuid, "event_type": "cough", "state": "confirmed",
                "target_class": null, "embedding": null, "embedding_dim": null,
                "model_version": null, "peak_dbfs": null, "mean_dbfs": null,
                "noise_floor_dbfs": null, "capture_device_id": null,
                "actor_device_id": "desk",
                "feedback_updated_at": "2026-07-01T09:00:00.000000Z",
                "server_revision": 1,
            })
        };
        let odd = [
            ("class", "event_type", json!("yodel")),
            ("state", "state", json!("undecided")),
            ("target", "target_class", json!("hawk")),
            ("width", "embedding_dim", json!(2)),
        ];
        {
            let mut phr = phr.lock().unwrap();
            phr.documents.insert("plain".into(), document("plain"));
            for (uuid, field, value) in odd {
                let mut odd = document(uuid);
                odd[field] = value;
                phr.documents.insert(uuid.into(), odd);
            }
        }
        let mut phone = Device::new("phone", &mock);
        assert_eq!(phone.flush().feedback_pulled, 1);
        assert!(phone.store.event_feedback("plain").unwrap().is_some());

        let day = chrono::Duration::days(1);
        assert!(phone
            .store
            .events_in_range(DateTime::UNIX_EPOCH, Utc::now() + day)
            .unwrap()
            .is_empty());
    }
}
