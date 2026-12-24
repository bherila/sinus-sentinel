//! Event feedback, one canonical document per event (SPEC §7).
//!
//! The PHR decides which of two devices' answers stands and returns that document
//! whether or not it was the one sent, so every path here ends in adopting what it
//! returned. Classifier examples are derived from the documents on each device and
//! are never uploaded themselves.

use std::collections::{HashMap, HashSet};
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
}

#[derive(Debug, Default)]
pub(super) struct FeedbackSync {
    pub pushed: usize,
    pub pulled: usize,
    pub classifier_changed: bool,
}

impl FeedbackSync {
    fn absorb(&mut self, change: FeedbackReconciliation) {
        self.pulled += change.changed;
        self.classifier_changed |= change.classifier_changed;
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
        let mut state = self
            .feedback
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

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
            if !self.push_feedback(store, batch, &mut sync)? {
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
            sync.absorb(store.hold_feedback(&uuid, &sent, hold)?);
        }
        for (uuid, sent) in unanswered {
            store.hold_feedback(&uuid, &sent, FeedbackHold::Rejected)?;
        }

        sync.pushed += canonical.len();
        sync.absorb(store.reconcile_feedback(&canonical, None)?);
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
        sync.absorb(store.reconcile_feedback(&documents, Some(&listed))?);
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
