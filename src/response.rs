use crate::{
    adapter::{ChunkKind, StreamAdapter},
    session::{DecisionsState, FiredDecision},
    Error, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MonitorEvent {
    pub request_id: String,
    pub monitor: String,
    pub value: f64,
    pub position: usize,
}

/// receives stop reasons from callbacks; supplied by the host, which routes them back
/// into `MonitorSession::stop`. may be called from any thread, possibly after the
/// request has ended -- late reasons must be ignored, not fail.
pub type StopSink = Arc<dyn Fn(String) + Send + Sync>;

/// append-only record of a response: every recorded chunk plus the text views derived
/// from its segments. the session extends it; snapshots share it read-only.
#[derive(Clone, Debug)]
pub(crate) struct View<C> {
    chunks: Vec<C>,
    /// indices into `chunks` of the segments, by position.
    segments: Vec<usize>,
    text: String,
    reasoning: String,
    spans: Vec<(usize, String)>,
    reasoning_spans: Vec<(usize, String)>,
    finish_reason: Option<String>,
}

impl<C> Default for View<C> {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            segments: Vec::new(),
            text: String::new(),
            reasoning: String::new(),
            spans: Vec::new(),
            reasoning_spans: Vec::new(),
            finish_reason: None,
        }
    }
}

impl<C> View<C> {
    pub(crate) fn push<A: StreamAdapter<Chunk = C>>(&mut self, adapter: &A, chunk: C) {
        if adapter.kind(&chunk) == ChunkKind::Segment {
            let position = self.segments.len();
            self.segments.push(self.chunks.len());
            if let Some(text) = adapter.text(&chunk) {
                self.text.push_str(text);
                self.spans.push((position, text.to_owned()));
            }
            if let Some(reasoning) = adapter.reasoning(&chunk) {
                self.reasoning.push_str(reasoning);
                self.reasoning_spans.push((position, reasoning.to_owned()));
            }
            if let Some(reason) = adapter.finish_reason(&chunk) {
                self.finish_reason = Some(reason.to_owned());
            }
        }
        self.chunks.push(chunk);
    }
}

/// a fixed view of the response through the segment that triggered a callback. the
/// underlying record is shared with the session and every other snapshot, so cloning
/// is cheap and nothing here can be mutated.
#[derive(Clone, Debug)]
pub struct Response<C> {
    pub request_id: String,
    view: Arc<View<C>>,
    /// how many of `chunks()` the consumer has received; released output is always a
    /// prefix of the record.
    pub delivered: usize,
}

impl<C> Response<C> {
    pub(crate) fn new(request_id: String, view: Arc<View<C>>, delivered: usize) -> Self {
        Self {
            request_id,
            view,
            delivered,
        }
    }

    /// every recorded chunk (segments and ordered structure) in carrier order.
    pub fn chunks(&self) -> &[C] {
        &self.view.chunks
    }

    /// the segments, by position.
    pub fn segments(&self) -> impl ExactSizeIterator<Item = &C> + '_ {
        self.view.segments.iter().map(|&i| &self.view.chunks[i])
    }

    pub fn segment(&self, position: usize) -> Option<&C> {
        self.view
            .segments
            .get(position)
            .map(|&i| &self.view.chunks[i])
    }

    /// the recorded chunks the consumer has already received.
    pub fn delivered_chunks(&self) -> &[C] {
        &self.view.chunks[..self.delivered]
    }

    pub fn text(&self) -> &str {
        &self.view.text
    }

    pub fn reasoning(&self) -> &str {
        &self.view.reasoning
    }

    /// `(position, text)` for every segment that carried text.
    pub fn spans(&self) -> &[(usize, String)] {
        &self.view.spans
    }

    /// `(position, reasoning)` for every segment that carried reasoning.
    pub fn reasoning_spans(&self) -> &[(usize, String)] {
        &self.view.reasoning_spans
    }

    pub fn finish_reason(&self) -> Option<&str> {
        self.view.finish_reason.as_deref()
    }

    /// text of the `width` segments ending at `position`. reasoning is not text: a
    /// flagged reasoning segment yields "" here and its content in `flagged_reasoning`.
    pub fn flagged_span(&self, position: usize, width: usize) -> Result<String> {
        window(&self.view.spans, position, width)
    }

    /// reasoning of the `width` segments ending at `position`.
    pub fn flagged_reasoning(&self, position: usize, width: usize) -> Result<String> {
        window(&self.view.reasoning_spans, position, width)
    }
}

fn window(spans: &[(usize, String)], position: usize, width: usize) -> Result<String> {
    if width == 0 {
        return Err(Error::Configuration("span width must be positive".into()));
    }
    let lo = position.saturating_sub(width - 1);
    Ok(spans
        .iter()
        .filter(|(i, _)| lo <= *i && *i <= position)
        .map(|(_, s)| s.as_str())
        .collect())
}

/// per-invocation callback input. the request, response and events are fixed views shared
/// read-only with the session and every other callback: handing them out costs nothing
/// however long the request or the response, and nothing here can change what another
/// callback or the session sees. `metadata` alone is this invocation's own.
pub struct RequestContext<A: StreamAdapter> {
    pub request_id: String,
    pub request: Arc<A::Request>,
    pub response: Response<A::Chunk>,
    /// every event through the flagged segment, including the triggering one.
    pub events: Arc<Vec<MonitorEvent>>,
    /// callback-local scratch space.
    pub metadata: serde_json::Map<String, Value>,
    pub(crate) stop: StopSink,
    pub(crate) decisions: Arc<Mutex<DecisionsState>>,
    pub(crate) prompt: Arc<std::result::Result<String, String>>,
}

impl<A: StreamAdapter> std::fmt::Debug for RequestContext<A>
where
    A::Request: std::fmt::Debug,
    A::Chunk: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestContext")
            .field("request_id", &self.request_id)
            .field("request", &self.request)
            .field("response", &self.response)
            .field("events", &self.events)
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}

impl<A: StreamAdapter> Clone for RequestContext<A> {
    fn clone(&self) -> Self {
        Self {
            request_id: self.request_id.clone(),
            request: self.request.clone(),
            response: self.response.clone(),
            events: self.events.clone(),
            metadata: self.metadata.clone(),
            stop: self.stop.clone(),
            decisions: self.decisions.clone(),
            prompt: self.prompt.clone(),
        }
    }
}

impl<A: StreamAdapter> RequestContext<A> {
    /// ask the host to stop the response. decisions arriving after the finish was
    /// released are ignored by the session.
    pub fn request_stop(&self, reason: impl Into<String>) -> Result<()> {
        let reason = reason.into();
        if reason.is_empty() {
            return Err(Error::Configuration("stop reason must not be empty".into()));
        }
        (self.stop)(reason);
        Ok(())
    }

    /// record a confirmed firing rule on the session. ignored once the session is closed.
    pub(crate) fn record_decision(&self, decision: FiredDecision) {
        self.decisions.lock().unwrap().record(decision);
    }

    /// the last user turn of the request, as the adapter extracts it.
    pub fn user_prompt(&self) -> Result<&str> {
        (*self.prompt)
            .as_deref()
            .map_err(|s| Error::Configuration(s.into()))
    }
}
