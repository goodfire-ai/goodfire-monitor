//! runtime-free monitoring state machine.
//!
//! a session owns every per-request decision -- segment positions, event validation,
//! hold buffering, callback gating and stops -- and none of the execution. the host
//! feeds it chunks and callback completions and receives a [`Step`] describing what
//! to forward downstream, which callbacks to start and which to abort. how those
//! callbacks run (tokio, a thread pool, inline in a test) is entirely the host's call.

use crate::{
    adapter::{ChunkKind, StreamAdapter, StreamParser, WireParser},
    callbacks::{Callback, Handler, Once},
    response::{StopSink, View},
    rules::Action,
    Error, MonitorEvent, MonitorRegistry, RequestContext, Response, Result,
};
use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

/// output policy while callbacks are outstanding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Hold {
    /// blocking callbacks gate only the segments at or after the one they flagged.
    None,
    /// additionally retain up to `lookahead_segments - 1` clean segments before a flagged one.
    #[default]
    Lookahead,
    /// retain the whole response until generation and every callback finish.
    Full,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionConfig {
    #[serde(default)]
    pub hold: Hold,
    #[serde(default = "default_lookahead")]
    pub lookahead_segments: usize,
}
fn default_lookahead() -> usize {
    1
}
impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            hold: Hold::Lookahead,
            lookahead_segments: default_lookahead(),
        }
    }
}
impl SessionConfig {
    pub fn validate(&self) -> Result<()> {
        if self.lookahead_segments == 0 {
            return Err(Error::Configuration(
                "lookahead_segments must be at least one".into(),
            ));
        }
        Ok(())
    }
}

/// identifies one callback invocation between [`Step::dispatch`] and [`MonitorSession::complete`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ticket(u64);

/// a callback invocation the host must run and later report back with its ticket.
pub struct Dispatch<A: StreamAdapter> {
    pub ticket: Ticket,
    /// whether output is gated until this invocation completes.
    pub blocking: bool,
    pub event: MonitorEvent,
    pub context: RequestContext<A>,
    pub callback: Callback<A>,
}
impl<A: StreamAdapter> Dispatch<A> {
    /// consume the dispatch into the callback's future; the ticket is returned alongside.
    pub fn into_future(self) -> (Ticket, BoxFuture<'static, Result<()>>) {
        (self.ticket, (self.callback)(self.event, self.context))
    }
}

/// everything the host must act on after one session transition.
pub struct Step<A: StreamAdapter> {
    /// chunks now safe to forward downstream, in order.
    pub release: Vec<A::Chunk>,
    /// callbacks to start.
    pub dispatch: Vec<Dispatch<A>>,
    /// outstanding callbacks whose results are no longer wanted (set on stop).
    pub abort: Vec<Ticket>,
}
impl<A: StreamAdapter> Default for Step<A> {
    fn default() -> Self {
        Self {
            release: Vec::new(),
            dispatch: Vec::new(),
            abort: Vec::new(),
        }
    }
}
impl<A: StreamAdapter> Step<A> {
    fn merge(&mut self, other: Step<A>) {
        self.release.extend(other.release);
        self.dispatch.extend(other.dispatch);
        self.abort.extend(other.abort);
    }
    pub fn is_empty(&self) -> bool {
        self.release.is_empty() && self.dispatch.is_empty() && self.abort.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// accepting chunks and completions.
    Streaming,
    /// a stop was accepted; the stop output has been released and nothing more is accepted.
    Stopped { reason: String },
    /// upstream ended and the finish was released.
    Complete,
    /// a callback failed; the host should tear the request down.
    Failed,
}

/// a rule that fired on the session, confirmed directly by a probe or by its judge.
/// `rule` is its 1-based position among the `[[rules]]` entries of the rules file.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct FiredDecision {
    pub rule: usize,
    pub monitor: String,
    pub action: Action,
}

#[derive(Default)]
pub(crate) struct DecisionsState {
    decisions: Vec<FiredDecision>,
    frozen: bool,
}

impl DecisionsState {
    pub(crate) fn record(&mut self, decision: FiredDecision) {
        if self.frozen {
            return;
        }
        match self
            .decisions
            .binary_search_by_key(&decision.rule, |d| d.rule)
        {
            Ok(_) => {}
            Err(idx) => self.decisions.insert(idx, decision),
        }
    }

    pub(crate) fn freeze(&mut self) {
        self.frozen = true;
    }

    pub(crate) fn snapshot(&self) -> Vec<FiredDecision> {
        self.decisions.clone()
    }
}

/// the end-of-input check a wire parser adds; absent for decoded input.
type WireEnd<P> = fn(&mut P) -> Result<()>;

struct Held<C> {
    chunk: C,
    segment: bool,
    finish: bool,
}

struct InlineStop {
    reason: String,
    blocking: bool,
}

pub struct MonitorSession<A: StreamAdapter> {
    adapter: A,
    parser: A::Parser,
    request_id: String,
    // the request and its prompt never change, so every context shares them outright.
    request: Arc<A::Request>,
    prompt: Arc<std::result::Result<String, String>>,
    monitors: MonitorRegistry<A>,
    config: SessionConfig,
    stop: StopSink,
    decisions: Arc<Mutex<DecisionsState>>,
    status: Status,
    // set once wire bytes are pushed: wire input must end on a frame boundary with the
    // binding's end marker; decoded input ends at eof.
    wire_end: Option<WireEnd<A::Parser>>,
    eof: bool,
    finished: bool,
    finish_released: bool,
    position: usize,
    // the append-only record every snapshot shares. extending it copies only when
    // someone still holds an older snapshot. released output is always a prefix of the
    // record, so what the consumer received is a length, not a second copy.
    view: Arc<View<A::Chunk>>,
    // shared with contexts on the same terms as the record.
    events: Arc<Vec<MonitorEvent>>,
    buffer: VecDeque<Held<A::Chunk>>,
    // counted rather than derived from the buffer: a stop or failure drops the buffer
    // but keeps the record, and the withheld chunks were never delivered.
    delivered: usize,
    next_ticket: u64,
    pending: HashMap<Ticket, bool>,
    // blocking callbacks still owed: dispatched ones in `pending` plus armed ones in
    // `deferred`, so a blocking end-of-turn callback gates output from the moment it arms.
    blocking_pending: usize,
    // by registration index: whether a once-per-response registration has armed.
    armed: Vec<bool>,
    // armed end-of-turn registrations with the event that armed each, awaiting the finish.
    deferred: Vec<(usize, MonitorEvent)>,
}

impl<A: StreamAdapter> MonitorSession<A> {
    /// `stop` is invoked (from whatever thread runs a callback) when a callback calls
    /// `RequestContext::request_stop`; the host routes it back into [`Self::stop`].
    pub fn new(
        adapter: A,
        request_id: impl Into<String>,
        request: A::Request,
        monitors: MonitorRegistry<A>,
        config: SessionConfig,
        stop: StopSink,
    ) -> Result<Self> {
        config.validate()?;
        let request_id = request_id.into();
        if request_id.is_empty() {
            return Err(Error::Configuration("request_id must not be empty".into()));
        }
        let parser = adapter.parser();
        let prompt = Arc::new(adapter.user_prompt(&request).map_err(|e| e.to_string()));
        let armed = vec![false; monitors.len()];
        Ok(Self {
            adapter,
            parser,
            request_id,
            request: Arc::new(request),
            prompt,
            monitors,
            config,
            stop,
            decisions: Arc::new(Mutex::new(DecisionsState::default())),
            status: Status::Streaming,
            wire_end: None,
            eof: false,
            finished: false,
            finish_released: false,
            position: 0,
            view: Arc::new(View::default()),
            events: Arc::new(Vec::new()),
            buffer: VecDeque::new(),
            delivered: 0,
            next_ticket: 0,
            pending: HashMap::new(),
            blocking_pending: 0,
            armed,
            deferred: Vec::new(),
        })
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }
    pub fn status(&self) -> &Status {
        &self.status
    }
    pub fn stop_reason(&self) -> Option<&str> {
        match &self.status {
            Status::Stopped { reason } => Some(reason),
            _ => None,
        }
    }
    /// true once the response finish has been forwarded; a stop is no longer possible.
    pub fn finish_released(&self) -> bool {
        self.finish_released
    }
    /// callbacks still owed: those dispatched and not yet completed, plus end-of-turn
    /// callbacks that have armed and await the finish.
    pub fn pending(&self) -> usize {
        self.pending.len() + self.deferred.len()
    }
    /// the distinct monitor names this session dispatches on, for request opt-in.
    pub fn monitor_names(&self) -> Vec<String> {
        self.monitors.names()
    }

    /// the request this session was opened for. shared, so a host that needs to keep it
    /// past the session clones the handle, not the request.
    pub fn request(&self) -> &Arc<A::Request> {
        &self.request
    }

    /// every event received so far, all monitors, in arrival order -- whether or not a
    /// callback is registered for its monitor.
    pub fn events(&self) -> &[MonitorEvent] {
        &self.events
    }

    /// every rule confirmed to have fired on this session (directly by a probe or
    /// confirmed by its judge), deduplicated and ordered by 1-based `[[rules]]` index.
    pub fn decisions(&self) -> Vec<FiredDecision> {
        self.decisions.lock().unwrap().snapshot()
    }

    /// a fixed view of everything recorded so far: what callbacks receive, available to
    /// the host at any time, including once the session has stopped or failed. a stopped
    /// response keeps the output it withheld; `delivered` marks what the consumer
    /// actually received.
    ///
    /// the view shares the session's record. drop it before feeding the session again:
    /// extending a record that is still held elsewhere copies it.
    pub fn response(&self) -> Response<A::Chunk> {
        Response::new(self.request_id.clone(), self.view.clone(), self.delivered)
    }

    fn ensure_streaming(&self) -> Result<()> {
        match self.status {
            Status::Streaming => Ok(()),
            _ => Err(Error::Closed),
        }
    }

    /// ingest one decoded native chunk.
    pub fn push(&mut self, chunk: A::Chunk) -> Result<Step<A>> {
        self.ensure_streaming()?;
        let mut step = Step::default();
        for chunk in self.parser.parse_message(chunk)? {
            step.merge(self.ingest(chunk)?);
            // an inline stop on a split chunk (e.g. fused content + finish) closes the session.
            if self.status != Status::Streaming {
                break;
            }
        }
        Ok(step)
    }

    fn ingest(&mut self, chunk: A::Chunk) -> Result<Step<A>> {
        let mut step = Step::default();
        match self.adapter.kind(&chunk) {
            // keepalives bypass every hold and are never recorded.
            ChunkKind::Immediate => {
                step.release.push(chunk);
                return Ok(step);
            }
            ChunkKind::Ordered => {
                self.record(&chunk);
                self.buffer.push_back(Held {
                    chunk,
                    segment: false,
                    finish: false,
                });
            }
            ChunkKind::Segment => {
                if self.finished {
                    return Err(Error::Protocol("segment after response finish".into()));
                }
                let position = self.position;
                let mut events = Vec::new();
                for (monitor, value) in self.adapter.monitor_values(&chunk)? {
                    // values are arbitrary finite floats; their scale and meaning are the
                    // engine's, and thresholds are compared in the same units.
                    if monitor.is_empty() || !value.is_finite() {
                        return Err(Error::Protocol(
                            "monitor names must be nonempty and values must be finite".into(),
                        ));
                    }
                    events.push(MonitorEvent {
                        request_id: self.request_id.clone(),
                        monitor,
                        value,
                        position,
                    });
                }
                let finish = self.adapter.finish_reason(&chunk).is_some();
                if finish
                    && (self.adapter.text(&chunk).is_some()
                        || self.adapter.reasoning(&chunk).is_some())
                {
                    return Err(Error::Protocol("finish segment carries content".into()));
                }
                self.position += 1;
                self.finished |= finish;
                self.record(&chunk);
                // buffer before handling events so snapshots count this segment as held.
                self.buffer.push_back(Held {
                    chunk,
                    segment: true,
                    finish,
                });
                let (dispatch, inline_stop) = self.handle_events(events, finish);
                if let Some(stop) = inline_stop {
                    // non-blocking stop still flushes eligible non-finish output while keeping
                    // the finish chunk held so stop replaces it with content_filter.
                    if !stop.blocking {
                        self.release_inner(&mut step.release, false);
                    }
                    step.merge(self.stop(stop.reason)?);
                    return Ok(step);
                }
                step.dispatch = dispatch;
            }
        }
        self.release(&mut step.release);
        Ok(step)
    }

    fn record(&mut self, chunk: &A::Chunk) {
        Arc::make_mut(&mut self.view).push(&self.adapter, chunk.clone());
    }

    /// run inline rules for a segment's `events` and return either an inline stop or the
    /// async callbacks to dispatch (including armed end-of-turn ones when `finish`).
    fn handle_events(
        &mut self,
        events: Vec<MonitorEvent>,
        finish: bool,
    ) -> (Vec<Dispatch<A>>, Option<InlineStop>) {
        // recorded before any early return: the host's view of events is complete even
        // for monitors nothing is registered on.
        let start = self.events.len();
        if !events.is_empty() {
            Arc::make_mut(&mut self.events).extend(events);
        }
        let mut inline_stop: Option<InlineStop> = None;
        let mut segment_blocked = false;
        let mut due = Vec::new();
        let mut arm_deferred = Vec::new();
        let chunk = &self
            .buffer
            .back()
            .expect("segment buffered before handling")
            .chunk;

        for event in &self.events[start..] {
            for (index, registration) in self.monitors.matching(&event.monitor) {
                // thresholds apply before dispatch, for every kind of registration: an
                // event at or below one starts nothing and holds nothing.
                if !registration.fires(event.value) {
                    continue;
                }
                match &registration.handler {
                    Handler::Log => {
                        let span = self.adapter.text(chunk).unwrap_or("");
                        let reasoning = self.adapter.reasoning(chunk).unwrap_or("");
                        tracing::info!(
                            request_id = %event.request_id,
                            monitor = %event.monitor,
                            value = event.value,
                            position = event.position,
                            span = %span,
                            reasoning = %reasoning,
                            "monitor event"
                        );
                        if let Some(rule) = registration.rule {
                            self.decisions.lock().unwrap().record(FiredDecision {
                                rule,
                                monitor: event.monitor.clone(),
                                action: Action::Log,
                            });
                        }
                    }
                    Handler::Stop => {
                        if let Some(rule) = registration.rule {
                            self.decisions.lock().unwrap().record(FiredDecision {
                                rule,
                                monitor: event.monitor.clone(),
                                action: Action::Stop,
                            });
                        }
                        segment_blocked |= registration.blocking;
                        match &mut inline_stop {
                            None => {
                                inline_stop = Some(InlineStop {
                                    reason: format!(
                                        "monitor {} fired ({}) at segment {}",
                                        event.monitor, event.value, event.position
                                    ),
                                    blocking: registration.blocking,
                                });
                            }
                            Some(stop) => stop.blocking |= registration.blocking,
                        }
                    }
                    Handler::Callback(_) => {
                        let Some(rule) = registration.once else {
                            segment_blocked |= registration.blocking;
                            due.push((index, event.clone()));
                            continue;
                        };
                        if self.armed[index] {
                            continue;
                        }
                        self.armed[index] = true;
                        segment_blocked |= registration.blocking;
                        match rule.at {
                            Once::AtFiring => due.push((index, event.clone())),
                            Once::AtEndOfTurn => {
                                arm_deferred.push((index, registration.blocking, event.clone()))
                            }
                        }
                    }
                }
            }
        }
        if let Some(mut stop) = inline_stop {
            stop.blocking |= segment_blocked;
            return (Vec::new(), Some(stop));
        }
        for (index, blocking, event) in arm_deferred {
            // owed from here on, so a blocking one gates this very segment.
            self.blocking_pending += usize::from(blocking);
            self.deferred.push((index, event));
        }
        // the finish completes the turn the armed end-of-turn callbacks were waiting for.
        let deferred = if finish {
            std::mem::take(&mut self.deferred)
        } else {
            Vec::new()
        };
        if due.is_empty() && deferred.is_empty() {
            return (Vec::new(), None);
        }
        // one fixed snapshot per segment, shared by every callback it starts.
        let response = self.response();
        let starting = due
            .into_iter()
            .map(|d| (false, d))
            .chain(deferred.into_iter().map(|d| (true, d)));
        let mut dispatches = Vec::new();
        for (counted, (index, event)) in starting {
            let registration = self.monitors.registration(index);
            let Handler::Callback(callback) = &registration.handler else {
                unreachable!("only callback registrations are dispatched");
            };
            let ticket = Ticket(self.next_ticket);
            self.next_ticket += 1;
            self.pending.insert(ticket, registration.blocking);
            // a deferred callback has counted as owed since it armed.
            if !counted {
                self.blocking_pending += usize::from(registration.blocking);
            }
            dispatches.push(Dispatch {
                ticket,
                blocking: registration.blocking,
                event,
                context: RequestContext {
                    request_id: self.request_id.clone(),
                    request: self.request.clone(),
                    response: response.clone(),
                    events: self.events.clone(),
                    metadata: Default::default(),
                    stop: self.stop.clone(),
                    decisions: self.decisions.clone(),
                    prompt: self.prompt.clone(),
                },
                callback: callback.clone(),
            });
        }
        (dispatches, None)
    }

    /// report a callback's result. an error fails the request.
    ///
    /// hosts must apply any stop the callback requested (via the stop sink) *before*
    /// reporting its completion; otherwise the completion releases the very output the
    /// callback meant to withhold.
    pub fn complete(&mut self, ticket: Ticket, result: Result<()>) -> Result<Step<A>> {
        if self.status != Status::Streaming {
            // completions racing a stop or failure are harmless.
            return Ok(Step::default());
        }
        let Some(blocking) = self.pending.remove(&ticket) else {
            return Err(Error::Configuration(format!(
                "completion for unknown ticket {ticket:?}"
            )));
        };
        self.blocking_pending -= usize::from(blocking);
        if let Err(error) = result {
            self.status = Status::Failed;
            self.decisions.lock().unwrap().freeze();
            self.buffer.clear();
            return Err(error);
        }
        let mut step = Step::default();
        self.release(&mut step.release);
        Ok(step)
    }

    /// stop the response. held and undelivered output is dropped and the binding's
    /// stop output is released. a no-op once the finish has been released.
    pub fn stop(&mut self, reason: impl Into<String>) -> Result<Step<A>> {
        let reason = reason.into();
        if reason.is_empty() {
            return Err(Error::Configuration("stop reason must not be empty".into()));
        }
        if self.status != Status::Streaming || self.finish_released {
            return Ok(Step::default());
        }
        let chunks = self.adapter.make_stopped(&self.response())?;
        if chunks.is_empty() {
            return Err(Error::Protocol("adapter produced no stopped output".into()));
        }
        self.buffer.clear();
        let mut abort: Vec<_> = self.pending.drain().map(|(t, _)| t).collect();
        abort.sort();
        // armed end-of-turn callbacks never started, so there is nothing to abort.
        self.deferred.clear();
        self.blocking_pending = 0;
        self.finish_released = true;
        self.status = Status::Stopped { reason };
        self.decisions.lock().unwrap().freeze();
        Ok(Step {
            release: chunks,
            dispatch: Vec::new(),
            abort,
        })
    }

    /// upstream ended. errors unless the response finished (and, for wire input, the end
    /// marker arrived). held output may still be waiting on callbacks afterwards.
    pub fn end_of_input(&mut self) -> Result<Step<A>> {
        self.ensure_streaming()?;
        if let Some(wire_end) = self.wire_end {
            wire_end(&mut self.parser)?;
        }
        if !self.finished {
            return Err(Error::Protocol(
                "upstream ended before response finish".into(),
            ));
        }
        self.eof = true;
        let mut step = Step::default();
        self.release(&mut step.release);
        Ok(step)
    }

    /// move every chunk the hold policy now permits from the buffer into `release`.
    fn release(&mut self, release: &mut Vec<A::Chunk>) {
        self.release_inner(release, true);
    }

    fn release_inner(&mut self, release: &mut Vec<A::Chunk>, allow_finish: bool) {
        let all_done = self.finished && self.pending.is_empty() && allow_finish;
        if self.blocking_pending > 0 || (self.config.hold == Hold::Full && !all_done) {
            return;
        }
        let mut held_segments = self.buffer.iter().filter(|h| h.segment).count();
        while let Some(head) = self.buffer.front() {
            // the finish waits for every callback, so a late verdict can still stop.
            if head.finish && !all_done {
                break;
            }
            if head.segment
                && !self.finished
                && self.config.hold == Hold::Lookahead
                && held_segments < self.config.lookahead_segments
            {
                break;
            }
            let out = self.buffer.pop_front().unwrap();
            held_segments -= usize::from(out.segment);
            self.finish_released |= out.finish;
            self.delivered += 1;
            release.push(out.chunk);
        }
        if self.eof && self.finish_released && self.buffer.is_empty() {
            self.status = Status::Complete;
            self.decisions.lock().unwrap().freeze();
        }
    }
}

impl<A: StreamAdapter> MonitorSession<A>
where
    A::Parser: WireParser<A::Chunk>,
{
    /// ingest raw wire bytes; the adapter's parser frames and validates them. only
    /// adapters whose carrier has a byte form offer this.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<Step<A>> {
        self.ensure_streaming()?;
        self.wire_end = Some(wire_end::<A::Chunk, A::Parser>);
        let mut step = Step::default();
        for chunk in self.parser.parse(bytes)? {
            step.merge(self.ingest(chunk)?);
            // stop ingesting remaining coalesced chunks once an inline stop closes the session.
            if self.status != Status::Streaming {
                break;
            }
        }
        Ok(step)
    }
}

fn wire_end<C, P: WireParser<C>>(parser: &mut P) -> Result<()> {
    parser.finish()?;
    if !parser.done() {
        return Err(Error::Protocol(
            "upstream ended without its end marker".into(),
        ));
    }
    Ok(())
}
