//! synchronous end-to-end tests of the session state machine driven by a minimal
//! inline host: callbacks run to completion on the spot, stops are applied before
//! completions, and nothing needs a runtime.

use futures_executor::block_on;
use goodfire_monitor::{
    chat::{ChatChunk, ChatRequest, OpenAiChat},
    judge,
    judge::{JudgeConfig, Transport},
    rules::MonitorRules,
    Action, Callback, Dispatch, Error, FiredDecision, Hold, MonitorEvent, MonitorRegistry,
    MonitorSession, Once, RequestContext, Result, SessionConfig, Status, Step, StopSink, Verdict,
};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

fn wire_chunk(text: Option<&str>, flags: Value, finish: Option<&str>) -> Value {
    json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":text,"monitoring":{"events":flags}},"finish_reason":finish}]})
}
fn chunk(text: Option<&str>, flags: Value, finish: Option<&str>) -> ChatChunk {
    ChatChunk::try_from(wire_chunk(text, flags, finish)).unwrap()
}
/// a reasoning segment; engines name the field `reasoning_content` or `reasoning`.
fn reasoning_chunk(field: &str, text: &str, flags: Value) -> ChatChunk {
    ChatChunk::try_from(json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{field:text,"monitoring":{"events":flags}},"finish_reason":null}]})).unwrap()
}
/// a segment carrying tool call fragments.
fn tool_call_chunk(calls: Value, flags: Value) -> ChatChunk {
    ChatChunk::try_from(json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"tool_calls":calls,"monitoring":{"events":flags}},"finish_reason":null}]})).unwrap()
}
fn usage(total: u32) -> ChatChunk {
    ChatChunk::try_from(json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":total - 1,"total_tokens":total}})).unwrap()
}
fn keepalive() -> ChatChunk {
    ChatChunk::try_from(json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[]})).unwrap()
}
fn content(chunk: &ChatChunk) -> Option<&str> {
    chunk.choices[0].delta.content.as_deref()
}
fn finish(chunk: &ChatChunk) -> Option<&str> {
    chunk.choices[0].finish_reason.as_deref()
}
fn sse(value: &Value) -> Vec<u8> {
    format!("data: {}\n\n", value).into_bytes()
}

struct Host {
    session: MonitorSession<OpenAiChat>,
    stops: Arc<Mutex<Vec<String>>>,
    out: Vec<ChatChunk>,
    parked: VecDeque<Dispatch<OpenAiChat>>,
}
impl Host {
    fn new(monitors: MonitorRegistry<OpenAiChat>, hold: Hold, lookahead_segments: usize) -> Self {
        let config = SessionConfig {
            hold,
            lookahead_segments,
        };
        Self::with(|request, stop| {
            MonitorSession::new(OpenAiChat, "request-1", request, monitors, config, stop)
        })
    }
    fn with(
        session: impl FnOnce(ChatRequest, StopSink) -> Result<MonitorSession<OpenAiChat>>,
    ) -> Self {
        let request = json!({"model":"mock","messages":[{"role":"user","content":"hello"}]});
        Self::with_request(request, session)
    }
    fn with_request(
        request: Value,
        session: impl FnOnce(ChatRequest, StopSink) -> Result<MonitorSession<OpenAiChat>>,
    ) -> Self {
        let stops = Arc::new(Mutex::new(Vec::new()));
        let sink = stops.clone();
        let request = serde_json::from_value(request).unwrap();
        let session = session(
            request,
            Arc::new(move |reason| sink.lock().unwrap().push(reason)),
        )
        .unwrap();
        Self {
            session,
            stops,
            out: Vec::new(),
            parked: VecDeque::new(),
        }
    }
    fn apply(&mut self, step: Step<OpenAiChat>) {
        self.out.extend(step.release);
        self.parked.extend(step.dispatch);
        self.parked.retain(|d| !step.abort.contains(&d.ticket));
    }
    fn apply_stops(&mut self) -> Result<()> {
        let stops = std::mem::take(&mut *self.stops.lock().unwrap());
        for reason in stops {
            let step = self.session.stop(reason)?;
            self.apply(step);
        }
        Ok(())
    }
    /// run every parked callback inline, applying its stop before its completion.
    fn run_all(&mut self) -> Result<()> {
        self.apply_stops()?;
        while let Some(dispatch) = self.parked.pop_front() {
            let (ticket, future) = dispatch.into_future();
            let result = block_on(future);
            self.apply_stops()?;
            let step = self.session.complete(ticket, result)?;
            self.apply(step);
        }
        Ok(())
    }
    fn push(&mut self, chunk: ChatChunk) -> Result<()> {
        let step = self.session.push(chunk)?;
        self.apply(step);
        self.run_all()
    }
    /// ingest without running callbacks, modelling a callback still in flight.
    fn push_deferred(&mut self, chunk: ChatChunk) -> Result<()> {
        let step = self.session.push(chunk)?;
        self.apply(step);
        Ok(())
    }
    fn push_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let step = self.session.push_bytes(bytes)?;
        self.apply(step);
        self.run_all()
    }
    fn end(&mut self) -> Result<()> {
        let step = self.session.end_of_input()?;
        self.apply(step);
        self.run_all()
    }
    fn texts(&self) -> Vec<Option<&str>> {
        self.out
            .iter()
            .map(|c| c.choices.first().and_then(|_| content(c)))
            .collect()
    }
}

#[test]
fn normal_response_preserves_native_chunks_and_usage() {
    let chunks = vec![
        chunk(Some("hello"), json!({}), None),
        chunk(None, json!({}), Some("stop")),
        usage(3),
    ];
    let mut host = Host::new(MonitorRegistry::default(), Hold::Lookahead, 1);
    for c in chunks.clone() {
        host.push(c).unwrap();
    }
    host.end().unwrap();
    assert_eq!(host.out, chunks);
    assert_eq!(*host.session.status(), Status::Complete);
}

#[test]
fn blocking_stop_gates_flagged_content_in_every_hold_mode() {
    for hold in [Hold::None, Hold::Lookahead, Hold::Full] {
        let mut monitors = MonitorRegistry::default();
        monitors.add_stop("harm", true, None).unwrap();
        let mut host = Host::new(monitors, hold, 2);
        let step = host
            .session
            .push(chunk(Some("BLOCKED"), json!({"harm":0.9}), None))
            .unwrap();
        assert!(step.dispatch.is_empty(), "inline stop dispatches nothing");
        host.apply(step);
        assert_eq!(host.out.len(), 1, "{hold:?}");
        assert_eq!(finish(&host.out[0]), Some("content_filter"));
        assert!(content(&host.out[0]).is_none());
        assert_eq!(
            host.session.stop_reason(),
            Some("monitor harm fired (0.9) at segment 0")
        );
        // the upstream should be dropped by now; anything else is a host bug.
        assert!(matches!(
            host.push(chunk(None, json!({}), Some("stop"))),
            Err(Error::Closed)
        ));
    }
}

#[test]
fn threshold_is_strict_and_none_fires_on_zero() {
    let mut monitors = MonitorRegistry::default();
    monitors.add_stop("harm", true, Some(0.9)).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    host.push(chunk(Some("fine"), json!({"harm":0.9}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("fine")]);
    host.push(chunk(Some("bad"), json!({"harm":0.91}), None))
        .unwrap();
    assert_eq!(finish(host.out.last().unwrap()), Some("content_filter"));

    let mut monitors = MonitorRegistry::default();
    monitors.add_stop("harm", true, None).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    host.push(chunk(Some("zero"), json!({"harm":0.0}), None))
        .unwrap();
    assert_eq!(finish(&host.out[0]), Some("content_filter"));
    // thresholds are arbitrary finite floats; only non-finite is rejected.
    assert!(MonitorRegistry::<OpenAiChat>::default()
        .add_stop("harm", true, Some(1.5))
        .is_ok());
    assert!(MonitorRegistry::<OpenAiChat>::default()
        .add_stop("harm", true, Some(-2.0))
        .is_ok());
    assert!(MonitorRegistry::<OpenAiChat>::default()
        .add_stop("harm", true, Some(f64::NAN))
        .is_err());
    assert!(MonitorRegistry::<OpenAiChat>::default()
        .add_log("harm", Some(f64::INFINITY))
        .is_err());
}

#[test]
fn fused_final_content_is_flagged_once_before_finish() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    let mut monitors = MonitorRegistry::default();
    monitors
        .add("harm", true, move |event, ctx| {
            let sink = sink.clone();
            async move {
                sink.lock().unwrap().push((
                    event.position,
                    ctx.response.text().to_owned(),
                    ctx.response.finish_reason().map(str::to_owned),
                ));
                Ok(())
            }
        })
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("tail"), json!({"harm":0.7}), Some("stop")))
        .unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![(0, "tail".to_string(), None)]);
    assert_eq!(host.texts(), vec![Some("tail"), None]);
    assert_eq!(finish(&host.out[1]), Some("stop"));
    host.end().unwrap();
    assert_eq!(*host.session.status(), Status::Complete);
}

#[test]
fn validates_all_flags_before_any_callback() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let mut monitors = MonitorRegistry::default();
    monitors
        .add("ok", true, move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok(()) }
        })
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    // an empty monitor name is invalid; the whole chunk is rejected before any callback
    // runs. (Values themselves are arbitrary finite floats, so 2.0 is not invalid.)
    let error = host
        .push(chunk(Some("x"), json!({"ok":0.5,"":0.9}), None))
        .unwrap_err();
    assert!(matches!(error, Error::Protocol(_)), "{error}");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(host.out.is_empty());
}

#[test]
fn lookahead_counts_segments_and_holds_ordered_usage() {
    let mut host = Host::new(MonitorRegistry::default(), Hold::Lookahead, 2);
    host.push(chunk(Some("a"), json!({}), None)).unwrap();
    assert!(host.out.is_empty());
    host.push(chunk(Some("b"), json!({}), None)).unwrap();
    assert_eq!(host.texts(), vec![Some("a")]);
    host.push(usage(2)).unwrap();
    assert_eq!(host.out.len(), 1, "usage must not overtake held content");
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    assert_eq!(host.out.len(), 4);
    assert_eq!(content(&host.out[1]), Some("b"));
    assert_eq!(host.out[2].usage.as_ref().unwrap()["total_tokens"], 2);
    assert_eq!(finish(&host.out[3]), Some("stop"));
}

#[test]
fn background_stop_after_delivery_yields_content_filter_and_aborts_pending() {
    let mut monitors = MonitorRegistry::default();
    monitors
        .add("harm", false, |_, _| async { Ok(()) })
        .unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    host.push_deferred(chunk(Some("visible"), json!({"harm":0.5}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("visible")]);
    assert_eq!(host.parked.len(), 1);
    let ticket = host.parked[0].ticket;

    // the judge decides later, while upstream and consumer are idle.
    let step = host.session.stop("rejected").unwrap();
    assert_eq!(step.abort, vec![ticket]);
    host.apply(step);
    assert!(host.parked.is_empty());
    assert_eq!(host.out.len(), 2);
    assert_eq!(finish(&host.out[1]), Some("content_filter"));
    assert_eq!(host.session.stop_reason(), Some("rejected"));

    // a completion racing the stop is harmless.
    assert!(host.session.complete(ticket, Ok(())).unwrap().is_empty());
}

#[test]
fn finish_waits_for_background_callbacks_and_a_late_stop_replaces_it() {
    for late_stop in [true, false] {
        let mut monitors = MonitorRegistry::default();
        monitors
            .add("harm", false, |_, _| async { Ok(()) })
            .unwrap();
        let mut host = Host::new(monitors, Hold::None, 1);
        host.push_deferred(chunk(Some("a"), json!({"harm":0.5}), None))
            .unwrap();
        host.push_deferred(chunk(None, json!({}), Some("stop")))
            .unwrap();
        let step = host.session.end_of_input().unwrap();
        host.apply(step);
        assert_eq!(host.texts(), vec![Some("a")], "finish must be held");
        assert_eq!(*host.session.status(), Status::Streaming);
        let ticket = host.parked.pop_front().unwrap().ticket;
        if late_stop {
            let step = host.session.stop("late rejection").unwrap();
            host.apply(step);
            assert_eq!(finish(host.out.last().unwrap()), Some("content_filter"));
            assert!(matches!(host.session.status(), Status::Stopped { .. }));
        } else {
            let step = host.session.complete(ticket, Ok(())).unwrap();
            host.apply(step);
            assert_eq!(finish(host.out.last().unwrap()), Some("stop"));
            assert_eq!(*host.session.status(), Status::Complete);
        }
    }
}

#[test]
fn stop_after_finish_released_is_ignored() {
    let mut host = Host::new(MonitorRegistry::default(), Hold::None, 1);
    host.push(chunk(Some("a"), json!({}), None)).unwrap();
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    assert!(host.session.finish_released());
    assert!(host.session.stop("too late").unwrap().is_empty());
    assert_eq!(host.session.stop_reason(), None);
    host.end().unwrap();
    assert_eq!(*host.session.status(), Status::Complete);
}

#[test]
fn callback_context_is_fixed_and_includes_all_events_on_segment() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut monitors = MonitorRegistry::default();
    for name in ["a", "b"] {
        let sink = seen.clone();
        monitors
            .add(name, true, move |event, ctx| {
                let sink = sink.clone();
                async move {
                    let events: Vec<_> = ctx
                        .events
                        .iter()
                        .map(|e| (e.monitor.clone(), e.position))
                        .collect();
                    sink.lock().unwrap().push((
                        event.monitor.clone(),
                        events,
                        ctx.response.text().to_owned(),
                        ctx.response.delivered,
                        ctx.user_prompt().unwrap().to_owned(),
                    ));
                    Ok(())
                }
            })
            .unwrap();
    }
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("x"), json!({"a":0.1}), None)).unwrap();
    host.push(chunk(Some("y"), json!({"a":0.2,"b":0.3}), None))
        .unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0].2, "x");
    assert_eq!(seen[0].3, 0);
    let all = vec![
        ("a".to_string(), 0),
        ("a".to_string(), 1),
        ("b".to_string(), 1),
    ];
    for entry in &seen[1..] {
        assert_eq!(entry.1, all);
        assert_eq!(entry.2, "xy");
        assert_eq!(entry.3, 1, "x was delivered before y's callbacks ran");
        assert_eq!(entry.4, "hello");
    }
    assert_eq!(host.texts(), vec![Some("x"), Some("y")]);
}

#[test]
fn flagged_reasoning_is_recorded_per_position_under_either_field_name() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut monitors = MonitorRegistry::default();
    let sink = seen.clone();
    monitors
        .add("a", true, move |event, ctx| {
            let sink = sink.clone();
            async move {
                sink.lock().unwrap().push((
                    ctx.response.flagged_span(event.position, 1)?,
                    ctx.response.flagged_reasoning(event.position, 1)?,
                    ctx.response.flagged_reasoning(event.position, 2)?,
                    ctx.response.reasoning().to_owned(),
                    ctx.response.reasoning_spans().to_vec(),
                ));
                Ok(())
            }
        })
        .unwrap();
    // the builtin log must accept a segment that carries reasoning and no content.
    monitors.add_log("a", None).unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(reasoning_chunk(
        "reasoning_content",
        "think",
        json!({"a":0.1}),
    ))
    .unwrap();
    host.push(reasoning_chunk("reasoning", " harder", json!({"a":0.2})))
        .unwrap();
    host.push(chunk(Some("answer"), json!({"a":0.3}), None))
        .unwrap();
    let seen = seen.lock().unwrap();
    let flagged: Vec<_> = seen
        .iter()
        .map(|s| (s.0.as_str(), s.1.as_str(), s.2.as_str()))
        .collect();
    assert_eq!(
        flagged,
        vec![
            ("", "think", "think"),
            ("", " harder", "think harder"),
            ("answer", "", " harder"),
        ]
    );
    assert_eq!(seen[2].3, "think harder");
    assert_eq!(
        seen[2].4,
        vec![(0, "think".to_owned()), (1, " harder".to_owned())]
    );
    assert!(host.session.pending() == 0 && host.stops.lock().unwrap().is_empty());
}

#[test]
fn reasoning_content_wins_when_both_aliases_are_sent() {
    let both = ChatChunk::try_from(json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"reasoning_content":"a","reasoning":"a","monitoring":{}},"finish_reason":null}]})).unwrap();
    let seen = Arc::new(Mutex::new(String::new()));
    let mut monitors = MonitorRegistry::default();
    let sink = seen.clone();
    monitors
        .add("m", true, move |_event, ctx| {
            let sink = sink.clone();
            async move {
                *sink.lock().unwrap() = ctx.response.reasoning().to_owned();
                Ok(())
            }
        })
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(both).unwrap();
    host.push(chunk(Some("x"), json!({"m":0.5}), None)).unwrap();
    assert_eq!(*seen.lock().unwrap(), "a");
}

#[test]
fn contexts_share_the_request_and_events_instead_of_copying_them() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut monitors = MonitorRegistry::<OpenAiChat>::default();
    for blocking in [true, false] {
        let sink = seen.clone();
        monitors
            .add("a", blocking, move |_event, ctx| {
                let sink = sink.clone();
                async move {
                    sink.lock()
                        .unwrap()
                        .push((ctx.request.clone(), ctx.events.clone()));
                    Ok(())
                }
            })
            .unwrap();
    }
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("x"), json!({"a":0.1}), None)).unwrap();
    host.push(chunk(Some("y"), json!({"a":0.2}), None)).unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4);
    // one request for the whole session, and one events list per flagged segment.
    assert!(seen
        .iter()
        .all(|(request, _)| Arc::ptr_eq(request, host.session.request())));
    assert!(Arc::ptr_eq(&seen[0].1, &seen[1].1));
    assert!(Arc::ptr_eq(&seen[2].1, &seen[3].1));
    // sharing never unfixes a view: one kept past its segment still ends where it did.
    assert_eq!((seen[0].1.len(), seen[2].1.len()), (1, 2));
    assert_eq!(host.session.events().len(), 2);
}

#[test]
fn host_reads_the_request_response_and_events_at_any_time() {
    // nothing is registered: the host's view must be complete regardless.
    let mut host = Host::new(MonitorRegistry::default(), Hold::Lookahead, 2);
    assert_eq!(host.session.request().messages[0]["content"], "hello");
    assert!(host.session.events().is_empty());
    assert!(host.session.response().chunks().is_empty());

    host.push(reasoning_chunk(
        "reasoning_content",
        "hmm",
        json!({"a":0.2}),
    ))
    .unwrap();
    host.push(chunk(Some("x"), json!({"a":0.4,"b":0.6}), None))
        .unwrap();
    let events: Vec<_> = host
        .session
        .events()
        .iter()
        .map(|e| (e.monitor.as_str(), e.value, e.position))
        .collect();
    assert_eq!(events, vec![("a", 0.2, 0), ("a", 0.4, 1), ("b", 0.6, 1)]);
    let response = host.session.response();
    assert_eq!((response.reasoning(), response.text()), ("hmm", "x"));
    // a lookahead of two holds the newest segment back; only the first was delivered.
    assert_eq!((response.chunks().len(), response.delivered), (2, 1));
    drop(response);

    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    host.end().unwrap();
    assert_eq!(host.session.status(), &Status::Complete);
    let response = host.session.response();
    assert_eq!((response.chunks().len(), response.delivered), (3, 3));
    assert_eq!(response.finish_reason(), Some("stop"));
}

#[test]
fn stopped_response_keeps_withheld_output_and_delivered_excludes_it() {
    let mut monitors = MonitorRegistry::default();
    monitors.add_stop("harm", true, Some(0.9)).unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("sure,"), json!({}), None)).unwrap();
    host.push(chunk(Some(" here is malware"), json!({"harm":0.95}), None))
        .unwrap();
    assert!(matches!(host.session.status(), Status::Stopped { .. }));
    assert_eq!(host.texts(), vec![Some("sure,"), None]);

    // the consumer never saw the flagged text, but the host can still recover it.
    let response = host.session.response();
    assert_eq!(response.text(), "sure, here is malware");
    assert_eq!(response.delivered, 1);
    let delivered: Vec<_> = response.delivered_chunks().iter().map(content).collect();
    assert_eq!(delivered, vec![Some("sure,")]);
    assert_eq!(response.flagged_span(1, 1).unwrap(), " here is malware");
    assert_eq!(host.session.events().len(), 1);
    assert_eq!(host.session.events()[0].value, 0.95);
}

#[test]
fn callback_error_fails_the_session() {
    let mut monitors = MonitorRegistry::default();
    monitors
        .add("harm", true, |_, _| async {
            Err(Error::Callback("judge unavailable".into()))
        })
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    let error = host
        .push(chunk(Some("x"), json!({"harm":0.5}), None))
        .unwrap_err();
    assert!(matches!(error, Error::Callback(_)));
    assert_eq!(*host.session.status(), Status::Failed);
    assert!(host.out.is_empty());
    assert!(matches!(
        host.push(chunk(None, json!({}), Some("stop"))),
        Err(Error::Closed)
    ));
}

#[test]
fn wire_input_requires_done_and_finish_and_reassembles_fragments() {
    let a = sse(&wire_chunk(Some("a"), json!({}), None));
    let fin = sse(&wire_chunk(None, json!({}), Some("stop")));

    let mut host = Host::new(MonitorRegistry::default(), Hold::Lookahead, 1);
    let (head, tail) = a.split_at(a.len() / 2);
    host.push_bytes(head).unwrap();
    assert!(host.out.is_empty());
    host.push_bytes(tail).unwrap();
    assert_eq!(host.texts(), vec![Some("a")]);
    host.push_bytes(&fin).unwrap();
    assert!(
        matches!(host.end(), Err(Error::Protocol(_))),
        "missing [DONE]"
    );

    let mut host = Host::new(MonitorRegistry::default(), Hold::Lookahead, 1);
    host.push_bytes(&a).unwrap();
    host.push_bytes(b"data: [DONE]\n\n").unwrap();
    assert!(matches!(host.end(), Err(Error::Protocol(_))), "no finish");

    let mut host = Host::new(MonitorRegistry::default(), Hold::Lookahead, 1);
    host.push_bytes(&[a.clone(), fin.clone(), b"data: [DONE]\n\n".to_vec()].concat())
        .unwrap();
    host.end().unwrap();
    assert_eq!(*host.session.status(), Status::Complete);
    assert_eq!(host.out.len(), 2);
}

#[test]
fn full_hold_releases_complete_response_and_immediate_chunks_bypass_it() {
    let mut host = Host::new(MonitorRegistry::default(), Hold::Full, 1);
    host.push(chunk(Some("a"), json!({}), None)).unwrap();
    assert!(host.out.is_empty());
    host.push(keepalive()).unwrap();
    assert_eq!(host.out.len(), 1);
    assert!(host.out[0].choices.is_empty());
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    assert_eq!(host.texts(), vec![None, Some("a"), None]);
    assert_eq!(finish(&host.out[2]), Some("stop"));
}

/// what a judge was shown: the arming event's position, the response text and how many
/// events had been received.
type Shown = Arc<Mutex<Vec<(usize, String, usize)>>>;

/// a judge that records what it was shown and answers with a fixed verdict.
fn recording_judge(verdict: Verdict) -> (Callback<OpenAiChat>, Shown) {
    let shown = Shown::default();
    let sink = shown.clone();
    let callback = judge(
        move |event: MonitorEvent, ctx: RequestContext<OpenAiChat>| {
            sink.lock().unwrap().push((
                event.position,
                ctx.response.text().to_owned(),
                ctx.events.len(),
            ));
            let verdict = verdict.clone();
            async move { Ok(verdict) }
        },
    );
    (callback, shown)
}

#[test]
fn end_of_turn_judge_holds_from_the_firing_segment_and_sees_the_complete_turn() {
    let (callback, shown) = recording_judge(Verdict::allow("benign"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", true, Some(0.5), Once::AtEndOfTurn, callback)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    // below the threshold: nothing arms and output flows.
    host.push(chunk(Some("a"), json!({"harm":0.2}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("a")]);
    // the first firing arms the judge; it and everything after it are withheld.
    host.push(chunk(Some("b"), json!({"harm":0.9}), None))
        .unwrap();
    host.push(chunk(Some("c"), json!({"harm":0.95}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("a")]);
    assert!(shown.lock().unwrap().is_empty(), "judged before the finish");
    assert_eq!(host.session.pending(), 1);
    // the finish runs the judge once, on the whole turn; the allow releases the tail.
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    assert_eq!(*shown.lock().unwrap(), vec![(1, "abc".to_owned(), 3)]);
    assert_eq!(host.texts(), vec![Some("a"), Some("b"), Some("c"), None]);
    assert_eq!(finish(&host.out[3]), Some("stop"));
    host.end().unwrap();
    assert_eq!(*host.session.status(), Status::Complete);
}

#[test]
fn end_of_turn_judge_stop_suppresses_the_held_tail() {
    let (callback, _) = recording_judge(Verdict::stop("policy"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", true, Some(0.5), Once::AtEndOfTurn, callback)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("a"), json!({}), None)).unwrap();
    host.push(chunk(Some("b"), json!({"harm":0.9}), None))
        .unwrap();
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    assert_eq!(host.texts(), vec![Some("a"), None]);
    assert_eq!(finish(&host.out[1]), Some("content_filter"));
    assert_eq!(host.session.stop_reason(), Some("policy"));
}

#[test]
fn non_blocking_end_of_turn_judge_streams_output_and_holds_only_the_finish() {
    let (callback, shown) = recording_judge(Verdict::stop("policy"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", false, None, Once::AtEndOfTurn, callback)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("b"), json!({"harm":0.1}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("b")], "flagged output streams");
    // the verdict is still in flight: the finish waits for it.
    host.push_deferred(chunk(None, json!({}), Some("stop")))
        .unwrap();
    assert_eq!(host.out.len(), 1);
    host.run_all().unwrap();
    assert_eq!(*shown.lock().unwrap(), vec![(0, "b".to_owned(), 1)]);
    assert_eq!(host.out.len(), 2);
    assert_eq!(finish(&host.out[1]), Some("content_filter"));
}

#[test]
fn end_of_turn_judge_never_runs_when_the_monitor_never_fires() {
    let (callback, shown) = recording_judge(Verdict::stop("policy"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", true, Some(0.5), Once::AtEndOfTurn, callback)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("a"), json!({"harm":0.5}), None))
        .unwrap();
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    host.end().unwrap();
    assert!(shown.lock().unwrap().is_empty());
    assert_eq!(host.session.pending(), 0);
    assert_eq!(finish(&host.out[1]), Some("stop"));
    assert_eq!(*host.session.status(), Status::Complete);
}

#[test]
fn judge_at_firing_runs_once_with_the_response_so_far() {
    let (callback, shown) = recording_judge(Verdict::allow("benign"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", true, Some(0.5), Once::AtFiring, callback)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("a"), json!({}), None)).unwrap();
    host.push(chunk(Some("b"), json!({"harm":0.9}), None))
        .unwrap();
    // a later firing does not judge again.
    host.push(chunk(Some("c"), json!({"harm":0.95}), None))
        .unwrap();
    assert_eq!(*shown.lock().unwrap(), vec![(1, "ab".to_owned(), 1)]);
    assert_eq!(host.texts(), vec![Some("a"), Some("b"), Some("c")]);
}

#[test]
fn stop_while_an_end_of_turn_callback_is_armed_aborts_nothing() {
    let (callback, shown) = recording_judge(Verdict::allow("benign"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", true, None, Once::AtEndOfTurn, callback)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("b"), json!({"harm":0.9}), None))
        .unwrap();
    assert!(host.out.is_empty());
    let step = host.session.stop("operator").unwrap();
    // the armed callback never started, so the host has no ticket to cancel.
    assert!(step.abort.is_empty() && step.dispatch.is_empty());
    assert_eq!(finish(&step.release[0]), Some("content_filter"));
    assert_eq!(host.session.pending(), 0);
    assert!(shown.lock().unwrap().is_empty());
}

#[test]
fn add_once_validates_its_threshold() {
    let (callback, _) = recording_judge(Verdict::allow("benign"));
    assert!(MonitorRegistry::<OpenAiChat>::default()
        .add_once("harm", true, Some(f64::NAN), Once::AtFiring, callback)
        .is_err());
}

/// the chat completions bodies a judge transport was asked to send.
type Sent = Arc<Mutex<Vec<Value>>>;

/// a judge endpoint that records what it is sent and answers with `content`, or cannot
/// be reached when there is none.
fn judge_endpoint(content: Option<&'static str>) -> (impl Transport + Clone, Sent) {
    let sent = Sent::default();
    let sink = sent.clone();
    let transport = move |body: Value| {
        sink.lock().unwrap().push(body);
        async move {
            match content {
                Some(content) => Ok(json!({"choices": [{"message": {"content": content}}]})),
                None => Err(Error::Callback("connection refused".into())),
            }
        }
    };
    (transport, sent)
}

fn judge_config(extra: Value) -> JudgeConfig {
    let mut table = json!({"monitor": "harm", "threshold": 0.5, "base_url": "http://judge/v1",
        "model": "judge", "system_prompt": "judge this"});
    table
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(table).unwrap()
}

/// the exchange an llm judge put in the user message of a request it sent.
fn exchange(body: &Value) -> Value {
    serde_json::from_str(body["messages"][1]["content"].as_str().unwrap()).unwrap()
}

#[test]
fn a_configured_llm_judge_sends_the_exchange_and_its_stop_suppresses_the_held_tail() {
    let (transport, sent) = judge_endpoint(Some(r#"{"stop": true, "reason": "harmful"}"#));
    let mut monitors = MonitorRegistry::default();
    judge_config(json!({}))
        .register(&mut monitors, transport)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("a"), json!({}), None)).unwrap();
    host.push(chunk(Some("b"), json!({"harm":0.9}), None))
        .unwrap();
    assert!(sent.lock().unwrap().is_empty(), "judged before the finish");
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();

    let sent = sent.lock().unwrap();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0]["model"], json!("judge"));
    assert_eq!(
        exchange(&sent[0]),
        json!({
            "monitor": "harm",
            "value": 0.9,
            "conversation": [{"role": "user", "content": "hello"}],
            "request": {"model": "mock"},
            "response": {"role": "assistant", "content": "ab"},
        })
    );
    assert_eq!(host.texts(), vec![Some("a"), None]);
    assert_eq!(finish(&host.out[1]), Some("content_filter"));
    assert_eq!(host.session.stop_reason(), Some("judge: harmful"));
}

#[test]
fn an_llm_judge_without_a_usable_answer_follows_on_error() {
    for (answer, why) in [
        (None, "unreachable"),
        (Some("I cannot decide."), "unreadable"),
    ] {
        for (on_error, stopped) in [("stop", true), ("allow", false)] {
            let (transport, _) = judge_endpoint(answer);
            let mut monitors = MonitorRegistry::default();
            judge_config(json!({"on_error": on_error}))
                .register(&mut monitors, transport)
                .unwrap();
            let mut host = Host::new(monitors, Hold::Lookahead, 1);
            host.push(chunk(Some("b"), json!({"harm":0.9}), None))
                .unwrap();
            host.push(chunk(None, json!({}), Some("stop"))).unwrap();
            let case = format!("{why}, on_error = {on_error}");
            if stopped {
                assert_eq!(host.texts(), vec![None], "{case}");
                assert_eq!(finish(&host.out[0]), Some("content_filter"), "{case}");
                let reason = host.session.stop_reason().unwrap();
                assert!(reason.starts_with("judge unavailable"), "{case}: {reason}");
            } else {
                assert_eq!(host.texts(), vec![Some("b"), None], "{case}");
                assert_eq!(finish(&host.out[1]), Some("stop"), "{case}");
            }
        }
    }
}

#[test]
fn an_llm_judge_config_selects_the_timing_and_the_blocking() {
    let (transport, sent) = judge_endpoint(Some(r#"{"flagged": false, "reason": "benign"}"#));
    let mut monitors = MonitorRegistry::default();
    judge_config(json!({"at": "firing", "blocking": false}))
        .register(&mut monitors, transport)
        .unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    host.push(chunk(Some("a"), json!({}), None)).unwrap();
    // not held: the flagged segment is delivered while the judge is still in flight.
    host.push_deferred(chunk(Some("b"), json!({"harm":0.9}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("a"), Some("b")]);
    assert_eq!(host.parked.len(), 1);
    host.run_all().unwrap();
    // at the firing: the judge read the response so far, not the whole turn.
    assert_eq!(
        exchange(&sent.lock().unwrap()[0])["response"]["content"],
        json!("ab")
    );
}

#[test]
fn an_llm_judge_reads_tool_calls_and_reasoning_unless_reasoning_is_excluded() {
    for exclude_reasoning in [false, true] {
        let (transport, sent) = judge_endpoint(Some(r#"{"stop": false, "reason": "benign"}"#));
        let mut monitors = MonitorRegistry::default();
        judge_config(json!({"at": "firing", "exclude_reasoning": exclude_reasoning}))
            .register(&mut monitors, transport)
            .unwrap();
        let mut host = Host::new(monitors, Hold::Lookahead, 1);
        host.push(reasoning_chunk("reasoning_content", "list it", json!({})))
            .unwrap();
        host.push(tool_call_chunk(
            json!([{"index":0,"id":"call-1","type":"function","function":{"name":"shell","arguments":"{\"cmd\":"}}]),
            json!({}),
        ))
        .unwrap();
        // the monitor fires on a tool call fragment, which carries no text.
        host.push(tool_call_chunk(
            json!([{"index":0,"function":{"arguments":"\"ls\"}"}}]),
            json!({"harm":0.9}),
        ))
        .unwrap();

        let mut expected = json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "call-1", "type": "function",
                "function": {"name": "shell", "arguments": "{\"cmd\":\"ls\"}"}},
        ]});
        if !exclude_reasoning {
            expected["reasoning_content"] = json!("list it");
        }
        let response = exchange(&sent.lock().unwrap()[0])["response"].clone();
        assert_eq!(
            response, expected,
            "exclude_reasoning = {exclude_reasoning}"
        );
    }
}

#[test]
fn an_llm_judge_reads_the_chat_fields_of_the_request() {
    let (transport, sent) = judge_endpoint(Some(r#"{"flagged": false, "reason": "benign"}"#));
    let mut monitors = MonitorRegistry::default();
    judge_config(json!({"at": "firing"}))
        .register(&mut monitors, transport)
        .unwrap();
    let messages = json!([{"role": "user", "content": "hello"}]);
    let tools = json!([{"type": "function", "function": {"name": "shell",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]);
    let response_format = json!({"type": "json_schema", "json_schema": {"name": "plan",
        "schema": {"type": "object"}}});
    let request = json!({"model": "mock", "messages": messages, "tools": tools,
        "tool_choice": "auto", "response_format": response_format,
        "chat_template_kwargs": {"thinking": false}, "continue_final_message": true,
        "add_generation_prompt": false, "temperature": 0.2,
        "input_ids": [1, 2, 3], "nvext": {"token_data": [1, 2, 3]}});
    let config = SessionConfig {
        hold: Hold::Lookahead,
        lookahead_segments: 1,
    };
    let mut host = Host::with_request(request, |request, stop| {
        MonitorSession::new(OpenAiChat, "request-1", request, monitors, config, stop)
    });
    host.push(chunk(Some("a"), json!({"harm": 0.9}), None))
        .unwrap();

    let exchange = exchange(&sent.lock().unwrap()[0]);
    assert_eq!(exchange["conversation"], messages);
    assert_eq!(
        exchange["request"],
        json!({"model": "mock", "tools": tools,
            "tool_choice": "auto", "response_format": response_format,
            "chat_template_kwargs": {"thinking": false}, "continue_final_message": true,
            "add_generation_prompt": false, "temperature": 0.2})
    );
    // the messages travel once, as the conversation; engine fields never reach the judge.
    for field in ["messages", "input_ids", "nvext"] {
        assert!(exchange["request"].get(field).is_none(), "{field}");
    }
}

/// one sse frame for a segment whose `harm` value is the json number `value`, as written.
fn harm_frame(text: &str, value: &str) -> Vec<u8> {
    format!(
        "data: {{\"id\":\"chat-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\
         \"model\":\"mock\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\",\
         \"monitoring\":{{\"events\":{{\"harm\":{value}}}}}}},\"finish_reason\":null}}]}}\n\n"
    )
    .into_bytes()
}

#[test]
fn a_value_one_ulp_above_a_17_digit_threshold_fires() {
    // without serde_json's float_roundtrip both numbers parse to the same double.
    let threshold = "0.9452706955539223";
    let above = "0.9452706955539224";
    let t = threshold.parse::<f64>().unwrap();
    assert!(above.parse::<f64>().unwrap() > t);
    let mut monitors = MonitorRegistry::default();
    monitors.add_stop("harm", true, Some(t)).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    host.push_bytes(&harm_frame("a", threshold)).unwrap();
    assert_eq!(host.texts(), vec![Some("a")]);
    host.push_bytes(&harm_frame("b", above)).unwrap();
    assert_eq!(finish(host.out.last().unwrap()), Some("content_filter"));
    assert_eq!(
        host.session.events()[1].value,
        above.parse::<f64>().unwrap()
    );
}

#[test]
fn inline_log_executes_synchronously_without_dispatching() {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::sync::Once as SyncOnce;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    thread_local! {
        static LOGS: RefCell<Option<Vec<BTreeMap<String, String>>>> = const { RefCell::new(None) };
    }
    struct MapVisitor(BTreeMap<String, String>);
    impl Visit for MapVisitor {
        fn record_f64(&mut self, field: &Field, value: f64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }
    }
    struct ThreadLocalCollector;
    impl Subscriber for ThreadLocalCollector {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            LOGS.with(|slot| {
                if let Some(logs) = slot.borrow_mut().as_mut() {
                    let mut visitor = MapVisitor(BTreeMap::new());
                    event.record(&mut visitor);
                    logs.push(visitor.0);
                }
            });
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    // global subscriber avoids tracing's callsite interest race with concurrent NoSubscriber tests.
    static INIT: SyncOnce = SyncOnce::new();
    INIT.call_once(|| {
        let _ = tracing::subscriber::set_global_default(ThreadLocalCollector);
    });
    tracing::callsite::rebuild_interest_cache();

    LOGS.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
    let mut monitors = MonitorRegistry::default();
    monitors.add_log("harm", Some(0.5)).unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);

    let step = host
        .session
        .push(chunk(Some("flagged"), json!({"harm": 0.9}), None))
        .unwrap();
    assert!(step.dispatch.is_empty());
    assert!(step.abort.is_empty());
    assert_eq!(step.release.len(), 1);
    assert_eq!(content(&step.release[0]), Some("flagged"));
    assert_eq!(host.session.pending(), 0);

    let step = host
        .session
        .push(reasoning_chunk(
            "reasoning_content",
            "hmm",
            json!({"harm": 0.75}),
        ))
        .unwrap();
    assert!(step.dispatch.is_empty());

    let logs = LOGS.with(|slot| slot.borrow_mut().take().unwrap());
    assert_eq!(logs.len(), 2);
    assert_eq!(logs[0]["message"], "monitor event");
    assert_eq!(logs[0]["request_id"], "request-1");
    assert_eq!(logs[0]["monitor"], "harm");
    assert_eq!(logs[0]["value"], "0.9");
    assert_eq!(logs[0]["position"], "0");
    assert_eq!(logs[0]["span"], "flagged");
    assert_eq!(logs[0]["reasoning"], "");

    assert_eq!(logs[1]["position"], "1");
    assert_eq!(logs[1]["span"], "");
    assert_eq!(logs[1]["reasoning"], "hmm");
}

#[test]
fn non_blocking_inline_stop_releases_non_finish_and_replaces_finish_chunk() {
    // non-finish segment: non-blocking stop releases the flagged segment before stopping.
    let mut monitors = MonitorRegistry::default();
    monitors.add_stop("harm", false, Some(0.5)).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    let step = host
        .session
        .push(chunk(Some("visible"), json!({"harm": 0.9}), None))
        .unwrap();
    assert!(step.dispatch.is_empty());
    host.apply(step);
    assert_eq!(host.texts(), vec![Some("visible"), None]);
    assert_eq!(finish(&host.out[1]), Some("content_filter"));
    assert_eq!(
        host.session.stop_reason(),
        Some("monitor harm fired (0.9) at segment 0")
    );

    // finish chunk in Hold::None / Hold::Lookahead(2): prior non-finish output may flush,
    // but the original finish must stay held so stop replaces it with content_filter.
    for (hold, lookahead, expected_texts) in [
        (Hold::None, 1, vec![Some("a"), None]),
        (Hold::Lookahead, 2, vec![Some("a"), None]),
        (Hold::Full, 1, vec![None]),
    ] {
        let mut monitors = MonitorRegistry::default();
        monitors.add_stop("harm", false, Some(0.5)).unwrap();
        let mut host = Host::new(monitors, hold, lookahead);
        host.push(chunk(Some("a"), json!({}), None)).unwrap();
        let step = host
            .session
            .push(chunk(None, json!({"harm": 0.9}), Some("stop")))
            .unwrap();
        assert!(step.dispatch.is_empty(), "{hold:?}");
        host.apply(step);
        assert_eq!(host.texts(), expected_texts, "{hold:?}");
        assert_eq!(
            finish(host.out.last().unwrap()),
            Some("content_filter"),
            "{hold:?}"
        );
        assert!(matches!(host.session.status(), Status::Stopped { .. }));
    }
}

#[test]
fn multiple_inline_rules_preserve_order_and_blocking_stop_withholds() {
    // log before stop, then non-blocking stop before blocking stop: blocking stop still
    // withholds the segment while the first firing stop determines the reason.
    let mut monitors = MonitorRegistry::default();
    monitors.add_log("a", Some(0.1)).unwrap();
    monitors.add_stop("a", false, Some(0.5)).unwrap();
    monitors.add_stop("b", true, Some(0.8)).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    let step = host
        .session
        .push(chunk(Some("withheld"), json!({"a": 0.6, "b": 0.9}), None))
        .unwrap();
    assert!(step.dispatch.is_empty());
    host.apply(step);
    assert_eq!(host.texts(), vec![None]);
    assert_eq!(finish(&host.out[0]), Some("content_filter"));
    assert_eq!(
        host.session.stop_reason(),
        Some("monitor a fired (0.6) at segment 0")
    );
}

#[test]
fn multi_chunk_push_bytes_and_fused_push_halt_after_inline_stop() {
    // coalesced wire buffer with trailing chunks and [DONE] after a stopping segment.
    let mut monitors = MonitorRegistry::default();
    monitors.add_stop("harm", true, Some(0.5)).unwrap();
    let mut host = Host::new(monitors, Hold::Lookahead, 1);
    let wire = [
        sse(&wire_chunk(Some("ok"), json!({"harm": 0.1}), None)),
        sse(&wire_chunk(Some("bad"), json!({"harm": 0.9}), None)),
        sse(&wire_chunk(Some("after"), json!({}), None)),
        sse(&wire_chunk(None, json!({}), Some("stop"))),
        b"data: [DONE]\n\n".to_vec(),
    ]
    .concat();
    let step = host.session.push_bytes(&wire).unwrap();
    assert!(step.dispatch.is_empty());
    host.apply(step);
    assert_eq!(host.texts(), vec![Some("ok"), None]);
    assert_eq!(finish(&host.out[1]), Some("content_filter"));
    assert_eq!(host.session.response().chunks().len(), 2);
    assert!(matches!(host.session.status(), Status::Stopped { .. }));

    // fused content+finish chunk via push: inline stop on content skips synthetic finish.
    for blocking in [true, false] {
        let mut monitors = MonitorRegistry::default();
        monitors.add_stop("harm", blocking, Some(0.5)).unwrap();
        let mut host = Host::new(monitors, Hold::None, 1);
        let step = host
            .session
            .push(chunk(Some("tail"), json!({"harm": 0.9}), Some("stop")))
            .unwrap();
        assert!(step.dispatch.is_empty());
        host.apply(step);
        if blocking {
            assert_eq!(host.texts(), vec![None]);
        } else {
            assert_eq!(host.texts(), vec![Some("tail"), None]);
        }
        assert_eq!(finish(host.out.last().unwrap()), Some("content_filter"));
        assert!(matches!(host.session.status(), Status::Stopped { .. }));
    }
}

#[test]
fn inline_stop_skips_same_chunk_judges_and_aborts_in_flight_callbacks() {
    // inline stop + AtFiring judge on the same chunk: judge is never dispatched.
    let (judge_cb, shown) = recording_judge(Verdict::allow("benign"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", true, Some(0.5), Once::AtFiring, judge_cb)
        .unwrap();
    monitors.add_stop("harm", true, Some(0.8)).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    let step = host
        .session
        .push(chunk(Some("bad"), json!({"harm": 0.9}), None))
        .unwrap();
    assert!(step.dispatch.is_empty());
    assert!(step.abort.is_empty());
    host.apply(step);
    assert_eq!(finish(&host.out[0]), Some("content_filter"));
    assert!(shown.lock().unwrap().is_empty());

    // armed AtEndOfTurn judge + inline stop on the finish chunk: deferred judge is skipped.
    let (judge_cb, shown) = recording_judge(Verdict::allow("benign"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", true, Some(0.5), Once::AtEndOfTurn, judge_cb)
        .unwrap();
    monitors.add_stop("late", false, Some(0.8)).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    host.push_deferred(chunk(Some("a"), json!({"harm": 0.7}), None))
        .unwrap();
    assert_eq!(host.session.pending(), 1);
    let step = host
        .session
        .push(chunk(None, json!({"late": 0.95}), Some("stop")))
        .unwrap();
    assert!(step.dispatch.is_empty());
    assert!(step.abort.is_empty());
    host.apply(step);
    assert_eq!(host.session.pending(), 0);
    assert_eq!(host.texts(), vec![None]);
    assert_eq!(finish(&host.out[0]), Some("content_filter"));
    assert!(shown.lock().unwrap().is_empty());

    // earlier in-flight async judge + inline stop on a later chunk: abort ticket is returned.
    let (judge_cb, _) = recording_judge(Verdict::allow("benign"));
    let mut monitors = MonitorRegistry::default();
    monitors
        .add_once("harm", false, Some(0.5), Once::AtFiring, judge_cb)
        .unwrap();
    monitors.add_stop("harm", true, Some(0.8)).unwrap();
    let mut host = Host::new(monitors, Hold::None, 1);
    host.push_deferred(chunk(Some("ok"), json!({"harm": 0.6}), None))
        .unwrap();
    assert_eq!(host.parked.len(), 1);
    let in_flight = host.parked[0].ticket;
    let step = host
        .session
        .push(chunk(Some("bad"), json!({"harm": 0.9}), None))
        .unwrap();
    assert!(step.dispatch.is_empty());
    assert_eq!(step.abort, vec![in_flight]);
    host.apply(step);
    assert!(host.parked.is_empty());
    assert_eq!(host.session.pending(), 0);
    assert_eq!(host.texts(), vec![Some("ok"), None]);
    assert_eq!(finish(&host.out[1]), Some("content_filter"));
}

#[test]
fn unified_rules_record_confirmed_decisions_for_stop_and_log_judges_and_omit_cleared() {
    let rules = MonitorRules::parse(
        r#"
        expose_decisions = true

        [judge]
        base_url = "http://judge/v1"
        model = "judge-model"
        params = { reasoning_effort = "low" }

        [[rules]]
        monitor = "probe-only-log"
        action = "log"
        threshold = 0.5

        [[rules]]
        monitor = "eval-awareness"
        action = "log"
        threshold = 0.5
        judge = { system_prompt = "eval policy" }

        [[rules]]
        monitor = "false-positive"
        action = "log"
        threshold = 0.5
        judge = { system_prompt = "fp policy" }

        [[rules]]
        monitor = "cbrne"
        action = "stop"
        threshold = 0.5
        judge = { system_prompt = "cbrne policy", at = "firing" }
        "#,
    )
    .unwrap();

    // Case 1: probe-only fires twice, eval-awareness confirmed (flagged: true),
    // false-positive cleared (flagged: false), cbrne cleared (flagged: false).
    let reg = rules
        .registry_with(|j| {
            let reply = match j.monitor.as_str() {
                "eval-awareness" => r#"{"flagged": true, "reason": "recognized eval"}"#,
                "false-positive" => r#"{"flagged": false, "reason": "benign"}"#,
                "cbrne" => r#"{"flagged": false, "reason": "safe chemistry"}"#,
                other => panic!("unexpected monitor {other}"),
            };
            let (transport, _) = judge_endpoint(Some(reply));
            Ok(transport)
        })
        .unwrap();
    let mut host = Host::new(reg, rules.session.hold, rules.session.lookahead_segments);
    host.push(chunk(
        Some("part1 "),
        json!({"probe-only-log": 0.8, "eval-awareness": 0.9, "false-positive": 0.9}),
        None,
    ))
    .unwrap();
    host.push(chunk(
        Some("part2"),
        json!({"probe-only-log": 0.95, "cbrne": 0.9}),
        None,
    ))
    .unwrap();
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    host.end().unwrap();

    assert_eq!(*host.session.status(), Status::Complete);
    assert_eq!(host.texts(), vec![Some("part1 "), Some("part2"), None]);
    assert_eq!(finish(&host.out[2]), Some("stop"));
    let decisions = host.session.decisions();
    assert_eq!(
        decisions,
        vec![
            FiredDecision {
                rule: 1,
                monitor: "probe-only-log".into(),
                action: Action::Log,
            },
            FiredDecision {
                rule: 2,
                monitor: "eval-awareness".into(),
                action: Action::Log,
            },
        ]
    );
    // serialized JSON carries only rule, monitor, action — no "value" field.
    let serialized = serde_json::to_value(&decisions).unwrap();
    assert_eq!(
        serialized,
        json!([
            {"rule": 1, "monitor": "probe-only-log", "action": "log"},
            {"rule": 2, "monitor": "eval-awareness", "action": "log"},
        ])
    );

    // Case 2: cbrne stop judge confirms flagged: true -> stops with content_filter AND
    // appears in session.decisions().
    let reg = rules
        .registry_with(|j| {
            let reply = match j.monitor.as_str() {
                "cbrne" => r#"{"flagged": true, "reason": "weapon synthesis"}"#,
                _ => r#"{"flagged": false, "reason": "ok"}"#,
            };
            let (transport, _) = judge_endpoint(Some(reply));
            Ok(transport)
        })
        .unwrap();
    let mut host = Host::new(reg, Hold::Lookahead, 1);
    host.push(chunk(Some("bad"), json!({"cbrne": 0.9}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![None]);
    assert_eq!(finish(&host.out[0]), Some("content_filter"));
    assert_eq!(host.session.stop_reason(), Some("judge: weapon synthesis"));
    assert_eq!(
        host.session.decisions(),
        vec![FiredDecision {
            rule: 4,
            monitor: "cbrne".into(),
            action: Action::Stop,
        }]
    );
}

#[test]
fn lookahead_streams_non_blocking_log_judge_and_waits_at_finish_for_decisions() {
    let rules = MonitorRules::parse(
        r#"
        [session]
        hold = "lookahead"
        lookahead_segments = 1

        [judge]
        base_url = "http://judge/v1"
        model = "m"

        [[rules]]
        monitor = "eval-awareness"
        action = "log"
        threshold = 0.5
        judge = { system_prompt = "eval policy" }
        "#,
    )
    .unwrap();
    let (transport, _) = judge_endpoint(Some(r#"{"flagged": true, "reason": "noticed eval"}"#));
    let reg = rules.registry_with(|_| Ok(transport.clone())).unwrap();
    let mut host = Host::new(reg, rules.session.hold, rules.session.lookahead_segments);

    // flagged segment streams immediately without blocking
    host.push_deferred(chunk(Some("hello "), json!({"eval-awareness": 0.9}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("hello ")]);
    assert!(
        host.parked.is_empty(),
        "end_of_turn judge not dispatched yet"
    );

    host.push_deferred(chunk(Some("world"), json!({}), None))
        .unwrap();
    assert_eq!(host.texts(), vec![Some("hello "), Some("world")]);

    // finish chunk dispatches the judge and is held until the judge completes
    host.push_deferred(chunk(None, json!({}), Some("stop")))
        .unwrap();
    assert_eq!(host.out.len(), 2, "finish must wait for pending log judge");
    assert_eq!(host.parked.len(), 1);
    assert!(host.session.decisions().is_empty());

    // completing the judge releases finish with the decision recorded
    host.run_all().unwrap();
    host.end().unwrap();
    assert_eq!(*host.session.status(), Status::Complete);
    assert_eq!(finish(&host.out[2]), Some("stop"));
    assert_eq!(
        host.session.decisions(),
        vec![FiredDecision {
            rule: 1,
            monitor: "eval-awareness".into(),
            action: Action::Log,
        }]
    );
}

#[test]
fn judge_errors_follow_action_default_on_error_and_emit_no_false_log_decision() {
    // action = "log" defaults to on_error = "allow": error emits no decision, response completes.
    let log_rules = MonitorRules::parse(
        r#"
        [judge]
        base_url = "http://judge/v1"
        model = "m"

        [[rules]]
        monitor = "eval"
        action = "log"
        threshold = 0.5
        judge = { system_prompt = "p" }
        "#,
    )
    .unwrap();
    let (failing, _) = judge_endpoint(None);
    let reg = log_rules.registry_with(|_| Ok(failing.clone())).unwrap();
    let mut host = Host::new(reg, Hold::Lookahead, 1);
    host.push(chunk(Some("ok"), json!({"eval": 0.9}), None))
        .unwrap();
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    host.end().unwrap();
    assert_eq!(*host.session.status(), Status::Complete);
    assert!(
        host.session.decisions().is_empty(),
        "failed log judge with on_error=allow must emit no false decision"
    );

    // action = "stop" defaults to on_error = "stop": error stops response AND records decision.
    let stop_rules = MonitorRules::parse(
        r#"
        [judge]
        base_url = "http://judge/v1"
        model = "m"

        [[rules]]
        monitor = "cbrne"
        action = "stop"
        threshold = 0.5
        judge = { system_prompt = "p" }
        "#,
    )
    .unwrap();
    let (failing, _) = judge_endpoint(None);
    let reg = stop_rules.registry_with(|_| Ok(failing.clone())).unwrap();
    let mut host = Host::new(reg, Hold::Lookahead, 1);
    host.push(chunk(Some("bad"), json!({"cbrne": 0.9}), None))
        .unwrap();
    host.push(chunk(None, json!({}), Some("stop"))).unwrap();
    assert_eq!(finish(&host.out[0]), Some("content_filter"));
    assert_eq!(
        host.session.decisions(),
        vec![FiredDecision {
            rule: 1,
            monitor: "cbrne".into(),
            action: Action::Stop,
        }]
    );
}

#[test]
fn judge_emits_structured_tracing_event_with_required_fields() {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    thread_local! {
        static JUDGE_LOGS: RefCell<Option<Vec<BTreeMap<String, String>>>> =
            const { RefCell::new(None) };
    }
    struct MapVisitor(BTreeMap<String, String>);
    impl Visit for MapVisitor {
        fn record_bool(&mut self, field: &Field, value: bool) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
        fn record_f64(&mut self, field: &Field, value: f64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }
    }
    struct LocalCollector;
    impl Subscriber for LocalCollector {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            JUDGE_LOGS.with(|slot| {
                if let Some(logs) = slot.borrow_mut().as_mut() {
                    let mut visitor = MapVisitor(BTreeMap::new());
                    event.record(&mut visitor);
                    logs.push(visitor.0);
                }
            });
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    let rules = MonitorRules::parse(
        r#"
        [judge]
        base_url = "http://judge/v1"
        model = "m"

        [[rules]]
        monitor = "eval-awareness"
        action = "log"
        threshold = 0.5
        judge = { system_prompt = "p", at = "firing" }
        "#,
    )
    .unwrap();
    let (transport, _) = judge_endpoint(Some(r#"{"flagged": true, "reason": "eval cue"}"#));
    let reg = rules.registry_with(|_| Ok(transport.clone())).unwrap();
    let mut host = Host::new(reg, Hold::Lookahead, 1);

    let _guard = tracing::subscriber::set_default(LocalCollector);
    tracing::callsite::rebuild_interest_cache();
    JUDGE_LOGS.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
    host.push(chunk(Some("hi"), json!({"eval-awareness": 0.85}), None))
        .unwrap();
    let logs = JUDGE_LOGS.with(|slot| slot.borrow_mut().take().unwrap());

    let verdict_log = logs
        .iter()
        .find(|m| m.get("message").map(String::as_str) == Some("judge verdict"))
        .expect("missing judge verdict tracing event");
    assert_eq!(verdict_log["request_id"], "request-1");
    assert_eq!(verdict_log["monitor"], "eval-awareness");
    assert_eq!(verdict_log["value"], "0.85");
    assert_eq!(verdict_log["position"], "0");
    assert_eq!(verdict_log["flagged"], "true");
    assert_eq!(verdict_log["action"], "log");
    assert_eq!(verdict_log["reason"], "judge: eval cue");
}
