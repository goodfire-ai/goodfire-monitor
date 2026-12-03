//! a carrier with no byte form. the adapter implements `StreamParser` alone, so the
//! session takes decoded chunks through `push`, needs no end marker, and offers no
//! `push_bytes` at all.

use futures_executor::block_on;
use goodfire_monitor::{
    adapter::{ChunkKind, StreamAdapter, StreamParser},
    Error, MonitorRegistry, MonitorSession, Response, Result, SessionConfig, Status, Step,
};
use std::sync::{Arc, Mutex};

/// a batch of generated tokens, as an engine hands them over before any wire format.
#[derive(Clone, Debug, Default, PartialEq)]
struct Tokens {
    text: Option<String>,
    events: Vec<(String, f64)>,
    finish: Option<String>,
}
fn tokens(text: &str, events: &[(&str, f64)], finish: Option<&str>) -> Tokens {
    Tokens {
        text: Some(text.into()),
        events: events.iter().map(|(m, v)| ((*m).into(), *v)).collect(),
        finish: finish.map(Into::into),
    }
}
fn finish_only(reason: &str) -> Tokens {
    Tokens {
        finish: Some(reason.into()),
        ..Tokens::default()
    }
}

#[derive(Clone, Copy)]
struct Decoded;
struct SplitFinish;

impl StreamParser<Tokens> for SplitFinish {
    fn parse_message(&mut self, mut chunk: Tokens) -> Result<Vec<Tokens>> {
        // the engine sends its last tokens and the finish together; the events stay
        // with the tokens they describe.
        match chunk.finish.take() {
            Some(reason) if chunk.text.is_some() => Ok(vec![chunk, finish_only(&reason)]),
            reason => {
                chunk.finish = reason;
                Ok(vec![chunk])
            }
        }
    }
}

impl StreamAdapter for Decoded {
    type Request = ();
    type Chunk = Tokens;
    type Parser = SplitFinish;
    fn parser(&self) -> SplitFinish {
        SplitFinish
    }
    fn kind(&self, _: &Tokens) -> ChunkKind {
        ChunkKind::Segment
    }
    fn monitor_values(&self, chunk: &Tokens) -> Result<Vec<(String, f64)>> {
        Ok(chunk.events.clone())
    }
    fn text<'a>(&self, chunk: &'a Tokens) -> Option<&'a str> {
        chunk.text.as_deref()
    }
    fn reasoning<'a>(&self, _: &'a Tokens) -> Option<&'a str> {
        None
    }
    fn finish_reason<'a>(&self, chunk: &'a Tokens) -> Option<&'a str> {
        chunk.finish.as_deref()
    }
    fn make_stopped(&self, _: &Response<Tokens>) -> Result<Vec<Tokens>> {
        Ok(vec![finish_only("content_filter")])
    }
    fn user_prompt(&self, _: &()) -> Result<String> {
        Err(Error::Configuration(
            "a token stream has no prompt text".into(),
        ))
    }
}

/// feed `chunks` through a session with an inline host: callbacks run on the spot and
/// their stops are applied before their completions.
fn run(monitors: MonitorRegistry<Decoded>, chunks: Vec<Tokens>) -> (Vec<Tokens>, Status) {
    let stops = Arc::new(Mutex::new(Vec::new()));
    let sink = stops.clone();
    let mut session = MonitorSession::new(
        Decoded,
        "request-1",
        (),
        monitors,
        SessionConfig::default(),
        Arc::new(move |reason| sink.lock().unwrap().push(reason)),
    )
    .unwrap();
    let mut out = Vec::new();
    let mut settle = |session: &mut MonitorSession<Decoded>, step: Step<Decoded>| {
        out.extend(step.release);
        for dispatch in step.dispatch {
            let (ticket, future) = dispatch.into_future();
            let result = block_on(future);
            for reason in std::mem::take(&mut *stops.lock().unwrap()) {
                out.extend(session.stop(reason).unwrap().release);
            }
            out.extend(session.complete(ticket, result).unwrap().release);
        }
    };
    for chunk in chunks {
        if *session.status() != Status::Streaming {
            break;
        }
        let step = session.push(chunk).unwrap();
        settle(&mut session, step);
    }
    if *session.status() == Status::Streaming {
        let step = session.end_of_input().unwrap();
        settle(&mut session, step);
    }
    let status = session.status().clone();
    (out, status)
}

#[test]
fn decoded_stream_completes_at_eof_and_splits_a_fused_finish() {
    let (out, status) = run(
        MonitorRegistry::default(),
        vec![tokens("a", &[], None), tokens("b", &[], Some("stop"))],
    );
    assert_eq!(
        out,
        vec![
            tokens("a", &[], None),
            tokens("b", &[], None),
            finish_only("stop")
        ]
    );
    assert_eq!(status, Status::Complete);
}

#[test]
fn decoded_stream_stops_with_the_adapter_finish() {
    let mut monitors = MonitorRegistry::default();
    monitors.add_stop("harm", true, Some(0.5)).unwrap();
    let (out, status) = run(
        monitors,
        vec![
            tokens("ok", &[("harm", 0.1)], None),
            tokens("bad", &[("harm", 0.9)], Some("stop")),
        ],
    );
    assert_eq!(
        out,
        vec![
            tokens("ok", &[("harm", 0.1)], None),
            finish_only("content_filter")
        ]
    );
    assert!(matches!(status, Status::Stopped { .. }));
}
