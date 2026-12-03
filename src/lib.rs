//! Client-side implementation of the Model Monitoring Protocol (MMP).
//!
//! The crate is runtime-free: [`MonitorSession`] is a synchronous state machine, and the
//! host runs the callbacks it hands out on whatever executor it already owns.
//!
//! Key entry points:
//! - [`rules::MonitorRules`] parses `rules.toml` (`[session]`, shared `[judge]` defaults,
//!   and unified `[[rules]]`) and builds a [`MonitorRegistry`] via `registry_with`.
//! - [`MonitorSession`] drives chunk buffering, callback dispatch, and confirmed
//!   [`FiredDecision`] recording across a single response stream.
//! - [`chat::OpenAiChat`] adapts OpenAI Chat Completions streams (`delta.monitoring`).
//! - [`judge::LLMJudge`] evaluates flagged exchanges against any OpenAI-compatible chat
//!   endpoint via a host-supplied [`judge::Transport`].

pub mod adapter;
pub mod callbacks;
pub mod chat;
pub mod judge;
pub mod response;
pub mod rules;
pub mod session;
pub mod sse;

// the session a host drives, and what each step hands back.
pub use session::{
    Dispatch, FiredDecision, Hold, MonitorSession, SessionConfig, Status, Step, Ticket,
};
// what a callback is given.
pub use response::{MonitorEvent, RequestContext, Response, StopSink};
// callbacks, and the registry that decides when they run.
pub use callbacks::{Callback, MonitorRegistry, Once};
// judges. the llm judge, its config and its transport are in [`judge`].
pub use judge::{judge, Judge, Verdict};
// rule actions.
pub use rules::Action;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid configuration: {0}")]
    Configuration(String),
    #[error("malformed upstream stream: {0}")]
    Protocol(String),
    #[error("monitor callback failed: {0}")]
    Callback(String),
    #[error("session is closed")]
    Closed,
}

pub type Result<T> = std::result::Result<T, Error>;
