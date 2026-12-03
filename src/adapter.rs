use crate::{response::Response, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkKind {
    Segment,
    Ordered,
    Immediate,
}

/// parsers validate native input and split fused content/finish messages.
pub trait StreamParser<C>: Send + 'static {
    fn parse_message(&mut self, chunk: C) -> Result<Vec<C>>;
}

/// the byte form of a carrier, for hosts that relay a wire stream. optional: a host
/// that already holds decoded chunks implements [`StreamParser`] alone, and
/// `MonitorSession::push_bytes` exists only for adapters whose parser is a `WireParser`.
pub trait WireParser<C>: StreamParser<C> {
    /// frame and validate raw bytes; a chunk may span calls.
    fn parse(&mut self, bytes: &[u8]) -> Result<Vec<C>>;
    /// called at end of input; errors when the stream ended mid-frame.
    fn finish(&mut self) -> Result<()>;
    /// whether the carrier's end marker arrived.
    fn done(&self) -> bool;
}

/// requests and chunks must clone into independent snapshots; do not use interior-mutable payloads.
pub trait StreamAdapter: Send + Sync + 'static {
    type Request: Clone + Send + Sync + 'static;
    type Chunk: Clone + Send + Sync + 'static;
    type Parser: StreamParser<Self::Chunk>;

    fn parser(&self) -> Self::Parser;
    fn kind(&self, chunk: &Self::Chunk) -> ChunkKind;
    fn monitor_values(&self, chunk: &Self::Chunk) -> Result<Vec<(String, f64)>>;
    fn text<'a>(&self, chunk: &'a Self::Chunk) -> Option<&'a str>;
    fn reasoning<'a>(&self, chunk: &'a Self::Chunk) -> Option<&'a str>;
    fn finish_reason<'a>(&self, chunk: &'a Self::Chunk) -> Option<&'a str>;
    fn make_stopped(&self, response: &Response<Self::Chunk>) -> Result<Vec<Self::Chunk>>;
    fn user_prompt(&self, request: &Self::Request) -> Result<String>;
}
