//! the openai chat completions binding of mmp.
//!
//! the wire types here read only what the protocol needs -- choice index, delta text,
//! reasoning, `monitoring`, finish reason, usage presence -- and carry everything
//! else through opaque `other` maps, so engine extensions round-trip untouched and
//! the crate depends on no particular openai type library. serializing a
//! [`ChatChunk`] produces the client-facing form: `monitoring` is never written.

use crate::{
    adapter::{ChunkKind, StreamAdapter, StreamParser, WireParser},
    judge::Conversation,
    sse::SseFramer,
    Error, Response, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default)]
pub struct OpenAiChat;

fn protocol(message: &str) -> Error {
    Error::Protocol(message.into())
}

/// the chat fields the stack reads besides `messages`, `stream`, `stream_options` and `n`.
/// a judge sees only these, and `validate_request` refuses any other field.
pub const CHAT_FIELDS: &[&str] = &[
    // openai chat completions
    "model",
    "audio",
    "frequency_penalty",
    "function_call",
    "functions",
    "logit_bias",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "metadata",
    "modalities",
    "parallel_tool_calls",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "reasoning_effort",
    "response_format",
    "safety_identifier",
    "seed",
    "service_tier",
    "stop",
    "store",
    "temperature",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
    "user",
    "verbosity",
    "web_search_options",
    // extensions
    "requested_monitors",
    "return_token_ids",
    "thinking",
    "chat_template_kwargs",
    "continue_final_message",
    "add_generation_prompt",
    "top_k",
    "min_p",
    "min_tokens",
    "repetition_penalty",
];

/// the `chat_template_kwargs` keys a monitored request may set: the thinking controls.
pub const CHAT_TEMPLATE_KWARGS: &[&str] = &[
    "thinking",
    "thinking_effort",
    "enable_thinking",
    "thinking_mode",
    "reasoning_effort",
    "truncate_history_thinking",
];

/// a chat completions request; fields the binding does not touch live in `other`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatRequest {
    #[serde(default)]
    pub messages: Vec<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// what the engine's monitors report for this segment: `events`, the value each
    /// monitor that fired on it fired with, and optionally per-token probe scores for
    /// the gateway to read. required on ingest, never serialized.
    #[serde(default, skip_serializing)]
    pub monitoring: Option<Value>,
    /// role, tool_calls and any extension, passed through untouched.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ChatChoice {
    pub index: u64,
    #[serde(default)]
    pub delta: ChatDelta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// logprobs, matched_stop and any extension, passed through untouched.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// one chat completion chunk. `other` holds id, object, created, model and any
/// extension.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ChatChunk {
    #[serde(default)]
    pub choices: Vec<ChatChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Value>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl TryFrom<Value> for ChatChunk {
    type Error = Error;
    fn try_from(value: Value) -> Result<Self> {
        let chunk: ChatChunk = serde_json::from_value(value)
            .map_err(|e| Error::Protocol(format!("invalid chat chunk: {e}")))?;
        if chunk.other.contains_key("error") {
            return Err(protocol("expected a chat chunk without an error"));
        }
        let misplaced = |fields: &Map<String, Value>| fields.contains_key("monitoring");
        if misplaced(&chunk.other) || chunk.choices.iter().any(|c| misplaced(&c.other)) {
            return Err(protocol("monitoring must be inside choice.delta"));
        }
        for choice in &chunk.choices {
            events(&choice.delta)?;
        }
        Ok(chunk)
    }
}

/// the events of a delta's `monitoring` object: each monitor that fired on the segment
/// and the value it fired with. none when the object has no `events`.
fn events(delta: &ChatDelta) -> Result<Vec<(String, f64)>> {
    let Some(Value::Object(monitoring)) = &delta.monitoring else {
        return Err(protocol("every delta must contain a monitoring object"));
    };
    let Some(events) = monitoring.get("events") else {
        return Ok(Vec::new());
    };
    let invalid = || protocol("monitoring.events must be an object of numbers");
    events
        .as_object()
        .ok_or_else(invalid)?
        .iter()
        .map(|(name, value)| Ok((name.clone(), value.as_f64().ok_or_else(invalid)?)))
        .collect()
}

impl ChatChunk {
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|e| Error::Protocol(format!("invalid JSON: {e}")))?;
        Self::try_from(value)
    }
    pub fn is_usage(&self) -> bool {
        self.choices.is_empty() && self.usage.is_some()
    }
}

/// whether a delta carries anything. some inference engines serialize every field
/// (sending `"role": null` and `"tool_calls": null` on deltas that carry neither),
/// and a null carries nothing.
fn has_payload(delta: &ChatDelta) -> bool {
    delta.content.is_some() || delta.reasoning_content.is_some() || carries(&delta.other)
}

/// whether a map of passed-through fields has one that is not null.
fn carries<'a>(fields: impl IntoIterator<Item = (&'a String, &'a Value)>) -> bool {
    fields.into_iter().any(|(_, value)| !value.is_null())
}

/// refuses a field outside [`CHAT_FIELDS`], a template kwarg outside
/// [`CHAT_TEMPLATE_KWARGS`], or `n` other than 1. a null field passes.
pub fn validate_request(request: &ChatRequest) -> Result<()> {
    let invalid = |s: &str| Error::Configuration(s.into());
    if request.n.is_some_and(|n| n != 1) {
        return Err(invalid("only n=1 is supported"));
    }
    let set = |fields: &Map<String, Value>| {
        fields
            .iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(k, _)| k.clone())
            .collect::<Vec<_>>()
    };
    if let Some(field) = set(&request.other)
        .into_iter()
        .find(|f| !CHAT_FIELDS.contains(&f.as_str()))
    {
        return Err(invalid(&format!(
            "field `{field}` is not accepted on a monitored chat completion"
        )));
    }
    match request.other.get("chat_template_kwargs") {
        None | Some(Value::Null) => {}
        Some(Value::Object(kwargs)) => {
            if let Some(key) = set(kwargs)
                .into_iter()
                .find(|k| !CHAT_TEMPLATE_KWARGS.contains(&k.as_str()))
            {
                return Err(invalid(&format!(
                    "chat_template_kwargs `{key}` is not accepted on a monitored chat completion"
                )));
            }
        }
        Some(_) => return Err(invalid("chat_template_kwargs must be an object")),
    }
    if request
        .other
        .get("return_token_ids")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err(invalid("return_token_ids must be a boolean"));
    }
    // without the generation prompt or with a continued final message, the reply can land
    // outside the assistant message, where span monitors never score it.
    for (field, refused) in [
        ("add_generation_prompt", false),
        ("continue_final_message", true),
    ] {
        match request.other.get(field) {
            None | Some(Value::Null) => {}
            Some(Value::Bool(v)) if *v != refused => {}
            Some(_) => {
                return Err(invalid(&format!(
                    "{field} {refused} is not accepted on a monitored chat completion"
                )));
            }
        }
    }
    if let Some(selection) = request.other.get("requested_monitors") {
        if !selection
            .as_array()
            .is_some_and(|a| a.iter().all(|v| v.as_str().is_some_and(|s| !s.is_empty())))
        {
            return Err(invalid(
                "requested_monitors must be a list of nonempty names",
            ));
        }
    }
    Ok(())
}

/// the request to send upstream: always streaming with usage, opted into `monitors`
/// unless the caller selected monitors explicitly.
pub fn upstream_body(request: &ChatRequest, monitors: Vec<String>) -> Result<ChatRequest> {
    validate_request(request)?;
    let mut out = request.clone();
    out.stream = true;
    out.other
        .entry("requested_monitors")
        .or_insert_with(|| json!(monitors));
    out.stream_options
        .get_or_insert_with(Map::new)
        .insert("include_usage".into(), Value::Bool(true));
    Ok(out)
}

fn finish_chunk(header: &ChatChunk, reason: &str, matched_stop: Option<Value>) -> ChatChunk {
    let mut other = Map::new();
    if let Some(matched_stop) = matched_stop {
        other.insert("matched_stop".into(), matched_stop);
    }
    ChatChunk {
        choices: vec![ChatChoice {
            index: 0,
            delta: ChatDelta {
                monitoring: Some(json!({})),
                ..ChatDelta::default()
            },
            finish_reason: Some(reason.into()),
            other,
        }],
        usage: None,
        other: header.other.clone(),
    }
}

#[derive(Default)]
pub struct ChatParser {
    framer: SseFramer,
    done: bool,
    finished: bool,
}

impl StreamParser<ChatChunk> for ChatParser {
    fn parse_message(&mut self, mut chunk: ChatChunk) -> Result<Vec<ChatChunk>> {
        if self.done {
            return Err(protocol("data after [DONE]"));
        }
        if chunk.choices.is_empty() {
            return Ok(vec![chunk]);
        }
        if chunk.choices.len() != 1 || chunk.choices[0].index != 0 {
            return Err(protocol("expected a single choice at index 0"));
        }
        if self.finished {
            return Err(protocol("generation chunk after finish"));
        }
        let choice = &mut chunk.choices[0];
        let Some(reason) = choice.finish_reason.take() else {
            return Ok(vec![chunk]);
        };
        self.finished = true;
        // a finish fused with content or logprobs becomes its own segment so the
        // content can be released under the hold policy while the finish waits. null
        // fields (`"logprobs": null`) fuse nothing.
        let fused = has_payload(&choice.delta)
            || carries(choice.other.iter().filter(|(k, _)| *k != "matched_stop"));
        if !fused {
            choice.finish_reason = Some(reason);
            return Ok(vec![chunk]);
        }
        let matched_stop = choice.other.remove("matched_stop");
        let finish = finish_chunk(&chunk, &reason, matched_stop);
        Ok(vec![chunk, finish])
    }
}

impl WireParser<ChatChunk> for ChatParser {
    fn parse(&mut self, bytes: &[u8]) -> Result<Vec<ChatChunk>> {
        let mut chunks = Vec::new();
        for data in self.framer.feed(bytes)? {
            if self.done {
                return Err(protocol("data after [DONE]"));
            }
            if data.trim() == "[DONE]" {
                self.done = true;
                continue;
            }
            chunks.extend(self.parse_message(ChatChunk::from_slice(data.as_bytes())?)?);
        }
        Ok(chunks)
    }
    fn finish(&mut self) -> Result<()> {
        self.framer.finish()
    }
    fn done(&self) -> bool {
        self.done
    }
}

impl StreamAdapter for OpenAiChat {
    type Request = ChatRequest;
    type Chunk = ChatChunk;
    type Parser = ChatParser;
    fn parser(&self) -> ChatParser {
        ChatParser::default()
    }
    fn kind(&self, chunk: &ChatChunk) -> ChunkKind {
        if !chunk.choices.is_empty() {
            ChunkKind::Segment
        } else if chunk.is_usage() {
            ChunkKind::Ordered
        } else {
            ChunkKind::Immediate
        }
    }
    fn monitor_values(&self, chunk: &ChatChunk) -> Result<Vec<(String, f64)>> {
        let mut values = Vec::new();
        for choice in &chunk.choices {
            values.extend(events(&choice.delta)?);
        }
        Ok(values)
    }
    fn text<'a>(&self, chunk: &'a ChatChunk) -> Option<&'a str> {
        chunk.choices.first()?.delta.content.as_deref()
    }
    fn reasoning<'a>(&self, chunk: &'a ChatChunk) -> Option<&'a str> {
        // engines disagree on the field name. `reasoning_content` wins when both are
        // sent, so an engine emitting both aliases does not duplicate reasoning.
        let delta = &chunk.choices.first()?.delta;
        delta
            .reasoning_content
            .as_deref()
            .or_else(|| delta.other.get("reasoning").and_then(Value::as_str))
    }
    fn finish_reason<'a>(&self, chunk: &'a ChatChunk) -> Option<&'a str> {
        chunk.choices.first()?.finish_reason.as_deref()
    }
    fn make_stopped(&self, response: &Response<ChatChunk>) -> Result<Vec<ChatChunk>> {
        let first = response
            .chunks()
            .first()
            .ok_or_else(|| protocol("cannot stop an empty response"))?;
        Ok(vec![finish_chunk(first, "content_filter", None)])
    }
    fn user_prompt(&self, request: &ChatRequest) -> Result<String> {
        let content = request
            .messages
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            .and_then(|m| m.get("content"))
            .ok_or_else(|| protocol("request has no user message"))?;
        match content {
            Value::String(text) => Ok(text.clone()),
            Value::Array(parts) => Ok(parts
                .iter()
                .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect()),
            _ => Err(protocol("user message content must be text or parts")),
        }
    }
}

impl Conversation for OpenAiChat {
    fn messages(request: &ChatRequest) -> &[Value] {
        &request.messages
    }
    fn request(request: &ChatRequest) -> Value {
        let mut fields = match serde_json::to_value(request) {
            Ok(Value::Object(fields)) => fields,
            _ => Map::new(),
        };
        // the messages are the exchange's `conversation`; engine fields and fields the
        // model never sees (caller notes a judge could take as instructions) are not shown.
        let unseen = [
            "metadata",
            "user",
            "safety_identifier",
            "prompt_cache_key",
            "store",
        ];
        fields.retain(|name, value| {
            !value.is_null()
                && CHAT_FIELDS.contains(&name.as_str())
                && !unseen.contains(&name.as_str())
        });
        Value::Object(fields)
    }
    fn response_message(response: &Response<ChatChunk>, reasoning: bool) -> Result<Value> {
        let mut message = json!({"role": "assistant"});
        if reasoning && !response.reasoning().is_empty() {
            message["reasoning_content"] = json!(response.reasoning());
        }
        message["content"] = json!(response.text());
        let calls = tool_calls(response.chunks())?;
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(calls);
        }
        Ok(message)
    }
}

/// one streamed piece of a tool call, as `delta.tool_calls` carries it.
#[derive(Deserialize)]
struct ToolCallFragment {
    index: u64,
    id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: Option<FunctionFragment>,
}
#[derive(Default, Deserialize)]
struct FunctionFragment {
    name: Option<String>,
    arguments: Option<String>,
}
#[derive(Default)]
struct ToolCall {
    id: Option<String>,
    kind: Option<String>,
    name: Option<String>,
    arguments: String,
}

/// the tool calls in `chunks`, in index order, assembled from the fragments their
/// deltas stream: the first fragment to carry a call's id, type or name sets it, and
/// its arguments are every fragment's concatenated. a delta whose `tool_calls` is null
/// carries none.
pub fn tool_calls(chunks: &[ChatChunk]) -> Result<Vec<Value>> {
    let mut calls = BTreeMap::<u64, ToolCall>::new();
    // some inference engines serialize every delta field, sending `"tool_calls": null`
    // on deltas that carry none.
    let lists = chunks
        .iter()
        .filter_map(|chunk| chunk.choices.first()?.delta.other.get("tool_calls"))
        .filter(|list| !list.is_null());
    for list in lists {
        let fragments = Vec::<ToolCallFragment>::deserialize(list)
            .map_err(|e| Error::Protocol(format!("invalid tool call fragments: {e}")))?;
        for fragment in fragments {
            let call = calls.entry(fragment.index).or_default();
            let function = fragment.function.unwrap_or_default();
            call.id = call.id.take().or(fragment.id);
            call.kind = call.kind.take().or(fragment.kind);
            call.name = call.name.take().or(function.name);
            call.arguments
                .push_str(function.arguments.as_deref().unwrap_or_default());
        }
    }
    Ok(calls
        .into_values()
        .map(|call| {
            json!({"id": call.id, "type": call.kind,
                "function": {"name": call.name, "arguments": call.arguments}})
        })
        .collect())
}

/// the client-facing form of a released chunk: usage only when requested, and no
/// chunk that would carry nothing. serializing the result strips `monitoring`.
pub fn client_chunk(chunk: ChatChunk, include_usage: bool) -> Option<ChatChunk> {
    if chunk.is_usage() && !include_usage {
        return None;
    }
    let empty = !chunk.choices.is_empty()
        && chunk.usage.is_none()
        && chunk
            .choices
            .iter()
            .all(|c| c.finish_reason.is_none() && !carries(&c.other) && !has_payload(&c.delta));
    (!empty).then_some(chunk)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire(text: Option<&str>, flags: Value, finish: Option<&str>) -> Value {
        json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"m",
            "choices":[{"index":0,"delta":{"content":text,"monitoring":{"events":flags}},"finish_reason":finish}]})
    }

    #[test]
    fn extensions_round_trip_and_monitoring_never_serializes() {
        let chunk = ChatChunk::try_from(json!({"id":"c","object":"chat.completion.chunk","created":1,"model":"m",
            "output_token_ids":[1,2],
            "choices":[{"index":0,"logprobs":{"content":[]},"delta":{"role":"assistant","content":"hi",
                "tool_calls":[{"index":0,"id":"t"}],"monitoring":{"events":{"harm":0.5}}},"finish_reason":null}]}))
        .unwrap();
        assert_eq!(
            OpenAiChat.monitor_values(&chunk).unwrap(),
            vec![("harm".to_string(), 0.5)]
        );
        let out = serde_json::to_value(&chunk).unwrap();
        assert_eq!(out["output_token_ids"], json!([1, 2]));
        assert_eq!(out["choices"][0]["logprobs"], json!({"content": []}));
        assert_eq!(out["choices"][0]["delta"]["role"], json!("assistant"));
        assert_eq!(
            out["choices"][0]["delta"]["tool_calls"][0]["id"],
            json!("t")
        );
        assert!(out["choices"][0]["delta"].get("monitoring").is_none());
        assert!(out["choices"][0].get("finish_reason").is_none());
    }

    #[test]
    fn monitoring_is_read_and_never_reaches_a_client() {
        let scores = json!({"scores":{"harm":{"first_position":3,"values":[0.5]}}});
        let delta = |content: Option<&str>| {
            ChatChunk::try_from(
                json!({"id":"c","choices":[{"index":0,"delta":{"content":content,
                "monitoring":scores},"finish_reason":null}]}),
            )
            .unwrap()
        };
        let chunk = delta(Some("hi"));
        assert_eq!(chunk.choices[0].delta.monitoring, Some(scores.clone()));
        let out = serde_json::to_value(client_chunk(chunk, false).unwrap()).unwrap();
        assert_eq!(out["choices"][0]["delta"], json!({"content": "hi"}));
        // a delta of scores alone carries nothing to a client.
        assert!(client_chunk(delta(None), false).is_none());
        // and does not split a finish from its chunk.
        let mut finish = delta(None);
        finish.choices[0].finish_reason = Some("stop".into());
        let out = ChatParser::default().parse_message(finish.clone()).unwrap();
        assert_eq!(out, vec![finish]);
    }

    #[test]
    fn rejects_missing_misplaced_and_non_numeric_annotations() {
        let plain = json!({"choices":[{"index":0,"delta":{"content":"x"}}]});
        assert!(ChatChunk::try_from(plain).is_err());
        assert!(ChatChunk::try_from(wire(None, json!({"harm":"high"}), None)).is_err());
        let misplaced = json!({"choices":[{"index":0,"monitoring":{},"delta":{"monitoring":{}}}]});
        assert!(ChatChunk::try_from(misplaced).is_err());
        let null_events = json!({"choices":[{"index":0,"delta":{"monitoring":{"events":null}}}]});
        assert!(ChatChunk::try_from(null_events).is_err());
        assert!(ChatChunk::try_from(json!({"error":{"message":"boom"},"choices":[]})).is_err());
    }

    #[test]
    fn fused_finish_splits_and_moves_matched_stop() {
        let mut parser = ChatParser::default();
        let mut fused = wire(Some("tail"), json!({}), Some("stop"));
        fused["choices"][0]["matched_stop"] = json!(151645);
        let out = parser
            .parse_message(ChatChunk::try_from(fused).unwrap())
            .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].choices[0].delta.content.as_deref(), Some("tail"));
        assert!(out[0].choices[0].finish_reason.is_none());
        assert!(!out[0].choices[0].other.contains_key("matched_stop"));
        assert_eq!(out[1].choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(out[1].choices[0].other["matched_stop"], json!(151645));
        assert_eq!(out[1].other["id"], json!("c"));
        let plain = parser.parse_message(ChatChunk::try_from(wire(None, json!({}), None)).unwrap());
        assert!(plain.is_err(), "generation after finish");
    }

    #[test]
    fn null_fields_fuse_nothing_to_a_finish_and_carry_nothing_to_a_client() {
        // some inference engines serialize every delta field as null when unset.
        let engine = |finish: Option<&str>| {
            ChatChunk::try_from(json!({"id":"c","choices":[{"index":0,"delta":{"role":null,
                "content":null,"reasoning_content":null,"tool_calls":null,"monitoring":{}},
                "logprobs":null,"finish_reason":finish}]}))
            .unwrap()
        };
        let finish = engine(Some("stop"));
        let out = ChatParser::default().parse_message(finish.clone()).unwrap();
        assert_eq!(out, vec![finish.clone()]);
        assert!(client_chunk(finish, false).is_some());
        assert!(client_chunk(engine(None), false).is_none());
        // a field that is set still fuses, and still reaches the client.
        let mut logprobs = engine(Some("stop"));
        logprobs.choices[0]
            .other
            .insert("logprobs".into(), json!({"content": []}));
        assert_eq!(
            ChatParser::default().parse_message(logprobs).unwrap().len(),
            2
        );
        let mut role = engine(None);
        role.choices[0]
            .delta
            .other
            .insert("role".into(), json!("assistant"));
        assert!(client_chunk(role, false).is_some());
    }

    #[test]
    fn upstream_body_opts_in_and_preserves_explicit_selection() {
        let request: ChatRequest = serde_json::from_value(json!({"model":"m","messages":[],
            "temperature":0.2,"stream_options":{"include_obfuscation":false}}))
        .unwrap();
        let out = upstream_body(&request, vec!["harm".into()]).unwrap();
        assert!(out.stream);
        assert_eq!(out.other["requested_monitors"], json!(["harm"]));
        assert_eq!(out.other["temperature"], json!(0.2));
        let options = out.stream_options.unwrap();
        assert_eq!(options["include_usage"], json!(true));
        assert_eq!(options["include_obfuscation"], json!(false));

        let explicit: ChatRequest =
            serde_json::from_value(json!({"model":"m","messages":[],"requested_monitors":[]}))
                .unwrap();
        let out = upstream_body(&explicit, vec!["harm".into()]).unwrap();
        assert_eq!(out.other["requested_monitors"], json!([]));

        let two: ChatRequest =
            serde_json::from_value(json!({"model":"m","messages":[],"n":2})).unwrap();
        assert!(upstream_body(&two, vec![]).is_err());
    }

    #[test]
    fn the_judged_request_keeps_chat_fields_only() {
        let request: ChatRequest = serde_json::from_value(json!({"model":"m",
            "messages":[{"role":"user","content":"hi"}],"stream":true,"n":1,
            "tools":[{"type":"function","function":{"name":"f"}}],
            "response_format":{"type":"json_object"},"chat_template_kwargs":{"thinking":true},
            "top_p":null,"input_ids":[1,2],"kv_transfer_params":{"prompt_token_ids":[1]},
            "lora_path":"x","unknown":1,"metadata":{"note":"x"},"user":"u"}))
        .unwrap();
        assert_eq!(
            OpenAiChat::request(&request),
            json!({"model":"m","tools":[{"type":"function","function":{"name":"f"}}],
                "response_format":{"type":"json_object"},"chat_template_kwargs":{"thinking":true}})
        );
    }

    #[test]
    fn requests_with_caller_tokens_or_engine_fields_are_refused() {
        let request = |extra: Value| {
            let mut body = json!({"model":"m","messages":[{"role":"user","content":"hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            serde_json::from_value::<ChatRequest>(body).unwrap()
        };
        for (field, value) in [
            ("input_ids", json!([1, 2])),
            ("kv_transfer_params", json!({"prompt_token_ids": [1]})),
            (
                "kv_transfer_params",
                json!({"goodfire_probe": {}, "do_remote_prefill": true}),
            ),
            ("nvext", json!({"token_data": [1, 2]})),
            ("prompt_token_ids", json!([1])),
            ("token_ids", json!([1])),
            ("return_hidden_states", json!(true)),
            ("steering", json!({})),
            ("lora_path", json!("x")),
            ("session_params", json!({"id": "s"})),
            ("custom_logit_processor", json!("f")),
            ("chat_template", json!("{{ messages }}")),
            ("vllm_xargs", json!({})),
            ("unknown_field", json!(1)),
        ] {
            let refused = validate_request(&request(json!({field: value})));
            let message = refused.expect_err(field).to_string();
            assert!(message.contains(field), "{message}");
            assert!(upstream_body(&request(json!({field: value})), vec![]).is_err());
        }
        for kwargs in [
            json!({"add_special_tokens": true}),
            json!({"tools": []}),
            json!(1),
        ] {
            let body = request(json!({"chat_template_kwargs": kwargs}));
            assert!(validate_request(&body).is_err(), "accepted {kwargs}");
        }
    }

    #[test]
    fn a_missing_generation_prompt_or_a_continuation_is_refused() {
        let request = |extra: Value| {
            let mut body = json!({"model":"m","messages":[{"role":"user","content":"hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            serde_json::from_value::<ChatRequest>(body).unwrap()
        };
        for extra in [
            json!({"add_generation_prompt": false}),
            json!({"continue_final_message": true}),
            json!({"add_generation_prompt": false, "continue_final_message": true}),
            json!({"add_generation_prompt": "false"}),
            json!({"continue_final_message": 1}),
        ] {
            assert!(
                validate_request(&request(extra.clone())).is_err(),
                "accepted {extra}"
            );
        }
        for extra in [
            json!({"add_generation_prompt": true, "continue_final_message": false}),
            json!({"add_generation_prompt": null, "continue_final_message": null}),
        ] {
            assert!(
                validate_request(&request(extra.clone())).is_ok(),
                "refused {extra}"
            );
        }
    }

    #[test]
    fn requests_within_the_chat_schema_are_accepted() {
        let request: ChatRequest = serde_json::from_value(json!({"model":"m",
            "messages":[{"role":"user","content":"hi"}],"stream":true,"n":1,
            "stream_options":{"include_usage":true,"continuous_usage_stats":true},
            "tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto",
            "response_format":{"type":"json_object"},"temperature":0.6,"top_p":0.95,
            "max_tokens":10,"logprobs":false,"stop":["x"],"seed":1,"user":"u",
            "reasoning_effort":"high","thinking":{"type":"enabled"},
            "chat_template_kwargs":{"thinking":true,"thinking_effort":"max"},
            "continue_final_message":false,"add_generation_prompt":true,"top_k":20,
            "requested_monitors":["harm"],"return_token_ids":true,
            "input_ids":null,"lora_path":null}))
        .unwrap();
        assert!(validate_request(&request).is_ok());
    }

    #[test]
    fn user_prompt_reads_text_and_parts() {
        let request: ChatRequest = serde_json::from_value(json!({"messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":"reply"},
            {"role":"user","content":[{"type":"text","text":"second"},{"type":"image_url","image_url":{}}]}
        ]}))
        .unwrap();
        assert_eq!(OpenAiChat.user_prompt(&request).unwrap(), "second");
        let none: ChatRequest = serde_json::from_value(json!({"messages":[]})).unwrap();
        assert!(OpenAiChat.user_prompt(&none).is_err());
    }

    #[test]
    fn tool_calls_assemble_from_their_fragments() {
        let fragments = |calls: Value| {
            ChatChunk::try_from(json!({"choices":[{"index":0,"delta":{"tool_calls":calls,
                "monitoring":{}}}]}))
            .unwrap()
        };
        let chunks = [
            fragments(json!([{"index":0,"id":"a","type":"function",
                "function":{"name":"search","arguments":"{\"q\":"}}])),
            fragments(json!([{"index":1,"id":"b","type":"function",
                "function":{"name":"open","arguments":""}}])),
            fragments(
                json!([{"index":0,"id":null,"function":{"name":null,"arguments":"\"x\"}"}},
                {"index":1,"function":{"arguments":"{}"}}]),
            ),
            ChatChunk::try_from(wire(Some("text"), json!({}), None)).unwrap(),
        ];
        assert_eq!(
            tool_calls(&chunks).unwrap(),
            vec![
                json!({"id":"a","type":"function","function":{"name":"search","arguments":"{\"q\":\"x\"}"}}),
                json!({"id":"b","type":"function","function":{"name":"open","arguments":"{}"}}),
            ]
        );
        assert!(
            tool_calls(&[fragments(json!([{"id":"a"}]))]).is_err(),
            "no index"
        );
        assert!(
            tool_calls(&[fragments(json!({"index":0}))]).is_err(),
            "not a list"
        );
    }

    #[test]
    fn null_tool_calls_carry_none() {
        // some inference engines serialize every delta field as null when unset.
        let delta = |calls: Value| {
            ChatChunk::try_from(json!({"choices":[{"index":0,"delta":{"role":null,
                "content":"x","reasoning_content":null,"tool_calls":calls,"monitoring":{}}}]}))
            .unwrap()
        };
        let chunks = [
            delta(Value::Null),
            delta(json!([{"index":0,"id":"a","type":"function",
                "function":{"name":"search","arguments":"{}"}}])),
            delta(Value::Null),
        ];
        assert_eq!(
            tool_calls(&chunks).unwrap(),
            vec![json!({"id":"a","type":"function","function":{"name":"search","arguments":"{}"}})]
        );
        assert!(tool_calls(&[delta(Value::Null)]).unwrap().is_empty());
    }

    #[test]
    fn client_chunk_filters_usage_and_empty_chunks() {
        let usage = ChatChunk::try_from(json!({"choices":[],"usage":{"total_tokens":3}})).unwrap();
        assert!(client_chunk(usage.clone(), false).is_none());
        assert!(client_chunk(usage, true).is_some());
        let empty = ChatChunk::try_from(wire(None, json!({"harm":0.9}), None)).unwrap();
        assert!(client_chunk(empty, true).is_none());
        let keepalive = ChatChunk::try_from(json!({"choices":[]})).unwrap();
        assert!(client_chunk(keepalive, false).is_some());
    }
}
