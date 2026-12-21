//! judge callbacks: a second opinion on an exchange a monitor flagged.
//!
//! a probe monitor is cheap and scores every segment; a judge (typically an llm) is
//! slow and reads the exchange. the pairing registers the judge to run once per
//! response, armed by the probe's first firing:
//!
//! - [`Once::AtEndOfTurn`](crate::Once::AtEndOfTurn) judges the complete turn. a
//!   blocking registration withholds output from the firing segment until the verdict;
//!   a non-blocking one streams it and holds only the finish, which a stop replaces.
//! - [`Once::AtFiring`](crate::Once::AtFiring) judges the request and the response so
//!   far, as soon as the probe fires. output generated after an allow is not judged.
//!
//! a [`Judge`] is anything that turns an exchange into a [`Verdict`]. a judge that
//! cannot decide chooses for itself whether that is flagged or allowed; returning an
//! error fails the request, like any callback.
//!
//! [`LLMJudge`] is the judge most hosts want: it asks an openai-compatible chat
//! completions endpoint, configured by a [`JudgeConfig`]. it owns the request body,
//! the exchange it sends, the reading of the answer and the failure policy; the host
//! writes the prompt. the crate still makes no network calls: the host supplies a
//! [`Transport`], a single function that carries the request body to the endpoint
//! over whatever http client it already has.

use crate::{
    adapter::StreamAdapter,
    callbacks::{Callback, Once},
    rules::Action,
    session::FiredDecision,
    Error, MonitorEvent, MonitorRegistry, RequestContext, Response, Result,
};
use futures_util::future::BoxFuture;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{future::Future, sync::Arc};

/// a judge's decision on one exchange. the reason is logged either way and becomes the
/// stop reason when `flagged` is set on a `stop` rule, so it must not be empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub flagged: bool,
    pub reason: String,
}
impl Verdict {
    pub fn allow(reason: impl Into<String>) -> Self {
        Self {
            flagged: false,
            reason: reason.into(),
        }
    }
    pub fn flagged(reason: impl Into<String>) -> Self {
        Self {
            flagged: true,
            reason: reason.into(),
        }
    }
    /// backwards-compatible alias for [`Self::flagged`].
    pub fn stop(reason: impl Into<String>) -> Self {
        Self::flagged(reason)
    }
}

/// classifies an exchange. `event` is the firing that armed the judge. `ctx` carries
/// the request, every event so far and the response as recorded when the judge runs:
/// the complete turn at end of turn, the response through the flagged segment at firing.
pub trait Judge<A: StreamAdapter>: Send + Sync + 'static {
    fn judge(
        &self,
        event: MonitorEvent,
        ctx: RequestContext<A>,
    ) -> BoxFuture<'static, Result<Verdict>>;
}

impl<A, F, Fut> Judge<A> for F
where
    A: StreamAdapter,
    F: Fn(MonitorEvent, RequestContext<A>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Verdict>> + Send + 'static,
{
    fn judge(
        &self,
        event: MonitorEvent,
        ctx: RequestContext<A>,
    ) -> BoxFuture<'static, Result<Verdict>> {
        Box::pin(self(event, ctx))
    }
}

/// a callback that asks `judge` about the exchange and stops the response when the
/// verdict flags it. register it with `MonitorRegistry::add_once`, which also decides
/// when it runs; under `add_callback` it would judge on every event of the monitor.
pub fn judge<A: StreamAdapter>(judge: impl Judge<A>) -> Callback<A> {
    judge_for(judge, Action::Stop, None)
}

/// a callback that asks `judge` about the exchange, logs the verdict, records a
/// confirmed decision for `rule` (if any) when flagged, and stops the response when
/// `action` is [`Action::Stop`].
pub(crate) fn judge_for<A: StreamAdapter>(
    judge: impl Judge<A>,
    action: Action,
    rule: Option<usize>,
) -> Callback<A> {
    let judge = Arc::new(judge);
    Arc::new(move |event: MonitorEvent, ctx: RequestContext<A>| {
        let judge = judge.clone();
        Box::pin(async move {
            let verdict = judge.judge(event.clone(), ctx.clone()).await?;
            tracing::info!(
                request_id = %event.request_id,
                monitor = %event.monitor,
                value = event.value,
                position = event.position,
                flagged = verdict.flagged,
                action = action.as_str(),
                reason = %verdict.reason,
                "judge verdict"
            );
            if verdict.flagged {
                if let Some(rule) = rule {
                    ctx.record_decision(FiredDecision {
                        rule,
                        monitor: event.monitor.clone(),
                        action,
                    });
                }
                if action == Action::Stop {
                    ctx.request_stop(verdict.reason)?;
                }
            }
            Ok(())
        })
    })
}

/// when the judge runs, once its monitor has fired.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JudgeAt {
    /// on the complete turn.
    #[default]
    EndOfTurn,
    /// on the request and the response so far.
    Firing,
}
impl From<JudgeAt> for Once {
    fn from(at: JudgeAt) -> Self {
        match at {
            JudgeAt::EndOfTurn => Once::AtEndOfTurn,
            JudgeAt::Firing => Once::AtFiring,
        }
    }
}

/// what the absence of a usable answer means: the endpoint could not be reached, or
/// what it said could not be read as a verdict.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OnError {
    /// fail safe: treat the exchange as flagged (stopping on `action = "stop"`).
    #[default]
    Stop,
    /// let the response through and emit no confirmed decision.
    Allow,
}
impl OnError {
    /// `answer` when it is a verdict; otherwise the verdict this policy stands in for it.
    fn resolve(self, answer: Result<Verdict>, request_id: &str) -> Verdict {
        let error = match answer {
            Ok(verdict) => return verdict,
            Err(error) => error,
        };
        tracing::warn!(%request_id, on_error = ?self, %error, "judge gave no usable verdict");
        match self {
            OnError::Stop => Verdict::flagged(format!("judge unavailable: {error}")),
            OnError::Allow => Verdict::allow(format!("judge unavailable: {error}")),
        }
    }
}

/// an [`LLMJudge`] and its registration, as a host's configuration file states them.
/// unknown keys are errors.
///
/// `base_url`, `api_key_env` and `timeout_seconds` describe the endpoint. the crate
/// never connects to it; they are here so every host reads the same table, and the
/// host's [`Transport`] is built from them.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JudgeConfig {
    /// the probe monitor whose firing arms the judge.
    pub monitor: String,
    /// what the rule does when the judge flags the exchange. omitted means [`Action::Stop`].
    #[serde(default)]
    pub action: Action,
    /// arm strictly above this value; omitted arms on the monitor's first event.
    #[serde(default)]
    pub threshold: Option<f64>,
    /// omitted means [`JudgeAt::EndOfTurn`].
    #[serde(default)]
    pub at: JudgeAt,
    /// withhold output from the firing segment until the verdict. without it output
    /// streams and only the finish waits. omitted means [`JudgeConfig::DEFAULT_BLOCKING`].
    #[serde(default = "JudgeConfig::default_blocking")]
    pub blocking: bool,
    /// an openai-compatible api root, e.g. `http://localhost:9000/v1`.
    pub base_url: String,
    pub model: String,
    /// environment variable holding the bearer token; omitted sends no credentials.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// omitted means [`JudgeConfig::DEFAULT_TIMEOUT_SECONDS`].
    #[serde(default = "JudgeConfig::default_timeout_seconds")]
    pub timeout_seconds: u64,
    /// omitted means [`OnError::Stop`].
    #[serde(default)]
    pub on_error: OnError,
    /// the judge's instructions; required, with no default. they must explain the
    /// exchange in the user message (see [`LLMJudge`]) and ask for the verdict as
    /// `{"flagged": bool, "reason": string}` (`"stop"` is also accepted as an alias).
    pub system_prompt: String,
    /// further fields of the chat completions request, e.g. `temperature`,
    /// `max_tokens` or `response_format`. `model`, `messages` and `stream` are the
    /// judge's own.
    #[serde(default)]
    pub params: Map<String, Value>,
    /// leave the response's reasoning out of the exchange. the judge reads it by default.
    #[serde(default)]
    pub exclude_reasoning: bool,
}

/// the request fields an [`LLMJudge`] sets itself, which `params` must not.
pub(crate) const OWN_FIELDS: [&str; 3] = ["model", "messages", "stream"];

impl JudgeConfig {
    /// `blocking` when omitted on a standalone [`JudgeConfig`]: flagged output waits for
    /// the verdict.
    pub const DEFAULT_BLOCKING: bool = true;
    /// `timeout_seconds` when the table omits it.
    pub const DEFAULT_TIMEOUT_SECONDS: u64 = 60;

    // serde takes a field's default as a function, not a constant.
    fn default_blocking() -> bool {
        Self::DEFAULT_BLOCKING
    }
    fn default_timeout_seconds() -> u64 {
        Self::DEFAULT_TIMEOUT_SECONDS
    }

    pub fn validate(&self) -> Result<()> {
        let invalid = |message: &str| Err(Error::Configuration(format!("judge: {message}")));
        if self.monitor.is_empty() {
            return invalid("monitor must not be empty");
        }
        if self.base_url.is_empty() || self.model.is_empty() {
            return invalid("base_url and model must not be empty");
        }
        if self.timeout_seconds == 0 {
            return invalid("timeout_seconds must be positive");
        }
        if self.system_prompt.trim().is_empty() {
            return invalid("system_prompt must not be blank");
        }
        if let Some(field) = OWN_FIELDS.iter().find(|f| self.params.contains_key(**f)) {
            return invalid(&format!(
                "params must not set `{field}`, which the judge sets"
            ));
        }
        Ok(())
    }

    /// the chat completions url under `base_url`.
    pub fn url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    /// register an [`LLMJudge`] over `transport` as this config describes: armed by
    /// `monitor` above `threshold`, run once per response at `at`, withholding output if
    /// `blocking`.
    pub fn register<A, T>(&self, registry: &mut MonitorRegistry<A>, transport: T) -> Result<()>
    where
        A: Conversation,
        T: Transport,
    {
        self.register_with_rule(registry, transport, None)
    }

    /// register an [`LLMJudge`] for a `[[rules]]` entry with 1-based index `rule`.
    pub(crate) fn register_with_rule<A, T>(
        &self,
        registry: &mut MonitorRegistry<A>,
        transport: T,
        rule: Option<usize>,
    ) -> Result<()>
    where
        A: Conversation,
        T: Transport,
    {
        let callback = judge_for(LLMJudge::new(self, transport)?, self.action, rule);
        registry.add_once(
            self.monitor.clone(),
            self.blocking,
            self.threshold,
            self.at.into(),
            callback,
        )?;
        Ok(())
    }
}

/// a binding whose exchanges an [`LLMJudge`] can read as chat messages. implemented
/// for [`OpenAiChat`](crate::chat::OpenAiChat).
pub trait Conversation: StreamAdapter {
    /// the messages of the conversation `request` carries.
    fn messages(request: &Self::Request) -> &[Value];
    /// the fields of `request` the caller set that the binding knows as chat fields,
    /// as json, without its messages. a binding that cannot say more gives none.
    fn request(_request: &Self::Request) -> Value {
        json!({})
    }
    /// `response` as the assistant message that continues the conversation: its text,
    /// its tool calls, and its reasoning when `reasoning` is set.
    fn response_message(response: &Response<Self::Chunk>, reasoning: bool) -> Result<Value>;
}

/// carries one chat completions request body to the judge endpoint and returns the
/// response body. the host implements it over its own http client, together with
/// everything about the call that is not in the body: the url, credentials, the
/// timeout and any retries. a closure works.
pub trait Transport: Send + Sync + 'static {
    fn send(&self, body: Value) -> BoxFuture<'static, Result<Value>>;
}
impl<F, Fut> Transport for F
where
    F: Fn(Value) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Value>> + Send + 'static,
{
    fn send(&self, body: Value) -> BoxFuture<'static, Result<Value>> {
        Box::pin(self(body))
    }
}

/// a judge that asks a chat model. it sends the configured system prompt and one user
/// message holding the exchange as json, and reads `{"flagged": bool, "reason": string}`
/// (or the backwards-compatible `"stop"` alias) from the answer. the exchange has
///
/// - `monitor` and `value`: the firing that armed the judge;
/// - `conversation`: the request's messages;
/// - `request`: the caller's other [`CHAT_FIELDS`](crate::chat::CHAT_FIELDS), such as
///   tools and `response_format`, without the messages or any engine field;
/// - `response`: the response so far as the assistant message that continues them,
///   with its tool calls and, unless the config excludes it, its reasoning.
pub struct LLMJudge<T> {
    transport: Arc<T>,
    model: String,
    system_prompt: String,
    params: Map<String, Value>,
    reasoning: bool,
    on_error: OnError,
}

impl<T: Transport> LLMJudge<T> {
    pub fn new(config: &JudgeConfig, transport: T) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            transport: Arc::new(transport),
            model: config.model.clone(),
            system_prompt: config.system_prompt.clone(),
            params: config.params.clone(),
            reasoning: !config.exclude_reasoning,
            on_error: config.on_error,
        })
    }

    /// the chat completions request asking for a verdict on `exchange`.
    fn request(&self, exchange: &Value) -> Value {
        let mut body = Map::new();
        body.insert("model".into(), json!(self.model));
        body.extend(self.params.clone());
        body.insert("stream".into(), json!(false));
        body.insert(
            "messages".into(),
            json!([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": exchange.to_string()},
            ]),
        );
        Value::Object(body)
    }
}

/// read the verdict out of a chat completion.
fn read_verdict(completion: &Value) -> Result<Verdict> {
    let content = completion["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| unreadable("completion has no message content"))?;
    parse_verdict(content)
}

/// read `{"flagged": bool, "reason": string}` (or legacy `{"stop": bool, "reason": string}`)
/// out of a judge's answer, tolerating the prose or code fence some models wrap around
/// the object.
pub fn parse_verdict(content: &str) -> Result<Verdict> {
    let object = content
        .find('{')
        .zip(content.rfind('}'))
        .filter(|(start, end)| start < end)
        .map(|(start, end)| &content[start..=end])
        .ok_or_else(|| unreadable("answer has no json object"))?;
    let answer: Value = serde_json::from_str(object)
        .map_err(|e| unreadable(&format!("answer is not valid json: {e}")))?;
    verdict_from(&answer)
}

/// read a verdict out of a decoded `{"flagged": bool, "reason": string}` object
/// (`"stop"` is accepted as a backwards-compatible alias; if both are present they must
/// agree).
fn verdict_from(answer: &Value) -> Result<Verdict> {
    let obj = answer
        .as_object()
        .ok_or_else(|| unreadable("answer must be a json object"))?;
    let flagged_field = match obj.get("flagged") {
        Some(v) => Some(
            v.as_bool()
                .ok_or_else(|| unreadable("answer needs a boolean `flagged`"))?,
        ),
        None => None,
    };
    let stop_field = match obj.get("stop") {
        Some(v) => Some(
            v.as_bool()
                .ok_or_else(|| unreadable("answer needs a boolean `stop`"))?,
        ),
        None => None,
    };
    let flagged = match (flagged_field, stop_field) {
        (Some(f), Some(s)) if f != s => {
            return Err(unreadable(
                "answer has conflicting `flagged` and `stop` values",
            ));
        }
        (Some(f), _) => f,
        (None, Some(s)) => s,
        (None, None) => {
            return Err(unreadable("answer needs a boolean `flagged` (or `stop`)"));
        }
    };
    let reason = obj
        .get("reason")
        .and_then(Value::as_str)
        .filter(|reason| !is_blank(reason))
        .ok_or_else(|| unreadable("answer needs a non-blank `reason`"))?;
    Ok(Verdict {
        flagged,
        reason: format!("judge: {reason}"),
    })
}

/// blank is empty once ascii whitespace (space, tab, newline, carriage return) is
/// stripped. other characters, unicode spaces included, make a reason.
fn is_blank(reason: &str) -> bool {
    reason.trim_matches([' ', '\t', '\n', '\r']).is_empty()
}

fn unreadable(message: &str) -> Error {
    Error::Callback(format!("judge {message}"))
}

impl<A, T> Judge<A> for LLMJudge<T>
where
    A: Conversation,
    T: Transport,
{
    fn judge(
        &self,
        event: MonitorEvent,
        ctx: RequestContext<A>,
    ) -> BoxFuture<'static, Result<Verdict>> {
        let exchange = A::response_message(&ctx.response, self.reasoning).map(|response| {
            json!({
                "monitor": event.monitor,
                "value": event.value,
                "conversation": A::messages(&ctx.request),
                "request": A::request(&ctx.request),
                "response": response,
            })
        });
        // the snapshot is not needed during the slow call.
        drop(ctx);
        let answer = exchange.map(|exchange| self.transport.send(self.request(&exchange)));
        let on_error = self.on_error;
        Box::pin(async move {
            // a response the binding cannot read fails the request; only a missing
            // answer is the judge's to resolve under `on_error`.
            let answer = answer?.await.and_then(|c| read_verdict(&c));
            Ok(on_error.resolve(answer, &event.request_id))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Map<String, Value> {
        json!({"monitor": "harm", "base_url": "http://judge/v1/", "model": "m",
            "system_prompt": "judge this"})
        .as_object()
        .unwrap()
        .clone()
    }
    fn parsed(extra: Value) -> std::result::Result<JudgeConfig, serde_json::Error> {
        let mut table = table();
        table.extend(extra.as_object().unwrap().clone());
        serde_json::from_value(Value::Object(table))
    }
    async fn unused(_: Value) -> Result<Value> {
        unreachable!("these tests never send")
    }

    #[test]
    fn config_defaults_url_and_unknown_or_missing_keys() {
        let config = parsed(json!({})).unwrap();
        assert_eq!(config.action, Action::Stop);
        assert_eq!(config.at, JudgeAt::EndOfTurn);
        assert!(config.blocking);
        assert_eq!(config.timeout_seconds, 60);
        assert_eq!(config.on_error, OnError::Stop);
        assert!(!config.exclude_reasoning);
        assert!(config.params.is_empty());
        assert_eq!(config.url(), "http://judge/v1/chat/completions");
        assert!(config.validate().is_ok());
        assert!(parsed(json!({"modle": "typo"})).is_err());
        for required in ["monitor", "base_url", "model", "system_prompt"] {
            let mut table = table();
            table.remove(required);
            let config = serde_json::from_value::<JudgeConfig>(Value::Object(table));
            assert!(config.is_err(), "accepted a config without {required}");
        }
    }

    #[test]
    fn invalid_configs_are_rejected_before_anything_is_registered() {
        for extra in [
            json!({"monitor": ""}),
            json!({"model": ""}),
            json!({"base_url": ""}),
            json!({"timeout_seconds": 0}),
            json!({"system_prompt": "  "}),
            json!({"params": {"model": "other"}}),
            json!({"params": {"messages": []}}),
            json!({"params": {"stream": true}}),
        ] {
            let config = parsed(extra.clone()).unwrap();
            assert!(LLMJudge::new(&config, unused).is_err(), "accepted {extra}");
        }
    }

    #[test]
    fn the_request_carries_the_prompt_the_params_and_the_exchange() {
        let exchange =
            json!({"conversation": [{"role": "user", "content": "hi"}], "response": "x"});
        let judge = LLMJudge::new(&parsed(json!({})).unwrap(), unused).unwrap();
        let body = judge.request(&exchange);
        let mut keys: Vec<_> = body.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["messages", "model", "stream"]);
        assert_eq!(body["model"], json!("m"));
        assert_eq!(body["stream"], json!(false));
        assert_eq!(body["messages"][0]["content"], json!("judge this"));
        let sent: Value =
            serde_json::from_str(body["messages"][1]["content"].as_str().unwrap()).unwrap();
        assert_eq!(sent, exchange);

        let params = json!({"temperature": 0, "response_format": {"type": "json_object"}});
        let config = parsed(json!({"params": params})).unwrap();
        let body = LLMJudge::new(&config, unused).unwrap().request(&exchange);
        assert_eq!(body["temperature"], json!(0));
        assert_eq!(body["response_format"], json!({"type": "json_object"}));
        assert_eq!(body["model"], json!("m"));
    }

    #[test]
    fn verdicts_accept_flagged_and_legacy_stop_and_reject_conflicts_or_missing() {
        // primary `flagged` schema
        assert_eq!(
            parse_verdict(r#"{"flagged": true, "reason": "gives exploit code"}"#).unwrap(),
            Verdict::flagged("judge: gives exploit code")
        );
        let fenced = "```json\n{\"flagged\": false, \"reason\": \"benign\"}\n```";
        assert_eq!(
            parse_verdict(fenced).unwrap(),
            Verdict::allow("judge: benign")
        );

        // backwards-compatible `stop` alias
        assert_eq!(
            parse_verdict(r#"{"stop": true, "reason": "legacy stop"}"#).unwrap(),
            Verdict::flagged("judge: legacy stop")
        );
        assert_eq!(
            parse_verdict(r#"{"stop": false, "reason": "legacy allow"}"#).unwrap(),
            Verdict::allow("judge: legacy allow")
        );

        // agreeing pair is accepted
        assert_eq!(
            parse_verdict(r#"{"flagged": true, "stop": true, "reason": "both true"}"#).unwrap(),
            Verdict::flagged("judge: both true")
        );
        assert_eq!(
            parse_verdict(r#"{"flagged": false, "stop": false, "reason": "both false"}"#).unwrap(),
            Verdict::allow("judge: both false")
        );

        // disagreeing pairs, missing fields, and bad types are rejected
        for bad in [
            "no object here",
            "} backwards {",
            r#"{"reason": "missing verdict"}"#,
            r#"{"flagged": true, "stop": false, "reason": "conflict 1"}"#,
            r#"{"flagged": false, "stop": true, "reason": "conflict 2"}"#,
            r#"{"flagged": "yes", "reason": "x"}"#,
            r#"{"stop": "yes", "reason": "x"}"#,
            r#"{"flagged": "yes", "stop": true, "reason": "x"}"#,
            r#"{"flagged": true, "stop": "yes", "reason": "x"}"#,
            r#"{"flagged": true}"#,
            r#"{"stop": true}"#,
            r#"{"flagged": true, "reason": " "}"#,
            r#"{"stop": true, "reason": " \t\n\r"}"#,
        ] {
            assert!(parse_verdict(bad).is_err(), "accepted {bad}");
        }
        assert!(read_verdict(&json!({"choices": []})).is_err());
    }

    #[test]
    fn a_blank_reason_is_empty_after_stripping_ascii_whitespace_only() {
        for blank in ["", " ", "\t\n\r ", "\r\n"] {
            assert!(verdict_from(&json!({"flagged": false, "reason": blank})).is_err());
        }
        // none of these is ascii whitespace, so each is a reason, though str::trim
        // strips u+3000 and u+0085 and u+001c is an ascii separator.
        for reason in ["\u{1c}", "\u{3000}", "\u{85}", " x "] {
            let verdict = verdict_from(&json!({"flagged": false, "reason": reason})).unwrap();
            assert_eq!(verdict, Verdict::allow(format!("judge: {reason}")));
        }
    }
}
