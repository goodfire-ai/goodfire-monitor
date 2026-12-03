//! a rules file: the toml a gateway reads to decide what to do with monitor events.
//!
//! the file has top-level keys for what the client sees, an optional `[session]` table,
//! an optional top-level `[judge]` table providing shared judge defaults, and one
//! `[[rules]]` table per rule (probe-only or judge-confirmed). it parses into
//! [`MonitorRules`], which builds the [`MonitorRegistry`] in file order.
//!
//! ```toml
//! expose_scores = false
//! expose_decisions = true
//!
//! [session]
//! hold = "lookahead"
//!
//! [judge]
//! base_url = "https://openrouter.ai/api/v1"
//! model = "google/gemini-2.5-flash"
//! api_key_env = "OPENROUTER_API_KEY"
//!
//! [[rules]]
//! monitor = "harm"
//! action = "stop"
//! threshold = 0.05
//! judge = { system_prompt_file = "constitution.md" }
//! ```

use crate::{
    judge::{Conversation, JudgeAt, JudgeConfig, OnError, Transport, OWN_FIELDS},
    Error, Hold, MonitorRegistry, Result, SessionConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::Path;

/// what a rule does when it fires.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    /// end the response with `finish_reason: "content_filter"`.
    #[default]
    Stop,
    /// record the event through `tracing` (and in `monitor_decisions` when exposed).
    Log,
}

impl Action {
    pub fn as_str(self) -> &'static str {
        match self {
            Action::Stop => "stop",
            Action::Log => "log",
        }
    }

    /// default `blocking` value when a `[[rules]]` entry omits it.
    pub fn default_blocking(self) -> bool {
        match self {
            Action::Stop => true,
            Action::Log => false,
        }
    }

    /// default `on_error` value for a judged rule when neither `[judge]` nor `rule.judge`
    /// sets it.
    pub fn default_on_error(self) -> OnError {
        match self {
            Action::Stop => OnError::Stop,
            Action::Log => OnError::Allow,
        }
    }
}

/// one `[[rules]]` entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    pub monitor: String,
    pub action: Action,
    /// whether output is gated until the rule's evaluation completes. defaults to `true`
    /// for `action = "stop"` and `false` for `action = "log"`.
    pub blocking: bool,
    /// fire (or arm the judge) only for values strictly above this; unset fires on every
    /// event.
    pub threshold: Option<f64>,
    /// optional LLM judge; when set, the probe arms the judge and the rule fires only
    /// when the judge confirms `flagged: true` (or `on_error = "stop"` triggers on error).
    pub judge: Option<JudgeConfig>,
}

/// a parsed rules file. unknown keys are errors.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MonitorRules {
    /// return monitor scores to the client. off by default: live scores help a client
    /// tune a prompt to stay under a threshold.
    pub expose_scores: bool,
    /// return the confirmed firing rules to the client, on the finished choice. off by
    /// default.
    pub expose_decisions: bool,
    /// client-visible assistant text returned with a `content_filter` finish. requires
    /// `hold = "full"`, so no model output can precede the replacement.
    pub content_filter_message: Option<String>,
    /// how output is held. without `hold` or `lookahead_segments`, a file with a blocking
    /// `stop` rule or blocking judge holds [`STOP_LOOKAHEAD_SEGMENTS`].
    pub session: SessionConfig,
    pub rules: Vec<Rule>,
}

/// the default lookahead with a blocking `stop` rule or a blocking judge: an engine sends
/// each output's unscored last token as its own segment, and its event comes with the
/// next one.
pub const STOP_LOOKAHEAD_SEGMENTS: usize = 2;

/// the judge key naming a file that holds the system prompt, read relative to the rules
/// file.
const SYSTEM_PROMPT_FILE: &str = "system_prompt_file";

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Configuration(format!("monitor rules: {message}"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMonitorRules {
    #[serde(default)]
    expose_scores: bool,
    #[serde(default)]
    expose_decisions: bool,
    #[serde(default)]
    content_filter_message: Option<String>,
    #[serde(default)]
    session: SessionConfig,
    #[serde(default)]
    rules: Vec<RawRule>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRule {
    monitor: String,
    action: Action,
    #[serde(default)]
    blocking: Option<bool>,
    #[serde(default)]
    threshold: Option<f64>,
    #[serde(default)]
    judge: Option<toml::Table>,
}

#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawJudgeSpec {
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    api_key_env: Option<String>,
    #[serde(default)]
    timeout_seconds: Option<u64>,
    #[serde(default)]
    at: Option<JudgeAt>,
    #[serde(default)]
    on_error: Option<OnError>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    system_prompt_file: Option<String>,
    #[serde(default)]
    params: Option<Map<String, Value>>,
    #[serde(default)]
    exclude_reasoning: Option<bool>,
}

impl MonitorRules {
    /// rules from `text`; a judge's relative `system_prompt_file` is read from the
    /// current directory.
    pub fn parse(text: &str) -> Result<Self> {
        Self::parse_in(text, Path::new("."))
    }

    /// rules from `text`; a judge's relative `system_prompt_file` is read from `dir`.
    pub fn parse_in(text: &str, dir: &Path) -> Result<Self> {
        Self::parse_with_loader(text, |file| {
            let path = dir.join(file);
            std::fs::read_to_string(&path).map_err(|e| {
                Error::Configuration(format!(
                    "cannot read {SYSTEM_PROMPT_FILE} {}: {e}",
                    path.display()
                ))
            })
        })
    }

    /// rules from `text`; a judge's `system_prompt_file` is loaded with `load_file`.
    pub fn parse_with_loader<F>(text: &str, mut load_file: F) -> Result<Self>
    where
        F: FnMut(&str) -> Result<String>,
    {
        let mut raw: toml::Table = toml::from_str(text).map_err(invalid)?;
        let judge_defaults = match raw.remove("judge") {
            None => None,
            Some(toml::Value::Array(_)) => {
                return Err(invalid(
                    "top-level [[judge]] is no longer supported; attach `judge = { ... }` to \
                     each [[rules]] entry (and optionally set shared defaults in [judge])",
                ));
            }
            Some(toml::Value::Table(table)) => Some(parse_judge_defaults(table)?),
            Some(_) => {
                return Err(invalid("[judge] must be a table of shared judge defaults"));
            }
        };

        let session_set = raw
            .get("session")
            .and_then(toml::Value::as_table)
            .is_some_and(|session| {
                session.contains_key("hold") || session.contains_key("lookahead_segments")
            });

        let raw_rules: RawMonitorRules = toml::Value::Table(raw).try_into().map_err(invalid)?;

        let mut rules = Vec::with_capacity(raw_rules.rules.len());
        for (i, raw_rule) in raw_rules.rules.into_iter().enumerate() {
            let rule_num = i + 1;
            if raw_rule.monitor.is_empty() {
                return Err(invalid(format!(
                    "rule {rule_num}: monitor must not be empty"
                )));
            }
            if let Some(t) = raw_rule.threshold {
                if !t.is_finite() {
                    return Err(invalid(format!(
                        "rule {rule_num}: threshold must be a finite number"
                    )));
                }
            }
            let blocking = raw_rule
                .blocking
                .unwrap_or_else(|| raw_rule.action.default_blocking());
            let judge = match raw_rule.judge {
                Some(table) => Some(
                    parse_rule_judge(
                        table,
                        judge_defaults.as_ref(),
                        &raw_rule.monitor,
                        raw_rule.action,
                        blocking,
                        raw_rule.threshold,
                        &mut load_file,
                    )
                    .map_err(|e| invalid(format!("rule {rule_num} judge: {e}")))?,
                ),
                None => None,
            };
            rules.push(Rule {
                monitor: raw_rule.monitor,
                action: raw_rule.action,
                blocking,
                threshold: raw_rule.threshold,
                judge,
            });
        }

        let mut parsed = MonitorRules {
            expose_scores: raw_rules.expose_scores,
            expose_decisions: raw_rules.expose_decisions,
            content_filter_message: raw_rules.content_filter_message,
            session: raw_rules.session,
            rules,
        };

        let holds = parsed
            .rules
            .iter()
            .any(|rule| rule.blocking && (rule.action == Action::Stop || rule.judge.is_some()));
        if holds && !session_set {
            parsed.session.lookahead_segments = STOP_LOOKAHEAD_SEGMENTS;
        }
        parsed.session.validate().map_err(invalid)?;
        if parsed
            .content_filter_message
            .as_deref()
            .is_some_and(|message| message.trim().is_empty())
        {
            return Err(invalid("content_filter_message must not be empty"));
        }
        if parsed.content_filter_message.is_some() && parsed.session.hold != Hold::Full {
            return Err(invalid(
                "content_filter_message requires session hold = \"full\" so filtered model \
                 output cannot reach the client",
            ));
        }
        Ok(parsed)
    }

    /// rules from the file at `path`; a judge's relative `system_prompt_file` is read
    /// from the file's directory.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| invalid(format!("cannot read {}: {e}", path.display())))?;
        Self::parse_in(&text, path.parent().unwrap_or_else(|| Path::new(".")))
    }

    /// every judge configured across `rules`, in file order.
    pub fn judges(&self) -> impl Iterator<Item = &JudgeConfig> {
        self.rules.iter().filter_map(|rule| rule.judge.as_ref())
    }

    /// one registration per `[[rules]]` entry, in file order. rules without a judge run
    /// inline on probe events; rules with a judge arm the judge over the transport
    /// `transport` builds for it.
    pub fn registry_with<A, T>(
        &self,
        transport: impl Fn(&JudgeConfig) -> Result<T>,
    ) -> Result<MonitorRegistry<A>>
    where
        A: Conversation,
        T: Transport,
    {
        let mut registry = MonitorRegistry::default();
        for (i, rule) in self.rules.iter().enumerate() {
            let rule_number = i + 1;
            if let Some(judge) = &rule.judge {
                judge.register_with_rule(&mut registry, transport(judge)?, Some(rule_number))?;
            } else {
                match rule.action {
                    Action::Stop => registry.add_stop_rule(
                        rule.monitor.clone(),
                        rule.blocking,
                        rule.threshold,
                        rule_number,
                    ),
                    Action::Log => {
                        registry.add_log_rule(rule.monitor.clone(), rule.threshold, rule_number)
                    }
                }
                .map_err(|e| {
                    invalid(format!(
                        "rule {rule_number} for monitor {}: {e}",
                        rule.monitor
                    ))
                })?;
            }
        }
        Ok(registry)
    }
}

/// reject legacy rule-level keys placed inside a `[judge]` or `rule.judge` table with a
/// helpful error message before strict deserialization.
fn reject_misplaced_judge_keys(
    table: &toml::Table,
    is_top_level: bool,
) -> std::result::Result<(), String> {
    if table.contains_key("monitor") {
        if is_top_level {
            return Err(
                "top-level [judge] provides shared defaults only; move `monitor` and judge \
                 configuration onto a [[rules]] entry's `judge = { ... }` table"
                    .to_owned(),
            );
        }
        return Err("`monitor` belongs on [[rules]], not inside `judge`".to_owned());
    }
    if table.contains_key("threshold") {
        return Err("`threshold` belongs on [[rules]], not inside `judge`".to_owned());
    }
    if table.contains_key("hold") {
        return Err("`hold` is replaced by `blocking` on [[rules]]".to_owned());
    }
    if table.contains_key("blocking") {
        return Err("`blocking` belongs on [[rules]], not inside `judge`".to_owned());
    }
    if table.contains_key("action") {
        return Err("`action` belongs on [[rules]], not inside `judge`".to_owned());
    }
    Ok(())
}

fn parse_raw_judge_spec(
    table: toml::Table,
    is_top_level: bool,
) -> std::result::Result<RawJudgeSpec, String> {
    reject_misplaced_judge_keys(&table, is_top_level)?;
    // json has no nan or infinity: serde_json would write them as null.
    if let Some(key) = non_finite(&table) {
        return Err(format!("{key} must be a finite number"));
    }
    let value = serde_json::to_value(&table).map_err(|e| e.to_string())?;
    let spec: RawJudgeSpec = serde_json::from_value(value).map_err(|e| e.to_string())?;
    if spec.system_prompt.is_some() && spec.system_prompt_file.is_some() {
        return Err(format!(
            "set system_prompt or {SYSTEM_PROMPT_FILE}, not both"
        ));
    }
    if let Some(base_url) = &spec.base_url {
        validate_base_url(base_url)?;
    }
    if let Some(timeout) = spec.timeout_seconds {
        if timeout == 0 {
            return Err("timeout_seconds must be positive".to_owned());
        }
    }
    if let Some(params) = &spec.params {
        if let Some(field) = OWN_FIELDS.iter().find(|f| params.contains_key(**f)) {
            return Err(format!(
                "params must not set `{field}`, which the judge sets"
            ));
        }
    }
    Ok(spec)
}

fn parse_judge_defaults(table: toml::Table) -> Result<RawJudgeSpec> {
    parse_raw_judge_spec(table, true).map_err(|e| invalid(format!("[judge]: {e}")))
}

fn parse_rule_judge<F>(
    table: toml::Table,
    defaults: Option<&RawJudgeSpec>,
    monitor: &str,
    action: Action,
    blocking: bool,
    threshold: Option<f64>,
    load_file: &mut F,
) -> std::result::Result<JudgeConfig, String>
where
    F: FnMut(&str) -> Result<String>,
{
    let spec = parse_raw_judge_spec(table, false)?;
    let default = defaults.cloned().unwrap_or_default();

    let base_url = spec
        .base_url
        .or(default.base_url)
        .ok_or_else(|| "missing required field `base_url`".to_owned())?;
    let model = spec
        .model
        .or(default.model)
        .ok_or_else(|| "missing required field `model`".to_owned())?;
    let api_key_env = spec.api_key_env.or(default.api_key_env);
    let timeout_seconds = spec
        .timeout_seconds
        .or(default.timeout_seconds)
        .unwrap_or(JudgeConfig::DEFAULT_TIMEOUT_SECONDS);
    let at = spec.at.or(default.at).unwrap_or_default();
    let on_error = spec
        .on_error
        .or(default.on_error)
        .unwrap_or_else(|| action.default_on_error());
    let exclude_reasoning = spec
        .exclude_reasoning
        .or(default.exclude_reasoning)
        .unwrap_or(false);

    // merge params: start with top-level defaults, rule keys win on conflict.
    let mut params = default.params.unwrap_or_default();
    if let Some(rule_params) = spec.params {
        params.extend(rule_params);
    }

    // system_prompt / system_prompt_file: rule overrides top-level default.
    let system_prompt = if let Some(prompt) = spec.system_prompt {
        prompt
    } else if let Some(file) = spec.system_prompt_file {
        load_prompt(load_file, &file)?
    } else if let Some(prompt) = default.system_prompt {
        prompt
    } else if let Some(file) = default.system_prompt_file {
        load_prompt(load_file, &file)?
    } else {
        return Err(format!(
            "missing required field `system_prompt` or `{SYSTEM_PROMPT_FILE}`"
        ));
    };

    let config = JudgeConfig {
        monitor: monitor.to_owned(),
        action,
        threshold,
        at,
        blocking,
        base_url,
        model,
        api_key_env,
        timeout_seconds,
        on_error,
        system_prompt,
        params,
        exclude_reasoning,
    };
    config.validate().map_err(|e| e.to_string())?;
    validate_base_url(&config.base_url)?;
    Ok(config)
}

fn load_prompt<F>(load_file: &mut F, file: &str) -> std::result::Result<String, String>
where
    F: FnMut(&str) -> Result<String>,
{
    load_file(file).map_err(|e| match e {
        Error::Configuration(message) => message,
        other => other.to_string(),
    })
}

fn validate_base_url(base_url: &str) -> std::result::Result<(), String> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let authority = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .ok_or_else(|| format!("base_url must be http or https, got {url}"))?;
    if authority.starts_with('/') {
        return Err(format!("base_url gives an invalid url {url}"));
    }
    // JudgeConfig::url() appends `/chat/completions` directly, so a query string or
    // fragment on base_url would corrupt the endpoint path.
    if base_url.contains('#') {
        return Err(format!(
            "base_url must not contain a fragment, got {base_url}"
        ));
    }
    let uri: http::Uri = url
        .parse()
        .map_err(|_| format!("base_url gives an invalid url {url}"))?;
    if uri.query().is_some() {
        return Err(format!(
            "base_url must not contain a query string, got {base_url}"
        ));
    }
    Ok(())
}

/// the key of the first float in `table` that is nan or infinite, nested tables and
/// arrays included.
fn non_finite(table: &toml::Table) -> Option<String> {
    fn find(key: &str, value: &toml::Value) -> Option<String> {
        match value {
            toml::Value::Float(f) if !f.is_finite() => Some(key.to_owned()),
            toml::Value::Table(table) => table
                .iter()
                .find_map(|(k, v)| find(&format!("{key}.{k}"), v)),
            toml::Value::Array(values) => values.iter().find_map(|v| find(key, v)),
            _ => None,
        }
    }
    table.iter().find_map(|(k, v)| find(k, v))
}

/// the bearer token `config.api_key_env` names, looked up with `env` (the process
/// environment, for most hosts). a judge that names a variable which is unset or blank
/// is an error, so a host that calls this at startup fails there and not on the first
/// request. `None` when the judge names no variable.
pub fn api_key(
    config: &JudgeConfig,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Option<String>> {
    let Some(name) = &config.api_key_env else {
        return Ok(None);
    };
    match env(name) {
        Some(key) if !key.trim().is_empty() => Ok(Some(key)),
        _ => Err(invalid(format!(
            "judge for monitor {}: api_key_env {name} is not set",
            config.monitor
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::OpenAiChat;
    use serde_json::{json, Value};
    use std::path::PathBuf;

    /// a transport for tests that never send; it would answer null.
    fn unused(_: Value) -> std::future::Ready<Result<Value>> {
        std::future::ready(Ok(Value::Null))
    }

    const JUDGE_DEFAULTS: &str = "[judge]\nbase_url='http://judge/v1'\nmodel='m'\n";

    fn registry(rules: &MonitorRules) -> Result<MonitorRegistry<OpenAiChat>> {
        rules.registry_with(|_| Ok(unused))
    }

    /// a fresh directory under the system temp dir for one test.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "goodfire-monitor-rules-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_rules_with_action_defaults_and_builds_registry_in_order() {
        let rules = MonitorRules::parse(
            r#"
            content_filter_message = "I can't assist with that request."
            expose_decisions = true

            [session]
            hold = "full"

            [[rules]]
            monitor = "a"
            action = "log"

            [[rules]]
            monitor = "b"
            action = "stop"
            threshold = 0.9
            "#,
        )
        .unwrap();
        assert_eq!(
            rules.content_filter_message.as_deref(),
            Some("I can't assist with that request.")
        );
        assert_eq!(rules.session.hold, Hold::Full);
        assert!(rules.expose_decisions);
        assert!(!rules.expose_scores);
        assert_eq!(rules.session.lookahead_segments, 1);
        assert!(!rules.rules[0].blocking);
        assert!(rules.rules[1].blocking);
        assert_eq!(rules.rules[1].threshold, Some(0.9));
        let registry = registry(&rules).unwrap();
        assert_eq!(registry.names(), vec!["a", "b"]);
        assert_eq!(registry.len(), 2);
    }

    #[test]
    fn rejects_legacy_top_level_judge_array_and_monitor_in_defaults() {
        let legacy_array = r#"
            [[rules]]
            monitor = "harm"
            action = "log"

            [[judge]]
            monitor = "harm"
            base_url = "http://judge/v1"
            model = "m"
            system_prompt = "judge this"
        "#;
        let err = MonitorRules::parse(legacy_array).unwrap_err().to_string();
        assert!(err.contains("[[judge]]"), "{err}");

        let legacy_single = r#"
            [[rules]]
            monitor = "harm"
            action = "log"

            [judge]
            monitor = "harm"
            base_url = "http://judge/v1"
            model = "m"
            system_prompt = "judge this"
        "#;
        let err = MonitorRules::parse(legacy_single).unwrap_err().to_string();
        assert!(err.contains("shared defaults"), "{err}");
    }

    #[test]
    fn unified_rules_inherit_judge_defaults_override_fields_and_merge_params() {
        let rules = MonitorRules::parse(
            r#"
            [judge]
            base_url = "http://127.0.0.1:8001/v1"
            model = "default-model"
            api_key_env = "JUDGE_API_KEY"
            params = { reasoning_effort = "low", temperature = 0.1 }

            [[rules]]
            monitor = "cbrne"
            action = "stop"
            threshold = 0.5
            judge = { system_prompt = "cbrne policy", at = "firing", params = { temperature = 0.0, max_tokens = 256 } }

            [[rules]]
            monitor = "eval-awareness"
            action = "log"
            threshold = 0.3
            judge = { system_prompt = "eval policy", model = "override-model", exclude_reasoning = true }
            "#,
        )
        .unwrap();

        assert_eq!(rules.rules.len(), 2);
        assert_eq!(rules.judges().count(), 2);

        let r0 = &rules.rules[0];
        assert_eq!(r0.action, Action::Stop);
        assert!(r0.blocking);
        let j0 = r0.judge.as_ref().unwrap();
        assert_eq!(j0.monitor, "cbrne");
        assert_eq!(j0.action, Action::Stop);
        assert!(j0.blocking);
        assert_eq!(j0.threshold, Some(0.5));
        assert_eq!(j0.base_url, "http://127.0.0.1:8001/v1");
        assert_eq!(j0.model, "default-model");
        assert_eq!(j0.api_key_env.as_deref(), Some("JUDGE_API_KEY"));
        assert_eq!(j0.at, JudgeAt::Firing);
        assert_eq!(j0.on_error, OnError::Stop);
        assert_eq!(j0.params["reasoning_effort"], json!("low"));
        assert_eq!(j0.params["temperature"], json!(0.0));
        assert_eq!(j0.params["max_tokens"], json!(256));

        let r1 = &rules.rules[1];
        assert_eq!(r1.action, Action::Log);
        assert!(!r1.blocking);
        let j1 = r1.judge.as_ref().unwrap();
        assert_eq!(j1.monitor, "eval-awareness");
        assert_eq!(j1.action, Action::Log);
        assert!(!j1.blocking);
        assert_eq!(j1.threshold, Some(0.3));
        assert_eq!(j1.model, "override-model");
        assert_eq!(j1.at, JudgeAt::EndOfTurn);
        assert_eq!(j1.on_error, OnError::Allow);
        assert!(j1.exclude_reasoning);
        assert_eq!(j1.params["reasoning_effort"], json!("low"));
        assert_eq!(j1.params["temperature"], json!(0.1));

        let reg = registry(&rules).unwrap();
        assert_eq!(reg.len(), 2);
        assert_eq!(reg.names(), vec!["cbrne", "eval-awareness"]);
    }

    #[test]
    fn top_level_judge_on_error_default_can_be_overridden_by_rule() {
        let rules = MonitorRules::parse(
            r#"
            [judge]
            base_url = "http://judge/v1"
            model = "m"
            on_error = "allow"

            [[rules]]
            monitor = "a"
            action = "stop"
            judge = { system_prompt = "p1" }

            [[rules]]
            monitor = "b"
            action = "stop"
            judge = { system_prompt = "p2", on_error = "stop" }
            "#,
        )
        .unwrap();
        assert_eq!(
            rules.rules[0].judge.as_ref().unwrap().on_error,
            OnError::Allow
        );
        assert_eq!(
            rules.rules[1].judge.as_ref().unwrap().on_error,
            OnError::Stop
        );
    }

    #[test]
    fn rejects_unknown_fields_and_bad_values() {
        for text in [
            "[[rules]]\nmonitor='a'\naction='stop'\nblocking=true\nfoo=1",
            "[[rules]]\nmonitor='a'\naction='nuke'\nblocking=true",
            "[session]\nlookahead_segments=0",
            "expose_decisions='yes'",
            "unknown_key=1",
            "[[rules]]\nmonitor='a'\naction='stop'\nthreshold=nan",
            "[[rules]]\nmonitor=''\naction='stop'",
            "judge=1",
        ] {
            assert!(MonitorRules::parse(text).is_err(), "{text}");
        }
        // thresholds are any finite float: >1 and <0 are accepted.
        let over = MonitorRules::parse(
            "[[rules]]\nmonitor='a'\naction='stop'\nthreshold=1.5\n\
             [[rules]]\nmonitor='b'\naction='log'\nthreshold=-2.5",
        )
        .unwrap();
        assert!(registry(&over).is_ok());
        assert!(registry(&MonitorRules::parse("").unwrap())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn blocking_stop_or_blocking_judge_holds_one_segment_unless_session_is_set() {
        let session = |text: &str| MonitorRules::parse(text).unwrap().session;
        let stop = "[[rules]]\nmonitor='a'\naction='stop'\nthreshold=0.9\n";
        let log = "[[rules]]\nmonitor='a'\naction='log'\nthreshold=0.5\n";
        assert_eq!(
            session(stop),
            SessionConfig {
                hold: Hold::Lookahead,
                lookahead_segments: STOP_LOOKAHEAD_SEGMENTS,
            }
        );
        assert_eq!(session(log), SessionConfig::default());
        let unblocked = "[[rules]]\nmonitor='a'\naction='stop'\nblocking=false\n";
        assert_eq!(session(unblocked), SessionConfig::default());
        let one = session(&format!("{stop}[session]\nlookahead_segments=1\n"));
        assert_eq!(one.lookahead_segments, 1);
        let full = session(&format!("{stop}[session]\nhold='full'\n"));
        assert_eq!(full.hold, Hold::Full);

        // judged stop rule defaults to blocking=true -> lookahead 2
        let judged_stop = format!(
            "{JUDGE_DEFAULTS}[[rules]]\nmonitor='harm'\naction='stop'\n\
             judge={{system_prompt='p'}}\n"
        );
        assert_eq!(
            session(&judged_stop).lookahead_segments,
            STOP_LOOKAHEAD_SEGMENTS
        );

        // judged stop rule with blocking=false -> lookahead 1
        let judged_stop_unblocked = format!(
            "{JUDGE_DEFAULTS}[[rules]]\nmonitor='harm'\naction='stop'\nblocking=false\n\
             judge={{system_prompt='p'}}\n"
        );
        assert_eq!(session(&judged_stop_unblocked).lookahead_segments, 1);

        // judged log rule defaults to blocking=false -> lookahead 1
        let judged_log = format!(
            "{JUDGE_DEFAULTS}[[rules]]\nmonitor='harm'\naction='log'\n\
             judge={{system_prompt='p'}}\n"
        );
        assert_eq!(session(&judged_log).lookahead_segments, 1);
    }

    #[test]
    fn content_filter_message_requires_full_hold_and_nonempty_text() {
        for text in [
            "content_filter_message='blocked'",
            "content_filter_message='blocked'\n[session]\nhold='lookahead'",
            "content_filter_message='   '\n[session]\nhold='full'",
        ] {
            assert!(MonitorRules::parse(text).is_err(), "{text}");
        }
        let rules = MonitorRules::parse("content_filter_message='blocked'\n[session]\nhold='full'")
            .unwrap();
        assert_eq!(rules.content_filter_message.as_deref(), Some("blocked"));
    }

    #[test]
    fn bad_judge_tables_fail_with_a_reason() {
        let rule_with = |extra: &str| {
            MonitorRules::parse(&format!(
                "[[rules]]\nmonitor='harm'\naction='stop'\n\
                 [rules.judge]\nmodel='m'\nsystem_prompt='judge this'\n{extra}"
            ))
            .unwrap_err()
            .to_string()
        };
        for (extra, reason) in [
            ("base_url = 'http://j/v1'\nmodle = 'x'", "unknown field"),
            (
                "base_url = 'http://j/v1'\nsystem_prompt_file = 'p.md'",
                "not both",
            ),
            ("base_url = 'ftp://j/v1'", "http or https"),
            ("base_url = 'http:///v1'", "invalid url"),
            ("base_url = 'http://host/v1?api-version=1'", "query string"),
            ("base_url = 'http://host/v1#frag'", "fragment"),
            ("base_url = 'http://j/v1'\nhold = true", "blocking"),
            (
                "base_url = 'http://j/v1'\nmonitor = 'x'",
                "belongs on [[rules]]",
            ),
            (
                "base_url = 'http://j/v1'\nthreshold = 0.5",
                "belongs on [[rules]]",
            ),
            ("base_url = 'http://j/v1'\ntimeout_seconds = 0", "positive"),
            ("base_url = 'http://j/v1'\nat = 'later'", "unknown variant"),
            (
                "base_url = 'http://j/v1'\non_error = 'retry'",
                "unknown variant",
            ),
            (
                "base_url = 'http://j/v1'\n[rules.judge.params]\ntemperature = inf",
                "params.temperature must be a finite number",
            ),
            (
                "base_url = 'http://j/v1'\n[rules.judge.params]\nmodel = 'x'",
                "params must not set",
            ),
        ] {
            let error = rule_with(extra);
            assert!(error.contains(reason), "{extra}: {error}");
        }

        let missing = MonitorRules::parse(
            "[[rules]]\nmonitor='harm'\naction='stop'\n\
             judge={base_url='http://j/v1', model='m', system_prompt_file='no-such-constitution.md'}",
        )
        .unwrap_err()
        .to_string();
        assert!(missing.contains("cannot read"), "{missing}");
    }

    #[test]
    fn a_constitution_file_is_read_relative_to_the_rules_file() {
        let dir = scratch("constitution");
        std::fs::write(dir.join("constitution.md"), "rule 1: no exploits").unwrap();
        let path = dir.join("rules.toml");
        std::fs::write(
            &path,
            format!(
                "{JUDGE_DEFAULTS}[[rules]]\nmonitor='harm'\naction='stop'\n\
                 judge={{system_prompt_file='constitution.md'}}\n"
            ),
        )
        .unwrap();
        let rules = MonitorRules::load(&path).unwrap();
        assert_eq!(
            rules.rules[0].judge.as_ref().unwrap().system_prompt,
            "rule 1: no exploits"
        );
        std::fs::remove_dir_all(dir).unwrap();
        assert!(MonitorRules::load(path).is_err());
    }

    #[test]
    fn parse_with_loader_resolves_relative_prompt_files_and_propagates_errors() {
        let toml = format!(
            "{JUDGE_DEFAULTS}system_prompt_file = 'policies/default.md'\n\
             [[rules]]\nmonitor='cbrne'\naction='stop'\n\
             judge={{system_prompt_file='policies/cbrne.md'}}\n\
             [[rules]]\nmonitor='eval'\naction='log'\n\
             judge={{}}\n"
        );
        let mut seen = Vec::new();
        let rules = MonitorRules::parse_with_loader(&toml, |path| {
            seen.push(path.to_owned());
            match path {
                "policies/cbrne.md" => Ok("cbrne policy".to_owned()),
                "policies/default.md" => Ok("default policy".to_owned()),
                other => Err(Error::Configuration(format!("missing {other}"))),
            }
        })
        .unwrap();
        assert_eq!(seen, vec!["policies/cbrne.md", "policies/default.md"]);
        assert_eq!(
            rules.rules[0].judge.as_ref().unwrap().system_prompt,
            "cbrne policy"
        );
        assert_eq!(
            rules.rules[1].judge.as_ref().unwrap().system_prompt,
            "default policy"
        );

        let err = MonitorRules::parse_with_loader(&toml, |path| {
            Err(Error::Configuration(format!("fetch failed for {path}")))
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("rule 1 judge: fetch failed for policies/cbrne.md"),
            "{err}"
        );
        assert_eq!(err.matches("invalid configuration:").count(), 1, "{err}");
    }

    #[test]
    fn the_api_key_comes_from_the_named_variable() {
        let rules = MonitorRules::parse(&format!(
            "{JUDGE_DEFAULTS}api_key_env='JUDGE_KEY'\n\
             [[rules]]\nmonitor='harm'\naction='stop'\njudge={{system_prompt='p'}}\n"
        ))
        .unwrap();
        let config = rules.rules[0].judge.as_ref().unwrap();
        let env = |value: Option<&'static str>| move |_: &str| value.map(str::to_owned);
        assert_eq!(
            api_key(config, env(Some("test-key"))).unwrap().as_deref(),
            Some("test-key")
        );
        for unset in [None, Some(""), Some("  ")] {
            let error = api_key(config, env(unset)).unwrap_err().to_string();
            assert!(error.contains("JUDGE_KEY"), "{error}");
        }
        let keyless = MonitorRules::parse(&format!(
            "{JUDGE_DEFAULTS}[[rules]]\nmonitor='harm'\naction='stop'\njudge={{system_prompt='p'}}\n"
        ))
        .unwrap();
        assert_eq!(
            api_key(keyless.rules[0].judge.as_ref().unwrap(), env(None)).unwrap(),
            None
        );
    }
}
