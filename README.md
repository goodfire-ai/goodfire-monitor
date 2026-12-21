# goodfire-monitor

Runtime-free client state machine for the Model Monitoring Protocol (MMP). The crate
owns per-request monitoring state, hold buffering, rule dispatch, confirmed rule
decisions, and LLM judge orchestration; the host supplies its own async runtime and HTTP
transports.

## Install

Add `goodfire-monitor` to `Cargo.toml`:

```toml
[dependencies]
goodfire-monitor = { git = "https://github.com/goodfire-ai/goodfire-monitor.git" }
```

## Main Components

- `MonitorSession`: synchronous state machine that ingests decoded chunks or raw SSE
  wire bytes, returns `Step` values describing which chunks to release, which callbacks
  to dispatch, and which in-flight callbacks to abort on stop, and records confirmed
  firing rules (`decisions() -> Vec<FiredDecision>`).
- `chat::OpenAiChat`: OpenAI Chat Completions `StreamAdapter` and `Conversation`
  implementation that parses `delta.monitoring` events, strips monitoring metadata
  before client serialization, and handles tool calls and reasoning channels.
- `rules::MonitorRules`: TOML rules-file parser (`[session]`, optional shared `[judge]`
  defaults, and unified `[[rules]]` entries with optional per-rule `judge = { ... }`)
  with `registry_with` to build a `MonitorRegistry` over a host-supplied judge transport
  and `rules::api_key` to resolve judge API keys at startup.
- `judge::LLMJudge`: judge implementation backed by any OpenAI-compatible chat
  completions endpoint via the host's `judge::Transport`, configured by
  `judge::JudgeConfig`. Reads `{"flagged": bool, "reason": string}` verdicts (with
  `"stop"` accepted as a backwards-compatible alias).

## Rules Configuration (`rules.toml`)

```toml
expose_scores = false
expose_decisions = true

[session]
hold = "full"  # "full" or "lookahead"

[judge]
base_url = "http://127.0.0.1:8001/v1"
model = "example-judge-model"
api_key_env = "JUDGE_API_KEY"
params = { temperature = 0.0, max_tokens = 256 }

[[rules]]
monitor = "example_monitor_a"
action = "stop"     # defaults: blocking = true, judge.on_error = "stop"
threshold = -3.0    # fires when event > threshold (raw logit units)
judge = { system_prompt_file = "prompts/example_a.md", at = "firing" }

[[rules]]
monitor = "example_monitor_b"
action = "log"      # defaults: blocking = false, judge.on_error = "allow"
threshold = -2.0
judge = { system_prompt_file = "prompts/example_b.md" }
```

- Every `[[rules]]` entry has `monitor`, `action` (`"stop"` or `"log"`), optional
  `threshold`, optional `blocking`, and optional `judge`. Any key in a rule's `judge`
  overrides the top-level `[judge]` default (`params` merges with rule keys winning).
- Without `judge`, the probe fires the rule directly. With `judge`, the probe arms the
  judge and the rule fires only when the judge returns `{"flagged": true, "reason": "..."}`.
- Probe false positives cleared by a judge emit no decision.
- The judge's user message is a JSON object `{"monitor", "value", "conversation",
  "request", "response"}`. `conversation` holds the request's messages. `request` holds
  the other fields of `chat::CHAT_FIELDS` the caller set (the OpenAI chat fields, such as
  tools and `response_format`, and the stack's extensions, such as
  `chat_template_kwargs`). Any other field, such as caller token ids, is not shown.

## Accepted Requests

`chat::validate_request` (and so `chat::upstream_body`) refuses a chat request that
carries a field outside `chat::CHAT_FIELDS`: the OpenAI chat schema plus
`requested_monitors`, `return_token_ids`, `thinking`, `chat_template_kwargs`,
`continue_final_message`, `add_generation_prompt`, `top_k`, `min_p`, `min_tokens` and
`repetition_penalty`. Caller token ids (`input_ids`, `prompt_token_ids`,
`kv_transfer_params`, `nvext`) and engine controls (`lora_path`, `steering`,
`chat_template` and others) are refused, so the monitors see every prompt the engine
runs. `chat_template_kwargs` may set only the thinking controls in
`chat::CHAT_TEMPLATE_KWARGS`. `add_generation_prompt: false` and
`continue_final_message: true` are refused: the reply could land outside the assistant
message, where span monitors never score it. A null field passes. Hosts answer a refusal
with 400.

## Client-Facing Output

Hosts expose two opt-in response fields controlled by `expose_scores` and
`expose_decisions` (raw `monitoring` objects are always stripped):

- `expose_scores = true`: emits per-segment `choices[0].delta.monitor_scores` and
  finish summary `choices[0].monitor_scores` (`{monitor: {"max": f64, "values": [[pos, f64], ...]}}`).
- `expose_decisions = true`: emits `choices[0].monitor_decisions` on the finished choice
  as a list of confirmed firing rules (probe-only or judge-confirmed):
  `[{"rule": 1, "monitor": "example_monitor_a", "action": "stop"}]` (1-based `[[rules]]` index, no
  numeric score).
