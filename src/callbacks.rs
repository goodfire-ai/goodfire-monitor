use crate::{adapter::StreamAdapter, Error, MonitorEvent, RequestContext, Result};
use futures_util::future::BoxFuture;
use std::{future::Future, sync::Arc};

/// an async callback. it runs wherever the host chooses; blocking work inside it must
/// be offloaded by the callback itself (e.g. `tokio::task::spawn_blocking`).
pub type Callback<A> =
    Arc<dyn Fn(MonitorEvent, RequestContext<A>) -> BoxFuture<'static, Result<()>> + Send + Sync>;

/// when a once-per-response callback runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Once {
    /// at the first firing, with the response through the flagged segment.
    AtFiring,
    /// when the response has finished, with the complete turn. a blocking registration
    /// holds output from the firing segment until the callback completes; a
    /// non-blocking one lets output flow and holds only the finish.
    AtEndOfTurn,
}

/// limits a registration to one run per response, armed by the monitor's first event
/// above the registration's threshold (by its first event, when `None`). a response
/// that never arms the rule never runs the callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OnceRule {
    pub(crate) at: Once,
}

pub(crate) enum Handler<A: StreamAdapter> {
    Log,
    Stop,
    Callback(Callback<A>),
}

impl<A: StreamAdapter> Clone for Handler<A> {
    fn clone(&self) -> Self {
        match self {
            Self::Log => Self::Log,
            Self::Stop => Self::Stop,
            Self::Callback(callback) => Self::Callback(callback.clone()),
        }
    }
}

pub(crate) struct Registration<A: StreamAdapter> {
    pub(crate) name: String,
    pub(crate) blocking: bool,
    pub(crate) handler: Handler<A>,
    /// the session dispatches only events strictly above it (every event, when `None`),
    /// so an event at or below it starts nothing, not even a blocking no-op. for a once
    /// registration it is also the arming threshold.
    pub(crate) threshold: Option<f64>,
    /// `None` runs the registration on every event of the monitor above `threshold`.
    pub(crate) once: Option<OnceRule>,
    /// 1-based `[[rules]]` index when registered from [`crate::rules::MonitorRules`].
    pub(crate) rule: Option<usize>,
}
impl<A: StreamAdapter> Registration<A> {
    /// whether an event of `value` is one this registration acts on.
    pub(crate) fn fires(&self, value: f64) -> bool {
        fires(self.threshold, value)
    }
}

impl<A: StreamAdapter> Clone for Registration<A> {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            blocking: self.blocking,
            handler: self.handler.clone(),
            threshold: self.threshold,
            once: self.once,
            rule: self.rule,
        }
    }
}

/// ordered callback registrations; a monitor may appear several times.
pub struct MonitorRegistry<A: StreamAdapter> {
    registrations: Vec<Registration<A>>,
}
impl<A: StreamAdapter> Default for MonitorRegistry<A> {
    fn default() -> Self {
        Self {
            registrations: Vec::new(),
        }
    }
}
impl<A: StreamAdapter> Clone for MonitorRegistry<A> {
    fn clone(&self) -> Self {
        Self {
            registrations: self.registrations.clone(),
        }
    }
}
impl<A: StreamAdapter> MonitorRegistry<A> {
    pub fn add<F, Fut>(
        &mut self,
        name: impl Into<String>,
        blocking: bool,
        callback: F,
    ) -> Result<&mut Self>
    where
        F: Fn(MonitorEvent, RequestContext<A>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        self.add_callback(
            name,
            blocking,
            Arc::new(move |event, ctx| Box::pin(callback(event, ctx))),
        )
    }

    pub fn add_callback(
        &mut self,
        name: impl Into<String>,
        blocking: bool,
        callback: Callback<A>,
    ) -> Result<&mut Self> {
        self.register(
            name.into(),
            blocking,
            Handler::Callback(callback),
            None,
            None,
            None,
        )
    }

    /// register a callback that runs on every event of the monitor strictly above
    /// `threshold`. the session applies the threshold before dispatch: an event at or
    /// below it starts no callback and, for a blocking registration, holds no output.
    pub fn add_callback_above(
        &mut self,
        name: impl Into<String>,
        blocking: bool,
        threshold: f64,
        callback: Callback<A>,
    ) -> Result<&mut Self> {
        validate_threshold(Some(threshold))?;
        self.register(
            name.into(),
            blocking,
            Handler::Callback(callback),
            Some(threshold),
            None,
            None,
        )
    }

    /// register a callback that runs at most once per response: the monitor's first
    /// event above `threshold` arms it, and `at` says whether it runs then or when the
    /// response has finished. later events of the monitor do not run it again.
    pub fn add_once(
        &mut self,
        name: impl Into<String>,
        blocking: bool,
        threshold: Option<f64>,
        at: Once,
        callback: Callback<A>,
    ) -> Result<&mut Self> {
        validate_threshold(threshold)?;
        self.register(
            name.into(),
            blocking,
            Handler::Callback(callback),
            threshold,
            Some(OnceRule { at }),
            None,
        )
    }

    /// log events of `name` strictly above `threshold` (every event, when `None`) inline
    /// through `tracing` without dispatching an async callback.
    pub fn add_log(
        &mut self,
        name: impl Into<String>,
        threshold: Option<f64>,
    ) -> Result<&mut Self> {
        validate_threshold(threshold)?;
        self.register(name.into(), false, Handler::Log, threshold, None, None)
    }

    /// stop the response inline when `name` exceeds `threshold` (every event, when
    /// `None`). a blocking stop withholds the flagged segment; a non-blocking one lets a
    /// non-finish segment flow before stopping.
    pub fn add_stop(
        &mut self,
        name: impl Into<String>,
        blocking: bool,
        threshold: Option<f64>,
    ) -> Result<&mut Self> {
        validate_threshold(threshold)?;
        self.register(name.into(), blocking, Handler::Stop, threshold, None, None)
    }

    /// register a `[[rules]]` inline log rule with its 1-based rule index.
    pub(crate) fn add_log_rule(
        &mut self,
        name: String,
        threshold: Option<f64>,
        rule: usize,
    ) -> Result<&mut Self> {
        validate_threshold(threshold)?;
        self.register(name, false, Handler::Log, threshold, None, Some(rule))
    }

    /// register a `[[rules]]` inline stop rule with its 1-based rule index.
    pub(crate) fn add_stop_rule(
        &mut self,
        name: String,
        blocking: bool,
        threshold: Option<f64>,
        rule: usize,
    ) -> Result<&mut Self> {
        validate_threshold(threshold)?;
        self.register(name, blocking, Handler::Stop, threshold, None, Some(rule))
    }

    fn register(
        &mut self,
        name: String,
        blocking: bool,
        handler: Handler<A>,
        threshold: Option<f64>,
        once: Option<OnceRule>,
        rule: Option<usize>,
    ) -> Result<&mut Self> {
        if name.is_empty() {
            return Err(Error::Configuration(
                "monitor name must not be empty".into(),
            ));
        }
        self.registrations.push(Registration {
            name,
            blocking,
            handler,
            threshold,
            once,
            rule,
        });
        Ok(self)
    }

    pub fn is_empty(&self) -> bool {
        self.registrations.is_empty()
    }

    pub fn len(&self) -> usize {
        self.registrations.len()
    }

    pub(crate) fn registration(&self, index: usize) -> &Registration<A> {
        &self.registrations[index]
    }

    /// the registrations for `monitor`, each with its index in registration order.
    pub(crate) fn matching<'a>(
        &'a self,
        monitor: &'a str,
    ) -> impl Iterator<Item = (usize, &'a Registration<A>)> + 'a {
        self.registrations
            .iter()
            .enumerate()
            .filter(move |(_, r)| r.name == monitor)
    }

    /// distinct monitor names in registration order; the default request opt-in list.
    pub fn names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for r in &self.registrations {
            if !names.contains(&r.name) {
                names.push(r.name.clone());
            }
        }
        names
    }
}

fn validate_threshold(threshold: Option<f64>) -> Result<()> {
    // a threshold is compared to values in their own (arbitrary) units, so any finite
    // float is valid; only a non-finite threshold is rejected.
    match threshold {
        Some(t) if !t.is_finite() => Err(Error::Configuration(format!(
            "threshold must be finite, got {t}"
        ))),
        _ => Ok(()),
    }
}
fn fires(threshold: Option<f64>, value: f64) -> bool {
    // equality does not trigger; `None` fires unconditionally.
    threshold.is_none_or(|t| value > t)
}
