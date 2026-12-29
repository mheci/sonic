//! Unified Multi-Provider Router & Local Runtime Registry:
//! Covers Anthropic, OpenAI, Google Gemini, xAI Grok, Mistral, DeepSeek, OpenRouter,
//! GitHub Models, Ollama, LM Studio, llama.cpp, vLLM, Sonic local `engine/` (`127.0.0.1:11435`),
//! and custom OpenAI-compatible endpoints with capability routing, token pricing,
//! automatic fallback chains, offline prompt queuing, and health snapshots.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::future::Future;
use std::time::{Duration, Instant};

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::AgentError;

/// Default local base URL for Sonic's own CUDA/CPU inference engine.
pub const SONIC_LOCAL_BASE_URL: &str = "http://127.0.0.1:11435";

/// Supported cloud, aggregator, local runtime, and custom provider families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Anthropic,
    OpenAi,
    GoogleGemini,
    XaiGrok,
    Mistral,
    DeepSeek,
    OpenRouter,
    GitHubModels,
    Ollama,
    LmStudio,
    LlamaCpp,
    Vllm,
    SonicLocal,
    CustomOpenAiCompatible,
}

impl ProviderKind {
    /// Returns all 13 built-in providers (excluding custom user-defined endpoints).
    #[must_use]
    pub const fn built_in_all() -> [Self; 13] {
        [
            Self::Anthropic,
            Self::OpenAi,
            Self::GoogleGemini,
            Self::XaiGrok,
            Self::Mistral,
            Self::DeepSeek,
            Self::OpenRouter,
            Self::GitHubModels,
            Self::Ollama,
            Self::LmStudio,
            Self::LlamaCpp,
            Self::Vllm,
            Self::SonicLocal,
        ]
    }

    #[must_use]
    pub const fn default_id(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::GoogleGemini => "google-gemini",
            Self::XaiGrok => "xai-grok",
            Self::Mistral => "mistral",
            Self::DeepSeek => "deepseek",
            Self::OpenRouter => "openrouter",
            Self::GitHubModels => "github-models",
            Self::Ollama => "ollama",
            Self::LmStudio => "lm-studio",
            Self::LlamaCpp => "llama-cpp",
            Self::Vllm => "vllm",
            Self::SonicLocal => "sonic-local",
            Self::CustomOpenAiCompatible => "custom",
        }
    }
}

/// Capability matrix advertised by a model profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub tools: bool,
    pub vision: bool,
    pub reasoning: bool,
    pub streaming: bool,
    pub json_mode: bool,
    pub context_window: u32,
    pub max_output_tokens: u32,
}

/// Token pricing in USD per 1 million tokens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TokenPricing {
    pub input_per_million_usd: f64,
    pub output_per_million_usd: f64,
    pub cached_input_per_million_usd: Option<f64>,
}

impl TokenPricing {
    #[must_use]
    pub const fn free_local() -> Self {
        Self {
            input_per_million_usd: 0.0,
            output_per_million_usd: 0.0,
            cached_input_per_million_usd: Some(0.0),
        }
    }

    /// Computes estimated USD cost for a turn given input, output, and cached input token counts.
    #[must_use]
    pub fn estimate_usd(
        self,
        input_tokens: u64,
        output_tokens: u64,
        cached_input_tokens: u64,
    ) -> f64 {
        let uncached_in = input_tokens.saturating_sub(cached_input_tokens) as f64;
        let cached_rate = self
            .cached_input_per_million_usd
            .unwrap_or(self.input_per_million_usd);
        let in_cost = (uncached_in / 1_000_000.0) * self.input_per_million_usd;
        let cached_cost = (cached_input_tokens as f64 / 1_000_000.0) * cached_rate;
        let out_cost = (output_tokens as f64 / 1_000_000.0) * self.output_per_million_usd;
        in_cost + cached_cost + out_cost
    }
}

/// Single model entry registered under a provider endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelProfile {
    pub id: String,
    pub provider_id: String,
    pub display_name: String,
    pub capabilities: ModelCapabilities,
    pub pricing: TokenPricing,
    pub latency_ms_estimate: u32,
    /// Relative quality score `0..=100` used by `RoutingPolicy::BestQuality`.
    pub quality_rank: u8,
    pub is_local: bool,
}

/// Configured provider endpoint and its available models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderEndpoint {
    pub id: String,
    pub kind: ProviderKind,
    pub display_name: String,
    pub base_url: String,
    pub api_key_env: Option<String>,
    pub enabled: bool,
    pub is_local: bool,
    pub models: Vec<ModelProfile>,
    pub custom_headers: HashMap<String, String>,
}

/// High-level route selection policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum RoutingPolicy {
    Cheapest,
    Fastest,
    BestQuality,
    Pinned {
        provider_id: String,
        model_id: String,
    },
}

/// Capability and budget constraints applied during route selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RouteRequirements {
    pub require_tools: bool,
    pub require_vision: bool,
    pub require_reasoning: bool,
    pub min_context_window: u32,
    pub prefer_local: bool,
    pub max_cost_per_million_input: Option<f64>,
}

/// Selected `(provider, model)` routing candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteCandidate {
    pub provider_id: String,
    pub provider_kind: ProviderKind,
    pub base_url: String,
    pub model: ModelProfile,
}

/// Live health status of a provider endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderHealthState {
    Healthy,
    Degraded,
    RateLimited,
    Unreachable,
    Offline,
}

/// Health snapshot tracked per provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderHealthSnapshot {
    pub provider_id: String,
    pub state: ProviderHealthState,
    pub latency_ms: Option<u64>,
    pub last_checked: DateTime<Utc>,
    pub last_error: Option<String>,
    pub consecutive_failures: u32,
    pub cooldown_until: Option<DateTime<Utc>>,
}

/// Cost estimation breakdown for a prompt/completion pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostEstimate {
    pub provider_id: String,
    pub model_id: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub estimated_usd: f64,
}

/// Prompt parked in the offline queue when no eligible provider is reachable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueuedPrompt {
    pub id: String,
    pub prompt: String,
    pub policy: RoutingPolicy,
    pub requirements: RouteRequirements,
    pub enqueued_at: DateTime<Utc>,
    pub attempts: u32,
    pub last_error: Option<String>,
}

/// Failure category returned by a provider invocation inside `execute_with_fallback`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderCallError {
    RateLimited(String),
    Transient(String),
    Unreachable(String),
}

impl std::fmt::Display for ProviderCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RateLimited(msg) => write!(f, "rate limited: {msg}"),
            Self::Transient(msg) => write!(f, "transient error: {msg}"),
            Self::Unreachable(msg) => write!(f, "unreachable: {msg}"),
        }
    }
}

/// Record of one fallback attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FallbackAttempt {
    pub provider_id: String,
    pub model_id: String,
    pub succeeded: bool,
    pub error: Option<String>,
}

/// Result returned by `ProviderRegistry::execute_with_fallback`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallbackExecutionResult<T> {
    pub value: T,
    pub chosen_provider_id: String,
    pub chosen_model_id: String,
    pub attempts: Vec<FallbackAttempt>,
}

/// Unified multi-provider router, pricing engine, fallback coordinator, health monitor, and offline queue.
#[derive(Debug, Clone)]
pub struct ProviderRegistry {
    providers: BTreeMap<String, ProviderEndpoint>,
    health: BTreeMap<String, ProviderHealthSnapshot>,
    offline_queue: VecDeque<QueuedPrompt>,
    rate_limit_cooldown_secs: i64,
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl ProviderRegistry {
    /// Creates a registry preloaded with all 13 built-in cloud and local providers.
    #[must_use]
    pub fn with_defaults() -> Self {
        let mut reg = Self {
            providers: BTreeMap::new(),
            health: BTreeMap::new(),
            offline_queue: VecDeque::new(),
            rate_limit_cooldown_secs: 60,
        };
        let now = Utc::now();
        for ep in default_providers() {
            let id = ep.id.clone();
            reg.providers.insert(id.clone(), ep);
            reg.health.insert(
                id.clone(),
                ProviderHealthSnapshot {
                    provider_id: id,
                    state: ProviderHealthState::Healthy,
                    latency_ms: None,
                    last_checked: now,
                    last_error: None,
                    consecutive_failures: 0,
                    cooldown_until: None,
                },
            );
        }
        reg
    }

    /// Registers a custom OpenAI-compatible provider endpoint.
    pub fn register_custom_openai_compatible(
        &mut self,
        id: impl Into<String>,
        display_name: impl Into<String>,
        base_url: impl Into<String>,
        api_key_env: Option<String>,
        is_local: bool,
        models: Vec<ModelProfile>,
    ) -> Result<ProviderEndpoint, AgentError> {
        let id = id.into().trim().to_owned();
        if id.is_empty() {
            return Err(AgentError::Provider(
                "provider id cannot be empty".to_owned(),
            ));
        }
        let ep = ProviderEndpoint {
            id: id.clone(),
            kind: ProviderKind::CustomOpenAiCompatible,
            display_name: display_name.into(),
            base_url: base_url.into(),
            api_key_env,
            enabled: true,
            is_local,
            models,
            custom_headers: HashMap::new(),
        };
        self.providers.insert(id.clone(), ep.clone());
        self.health.insert(
            id.clone(),
            ProviderHealthSnapshot {
                provider_id: id,
                state: ProviderHealthState::Healthy,
                latency_ms: None,
                last_checked: Utc::now(),
                last_error: None,
                consecutive_failures: 0,
                cooldown_until: None,
            },
        );
        Ok(ep)
    }

    /// Enables or disables a provider endpoint.
    pub fn set_provider_enabled(
        &mut self,
        provider_id: &str,
        enabled: bool,
    ) -> Result<(), AgentError> {
        let ep = self
            .providers
            .get_mut(provider_id)
            .ok_or_else(|| AgentError::Provider(format!("provider `{provider_id}` not found")))?;
        ep.enabled = enabled;
        Ok(())
    }

    #[must_use]
    pub fn get_provider(&self, provider_id: &str) -> Option<&ProviderEndpoint> {
        self.providers.get(provider_id)
    }

    #[must_use]
    pub fn list_providers(&self) -> Vec<&ProviderEndpoint> {
        self.providers.values().collect()
    }

    #[must_use]
    pub fn list_models(&self) -> Vec<&ModelProfile> {
        self.providers
            .values()
            .filter(|p| p.enabled)
            .flat_map(|p| p.models.iter())
            .collect()
    }

    #[must_use]
    pub fn find_model(&self, provider_id: &str, model_id: &str) -> Option<&ModelProfile> {
        self.providers
            .get(provider_id)?
            .models
            .iter()
            .find(|m| m.id == model_id)
    }

    /// Estimates USD cost for a model call using the built-in pricing table.
    pub fn estimate_cost(
        &self,
        provider_id: &str,
        model_id: &str,
        input_tokens: u64,
        output_tokens: u64,
        cached_input_tokens: u64,
    ) -> Result<CostEstimate, AgentError> {
        let model = self.find_model(provider_id, model_id).ok_or_else(|| {
            AgentError::Provider(format!("model `{provider_id}/{model_id}` not found"))
        })?;
        let estimated_usd =
            model
                .pricing
                .estimate_usd(input_tokens, output_tokens, cached_input_tokens);
        Ok(CostEstimate {
            provider_id: provider_id.to_owned(),
            model_id: model_id.to_owned(),
            input_tokens,
            output_tokens,
            cached_input_tokens,
            estimated_usd,
        })
    }

    /// Builds the ordered fallback chain matching `policy` and `reqs` at timestamp `now`.
    #[must_use]
    pub fn build_fallback_chain(
        &self,
        policy: &RoutingPolicy,
        reqs: &RouteRequirements,
        now: DateTime<Utc>,
    ) -> Vec<RouteCandidate> {
        let mut candidates = Vec::new();

        for ep in self.providers.values() {
            if !ep.enabled {
                continue;
            }
            if !self.is_provider_available(&ep.id, now) {
                continue;
            }
            for model in &ep.models {
                if !meets_requirements(model, reqs) {
                    continue;
                }
                candidates.push(RouteCandidate {
                    provider_id: ep.id.clone(),
                    provider_kind: ep.kind,
                    base_url: ep.base_url.clone(),
                    model: model.clone(),
                });
            }
        }

        match policy {
            RoutingPolicy::Pinned {
                provider_id,
                model_id,
            } => {
                candidates.sort_by(|a, b| {
                    let a_pin = a.provider_id == *provider_id && a.model.id == *model_id;
                    let b_pin = b.provider_id == *provider_id && b.model.id == *model_id;
                    b_pin
                        .cmp(&a_pin)
                        .then_with(|| b.model.quality_rank.cmp(&a.model.quality_rank))
                });
            }
            RoutingPolicy::Cheapest => {
                candidates.sort_by(|a, b| {
                    let a_local_pref = reqs.prefer_local && a.model.is_local;
                    let b_local_pref = reqs.prefer_local && b.model.is_local;
                    let a_cost = a.model.pricing.input_per_million_usd
                        + a.model.pricing.output_per_million_usd;
                    let b_cost = b.model.pricing.input_per_million_usd
                        + b.model.pricing.output_per_million_usd;
                    b_local_pref
                        .cmp(&a_local_pref)
                        .then_with(|| {
                            a_cost
                                .partial_cmp(&b_cost)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .then_with(|| b.model.quality_rank.cmp(&a.model.quality_rank))
                });
            }
            RoutingPolicy::Fastest => {
                candidates.sort_by(|a, b| {
                    let a_local_pref = reqs.prefer_local && a.model.is_local;
                    let b_local_pref = reqs.prefer_local && b.model.is_local;
                    b_local_pref
                        .cmp(&a_local_pref)
                        .then_with(|| {
                            a.model
                                .latency_ms_estimate
                                .cmp(&b.model.latency_ms_estimate)
                        })
                        .then_with(|| b.model.quality_rank.cmp(&a.model.quality_rank))
                });
            }
            RoutingPolicy::BestQuality => {
                candidates.sort_by(|a, b| {
                    let a_local_pref = reqs.prefer_local && a.model.is_local;
                    let b_local_pref = reqs.prefer_local && b.model.is_local;
                    b_local_pref
                        .cmp(&a_local_pref)
                        .then_with(|| b.model.quality_rank.cmp(&a.model.quality_rank))
                        .then_with(|| {
                            a.model
                                .pricing
                                .input_per_million_usd
                                .partial_cmp(&b.model.pricing.input_per_million_usd)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                });
            }
        }

        candidates
    }

    /// Selects the primary route matching `policy` and `reqs`.
    pub fn select_route(
        &self,
        policy: &RoutingPolicy,
        reqs: &RouteRequirements,
        now: DateTime<Utc>,
    ) -> Result<RouteCandidate, AgentError> {
        self.build_fallback_chain(policy, reqs, now)
            .into_iter()
            .next()
            .ok_or_else(|| {
                AgentError::Provider(
                    "no healthy enabled provider satisfies routing requirements".to_owned(),
                )
            })
    }

    /// Marks a provider healthy after a successful call.
    pub fn record_success(&mut self, provider_id: &str, latency_ms: u64, now: DateTime<Utc>) {
        if let Some(snap) = self.health.get_mut(provider_id) {
            snap.state = ProviderHealthState::Healthy;
            snap.latency_ms = Some(latency_ms);
            snap.last_checked = now;
            snap.last_error = None;
            snap.consecutive_failures = 0;
            snap.cooldown_until = None;
        }
    }

    /// Records a provider error or rate-limit, activating cooldown/degraded state for fallback routing.
    pub fn record_failure(
        &mut self,
        provider_id: &str,
        err: &ProviderCallError,
        now: DateTime<Utc>,
    ) {
        if let Some(snap) = self.health.get_mut(provider_id) {
            snap.last_checked = now;
            snap.consecutive_failures += 1;
            snap.last_error = Some(err.to_string());
            match err {
                ProviderCallError::RateLimited(_) => {
                    snap.state = ProviderHealthState::RateLimited;
                    snap.cooldown_until =
                        Some(now + ChronoDuration::seconds(self.rate_limit_cooldown_secs));
                }
                ProviderCallError::Unreachable(_) => {
                    snap.state = ProviderHealthState::Unreachable;
                    snap.cooldown_until =
                        Some(now + ChronoDuration::seconds(self.rate_limit_cooldown_secs));
                }
                ProviderCallError::Transient(_) => {
                    snap.state = ProviderHealthState::Degraded;
                    if snap.consecutive_failures >= 3 {
                        snap.cooldown_until =
                            Some(now + ChronoDuration::seconds(self.rate_limit_cooldown_secs));
                    }
                }
            }
        }
    }

    /// Executes an async invocation across the ordered fallback chain, automatically failing over
    /// on rate limits or transient/unreachable errors while updating provider health snapshots.
    pub async fn execute_with_fallback<T, F, Fut>(
        &mut self,
        policy: &RoutingPolicy,
        reqs: &RouteRequirements,
        mut call: F,
    ) -> Result<FallbackExecutionResult<T>, AgentError>
    where
        F: FnMut(RouteCandidate) -> Fut,
        Fut: Future<Output = Result<T, ProviderCallError>>,
    {
        let now = Utc::now();
        let chain = self.build_fallback_chain(policy, reqs, now);
        if chain.is_empty() {
            return Err(AgentError::Provider(
                "fallback chain is empty: no eligible healthy providers".to_owned(),
            ));
        }

        let mut attempts = Vec::new();
        for candidate in chain {
            let started = Instant::now();
            match call(candidate.clone()).await {
                Ok(value) => {
                    let elapsed = started.elapsed().as_millis() as u64;
                    self.record_success(&candidate.provider_id, elapsed, Utc::now());
                    attempts.push(FallbackAttempt {
                        provider_id: candidate.provider_id.clone(),
                        model_id: candidate.model.id.clone(),
                        succeeded: true,
                        error: None,
                    });
                    return Ok(FallbackExecutionResult {
                        value,
                        chosen_provider_id: candidate.provider_id,
                        chosen_model_id: candidate.model.id,
                        attempts,
                    });
                }
                Err(err) => {
                    self.record_failure(&candidate.provider_id, &err, Utc::now());
                    attempts.push(FallbackAttempt {
                        provider_id: candidate.provider_id,
                        model_id: candidate.model.id,
                        succeeded: false,
                        error: Some(err.to_string()),
                    });
                }
            }
        }

        Err(AgentError::Provider(format!(
            "all {} providers in fallback chain failed",
            attempts.len()
        )))
    }

    /// Enqueues a prompt in the offline queue to be replayed once connectivity returns.
    pub fn enqueue_offline_prompt(
        &mut self,
        prompt: impl Into<String>,
        policy: RoutingPolicy,
        requirements: RouteRequirements,
    ) -> QueuedPrompt {
        let item = QueuedPrompt {
            id: Uuid::new_v4().to_string(),
            prompt: prompt.into(),
            policy,
            requirements,
            enqueued_at: Utc::now(),
            attempts: 0,
            last_error: None,
        };
        self.offline_queue.push_back(item.clone());
        item
    }

    /// Pops the next queued offline prompt (FIFO).
    pub fn pop_offline_prompt(&mut self) -> Option<QueuedPrompt> {
        self.offline_queue.pop_front()
    }

    /// Re-queues a failed offline prompt at the back of the queue with updated attempt count.
    pub fn requeue_offline_prompt(&mut self, mut item: QueuedPrompt, error: impl Into<String>) {
        item.attempts += 1;
        item.last_error = Some(error.into());
        self.offline_queue.push_back(item);
    }

    #[must_use]
    pub fn offline_queue_len(&self) -> usize {
        self.offline_queue.len()
    }

    #[must_use]
    pub fn list_offline_queue(&self) -> Vec<&QueuedPrompt> {
        self.offline_queue.iter().collect()
    }

    /// Returns a sorted health snapshot across all registered providers.
    #[must_use]
    pub fn health_snapshot(&self) -> Vec<ProviderHealthSnapshot> {
        self.health.values().cloned().collect()
    }

    /// Probes a provider endpoint over HTTP (`/v1/models` or `/health`) and updates its health snapshot.
    pub async fn probe_provider_health(
        &mut self,
        provider_id: &str,
        timeout: Duration,
    ) -> Result<ProviderHealthSnapshot, AgentError> {
        let ep = self
            .providers
            .get(provider_id)
            .ok_or_else(|| AgentError::Provider(format!("provider `{provider_id}` not found")))?
            .clone();

        let probe_url = match ep.kind {
            ProviderKind::SonicLocal => format!("{}/health", ep.base_url.trim_end_matches('/')),
            ProviderKind::Ollama => format!("{}/api/tags", ep.base_url.trim_end_matches('/')),
            _ => format!("{}/v1/models", ep.base_url.trim_end_matches('/')),
        };

        let client = reqwest::Client::builder().timeout(timeout).build()?;
        let started = Instant::now();
        let now = Utc::now();

        match client.get(&probe_url).send().await {
            Ok(resp) if resp.status().is_success() || resp.status().as_u16() == 401 => {
                // HTTP 401 on cloud `/v1/models` confirms endpoint reachability even without an API key.
                let latency = started.elapsed().as_millis() as u64;
                self.record_success(provider_id, latency, now);
            }
            Ok(resp) if resp.status().as_u16() == 429 => {
                self.record_failure(
                    provider_id,
                    &ProviderCallError::RateLimited("HTTP 429".to_owned()),
                    now,
                );
            }
            Ok(resp) => {
                self.record_failure(
                    provider_id,
                    &ProviderCallError::Transient(format!("HTTP {}", resp.status())),
                    now,
                );
            }
            Err(err) => {
                self.record_failure(
                    provider_id,
                    &ProviderCallError::Unreachable(err.to_string()),
                    now,
                );
            }
        }

        self.health
            .get(provider_id)
            .cloned()
            .ok_or_else(|| AgentError::Provider(format!("health missing for `{provider_id}`")))
    }

    fn is_provider_available(&self, provider_id: &str, now: DateTime<Utc>) -> bool {
        let Some(snap) = self.health.get(provider_id) else {
            return true;
        };
        if snap.state == ProviderHealthState::Offline {
            return false;
        }
        if let Some(until) = snap.cooldown_until
            && until > now
        {
            return false;
        }
        true
    }
}

fn meets_requirements(model: &ModelProfile, reqs: &RouteRequirements) -> bool {
    if reqs.require_tools && !model.capabilities.tools {
        return false;
    }
    if reqs.require_vision && !model.capabilities.vision {
        return false;
    }
    if reqs.require_reasoning && !model.capabilities.reasoning {
        return false;
    }
    if model.capabilities.context_window < reqs.min_context_window {
        return false;
    }
    if let Some(max_in) = reqs.max_cost_per_million_input
        && model.pricing.input_per_million_usd > max_in
    {
        return false;
    }
    true
}

fn default_providers() -> Vec<ProviderEndpoint> {
    vec![
        ProviderEndpoint {
            id: "sonic-local".to_owned(),
            kind: ProviderKind::SonicLocal,
            display_name: "Sonic Local Engine".to_owned(),
            base_url: SONIC_LOCAL_BASE_URL.to_owned(),
            api_key_env: None,
            enabled: true,
            is_local: true,
            custom_headers: HashMap::new(),
            models: vec![
                ModelProfile {
                    id: "muse-glimmer-1.5-30b".to_owned(),
                    provider_id: "sonic-local".to_owned(),
                    display_name: "Muse-Glimmer 1.5 30B (Sonic CUDA + LoRA + EAGLE-3)".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: true,
                        streaming: true,
                        json_mode: true,
                        context_window: 32_768,
                        max_output_tokens: 8_192,
                    },
                    pricing: TokenPricing::free_local(),
                    latency_ms_estimate: 55,
                    quality_rank: 90,
                    is_local: true,
                },
                ModelProfile {
                    id: "gemma-4-e4b".to_owned(),
                    provider_id: "sonic-local".to_owned(),
                    display_name: "Gemma 4 E4B (Sonic CUDA)".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: true,
                        streaming: true,
                        json_mode: true,
                        context_window: 128_000,
                        max_output_tokens: 8_192,
                    },
                    pricing: TokenPricing::free_local(),
                    latency_ms_estimate: 65,
                    quality_rank: 78,
                    is_local: true,
                },
            ],
        },
        ProviderEndpoint {
            id: "anthropic".to_owned(),
            kind: ProviderKind::Anthropic,
            display_name: "Anthropic".to_owned(),
            base_url: "https://api.anthropic.com".to_owned(),
            api_key_env: Some("ANTHROPIC_API_KEY".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![
                ModelProfile {
                    id: "claude-sonnet-4-5".to_owned(),
                    provider_id: "anthropic".to_owned(),
                    display_name: "Claude Sonnet 4.5".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: true,
                        streaming: true,
                        json_mode: true,
                        context_window: 200_000,
                        max_output_tokens: 64_000,
                    },
                    pricing: TokenPricing {
                        input_per_million_usd: 3.0,
                        output_per_million_usd: 15.0,
                        cached_input_per_million_usd: Some(0.30),
                    },
                    latency_ms_estimate: 650,
                    quality_rank: 96,
                    is_local: false,
                },
                ModelProfile {
                    id: "claude-haiku-4-5".to_owned(),
                    provider_id: "anthropic".to_owned(),
                    display_name: "Claude Haiku 4.5".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: true,
                        streaming: true,
                        json_mode: true,
                        context_window: 200_000,
                        max_output_tokens: 64_000,
                    },
                    pricing: TokenPricing {
                        input_per_million_usd: 1.0,
                        output_per_million_usd: 5.0,
                        cached_input_per_million_usd: Some(0.10),
                    },
                    latency_ms_estimate: 280,
                    quality_rank: 84,
                    is_local: false,
                },
            ],
        },
        ProviderEndpoint {
            id: "openai".to_owned(),
            kind: ProviderKind::OpenAi,
            display_name: "OpenAI".to_owned(),
            base_url: "https://api.openai.com".to_owned(),
            api_key_env: Some("OPENAI_API_KEY".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![
                ModelProfile {
                    id: "gpt-4.1".to_owned(),
                    provider_id: "openai".to_owned(),
                    display_name: "GPT-4.1".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: true,
                        streaming: true,
                        json_mode: true,
                        context_window: 1_000_000,
                        max_output_tokens: 32_768,
                    },
                    pricing: TokenPricing {
                        input_per_million_usd: 2.0,
                        output_per_million_usd: 8.0,
                        cached_input_per_million_usd: Some(0.50),
                    },
                    latency_ms_estimate: 520,
                    quality_rank: 94,
                    is_local: false,
                },
                ModelProfile {
                    id: "gpt-4.1-mini".to_owned(),
                    provider_id: "openai".to_owned(),
                    display_name: "GPT-4.1 Mini".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: false,
                        streaming: true,
                        json_mode: true,
                        context_window: 1_000_000,
                        max_output_tokens: 32_768,
                    },
                    pricing: TokenPricing {
                        input_per_million_usd: 0.40,
                        output_per_million_usd: 1.60,
                        cached_input_per_million_usd: Some(0.10),
                    },
                    latency_ms_estimate: 260,
                    quality_rank: 83,
                    is_local: false,
                },
            ],
        },
        ProviderEndpoint {
            id: "google-gemini".to_owned(),
            kind: ProviderKind::GoogleGemini,
            display_name: "Google Gemini".to_owned(),
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".to_owned(),
            api_key_env: Some("GEMINI_API_KEY".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![
                ModelProfile {
                    id: "gemini-2.5-pro".to_owned(),
                    provider_id: "google-gemini".to_owned(),
                    display_name: "Gemini 2.5 Pro".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: true,
                        streaming: true,
                        json_mode: true,
                        context_window: 1_048_576,
                        max_output_tokens: 65_536,
                    },
                    pricing: TokenPricing {
                        input_per_million_usd: 1.25,
                        output_per_million_usd: 10.0,
                        cached_input_per_million_usd: Some(0.31),
                    },
                    latency_ms_estimate: 620,
                    quality_rank: 95,
                    is_local: false,
                },
                ModelProfile {
                    id: "gemini-2.5-flash".to_owned(),
                    provider_id: "google-gemini".to_owned(),
                    display_name: "Gemini 2.5 Flash".to_owned(),
                    capabilities: ModelCapabilities {
                        tools: true,
                        vision: true,
                        reasoning: true,
                        streaming: true,
                        json_mode: true,
                        context_window: 1_048_576,
                        max_output_tokens: 65_536,
                    },
                    pricing: TokenPricing {
                        input_per_million_usd: 0.30,
                        output_per_million_usd: 2.50,
                        cached_input_per_million_usd: Some(0.075),
                    },
                    latency_ms_estimate: 240,
                    quality_rank: 86,
                    is_local: false,
                },
            ],
        },
        ProviderEndpoint {
            id: "xai-grok".to_owned(),
            kind: ProviderKind::XaiGrok,
            display_name: "xAI Grok".to_owned(),
            base_url: "https://api.x.ai".to_owned(),
            api_key_env: Some("XAI_API_KEY".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "grok-3".to_owned(),
                provider_id: "xai-grok".to_owned(),
                display_name: "Grok 3".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: true,
                    reasoning: true,
                    streaming: true,
                    json_mode: true,
                    context_window: 131_072,
                    max_output_tokens: 16_384,
                },
                pricing: TokenPricing {
                    input_per_million_usd: 3.0,
                    output_per_million_usd: 15.0,
                    cached_input_per_million_usd: Some(0.75),
                },
                latency_ms_estimate: 540,
                quality_rank: 91,
                is_local: false,
            }],
        },
        ProviderEndpoint {
            id: "mistral".to_owned(),
            kind: ProviderKind::Mistral,
            display_name: "Mistral".to_owned(),
            base_url: "https://api.mistral.ai".to_owned(),
            api_key_env: Some("MISTRAL_API_KEY".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "codestral-latest".to_owned(),
                provider_id: "mistral".to_owned(),
                display_name: "Codestral".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: false,
                    reasoning: false,
                    streaming: true,
                    json_mode: true,
                    context_window: 256_000,
                    max_output_tokens: 16_384,
                },
                pricing: TokenPricing {
                    input_per_million_usd: 0.30,
                    output_per_million_usd: 0.90,
                    cached_input_per_million_usd: None,
                },
                latency_ms_estimate: 310,
                quality_rank: 85,
                is_local: false,
            }],
        },
        ProviderEndpoint {
            id: "deepseek".to_owned(),
            kind: ProviderKind::DeepSeek,
            display_name: "DeepSeek".to_owned(),
            base_url: "https://api.deepseek.com".to_owned(),
            api_key_env: Some("DEEPSEEK_API_KEY".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "deepseek-reasoner".to_owned(),
                provider_id: "deepseek".to_owned(),
                display_name: "DeepSeek R1".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: false,
                    reasoning: true,
                    streaming: true,
                    json_mode: true,
                    context_window: 128_000,
                    max_output_tokens: 32_768,
                },
                pricing: TokenPricing {
                    input_per_million_usd: 0.55,
                    output_per_million_usd: 2.19,
                    cached_input_per_million_usd: Some(0.14),
                },
                latency_ms_estimate: 780,
                quality_rank: 92,
                is_local: false,
            }],
        },
        ProviderEndpoint {
            id: "openrouter".to_owned(),
            kind: ProviderKind::OpenRouter,
            display_name: "OpenRouter".to_owned(),
            base_url: "https://openrouter.ai/api".to_owned(),
            api_key_env: Some("OPENROUTER_API_KEY".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "openrouter/auto".to_owned(),
                provider_id: "openrouter".to_owned(),
                display_name: "OpenRouter Auto".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: true,
                    reasoning: true,
                    streaming: true,
                    json_mode: true,
                    context_window: 200_000,
                    max_output_tokens: 16_384,
                },
                pricing: TokenPricing {
                    input_per_million_usd: 1.50,
                    output_per_million_usd: 6.00,
                    cached_input_per_million_usd: None,
                },
                latency_ms_estimate: 580,
                quality_rank: 88,
                is_local: false,
            }],
        },
        ProviderEndpoint {
            id: "github-models".to_owned(),
            kind: ProviderKind::GitHubModels,
            display_name: "GitHub Models".to_owned(),
            base_url: "https://models.inference.ai.azure.com".to_owned(),
            api_key_env: Some("GITHUB_TOKEN".to_owned()),
            enabled: true,
            is_local: false,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "openai/gpt-4.1".to_owned(),
                provider_id: "github-models".to_owned(),
                display_name: "GitHub Models GPT-4.1".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: true,
                    reasoning: true,
                    streaming: true,
                    json_mode: true,
                    context_window: 128_000,
                    max_output_tokens: 16_384,
                },
                pricing: TokenPricing {
                    input_per_million_usd: 2.0,
                    output_per_million_usd: 8.0,
                    cached_input_per_million_usd: None,
                },
                latency_ms_estimate: 590,
                quality_rank: 90,
                is_local: false,
            }],
        },
        ProviderEndpoint {
            id: "ollama".to_owned(),
            kind: ProviderKind::Ollama,
            display_name: "Ollama".to_owned(),
            base_url: "http://127.0.0.1:11434".to_owned(),
            api_key_env: None,
            enabled: true,
            is_local: true,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "qwen2.5-coder:14b".to_owned(),
                provider_id: "ollama".to_owned(),
                display_name: "Qwen 2.5 Coder 14B (Ollama)".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: false,
                    reasoning: false,
                    streaming: true,
                    json_mode: true,
                    context_window: 32_768,
                    max_output_tokens: 8_192,
                },
                pricing: TokenPricing::free_local(),
                latency_ms_estimate: 140,
                quality_rank: 74,
                is_local: true,
            }],
        },
        ProviderEndpoint {
            id: "lm-studio".to_owned(),
            kind: ProviderKind::LmStudio,
            display_name: "LM Studio".to_owned(),
            base_url: "http://127.0.0.1:1234".to_owned(),
            api_key_env: None,
            enabled: true,
            is_local: true,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "local-model".to_owned(),
                provider_id: "lm-studio".to_owned(),
                display_name: "LM Studio Active Model".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: false,
                    reasoning: false,
                    streaming: true,
                    json_mode: true,
                    context_window: 32_768,
                    max_output_tokens: 4_096,
                },
                pricing: TokenPricing::free_local(),
                latency_ms_estimate: 160,
                quality_rank: 72,
                is_local: true,
            }],
        },
        ProviderEndpoint {
            id: "llama-cpp".to_owned(),
            kind: ProviderKind::LlamaCpp,
            display_name: "llama.cpp Server".to_owned(),
            base_url: "http://127.0.0.1:8080".to_owned(),
            api_key_env: None,
            enabled: true,
            is_local: true,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "llama-cpp-default".to_owned(),
                provider_id: "llama-cpp".to_owned(),
                display_name: "llama.cpp GGUF".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: false,
                    reasoning: true,
                    streaming: true,
                    json_mode: true,
                    context_window: 65_536,
                    max_output_tokens: 8_192,
                },
                pricing: TokenPricing::free_local(),
                latency_ms_estimate: 110,
                quality_rank: 75,
                is_local: true,
            }],
        },
        ProviderEndpoint {
            id: "vllm".to_owned(),
            kind: ProviderKind::Vllm,
            display_name: "vLLM OpenAI Server".to_owned(),
            base_url: "http://127.0.0.1:8000".to_owned(),
            api_key_env: None,
            enabled: true,
            is_local: true,
            custom_headers: HashMap::new(),
            models: vec![ModelProfile {
                id: "vllm-served-model".to_owned(),
                provider_id: "vllm".to_owned(),
                display_name: "vLLM Served Model".to_owned(),
                capabilities: ModelCapabilities {
                    tools: true,
                    vision: true,
                    reasoning: true,
                    streaming: true,
                    json_mode: true,
                    context_window: 131_072,
                    max_output_tokens: 16_384,
                },
                pricing: TokenPricing::free_local(),
                latency_ms_estimate: 95,
                quality_rank: 80,
                is_local: true,
            }],
        },
    ]
}
