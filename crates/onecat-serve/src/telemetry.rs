// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Probe/discovery compatibility surface (health/models/props/version/telemetry
// aliases, /api/tags, /api/ps, /api/show, /v1/usage, llama.cpp-compatible Prometheus aliases) plus
// the TTY-only foreground telemetry line. Every reported value comes from live engine/server
// state; no endpoint returns model paths, API keys, or request content.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use onecat_engine::EngineStats;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::ServeState;
use crate::metrics::ServeMetrics;
use crate::ops_middleware::{OpsState, health_status};
use crate::parsers::ParserFamily;

/// Stable service identity reported by discovery/telemetry endpoints.
pub(crate) const SERVICE: &str = "1cat-vllm-v2";
/// Engine identity; `/props` and `/v1/telemetry` must report the same value.
pub(crate) const ENGINE: &str = "1CatRT";
/// Crate version reported as the engine build/version.
pub(crate) const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Bound for `POST /api/show` JSON bodies.
const SHOW_MAX_BODY_BYTES: usize = 64 * 1024;
/// Foreground status line cadence.
const TTY_STATUS_PERIOD: Duration = Duration::from_secs(5);

/// Read-only discovery/telemetry paths that must observe the server without occupying an
/// admission slot (see `ops_middleware::ops_guard_middleware`).
const PROBE_PATHS: &[&str] = &[
    "/v1/models",
    "/models",
    "/api/v0/models",
    "/api/v1/models",
    "/api/tags",
    "/api/ps",
    "/api/show",
    "/props",
    "/v1/props",
    "/version",
    "/api/version",
    "/v1/telemetry",
    "/telemetry",
    "/metrics.json",
    "/v1/status",
    "/api/inference/status",
    "/api/usage/token",
    "/server_info",
    "/get_server_info",
    "/v1/usage",
];

/// Returns whether `path` is a read-only discovery/telemetry probe path.
pub(crate) fn is_probe_path(path: &str) -> bool {
    PROBE_PATHS.contains(&path)
}

/// Mounts the discovery/telemetry compatibility routes onto the main router.
pub(crate) fn compat_routes(state: ServeState) -> Router {
    let show = Router::new()
        .route("/api/show", get(api_show_get).post(api_show_post))
        .layer(DefaultBodyLimit::max(SHOW_MAX_BODY_BYTES));
    Router::new()
        .route("/v1/health", get(crate::health_handler))
        .route("/api/health", get(crate::health_handler))
        .route("/models", get(crate::models_handler))
        .route("/api/v0/models", get(crate::models_handler))
        .route("/api/v1/models", get(lm_models_handler))
        .route("/api/tags", get(tags_handler))
        .route("/api/ps", get(ps_handler))
        .route("/props", get(props_handler))
        .route("/v1/props", get(props_handler))
        .route("/version", get(version_handler))
        .route("/api/version", get(version_handler))
        .route("/v1/telemetry", get(telemetry_handler))
        .route("/telemetry", get(telemetry_handler))
        .route("/metrics.json", get(telemetry_handler))
        .route("/v1/status", get(telemetry_handler))
        .route("/api/inference/status", get(telemetry_handler))
        .route("/api/usage/token", get(telemetry_handler))
        .route("/server_info", get(telemetry_handler))
        .route("/get_server_info", get(telemetry_handler))
        .route("/v1/usage", get(usage_handler))
        .merge(show)
        .with_state(state)
}

/// Real, engine-reported model facts used by the discovery endpoints; never carries paths.
#[derive(Debug, Clone)]
pub(crate) struct ModelView {
    pub served_name: String,
    pub architecture: String,
    pub family: String,
    pub quant: String,
    pub kv_codec: String,
    pub max_context: usize,
    pub max_concurrency: usize,
    pub prefill_chunk: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub gpu_name: String,
    pub vision: bool,
    pub prefix_cache: bool,
    pub spec_method: Option<String>,
    /// Draft width; `Some` only while a named speculative method is active.
    pub spec_draft_tokens: Option<usize>,
    pub tp_size: usize,
    /// Parser preset resolved to a known model family. `false` means tool/thinking support is
    /// unknown and must not be claimed.
    pub parser_known: bool,
    pub lora_adapters: Vec<String>,
}

impl ModelView {
    pub(crate) fn from_state(state: &ServeState) -> Self {
        let plan = state.engine.plan();
        let mcfg = state.engine.model_config();
        let spec_active = plan.accel.spec.active;
        let spec_method = if spec_active {
            plan.accel.spec.policy.method().map(str::to_string)
        } else {
            None
        };
        let spec_draft_tokens = spec_method
            .as_ref()
            .filter(|_| plan.accel.spec_draft_steps > 0)
            .map(|_| plan.accel.spec_draft_steps);
        Self {
            served_name: state.served_name.clone(),
            architecture: plan.architecture.clone(),
            family: plan.model_family.as_str().to_string(),
            quant: plan.quant_scheme.as_str().to_string(),
            kv_codec: plan.kv_codec.as_str().to_string(),
            max_context: plan.max_context,
            max_concurrency: plan.max_concurrency,
            prefill_chunk: plan.prefill_chunk,
            vocab_size: mcfg.vocab_size,
            hidden_size: mcfg.hidden_size,
            num_hidden_layers: mcfg.num_hidden_layers,
            num_attention_heads: mcfg.num_attention_heads,
            num_key_value_heads: mcfg.num_key_value_heads,
            head_dim: mcfg.head_dim,
            gpu_name: plan.gpu_name.clone(),
            vision: state.engine.has_vision_tower(),
            prefix_cache: plan.enable_prefix_cache,
            spec_method,
            spec_draft_tokens,
            tp_size: plan.tp_size,
            parser_known: state.parser_family != ParserFamily::Generic,
            lora_adapters: state
                .engine
                .list_lora_adapters()
                .into_iter()
                .map(|adapter| adapter.name)
                .collect(),
        }
    }

    /// Served model id followed by any loaded LoRA adapter ids.
    pub(crate) fn model_ids(&self) -> Vec<String> {
        let mut ids = Vec::with_capacity(1 + self.lora_adapters.len());
        ids.push(self.served_name.clone());
        ids.extend(self.lora_adapters.iter().cloned());
        ids
    }
}

/// Accepts the served model id (optionally `:latest`-suffixed) or a loaded LoRA adapter id.
pub(crate) fn matches_model(view: &ModelView, requested: &str) -> bool {
    let base = requested.strip_suffix(":latest").unwrap_or(requested);
    base == view.served_name || view.lora_adapters.iter().any(|name| name == base)
}

pub(crate) fn build_details(view: &ModelView) -> Value {
    json!({
        "parent_model": "",
        "family": view.family,
        "families": [view.family],
        "quantization_level": view.quant,
    })
}

pub(crate) fn build_model_info(view: &ModelView) -> Value {
    let prefix = view.family.as_str();
    let mut info = Map::new();
    info.insert("general.architecture".to_string(), json!(view.family));
    info.insert(format!("{prefix}.context_length"), json!(view.max_context));
    info.insert(format!("{prefix}.vocab_size"), json!(view.vocab_size));
    info.insert(
        format!("{prefix}.embedding_length"),
        json!(view.hidden_size),
    );
    info.insert(
        format!("{prefix}.block_count"),
        json!(view.num_hidden_layers),
    );
    info.insert(
        format!("{prefix}.attention.head_count"),
        json!(view.num_attention_heads),
    );
    info.insert(
        format!("{prefix}.attention.head_count_kv"),
        json!(view.num_key_value_heads),
    );
    info.insert(
        format!("{prefix}.attention.key_length"),
        json!(view.head_dim),
    );
    Value::Object(info)
}

pub(crate) fn model_capabilities(view: &ModelView) -> Vec<&'static str> {
    let mut caps = vec!["completion"];
    // Tool calls and thinking are claimed only for a resolved model family: the parser preset
    // and reasoning style are real for known families and guesses for `Generic`.
    if view.parser_known {
        caps.extend(["tools", "thinking"]);
    }
    if view.vision {
        caps.push("vision");
    }
    caps
}

pub(crate) fn build_show(view: &ModelView) -> Value {
    let ctx = view.max_context;
    json!({
        "parameters": format!("num_ctx {ctx}"),
        "details": build_details(view),
        "model_info": build_model_info(view),
        "capabilities": model_capabilities(view),
        // Flat mirrors of the same real fields for scanner-style probes that only read scalars.
        "architecture": view.architecture,
        "context_length": view.max_context,
        "vocab_size": view.vocab_size,
        "head_count": view.num_attention_heads,
        "head_count_kv": view.num_key_value_heads,
        "embedding_length": view.hidden_size,
        "block_count": view.num_hidden_layers,
        "quantization_level": view.quant,
    })
}

pub(crate) fn build_tags(view: &ModelView, created_unix: u64) -> Value {
    let modified_at = rfc3339_utc(created_unix);
    let models: Vec<Value> = view
        .model_ids()
        .into_iter()
        .map(|id| {
            json!({
                "name": id,
                "model": id,
                "modified_at": modified_at,
                "details": build_details(view),
            })
        })
        .collect();
    json!({ "models": models })
}

pub(crate) fn build_ps(view: &ModelView) -> Value {
    let models: Vec<Value> = view
        .model_ids()
        .into_iter()
        .map(|id| {
            json!({
                "name": id,
                "model": id,
                "details": build_details(view),
            })
        })
        .collect();
    json!({ "models": models })
}

pub(crate) fn build_lm_models(view: &ModelView) -> Value {
    let models: Vec<Value> = view
        .model_ids()
        .into_iter()
        .map(|id| {
            json!({
                "key": id,
                "display_name": id,
                "type": "llm",
                "loaded_instances": [{
                    "id": id,
                    "config": { "context_length": view.max_context },
                }],
                "capabilities": {
                    "vision": view.vision,
                    // trained_for_tool_use is omitted: model training provenance is not
                    // observable from the serving stack, so the claim is never made.
                },
            })
        })
        .collect();
    json!({ "models": models })
}

/// Collapses engine quant/KV identifiers to the whole-token vocabulary remote probes match on
/// (Trident accepts only exact tokens such as `nvfp4`/`int8`); unknown ids pass through.
fn probe_token(id: &str) -> &str {
    match id {
        "nvfp4_group16" | "nvfp4_planar" => "nvfp4",
        "fp8_e4m3_block" | "fp8_e4m3" => "fp8",
        "mxfp4_ue8m0" => "mxfp4",
        "int8_per_token_head" => "int8",
        "awq_w4a16" => "awq",
        "gptq_w4a16" => "gptq",
        other => other,
    }
}

pub(crate) fn build_props(view: &ModelView) -> Value {
    let mut props = json!({
        "default_generation_settings": { "n_ctx": view.max_context },
        "model_alias": view.served_name,
        "modalities": { "vision": view.vision },
        "engine": ENGINE,
        "engine_version": ENGINE_VERSION,
        "build_info": ENGINE_VERSION,
        "version": ENGINE_VERSION,
        "total_slots": view.max_concurrency,
        "quant": probe_token(&view.quant),
        "kv": probe_token(&view.kv_codec),
        "prefill": view.prefill_chunk,
        "prefix_cache": view.prefix_cache,
        "spec": view.spec_method.is_some(),
    });
    if let (Some(method), Some(map)) = (&view.spec_method, props.as_object_mut()) {
        map.insert("spec_method".to_string(), json!(method));
    }
    props
}

pub(crate) fn version_payload() -> Value {
    json!({ "version": ENGINE_VERSION })
}

pub(crate) fn build_usage(st: &EngineStats, metrics: &ServeMetrics) -> Value {
    let prompt_tokens = metrics.served_prompt_tokens();
    let completion_tokens = metrics.served_completion_tokens();
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens.saturating_add(completion_tokens),
        "prompt_tokens_details": { "cached_tokens": st.prefix_cache_hit_tokens },
        "engine_prompt_tokens": st.total_prompt_tokens,
        "engine_decode_tokens": st.total_completion_tokens,
        "scope": {
            "prompt_tokens": "http_served_logical_prompt_tokens_including_prefix_cache_hits",
            "completion_tokens": "http_served_output_tokens_including_prefill_first_token",
            "prompt_tokens_details.cached_tokens": "engine_prefix_cache_hit_tokens",
            "engine_prompt_tokens": "engine_uncached_prefill_tokens",
            "engine_decode_tokens": "engine_decode_steps_excluding_prefill_first_token",
        },
    })
}

/// Live JSON telemetry shared by `/v1/telemetry` and its discovery aliases.
pub(crate) fn build_telemetry(
    st: &EngineStats,
    view: &ModelView,
    metrics: &ServeMetrics,
    ops: &OpsState,
    sleeping: bool,
    created_unix: u64,
    now_unix: u64,
) -> Value {
    let (_, status) = health_status(ops);
    let prefix_cache_hit_rate = if st.prefix_cache_total_prompt_tokens > 0 {
        st.prefix_cache_hit_tokens as f64 / st.prefix_cache_total_prompt_tokens as f64
    } else {
        0.0
    };
    // Split literals: one 40+ key `json!` exceeds the default macro recursion limit.
    let live_state = json!({
        "status": status,
        "service": SERVICE,
        "engine": ENGINE,
        "engine_version": ENGINE_VERSION,
        "model": view.served_name,
        "max_seq": view.max_context,
        "uptime_sec": now_unix.saturating_sub(created_unix),
        "sleeping": sleeping,
        "draining": ops.is_draining(),
        "pid": std::process::id(),
        "requests_total": metrics.requests_total(),
        "requests_ok": metrics.requests_ok(),
        "requests_err": metrics.requests_err(),
        "active_requests": metrics.active_requests(),
        "inflight": ops.inflight(),
        "running_reqs": st.running_reqs,
        "waiting_reqs": st.waiting_reqs,
    });
    let counters = json!({
        "prompt_tokens_total": st.total_prompt_tokens,
        "decode_tokens_total": st.total_completion_tokens,
        "http_prompt_tokens_total": metrics.served_prompt_tokens(),
        "http_completion_tokens_total": metrics.served_completion_tokens(),
        "last_prefill_tps": st.last_prefill_tps,
        "last_decode_tps": st.last_decode_tps,
        "kv_blocks_free": st.kv_blocks_free,
        "kv_blocks_total": st.kv_blocks_total,
        "kv_util": st.kv_util,
        "prefix_cache_hit_tokens": st.prefix_cache_hit_tokens,
        "prefix_cache_total_prompt_tokens": st.prefix_cache_total_prompt_tokens,
        "prefix_cache_hit_rate": prefix_cache_hit_rate,
    });
    let model_facts = json!({
        "gpu_name": view.gpu_name,
        "architecture": view.architecture,
        "family": view.family,
        "quant": probe_token(&view.quant),
        "kv": probe_token(&view.kv_codec),
        "context_length": view.max_context,
        "vocab_size": view.vocab_size,
        "head_count": view.num_attention_heads,
        "head_count_kv": view.num_key_value_heads,
        "embedding_length": view.hidden_size,
        "block_count": view.num_hidden_layers,
        // Same names and sources as `/props` so probes read one consistent fact.
        "prefill": view.prefill_chunk,
        "parallel": view.max_concurrency,
        "spec": view.spec_method.is_some(),
        "vision": view.vision,
        "tp": view.tp_size,
    });
    let tokens_scope = json!({
        "prompt_tokens_total": "engine_uncached_prefill_tokens",
        "decode_tokens_total": "engine_decode_steps_excluding_prefill_first_token",
        "http_prompt_tokens_total": "http_served_logical_prompt_tokens",
        "http_completion_tokens_total": "http_served_output_tokens_including_prefill_first_token",
    });
    let mut payload = live_state;
    for part in [
        counters,
        model_facts,
        json!({ "tokens_scope": tokens_scope }),
    ] {
        if let (Some(dst), Value::Object(src)) = (payload.as_object_mut(), part) {
            dst.extend(src);
        }
    }
    // Only real values: a named method and its draft width, else the keys are absent.
    if let Some(obj) = payload.as_object_mut() {
        if let Some(method) = &view.spec_method {
            obj.insert("spec_method".to_string(), json!(method));
        }
        if let Some(draft) = view.spec_draft_tokens {
            obj.insert("draft_tokens".to_string(), json!(draft));
        }
    }
    payload
}

/// llama.cpp-compatible Prometheus aliases appended to `/metrics`; each value is the same real
/// counter/gauge already exposed under `onecat_*` names.
pub(crate) fn llamacpp_metrics(
    stats: &EngineStats,
    metrics: &ServeMetrics,
    model_name: &str,
) -> String {
    let escaped = model_name.replace('\\', "\\\\").replace('"', "\\\"");
    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "# HELP llamacpp:prompt_tokens_total Cumulative uncached prompt tokens executed in engine prefill steps (excludes prefix-cache hits; same value as onecat_prompt_tokens_total).\n\
         # TYPE llamacpp:prompt_tokens_total counter\n\
         llamacpp:prompt_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP llamacpp:tokens_predicted_total Cumulative output tokens served at the HTTP layer including the prefill-emitted first token (same value as onecat_http_served_completion_tokens_total).\n\
         # TYPE llamacpp:tokens_predicted_total counter\n\
         llamacpp:tokens_predicted_total{{model=\"{escaped}\"}} {}\n\
         # HELP llamacpp:prompt_seconds_total Cumulative request prefill duration in seconds.\n\
         # TYPE llamacpp:prompt_seconds_total counter\n\
         llamacpp:prompt_seconds_total{{model=\"{escaped}\"}} {:.6}\n\
         # HELP llamacpp:tokens_predicted_seconds_total Cumulative request decode duration in seconds.\n\
         # TYPE llamacpp:tokens_predicted_seconds_total counter\n\
         llamacpp:tokens_predicted_seconds_total{{model=\"{escaped}\"}} {:.6}\n\
         # HELP llamacpp:n_decode_total Cumulative engine decode-phase tokens executed (excludes the prefill-emitted first token per choice).\n\
         # TYPE llamacpp:n_decode_total counter\n\
         llamacpp:n_decode_total{{model=\"{escaped}\"}} {}\n\
         # HELP llamacpp:requests_total Cumulative HTTP requests counted at endpoint entry (chat, completions, responses, anthropic messages, tokenize).\n\
         # TYPE llamacpp:requests_total counter\n\
         llamacpp:requests_total{{model=\"{escaped}\"}} {}\n\
         # HELP llamacpp:requests_processing Currently active HTTP requests.\n\
         # TYPE llamacpp:requests_processing gauge\n\
         llamacpp:requests_processing{{model=\"{escaped}\"}} {}\n\
         # HELP llamacpp:requests_deferred Requests waiting in the engine queue.\n\
         # TYPE llamacpp:requests_deferred gauge\n\
         llamacpp:requests_deferred{{model=\"{escaped}\"}} {}",
        stats.total_prompt_tokens,
        metrics.served_completion_tokens(),
        metrics.prefill_seconds_total(),
        metrics.decode_seconds_total(),
        stats.total_completion_tokens,
        metrics.requests_total(),
        metrics.active_requests(),
        stats.waiting_reqs,
    );
    if stats.last_prefill_tps.is_finite() && stats.last_prefill_tps > 0.0 {
        let _ = writeln!(
            out,
            "# HELP llamacpp:prompt_tokens_seconds Last measured engine prefill throughput in uncached tokens per second.\n\
             # TYPE llamacpp:prompt_tokens_seconds gauge\n\
             llamacpp:prompt_tokens_seconds{{model=\"{escaped}\"}} {:.2}",
            stats.last_prefill_tps,
        );
    }
    if stats.last_decode_tps.is_finite() && stats.last_decode_tps > 0.0 {
        let _ = writeln!(
            out,
            "# HELP llamacpp:predicted_tokens_seconds Last measured engine decode throughput in tokens per second (excludes the prefill first token).\n\
             # TYPE llamacpp:predicted_tokens_seconds gauge\n\
             llamacpp:predicted_tokens_seconds{{model=\"{escaped}\"}} {:.2}",
            stats.last_decode_tps,
        );
    }
    out
}

fn rate_field(value: f64, precision: usize) -> String {
    if value.is_finite() && value > 0.0 {
        format!("{value:.precision$}")
    } else {
        "n/a".to_string()
    }
}

/// One compact foreground line: last-step engine tok/s, cache, queue, KV (accounting basis is
/// documented in the deployment guide, not repeated on every line).
pub(crate) fn status_line(st: &EngineStats) -> String {
    let prefill = rate_field(st.last_prefill_tps, 0);
    let decode = rate_field(st.last_decode_tps, 1);
    let cache = if st.prefix_cache_total_prompt_tokens > 0 {
        format!(
            "{:.1}% ({}/{})",
            100.0 * st.prefix_cache_hit_tokens as f64 / st.prefix_cache_total_prompt_tokens as f64,
            st.prefix_cache_hit_tokens,
            st.prefix_cache_total_prompt_tokens
        )
    } else {
        "n/a".to_string()
    };
    let kv = if st.kv_blocks_total > 0 {
        format!(
            "{:.1}% ({}/{} free)",
            100.0 * st.kv_util,
            st.kv_blocks_free,
            st.kv_blocks_total
        )
    } else {
        "n/a".to_string()
    };
    format!(
        "[1cat] last-step prefill(uncached)={prefill} decode={decode} tok/s cache={cache} queue={}run/{}wait kv={kv}",
        st.running_reqs, st.waiting_reqs,
    )
}

/// Monotonic counters that advance on every completed prefill, decode or prefix-cache step.
fn stat_signature(st: &EngineStats) -> (u64, u64, u64) {
    (
        st.total_prompt_tokens,
        st.total_completion_tokens,
        st.prefix_cache_hit_tokens,
    )
}

/// The foreground line prints only while requests are in flight or a new statistic appeared,
/// so an idle server stays quiet instead of repeating a stale line.
fn tty_should_print(st: &EngineStats, last: (u64, u64, u64)) -> bool {
    st.running_reqs > 0
        || st.waiting_reqs > 0
        || st.gpu_step_in_flight
        || stat_signature(st) != last
}

/// Spawns the foreground status line; prints nothing when stdout is not a terminal.
pub(crate) fn spawn_tty_status(state: ServeState) {
    if !std::io::stdout().is_terminal() {
        return;
    }
    tokio::spawn(async move {
        let start = tokio::time::Instant::now() + TTY_STATUS_PERIOD;
        let mut ticker = tokio::time::interval_at(start, TTY_STATUS_PERIOD);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut last = stat_signature(&state.engine.stats());
        loop {
            ticker.tick().await;
            if !state.engine.is_alive() || state.ops.is_draining() {
                break;
            }
            let st = state.engine.stats();
            if !tty_should_print(&st, last) {
                continue;
            }
            last = stat_signature(&st);
            println!("{}", status_line(&st));
        }
    });
}

/// Formats a Unix timestamp as `YYYY-MM-DDTHH:MM:SSZ` (calendar via the shared `civil_from_days`).
pub(crate) fn rfc3339_utc(unix: u64) -> String {
    let (year, month, day) = crate::chat_templates_builtin::civil_from_days((unix / 86_400) as i64);
    let secs = unix % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3_600,
        (secs % 3_600) / 60,
        secs % 60,
    )
}

fn ollama_error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({ "error": message }))).into_response()
}

#[derive(Debug, Default, Deserialize)]
struct ShowQuery {
    model: Option<String>,
    name: Option<String>,
}

async fn telemetry_handler(State(state): State<ServeState>) -> Json<Value> {
    let view = ModelView::from_state(&state);
    let mut body = build_telemetry(
        &state.engine.stats(),
        &view,
        &state.metrics,
        &state.ops,
        state.engine.is_sleeping(),
        state.created_unix,
        crate::unix_now(),
    );
    if let Some(fields) = body.as_object_mut() {
        fields.extend(onecat_engine::gpu_telemetry::fields(&state.engine.plan().devices).await);
    }
    let files = state.engine.fingerprints();
    for (name, value) in [
        (
            "engine_build",
            option_env!("ONECAT_SOURCE_COMMIT").filter(|v| !v.is_empty()),
        ),
        ("engine_binary_sha256", files.binary.as_deref()),
        ("engine_backend_sha256", files.backend.as_deref()),
    ] {
        if let Some(value) = value {
            body[name] = json!(value);
        }
    }
    Json(body)
}

async fn usage_handler(State(state): State<ServeState>) -> Json<Value> {
    Json(build_usage(&state.engine.stats(), &state.metrics))
}

async fn props_handler(State(state): State<ServeState>) -> Json<Value> {
    Json(build_props(&ModelView::from_state(&state)))
}

async fn version_handler() -> Json<Value> {
    Json(version_payload())
}

async fn tags_handler(State(state): State<ServeState>) -> Json<Value> {
    Json(build_tags(
        &ModelView::from_state(&state),
        state.created_unix,
    ))
}

async fn ps_handler(State(state): State<ServeState>) -> Json<Value> {
    Json(build_ps(&ModelView::from_state(&state)))
}

async fn lm_models_handler(State(state): State<ServeState>) -> Json<Value> {
    Json(build_lm_models(&ModelView::from_state(&state)))
}

async fn api_show_get(State(state): State<ServeState>, Query(query): Query<ShowQuery>) -> Response {
    let view = ModelView::from_state(&state);
    let requested = query
        .model
        .or(query.name)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    match requested {
        Some(name) if !matches_model(&view, &name) => {
            ollama_error(StatusCode::NOT_FOUND, "model not found")
        }
        _ => Json(build_show(&view)).into_response(),
    }
}

async fn api_show_post(State(state): State<ServeState>, body: Bytes) -> Response {
    let Ok(doc) = serde_json::from_slice::<Value>(&body) else {
        return ollama_error(StatusCode::BAD_REQUEST, "invalid JSON body");
    };
    if !doc.is_object() {
        return ollama_error(
            StatusCode::BAD_REQUEST,
            "request body must be a JSON object",
        );
    }
    let requested = doc
        .get("model")
        .or_else(|| doc.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if requested.is_empty() {
        return ollama_error(StatusCode::BAD_REQUEST, "model is required");
    }
    let view = ModelView::from_state(&state);
    if !matches_model(&view, requested) {
        return ollama_error(StatusCode::NOT_FOUND, "model not found");
    }
    Json(build_show(&view)).into_response()
}

#[cfg(test)]
#[path = "telemetry_tests.rs"]
mod tests;
