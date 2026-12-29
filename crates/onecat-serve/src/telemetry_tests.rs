// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Regression tests for the probe/discovery compatibility surface and TTY status line.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::routing::{get, post};
use onecat_engine::{EngineStats, SchedulerMetricsSnapshot};
use tower::ServiceExt;

use crate::metrics::ServeMetrics;
use crate::ops_middleware::{OpsState, ServeOpsConfig, apply_ops_layers};

use super::*;

fn view(vision: bool) -> ModelView {
    ModelView {
        served_name: "glimmer".to_string(),
        architecture: "MuseGlimmerForCausalLM".to_string(),
        family: "muse_glimmer".to_string(),
        quant: "nvfp4_group16".to_string(),
        kv_codec: "int8_per_token_head".to_string(),
        max_context: 262_144,
        max_concurrency: 32,
        prefill_chunk: 4096,
        vocab_size: 152_064,
        hidden_size: 4096,
        num_hidden_layers: 48,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        gpu_name: "Tesla V100-SXM2-32GB".to_string(),
        vision,
        prefix_cache: true,
        spec_method: Some("mtp".to_string()),
        spec_draft_tokens: Some(4),
        tp_size: 2,
        parser_known: true,
        lora_adapters: vec!["adapter-a".to_string()],
    }
}

fn stats_with_activity() -> EngineStats {
    EngineStats {
        scheduler: SchedulerMetricsSnapshot {
            phase: "decode",
            ..SchedulerMetricsSnapshot::default()
        },
        running_reqs: 2,
        waiting_reqs: 1,
        kv_blocks_free: 30,
        kv_blocks_total: 64,
        kv_util: 0.53125,
        total_prompt_tokens: 1000,
        total_completion_tokens: 250,
        last_prefill_tps: 1234.5,
        last_decode_tps: 56.75,
        prefix_cache_hit_tokens: 400,
        prefix_cache_total_prompt_tokens: 1000,
        ..EngineStats::default()
    }
}

#[test]
fn telemetry_reports_real_counters_and_never_exposes_paths_or_keys() {
    let metrics = Arc::new(ServeMetrics::new());
    metrics.record_tokens(120, 40);
    let ops = OpsState::new(
        ServeOpsConfig {
            api_key: Some("sk-do-not-leak".to_string()),
            ..ServeOpsConfig::default()
        },
        Arc::clone(&metrics),
    );
    let base = view(false);

    let value = build_telemetry(
        &stats_with_activity(),
        &base,
        &metrics,
        &ops,
        false,
        1_700_000_000,
        1_700_000_120,
    );

    assert_eq!(value["status"], "ok");
    assert_eq!(value["service"], "1cat-vllm-v2");
    // `/props` and `/v1/telemetry` report the same engine identity.
    assert_eq!(value["engine"], "1CatRT Tarnik");
    assert_eq!(build_props(&base)["engine"], "1CatRT Tarnik");
    // Props-derived model facts share names and sources with `/props`.
    assert_eq!(value["prefill"], 4096);
    assert_eq!(value["parallel"], 32);
    assert_eq!(value["spec"], true);
    assert_eq!(value["spec_method"], "mtp");
    assert_eq!(value["vision"], false);
    assert_eq!(value["draft_tokens"], 4);
    assert_eq!(value["tp"], 2);
    assert_eq!(value["engine_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(value["model"], "glimmer");
    assert_eq!(value["max_seq"], 262_144);
    assert_eq!(value["uptime_sec"], 120);
    assert_eq!(value["running_reqs"], 2);
    assert_eq!(value["waiting_reqs"], 1);
    assert_eq!(value["last_prefill_tps"], 1234.5);
    assert_eq!(value["last_decode_tps"], 56.75);
    assert_eq!(value["http_prompt_tokens_total"], 120);
    assert_eq!(value["http_completion_tokens_total"], 40);
    assert_eq!(value["prompt_tokens_total"], 1000);
    assert_eq!(value["decode_tokens_total"], 250);
    assert_eq!(value["kv_blocks_free"], 30);
    assert_eq!(value["kv_blocks_total"], 64);
    assert_eq!(value["prefix_cache_hit_rate"], 0.4);
    assert_eq!(value["context_length"], 262_144);
    assert_eq!(value["head_count"], 32);
    assert_eq!(value["head_count_kv"], 8);
    assert_eq!(value["block_count"], 48);
    assert_eq!(value["embedding_length"], 4096);
    assert_eq!(value["vocab_size"], 152_064);
    assert_eq!(value["gpu_name"], "Tesla V100-SXM2-32GB");
    assert_eq!(value["quant"], "nvfp4");
    assert_eq!(value["kv"], "int8");
    // Accounting scopes stay explicit so no field can be read as the wrong quantity.
    assert_eq!(
        value["tokens_scope"]["decode_tokens_total"],
        "engine_decode_steps_excluding_prefill_first_token"
    );

    let serialized = value.to_string();
    assert!(!serialized.contains("sk-do-not-leak"), "{serialized}");
    assert!(!serialized.contains("model_path"), "{serialized}");
    assert!(!serialized.contains("pack_dir"), "{serialized}");

    // Without speculative decoding only real values remain: no method, no draft width.
    let plain = build_telemetry(
        &stats_with_activity(),
        &ModelView {
            spec_method: None,
            spec_draft_tokens: None,
            tp_size: 1,
            vision: true,
            ..view(false)
        },
        &metrics,
        &ops,
        false,
        1_700_000_000,
        1_700_000_120,
    );
    assert_eq!(plain["spec"], false);
    assert!(plain.get("spec_method").is_none(), "{plain}");
    assert!(plain.get("draft_tokens").is_none(), "{plain}");
    assert_eq!(plain["vision"], true);
    assert_eq!(plain["tp"], 1);
}

#[test]
fn usage_reports_http_tokens_and_engine_scope() {
    let metrics = Arc::new(ServeMetrics::new());
    metrics.record_tokens(120, 40);
    let value = build_usage(&stats_with_activity(), &metrics);
    assert_eq!(value["prompt_tokens"], 120);
    assert_eq!(value["completion_tokens"], 40);
    assert_eq!(value["total_tokens"], 160);
    assert_eq!(value["prompt_tokens_details"]["cached_tokens"], 400);
    assert_eq!(value["engine_prompt_tokens"], 1000);
    assert_eq!(value["engine_decode_tokens"], 250);
    assert_eq!(
        value["scope"]["completion_tokens"],
        "http_served_output_tokens_including_prefill_first_token"
    );
}

#[test]
fn props_matches_llama_cpp_shape() {
    let props = build_props(&view(false));
    assert_eq!(props["default_generation_settings"]["n_ctx"], 262_144);
    assert_eq!(props["model_alias"], "glimmer");
    assert_eq!(props["modalities"]["vision"], false);
    assert_eq!(props["engine"], "1CatRT Tarnik");
    assert_eq!(props["engine_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(props["build_info"], env!("CARGO_PKG_VERSION"));
    assert_eq!(props["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(props["total_slots"], 32);
    // Speculative decoding is a boolean with the method named separately.
    assert_eq!(props["spec"], true);
    assert_eq!(props["spec_method"], "mtp");
    // Quant/KV collapse to the whole-token vocabulary probes match on.
    assert_eq!(props["quant"], "nvfp4");
    assert_eq!(props["kv"], "int8");
    assert!(props.get("model_path").is_none());
    assert!(props.get("model").is_none());

    let plain = build_props(&ModelView {
        spec_method: None,
        ..view(false)
    });
    assert_eq!(plain["spec"], false);
    assert!(plain.get("spec_method").is_none());
}

#[test]
fn show_details_model_info_and_capabilities_reflect_real_model() {
    let with_vision = build_show(&view(true));
    assert_eq!(with_vision["details"]["family"], "muse_glimmer");
    assert_eq!(with_vision["details"]["families"][0], "muse_glimmer");
    assert_eq!(
        with_vision["details"]["quantization_level"],
        "nvfp4_group16"
    );
    assert_eq!(
        with_vision["model_info"]["general.architecture"],
        "muse_glimmer"
    );
    assert_eq!(
        with_vision["model_info"]["muse_glimmer.context_length"],
        262_144
    );
    assert_eq!(
        with_vision["model_info"]["muse_glimmer.vocab_size"],
        152_064
    );
    assert_eq!(
        with_vision["model_info"]["muse_glimmer.attention.head_count_kv"],
        8
    );
    assert_eq!(with_vision["parameters"], "num_ctx 262144");
    assert_eq!(with_vision["context_length"], 262_144);
    assert_eq!(with_vision["head_count_kv"], 8);
    let caps = with_vision["capabilities"].as_array().unwrap();
    assert!(caps.contains(&serde_json::json!("completion")));
    assert!(caps.contains(&serde_json::json!("tools")));
    assert!(caps.contains(&serde_json::json!("thinking")));
    assert!(caps.contains(&serde_json::json!("vision")));

    let text_only = build_show(&view(false));
    let caps = text_only["capabilities"].as_array().unwrap();
    assert!(!caps.contains(&serde_json::json!("vision")));

    // Unknown model family: tool/thinking support is not claimed, real facts stay.
    let unknown = build_show(&ModelView {
        parser_known: false,
        ..view(true)
    });
    let caps = unknown["capabilities"].as_array().unwrap();
    assert!(caps.contains(&serde_json::json!("completion")));
    assert!(caps.contains(&serde_json::json!("vision")));
    assert!(!caps.contains(&serde_json::json!("tools")), "{unknown}");
    assert!(!caps.contains(&serde_json::json!("thinking")), "{unknown}");
}

#[test]
fn show_model_matching_accepts_latest_suffix_and_rejects_unknown() {
    let view = view(false);
    assert!(matches_model(&view, "glimmer"));
    assert!(matches_model(&view, "glimmer:latest"));
    assert!(matches_model(&view, "adapter-a"));
    assert!(!matches_model(&view, "other-model"));
    assert!(!matches_model(&view, ""));
}

#[test]
fn tags_and_ps_list_served_model_without_fabricated_fields() {
    let view = view(false);
    let tags = build_tags(&view, 1_700_000_000);
    assert_eq!(tags["models"][0]["name"], "glimmer");
    assert_eq!(tags["models"][0]["details"]["family"], "muse_glimmer");
    assert_eq!(tags["models"][0]["modified_at"], "2023-11-14T22:13:20Z");
    // No fabricated digest/size/parameter-size claims.
    assert!(tags["models"][0].get("digest").is_none());
    assert!(tags["models"][0].get("size").is_none());
    assert!(tags["models"][0]["details"].get("parameter_size").is_none());

    let ps = build_ps(&view);
    assert_eq!(ps["models"][0]["name"], "glimmer");
    assert_eq!(ps["models"][1]["name"], "adapter-a");
}

#[test]
fn lm_studio_models_report_real_context_and_vision() {
    let models = build_lm_models(&view(true));
    assert_eq!(models["models"][0]["key"], "glimmer");
    assert_eq!(
        models["models"][0]["loaded_instances"][0]["config"]["context_length"],
        262_144
    );
    assert_eq!(models["models"][0]["capabilities"]["vision"], true);
    // Training provenance is not observable, so trained_for_tool_use is never claimed.
    assert!(
        models["models"][0]["capabilities"]
            .get("trained_for_tool_use")
            .is_none()
    );
    let text_only = build_lm_models(&view(false));
    assert_eq!(text_only["models"][0]["capabilities"]["vision"], false);
}

#[test]
fn version_payload_reports_crate_version() {
    assert!(env!("CARGO_PKG_VERSION").contains("+tarnik."));
    assert_eq!(version_payload()["version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn llamacpp_metrics_aliases_report_real_counters_and_skip_unmeasured_gauges() {
    let metrics = Arc::new(ServeMetrics::new());
    metrics.record_tokens(120, 40);
    metrics.record_request_timing(
        std::time::Duration::from_millis(500),
        std::time::Duration::from_millis(250),
    );
    let body = llamacpp_metrics(&stats_with_activity(), &metrics, "glimmer");

    assert!(body.contains("llamacpp:prompt_tokens_total{model=\"glimmer\"} 1000"));
    assert!(body.contains("llamacpp:tokens_predicted_total{model=\"glimmer\"} 40"));
    assert!(body.contains("llamacpp:prompt_seconds_total{model=\"glimmer\"} 0.500000"));
    assert!(body.contains("llamacpp:tokens_predicted_seconds_total{model=\"glimmer\"} 0.250000"));
    assert!(body.contains("llamacpp:n_decode_total{model=\"glimmer\"} 250"));
    assert!(body.contains("llamacpp:requests_deferred{model=\"glimmer\"} 1"));
    assert!(body.contains("llamacpp:prompt_tokens_seconds{model=\"glimmer\"} 1234.50"));
    assert!(body.contains("llamacpp:predicted_tokens_seconds{model=\"glimmer\"} 56.75"));

    // Zero throughput means "not measured yet": no gauge is fabricated.
    let idle = llamacpp_metrics(&EngineStats::default(), &metrics, "glimmer");
    assert!(!idle.contains("llamacpp:prompt_tokens_seconds"));
    assert!(!idle.contains("llamacpp:predicted_tokens_seconds"));
}

#[test]
fn status_line_handles_zero_denominators_and_cache() {
    let idle = status_line(&EngineStats::default());
    assert!(idle.starts_with("[1cat] last-step "), "{idle}");
    assert!(idle.contains("prefill(uncached)=n/a"), "{idle}");
    assert!(idle.contains("decode=n/a"), "{idle}");
    assert!(idle.contains("cache=n/a"), "{idle}");
    assert!(idle.contains("kv=n/a"), "{idle}");

    let busy = status_line(&stats_with_activity());
    assert!(busy.contains("prefill(uncached)=1234"), "{busy}");
    assert!(busy.contains("decode=56.8 tok/s"), "{busy}");
    assert!(busy.contains("cache=40.0% (400/1000)"), "{busy}");
    assert!(busy.contains("queue=2run/1wait"), "{busy}");
    assert!(busy.contains("kv=53.1% (30/64 free)"), "{busy}");
    // One compact line; the accounting basis lives in the docs, not on every line.
    assert!(busy.len() <= 128, "{}", busy.len());

    let odd = status_line(&EngineStats {
        last_prefill_tps: f64::NAN,
        ..EngineStats::default()
    });
    assert!(odd.contains("prefill(uncached)=n/a"), "{odd}");
}

#[test]
fn probe_paths_cover_discovery_aliases() {
    for path in [
        "/v1/telemetry",
        "/telemetry",
        "/metrics.json",
        "/props",
        "/v1/props",
        "/version",
        "/api/version",
        "/v1/usage",
        "/api/tags",
        "/api/ps",
        "/api/show",
        "/api/v1/models",
        "/api/v0/models",
        "/server_info",
        "/get_server_info",
    ] {
        assert!(is_probe_path(path), "{path} must be a probe path");
    }
    assert!(!is_probe_path("/v1/chat/completions"));
    assert!(!is_probe_path("/v1/sleep"));
}

fn probe_app(cfg: ServeOpsConfig) -> (Router, Arc<OpsState>) {
    let metrics = Arc::new(ServeMetrics::new());
    let ops = Arc::new(OpsState::new(cfg, metrics));
    let router = Router::new()
        .route("/v1/health", get(|| async { StatusCode::OK }))
        .route("/api/health", get(|| async { StatusCode::OK }))
        .route("/v1/telemetry", get(|| async { StatusCode::OK }))
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route("/v1/chat/completions", post(|| async { StatusCode::OK }));
    (apply_ops_layers(router, Arc::clone(&ops)), ops)
}

async fn get_status(app: &Router, path: &str, key: Option<&str>) -> StatusCode {
    let mut builder = Request::builder().uri(path);
    if let Some(key) = key {
        builder = builder.header("authorization", format!("Bearer {key}"));
    }
    app.clone()
        .oneshot(builder.body(Body::empty()).unwrap())
        .await
        .unwrap()
        .status()
}

#[tokio::test]
async fn health_aliases_bypass_auth_but_telemetry_requires_it() {
    let (app, _ops) = probe_app(ServeOpsConfig {
        api_key: Some("sk-test".to_string()),
        ..ServeOpsConfig::default()
    });
    for path in ["/v1/health", "/api/health"] {
        assert_eq!(get_status(&app, path, None).await, StatusCode::OK, "{path}");
    }
    assert_eq!(
        get_status(&app, "/v1/telemetry", None).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        get_status(&app, "/v1/telemetry", Some("sk-test")).await,
        StatusCode::OK
    );
    assert_eq!(
        get_status(&app, "/v1/models", None).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        get_status(&app, "/v1/models", Some("sk-test")).await,
        StatusCode::OK
    );
}

#[tokio::test]
async fn telemetry_probe_does_not_consume_queue_slot_when_saturated() {
    let (app, ops) = probe_app(ServeOpsConfig {
        max_queue_depth: 1,
        ..ServeOpsConfig::default()
    });
    let held = ops.try_acquire_slot().expect("first admission slot");
    let chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat.status(), StatusCode::TOO_MANY_REQUESTS);
    // Probe paths observe the server without taking (or failing for) an admission slot.
    assert_eq!(
        get_status(&app, "/v1/telemetry", None).await,
        StatusCode::OK
    );
    assert_eq!(get_status(&app, "/v1/models", None).await, StatusCode::OK);
    drop(held);
    assert_eq!(ops.inflight(), 0);
}

#[test]
fn tty_line_prints_only_when_active_or_new_stats() {
    let idle = EngineStats::default();
    let stepped = EngineStats {
        total_completion_tokens: 1,
        ..EngineStats::default()
    };
    let gpu_busy = EngineStats {
        gpu_step_in_flight: true,
        ..EngineStats::default()
    };

    assert!(!tty_should_print(&idle, stat_signature(&idle)));
    assert!(tty_should_print(&stepped, stat_signature(&idle)));
    assert!(tty_should_print(&gpu_busy, stat_signature(&idle)));
    assert!(tty_should_print(
        &stats_with_activity(),
        stat_signature(&idle)
    ));
}

#[test]
fn rfc3339_utc_formats_known_timestamps() {
    assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
    assert_eq!(rfc3339_utc(1_700_000_000), "2023-11-14T22:13:20Z");
    assert_eq!(rfc3339_utc(1_709_164_800), "2024-02-29T00:00:00Z");
}
