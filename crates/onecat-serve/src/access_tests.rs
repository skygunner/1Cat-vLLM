// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use axum::{body::to_bytes, routing::get};
use tower::ServiceExt;

const ORIGIN: &str = "https://ai.tarnik.au";
fn app(hardened: bool) -> (Router, Arc<OpsState>) {
    let config = ServeOpsConfig {
        api_key: Some("fixture".into()),
        hardened,
        cors_allow_origin: Some(ORIGIN.into()),
        ..Default::default()
    };
    let ops = Arc::new(OpsState::new(config, Arc::new(ServeMetrics::new())));
    let mut app = Router::new();
    for path in [
        "/health",
        "/ready",
        "/v1/health",
        "/api/health",
        "/metrics",
        "/v1/radix_digest",
        "/v1/telemetry",
        "/v1/realtime",
    ] {
        app = app.route(path, get(|| async { "private" }));
    }
    (apply_ops_layers(app, ops.clone()), ops)
}

async fn check_denied(app: &Router, req: Request, hardened: bool) {
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(res.headers()[header::WWW_AUTHENTICATE], "Bearer");
    assert_eq!(res.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN], ORIGIN);
    for key in [
        "server",
        "x-request-id",
        "x-trace-id",
        "traceparent",
        "x-powered-by",
    ] {
        assert!(!res.headers().contains_key(key));
    }
    let body = to_bytes(res.into_body(), 128).await.unwrap();
    if hardened {
        assert!(body.is_empty());
    } else {
        assert_eq!(body, r#"{"error":"Unauthorized"}"#);
    }
}

#[tokio::test]
async fn anonymous_probes_are_read_only_and_only_available_in_standard_mode() {
    for hardened in [true, false] {
        let (app, ops) = app(hardened);
        for path in [
            "/health",
            "/ready",
            "/v1/health",
            "/api/health",
            "/metrics",
            "/v1/radix_digest",
            "/v1/telemetry",
            "/v1/realtime",
            "/unknown",
        ] {
            let request = || Request::builder().uri(path).header("origin", ORIGIN);
            let probe = matches!(path, "/health" | "/v1/health" | "/api/health" | "/ready");
            if !hardened && probe {
                let res = app
                    .clone()
                    .oneshot(request().body(Body::empty()).unwrap())
                    .await
                    .unwrap();
                assert_eq!(res.status(), StatusCode::OK);
                let body = to_bytes(res.into_body(), 128).await.unwrap();
                assert_eq!(
                    body,
                    if path == "/ready" {
                        r#"{"ready":true}"#
                    } else {
                        r#"{"status":"ok"}"#
                    }
                );
            } else {
                check_denied(&app, request().body(Body::empty()).unwrap(), hardened).await;
            }
            for invalid in [
                request().header("x-api-key", ""),
                request().header("authorization", "Basic fixture"),
                request()
                    .header("authorization", "Bearer wrong")
                    .header("x-api-key", "fixture"),
                request()
                    .header("x-api-key", "fixture")
                    .header("x-api-key", "wrong"),
                request().method("POST"),
                request().method("OPTIONS"),
            ] {
                check_denied(&app, invalid.body(Body::empty()).unwrap(), hardened).await;
            }
            for (name, value) in [
                ("authorization", "Bearer fixture"),
                ("x-api-key", "fixture"),
            ] {
                let res = app
                    .clone()
                    .oneshot(request().header(name, value).body(Body::empty()).unwrap())
                    .await
                    .unwrap();
                if path == "/unknown" {
                    assert_eq!(res.status(), StatusCode::NOT_FOUND);
                } else {
                    assert_eq!(to_bytes(res.into_body(), 128).await.unwrap(), "private");
                }
            }
        }
        ops.begin_drain();
        check_denied(
            &app,
            Request::builder()
                .uri("/v1/chat/completions?api_key=fixture")
                .method("POST")
                .body(Body::from("{"))
                .unwrap(),
            hardened,
        )
        .await;
        assert_eq!(ops.inflight(), 0);
    }
}

#[tokio::test]
async fn cors_preflight_requires_allowed_origin_method_and_headers() {
    for hardened in [true, false] {
        let (app, _) = app(hardened);
        for (origin, method, headers, ok) in [
            (ORIGIN, "GET", "authorization", true),
            (
                ORIGIN,
                "POST",
                "X-API-Key, Content-Type, Anthropic-Version, Anthropic-Beta",
                true,
            ),
            (ORIGIN, "DELETE", "authorization", false),
            (ORIGIN, "GET", "X-Unknown", false),
            ("https://example.org", "GET", "authorization", false),
        ] {
            let req = Request::builder()
                .uri("/v1/telemetry")
                .method("OPTIONS")
                .header("origin", origin)
                .header("access-control-request-method", method)
                .header("access-control-request-headers", headers)
                .body(Body::empty())
                .unwrap();
            if ok {
                let res = app.clone().oneshot(req).await.unwrap();
                assert_eq!(res.status(), StatusCode::NO_CONTENT);
                assert_eq!(res.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN], ORIGIN);
                assert!(to_bytes(res.into_body(), 1).await.unwrap().is_empty());
            } else {
                check_denied(&app, req, hardened).await;
            }
        }
    }
}

#[test]
fn realtime_credentials_must_agree() {
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        header::SEC_WEBSOCKET_PROTOCOL,
        HeaderValue::from_static("realtime, openai-insecure-api-key.fixture"),
    );
    assert!(validate_api_key_headers(&headers, "fixture"));
    headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer wrong"),
    );
    assert!(!validate_api_key_headers(&headers, "fixture"));
}
