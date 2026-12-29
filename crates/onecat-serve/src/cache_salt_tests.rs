// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use onecat_engine::request::CacheSalt;

#[test]
fn cache_salt_validates_boundaries_and_redacts_errors() {
    for bad in [
        json!(null),
        json!(false),
        json!(12),
        json!([]),
        json!({"private":1}),
        json!(""),
        json!("  "),
        json!("private".repeat(37)),
        json!("ä".repeat(129)),
    ] {
        let err = serde_json::from_value::<ChatCompletionRequest>(
            json!({"messages": [], "cache_salt": bad}),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("cache_salt"));
        assert!(!err.contains("private"));
    }
    let err = serde_json::from_value::<ChatCompletionRequest>(
        json!({"messages": [], "cache_salt": "private", "cache_namespace": "other"}),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("cache_salt") && !err.contains("private"));
    let req: ChatCompletionRequest =
        serde_json::from_value(json!({"messages": [], "cache_salt": "ä".repeat(128)})).unwrap();
    assert!(!format!("{req:?}").contains('ä'));
    assert!(req.cache_salt.is_some());
}

#[test]
fn cache_salt_only_changes_the_cache_identity() {
    let req = |key: &str| {
        serde_json::from_value::<ChatCompletionRequest>(
            json!({"messages": [{"role":"user","content":"test"}], "seed":42, "temperature":0,
            "thinking_budget":17, "session_id":"one", (key):"namespace"}),
        )
        .unwrap()
    };
    let plain = req("unused");
    let salted = req("cache_salt");
    assert_eq!(CacheSalt::namespace(plain.cache_salt, 7), 7);
    assert_ne!(CacheSalt::namespace(salted.cache_salt, 7), 7);
    assert_eq!(
        CacheSalt::namespace(salted.cache_salt, 7),
        CacheSalt::namespace(req("cache_namespace").cache_salt, 7)
    );
    assert_eq!(salted.seed, plain.seed);
    assert_eq!(salted.session_id, plain.session_id);
    assert_eq!(salted.temperature, plain.temperature);
    assert_eq!(salted.thinking_token_budget, plain.thinking_token_budget);
    assert_eq!(salted.messages[0].content, plain.messages[0].content);
}
