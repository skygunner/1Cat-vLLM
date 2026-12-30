// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for normal-path prefix-cache numerical contract (`verify_prefix.rs`).

use serde_json::json;

use crate::verify_prefix_fixture::{
    FROZEN_RSI0060_INT8_SHA256, QWEN_FOX_SEED, QWEN_SAMPLE3_PREFIX, build_frozen_rsi0060_fixture,
    sha256_compact_i64_line,
};

use super::{
    ProbeOutcome, evaluate_grid_probe, evaluate_real_domain_probe, evaluate_synthetic_fixture,
    status, summarize_real_lp_deltas,
};

fn mk_probe(cached: u64, id: i64, lp: f64) -> ProbeOutcome {
    ProbeOutcome {
        prompt_tokens: 1137,
        cached_tokens: cached,
        top1_id: id,
        top1_lp: lp,
        top5: vec![("R".into(), lp), ("Roma".into(), lp - 5.0)],
        all_finite: true,
    }
}

#[test]
fn real_domain_bound_accepts_small_drift_and_rejects_excess_or_miss() {
    let cold = mk_probe(0, 49, -0.0118);
    let warm = mk_probe(1008, 49, -0.0153);
    let replay = mk_probe(1136, 49, -0.0153);
    let mut fails = Vec::new();
    let d = evaluate_real_domain_probe("geo", Some(&cold), &warm, &replay, 1136, 0.02, &mut fails);
    assert!(fails.is_empty(), "{fails:?}");
    assert!(d.unwrap_or(1.0) < 0.004);

    let bad_warm = mk_probe(1008, 49, -0.05);
    let bad_replay = mk_probe(1136, 49, -0.05);
    evaluate_real_domain_probe(
        "geo",
        Some(&cold),
        &bad_warm,
        &bad_replay,
        1136,
        0.02,
        &mut fails,
    );
    assert_eq!(fails.len(), 1);
    assert!(fails[0].contains("exceeded normal-path bound"));

    let no_hit = mk_probe(0, 49, -0.0118);
    let mut hit_fails = Vec::new();
    evaluate_real_domain_probe(
        "geo",
        Some(&cold),
        &no_hit,
        &replay,
        1136,
        0.02,
        &mut hit_fails,
    );
    assert!(!hit_fails.is_empty());
}

#[test]
fn only_a_rendered_turn_can_use_the_earlier_first_checkpoint() {
    let mut ids = vec![1; 1137];
    let suffix = [91, 92, 93];
    assert_eq!(super::first_replay_hit(&ids, &suffix), 1136);
    ids[1134..].copy_from_slice(&suffix);
    assert_eq!(super::first_replay_hit(&ids, &suffix), 1120);
    assert_eq!(super::first_replay_hit(&ids, &[1, 91, 92, 93]), 1120);
    assert_eq!(super::first_replay_hit(&ids, &[2, 91, 92, 93]), 1136);
    ids.splice(0..0, [2; 15]);
    assert_eq!(super::first_replay_hit(&ids, &suffix), 1136);
    let warm = mk_probe(1008, 49, -0.1);
    let short = mk_probe(1120, 49, -0.1);
    let mut fails = Vec::new();
    evaluate_real_domain_probe("turn", None, &warm, &short, 1120, 0.02, &mut fails);
    assert!(fails.is_empty());
    evaluate_real_domain_probe("full", None, &warm, &short, 1136, 0.02, &mut fails);
    assert_eq!(fails.len(), 1);
}

#[test]
fn same_chunk_grid_enforces_exact_match() {
    let cold = mk_probe(0, 93530, -0.7538);
    let warm = mk_probe(1024, 93530, -0.7538);
    let mut fails = Vec::new();
    let diff = evaluate_grid_probe("aligned", &cold, &warm, true, &mut fails);
    assert!(fails.is_empty(), "{fails:?}");
    assert_eq!(diff, 0.0);

    let drifted = mk_probe(1024, 93530, -0.7600);
    evaluate_grid_probe("aligned", &cold, &drifted, true, &mut fails);
    assert_eq!(fails.len(), 1);
    fails.clear();
    assert!(evaluate_grid_probe("cross", &cold, &drifted, false, &mut fails) > 0.001);
    assert!(fails.is_empty());
    let mut wrong = mk_probe(1008, 42, -0.76);
    wrong.all_finite = false;
    evaluate_grid_probe("cross", &cold, &wrong, false, &mut fails);
    assert_eq!(fails.len(), 3);
}

#[test]
fn frozen_rsi0060_int8_fixture_matches_canonical_sha256() {
    let (ids, is_frozen) = build_frozen_rsi0060_fixture(&QWEN_SAMPLE3_PREFIX, &QWEN_FOX_SEED);
    assert!(is_frozen);
    assert_eq!(ids.len(), 1077);
    for idx in [1029usize, 1040, 1051, 1062, 1073] {
        assert_eq!(ids[idx], 561, "index {idx} must keep frozen token 561");
    }
    assert_eq!(sha256_compact_i64_line(&ids), FROZEN_RSI0060_INT8_SHA256);
}

#[test]
fn synthetic_fixture_gates_sha_hits_cross_chunk_top1_and_replay() {
    let cold = mk_probe(0, 33075, -0.4338);
    let warm = mk_probe(1008, 33075, -0.1959);
    let replay = mk_probe(1072, 33075, -0.1959);
    let mut fails = Vec::new();
    let rep = evaluate_synthetic_fixture(
        "rsi0060",
        FROZEN_RSI0060_INT8_SHA256,
        true,
        Some(&cold),
        &warm,
        &replay,
        &mut fails,
    );
    assert!(fails.is_empty(), "{fails:?}");
    assert_eq!(rep["fixture_sha256"], FROZEN_RSI0060_INT8_SHA256);
    assert_eq!(rep["cross_chunk_telemetry"]["same_top1"], true);

    let flipped_cold = mk_probe(0, 93530, -0.7538);
    let mut flip_fails = Vec::new();
    evaluate_synthetic_fixture(
        "rsi0060",
        FROZEN_RSI0060_INT8_SHA256,
        true,
        Some(&flipped_cold),
        &warm,
        &replay,
        &mut flip_fails,
    );
    assert!(
        flip_fails
            .iter()
            .any(|f| f.contains("cross-chunk top1 flip")),
        "{flip_fails:?}"
    );

    let bad_replay = mk_probe(1072, 93530, -0.7538);
    evaluate_synthetic_fixture(
        "rsi0060",
        FROZEN_RSI0060_INT8_SHA256,
        true,
        Some(&cold),
        &warm,
        &bad_replay,
        &mut fails,
    );
    assert_eq!(fails.len(), 1);
}

#[test]
fn chunk_limits_distinguish_a_hit_from_matching_boundaries() {
    use status::{chunk_limits, same_grid};
    assert!(same_grid(1077, 1024, 1024, 1024));
    assert!(same_grid(1077, 512, 512, 4096));
    assert!(!same_grid(1077, 4096, 4096, 4096));
    assert!(!same_grid(1077, 1024, 4096, 1024));
    assert!(!same_grid(1077, 1024, 1024, 32));
    assert!(!same_grid(1077, 1008, 1008, 1008));
    let props = json!({"prefill":4096});
    let st = json!({"scheduler":{"short_prompt_chunking":{"chunk_tokens":1024,"threshold_tokens":1040}}});
    assert_eq!(chunk_limits(&props, &st, 1077).unwrap(), (1024, 4096));
    assert!(chunk_limits(&props, &json!({}), 1077).is_err());
    assert!(chunk_limits(&json!({"prefill":0}), &st, 1077).is_err());
}

#[test]
fn drain_requires_idle_queue_and_valid_counters() {
    let mut s = json!({"running":0,"waiting":0,"blocks_free":33,"blocks_total":100});
    assert_eq!(status::outstanding(&s).unwrap(), 67);
    for key in ["running", "waiting"] {
        s[key] = json!(1);
        assert!(status::outstanding(&s).is_err());
        s[key] = json!(0);
    }
    for free in [json!(101), json!(null)] {
        s["blocks_free"] = free;
        assert!(status::outstanding(&s).is_err());
    }
}

#[test]
fn unpaired_real_lp_deltas_summarize_to_null_instead_of_zero() {
    assert_eq!(summarize_real_lp_deltas(&[]), None);
    assert_eq!(summarize_real_lp_deltas(&[None; 6]), None);
    assert_eq!(json!(summarize_real_lp_deltas(&[None; 6])), json!(null));
    assert_eq!(summarize_real_lp_deltas(&[Some(0.0)]), Some(0.0));
    assert_eq!(
        summarize_real_lp_deltas(&[Some(0.0012), None, Some(0.0145), Some(0.0031)]),
        Some(0.0145)
    );
}
