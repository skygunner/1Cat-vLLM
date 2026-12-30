// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Normal-Path Prefix-Cache Numerical Contract Verifier.
//
// Enforces bounded numerical error & task-quality equivalence across FP16 and INT8
// KV codecs while preserving full prefix-cache hits (1008 / 1072 / 1136) and
// production throughput (per docs/contributing/1cat-development.md §5):
//   1. Real-domain single-token probes (1137t + 1152t control, warm=1008, full replay=1136):
//      100% top-1 agreement, max |Δlogprob| <= max_prefix_logprob_delta (default 0.02),
//      replay exactness (<= 1e-4), zero non-finite logprobs.
//   2. Real multi-token QA tasks (1137t, up to 512 output tokens, cold=0 vs warm=1008 vs replay):
//      100% full token-ID match + task-quality content pass.
//   3. Frozen RSI-0060 1077-token fixture (`sha256 = d0999090...`):
//      - Hard gate: exact SHA-256 match for Qwen tokenization, `cached=1008` warm hit,
//        `cached=1072` replay exactness (`<= 1e-4`), cross-chunk top-1 agreement
//        (`cold == warm(1008)`), exactness for matching grids (`cached=1024 vs cold=0`,
//        `<= 1e-4`), zero non-finite logprobs, and zero KV leak.
//      - Separate telemetry: cross-chunk `top1_lp_delta` & `max_shared_lp_delta`.

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::verify_prefix_fixture::{
    FROZEN_RSI0060_INT8_SHA256, build_frozen_rsi0060_fixture, sha256_compact_i64_line,
};

#[path = "verify_prefix_qa.rs"]
mod qa;
#[path = "verify_prefix_status.rs"]
mod status;

const EXACT_TOL: f64 = 1e-4;
const CONTROL_LEN: usize = 1152;

// A Glimmer turn ends before the two-token assistant header. Only that exact
// tokenized suffix can substitute a turn checkpoint for the first replay.
fn first_replay_hit(ids: &[i64], suffix: &[i64]) -> u64 {
    // /tokenize can prepend BOS to the standalone suffix as well as the chat.
    let suffix = match suffix {
        [bos, rest @ ..] if rest.len() == 3 && ids.first() == Some(bos) => rest,
        _ => suffix,
    };
    if ids.len() == REAL_TARGET_LEN && suffix.len() == 3 && ids.ends_with(suffix) {
        return ((ids.len() - 2) / 16 * 16) as u64;
    }
    EXPECTED_REPLAY_REAL_HIT
}

const REAL_TARGET_LEN: usize = 1137;
const PRIME_PREFIX_LEN: usize = 1024;
const EXPECTED_WARM_HIT: u64 = 1008;
const ALIGNED_PRIME_LEN: usize = 1040;
const EXPECTED_ALIGNED_HIT: u64 = 1024;
const EXPECTED_REPLAY_REAL_HIT: u64 = 1136;
const EXPECTED_REPLAY_SYNTH_HIT: u64 = 1072;

type QaSpec = (&'static str, &'static str, fn(&str) -> bool);

#[derive(Debug, Clone)]
pub(crate) struct PrefixContractConfig<'a> {
    pub(crate) client: &'a reqwest::Client,
    pub(crate) warm_base_url: &'a str,
    pub(crate) cold_base_url: Option<&'a str>,
    pub(crate) model: &'a str,
    pub(crate) max_logprob_delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProbeOutcome {
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) top1_id: i64,
    pub(crate) top1_lp: f64,
    pub(crate) top5: Vec<(String, f64)>,
    pub(crate) all_finite: bool,
}

fn parse_probe_outcome(resp: &Value) -> Result<ProbeOutcome> {
    let prompt_tokens = resp["usage"]["prompt_tokens"]
        .as_u64()
        .context("missing usage.prompt_tokens")?;
    let cached_tokens = resp["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    let choice = &resp["choices"][0];
    let top1_id = choice["token_ids"][0]
        .as_i64()
        .context("missing choices[0].token_ids[0]")?;
    let top_map = choice["logprobs"]["top_logprobs"][0]
        .as_object()
        .context("missing choices[0].logprobs.top_logprobs[0]")?;
    let mut top5 = Vec::with_capacity(top_map.len());
    let mut all_finite = true;
    for (k, v) in top_map {
        match v.as_f64() {
            Some(lp) if lp.is_finite() => top5.push((k.clone(), lp)),
            _ => all_finite = false,
        }
    }
    top5.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top1_lp = top5
        .first()
        .map(|(_, lp)| *lp)
        .context("empty top_logprobs[0]")?;
    Ok(ProbeOutcome {
        prompt_tokens,
        cached_tokens,
        top1_id,
        top1_lp,
        top5,
        all_finite,
    })
}

fn check_hit(label: &str, kind: &str, got: u64, expected: u64, ge: bool, fails: &mut Vec<String>) {
    let ok = if ge { got >= expected } else { got == expected };
    if !ok {
        let op = if ge { ">=" } else { "=" };
        fails.push(format!(
            "{label}: expected {kind} cached_tokens{op}{expected}, got {got}"
        ));
    }
}

fn evaluate_grid_probe(
    label: &str,
    cold: &ProbeOutcome,
    warm: &ProbeOutcome,
    same_grid: bool,
    fails: &mut Vec<String>,
) -> f64 {
    check_hit(label, "cold", cold.cached_tokens, 0, false, fails);
    check_hit(
        label,
        "aligned warm",
        warm.cached_tokens,
        EXPECTED_ALIGNED_HIT,
        false,
        fails,
    );
    if !cold.all_finite || !warm.all_finite {
        fails.push(format!("{label}: non-finite logprob observed"));
    }
    if cold.top1_id != warm.top1_id {
        fails.push(format!(
            "{label}: top1 mismatch cold={} warm={}",
            cold.top1_id, warm.top1_id
        ));
    }
    if !same_grid {
        return max_shared_delta(cold, warm);
    }
    if cold.top5.len() != warm.top5.len() {
        fails.push(format!("{label}: same-chunk-grid top5 length mismatch"));
    }
    let mut max_lp_diff = (warm.top1_lp - cold.top1_lp).abs();
    let n = cold.top5.len().min(warm.top5.len());
    for i in 0..n {
        if cold.top5[i].0 != warm.top5[i].0 {
            fails.push(format!(
                "{label}: same-chunk-grid top5[{i}] key mismatch {:?} vs {:?}",
                cold.top5[i].0, warm.top5[i].0
            ));
        }
        max_lp_diff = max_lp_diff.max((warm.top5[i].1 - cold.top5[i].1).abs());
    }
    if max_lp_diff > EXACT_TOL {
        fails.push(format!(
            "{label}: same-chunk-grid max |Δlp|={max_lp_diff:.6} > {EXACT_TOL}"
        ));
    }
    max_lp_diff
}

pub(crate) fn evaluate_real_domain_probe(
    name: &str,
    cold: Option<&ProbeOutcome>,
    warm: &ProbeOutcome,
    replay: &ProbeOutcome,
    expected_replay: u64,
    max_lp_delta: f64,
    fails: &mut Vec<String>,
) -> Option<f64> {
    let lbl = format!("prefix/domain/{name}");
    check_hit(
        &lbl,
        "warm",
        warm.cached_tokens,
        EXPECTED_WARM_HIT,
        false,
        fails,
    );
    check_hit(
        &lbl,
        "replay",
        replay.cached_tokens,
        expected_replay,
        false,
        fails,
    );
    if !warm.all_finite || !replay.all_finite {
        fails.push(format!("{lbl}: non-finite logprob"));
    }
    if replay.top1_id != warm.top1_id || (replay.top1_lp - warm.top1_lp).abs() > EXACT_TOL {
        fails.push(format!(
            "{lbl}: replay drift warm=({}, {:.6}) vs replay=({}, {:.6})",
            warm.top1_id, warm.top1_lp, replay.top1_id, replay.top1_lp
        ));
    }
    let cold = cold?;
    check_hit(&lbl, "cold", cold.cached_tokens, 0, false, fails);
    if !cold.all_finite {
        fails.push(format!("{lbl}: cold non-finite logprob"));
    }
    let delta = (warm.top1_lp - cold.top1_lp).abs();
    if cold.top1_id != warm.top1_id {
        fails.push(format!(
            "{lbl}: cold/warm top1 mismatch cold={} warm={} (|Δlp|={delta:.6})",
            cold.top1_id, warm.top1_id
        ));
    }
    if delta > max_lp_delta {
        fails.push(format!(
            "{lbl}: |Δlp|={delta:.6} exceeded normal-path bound {max_lp_delta:.6}"
        ));
    }
    Some(delta)
}

pub(crate) fn evaluate_synthetic_fixture(
    label: &str,
    fixture_sha256: &str,
    is_frozen_rsi0060: bool,
    cold: Option<&ProbeOutcome>,
    warm: &ProbeOutcome,
    replay: &ProbeOutcome,
    fails: &mut Vec<String>,
) -> Value {
    if is_frozen_rsi0060 && fixture_sha256 != FROZEN_RSI0060_INT8_SHA256 {
        fails.push(format!(
            "{label}: frozen RSI-0060 fixture SHA-256 mismatch: got {fixture_sha256}, expected {FROZEN_RSI0060_INT8_SHA256}"
        ));
    }
    check_hit(
        label,
        "warm",
        warm.cached_tokens,
        EXPECTED_WARM_HIT,
        false,
        fails,
    );
    check_hit(
        label,
        "replay",
        replay.cached_tokens,
        EXPECTED_REPLAY_SYNTH_HIT,
        false,
        fails,
    );
    if !warm.all_finite || !replay.all_finite {
        fails.push(format!("{label}: non-finite logprob on warm/replay"));
    }
    if replay.top1_id != warm.top1_id || (replay.top1_lp - warm.top1_lp).abs() > EXACT_TOL {
        fails.push(format!(
            "{label}: replay(1072) drifted from warm(1008): warm=({}, {:.6}) replay=({}, {:.6})",
            warm.top1_id, warm.top1_lp, replay.top1_id, replay.top1_lp
        ));
    }
    let cross_chunk = cold.map(|c| {
        check_hit(label, "cold", c.cached_tokens, 0, false, fails);
        if !c.all_finite {
            fails.push(format!("{label}: non-finite logprob on cold"));
        }
        if c.top1_id != warm.top1_id {
            fails.push(format!(
                "{label}: cross-chunk top1 flip cold={} warm={}",
                c.top1_id, warm.top1_id
            ));
        }
        let max_shared_delta = max_shared_delta(c, warm);
        json!({
            "classification": "cross_chunk_frozen_fixture",
            "cold_id": c.top1_id,
            "warm_id": warm.top1_id,
            "same_top1": c.top1_id == warm.top1_id,
            "top1_lp_delta": (warm.top1_lp - c.top1_lp).abs(),
            "max_shared_lp_delta": max_shared_delta,
        })
    });
    json!({
        "label": label,
        "fixture_sha256": fixture_sha256,
        "is_frozen_rsi0060": is_frozen_rsi0060,
        "warm_cached": warm.cached_tokens,
        "replay_cached": replay.cached_tokens,
        "warm_id": warm.top1_id,
        "replay_eq": replay.top1_id == warm.top1_id,
        "cross_chunk_telemetry": cross_chunk,
    })
}

fn max_shared_delta(cold: &ProbeOutcome, warm: &ProbeOutcome) -> f64 {
    let mut delta = (warm.top1_lp - cold.top1_lp).abs();
    for (key, lp) in &cold.top5 {
        if let Some((_, other)) = warm.top5.iter().find(|(k, _)| k == key) {
            delta = delta.max((lp - other).abs());
        }
    }
    delta
}

async fn post_json(client: &reqwest::Client, url: &str, body: &Value) -> Result<Value> {
    client
        .post(url)
        .json(body)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("invalid JSON response")
}

async fn build_exact_len_chat(
    client: &reqwest::Client,
    base: &str,
    model: &str,
    name: &str,
    idx: usize,
    instruction: &str,
    target_len: usize,
) -> Result<(Value, Vec<i64>)> {
    let mut body = String::new();
    for j in 1..=52usize {
        body.push_str(&format!(
            "audit {idx} zone {} station {j} records {} ok\n",
            (j * 31 + idx) % 99,
            (idx * 127 + j * 773) % 9999
        ));
    }
    let mut pad = 0usize;
    for _ in 0..8 {
        let padding = if pad == 0 {
            String::new()
        } else {
            format!("note:{}\n", " pad".repeat(pad))
        };
        let content = format!("{name}\n{body}{padding}End of audit log.\n{instruction}");
        let chat = json!({
            "model": model,
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 512,
            "return_token_ids": true,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": content}]
        });
        let tok = post_json(client, &format!("{base}/tokenize"), &chat).await?;
        let count = tok["count"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .context("missing tokenize.count")?;
        if count == target_len {
            let arr = tok["tokens"]
                .as_array()
                .context("missing tokenize.tokens")?;
            ensure!(
                arr.len() == count,
                "tokenize.count differs from tokens length"
            );
            let mut ids = Vec::with_capacity(arr.len());
            for v in arr {
                ids.push(v.as_i64().context("non-integer token")?);
            }
            return Ok((chat, ids));
        }
        if count < target_len {
            pad = pad.saturating_add(target_len - count);
        } else {
            let over = count - target_len;
            ensure!(
                pad >= over,
                "prompt '{name}' already {count} tokens > target {target_len}"
            );
            pad -= over;
        }
    }
    anyhow::bail!("could not align '{name}' to exact {target_len} tokens")
}

async fn run_probe_completion(
    client: &reqwest::Client,
    base: &str,
    model: &str,
    prompt_ids: &[i64],
) -> Result<ProbeOutcome> {
    let req = json!({
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
        "logprobs": 5,
        "return_token_ids": true,
    });
    let resp = post_json(client, &format!("{base}/v1/completions"), &req).await?;
    parse_probe_outcome(&resp)
}

async fn tokenize_prompt_ids(
    client: &reqwest::Client,
    base: &str,
    prompt: &str,
) -> Result<Vec<i64>> {
    let tok = post_json(
        client,
        &format!("{base}/tokenize"),
        &json!({"prompt": prompt}),
    )
    .await?;
    let ids: Vec<i64> = tok["tokens"]
        .as_array()
        .context("missing tokenize.tokens")?
        .iter()
        .filter_map(Value::as_i64)
        .collect();
    ensure!(!ids.is_empty(), "empty tokenization for {prompt:?}");
    Ok(ids)
}

async fn prime_prefix(
    client: &reqwest::Client,
    base: &str,
    model: &str,
    prefix_ids: &[i64],
) -> Result<Value> {
    let req = json!({
        "model": model,
        "prompt": prefix_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
    });
    post_json(client, &format!("{base}/v1/completions"), &req).await
}

pub(crate) fn summarize_real_lp_deltas(deltas: &[Option<f64>]) -> Option<f64> {
    deltas
        .iter()
        .copied()
        .flatten()
        .fold(None, |acc, d| Some(acc.map_or(d, |cur| cur.max(d))))
}

pub(crate) async fn run_prefix_numerical_contract(
    cfg: &PrefixContractConfig<'_>,
    fails: &mut Vec<String>,
) -> Result<Value> {
    ensure!(
        cfg.max_logprob_delta.is_finite() && cfg.max_logprob_delta > 0.0,
        "--max-prefix-logprob-delta must be positive and finite"
    );
    let warm_base = cfg.warm_base_url.trim_end_matches('/');
    let cold_base = cfg.cold_base_url.map(|u| u.trim_end_matches('/'));
    let client = cfg.client;

    let suffix = tokenize_prompt_ids(client, warm_base, "<|eot|><|start|>assistant").await?;
    let domain_specs = [
        (
            "geo",
            "Name the capital city of Italy. Answer in one English word.",
        ),
        (
            "web",
            "What HTTP status code means Not Found? Give just the number.",
        ),
        ("sci", "Write the element symbol of sodium, no other words."),
        (
            "db",
            "Give the SQL keyword for removing duplicate rows in a SELECT statement.",
        ),
        (
            "lang",
            "Translate the word apple into Spanish. Give a single lowercase word.",
        ),
        (
            "math",
            "Calculate 19 times 24 plus 73. Answer with digits only.",
        ),
    ];
    let mut control = None;
    let mut domain_rows = Vec::with_capacity(domain_specs.len());
    let mut real_lp_deltas = Vec::with_capacity(domain_specs.len());
    for (idx, (name, instr)) in domain_specs
        .into_iter()
        .chain([("control_1152", "Name the capital of France.")])
        .enumerate()
    {
        let target = if idx == domain_specs.len() {
            CONTROL_LEN
        } else {
            REAL_TARGET_LEN
        };
        let (_, tokens) =
            build_exact_len_chat(client, warm_base, cfg.model, name, idx + 1, instr, target)
                .await?;
        let cold = match cold_base {
            Some(cb) => Some(run_probe_completion(client, cb, cfg.model, &tokens).await?),
            None => None,
        };
        prime_prefix(client, warm_base, cfg.model, &tokens[..PRIME_PREFIX_LEN]).await?;
        let warm = run_probe_completion(client, warm_base, cfg.model, &tokens).await?;
        let replay = run_probe_completion(client, warm_base, cfg.model, &tokens).await?;
        let expected = first_replay_hit(&tokens, &suffix);
        let full = if expected < EXPECTED_REPLAY_REAL_HIT {
            Some(run_probe_completion(client, warm_base, cfg.model, &tokens).await?)
        } else {
            None
        };
        for probe in [Some(&warm), Some(&replay), cold.as_ref(), full.as_ref()]
            .into_iter()
            .flatten()
        {
            ensure!(
                probe.prompt_tokens == target as u64,
                "prefix/domain/{name}: unexpected prompt length {}",
                probe.prompt_tokens
            );
        }
        if let Some(last) = &full {
            evaluate_real_domain_probe(
                &format!("{name}/full"),
                None,
                &warm,
                last,
                EXPECTED_REPLAY_REAL_HIT,
                cfg.max_logprob_delta,
                fails,
            );
        }
        let delta = evaluate_real_domain_probe(
            name,
            cold.as_ref(),
            &warm,
            &replay,
            expected,
            cfg.max_logprob_delta,
            fails,
        );
        real_lp_deltas.push(delta);
        let row = json!({
            "prompt_tokens": target, "expected_replay_cached":expected,
            "full_replay_cached":full.as_ref().unwrap_or(&replay).cached_tokens,
            "name": name,
            "cold_id": cold.as_ref().map(|c| c.top1_id),
            "warm_id": warm.top1_id,
            "warm_cached": warm.cached_tokens,
            "replay_cached": replay.cached_tokens,
            "lp_delta": delta,
        });
        if target == CONTROL_LEN {
            control = Some(row)
        } else {
            domain_rows.push(row)
        }
    }

    let qa_rows = qa::run(cfg, warm_base, cold_base, &suffix, fails).await?;

    // Frozen RSI-0060 1077-token fixture (`sha256 = d0999090...` on Qwen tokenizers):
    // gates exact SHA-256, cross-chunk top-1 agreement (`0` vs `1008`), replay (`1072`),
    // and exactness for matching grids (`0` vs `1024` only when aligned).
    let seed = tokenize_prompt_ids(
        client,
        warm_base,
        "The quick brown fox jumps over the lazy dog. ",
    )
    .await?;
    let pre_cross_ids = tokenize_prompt_ids(client, warm_base, "Sample 3 context: ").await?;
    let (synth_cross, is_frozen_rsi0060) = build_frozen_rsi0060_fixture(&pre_cross_ids, &seed);
    let synth_cross_sha = sha256_compact_i64_line(&synth_cross);
    let synth_cold = match cold_base {
        Some(cb) => Some(run_probe_completion(client, cb, cfg.model, &synth_cross).await?),
        None => None,
    };
    prime_prefix(
        client,
        warm_base,
        cfg.model,
        &synth_cross[..PRIME_PREFIX_LEN],
    )
    .await?;
    let synth_warm = run_probe_completion(client, warm_base, cfg.model, &synth_cross).await?;
    let synth_replay = run_probe_completion(client, warm_base, cfg.model, &synth_cross).await?;
    let synth_report = evaluate_synthetic_fixture(
        "prefix/synthetic/rsi0060_frozen_1008",
        &synth_cross_sha,
        is_frozen_rsi0060,
        synth_cold.as_ref(),
        &synth_warm,
        &synth_replay,
        fails,
    );

    let mut same_chunk_report = None;
    let mut cross_chunk_report = None;
    if let Some(cb) = cold_base {
        let pre_aligned_ids = tokenize_prompt_ids(client, warm_base, "Sample 31 context: ").await?;
        let (synth_aligned, _) = build_frozen_rsi0060_fixture(&pre_aligned_ids, &seed);
        let synth_aligned_sha = sha256_compact_i64_line(&synth_aligned);
        let (same_grid, grid) = status::grid(cfg, cb, warm_base, synth_aligned.len()).await?;
        let aligned_cold = run_probe_completion(client, cb, cfg.model, &synth_aligned).await?;
        let prime = prime_prefix(
            client,
            warm_base,
            cfg.model,
            &synth_aligned[..ALIGNED_PRIME_LEN],
        )
        .await?;
        ensure!(
            prime["usage"]["prompt_tokens"] == ALIGNED_PRIME_LEN
                && prime["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
            "expected a cold Sample 31 prime of {ALIGNED_PRIME_LEN} tokens"
        );
        let aligned_warm =
            run_probe_completion(client, warm_base, cfg.model, &synth_aligned).await?;
        ensure!(
            aligned_cold.prompt_tokens == synth_aligned.len() as u64
                && aligned_warm.prompt_tokens == aligned_cold.prompt_tokens,
            "unexpected Sample 31 prompt length"
        );
        let valid_hits =
            aligned_cold.cached_tokens == 0 && aligned_warm.cached_tokens == EXPECTED_ALIGNED_HIT;
        let max_diff = evaluate_grid_probe(
            "prefix/1024_sample31",
            &aligned_cold,
            &aligned_warm,
            same_grid && valid_hits,
            fails,
        );
        let mut row = json!({
            "fixture_sha256": synth_aligned_sha, "prefill_chunks":grid,
            "cold_id": aligned_cold.top1_id, "warm_id": aligned_warm.top1_id,
            "cold_cached": aligned_cold.cached_tokens, "warm_cached": aligned_warm.cached_tokens,
        });
        if valid_hits && same_grid {
            row["max_top5_lp_diff"] = json!(max_diff);
            same_chunk_report = Some(row);
        } else if valid_hits {
            row["max_shared_lp_delta"] = json!(max_diff);
            cross_chunk_report = Some(row);
        }
    }

    let token = *seed.last().context("empty drain probe seed")?;
    let warm_drain = status::drain(cfg, warm_base, "warm_server", token, fails).await;
    let cold_drain = match cold_base {
        Some(base) => Some(status::drain(cfg, base, "cold_server", token, fails).await),
        None => None,
    };

    let max_real_lp_delta = summarize_real_lp_deltas(&real_lp_deltas);
    let cold_warm_comparison = if cold_base.is_some() {
        "measured"
    } else {
        "unmeasured_no_cold_server"
    };

    Ok(json!({
        "paired_cold_server": cold_base.is_some(),
        "cold_warm_comparison": cold_warm_comparison,
        "max_allowed_real_lp_delta": cfg.max_logprob_delta,
        "observed_max_real_lp_delta": max_real_lp_delta,
        "real_domains": domain_rows,
        "control_1152": control,
        "real_qa": qa_rows,
        "same_chunk_grid_exact": same_chunk_report,
        "cross_chunk_grid": cross_chunk_report,
        "drain": {"warm":warm_drain,"cold":cold_drain},
        "synthetic_fixture": synth_report,
    }))
}

#[cfg(test)]
#[path = "verify_prefix_tests.rs"]
mod tests;
