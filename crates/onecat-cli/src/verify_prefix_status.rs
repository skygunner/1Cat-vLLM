// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Check the server's prefill configuration and deferred checkpoint copies.

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::{PrefixContractConfig, post_json};

async fn get(client: &reqwest::Client, base: &str, path: &str) -> Result<Value> {
    Ok(client
        .get(format!("{base}{path}"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?)
}

pub(super) fn chunk_limits(props: &Value, status: &Value, len: usize) -> Result<(usize, usize)> {
    let cap = serde_json::from_value::<usize>(props["prefill"].clone())
        .context("missing or invalid /props prefill")?;
    ensure!(cap > 0, "invalid prefill chunk");
    let short = status["scheduler"]
        .get("short_prompt_chunking")
        .context("missing short_prompt_chunking")?;
    let Some(short) =
        serde_json::from_value::<Option<onecat_plan::ShortPromptChunking>>(short.clone())?
    else {
        return Ok((cap, cap));
    };
    ensure!(
        short.chunk_tokens > 0 && short.threshold_tokens > 0,
        "invalid short prompt configuration"
    );
    short.validate(cap)?;
    Ok((
        short.chunk_limit(super::ALIGNED_PRIME_LEN, cap),
        short.chunk_limit(len, cap),
    ))
}

// For serial probes, compare the cold chunk ends with the prefix and resumed suffix.
// A prime chunk straddling the hit is not a matching prefix boundary.
pub(super) fn same_grid(len: usize, cold: usize, prime: usize, warm: usize) -> bool {
    let hit = super::EXPECTED_ALIGNED_HIT as usize;
    let suffix = len - hit;
    cold == prime && hit.is_multiple_of(cold) && cold.min(suffix) == warm.min(suffix)
}

pub(super) async fn grid(
    cfg: &PrefixContractConfig<'_>,
    cold: &str,
    warm: &str,
    len: usize,
) -> Result<(bool, Value)> {
    let limits = async |base: &str| {
        let props = get(cfg.client, base, "/props").await?;
        let status = get(cfg.client, base, "/v1/1cat/status").await?;
        chunk_limits(&props, &status, len)
    };
    let (_, cold_chunk) = limits(cold).await.context("cold prefill configuration")?;
    let (prime_chunk, warm_chunk) = limits(warm).await.context("warm prefill configuration")?;
    let same = same_grid(len, cold_chunk, prime_chunk, warm_chunk);
    Ok((
        same,
        json!({"source":"configured_limits", "cold":cold_chunk,"prime":prime_chunk,"warm":warm_chunk,"same_grid":same}),
    ))
}

fn snapshot(st: &Value) -> Value {
    json!({"running":st["requests"]["running"],"waiting":st["requests"]["waiting"],
        "blocks_free":st["kv"]["blocks_free"],"blocks_total":st["kv"]["blocks_total"]})
}

pub(super) fn outstanding(s: &Value) -> Result<u64> {
    ensure!(
        s["running"] == 0 && s["waiting"] == 0,
        "server did not drain: {s}"
    );
    let total = s["blocks_total"].as_u64().context("invalid blocks_total")?;
    let free = s["blocks_free"].as_u64().context("invalid blocks_free")?;
    ensure!(total > 0 && free <= total, "invalid KV counters: {s}");
    Ok(total - free)
}

pub(super) async fn drain(
    cfg: &PrefixContractConfig<'_>,
    base: &str,
    label: &str,
    token: i64,
    fails: &mut Vec<String>,
) -> Value {
    let mut report = json!({"before":null,"after":null});
    let result: Result<()> =
        async {
            let status = get(cfg.client, base, "/v1/1cat/status").await?;
            report["before"] = snapshot(&status);
            if outstanding(&report["before"])? > 0 {
                // The next dispatch copies pending tails and releases their eviction pins.
                let resp = post_json(cfg.client, &format!("{base}/v1/completions"), &json!({
                "model":cfg.model,"prompt":[token],"max_tokens":1,"temperature":0.0,"seed":42
            })).await?;
                ensure!(
                    resp["usage"]["prompt_tokens"] == 1 && resp["usage"]["completion_tokens"] == 1,
                    "invalid drain probe usage"
                );
                report["after"] = snapshot(&get(cfg.client, base, "/v1/1cat/status").await?);
                ensure!(
                    report["after"]["blocks_total"] == report["before"]["blocks_total"],
                    "KV capacity changed during drain"
                );
                let left = outstanding(&report["after"])?;
                ensure!(
                    left == 0,
                    "{left} KV blocks still unavailable after drain probe"
                );
            }
            Ok(())
        }
        .await;
    if let Err(error) = result {
        fails.push(format!("prefix/{label}: {error:#}"));
    }
    report
}
