// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Compare generated answers independently from single-token logprob probes.
use super::{
    EXPECTED_REPLAY_REAL_HIT, EXPECTED_WARM_HIT, PRIME_PREFIX_LEN, PrefixContractConfig, QaSpec,
    REAL_TARGET_LEN, build_exact_len_chat, check_hit, first_replay_hit, post_json, prime_prefix,
};
use anyhow::{Context, Result};
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq)]
struct QaOutcome {
    prompt_tokens: u64,
    cached_tokens: u64,
    token_ids: Vec<i64>,
    answer: String,
    finish: String,
    generated: u64,
    reasoning: Option<u64>,
}

fn parse_qa_outcome(resp: &Value) -> Result<QaOutcome> {
    let prompt_tokens = resp["usage"]["prompt_tokens"]
        .as_u64()
        .context("missing usage.prompt_tokens")?;
    let cached_tokens = resp["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    let choice = &resp["choices"][0];
    let ids_arr = choice["token_ids"]
        .as_array()
        .context("missing choices[0].token_ids")?;
    let mut token_ids = Vec::with_capacity(ids_arr.len());
    for v in ids_arr {
        token_ids.push(v.as_i64().context("non-integer token_id")?);
    }
    let answer = choice["message"]["content"]
        .as_str()
        .or_else(|| choice["text"].as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    Ok(QaOutcome {
        prompt_tokens,
        cached_tokens,
        token_ids,
        answer,
        finish: choice["finish_reason"]
            .as_str()
            .context("missing finish_reason")?
            .to_owned(),
        generated: resp["usage"]["completion_tokens"]
            .as_u64()
            .context("missing completion_tokens")?,
        reasoning: resp["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64(),
    })
}

impl QaOutcome {
    fn diagnostics(&self) -> Value {
        json!({"finish_reason":self.finish,"completion_tokens":self.generated,
            "reasoning_tokens":self.reasoning,"truncated":self.finish=="length", "cached_tokens": self.cached_tokens})
    }
}

fn check_answer(
    label: &str,
    phase: &str,
    value: &QaOutcome,
    check_content: fn(&str) -> bool,
    fails: &mut Vec<String>,
) {
    if value.prompt_tokens != REAL_TARGET_LEN as u64 {
        fails.push(format!(
            "{label}: {phase} input length {} != {REAL_TARGET_LEN}",
            value.prompt_tokens
        ));
    }
    if value.finish != "stop" {
        fails.push(format!(
            "{label}: {phase} incomplete, finish_reason={} after {} tokens (reasoning={:?})",
            value.finish, value.generated, value.reasoning
        ));
    } else if !check_content(&value.answer) {
        fails.push(format!(
            "{label}: {phase} answer failed content check: {:?}",
            value.answer
        ));
    }
}

async fn chat(cfg: &PrefixContractConfig<'_>, base: &str, req: &Value) -> Result<QaOutcome> {
    parse_qa_outcome(&post_json(cfg.client, &format!("{base}/v1/chat/completions"), req).await?)
}

pub(super) async fn run(
    cfg: &PrefixContractConfig<'_>,
    warm_base: &str,
    cold_base: Option<&str>,
    suffix: &[i64],
    fails: &mut Vec<String>,
) -> Result<Vec<Value>> {
    let qa_specs: [QaSpec; 4] = [
        (
            "json",
            r#"Emit exactly this one line without a code fence or commentary. {"status":"ok","code":200,"tag":"COBALT-91"}"#,
            |s| s.contains("\"COBALT-91\"") && s.contains("200"),
        ),
        (
            "arithmetic",
            "Compute 19 times 24 plus 73. Reply ONLY with the final decimal number, without any explanation.",
            |s| s.trim() == "529",
        ),
        (
            "fact",
            "Copy exactly the identifier in brackets and omit the brackets. [ORION-7742]",
            |s| s.contains("ORION-7742"),
        ),
        (
            "query",
            "Write a SQL SELECT to count rows from orders where amount exceeds 100. Return SQL only.",
            |s| {
                let u = s.to_ascii_uppercase();
                u.contains("SELECT")
                    && u.contains("COUNT")
                    && u.contains("ORDERS")
                    && u.contains("100")
            },
        ),
    ];
    let mut rows = Vec::with_capacity(qa_specs.len());
    for (idx, &(name, instr, checker)) in qa_specs.iter().enumerate() {
        let (req, tokens) = build_exact_len_chat(
            cfg.client,
            warm_base,
            cfg.model,
            name,
            idx + 11,
            instr,
            REAL_TARGET_LEN,
        )
        .await?;
        let cold = match cold_base {
            Some(base) => Some(chat(cfg, base, &req).await?),
            None => None,
        };
        prime_prefix(
            cfg.client,
            warm_base,
            cfg.model,
            &tokens[..PRIME_PREFIX_LEN],
        )
        .await?;
        let warm = chat(cfg, warm_base, &req).await?;
        let first = chat(cfg, warm_base, &req).await?;
        let expected = first_replay_hit(&tokens, suffix);
        let full = if expected < EXPECTED_REPLAY_REAL_HIT {
            Some(chat(cfg, warm_base, &req).await?)
        } else {
            None
        };
        let label = format!("prefix/qa/{name}");
        check_hit(
            &label,
            "warm",
            warm.cached_tokens,
            EXPECTED_WARM_HIT,
            false,
            fails,
        );
        check_answer(&label, "warm", &warm, checker, fails);
        for (phase, outcome, hit) in [
            ("cold", cold.as_ref(), 0),
            ("replay", Some(&first), expected),
            ("full replay", full.as_ref(), EXPECTED_REPLAY_REAL_HIT),
        ] {
            let Some(outcome) = outcome else { continue };
            check_hit(&label, phase, outcome.cached_tokens, hit, false, fails);
            check_answer(&label, phase, outcome, checker, fails);
            if warm.token_ids.is_empty() || warm.token_ids != outcome.token_ids {
                fails.push(format!("{label}: warm vs {phase} token_ids mismatch"));
            }
        }
        rows.push(json!({"name": name, "warm_cached": warm.cached_tokens, "replay_cached": first.cached_tokens,
            "expected_replay_cached": expected, "full_replay_cached": full.as_ref().unwrap_or(&first).cached_tokens,
            "same_ids": cold.as_ref().map(|c| c.token_ids == warm.token_ids), "answer": warm.answer,
            "cold":cold.as_ref().map(QaOutcome::diagnostics),"warm":warm.diagnostics(),"replay":first.diagnostics(),
            "full_replay":full.as_ref().map(QaOutcome::diagnostics)}));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_fails_even_if_content_looks_correct() {
        let response = json!({
            "usage":{"prompt_tokens":1137,"completion_tokens":64,"completion_tokens_details":{"reasoning_tokens":61}},
            "choices":[{"token_ids":[1],"finish_reason":"length","message":{"content":"529"}}]
        });
        let qa = parse_qa_outcome(&response).unwrap();
        assert_eq!(qa.diagnostics()["reasoning_tokens"], 61);
        assert_eq!(qa.diagnostics()["truncated"], true);
        let mut failures = Vec::new();
        check_answer("math", "warm", &qa, |s| s == "529", &mut failures);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].contains("finish_reason=length"));
    }
}
