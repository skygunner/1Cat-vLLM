// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

fn mask(limit: usize) -> GlimmerBudget {
    GlimmerBudget {
        limit,
        close: 4,
        inner: None,
        recipient: Some(1),
        pieces: Arc::new(
            [
                " to",
                "=self",
                "<|message|>",
                "body",
                "<|eom|>",
                "<|start|>",
                "assistant",
                "=user",
                "to",
                "=",
                "self",
            ]
            .map(str::to_owned)
            .to_vec(),
        ),
        cursor: Mutex::new(Cursor::new(false)),
    }
}

fn commit(m: &GlimmerBudget, ids: &[i32]) {
    for &id in ids {
        m.on_token_committed(id);
    }
}

#[test]
fn opening_draft_charges_body_and_discards_rejected_suffix() {
    let m = mask(2);
    let drafts = [0, 1, 2, 3, 3, 3];
    let bits = m.spec_verify_bitmasks("", &drafts, 11).unwrap();
    assert_eq!(bits[5], Some(vec![1 << 4]));
    assert_eq!(m.counts(), (0, 0));
    commit(&m, &drafts[..4]);
    assert_eq!(m.counts(), (1, 1));
    assert!(m.is_unconstrained_for_next("", 1));
    assert!(!m.is_unconstrained_for_next("", 2));
    commit(&m, &[3]);
    assert_eq!(m.allowed_token_bitmask("", 11), Some(vec![1 << 4]));
}

#[test]
fn reentry_shares_remaining_budget_and_keeps_user_available() {
    let m = mask(3);
    commit(&m, &[8, 1, 2, 3, 4]);
    let draft = [5, 6, 0, 1, 2, 3, 3, 4, 5, 6, 0, 7, 2, 3];
    let bits = m.spec_verify_bitmasks("", &draft, 11).unwrap();
    assert_eq!(bits[7], Some(vec![1 << 4]));
    let recipient = bits[11].as_ref().unwrap()[0];
    assert_eq!(recipient & (1 << 1), 0);
    assert_ne!(recipient & (1 << 7), 0);
    commit(&m, &draft);
    assert_eq!(m.counts(), (3, 2));
    assert!(m.allowed_token_mask("", 11).is_none());
}

#[test]
fn split_recipient_cannot_replenish_exhausted_budget() {
    let m = mask(1);
    commit(&m, &[0, 1, 2, 3, 4, 5, 6, 0, 9, 10, 2]);
    assert_eq!(m.allowed_token_bitmask("", 11), Some(vec![1 << 4]));
    assert_eq!(m.counts(), (1, 2));
}

#[test]
fn usage_distinguishes_natural_close_and_exhaustion() {
    use crate::openai_types::Usage;
    let m = Arc::new(mask(2));
    commit(&m, &[0, 1, 2, 3, 4]);
    let usage =
        || serde_json::to_value(Usage::with_cache(3, 0, 15).with_budget(&Some(m.clone()))).unwrap();
    assert_eq!(
        usage()["completion_tokens_details"]["thinking_budget_hit"],
        false
    );
    commit(&m, &[5, 6, 0, 1, 2, 3, 4]);
    assert_eq!(
        usage()["completion_tokens_details"],
        serde_json::json!({
            "reasoning_tokens":2,"reasoning_segments":2,"thinking_budget":2,
            "thinking_budget_hit":true,"thinking_budget_enforced":true
        })
    );
}

#[test]
fn responses_usage_exposes_same_budget_details_as_chat() {
    use crate::openai_types::Usage;
    use crate::responses::ResponseUsage;
    let m = Arc::new(mask(2));
    commit(&m, &[0, 1, 2, 3, 4]);
    let counter = Some(m.clone());
    let chat = serde_json::to_value(Usage::with_cache(3, 0, 15).with_budget(&counter)).unwrap();
    let resp =
        serde_json::to_value(ResponseUsage::with_cache(3, 0, 15).with_budget(&counter)).unwrap();
    assert_eq!(
        resp["output_tokens_details"],
        chat["completion_tokens_details"]
    );
    assert_eq!(
        resp["output_tokens_details"],
        serde_json::json!({
            "reasoning_tokens":1,"reasoning_segments":1,"thinking_budget":2,
            "thinking_budget_hit":false,"thinking_budget_enforced":true
        })
    );
    commit(&m, &[5, 6, 0, 1, 2, 3, 4]);
    let hit =
        serde_json::to_value(ResponseUsage::with_cache(3, 0, 15).with_budget(&counter)).unwrap();
    assert_eq!(hit["output_tokens_details"], chat_details_exhausted(&m));
}

fn chat_details_exhausted(m: &Arc<GlimmerBudget>) -> serde_json::Value {
    use crate::openai_types::Usage;
    serde_json::to_value(Usage::with_cache(3, 0, 15).with_budget(&Some(m.clone()))).unwrap()
        ["completion_tokens_details"]
        .clone()
}

#[test]
fn responses_terminal_events_report_budget_details() {
    use crate::parsers::{OutputStreamParser, ParserFamily};
    use crate::responses::ResponsesStreamDriver;
    use onecat_engine::FinishReason;
    use serde_json::Value;
    let m = Arc::new(mask(2));
    commit(&m, &[0, 1, 2, 3, 4]);
    let expected = serde_json::json!({
        "reasoning_tokens":1,"reasoning_segments":1,"thinking_budget":2,
        "thinking_budget_hit":false,"thinking_budget_enforced":true
    });
    for (finish, event, status) in [
        (FinishReason::Stop, "response.completed", "completed"),
        (FinishReason::Length, "response.incomplete", "incomplete"),
    ] {
        let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
        let mut driver = ResponsesStreamDriver::new("resp".into(), "model".into(), 1, 3, parser);
        driver.budget = Some(m.clone());
        let events = driver.push_token("ok", Some(finish), 3, 5);
        assert_eq!(events.last().unwrap().0, event);
        let v: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
        assert_eq!(v["response"]["status"], status);
        assert_eq!(v["response"]["usage"]["output_tokens_details"], expected);
    }
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut plain = ResponsesStreamDriver::new("resp".into(), "model".into(), 1, 3, parser);
    let events = plain.push_token("ok", Some(FinishReason::Stop), 3, 5);
    let v: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    assert!(
        v["response"]["usage"]
            .get("output_tokens_details")
            .is_none()
    );
}
