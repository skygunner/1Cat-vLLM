// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use crate::parsers::ParserFamily;

#[test]
fn harmony_preserves_public_message_boundaries_across_chunking() {
    let family = ParserFamily::MuseGlimmer;
    let raw = " to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>查…<|eom|><|start|>assistant to=user<|message|>{}<|eot|>";
    for tools in [false, true] {
        let parsed = crate::parsers::parse_complete(family, raw, false, true, tools);
        let body = crate::responses::build_responses_body(
            "id".into(),
            "m".into(),
            1,
            FinishReason::Stop,
            parsed,
            1,
            8,
        );
        let expected = serde_json::to_value(body).unwrap();
        assert_eq!(expected["output"][1]["phase"], "commentary");
        assert_eq!(expected["output"][2]["phase"], "final_answer");
        assert_eq!(expected["output"][2]["content"][0]["text"], "{}");
        for (at, _) in raw.char_indices() {
            let parser = OutputStreamParser::new(family, false, true, tools);
            let mut driver = ResponsesStreamDriver::new("id".into(), "m".into(), 1, 1, parser);
            driver.push_token(&raw[..at], None, 1, 1);
            driver.push_token(&raw[at..], None, 1, 2);
            let done = driver.push_token("", Some(FinishReason::Stop), 1, 8);
            let v: Value = serde_json::from_str(&done.last().unwrap().1).unwrap();
            let r = &v["response"];
            assert_eq!(r["output_text"], "查…{}");
            for i in 0..3 {
                for key in ["phase", "content", "type"] {
                    assert_eq!(
                        r["output"][i][key], expected["output"][i][key],
                        "split {at}"
                    );
                }
            }
        }
    }
}
