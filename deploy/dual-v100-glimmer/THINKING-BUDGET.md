# Glimmer thinking budgets on dual V100

The budget covers **committed reasoning body tokens across one generated choice**.
A second Harmony message to self spends the remainder. The total output cap
still covers headers, reasoning, tools and the final answer.

## What failed

Glimmer can open reasoning with three IDs (` to`, `=self`, `<|message|>`).
Detecting that string at the next mask query misses body tokens accepted
alongside the header in a speculative round. A separate problem affected
re-entry. The old mask stayed closed after the first `<|eom|>`, while
the parser accepted a new `<|start|>assistant to=self<|message|>`.

The serving layer now follows the committed token pieces. It simulates each
draft on a copy, including the bonus position. At the limit it only admits
the end-of-message token inside a thought and masks the canonical self
recipient on the next header. User and tool recipients remain available.
A split spelling of self also has zero remaining body allowance. Where an
inner grammar is installed, the Glimmer wrapper uses single-step masking.
Unbudgeted requests and other families keep their previous paths.

## Reading the result

Final single-choice Chat Completions usage, including SSE with
`stream_options.include_usage=true`, exposes the following fields under
`usage.completion_tokens_details` for positive, supported Glimmer budgets.

| Field | Meaning |
|---|---|
| `thinking_budget` | Effective positive limit per choice |
| `reasoning_tokens` | Committed reasoning body IDs, excluding message headers and delimiters |
| `reasoning_segments` | Number of entries into reasoning |
| `thinking_budget_hit` | Reasoning reached the allowance, even if it would have stopped there naturally |
| `thinking_budget_enforced` | The budget mask was installed and the committed count stayed within the allowance |

Do not interpret absent fields as zero. Responses and Messages use the
shared mask but keep their wire schemas. Multiple choices have independent
allowances and retain the existing aggregate usage format.

## Hardware and results

Two Tesla V100-SXM2-16GB, NVLink, TP2, PP1, SM70, Muse-Glimmer-1.5-30B
NVFP4, INT8 KV, chunk 4096, concurrency 1, graphs disabled. All comparisons
used the same locally built SM70 library (SHA-256
`353f5e1c08f2328c7155e740000ff81ed815c7efc92dc0a8e1e9e4c72c7d49a8`).
The upstream comparison isolates the Rust change on that backend.
The deployment comparison includes the fork's existing runtime patches.

| Rust revisions | Context | Decode | 1 / 8 / 32 / 128 before | After | Biased 128 before → after | SSE 128 before → after |
|---|---:|---|---|---|---|---|
| dda0dd0ef4 → 8af0f2880c | 32768 | Dynamic K≤7 | 3 / 10 / 34 / 130 | 1 / 8 / 32 / 128 | 375 → 128 | 130 → 128 |
| 342e5f00bc → c1c71a2ec0 | 262144 | Dynamic K≤7 | 3 / 10 / 34 / 130 | 1 / 8 / 32 / 128 | 375 → 128 | 130 → 128 |
| Same fork pair | 262144 | Fixed K=7 | 3 / 10 / 34 / 130 | 1 / 8 / 32 / 128 | 375 → 128 | 130 → 128 |
| Same fork pair | 262144 | Native | 1 / 8 / 32 / 128 | 1 / 8 / 32 / 128 | 128 → 128 | 128 → 128 |

![128-token budget results](glimmer-budget.svg)

The biased probe is a protocol stress test. For the 128-token probe, the raw first
message marker was at index 2 and the first close moved from 133 to 131
(zero-based). Check the actual IDs in addition to usage. The probe ends at
the 384-token output limit and measures budget control only. A separate
natural-stop control, `What is 2 + 2? Return only the number.` with
budget 16384 and output cap 1024, returned `4` after 44 reasoning tokens.

| Four ordinary probes, median milliseconds | TTFT before / after | Decode before / after |
|---|---:|---:|
| Upstream dynamic | 18.0 / 17.9 | 1297.7 / 1309.2 |
| Fork dynamic | 17.8 / 20.2 | 1294.6 / 1353.8 |
| Fork fixed | 18.0 / 17.7 | 1281.0 / 1272.6 |
| Fork native | 16.9 / 17.0 | 4681.9 / 4704.0 |

Each row uses one request per budget and includes startup cache effects.
Different close positions change the answer trajectory. These are endpoint
samples, insufficient for a throughput claim or a fixed-K kernel timing.
No quality claim follows from the biased probes.

## Long requests

On the patched fork, two additional private math prompts used a 16384
thinking budget, 32768 output limit and xhigh template effort. One
stopped naturally after 5129 reasoning tokens (5684 total). The second
hit exactly 16384 (16399 total). Its first message marker, close and
next message marker were at indices 2, 16387 and 16392. Both returned
`finish_reason=stop`. These probes measured boundaries without grading
the answers. The first prompt had historically reported 23340 reasoning
tokens. Its original token trace is unavailable, so the biased probe
establishes a mechanism, not a reconstruction of that historical sequence.

## Reproduce

Build with `cargo build --manifest-path crates/Cargo.toml --release --locked -p onecat-cli`.
Set the model, draft, backend library and loopback port for the host.
Use the appropriate context from the table. For fixed K add
`--no-spec-dynamic`. For native omit the draft and set `--mtp-steps 0`.

```bash
onecat serve --host 127.0.0.1 --port "$PORT" --model "$MODEL_DIR" \
  --served-name muse-glimmer-1.5-30b --tp 2 --max-concurrency 1 \
  --max-context "$CONTEXT" --prefill-chunk 4096 --gpu-memory-util 0.96 \
  --kv-codec int8 --no-cudagraph --mtp-steps 7 --dflash2-dir "$DFLASH2_DIR" \
  --default-max-tokens 32768 \
  --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"high"}'
```

POST this JSON to `/v1/chat/completions` with the server's configured
authorization. Vary the budget as indicated. For the re-entry probe add
`"logit_bias":{"19669":16}` only after confirming the tokenizer maps
`=self` to 19669. For SSE omit logprobs and bias and add
`"stream":true,"stream_options":{"include_usage":true}`.

```json
{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role":"user","content":"Find the last three digits of 7^2026. Explain the modular arithmetic."}],
  "temperature": 0, "seed": 42, "max_tokens": 384, "thinking_budget": 128,
  "chat_template_kwargs": {"current_date":"2026-12-26"},
  "stream": false, "logprobs": true, "top_logprobs": 1
}
```

The [sanitized observations](glimmer-budget.tsv) include the raw marker
indices for non-streamed requests. No generated reasoning is included.
