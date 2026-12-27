# P12 · Correctness before throughput

2026-12-28 · Local experiments on two 16 GB V100 SXM2 GPUs. Production files and Trident scores were left untouched. Base `abe87228a7`, protocol `e5eb663a61`, verification `2a0d5483e4`. Release hashes start with `ffb174f8d9df` (base), `17d9a4a490c2` (first combined candidate), `f03eca22aacb` (final build with shared message serialization and truncated-header fix). SM70 backend `353f5e1c08f2` throughout.

## Evidence and scope

Read TRIDENT-1227-PAR.md, onecat-channels.md and onecat_channels.rs in the Trident diagnostics directory. Replayed archived inputs on loopback without executing any returned actions. Private prompts, outputs and judge material stay outside version control. Local evidence is in the ignored build/p12diag directory. The two original Quick-A initial scores were 84.7781 and 78.3122 with 49/60 each. Five categories have equal weight. One fewer success among three Agent tasks costs 6.6667 points, two additional reasoning successes add 1.7391 and one fewer coding success costs 1.5385. The recorded context and slot counts differed. Four historical controlled groups each passed 10/20 on four repeated tasks. No new full-paper accuracy estimate is implied.

### Public messages

The original CPU probe reproduced a collision with tools both enabled and disabled. Stripping a complete Harmony header lost the difference between progress followed by JSON and the same bytes in one user-directed message. The parser now emits an explicit phase event. Existing aggregate text remains available. Chat adds UTF-8 byte offsets in `message.content_phases` as pairs of offset and phase. A streaming `delta.phase` precedes the corresponding text. Responses emits separate message items with `commentary` and `final_answer` in both modes. Read item status and overall completion before accepting an action. Aggregate text can still contain progress. No scanning prose for JSON or turning it into tools.

Tests cover Unicode splits, literal inline text, reasoning, tools on/off and a cut reserved header previously leaked at length termination. Plain parsers emit no new phases. Existing consumers of the Rust enums need exhaustive match updates. Unknown destinations do not acquire their own public label. Arbitrary malformed generations, strict schema behavior across phases, tool/message interleaving and multi-turn persistence still need wider coverage. Other model families received CPU tests only.

### Greedy verification

TP2, INT8 KV, chunk 4096, 196608 context, concurrency 1, eight prefix slots, no graph, temperature 0, seed 42, high effort, thinking enabled, budget 16384, max 32768. Always freeze template kwargs. The local template defaults to xhigh when effort is omitted. Omitting high gave 575 tokens on both paths. Specifying high reproduced both archived token arrays exactly.

| Step 2 then step 3 | Step 3 IDs | ID at 175 | Drafted / accepted |
|---|---:|---:|---:|
| Base dynamic | 328 | 666 | 490 / 217 |
| Base plain | 403 | 26 | — |
| Base dynamic with top 5 logprobs | 403 | 26 | 606 / 262 |
| Candidate dynamic | 403 | 26 | 606 / 262 |
| Candidate fixed 4 and fixed 7 | 403 each | 26 | checked by full ID comparison |

The first 174 IDs matched. The full projection reported equal log probabilities of −1.1372718811 for IDs 26 and 666. The fast verifier bypassed the target's FP16 softcap and could pick a different winner. A monotone transform followed by rounding can create ties. Softcapped Glimmer verification now reuses project_exact_logits, including the vocabulary mask, before greedy selection. The three candidate modes matched plain decoding across all 403 IDs. Requesting logprobs itself changes the baseline path. We measured post-transform differences via log probabilities, without a raw pre-cap tensor dump. The change also bypasses QPN certification, so we cannot isolate its arithmetic contribution from rounding. No direct evidence of rejected KV writes. Existing partial-accept rollback and rejected-block tests passed.

### History and codec

For a 1051-token target, histories B and A+B both hit 272 tokens. The repeat hit 1040. Fresh 65536-context instances, top 5 logprobs enabled throughout, final build. FP16 could not start at 196608 (pre-load ceiling 119200), so both codecs used the same smaller context.

| KV | B | B repeat | A+B | A+B repeat |
|---|---:|---:|---:|---:|
| INT8 | 403 | 340 | 360 | 360 |
| FP16 | 359 | 359 | 359 | 359 |

FP16 IDs all matched, although log probabilities shifted. INT8 first differed at token 168 between histories (top-two gaps 0.0390625 and 0.046875), 204 for B replay and 198 for A+B replay despite equal lengths. An isolated diagnostic copy set allow_prefix_reuse_base to false in engine/mod.rs while keeping the allocation plan. At 196608 the cold target, B then target and subsequent A+B then target all had zero hits and identical 292 IDs matching archived cold output. This narrows the investigation to prefix-dependent computation and codec sensitivity. It does not establish cache corruption. Two simultaneous requests repeated twice at concurrency 2 produced four correct, distinct-by-request numeric answers with HTTP inflight reaching 2. This small check cannot establish general isolation or GPU batch size.

### Limits and long inputs

For a simple multiplication, budgets 8 and 32 with maximum 96 gave the correct answer and used exactly 8 and 32 reasoning tokens. At maximum 16 both truncated with empty text, including the budget-8 case. Budget 128 with maximum 96 consumed 93 reasoning tokens and returned no final answer. The total includes envelope tokens. A budget hit guarantees no minimum answer length. Responses with budget 32 and maximum 96 returned the same correct answer and separate reasoning and final items via JSON and SSE.

The archived repetitive 131247-token retrieval failed cold (57.38 s TTFT, 2288 input tokens/s) and warm (131232 hits, 23 ms TTFT) with 64/256 limits. A warm 512/768 run also failed, changing both limits. All ended on length. The enable_thinking=false trial still reported 253 reasoning tokens. The local template uses effort and does not gate self generation on that flag. This was not a valid no-reasoning control. No 256K rerun or quality claim.

## Portable regression

Use fresh dedicated loopback servers with identical request order. From the repository root, build and start one instance per mode. Set MODEL_DIR and DFLASH2_DIR to the two local weight directories. Keep the cache and device mapping identical. Do not run against a shared endpoint.

```bash
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
export LD_LIBRARY_PATH="$ONECAT_SM70_LIB_DIR:${LD_LIBRARY_PATH:-}"
cargo test --manifest-path crates/Cargo.toml --locked --workspace
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo build --manifest-path crates/Cargo.toml --release --locked -p onecat-cli --target-dir build/p12diag/target
CUDA_VISIBLE_DEVICES=0,1 ONECAT_VISION=0 ONECAT_GLIMMER_PREFIX_SLOTS=8 \
  build/p12diag/target/release/onecat serve --host 127.0.0.1 --port 18167 \
  --model "$MODEL_DIR" --dflash2-dir "$DFLASH2_DIR" --served-name muse-glimmer-1.5-30b \
  --tp 2 --mtp-steps 7 --max-context 196608 --max-concurrency 1 --prefill-chunk 4096 \
  --gpu-memory-util 0.96 --kv-codec int8 --no-cudagraph
```

In another terminal run the first command, restart the isolated server, then run the second command.

```bash
bash deploy/dual-v100-glimmer/test-greedy-parity.sh reference build/parity 18167
bash deploy/dual-v100-glimmer/test-greedy-parity.sh verify build/parity 18167
```

Ten synthetic math prompts, 160 generated IDs each. Base differed on prompt 6 at token 45 (top-two gap zero). Both candidate builds matched all 1600 IDs. The test measures reproducibility under truncation. It does not score math. Workspace tests passed 1392 with 22 ignored. Formatting and Clippy passed.

| Short-request median | Base | First candidate |
|---|---:|---:|
| TTFT ms | 31.11 | 31.14 |
| Computed prefill tokens/s | 710.60 | 710.06 |
| Decode tokens/s | 192.67 | 192.03 |
| Free MiB per card after startup | 309 | 309 |

Final build median decode was 191.90. Single short series, mixed prefix hits, no peak VRAM measurement. The separate 403-token candidate replay decoded at 182.87 tokens/s versus plain 80.75. Do not extrapolate to long prefill.

## Next decisions

1. P0 isolate INT8 history drift by comparing restored pages, scales, SWA state and first differing layer under equal chunk boundaries. Record raw verification candidates and rejected-page ownership. Keep the production baseline pending review.
2. P0 separate the repetitive retrieval failure from termination, prompt structure and cache shape. Hold maximum output fixed across budgets. Compare matched positions in varied text before a near-limit run.
3. P1 harden structured output and multi-turn phase replay, then expand isolation tests to cancellation, concurrent tools and another model family.
4. P2 measure long prefill, append, decode and peak VRAM on the accepted baseline. Revisit D128, NVFP4 unpack, concurrency and vision only after correctness gates.
