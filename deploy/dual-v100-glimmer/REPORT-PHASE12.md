# P12 · Correctness before throughput

2026-12-28 · Local experiments on two 16 GB V100 SXM2 GPUs. Production files and Trident scores were left untouched. Base `abe87228a7`, protocol `e5eb663a61`, verification `2a0d5483e4`. Release hashes start with `ffb174f8d9df` (base), `17d9a4a490c2` (first combined candidate), `f03eca22aacb` (final build with shared message serialization and truncated-header fix). SM70 backend `353f5e1c08f2` throughout.

The [paired-history checks](REPORT-PHASE12-VALIDATION.md) extend this
initial investigation through the verifier and page tables. The
[application report](REPORT-PHASE12-ACCEPTANCE.md) covers the later
Responses usage fix, the numerical candidates and the deployment decision.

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

## Priorities entering P0

1. P0 isolate INT8 history drift by comparing restored pages, scales, SWA state and first differing layer under equal chunk boundaries. Record raw verification candidates and rejected-page ownership. Keep the production baseline pending review.
2. P0 separate the repetitive retrieval failure from termination, prompt structure and cache shape. Hold maximum output fixed across budgets. Compare matched positions in varied text before a near-limit run.
3. P1 harden structured output and multi-turn phase replay, then expand isolation tests to cancellation, concurrent tools and another model family.
4. P2 measure long prefill, append, decode and peak VRAM on the accepted baseline. Revisit D128, NVFP4 unpack, concurrency and vision only after correctness gates.

## P0 follow-up on 2026-12-28

Pi-Bolt ran isolated probes on the same V100 pair and Codex reviewed the evidence. The source baseline was `c0c2e4f712`. All experiments used loopback endpoints. The model, production executable, deployed backend, scoring rules and official results were unchanged. Local diagnostic files are under ignored `build/p12diag/p0/`. The GPU probes synchronize and dump tensors. Their latency is unsuitable for benchmarking.

### Scheduler ownership

The CPU regression in `a118419a9a` starts a Muse-Glimmer sequence with 272 reused tokens and 14 new tokens. A seven-draft round needs a nineteenth page. Rejecting all drafts retains 287 tokens and returns that page. The next round completes the eighteenth page. After cancellation the next request reuses exactly 288 tokens. This tests scheduler accounting independently of device memory. Pi-Bolt ran the scheduler suite (200 passed), the MTP filter (41 passed, overlapping coverage), rustfmt and engine Clippy with warnings denied.

### Prefix provenance

Use the 64K INT8 setup above. Start each history on a fresh server. History B computes all 278 prompt rows together. In A+B, B reuses 208 tokens from A and computes the remaining 70. Both then submit the same target and hit 272 tokens, leaving 779 rows. The two 272-token prefixes therefore have different computation histories even when page counts agree.

On TP rank 0, compare the prefix by logical token and layer before the target writes its suffix. Each sampled KV row contains 128 K bytes, 128 V bytes and two FP32 scales. The first 208 rows match in all 52 layers. Layer 0 first differs at zero-based position 211. Five rows have different scale fields, seven bytes in total. On the target suffix the nine sampled Q, gate, K and V rows agree in layer 0. The first measured difference on those rows is the attention output. Layer 1 already has different newly written KV at every sampled suffix row. In each history all 39 sliding-window layer snapshots at length 272 match their own restored bytes. This rules out changes during those measured copies. It does not cover every rank, long ring wrap or every speculative write.

### Isolating the first difference

The five affected layer-0 positions are 211, 225, 257, 263 and 269. The INT8 codes themselves match. The maximum absolute dequantized difference is 0.000212. At the identical 779-row target suffix, layer-0 attention differs at eight of nine sampled rows, reaching 0.000488 in absolute value. This is an observed propagation path, not a bound on end-to-end error.

The local QKVG projection has 4352 output columns and a reduction dimension of 6656. These dimensions matter when selecting a kernel. The instrumented tiled HMMA launch logged 278 rows with a 64-row tile and one K partition, versus 70 rows with an 80-row tile and four K partitions. Splitting K changes the grouping of partial sums. In an isolated library we forced only the matching projection shape to one partition. The two histories then agreed across the entire layer-0 prefix on rank 0. Layer 1 still differed. Output lengths were 403 and 328, so the projection-only change did not restore parity. No production policy was changed.

At position 208 during the two prefills of B, both controls gave equal layer-0 Q, gate, K and V on rank 0. The measured layer-0 attention outputs still differed by up to 0.000122 in absolute value.

We then forced one K partition for every tiled HMMA launch with at least 41 rows in the isolated NVFP4 translation unit. Other kernels retained their normal dispatch. The first layer-1 byte difference in the 272-row prefix was in the K scale at position 208. The wider change also failed to restore parity.

| Diagnostic policy | Layer 0 prefix on rank 0 | Layer 1 prefix | First differing generated token (1-based) | Tokens B / A+B |
|---|---|---|---:|---:|
| Normal dispatch | Five K scales differ | Different | 168 | 403 / 360 |
| QKVG shape only, split-K 1 | Equal | Different | 175 | 403 / 328 |
| Wider tiled HMMA control, split-K 1 | Equal | Different | 168 | 403 / 408 |

An overlapping GPU startup failed for lack of memory and was excluded. The successful rerun used idle devices. Local handoffs are in `p0/kv.md`, `p0/pin.md` and `p0/allpin.md` under the diagnostic directory. Private inputs and diagnostic builds are excluded from Git.

### Retrieval at a fixed token position

Temperature 0, seed 42, maximum output 768, TP2, INT8 KV, concurrency 1, 192K total limit, chunk 4096, dynamic K up to 7 and graphs off. The repeated and varied long requests each tokenize to exactly 131247 tokens with the target at zero-based token index 65692. The answer check requires the exact requested value. No generated action was executed.

| Input | KV hit | Reasoning limit | Generated | Finish | Exact | TTFT |
|---|---:|---:|---:|---|---|---:|
| Repeated 32943 | 144 | 64 | 76 | stop | yes | 11.68 s |
| Repeated 65711 | 16528 | 64 | 768 | length | no | 19.45 s |
| Repeated 131247 | 0 | 64 | 379 | stop | no | 57.32 s |
| Same request, warm | 131232 | 64 | 413 | stop | no | 23.45 ms |
| Same input, warm | 131232 | 512 | 768 | length | no | 23.89 ms |
| Varied 131247 | 0 | 64 | 76 | stop | yes | 59.19 s |
| Repeated 131247, whole D128 | 0 | 64 | 657 | stop | no | 57.84 s |

The two warm budgets share 67 generated IDs before diverging. The 64-budget cold and warm generations diverge at token 23. The cold 128K cases show that total-output truncation alone cannot explain the retrieval failure. The smaller cases have different cache hit counts, so they cannot locate a sharp length threshold.

For the cold repeated input, library A (`14f61b20e0b2`) logged 832 P8 selections. Library B (`0ef22fe35722`) forced whole attention for all 858 eligible long global calls, including 26 that used generic scheduling in A. Eligibility requires causal INT8 GQA16, one local KV head, block size 16, no window, KV length at least 65536 and query rows 1792, 2304 or 4096. The final short chunk retains its normal dispatch. A and B diverged at generated token 124. Both failed exact retrieval. Cold prefill measured 2290 and 2269 tokens/s respectively in one instrumented run each. These observations do not justify disabling the production split policy or attributing the failure solely to model behavior.

### Remaining P0 checks

1. With the QKVG control active, compare logical position 208 during the 70-row and 278-row prefills of B. Verify Q and the full visible K/V range on both ranks before comparing pre-gate sliding-window attention and its reduction order. This short case is separate from long global D128 dispatch.
2. Vary repetition at fixed length and target position. Add a cold 65711-token control and compare FP16 KV where it fits. Keep exact retrieval and termination as separate measurements.

## P0 cold retrieval and attention controls

### Matched 65711-token retrieval

Pi-Bolt ran three fresh TP2 servers sequentially with the same diagnostic executable
(`f03eca22aacb90ad`) and normal-dispatch logging library A (`14f61b20e0b217e8`).
FP16 could not fit 98304 or 81920 tokens after model loading. All three successful
runs therefore used 67584, enough for the unchanged 65711-token input and 768-token
output limit. Each used temperature 0, seed 42, reasoning budget 64, chunk 4096,
dynamic DFlash2 up to 7, concurrency 1 and no graphs. Server tokenization put the
target at zero-based index 32924 in both texts. All three reported zero hits.

| KV and input | Exact | Finish | Generated | TTFT | Prefill tok/s | Decode tok/s | Minimum sampled free MiB per GPU |
|---|---|---|---:|---:|---:|---:|---:|
| FP16 repeated | No | length | 768 | 25.027 s | 2626 | 146 | 1177 |
| INT8 repeated | No | length | 768 | 25.030 s | 2625 | 152 | 277 |
| INT8 varied | Yes | stop | 76 | 25.811 s | 2546 | 93 | 277 |

The repeated FP16 and INT8 runs first differed at generated token 74. The INT8
run matched all 768 IDs of the earlier partially cached run (16528 hits), despite
different context limits. This failure can occur without reuse and with FP16.
The varied case changes text content as well as repetition. It does not isolate
a repetition threshold or distinguish model behavior from a shared engine issue.
These are single runs with different output lengths. Free memory includes engine
pool reservations, so the samples do not measure per-token codec storage costs.

Local reproduction uses `build/p12diag/p0/cold65/run65.sh` and the existing
private retrieval fixtures. See `summary-all.tsv`, `divergence.tsv` and each
tokenization summary in the same directory.

### Sliding-window attention at logical token 208

The earlier probe sampled Q **before** QK normalization and RoPE and the output
**after** sigmoid gating. To inspect the actual attention boundary, Pi-Bolt
instrumented the D128 CUDA launcher in a local copy. This experiment retains the
wider GEMM split-K control above. The new probe reproduced both previous target
ID sequences exactly with normal attention dispatch.

Compare B's row 208 with row 0 of its 70-row suffix after A. On **each** rank,
post-RoPE Q (16 × 128 FP16 elements) and all visible K, V and FP32 scales at
logical positions 0 through 208 were byte-identical. The two block tables mapped
the sequences to different physical pages. Compare by logical position.

| History | Query tiles | SWA partitions | Layer 0 pre-gate bytes differing from B, ranks 0 / 1 | Target length | First generated difference vs B |
|---|---:|---:|---:|---:|---:|
| B | 35 | 2 | 0 / 0 | 403 | — |
| A+B | 9 | 4 | 218 / 106 | 408 | 168 |
| A+B with matched SWA | 9 | 2 | 0 / 0 | 381 | 243 |

With 96 keys per tile the two partitions grouped visible keys as 192 + 17.
Four partitions grouped them as 96 + 96 + 17 with an empty fourth partition.
The maximum absolute pre-gate differences were 0.0004883 and 0.0009766.
Matching the partition count eliminated those differences across all 4096 bytes
per rank at this position. This identifies a source of rounding sensitivity
without establishing which result is closer to a high-precision reference.

The isolated control selected two partitions for all 39 sliding layers at KV
length 278 on both ranks. The layer-0 conclusion comes from direct tensor
comparison. The change in generated IDs cannot be attributed to that layer
alone. On rank 0 all 272 packed layer-0 rows matched, but 18 layer-1 rows
differed starting at 208. A later first difference does not establish higher
accuracy. No shape-specific control belongs in the production policy.

Local evidence under `build/p12diag/p0/swac/` includes the instrumented source,
build commands and per-device dumps. From that directory run
`node swac_cmp.js runB runAB` and `node swac_cmp.js runB runABctl`.

### Independent numerical reference

Pi-Bolt replayed the dumped inputs with CPU double precision using
`node build/p12diag/p0/ref208/oracle.js`. For each of the 16 heads per rank,
dequantize each stored INT8 vector with its own FP32 scale, compute the 209
dot products with the post-RoPE query, scale by `3.87 / sqrt(128)`, subtract
the maximum before softmax, then take the weighted sum of values.

| Rank | RMS error, 2 partitions | RMS error, 4 partitions | Max absolute error, either | Closer to reference, 2 / 4 / tie |
|---|---:|---:|---:|---:|
| 0 | 1.7554e-4 | 1.7562e-4 | 2.0822e-3 | 47 / 62 / 1939 |
| 1 | 2.6766e-4 | 2.6772e-4 | 3.6523e-3 | 28 / 25 / 1995 |

Neither grouping consistently wins element by element. This comparison holds
the already quantized inputs fixed. It cannot measure error introduced when
the original KV was quantized or predict task accuracy.

### Direct Push control

Keep the matched SWA control and disable the Direct Push mailbox only for the
70-row pass in an isolated Rust build. Both ranks logged `direct_push=false`
and `split_rows=true` for that pass. The 215- and 779-row passes retained the
mailbox. The same target still hit 272 tokens. Layer-0 pre-gate output at
position 208 still matched B on both devices.

| A+B policy, wider GEMM control active | Rank 0 layer-1 prefix rows differing from B | Target length | First differing token vs B (1-based) |
|---|---:|---:|---:|
| Natural SWA | 64 | 408 | 168 |
| Matched SWA | 18 | 381 | 243 |
| Matched SWA, Direct Push off for 70 rows | 61 | 370 | 223 |

The first layer-1 difference remains at row 208. Disabling the mailbox can
also change projection dispatch, so this does not identify a communication
error. Compare local output projections, their TP sum, post-attention
normalization, residual and MLP outputs at the same logical row before
changing either policy. The original probe source and executable were
restored. Local evidence is in `build/p12diag/p0/dp70/` and `build/p12diag/dp70ab.log`.

## P0 propagation through the first transformer block

### Comparing only valid rows

Pi-Bolt extended the isolated probe at source baseline `2a9e6f1c4a`. With
the wider GEMM and matched sliding-window controls above, the new probe
reproduced all 403 B and 381 A+B target IDs. Compare logical position 208 at
sample index 5 in B and index 0 in the suffix of B after A. K16 was off.
In B, rank 1 owns residual rows 139–277. Rank 0's residual at 208 is stale
and is excluded. A+B uses Direct Push and both ranks have the same residual.
The tiled projection writes a local result as well as the mailbox payload.

| Stage at position 208 | Differing FP16 elements before matching normalization |
|---|---:|
| Gated attention, ranks 0 / 1 | 0 / 0 |
| Local O projection before communication, ranks 0 / 1 | 0 / 0 |
| Residual after post-attention norm, owner | 1 (index 225) |
| Normalized MLP input, each rank | 2 (indices 225 and 889) |
| MLP intermediate, ranks 0 / 1 | 807 / 868 |
| Down projection, ranks 0 / 1 | 1114 / 1873 |
| Residual after MLP, owner | 379 |

The normalized input differed by at most 0.001953125. Within each run the
replicated input agreed across ranks. The first observed difference lies
inside the fused reduction and normalization step. The probe did not record
the raw TP sum separately. Counts refer to FP16 elements, not individual bytes.

### Aligning RMSNorm while retaining Direct Push

The 278-row sequence-parallel pass used 256 threads. The 70-row Direct Push
pass used 832, a different within-vector FMA order and multiplication by the
reciprocal width. A local control kept Direct Push and applied the 256-thread
loop, the sequence-parallel sum order and division by width on the 70-row
pass. Logs confirmed 208 launches (two norms × 52 layers × two GPUs).
These changes were tested together. Their individual contributions are unknown.

The valid layer-0 residuals, normalized MLP input, MLP intermediate and layer-1
Q at 208 then matched. All 272 packed prefix rows on rank 0 matched through
layers 0–3. The next sampled gated attention difference occurred at layer 3,
the first global layer. Layer 4 had 63 different KV rows starting at 208.
The target generated 393 tokens and diverged from B at token 168. Agreement
through more layers did not guarantee a longer matching generation.

Local evidence under `build/p12diag/p0/` includes `chain208/probe.patch`,
`chain208/compare.out` and `norm208/logs/source.diff`. The comparison script
counts two bytes per differing half, even when only one byte changed.

### Global attention and end-to-end replay

With those controls retained, the final intervention also matched the global
D128 partition count. Fresh B and A+B runs used the same diagnostic library.
On **each** GPU B naturally used two partitions in 39 sliding and 13 global
layers. For the 70-row suffix, logs confirmed 39 sliding selections changed
from four to two and 13 global selections from three to two. The preceding
normalization experiment already matched the sliding selections.

| Cumulative control | First differing packed layer on rank 0 | B / A+B target lengths | First differing target token (1-based) |
|---|---|---:|---:|
| Normal scheduling | 0 | 403 / 360 | 168 |
| Wider GEMM control | 1 | 403 / 408 | 168 |
| Add matched sliding attention | 1 | 403 / 381 | 243 |
| Add matched normalization | 4 | 403 / 393 | 168 |
| Add matched global attention | None | 403 / 403 | None |

Direct file comparison found all 52 rank-0 prefix dumps identical (272 rows
each, 3,734,016 bytes total). The 278-token request had 0 versus 208 hits
and produced identical 244-token generations. The 1051-token target hit 272
in both runs and produced identical 403-token generations. Both pairs stopped
normally. Token IDs and the full returned logprobs objects, including top-five
entries, matched within each pair. The target also matched the original
normal-dispatch B run. This checks the returned candidates, not every logit.

Local audit from `build/p12diag` after capturing the private fixtures:

```bash
set -eu
for n in 2 3; do
  cmp <(jq -c '.choices[0] | [.token_ids,.logprobs]' "global208b.$n") \
      <(jq -c '.choices[0] | [.token_ids,.logprobs]' "global208ab.$n")
done
cd p0/global208
files=(runB/kv_prefix_p272_*.bin)
test "${#files[@]}" -eq 52
for f in "${files[@]}"; do cmp "$f" "runAB/${f##*/}"; done
```

This is a sufficient set of controls for one pair of histories. It is not
a general scheduler policy. None of the shape guards or synchronous tensor
copies is part of the deployed engine. Timing these probes would include
device synchronization, tracing and file I/O.

### Can the GEMM control be limited to QKVG?

No for this replay. Pi-Bolt relinked the same normalization and attention
objects with the earlier QKVG-only GEMM object. Both fresh servers used the
new library. B still generated the original 403 IDs. At 208, gated attention
remained identical on both ranks, but the local O projection already differed
before TP communication (12 FP16 elements on rank 0 and 9 on rank 1).
Layer 1 had 59 different packed rows starting at 208. A+B generated 381
tokens with the first target difference at token 243. The narrower logger
records only the pinned dimensions. It does not directly report the unpinned
split count for every projection.

The Pi-Bolt parent process exited during the second run. Its driver completed
all three requests, wrote the response files and released the GPU pair. The
results were checked independently against the dumps, library load records
and request usage. From `build/p12diag/p0/narrow208/`, run
`node ../chain208/cmp.js runB runAB` for the activation comparison.

Future controls should vary O and Down projections separately and use other
prefix lengths before evaluating a general consistency policy. Benchmark
without probes and check task quality independently of token agreement.
