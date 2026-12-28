# P12 application and performance acceptance

The [paired-history report](REPORT-PHASE12-VALIDATION.md) covers projections,
normalization, D128 attention and the DFlash2 device traces. This report
separates the API, workload and performance checks from the traced runs.

## Decision at the end of the isolated trials

These trials left P10 in place. The [production rollout](#production-rollout)
below records the subsequent promotion. In the trial tables, “default”
refers to the original engine threshold of 1025 rows.

| Question | Finding | Disposition |
|---|---|---|
| Do the tested DFlash2 modes agree with plain decoding? | All 403 IDs and 41808 committed decode row hashes matched per mode | Keep the repaired verifier in the P12 branch |
| Does Responses report the committed reasoning budget? | 7/7 cases after the fix, 0/7 before | Keep the API fix |
| Does #2204 always help on TP2? | Four mixed passes cost about 50–56 ms each and one changed the values selected on page reuse | Test `ONECAT_PARTS_MIN=1537` on TP2 with the baseline library |
| Does the tile library make reuse deterministic? | 18/18 paired hits with 71–255 new rows matched, but one of six direct repeats changed IDs and TTFT rose 31.56% at 70 rows | Research only |
| Does the near-limit profile fit? | Three correct retrievals in one chain, minimum observed free VRAM 297 MiB per card | Keep the measured limit and report the narrow margin |

The starting executable is the isolated P12 build `f03eca22aacb90ad`.
The baseline library is `353f5e1c08f2`. The first screened alternative
is the grouped attention library `616bf845585c`. The latter also changes
tiled NVFP4 partitioning and push normalization. The whole-span alternative
`03a6df024e84` lost more time on the short 2048-key operator test and did
not improve the six-pair application result. It did not advance to the
performance comparison. All identifiers here are SHA-256 prefixes.

## A8 · Six unseen prefix lengths

Compare two fresh loopback servers with the same library. One receives
six B requests. The other receives A then the same B for each pair. A
generates one token. B requests up to 128 tokens at temperature 0, seed 42,
high effort, reasoning budget 64 and five top logprobs. The API can return
only one candidate at a forced end of reasoning. In that case it must be
`<|eom|>` at logprob zero. Compare the entire returned probability objects.

In a pilot, four A prompts branched before their last restorable SWA
checkpoint. Those misses cannot test deep reuse. Leave every B request
byte-identical and change only A's final list length and short suffix,
using the tokenizer before generation. For an A length divisible by 16,
the last replay boundary is A minus 16. All 18 verification requests hit
that boundary. The reference arm can also share a short template prefix
with an earlier B.

| Pair | A | B | Common prefix | B reference hit | B after A hit | B after A new |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 544 | 599 | 536 | 0 | 528 | 71 |
| 2 | 848 | 915 | 842 | 0 | 832 | 83 |
| 3 | 1152 | 1231 | 1146 | 48 | 1136 | 95 |
| 4 | 1456 | 1563 | 1446 | 48 | 1440 | 123 |
| 5 | 1744 | 1911 | 1736 | 48 | 1728 | 183 |
| 6 | 1952 | 2191 | 1946 | 48 | 1936 | 255 |

All three libraries matched emitted IDs on 5/6 pairs and full returned
probabilities on **0/6**. Pair 4 ended at 75 tokens versus a 128-token
length limit on the baseline and whole-span runs. Group hit 128 on both
arms but first disagreed at generated token 74. Pair 6 is beyond the bounded attention
change. Even excluding it leaves 0/5 probability matches. These are strict
numerical checks. They do not score task correctness.

All six reference requests compute more than 512 new prompt rows. The
cached suffix has at most 255. The original 278/70 pair kept both arms
below that boundary. The 512-row projection dispatch uses the number
of rows **per pass**. The two-part prefill path can put one request on
both sides of the boundary, as the control below demonstrates.

### Keep both passes at or below 512 rows

Reduce only the repeated word counts in the six pairs to 44, 56, 68, 96,
92 and 20. Freeze the new prompts before generation. Use the same suffix
lengths, model settings, order and two fresh servers per library. The
reference hits were again 0, 0, 48, 48, 48 and 48. Each verification run
hit the expected checkpoint.

| Pair | A | B | B after A hit / new | Baseline emitted lengths | Group emitted lengths |
|---|---:|---:|---:|---:|---:|
| 1 | 288 | 343 | 272 / 71 | 128 / 128 | 128 / 128 |
| 2 | 304 | 371 | 288 / 83 | 128 / 128 | 128 / 128 |
| 3 | 320 | 399 | 304 / 95 | 128 / 128 | 128 / 128 |
| 4 | 352 | 459 | 336 / 123 | 128 / 128 | 128 / 128 |
| 5 | 336 | 503 | 320 / 183 | 128 / 80 | 80 / 80 |
| 6 | 272 | 511 | 256 / 255 | 128 / 128 | 128 / 128 |

The baseline matched all returned probabilities on **0/6**. Group
matched **6/6**, including IDs and finish reasons. Shortening the prefix
also changes positions and attention lengths. This is evidence for a
limited range of shapes. The following experiment holds the prompts fixed.

### Isolate the fused SwiGLU rounding boundary

Replay pair 1 with the prefill probes. Add one more request after B in
each history to retrieve the first 592 rows for comparison. The additional
request hit 592 in both histories. Check that the two B outputs reproduce
the group runs without probes before inspecting the tensors.

In the first comparison tool, matching complete filenames from snapshots
of unequal length compared zero layers. Its two cross-length results were
discarded. The corrected tool matches by layer and attention kind, requires
52 unique layers and validates every file size before comparing rows.

- Across all 52 layers on rank 0, the packed 528-row prefix matched the
  first 528 rows of both later snapshots, 7248384 bytes per comparison.
  The two 592-row snapshots differed on 3264 rows, all in positions
  528–591 of layers 1–51. Each of the 39 saved SWA layers matched its
  corresponding restore within each arm.
- At positions 596–598 the layer 0 attention result, O projection and
  normalized hidden state agreed on both ranks. Compare residuals only
  on the owning rank. The first sampled difference was at the MLP
  intermediate, with maximum absolute error 0.0078125 on each rank.
- In `project_swiglu_mlp`, the 599-row pass stores FP16 Gate and Up
  before SiLU and multiplication. The 71-row tiled path applies SiLU
  and multiplication directly to FP32 accumulators after scaling, then
  rounds the product. Both choices are valid in isolation.

Change only the single-partition tiled NVFP4 epilogue in the research
library. Round each scaled operand to FP16 independently before computing
the activation in FP32. Only two PTX entries changed, for 64- and 80-row
tiles. The strict audit reported no failures. In this variant
(`1e29dbc28bfb`), the sampled MLP and all 52 sampled owner residuals
matched. All **8126976 bytes** of the two 592-row snapshots agreed.

On uninstrumented replay, the six reference B outputs retained the group
IDs. Pair 3 had different probabilities between libraries, starting at
the first token. The [two-part control](#how-two-part-prefill-changes-the-arithmetic)
below isolates the interaction.
Across histories within the new variant, the two arms matched IDs on
6/6 and probabilities on **5/6**. Pair 6 still differed at the first
probability entry. Its 2191 positions exceed the 2048 attention guard.
Agreement with a path that rounds earlier does not prove higher accuracy.

The local comparison commands use `build/p12diag/p0` as working directory.

```bash
node round/tools/cmp_kv.js map528
node round/tools/cmp_kv.js round
```

### How two-part prefill changes the arithmetic

Use the reference history of pair 3. In a second history insert a shorter
A with 576 tokens after the same two warmups. Both B requests have 1231
tokens, hit 48 and compute 1183. A hits 48 and computes 528. A and B
share 493 tokens, short of A's last restorable checkpoint at 560.
The original deep-hit assertion fails by design in this control. Keep
this sample separate from the six deep-hit pairs.

For the TP2 dimensions in this build, the cost model in
`blocks/parts.rs` selects a cut at 512 for 1183 rows. This gives a fused
512-row pass followed by an unfused 671-row pass. A runs as one unfused
pass. Setting the existing `ONECAT_PARTS_MIN=0` disables this staging.
Reuse the original group pair and run six fresh servers for the other
three configurations. All eight loads verified the library. The six new
loads also recorded the environment. All eight B responses had the same
128 generated IDs.

| SwiGLU | Two-part path | First probability difference across histories | B prompt time without / with A, ms |
|---|---|---|---:|
| Group | Default | Token 2 | 538.24 / 540.43 |
| Group | Disabled | None | 493.50 / 492.32 |
| Round | Default | None | 541.51 / 542.55 |
| Round | Disabled | None | 492.74 / 495.56 |

The three matching configurations also agreed with each other on every
probability. Changing the library only changed the first B probability
when staging was enabled. Disabling staging only changed that probability
with the original fused rounding. All warmup and A controls matched.
This explains the pair 3 reference change. The first token compares
arithmetic paths, while the second compares histories within one path.
The timings are single observations on diagnostic libraries. These
results do not justify disabling overlap for long prefill. See
`build/p12diag/splitcheck.analysis.txt` and `p0/splitcheck/cuts.txt`.

### Active windows and workspace capacity

With round fixed, **span** (`754f010bdc51`) extends the causal D128 INT8
rule to 4096 keys at GQA 16, block size 16, when the window is absent,
covers the span or is at least 2048. It anchors the groups of 192 keys
at logical key zero while still masking each row to its visible keys.
The six wide pairs now matched IDs and probabilities on **6/6**.

The direct operator exposed a separate limit. A full 2496-token call
needs 2496 × 16 × 520 × 13 = 269967360 bytes of partials. The 256 MiB
workspace fits 12 partitions. The full call falls back to one, while
the final 64 tokens alone fit all 13. The error against FP64 stayed
small even when the two shapes disagreed.

**Tile** (`43de5ff204af`) reuses that workspace for consecutive bands
of 128-row query tiles. It keeps the same partition borders and order.
The 2496 case uses two bands, the 4096 case three. These counts follow
from the launch code and workspace size. When even a single tile cannot
fit, the kernel still falls back to one partition.

Compare the tail of a full call with the same queries run separately.
Use the same K, V, scales and positions. Count differing FP16 elements
by raw bytes, including signed zero. The same test executable loaded
each library separately. The 4093 case exercises a partial final band
and an unaligned prefix of 4002.

| KV length | Tail | Span global | Span SWA 2048 | Tile global | Tile SWA 2048 |
|---:|---:|---:|---:|---:|---:|
| 2191 | 32 | 0 | 0 | 0 | 0 |
| 2496 | 64 | 60464 | 59273 | 0 | 0 |
| 4093 | 91 | 90231 | 82949 | 0 | 0 |
| 4096 | 96 | 96020 | 90292 | 0 | 0 |

The negative control failed exactly six checks. Tile passed all eight.
Across sampled full rows and every tail row the largest reported absolute
error against FP64 was 0.000372. Against the 4 KiB fallback the largest
difference was 0.000061. The tiny fallback does not promise equal bits.
The strict PTX audit of tile found 2715 kernels and zero local-memory
bytes. See `build/p12diag/p0/rawtile/logs/` for both outputs and loader
records.

As a separate application check, add 2048 to each short repetition count,
keeping all other request fields fixed. B lengths were 2391, 2419, 2447,
2507, 2551 and 2559. Hits after A were 2320, 2336, 2352, 2384, 2368
and 2304. Both libraries matched on all six pairs and across libraries.
Two-part prefill can reduce per-launch workspace requirements. The live
check alone does not exercise or prove the benefit of banding.

The first driver used a relative binary path and sent no requests.
The rerun used the absolute path. A secondary comparison script initially
mistook its sentinel for equal arrays (−1) for a mismatch. Correcting
the script and rechecking the saved JSON agreed with the independent
six-pair client. Inputs and outputs were unchanged.

### Repeating the identical prompt leaves a shorter suffix

On a fresh server per library, submit each short B body three times in
a row, omitting A. The updated executable served 36 HTTP 200 responses.
Each returned 128 IDs and stopped at the length limit. Each contained
127 top-five probability entries and one forced end-of-reasoning entry.
First hits were 0, 0, 48, 48, 48 and 48. Both repeats hit 336, 368, 384,
448, 496 and 496 respectively. Only 7, 3, 15, 11, 7 and 15 rows remained.

| Comparison | Baseline IDs | Baseline probabilities | Tile IDs | Tile probabilities |
|---|---:|---:|---:|---:|
| First pass vs first repeat | 6/6 | 0/6 | 5/6 | 0/6 |
| First repeat vs second repeat | 6/6 | 6/6 | 6/6 | 6/6 |

In all first-to-repeat comparisons the probabilities changed at token 1.
For tile pair 6 the first 73 IDs agreed. At token 74 the first pass
selected ID 146028 over 15240 by 0.21875 in log probability. Both warm
passes selected 15240. Their runner-up gap was 0.328125 and their margin
over 146028, now third, was 0.359375. This was a rank reversal without a
tie. Both runs used 64 reasoning tokens. The test compares generated
sequences, with no correctness score for a length-limited answer.

The 15-row call is below the changed tiled GEMM and push normalization
range. The D128 operator agreement alone cannot predict full-model
agreement. The `first_vs_shortref` column in the diagnostic output always
uses tile's original reference. Use `first_vs_warm1` and `warm1_vs_warm2`
for within-library comparisons in `build/p12diag/p0/warm/comparisons.tsv`.

#### Where the two passes first differ

Trace pair 6 on both ranks with diagnostic executables `b7055b521799`
and `b6150ed6c91c` and the same tile library `43de5ff204af`.
On a fresh process for each, replay the first five short prompts
three times each, then the sixth twice. The instrumented runs reproduced
each uninstrumented result, including all 128 IDs and probability objects.
The first pass hit 48 of 511 positions and computed 463. Its repeat hit
496 and computed 15. Compare the same logical positions in both runs.

For positions 0–495 the global page numbers stayed fixed. The sliding
window used different physical pages. Across both ranks and all 52 layers,
the packed rows still matched byte for byte at three points, after the
first prefill, before each warm layer wrote its suffix, and after warm
prefill. Each comparison covered 496 × 52 × 2 × 264 = **13618176 bytes**.
For the 15 recomputed positions, 1535 of 1560 packed rows differed
(137484 of 411840 bytes). Exclude unowned residual scratch on rank 0
from the 463-row pass. Rank 1 owned the 15 rows being compared.

The differences at layer 0 were already visible **before attention**.

| Layer 0 output | Changed FP16 elements, rank 0 / rank 1 | Elements per rank |
|---|---:|---:|
| Q | 45 / 67 | 30720 |
| Gate | 65 / 59 | 30720 |
| K | 1 / 6 | 1920 |
| V | 3 / 3 | 1920 |
| Attention | 334 / 798 | 30720 |

The first probe captured the residual before the layer's input norm.
A second probe also saved the normalized FP16 buffer immediately before
`project_qkvg`. At positions 496–510 each buffer contained 99840 finite
elements. The first and repeat passes on both ranks had identical bytes
(SHA-256 prefix `78bf87812a5133e4` for each of the four files). The Q
differences above reached 0.00390625 and 0.0078125 respectively.

This places the first measured difference inside the layer-0 projection
for these shapes, after input normalization and before the KV write.
It does not identify a particular instruction or show that projection
alone caused the later reversal at token 74. The second run matched all
17 earlier responses on IDs, probabilities and cache counts. Its 1044
matching captures include the input residual and the five outputs in
the table across all layers. Check locally with
`node build/p12diag/p0/normtail/cmp.js` and
`sha256sum build/p12diag/p0/normtail/trace/*L00_input.bin`.

The local check is `node build/p12diag/p0/warmtrace/analyze.js`.
The first checker misread the block tables. The corrected pass accepted
12 tables, 312 KV captures and the activation files from both ranks.
Match each rank and pass by its own recorded call number. The two ranks
can log in a different order. Both checkers used the original captures.
Timings from the instrumented runs are excluded.

### Reproduce the two six-pair checks

Run [test-prefix-parity.sh](test-prefix-parity.sh) against a fresh isolated
loopback server for each invocation. Use the same 64K TP2 profile, backend,
template and model weights in both arms. Restart between reference and
verify to clear the cache. Keep separate directories for each variant.

```bash
client=deploy/dual-v100-glimmer/test-prefix-parity.sh
dir=$(mktemp -d)
"$client" reference "$dir" 18185 wide
# Restart the isolated server before the next command.
"$client" verify "$dir" 18185 wide
```

Use `short` instead of `wide` on both commands for the smaller prompts.
The client checks the exact generated requests before verification and
reports one-based ID and logprob differences separately. It rejects bad
responses, missing candidates and insufficient cache reuse. A mismatch
returns nonzero after all six pairs. Expect a nonzero verify result on
the baseline for **both** profiles. This is a diagnostic outside CI.

### Reproduce the 48-hit case

Use the client in this checkout. The frozen client in the local archive
predates `samehit`. Use the same isolated 64K profile as above, the
updated executable `9ff69dcb63f1` and baseline library `353f5e1c08f2`.
For each setting use two fresh processes, a new directory and the same
server environment on both processes. For the first comparison set
`ONECAT_PARTS_MIN=1025` on the servers. For the second set
`ONECAT_PARTS_MIN=1537` on both servers before they start.

```bash
client=deploy/dual-v100-glimmer/test-prefix-parity.sh
dir=$(mktemp -d)
"$client" reference "$dir" 18184 samehit
# Restart the isolated server with the same environment.
"$client" verify "$dir" 18184 samehit
```

Reference sends B1, B2, B3. Verify sends B1, B2, A3, B3. Both warmups
must miss fully at 599 and 915 tokens. A3 must hit 48 of 576, and both
B3 calls must hit 48 of 1231. The client checks all B IDs, probability
objects and finish reasons, including the two warmups. The
[page trace](REPORT-PHASE12-VALIDATION.md#why-the-same-hit-count-can-give-different-probabilities)
explains how equal admission hits can hide a later change.

All four serial loads mapped the expected library. The live environment
agreed with the requested setting in each process. All four B3 responses
reached the 128-token limit.

| Minimum new rows | Reference | Verify | Matching B3 IDs | First probability difference |
|---|---|---|---:|---|
| Default 1025 | Pass | Exit 1 on pair 3 only | 128/128 | Token 2 |
| 1537 | Pass | Pass all three | 128/128 | None |

The nonzero result is the expected regression signal. Check the live
records under `build/p12diag/p0/samelean/live/`. Offline checks also
rejected altered requests, wrong cache counts, changed warmup IDs or
probabilities and malformed responses. Both older profiles still passed
their known-good replays and failed when the cache hits were removed.

Final review moved the saved B validation ahead of both requests in
its pair. With reference 3 missing, the first draft sent B1, B2 and A3.
The corrected client stopped that pair before A3. It also rejected a
missing reference hit count before A3. All 27 offline checks behaved
as expected, including exact replays of the four live arms above. The
last ordering change was checked offline in `build/p12diag/p0/checkref/`
and [on the final executable](#final-protocol-check).

## C · Fixed K and dynamic performance

Both tracks ran baseline then group, followed by group then baseline.
Each order used a fresh process per library. The tables show two-run
means. They do not estimate long-run variance. Each run checked the mapped
library. No tensor probes, forced attention splits or diagnostic model
executables were used. The built-in benchmark enables its own event timing.

### Track A

From the repository root, set the two weight directories, the packed
weight cache and `LIBDIR` to the library under test.

```bash
export CUDA_VISIBLE_DEVICES=0,1 ONECAT_VISION=0 ONECAT_GLIMMER_PREFIX_SLOTS=8
export ONECAT_SM70_LIB_DIR="$LIBDIR"
export LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
build/p12diag/target/release/onecat bench \
  --model "$MODEL_DIR" --dflash2-dir "$DFLASH2_DIR" \
  --tp 2 --mtp-steps 7 --max-context 65536 --max-concurrency 1 \
  --prefill-chunk 4096 --gpu-memory-util 0.96 --kv-codec int8 --no-cudagraph \
  --no-spec-dynamic --spec-gpu-timing --concurrency 1 --seed 42 \
  --prefill-lens 70,128,278,512,1024,2048,8192 --decode-steps 128 --prefix-mode cold
```

| Prompt | TTFT ms, base / group | Prefill tok/s, base / group | Change | ms/round, base / group |
|---:|---:|---:|---:|---:|
| 70 | 44.70 / 60.73 | 1566 / 1153 | −26.4% | 16.30 / 16.17 |
| 128 | 70.55 / 72.54 | 1814 / 1765 | −2.7% | 16.38 / 16.33 |
| 278 | 177.32 / 177.76 | 1568 / 1564 | −0.2% | 16.95 / 16.98 |
| 512 | 264.63 / 264.87 | 1935 / 1933 | −0.1% | 16.67 / 16.64 |
| 1024 | 407.65 / 414.81 | 2512 / 2469 | −1.7% | 17.55 / 17.58 |
| 2048 | 733.60 / 754.77 | 2792 / 2713 | −2.8% | 17.76 / 17.84 |
| 8192 | 2818.11 / 2842.76 | 2907 / 2882 | −0.9% | 17.98 / 18.04 |

The 70-row TTFT regression repeated in both orders. Baseline took 44.23
and 45.18 ms, group 60.38 and 61.08 ms. Average acceptance length was
5.29 in all four measurements. Fixed-width round times stayed within
1% in this sweep. This isolates the largest cost to prefill.

### Which change costs time?

Repeat Track A with `--prefill-lens 70,128,278 --decode-steps 16`.
Relink one translation unit at a time over the same baseline. Run the five
libraries in the order below and then in reverse, verifying the mapped
library each time. The ten short runs took 45.84 seconds altogether.

| Only change from baseline | TTFT at 70, ms | At 128, ms | At 278, ms |
|---|---:|---:|---:|
| None | 45.47 | 71.51 | 177.63 |
| Tiled NVFP4, one K partition | 60.65 | 72.57 | 177.79 |
| Push RMSNorm | 45.60 | 71.19 | 177.38 |
| D128 grouped attention | 45.20 | 70.23 | 177.29 |
| All three | 61.19 | 71.93 | 177.15 |

At 70 tokens, changing just the dense kernel added 15.18 ms compared
with 15.72 ms for all three. The individual runs for the dense change
took 60.55 and 60.75 ms. The baseline took 45.32 and 45.62 ms. Changing
only attention did not reproduce the slowdown. These measurements
identify the costly policy, without assigning the whole cost to a single
projection. The shorter decode length makes round-time comparisons with
the previous sweep inappropriate. The local object lists, commands,
hashes and timing records are in `build/p12diag/p0/onefactor/`.

### A cheaper change on the baseline library

The two-part control suggested testing the existing experimental
`ONECAT_PARTS_MIN` setting independently of all kernel changes.
The split candidates are bounded by one third and two thirds of the
rows. Starting at 3 × 512 + 1 = **1537** guarantees that each part
has at least 513 rows. This avoids a split that uses both SwiGLU
epilogues in one step. It also leaves some otherwise uniform steps
whole. The threshold applies to **new rows per step**, so a long
prompt can encounter it on the last chunk.

Use `9ff69dcb63f17878`, the baseline library, the same Track A setup,
16 decode steps and the nine cold lengths below. Compare the default
(1025), 1537, 1537 and default in that order. Start a new process for
each run and verify the loaded library and the variable in that process.
The cuts below are predictions from the TP2 cost model.

| New rows | Default cut | Mean TTFT ms, default / 1537 | Prefill tok/s, default / 1537 |
|---:|---|---:|---:|
| 1024 | Whole | 395.70 / 395.26 | 2588 / 2591 |
| 1025 | 384 + 641 | 472.20 / 418.12 | 2171 / 2452 |
| 1152 | 384 + 768 | 482.21 / 427.21 | 2389 / 2697 |
| 1183 | 512 + 671 | 536.61 / 484.50 | 2205 / 2442 |
| 1280 | 512 + 768 | 542.88 / 491.76 | 2358 / 2603 |
| 1408 | 640 + 768 | 527.92 / 531.79 | 2667 / 2648 |
| 1536 | 768 + 768 | 558.27 / 558.42 | 2751 / 2751 |
| 1537 | 768 + 769 | 607.47 / 608.10 | 2530 / 2528 |
| 2048 | 1024 + 1024 | 733.34 / 736.23 | 2793 / 2782 |

Across both orders the four mixed cuts saved 50.27–56.31 ms. At the other five
points the mean TTFT change was under 1%. Mean accepted lengths matched
at each point. Sixteen decode steps are too few to infer a decode gain.

Repeat the 1231-token same-hit experiment on the original executable to
match its baseline control. With 1537, both histories agreed on all 128
IDs and all returned probabilities. Both proposed 126 draft tokens and
accepted 110. Against default scheduling the IDs still agreed, but the
returned probabilities differed at token 1. The two warmups and A were
unchanged. See the [page comparison](REPORT-PHASE12-VALIDATION.md#why-the-same-hit-count-can-give-different-probabilities).

On the updated executable both frozen 896-budget tasks still passed.
For the 5219-token Chat input, the last step is 1123 rows after a
4096-row chunk. Reported TTFT fell from 1.875 to 1.817 seconds. The
1997-token Responses input stayed near 2778 prompt tokens/s. Each is
a single comparison against the earlier frozen run.

For an isolated reproduction with the production launcher, set
`ONECAT_PARTS_MIN=1025` explicitly on the control and `1537` on the
candidate. The model default remains 1025. The data do not establish
a TP4 or general GPU default. The raw table
and verification files are in `build/p12diag/p0/threshold/`.

### Track B

Dynamic DFlash2, the same 64K engine profile and one client. Time to first
token measures wall time to the first nonempty SSE reasoning or content
delta. All first deltas here were reasoning. Prefill divides actual new
tokens by engine prefill time. Decode is client-observed throughput after
the first delta. The two Rust prompts use the files and instructions in
[coding-phase2.sh](coding-phase2.sh) at the frozen source revision.

| Workload | Hit / new | TTFT ms, base / group | Prefill tok/s, base / group | Decode tok/s, base / group |
|---|---:|---:|---:|---:|
| First synthetic | 0 / 1938 | 738.9 / 755.5 | 2713 / 2652 | 255.9 / 265.5 |
| Append 1 | 1872 / 106 | 94.2 / 97.7 | 1529 / 1420 | 243.7 / 236.5 |
| Append 2 | 1872 / 174 | 119.1 / 122.9 | 1822 / 1748 | 229.3 / 223.8 |
| Rust state budget | 0 / 7054 | 2494.3 / 2508.8 | 2863 / 2847 | 165.7 / 177.6 |
| Rust ring layout | 32 / 2233 | 820.8 / 830.0 | 2806 / 2774 | 209.8 / 222.9 |

The intended first append actually missed completely in both orders.
The next two hit 1872 tokens in every run. The 106-token append lost
7.2% in prefill. All requests reached their timing caps, 128 synthetic
or 256 Rust tokens. No visible Rust solution was returned. The Rust
decode gains coincide with different draft acceptance and do not establish
faster verification or better answers.

Sampling every two seconds across both tracks found a minimum of 279 MiB
free per V100, 33022332 KiB available host memory and up to 9538800 KiB
of swap in use. Host quantities include unrelated processes. Sampling
can miss brief peaks. Local commands, SSE responses, maps
and TSVs are under `build/p12diag/p0/perf2/`.

## C · Protocol, budget accounting and fixed tasks

The Responses handler retained the token mask and discarded its shared
reasoning counter. Chat reported the same counter. Commit `f5be0ea12b`
keeps both and serializes the existing committed counts in
`usage.output_tokens_details` on Responses JSON and terminal SSE events.
The fields are `reasoning_tokens`, `reasoning_segments`, `thinking_budget`,
`thinking_budget_hit` and `thinking_budget_enforced`. Clients should
treat absence as unknown. Old stored responses deserialize without the
optional field. Chat keeps `usage.completion_tokens_details`.

Freeze the 14-case workload (SHA-256 prefix `55ca7f348615efb8`) and run
each build on a fresh loopback server with the 64K profile, temperature 0,
seed 42, high effort and dynamic K up to 7. Check arithmetic, retrieval,
Rust debugging, Unicode, tool arguments, multi-turn answers and deliberate
truncation. Protocol checks include SSE assembly, phase boundaries, status,
reserved labels and leakage. Report the new usage requirement separately.
The two expected incomplete responses do not count as correct answers.

| Executable / library | Protocol | Exact answers or actions | Expected truncations | Chat counts | Responses counts |
|---|---:|---:|---:|---:|---:|
| Original / baseline | 14/14 | 12/12 | 2/2 | 7/7 | 0/7 |
| `9ff69dcb63f17878` / baseline | 14/14 | 12/12 | 2/2 | 7/7 | 7/7 |
| `9ff69dcb63f17878` / group | 14/14 | 12/12 | 2/2 | 7/7 | 7/7 |

On the baseline library, after excluding the new field, all 14 normalized
responses matched the original, including visible text, reasoning, tools,
phases, counts and termination. Group changed reasoning in both Rust and
both Unicode cases. Final answers and actions still passed. These small
tests cannot establish a benchmark accuracy change.

### Two clients and request isolation

Use the updated executable and baseline library with the 64K settings
and `--max-concurrency 2`. A separate cold fixed-K=7 benchmark with
`--concurrency 2 --prefill-lens 128 --decode-steps 48` reported
`active_batch_hist={spec:{2:10},reg:{}}`. All ten speculative rounds
had two active sequences.

For HTTP, use dynamic K and freeze the two different retrieval answers
from cases 03 and 04. On one fresh server submit A, B, A, B serially.
On another submit A and B together, then both together in reverse order.
Each input was 490 tokens with zero hits on first use and 480 on repeat.
Each generated 271 tokens, including 256 reasoning tokens.

| Schedule | Cold pair, ms | Warm pair, ms | Sequence rounds | Batch rounds | Peak running |
|---|---:|---:|---:|---:|---:|
| Serial | 1677.87 | 1176.39 | 140 | 140 | 1 |
| Concurrent | 1210.08 | 723.50 | 140 | 70 | 2 |

The times cover both requests. Serial times sum their individual
client durations. A concurrent request could briefly wait, but each
pair then ran 70 sequence rounds in 35 speculative batches. The scheduler
reported two running requests in 31 samples. Counting open HTTP requests
alone would not establish batching. All eight responses passed the frozen
answer and protocol checks, including the reversed warm pair. This tests
two short retrieval requests, without qualifying concurrency 2 for the
256K profile. See `build/p12diag/p0/isolate/`.

### Reasoning limit versus total output

Send “Compute 37 * 43 - 19. Reply with only the final integer.” to
`/v1/responses`, once per mode and setting, using the new executable
and the baseline library. JSON and SSE agreed for all three settings.

| Thinking limit | Max output | Reasoning used | Total generated | Budget hit | Final response |
|---:|---:|---:|---:|---|---|
| 8 | 96 | 8 | 20 | Yes | 1572, completed |
| 32 | 96 | 32 | 44 | Yes | 1572, completed |
| 128 | 16 | 13 | 16 | No | Empty, incomplete, max_output_tokens |

An enforced thinking limit can leave enough room for the answer.
The total output limit counts reasoning and control tokens too. It can
end generation before reasoning reaches its limit. Even when the reasoning
limit is hit, the remaining room may be insufficient. In both 8/16 cases
in the frozen workload the status was incomplete. Checking only JSON
syntax or only the thinking counter misses these cases.

The service crate passed 439 tests. Reproduce the service checks with
the normal SM70 build available in the environment.

```bash
cargo test --manifest-path crates/Cargo.toml --locked -p onecat-serve --lib
cargo clippy --manifest-path crates/Cargo.toml --locked -p onecat-serve --all-targets -- -D warnings
```

Local fixtures, saved protocol checks, normalization comparisons and
short-budget captures are in `build/p12diag/p0/{capi,usage,fc2}/`.

### Strict JSON can contain a wrong answer

Freeze two separate tasks based on real sources in `crates/onecat-plan`
at `50011b124e`. Supply only the implementation before the test module.
Use strict integer fields with no answer constants in the schema. Do not
run generated code. Keep the original 512-token scores. For a second run
on the baseline library, check that deleting `thinking_token_budget` from
each pair of request objects makes them identical. Use 896 in the second
run, keeping total output at 1024, seed 42, high effort and temperature 0.
Use the same order on fresh servers. Each request missed the cache fully.

- Chat, 5219 input tokens. Calculate prefix state slots and bytes for
  4 MiB slots with 2048 MiB free, a 2016 MiB KV reserve, batch limit 32,
  prefix caching enabled and ratio 0.5. The reserve leaves 32 MiB, so
  the expected result is 8 slots and 33554432 bytes.
- Responses, 1997 input tokens. Calculate the tail and ring counts for
  window 2049, chunk 4096 and block size 16. Use one INT8 KV head of
  dimension 128 for bytes per visit. The result is 130 tail blocks,
  386 ring blocks and 4224 bytes per block, including scales.

| Library | Limit | Chat reasoning / output | Chat slots / bytes | Responses reasoning / output | Exact |
|---|---:|---:|---:|---:|---:|
| Baseline | 512 | 512 / 534 | 0 / 0 | 512 / 536 | 1/2 |
| Group | 512 | 512 / 534 | 0 / 0 | 512 / 536 | 1/2 |
| Baseline | 896 | 896 / 920 | 8 / 33554432 | 518 / 542 | 2/2 |

All six responses were valid and complete. Both modes kept thinking
out of the final JSON. Chat inference time on the baseline increased
from 8.517 to 13.405 seconds. The visible calculation changed even
though the format checks stayed green. The other calculation needed
only six extra reasoning tokens before ending naturally. The two tasks
use different APIs and do not compare the APIs against one another.
This intervention cannot explain all historical score variation or
establish an optimal default budget. The frozen sources, strict scoring
and timings are in `build/p12diag/p0/{realcode,reason}/`.

### Final application screen of tile

Use the same Responses-fix executable `9ff69dcb63f17878` with both
libraries. The driver finished even though its parent exited. An
independent checker verified the intended library in all 12 processes,
read the response files and recomputed the means from the benchmark
output. The extra model and weight map files for the parity runs were
empty. They provide no independent verification of the weight mappings.

- The original 278-token B and 1051-token target matched across histories
  on every ID and returned probability, with 237 and 360 generated tokens
  respectively. B hit 0 or 208. Both targets hit 272. Each first differed
  from its original baseline B-history IDs at generated token 168.
- All six short and all six wide pairs matched on the updated binary.
  The six longer held-out pairs above used the starting P12 executable.
  These are 18 different input pairs, with 71–255 newly computed rows.
- The 14 HTTP checks passed again, including 12 exact answers, two expected
  truncations and 14 budget detail checks. Both code results at a budget
  of 896 matched exactly. Reasoning usage was 896 and 518 tokens.

Repeat the fixed K=7 screen with 16 decode steps in baseline, tile, tile,
baseline order. Use cold prompts. Values below are TTFT in milliseconds.

| Prompt | Baseline runs | Tile runs | Baseline mean | Tile mean | Change |
|---:|---:|---:|---:|---:|---:|
| 70 | 46.04, 46.55 | 60.45, 61.36 | 46.295 | 60.905 | +31.56% |
| 128 | 70.99, 72.10 | 72.36, 72.60 | 71.545 | 72.480 | +1.31% |
| 278 | 178.40, 174.85 | 177.96, 177.80 | 176.625 | 177.880 | +0.71% |

Tile still brings the single-partition dense cost identified above.
The 70-row regression repeated in both orders and exceeded the 5%
investigation threshold. **Keep the baseline library.** Agreement on
these pairs gives no evidence that the cost buys better task accuracy.
See `build/p12diag/p0/qual/run.log` and `p0/qualcheck/audit.txt`.

## C · Long-context check on the selected build

The group library failed the cross-boundary and short-performance gates.
Use `9ff69dcb63f17878` with the baseline GPU library for the one long
acceptance run. Verify the mapped library in the serving process.
Use [phase2-prefill.sh](profiles/phase2-prefill.sh) with argument `256`
on an isolated loopback port. This sets a **262144 total** token limit,
TP2, eight prefix slots, dynamic K up to 7, one client, INT8 KV, a 4096
prefill chunk, 0.96 utilization and no CUDA graph.

Freeze one randomly selected six-digit value before sending any request.
Place it once among a deterministic sequence of varied words (24-word
vocabulary, xorshift32 seed `0x5eed2561`). Obtain the code by exact final
text with no reasoning extraction or whitespace repair. A contains the
first 49000 words, the value, 147428 words and a retrieval question. B
appends another 65266 words and repeats the question. Check the templated
inputs with the server tokenizer. The value begins at index 49153 in
both, with a common prefix of 196605 tokens. The final request repeats B
byte for byte. Request SHA-256 prefixes were `cd2b07929a2d8e27` for A and
`9402b65b754db37c` for B. Use a fresh server, then A, B, B without restart.

Use temperature 0, seed 42, high effort, 64 reasoning tokens, a 256-token
total output limit, token IDs on and logprobs off. Each request returned
HTTP 200 with stop, the exact answer and 76 generated IDs, including 64
reasoning tokens. B and its replay matched on **all 76 IDs**.

| Request | Prompt | Hit | Newly computed | Server TTFT | Prefill tok/s | Decode tok/s | Accepted / drafted |
|---|---:|---:|---:|---:|---:|---:|---:|
| A cold | 196608 | 0 | 196608 | 100.053 s | 1965.1 | 72.94 | 21 / 131 |
| B append | 261888 | 196592 | 65296 | 48.002 s | 1360.3 | 73.38 | 24 / 137 |
| B repeat | 261888 | 261872 | 16 | 28.74 ms | 601.3 | 70.22 | 20 / 118 |

TTFT includes queue time. Prefill uses only newly computed tokens. Decode
uses 75 tokens after the first. A 16-token replay is dominated by fixed
costs. The append missed the earlier target of 1600 tok/s. This run does
not measure cold 256K throughput, sustained decode, or the failure rate
on unrelated prompts. It checks one near-limit chain with a full output
reservation. No long run was spent on a rejected library.

Across 147 samples about one second apart, each V100 reached 15848 MiB
used and 297 MiB free. Peak sampled temperatures were 61 and 59 °C. The
host had at least 31652924 KiB available and at most 8095040 KiB of swap
in use. These are observations with other processes on the host.

The local `build/p12diag/p0/limit256/` directory contains the frozen
generator, inputs, tokenizer checks and run records. To verify the saved
inputs and review the output without loading weights, run the following
from that directory.

```bash
sha256sum -c checksums.sha256
cat run/tokenize-check.json run/summary.tsv run/samples-summary.json
```

## Local reproduction package

The ignored file `build/p12diag/p0/repro/p12-repro.tar.gz` has SHA-256
`db1063d0bbfda99df809b2357852d1f8d240327ce3d16e6446356532681b1b02`.
Use the `repro` copy. The earlier `kit` archive omitted dependencies.
This package is local to the test machine. A clean checkout includes
the [parity client](test-prefix-parity.sh) and these reports.

The archive contains four independent patches for `4016850343`, the
client, a generator for the two code tasks at both budgets, the raw
FP16 comparison test, instructions and checksums. Each patch contains
all three source files needed for that variant. Apply one per isolated
checkout. For the operator check, use the built library directories
from the span and tile checkouts as `build/p12diag/p0/span/lib` and
`build/p12diag/p0/tile/lib` in the commands. The release test reproduced
the six expected failures on span and passed eight cases on tile.

No binaries, weights, private request history, captured outputs or
device dumps are distributed. The patches describe the isolated
experiments. They have no effect on the normal build.

## Verification environment

On the source at `f5be0ea12b`, formatting and workspace Clippy passed.
The workspace test run with CUDA devices hidden initially failed one ABI
check. The loader saw `/dev/accel/accel0` and tried the Gaudi2 backend.
The device here is bound to `intel_vpu`. Selecting the tested SM70 library
explicitly, still with CUDA hidden, gave **1396 passed, 0 failed, 22 ignored**
including the ABI check. No loader code changed. Use the standard CUDA
runtime library path and run from the repository root.

```bash
export CUDA_VISIBLE_DEVICES='' ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
export LD_LIBRARY_PATH="$ONECAT_SM70_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ONECAT_BACKEND_LIB="$ONECAT_SM70_LIB_DIR/lib1cat_sm70.so"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace --locked --no-fail-fast
```

These tests cover the Rust workspace. GPU results above came from
separate runs with the two V100s visible.

### Final protocol check

Commit `e5eb663a61` had taken `openai.rs` from 799 to 804 lines. In
`d9269ab54e` the shared JSON finalizer clears stale phase offsets when
it strips a fence or surrounding whitespace from validated non-strict
JSON. This removes duplicate Chat and Responses logic and brings
`openai.rs` back to 800 lines. The numeric precision test failed without
the clear and passed with it. Unchanged and malformed inputs retained
their phases. No limit or allowlist changed.

The final workspace run repeated **1396 passed, 0 failed, 22 ignored**.
The strict hygiene gate, format, Clippy, ShellCheck and ELF checks passed.
The baseline PTX audit found 2715 kernels, zero failures and 0 B of local
memory. Under `build/p12diag/p0/`, use `phaseclean/hygiene.log` for the
final gate and `finalgate/ptx.log` for the unchanged baseline library.

After correcting the repository path in the launch script, executable
`7911e62ffcc365be` with library `353f5e1c08f2` matched all 14 normalized
results from `9ff69dcb63f17878`, including 14 budget checks, 12 exact
answers or actions and two expected truncations. Four fresh servers
reproduced the [48-hit check](#reproduce-the-48-hit-case) with the final
client. Probabilities differed at token 2 by default and matched at 1537.
See `build/p12diag/p0/phasehttp/` for these short reruns. The long-context
numbers above remain measurements of `9ff69dcb63f17878`.

## Production rollout

On 2026-12-28 the dual-V100 deployment adopted the P12 executable with
the original SM70 backend. The release uses the Rust and CUDA source
at `d9269ab54e`. The launcher now exports `ONECAT_PARTS_MIN=1537` for
the shared 128K, 192K and 256K profiles. The 256K profile remains the
default. The experimental projection, normalization and attention
libraries stay outside the release.

| Artifact | SHA-256 |
|---|---|
| Installed executable | `7911e62ffcc365beefdc6ebfecd424259106f055e82cc9102864313049f143d8` |
| Unchanged SM70 library | `353f5e1c08f2328c7155e740000ff81ed815c7efc92dc0a8e1e9e4c72c7d49a8` |
| Previous P10 executable | `ffb174f8d9df460bc16b10fb10f3c5756a23a704df3dab9637dd57f18360a827` |

Run `bash deploy/dual-v100-glimmer/test-config.sh` from the repository
root. The default assertion failed at 256K before the profile edit.
After the change, all nine profile checks passed, including child-process
visibility of the new setting and explicit overrides of 1025 and 0.

The live check used the production launcher without a profile argument,
an isolated log directory and authenticated loopback HTTP. The running
process loaded the two release artifacts above and exported 1537.
Its command line selected TP2, INT8 KV, 262144 total tokens, 4096-row
chunks, dynamic DFlash2 up to K=7 and no CUDA graph. The Responses
request for 17 + 25 returned `42` with status `completed`. It reported
129 reasoning tokens out of 140 output tokens and a budget of 8192.

Two fresh 256K launches received the [48-hit case](#reproduce-the-48-hit-case).
Each request used the same synthetic JSON body in both histories, apart
from the extra A3 in the second history. The launcher used its defaults
for both. Both B3 requests computed 1183 rows. The 1537 threshold kept
that step whole.

| B request | Input tokens | Cache hits in both histories | Matching IDs | Matching full logprob records |
|---|---:|---:|---:|---:|
| B1 | 599 | 0 | 128/128 | 128/128 |
| B2 | 915 | 0 | 128/128 | 128/128 |
| B3 | 1231 | 48 | 128/128 | 128/128 |

All three pairs finished at the length cap. The earlier 64K run also
produced the same IDs, but its top-logprob records differed even on
cold B1. Those runs differed in launch settings. Use the matched 256K
pair to assess the effect of inserting A3. This check exercises a short
replay under the 256K configuration. The long-input results above still
refer to the earlier build. Local evidence lives under
`build/p12diag/p0/{p12smoke,p12sameprod}/`. The test servers exited and
the private `config.env` was unchanged.

### Rollback

For the earlier overlap policy alone, restart with
`ONECAT_PARTS_MIN=1025`. To restore P10 on the test host, drain and stop
the service, then verify the local snapshot with
`(cd build/p12-release/rollback-ffb174f8d9df && sha256sum -c SHA256SUMS)`.
Restore its `onecat` to `crates/target/release/onecat` by staging a copy
in the same directory and renaming it into place. Use the 1025 override
at startup. The backend is identical. The snapshot includes the original
shared profile for comparison. The `deploy.sh rollback` command selects
the older Phase 1 profile and leaves the executable in place.
