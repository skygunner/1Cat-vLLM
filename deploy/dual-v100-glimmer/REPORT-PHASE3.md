# Phase 3 · dual V100 Glimmer

## Production baseline

The P10 engine is based on `22eef0df7d` on
`dual-v100-glimmer`. It adds the edited-suffix SWA fix to `19d70000fd`
and uses the same CUDA library. The operator approved promotion after
the P10 experiments below. See P11-0 for restoration and verification.
The installed CLI reads ONECAT_API_KEY and accepts --default-thinking-budget.
Its SHA-256 is
`f6aa4450380fbd7cda335b049dcc99a6e0cc644747c3e38fddecd8d8fcdeb145`.
Use the shared generation defaults documented in [README.md](README.md#generation-defaults).
The P11-0 archive predates this CLI change. Its executables require a
loopback-only profile with no configured key or a rebuild before use
with the authenticated launcher.

The build retains upstream #2203, the budget repair and the 256K profile.
It adds #2204 at 622d2925be with Gate-Up and Down reuse through 9228055d26.
The D128 kernel matches 9719dc7d9d, including the P4 Q4096 split, P6
softmax correction and P8 Q1792/2304 paths. Upstream Q512 sliding-window
speed thresholds remain intact. P9 experimental kernels are excluded.

Before P10, targeted verification passed 13 Rust parts tests, test_row_copies,
test_gemm_moe_norm, test_prefill_d128 and 17 longkv cases. Formatting,
hygiene, ELF and strict PTX checks passed (2715 kernels). A 4470-token
Nsight Systems run of this binary pair showed 52 launches each at grid X
224 and 288 per GPU, confirming both parts. After installation the same
request returned 73921 twice, with 0 then 4464 cached tokens. There were
34525 usable blocks and 293 MiB free per GPU after startup.
A cold 69578-token production check returned 62583 with zero cache hits
and 27.737 s prefill. This crosses the 64K threshold. The 128K threshold
was covered by operator tests only in this deployment.

To recover the historical pre-#2204 runtime, stop the service and restore both files
from the verified local production-19d70000fd/rollback archive. The source
snapshot is rollback/glimmer-before-2204. The profile rollback command
alone changes settings only.

## Historical baseline before #2204

Commit `bf23b5b471` merges upstream `1d2d3ab242` with `f814316656`.
The runtime includes upstream #2203 and the five budget files from #2236.
Use the [deployment guide](README.md) with matching binaries. The profile
remains `phase2-prefill-256k`. The profile rollback command selects the
Phase 1 settings. To revert the runtime, use the executable and SM70 library
together from the Phase 2 build at `4a2ca8eacb`.

On two 16 GiB V100 SXM2 cards at 250 W, TP2, INT8 KV, dynamic DFlash-2 up
to 7, chunk 4096, utilization 0.96, concurrency 1, vision and graphs off,
strict startup gave 34,525 usable blocks of 16 tokens, 8 prefix slots and
a per-request limit of 266,240. Free memory sampled after the short checks
was 331 MiB on each card. See Phase 2 for the historical full-input run.

## Short service checks

Start with an empty prefix cache for each round. Use chat completions with
temperature 0, thinking disabled and a 96-token output limit. Warm up once,
then ask for an early five-digit code after 8,160 repeated filler words.
Append 55 and 250 tokens independently to that first prompt. Repeat the cold
case with a different code and filler. Check the answer, stop reason,
prompt length and cache hits before comparing server-reported prefill time.

| Case | Input | Cached | New | Round 1 ms | Round 2 ms |
|---|---:|---:|---:|---:|---:|
| Cold A | 8339 | 144 | 8195 | 2803.09 | 2816.84 |
| Append 55 | 8394 | 8336 | 58 | 37.30 | 37.52 |
| Append 250 | 8589 | 8336 | 253 | 153.62 | 152.97 |
| Cold B | 8339 | 144 | 8195 | 2829.08 | 2841.20 |

Both five-request rounds passed. The 144 cached tokens come from the common
chat template. Page boundaries account for the three extra tokens recomputed
on each append. Targeted budget tests passed (9/9), as did both ABI checks
and the strict SM70 audit (2,713 kernels, zero failures, 0 B max local memory).
For CPU-only ABI checks set `ONECAT_BACKEND_LIB` to the absolute SM70 library
path when GPU detection is unavailable.

## Separate experiments

On #2204 at `1844d3c26b`, splitting a full chunk into 1792 and 2304 rows
doubled both MLP unpack counts. A 384 MiB workspace at `ab9076f821` removed
both duplicates but left only 165 MiB free per card. With a 256 MiB workspace,
`ff09e2556c` keeps Gate-Up across both parts and unpacks Down into the
activation buffer after SiLU. Per GPU, the full chunk required 52 Gate-Up
and 104 Down unpacks. Free memory stayed at 293 MiB. The five-request check
passed and the two cold prompts averaged 2789.69 ms. These builds remain
outside the production branch.

For causal global attention on `f814316656`, a gated FP16 microbenchmark
used D128, INT8 KV, 16 query heads, one KV head, Q=4096, 256 MiB workspace,
one warmup and three timed samples per case. At KV=262144, splitting all
query tiles five ways reduced median kernel time from 144.23 to 140.26 ms
on GPU 0 and 140.72 to 137.05 ms on GPU 1. Two ways won at KV=65536.
The maximum absolute error over sampled FP64 checks was 1.32e-6. These are
operator measurements. Full 256K model throughput remains unverified here.

## P3-3 paired service checks and Down reuse

Both candidates remain on separate experimental branches.

* Global attention (d22aa36248). Run test_prefill_d128 longkv for nine
  FP64 spot checks covering both thresholds, adjacent lengths, a one-byte
  workspace shortfall and 256K. Maximum absolute error was 1.78e-6.
  With the same production executable and fresh caches, switch only
  ONECAT_BACKEND_LIB and run records.sh followed by more.sh for each build.
  All eight paired requests per build passed with identical inputs.
  The initial repeated-word pilot exhausted its output budget on production
  at 96 and 384 tokens. The paired run used numbered records, a 192-token
  limit and allowed the first cache hit to end at a chunk boundary.

| Server prefill | Cached tokens | Production ms | Global candidate ms |
|---|---:|---:|---:|
| 66178 input | 144 | 26588.12 | 26550.62 |
| First append | 65536 | 2367.20 | 2364.29 |
| Mean of appends 2–6 | 66160 | 2078.89 | 2067.07 |

The 0.57% reduction warrants no rollout on one paired run. The five-way
path at 128K and above has only operator coverage.

* Down reuse (9228055d26 on ff09e2556c). Reuse DFlash2 auxiliary storage
  outside verification on the same stream. Seven boundary tests passed.
  Five short service messages matched the Gate-Up build. For a 4470-token
  prompt, Nsight showed 52 Down unpacks instead of 104 per GPU in the full
  4096-token chunk. Gate-Up stayed at 52. GPU 0 cumulative MLP unpack time
  fell from 50.60 to 37.85 ms with 256 MiB workspace and 293 MiB free per
  GPU. Two cold prompts averaged 2759.92 ms. The previous 2789.69 ms was
  measured separately, so sustained end-to-end gains remain unconfirmed.

## P0–P3 follow-up on two V100s, 2026-12-26

Production remains bf23b5b471. All 35 requests passed answer and cache
checks, including seven after restoring the original binary and library.

### P0. Joint Gate-Up and Down reuse

With the same #2204 backend and 256 MiB workspace, compare the archived
1844d3c26b executable to 9228055d26. Each run had one warmup, four distinct
cold prompts (8194–8195 uncached tokens) and two cache hits (+55 and +250).
All seven returned messages matched across both builds and production.
Mean cold prefill fell from 2831.63 to 2772.99 ms (2.07%). All four pairs
improved. GPU headroom stayed at 293 MiB per card. The two mixed-length
cache hits averaged 100.42 and 99.62 ms respectively.

Restored production averaged 2818.83 ms cold with 331 MiB free. The 1.63%
difference includes other branch changes, so it cannot isolate weight reuse.

### P1. Long-context TP2 service

Keep the production executable fixed and load the d22aa36248 library for
the second run. Compare identical request bytes and cache counts. The cold
request crosses both dispatch thresholds. Each append has a full 4096-row
chunk above 131072. Dispatch is inferred from shapes, without an API trace.

| Prompt | Cached | Production ms | Candidate ms | Reduction |
|---|---:|---:|---:|---:|
| 132178 | 144 | 60513.05 | 60448.84 | 0.11% |
| 136455 | 131072 | 3198.35 | 3180.19 | 0.57% |
| 136455–136456, mean of four | 132160 | 2573.55 | 2556.18 | 0.68% |

### P2. cuBLASLt 12.8.3

Sweep Gate-Up (N=19968 K=6656) and Down (N=6656 K=9984) at M=1792,
2304 and 4096. Use a 32 MiB cap, two warmups, seven interleaved timings and
two rounds per card. All constrained candidates used zero workspace.
The unrestricted exploratory run allowed in-place
reduction and changed output bits. Exclude it from selection.

With NONE | COMPUTE_TYPE, all 136 candidate checks matched heuristic 0
bitwise and passed 16 CPU spot checks each. Algorithm 21, tile 20,
split-K 1 won both operators across both rounds. Down speedup over the
first heuristic (tile 23) was 1.0068–1.0150x. Tile 20 already heads the
large-M candidate list. No additional runtime override is justified.

### P3. INT8 global attention, D128, Q4096, GQA16

Median kernel ms over three samples with a 256 MiB workspace. Each
variant shares the same link objects except the attention translation unit.

| GPU | KV | Stock | Split 3 | Split 4 | Split 5 |
|---|---:|---:|---:|---:|---:|
| 0 | 131072 | 71.76 | 70.43 | 70.40 | 69.79 |
| 1 | 131072 | 70.00 | 68.84 | 68.83 | 67.82 |
| 0 | 262144 | 145.07 | 141.90 | 141.08 | 140.19 |
| 1 | 262144 | 141.42 | 138.26 | 137.98 | 136.57 |

Maximum sampled absolute error across 16 cases was 1.08e-6 against FP64.
Keep split 5 experimental. No 256K end-to-end claim follows from this test.
The local evidence archive contains the scripts, raw logs and request data.
Run bash build/p4/check.sh in its extracted 1CatRT directory to verify the
paired results offline.

## P5. Skip unchanged online softmax maxima

The candidate on glimmer-p5-vote (9c494199ab) contains d22aa36248 plus
a warp vote. For a fully visible INT8 tile, if no lane has a score above
its running maximum, all rows keep their maxima and the previous output
needs no rescaling. The kernel still computes probabilities, accumulates
the denominator and multiplies by V. A new maximum takes the full update
path. Masked tiles still use the original visibility checks.

The first pass used d22aa36248 as control. The vote reduced median kernel
time on both GPUs at all three lengths. At 256K the alternative read-only
loads were about 0.4% slower and specialized page addressing was about
3.7% slower. Both were dropped. The initial checksum check caught a rebuild
in progress before measurement. Both manifests passed after it finished.

| KV | GPU | Production ms | Split only ms | Split and vote ms |
|---|---:|---:|---:|---:|
| 65536 | 0 | 34.85 | 34.40 | 33.79 |
| 65536 | 1 | 34.18 | 33.56 | 33.04 |
| 131072 | 0 | 71.54 | 69.09 | 68.34 |
| 131072 | 1 | 69.28 | 67.48 | 66.45 |
| 262144 | 0 | 144.42 | 139.71 | 137.44 |
| 262144 | 1 | 141.62 | 135.34 | 132.98 |

These are three-sample medians in reverse order, candidate first. Relinking
the original object reproduced the production library byte for byte.
For the live test only the D128 object was replaced. The executable and
profile stayed fixed. The nine longkv checks passed (maximum sampled
absolute error 1.78e-6). Strict PTX audit reported zero failures in 2713
kernels. Source hygiene passed. Both INT8 variants used 237 registers and
no spills.

### TP2 model comparison

Both runs used the same seven requests, with one warmup excluded. The
remaining six pairs matched prompt length, cached count and visible answer.
The third short append had different reasoning_content. Six of seven
complete messages matched. The observed difference cannot be attributed
to the vote alone because the candidate also changes KV partitioning.
All four short appends recomputed 4293 tokens and are pooled below.

| Request | Uncached | Production tok/s | Candidate tok/s | TTFT seconds, production to candidate |
|---|---:|---:|---:|---:|
| 196608 input | 196464 | 1947.1 | 1959.6 | 100.903 to 100.263 |
| Four short appends | 4293 each | 1401.6 | 1431.2 | 3.064 to 3.002 |
| 262139 total, 196592 cached | 65547 | 1340.0 | 1369.6 | 48.918 to 47.864 |

The long append took 48.917 versus 47.859 seconds of prefill, a 2.21%
throughput gain. At 1600 tok/s the same work would need 40.97 seconds.
The measurement is one ordered pair with dynamic speculation. Production
was already running, the candidate was freshly started, and host source
checks overlapped part of the candidate run. No cold 256K result or
performance guarantee follows from this comparison.

### Full outputs and decode

The exact equality check failed against the split-only control. With
identical seeded inputs, 130, 137 and 112 of 8388608 FP16 outputs differed
at 64K, 128K and 256K respectively on each GPU. Maximum absolute difference
was 1.91e-6 and maximum relative L2 was 3.39e-6. The GPUs agreed byte for
byte within each variant. This measures drift against d22aa36248. The
sampled FP64 checks above are separate. The source of rounding differences
has not been isolated. Keep the candidate off production.

Four additional number-sequence requests per build generated 173–181
completion tokens each. All answers passed and all four paired messages
matched. The first two pairs had different prefix hits (0 versus 144) and
were excluded from matched timing. On the two matched pairs production
and candidate reached 316.07 and 316.20 completion tok/s. Mean server TTFT
was 2813.76 and 2826.72 ms. There is no measured decode gain of consequence.
This structured response test does not predict general coding throughput.

The production service was restored with the original executable and
library hashes. The local P5 archive includes REPLAY.md, raw responses,
timings, candidate sources and the failed equality comparison.

## P6. Restore fused normalization and test KV prefetch placement

Commit 16dba59763 on glimmer-p6-exact preserves the P5 warp vote. Moving
the running denominator rescale after the branch restores contraction
with the first probability sum. With no maximum update, alpha is one.

| INT8 kernel, CUDA 12.8 SM70 | FFMA | FADD | FP16 differences per GPU vs d22aa36248 |
|---|---:|---:|---:|
| Split control d22aa36248 | 113 | 127 | 0 |
| P5 vote 9c494199ab | 109 | 131 | 379 |
| Split control forcing separate multiplication | 109 | 131 | 379 |
| P6 vote with rescale after branch | 113 | 127 | 0 |

Forcing a separately rounded multiply in the visible INT8 path reproduced
the complete P5 output byte for byte. P6 matched the split control across
25,165,824 FP16 values per GPU (64K, 128K, 256K), including the reverse
run. GPU 0 also matched on 8191, 65537 with missing pages, and 131073,
covering peaked and flat scores. Nine longkv checks passed, maximum
sampled absolute error 1.78e-6. Strict audit reported zero failures across
2713 kernels. No spills and 237 INT8 registers. Source hygiene passed.

This equality concerns the vote optimization. Changing the KV partition
still changes rounding. Applying the vote and rescale to production with
its original partition matched production byte for byte on both GPUs in
the three main cases. This alternative is archived as native.patch.

| 256K kernel median ms | GPU 0 | GPU 1 |
|---|---:|---:|
| Production | 144.33 | 141.37 |
| Split only | 139.75 | 135.06 |
| P6 | 137.50 | 133.22 |
| Split with prefetch halfway through QK | 139.63 | 136.32 |
| Split with prefetch after QK | 137.84 | 134.62 |

In a separate pair adding late prefetch to P6 reduced 256K time another
0.42% and 0.35%, but slightly regressed GPU 1 at 128K. Keep the simpler
version. The original-partition variant took 142.70 and 139.92 ms versus
144.51 and 140.64 ms in its own pair. Timings are three-sample medians.

### Live TP2 results

Production bf23b5b471 and the split + vote + rescale candidate used the
same executable, profile and request bytes. All seven paired messages
matched, including reasoning content. Warmup was excluded. The other
six pairs had identical cache counts. Throughput uses uncached tokens.

| Input | Cached | Production tok/s | Candidate tok/s | Server TTFT ms, production to candidate |
|---|---:|---:|---:|---:|
| 132179 | 144 | 2183.12 | 2187.76 | 60484 to 60353 |
| 136456 | 131072 | 1681.52 | 1703.90 | 3203 to 3160 |
| Last four, 136456–136457 | 132160 | 1671.74 | 1690.76 | 2571 to 2542 |

The final four appends gained 1.14% in prefill throughput. Completion
tokens per decode second fell from 163.34 to 158.23 for these short
answers. One timing pair and a small decode sample cannot establish a
sustained effect. No P6 192K-to-256K or cold 256K model run was made.
The original production hashes were restored and the 4470-token check
returned 73921. Retain the candidate on its own branch.

The P6 evidence archive contains the production-relative p6.patch, the
vote-only native.patch, exact source snapshots, compiler output, raw
timings, SHA-256 manifests and REPLAY.md. verify.sh checks both complete
output equality and the deliberate unfused control after GPU replay.

## P7. D128 structure, combined prefill and longer decode

### P7-0. Tile width and synchronization

The baseline already shares K/V across GQA16 heads within a 128-row CTA.
We tested 64 versus 96 keys per iteration, and independently omitted the
last source-level warp barrier before the next CTA barrier. Timings below
are three-sample kernel medians on two V100s, Q4096, KV262144.

| Variant | INT8 registers/thread | Shared bytes/CTA | GPU 0 ms | GPU 1 ms |
|---|---:|---:|---:|---:|
| P6 | 237 | 95184 | 137.96 | 134.51 |
| 64 keys | 194 | 78480 | 148.77 | 144.81 |
| Last warp barrier omitted | 237 | 95184 | 138.07 | 134.42 |

The smaller tile still admits only one CTA per SM. The 256K loop needs
4096 versus 2731 tiles before split rounding. Static INT8 HMMA counts
fall from 2304 to 1536, but both have three BAR and six WARPSYNC sites.
These counts describe generated code, not measured stall cycles. Changing
the tile also changed FP16 results. The barrier experiment matched P6
bitwise at 64K, 128K and 256K, with no consistent timing benefit. Retain
the original 96-key loop and synchronization.

### P7-1. Joint candidate

The earlier #2204 trace (4470-token prompt) shows 52 launches per GPU
at each of 224 and 288 query tiles. With 128 rows and GQA16 this means
1792 and 2304 tokens. P6 selected full splitting only for Q4096. The
joint candidate uses 9228055d26, including both MLP weight reuses, with
the D128 implementation from 16dba59763 including SWA handling and the
two additional query lengths. The original fit check remains. The Rust
binary and other objects come from #2204. Relinking with the original
D128 object reproduced the #2204 library hash.

Sum of separate Q1792 and Q2304 medians, milliseconds, GPU 0 / GPU 1

| KV | #2204 + reuse | P6 kernel as-is | Joint | Joint forcing five from 64K for both parts |
|---|---:|---:|---:|---:|
| 65536 | 33.39 / 33.82 | 35.64 / 33.85 | 35.51 / 34.68 | 35.56 / 33.81 |
| 131072 | 71.27 / 69.67 | 70.58 / 69.75 | 71.16 / 69.45 | 70.46 / 69.06 |
| 262144 | 143.42 / 140.53 | 143.22 / 138.60 | 142.23 / 138.12 | 141.78 / 138.30 |

The as-is control uses the P6 library only in the standalone operator
test. The initial partial run used the Q4096 harness and was excluded.
The table uses the corrected six-case harness. The two joint variants
choose the same split at 128K and 256K, illustrating timing noise. The
64K results do not support a general speedup. The live candidate retains
the P6 thresholds. The combined library passed strict PTX audit with
2715 kernels and zero failures.

### P7-2. Model and speculative decoding

Commit a47736cc3e on glimmer-p7-joint contains the measured kernel and
the opt-in test. The joint and production (bf23b5b471) servers used the
same TP2 profile, dynamic DFlash2, INT8 KV, 4096 chunk, 266240 context
limit and two 250 W V100s. Free memory after startup was 293 MiB per card
for the joint version and 331 MiB for production. These are startup
samples. The CPU hygiene run overlapped a portion of the model tests.

Each build answered seven identical requests. All seven complete message
objects matched. Warmup was excluded. Each measured pair used identical
cached token counts. Server throughput divides uncached tokens by prefill
seconds. The first and subsequent short appends all had 196592 cache hits.

| Request | Uncached | Production tok/s | Joint tok/s | Change | TTFT seconds, production to joint |
|---|---:|---:|---:|---:|---:|
| 196608 input | 196464 | 1939.66 | 1955.37 | +0.81% | 101.290 to 100.476 |
| First short append | 4293 | 1404.45 | 1421.41 | +1.21% | 3.058 to 3.021 |
| Next three, mean | 4293 each | 1398.47 | 1423.75 | +1.81% | 3.071 to 3.017 |
| 262149 total | 65557 | 1334.77 | 1357.14 | +1.68% | 49.116 to 48.307 |

The last append saved 0.809 s of prefill. This is one ordered comparison
of two complete builds. It does not isolate the contribution of a single
patch. The earlier P5 result used a different prompt and test session.

For decode, each build generated four sequences of 192 integers with
identical requests. All 12 outputs passed and visible content matched.
Rates include reasoning tokens. Divide total completion tokens by summed
decode time. Acceptance and tokens per round use before/after deltas of
the draft, accepted draft, delivered and verification round counters.

| Build | Completion tokens | Decode tok/s | Draft acceptance | Delivered per round |
|---|---:|---:|---:|---:|
| Production | 1778 | 361.35 | 82.43% | 6.29 |
| P6 | 1787 | 372.12 | 83.92% | 6.48 |
| Joint | 1784 | 364.60 | 82.61% | 6.38 |

P6 had zero prefix hits on the first request, all others had 144. On
the last three matched requests the rates were 359.19, 368.53 and
360.48 tok/s respectively. The earlier P6 short-output drop did not
recur. Acceptance varied. These predictable sequences do not measure
general coding throughput. No independent decode acceleration is claimed.

### Final cold request and disposition

The joint server processed 262145 input tokens with 144 template hits.
It computed 262001 tokens in 148.8038 s (1760.71 tok/s), server TTFT
148.8061 s, and returned the expected 48265. This is one cold-prefix
sample on a warm server. No paired production cold 256K run was made.
The candidate missed the 2050 tok/s cold and 1600 tok/s append targets.
The prefill gains in the paired runs are modest relative to the 38 MiB
per-card headroom reduction. Keep production at bf23b5b471.

The committed opt-in longkv test passed all 13 cases, including Q1792
and Q2304 with exact workspace and one byte less. Maximum sampled FP64
absolute error was 1.78e-6. Hygiene passed. The restored production
endpoint returned 73921 for the 4470-token check. The P7 evidence
archive includes REPLAY.md, verify.sh, timing logs, metrics deltas, the
joint patch relative to 9228055d26, compiler logs and raw API responses.

## P8 · Global attention and TP2 communication overlap

### P8-3 · Split selection by query length

The isolated trial starts from P7 joint (`a47736cc3e`). For global
causal D128 GQA16 INT8 KV, block 16, Q1792/2304 use 2/3 splits for KV
in [65536,131072) and 6/10 from 131072. Q4096 remains unchanged.
Ten splits of 288 tiles fill 36 waves on 80 SMs. At Q2304 they require
182.8125 MiB of the existing 256 MiB workspace. The fit guard remains.

Median GPU 0 event time in ms, three rounds of three timed calls per
shape after warmup. Each pair lists P7 then P8.

| KV | Q4096 control | Q1792 | Q2304 | GPU 1 sum of both parts |
|---|---:|---:|---:|---:|
| 65536 | 34.12 / 34.16 | 15.13 / 14.70 | 19.65 / 18.48 | 33.69 / 33.22 |
| 131072 | 68.83 / 68.76 | 31.19 / 30.31 | 39.87 / 39.46 | 68.55 / 67.99 |
| 262144 | 137.79 / 138.16 | 62.72 / 61.07 | 79.57 / 78.21 | 138.56 / 135.93 |

GPU 1 uses the mean of two rounds per version in ABBA order. The sum
uses equal KV lengths for both shapes, an approximation of a real
chunk. Q1792 at 64K has identical dispatch and output. Its timing
difference illustrates noise. One GPU 0 Q1792 256K round took 69.62 ms.
The 256K sum fell by 2.11% on GPU 0 and 1.90% on GPU 1.

All nine shapes passed on GPU 0. Maximum absolute differences were
3.82e-6 across full tensors against P7 and 1.38e-6 against sampled FP64
(five rows, three heads). Strict PTX audit passed 2715 kernels. The
object's ptxas log shows zero spills but up to 244 registers per thread.
Only host dispatch changed. The changed counts lack new boundary tests.

### P8-4 · Whole chunk versus TwoParts

Two archived 4470-token traces each start with an uncached 4096-row
chunk. Measure the per-device interval from embedding through the final
fused normalization. Count peer transfers (CUPTI copy kind 10) alongside
communication kernels and use interval unions across streams.

| GPU | Mode | Wall ms | GEMM | Global | SWA | Dequant | Exposed comm incl. norm | Peer copy overlapping compute |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Whole | 1343.53 | 1136.33 | 17.78 | 44.00 | 44.04 | 69.45 | 0 |
| 0 | Parts | 1314.15 | 1140.85 | 19.50 | 49.11 | 46.16 | 22.62 | 45.63 |
| 1 | Whole | 1343.53 | 1094.16 | 17.08 | 42.24 | 43.89 | 114.56 | 0 |
| 1 | Parts | 1314.16 | 1101.56 | 18.80 | 47.42 | 46.17 | 25.93 | 41.53 |

Wall time fell by 29.37 ms (2.19%). GPU 1 still had 41.87 ms of gaps
in the parts trace. Both modes unpacked 208 projections per rank.
Layer order gives the Global/SWA labels. The historical traces explain
the mechanism. The live comparison below controls the source revision.

### Live TP2 verification

On the same two V100s with the deployment profile, the whole control
disables TP2 staging in PassParts::alloc at a47736cc3e. P7 parts uses
the unmodified executable and the identical joint CUDA library. P8
parts substitutes only the candidate library. Rust compiler, release
profile, flags and features matched. All 21 requests passed. Request
bytes, answer text and cached counts matched across versions.

| Workload | Whole tok/s | P7 parts tok/s | P8 parts tok/s |
|---|---:|---:|---:|
| 69578 input, 144 cached | 2468.83 | 2499.55 | 2499.47 |
| Four appends, 36528 computed in total | 2115.71 | 2125.98 | 2130.78 |
| 84979 input, 69552 cached | 2076.95 | 2079.83 | 2092.82 |
| Free MiB per GPU at startup | 331 | 293 | 293 |

The four appends hit 65536 then 69552 cached tokens three times.
Final TTFT was 7.4281 / 7.4178 / 7.3718 s. P8 added 0.62% throughput
over P7 on that append. One sequence per version cannot establish a
repeatable gain at this scale. Only the lower split threshold was
exercised live. The higher threshold has operator evidence only.
Keep both trial patches in the local evidence bundle. Retain bf23b5b471
in production. The restored hashes matched and a 4470-token request
returned 73921.

The local phase3/p8-a47736cc3e evidence archive includes both traces,
the control and candidate patches, timing logs, raw responses and
REPLAY.md. Offline verification from the extracted build/p8 directory
uses `bash check3.sh`, `awk -f att/summary.awk att/pair.log` and
`node tp/trace.mjs evidence/parts.sqlite evidence/whole.sqlite`.
Archive SHA-256 is
`d85a4ef3b5d8cabf3e95c3c859aedbbdc49c7cb2704d717d1296c380d52344ac`.

## P9 · Dual V100 follow-up

P8 dispatch and boundary coverage are now on the experimental branch
glimmer-p8-select at 9719dc7d9d. The port replaces the nested expression
with equivalent conditions. The rebuilt library passed longkv (17 cases
including exact and one-byte-short workspaces), exact, int8, fp16 and
strict PTX audit (2715 kernels). The P9 service comparison below keeps
the P7 joint library fixed to isolate staging.

### P9-1 · Warp-level page lookup

The existing kernel already groups 16 query heads and aligns KV split
boundaries. On full tiles with at least 16 tokens per page, the trial
gathers six page starts in one warp instruction sequence and broadcasts
the slots with shuffles. It leaves partial tiles and missing-page fallback
in place. GPU 0 ran baseline, trial twice, baseline. Each entry averages
two CUDA-event medians in ms with identical synthetic inputs.

| Q at KV 262144 | P8 | Gather |
|---|---:|---:|
| 1792 | 61.255 | 60.959 |
| 2304 | 78.181 | 78.133 |
| 4096 | 138.002 | 138.118 |

All nine Q and KV combinations at 64K, 128K and 256K matched bitwise.
Peak sampled FP64 absolute error was 1.38e-6. Latency changes ranged
from 0.67% slower to 0.60% faster. Reject the extra shuffles. Nsight
Compute returned ERR_NVGPUCTRPERM. No L2 hit-rate claim is supported.

### P9-2 · Long-context staging

Same P8 whole control and P7 parts binaries, workload and settings as
above. Matched request bytes, answers, prompt counts and cache hits.
Throughput uses computed tokens divided by server prefill seconds.

| Input | Cached | Computed | Whole tok/s | Parts tok/s | Parts change | Whole / parts TTFT s |
|---:|---:|---:|---:|---:|---:|---:|
| 131078 | 144 | 130934 | 2199.74 | 2200.98 | +0.06% | 59.524 / 59.490 |
| 196608 | 65536 | 131072 | 1764.89 | 1755.92 | -0.51% | 74.267 / 74.647 |
| 262149 | 196592 | 65557 | 1362.97 | 1354.92 | -0.59% | 48.106 / 48.387 |

The whole run stopped after the second request because its cache hit
fell below the original expectation. The answer was correct. The parts
arm reproduced the same hit count. Preserve that failed assertion.
The final whole sample used a fresh server seeded directly with 196608
tokens (144 cached, 100.853 s). The parts arm continued its earlier
sequence. This difference in cache history and one sample per arm limit
the comparison. Both final requests returned 62583. Whole retained
331 MiB per card versus 293 for parts. No routing threshold is justified.
Investigate why the first append recomputed roughly 65K shared tokens
before tuning small timing differences. The cause remains unresolved.

### P9-3 · Overlap dequantization with GEMM

The isolated probe pairs FP16 GEMM with independent QPN2 unpacking of
the next weight using explicit CUDA events. Grid dimensions in the
whole trace confirm the local QKVG/O and Gate-Up/Down sizes. Synthetic
constant inputs, eight samples per mode, ABBA order, bitwise checks.
At 4096 rows the projection pair went from 2.613 to 2.597 ms on GPU 0
and 2.615 to 2.597 on GPU 1. The MLP pair went from 11.118 to 11.071
and 10.896 to 10.845 ms respectively. These omit the consumer GEMM.

The full 4096-row local MLP on GPU 1 includes Gate-Up, SiLU and Down.
Three runs of five samples per mode gave the following median times.

| Path | ms |
|---|---:|
| Existing NVFP4 API, serial | 18.753 |
| Separate Down unpack and cuBLAS GEMM, serial | 19.390 |
| Same separate operations, two streams | 19.314 |

The two-stream path needs 126.75 MiB extra scratch beyond the 256 MiB
workspace. It was 2.99% slower than the existing path. The two separate
paths matched bitwise. Relative L2 error against the existing path was
0.000330, max absolute 0.0625, zero non-finite values in 27262976 outputs.
Keep the existing path. The first harness crashed by dereferencing device
pointers in a CPU reference. The archived revision compares GPU outputs,
records a shared start event, and saves parallel results before the serial
control overwrites them. No independent CPU accuracy claim is made.

### Disposition and replay

No P9 runtime changes promoted. Original production hashes matched and
the 4470-token check returned 73921. No full workspace CI, extended soak,
decode retest or cold 256K rerun. Local archive phase3/p9-9719dc7d9d
contains REPLAY.md, raw responses, GPU samples, port patch, source and
logs. Run bash check.sh in a fresh extraction for offline verification.
Archive SHA-256 is
`9465df3fec26e579e34a45485469b28a97d4ed966010bd25be61906b1ab95a20`.

## P10 · Edited suffixes in long SWA prompts

P10-1 resolves the P9-2 miss. Tokenizing the original three requests
gave common prefixes of 131062 and 196592 tokens. With 16-token pages
the last reusable positions were 131056 and 196592. The first replay
snapshot at 131072 already included ten changed tokens. Its last EOS
was in that same page, so no earlier turn checkpoint existed. The next
usable state was the periodic one at 65536. The aligned second prompt
already had a usable replay snapshot.

P10-2 adds a low-priority snapshot one page earlier for SWA tails with
periodic checkpoints and a partial replay page containing EOS. Skip it
if the planner already found a turn, the page is cached or planned, or
free slots would leave no room for the answer. The check uses free slots
at planning time. Concurrent admissions and cache pressure can still
evict the extra state. No new pool, chunk split or runtime switch.

Replay P9-2 warm, cold and mid in order on fresh servers, then continue
the candidate to final without restarting. Both arms used the integrated
production CUDA library, TP2 and the same requests. One sample per arm.

| Input | Arm | Cached | Computed | Computed tok/s | TTFT s |
|---:|---|---:|---:|---:|---:|
| 131078 | Production | 144 | 130934 | 2221.61 | 58.939 |
| 131078 | Candidate | 144 | 130934 | 2203.10 | 59.433 |
| 196608 | Production | 65536 | 131072 | 1767.05 | 74.177 |
| 196608 | Candidate | 131056 | 65552 | 1599.57 | 40.987 |
| 262149 | Candidate | 196592 | 65557 | 1355.56 | 48.363 |

All five returned 62583. Skipping 65520 shared tokens cut mid TTFT
by 44.7%. The remaining tokens attend to a longer average prefix,
so computed throughput fell. No claim of faster cold prefill or faster
256K attention. The final request has no new paired production sample.

P10-3 screened two isolated D128 variants on one V100 with CUDA events
in production / candidate / candidate / production order. The nine
shapes crossed Q 4096, 1792 and 2304 with KV 65536, 131072 and 262144.
Both matched all recorded production outputs exactly. Loading only
scales through the read-only cache changed elapsed time by −0.39% to
+2.13%. Reusing full-tile page offsets for scales changed it by −0.51%
to +5.14%. Neither improved any 262144 case. Discard both experiments.

P10-4 repeated the four 8344-token sequence checks after each chain.
All eight passed. Production / candidate mean TTFT was 2.788 / 2.805 s
and total delivered tokens per decode second was 365.43 / 364.29.
These are short smoke tests with different cache histories. Production
was restored, both hashes matched and the control returned 73921.

The scheduler regression failed at 65536 before the patch. It now
asserts 131056 with eight slots and the original 65536 with three.
Run with the SM70 library configured:

```sh
cargo test --manifest-path crates/Cargo.toml --locked --release -p onecat-engine --lib
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
```

357 passed, six ignored, formatting clean. No full workspace CI, soak
or other GPU models tested. Local evidence archive in phase3 is
`p10-020aac7754.tar.gz`. Extract into an empty directory and run
`sha256sum -c SHA256SUMS && bash check.sh` for offline verification.
Archive SHA-256 is
`9dcb57b0dc6cc305b9078524e5e47ce661edb91b52ee6c9a0115afe75db9fa64`.

## P11-0 · Production and upstream review

The installed executable matched the tested P10 SHA-256
`b85488ce350f9ba310e4e41feb5c48bf5677bdfca530e851e12c3eba36df2703`.
The unchanged CUDA library SHA-256 is
`74e8944bfe2f0356017898cb7beec6c42217a090691620b14e68f09addcc4942`.
The first two 4470-token requests returned 73921 with 0 and 4464 hits.
The local phase3 archive `production-22eef0df7d.tar.gz` contains both
executables, the shared library and SHA256SUMS. Extract separately and
run `sha256sum -c SHA256SUMS`. With no requests in flight, stop the
managed service and install `previous/onecat` for 19d70000fd or
`p10/onecat` for P10 into `crates/target/release/onecat`. Verify the
shared library in `build/cpp`, restart and repeat the smoke check.

Reviewed 42 commits by the fork owner outside main. Submitted #2260
(SWA) and #2261 (D128) as drafts against dda0dd0ef4. Both are separate
from production. Gate-Up and Down reuse require the unmerged #2204
parts path. Excluded deployment profiles, reports, merge commits,
superseded intermediate patches and experiment-only workspace changes.

The main retest for #2236 used unmodified dda0dd0ef4 with #2239, TP2,
utilization 0.98, eight slots and the original strict limits. Resident
blocks were 38047 at 200704 and 36825 at 266240. Both limits held and
each pair of 4470-token checks returned 73921 with 0 then 4464 hits.
No TP1 vision or full-context request in that retest.

## P11-1 · D128 split counts

Two different comparisons matter. Against upstream dda0dd0ef4 on one
V100, draft #2261 reduced elapsed time for eight of nine shapes, with
Q4096/KV262144 at 144.939 → 137.594 ms. Q1792/KV65536 regressed 3.48%.
The default CTest, 17 longkv cases and strict PTX audit passed.
P10 already includes this tuning.

Against P10, tested the current dispatch and splits 3, 4, 5, 6, 8, 10
where they fit 256 MiB. Forward and reverse CUDA-event scans covered
Q 1792/2304/4096 and KV 65536/131072/262144. Max absolute difference
was 3.815e-6. The largest apparent saving was 0.57% at 2304/131072
with three splits. No meaningful 262144 improvement. Keep P10.

## P11-2 · Repeated NVFP4 unpacking

Synthetic TP2 local shapes on GPU 1, FP16 cuBLAS GEMM with FP32 compute,
same inputs and weights. Mean of six five-sample medians per mode.
Split rows were 1792 + 2304. This isolates the cost of unpacking weights
and excludes activation and communication.

| Projection | Unpack twice, split ms | Unpack once, split ms | Unpack once, whole ms |
|---|---:|---:|---:|
| Gate-Up | 12.899 | 12.292 | 12.290 |
| Down | 6.299 | 6.174 | 6.505 |

The split outputs matched bitwise. Whole Down differed by up to
0.0078125. Keeping both unpacked weights saved 0.732 ms per pair here.
Production already reuses them when workspace and auxiliary storage
permit. The Gate-Up scratch fallback can still require re-unpacking
Down. This probe does not measure how often that fallback runs.

## P11-3 and P11-4 · Rolling suffixes and acceptance

On fresh servers, start at 16388 tokens, append 1120 four times and
revisit the first prompt. The experimental scheduler also allowed the
extra tail after an 8192-token or longer hit without a new periodic
checkpoint. All twelve responses returned 62583.

| Request | P10 hit | Trial hit | P10 / trial TTFT ms |
|---|---:|---:|---:|
| 1 | 0 | 0 | 5737 / 5752 |
| 2 | 16368 | 16368 | 522 / 525 |
| 3 | 16368 | 17488 | 858 / 528 |
| 4 | 17488 | 17488 | 878 / 879 |
| 5 | 18608 | 18608 | 883 / 884 |
| Revisit | 16384 | 16384 | 32 / 31 |

Only the third request gained. The next two still missed 1120 shared
tokens each. The trial passed 358 engine tests with six ignored.
The four sequence probes per arm passed, mean TTFT 2.807 / 2.807 s,
delivered decode tok/s 373.63 / 373.67. One short chain per arm.
Keep the trial as a patch until later-turn retention is understood.
Restored P10 and verified its hashes, readiness and both control answers.
No new cold 256K run, full workspace CI or extended soak.

Local phase3 evidence archive `p11-22eef0df7d.tar.gz` includes raw
responses, timing logs, harness sources and the trial diff. Extract
into a fresh directory and run `bash check.sh` for offline checks.
SHA-256 `0c6f927cf0e6316921aaea5fc6b478bf1c0a89af0d02822ff8cbbe91d65d2612`.
