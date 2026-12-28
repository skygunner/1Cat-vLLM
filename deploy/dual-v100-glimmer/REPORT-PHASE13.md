# P13 · Dual V100 numerical and capacity checks

These are isolated experiments on two V100 SXM2 16 GB cards with NVLink.
The [P12 release](REPORT-PHASE12-ACCEPTANCE.md#production-rollout) is the
control at `3c2995f213`. Its executable and SM70 library have SHA-256
prefixes `7911e62ffcc3` and `353f5e1c08f2`. The production profiles remain
unchanged. Measurements use Muse-Glimmer 1.5 30B NVFP4, TP2, INT8 KV, no
CUDA graphs, dynamic DFlash2 up to seven steps, prefill chunks of 4096,
`ONECAT_PARTS_MIN=1537`, eight SWA prefix slots and GPU utilization 0.96
unless the experiment specifies a change.

See the [build and verification guide](REPORT-PHASE13-ACCEPTANCE.md)
for the candidate commits, isolated launch commands and acceptance limits.

## Results at a glance

| Workload | Observation | Decision |
|---|---|---|
| [Small NVFP4 projections](#all-forty-computed-widths-in-the-service) | W7 matched both large paths on all 45,342,720 layer-3 suffix values per comparison. Full logprobs repeated at 40/40 widths. Both W7 and the integrated build matched 5/6 frozen wide token sequences. | Keep the ordered path in the lab. Mean warm TTFT increased from 24.41 to 34.15 ms across the forty widths. It also changes the ABI. |
| [One edit near 256K](#keep-one-more-state-when-the-periodic-grid-misses-the-edit) | Saving a state near the end cut recomputation from 65,280 to 2,560 rows. Prefill took 49.25 → 2.06 s. | Include the scheduler change. The genuine 65,296-row append measured 1,363.3 → 1,355.3 tok/s. |
| [Two equal short queries after earlier work](#matched-32k-replay-on-the-integrated-build) | With a 32K history, mean server TTFT fell from 119.52 to 45.55 ms. A simple pair was unchanged. | Include the narrow attention dispatch. |
| [Two long histories](#two-different-long-histories-in-the-same-allocation) | Two warm requests with only 149 shared tokens ran together. Just 116 pages were free at the sampled low point. | Use two clients, 4,096-row chunks and eight slots for this tested workload. |
| [Four clients sharing a prefix](#four-concurrent-warm-requests-with-a-shared-256k-prefix) | Both request orders reached four running requests. All eight generated sequences matched serial references. | Use four clients, 2,560-row chunks and 16 slots for shared histories. The pool fits only two independent full windows. |

The integrated candidate passed both the two-client comparison with
P12 and the four-client shared-prefix check. The measurements
do not establish capacity for four independent 256K contexts.

## How to read the comparisons

- For projections, compare the same logical rows and the same packed
  weights. Report FP16 bit differences separately from absolute error.
  A match on one operator cannot establish model-wide token equality.
- For appends, count the shared prefix, the aligned reusable prefix, the
  reported hit and the tokens computed. Measure wall time as well as
  throughput on misses. A higher miss rate can make a kernel look faster
  while increasing the time to the first token.
- For capacity, distinguish the requested sequence limit, the resident
  pool, active requests and speculative batch rounds. A request includes
  prompt, reasoning and visible answer within its context limit.

## Tiny NVFP4 projections

### Match the actual projection before changing it

Use Glimmer layer 0, both TP2 weight shards, FP16 activations and a
single packed NVFP4 QPN2 matrix with K = 6,656. Its four outputs have
2,048, 2,048, 128 and 128 columns. Load 14,483,456 packed bytes and
1,810,432 scale bytes per rank from its 1CW manifest. Use the file
data offset plus tensor offset minus the file's offset within the arena.
The operator runs on GPU 0 separately for the two weight shards.

The last 15 normalized rows are from the same first and repeat requests
for short pair 6. The inputs agree byte for byte. For longer matrices,
prepend synthetic rows from mt19937_64 seed 20261229. Align all comparisons at the end. First
run 463 rows twice and require identical bits. Check the 15-row suffix
against both captures. P12 reproduces both the large first-pass tensor
and the tiny repeat tensor exactly. The two captures differ as follows.

| Rank | Q | Gate | K | V | Different FP16 values / total |
|---|---:|---:|---:|---:|---:|
| 0 | 45 | 65 | 1 | 3 | 114 / 65,280 |
| 1 | 67 | 59 | 6 | 3 | 135 / 65,280 |

Compare each M from 1 through 40 to the corresponding rows in the
463-row run. At 513, 1,024 and 4,096 compare the last 463 rows on both
the single-output dense path and the direct GEMM path. The larger paths
match in all four libraries. Counts below sum M × 4,352 per rank, with
overlapping suffixes counted once per shape. All outputs were finite.

| Library | Rank 0 differences | Rank 1 differences | Worst absolute error | Shapes with a difference per rank |
|---|---:|---:|---:|---:|
| P12 | 8,398 | 9,809 | 0.0078125 | 40 / 40 |
| P12 tile control | 8,398 | 9,809 | 0.0078125 | 40 / 40 |
| S | 0 | 0 | 0 | 0 / 40 |
| U | 0 | 0 | 0 | 0 / 40 |

The [tile control](REPORT-PHASE12-ACCEPTANCE.md) already changed
large-row reductions, the SwiGLU epilogue and attention. S routes
eligible single-weight FP16-input projections without a BA side matrix at
M ≤ 40 through the existing tiled HMMA path with one K partition. U also
orders the small-row sandwich normalization. Both passed the strict
SM70 PTX audit. Across 7,137,280 comparisons S eliminated the 18,207
differences. M = 41 and 56 still use a separate row kernel and still
differ. Neither control establishes equality for every layer or shape.
An independent synthetic-weight control also differed at all 40 widths.

Local evidence is in `build/p13/a03/logs`. The first harness allocated
one byte per 64-bit packed word and failed stream synchronization.
Its output was discarded. The corrected run uses the byte counts above
and checks all four captured outputs. No model weights are in this report.

### Isolating the K reduction

For M = 9–40 P12 has eight warps accumulate disjoint parts of K and
then add the partials. In the same 32-column cooperative kernel, change
the split count from eight to one and launch 32 threads instead of 256.
Keep the weights, activations, row tiling and ordered K groups. The
result matches all 463-row reference suffixes on both ranks, including
the 249 differences at M = 15. This isolates the reduction order for
these widths. At M = 1–8 P12 uses another kernel. Routing those shapes
through the single-warp control also restores the reference bits, but
changes both the kernel and its partitioning.

| Rows | P12 µs | Single warp µs | Tiled S µs |
|---:|---:|---:|---:|
| 1 | 23.83 | 163.15 | 132.81 |
| 15 | 38.09 | 163.94 | 133.35 |
| 40 | 55.48 | 213.04 | 167.48 |

These are GPU 0 operator times with data from each TP rank. Warm up
twice, then take the median of three CUDA event intervals of ten calls
each, divided by ten. The table averages those per-call medians over
two captures per rank. See the [80 shape and rank rows](results/p13-projections.csv)
for first-capture counts and medians. Blank time fields indicate an
untimed width. The repeat capture had the same difference counts.
The unmodified relink reproduced P12. No single-warp route was enabled.
Local build, link and run commands are in `build/p13/a05/src`.

### The two reductions at M = 1–8

Keep the native `nvfp4_qpn2_proj_m8_split4_sm70_kernel` and vary two
choices independently on the same packed weights. P12 divides K into
16 contiguous parts. Within each part the HMMA loop alternates between
two FP32 accumulators and adds them at the end. The ordered variant
passes the same accumulator for both arguments of `qpn2_hmma_kloop_m8`
and omits the final add. The one-part variant launches one warp per
32 output columns. Each row below uses the first capture on both ranks.

| K parts | Accumulators per part | Different FP16 values / 313,344 | Max absolute error | M = 1 µs | M = 8 µs |
|---:|---:|---:|---:|---:|---:|
| 16 | 2 | 727 | 0.0078125 | 24.12 | 27.75 |
| 1 | 2 | 725 | 0.00390625 | 99.53 | 105.42 |
| 16 | 1 | 737 | 0.0078125 | 22.99 | 24.93 |
| 1 | 1 | 0 | 0 | 93.34 | 93.95 |

Only the last combination reproduced the larger projection on every
row. All four builds retained the same 17,480 differences at M = 9–40,
an independent check on the scope of the experiment. Together these
controls account for all 18,207 observed differences in the layer 0
projection. They establish sensitivity to addition order on identical
inputs. They do not demonstrate a fault in stored KV.

The timing columns average the two rank medians on GPU 0 with the
same sample sizes as above. Use the original `a05/bin/micro_k1` with
the libraries in `build/p13/a09`. The three edits and build commands
are in its `patches` and `src` directories. Each run records shape,
finite count, bit differences and timing in `logs/{A,B,C,D}_r{0,1}_F.log`.

### Recovering some of the cost of ordered accumulation

The new shape has only 136 warps across 80 SMs. Relax the launch
bound for its one-warp blocks from 32 to four minimum blocks per SM
and unroll the ordered K loop by eight instead of two. The compiler
uses 96 registers per thread with zero spill loads or stores. A
second variant explicitly preloads eight groups at a time. Run the
ordered control, unrolled variant and explicit preload, then repeat
in reverse. Average the two rank medians for each pass.

| Ordered kernel | M = 1 µs, forward / reverse | M = 8 µs, forward / reverse | Differences per pass at M = 1–8 |
|---|---:|---:|---:|
| Original one-part control | 100.20 / 91.14 | 101.07 / 91.49 | 0 |
| Unroll 8 | 60.26 / 61.54 | 63.74 / 65.18 | 0 |
| Explicit preload | 61.29 / 61.29 | 65.33 / 65.43 | 0 |

The shorter unroll change reduces mean M = 1 latency from 95.67
to 60.90 µs. The P12 two-accumulator kernel is still faster.
Both variants pass the strict PTX audit. See the isolated patches
and logs in `build/p13/a10`. These experiments change only the
operator under test and are separate from the HTTP comparisons.

For the M = 9–40 kernel, the original ordered control uses a single
warp for up to 40 rows. Unroll the K loop by four in this specialization.
Then split the output into independent blocks of at most 16 rows.
Those blocks cover different output rows, so the order of K within
each result stays intact. The tradeoff is rereading the same weights.

| Rows | Original ordered µs | Unroll 4 µs | Unroll 4 and 16 rows per block µs |
|---:|---:|---:|---:|
| 9 | 167.7 | 86.6 | 85.5 |
| 15 | 168.1 | 87.5 | 86.3 |
| 23 | 200.0 | 106.8 | 84.7 |
| 31 | 213.0 | 119.2 | 84.9 |
| 40 | 218.8 | 139.2 | 96.8 |

These are the means of four medians per cell, covering both ranks
in forward and reverse order. At 9 and 15 rows the two variants
perform the same work. In each pass, all 7,137,280 FP16 comparisons
over M = 1–40 matched the 463-row projection. All three builds here
use a single K partition. P12 remains faster at the cost of different
rounding. The six sets of measurements are in `build/p13/a13/logs`.

### End-to-end replay

Start a fresh 64K, concurrency-1 process per library. Submit each of the
six frozen short B requests three times in sequence. First hits are
0, 0, 48, 48, 48 and 48. Repeats compute 7, 3, 15, 11, 7 and 15 rows.
Compare all generated IDs and the complete probability objects including
the top five candidates. The first submission can already have a hit.

| Library | First vs repeat, IDs | First vs repeat, probabilities | Repeat vs repeat, both | Mean warm TTFT ms | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| P12 | 5/6 | 0/6 | 6/6 | 17.72 | 411.5 |
| Tile | 5/6 | 0/6 | 6/6 | 17.49 | 405.5 |
| S | 4/6 | 0/6 | 6/6 | 39.34 | 179.9 |
| U | 5/6 | 3/6 | 6/6 | 39.24 | 177.9 |
| V | 6/6 | 6/6 | 6/6 | 40.95 | 164.1 |

All 90 requests returned HTTP 200. Timing uses both warm passes of pairs
1–4 and 6, each with 128 generated IDs. Divide 1,280 by their total
predicted seconds. Pair 5 remains in the parity counts. It changed at
token 74 in the first four arms and ended at 80 or 128 tokens. S also diverged
at token 74 on pair 6. This differs from the earlier P12 diagnostic
executable's results. Here all five arms used the same release binary.
U matched all probabilities for 11 and 15 remaining rows. Its three
shorter cases still differed at the first token. Applying either control
throughout decode costs over half its throughput. Keep them isolated.

Local runners and records are `build/p13/a03/src/{build,run}.sh`,
`build/p13/a04/run.sh`, `a04/comparisons.tsv` and `a04/validation.tsv`.
The mapped library SHA-256 prefixes are `353f5e1c08f2`, `43de5ff204af`,
`5ad7507d1488`, `045f4d6cf809` and `8668d83c4e88`, in table order.

V extends U by letting single-sequence INT8 GQA16 D128 attention use
the diagnostic tiled prefill calculation for queries of 1–8 tokens.
All 18 responses reached 128 tokens. The first and repeat probability
objects matched for all six pairs, including the three pairs where U
still differed. Pair 6 changed at token 74 against the frozen external
reference. Internal repeatability does not establish agreement with
other decoding paths. The cost of applying these changes through
verification and decode rules out enabling V. The raw comparison is
in `build/p13/a06/comparisons.tsv`.

### Limiting the change to the target prompt

The W diagnostic records whether the prepared Glimmer step contains
prefill and sets a thread-local flag only around the target backbone.
It clears the flag before propagating a forward error. The flag gates
the tiny-row route, ordered sandwich norm and short attention control.
The tiled epilogue and bounded-span attention changes remain compiled
in, so this does not guarantee P12 arithmetic for other shapes.
The test excludes graph replay, mixed batches and concurrency above one.

All 18 requests succeeded. First vs warm and warm vs warm matched
**6/6** on every generated ID and complete probability object. All six
also matched the frozen reference IDs, though the probabilities differed
from that reference at position one. Relative to P12, pair 5 changed
on both repeats and pair 6 changed on all three passes at token 74.
All W outputs reached 128 tokens. Equality within one build and agreement
across builds are separate tests.

On the same ten warm measurements, throughput rose from V's 164.1 to
406.4 tok/s, about 1.2% below P12's 411.5 in this sample. Mean warm TTFT
was 43.10 ms, up from P12's 17.72 ms. This cost and the change to the
host ABI keep W out of the integrated release. Local W evidence is in
`build/p13/a08/{validation,comparisons}.tsv` and `a08/W/comparisons_vs_prod.tsv`.
The W executable and library hash prefixes are `1c68943bb5b3` and
`9d48c38e47b3`. Use the matching pair in an isolated process.

Rebuild check W2 used a fresh tree at `75dc5f2de5` and the standalone
lab patch `build/p13/review/p13-prefill-only.patch` with SHA-256
`8cb2aa9552d1786ba8bac59a406b52f0a0c0495268c2395e52677ba02865a1c5`.
Run `git apply --check --whitespace=error-all` on that patch in a
separate checkout, apply it there and rebuild both components. The
full CMake build matters because several translation units include
the modified tiled header. The clean binary and library had hash
prefixes `03b5c71fc8a7` and `75b4c377284b`. All 18 W2 responses matched
W on the generated IDs, logprobs and finish reason. The same timing
subset yielded 406.2 tok/s and 43.39 ms. See `build/p13/a11`.

### Checking all four projections on a global layer

For layer 3, load real packed weights from both TP2 shards on GPU 0
in separate processes. Seed `mt19937_64` with 20261228 plus K. Convert
uniform samples in [−0.5, 0.5] to FP16 and use suffixes of the same
1,024-row input. Count differing 16-bit values over M = 1–40, each
against the last M rows of the same library's M = 463 result. The
denominators count repeated comparisons of suffixes, including both
shards. Gate-Up includes the fused activation. These are local operator
calls without a peer reduction.

| Projection | N × K per rank | Compared | P12 different | P12 max absolute error | W2 different | W3 different |
|---|---:|---:|---:|---:|---:|---:|
| QKVG | 4,352 × 6,656 | 7,137,280 | 21,287 | 2.44141e-4 | 0 | 0 |
| Gate-Up → 9,984 columns | 19,968 × 6,656 | 16,373,760 | 56,957 | 6.10352e-5 | 0 | 0 |
| Down | 6,656 × 9,984 | 10,915,840 | 41,128 | 4.88281e-4 | 0 | 0 |
| O | 6,656 × 2,048 | 10,915,840 | 15,083 | 2.44141e-4 | 0 | 0 |

The test client must finish uploading inputs before the first operation
on the nonblocking compute stream. In the combined sequence QKVG,
Gate-Up, Down, O, two of three runs without a barrier had different
first and second O results. P12 rank 0 differed in 110,260 entries and
W2 rank 0 in 136,752 out of 3,081,728 each. Adding only a device wait
after upload gave identical repeats in four of four runs across the
two shards and libraries. Isolated O launches also passed. This points
to an ordering problem in the measurement client. The evidence does
not implicate the serving engine or KV contents.

Use `build/p13/a16/out/clean.csv` and the corresponding `*_full_all_*`
logs. This pass also checked device input round trips, untouched output
padding, finiteness and three identical 463-row launches per shape.
Discard the early test-client attempts with incorrect sentinel counts,
checksum pointer offsets or 513-row comparison offsets. The 463-row
comparison alone misses a second difference at the 513-row boundary.

### Reducing the cost of the ordered QKVG path

W3 combines the two ordered microkernels above only for the prompt's
tested four-output geometry (N = 4,352 and K = 6,656). Use the ordered
single accumulator for 1–8 rows, then a single K partition and 16 rows
per CTA through 40. The isolated patch `p13-ordered-fast.patch` in
`build/p13/review` includes W2. Apply it to a fresh checkout. Its
SHA-256 is `6d7a2166b95c9ffec4e3c5a8d97559249f21b56c24c183732b08292cf420f534`.
Strict PTX passed on 2,717 entries, including the two new kernels.

Use the same W2 executable and separate libraries with digest prefixes
`75b4c377284b` and `a576abe5c6a0`. In a fresh W2 then W3 pair, all
18 requests per arm matched across builds on every generated ID, the
full logprobs object, finish reason, prompt length and cache hit. Both
arms reproduced first vs warm and warm vs warm for all six prompts.
The timing subset uses the same ten warm samples as before.

| New rows | Samples per arm | W2 mean TTFT, ms | W3 mean TTFT, ms |
|---:|---:|---:|---:|
| 3 | 2 | 41.85 | 37.71 |
| 7 | 2 | 41.28 | 38.07 |
| 11 | 2 | 44.37 | 41.11 |
| 15 | 4 | 43.59 | 40.32 |
| All | 10 | 42.94 | 39.51 |

Mean warm TTFT fell 8.0%. Aggregate decode was 405.77 and 405.68 tok/s
respectively. This single pair shows no useful decode change. The
remaining cost versus the earlier P12 sample and the extra ABI keep
W3 experimental. See `build/p13/a15/{validation,comparisons_W2_vs_W3}.tsv`.

### Which 513-row reference matches the service?

The choice of reference changes the conclusion. In the Glimmer runner,
`project_swiglu_mlp` uses the dense fused projection through 512 rows.
Above 512, the projection writes FP16 Gate and Up to separate columns,
then `onecat_silu_and_mul_fp16` consumes them with limit zero. That
routine evaluates `silu_f32(g) * u`. The two-part runner also calls the
separate activation when reusing expanded weights. The optional fused
`onecat_gemm_nvfp4` interface instead computes
`(g * u) * __frcp_rn(1.0f + __expf(-g))` in its vectorized epilogue.
This changes both the math instructions and their order.

Use the same layer, activations, weights and suffixes as above. For
each shard and projection, require two identical 463-row calls and
two identical 513-row calls. For 513 rows use the full packed matrix,
including the contiguous Q, gate, K, V columns. Make one test use the
separate Glimmer activation and one use the optional fused interface.
The [per-width counts](results/p13-layer3.csv) include every rank and
width. Each column below counts 45,342,720 FP16 comparisons per build.

| Build | Different vs 463 | Different vs 513, Glimmer | Different vs 513, optional fused |
|---|---:|---:|---:|
| P12 | 134,455 | 5,685,602 | 5,685,760 |
| W2 | 0 | 0 | 1,038 |
| W3 | 0 | 0 | 1,038 |
| W4 | 0 | 1,038 | 0 |
| W5 | 0 | 1,038 | 0 |
| W6 | 0 | 0 | Unmeasured |
| W7 | 0 | 0 | Unmeasured |

W4 starts with W2 and W5 with W3. Both substitute only the fast expression
in the tiled epilogue after separately rounding the two operands. That
removed 206 and 183 differences in the full 463-row comparison against
the fused 513-row result, one count per rank. It introduced those same
differences against the service path. W3 agreed across all 25,602,048
values in the full 463 vs 513 comparison using the service path. Each
of the 1,600 small-row records in each test was finite. These counts
measure repeatability with one implementation and synthetic inputs,
without checking peer reductions, the language head or task accuracy.

The paired short HTTP check confirmed the cost of picking the wrong
reference. W3 and W5 each reproduced IDs and logprobs on 6/6 first vs
repeat pairs. Against the frozen short IDs, W3 matched 6/6 and W5 only
3/6. Builds differed on pairs 4, 5 and 6 at positions 7, 74 and 74
(one-based), respectively. The probability objects differed on all
18 submissions. Exclude W4 and W5 from the candidate. Local evidence
is under `build/p13/a17` (single change), `a18` (fused), `a19` (HTTP)
and `a20` (Glimmer path).

### Crossing 512 in the service

Send the six frozen wide B requests, each three times, to two fresh
64K, TP2, concurrency-one servers. Compare the integrated build
`1edf88fed6` with W3. The first passes computed 599, 915, 1,183,
1,515, 1,863 and 2,143 rows. Repeats computed 7, 3, 15, 11, 7 and 15.
The long tail checkpoint cannot trigger at these prompt lengths.
Both servers kept `ONECAT_PARTS_MIN=1537`.

| Check across six wide prompts | Integrated | W3 |
|---|---:|---:|
| First vs first repeat, all generated IDs | 6 | 6 |
| First vs first repeat, complete logprobs | 0 | 6 |
| Two repeats, both IDs and logprobs | 6 | 6 |
| First vs frozen reference, all IDs | 5 | 5 |

On pair 4, at generated position 74 the integrated build chose ID 73575,
W3 chose 954 and the frozen reference chose 15960. The integrated
response stopped at 75 tokens and W3 reached 128. Exclude this pair
only from cross-build timings. On the other five, mean first TTFT was
512.65 vs 523.44 ms. Across their ten repeats, mean TTFT was 17.43 vs
39.27 ms and aggregate decode was 381.57 vs 385.34 tok/s on 1,248
generated tokens per arm. The experiment measures reproducibility.
It does not rank the answers. See `build/p13/a21`.

### Reusing the ordered projection for Gate-Up

W6 builds on W3. For the tested prompt shape (K = 6,656, N = 19,968)
it stages the combined FP16 output of the ordered projection in the
existing workspace. It then calls the same SiLU and multiply routine
as the service, producing 9,984 columns, and repacks the K16 copy if
requested. There is no new device allocation. An insufficient workspace
leaves the existing path available. Strict PTX passed on 2,717 kernels.
The standalone lab patch is `p13-ordered-gate.patch`, SHA-256
`26d3f63707fa8c8a40fddb4750d509d58827c191aefab4e5c902a4a5470fc3e1`.

Repeat W3, W6, W6, W3 on GPU 0 for each TP2 shard. Use the same
layer-3 inputs, a 256 MiB workspace, one warmup and seven event samples
per shape. Include packing and the output copy in K16 layout. Average
the four medians per build over two passes and two shards.

| Input rows | W3 µs | W6 µs |
|---:|---:|---:|
| 1 | 278.27 | 126.98 |
| 3 | 278.53 | 128.00 |
| 7 | 278.53 | 133.63 |
| 15 | 278.53 | 147.72 |
| 23 | 282.62 | 282.62 |
| 40 | 287.23 | 282.11 |

The two libraries agreed on all 80 shape and rank combinations,
including every checked K16 copy. Supplying prepacked inputs at 9, 15
and 40 rows and a 1 KiB workspace control at 15 rows left the values
unchanged. Repeating the four-projection check gave zero differences
in 45,342,720 suffix values against each of the two service references.
The first checker used the wrong key for the 24 control rows. After
fixing the checker, the same raw file passed all 344 rows.

Repeat the wide HTTP protocol with two fresh servers and the same
lab executable. All 18 responses per arm matched on complete IDs,
probability objects and finish reasons. First vs repeat also matched
on all six requests. Both builds reproduced five frozen sequences.
Use all 12 warm requests for this comparison since the two builds
generated the same 1,504 tokens. Mean TTFT fell from 39.82 to 32.91 ms
(17.4%). Aggregate decode was 380.61 and 379.82 tok/s. Mean first-pass
TTFT was 527.83 and 529.98 ms. This experiment does not establish a
decode or cold-pass gain. See `build/p13/{a22,a23,a24}`.

### Ordered Down and O with peer communication

W7 extends W6 to N = 6,656 with K = 9,984 (Down) and K = 2,048 (O).
It calls the existing ordered projection with one output. In TP2 it
then uses the existing direct push post-processing kernel on the
same CUDA stream to populate the peer mailbox. The small operator
test has no peer. It reproduced the W6 measurements on both shards,
including all 320 suffix comparisons and 24 controls. The host-service
check below includes both GPUs. It checks the final responses without
sampling the mailbox itself. PTX passed on 2,717 kernels with 0 B local
memory. The W7 lab patch is `p13-ordered-row.patch`, SHA-256
`faaed0036c2d3d0332f06d30738fb3dbc62964159b1e46c70e742a395bbc07c6`.

Use fresh W6 and W7 servers. The wide protocol again produced the same
18 complete ID arrays, logprobs and finish reasons across the two
builds. First and warm matched within each arm for all six prompts.
The same five of six passed the separate frozen ID comparison.

| Computed rows | Warm requests per arm | Mean W6 TTFT ms | Mean W7 TTFT ms |
|---:|---:|---:|---:|
| 3 | 2 | 30.14 | 21.74 |
| 7 | 4 | 32.63 | 24.21 |
| 11 | 2 | 35.00 | 28.53 |
| 15 | 4 | 33.97 | 27.83 |
| All | 12 | 33.06 | 25.73 |

The 22.2% decrease concerns warm server TTFT on these requests. The
first-pass means were 526.76 and 529.50 ms. Warm aggregate decode was
379.87 and 379.46 tok/s. Use the paired W6 observation for each
comparison. The two experiments started different processes. The
lab executable is the same `03b5c71fc8a7` build as W2. The CUDA libraries
were built with the same interface and digest prefixes `a6f9bf7574c2`
and `0939273bafb9`. See `build/p13/{a25,a26}`.

### All forty computed widths in the service

Replay the same synthetic chat request after two different cache
histories. Compare first pass and reuse **within each build** before
comparing builds. Use the BASE executable and library from
`75dc5f2de5` and the W7 pair identified above. The W7 executable
uses the same base revision and its library uses `1edf88fed6` plus
the lab changes. The intervening scheduler change concerns long
histories and cannot affect these lengths. Keep the 1,537 threshold,
65,536 context, one client and eight slots. Use greedy non-streaming
requests with seed 42, thinking enabled at high effort, token IDs
and five logprob alternatives.

The [width table](results/p13-widths.csv) uses one observation per
**measured** width in each build. The 40 inputs have 577–616 tokens.
The first two start with zero hits. The rest share 32 template tokens.
Every first pass computes more than 512 rows. Every selected replay
reuses 576 tokens.

| Rows computed on replay | How to prime the cache | Mean BASE TTFT ms | Mean W7 TTFT ms |
|---:|---|---:|---:|
| 1 | Cache a 589-token extension, then return to the frozen 577-token request | 13.65 | 20.85 |
| 2–8 | Repeat the request immediately | 14.34 | 22.34 |
| 9–16 | Repeat the request immediately | 18.81 | 27.55 |
| 17–40 | On a separate server, use a 590-token primer with the same first 576 tokens | 29.67 | 40.35 |
| 1–40 | Equal weight per width | 24.41 | 34.15 |

An immediate repeat of the 577-token request actually hits 560
tokens and computes 17. The turn delimiter at index 574 puts the
turn boundary at `floor(575 / 16) * 16 = 560`. The longer conversation
places a boundary at 576. Both builds then compute exactly one row
on the original request. Its SHA-256 matches the first-pass request.
The raw immediate-repeat measurement remains in the review kit.

The two-token cap exposes a common chat opening. Both builds returned
IDs `328, 19669` throughout. Compare all fields of the logprob object,
including the alternatives at both positions.

| First pass vs replay | BASE | W7 |
|---|---:|---:|
| Same generated IDs | 40/40 | 40/40 |
| Same logprobs for the chosen tokens | 39/40 | 40/40 |
| Same five candidate strings in the same order at both positions | 29/40 | 40/40 |
| Same complete logprob object | 0/40 | 40/40 |
| Different logprobs among candidates common to both lists | 310/397 | 0/400 |

Each top-five list contained distinct strings. The largest BASE
absolute logprob difference for a chosen token was 1.91e-6. For a
shared candidate it was 0.23046875 at 31 rows. The two builds had
different logprob objects at all 40 widths even on the first pass.
W7 improves repeatability and changes the distribution. First-pass
TTFT averaged 284.31 ms on BASE and 286.00 ms on W7.

### Longer generations on eight widths

For [eight requests](results/p13-generation.csv), change just the
output cap to 96 and set the thinking budget to 48. Run fresh servers
at widths 2, 8, 9, 16, 17, 24, 31 and 40. Keep the primers unchanged.
There were 32 measured responses and eight primers. Each of the eight
requests produced a distinct ID suffix after the opening two tokens.
Five stopped at 59 tokens. Widths 2, 31 and 40 hit the cap at 96.
This gives 583 generated tokens per set of eight. Every response
had nonempty visible content.

The ID arrays, parsed messages and finish reasons matched across both
histories and builds. The full logprob objects matched on replay for
0/8 on BASE and 8/8 on W7. They differed across builds for all eight.
Mean replay TTFT was 22.50 and 32.12 ms respectively. These are
single measurements per cell and do not establish a quality gain.

Keep the strict top-five warnings. The server reported budget
enforcement in all 32 responses. At zero-based position 51 each
returned just `<|eom|>` (ID 200007) with logprob 0. The other
2,300 positions had five entries each. Equality includes the
singleton positions. An early analyzer also expected eight extra
immediate repeats for widths served by separate primers. The actual
schedule contains 40 calls. Rechecking the raw responses against
the frozen requests resolved that counting error.

Use the `replay-widths` clients in the review kit. Local sources are
`build/p13/a28/results3`, `build/p13/a29/results` and
`build/p13/a30/results`. The first two attempts at the short test
ended on a client timer conversion error and the unexpected 17-row
repeat. The short table uses only the fresh complete run and the
separate one-row replay. The W7 patch remains outside the candidate.

## Reusing edited histories

A cached chat can end a token page later than the point where the next
edit starts. A 16-token page boundary is reusable only when both global
KV and its matching sliding-window state are available. An answer of
39–46 tokens also consumes a state slot. A six-token simulation missed
that pressure.

For a long hit of at least 8,192 tokens, with eight or more prefix slots,
allow the existing earlier-page save even if there is no new periodic
checkpoint. Keep the EOS and turn-boundary checks. If there is room,
save both pages. With a tight pool, replace only a lone unshared replay
with the preceding page at low priority. Leave forks, other targets and
small pools protected. The number of slots and the eviction policy stay
the same. The additional rule is restricted to tail snapshots.

### Paired HTTP replay

Start a fresh single-client 256K server per binary and sequence.
Keep the P12 library fixed and change only the scheduler. Use temperature
0, seed 42, no thinking, non-streaming, a 192-token output limit and
`return_token_ids=true`. Compare the expected visible retrieval answer
exactly, require a normal stop and compare every generated ID with P12.
Verify the templated input lengths with `/tokenize` before generation.

Start with 16,388 or 65,668 tokens, replace the last 16 and append
1,136 at each of four edits. Each edit grows the request by 1,120.
The longest common prefix ends four tokens past a page. Thus even the
best possible page hit leaves 1,140 tokens to process. Repeat the final
prompt once in the longer sequence, then revisit the first in both.

| First length | Binary | Hits on the four edits | Rows computed | Sum of prefill s | Sum of TTFT s | Sum of HTTP s |
|---:|---|---|---:|---:|---:|---:|
| 16,388 | P12 | 16368, 16368, 17488, 18608 | 7,920 | 3.085 | 3.085 | 3.813 |
| 16,388 | Patched | 16368, 17488, 18608, 19728 | 4,560 | 1.907 | 1.908 | 2.617 |
| 65,668 | P12 | 65648, 65648, 66768, 67888 | 7,920 | 3.765 | 3.767 | 4.734 |
| 65,668 | Patched | 65648, 66768, 67888, 69008 | 4,560 | 2.300 | 2.301 | 3.303 |

The patch avoided 3,360 rows per chain. Total prefill time fell by 38.2%
and 38.9%. The cause is reduced recomputation. New-row throughput did
not increase. The four edits generated 174 and 163 tokens respectively.
Measured decode throughput was 240.6 → 246.9 and 169.6 → 163.8 tok/s.
Each sequence ran once per arm, so neither difference establishes a
decode trend. Cold prefill took 5.725 → 5.715 and 25.854 → 25.862 s.

All **13/13** patched responses matched P12 token for token. Revisiting
the first prompt retained 16,384 and 65,664 hits in both arms. There is
a tradeoff on the immediate exact repeat at length 70,148. Hits fell
from 70,144 to 70,128, increasing TTFT from 21.45 to 36.30 ms. A workload
dominated by exact repeats may prefer the original policy. The smallest
sampled free VRAM across the four launches was 295 MiB on each GPU.

### Regression and reproduction

The CPU test models delayed answer saves. Stock lost edited hits on
turns 3–5. An early trial also replaced a protected fork at 19,744 with
19,728. The regression for that case fails if the shared-target guard
is removed. Both tests now pass, including the prior 3-slot and 8-slot
131K controls. The engine library passed 360 tests with six ignored,
and its library Clippy check passed with warnings denied.

```bash
cargo test --manifest-path crates/Cargo.toml --locked -p onecat-engine --lib tail_snapshot
cargo clippy --manifest-path crates/Cargo.toml --locked -p onecat-engine --lib -- -D warnings
```

Local evidence uses executable prefixes `7911e62ffcc3` and `f9eb3521f1c0`.
The comparison files are `build/p13/b04/compare-{short,holdout}.json`.
The local runner reuses the fixed P11 retrieval sequence and constructs
the holdout from record boundaries 6649, 6761, 6873, 6985, 7097, 7097,
6649 of the P9 input. From the control checkout with these fixtures,
choose unique output labels on each run.

```bash
for mode in short holdout
do
  bash build/p13/b04/run.sh --bin crates/target/release/onecat --label base2 --mode "$mode"
  bash build/p13/b04/run.sh --bin build/p13/b08/bin/onecat --label test2 --mode "$mode"
done
```

## Long-context attention

On GPU 1, use causal INT8 D128, 16 query heads, one local KV head,
16-token pages, no sliding window and a 256 MiB workspace. For each
alternative run control, change, change, control. Use one warmup per
shape and the median of five CUDA event intervals per run. The table
adds the times for 1,792 and 2,304 query rows at KV length 262,144,
averaging the two runs per side. This sum estimates the two launches
of one global layer. It excludes the rest of the model and TP overlap.

| Change to the P12 kernel | Control ms | Trial ms | Extra time | Same FP16 bits |
|---|---:|---:|---:|---|
| Unroll QK by 8, compute shared-memory offsets inline | 136.07 | 140.47 | 3.23% | Yes |
| Unroll PV by 4 | 136.24 | 146.94 | 7.86% | Yes |
| Unroll PV by 2 | 136.93 | 149.76 | 9.37% | Yes |
| Replace the two mask specializations with a runtime branch | 135.85 | 169.36 | 24.67% | No |
| Pack pairs of shared P stores and reads | 135.80 | 138.90 | 2.29% | Yes |
| Load Q in pairs of fragments | 136.04 | 135.94 | −0.07% | Yes |
| Shift odd probability rows by four FP16 values | 135.91 | 136.44 | 0.39% | Yes |

We reject all seven changes. The first three preserved the output bits
on the two shapes above, the same query lengths at KV 131,072 and a
4,096-row control at KV 262,144. The runtime branch changed some values
on every shape, with peak absolute difference 1.91e-6. No nonfinite
values were observed. The local repro is
`bash build/p13/b02/run.sh qk8 pv4 pv2 vis` with its private builds.
Each run checks the loaded shared object. The original raw records
are in `build/p13/b02/logs`. The paired P and Q variants used the same
five shapes and preserved every bit. The compiler already paired the
Q loads in the baseline. The 0.07% change is within run variation.
Reproduce those checks with `bash build/p13/b10/run.sh a b` on the
local build.

The last variant uses four of the eight padding elements on odd rows
so each warp's half2 store addresses 32 different shared memory banks
instead of 16. It preserves bits on all five shapes. In the INT8
kernel, static 128-bit shared loads fell from 88 to 40 while 64-bit
loads increased from 306 to 402. The measured time includes both
effects. See `build/p13/b15/logs/trial`. The 65K contiguous append
measured 1,363.3 tok/s on P12 and 1,355.3 on the integrated candidate.

### Two to four short appends in one prefill step

The 256K trial below exposed a 596.6 ms first-token delay on two
requests with only 16 uncached tokens each. A single request can use
the optimized D128 prefill kernel. A batch of two fell through to the
general kernel. The new dispatch recognizes equal query lengths using
`num_seqs × max_q_len == num_tokens` and launches the existing kernel
once per sequence on the same stream. Each launch has its own Q/output
offset, table row, sequence length and query offsets. It reuses the
workspace in stream order. The batch and its decode scheduling stay
intact. The parent applies the output gate once.

The guard covers causal global attention, INT8 KV, D128, 16 query heads,
one local KV head, 2–4 sequences, 9–32 query rows per sequence and
maximum KV length at least 8,192. A mixed query length, sliding window,
small decode or unsupported layout keeps the original path.

Single V100, synthetic paged input, two warmups and the median of five
CUDA events per case. These are **one global layer** in milliseconds.

| Query rows | KV length | P12 batch | Patched batch | Reference for exact FP16 match |
|---|---:|---:|---:|---|
| 2 × 9 | 8,192 | 1.130 | 0.113 | Two serial calls |
| 2 × 32 | 8,192 | 1.143 | 0.136 | Two serial calls |
| 2 × 16 | 65,536 | 11.959 | 0.337 | Two serial calls |
| 2 × 16 | 65,536 and 32,768 | 10.410 | 0.274 | Two serial calls |
| 2 × 16, shared | 65,536 | 10.373 | 0.336 | Two serial calls |
| 4 × 16 | 65,536 | 10.366 | 0.671 | Four serial calls |
| 2 × 16 | 262,144 | 41.860 | 1.055 | Two serial calls |
| 16 and 15 | 65,536 | 10.418 | 10.409 | Original batch |
| 2 × 16, SWA 2048 | 8,192 | 0.296 | 0.297 | Original batch |
| 2 × 8 | 8,192 | 0.052 | 0.052 | Original batch |

All seven eligible batches matched their serial controls at the same
descriptor maximum KV length. The original general path has a different
reduction order. At 262,144, 33,661 of 65,536 FP16 elements changed
relative to P12 with maximum absolute difference 1.91e−6. The largest
difference over the seven cases was 7.63e−6. The three controls matched
P12 bit for bit. The local records are in `build/p13/b05/logs/run`.

The new gated regression uses lengths 8,192 and 8,065, shuffled block
tables and independent query starts for both serial calls. The original
batch differed in 30,291 of 65,536 values. The patched batch matched
exactly. The gate also changed the output as required. Both the focused
case and the default D128 suite passed with the rebuilt library. Its
strict PTX audit reported 2,715 kernels, zero failures and zero local
memory. To reproduce with an isolated SM70 build in `build/cpp`, run

```bash
cmake --build build/cpp --target test_prefill_d128 -j6
LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}" build/cpp/test_prefill_d128 batch
ctest --test-dir build/cpp -R '^test_prefill_d128$' --output-on-failure
```

### Distinguishing batched prefill from batched decode

On a C2 server, warm a 32,768-token retrieval request. Repeating it
hits 32,752 and computes 16. Simply starting two HTTP requests together
produced about 20 ms of prefill per request on both builds in four
pairs per arm. Both requests decoded together. This observation alone
cannot tell how the scheduler grouped their prefills.

For a second experiment, log only the dispatch shape in both libraries.
In the simple pair each rank saw 26 global single-sequence calls. For
each of three further pairs, send an unrelated one-token-output request
70 ms ahead to keep the engine busy while the pair arrives. Each rank
then saw exactly 13 two-sequence calls with 32 total query tokens,
maximum query length 16 and KV length 32,768. Each pair recorded
102 sequence rounds and 51 speculative batch rounds on both arms.

| Mean of three coalesced pairs | P12 | Patched |
|---|---:|---:|
| Server prefill per request, ms | 119.29 | 44.58 |
| Server TTFT per request, ms | 119.56 | 44.74 |
| Client wall time per pair, ms | 1,389.64 | 1,318.87 |

All 76 generated IDs matched the serial control on each request.
Server TTFT excludes part of the wait behind the earlier request. The
HTTP time includes that delay and generation. The earlier requests
varied from 1,113 to 1,137 tokens across arms, so a fixed-input run is
needed for a tighter estimate. See `build/p13/b06` and
`build/p13/b09/out-{A,B}`. The 256K application delay has only been
measured on P12. No patched 256K HTTP timing is inferred here.

### Matched 32K replay on the integrated build

Remove the dispatch logging. Keep each request byte-identical across
three fresh servers and verify the library actually mapped in each
process. The three earlier requests use 1,126, 1,134 and 1,106 tokens
in that order, with a 70 ms lead and an output limit of one. Submit
the same 32,768-token request twice in parallel after each lead. A
separate pair runs with no lead. Every warm hit is 32,752 tokens.

| Executable / SM70 library | Cold prefill s | Simple pair TTFT ms | Pairs behind earlier work, prefill ms | TTFT ms | HTTP ms per group |
|---|---:|---:|---:|---:|---:|
| P12 / P12 | 11.869 | 20.01 | 119.34 | 119.52 | 1,388.38 |
| P12 / P13 | 11.918 | 19.97 | 44.67 | 44.86 | 1,319.96 |
| P13 / P13 | 11.906 | 19.97 | 45.36 | 45.55 | 1,318.53 |

The last three columns average six requests or three groups per
configuration. Each group ran 102 sequence rounds in 51 speculative
batch rounds with zero preemptions. The integrated server cut mean
TTFT by 61.9% and group wall time by 5.0%. Changing just the library
reproduced the gain. The uninstrumented run has no kernel shape trace,
so the earlier instrumented run supplies the direct batching evidence.
The simple pair and the single cold pass show no clear speedup.

All 30 retrievals returned the expected answer, a normal stop and
the same 76 generated IDs. The nine one-token lead requests are
excluded from retrieval scoring. The local runner is
`build/p13/b14/run.sh`. Inspect `comparison.json` in that directory
for input hashes and per-arm checks, and `out-{A,B,C}/summary.json`
for raw timing, cache hits and status deltas.

The [per-request data](results/p13-http.csv) include these 30 requests,
24 from the corrected four-client run, 14 from the two 256K edit runs
and 18 from the two-client comparison. The one-token lead requests are
excluded.
The ID digest hashes the decimal IDs joined with commas, without
whitespace or a final newline. Group wall time, sampled peaks, rounds
and preemptions repeat for each request in the group. Count these
once per concurrent group. For `c11` the first four requests run serially
even though they occupy a single group in the table. For `c12` and
`c16` each serial row has its own elapsed time and counter deltas.

For `c02` and `c20`, A, B and C have different inputs from the
four-client experiment. Use the history letters within an experiment.

## Concurrent decode and KV capacity

Each global KV page holds 16 tokens. On each rank its 13 global layers
need `13 × 2 × 16 × (128 + 4) = 54,912` bytes including INT8 scales.
The 39 sliding layers and drafter use separate rings and saved tails.
The ranks hold different slices of the same tokens. Use the smaller
rank capacity once. All resident counts below exclude one dummy page.

| Model input | Concurrency | Prefix slots | Context | Fixed bytes/rank | Usable pages | Shared tokens | Full contexts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source | 2 | 8 | 262,144 | 737,430,144 | 32,853 | 525,648 | 2 |
| Source | 4 | 8 | 247,616 | 929,326,464 | 29,630 | 474,080 | 1 |
| Existing TP2 pack | 4 | 8 | 262,144 | 929,326,464 | 29,359 | 469,744 | 1 |
| Source | 4 | 4 | 262,144 | 800,731,008 | 31,700 | 507,200 | 1 |

At concurrency 2 the server reports a planned 33,135 pages. It actually
allocates 32,854 and exposes 32,853. Two independent 262,144-token
sequences would require 32,768 pages. The margin of 85 pages is 1,360
tokens **inside the allocated pool**. Device-wide free memory is a
different measurement. One active ring adds 385 × 249,216 bytes per rank.
Each prefix slot adds 129 × 249,216 bytes per rank.

### Short HTTP control

Use temperature 0, seed 42, high reasoning effort, a thinking budget of
256 and a 384-token output limit. Send different retrieval prompts singly,
then simultaneously and in reverse order. Read `/v1/1cat/status` before
and after each group. Subtract the two readings of `speculative.rounds`
and `speculative.spec_batch_rounds`. Poll `requests.running` during the group.

| Context | Warm requests | Peak running | Sequence rounds | Batch rounds | Pair or group wall time, ms |
|---:|---|---:|---:|---:|---:|
| 262,144 | A B | 2 | 39 | 22 | 443.5 |
| 262,144 | B A | 2 | 39 | 22 | 430.4 |
| 247,616 | A B C D | 4 | 80 | 22 | 630.2 |
| 247,616 | D C B A | 4 | 80 | 22 | 614.2 |

Each prompt was 169 tokens and hit 160 on repeat. All these responses
returned the expected visible answers and the same completion lengths
as their serial controls. The streaming client recorded request IDs.
It cannot establish equality of generated token IDs. The serial controls
had fewer hits, so these timings do not estimate concurrency speedup.
The first client failed while summarizing an array. The table uses the
corrected, successful rerun. Local evidence is in
`build/p13/c01/out-c2-256k-v2` and `build/p13/c01/out-c4-247616`.

The strict source-model launch at concurrency 4 rejected 262,144 before
weight load with a ceiling of 247,616. The second row in the allocation
table comes from explicitly asking for that smaller value.

### Strict launch and generated IDs

We repeated the test without streaming to capture every generated token
ID. All 28 concurrent completions returned the expected answer, stopped
normally and matched their own serial controls token for token. Each
warm request hit 160 of 169 prompt tokens. The four serial completions
contained 93, 110, 93 and 85 tokens. Each row below uses 262,144 as the
server limit. Counts are per group.

| Input and slots | Requests per group | Groups | Peak running | Sequence rounds | Batch rounds | Group wall time, ms |
|---|---:|---:|---:|---:|---:|---|
| Source, 8 | 2 | 2 | 2 | 39 | 22 | 444.0, 443.6 |
| TP2 pack, 8 | 4 | 3 | 4 | 80 | 22 | 627.0, 622.8, 630.4 |
| Source, 4 | 4 | 3 | 4 | 80 | 22 | 648.8, 634.1, 628.2 |

P12 source preflight runs before the pack cache lookup. With 6 slots it
also refused 262,144, reporting a ceiling of 260,768. The explicit TP2
pack includes DFlash-2, so omit the external draft directory. Holding
concurrency and the context limit fixed, freeing four prefix slots
released 128,595,456 bytes per rank and gained 2,341 pages or 37,456
tokens. This trades away saved histories. Even the larger pool falls
17,088 tokens short of two independent full contexts at concurrency 4.

Use the serving path for these comparisons. The P12 `plan` command
uses the graph-enabled reserve and lacks the serving switch
`--no-cudagraph`. With 8, 6 and 4 slots the plan command reported
137,872, 151,008 and 164,160 tokens respectively. None of the launches
used `--no-strict`.

The original local runner below takes a new output label, port, concurrency,
slots, profile size, context limit and input mode. Each directory contains
`server.log`, `results.json`, `comparison.json` and `samples.tsv` on success.

```bash
bash build/p13/c03/run.sh repeat-pack 18234 4 8 256 262144 pack
bash build/p13/c03/run.sh repeat-s6   18235 4 6 256 262144 raw
bash build/p13/c03/run.sh repeat-s4   18235 4 4 256 262144 raw
bash build/p13/c03/run.sh repeat-c2   18236 2 8 256 262144 raw
```

### Allow a real pack to settle the source estimate

The source estimate and the pack describe the same request at different
stages of startup. P12 treated 247,616 as final before checking the pack.
With the patch, only an unpacked Muse-Glimmer input may proceed beyond
that estimate. The upper bound uses the smaller of a planned KV page
and a page of main-model layers without draft overhead. It still reserves
one dummy page and respects the index limit. The estimate is a warning.
The packed-model check and the final resident check can still refuse.

| Requested context | Stage reached, concurrency 4 and 8 slots | Observed result |
|---:|---|---|
| 262,144 on P12 | Source | Rejected at 247,616 |
| 262,144 with fix | Loaded, chunk 4,096 | 29,359 pages, 469,744 tokens |
| 524,288 with fix | Loaded, chunk 1,024 | 41,760 pages, 668,160 tokens |
| 670,000 and 1,048,576 with fix | Pack cache hit | Both refused at 612,992 |
| 16,777,216 with fix | Source | Refused at 4,735,184 before packing |

The 524,288 launch was a surprise. When the estimate cannot hold one
sequence, the planner tries smaller chunks, halving while capacity
increases. The actual chunk changed even though the CLI still requested
4,096. The higher context limits were startup checks only. A successful
launch cannot establish long-context accuracy or throughput.

With the fix at 262,144, all 12 concurrent responses reproduced their
serial answer and generated IDs. The three groups each reached four
running, zero sampled waiting, 80 sequence rounds and 22 batch rounds.
Group wall times were 627.5, 611.6 and 626.3 ms. Minimum sampled free
VRAM was 367 MiB per rank. No prefix slots were traded away to launch.

For a portable CPU regression run the following from the checkout.
Removing the capacity change alone fails the new test at 1,362,736 vs
1,362,720 tokens on a synthetic device. The updated test passed with
the default and with the SWA ring disabled. All 117 plan tests passed.

```bash
cargo test --manifest-path crates/Cargo.toml --locked -p onecat-plan --lib
ONECAT_GLIMMER_SWA_RING=0 cargo test --manifest-path crates/Cargo.toml \
  --locked -p onecat-plan --lib raw_glimmer_strict_context
```

To reproduce on hardware, start the P12 256K profile with the patched
binary, the source model, eight slots and `--max-concurrency 4`. Keep
strict checking enabled. Compare the runtime, resident and speculative
counters with the explicit TP2 pack above. The isolated local launcher
uses `bash build/p13/c06/run.sh repeat-raw 18247 4 8 256 262144 raw cand 1`
from the control checkout. See `build/p13/c06/out-a2-cand-raw-262k`.

### Two different long histories in the same allocation

The strict P12 server with concurrency 2 and eight prefix slots kept two
distinct long histories resident and decoded them together. We prefetched
the two histories sequentially. The test exercises simultaneous hot
requests and does not establish simultaneous cold-ingestion throughput.

Use one fresh process. A and B share a six-digit retrieval key and
196,605 prompt tokens. C has a different key and shares only 149 prompt
tokens with B. The tokenizer located each key at token index 49,153.
Temperature is 0, seed 42, high reasoning, thinking budget 64 and
maximum output 256. B and C each reserve exactly 262,144 positions
including output. Each actually used 261,888 + 76 = 261,964 positions.
All **9/9** responses stopped normally with the exact requested key.
The 76 generated IDs, including reasoning, matched the appropriate serial
response for every paired request.

| Serial pass | Input tokens | Hit | Newly computed | Prefill s | New tok/s | TTFT s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, cold | 196,608 | 0 | 196,608 | 99.793 | 1,970.2 | 99.795 | 71.8 |
| B, append | 261,888 | 196,592 | 65,296 | 47.897 | 1,363.3 | 47.903 | 70.0 |
| C, different history | 261,888 | 0 | 261,888 | 147.721 | 1,772.9 | 147.723 | 76.0 |

The B hit is the full common prefix rounded down to a page. Its
13 unaligned positions explain the extra work beyond the changed suffix.
Further gains here require faster processing of the new rows.

Every paired prompt hit 261,872 and computed 16 tokens. Poll status every
150 ms during pairs. Peak running was 2, peak sampled waiting was 0 and
no preemptions were recorded. Sequence and batch counts are deltas.

| Pair in submission order | TTFT per request, ms | Wall ms | Sequence / batch rounds | Min sampled free pages | Output tok/s incl. TTFT |
|---|---|---:|---:|---:|---:|
| B + B | 596.6 / 596.6 | 1,882.3 | 104 / 52 | 16,474 | 80.8 |
| C + B | 34.0 / 26.2 | 1,406.2 | 105 / 55 | 116 | 108.1 |
| B + C | 29.3 / 53.0 | 1,400.8 | 105 / 55 | 116 | 108.5 |

The different histories used up to 32,737 of 32,853 pages. The
116-page low point leaves 1,856 tokens inside that pool. The shared
history used about half as many pages. Aggregate rates divide the 152
generated tokens by group wall time. The two same-history requests
showed unexpectedly high prefill latency despite full-page hits. One
observation per ordering cannot isolate the effect of request timing.

The run took 312 seconds including startup. Minimum sampled free
VRAM was 325 MiB on each GPU. Minimum host MemAvailable was 30,587,228
KiB and maximum swap use was 13,864,244 KiB. The host values include
other processes. No resource threshold was used to terminate a run.

Reproduce locally with the original frozen A/B input and a fresh output
name. The isolated client validates the three token counts and prefix
lengths through `/tokenize` before starting inference. It saves per-group
status snapshots, raw responses and timing samples. The original
`build/p13/c02/out-p13final` passed 277 harness checks. The number of
independent HTTP responses is nine.

```bash
bash build/p13/c02/run.sh --name repeat-full \
  --frozen-dir "$PWD/build/p12diag/p0/limit256" --root "$PWD" --port 18233
```

For an independent reconstruction, generate word indices by applying
xorshift32 (left 13, unsigned right 17, left 5) and taking each unsigned
result modulo 24. The ordered vocabulary is
`cat dog sun red big run top map box cup pen hat bed car bus toy day man new old low hot wet sit`.
Use seed `0x5eed2561` for A/B and `0xc02c0de5` for C. Join words with
single spaces and lines with one newline. A has 49,000 words, the
line `archive code XXXXXX recorded.`, 147,428 words and the line
`The archive code is the only six digit code in this passage. Reply with only the archive code`.
B appends 65,266 more words and the line
`Read the passage again. Reply with only the archive code.`
C follows B's recipe with its own six-digit key. Use a single user
message, non-streaming chat and `return_token_ids=true`. Use the order
A, B, B+B, C, C+B, B+C on one server. Generate new keys for new tests
and verify against the requested key, never a hard-coded expected ID.

### Matched two-client run on the integrated candidate

Repeat the P12 protocol at `1edf88fed6` with the candidate SM70 library.
Check the hash of each input before and after tokenization, verify
the mapped library and keep the same request order. Preflight required
no changes. The first attempt stopped before server startup because
sourcing `common.sh` overwrote the client script directory variable.
The launcher now keeps that path separate. Only one inference run was
performed for this arm.

All nine requests reproduced every generated ID of the corresponding
P12 response, the exact retrieval answer and the normal stop. Both
arms passed the 277 client checks. Each B or C warm response had 16
uncached tokens. The hit and miss counts for every request matched.

| Pass | P12 prefill s | Candidate prefill s | P12 new tok/s | Candidate new tok/s |
|---|---:|---:|---:|---:|
| A, cold 192K | 99.793 | 100.357 | 1,970.2 | 1,959.1 |
| B, 65,296 computed | 47.897 | 48.179 | 1,363.3 | 1,355.3 |
| C, cold near 256K | 147.721 | 148.698 | 1,772.9 | 1,761.2 |

All three prefill measurements were 0.6–0.7% slower in this one
comparison. The 1,600 tok/s extension target remains open. The earlier
near-tail edit benefit cannot be applied when the rows are new.

| Pair | Candidate TTFT ms | Group wall ms, P12 → candidate | Candidate sequence / batch rounds | Minimum free pages |
|---|---:|---:|---:|---:|
| B + B | 28.7 / 27.1 | 1,882.3 → 1,346.5 | 104 / 52 | 16,474 |
| C + B | 34.8 / 58.5 | 1,406.2 → 1,412.7 | 105 / 55 | 116 |
| B + C | 28.1 / 51.6 | 1,400.8 → 1,400.9 | 105 / 55 | 116 |

Each pair reached two running requests with zero sampled waiting and
zero preemptions. The first pair in P12 recorded 32-token GPU steps.
The candidate's 150 ms status samples missed its brief prefill. These
observations cannot establish identical batching for B + B. Use the
instrumented and matched 32K controls for attribution. The two orders
with distinct histories show no material wall-time gain.

The candidate retained the same 32,853 pages with a low point of 116
free pages, equivalent to 1,856 token positions. GPU free memory
reached 325 MiB per card, host MemAvailable reached 31,216,424 KiB
and swap use peaked at 15,227,240 KiB in the samples. The 313 s run
includes startup. See `build/p13/c20/out-p13c20b` and the portable
`replay-two` workload. The fixed inputs are synthetic.

### Four active clients and the cost of retaining edit points

Use the preflight fix alone with the P12 scheduler and library.
Request exactly 262,144 tokens per context, four active clients, a
fresh process for each row and fixed block size 16. The usable token
pool is shared across clients. It excludes the allocator's reserved
page. Four separate full windows would require 1,048,576 tokens.

Warm four 169-token retrieval histories separately and run three
groups of four requests. All 72 concurrent responses matched the
corresponding serial IDs and answers. Each group reached four running
requests with 80 speculative sequence rounds in 22 batch rounds.
On the same server run the 16,388-token retrieval, its 17,508-token
edit and the original request again. All 18 responses had identical
generated IDs for this retrieval sequence. Each revisit hit 16,384.

| Prefill chunk | SWA slots | Usable KV pages | Shared tokens | Free SWA slots after four histories | Cold prefill ms | Edit hit | Edit prefill ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 8 | 29,359 | 469,744 | 0 | 5,742.90 | 8,192 | 3,403.71 |
| 3,072 | 8 | 35,631 | 570,096 | 0 | 5,896.04 | 8,192 | 3,430.15 |
| 2,048 | 8 | 41,140 | 658,240 | 0 | 6,124.48 | 8,192 | 3,599.88 |
| 3,072 | 12 | 33,289 | 532,624 | 3 | 5,861.99 | 8,192 | 3,438.92 |
| 3,072 | 16 | 30,947 | 495,152 | 7 | 5,866.87 | 16,368 | 469.58 |
| 2,560 | 16 | 33,702 | 539,232 | 7 | 6,013.68 | 16,368 | 473.46 |

At fixed chunk 3,072 the extra four slots from 12 to 16 cost 2,342
global pages. With 12 slots the cold request filled the remaining
three slots and recorded one eviction. With 16 it left two slots
free and recorded no eviction. The next edit computed 1,140 rows
instead of 9,316. More global KV alone could not restore that hit.

Reducing the chunk to 2,560 recovered 44,080 global tokens and kept
the edit hit. This left 14,944 positions beyond two full windows.
Against 4,096 and eight slots, this two-setting tradeoff reduced edit
prefill time by 86.1% and raised the cold time by 4.7% in one pass.
The 2,048 and eight-slot run had the largest pool. It still could
not fit three independent full windows. These measurements apply to
this model, TP layout, allocation and warmup history.

Local runs use `build/p13/c08`, `c09` and `c10` for 8, 12 and 16
slots respectively. See each `out-c*/status-end.json` before retrieval,
`results.json`, `comparison.json` and `retrieval-summary.json`.
The capacity figures are startup measurements. The two independent
near-full histories above used concurrency 2, chunk 4,096 and eight slots.

### Four distinct 16K histories on the integrated executable

Keep chunk 2,560 and 16 slots. Change only the SM70 library. Both
launches reported 539,232 usable positions. Each pair of 16,384-token
histories first differed at index 149 and had a separate retrieval
key. First finish one HTTP request at a time. Submit the four warm
requests together in forward order, then reverse order. Put a
1,673-token or 1,708-token lead request 70 ms ahead of each group.

| SM70 library | Serial sequence / batch rounds | Warm sequence / batch rounds per group | Mean warm TTFT ms | Mean HTTP ms per group |
|---|---:|---:|---:|---:|
| P12 | 197 / 197 | 195 / 52 | 90.58 | 1,730.86 |
| P13 | 197 / 197 | 194 / 51 | 57.88 | 1,686.47 |

Each serial launch followed completion of the previous request,
with peak running one. Each warm group hit 16,368 tokens per request,
reached four running and had no preemptions. Up to four waited
behind the lead request. The TTFT reduction was 36.1% and group wall
time fell 2.6%. Group wall time starts on submission of the four
retrievals. It includes their wait and generation.

The first harness used `Promise.all` even in a group labeled
`serial-warm`. Its four launches were within 1 ms of each other.
Keep those data as concurrent cold requests only. The table uses the
corrected run in `build/p13/c11/out-{A2,B2}/summary.json`. Including
the earlier `out-{A,B}`, all 48 retrievals stopped with the correct
key and exactly the same 76 generated IDs per history. The lead
requests are excluded.

### A long shared prefix with an edit near the end

Keep the four-client configuration. Each input has 261,888 tokens
plus a reservation of 256. Four distinct retrieval facts occur after
a common prefix of 260,837 tokens. The best possible page hit is
260,832. Use the xorshift generator above for a single four-line
message. Use 260,684 words with seed `0x13c42600`, one retrieval
fact, 1,024 words from a separate seed in `0x0c120001` through
`0x0c120004` and the same final instruction as A above. Check the
lengths, six pairwise common prefixes and distinct keys first.

On `75dc5f2de5` the first cold request took 151.741 s of prefill.
The next request hit only 196,608 and computed 65,280 rows in
49.253 s. Both returned the exact key and 76 generated IDs each.
The short-test guard ended the run after that second request.
This sample provides no four-client result at this length.

After the first request, 11 of 16 SWA slots were free, with two
endpoints, three periodic states and zero evictions. The coarse
planner divides 16 slots among four documents and reserves one of
the four for replay. The base interval of 8,192 doubles until no
more than three periodic checkpoints fit. At this length it reaches
65,536, leaving checkpoints at 65,536, 131,072 and 196,608. All
three precede the edit. The replay endpoint follows it. This
explains the extra 64,224 computed rows relative to the page limit.
See `build/p13/c12/out/{preflight4,summary}.json` and the status
snapshots after A and B.

### Keep one more state when the periodic grid misses the edit

Commit `1edf88fed6` can save a low-priority SWA state one prefill chunk
before the end, rounded down to a KV page. It uses spare slots after
reserving planned checkpoints, space for other requests and answers.
The previous replay stays intact. The candidate needs a full base
interval since the previous boundary, the usual gap before replay,
and room under the existing per-prompt cap. It skips recognized
turn endings, disabled retention and non-tail scheduling. Recording a
tail does not introduce a new chunk boundary.

In the scheduler test the first C4 fork originally hit 196,608. Two
later forks already reached 260,832 because the first edit established
a shared boundary. Only the first fork needs this extra checkpoint.
Two early controls caught 17 targets with a 16-target cap and a
112-token gap with a 256-token minimum. The final patch reuses both
planner limits. The `coarsened_tail` tests cover all three regressions,
exact revisits and a normal 192K append. The final engine suite passed
362 tests, with six existing ignores. See `build/p13/{c14b,c14c,c17}`.

Repeat the same 256K retrievals with only the Rust executable changed.
All four request hashes and the loaded CUDA library matched the first
run. Use the first serial request per history as the reference.

| Pass | Hit | Computed | Prefill s | Server TTFT s | HTTP s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| A, cold | 0 | 261,888 | 151.777 | 151.780 | 152.895 | 67.6 |
| B, first edit | 259,328 | 2,560 | 2.063 | 2.064 | 3.097 | 73.0 |
| C, second edit | 260,832 | 1,056 | 0.912 | 0.914 | 1.955 | 72.3 |
| D, third edit | 260,832 | 1,056 | 0.912 | 0.913 | 1.965 | 71.5 |

B avoided 62,720 computed rows. Its prefill time fell **95.8%** in
this paired observation. It still computed 1,504 more rows than the
page limit. Both A and B reproduced their original 76 generated IDs
including reasoning. C and D have no before-change response. The
improvement comes from reusing a nearby state. The 65,296 genuinely
new or unaligned rows of the independent append above still require
computation.

### Four concurrent warm requests with a shared 256K prefix

After A–D, send an independent 1,100-token lead request 70 ms before
each four-way group. Poll status at 50 ms intervals. The lead request
generates one token. Its presence explains the four waiting requests
before the group runs. Group wall time includes this wait from the
four retrievals' submission. Server TTFT omits part of the HTTP wait.

| Order | Peak running / waiting | Sequence / batch rounds | Server TTFT ms | Group wall ms | Minimum free KV pages | Minimum free SWA slots |
|---|---:|---:|---:|---:|---:|---:|
| A B C D | 4 / 4 | 210 / 54 | 91.76–91.77 | 2,135.76 | 17,070 | 1 |
| D C B A | 4 / 4 | 210 / 54 | 92.35–92.36 | 2,133.61 | 17,070 | 0 |

All eight hits were 261,872. Every retrieval computed 16 new rows,
returned its own key and reproduced all 76 generated IDs from its
serial response. Both orders recorded zero preemptions. The second
group recorded one state eviction. The one-second GPU samples reached
15,726 MiB used with 419 MiB free per card. These are sampled values.
Four simultaneous warm decodes are feasible here because the histories
share almost the entire input. The 539,232-token pool can hold only
two independent 262,144-token windows. See `build/p13/c16/out` for
status snapshots, the request log and `compare.json`.

### Slot pressure after a second independent history

This last check is serial CPU scheduling, with no GPU timings. Repeat
the A → B → C construction above with two distinct long histories.
Revisit B B B C C B C C, edit B at position 260,837, then return to
B and C. Use the same input lengths and 76 generated positions.
Compare the planner before and after `1edf88fed6`.

| Concurrency / chunk / SWA slots | Edit hit before → after | B revisit before → after | State evictions before → after |
|---|---:|---:|---:|
| 2 / 4,096 / 8 | 131,072 → 192,512 | 260,832 → 260,832 | 4 → 6 |
| 4 / 3,072 / 12 | 196,592 → 258,816 | 260,832 → 261,872 | 1 → 4 |
| 4 / 2,560 / 16 | 196,592 → 259,328 | 260,832 → 261,872 | 0 → 2 |

All six runs hit 196,592 on the ordinary append, 261,872 on all
eight exact repeats and 261,872 on the last C revisit. More states
were evicted with the additional checkpoint. With eight slots,
the edit still recomputed 69,376 tokens. A larger global token pool
alone does not guarantee a useful SWA state. The last row is the
most effective of these three settings for this edit pattern.
The comparison changes both chunk size and state slots. It cannot
attribute the full difference to either setting alone. See
`build/p13/c19/{c19_test.patch,test_old.log,test_new.log}`.

## NVFP4 unpacking on a full append chunk

The P12 two-part path already has storage for both expanded MLP weights
in this profile. The model has hidden size 6,656, intermediate size 19,968
and five DFlash-2 taps. Each TP2 rank needs 253.5 MiB for FP16 Gate-Up
and 126.75 MiB for Down. The 256 MiB main workspace fits the former.
At 4,096 step tokens the concatenation scratch has
4,096 × 5 × 6,656 × 2 = 272,629,760 bytes (260 MiB). With 2,560 rows
it holds 162.5 MiB. Down fits in both cases.

For two parts each longer than 512, follow
`muse_glimmer/parts.rs` from `Kept::plan` to `reuse_last` and
`blocks/dflash2/weights.rs` for the allocation. The concatenation runs
after the backbone on the same stream. The Gate-Up scratch fallback
would require another Down unpack, but the auxiliary buffer has priority.

We traced two short appends on the integrated build with Nsight
Systems 2024.6.2. Use one fresh server per configuration. Start with
a synthetic 892-token primer. Extend it, keeping 889 tokens in common.
Both servers hit 880 tokens. Each request used seed 42, greedy
generation, thinking off and one output token.

| Concurrency / slots | Total prompt | Misses | Full chunk | Two parts | Tail |
|---|---:|---:|---:|---|---:|
| 2 / 8 | 5,010 | 4,130 | 4,096 | 1,792 + 2,304 | 34 |
| 4 / 16 | 3,478 | 2,598 | 2,560 | 1,152 + 1,408 | 38 |

Identify the full chunk between the primer's and the chunk's
`concat_5way_fp16_kernel` launches. Count backbone calls to
`nvfp4_dequant_qpn2_kn_slice_kernel` in that interval. The grid
spans 128 output columns in X and 32 input elements in Y. Gate-Up
covers two slices of 9,984 columns. Ignore the distinct draft grids.
Both the four-way split and the SiLU kernel ran 52 times at **each**
part size on each GPU. The following four unpack grids
ran in order exactly 52 times per GPU over the **whole** chunk.

| Projection | Grid X × Y | Launches per GPU, either chunk | Summed ms, 4,096 GPU 0 / 1 | Summed ms, 2,560 GPU 0 / 1 |
|---|---|---:|---:|---:|
| QKVG | 34 × 208 | 52 | 5.88 / 5.87 | 5.66 / 5.65 |
| O | 52 × 64 | 52 | 2.43 / 2.44 | 2.43 / 2.43 |
| Gate-Up | 156 × 208 | 52 | 25.01 / 25.09 | 24.70 / 24.66 |
| Down | 52 × 312 | 52 | 12.78 / 12.78 | 12.50 / 12.48 |

The two parts already reuse all four unpacked matrices at these
shapes. The earlier [unpack microbenchmark](REPORT-PHASE3.md#p11-2--repeated-nvfp4-unpacking)
therefore offers no additional saving here. These short traces
measure launch counts and per-device kernel time. They do not
measure throughput at 256K or rule out different scratch allocation
on other configurations.

The profiled runs reported 32,318 and 33,167 usable pages, each
535 fewer than the corresponding unprofiled long run. For two clients
that leaves just 517,088 positions, below two full windows. Use the
unprofiled runs for the capacity results. The traces alone cannot
isolate why the allocations differ.

Use the review kit's `trace-append` client, SQL and two tables.
Local traces are `build/p13/b17/trace-c20b.sqlite` and
`build/p13/b17/trace-c16b.sqlite`. Discard the earlier startup-only
trace. Its PID check selected the profiler launcher and stopped
before submitting either request.
