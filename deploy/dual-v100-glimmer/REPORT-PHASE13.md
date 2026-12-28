# P13 · Dual V100 numerical and capacity checks

These are isolated experiments on two V100 SXM2 16 GB cards with NVLink.
The [P12 release](REPORT-PHASE12-ACCEPTANCE.md#production-rollout) is the
control at `3c2995f213`. Its executable and SM70 library have SHA-256
prefixes `7911e62ffcc3` and `353f5e1c08f2`. The production profiles remain
unchanged. Measurements use Muse-Glimmer 1.5 30B NVFP4, TP2, INT8 KV, no
CUDA graphs, dynamic DFlash2 up to seven steps, prefill chunks of 4096,
`ONECAT_PARTS_MIN=1537`, eight SWA prefix slots and GPU utilization 0.96
unless the experiment specifies a change.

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

We reject all six changes. The first three preserved the output bits
on the two shapes above, the same query lengths at KV 131,072 and a
4,096-row control at KV 262,144. The runtime branch changed some values
on every shape, with peak absolute difference 1.91e-6. No nonfinite
values were observed. The local repro is
`bash build/p13/b02/run.sh qk8 pv4 pv2 vis` with its private builds.
Each run checks the loaded shared object. The original raw records
are in `build/p13/b02/logs`. The last two variants used the same
five shapes and preserved every bit. The compiler already paired the
Q loads in the baseline. The 0.07% change is within run variation.
Reproduce those checks with `bash build/p13/b10/run.sh a b` on the
local build. The 65K contiguous append below remains at 1,363.3 tok/s.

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

The strict 256K server with concurrency 2 and eight prefix slots kept two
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

## Which weights need unpacking twice?

The P12 two-part path already has storage for both expanded MLP weights
in this profile. The model has hidden size 6,656, intermediate size 19,968
and five DFlash-2 taps. Each TP2 rank needs 253.5 MiB for FP16 Gate-Up
and 126.75 MiB for Down. The 256 MiB main workspace fits the former.
At 4,096 step tokens the concatenation scratch has
4,096 × 5 × 6,656 × 2 = 272,629,760 bytes (260 MiB). Down fits there.

For two parts each longer than 512, follow
`muse_glimmer/parts.rs` from `Kept::plan` to `reuse_last` and
`blocks/dflash2/weights.rs` for the allocation. The concatenation runs
after the backbone on the same stream. The Gate-Up scratch fallback
would require another Down unpack, but the auxiliary buffer has priority.
Kernel call counts remain unmeasured. The earlier
[unpack microbenchmark](REPORT-PHASE3.md#p11-2--repeated-nvfp4-unpacking)
cannot be credited as new throughput on this configuration.
