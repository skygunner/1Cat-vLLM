# P12 paired-history validation

The starting point was `380b77de1f`. The [diagnostic report](REPORT-PHASE12.md)
established one matched pair under shape-specific controls. This phase tests
which controls matter, whether a short-prefill policy generalizes, and whether
the verifier commits valid device state.

## Acceptance criteria set before candidate comparison

- Use isolated loopback processes on the same two 16 GB V100s. Keep weights,
  template, sampling, KV format, block size, chunking, speculation and request
  order fixed except for the named factor. Check actual cache hits and loaded
  libraries. Compare fresh servers. Record failed starts separately.
- For history replay, compare the emitted IDs and complete returned logprobs
  including the top five. Report the first differing generated token starting
  at 1. Internal layer and position indices start at 0. Equal IDs alone do
  not establish numerical equality. No shape guard derived from a prompt or
  answer is eligible for a runtime patch.
- Retain the existing operator test bounds, including the D128 FP64 reference
  check (maximum absolute error below 0.002 on its test inputs). Require finite
  measured outputs and valid ownership, page mappings, masks, accepted lengths
  and overwrite behavior. Separate floating-point drift from invalid state.
- Compare plain, dynamic, fixed K=4 and K=7 on the same prefill history without
  API logprobs changing the execution path. Compare winning candidates at the
  same prefix. A physically present rejected row is not itself a failure. It
  must never become visible to the next valid query without being overwritten.
- On the small functional set, allow no new wrong exact answers, malformed
  actions, reasoning leaks, stream integrity failures or premature truncations.
  Score content separately from structure. Do not execute generated actions
  or change any official scoring data.
- Measure uninstrumented runs separately. Compare like-for-like cache misses
  and output lengths, dynamic serving and fixed-K timing separately. A
  repeatable loss above 5% on a matched workload requires investigation before
  any default change. Short single runs are screening evidence only. Reserve
  near-limit testing for a selected candidate. Sample GPU memory, host RAM
  and swap without imposing artificial cutoffs.

Pi-Bolt implements and runs the experiments. Codex designs the comparisons,
reviews the source changes and verifies the evidence. Keep private requests,
responses, device dumps and local builds in the ignored diagnostic directory.

## A6 · Which GEMM partitions matter?

Start with the matched four-factor diagnostic control (`global208`). Retain
matched normalization and both kinds of attention. Switch exactly one tiled
matrix shape back to normal scheduling. B computes 278 prompt rows at once.
After A, B hits 208 and computes 70. In both histories the subsequent
1051-token target hits 272. The reference generates 403 target IDs.

| Projection with normal scheduling | Reduction dimensions N × K | Partitions B / after A | First different rank-0 prefix layer | Target tokens after A | First difference |
|---|---:|---:|---|---:|---:|
| O | 6656 × 2048 | 1 / 3 | L1, 58 rows | 335 | 168 |
| Down | 6656 × 9984 | 1 / 3 | L1, 44 rows | 360 | 168 |
| Two-output projection | 1024 × 6656 | 4 / 8 | None | 403 | None |

For O and Down the 278-row reference was unchanged and reused. Both histories
were rerun for the 1024-column projection. Its target IDs and returned
probabilities also matched the original reference. Gate-Up already ran one
partition for both shapes on every layer (104 logged calls per history,
counting both GPUs). Reverting that guard would have been a no-op.

At logical row 208 the O intervention changed 12 and 9 local FP16 elements
on the two ranks before TP reduction. The Down intervention kept the O and
MLP intermediate values identical and changed 33 and 35 local Down elements.
This separates the two sources. The result does not establish that the
1024-column path is neutral for every input. The first two attempts lacked
output directories and returned HTTP 503. Only the successful reruns with
complete responses and 52 prefix files were considered.

## A7 · Revert one normalization choice at a time

Keep Direct Push, both attention controls and the wider GEMM control.
The matching reference uses the 256-thread loop, forward within-vector
square accumulation and division by width. Each variant recomputes A+B.
The 278-row B pass does not use the modified branch.

| Single reversion on the 70-row pass | First different L1 position | Different L1 rows | Generated | First target difference |
|---|---:|---:|---:|---:|
| 832 threads, single iteration | 208 | 13 | 370 | 168 |
| Reverse within-vector FMA order | 208 | 6 | 360 | 168 |
| Multiply by reciprocal width | 210 | 14 | 377 | 168 |

Each reversion broke agreement on its own. The thread experiment changes both
the reduction tree and the per-thread loop. The reciprocal experiment shows
why checking only the first recomputed row is insufficient. No isolated
arithmetic tweak here replaces the combined control.

All three runs logged 208 calls, two norms per layer per rank. Direct
comparison of all 52 full files found only layer 0 equal in each run.
The FMA, thread and reciprocal results are for the same hidden width 6656.
Local records in `build/p12diag/p0/a6gemm.md` and `a7norm.md` include
compiler commands, loaded library hashes and the original comparison logs.

## A8 · Bounded alternatives for short prefill

Both research libraries change the same three translation units. They keep
the original dispatch for long D128 attention, including the existing
long-context optimizations. Neither library was installed.

- Tiled NVFP4 HMMA uses one K partition for M > 40. Other quantization
  formats and the skinny path keep the original dispatch.
- Push sandwich RMSNorm above 40 rows uses 256 threads, the ordered
  eight-value sum of squares and division by the hidden width.
- For causal INT8 D128 at GQA 16, block size 16, up to 2048 KV positions,
  with full visibility or a covering window, **group** requests one split
  per 192 keys. With insufficient workspace it uses a single split.
  **whole** always uses a single split in this range. The other two changes
  have wider scope, so the 2048 limit alone cannot establish long-context
  safety or performance.

### Operator checks

| Loaded library | SHA-256 prefix | D128 reference cases | TP2 prefill sandwich | Prefix numerics |
|---|---|---:|---:|---|
| Baseline | `353f5e1c08f2` | 120 | 12 | Pass |
| Group | `616bf845585c` | 120 | 12 | Pass |
| Whole | `03a6df024e84` | 120 | 12 | Pass |

The prefix test skips its TP4 check on this host. Both research libraries
passed the strict SM70 PTX audit with 2715 kernels, zero failures and 0 B
maximum local memory. For each library the following commands used the
same three existing executables. The loader paths were checked separately.

```bash
export CUDA_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
build/cpp/test_prefill_d128 exact
build/cpp/test_prefill_sandwich_norm
build/cpp/test_prefix_numerics
```

An extra INT8 sweep used Q/KV pairs 64/256, 128/512, 512/512, 96/2048,
128/2049 and 70/278, both global and window 2048, at 256 MiB and 4 KiB
workspace. Each library passed all 24 cases. The largest sampled absolute
error against the double-precision reference was 0.000156 on each.

The first custom norm check incorrectly expected the entire residual to
change on each rank. The existing TP2 contract updates only the owned rows
on the prefill path. Checking those rows against the reference and all
other rows against their input gave zero error at 40, 41, 70 and 128 rows.
For send-and-receive push at 41 rows the maximum output and residual errors
were 0.001953 on the baseline and zero on both candidates. At 40 rows all
three retained the original arithmetic. The send-and-receive variant rejects
70 and 128 rows by design. The application uses receive-only after Direct
Push, so the 70-row application evidence must come from the paired replay.

### Short CUDA event timings

Global D128, two runs in milliseconds. Each cell shows run 1 / run 2.

| Q / KV | Baseline | Group | Whole |
|---|---|---|---|
| 70 / 278 | 0.0381 / 0.0330 | 0.0324 / 0.0338 | 0.0389 / 0.0453 |
| 512 / 512 | 0.0705 / 0.0606 | 0.0856 / 0.0897 | 0.0602 / 0.0700 |
| 96 / 2048 | 0.0678 / 0.0596 | 0.0920 / 0.0965 | 0.1767 / 0.2064 |
| 128 / 2049 | 0.0760 / 0.0676 | 0.0670 / 0.0698 | 0.0674 / 0.0760 |

Both candidates lose time on the near-2K short append. Group also loses
time on the square 512 case. The unchanged 2049 dispatch illustrates the
run-to-run variation. These are per-kernel times. End-to-end impact depends
on the layer mix and the other changes. Local build records are in
`build/p12diag/p0/a8build/` and the extra checks in `build/p12diag/p0/micro/`.

### Original history pair, probes removed

Four new servers used the P12 executable `f03eca22aacb90ad` and the two
libraries above. Each process mapped the intended library. Temperature 0,
seed 42, high effort, 16384 reasoning tokens available, top five logprobs,
64K context, TP2, INT8 KV, dynamic speculation up to 7 and no CUDA graphs.
The 278-token prompt hit 0 or 208 depending on history. The subsequent
1051-token prompt hit 272 in both arms. Both stages ended on stop.

| Library | 278-token response lengths B / A+B | Target lengths B / A+B | First target ID difference within the pair | First target ID difference vs original B |
|---|---|---|---|---:|
| Original dispatch, earlier P12 run | 244 / 237 | 403 / 360 | 168 | — |
| Group | 244 / 244 | 323 / 323 | None | 88 |
| Whole | 237 / 237 | 397 / 397 | None | 168 |

Both candidates also matched all returned probabilities within each pair,
including the top alternatives. Group reproduced the original 278-token
response. For the target it diverged from original B at token 88 with
top-two gaps of 0.0390625 versus 0.09375. Whole diverged at token 168 with
gaps of 0.0078125 versus 0.0390625. For both candidates the first target
top-five list already differed from original B. A different cache history
and a different arithmetic policy are separate comparisons. Restoring
agreement across histories gives no automatic quality guarantee.

Local reproduction uses `p0/replay/run_all.sh` and `p0/replay/compare_all.sh`
under the diagnostic directory. The latter records zero-based indices.
The private requests are excluded from version control.

## B · Does speculative decoding commit the right device state?

### Method

Use four fresh processes on the 278 → 1051 history with a controlled
prefill, TP2, INT8 KV, block size 16, 64K limit, chunk 4096, one request
at a time, no graphs, greedy, seed 42 and high effort. The plain process
has no draft model. Dynamic uses up to seven proposals. Fixed processes
add `--no-spec-dynamic` and select K=7 or K=4. There is no API logprob
request here because it changes the verifier path. The probe executable
is `2f8fb98d1eb82896`, the controlled library is `e54bb5c45162aa66` and
the short attention control is `ONECAT_SWAC_FORCE_SK=2`. Device reads
are synchronous. No throughput claim uses these runs.

For each round let *b* be its initial KV length and *j* the number of
consecutive matching draft and target IDs before the first mismatch, or
K if all match. Verify that the engine commits *j + 1* rows, that the
next round starts there and that both ranks agree. Only positions *b*
through *b + j* have the committed prefix. A later round may compute
the same position with different preceding tokens. Select the dump by
both round base and position, using the actual width *K + 1*.

### Results for the 1051-token request alone

| Check | Dynamic | Fixed 7 | Fixed 4 |
|---|---:|---:|---:|
| Verification rounds | 140 | 130 | 144 |
| Proposed / accepted draft tokens | 606 / 262 | 910 / 272 | 576 / 258 |
| Rounds rejecting at least one draft | 103 | 116 | 111 |
| Rejections crossing a 16-row page boundary | 19 | 40 | 17 |
| Restored prefix / new prefill rank-layer hashes matching plain | 104 / 104 | 104 / 104 | 104 / 104 |
| Generated IDs matching plain | 403 | 403 | 403 |
| Committed decode top-two IDs, FP16 values and gaps matching plain | 402 | 402 | 402 |
| Committed decode KV row hashes matching plain | 41808 | 41808 | 41808 |
| Unchanged preceding rows checked across rounds | 116480 | 108160 | 119808 |
| Saved raw logit shards matching plain | 10 / 10 | 10 / 10 | 10 / 10 |
| Saved raw committed KV rows matching plain | 520 / 520 | 520 / 520 | 520 / 520 |

The first prediction comes from the last prefill row, checked separately.
The remaining 402 predictions cover 52 layers on two ranks. Each 264-byte
row includes K, V and their scales. The prefix has 272 reused positions and
779 new ones. The earlier 278-token request agreed on all 244 IDs. Including
both requests gives 67080 committed decode rank-layer rows per comparison.

**Token 175.** The predictor is at position 1050 + 174 = 1224. All three
speculative runs begin that round at 1223, accept one proposal and reject
666 for 26. Dynamic used K=3 here. Both candidates have the same rounded
post-softcap score (`0x4c3a`, 16.90625). Plain and speculative runs select
26. Each rank's 202240-byte logit row matches plain exactly. This reproduces
the tie described in the [original verifier report](REPORT-PHASE12.md)
with the repaired decision path.

**Rollback.** At 1225 and 1226 the rejected bytes persist until the next
write. The next pre-write dump matches the rejected post-write dump. After
recomputation the committed bytes match plain. The cross-page examples at
1113 (dynamic and fixed 7, *j* = 3) and 1119 (fixed 4, *j* = 0) cross from
page 69 to 70. The checker follows the same physical slots and compares
the final committed rows on both ranks in all 13 global and 39 sliding
layers. It found no visibility of incorrect speculative state in these runs.

As a negative control, rank 0 at position 1222 in the rejected round
starting at 1218 differs from plain in 169922 bytes for dynamic and fixed 7
and 166812 for fixed 4. A comparison on position alone would report a false
divergence. The initial analysis also assumed width eight. Replacing it with
the actual round width restored coverage of K=4 and narrow dynamic rounds.

The device captures survived the first worker's interrupted handoff.
A separate Pi-Bolt checker rederived the acceptance lengths from the raw
records and checked engine commits, rank synchronization, slots and
predictions. To recheck the local captures run the commands below from
the project root. The private inputs and probe build stay local.

```bash
node build/p12diag/p0/btrace/tools/analyze.js
node build/p12diag/p0/bcheck/bcheck.js
```

The second command returned `BCHECK PASS` (checker SHA-256 prefix
`54cba75451565761`). All five positions 1222–1226 were compared byte for
byte. Elsewhere KV agreement is based on FNV-64 checksums. End-of-request
speculative tails beyond the last committed row have no subsequent read
to check. These data bound the claim to this history, build and hardware.

### Why the same hit count can give different probabilities

For the [two-part control](REPORT-PHASE12-ACCEPTANCE.md#how-two-part-prefill-changes-the-arithmetic),
use the [samehit profile](REPORT-PHASE12-ACCEPTANCE.md#reproduce-the-48-hit-case).
It uses B1 and B2 from `wide` as warmups. Submit B3 next, or first
submit A3 shortened from 900 to 324 repeated words, leaving everything
else unchanged. Both B3 calls report 48 hits out of 1231. Both return 128
identical IDs. Their first probability difference is at **token 2** on
the baseline library. The group library reproduces this with dynamic K,
fixed K=7 and speculation off. This is distinct from the earlier tie at
token 175.

On two fresh servers the first prediction agrees. The two histories
can select different copies of the same prefix before the next prediction.

```mermaid
flowchart LR
    W["B1 then B2"] --> B["B3 alone"]
    W --> A["A3 computes 528 new rows"] --> AB["B3 after A3"]
    B --> F["B3 hits 48 and computes 512 + 671"]
    AB --> F
    F --> E["Same B3 KV bytes at end of prefill"]
    E -->|No A3| R["Keep B3 pages"]
    E -->|After A3| S["Reuse 27 complete global pages from A3"]
    R --> D["Token 2 probabilities differ"]
    S --> D
```

Trace the stock CUDA library with diagnostic executable `300d644cb9ae`
and dynamic K. Read packed K, V and scales through each layer's current
block table. Sample once after prefill (including the two-part path) and
once just before the first decode forward. Require both ranks, 13 global
and 39 sliding layers per rank, 1231 positions, 264 bytes per row and
valid slot tables. The two B responses reproduced their respective
uninstrumented IDs and probability objects. Each comparison covers
128024 rows, or 33798336 bytes.

| B snapshots | Global rows different | Sliding rows different | Bytes different |
|---|---:|---:|---:|
| After prefill, across histories | 0 | 0 | 0 |
| Without A, after prefill to first decode | 0 | 0 | 0 |
| With A, after prefill to first decode | 11232 | 0 | 1331180 |
| Before first decode, across histories | 11232 | 0 | 1331180 |

A and B share 493 tokens, or 30 complete 16-token blocks. Three of
these blocks were already in the 48-token hit. On each rank the global
page table changed exactly the remaining **27 blocks** (positions
48–479). The first changed logical block moved from physical page 139
to 107. All 432 × 13 × 2 changed rows matched the bytes of A at the
same position, rank and layer. No partial shared block changed. The
sliding-window page table stayed unchanged within each B request.

`PagedKvPool::commit_new_keys` in `crates/onecat-kv/src/block_pool.rs`
replaces duplicate, complete blocks with the copies already resident
in the radix tree. The RSI-0012 test in `block_pool_tests.rs` requires
this behavior and immediate release of duplicate blocks. Prefill can
therefore compute the first token using one set of rounded values,
then decode can consume an earlier computation of the same prefix.
A hit count measures reuse at admission and misses this later change.
The trace supports an effect of numerical history. It found no wrong
logical positions, unrelated data or speculative writes in these rows.
We kept the ownership rules intact.

The initial checker incorrectly required probabilities from the one-token
A request and stopped during its cross-position search. The corrected
checker retained all B requirements, indexed both ranks and validated the
existing captures without rerunning inference. From the checkout root
run `node build/p12diag/p0/remap/analyze.js` with the local captures.
The final report in `build/p12diag/remap.analysis.txt` ends with
`VALIDATION_OK`. The original driver log still records the failed analysis.

### Remove the additional shared blocks

Change one byte in the synthetic A system label, from
`p12pair-3-314187` to `p12pair-7-314187`. Keep both warmups and B
byte-identical. Confirm offline that the common prefix shrinks from
493 to 50, leaving just the three complete blocks already counted by
the hit. A still has 576 tokens and B still has 1231. Each hits 48.

With the same traced executable, baseline library and dynamic K, the
slot hashes for the 1231 visible positions were unchanged between
prefill and first decode on both ranks for both kinds of attention.
Compare all 104 files at each stage. The number of different KV bytes
fell from 1331180 to **zero**, both within the new B and against the
no-A history. The 128 IDs, full probability objects, finish reason
and 126 proposed / 110 accepted draft tokens also matched the no-A
control. This separates overlap in the cached prefix from the mere
presence of an earlier request. The local checker is
`node build/p12diag/p0/lcp/check.js`.

### Keep the remap and change the arithmetic

Restore the original A and rerun both traced histories. Keep the same
binary and stock library. Set only `ONECAT_PARTS_MIN=1537` to avoid the
mixed 512 + 671 pass. Verify the value in both live processes. The same
27 global pages moved on each rank. The first moved from 139 to 107 as
before. Both sliding-window maps stayed fixed.

| Earlier A | Staging threshold | B hits | Global pages remapped per rank | Rows changed before decode | First B probability difference vs matching no-A history |
|---|---:|---:|---:|---:|---:|
| 493 common tokens | 1025 | 48 | 27 | 11232 | 2 |
| 50 common tokens | 1025 | 48 | 0 | 0 | None |
| 493 common tokens | 1537 | 48 | 27 | 0 | None |

At 1537 all 493 common positions of A and B already agreed before the
deduplication. The first differing KV position was 493, where the input
tokens differ. Across the two B histories, 33798336 bytes matched at
each capture point. The 128 IDs and probability objects matched each
other and their uninstrumented runs at the same setting.

These interventions separate the page switch from the precision of
the values it selects. A switch with numerically identical pages was
harmless here. The [timing screen](REPORT-PHASE12-ACCEPTANCE.md#a-cheaper-change-on-the-baseline-library)
uses separate untraced runs. Check the captures with
`node build/p12diag/p0/thkv/analyze.js`. The local result is
`build/p12diag/thkv.analysis.txt`.
