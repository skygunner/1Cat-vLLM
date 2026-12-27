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
