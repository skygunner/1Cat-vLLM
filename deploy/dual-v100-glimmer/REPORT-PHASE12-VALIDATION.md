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
