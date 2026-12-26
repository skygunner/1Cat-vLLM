# 1CatRT dual-V100 Muse-Glimmer 1.5 30B NVFP4 + DFlash-2 — measured report

> Phase 1 historical measurements. The [Phase 2 production default](REPORT-PHASE2.md)
> is now 256K. Keep the original 192K profile for [rollback](README.md#roll-back-and-restore).

Date: 2026-12-24/25. All numbers below are **measured on this workstation**
unless labelled *planner estimate* or *derived*. Raw logs: data-disk bench dir
(`$HOME/models/.1cat-bench/*.log`); parsed summary committed as
`results/bench-summary.json` in this directory.

## 1. Deployment status

| Item | Measured value |
|---|---|
| Host | CachyOS, kernel 7.4.0-2-cachyos, 20 logical CPU, 46 GiB RAM |
| GPUs | 2× Tesla V100-SXM2-16GB (80 SM, 250W limit held), NV6 NVLink ×6 @25.781 GB/s, 0 CRC/Replay/Recovery, P2P OK; T1000 (GPU2) excluded |
| Driver / CUDA | NVIDIA 580.196.11 / CUDA 12.8.61 (`/opt/cuda-12.8`) |
| Toolchain | g++-13.4.1, rustc/cargo 1.101.0 (repo pin says 1.95; newer toolchain used, builds clean) |
| 1CatRT | 2.0.1, HEAD `f5c922555d02` on `dual-v100-glimmer`, C ABI 20400 |
| `onecat doctor` | PASS (2× V100, NVLink mesh, SM70 backend) |
| CTest (SM70) | 43/44 pass; `test_qwen4_v41_inkling` fails: `libnccl.so.2` absent on host (no libnccl found anywhere). TP2 runtime unaffected. TP4/TP8 tests skip (2 GPUs only) |
| Upstream check | `origin/main` == local HEAD at task start; no pending Glimmer/TP2 fixes to merge. No source code changes were needed for this deployment |

Model: `MuseGlimmerForConditionalGeneration`, 52 layers (39 sliding-window
2048 + 13 global), hidden 6656, 32 Q heads / 2 KV heads / head_dim 128,
vocab 202048, native max positions 1,048,576. DFlash-2 assistant:
`DFlash2DraftModel`, 5 sliding layers, target taps at layers [1,13,25,37,49].
Packs: baseline (no draft) 17.61 GB disk, pack 52.7s; DFlash pack 19.48 GB,
pack 76.8s. Warm load (`total_ready_s`) ≈2.8–3.1s.

## 2. Memory model (derived, verified against logs)

- Global-layer KV is the only ctx-proportional KV (SWA layers use a fixed
  2048 ring): FP16 = 13 layers × 1 local KV head × 128 × K+V × 2B =
  **6656 B/token/GPU** (128K = 0.81 GiB, 256K = 1.63 GiB). INT8 ≈ 2816 B/tok/GPU
  incl. scales (from measured block bytes: 545,552 tok resident at 256K config).
- SWA ring fixed cost = visits × (ring_blocks + slots×129) × 8192 B (FP16),
  ring_blocks = ceil((2048+chunk)/16)+1 (chunk 1024 → 193). Baseline measured
  `swa_fixed_mib=550` (rings 238 MiB + 8 prefix slots 312 MiB) — matches the
  formula exactly. DFlash adds an equivalent 20 draft "visits"
  (5 layers × 4 local KV heads ÷ target 1 head).
- Vision tower (default ON in upstream): +1.99 GB/rank pack, arena 1.856 GiB,
  scratch 647 MiB, +384 MiB planner workspace reserve. **`ONECAT_VISION=0`
  disables it officially** (planner + loader honor it) and is used by every
  profile here: the single largest memory win (~2.5 GiB/card).
- Planner overheads vs baseline for DFlash-2: draft weights +0.55 GiB,
  CUDA-runtime reserve 512 MiB→1024 MiB when mtp>0+cudagraph, df scratch
  floor 512 MiB. A further QPN-LM-head aux reserve of 0.94 GiB is charged to
  both baseline and DFlash in the planner — actual allocated peak (below)
  suggests part of these reserves is conservative; not changed (no evidence
  of a safe reduction, and runtime live-budget checks still gate allocation).

### Planner estimate vs measured resident KV (tokens)

| Config | Planner CLI / pre-load est | Measured resident | Verdict |
|---|---:|---:|---|
| Baseline FP16 ctx262144 u.96 c1024 | CLI 310,672 (bench-internal est 505,728) | **505,728** | CLI underestimates; bench/serve plan is authoritative |
| DFlash FP16 ctx8192 u.96 c1024 | CLI 91,408 (bench est 170,768) | **159,712** | same divergence |
| DFlash FP16 ctx131072 u.96 c1024 (cg) | 114,416 ceiling | — rejected | needs nocg or u.98 |
| DFlash FP16 ctx131072 u.96 c1024 nocg | bench est 279,360 | **279,344** (ratio.05) / **232,512** (default ratio, slots=6) | profile B |
| DFlash FP16 ctx196608 u.98 c1024 nocg ratio.05 | — | **269,488** (slots=1) | loads, but see §6 multiturn failure |
| DFlash INT8 ctx196608 u.96 c1024 nocg default | bench est 518,288 | **518,272** (slots=8) | profile C |
| DFlash INT8 ctx262144 u.96 c1024 nocg default | bench est 498,736 | **498,720** (slots=8) | profile D |
| Baseline INT8 ctx65536 u.96 c1024 | — | **1,091,584** | — |

Peak allocated VRAM across final profile benches (1s `nvidia-smi` sampling):
**14,654 MiB/GPU = 89% of 16 GiB**, temp ≤59 °C, power limit held at 250 W.
planner `gpu-memory-util` is a *target*, not allocated peak; 0.96 leaves
~1.7 GiB unallocated headroom in practice. 0.98 was only needed for the
rejected FP16-192K variant and is **not** used by any shipped profile.

## 3. Performance: baseline vs DFlash-2 (bench, synthetic filler prompts)

Prefill/decode from `onecat bench` (cold, greedy seed 42, concurrency 1,
vision off). Synthetic filler acceptance (~65%) is optimistic vs real chat
(§5) — treat bench decode as an upper bound.

| Input | Baseline prefill tok/s | Baseline decode tok/s | DFlash prefill tok/s | DFlash decode tok/s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 2461 | 83.5 | 2384 | 334.5 | 4.0× |
| 4,096 | 2599* | 83.3* | 2526 | 310.8–334.5 | ~3.9× |
| 8,192 | 2569 | 82.2 | 2526† | 310.8† | 3.8× |
| 32,768 | 2416 | 81.4 | 2350 | 300.5 | 3.7× |
| 65,536 | 2255 | 79.1 | — | — | — |
| 129,024 (128K ctx, fp16 nocg) | 1985‡ | 76.2‡ | 1940 | 257.7 | 3.4× |
| 181k needle TTFT (serve, int8/fp16) | — | — | ~1790 eff. | — | prefill-dominated |
| 194,048 (192K, int8) | 1783‡ | 73.3‡ | 1758 | 229.9 | 3.1× |
| 258,048 (256K, int8) | 1622‡ | 70.9‡ | 1602 | 213.0 | 3.0× |

\* baseline 4096 from the pre-task run (vision on) and base_long run; † 8K
config bench; ‡ baseline at ctx262144 config (same weights/KV as DFlash
rows but mtp=0). Long-ctx prefill decays ~1620–1985 tok/s (global-attention
cost grows), decode decays ~71–76 tok/s baseline — no cliffs, no OOM,
no graph rebuilds observed.

Final-profile repeats (median of 3, `final_fast128_*` / `final_prod192_*`):
fast-128k decode 317.4/316.6/317.5 tok/s @4K, 296.0/294.6/295.9 @32K
(prefill 2457–2460 / 2330–2333). production-192k (int8) 314.9–316.9 @4K,
293.1–293.7 @32K. Run-to-run σ < 0.5%.

### K sweep (synthetic @4K, decode 256)

| K | Mode | Decode tok/s | Accept % | Avg delivered/round | ms/round |
|---:|---|---:|---:|---:|---:|
| 0 (baseline) | — | 83 | — | 1.00 | 12.0 (per token) |
| 1 | dyn | 125.2 | 83.4 | 1.83 | 14.65 |
| 3 | dyn | 234.1 | 88.1 | 3.64 | 15.56 |
| 5 | dyn | 328.1 | 89.8 | 5.43 | 16.54 |
| 7 | dyn | 310.8 | 64.0 | 5.48 | 17.77 |
| 7 | fixed | 322.7 | 64.9 | 5.54 | 17.18 |

Verify pass (52 layers, batch ≤8 tokens) costs ~14 ms regardless of K;
draft forward ~2.5 ms. On synthetic text K=5≈K7. On real chat the dynamic
selector mostly picks K=3 (§5), so **dynamic K≤7 is kept** (fixed-K7 was
within noise on synthetic and worse-ranked on real text).

Charts (SVG, from the measured points above):
[`decode-tps-vs-ctx.svg`](results/decode-tps-vs-ctx.svg),
[`prefill-tps-vs-ctx.svg`](results/prefill-tps-vs-ctx.svg),
[`ttft-vs-ctx.svg`](results/ttft-vs-ctx.svg),
[`k-vs-decode-tps.svg`](results/k-vs-decode-tps.svg).

Energy (derived): active GPU draw averaged 237 W/card (473 W total,
1s samples over the final bench batch, power limit 250 W/card held).
That is ≈0.18 tok/J baseline decode (83 tok/s), ≈0.67 tok/J synthetic
DFlash decode (317 tok/s), ≈0.36 tok/J real-chat DFlash (170 tok/s).
Prefill/decode power profiles are similar (both are weight-streaming
bound), so the speculative speedup is also an efficiency gain.

### Prefill chunk sweep (baseline @4K)

chunk 256→1712, 512→1936, 1024→2599, 2048→2807, 4096→2998 tok/s.
But chunk 4096 + DFlash-2 **OOMs at runtime** (0 KV blocks: activation
workspace ∝ chunk) and chunk 256 costs ~35% prefill. **1024 everywhere** is
the measured sweet spot for DFlash profiles.

## 4. Failed / rejected configurations (all measured)

| Config | Result |
|---|---|
| Any profile with vision on at 128K+ | planner ceiling 125,280 tok (baseline) — vision waste |
| DFlash FP16 128K, cudagraph, u.96, c1024/c2048 | rejected, ceiling 114,416 |
| DFlash FP16 128K, cudagraph, u.98, c1024 | loads (resident 187,648), decode 322.5 — viable but u.98 + cg not needed given nocg |
| DFlash FP16 192K, nocg u.96 (defratio or .05) | rejected, ceiling 174,688 / 174,288 |
| DFlash FP16 192K, nocg u.98 ratio.05 | loads (269,488, slots=1); needle OK; **multiturn prefix hit 0%** — rejected for agent use |
| DFlash FP16 256K, nocg u.98 / u.96 | rejected, ceilings 218,112 / 182,672 |
| DFlash INT8 192K, cudagraph, default ratio | rejected, ceiling 162,480 |
| DFlash INT8 256K, cudagraph u.98 | rejected by bench-internal plan, ceiling 258,912 (3,232 short; CLI planner wrongly said OK) |
| DFlash chunk 4096 (128K nocg) | runtime OOM, 0 KV blocks |
| DFlash chunk 256 (128K) | loads but prefill 1593–1674 tok/s (−35%) |

## 5. Real-workload serve results (the numbers that matter)

Five fixed coding-chat prompts (Rust/Python/SQL/code-review/explain),
768 output tokens each (reasoning model; outputs truncated in reasoning):

| Profile | 3840 tokens wall | Effective tok/s | vs baseline |
|---|---:|---:|---:|
| baseline (mtp=0) | 46.15 s | 83.2 | 1.0× |
| fast-128k (FP16 df) | 22.58 s | **170.1** | **2.04×** |
| production-192k (INT8 df) | 22.67 s | **169.4** | **2.04×** |

Real draft acceptance (status counters, fast-128k coding):
**44.3%**, avg accept len **2.65**, rounds_by_k = K1:119, K3:1003, K7:323
(dynamic selector behavior on real text). Cumulative INT8-192K session
(multiturn+needle+coding): 48.9%, avg 3.14. Synthetic bench acceptance
(65–90%) must not be quoted as expected real-world speedup.

Multi-turn agent workload (seeded codebase context, 6 rounds × 512 tok,
append-only):

- fast-128k (17,026 tok seed): round0 TTFT 7.16s cold → rounds 1–5 hit
  **93.5–95.7%**, TTFT ≈0.46s, wall 2.0–2.8s/round.
- production-192k FP16 ratio.05: hit **0.0% every round**, TTFT 12–14s
  (state_slots capacity=1, 26 evictions, L2 promotes=0). **Disqualifying.**
- production-192k INT8: hit **96.0–97.2%**, TTFT ≈0.46s. ✓
- long-context INT8 (256K): hit 93.5–95.1%. ✓

## 6. Quality / correctness gates

- **Greedy token-ID consistency (DFlash vs baseline, same prompts, T=0):**
  4/4 prompts byte-identical token streams (96, 44, 96, 96 tokens;
  EN/Rust/CJK/Python). Bench determinism check tokens also identical
  baseline↔DFlash↔INT8 at short prompt. Speculation is lossless here.
- **Needle-in-haystack (real Rust-source haystack, greedy):**
  FP16-192K profile: 180K tokens at 10%/50%/90% — **3/3 correct**.
  INT8-192K: 180K @50% — correct. INT8-256K: 250K @50% — correct.
  (Answer text after the code may ramble; the code itself was exact.)
- INT8 KV short-prompt greedy tokens identical to FP16 (16/16 in bench
  determinism check; not a proof of long-ctx equivalence — needle tests
  above are the long-ctx evidence).

## 7. Phase 1 production profiles (preserved)

| Profile | Max ctx | KV | Chunk | Util | Cudagraph | Prefix ratio | Resident | Slots |
|---|---:|---|---:|---:|---|---|---:|---:|
| baseline | 262144 | fp16 | 1024 | 0.96 | on | default | 505,728 | 8 |
| fast-128k | 131072 | fp16 | 1024 | 0.96 | **off** | default | 232,512 | 6 |
| production-192k ⭐ | 196608 | int8 | 1024 | 0.96 | **off** | default | 518,272 | 8 |
| long-context | 262144 | int8 | 1024 | 0.96 | **off** | default | 498,720 | 8 |

⭐ Phase 1 rollback profile with measured multi-turn prefix reuse.

Historical Phase 1 command (what `start-server.sh production-192k` runs):

```bash
ONECAT_VISION=0 LD_LIBRARY_PATH=$PWD/build/cpp:/opt/cuda-12.8/lib64 \
CUDA_VISIBLE_DEVICES=0,1 ONECAT_CACHE_DIR=$HOME/models/.1cat-packs \
crates/target/release/onecat serve \
  --model $HOME/models/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash2-dir $HOME/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --host 127.0.0.1 --port 18000 --served-name muse-glimmer-1.5-30b \
  --tp 2 --mtp-steps 7 --max-context 196608 --max-concurrency 1 \
  --prefill-chunk 1024 --gpu-memory-util 0.96 --kv-codec int8 --no-cudagraph
```

## 8. Stability (30 min, production-192k)

Fresh `production-192k` serve, continuous multi-turn chat loop
(239 requests × 512 tokens, 5 s gaps, rotating coding/explain prompts
over a seeded ~4.3K-token context; 1s GPU monitor throughout):

- Duration: 1800 s loop (03:49:48–04:19:46), **239/239 requests
  completed, 0 errors**, 119,664 output tokens.
- Speculative counters (cumulative): 36,678 rounds, draft accept
  **50.2%**, avg accept len **3.25**, rounds_by_k K1=915 / K3=21,511 /
  K7=14,252 (dynamic selector). Zero trimmed-token anomalies beyond
  normal end-of-block trimming (259).
- Prefix cache: mean hit rate **99.2%** (first round cold by construction).
- VRAM: **14,648 MiB/card flat** (peak = mean; arena preallocated, no
  leak/fragmentation growth over 30 min of varied-length requests).
- Thermals/power: peak 68 °C (GPU0) / 60 °C (GPU1); mean draw 128 W/card
  at this duty cycle, bursts hit the 250 W SW power cap
  (throttle reason 0x4) as designed — limit unchanged, no thermal
  throttling, no Xid, ECC uncorrected errors 0, NVLink error counters 0
  before and after.
- Post-loop health endpoint OK; server stopped cleanly via
  `stop-server.sh` (SIGTERM, pidfile-scoped).

## 9. Answers

- **Is dual 16GB V100 suitable for Glimmer 1.5 30B NVFP4?** Yes — the
  39/52 SWA ring makes KV grow only through 13 global layers (6.6 KB/tok
  FP16), so 192K INT8 / 256K INT8 are fully GPU-resident from behind the
  11.2 GiB weights. No RAM/SSD offload is needed or used (HiCache SSD spill
  was explicitly unnecessary; L2 host state pool is used only for SWA tail
  snapshots).
- **DFlash-2 real speedup:** ~3.7× synthetic bench, **2.04× on real coding
  chat** (170 vs 83 tok/s). Verify-pass cost (~14 ms) dominates; acceptance
  on real text is 44–49%, not 65–90%.
- **Stable 128K?** Yes, FP16 (fast-128k) and INT8, multi-turn verified.
- **Stable 192K?** Yes with INT8 (production-192k). FP16 192K loads only in
  a configuration whose multi-turn prefix reuse is broken (slots=1) — do
  not use it for agent work despite passing needle tests.
- **Stable 256K?** Yes with INT8 + nocg (long-context), needle at 250K
  verified, multi-turn verified. FP16 256K does not fit.
- **Main bottleneck:** target verification GEMM/dequant at ~14 ms/round
  (52 layers × ~10.7 GiB weights read per round at batch≈6 → HBM-bound),
  then prefill global-attention at long ctx. NVLink is not the limiter.
- **Worth doing next:** (1) fix/align `onecat plan` CLI capacity vs
  bench/serve-internal plan (diverges both ways — false rejects and one
  false accept at INT8-256K cg); (2) audit the 0.94 GiB QPN-LM-head aux
  reserve and 512 MiB df-scratch floor against measured allocations —
  could unlock FP16-192K with slots≥2; (3) install Volta-compatible NCCL
  to close the remaining CTest; (4) concurrency>1 validation if ever
  needed; (5) CUDA-graph-on decode delta is ~2% at batch-1 — revisit only
  if a profile needs the 512 MiB.

Limits: all results conc=1, greedy/seed-42 sampling, synthetic filler for
bench tiers (serve chat is the real-text evidence), single host, 250W cap.
Raw logs retained on the data disk; this repo holds scripts, profiles,
this report, and `results/bench-summary.json` only.
