# Dual V100 Muse-Glimmer 1.5 30B NVFP4 deployment (local, SM70)

For the standalone P13 trial see [P13 RC1](P13-RC1.md). Its own launcher
selects two clients by default and has an option for four clients
sharing a large prefix. This checkout's standard launcher still selects
the single-client profile.

This guide covers the local SM70 deployment. [REPORT.md](REPORT.md) records
Phase 1. [REPORT-PHASE2.md](REPORT-PHASE2.md) records the 256K profile and
its measured limits. [Phase 3](REPORT-PHASE3.md) records the newer runtime,
short-request checks and experimental branches. [Phase 12](REPORT-PHASE12.md)
covers protocol and greedy verification experiments. The
[P12 device checks](REPORT-PHASE12-VALIDATION.md) follow a rejected draft
through the KV cache. The [P12 application checks](REPORT-PHASE12-ACCEPTANCE.md)
compare fresh and reused prefixes, first-token latency and decode time.
The [P12 release](REPORT-PHASE12-ACCEPTANCE.md#production-rollout) uses the
existing SM70 library. The production profiles now set `ONECAT_PARTS_MIN=1537`.
The [P13 experiments](REPORT-PHASE13.md) measure small projections, edited
prompts and concurrent long histories on the same pair of cards. The
[P13 verification guide](REPORT-PHASE13-ACCEPTANCE.md) covers the isolated
build and replay commands. The [P13.4 installation record](../../docs/fork/evidence/p13.4.md)
identifies the tested CLI and SM70 library. It records an offline installation.
Check the live process separately before relying on any endpoint.

## Hardware scope and source history

This branch builds on the P1–P8 integration against upstream `1d2d3ab242`.
The Rust and CUDA trees at `f92cbeabe5` match the historical production build
`19d70000fd`. Commit `be395874cc` adds the P10 SWA checkpoint fix, and
`9a057f279a` adds shared authentication and the 150 W minimum. P11
experiments remain excluded. Historical reports use local commit IDs and
archive names. Machine-local archives and rollback binaries stay on the
test host. This distribution defaults to `$HOME/models`. Set the paths in
`config.env` or export them before starting the service.

| Change | What can transfer | Evidence and limits |
|---|---|---|
| Glimmer budget fix, `0b7c296122` | Accounting follows the packed weight layout and draft copies. Check other devices with the same model layout. | The resulting KV capacity depends on available memory and backend allocations. |
| #2204, `38c58f6bc4` and `622d2925be` | Glimmer TP2/TP4 communication overlap requires a compatible peer-copy path. | Measured here only on TP2 with NVLink. At 256K the paired P9 append was 0.59% slower than whole chunks. |
| Gate-Up and Down reuse, `6cc89cba25` and `43be47afb6` | Reuses unpacked weights across two parts when the corresponding scratch buffers fit. | Requires the two-part path. The Down variant uses DFlash-2 scratch. |
| D128 attention, `f92cbeabe5` | The SM70 kernel can run on either rank independently. | The #2261 revision uses the stream SM count, query tiles and workspace for global causal INT8 KV with block size 16. |
| Deployment profiles | Use the measurements as a starting point. | GPU checks, power limits, chunk sizes, KV budget and context limits target two 16 GiB V100 SXM2 cards. |

Only the dual-V100 setup was measured here. Other GPUs require their own
correctness, memory and performance checks. The P9 report documents
follow-up comparisons. Its experimental kernels are excluded.

## Branches and releases

Keep `main` aligned with upstream by fast-forwarding only. Develop fixes
on `dev` and merge upstream changes there. Local `dev` tracks the fork's `dev`. Keep host paths and
credentials in the ignored `config.env` so both use the same commits.

Promote a tested revision to `prod` and tag that revision for release.
The old `dual-v100-glimmer` branch remains a historical reference.
See the [endpoint reference](../../docs/design/telemetry-endpoints.md)
for discovery, telemetry and read-only checks.

## P13.4 runtime and production profiles

P13.4 retains [request-scoped cache isolation](../../docs/fork/cache-salt.md)
and adds listener checks, optional Hardened mode and [build fingerprints](../../docs/fork/evidence/p13.4.json).
The default remains standard mode. Use authenticated monitoring for metrics,
cache digests and complete probe responses. To restore P13.3, stop the server,
verify the backup checksums and restore the previous CLI and library together.
A profile switch leaves both files in place.

P13.1 includes the [P13 changes](REPORT-PHASE13-ACCEPTANCE.md) and the
[revised D128 planner](https://github.com/1CatAI/1CatRT/pull/2261).
The default 192K profile supports 163840 templated input tokens when reserving
32768 positions for output. Select 256K explicitly for larger prompts.
The standalone RC1 kit keeps its own defaults.

P12 retains [the integrated runtime](REPORT-PHASE3.md#production-baseline)
with #2203, the KV budget fixes, #2204 TP2 overlap, Gate-Up and Down reuse,
long INT8 Split-KV and the P10 spare SWA snapshot for edited prompts.
P12 preserves public Harmony phases, clears stale offsets after JSON
normalization, reports committed reasoning usage in Responses and applies
the target's rounded logits during Glimmer greedy verification.
Build the executable and library together.

On two dedicated 16 GiB V100s at 250 W each, the default is
[`phase2-prefill-192k`](profiles/phase2-prefill-192k.env). Use the repaired
build (budget fix `9c3bc5d3d7` or its descendant) and matching SM70 library.
TP2 uses INT8 KV, dynamic DFlash-2 (K≤7), prefill chunk 4096, GPU memory
utilization 0.96 and eight prefix slots. Concurrency is one. Vision and CUDA
graphs are off. HiCache uses automatic L2 with no explicit host budget.

The three production sizes share [one configuration](profiles/phase2-prefill.sh).
Only `--max-context` changes. The limit covers input and output together.
The launcher considers two-part overlap from **1537 new rows in one
prefill step**. A long prompt can have a shorter final step. On this TP2
setup, keeping 1025–1536 rows together avoids splitting a step across
two different SwiGLU rounding paths. Full 4096-row steps remain eligible.

Set `ONECAT_PARTS_MIN=1025` in the environment or `config.env` and restart
to restore the previous threshold. Set it to `0` to disable two-part
overlap. The engine and other profiles keep their previous defaults.

| Profile | Total context | Maximum templated input for 4096 output tokens |
|---|---:|---:|
| `phase2-prefill-128k` | 131072 | 126976 |
| `phase2-prefill-192k` (default) | 196608 | 192512 |
| `phase2-prefill-256k` | 262144 | 258048 |

The suffix gives the exact total in units of 1024 tokens. Include the chat
template in the input count and allow for both reasoning and visible output.
The historical 256K full-input run used a larger 266240-token limit and completed 75/75 serial
requests in 302.30 s with 329 MiB minimum free per GPU. Most requests reused
99.62% of their input. See [Phase 2 results](REPORT-PHASE2.md) for the cold
and appended measurements, memory pressure and limits on interpreting them.

## Install and deploy

Run from the repository root with the matching in-tree build and local base
and DFlash-2 assistant weights. For a fresh build, follow the instructions in
[build-sm70.sh](build-sm70.sh). The generic release installer alone does
not select a model or guarantee the required budget fix.

```bash
d=deploy/dual-v100-glimmer
# If paths differ, first copy "$d/config.example.env" to "$d/config.env" and edit it.
bash "$d/install.sh"       # creates missing config only, checks files and prepares directories
bash "$d/deploy.sh"        # starts the default in the background and waits for /ready
bash "$d/check-health.sh"
```

For foreground operation choose one of the following commands. Append
`--background` to run under `nohup` and wait for readiness.

```bash
bash deploy/dual-v100-glimmer/start-server.sh phase2-prefill-128k
bash deploy/dual-v100-glimmer/start-server.sh phase2-prefill-192k
bash deploy/dual-v100-glimmer/start-server.sh phase2-prefill-256k
```

Omitting the profile selects 192K. A normal launch
requires both cards and the port to be free. A running trial with the same
arguments needs no restart. Keep host paths in the ignored `config.env`.

## Roll back and restore

Drain requests first. Each switch interrupts service, clears the in-memory
prefix cache and waits for the replacement to become ready. Run one command
at a time from the repository root:

```bash
bash deploy/dual-v100-glimmer/deploy.sh rollback  # Phase 1 production-192k
bash deploy/dual-v100-glimmer/deploy.sh restore   # Phase 2 phase2-prefill-192k
```

Both switches check the target files, then run `stop-server.sh` to stop **all**
`onecat serve` instances before starting the selected profile. They keep the same
binary and config.env. If startup fails, inspect the plan and serve
logs in `LOG_DIR` and run the opposite command. A switch selects that run only.
Future launches without a profile use `phase2-prefill-192k`. See the
[P12 rollback notes](REPORT-PHASE12-ACCEPTANCE.md#production-rollout) for the
previous P10 executable. The [original Phase 1 binary](REPORT-PHASE2.md)
cannot run the 4096-row chunk.

The separate experimental controls are `phase2-fp16-128k` (FP16 KV)
and `phase2-native-256k` (draft disabled).

## Phase 1 profiles

| Profile | Config | Max ctx | Resident KV (measured) | Use |
|---|---|---:|---:|---|
| `baseline` | NVFP4, mtp=0, FP16 KV, no cudagraph flag | 262144 | 505,728 tok | Reference / quality anchor |
| `fast-128k` | NVFP4+DFlash-2 K≤7 dyn, FP16 KV, `--no-cudagraph` | 131072 | 232,512 tok | Fast FP16 production |
| `production-192k` | NVFP4+DFlash-2 K≤7 dyn, INT8 KV, `--no-cudagraph` | 196608 | 518,272 tok | **Phase 1 rollback** |
| `long-context` | NVFP4+DFlash-2 K≤7 dyn, INT8 KV, `--no-cudagraph` | 262144 | 498,720 tok | Max context (256K) |

Phase 1 profiles: TP2 on GPUs 0,1 only (`CUDA_VISIBLE_DEVICES=0,1`; the T1000 on
GPU2 is excluded), `ONECAT_VISION=0` (vision tower off — saves ~2.5 GiB/card,
only needed to ever serve images), prefill-chunk 1024, gpu-memory-util 0.96.

Key findings encoded in these profiles (do not "fix" without reading REPORT.md):

- FP16 KV + DFlash-2 at 128K only fits with `--no-cudagraph` at util 0.96
  (or util 0.98 + cudagraph). CUDA graphs cost ~2% decode here (buckets=[1]).
- FP16 at 192K only fits with `--prefix-state-vram-ratio 0.05` (prefix
  slots=1), which measured **0% multi-turn prefix hits** (full re-prefill
  every round). Hence production-192k uses INT8 KV (slots=8, hits 96–97%).
- With the original binary, chunk 4096 + DFlash-2 OOMs (0 KV blocks); chunk 256
  triples prefill time. Phase 1 profiles use chunk 1024. The repaired Phase 2
  binary changes that budget result; see the Phase 2 report.
- `onecat plan` (CLI) has no `--no-cudagraph` flag and its capacity estimate
  diverges from the bench/serve-internal plan; `start-server.sh` runs it with
  `--no-strict` as preflight info only — the server's own strict plan gates.

## Generation defaults

All profiles use the following settings in the ignored `config.env`.
Restart the service after changing them.

```bash
DEFAULT_MAX_TOKENS=32768
DEFAULT_ENABLE_THINKING=true
DEFAULT_REASONING_EFFORT=high
DEFAULT_THINKING_BUDGET=8192
```

The output allowance covers reasoning and the final answer together.
The server clamps it to the remaining context. At 192512 input tokens
the default profile has 4096 positions left. On Chat Completions,
`max_completion_tokens` or `max_tokens` overrides the output default.
Use `reasoning_effort` to change the template strength and
`thinking_token_budget` to override the reasoning budget. A server
budget of zero removes the default budget. Glimmer maps disabled thinking
to low effort, so some reasoning may still appear.

For single-choice Glimmer Chat Completions with a positive thinking budget,
all reasoning segments share one limit. Streaming and nonstreaming responses
count committed reasoning body tokens in `usage.completion_tokens_details`.
Check `reasoning_tokens`, `reasoning_segments` and `thinking_budget_hit` there.
For streamed usage, set `stream_options.include_usage` to `true`.

## Endpoint and shutdown

Run `bash deploy/dual-v100-glimmer/stop-server.sh` to stop **all** visible
`onecat serve` instances on this host, including foreground and externally
started servers. The script uses `pgrep` and Linux `/proc`, sends SIGTERM and
waits up to 45 seconds for the group (30 seconds to drain and 15 for cleanup). It succeeds if none are running. It reports
permission failures or a timeout. Other subcommands such as `onecat bench`
keep running. An external supervisor may restart its servers.

All profiles read `SERVE_HOST`, `SERVE_PORT` and `ONECAT_API_KEY` from
the Git-ignored `config.env` next to the launcher. Keep it mode 0600.
The template defaults to loopback on port 8080. The launcher checks the
port before loading the model. Background startup checks that the child stays
alive and owns the listening socket when `/ready` succeeds. If it exits early,
the launcher prints the exit status and the end of the server log. To accept IPv4 network
clients set `SERVE_HOST=0.0.0.0` and supply a private `ONECAT_API_KEY`.
Restart after edits. Stop the old service before changing its address.
The launcher refuses a network bind without a key or a binary that
cannot read it from the environment.

Use the server's LAN address remotely and `127.0.0.1` locally. Clients
send `Authorization: Bearer <key>` or `x-api-key: <key>` for
`/v1/models`, `/v1/chat/completions` and `/v1/completions`. The model
alias defaults to `muse-glimmer-1.5-30b`. The service uses plain HTTP.
Restrict access to trusted hosts. For public access use TLS, a reverse proxy,
firewall rules, rate limits and an explicit CORS origin. CORS does not
authenticate clients. Loopback without a key retains unrestricted local
access and the default wildcard CORS policy. Untrusted websites may read
local responses where browser network policy permits. Set a key and use
`--cors-allow-origin` to limit browser access.

With a key, only anonymous GET/HEAD on `/health`, `/v1/health`, `/api/health`
and `/ready` return minimal status. Invalid credentials return HTTP 401.
Use the key for full probes, metrics and cache digests. To protect every
probe set `ONECAT_HARDENED=true` in the private configuration or use
`onecat serve --hardened` with `ONECAT_API_KEY` in the environment. The
same flag applies to `onecat router`. Hardened defaults to off, requires a
key even on loopback and returns empty 401 responses. The engine still
answers valid CORS preflights. This does not hide an open port or replace
transport encryption. For example, bind to 127.0.0.1 behind an HTTPS
reverse proxy, VPN or protected tunnel to keep the original listener
private. Keep keys out of command lines and logs.

Authenticated `/v1/telemetry` adds the source commit (`engine_build`) and
SHA-256 of the running executable (`engine_binary_sha256`) and mapped GPU
library (`engine_backend_sha256`) when known. These self-reported values
support comparison with an independent manifest. They cannot attest remote
hardware or prove that an untrusted server runs a particular binary.

To enable LAN access, edit the two existing entries in `config.env` after
installing. Replace the placeholder with a unique key before starting.

```bash
SERVE_HOST=0.0.0.0
ONECAT_API_KEY=REPLACE_WITH_YOUR_PRIVATE_KEY
```

Run `bash deploy/dual-v100-glimmer/test-config.sh` to compare the production
arguments and check the power thresholds for all profiles using simulated
GPU readings. The test also checks that a wildcard bind requires a key.
It does not start the model or change GPU settings.

First start auto-packs safetensors into `ONECAT_CACHE_DIR`
(baseline pack ≈53s; DFlash-2 pack ≈77s; both cached afterwards, load ≈3s).
Do not commit packs, logs, or `config.env`.

## Safety gates in start-server.sh

Select two GPUs by `nvidia-smi` index or GPU UUID in `CUDA_VISIBLE_DEVICES`
(default `0,1`). The launcher passes their UUIDs to CUDA in that order.
Both 16 GB V100s need at least 15,000 MiB free and a power limit of 150 W or more.
The launcher reads the limits without changing them. It also checks NVLink,
idle GPUs, free VRAM, port availability, model files and planner preflight.
It never silently clamps context: if the strict in-server plan rejects the
profile, the server exits with the planner error.

## Monitoring / benchmarks

Use **250 W per V100** for performance acceptance, including D128 and Nightly.
Keep both cards dedicated and set the same CUDA device order and visibility for
Verify as for the server. Pass `--tp 2` for this profile. During the workload,
`onecat verify` checks each selected card for a stable power limit, zero
uncorrected ECC errors and at least three active clock samples per card.
The local performance benchmark requires a median of **1,350 MHz** by default.
HTTP and Prefix Verify report low medians on stderr and in `hardware.warnings`
without failing quality checks. Inspect `hardware.gpus` for peak temperatures
and thermal slowdown. D128 speedup gates and the default 3% regression tolerance
still apply. Supply the corresponding baseline for a regression test.

For Glimmer, `verify --prefix-contract` checks the 1,137-token turn replay
(1,008 → 1,120 → 1,136) and a 1,152-token control (1,008 → 1,136).
QA allows 512 output tokens and still requires a complete, correct answer and
matching token IDs. Add `--cold-base-url` with an independent cold endpoint
to measure cold vs warm drift. Both URLs receive the configured API key.

Run paired probes serially on dedicated servers. For Sample 31, Verify reads
`/props` and `/v1/1cat/status` on both servers to infer chunk boundaries from
the effective caps for the 1,040-token prime and 1,077-token prompt. A 1,024-token
hit must coincide with a cold and prime chunk boundary, and the remaining 53
tokens must split identically. Matching grids require top-5 agreement within
`1e-4`. With a 4,096-token cap and no short-prompt cap, the cold pass is a
single chunk. See `cross_chunk_grid` for the shared logprob delta. Both cases
require the expected cache hits, finite logprobs and the same top-1 token.

`prefix_contract.drain` records the queue and KV counters for each endpoint.
If an idle server still holds blocks, Verify sends one independent single-token
prompt to finish pending tail copies and checks again. A busy queue, invalid
counters, changed capacity or blocks still held after the probe fail the check.

```bash
bash deploy/dual-v100-glimmer/monitor-gpu.sh 600 /path/gpu.csv   # 1s CSV poll

# Optional replay and benchmark commands require an idle maintenance window.
bash deploy/dual-v100-glimmer/coding-phase2.sh /tmp/onecat-coding-replay  # live service
bash deploy/dual-v100-glimmer/bench-phase2.sh phase2-prefill-256k /path/bench.log 258048 128  # stopped service
```

## Known limitations

- This deployment targets serial text requests. The five-minute run used
  262144 input tokens per request and fixed-length output. A separate visible
  output run completed 237 requests in 601.94 seconds. Neither measured
  concurrent traffic or day-long operation. Process swap reached 1.36 GiB
  during the long-context run. Keep both cards dedicated to this service.

- `test_qwen4_v41_inkling` CTest fails on this host: no `libnccl.so.2`
  installed. TP2 runtime does not need it (43/44 CTest pass otherwise;
  TP4/TP8 tests skip on 2 GPUs). Install a Volta/CUDA-12-compatible NCCL to
  close that test gap.
- Vision is disabled by design in all profiles (`ONECAT_VISION=0`);
  image inputs are rejected (`input_modalities: ["text"]`).
- Concurrency is 1 by design (single-user coding agent target). Resident KV
  would support more, but compute contention is untested at conc>1.
- Synthetic bench acceptance (~65%) overstates real coding chat (~44–49%,
  avg accept len 2.65–3.14). Effective real-world decode ≈170 tok/s vs
  ≈83 tok/s baseline (2.0×), not the synthetic 3.8×.
