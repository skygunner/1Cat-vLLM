# P13 candidate · Rebuild and verify

The code under review is `1edf88fed6` on `research/glimmer-p13`.
The candidate changes six implementation and test files relative to
P12. The production checkout remains at P12 `3c2995f213`.
Keep `ONECAT_PARTS_MIN=1537`. No production profile or listener change
is needed for the isolated measurements.

## What the build includes

| Change | Commit | What to check |
|---|---|---|
| Glimmer capacity preflight | `a0a07a7c17` | Raw weights can reach real packing despite a conservative estimate. Packed weights, physical bounds and the final usable page count still constrain strict startup. |
| Edited SWA tails | `c785befcae` | A long hit can retain the preceding page across edits. A tight pool can trade one page on an immediate exact repeat for a cheaper next edit. |
| Short global attention batches | `75dc5f2de5` | Equal INT8 GQA16 queries of 9–32 rows, two to four sequences and long KV use the existing per-sequence path. Other batch shapes retain their old dispatch. |
| Long suffix edits | `1edf88fed6` | A spare SWA slot can hold a state one chunk from the end when the ordinary checkpoints are far away. The planner keeps the previous endpoint and respects the slot and distance limits. |

The separate numerical experiments require a matching Rust
executable and SM70 library. They are excluded from this candidate.
See [measurement details](REPORT-PHASE13.md) for the controlled
comparisons, limitations and individual commit evidence.

## Isolated build

Use the research source checkout as the working directory. Point
`CUDA_HOME` at CUDA 12.8 and choose a fresh output directory. The
recorded build used nvcc 12.8.61, g++ 13, CMake 4.5.2 and Rust 1.95.0.
The commands below use the same targets with a fresh temporary path.

```bash
set -euo pipefail
export CUDA_HOME="${CUDA_HOME:-/opt/cuda-12.8}"
mkdir -p "$PWD/build"
LAB="$(mktemp -d "$PWD/build/p13.XXXXXXXX")"
export ONECAT_SM70_LIB_DIR="$LAB/cpp"
export LD_LIBRARY_PATH="$LAB/cpp:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CARGO_TARGET_DIR="$LAB/target"
cmake -S csrc/sm70 -B "$LAB/cpp" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCUDAToolkit_ROOT="$CUDA_HOME"
cmake --build "$LAB/cpp" --target test_prefill_d128 -j6
cargo build --manifest-path crates/Cargo.toml --locked --release \
  -p onecat-cli --bin onecat -j8
BIN="$LAB/target/release/onecat"
"$BIN" audit-ptx "$LAB/cpp/lib1cat_sm70.so" --strict
CUDA_VISIBLE_DEVICES=0 ctest --test-dir "$LAB/cpp" \
  -R '^test_prefill_d128$' --output-on-failure
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked \
  --all-targets -j6 -- -D warnings
bash tools/v2/check_v2_hygiene.sh --all "$PWD" "$LAB/cpp" --strict-fmt
bash tools/v2/check_v2_hygiene.sh --check-elf "$LAB/target/release"
shellcheck -s bash --severity=error tools/v2/*.sh
CUDA_VISIBLE_DEVICES='' CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 \
  cargo test --manifest-path crates/Cargo.toml --locked \
  -p onecat-plan -p onecat-engine --lib -j6
```

The original build outputs on the test machine are
`build/p13/c16/bin/onecat` and `build/p13/b13/cpp/lib1cat_sm70.so`
relative to the P12 checkout. Their SHA-256 digests identify the
measured artifacts. Absolute build paths and toolchains can affect
a fresh build's digest.

| Artifact | SHA-256 |
|---|---|
| Before the extra tail checkpoint, executable at `75dc5f2de5` | `ae3bca40dba64cebb31c7a763ab9cbde4a16db804ec1e9dbb6a62ae74cf386db` |
| Candidate executable at `1edf88fed6` | `794cf5bc13fb705cb5432f8b1f86c029d1107f23537e15acdec69bb1420ab9f1` |
| Candidate SM70 library | `88d0295b28232b685d61cab66271f951dd4fa0fd4b39384d82cfacd9bd42f367` |

The targeted CUDA test passed in 13.98 s. Strict PTX reported 2,715
kernels, zero failures and zero local memory. The format, workspace
Clippy, hygiene, ShellCheck and ELF dependency checks passed. The two
Rust library suites passed 362 engine and 117 planner tests. Six
dual-GPU shutdown watchdog tests were ignored by their existing
annotations. The checks covered the changed packages and the targeted
CUDA test. A full workspace test run and the other CUDA suites remain
outside this acceptance sample.

## Loopback run for four clients

For the measured artifacts, start in the P12 checkout and use the
following block. For a fresh build, retain `BIN` and `LAB` from the
previous block and skip the first two assignments. Keep the listener
on a free loopback port. Set the model and assistant directories to
your local copies if you do not use the deployment defaults.
The sourced `lib/common.sh` sets `CUDA_HOME` to `/opt/cuda-12.8` when
unset. It also supplies `MODEL_DIR`, `DFLASH2_DIR` and the pack cache.

```bash
LAB="$PWD/build/p13/b13"
BIN="$PWD/build/p13/c16/bin/onecat"
(
  source deploy/dual-v100-glimmer/lib/common.sh
  unset ONECAT_API_KEY ONECAT_BACKEND_LIB ONECAT_BACKEND_LIB_DIR ONECAT_SM86_LIB_DIR
  export CUDA_VISIBLE_DEVICES=0,1 ONECAT_VISION=0 ONECAT_PARTS_MIN=1537
  export ONECAT_GLIMMER_PREFIX_SLOTS=16 ONECAT_SM70_LIB_DIR="$LAB/cpp"
  export LD_LIBRARY_PATH="$LAB/cpp:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  exec "$BIN" serve --host 127.0.0.1 --port 18260 \
    --model "$MODEL_DIR" --dflash2-dir "$DFLASH2_DIR" \
    --served-name muse-glimmer-1.5-30b --tp 2 --mtp-steps 7 \
    --max-context 262144 --max-concurrency 4 --prefill-chunk 2560 \
    --gpu-memory-util 0.96 --kv-codec int8 --no-cudagraph \
    --default-max-tokens 32768 --default-thinking-budget 8192 \
    --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"high"}'
)
```

Use `GET /v1/1cat/status` to check the effective context limit,
concurrency, global pool and state slots. The measured four-client
allocation had 539,232 shared tokens and 16 state slots. Check
`/proc/<pid>/maps` to confirm the SM70 library path. The per-request
output limit in the long retrieval test was 256 tokens with a thinking
budget of 64. Both count inside the requested window. Stop only that
foreground process after the test. The production executable, library,
credentials and port are independent of this run.

## Acceptance checks

1. Check the run with the earlier executable first if a fresh red
   control is needed. Keep the same CUDA library. On a clean server
   the first edit in the bundled `replay-256k` workload previously hit
   only 196,608 tokens. The client stopped there to avoid further
   cold runs. The existing control data are in
   [the HTTP measurements](results/p13-http.csv).
2. Start the candidate on a clean loopback server. Follow
   `replay-256k/README.md` in the review package. Verify the four
   input lengths and all pairwise common prefixes before submitting.
   The measured hits were 0, 259,328, 260,832 and 260,832. All eight
   concurrent retrievals hit 261,872. Require a normal stop, the
   right answer and identical complete generated ID arrays per
   history against serial. Check four running and zero preemptions.
3. Keep server TTFT, client wall time and new-row throughput separate.
   The measured first edit took 2.06 s of prefill owing to fewer
   misses. A genuine 65K extension took 47.90 s on P12 and 48.18 s
   on the candidate. No fixed wall-time threshold is imposed.
4. For the quick CPU check, run the two tests filtered by
   `coarsened_tail` in the engine library. The 16-slot cap, a minimum
   gap, exact revisits, ordinary appends and scarce slots all matter.
   The two-client geometry uses 4,096 rows, eight SWA slots and
   concurrency two. It has less protection against edited histories.
5. For the independent histories use a fresh process with that
   two-client geometry. End the launch command at `--no-cudagraph`,
   omitting the three default-generation flags. Follow the package's
   `replay-two/README.md` with the frozen synthetic inputs. Check
   32,853 usable pages on these cards. Each of the nine responses
   matched P12 on all generated IDs. The two distinct 261,888-token
   prompts shared only 149 tokens. Require simultaneous running,
   speculative batching and zero preemptions in both request orders.

The [per-request table](results/p13-http.csv) contains 86 scored
requests. The two-client rows are `c02` (P12) and `c20` (candidate).
For these responses the ID hash is computed from the decimal token
IDs joined by commas without a trailing newline. The 277 checks per
arm include repeated checks on each of the nine responses.

For a return to P12 stop the isolated foreground process and use the
unchanged P12 launcher in its original checkout. Keep the executable
and CUDA library together. No change to the production profile is
part of this procedure.
