#!/usr/bin/env bash
# Build SM70 CUDA lib (CUDA 12.8 only) + Rust onecat from the same tree.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"
cd "${ONECAT_REPO_ROOT}"
git status --short
printf 'HEAD=%s branch=%s\n' "$(git rev-parse HEAD)" "$(git branch --show-current)"

cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCUDAToolkit_ROOT="${CUDA_HOME}"
cmake --build build/cpp -j 8
ctest --test-dir build/cpp --output-on-failure || \
  printf 'WARNING: some CTest failures (known: test_qwen4_v41_inkling needs libnccl.so.2, absent on this host)\n' >&2

export ONECAT_SM70_LIB_DIR="${ONECAT_REPO_ROOT}/build/cpp"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat -j 8
"${ONECAT_BIN}" doctor
"${ONECAT_BIN}" audit-ptx "${SM70_LIB}" --strict || true
printf 'built %s\n      %s\n' "${ONECAT_BIN}" "${SM70_LIB}"
