#!/usr/bin/env bash
# Shared helpers for deploy/dual-v100-glimmer. Sourced, not executed.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${SCRIPT_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/config.env"
fi
: "${MODEL_DIR:=$HOME/models/Muse-Glimmer-1.5-30B-NVFP4}"
: "${DFLASH2_DIR:=$HOME/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
: "${ONECAT_CACHE_DIR:=$HOME/models/.1cat-packs}"
: "${LOG_DIR:=$HOME/models/.1cat-bench/logs}"
: "${CUDA_HOME:=/opt/cuda-12.8}"
: "${SERVE_HOST:=127.0.0.1}"
: "${ONECAT_API_KEY:=}"
: "${DEFAULT_MAX_TOKENS:=32768}"
: "${DEFAULT_ENABLE_THINKING:=true}"
: "${DEFAULT_REASONING_EFFORT:=high}"
: "${DEFAULT_THINKING_BUDGET:=8192}"
CLIENT_HOST=$SERVE_HOST
if [[ $CLIENT_HOST == 0.0.0.0 ]]; then CLIENT_HOST=127.0.0.1; fi
: "${SERVE_PORT:=18000}"
: "${SERVED_NAME:=muse-glimmer-1.5-30b}"
if [[ -z "${ONECAT_REPO_ROOT:-}" ]]; then
  ONECAT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi
export ONECAT_REPO_ROOT MODEL_DIR DFLASH2_DIR ONECAT_CACHE_DIR CUDA_HOME
export LD_LIBRARY_PATH="${ONECAT_REPO_ROOT}/build/cpp:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# Only the two V100s (logical ids 0,1 verified in check_gpus); T1000 on id 2 excluded.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
ONECAT_BIN="${ONECAT_REPO_ROOT}/crates/target/release/onecat"
SM70_LIB="${ONECAT_REPO_ROOT}/build/cpp/lib1cat_sm70.so"
PIDFILE="${LOG_DIR}/onecat-serve.pid"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

DEFAULT_PROFILE=phase2-prefill-256k
FALLBACK_PROFILE=production-192k

load_profile() {
  local name=$1
  [[ $name =~ ^[a-z0-9-]+$ ]] || die 'invalid profile name'
  [[ -f "${SCRIPT_DIR}/profiles/${name}.env" ]] || die "profile not found: $name"
  # shellcheck disable=SC1090
  source "${SCRIPT_DIR}/profiles/${name}.env"
  export ONECAT_VISION
  if [[ $PROFILE_NAME == phase2-prefill-* ]]; then
    export ONECAT_GLIMMER_PREFIX_SLOTS=8
  fi
}

check_binaries() {
  [[ -x "${ONECAT_BIN}" ]] || die "onecat binary missing: ${ONECAT_BIN} (run build-sm70.sh)"
  [[ -f "${SM70_LIB}" ]] || die "SM70 library missing: ${SM70_LIB} (run build-sm70.sh)"
  [[ -d "${MODEL_DIR}" ]] || die "model dir missing: ${MODEL_DIR}"
  [[ -f "${MODEL_DIR}/config.json" && -f "${MODEL_DIR}/model.safetensors.index.json" ]] \
    || die "model dir incomplete (config/index): ${MODEL_DIR}"
  if [[ "${PROFILE_USE_DFLASH2:-0}" == "1" ]]; then
    [[ -d "${DFLASH2_DIR}" ]] || die "DFlash2 assistant dir missing: ${DFLASH2_DIR}"
  fi
}

check_serve_config() {
  [[ $DEFAULT_MAX_TOKENS =~ ^[1-9][0-9]*$ ]] || die "invalid DEFAULT_MAX_TOKENS"
  [[ $DEFAULT_THINKING_BUDGET =~ ^(0|[1-9][0-9]*)$ ]] || die "invalid DEFAULT_THINKING_BUDGET"
  [[ $DEFAULT_ENABLE_THINKING =~ ^(true|false)$ ]] || die "invalid DEFAULT_ENABLE_THINKING"
  [[ $DEFAULT_REASONING_EFFORT =~ ^(low|medium|high|xhigh)$ ]] || die "invalid DEFAULT_REASONING_EFFORT"
  if [[ -z $ONECAT_API_KEY ]]; then
    [[ $SERVE_HOST == 127.0.0.1 || $SERVE_HOST == localhost || $SERVE_HOST == ::1 ]] ||
      die 'set ONECAT_API_KEY in config.env before listening on the network'
    return
  fi
  [[ $ONECAT_API_KEY != *[[:space:]]* ]] || die 'ONECAT_API_KEY must not contain whitespace'
  [[ $("$ONECAT_BIN" serve --help) == *ONECAT_API_KEY* ]] ||
    die 'rebuild onecat with ONECAT_API_KEY support before starting'
}

api_curl() {
  if [[ -n $ONECAT_API_KEY ]]; then
    curl --noproxy '*' -H @<(printf 'Authorization: Bearer %s\n' "$ONECAT_API_KEY") "$@"
  else
    curl --noproxy '*' "$@"
  fi
}

check_gpus() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
  local rows
  rows="$(nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv,noheader,nounits)"
  local v100=0 idx name mem pwr
  while IFS=',' read -r idx name mem pwr; do
    idx="${idx// /}"; mem="${mem// /}"; pwr="${pwr// /}"
    if [[ "${name}" == *"V100"* ]]; then
      v100=$((v100+1))
      [[ "${mem}" -ge 15000 && "${mem}" -le 17000 ]] || die "GPU ${idx} unexpected memory ${mem} MiB (want 16GB V100)"
      awk -v p="$pwr" 'BEGIN {exit !(p ~ /^[0-9]+([.][0-9]+)?$/ && p+0 >= 150)}' ||
        die "GPU $idx power limit ${pwr}W (need at least 150W)"
    fi
  done <<< "${rows}"
  [[ "${v100}" -eq 2 ]] || die "expected exactly 2x V100, found ${v100}"
  local topo
  topo="$(nvidia-smi topo -m)"
  grep -Eq 'GPU0.*NV[0-9]' <<< "${topo}" || die "NVLink NV# between GPU0/GPU1 not found in topo"
  local procs
  procs="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)"
  [[ -z "${procs}" ]] || die "GPUs busy by other compute processes: ${procs}"
  local free_mb
  free_mb="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)"
  [[ "${free_mb// /}" -ge 15000 ]] || die "GPU0 free memory too low: ${free_mb} MiB"
}

check_port_free() {
  if (echo >"/dev/tcp/${CLIENT_HOST}/${SERVE_PORT}") >/dev/null 2>&1; then
    die "port ${SERVE_HOST}:${SERVE_PORT} already in use"
  fi
}

wait_health() {
  local base="http://${CLIENT_HOST}:${SERVE_PORT}" i
  for i in $(seq 1 180); do
    if curl --noproxy '*' -fsS --max-time 2 "${base}/ready" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}
