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
: "${ONECAT_HARDENED:=false}"
: "${DEFAULT_MAX_TOKENS:=32768}"
: "${DEFAULT_ENABLE_THINKING:=true}"
: "${DEFAULT_REASONING_EFFORT:=high}"
: "${DEFAULT_THINKING_BUDGET:=8192}"
CLIENT_HOST=$SERVE_HOST
if [[ $CLIENT_HOST == 0.0.0.0 ]]; then CLIENT_HOST=127.0.0.1; fi
: "${SERVE_PORT:=8080}"
CLIENT_URL="http://${CLIENT_HOST}:${SERVE_PORT}"
if [[ $CLIENT_HOST == *:* ]]; then CLIENT_URL="http://[${CLIENT_HOST}]:${SERVE_PORT}"; fi
: "${SERVED_NAME:=muse-glimmer-1.5-30b}"
if [[ -z "${ONECAT_REPO_ROOT:-}" ]]; then
  ONECAT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi
export ONECAT_REPO_ROOT MODEL_DIR DFLASH2_DIR ONECAT_CACHE_DIR CUDA_HOME
export LD_LIBRARY_PATH="${ONECAT_REPO_ROOT}/build/cpp:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# Default to the two V100s. Preserve an explicit selection, including an empty mask.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
ONECAT_BIN="${ONECAT_REPO_ROOT}/crates/target/release/onecat"
SM70_LIB="${ONECAT_REPO_ROOT}/build/cpp/lib1cat_sm70.so"

# Match the subcommand as a separate argument, never a substring of a model path.
onecat_servers() {
  local pid candidates
  local -a argv
  candidates=$(pgrep -x onecat) || {
    [[ $? == 1 ]] && return 0  # No matches.
    return 1
  }
  for pid in $candidates; do
    mapfile -d '' -n 2 -t argv 2>/dev/null < "/proc/$pid/cmdline" || continue
    if [[ ${argv[1]:-} == serve ]]; then
      printf '%s\n' "$pid"
    fi
  done
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

DEFAULT_PROFILE=phase2-prefill-192k
FALLBACK_PROFILE=production-192k

load_profile() {
  local name=$1
  [[ $name =~ ^[a-z0-9-]+$ ]] || die 'invalid profile name'
  [[ -f "${SCRIPT_DIR}/profiles/${name}.env" ]] || die "profile not found: $name"
  # shellcheck disable=SC1090
  source "${SCRIPT_DIR}/profiles/${name}.env"
  export ONECAT_VISION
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
  [[ $ONECAT_HARDENED =~ ^(true|false)$ ]] || die 'ONECAT_HARDENED must be true or false'
  if [[ -z $ONECAT_API_KEY ]]; then
    [[ $ONECAT_HARDENED == false ]] || die 'set ONECAT_API_KEY before enabling Hardened'
    [[ $SERVE_HOST == 127.0.0.1 || $SERVE_HOST == localhost || $SERVE_HOST == ::1 ]] ||
      die 'set ONECAT_API_KEY in config.env before listening on the network'
    return
  fi
  [[ $ONECAT_API_KEY != *[[:space:]]* ]] || die 'ONECAT_API_KEY must not contain whitespace'
  local help
  help=$("$ONECAT_BIN" serve --help) || die 'cannot check server options'
  [[ $ONECAT_HARDENED == false || $help == *ONECAT_HARDENED* ]] || die 'rebuild onecat with Hardened support'
  [[ $help == *ONECAT_API_KEY* ]] ||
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
  local -a selected ids=() uuids=()
  local gpu row idx uuid name mem free_mb pwr
  [[ $CUDA_VISIBLE_DEVICES =~ ^[^,]+,[^,]+$ ]] || die "select exactly two V100s"
  IFS=, read -ra selected <<< "$CUDA_VISIBLE_DEVICES"
  for gpu in "${selected[@]}"; do
    row="$(nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,power.limit \
      --format=csv,noheader,nounits -i "$gpu")" || die "cannot query GPU $gpu"
    IFS=, read -r idx uuid name mem free_mb pwr <<< "${row// /}"
    [[ $idx =~ ^[0-9]+$ && $uuid == GPU-* && $name == *V100* &&
       $mem =~ ^[0-9]+$ && $mem -ge 15000 && $mem -le 17000 ]] || die "GPU $gpu must be a 16 GB V100"
    [[ $free_mb =~ ^[0-9]+$ && $free_mb -ge 15000 ]] || die "GPU $idx free memory too low: $free_mb MiB"
    awk -v p="$pwr" 'BEGIN {exit !(p ~ /^[0-9]+([.][0-9]+)?$/ && p+0 >= 150)}' ||
      die "GPU $idx power limit ${pwr}W (need at least 150W)"
    ids+=("$idx")
    uuids+=("$uuid")
  done
  [[ ${ids[0]} != "${ids[1]}" ]] || die "duplicate GPU ${ids[0]}"
  nvidia-smi topo -m | awk -v a="GPU${ids[0]}" -v b="GPU${ids[1]}" '
    # Some drivers underline the header even when stdout is a pipe.
    { gsub(/\033\[[0-9;]*m/, "") }
    NR == 1 { for (i=1; i<=NF; i++) if ($i == b) col=i+1 }
    $1 == a && col && $col ~ /^NV[0-9]+$/ { linked=1 }
    END { exit !linked }' || die "NVLink missing between GPUs ${ids[*]}"
  # Launch in the verified order even when CUDA enumerates devices differently.
  export CUDA_VISIBLE_DEVICES="${uuids[0]},${uuids[1]}"
  local procs
  procs="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")"
  [[ -z "${procs}" ]] || die "GPUs busy by other compute processes: ${procs}"
}

check_port_free() {
  if (echo >"/dev/tcp/${CLIENT_HOST}/${SERVE_PORT}") >/dev/null 2>&1; then
    die "port ${SERVE_HOST}:${SERVE_PORT} already in use"
  fi
}

owns_listener() {
  local pid=$1 inode port sockets
  printf -v port '%04X' "$SERVE_PORT"
  # Linux TCP_LISTEN is 0A. A different process can win the port after preflight.
  sockets=$(readlink /proc/"$pid"/fd/* 2>/dev/null || true)
  while read -r inode; do
    grep -Fxq "socket:[$inode]" <<<"$sockets" && return 0
  done < <(awk -v port=":$port" '$4 == "0A" && $2 ~ port "$" { print $10 }' \
    /proc/"$pid"/net/tcp{,6} 2>/dev/null)
  return 1
}

wait_health() {
  local i pid=$1 status=0
  for ((i=0; i<180; i++)); do
    kill -0 "$pid" 2>/dev/null || break
    if api_curl -fsS --max-time 2 "${CLIENT_URL}/ready" >/dev/null 2>&1; then
      owns_listener "$pid" && kill -0 "$pid" 2>/dev/null && return 0
    fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid" || status=$?
    printf 'server pid %s exited before readiness (status %s)\n' "$pid" "$status" >&2
  fi
  return 1
}
