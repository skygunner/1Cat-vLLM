#!/usr/bin/env bash
# Thin wrapper: benchmark.sh <logfile> -- <onecat bench args...>
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"
LOG="${1:?usage: benchmark.sh <logfile> -- <bench args...>}"
shift
[[ "${1:-}" == "--" ]] && shift
mkdir -p "$(dirname "${LOG}")"
{
  printf 'date=%s host=%s\n' "$(date -Is)" "$(hostname)"
  printf 'cmd: ONECAT_VISION=%s %q bench' "${ONECAT_VISION:-0}" "${ONECAT_BIN}"
  printf ' %q' "$@"
  printf '\n'
  nvidia-smi --query-gpu=index,name,uuid,memory.used,power.limit,clocks.sm,temperature.gpu --format=csv,noheader
} | tee -a "${LOG}"
ONECAT_VISION="${ONECAT_VISION:-0}" "${ONECAT_BIN}" bench "$@" 2>&1 | tee -a "${LOG}"
