#!/usr/bin/env bash
# P13 trial launcher for the standalone kit (may be invoked via a symlink at kit root).
set -Eeuo pipefail
SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
HERE="$(dirname "${SELF}")"
KIT_ROOT="$(cd "${HERE}/../.." && pwd)"

# Pin the kit's own engine and DSO so stale host overrides cannot leak in.
export ONECAT_REPO_ROOT="${KIT_ROOT}"
export ONECAT_SM70_LIB_DIR="${KIT_ROOT}/build/cpp"
unset ONECAT_BACKEND_LIB ONECAT_BACKEND_LIB_DIR ONECAT_SM86_LIB_DIR
export LOG_DIR="${KIT_ROOT}/logs"
export SERVE_HOST="${SERVE_HOST:-127.0.0.1}"

usage='usage: p13.sh [start|c4|status|stop]'

verify_kit() {
  [[ -f "${KIT_ROOT}/SHA256SUMS" ]] ||
    { printf 'ERROR: missing %s\n' "${KIT_ROOT}/SHA256SUMS" >&2; exit 1; }
  (cd "${KIT_ROOT}" && sha256sum -c --status SHA256SUMS) ||
    { printf 'ERROR: SHA256SUMS verification failed\n' >&2; exit 1; }
}

status() {
  [[ -f "${PIDFILE}" ]] || die "no P13 pidfile at ${PIDFILE}"
  local pid i concurrency='' profile=''
  local -a argv=() expected=(serve --model "$MODEL_DIR" --host "$SERVE_HOST"
    --port "$SERVE_PORT" --served-name "$SERVED_NAME")
  pid="$(cat "${PIDFILE}")"
  [[ "${pid}" =~ ^[0-9]+$ ]] || die "bad pid in pidfile: ${pid}"
  kill -0 "${pid}" 2>/dev/null || die "pid ${pid} is not running"
  [[ /proc/${pid}/exe -ef ${ONECAT_BIN} ]] || die "pid ${pid} is not this kit's onecat"
  mapfile -d '' -t argv < "/proc/${pid}/cmdline"
  # Same fixed argument prefix as stop-server.sh before trusting the pidfile.
  for i in "${!expected[@]}"; do
    [[ ${argv[i+1]:-} == "${expected[i]}" ]] ||
      die "pid ${pid} does not match this deployment"
  done
  for ((i = 1; i < ${#argv[@]}; i++)); do
    [[ ${argv[i]} == --max-concurrency ]] && concurrency=${argv[i+1]:-}
  done
  case "${concurrency}" in
    2) profile=p13-c2-256k ;;
    4) profile=p13-c4-shared-256k ;;
    *) die "pid ${pid} is not a P13 trial server" ;;
  esac
  printf 'P13 profile=%s pid=%s %s\n' "${profile}" "${pid}" "${CLIENT_URL}"
  bash "${HERE}/check-health.sh"
}

cmd=${1-start}
[[ $# -le 1 ]] || { printf 'ERROR: %s\n' "$usage" >&2; exit 1; }
case "$cmd" in
  start|c4)
    verify_kit
    if [[ $cmd == c4 ]]; then profile=p13-c4-shared-256k; else profile=p13-c2-256k; fi
    bash "${HERE}/start-server.sh" "$profile" --background
    ;;
  stop) bash "${HERE}/stop-server.sh" ;;
  status)
    # Load shared config only for status; start/stop children load it themselves.
    # shellcheck source=lib/common.sh
    source "${HERE}/lib/common.sh"
    LOG_DIR="${KIT_ROOT}/logs"
    PIDFILE="${LOG_DIR}/onecat-serve.pid"
    status
    ;;
  *) printf 'ERROR: %s\n' "$usage" >&2; exit 1 ;;
esac
