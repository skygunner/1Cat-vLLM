#!/usr/bin/env bash
# Stop only the server recorded in PIDFILE whose cmdline matches onecat serve.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"

[[ -f "${PIDFILE}" ]] || die "no pidfile at ${PIDFILE}; refusing to kill anything"
pid="$(cat "${PIDFILE}")"
[[ "${pid}" =~ ^[0-9]+$ ]] || die "bad pid in pidfile: ${pid}"
kill -0 "${pid}" 2>/dev/null || { echo "pid ${pid} already gone"; rm -f "${PIDFILE}"; exit 0; }
mapfile -d '' -t argv < "/proc/$pid/cmdline"
# Match the fixed argument prefix of start-server.sh before signalling the PID.
[[ /proc/$pid/exe -ef $ONECAT_BIN ]] || die "pid $pid has a different executable"
expected=(serve --model "$MODEL_DIR" --host "$SERVE_HOST" --port "$SERVE_PORT" --served-name "$SERVED_NAME")
for i in "${!expected[@]}"; do
  [[ ${argv[i+1]:-} == "${expected[i]}" ]] || die "pid $pid does not match this deployment"
done
kill "${pid}"
for _ in $(seq 1 30); do
  kill -0 "${pid}" 2>/dev/null || break
  sleep 1
done
if kill -0 "${pid}" 2>/dev/null; then
  die "pid ${pid} still alive after SIGTERM; inspect manually"
fi
rm -f "${PIDFILE}"
echo "stopped pid ${pid}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
