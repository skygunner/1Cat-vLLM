#!/usr/bin/env bash
# Include externally launched servers, regardless of port, model or installation.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"

servers=$(onecat_servers) || die 'cannot list onecat processes'
if [[ -z $servers ]]; then
  echo 'no onecat serve instances running'
  exit 0
fi

# Default 30s request drain plus 15s for teardown.
wait_seconds=45
pending=()
failed=0
for pid in $servers; do
  if kill -TERM "$pid"; then
    pending+=("$pid")
  elif [[ -d /proc/$pid ]]; then
    failed=1
  fi
done
for ((i = 0; i < wait_seconds && ${#pending[@]}; i++)); do
  sleep 1
  for index in "${!pending[@]}"; do
    pid=${pending[index]}
    if ! kill -0 "$pid" 2>/dev/null || [[ ! -L /proc/$pid/exe ]]; then
      echo "stopped pid $pid"
      unset 'pending[index]'
    fi
  done
done
(( ${#pending[@]} == 0 )) || die "still running after ${wait_seconds}s: ${pending[*]}"
(( failed == 0 )) || die 'could not signal all onecat servers'
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
fi
