#!/usr/bin/env bash
# Usage: start-server.sh [profile] [--background]
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"

usage='usage: start-server.sh [profile] [--background]'
PROFILE=$DEFAULT_PROFILE
if (( $# )) && [[ $1 != --background ]]; then
  PROFILE=$1
  shift
fi
MODE=${1-foreground}
[[ $# -le 1 && ( $MODE == foreground || $MODE == --background ) ]] || die "$usage"
load_profile "$PROFILE"

check_binaries
check_serve_config
check_gpus
check_port_free
mkdir -p "${LOG_DIR}"

ARGS=(serve --model "${MODEL_DIR}" --host "${SERVE_HOST}" --port "${SERVE_PORT}"
      --served-name "${SERVED_NAME}" "${PROFILE_ARGS[@]}"
      --default-max-tokens "$DEFAULT_MAX_TOKENS"
      --default-thinking-budget "$DEFAULT_THINKING_BUDGET"
      --default-chat-template-kwargs "{\"enable_thinking\":$DEFAULT_ENABLE_THINKING,\"reasoning_effort\":\"$DEFAULT_REASONING_EFFORT\"}")
if [[ "${PROFILE_USE_DFLASH2}" == "1" ]]; then
  ARGS+=(--dflash2-dir "${DFLASH2_DIR}")
fi

printf 'Profile=%s ONECAT_VISION=%s\nCommand:' "${PROFILE_NAME}" "${ONECAT_VISION}"
printf ' %q' "${ONECAT_BIN}" "${ARGS[@]}"
printf '\n'

# Preflight plan (informational). The `plan` subcommand has no --no-cudagraph flag
# and assumes CUDA-graph overhead, so profiles using --no-cudagraph would be
# falsely rejected (e.g. FP16 128K at util 0.96). Serve itself enforces the
# strict plan with the profile's real flags; --no-strict here only avoids the
# false rejection while still catching parse/config errors.
PLAN_ARGS=()
_skip_next=0
for _a in "${PROFILE_ARGS[@]}"; do
  if [[ "${_a}" == "--no-cudagraph" ]]; then continue; fi
  PLAN_ARGS+=("${_a}")
done
if [[ "${PROFILE_USE_DFLASH2}" == "1" ]]; then
  PLAN_ARGS+=(--dflash2-dir "${DFLASH2_DIR}")
fi
"${ONECAT_BIN}" plan --no-strict --model "${MODEL_DIR}" "${PLAN_ARGS[@]}" \
  > "${LOG_DIR}/plan-${PROFILE_NAME}.log" 2>&1 \
  || { cat "${LOG_DIR}/plan-${PROFILE_NAME}.log" >&2; die "planner preflight failed ${PROFILE_NAME}"; }

export ONECAT_API_KEY
if [[ "${MODE}" == "--background" ]]; then
  local_log="${LOG_DIR}/serve-${PROFILE_NAME}.log"
  nohup "${ONECAT_BIN}" "${ARGS[@]}" > "${local_log}" 2>&1 &
  echo $! > "${PIDFILE}"
  printf 'pid=%s log=%s\nwaiting for /ready ...\n' "$(cat "${PIDFILE}")" "${local_log}"
  if ! wait_health; then
    tail -n 50 "${local_log}" >&2 || true
    die "server did not become ready; see ${local_log}"
  fi
  printf 'READY http://%s:%s (profile %s)\n' "${SERVE_HOST}" "${SERVE_PORT}" "${PROFILE_NAME}"
else
  exec "${ONECAT_BIN}" "${ARGS[@]}"
fi
