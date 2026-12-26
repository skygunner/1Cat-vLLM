#!/usr/bin/env bash
# Cold exact-token bench; the profile's context must include the decode allowance.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"
name=${1:?usage: bash bench-phase2.sh profile logfile comma-separated-input-tokens [decode-steps]}
log=${2:?provide a log path}
lens=${3:?provide exact input token counts}
decode=${4:-128}
[[ $name =~ ^[a-z0-9-]+$ && -f ${HERE}/profiles/${name}.env ]] || die 'unknown profile'
[[ $lens =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ && $decode =~ ^[1-9][0-9]*$ ]] || die 'invalid token counts'
# shellcheck disable=SC1090
source "${HERE}/profiles/${name}.env"
export ONECAT_VISION
check_binaries
check_gpus
args=(--model "$MODEL_DIR" "${PROFILE_ARGS[@]}" --prefix-mode cold --prefill-lens "$lens" --decode-steps "$decode")
if [[ $PROFILE_USE_DFLASH2 == 1 ]]; then args+=(--dflash2-dir "$DFLASH2_DIR"); fi
exec bash "${HERE}/benchmark.sh" "$log" -- "${args[@]}"
