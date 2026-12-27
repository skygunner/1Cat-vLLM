#!/usr/bin/env bash
# Exercise the shared launch checks without changing hardware or opening a port.
set -euo pipefail
source "$(dirname "$0")/lib/common.sh"

# Production sizes must differ only in their total context limit.
production_args() {
  local size=$1 limit=$(($1 * 1024))
  unset ONECAT_GLIMMER_PREFIX_SLOTS
  load_profile "phase2-prefill-${size}k"
  [[ $PROFILE_NAME == "phase2-prefill-${size}k" && $PROFILE_USE_DFLASH2 == 1 &&
     $ONECAT_VISION == 0 && ${ONECAT_GLIMMER_PREFIX_SLOTS:-} == 8 &&
     " ${PROFILE_ARGS[*]} " == *" --max-context $limit "* ]] || die "invalid ${size}K profile"
  printf '%q ' "${PROFILE_ARGS[@]/#$limit/CONTEXT}"
}
reference=$(production_args 256)
for args in "$(production_args 128)" "$(production_args 192)"; do
  [[ $args == "$reference" ]] || die "production arguments differ beyond --max-context"
done

nvidia-smi() {
  case "$1" in
    --query-gpu=index,*) printf '0, V100, 16160, 250.00\n1, V100, 16160, %s\n' "$watts" ;;
    topo) echo 'GPU0 X NV6' ;;
    --query-compute-apps=*) return 0 ;;
    --query-gpu=memory.free) echo 16000 ;;
    *) return 1 ;;
  esac
}
for profile in "$SCRIPT_DIR"/profiles/*.env; do
  name=${profile##*/}
  load_profile "${name%.env}"
  if [[ $PROFILE_NAME =~ -([0-9]+)k$ ]]; then
    limit=$((BASH_REMATCH[1] * 1024))
    [[ " ${PROFILE_ARGS[*]} " == *" --max-context $limit "* ]] || die "wrong context for $PROFILE_NAME"
  fi
  for watts in 150.00 250 300; do check_gpus; done
  for watts in 149.99 N/A; do
    if (check_gpus) 2>/dev/null; then die "accepted $watts W"; fi
  done
  echo "$PROFILE_NAME passed"
done
SERVE_HOST=0.0.0.0
ONECAT_API_KEY=''
if (check_serve_config) 2>/dev/null; then die 'accepted an unauthenticated wildcard bind'; fi
