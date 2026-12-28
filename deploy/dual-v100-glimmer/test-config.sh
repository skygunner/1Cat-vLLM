#!/usr/bin/env bash
# Exercise the shared launch checks without changing hardware or opening a port.
set -euo pipefail
source "$(dirname "$0")/lib/common.sh"

# Production sizes must differ only in their total context limit.
production_args() {
  local size=$1 limit=$(($1 * 1024))
  unset ONECAT_GLIMMER_PREFIX_SLOTS ONECAT_PARTS_MIN
  load_profile "phase2-prefill-${size}k"
  [[ $PROFILE_NAME == "phase2-prefill-${size}k" && $PROFILE_USE_DFLASH2 == 1 &&
     $ONECAT_VISION == 0 && ${ONECAT_GLIMMER_PREFIX_SLOTS:-} == 8 &&
     " ${PROFILE_ARGS[*]} " == *" --max-context $limit "* ]] || die "invalid ${size}K profile"
  [[ $(printenv ONECAT_PARTS_MIN) == 1537 ]] || die "invalid ${size}K ONECAT_PARTS_MIN default"
  printf '%q ' "${PROFILE_ARGS[@]/#$limit/CONTEXT}"
}
reference=$(production_args 256)
for args in "$(production_args 128)" "$(production_args 192)"; do
  [[ $args == "$reference" ]] || die "production arguments differ beyond --max-context"
done
for parts in 1025 0; do
  got=$(
    ONECAT_PARTS_MIN=$parts
    load_profile phase2-prefill-256k
    printenv ONECAT_PARTS_MIN
  )
  [[ $got == "$parts" ]] || die "ONECAT_PARTS_MIN=$parts override lost"
done

nvidia-smi() {
  case "$1" in
    --query-gpu=index,*)
      case "$4" in
        0|GPU-a) echo '0, GPU-a, V100, 16160, 16000, 250.00' ;;
        1|GPU-b) echo "1, GPU-b, V100, 16160, ${free1:-16000}, $watts" ;;
        2) echo '2, GPU-c, T1000, 4096, 4000, 50.00' ;;
        *) return 1 ;;
      esac ;;
    topo) printf '  \033[4mGPU0 GPU1 GPU2\033[0m\nGPU0 X %s NV2\nGPU1 NV6 X SYS\n' "${link:-NV6}" ;;
    --query-compute-apps=*) return 0 ;;
    *) return 1 ;;
  esac
}
watts=250
CUDA_VISIBLE_DEVICES=1,0
check_gpus
[[ $CUDA_VISIBLE_DEVICES == GPU-b,GPU-a ]] || die 'lost selected GPU order'
for mask in '' 0 0,0 0,2 0,1,2; do
  if (CUDA_VISIBLE_DEVICES=$mask check_gpus) 2>/dev/null; then die "accepted GPU mask $mask"; fi
done
CUDA_VISIBLE_DEVICES=0,1
if (free1=1000 check_gpus) 2>/dev/null; then die 'accepted GPU1 with insufficient free memory'; fi
if (link=SYS check_gpus) 2>/dev/null; then die 'accepted NVLink to an unrelated GPU'; fi
(
  SERVE_HOST=::1
  source "$SCRIPT_DIR/lib/common.sh"
  [[ $CLIENT_URL == "http://[::1]:$SERVE_PORT" && $CLIENT_HOST == ::1 ]] || die 'invalid IPv6 loopback URL'
)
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
