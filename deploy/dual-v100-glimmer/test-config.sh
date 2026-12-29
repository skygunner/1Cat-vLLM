#!/usr/bin/env bash
# Exercise the shared launch checks without changing hardware or opening a port.
set -euo pipefail
source "$(dirname "$0")/lib/common.sh"

model_dir=$MODEL_DIR
dflash_dir=$DFLASH2_DIR
# Exact profile identity: name, flags, slots, threshold, and untouched model paths.
check_profile() {
  local name=$1 concurrency=$2 chunk=$3 slots=$4 limit=$(( $5 * 1024 ))
  local expected=(--tp 2 --mtp-steps 7 --max-context "$limit" --max-concurrency "$concurrency"
    --prefill-chunk "$chunk" --gpu-memory-util 0.96 --kv-codec int8 --no-cudagraph)
  unset ONECAT_GLIMMER_PREFIX_SLOTS ONECAT_PARTS_MIN
  local max_tokens=$DEFAULT_MAX_TOKENS thinking_budget=$DEFAULT_THINKING_BUDGET
  local enable_thinking=$DEFAULT_ENABLE_THINKING reasoning_effort=$DEFAULT_REASONING_EFFORT
  load_profile "$name"
  [[ $DEFAULT_MAX_TOKENS == "$max_tokens" && $DEFAULT_THINKING_BUDGET == "$thinking_budget" &&
     $DEFAULT_ENABLE_THINKING == "$enable_thinking" && $DEFAULT_REASONING_EFFORT == "$reasoning_effort" ]] ||
    die "$name changed generation settings"
  [[ $PROFILE_NAME == "$name" && $PROFILE_USE_DFLASH2 == 1 && $ONECAT_VISION == 0 &&
     ${ONECAT_GLIMMER_PREFIX_SLOTS:-} == "$slots" ]] || die "invalid $name profile"
  [[ $(printenv ONECAT_PARTS_MIN) == 1537 ]] || die "invalid $name ONECAT_PARTS_MIN default"
  [[ ${PROFILE_ARGS[*]} == "${expected[*]}" ]] || die "invalid $name arguments: ${PROFILE_ARGS[*]}"
  [[ $MODEL_DIR == "$model_dir" && $DFLASH2_DIR == "$dflash_dir" ]] || die "$name changed model paths"
}
for size in 128 192 256; do check_profile "phase2-prefill-${size}k" 1 4096 8 "$size"; done
check_profile p13-c2-256k 2 4096 8 256
check_profile p13-c4-shared-256k 4 2560 16 256

for name in phase2-prefill-192k phase2-prefill-256k p13-c2-256k p13-c4-shared-256k; do
  for parts in 0 1025; do
    got=$(
      ONECAT_PARTS_MIN=$parts
      load_profile "$name"
      printenv ONECAT_PARTS_MIN
    )
    [[ $got == "$parts" ]] || die "$name ONECAT_PARTS_MIN=$parts override lost"
  done
done
[[ $DEFAULT_PROFILE == phase2-prefill-192k ]] ||
  die 'expected the 192K single-client production profile'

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
ONECAT_HARDENED=false
if (check_serve_config) 2>/dev/null; then die 'accepted an unauthenticated wildcard bind'; fi
SERVE_HOST=127.0.0.1
check_serve_config
ONECAT_HARDENED=true
if (check_serve_config) 2>/dev/null; then die 'accepted Hardened without a key'; fi
