#!/usr/bin/env bash
# The profile size covers templated input, reasoning and visible output together.
# Optional positional args after the size: concurrency, prefill chunk, prefix slots.
PROFILE_NAME="phase2-prefill-${1}k"
PROFILE_USE_DFLASH2=1
ONECAT_VISION=0
export ONECAT_GLIMMER_PREFIX_SLOTS="${4:-8}"
export ONECAT_PARTS_MIN="${ONECAT_PARTS_MIN:-1537}"
PROFILE_ARGS=(
  --tp 2
  --mtp-steps 7
  --max-context "$(( $1 * 1024 ))"
  --max-concurrency "${2:-1}"
  --prefill-chunk "${3:-4096}"
  --gpu-memory-util 0.96
  --kv-codec int8
  --no-cudagraph
)
