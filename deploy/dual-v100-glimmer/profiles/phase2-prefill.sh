#!/usr/bin/env bash
# Sourced with the input size in Ki tokens. Leave 4096 positions for generation.
PROFILE_NAME="phase2-prefill-${1}k"
PROFILE_USE_DFLASH2=1
ONECAT_VISION=0
export ONECAT_GLIMMER_PREFIX_SLOTS=8
PROFILE_ARGS=(
  --tp 2
  --mtp-steps 7
  --max-context "$(( $1 * 1024 + 4096 ))"
  --max-concurrency 1
  --prefill-chunk 4096
  --gpu-memory-util 0.96
  --kv-codec int8
  --no-cudagraph
)
