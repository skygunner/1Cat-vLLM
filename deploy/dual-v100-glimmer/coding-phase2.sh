#!/usr/bin/env bash
# Replay the two frozen Rust prompts against an already running local server.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"
OUT=${1:?usage: coding-phase2.sh NEW-OUTPUT-DIRECTORY}
command -v jq >/dev/null || die 'jq is required'
url="http://${CLIENT_HOST}:${SERVE_PORT}"
[[ $CLIENT_HOST == 127.0.0.1 || $CLIENT_HOST == localhost ]] || die 'local service only'
umask 077
mkdir -- "$OUT"
for i in 1 2; do
  case $i in
    1) file=state_pool_budget; cap=8192
       task='Write a compact Rust unit test for a boundary case in the GPU prefix-state slot calculation. Include the code, not just a description.' ;;
    2) file=inkling2_layout; cap=16384
       task='Review the ring and tail sizing invariants, then write a Rust test for an unaligned sliding window. Include the code.' ;;
  esac
  git -C "$ONECAT_REPO_ROOT" show "50011b124e:crates/onecat-plan/src/$file.rs" > "$OUT/$i.rs"
  while :; do
    json="$OUT/$i-$cap.json"
    jq -n --arg model "$SERVED_NAME" --arg task "$task" --arg i "$i" --argjson cap "$cap" \
      --rawfile src "$OUT/$i.rs" '{model:$model,temperature:0,seed:42,max_tokens:$cap,
      messages:[{role:"user",content:("Rust maintenance task "+$i+". "+$task+"\n\n```rust\n"+$src+"\n```")}]}' |
      api_curl --fail-with-body -sS --max-time 420 -H 'Content-Type: application/json' \
        --data-binary @- "$url/v1/chat/completions" |
      jq '{finish:.choices[0].finish_reason,content:.choices[0].message.content,usage}' > "$json"
    if jq -e '.finish == "length"' "$json" >/dev/null && (( cap < 32768 )); then
      cap=32768
      continue
    fi
    jq -e '.finish == "stop" and (.content | type == "string" and test("\\S") and contains("#[test]") and (contains("<|message|>") | not))' "$json" >/dev/null || die "inspect $json"
    jq -r '.content' "$json" > "$OUT/$i.visible.txt"
    printf 'task=%d max_tokens=%d visible=%s\n' "$i" "$cap" "$OUT/$i.visible.txt"
    break
  done
done
