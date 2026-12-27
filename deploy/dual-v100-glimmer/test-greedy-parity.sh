#!/usr/bin/env bash
# Run once per fresh, isolated server. Compare greedy IDs with and without top logprobs.
set -euo pipefail
umask 077
mode=${1:?expected reference or verify}
dir=${2:?expected evidence directory}
port=${3:?expected loopback port}
[[ $port =~ ^[0-9]+$ && ( $mode == reference || $mode == verify ) ]] || exit 2
mkdir -p "$dir"
for i in {1..10}; do
  prompt="Describe $i properties of the integer $((i * 17 + 1)). Explain each carefully."
  file="$dir/$mode.$i"
  jq -n --arg p "$prompt" --arg mode "$mode" '{
    model:"muse-glimmer-1.5-30b",messages:[{role:"user",content:$p}],
    temperature:0,seed:42,stream:false,return_token_ids:true,
    thinking_budget:96,max_tokens:160,
    chat_template_kwargs:{enable_thinking:true,reasoning_effort:"high"}
  } + (if $mode=="reference" then {logprobs:true,top_logprobs:5} else {} end)' |
    curl -fsS --noproxy '*' --max-time 30 "http://127.0.0.1:$port/v1/chat/completions" \
      -H 'Content-Type: application/json' -d @- >"$file"
  jq -e --arg mode "$mode" '
    .timings.draft_n > 0 and .usage.completion_tokens_details.reasoning_tokens <= 96
    and (.choices[0].token_ids | length) == 160
    and ($mode != "reference" or (.choices[0].logprobs.content | length) == 160)
  ' "$file" >/dev/null
  if [[ $mode == verify ]]; then
    jq -es 'length == 2 and (.[0].usage.prompt_cache_hit_tokens == .[1].usage.prompt_cache_hit_tokens)
      and (.[0].choices[0].token_ids == .[1].choices[0].token_ids)' \
      "$dir/reference.$i" "$file" >/dev/null || { echo "Mismatch at request $i" >&2; exit 1; }
  fi
done
echo "$mode passed for 10 requests"
