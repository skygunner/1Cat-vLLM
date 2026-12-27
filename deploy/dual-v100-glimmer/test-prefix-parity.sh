#!/usr/bin/env bash
# Paired prefix-parity client (CPU-side; loopback HTTP only).
# Usage: test-prefix-parity.sh reference|verify <dir> <port> [wide|short|samehit]
set -euo pipefail
umask 077
mode=${1:?expected reference or verify}
dir=${2:?expected evidence dir}
port=${3:?expected loopback port}
profile=${4:-wide}
[[ $mode == reference || $mode == verify ]] || exit 2
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] || exit 2
(( port <= 65535 )) || exit 2
[[ $profile == wide || $profile == short || $profile == samehit ]] || exit 2
mkdir -p "$dir"
url="http://127.0.0.1:$port/v1/chat/completions"
fails=0
[[ $profile == short ]] && reps='[44,56,68,96,92,20]' \
  || reps='[300,600,900,1200,1500,1700]'
# Samehit: pairs 1-3 reuse the wide geometry, but pair 3 A drops 900 -> 324 reps
# (576 tokens) as the cache-reuse control probe.
[[ $profile == samehit ]] && pairs=(1 2 3) || pairs=(1 2 3 4 5 6)
[[ $profile == samehit ]] && areps='[300,600,324,1200,1500,1700]' || areps=$reps
# Aligned A geometry: drop last D list numbers, append M words -> A_len % 16 == 0.
A_DROP=(3 1 0 0 3 0)
A_ADD=(2 0 1 5 2 1)

gen() { # pair, max_tokens, a|b [reps] -> request JSON on stdout
  jq -n --argjson i "$1" --argjson m "$2" --arg kind "$3" --argjson reps "${4:-$reps}" \
    --argjson d "${A_DROP[$(( $1 - 1 ))]}" --argjson a "${A_ADD[$(( $1 - 1 ))]}" '
    def w: ["red","blue","green","gold","iron","sand"];
    def sw: ["north","south","east","west","up","down"];
    def suf: [48,64,80,112,160,240];
    ($i - 1) as $j
    | (([range(0; $reps[$j]) | w[$j]] | join(" ")) + " Facts: the list is "
       + ([range(0; if $kind == "a" then 24 - $d else 24 end) | $i * 37 + .]
          | map(tostring) | join(", ")) + ".") as $shared
    | (if $kind == "a" then $shared + " Stop."
         + (if $a > 0 then " " + ([range(0; $a)
             | ["red","blue","green","gold","iron"][.]] | join(" ")) else "" end)
       else $shared + " Continue: " + ([range(0; suf[$j])
             | sw[. % 6]] | join(" "))
       end) as $user
    | {model:"muse-glimmer-1.5-30b", temperature:0, seed:42, stream:false,
       return_token_ids:true, thinking_budget:64, max_tokens:$m,
       chat_template_kwargs:{enable_thinking:true, reasoning_effort:"high"},
       messages:[{role:"system",
         content:"Careful assistant. Anchor p12pair-\($i)-\($i * 104729). Follow the user list instructions."},
         {role:"user", content:$user}]}
    | if $kind == "b" then . + {logprobs:true, top_logprobs:5} else . end'
}
post() { curl -fsS --noproxy '*' --max-time 120 "$url" -H 'Content-Type: application/json' -d @"$1" -o "$2"; }
# Shared one-document validator: one choice, allowed finish, ids vs completion,
# top-5 (or sole <|eom|> at 0, requiring some top-5), chosen logprob, usage math.
# shellcheck disable=SC2016
JQV='def isint: type=="number" and isfinite and .==floor and .>=0; def num: type=="number" and isfinite;
def uok($x): ($x.usage|type=="object")
  and ($x.usage.prompt_tokens|isint and .>0)
  and ($x.usage.completion_tokens|isint and .>0)
  and ($x.usage.prompt_cache_hit_tokens|isint) and ($x.usage.prompt_cache_miss_tokens|isint)
  and $x.usage.prompt_cache_hit_tokens + $x.usage.prompt_cache_miss_tokens == $x.usage.prompt_tokens
  and ($x.timings.prompt_ms|num);
def topok($e): $e.top_logprobs as $t | ($t|type=="array")
  and any($t[]; .token==$e.token and .logprob==$e.logprob)
  and ((($t|length)==5 and all($t[]; type=="object" and (.token|type=="string")
       and (.logprob|num))) or (($t|length)==1 and $e.token=="<|eom|>"
       and $e.logprob==0 and $t[0].token=="<|eom|>" and $t[0].logprob==0));
def eok($e): ($e|type=="object") and ($e.token|type=="string" and length>0) and ($e.logprob|num) and topok($e);
def cok: type=="object" and (.finish_reason=="stop" or .finish_reason=="length") and (.token_ids|type=="array" and length>0 and all(.[]; isint));
def okb($r): $r|type=="object" and ($r.choices|type=="array" and length==1)
  and ($r.choices[0]|cok) and (($r.choices[0].token_ids|length)==$r.usage.completion_tokens)
  and ($r.choices[0].logprobs.content|type=="array" and length==($r.choices[0].token_ids|length))
  and all($r.choices[0].logprobs.content[]; eok(.))
  and any($r.choices[0].logprobs.content[]; (.top_logprobs|length)==5) and uok($r);
def oka($a): $a|type=="object" and ($a.choices|type=="array" and length==1)
  and ($a.choices[0]|cok) and ($a.choices[0].token_ids|length)==1
  and $a.usage.completion_tokens==1 and uok($a);
def fd($x; $y): ([($x|length), ($y|length)]|max) as $n | (first(range(0; $n)|select($x[.] != $y[.])) // -1) + 1;'
valid() { # file a|b
  jq -se --arg kind "$2" "$JQV"' (length == 1) and (if $kind == "a" then oka(.[0]) else okb(.[0]) end)' \
    "$1" >/dev/null 2>&1
}
bad() { printf 'pair %s: FAIL malformed\n' "$1"; fails=$((fails + 1)); }
finish() {
  (( fails == 0 )) || { echo "prefix-parity FAIL: $fails/${#pairs[@]} pairs ($mode)" >&2; exit 1; }
  echo "prefix-parity ok: ${#pairs[@]} pairs ($mode)"
}

if [[ $mode == reference ]]; then
  for i in "${pairs[@]}"; do
    gen "$i" 1 a "$areps" > "$dir/req.$i.a.json"
    gen "$i" 128 b > "$dir/req.$i.b.json"
    if post "$dir/req.$i.b.json" "$dir/reference.$i.json" \
      && valid "$dir/reference.$i.json" b; then
      line=$(jq -r '"ref_hit=\(.usage.prompt_cache_hit_tokens) miss=\(.usage.prompt_cache_miss_tokens) tokens=\(.choices[0].token_ids|length)"' \
        "$dir/reference.$i.json")
      printf 'pair %s: ok %s\n' "$i" "$line"
    else
      bad "$i"
    fi
  done
  finish
  exit 0
fi
for i in "${pairs[@]}"; do
  if ! cmp -s <(gen "$i" 1 a "$areps") "$dir/req.$i.a.json" \
    || ! cmp -s <(gen "$i" 128 b) "$dir/req.$i.b.json"; then
    echo "request files missing, altered, or wrong profile ($profile)" >&2
    exit 1
  fi
done
for i in "${pairs[@]}"; do
  if [[ ! -f $dir/reference.$i.json ]] \
    || ! valid "$dir/reference.$i.json" b; then
    bad "$i"
    continue
  fi
  # Samehit warmup pairs (1, 2) post B only; pair 3 A is the control probe.
  afile=$dir/verify.$i.a.json
  if [[ $profile == samehit && $i != 3 ]]; then afile=/dev/null
  elif ! post "$dir/req.$i.a.json" "$afile"; then bad "$i"; continue; fi
  if ! post "$dir/req.$i.b.json" "$dir/verify.$i.b.json" \
    || ! valid "$dir/verify.$i.b.json" b \
    || { [[ $afile != /dev/null ]] && ! valid "$afile" a; }; then
    bad "$i"
    continue
  fi
  line=$(jq -rn --slurpfile R "$dir/reference.$i.json" \
    --slurpfile V "$dir/verify.$i.b.json" \
    --slurpfile A "$afile" --argjson i "$i" --arg p "$profile" "$JQV"'
    ($R[0]) as $r | ($V[0]) as $v | ($A[0]) as $a
    | ($r.choices[0]) as $rc | ($v.choices[0]) as $vc
    | ($rc.token_ids) as $ri | ($vc.token_ids) as $vi
    | ($rc.logprobs.content) as $rl | ($vc.logprobs.content) as $vl
    | fd($ri;$vi) as $idf | fd($rl;$vl) as $lpf
    | [$r.usage.prompt_cache_hit_tokens, $v.usage.prompt_cache_hit_tokens] as [$rh, $vh]
    | (if $idf == 0 then "none"
       elif ($ri[$idf - 1] != null) and ($vi[$idf - 1] != null)
       then "@\($idf):\($ri[$idf - 1])->\($vi[$idf - 1])"
       else "@\($idf):len\($ri|length)->len\($vi|length)" end) as $idd
    | (if $lpf == 0 then "none" else "\($lpf)" end) as $lpd
    | (($ri == $vi) and ($rl == $vl) and ($rc.finish_reason == $vc.finish_reason)
       and ($r.usage.prompt_tokens == $v.usage.prompt_tokens)
       and (if $p == "samehit"
            then ([{p:599,h:0},{p:915,h:0},{p:1231,h:48}][$i - 1]) as $e
              | ($r.usage.prompt_tokens == $e.p) and ($rh == $e.h) and ($vh == $e.h)
              and ($i != 3 or ($a.usage.prompt_tokens == 576
                  and $a.usage.prompt_cache_hit_tokens == 48))
            else ($a.usage.prompt_tokens % 16 == 0)
              and ($vh == $a.usage.prompt_tokens - 16) and ($vh > $rh) end)) as $good
    | (if $p == "samehit" and $i == 3
       then " a_hit=\($a.usage.prompt_cache_hit_tokens)"
          + " a_prompt=\($a.usage.prompt_tokens)" else "" end) as $ax
    | "\(if $good then "ok" else "FAIL mismatch" end) ref_hit=\($rh) ver_hit=\($vh)"
      + " miss=\($v.usage.prompt_cache_miss_tokens) id=\($idd) lp=\($lpd)\($ax)"')
  printf 'pair %s: %s\n' "$i" "$line"
  [[ $line == ok* ]] || fails=$((fails + 1))
done
finish
