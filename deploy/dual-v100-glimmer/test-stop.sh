#!/usr/bin/env bash
# Isolate discovery and signals from real servers, even on a busy deployment host.
set -Eeuo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(mktemp -d)
cd "$work"
trap 'kill $(jobs -pr) 2>/dev/null || true; rm -f serve bench lib/common.sh stop-server.sh; rmdir lib "$work"' EXIT
mkdir lib
cp "$HERE/lib/common.sh" lib/
cp "$HERE/stop-server.sh" .
HERE=$PWD
printf 'while true; do sleep 1; done\n' > serve
cp serve bench
bash serve --port 18001 & first=$!
bash serve --port 18002 & second=$!
bash bench serve & bench=$!

pgrep() {
  [[ $* == '-x onecat' ]] || return 2
  command pgrep -P "$$" -x bash
}
run_stop() (
  kill() {
    [[ $2 == "$first" || $2 == "$second" ]] || exit 1
    builtin kill "$@"
  }
  # shellcheck source=stop-server.sh
  source "$HERE/stop-server.sh"
)
run_stop
for server in "$first" "$second"; do
  result=0
  wait "$server" || result=$?
  [[ $result == 143 ]]
done
kill -0 "$bench"
run_stop
kill -0 "$bench"

# Simulate time passing without signalling the remaining process.
simulate() (
  local elapsed=0 mode=$1
  pgrep() { echo "$bench"; }
  sleep() { ((elapsed+=1)); }
  kill() {
    [[ $2 == "$bench" ]] || exit 1
    if [[ $1 == -TERM ]]; then [[ $mode != denied ]]; return; fi
    [[ $mode == timeout || $elapsed -lt 31 ]]
  }
  # Use a controlled argv so the discovery filter accepts this dummy PID.
  mapfile() { argv=(bash serve); }
  # shellcheck source=stop-server.sh
  source "$HERE/stop-server.sh"
  [[ $elapsed == 31 ]]
)
simulate drain
for mode in timeout denied; do
  if result=$(simulate "$mode" 2>&1); then exit 1; fi
  if [[ $mode == timeout ]]; then [[ $result == *'still running after 45s'* ]];
  else [[ $result == *'could not signal'* ]]; fi
done
kill -0 "$bench"
