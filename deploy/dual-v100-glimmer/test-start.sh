#!/usr/bin/env bash
# CPU-only readiness tests. Never read the deployment's private config.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(mktemp -d)
cd "$work"
trap 'kill $(jobs -pr) 2>/dev/null || true; rm -f lib/common.sh port err; rmdir lib "$work"' EXIT
mkdir lib
cp "$here/lib/common.sh" lib/
# shellcheck source=lib/common.sh
source lib/common.sh
node -e 'const s=require("net").createServer(); s.listen(0,"127.0.0.1",()=>console.log(s.address().port))' >port &
listener=$!
for ((i=0; i<100; i++)); do [[ -s port ]] && break; command sleep 0.02; done
read -r SERVE_PORT <port
attempts=0
api_curl() { ((++attempts >= 2)); }
sleep() { command sleep 0.02; }
wait_health "$listener"
[[ $attempts == 2 ]]
# An unrelated healthy listener must not mask a failed child.
bash -c 'sleep 0.1; exit 17' & child=$!
if wait_health "$child" 2>err; then exit 1; fi
grep -q 'status 17' err
[[ $attempts -lt 30 ]]
