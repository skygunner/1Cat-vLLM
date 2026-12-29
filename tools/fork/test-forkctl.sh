#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Offline tests. All writes go into a new disposable repository.
set -euo pipefail
ctl="$(cd "$(dirname "$0")" && pwd)/forkctl.sh"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
unset GIT_INDEX_FILE GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
cd "$tmp"
git init -q -b dev
git config user.name Test
git config user.email test@example.invalid
commit() { git add "$1"; git commit -qm fixture; }
reject() {
    if "$@" >err 2>&1; then echo "unexpected success: $*" >&2; exit 1; fi
}
echo base >src
commit src
base=$(git rev-parse HEAD)
git switch -qc upstream
echo upstream >src
commit src
git switch -q dev
echo fork >src
commit src
build=$(git rev-parse HEAD)
git branch prod
git tag -a dual-v100-glimmer-p1 -m fixture
mkdir -p docs/fork
echo "$base" >docs/fork/upstream.lock
printf 'id\tstate\tcommits\tprs\tscope\trecheck\tregression\nfix\tactive\t%s\t42\ttopic\tcheck\ttest\n' "$build" >docs/fork/patches.tsv
echo record >docs/fork/receipt
printf '{"build":"%s","tag":"dual-v100-glimmer-p1","upstream_base":"%s","evidence":"docs/fork/receipt"}\n' "$build" "$base" >docs/fork/production.json
"$ctl" render >PATCHES.md
commit docs
commit PATCHES.md
"$ctl" status >/dev/null
"$ctl" check >/dev/null
"$ctl" verify "$base" HEAD "$build" >/dev/null
"$ctl" review upstream >review.log
grep -q 'touched=src' review.log
reject "$ctl" verify upstream HEAD "$base"
reject "$ctl" verify "$base" upstream "$build"
reject "$ctl" deployed
reject "$ctl" remote
# Serve the fixture's refs locally, without contacting GitHub.
printf 'exec git upload-pack .\n' >mock-ssh
export GIT_SSH_COMMAND='sh ./mock-ssh' GIT_SSH_VARIANT=simple
git remote add fork git@github.com:tarnik-ai/1CatRT.git
"$ctl" remote >/dev/null
git remote set-url --push fork git@github.com:1CatAI/1CatRT.git
reject "$ctl" remote
grep -q 'unexpected fork URL' err
echo stale >>PATCHES.md
reject "$ctl" check
"$ctl" render >PATCHES.md
cp docs/fork/patches.tsv backup
tail -1 backup | sed 's/^fix/duplicate/' >>docs/fork/patches.tsv
"$ctl" render >PATCHES.md
reject "$ctl" check
cp backup docs/fork/patches.tsv
"$ctl" render >PATCHES.md
echo changed >>src
commit src
reject "$ctl" check
git branch -f prod HEAD
reject "$ctl" status
echo 'forkctl tests passed'
