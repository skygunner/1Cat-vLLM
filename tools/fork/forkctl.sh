#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Local bookkeeping only. No fetch, checkout, push, deployment or inference.
set -euo pipefail
export LC_ALL=C GIT_OPTIONAL_LOCKS=0
cd "$(git rev-parse --show-toplevel)"
manifest=docs/fork/production.json
ledger=docs/fork/patches.tsv
base=$(cat docs/fork/upstream.lock)
prod=$(jq -er .build "$manifest")
tag=$(jq -er .tag "$manifest")
fail() { printf 'ERROR %s\n' "$*" >&2; exit 1; }
commit() { git rev-parse --verify --end-of-options "$1^{commit}"; }
complete() {
    local required built missing
    required=$(commit "$1")
    built=$(commit "$2")
    missing=$(git rev-list --count "$required" --not "$built")
    printf 'required=%s build=%s missing=%s\n' "$required" "$built" "$missing"
    git merge-base --is-ancestor "$required" "$built" && [[ $missing == 0 ]] ||
        fail 'history incomplete'
}
# Markdown code spans are literal.
# shellcheck disable=SC2016
render() {
    printf '# 1CatRT 补丁台账\n\n'
    printf '由 `bash tools/fork/forkctl.sh render` 生成，编辑 [源清单](docs/fork/patches.tsv)。[维护流程](docs/fork/README.md) · [生产回执](docs/fork/production.json)\n\n'
    printf '完整集成基线 `%s`。生产 `%s`，构建 `%s`。状态描述本地职责，PR 合并后仍须复评。\n\n' "$base" "$tag" "$prod"
    printf '| ID | 状态 | 本地职责 | 关联 PR | 复评重点 | 回归 |\n|---|---|---|---|---|---|\n'
    awk -F '\t' 'NR>1 {
        links=""; n=split($4,a,",")
        for (i=1;i<=n;i++) if(a[i]!="-")
            links=links (links?" ":"") "[#"a[i]"](https://github.com/1CatAI/1CatRT/pull/"a[i]")"
        print "| "$1" | "$2" | "$5" | "links" | "$6" | "$7" |"
    }' "$ledger"
}
check_ledger() {
    local tip hash listed row id extra=0 ids seen
    tip=$(commit "$1")
    [[ $base =~ ^[0-9a-f]{40}$ ]] || fail 'invalid upstream.lock'
    complete "$base" "$tip"
    awk -F '\t' '
      NR==1 {if($0!="id\tstate\tcommits\tprs\tscope\trecheck\tregression") exit 1; next}
      NF!=7 || $1!~/^[a-z0-9-]+$/ || used[$1]++ ||
      $2!~/^(active|local|history|shrunk|paused|absorbed|removed)$/ ||
      $3!~/^[a-f0-9]+(,[a-f0-9]+)*$/ ||
      $4!~/^(-|[0-9]+(,[0-9]+)*)$/ || !$5 || !$6 || !$7 || /[|\r]/ {exit 1}
      END{if(NR<2)exit 1}' "$ledger" || fail 'malformed or duplicate ledger row'
    declare -A index=()
    ids=$(awk -F '\t' 'NR>1{n=split($3,a,","); for(i=1;i<=n;i++) print $1,a[i]}' "$ledger")
    while read -r id listed; do
        [[ ${#listed} -ge 10 ]] || fail "short commit $listed"
        hash=$(commit "$listed")
        [[ ! -v index[$hash] ]] || fail "duplicate commit $hash"
        git merge-base --is-ancestor "$hash" "$tip" || fail "$id outside candidate: $hash"
        index[$hash]=$id
    done <<< "$ids"
    seen=$(git rev-list "$base..$tip")
    while read -r hash; do
        [[ -n $hash && ! -v index[$hash] ]] || continue
        # Skip record-only commits. Inspect merge resolutions separately.
        row=$(git diff-tree --no-commit-id --name-only -r --diff-merges=first-parent "$hash" -- . \
            ':(exclude)docs/fork' ':(exclude)tools/fork' ':(exclude)PATCHES.md' ':(exclude)AGENTS.md')
        if [[ -n $row ]]; then
            git show -s --format='UNTRACKED %h %s' "$hash" >&2
            extra=1
        fi
    done <<< "$seen"
    [[ $extra == 0 ]] || fail 'unregistered changes'
    render | diff -u PATCHES.md - || fail 'regenerate PATCHES.md'
    printf 'ledger rows=%s commits=%s OK\n' "$(awk 'END{print NR-1}' "$ledger")" "${#index[@]}"
}
verify_prod() {
    [[ $tag =~ ^dual-v100-glimmer-p[0-9]+([.][0-9]+)*$ && $prod =~ ^[a-f0-9]{40}$ ]] || fail 'invalid production identity'
    [[ $(commit refs/heads/prod) == "$prod" && $(commit "refs/tags/$tag") == "$prod" ]] || fail 'production ref mismatch'
    [[ $(git cat-file -t "refs/tags/$tag") == tag ]] || fail 'expected annotated tag'
    complete "$(jq -er .upstream_base "$manifest")" "$prod"
    complete "$prod" refs/heads/dev
    test -f "$(jq -er .evidence "$manifest")" || fail 'missing deployment receipt'
    printf 'prod=%s tag=%s\n' "$prod" "$tag"
}
remote() {
    local url refs expected actual
    for url in "$(git remote get-url --all fork)" "$(git remote get-url --push --all fork)"; do
        case "$url" in
          https://github.com/skygunner/1Cat-vLLM.git|git@github.com:skygunner/1Cat-vLLM.git) ;;
          *) fail 'unexpected fork URL or multiple destinations' ;;
        esac
    done
    verify_prod
    refs=(refs/heads/dev refs/heads/prod "refs/tags/$tag")
    expected=$(git show-ref --verify "${refs[@]}" |sort)
    actual=$(git ls-remote --refs fork "${refs[@]}" |tr '\t' ' ' |sort)
    printf '%s\n' "$actual"
    [[ $actual == "$expected" ]] || fail 'local/remote ref mismatch'
}
review() {
    local target tip common overlap sha id state sources prs rest files changed
    target=$(commit "$1")
    tip=$(commit "$2")
    check_ledger "$tip"
    common=$(git merge-base "$tip" "$target")
    printf 'target=%s tip=%s common=%s\n' "$target" "$tip" "$common"
    printf 'target commits absent from tip: %s\n' "$(git rev-list --count "$target" --not "$tip")"
    if git merge-base --is-ancestor "$target" "$tip"; then
        echo 'Already included by ancestry. Recheck behavior if needed.'
        return
    fi
    git merge-base --is-ancestor "$base" "$target" || fail 'divergent upstream lineage; inspect before integration'
    changed=$(git diff --name-only --no-renames "$common" "$target" |sort -u)
    while IFS=$'\t' read -r id state sources prs rest; do
        [[ $id != id && $state != history ]] || continue
        files=$(for sha in ${sources//,/ }; do
            git diff-tree -r --no-commit-id --name-only --diff-merges=first-parent --no-renames "$sha" || exit 1
        done |sort -u)
        overlap=$(comm -12 <(printf '%s\n' "$changed") <(printf '%s\n' "$files") |sed '/^$/d' |paste -sd, -)
        printf '%s [%s] PR=%s touched=%s\n' "$id" "$state" "$prs" "${overlap:--}"
    done < "$ledger"
    echo 'Path overlap is a review hint only. Check semantics, PR state and tests.'
}
case ${1:-status} in
    status) git status -sb; git show -s --format='%H %s' refs/heads/dev refs/heads/prod; verify_prod ;;
    render) render ;;
    check) check_ledger "${2:-HEAD}" ;;
    verify) complete "${2:?target}" "${3:?build}"; complete "${4:?prior-dev}" "$3" ;;
    remote) remote ;;
    deployed)
        verify_prod
        for path in crates/target/release/onecat build/cpp/lib1cat_sm70.so; do
            digest=$(jq -er --arg p "$path" '.sha256[$p]' "$manifest")
            [[ $digest =~ ^[a-f0-9]{64}$ ]] || fail "invalid digest for $path"
            printf '%s  %s\n' "$digest" "$path" |sha256sum -c -
        done ;;
    review) review "${2:?target}" "${3:-refs/heads/dev}" ;;
    *) fail 'usage: forkctl.sh status|check [tip]|render|review TARGET [tip]|verify TARGET BUILD PRIOR_DEV|deployed|remote' ;;
esac
