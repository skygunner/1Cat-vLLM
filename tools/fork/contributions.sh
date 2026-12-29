#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Print the live contribution list and test inclusion in a pinned local commit.
set -euo pipefail
export LC_ALL=C GIT_OPTIONAL_LOCKS=0
cd "$(git rev-parse --show-toplevel)"
target=$(git rev-parse --verify --end-of-options "${1:?local target required}^{commit}")
printf 'target=%s\n' "$target"
# Filter by author on the server. Refuse truncation at the query bound.
rows=$(gh pr list -R 1CatAI/1CatRT --author skygunner --state all --limit 1000 \
    --json number,state,mergeCommit,headRefOid,headRefName \
    --jq '.[] | [.number,.state,(.mergeCommit.oid // "-"),.headRefOid,.headRefName] | @tsv')
[[ $(wc -l <<<"$rows") -lt 1000 ]] || { echo 'Split the query by creation date.' >&2; exit 1; }
[[ -n $rows ]] || { echo 'No PR records. Verify GitHub access and repository.' >&2; exit 1; }
printf 'PR\tSTATE\tIN_TARGET\tPATCH\tHEAD\tBRANCH\n'
while IFS=$'\t' read -r number state merged head branch; do
    ids=$(awk -F '\t' -v n="$number" 'index(","$4",",","n","){print $1}' docs/fork/patches.tsv |paste -sd, -)
    included=-
    if [[ $state == MERGED ]]; then
        included=unknown
        if git cat-file -e "$merged^{commit}" 2>/dev/null; then
            if git merge-base --is-ancestor "$merged" "$target"; then included=yes
            elif [[ $? == 1 ]]; then included=no
            else exit 1
            fi
        fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$number" "$state" "$included" "${ids:-UNMAPPED}" "$head" "$branch"
done <<<"$rows"
echo 'Ancestry alone cannot establish equivalent behavior.'
