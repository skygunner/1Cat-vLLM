#!/usr/bin/env bash
# Prepare the in-tree deployment using the existing SM70 build, without starting it.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ $# == 0 ]] || { echo 'usage: install.sh' >&2; exit 1; }
if [[ ! -e "$HERE/config.env" ]]; then
  (umask 077; set -C; cat "$HERE/config.example.env" > "$HERE/config.env")
fi
# shellcheck source=lib/common.sh
source "$HERE/lib/common.sh"
load_profile "$DEFAULT_PROFILE"
check_binaries
mkdir -p "$LOG_DIR" "$ONECAT_CACHE_DIR"
printf 'Configured %s. Start with bash %q\n' "$PROFILE_NAME" "$HERE/deploy.sh"
