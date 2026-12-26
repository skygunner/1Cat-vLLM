#!/usr/bin/env bash
# Start safely by default. Only an explicit switch may stop a managed server.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$HERE/lib/common.sh"
usage='usage: deploy.sh [rollback|restore]'
(( $# <= 1 )) || die "$usage"
case ${1-start} in
  start|restore) target=$DEFAULT_PROFILE ;;
  rollback) target=$FALLBACK_PROFILE ;;
  *) die "$usage" ;;
esac
load_profile "$target"
check_binaries
check_serve_config
if [[ ${1-start} != start && -f $PIDFILE ]]; then
  bash "$HERE/stop-server.sh"
fi
exec bash "$HERE/start-server.sh" "$target" --background
