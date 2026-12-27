#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"
for path in /health /ready /v1/models; do
  printf '== GET %s%s\n' "${CLIENT_URL}" "${path}"
  api_curl -fsS --max-time 10 "${CLIENT_URL}${path}" | head -c 2000
  printf '\n'
done
printf '== nvidia-smi\n'
nvidia-smi --query-gpu=index,name,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm --format=csv
