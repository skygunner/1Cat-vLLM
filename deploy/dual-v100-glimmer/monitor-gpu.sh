#!/usr/bin/env bash
# Poll GPU state to CSV. Usage: monitor-gpu.sh [seconds] [output.csv]
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${HERE}/lib/common.sh"
secs="${1:-3600}"
out="${2:-${LOG_DIR}/gpu-monitor-$(date +%Y%m%d-%H%M%S).csv}"
mkdir -p "$(dirname "${out}")"
echo "ts,index,name,mem_used_mib,power_w,temp_c,sm_mhz,mem_mhz,throttle" > "${out}"
end=$((SECONDS + secs))
while (( SECONDS < end )); do
  ts="$(date -Is)"
  nvidia-smi --query-gpu=index,name,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem,clocks_throttle_reasons.active \
    --format=csv,noheader,nounits | while IFS=',' read -r idx name mem pwr temp sm memclk thr; do
      printf '%s,%s,"%s",%s,%s,%s,%s,%s,%s\n' "${ts}" "${idx// /}" "${name}" "${mem// /}" "${pwr// /}" "${temp// /}" "${sm// /}" "${memclk// /}" "${thr// /}"
    done >> "${out}"
  sleep 1
done
echo "wrote ${out}"
