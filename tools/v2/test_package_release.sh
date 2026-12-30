#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# CPU-only regression using a real CLI and synthetic ELF plugins.
set -euo pipefail
cd "$(dirname "$0")/../.."
bin=$(realpath "${1:?pass the freshly built onecat executable}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
version=$("$bin" --version)
export version="${version#1CatRT }" work
[[ $version != *' '* && -n $version ]]
abi=$(awk '/^#define ONECAT_ABI_VERSION / { print $3 }' csrc/core/include/onecat/types.h)
cat > "$work/identity.c" <<'EOF'
#include <onecat/runtime.h>
uint32_t onecat_abi_version(void) { return ABI; }
OnecatStatus onecat_query_backend_info(OnecatBackendInfo *out) {
  *out = (OnecatBackendInfo){ABI, SM, SM, 0, "sm70", "lib1cat_sm70.so"};
  return ONECAT_OK;
}
EOF
# Only the two identity functions above are callable in these fixtures.
grep -hoE 'onecat_[a-zA-Z0-9_]+[[:space:]]*\(' csrc/core/include/onecat/*.h |
  awk -F'[ (]' '$1 != "onecat_query_backend_info" && $1 != "onecat_abi_version" { print "void " $1 "(void) {}" }' |
  sort -u > "$work/exports.c"
plugin() {
  cc -shared -fPIC -Icsrc/core/include -DABI="$2" -DSM="$3" -o "$work/$1" "$work/identity.c" "${@:4}"
}
plugin good.so "$abi" 70 "$work/exports.c"
plugin bad.so 1 70 "$work/exports.c"
plugin other.so "$abi" 86 "$work/exports.c"
plugin partial.so "$abi" 70
# Synthetic driver ordinals: 0 = SM86, 1 and 2 = SM70. Distinct ABI errors
# identify the selected plugin before any model or device query can run.
cc -shared -fPIC -x c -o "$work/libcuda.so.1" - <<'EOF'
int cuInit(unsigned flags) { return 0; }
int cuDeviceGet(int *d, int ordinal) { *d = ordinal; return 0; }
int cuDeviceGetAttribute(int *out, int attr, int dev) {
  *out = dev == 0 ? (attr == 75 ? 8 : 6) : (attr == 75 ? 7 : 0);
  return 0;
}
EOF
plugin lib1cat_sm70.so 700 70
plugin lib1cat_sm86.so 860 86
for ids in 0 2,1 1; do
  expected=700
  if [[ $ids == 0 ]]; then expected=860; fi
  if ONECAT_BACKEND_LIB= ONECAT_BACKEND_LIB_DIR="$work" LD_LIBRARY_PATH="$work" \
    "$bin" plan --devices "$ids" --model "$work/no-model" >"$work/log" 2>&1; then exit 1; fi
  grep -q "backend plugin reported $expected" "$work/log"
done
export ONECAT_BACKEND_LIB="$work/good.so"
package() { bash tools/v2/package_release.sh "$1" --deb "$bin" "$work/$2" "$work/out"; }
# Capture control metadata and simulate ldd for bundled mode.
dpkg-deb() {
  if [[ $1 == --help ]]; then echo --root-owner-group; return; fi
  grep -Fx "Version: $version" "$3/DEBIAN/control" || return 1
  cp "$3/DEBIAN/control" "$4"
}
ldd() {
  for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
    echo "$lib => $work/good.so"
  done
}
export -f dpkg-deb ldd
for invalid in missing.so bad.so other.so partial.so; do
  if package --thin "$invalid" >"$work/log" 2>&1; then echo "accepted $invalid" >&2; exit 1; fi
  case $invalid in
    missing.so) grep -q 'not found' "$work/log" ;;
    bad.so) grep -q 'ABI version mismatch' "$work/log" ;;
    other.so) grep -q 'invalid SM70 backend identity' "$work/log" ;;
    partial.so) grep -q 'missing exported' "$work/log" ;;
  esac
done
for variant in thin bundle-cuda; do
  suffix=''
  if [[ $variant == thin ]]; then suffix=-thin; fi
  package "--$variant" good.so
  test -s "$work/out/1catrt-$version-linux-x86_64-sm70$suffix.tar.gz"
  test -s "$work/out/1catrt${suffix}_${version}_amd64.deb"
done
