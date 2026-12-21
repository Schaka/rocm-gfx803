#!/bin/sh
# Apply gfx8-no-i8-slp-vf.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-no-i8-slp-vf.patch"
fail() { echo "FATAL: gfx8-no-i8-slp-vf: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/AMDGPUTargetTransformInfo.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/AMDGPUTargetTransformInfo.cpp is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q 'ST->getGeneration() >= AMDGPUSubtarget::GFX9)' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUTargetTransformInfo.cpp" || fail "marker missing from AMDGPUTargetTransformInfo.cpp"
echo "gfx8-no-i8-slp-vf applied and verified in $SRC"
