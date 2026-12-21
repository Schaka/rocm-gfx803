#!/bin/sh
# Apply gfx8-half-cast-cost.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-half-cast-cost.patch"
fail() { echo "FATAL: gfx8-half-cast-cost: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/AMDGPUTargetTransformInfo.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/AMDGPUTargetTransformInfo.cpp is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q '"amdgpu-gfx8-half-cast-cost"' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUTargetTransformInfo.cpp" && grep -q 'GFX8HalfCastCost && !ST->hasVOP3PInsts()' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUTargetTransformInfo.cpp" || fail "markers missing from AMDGPUTargetTransformInfo.cpp"
echo "gfx8-half-cast-cost applied and verified in $SRC"
