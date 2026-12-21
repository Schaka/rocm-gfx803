#!/bin/sh
# Apply gfx8-dynamic-lds-align.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-dynamic-lds-align.patch"
fail() { echo "FATAL: gfx8-dynamic-lds-align: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/AMDGPUMachineFunctionInfo.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/AMDGPUMachineFunctionInfo.cpp is missing; the sparse checkout lacks a directory the patch touches"
[ -f "$SRC/llvm/lib/Target/AMDGPU/AMDGPUMachineFunctionInfo.h" ] || fail "$SRC/llvm/lib/Target/AMDGPU/AMDGPUMachineFunctionInfo.h is missing; the sparse checkout lacks a directory the patch touches"
[ -f "$SRC/llvm/lib/Target/AMDGPU/SIMachineFunctionInfo.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/SIMachineFunctionInfo.cpp is missing; the sparse checkout lacks a directory the patch touches"
[ -f "$SRC/llvm/lib/Target/AMDGPU/AMDGPULowerModuleLDSPass.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/AMDGPULowerModuleLDSPass.cpp is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q 'MinDynLDSAlign,' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUMachineFunctionInfo.cpp" || fail "marker missing from AMDGPUMachineFunctionInfo.cpp"
grep -q 'Align MinDynLDSAlign;' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUMachineFunctionInfo.h" || fail "marker missing from AMDGPUMachineFunctionInfo.h"
grep -q 'MinDynLDSAlign = Align(16);' "$SRC/llvm/lib/Target/AMDGPU/SIMachineFunctionInfo.cpp" || fail "marker missing from SIMachineFunctionInfo.cpp"
grep -q 'func, MinAlign);' "$SRC/llvm/lib/Target/AMDGPU/AMDGPULowerModuleLDSPass.cpp" || fail "marker missing from AMDGPULowerModuleLDSPass.cpp"
echo "gfx8-dynamic-lds-align applied and verified in $SRC"
