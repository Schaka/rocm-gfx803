#!/bin/sh
# Apply gfx8-flat-lds-m0.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-flat-lds-m0.patch"
fail() { echo "FATAL: gfx8-flat-lds-m0: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/AMDGPUISelDAGToDAG.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/AMDGPUISelDAGToDAG.cpp is missing; the sparse checkout lacks a directory the patch touches"
[ -f "$SRC/llvm/lib/Target/AMDGPU/SIFixSGPRCopies.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/SIFixSGPRCopies.cpp is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q 'A generic pointer can hit the LDS aperture' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUISelDAGToDAG.cpp" || fail "selection marker missing from AMDGPUISelDAGToDAG.cpp"
grep -q 'range-check LDS accesses against M0' "$SRC/llvm/lib/Target/AMDGPU/SIFixSGPRCopies.cpp" || fail "M0 use marker missing from SIFixSGPRCopies.cpp"
echo "gfx8-flat-lds-m0 applied and verified in $SRC"
