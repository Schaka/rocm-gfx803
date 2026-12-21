#!/bin/sh
# Apply gfx8-mad24-shared-sdwa-extract.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-mad24-shared-sdwa-extract.patch"
fail() { echo "FATAL: gfx8-mad24-shared-sdwa-extract: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/AMDGPUISelDAGToDAG.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/AMDGPUISelDAGToDAG.cpp is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q '"amdgpu-gfx8-mad24-shared-extract"' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUISelDAGToDAG.cpp" && grep -q '!all_equal(N->users()))' "$SRC/llvm/lib/Target/AMDGPU/AMDGPUISelDAGToDAG.cpp" || fail "markers missing from AMDGPUISelDAGToDAG.cpp"
echo "gfx8-mad24-shared-sdwa-extract applied and verified in $SRC"
