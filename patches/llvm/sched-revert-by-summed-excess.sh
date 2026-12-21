#!/bin/sh
# Apply sched-revert-by-summed-excess.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/sched-revert-by-summed-excess.patch"
fail() { echo "FATAL: sched-revert-by-summed-excess: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp is missing; the sparse checkout lacks a directory the patch touches"
[ -f "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.h" ] || fail "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.h is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q '"amdgpu-sched-spill-area-revert"' "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp" && grep -q 'VGPRExcessAfter > VGPRExcessBefore' "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp" || fail "markers missing from GCNSchedStrategy.cpp"
grep -q 'uint64_t VGPRExcessBefore = 0;' "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.h" || fail "marker missing from GCNSchedStrategy.h"
# The rule is opt-in. On by default it makes Tensile's, rocSOLVER's and
# ATen's kernels spill more (see the patch header).
grep -A 4 '"amdgpu-sched-spill-area-revert"' "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp" | grep -q 'cl::init(false)' || fail "-amdgpu-sched-spill-area-revert is not off by default"
echo "sched-revert-by-summed-excess applied and verified in $SRC"
