#!/bin/sh
# Apply sched-remat-revert-spilling-region.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/sched-remat-revert-spilling-region.patch"
fail() { echo "FATAL: sched-remat-revert-spilling-region: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q 'return GCNSchedStage::shouldRevertScheduling(WavesAfter) ||' "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp" || fail "marker missing from GCNSchedStrategy.cpp"
! grep -q 'return !TargetOcc && mayCauseSpilling(WavesAfter);' "$SRC/llvm/lib/Target/AMDGPU/GCNSchedStrategy.cpp" || fail "the old revert rule is still in GCNSchedStrategy.cpp"
echo "sched-remat-revert-spilling-region applied and verified in $SRC"
