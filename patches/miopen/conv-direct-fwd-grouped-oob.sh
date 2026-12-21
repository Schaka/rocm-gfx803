#!/bin/sh
# Apply conv-direct-fwd-grouped-oob.patch. That file gives the full reason, and
# it states that the fault is not gfx803-specific. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`. On this git version,
# `git apply --check` on a sparse checkout of a monorepo subdirectory reports
# success and changes nothing ("Skipped patch", exit 0). See
# ../rocblas/small-gemm-assembly-miscompute.sh.
set -eu
SRC="${1:-/miopen-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/conv-direct-fwd-grouped-oob.patch"
FILE="$SRC/src/solver/conv_hip_dir2Dfwd_fused.cpp"
[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -f "$FILE" ] || { echo "FATAL: $FILE does not exist -- upstream moved this solver" >&2; exit 1; }
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
count=$(grep -c 'CONV_DIRECT_FWD_GROUPED_OOB_PATCH' "$FILE" || true)
if [ "$count" -ne 1 ]; then
    echo "FATAL: marker not found after patch reported success" >&2
    exit 1
fi
grep -q 'if(conv_problem.GetGroupCount() != 1)' "$FILE" \
    || { echo "FATAL: $FILE lacks the group-count check" >&2; exit 1; }
echo "Fused direct convolution group patch applied and verified in $FILE"
