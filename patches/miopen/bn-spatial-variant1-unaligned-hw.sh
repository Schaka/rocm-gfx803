#!/bin/sh
# Apply bn-spatial-variant1-unaligned-hw.patch. That file gives the full reason,
# and it states that the fault is not gfx803-specific. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`. On this git version,
# `git apply --check` on a sparse checkout of a monorepo subdirectory reports
# success and changes nothing ("Skipped patch", exit 0). See
# ../rocblas/small-gemm-assembly-miscompute.sh.
set -eu
SRC="${1:-/miopen-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/bn-spatial-variant1-unaligned-hw.patch"
FWD="$SRC/src/kernels/MIOpenBatchNormFwdTrainSpatial.cpp"
BWD="$SRC/src/kernels/MIOpenBatchNormBwdSpatial.cpp"
[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
for f in "$FWD" "$BWD"; do
    [ -f "$f" ] || { echo "FATAL: $f does not exist -- upstream moved this kernel source" >&2; exit 1; }
done
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
for f in "$FWD" "$BWD"; do
    n=$(grep -c 'BN_SPATIAL_VARIANT1_UNALIGNED_HW' "$f" || true)
    [ "$n" -eq 1 ] || { echo "FATAL: $n markers in $f after patch reported success, expected 1" >&2; exit 1; }
done
grep -q 'mio_bn_config::hw % 4 == 0)' "$FWD" \
    || { echo "FATAL: $FWD lacks the H*W % 4 condition" >&2; exit 1; }
n=$(grep -c 'lid << 2' "$BWD" || true)
[ "$n" -eq 0 ] || { echo "FATAL: $BWD still starts lanes at lid << 2 ($n places)" >&2; exit 1; }
echo "Batch-norm variant 1 patch applied and verified in $SRC"
