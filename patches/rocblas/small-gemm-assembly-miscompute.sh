set -eu

# small-gemm-assembly-miscompute.patch gives the full reason.
#
# This driver uses `patch` and not `git apply`. rocBLAS is a subdirectory of a
# sparse monorepo checkout. There, `git apply` reports "Skipped patch", exits 0
# and changes nothing.

SRC="${1:-/rocblas-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/small-gemm-assembly-miscompute.patch"
FILE="$SRC/library/src/tensile_host.cpp"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -f "$FILE" ] || {
    echo "FATAL: $FILE does not exist -- upstream moved rocBLAS's Tensile" >&2
    echo "       dispatch, so this patch would silently stop applying and the" >&2
    echo "       gfx803 small-GEMM miscompute would ship." >&2
    exit 1
}

if grep -q 'GFX803_SMALL_GEMM_PATCH' "$FILE"; then
    echo "already patched, skipping"
    exit 0
fi

patch -p1 -d "$SRC" --verbose < "$PATCH"

count=$(grep -c 'GFX803_SMALL_GEMM_PATCH' "$FILE" || true)
if [ "$count" -ne 1 ]; then
    echo "FATAL: marker not found after patch reported success" >&2
    exit 1
fi
echo "gfx803 small-GEMM assembly miscompute patch applied and verified in $FILE"
