#!/bin/sh
# Apply userptr-coherent-aperture.patch. That file gives the reason and the
# change, and this driver makes sure that the apply worked.
#
# Run this after the va-reuse-defer patches and paged-host-mem-private. They
# edit fmm.c too.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/userptr-coherent-aperture.patch"
FMM="$SRC/projects/rocr-runtime/libhsakmt/src/fmm.c"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
[ -f "$FMM" ] || { echo "FATAL: $FMM missing" >&2; exit 1; }

if grep -q '^static manageable_aperture_t \*userptr_aperture(' "$FMM"; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

grep -q 'aperture = userptr_aperture(fmm_ctx, flags);' "$FMM" || {
    echo "FATAL: fmm_register_user_memory() still uses the cached range in $FMM" >&2; exit 1; }
[ "$(grep -c 'aperture = userptr_object_aperture(fmm_ctx, object);' "$FMM")" -eq 2 ] || {
    echo "FATAL: the map and register paths are not both patched in $FMM" >&2; exit 1; }
grep -q 'if (!obj && userptr && aper != fmm_ctx->svm.dgpu_alt_aperture) {' "$FMM" || {
    echo "FATAL: vm_find_object() does not search the uncached range in $FMM" >&2; exit 1; }
echo "userptr coherent aperture patch applied and verified in $FMM"
