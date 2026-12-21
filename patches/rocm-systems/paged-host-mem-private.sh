#!/bin/sh
# Apply paged-host-mem-private.patch. That file gives the reason and the change,
# and this driver makes sure that the apply worked. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Run this after the three va-reuse-defer patches. They edit fmm.c too.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/paged-host-mem-private.patch"
FMM="$SRC/projects/rocr-runtime/libhsakmt/src/fmm.c"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
[ -f "$FMM" ] || { echo "FATAL: $FMM missing" >&2; exit 1; }

if grep -q 'static bool shared_anon_thp_possible(void)' "$FMM"; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

grep -q 'static bool shared_anon_thp_possible(void)' "$FMM" || {
    echo "FATAL: shared_anon_thp_possible() missing from $FMM" >&2; exit 1; }
grep -q 'static bool private_anon_thp_possible(void)' "$FMM" || {
    echo "FATAL: private_anon_thp_possible() missing from $FMM" >&2; exit 1; }
grep -q 'pagedShared = getenv("HSA_PAGED_MEM_SHARED");' "$FMM" || {
    echo "FATAL: HSA_PAGED_MEM_SHARED is not read in $FMM" >&2; exit 1; }
grep -q '(use_userptr && !fmm_ctx->svm.paged_mem_shared ?' "$FMM" || {
    echo "FATAL: the paged memory mmap flags are not patched in $FMM" >&2; exit 1; }
[ "$(grep -c 'MAP_ANONYMOUS | MAP_SHARED | MAP_FIXED, -1, 0)' "$FMM")" -eq 0 ] || {
    echo "FATAL: an unconditional MAP_SHARED paged mapping is left in $FMM" >&2; exit 1; }
echo "paged host memory patch applied and verified in $FMM"
