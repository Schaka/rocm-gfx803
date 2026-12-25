#!/bin/sh
# Apply gfx8-warp-size-wave64.patch. That file gives the reason and the change,
# and this driver makes sure that the apply worked.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-warp-size-wave64.patch"
INCLUDE="$SRC/projects/rccl/src/include"
MARKER='#if defined(__GFX8__) || defined(__GFX9__)'

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }

if grep -qF "$MARKER" "$INCLUDE/device.h" && grep -qF "$MARKER" "$INCLUDE/nccl_device/coop.h"; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

for f in device.h nccl_device/coop.h; do
    grep -FA1 "$MARKER" "$INCLUDE/$f" | grep -q '^#define WARP_SIZE 64$' || {
        echo "FATAL: $f still sets a WARP_SIZE of 32 for gfx8." >&2; exit 1; }
done
echo "OK: RCCL's kernels use a wave size of 64 on gfx8."
