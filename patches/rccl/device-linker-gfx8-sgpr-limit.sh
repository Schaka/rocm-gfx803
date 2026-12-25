#!/bin/sh
# Apply device-linker-gfx8-sgpr-limit.patch. That file gives the reason and the
# change, and this driver makes sure that the apply worked.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/device-linker-gfx8-sgpr-limit.patch"
DRIVER="$SRC/projects/rccl/tools/rccl-device-compile"
STANDALONE="$SRC/projects/rccl/tools/asm_extract/patch_dispatcher.py"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
for f in "$DRIVER" "$STANDALONE"; do
    [ -f "$f" ] || { echo "FATAL: $f missing" >&2; exit 1; }
done

if grep -q '_MAX_NUMBERED_SGPR = {8: 102,' "$DRIVER"; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

grep -q '_MAX_NUMBERED_SGPR = {8: 102,' "$DRIVER" || {
    echo "FATAL: rccl-device-compile still has no gfx8 SGPR limit." >&2; exit 1; }
grep -q '^    8:  102,$' "$STANDALONE" || {
    echo "FATAL: patch_dispatcher.py still has no gfx8 SGPR limit." >&2; exit 1; }
echo "OK: RCCL's device linker knows the gfx8 SGPR limit."
