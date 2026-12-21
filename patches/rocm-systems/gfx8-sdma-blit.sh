#!/bin/sh
# Apply gfx8-sdma-blit.patch. That file gives the reason and the change, and this
# driver makes sure that the apply worked. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Run this after gfx8-no-image-support, which edits amd_gpu_agent.cpp too.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-sdma-blit.patch"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
[ -f "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/inc/amd_blit_sdma.h" ] || { echo "FATAL: $SRC/projects/rocr-runtime/runtime/hsa-runtime/core/inc/amd_blit_sdma.h missing" >&2; exit 1; }
[ -f "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp" ] || { echo "FATAL: $SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp missing" >&2; exit 1; }
[ -f "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp" ] || { echo "FATAL: $SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp missing" >&2; exit 1; }

if grep -q 'uses the GFX7/8 ring protocol (32-bit wrapping offsets, ' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp"; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

grep -q 'uses the GFX7/8 ring protocol (32-bit wrapping offsets, ' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp" || {
    echo "FATAL: the GFX7/8 ring protocol is missing from amd_blit_sdma.cpp" >&2; exit 1; }
grep -q 'BlitSdmaV2V3' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp" || {
    echo "FATAL: CreateBlitSdma does not create BlitSdmaV2V3 in amd_gpu_agent.cpp" >&2; exit 1; }
echo "gfx8-sdma-blit patch applied and verified"
