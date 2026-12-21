#!/bin/sh
# Apply gfx8-no-image-support.patch. That file gives the reason and the change, and this
# driver makes sure that the apply worked. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Run this after aql-ring-queue-full-workaround, which edits amd_gpu_agent.cpp
# too.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-no-image-support.patch"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
[ -f "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/isa.cpp" ] || { echo "FATAL: $SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/isa.cpp missing" >&2; exit 1; }
[ -f "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp" ] || { echo "FATAL: $SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp missing" >&2; exit 1; }
[ -f "$SRC/projects/rocr-runtime/runtime/hsa-runtime/image/image_runtime.cpp" ] || { echo "FATAL: $SRC/projects/rocr-runtime/runtime/hsa-runtime/image/image_runtime.cpp missing" >&2; exit 1; }
[ -f "$SRC/projects/rocr-runtime/runtime/hsa-runtime/image/hsa_ext_image.cpp" ] || { echo "FATAL: $SRC/projects/rocr-runtime/runtime/hsa-runtime/image/hsa_ext_image.cpp missing" >&2; exit 1; }

if grep -q 'Image support unavailable for GPU agent' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/image/image_runtime.cpp"; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

grep -q 'if (GetMajorVersion() == 7 || GetMajorVersion() == 8) return false;' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/isa.cpp" || {
    echo "FATAL: isa.cpp still reports image support for GFX7/8" >&2; exit 1; }
grep -q 'supported_isas()\[0\]->HasImageSupport()) {' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp" || {
    echo "FATAL: the images extension bit is not tied to HasImageSupport() in amd_gpu_agent.cpp" >&2; exit 1; }
grep -q 'Image support unavailable for GPU agent' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/image/image_runtime.cpp" || {
    echo "FATAL: image_runtime.cpp still fails every agent when one image manager cannot be built" >&2; exit 1; }
grep -q 'static hsa_status_t enforceDefaultPitch' "$SRC/projects/rocr-runtime/runtime/hsa-runtime/image/hsa_ext_image.cpp" || {
    echo "FATAL: enforceDefaultPitch() does not return a status in hsa_ext_image.cpp" >&2; exit 1; }
echo "gfx8-no-image-support patch applied and verified"
