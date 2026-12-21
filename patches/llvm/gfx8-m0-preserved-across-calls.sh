#!/bin/sh
# Apply gfx8-m0-preserved-across-calls.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx8-m0-preserved-across-calls.patch"
fail() { echo "FATAL: gfx8-m0-preserved-across-calls: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/llvm/lib/Target/AMDGPU/SIFixSGPRCopies.cpp" ] || fail "$SRC/llvm/lib/Target/AMDGPU/SIFixSGPRCopies.cpp is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q 'restoreCallerM0(MF, \*MRI, TRI, TII);' "$SRC/llvm/lib/Target/AMDGPU/SIFixSGPRCopies.cpp" || fail "marker missing from SIFixSGPRCopies.cpp"
echo "gfx8-m0-preserved-across-calls applied and verified in $SRC"
