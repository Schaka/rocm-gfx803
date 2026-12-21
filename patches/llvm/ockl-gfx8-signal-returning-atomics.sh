#!/bin/sh
# Apply ockl-gfx8-signal-returning-atomics.patch to a ROCm/llvm-project checkout. The patch
# header gives the reason. The patch comes from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`, because the checkout is sparse
# and `git apply --check` there reports success and changes nothing.
set -eu
SRC="${1:?llvm-project checkout}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/ockl-gfx8-signal-returning-atomics.patch"
fail() { echo "FATAL: ockl-gfx8-signal-returning-atomics: $*" >&2; exit 1; }
[ -f "$PATCH" ] || fail "no patch file at $PATCH"
[ -f "$SRC/amd/device-libs/ockl/src/hsaqs.cl" ] || fail "$SRC/amd/device-libs/ockl/src/hsaqs.cl is missing; the sparse checkout lacks a directory the patch touches"
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
[ "$(grep -c 'AF_SIGNAL(long, ' "$SRC/amd/device-libs/ockl/src/hsaqs.cl")" -eq 5 ] || fail "the signal patch did not reach all five signal updates in hsaqs.cl"
echo "ockl-gfx8-signal-returning-atomics applied and verified in $SRC"
