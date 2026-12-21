#!/bin/sh
# Apply gfx803-tc-invalidate-acquire-mem.patch. That file gives the reason and the
# change, and this driver makes sure that the apply worked.
#
# On gfx7 and gfx8 the CP does not act on the AQL acquire scope, so CLR publishes
# one PM4 ring slot that waits for the earlier dispatches and then invalidates
# the vector L1 and the scalar cache. It goes in three places: in the same ring
# reservation as every kernel dispatch, inside releaseGpuMemoryFence() between two
# barriers, and ahead of an event-record barrier. HIP graphs on these ASICs
# replay through the classic executor, so their kernel nodes take the first site
# too.
#
# Run this after d2h-staged-copy, d2h-null-dsthost, and
# pinned-release-system-scope. They edit the same file in other functions.
set -eu

SRC="${1:-/rocm-systems-src}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/gfx803-tc-invalidate-acquire-mem.patch"
CPP="$SRC/projects/clr/rocclr/device/rocm/rocvirtual.cpp"
HPP="$SRC/projects/clr/rocclr/device/rocm/rocvirtual.hpp"
FLAGS="$SRC/projects/clr/rocclr/utils/flags.hpp"
GRAPH="$SRC/projects/clr/hipamd/src/hip_graph.cpp"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -d "$SRC/.git" ] || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
for f in "$CPP" "$HPP" "$FLAGS" "$GRAPH"; do
    [ -f "$f" ] || { echo "FATAL: $f missing under $SRC" >&2; exit 1; }
done

if grep -q 'writeTcFenceSlot' "$CPP"; then
    echo "already patched, skipping"
    exit 0
fi

git -C "$SRC" apply --verbose "$PATCH"

grep -q 'void VirtualGPU::writeTcFenceSlot(uint64_t index) {' "$CPP" || {
    echo "FATAL: writeTcFenceSlot() definition missing from $CPP" >&2; exit 1; }
grep -q 'slot\[1\] = kCsPartialFlush;' "$CPP" || {
    echo "FATAL: the slot does not start with CS_PARTIAL_FLUSH in $CPP" >&2; exit 1; }
grep -q 'slot\[3\] = kTcl1ActionEna | kShKcacheActionEna;' "$CPP" || {
    echo "FATAL: the slot does not invalidate the vector L1 and the scalar cache in $CPP" >&2; exit 1; }
grep -q 'AqlSlotReservation reservation = ReserveAqlSlots(packet_offset + 1);' "$CPP" || {
    echo "FATAL: the dispatch site does not reserve the slot with the packet in $CPP" >&2; exit 1; }
[ "$(grep -c -x '      insertTcFence();' "$CPP")" -eq 1 ] || {
    echo "FATAL: the pre-copy fence site is missing from $CPP" >&2; exit 1; }
grep -q 'if (CLR_GFX8_TC_RECORD_FENCE && needsTcFence()) {' "$CPP" || {
    echo "FATAL: the event-record site is missing from $CPP" >&2; exit 1; }
grep -q 'void writeTcFenceSlot(uint64_t index);' "$HPP" || {
    echo "FATAL: declarations missing from $HPP" >&2; exit 1; }
grep -q 'CLR_GFX8_TC_INVALIDATE' "$FLAGS" && grep -q 'CLR_GFX8_TC_RECORD_FENCE' "$FLAGS" || {
    echo "FATAL: CLR_GFX8_TC_* flags missing from $FLAGS" >&2; exit 1; }
grep -q 'if (GPU_ENABLE_PAL != 0 || DEBUG_HIP_GRAPH_CLASSIC_PATH || gfx8_tc_fence) {' "$GRAPH" || {
    echo "FATAL: graph instantiation does not route gfx7/gfx8 to the classic executor in $GRAPH" >&2; exit 1; }
echo "gfx803 cache-maintenance patch applied and verified (dispatch, pre-copy fence, event record, graph replay)"
