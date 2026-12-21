#!/bin/sh
# Apply winograd-f2x3-hip-gfx803.patch. That file gives the full reason. The
# patch comes from https://github.com/spy1134/rocm-gfx803 (MIT).
#
# This driver uses `patch` and not `git apply`. On this git version,
# `git apply --check` on a sparse checkout of a monorepo subdirectory reports
# success and changes nothing ("Skipped patch", exit 0). See
# ../rocblas/small-gemm-assembly-miscompute.sh.
set -eu

SRC="${1:?MIOpen source directory (projects/miopen)}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/winograd-f2x3-hip-gfx803.patch"

[ -f "$SRC/src/solver.cpp" ] || { echo "FATAL: no $SRC/src/solver.cpp" >&2; exit 1; }
# No fuzz: with fuzz the registration can land in the middle of the solver
# registry, which renumbers every later solver.
patch -p1 -F0 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
for f in src/solver.cpp src/mlo_dir_conv.cpp src/include/miopen/conv/solvers.hpp; do
    n=$(grep -c 'conv::ConvHipWinogradF2x3\|struct MIOPEN_INTERNALS_EXPORT ConvHipWinogradF2x3 ' "$SRC/$f" || true)
    [ "$n" -eq 1 ] || { echo "FATAL: ConvHipWinogradF2x3 appears $n times in $f, expected 1" >&2; exit 1; }
done
# The registration must be the last one, after the registry's former tail.
tail=$(grep -n 'Register' "$SRC/src/solver.cpp" | tail -2 | head -1)
case "$tail" in
    *SoftmaxNoncontiguous*) ;;
    *) echo "FATAL: ConvHipWinogradF2x3 is not registered right after SoftmaxNoncontiguous" >&2; exit 1 ;;
esac
for f in src/solver/conv/conv_hip_winograd_f2x3.cpp \
         src/kernels/gpu_winograd_f2x3_kernel/winograd_f2x3_xform.cpp; do
    [ -f "$SRC/$f" ] || { echo "FATAL: $f missing after patching" >&2; exit 1; }
done
grep -q '^#ifndef MIOPEN_HIP_RUNTIME_COMPILE$' "$SRC/src/kernels/gpu_winograd_f2x3_kernel/winograd_f2x3_xform.cpp" \
    || { echo "FATAL: the transform kernels do not use the run-time compile guard" >&2; exit 1; }
n=$(grep -c 'GPU_WINOGRAD_F2X3_KERNEL_HIP' "$SRC/src/CMakeLists.txt")
[ "$n" -eq 2 ] || { echo "FATAL: the transform kernels are not in the kernel list ($n of 2 lines)" >&2; exit 1; }
echo "OK: ConvHipWinogradF2x3 registered for gfx8"
