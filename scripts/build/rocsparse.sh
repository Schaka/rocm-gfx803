#!/bin/sh
# Build rocSPARSE for one architecture and install the resulting library over
# /opt/rocm.
#
# The stack's own rocSPARSE has no code object for gfx803. Its segmented radix
# sort (csrsort, coosort, the adaptive csrmv) runs rocPRIM's stable warp sort,
# whose merge step subtracts with saturation from a 32-bit literal. A compiler
# without patches/llvm/gfx8-carry-add-sub-clamp.patch drops that clamp on gfx8,
# and column indices then move between rows with no error. So the build first
# makes sure that this stage's compiler carries the patches.
#
# Based on the rocSPARSE build of https://github.com/spy1134/rocm-gfx803 (MIT).
set -eu

SRC=/sparse-src-root/projects/rocsparse
ARCH="${ROCM_ARCH:?ROCM_ARCH is required}"
. /scripts/lib/build-jobs.sh

sh /patches/llvm/check-codegen.sh /opt/rocm/lib/llvm/bin/clang fixed

jobs="$(resolve_build_jobs)"
echo "rocSPARSE build: arch $ARCH, $jobs parallel jobs"

# hipcc as the C++ compiler, because the library sources are .cpp files that
# carry __global__ kernels. Offload compression off, so that the fatbin check
# below can read the bundle entries. The install RPATH is the stock library's.
cmake -S "$SRC" -B /sp-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DROCM_PATH=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm \
    -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DGPU_TARGETS="$ARCH" \
    -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF \
    -DBUILD_WITH_OFFLOAD_COMPRESS=OFF \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_RPATH='$ORIGIN/rocm_sysdeps/lib:$ORIGIN/llvm/lib:$ORIGIN/llvm/lib/x86_64-unknown-linux-gnu:$ORIGIN'
cmake --build /sp-build -j"$jobs"

built="$(readlink -f /sp-build/library/librocsparse.so)"
resolved="$(readlink -f /opt/rocm/lib/librocsparse.so)"
if [ "${built##*/}" != "${resolved##*/}" ]; then
    echo "FATAL: built ${built##*/}, but the stack's library is ${resolved##*/}." >&2
    exit 1
fi
cp "$built" "$resolved"
rm -rf /sp-build

objcopy -O binary --only-section=.hip_fatbin "$resolved" /tmp/rocsparse_fatbin.bin
fatbin_size="$(stat -c%s /tmp/rocsparse_fatbin.bin)"
if ! grep -aq "amdgcn-amd-amdhsa--$ARCH" /tmp/rocsparse_fatbin.bin; then
    echo "FATAL: librocsparse.so's .hip_fatbin has no $ARCH bundle entry." >&2
    exit 1
fi
rm -f /tmp/rocsparse_fatbin.bin
if [ "$fatbin_size" -lt 1000000 ]; then
    echo "FATAL: librocsparse.so's .hip_fatbin is only $fatbin_size bytes, too small to hold real $ARCH device code." >&2
    exit 1
fi
echo "OK: $resolved is a $ARCH build with a ${fatbin_size}-byte .hip_fatbin."
