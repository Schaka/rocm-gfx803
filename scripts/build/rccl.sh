#!/bin/sh
# Build RCCL for one architecture and install the resulting library over
# /opt/rocm.
set -eu

SRC=/rocm-systems-src
ARCH="${ROCM_ARCH:?ROCM_ARCH is required}"
. /scripts/lib/build-jobs.sh

sh /patches/llvm/check-codegen.sh /opt/rocm/lib/llvm/bin/clang fixed
sh /patches/rccl/device-linker-gfx8-sgpr-limit.sh "$SRC"
sh /patches/rccl/gfx8-warp-size-wave64.sh "$SRC"

jobs="$(resolve_build_jobs)"
echo "RCCL build: arch $ARCH, $jobs parallel jobs"

# Compression off, so that the fatbin check below can read the bundle entries.
# The install RPATH is the stock library's.
cmake -S "$SRC/projects/rccl" -B /rccl-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DROCM_PATH=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm \
    -DGPU_TARGETS="$ARCH" \
    -DBUILD_TESTS=OFF \
    -DENABLE_COMPRESS=OFF \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_RPATH='$ORIGIN/rocm_sysdeps/lib:$ORIGIN/llvm/lib:$ORIGIN/llvm/lib/x86_64-unknown-linux-gnu:$ORIGIN'
cmake --build /rccl-build --target rccl -j"$jobs"

built="$(readlink -f /rccl-build/librccl.so)"
resolved="$(readlink -f /opt/rocm/lib/librccl.so)"
if [ "${built##*/}" != "${resolved##*/}" ]; then
    echo "FATAL: built ${built##*/}, but the stack's library is ${resolved##*/}." >&2
    exit 1
fi

# PyTorch links against the stock library, so every nccl* function that it
# exports has to be in this one too.
nm -D --defined-only "$resolved" | awk '$3 ~ /^nccl/ {print $3}' | sort -u > /tmp/rccl-stock.syms
nm -D --defined-only "$built" | awk '$3 ~ /^nccl/ {print $3}' | sort -u > /tmp/rccl-built.syms
[ -s /tmp/rccl-stock.syms ] || { echo "FATAL: the stock librccl.so exports no nccl functions." >&2; exit 1; }
missing="$(comm -23 /tmp/rccl-stock.syms /tmp/rccl-built.syms)"
if [ -n "$missing" ]; then
    echo "FATAL: the built librccl.so lacks functions that the stock one exports:" >&2
    echo "$missing" >&2
    exit 1
fi

cp "$built" "$resolved"
rm -rf /rccl-build /tmp/rccl-stock.syms /tmp/rccl-built.syms

objcopy -O binary --only-section=.hip_fatbin "$resolved" /tmp/rccl_fatbin.bin
fatbin_size="$(stat -c%s /tmp/rccl_fatbin.bin)"
if ! grep -aq "amdgcn-amd-amdhsa--$ARCH" /tmp/rccl_fatbin.bin; then
    echo "FATAL: librccl.so's .hip_fatbin has no $ARCH bundle entry." >&2
    exit 1
fi
rm -f /tmp/rccl_fatbin.bin
if [ "$fatbin_size" -lt 1000000 ]; then
    echo "FATAL: librccl.so's .hip_fatbin is only $fatbin_size bytes, too small to hold real $ARCH device code." >&2
    exit 1
fi
echo "OK: $resolved is a $ARCH build with a ${fatbin_size}-byte .hip_fatbin."
