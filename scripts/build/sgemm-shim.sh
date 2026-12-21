#!/bin/sh
# Build the LD_PRELOAD SGEMM shim. sgemm_shim.cpp says what it takes over from
# rocBLAS and why, and gfx803_sgemm.h holds its kernels. The final image sets
# LD_PRELOAD.
set -eu
ARCH="${ROCM_ARCH:?ROCM_ARCH is required}"
SHIM=/opt/rocm/lib/libgfx803_sgemm_shim.so
hipcc -O2 -fPIC -shared "--offload-arch=$ARCH" -I/opt/rocm/include \
    /patches/rocblas/sgemm-shim/sgemm_shim.cpp \
    -o "$SHIM" \
    -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lrocblas -ldl
# A shim that misses one of these entry points leaves those calls on rocBLAS
# without a word: the strided-batched pair carries attention and its backward
# pass.
for sym in rocblas_sgemm rocblas_gemm_ex rocblas_sgemm_strided_batched rocblas_gemm_strided_batched_ex; do
    if ! nm -D --defined-only "$SHIM" | grep -qw "$sym"; then
        echo "FATAL: the shim does not export $sym." >&2
        exit 1
    fi
done
# The fp16 takeover is the newest route. An older source tree links and loads
# fine, so only the string tells the versions apart.
if ! strings "$SHIM" | grep -q "GFX803_SGEMM_SHIM_NO_FP16"; then
    echo "FATAL: the shim was built without the fp16 takeover." >&2
    exit 1
fi
echo "OK: SGEMM shim built for $ARCH, exporting all four entry points."
