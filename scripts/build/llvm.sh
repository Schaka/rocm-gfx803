#!/bin/sh
# Build ROCm's LLVM and libamd_comgr with the gfx8 patches in patches/llvm/, and
# stage the four files of the base image that carry the AMDGPU code generator
# or the patched device library:
#
#   libLLVM.so.<ver>          clang, lld, opt and every other LLVM tool of the
#                             image load it, and reach the code generator only
#                             through it
#   libLLVMAMDGPUCodeGen.a    the code generator for anything that links LLVM
#                             statically
#   libamd_comgr.so.<ver>     hipRTC, MIOpen's run-time kernels and PyTorch's
#                             jiterator compile through it; it links LLVM
#                             statically and embeds its own device libraries
#   ockl.bc                   the device library that hipcc links offline
#
# The base image's own tools are not rebuilt, so the replacement has to keep the
# stock library's ABI. AMD builds libLLVM.so in TheRock's manylinux build image
# with gcc-toolset-13, whose libstdc++ links the C++ library functions newer
# than the system libstdc++ into libLLVM.so and exports them from it, and
# clang, lld and the other stock files import some of them from libLLVM.so. A
# libLLVM.so built against a newer libstdc++ lacks them, and those programs fail
# at their first call of one. So this runs in that same build image, with the
# base image's rocm_sysdeps (zlib, zstd) at their image path, and configures
# LLVM as TheRock does: a release build without assertions, the dynamic LLVM
# library, targets AMDGPU, X86 and SPIRV, and the same version strings. comgr is
# a client build against this LLVM with LLVM linked statically, as TheRock
# builds it, with the SPIR-V translator at the commit TheRock pins.
# patches/llvm/check-llvm.sh compares the staged files with the stock ones.
#
# The recipe comes from https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Usage: llvm.sh prepare | build | comgr | stage
set -eu

SRC=/llvm-project
BUILD=/llvm-build
CBUILD=/comgr-build
OUT=/llvm-out
SPIRV_TRANSLATOR=/spirv-llvm-translator
SPIRV_HEADERS=/spirv-headers
ROCM="/opt/rocm/${ROCM_CORE:?ROCM_CORE is required}"
SYSDEPS=$ROCM/lib/rocm_sysdeps
LLVM_COMMIT="${LLVM_REF:?LLVM_REF is required}"
. /scripts/lib/build-jobs.sh

case "${1:-}" in
prepare)
    head=$(git -C "$SRC" rev-parse HEAD)
    [ "$head" = "$LLVM_COMMIT" ] || { echo "FATAL: $SRC is at $head, expected $LLVM_COMMIT" >&2; exit 1; }
    for f in libz.so libzstd.so; do
        [ -e "$SYSDEPS/lib/$f" ] || { echo "FATAL: $SYSDEPS/lib/$f is missing; the base image's rocm_sysdeps were not copied in" >&2; exit 1; }
    done
    # The ockl patch goes first: comgr embeds the device libraries that this
    # tree builds. The rest keep the order that their headers number 0001 to
    # 0010: several edit the same files, and each was cut on top of the ones
    # before it.
    for p in \
        ockl-gfx8-signal-returning-atomics \
        callee-implicit-kernarg \
        gfx8-flat-lds-m0 \
        gfx8-dynamic-lds-align \
        gfx8-carry-add-sub-clamp \
        gfx8-m0-preserved-across-calls \
        gfx8-no-i8-slp-vf \
        sched-remat-revert-spilling-region \
        sched-revert-by-summed-excess \
        gfx8-half-cast-cost \
        gfx8-mad24-shared-sdwa-extract
    do
        sh "/patches/llvm/${p}.sh" "$SRC"
    done
    ;;
build)
    jobs="$(resolve_build_jobs)"
    echo "LLVM build: $jobs parallel jobs"
    # RPATH, not RUNPATH, and the install RPATH of the shipped files: a library
    # found through its RPATH cannot be shadowed by LD_LIBRARY_PATH, and the
    # stock files rely on that.
    cmake -S "$SRC/llvm" -B "$BUILD" -G Ninja \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=OFF \
        -DCMAKE_INSTALL_PREFIX="$ROCM/lib/llvm" \
        -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib;$ORIGIN/../../../lib;$ORIGIN/../../rocm_sysdeps/lib' \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags \
        -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags \
        -DLLVM_ENABLE_PROJECTS="clang;lld" \
        -DLLVM_TARGETS_TO_BUILD="AMDGPU;X86;SPIRV" \
        -DLLVM_BUILD_LLVM_DYLIB=ON -DLLVM_LINK_LLVM_DYLIB=ON \
        -DLLVM_EXTERNAL_PROJECTS="device-libs;spirv-llvm-translator" \
        -DLLVM_EXTERNAL_DEVICE_LIBS_SOURCE_DIR="$SRC/amd/device-libs" \
        -DLLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR="$SPIRV_TRANSLATOR" \
        -DLLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR="$SPIRV_HEADERS" \
        -DLLVM_APPEND_VC_REV=ON \
        -DLLVM_FORCE_VC_REPOSITORY=https://github.com/ROCm/llvm-project.git \
        -DLLVM_FORCE_VC_REVISION="$LLVM_COMMIT" \
        -DPACKAGE_VENDOR=AMD \
        -DLLVM_ENABLE_ZLIB=FORCE_ON -DZLIB_INCLUDE_DIR="$SYSDEPS/include" -DZLIB_LIBRARY="$SYSDEPS/lib/libz.so" \
        -DLLVM_ENABLE_ZSTD=FORCE_ON -Dzstd_INCLUDE_DIR="$SYSDEPS/include" -Dzstd_LIBRARY="$SYSDEPS/lib/libzstd.so" \
        -DLLVM_USE_STATIC_ZSTD=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_Z3_SOLVER=OFF -DLLVM_ENABLE_LIBEDIT=OFF \
        -DLLVM_ENABLE_LIBPFM=OFF -DLLVM_ENABLE_CURL=OFF -DLLVM_ENABLE_HTTPLIB=OFF \
        -DCLANG_DEFAULT_LINKER=lld -DCLANG_DEFAULT_RTLIB=compiler-rt -DCLANG_DEFAULT_UNWINDLIB=libgcc \
        -DCLANG_ENABLE_AMDCLANG=ON -DCLANG_ENABLE_ARCMT=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
        -DLLVM_PARALLEL_LINK_JOBS=2
    # clang and the device libraries, for comgr's embedded bitcode; and every
    # library that comgr links statically: all of LLVM's component libraries
    # (comgr takes the whole exported list, which holds a few that libLLVM.so
    # leaves out), the clang and lld libraries and the SPIR-V translator.
    llvm_libs=$(sed -n 's/^set(LLVM_AVAILABLE_LIBS \(.*\))$/\1/p' "$BUILD/lib/cmake/llvm/LLVMConfig.cmake" | tr ';' ' ')
    [ -n "$llvm_libs" ] || { echo "FATAL: no LLVM_AVAILABLE_LIBS in $BUILD/lib/cmake/llvm/LLVMConfig.cmake" >&2; exit 1; }
    ninja -C "$BUILD" -j"$jobs" \
        LLVM clang lld llvm-dis rocm-device-libs $llvm_libs \
        clangBasic clangDriver clangOptions clangSerialization clangFrontend clangFrontendTool \
        lldELF lldCommon LLVMSPIRVAMDLib
    ;;
comgr)
    jobs="$(resolve_build_jobs)"
    # comgr embeds the device libraries built above, never the image's: point it
    # at their package file in the build tree (lib or lib64, after the build
    # host's GNUInstallDirs).
    devlibs=$(find "$BUILD/tools/device-libs" -name AMDDeviceLibsConfig.cmake)
    [ "$(echo "$devlibs" | wc -w)" -eq 1 ] || { echo "FATAL: expected one AMDDeviceLibsConfig.cmake in $BUILD/tools/device-libs, found '$devlibs'" >&2; exit 1; }
    cmake -S "$SRC/amd/comgr" -B "$CBUILD" -G Ninja \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$ROCM" -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_INSTALL_RPATH='$ORIGIN;$ORIGIN/llvm/lib;$ORIGIN/rocm_sysdeps/lib' \
        -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags \
        -DLLVM_DIR="$BUILD/lib/cmake/llvm" -DClang_DIR="$BUILD/lib/cmake/clang" \
        -DLLD_DIR="$BUILD/lib/cmake/lld" -DAMDDeviceLibs_DIR="$(dirname "$devlibs")" \
        -DCMAKE_FIND_PACKAGE_NO_SYSTEM_PACKAGE_REGISTRY=ON -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
        -DLLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR="$SPIRV_TRANSLATOR" \
        -DZLIB_INCLUDE_DIR="$SYSDEPS/include" -DZLIB_LIBRARY="$SYSDEPS/lib/libz.so" \
        -Dzstd_INCLUDE_DIR="$SYSDEPS/include" -Dzstd_LIBRARY="$SYSDEPS/lib/libzstd.so" \
        -DCOMGR_STATIC_LLVM=ON -DBUILD_TESTING=OFF
    ninja -C "$CBUILD" -j"$jobs" amd_comgr
    ;;
stage)
    DESTDIR=/llvm-stage cmake --install "$BUILD" --component LLVM
    DESTDIR=/llvm-stage cmake --install "$BUILD" --component LLVMAMDGPUCodeGen
    DESTDIR=/llvm-stage cmake --install "$CBUILD" --component amd-comgr
    llvm_so=$(find /llvm-stage$ROCM/lib/llvm/lib -maxdepth 1 -type f -name 'libLLVM.so.*')
    comgr_so=$(find /llvm-stage$ROCM/lib -maxdepth 1 -type f -name 'libamd_comgr.so.*')
    ockl=$(find "$BUILD" -path '*/amdgcn/bitcode/ockl.bc' -type f)
    for v in "$llvm_so" "$comgr_so" "$ockl"; do
        [ "$(echo "$v" | wc -w)" -eq 1 ] || { echo "FATAL: expected one file, found '$v'" >&2; exit 1; }
    done
    mkdir -p "$OUT"
    cp "$llvm_so" /llvm-stage$ROCM/lib/llvm/lib/libLLVMAMDGPUCodeGen.a "$comgr_so" "$ockl" "$OUT/"
    ls -l "$OUT"
    ;;
*)
    echo "usage: $0 prepare | build | comgr | stage" >&2; exit 2
    ;;
esac
