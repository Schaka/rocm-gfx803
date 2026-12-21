# syntax=docker/dockerfile:1
# check=skip=InvalidDefaultArgInFrom
#
# The AMDGPU code generator and ockl.bc of the base image, rebuilt with the gfx8
# patches in patches/llvm/. The image this target publishes holds only the four
# rebuilt files. python-base installs them over the base image's own, so every
# component compiles its gfx803 device code with them, and the final image
# ships them for hipRTC and MIOpen's run-time kernels. See scripts/build/llvm.sh
# for why the build runs in TheRock's build image.
#
# BASE_IMAGE and LLVM_BUILD_IMAGE have no default because docker-bake.hcl always
# passes them, which is why the check above is skipped.
ARG BASE_IMAGE
ARG LLVM_BUILD_IMAGE

FROM ${BASE_IMAGE} AS base

FROM ${LLVM_BUILD_IMAGE} AS builder
ARG ROCM_CORE
ARG LLVM_REF
ARG SPIRV_TRANSLATOR_REF
ARG SPIRV_HEADERS_REF
ARG BUILD_PARALLEL_LEVEL
COPY --from=base /opt/rocm/${ROCM_CORE}/lib/rocm_sysdeps /opt/rocm/${ROCM_CORE}/lib/rocm_sysdeps
# LLVM's configure step needs libc's shared headers and lld needs libunwind's.
# The rest of the monorepo stays out of the checkout.
RUN --mount=type=bind,source=scripts/git-pin.sh,target=/git-pin \
    /git-pin /llvm-project https://github.com/ROCm/llvm-project.git "${LLVM_REF}" "" \
        llvm clang lld cmake third-party libc libunwind amd/device-libs amd/comgr \
    && /git-pin /spirv-llvm-translator https://github.com/ROCm/SPIRV-LLVM-Translator.git \
        "${SPIRV_TRANSLATOR_REF}" \
    && /git-pin /spirv-headers https://github.com/KhronosGroup/SPIRV-Headers.git \
        "${SPIRV_HEADERS_REF}"
RUN --mount=type=bind,source=scripts/lib,target=/scripts/lib \
    --mount=type=bind,source=scripts/build/llvm.sh,target=/scripts/build/llvm.sh \
    --mount=type=bind,source=patches/llvm,target=/patches/llvm \
    sh /scripts/build/llvm.sh prepare
# One RUN, so that the build tree never becomes a layer: it is several GB, and
# only the four files that stage copies out are used.
RUN --mount=type=cache,target=/root/.ccache,id=gfx803-rocm10-llvm \
    --mount=type=bind,source=scripts/lib,target=/scripts/lib \
    --mount=type=bind,source=scripts/build/llvm.sh,target=/scripts/build/llvm.sh \
    export CCACHE_DIR=/root/.ccache \
    && sh /scripts/build/llvm.sh build \
    && sh /scripts/build/llvm.sh comgr \
    && sh /scripts/build/llvm.sh stage \
    && rm -rf /llvm-build /comgr-build /llvm-stage

# The rebuilt files are compared with the stock ones in the base image before
# anything takes them.
FROM base AS check
ARG LLVM_REF
COPY --from=builder /llvm-out/ /llvm-out/
RUN --mount=type=bind,source=patches/llvm,target=/patches/llvm \
    /opt/rocm/lib/llvm/bin/clang --version | grep -q -F "${LLVM_REF}" \
    || { echo "FATAL: the base image's clang was not built from ${LLVM_REF}: $(/opt/rocm/lib/llvm/bin/clang --version | head -n 1)" >&2; exit 1; } \
    && sh /patches/llvm/check-llvm.sh /llvm-out

FROM scratch AS export
COPY --from=check /llvm-out/ /
