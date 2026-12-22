# syntax=docker/dockerfile:1
#
# RCCL built from source for gfx803.
#
# AMD ships RCCL's kernels as one kpack archive per GPU, and none of them is for
# gfx803, so torch.distributed over nccl fails at the first collective between
# two cards. This build puts the gfx803 kernels inside librccl.so itself, where
# the HIP runtime from rocr-clr can load them. That runtime is built without
# kpack support.
#
# It compiles against python-base's own ROCm, because nothing in it needs the
# patched runtime of rocr-clr. final takes only the library file, and a
# COPY --from needs the whole published image on disk first, so the image this
# target publishes holds the library and the line marker and nothing else.
FROM python-base AS builder
ARG ROCM_SYSTEMS_REF
ARG ROCM_SYSTEMS_SHA
ARG ROCM_ARCH
ARG BUILD_PARALLEL_LEVEL
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake ninja-build build-essential pkg-config ccache \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,source=scripts/clone-sparse.sh,target=/scripts/clone-sparse.sh \
    /scripts/clone-sparse.sh https://github.com/ROCm/rocm-systems.git /rocm-systems-src \
        "${ROCM_SYSTEMS_SHA:-${ROCM_SYSTEMS_REF}}" \
        projects/rccl
RUN --mount=type=bind,source=scripts/lib,target=/scripts/lib \
    --mount=type=bind,source=scripts/build/rccl.sh,target=/scripts/build/rccl.sh \
    --mount=type=bind,source=patches/llvm,target=/patches/llvm \
    --mount=type=bind,source=patches/rccl,target=/patches/rccl \
    /scripts/build/rccl.sh
ARG GFX803_LINE GFX803_SOURCE_REV GFX803_PINS
RUN --mount=type=bind,source=scripts/gfx803-line.sh,target=/gfx803-line \
    /gfx803-line stamp /opt/rocm "${GFX803_LINE}" rccl "${GFX803_SOURCE_REV}" "${GFX803_PINS}"

# librccl.so.*.* is the versioned file alone. A COPY follows a symlink that
# matches its wildcard, so the SONAME link would arrive as a second full copy and
# replace the consumer's own link with a regular file.
FROM scratch
ARG ROCM_CORE
COPY --from=builder /opt/rocm/.gfx803-line /opt/rocm/.gfx803-line
COPY --from=builder /opt/rocm/${ROCM_CORE}/lib/librccl.so.*.* /opt/rocm/${ROCM_CORE}/lib/
