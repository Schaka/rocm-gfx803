# syntax=docker/dockerfile:1
#
# rocSPARSE built from source for gfx803.
#
# The base image's rocSPARSE carries no gfx803 code object, neither in the
# library nor in a kpack archive, so rocsparse_create_handle fails on this card,
# and with it PyTorch's sparse paths that go through hipSPARSE.
#
# It compiles against python-base's own ROCm, because nothing in it needs the
# patched runtime of rocr-clr. migraphx and final take only the library file,
# and a COPY --from needs the whole published image on disk first, so the image
# this target publishes holds the library and the line marker and nothing else.
FROM python-base AS builder
ARG ROCM_LIBRARIES_REF
ARG ROCM_LIBRARIES_SHA
ARG ROCM_ARCH
ARG BUILD_PARALLEL_LEVEL
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake ninja-build build-essential pkg-config ccache \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,source=scripts/clone-sparse.sh,target=/scripts/clone-sparse.sh \
    /scripts/clone-sparse.sh https://github.com/ROCm/rocm-libraries.git /sparse-src-root \
        "${ROCM_LIBRARIES_SHA:-${ROCM_LIBRARIES_REF}}" \
        projects/rocsparse shared
RUN --mount=type=cache,target=/root/.ccache,id=gfx803-rocm10-rocsparse \
    --mount=type=bind,source=scripts/lib,target=/scripts/lib \
    --mount=type=bind,source=scripts/build/rocsparse.sh,target=/scripts/build/rocsparse.sh \
    --mount=type=bind,source=patches/llvm,target=/patches/llvm \
    /scripts/build/rocsparse.sh
ARG GFX803_LINE GFX803_SOURCE_REV GFX803_PINS
RUN --mount=type=bind,source=scripts/gfx803-line.sh,target=/gfx803-line \
    /gfx803-line stamp /opt/rocm "${GFX803_LINE}" rocsparse "${GFX803_SOURCE_REV}" "${GFX803_PINS}"

# librocsparse.so.*.* is the versioned file alone. A COPY follows a symlink that
# matches its wildcard, so the SONAME link would arrive as a second full copy and
# replace the consumer's own link with a regular file.
FROM scratch
ARG ROCM_CORE
COPY --from=builder /opt/rocm/.gfx803-line /opt/rocm/.gfx803-line
COPY --from=builder /opt/rocm/${ROCM_CORE}/lib/librocsparse.so.*.* /opt/rocm/${ROCM_CORE}/lib/
