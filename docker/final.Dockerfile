# syntax=docker/dockerfile:1
#
# The published gfx803 runtime image: a ROCm 10.x tree with every gfx803 fix in
# it, plus a Python 3.12 venv holding torch, torchvision, torchaudio, ORT and
# triton.
#
# This target compiles nothing. Every component arrives as a prebuilt image, so
# the only failure mode left is a wrongly wired input, and scripts/build/
# final-rocm.sh checks each one by name.
FROM python-base

ARG GFX803_LINE
ARG ROCM_ARCH
ARG ROCM_CORE

COPY --from=migraphx /opt/rocm /opt/rocm
RUN --mount=type=bind,source=scripts/gfx803-line.sh,target=/gfx803-line \
    /gfx803-line verify /opt/rocm "${GFX803_LINE}"

# migraphx already carries the same MIOpen, rocSOLVER and rocSPARSE files. Copying them
# again from their own images is what makes those inputs independently
# selectable, and it is the copy the checks below are written against.
#
# The source and destination are /opt/rocm/${ROCM_CORE}/lib, not /opt/rocm/lib,
# because /opt/rocm/lib is a symlink to /etc/alternatives/rocm-lib and a COPY
# with a wildcard source does not follow a symlinked directory in the middle of
# the path. It silently matches zero files instead of failing.
COPY --from=miopen /opt/rocm/${ROCM_CORE}/lib/libMIOpen.so.* /opt/rocm/${ROCM_CORE}/lib/
COPY --from=rocsolver /opt/rocm/${ROCM_CORE}/lib/librocsolver.so.* /opt/rocm/${ROCM_CORE}/lib/
COPY --from=rocsparse /opt/rocm/${ROCM_CORE}/lib/librocsparse.so.* /opt/rocm/${ROCM_CORE}/lib/
COPY --from=rccl /opt/rocm/${ROCM_CORE}/lib/librccl.so.* /opt/rocm/${ROCM_CORE}/lib/

# The untouched base image's MIOpen, kept only as a size reference for the check.
COPY --from=python-base /opt/rocm/${ROCM_CORE}/lib/libMIOpen.so.* /tmp/miopen-stock-ref/

COPY --from=sgemm-shim /opt/rocm/lib/libgfx803_sgemm_shim.so /opt/rocm/lib/
COPY --from=rocr-clr /opt/rocm/lib /opt/rocm-clr-lib/

RUN --mount=type=bind,source=scripts/build/final-rocm.sh,target=/scripts/build/final-rocm.sh \
    --mount=type=bind,source=patches/llvm,target=/patches/llvm \
    /scripts/build/final-rocm.sh

# libdrm2 and libdrm-amdgpu1: every ROCm library built here links the versioned
# libdrm.so.2 and libdrm_amdgpu.so.1 SONAMEs, and this base image bundles only
# unversioned copies. Each build stage starts fresh, and only /opt/rocm crosses
# between them, so the runtime packages have to be installed here.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libprotobuf-dev libopenblas0 ffmpeg libsndfile1 locales \
        libdrm2 libdrm-amdgpu1 \
    && rm -rf /var/lib/apt/lists/*

RUN locale-gen en_US.UTF-8 && update-locale LANG=en_US.UTF-8
ENV LANG=en_US.UTF-8
ENV LANGUAGE=en_US:en
ENV LC_ALL=en_US.UTF-8

# The Polaris runtime environment. HSA_OVERRIDE_GFX_VERSION and
# ROC_ENABLE_PRE_VEGA make the stack accept the card; hipBLASLt has never had
# gfx8 kernels, so torch must not prefer it.
ENV HSA_OVERRIDE_GFX_VERSION=8.0.3
ENV ROC_ENABLE_PRE_VEGA=1
ENV TORCH_BLAS_PREFER_HIPBLASLT=0
ENV LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so

# torch.utils.cpp_extension takes its offload targets from PYTORCH_ROCM_ARCH,
# and without it from the GPUs that the build can see. A HIP extension built
# where no card is visible, such as in a docker build, is otherwise compiled
# for hipcc's default target, which is not gfx803, and it fails only once it
# launches a kernel on the card.
ENV PYTORCH_ROCM_ARCH=${ROCM_ARCH}

# MIOpen's LightGBM solver ranker picks immediate-mode convolution solvers from
# a model trained on no gfx8 card, and its solver list lacks six solvers that
# run on gfx8, the restored Winograd ones among them. With it off, immediate
# mode ranks by MIOpen's built-in WTI estimates, which is how the
# hardware-tested ROCm 10.1 image chose.
ENV MIOPEN_ENABLE_LGBM_SELECTOR=0

# PyTorch 2.15 resolves the "nccl" backend to ProcessGroupNCCL2, which creates
# an RCCL communicator as soon as a process group exists. One communicator
# takes about 1 GiB of VRAM on an 8 GB Polaris card, and vLLM opens about six
# groups before it measures free memory, even on one GPU. 0 selects
# ProcessGroupNCCL, which creates the communicator at the first collective.
ENV TORCH_DIST_USE_NCCL2=0

# The vLLM ROCm platform plugin is gated on `import amdsmi`, and without it
# vLLM resolves to UnspecifiedPlatform and fails with an error that names
# nothing related to the cause. See tools/vllm-bench/env.sh for the same
# requirement on the box-native build.
ENV UV_NO_CACHE=1
ENV PYTHONPATH=/opt/rocm/lib:/opt/rocm/share/amd_smi
ENV VIRTUAL_ENV=/opt/venv
RUN uv venv $VIRTUAL_ENV --python 3.12 --seed

COPY --from=ort /onnxruntime/dist/*.whl /tmp/ort/
COPY --from=pytorch /wheels/*.whl /tmp/torch/
# torchvision and torchaudio build on top of the pytorch image, so an image of
# theirs can also hold the torch wheel it was built against. That wheel has the
# same file name as the current one and would overwrite it here.
COPY --from=torchvision /wheels/torchvision-*.whl /tmp/torch/
COPY --from=torchaudio /wheels/torchaudio-*.whl /tmp/torch/
COPY --from=triton /wheels/*.whl /tmp/triton/

RUN --mount=type=bind,source=scripts/build/final-wheels.sh,target=/scripts/build/final-wheels.sh \
    /scripts/build/final-wheels.sh
ENV PIP_CONSTRAINT=/opt/pip-constraints.txt
ENV UV_CONSTRAINT=/opt/pip-constraints.txt
ENV PATH="$VIRTUAL_ENV/bin:${PATH}"

# PIP_CONSTRAINT is already active, so any of vllm's runtime requirements that
# name torch, torchvision or triton resolve to the version already installed
# above instead of pulling a generic PyPI wheel.
COPY --from=vllm /wheels/*.whl /tmp/vllm/
COPY --from=vllm /kernels /tmp/vllm-kernels
COPY vllm/requirements/common.txt /tmp/vllm-requirements-common.txt
RUN --mount=type=bind,source=scripts/build/final-vllm.sh,target=/scripts/build/final-vllm.sh \
    /scripts/build/final-vllm.sh

ARG GFX803_SOURCE_REV GFX803_PINS
RUN --mount=type=bind,source=scripts/gfx803-line.sh,target=/gfx803-line \
    /gfx803-line stamp /opt/rocm "${GFX803_LINE}" final "${GFX803_SOURCE_REV}" "${GFX803_PINS}"
