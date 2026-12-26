"""gfx803 (Polaris/GCN3) hand-written GEMM for prefill (n>1) linear layers.

utils.py routes a weight here when its output size is divisible by 64, it has no
bias, and its transposed copy fits in the cache below. For those shapes this
kernel beats rocBLAS. VLLM_GFX803_GEMM_CACHE_MB limits the cache, and a weight
past that limit uses rocBLAS.

`__launch_bounds__(256, 1)` on the kernel is required for its speed. Without it,
the compiler targets a higher occupancy and spills 35 VGPRs per thread to memory
on every iteration. NOTES.md, "Reading a kernel's register use", shows how to
see that.

Compiled once via `hipcc --offload-arch=gfx803 -O3 -shared -fPIC -o
libgfx803gemm.so ../../gfx803_kernels/gfx803_gemm_lib.hip` (source lives
in `vllm/gfx803_kernels/`, not this directory -- the compiled `.so` still
needs to land here, next to this loader, for the `__file__`-relative
ctypes path below to find it), loaded here via ctypes -- same pattern as
gfx803_gemv.py's rocBLAS bridge, since PyTorch doesn't expose a way to
launch an arbitrary custom HIP kernel from
Python without either a full C++ extension rebuild or this ctypes
approach.

IMPORTANT layout requirement: the kernel computes C[M,N] = A[M,K] @
B[K,N], with B expected in [K,N] row-major layout -- the *transpose* of
vLLM's standard [N,K] (out_features, in_features) weight storage.
Transposing per call would erase the whole performance win, so this
module caches one transposed-contiguous copy of each weight tensor
(keyed by the weight tensor's identity) the first time it's used, exactly
the same one-time-cost-then-reuse pattern as everything else in this
gfx803 kernel set.

A native-[N,K]-layout kernel needs no copy but is slower. Reading the weight in
its native layout means adjacent threads land on far-apart rows (K*2
bytes apart) instead of the contiguous, coalesced reads the transposed
layout gives, and that per-call slowdown outweighed the coverage gain it
would have bought back then (moot now that coverage is intentionally
narrowed to gate_up_proj only).
"""

import ctypes
import functools
import os

import torch

_LIB_PATH = __file__.rsplit("/", 1)[0] + "/libgfx803gemm.so"


@functools.lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(_LIB_PATH, mode=ctypes.RTLD_GLOBAL)
    lib.gfx803_gemm_launch.argtypes = [
        ctypes.c_void_p,  # A
        ctypes.c_void_p,  # B
        ctypes.c_void_p,  # C
        ctypes.c_int,  # M
        ctypes.c_int,  # N
        ctypes.c_int,  # K
        ctypes.c_void_p,  # stream
    ]
    lib.gfx803_gemm_launch.restype = None
    return lib


# weight tensor id() -> transposed-contiguous [K, N] fp16 copy. Weights are
# static after model load, so this is a true one-time cost per weight, not
# a per-call cost -- id() is safe here because we only ever cache a live
# nn.Parameter's storage for the process lifetime (never a transient
# tensor), matching how vLLM itself holds weight references.
#
# A transposed copy stays in VRAM for good, so very large weights (lm_head) are
# not worth one on an 8 GB card.
_MAX_CACHED_WEIGHT_BYTES = 64 * 1024 * 1024
# Total for all cached weights. 768 MB is about 10% of an 8 GB card. A larger
# value makes prefill faster for models whose weights do not all fit, and it
# leaves less VRAM for the KV cache. Decode speed does not depend on it.
_MAX_TOTAL_CACHE_BYTES = int(os.environ.get("VLLM_GFX803_GEMM_CACHE_MB", "768")) * 1024 * 1024
_TRANSPOSED_WEIGHT_CACHE: dict[int, torch.Tensor] = {}
_cache_bytes_used = 0


def _transposed_weight(weight: torch.Tensor) -> torch.Tensor | None:
    global _cache_bytes_used
    key = id(weight)
    cached = _TRANSPOSED_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    nbytes = weight.numel() * weight.element_size()
    if nbytes > _MAX_CACHED_WEIGHT_BYTES:
        return None
    if _cache_bytes_used + nbytes > _MAX_TOTAL_CACHE_BYTES:
        return None
    cached = weight.t().contiguous()
    _TRANSPOSED_WEIGHT_CACHE[key] = cached
    _cache_bytes_used += nbytes
    return cached


def gfx803_prefill_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """C = x @ weight.T, x: [M, K] fp16, weight: [N, K] fp16 (vLLM's
    standard row-major layout). Returns [M, N] fp16, or None if `weight`
    is too large to cache a transposed copy of (see
    `_MAX_CACHED_WEIGHT_BYTES`) -- callers must fall back to their normal
    GEMM path in that case.
    """
    M, K = x.shape
    N = weight.shape[0]
    b = _transposed_weight(weight)
    if b is None:
        return None
    out = torch.empty(M, N, dtype=torch.float16, device=x.device)
    lib = _lib()
    lib.gfx803_gemm_launch(
        x.data_ptr(), b.data_ptr(), out.data_ptr(),
        M, N, K,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
    )
    return out
