"""gfx803 (Polaris/GCN3) fast path for single-token linear layers.

rocBLAS's GEMM computes a tile of many rows even for the one row that a decode
step needs, so a GEMV is much faster here. gfx803_skinny_linear picks one of two:

1. `ops.LLMM1` for K <= 4096. This is upstream's kernel from
   csrc/rocm/skinny_gemms.cu. It uses only portable HIP intrinsics, so it runs on
   gfx803. At larger K it returns wrong values with no error: its launcher uses
   about K/8 threads per block, and at 1024 (K=8064 and K=8192) the result is
   wrong, inside vLLM's own `k <= 8192` gate. See NOTES.md, "Single-token decode".
2. `rocblas_hssgemv_strided_batched` for everything else. This is rocBLAS's
   hand-written GEMV, called through ctypes because PyTorch does not expose its
   rocBLAS handle to Python.

LLMM1 is 1.6 to 2 times as fast as the rocBLAS GEMV at K <= 4096.
"""

import ctypes
import functools

import torch

from vllm import _custom_ops as ops
from vllm.triton_utils import tl, triton

_LLMM1_MAX_K = 4096  # verified-safe ceiling; K=8064/8192 measured wrong

_ROCBLAS_OPERATION_NONE = 111
_ROCBLAS_OPERATION_TRANSPOSE = 112
_ROCBLAS_STATUS_SUCCESS = 0


@functools.lru_cache(maxsize=1)
def _librocblas() -> ctypes.CDLL:
    lib = ctypes.CDLL("librocblas.so", mode=ctypes.RTLD_GLOBAL)
    lib.rocblas_hssgemv_strided_batched.argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_int,  # transA
        ctypes.c_int,  # m
        ctypes.c_int,  # n
        ctypes.c_void_p,  # alpha ptr (host)
        ctypes.c_void_p,  # A
        ctypes.c_int,  # lda
        ctypes.c_int64,  # strideA
        ctypes.c_void_p,  # x
        ctypes.c_int,  # incx
        ctypes.c_int64,  # stridex
        ctypes.c_void_p,  # beta ptr (host)
        ctypes.c_void_p,  # y
        ctypes.c_int,  # incy
        ctypes.c_int64,  # stridey
        ctypes.c_int,  # batch_count
    ]
    lib.rocblas_hssgemv_strided_batched.restype = ctypes.c_int
    return lib


@functools.lru_cache(maxsize=1)
def _rocblas_handle() -> ctypes.c_void_p:
    lib = _librocblas()
    handle = ctypes.c_void_p()
    status = lib.rocblas_create_handle(ctypes.byref(handle))
    assert status == _ROCBLAS_STATUS_SUCCESS, f"rocblas_create_handle failed: {status}"
    return handle


def gfx803_skinny_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """y = weight @ x (+ bias) for a single decode token (x: length-K fp16 vector).

    weight: [M, K] fp16, row-major/contiguous (vLLM's standard layout).
    Returns: [M] fp32 (matches rocblas_hssgemv_strided_batched's S-accumulate
    output type -- callers on the fp16-through path should cast back).

    Bias is folded in via the GEMV's own beta/y-accumulate (y initialized to
    bias, beta=1) rather than a separate elementwise add -- avoids excluding
    Qwen2's qkv_proj (which has bias=True on q/k/v while o_proj/gate_up/down
    don't) from this fast path entirely.
    """
    M, K = weight.shape
    lib = _librocblas()
    handle = _rocblas_handle()
    lib.rocblas_set_stream(handle, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))

    alpha = ctypes.c_float(1.0)
    if bias is not None:
        y = bias.to(torch.float32).clone()
        beta = ctypes.c_float(1.0)
    else:
        y = torch.empty(M, dtype=torch.float32, device=x.device)
        beta = ctypes.c_float(0.0)
    status = lib.rocblas_hssgemv_strided_batched(
        handle, _ROCBLAS_OPERATION_TRANSPOSE,
        K, M,
        ctypes.cast(ctypes.byref(alpha), ctypes.c_void_p),
        weight.data_ptr(), K, K * M,
        x.data_ptr(), 1, 0,
        ctypes.cast(ctypes.byref(beta), ctypes.c_void_p),
        y.data_ptr(), 1, 0,
        1,
    )
    assert status == _ROCBLAS_STATUS_SUCCESS, f"rocblas_hssgemv_strided_batched failed: {status}"
    return y


@triton.jit
def _skinny_gemv_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    K, M,
    stride_wm, stride_wk,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rm_mask = rm < M

    acc = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        rk_mask = rk < K
        x = tl.load(x_ptr + rk, mask=rk_mask, other=0.0).to(tl.float32)
        w = tl.load(
            w_ptr + rm[:, None] * stride_wm + rk[None, :] * stride_wk,
            mask=rm_mask[:, None] & rk_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + rm, mask=rm_mask, other=0.0).to(tl.float32)

    tl.store(out_ptr + rm, acc, mask=rm_mask)


def gfx803_triton_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """y = weight @ x (+ bias) for a single decode token, own Triton kernel.

    gfx803_skinny_linear does not dispatch to this kernel. It matches the
    reference on synthetic data at every shape, but real generation through it
    collapses into repeated tokens.
    """
    M, K = weight.shape
    out = torch.empty(M, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(M, 16),)
    _skinny_gemv_kernel[grid](
        x, weight, bias, out,
        K, M,
        weight.stride(0), weight.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=16, BLOCK_K=256,
        num_warps=2,
    )
    return out


def gfx803_skinny_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Decode-time (n==1) linear layer for gfx803: LLMM1 where verified safe,
    rocblas_hssgemv_strided_batched otherwise. Returns fp32 (matches both
    kernels' accumulate type -- callers on the fp16-through path should cast
    back). See module docstring for why K gates LLMM1's use, and
    gfx803_triton_gemv's own docstring for why it's defined but not
    dispatched here.
    """
    M, K = weight.shape
    if K <= _LLMM1_MAX_K and M % 2 == 0:
        # rows_per_block=2 is 1-4% faster than 4 on every Qwen2.5-1.5B shape.
        out = ops.LLMM1(weight, x.unsqueeze(0), 2).view(M)
        if bias is not None:
            # LLMM1 returns fp16, the dtype of the bias, so no fp32 round trip.
            out = out + bias
        return out
    return gfx803_skinny_gemv(x, weight, bias).to(x.dtype)
