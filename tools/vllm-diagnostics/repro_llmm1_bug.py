"""Standalone repro for the wrong results of vLLM's LLMM1 kernel on gfx803
(csrc/rocm/skinny_gemms.cu, LLGemm1_kernel).

It needs vLLM (for `vllm._custom_ops.LLMM1`) and a gfx803 card. It compares the
op with torch.nn.functional.linear, without an engine or a model.

Usage: python3 repro_llmm1_bug.py

Expected on gfx803:
  - K=1536: correct (384 threads per block).
  - K=8064 and K=8192: launches and returns wrong values, max_abs_diff about
    2.1 to 2.4 (1024 threads per block, exactly the hardware limit).
  - K=8960: the launch fails with hipErrorInvalidConfiguration (1152 threads per
    block).

The host launcher computes NUM_THREADS = ceil_to_multiple_of(64, K / 8) and does
not compare it with the limit of 1024. Why exactly 1024 threads give wrong values
is unknown. Two candidates are register spills at that width, and the second
reduction stage, which assumes at most 32 warps per block.

vllm/model_executor/layers/gfx803_gemv.py uses LLMM1 only up to K=4096 for this
reason.
"""

import torch

from vllm import _custom_ops as ops

torch.manual_seed(0)


def check(M: int, K: int, rows_per_block: int = 2) -> None:
    weight = (torch.randn(M, K, dtype=torch.float32) * 0.02).half().cuda()
    x = (torch.randn(K, dtype=torch.float32) * 0.5).half().cuda()

    ref = torch.nn.functional.linear(x.float(), weight.float())
    try:
        out = ops.LLMM1(weight, x.unsqueeze(0), rows_per_block).view(M)
        # LLMM1 launches async; an invalid launch config doesn't raise here
        # or even at torch.cuda.synchronize() -- it only actually surfaces
        # on the *next* real device-touching op, which is why the whole
        # correctness check (not just the launch) has to be inside this
        # try block.
        diff = (out.float() - ref).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
    except Exception as e:
        print(f"M={M} K={K} rows_per_block={rows_per_block}: LAUNCH FAILED -- {type(e).__name__}: {e}".splitlines()[0])
        return

    status = "OK" if max_diff < 1e-2 else "WRONG"
    print(
        f"M={M} K={K} rows_per_block={rows_per_block}: "
        f"max_abs_diff={max_diff:.4e} mean_abs_diff={mean_diff:.4e}  [{status}]"
    )


if __name__ == "__main__":
    check(M=1536, K=1536)   # expected: OK
    check(M=1536, K=8064)   # expected: WRONG (silent miscompute, NUM_THREADS==1024)
    check(M=1536, K=8192)   # expected: WRONG (silent miscompute, NUM_THREADS==1024)
    check(M=1536, K=8960)   # down_proj's real shape -- expected: LAUNCH FAILED (NUM_THREADS==1152, hipErrorInvalidConfiguration)
