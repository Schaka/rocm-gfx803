# vLLM on gfx803 (Polaris): design notes

This folder is upstream vLLM `v0.29.0` with a gfx803 port applied on top. This
document explains what the port changes, why each change is needed, how fast it
is, and how to check a change. `BUILD.md` explains how to build it.

## What the port changes

The port touches twelve upstream files and adds three hand-written kernels with
their Python loaders.

| file | change |
| --- | --- |
| `CMakeLists.txt` | `gfx803` added to `HIP_SUPPORTED_ARCHS`, and `-O1` for one source file |
| `csrc/attention/dtype_float16.cuh` | `v_pk_{add,mul,fma}_f16` asm replaced with `__hadd2`/`__hmul2`/`__hfma2` |
| `csrc/quickreduce/base.h` | 7 packed-asm sites replaced with portable intrinsics, and `packed_add<int16_t>` made scalar |
| `csrc/quickreduce/quick_reduce_impl.cuh` | one `v_pk_add_f16` site, same treatment |
| `vllm/platforms/rocm.py` | `on_gfx803()`, a capability floor of major 8 instead of 9, and no bf16 |
| `vllm/model_executor/layers/utils.py` | the three GEMM/GEMV dispatch branches |
| `vllm/v1/attention/ops/chunked_prefill_paged_decode.py` | split-KV decode routing, `num_queries_per_kv_padded`, Triton launch settings |
| `vllm/v1/attention/ops/prefix_prefill.py` | a prefill tile that fits in LDS, `waves_per_eu` |
| `vllm/v1/attention/ops/triton_decode_attention.py` | `BLOCK`, `num_warps`, `num_stages`, and no matrix-core `extra_kargs` |
| `vllm/v1/attention/ops/triton_unified_attention.py` | prefill tile size and launch settings |
| `vllm/v1/executor/multiproc_executor.py` | force-exit after the parent dies, so that VRAM is released |
| `.gitignore` | whitelist `vllm/gfx803_kernels/*.hip` |

Some of these are needed before vLLM builds or starts at all:

- `v_pk_*` instructions exist only on gfx9 and later. vLLM compiles `csrc/` for
  every arch in `HIP_SUPPORTED_ARCHS`, so unguarded packed fp16 assembly breaks
  the gfx803 build. Upstream guards its other arch-specific kernels and supplies
  `#else` stubs, which is why three `csrc/` files are enough.
- The upstream 128x64 prefill tile needs about 80 KB of LDS. gfx803 has 64 KB, so
  the launch raises `OutOfResources`.
- gfx803 parses as major version 8, and the upstream capability parser rejects
  everything below 9.

The conservative Triton launch settings come from the gfx906 fork that the port
started from. They leave out `matrix_instr_nonkdim` and `kpack`, which steer
matrix-core code, and gfx803 has no matrix cores.

gfx803's default attention backend is `ROCM_ATTN`, so the split-KV path in
`chunked_prefill_paged_decode.py` is the live one. `triton_unified_attention.py`
serves the `TRITON_ATTN` backend, which is not the default.

### When you move to a newer vLLM

Look for new code in `csrc/` that uses gfx9 instructions outside an arch guard.
It shows up as a compile error in a file that nobody here edited, which is easy
to mistake for a toolchain problem.

Do not copy these parts of the gfx906 fork:

- Its GPTQ change to `dot22_8_f` uses `__ockl_fdot2`, which needs
  `v_dot2_f32_f16`. gfx803 does not have it, so the build stops with
  `Cannot select`.
- Its silent fp32-to-fp16 downcast in `fla/ops/chunk.py` turns an error into a
  loss of precision.

### One source file compiles at -O1

`csrc/libtorch_stable/custom_all_gather_reduce_scatter.cu` takes 9 seconds to
compile for gfx803 at `-O1`. At `-O2` it runs for more than seven minutes and
takes more than 20 GB. `CMakeLists.txt` therefore sets `-O1` for this file. The
kernel's logic does not change.

## Data types

Use fp16. gfx803 has no bf16 instruction. The ROCm GEMM fallback that runs
instead keeps only about bf16 precision in its accumulator, so a bf16 model
generates incoherent text. `supported_dtypes` leaves bf16 out on this arch:
`dtype="auto"` warns and picks fp16, and an explicit `bfloat16` fails with a
message that points at `--dtype=half`.

An fp32 model on an fp16 KV cache gives wrong values. `CopyWithScaleOp` in
`csrc/libtorch_stable/cache_kernels.cu` casts the source value straight to the
cache type, so a float is truncated into a 16-bit pattern with no error.

## Kernels and dispatch

The port brings its own fp16 kernels for the shapes where they beat rocBLAS. The
conditions are in `vllm/model_executor/layers/utils.py`. `n` is the number of
tokens in the step.

| step | condition | kernel |
| --- | --- | --- |
| decode, `n == 1` | `K <= 4096` and even `M` | `ops.LLMM1`, 2 rows per block |
| decode, `n == 1` | any other shape | `rocblas_hssgemv_strided_batched` |
| decode, `2 <= n <= 16` | no bias | `gfx803_gemv_m.hip` |
| prefill | output size divisible by 64, no bias, weight fits in the transposed cache | `gfx803_gemm_lib.hip` |
| prefill | any other shape | rocBLAS |
| decode attention | every sequence has `query_len == 1`, no ALiBi, sliding window, sinks or fp8 | `gfx803_attn_split.hip` |

The loaders call rocBLAS and the compiled kernels through `ctypes`, on Torch's
current stream. rocBLAS enums start at 111, so `rocblas_operation_transpose` is
112.

### Single-token decode

`LLMM1` is upstream's own kernel. It is built from portable HIP intrinsics, so it
runs on gfx803 without changes. It must not run at large `K`. Its launcher uses
about `K/8` threads per block and does not compare that with the limit of 1024.
At `K=8064` and `K=8192` it returns wrong values with no error, and at `K=8960`
the launch fails with `hipErrorInvalidConfiguration`. The dispatcher stops at
`K=4096` for that reason. `tools/vllm-diagnostics/repro_llmm1_bug.py` shows the
fault.

`gfx803_triton_gemv` is defined and not dispatched. It matches the reference on
synthetic data, but real generation through it collapses into repeated tokens.

### Multi-token decode

At small batches the tiled GEMM computes many more rows than it needs, because
its tile holds 64 rows. `gfx803_gemv_m.hip` reads each weight once and uses it
for every token in the batch. It reads weights in vLLM's own `[N, K]` layout, so
it needs no transposed copy.

The kernel exists for 2, 4, 8 and 16 tokens. A batch of another size runs the next
larger one with a mask on both the load and the store. The mask is required:
without it, the kernel writes past the end of the output and corrupts whatever
the caching allocator put there. The symptom is random output at a different
batch size, so test every size and not only powers of two.

Two details matter for speed. Load the batch's activations before the weight:
the other order was 8% slower at 8 tokens and 28% slower at 2. Keep the register
count low, because it limits how many waves run at once.
`tools/vllm-bench/vgpr_count.py` prints the count of a compiled `.so`.

GEMM time per decode step over Qwen3-0.6B's shapes is 10.8, 11.0, 14.9 and 31.4 ms
at 2, 4, 8 and 16 tokens. Reading the weights once takes 6.7 ms.

### Prefill

`gfx803_gemm_lib.hip` is a double-buffered GEMM. It needs weights in `[K, N]`
layout, so the loader keeps a transposed copy of each weight up to 64 MB. All
copies together are limited to `VLLM_GFX803_GEMM_CACHE_MB`, 768 by default, and
weights past that limit use rocBLAS. A larger cache leaves less VRAM for the KV
cache.

`__launch_bounds__(256, 1)` on the kernel is required for its speed. Without it,
the compiler assumes more waves per CU, runs out of registers, and spills 35 VGPRs
per thread to memory. Nothing in the source shows this. See "Reading a kernel's
register use" below.

### Split-KV decode attention

The live kernel is the HIP one. `VLLM_GFX803_ATTN_HIP_KERNEL=0` selects the Triton
version, which computes the same result. The HIP kernel handles one KV token at a
time, so it needs 61 VGPRs. The Triton version needs all 256 and spills 637
registers.

The buffers between the two kernel launches stay in a cache that is keyed by
shape, and an event separates the launches. Both are required. The second kernel
can still read a buffer after the Python wrapper returns, and the caching allocator
can hand that buffer to someone else in the meantime. Use an event and not
`cuda.synchronize()`, because a host sync is not allowed during graph capture.

### Approaches that lose

- A plain `tl.dot` Triton GEMM for prefill is 3.5 to 5 times slower than rocBLAS's
  fallback.
- An 8x8 register tile is slower than a 4x4 one, also without spills.
- `BLOCK_K` of 32 instead of 16 in a native-layout prefill GEMM is slower for every
  shape.
- fp16 kernels with an fp32 accumulator (Tensile's HPA) cannot be built for gfx803.
  They need `v_dot2_f32_f16`, `v_pk_fma_f16` or `v_mad_mix_f32`.
- HIP graph capture gives almost no speedup for decode after the kernels are fast.

## Measured speed

Each result names the stack that it ran on. None of them was measured again on a
later image.

Qwen2.5-1.5B-Instruct, fp16, RX 470, August 2026, one request. The llama.cpp column
is its Vulkan backend on the same card:

| | llama.cpp Vulkan | vLLM |
| --- | ---: | ---: |
| decode | 63.39 tok/s | 64.13 to 64.27 tok/s |
| prefill, 128 tokens | 607.52 tok/s | 583.77 to 584.78 tok/s |
| prefill, 512 tokens | not measured | 613.41 tok/s |

Qwen3-0.6B, fp16, RX 570, ROCm 10.0, `vllm 0.29.0+gfx803`, torch 2.14,
triton 3.8, measured with `bench_queries.py` (128 prompt tokens, 128 decode tokens,
3 repeats):

| concurrency | prefill tok/s | decode tok/s | per request tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 1217.9 | 106.7 | 106.7 |
| 4 | 1408.1 | 243.1 | 60.8 |
| 8 | 1595.0 | 336.8 | 42.1 |
| 16 | 1679.5 | 326.0 | 20.4 |

Decode with and without the multi-token GEMV, on the vLLM fork before `0.29.0`:

| concurrency | tiled GEMM tok/s | multi-token GEMV tok/s |
| ---: | ---: | ---: |
| 1 | 111.1 | 111.4 |
| 2 | 43.3 | 141.3 |
| 8 | 155.6 | 351.4 |
| 16 | 271.8 | 342.9 |

Other runs:

- Qwen3.5-2B, ROCm 10.0, `qwen35_2b_bench_v3.py`, 2101 prompt tokens and 128 decode
  tokens: prefill 311.0 tok/s, decode 30.2 tok/s.
- Qwen3-0.6B, published image with `vllm 0.20.1+gfx803` and triton 3.8, greedy:
  engine start 88 s, 46.6 tok/s.

## Lost completion interrupts

gfx7 and gfx8 can lose the interrupt that tells the driver that a copy finished.
The loss is intermittent. Tracing found no fault in the driver or in ROCr, which
points at the firmware. The usual place is the first upload of a compiled kernel.
After it happens once, every later dispatch in that process fails too. A signal
retry, a new queue, a warm-up dispatch and a delay between dispatches do not help. A
new process starts clean.

If vLLM hangs at startup, or if you run it for hours, start it through
`tools/host-setup/vllm-relaunch-supervisor.sh`. The script watches the first 180
seconds for the failure, kills the whole process tree, waits until VRAM is free, and
starts it again, up to 8 times.

Do not set `ROCR_GFX8_EOP_MITIGATION=1`. On ROCm 7.14 it could make the outcome worse
than the hang: the GPU dropped off the bus, or the whole machine locked up.
`rocm7.14/MIGRATION_NOTES.md` has the details.

`patches/kernel/REFERENCE-amdkfd-gfx7-8-missed-interrupt-wakeup.patch` fixes a
different fault with the same symptom. There the interrupt arrives, and the driver
wakes the wrong event.

## How to check a change

Check correctness before you measure speed.

1. Generate a few tokens with the command in Step 5 of `BUILD.md`. The text must be
   coherent.
2. Compare the kernel with `torch.nn.functional.linear` on the same input. The
   largest difference must be about 1e-4 to 1e-5.
3. For the multi-token GEMV, run `probe_gemv_m.py`. It checks every batch size from 2
   to 16 against an fp32 reference and fills the output with NaN first, so that a
   slot that the kernel never wrote is visible.
4. Run `verify_gemv_m.py` twice, with `VLLM_GFX803_GEMV_M=0` and with
   `VLLM_GFX803_GEMV_M=1`. The token ids must be identical. Use two processes, because
   vLLM selects the path at import.

The scripts are in `tools/vllm-bench/`. Load `env.sh` from that folder first.

```
cd /data/vllm-mobydick/vllm/model_executor/layers
hipcc --offload-arch=gfx803 -O3 -shared -fPIC \
  -o libgfx803gemv_m.so ../../gfx803_kernels/gfx803_gemv_m.hip
cd /path/to/rocm-gfx803/tools/vllm-bench
source env.sh
python probe_gemv_m.py
VLLM_GFX803_GEMV_M=0 python verify_gemv_m.py --concurrency 1,3,5,8 --decode 24
VLLM_GFX803_GEMV_M=1 python verify_gemv_m.py --concurrency 1,3,5,8 --decode 24
```

### Measuring speed

Use `bench_queries.py`, and alternate the two configurations. If you run one to
completion and then the other, the order alone can look like a 23% change.

For the latency of one request:

```
/opt/venv/bin/python3 -m vllm.entrypoints.cli.main bench latency \
  --model /data/qwen2.5-1.5b \
  --input-len 128 --output-len 64 --batch-size 1 \
  --num-iters-warmup 2 --num-iters 3 --dtype float16 \
  --gpu-memory-utilization 0.7 --max-model-len 1024 \
  --cudagraph-capture-sizes 1
```

`--cudagraph-capture-sizes 1` is required on an 8 GiB card. The default of 51 sizes
runs out of memory.

`rocprofv3 --kernel-trace` can hang on gfx803. For timings, pass
`profiler_config={"profiler": "torch", ...}` to `LLM()` and use
`llm.start_profile()` and `llm.stop_profile()`. That trace has CPU-side events only.

### Reading a kernel's register use

```
hipcc --offload-arch=gfx803 -O3 -o mybench mybench.hip
objcopy -O binary --only-section=.hip_fatbin mybench mybench.fatbin
/opt/rocm/llvm/bin/clang-offload-bundler -unbundle \
  -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx803 \
  -input=mybench.fatbin -output=mybench-gfx803.o
/opt/rocm/llvm/bin/llvm-readobj --elf-output-style=GNU -S --notes \
  mybench-gfx803.o | grep -E 'vgpr|sgpr|group_segment'
```

If `.vgpr_spill_count` is above 0, set
`__launch_bounds__(threads, minBlocksPerMultiprocessor)` first.

## Possible improvements

- The prefill GEMM skips layers with a bias, so `qkv_proj` in Qwen2.5 does not use it.
- Batch sizes between 2, 4, 8 and 16 pay for the mask in registers: 68 VGPRs against
  62 at 8 tokens. A masked first part and an unmasked rest could avoid that.
- At 8 tokens, decode attention takes about 6.5 ms per step, close to what is left to
  gain in the GEMM path.
