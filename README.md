# rocm-gfx803

This repo keeps AMD Polaris (gfx803: RX 460/470/480/560/570/580/590 and close
relatives) working on the MIGraphX + ONNX Runtime + PyTorch stack. It was split
out of [`rocm-migraphx-ort-builder`](../rocm-migraphx-ort-builder) into its own
repository.

## Prebuilt images: do not build this yourself

CI builds the final image and pushes it to GHCR. You only need a local build
when you change a patch. Pull the newest successful build:

```bash
docker pull ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803
```

Every ROCm 10.x release also gets a fixed tag, `rocm<major.minor>-gfx803`.
`ROCM_VERSION` in `docker-bake.hcl` names the release that the current pin
builds.

`docker-bake.hcl` gives the whole tag scheme: per-component images, cache tags, and
dated tags.

## Why a separate repo

AMD stopped building gfx803 support after ROCm 6.0. ROCm 7 and newer reject the
card outright when HSA creates the agent. Every part that makes gfx803 work is a
local patch here. One patch restores the legacy doorbell, which ROCm 7 needs
just to start a kernel. A larger set of Tensile, MIOpen, and MIGraphX patches
correct bugs that only appear on this old GCN3 hardware.

That patch set changes faster than, and separately from, the mainline
nightly/release pipeline that `rocm-migraphx-ort-builder` runs for every other
architecture. Keeping it there meant that every gfx803 investigation added
noise to a repo that needs none of it. This repo now holds that investigation
and patch history.

The link between the two repos runs one way. The mainline docs point here for
gfx803. This repo does not track or copy the mainline per-architecture matrix.
The versions follow AMD's release track, so gfx803 does not silently lag the
supported line it came from. MIGraphX follows `release/rocm-rel-<major.minor>`.
If AMD cuts no MIGraphX branch for a release, the pin is the exact commit that
AMD's MIGraphX package names. PyTorch is ROCm/pytorch `release/2.15`, the newest
release branch, with triton at the exact commit that branch pins. ORT is
`v1.31.1`, from the `rel-1.31.1` branch of ROCm's fork, because
`github.com/microsoft/onnxruntime` does not exist any more.

## Status

ROCm 10.x (this repo's root) is the only line, under active development. The
image carries the whole ROCm 10.x stack, at the release that `ROCM_VERSION` in
`docker-bake.hcl` names, built from source: ROCr and the CLR runtime, rocBLAS,
MIOpen, rocSOLVER, rocSPARSE, RCCL, MIGraphX, PyTorch, ONNX Runtime and Triton. The
base image's AMDGPU code generator, comgr and `ockl.bc` are rebuilt with gfx8
patches, and every component compiles its gfx803 code with them. The gfx803 vLLM
fork is installed beside them. Everything is on its default path, and the
environment the card needs is already set (`LD_PRELOAD` for the rocBLAS sgemm
shim, `PYTHONPATH` for amdsmi, `HSA_OVERRIDE_GFX_VERSION`), so a container started
from the image imports and runs any of it with no further setup.

`tools/imgvalidate.sh` passed on the card (RX 470) with the ROCm 10.1 image on
2026-10-06. No ROCm 10.2 image has run on a card yet. The card is a dispatch
agent, and `verify.py` passes. Every coherence probe shows zero anomalies, and
the control with the fence off reproduces the fault. The fp16 GEMM and
convolution sweep passes 27 of 27 with and without the SGEMM shim. The triton
dot canary passes for fp16, bf16, fp32 and int8, and the torch op suite passes
202 of 202. The kernel log shows no GPU fault, reset or ring timeout.

`tools/imgvalidate.sh` is the first check for an image built from a new pin.
Each patch header names the repro for its own fix. A header that says NOT YET
RE-VERIFIED ON REAL HARDWARE names a fix whose own repro did not run on the
current pin. Other hardware measurements in this README and in the patch headers
ran on ROCm 10.0.

Where each part is documented:

- The image as a whole, on the card: `tools/imgvalidate.sh <image-tag>`.
- Triton, and the three patches that make it work on gfx803:
  `patches/triton/README.md`.
- Building vLLM, running it inside the image, and its engine check:
  `vllm/BUILD.md`. Findings and measured numbers: `vllm/NOTES.md`.
- The compiler: `patches/llvm/`. Each patch header states the wrong code that
  the stock compiler generates for gfx8, and `patches/llvm/check-codegen.sh`
  shows it on a probe that needs no card.
- The ROCm stack and kernel-side fixes: `patches/*/`, each patch header stating
  the fault it removes and the evidence for it.
- Pins, provenance and the tag scheme: "Component images, pins, and line
  provenance" below.

### Required host setup

VBIOS and VRAM clock: this card's VRAM must run at or below its rated speed. The
rating is 1750 MHz on the mining-tuned VBIOS that this box shipped with, and that
limit was confirmed by core overdrive. A stock VBIOS from the correct vendor
needs no overdrive. VRAM above spec causes real GPU VM faults in MIOpen
(`pool_sweep`) and GPU hangs in vLLM. Both have the same hardware cause and
neither is a software bug. See "Host VBIOS setting" below and
`RESOLVED_VRAM_MARGINALITY_INVESTIGATION.md`.

Optional, informational only: `patches/rocm-systems/aql-ring-queue-full-workaround.patch`
restores the AQL ring's double mapping for GFXIP 7 and 8. It raises the queue
from 64 packets to 131072, which is 2048 times the unpatched cap, and the build
applies it automatically, so there is no host action to take. It requires a
kernel that does NOT carry `REFERENCE-amdkfd-gfx7-8-queue-size-writeback`, and it
must not be combined with `graph-replay-queue-size-cap.patch`.

Keep the driver's compute-wave save and restore on: `cat
/sys/module/amdgpu/parameters/cwsr_enable` must print 1, which is the default.
A kernel that traps, such as a failed device-side assert, halts its wave. The
driver can then remove that process's queues only by saving the halted wave.
With CWSR off it cannot, and after its preemption timeout it resets the whole
GPU, so every ROCm process on the card loses its work. spy1134 measured this
on an RX 590 (https://github.com/spy1134/rocm-gfx803, docs/FINDINGS.md).

Host copies run as blit kernels by default. `HSA_ENABLE_SDMA=1` moves them to
the SDMA engine (`patches/rocm-systems/gfx8-sdma-blit.patch`), so that a copy
on one stream overlaps a kernel on another. If you set it, set
`ROC_CPU_WAIT_FOR_SIGNAL=1` too. The patch header says why: without it, a
second ROCm process on the card can make the SDMA engine wait forever, and the
driver then resets the card.

### vLLM on gfx803

The gfx803 vLLM hard fork lives at `vllm/` (repo root). It targets the ROCm 10.x
stack. The hand-written gfx803
kernels (`vllm/vllm/gfx803_kernels/*.hip`) are version-agnostic source. Each one
is compiled once with the stack's own
`hipcc --offload-arch=gfx803 -O3 -shared -fPIC`, and each loader's docstring
gives the exact call. `librocblas.so` resolves through the stack's
`LD_LIBRARY_PATH`, which is `/opt/rocm/core-<major.minor>/lib`. The compiled
`.so` files are built on the box next to their loaders and never committed, so
this repo pins nothing stack-specific and a fresh build against the pinned stack
works.

Hardware validation of vLLM ran on ROCm 10.0 (2026-09-02) and is open on the
current 10.x pin. Measured on the box with `qwen35_2b_bench_v3.py`: EXIT=0, prefill 311.0 tok/s, decode
30.2 tok/s. vLLM's runs on this stack depend on
`patches/rocm-systems/va-reuse-defer-noremap.patch` and
`patches/rocm-systems/d2h-null-dsthost.patch`, each of which states the fault it
removes in its own header.

The final image sets `TORCH_DIST_USE_NCCL2=0`. Without it, PyTorch 2.15 creates
an RCCL communicator for every process group at once, and each one takes about
1 GiB of VRAM. vLLM opens about six groups before it measures free memory, so on
an 8 GB card it stops with `Free memory on device cuda:0 (1.67/8.0 GiB)`. With
it, a group creates its communicator at its first collective, and a one-GPU run
does not reach one before that measurement. A torch 2.15 install outside the
image needs the same variable. Measured on one RX 570 8 GB (2026-12-24): free
VRAM stays at 8178 MiB through `init_process_group("nccl")` and six
`new_group([0])` calls, and Qwen3-0.6B fp16 starts at
`gpu_memory_utilization=0.7` with a 2.2 GiB KV cache. To check another setup,
compare `torch.cuda.mem_get_info(0)` before and after those calls.

The published `latest-gfx803` image carries that fork too: `final` installs the
wheel and the three compiled gfx803 kernels into `/opt/venv`, so running vLLM
needs no box-native install. What it does need is
`patches/triton/gfx803-vdot-gate.patch` inside the image's triton: without it an
fp16 `tl.dot` is a fatal LLVM abort and no engine starts, because the attention
backend's prefill kernel is one. Measured on the image (2026-09-12) with that
patch: engine init 88 s and coherent greedy generation at 46.6 tok/s on
Qwen3-0.6B. bf16 is not usable on this card and the platform says so rather than
computing it: gfx803 has no bf16 instruction, and the ROCm GEMM fallback that
would run instead keeps ~bf16 precision in its accumulator (3.1e-03 relative
error against 3.9e-04 for fp16), which produced incoherent text instead of an
error. `supported_dtypes` omits bf16 on this arch, so `dtype="auto"` warns and
falls back to fp16, and an explicit `--dtype bfloat16` fails with a message
pointing at `--dtype=half`.

### Two or more cards

`torch.distributed` with the `nccl` backend uses RCCL to move data between
cards. AMD ships no RCCL kernels for gfx803, so the image carries an RCCL that is
built from source with them (`docker/rccl.Dockerfile`). With AMD's own library, a
process group can start, but its first collective between two cards fails.

On two RX 570, `all_reduce` and `all_gather` return correct data, and vLLM runs
with `tensor_parallel_size=2`. The send/receive exchange in the test below is
NOT YET RE-VERIFIED ON REAL HARDWARE. To run the test, pass two cards to the
container, save this as `two_cards.py`, and run
`torchrun --nproc_per_node=2 two_cards.py`:

```python
import torch, torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
for n in (1, 1000, 1 << 16, 1 << 20, 1 << 24):
    base = torch.arange(n, device="cuda", dtype=torch.float32) % 1000 + 1
    x = base * (rank + 1)
    dist.all_reduce(x)
    assert torch.equal(x, base * (world * (world + 1) // 2)), ("all_reduce", n)
    parts = [torch.empty_like(base) for _ in range(world)]
    dist.all_gather(parts, base + rank)
    assert all(torch.equal(p, base + r) for r, p in enumerate(parts)), ("all_gather", n)
    got = torch.empty_like(base)
    ops = [dist.P2POp(dist.isend, base + rank, (rank + 1) % world),
           dist.P2POp(dist.irecv, got, (rank - 1) % world)]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    assert torch.equal(got, base + (rank - 1) % world), ("send/recv", n)
print(f"rank {rank}: OK")
dist.destroy_process_group()
```

Each rank must print `OK`. If it hangs, run it again with `HSA_DISABLE_CACHE=1`,
which makes all GPU memory uncached. A pass with that setting only means that one
card does not see what the other one wrote. The sizes go from one element to 64 MiB, because RCCL
picks a different protocol for small and large messages.

## Component images, pins, and line provenance

A component target either builds from source or consumes a published
`ghcr.io/<owner>/rocm-<component>-builder` image as a named build context, chosen
by the `WITH_*_IMAGE` variables in `docker-bake.hcl`. That handoff is not a
cache. It is an artifact handoff, and a tag name alone did not identify it well
enough.

- The intermediate component tags name the line (`:gfx803-rocm<major.minor>`,
  from the `LINE` variable, which `docker-bake.hcl` derives from `ROCM_VERSION`).
  The main line used to publish and consume the unsuffixed `:gfx803`, which is
  also what an earlier line of this repo published under. So a component whose
  job had not run since the switch was consumed into an image of another line as
  if it belonged there. This was seen directly:
  `rocm-migraphx-builder:gfx803` and `rocm-migraphx-torch-builder:gfx803` held
  `/opt/rocm/core-7.14` and a torch 2.13 wheel. A mixed-line image assembles,
  imports, and misbehaves only on real hardware. Because the line names the
  minor release, a component image from one 10.x release cannot enter a build
  for another. The final image keeps the names that downstream pulls:
  `latest-gfx803`, `rocm<major.minor>-gfx803`, and `<date>-gfx803`.
- Every target states which line it inherited. A component image carries
  `/opt/rocm/.gfx803-line` (written by `scripts/gfx803-line.sh`) with the line,
  the `rocm-gfx803` revision, and the resolved upstream commits, plus the
  `io.rocm.gfx803.*` image labels. A marker that names a different line stops the
  build. An inherited tree with no marker (published before this scheme) warns
  instead of stopping, because that is every image published to date. Set
  `GFX803_LINE_STRICT=1` to make the missing marker fatal too.
- Branch pins stay the policy, and CI adds the commit. The `*_REF` args are still
  release branches. A `git clone` of a
  branch happens inside a `RUN`, so the layer's cache key is the command text,
  and that text does not change when upstream pushes. So a stale layer can
  survive a tip move with nothing to show it. `scripts/ci/resolve-pins.sh` reads
  the refs from `docker-bake.hcl` and resolves each one to its commit once per
  run with `git ls-remote`. It stops the run if a ref cannot be resolved. The commit is passed as `*_SHA`, and
  `scripts/git-pin.sh` fetches that commit with `--depth 1` instead of cloning
  full history. The resolved set is recorded in the image marker.

The compiler is the exception to branch pins. The `llvm` target rebuilds files
inside the base image's compiler, so its source has to be the commit that the
base image's clang was built from, not a branch tip. `LLVM_REF`,
`LLVM_BUILD_IMAGE` and the two SPIR-V refs in `docker-bake.hcl` are exact
commits and an image digest, and the comments there say where each one comes
from. If the base image's clang names another commit, the build stops. A move
to another ROCm release changes them together with `ROCM_VERSION`.

Nobody sets these values by hand, and nothing needs re-cutting when AMD pushes.
The resolution runs by itself on every run. The `*_SHA` values are optional
inputs to the build, not to people. A plain local `docker buildx bake` still
works: it follows the branch, and `git-pin.sh` says so on stderr.
A run that cannot resolve a pin fails after three retries, rather than producing
an image that cannot say what it holds.

A pull request can be published for testing before it merges. Run the workflow
on the PR's branch, with `pr-number` set to the PR's number. Each component that
the run builds publishes under its normal tag plus `-pr<N>`, for example
`:gfx803-rocm10.2-pr13`, and the other targets in the run consume that tag. A
component that the run skips is consumed under its normal published tag. The
final image publishes only `rocm<major.minor>-gfx803-pr<N>`. The PR build reads
the main build cache and writes its own `cache-gfx803-rocm<major.minor>-pr<N>`.
`latest-gfx803`, `rocm<major.minor>-gfx803`, the dated tag, and the main build
cache do not change. A change that touches only ROCR-Runtime or CLR needs only
the `rocr-clr` and `final` jobs, because `final` installs the HIP runtime
libraries from the `rocr-clr` image.

## Building

The build applies its patches per project before that component compiles from
source. It is a Docker Bake graph.

```sh
# the whole graph
docker buildx bake

# one component and its dependencies
docker buildx bake rocblas

# the resolved graph, with no build: tags, contexts, args, cache refs
docker buildx bake --print final

# every version pin in one place
docker buildx bake --print pins
```

Set `TENSOR_TOPK_OPT_LEVEL=-O0` in the environment of any local bake that builds
PyTorch, which includes `final`. ROCm 10.1's compiler does not finish the gfx803
code of the one file `TensorTopK.hip` at -O1 or higher: it keeps taking memory
until the host runs out. At -O0 the file compiles in under a minute. Nobody has
measured ROCm 10.2's compiler on this file, so CI passes -O0 as well.

```sh
TENSOR_TOPK_OPT_LEVEL=-O0 docker buildx bake final
```

Every component (ROCR-Runtime and CLR, rocBLAS, MIOpen, rocSOLVER, rocSPARSE,
RCCL, MIGraphX, PyTorch, torchvision, torchaudio, ONNX Runtime) is compiled from
source. There is no prebuilt gfx803 wheel anywhere upstream. The mainline repo's
newer architectures sometimes have one, and a published wheel replaces a
recompile there. CI keeps the same rule here. It publishes each component as its
own image, so a later component consumes it as a build context instead of
rebuilding it. See "Component images, pins, and line provenance".

The `llvm` target comes first and takes the longest: it builds LLVM, clang,
lld, the device libraries and comgr, which takes hours. It builds in TheRock's
own build image, because the rebuilt `libLLVM.so` has to keep the ABI that the
base image's stock tools expect, and `patches/llvm/check-llvm.sh` compares the
result with the stock files before anything uses it. `python-base` then installs
the rebuilt files over the base image, so every other target compiles with
them. A local bake of `final` builds `llvm` too. To reuse a published one, set
`WITH_LLVM_IMAGE=true`.

`docker-bake.hcl` is the single source of truth: image names, tags, cache refs,
version pins, and which target gets its dependency from a prebuilt image. Each
`docker/<name>.Dockerfile` declares bare ARGs and takes its values from there.
The long build steps live in `scripts/build/<name>.sh`, mounted into the build
rather than copied into the image. The workflows set variables and name one
target, and carry no build logic of their own.

For the on-hardware checks, run `verify.py` inside a container started with
`--device=/dev/kfd --device=/dev/dri --group-add video`. It checks the paths
that only real hardware can show, and each one can import cleanly and still
fail or fall back silently:

- The MIGraphX EP is present and does real GPU work.
- rocBLAS GEMM and MIOpen convolution match a CPU reference.
- rocSOLVER embeds real device code for gfx803.
- `torch.linalg` results match CPU.
- A host copy of a fresh GPU result is not stale.

## Patches: philosophy and conventions

Every patch under `patches/` carries its own header. The header gives the reason
(what is broken, how it was found, and the hardware measurements where they
apply) before the change (the diff). When the upstream source moved and a patch
needed re-diffing, the header also carries that note. Read the header before you
touch the code it targets, because the diff alone rarely shows the reason.

Two apply styles exist on purpose. The `.sh` drivers under
`patches/rocm-systems/` use `git apply`, because their target `rocm-systems` is
cloned as a real git repository root. Everything else (`llvm/`, `rocblas/`,
`miopen/`, `rocsolver/`, `migraphx/`, `pytorch/`) uses `patch -p1`, because
those targets are sparse-checked-out subdirectories of a monorepo. On this box's
git version, `git apply --check` in such a tree reports success and changes
nothing ("Skipped patch", exit 0) instead of failing loudly. Every driver checks
its own result: it greps for a marker string after the apply and fails the build
when the marker is absent. So a patch that quietly stopped applying cannot ship
unpatched code.

## When a patch needs updating

A gfx803 patch stops applying, or starts applying with fuzz, when the pinned
upstream commit moves and the target file changed shape around it. That is
expected. It is not a sign that the patch is wrong. Before you re-diff:

1. Make sure that the bug is still there. A newer upstream commit sometimes fixes
   the underlying fault outright, or replaces the whole code path a patch
   targeted with something new. This repo's history has both outcomes; the
   archived `rocm7.14/MIGRATION_NOTES.md` records them. Grep the new source for
   the target function or struct before you assume a re-diff is needed.
2. Make sure that the fix is still gfx803-specific. Some of these bugs are
   architecture-general faults that gfx803's kernel and solver selection merely
   exposes, such as the small-GEMM assembly miscompute. Others are real hardware gaps. If a new investigation shows that
   the same code path misfires on other architectures, report it upstream, and
   patch here only in addition to that.
3. Re-test on real hardware, and do not treat a clean apply as a fix. A patch
   that compiles proves nothing about correctness. Several patches here were
   re-diffed successfully and then marked NOT YET RE-VERIFIED ON REAL HARDWARE,
   until someone ran the original repro against the new binaries. Each patch
   header and the Status section above state the current state.

## Host BIOS setting: keep PCIe ASPM off

On at least one gfx803 host, PCIe ASPM (link power management) enabled in the
BIOS caused rare stalls and hangs under GPU load that were extremely hard to
diagnose. They look like a driver or kernel bug, and they can cost hours before
you find a power-management setting that is outside the software stack entirely.
Keep ASPM disabled in the BIOS on any gfx803 host until that specific board
proves otherwise. If the board will not hand OS-level control of ASPM to Linux,
clear the already-programmed register bits with `setpci` or the kernel cmdline.
`tools/host-setup/` has a working `setpci`-based systemd unit for such boards.

## Host VBIOS setting: mining-tuned VRAM clocks cause random GPU faults and hangs

At least one gfx803 card used with this repo (Sapphire RX 470 8GB Mining UEFI,
Hynix `H5GQ8H24MJR` VRAM) shipped with a mining-tuned VBIOS that runs VRAM (MCLK)
at 2000-2100 MHz. That is above the rating of a 7 Gbps Hynix chip. Under a
correctness-checked compute workload this produced two symptoms. Both needed real
investigation to rule out as software bugs: ioctl tracing, PM4 dispatch tracing,
a kernel-side TLB-flush review, and GPU-side wave-state capture through debugfs.
`RESOLVED_VRAM_MARGINALITY_INVESTIGATION.md` holds that investigation.

- `tools/correctness-suite/pool_sweep`: an intermittent GPU VM fault at a
  deterministic address, in about 50% of runs.
- vLLM and other sustained loads: an intermittent hang that cannot be recovered,
  where a wave waits forever in `s_waitcnt vmcnt(0)` for a vector-memory op that
  never returns. Killing the stuck process fails a KFD queue eviction, so a
  reboot is needed.

A mining workload tolerates occasional VRAM bit errors that a
correctness-checked or long-running workload does not. In the latter it surfaces
as a fault, a hang, or a silently wrong result.

Flash a VBIOS whose VRAM clock matches the real rating of the installed memory. Use `amdvbflash`'s force-flash mode (`amdvbflash -f -p 0 <rom>`), and
always dump and keep the existing ROM first. Two independent hardware tests
confirm this:

- The card's own mining VBIOS, with MCLK capped at 1750 MHz through core
  overdrive (`amdgpu.ppfeaturemask=0xffffffff` plus `pp_od_clk_voltage`): 64 of
  64 clean runs, against repeated hangs and crashes in the same boot at 2000 MHz
  with every other binary held identical.
- A real Sapphire RX570 Nitro VBIOS with correct-vendor Hynix straps
  (`113-2E366AU-X56`, from
  https://www.techpowerup.com/vgabios/212597/212597), whose stock MCLK table ends
  at 1750 MHz: 75 of 75 clean runs at stock settings, no overdrive. This is the
  recommended fix for the same Sapphire RX 470 8GB Mining UEFI card with Hynix
  memory, and it needs no software workaround at all.

Two other RX570 VBIOS files with Samsung straps (the wrong vendor for this
card's Hynix chips) did not probe at all (`SMU load firmware failed`,
`probe with driver amdgpu failed with error -22`) instead of hanging. That is a
different and harder failure mode. Match the VBIOS memory-vendor strap to the
chips that are physically installed, and not only to the card model and VRAM
size.

Read the VRAM clock with `cat /sys/class/drm/card*/device/pp_dpm_mclk` and compare
it with the card's real rating before you accept a gfx803 GPU fault or hang report
as a software bug.

## What needs real gfx803 hardware to validate, and what does not

- The card is needed for anything that dispatches a GPU kernel: `verify.py`,
  `tools/correctness-suite/`, `tools/tc-staleness/`, any real transcription or inference
  run, and MIOpen's own `MIOpenDriver -V 1` check. `tools/imgvalidate.sh <image-tag>`
  runs the whole set against a built image in one pass, including the control arms that
  must reproduce each bug with its fix switched off; run it before calling a release
  validated. Silent miscompute is the common bug
  class here, where `rocblas_status_success` returns with wrong numbers. A CPU or
  an emulator cannot reproduce it, and a patch that only "applies clean" and
  "compiles" has proved nothing about correctness.
- The card is not needed for these: whether a Dockerfile builds at all, whether a
  patch applies against a given pin, and where a bug lives, which source-level
  tracing answers. MIOpen's own `MIOPEN_ENABLE_LOGGING_CMD` traces and
  `MIGRAPHX_TRACE_COMPILE` plus upstream source diffs located several root causes
  in this repo's history without touching a GPU. A cross-architecture
  differential test against an image for a different card also needs no gfx803
  card, and separates "this repo broke it" from "upstream never worked here".

## See also

- `MIGRATION_NOTES.md`: the migration log, with the pins, what was inherited,
  and what is still open.
- [`rocm-migraphx-ort-builder`](../rocm-migraphx-ort-builder): the mainline
  (gfx900 and newer) build that this repo split from and follows version-wise.

## Work taken from other projects

Several fixes here come from spy1134's
[rocm-gfx803](https://github.com/spy1134/rocm-gfx803), a separate gfx803 stack
on ROCm 10.2 that is released under the MIT License. Each file that carries
that work names its origin in its header, and `NOTICE` lists them:

- The gfx8 compiler fixes and speed patches in `patches/llvm/`, the build that
  puts them into the base image's code generator and comgr
  (`docker/llvm.Dockerfile`, `scripts/build/llvm.sh`,
  `scripts/build/install-llvm.sh`), and the checks that prove they are in
  place.
- The rocSPARSE build for gfx803.
- The cache-maintenance slot of
  `patches/rocm-systems/gfx803-tc-invalidate-acquire-mem.patch` in its current
  form: the wait for earlier dispatches, the scalar-cache invalidate, the single
  ring reservation, and the HIP graph routing.
- `patches/rocm-systems/paged-host-mem-private.patch`,
  `gfx8-no-image-support.patch` and `gfx8-sdma-blit.patch`.
- `patches/miopen/bn-spatial-variant1-unaligned-hw.patch`,
  `conv-direct-fwd-grouped-oob.patch` and `winograd-f2x3-hip-gfx803.patch`.
- The SGEMM shim in `patches/rocblas/sgemm-shim/`, and
  `tools/correctness-suite/wgm_sweep.cpp`.
- The evidence that the Tensile kernels with WorkGroupMapping > 1 are right
  with the kernel-writer fix, so the image no longer builds them with
  WorkGroupMapping 1.
- `PYTORCH_ROCM_ARCH` in the final image.

## License

The [MIT License](LICENSE) applies to the files that I (Schaka) and other
contributors wrote for this repo, such as the Dockerfiles, build scripts, CI
workflows, tools and docs. By contributing to this repo, you agree to license
your contribution under the MIT License, unless it falls under another project's
license as described below.

It does not replace or change the license of any existing project that this repo
adopts, includes or patches. That material keeps its original license and
copyright notices:

- `vllm/` and `rocm7.14/vllm/` are forks of
  [vLLM](https://github.com/vllm-project/vllm) and stay under the Apache License
  2.0, including the gfx803 changes in them. See `vllm/LICENSE` and
  `rocm7.14/vllm/LICENSE`.
- Third-party code inside those forks keeps its own license, for example
  `vllm/vllm/third_party/flash_linear_attention/LICENSE`.
- Patches modify other projects, such as the ROCm components, PyTorch, Triton,
  ONNX Runtime, llama.cpp and the Linux kernel. Upstream code in a patch, and the
  patched result, stay under the license of the project being patched.
- Code copied from an upstream project, and binaries built from upstream sources
  (`*.hsaco`, `libhsa-runtime64.so*`), stay under that project's license.
- Work taken from spy1134's rocm-gfx803 (see "Work taken from other projects")
  is under the MIT License with spy1134's copyright notice. `NOTICE` gives the
  notice and lists the files.
- The container images built from this repo contain many other projects, each
  under its own license.

Where a file or directory carries its own license notice, that notice applies to
it instead of the MIT License.
