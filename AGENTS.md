# Agent instructions for rocm-gfx803

Read `README.md` first. It gives the layout and the status of each line. This
file gives the process rules and the judgment calls. You cannot get either one
from the code or from a patch header alone.

## Standing philosophy

### Build locally. Never push.

All work in this repo builds locally. You build on the host or on the box at
192.168.1.214. Do not trigger remote CI. Do not push. Do not commit. Do these
only when the user asks for that one commit or push. Committing and pushing are
the user's jobs. A remote workflow builds whatever the remote branch holds at
that moment, so a push is a prerequisite for it anyway. The rule is
shorter than that: do not. Build locally, test locally, and give the user the
diff or the local build. Then they decide. This rule also covers
`gh workflow run`. Starting a remote run without being asked is the same
violation as a push.

On the one commit the user does ask for, write it as a human alone wrote it.
Never add a `Co-Authored-By: Claude ...` trailer or any other AI-attribution
line, in this repo or any other.

### Every local build sets TENSOR_TOPK_OPT_LEVEL=-O0.

Export `TENSOR_TOPK_OPT_LEVEL=-O0` before every local `docker buildx bake` that
builds the `pytorch` target. That includes a bake of `final`, `vllm`,
`torchvision` or `torchaudio`, because each of them pulls `pytorch` in.
`docker-bake.hcl` defaults the value to `-O3`. ROCm 10.1's clang 24 does not
finish the gfx803 device code of the one file `TensorTopK.hip` at -O1 or higher.
Its SelectionDAG instruction selection grows by about 20 MB/s with no end, and a
96 GB host ran out of memory on it. The same file at -O1 compiles in minutes for
gfx900 and with ROCm 10.0's clang 23, so the cause is a gfx803-only fault in
the 10.1 compiler, not the build setup. `scripts/build/pytorch.sh` has the
measurements. The level reaches only that one file, through the compiler wrapper
in that script. Before you wait on a build, make sure that its log says
`TensorTopK at -O0`.

### Fix at the source. Do not use workarounds.

Fix a gfx803 bug where the bug lives. That can be the broken Tensile logic, the
broken MIOpen solver, or the broken MIGraphX pass. Do not hide it with a retry
loop. Do not hide it with a narrower input-shape rule that avoids the trigger.
Do not hide it with a fallback to a slower path that you picked because you were
afraid, without proof that the fast path is broken. Do not hide it with a
try/catch that swallows the failure. Some bugs have no source fix. The code is
upstream and you do not control it, or the hardware cannot do it. Say that in
plain words and stop. Do not ship a workaround that looks like a fix.
The WorkGroupMapping fix in `tensile-gfx803-fp16-nond16.patch` is the model.
It found the exact register clash in Tensile's kernel writer and fixed the
writer. It did not avoid the kernels or the shapes that show the bug.

### Correctness costs speed sometimes. That is fine, to a point.

A correctness fix that costs 5 to 10 percent of throughput is an acceptable and
expected trade. Do not negotiate around it. Beyond that, say so and ask. Do not
accept a large regression in silence, and do not pick a workaround in silence to
avoid one. Never trade correctness for speed without saying it out loud first.

### Comments say WHY. They never say WHAT.

Write code that is clear enough to read on its own. A comment that repeats what
the next three lines do is dead weight, and it becomes wrong the first time the
code changes. Write a comment only for a reason you cannot see in the code: why
this bound, why this order, why a thing that looks like a workaround is actually
correct here, and what broke the last time someone tried the obvious approach.
The patch headers in this repo are the model. Each one states WHY (how the bug
was found and what it looks like) before WHAT (the diff itself).

### A comment is not commit history.

Do not write "changed X to Y", "added this for the Z fix", or "removed unused
W". `git log` and `git blame` do that job, and such a comment becomes wrong as
soon as a later edit lands. A comment must make sense to a reader who has no
idea what the last edit was.

### Never write a comment about something that is absent.

Do not explain that something *is not* there, *used to be* there, or *is not
done*. Examples of bad comments: "no libomp-dev here", "removed the X
workaround", "we do not do Y anymore". A reader sees only the code that exists.
A reader cannot test a note about code that does not exist, so it is dead weight
forever. A dropped line needs no comment, because its absence is visible. Write
a comment only to justify something that is present.

### A comment does not describe the whole system.

Some comments need to explain how one file relates to three others, why a
Dockerfile stage exists in the larger pipeline, or how a patch fits the
gfx803-versus-mainline story. That text belongs in `README.md` or in a patch
header. It does not belong in an inline code comment. A code comment explains
the code next to it. If you want to write three paragraphs above a function
about how the pipeline works, that is a docs change, not a comment.

### Docs and patch headers describe the bug and the fix, never the debugging session.

A patch header, a `README.md` section, or any other doc does one job. It
tells a reader with no memory of the work why the code exists and what the
fix does. State plainly what breaks without the patch. For example, without
this patch the driver never frees VRAM until the process exits. When
reproducing the bug helps verify the fix, include the steps to reproduce it.

A doc never logs the investigation. Do not write "initially this looked
like X" or "CORRECTION: testing this against Y showed Z" or a dated "later
that day we found...". Do not frame the explanation around one person's bug
report, such as "a ComfyUI user reported" or "issue #2's second comment
attached this repro". A report only triggered the work, not what the fix
targets. Describe the bug and the fix on their own terms, as if you found
the bug yourself with no report at all. A report's URL can appear as a
citation, never as the spine of the explanation.

When a doc turns out wrong or incomplete, rewrite it in place instead of
appending a correction. Replace the wrong text so the doc reads as one
coherent, current explanation. Never leave the old account standing next to
the new one for a reader to reconcile. `git log` and `git blame` already
hold every past version. That history is what makes overwriting the doc's
own text safe.

### A doc aimed at a person never points at an agent-only file.

`README.md`, a `BUILD.md`, a `NOTES.md`, a patch header, a tool's docstring, and
any message a tool prints are all written for a person. Never cite `AGENTS.md`,
`CLAUDE.md`, a skill file, or any other file whose only reader is an agent: a
person following this repo has no reason to open one, and sending them there
hands them instructions that were never meant for them. If a rule that lives in
an agent file is what makes a human-facing doc correct, restate the rule in that
doc, in its own words. The same goes for a `::error::` line or a warning a script
prints at build time: state the reason itself, never a pointer at a file the
reader may not have.

## Why this repo exists, and what that means for your work

AMD dropped support for gfx803 (Polaris) in ROCm 6.0. Every fix here is local.
Nothing goes upstream to AMD, and a ROCm version bump fixes nothing unless you
go and look. Two results follow.

1. Assume nothing is fixed until you read the pinned source. A patch header
   that says "confirmed broken as of ROCm X" is one moment in time, not a
   permanent fact. Before you re-diff a patch or investigate again, grep the
   pinned commit for the target function or struct and read what is there now.
   This repo's history has both outcomes. Some patches were already obsolete,
   because the fix landed upstream on its own. In others the target code was
   replaced by something new whose behavior on the same bug class is unknown
   and unverified. That case is not fixed and not proven broken. It is unknown
   until you read the pinned source.
2. A patch that applies cleanly proves nothing about correctness. The common
   bug class on this hardware is a silent wrong answer. `rocblas_status_success`
   returns with bad numbers, or a kernel dispatches fine and returns garbage.
   Re-diffing a patch so it compiles again is necessary and not enough. The
   patch header gives the repro for its own fix. When the repro did not run on
   the card, tell the user so in your report, in plain words.

### Docs carry no test status.

Do not write "not yet verified", "has not run on a card" or "works on 10.2 since
<date>" in `README.md`, a patch header, a comment or any other doc. Such a line is
wrong as soon as someone runs the test. A patch header states the bug, the fix and
how to test it. A measurement is different, because it stays true: keep it, and
name the card and the ROCm version that it ran on. Speed tables belong in the doc
of that component, such as `vllm/NOTES.md`, which can also say that nobody measured
a later image.

## Investigation workflow

These steps worked many times in this repo's history.

1. Trace before you patch. `MIOPEN_ENABLE_LOGGING_CMD=1 MIOPEN_LOG_LEVEL=6` and
   `MIGRAPHX_TRACE_COMPILE=1` show the solver and op graph that really ran. They
   do not show what you guess from the Dockerfile or the op name. Several
   "obvious" explanations here were wrong after a trace. One ConvTranspose
   investigation blamed a specific MIOpen solver. The trace showed a different
   code path: MIGraphX's own graph rewrite, and MIOpen was not involved.
2. Isolate before you conclude. When a bug shows through the whole stack (ORT to
   MIGraphX to MIOpen to rocBLAS), test each layer alone before you pick a
   suspect. `MIOpenDriver <op> ... -V 1` runs MIOpen's own GPU-versus-CPU
   reference comparison with no ORT or MIGraphX in the process. It cleared MIOpen
   in favor of a layer above it, and the other way around, more than once.
3. Compare against another architecture before you call a bug gfx803-specific.
   A failure that also happens on a newer arch (gfx900+ or gfx12x) with the same
   source pin is an upstream bug, and it is not gfx803's to fix here. Report it
   upstream. A failure only on gfx803 with identical source is a fair target for
   a local patch. Make this distinction before you write the patch, not after. A
   gfx803-only patch for a generic bug helps nobody else who hits the same code
   path, and that work is not this repo's job.
4. Turn patches off one at a time before you credit one. When several patches
   can explain a symptom, build one variant per disabled patch and keep
   everything else the same. History: two rocBLAS patches were each *partly*
   responsible. Removing them made the symptom much worse, which is a different
   and more useful result than "no difference" or "yes".
5. When one line works and the other does not, first ask whether the two are
   comparable. Newer ORT, ROCm, and MIGraphX add real new features (new ONNX
   opsets, new parser paths) that the older line cannot run at all. A test
   that fails on the new line and does not even load on the old one is not a
   regression. It is new and still broken. Count something as "worked there,
   broken here" only after you make sure that the older line ran the same code
   path and got it right.

## Patch conventions

- Each patch header states WHY before WHAT: how the bug was found, what it looks
  like, and the hardware measurements where they apply. If you cannot write a
  convincing WHY, your investigation is not finished.
- Two apply styles exist on purpose. Use `git apply` for a tree that is a real
  git repo, such as `rocm-systems`. Use `patch -p1` for a sparse checkout of a
  monorepo subdirectory, because `git apply --check` there reports success and
  changes nothing ("Skipped patch", exit 0) on this box's git version. Match the
  style that the other patches in that directory already use.
- Every `.sh` driver makes sure that its own apply worked. It greps for a marker
  string, and it stops with `exit 1` when the marker is absent. Do not add a driver
  that trusts only the exit code of the patch tool.
- The three lines (ROCm 10.x at the root, `rocm7.14/`, and `rocm6.4.4/`) are
  separate copies by design. Do not make one line point at another line's
  `patches/`. Each one carries its own patch set, and a shared file risks a
  half-fixed bug on one line reaching the hardware-tested state of another.
  Copy, do not link, until the planned merge in README's "Convergence" section
  actually happens. `tools/` is the one exception. It holds hardware and arch
  level tooling (host-setup, correctness-suite) rather than version-specific
  code, so it lives once at the root and every line uses it from there.

## Runner disk budget for the final stage

The `final` bake target has failed on the hosted runner's disk more than once.
Each time, this happened right after a new from-source component was wired
into it: first rocsolver, then triton. The failure looks like a caching bug at
first. `docker buildx bake --push` dies partway through `final-wheels.sh` with
`No space left on device`. `scripts/lib/bake-retry.sh`'s 429 retry loop used to
retry this failure five times anyway. That burned up to forty minutes to fail
the same way each time. `bake_push_with_retry` now recognizes this error and
stops after the first attempt.

Read the actual CI log's byte counts before you assume a cache problem. Run
`gh run view --job=<id> --log` on a `final` job. It shows every layer pull with
its size. Check `df -h / /mnt` right after the "Free disk space" step. It
shows what the runner actually had to work with.

The real cause each time was the same: `final.Dockerfile` pulls more than it
reads. A `COPY --from=<component> ...` instruction needs that component's
entire published image on disk before it can copy even one file out of it. A
component image that carries its whole build environment costs the runner
that component's full size. Examples of such an environment: a compiled ROCm
SDK copy, a git checkout with submodules, a build tree, or (for triton) a
from-source LLVM/MLIR build. This cost applies even when `final` reads only
one small directory from that image.

`docker-bake.hcl`'s `wheels_image()` and `wheels_ctx()` functions fix this for
the five components it hit: pytorch, torchvision, torchaudio, ort, and triton.
Each of these publishes a second, trimmed image. That image comes from a
`FROM scratch AS wheels` stage in the component's own Dockerfile. The stage
copies out only what `final` reads: `/wheels`, or `/onnxruntime/dist` for ort.
Bake tags this image `<image>-wheels`. It builds in the same `docker buildx
bake --push` invocation as the full image, so the shared `builder` stage does
not compile twice. See `scripts/build/...` for where each component writes
its wheel. See the `targets=` case in
`.github/workflows/build-component.yml` for which components get the extra
tag. `final`'s own contexts pull the `-wheels` tag for all five. migraphx,
rocr-clr, miopen, and rocsolver still publish only their normal image. `final`
reads a large fraction of migraphx's `/opt/rocm`. The other three already
publish an image close in size to what `final` copies out of it. rocsparse, rccl
and llvm need no second image. Nothing builds from any of them, so the one image
that each publishes comes from a `FROM scratch` stage that holds only the files
that downstream stages read.

Apply the same rule when you wire a sixth from-source component into `final`
the way triton was wired in. Before you add a `COPY --from=<new-component>` in
final.Dockerfile, check the new component's Dockerfile for a build
environment beyond what `final` actually reads: a git checkout, a compiled
toolchain, an LLVM build, or apt build tools. If you find one, give that
component the same `FROM scratch AS wheels` split and a matching
`wheels_image()`/`wheels_ctx()` pair. Do this before you wire the component
into `final`. Do not wire in the full image first and find out on a hosted
runner that it does not fit.

## Component pins: branches, not commit SHAs, and no nightlies

Every upstream component that this repo builds from source is pinned to a named
release branch. On the 10.x line the pins are variables in `docker-bake.hcl`:
`ROCM_SYSTEMS_REF`, `ROCM_LIBRARIES_REF`, `MIGRAPHX_REF` and `PYTORCH_REF`.
`docker buildx bake --print pins` lists all of them. The one `ROCM_VERSION`
variable sets the rocm-systems and rocm-libraries refs and the base image. It
also sets the release tag, the line and the `/opt/rocm/core-<major.minor>` path.
The derived values are `release/therock-<major.minor>` and similar. When AMD
cuts a `release/rocm-rel-<major.minor>` branch, `MIGRAPHX_REF` follows it. For
ROCm 10.2, AMD cut no branch and built MIGraphX from `develop`. `MIGRAPHX_REF`
is therefore the exact commit that AMD's package names. This is the
no-release-branch case at the end of this section. Do not pin a frozen commit
SHA, and do not resolve `develop` or `main` per run. The mainline repo
(`rocm-migraphx-ort-builder`) uses the same convention in its `release.yml`. The
archived `rocm7.14/` line uses `release/therock-7.14` and
`release/rocm-rel-7.14`.

This is safe only because CI here runs on manual dispatch and has no schedule.
No nightly job re-runs against a moving tip while nobody watches. A branch pin
means: build what that branch holds on the day a person runs the workflow. Two
manual runs weeks apart can land different commits, because upstream can push a
cherry-pick to the branch in between. That is expected. It is not drift to chase. If
a build starts to fail and nothing in this repo changed, compare the branch tip
with the commit that the last good build used, before you suspect a local
regression.

Two additions to that rule matter for how the build finds the tip. CI resolves
each branch to its commit once per run and passes it as a `*_SHA` build-arg, so
a moved tip changes the layer cache key instead of being reused invisibly. See
"Component images, pins and line provenance" in `README.md`. Nobody sets these
values by hand. `docker-bake.hcl` keeps the branch names as the readable pin,
and `docker buildx bake --print pins` shows them resolved.

The `llvm` target is a fixed exception. It rebuilds files inside the base
image's compiler. So `LLVM_REF`, `LLVM_BUILD_IMAGE` and the two SPIR-V refs are
the exact commits and the image digest that the base image was built from. If
the base image's clang names another commit, `docker/llvm.Dockerfile` stops.
Never point `LLVM_REF` at a branch. When `ROCM_VERSION` moves, read the new
values out of the new base image: `clang --version` names the llvm-project
commit, and `share/therock/therock_manifest.json` names the TheRock commit whose
workflows pin the build image and whose submodules pin the SPIR-V translator.

If you add a component that has no release branch, pin it to an exact commit
SHA. Say why in a comment next to it. This happens for a component
whose upstream only tags releases, or for rocBLAS and MIOpen before the
`rocm-libraries` monorepo restructure. Do not answer the question by defaulting
to `develop` or `main`.

## vLLM lives in vllm/ as a hard fork, not as patch files and not as a submodule

`vllm/` in this repo is a hard fork. It carries upstream gfx906 vLLM support,
adjusted for gfx803, and this repo's own git history tracks it directly as of
2026-08-29. It began as a separate checkout with its own `.git` and a remote
named `ai-infos/vllm-gfx906-mobydick`. That link was removed on purpose: no
`.git`, no `.gitmodules`, no gitlink, and no independent history. The decision
was discussed and explicit. The fork will never be upstreamed, so a separate
history to reconcile later has no value. Do not run `git submodule add` on it,
and do not reconnect it to that remote unless you are told to.

The fork lives on the 10.x root line. It was copied there when the 7.14 line was
archived under `rocm7.14/` on 2026-08-29. The untouched fork copy stays under
`rocm7.14/vllm/` for the record. The fork targets the 10.x stack by assumption.
Its hand-written gfx803 kernels in `vllm/vllm/gfx803_kernels/*.hip` are
version-agnostic source. They compile once with the stack's own
`hipcc --offload-arch=gfx803`, and each loader's docstring gives the exact
command. `librocblas.so` resolves through the stack's `LD_LIBRARY_PATH`, which
is `/opt/rocm/core-<major.minor>/lib`. The compiled `.so` files are built on the
box next to their loaders and are never committed, so this repo pins nothing
stack-specific.

vLLM runs on the ROCm 10.x stack because of two fixes for crashes that were in
the ROCm stack rather than in vLLM.
`patches/rocm-systems/va-reuse-defer-noremap.patch` fixes the first one. The
va-reuse-defer park branch re-mapped a buffer in `_fmm_map_to_gpu` and left a
kernel GPUVM mapping behind. libhsakmt's aperture allocator handed that range
out again, so every code-object load collided with it. The kernel load returned
EINVAL, that became `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, and the HIP launch
fallback's reinterpret_cast turned it into a SIGSEGV.
`patches/rocm-systems/d2h-null-dsthost.patch` fixes the second one. A D2H copy
into a host-accessible *device* allocation passed `readBuffer` a NULL host
destination, because `getHostMem()` is not set for memory that came from the
device. `vllm/NOTES.md` has the measured speeds.

CI builds the fork into the published image. `docker/vllm.Dockerfile` wheels it
and compiles its three gfx803 kernels, and `final.Dockerfile` installs both into
`/opt/venv` through `scripts/build/final-vllm.sh`, which also asserts the package
imports. The box-only editable install under `/data/vllm-mobydick/` is the same
source tree and stays for hardware debugging, where a container's PID namespace
gets in the way of gdb and ftrace. Both paths carry the same source, so a result
measured on one is a claim about the other only once the other has been rebuilt.

vLLM in the image runs only if triton can compile an fp16 dot on gfx803, because
the ROCm attention backend's prefill kernel is one. That is
`patches/triton/gfx803-vdot-gate.patch`. Evidence from the box-native stack is
not evidence about the image on this point: the two run different triton builds.
It is also not documented with `.patch.md` files under `patches/vllm/`.
That convention belonged to an older version of this repo that did not vendor
vLLM at all, and commit `a8485b4` ("[Build] Bring working vLLM in") removed it on
purpose. Do not bring it back. Every gfx803 finding in vLLM goes into the real
source files under `vllm/`, the same way every other fix in this repo lands in
real code rather than in a document about a hypothetical patch.

One trap: `vllm/` is nested twice. `vllm/` is the fork's own root, with its own
`AGENTS.md`, `README.md`, and `benchmarks/`. That `vllm/AGENTS.md` is upstream's
contribution policy, about pull requests to `vllm-project/vllm`. It does not
apply here, because this fork is never upstreamed. The importable package is one
level deeper, at `vllm/vllm/`. Real examples are
`vllm/vllm/model_executor/layers/...` and `vllm/vllm/v1/attention/ops/...`. A
write to `vllm/model_executor/...` lands nowhere, or in the wrong file. This is
easy to do when your shell's working directory has drifted, because the tool's
working directory persists between commands in a session. Use an absolute path
when you are unsure.

Hand-written gfx803 HIP kernel source goes in `vllm/vllm/gfx803_kernels/`
(`gfx803_gemm_lib.hip`, `gfx803_attn_split.hip`), a folder of its own, not next
to the Python loaders that `ctypes`-load the compiled output. `vllm/.gitignore`
excludes `*.hip` repo-wide with the comment "hip files generated by PyTorch".
That is true of upstream's hipify output, which is translated from `.cu` CUDA
source during the build, and it is wrong for these two files, which are
hand-written originals with no `.cu` to regenerate them from. The folder is
whitelisted back with `!/vllm/gfx803_kernels/*.hip` in `vllm/.gitignore`, rather
than force-added past the rule each time. Put any new hand-written gfx803 `.hip`
source there, and it tracks normally. The compiled `.so` must still sit next to
its Python loader, for example
`vllm/vllm/model_executor/layers/libgfx803gemm.so`, because the loader builds its
`ctypes` path from `__file__`. Only the source moved. The `hipcc -o` output path
did not move. The loader's docstring gives the exact command.

Box-only work flows back like this. Iterate on a real gfx803 vLLM fix live on the
box at 192.168.1.214 under `/data/vllm-mobydick/` (see "Hardware access" below),
test it there, then copy the changed and new files back into this local
`vllm/vllm/...` checkout, so the real diff lands here. Do not summarize it into
a separate document. The usual rule still applies: build and stage locally, and
do not commit or push unless you are told to for that specific commit.

## Hardware access

Real-hardware validation needs a real gfx803 card. You cannot emulate it, and
another GPU will not do. If you do not have one, say so. Do not report a patch as
"verified on hardware" because it only built and applied cleanly. The container needs
`--device=/dev/kfd --device=/dev/dri --group-add video` passed through. Inside
the container, `rocminfo` must list the card as a `KERNEL_DISPATCH` agent before
you trust anything else it reports.

Known traps when you add instrumentation on real hardware:

- Device-side `printf` can hang the kernel instead of only slowing it down.
- Any extra device-side write for debugging changes timing, and it can hide the
  race you are looking for.
- Always make sure that you run against the patched binary you think you are
  testing. A stale image or container is a repeated false lead here. Make sure
  of that, and not only that the patch file on disk looks right.

## What does not need the card

You can answer these without hardware. Does the Dockerfile build. Does a patch
apply against a given pin. Where does a bug live, read from the actual pinned
source, diffed across ROCm versions, or followed through the code that really
calls a compiler pass instead of the code you assume calls it. You can also set
up a cross-arch comparison test without gfx803, because that step needs a card of
some kind and not necessarily this one. Do that first, to learn whether a bug is
generic, before you spend hardware time on the gfx803 side of the comparison.
