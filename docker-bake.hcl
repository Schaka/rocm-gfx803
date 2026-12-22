# Build graph for the gfx803 ROCm 10.x pipeline. One target per component, one
# Dockerfile per target under docker/.
#
#   llvm ─ python-base ─┬─ rocr-clr ─┬─ rocblas ─┬─ rocsolver ─┐
#                       │            │           ├─ sgemm-shim ┤
#                       │            │           └─────────────┼─ migraphx ─┬─ pytorch ─┬─ torchvision ─┐
#                       │            └─ miopen ────────────────┤            │           └─ torchaudio ──┤
#                       └─ rocsparse ──────────────────────────┘            ├─ ort ──────────────────────┤
#                                                                           └─ vllm ─────────────────────┴─ final
#                                                                 triton ───────────────────────────────────┘
#
# python-base is the base image with llvm's rebuilt code generator installed,
# and every target starts from it.
#
# This file is the single source of truth for image naming, tags, cache refs and
# every version knob. The Dockerfiles declare bare ARGs and get their values from
# here. The workflows set variables and name one target, and carry no build logic
# of their own.
#
# Local use:
#   docker buildx bake                        # build the whole graph
#   docker buildx bake rocblas                # one component and its dependencies
#   docker buildx bake --print final          # resolved graph, no build
#
# CI use: set the variables below as environment variables and name one target.

# ---------------------------------------------------------------------------
# Registry and naming
# ---------------------------------------------------------------------------

variable "REGISTRY" { default = "ghcr.io" }

# Lowercased repository owner. CI passes ${GITHUB_REPOSITORY_OWNER,,}, because
# ghcr package paths are case sensitive and always lower.
variable "OWNER" { default = "schaka" }

# These package names are shared with the mainline gfx900+ repo, where gfx803 is
# just another arch tag. Downstream consumers want final; the rest is build
# plumbing.
variable "PACKAGES" {
  default = {
    rocr-clr    = "rocm-rocr-clr-builder"
    rocblas     = "rocm-rocblas-builder"
    miopen      = "rocm-miopen-builder"
    rocsolver   = "rocm-rocsolver-builder"
    rocsparse   = "rocm-rocsparse-builder"
    rccl        = "rocm-rccl-builder"
    llvm        = "rocm-llvm-builder"
    migraphx    = "rocm-migraphx-builder"
    pytorch     = "rocm-migraphx-torch-builder"
    torchvision = "rocm-torchvision-builder"
    torchaudio  = "rocm-torchaudio-builder"
    ort         = "rocm-migraphx-ort-builder"
    triton      = "rocm-triton-builder"
    vllm        = "rocm-vllm-builder"
    final       = "rocm-migraphx-ort-torch-builder"
  }
}

variable "ROCM_ARCH" { default = "gfx803" }

# Build line, one per ROCm release (rocm<major.minor>). Intermediate images are
# tagged with it rather than a bare :gfx803, and the same value is stamped into
# every image at /opt/rocm/.gfx803-line and asserted by the stage that inherits
# it. A component image built for another ROCm release then stops the build
# instead of being consumed as if it belonged to this one.
variable "LINE" { default = "rocm${rocm_release()}" }

# The final image keeps the names people pull: latest-gfx803,
# rocm<major.minor>-gfx803 and <date>-gfx803. The release already names the line,
# so it carries no LINE suffix.
variable "RELEASE_TAG" { default = "rocm${rocm_release()}" }

# YYYYMMDD, for the dated tag. Empty publishes no dated tag rather than an
# invalid ":-gfx803".
variable "DATE" { default = "" }

# A test build of a pull request. PR_NUMBER is the PR, and PR_COMPONENTS is a
# comma-separated list of the components that this run builds. Each listed
# component publishes under its normal tag plus "-pr<N>", and every target that
# consumes it pulls that tag. A component that is not listed was not rebuilt, so
# its consumers pull its normal published tag. The final image publishes only
# rocm<major.minor>-gfx803-pr<N>. None of the tags that people pull change, so a
# PR build can go to people for testing before it merges.
variable "PR_NUMBER"     { default = "" }
variable "PR_COMPONENTS" { default = "" }

# ---------------------------------------------------------------------------
# Build cache
# ---------------------------------------------------------------------------

# Exporting registry cache needs write access to the packages, which a local bake
# has no reason to have. CI sets this to true.
variable "REGISTRY_CACHE" { default = "false" }

# The component this run is actually building. Only that target exports cache. A
# dependency that bake happens to build as well must not write a cache tag under
# a package it publishes no image for.
variable "CACHE_TARGET" { default = "" }

# Force a fully fresh build. This drops cache-from as well as cache-to, so a bad
# layer already sitting under a cache ref cannot be reused. The run still
# repopulates the cache with its own result.
variable "NO_CACHE" { default = "false" }

# ---------------------------------------------------------------------------
# Component pins
#
# Branches, not commit SHAs, and no nightlies. Every upstream component is pinned
# to a named release branch, and CI resolves each branch to its commit once per
# run and passes it as <NAME>_SHA. A branch cloned inside a RUN is invisible to
# the layer cache, because the cache key is the command text, so without the
# resolved commit a build can silently reuse a layer from an older tip.
#
# Empty *_SHA means a manual build. scripts/git-pin.sh then follows the branch
# and says so on stderr.
# ---------------------------------------------------------------------------

# The one value a move to another ROCm release changes, apart from MIGRAPHX_REF
# below. The base image, the rocm-systems and rocm-libraries release branches,
# RELEASE_TAG and the versioned /opt/rocm/core-* directory all derive from it,
# so they cannot drift apart.
variable "ROCM_VERSION" { default = "10.2.0" }

# "10.2" out of "10.2.0": AMD names release branches and /opt/rocm/core-* after
# major.minor only.
function "rocm_release" {
  params = []
  result = join(".", slice(split(".", ROCM_VERSION), 0, 2))
}

variable "BASE_IMAGE" { default = "rocm/dev-ubuntu-26.04:${ROCM_VERSION}-full" }

# rocm-libraries and rocm-systems stopped cutting per-component rocm-rel-X.Y
# branches after 7.2. TheRock's release/therock-X.Y is the release line both
# repos track.
variable "ROCM_SYSTEMS_REF"   { default = "release/therock-${rocm_release()}" }
variable "ROCM_LIBRARIES_REF" { default = "release/therock-${rocm_release()}" }
variable "ROCM_SYSTEMS_SHA"   { default = "" }
variable "ROCM_LIBRARIES_SHA" { default = "" }

# An exact commit, not a branch: AMD built ROCm 10.2's MIGraphX 2.19.0 from
# develop and cut no release/rocm-rel-10.2 branch and no rocm-10.2 tag. This is
# "Bump ROCm version to 2.19.0 for ROCm 10.2 (#5508)", the commit that the
# version.h of AMD's amdrocm10-migraphx 2.19.0 package names. When AMD cuts the
# branch, go back to "release/rocm-rel-${rocm_release()}".
variable "MIGRAPHX_REF" { default = "92f34981c5fdf2bb6ced168404193b216aab8afe" }
variable "MIGRAPHX_SHA" { default = "" }

# release/2.15 is the newest release branch ROCm/pytorch has, and its CI
# preview job builds against ROCm 10.2. torchvision 0.29 is the release that
# builds against torch 2.15. ROCm/audio's release/2.11.1 is upstream
# torchaudio's release for the torch 2.15 train, plus ROCm build support.
variable "PYTORCH_REF"     { default = "release/2.15" }
variable "TORCHVISION_REF" { default = "release/0.29" }
variable "TORCHAUDIO_REF"  { default = "release/2.11.1" }
variable "PYTORCH_SHA"     { default = "" }
variable "TORCHVISION_SHA" { default = "" }
variable "TORCHAUDIO_SHA"  { default = "" }

# ROCm's fork, because github.com/microsoft/onnxruntime does not exist any
# more (HTTP 404, also over git). The fork's rel-1.31.1 branch is exactly
# upstream v1.31.1, and none of the fork's branches or tags carries v1.29.0.
variable "ORT_REF" { default = "rel-1.31.1" }
variable "ORT_SHA" { default = "" }

# Pinned to an exact commit, not a branch: triton has no release branch that
# tracks a given PyTorch version, and PyTorch itself pins triton to one exact
# commit per release for the same reason rocBLAS and MIOpen were pinned to a
# commit before the rocm-libraries monorepo restructure -- inductor's compiled
# extension API has to match exactly, not "close enough". This value is
# ROCm/pytorch release/2.15's own triton pin
# (.ci/docker/ci_commit_pins/triton.txt); bump it only together with
# PYTORCH_REF, to whatever that file names for the new ref.
variable "TRITON_REF" { default = "0a6e13e6e31f18fa75a17ac72dee0dd1bcb507b8" }

# The llvm-project commit that the base image's clang was built from, and never
# a branch: the llvm target rebuilds files inside the base image's compiler, so
# the source has to be the one the stock tools that load them came from.
# docker/llvm.Dockerfile stops the build when the base image's clang reports
# another commit. A move to another ROCm release changes this together with
# ROCM_VERSION, to the commit that the new base image's `clang --version` names.
variable "LLVM_REF" { default = "bdc35841c97ff51400273b91d7bc05c96e19c2d9" }

# TheRock's build image, by the digest that TheRock's own workflows pin at the
# TheRock commit the base image names (share/therock/therock_manifest.json,
# "the_rock_commit"). libLLVM.so has to be built with the toolchain that built
# the stock tools which load it. scripts/build/llvm.sh says why.
variable "LLVM_BUILD_IMAGE" {
  default = "ghcr.io/rocm/therock_build_manylinux_x86_64@sha256:cf4f6d9909056906e4a1c0bc4c245658a0af4c6a6174082a86adfa2d518b7aeb"
}

# The SPIR-V translator that the stock libamd_comgr links: the commit of
# TheRock's compiler/spirv-llvm-translator submodule at that TheRock commit, and
# the SPIRV-Headers commit that the translator's spirv-headers-tag.conf names.
# Exact commits, because the rebuilt comgr has to match the stock one, and
# neither repo has a branch that follows a ROCm release.
variable "SPIRV_TRANSLATOR_REF" { default = "24a9abfe0af17e3d2a0b37abfc3d21bf56a3ac2d" }
variable "SPIRV_HEADERS_REF"    { default = "575b6512579ebde466ed3dfc04e413439d14d95d" }

# "auto" sizes the compile job count from MemAvailable. See
# scripts/lib/build-jobs.sh.
variable "BUILD_PARALLEL_LEVEL" { default = "auto" }

# The optimization level for TensorTopK.hip alone. See scripts/build/pytorch.sh
# for why gfx803 cannot compile that file at -O1 or higher on ROCm 10.1. CI and
# every local build pass -O0. Left at -O3 here because it stays a real
# performance tradeoff to opt into, not a fact about the file.
variable "TENSOR_TOPK_OPT_LEVEL" { default = "-O3" }

# Recorded inside every image at /opt/rocm/.gfx803-line and in its labels, so
# "which commits am I running?" is answerable from inside a container.
variable "GFX803_SOURCE_REV" { default = "unrecorded" }
variable "GFX803_PINS"       { default = "unrecorded" }

# ---------------------------------------------------------------------------
# Component wiring
#
# Each of these decides where a target gets a dependency from: the in-tree target,
# built in the same run, or the already published component image. CI sets the
# ones whose component ran as its own job, so nothing gets recompiled. A local
# build leaves them all false and builds the whole graph in one shot.
# ---------------------------------------------------------------------------

variable "WITH_LLVM_IMAGE"        { default = "false" }
variable "WITH_ROCR_CLR_IMAGE"    { default = "false" }
variable "WITH_ROCBLAS_IMAGE"     { default = "false" }
variable "WITH_MIOPEN_IMAGE"      { default = "false" }
variable "WITH_ROCSOLVER_IMAGE"   { default = "false" }
variable "WITH_ROCSPARSE_IMAGE"   { default = "false" }
variable "WITH_RCCL_IMAGE"        { default = "false" }
variable "WITH_MIGRAPHX_IMAGE"    { default = "false" }
variable "WITH_PYTORCH_IMAGE"     { default = "false" }
variable "WITH_TORCHVISION_IMAGE" { default = "false" }
variable "WITH_TORCHAUDIO_IMAGE"  { default = "false" }
variable "WITH_ORT_IMAGE"         { default = "false" }
variable "WITH_TRITON_IMAGE"      { default = "false" }
variable "WITH_VLLM_IMAGE"        { default = "false" }

# ---------------------------------------------------------------------------
# Derived values
# ---------------------------------------------------------------------------

function "pkg" {
  params = [component]
  result = "${REGISTRY}/${OWNER}/${PACKAGES[component]}"
}

function "pr_suffix" {
  params = [component]
  # This branch compiles nothing. It assembles the images that the test builds of
  # PR 17 and PR 18 published, so each component names the PR that built it.
  result = contains(["pytorch", "torchvision", "torchaudio", "vllm"], component) ? "-pr17" : component == "rccl" ? "-pr18" : ""
}

function "image" {
  params = [component]
  result = "${pkg(component)}:${ROCM_ARCH}-${LINE}${pr_suffix(component)}"
}

function "cache_ref" {
  params = [component]
  result = "${pkg(component)}:cache-${ROCM_ARCH}-${LINE}"
}

# A PR build reads the main cache and writes its own, so that its layers never
# replace the cache that the next main build reads.
function "pr_cache_ref" {
  params = [component]
  result = "${cache_ref(component)}-pr${PR_NUMBER}"
}

# pytorch, torchvision, torchaudio, ort, triton and vllm each carry a full build
# environment (a compiled ROCm SDK copy, a git checkout, a build tree, an LLVM
# build for triton) that final never reads -- it takes only the wheel(s) each one
# produces. Publishing that wheel alone under its own tag, from a `FROM scratch`
# stage named "wheels" in that component's own Dockerfile, is what final actually
# pulls; the plain image(component) tag above still publishes the full stage,
# because torchvision and torchaudio build against pytorch's full one. This is
# the fix for final running the runner disk out of space every time a new
# from-source component is wired into it: a COPY --from=<component> needs that
# component's whole published image on disk before it can copy one file out of
# it, so what final pulls has to be the wheel-only image.
function "wheels_image" {
  params = [component]
  result = "${pkg(component)}:${ROCM_ARCH}-${LINE}${pr_suffix(component)}-wheels"
}

function "cache_from" {
  params = [component]
  result = REGISTRY_CACHE == "true" && NO_CACHE != "true" ? concat(
    ["type=registry,ref=${cache_ref(component)}"],
    PR_NUMBER != "" ? ["type=registry,ref=${pr_cache_ref(component)}"] : [],
  ) : []
}

# mode=max for the intermediates, because the next component's job imports them.
function "cache_to" {
  params = [component]
  result = REGISTRY_CACHE == "true" && CACHE_TARGET == component ? [
    "type=registry,ref=${PR_NUMBER != "" ? pr_cache_ref(component) : cache_ref(component)},mode=max"
  ] : []
}

# "target:<name>" builds the component here. "docker-image://<ref>" pulls the
# published one and drops that target out of the graph entirely. Buildx resolves
# the tag to its current digest on every build, so a republished component is
# picked up rather than served from an older cached layer.
function "ctx" {
  params = [component, use_image]
  result = use_image == "true" ? "docker-image://${image(component)}" : "target:${component}"
}

# Same as ctx(), but resolves to the trimmed "<component>-wheels" bake target /
# wheels_image() tag instead of the full one. Used only by final's own contexts
# for the six components that have a "wheels" stage.
function "wheels_ctx" {
  params = [component, use_image]
  result = use_image == "true" ? "docker-image://${wheels_image(component)}" : "target:${component}-wheels"
}

# /opt/rocm/lib resolves into /opt/rocm/core-<major.minor>/lib through
# /etc/alternatives. A COPY with a wildcard source cannot follow that symlink,
# so migraphx and final copy their libraries through this directory instead.
function "rocm_core" {
  params = []
  result = "core-${rocm_release()}"
}

function "labels" {
  params = [component]
  result = {
    "io.rocm.gfx803.line"       = LINE
    "io.rocm.gfx803.stage"      = component
    "io.rocm.gfx803.source-rev" = GFX803_SOURCE_REV
    "io.rocm.gfx803.pins"       = GFX803_PINS
  }
}

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

group "default" {
  targets = ["final"]
}

# Never built. It exists so that `docker buildx bake --print pins` lists every
# version pin in one place, whatever components a given run happens to build.
# scripts/ci/resolve-pins.sh reads it to turn each branch into a commit.
target "pins" {
  dockerfile-inline = "FROM scratch"
  args = {
    BASE_IMAGE           = BASE_IMAGE
    ROCM_SYSTEMS_REF     = ROCM_SYSTEMS_REF
    ROCM_LIBRARIES_REF   = ROCM_LIBRARIES_REF
    MIGRAPHX_REF         = MIGRAPHX_REF
    PYTORCH_REF          = PYTORCH_REF
    TORCHVISION_REF      = TORCHVISION_REF
    TORCHAUDIO_REF       = TORCHAUDIO_REF
    ORT_REF              = ORT_REF
    TRITON_REF           = TRITON_REF
    LLVM_REF             = LLVM_REF
    LLVM_BUILD_IMAGE     = LLVM_BUILD_IMAGE
    SPIRV_TRANSLATOR_REF = SPIRV_TRANSLATOR_REF
    SPIRV_HEADERS_REF    = SPIRV_HEADERS_REF
  }
}

# Args are deliberately not set here. Buildx warns about a build-arg that no ARG
# in the Dockerfile consumes, so each target passes exactly what its own
# Dockerfile declares. That list doubles as a summary of what the stage depends
# on.
target "_common" {
  context  = "."
  attest   = ["type=provenance,disabled=true"]
  no-cache = NO_CACHE == "true"
}

# Every component stamps its line marker, so every component takes these three.
target "_stamped" {
  inherits = ["_common"]
  args = {
    GFX803_LINE       = LINE
    GFX803_SOURCE_REV = GFX803_SOURCE_REV
    GFX803_PINS       = GFX803_PINS
  }
}

# The image it publishes holds only the rebuilt files, never a /opt/rocm tree,
# so it inherits _common and stamps no line marker. python-base refuses files
# that were not built for its base image.
target "llvm" {
  inherits   = ["_common"]
  dockerfile = "docker/llvm.Dockerfile"
  args = {
    BASE_IMAGE           = BASE_IMAGE
    LLVM_BUILD_IMAGE     = LLVM_BUILD_IMAGE
    ROCM_CORE            = rocm_core()
    LLVM_REF             = LLVM_REF
    SPIRV_TRANSLATOR_REF = SPIRV_TRANSLATOR_REF
    SPIRV_HEADERS_REF    = SPIRV_HEADERS_REF
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("llvm")
  tags       = [image("llvm")]
  cache-from = cache_from("llvm")
  cache-to   = cache_to("llvm")
}

# No registry cache: cheap layers on top of BASE_IMAGE and the llvm image, and
# its own cache ref would mean a package tag whose contents depend on which
# BASE_IMAGE was passed.
target "python-base" {
  inherits   = ["_common"]
  dockerfile = "docker/python-base.Dockerfile"
  contexts   = { llvm = ctx("llvm", WITH_LLVM_IMAGE) }
  args = {
    BASE_IMAGE = BASE_IMAGE
  }
}

target "rocr-clr" {
  inherits   = ["_stamped"]
  dockerfile = "docker/rocr-clr.Dockerfile"
  contexts   = { python-base = "target:python-base" }
  args = {
    ROCM_SYSTEMS_REF     = ROCM_SYSTEMS_REF
    ROCM_SYSTEMS_SHA     = ROCM_SYSTEMS_SHA
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("rocr-clr")
  tags       = [image("rocr-clr")]
  cache-from = cache_from("rocr-clr")
  cache-to   = cache_to("rocr-clr")
}

target "rocblas" {
  inherits   = ["_stamped"]
  dockerfile = "docker/rocblas.Dockerfile"
  contexts = {
    python-base = "target:python-base"
    rocr-clr    = ctx("rocr-clr", WITH_ROCR_CLR_IMAGE)
  }
  args = {
    ROCM_LIBRARIES_REF   = ROCM_LIBRARIES_REF
    ROCM_LIBRARIES_SHA   = ROCM_LIBRARIES_SHA
    ROCM_ARCH            = ROCM_ARCH
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("rocblas")
  tags       = [image("rocblas")]
  cache-from = cache_from("rocblas")
  cache-to   = cache_to("rocblas")
}

target "miopen" {
  inherits   = ["_stamped"]
  dockerfile = "docker/miopen.Dockerfile"
  contexts = {
    python-base = "target:python-base"
    rocr-clr    = ctx("rocr-clr", WITH_ROCR_CLR_IMAGE)
  }
  args = {
    ROCM_LIBRARIES_REF   = ROCM_LIBRARIES_REF
    ROCM_LIBRARIES_SHA   = ROCM_LIBRARIES_SHA
    ROCM_ARCH            = ROCM_ARCH
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("miopen")
  tags       = [image("miopen")]
  cache-from = cache_from("miopen")
  cache-to   = cache_to("miopen")
}

target "rocsolver" {
  inherits   = ["_stamped"]
  dockerfile = "docker/rocsolver.Dockerfile"
  contexts = {
    python-base = "target:python-base"
    rocblas     = ctx("rocblas", WITH_ROCBLAS_IMAGE)
  }
  args = {
    ROCM_LIBRARIES_REF   = ROCM_LIBRARIES_REF
    ROCM_LIBRARIES_SHA   = ROCM_LIBRARIES_SHA
    ROCM_ARCH            = ROCM_ARCH
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("rocsolver")
  tags       = [image("rocsolver")]
  cache-from = cache_from("rocsolver")
  cache-to   = cache_to("rocsolver")
}

# The image it publishes holds only the library and the line marker. See
# docker/rocsparse.Dockerfile.
target "rocsparse" {
  inherits   = ["_stamped"]
  dockerfile = "docker/rocsparse.Dockerfile"
  contexts   = { python-base = "target:python-base" }
  args = {
    ROCM_CORE            = rocm_core()
    ROCM_LIBRARIES_REF   = ROCM_LIBRARIES_REF
    ROCM_LIBRARIES_SHA   = ROCM_LIBRARIES_SHA
    ROCM_ARCH            = ROCM_ARCH
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("rocsparse")
  tags       = [image("rocsparse")]
  cache-from = cache_from("rocsparse")
  cache-to   = cache_to("rocsparse")
}

# The image it publishes holds only the library and the line marker. See
# docker/rccl.Dockerfile.
target "rccl" {
  inherits   = ["_stamped"]
  dockerfile = "docker/rccl.Dockerfile"
  contexts   = { python-base = "target:python-base" }
  args = {
    ROCM_CORE            = rocm_core()
    ROCM_SYSTEMS_REF     = ROCM_SYSTEMS_REF
    ROCM_SYSTEMS_SHA     = ROCM_SYSTEMS_SHA
    ROCM_ARCH            = ROCM_ARCH
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("rccl")
  tags       = [image("rccl")]
  cache-from = cache_from("rccl")
  cache-to   = cache_to("rccl")
}

# Never published and never cached: one hipcc call that final always runs against
# the tree it was built from.
target "sgemm-shim" {
  inherits   = ["_common"]
  dockerfile = "docker/sgemm-shim.Dockerfile"
  contexts   = { rocblas = ctx("rocblas", WITH_ROCBLAS_IMAGE) }
  args = {
    ROCM_ARCH = ROCM_ARCH
  }
}

target "migraphx" {
  inherits   = ["_stamped"]
  dockerfile = "docker/migraphx.Dockerfile"
  contexts = {
    python-base = "target:python-base"
    rocblas     = ctx("rocblas", WITH_ROCBLAS_IMAGE)
    miopen      = ctx("miopen", WITH_MIOPEN_IMAGE)
    rocsolver   = ctx("rocsolver", WITH_ROCSOLVER_IMAGE)
    rocsparse   = ctx("rocsparse", WITH_ROCSPARSE_IMAGE)
  }
  args = {
    ROCM_ARCH            = ROCM_ARCH
    ROCM_CORE            = rocm_core()
    MIGRAPHX_REF         = MIGRAPHX_REF
    MIGRAPHX_SHA         = MIGRAPHX_SHA
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("migraphx")
  tags       = [image("migraphx")]
  cache-from = cache_from("migraphx")
  cache-to   = cache_to("migraphx")
}

target "pytorch" {
  inherits   = ["_stamped"]
  dockerfile = "docker/pytorch.Dockerfile"
  target     = "builder"
  contexts = {
    python-base = "target:python-base"
    migraphx    = ctx("migraphx", WITH_MIGRAPHX_IMAGE)
  }
  args = {
    ROCM_ARCH              = ROCM_ARCH
    PYTORCH_REF            = PYTORCH_REF
    PYTORCH_SHA            = PYTORCH_SHA
    BUILD_PARALLEL_LEVEL   = BUILD_PARALLEL_LEVEL
    TENSOR_TOPK_OPT_LEVEL  = TENSOR_TOPK_OPT_LEVEL
  }
  labels     = labels("pytorch")
  tags       = [image("pytorch")]
  cache-from = cache_from("pytorch")
  cache-to   = cache_to("pytorch")
}

# The trimmed wheel-only companion. See the wheels_image() comment above.
target "pytorch-wheels" {
  inherits   = ["pytorch"]
  target     = "wheels"
  tags       = [wheels_image("pytorch")]
  cache-from = []
  cache-to   = []
}

target "torchvision" {
  inherits   = ["_stamped"]
  dockerfile = "docker/torchvision.Dockerfile"
  target     = "builder"
  contexts   = { pytorch = ctx("pytorch", WITH_PYTORCH_IMAGE) }
  args = {
    ROCM_ARCH       = ROCM_ARCH
    TORCHVISION_REF = TORCHVISION_REF
    TORCHVISION_SHA = TORCHVISION_SHA
  }
  labels     = labels("torchvision")
  tags       = [image("torchvision")]
  cache-from = cache_from("torchvision")
  cache-to   = cache_to("torchvision")
}

# The trimmed wheel-only companion. See the wheels_image() comment above.
target "torchvision-wheels" {
  inherits   = ["torchvision"]
  target     = "wheels"
  tags       = [wheels_image("torchvision")]
  cache-from = []
  cache-to   = []
}

target "torchaudio" {
  inherits   = ["_stamped"]
  dockerfile = "docker/torchaudio.Dockerfile"
  target     = "builder"
  contexts   = { pytorch = ctx("pytorch", WITH_PYTORCH_IMAGE) }
  args = {
    ROCM_ARCH      = ROCM_ARCH
    TORCHAUDIO_REF = TORCHAUDIO_REF
    TORCHAUDIO_SHA = TORCHAUDIO_SHA
  }
  labels     = labels("torchaudio")
  tags       = [image("torchaudio")]
  cache-from = cache_from("torchaudio")
  cache-to   = cache_to("torchaudio")
}

# The trimmed wheel-only companion. See the wheels_image() comment above.
target "torchaudio-wheels" {
  inherits   = ["torchaudio"]
  target     = "wheels"
  tags       = [wheels_image("torchaudio")]
  cache-from = []
  cache-to   = []
}

target "ort" {
  inherits   = ["_stamped"]
  dockerfile = "docker/ort.Dockerfile"
  target     = "builder"
  contexts = {
    python-base = "target:python-base"
    migraphx    = ctx("migraphx", WITH_MIGRAPHX_IMAGE)
  }
  args = {
    ROCM_ARCH   = ROCM_ARCH
    ORT_REF     = ORT_REF
    ORT_SHA     = ORT_SHA
  }
  labels     = labels("ort")
  tags       = [image("ort")]
  cache-from = cache_from("ort")
  cache-to   = cache_to("ort")
}

# The trimmed wheel-only companion. See the wheels_image() comment above.
target "ort-wheels" {
  inherits   = ["ort"]
  target     = "wheels"
  tags       = [wheels_image("ort")]
  cache-from = []
  cache-to   = []
}

# Independent of every other target: it links no ROCm library at build time, so
# it takes only python-base, not rocblas/miopen/migraphx. The wheel it produces
# resolves libamdhip64 and libhsa-runtime64 by dlopen at runtime, against
# whatever the final image provides.
#
# Inherits _common, not _stamped: it carries no /opt/rocm tree forward (see
# docker/triton.Dockerfile), so it declares none of _stamped's three ARGs, and
# passing them anyway would be exactly the unconsumed-build-arg noise the
# _common comment above warns about. labels() still applies directly, since
# image labels are a bake-level annotation, not a Dockerfile ARG.
target "triton" {
  inherits   = ["_common"]
  dockerfile = "docker/triton.Dockerfile"
  target     = "builder"
  contexts   = { python-base = "target:python-base" }
  args = {
    TRITON_REF           = TRITON_REF
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("triton")
  tags       = [image("triton")]
  cache-from = cache_from("triton")
  cache-to   = cache_to("triton")
}

# The trimmed wheel-only companion. See the wheels_image() comment above.
target "triton-wheels" {
  inherits   = ["triton"]
  target     = "wheels"
  tags       = [wheels_image("triton")]
  cache-from = []
  cache-to   = []
}

# The gfx803 vLLM fork lives in-tree at vllm/ (this repo tracks the tree
# directly, with no submodule and no separate history), so this target takes no
# *_REF pin and clones nothing:
# the build context already is the pinned source.
#
# Independent of the rocBLAS/MIOpen/rocSOLVER/MIGraphX chain, the same way
# triton is: vllm/CMakeLists.txt links only libamdhip64 at build time (see the
# comment on that COPY in docker/vllm.Dockerfile), so this target needs
# python-base's ROCm for hipcc and the HIP headers, not migraphx's patched
# tree. It does need pytorch's wheel, because vllm/setup.py imports
# torch and compiles its extension against it.
target "vllm" {
  inherits   = ["_common"]
  dockerfile = "docker/vllm.Dockerfile"
  target     = "builder"
  contexts = {
    python-base = "target:python-base"
    pytorch     = wheels_ctx("pytorch", WITH_PYTORCH_IMAGE)
  }
  args = {
    ROCM_ARCH            = ROCM_ARCH
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
  }
  labels     = labels("vllm")
  tags       = [image("vllm")]
  cache-from = cache_from("vllm")
  cache-to   = cache_to("vllm")
}

# The trimmed wheel-only companion. See the wheels_image() comment above.
target "vllm-wheels" {
  inherits   = ["vllm"]
  target     = "wheels"
  tags       = [wheels_image("vllm")]
  cache-from = []
  cache-to   = []
}

# No cache in either direction. Nothing builds from the final image, so its cache
# has no consumer, and every expensive component arrives prebuilt. Exporting
# anyway costs a second compressed copy of every layer, written to the same
# nearly full runner disk this job has run out of before.
target "final" {
  inherits   = ["_stamped"]
  dockerfile = "docker/final.Dockerfile"
  contexts = {
    python-base = "target:python-base"
    rocr-clr    = ctx("rocr-clr", WITH_ROCR_CLR_IMAGE)
    miopen      = ctx("miopen", WITH_MIOPEN_IMAGE)
    rocsolver   = ctx("rocsolver", WITH_ROCSOLVER_IMAGE)
    rocsparse   = ctx("rocsparse", WITH_ROCSPARSE_IMAGE)
    rccl        = ctx("rccl", WITH_RCCL_IMAGE)
    sgemm-shim  = "target:sgemm-shim"
    migraphx    = ctx("migraphx", WITH_MIGRAPHX_IMAGE)
    # These six take the trimmed "-wheels" companion, not the full build image:
    # final reads only /wheels (/onnxruntime/dist for ort) from each of them, and
    # the full images carry a compiled ROCm SDK copy, a git checkout, a build
    # tree, or (triton) a from-source LLVM/MLIR build that final has no use for.
    # See the wheels_image() comment in this file's derived-values section.
    pytorch     = wheels_ctx("pytorch", WITH_PYTORCH_IMAGE)
    torchvision = wheels_ctx("torchvision", WITH_TORCHVISION_IMAGE)
    torchaudio  = wheels_ctx("torchaudio", WITH_TORCHAUDIO_IMAGE)
    ort         = wheels_ctx("ort", WITH_ORT_IMAGE)
    triton      = wheels_ctx("triton", WITH_TRITON_IMAGE)
    vllm        = wheels_ctx("vllm", WITH_VLLM_IMAGE)
  }
  args = {
    ROCM_ARCH = ROCM_ARCH
    ROCM_CORE = rocm_core()
  }
  labels = labels("final")
  tags = PR_NUMBER != "" ? ["${pkg("final")}:${RELEASE_TAG}-${ROCM_ARCH}-pr${PR_NUMBER}"] : concat(
    [
      "${pkg("final")}:latest-${ROCM_ARCH}",
      "${pkg("final")}:${RELEASE_TAG}-${ROCM_ARCH}",
    ],
    DATE != "" ? ["${pkg("final")}:${DATE}-${ROCM_ARCH}"] : [],
  )
}
