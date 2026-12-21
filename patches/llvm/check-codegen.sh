#!/bin/sh
# Compile one LLVM IR probe per code generation patch in this directory for
# gfx803, and check the instructions that each patch is about. Needs no GPU.
#
#   fixed: every probe must show the patched code (exit 1 otherwise)
#   stock: every probe must show the bug. This proves that a probe still reaches
#          the code it tests, so that a pass in "fixed" mode means something.
#
# The probes and the patterns follow the patch headers. They come from
# https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Usage: check-codegen.sh <clang> fixed|stock
set -eu

CLANG="${1:?clang}"
MODE="${2:?fixed or stock}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REMAT="$SELF_DIR/check-codegen-remat.ll"
FATTN="$SELF_DIR/check-codegen-fattn.ll"
for f in "$REMAT" "$FATTN"; do
    [ -f "$f" ] || { echo "FATAL: $f is missing; it ships next to this script" >&2; exit 1; }
done
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

cat > "$WORK/kernarg.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
@lds = internal addrspace(3) global [64 x i32] poison, align 4
@g = addrspace(1) global ptr null, align 8
define void @callee(i32 %i) #0 {
  %p = getelementptr [64 x i32], ptr addrspace(3) @lds, i32 0, i32 %i
  %f = addrspacecast ptr addrspace(3) %p to ptr
  store ptr %f, ptr addrspace(1) @g, align 8
  ret void
}
define void @trapper() #0 {
  call void @llvm.trap()
  unreachable
}
define amdgpu_kernel void @k(i32 %i) {
  call void @callee(i32 %i)
  call void @trapper()
  ret void
}
declare void @llvm.trap()
attributes #0 = { noinline }
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}
LL

# The callee is defined elsewhere, so the caller cannot tell whether the
# returned pointer is in LDS or in global memory, and its accesses stay FLAT.
cat > "$WORK/flatlds.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
declare ptr @slot(i32, ptr addrspace(1), i1)
define amdgpu_kernel void @k(ptr addrspace(1) %out, ptr addrspace(1) %gbuf, i32 %v, i1 %useg) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %p = call ptr @slot(i32 %t, ptr addrspace(1) %gbuf, i1 %useg)
  store i32 %v, ptr %p, align 4
  call void @llvm.amdgcn.s.barrier()
  %r = sub i32 63, %t
  %q = call ptr @slot(i32 %r, ptr addrspace(1) %gbuf, i1 %useg)
  %x = load i32, ptr %q, align 4
  %o = getelementptr i32, ptr addrspace(1) %out, i32 %t
  store i32 %x, ptr addrspace(1) %o, align 4
  ret void
}
declare i32 @llvm.amdgcn.workitem.id.x()
declare void @llvm.amdgcn.s.barrier()
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}
LL

cat > "$WORK/dynlds.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
@mode = internal addrspace(3) global i16 poison, align 2
@dyn = external addrspace(3) global [0 x i8], align 1
define amdgpu_kernel void @k(ptr addrspace(1) %out, i16 %m, i32 %v) {
  store volatile i16 %m, ptr addrspace(3) @mode, align 2
  store volatile i32 %v, ptr addrspace(3) @dyn, align 4
  %x = load volatile i16, ptr addrspace(3) @mode, align 2
  store i16 %x, ptr addrspace(1) %out, align 2
  ret void
}
LL

cat > "$WORK/clamp.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @sub(ptr addrspace(1) %p) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %a = getelementptr i32, ptr addrspace(1) %p, i32 %t
  %x = load i32, ptr addrspace(1) %a
  %r = call i32 @llvm.usub.sat.i32(i32 %x, i32 1000)
  store i32 %r, ptr addrspace(1) %a
  ret void
}
define amdgpu_kernel void @add(ptr addrspace(1) %p) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %a = getelementptr i32, ptr addrspace(1) %p, i32 %t
  %x = load i32, ptr addrspace(1) %a
  %r = call i32 @llvm.uadd.sat.i32(i32 %x, i32 65536)
  store i32 %r, ptr addrspace(1) %a
  ret void
}
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.usub.sat.i32(i32, i32)
declare i32 @llvm.uadd.sat.i32(i32, i32)
LL

# The callee indexes a vector held in registers with a uniform index, which
# compiles to s_movrels/v_movrels through M0.
cat > "$WORK/m0call.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
define float @pick(<16 x float> %v, i32 inreg %i) #0 {
  %e = extractelement <16 x float> %v, i32 %i
  ret float %e
}
attributes #0 = { noinline }
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}
LL

# Four independent i8 multiply-adds that the SLP vectorizer can group into one
# <4 x i8> operation; it runs in the optimizer, so this probe is read as IR.
cat > "$WORK/i8slp.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @k(ptr addrspace(1) %p, ptr addrspace(1) %q, ptr addrspace(1) %out) {
  %x = load <4 x i8>, ptr addrspace(1) %p, align 4
  %y = load <4 x i8>, ptr addrspace(1) %q, align 4
  %x0 = extractelement <4 x i8> %x, i64 0
  %x1 = extractelement <4 x i8> %x, i64 1
  %x2 = extractelement <4 x i8> %x, i64 2
  %x3 = extractelement <4 x i8> %x, i64 3
  %y0 = extractelement <4 x i8> %y, i64 0
  %y1 = extractelement <4 x i8> %y, i64 1
  %y2 = extractelement <4 x i8> %y, i64 2
  %y3 = extractelement <4 x i8> %y, i64 3
  %m0 = mul i8 %x0, %y0
  %m1 = mul i8 %x1, %y1
  %m2 = mul i8 %x2, %y2
  %m3 = mul i8 %x3, %y3
  %a0 = add i8 %m0, %x0
  %a1 = add i8 %m1, %x1
  %a2 = add i8 %m2, %x2
  %a3 = add i8 %m3, %x3
  %v0 = insertelement <4 x i8> poison, i8 %a0, i64 0
  %v1 = insertelement <4 x i8> %v0, i8 %a1, i64 1
  %v2 = insertelement <4 x i8> %v1, i8 %a2, i64 2
  %v3 = insertelement <4 x i8> %v2, i8 %a3, i64 3
  store <4 x i8> %v3, ptr addrspace(1) %out, align 4
  ret void
}
LL

# Four 16-bit values truncated from i32 and read as half, each scaled and
# summed: a horizontal reduction the SLP vectorizer may build out of
# <4 x i16> casts. The loads are strided so that only the casts can be
# vectorized, not the loads.
cat > "$WORK/h16slp.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @k(ptr addrspace(1) %p, ptr addrspace(1) %q, ptr addrspace(1) %out) {
  %pa1 = getelementptr i32, ptr addrspace(1) %p, i64 5
  %pa2 = getelementptr i32, ptr addrspace(1) %p, i64 10
  %pa3 = getelementptr i32, ptr addrspace(1) %p, i64 15
  %qb1 = getelementptr float, ptr addrspace(1) %q, i64 5
  %qb2 = getelementptr float, ptr addrspace(1) %q, i64 10
  %qb3 = getelementptr float, ptr addrspace(1) %q, i64 15
  %a0 = load i32, ptr addrspace(1) %p, align 4
  %a1 = load i32, ptr addrspace(1) %pa1, align 4
  %a2 = load i32, ptr addrspace(1) %pa2, align 4
  %a3 = load i32, ptr addrspace(1) %pa3, align 4
  %b0 = load float, ptr addrspace(1) %q, align 4
  %b1 = load float, ptr addrspace(1) %qb1, align 4
  %b2 = load float, ptr addrspace(1) %qb2, align 4
  %b3 = load float, ptr addrspace(1) %qb3, align 4
  %t0 = trunc i32 %a0 to i16
  %t1 = trunc i32 %a1 to i16
  %t2 = trunc i32 %a2 to i16
  %t3 = trunc i32 %a3 to i16
  %h0 = bitcast i16 %t0 to half
  %h1 = bitcast i16 %t1 to half
  %h2 = bitcast i16 %t2 to half
  %h3 = bitcast i16 %t3 to half
  %f0 = fpext half %h0 to float
  %f1 = fpext half %h1 to float
  %f2 = fpext half %h2 to float
  %f3 = fpext half %h3 to float
  %m0 = fmul fast float %f0, %b0
  %m1 = fmul fast float %f1, %b1
  %m2 = fmul fast float %f2, %b2
  %m3 = fmul fast float %f3, %b3
  %s1 = fadd fast float %m0, %m1
  %s2 = fadd fast float %s1, %m2
  %s3 = fadd fast float %s2, %m3
  store float %s3, ptr addrspace(1) %out, align 4
  ret void
}
LL

# One sign-extended byte of a packed i32 is the factor of two 24-bit
# multiply-adds whose other factors are 4-bit values, as in the q4_K x q8_1 dot
# product of llama.cpp's matrix kernels.
cat > "$WORK/mad24.ll" <<'LL'
target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @k(ptr addrspace(1) %p, ptr addrspace(1) %out) {
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %a = getelementptr <4 x i32>, ptr addrspace(1) %p, i32 %t
  %v = load <4 x i32>, ptr addrspace(1) %a, align 16
  %x0 = extractelement <4 x i32> %v, i64 0
  %x1 = extractelement <4 x i32> %v, i64 1
  %y = extractelement <4 x i32> %v, i64 2
  %c = extractelement <4 x i32> %v, i64 3
  %vy = bitcast i32 %y to <4 x i8>
  %y1 = extractelement <4 x i8> %vy, i64 1
  %ys = sext i8 %y1 to i32
  %xa = and i32 %x0, 15
  %xb = and i32 %x1, 15
  %m0 = call i32 @llvm.amdgcn.mul.i24.i32(i32 %xa, i32 %ys)
  %s0 = add nsw i32 %m0, %c
  %m1 = call i32 @llvm.amdgcn.mul.i24.i32(i32 %xb, i32 %ys)
  %s1 = add nsw i32 %m1, %s0
  %o = getelementptr i32, ptr addrspace(1) %out, i32 %t
  store i32 %s1, ptr addrspace(1) %o, align 4
  ret void
}
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.mul.i24.i32(i32, i32)
LL

for p in kernarg flatlds dynlds clamp m0call mad24; do
    "$CLANG" --target=amdgcn-amd-amdhsa -mcpu=gfx803 -O2 -Wno-override-module -S "$WORK/$p.ll" -o "$WORK/$p.s"
done
"$CLANG" --target=amdgcn-amd-amdhsa -mcpu=gfx803 -O2 -Wno-override-module -S -emit-llvm "$WORK/i8slp.ll" -o "$WORK/i8slp.opt.ll"
"$CLANG" --target=amdgcn-amd-amdhsa -mcpu=gfx803 -O2 -Wno-override-module -S -emit-llvm "$WORK/h16slp.ll" -o "$WORK/h16slp.opt.ll"
# The remat and fattn probes are already optimized IR; only the code
# generator runs on them.
"$CLANG" --target=amdgcn-amd-amdhsa -mcpu=gfx803 -O3 -Xclang -disable-llvm-optzns -Wno-override-module -S "$REMAT" -o "$WORK/remat.s"
# sched-revert-by-summed-excess is opt-in: the probe is compiled with its option on, and without the
# option, which must give the code of the option switched off. A compiler
# without the patch rejects the option.
fattn_cc() { "$CLANG" --target=amdgcn-amd-amdhsa -mcpu=gfx803 -O3 -Xclang -disable-llvm-optzns -Wno-override-module -S "$FATTN" "$@"; }
fattn_cc -o "$WORK/fattn.s"
if fattn_cc -mllvm -amdgpu-sched-spill-area-revert=1 -o "$WORK/fattn-on.s" 2> "$WORK/fattn-on.err"; then
    fattn_cc -mllvm -amdgpu-sched-spill-area-revert=0 -o "$WORK/fattn-off.s"
elif grep -q -- 'Unknown command line argument .-amdgpu-sched-spill-area-revert=1' "$WORK/fattn-on.err"; then
    rm -f "$WORK/fattn-on.s"
else
    cat "$WORK/fattn-on.err" >&2
    exit 1
fi

# gfx8-mad24-shared-sdwa-extract is on by default and has an off switch, which must give the stock
# code. A compiler without the patch rejects the option.
if "$CLANG" --target=amdgcn-amd-amdhsa -mcpu=gfx803 -O2 -Wno-override-module -S "$WORK/mad24.ll" \
    -mllvm -amdgpu-gfx8-mad24-shared-extract=0 -o "$WORK/mad24-off.s" 2> "$WORK/mad24-off.err"; then
    :
elif grep -q -- 'Unknown command line argument .-amdgpu-gfx8-mad24-shared-extract=0' "$WORK/mad24-off.err"; then
    rm -f "$WORK/mad24-off.s"
else
    cat "$WORK/mad24-off.err" >&2
    exit 1
fi

fn() { sed -n "/^$1:/,/^\.Lfunc_end/p" "$2"; }

# callee-implicit-kernarg: the callee's shared aperture (0xc4) and the trap's queue pointer
# (0xc8) are read through the implicit-argument pointer in s[8:9].
fn callee "$WORK/kernarg.s" > "$WORK/callee.s"
fn trapper "$WORK/kernarg.s" > "$WORK/trapper.s"
if grep -q 's_load_dword s[0-9]*, s\[8:9\], 0xc4' "$WORK/callee.s" \
    && grep -q 's_load_dwordx2 s\[0:1\], s\[8:9\], 0xc8' "$WORK/trapper.s" \
    && ! grep -q 's_mov_b64 s\[[0-9:]*\], 0xc[48]$' "$WORK/callee.s" "$WORK/trapper.s"; then
    r1=fixed
elif grep -q 's_mov_b64 s\[[0-9:]*\], 0xc4$' "$WORK/callee.s" && grep -q 's_mov_b64 s\[[0-9:]*\], 0xc8$' "$WORK/trapper.s"; then
    r1=stock
else
    r1=unknown
fi

# gfx8-flat-lds-m0: M0 is set to -1 before the FLAT accesses. The AMDGPU calling
# convention preserves M0 on gfx6-gfx8, so one initialisation may serve
# accesses on both sides of a call.
fn k "$WORK/flatlds.s" > "$WORK/k.s"
r2=$(awk '
    /s_mov_b32 m0, -1/ { ok = 1 }
    /flat_(load|store|atomic)/ { n++; if (ok) good++ }
    END { if (n == 0) print "unknown"; else if (good == n) print "fixed"; else if (good == 0) print "stock"; else print "unknown" }
' "$WORK/k.s")

# gfx8-dynamic-lds-align: the dynamic buffer starts at byte 16, after the 2-byte static
# variable, and the kernel's fixed LDS size is padded to it.
if grep -q '\.amdhsa_group_segment_fixed_size 16$' "$WORK/dynlds.s" && grep -q 'v_mov_b32_e32 v[0-9]*, 16$' "$WORK/dynlds.s"; then
    r3=fixed
elif grep -q '\.amdhsa_group_segment_fixed_size 2$' "$WORK/dynlds.s" && grep -q 'v_mov_b32_e32 v[0-9]*, 2$' "$WORK/dynlds.s"; then
    r3=stock
else
    r3=unknown
fi

# gfx8-carry-add-sub-clamp: the saturating add and sub keep their clamp bit; the literal is not
# folded into a VOP2 add or sub.
if grep -q 'v_subrev_u32_e32 v[0-9]*, vcc, 0x3e8' "$WORK/clamp.s" && grep -q 'v_add_u32_e32 v[0-9]*, vcc, 0x10000' "$WORK/clamp.s"; then
    r4=stock
elif [ "$(grep -c -E 'v_(sub|subrev|add)_u32_e64 .* clamp$' "$WORK/clamp.s")" -ge 2 ] \
    && ! grep -q -E 'v_(sub|subrev|add)_u32_e32 v[0-9]+, vcc, 0x(3e8|10000)' "$WORK/clamp.s"; then
    r4=fixed
else
    r4=unknown
fi

# gfx8-m0-preserved-across-calls: a function that writes M0 copies the caller's M0 to an SGPR on entry
# and writes it back before it returns.
fn pick "$WORK/m0call.s" > "$WORK/pick.s"
r5=$(awk '
    /s_mov_b32 s[0-9]+, m0$/ { split($2, a, ","); saved = a[1] }
    /s_mov_b32 m0, / { last = $3 }
    /v_movrels_b32/ { mov = 1 }
    /s_setpc_b64/ { if (!mov) print "unknown"; else if (saved != "" && last == saved) print "fixed"; else if (saved == "") print "stock"; else print "unknown"; exit }
' "$WORK/pick.s")

# gfx8-no-i8-slp-vf: the four i8 multiplies stay scalar on gfx8.
if grep -q -E '= mul <[0-9]+ x i8>' "$WORK/i8slp.opt.ll"; then
    r6=stock
elif [ "$(grep -c -E '= mul i8 ' "$WORK/i8slp.opt.ll")" -eq 4 ]; then
    r6=fixed
else
    r6=unknown
fi

# sched-remat-revert-spilling-region: no re-scheduled region is kept when it spills, so the kernel needs
# no scratch; the stock scheduler leaves it at 256 VGPRs plus scratch.
r7=$(awk '
    /^; NumVgprs: / { v = $3 }
    /^; ScratchSize: / { s = $3; n++ }
    END { if (n != 1) print "unknown"; else if (s == 0) print "fixed"; else if (v == 256) print "stock"; else print "unknown" }
' "$WORK/remat.s")

# sched-revert-by-summed-excess: where both orders of the main-loop region exceed the 128 VGPRs, the
# option makes the scheduler keep the one that spills less: 1,654 scratch
# loads and stores with the patch, 3,991 without. The bounds leave room for
# small changes in unrelated code generation. "default-on" is a compiler whose
# code without the option is not the code with the option off.
spills() {
    awk '
        /^; NumVgprs: / { v = $3 }
        /^[ \t]+buffer_(load|store)_dword/ { n++ }
        END { if (v != 128) print "unknown"; else if (n > 0 && n < 2500) print "fixed"; else if (n > 3500) print "stock"; else print "unknown" }
    ' "$1"
}
if [ ! -f "$WORK/fattn-on.s" ]; then
    r8=$(spills "$WORK/fattn.s")
elif ! cmp -s "$WORK/fattn.s" "$WORK/fattn-off.s"; then
    r8=default-on
elif [ "$(spills "$WORK/fattn-on.s")" = fixed ] && [ "$(spills "$WORK/fattn-off.s")" = stock ]; then
    r8=fixed
else
    r8=unknown
fi

# gfx8-half-cast-cost: the four truncations stay scalar on gfx8.
if grep -q -E '= trunc <[0-9]+ x i32> .* to <[0-9]+ x i16>' "$WORK/h16slp.opt.ll"; then
    r9=stock
elif [ "$(grep -c -E '= trunc i32 .* to i16' "$WORK/h16slp.opt.ll")" -eq 4 ]; then
    r9=fixed
else
    r9=unknown
fi

# gfx8-mad24-shared-sdwa-extract: the shared byte is extracted once and both products are mad24; the
# stock selector folds the extract into two SDWA multiplies, each followed by
# its own add.
mad24() {
    m=$(grep -c -E 'v_mad_i32_i24 ' "$1" || :); w=$(grep -c -E 'v_mul_i32_i24_sdwa ' "$1" || :)
    if [ "$m" -eq 2 ] && [ "$w" -eq 0 ]; then echo fixed
    elif [ "$m" -eq 0 ] && [ "$w" -eq 2 ]; then echo stock
    else echo unknown; fi
}
r10=$(mad24 "$WORK/mad24.s")
if [ "$r10" = fixed ] && { [ ! -f "$WORK/mad24-off.s" ] || [ "$(mad24 "$WORK/mad24-off.s")" != stock ]; }; then
    r10=unknown
fi

status=0
for pair in "callee-implicit-kernarg $r1" "gfx8-flat-lds-m0 $r2" "gfx8-dynamic-lds-align $r3" \
            "gfx8-carry-add-sub-clamp $r4" "gfx8-m0-preserved-across-calls $r5" "gfx8-no-i8-slp-vf $r6" \
            "sched-remat-revert-spilling-region $r7" "sched-revert-by-summed-excess $r8" \
            "gfx8-half-cast-cost $r9" "gfx8-mad24-shared-sdwa-extract $r10"; do
    set -- $pair
    echo "$1: $2"
    [ "$2" = "$MODE" ] || status=1
done
if [ $status -ne 0 ]; then
    echo "FAIL: $CLANG does not show the $MODE code on every probe" >&2
    exit 1
fi
echo "OK: $CLANG shows the $MODE code on all ten probes"
