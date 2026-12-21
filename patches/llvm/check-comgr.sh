#!/bin/sh
# Compile OpenCL kernels for gfx803 through libamd_comgr, as hipRTC and MIOpen
# do, and check two things that only a comgr built from the patched tree gets
# right. libamd_comgr links its own copy of the code generator and embeds its
# own device libraries, so a patched libLLVM.so and a patched ockl.bc on disk
# say nothing about it.
#
#   callee: a non-inlined function that casts a __local address to a generic
#           pointer reads the shared aperture base through the
#           implicit-argument pointer in s[8:9] (callee-implicit-kernarg.patch),
#           not from 0xc4.
#   signal: ockl's HSA signal add, which device printf and assert() ring the
#           host with, uses the returning flat_atomic_add_x2 (glc) on gfx8
#           (ockl-gfx8-signal-returning-atomics.patch), not the no-return form
#           that gfx8 executes as a plain store on host memory.
#
#   fixed: both must show the patched code (exit 1 otherwise)
#   stock: both must show the bug, which proves the probes still reach it
#
# It comes from https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Needs no GPU. Usage: check-comgr.sh <dir holding libamd_comgr.so.3> fixed|stock
set -eu

LIBDIR="${1:?directory holding libamd_comgr.so.3}"
MODE="${2:?fixed or stock}"
ROCM=/opt/rocm
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

cat > "$WORK/k.cl" <<'CL'
generic int *g;
__attribute__((noinline)) void callee(__local int *p, int i) { g = (generic int *)(p + i); }
__kernel void k(__global int *o) {
  __local int a[64];
  int t = __builtin_amdgcn_workitem_id_x();
  callee(a, t);
  *g = t;
  __builtin_amdgcn_s_barrier();
  o[t] = a[63 - t];
}

typedef struct { ulong handle; } signal_t;
void __ockl_hsa_signal_add(signal_t sig, long value, int mem_order);
__kernel void ring(ulong handle, long v) {
  signal_t s = { handle };
  __ockl_hsa_signal_add(s, v, __ATOMIC_RELEASE);
}
CL

cat > "$WORK/t.c" <<'C'
#include <amd_comgr/amd_comgr.h>
#include <stdio.h>
#include <stdlib.h>
#define CK(s, m) do { if ((s) != AMD_COMGR_STATUS_SUCCESS) { fprintf(stderr, "comgr failed: %s\n", m); exit(1); } } while (0)
int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  char *src = malloc(n); if (fread(src, 1, n, f) != (size_t)n) return 1; fclose(f);
  amd_comgr_data_t d; amd_comgr_data_set_t in, bc, rel, out; amd_comgr_action_info_t a;
  CK(amd_comgr_create_data(AMD_COMGR_DATA_KIND_SOURCE, &d), "create_data");
  CK(amd_comgr_set_data(d, n, src), "set_data");
  CK(amd_comgr_set_data_name(d, "k.cl"), "set_data_name");
  CK(amd_comgr_create_data_set(&in), "create_data_set");
  CK(amd_comgr_data_set_add(in, d), "data_set_add");
  CK(amd_comgr_create_action_info(&a), "create_action_info");
  CK(amd_comgr_action_info_set_language(a, AMD_COMGR_LANGUAGE_OPENCL_2_0), "set_language");
  CK(amd_comgr_action_info_set_isa_name(a, "amdgcn-amd-amdhsa--gfx803"), "set_isa_name");
  const char *opts[] = {"-O3"};
  CK(amd_comgr_action_info_set_option_list(a, opts, 1), "set_option_list");
  CK(amd_comgr_create_data_set(&bc), "create_data_set");
  CK(amd_comgr_do_action(AMD_COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC, a, in, bc), "source to bc");
  CK(amd_comgr_create_data_set(&rel), "create_data_set");
  CK(amd_comgr_do_action(AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE, a, bc, rel), "bc to relocatable");
  CK(amd_comgr_create_data_set(&out), "create_data_set");
  CK(amd_comgr_do_action(AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, a, rel, out), "relocatable to executable");
  amd_comgr_data_t e; size_t sz = 0;
  CK(amd_comgr_action_data_get_data(out, AMD_COMGR_DATA_KIND_EXECUTABLE, 0, &e), "get_data");
  CK(amd_comgr_get_data(e, &sz, NULL), "get size");
  char *buf = malloc(sz); CK(amd_comgr_get_data(e, &sz, buf), "get bytes");
  FILE *o = fopen(argv[2], "wb"); fwrite(buf, 1, sz, o); fclose(o);
  return 0;
}
C

gcc -I"$ROCM/include" "$WORK/t.c" -o "$WORK/t" -L"$LIBDIR" -l:libamd_comgr.so.3 -Wl,--disable-new-dtags,-rpath,"$LIBDIR"
loaded=$(LD_DEBUG=libs "$WORK/t" "$WORK/k.cl" "$WORK/k.co" 2>&1 | sed -n 's/.*calling init: \(.*libamd_comgr.*\)/\1/p' | head -n 1)
case "$loaded" in
    "$LIBDIR"/*) ;;
    *) echo "FATAL: the probe loaded '$loaded', not the libamd_comgr in $LIBDIR" >&2; exit 1 ;;
esac
"$ROCM/lib/llvm/bin/llvm-objdump" -d --mcpu=gfx803 "$WORK/k.co" | sed 's|[[:space:]]*//.*||' > "$WORK/k.s"

sed -n '/<callee>:/,/s_setpc/p' "$WORK/k.s" > "$WORK/callee.s"
[ -s "$WORK/callee.s" ] || { echo "FATAL: no callee in the code object; the probe was inlined" >&2; exit 1; }
if grep -q 's_load_dword s[0-9]*, s\[8:9\], 0xc4' "$WORK/callee.s" && ! grep -q 's_mov_b64 s\[[0-9:]*\], 0xc4' "$WORK/callee.s"; then
    r1=fixed
elif grep -q 's_mov_b64 s\[[0-9:]*\], 0xc4' "$WORK/callee.s"; then
    r1=stock
else
    r1=unknown
fi

sed -n '/<ring>:/,/s_endpgm/p' "$WORK/k.s" > "$WORK/ring.s"
if grep -q -E 'flat_atomic_add_x2 v\[[0-9:]+\], v\[[0-9:]+\], v\[[0-9:]+\] glc' "$WORK/ring.s" \
    && ! grep -q -E 'flat_atomic_add_x2 v\[[0-9:]+\], v\[[0-9:]+\]$' "$WORK/ring.s"; then
    r2=fixed
elif grep -q -E 'flat_atomic_add_x2 v\[[0-9:]+\], v\[[0-9:]+\]$' "$WORK/ring.s"; then
    r2=stock
else
    r2=unknown
fi

echo "callee-implicit-kernarg: $r1"
echo "ockl-gfx8-signal-returning-atomics: $r2"
if [ "$r1" != "$MODE" ] || [ "$r2" != "$MODE" ]; then
    echo "FAIL: libamd_comgr in $LIBDIR does not show the $MODE code on both probes" >&2
    exit 1
fi
echo "OK: libamd_comgr in $LIBDIR shows the $MODE code on both probes"
