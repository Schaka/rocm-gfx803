#!/bin/sh
# Put the llvm target's rebuilt libLLVM.so, libLLVMAMDGPUCodeGen.a,
# libamd_comgr.so and ockl.bc over the base image's own files, and prove that
# the image compiles with them.
#
# The AMDGPU code generator sits in three files of the base image, and all three
# are replaced. A search of the whole image then fails the build if any other
# file still carries it, because a stock copy that something loads instead would
# compile gfx803 code with the bugs that patches/llvm/ fixes, and nothing would
# say so. The probes compile with the image's own clang and comgr.
#
# The check structure comes from https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Usage: install-llvm.sh <directory holding the rebuilt files>
set -eu
NEW="${1:?directory}"
lib="$(readlink -f /opt/rocm/lib)"
llvm="$lib/llvm"
fail() { echo "FATAL: $*" >&2; exit 1; }

llvm_so="$(readlink -f "$llvm/lib/libLLVM.so")"
comgr_so="$(readlink -f "$lib/libamd_comgr.so")"
ockl="$llvm/amdgcn/bitcode/ockl.bc"
# The rebuilt files must come from the commit that the base image's own tools
# were built from, which the compiler identification names.
ident="$("$llvm/bin/clang" --version | head -n 1)"
grep -a -q -F "$ident" "$NEW/${comgr_so##*/}" 2>/dev/null \
    || fail "the llvm image was not built for this base image: its ${comgr_so##*/} lacks '$ident'"
for pair in "$llvm_so ${llvm_so##*/}" "$llvm/lib/libLLVMAMDGPUCodeGen.a libLLVMAMDGPUCodeGen.a" \
            "$comgr_so ${comgr_so##*/}" "$ockl ockl.bc"; do
    set -- $pair
    [ -f "$NEW/$2" ] || fail "the llvm image has no $2"
    [ -f "$1" ] && [ ! -L "$1" ] || fail "the base image has no regular file $1 to replace"
    cp "$NEW/$2" "$1"
done
[ "$(readlink -f /opt/rocm/amdgcn/bitcode/ockl.bc)" = "$(readlink -f "$ockl")" ] \
    || fail "/opt/rocm/amdgcn/bitcode/ockl.bc does not resolve to $ockl"

find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-before
ldconfig
find "$lib" -maxdepth 1 -type l -printf '%f -> %l\n' | sort > /tmp/links-after
diff /tmp/links-before /tmp/links-after || fail "ldconfig moved links in $lib"
rm -f /tmp/links-before /tmp/links-after

for pair in "$llvm/lib/libLLVM.so ${llvm_so##*/}" "$llvm/lib/libLLVMAMDGPUCodeGen.a libLLVMAMDGPUCodeGen.a" \
            "$lib/libamd_comgr.so ${comgr_so##*/}" "$ockl ockl.bc"; do
    set -- $pair
    cmp "$(readlink -f "$1")" "$NEW/$2" || fail "$1 resolves to $(readlink -f "$1"), not the rebuilt $2"
done
for family in 'libLLVM.so*' 'libamd_comgr.so*' 'libLLVMAMDGPUCodeGen.a' 'ockl.bc'; do
    n=$(find / -xdev -type f -name "$family" ! -path "$NEW/*" 2>/dev/null | wc -l)
    [ "$n" -eq 1 ] || fail "$n regular files named $family in the image"
done
# si-fold-operands is the name of an AMDGPU code generator pass, so it is in
# every file that carries the code generator.
carriers=$(grep -r -l -F --binary-files=binary 'si-fold-operands' /opt /usr 2>/dev/null | grep -v "^$NEW/" | sort | tr '\n' ' ')
want=$(printf '%s\n' "$comgr_so" "$llvm_so" "$(readlink -f "$llvm/lib/libLLVMAMDGPUCodeGen.a")" | sort | tr '\n' ' ')
[ "$carriers" = "$want" ] || fail "files carrying the AMDGPU code generator: $carriers (expected $want)"

sh /patches/llvm/check-codegen.sh "$llvm/bin/clang" fixed
sh /patches/llvm/check-comgr.sh "$lib" fixed
echo "OK: the image compiles gfx803 code with the patched code generator, comgr and ockl.bc"
