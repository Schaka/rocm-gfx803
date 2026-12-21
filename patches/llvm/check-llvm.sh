#!/bin/sh
# Check the rebuilt libLLVM.so, libLLVMAMDGPUCodeGen.a and libamd_comgr.so
# against the base image's own files before they replace them. Run it in the
# base image. Needs no GPU.
#
# libLLVM.so: the image's clang, lld, opt, flang, MLIR libraries and the rest
# load it by SONAME through their RPATH, so it must have the stock SONAME,
# RPATH and NEEDED list, and it must export every symbol that any of those
# files imports from the stock one. The stock clang with this library must
# report the same version and targets, and it must generate the patched code on
# the probes of check-codegen.sh, which the stock library must fail.
# libLLVMAMDGPUCodeGen.a: the same members as the stock archive.
# libamd_comgr.so: the same SONAME, RPATH, NEEDED list and versioned exports as
# the stock file, the stock compiler identification string, and the patched
# code on the probes of check-comgr.sh, which the stock file must fail.
#
# It comes from https://github.com/spy1134/rocm-gfx803 (MIT).
#
# Usage: check-llvm.sh <directory holding the rebuilt files>
set -eu
NEW="${1:?directory}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
ROCM="$(dirname "$(readlink -f /opt/rocm/lib)")"
LLVM=$ROCM/lib/llvm
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
fail() { echo "FATAL: $*" >&2; exit 1; }
# The stock files were linked against a glibc older than 2.34, which still had
# libdl, libpthread and librt as separate libraries. On the image's glibc they
# are empty stubs whose symbols live in libc.so.6, so a NEEDED entry for them is
# neither required nor harmful.
dyn() { readelf -d "$1" | sed -n "s/.*($2).*\[\(.*\)\]/\1/p" | grep -v -x -E 'libdl\.so\.2|libpthread\.so\.0|librt\.so\.1' | sort; }
exports() { nm -D --defined-only --with-symbol-versions "$1" | awk '{print $3}' | sed 's/@@*/@/' | sort -u; }

stock_llvm="$(readlink -f "$LLVM/lib/libLLVM.so")"
stock_comgr="$(readlink -f "$ROCM/lib/libamd_comgr.so")"
llvm_name="${stock_llvm##*/}"
comgr_name="${stock_comgr##*/}"
for f in "$llvm_name" libLLVMAMDGPUCodeGen.a "$comgr_name"; do
    [ -f "$NEW/$f" ] || fail "$NEW/$f is missing; the base image's files are $llvm_name and $comgr_name"
done

new_llvm="$NEW/$llvm_name"
for tag in SONAME RPATH NEEDED; do
    [ "$(dyn "$new_llvm" $tag)" = "$(dyn "$stock_llvm" $tag)" ] \
        || fail "$llvm_name: $tag differs from the stock file: '$(dyn "$new_llvm" $tag | tr '\n' ' ')' vs '$(dyn "$stock_llvm" $tag | tr '\n' ' ')'"
done
exports "$stock_llvm" > "$WORK/stock.exp"
exports "$new_llvm" > "$WORK/new.exp"
# Every symbol that a file of the image imports and the stock libLLVM provides
# must still be provided.
: > "$WORK/imports"
: > "$WORK/dependants"
for f in $(find "$ROCM" -xdev -type f \( -perm -u+x -o -name '*.so*' \) 2>/dev/null); do
    readelf -d "$f" 2>/dev/null | grep -q "NEEDED.*\[$llvm_name\]" || continue
    [ "$f" = "$stock_llvm" ] && continue
    echo "$f" >> "$WORK/dependants"
    nm -D --undefined-only --with-symbol-versions "$f" | awk '{print $2}' | sed 's/@@*/@/' >> "$WORK/imports"
done
[ -s "$WORK/dependants" ] || fail "no file in the image loads $llvm_name, so the dependant search is broken"
sort -u "$WORK/imports" | comm -12 - "$WORK/stock.exp" > "$WORK/used"
missing=$(comm -23 "$WORK/used" "$WORK/new.exp" | wc -l)
[ "$missing" -eq 0 ] || { comm -23 "$WORK/used" "$WORK/new.exp" | head -20 >&2; fail "$llvm_name lacks $missing symbols that files of the image import"; }
echo "$llvm_name: SONAME, RPATH and NEEDED as stock; exports $(wc -l < "$WORK/new.exp") symbols (stock $(wc -l < "$WORK/stock.exp")), all $(wc -l < "$WORK/used") that $(wc -l < "$WORK/dependants") files of the image import from it"

# The stock driver with the new library, laid out as in the image so that its
# RPATH ($ORIGIN/../lib) finds the new file first.
clang_bin="$(readlink -f "$LLVM/bin/clang")"
clang_cpp="$(readlink -f "$LLVM/lib/libclang-cpp.so")"
mkdir -p "$WORK/llvm/bin" "$WORK/llvm/lib"
ln -s "$ROCM/lib/rocm_sysdeps" "$WORK/rocm_sysdeps"
cp "$clang_bin" "$LLVM/bin/lld" "$WORK/llvm/bin/"
cp "$clang_cpp" "$WORK/llvm/lib/"
cp "$new_llvm" "$WORK/llvm/lib/"
test_clang="$WORK/llvm/bin/${clang_bin##*/}"
# Bound eagerly, a program that imports a symbol the library lacks fails at
# start instead of at its first call.
LD_BIND_NOW=1 "$test_clang" --version > /dev/null || fail "the stock clang does not start with the new libLLVM (LD_BIND_NOW=1)"
LD_BIND_NOW=1 "$WORK/llvm/bin/lld" -flavor gnu --version > /dev/null || fail "the stock lld does not start with the new libLLVM (LD_BIND_NOW=1)"
loaded=$(LD_DEBUG=libs "$test_clang" --version 2>&1 | sed -n "s/.*calling init: \(.*$llvm_name\)/\1/p" | head -n 1)
[ "$loaded" = "$WORK/llvm/bin/../lib/$llvm_name" ] || fail "the test clang loaded '$loaded', not the new libLLVM"
want=$("$clang_bin" --version | sed -n 1p)
got=$("$test_clang" --version | sed -n 1p)
[ "$got" = "$want" ] || fail "clang with the new libLLVM reports '$got', stock '$want'"
[ "$("$test_clang" -print-targets)" = "$("$clang_bin" -print-targets)" ] \
    || fail "registered targets differ from the stock libLLVM"
sh "$SELF_DIR/check-codegen.sh" "$clang_bin" stock
sh "$SELF_DIR/check-codegen.sh" "$test_clang" fixed

[ "$(ar t "$NEW/libLLVMAMDGPUCodeGen.a" | sort)" = "$(ar t "$LLVM/lib/libLLVMAMDGPUCodeGen.a" | sort)" ] \
    || fail "libLLVMAMDGPUCodeGen.a has other members than the stock archive"
echo "libLLVMAMDGPUCodeGen.a: same $(ar t "$NEW/libLLVMAMDGPUCodeGen.a" | wc -l) members as stock"

new_comgr="$NEW/$comgr_name"
for tag in SONAME RPATH NEEDED; do
    [ "$(dyn "$new_comgr" $tag)" = "$(dyn "$stock_comgr" $tag)" ] \
        || fail "$comgr_name: $tag differs from the stock file: '$(dyn "$new_comgr" $tag | tr '\n' ' ')' vs '$(dyn "$stock_comgr" $tag | tr '\n' ' ')'"
done
[ "$(exports "$new_comgr")" = "$(exports "$stock_comgr")" ] || fail "$comgr_name exports other symbols than the stock file"
grep -a -q -F "$want" "$new_comgr" || fail "$comgr_name lacks the compiler identification '$want'"
echo "$comgr_name: SONAME, RPATH, NEEDED and $(exports "$new_comgr" | wc -l) versioned exports as stock"
comgr_soname="$(dyn "$stock_comgr" SONAME)"
mkdir -p "$WORK/comgr"
cp "$new_comgr" "$WORK/comgr/"
ln -s "$ROCM/lib/rocm_sysdeps" "$WORK/comgr/rocm_sysdeps"
ln -s "$comgr_name" "$WORK/comgr/$comgr_soname"
sh "$SELF_DIR/check-comgr.sh" "$ROCM/lib" stock
sh "$SELF_DIR/check-comgr.sh" "$WORK/comgr" fixed

stock_ockl="$LLVM/amdgcn/bitcode/ockl.bc"
[ -f "$NEW/ockl.bc" ] || fail "$NEW/ockl.bc is missing"
"$LLVM/bin/llvm-dis" -o - "$NEW/ockl.bc" | grep -q 'call void asm sideeffect "", "v"' \
    || fail "$NEW/ockl.bc lacks the signal-atomic patch"
! "$LLVM/bin/llvm-dis" -o - "$stock_ockl" | grep -q 'call void asm sideeffect "", "v"' \
    || fail "the stock $stock_ockl already carries the asm statement the ockl check looks for, so the check proves nothing"
echo "ockl.bc: carries the signal-atomic patch, which the stock file lacks"
echo "OK: $llvm_name, libLLVMAMDGPUCodeGen.a, $comgr_name and ockl.bc are fit to replace the stock files"
