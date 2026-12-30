#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build.sh <NVIDIA-Linux-x86_64-580.196.07.run> <new folder> [kernel version]
# Builds NVIDIA's closed 580 driver under a second name (rename.sh), so that Tesla V100 cards run beside cards that need the open driver. Needs no root, loads and installs nothing.
# The folder holds what install.sh puts in place: the modules for this kernel, and the part of the driver that programs use. How it is done: docs/flliper/v100_driver.md
set -euo pipefail
here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
die() { echo "build.sh: $*" >&2; exit 1; }
[ $# = 2 ] || [ $# = 3 ] || die "usage: build.sh <NVIDIA-Linux-x86_64-580.196.07.run> <new folder> [kernel version]"
run=$1 out=$2 kernel=${3:-$(uname -r)}
[ -s "$run" ] || die "$run is not there. Download it from NVIDIA: https://download.nvidia.com/XFree86/Linux-x86_64/580.196.07/NVIDIA-Linux-x86_64-580.196.07.run"
[ ! -e "$out/modules/$kernel" ] || die "$out holds modules for $kernel already"
headers=${KERNEL_HEADERS:-/lib/modules/$kernel/build}
[ -s "$headers/Makefile" ] || die "the headers of kernel $kernel are not installed ($headers). Another place: KERNEL_HEADERS"
for t in make patch tar nm strings strip modinfo readelf; do command -v "$t" >/dev/null || die "$t is not installed"; done
# the compiler the kernel was built with, where it is here: "gcc (Debian 14.2.0-19) 14.2.0" -> gcc-14
if [ -z "${CC:-}" ]; then
  CC=gcc
  v=$(sed -n 's/^CONFIG_CC_VERSION_TEXT="\(.*\)"/\1/p' "$headers/.config" 2>/dev/null || true)
  case $v in *gcc*) v=${v##* } v=gcc-${v%%.*}; if command -v "$v" >/dev/null; then CC=$v; fi ;; esac
fi
command -v "$CC" >/dev/null || die "the compiler $CC is not installed"

mkdir -p "$out"
out=$(readlink -f "$out")
work=$out/build-$kernel
rm -rf "$work"
mkdir "$work"
echo "unpacking $(basename "$run")"
sh "$run" --extract-only --target "$work/driver" >"$work/unpack.log" 2>&1 || { tail -n 5 "$work/unpack.log" >&2; die "$run cannot be unpacked: is the download complete?"; }
version=$(sed -n 's/.*-DNV_VERSION_STRING=\\"\([0-9.]*\)\\".*/\1/p' "$work/driver/kernel/Kbuild")
case $version in 580.*) ;; *) die "this is driver ${version:-unknown}. The last one that knows the V100 is 580" ;; esac
"$here/rename.sh" "$work/driver/kernel" "$work/kernel"
echo "compiling for $kernel with $CC, a few minutes ($work/make.log)"
make -C "$work/kernel" -j"${JOBS:-$(nproc)}" CC="$CC" NV_KERNEL_MODULES="nvidia nvidia-uvm" SYSSRC="$headers" SYSOUT="$headers" modules >"$work/make.log" 2>&1 ||
  { grep -iE "error|not found" "$work/make.log" | head -n 20 >&2; die "it does not compile, see $work/make.log"; }
"$here/check.sh" "$work/kernel" "$work/driver/kernel" "$kernel" || die "these modules must not be loaded beside another driver"

# what programs on the V100 cards use: CUDA, NVML, the two compilers behind CUDA, nvidia-smi. The links go by the name each library calls itself
part=$out/NVIDIA-Linux-x86_64-$version
mkdir -p "$part" "$out/libv" "$out/modules"
for l in libcuda libnvidia-ml libnvidia-nvvm libnvidia-ptxjitcompiler; do
  cp "$work/driver/$l.so.$version" "$part/"
  name=$(readelf -d "$part/$l.so.$version" | sed -n 's/.*(SONAME).*\[\(.*\)\].*/\1/p')
  ln -sfn "../${part##*/}/$l.so.$version" "$out/libv/${name:-$l.so.1}"
done
ln -sfn libcuda.so.1 "$out/libv/libcuda.so"
cp "$work/driver/nvidia-smi" "$work/driver/LICENSE" "$part/"
mkdir "$out/modules/$kernel"
cp "$work/kernel/nvidia_v.ko" "$work/kernel/nvidia_v-uvm.ko" "$out/modules/$kernel/"
[ "${KEEP:-0}" = 1 ] || rm -rf "$work"                                               # 1.1 GB, of no use once the modules are there
echo "done: $out. Next: sudo $here/install.sh $out"
