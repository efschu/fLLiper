#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build.sh <folder with NVIDIA's open kernel modules, 595.58.03> <new folder> [kernel version]
# Builds NVIDIA's open kernel modules with smallbar.patch, and the small module dmabuf_holder, so that the cards copy straight into each other's memory. Needs no root, loads and installs
# nothing. The new folder holds what install.sh puts in place. How it is done: docs/flliper/rtx_driver.md
set -euo pipefail
here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
die() { echo "build.sh: $*" >&2; exit 1; }
[ $# = 2 ] || [ $# = 3 ] || die "usage: build.sh <folder with NVIDIA's open kernel modules> <new folder> [kernel version]"
src=$1 out=$2 kernel=${3:-$(uname -r)}
[ -s "$src/version.mk" ] && [ -d "$src/kernel-open" ] || die "$src does not hold NVIDIA's open kernel modules. Get them with
  git clone --depth 1 -b 595.58.03 https://github.com/NVIDIA/open-gpu-kernel-modules"
version=$(sed -n 's/^NVIDIA_VERSION *= *//p' "$src/version.mk")
[ "$version" = 595.58.03 ] || echo "build.sh: this is driver $version. The patch was written for 595.58.03, it may not fit" >&2
[ ! -e "$out/modules/$kernel" ] || die "$out holds modules for $kernel already"
headers=${KERNEL_HEADERS:-/lib/modules/$kernel/build}
[ -s "$headers/Makefile" ] || die "the headers of kernel $kernel are not installed ($headers). Another place: KERNEL_HEADERS"
for t in make patch tar modinfo; do command -v "$t" >/dev/null || die "$t is not installed"; done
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
# the folder may have other things in it: what is there under the two names written to below, and does not carry the mark, is somebody's
mark=.built-by-flliper
for d in "$work" "$out/nvidia-open-$version"; do
  if [ -e "$d" ] || [ -L "$d" ]; then
    [ ! -L "$d" ] && [ -f "$d/$mark" ] || die "$d is there already, and this script has not made it. Nothing was built. Move it elsewhere, or name another folder"
  fi
done
mkdir -p "$work"
: >"$work/$mark"
find "$work" -mindepth 1 ! -path "$work/$mark" -delete
mkdir "$work/driver"
tar -C "$src" --exclude=./.git --exclude='*.o' --exclude='*.ko' --exclude=_out --exclude=./kernel-open/conftest -cf - . | tar -C "$work/driver" -xf -
(cd "$work/driver" && patch -p1 -s -F0 --no-backup-if-mismatch <"$here/smallbar.patch") || die "smallbar.patch does not fit driver $version"
cp -R "$here/dmabuf_holder" "$work/holder"
echo "compiling for $kernel with $CC, a few minutes ($work/make.log)"
{
  make -C "$work/driver" -j"${JOBS:-$(nproc)}" modules CC="$CC" HOST_CC="$CC" SYSSRC="$headers" SYSOUT="$headers" &&
    make -C "$headers" M="$work/holder" modules CC="$CC"
} >"$work/make.log" 2>&1 || { grep -iE "error|not found" "$work/make.log" | head -n 20 >&2; die "it does not compile, see $work/make.log"; }
mkdir "$work/modules"
cp "$work"/driver/kernel-open/*.ko "$work/holder/dmabuf_holder.ko" "$work/modules/"
"$here/check.sh" "$work/modules" "$kernel" "$version" || die "these modules must not be installed"

mkdir -p "$out/modules"
mv "$work/modules" "$out/modules/$kernel"
# the headers the server compiles its own part with (NV_SOURCE), a few MB of the source
mkdir -p "$out/nvidia-open-$version"
: >"$out/nvidia-open-$version/$mark"
for d in kernel-open/common/inc src/common/sdk/nvidia/inc src/nvidia/arch/nvalloc/unix/include; do
  mkdir -p "$out/nvidia-open-$version/$d"
  cp -R "$work/driver/$d/." "$out/nvidia-open-$version/$d/"
done
cp "$work/driver/version.mk" "$work/driver/COPYING" "$out/nvidia-open-$version/"
[ "${KEEP:-0}" = 1 ] || rm -rf "$work"
echo "done: $out. Next: sudo $here/install.sh $out"
