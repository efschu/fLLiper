#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# install.sh <folder from build.sh>   puts the patched modules in front of the ones of the installed driver; they are loaded at the next start of the machine
# install.sh --uninstall              takes them away again: the installed driver's own modules come back at the next start
# What it writes: /lib/modules/<kernel>/updates/flliper, /etc/depmod.d/flliper.conf, /etc/modprobe.d/flliper-nvidia.conf, /etc/modules-load.d/flliper.conf, /usr/src/flliper-nvidia-open-<version>.
# It loads nothing, and it changes none of the driver's own files.
set -euo pipefail
die() { echo "install.sh: $*" >&2; exit 1; }
[ $# = 1 ] || die "usage: install.sh <folder from build.sh> | --uninstall"
R=${DESTDIR:-}                                    # the tests install into a directory
[ -n "$R" ] || [ "$(id -u)" = 0 ] || die "needs root"
order=/etc/depmod.d/flliper.conf options=/etc/modprobe.d/flliper-nvidia.conf autoload=/etc/modules-load.d/flliper.conf
names="nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem dmabuf_holder"
if [ "$1" = --uninstall ]; then
  rm -f "$R$order" "$R$options" "$R$autoload"
  for d in "$R"/lib/modules/*/updates/flliper; do
    [ -d "$d" ] || continue
    rm -rf "$d"
    k=${d%/updates/flliper}
    [ -n "$R" ] || depmod -a "${k##*/}"
  done
  # the second name is the one this script gave at first
  for d in "$R"/usr/src/flliper-nvidia-open-* "$R"/usr/src/nvidia-open-*; do if [ ! -L "$d" ] && [ -e "$d/.from-flliper" ]; then rm -rf "$d"; fi; done
  echo "gone. The driver's own modules are back at the next start of the machine (if the initramfs holds nvidia: make it anew first)"
  exit 0
fi
from=$1
source=$(find "$from" -maxdepth 1 -type d -name 'nvidia-open-*' | sort | tail -n 1)
[ -n "$source" ] && compgen -G "$from/modules/*/nvidia.ko" >/dev/null || die "$from is not a folder build.sh has finished"
version=${source##*/nvidia-open-}
# a name of its own: NVIDIA's package kmod-nvidia-open-dkms keeps its source in /usr/src/nvidia-open-<version>
headers=$R/usr/src/flliper-nvidia-open-$version
[ ! "$source" -ef "$headers" ] || die "$source and $headers are the same folder, it would be emptied before it is copied. Nothing was installed. Build into another folder"
if [ -e "$headers" ] || [ -L "$headers" ]; then
  [ ! -L "$headers" ] && [ -f "$headers/.from-flliper" ] || die "$headers is there already, and this script has not made it. Nothing was installed. Move it elsewhere, then start this again"
fi
for d in "$from"/modules/*/; do
  k=$(basename "$d")
  [ -d "$R/lib/modules/$k" ] || { echo "install.sh: kernel $k is not on this machine, passed over" >&2; continue; }
  # the modules and the driver's libraries have to be one version: with others no program starts any more
  there=$(find "$R/lib/modules/$k" -name 'nvidia.ko*' ! -path '*/updates/flliper/*' | head -n 1)
  [ -n "$there" ] || die "there is no NVIDIA driver for kernel $k. Install $version first, with the open kernel modules"
  have=$(modinfo -F version "$there")
  [ "$have" = "$version" ] || die "the installed driver is $have, these modules are $version: they have to be the same"
  install -d "$R/lib/modules/$k/updates/flliper"
  install -m 644 "$d"*.ko "$R/lib/modules/$k/updates/flliper/"
done
others=$(grep -ls 'NVreg_RegistryDwords=' "$R"/etc/modprobe.d/*.conf | grep -v flliper-nvidia || true)
[ -z "$others" ] || echo "install.sh: $others sets NVreg_RegistryDwords as well. Only one of the two counts: put the words of both into one line" >&2
install -d "$R/etc/depmod.d" "$R/etc/modprobe.d" "$R/etc/modules-load.d" "$R/usr/src"
{ echo "# fLLiper, tools/rtx_driver: the patched modules go before the ones of the installed driver"; for m in $names; do echo "override $m * updates/flliper"; done; } >"$R$order"
cat >"$R$options" <<'X'
# fLLiper, tools/rtx_driver. RMSmallBarP2PPeerBar1: a card may write into another card's memory window. PeerMappingOverride: programs without root may register such a window
options nvidia NVreg_RegistryDwords=RMSmallBarP2PPeerBar1=1;PeerMappingOverride=1
X
echo dmabuf_holder >"$R$autoload"
# the mark comes first and stays: broken off anywhere in here, the folder is still known as this script's
install -d "$headers"
: >"$headers/.from-flliper"
find "$headers" -mindepth 1 ! -path "$headers/.from-flliper" -delete
cp -R "$source/." "$headers/"
[ -n "$R" ] || for d in "$from"/modules/*/; do k=$(basename "$d"); if [ -d "/lib/modules/$k" ]; then depmod -a "$k"; fi; done
echo "in place. Start the machine anew (if the initramfs holds nvidia: make it anew first), then look at docs/flliper/rtx_driver.md, \"Is it on?\""
