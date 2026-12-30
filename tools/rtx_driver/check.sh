#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# check.sh <folder with the built modules> <kernel version> <driver version>
# Are these the modules this kernel and this driver can take, and is the patch in them? Reads the files only, loads nothing. Ends with 1 when one of the points fails.
set -uo pipefail
new=${1:?folder with the built modules} kernel=${2:?kernel version} version=${3:?driver version} failed=0
point() { if [ -z "$2" ]; then echo "ok    $1"; else echo "FAIL  $1: $2"; failed=1; fi; }
for m in nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem dmabuf_holder; do
  f=$new/$m.ko
  [ -s "$f" ] || { point "$m.ko is there" "missing"; continue; }
  point "$m: built for $kernel" "$([ "$(modinfo -F vermagic "$f" | cut -d' ' -f1)" = "$kernel" ] || modinfo -F vermagic "$f")"
  case $m in nvidia*) point "$m: driver $version" "$([ "$(modinfo -F version "$f")" = "$version" ] || modinfo -F version "$f")" ;; esac
done
point "nvidia: the open flavour" "$(modinfo -F license "$new/nvidia.ko" | grep -v MIT)"
point "nvidia: the patch is in it" "$(grep -aq RMSmallBarP2PPeerBar1 "$new/nvidia.ko" || echo "RMSmallBarP2PPeerBar1 is not known to it")"
exit $failed
