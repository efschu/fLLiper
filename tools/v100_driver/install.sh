#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# install.sh <folder from build.sh>   puts the second driver in place; it is loaded at the next start of the machine
# install.sh --uninstall              takes it away again; what is loaded stays until the machine is started anew
# What it writes: /usr/local/lib/nvidia-v, /usr/local/bin/nvv, /etc/udev/rules.d/71-nvidia-v.rules, /etc/systemd/system/nvidia-v.service. It loads nothing.
set -euo pipefail
here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
die() { echo "install.sh: $*" >&2; exit 1; }
[ $# = 1 ] || die "usage: install.sh <folder from build.sh> | --uninstall"
R=${DESTDIR:-}                                    # the tests install into a directory
[ -n "$R" ] || [ "$(id -u)" = 0 ] || die "needs root"
lib=/usr/local/lib/nvidia-v rule=/etc/udev/rules.d/71-nvidia-v.rules unit=/etc/systemd/system/nvidia-v.service nvv=/usr/local/bin/nvv
if [ "$1" = --uninstall ]; then
  [ -n "$R" ] || systemctl disable nvidia-v.service 2>/dev/null || true
  rm -rf "${R}$lib"
  rm -f "$R$rule" "$R$unit" "$R$nvv"
  [ -n "$R" ] || { systemctl daemon-reload; udevadm control --reload; }
  echo "gone. The driver stays loaded until the machine is started anew"
  exit 0
fi
from=$1
wrapper=$here/../../python/flliper/srt/layers/moe/formhp_v100_container/nvv_c.sh
part=$(basename "$(find "$from" -maxdepth 1 -type d -name 'NVIDIA-Linux-x86_64-*' | sort | tail -n 1)")
[ -n "$part" ] && [ -L "$from/libv/libcuda.so.1" ] && compgen -G "$from/modules/*/nvidia_v.ko" >/dev/null || die "$from is not a folder build.sh has finished"
[ -s "$wrapper" ] || die "$wrapper is missing: start this from the repository"
# root's own copy: what the kernel loads must not lie where somebody else can write
install -d "$R$lib" "$R/etc/udev/rules.d" "$R/etc/systemd/system" "$R/usr/local/bin"
rm -rf "${R}$lib/libv"
cp -RP "$from/modules" "$from/$part" "$from/libv" "$R$lib/"
install -m 755 "$here/nvidia-v-load.sh" "$wrapper" "$R$lib/"
[ -n "$R" ] || { chown -hR root:root "$lib"; chmod -R go-w "$lib"; }
install -m 644 "$here/71-nvidia-v.rules" "$R$rule"
install -m 644 "$here/nvidia-v.service" "$R$unit"
cat >"$R$nvv" <<X
#!/bin/sh
# runs one command on the Tesla V100 cards, under the second NVIDIA driver. As root: nvv nvidia-smi
NVV_C_ROOT=$lib NVV_C_PKG=$lib/$part exec $lib/nvv_c.sh "\$@"
X
chmod 755 "$R$nvv"
[ -n "$R" ] || { systemctl daemon-reload; systemctl enable -q nvidia-v.service; udevadm control --reload; }
echo "in place. Start the machine anew, then: nvv nvidia-smi"
