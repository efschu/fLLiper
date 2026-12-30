#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 the fLLiper contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 sapeurpac (https://github.com/sapeurpac/nvidia-p40-dual-driver)
#
# rename.sh <the folder "kernel" of the unpacked driver> <new folder>
#
# Copies the source part of NVIDIA's closed driver and gives everything in it that the kernel sees a second name, so that it can be loaded beside another NVIDIA driver:
#   modules              nvidia, nvidia-uvm      -> nvidia_v, nvidia_v-uvm
#   /proc, /dev, /sys    driver/nvidia*, nvidia* -> driver/nvidia_v*, nvidia_v*, and the major number 195 -> 196
#   exported symbols     nvUvmInterface..., nvidia_p2p_..., nv_vma_... -> the same with nvv_ in front
#   cards                every NVIDIA card       -> the Tesla V100 only
# and puts barlink.patch on top. nvidia-modeset and nvidia-drm are left out: these cards have no display output.
#
# The closed part, nv-kernel.o_binary, stays as it is; it neither defines nor uses one of these names (check.sh looks). Nothing is loaded or installed here.
# Every line that is to be changed has to be there: with a driver whose source has moved on the script ends instead of leaving half of the names.
set -euo pipefail
here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
die() { echo "rename.sh: $*" >&2; exit 1; }
[ $# = 2 ] || die "usage: rename.sh <the folder 'kernel' of the unpacked driver> <new folder>"
src=$(readlink -f "$1") dst=$2
[ -s "$src/nvidia/nv-kernel.o_binary" ] || die "$src is not the source part of the closed driver: nvidia/nv-kernel.o_binary is missing"
[ ! -e "$dst" ] || die "$dst is there already"
mkdir -p "$dst"
tar -C "$src" --exclude=./nvidia-drm --exclude=./nvidia-modeset --exclude=./nvidia-peermem --exclude=./conftest --exclude=./Module.symvers --exclude=./modules.order --exclude=./nv_compiler.h \
  --exclude='*.o' --exclude='*.ko' --exclude='*.cmd' --exclude='*.mod' --exclude='*.mod.c' -cf - . | tar -C "$dst" -xf -
cd "$dst"

# change <file> <pattern> <replacement>: every place that matches, at least one has to
change() { grep -qE -- "$2" "$1" || die "$1 has nothing that looks like: $2 (known to work: 580.196.07)"; sed -i -E "s@$2@$3@g" "$1"; }

change nvidia/nvidia.Kbuild            '^obj-m \+= nvidia\.o'                 'obj-m += nvidia_v.o'
change nvidia/nvidia.Kbuild            '^nvidia-y'                            'nvidia_v-y'
change nvidia-uvm/nvidia-uvm.Kbuild    '^obj-m \+= nvidia-uvm\.o'             'obj-m += nvidia_v-uvm.o'
change nvidia-uvm/nvidia-uvm.Kbuild    '^nvidia-uvm-y'                        'nvidia_v-uvm-y'
change common/inc/nv-linux.h           '(define MODULE_BASE_NAME) "nvidia"'   '\1 "nvidia_v"'
change common/inc/nv-chardev-numbers.h '(define NV_MAJOR_DEVICE_NUMBER +)195' '\1196'
change nvidia/nv.c                     '_cdev, "nvidia", '                    '_cdev, "nvidia_v", '
change nvidia/nv.c                     '_cdev, "nvidiactl", '                 '_cdev, "nvidia_vctl", '
change nvidia/nv-caps.c                '"/driver/nvidia/'                     '"/driver/nvidia_v/'
change nvidia/nv-caps.c                '"/driver/nvidia-nvlink/'              '"/driver/nvidia_v-nvlink/'
change nvidia/nv-caps.c                '"driver/nvidia-caps"'                 '"driver/nvidia_v-caps"'
change nvidia/nv-caps.c                '"nvidia-caps"'                        '"nvidia_v-caps"'
change nvidia/nv-caps-imex.c           '"nvidia-caps-imex-channels"'          '"nvidia_v-caps-imex-channels"'
change nvidia/nvlink_linux.c           '"driver/nvidia-nvlink"'               '"driver/nvidia_v-nvlink"'
change nvidia/nvlink_linux.h           '"nvidia-nvlink"'                      '"nvidia_v-nvlink"'
change nvidia/procfs_nvswitch.c        '"driver/nvidia-nvswitch"'             '"driver/nvidia_v-nvswitch"'
change nvidia/export_nvswitch.h        '"nvidia-nvswitch"'                    '"nvidia_v-nvswitch"'
change nvidia-uvm/uvm.c                '"nvidia-uvm"'                         '"nvidia_v-uvm"'
change nvidia-uvm/uvm_procfs.c         '"driver/nvidia-uvm"'                  '"driver/nvidia_v-uvm"'
change nvidia-uvm/uvm_linux.h          '"nvidia-uvm: "'                       '"nvidia_v-uvm: "'
# names of memory caches: kernels that do not merge caches (Fedora, Arch, slab_nomerge) refuse a second one of the same name
change nvidia-uvm/uvm_va_space.c       'NV_KMEM_CACHE_CREATE\("uvm_'          'NV_KMEM_CACHE_CREATE("nvv_uvm_'
sed -i -E 's@NV_KMEM_CACHE_CREATE\("uvm_@NV_KMEM_CACHE_CREATE("nvv_uvm_@' nvidia-uvm/*.c
change nvidia-uvm/uvm_pmm_gpu.c        '"(uvm_gpu_chunk_|pma_address_batch)'  '"nvv_\1'

# the cards: Tesla V100 (SXM2 and PCIe, 16 and 32 GB). And no alias, so that no other card ever calls this module in
change nvidia/nv-pci-table.c '^MODULE_DEVICE_TABLE\(pci, nv_module_device_table\);' '/* no alias: nvidia-v-load.sh loads this module */'
grep -q '^struct pci_device_id nv_pci_table\[\] = {$' nvidia/nv-pci-table.c || die "nvidia/nv-pci-table.c has no nv_pci_table"
awk '
  /^struct pci_device_id nv_pci_table\[\] = \{$/ {
    print; skip = 1
    n = split("0x1db1 0x1db4 0x1db5 0x1db6", id, " ")
    for (i = 1; i <= n; i++) printf "    { PCI_DEVICE(PCI_VENDOR_ID_NVIDIA, %s) },\n", id[i]
    print "    { }"
  }
  skip && /^\};$/ { skip = 0 }
  !skip { print }
' nvidia/nv-pci-table.c >nv-pci-table.new
cat nv-pci-table.new >nvidia/nv-pci-table.c
rm nv-pci-table.new

# the symbols both drivers export: a header with their second names, which every file reads first
symbols=$(grep -rhoE '\b(NV_)?EXPORT_SYMBOL(_GPL)?\( *(nvUvm|nvidia_|nv_vma_)[A-Za-z0-9_]+' nvidia nvidia-uvm --include='*.c' | sed -E 's/.*\( *//' | sort -u)
[ "$(wc -l <<<"$symbols")" -gt 50 ] || die "too few exported symbols found"
{ echo "/* fLLiper, tools/v100_driver/rename.sh: the symbols another NVIDIA driver exports as well, under a name of their own */"; sed 's/.*/#define & nvv_&/' <<<"$symbols"; } >common/inc/nvv_rename.h
# shellcheck disable=SC2016
change Kbuild '^(ccflags-y \+= -I\$\(src\)/common/inc)$' '\1\nccflags-y += -include $(src)/common/inc/nvv_rename.h'

patch -p1 -s -F0 --no-backup-if-mismatch <"$here/barlink.patch" || die "barlink.patch does not fit this driver (known to work: 580.196.07)"

# NVIDIA's licence asks for a notice in every file that was changed (2.5). In a source file it goes into the first line, so that all line numbers stay
notice="Changed for fLLiper by tools/v100_driver/rename.sh: names of a second driver. Not an original NVIDIA file."
n=0
while IFS= read -r f; do
  if [ ! -e "$src/$f" ] || cmp -s "$f" "$src/$f"; then continue; fi
  case $f in *.[ch]) sed -i "1s@^@/* $notice */ @" "$f" ;; *) sed -i "1i # $notice" "$f" ;; esac
  n=$((n + 1))
done < <(find . -type f)
echo "rename.sh: $(wc -l <<<"$symbols") symbols, $n files changed in $dst"
