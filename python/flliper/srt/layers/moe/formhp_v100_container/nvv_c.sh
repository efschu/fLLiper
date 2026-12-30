#!/bin/bash
# nvv_c.sh -- container counterpart of host:/usr/local/bin/nvv (formhp-v100inct-1109).
#
# Same semantics as nvv: run ONE command against the SECOND NVIDIA driver (580 "nvidia_v", Tesla V100) in a PRIVATE mount
# namespace in which the nvidia_v nodes sit on the standard paths the 580 libcuda/NVML open (/dev/nvidiaN, /dev/nvidiactl,
# /dev/nvidia-uvm(-tools), /proc/driver/nvidia). The 595 nodes of the container (5090/3080 of the host rank) stay untouched for
# every other process of the container: the binds live only in the namespace of this command (unshare -m --propagation private).
# exec all the way down -> the PID of the caller's `nvv_c.sh ... &` IS the PID of the command (as nvv: $! = Python PID).
#
# Needs in the container (docker run): --device for every /dev/nvidia_v* node used below,
# the 580 user space mounted at its HOST path /root/nvidia-v580 (libv symlinks are absolute), CAP_SYS_ADMIN + a mount-permitting
# AppArmor profile (the NF container has both already: apparmor=unconfined for barlink resource1_wc, SYS_ADMIN for IoMemory).
# Differences to nvv: no sudo; module check via /proc/modules (no lsmod in the image); a target that is missing in the container
# is created where nvv did it too (/dev/nvidiaN) plus the EMPTY directory /dev/nvidia-caps: the container has none, and the 580
# NVML without its caps nodes fails "GPU access blocked by the operating system" (probe 09.11.: it mkdirs /dev/nvidia-caps in the
# SHARED container /dev by itself and then tries nodes with the 595 major from /proc/devices, which the device cgroup refuses).
# nvv_c creates that same empty directory first and binds /dev/nvidia_v-caps (503:1/2, --device) onto it in the private namespace,
# so the 580 library finds its own nodes and creates nothing; the 595 processes see only the empty directory the library would
# have left anyway. The library opens a cap node through /dev/char/<major>:<minor> (major of "nvidia-caps" from the GLOBAL
# /proc/devices = the 595 one, 508), a symlink it creates itself -> ../nvidia-caps/nvidia-capN (probe 09.11.: without /dev/char the
# symlink fails ENOENT and NVML stops with "blocked by the operating system"; the host has /dev/char, there it resolves through
# nvv's bind to the 503 node). nvv_c gives it a PRIVATE tmpfs on /dev/char (mountpoint = an empty /dev/char, created once in the
# shared /dev), so those symlinks never reach the 595 processes.
[ $# -ge 1 ] || { echo "usage: nvv_c.sh <command> [args]  (e.g. nvv_c.sh nvidia-smi -L)" >&2; exit 2; }
V=${NVV_C_ROOT:-/root/nvidia-v580}
P=${NVV_C_PKG:-$V/NVIDIA-Linux-x86_64-580.196.07}; L=${NVV_C_LIBDIR:-$V/libv}
[ "$(id -u)" = 0 ] || { echo "nvv_c: needs root (bind mounts in a private mount namespace)" >&2; exit 1; }
grep -q '^nvidia_v ' /proc/modules 2>/dev/null || { echo "nvv_c: module nvidia_v not loaded on the host (systemctl start nvidia-v)" >&2; exit 1; }
for n in /dev/nvidia_vctl /dev/nvidia_v-uvm /dev/nvidia_v-uvm-tools /dev/nvidia_v-caps/nvidia-cap1 /dev/nvidia_v-caps/nvidia-cap2; do
  [ -c "$n" ] || { echo "nvv_c: $n missing in the container (docker run --device $n)" >&2; exit 1; }
done
ls /dev/nvidia_v[0-9]* >/dev/null 2>&1 || { echo "nvv_c: no /dev/nvidia_vN in the container (docker run --device /dev/nvidia_vN)" >&2; exit 1; }
[ -d /proc/driver/nvidia_v ] || { echo "nvv_c: /proc/driver/nvidia_v not visible in the container" >&2; exit 1; }
[ -x "$P/nvidia-smi" ] && [ -e "$L/libcuda.so.1" ] || { echo "nvv_c: 580 user space missing ($P/nvidia-smi, $L/libcuda.so.1 -- mount -v /root/nvidia-v580:/root/nvidia-v580:ro)" >&2; exit 1; }
exec unshare -m --propagation private bash -c '
set -e
P=$1 L=$2; shift 2
n=0; for f in /dev/nvidia_v[0-9]*; do i=${f#/dev/nvidia_v}; [ -e /dev/nvidia$i ] || touch /dev/nvidia$i; mount --bind $f /dev/nvidia$i; n=$((n+1)); done
# 595 nodes without a V100 counterpart: hidden, else libcuda 580 counts them
for f in /dev/nvidia[0-9]*; do i=${f#/dev/nvidia}; [ -e /dev/nvidia_v$i ] || mount --bind /dev/null $f; done
mount --bind /dev/nvidia_vctl /dev/nvidiactl
mount --bind /dev/nvidia_v-uvm /dev/nvidia-uvm; mount --bind /dev/nvidia_v-uvm-tools /dev/nvidia-uvm-tools
[ -d /dev/nvidia-caps ] || mkdir /dev/nvidia-caps; mount --bind /dev/nvidia_v-caps /dev/nvidia-caps
[ -d /dev/char ] || mkdir /dev/char; mount -t tmpfs -o mode=0755,size=64k nvv_c_char /dev/char
# /proc/driver/nvidia in the container is the toolkit'"'"'s tmpfs view of the 595 driver; in this namespace it shows the 580 one
mount --bind /proc/driver/nvidia_v /proc/driver/nvidia
export LD_LIBRARY_PATH=$L${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# S5a (boot capture + offload): the torch_memory_saver preload hook of the V100 stage graphs -- on the final command ONLY (never on unshare / mount / this bash)
[ -n "${FLLIPER_V100_TMS_SO:-}" ] && [ -f "$FLLIPER_V100_TMS_SO" ] && export LD_PRELOAD=$FLLIPER_V100_TMS_SO
# the interpreter'"'"'s own bin directory (ninja, the venv'"'"'s tools) joins the PATH of the FINAL command only: torch.utils.cpp_extension finds ninja through PATH ("Ninja is required to load C++ extensions", boot LA5 13.11.). Not readlink: /opt/flliper/v100/bin/python is a link into miniforge, whose bin has no ninja.
case "$1" in */*) case "${1##*/}" in python|python3|python3.*) export PATH="${1%/*}:$PATH";; esac;; esac
cmd=$1; shift; [ "$cmd" = nvidia-smi ] && cmd=$P/nvidia-smi
exec "$cmd" "$@"' nvv_c "$P" "$L" "$@"
