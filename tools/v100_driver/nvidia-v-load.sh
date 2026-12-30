#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Loads the second NVIDIA driver (tools/v100_driver) and makes its device files. nvidia-v.service starts it; by hand: as root. Without a V100 in the machine it does nothing.
set -uo pipefail
ROOT=${HOST_ROOT:-}                               # the tests put a /sys, /proc and /dev of their own below a directory
HOME_DIR=${NVIDIA_V_DIR:-$ROOT/usr/local/lib/nvidia-v}
LATCH=$ROOT/var/lib/nvidia-v/loading
say() { echo "nvidia-v: $*"; }
die() { say "$*" >&2; exit 1; }
loaded() { grep -q "^$1 " "$ROOT/proc/modules"; }
major() { awk -v name="$1" '/^Block/ { exit } $2 == name { print $1; exit }' "$ROOT/proc/devices"; }
driver() { basename "$(readlink "$ROOT/sys/bus/pci/devices/$1/driver" 2>/dev/null || echo none)"; }
# node <name> <major> <minor> <mode>: a device file, made anew when its numbers are others than they should be
node() {
  local f=$ROOT/dev/$1
  if [ -c "$f" ] && [ "$(stat -c %t:%T "$f")" = "$(printf '%x:%x' "$2" "$3")" ]; then return 0; fi
  rm -f "$f"
  mknod -m "$4" "$f" c "$2" "$3" || say "cannot make $f"
}

cards=()
for d in "$ROOT"/sys/bus/pci/devices/*; do
  [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] || continue
  case $(cat "$d/device") in 0x1db1 | 0x1db4 | 0x1db5 | 0x1db6) cards+=("${d##*/}") ;; esac
done
((${#cards[@]})) || { say "no Tesla V100 in this machine, nothing to do"; exit 0; }

if ! loaded nvidia_v || ! loaded nvidia_v_uvm; then
  modules=$HOME_DIR/modules/$(uname -r)
  [ -s "$modules/nvidia_v.ko" ] && [ -s "$modules/nvidia_v-uvm.ko" ] || die "there are no modules for kernel $(uname -r) in $HOME_DIR: build.sh and install.sh once more"
  taken=$(awk '/^Block/ { exit } $1 == 196 && $2 !~ /^nvidia_v/ { print $2; exit }' "$ROOT/proc/devices")
  [ -z "$taken" ] || die "the major number 196 belongs to $taken already"
  # the file stays only when the machine goes down while the driver comes up: the next start then leaves the driver out instead of going down again
  [ ! -e "$LATCH" ] || die "the machine went down while this driver was being loaded. It stays out until $LATCH is removed"
  for c in "${cards[@]}"; do
    case $(driver "$c") in none | nvidia_v) echo nvidia_v >"$ROOT/sys/bus/pci/devices/$c/driver_override" ;; *) say "the V100 at $c is held by $(driver "$c"), it stays there" ;; esac
  done
  mkdir -p "${LATCH%/*}" && : >"$LATCH" && sync
  for m in $(modinfo -F depends "$modules/nvidia_v.ko" | tr , ' '); do modprobe "$m"; done
  # PeerMappingOverride: programs without root may register another card's memory window. ModifyDeviceFiles=0: the first driver's nvidia-modprobe would make these files with its own numbers
  loaded nvidia_v || insmod "$modules/nvidia_v.ko" NVreg_ModifyDeviceFiles=0 NVreg_RegistryDwords=PeerMappingOverride=1 || { rm -f "$LATCH"; die "nvidia_v does not load, see dmesg"; }
  loaded nvidia_v_uvm || insmod "$modules/nvidia_v-uvm.ko" || { rm -f "$LATCH"; die "nvidia_v-uvm does not load, see dmesg"; }
  rm -f "$LATCH"
fi

n=0
for c in "${cards[@]}"; do
  minor=$(sed -n 's/^Device Minor:[[:space:]]*//p' "$ROOT/proc/driver/nvidia_v/gpus/$c/information" 2>/dev/null)
  [ -n "$minor" ] || { say "the V100 at $c did not come up, see dmesg"; continue; }
  node "nvidia_v$minor" 196 "$minor" 666
  say "$c is /dev/nvidia_v$minor"
  n=$((n + 1))
done
node nvidia_vctl 196 255 666
uvm=$(major nvidia_v-uvm)
if [ -n "$uvm" ]; then node nvidia_v-uvm "$uvm" 0 666; node nvidia_v-uvm-tools "$uvm" 1 666; fi
# NVML asks for these two, they carry numbers of their own
caps=$(major nvidia_v-caps)
mkdir -p "$ROOT/dev/nvidia_v-caps"
for f in config monitor; do
  i=$ROOT/proc/driver/nvidia_v/capabilities/mig/$f
  minor=$(sed -n 's/^DeviceFileMinor:[[:space:]]*//p' "$i" 2>/dev/null) mode=$(sed -n 's/^DeviceFileMode:[[:space:]]*//p' "$i" 2>/dev/null)
  if [ -n "$caps" ] && [ -n "$minor" ]; then node "nvidia_v-caps/nvidia-cap$minor" "$caps" "$minor" "$(printf %o "${mode:-256}")"; fi
done
say "$n of ${#cards[@]} V100 ready"
[ "$n" -gt 0 ]
