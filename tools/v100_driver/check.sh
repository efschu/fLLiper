#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# check.sh <folder with the built modules> <the folder "kernel" of the unpacked driver> <kernel version>
# Can these modules stand beside another NVIDIA driver? Reads the files only, loads nothing. Ends with 1 when one of the points fails.
set -uo pipefail
new=${1:?folder with the built modules} old=${2:?folder kernel of the unpacked driver} kernel=${3:?kernel version}
m=$new/nvidia_v.ko u=$new/nvidia_v-uvm.ko closed=nvidia/nv-kernel.o_binary failed=0
point() { if [ -z "$2" ]; then echo "ok    $1"; else echo "FAIL  $1: $2"; failed=1; fi; }
exports() { nm "$1" | sed -n 's/^.* __ksymtab_//p' | sort -u; }
for f in "$m" "$u" "$new/$closed" "$old/$closed"; do [ -s "$f" ] || { echo "check.sh: $f is missing" >&2; exit 1; }; done

point "the closed part is NVIDIA's own" "$(cmp "$new/$closed" "$old/$closed" 2>&1)"
names=$(sed -n 's/^#define \([A-Za-z0-9_]*\) nvv_.*/\1/p' "$new/common/inc/nvv_rename.h")
point "the closed part neither defines nor uses a renamed symbol" "$(nm "$new/$closed" 2>/dev/null | awk '{ print $NF }' | sort -u | comm -12 - <(sort -u <<<"$names") | head -n 5 | xargs)"
for f in "$m nvidia_v" "$u nvidia_v_uvm"; do
  read -r f name <<<"$f"
  point "$name: name" "$([ "$(modinfo -F name "$f")" = "$name" ] || modinfo -F name "$f")"
  point "$name: built for $kernel" "$([ "$(modinfo -F vermagic "$f" | cut -d' ' -f1)" = "$kernel" ] || modinfo -F vermagic "$f")"
  point "$name: calls for no card by itself" "$(modinfo -F alias "$f" | grep '^pci:' | head -n 3 | xargs)"
done
point "every exported symbol has its second name" "$(exports "$m" | grep -v '^nvv_' | head -n 5 | xargs)"
point "there are exported symbols" "$([ "$(exports "$m" | wc -l)" -gt 50 ] || echo "only $(exports "$m" | wc -l)")"
point "nvidia_v-uvm asks nvidia_v for them, not the other driver" "$(nm -u "$u" | awk '{ print $NF }' | sort -u | comm -12 - <(sort -u <<<"$names") | head -n 5 | xargs)"
# what is left of the old names in the modules, without what the closed part says to itself in its own messages
left='nvidia|nvidiactl|nvidia-uvm|nvidia-caps|nvidia-caps-imex-channels|nvidia-nvlink|nvidia-nvswitch|/?driver/nvidia([-/].*)?'
t=$(mktemp -d) || exit 1
trap 'rm -rf "$t"' EXIT
strip --strip-debug -o "$t/closed" "$new/$closed" && strings "$t/closed" | sort -u >"$t/closed.txt"
for f in "$m" "$u"; do
  strip --strip-debug -o "$t/module" "$f"
  point "$(basename "$f"): none of the old names is left" "$(strings "$t/module" | sort -u | comm -23 - "$t/closed.txt" | grep -xE "$left" | head -n 5 | xargs)"
done
if first=$(modinfo -k "$kernel" -n nvidia 2>/dev/null) && [ -s "$first" ]; then
  case $first in *.zst) zstd -qdc "$first" >"$t/first.ko" ;; *.xz) xz -dc "$first" >"$t/first.ko" ;; *.gz) gzip -dc "$first" >"$t/first.ko" ;; *) cat "$first" >"$t/first.ko" ;; esac
  point "no symbol in common with the driver that is installed ($(modinfo -F version "$first"))" "$(comm -12 <(exports "$m") <(exports "$t/first.ko") | head -n 5 | xargs)"
fi
exit $failed
