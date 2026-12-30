#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# mem_timeseries.sh <file.csv> [seconds]: a row every few seconds with what the host's memory is made of, for as long as the server runs. Started by the launcher (srt/pdflip/launcher.py), read by
# host_ledger.py. The kernel's counter says that a process was ended for lack of memory; only a series says who took it.
#   <file>.csv         /proc/meminfo in its parts (Cached counts Shmem as well, so the page cache without it is a column of its own) and the container's own memory, its peak and its kills
#   <file>.procs.csv   the server's processes and the eight largest others, anonymous memory apart from all of it
#   <file>.vmstat.csv  how well the kernel finds memory in one piece (compaction): pinning a store can stand for seconds over it. Counters go up, take differences

set -u
OUT="${1:?usage: mem_timeseries.sh OUTFILE [INTERVAL_S]}"
INT="${2:-5}"
CG=/sys/fs/cgroup
PROCOUT="${OUT%.csv}.procs.csv"
VMOUT="${OUT%.csv}.vmstat.csv"

field() { awk -v k="$1" '$1==k":"{print $2; exit}' /proc/meminfo; }

# The server's processes first, then the largest of all: another program that grows is seen as well
sample_procs() {
  local ts="$1" pid rss comm anon tag
  {
    ps -eo pid=,rss=,comm= 2>/dev/null | awk '$3 ~ /sglang|flliper|python/ {print $1, $2, $3}'
    ps -eo pid=,rss=,comm= 2>/dev/null | sort -k2 -rn | head -8 | awk '{print $1, $2, $3}'
  } | sort -u -k1,1n | while read -r pid rss comm; do
    [ -r "/proc/$pid/status" ] || continue
    anon=$(awk '/^RssAnon:/{print $2; exit}' "/proc/$pid/status" 2>/dev/null)
    # ps cuts a name after 15 characters (flliper::schedu)
    case "$comm" in *sglang*|*flliper*) tag=serving ;; *) tag=other ;; esac
    printf '%s,%s,%s,%s,%s,%s\n' "$ts" "$pid" "$comm" "${rss:-}" "${anon:-}" "$tag" >> "$PROCOUT"
  done
}

if [ ! -s "$PROCOUT" ]; then
  echo "ts_utc,pid,comm,rss_kb,rss_anon_kb,tag" > "$PROCOUT"
fi

if [ ! -s "$VMOUT" ]; then
  echo "ts_utc,compact_stall,compact_fail,pgmigrate_fail,compact_migrate_scanned,buddy_normal_ge9,buddy_normal_free_kb" > "$VMOUT"
fi

sample_vmstat() {
  local ts="$1" vm bud
  vm=$(awk '$1=="compact_stall"{a=$2} $1=="compact_fail"{b=$2} $1=="pgmigrate_fail"{c=$2}
            $1=="compact_migrate_scanned"{d=$2} END{printf "%s,%s,%s,%s", a, b, c, d}' /proc/vmstat 2>/dev/null)
  # buddyinfo: "Node 0, zone   Normal  c0 .. c10" -> $5 is order 0, $13 order 8, $14 order 9, $15 order 10
  bud=$(awk '$4=="Normal"{ge9+=$14+$15; for(i=5;i<=NF;i++) kb+=$i*4*2^(i-5)} END{printf "%d,%d", ge9, kb}' \
        /proc/buddyinfo 2>/dev/null)
  printf '%s,%s,%s\n' "$ts" "${vm:-,,,}" "${bud:-,}" >> "$VMOUT"
}

if [ ! -s "$OUT" ]; then
  echo "ts_utc,mem_total_kb,mem_free_kb,mem_available_kb,cached_kb,buffers_kb,shmem_kb,anon_kb,mlocked_kb,pagecache_ex_shmem_kb,cg_current_b,cg_peak_b,oom_kill" > "$OUT"
fi

while :; do
  now=$(date -u +%FT%TZ)
  sample_procs "$now"
  sample_vmstat "$now"
  cached=$(field Cached); shmem=$(field Shmem)
  pc=$(( ${cached:-0} - ${shmem:-0} ))
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$now" \
    "$(field MemTotal)" "$(field MemFree)" "$(field MemAvailable)" \
    "${cached:-}" "$(field Buffers)" "${shmem:-}" \
    "$(field AnonPages)" "$(field Mlocked)" "$pc" \
    "$(cat $CG/memory.current 2>/dev/null || echo)" \
    "$(cat $CG/memory.peak 2>/dev/null || echo)" \
    "$(awk '/^oom_kill /{print $2}' $CG/memory.events 2>/dev/null || echo)" \
    >> "$OUT"
  sleep "$INT"
done
