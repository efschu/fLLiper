#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# host_ledger_preflight.sh <log>: run by the launcher (srt/pdflip/launcher.py) before a start of the two groups. It writes down who holds the host's memory and how often the kernel has ended a process
# for lack of it: that counter has no times, only its value from before says whether it was this start.
# Little free memory is a warning, the start goes on. Less than 100 GB on the disk ends it (exit 1 and a line "REFUSED: ..."): the conversations are kept there.
set -u
FLOOR_G=${FLOOR_G:-16}
OUT=${1:?usage: host_ledger_preflight.sh <log>}

avail_g=$(awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo)
disk_g=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
oom=$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events 2>/dev/null)

{
  echo "=== HOST LEDGER PREFLIGHT $(date -u +%FT%TZ) ==="
  echo "MemAvailable: ${avail_g} GiB   (floor ${FLOOR_G} GiB)"
  echo "disk free /:  ${disk_g} GiB"
  echo "oom_kill BASELINE: ${oom:-unknown}   <- compare after the start"
  echo "--- who holds the most memory (RSS, files included) ---"
  ps -eo rss,pid,comm --sort=-rss | head -12 | awk 'NR==1{print "   RSS_KB PID COMM"} NR>1{printf "%9d %7s %s\n",$1,$2,$3}'
  du -shx /tmp 2>/dev/null | awk '{print "--- /tmp holds " $1}'
} | tee "$OUT"

[ "${avail_g:-0}" -ge "$FLOOR_G" ] || echo "WARN: MemAvailable ${avail_g} GiB is under ${FLOOR_G} GiB, the start goes on: if the memory runs out, the kernel ends the server first (oom_score_adj)" | tee -a "$OUT"
if [ "${disk_g:-0}" -lt 100 ]; then
  echo "REFUSED: only ${disk_g} GiB free on /, the kept conversations need up to 100. What earlier starts left in /tmp can go." | tee -a "$OUT"
  exit 1
fi
echo "PREFLIGHT PASS: the start may go on." | tee -a "$OUT"
