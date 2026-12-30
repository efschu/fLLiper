#!/bin/sh
# Docker HEALTHCHECK for both modes -- PROPOSAL 27.09. (SW, release point "healthy despite dead group").
#
# FINDING (b1 dkr27breleasedraftbar1w109270932, 27.09.): P-rank PP1 died on "W27 PP WIDTH DIVERGENCE
# REFUSED" and went into the DEBUG-HOLD (process keeps running, marker debug_hold/rc12gb1..._rank1_..._094558Z.txt).
# The HTTP side of group P kept answering /health with 200 (a 200 is only a transport fact), so
# the front returned /health 200 and Docker stayed "healthy". The first WEG2-HEALTH failure came, the
# W17 stop -- 8,5 min after the death. b23 showed the same picture.
#
# THIS VERSION checks three facts BEFORE the /health call that no 200 can explain away, and is STICKY:
# once dead means unhealthy until the end of the container (a group with a dead rank does not recover).
#   1. Marker /tmp/flliper/hc_dead (previous finding of this run)
#   2. DEBUG-HOLD marker of a rank of this run in $SGLANG_DEBUG_HOLD_DIR
#   3. named stop or process_alive=False in the boot logs of THIS day (incremental from saved offset)
# After that as before: front-/health (200 only if both groups 200 and state != STOP, front.py handle_health).
#
# Pattern ONLY named stops. NO bare REFUSED ('#915 PREFETCH REFUSED reason=too_short' is harmless), NO
# bare SPLIT ('FI-GRAPH-SPLIT off' is harmless).
# Testable without container: HC_STATE (otherwise /tmp/flliper), HC_EVIDENCE, HC_CURL (otherwise curl).
HC_STATE=${HC_STATE:-/tmp/flliper}
HC_EVIDENCE=${HC_EVIDENCE:-${SGLANG_WEG2_EVIDENCE_DIR:-${FLLIPER_PDFLIP_EVIDENCE_DIR:-/var/lib/flliper/evidence}}}
HC_CURL=${HC_CURL:-curl}
# ONLY fatal, because the finding is sticky: NO 'Traceback' and NO 'CUDA out of memory' --
# both also occur in caught paths (logger.exception, OOM retry during graph capture); one wrong sticky
# unhealthy would shoot down a healthy server with a restart policy. The deadly scheduler path is called
# 'Scheduler hit an exception' (the traceback is below).
# No bare 'W27 ' (27.09. false alarm: the explanation line "WEG2-LAUNCH ... #1245 ARMED ... W27 ..." matched it; the real
# W27-Stop means '... W27 PP WIDTH DIVERGENCE REFUSED' and falls under 'DIVERGENCE REFUSED'). WEG2-LAUNCH rows are
# Launcher prose and are filtered out before the pattern (HC_SKIP).
# 28.09. PA: all patterns in both notations (sglang/weg2 and flliper/pdflip), RENAME_PLAN 8.7-1.
# 28.09.: Flip deadlock class (seen with NF rc12z4) only with full name -- 'W109' alone, Weg2VisionTimeout share it
# and Weg2PhaseFootprintBootCollision, 'W126' also appears in prose.
HC_RE='DIVERGENCE REFUSED|DIGEST MISMATCH|LIVELOCK REFUSED|#791b|SPLIT refused|ADMISSION SPLIT|Scheduler hit an exception|DEBUG-HOLD rank=|process_alive=False|(WEG2|PDFLIP) STOP |W109 (Weg2|PdFlip)XchgCreditCycleRefused|W121 (Weg2Flip|PdFlip)PeerLegAborted|W126 (Weg2|PdFlip)WakeCreditCycle'
# 12.10. NF finding (durability state int24f, front.log): the INFO explanation line 'WEG2-FLIP-ORDER epoch=.. src=..' carries in
# its model prose 'W126 Weg2WakeCreditCycle (model: credit order: ...)' and made a healthy server stickily unhealthy
# (FailingStreak 624). Same class as WEG2-LAUNCH 27.09.: flip-order prose gets filtered out before the pattern.
HC_SKIP='(WEG2|PDFLIP)-LAUNCH|(WEG2|PDFLIP)-FLIP-ORDER'

dead() {  # $1 = reason; store persistently, output, unhealthy
  mkdir -p "$HC_STATE" 2>/dev/null
  [ -s "$HC_STATE/hc_dead" ] || printf '%s\n' "$1" > "$HC_STATE/hc_dead"
  echo "unhealthy: $(head -1 "$HC_STATE/hc_dead")"
  exit 1
}

if [ "${MODE:-server}" = "weg2" ] || [ "${MODE:-server}" = "pdflip" ]; then
  [ -s "$HC_STATE/hc_dead" ] && dead "$(head -1 "$HC_STATE/hc_dead")"
  # 2. DEBUG-HOLD: a holding rank is a dead rank, even if its process is alive.
  # Duplicate name (RENAME_PLAN 8.7-1): a renamed CONTAINER_ENV carries FLLIPER_DEBUG_HOLD_*.
  HC_HOLD_DIR=${SGLANG_DEBUG_HOLD_DIR:-${FLLIPER_DEBUG_HOLD_DIR:-}}; HC_HOLD_TAG=${SGLANG_DEBUG_HOLD_TAG:-${FLLIPER_DEBUG_HOLD_TAG:-}}
  if [ -n "$HC_HOLD_DIR" ] && [ -d "$HC_HOLD_DIR" ]; then
    for m in "$HC_HOLD_DIR/$HC_HOLD_TAG"*_rank*.txt; do
      [ -f "$m" ] || continue
      # only markers of this container run (younger than the entrypoint's start stamp, if present)
      if [ -e "$HC_STATE/serve_port" ] && [ ! "$m" -nt "$HC_STATE/serve_port" ]; then continue; fi
      dead "DEBUG-HOLD $(basename "$m")"
    done
  fi
  # 3. Logs of this tag, only new bytes (offset per file in $HC_STATE/hc_off.<name>).
  # the tag of this run: FLLIPER_BOOT_TAG; the old product spelling of a start from before the rename (docker run -e) is the fallback
  HC_TAG=${FLLIPER_BOOT_TAG:-${HTSGLANG_TAG:-}}
  if [ -n "$HC_TAG" ]; then
    for f in "$HC_EVIDENCE"/boot_weg2_"$HC_TAG"_*.log "$HC_EVIDENCE"/boot_pdflip_"$HC_TAG"_*.log; do
      [ -f "$f" ] || continue
      case "$f" in *.P.log|*.D.log|*.front.log) ;; *) continue ;; esac
      o=$(cat "$HC_STATE/hc_off.$(basename "$f")" 2>/dev/null || echo 0)
      case "$o" in *[!0-9]*|"") o=0 ;; esac
      n=$(wc -c < "$f")
      [ "$n" -lt "$o" ] && o=0   # File newly created
      hit=$(tail -c +"$((o + 1))" "$f" 2>/dev/null | grep -a -v -E "$HC_SKIP" | grep -a -m1 -E "$HC_RE" | cut -c1-200)
      mkdir -p "$HC_STATE" 2>/dev/null; echo "$n" > "$HC_STATE/hc_off.$(basename "$f")"
      [ -n "$hit" ] && dead "$(basename "$f"): $hit"
    done
  fi
  P=$(cat "$HC_STATE/serve_port" 2>/dev/null || echo 30030)
  case "$P" in *[!0-9]*|"") P=30030 ;; esac
  [ -r "$HC_STATE/stand" ] && echo "stand $(cat "$HC_STATE/stand")"
  # Map curl codes (22, 28, ...) to 1: Docker only knows 0/1, 2 is reserved.
  $HC_CURL -fsS -m 8 -o /dev/null "http://127.0.0.1:${P}/health" || exit 1
  exit 0
fi
$HC_CURL -fsS -m 8 -o /dev/null "http://127.0.0.1:${PORT:-30000}/health" || exit 1
exit 0
