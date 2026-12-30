#!/bin/bash
# v100_init.sh -- entrypoint of the NF container when the two V100 peers run INSIDE it (formhp-v100inct-1109).
#
# Before: start5karten.sh started the peers as HOST processes under host:nvv (pid file, host /var/log), then the container;
# a docker restart brought the container back WITHOUT peers (the watcher had to stop it). Now ONE process tree in ONE container:
#   docker-init (tini, --init) -> v100_init.sh (this) -> peers (own sessions, under nvv_c.sh) + drei_init.sh -> entrypoint -> ranks
#
# Order (the handshake works as before: the peer waits for its handshake file, so it starts BEFORE the host):
#   1. preflight (nvv_c, V100 python, peer script) -- a static fault refuses with rc 0 (no docker restart loop on a config error)
#   2. stale handshake/reply/board/swaps files of the shm dir removed by exact name, only what no process holds open (start5karten)
#   3. the V100 must be EMPTY (memory.used < DREI_V100_EMPTY_MIB, waited <= DREI_V100_EMPTY_WAIT_S; else rc 1 = docker retries)
#   4. the peers: `setsid nvv_c.sh <v100 python> -I <v100_rank.py> --shm-dir --rank --bdf --wait-s` (v100_rank.py = the one flliper tree under
#      the V100 python, then the peer; emergency path DREI_V100_SCRIPT=<...>/formhp_v100_peer.py = the old direct start), clean env (env -i: the peer saw
#      no container variables as a host process either; deliberate peer switches go in DREI_V100_PEER_ENV), log into the evidence
#      volume; alive after DREI_V100_ALIVE_S or rc 1
#   5. drei_init.sh (unchanged, /opt/drei/init.sh) as a child with the container's arguments
# Supervision (event-driven: `wait -n` on host + peers, no poll while serving):
#   - a peer dies (any rc) while the host runs -> named line, TERM to drei_init (it TERMs the entrypoint group = orderly host stop);
#     after DREI_V100_HOST_STOP_S every remaining host process gets KILL; then rc 1 -> docker on-failure restarts the WHOLE
#     5-card form (peers included) -- no hang on windows of a dead peer
#   - docker stop (TERM to this script from tini) -> TERM to drei_init; the peers keep serving until the host is gone. The host gets
#     DREI_V100_TERM_HOST_S (25) for its orderly stop, then every remaining host process gets KILL (review-v100inct-1109: the
#     starters stop with `docker stop -t 30`, and the host mostly did not end within those 30 s -- 09.11.: 32, 32, 31 s, once 26 s;
#     without an own deadline docker's SIGKILL took host AND peers at once = the order of 82dfdc4e1 lost. With it the host is gone
#     first even under -t 30; -t >= 45 leaves the peers their whole exit/TERM/KILL sequence)
# Teardown (the PEER-TERM-HOLD order of 82dfdc4e1, now owned by the starter instead of a signal hold): the host's GPU work ends
# first -- drei_init returned AND no host process holds a 595 device file (/dev/nvidia*, nvidia-uvm, caps; majors from /proc/devices;
# host process = carries this start's DREI_V100_HOST_TOKEN, see scan(); waited <= DREI_V100_HOST_GONE_S, stragglers then KILLed and
# named) -- then the peers get DREI_V100_PEER_EXIT_S to
# end by themselves (the board shows the host exited / its shutdown record), then TERM to their session, DREI_V100_PEER_KILL_S
# later KILL. Exit code: docker stop -> drei_init's; peer death -> 1; otherwise drei_init's (1 = death -> restart, 0 = BOOT FAIL
# on purpose -> none).
# DREI_V100_PEERS empty -> exec drei_init.sh exactly as before (3-card boots, the old host-peer emergency path).
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"   # bash only (arrays, declare -A, BASH_SOURCE): never a silent half-run under sh (review S1 B5)
set -u
EVD=${DREI_V100_LOG_DIR:-${FLLIPER_PDFLIP_EVIDENCE_DIR:-/var/lib/htsglang/evidence}/v100-peer}
STAMP=$(date -u +%m%d_%H%M%S)
INIT=${DREI_V100_INIT:-/opt/drei/init.sh}
PEERS=${DREI_V100_PEERS:-}
[ -n "$PEERS" ] || exec "$INIT" "$@"

# ONE source tree, also for the start scripts (plan "ein Code"): this script runs FROM the tree it belongs to (the image's
# /opt/flliper/src-nf or a worktree's python/ mounted into the container) -- nvv_c.sh (same directory), v100_rank.py and the peer come from THAT
# tree, no second copy under /opt/drei. HERE = the directory of this file (symlinks resolved); the DREI_V100_* variables still override.
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
NVV=${DREI_V100_NVV:-$HERE/nvv_c.sh}
V100_HOME=${FLLIPER_V100_HOME:-/opt/flliper/v100}   # the V100 cards' Python environment; the one place of these paths: formhp_v100_home.py
VPY=${DREI_V100_PY:-${FLLIPER_V100_SCHED_PYTHON:-$V100_HOME/bin/python}}
# formhp-v100rank-1109 (plan S1): the DEFAULT starts the peer through v100_rank.py -- the same flliper tree under
# the V100 interpreter (stub packages for the heavy __init__, LEAN guard, bridge_environ; then runpy of formhp_v100_peer). The OLD path
# (the peer file started directly by path, importing no flliper) stays as the named EMERGENCY path: DREI_V100_SCRIPT=<tree>/python/flliper/
# srt/layers/moe/formhp_v100_peer.py -- the START-WEG line below says which one runs.
TREE=${DREI_V100_TREE:-$(cd "$HERE/../../../../../.." && pwd)}   # .../<tree>/python/flliper/srt/layers/moe/formhp_v100_container -> <tree>
RANK_SCRIPT=$TREE/python/flliper/srt/layers/moe/formhp_v100_container/v100_rank.py
SCRIPT=${DREI_V100_SCRIPT:-$RANK_SCRIPT}
SHM=${DREI_V100_SHM_DIR:-${FLLIPER_FORMHP_SHM_DIR:-/dev/shm/flliper-formhp}}
WAIT=${DREI_V100_WAIT_S:-1200}
EMPTY_WAIT=${DREI_V100_EMPTY_WAIT_S:-60}; EMPTY_MIB=${DREI_V100_EMPTY_MIB:-64}; EMPTY_STEP=${DREI_V100_EMPTY_STEP_S:-5}
ALIVE_S=${DREI_V100_ALIVE_S:-3}
HOST_STOP_S=${DREI_V100_HOST_STOP_S:-90}; HOST_GONE_S=${DREI_V100_HOST_GONE_S:-60}; TERM_HOST_S=${DREI_V100_TERM_HOST_S:-25}
PEER_EXIT_S=${DREI_V100_PEER_EXIT_S:-10}; PEER_KILL_S=${DREI_V100_PEER_KILL_S:-5}
HOST_DEVS=${DREI_V100_HOST_DEVS:-auto}
SCANPY=${DREI_V100_SCAN_PY:-}
[ -n "$SCANPY" ] || for c in ${SGLANG_WEG2_VENV:-/opt/venv}/bin/python python3; do command -v "$c" >/dev/null 2>&1 && { SCANPY=$c; break; }; done
CUDA_CACHE=${DREI_V100_CUDA_CACHE:-/root/.cache/flliper_v100/nv-compute-cache}
TOKEN=v100init-$$-$STAMP-$RANDOM$RANDOM

mkdir -p "$EVD" 2>/dev/null
LOGF=$EVD/init-$STAMP.log; : >> "$LOGF" 2>/dev/null || LOGF=/dev/null
STATEF=$EVD/current.env
say(){ printf '[v100-init %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOGF" >&2; }

declare -A PID_OF=() LOG_OF=() ST_OF=() BDF_OF=() UUID_OF=()
RANKS=(); PIDS=()
STATE=starting; DPID=""; HRC=""; STOPPING=0; PEER_DEAD=0; BUILD_FAULT=""; TPID=""; TPID_S=""
write_state(){   # the watcher's view (host path <evidence>/v100-peer/current.env), rewritten whole on every change
  local r tmp=$STATEF.tmp$$
  { printf 'STAMP=%s\nSTATE=%q\nINIT_LOG=%s\nHOST_RC=%s\n' "$STAMP" "$STATE" "$LOGF" "${HRC:-}"
    for r in "${RANKS[@]}"; do printf 'PEER_r%s_PID=%s\nPEER_r%s_LOG=%s\nPEER_r%s_STATE=%q\n' "$r" "${PID_OF[$r]:-}" "$r" "${LOG_OF[$r]:-}" "$r" "${ST_OF[$r]:-}"; done
  } > "$tmp" 2>/dev/null && mv -f "$tmp" "$STATEF" 2>/dev/null
}
refuse(){ STATE="refused: $*"; write_state; say "V100-INIT REFUSED: $* -- container ends rc 0 (no docker restart loop on a static fault)"; exit 0; }
retry(){ STATE="retry: $*"; write_state; say "V100-INIT ABORT: $* -- container ends rc 1 (docker on-failure retries)"; exit 1; }

# scan <holders|all> <excluded session ids> : the HOST's processes = those that carry DREI_V100_HOST_TOKEN=<this start's token> in
# their environment (inherited from drei_init down to launcher, front and ranks, also when orphaned; the peers run with env -i and
# never carry it; a `docker exec` tool neither), outside the excluded sessions, pid 1, this script and the scanner.
# holders = only those with an open fd on a host-driver (595) character device (= host GPU work still alive)
scan(){
  "$SCANPY" -I - "$1" "$2" "$HOST_DEVS" "$$" "$TOKEN" <<'PY'
import os, stat, sys
mode, excl, spec, me = sys.argv[1], {int(x) for x in sys.argv[2].split(",") if x}, sys.argv[3], int(sys.argv[4])
mark = b"DREI_V100_HOST_TOKEN=" + sys.argv[5].encode()
majors, pairs = set(), set()
if spec == "auto":
    sec = None
    for line in open("/proc/devices"):
        s = line.strip()
        if s.endswith(":"):
            sec = s
            continue
        p = s.split()
        if sec == "Character devices:" and len(p) == 2 and p[1] in ("nvidia", "nvidiactl", "nvidia-modeset", "nvidia-uvm", "nvidia-caps"):
            majors.add(int(p[0]))
else:
    for tok in filter(None, spec.split(",")):
        a, _, b = tok.partition(":")
        (pairs.add((int(a), int(b))) if b else majors.add(int(a)))
skip = {1, me, os.getpid(), os.getppid()}
out = []
for d in os.listdir("/proc"):
    if not d.isdigit() or int(d) in skip:
        continue
    pid = int(d)
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        if f[0] in ("Z", "X") or int(f[3]) in excl:   # zombies hold nothing; f[3] = session id (a peer = its own session)
            continue
    except (OSError, IndexError, ValueError):
        continue
    try:
        if mark not in open(f"/proc/{pid}/environ", "rb").read().split(b"\0"):
            continue
    except OSError:
        continue
    if mode == "all":
        out.append(pid)
        continue
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        continue
    for fd in fds:
        try:
            st = os.stat(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if stat.S_ISCHR(st.st_mode) and (os.major(st.st_rdev) in majors or (os.major(st.st_rdev), os.minor(st.st_rdev)) in pairs):
            out.append(pid)
            break
print(" ".join(map(str, sorted(out))))
PY
}
peer_sids(){ local IFS=,; echo "${PIDS[*]}"; }
desc(){ local p; for p in "$@"; do printf '%s(%s) ' "$p" "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-80)"; done; }

stop_peers(){   # $1 why -- only after the host is gone
  local r p t0
  STATE="stopping peers: $1"; write_state
  t0=$(date +%s)
  while :; do
    # ${PID_OF[$r]:-}: a stop signal between two peer starts finds a rank without pid yet (set -u would end this script here)
    local alive=0; for r in "${RANKS[@]}"; do p=${PID_OF[$r]:-}; [ -n "$p" ] && kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    [ $(( $(date +%s) - t0 )) -ge "$PEER_EXIT_S" ] && break
    sleep 0.2
  done
  for r in "${RANKS[@]}"; do p=${PID_OF[$r]:-}; [ -n "$p" ] || continue
    if kill -0 "$p" 2>/dev/null; then say "V100-PEER rank $r pid $p still up ${PEER_EXIT_S}s after the host -> TERM to its session"; kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; fi
  done
  t0=$(date +%s)
  while :; do
    local alive=0; for r in "${RANKS[@]}"; do p=${PID_OF[$r]:-}; [ -n "$p" ] && kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    if [ $(( $(date +%s) - t0 )) -ge "$PEER_KILL_S" ]; then
      for r in "${RANKS[@]}"; do p=${PID_OF[$r]:-}; [ -n "$p" ] && kill -0 "$p" 2>/dev/null && { say "V100-PEER rank $r pid $p ignored TERM ${PEER_KILL_S}s -> KILL"; kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null; }; done
      break
    fi
    sleep 0.2
  done
  for r in "${RANKS[@]}"; do p=${PID_OF[$r]:-}; [ -n "$p" ] || continue
    if [ -z "${ST_OF[$r]:-}" ] || [ "${ST_OF[$r]}" = alive ]; then wait "$p" 2>/dev/null; ST_OF[$r]="stopped rc=$?"; fi
    say "V100-PEER rank $r ${ST_OF[$r]} | $(tail -n 1 "${LOG_OF[$r]}" 2>/dev/null | cut -c1-200)"
  done
  write_state
}

kill_host_hard(){   # every host process (token; drei_init, entrypoint group, orphans), never a peer: KILL
  local v; v=$(scan all "$(peer_sids)")
  [ -n "$v" ] && { say "V100-INIT host still up ${TPID_S}s after TERM -> KILL $(desc $v)"; kill -KILL $v 2>/dev/null; }
}

arm_host_deadline(){   # $1 seconds: USR1 to this script (-> kill_host_hard) unless the main loop cancels it; replaces an armed one
  [ -n "$TPID" ] && kill -- "-$TPID" 2>/dev/null
  setsid bash -c 'sleep "$1"; kill -USR1 "$2" 2>/dev/null' v100-init-deadline "$1" $$ > /dev/null 2>&1 < /dev/null & TPID=$!; TPID_S=$1
}

wait_host_gone(){   # after drei_init returned: no host process (token) may still hold a 595 device file (host GPU work)
  local t0 v; t0=$(date +%s)
  while v=$(scan holders "$(peer_sids)"); [ -n "$v" ]; do
    if [ $(( $(date +%s) - t0 )) -ge "$HOST_GONE_S" ]; then
      say "V100-INIT HOST STRAGGLER ${HOST_GONE_S}s after drei_init: $(desc $v)holds a host GPU device -> KILL, then the peers"
      kill -KILL $v 2>/dev/null; sleep 2; return 1
    fi
    sleep 0.5
  done
  say "V100-INIT host gone (no host process holds a host GPU device, $(( $(date +%s) - t0 )) s after drei_init)"
}

on_term(){
  [ "$STOPPING" = 1 ] && return
  STOPPING=1; STATE=stopping; write_state
  if [ -z "$DPID" ]; then   # stop before the host started: no host GPU work exists -> the peers (if any) go now
    say "V100-INIT stop signal before the host started -> peers stop, container ends rc 143"
    [ "${#PIDS[@]}" -gt 0 ] && stop_peers "stop before the host started"
    STATE="ended rc=143 (stopped before the host)"; write_state; exit 143
  fi
  [ -n "$HRC" ] && return   # the host has ended already: the teardown below is running, the peers follow it
  say "V100-INIT stop signal -> TERM to drei_init $DPID, KILL to every host process after ${TERM_HOST_S}s; the peers serve until the host is gone"
  kill -TERM "$DPID" 2>/dev/null
  arm_host_deadline "$TERM_HOST_S"
}
trap on_term TERM INT
trap kill_host_hard USR1

# ---- 1. preflight
[ -x "$NVV" ] || refuse "nvv_c $NVV missing/not executable (it lives next to v100_init.sh in the tree: python/flliper/srt/layers/moe/formhp_v100_container/nvv_c.sh)"
[ -x "$VPY" ] || refuse "V100 python $VPY missing (the V100 cards' Python environment: FLLIPER_V100_HOME=$V100_HOME)"
# a copy OUTSIDE a source tree (the old /opt/drei bind) has no tree to find: named, not a "//python/..." path (review S1 B5)
[ -n "${DREI_V100_SCRIPT:-}" ] || [ -n "${DREI_V100_TREE:-}" ] || [ -f "$HERE/v100_rank.py" ] || \
  refuse "v100_init.sh sits outside a source tree (HERE=$HERE, TREE=$TREE): set DREI_V100_TREE=<tree> (or run the script from <tree>/python/flliper/srt/layers/moe/formhp_v100_container/)"
[ -f "$SCRIPT" ] || refuse "peer script $SCRIPT missing"
[ -n "$SCANPY" ] || refuse "no python for the device scan (DREI_V100_SCAN_PY)"
for spec in ${PEERS//,/ }; do
  r=${spec%%@*}; b=${spec#*@}
  [[ $r =~ ^[0-9]+$ && $b =~ ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$ ]] || refuse "DREI_V100_PEERS entry '$spec' (want <rank>@<bdf>, e.g. 3@0000:14:00.0)"
  [ -n "${BDF_OF[$r]:-}" ] && refuse "DREI_V100_PEERS names rank $r twice"
  RANKS+=("$r"); BDF_OF[$r]=$b
done
PEER_FILE=$TREE/python/flliper/srt/layers/moe/formhp_v100_peer.py   # the peer itself (= $SCRIPT on the emergency path), hashed next to the entry
[ "${SCRIPT##*/}" = formhp_v100_peer.py ] && PEER_FILE=$SCRIPT
sha12(){ sha1sum "$1" 2>/dev/null | cut -c1-12; }
say "V100-INIT peers ${PEERS} script $SCRIPT ($(sha12 "$SCRIPT")) peer-file $PEER_FILE ($(sha12 "$PEER_FILE")) python $VPY shm $SHM wait ${WAIT}s log $EVD"
case "${SCRIPT##*/}" in
  v100_rank.py) say "V100-INIT START-WEG lean: $SCRIPT (one flliper tree under the V100 python: stub packages + LEAN guard, the peer runs through runpy)" ;;
  *) say "V100-INIT START-WEG NOTWEG: DREI_V100_SCRIPT=$SCRIPT starts that file directly (old path, the peer imports no flliper); the default would be $RANK_SCRIPT" ;;
esac
mkdir -p "$SHM" || refuse "shm dir $SHM cannot be created"

# ---- 2. stale files of a dead boot (start5karten order, 06.11.: peers read a dead boot's handshake)
for f in "$SHM"/formhp-detach-*.board "$SHM"/formhp-swaps-*; do
  [ -e "$f" ] || continue
  if fuser -s "$f" 2>/dev/null; then say "PREP held open, kept: $f"; else rm -f -- "$f" && say "PREP removed ${f##*/}"; fi
done
for r in "${RANKS[@]}"; do for f in "$SHM/formhp-v100-handshake-r$r.json" "$SHM/formhp-v100-reply-r$r.json"; do
  [ -e "$f" ] || continue
  if fuser -s "$f" 2>/dev/null; then say "PREP held open, kept: $f"; else rm -f -- "$f" && say "PREP removed ${f##*/}"; fi
done; done

# ---- 3. the V100 must be empty (06.11.: a seat test held 7.5 GiB while our peer started)
t0=$(date +%s)
while :; do
  q=$("$NVV" nvidia-smi --query-gpu=pci.bus_id,memory.used,uuid --format=csv,noheader,nounits 2>&1) \
    || refuse "nvv_c nvidia-smi failed: $(echo "$q" | tr '\n' ' ' | cut -c1-240)"
  used=$(echo "$q" | awk -F', *' '{s+=$2} END{print s+0}')
  [ "$used" -lt "$EMPTY_MIB" ] && break
  [ $(( $(date +%s) - t0 )) -ge "$EMPTY_WAIT" ] && retry "V100 still $used MiB used by others after ${EMPTY_WAIT}s ($(echo "$q" | tr '\n' ' ')) -- peers NOT started"
  say "PREP V100 not empty ($used MiB used by others) -- waiting"
  sleep "$EMPTY_STEP"
done
say "PREP V100 empty: $(echo "$q" | tr '\n' ' ')"

# ---- 3b. ONE card per rank (seen without it: rank 3 held a context on the card of rank 4 too -- 308 MiB there beside its 13602 MiB on its own): every V100 rank gets
# CUDA_VISIBLE_DEVICES = the UUID of ITS card, found by BDF in the namespace the peers run in (identity by UUID, never by an enumeration order). Then cuda:0 is unambiguous inside the
# rank and the first torch.cuda call (which creates the primary context of device 0 before anything sets a device) can only ever touch the rank's own card.
while IFS=, read -r _bus _used _uuid; do
  _bus=$(echo "$_bus" | tr -d ' ' | tr 'A-F' 'a-f'); _uuid=$(echo "$_uuid" | tr -d ' ')
  [ -n "$_bus" ] && [ -n "$_uuid" ] || continue
  for r in "${RANKS[@]}"; do
    _want=$(echo "${BDF_OF[$r]}" | tr 'A-F' 'a-f')
    [ "${_bus: -12}" = "${_want: -12}" ] && UUID_OF[$r]=$_uuid
  done
done <<< "$q"
for r in "${RANKS[@]}"; do
  [ -n "${UUID_OF[$r]:-}" ] || refuse "no V100 with bdf ${BDF_OF[$r]} (rank $r) in the namespace of $NVV: $(echo "$q" | tr '\n' ' ' | cut -c1-240)"
  say "PREP rank $r -> card ${BDF_OF[$r]} uuid ${UUID_OF[$r]} (CUDA_VISIBLE_DEVICES: one card per rank)"
done

# ---- 4. peers (cores like drei_init's filter, cwd = a core dir in the evidence volume; never the container's writable layer)
CORED=${FLLIPER_PDFLIP_EVIDENCE_DIR:-/var/lib/htsglang/evidence}/core/v100-peer-$STAMP
mkdir -p "$CORED" 2>/dev/null || CORED=$EVD
if [ -n "${DREI_COREDUMP_FILTER:-}" ]; then printf '%s' "$DREI_COREDUMP_FILTER" > /proc/self/coredump_filter 2>/dev/null || ulimit -S -c 0; fi
mkdir -p "$CUDA_CACHE" 2>/dev/null
# ein-code S5a (widened 10.11. after Image A 58bd33b06: the ranks 1/2 said "MEMOP off", the V100 said "MEMOP on ... 3072 memop node(s)" -- the V100 never got the
# container's FLLIPER_FORMHP_PF2B_MEMOP switch, so TP0 waited in its first prefill for peers that ran another code path (FormhpPeerDeadline)): the peer sees the SAME
# switches as the host -- EVERY FLLIPER_* variable of the container is passed through the peer's `env -i`, one "K=V" argument each (no word splitting, so a value with a
# space survives; DREI_V100_PEER_ENV below still wins for a name it sets again). Not configurable. The ONLY exceptions are NAMED here, each with its reason:
PEER_ENV_EXCLUDED=(
  FLLIPER_V100_TMS_DIR   # a path of the V100 venv: this script sets it itself from DREI_V100_TMS_DIR (TMS_ENV below); the container's own value would name another tree
  FLLIPER_V100_TMS_SO    # the same: the preload hook belongs to the V100 venv, set below
  FLLIPER_REVISION_NF    # passed explicitly on the env line (the tree's revision for the LEAN line); a second copy would only shadow it
  FLLIPER_NVCC           # the host's nvcc (CUDA 13: no sm_70); card_profile reads it for the sm86/sm120 JIT -- a V100 build must use its own toolchain (FLLIPER_V100_NVCC / the default cuda-12.8)
  FLLIPER_V100_NVCC      # the V100 toolchain is the V100 venv's choice; a container-level value would be a path of another toolkit (set it per peer with DREI_V100_PEER_ENV if wanted)
  FLLIPER_V100_CACHE     # the V100's JIT cache (sm70 objects) lives in its own directory; a shared value would mix architectures
  FLLIPER_V100_1CAT_SO_DIR  # the 1Cat extension libraries of the V100 venv (sm_70 wheel); a container value could point at a build for another architecture
)
PASS_ENV=(); PASS_NAMES=(); EXCL_SEEN=(); GL_ENV=()   # GL_ENV: set by graphlib_gate when the prebuilt library is missing (the peers then may JIT-build)
while IFS= read -r n; do
  [[ "$n" =~ ^FLLIPER_[A-Z0-9_]+$ ]] || continue
  skip=0
  for x in "${PEER_ENV_EXCLUDED[@]}"; do [ "$n" = "$x" ] && skip=1; done
  if [ "$skip" = 1 ]; then EXCL_SEEN+=("$n"); continue; fi
  PASS_ENV+=("$n=${!n}"); PASS_NAMES+=("$n")
done < <(compgen -e | sort)
EXCL_ENV=(); [ "${#EXCL_SEEN[@]}" -gt 0 ] && EXCL_ENV=("DREI_V100_ENV_EXCLUDED=$(IFS=,; echo "${EXCL_SEEN[*]}")")   # the peer names the exclusions in its own V100-ENV line
say "V100-INIT ENV passed=$(IFS=,; echo "${PASS_NAMES[*]:-none}") n=${#PASS_NAMES[@]}${EXCL_SEEN[@]+ excluded=$(IFS=,; echo "${EXCL_SEEN[*]}")}"
# S5a (boot capture + offload): torch_memory_saver for the stage graphs lives in ITS OWN directory (the V100 venv stays untouched: DREI_V100_TMS_DIR, default
# $V100_HOME/tms = the python package + the cu12 preload hook built from the SAME patched csrc as the 3080s' hook, scripts/pdflip/tms/build_tms_preload.sh
# --cuda 12). The peer's `python -I` ignores PYTHONPATH, so v100_rank.py adds the directory (FLLIPER_V100_TMS_DIR) and nvv_c.sh preloads the hook on the final
# command only (FLLIPER_V100_TMS_SO). Absent = the stage's offload capability is reported as "no vmm offload" (named), nothing else changes.
TMS_DIR=${DREI_V100_TMS_DIR:-$V100_HOME/tms}
TMS_ENV=()
if [ -d "$TMS_DIR/torch_memory_saver" ]; then
  TMS_SO=$(ls "$TMS_DIR"/torch_memory_saver_hook_mode_preload_cu12_ring_current.so "$TMS_DIR"/torch_memory_saver_hook_mode_preload_cu12*.so 2>/dev/null | head -1)
  if [ -n "$TMS_SO" ]; then TMS_ENV=("FLLIPER_V100_TMS_DIR=$TMS_DIR" "FLLIPER_V100_TMS_SO=$TMS_SO"); say "V100-INIT TMS dir=$TMS_DIR hook=$TMS_SO"
  else say "V100-INIT TMS dir=$TMS_DIR has no cu12 preload hook -- the stage's pool offload stays 'no vmm offload'"; fi
else say "V100-INIT TMS none ($TMS_DIR/torch_memory_saver missing) -- the stage's pool offload stays 'no vmm offload'"; fi
# ---- 4a. formhp-einecode B1 (review 12.11.): the PREBUILT sm70 exchange library is checked BEFORE a peer starts. The peers' environment decides where the library lives
# (FLLIPER_FORMHP_GRAPH_LIB_DIR, set through DREI_V100_PEER_ENV, or a container variable passed through); the library's file name carries the hash of the SOURCES + the sm70 nvcc, so the
# check runs in the very environment the peers get (same env -i line below: PASS_ENV, TMS_ENV, DREI_V100_PEER_ENV -- FLLIPER_V100_NVCC included -- same $VPY, same $SCRIPT = the same tree)
# and computes the hash the peers compute. A library that is missing / built from other sources / of another ABI is a WARNING (boot A1 12.11.: the refusal ended the container):
# the peers fall back to the JIT build (PREBUILT_ONLY=0 on their env line), the cure for the next boot is `v100_graphlib.sh build` on the box with CUDA 12.8. No directory configured = the
# peers build in their own /tmp (named: JIT-BUILD=0 violated).
# DREI_V100_GRAPHLIB_CHECK=0 skips the check (the peers then still load prebuilt-only: formhp_v100_peer.graphlib_prebuilt_only).
# >>> graphlib_gate
graphlib_gate(){
  local gl_dir="" kv out rc
  for kv in ${PASS_ENV[@]+"${PASS_ENV[@]}"}; do case "$kv" in FLLIPER_FORMHP_GRAPH_LIB_DIR=*) gl_dir=${kv#*=};; esac; done
  for kv in ${DREI_V100_PEER_ENV:-}; do case "$kv" in FLLIPER_FORMHP_GRAPH_LIB_DIR=*) gl_dir=${kv#*=};; esac; done   # the peers' env line has it last: it wins
  if [ -z "$gl_dir" ]; then
    say "V100-INIT GRAPHLIB none: FLLIPER_FORMHP_GRAPH_LIB_DIR is not set for the peers -> they JIT-build the sm70 exchange library in their own /tmp at the boot (JIT-BUILD=0 violated); set DREI_V100_PEER_ENV=FLLIPER_FORMHP_GRAPH_LIB_DIR=$V100_HOME/graphlib"
    return 0
  fi
  if [ "${DREI_V100_GRAPHLIB_CHECK:-1}" = 0 ]; then say "V100-INIT GRAPHLIB check OFF (DREI_V100_GRAPHLIB_CHECK=0) dir=$gl_dir"; return 0; fi
  # Review gate condition (a): THE PEERS' ENVIRONMENT -- the same `env -i` words as the peer line below (PATH / HOME / LANG, CUDA_CACHE_PATH, the passed-through FLLIPER_* variables, TMS_ENV,
  # EXCL_ENV, the GPU core-dump pair, DREI_V100_PEER_ENV) and the same entry `$NVV` (nvv_c.sh: the private mount namespace with the 580 libcuda path) before $VPY. No device is touched by
  # the check (no CUDA call is made), but the interpreter's library path and every variable the peers see are the peers'.
  local core=()
  [ "${DREI_V100_GPU_COREDUMP:-1}" != "0" ] && core=("CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1" "CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION=0" "CUDA_COREDUMP_FILE=$EVD/v100-gate-%h.%p.nvcudmp")
  # shellcheck disable=SC2086  # DREI_V100_PEER_ENV = K=V words, as on the peers' line
  out=$( cd "$CORED" 2>/dev/null; timeout "${DREI_V100_GRAPHLIB_CHECK_S:-180}" env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8 \
      PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$CUDA_CACHE" ${FLLIPER_REVISION_NF:+FLLIPER_REVISION_NF=$FLLIPER_REVISION_NF} ${PASS_ENV[@]+"${PASS_ENV[@]}"} ${TMS_ENV[@]+"${TMS_ENV[@]}"} ${EXCL_ENV[@]+"${EXCL_ENV[@]}"} ${core[@]+"${core[@]}"} ${DREI_V100_PEER_ENV:-} \
      "$NVV" "$VPY" -I "$SCRIPT" --graphlib check 2>&1 ); rc=$?
  out=$(printf '%s' "$out" | grep -E 'FORMHP-V100-GRAPHLIB-CHECK|Error|error' | tail -n 3 | tr '\n' ' ' | cut -c1-600)
  if [ "$rc" != 0 ]; then
    # A missing / foreign library NEVER ends the container (boot A1 12.11.: "V100-INIT REFUSED ... check failed" ended the whole boot after 6 s). It is a WARNING and the way before the
    # prebuilt cache: the peers JIT-build the sm70 library themselves (into the same directory, so the next boot hits), FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY=0 on their env line.
    GL_ENV=("FLLIPER_FORMHP_V100_GRAPHLIB_PREBUILT_ONLY=0")
    say "V100-INIT GRAPHLIB WARN: the prebuilt sm70 exchange library check failed (rc $rc, dir $gl_dir): ${out:-no output} -- FALLBACK to the peers' own JIT build (JIT-BUILD=0 violated this boot; build it with v100_graphlib.sh build on the box with CUDA 12.8 from THIS tree for the next one)"
    return 0
  fi
  say "V100-INIT GRAPHLIB check OK dir=$gl_dir: $out"
}
# <<< graphlib_gate
graphlib_gate
for r in "${RANKS[@]}"; do
  LOG_OF[$r]=$EVD/peer-r$r-$STAMP.log
  # formhp-xid31-1112: a GPU core dump of an exception in the V100 process (Xid 31 of boot hf6z had no address on the card's side): ON by default, DREI_V100_GPU_COREDUMP=0 switches it off; never a CPU core
  CORE_ENV=()
  if [ "${DREI_V100_GPU_COREDUMP:-1}" != "0" ]; then CORE_ENV=("CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1" "CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION=0" "CUDA_COREDUMP_FILE=$EVD/v100-r$r-%h.%p.nvcudmp"); fi
  # shellcheck disable=SC2086  # DREI_V100_PEER_ENV = K=V words
  ( cd "$CORED" && exec env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8 \
      PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$CUDA_CACHE" CUDA_VISIBLE_DEVICES="${UUID_OF[$r]}" ${FLLIPER_REVISION_NF:+FLLIPER_REVISION_NF=$FLLIPER_REVISION_NF} ${PASS_ENV[@]+"${PASS_ENV[@]}"} ${TMS_ENV[@]+"${TMS_ENV[@]}"} ${EXCL_ENV[@]+"${EXCL_ENV[@]}"} ${CORE_ENV[@]+"${CORE_ENV[@]}"} ${GL_ENV[@]+"${GL_ENV[@]}"} ${DREI_V100_PEER_ENV:-} \
      setsid "$NVV" "$VPY" -I "$SCRIPT" --shm-dir "$SHM" --rank "$r" --bdf "${BDF_OF[$r]}" --wait-s "$WAIT" ) >> "${LOG_OF[$r]}" 2>&1 < /dev/null &
  PID_OF[$r]=$!; PIDS+=("$!"); ST_OF[$r]=alive
  say "PEERS rank=$r bdf=${BDF_OF[$r]} pid=$! wait=${WAIT}s log=${LOG_OF[$r]}"
done
write_state
sleep "$ALIVE_S"
for r in "${RANKS[@]}"; do
  if ! kill -0 "${PID_OF[$r]}" 2>/dev/null; then
    wait "${PID_OF[$r]}" 2>/dev/null; prc=$?; ST_OF[$r]="dead rc=$prc right after start"
    # rc 78 = a BUILD FAULT of v100_rank.py itself (stub / guard / sys.path / required module / peer module missing): static, no restart cures it
    [ "$prc" = 78 ] && BUILD_FAULT="rank $r ended rc 78 = build fault of v100_rank.py (see its V100-LEAN FEHLER line in ${LOG_OF[$r]})"
    say "PEERS DEAD right after start rank $r: $(tail -n 3 "${LOG_OF[$r]}" 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
    PEER_DEAD=1
  fi
done
if [ "$PEER_DEAD" = 1 ]; then
  stop_peers "a peer died right after its start"
  [ -n "$BUILD_FAULT" ] && refuse "$BUILD_FAULT -- host NOT started, no restart loop"   # rc 0 like every static fault
  retry "a peer died right after its start -- host NOT started"
fi

# ---- 5. the host (drei_init.sh unchanged) and the supervision
DREI_V100_HOST_TOKEN=$TOKEN "$INIT" "$@" &
DPID=$!
STATE=running; write_state
say "V100-INIT host started: $INIT (pid $DPID), peers $(for r in "${RANKS[@]}"; do printf 'r%s=%s ' "$r" "${PID_OF[$r]}"; done)"
[ "$STOPPING" = 1 ] && kill -TERM "$DPID" 2>/dev/null   # a stop that came during the start
LIVE=("${PIDS[@]}")
while :; do
  WHO=""
  wait -n -p WHO "$DPID" "${LIVE[@]}"; rc=$?
  WHO=${WHO:-}   # bash UNSETS the -p variable when a trap interrupts the wait (set -u: docker stop path)
  if [ -z "$WHO" ]; then   # a trap interrupted the wait (or nothing left to wait for)
    kill -0 "$DPID" 2>/dev/null && continue
    wait "$DPID" 2>/dev/null; HRC=$?; break
  fi
  if [ "$WHO" = "$DPID" ]; then HRC=$rc; break; fi
  for r in "${RANKS[@]}"; do [ "${PID_OF[$r]:-}" = "$WHO" ] && break; done
  ST_OF[$r]="dead rc=$rc"; n=(); for p in "${LIVE[@]}"; do [ "$p" = "$WHO" ] || n+=("$p"); done; LIVE=("${n[@]}")
  # rc 78 = a STATIC fault of the peer (formhp_v100_peer.EXIT_STATIC: the prebuilt sm70 library is missing and this boot does not build; v100_rank's build fault has the same code): no restart cures it
  [ "$rc" = 78 ] && [ -z "$BUILD_FAULT" ] && BUILD_FAULT="rank $r ended rc 78 = a static fault (no prebuilt sm70 exchange library / build fault; see ${LOG_OF[$r]})"
  say "V100-PEER DEAD rank $r pid $WHO rc=$rc | $(tail -n 2 "${LOG_OF[$r]}" 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
  if [ "$STOPPING" = 0 ] && [ "$PEER_DEAD" = 0 ]; then
    PEER_DEAD=1; STATE="peer $r dead -> host stop"; write_state
    say "V100-INIT peer $r dead while the host runs -> TERM to drei_init $DPID (orderly host stop), KILL after ${HOST_STOP_S}s, then rc 1 (docker restarts the whole form)"
    kill -TERM "$DPID" 2>/dev/null
    arm_host_deadline "$HOST_STOP_S"
  else write_state; fi
done
[ -n "$TPID" ] && kill -- "-$TPID" 2>/dev/null   # the deadline timer's own group (bash + sleep)
STATE="host ended rc=$HRC"; write_state
say "V100-INIT drei_init ended rc=$HRC (stop=$STOPPING peer_dead=$PEER_DEAD)"
wait_host_gone
stop_peers "host ended rc=$HRC"
if [ "$STOPPING" = 0 ] && [ "$PEER_DEAD" = 1 ]; then
  rc=1
  # a peer that died on a STATIC fault (rc 78): the container ends rc 0 and does NOT restart-loop (the same rule as the preflight refusals); the cure is named
  [ -n "$BUILD_FAULT" ] && { say "V100-INIT REFUSED: $BUILD_FAULT -- container ends rc 0 (no docker restart loop on a static fault)"; rc=0; }
else rc=$HRC; fi
STATE="ended rc=$rc"; write_state
say "V100-INIT end rc=$rc"
exit "$rc"
