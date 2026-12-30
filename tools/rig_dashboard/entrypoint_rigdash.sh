#!/usr/bin/env bash
# rigdash (release edition, profile editor only) in the container -- order 1995,
#   Second service in the image next to the front (and next to userdash).
#
# Two uses, ONE file:
#   a) SOURCED from the image entrypoint, directly after the userdash start (MODE=pdflip, server runs):
#        . /opt/flliper/rigdash/entrypoint_rigdash.sh && rigdash_start
#      Expected say/refuse, PY, LOGCOPY (and optional HOME_DIR, TREE, STAND, PROFILE_DIR, USER_PROFILE_DIR, FRONT_PORT) from the entrypoint.
#   b) EXECUTED (MODE=editor of the entrypoint, `docker run -e MODE=editor ...`): only the editor in the foreground, no server, no GPU.
#        /opt/flliper/rigdash/entrypoint_rigdash.sh        (or:  bash entrypoint_rigdash.sh --check   prints the command line)
#
# Switches (FLLIPER_<X>; the old product prefix is read as fallback, the new name wins):
#   FLLIPER_RIGDASH=1|0              on (default) | off -- off = no process, no port
#   FLLIPER_RIGDASH_PORT=30081       container port; never 30030/30031/30032/30080/30097/30099/8890/8428, never FRONT_PORT
#   FLLIPER_RIGDASH_BIND=0.0.0.0     in the container; published with `-p 127.0.0.1:30081:30081` (the editor has NO access protection)
#   FLLIPER_RIGDASH_LINE=27b|nf      which code state of the image provides the planner tree (profiles are checked against ONE tree);
#                                     in server mode the line of the started profile, otherwise 27b
#   FLLIPER_RIGDASH_TRUST_PROXY=1    the operator itself sits behind a reverse proxy (X-Forwarded-*): editor also responds behind it.
#                                     The PROXY must register -- the editor writes into the State-Volume.
#   FLLIPER_RIGDASH_MODEL_ROOTS=a:b  directories under which the editor may estimate models (default: the model cache as in the README)
#   FLLIPER_PROFILES_DIR             where the editor writes user profiles (JSON) and from where the entrypoint reads them
#                                     (FLLIPER_PROFILES_DIR, default /var/lib/flliper/profiles) -- ONE place for both
# The service is rigdash --edition release --editor-only: no sampler, no /api/live, no gpuq, no measurement, nothing on the rig.
# It builds a profile and starts nothing. If the package or the planner tree is missing, the server boots anyway (rigdash never hangs in the
# Docker HEALTHCHECK); in MODE=editor this is an error (rc 3).
# Old product prefix (`docker run -e` set before the renaming, arms): read as fallback, the new name wins.
for _rd_n in RIGDASH RIGDASH_PORT RIGDASH_BIND RIGDASH_LINE RIGDASH_TRUST_PROXY RIGDASH_MODEL_ROOTS PROFILES_DIR; do
  _rd_old=HTSGLANG_$_rd_n; _rd_new=FLLIPER_$_rd_n
  if [ -z "${!_rd_new+x}" ] && [ -n "${!_rd_old+x}" ]; then export "$_rd_new=${!_rd_old}"; fi
  unset "$_rd_old"
done
unset _rd_n _rd_old _rd_new
RIGDASH_DIR=${RIGDASH_DIR:-/opt/flliper/rigdash}
RIGDASH_PID=""

declare -F say >/dev/null || say() { printf '[rigdash %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" >&2; }
declare -F refuse >/dev/null || refuse() { say "REFUSED $1: $2"; exit 3; }

# rigdash_cmd: builds the command line into the RIGDASH_ARGV field, sets RIGDASH_TREE_PY; return 0 = startable, 1 = not startable (reason via say)
rigdash_cmd() {
  local home=${HOME_DIR:-/opt/flliper} line tree p
  : "${FLLIPER_RIGDASH:=1}"
  : "${FLLIPER_RIGDASH_PORT:=30081}"
  : "${FLLIPER_RIGDASH_BIND:=0.0.0.0}"
  : "${FLLIPER_RIGDASH_TRUST_PROXY:=0}"
  case "$FLLIPER_RIGDASH" in
    0) say "RIGDASH off (FLLIPER_RIGDASH=0)"; return 1 ;;
    1) ;;
    *) refuse RIGDASH "FLLIPER_RIGDASH='$FLLIPER_RIGDASH' (0|1)" ;;
  esac
  case "$FLLIPER_RIGDASH_TRUST_PROXY" in 0|1) ;; *) refuse RIGDASH "FLLIPER_RIGDASH_TRUST_PROXY='$FLLIPER_RIGDASH_TRUST_PROXY' (0|1)" ;; esac
  [[ $FLLIPER_RIGDASH_PORT =~ ^[0-9]+$ ]] || refuse RIGDASH "FLLIPER_RIGDASH_PORT='$FLLIPER_RIGDASH_PORT' is not a port number"
  case "$FLLIPER_RIGDASH_PORT" in
    30030|30031|30032|30080|30097|30099|8890|8428|"${FRONT_PORT:-30030}")
      refuse RIGDASH "FLLIPER_RIGDASH_PORT=$FLLIPER_RIGDASH_PORT collides (front/P/D 30030-30032, userdash 30080, router 30097/30099, the rig's rigdash 8890, VM 8428, server ${FRONT_PORT:-30030})" ;;
  esac
  if [ ! -f "$RIGDASH_DIR/rigdash/__main__.py" ] || [ ! -f "$RIGDASH_DIR/kartenplan_build/couplings_worker.py" ]; then
    say "WARN: RIGDASH on, but $RIGDASH_DIR/rigdash or kartenplan_build missing in the image -- no editor"
    return 1
  fi
  line=${FLLIPER_RIGDASH_LINE:-${STAND:-27b}}
  case "$line" in 27b|nf) ;; *) refuse RIGDASH "FLLIPER_RIGDASH_LINE='$line' (27b|nf)" ;; esac
  tree=$home/src-$line
  [ -d "$tree/python" ] || tree=${TREE:-$home/src}      # Image without two stands (older build): the one tree
  RIGDASH_TREE_PY=$tree/python
  if [ ! -f "$RIGDASH_TREE_PY/flliper/srt/pdflip/profile_json.py" ]; then
    say "WARN: planner tree $RIGDASH_TREE_PY does not carry flliper/srt/pdflip/profile_json.py (code state without profile editor modules, or renamed tree python/flliper) -- no editor"
    return 1
  fi
  RIGDASH_ARGV=(-m rigdash --edition release --editor-only --host "$FLLIPER_RIGDASH_BIND" --port "$FLLIPER_RIGDASH_PORT"
                --docker-ssh '' --gpuq http://127.0.0.1:1 --vm-url ''
                --profile-tree "$RIGDASH_TREE_PY" --couplings-python "${PY:-/opt/venv/bin/python}"
                --profile-dir "${FLLIPER_PROFILES_DIR:-/var/lib/flliper/profiles}"
                --profiles-release-dir "${PROFILE_DIR:-$home/profiles}")
  if [ -n "${FLLIPER_RIGDASH_MODEL_ROOTS:-}" ]; then
    local IFS=:
    for p in $FLLIPER_RIGDASH_MODEL_ROOTS; do [ -z "$p" ] || RIGDASH_ARGV+=(--model-root "$p"); done
  fi
  [ "$FLLIPER_RIGDASH_TRUST_PROXY" != 1 ] || RIGDASH_ARGV+=(--trust-proxy)
  return 0
}

rigdash_start() {
  rigdash_cmd || return 0
  local logd=${LOGCOPY:-/tmp/flliper}
  mkdir -p "$logd" "${FLLIPER_PROFILES_DIR:-/var/lib/flliper/profiles}" 2>/dev/null || true
  ( cd "$RIGDASH_DIR" && exec env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" PYTHONPATH="$RIGDASH_DIR" \
      nice -n 10 "${PY:-/opt/venv/bin/python}" "${RIGDASH_ARGV[@]}" ) >> "$logd/rigdash.log" 2>&1 &
  RIGDASH_PID=$!
  say "RIGDASH :$FLLIPER_RIGDASH_PORT (pid $RIGDASH_PID, editor-only, planner tree $RIGDASH_TREE_PY, profiles ${FLLIPER_PROFILES_DIR:-/var/lib/flliper/profiles}, log $logd/rigdash.log, health GET /healthz; off: FLLIPER_RIGDASH=0)"
}

rigdash_stop() {
  [ -n "$RIGDASH_PID" ] && kill -TERM "$RIGDASH_PID" 2>/dev/null
  RIGDASH_PID=""
  return 0
}

# MODE=editor: executed (not sourced) -> foreground
rigdash_foreground() {
  local rc=0
  rigdash_cmd || rc=$?
  [ "$rc" = 0 ] || refuse RIGDASH "editor not startable (see above)"
  if [ "${1:-}" = "--check" ]; then
    printf 'cd %s && env -u PYTHONPATH CUDA_VISIBLE_DEVICES= PYTHONPATH=%s %s' "$RIGDASH_DIR" "$RIGDASH_DIR" "${PY:-/opt/venv/bin/python}"
    printf ' %q' "${RIGDASH_ARGV[@]}"; printf '\n'
    return 0
  fi
  mkdir -p "${FLLIPER_PROFILES_DIR:-/var/lib/flliper/profiles}" 2>/dev/null || true
  say "RIGDASH (MODE=editor, foreground) :$FLLIPER_RIGDASH_PORT, planner tree $RIGDASH_TREE_PY, profiles ${FLLIPER_PROFILES_DIR:-/var/lib/flliper/profiles}"
  cd "$RIGDASH_DIR" || refuse RIGDASH "$RIGDASH_DIR missing"
  exec env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" PYTHONPATH="$RIGDASH_DIR" "${PY:-/opt/venv/bin/python}" "${RIGDASH_ARGV[@]}"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -Eeuo pipefail
  rigdash_foreground "$@"
fi
