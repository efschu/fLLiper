#!/usr/bin/env bash
# flliper release entrypoint (upgrade of the August container).
# Every container of the image begins here (ENTRYPOINT in docker/Dockerfile).
#
# DISPATCHER. MODE=server|planner (or MODE unset) -> unchanged the August entrypoint
# /usr/local/bin/flliper-entrypoint.sh (docker/flliper-entrypoint.sh, env-driven
# launch_server or Planner). Existing `docker run` lines of the published container
# thus continue to run as before. NEW: MODE=weg2 -> the weg2-P/D flip launcher with profile.
#
# weg2 flow:
#  1. load profile (FLLIPER_PROFILE, old HTSGLANG_PROFILE: 27b, 27b-fp8, 27b-nvfp4, 27b-gguf | nf, nf-nvfp4, nf-gguf);
#     profile line == image line; placeholder profiles refuse with a reference to the owner.
#  2. Detect model format on the mounted model and check against PROFILE_FORMAT.
#  3. Env: FLASHINFER_CUDA_ARCH_LIST and TORCH_CUDA_ARCH_LIST gone (JIT pre-build names),
#     expandable_segments refused (launcher.py:5515).
#  4. Preflight: GPU inventory, /dev/shm, memory, tree identity, models, state dirs
#     (stage B: SGLANG_WEG2_*), ARB seed, tmpfs store (NF), BAR1 chain.
#  5. Transport (the decision F7, 24.09.): bar1 (DEFAULT) | nccl (only explicitly).
#     No silent switching and no `auto`: bar1 without complete chain = refusal with
#     reason; nccl = barlink COMPLETELY off (launcher --transport nccl strips the barlink flags
#     both groups, here additionally SGLANG_BARLINK/_TRANSPORT/_PP_TRANSPORT from the env).
#     Both transports must boot in the host acceptance (host_acceptance.sh serve bar1|nccl).
#  Instruments (F8): FLLIPER_INSTRUMENTS=0 is the release default; =1 switches the
#     Measurement env of the profile (parity with the rig reference boots, acceptance).
#  6. Start launcher; it returns after "LAUNCHED" with rc 0 (launcher.py:14068-14069) ->
#     this process supervises the front and tears it down via `--teardown <state.json>`.
#
# weg2 submodes (first argument or FLLIPER_MODE): serve (default) | dryrun | preflight |
#   selfcheck | version | bar1probe [cards slot_mib].  Further arguments pass through unchanged for serve/dryrun
#   to the launcher. bar1probe = preflight + benchmark/bar1_graph_check.py in the SAME env as serve
#   (Arch list gone, chain checked; default 0,1,2 29700) -- acceptance T0b, and the BAR1 test for user hosts.

set -Eeuo pipefail
umask 022

# >>> ENTRYPOINT-NAMES (fLLiper step 5, EP 26.09.; U3c 23.10.: the product layer is named FLLIPER_*, /opt/flliper, /var/lib/flliper)
# Since U3c, FLLIPER_<X> is the name -- in the README, in the profiles, in this script and in the dashboard. The OLD product prefix will continue to be
# READ (user `docker run -e`, arms, self-written profile JSON, host_acceptance.sh): the new name wins if both are set
# (different values = CONFLICT line, same = quiet); if only the old one is set, its value moves to the new one and ONE line names
# all (DEPRECATED); after that the old name is REMOVED -- neither profile nor launcher nor ranks see it.
#  * Exception name: old <prefix>TAG -> FLLIPER_BOOT_TAG (FLLIPER_TAG collided with SGLANG_TAG, RENAME_PLAN 3.4).
#  * Exception runtime collision: FLLIPER_P_CHUNK_POLICY is a product switch AND the renamed runtime variable SGLANG_P_CHUNK_POLICY
#    (pdflip/p_chunk_policy.py POLICY_ENV). Left set it reached every rank as a runtime value ("dynamic" without SPEC = error in every
#    rank that is not a P rank); that's why the profile reads the switch when sourcing and the entrypoint removes it afterwards (unset below).
#    The Python package never folds the old name for this (name_compat.PRODUCT_ENV_SHELL_ONLY).
#  * State paths: FLLIPER_PDFLIP_<X> and SGLANG_WEG2_<X> (EVIDENCE_DIR, GPU_ARB, STORE_ROOT); without variable, the volume decides
#    (/var/lib/flliper/{evidence,arb,hicache} before the old /var/lib/<old>/{evidence,arb,hicache-weg2}); without a volume /var/lib/flliper applies
#    in the container layer. Both spellings are exported with the SAME value (old tree reads SGLANG_WEG2_*, renamed FLLIPER_PDFLIP_*).
#  * Cache: /root/.cache/flliper or /root/.cache/sglang as volume; the other name becomes a symlink to the volume
#    (RENAME_PLAN 4.2 "the entrypoint maps the old mount"), in preflight -- the tree reads ~/.cache/sglang hard coded.
_ep_log() { printf '[flliper-weg2 %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" >&2; }
EP_NAMES_LEGACY=()
EP_LEGACY_PREFIX=HTSGLANG_     # the old product prefix (fallback reader)
ep_fold_legacy_names() {   # old product prefix -> FLLIPER_ (new name wins), afterwards the old name gone
  local old s new
  for old in $(compgen -v "$EP_LEGACY_PREFIX"); do
    s=${old#"$EP_LEGACY_PREFIX"}
    [ -n "$s" ] || continue
    new=FLLIPER_$s
    [ "$s" != TAG ] || new=FLLIPER_BOOT_TAG
    if [ -n "${!new+x}" ]; then
      if [ "${!old}" != "${!new}" ]; then
        _ep_log "ENTRYPOINT names CONFLICT: $new='${!new}' and $old='${!old}' -- $new wins"
      fi
    else
      export "$new=${!old}"
      EP_NAMES_LEGACY+=("$old")
    fi
    unset "$old"
  done
}
ep_resolve_product_names() {   # the names that this script and the profiles read
  EP_PROFILE_SRC=default
  [ -z "${HTSGLANG_PROFILE+x}" ] || EP_PROFILE_SRC=HTSGLANG_PROFILE
  [ -z "${FLLIPER_PROFILE+x}" ] || EP_PROFILE_SRC=FLLIPER_PROFILE
  ep_fold_legacy_names
  if [ "${#EP_NAMES_LEGACY[@]}" -gt 0 ] && [ -z "${EP_DEPRECATION_SAID:-}" ]; then
    EP_DEPRECATION_SAID=1
    _ep_log "ENTRYPOINT names: DEPRECATED old-prefix variable(s) read as FLLIPER_*: ${EP_NAMES_LEGACY[*]} -- set the FLLIPER_* names (HTSGLANG_TAG -> FLLIPER_BOOT_TAG); the old prefix is read for one release cycle"
  fi
}
EP_STATE_NEW=/var/lib/flliper; EP_STATE_OLD=/var/lib/htsglang; EP_PATHS=""     # EP_STATE_OLD: volumes from the time before the product renaming
_ep_mounted() { [ ! -L "$1" ] && mountpoint -q "$1" 2>/dev/null; }   # a symlink (from ep_cache_link) is not a volume
_ep_on_mount() {   # _ep_on_mount <pfad> <basis>: path or a parent up to and including basis is a volume
  local p=$1
  while :; do
    _ep_mounted "$p" && return 0
    [ "$p" = "$2" ] && return 1
    p=${p%/*}; [ -n "$p" ] || return 1
  done
}
ep_state_path() {   # ep_state_path <SUFFIX> <neu-unterdir> <alt-unterdir>
  local new=$EP_STATE_NEW/$2 old=$EP_STATE_OLD/$3 nv=FLLIPER_PDFLIP_$1 ov=SGLANG_WEG2_$1 val src nm=0 om=0
  local nvv=${!nv:-} ovv=${!ov:-}
  { [ "$ovv" != "$old" ] && [ "$ovv" != "$new" ]; } || ovv=""   # = Dockerfile ENV default (new; images before: old), not the caller's choice
  if [ -n "$nvv" ]; then
    val=$nvv; src=$nv
    if [ -n "$ovv" ] && [ "$ovv" != "$nvv" ]; then _ep_log "ENTRYPOINT paths CONFLICT: $nv='$nvv' and $ov='$ovv' -- $nv wins"; fi
  elif [ -n "$ovv" ]; then
    val=$ovv; src=$ov
  else
    _ep_on_mount "$new" "$EP_STATE_NEW" && nm=1
    _ep_on_mount "$old" "$EP_STATE_OLD" && om=1
    if [ "$nm$om" = 11 ]; then
      _ep_log "ENTRYPOINT paths CONFLICT: $new and $old are both on a volume -- $new wins, $old is NOT used"
      val=$new; src="volume, conflict"
    elif [ "$nm" = 1 ]; then val=$new; src=volume
    elif [ "$om" = 1 ]; then val=$old; src=volume
    else val=$new; src="default, no volume: container layer"
    fi
  fi
  export "$ov=$val" "$nv=$val"
  EP_PATHS+=" $1=$val ($src);"
}
EP_CACHE_NEW=$HOME/.cache/flliper; EP_CACHE_OLD=$HOME/.cache/sglang; EP_CACHE_LINK=""
ep_cache_dir() {   # sets CACHE_DIR (seed, persistence check) and EP_CACHE_LINK ("<name> -> <volume>", for preflight)
  local nm=0 om=0
  _ep_mounted "$EP_CACHE_NEW" && nm=1
  _ep_mounted "$EP_CACHE_OLD" && om=1
  if [ "$nm$om" = 11 ]; then
    CACHE_DIR=$EP_CACHE_NEW; EP_CACHE_LINK=""
    _ep_log "ENTRYPOINT paths CONFLICT: $EP_CACHE_NEW and $EP_CACHE_OLD are both volumes -- $EP_CACHE_NEW wins for the entrypoint (seed files, persistence check); a tree of the sglang generation still reads $EP_CACHE_OLD"
    EP_PATHS+=" CACHE=$CACHE_DIR (volume, conflict);"
  elif [ "$nm" = 1 ]; then
    CACHE_DIR=$EP_CACHE_NEW; EP_CACHE_LINK="$EP_CACHE_OLD -> $EP_CACHE_NEW"; EP_PATHS+=" CACHE=$CACHE_DIR (volume);"
  elif [ "$om" = 1 ]; then
    CACHE_DIR=$EP_CACHE_OLD; EP_CACHE_LINK="$EP_CACHE_NEW -> $EP_CACHE_OLD"; EP_PATHS+=" CACHE=$CACHE_DIR (volume);"
  else
    CACHE_DIR=$EP_CACHE_OLD; EP_CACHE_LINK=""; EP_PATHS+=" CACHE=$CACHE_DIR (default, no volume: container layer);"
  fi
}
ep_cache_link() {   # preflight: the other cache name points to the volume -- never overwrite anything
  [ -n "$EP_CACHE_LINK" ] || return 0
  local from=${EP_CACHE_LINK%% -> *} to=${EP_CACHE_LINK##* -> } aside
  if [ -L "$from" ]; then
    [ "$(readlink "$from")" != "$to" ] || return 0
    rm -f "$from"
  elif [ -e "$from" ]; then
    # image content (e.g. rigmon/) migrates into the volume, as long as nothing of the same name is there; the directory itself
    # is only set aside (container layer), never deleted.
    [ -z "$(ls -A "$from" 2>/dev/null)" ] || cp -an "$from/." "$to/" 2>/dev/null \
      || _ep_log "WARN ENTRYPOINT paths: image content of $from not fully copied into $to"
    aside=$from.image-$(date -u +%m%d%H%M%S)
    mv "$from" "$aside" 2>/dev/null || { _ep_log "WARN ENTRYPOINT paths: $from not movable (volume below it?) -- stays, a tree of the sglang generation reads it, not $to"; return 0; }
  fi
  mkdir -p "${from%/*}" 2>/dev/null || true
  if ln -s "$to" "$from" 2>/dev/null; then _ep_log "ENTRYPOINT paths: $from -> $to (one cache directory under both names)"
  else _ep_log "WARN ENTRYPOINT paths: symlink $from -> $to failed -- a tree reading $from does not see the volume"; fi
}
# <<< ENTRYPOINT-NAMES

# Item 1995 (profile editor into release): MODE=editor = only the profile editor (rigdash --edition release
# --editor-only) in the foreground, no server, no GPU. It writes user profiles (JSON) to $FLLIPER_PROFILES_DIR
# (default /var/lib/flliper/profiles); after that FLLIPER_PROFILE=<name> starts exactly this profile with MODE=weg2.
# The package is only in images that were built with RIGDASH_REV (/opt/flliper/rigdash).
# Test hook (only for the hermetic test test_rigdash_editor_1995.sh): RIGDASH_DIR, RIGDASH_HOME (instead of /opt/flliper/rigdash, /opt/flliper).
if [ "${MODE:-}" = "editor" ]; then
  ep_resolve_product_names
  RIGDASH_DIR=${RIGDASH_DIR:-/opt/flliper/rigdash}
  if [ ! -f "$RIGDASH_DIR/entrypoint_rigdash.sh" ]; then
    printf '[flliper-editor %s] REFUSED EDITOR: this image does not carry the profile editor (%s missing; build with RIGDASH_REV)\n' "$(date -u +%H:%M:%SZ)" "$RIGDASH_DIR" >&2
    exit 3
  fi
  PY=${SGLANG_WEG2_VENV:-/opt/venv}/bin/python
  HOME_DIR=${RIGDASH_HOME:-/opt/flliper}; PROFILE_DIR=$HOME_DIR/profiles; FRONT_PORT=30030
  : "${FLLIPER_PROFILES_DIR:=/var/lib/flliper/profiles}"
  export PY HOME_DIR PROFILE_DIR FRONT_PORT FLLIPER_PROFILES_DIR RIGDASH_DIR
  exec "$RIGDASH_DIR/entrypoint_rigdash.sh" "$@"
fi

# fLLiper (RENAME_PLAN 8.13 step 1, FL5 26.09.): MODE=pdflip is the same mode as MODE=weg2.
if [ "${MODE:-server}" != "weg2" ] && [ "${MODE:-server}" != "pdflip" ]; then
  # Two code states in the image (25.09.): the August server/planner mode runs on the 27B state (FLLIPER_STAND=nf
  # selects the NF state); no sglang in site-packages, so PYTHONPATH as in weg2 mode.
  ep_fold_legacy_names
  _st=${FLLIPER_STAND:-27b}
  if [ -d "/opt/flliper/src-$_st/python/sglang" ] || [ -d "/opt/flliper/src-$_st/python/flliper" ]; then export PYTHONPATH=/opt/flliper/src-$_st/python; fi
  exec /usr/local/bin/flliper-entrypoint.sh "$@"
fi

# fLLiper step 5 (EP 26.09.): old product prefix -> FLLIPER_* (block ENTRYPOINT-NAMES above), BEFORE the first reader.
ep_resolve_product_names
HOME_DIR=/opt/flliper
VENV=${SGLANG_WEG2_VENV:-/opt/venv}
PY=$VENV/bin/python
TREE=${FLLIPER_TREE:-/opt/flliper/src}
PROFILE_DIR=$HOME_DIR/profiles
BUILD_INFO=$HOME_DIR/BUILD_INFO.json
JIT_REPORT=$HOME_DIR/JIT_PREBUILD.json
ARB_SEED=$HOME_DIR/arb-seed
# Stage B (commit bae049a3b4): the launcher reads these paths from the env. fLLiper step 5: variable
# (FLLIPER_PDFLIP_* before SGLANG_WEG2_*) or volume (/var/lib/flliper before /var/lib/htsglang), otherwise /var/lib/flliper.
ep_state_path EVIDENCE_DIR evidence evidence
ep_state_path GPU_ARB arb arb
ep_state_path STORE_ROOT hicache hicache-weg2
ep_cache_dir
export SGLANG_WEG2_DEVTOOLS_DIR=${SGLANG_WEG2_DEVTOOLS_DIR:-/opt/flliper/devtools}
export SGLANG_WEG2_VENV=$VENV
_TMS_BY_CALLER=${SGLANG_WEG2_TMS_OUT_DIR+1}; _TEXT_BY_CALLER=${TORCH_EXTENSIONS_DIR+1}
_BWCAP_BY_CALLER=${SGLANG_BARLINK_BUILD_WINDOW_CAP_S:-}; FIRST_BOOT_CACHE=0
export SGLANG_WEG2_TMS_OUT_DIR=${SGLANG_WEG2_TMS_OUT_DIR:-/opt/flliper/tms}
# Rank-side diagnostic targets, which otherwise point to rig paths (barlink_abort_gate.py:679,
# barlink_capture_census.py:111-115).
export SGLANG_WEG2_PYSPY_DIR=${SGLANG_WEG2_PYSPY_DIR:-$SGLANG_WEG2_EVIDENCE_DIR}
export SGLANG_BARLINK_CAPTURE_CENSUS_DIR=${SGLANG_BARLINK_CAPTURE_CENSUS_DIR:-$SGLANG_WEG2_EVIDENCE_DIR/capture_census}
EVIDENCE_DIR=$SGLANG_WEG2_EVIDENCE_DIR
GPU_ARB=$SGLANG_WEG2_GPU_ARB
STORE_ROOT=$SGLANG_WEG2_STORE_ROOT
FRONT_PORT=30030

say()    { printf '[flliper-weg2 %s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" >&2; }
refuse() { say "REFUSED $1: $2"; exit 3; }
# PROFIL-EDITOR S1: value rejection (capacity, threshold, evidence level, calibration) -- overridden with FLLIPER_FORCE=1 (FLLIPER_FORCE)
# and listed accordingly (boot log: FORCED-PAST <CODE> <reason>); otherwise exactly like refuse. NOT belonging here are occupancy of the card, missing
# Model, broken file, unsupported architecture: those remain refuse (weg2/refusals.py, class nicht_forcebar).
refuse_value() { if [ "${FLLIPER_FORCE:-0}" = 1 ]; then say "FORCED-PAST $2 $3"; return 0; fi; refuse "$1" "$3"; }   # <TAG> <CODE> <text>
usage()  { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; }

# --- Submode -----------------------------------------------------------------
SUB=${FLLIPER_MODE:-serve}
if [ $# -gt 0 ]; then
  case "$1" in
    serve|dryrun|preflight|selfcheck|version|bar1probe) SUB=$1; shift ;;
    bash|sh|/bin/bash|/bin/sh) exec "$@" ;;
    python|python3) shift; exec "$PY" "$@" ;;
    -h|--help|help) usage; exit 0 ;;
  esac
fi

if [ "$SUB" = "version" ]; then
  cat "$BUILD_INFO" 2>/dev/null || echo '{"BUILD_INFO": "missing"}'
  jq -c '{verdict, archs, flashinfer: [.flashinfer[]? | {dirkey, n: (.rows|length), built: ([.rows[]?|select(.status=="built")]|length)}], barlink: [.barlink.barlink[]? | {ext, status: .status[0:60]}], cpu_ext: [.cpu_ext.cpu_ext[]? | {ext, status: .status[0:60]}], tms: .tms.so, stages: [.stages[]?.only], problems}' "$JIT_REPORT" 2>/dev/null || true
  exit 0
fi

# --- 1. Profile -------------------------------------------------------------------
# Unknown or explicitly empty = hard error, never silently the default profile (EP 26.09.: README command with
# FLLIPER_PROFILE otherwise booted silently 27b).
[ "$EP_PROFILE_SRC" = default ] || [ -n "$FLLIPER_PROFILE" ] || refuse PROFILE "$EP_PROFILE_SRC is set but empty"
: "${FLLIPER_PROFILE:=${FLLIPER_LINE:-27b}}"
say "ENTRYPOINT names: profile from $EP_PROFILE_SRC -> '$FLLIPER_PROFILE'"
say "ENTRYPOINT paths:$EP_PATHS"
# --- 1a. Code state (ONE image with two code states) ---------------------------------------
# The profile family selects the state: 27b* -> src-27b, nf* -> src-nf. Each state brings its own tree, its own preamble
# (TORCH_EXTENSIONS_DIR / TMS per state, same paths as in the Dockerfile pre-build), its ARB seed and its BUILD_INFO.
# sglang is not in any site-packages: the state takes effect via PYTHONPATH=<tree>/python -- the same import model that
# the launcher for ranks and front sets (launcher.py:4123/5541/14799).
# PROFIL-EDITOR S1 (order 930): FLLIPER_PROFILE=<name> names a release profile (<profiles>/<name>.env, unchanged) OR one from
# User profile created by the dashboard (<state>/profiles/<name>.json, flliper.server/1). If there is no release profile of this name, but there is a JSON-
# file, its "line" determines the family (the name may be free) and the exporter turns it below into a .env (see PROFILE_FILE).
USER_PROFILE_DIR=${FLLIPER_PROFILES_DIR:-/var/lib/flliper/profiles}   # FLLIPER_PROFILES_DIR; same location as in the dashboard
USER_PROFILE_JSON=""; USER_PROFILE_LINE=""
if [ ! -f "$PROFILE_DIR/${FLLIPER_PROFILE}.env" ] && [ -f "$USER_PROFILE_DIR/${FLLIPER_PROFILE}.json" ]; then
  USER_PROFILE_JSON=$USER_PROFILE_DIR/${FLLIPER_PROFILE}.json
  USER_PROFILE_LINE=$(jq -r '.line // empty' "$USER_PROFILE_JSON" 2>/dev/null) || USER_PROFILE_LINE=""
  case "$USER_PROFILE_LINE" in 27b|nf) ;; *) refuse PROFILE "user profile $USER_PROFILE_JSON carries no line (27b|nf) -- set PROFILE_LINE in the dashboard profile" ;; esac
  say "User profile '$FLLIPER_PROFILE' (JSON, line $USER_PROFILE_LINE) from $USER_PROFILE_DIR"
fi
STAND=""
if [ -d "$HOME_DIR/src-27b" ] || [ -d "$HOME_DIR/src-nf" ]; then
  case "${USER_PROFILE_LINE:-$FLLIPER_PROFILE}" in
    27b*) STAND=27b ;;
    nf*)  STAND=nf ;;
    *) refuse PROFILE "profile '$FLLIPER_PROFILE' belongs to no family (27b*|nf*) -- which code state applies is open" ;;
  esac
  if [ -n "${FLLIPER_TREE:-}" ] && [ "$FLLIPER_TREE" != "$HOME_DIR/src-$STAND" ]; then
    refuse TREE "FLLIPER_TREE=$FLLIPER_TREE contradicts the profile family $STAND ($HOME_DIR/src-$STAND)"
  fi
  TREE=$HOME_DIR/src-$STAND
  [ -d "$TREE/python/sglang" ] || [ -d "$TREE/python/flliper" ] || refuse TREE "code state $STAND missing in the image ($TREE)"
  BUILD_INFO=$HOME_DIR/BUILD_INFO-$STAND.json
  JIT_REPORT=$HOME_DIR/JIT_PREBUILD-$STAND.json
  ARB_SEED=$HOME_DIR/arb-seed-$STAND
  export FLLIPER_LINE=$STAND FLLIPER_TREE=$TREE PYTHONPATH=$TREE/python
  # The folder itself, not the link to it: torch writes the path into its commands, and ninja compiles again when a command has changed. What the image had compiled ahead was compiled once more by the
  # first start, 90 s for barlink's extension alone, because it was asked for under the link's name
  [ -n "$_TEXT_BY_CALLER" ] || export TORCH_EXTENSIONS_DIR=$(readlink -f /root/.cache/torch_extensions/py312_cu130-$STAND)
  [ -n "$_TMS_BY_CALLER" ] || export SGLANG_WEG2_TMS_OUT_DIR=$HOME_DIR/tms-$STAND
  STAND_REV=$(git -C "$TREE" rev-parse HEAD 2>/dev/null || echo unknown)
  say "Code state $STAND: $TREE @ ${STAND_REV:0:10} (profile $FLLIPER_PROFILE, torch_extensions $TORCH_EXTENSIONS_DIR)"
  mkdir -p /tmp/flliper && printf '%s %s\n' "$STAND" "$STAND_REV" > /tmp/flliper/stand
fi
# fLLiper (RENAME_PLAN 8.13 step 1, FL5 26.09.): the TREE determines the package names, not a switch. Old tree
# python/sglang + srt/weg2, renamed tree python/flliper + srt/pdflip -- the same script starts both generations.
if [ -d "$TREE/python/flliper" ]; then PKG=flliper; PDF=pdflip; else PKG=sglang; PDF=weg2; fi
LAUNCHER_MOD=$PKG.srt.$PDF.launcher
PROFILE_FILE=$PROFILE_DIR/${FLLIPER_PROFILE}.env
if [ -n "$USER_PROFILE_JSON" ]; then
  mkdir -p /tmp/flliper
  PROFILE_FILE=/tmp/flliper/user-profile-${FLLIPER_PROFILE}.env
  PYTHONPATH="$TREE/python${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES="" "$PY" -m "$PKG.srt.$PDF.profile_json" render "$USER_PROFILE_JSON" -o "$PROFILE_FILE" \
    || refuse PROFILE "user profile $USER_PROFILE_JSON cannot be converted into an .env (exporter $PKG.srt.$PDF.profile_json missing in the code state?)"
  say "User profile -> $PROFILE_FILE (profile_json render)"
fi
[ -f "$PROFILE_FILE" ] || refuse PROFILE "unknown profile '$FLLIPER_PROFILE' (available: $(cd "$PROFILE_DIR" && ls ./*.env 2>/dev/null | sed 's#^\./##; s/\.env$//' | tr '\n' ' '))"
: "${FLLIPER_BOOT_TAG:=dkr${FLLIPER_PROFILE//-/}$(date -u +%m%d%H%M%S)}"
export FLLIPER_BOOT_TAG
# F8: instrument env in release OFF, switchable. Set BEFORE the profile, because profiles the switch
# already read while sourcing (nf.env: NF_ENV_*_INSTR in --env-p/--env-d).
: "${FLLIPER_INSTRUMENTS:=0}"
case "$FLLIPER_INSTRUMENTS" in 0|1) ;; *) refuse INSTRUMENTS "FLLIPER_INSTRUMENTS='$FLLIPER_INSTRUMENTS' (0|1)" ;; esac
export FLLIPER_INSTRUMENTS
# Who sets SGLANG_PINNED_HOST_RESERVE_GIB? BEFORE the profile, record whether the caller (-e) has set it -- the profile
# (e.g. nf.env: _form ... 2) otherwise sets it itself, and pinned_reserve_for_cgroup should name the source correctly.
_PINNED_BY_CALLER=${SGLANG_PINNED_HOST_RESERVE_GIB+1}
_MAXJOBS_BY_CALLER=${MAX_JOBS+1}
_BAR1CONN_BY_CALLER=${SGLANG_WEG2_BAR1_CONNECT_S+1}
# shellcheck source=/dev/null
source "$PROFILE_FILE"
# An unconverted profile may still set old-prefix names (HTSGLANG_*): fold them exactly like the environment above
# (the new name wins, the old one is removed), so post-profile readers and child processes see one spelling.
_EP_LEGACY_BEFORE=${#EP_NAMES_LEGACY[@]}
ep_fold_legacy_names
if [ "${#EP_NAMES_LEGACY[@]}" -gt "$_EP_LEGACY_BEFORE" ]; then
  _ep_log "ENTRYPOINT names: DEPRECATED old-prefix variable(s) set by the profile $PROFILE_FILE read as FLLIPER_*: ${EP_NAMES_LEGACY[*]:$_EP_LEGACY_BEFORE} -- convert the profile"
fi
# FLLIPER_P_CHUNK_POLICY is also the runtime variable of the P group (block ENTRYPOINT-NAMES): the profile has just read the switch
# (PROFILE_P_CHUNK*); in the environment it would remain as a runtime value for every rank. The launcher sets it itself for the P group.
unset FLLIPER_P_CHUNK_POLICY
# Runtime JIT must not blow up the container (rc9-NVFP4 dkr27bnvfp4bar109251810: fp4_gemm_cutlass_sm120,
# 17 CUTLASS-TUs, nvcc code=137 in the 76g cap). Without MAX_JOBS FlashInfer calls ninja WITHOUT -j (= cores+2, jit/cpp_ext.py
# run_ninja); torch_extensions takes MAX_JOBS as well. MAX_JOBS appears in no build.ninja and in no cache key,
# so the limit does not force a rebuild. FLASHINFER_NVCC_THREADS stays untouched (it stands in the nvcc flags).
if [ -z "$_MAXJOBS_BY_CALLER" ] && [ -z "${MAX_JOBS:-}" ]; then
  export MAX_JOBS=${FLLIPER_JIT_MAX_JOBS:-4}
  say "Runtime JIT: MAX_JOBS=$MAX_JOBS (neither caller nor profile sets it; without a limit ninja builds with cores+2 jobs -- CUTLASS modules blow the container cap)"
elif [ -z "$_MAXJOBS_BY_CALLER" ]; then
  say "Runtime JIT: MAX_JOBS=$MAX_JOBS (from the profile)"
else
  say "Runtime JIT: MAX_JOBS=$MAX_JOBS (from the caller)"
fi
[ "${PROFILE_LINE:-}" = "${FLLIPER_LINE:-}" ] || refuse PROFILE "profile line '${PROFILE_LINE:-?}' != image line '${FLLIPER_LINE:-?}' (27B and NF strictly separated: an image carries exactly one line)"
# Profile state (release 25.09.): accepted = runs; experimental = runs only with FLLIPER_ALLOW_EXPERIMENTAL=1 and
# louder warning; prepared / planned / placeholder = refused with reason. Old profiles without PROFILE_STATUS count as
# accepted, as long as they do not carry PROFILE_PLACEHOLDER=1.
_pstat=${PROFILE_STATUS:-}
if [ -z "$_pstat" ]; then _pstat=abgenommen; [ "${PROFILE_PLACEHOLDER:-0}" = "1" ] && _pstat=platzhalter; fi
case "$_pstat" in
  abgenommen) ;;
  experimentell)
    [ "${FLLIPER_ALLOW_EXPERIMENTAL:-0}" = "1" ] \
      || refuse_value PROFILE PROFIL-STATUS "profile '$FLLIPER_PROFILE' is EXPERIMENTELL (${PROFILE_OWNER:-?}) -- only with FLLIPER_ALLOW_EXPERIMENTAL=1"
    say "WARN: profile '$FLLIPER_PROFILE' is EXPERIMENTELL (${PROFILE_OWNER:-?}) -- not accepted, at your own risk" ;;
  formnachweis)   # NF 25.09. (nf-nvfp4-d): natively green, container acceptance pending -- like experimental only with release
    [ "${FLLIPER_ALLOW_EXPERIMENTAL:-0}" = "1" ] \
      || refuse_value PROFILE PROFIL-STATUS "profile '$FLLIPER_PROFILE' has only a FORMNACHWEIS (native, ${PROFILE_OWNER:-?}) -- container acceptance pending; only with FLLIPER_ALLOW_EXPERIMENTAL=1"
    say "WARN: profile '$FLLIPER_PROFILE' has only a FORMNACHWEIS -- container acceptance pending, at your own risk" ;;
  hochrechnung)   # PLANER-3090 1021: a projection for N identical cards, never booted there; the first boot is the measurement -- gated like experimentell
    [ "${FLLIPER_ALLOW_EXPERIMENTAL:-0}" = "1" ] \
      || refuse_value PROFILE PROFIL-STATUS "profile '$FLLIPER_PROFILE' is a HOCHRECHNUNG (never booted on these cards, ${PROFILE_OWNER:-?}) -- only with FLLIPER_ALLOW_EXPERIMENTAL=1"
    say "WARN: profile '$FLLIPER_PROFILE' is a HOCHRECHNUNG -- the first boot is the measurement, at your own risk" ;;
  vorbereitet) refuse_value PROFILE PROFIL-STATUS "profile '$FLLIPER_PROFILE' is VORBEREITET, not accepted (${PROFILE_OWNER:-?})" ;;
  geplant) refuse_value PROFILE PROFIL-STATUS "profile '$FLLIPER_PROFILE' is GEPLANT (${PROFILE_OWNER:-?}) -- form not yet delivered" ;;
  *) refuse_value PROFILE PROFIL-STATUS "profile '$FLLIPER_PROFILE' is a PLATZHALTER (${PROFILE_OWNER:-owner open}) -- form not yet delivered" ;;
esac
[ "${#PROFILE_ARGS[@]}" -gt 0 ] || refuse PROFILE "profile '$FLLIPER_PROFILE' has no launcher arguments (form not delivered)"
# D-only (NF 25.09., Launcher --d-only 1beabe6589): only group D on all cards, NO front, clients directly on D
# (PROFILE_SERVE_PORT, NF: 30032). The entrypoint appends --d-only if the profile doesn't carry it itself, and
# then supervises the D server instead of the front.
D_ONLY=${PROFILE_D_ONLY:-0}
case "$D_ONLY" in 0|1) ;; *) refuse PROFILE "PROFILE_D_ONLY='$D_ONLY' (0|1)" ;; esac
if [ "$D_ONLY" = 1 ]; then
  FRONT_PORT=${PROFILE_SERVE_PORT:-30032}
  _has_donly=0; for _a in "${PROFILE_ARGS[@]}"; do [ "$_a" = "--d-only" ] && _has_donly=1; done
  [ "$_has_donly" = 1 ] || { PROFILE_ARGS+=(--d-only); say "D-only: --d-only appended to the launcher (profile sets PROFILE_D_ONLY=1)"; }
  unset _has_donly _a
else
  FRONT_PORT=${PROFILE_SERVE_PORT:-$FRONT_PORT}
fi
[[ $FRONT_PORT =~ ^[0-9]+$ ]] || refuse PROFILE "PROFILE_SERVE_PORT='$FRONT_PORT' is not a port number"
mkdir -p /tmp/flliper && printf '%s\n' "$FRONT_PORT" > /tmp/flliper/serve_port   # for healthcheck.sh

_form() {   # _form VAR BESTFORM -- sets the best form, reports an explicit deviation according to
  local var=$1 best=$2
  if [ -n "${!var+x}" ] && [ "${!var}" != "$best" ]; then
    say "FORM-OVERRIDE $var=${!var} (best form $best) -- set via docker run -e"
  else
    export "$var=$best"
  fi
}
profile_form_env
if [ "$FLLIPER_INSTRUMENTS" = "1" ]; then profile_instr_env; say "Instruments AN (FLLIPER_INSTRUMENTS=1)"; fi

# --- 2. model format ---------------------------------------------------------------
detect_format() {   # detect_format <modelpath> -> int8|int4|int4-mixed|fp8|nvfp4-modelopt|nvfp4-ct|gguf|bf16|...
  # Checked on the rig (24.09.): INT8-gdncov-vocabembed=int8, Flash-Next-Minachist=int4-mixed, 27B-FP8=fp8,
  # 27B-NVFP4-RadixArk and Flash-Next-NVFP4-nvidia=nvfp4-modelopt, 27B-NVFP4 (unsloth)=nvfp4-ct,
  # 27B-GGUF-unsloth (directory WITH config.json) and Flash-Next-GGUF (gguf only in subfolders)=gguf.
  "$PY" - "$1" <<'EOF'
import glob, json, os, sys
p = sys.argv[1]
if os.path.isfile(p) and p.endswith(".gguf"):
    print("gguf"); sys.exit()
# GGUF directory: *.gguf (level 0-2), no *.safetensors. A config.json may lie beside it
# (unsloth adds the HF config for tokenizer/architecture), it does not turn it into bf16.
if os.path.isdir(p) and not glob.glob(os.path.join(p, "*.safetensors")) and (
        glob.glob(os.path.join(p, "*.gguf")) or glob.glob(os.path.join(p, "*", "*.gguf"))):
    print("gguf"); sys.exit()
cfg = json.load(open(os.path.join(p, "config.json")))
q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config") or {}
m = str(q.get("quant_method") or "").lower()
kinds = {(str((g.get("weights") or {}).get("type")), (g.get("weights") or {}).get("num_bits"))
         for g in (q.get("config_groups") or {}).values()}
hq = os.path.join(p, "hf_quant_config.json")
if m == "fp8":
    print("fp8")
elif m == "modelopt" or os.path.exists(hq):
    # modelopt-NVFP4 (nvidia, RadixArk; hf_quant_config.json, MIXED_PRECISION) is a different
    # Loader as compressed-tensors-NVFP4 (unsloth) -> own names, the profile names exactly one.
    algo = str(q.get("quant_algo") or "").upper()
    print("nvfp4-modelopt" if ("float", 4) in kinds or "FP4" in algo else ("fp8" if "FP8" in algo else "modelopt:" + algo.lower()))
elif m == "compressed-tensors":
    if ("float", 4) in kinds: print("nvfp4-ct")
    elif kinds == {("int", 8)}: print("int8")
    elif kinds == {("int", 4)}: print("int4")
    elif ("int", 4) in kinds: print("int4-mixed")
    elif kinds and all(k == ("float", 8) for k in kinds): print("fp8")
    else: print("compressed-tensors:" + ",".join(f"{t}{b}" for t, b in sorted(kinds, key=str)))
elif m in ("awq", "gptq", "auto-round", "autoround", "awq_marlin", "gptq_marlin"):
    print("int4")
else:
    print(m or "bf16")
EOF
}

# --- 3. Clean environment ------------------------------------------------------------
if [ -n "${FLASHINFER_CUDA_ARCH_LIST+x}" ]; then
  say "WARN: FLASHINFER_CUDA_ARCH_LIST='$FLASHINFER_CUDA_ARCH_LIST' removed -- set before the flashinfer import it would shift the JIT cache directory (0.6.14/120f or /86); the server sets it itself after the import (utils/common.py:1547)"
  unset FLASHINFER_CUDA_ARCH_LIST
fi
if [ -n "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  # The August image sets 7 architectures for server mode. In weg2 mode it wins
  # otherwise this list via the group union (barlink_device.py:652-657) and none of the
  # prebuilt *_cuda_86_120 exts fits -> minutes-long nvcc build at boot.
  say "HINWEIS: TORCH_CUDA_ARCH_LIST='$TORCH_CUDA_ARCH_LIST' removed for weg2 mode (the group union decides)"
  unset TORCH_CUDA_ARCH_LIST
fi
case "${PYTORCH_CUDA_ALLOC_CONF:-}" in
  *expandable_segments*) refuse ALLOC_CONF "PYTORCH_CUDA_ALLOC_CONF='$PYTORCH_CUDA_ALLOC_CONF': torch_memory_saver refuses expandable_segments: take it out of the variable" ;;
esac

# --- 4. Preflight ------------------------------------------------------------------
GIB=$((1024 * 1024 * 1024))
BDFS=()

# Name gate (until HW-GENERIC 1002 the only one): PROFILE_GPUS="<NVML name>=<count>;..." exactly against nvidia-smi.
# Stays UNCHANGED the fallback for trees without card_identity.py and profiles without PROFILE_CARD_COUNT.
gpu_name_gate() {
  local rows=$1 want name n have w
  IFS=';' read -r -a want <<< "$PROFILE_GPUS"
  for w in "${want[@]}"; do
    name=${w%=*}; n=${w##*=}
    have=$(awk -F', ' -v nm="$name" '$2==nm' <<< "$rows" | wc -l)
    [ "$have" = "$n" ] || refuse GPU "profile '$FLLIPER_PROFILE' expects ${n}x '$name', visible ${have}x (rig profile, calibrated to this card inventory)"
  done
}

# HW-GENERIC 1002:
# the gate from NVML PROPERTIES instead of names -- $PKG.srt.$PDF.card_identity (CLI) with the image-python against the tree:
#   rc 0 = arch, count and (with PROFILE_INVENTORY) calibration inventory match; the card table (ordinal order,
#          class per card) is in the log;
#   rc 3 = HW-ARCH (card outside sm_86/sm_89/sm_120; sm_89 is since SM89-1002
#          assumed -- it lands on rc 4 HW-UNCALIBRATED) or HW-COUNT (not PROFILE_CARD_COUNT cards);
#   rc 4 = HW-UNCALIBRATED (the position vectors of the profile are measured on a different inventory).
# FLLIPER_EXPECT_GPUS != 1 remains the operator exception as before: HW-COUNT, HW-UNCALIBRATED and a failing
# CLI become a WARNING. HW-ARCH is always refused -- the image carries no kernels for other archs, the launcher
# (resolve_cards -> card_identity.arch_gate) refused the same card otherwise only after the preflight.
gpu_identity_gate() {
  local args=(--expect-count "$PROFILE_CARD_COUNT") out rc=0 line msg="" esc=0
  [ "${FLLIPER_EXPECT_GPUS:-1}" = "1" ] || esc=1
  [ -z "${PROFILE_INVENTORY:-}" ] || args+=(--inventory "$PROFILE_INVENTORY")
  out=$(CUDA_VISIBLE_DEVICES="" PYTHONPATH="$TREE/python${PYTHONPATH:+:$PYTHONPATH}" \
        timeout 120 "$PY" -m "$PKG.srt.$PDF.card_identity" "${args[@]}" 2>&1) || rc=$?
  say "GPU-Gate card_identity (${args[*]}): rc=$rc"
  while IFS= read -r line; do [ -z "$line" ] || say "  $line"; done <<< "$out"
  while IFS= read -r line; do
    case $line in
      "refuse HW-"*) msg=${line#refuse }; break ;;
      HW-UNCALIBRATED:*) msg=$line; break ;;
    esac
  done <<< "$out"
  case $rc in
    0) say "GPU-Gate: arch sm_86/sm_89/sm_120, ${PROFILE_CARD_COUNT} cards${PROFILE_INVENTORY:+, calibration inventory [$PROFILE_INVENTORY]} -- matches" ;;
    3) [ -n "$msg" ] || msg="card_identity rc=3 without a named message: ${out##*$'\n'}"
       case $msg in
         HW-COUNT:*) if [ "$esc" = 1 ]; then say "WARN: $msg -- bypassed (FLLIPER_EXPECT_GPUS=${FLLIPER_EXPECT_GPUS}, operator exception)"; return 0; fi
                     if [ "${FLLIPER_FORCE:-0}" = 1 ]; then say "FORCED-PAST HW-COUNT $msg"; return 0; fi ;;
       esac
       refuse GPU "$msg" ;;
    4) [ -n "$msg" ] || msg="HW-UNCALIBRATED: card_identity rc=4 without a named message: ${out##*$'\n'}"
       if [ "${FLLIPER_FORCE:-0}" = 1 ]; then say "FORCED-PAST HW-UNCALIBRATED $msg"; return 0; fi
       if [ "$esc" = 1 ]; then say "WARN: $msg -- bypassed (FLLIPER_EXPECT_GPUS=${FLLIPER_EXPECT_GPUS}, operator exception)"; return 0; fi
       refuse UNCALIBRATED "$msg (operator exception at your own risk: FLLIPER_EXPECT_GPUS=0)" ;;
    *) if [ "$esc" = 1 ]; then say "WARN: card_identity fails (rc=$rc) -- bypassed (FLLIPER_EXPECT_GPUS=${FLLIPER_EXPECT_GPUS})"; return 0; fi
       refuse GPU "card_identity fails (rc=$rc): ${out##*$'\n'}" ;;
  esac
}

preflight_gpus() {
  command -v nvidia-smi >/dev/null || refuse GPU "nvidia-smi missing in the container (driver userspace not mounted: --gpus all or CDI)"
  local rows
  rows=$(nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,driver_version --format=csv,noheader 2>&1) \
    || refuse GPU "nvidia-smi fails: $rows"
  say "GPU inventory (NVML):"
  while IFS= read -r r; do say "  $r"; done <<< "$rows"
  DRIVER_SEEN=$(awk -F', ' 'NR==1{print $6}' <<< "$rows")
  local bus dom rest
  while IFS= read -r bus; do
    dom=${bus%%:*}; rest=${bus#*:}
    BDFS+=("$(printf '%04x:%s' "$((16#$dom))" "${rest,,}")")
  done < <(awk -F', ' '{print $4}' <<< "$rows")
  local ci=$TREE/python/$PKG/srt/$PDF/card_identity.py
  # SM89-1002: PROFILE_GPUS is NO LONGER a name guard. Where card_identity.py in the tree
  # lies, gates NVML PROPERTY (arch, count, optional calibration inventory);
  # PROFILE_GPUS then only returns the CARD COUNT (sum of the =N parts), the names
  # are logged, never compared -- an Ada rig (or any foreign setup)
  # no longer depends on card names, but is measured against the properties
  # (HW-COUNT / HW-UNCALIBRATED; HW-ARCH only outside sm86/89/120).
  # The name gate stays a pure fallback for trees WITHOUT card_identity.py.
  if [ -f "$ci" ]; then
    if [ -z "${PROFILE_CARD_COUNT:-}" ] && [ -n "${PROFILE_GPUS:-}" ]; then
      local parts pp n=0
      IFS=';' read -r -a parts <<< "$PROFILE_GPUS"
      for pp in "${parts[@]}"; do
        if [[ ${pp##*=} =~ ^[0-9]+$ ]]; then n=$((n + ${pp##*=})); fi
      done
      if [ "$n" -gt 0 ]; then
        PROFILE_CARD_COUNT=$n
        say "GPU-Gate: PROFILE_CARD_COUNT missing -- counted from PROFILE_GPUS: $n (SM89-1002: names are not compared)"
      fi
    fi
    if [ -n "${PROFILE_CARD_COUNT:-}" ]; then
      gpu_identity_gate
    else
      say "WARN: neither PROFILE_CARD_COUNT nor PROFILE_GPUS -- GPU-Gate without expectation, skipped"
    fi
  elif [ "${FLLIPER_EXPECT_GPUS:-1}" = "1" ] && [ -n "${PROFILE_GPUS:-}" ]; then
    say "GPU-Gate: tree without $ci (older state) -- falling back to the name gate PROFILE_GPUS"
    gpu_name_gate "$rows"
  fi
}

preflight_shm() {
  local size
  size=$(df -B1 --output=size /dev/shm | tail -1 | tr -d ' ')
  [ "$size" -ge $((PROFILE_SHM_MIN_GIB * GIB)) ] \
    || refuse_value SHM SHM "/dev/shm = $((size / GIB)) GiB < ${PROFILE_SHM_MIN_GIB} GiB -- docker run --shm-size (27B: 48g, NF: 16g); never --ipc=host (launcher #1217 would see foreign holders)"
  say "/dev/shm $((size / GIB)) GiB (Minimum ${PROFILE_SHM_MIN_GIB})"
}

preflight_memory() {
  local total avail
  total=$(awk '/^MemTotal:/{print $2}' /proc/meminfo); avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  say "meminfo: MemTotal $((total / 1048576)) GiB, MemAvailable $((avail / 1048576)) GiB; cgroup memory.max $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo ?)"
  # FLLIPER_MEMAVAIL_MIN_GIB (25.09.): a caller with its own, stricter house safeguard (host_acceptance.sh:
  # host threshold + container cap + --oom-score-adj) sets the lower bound itself; otherwise the profile recommendation applies.
  local min=${FLLIPER_MEMAVAIL_MIN_GIB:-${PROFILE_MEMAVAIL_MIN_GIB:-40}} src=profile
  [ -n "${FLLIPER_MEMAVAIL_MIN_GIB:-}" ] && src=FLLIPER_MEMAVAIL_MIN_GIB
  # nemochonk-1219 (h1, NO refusal because of host RAM -- ledger, launcher and start scripts WARN only, one lets it come to an
  # OOM): the threshold is a warning line with the numbers (a planner task), never a refusal; dry run and real start say the same.
  if [ $((avail / 1048576)) -lt "$min" ]; then
    say "HOST-RAM-WARN MEMAVAIL MemTotal $((total / 1048576)) GiB, MemAvailable $((avail / 1048576)) GiB < $min GiB ($src) -- the start goes on (no refusal on host RAM; the OOM killer is the arbiter)${SUB:+ [sub=$SUB]}"
  fi
  pinned_reserve_for_cgroup
}

# NF acceptance 25.09. (the decision b): pinned_host_budget keeps 10 GiB "OS reserve" free, measured against the
# cgroup cap minus nonreclaim. Under a container cap this is double-counted -- protect the host there
# already a cap, --oom-score-adj and the host invariant (cap + 4 GiB <= MemAvailable) -- and it refused when
# NF-RC2 under 82g the HiCache read buffer at the peak (8,73 GB free - 10,74 GB reserve = 0) -> W53/413.
# Hence: with detected cgroup cap SGLANG_PINNED_HOST_RESERVE_GIB=2, otherwise nothing (code default 10 = native).
# A value set by the user always applies. Effective from the trees with the switch (NF-RC2.1, 27B-RC7b); older
# Trees ignore the variable.
pinned_reserve_for_cgroup() {
  local mx
  mx=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
  if [ -n "${_PINNED_BY_CALLER:-}" ]; then
    say "pinned reserve: SGLANG_PINNED_HOST_RESERVE_GIB=${SGLANG_PINNED_HOST_RESERVE_GIB:-} (set by the caller via -e, applies)"
  elif [ -n "${SGLANG_PINNED_HOST_RESERVE_GIB:-}" ]; then
    say "pinned reserve: SGLANG_PINNED_HOST_RESERVE_GIB=${SGLANG_PINNED_HOST_RESERVE_GIB} (set by the profile, cgroup memory.max=$mx)"
  elif [[ $mx =~ ^[0-9]+$ ]]; then
    # 29.09. (27B decision, basic law: no flat-rate reserve): NO fixed value anymore. Under the hood sets
    # the launcher the measured ledger margin (SGLANG_PINNED_HOST_RESERVE_LEDGER_GIB, desk/nf-pinned-reserve-env-0929);
    # the launcher line WEG2-HOST PINNED-RESERVE names value and source. An -e value still applies.
    say "pinned reserve: cgroup memory cap detected ($((mx / GIB)) GiB) -> no fixed value; the launcher sets the measured ledger margin (a value of your own via -e takes precedence)"
  else
    say "pinned reserve: no cgroup memory cap (memory.max=$mx) -> code default (10 GiB)"
  fi
}

preflight_tree() {
  local head
  head=$(git -C "$TREE" rev-parse HEAD 2>/dev/null) || refuse TREE "$TREE is not a git tree: the launcher names the commit it runs from"
  # Two states: the expected revision of the chosen state (image env FLLIPER_REVISION_27B / _NF).
  local want=${FLLIPER_REVISION:-}
  case "${STAND:-}" in 27b) want=${FLLIPER_REVISION_27B:-} ;; nf) want=${FLLIPER_REVISION_NF:-} ;; esac
  [ "$head" = "$want" ] || refuse TREE "HEAD $head != image revision ${want:-?}${STAND:+ (state $STAND)}"
  [ -z "$(git -C "$TREE" status --porcelain)" ] || refuse TREE "tree not clean: $(git -C "$TREE" status --porcelain | head -3 | tr '\n' ' ')"
  say "Tree $TREE @ ${head:0:10} clean"
}

preflight_model() {
  [ -e "$PROFILE_MODEL" ] || refuse MODEL "Model missing: $PROFILE_MODEL (mount read-only at the same path)"
  [ -z "${PROFILE_DRAFT:-}" ] || [ -e "$PROFILE_DRAFT" ] || refuse MODEL "Draft missing: $PROFILE_DRAFT"
  local req
  for req in "${PROFILE_REQUIRED_PATHS[@]:-}"; do   # e.g. GGUF: the tokenizer directory (--tokenizer-path)
    [ -z "$req" ] || [ -e "$req" ] || refuse MODEL "path required by the profile missing: $req"
  done
  local fmt
  fmt=$(detect_format "$PROFILE_MODEL" 2>&1) || refuse MODEL "format detection fails: $fmt"
  say "Model format detected: $fmt ($PROFILE_MODEL)"
  if [ -n "${PROFILE_FORMAT:-}" ] && [ "$fmt" != "$PROFILE_FORMAT" ] && [ "${FLLIPER_FORMAT_CHECK:-1}" = "1" ]; then
    refuse MODEL "profile '$FLLIPER_PROFILE' expects format '$PROFILE_FORMAT', mounted is '$fmt'"
  fi
}

preflight_state() {
  local d
  for d in "$EVIDENCE_DIR" "$STORE_ROOT" "$GPU_ARB/weg2" "$SGLANG_WEG2_TMS_OUT_DIR"; do
    mkdir -p "$d" 2>/dev/null || true
    { touch "$d/.w" && rm -f "$d/.w"; } 2>/dev/null || refuse STATE "not writable: $d"
  done
  # ARB seed (PROBE_RING, calib, corridor samples, census): only add missing files, never overwrite.
  if [ -d "$ARB_SEED" ]; then
    (cd "$ARB_SEED" && find . -type f -print0) | while IFS= read -r -d '' f; do
      [ -e "$GPU_ARB/$f" ] || { mkdir -p "$(dirname "$GPU_ARB/$f")"; cp -p "$ARB_SEED/$f" "$GPU_ARB/$f"; }
    done
  fi
  say "State: evidence=$EVIDENCE_DIR ($(find "$EVIDENCE_DIR" -maxdepth 1 -name '*.D.log' 2>/dev/null | wc -l) D logs as calibration sources), arb=$GPU_ARB, store=$STORE_ROOT"
  if [ -n "${PROFILE_TMPFS_STORE:-}" ]; then
    [ "$(stat -f -c %T "$PROFILE_TMPFS_STORE" 2>/dev/null)" = "tmpfs" ] \
      || refuse_value STORE STORE "$PROFILE_TMPFS_STORE is not a tmpfs (cudaHostRegister on ZFS mmap -> cudaError 1) -- --mount type=tmpfs,dst=$PROFILE_TMPFS_STORE,tmpfs-size=${PROFILE_TMPFS_GIB:-72}g"
    local sz
    sz=$(df -B1 --output=size "$PROFILE_TMPFS_STORE" | tail -1 | tr -d ' ')
    [ "$sz" -ge $(( ${PROFILE_TMPFS_GIB:-72} * GIB )) ] || refuse_value STORE STORE "$PROFILE_TMPFS_STORE = $((sz / GIB)) GiB < ${PROFILE_TMPFS_GIB:-72} GiB"
    clean_tmpfs_store "$PROFILE_TMPFS_STORE"
    mark_tmpfs_store "$PROFILE_TMPFS_STORE"
  fi
  seed_profile_files
}

# NF 25.09. (e): a second serve in the same container would otherwise find ~39 GiB of legacy in the tmpfs store (RAM, counts in the
# container lid). What goes is what an earlier start has made, and nothing else: a folder with our mark in it (mark_tmpfs_store), under
# the name it was made with. Anything beside it is somebody's: the start is refused, and nothing at all has been removed.
# Cleanup happens only if no weg2 process is still alive in this container; otherwise refuse, instead of
# pulling the store out from under the feet of a running boot. Bash regex instead of grep pipe (no SIGPIPE under pipefail).
STORE_MARK=.from-flliper
clean_tmpfs_store() {
  local st=$1 c cmd live=0 old e own=() other=()
  # only REAL processes: process title sglang::scheduler*/detokenizer* or a Python interpreter with -m ...launcher.
  # Whoever only MENTIONS the names (pgrep/grep/inotifywait/bash -c of a watchdog) does not block (seen in test on 25.09.).
  # fLLiper (RENAME_PLAN 8.11, FL3 26.09.): both OLD AND NEW names -- flliper::, -m flliper.srt.pdflip.launcher.
  local re='^(sglang|flliper)::(scheduler|detokenizer)|^[^ ]*python[0-9.]* (.* )?-m (sglang\.srt\.weg2|flliper\.srt\.pdflip)\.launcher( |$)'
  [ -n "$(ls -A "$st" 2>/dev/null)" ] || return 0
  for c in /proc/[0-9]*/cmdline; do
    [ "$c" = "/proc/$$/cmdline" ] && continue
    cmd=$(tr '\0' ' ' < "$c" 2>/dev/null) || continue
    if [[ $cmd =~ $re ]]; then live=1; break; fi
  done
  [ "$live" = 0 ] || refuse STORE "$st not empty and a weg2 process is still alive in this container -- stop it first"
  while IFS= read -r -d '' e; do
    if [ ! -L "$e" ] && [ "$(cat "$e/$STORE_MARK" 2>/dev/null)" = "${e##*/}" ]; then own+=("$e"); else other+=("${e##*/}"); fi
  done < <(find "$st" -mindepth 1 -maxdepth 1 -print0)
  [ "${#other[@]}" = 0 ] || refuse STORE "$st is for the experts of this server alone, and something in it does not carry its mark: $(printf '%q ' "${other[@]:0:6}")(${#other[@]} in all). Nothing was removed. Move it elsewhere, or delete it by hand if nobody needs it, and start again"
  old=$(du -sbc "${own[@]}" 2>/dev/null | tail -n 1 | cut -f1) || old=0
  for e in "${own[@]}"; do   # the mark goes last: a start that is ended in here leaves a folder the next one still knows
    { find "$e" -xdev -mindepth 1 ! -samefile "$e/$STORE_MARK" -delete && rm "$e/$STORE_MARK" && rmdir "$e"; } || refuse STORE "$e: legacy content not deletable"
  done
  say "Store $st cleared: $(( ${old:-0} / 1048576 )) MiB left over from an earlier run in this container"
}

# The experts' folder is made here, with the mark in it, and not by the ranks: by it the next start in this container knows it for its own.
# Which one it is stands in what the ranks are given (--env-p, --env-d), in every profile, also in one made in the dashboard.
mark_tmpfs_store() {
  local st=$1 a top re='(^|;)(FLLIPER|SGLANG)_MOE_EXPERT_STORE_DIR=([^;]+)'
  for a in "${PROFILE_ARGS[@]}"; do
    [[ $a =~ $re ]] && [[ ${BASH_REMATCH[3]} == "$st"/?* ]] || continue
    top=${BASH_REMATCH[3]#"$st"/}; top=$st/${top%%/*}
    [ -d "$top" ] || { mkdir "$top" && printf '%s\n' "${top##*/}" > "$top/$STORE_MARK"; } || refuse STORE "$top cannot be made"
  done
}

# NF 25.09. (c): seed files of the profile (in the image under /opt/flliper/profiles/<line>/, list profiles/<line>.assets)
# to their runtime locations -- ONLY if they are missing there: a mounted evidence/cache directory with its own measurements
# always wins. PROFILE_SEED_EVIDENCE -> $EVIDENCE_DIR (weg2_measured_record.json), PROFILE_SEED_FLLIPER_CACHE (before: _SGLANG_) ->
# ~/.cache/sglang (card_probe.CACHE_DIR: phase_footprint-*.json, card_library.json).
seed_profile_files() {
  local f t n=0 have=0 cache=$CACHE_DIR   # fLLiper step 5: ~/.cache/flliper or ~/.cache/sglang (ep_cache_dir)
  for f in "${PROFILE_SEED_EVIDENCE[@]:-}"; do
    [ -n "$f" ] || continue
    [ -f "$f" ] || refuse STATE "Seed file of the profile missing in the image: $f"
    t="$EVIDENCE_DIR/$(basename "$f")"
    if [ -e "$t" ]; then have=$((have + 1)); else cp -p "$f" "$t"; n=$((n + 1)); fi
  done
  for f in "${PROFILE_SEED_FLLIPER_CACHE[@]:-}" "${PROFILE_SEED_SGLANG_CACHE[@]:-}"; do
    [ -n "$f" ] || continue
    [ -f "$f" ] || refuse STATE "Seed file of the profile missing in the image: $f"
    mkdir -p "$cache"
    t="$cache/$(basename "$f")"
    if [ -e "$t" ]; then have=$((have + 1)); else cp -p "$f" "$t"; n=$((n + 1)); fi
  done
  [ $((n + have)) -eq 0 ] || say "Profile seed: $n file(s) set, $have already present (never overwritten)"
}

BAR1_OK=1; BAR1_WHY=()
preflight_bar1() {
  local params regkeys cap_eff bdf want_drv hdr
  params=$(grep -E '^RegistryDwords:' /proc/driver/nvidia/params 2>/dev/null || true)
  regkeys=${params#RegistryDwords: }
  case "$regkeys" in *RMSmallBarP2PPeerBar1=1*) ;; *) BAR1_OK=0; BAR1_WHY+=("registry key RMSmallBarP2PPeerBar1=1 missing (patched smallbar driver)");; esac
  cap_eff=$(awk '/^CapEff:/{print $2}' /proc/self/status)
  case "$regkeys" in
    *PeerMappingOverride=1*) ;;
    *) if (( (16#$cap_eff >> 21) & 1 )); then :; else BAR1_OK=0; BAR1_WHY+=("neither PeerMappingOverride=1 nor CAP_SYS_ADMIN (barlink_bar1.py:3075-3100)"); fi ;;
  esac
  if [ -c /dev/dmabuf_holder ] && [ -r /dev/dmabuf_holder ] && [ -w /dev/dmabuf_holder ]; then :; else
    BAR1_OK=0; BAR1_WHY+=("/dev/dmabuf_holder missing/not rw (--device /dev/dmabuf_holder)"); fi
  for bdf in "${BDFS[@]}"; do
    [ -w "/sys/bus/pci/devices/$bdf/resource1_wc" ] || { BAR1_OK=0; BAR1_WHY+=("/sys/bus/pci/devices/$bdf/resource1_wc not writable (-v /sys/devices:/sys/devices, never all of /sys; host permissions 0666)"); }
  done
  hdr=${SGLANG_BARLINK_BAR1_NV_SOURCE:-/opt/nvidia-open-595}/src/common/sdk/nvidia/inc/nvos.h
  [ -f "$hdr" ] || { BAR1_OK=0; BAR1_WHY+=("NV headers missing under ${SGLANG_BARLINK_BAR1_NV_SOURCE:-/opt/nvidia-open-595} (image built with WITH_NV_HEADERS=0; mount the headers of the RUNNING driver or build with WITH_NV_HEADERS=1)"); }
  want_drv=$(jq -r '.driver_expected // empty' "$BUILD_INFO" 2>/dev/null || true)
  if [ -f "$hdr" ] && [ -n "$want_drv" ] && [ "${DRIVER_SEEN:-}" != "$want_drv" ] && [ "${SGLANG_BARLINK_BAR1_NV_SOURCE:-/opt/nvidia-open-595}" = "/opt/nvidia-open-595" ]; then
    BAR1_OK=0; BAR1_WHY+=("driver ${DRIVER_SEEN:-?} != header version in the image $want_drv (UAPI is version-bound, barlink_bar1_ext.py:14-21)")
  fi
  if [ "$BAR1_OK" = "1" ]; then say "BAR1 chain complete (registry keys: $regkeys)"; else say "BAR1 chain incomplete: ${BAR1_WHY[*]}"; fi
}

# JIT/autotune caches (risk F): FlashInfer-JIT and autotuning cost per (shape, M) 5-29 s on the first
# call; the sglang autotune cache (SGLANG_CACHE_DIR/flashinfer/autotune), the FlashInfer cache (FLASHINFER_WORKSPACE_BASE
# -> ~/.cache/flashinfer: JIT, cubins, autotune) and the CuTe-DSL cache must reside on PERSISTENT volumes, otherwise
# every restart pays for that from scratch. If a cache sits in the container layer: loud warning (no abort -- a
# throwaway run may be cold). PER STATE separated: the state stamps every mounted cache volume (.flliper-stand);
# if a volume carries the stamp of the OTHER state, it is refused (two states never on one cache).
preflight_caches() {
  local d m st p
  for d in "${FLASHINFER_WORKSPACE_BASE:-$HOME}/.cache/flashinfer" "${CUTE_DSL_CACHE_DIR:-/root/.cache/cute-dsl}" \
           "${SGLANG_CACHE_DIR:-$CACHE_DIR}" "${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions}" "$HOME/.cache/tvm-ffi" \
           "${TRITON_CACHE_DIR:-$HOME/.triton}"; do
    mkdir -p "$d" 2>/dev/null || true
    m=nein; p=$d; while [ "$p" != / ] && [ "$p" != . ]; do if mountpoint -q "$p" 2>/dev/null; then m=ja; break; fi; p=$(dirname "$p"); done   # itself, or a folder above it (one volume for all of /root/.cache)
    if [ "$m" = nein ]; then
      say "WARN CACHE not persistent: $d lies in the container layer -- JIT/autotune (5-29 s per shape) on EVERY restart; -v <volume>:$d"
      continue
    fi
    [ -n "${STAND:-}" ] || continue
    st=$(cat "$d/.flliper-stand" 2>/dev/null || cat "$d/.htsglang-stand" 2>/dev/null || true)   # .htsglang-stand: timestamp from before the product rename
    if [ -n "$st" ] && [ "$st" != "$STAND" ]; then
      refuse CACHE "$d carries the stamp of state '$st', this run is state '$STAND' -- one cache volume per state"
    fi
    if [ -z "$st" ]; then FIRST_BOOT_CACHE=1; echo "$STAND" > "$d/.flliper-stand" 2>/dev/null || true; fi
    say "Cache $d persistent (state ${STAND:-?})"
  done
}

run_preflight() {
  ep_cache_link   # fLLiper step 5: the other cache name points at the volume (before preflight_caches and the seed)
  preflight_caches
  preflight_gpus
  preflight_shm
  preflight_memory
  preflight_tree
  preflight_model
  preflight_state
  preflight_bar1
}

nccl_barlink_off() {   # barlink COMPLETELY off: no leftover variables that would still let barlink build without flags
  local v
  for v in SGLANG_BARLINK SGLANG_BARLINK_TRANSPORT SGLANG_BARLINK_PP_TRANSPORT; do
    if [ -n "${!v+x}" ]; then say "nccl: $v='${!v}' removed from the environment"; unset "$v"; fi
  done
}

resolve_transport() {
  : "${FLLIPER_TRANSPORT:=bar1}"
  local nccl_status=${PROFILE_NCCL_STATUS:-unproven}
  case "$FLLIPER_TRANSPORT" in
    bar1)
      [ "$BAR1_OK" = "1" ] || refuse TRANSPORT "bar1 requested, BAR1 chain incomplete: ${BAR1_WHY[*]} -- no switch to NCCL without an explicit FLLIPER_TRANSPORT=nccl"
      TRANSPORT=bar1 ;;
    nccl)
      TRANSPORT=nccl
      [ "$nccl_status" = "proven" ] || say "WARN: NCCL is UNBELEGT for profile '$FLLIPER_PROFILE' (never booted) -- explicitly requested, runs" ;;
    auto)
      refuse TRANSPORT "'auto' does not exist (F7: bar1 is the default, nccl only explicitly) -- FLLIPER_TRANSPORT=bar1 or =nccl" ;;
    *) refuse TRANSPORT "FLLIPER_TRANSPORT='$FLLIPER_TRANSPORT' (bar1|nccl)" ;;
  esac
  [ "$TRANSPORT" = "nccl" ] && nccl_barlink_off
  say "TRANSPORT=$TRANSPORT (requested $FLLIPER_TRANSPORT). Evidence after the boot: per group 'ACHIEVED=bar1' or no barlink line"
}

# --- Selftest without GPU ------------------------------------------------------------
if [ "$SUB" = "selfcheck" ]; then
  preflight_tree
  FLLIPER_PKG=$PKG "$PY" - <<'EOF'
import os, pathlib
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
# Two stands (25.09.): sglang must come from the tree of the chosen stand, never from site-packages.
# fLLiper: old tree sglang, renamed flliper (FLLIPER_PKG determined by the entrypoint from the tree).
import importlib
_pkg = os.environ.get("FLLIPER_PKG", "sglang")
sglang = importlib.import_module(_pkg)
_tree = os.environ.get("FLLIPER_TREE", "")
print(_pkg, getattr(sglang, "__version__", "?"), "from", sglang.__file__)
if _tree and not sglang.__file__.startswith(_tree + "/"):
    print(f"SELFCHECK FEHLER: {_pkg} does not come from the state tree {_tree}")
    raise SystemExit(1)
try:
    print("nccl", torch.cuda.nccl.version())
except Exception as e:  # noqa: BLE001
    print("nccl version unreadable:", e)
import flashinfer
print("flashinfer", flashinfer.__version__)
root = pathlib.Path.home() / ".cache/flashinfer" / flashinfer.__version__
for d in ("120f", "86"):
    ops = sorted(p.name for p in (root / d / "cached_ops").glob("*") if (p / f"{p.name}.so").exists())
    print(f"flashinfer {d}: {len(ops)} prebuilt modules")
ext = pathlib.Path(os.environ.get("TORCH_EXTENSIONS_DIR", pathlib.Path.home() / ".cache/torch_extensions"))
print("torch_extensions:", sorted(str(p.relative_to(ext)) for p in ext.glob("*/*") if p.is_dir()))
# Acceptance 25.09.: the image provided the extensions under .../py312_cu130/<name>/, at runtime torch searched
# (TORCH_EXTENSIONS_DIR set) under .../<name>/ and built two new. That's why here the EFFECTIVE search path of torch.
from torch.utils import cpp_extension as _ce
_miss = []
for _so in sorted(ext.glob("**/*.so")):
    _name = _so.parent.name
    if _so.name != f"{_name}.so":
        continue
    # torch remains the authority for the path; _get_build_directory creates the directory though, if it is missing --
    # an EMPTY directory newly created in the process is removed again (mounted cache volumes stay clean).
    _want = pathlib.Path(_ce._get_build_directory(_name, verbose=False)) / f"{_name}.so"
    if not _want.exists():
        _miss.append(f"{_name} (located at {_so.parent}, torch searches {_want.parent})")
        try:
            _want.parent.rmdir()
        except OSError:
            pass
print("torch_extensions at the effective search path:", "all" if not _miss else f"FEHLEN {len(_miss)}: " + "; ".join(_miss))
if _miss:
    print("SELFCHECK FEHLER: prebuilt extensions are not where torch searches at runtime -- the first boot rebuilds")
    raise SystemExit(1)
print("tvm-ffi seed:", len(list((pathlib.Path.home() / ".cache/tvm-ffi").glob("*"))), "entries")
# the flliper import folds the legacy env spellings onto FLLIPER_PDFLIP_* (srt/name_compat.py), so read both
tms = [p.name for p in pathlib.Path(os.environ.get("FLLIPER_PDFLIP_TMS_OUT_DIR") or os.environ.get("SGLANG_WEG2_TMS_OUT_DIR") or "/opt/flliper/tms").glob("*.so")]
print("tms preload:", tms)
cu13 = pathlib.Path(os.environ.get("SGLANG_WEG2_VENV", "/opt/venv")) / "lib/python3.12/site-packages/nvidia/cu13/lib"
print("cu13 libcudart.so (rig link):", (cu13 / "libcudart.so").exists())
if not tms:
    # The launcher builds the hook on every boot (build_tms_preload) and refuses if that fails.
    print("SELFCHECK FEHLER: no TMS preload in the image -- every weg2 boot would be refused (Weg2LaunchRefused)")
    raise SystemExit(1)
nv = pathlib.Path(os.environ.get("SGLANG_BARLINK_BAR1_NV_SOURCE", "/opt/nvidia-open-595"))
print("NV headers in the image:", (nv / "src/common/sdk/nvidia/inc/nvos.h").is_file())
EOF
  # Reference is the wheel with which THIS image was built (BUILD_INFO.kernel_wheel_sha256; the build checks it
  # already at stage 19), not the pin of an older wheel frozen in the tree (rc8duo2: 86;120a wheel 605c54e7...
  # against tree pin 67f03cfa... = wrong selfcheck failure). Without BUILD_INFO entry: tree pin as before.
  KW_SHA=$(jq -r '.kernel_wheel_sha256 // empty' "$HOME_DIR/BUILD_INFO.json" 2>/dev/null || true)
  if [ -n "$KW_SHA" ]; then KW_ARG=(--expect-sha256 "$KW_SHA"); else KW_ARG=(--expect-pinned-sha256); fi
  "$PY" -I "$TREE/python/$PKG/srt/utils/kernel_dist_guard.py" \
      --site-packages "$VENV/lib/python3.12/site-packages" --require-arm "${KW_ARG[@]}"
  exit 0
fi

run_preflight
resolve_transport
[ "$SUB" = "preflight" ] && { say "PREFLIGHT done -- no launch"; exit 0; }
# acceptance finding C (25.09.): T0b ran past the entrypoint, with the 7-arch list of the image ENV, and built 3 barlink-
# Variants (~6 min). Here the probe runs AFTER environment cleanup and preflight, i.e. with the group union like serve.
if [ "$SUB" = "bar1probe" ]; then
  [ "$TRANSPORT" = "bar1" ] || refuse MODE "bar1probe requires FLLIPER_TRANSPORT=bar1 (is $TRANSPORT)"
  [ $# -gt 0 ] || set -- 0,1,2 29700
  say "BAR1-PROBE: benchmark/bar1_graph_check.py $*"
  cd "$TREE" && exec "$PY" benchmark/bar1_graph_check.py "$@"
fi

LAUNCH=(-m "$LAUNCHER_MOD" --tree "$TREE" --tag "$FLLIPER_BOOT_TAG" --transport "$TRANSPORT" "${PROFILE_ARGS[@]}")
if [ "${FLLIPER_FORCE:-0}" = 1 ]; then
  LAUNCH+=(--force)
  say "FORCE: value refusals are bypassed (FORCED-PAST in the log), this boot writes no records; not bypassed: occupancy, missing model, architecture"
fi
# build window cap (rc8b boot dkr27bbar109251735: D died in the graph capture, the JIT cold-build window
# stood open 160 s at cap 60 s). The launcher WRITES SGLANG_BARLINK_BUILD_WINDOW_CAP_S itself from its flag
# --barlink-build-window-cap-s (default 60, launcher.py:2185/5654) -- an env variable alone would be ineffective. Hence:
#   Profile already carries the flag  -> unchanged
#   caller sets the env        -> passed through as a flag (takes precedence, otherwise the launcher would silently overwrite it)
#   first boot on empty cache, and every start of the 27B -> 7200 s. An image that brings kernels for some cards looks like a warm cache on all the others: the window then stands open
#   for as long as the slowest rank compiles (one module of FlashInfer took 8 minutes for an RTX 5090), and past the cap the others' polling ends the group. The cap only ends a hang
_bw_in_profile=0; for _a in "${PROFILE_ARGS[@]}"; do [ "$_a" = "--barlink-build-window-cap-s" ] && _bw_in_profile=1; done
grep -q -- '--barlink-build-window-cap-s' "$TREE/python/$PKG/srt/$PDF/launcher.py" 2>/dev/null || _bw_in_profile=2   # this code state does not know the flag
if [ "$_bw_in_profile" != 0 ]; then :
elif [ -n "$_BWCAP_BY_CALLER" ]; then
  LAUNCH+=(--barlink-build-window-cap-s "$_BWCAP_BY_CALLER")
  say "Build-Window-Cap $_BWCAP_BY_CALLER s (from the caller, SGLANG_BARLINK_BUILD_WINDOW_CAP_S)"
elif [ "$FIRST_BOOT_CACHE" = 1 ] && [ "$SUB" = serve ]; then
  LAUNCH+=(--barlink-build-window-cap-s 7200)
  say "ERSTER BOOT on an empty cache volume: Build-Window-Cap 7200 s instead of 60 s (JIT cold build during the graph capture)"
elif [ "${STAND:-${FLLIPER_LINE:-}}" = 27b ]; then
  # (rc8b INT8 and GGUF, both WITHOUT new compiles): the graph capture of the DFlash draft-
  # Workers (decode bs1..6) hold the window open in the container for 145-160 s (rc8a: 227 s);
  # after the 60 s cap the abort-word polling runs again -> Bar1CollectiveAborted (all_reduce).
  LAUNCH+=(--barlink-build-window-cap-s 7200)
  say "Build-Window-Cap 7200 s instead of the launcher default 60 s (27B: draft graph capture in the container ~150-230 s warm, much longer where kernels are compiled)"
fi
unset _a _bw_in_profile
# What waits on a card meanwhile waits 40 times as long as usual, about a quarter of an hour, and no longer than the cap: the cap alone decides (utils/jit_cold_build.capped_cold_build_deadline)
export FLLIPER_JIT_COLD_BUILD_TIMEOUT_MULT=${FLLIPER_JIT_COLD_BUILD_TIMEOUT_MULT:-400}
# BAR1 connection deadline on the FIRST boot on an empty cache (NF death on the first flip in the container: D offered
# its BAR1 windows only turn on after ~7 min -- cold JIT --, P gave up after 240 s, bar1_lanes.py:945 SGLANG_WEG2_BAR1_CONNECT_S,
# fell back to the host ring). The launcher does NOT write this variable (unlike the build window cap): env is enough.
# Both states; only if neither caller nor profile set them.
if [ "$FIRST_BOOT_CACHE" = 1 ] && [ "$SUB" = serve ] && [ -z "$_BAR1CONN_BY_CALLER" ] && [ -z "${SGLANG_WEG2_BAR1_CONNECT_S:-}" ]; then
  export SGLANG_WEG2_BAR1_CONNECT_S=7200
  say "ERSTER BOOT on an empty cache volume: SGLANG_WEG2_BAR1_CONNECT_S=7200 instead of 240 (the BAR1 windows of the counter group come late after a cold JIT)"
elif [ "$SUB" = serve ] && [ -z "$_BAR1CONN_BY_CALLER" ] && [ -z "${SGLANG_WEG2_BAR1_CONNECT_S:-}" ]; then
  # Warm the same (480 s until 0.1): group P waits from its own start on, and D may compile all that time. The rule belongs here,
  # not in the profile -- a profile value (sourced above) switched the cold-start rule above off, because it only triggers if the variable is still empty.
  export SGLANG_WEG2_BAR1_CONNECT_S=7200
  say "SGLANG_WEG2_BAR1_CONNECT_S=7200 (P waits for D's windows from its own start on)"
fi
cd "$TREE"

if [ "$SUB" = "dryrun" ]; then
  say "DRY-RUN: $PY ${LAUNCH[*]} --dry-run $*"
  CUDA_VISIBLE_DEVICES="" exec "$PY" "${LAUNCH[@]}" --dry-run "$@"
fi
[ "$SUB" = "serve" ] || refuse MODE "unknown weg2 submode '$SUB'"

STATE=$GPU_ARB/weg2/boot_${FLLIPER_BOOT_TAG}.json   # launcher.py:14258-14259
LOGCOPY=$EVIDENCE_DIR/docker_${FLLIPER_BOOT_TAG}
mkdir -p "$LOGCOPY"

archive_artifacts() {   # secure runtime artifacts from GPU_ARB (only named files, never key files)
  local f
  for f in "$GPU_ARB"/deadman_"${FLLIPER_BOOT_TAG}"_*.out "$GPU_ARB"/memts_weg2_"${FLLIPER_BOOT_TAG}".csv \
           "$GPU_ARB"/preflight_weg2_"${FLLIPER_BOOT_TAG}".log "$STATE" "$GPU_ARB/weg2/boot_${FLLIPER_BOOT_TAG}.logpath"; do
    [ -f "$f" ] && cp -p "$f" "$LOGCOPY/" 2>/dev/null || true
  done
}

TORN=0
LPID=""
teardown() {
  [ "$TORN" = "1" ] && return 0; TORN=1
  say "TEARDOWN ($1)"
  [ -n "$LPID" ] && kill -TERM "$LPID" 2>/dev/null && sleep 2
  if declare -F userdash_stop >/dev/null; then userdash_stop; fi   # userdash (USERDASH-DELTA-1001)
  if declare -F rigdash_stop >/dev/null; then rigdash_stop; fi     # rigdash editor (order 1995)
  if [ -f "$STATE" ]; then
    "$PY" -m "$LAUNCHER_MOD" --tree "$TREE" --tag "$FLLIPER_BOOT_TAG" --teardown "$STATE" \
      >> "$LOGCOPY/teardown.log" 2>&1 || say "teardown rc=$? (see $LOGCOPY/teardown.log)"
  fi
  archive_artifacts
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  after teardown: /' >&2 || true
}
# Signals arrive immediately during `wait`. Give docker stop -t 180 (TERM -> wait -> KILL).
trap 'teardown SIGTERM; exit 0' TERM INT

# userdash (USERDASH-DELTA-1001.md): only if the image carries it (/opt/flliper/userdash,
# build with USERDASH_REV) and FLLIPER_USERDASH/FLLIPER_USERDASH is not 0; only reading against :$FRONT_PORT.
if [ -f /opt/flliper/userdash/entrypoint_userdash.sh ]; then . /opt/flliper/userdash/entrypoint_userdash.sh && userdash_start; fi
# rigdash profile editor (order 1995): only if the image carries the package (build with RIGDASH_REV) and
# FLLIPER_RIGDASH/FLLIPER_RIGDASH is not 0; port 30081, no access protection (README: -p 127.0.0.1:30081:30081). The planer tree is
# the stand of the started profile family ($STAND). If it fails, the server boots anyway.
if [ -f /opt/flliper/rigdash/entrypoint_rigdash.sh ]; then . /opt/flliper/rigdash/entrypoint_rigdash.sh && rigdash_start; fi
say "LAUNCH: $PY ${LAUNCH[*]} $*"
"$PY" "${LAUNCH[@]}" "$@" > >(tee -a "$LOGCOPY/launcher.log") 2>&1 &
LPID=$!
set +e
wait "$LPID"
rc=$?
set -e
LPID=""
if [ "$rc" != "0" ]; then
  # A refusal after the first spawn is aborted by the launcher itself (cli()).
  say "Launcher rc=$rc -- boot did not come about (launcher log: $LOGCOPY/launcher.log)"
  archive_artifacts
  exit "$rc"
fi

if [ "$D_ONLY" = 1 ]; then
  say "LAUNCHED (D-only) -- supervising: D server :$FRONT_PORT (liveness /health; NO front, no /weg2/state)"
  SUPERVISE_RE="launch_server .*--port ${FRONT_PORT}( |\$)"; SUPERVISE_WHAT=D-Server
else
  say "LAUNCHED -- supervising: front :$FRONT_PORT (liveness /health, readiness /weg2/state == serving)"
  # fLLiper (RENAME_PLAN 8.11): in the renamed tree the front is called flliper.srt.pdflip.front.
  SUPERVISE_RE="(sglang[.]srt[.]weg2|flliper[.]srt[.]pdflip)[.]front .*--port ${FRONT_PORT}"; SUPERVISE_WHAT=Front
fi
# A front that has stopped ("PDFLIP STOP W..": a group has died, for one) goes on as a process and answers every request with 503. Nothing brings it
# back, so the container ends, says why, and a restart policy (docker run --restart on-failure) starts the server anew. Asked twice in a row: the
# answers to the requests that were open are out by then, and the group's own last lines are written.
STOPPED=0
while :; do
  if ! pgrep -f "$SUPERVISE_RE" >/dev/null; then
    say "${SUPERVISE_WHAT} process is gone -> teardown"
    teardown "$(printf '%s' "$SUPERVISE_WHAT" | tr '[:upper:]' '[:lower:]')-dead"
    exit 1
  fi
  HEALTH=$(curl -sS -m 8 "http://127.0.0.1:${FRONT_PORT}/health" 2>/dev/null || true)
  case "$HEALTH" in
    *'"state": "STOP"'*) STOPPED=$((STOPPED + 1)) ;;
    *) STOPPED=0 ;;
  esac
  if [ "$STOPPED" -ge 2 ]; then
    WHY=$(printf '%s' "$HEALTH" | sed -n 's/.*"stop": "\([^"]*\)".*/\1/p' | cut -c1-300)
    say "SERVER STOPPED, it does not serve any more: ${WHY:-the front gave no reason} -> teardown"
    teardown "front-stopped"
    say "SERVER STOPPED: ${WHY:-the front gave no reason}. The container ends (exit 1); start it again. Logs: $LOGCOPY and the evidence folder"
    exit 1
  fi
  sleep 5 & wait $!
done
