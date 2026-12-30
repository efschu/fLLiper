# shellcheck shell=bash
# PLANER-3090 1021: shared helpers of the 3090 profiles (27b-3x3090.env, 27b-nvfp4-3x3090.env, 27b-nvfp4-dual-3x3090.env).
# Each change against the rig profile is a RULE of the profile planner (pdflip/propose.py, PLANER-3090 1021) for N identical cards,
# no measurement on a 3090 (EXTRAPOLATION): the first boot on the cards is the measurement (FLLIPER_FORCE=1, see head of the profiles).

# _p3090_set FLAG VALUE: the last occurrence of FLAG in PROFILE_ARGS gets VALUE (argparse: the last one wins), otherwise appended.
_p3090_set() {
  local _f=$1 _v=$2 _k _hit=-1
  for ((_k = 0; _k < ${#PROFILE_ARGS[@]}; _k++)); do [ "${PROFILE_ARGS[_k]}" = "$_f" ] && _hit=$_k; done
  if [ "$_hit" -ge 0 ]; then PROFILE_ARGS[_hit + 1]=$_v; else PROFILE_ARGS+=("$_f" "$_v"); fi
}
# _p3090_drop FLAG: every occurrence of FLAG along with its value from PROFILE_ARGS.
_p3090_drop() {
  local _f=$1 _o=() _k
  for ((_k = 0; _k < ${#PROFILE_ARGS[@]}; _k++)); do
    if [ "${PROFILE_ARGS[_k]}" = "$_f" ]; then _k=$((_k + 1)); continue; fi
    _o+=("${PROFILE_ARGS[_k]}")
  done
  PROFILE_ARGS=("${_o[@]}")
}
# _p3090_apply N: the planner rules for N x RTX 3090 on PROFILE_ARGS (derivation per row in the report planer-3090-profile-1021.md).
_p3090_apply() {
  local n=$1 i reserve="" trim="" l15=""
  for ((i = 0; i < n; i++)); do
    reserve+="${reserve:+,}0"        # --user-reserve-mib: memory for other programs, launcher default 0
    trim+="${trim:+,}0"              # D-Extend-Trim: 3080 class 0 (only the 5090 = TP0 died on the extend, rig 1200,0,0)
    if [ "$i" -gt 0 ]; then l15+="${l15:+,}c$i=1792"; fi   # L1.5: c0 = refill rank (cap 0, like rig); otherwise smallest stop of the 3080 class (rig c1=7616,c2=1792)
  done
  _p3090_set --user-reserve-mib "$reserve"
  _p3090_set --d-tp-objective maxkv  # same cards: decode-bs1 = rate ratio 1:1:1 = maxkv vector; without W61 (no card rate of the 3090)
  _p3090_set --d-reshard off         # d_reshard is built on RC9_BASE 58,25,25 (5090:3080:3080); same cards: nothing to redistribute
  _p3090_drop --d-reshard-presets
  _p3090_drop --pp-stage-ratio       # the rig cut (27B-NVFP4 49,8,7) applies to the 5090; the cut solver computes it for the cards
  _p3090_drop --pp-attn-stage-ratio
  _p3090_set --env-d "FLLIPER_PDFLIP_EXTEND_TRIM_MIB=$trim"
  P3090_L15_MIB=$l15
}

# ---- NCARDS 1021: Setter for the words WITHIN the group strings (--extra-p/--extra-d, --env-p/--env-d), which ``tools/ncards_profile_gen.py``
# derives from the profile planner's proposal (propose, stage A). Same rules as ``propose.LaunchArgv``: a value is set right on the spot
# replaced, nothing else appended or rebuilt on the string; if the word is missing, it is appended. Both spellings of the group string
# ("--extra-p TEXT" and "--extra-p=TEXT") are read and written back in their notation.
# _p3090_gfind FLAG: sets _GI (index of the text in PROFILE_ARGS, last occurrence, -1 = missing) and _GM (sep | eq | none).
_p3090_gfind() {
  local _f=$1 _k
  _GI=-1 _GM=none
  for ((_k = 0; _k < ${#PROFILE_ARGS[@]}; _k++)); do
    if [ "${PROFILE_ARGS[_k]}" = "$_f" ]; then _GI=$((_k + 1)) _GM=sep
    elif [[ "${PROFILE_ARGS[_k]}" == "$_f="* ]]; then _GI=$_k _GM=eq; fi
  done
}
_p3090_gread() { if [ "$_GM" = eq ]; then printf '%s' "${PROFILE_ARGS[_GI]#*=}"; else printf '%s' "${PROFILE_ARGS[_GI]}"; fi; }
_p3090_gwrite() { if [ "$_GM" = eq ]; then PROFILE_ARGS[_GI]="$1=$2"; else PROFILE_ARGS[_GI]=$2; fi; }
# _p3090_extra G FLAG VALUE: replace the word "FLAG VALUE" in the --extra-G-String (appended, if FLAG is missing).
_p3090_extra() {
  local _g=$1 _f=$2 _v=$3 _t
  _p3090_gfind "--extra-$_g"
  if [ "$_GM" = none ]; then PROFILE_ARGS+=("--extra-$_g" "$_f $_v"); return; fi
  _t=$(_p3090_gread)
  if printf '%s' "$_t" | grep -qE "(^|[[:space:]])${_f}([[:space:]]|=)"; then
    _t=$(printf '%s' "$_t" | sed -E "s#(^|[[:space:]])${_f}([[:space:]]+|=)[^[:space:]]+#\\1${_f} ${_v}#")
  else
    _t="$_t $_f $_v"
  fi
  _p3090_gwrite "--extra-$_g" "$_t"
}
# _p3090_extra_drop G FLAG: take the word together with the value from the --extra-G-String.
_p3090_extra_drop() {
  local _g=$1 _f=$2 _t
  _p3090_gfind "--extra-$_g"
  [ "$_GM" != none ] || return 0
  _t=$(_p3090_gread | sed -E "s#(^|[[:space:]])${_f}([[:space:]]+|=)[^[:space:]]+##; s#^[[:space:]]+##")
  _p3090_gwrite "--extra-$_g" "$_t"
}
# _p3090_env G KEY VALUE: replace "KEY=VALUE" in the --env-G-String (appended if KEY missing).
_p3090_env() {
  local _g=$1 _k=$2 _v=$3 _t
  _p3090_gfind "--env-$_g"
  if [ "$_GM" = none ]; then PROFILE_ARGS+=("--env-$_g" "$_k=$_v"); return; fi
  _t=$(_p3090_gread)
  if printf '%s' "$_t" | grep -qE "(^|;)${_k}="; then
    _t=$(printf '%s' "$_t" | sed -E "s#(^|;)${_k}=[^;]*#\\1${_k}=${_v}#")
  else
    _t="$_t;$_k=$_v"
  fi
  _p3090_gwrite "--env-$_g" "$_t"
}
# _p3090_env_drop G KEY: Take "KEY=..." from the --env-G-String.
_p3090_env_drop() {
  local _g=$1 _k=$2 _t
  _p3090_gfind "--env-$_g"
  [ "$_GM" != none ] || return 0
  _t=$(_p3090_gread | sed -E "s#(^|;)${_k}=[^;]*##; s#^;##")
  _p3090_gwrite "--env-$_g" "$_t"
}
# _p3090_form KEY VALUE: a globally exported form env of the proposal (launcher copies os.environ into front + both groups); takes effect as soon as the profile
# profile_form_env() calls via _p3090_form_apply (see the NF/27B profiles). _form comes from the entrypoint.
P3090_FORM=()
_p3090_form() { P3090_FORM+=("$1" "$2"); }
_p3090_form_apply() {
  local _k
  for ((_k = 0; _k < ${#P3090_FORM[@]}; _k += 2)); do _form "${P3090_FORM[_k]}" "${P3090_FORM[_k + 1]}"; done
}
