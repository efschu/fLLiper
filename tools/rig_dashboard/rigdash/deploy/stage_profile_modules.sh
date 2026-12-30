#!/bin/bash
# Deploy PROPOSAL order 1984 (B): stage the planner modules of the profile editor.  STAGED: the lead runs --apply, not the desk.
#
# WHY: install.sh deploys python/flliper of the DASHBOARD revision to /opt/rigdash/planner.  This revision (dashboard line) carries the
# compute modules of the editor NOT (profile_json, refusals, profile_catalog(+_curated), model_profile, hardware_profile, profile_couplings,
# expert_residency, pp_cut): they are on the PYTHON release branches (desk/profil-editor-release-27b-1005 or -nf-1005).  Without them
# the editor replies with "no planner tree ..." (route /api/profil/*), the hardware profile with "no planner tree with hardware_profile.py"
# and the bars/topology with "no planner tree with planner/profile_couplings.py".
#
# WHAT: places the FULL tree python/flliper of revision <rev> (git archive, ~80 MiB, as install.sh does it for the planner) under
#   <root>/profil/releases/<sha>/python/flliper
# off and atomically switches <root>/profil/current to it.  Full, because the child process (coupling worker, couplings_worker.py) with the Python of the
# flliper environment makes a real `import flliper.srt.planner.profile_couplings` / `flliper.srt.pdflip.topology` (PYTHONPATH = this tree goes
# the editable install of the env); the dashboard's file-path loaders (profil.py, hwprofil.py, modellprofil.py) find their
# Files in the same tree.  The existing card planner tree (<root>/current, GATE_REV) stays UNTOUCHED.
#
# Call:
#   stage_profile_modules.sh [--check] <rev>              only check (default): which files in <rev>? what is staged? NO writing
#   stage_profile_modules.sh --dry-run <rev>              like --check, additionally names every action that --apply would perform; NO writing
#   stage_profile_modules.sh --apply <rev>                writes (only under <root>), idempotent: a state already staged is not unpacked again,
#                                                        an unchanged `current` is not set again
#   stage_profile_modules.sh --unit-flags [<rev>]         prints the unit rows (no writing, no checking of the revision needed)
# Options: --root <dir>   root of the store (default /opt/rigdash/kartenplan, env RIGDASH_STAGE_ROOT)
# Env:      RIGDASH_REPO   the repo from which archiving is done (default: this script's repo)
# Exit:     0 ok / 3 refused (revision unknown or files missing) / 2 call error.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=${RIGDASH_REPO:-$(git -C "$here" rev-parse --show-toplevel)}
root=${RIGDASH_STAGE_ROOT:-/opt/rigdash/kartenplan}
mode=check
rev=""

#: (pdflip/hw_sim.py: SM count "datasheet" of the hardware profile, hardware_profile._load_hw_sim loads it relative to the tree)
#: relative to python/flliper/srt/ -- all that the dashboard process (via file path) and child process (via import) need for the editor
REQUIRED=(
  pdflip/profile_json.py pdflip/refusals.py pdflip/profile_catalog.py pdflip/profile_catalog_curated.py
  pdflip/model_profile.py pdflip/card_identity.py pdflip/topology.py pdflip/hw_sim.py
  rigmon/hardware_profile.py
  planner/profile_couplings.py planner/expert_residency.py planner/pp_cut.py
)
#: the package roots, without which the child process cannot import
#: (flliper/srt deliberately has NO __init__.py in the repo: namespace package, measured against fa9e7d5c4c)
REQUIRED_ROOT=(__init__.py srt/planner/__init__.py srt/pdflip/__init__.py srt/rigmon/__init__.py)

usage() { sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' | head -40 >&2; exit 2; }

unit_flags() {
  local tree="$root/profil/current/python"
  cat <<EOF
# --- rig-dashboard.service (Drop-in: systemctl edit rig-dashboard) ------------------------------------------------------
# The lead sets it; this script does not change any unit.
[Service]
# ONE tree for editor, model profile, hardware profile AND the coupling worker (--profile-tree, env RIGDASH_PROFIL_TREE).
# The card-planner tree (KARTENPLAN_TREE or $root/current) stays as it is.
Environment=RIGDASH_PROFIL_TREE=$tree
# The release profiles of THIS tree (renamed flags/ENV), with staged; the old location ${FLLIPER_RIG_ROOT:-/srv/flliper}/gpu-arb/docker/profiles_release carries the flag names before the renaming:
Environment=RIGDASH_PROFILES_RELEASE_DIR=$root/profil/current/docker/flliper/profiles_release
# Python of the flliper environment for the coupling worker (bars, topology verdict of the dry run). Rig default, in the container the image Python:
Environment=RIGDASH_COUPLINGS_PYTHON=${FLLIPER_RIG_ROOT:-/srv/flliper}/htsglang-gpu/.venv/bin/python
# The worker (import flliper, torch) sits in the unit's cgroup: measured RSS 612 MiB after the first topology call, the unit was at
# MemoryCurrent 487 MiB / MemoryPeak 715 MiB against MemoryMax=1G.  Without more room the OOM killer kills the worker or the dashboard:
MemoryMax=2G
# ExecStart for the flags (each has an env equivalent; flag wins):
#   --profile-tree            $tree
#   --couplings-python       ${FLLIPER_RIG_ROOT:-/srv/flliper}/htsglang-gpu/.venv/bin/python        (env RIGDASH_COUPLINGS_PYTHON)
#   --profiles-release-dir   ${FLLIPER_RIG_ROOT:-/srv/flliper}/gpu-arb/docker/profiles_release     (env RIGDASH_PROFILES_RELEASE_DIR; the release .env of the editor)
#   --profile-dir            /var/lib/flliper/profiles                     (Env FLLIPER_PROFILES_DIR; user profiles JSON, same location as the entrypoint)
#   --model-root             ${FLLIPER_MODELS_DIR:-/models}    (repeatable, env RIGDASH_MODEL_ROOTS; estimating the model profile reads ONLY below it)
#   --edition release                                                       (env RIGDASH_EDITION; the published output)
# ONLY rig output (--edition rig), blocked in release (charges gpuq):
#   --hw-measure-tree <full flliper tree>/python   (must carry rigmon/card_probe.py)
#   --hw-python       <interpreter with torch + sgl_kernel>
#   --hw-prefix       'systemd-run --scope -q -p MemoryMax=6G'
#   --hw-tree         only needed if the hardware is to come from a different tree than --profile-tree (env HWPROFIL_TREE)
# Check after the restart:  curl -s localhost:8890/api/profil/list | head -c 300      (planner_tree = $tree)
#                             curl -s localhost:8890/api/hwprofil | head -c 300         (ok: true)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --check) mode=check ;;
    --dry-run) mode=dry ;;
    --apply) mode=apply ;;
    --unit-flags) mode=flags ;;
    --root) shift; root=${1:?--root requires a directory} ;;
    -h|--help) usage ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) rev=$1 ;;
  esac
  shift
done
case "$root" in /*) ;; *) echo "REFUSED: --root must be an absolute path: $root" >&2; exit 2 ;; esac

if [ "$mode" = flags ]; then unit_flags; exit 0; fi
[ -n "$rev" ] || { echo "usage: $0 [--check|--dry-run|--apply|--unit-flags] [--root DIR] <rev>" >&2; exit 2; }

sha=$(git -C "$repo" rev-parse --verify -q --short=10 "$rev^{commit}") || { echo "REFUSED: revision $rev not in the repo $repo" >&2; exit 3; }

missing=()
for f in "${REQUIRED[@]}"; do
  git -C "$repo" cat-file -e "$sha:python/flliper/srt/$f" 2>/dev/null || missing+=("python/flliper/srt/$f")
done
for f in "${REQUIRED_ROOT[@]}"; do
  git -C "$repo" cat-file -e "$sha:python/flliper/$f" 2>/dev/null || missing+=("python/flliper/$f")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "REFUSED: $sha does not carry the editor modules (this is not a Python release revision of the profile editor, e.g. a dashboard revision):" >&2
  printf '  missing: %s\n' "${missing[@]}" >&2
  echo "  -> specify desk/profil-editor-release-27b-1005 or desk/profil-editor-release-nf-1005" >&2
  exit 3
fi
echo "ok: $sha carries all ${#REQUIRED[@]} editor modules and the ${#REQUIRED_ROOT[@]} package roots"

dst="$root/profil/releases/$sha"
cur_target=""
if [ -L "$root/profil/current" ]; then cur_target=$(readlink "$root/profil/current" || true); fi
staged="nein"
[ -f "$dst/STAGED_OK" ] && staged="ja"
echo "stage: root=$root  target=$dst  staged=$([ "$staged" = ja ] && echo yes || echo no)  current->${cur_target:-(none)}"

want_extract=0; want_switch=0
[ "$staged" = ja ] || want_extract=1
[ "$cur_target" = "releases/$sha" ] || want_switch=1
if [ "$want_extract" = 0 ] && [ "$want_switch" = 0 ]; then
  echo "STAND: current (nothing to do, --apply would be a no-op)"
else
  echo "STAND: would stage=$([ $want_extract = 1 ] && echo yes || echo no) switch-current=$([ $want_switch = 1 ] && echo yes || echo no)"
fi

case "$mode" in
  check) exit 0 ;;
  dry)
    echo "DRY-RUN (nothing is written); --apply would:"
    if [ "$want_extract" = 1 ]; then
      echo "  mkdir -p $root/profil/releases"
      echo "  tmp=\$(mktemp -d $root/profil/.stage.XXXXXX)"
      echo "  git -C $repo archive $sha python/flliper | tar -x -C \$tmp     # ~80 MiB"
      echo "  git -C $repo archive $sha docker/flliper/profiles_release | tar -x -C \$tmp   # the release profiles of this tree"
      echo "  echo $sha > \$tmp/REV ; git -C $repo rev-parse --path-format=absolute --git-common-dir > \$tmp/SOURCE_REPO ; touch \$tmp/STAGED_OK ; mv \$tmp $dst"
    fi
    [ "$want_switch" = 1 ] && echo "  ln -sfn releases/$sha $root/profil/current.new && mv -T $root/profil/current.new $root/profil/current"
    echo "  afterwards: unit lines with  $0 --unit-flags  (the lead sets them, then systemctl restart rig-dashboard)"
    exit 0 ;;
  apply)
    mkdir -p "$root/profil/releases"
    if [ "$want_extract" = 1 ]; then
      rm -rf "$dst"
      tmp=$(mktemp -d "$root/profil/.stage.XXXXXX")
      trap 'rm -rf "$tmp"' EXIT
      git -C "$repo" archive "$sha" python/flliper | tar -x -C "$tmp"
      # PLANER-3090 1021: the release profiles of THIS tree (renamed flags/env: --pdflip-*, FLLIPER_*) next to it; the dashboard's
      # default $FLLIPER_RIG_ROOT/gpu-arb/docker/profiles_release still holds the pre-rename flag names, which this tree's launcher rejects.
      if git -C "$repo" cat-file -e "$sha:docker/flliper/profiles_release" 2>/dev/null; then
        git -C "$repo" archive "$sha" docker/flliper/profiles_release | tar -x -C "$tmp"
      fi
      echo "$sha" > "$tmp/REV"
      # planer-n2fix 1023 (B7): the repository this archive came from. The launcher's record identity ("line" term: a measured record counts
      # only when its boot commit is an ancestor of the tree's HEAD) asks git THERE about the commit in REV (pdflip/form.py _stage_source);
      # without it every record of a newer boot fell to CONSTANT and the live planner priced the 27B D budgets ~1.6 GiB per card low.
      # The COMMON git dir, not the worktree it was called from: a desk worktree is removed after its deploy, the object store stays.
      # (a failing git call leaves the stamp out -- the launcher then names the tree unresolvable -- instead of aborting the stage)
      if src_git=$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir 2>/dev/null); then echo "$src_git" > "$tmp/SOURCE_REPO"; fi
      touch "$tmp/STAGED_OK"
      mv "$tmp" "$dst"
      trap - EXIT
      echo "staged: $dst"
    fi
    if [ "$want_switch" = 1 ]; then
      ln -sfn "releases/$sha" "$root/profil/current.new" && mv -T "$root/profil/current.new" "$root/profil/current"
      echo "current -> releases/$sha"
    fi
    echo "done. Unit lines: $0 --unit-flags   (this script changes no unit and restarts nothing)"
    ;;
esac
