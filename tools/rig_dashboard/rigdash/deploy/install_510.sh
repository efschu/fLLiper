#!/bin/bash
# Deploy PROPOSAL Item 510 (card planner).  This script is STAGED: the lead runs it, not the desk.
#
#   install_510.sh --check [<rev>]   just check (deploy line, planner stage), don't change anything
#   install_510.sh [<rev>]           1. stage planner files of the NF line into /opt/rigdash/kartenplan/releases/<rev>/
#                                    2. deploy rigdash over the existing install.sh (line guard, restart of
#                                       rig-dashboard + rig-planner, health check)
#
# What the card planner needs at runtime (all read-only, no GPU, no launcher, no processes):
#   * rigdash itself (Python stdlib, in the release): catalog, transport, gate call, records (kartenplan_data/*.json)
#   * card_identity.py + topology.py of the planner (stdlib-only, "PURE") under /opt/rigdash/kartenplan/current/python/...
#     -> are loaded by the service via file path (kartenplan_gate.py), NOT via `import flliper` (pulls in torch).
# The planner child process (launcher.budgets_from_dc, torch ~1 GB) does NOT run in the service (MemoryMax=1G), but only at
# Desk when renewing the records:  python3 -m kartenplan_build.records && python3 -m kartenplan_build.bridge --trees-root <dir>
# Tab only in the rig dashboard (rig edition); the release edition does not serve the tab, script, or API (404).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=${RIGDASH_REPO:-$(git -C "$here" rev-parse --show-toplevel)}
check_only=0
if [ "${1:-}" = "--check" ]; then check_only=1; shift; fi
rev=${1:-HEAD}
sha=$(git -C "$repo" rev-parse --short=10 "$rev")
# F0-F (rename): the three pins below (044316dd1a, 136a929fa5, 3d729b672c) are PRE-rename commits: their planner files lie under
# the pre-rename package path, the renamed dashboard loads python/flliper/srt/pdflip/ (kartenplan_gate.py, profil.py, modellprofil.py) -- the
# old pins fail the cat-file checks below. The renamed line carries all of these modules in the deployed revision itself, so the default
# of every pin is that revision ($sha); the env names still pin another renamed revision.
#: revision whose planner files deliver the gate (renamed line: the deployed revision; before: NF line 044316dd1a with HW-GENERIC card_identity.py)
GATE_REV=${KARTENPLAN_GATE_REV:-$sha}
git -C "$repo" cat-file -e "$GATE_REV^{commit}" || { echo "REFUSED: gate revision $GATE_REV not in the repo" >&2; exit 3; }
for f in card_identity.py topology.py; do
  git -C "$repo" cat-file -e "$GATE_REV:python/flliper/srt/pdflip/$f" || { echo "REFUSED: $f missing in $GATE_REV" >&2; exit 3; }
done
# Item 930 (profile editor S1): profile_json.py + refusals.py + profile_catalog.py (pure stdlib) in the same stage. They live on the planner branch
# desk/profil-editor-s1-py-1003 (not on the dashboard line); PROFIL_REV names the revision they come from (env KARTENPLAN_PROFIL_REV).
# The dashboard loads it via file path (profil.py); the catalog lives in the rigdash release (rigdash/profil_data/catalog.json), the user profiles
# in $FLLIPER_PROFILES_DIR (default /var/lib/flliper/profiles, same place as in the entrypoint).
PROFIL_REV=${KARTENPLAN_PROFIL_REV:-$sha}
git -C "$repo" cat-file -e "$PROFIL_REV^{commit}" || { echo "REFUSED: revision $PROFIL_REV (planner branch of the profile editor) not in the repo" >&2; exit 3; }
for f in profile_json.py refusals.py profile_catalog.py; do
  git -C "$repo" cat-file -e "$PROFIL_REV:python/flliper/srt/pdflip/$f" || { echo "REFUSED: $f missing in $PROFIL_REV" >&2; exit 3; }
done
# Item 960 (S3): model_profile.py (estimator, stdlib) lies on the branch desk/profil-s3-modell-1003; MODELLPROFIL_REV names the revision.
MODELLPROFIL_REV=${KARTENPLAN_MODELLPROFIL_REV:-$sha}
git -C "$repo" cat-file -e "$MODELLPROFIL_REV:python/flliper/srt/pdflip/model_profile.py" || { echo "REFUSED: model_profile.py missing in $MODELLPROFIL_REV" >&2; exit 3; }
dst=/opt/rigdash/kartenplan/releases/$GATE_REV
echo "Planner stage: $dst  (card_identity.py, topology.py from $GATE_REV)"
if [ "$check_only" = 1 ]; then
  "$here/install.sh" --check "$sha"
  exit 0
fi
if [ ! -d "$dst/python" ]; then
  mkdir -p "$dst/python/flliper/srt/pdflip"
  for f in card_identity.py topology.py; do
    git -C "$repo" show "$GATE_REV:python/flliper/srt/pdflip/$f" > "$dst/python/flliper/srt/pdflip/$f"
  done
  echo "$GATE_REV" > "$dst/GATE_REV"
fi
mkdir -p "$dst/python/flliper/srt/pdflip"
for f in profile_json.py refusals.py profile_catalog.py; do
  git -C "$repo" show "$PROFIL_REV:python/flliper/srt/pdflip/$f" > "$dst/python/flliper/srt/pdflip/$f"
done
echo "Profile editor modules (profile_json.py refusals.py profile_catalog.py) from $PROFIL_REV"
git -C "$repo" show "$MODELLPROFIL_REV:python/flliper/srt/pdflip/model_profile.py" > "$dst/python/flliper/srt/pdflip/model_profile.py"
echo "Model profile estimator (model_profile.py) from $MODELLPROFIL_REV"
ln -sfn "releases/$GATE_REV" /opt/rigdash/kartenplan/current.new && mv -T /opt/rigdash/kartenplan/current.new /opt/rigdash/kartenplan/current
exec "$here/install.sh" "$sha"
