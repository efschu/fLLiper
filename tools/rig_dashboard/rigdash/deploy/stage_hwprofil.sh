#!/bin/bash
# Deploy PROPOSAL order 950 (hardware profile).  STAGED: the lead executes it, not the desk.
#
#   stage_hwprofil.sh <rev>      places hardware_profile.py + pdflip/card_identity.py + pdflip/hw_sim.py of revision <rev> (branch of the 27B line,
#                                e.g. desk/profil-s2-hw-py) under /opt/rigdash/kartenplan/hw/<rev>/python/ and switches
#                                /opt/rigdash/kartenplan/hw/current points at it.  After that, in rig-dashboard.service:
#                                  --hw-tree /opt/rigdash/kartenplan/hw/current/python
#                                  --hw-measure-tree <full flliper tree>/python   (child process; must carry rigmon/card_probe.py)
#                                  --hw-python <interpreter with torch + sgl_kernel>
#                                  --hw-prefix 'systemd-run --scope -q -p MemoryMax=6G'
#                                (the service has MemoryMax=1G; torch/CUDA of the measurement run needs its own cgroup frame)
set -euo pipefail
rev=${1:?usage: stage_hwprofil.sh <rev>}
repo=${RIGDASH_REPO:-$(git -C "$(cd "$(dirname "$0")" && pwd)" rev-parse --show-toplevel)}
sha=$(git -C "$repo" rev-parse --short=10 "$rev")
for f in rigmon/hardware_profile.py pdflip/card_identity.py pdflip/hw_sim.py; do
  git -C "$repo" cat-file -e "$sha:python/flliper/srt/$f" || { echo "REFUSED: $f missing in $rev" >&2; exit 3; }
done
dst=/opt/rigdash/kartenplan/hw/$sha
mkdir -p "$dst/python/flliper/srt/rigmon" "$dst/python/flliper/srt/pdflip"
git -C "$repo" show "$sha:python/flliper/srt/rigmon/hardware_profile.py" > "$dst/python/flliper/srt/rigmon/hardware_profile.py"
git -C "$repo" show "$sha:python/flliper/srt/pdflip/card_identity.py" > "$dst/python/flliper/srt/pdflip/card_identity.py"
# SM count "datasheet" (hardware_profile._load_hw_sim loads pdflip/hw_sim.py relative to the tree; otherwise sm_count stays "not measured")
git -C "$repo" show "$sha:python/flliper/srt/pdflip/hw_sim.py" > "$dst/python/flliper/srt/pdflip/hw_sim.py"
echo "$sha" > "$dst/REV"
ln -sfn "$sha" /opt/rigdash/kartenplan/hw/current.new && mv -T /opt/rigdash/kartenplan/hw/current.new /opt/rigdash/kartenplan/hw/current
echo "gestagt: $dst (current -> $sha)"
