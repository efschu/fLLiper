#!/usr/bin/env bash
# formhp-v100slot-1111 mutation check. MUST turn test_formhp_v100slot_1111.py red.
#   M1  the ingest cap takes the physical 512-view room again (not bounded by the
#       backing cap x.cap[L]) -- the last layer offers slots beyond the VMM backing
# Restores formhp_arena_1cat.py on exit. Tests via gpu-arb/devtools/box_pytest.sh.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../../../.." && pwd)}
AC=$ROOT/python/flliper/srt/layers/moe/formhp_arena_1cat.py
TESTS=test/registered/unit/formhp/test_formhp_v100slot_1111.py
RUN=${RUN:-/srv/flliper/gpu-arb/devtools/box_pytest.sh}

BAK_DIR=$(mktemp -d)
cp "$AC" "$BAK_DIR/ac.py"
restore() { cp "$BAK_DIR/ac.py" "$AC"; }
trap restore EXIT

run_suite() { (cd "$ROOT" && BOX_SRC="$ROOT" "$RUN" "$TESTS" -p no:warnings >/dev/null 2>&1); }

mutate() {
  python3 - "$1" "$2" "$3" <<'EOF'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(path).read()
n = s.count(old)
if n != 1:
    sys.exit(f"mutation anchor found {n}x in {path}: {old!r}")
open(path, "w").write(s.replace(old, new))
EOF
}

survivors=0
check() {
  local name=$1 file=$2 old=$3 new=$4
  if [ -n "${ONLY:-}" ] && [[ ",$ONLY," != *",$name,"* ]]; then return; fi
  restore
  if ! mutate "$file" "$old" "$new"; then echo "$name ANCHOR-MISSING"; survivors=$((survivors + 1)); return; fi
  if run_suite; then echo "$name SURVIVED"; survivors=$((survivors + 1)); else echo "$name killed"; fi
}

check M1 "$AC" '            cap = int(x.cap[L]) if self.grouped else min(int(x.cap[L]), (int(end) - int(x.off[L])) // int(X.NSH))' '            cap = int(x.cap[L]) if self.grouped else min(int(X.MAX_EXPERTS_PER_LAYER), (int(end) - int(x.off[L])) // int(X.NSH))'

restore
echo "survivors=$survivors"
exit $(( survivors > 0 ))
