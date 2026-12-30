#!/usr/bin/env bash
# formhp-arenaidx-1111 mutation check. One plausible WRONG implementation per
# decision; each MUST turn test_formhp_arenaidx_1111.py red. A survivor = that
# decision is asserted nowhere. Restores arena_pool.py on exit.
#
#   M1  the guard's device-row refusal is removed (out-of-range rows pass)
#   M2  the refusal stays but the page-vs-token contamination signature is dropped
#
# Tests run ONLY through gpu-arb/devtools/box_pytest.sh (serial, CPU, remote).
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../../../.." && pwd)}
AP=$ROOT/python/flliper/srt/mem_cache/pool_host/arena_pool.py
TESTS=test/registered/unit/mem_cache/test_formhp_arenaidx_1111.py
RUN=${RUN:-/srv/flliper/gpu-arb/devtools/box_pytest.sh}

BAK_DIR=$(mktemp -d)
cp "$AP" "$BAK_DIR/ap.py"
restore() { cp "$BAK_DIR/ap.py" "$AP"; }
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

check M1 "$AP" '        if dst_rows > 0 and device_indices.numel() and (d_min < 0 or d_max >= dst_rows):' '        if False and dst_rows > 0 and device_indices.numel() and (d_min < 0 or d_max >= dst_rows):'
check M2 "$AP" '            if P > 1 and d_min >= 0 and (d_max // P) < dst_rows:' '            if False:'

restore
echo "survivors=$survivors"
exit $(( survivors > 0 ))
