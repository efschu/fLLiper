#!/usr/bin/env bash
# P2a QSA-verify-direct mutation check: one plausible WRONG edit per danger direction; each MUST turn test_qsa_verify_int8_direct_1107.py red.
# Runs on the build machine through devtools/box_pytest.sh (never on the rig host). ONLY=<name> runs one. Restores every file on exit.
#   M1  the score scale is dropped (softmax over unscaled logits)
#   M2  the lane range of a split is not bounded (lanes past the row's top-k are read; splits overlap)
#   M3  a position past the row's own length counts as a key (future rows)
#   M4  the split merge does not normalise (sum of weights taken as 1)
#   M5  the scale read of a masked lane is unmasked (an unnamed pool row -- here NaN-scale poison -- reaches the product)
#   M6  the backend ignores the switch (the direct path is taken with FLLIPER_QSA_VERIFY_INT8_DIRECT=0)
#   M7  the DENSECLOCK-FINE formatter no longer feeds the FEATURE-EFFECT
#   M8  the ON line is never written
#   M10 the kv post keeps booking the 132 MiB pack with the direct verify on
#   M9  the streamed form ignores the residency map (the slot is used as the arena row)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../../../../.." && pwd)}
SRT=$ROOT/python/flliper/srt
TEST=test/registered/unit/layers/attention/test_qsa_verify_int8_direct_1107.py
V=$SRT/layers/attention/qsa/verify_direct.py
B=$SRT/layers/attention/qwen_sparse_attn_backend.py
DC=$SRT/formhp_denseclock.py
G=$SRT/formhp_model_geometry.py
FILES=("$V" "$B" "$DC" "$G")
BAKD=$(mktemp -d); for f in "${FILES[@]}"; do cp "$f" "$BAKD/$(echo "$f" | tr / _)"; done
restore() { for f in "${FILES[@]}"; do cp "$BAKD/$(echo "$f" | tr / _)" "$f"; done; }
trap restore EXIT
mutate() { python3 - "$1" "$2" "$3" <<'PY'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(path).read(); n = s.count(old)
if n != 1: sys.exit(f"mutation anchor found {n}x: {old!r}")
open(path, "w").write(s.replace(old, new))
PY
}
declare -A F OLD NEW
F[M1]=$V; OLD[M1]='tl.dot(q_tile, keys) * scale_log2'; NEW[M1]='tl.dot(q_tile, keys)'
F[M2]=$V; OLD[M2]='    inside = lanes < lane_end'; NEW[M2]='    inside = lanes < (1 << 30)'
F[M3]=$V; OLD[M3]='    valid = inside & (pos >= 0) & (pos < length)'; NEW[M3]='    valid = inside & (pos >= 0)'
F[M4]=$V; OLD[M4]='    total = tl.sum(weight, 0)'; NEW[M4]='    total = tl.sum(weight, 0) * 0.0 + 1.0'
F[M5]=$V; OLD[M5]='        vs = tl.load(v16 + slot[:, None] * s16_n + scale_off + offs_g[None, :], mask=valid[:, None], other=0.0)'; NEW[M5]='        vs = tl.load(v16 + slot[:, None] * s16_n + scale_off + offs_g[None, :])'
F[M6]=$B; OLD[M6]='        if _i8_direct is not None and _verify_direct.direct_on():'; NEW[M6]='        if _i8_direct is not None:'
F[M7]=$DC; OLD[M7]='        _vd.observe_fine({k[1:]: _med_of([v for r in recs for v in r.get(k, [])]) for k in order})'; NEW[M7]='        pass'
F[M8]=$V; OLD[M8]='        if first:
            logger.info('; NEW[M8]='        if False:
            logger.info('
F[M9]=$V; OLD[M9]='        slot = (page << PAGE_SHIFT) + (slot & ((1 << PAGE_SHIFT) - 1))'; NEW[M9]='        slot = slot'
F[M10]=$G; OLD[M10]='            if _vd.direct_on():'; NEW[M10]='            if False:'
ORDER=(M1 M2 M3 M4 M5 M6 M7 M8 M9 M10)
[ -n "${ONLY:-}" ] && ORDER=("$ONLY")
killed=0; survived=0
for m in "${ORDER[@]}"; do
  restore
  if ! mutate "${F[$m]}" "${OLD[$m]}" "${NEW[$m]}"; then echo "MUTANT $m: ANCHOR MISSING"; survived=$((survived+1)); continue; fi
  out=$(cd "$ROOT" && BOX_SRC="$ROOT" timeout 1500 bash /srv/flliper/gpu-arb/devtools/box_pytest.sh -q -p no:warnings "$TEST" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -aE "[0-9]+ (passed|failed)" | tail -1)
  # no pytest summary line = the interpreter died on the mutant (an out-of-range read of req_to_token segfaults numpy): killed as well
  case "$out" in *failed*) r=red;; *passed*) r=green;; "") r="red(crash: no summary)";; *) r="?($out)";; esac
  echo "MUTANT $m: $r  ($out)"
  if [ "${r%%(*}" = red ]; then killed=$((killed+1)); else survived=$((survived+1)); fi
done
restore
echo "killed=$killed survived=$survived"
[ "$survived" -eq 0 ]
