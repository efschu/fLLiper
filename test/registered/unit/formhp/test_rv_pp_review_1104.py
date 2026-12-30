# Reviewer repros (review package P 04.11.) -- red = the defect is present.
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_paket_p_1104 import PDCONC_CAP_MIB, MIB, _grows_for_the_whole_chunk, _world  # noqa: E402,F401
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402


def test_rv_p1_a_stale_episode_does_not_lift_the_gates_for_a_short_rest(monkeypatch):
    """The episode ends only inside room() with p False. If the room was emptied elsewhere (SHRINK-DROP / owed close / kv-elastic reclaim,
    ex.transient == 0) the hand-back tick never calls room() (it needs transient > 0) and LONGREST_EP stays on. A later SHORT rest (3000 rows,
    below LONGREST_MIN_ROWS) beside decoding seats must keep the old gates (pdconc cap), not continue the dead episode."""
    f, ex = _grows_for_the_whole_chunk(monkeypatch)
    ex.transient = 0  # emptied outside room(); no prefill-done room() call follows
    f.room(64, 5000, decode_live=True, long_queued=False, long_rest=5000)
    cap_src = str((getattr(f, "last_room_cap", None) or (0, ""))[1])
    assert "longrest" not in cap_src, (cap_src, ex.transient // MIB, cf.LONGREST_EP)
