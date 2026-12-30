# Reviewer replay (review-raumopfer-1109 Delta 0479c159d): 7xb4 hold_until + R4 deadline in ONE run on the merged 7xc state (taken over as a real test by the integrator, 7xc).
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_raumopfer_r4_1109 as R4  # noqa: E402
import test_formhp_vramhaus_s2_1108 as S2  # noqa: E402
from test_formhp_raumopfer_r4_1109 import _clean  # noqa: E402,F401
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402


def test_parked_chain_deadline_then_one_decide_grow_same_episode_then_narrow():
    h, clk = R4._armed()
    assert hooks.haus_room_wait(R4._chain(S2.LANE)) is False and hooks.HAUS_CHAIN["park"] is True
    ep = h._wait_ep
    t0, dl = float(ep["t0"]), float(hooks.HAUS_HOLD["deadline"])
    assert float(ep.get("hold_until", 0.0)) == dl, (ep, dl)
    assert dl - t0 > vh.EPISODE_GAP_S, "the bound is longer than the gap rule: only hold_until keeps the episode"
    s = R4._chain(None)
    clk.t = dl + 0.01                                     # the deadline ran out, no ring (the F1 signature the delta is about)
    assert hooks.haus_wait_pending(s) is False and hooks.HAUS_WAIT["expired"] == 1 and hooks.HAUS_CHAIN["park"] is False
    s2 = R4._chain(S2.LANE)                               # the one decide + grow, refused again
    assert hooks.haus_room_wait(s2) is False
    assert h._wait_ep is ep and float(h._wait_ep["t0"]) == t0, "same episode (no restart at '0 von ...')"
    assert hooks.HAUS_CHAIN["park"] is False and not hooks.HAUS_HOLD["active"], "el_ms >= bound: the narrow pass, no second park"
    assert hooks.HAUS_WAIT.get("chained_narrow", 0) == 1
