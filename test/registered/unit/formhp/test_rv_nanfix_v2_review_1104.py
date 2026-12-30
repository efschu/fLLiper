# Reviewer repros (re-review nanfix v2) -- red = the gap is present.
from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def test_rv_v2a_the_refill_landing_runs_the_fill_gate_before_the_map_flips():
    """HostKvElastic.land() (the refill staged by _stage_refill after a shrink) writes 5090 host slots and flips the map like fill_free /
    _fill_land -- a third 5090 landing way; it must read the landed scale words back before ``_apply_cells`` too."""
    from flliper.srt import formhp_kv_elastic as kv

    src = inspect.getsource(kv.HostKvElastic.land)
    assert "fill_scale_bad(" in src and src.index("fill_scale_bad(") < src.index("_apply_cells("), "land() flips without the fill gate"


def test_rv_v2b_the_refill_plan_leaves_the_locked_slots_out():
    """_stage_refill plans with plan_layer_grow WITHOUT the fill gate's locked slots: a refill can place an expert into a slot the gate locked."""
    from flliper.srt import formhp_kv_elastic as kv

    src = inspect.getsource(kv.HostKvElastic._stage_refill)
    assert "fill_exclusions" in src or "_with_fill_exclusions" in src, "_stage_refill ignores the locked slots"
