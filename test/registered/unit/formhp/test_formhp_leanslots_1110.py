# SPDX-License-Identifier: Apache-2.0
"""formhp-leanslots-1110: the FORMHP-MOE-LEAN self-tests deal their synthetic expert ids only from the MAPPED slots.

Metal (formb230v7xc5b, 10.11., Xid 13 on the RTX 5090): the host arena has ``slots + H`` rows (VA-HEAD, H = 136) whose tail is
UNMAPPED from birth; ``_lean_selftest`` / ``_lean_capture_selftest`` dealt ids over all ``plan.slots`` rows, so ~63 % of the lanes sat on
rows without pages and Marlin's gemm1 cp.async B loads faulted (analysis). Pinned here (CPU, the
launches are recorded, not run -- Marlin only runs on a card): fake arena of 216 rows, 80 mapped.

  * ``_lean_live_slots`` = max(1, min(plan.slots, mapped_slots(arena))); a failing ``mapped_slots`` is a named failure, never plan.slots;
  * eager and captured self-test (live and dirty fill, all replays) deal ids < live only; the call keeps ``num_experts=plan.slots``;
  * the wall: an id >= live is a named FAILED ("ids reach slot X >= mapped Y") before any launch;
  * the log line names ``slots=216 mapped=80``.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.layers.moe.formhp_marlin_grouped as G  # noqa: E402
from flliper.srt.layers.moe import formhp_exprec as xp  # noqa: E402
from flliper.srt.layers.moe import formhp_moe_lean as lean  # noqa: E402
from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_moe_lean_1029 import FakeCapture  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, I, K = 64, 32, 8
SLOTS, MAPPED = 216, 80


def _arena(n=SLOTS):
    return MarlinExpertBlock(
        w13=torch.zeros(n, H // 16, 4 * I, dtype=torch.int32), w2=torch.zeros(n, I // 16, 2 * H, dtype=torch.int32),
        s13=torch.zeros(n, H // 16, 2 * I, dtype=torch.uint8).view(torch.float8_e4m3fn),
        s2=torch.zeros(n, I // 16, H, dtype=torch.uint8).view(torch.float8_e4m3fn),
        gs13=torch.ones(n, 1, dtype=torch.bfloat16), gs2=torch.ones(n, 1, dtype=torch.bfloat16))


class Rec:
    """Stands in for lean.lean_marlin_moe: records every call's ids / num_experts, launches nothing."""

    def __init__(self):
        self.calls = []

    def __call__(self, h, arena, ids, w, *, num_experts, out_fp32=False, add=None, **kw):
        self.calls.append((ids.clone(), int(num_experts)))
        return torch.zeros(h.shape[0], h.shape[1], dtype=torch.float32 if out_fp32 else h.dtype)


@pytest.fixture
def rig(monkeypatch):
    arena = _arena()
    hs = torch.zeros(8, H, dtype=torch.bfloat16)
    ids_local = torch.zeros(8, K, dtype=torch.int32)
    plan = G.check_marlin_call(hs, arena, ids_local, torch.zeros(8, K), "filtered")
    assert plan.slots == SLOTS
    monkeypatch.setattr(xp, "mapped_slots", lambda block: MAPPED)
    rec = Rec()
    monkeypatch.setattr(lean, "lean_marlin_moe", rec)
    G.lean_selftest_reset()
    old = lambda h, i, w: torch.zeros(h.shape[0], h.shape[1], dtype=h.dtype)  # noqa: E731
    yield type("R", (), dict(arena=arena, hs=hs, ids_local=ids_local, plan=plan, rec=rec, old=old))
    G.lean_selftest_reset()


def test_live_slots_is_the_min_of_plan_and_mapped(rig, monkeypatch):
    assert G._lean_live_slots(rig.arena, rig.plan) == MAPPED
    monkeypatch.setattr(xp, "mapped_slots", lambda block: 0)
    assert G._lean_live_slots(rig.arena, rig.plan) == 1
    monkeypatch.setattr(xp, "mapped_slots", lambda block: 5000)
    assert G._lean_live_slots(rig.arena, rig.plan) == SLOTS


def test_a_failing_mapped_slots_is_a_named_failure_not_plan_slots(rig, monkeypatch):
    def boom(block):
        raise RuntimeError("no executor")

    monkeypatch.setattr(xp, "mapped_slots", boom)
    with pytest.raises(G.MarlinCallError, match="cannot read the mapped slot bound.*RuntimeError.*no executor"):
        G._lean_live_slots(rig.arena, rig.plan)
    # through the gate: FAILED with the reason, nothing launched, the old chain serves
    monkeypatch.setattr(lean, "lean_applies", lambda *a, **k: True)
    monkeypatch.setattr(lean, "_capturing", lambda: False)
    out = G._lean_or_none(rig.hs, rig.arena, rig.ids_local, torch.zeros(8, K), rig.plan, False, None, None, rig.old)
    assert out is None and G._LEAN["ok"] is False
    assert "cannot read the mapped slot bound" in G._LEAN["why"] and f"slots={SLOTS} mapped=n/a" in G._LEAN["why"]
    assert rig.rec.calls == []


def test_eager_selftest_deals_only_mapped_ids_and_keeps_num_experts(rig):
    G._lean_selftest(rig.hs, rig.arena, rig.ids_local, rig.plan, None, rig.old)
    assert len(rig.rec.calls) == 2
    for ids, n in rig.rec.calls:
        assert n == SLOTS                                  # the call's shape stays the real one
        assert 0 <= int(ids.max()) < MAPPED and int(ids.min()) == -1  # live lanes only below the mapped bound; the -1 pattern stays


@pytest.mark.parametrize("legacy", [False, True])
def test_capture_selftest_deals_only_mapped_ids_live_and_dirty(rig, legacy):
    rig.hs = torch.zeros(8, H, dtype=torch.bfloat16)
    ok, why = G._lean_capture_selftest(rig.hs, rig.arena, rig.plan, None, rig.old, harness=FakeCapture(), legacy=legacy)
    assert rig.rec.calls, why
    # eager warm-up + capture of live and dirty (and nothing replays through lean_marlin_moe in the fake: it re-runs fn)
    for ids, n in rig.rec.calls:
        assert n == SLOTS
        assert int(ids.max()) < MAPPED, "an id on an unmapped row = Xid 13 on the card"
    assert all(int(ids.max()) >= 0 for ids, _ in rig.rec.calls)


def test_capture_fill_dirty_and_live_stay_below_the_bound():
    g = torch.Generator().manual_seed(7)
    for dirty in (False, True):
        h = torch.empty(48, H, dtype=torch.bfloat16)
        ids = torch.empty(48, K, dtype=torch.int32)
        w = torch.empty(48, K)
        add = torch.empty(48, H, dtype=torch.bfloat16)
        for rot in range(3):
            G._lean_capture_fill(h, ids, w, add, MAPPED, g, dirty=dirty, rot=rot)
            assert int(ids.max()) < MAPPED


def test_the_wall_names_slot_and_bound_before_any_launch(rig, monkeypatch):
    with pytest.raises(G.MarlinCallError, match=r"ids reach slot 80 >= mapped 80"):
        G._lean_wall(torch.tensor([[0, 80, -1]], dtype=torch.int32), MAPPED)
    G._lean_wall(torch.tensor([[0, 79, -1]], dtype=torch.int32), MAPPED)   # at the edge: fine
    G._lean_wall(torch.full((2, 2), -1, dtype=torch.int32), MAPPED)         # all dead: fine
    # a dealer that ignores the bound (the 7xc5b defect) is stopped by the wall in the eager test ...
    real = G.lean_lane_ids
    monkeypatch.setattr(G, "lean_lane_ids", lambda mask, slots, g, dev: real(mask, SLOTS, g, dev))
    with pytest.raises(G.MarlinCallError, match=r"self-test ids reach slot \d+ >= mapped 80"):
        G._lean_selftest(rig.hs, rig.arena, rig.ids_local, rig.plan, None, rig.old)
    assert rig.rec.calls == []
    # ... and in the captured test: FAILED with the reason, nothing launched
    ok, why = G._lean_capture_selftest(rig.hs, rig.arena, rig.plan, None, rig.old, harness=FakeCapture())
    assert not ok and "ids reach slot" in why and ">= mapped 80" in why
    assert rig.rec.calls == []


def test_the_log_line_names_slots_and_mapped(rig, monkeypatch, caplog):
    monkeypatch.setattr(lean, "lean_applies", lambda *a, **k: True)
    monkeypatch.setattr(lean, "_capturing", lambda: False)
    monkeypatch.setattr(G, "_lean_selftest", lambda *a, **k: True)
    monkeypatch.setattr(G, "_lean_capture_selftest", lambda *a, **k: (True, "fake"))
    with caplog.at_level("INFO"):
        G._lean_or_none(rig.hs, rig.arena, rig.ids_local, torch.zeros(8, K), rig.plan, False, None, None, rig.old)
    assert f"slots={SLOTS} mapped={MAPPED}" in G._LEAN["why"]
    assert any(f"slots={SLOTS} mapped={MAPPED}" in r.getMessage() and "PASSED" in r.getMessage() for r in caplog.records)
