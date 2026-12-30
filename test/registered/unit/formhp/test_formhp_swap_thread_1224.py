# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1224: the exchange's bookkeeping on the scheduler thread, the same answers for less (nacht35 behind a new topic: 73 % of the thread's busy time was the exchange)."""
from __future__ import annotations

import inspect
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.expfmt.kernel_impl import exl3_rows as XR  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _reference(b, seat):
    """The loop as it was."""
    nxt, n = b._next_seq[int(seat)], 0
    for i in range(b.cap):
        k = (nxt + i) % b.cap
        old = int(b._cmd(seat, k)[LN.C_SEQ])
        if old == 0 or int(b._done(seat, k)[LN.D_SEQ]) == old:
            n += 1
        else:
            break
    return n


def _board(seats=4, cap=128):
    return LN.LaneBoard(np.zeros(LN.bytes_needed(seats, cap) // 8, np.int64), seats, cap, True)


@pytest.mark.parametrize("cap", [4, 7, 128])
def test_free_slots_answers_as_the_loop_did(cap):
    b, rng, open_ = _board(cap=cap), np.random.default_rng(cap), {s: [] for s in range(4)}
    for _ in range(1500):
        s = int(rng.integers(4))
        assert b.free_slots(s) == _reference(b, s)
        if rng.random() < 0.55 and b.free_slots(s):
            k = int(rng.integers(1, min(4, b.free_slots(s)) + 1))
            open_[s] += b.post(s, [(1, 2, 3, 0, 0, 0, 9)] * k)
        elif open_[s]:
            b.answer(s, open_[s].pop(int(rng.integers(len(open_[s])))), LN.DONE if hasattr(LN, "DONE") else 1)          # out of order, as the cards may
        assert b.free_slots(s) == _reference(b, s)
    full = next(s for s in range(4))
    while b.free_slots(full):
        b.post(full, [(0, 0, 0, 0, 0, 0, 0)])
    with pytest.raises(LN.LaneError, match="only 0 answered"):
        b.post(full, [(0, 0, 0, 0, 0, 0, 0)])


def test_free_slots_is_cheap():
    b = _board()
    def took(fn):
        t = []
        for _ in range(7):
            t0 = time.perf_counter()
            for _ in range(200):
                fn(b, 1)
            t.append(time.perf_counter() - t0)
        return min(t)
    assert took(LN.LaneBoard.free_slots) * 4 < took(_reference)


def test_the_row_layout_is_remembered_and_nobody_can_spoil_it(monkeypatch):
    a = XR.row_layout(1536, 4096, 3, 3, 1)
    a["w13"] = ("spoiled", 0, 0)
    n = [0]
    real = XR.xa.field_shapes
    monkeypatch.setattr(XR.xa, "field_shapes", lambda *x, **k: (n.__setitem__(0, n[0] + 1), real(*x, **k))[1])
    assert XR.row_layout(1536, 4096, 3, 3, 1)["w13"][0] == "gu" and n[0] == 0
    monkeypatch.setattr(XR.xa, "boot_shards", lambda: 2)
    two = XR.row_layout(1536, 4096, 3, 3)                                    # the boot's kind is asked for every time, not remembered
    monkeypatch.setattr(XR.xa, "boot_shards", lambda: 1)
    assert XR.row_layout(1536, 4096, 3, 3)["w13"][2] * 2 == two["w13"][2]


def test_the_demotes_build_the_book_once_and_leave_none_behind():
    src = inspect.getsource(BX.BufSwapHost._ram_demote_ready)
    assert src.index("self._res_memo = res") < src.index("for (l, tr), e in list(rf.done.items())") < src.index("finally:") < src.index("self._res_memo = None")


def test_at_rest_a_due_exchange_asks_for_no_boundary_every_2_ms(monkeypatch):
    """1b2e8b1aac in this tree (its own test plays a rig the 422B's tree has not): MUTANT = 2 ms for ever, nacht30's 931 and nacht34's 346 "leave reason=event after 0.0 s"."""
    import types

    from flliper.srt.layers.moe import formhp_cascade_wake as CW

    asked = []
    monkeypatch.setattr(CW, "arm_deadline", lambda s, why: asked.append(s) or True)
    monkeypatch.setattr(BX, "_prefill_open", lambda: False)

    def host(**kw):
        h = types.SimpleNamespace(flights=[], switched=[], _xchg_more=False, _plan_res=None, _held_host=False, after_launch_on=True, _round_scanned=True, _ram_rf=None)
        h.__dict__.update(kw)
        return h

    wake = BX.BufSwapHost._wake_soon
    wake(host(_xchg_more=True))
    assert asked == []                                                               # the next round's scan takes it
    wake(host(_xchg_more=True, _round_scanned=False))
    assert asked == [0.002]                                                          # a boundary may scan: at once, as before
    wake(host(flights=[1], _xchg_more=True))
    assert asked == [0.002, 0.002]                                                   # loads under way are fetched at once, at rest too
    rf = types.SimpleNamespace(on=True, run={(0, 1): 1}, done={})
    wake(host(_xchg_more=True, _ram_rf=rf))
    assert asked[-1] == BX.IDLE_STEP_S == 0.06                                       # the 422B's exchange at rest goes on at its own step
    n = len(asked)
    wake(host(_xchg_more=True, _ram_rf=types.SimpleNamespace(on=True, run={}, done={}), _ram_moved_t=-1e9))
    assert asked[n:] == [BX.IDLE_STEP_S]                                             # e16f56bc61: a rest of an exchange that is due is taken by the next idle scan
    wake(host(_ram_rf=types.SimpleNamespace(on=True, run={}, done={}), _ram_moved_t=-1e9))
    assert len(asked) == n + 1                                                       # nothing due, nothing moved for 2 s: rest


def test_layers_without_room_are_left_out_and_never_one_with_room(monkeypatch):
    """The scan of the CPU experts against the scan that looks at every layer: the same loads, whatever is free, booked or full."""
    import test_formhp_bufswap_demote_1220 as DM
    import test_formhp_bufswap_integration_1120 as BI

    try:
        DM._reset()
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()
        bx, d = rig.bx, rig.d
        partners, L = bx._partner_tiers(), rig.L
        T = np.asarray(d.executor.tables.tier_of)
        room = bx._layers_with_room(partners, L)
        assert room is not None and room.shape == (L,)
        SL, rng = np.asarray(d.executor.tables.slot_of), np.random.default_rng(5)
        for _ in range(200):
            booked = {(t, l): set(rng.choice(6, int(rng.integers(0, 4)), replace=False).tolist()) for t in partners for l in range(L)}
            bx._res_memo = booked
            for l in range(L):
                rows = [r for t in partners for r in bx._spare_rows(l, t, T, SL, booked)]
                assert not rows or room[l], (l, rows)
        bx._res_memo = None
        monkeypatch.setattr(type(bx), "_rows_now", lambda self, *a: None)                      # a driver without the look at all rows at once: its counts are asked
        monkeypatch.setattr(type(d), "_spare_counts", lambda self, t, cap=None: np.zeros(L, np.int64))
        assert not bx._layers_with_room(partners, L).any()
        monkeypatch.setattr(type(d), "_spare_counts", lambda self, t, cap=None: 1 / 0)
        assert bx._layers_with_room(partners, L) is None                                      # unreadable: every layer, as before
    finally:
        DM._reset()
