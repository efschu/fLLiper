"""pf5l3m-1114 (no waiting, no refusal -- the overhang is streamed): with a stream path nothing waits for the booked rows.

PF5L3j2 boot 98e3183245 D log Z.29313-29497: episode 1 (26926 tokens, planner +14.9 %) QUEUED its rows ("a room request is open"), waited for them (``_net_rows``: state pending) and the prefill was over after 2 forwards
-- "ended in phase book: the booked rows are not mapped yet (2/4 forwards)", passes=0; episode 4 (Z.52202) the same at 1/4.
 W1  (pf5l3m4: REPLACED -- pending rows wait bounded with or without a stream path)
 W2  the late-booking wait (``rows_decision_open``) is skipped with a stream path
 W3  the swap build gets ``stream=True`` at once with a stream path
 mutants for W1 and W3."""

from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_formhp_pf2b_degrade_pf5l3g_1114 import CAUGHT, X, _mutant  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _run(stream, boss_state=("pending", "the rows are queued: the room gives the MiB back at the next pass start"), mod=X, monkeypatch=None):
    monkeypatch.setattr(mod, "_can_stream", lambda: stream) if hasattr(mod, "_can_stream") else None
    monkeypatch.setattr(VH.BOSS, "pf2b_rows_state", lambda: boss_state, raising=False)
    run = types.SimpleNamespace(ep=types.SimpleNamespace(rows_episode=7), rows_book_wait=0, wait_note="", episode=4)
    return mod.EpisodeRun._net_rows(run, 900.0, None), run


def test_w1_pending_rows_are_waited_for_bounded_also_with_a_stream_path(monkeypatch):
    """pf5l3m4 (check 14.11.: no going around by stream, the swap's rows are booked and mapped BEFORE the swap starts): the PF5L3m 'NOT waited for' branch is gone -- pending rows wait bounded, stream path or not"""
    for stream in (True, False):
        (extra, wait), run = _run(stream, monkeypatch=monkeypatch)
        assert wait is True and run.rows_book_wait == 1 and "not mapped yet (1/" in run.wait_note, (stream, run.__dict__)


def test_mutant_w1_the_nowait_branch_back_is_caught(monkeypatch):
    mut = _mutant('''            if st == "pending":
                self.rows_book_wait += 1''', '''            if st == "pending" and _can_stream():
                return host_extra, False
            if st == "pending":
                self.rows_book_wait += 1''', "w1")
    (extra, wait), run = _run(True, monkeypatch=monkeypatch, mod=mut)
    assert wait is False, "the mutant does not wait with a stream path (the real code waits, bounded)"


def test_w3_the_swap_is_built_with_stream_true_at_once_with_a_stream_path(monkeypatch):
    calls = []

    def builder(plan, booking, mr, **kw):
        calls.append(dict(kw))
        return None

    for stream in (True, False):
        calls.clear()
        monkeypatch.setattr(X, "_can_stream", lambda s=stream: s)
        run = types.SimpleNamespace(swap=None, env=types.SimpleNamespace(swap_builder=builder), refused=[], layout=None, plan=None, booking=None, phase="swap")
        run._v100_rooms_ready = lambda: True
        run.refuse = lambda why, degrade=None, narrow=False: run.refused.append(why)
        run._stage_cards = lambda names: []
        X.EpisodeRun._swap(run, object())
        assert calls == ([{"stream": True}] if stream else [{}]), (stream, calls)


def test_mutant_w3_the_swap_build_waits_again_is_caught(monkeypatch):
    mut = _mutant(''' or _can_stream()) else {}))''', ''') else {}))''', "w3")
    monkeypatch.setattr(mut, "_can_stream", lambda: True)
    calls = []

    def builder(plan, booking, mr, **kw):
        calls.append(dict(kw))

    run = types.SimpleNamespace(swap=None, env=types.SimpleNamespace(swap_builder=builder), refused=[], layout=None, plan=None, booking=None, phase="swap")
    run._v100_rooms_ready = lambda: True
    run.refuse = lambda why, degrade=None, narrow=False: run.refused.append(why)
    run._stage_cards = lambda names: []
    mut.EpisodeRun._swap(run, object())
    assert calls == [{}], "the mutant builds without stream=True: RowsPending would wait again"


# ---------------------------------------------------------------------------------------------------------------------------------------------- review a9311b73
def test_a1_the_queued_want_stays_while_the_swap_waits_for_its_rows(monkeypatch):
    """pf5l3m4: the queued want is the swap's booking -- it is NOT dropped while the swap waits (the next surplus event serves it; the gate's episode end drops it, rows_release)"""
    VH.reset_for_tests()
    b = VH.BOSS
    b._pf2b_want[7] = {"mib": 4096.0, "why": "x", "note": "pass in use", "t": 0.0}
    monkeypatch.setattr(X, "_can_stream", lambda: True)
    run = types.SimpleNamespace(ep=types.SimpleNamespace(rows_episode=7), rows_book_wait=0, wait_note="", episode=4)
    extra, wait = X.EpisodeRun._net_rows(run, 900.0, None)
    assert (extra, wait) == (900.0, True)
    assert 7 in b._pf2b_want and b.pf2b_rows_reserved_mib() == 4096.0, "the booking was dropped while the swap waits for it"
    VH.reset_for_tests()


def test_a2_the_swap_clock_carries_the_streaming_cost_and_the_decode_ms_are_summed(monkeypatch):
    import torch

    import test_formhp_pf2b_stream_pf5l3h_1114 as S5

    arenas, heat, mem, cells, fields, need, dry, plan = S5._plan_40()
    ops = S5.StreamOps(mem, cells, fields, plan.scratch_rows)
    ops.cpu_port = types.SimpleNamespace(stats={"captured_bytes": 7 << 20})
    sw = S5.X.PlaceSwap(plan, ops)
    src = {k: torch.full((n,), 5, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw.begin(src)
    assert "read_cpu_ms" in sw.clock and sw.clock["read_cpu_ms"] >= 0.0
    sw.end()
    assert "restore_cpu_ms" in sw.clock and "end_to_idle_ms" in sw.clock, sw.clock
    # decode ms: two decode forwards 10 ms apart while cells live
    import flliper.srt.formhp_pf2b_xfer as XF

    sw2 = S5.X.PlaceSwap(plan, S5.StreamOps(*S5._plan_40()[2:5], plan.scratch_rows))
    sw2.begin(src)
    X.STREAMED_DECODE.update(rounds=0, ms=0.0, last=None)
    obj = object.__new__(next(c for c in vars(X).values() if isinstance(c, type) and hasattr(c, "_count_streamed_decode")))
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: False))
    obj._count_streamed_decode(fb)
    import time as _t

    _t.sleep(0.02)
    obj._count_streamed_decode(fb)
    assert X.STREAMED_DECODE["rounds"] == 2 and 15.0 <= X.STREAMED_DECODE["ms"] < 500.0, X.STREAMED_DECODE
    sw2.end()


def test_a3_the_restore_and_the_intra_back_refuse_a_scratch_row_above_the_bound_and_a_lost_cpu_cell():
    import numpy as np
    import torch

    from flliper.srt import formhp_pf2b_xfer as XF
    from flliper.srt.layers.moe import formhp_control as FC

    class LM:
        def __init__(self, tier, slot, cpu):
            self._t = (torch.tensor(tier, dtype=torch.uint8), torch.tensor(slot, dtype=torch.int16), torch.tensor(cpu, dtype=torch.int32))

        def host_tables(self):
            return self._t

    lm = LM([[3, 3, 3]], [[-1, -1, -1]], [[-1, 9, -1]])          # expert 1 sits on CPU row 9; expert 0 is NOT where the swap put it
    FC.register_row_bound(lm, lambda l: 10)

    def ops(scratch):
        o = object.__new__(XF.DeviceXferOps)
        o.live_map, o.scratch, o.job, o.blocks, o.seat_of, o.host_tier = lm, {0: scratch}, 0, {0: object()}, {1: 0}, 0
        o.lanes = types.SimpleNamespace(read_runs=lambda *a: None, write_runs=lambda *a: None)
        o.cpu_port = types.SimpleNamespace(reload=lambda *a: None)
        o.pool = types.SimpleNamespace(submit=lambda fn, *a: fn(*a))
        return o

    with pytest.raises(XF.XferRefused, match="scratch row 12 of layer 0 is at or above the map's row bound 10"):
        ops([12]).start_intra([(1, 0, 1, 5, 6)])
    with pytest.raises(XF.XferRefused, match="scratch row 12"):
        ops([12]).start_restore_cpu([(1, 0, 1, 5, 9)])
    with pytest.raises(XF.XferRefused, match="lost their CPU row"):
        ops([2]).start_restore_cpu([(1, 0, 0, 5, 4)])                # expert 0 is not on CPU row 4 any more
    ops([2]).start_restore_cpu([(1, 0, 1, 5, 9)])                    # the cell stands, the scratch row is below the bound: restores
    FC.register_row_bound(lm, None)


def test_mutant_a3_no_bound_check_on_the_scratch_is_caught():
    from flliper.srt import formhp_pf2b_xfer as XF

    m = _mutant('''            self._refuse_stale_scratch({int(it[1]) for it in items}, "intra move")''', '''            pass''', "ma3", fname="formhp_pf2b_xfer.py") if False else None
    import importlib.util, pathlib, sys as _s

    path = pathlib.Path(XF.__file__)
    src = path.read_text()
    old = '            self._refuse_stale_scratch({int(it[1]) for it in items}, "intra move")'
    assert src.count(old) == 1
    mod = types.ModuleType("_mut_ma3")
    mod.__file__ = str(path)
    _s.modules["_mut_ma3"] = mod
    exec(compile(src.replace(old, "            pass"), str(path), "exec"), mod.__dict__)
    from flliper.srt.layers.moe import formhp_control as FC
    import torch

    lm = types.SimpleNamespace(host_tables=lambda: (torch.zeros((1, 3), dtype=torch.uint8), torch.zeros((1, 3), dtype=torch.int16), torch.zeros((1, 3), dtype=torch.int32)))
    FC.register_row_bound(lm, lambda l: 10)
    o = object.__new__(mod.DeviceXferOps)
    o.live_map, o.scratch, o.job, o.blocks, o.seat_of, o.host_tier = lm, {0: [12]}, 0, {0: object()}, {1: 0}, 0
    called = []
    o.lanes = types.SimpleNamespace(read_runs=lambda *a: called.append(1), write_runs=lambda *a: called.append(2))
    o.pool = types.SimpleNamespace(submit=lambda fn, *a: fn(*a))
    o.start_intra([(1, 0, 1, 5, 6)])
    assert called, "the mutant used a scratch row above the bound (the real code refuses)"
    FC.register_row_bound(lm, None)


def test_a4_the_capture_copies_to_the_host_once_without_a_card_clone():
    src = (__import__("pathlib").Path(X.__file__).parent / "formhp_pf2b_swapbuild.py").read_text()
    i = src.index("    def capture(")
    seg = src[i:src.index("    def adopt(", i)]
    assert ".clone().cpu()" not in seg and 'to("cpu", copy=True)' in seg
