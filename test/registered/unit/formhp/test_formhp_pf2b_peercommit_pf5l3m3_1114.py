"""pf5l3m3-1114 (PF5L3m2 boot 315482159e D log Z.18287-18343 and Z.18108/17522):

 P1  the 3080 peers died in ``PeerSwapData.commit`` -- "AttributeError: 'DirectLanes' object has no attribute 'index'" (formhp_swap_cascade.py:9490, ``bar.index(self.seat, DOWN, job)``): the swap's moved-back / intra cells name
     experts whose bytes the HOST wrote into the 3080's slot itself; the record now carries ``PF2B_COMMIT_JOB`` and the peer only flips its map (no DOWN slot is read);
 P2  ``DeviceXferOps.commit`` sends that job id;
 P3  the swap's copies run on a stream of their own (``_on_side``) -- stream 0 is shared with the running prefill pass (read_cpu_ms=3627.7 for 215 experts, Z.18108);
 P4  the host-row read and the streamed read are ONE task / ONE ticket when the ops have ``start_read_all`` (one forward less);
 mutants for P1, P2, P4."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_formhp_pf2b_stream_pf5l3h_1114 as S5  # noqa: E402

from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_N = [0]


def _mod(path, old, new, tag):
    p = pathlib.Path(path)
    src = p.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    m = types.ModuleType(f"_mut_pm3_{tag}_{_N[0]}")
    m.__file__ = str(p)
    sys.modules[m.__name__] = m
    exec(compile(src.replace(old, new), str(p), "exec"), m.__dict__)
    return m


class _Bar:                      # DirectLanes: no ``index``
    pass


def _peer(mod=SC):
    pd = object.__new__(mod.PeerSwapData)
    pd.my_tier, pd.seat, pd.stats = 1, 0, {"prepared": 0, "landed": 0}
    pd.pair_cells = set()
    pd.io, pd._pstage, pd._landed, pd._shadow = types.SimpleNamespace(), {}, {}, {}
    pd.mailbox = types.SimpleNamespace(bar=_Bar(), index=lambda *a: {})
    pd._tables = lambda: (np.zeros((1, 4), np.uint8), np.zeros((1, 4), np.int16))      # the map says the experts are NOT on this tier (they moved to the host)
    return pd


CELLS = np.array([[0, 1, 1, 5, -1], [0, 2, 1, 6, -1]], np.int32)         # (layer, expert, my tier, slot, -): moved BACK to the 3080's own slots


def test_p1_a_pf2b_record_flips_the_map_without_reading_a_down_slot():
    pd = _peer()
    pd.commit(CELLS, FC.PF2B_COMMIT_JOB)
    assert pd.stats["pf2b_inplace"] == 2 and pd.stats["landed"] == 0


def test_p1_a_cascade_job_still_needs_its_down_slot_the_old_path_is_unchanged():
    pd = _peer()
    # formhp-commitnack-1126 (237): the crash of the boot was "AttributeError: 'DirectLanes' object has no attribute 'index'" -- for a record that
    # is NOT a PF2b one the peer still refuses (no book carries the bytes), but by NAME: the error the V100's commit hook turns into a NACK
    with pytest.raises(FC.FormhpControlError, match="no DOWN slot carries its bytes"):
        pd.commit(CELLS, 7)


def test_237_a_direct_lane_is_never_asked_for_a_down_slot_and_the_v100_hook_nacks_the_named_error():
    import inspect

    from flliper.srt.layers.moe import formhp_onecat_tier as OT
    from flliper.srt.layers.moe import formhp_swap_direct as SD

    assert not hasattr(SD.DirectLanes, "index")                       # straight into the expert slots: no DOWN slot to index
    src = inspect.getsource(SC.PeerSwapData.commit)
    assert 'if k is None and bar is not None and callable(getattr(bar, "index", None)):' in src
    hook = inspect.getsource(OT)
    i = hook.index("self.data.commit(np.asarray(need, np.int32).reshape(-1, CELL_WORDS), int(job))")
    assert "isinstance(exc, FormhpControlError)" in hook[i: i + 600]   # ... is the whole record's refusal there, not a dead rank


class _MailboxBar:               # the 3080's BAR1 mailbox: it keeps DOWN slots
    def __init__(self):
        self.asked = []

    def index(self, seat, direction, job):
        self.asked.append((seat, direction, job))
        return {}


def test_237_a_lane_with_down_slots_is_still_asked():
    pd = _peer()
    bar = _MailboxBar()
    pd.mailbox = types.SimpleNamespace(bar=bar, index=lambda *a: {})
    with pytest.raises(FC.FormhpControlError, match="no DOWN slot carries its bytes"):
        pd.commit(CELLS, 7)
    assert len(bar.asked) == 1 and bar.asked[0][2] == 7


def test_mutant_p1_without_the_job_test_the_peer_dies_again():
    mut = _mod(SC.__file__, "        if int(job) == int(_PF2B_JOB):", "        if False:", "p1")
    with pytest.raises(Exception, match="no DOWN slot carries its bytes"):     # (237): refused by name now, no longer the AttributeError
        _peer(mut).commit(CELLS, FC.PF2B_COMMIT_JOB)


def test_p2_the_swaps_commit_sends_the_pf2b_job():
    sent = []
    tm = FC.ExpertTierMap(torch.zeros((2, 4), dtype=torch.uint8), torch.full((2, 4), 3, dtype=torch.int16), torch.full((2, 4), -1, dtype=torch.int32)) if hasattr(FC, "ExpertTierMap") else None
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    tm = ExpertTierMap(torch.zeros((2, 4), dtype=torch.uint8), torch.full((2, 4), 3, dtype=torch.int16), torch.full((2, 4), -1, dtype=torch.int32))
    ops = object.__new__(X.DeviceXferOps)
    ops.live_map = tm
    ops.control = types.SimpleNamespace(send=lambda arr, fp, **kw: sent.append(kw))
    ops.commit([(0, 1, 1, 5, -1)])
    assert sent == [{"job": FC.PF2B_COMMIT_JOB}], sent


def test_mutant_p2_a_commit_without_the_job_is_caught():
    mut = _mod(X.__file__, "        self.control.send(arr, tier_map_digest(self.live_map), job=PF2B_COMMIT_JOB)", "        self.control.send(arr, tier_map_digest(self.live_map))", "p2")
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    tm = ExpertTierMap(torch.zeros((2, 4), dtype=torch.uint8), torch.full((2, 4), 3, dtype=torch.int16), torch.full((2, 4), -1, dtype=torch.int32))
    sent = []
    ops = object.__new__(mut.DeviceXferOps)
    ops.live_map, ops.control = tm, types.SimpleNamespace(send=lambda arr, fp, **kw: sent.append(kw))
    ops.commit([(0, 1, 1, 5, -1)])
    assert sent == [{}], "the mutant sends a cascade-style record (the peer would die)"


def test_p3_the_copies_go_through_the_side_stream_wrapper():
    calls = []
    ops = object.__new__(X.DeviceXferOps)
    ops.pool = types.SimpleNamespace(submit=lambda f, *a: f(*a))
    ops._on_side = lambda fn, *a: (calls.append("side"), fn(*a))[1]
    assert ops._submit(lambda: 5) == 5 and calls == ["side"]
    # without a card the wrapper just calls the function
    real = object.__new__(X.DeviceXferOps)
    assert real._on_side(lambda x: x + 1, 2) == 3 or torch.cuda.is_available()


class _MergedOps(S5.StreamOps):
    def start_read_all(self, items, cpu_items):
        t = self._t(lambda: (self.read_to_host(items), self.start_read_cpu(cpu_items) and None))
        self.cpu_ms = 12.5
        return t


def test_p4_the_host_read_and_the_streamed_read_are_one_ticket():
    arenas, heat, mem, cells, fields, need, dry, plan = S5._plan_40()
    ops = S5.StreamOps(mem, cells, fields, plan.scratch_rows)
    merged = _MergedOps(mem, cells, fields, plan.scratch_rows)

    def read_cpu_inline(self, items):
        for c, l, e, s, cr in items:
            b = self._expert_bytes(c, l, s)
            self.kept[(l, e)] = {n: v.clone() for n, v in b.items()}
            self.cpu[(l, cr)] = b

    _MergedOps.start_read_cpu = lambda self, items: (read_cpu_inline(self, items), None)[1]
    sw = X.PlaceSwap(plan, merged)
    seen = []
    orig = sw._issue
    sw._issue = lambda start, *a: (seen.append(start.__name__), orig(start, *a))[1]
    src = {k: torch.full((n,), 5, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw.begin(src)
    assert "start_read_all" in seen and "start_read_cpu" not in seen and sw.clock.get("read_cpu_ms") == 12.5, (seen, sw.clock)
    sw.end()


def test_mutant_p4_no_merge_keeps_two_tickets():
    mut = _mod(X.__file__, '''                merged = bool(getattr(p, "to_cpu", None)) and hasattr(o, "start_read_all")''', '''                merged = False''', "p4")
    arenas, heat, mem, cells, fields, need, dry, plan = S5._plan_40()
    merged = _MergedOps(mem, cells, fields, plan.scratch_rows)
    sw = mut.PlaceSwap(plan, merged)
    seen = []
    orig = sw._issue
    sw._issue = lambda start, *a: (seen.append(start.__name__), orig(start, *a))[1]
    src = {k: torch.full((n,), 5, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw.begin(src)
    assert "start_read_all" not in seen and "<lambda>" in seen, f"the mutant keeps the two-ticket order: {seen}"
    sw.end()
