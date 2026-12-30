# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5h-1113 (PF5h): the extra_buffer TRACK snapshot is carried by the host -- natural episodes run under extra_buffer, the production contexts stay cached.

Why a PF5h at all (PF5g): the live server runs extra_buffer (PF5D D log "FINISH-TRACK ... extra_buffer=1", mamba_track_interval=256) and every extend chunk of a long prompt is tracked
(schedule_batch._mamba_radix_cache_v2_req_prepare_for_extend: mask = extend length >= mamba_cache_chunk_size), so track_pass_refusal refused every stage pass (no stage carries the snapshot: nothing wires
StagePools(track=True); the 3080 stage runs the runner's own pools through meta.RunnerSlots (fake Req without a track buffer), the V100 stage has its own kernels).
How upstream does it: with pipeline parallelism every stage keeps the track slot of ITS layers in its own mamba pool (the radix node names the slot index; no transfer). Here the state of every layer lives HOME after the pass
(STATE_OUT applied into the request's host state slot), so the same thing is a HOME copy -- valid exactly when the cut is the END of the pass (state after the pass = state at the cut); the scheduler's chunks are multiples of
the mamba chunk (room widths 6336 / 6400 ...), only the last chunk of a request is not: that pass runs today's path (named).
  K1  an aligned tracked pass runs, the host's track slots hold the state of the request's state slots for every GDN layer (host and remote), one TRACK carried line, run.track_carried counts
  K2  a tracked pass whose cut lies inside the pass is refused by name (today's path), nothing is copied
  K3  FLLIPER_FORMHP_PF2B_TRACK_CARRY=0 restores the old refusal text
  K4  a FORCED episode with an unaligned pass still goes through the PF5g skip-insert path
  K5  carry_track_home translates the track index like the state index
MUTANTS: the pass without the carry call, the carry copying the wrong slot."""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_exec_1109 as E  # noqa: E402

from flliper.srt import formhp_pf2b_book as B  # noqa: E402
from flliper.srt import formhp_pf2b_boot as BT  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_regions as RG  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SRT = pathlib.Path(EX.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]
STAGES = [("5090", 0, 3), ("3080a", 3, 8)]
GDN = [0, 1, 2, 4, 5, 6]


def _mutant(old: str, new: str, tag: str):
    src = (SRT / "formhp_pf2b_exec.py").read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5h_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRT / "formhp_pf2b_exec.py")
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(SRT / "formhp_pf2b_exec.py"), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for k in (EX.TRACK_CARRY_ENV, EX.TRACK_SKIP_ENV):
        monkeypatch.delenv(k, raising=False)
    EX.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=E._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    import flliper.srt.runtime_context as rc

    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(mamba_cache_chunk_size=4), raising=False)
    yield
    EX.reset_for_tests()


class _Req:
    def __init__(self, rid):
        self.rid, self.skip_radix_cache_insert = rid, False

    def finished(self):
        return False


def _batch(lens):
    fb = E.batch(list(lens))
    n = len(lens)
    fb.mamba_track_mask = torch.tensor([True] * n)
    fb.mamba_track_mask_cpu = [True] * n
    fb.mamba_track_seqlens_cpu = list(lens)
    fb.mamba_track_indices = torch.tensor([5 + i for i in range(n)])
    fb.reqs = [_Req(f"r{i}") for i in range(n)]
    return fb


def _run(mod=EX, *, lens, forced=False):
    E.X = mod
    lines = []
    hnd = logging.Handler()
    hnd.emit = lambda r: lines.append(r.getMessage())
    root = logging.getLogger()
    old = root.level
    root.setLevel(logging.INFO)
    root.addHandler(hnd)
    try:
        ex, ep, ctl, holder, finals, haus = E.make(STAGES, swap=E.FakeSwap())
        pools = ex.env_factory().pools
        for l in range(8):                                   # distinct state rows of the two requests' state slots (slots 1, 2): the carry must move THESE
            pools.st[l][1] = torch.tensor([10.0 + l, 11.0 + l, 12.0 + l])
            pools.st[l][2] = torch.tensor([20.0 + l, 21.0 + l, 22.0 + l])
        if forced:
            ep.forced = {"n": 1, "cards": ("5090", "3080a"), "tokens": sum(lens), "tok_s": 5000.0, "pf2a_tok_s": 4000.0, "natural": "pf2a"}
        fb = _batch(lens)
        out = ex.on_forward(E.MR, fb)
    finally:
        root.removeHandler(hnd)
        root.setLevel(old)
        E.X = EX
    return ex, fb, out, lines, pools


def scenario_carry(mod=EX):
    ex, fb, out, lines, pools = _run(mod, lens=[12, 8])
    assert out is not None and ex.run.went, ex.run.reason
    for l in GDN:
        for slot, trk in ((1, 5), (2, 6)):
            assert torch.equal(pools.st[l][trk], pools.st[l][slot]), (l, slot, pools.st[l][trk], pools.st[l][slot])
    assert any(float(pools.st[l][5].abs().sum()) > 0 for l in (0, 1, 2)), "the copy must move real values (host layers keep their rows)"
    assert getattr(ex.run, "track_carried", 0) == 2
    assert len([l for l in lines if "TRACK carried: 2 request(s)" in l]) == 1, lines


def test_k1_an_aligned_tracked_pass_runs_and_the_track_slots_hold_the_home_state():
    scenario_carry()


def test_mutant_k1_the_pass_without_the_carry_is_caught():
    mut = _mutant("        self._track_home()\n", "", "k1")
    with pytest.raises(CAUGHT):
        scenario_carry(mut)


def test_mutant_k1_the_carry_copying_the_wrong_slot_is_caught():
    mut = _mutant("t.index_copy_(0, tidx.to(t.device), t.index_select(0, sidx.to(t.device)))", "t.index_copy_(0, tidx.to(t.device), t.index_select(0, tidx.to(t.device)))", "k1b")
    with pytest.raises(CAUGHT):
        scenario_carry(mut)


def test_k2_a_cut_inside_the_pass_is_refused_by_name_and_nothing_is_copied():
    ex, fb, out, lines, pools = _run(lens=[12, 6])        # 6 rows with a mamba chunk of 4: the cut is 4, the pass end 6
    assert out is None and "INSIDE the pass" in ex.run.reason and "extra_buffer:" in ex.run.reason, ex.run.reason
    assert not any(float(pools.st[l][5].abs().sum()) > 0 for l in GDN)


def test_k3_the_switch_zero_restores_the_old_refusal(monkeypatch):
    monkeypatch.setenv(EX.TRACK_CARRY_ENV, "0")
    ex, fb, out, lines, pools = _run(lens=[12, 8])
    assert out is None and "does not carry the track snapshot" in ex.run.reason, ex.run.reason


def test_k4_a_forced_episode_with_an_unaligned_pass_still_goes_with_the_insert_off():
    ex, fb, out, lines, pools = _run(lens=[12, 6], forced=True)
    assert out is not None and all(r.skip_radix_cache_insert for r in fb.reqs), ex.run.reason


def test_k5_carry_track_home_translates_the_track_index():
    class P:
        class rtp:
            @staticmethod
            def translate_mamba_indices(t):
                return t + 100

        def __init__(self):
            self.st = torch.zeros(300, 2)
            self.st[7] = torch.tensor([1.0, 2.0])

        def state_idx(self, slot):
            return torch.tensor([7])

        def state_of(self, l):
            return (self.st,)

    p = P()
    n = EX.carry_track_home(p, [types.SimpleNamespace(rid="a")], {0: 3}, {"a": 0}, [types.SimpleNamespace(batch_index=0, host_slot=9, pos=4)], [0])
    assert n == 1 and torch.equal(p.st[109], torch.tensor([1.0, 2.0])) and float(p.st[9].abs().sum()) == 0


def test_229a_the_carried_snapshot_takes_the_ple_side_states_with_it(monkeypatch):
    """formhp-pf2b-plecarry-1125: a stage pass's batch carries no ``mamba_track_*``, so the PLE layers wrote the request's WORKING slot only and
    ``carry_track_home`` copied the GDN state alone -- the radix node of an episode pass end kept the short-conv window and the n-gram history
    its ping-pong slot held from the pass of today's path before the episode. The carry copies both pools' rows (MambaPool._slot_siblings), by
    the same translated indices; the switch off = the GDN state alone."""
    from flliper.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool

    sc = ShortConvPool.__new__(ShortConvPool)
    sc.conv_state = torch.zeros(2, 300, 3, 4)            # [PLE layers, slots, C, window]
    sc.conv_state[:, 7] = 5.0
    ng = NGramPool.__new__(NGramPool)
    ng.context = torch.zeros(300, 2, dtype=torch.int64)  # [slots, history]
    ng.context[7] = torch.tensor([11, 12])

    class Rtp:
        _slot_siblings = (sc, ng)

        @staticmethod
        def translate_mamba_indices(t):
            return t + 100

    class P:
        rtp = Rtp()

        def __init__(self):
            self.st = torch.zeros(300, 2)
            self.st[7] = torch.tensor([1.0, 2.0])

        def state_idx(self, slot):
            return torch.tensor([7])

        def state_of(self, l):
            return (self.st,)

    args = ([types.SimpleNamespace(rid="a")], {0: 3}, {"a": 0}, [types.SimpleNamespace(batch_index=0, host_slot=9, pos=4)], [0])
    monkeypatch.setenv(EX.PLE_CARRY_ENV, "0")
    p = P()
    assert EX.carry_track_home(p, *args) == 1 and torch.equal(p.st[109], torch.tensor([1.0, 2.0]))
    assert float(sc.conv_state[:, 109].abs().sum()) == 0 and int(ng.context[109].abs().sum()) == 0          # as before: the GDN state alone
    monkeypatch.delenv(EX.PLE_CARRY_ENV, raising=False)
    EX.PLE_CARRY_STATS.update(copied=0, none=0, failed=0)
    assert EX.carry_track_home(P(), *args) == 1
    assert torch.equal(sc.conv_state[:, 109], sc.conv_state[:, 7]) and float(sc.conv_state[:, 109].min()) == 5.0
    assert ng.context[109].tolist() == [11, 12] and float(sc.conv_state[:, 9].abs().sum()) == 0             # the TRANSLATED slot, not the virtual one
    assert EX.PLE_CARRY_STATS["copied"] == 1
    # a pool without the side states (a stage double, a model without PLE): counted, nothing raised
    Rtp._slot_siblings = ()
    assert EX.carry_track_home(P(), *args) == 1 and EX.PLE_CARRY_STATS["none"] == 1
