# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5g-1113 (PF5g): (1) the forced test episode is no longer refused by the extra_buffer track rule; (2) the rollback of a refused V100 LAND is O(layers), not O(experts).

(1) Read at the code + the PF5D boot log: the live server runs the extra_buffer mamba strategy (D log boot_weg2_dkrnfnvfp4bbar1sw311132200_..._220112.D.log: "FINISH-TRACK ... extra_buffer=1", mamba_track_interval=256).
schedule_batch._mamba_radix_cache_v2_req_prepare_for_extend: ``mask = req.extend_range.length >= mamba_cache_chunk_size`` -- every extend chunk of a long prompt is tracked, formhp_pf2b_exec.track_pass_refusal then named
EVERY stage pass of every plan with a GDN layer on a stage ("extra_buffer: N tracked request(s) and GDN layers on a stage -- the stage does not carry the track snapshot (STAGE_CARRIES_TRACK=False)") and ended the
episode before GO: by construction no PF2b pass could run. The stage carry (formhp_pf2b_pools StagePools(track=True)) is not wired into any stage. Until it is, ONLY the forced test episodes pass, with the radix insert of the
tracked requests switched off (the host's track slot of a remote GDN layer is garbage; no radix node is made from it).
  T1  a NATURAL episode keeps the named refusal, the requests are untouched
  T2  a FORCED episode goes: the pass runs, exactly the batch's requests have skip_radix_cache_insert, one TRACK-SKIP line
  T3  FLLIPER_FORMHP_PF2B_TRACK_SKIP_INSERT=0 restores the refusal for the forced test too; a batch without request objects is refused (nothing to switch off)
(2) Boot PF5D: a LAND job that landed ~210 experts and was refused rolled them back ONE BY ONE (formhp_arena_1cat.OneCatArenaIO.rollback -> ing.release, each waiting for the round stream): FORMHP-ARENA-EVENT release_many,
141 lines at ~5 per second, the NACK went out and the host had raised "table record 2 not acked by every peer" (10 s) -> RANK-DEATH.
  R1  the rollback releases per LAYER (``release_many``), newest layer first, only what is still held
MUTANTS: the forced pass without the insert switch, the per-expert rollback."""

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
from flliper.srt.layers.moe import formhp_arena_1cat as A1  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SRT = pathlib.Path(EX.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]
STAGES = [("5090", 0, 3), ("3080a", 3, 8)]


def _mutant(path: pathlib.Path, old: str, new: str, tag: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    _N[0] += 1
    name = f"_mutant_pf5g_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(EX.TRACK_SKIP_ENV, raising=False)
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


def _tracked_batch(with_reqs=True):
    fb = E.batch([12, 6])
    fb.mamba_track_mask = torch.tensor([True, True])
    fb.mamba_track_mask_cpu = [True, True]
    fb.mamba_track_seqlens_cpu = [12, 6]
    fb.mamba_track_indices = torch.tensor([5, 6])
    if with_reqs:
        fb.reqs = [_Req("a"), _Req("b")]
    return fb


def _run(mod=EX, *, forced, with_reqs=True):
    E.X = mod
    h = types.SimpleNamespace(lines=[])
    hnd = logging.Handler()
    hnd.emit = lambda r: h.lines.append(r.getMessage())
    root = logging.getLogger()
    old = root.level
    root.setLevel(logging.INFO)
    root.addHandler(hnd)
    try:
        ex, ep, ctl, holder, finals, haus = E.make(STAGES, swap=E.FakeSwap())
        if forced:
            ep.forced = {"n": 1, "cards": ("5090", "3080a"), "tokens": 18, "tok_s": 5000.0, "pf2a_tok_s": 4000.0, "natural": "pf2a"}
        fb = _tracked_batch(with_reqs)
        out = ex.on_forward(E.MR, fb)
    finally:
        root.removeHandler(hnd)
        root.setLevel(old)
        E.X = EX
    return ex, fb, out, h.lines


def test_t1_a_natural_episode_keeps_the_named_refusal_and_the_requests_untouched():
    ex, fb, out, lines = _run(forced=False)
    assert out is None and "extra_buffer:" in ex.run.reason and not any(r.skip_radix_cache_insert for r in fb.reqs), ex.run.reason


def scenario_forced_pass_goes(mod=EX):
    ex, fb, out, lines = _run(mod, forced=True)
    assert out is not None and ex.run.went, ex.run.reason
    assert all(r.skip_radix_cache_insert for r in fb.reqs), "the radix insert of the tracked requests must be off"
    assert len([l for l in lines if "TRACK-SKIP (forced test)" in l]) == 1, lines


def test_t2_a_forced_episode_goes_with_the_radix_insert_of_its_requests_off():
    scenario_forced_pass_goes()


def test_mutant_t2_the_forced_pass_without_the_insert_switch_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_exec.py", "                rq.skip_radix_cache_insert = True\n                n += 1", "                n += 1", "t2")
    with pytest.raises(CAUGHT):
        scenario_forced_pass_goes(mut)


def test_t3_the_switch_zero_and_a_batch_without_requests_keep_the_refusal(monkeypatch):
    ex, fb, out, _ = _run(forced=True, with_reqs=False)
    assert out is None and "extra_buffer:" in ex.run.reason, "nothing to switch off: refused"
    monkeypatch.setenv(EX.TRACK_SKIP_ENV, "0")
    EX.reset_for_tests()
    ex, fb, out, _ = _run(forced=True)
    assert out is None and "extra_buffer:" in ex.run.reason and not any(r.skip_radix_cache_insert for r in fb.reqs)


# ---------------------------------------------------------------------------------------------------------------------------------------------- R1
class _Ing:
    def __init__(self, held):
        self.held = set(held)
        self.releases, self.many = [], []

    def local_of(self, L, e):
        return 1 if (L, e) in self.held else None

    def release(self, L, e, stream=None):
        self.releases.append((L, e))
        self.held.discard((L, e))

    def release_many(self, L, es, stream=None):
        self.many.append((L, list(es)))
        for e in es:
            self.held.discard((L, e))


def scenario_rollback_per_layer(mod=A1):
    io = object.__new__(mod.OneCatArenaIO)
    job = [(20, 1), (20, 2), (21, 3), (22, 4), (22, 5), (22, 6), (22, 7)]
    io._job, io._reused, io._refused, io.stream = list(job), set(), None, None
    io.stats = {"rolled_back": 0}
    io.ing = _Ing([(L, e) for L, e in job if e != 5])          # (22, 5) was already freed by end_job: skipped
    io._freed = lambda layers: None
    io.rollback(1)
    assert io.ing.releases == [], "no per-expert release in a rollback"
    assert io.ing.many == [(22, [7, 6, 4]), (21, [3]), (20, [2, 1])], io.ing.many
    assert io.stats["rolled_back"] == 6


def test_r1_the_rollback_releases_per_layer_newest_first_and_only_what_is_held():
    scenario_rollback_per_layer()


def test_mutant_r1_the_per_expert_rollback_is_caught():
    old = "                if callable(many):\n                    many(L, es, stream=self.stream)"
    new = "                if False:\n                    many(L, es, stream=self.stream)"
    mut = _mutant(SRT / "layers" / "moe" / "formhp_arena_1cat.py", old, new, "r1")
    with pytest.raises(CAUGHT):
        scenario_rollback_per_layer(mut)
