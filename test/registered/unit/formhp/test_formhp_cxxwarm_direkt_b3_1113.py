# SPDX-License-Identifier: Apache-2.0
"""CX1B3 (formhp-cxxwarm-direkt-b3-1113): the C++ recording straight from the code, rungs only, one step per distinct key family. CPU only.

Evidence: boot_weg2_dkrnfnvfp4bbar1sw311131125_b77afce948_1113_112544.D.log (BS16F).

Pinned here:
  * the phase end sees a request that sits in ``last_batch`` / ``result_queue`` (log: ``greedy-bs8 wall_s=1.0`` for 96 new tokens; the next phase prefilled with ``#running-req: 8``),
  * the rung ladder (ladder_for / warm_bs / plan / census): 15 rungs at 32 seats, no variant phases with the sweep, one padcheck phase, the key census,
  * the two group gates (ROUNDPAD live? every variant swept?) and their fallbacks,
  * the verdict names a rung with variants missing; the KEYS line,
  * SegmentGraph.sweep: all variants of a family in one call, a failed probe is forgotten, the state is put back, once per family.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_cxxrec as rec  # noqa: E402
from flliper.srt import formhp_cxxwarm as cw  # noqa: E402
from flliper.srt.speculative import formhp_segment_graph as sg  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

LAD16 = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16]
LAD32 = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC", "1")
    for k in ("FLLIPER_FORMHP_SELACC_SWEEP", "FLLIPER_FORMHP_CXXWARM_RUNGS", "FLLIPER_FORMHP_ROUNDPAD", "FLLIPER_FORMHP_CXXWARM_STRICT", "FLLIPER_FORMHP_CXXREC_BUDGET_S"):
        monkeypatch.delenv(k, raising=False)
    rec.reset_for_tests()
    yield
    rec.reset_for_tests()


def sa(max_bs, ladder=None):
    return SimpleNamespace(max_running_requests=max_bs, cuda_graph_bs_decode=ladder, speculative_draft_window_size=64, speculative_num_draft_tokens=8, chunked_prefill_size=256)


# ---------------------------------------------------------------------------------------------------------- 1: the phase end
class _Req:
    def __init__(self, rid, done=False):
        self.rid = rid
        self._done = done

    def finished(self):
        return self._done


def test_live_rids_sees_the_extend_batch_that_is_not_merged_yet():
    """A request whose prefill ran in the previous iteration is in last_batch only (merge happens inside get_next_batch_to_run, after step())."""
    sched = SimpleNamespace(running_batch=SimpleNamespace(reqs=[_Req("run")]), waiting_queue=[], chunked_req=None,
                            last_batch=SimpleNamespace(reqs=[_Req("pf1"), _Req("pf2")]))
    assert rec.SchedHooks().live_rids(sched) == {"run", "pf1", "pf2"}


def test_live_rids_sees_the_overlap_result_queue_and_skips_finished_requests():
    sched = SimpleNamespace(running_batch=None, waiting_queue=[], chunked_req=None, last_batch=SimpleNamespace(reqs=[_Req("done", True), _Req("go")]),
                            result_queue=[(SimpleNamespace(reqs=[_Req("q1"), _Req("q2", True)]), object()), ("foreign",)])
    assert rec.SchedHooks().live_rids(sched) == {"go", "q1"}


def test_the_machine_does_not_end_a_phase_while_its_rids_sit_in_last_batch():
    hooks = SeatlessHooks()
    sched = SimpleNamespace(server_args=sa(3), model_config=SimpleNamespace(vocab_size=32000), running_batch=None, waiting_queue=[], chunked_req=None, last_batch=None)
    hooks.sched = sched
    go = rec.GO_PREFIX + "1"
    sched.waiting_queue = [_Req(go)]
    rec.note_request_in(go)
    sched.waiting_queue = []
    for _ in range(12):
        rec.step(sched, hooks)
        if rec.status()["pstate"] == "wait":
            break
    assert rec.status()["pstate"] == "wait" and rec.status()["phase"]
    # the phase's requests were fed: the test moves them into last_batch (prefill ran, not merged) -> the phase must NOT end
    sched.last_batch = SimpleNamespace(reqs=[_Req(r) for r in rec._REC.cur_rids])
    idx = rec.status()["phase_idx"]
    for _ in range(5):
        rec.step(sched, hooks)
    assert rec.status()["phase_idx"] == idx and rec.status()["pstate"] == "wait"
    sched.last_batch = None   # merged and finished
    rec.step(sched, hooks)
    assert rec.status()["phase_idx"] == idx + 1


class SeatlessHooks(rec.Hooks):
    """The real live_rids (SchedHooks) on a fake scheduler, everything else trivial; feeds put the rids into the waiting queue."""

    def __init__(self):
        self.sched = None
        self.t = 0.0
        self.status = {}
        self.statuses = []
        self.flags_fn = None
        self.agree_fn = None
        self.fed = []

    def live_rids(self, sched):
        return rec.SchedHooks().live_rids(sched)

    def inject_queue(self, sched, specs):
        self.fed.append([s["rid"] for s in specs])
        sched.waiting_queue = [_Req(s["rid"]) for s in specs]
        # the scheduler pops them into a batch at once: they leave the waiting queue
        sched.waiting_queue = []

    def seat_ask(self, sched, n):
        return True

    def seat_exit(self, sched, token):
        pass

    def cxx_status(self, sched):
        return self.statuses.pop(0) if self.statuses else dict(self.status)

    def agree(self, sched, local_ok):
        return bool(local_ok) if self.agree_fn is None else bool(self.agree_fn(local_ok))

    def agree_flags(self, sched, flags):
        return list(flags) if self.flags_fn is None else list(self.flags_fn(list(flags)))

    def abort_rids(self, sched, rids):
        pass

    def now(self):
        self.t += 0.01
        return self.t


# ---------------------------------------------------------------------------------------------------------- 2: rungs, plan, census
def test_ladder_for_the_launch_ladders():
    assert cw.ladder_for(sa(16, LAD16), 16) == tuple(LAD16)
    assert cw.ladder_for(sa(32, LAD32), 32) == tuple(LAD32) and len(cw.ladder_for(sa(32, LAD32), 32)) == 15
    assert cw.ladder_for(sa(8, list(range(1, 9))), 8) is None          # dense: every bs is a rung, nothing to pad
    assert cw.ladder_for(sa(8), 8) is None                              # no ladder named
    assert cw.ladder_for(sa(32, LAD32), 24) == (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24)   # cut to max_bs, max_bs the top rung


def test_rungs_switches(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDPAD", "0")
    assert cw.ladder_for(sa(16, LAD16), 16) is None                     # no padding, no rungs
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDPAD", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_RUNGS", "0")
    assert cw.ladder_for(sa(16, LAD16), 16) is None


def test_warm_bs_is_the_ladder_once_set_and_every_bs_otherwise():
    assert cw.warm_bs(16) == tuple(range(1, 17))
    cw.set_warm_ladder(LAD16)
    assert cw.warm_bs(16) == tuple(LAD16) and cw.warm_ladder() == tuple(LAD16)
    cw.set_warm_ladder(None)
    assert cw.warm_bs(16) == tuple(range(1, 17))


def _names(max_bs, lad):
    cw.set_warm_ladder(lad)
    try:
        return [p.name for p in cw.plan(max_bs, 64, 8, 256)]
    finally:
        cw.set_warm_ladder(None)


def test_the_plan_counts_at_8_16_32_seats(monkeypatch):
    # the BS16F numbers: the old form planned 89 / 177 / 353 phases (+ the recorder's prime = 90 / 178 / 354); nemochonk-1224: and one per batch size for the rounds with a penalty
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "0")
    old = {n: len(_names(n, None)) for n in (8, 16, 32)}
    assert old == {8: 89 + 8, 16: 177 + 16, 32: 353 + 32}
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "1")
    new = {8: len(_names(8, None)), 16: len(_names(16, LAD16)), 32: len(_names(32, LAD32))}
    # sweep: prewarm, grow, growbs x2 (+ padcheck at a ladder) + per rung greedy + default + penalty; no variant phases
    assert new == {8: 4 + 3 * 8, 16: 4 + 1 + 3 * 11, 32: 4 + 1 + 3 * 15}
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_PENALTY", "0")
    assert len(_names(32, LAD32)) == 35


def test_the_plan_has_no_variant_phases_with_the_sweep_and_one_padcheck(monkeypatch):
    names = _names(32, LAD32)
    assert not any(n.startswith("var") for n in names)
    assert [n for n in names if n.startswith("padcheck")] == ["padcheck-bs9"]
    assert names.index("padcheck-bs9") > names.index("growbs-narrow-bs32") and names.index("padcheck-bs9") < names.index("greedy-bs1")
    assert [n for n in names if n.startswith("greedy-")] == [f"greedy-bs{b}" for b in LAD32]
    assert [n for n in names if n.startswith("default-")] == [f"default-bs{b}" for b in LAD32]
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "0")
    old = _names(16, LAD16)
    assert any(n.startswith("varmixall-bs") for n in old) and sum(1 for n in old if n.startswith("var")) == (6 + 9 * (len(LAD16) - 1))   # sweep off: the variant phases are back


def test_padcheck_bs():
    cw.set_warm_ladder(LAD16)
    assert cw.padcheck_bs(16) == 9
    cw.set_warm_ladder([1, 2, 3, 4, 6, 8])
    assert cw.padcheck_bs(8) == 5
    cw.set_warm_ladder(None)
    assert cw.padcheck_bs(16) == 0


def test_the_verdict_demands_the_rungs_only_when_a_ladder_is_set():
    st = {"tail": {}, "prep": {}, "chain": "armed", "tail_bs_armed": LAD16, "prep_bs_pass": LAD16, "run_rounds": 5}
    cw.set_warm_ladder(None)
    assert any(k == "tail:bs9" for k, _ in cw.verdict(st, 16))     # every bs: bs9 has no key
    cw.set_warm_ladder(LAD16)
    assert not any(k in ("tail:bs9", "tail:bs11", "prep:bs13") for k, _ in cw.verdict(st, 16))


def test_key_census_at_8_16_32():
    one = cw.key_census(8)
    assert (one["rungs"], one["tail"], one["prep"], one["chain"]) == (8, 24, 8, 1)             # the 8-seat boot's "tail=16 prep=8" (boot ..._6429a75613_1113_085445 BOOT OK) and the 8 with a penalty (nemochonk-1224)
    assert cw.key_census(16, LAD16)["rungs"] == 11
    c32 = cw.key_census(32, LAD32)
    assert (c32["rungs"], c32["tail"], c32["prep"], c32["chain"]) == (15, 45, 15, 1)
    assert c32["variants"] == 15 * cw.SELACC_SWEEP_COUNT and c32["keys"] == 45 + 15 + 1 + 15 * cw.SELACC_SWEEP_COUNT
    every = cw.key_census(32)
    assert every["rungs"] == 32 and every["tail"] == 96 and every["prep"] == 32            # without the rungs: 2x the key families


def test_the_sweep_list_is_the_bs16f_set_and_matches_the_census_constant():
    w2 = pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    assert len(w2.SELACC_SWEEP_BASE) == cw.SELACC_SWEEP_COUNT == 12
    assert len(set(w2.SELACC_SWEEP_BASE)) == 12
    # exactly the twelve tuples of the BS16F log (need_k, need_p, need_m, max_top_k, uniform_top_k_value)
    k = 1 << 30
    log = {(True, True, False, k, None), (True, False, False, k, None), (True, True, True, k, None), (False, False, False, k, k), (True, True, False, 20, None),
           (False, True, False, k, k), (True, False, True, k, None), (True, True, False, 20, 20), (False, False, True, k, k), (True, False, False, 40, 40),
           (True, False, False, 40, None), (True, False, False, 20, 20)}
    assert set(w2.SELACC_SWEEP_BASE) == log
    for v in w2.selacc_sweep_variants():
        assert len(v) == 7 and v[5] in (True, False) and v[6] in ("joint", "topk_first_minp")


# ---------------------------------------------------------------------------------------------------------- 3: the two group gates
def _armed_machine(max_bs=16, ladder=LAD16, status=None, flags_fn=None, agree_fn=None):
    hooks = SeatlessHooks()
    hooks.status = status or {}
    hooks.flags_fn = flags_fn
    hooks.agree_fn = agree_fn
    sched = SimpleNamespace(server_args=sa(max_bs, ladder), model_config=SimpleNamespace(vocab_size=32000), running_batch=None, waiting_queue=[], chunked_req=None, last_batch=None)
    go = rec.GO_PREFIX + "1"
    sched.waiting_queue = [_Req(go)]
    rec.note_request_in(go)
    sched.waiting_queue = []
    return hooks, sched


def _drive(hooks, sched, steps=4000):
    for _ in range(steps):
        rec.step(sched, hooks)
        if rec.status()["done"]:
            return True
    return False


def test_the_boot_records_the_rungs_and_logs_the_keys_line(caplog):
    st = {"tail": {f"bs{b}/track=True/interval=256": "armed" for b in LAD16}, "prep": {f"bs{b}/block8/x": "pass" for b in LAD16}, "chain": "armed",
          "tail_bs_armed": LAD16, "prep_bs_pass": LAD16, "run_rounds": 9, "roundpad": {"on": True, "off": "", "rounds": 7},
          "selacc_variants": {b: 12 for b in LAD16}, "selacc_expected": 12}
    hooks, sched = _armed_machine(status=st)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        assert _drive(hooks, sched)
    names = [r[0].rsplit("-", 2)[0][len(rec.REC_PREFIX):] for r in hooks.fed]
    assert any(n.startswith("padcheck-bs9") for n in names) and not any(n.startswith("var") for n in names)
    assert [n for n in names if n.startswith("greedy-bs")] == [f"greedy-bs{b}" for b in LAD16]
    assert not any(n.startswith(("greedy-bs9", "greedy-bs11", "greedy-bs13")) for n in names)
    msgs = " | ".join(caplog.messages)
    assert "distinct keys" in msgs and "rungs 11: tail 33, prep 11, chain 1, selacc variants 132" in msgs and "bound 300 s" in msgs
    assert "FORMHP-CXXREC KEYS DONE tail=11 prep=11 chain=armed selacc_variants=132 keys_found=155 keys_expected=177" in msgs and "WITHIN" in msgs and "padding=rungs" in msgs
    assert rec.status()["state"] == "done" and cw.warm_ladder() == tuple(LAD16)


def test_padding_not_live_falls_back_to_every_bs(caplog):
    st = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 0}}
    hooks, sched = _armed_machine(status=st)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        assert _drive(hooks, sched)
    names = [r[0].rsplit("-", 2)[0][len(rec.REC_PREFIX):] for r in hooks.fed]
    for b in (9, 11, 13, 14, 15):
        assert f"greedy-bs{b}" in names and f"default-bs{b}" in names
    assert "ROUNDPAD NOT LIVE" in " | ".join(caplog.messages) and cw.warm_ladder() is None
    assert any("padding=fallback-every-bs" in m for m in caplog.messages)


def test_padding_off_reason_is_not_live():
    assert cw.padding_live({"roundpad": {"on": True, "off": "mamba-slot-0-is-allocated", "rounds": 4}}) is False
    assert cw.padding_live({"roundpad": {"on": True, "off": "", "rounds": 0}}) is False
    assert cw.padding_live({}) is False
    assert cw.padding_live({"roundpad": {"on": True, "off": "", "rounds": 3}}) is True


def test_a_rank_without_the_worker_never_vetoes_the_padding():
    hooks, sched = _armed_machine(status=None)
    hooks.cxx_status = lambda s: None            # a shadow rank: no worker, no status
    hooks.agree_fn = None
    assert _drive(hooks, sched)
    assert cw.warm_ladder() == tuple(LAD16)       # nobody vetoed: the rungs stand


def test_a_group_veto_on_the_padding_is_taken_by_every_rank():
    st = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 9}}   # THIS rank says live ...
    hooks, sched = _armed_machine(status=st, agree_fn=lambda ok: False if (rec._REC.cur is None and rec._REC.pad_checked and not rec._REC.seg_checked) else ok)  # ... another says no
    assert _drive(hooks, sched)
    assert cw.warm_ladder() is None and rec._REC.pad_fallback is True


def test_sweep_left_variants_out_runs_their_phases(caplog):
    st = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 9}, "selacc_variants": {**{b: 12 for b in LAD16}, 10: 7, 16: 0}, "selacc_expected": 12}
    hooks, sched = _armed_machine(status=st)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        assert _drive(hooks, sched)
    names = [r[0].rsplit("-", 2)[0][len(rec.REC_PREFIX):] for r in hooks.fed]
    assert "vartopp-bs10" in names and "varmixagent-bs16" in names and "vartopp-bs12" not in names
    assert "SWEEP left selacc variants out at bs 10,16" in " | ".join(caplog.messages)


def test_the_sweep_vote_is_the_group_minimum():
    st = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 9}, "selacc_variants": {b: 12 for b in LAD16}, "selacc_expected": 12}
    hooks, sched = _armed_machine(status=st, flags_fn=lambda flags: [i != 4 for i in range(len(flags))])   # another rank misses bs5
    assert _drive(hooks, sched)
    names = [r[0].rsplit("-", 2)[0][len(rec.REC_PREFIX):] for r in hooks.fed]
    assert "vartopp-bs5" in names and "vartopp-bs6" not in names


def test_every_rank_casts_the_same_votes_whatever_it_read_locally(monkeypatch):
    """Review d: the form (rungs, sweep) is voted once at the start and both gates always vote -- a rank whose env / ladder differs casts the SAME collectives (same kinds, same lengths)."""
    def votes(ladder, sweep):
        monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", sweep)
        rec.reset_for_tests()
        hooks, sched = _armed_machine(max_bs=16, ladder=ladder)
        seq = []
        hooks.flags_fn = lambda flags: (seq.append(("flags", len(flags))), list(flags))[1]
        orig = hooks.agree

        def agree(sch, ok):
            seq.append(("agree",))
            return orig(sch, ok)

        hooks.agree = agree
        assert _drive(hooks, sched)
        return [v for v in seq if v[0] == "flags"], rec.status()

    a, _ = votes(LAD16, "1")
    b, _ = votes(None, "0")
    assert a == b == [("flags", 16), ("flags", 16), ("flags", 64)]     # start form, seg gate, catch-up vector: in both


def test_the_pad_gate_votes_without_a_ladder():
    hooks, sched = _armed_machine(max_bs=3, ladder=None)
    n_agree = []
    orig = hooks.agree
    hooks.agree = lambda sch, ok: (n_agree.append(rec._REC.pad_checked), orig(sch, ok))[1]
    assert _drive(hooks, sched)
    assert rec._REC.ladder is None and True in n_agree          # a vote was cast at the gate although there is no ladder (pad_checked already set)


def test_the_group_decides_the_form_not_one_rank(monkeypatch):
    # another rank has no rung form (all True) but also misses the sweep and says bs8 is no rung
    live = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 5}}
    hooks, sched = _armed_machine(max_bs=16, ladder=LAD16, status=live, flags_fn=lambda flags: [ok and (i != 7) for i, ok in enumerate(flags)] if len(flags) == 16 else list(flags),
                                  agree_fn=lambda ok: False if rec._REC.state == "armed" else ok)      # the sweep vote of the start (state still armed)
    assert _drive(hooks, sched)
    assert 8 not in (rec._REC.ladder or ()) and 16 in rec._REC.ladder          # the group's ladder is the intersection
    assert rec._REC.sweep is False and cw.sweep_on() is False                  # one rank said no -> nobody sweeps, the plan carries the variant phases
    names = [r[0].rsplit("-", 2)[0][len(rec.REC_PREFIX):] for r in hooks.fed]
    assert "vartopp-bs10" in names


def test_verdict_names_a_rung_with_variants_missing():
    base = {"tail": {}, "prep": {}, "chain": "armed", "tail_bs_armed": [], "prep_bs_pass": [], "run_rounds": 5, "selacc_expected": 12, "selacc_variants": {1: 12, 2: 11}}
    miss = [k for k, _ in cw.verdict(base, 2) if k.startswith("seg:")]
    assert miss == ["seg:bs2"]
    assert cw.missing_variants({"selacc_expected": 0}, 2) == [] and cw.missing_variants(None, 2) == []
    assert cw.missing_variants(base, 2) == [(2, 11, 12)]


def test_catchup_phases_for_a_rung_without_variants_are_the_variant_phases():
    base = cw.plan(4, 64, 8, 256)
    got = cw.catchup_phases(base, [("seg", "bs3/x")], 1)
    assert [p.name for p in got] == [f"catchup1-{p.name}" for p in cw.variant_phases(3, 128, 8)] and all(p.bs == 3 and p.per_req for p in got)


# ---------------------------------------------------------------------------------------------------------- 4: the status carries the proof
class _Seg:
    def __init__(self, fam):
        self._f = fam

    def family_counts(self):
        return dict(self._f)


def test_status_carries_roundpad_and_selacc_counts(monkeypatch):
    pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    from flliper.srt.speculative import dflash_worker_v2 as w2

    worker = SimpleNamespace(__dict__={})
    worker.__dict__.update({"_roundpad_on": True, "_roundpad_rounds": 5, "_roundpad_off": "", "_selacc_seg": _Seg({16: 12, 10: 3})})
    st = cw.status(worker)
    assert st["roundpad"] == {"on": True, "off": "", "rounds": 5}
    assert st["selacc_variants"] == {16: 12, 10: 3} and st["selacc_expected"] == len(w2.SELACC_SWEEP_BASE)
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "0")
    assert cw.status(worker)["selacc_expected"] == 0


# ---------------------------------------------------------------------------------------------------------- 5: SegmentGraph.sweep
class _CpuGraph:
    def capture(self, body):
        self.body = body
        body()

    def replay(self):
        self.body()


class _St:
    def __init__(self):
        self.stats = torch.zeros(2, dtype=torch.int64)
        self.probs = torch.zeros(2, 3)
        self.calls = []


def _seg(monkeypatch, warmup=2):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    return sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=warmup, every=0)


def _variant_body(st, tag, boom=False):
    def body(c):
        st.calls.append(tag)
        if boom:
            raise RuntimeError("probe boom")
        out = c * tag + st.stats[0]
        st.stats[0] += 1
        return (out.to(torch.int32),)

    return body


def _sweep(seg, st, variants, cands=None):
    cands = torch.tensor([1, 2]) if cands is None else cands
    return seg.sweep(key_extra=(5, "x"), staged=[cands], pinned=[st.stats, st.probs], mutable=[st.stats], zero_check=st.probs, variants=variants)


def test_sweep_captures_every_variant_in_one_call_and_puts_the_state_back(monkeypatch):
    seg, st = _seg(monkeypatch), _St()
    st.stats[0] = 41
    got, had, bad = _sweep(seg, st, [(("v", i), _variant_body(st, i + 2)) for i in range(4)])
    assert (got, had, bad) == (4, 0, 0)
    assert int(st.stats[0]) == 41                                    # the mutable counter is exactly as before the sweep
    assert seg.family_counts() == {5: 4}
    assert seg.sweep_done((5, "x"), [torch.tensor([1, 2])], [st.stats, st.probs]) is True
    # a real round of a swept variant replays its graph (no eager, no capture)
    before = len(st.calls)
    out = seg.run(key_extra=(5, "x"), staged=[torch.tensor([3, 4])], pinned=[st.stats, st.probs], mutable=[st.stats], zero_check=st.probs,
                  body=_variant_body(st, 3), eager=lambda: _variant_body(st, 3)(torch.tensor([3, 4])), variant=("v", 1))
    assert out is not None and out[0].tolist() == [3 * 3 + 41, 4 * 3 + 41]
    assert len(st.calls) > before   # the graph body ran on replay (CPU double); the captured entry was used, not a new warm-up
    assert seg.counts["warmup"] == 4 * 2


def test_sweep_runs_once_per_family_and_skips_what_exists(monkeypatch):
    seg, st = _seg(monkeypatch), _St()
    vs = [(("v", i), _variant_body(st, i + 2)) for i in range(3)]
    assert _sweep(seg, st, vs[:2]) == (2, 0, 0)
    assert _sweep(seg, st, vs) == (1, 2, 0)                           # the two that exist are counted, not run again
    assert seg.counts["warmup"] == 3 * 2


def test_a_failed_probe_is_forgotten_not_left_dead(monkeypatch, caplog):
    seg, st = _seg(monkeypatch), _St()
    vs = [(("ok", 0), _variant_body(st, 2)), (("bad", 1), _variant_body(st, 3, boom=True)), (("ok", 2), _variant_body(st, 4))]
    with caplog.at_level(logging.INFO):
        got, had, bad = _sweep(seg, st, vs)
    assert (got, had, bad) == (2, 0, 1)
    assert seg.family_counts() == {5: 2}
    key, fam = seg._keys((5, "x"), [torch.tensor([1, 2])], [st.stats, st.probs], ("bad", 1))
    assert key not in seg._ents                                        # forgotten: the variant stays free for its first REAL round
    assert ("bad", 1) not in seg._fams[fam].variants
    assert any("SWEEP bs=5 variants=3 captured=2 already=0 failed=1" in m for m in caplog.messages)


def test_sweep_does_nothing_when_off_or_without_cuda_if_required(monkeypatch):
    seg, st = _seg(monkeypatch), _St()
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "0")
    off = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2, every=0)
    assert _sweep(off, st, [(("v", 0), _variant_body(st, 2))]) == (0, 0, 0)
    req = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=True, warmup=2, every=0)
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    req2 = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=True, warmup=2, every=0)
    assert _sweep(req2, st, [(("v", 0), _variant_body(st, 2))]) == (0, 0, 0)    # CPU tensors under a CUDA-only segment: untouched
    del req


def test_sweep_is_not_run_inside_a_cxx_recording(monkeypatch):
    seg, st = _seg(monkeypatch), _St()
    from flliper.srt.speculative import formhp_round_record as rr

    monkeypatch.setattr(rr, "active", lambda: object())
    assert _sweep(seg, st, [(("v", 0), _variant_body(st, 2))]) == (0, 0, 0)
    assert st.calls == []


# ---------------------------------------------------------------------------------------------------------- 6: review b2 -- the cap, the evictions
def test_segment_cap_is_sized_from_the_census(monkeypatch):
    assert cw.segment_cap(None, 8) == 8 * 13 * 2 + 64 == 272
    assert cw.segment_cap(None, 16) == 480 and cw.segment_cap(None, 32) == 896
    assert cw.segment_cap(SimpleNamespace(max_running_requests=32)) == 896
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "0")
    assert cw.segment_cap(None, 8) == 8 * 11 * 2 + 64
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_MAX_KEYS", "123")
    assert cw.segment_cap(None, 32) == 123
    monkeypatch.delenv("FLLIPER_FORMHP_SELACC_MAX_KEYS")
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_FAMILIES", "4")
    assert cw.segment_cap(None, 32) == 32 * 13 * 4 + 64


def _swept_families(seg, st, n_fam):
    for bs in range(1, n_fam + 1):
        seg.sweep(key_extra=(bs, "x"), staged=[torch.tensor([1, 2])], pinned=[st.stats, st.probs], mutable=[st.stats], zero_check=st.probs,
                  variants=[(("v", i), _variant_body(st, i + 2)) for i in range(12)])


def test_15_rungs_x_12_variants_all_stay_with_the_census_cap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2, every=0, max_keys=cw.segment_cap(None, 32))
    st = _St()
    _swept_families(seg, st, 15)
    assert seg.family_counts() == {bs: 12 for bs in range(1, 16)} and seg.evicted == 0


def test_the_stock_cap_of_64_evicts_swept_variants_and_names_it(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2, every=0)     # max_keys default 64
    st = _St()
    with caplog.at_level(logging.WARNING):
        _swept_families(seg, st, 15)
    assert seg.evicted == 15 * 12 - 64 and sum(seg.family_counts().values()) == 64
    assert any("EVICT entry of bs=" in m and "FLLIPER_FORMHP_SELACC_MAX_KEYS" in m for m in caplog.messages)
    miss = dict(cw.verdict({"tail": {}, "prep": {}, "chain": "armed", "run_rounds": 1, "selacc_evicted": seg.evicted, "selacc_cap": 64}, 1))
    assert "seg:evict" in miss and "evicted by the cap 64" in miss["seg:evict"]


def test_status_carries_evictions_cap_and_sweep_totals():
    pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")

    class Seg(_Seg):
        evicted, _max_keys, sweep_mib, sweep_ms = 3, 272, 41.25, 1234.5

    worker = SimpleNamespace()
    worker.__dict__["_selacc_seg"] = Seg({8: 12})
    st = cw.status(worker)
    assert (st["selacc_evicted"], st["selacc_cap"], st["selacc_sweep_mib"], st["selacc_sweep_ms"]) == (3, 272, 41.2, 1234.5)


def test_the_worker_builds_the_selacc_graph_with_the_census_cap():
    import inspect

    w2 = pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    assert "max_keys=_selacc_max_keys()" in inspect.getsource(w2.DFlashWorkerV2._selacc_graph_run)


# ---------------------------------------------------------------------------------------------------------- 7: review b1 / b3
def test_the_sweep_runs_only_while_the_recording_runs():
    w2 = pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    for state, active, want in (("run", True, True), ("armed", True, False), ("failed", True, False), ("done", False, False), ("idle", False, False), ("run", False, False)):
        rec._REC.state = state
        rec.ACTIVE[0] = active
        assert w2._selacc_sweep_active() is want, (state, active)


def test_the_sweep_line_names_the_memory_growth_and_the_total(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2, every=0)
    reads = iter([(100 << 20, 5000 << 20), (112 << 20, 4990 << 20), (112 << 20, 4990 << 20), (130 << 20, 4975 << 20)])
    monkeypatch.setattr(sg, "_mem_snapshot", lambda: next(reads))
    st = _St()
    with caplog.at_level(logging.INFO):
        _swept_families(seg, st, 2)
    assert seg.sweep_mib == 30.0
    assert any("reserved_mib=+12.0 (torch +12.0; driver +10.0 is process-wide, information only)" in m and "sweep_total_mib=12.0" in m for m in caplog.messages)
    assert any("reserved_mib=+18.0" in m and "sweep_total_mib=30.0" in m for m in caplog.messages)


def test_the_sweep_total_is_booked_in_the_card_ledger(monkeypatch):
    w2 = pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    from flliper.srt import formhp_vram_ledger as vl

    booked = []
    led = SimpleNamespace(book=lambda name, mib, phase="serve", source="": booked.append((name, mib, phase)))
    monkeypatch.setattr(vl, "current", lambda: led)
    w2._book_sweep(SimpleNamespace(sweep_mib=41.5))
    assert booked == [("selacc-sweep-graphs", 41.5, "serve")]
    booked.clear()
    w2._book_sweep(SimpleNamespace(sweep_mib=0.0))
    assert booked == []


# ---------------------------------------------------------------------------------------------------------- 8: review e -- the KEYS line
def test_project_s_is_a_linear_fit_of_the_measured_rungs():
    assert cw.project_s([(2, 10.0), (4, 20.0), (8, 40.0)], 30.0, (1, 2, 3)) == pytest.approx(30.0 + 5 + 10 + 15)
    assert cw.project_s([(4, 8.0)], 10.0, (1, 2)) == pytest.approx(10.0 + 16.0)
    assert cw.project_s([], 10.0, (1,)) is None
    assert cw.project_s([(1, 1.0), (2, 1.0)], 0.0, (5,)) == pytest.approx(1.0)    # a flat measurement projects flat; a negative fit never goes below 0


def test_the_keys_line_carries_the_split_and_the_projection(caplog):
    st = {"tail": {f"bs{b}/track=True/interval=256": "armed" for b in LAD16}, "prep": {f"bs{b}/block8/x": "pass" for b in LAD16}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 7},
          "selacc_variants": {b: 12 for b in LAD16}, "selacc_expected": 12, "selacc_evicted": 0, "selacc_cap": 480, "selacc_sweep_ms": 5400.0, "selacc_sweep_mib": 36.5}
    hooks, sched = _armed_machine(status=st)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        assert _drive(hooks, sched)
    line = next(m for m in caplog.messages if "FORMHP-CXXREC KEYS DONE" in m)
    for token in ("keys_found=155", "keys_expected=177", "fixed_s=", "seat_wait_s=", "run_s=", "prefill_decode=UNMEASURED", "rung_s=1:", ",16:", "sweep_ms_sum=5400", "sweep_mib=36.5",
                  "catchup_s=", "appended=pad:0,seg:0,catchup:", "evicted=0", "cap=480", "proj_s32=", "linear fit of 11 rung(s)"):
        assert token in line, (token, line)
    assert sum(1 for m in caplog.messages if "FORMHP-CXXREC KEYS" in m) == 1


def test_the_keys_line_counts_the_appended_phases():
    st = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 0}}
    hooks, sched = _armed_machine(status=st)
    assert _drive(hooks, sched)
    assert rec._REC.appended["pad"] > 0                                            # the padding fallback phases are counted


def test_the_keys_line_is_printed_when_the_recording_fails(caplog):
    st = {"tail": {"bs1/track=True/interval=256": "armed"}, "prep": {}, "chain": "armed"}
    hooks, sched = _armed_machine(max_bs=3, ladder=None, status=st)
    hooks.t = 0.0
    for _ in range(3):
        rec.step(sched, hooks)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        rec._fail("phase x: timeout", "timeout")
        rec._fail("again", "error")
    lines = [m for m in caplog.messages if "FORMHP-CXXREC KEYS FAILED kind=timeout" in m]
    assert len(lines) == 1 and "keys_found=" in lines[0] and "keys_expected=" in lines[0]    # once, with the failure kind


# ---------------------------------------------------------------------------------------------------------- 9: CX2B5 -- the distributor decides BEFORE the sweep allocates
class _FakeLedger:
    """CardLedger.scope stand-in: records every ask; refuses (ScopeOverFreeError) above ``avail``."""

    def __init__(self, avail=10_000.0, unreadable=False):
        self.avail, self.unreadable, self.asks, self.open, self.max_open = avail, unreadable, [], 0, 0

    def scope(self, name, mib, lent=False):
        import contextlib

        from flliper.srt import formhp_vram_ledger as vl

        @contextlib.contextmanager
        def cm():
            self.asks.append((name, float(mib)))
            if self.unreadable:
                raise vl.ScopeUnreadableError("free unreadable")
            if mib > self.avail:
                raise vl.ScopeOverFreeError(f"{name} asks {mib} over {self.avail}")
            self.open += 1
            self.max_open = max(self.max_open, self.open)
            try:
                yield
            finally:
                self.open -= 1

        return cm()


def _scoped_setup(monkeypatch, led, start=None):
    w2 = pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    from flliper.srt import formhp_vram_ledger as vl

    monkeypatch.setattr(vl, "_CARD", {**vl._CARD, "ledger": led})
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    if start is not None:
        monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP_START_MIB", str(start))
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2, every=0)
    return w2, seg


def _kw(st, bs, n=3):
    return dict(key_extra=(bs, "x"), staged=[torch.tensor([1, 2])], pinned=[st.stats, st.probs], mutable=[st.stats], zero_check=st.probs,
                variants=[(("v", i), _variant_body(st, i + 2)) for i in range(n)])


def test_every_sweep_asks_the_distributor_first_with_the_start_value_then_the_measured_one(monkeypatch):
    led = _FakeLedger()
    w2, seg = _scoped_setup(monkeypatch, led, start=64)
    reads = iter([(100 << 20, 5000 << 20), (112 << 20, 4990 << 20), (112 << 20, 4990 << 20), (130 << 20, 4975 << 20), (130 << 20, 4975 << 20), (131 << 20, 4974 << 20)])
    monkeypatch.setattr(sg, "_mem_snapshot", lambda: next(reads))
    st = _St()
    for bs in (1, 2, 3):
        w2._sweep_scoped(seg, _kw(st, bs))
    assert led.asks == [("selacc-sweep-graphs", 64.0), ("selacc-sweep-graphs", 12.0), ("selacc-sweep-graphs", 18.0)]   # start value, then the previous family's measured MiB
    assert led.max_open == 1 and led.open == 0                                    # the scope was open DURING the sweep and is closed after
    assert seg.family_counts() == {1: 3, 2: 3, 3: 3} and seg.sweep_refused == 0


def test_the_scope_is_open_while_the_sweep_allocates(monkeypatch):
    led = _FakeLedger()
    w2, seg = _scoped_setup(monkeypatch, led)
    st = _St()
    seen = []
    orig = seg.sweep
    seg.sweep = lambda **kw: (seen.append(led.open), orig(**kw))[1]
    w2._sweep_scoped(seg, _kw(st, 4))
    assert seen == [1]


def test_a_refused_scope_leaves_the_sweep_out_and_marks_the_family(monkeypatch, caplog):
    led = _FakeLedger(avail=10.0)                                                  # the card has 10 MiB, the start value asks 64
    w2, seg = _scoped_setup(monkeypatch, led, start=64)
    st = _St()
    kw = _kw(st, 5)
    with caplog.at_level(logging.WARNING):
        w2._sweep_scoped(seg, kw)
    assert seg.family_counts() == {} and seg.counts["warmup"] == 0 and st.calls == []     # nothing captured, no body ran
    assert seg.sweep_refused == 1 and seg.sweep_done((5, "x"), kw["staged"], kw["pinned"]) is True    # handled: no retry every round
    assert any("SWEEP REFUSED bs=5 by the distributor" in m and "the variant phases run" in m for m in caplog.messages)
    assert seg.sweep_mib == 0.0                                                    # no measured booking for a refused sweep


def test_an_unreadable_card_is_refused_too(monkeypatch):
    w2, seg = _scoped_setup(monkeypatch, _FakeLedger(unreadable=True))
    st = _St()
    w2._sweep_scoped(seg, _kw(st, 2))
    assert seg.sweep_refused == 1 and seg.family_counts() == {}


def test_without_an_armed_ledger_the_sweep_runs_as_before(monkeypatch):
    w2, seg = _scoped_setup(monkeypatch, None)
    st = _St()
    w2._sweep_scoped(seg, _kw(st, 2))
    assert seg.family_counts() == {2: 3} and seg.sweep_refused == 0


def test_a_refused_family_gets_its_variant_phases_from_the_seg_gate():
    st = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 9}, "selacc_expected": 12, "selacc_sweep_refused": 2,
          "selacc_variants": {**{b: 12 for b in LAD16}, 12: 0, 16: 0}}
    hooks, sched = _armed_machine(status=st)
    assert _drive(hooks, sched)
    names = [r[0].rsplit("-", 2)[0][len(rec.REC_PREFIX):] for r in hooks.fed]
    assert "vartopp-bs12" in names and "vartopp-bs16" in names and "vartopp-bs10" not in names


def test_the_estimate_is_the_previous_measured_family_never_below_the_floor():
    seg = sg.SegmentGraph("selacc", switch_env="X", graph_cls=_CpuGraph, require_cuda=False)
    assert seg.sweep_estimate_mib(64.0) == 64.0
    seg.last_family_mib = 3.0
    assert seg.sweep_estimate_mib(64.0) == 8.0
    seg.last_family_mib = 21.5
    assert seg.sweep_estimate_mib(64.0) == 21.5


def test_families_are_measured_from_the_entries_and_named_in_the_status_and_keys_line(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2, every=0)
    st = _St()
    for tag in ("a", "b", "c"):                                 # three families of ONE batch size (a verify_lens shape / a pinned pointer differs)
        seg.sweep(key_extra=(6, tag), staged=[torch.tensor([1, 2])], pinned=[st.stats, st.probs], mutable=[st.stats], zero_check=st.probs, variants=[(("v", 0), _variant_body(st, 2))])
    seg.sweep(key_extra=(7, "a"), staged=[torch.tensor([1, 2])], pinned=[st.stats, st.probs], mutable=[st.stats], zero_check=st.probs, variants=[(("v", 0), _variant_body(st, 2))])
    assert seg.family_stats() == (4, 3)
    worker = SimpleNamespace()
    worker.__dict__["_selacc_seg"] = seg
    pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    s2 = cw.status(worker)
    assert (s2["selacc_families"], s2["selacc_families_max_per_bs"], s2["selacc_sweep_refused"]) == (4, 3, 0)
    stt = {"tail": {}, "prep": {}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 7}, "selacc_variants": {b: 12 for b in LAD16}, "selacc_expected": 12,
           "selacc_families": 33, "selacc_families_max_per_bs": 3, "selacc_sweep_refused": 1}
    hooks, sched = _armed_machine(status=stt)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        assert _drive(hooks, sched)
    line = next(m for m in caplog.messages if "FORMHP-CXXREC KEYS DONE" in m)
    assert "families=33 max_per_bs=3 FAMILIES_ABOVE_THE_CAP_ASSUMPTION_OF_2 sweep_refused=1" in line
    assert "seat_ladder(32) = the 15 rungs tools/profiles/profconv/nf-nvfp4-b.env:166/171/215" in line


# ---------------------------------------------------------------------------------------------------------- 10: CX3B5 -- the sweep's measured memory is torch's, the estimate a formula
def _kw_real(st, bs, n=2):
    kw = _kw(st, bs, n)
    kw["key_extra"] = (bs, 8, 248320, False, False)
    return kw


def test_the_bs16f_numbers_torch_360_driver_3128_book_only_the_torch_growth(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2, every=0)
    reads = iter([(50000 << 20, 5000 << 20), (50360 << 20, 1872 << 20)])        # Torch +360 MiB, driver free -3128 MiB (a foreign 4763 MiB mapping in the window)
    monkeypatch.setattr(sg, "_mem_snapshot", lambda: next(reads))
    st = _St()
    with caplog.at_level(logging.INFO):
        seg.sweep(**_kw_real(st, 16))
    assert seg.sweep_mib == 360.0 and seg.last_family_mib == 360.0                  # NOT max(torch, driver) = 3128
    assert any("reserved_mib=+360.0 (torch +360.0; driver +3128.0 is process-wide, information only) sweep_total_mib=360.0" in m for m in caplog.messages)


def test_the_estimate_is_the_parity_copies_formula_scaled_by_the_previous_measured_ratio(monkeypatch):
    led = _FakeLedger()
    w2, seg = _scoped_setup(monkeypatch, led, start=64)
    reads = iter([(0, 9000 << 20), (727 << 20, 9000 << 20), (727 << 20, 9000 << 20), (727 << 20, 9000 << 20), (727 << 20, 9000 << 20), (800 << 20, 9000 << 20)])
    monkeypatch.setattr(sg, "_mem_snapshot", lambda: next(reads))
    st = _St()
    w2._sweep_scoped(seg, _kw_real(st, 16))        # formula 3 x 16 x 8 x 248320 x 4 B = 363.75 MiB; measured torch +727 -> ratio 727 / 363.75 (about 2)
    w2._sweep_scoped(seg, _kw_real(st, 12))        # formula 272.8 x the ratio; this family measures +0 (the shared pool had room): the ratio stays
    w2._sweep_scoped(seg, _kw_real(st, 8))         # formula 181.9 x the same ratio
    r1 = 727.0 / 363.75
    assert [a[1] for a in led.asks] == pytest.approx([363.75, 272.8125 * r1, 181.875 * r1], rel=1e-6)


def test_the_formula_matches_the_logged_121_2_mib_copies():
    assert 3 * 16 * 8 * 248320 * 4 / (1 << 20) == pytest.approx(363.75) and 16 * 8 * 248320 * 4 / (1 << 20) == pytest.approx(121.25, abs=0.01)   # "booked 3 copies (121.2 MiB each)" at 128 rows


# ---------------------------------------------------------------------------------------------------------- 11: CX4B5 -- the bs32 way: ladder named, seat-scaling phases projected
def test_project_s_scales_the_seat_growing_phases_and_keeps_the_fixed_ones():
    base = cw.project_s([(2, 10.0), (4, 20.0)], 30.0, (1, 2))
    assert cw.project_s([(2, 10.0), (4, 20.0)], 30.0, (1, 2), 60.0, 2.0) == pytest.approx(base + 120.0)
    assert cw.project_s([(2, 10.0), (4, 20.0)], 30.0, (1, 2), 60.0, 1.0) == pytest.approx(base + 60.0)


def test_the_keys_line_projects_growbs_and_prime_with_the_seat_ratio_and_flags_over_the_bound(caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC_BUDGET_S", "5")
    st = {"tail": {f"bs{b}/track=True/interval=256": "armed" for b in LAD16}, "prep": {f"bs{b}/block8/x": "pass" for b in LAD16}, "chain": "armed", "roundpad": {"on": True, "off": "", "rounds": 7},
          "selacc_variants": {b: 12 for b in LAD16}, "selacc_expected": 12}
    hooks, sched = _armed_machine(status=st)
    seen = {}
    real = cw.project_s
    monkeypatch.setattr(cw, "project_s", lambda pts, fixed, rungs, scaling=0.0, scale=1.0: (seen.update(scale=scale, scaling=scaling), 999.0)[1])
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        assert _drive(hooks, sched)
    line = next(m for m in caplog.messages if "FORMHP-CXXREC KEYS DONE" in m)
    assert "seat_scaling_s=" in line and "proj_s32=999[OVER 5 s bound]" in line
    assert seen["scale"] == pytest.approx(32.0 / 16)                                # measured seats 16 -> target 32
    monkeypatch.setattr(cw, "project_s", lambda *a, **k: 2.0)
    caplog.clear()
    rec.reset_for_tests()
    hooks, sched = _armed_machine(status=st)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        assert _drive(hooks, sched)
    assert "proj_s32=2[within]" in next(m for m in caplog.messages if "FORMHP-CXXREC KEYS DONE" in m)
    del real


def test_a_start_without_the_ladder_above_8_seats_is_named(caplog):
    hooks, sched = _armed_machine(max_bs=16, ladder=None)
    with caplog.at_level(logging.INFO, logger=rec.logger.name):
        for _ in range(3):
            rec.step(sched, hooks)
    assert any("LADDER none at 16 seats" in m and "every bs 1..16 is recorded" in m for m in caplog.messages)
    assert any("FORMHP-CXXREC ON:" in m and "rungs=1,2,3" in m for m in caplog.messages)


def test_the_32_seat_start_gets_the_15_rung_ladder_through_the_profile_function():
    """tools/profiles/profconv/nf-nvfp4-b.env:148-158 loads formhp_rows.py by path and prints seat_ladder(32); the same list is what ladder_for reads back from the launch's server args."""
    from flliper.srt import formhp_rows as fr

    printed = tuple(fr.seat_ladder(32))
    assert printed == tuple(LAD32) and len(printed) == 15
    assert cw.ladder_for(sa(32, list(printed)), 32) == printed        # the round trip: profile -> --cuda-graph-bs-decode -> ladder_for -> 15 rungs
    assert cw.ladder_for(sa(32, list(range(1, 33))), 32) is None      # the dense fallback ladder (profile WARN path, nf-nvfp4-b.env:172-175) = no rungs, named at the start
