# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §22 (230di restart 01:02-01:08, 11e36ac59): every bs1..5 SAMPLING request ran with accept_length exactly 1.00
(CXXWARM variant phases bs1..5 all 1.00, the bs1 probe 2047 rounds at 1.00, ~58 instead of ~128 tok/s; greedy 1.8-2.1, bs6 normal).
Cause: the RUN armed the adaptive-K widths of the last PYTHON round and kept them for every run that followed back to back (and a lead run
of another batch of the same bs); its rounds were never learned (no ``choose`` queued a window, ``observe_result`` found nothing). CXXWARM's
random-token prompts made the controller pick width 1 for 56 % of the windows (FORMHP-ADAPTIVE-K k_hist=1:0.56) -> width 1 frozen = no
draft is ever verified = exactly 1.00. With §18 (no more ``length`` Python rounds at request ends) the runs chain longer, so a lock lasts.

Fix: in the masked form the run's widths are the controller's FRESH choice at every run start (``run_widths``), every N-th start per bs
the full block (the controller's FULL_EVERY at run scale), and every consumed RUN round queues its window (``note_run_round``) so the
scheduler's ``on_verify_complete_cpu`` teaches the controller."""

from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

BLOCK = 8


def _rt(monkeypatch, bs=1):
    from flliper.srt.speculative import formhp_adaptive_k as ak
    from flliper.srt.speculative import formhp_adaptive_k_rt as akrt
    from flliper.srt.speculative import formhp_verify_rowmask as rowmask

    monkeypatch.setattr(akrt, "_rank_uniform", lambda: True)
    rt = akrt.AdaptiveKRuntime.__new__(akrt.AdaptiveKRuntime)
    rt.block = BLOCK
    rt.ctrl = ak.AdaptiveK(BLOCK, 10, 512)
    rt.arm = rowmask.RowMaskArm(BLOCK, masks=[torch.ones(48, dtype=torch.int8), torch.ones(48, dtype=torch.int8)])
    rt._masked_on = True
    rt.masked, rt.narrowed = False, False
    # the cost fit of bs (the window period at two widths, as CXXWARM's Python rounds measured it): ready
    for _ in range(40):
        rt.ctrl.observe_period(bs, bs * 1, 14.0)
        rt.ctrl.observe_period(bs, bs * 8, 22.0)
    return rt


def _learn_cold(rt, bs, n=60):
    """CXXWARM's random-token prompts on seats ``warm<i>``: no draft accepted -> the seats' models fall to width 1 (as the boot's
    k_hist=1:0.56 shows); the last Python round's widths are then [1] * bs."""
    keys = [f"warm{i}" for i in range(bs)]
    last = None
    for _ in range(n):
        last = rt.ctrl.choose(keys)
        rt.on_verify_complete_cpu([0] * bs)
    return list(last)


def _run_traffic(rt, batch, bs, runs, rounds=64, accept_all=True):
    """``runs`` back-to-back RUNs of real text (every verified draft is accepted): -> (widths per run, tokens per round per run)."""
    out = []
    for _ in range(runs):
        widths = rt.run_widths(batch, bs)
        keys = rt._run_keys
        toks = 0
        for _ in range(rounds):
            rt.note_run_round(keys, widths)
            correct = [w - 1 for w in widths] if accept_all else [0] * bs
            rt.on_verify_complete_cpu(correct)  # what the scheduler's result processor does for each RUN round
            toks += sum(c + 1 for c in correct)
        out.append((list(widths), toks / rounds / bs))
    return out


def test_a_cold_learned_controller_no_longer_locks_the_runs_at_width_one(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_AK_RUN_FULL_EVERY", raising=False)
    bs = 1
    rt = _rt(monkeypatch, bs)
    assert _learn_cold(rt, bs) == [1]  # precondition: the last Python round chose width 1 (k_hist=1:0.56 in the boot)
    # the hard case: the SAME seat continues (its own model says width 1), and the text is now easy (every verified draft accepted)
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="warm0")])
    res = _run_traffic(rt, batch, bs, runs=12)
    widths = [w[0] for w, _ in res]
    print("CXXRUN-S22 widths per run", widths, "tok/round", [round(t, 2) for _, t in res])
    assert BLOCK in widths[:4], widths  # a full-width run within the first 4 starts measures the masked positions
    assert all(w >= 4 for w in widths[4:]), widths  # ... and the controller, taught by the run's rounds, widens
    assert sum(t for _, t in res[4:]) / len(res[4:]) > 4.0  # tokens per round: no more 1.00


def test_the_old_frozen_widths_stay_at_one(monkeypatch):
    """The 230di behaviour as a reference: the last Python round's widths frozen for back-to-back runs, nothing learned."""
    bs = 1
    rt = _rt(monkeypatch, bs)
    frozen = _learn_cold(rt, bs)
    rt.ctrl.pending.clear()
    toks = []
    for _ in range(12):
        for _ in range(64):
            rt.on_verify_complete_cpu([frozen[0] - 1])  # no window queued: observe_result finds nothing
        toks.append(frozen[0])
    assert frozen == [1] and set(toks) == {1}


def test_runs_feed_every_consumed_round_and_keep_the_queue_bounded(monkeypatch):
    bs = 2
    rt = _rt(monkeypatch, bs)
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="a"), types.SimpleNamespace(rid="b")])
    widths = rt.run_widths(batch, bs)
    assert rt._run_keys == ["a", "b"] and len(widths) == 2 and not rt.ctrl.pending  # the start's own choice is not a window
    before = rt.ctrl.glob.copy(ema=0.1).p if hasattr(rt.ctrl.glob, "copy") else None
    for _ in range(20):
        rt.note_run_round(rt._run_keys, widths)
    assert len(rt.ctrl.pending) == 8  # bounded like choose's queue
    rt.ctrl.pending.clear()
    rt.note_run_round(rt._run_keys, [BLOCK, BLOCK])
    rt.on_verify_complete_cpu([7, 7])
    assert not rt.ctrl.pending and rt.ctrl._st["real_seats"] >= 2
    assert before is not None


def test_a_new_request_after_cold_seats_starts_wide(monkeypatch):
    """The probe's new request (a new rid: its seat model starts from the global one) is not bound to the warm seats' width 1."""
    bs = 1
    rt = _rt(monkeypatch, bs)
    assert _learn_cold(rt, bs) == [1]
    w = rt.run_widths(types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="probe-bs1")]), bs)
    assert w[0] >= 4, w


def test_full_every_and_controller_off(monkeypatch):
    bs = 1
    rt = _rt(monkeypatch, bs)
    _learn_cold(rt, bs)
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="warm0")])
    monkeypatch.setenv("FLLIPER_FORMHP_AK_RUN_FULL_EVERY", "2")
    ws = [rt.run_widths(batch, bs)[0] for _ in range(4)]
    assert ws[1] == BLOCK and ws[3] == BLOCK, ws
    rt.ctrl.enabled = False
    assert rt.run_widths(batch, bs) == [BLOCK]


def test_the_run_offer_takes_fresh_widths_in_the_masked_form():
    from flliper.srt.speculative import formhp_df_run as dfr

    calls = []
    rt = types.SimpleNamespace(_masked_on=True, arm=types.SimpleNamespace(masks=[torch.ones(16, dtype=torch.int8)], rows=16),
                               run_widths=lambda batch, bs: (calls.append(bs), [BLOCK] * bs)[1])
    st = dfr.DfRun.__new__(dfr.DfRun)
    st.w = types.SimpleNamespace(_cxxrun_ak=[1, 1])  # the stale frozen widths of the last Python round
    st.ak_fn = lambda: rt
    ops, keep, got = st._ak_ops(2, BLOCK, types.SimpleNamespace(reqs=[1, 2]))
    assert calls == [2] and ops == [] and keep == [[BLOCK, BLOCK]] and got is rt  # fresh full widths: nothing to arm
    rt._masked_on = False  # the per-round form: narrow and wide are different keys -> the frozen widths as before
    ops, keep, got = st._ak_ops(2, BLOCK, types.SimpleNamespace(reqs=[1, 2]))
    assert calls == [2] and keep[-1] == [1, 1]


def test_every_consumed_run_round_teaches_the_controller():
    import test_formhp_cxxrun_s2b2_1105 as w2

    from flliper.srt.speculative import formhp_round_loop as rl

    seen = {"starts": 0, "rounds": 0}

    class Rt:
        _masked_on = True

        def __init__(self, arm):
            self.arm = arm
            self.narrowed = False
            self._run_keys = None

        def run_widths(self, batch, bs):
            seen["starts"] += 1
            self._run_keys = [r.rid for r in batch.reqs]
            return list(w2.W_NARROW)  # the narrow world's reference widths (the streams stay comparable)

        def note_run_round(self, keys, widths):
            assert list(widths) == list(w2.W_NARROW) and keys == self._run_keys
            seen["rounds"] += 1

    mp = pytest.MonkeyPatch()
    real_init = w2.World.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        self.ak_rt = Rt(self.ak_rt.arm)

    mp.setattr(w2.World, "__init__", init)
    try:
        s, w = w2._loop(rl.lib(), mp, max_tokens=120, narrow=True)
        w2._check_streams(w)
        run_rounds = sum(int(e.rounds) for e in w.runs)
        print("CXXRUN-S22 starts", seen["starts"], "noted", seen["rounds"], "run rounds", run_rounds)
        assert seen["starts"] >= len(w.runs) >= 1
        assert seen["rounds"] == run_rounds  # one window per consumed RUN round
    finally:
        mp.undo()
