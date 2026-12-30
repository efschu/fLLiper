# SPDX-License-Identifier: Apache-2.0
"""§90 FORMHP-PEEREARLY (L4 / FORMHP-RTSPLIT 230ej: a 3080's "launch" of 4.5-5 ms a prefill window = its cold copy -> convert -> gemm chain, started only at the request):
the peer stages its cold share from the host's owners STAMP.

Pinned here (CPU only, a fake cold executor, plain pytest, never -n):

  * stamp there -> `stage_copy` + `stage_finish` once, the window's `take` returns that converted share (and `stage_finish` is not called again by the window);
  * the stamp comes late (polled) -> the same, `poll_ms` / `lead_ms` measured; no stamp inside the budget -> `timeout` and a back-off of BACKOFF_ROUNDS rounds (the old order);
  * rows that are not the window's owners -> `stale`, dropped (the old order runs); a card with no row -> `empty`; ring too small -> `ring`; an injected stager / CPU card -> skip;
    a failing copy -> `error`, never an exception into the window;
  * `_early_ready` (danger direction: a poll for a window that may never be stamped): never the round's first window, never after a decode window, never in another round, never with
    the share inactive, never with the knob off; mutant: no guard -> red;
  * the effect line (`FORMHP-PEEREARLY`), the ON line, FEATURE-EFFECT pf-peer-early (lead_ms, target >= 2.5); mutant: no early stage -> the check turns red; hook sites in the peer loop.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_peer_early as PE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

L, R = 6, 8


class Share:
    def __init__(self):
        self.L = L
        self.active = True
        self.owners = np.zeros((L, R + 1), dtype=np.int64)

    def header_mismatch(self):
        return ""

    def stamp(self, layer, seq, rows_by_card):
        self.owners[layer, 1:] = -1
        for c, rows in rows_by_card.items():
            for r in rows:
                self.owners[layer, 1 + r] = c
        self.owners[layer, 0] = seq + 1


class Cold:
    def __init__(self, card=1):
        self.share = Share()
        self.card = card
        self.cuda = True
        self.stager = None
        self.ring_max = 4
        self._next = None
        self.log = []
        self.fail_copy = False

    def stage_copy(self, layer, rows):
        if self.fail_copy:
            raise RuntimeError("copy broke")
        self.log.append(("copy", layer, tuple(rows)))
        return ("cuda", layer, tuple(rows))

    def stage_finish(self, pend):
        self.log.append(("finish", pend[1], pend[2]))
        return ("STAGED", pend[1], pend[2])


class Clk:
    def __init__(self):
        self.t = 0.0
        self.hooks = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += 0.001
        for h in list(self.hooks):
            h(self.t)


def _st(clk=None, **kw):
    clk = clk or Clk()
    out = []
    st = PE.EarlyStager(rank=1, card=1, budget_s=kw.pop("budget_s", 0.05), clock=clk, sleep=clk.sleep, emit=out.append, log_every_s=kw.pop("log_every_s", 1e9), fe_on=False)
    st.out, st.clk = out, clk
    return st


def test_stamp_present_stages_once_and_the_window_takes_it():
    c = Cold()
    c.share.stamp(2, 100, {1: [3, 5], 2: [4]})
    st = _st()
    assert st.prestage(c, 2, 100, L, 7) == "staged"
    assert c.log == [("copy", 2, (3, 5))]                  # 90-1: the COPY only -- stage_finish (wait_event + convert on the compute stream) stays after the resident experts
    got = st.take(2, 100, [3, 5])
    assert got == ("cuda", 2, (3, 5)) and st.n["taken"] == 1      # the pending copy, as take_prefetched
    assert st.take(2, 100, [3, 5]) is None            # used once


def _finish_calls(st_cls, monkeypatch=None):
    c = Cold()
    c.share.stamp(2, 100, {1: [3]})
    st = _st()
    st.prestage(c, 2, 100, L, 1)
    return sum(1 for e in c.log if e[0] == "finish")


def test_prestage_never_converts_ahead_of_the_resident_experts():
    assert _finish_calls(PE.EarlyStager) == 0


def test_mutant_prestage_with_stage_finish_is_red(monkeypatch):
    """90-1: copy + convert from the stamp hangs a wait_event behind the compute stream's queue -- the window's resident experts would wait for the copy."""
    real = PE.EarlyStager._prestage

    def with_finish(self, cold, layer, seq, layers):
        out = real(self, cold, layer, seq, layers)
        if out == "staged":
            cold.stage_finish(self._pre[3])
        return out

    monkeypatch.setattr(PE.EarlyStager, "_prestage", with_finish)
    assert _finish_calls(PE.EarlyStager) == 1          # the check above would be red for it


def test_a_failing_copy_reports_a_caught_oom_and_leaves_no_pending(monkeypatch):
    from flliper.srt import formhp_vram_ledger as fvl

    seen = []
    monkeypatch.setattr(fvl, "oom_caught", lambda what, exc: seen.append(what))
    c = Cold()
    c.fail_copy = True
    c.share.stamp(3, 7, {1: [0]})
    st = _st()
    assert st.prestage(c, 3, 7, L, 1) == "error" and st._pre is None
    assert seen and "FORMHP-PEEREARLY" in seen[0]


def test_round_end_and_window_end_leave_no_early_copy_and_feed_the_fe(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    c = Cold()
    c.share.stamp(2, 100, {1: [3]})
    clk = Clk()
    st = PE.EarlyStager(rank=1, card=1, budget_s=0.05, clock=clk, sleep=clk.sleep, emit=lambda m: None, log_every_s=1e9, fe_on=True)
    st.prestage(c, 2, 100, L, 1)
    st.drop_pre()
    assert st._pre is None and st.take(2, 100, [3]) is None and st.n["stale"] == 1
    st.prestage(c, 2, 100, L, 1)
    st.note_round("FORMHP-PREFILLBW rank=1 wait_copy_ms=12.5 resident_ms=70.0")      # a round that staged early
    st.note_round("FORMHP-PREFILLBW rank=1 wait_copy_ms=60.0 resident_ms=70.0")      # one that did not (back-off / timeout)
    assert st._pre is None and st.wait_early == [12.5] and st.wait_late == [60.0] and st.resident == [70.0, 70.0]
    f = fe._FEATURES[PE.FE_NAME]
    with fe._LOCK:
        fe._merge_locked()
    assert f.samples["wait_copy_early"] == [12.5] and f.samples["wait_copy_late"] == [60.0]
    # 90-1 in the verdict: early rounds that stall the compute stream MORE than the old order are HARM
    f.samples["metric"] = [4.0]
    f.seen["metric"] = 1
    f.samples["wait_copy_early"] = [80.0]
    assert PE._fe_verdict(f, 60.0)[0] == "HARM"
    f.samples["wait_copy_early"] = [12.5]
    assert PE._fe_verdict(f, 60.0)[0] == "OK"
    fe.reset_for_tests()


def test_late_stamp_is_polled_and_the_lead_is_measured():
    c = Cold()
    clk = Clk()
    st = _st(clk)
    clk.hooks.append(lambda t: c.share.stamp(1, 50, {1: [0]}) if t >= 0.003 else None)
    assert st.prestage(c, 1, 50, L, 3) == "staged"
    assert 2.5 <= st.poll_ms[-1] <= 3.5
    clk.t += 0.004                                      # the request lands 4 ms after the copy was issued
    st.note_request()
    assert st.lead_ms[-1] == pytest.approx(4.0)


def test_no_stamp_times_out_and_backs_off():
    c = Cold()
    st = _st(budget_s=0.01)
    assert st.prestage(c, 1, 9, L, 10) == "timeout"
    assert c.log == []
    for r in (11, 12, 13):
        assert st.prestage(c, 1, 9, L, r) == "backoff"
    assert st.prestage(c, 1, 9, L, 10 + PE.BACKOFF_ROUNDS) == "timeout"      # polling resumes after the back-off
    assert st.n["timeout"] == 2 and st.n["backoff"] == 3


def test_other_rows_are_stale_and_the_old_order_runs():
    c = Cold()
    c.share.stamp(2, 100, {1: [3]})
    st = _st()
    st.prestage(c, 2, 100, L, 1)
    assert st.take(2, 100, [3, 4]) is None and st.n["stale"] == 1       # the window's owners differ: dropped
    st.prestage(c, 2, 100, L, 1)
    assert st.take(2, 101, [3]) is None and st.n["stale"] == 2          # another seq


def test_card_without_a_row_ring_injected_and_cpu_and_error():
    c = Cold()
    c.share.stamp(1, 5, {2: [0, 1]})
    st = _st()
    assert st.prestage(c, 1, 5, L, 1) == "empty" and st.take(1, 5, []) is None and st.n["stale"] == 0
    c.share.stamp(2, 6, {1: [0, 1, 2, 3, 4]})
    assert st.prestage(c, 2, 6, L, 1) == "ring"
    c.share.stamp(3, 7, {1: [0]})
    c.stager = object()
    assert st.prestage(c, 3, 7, L, 1) == "skip"
    c.stager = None
    c.cuda = False
    assert st.prestage(c, 3, 7, L, 1) == "skip"
    c.cuda = True
    c.fail_copy = True
    assert st.prestage(c, 3, 7, L, 1) == "error" and st.take(3, 7, [0]) is None
    c.fail_copy = False
    c._next = (4, 8, (0,), "pending")                                   # the host pre-assigned: prefetch_next already queued it
    c.share.stamp(4, 8, {1: [0]})
    assert st.prestage(c, 4, 8, L, 1) == "skip"


def test_the_lines_and_fe(caplog):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    c = Cold()
    clk = Clk()
    st = PE.EarlyStager(rank=2, card=2, budget_s=0.05, clock=clk, sleep=clk.sleep, emit=lambda m: lines.append(m), log_every_s=0.0, fe_on=True)
    lines = []
    c.card = 2
    c.share.stamp(1, 1, {2: [1]})
    with caplog.at_level(logging.INFO):
        st.prestage(c, 1, 1, L, 2)
        clk.t += 0.003
        st.note_request()
        st._maybe_emit()
    assert any("FORMHP-PEEREARLY ON=1" in m for m in caplog.messages)
    assert "wait_copy_ms(round)=early:" in st.last_line
    assert lines and lines[-1].startswith("FORMHP-PEEREARLY rank=2 card=2 windows=1 staged=1") and "lead_ms=p50:3.00" in lines[-1]
    f = fe._FEATURES.get(PE.FE_NAME)
    assert f is not None
    with fe._LOCK:
        fe._merge_locked()
    assert f.samples["metric"] == [pytest.approx(3.0)]
    assert PE._fe_verdict(f, 60.0)[0] == "OK"
    fe.reset_for_tests()


# ---- the runtime's gate and the sites ---------------------------------------------------------------------------------------------------
def _runtime():
    from flliper.srt.formhp_worker_forward import FormhpPeerRuntime

    rt = types.SimpleNamespace(rank=1)
    rt._early_ready = types.MethodType(FormhpPeerRuntime._early_ready, rt)
    return rt


def _gate_results(rt):
    c = Cold()
    out = {}
    rt._early_prev = (5, 2)
    out["prefill_prev"] = rt._early_ready(c, 5, 3)
    out["first_window"] = rt._early_ready(c, 5, 0)
    rt._early_prev = None
    out["after_decode_window"] = rt._early_ready(c, 5, 3)
    rt._early_prev = (4, 2)
    out["other_round"] = rt._early_ready(c, 5, 3)
    rt._early_prev = (5, 2)
    c.share.active = False
    out["inactive"] = rt._early_ready(c, 5, 3)
    return out


def test_the_gate_polls_only_where_a_stamp_must_come():
    r = _gate_results(_runtime())
    assert r == {"prefill_prev": True, "first_window": False, "after_decode_window": False, "other_round": False, "inactive": False}


def test_mutant_no_guard_is_red():
    rt = _runtime()
    rt._early_ready = lambda cold, round_no, layer: True               # the mutant polls for every window
    r = _gate_results(rt)
    assert r != {"prefill_prev": True, "first_window": False, "after_decode_window": False, "other_round": False, "inactive": False}


def test_knob_off_stages_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_EARLY", "0")
    rt = _runtime()
    assert _gate_results(rt)["prefill_prev"] is False
    assert PE.from_env() is None


def _works():
    c = Cold()
    c.share.stamp(2, 100, {1: [3]})
    st = _st()
    st.prestage(c, 2, 100, L, 1)
    return st.take(2, 100, [3]) is not None


def test_mutant_no_early_stage_is_red(monkeypatch):
    assert _works()
    monkeypatch.setattr(PE.EarlyStager, "prestage", lambda self, *a, **k: "skip")
    assert not _works()


WF = os.path.join(os.path.dirname(PE.__file__), "formhp_worker_forward.py")
SITES = ("self._early.prestage(cold, layer, seq, g.layers_per_round, round_no)", "if k == 0 and cold is not None and self._early_ready(cold, round_no, layer):",
         "self._early.note_request()", "pre = early.take(layer, seq, mine) if early is not None else None", "return pre, True",
         "self._early.drop_pre()", "self._early.note_round(str(getattr(getattr(cold, \"clock\", None), \"last_bw_line\", \"\") or \"\"))",
         "self._early_prev = (round_no, layer) if (g.is_prefill_window(rows, n_chunks)) else None")


def test_stage_finish_stays_after_the_resident_experts_in_the_peer_window():
    src = open(WF).read()
    i = src.index("partial = self.experts(layer, h, slots, weights)")
    j = src.index("staged = cold.stage_finish(pend)")
    assert i < j and "pend[0] == \"staged\"" not in src


def test_hook_sites_and_a_removed_one_is_named():
    src = open(WF).read()
    assert [s for s in SITES if s not in src] == []
    for s in SITES:
        assert [t for t in SITES if t not in src.replace(s, "# gone")] == [s]


def test_module_has_no_device_sync_section_3c():
    code = "\n".join(l for l in open(PE.__file__).read().splitlines() if not l.lstrip().startswith("#")).split('"""', 2)[-1]
    for bad in ("synchronize", ".item(", ".cpu(", "empty_cache"):
        assert bad not in code, bad
