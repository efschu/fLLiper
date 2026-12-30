# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbalpush-1028: FORMHP-PFBAL's host side on the PUSH transport (to_host_path=push_bar1_write).

With push the exchange's ``pull`` is False, every prefill chunk goes through the serial collect, and ``last_collect`` stayed
None there (it was set by the arrival-order pulled collect only). The worker's window then reported ``peer_wait_ms=None``,
PFBAL counted ``host_side=... ready:0/48`` in every round and booked the host's lateness as the 3080s' round trip -- the
formb83 feedback (module doc of formhp_pfbal): fixed 3080 cost 1600-1900 ms a chunk, their cold share ~1 %, 77-84 % prefill wait.

Pinned here (CPU only, one file, plain pytest, never -n), on the in-process fabric (FabricTransport: no pull, the push shape):

  * the serial collect of a prefill chunk sets ``last_collect = (sum of seat spins, sum of the work after each flag)``;
    a 3080 that is late by ~30 ms shows in the spin, not in the read; both in before the host looked -> spin ~0;
  * a decode window stays unmeasured (None) -- the decode hot path is unchanged;
  * the worker's aggregation (formhp_worker_forward, HOST-SIDE block) fed into ``PfBal.window`` / ``end_round`` counts the
    windows as ready (``ready:N/N``) and rt is bounded, not sampled from the host's own lateness;
  * mutant: the same collect with the ``last_collect`` assignment removed -> ready:0, the checks above go red.
"""

from __future__ import annotations

import inspect
import os
import sys
import textwrap
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_transport_select_wp11c as sel  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

H = sel.H
LAYER = 2


def _push_three(warm: bool = True):
    """Host + two 3080s on the in-process fabric, NO pull: the serial collect the push transport takes."""
    geo = sel.geometry()
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}
    assert not any(ex.pull for ex in exs.values())  # the push shape: self.pull False
    if warm:
        # the first collect loads the C++ spin (formhp_pfcpp.wait_u32) inside its spin: 1-6 ms once per process, measured;
        # steady state 0.02 ms spin / 0.05 ms read a chunk. A boot's first prefill window pays it once, not every window.
        _collect_window(exs, geo, 16)
    return geo, exs


def _collect_window(exs, geo, rows, *, late_s=0.0):
    """One window chunk by chunk, as the worker drives it; returns the per-chunk ``last_collect`` values and the sum.
    ``late_s`` > 0: peer 2's partial of every chunk only goes out after the host spun that long."""
    host = exs[0]
    # every window its own round (fresh flag uses): a repeated (round, layer) finds the previous window's flags already in
    rnd = getattr(host, "_t_round", -1) + 1
    host._t_round = rnd
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    total = torch.zeros(rows, H)
    lcs = []
    for k in range(plan.n_chunks):
        _s, c = host._slice_of(plan, k)
        exs[1].send_partial(torch.ones(c, H), rnd, LAYER, k, plan.n_chunks)
        if late_s > 0.0:
            t_start = time.perf_counter()
            sent = {}

            def idle(k=k, c=c, t_start=t_start, sent=sent):
                if not sent and time.perf_counter() - t_start > late_s:
                    sent["x"] = True
                    exs[2].send_partial(torch.ones(c, H), rnd, LAYER, k, plan.n_chunks)

            host.idle = idle
        else:
            exs[2].send_partial(torch.ones(c, H), rnd, LAYER, k, plan.n_chunks)
            host.idle = None
        host.collect_chunk(rnd, LAYER, k, plan, total, deadline_s=5.0)
        lcs.append(host.last_collect)
    host.idle = None
    assert torch.equal(total, torch.full((rows, H), 2.0))  # both partials summed: the measurement changed no data
    return lcs, plan


def _aggregate(lcs):
    """formhp_worker_forward HOST-SIDE block: sum over the window's chunks; one unmeasured chunk = the window unmeasured."""
    pw = rd = 0.0
    for lc in lcs:
        if lc is None:
            return None, None
        pw += float(lc[0])
        rd += float(lc[1])
    return pw, rd


def _pfbal_ready_line(lcs_per_window, T):
    out = []
    bal = PB.PfBal(cuda=False, emit=out.append, rt_on=True, copy_mode="stall", dense_overlap=0.0, hostside=True)
    bal.est.lat_ms = 21.18
    for layer, lcs in enumerate(lcs_per_window):
        pw, rd = _aggregate(lcs)
        # own 8.7, late 21.4, pred 11.9 (formb83 shape): the window's late is the host's, never the 3080s'
        bal.window(layer, 0.0, 0.0087, 0.0301, [8.0, 11.9, 11.9], 0.0, None, peer_wait_ms=pw, pull_ms=rd, issue_ms=8.9,
                   host_n=46)
    tab = PC.RateModel().table()
    line = bal.end_round(round_no=1, tokens=T, wall_ms=100.0, mode="stream_all", split={"host": 10, "peer1": 5, "peer2": 5},
                         resident={"host": 52, "peer1": 163, "peer2": 163}, host_meas_ms=10.0, host_ingress_ms=10.0,
                         rates=tab, blob_bytes=1 << 20, peers_cold_room=0)
    return bal, line


# ---------------------------------------------------------------------------------------------------------------------
# the checks (shared with the mutant)
# ---------------------------------------------------------------------------------------------------------------------
def _check_push_collect_measures():
    geo, exs = _push_three()
    lcs, plan = _collect_window(exs, geo, 16)
    assert plan.n_chunks >= 2
    for lc in lcs:
        assert lc is not None, "push serial collect left last_collect None"
        spin, read = lc
        assert 0.0 <= spin < PB.LATE_EPS_MS and 0.0 <= read < 5000.0
    # a 3080 late by ~30 ms: in the spin, not in the read
    geo, exs = _push_three()
    lcs, _ = _collect_window(exs, geo, 16, late_s=0.03)
    for lc in lcs:
        assert lc is not None
        assert lc[0] >= 25.0 and 0.0 <= lc[1] < lc[0]


def _check_pfbal_counts_ready():
    geo, exs = _push_three()
    wins = [_collect_window(exs, geo, 16)[0] for _ in range(4)]
    bal, line = _pfbal_ready_line(wins, 16)
    assert ",ready:4/4 " in line, line
    assert bal.est.how == "bound" and bal.est.rt(16) == 0.0  # own < pred: the partials were in -> no round trip booked


def test_push_serial_collect_sets_last_collect():
    _check_push_collect_measures()


def test_push_pfbal_counts_ready_windows_and_bounds_rt():
    _check_pfbal_counts_ready()


def test_decode_window_stays_unmeasured():
    geo, exs = _push_three(warm=False)
    rows = geo.max_decode_rows
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    assert plan.n_chunks == 1 and not geo.is_prefill_window(rows, plan.n_chunks)
    for r in (1, 2):
        exs[r].send_partial(torch.ones(rows, H), 0, LAYER, 0, plan.n_chunks)
    exs[0].collect_chunk(0, LAYER, 0, plan, torch.zeros(rows, H), deadline_s=5.0)
    assert exs[0].last_collect is None


# ---------------------------------------------------------------------------------------------------------------------
# mutant: the assignment removed -> the checks go red
# ---------------------------------------------------------------------------------------------------------------------
def _mutant_of(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    needle = "self.last_collect = (lc_spin, lc_read)"
    assert src.count(needle) == 1
    src = src.replace(needle, "pass")
    ns = {}
    exec(compile(src, FX.__file__, "exec"), FX.__dict__.copy(), ns)
    return ns[fn.__name__]


def _mutate_both(monkeypatch):
    # formhp-pfcollect-1107: a prefill chunk of the push shape now goes through the ready-order collect; the serial loop is its A/B
    # (FLLIPER_FORMHP_COLLECT_READY=0) and the decode window's path -- the assignment is removed from both
    monkeypatch.setattr(FormhpExchangeV2, "collect_chunk", _mutant_of(FormhpExchangeV2.collect_chunk))
    monkeypatch.setattr(FormhpExchangeV2, "_collect_chunk_ready", _mutant_of(FormhpExchangeV2._collect_chunk_ready))


def test_mutant_last_collect_stays_none_is_red(monkeypatch):
    _mutate_both(monkeypatch)
    with pytest.raises(AssertionError, match="last_collect None"):
        _check_push_collect_measures()
    with pytest.raises(AssertionError, match="ready:0/4"):
        _check_pfbal_counts_ready()


def test_serial_ab_collect_sets_last_collect_too(monkeypatch):
    """formhp-pfcollect-1107: FLLIPER_FORMHP_COLLECT_READY=0 = the serial seat-order loop, still measured the same way."""
    monkeypatch.setattr(FormhpExchangeV2, "_collect_chunk_ready", None)  # the serial path must not reach the ready order
    orig = FormhpExchangeV2.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.collect_ready = False

    monkeypatch.setattr(FormhpExchangeV2, "__init__", init)
    _check_push_collect_measures()
    _check_pfbal_counts_ready()
