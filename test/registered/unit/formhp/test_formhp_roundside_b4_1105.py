# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B4-1105 (CPU only): the room RAM copy's band scan + row plan as a side job.

Inventory since 2eab684f82: ``room_copy_tick -> RoomRamCopy.pump`` ran ``_scan`` (48 layers, numpy + Python over the band) and ``_start``
(free-row plan) every SCAN_S on the round path; only the adoption was a side job (B2).

Pinned:
  (1) the side scan (boundary snapshot -> ``scan_compute`` on the side thread -> ``scan_apply`` at the next boundary) starts the SAME job as
      the round-path scan: band, keep set, coverage, items (expert -> row), reserved rows, claims dropped -- bit-identical decisions;
  (2) a result whose signature moved (a commit, k, stage, room) is discarded and re-offered; a planned row that became busy meanwhile is
      dropped (never a row written twice);
  (3) mutant "scan back in the round path" -> red; the boundary's apply makes no device call; switch off = the round path.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_roomcopy_1030 as rct  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_copy as rcm  # noqa: E402
from flliper.srt import formhp_side_elastic as se  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", raising=False)
    monkeypatch.setenv(rcm.LANES_ENV, "1")
    rcm.reset_rate()
    sm._reset_for_tests()
    se._reset_for_tests()
    yield
    sm._reset_for_tests()
    se._reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


def _hold_job(w):
    w.rc._finish_job = lambda job: job.__setitem__("ms", 1.0)      # the job stays unfinished (no adoption) -- the plan is what we compare


def _worker(ex):
    w = sm.LocalSideWorker()
    w.running = lambda: True
    sm._W.update({"w": w, "local": True})
    assert se.install(ex)
    return w


def _plan(w):
    j = w.rc.job
    return (j["items"] if j else None, {l: set(v) for l, v in w.rc.reserved.items()}, w.rc.band, w.rc.keep_set, w.rc.band_n,
            w.rc.covered, {l: dict(h) for l, h in w.ex.holder.items()}, w.rc.counters["short"], w.rc.counters["claim_dropped"])


def test_side_scan_starts_the_same_job_as_the_round_path():
    a, b = rct._world(), rct._world()
    _hold_job(a)
    _hold_job(b)
    assert a.rc.pump() == "started"                                 # round path
    w = _worker(b.ex)
    assert b.rc.pump() == "scan offered"                            # the boundary only takes the snapshot
    assert b.rc.job is None
    w.step()
    w.apply_ready()                                                 # the next boundary checks and starts
    assert b.rc.job is not None
    assert _plan(a) == _plan(b)


def test_a_moved_signature_discards_and_re_offers():
    b = rct._world()
    _hold_job(b)
    w = _worker(b.ex)
    assert b.rc.pump() == "scan offered"
    b.n_commits[0] += 1                                             # a cascade commit between the snapshot and the apply
    w.step()
    w.apply_ready()
    assert b.rc.job is None and b.rc.counters["scan_discarded"] == 1
    b.t["now"] += rcm.SCAN_MIN_S + 0.01
    assert b.rc.pump() == "scan offered"                            # re-offered


def test_a_row_that_became_busy_is_dropped():
    b = rct._world()
    _hold_job(b)
    w = _worker(b.ex)
    b.rc.pump()
    item = _RSCAN = None
    w.step()                                                        # computed; claims not applied yet
    out = w.box["rscan"]
    l, e, r = out[1]["items"][0]
    b.ex.holder[l][r] = 0                                           # a host expert's claim on that row meanwhile
    w.apply_ready()
    assert b.rc.counters["scan_stale_items"] >= 1
    assert all(it[2] != r or it[0] != l for it in b.rc.job["items"])


def test_mutant_scan_back_in_the_round_path_goes_red(monkeypatch):
    def offered():
        b = rct._world()
        _hold_job(b)
        _worker(b.ex)
        calls = []
        real = b.rc._scan
        b.rc._scan = lambda: calls.append(1) or real()
        b.rc.pump()
        assert not calls                                            # nothing of the scan on the round path

    offered()
    se._reset_for_tests()
    sm._reset_for_tests()
    monkeypatch.setattr(rcm, "side_scan_active", lambda: False)      # mutant
    with pytest.raises(AssertionError):
        offered()


def test_the_boundary_apply_makes_no_device_call(monkeypatch):
    b = rct._world()
    _hold_job(b)
    w = _worker(b.ex)
    b.rc.pump()
    w.step()

    def boom(*a, **k):
        raise AssertionError("device call at the round boundary")

    for n in ("synchronize", "empty_cache", "mem_get_info"):
        monkeypatch.setattr(torch.cuda, n, boom)
    assert w.apply_ready() >= 1 and b.rc.job is not None


def test_switch_off_scans_on_the_round_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_RSCAN", "0")
    b = rct._world()
    _hold_job(b)
    _worker(b.ex)
    assert b.rc.pump() == "started"


# ---------------------------------------------------------------------------------------------------------------------------------------
# B4 part 2: the fill-scale gate reads the words the fill stream copied behind the landing (no stream wait on the round path)
# ---------------------------------------------------------------------------------------------------------------------------------------
import types  # noqa: E402

import numpy as np  # noqa: E402


def _gate_store(vals):
    """Host blocks with gs13 / gs2 per slot (bf16) and CPU rows with finite source scales."""
    L, S = 2, 4
    blocks = {}
    for l in range(L):
        gs13 = torch.tensor([[vals.get((l, s, "gs13"), 1.0)] for s in range(S)], dtype=torch.bfloat16)
        gs2 = torch.tensor([[vals.get((l, s, "gs2"), 1.0)] for s in range(S)], dtype=torch.bfloat16)
        blocks[l] = types.SimpleNamespace(gs13=gs13, gs2=gs2)
    cpu = {l: [types.SimpleNamespace(sg=1.0, su=1.0, sd=1.0) for _ in range(8)] for l in range(L)}
    return types.SimpleNamespace(host=types.SimpleNamespace(blocks=blocks), cpu=cpu)


def _cells():
    return [(0, 5, ke.TIER_HOST, 1, ke.NO_ROW), (1, 6, ke.TIER_HOST, 2, ke.NO_ROW)], [(0, 5, 3), (1, 6, 4)]


def _pre_from(store, cells):
    out = []
    for c in cells:
        b = store.host.blocks[c[0]]
        out.append({f: float(getattr(b, f)[c[3], 0].float()) for f in ("gs13", "gs2")})
    return out


@pytest.fixture
def gate_on(monkeypatch):
    ke._reset_fill_gate_for_tests()
    monkeypatch.setattr(ke, "fill_scale_gate_on", lambda: True)
    yield
    ke._reset_fill_gate_for_tests()


def test_prefetched_words_give_the_same_verdict_without_the_engine_read(gate_on, monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    for bad_at in (None, (1, 2, "gs2")):
        store = _gate_store({bad_at: float("nan")} if bad_at else {})
        cells, landed = _cells()
        monkeypatch.setattr(ke, "_gs_words_now", lambda blk, s: ([0x7fc0, 0x7fc0], [float("nan"), float("nan")]))  # a real NaN
        old = ke.fill_scale_bad(store, cells, landed, "async")                            # the old path (its own read)
        calls = []
        real = SC.tensor_rows_scale_gate
        monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda *a, **k: calls.append(1) or real(*a, **k))
        new = ke.fill_scale_bad(store, cells, landed, "async", pre=_pre_from(store, cells))
        monkeypatch.setattr(SC, "tensor_rows_scale_gate", real)
        assert old.tolist() == new.tolist() and not calls, (bad_at, old, new, calls)
        ke._reset_fill_gate_for_tests()


def test_mutant_gate_read_back_on_the_landing_goes_red(gate_on, monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    store = _gate_store({})
    cells, landed = _cells()
    calls = []
    real = SC.tensor_rows_scale_gate
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda *a, **k: calls.append(1) or real(*a, **k))
    ke.fill_scale_bad(store, cells, landed, "async", pre=_pre_from(store, cells))
    assert not calls                                                                    # green
    monkeypatch.setattr(ke, "_pre_values", lambda *a, **k: None)                       # mutant: the prefetch ignored
    ke.fill_scale_bad(store, cells, landed, "async", pre=_pre_from(store, cells))
    with pytest.raises(AssertionError):
        assert not calls


def test_a_missing_prefetched_word_falls_back_to_the_read(gate_on, monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    store = _gate_store({})
    cells, landed = _cells()
    calls = []
    real = SC.tensor_rows_scale_gate
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda *a, **k: calls.append(1) or real(*a, **k))
    pre = _pre_from(store, cells)
    pre[1] = {}
    ke.fill_scale_bad(store, cells, landed, "async", pre=pre)
    assert calls == [1]


def test_buffer_decoding_and_the_cpu_fallback(gate_on):
    store = _gate_store({(0, 1, "gs13"): 2.5})
    cells, _landed = _cells()
    assert ke.fill_gate_prefetch(store, cells) is None                                  # CPU tensors: the landing reads itself
    raw = torch.tensor([2.5, 1.0, 1.0, float("nan")], dtype=torch.bfloat16).view(torch.uint8)
    g = {"buf": raw, "layout": [(0, "gs13"), (0, "gs2"), (1, "gs13"), (1, "gs2")], "dtype": torch.bfloat16, "w": 2}
    v = ke.fill_gate_values(g, 2)
    assert v[0] == {"gs13": 2.5, "gs2": 1.0} and v[1]["gs13"] == 1.0 and np.isnan(v[1]["gs2"])
