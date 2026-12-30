# SPDX-License-Identifier: Apache-2.0
"""formhp-gszero-1110 (CPU only): a ZERO global scale in a 5090 slot is bad like a NaN one on every path that reads or lands one -- the fill gate, the grow's moves and
conversions, the idle audit; the UP/DOWN pack gate (formhp-gs0-1110) is pinned beside them.

Befund (A-line f002a6b9fb under load: 21-61 'SCALE-NONFINITE DOWN mailbox ... 2 mailbox row word(s) non-finite / zero' per boot, repeatedly on the same experts L0 E3, L19 E106;
7xc4e / 7xc4d show none because the zero check (gs0-1110) is not in them -- 7xc4d already had 'scales=(0.0, 0.0, 0.0)'): the fill gate (kv_elastic.fill_scale_bad) asked only
``isfinite`` -- 0.0 is finite and went through; a grow's MOVE / CONVERT copied whatever stood in the slot. Rule: ``formhp_globals_guard.bad_words`` (non-finite OR zero) everywhere.
"""
from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
import test_formhp_nanscale_1029 as nz  # noqa: E402
from flliper.srt import formhp_kv_elastic as kv  # noqa: E402
from flliper.srt import formhp_quarantine as fq  # noqa: E402
from flliper.srt.layers.moe import formhp_globals_guard as gg  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

H, C = kt.H, kt.C


@pytest.fixture(autouse=True)
def _clean():
    fq.QUARANTINE.clear()
    kv._reset_fill_gate_for_tests()
    yield
    fq.QUARANTINE.clear()
    kv._reset_fill_gate_for_tests()


def _healthy_world():
    """The kv-elastic fake world with every host slot's global scales finite and non-zero (the fake's value 1000 * layer + expert is 0 for layer 0 expert 0)."""
    w = kt._world()
    for l in range(w.L):
        b = w.store.host.blocks[l]
        b.gs13[:] = 1.0
        b.gs2[:] = 1.0
    return w


# ---- (1) the fill gate ----------------------------------------------------------------------------------------------------------------
def _fill_store(zero_slot=None):
    blk = nz._block(5)
    if zero_slot is not None:
        blk.gs13[zero_slot] = 0.0
    rows = [nz._row() for _ in range(3)]
    return SimpleNamespace(host=SimpleNamespace(blocks={0: blk}), cpu={0: rows}, row_seq=lambda l, r: 2)


CELLS = [(0, 10, sc.TIER_HOST, 3, -1), (0, 11, sc.TIER_HOST, 4, -1), (0, 12, sc.TIER_HOST, 5 - 1, -1)]


def test_the_fill_gate_refuses_a_landed_slot_with_a_zero_global_scale(caplog):
    store = _fill_store(zero_slot=4)
    cells = [(0, 10, sc.TIER_HOST, 3, -1), (0, 11, sc.TIER_HOST, 4, -1), (0, 12, sc.TIER_HOST, 2, -1)]
    landed = [(0, 10, 0), (0, 11, 1), (0, 12, 2)]
    with caplog.at_level(logging.ERROR):
        bad = kv.fill_scale_bad(store, cells, landed, "async")
    assert bad.tolist() == [False, True, False]          # a finite ZERO is bad; before: only isfinite -> [False, False, False]
    assert any("FILL-SCALE-NONFINITE" in r.getMessage() for r in caplog.records)


def test_the_prefetched_words_path_judges_zero_the_same(caplog):
    store = _fill_store(zero_slot=4)                          # (the gate's second, independent read of the refused slot sees the same zero)
    cells = [(0, 10, sc.TIER_HOST, 3, -1), (0, 11, sc.TIER_HOST, 4, -1)]
    landed = [(0, 10, 0), (0, 11, 1)]
    pre = [{"gs13": 1.0, "gs2": 1.0}, {"gs13": 0.0, "gs2": 1.0}]      # the B4 prefetch copied a zero word behind the landing
    bad = kv.fill_scale_bad(store, cells, landed, "async", pre=pre)
    assert bad.tolist() == [False, True]


def test_a_source_whose_scales_convert_to_a_zero_global_is_classed_source(caplog):
    row = nz._row()
    row.sg = 0.0                                              # the CPU row's global scale is zero: the landing can only write zero
    store = SimpleNamespace(host=SimpleNamespace(blocks={0: nz._block(5)}), cpu={0: [row]}, row_seq=lambda l, r: 2)
    store.host.blocks[0].gs13[2] = 0.0
    with caplog.at_level(logging.ERROR):
        bad = kv.fill_scale_bad(store, [(0, 9, sc.TIER_HOST, 2, -1)], [(0, 9, 0)], "sync")
    assert bad.tolist() == [True]
    assert (0, 9) in fq.QUARANTINE                            # the EXPERT is corrupt where it lives (its CPU row), not the slot


def test_mutant_the_finite_only_rule_lets_the_zero_through(monkeypatch):
    """MUTANT: with the old rule the fill gate of the first test finds nothing -- the test above is red against it."""
    monkeypatch.setattr(gg, "bad_words", lambda v, zero=None: ~np.isfinite(np.asarray(v, dtype=np.float32)))
    store = _fill_store(zero_slot=4)
    bad = kv.fill_scale_bad(store, [(0, 11, sc.TIER_HOST, 4, -1)], [(0, 11, 1)], "async")
    assert not bad.any()
    assert not kv._gg_bad_words(np.zeros(2, np.float32)).any()    # the helper follows the module attribute: the mutant reaches every user of the rule


def test_the_guard_switch_off_restores_the_finite_only_rule(monkeypatch):
    monkeypatch.setenv(gg.ENV, "0")
    store = _fill_store(zero_slot=4)
    assert not kv.fill_scale_bad(store, [(0, 11, sc.TIER_HOST, 4, -1)], [(0, 11, 1)], "async").any()


# ---- (2) the grow's moves and conversions copy nothing out of a zero slot -------------------------------------------------------------------
def test_move_many_copies_nothing_out_of_a_zero_global_slot(caplog):
    w = _healthy_world()
    blk = w.store.host.blocks[1]
    blk.w13[3] = 77.0
    blk.gs13[3] = 0.0                                          # expert at slot 3 of layer 1: a zero global
    before = blk.w13.clone()
    with caplog.at_level(logging.ERROR):
        with pytest.raises(kv.ElasticRefused, match="zero global scales"):
            w.ex._move_many(1, [(3, 3, 0)])
    assert torch.equal(before, blk.w13)                       # slot 0 untouched: nothing copied
    assert (1, 3) in fq.QUARANTINE
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "card 0 (5090) layer=1 expert=3 slot=3 way=grow-move" in msg and "ZERO-SOURCE" in msg
    assert w.ex._gs_audit_due is True


def test_move_many_still_moves_a_healthy_slot():
    w = _healthy_world()
    blk = w.store.host.blocks[1]
    blk.w13[3] = 77.0
    w.ex._move_many(1, [(3, 3, 0)])
    assert float(blk.w13[0, 0]) == 77.0


def test_a_conversion_out_of_a_zero_slot_is_refused_before_the_cpu_row_is_written(caplog):
    w = _healthy_world()
    w.store.host.blocks[1].gs2[2] = float("nan")
    plans = {1: SimpleNamespace(move=[], convert=[(2, 2, 7)])}
    with caplog.at_level(logging.ERROR):
        with pytest.raises(kv.ElasticRefused):
            w.ex._zero_source_gate(plans, 3)
    assert w.store.writes == []                               # nothing written
    assert "way=grow-convert" in " ".join(r.getMessage() for r in caplog.records)


def test_a_verified_grow_does_not_read_the_move_sources_twice():
    w = _healthy_world()
    w.ex._zero_source_gate({1: SimpleNamespace(move=[(3, 3, 0)], convert=[])}, 3)
    assert (1, (3,)) in w.ex._zs_verified
    calls = []
    orig = kv.gs_words_of_slots
    kv.gs_words_of_slots = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        w.ex._move_many(1, [(3, 3, 0)])
    finally:
        kv.gs_words_of_slots = orig
    assert calls == []


# ---- the UP / DOWN pack (peer <-> 5090) is guarded by the same rule (gs0-1110) -----------------------------------------------------------
def test_the_pack_of_every_direction_runs_the_zero_globals_gate():
    import inspect

    assert inspect.getsource(sc).count('_packed_globals_gate(codec, items, rows, base, "pack")') >= 2    # the engine pack and the Python pack both gate
    owner = next(c for c in vars(sc).values() if isinstance(c, type) and "put_block_runs" in vars(c))
    assert "pack_rows_multi" in inspect.getsource(owner.put_block_runs)                              # put_block_runs (DOWN and UP) packs through it
    import test_formhp_gs0_1110 as g0

    g0.test_pack_refuses_a_zero_global_source_slot_at_the_layer_end()    # the behaviour: a zero source slot never packs


# ---- (3) the idle audit ----------------------------------------------------------------------------------------------------------------
def _audit_world():
    w = _healthy_world()
    for l in range(w.L):
        for e in range(6):                                     # the standby rows 3+e (holder) hold a valid copy: finite, non-zero scales
            row = w.store.cpu[l][3 + e]
            row.sg = row.su = row.sd = 1.0
    w.store.cpu[1][7].sg = float("nan")                        # expert 4's copy is corrupt: no valid CPU copy
    return w


def test_the_audit_takes_a_zero_slot_out_of_the_table_and_asks_for_the_refill(caplog):
    w = _audit_world()
    w.store.host.blocks[1].gs13[2] = 0.0                       # (layer 1, expert 2, slot 2): zero, standby row 5 valid
    ex = w.ex
    ex.mirror.tier_of  # noqa: B018
    with caplog.at_level(logging.ERROR):
        res = ex.gs_audit()
    assert res["found"] == 1 and res["taken_out"] == 1 and res["unfixed"] == 0 and res["scanned"] >= 10
    assert int(np.asarray(ex.mirror.tier_of)[1][2]) == C and int(np.asarray(ex.mirror.cpu_row)[1][2]) == 5     # back on its standby row
    assert int(w.live.tier_of[1][2]) == C and len(w.pub) >= 1                                                   # the live map and the peers' record
    assert ex._want_fill is True                                                                                # the fill re-lands the freed slot
    assert "GS-AUDIT scanned=" in " ".join(r.getMessage() for r in caplog.records) and ex._gs_audit_done is True


def test_a_zero_slot_without_a_valid_cpu_copy_is_quarantined_and_named_not_silently_left():
    w = _audit_world()
    w.store.host.blocks[1].gs2[4] = 0.0                        # expert 4: its only copy (row 7) has a NaN scale
    res = w.ex.gs_audit()
    assert res["found"] == 1 and res["taken_out"] == 0 and res["unfixed"] == 1
    assert (1, 4) in fq.QUARANTINE and w.ex.counters["gs_audit_unfixed"] == 1
    assert int(np.asarray(w.ex.mirror.tier_of)[1][4]) == H     # cannot be repaired here: still live, and said so


def test_the_audit_finds_nothing_on_a_healthy_table_and_runs_once():
    w = _audit_world()
    res = w.ex.gs_audit()
    assert res["found"] == 0 and res["taken_out"] == 0
    assert w.ex.gs_audit_wanted() is False                      # one time only ...
    w.ex._gs_audit_due = True
    assert w.ex.gs_audit_wanted() is True                       # ... and again when a zero-source refusal asked for it


def test_mutant_the_audit_sees_no_zero_when_the_rule_is_finite_only(monkeypatch):
    monkeypatch.setattr(gg, "bad_words", lambda v, zero=None: ~np.isfinite(np.asarray(v, dtype=np.float32)))
    w = _audit_world()
    w.store.host.blocks[1].gs13[2] = 0.0
    assert w.ex.gs_audit()["found"] == 0                       # red against the old rule: the audit test above finds 1


def test_the_audit_waits_for_an_idle_boundary():
    w = _audit_world()
    w.ex._fill_job = object()
    assert w.ex.gs_audit_wanted() is False
    w.ex._fill_job = None
    busy = SimpleNamespace(running_batch=SimpleNamespace(reqs=[1]), waiting_queue=[], chunked_req=None)
    assert w.ex.gs_audit_wanted(busy) is False
    idle = SimpleNamespace(running_batch=SimpleNamespace(reqs=[]), waiting_queue=[], chunked_req=None)
    assert w.ex.gs_audit_wanted(idle) is True


def test_the_switches_default_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GS_AUDIT", raising=False)
    monkeypatch.delenv(gg.ENV, raising=False)
    from flliper.srt.environ import envs

    assert kv.gs_audit_on() and gg.guard_on() and envs.FLLIPER_FORMHP_GS_AUDIT.get() is True


# ---- review (gszero BLOCK): a bad slot must not wedge the grow under load -----------------------------------------------------------------
def test_a_zero_slot_in_the_tail_is_taken_out_at_the_refusal_and_the_next_grow_succeeds(caplog):
    w = _audit_world()
    w.store.host.blocks[0].gs13[4] = 0.0                       # layer 0 expert 4 (slot 4) is the grow's tail MOVE source; its standby row 7 is valid
    ex = w.ex
    with caplog.at_level(logging.ERROR):
        with pytest.raises(kv.ElasticRefused, match="1 taken out of the table"):
            ex.grow(7000)                                      # not idle, no audit: the refusal itself takes the finding out of the table
    assert int(np.asarray(ex.mirror.tier_of)[0][4]) == C and int(np.asarray(ex.mirror.cpu_row)[0][4]) == 7
    assert int(w.live.tier_of[0][4]) == C and len(w.pub) >= 1 and ex._want_fill is True
    ch = ex.grow(7000)                                         # at most ONE refusal: the next ask plans without the slot
    assert ch.k_to == 3 and ex._gs_audit_due is False
    assert ex.counters["zero_source_refused"] == 1 and ex.counters["gs_audit_taken_out"] == 1


def test_a_zero_slot_without_a_valid_copy_keeps_refusing_but_logs_the_first_and_every_64th(caplog):
    w = _audit_world()
    w.store.host.blocks[1].gs13[4] = 0.0                       # layer 1 expert 4: its only standby row (7) has a NaN scale -> unfixable
    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            with pytest.raises(kv.ElasticRefused):
                w.ex.grow(7000)
    errs = [r for r in caplog.records if "ZERO-SOURCE" in r.getMessage()]
    assert len(errs) == 1 and w.ex.counters["zero_source_refused"] == 3      # the repeat under load is counted, not flooded
    assert int(np.asarray(w.ex.mirror.tier_of)[1][4]) == H


def test_the_re_audit_runs_at_a_free_channel_not_at_total_idle_and_is_rate_limited():
    w = _audit_world()
    w.ex._gs_audit_done = True
    busy = SimpleNamespace(running_batch=SimpleNamespace(reqs=[1]), waiting_queue=[1], chunked_req=None)
    assert w.ex.gs_audit_wanted(busy) is False                 # nothing asked: a loaded server is no reason to scan
    w.ex._gs_audit_due = True
    assert w.ex.gs_audit_wanted(busy) is True                  # a zero-source refusal asked: any free channel / safe point, load or not
    import time as _t

    w.ex._gs_audit_unfixed_t = _t.monotonic()
    assert w.ex.gs_audit_wanted(busy) is False                 # a finding without a valid copy stands: not repeated within GS_AUDIT_REPEAT_S
    w.ex._fill_job = object()
    w.ex._gs_audit_unfixed_t = None
    assert w.ex.gs_audit_wanted(busy) is False                 # a fill in flight is not a free channel


def test_the_verified_set_is_consumed_by_the_grow_that_made_it():
    w = _healthy_world()
    w.ex._zero_source_gate({1: SimpleNamespace(move=[(3, 3, 0)], convert=[])}, 3)
    calls = []
    orig = kv.gs_words_of_slots
    kv.gs_words_of_slots = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        w.ex._move_many(1, [(3, 3, 0)])        # the grow's own call: verified, no second read
        assert calls == []
        w.ex._move_many(1, [(3, 3, 0)])        # any later call with the same sources is read afresh
        assert calls == [1]
    finally:
        kv.gs_words_of_slots = orig


# ---- review [MITTEL]: a finding WITHOUT a valid standby copy has a way out (host storage -> a free CPU row) -------------------------------------------
def _armed_cascade(monkeypatch, w, *, idle=True, rescue=True):
    """A cascade driver stand-in registered with the NaN response; ``_rescue`` is the cascade's own live-corrupt rescue -- faked to the effect it has on the table
    (the expert re-homed on CPU row 7: the ring-form COMMIT (l, e, CPU, NO_SLOT, row))."""
    import threading

    from flliper.srt.layers.moe import formhp_nan_response as nr

    done = threading.Event()
    done.set()
    drv = SimpleNamespace(state="idle" if idle else "busy", IDLE="idle", _done=done)
    monkeypatch.setitem(nr._ARMED, "drv", drv)
    calls = []

    def fake_rescue(d, inc):
        calls.append([(c[0], c[1], c[3]) for c in inc.confirmed])
        if rescue:
            for c in inc.confirmed:
                w.ex._apply_cells(np.asarray([(c[0], c[1], C, -1, 7)], np.int32))
                inc.rescued.append((c[0], c[1]))
        return rescue

    monkeypatch.setattr(nr, "_rescue", fake_rescue)
    return calls


def test_an_unfixable_zero_slot_is_re_homed_from_host_storage_and_the_next_grow_plans(monkeypatch, caplog):
    w = _audit_world()
    w.store.host.blocks[1].gs13[4] = 0.0                       # layer 1 expert 4: its only standby copy (row 7) has a NaN scale -> no valid CPU copy
    calls = _armed_cascade(monkeypatch, w)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(kv.ElasticRefused, match="1 re-homed from host storage"):
            w.ex.grow(7000)
    assert calls == [[(1, 4, 4)]]                              # (layer, expert, slot) handed to the cascade's rescue
    assert (1, 4) not in fq.QUARANTINE                         # it left the quarantine: the store-sourced CPU row is finite
    assert int(np.asarray(w.ex.mirror.tier_of)[1][4]) == C
    assert w.ex._gs_audit_due is False and w.ex.counters["gs_audit_rescued"] == 1
    assert "ZERO-GLOBALS rescue: 1 expert(s) re-homed" in " ".join(r.getMessage() for r in caplog.records)
    assert w.ex.grow(7000).k_to == 3                           # the next ask plans without the slot


def test_a_busy_cascade_defers_the_rescue_and_the_grow_stays_refused(monkeypatch):
    w = _audit_world()
    w.store.host.blocks[1].gs13[4] = 0.0
    calls = _armed_cascade(monkeypatch, w, idle=False)
    with pytest.raises(kv.ElasticRefused, match="1 without a valid CPU copy"):
        w.ex.grow(7000)
    assert calls == [] and w.ex._gs_audit_due is True          # asked again at the next free boundary


def test_a_rescue_that_finds_no_stable_copy_leaves_the_finding_quarantined_and_named(monkeypatch):
    w = _audit_world()
    w.store.host.blocks[1].gs13[4] = 0.0
    _armed_cascade(monkeypatch, w, rescue=False)
    with pytest.raises(kv.ElasticRefused, match="1 without a valid CPU copy"):
        w.ex.grow(7000)
    assert (1, 4) in fq.QUARANTINE and int(np.asarray(w.ex.mirror.tier_of)[1][4]) == H


def test_the_audit_re_homes_a_finding_without_a_valid_copy_too(monkeypatch):
    w = _audit_world()
    w.store.host.blocks[1].gs2[4] = 0.0
    calls = _armed_cascade(monkeypatch, w)
    res = w.ex.gs_audit()
    assert res["found"] == 1 and res["rescued"] == 1 and res["unfixed"] == 0 and calls == [[(1, 4, 4)]]
    assert int(np.asarray(w.ex.mirror.tier_of)[1][4]) == C
