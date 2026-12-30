# SPDX-License-Identifier: Apache-2.0
"""formhp-rowclaim-1028 / formhp-rowseq-1028 / formhp-sideview-1028 / formhp-fillthread-1028. CPU only, plain pytest (never -n).

Defect (review rg1 28.10., widened): two writers picked "a CPU row no expert references" independently and wrote it on their own
threads -- FORMHP-KVELASTIC's KV-AHEAD copy-down (``_ahead_reserved``, written by the ``formhp-kv-ahead`` thread) and the swap
cascade's flip destinations (``_spares`` / ``_cpu_row_for`` -- written by the staging / post-wait helper / commit). The cascade
did not know the reservation, KV-AHEAD did not know the job's destinations (unreferenced until the flip, holder popped at the
launch). A copy-down landing AFTER the commit left expert Y mapped on a row holding victim X's bytes (or a gu/down mix): wrong
expert weights on the CPU tier = wrong tokens, persistent until Y moves. formb125 (5ddd07f7ea, KV-AHEAD in, package G not) and
formb127: FORMHP-KV-AHEAD copy stale=4285 dropped=391 beside the cascade's commits; the corruption scan
(/tmp/corr) has its burst on 28.10. under agent load (KV pressure -> KV-AHEAD active).

Pinned here:
* the cascade's spares (list and counts, the row pick) leave every row KV-AHEAD reserved alone (red before);
* ``cpu_rows_targeted`` names the job's CPU destinations in every non-idle state; KV-AHEAD and prestage leave them alone (red);
* the CPU-row seqlock: every byte writer (write_cpu_bytes, write_cpu_rows, the copy-down) makes the row's sequence odd while it
  copies; the fill (sync, async sliced, async threaded) does not flip a cell whose source row was written between its read and
  its land (or was mid-write at the read) -- the slot stays free and owed, the next fill flips it (red before);
* ``block_write`` / ``_side_elem`` on a NON-contiguous sidecar write the element in place (rg2: reshape(-1) wrote a copy, red);
* the async fill issued by a helper thread: same bytes / map / holder / cells as the old fill; a lend while the thread is in a
  batch is refused (nothing edited) and the stop completes at the next tick; an error in the thread flips nothing;
* rg3 B2: a restorable count the fill could not take asks again after HANDBACK_REFILL_RETRY_S, and a new record asks afresh.
"""

from __future__ import annotations

import importlib.util
import math
import os
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

H, C = TIER_HOST, TIER_CPU


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_rowclaim_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK = _sibling("test_formhp_pkgg_1027")
HB = PK.HB
AH = _sibling("test_formhp_kvahead_1027")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the two row pickers are disjoint
# ------------------------------------------------------------------------------------------------------------------------------
def _driver(cpu_rows=6):
    """One layer: experts 0, 1 on the 5090 (slots 0, 1), experts 2, 3 on the CPU (rows 0, 1); rows 2..cpu_rows-1 are spares."""
    tier = np.array([[H, H, C, C]], np.uint8)
    slot = np.array([[0, 1, -1, -1]], np.int16)
    row = np.array([[-1, -1, 0, 1]], np.int32)
    d = object.__new__(SC.CascadeSwapDriver)
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier, slot_of=slot, cpu_row=row),
                                       heat=np.ones((1, 4)))
    d.store = types.SimpleNamespace(cpu={0: [types.SimpleNamespace() for _ in range(cpu_rows)]},
                                    host=types.SimpleNamespace(blocks={0: types.SimpleNamespace(w13=np.zeros((4, 1)))}))
    d.slot_bound = None
    d.holder = {0: {}}
    d._caps = {}
    d.job = None
    d.state = d.IDLE
    return d


def test_repro_the_cascade_never_takes_a_row_the_copy_down_reserved():
    d = _driver()
    assert d._spares(0, C) == [2, 3, 4, 5] and d._cpu_row_for(0, 0, set())[0] == 2  # unclaimed: the lowest free row
    reserved = {0: {2, 4}}
    d.cpu_rows_claimed = lambda: reserved  # build_for_host wires lambda: ex._ahead_reserved
    assert d._spares(0, C) == [3, 5]
    assert d._spare_counts(C).tolist() == [2] == [len(d._spares(0, C))]
    for _ in range(3):
        r, _z = d._cpu_row_for(0, 0, set())
        assert r not in reserved[0]
    reserved[0] |= {3, 5}  # every spare reserved: no flip destination in this layer (the job commits the old way)
    assert d._spares(0, C) == [] and d._spare_counts(C).tolist() == [0] and d._cpu_row_for(0, 0, set()) == (None, False)
    d.cpu_rows_claimed = lambda: (_ for _ in ()).throw(RuntimeError("boom"))  # an unreadable claim: named, claims nothing
    assert d._spares(0, C) == [2, 3, 4, 5]


def test_cpu_rows_targeted_names_the_job_destinations_while_it_is_in_flight():
    d = _driver()
    assert d.cpu_rows_targeted() == {}
    d.job = types.SimpleNamespace(moves=[(0, 0, H, 0, C, 4), (0, 2, C, 0, H, 3), (1, 7, H, 2, C, 9)],
                                  staged=[(C, 0, 5, object()), (H, 0, 3, object())])
    for st in (d.STAGING_DOWN, d.PREPARED, d.STAGING_UP, d.COMMITTING):
        d.state = st
        assert d.cpu_rows_targeted() == {0: {4, 5}, 1: {9}}, st
    d.state = d.IDLE
    assert d.cpu_rows_targeted() == {}


def test_repro_the_copy_down_leaves_the_cascade_job_destinations_alone():
    ref = AH._world()
    ref.ex.ahead_target(3, why="test")
    assert ref.ex.ahead_pump() == "started"
    ref.ex.ahead_pump()
    assert AH._copies(ref.ex, 0) == {1: 3, 3: 4, 5: 5}  # without a job: the first free rows
    w = AH._world()
    w.ex.cascade_rows = lambda: {0: {3, 5}}  # the swap job in flight writes rows 3 and 5 of layer 0
    w.ex.ahead_target(3, why="test")
    assert w.ex.ahead_pump() == "started"
    assert w.ex._ahead_reserved.get(0, set()).isdisjoint({3, 5}) if w.ex._ahead_job is not None else True
    w.ex.ahead_pump()
    assert AH._copies(w.ex, 0) == {1: 4, 3: 6, 5: 7}
    assert AH._copies(w.ex, 1) == {1: 3, 3: 4, 5: 5}  # the other layer is untouched
    assert w.ex.counters["ahead_row_busy"] == 2


def test_prestage_leaves_the_cascade_job_destinations_and_reservations_alone():
    w = AH._world()
    w.ex.cascade_rows = lambda: {0: {3}}
    w.ex._ahead_reserved = {0: {4}}
    n = w.ex.prestage(3)
    assert n > 0
    for r in (3, 4):
        assert r not in w.ex.holder[0] or int(np.asarray(w.ex.mirror.tier_of[0])[w.ex.holder[0][r]]) != H, r


# ------------------------------------------------------------------------------------------------------------------------------
# 2. the CPU-row seqlock
# ------------------------------------------------------------------------------------------------------------------------------
def _cpu_store(n=3):
    rows = [types.SimpleNamespace(gu=torch.zeros(4, dtype=torch.uint8), down=torch.zeros(3, dtype=torch.uint8),
                                  sg=1.0, su=1.0, sd=1.0) for _ in range(n)]
    st = SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows})
    return st, rows


def _staged(v):
    return types.SimpleNamespace(gu=torch.full((4,), v, dtype=torch.uint8), down=torch.full((3,), v, dtype=torch.uint8),
                                 sg=2.0, su=2.0, sd=3.0)


def test_every_cpu_row_byte_writer_steps_the_row_sequence():
    st, rows = _cpu_store()
    assert st.row_seq(0, 0) == 0
    st.write_cpu_bytes(0, 0, _staged(7))  # formhp-seqscale-1028: the bytes alone leave the row odd (scales still old)
    assert st.row_seq(0, 0) == 1 and int(rows[0].gu[0]) == 7
    st.write_cpu_finish(0, 0, _staged(7))
    assert st.row_seq(0, 0) % 2 == 0 and st.row_seq(0, 0) > 1 and rows[0].sd == 3.0
    seen = []

    def copier(pairs):
        seen.extend(st.row_seq(0, r) for r in (1, 2))  # inside the copy: odd
        for dst, src in pairs:
            dst.gu.copy_(src.gu)
            dst.down.copy_(src.down)

    st.row_copier = copier
    st.write_cpu_rows([(0, 1, _staged(5)), (0, 2, _staged(6))])
    assert seen == [1, 1] and st.row_seq(0, 1) == 2 and st.row_seq(0, 2) == 2
    st.row_copier = lambda pairs: (_ for _ in ()).throw(RuntimeError("pool down"))  # the torch fallback: still even after
    st.write_cpu_rows([(0, 1, _staged(9))])
    assert st.row_seq(0, 1) == 4 and int(rows[1].down[0]) == 9
    n = ke._copy_row_bytes(st, 0, 2, _staged(11))  # the KV-AHEAD copy-down: odd until its adoption sets the scales
    assert n == 7 and st.row_seq(0, 2) == 3 and int(rows[2].gu[0]) == 11
    ke._adopt_row(st, 0, 2, (2.0, 2.0, 3.0))
    assert st.row_seq(0, 2) % 2 == 0 and st.row_seq(0, 2) > 3 and rows[2].sd == 3.0


def _seq_world(**kw):
    w = PK._real_world(**kw)
    seq = {}
    w.store.seq = seq
    w.store.row_seq = lambda l, r: seq.get((int(l), int(r)), 0)
    return w, seq


def _hit_first_read(w, seq, *, odd=False):
    """A writer lands in the first source row the fill reads -- while the fill reads it (``odd``: still writing)."""
    mv = w.store.mover
    base = mv.cpu_to_marlin_stacked
    hit = {}

    def conv(rows):
        if not hit:
            l = next(l for l in range(w.L) for r in w.store.cpu[l] if r is rows[0])
            r = next(i for i, x in enumerate(w.store.cpu[l]) if x is rows[0])
            hit["key"] = (l, r)
            seq[(l, r)] = seq.get((l, r), 0) + (1 if odd else 2)
        return base(rows)

    mv.cpu_to_marlin_stacked = conv
    return hit


def _cpu_expert_of(w, l, r):
    tier = np.asarray(w.mirror.tier_of[l])
    row = np.asarray(w.mirror.cpu_row[l])
    hit = np.nonzero((tier == C) & (row == r))[0]
    return int(hit[0]) if hit.size else None


def _until_change(w, n=400):
    for _ in range(n):
        ch = w.ex.fill_free()
        if ch is not None:
            return ch
        time.sleep(0.002)
    raise AssertionError("the fill never landed")


@pytest.mark.parametrize("form", ["sync", "async", "thread"])
@pytest.mark.parametrize("odd", [False, True])
def test_repro_a_source_row_written_during_the_fill_is_not_flipped(monkeypatch, form, odd):
    monkeypatch.setattr(ke, "handback_async_on", lambda: form != "sync")
    w, seq = _seq_world()
    w.ex.background = form == "thread"
    w.ex.grow(7000)
    hit = _hit_first_read(w, seq, odd=odd)
    w.ex.shrink(1000)
    ch = w.ex.changes[-1] if w.ex.changes[-1].direction == "fill" else _until_change(w)
    assert ch.direction == "fill" and ch.promoted == 5, ch.note  # 6 owed, the torn one not flipped
    l, r = hit["key"]
    e = _cpu_expert_of(w, l, r)
    assert e is not None  # still the CPU expert of its row: the map never pointed at the torn slot
    assert w.ex._want_fill and w.ex.counters["fill_src_torn"] == 1
    if odd:
        seq[(l, r)] += 1  # the writer finished
    ch2 = w.ex.fill_free()
    ch2 = ch2 if ch2 is not None else _until_change(w)
    assert ch2.promoted == 1 and _cpu_expert_of(w, l, r) is None and not w.ex._want_fill
    assert int(np.asarray(w.mirror.tier_of[l])[e]) == H
    # the slot now holds the row's own bytes (the second read)
    ref = PK._real_world()
    ref.ex.grow(7000)
    ref.ex.shrink(1000)
    PK._same_state(PK._state(ref), PK._state(w))


def test_the_source_check_switch_off_flips_as_before(monkeypatch):
    monkeypatch.setattr(ke, "fill_src_check_on", lambda: False)
    w, seq = _seq_world()
    w.ex.grow(7000)
    _hit_first_read(w, seq)
    w.ex.shrink(1000)
    assert w.ex.changes[-1].promoted == 6 and not w.ex.counters.get("fill_src_torn")


# ------------------------------------------------------------------------------------------------------------------------------
# 3. rg2: a non-contiguous sidecar
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_block_write_lands_the_exact_scale_in_a_non_contiguous_sidecar():
    blk = PK._block(8, 3)
    base = torch.zeros(4, 2)
    blk.gs13_f32 = base.t()  # [2, 4], not contiguous: reshape(-1) is a copy
    assert not blk.gs13_f32.is_contiguous()
    fields = {f: getattr(blk, f)[0:1].clone() for f in SC.MARLIN_FIELDS}
    SC.block_write(blk, 5, fields, (0.75, math.nan))
    assert float(blk.gs13_f32.reshape(-1)[5]) == 0.75 and float(base[1, 1]) == 0.75  # logical element 5 = [1, 1]
    assert float(base.sum()) == 0.75  # nothing else written
    assert not SC.block_write_rows(blk, [5], fields, torch.tensor([[0.5, math.nan]]))  # refused -> per-expert fallback above
    v = SC._side_elem(blk.gs13_f32, 6)
    v.fill_(2.5)
    assert float(blk.gs13_f32.reshape(-1)[6]) == 2.5 and float(base[2, 1]) == 2.5


# ------------------------------------------------------------------------------------------------------------------------------
# 4. the fill issued by a helper thread
# ------------------------------------------------------------------------------------------------------------------------------
def test_the_threaded_fill_is_bit_identical_to_the_old_one(monkeypatch):
    worlds = {}
    for form in ("sync", "thread"):
        monkeypatch.setattr(ke, "handback_async_on", lambda form=form: form != "sync")
        w = PK._real_world(fast=form != "sync")
        w.ex.background = form == "thread"
        w.ex.fill_batch = 2
        w.ex.grow(7000)
        w.ex.shrink(1000)
        ch = w.ex.changes[-1] if w.ex.changes[-1].direction == "fill" else _until_change(w)
        assert ch.promoted == 6 and w.ex._fill_job is None and w.ex._want_fill is False
        if form == "thread":
            assert "thread_ms=" in ch.note and w.ex.counters["fill_threads"] == 1
            assert w.holds and w.holds[-1] is True  # the cascade was held while the thread issued
        worlds[form] = w
    PK._same_state(PK._state(worlds["sync"]), PK._state(worlds["thread"]))
    assert PK._published(worlds["sync"]) == PK._published(worlds["thread"])


def test_a_lend_while_the_fill_thread_is_in_a_batch_waits_and_nothing_flips(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_KEEP", "0")  # what a stop threw away before (now it lands with the lend: test_formhp_fill_keep_1226)
    monkeypatch.setattr(ke, "FILL_JOIN_S", 0.05)
    w = PK._real_world()
    w.ex.background = True
    w.ex.fill_batch = 2
    w.ex.grow(7000)
    host0 = PK._host_count(w)
    gate, inside = threading.Event(), threading.Event()
    mv = w.store.mover
    base = mv.cpu_to_marlin_stacked
    n = {"calls": 0}

    def conv(rows):
        n["calls"] += 1
        if n["calls"] == 2:
            inside.set()
            assert gate.wait(5.0)
        return base(rows)

    mv.cpu_to_marlin_stacked = conv
    w.ex.shrink(1000)  # starts the fill thread
    assert inside.wait(5.0)
    n_pub = len(w.pub)
    with pytest.raises(ke.ElasticRefused, match="fill thread is finishing a batch"):
        w.ex.grow(7000)
    assert PK._host_count(w) == host0 and len(w.pub) == n_pub and w.ex._fill_job is not None  # nothing edited, nothing flipped
    gate.set()
    w.ex._fill_job["thread"].join(5.0)
    assert w.ex.fill_free() is None  # the stop completes: nothing flips, the slots are owed again
    assert w.ex._fill_job is None and w.ex._want_fill and PK._host_count(w) == host0 and len(w.pub) == n_pub
    assert w.ex.counters["fill_stopped"] == 1 and w.ex.counters["fill_stop_async"] == 1
    w.ex.grow(7000)  # the lend goes now


def test_an_error_in_the_fill_thread_flips_nothing_and_the_old_fill_takes_over(caplog):
    w = PK._real_world()
    w.ex.background = True
    w.ex.grow(7000)
    host0 = PK._host_count(w)
    w.store.mover.fail = True
    w.ex.shrink(1000)
    for _ in range(400):
        if w.ex._fill_job is None:
            break
        w.ex.fill_free()
        time.sleep(0.002)
    assert w.ex._fill_async_broken and "conversion launch failed" in w.ex._fill_async_broken
    assert PK._host_count(w) == host0 and w.ex._want_fill
    w.store.mover.fail = False
    ch = w.ex.fill_free()  # synchronous from now on
    assert ch is not None and ch.promoted == 6 and "async=1" not in ch.note


# ------------------------------------------------------------------------------------------------------------------------------
# 5. rg3 B2: the hand-back's rest ask
# ------------------------------------------------------------------------------------------------------------------------------
def _open_rest():
    w = HB._lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.state["busy"] = "a round is in flight"
    w.ex.set_transient(0)  # rows mapped back, the fill waits for the channel
    w.ex._want_fill = False  # restorable rows, no fill owed (a swap job's protection kept them)
    w.state["busy"] = None
    return w


def test_repro_the_same_restorable_count_asks_again_after_the_retry():
    w = _open_rest()
    t = 1000.0
    assert w.ex.handback_check(now=t) is None and w.ex._want_fill  # the first ask
    w.ex._want_fill = False  # the fill could not take them (still protected)
    assert w.ex.handback_check(now=t + 0.5) is None and not w.ex._want_fill  # same count, within the retry
    assert w.ex.handback_check(now=t + ke.HANDBACK_REFILL_RETRY_S + 0.1) is None and w.ex._want_fill  # asks again
    w.ex.fill_free()
    hb = w.ex.handback_check(now=t + 2.0)
    assert hb and hb["lent_back"] == 6


def test_repro_a_new_record_asks_afresh():
    w = HB._lent_world()
    t = 1000.0
    w.ex._refill_ask_t, w.ex._refill_ask_n = t, 6  # left by an earlier record with the same count
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.state["busy"] = "a round is in flight"
    w.ex.set_transient(0)
    w.ex._want_fill = False
    w.state["busy"] = None
    assert w.ex.handback_check(now=t + 0.3) is None and w.ex._want_fill and w.ex._fill_why == "handback-rest"
