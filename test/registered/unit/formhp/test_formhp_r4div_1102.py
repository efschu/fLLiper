# SPDX-License-Identifier: Apache-2.0
"""formhp-r4div-1102 (CPU only): R4 (47e9f772c) re-landed without the tier-map divergence of boot 851a05484 (formb230ah).

Log ``boot_weg2_dkrnfnvfp4bbar1sw311022038_851a05484d_1102_203908.D.log`` (TP0 unless named):
  job 45 commits, a shrink starts an async fill (``FORMHP-KVELASTIC fill ... promoted=144 ... ticks=3``)
  job 46 (planned while that fill was in flight) -> ``FORMHP-SWAP DISABLED (state staging_up, job 46): KeyError: (0, 0) @
           _apply_lfu <- apply_edits <- _commit_flip`` -- a 5090 -> 5090 move: the fill had promoted experts the job planned from
           the CPU; raised AFTER ``SwapExecutor.apply_edits`` flipped the executor mirror (no record)
  ``MAP-DIVERGENCE before unmap to k=373: 279 device cell(s) differ from the mirror`` -> the UNMAP-GUARD applies the mirror
           to the live map, its publish raises ``FormhpPublishBusy: table record 129 is not acked`` -> 279 cells nobody announced
  record 130 (a fill of 130 experts) -> TP1 / TP2 ``FormhpTierMapDivergence: after table record 130 ...``

Why job 46 could be planned: ``scheduler_tick`` releases the cascade hold at every tick (``ex.hold(False)``) and relies on
``fill_free -> _fill_step`` (or ``land``'s busy branch) to hold it again while an edit is in flight. R4's ``ahead_stop_nowait``
refusal returned BEFORE that step -- the cascade driver (``CascadeSwapDriver._advance``: IDLE + ``not hold`` -> ``_plan``) planned
a job beside the in-flight edit. The driver here is a stub that follows exactly that rule; everything else is the production code.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_rcstop_race_1102 as q3  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import TieredSwap  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import PairProgram  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402

H, C = ke.TIER_HOST, ke.TIER_CPU


@pytest.fixture(autouse=True)
def _fresh_copy_rate():
    """The room RAM copy's measured ms per expert is process-wide: a slow expert of one test would price the next test's copy."""
    from flliper.srt import formhp_room_copy as rcm

    rcm.reset_rate()
    yield
    rcm.reset_rate()


# ---------------------------------------------------------------------------------------------------------------------
# a host control channel + two simulated peers (real apply_cells / tier_map_digest, the PeerControl._apply_one rule)
# ---------------------------------------------------------------------------------------------------------------------
class _Ex:
    """Host exchange stand-in: a CPU window for the acks, the puts captured per peer."""

    def __init__(self):
        self.is_host = True
        self.exchange_mode = "put"
        self.rank = 0
        self._counter_base = 7
        self.geometry = types.SimpleNamespace(required_host_window_bytes=0, required_peer_window_bytes=0, peers=(1, 2),
                                              window_bytes=1 << 16, host_rank=0)
        self.window = torch.zeros(1 << 16, dtype=torch.uint8)
        self.inbox = {}

    def _read_u32(self, off):
        return int(self.window[off:off + 4].view(torch.uint32).item())

    def _put_payload(self, dst, payload, off):
        self.inbox[dst] = payload.clone()

    def _write_flag(self, dst, off, value):
        pass

    def _spin(self, ready, **kw):
        for _ in range(3):  # the production spin polls until its deadline: a read that did not land is read again
            if ready():
                return
        raise fc.FormhpPeerDeadline(1, "table-ack", "test", 0.0)


class _Peer:
    """A peer's end: applies a COMMIT's cells to ITS map, acks with its digest; a digest that differs from the announced one is the
    production ``FormhpTierMapDivergence`` (``PeerControl._ack``)."""

    def __init__(self, ex, ctl, seat, live):
        self.ex, self.ctl, self.seat, self.rank = ex, ctl, seat, seat + 1
        self.map = ExpertTierMap(live.tier_of.clone(), live.slot_of.clone(), live.cpu_row.clone())
        self.seen = 0

    def round(self):
        p = self.ex.inbox.get(self.rank)
        if p is None:
            return
        hdr = p[:32].numpy().view(np.uint32)
        seq, n, kind = int(hdr[0]), int(hdr[1]), int(hdr[2])
        if seq == self.seen:
            return
        self.seen = seq
        fp_after = p[16:24].numpy().tobytes()
        cells = p[32:32 + n * fc.CELL_WORDS * 4].numpy().view(np.int32).reshape(n, fc.CELL_WORDS)
        if kind == fc.KIND_COMMIT:
            fc.apply_cells(self.map, cells)
        mine = fc.tier_map_digest(self.map)
        lay = self.ctl.layout
        o = lay.ack_fp(self.seat)
        self.ex.window[o:o + 8] = torch.from_numpy(np.frombuffer(mine, np.uint8).copy())
        f = lay.ack_flag(self.seat)
        self.ex.window[f:f + 4] = torch.tensor([seq], dtype=torch.int64).to(torch.int32).view(torch.uint8)
        if mine != fp_after:
            raise fc.FormhpTierMapDivergence(f"after table record {seq - self.ctl.counter_base} this peer's map fingerprint is "
                                             f"{mine.hex()}, the host announced {fp_after.hex()}")


def _wire(w):
    ex = _Ex()
    ctl = fc.HostControl(ex)
    if hasattr(ctl, "attach_map"):
        ctl.attach_map(w.live)
    peers = [_Peer(ex, ctl, s, w.live) for s in (0, 1)]
    w.ex.publish = lambda cells: ctl.send(np.asarray(cells, np.int32).reshape(-1, 5), fc.tier_map_digest(w.live))
    w.ex.preflight = getattr(ctl, "preflight", None)  # as formhp_kv_elastic's construction wires it
    w.drv = {"hold": False}
    w.ex.hold = lambda on: w.drv.__setitem__("hold", bool(on))
    w.ctl, w.peers, w.xch = ctl, peers, ex
    return w


def _rounds(w):
    for p in w.peers:
        p.round()


def _gated():
    """A world whose room RAM copy sits inside its first expert until the test releases ``w.gate`` (no timing assumption)."""
    w = q3._mkrc(background=True)
    w.gate = threading.Event()
    orig = w.src.fill

    def fill(row, l, e):
        w.gate.wait(30.0)
        return orig(row, l, e)

    w.src.fill = fill
    return w


def _finish(w):
    w.gate.set()
    w.rc.job["thread"].join(30.0)
    assert w.rc.job["finished"].is_set()


def _noop(w):
    """A record whose one cell restates the live value of expert 11 (the map does not change; only the fingerprints speak)."""
    return np.asarray([(0, 11, int(w.live.tier_of[0][11]), int(w.live.slot_of[0][11]), int(w.live.cpu_row[0][11]))], np.int32)


def _maps_equal(a, b):
    return all(torch.equal(x, y) for x, y in ((a.tier_of, b.tier_of), (a.slot_of, b.slot_of), (a.cpu_row, b.cpu_row)))


# ---------------------------------------------------------------------------------------------------------------------
# the root: a deferred land / fill keeps the cascade held
# ---------------------------------------------------------------------------------------------------------------------
def test_a_deferred_fill_keeps_the_cascade_held():
    """RED on 47e9f772c: fill_free's refusal returned before ``_fill_step`` (the only hold while a fill job is in flight) -- after
    scheduler_tick's ``hold(False)`` the cascade stayed free to plan beside the in-flight fill."""
    w = _gated()
    ex, rc = w.ex, w.rc
    drv = {"hold": False}
    ex.hold = lambda on: drv.__setitem__("hold", bool(on))
    assert rc.pump() == "started"
    ex._fill_job = {"thread": None, "issued": False}  # an async fill in flight (its content is never reached: the edit is refused)
    ex.hold(False)                                      # scheduler_tick: the hold is released first ...
    assert ex.fill_free() is None
    assert ex.counters["edit_deferred"] == 1 and not rc.job["finished"].is_set()
    assert drv["hold"] is True, "a deferred fill must hold the cascade like the fill step it replaces"
    _finish(w)


def test_a_deferred_land_keeps_the_cascade_held():
    w = _gated()
    ex, rc = w.ex, w.rc
    drv = {"hold": False}
    ex.hold = lambda on: drv.__setitem__("hold", bool(on))
    assert rc.pump() == "started"
    ex.room_copy = None
    ex.grow(7000)
    ex.shrink(1000)
    ex.room_copy = rc
    assert ex._refill is not None
    ex.hold(False)
    assert ex.land() is None and ex.counters["edit_deferred"] == 1
    assert drv["hold"] is True
    _finish(w)


def test_fill_free_with_nothing_owed_does_not_stop_the_room_copy():
    """47e9f772c asked ahead_stop_nowait at EVERY fill_free (owed or not): the room RAM copy was told to stop after one expert per
    tick (boot 1102_203908: EDIT-DEFERRED site=fill_free n=128, two minutes after the first request)."""
    w = _gated()
    ex, rc = w.ex, w.rc
    assert rc.pump() == "started"
    ex._want_fill = False
    ex._fill_job = None
    assert ex.fill_free() is None
    assert not rc.job["stop"].is_set() and not ex.counters.get("edit_deferred")
    _finish(w)


def test_a_pending_land_is_not_cleared_by_fill_free_in_the_same_tick():
    w = _gated()
    ex, rc = w.ex, w.rc
    assert rc.pump() == "started"
    assert ex.ahead_stop_nowait("land") is not None and rc.edit_pending
    _finish(w)
    assert ex.ahead_stop_nowait("fill_free") is None       # the fill's own answer: nothing runs any more ...
    assert ex._edit_pending is True and rc.edit_pending     # ... but the land's refused edit has not run yet
    ex.edit_clear("land")
    assert ex._edit_pending is False and rc.edit_pending is False


# ---------------------------------------------------------------------------------------------------------------------
# the whole chain on CPU: deferred edit -> unheld cascade -> stale commit -> unannounced map -> peers diverge at the next record
# ---------------------------------------------------------------------------------------------------------------------
def _plan_beside(w, exe):
    """The cascade's flip pair a planner would pick NOW: the refill's first expert c (hottest on the CPU) to a spare 5090 slot, the
    5090's coldest expert to an unreferenced CPU row (the shape of job 46: cpu>host + host>cpu)."""
    m, l = w.mirror, 0
    items = [it for it in w.ex._refill["items"] if it[0] == l]
    c, s2 = int(items[0][1]), int(items[-1][3])           # c lands in items[0]'s slot; the pair takes ANOTHER free slot
    tier = np.asarray(m.tier_of[l])
    hosts = [e for e in np.nonzero(tier == H)[0].tolist()]
    v = min(hosts, key=lambda e: float(w.heat[l][e]))
    used = {int(m.cpu_row[l][e]) for e in np.nonzero(tier == C)[0].tolist()}
    r = next(i for i in range(len(w.store.cpu[l])) if i not in used)
    prog = PairProgram(l, TieredSwap(c, v, C, H, 1.0), "h2d_d2h", (), 0, (H, s2, ke.NO_ROW), (C, ke.NO_SLOT, r))
    return prog, sc.net_moves(m, [prog])


def test_deferred_edit_does_not_end_in_a_tier_map_divergence():
    """RED on 47e9f772c: the peers' map fingerprint differs from the host's after the record that follows the unheld job.
    GREEN with formhp-r4div-1102: the deferral holds the cascade (no job beside the edit), nothing stale commits, no
    unannounced cell reaches the live map, every record verifies."""
    w = _wire(_gated())
    ex, rc = w.ex, w.rc
    exe = sc.CascadeExecutor(w.mirror, sc.CascadeSettings(background=False, summary_every_s=0.0).executor_config(
        sc.CascadeSettings().class_pairs()), sc.CascadeSettings(background=False, summary_every_s=0.0), top_k=2)
    assert rc.pump() == "started"                        # the room RAM copy is inside its (slow) first expert
    ex.room_copy = None                                  # grow / shrink join it; the refill is staged meanwhile
    ex.grow(7000)
    _rounds(w)
    ex.shrink(1000)
    _rounds(w)
    ex.room_copy = rc
    assert ex._refill is not None

    job = None
    # tick A: the hold is released, the land is refused (copy inside an expert), the driver plans when not held
    ex.hold(False)
    assert ex.land() is None and ex.counters["edit_deferred"] == 1
    if not w.drv["hold"]:
        job = _plan_beside(w, exe)
    _finish(w)
    # tick B: the land goes (one record, not acked yet), the driver commits its job (the _commit_flip order)
    ex.hold(False)
    ch = ex.land()
    assert ch is not None and ch.promoted > 0
    if job is not None:
        prog, moves = job
        stale = getattr(sc, "stale_moves", None)
        if stale is None or not stale(w.mirror, moves, flip=True):   # (the driver's STALE-COMMIT check where it exists)
            try:
                exe.apply_edits([prog])
                cells = fc.cells_of_programs([prog])
                fc.apply_cells(w.live, cells)
                w.ctl.send(cells, fc.tier_map_digest(w.live))
            except Exception:  # noqa: BLE001 -- "FORMHP-SWAP DISABLED (...): KeyError: (0, 0)" in the boot
                pass
    # the next grow's UNMAP-GUARD (before its unmap) while the land's record is still outstanding
    try:
        ex._unmap_guard(ex.k)
    except Exception:  # noqa: BLE001 -- FormhpPublishBusy in the boot
        pass
    _rounds(w)                                           # the peers ack the land's record
    # the next record (in the boot: a fill of 130 experts) -- here one that changes nothing: only the fingerprints speak
    w.ex.publish(_noop(w))
    _rounds(w)                                           # RED on 47e9f772c: FormhpTierMapDivergence raised here
    w.ctl.verify(deadline_s=1.0)
    for p in w.peers:
        assert _maps_equal(p.map, w.live)
    assert np.array_equal(np.asarray(w.mirror.tier_of), w.live.tier_of.numpy())
    assert np.array_equal(np.asarray(w.mirror.slot_of), w.live.slot_of.numpy())


# ---------------------------------------------------------------------------------------------------------------------
# the two ways a host map changed without a record: each refused where it starts
# ---------------------------------------------------------------------------------------------------------------------
def _unannounced_mirror(w):
    w.ex.room_copy = None
    w.mirror.slot_of[0][0], w.mirror.slot_of[0][1] = w.mirror.slot_of[0][1], w.mirror.slot_of[0][0]  # a mirror nobody announced
    w.ctl.send(_noop(w), fc.tier_map_digest(w.live))                                                # a record outstanding
    return [t.clone() for t in (w.live.tier_of, w.live.slot_of, w.live.cpu_row)]


def _live_is(w, before):
    return all(torch.equal(a, b) for a, b in zip(before, (w.live.tier_of, w.live.slot_of, w.live.cpu_row)))


def test_unmap_guard_asks_the_preflight_before_its_repair():
    """230ah: the repair of 279 cells was applied, then its publish raised FormhpPublishBusy (record 129 outstanding)."""
    w = _wire(q3._mkrc())
    before = _unannounced_mirror(w)
    with pytest.raises(ke.ElasticRefused, match="cannot be announced now"):
        w.ex._unmap_guard(w.ex.k)
    assert _live_is(w, before), "a repair whose record cannot go must not touch the live map"
    assert w.ex.counters["unmap_guard_deferred"] == 1
    _rounds(w)
    w.ex._unmap_guard(w.ex.k)                            # channel free: the repair goes WITH its record
    _rounds(w)
    w.ctl.verify(deadline_s=1.0)
    assert int(w.live.slot_of[0][0]) == int(w.mirror.slot_of[0][0])


def test_unmap_guard_restores_when_send_refuses_after_the_preflight():
    """The flipguard rule for the race the preflight cannot close (a lane opens a round between the preflight and send)."""
    w = _wire(q3._mkrc())
    before = _unannounced_mirror(w)
    w.ex.preflight = lambda n: None                      # the preflight said yes ...

    def no_bytes(*a, **k):                               # the restore is exact only while no byte under the old cells changed
        raise AssertionError("the UNMAP-GUARD wrote expert bytes before its record went out")

    w.store.write = no_bytes
    w.store.write_host_rows = no_bytes
    with pytest.raises(fc.FormhpPublishBusy):            # ... send refused (the record is still outstanding)
        w.ex._unmap_guard(w.ex.k)
    assert _live_is(w, before) and w.ex.counters["unmap_guard_unannounced"] == 1


def test_stale_moves_names_a_job_the_placement_overtook():
    w = q3._mkrc()
    m = w.mirror
    # e10 on the CPU (row 1) planned to the free 5090 slot 9 (no expert there), e0 (slot 0) to the free CPU row 7
    moves = [(0, 10, C, 1, H, 9), (0, 0, H, 0, C, 7)]
    assert sc.stale_moves(m, moves, flip=True) == []
    m.tier_of[0][10], m.slot_of[0][10], m.cpu_row[0][10] = H, 8, -1     # a fill promoted e10 meanwhile
    bad = sc.stale_moves(m, moves, flip=True)
    assert len(bad) == 1 and f"L0/e10 is at ({H}, 8), planned from ({C}, 1)" in bad[0]
    m.tier_of[0][11], m.slot_of[0][11], m.cpu_row[0][11] = H, 9, -1     # ... and took the job's spare slot 9
    assert any("held by e11" in b for b in sc.stale_moves(m, moves, flip=True))


def test_an_edit_that_raises_half_way_is_restored_by_the_flip_guard(monkeypatch):
    """230ah job 46: ``KeyError: (0, 0) @ _apply_lfu`` AFTER ``SwapExecutor.apply_edits`` flipped the mirror -- no record, the
    mirror kept the edit (the UNMAP-GUARD pushed it live). The flip's restore (formhp-flipguard-1102) now covers every
    exception before the COMMIT went out, not only send's refusals."""
    import test_formhp_k4_flipguard_1102 as fg

    rec = fg._Rec()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sc, "apply_cells", lambda m, cells, non_blocking=False: rec.calls.append(("apply_cells", np.asarray(cells).tolist())))
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    d, job, tables = fg._driver(rec, preflight=None)
    job.ring = False
    job.programs = [PairProgram(0, TieredSwap(3, 5, 1, 0, 1.0), "h2d_d2h", (), 0, (0, 2, -1), (1, 6, -1))]
    before = (tables.tier_of.copy(), tables.slot_of.copy(), tables.cpu_row.copy())

    def apply_edits_then_raise(progs):
        for p in progs:                                  # SwapExecutor.apply_edits: the mirror flips ...
            for e, (t, sl, r) in ((p.swap.promote, p.new_promote), (p.swap.demote, p.new_demote)):
                tables.tier_of[p.layer][e], tables.slot_of[p.layer][e], tables.cpu_row[p.layer][e] = t, sl, r
        raise KeyError((0, 0))                           # ... then _apply_lfu's route lookup raises

    d.executor.apply_edits = apply_edits_then_raise
    with pytest.raises(KeyError):
        d._commit_flip()
    assert all(np.array_equal(a, b) for a, b in zip(before, (tables.tier_of, tables.slot_of, tables.cpu_row)))
    assert ("send", fc.KIND_COMMIT) not in rec.calls and ("finish",) not in rec.calls


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-CONTROL SHADOW: the next case names itself
# ---------------------------------------------------------------------------------------------------------------------
def test_shadow_names_an_unannounced_edit_at_the_next_record_and_the_divergence(caplog):
    w = _wire(q3._mkrc())
    caplog.set_level(logging.ERROR)
    rec1 = np.asarray([(0, 0, H, 1, -1), (0, 1, H, 0, -1)], np.int32)
    fc.apply_cells(w.live, rec1)                                       # an announced edit (record 1) ...
    w.ex.publish(rec1)
    fc.apply_cells(w.live, np.asarray([(0, 11, C, -1, 7)], np.int32))  # ... and one no record carries
    _rounds(w)
    w.ex.publish(np.asarray([(0, 9, C, -1, int(w.live.cpu_row[0][9]))], np.int32))  # record 2 (restates e9)
    txt = caplog.text
    assert "FORMHP-CONTROL UNANNOUNCED record=2 cells=1" in txt, txt
    assert f"L0/e11 live=({C}, -1, 7) announced=({C}, -1, 2)" in txt
    assert "#1 COMMIT job=0 cells=2 head=[(0, 0, 0, 1, -1), (0, 1, 0, 0, -1)]" in txt and "#2 COMMIT job=0 cells=1" in txt
    assert "test_formhp_r4div_1102.py" in txt                          # the sending call site
    with pytest.raises(fc.FormhpTierMapDivergence):
        _rounds(w)
    with pytest.raises(fc.FormhpTierMapDivergence):
        w.ctl.verify(deadline_s=1.0)
    assert "FORMHP-CONTROL DIVERGENCE record=2 peer=1" in caplog.text and f"L0/e11 live=({C}, -1, 7)" in caplog.text


def test_shadow_is_silent_while_every_edit_rides_a_record(caplog):
    w = _wire(q3._mkrc())
    caplog.set_level(logging.ERROR)
    w.ex.room_copy = None
    w.ex.grow(7000)
    _rounds(w)
    w.ex.shrink(1000)
    _rounds(w)
    assert w.ex.land() is not None
    _rounds(w)
    w.ctl.verify(deadline_s=1.0)
    assert "FORMHP-CONTROL" not in caplog.text and w.ctl.shadow.n_records >= 2 and w.ctl.shadow.diff() == []


# ---------------------------------------------------------------------------------------------------------------------
# formhp-r4div-1103 (delta review LOW): an exception INSIDE send may come after the puts -- no restore, loud
# ---------------------------------------------------------------------------------------------------------------------
def _flip_driver(monkeypatch, send):
    import test_formhp_k4_flipguard_1102 as fg

    rec = fg._Rec()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sc, "apply_cells", lambda m, cells, non_blocking=False: rec.calls.append(("apply_cells", np.asarray(cells).tolist())))
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    d, job, tables = fg._driver(rec, preflight=None)
    d.control.send = send
    return d, job, tables, rec


def test_an_exception_after_the_puts_is_not_restored_and_named(monkeypatch, caplog):
    """after_send (note_control_sent: CUDA event + lanes.lock) or a partial _put_payload raised AFTER the record reached the peers: a
    restore would put the host back while the peers keep the record -- and the verify still matches (expected_fp = the new map)."""
    put = []

    def send_put_then_raise(cells, fp, kind=None, job=None):
        put.append(np.asarray(cells).tolist())           # the record is at the peers ...
        d.control.n_sent = int(getattr(d.control, "n_sent", 0) or 0) + 1        # (HostControl counts it in front of the first put)
        raise RuntimeError("after_send: lanes.lock / CUDA event failed")   # ... then send raises

    d, job, tables, rec = _flip_driver(monkeypatch, send_put_then_raise)
    u0 = sc.FLIPGUARD_STATS["undone"]
    caplog.set_level(logging.ERROR)
    with pytest.raises(RuntimeError, match="after_send") as got:
        d._commit_flip()
    assert put, "the record went out"
    with pytest.raises(fc.FormhpCommitTorn, match="after_send"):          # .. and the tick around it ends the server by name, it does not switch the exchange off and go on
        d._disable(got.value)
    assert fc.TORN
    assert int(tables.tier_of[0][3]) == 0 and int(tables.slot_of[1][4]) == 7    # the host keeps the flip the peers hold
    assert sc.FLIPGUARD_STATS["undone"] == u0 and sc.FLIPGUARD_STATS.get("send_raised", 0) >= 1
    assert "INSIDE the record" in caplog.text and "NOT restored" in caplog.text


def test_an_error_in_the_books_behind_the_send_ends_no_server(monkeypatch, caplog):
    """The record is at every card and the tables agree. MUTANT (``fg_sent`` behind the books): the server ends for a counter. A count that fails does not stop the exchange either; the rows a card still reads do."""
    sent = []
    d, job, tables, rec = _flip_driver(monkeypatch, lambda cells, fp, kind=None, job=None: sent.append(1))
    raises = lambda self, job: (_ for _ in ()).throw(RuntimeError("a book"))  # noqa: E731
    monkeypatch.setattr(sc.CascadeSwapDriver, "_note_commit_reads", raises)
    monkeypatch.setattr(sc.CascadeSwapDriver, "_note_vacated", raises)
    with pytest.raises(RuntimeError, match="a book") as got:
        d._commit_flip()
    assert sent and job.fg_sent and not getattr(d, "_commit_dirty", False)
    assert "the books behind a record failed (commit_reads" in caplog.text, "said, and gone on behind it as far as the rows"
    d._disable(got.value)                                                       # without the rows the exchange stops, by name; the server goes on
    assert d.disabled and not fc.TORN


def test_an_error_in_front_of_the_first_put_takes_the_hosts_table_back(monkeypatch):
    """More cells than a record holds, a stamp no card can date: no card has anything of it. MUTANT (every error inside ``send`` passes for one behind a put): the server ends, and nothing is wrong."""
    d, job, tables, rec = _flip_driver(monkeypatch, lambda cells, fp, kind=None, job=None: (_ for _ in ()).throw(fc.FormhpControlError("4000 cells exceed the control capacity")))
    d.control.n_sent = 5
    before = (tables.tier_of.copy(), tables.slot_of.copy(), tables.cpu_row.copy())
    with pytest.raises(fc.FormhpControlError) as got:
        d._commit_flip()
    assert all(np.array_equal(a, b) for a, b in zip(before, (tables.tier_of, tables.slot_of, tables.cpu_row)))
    d._disable(got.value)
    assert d.disabled and not fc.TORN


def test_a_send_refusal_is_still_restored(monkeypatch):
    def refuse(cells, fp, kind=None, job=None):
        raise fc.FormhpPublishBusy("table record 1 is not acked")      # raised before the first put

    d, job, tables, rec = _flip_driver(monkeypatch, refuse)
    before = (tables.tier_of.copy(), tables.slot_of.copy(), tables.cpu_row.copy())
    with pytest.raises(fc.FormhpPublishBusy):
        d._commit_flip()
    assert not getattr(d, "_commit_dirty", False) and not fc.TORN
    assert all(np.array_equal(a, b) for a, b in zip(before, (tables.tier_of, tables.slot_of, tables.cpu_row)))


def test_ready_queries_count_as_ready_refused_not_publish_refused():
    from flliper.srt.layers.moe import formhp_lane as fl

    lanes = object.__new__(fl.HostLanes)
    lanes.stats = {"publish_refused": 0, "ready_refused": 0}
    lanes.fatal = None
    lanes._open = {fl.LANE_P: False, fl.LANE_D: True}
    assert fl.HostLanes.publish_block(lanes, count="ready_refused").startswith("lane D")
    assert lanes.stats == {"publish_refused": 0, "ready_refused": 1}
    assert fl.HostLanes.publish_block(lanes)                            # send / preflight: a real refusal
    assert lanes.stats == {"publish_refused": 1, "ready_refused": 1}


def test_a_card_with_another_table_is_named_by_the_poll_that_finds_it_acked():
    """The bounded poll of a boundary saw every ack and said "go on"; whose table differed was compared at the next record or check, many rounds later in a RUN. MUTANT (the poll compares nothing): it says "acked"."""
    for agree in (True, False):
        w = _wire(q3._mkrc())
        w.xch._try_read_u32 = lambda off, budget_s, x=w.xch: x._read_u32(off)
        w.ctl._ackfp_nosync = True                                              # (the read beside the compute stream has passed its self-test)
        w.ex.room_copy = None
        w.ex.grow(7000)
        assert not w.ctl.acked_nowait() and w.ctl.expected_fp is not None
        _rounds(w)
        if agree:
            assert w.ctl.acked_nowait() and w.ctl.expected_fp is None and not fc.TORN, "compared, once"
            continue
        w.ctl.expected_fp = b"\x01" * 8                                         # (what the host holds is not what the cards say)
        with pytest.raises(fc.FormhpTierMapDivergence):
            w.ctl.acked_nowait()
        assert fc.TORN


class _OnCard(torch.Tensor):
    """A window in a card's memory, for whoever asks where it lies."""

    is_cuda = property(lambda self: True)


@pytest.mark.parametrize("on_card, tested, reads", [(False, None, True), (False, False, True), (True, None, False), (True, False, False), (True, True, True)])
def test_whose_answers_are_read_beside_the_compute_stream(on_card, tested, reads, caplog):
    """With V100 cards in the group the host's window lies in the host's memory, and the self-test of the read beside the stream never runs: there is nothing to test. MUTANT (that test alone decides): on such a server
    nothing is compared behind a result."""
    w = _wire(q3._mkrc())
    if on_card:
        w.xch.window = w.xch.window.as_subclass(_OnCard)
    if tested is not None:
        w.ctl._ackfp_nosync = tested
    assert w.ctl._reads_beside() is reads
    caplog.set_level("INFO")
    for _ in range(3):
        w.ctl.look_behind_a_result()
    said = [r.getMessage() for r in caplog.records if "FORMHP-RESULT-GATE" in r.getMessage()]
    assert len(said) == 1 and ("GATE ON:" in said[0]) is reads and said[0].endswith(")"), "every start says whether it works, and why"
    w.ctl._ackfp_nosync = True                                                  # (the self-test has passed)
    w.ctl.look_behind_a_result()
    assert ("GATE ON:" in [r.getMessage() for r in caplog.records if "FORMHP-RESULT-GATE" in r.getMessage()][-1])


def test_the_poll_compares_nothing_through_the_compute_stream(monkeypatch):
    w = _wire(q3._mkrc())
    monkeypatch.setattr(w.ctl, "_reads_beside", lambda: False)                  # (not tested yet: that read would wait for the rounds in flight)
    w.ex.room_copy = None
    w.ex.grow(7000)
    _rounds(w)
    assert w.ctl.acked_nowait() and w.ctl.expected_fp is not None
    assert w.ctl.verify(deadline_s=1.0) and w.ctl.expected_fp is None


def test_a_card_that_answers_late_is_compared_also_when_no_record_follows():
    """A V100 takes a record over when its next round starts. The exchange was switched off meanwhile: nothing is sent any more, and its answer was read with the next record alone. MUTANT: a card that refused is never found."""
    w = _wire(q3._mkrc())
    reads = []
    w.xch._try_read_u32 = lambda off, budget_s: reads.append(off) or w.xch._read_u32(off)
    w.ctl.lazy_seats = (1,)
    w.ex.room_copy = None
    w.ex.grow(7000)
    w.peers[0].round()
    assert w.ctl.verify(block=False) and w.ctl.expected_fp is None and list(w.ctl._late) == [1]
    assert w.ctl.verify(block=False) and list(w.ctl._late) == [1] and reads, "looked for in every check, not waited for"
    n, fp = w.ctl._late[1]
    w.peers[1].round()
    w.ctl._late[1] = (n, b"\x01" * 8)                                           # (it holds another table than the host)
    with pytest.raises(fc.FormhpTierMapDivergence):
        w.ctl.verify(block=False)
    assert fc.TORN
    del reads[:]
    assert w.ctl.verify(block=False) and not reads, "nothing out: nothing read"


@pytest.mark.parametrize("says", ["another table", "no"])
@pytest.mark.parametrize("late", [False, True], ids=["every card is waited for", "a V100 answers with its next round"])
def test_a_result_computed_with_another_table_is_not_used(late, says):
    """A record that names no round (the exchange at rest, the ladder) is looked at right behind the next launch, when the round before still runs: nobody has answered. The cards answer in front of their first partial, so behind
    the result it is all there. MUTANT (nothing is looked at behind the result): its tokens go out."""
    from flliper.srt import formhp_table_gate as G

    w = _wire(q3._mkrc())
    reads = []
    w.xch._try_read_u32 = lambda off, budget_s: reads.append(off) or w.xch._read_u32(off)
    assert not w.xch.window.is_cuda and w.ctl.__dict__.get("_ackfp_nosync") is None      # (as on a server with V100 cards)
    G.install(w.ctl, lambda: 7)
    try:
        G.landed()
        assert not reads, "nothing out: nothing read"
        w.ex.room_copy = None
        w.ex.grow(7000)
        if late:
            w.ctl.lazy_seats = (1,)
            w.peers[0].round()
            w.ctl.verify(block=False)                                           # (behind the launch: the V100 has not said anything)
        else:
            assert not w.ctl.verify(block=False)
        G.landed()                                                              # (the result of the round before: no answer yet, and it does not wait)
        assert not fc.TORN
        if not late:
            w.peers[0].round()
        if says == "no":                                                        # (it has not taken the record over, and says so)
            lay = w.ctl.layout
            o, f = lay.ack_fp(1), lay.ack_flag(1)
            w.xch.window[o:o + 8] = torch.from_numpy(np.frombuffer(fc.NACK_FP, np.uint8).copy())
            w.xch.window[f:f + 4] = torch.tensor([w.ctl.want], dtype=torch.int64).to(torch.int32).view(torch.uint8)
        else:
            w.peers[1].map = q3._mkrc().live
            w.peers[1].map.tier_of[0, 0] = 1 - int(w.peers[1].map.tier_of[0, 0] == 1)
            with pytest.raises(fc.FormhpTierMapDivergence):
                w.peers[1].round()                                              # (it says what it holds, then its own process ends)
        fc.TORN.clear()
        with pytest.raises(fc.FormhpTierMapDivergence):
            G.landed()
        assert fc.TORN, "and nothing follows, whoever catches it"
    finally:
        G.reset_for_tests()


@pytest.mark.parametrize("late", [False, True], ids=["every card is waited for", "a V100 answers with its next round"])
def test_a_read_that_does_not_come_back_is_no_missing_answer(late, monkeypatch):
    """The copy of a card's word takes longer than the poll's 2 ms: the answer is there and was not read. It is asked for again; and one that never comes back holds the result up for a moment, not for ever. MUTANT (one try):
    the result goes out."""
    from flliper.srt import formhp_table_gate as G

    w = _wire(q3._mkrc())
    slow = [0]

    def rd(off, budget_s):
        if slow[0]:
            slow[0] -= 1
            time.sleep(budget_s / 4)
            return None
        return w.xch._read_u32(off)

    w.xch._try_read_u32 = rd
    G.install(w.ctl, lambda: 7)
    try:
        w.ex.room_copy = None
        w.ex.grow(7000)
        w.peers[0].round()
        if late:
            w.ctl.lazy_seats = (1,)
            w.ctl.verify(block=False)
            assert list(w.ctl._late) == [1]
        w.peers[1].round()
        slow[0] = 5
        G.landed()
        assert not slow[0] and w.ctl.expected_fp is None and not w.ctl._late, "read again, and compared"
        w.ctl._acked_ok_n = -1
        w.ctl.expected_fp, slow[0] = b"\x01" * 8, 10 ** 6
        t0 = time.perf_counter()
        G.landed()
        assert fc.RESULT_READ_S <= time.perf_counter() - t0 < 1.0 and w.ctl.result_reads_out == 1 and not fc.TORN
    finally:
        G.reset_for_tests()


def test_an_answer_that_is_missing_is_not_waited_for():
    from flliper.srt import formhp_table_gate as G

    w = _wire(q3._mkrc())
    reads = []
    w.xch._try_read_u32 = lambda off, budget_s: reads.append(off) or w.xch._read_u32(off)
    G.install(w.ctl, lambda: 7)
    try:
        w.ex.room_copy = None
        w.ex.grow(7000)
        G.landed()
        assert len(reads) == 1 and w.ctl.expected_fp is not None, "one look"
    finally:
        G.reset_for_tests()


def test_a_result_is_looked_at_behind_its_wait_and_in_front_of_its_tokens():
    """MUTANT (the look stands in front of the wait): the cards have not answered yet."""
    import re
    from pathlib import Path

    from flliper.srt.managers.scheduler_components import batch_result_processor as B

    text, n = Path(B.__file__).read_text(encoding="utf-8"), 0
    for name in ("process_batch_result_prefill", "process_batch_result_decode"):
        body = text[text.index(f"def {name}("):]
        body = body[: re.search(r"\n    def ", body).start()] if re.search(r"\n    def ", body) else body
        wait, look, used = body.index("copy_done.synchronize()"), body.index("_table_gate.landed()"), body.index("next_token_ids")
        assert wait < look, name
        assert look < body.index(".tolist()", look), name
        n += 1
    assert n == 2 and text.count("_table_gate.landed()") == 3, "and where tokens are looked at early, for a grammar"


@pytest.mark.parametrize("at", ["the first card", "the second card", "behind both"])
def test_a_commit_that_breaks_off_is_marked_whoever_sends_it(at, monkeypatch):
    """The sender's table is changed, some card may have the record. The mark is set where it is sent, so no sender can forget it. MUTANT (the sender alone marks it): PF2b, the ladder and the hand-back did not."""
    w = _wire(q3._mkrc())
    puts, real = [], w.xch._put_payload

    def put(peer, payload, off):
        puts.append(peer)
        if at == "the first card" and len(puts) == 1 or at == "the second card" and len(puts) == 2:
            raise RuntimeError("the link is gone")
        return real(peer, payload, off)

    w.xch._put_payload = put
    if at == "behind both":
        monkeypatch.setattr(w.ctl, "after_send", lambda: (_ for _ in ()).throw(RuntimeError("a book")), raising=False)
    cells = np.asarray([[0, 0, 0, 0, -1]], np.int32)
    with pytest.raises(RuntimeError):
        w.ctl.send(cells, b"\x02" * 8)
    assert len(fc.TORN) == 1 and "broke off while it was sent" in fc.TORN[0]
    with pytest.raises(fc.FormhpCommitTorn):
        fc.end_if_torn()


def test_a_record_that_is_refused_or_changes_no_table_marks_nothing():
    w = _wire(q3._mkrc())
    w.ctl.gate = lambda: "a round is open"
    with pytest.raises(Exception):
        w.ctl.send(np.asarray([[0, 0, 0, 0, -1]], np.int32), b"\x02" * 8)
    assert not fc.TORN and w.ctl.n_sent == 0
    w.ctl.gate = None
    w.xch._put_payload = lambda *a: (_ for _ in ()).throw(RuntimeError("the link is gone"))
    with pytest.raises(RuntimeError):
        w.ctl.send(np.asarray([[0, 0, 0, 0, -1]], np.int32), b"\x02" * 8, kind=fc.KIND_PREPARE)
    assert not fc.TORN, "a PREPARE changes no map"


def test_pf2b_asks_for_as_many_cells_as_there_are_before_it_changes_the_table():
    """MUTANT (asked with one cell): the host's table is changed, and the record is refused."""
    from flliper.srt import formhp_pf2b_xfer as X

    w = _wire(q3._mkrc())
    ops = object.__new__(next(c for c in vars(X).values() if isinstance(c, type) and "commit" in vars(c) and "apply_cells" in str(vars(c)["commit"].__code__.co_consts) + str(vars(c)["commit"].__code__.co_names)))
    ops.live_map, ops.control = w.live, w.ctl
    before, most = fc.tier_map_digest(w.live), int(w.ctl.layout.max_cells)
    many = np.zeros((most + 1, 5), np.int32)
    with pytest.raises(RuntimeError, match="stays as it is"):
        ops.commit(many)
    assert fc.tier_map_digest(w.live) == before and w.ctl.n_sent == 0 and not fc.TORN
