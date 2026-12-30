# SPDX-License-Identifier: Apache-2.0
"""formhp-422b-1222: RAM <-> card (formhp_bufswap_exec._ram_exchange + formhp_ram_refill) in the buffer swap's simulated world: a hot CPU expert comes up
into a full card's buffer row, the CPU row it leaves takes the card's coldest expert (read from "the checkpoint"), that one flips onto it, the card has its
buffer row again -- every byte checked after every boundary; no reader / the switch = the 95B's behaviour."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

import test_formhp_bufswap_demote_1220 as DM
import test_formhp_bufswap_integration_1120 as BI
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

BX, SC = BI.BX, BI.SC
H, P1, P2, C = BI.H, BI.P1, BI.P2, BI.C


def _rig(monkeypatch, read=None, delay=0.0):
    DM._reset()
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    for l in range(rig.L):                                 # the 422B's world: every card holds its experts + ONE buffer row, the rest lives in RAM
        T = np.asarray(rig.w.mirror.tier_of)[l]
        for t in (P1, P2):
            rig.caps[(l, t)] = int((T == t).sum()) + 1
    rig.settle()
    assert all(int((np.asarray(rig.w.mirror.tier_of)[l] == C).sum()) >= 2 for l in range(rig.L))
    reads = []

    def from_ckpt(l, e, row):
        time.sleep(delay)
        reads.append((l, e))
        row.v = float(e)

    st = rig.w.store                                       # the row protocol of the real HostSwapStore, as the KV world's store has it not
    opened, closed = [], []
    st._row_seq_open = lambda keys: opened.extend(keys)
    st.write_cpu_finish = lambda l, r, staged: closed.append((l, r))
    rig.opened, rig.closed = opened, closed
    rig.bx.__dict__["_ram_rf"] = RF.RamRefill(rig.d, read=read or from_ckpt)
    return rig, reads


def _forget_copies(rig):
    """No CPU row keeps a copy of an expert that lives on a card (the 422B's boot: every CPU row is somebody's home)."""
    T, R = np.asarray(rig.w.mirror.tier_of), np.asarray(rig.w.mirror.cpu_row)
    for l in range(rig.L):
        homes = {int(R[l, e]) for e in range(rig.E) if int(T[l, e]) == C}
        for r in [r for r in rig.d.holder.get(l, {}) if r not in homes]:
            rig.d.holder[l].pop(r)


def _run(rig, n=60):
    for _ in range(n):
        rig.heat += 1e-6
        rig.boundary()
        rig.check()
        time.sleep(0.002)


def test_a_hot_cpu_expert_and_a_cards_coldest_one_change_places(monkeypatch):
    try:
        rig, reads = _rig(monkeypatch)
        T0 = np.asarray(rig.w.mirror.tier_of).copy()
        l = 0
        hot = next(e for e in range(rig.E) if int(T0[l, e]) == C)
        rig.heat[l, hot] = 500.0
        _run(rig)
        T = np.asarray(rig.w.mirror.tier_of)
        assert int(T[l, hot]) != C, rig.bx.line()
        for tier in (H, P1, P2, C):                        # nobody lost, nobody twice: the tiers' counts differ by the buffer rows' use only
            assert abs(int((T[l] == tier).sum()) - int((T0[l] == tier).sum())) <= 1
        assert BX.STATS["ram_promotes"] >= 1
        down = [e for e in range(rig.E) if int(T0[l, e]) != C and int(T[l, e]) == C]
        for e in down:                                     # whoever went to RAM lies there with its own bytes
            r = int(np.asarray(rig.w.mirror.cpu_row)[l, e])
            assert rig.w.store.cpu[l][r].v == float(e)
    finally:
        DM._reset()


def test_many_hot_experts_flow_up_and_every_boundary_is_consistent(monkeypatch):
    try:
        rig, reads = _rig(monkeypatch, delay=0.003)
        rng = np.random.default_rng(7)
        for _ in range(6):
            _forget_copies(rig)
            rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
            _run(rig, 40)
        for l in range(rig.L):                             # in the end the 5090 and the 3080 have their buffer row again (the V100 takes no part)
            assert len(rig.d._spares(l, P1, set())) == 1 and len(rig.d._spares(l, H, set())) == 1, rig.bx.line()
        assert set(rig.closed) <= set(rig.opened) and reads and BX.STATS["ram_promotes"] > 0 and BX.STATS["ram_demotes"] > 0 and BX.STATS["ram_refills"] > 0, rig.bx.line()
    finally:
        DM._reset()


def test_a_failed_read_never_becomes_a_home(monkeypatch):
    try:
        def broken(l, e, row):
            row.v = -1.0
            raise OSError("no such block")

        rig, _r = _rig(monkeypatch, read=broken)
        rng = np.random.default_rng(3)
        for _ in range(3):
            _forget_copies(rig)
            rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
            _run(rig, 30)
        assert BX.STATS["ram_refills"] == 0
    finally:
        DM._reset()


def test_without_a_reader_the_step_is_off(monkeypatch):
    try:
        DM._reset()
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()
        rig.heat[0, 7] = 500.0
        _run(rig, 20)
        assert not rig.bx._ram_refill().on and BX.STATS["ram_promotes"] == 0
    finally:
        DM._reset()


def test_a_boot_without_a_standby_book_gets_one(monkeypatch):
    """boot tausch1: no K/V ladder = ``driver.holder`` is None -- the step makes its own book and works on the real store's row objects."""
    try:
        rig, reads = _rig(monkeypatch)
        rig.d.holder = None
        rig.bx.__dict__["_ram_rf"] = RF.RamRefill(rig.d, read=lambda l, e, row: (reads.append((l, e)), setattr(row, "v", float(e))))
        rng = np.random.default_rng(11)
        for _ in range(4):
            rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
            _run(rig, 40)
        assert rig.bx._ram_rf.on and BX.STATS["ram_promotes"] > 0 and BX.STATS["ram_demotes"] > 0 and BX.STATS["ram_refills"] > 0 and reads
    finally:
        DM._reset()


def test_the_checkpoint_reader_writes_a_real_row_object(tmp_path, monkeypatch):
    """The production reader's views: ``row.gu`` / ``row.down`` of a placed row are writable memory of the row itself."""
    from types import SimpleNamespace as NS

    import torch

    from flliper.srt import formhp_expert_format as EF

    buf = torch.zeros(64, dtype=torch.uint8)
    row = NS(gu=buf[:40], down=buf[40:])

    def of(ckpt):
        assert ckpt == str(tmp_path)

        def read(l, e, gu, down):
            gu[:] = bytes([l]) * len(gu)
            down[:] = bytes([e]) * len(down)
        return read

    monkeypatch.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_reader=of)))
    drv = NS(form_marlin=NS(path=str(tmp_path / ".formcache" / "x.bin")), holder=None)
    rf = RF.RamRefill(drv)
    assert rf.on and drv.holder == {}
    rf.read(3, 9, row)
    assert buf[:40].eq(3).all() and buf[40:].eq(9).all()


def test_the_ring_takes_a_cpu_experts_bytes_from_its_row():
    """The promotion's record: other field order than the row, byte for byte; a running write, a card's expert, an unknown extent = the file."""
    from types import SimpleNamespace as NS

    import torch

    gu, down = torch.arange(0, 48, dtype=torch.uint8), torch.arange(100, 116, dtype=torch.uint8)
    seq = {"q": 2}
    drv = NS(executor=NS(tables=NS(tier_of=np.array([[3, 0]]), cpu_row=np.array([[0, -1]]))), _row_backed=lambda l, r: True,
             store=NS(row_seq=lambda l, r: seq["q"], cpu={0: [NS(gu=gu, down=down)]}))
    places = lambda l, e: [(1000, 40, "gu", 0), (5000, 8, "gu", 40), (7000, 16, "down", 0)]
    ext = [(7, 5000, 8, 0), (7, 1000, 40, 8), (9, 7000, 16, 48)]                # the record: another order than the row
    src = RF.ram_source_of(drv, places)
    slot = torch.zeros(64, dtype=torch.uint8)
    assert src((0, 0), ext, slot.data_ptr())
    assert torch.equal(slot, torch.cat([gu[40:], gu[:40], down]))
    slot.zero_()
    assert not src((0, 1), ext, slot.data_ptr())                                # on a card
    seq["q"] = 3
    assert not src((0, 0), ext, slot.data_ptr()) and not bool(slot.any())       # a write is running
    seq["q"] = 2
    assert not src((0, 0), ext[:2] + [(9, 7001, 16, 48)], slot.data_ptr())
    n = iter([2, 4])
    drv.store.row_seq = lambda l, r: next(n)
    assert not src((0, 0), ext, slot.data_ptr())                                # written while it was copied: the file is read after it


def _fmt(monkeypatch):
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_expert_format as EF

    lay = {"w13": ("gu", 0, 12), "su13": ("gu", 12, 4), "w2": ("down", 0, 8)}
    monkeypatch.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_fields=lambda layer: lay)))


def _block(n=3):
    from types import SimpleNamespace as NS

    import torch

    f = lambda w, a: (torch.arange(n * w, dtype=torch.uint8) + a).reshape(n, w)
    return NS(w13=f(12, 0).view(torch.int16), su13=f(4, 100), w2=f(8, 150))


def test_a_cards_row_goes_into_the_cpu_row_field_by_field(monkeypatch):
    import torch

    _fmt(monkeypatch)
    b, gu, down = _block(), torch.zeros(16, dtype=torch.uint8), torch.full((10,), 7, dtype=torch.uint8)
    assert RF.row_to_ram(b, 1, 0, gu, down, None) is None
    assert torch.equal(gu, torch.cat([b.w13[1].view(torch.uint8), b.su13[1]])) and torch.equal(down[:8], b.w2[1]) and down[8:].eq(7).all()


def test_a_row_that_fails_half_way_is_waited_for(monkeypatch):
    """The lane answers that it failed, and the row is another expert's then: the fields that had begun are through before that."""
    import contextlib
    from types import SimpleNamespace as NS

    import torch

    _fmt(monkeypatch)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    b, waited = _block(), []
    b.w2 = b.w2[:, :4]
    with pytest.raises(ValueError, match="field w2: 4 B on the card, 8 B in the CPU row"):
        RF.row_to_ram(b, 1, 0, torch.zeros(16, dtype=torch.uint8), torch.zeros(10, dtype=torch.uint8), NS(synchronize=lambda: waited.append(True)))
    assert waited == [True]


def test_a_3080_answers_a_ram_out_command_with_the_rows_bytes(monkeypatch):
    """The lane end to end on CPU memory: post, the card's poll, the bytes at the CPU row of the cold file, nothing booked."""
    from types import SimpleNamespace as NS

    import torch

    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    _fmt(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    flat = torch.zeros(128, dtype=torch.uint8)
    offs = np.full((1, 2, 2), -1, np.int64)
    offs[0, 0], offs[0, 1] = (0, 16), (64, 80)
    share = NS(flat=flat, offs=offs, base_ptr=lambda: int(flat.data_ptr()), pinned=True)
    monkeypatch.setitem(PC.SHARE, "share", share)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)
    b = _block()
    data = NS(arenas=NS(blocks=[b]), mailbox=NS(codec=None), _shadow={}, _shadow_at={})
    ld = BP.PeerBufferLoader(data, board, 0, torch.zeros(8, dtype=torch.uint8))
    share.pinned = False                                                       # the HOST never pins the mapping as a whole (tausch5: 561 of 789 copies fell back)
    drv = NS(seat_of_tier={1: 0}, _bufswap=NS(board=board))
    row = NS(gu=flat[64:80], down=flat[80:90])
    job = RF.CardOut(drv)(0, 5, 1, 2, 1, row)
    assert job is not None and not job.done()
    ld.at_round()
    ld.at_round()
    assert job.done() and job.exception() is None and ld.ram_out == 1 and not data._shadow
    assert torch.equal(row.gu, torch.cat([b.w13[2].view(torch.uint8), b.su13[2]])) and torch.equal(row.down[:8], b.w2[2]) and not flat[:64].any()


def test_the_exchange_runs_on_the_cards_own_copies(monkeypatch):
    """The whole loop with ``out``: no checkpoint read; every copy is taken from the row the expert really has."""
    try:
        rig, reads = _rig(monkeypatch)
        took, wrong = [], []

        class Now:
            def done(self):
                return True

            def exception(self):
                return None

        def out(l, e, tier, slot, r, row):
            t = rig.d.executor.tables
            if (int(np.asarray(t.tier_of[l])[e]), int(np.asarray(t.slot_of[l])[e])) != (tier, slot):
                wrong.append((l, e, tier, slot))
            row.v = float(e)
            took.append((l, e, tier))
            return Now()

        rig.bx.__dict__["_ram_rf"] = RF.RamRefill(rig.d, read=lambda l, e, row: (reads.append((l, e)), setattr(row, "v", float(e))), out=out)
        rng = np.random.default_rng(3)
        for _ in range(4):
            rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
            _run(rig, 40)
        assert took and not wrong and not reads and BX.STATS["ram_demotes"] > 0 and BX.STATS["ram_outs"] > 0
    finally:
        DM._reset()


def test_a_row_a_demote_is_on_its_way_to_is_not_written(monkeypatch):
    """The loop test's finding (I3): between a demote's launch and its flip the tables call its CPU row free -- no copy may take it."""
    try:
        rig, _reads = _rig(monkeypatch)
        rf, T = rig.bx._ram_rf, np.asarray(rig.w.mirror.tier_of)
        rows = [int(r) for r in rig.d._spares(0, C, set())]
        if not rows:
            _run(rig, 60)
            rows = [int(r) for r in rig.d._spares(0, C, set())]
        e = int(np.nonzero(T[0] == P1)[0][0])
        rf.run.clear(), rf.done.clear()
        rig.d.holder.get(0, {}).clear()
        assert not rf.request(0, e, P1, T, taken=set(rows)) and not rf.run
        assert not rows or rf.request(0, e, P1, T)
    finally:
        DM._reset()


@pytest.mark.parametrize("pinned", [True, False])
def test_a_v100_answers_a_ram_out_command_only_for_the_expert_it_holds(monkeypatch, pinned):
    """``pinned`` False (FLLIPER_FORMHP_COLD_PIN_V100=0): the driver stages the copy, the bytes are the same. MUTANT (such a card has no way out: its experts were read from the checkpoint)."""
    from types import SimpleNamespace as NS

    import torch

    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    _fmt(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    flat = torch.zeros(64, dtype=torch.uint8)
    share = NS(flat=flat, offs=np.array([[[32, 48]]]), base_ptr=lambda: int(flat.data_ptr()), pinned=pinned)
    monkeypatch.setitem(PC.SHARE, "share", share)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)
    b = _block()
    ing = NS(dev=None, local_of=lambda L, e: 2 if e == 5 else None, x=NS(read_slot=lambda L, l: {f: getattr(b, f)[l] for f in ("w13", "su13", "w2")}))
    data = NS(_shadow={}, _shadow_at={})
    ld = BP.V100PayloadLoader(ing, board, 0, torch.zeros(8, dtype=torch.uint8), data=data)
    row = NS(gu=flat[32:48], down=flat[48:58])
    out = RF.CardOut(NS(seat_of_tier={4: 0}, _bufswap=NS(board=board)))
    good, bad = out(0, 5, 4, 2, 0, row), out(0, 6, 4, 2, 0, row)
    ld.at_round()
    ld.at_round()
    assert good.done() and good.exception() is None and bad.done() and bad.exception() is not None
    assert torch.equal(row.gu, torch.cat([b.w13[2].view(torch.uint8), b.su13[2]])) and torch.equal(row.down[:8], b.w2[2]) and not data._shadow
    if not pinned:
        assert LN.RING_RAM_IN in ld.loader.rings
        monkeypatch.setenv("FLLIPER_FORMHP_RAM_STAGED", "0")
        assert LN.RING_RAM_OUT not in BP.V100PayloadLoader(ing, board, 0, torch.zeros(8, dtype=torch.uint8), data=data).loader.rings


def _cold_file(monkeypatch, n=128):
    from types import SimpleNamespace as NS

    import torch

    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    _fmt(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    flat = torch.arange(n, dtype=torch.uint8)
    offs = np.full((1, 2, 2), -1, np.int64)
    offs[0, 0], offs[0, 1] = (0, 16), (64, 80)
    share = NS(flat=flat, offs=offs, base_ptr=lambda: int(flat.data_ptr()), pinned=True)
    monkeypatch.setitem(PC.SHARE, "share", share)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)
    rows = [NS(gu=flat[0:16], down=flat[16:26]), NS(gu=flat[64:80], down=flat[80:90])]
    host = _block()
    drv = NS(seat_of_tier={1: 0, 4: 0}, _bufswap=NS(board=board), _row_backed=lambda l, r: True, store=NS(cpu={0: rows}, host=NS(blocks=[host])))
    return flat, share, board, drv, host


def _is_row(get, flat, at):
    import torch

    return (torch.equal(get("w13").reshape(-1).view(torch.uint8), flat[at:at + 12]) and torch.equal(get("su13").reshape(-1), flat[at + 12:at + 16])
            and torch.equal(get("w2").reshape(-1), flat[at + 16:at + 24]))


def test_a_cpu_row_goes_straight_into_the_5090s_and_a_3080s_row(monkeypatch):
    from types import SimpleNamespace as NS

    import torch

    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    flat, _share, board, drv, host = _cold_file(monkeypatch)
    way = RF.CardIn(drv)
    assert way.way(0, 0, 1) and way.way(0, 1, 1) and not way.way(0, 1, -1)
    before = host.w13[0].clone()
    assert way.land(0, 5, 0, 1, 2) == ("host", None)
    assert _is_row(lambda f: getattr(host, f)[2], flat, 64) and torch.equal(host.w13[0], before)
    b = _block()
    data = NS(arenas=NS(blocks=[b]), mailbox=NS(codec=None), _shadow={}, _shadow_at={})
    ld = BP.PeerBufferLoader(data, board, 0, torch.zeros(8, dtype=torch.uint8))
    kind, seat, seq = way.land(0, 5, 1, 1, 2)
    ld.at_round()
    ld.at_round()
    assert kind == "peer" and board.status(seat, seq)[0] == 1 and _is_row(lambda f: getattr(b, f)[2], flat, 64)
    assert data._shadow, "booked like a load from the ring: the switch flips onto it"
    way.bad.add(1)
    assert not way.way(0, 1, 1)
    monkeypatch.setenv("FLLIPER_FORMHP_RAM_IN", "0")
    assert not RF.CardIn(drv).way(0, 0, 1)


def test_a_cpu_row_goes_straight_into_a_v100s_slot(monkeypatch):
    from types import SimpleNamespace as NS

    import torch

    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    flat, _share, board, drv, _host = _cold_file(monkeypatch)
    b, got = _block(), []
    x = NS(read_slot=lambda L, l: {f: getattr(b, f)[l] for f in ("w13", "su13", "w2")})
    ing = NS(dev=None, local_of=lambda L, e: None, x=x, _land=lambda L, e, rec, slot=None, stream=None: got.append((L, e, slot, rec)))
    ld = BP.V100PayloadLoader(ing, board, 0, torch.zeros(8, dtype=torch.uint8), data=None)
    _k, seat, seq = RF.CardIn(drv).land(0, 5, 4, 1, 2)
    ld.at_round()
    ld.at_round()
    (L, e, slot, rec), = got
    assert (L, e, slot) == (0, 5, 2) and board.status(seat, seq)[0] == 1 and _is_row(lambda f: rec[f], flat, 64) and rec["w13"].dtype == torch.int16


def test_a_finished_copy_flips_at_its_own_boundary(monkeypatch):
    try:
        rig, _reads = _rig(monkeypatch)
        BX.STATS["ram_demotes_at_once"] = 0
        rng = np.random.default_rng(11)
        for _ in range(4):
            _forget_copies(rig)
            rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
            _run(rig, 40)
        assert BX.STATS["ram_demotes_at_once"] > 0, rig.bx.line()
    finally:
        DM._reset()


def test_an_idle_server_goes_on_scanning_after_the_last_round(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(BX.time, "monotonic", lambda: now[0])
    ok = BX.BufSwapHost._tick_scan_ok
    from types import SimpleNamespace as NS

    bx = NS(after_launch_on=True, _round_scanned=True, _round_t=100.0, _ram_on=lambda: True)
    assert not ok(bx)                                       # a running decode: the round's one scan
    now[0] += 0.2
    assert not ok(bx)
    now[0] += 0.3
    assert ok(bx) and not ok(bx)                            # idle: one, then the next after IDLE_STEP_S
    now[0] += BX.IDLE_STEP_S + 0.01
    assert ok(bx)


def test_two_cards_of_a_layer_exchange_in_the_same_scan(monkeypatch):
    try:
        rig, _reads = _rig(monkeypatch)
        rng, both = np.random.default_rng(5), 0
        for _ in range(4):
            rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
            for _i in range(40):
                _run(rig, 1)
                per = {}
                for f in rig.bx.flights:
                    for m in f.moves:
                        if int(m[2]) == C:
                            per.setdefault(int(m[0]), set()).add(int(m[4]))
                        elif int(m[4]) == C:
                            per.setdefault(int(m[0]), set()).add(int(m[2]))
                both += any(len(v) > 1 for v in per.values())
        assert both > 0 and BX.STATS["ram_promotes"] > 0
    finally:
        DM._reset()


def test_the_recent_looks_decide_not_the_long_heat(monkeypatch):
    """A new topic: the experts in RAM were never hot, the cards' experts were -- with Basalt's counters the new ones go up at once."""
    from types import SimpleNamespace as NS

    from flliper.srt.layers.moe import formhp_promo as PM

    try:
        rig, _reads = _rig(monkeypatch)
        T0 = np.array(rig.w.mirror.tier_of)
        rig.heat[:] = np.where(T0 == C, 1.0, 1000.0)                            # the old topic sits on the cards
        _run(rig, 30)
        assert BX.STATS["ram_promotes"] == 0
        looks = np.where(T0 == C, 9.0, 0.0)
        real = BX.BufSwapHost._ram_looks
        monkeypatch.setattr(BX.BufSwapHost, "_ram_looks", lambda self, shape: looks)
        for _ in range(60):                                                     # (the scan sleeps while nothing changed: a live heat always moves)
            rig.heat += 1e-6
            _run(rig, 1)
        assert BX.STATS["ram_promotes"] > 0
        monkeypatch.setattr(BX.BufSwapHost, "_ram_looks", real)
        monkeypatch.setattr(PM, "counters_of", lambda ex: NS(looks=looks))
        assert np.array_equal(rig.bx._ram_looks(rig.heat.shape), looks)
        monkeypatch.setenv("FLLIPER_FORMHP_RAM_LOOKS", "0")
        assert rig.bx._ram_looks(rig.heat.shape) is None
    finally:
        DM._reset()


def test_a_decode_rounds_tick_is_never_idle(monkeypatch):
    now = [100.0]
    try:
        rig, _reads = _rig(monkeypatch)
        monkeypatch.setattr(BX.time, "monotonic", lambda: now[0])
        bx = rig.bx
        bx.after_launch_on, bx._round_scanned, bx._round_t = True, True, 100.0
        now[0] += 5.0                                       # a long prefill: no replay tick for seconds, then the decode goes on
        rig.d._run_tick = True
        bx._tick()
        assert bx._round_t == now[0]
        rig.d._run_tick, bx._round_scanned = False, True    # the same round's next tick (main-1224: a RUN's own tick is a round of its own and scans, qwen-uebertrag-1223 q1)
        bx._ram_refill()
        assert bx._ram_on() and not bx._tick_scan_ok()
    finally:
        DM._reset()


def test_the_first_scan_after_a_prompt_ranks_by_the_prompt(monkeypatch):
    from types import SimpleNamespace as NS

    from flliper.srt.layers.moe import formhp_promo as PM

    monkeypatch.delenv("FLLIPER_FORMHP_RAM_LOOKS", raising=False)
    T = np.zeros((1, 40), np.int64)
    T[0, 20:] = C
    ex = NS(L=1, E=40, tables=NS(tier_of=T))
    ex._promo = PM.Counters(1, 40, 10)
    ex._promo.looks[0, 3] = 9.0
    row = np.zeros(40)
    row[25] = 600.0
    row[:9] = 600.0
    PM.note_prompt(ex, 0, row)
    lk = BX.BufSwapHost._ram_looks(NS(drv=NS(executor=ex)), (1, 40))      # no answer round has been counted yet
    assert lk is not None and lk[0, 25] >= BX.RAM_MARGIN_LOOKS + lk[0, 15] and "_prompt_hist" not in ex.__dict__


# --------------------------------------------------------------------------- nemochonk-422b-1224: the exchange goes on between the chunks of a prompt (the 422B's start command)
def _prompt(monkeypatch, on):
    rig, reads = _rig(monkeypatch)
    rig.bx.prefill_xchg = on
    monkeypatch.setattr(BX, "_prefill_open", lambda: True)
    monkeypatch.setattr(type(rig.d), "_run_tick", False, raising=False)
    rig.d._run_tick = False
    return rig, reads


def _chunks(rig, n):
    """``n`` boundaries between two passes: the driver's own tick, no decode round."""
    for _ in range(n):
        rig.heat += 1e-6
        rig.boundary()
        rig.check()
        time.sleep(0.002)


def test_a_long_prompt_brings_its_experts_onto_the_partner_cards_and_leaves_the_5090_alone(monkeypatch):
    try:
        rig, _reads = _prompt(monkeypatch, True)
        T0 = np.asarray(rig.w.mirror.tier_of).copy()
        hot = [(l, next(e for e in range(rig.E) if int(T0[l, e]) == C)) for l in range(rig.L)]
        for l, e in hot:
            rig.heat[l, e] = 500.0
        _chunks(rig, 60)
        T = np.asarray(rig.w.mirror.tier_of)
        assert all(int(T[l, e]) in (P1, P2) for l, e in hot), (rig.bx.line(), [int(T[l, e]) for l, e in hot])
        assert np.array_equal(T == H, T0 == H), "the exchange touched the 5090's rows inside a prompt"
        assert BX.STATS.get("prefill_xchg_switches", 0) >= 1 and BX.STATS["ram_demotes"] >= 1
    finally:
        DM._reset()


def test_without_the_switch_a_prompt_moves_nobody(monkeypatch):
    """The other models: the exchange in the decode only."""
    try:
        assert BX.BufSwapHost.__init__ and os.environ.get("FLLIPER_FORMHP_BUFSWAP_PREFILL_XCHG") is None
        rig, _reads = _prompt(monkeypatch, False)
        T0 = np.asarray(rig.w.mirror.tier_of).copy()
        hot = next(e for e in range(rig.E) if int(T0[0, e]) == C)
        rig.heat[0, hot] = 500.0
        n0 = BX.STATS.get("ram_promotes", 0)
        _chunks(rig, 30)
        assert BX.STATS.get("ram_promotes", 0) == n0 and int(np.asarray(rig.w.mirror.tier_of)[0, hot]) == C
    finally:
        DM._reset()


def test_between_two_chunks_nothing_moves_before_the_5090_is_through_with_the_pass(monkeypatch):
    """MUTANT: the RAM row an expert left was free at once -- the 5090 could still be reading it for the last window of the chunk before."""
    try:
        rig, _reads = _prompt(monkeypatch, True)
        seen = []
        for name in ("_settle_pass", "_ram_demote_ready", "switch", "exchange_now"):
            real = getattr(BX.BufSwapHost, name)
            monkeypatch.setattr(BX.BufSwapHost, name, lambda self, *a, _n=name, _r=real, **k: (seen.append(_n), _r(self, *a, **k))[1])
        rig.heat[0, next(e for e in range(rig.E) if int(np.asarray(rig.w.mirror.tier_of)[0, e]) == C)] = 500.0
        _chunks(rig, 4)
        assert seen[0] == "_settle_pass" and "exchange_now" in seen
        for i, n in enumerate(seen):
            if n == "_settle_pass" and i + 1 < len(seen):
                assert seen[i + 1] in ("_ram_demote_ready", "switch", "exchange_now")
        import torch

        done = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: type("S", (), {"synchronize": lambda self: done.append(1)})())
        rig.bx._settle_pass()
        assert done == [1] and BX.STATS["prefill_settle_ms_sum"] >= 0.0
    finally:
        DM._reset()
