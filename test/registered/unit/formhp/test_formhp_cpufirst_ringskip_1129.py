# SPDX-License-Identifier: Apache-2.0
"""(377) formhp-cpufirst-ringskip-1129: a CPU expert whose record is still being read does not close the card for the rest of the scan (CPU only, plain pytest).

THE METAL (boot ..._1b794ae832_1129_205834.D.log, image Z1E19, the warm phases' eight seats). "FORMHP-ROOM-HANDBACK GATE ... closed ...
lent_back=144/529", then "FORMHP-PLATZ ... 0:5090[... ist=4146 soll=4099] ... 4:p3[... ist=2862 soll=3294] cpu[ist=385 ...]": 385 experts on the CPU tier beside
432 free rows of the second V100 -- and seven seconds later "cpu[ist=341": 44 experts in 7 s (the lane has 128 slots; "FORMHP-BUFSWAP ... ring_waits" grows by
3800-7200 per minute).

WHY. ``BufSwapHost.cpu_first_now`` gives every CPU expert a load into a spare row of a partner card. ``_launch`` returns None for a full lane AND for a record that
is not in the card's ring yet (it starts that record's read in the background, formhp-xchg-ringwait-1120) -- and the scan took every None as "the lane is full":
the card was closed for the rest of the scan. A CPU expert's record is seldom in the ring, so one read started per boundary.

Pinned here (the rig of test_formhp_bufswap_integration_1120: the real driver / executor / lane boards, a ring that needs a read first):
  * the wall: with the switch off ONE scan starts the read of one record per card;
  * (377): one scan starts the reads of every CPU expert that has a spare home, nothing is posted or reserved meanwhile, and the CPU tier is empty after the reads;
  * the order is kept: the hottest expert of a layer still takes the first spare row once its record is there;
  * a FULL LANE still closes the card (no scan over a lane that takes nothing), and ``_launch`` names its reason.

Fremdprojekte: none taken -- a condition in this tree's own scan."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_ringskip_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IT = _sibling("test_formhp_bufswap_integration_1120")     # Rig, BX, the tier codes
BX, C, H = IT.BX, IT.C, IT.H
from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402


class _Reads:
    """The rings' background reads: a record is in ITS ring ``delay`` questions after its read was started there (the real FormStore.ready_or_prefetch contract:
    False = the read runs, come back). Each ring counts for itself -- a 3080 loads the Marlin record, a V100 the 1Cat record of the same expert."""

    def __init__(self, rig, delay=2):
        self.asked, self.delay, self.scan = {}, int(delay), []
        for rid, ring in rig.rings.items():
            ring.ready_or_prefetch = (lambda keys, _r=None, _rid=rid: self._ask(_rid, keys))

    def _ask(self, rid, keys):
        ok = True
        for k in keys:
            k = (int(k[0]), int(k[1]))
            n = self.asked[(rid, k)] = self.asked.get((rid, k), 0) + 1
            self.scan.append(k)
            if n < self.delay:
                ok = False
        return ok


def _rig(monkeypatch, **kw):
    rig = IT.Rig(monkeypatch, plan_thread=False, **kw)
    monkeypatch.setattr(rig.bx, "plan", lambda *a, **k: 0)        # no Soll, no chain: only the CPU-first path
    rig.bx.cpu_first_budget_s = 0.0                               # (the scan's time budget is not the subject here)
    return rig


def _cpu(rig):
    T = np.asarray(rig.w.mirror.tier_of)
    return {(int(l), int(e)) for l in range(rig.L) for e in range(rig.E) if int(T[l, e]) == C}


def test_the_switch_is_on_from_the_factory(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_BUFSWAP_CPU_FIRST_RING_SKIP", raising=False)
    rig = _rig(monkeypatch)
    assert rig.bx.cpu_first_ring_skip is True and rig.bx._launch_miss == ""
    rig.finish()


def test_metal_with_the_old_rule_one_scan_starts_one_read_per_card(monkeypatch):
    """The wall: every CPU expert has a spare home (the premise of test_72), the ring needs a read -- the first expert's None closes its card for the scan."""
    rig = _rig(monkeypatch)
    rig.bx.cpu_first_ring_skip = False
    cpu0 = _cpu(rig)
    assert len(cpu0) == 4 * rig.L
    rd = _Reads(rig)
    assert rig.bx.cpu_first_now() == 0
    assert len(set(rd.scan)) <= 2, f"the old rule started {len(set(rd.scan))} reads in one scan (two cards: at most two)"
    assert len(set(rd.scan)) < len(cpu0)
    assert not rig.bx.flights and rig.bx._launch_miss == "ring"
    rig.finish()


def test_one_scan_starts_the_read_of_every_cpu_expert_that_has_a_spare_home(monkeypatch):
    rig = _rig(monkeypatch)
    cpu0 = _cpu(rig)
    rd = _Reads(rig)
    s0, w0 = BX.STATS.get("cpu_first_ring_skips", 0), BX.STATS.get("ring_waits", 0)
    leases0 = sum(r.leases for r in rig.rings.values())
    assert rig.bx.cpu_first_now() == 0, "nothing is in the ring yet: nothing can be launched"
    assert set(rd.scan) == cpu0, f"reads started for {sorted(set(rd.scan))}, CPU experts {sorted(cpu0)}"
    assert BX.STATS["cpu_first_ring_skips"] - s0 == len(cpu0) and BX.STATS["ring_waits"] - w0 == len(cpu0)
    assert rig.bx._cpu_waiting == len(cpu0), "the experts on their way are counted: the executor wakes itself for them"
    assert not rig.bx.flights and sum(r.leases for r in rig.rings.values()) == leases0, "a waiting expert posts nothing and reserves no row"
    rig.finish()


def test_the_cpu_tier_is_empty_after_the_reads_and_sooner_than_with_the_old_rule(monkeypatch):
    def boundaries(skip):
        rig = _rig(monkeypatch)
        rig.bx.cpu_first_ring_skip = skip
        _Reads(rig)
        n = 0
        while _cpu(rig) and n < 200:
            rig.boundary()
            n += 1
        assert not _cpu(rig), f"CPU experts remained beside free partner homes (skip={skip})"
        rig.finish()
        return n

    new, old = boundaries(True), boundaries(False)
    assert new < old, f"(377) needed {new} boundaries, the old rule {old}"


def test_the_hottest_expert_still_takes_the_first_spare_row(monkeypatch):
    """DANGER DIRECTION: a waiting expert's row must not go to a colder one -- once the records are there, the flights' (expert, row) pairs of a (layer, card) are
    the pairs the old rule builds: experts by falling heat onto the spare rows in their order."""
    rig = _rig(monkeypatch)
    rd = _Reads(rig, delay=2)
    assert rig.bx.cpu_first_now() == 0           # the reads start
    rd.delay = 0                                  # ... and are all there
    assert rig.bx.cpu_first_now() == len(_cpu(rig))
    by = {}
    for f in rig.bx.flights:
        for l, e, _st, _sa, dt, da in f.moves:
            by.setdefault((int(l), int(dt)), []).append((int(e), int(da)))
    assert by
    for (l, _tier), pairs in by.items():
        heats = [float(rig.heat[l, e]) for e, _r in pairs]
        assert heats == sorted(heats, reverse=True), f"layer {l}: the loads are not in the order of the heat: {pairs} {heats}"
    hot_first = {}
    for (l, tier), pairs in sorted(by.items(), key=lambda kv: kv[0][1]):
        hot_first.setdefault(l, pairs[0][0])
    for l, e in hot_first.items():
        cpu_l = [x for (ll, x) in _cpu(rig) if ll == l]
        assert float(rig.heat[l, e]) == max(float(rig.heat[l, x]) for x in cpu_l), f"layer {l}: the first row of the fastest card did not go to the hottest CPU expert"
    rig.settle()
    assert not _cpu(rig)
    rig.finish()


def test_a_full_lane_still_closes_the_card(monkeypatch):
    """One slot per lane: the first load of a card takes it, the second finds the board full -- no further launch is tried on that card in this scan."""
    rig = _rig(monkeypatch, lane_cap=1)
    cpu0 = _cpu(rig)
    b0, s0 = BX.STATS["board_full"], BX.STATS.get("cpu_first_ring_skips", 0)
    n = rig.bx.cpu_first_now()
    assert 1 <= n <= 2, f"{n} loads went out over lanes of one slot (two cards)"
    assert BX.STATS["board_full"] - b0 == n, "each card was asked once more after its slot was taken, then closed"
    assert BX.STATS.get("cpu_first_ring_skips", 0) == s0 and rig.bx._launch_miss == "board"
    assert rig.bx._cpu_waiting >= 1, "the experts that found the lane full are counted as waiting"
    rig.settle()
    assert not _cpu(rig), "over lanes of one slot the CPU tier still empties, one load per card and boundary"
    rig.finish()


def test_launch_names_its_reason(monkeypatch):
    rig = _rig(monkeypatch)
    tiers = [H] + rig.bx._partner_tiers()
    cr = np.asarray(rig.d.executor.tables.cpu_row)
    (l, e) = sorted(_cpu(rig))[0]
    row = rig.bx._spare_rows(l, tiers[1], np.asarray(rig.w.mirror.tier_of), np.asarray(rig.w.mirror.slot_of), rig.bx.reserved())[0]
    g = BS.Group(layer=l, moves=[BS.Move(l, e, BS.CPU, BS.NO_ROW, 1, int(row))], heat=0.0)
    rd = _Reads(rig, delay=2)
    assert rig.bx._launch(g, tiers, cr) is None and rig.bx._launch_miss == "ring"
    rd.delay = 0
    f = rig.bx._launch(g, tiers, cr)
    assert f is not None and rig.bx._launch_miss == ""
    rig.bx.flights.append(f)
    rig.settle()
    rig.finish()
