# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (r2a): a card with NO unoccupied row whose coldest
expert no slower card can take sends that expert DOWN to its OWN standby CPU row when the row holds its bytes -- zero-copy (the commit flips the
cell onto the row, no byte moves) -- and the card has its buffer row again; the exchange fills it at the next boundaries.

Device 20.12.2026 (1-Mio. operation c20bfdd17a): "FORMHP-BUFSWAP ... loads_host=0 loads_peer=0 ... xchg_no_buffer=18984 ...
cells_no_row=140/140" -- every card full, not one move in 40 minutes.

On the REAL executor + the REAL CascadeSwapDriver pieces of test_formhp_bufswap_integration_1120 (CPU stand-ins): (1) every card full, the 5090's
coldest expert with a backed standby row -> ONE demote flight (no load) -> ONE flip whose cell is (layer, expert, CPU, no slot, row) with the expert
in job.zero_copy; the expert's home is that row afterwards and its bytes are there (I3); (2) without a standby row: nothing moves, counted
(xchg_demote_no_standby, xchg_no_buffer) as before; (3) bufswap_flip refuses a CPU destination that is not the expert's backed standby (named);
(4) FLLIPER_FORMHP_BUFSWAP_DEMOTE=0 switches it off. MUTANT (by hand): _demote_target ignoring the holder -> (3)'s refusal; the flip without the CPU
cell form -> the commit writes slot = row on the CPU tier (the cell check of (1)).
"""

from __future__ import annotations

import numpy as np
import pytest

import test_formhp_bufswap_integration_1120 as BI
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

BX, SC, ke = BI.BX, BI.SC, BI.ke
H, P1, P2, C = BI.H, BI.P1, BI.P2, BI.C


def _reset():
    ke.set_boot_tokens(None)
    ke.install(None)
    for key in list(BX.STATS):
        v = BX.STATS[key]
        BX.STATS[key] = 0.0 if isinstance(v, float) else (0 if isinstance(v, int) else v)


def _full(monkeypatch, rig):
    """Every CARD full (no unoccupied row on the 5090, the 3080, the V100); the CPU tier's spare rows as they are."""
    real_spares, real_cap = SC.CascadeSwapDriver._spares, SC.CascadeSwapDriver._cap
    occ = lambda l, tier: int(np.count_nonzero(np.asarray(rig.d.executor.tables.tier_of)[int(l)] == int(tier)))  # noqa: E731
    monkeypatch.setattr(SC.CascadeSwapDriver, "_cap", lambda self_, l, tier: occ(l, tier) if int(tier) != C else real_cap(self_, l, tier))
    monkeypatch.setattr(SC.CascadeSwapDriver, "_spares",
                        lambda self_, l, tier, taken=None: [] if int(tier) != C else real_spares(self_, l, tier, taken))
    monkeypatch.setattr(BX.BufSwapHost, "_no_row_anywhere", lambda self_, T0: False)


def _standby(rig, l):
    """The coldest 5090 expert of layer ``l`` and its standby CPU row holding its bytes (the KV world seeds rows 3 + e with the 5090 experts'
    copies and names them in the shared holder -- what the room copy / the KV ladder leave). -> (expert, row)."""
    T = np.asarray(rig.w.mirror.tier_of)
    on_h = [e for e in range(rig.E) if int(T[l, e]) == H]
    cold = min(on_h, key=lambda e: (float(rig.heat[l, e]), e))
    hold = rig.d.holder.setdefault(l, {})
    r = next((int(rr) for rr, ee in hold.items() if int(ee) == int(cold)), None)
    if r is None:
        r = int(rig.d._spares(l, C, set())[0])
        rig.w.store.cpu[l][r].v = float(cold)
        hold[r] = int(cold)
    assert rig.w.store.cpu[l][r].v == float(cold)
    return cold, r


def test_r2a_a_full_card_demotes_its_coldest_expert_onto_its_standby_row_zero_copy(monkeypatch):
    _reset()
    try:
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()
        _full(monkeypatch, rig)
        l = 0
        cold, r = _standby(rig, l)
        flips = []
        real_flip = SC.CascadeSwapDriver.bufswap_flip

        def spy(self_, moves, **kw):
            ok = real_flip(self_, moves, **kw)
            if ok:
                flips.append((list(moves), np.asarray(self_.job.ring_cells).tolist(), set(self_.job.zero_copy)))
            return ok

        monkeypatch.setattr(SC.CascadeSwapDriver, "bufswap_flip", spy)
        rig.heat[l, 7] = 50.0                        # a hot expert below the 5090: the 5090 is full, the scan reaches the restore branch
        for _ in range(BX.XCHG_EXACT_EVERY + 6):
            rig.heat += 1e-6
            rig.boundary()
        assert BX.STATS["xchg_demotes"] >= 1, rig.bx.line()
        # every layer of the rig is full and gives its coldest, often in the same flip; which layer stands first is where the last scan had stopped (formhp-xchg-rotate-1120: ``_xchg_l0``), no matter here
        dem = [f for f in flips if any(int(m[4]) == C and int(m[0]) == l for m in f[0])]
        assert dem, flips
        moves, cells, zc = dem[0]
        m = next(m for m in moves if int(m[4]) == C and int(m[0]) == l)
        assert (int(m[0]), int(m[1]), int(m[5])) == (l, cold, r) and int(m[2]) == H
        assert [l, cold, C, -1, r] in [list(map(int, c[:2])) + [int(c[2]), -1 if int(c[3]) < 0 else int(c[3]), int(c[4])] for c in cells]
        assert (l, cold) in zc
        T, CR = np.asarray(rig.w.mirror.tier_of), np.asarray(rig.w.mirror.cpu_row)
        assert int(T[l, cold]) == C and int(CR[l, cold]) == r                 # the expert's home is its standby row now
        assert rig.d.holder.get(l, {}).get(r) == cold                          # zero-copy: the claim stays (the bytes are its)
        rig.check()
    finally:
        _reset()


def test_r2a_without_a_standby_row_nothing_moves_and_it_is_counted(monkeypatch):
    _reset()
    try:
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()
        _full(monkeypatch, rig)
        for l in range(rig.L):
            rig.d.holder.get(l, {}).clear()          # no standby row anywhere
        placed = np.asarray(rig.w.mirror.tier_of).copy()
        rig.heat[:, 7] = 50.0
        for _ in range(BX.XCHG_EXACT_EVERY + 6):
            rig.heat += 1e-6
            rig.boundary()
        assert BX.STATS["xchg_demotes"] == 0 and BX.STATS["xchg_demote_no_standby"] > 0 and BX.STATS["xchg_no_buffer"] > 0
        assert np.array_equal(placed, np.asarray(rig.w.mirror.tier_of))
    finally:
        _reset()


def test_r2a_the_flip_refuses_a_cpu_destination_that_is_no_backed_standby_of_the_expert(monkeypatch):
    _reset()
    try:
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()
        l = 0
        T = np.asarray(rig.w.mirror.tier_of)
        e = next(e for e in range(rig.E) if int(T[l, e]) == H)
        r = int(rig.d._spares(l, C, set())[0])
        rig.d.holder.get(l, {}).pop(r, None)
        mv = [(l, e, H, int(np.asarray(rig.w.mirror.slot_of)[l, e]), C, r)]
        n0 = rig.d.skips.get("bufswap_flip_cpu_unbacked", 0)
        assert SC.CascadeSwapDriver.bufswap_flip(rig.d, mv) is False
        assert rig.d.skips.get("bufswap_flip_cpu_unbacked", 0) == n0 + 1 and rig.d.job is None
    finally:
        _reset()


def test_r2a_the_switch_turns_the_demote_off(monkeypatch):
    _reset()
    try:
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_DEMOTE", "0")
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()
        _full(monkeypatch, rig)
        _standby(rig, 0)
        rig.heat[0, 7] = 50.0
        for _ in range(BX.XCHG_EXACT_EVERY + 6):
            rig.heat += 1e-6
            rig.boundary()
        assert BX.STATS["xchg_demotes"] == 0
    finally:
        _reset()
