# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: a partner row a switch vacated is not
loaded by the partner itself before the partner acked that switch.

The gap (read from the code, not observed): the host launches one round ahead of the cards, so the scan behind a switch runs while round R -- the last reader of the
vacated rows -- may still be on the cards. The 5090's own copies wait for R on the device. The 3080's load thread (a record from system RAM) runs beside the rounds
and waits for the last flip the 3080 APPLIED: a load for a freshly vacated row, posted before the record is applied, overwrites a row R still reads.

The rig is the integration rig (real executor, real driver, real KV world) with cards that hold their own copy of the map and apply a record LATE: their load thread
polls first, then comes their round boundary.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "0")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location("vac_" + name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NHM = _sibling("test_formhp_nohalt_1120")      # Cards: ONE record outstanding, their own copy of the map
RG = NHM.RG
H, P1, P2, C = RG.H, RG.P1, RG.P2, RG.C
_reset = RG._reset


class LateRig:
    """The rig whose cards apply a record one boundary after the host's flip, behind their load thread's poll."""

    def __init__(self, monkeypatch):
        rig = self.rig = RG.Rig(monkeypatch, plan_thread=False, xchg=True, peer_latency=1)
        self.cards = rig.d.control = NHM.Cards(rig.w.live)
        self.overwritten = []
        land0, pump0, send0 = rig.peer_land, rig.pump, self.cards.send

        def send(cells, fp, kind=None, job=None, stamp=0):
            rig.records.append((len(cells), kind, job))          # the rig counts one record a switch
            return send0(cells, fp, kind=kind, job=job, stamp=stamp)

        self.cards.send = send

        def peer_land(seat, l, e, row):
            tier = P1 if seat == 0 else P2
            occ = np.nonzero((self.cards.T[l] == tier) & (self.cards.S[l] == row))[0]
            if len(occ) and int(occ[0]) != int(e):
                self.overwritten.append((int(tier), int(l), int(row), int(occ[0]), int(e)))
            return land0(seat, l, e, row)

        def pump():
            pump0()                              # the devices: copies land, the load threads poll ...
            self.cards.boundary(0)               # ... then the cards' round boundary: the record of the flip before is applied and acked

        rig.peer_land, rig.pump = peer_land, pump

    def shifts(self, n=6):
        """Heat shifts that push experts through the buffer rows of both partners, with experts waiting on the CPU tier for a home."""
        rng = np.random.default_rng(3)
        rig = self.rig
        for _ in range(n):
            for l in range(rig.L):
                rig.heat[l] = rng.permutation(np.linspace(0.5, 30.0, rig.E))
            rig.run(10)


def test_no_partner_row_is_loaded_while_the_card_still_routes_its_old_expert(monkeypatch):
    t = LateRig(monkeypatch)
    t.shifts()
    assert not t.overwritten, f"(tier, layer, row, expert still routed there, expert loaded) {t.overwritten[:4]}"
    assert BX.STATS.get("launch_vacated_waits", 0) > 0          # the premise: a load was due for such a row
    t.rig.settle()
    want = RG._by_heat_target(t.rig)
    assert RG._on_host(t.rig) == {k for k, tier in want.items() if tier == H}      # the wait costs no move: the heat order is reached
    assert not (np.asarray(t.rig.w.mirror.tier_of) == C).any()
    t.rig.finish()


def test_mutant_without_the_lock_a_load_overwrites_a_row_the_card_still_reads(monkeypatch):
    monkeypatch.setattr(SC.CascadeSwapDriver, "vacated_unsettled", lambda self, tier, layer, row: False)
    t = LateRig(monkeypatch)
    t.shifts()
    assert t.overwritten


def _drv(acked):
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.control = SimpleNamespace(n_sent=7, acked=lambda: acked[0])
    return d


def test_the_lock_ends_with_the_ack_or_with_the_next_record(monkeypatch):
    acked = [False]
    d = _drv(acked)
    d._note_vacated(SimpleNamespace(moves=[(0, 5, P1, 3, H, 9), (0, 6, H, 9, P1, 4), (1, 7, C, 2, P2, 1)]))
    assert d.vacated_unsettled(P1, 0, 3)                                 # the row expert 5 left on the partner
    assert not d.vacated_unsettled(P1, 0, 4) and not d.vacated_unsettled(P1, 1, 3)
    assert not d.vacated_unsettled(H, 0, 9) and not d.vacated_unsettled(C, 1, 2)   # the 5090's copies order themselves; a CPU row is no card's
    acked[0] = True
    assert not d.vacated_unsettled(P1, 0, 3) and d._vacated is None
    acked[0] = False
    d._note_vacated(SimpleNamespace(moves=[(0, 5, P1, 3, H, 9)]))
    d.control.n_sent = 8                                                  # a later record went out: ``send`` had this one's acks
    assert not d.vacated_unsettled(P1, 0, 3)


def test_a_card_to_card_move_is_not_held(monkeypatch):
    """The 5090 <-> 3080 copies of the exchange wait for round R on the device (formhp_swap_engine.submit_moves_async): the lock must not slow them."""
    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    asked, posted = [], []
    bx.drv = SimpleNamespace(seat_of_tier={P1: 0}, vacated_unsettled=lambda *a: asked.append(a) or True)
    bx.v100, bx.next_gid, bx._launch_miss = set(), 1, ""
    bx.board = SimpleNamespace(free_slots=lambda s: 8, post=lambda s, its: posted.append((s, its)) or [1])
    bx.ring_wait = False
    bx.host_land = lambda *a: None
    batch = SimpleNamespace(add=lambda *a: posted.append(a))
    monkeypatch.setattr(bx, "_p2p_ctx", lambda: (SimpleNamespace(has_seat=lambda s: True), {}), raising=False)
    monkeypatch.setattr(bx, "_p2p_batch_now", lambda ctx: batch, raising=False)
    BS = BX.BS
    g = BS.Group(layer=0, moves=[BS.Move(0, 6, 0, 9, 1, 3)], heat=1.0)   # 5090 -> 3080, card to card
    f = BX.BufSwapHost._launch(bx, g, [H, P1], np.zeros((1, 12), np.int64))
    assert f is not None and not asked and len(posted) == 1
    g = BS.Group(layer=0, moves=[BS.Move(0, 5, BS.CPU, BS.NO_ROW, 1, 3)], heat=1.0)   # system RAM -> the same 3080 row, by the 3080's own thread
    assert BX.BufSwapHost._launch(bx, g, [H, P1], np.zeros((1, 12), np.int64)) is None
    assert bx._launch_miss == "vacated" and asked == [(P1, 0, 3)] and len(posted) == 1
