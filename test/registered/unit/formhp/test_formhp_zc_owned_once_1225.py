# SPDX-License-Identifier: Apache-2.0
"""Who computes which lookup of a window of up to 64 rows while the 3080s take part in the CPU tier (FORMHP-ZC): each of them by exactly one card, with the expert that is in the row and with the scale he
has there -- across switches between the cards, experts that leave host RAM and come back, rows that get other bytes, new plans, a prompt's wide pass in between, a card that was armed for another number of
rows and has to start over.

What is real: the host's window program (split, request, door, collect), both 3080 runtimes on their threads (the armed round and Python's loop behind it), the control channel, the exchange windows, the zero-
copy tables, plan, board and ring on both sides. The experts are exact integers and are read BY ROW, a CPU row holds them divided by its scale: an expert nobody computes, one computed twice, from a row that
holds somebody else by now or with that one's scale is a wrong sum, and every sum is compared with the dense reference. Beside it every way counts the lookups it computed.

What is not: time on a card. Everything the 5090 does happens at once here, so who overtakes whom between two streams is not seen (test_formhp_zc_plan_order_1225, test_formhp_land_order_1225)."""

from __future__ import annotations

import os
import random
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", "1")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_construct_wp11b as cw  # noqa: E402
import test_formhp_peerpipe_1026 as pp  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as A  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

L, E, K = kit.L, kit.E, kit.K
R = 12                                   # CPU rows a layer: three hold a CPU expert at the start, the others are free
CARDS = (TIER_HOST, TIER_PEER1, TIER_PEER2)
SCALES = (0.5, 1.0, 2.0, 4.0)
psim, fabric_window_pointers = pp.psim, pp.fabric_window_pointers


class Share:
    """The arithmetic of a zero-copy share: the row's bytes times the scale THIS card's table names for it."""

    def _of(self, layer, h, slots, w):
        tab = self.tab_sg[int(layer)]
        self.world.count(self.who, layer, slots, self.world.round_of(self.who))
        return fw.reference_masked_partial(lambda l, r, x: self.world.expert(l, r, float(tab[int(r)]), x), int(layer), h, slots, w)

    def compute(self, layer, h, slots, w):
        self.last_rows = int(h.shape[0])
        self._sum = self._of(layer, h, slots, w)

    def add(self, layer, h, slots, w, total):
        total.add_(self._sum)


class HostShare(Share, Z.ZcHost):
    cpu_ok, who = True, "5090 zc"

    def _stage_selftest(self):
        """(the card's kernels against each other: there are none here)"""


class PeerShare(Share, Z.PeerZc):
    pass


#: the armed round whose program this thread runs
_IN = threading.local()


class House:
    def __init__(self, tmp_path, lib, monkeypatch, seed):
        rng = self.rng = random.Random(seed)
        self.world, self.cnt, self.lock, self.log = None, {}, threading.Lock(), []
        w = self.w = cw.World(tmp_path, door_rows=64, sub_chunk=64, max_decode_rows=64, swap_cfg=cw.hot_cfg())
        self.host, self.parts = w.host, w.world.host
        self.hc = self.parts.control
        self.hc.stamp_forbidden = self.hc.shadow = None
        self.host.after_layer0 = lambda: self.hc.verify(block=False)
        self.tm = w.world.tier_maps["host"]
        # -- the CPU tier: bytes, scales and who is in a row
        cpu = w.arenas[TIER_CPU]
        gen = torch.Generator().manual_seed(seed)
        blob = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, generator=gen)  # noqa: E731
        self.rows = {l: [A.ExpertGGML(blob(128, 1, 36), blob(64, 1, 36), 1.0, 1.0, 1.0) for _ in range(R)] for l in range(L)}
        self.bytes = cpu.rows                                                            # (layer, row) -> the expert's weights over the row's scale
        self.inside = {}                                                                 # (layer, row) -> the expert whose bytes are there
        for l in range(L):
            for e in range(E):
                if int(self.tm.tier_of[l, e]) == TIER_CPU:
                    self._put(l, int(self.tm.cpu_row[l, e]), e, tell=False)
        cpu.apply = lambda l, r, x: self.expert(l, int(r), self.rows[l][int(r)].sg, x)   # the door: the scale it was registered with
        # -- the board and both sides of it
        sh = self.sh = PC.create_local(PC.ColdShare.layout_for(self.rows))
        PC.relocate_into_share(sh, self.rows, threads=1)
        assert sh.publish(self.rows) == (L * R, 0)
        zc = self.zc = HostShare(self.rows, device="cpu", layers=L, hidden=64, top_k=K, max_rows=64, ptr_fn=lambda p: p, z_max=8, share=sh)
        zc.world = self
        self.peers = {}
        for seat, (rank, peer) in enumerate(sorted(w.world.peers.items())):
            pz = self.peers[rank] = PeerShare(sh, device="cpu", seat=seat, hidden=64, top_k=K, max_rows=64, z_max=8)
            pz.world, pz.who, pz.ready, pz.lib = self, f"3080 {seat} zc", True, None
            sh.zc_ctl[Z._seat_word(sh, seat, 0)] = Z.ZC_READY
            peer.zc = pz
            peer.experts = self._counted(f"3080 {seat}", peer.experts)
        self.host.host_experts = self._counted("5090", self.host.host_experts)
        self.graph, be = pp.attach(w)
        self.graph.window.zc = zc
        submit = be.door_submit
        be.door_submit = lambda layer, h, slots, cw_: (self.count("door", layer, slots, self.round_of("door")), submit(layer, h, slots, cw_))[1]
        run = pp.pg.PeerRoundProgram.run

        def _run(prog):
            _IN.graph = prog.gr
            try:
                return run(prog)
            finally:
                _IN.graph = None

        monkeypatch.setattr(pp.pg.PeerRoundProgram, "run", _run)
        self.grs = pp.attach_prearmed(lib, w)
        for gr in self.grs.values():
            gr.classify_all = lambda layer, ids, _g=gr: self._by_tier(_g, layer, ids)
            gr.idle_ctrl_event = pp.pg.idle_ctrl_event_of(lib)
        # -- the scheduler's tick over them
        self.tables = types.SimpleNamespace(tier_of=self.tm.tier_of.numpy(), cpu_row=self.tm.cpu_row.numpy())
        self.heat = np.random.default_rng(seed).random((L, E))
        monkeypatch.setattr(SC, "_INSTALLED", types.SimpleNamespace(executor=types.SimpleNamespace(heat=lambda: self.heat, tables=self.tables)), raising=False)
        monkeypatch.setattr(Z, "_INSTALLED", zc)
        monkeypatch.setattr(Z, "plan_owners", lambda n, model: ({o: (99 if o == Z.OWNER_CPU else rng.choice((0, 1, 1, 2))) for o in range(4) if o == 0 or model.available.get(o)}, {}))
        zc.door_measure_fn = lambda: dict(per_expert_us=80.0, fixed_us=40.0, req_mean_us=1800.0)
        self.free = 100                                                                  # the next free row of any card
        self.copies = {l: {} for l in range(L)}                                          # expert on a card -> the CPU row that holds his bytes, too
        self.sent = 0
        for _ in range(2):
            self.round(3)
        self.plan()

    # -- experts and rows ------------------------------------------------------------------------------------------------------------------------------
    def _put(self, l, r, e, tell=True):
        """Expert ``e``'s bytes and scale into CPU row ``r`` (``HostSwapStore._row_written``)."""
        s = self.rng.choice(SCALES)
        row = self.rows[l][r]
        self.bytes[(l, r)] = (self.w.W.wgu[l, e] / s, self.w.W.wd[l, e].clone())
        row.sg = row.su = row.sd = s
        self.inside[(l, r)] = e
        if tell:
            row._zc_lr = (l, r)
            Z.row_rewritten(row)

    def expert(self, l, r, scale, x):
        wgu, wd = self.bytes[(int(l), int(r))]
        return kit.expert_forward(wgu * scale, wd, x, "exact")

    def _by_tier(self, gr, layer, ids):
        cls = gr.peer.tier_map.classify(layer, ids.clamp(0, E - 1), check=False)
        none = torch.full_like(ids, -1)
        out = [torch.where(cls.masks[t], cls.local_slot.to(torch.int32), none) for t in range(3)]
        return out + [torch.where(cls.masks[TIER_CPU], cls.cpu_row.to(torch.int32), none)]

    # -- who computed what ------------------------------------------------------------------------------------------------------------------------------
    def round_of(self, who):
        return int(self.host.round_no) if not who.startswith("3080") else int(sorted(self.w.world.peers.items())[int(who[5])][1]._cursor.round)

    def count(self, who, layer, slots, rnd):
        if not self.counting or (getattr(_IN, "graph", None) is not None and int(_IN.graph.state.abort_word())):
            return                                                                       # (an armed round that was given up runs through its layers without a request: no kernel puts its sums)
        with self.lock:
            c = self.cnt.setdefault((rnd, int(layer)), torch.zeros(tuple(slots.shape), dtype=torch.int64))
            c += (slots >= 0).to(torch.int64)
            self.ways = getattr(self, "ways", {})
            self.ways[who] = self.ways.get(who, 0) + int((slots >= 0).sum())

    def _counted(self, who, fn):
        def run(layer, h, slots, w):
            self.count(who, layer, slots, self.round_of(who))
            return fn(layer, h, slots, w)

        return run

    counting = False

    # -- a round ----------------------------------------------------------------------------------------------------------------------------------------
    def round(self, T, at=None, check=True):
        """One pass of ``T`` rows; ``at`` = {layer: fn}: fn runs right before that layer. -> what was wrong"""
        rnd, bad = int(self.host.round_no), []
        self.counting = T <= 64
        for layer in range(L):
            if at and layer in at:
                at[layer]()
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            out = self.graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(self.w.W, h))
            ref = kit.dense_reference(self.w.W, layer, h, ids, wt)
            if not (torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref)):
                bad.append((rnd, layer, "sum", int((out.float() != ref.to(kit.DT).float()).any(1).sum())))
            if T <= 64:
                c = self.cnt.pop((rnd, layer))
                if not bool((c == 1).all()):
                    bad.append((rnd, layer, "lookups", {n: int((c == n).sum()) for n in sorted(set(c.reshape(-1).tolist()))}))
        assert not (check and bad), (f"T={T}", bad, self.log[-12:])
        return bad

    def armed(self):
        """Every card sits in the armed wait of the round that comes next."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 10.0:
            if all(gr.peer._cursor.round == self.host.round_no and gr.peer._cursor.next_layer == 0 for gr in self.grs.values()):
                time.sleep(0.02)
                return
            time.sleep(0.002)
        raise AssertionError("the cards did not arm")

    # -- what changes between two rounds ------------------------------------------------------------------------------------------------------------------
    def on(self, l, t):
        return [e for e in range(E) if int(self.tm.tier_of[l, e]) == t]

    def routed(self, l):
        return {int(self.tm.cpu_row[l, e]) for e in self.on(l, TIER_CPU)}

    def idle_rows(self, l):
        """The rows nobody is routed to and that are no copy of an expert on a card."""
        busy = self.routed(l) | set(self.copies[l].values())
        return [r for r in range(R) if r not in busy]

    def copy_ahead(self, l):
        """A card's expert gets a copy in a free CPU row (KV-AHEAD, the room's copies): his bytes, his scale, the notice."""
        idle, who = self.idle_rows(l), [e for t in CARDS for e in self.on(l, t) if e not in self.copies[l]]
        if not idle or not who:
            return
        e, r = self.rng.choice(who), self.rng.choice(idle)
        self.log.append(("copy", l, e, r))
        self._put(l, r, e)
        self.copies[l][e] = r

    def cells(self, kinds):
        """One record of random moves. ``kinds``: which of swap (card <-> card), down (card -> his CPU copy), up (CPU -> a card)."""
        out, late = [], []
        for l in range(L):
            kind = self.rng.choice(kinds)
            if kind == "swap":
                t = self.rng.choice((TIER_PEER1, TIER_PEER2))
                if self.on(l, TIER_HOST) and self.on(l, t):
                    a, b = self.rng.choice(self.on(l, TIER_HOST)), self.rng.choice(self.on(l, t))
                    for e, to in ((a, t), (b, TIER_HOST)):
                        out.append((l, e, to, self._home(l, e, to), -1))
            elif kind == "down":
                who = [e for e in self.copies[l] if len(self.on(l, int(self.tm.tier_of[l, e]))) > 1]
                if who:
                    e = self.rng.choice(who)
                    out.append((l, e, TIER_CPU, -1, self.copies[l][e]))
                    late.append((l, e))
            elif self.on(l, TIER_CPU):
                e = self.rng.choice(self.on(l, TIER_CPU))
                to = self.rng.choice(CARDS)
                self.copies[l][e] = int(self.tm.cpu_row[l, e])                                # (the row keeps his bytes until somebody needs it)
                out.append((l, e, to, self._home(l, e, to), -1))
        for l, e in late:
            del self.copies[l][e]
        return np.asarray(out, np.int32).reshape(-1, 5)

    def _home(self, l, e, tier):
        self.free += 1
        self.w.arenas[tier].rows[(l, self.free)] = (self.w.W.wgu[l, e].clone(), self.w.W.wd[l, e].clone())
        return self.free

    def acked(self):
        t0 = time.monotonic()
        while not self.hc.acked():
            assert time.monotonic() - t0 < 10.0, "a card did not take over the record"
            time.sleep(0.002)
        self.hc.verify(block=False)

    def switch(self, cells):
        """Between two rounds: the 5090's own table and the record, due at once."""
        if not len(cells):
            return
        self.acked()
        FC.apply_cells(self.tm, cells)
        self.hc.send(cells, FC.tier_map_digest(self.tm))
        self.sent += 1

    def switch_ahead(self, T, layer, cells):
        """Inside round n, for round n + 1: the record goes out at ``layer``, the 5090's own table turns over behind the round."""
        if not len(cells):
            return self.round(T)
        self.acked()
        at = {layer: lambda: self.hc.send(cells, FC.tier_map_digest(self.tm, extra=np.asarray(cells, np.int64)), stamp=int(self.host.round_no) + 1)}
        bad = self.round(T, at=at)
        FC.apply_cells(self.tm, cells)
        self.sent += 1
        return bad

    def plan(self):
        """The scheduler's tick with a plan that is due, behind the round before."""
        self.log.append(("plan",))
        n = self.zc.stats["plans"]
        self.zc.rounds = int(getattr(self.zc, "_last_plan_round", 0)) + self.zc.plan_every
        self.heat = np.random.default_rng(self.rng.randrange(1 << 30)).random((L, E))
        Z.scheduler_tick(types.SimpleNamespace())
        assert self.zc.stats["plans"] == n + 1

    def close(self):
        self.w.world.stop.set()
        for t in self.w.world.threads:
            t.join(10.0)
        self.w.world.host.close()
        assert not self.w.world.errors, self.w.world.errors


@pytest.fixture
def house(tmp_path, psim, monkeypatch, fabric_window_pointers):  # noqa: F811
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL", "0")
    made = []

    def make(seed):
        made.append(House(tmp_path, psim, monkeypatch, seed))
        return made[-1]

    yield make
    for h in made:
        h.w.world.stop.set()
        for t in h.w.world.threads:
            t.join(10.0)


@pytest.mark.parametrize("seed", range(6))
def test_every_lookup_is_computed_once_and_right_whatever_changes_between_the_pieces(house, seed):
    h = house(seed)
    rng = h.rng
    kinds = ("swap", "down", "up", "up")
    for step in range(28):
        for _ in range(rng.choice((0, 1, 3))):
            h.copy_ahead(rng.randrange(L))
        what = rng.choice(("switch", "ahead", "plan", "switch plan", "plan switch", "none"))
        T = rng.choice((64, 64, 43, 9, 1, 64, 130))
        h.log.append((step, what, T))
        if rng.random() < 0.6:
            h.armed()
        if what == "ahead":
            h.switch_ahead(T, rng.randrange(L), h.cells(kinds))
            T = rng.choice((64, 43, 5))
        else:
            for w in what.split():
                h.plan() if w == "plan" else h.switch(h.cells(kinds)) if w == "switch" else None
        inside = {rng.randrange(L): lambda: h.copy_ahead(rng.randrange(L))} if rng.random() < 0.5 else None      # (a copy lands while the piece is on the card)
        h.round(T, at=inside)
    assert min(h.ways.get(w, 0) for w in ("5090", "5090 zc", "3080 0", "3080 0 zc", "3080 1", "3080 1 zc", "door")) > 0, h.ways
    h.close()


@pytest.mark.parametrize("fault", ["a plan reaches a round that is on the card", "a card turns its table over a round before the 5090", "a round nobody announced"])
def test_what_goes_wrong_is_seen(house, fault):
    """The proof that the case above can tell: three ways in which two cards go by two tables for one round."""
    h = house(3)
    for _ in range(12):
        h.plan()
        if fault.startswith("a plan"):
            bad = h.round(64, at={1: h.plan}, check=False)
        elif fault.startswith("a round"):
            announce, h.zc.announce = h.zc.announce, lambda *a, **k: None
            bad = h.round(64, check=False)
            h.zc.announce = announce
        else:
            cells = np.asarray([(l, e, TIER_HOST, h._home(l, e, TIER_HOST), -1) for l in range(L) for e in h.on(l, TIER_CPU)[:1]
                                if int(h.zc.owner_h[l, int(h.tm.cpu_row[l, e])]) in (Z.OWNER_PEER1, Z.OWNER_PEER2)], np.int32).reshape(-1, 5)
            if not len(cells):
                continue
            h.acked()
            h.hc.send(cells, FC.tier_map_digest(h.tm, extra=np.asarray(cells, np.int64)))
            bad = h.round(64, check=False)
            FC.apply_cells(h.tm, cells)
        if bad:
            break
        assert not h.round(43, check=False)
    assert any(b[2] == "sum" for b in bad) and any(b[2] == "lookups" for b in bad), bad
    assert not h.round(64, check=False), "one round on, everybody agrees again"
    h.close()
