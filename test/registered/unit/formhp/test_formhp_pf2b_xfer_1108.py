"""formhp-pf2b-runner-1108 S1h: the place swap's transfer (formhp_pf2b_xfer) against a fake device that enforces the invariants on EVERY op:

* no write ever lands on a row a live cell points at (expert rows on the 3080, rows on the 5090);
* every committed cell points at the expert's real bytes;
* during the episode every dense tensor reads back exactly from its arena bytes; after ``end`` every expert's rows are byte-identical to
  before (rows without an expert may keep dense bytes) and the cells are today's;
* the plan respects the 5090's free rows PER LAYER and refuses naming the card when nothing fits.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pf2b_xfer as X
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

L, E, S = 3, 12, 8                    # layers, experts, slots per layer on a 3080
FIELDS = {"w13": 64, "w2": 32, "s13": 8}
HOST = 0


def _layout():
    off, f = 0, {}
    for name, per in FIELDS.items():
        f[name] = X.Field(off, per, S)
        off += per * S
    return f, off


def _setup(seed=0):
    g = np.random.default_rng(seed)
    fields, size = _layout()
    owner = 1 + (np.arange(E)[None, :] + np.arange(L)[:, None]) % 2   # cards 1 and 2, six experts each per layer
    heat = g.integers(0, 100, size=(L, E)).astype(float)
    arenas, mem, cells = [], {}, {}
    for card in (1, 2):
        slot_of = {}
        for l in range(L):
            mine = [e for e in range(E) if owner[l, e] == card]
            slots = list(g.permutation(S))[: len(mine)]
            for e, s in zip(mine, slots):
                slot_of[(l, e)] = int(s)
            mem[(card, l)] = torch.zeros(size, dtype=torch.uint8)
            for e, s in zip(mine, slots):
                for name, fl in fields.items():
                    mem[(card, l)][fl.off + s * fl.per: fl.off + (s + 1) * fl.per] = _sig(l, e, name)
                cells[(l, e)] = (card, int(s))
        arenas.append(X.CardArena(card=card, tier=card, fields={l: fields for l in range(L)}, slot_of=slot_of))
    return arenas, heat, mem, cells, fields


def _sig(l, e, name):
    return (l * 31 + e * 7 + len(name)) % 251 + 1


class FakeOps:
    def __init__(self, mem, cells, fields):
        self.mem, self.cells, self.fields = mem, cells, fields
        self.host = {}                      # (layer, row) -> {field: bytes}
        self.log = []
        self.pending = []

    def _live_on(self, tier, l, slot):
        return [(ll, e) for (ll, e), (t, s) in self.cells.items() if ll == l and t == tier and s == slot]

    def _rows_touched(self, l, lo, hi):
        out = set()
        for name, f in self.fields.items():
            a, b = max(lo, f.off), min(hi, f.off + f.per * f.slots)
            if a < b:
                out.update(range((a - f.off) // f.per, (b - 1 - f.off) // f.per + 1))
        return out

    def _expert_bytes(self, card, l, s):
        return {n: self.mem[(card, l)][f.off + s * f.per: f.off + (s + 1) * f.per].clone() for n, f in self.fields.items()}

    def read_to_host(self, items):
        for c, l, e, s, r in items:
            assert not self._live_on(HOST, l, r), f"host row {l}:{r} is live"
            self.host[(l, r)] = self._expert_bytes(c, l, s)
        self.log.append("read")

    def intra_copy(self, items):
        for c, l, e, a, b in items:
            assert not self._live_on(c, l, b), f"intra copy onto live slot {c}:{l}:{b} ({self._live_on(c, l, b)})"
            for n, f in self.fields.items():
                self.mem[(c, l)][f.off + b * f.per: f.off + (b + 1) * f.per] = self.mem[(c, l)][f.off + a * f.per: f.off + (a + 1) * f.per]
        self.log.append("intra")

    def commit_cells(self, cells):
        for l, e, tier, slot, _row in cells:
            if tier == HOST:
                got = self.host[(l, slot)]
            else:
                got = self._expert_bytes(tier, l, slot)
            for n in self.fields:
                assert bool((got[n] == _sig(l, e, n)).all()), f"cell ({l},{e}) -> tier {tier} slot {slot}: wrong bytes in {n}"
            self.cells[(l, e)] = (tier, slot)
        self.log.append("commit")

    def write_dense(self, put, src):
        for s in self._rows_touched(put.layer, put.byte_off, put.byte_off + put.nbytes):
            assert not self._live_on(put.card, put.layer, s), f"dense {put.key} onto live slot {put.card}:{put.layer}:{s}"
        self.mem[(put.card, put.layer)][put.byte_off: put.byte_off + put.nbytes] = src
        self.log.append("dense")

    def write_to_peer(self, items):
        for c, l, e, s, r in items:
            assert not self._live_on(c, l, s), f"restore onto live slot {c}:{l}:{s}"
            for n, f in self.fields.items():
                self.mem[(c, l)][f.off + s * f.per: f.off + (s + 1) * f.per] = self.host[(l, r)][n]
        self.log.append("restore")

    def release_host_rows(self, rows):
        self.log.append("release")

    # -- the event-driven protocol (formhp_pf2b_xfer.XferOps): copies "finish" when ``slow`` lets them, commits when ``busy`` is None
    busy = None
    slow = 0

    def _t(self, fn):
        self.pending.append(fn)
        return len(self.pending) - 1

    def start_read(self, items):
        return self._t(lambda: self.read_to_host(items))

    def start_intra(self, items):
        return self._t(lambda: self.intra_copy(items))

    def start_dense(self, puts, srcs):
        return self._t(lambda: [self.write_dense(p, srcs[p.key]) for p in puts])

    def start_restore(self, items):
        return self._t(lambda: self.write_to_peer(items))

    def done(self, t):
        if self.slow > 0:
            self.slow -= 1
            return False
        fn = self.pending[t]
        if fn is not None:
            fn()
            self.pending[t] = None
        return True

    def commit_ready(self):
        return self.busy

    def commit(self, cells):
        self.commit_cells(cells)


def test_swap_moves_compacts_places_and_restores():
    arenas, heat, mem, cells, fields = _setup()
    before = {k: v.clone() for k, v in mem.items()}
    cells0 = dict(cells)
    need = {1: [("a/w", 150), ("a/b", 20), ("c/w", 64)], 2: [("d/w", 90)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 110)) for l in range(L)}, host_tier=HOST, align=16)
    assert plan.to_host and plan.dense and plan.moved_heat >= 0
    ops = FakeOps(mem, cells, fields)
    src = {k: torch.full((n,), (hash(k) % 200) + 3, dtype=torch.uint8) for c in need for k, n in need[c]}
    sw = X.PlaceSwap(plan, ops)
    puts = sw.begin(src)
    for p in puts:   # the dense bytes are where the plan says
        assert torch.equal(mem[(p.card, p.layer)][p.byte_off:p.byte_off + p.nbytes], src[p.key])
    for (l, e), (t, s) in cells.items():   # nothing live points into a freed tail
        if t != HOST:
            k = plan.freed.get((t, l), 0)
            assert s < S - k, f"expert ({l},{e}) still in the tail of card {t}"
    sw.end()
    for (l, e), (c, s) in cells0.items():   # every expert's rows are byte-identical (rows without an expert may keep dense bytes)
        for n, f in fields.items():
            a, b = f.off + s * f.per, f.off + (s + 1) * f.per
            assert torch.equal(mem[(c, l)][a:b], before[(c, l)][a:b]), f"expert ({l},{e}) field {n} not restored"
    assert cells == cells0
    assert ops.log.index("commit") > ops.log.index("read") and ops.log.index("dense") > ops.log.index("intra")
    assert "PF2B-XFER" in X.xfer_line(plan)


def test_plan_respects_host_rows_per_layer_and_refuses():
    arenas, heat, *_ = _setup(1)
    need = {1: [("big", 64 * 6)]}
    only1 = X.plan_xfer(arenas, heat, need, {0: [], 1: list(range(50)), 2: []}, host_tier=HOST, align=16)
    assert {l for _c, l, *_ in only1.to_host} <= {1} and only1.dense[0].layer == 1
    with pytest.raises(X.XferRefused, match="card 1"):
        X.plan_xfer(arenas, heat, {1: [("huge", 64 * 9)]}, {l: list(range(50)) for l in range(L)}, host_tier=HOST, align=16)
    with pytest.raises(X.XferRefused, match="card 1"):
        X.plan_xfer(arenas, heat, need, {l: [] for l in range(L)}, host_tier=HOST, align=16)


def test_coldest_layer_is_chosen():
    arenas, heat, *_ = _setup(2)
    heat[:] = 50.0
    heat[2, :] = 1.0                       # layer 2 is cold
    plan = X.plan_xfer(arenas, heat, {1: [("w", 64 * 4)]}, {l: list(range(50)) for l in range(L)}, host_tier=HOST, align=16)
    assert plan.dense[0].layer == 2 and plan.moved_heat == 2.0


def _expert_rows_equal(mem, before, cells0, fields):
    for (l, e), (c, s) in cells0.items():
        for n, f in fields.items():
            a, b = f.off + s * f.per, f.off + (s + 1) * f.per
            if not torch.equal(mem[(c, l)][a:b], before[(c, l)][a:b]):
                return False
    return True


def test_steps_never_wait_and_hold_on_events():
    arenas, heat, mem, cells, fields = _setup()
    need = {1: [("a/w", 150), ("c/w", 64)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 110)) for l in range(L)}, host_tier=HOST, align=16)
    ops = FakeOps(mem, cells, fields)
    sw = X.PlaceSwap(plan, ops)
    sw.request_begin({k: torch.full((n,), 9, dtype=torch.uint8) for k, n in need[1]})
    ops.slow = 3                                    # the read copy takes three boundaries: step returns each time, never waits
    for _ in range(3):
        assert sw.step() and sw.state == "read"
    ops.busy = "the previous record is not acked yet"
    assert sw.step() and sw.state == "commit_moved" and "commit" not in ops.log   # no record while the channel is busy
    ops.busy = None
    for _ in range(8):
        sw.step()
    assert sw.ready and ops.log.count("commit") == 2


def test_abort_mid_begin_restores():
    arenas, heat, mem, cells, fields = _setup(3)
    before = {k: v.clone() for k, v in mem.items()}
    cells0 = dict(cells)
    need = {1: [("a/w", 300)], 2: [("d/w", 200)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 120)) for l in range(L)}, host_tier=HOST, align=16)
    assert plan.to_host
    for stop_at in ("intra", "dense"):
        m = {k: v.clone() for k, v in before.items()}
        c = dict(cells0)
        ops = FakeOps(m, c, fields)
        sw = X.PlaceSwap(plan, ops)
        sw.request_begin({k: torch.full((n,), 7, dtype=torch.uint8) for cc in need for k, n in need[cc]})
        for _ in range(16):
            if sw.state == stop_at:
                break
            sw.step()
        sw.request_end()
        for _ in range(32):
            if not sw.step():
                break
        assert sw.state == "idle" and c == cells0 and _expert_rows_equal(m, before, cells0, fields), stop_at


def test_scratch_rows_host_price_and_bar1_addresses():
    """The intra moves' 5090 scratch rows are taken from the granted rows (part of host_rows -> the host extra); the dry price before the
    grant names the same rows; a dense put's BAR1 address = lanes.ptr(field base) + its offset into the field; peer_view wraps the same."""
    arenas, heat, *_ = _setup(4)
    need = {1: [("a/w", 300)], 2: [("d/w", 200)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 120)) for l in range(L)}, host_tier=HOST, align=16, scratch_max=2)
    if plan.intra:
        lay = {l for _c, l, *_ in plan.intra}
        assert set(plan.scratch_rows) == lay and all(1 <= len(r) <= 2 for r in plan.scratch_rows.values())
        for l, r in plan.scratch_rows.items():
            assert set(r) <= set(plan.host_rows[l]) and not set(r) & {row for _c, ll, _e, _s, row in plan.to_host if ll == l}
    mib, per = X.price_host_rows(arenas, heat, need, layers=L, expert_mib=2.0, scratch_max=2, align=16)
    ample = X.plan_xfer(arenas, heat, need, {l: list(range(100, 4196)) for l in range(L)}, host_tier=HOST, align=16, scratch_max=2)
    assert per == {l: len(r) for l, r in ample.host_rows.items()} and mib == 2.0 * sum(per.values()) == X.host_rows_mib(ample, 2.0)
    assert X.host_rows_mib(plan, 2.0) > 0           # with fewer granted rows the plan differs (other layers), the rows still counted

    base = torch.zeros(4096, dtype=torch.uint8)

    class Lanes:
        def ptr(self, seat, layer, f, slot):
            return base.data_ptr() + 1000 * layer + {"w13": 0, "w2": 512, "s13": 768}[f] + slot * FIELDS[f]

    d = plan.dense[0]
    assert X.dense_addr(Lanes(), 0, d) == Lanes().ptr(0, d.layer, d.field, 0) + d.byte_off - d.field_off
    v = X.peer_view(Lanes(), 0, 1, "w2", 8, 32, base)
    v[:4] = 7
    assert v.numel() == 256 and base[1512:1516].tolist() == [7, 7, 7, 7]


def test_heldcold_line_shows_the_extra_per_round():
    import types

    from flliper.srt import formhp_lendack as LA

    LA.reset_for_tests()
    drv = types.SimpleNamespace(room_wanted=0.0)
    for c in (10, 12, 14):
        LA.note_round_cold(drv, c)                 # baseline: 12 per round
    LA.want(drv, who="pf2b", bound=60.0)
    for c in (20, 22):
        LA.note_round_cold(drv, c)                 # during the episode: 21 per round
    line = LA.pf2b_episode_cold_line(5)
    assert "decode_rounds=2" in line and "cold_per_round=21.0" in line and "baseline_per_round=12.0" in line and "extra_per_round=+9.0" in line
    assert "pf2b_extra_cold_per_round=+9.0" in LA.summary()
    LA.reset_for_tests()


class LendOps(FakeOps):
    """FakeOps + the household's S5b-P record (formhp_peer_rows.host_send OP_LEND / OP_RETURN + host_result), answered by ``answers``."""

    def __init__(self, *a, lend_answers=(True,), return_answers=(True,)):
        super().__init__(*a)
        self.la, self.ra = list(lend_answers), list(return_answers)
        self.sent = []

    def lend(self):
        self.sent.append("LEND")
        return None

    def lend_result(self):
        return self.la.pop(0) if self.la else True

    def unlend(self):
        self.sent.append("RETURN")
        return None

    def unlend_result(self):
        return self.ra.pop(0) if self.ra else True


def test_lend_and_return_states():
    arenas, heat, mem, cells, fields = _setup(5)
    before, cells0 = {k: v.clone() for k, v in mem.items()}, dict(cells)
    need = {1: [("a/w", 150)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 120)) for l in range(L)}, host_tier=HOST, align=16)
    assert plan.dense_rows(arenas)[(1, plan.dense[0].layer)] >= 1
    src = {k: torch.full((n,), 5, dtype=torch.uint8) for k, n in need[1]}
    # open answers (None) hold the machine without waiting; a RETURN NACK ("still holds") is asked again at the next event
    ops = LendOps(mem, cells, fields, lend_answers=(None, None, True), return_answers=(False, None, True))
    sw = X.PlaceSwap(plan, ops)
    sw.request_begin(src)
    for _ in range(12):
        sw.step()
    assert sw.ready and ops.sent == ["LEND"] and sw.committed["lent"]
    sw.request_end()
    for _ in range(12):
        if not sw.step():
            break
    assert sw.state == "idle" and ops.sent == ["LEND", "RETURN", "RETURN"] and cells == cells0
    assert _expert_rows_equal(mem, before, cells0, fields)
    # a LEND NACK: no episode, everything rolled back
    m2, c2 = {k: v.clone() for k, v in before.items()}, dict(cells0)
    ops2 = LendOps(m2, c2, fields, lend_answers=(False,))
    sw2 = X.PlaceSwap(plan, ops2)
    sw2.request_begin(src)
    for _ in range(24):
        if not sw2.step():
            break
    assert sw2.state == "idle" and not sw2.ready and c2 == cells0 and sw2.clock.get("lend_nack") == 1
    assert _expert_rows_equal(m2, before, cells0, fields)
