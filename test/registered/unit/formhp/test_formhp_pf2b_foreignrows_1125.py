# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-foreignrows-1125 (216): no copy of the 5090's arena reads a row that carries a PF2b episode's guest under the tables' name.

Z1D20 (2f22823455), 25.11.: "SWITCH take episode=1 the 5090 took 1899 expert(s) of its own layers card -> card" (no table changed)
"FORMHP-KVELASTIC grow ... slots_per_layer=85->52 ... demoted=1584 (standby=1205 converted=379) moved=34" -- the room's grow MOVED / CONVERTED rows that
carried a guest, under the own expert's name. "SWITCH back ... 859 lost to a room lend", then "FORMHP-LIVE-AUDIT FINDING host layer=34 expert=439 home=82
differ" ... (34, 239) home 10 twice -> CONFIRMED -> the server stopped by name. The rows' scales are those of experts of the 5090's layers
(the store's index): the guests. RECURRING: 16 of 16 findings of the five-card boots of 25.11.

Pinned here: the rows are named to the arena before the first byte lands in them; a grow's plan that READS such a slot (move source, convert slot) brings
the row's own expert home first (a read from the stage card, mid-episode) and the taken expert's layer leaves the 5090's pool; a hole or a flip reads
nothing; a row that cannot come home refuses the grow; the copy-down thread and the standby prestage skip such a slot; the end's put-back still restores
every row.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import contextlib  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_hosttake_1124 as HT  # noqa: E402
import test_formhp_pf2b_lbswap_1121 as SW  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_pf2b_lbpool as LB  # noqa: E402
from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(LS.WORK_MIB_ENV, "0")
    monkeypatch.setenv(LB.HOST_TAKE_MIN_ENV, "1")
    monkeypatch.delenv(LS.HOST_TAKE_ENV, raising=False)
    monkeypatch.delenv(KE.FOREIGN_GATE_ENV, raising=False)
    del LS.OUT[:]
    del LS.RETURNING[:]
    KE._FOREIGN.clear()
    for k in KE.FOREIGN_STATS:
        KE.FOREIGN_STATS[k] = 0
    yield
    del LS.OUT[:]
    del LS.RETURNING[:]
    KE._FOREIGN.clear()


def _placed(monkeypatch, **kw):
    g = HT._swap_rig(monkeypatch, **kw)
    g.sw.place()
    (t,) = g.sw.host_taken
    return g, t


def _plan(move=(), convert=()):
    return SimpleNamespace(move=list(move), convert=list(convert))


def _gate(plans):
    return KE.HostKvElastic._foreign_source_gate(SimpleNamespace(), plans)


def _own(g, t):
    return g.host_before[t.pool_layer][t.pool_row]


# -- the rows are named, and un-named ---------------------------------------------------------------------------------------------------------------
def test_a_taken_row_is_named_to_the_arena_from_the_read_to_the_put_back(monkeypatch):
    g, t = _placed(monkeypatch)
    assert KE.foreign_rows_of(t.pool_layer, range(8)) == [t.pool_row], "exactly the row that carries the guest"
    assert KE.foreign_rows_of(t.pool_layer + 1, range(8)) == [] and KE.foreign_rows_of(t.layer, range(8)) == []
    g.state["phase"] = "back"
    g.sw.request_end()
    assert not KE._FOREIGN, "the put-back left a row named although it carries its own expert again"
    assert all(torch.equal(g.ing["host_blocks"][l].w, w0) for l, w0 in g.host_before.items()) and SW._live_same(g)


def test_the_row_is_named_before_the_first_byte_lands_in_it(monkeypatch):
    g = HT._swap_rig(monkeypatch)
    seen = []
    read = g.ing["lanes"].read_cross

    def read_cross(seat, job, items, hb):
        seen.append([KE.foreign_rows_of(dl, [dr]) == [dr] for _sl, _e, _s, dl, dr in items])
        return read(seat, job, items, hb)

    g.ing["lanes"].read_cross = read_cross
    g.sw.place()
    assert seen == [[True]], "the copy-down thread could have read the row while the take wrote it"


def test_a_read_the_lanes_do_not_take_names_no_row(monkeypatch):
    g = HT._swap_rig(monkeypatch, read_ok=lambda phase: False)
    g.sw.place()
    assert not g.sw.host_taken and not KE._FOREIGN
    g.sw.request_end()


# -- the grow's gate --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("way", ["move", "convert"])
def test_a_grow_that_reads_a_taken_row_brings_its_own_expert_home_first(monkeypatch, way):
    g, t = _placed(monkeypatch)
    sw, hb = g.sw, g.ing["host_blocks"]
    assert hb[t.pool_layer].w[t.pool_row].tolist() != _own(g, t).tolist(), "the rig: the row carries the guest"
    n_cross, n_read = len(g.crossed), len(g.reads)
    g.state["phase"] = "grow"
    plans = {t.pool_layer: _plan(move=[(t.own_expert, t.pool_row, 0)]) if way == "move" else _plan(convert=[(t.own_expert, t.pool_row, 5)])}
    _gate(plans)
    assert torch.equal(hb[t.pool_layer].w[t.pool_row], _own(g, t)), "the grow would copy the guest under the own expert's name (Z1D20 14:52:59Z)"
    assert g.reads[n_read:] == [("grow", t.home_layer, t.own_expert, t.home_row, t.pool_layer, t.pool_row)], "read from the stage card's row that carries it"
    assert len(g.crossed) == n_cross, "nothing is written to a stage card mid-episode: its rows carry the stage"
    assert not sw.host_taken and not KE._FOREIGN and not sw.host_pool.live(t.layer) and not sw.host_pool.has(t.layer).any(), "the pool still names the row"
    assert KE.FOREIGN_STATS["gate_calls"] == 1 and KE.FOREIGN_STATS["gate_rows"] == 1 and KE.FOREIGN_STATS["gate_refused"] == 0
    # the episode's end: nothing left to give back card -> card, the ring restores the stage card's row
    leased = len(g.ing["store"].leased)
    g.state["phase"] = "back"
    sw.request_end()
    assert len(g.crossed) == n_cross and len(g.reads) == n_read + 1
    assert (t.layer, t.expert) in g.ing["store"].leased[leased:], "the stage card's row of the dropped guest comes from the ring"
    assert all(torch.equal(hb[l].w, w0) for l, w0 in g.host_before.items()) and SW._live_same(g) and not sw.out


def test_a_hole_or_another_rows_copy_reads_nothing_of_the_take(monkeypatch):
    g, t = _placed(monkeypatch)
    n_read = len(g.reads)
    other = (t.pool_row + 1) % 8
    _gate({t.pool_layer: _plan(move=[(7, other, t.pool_row)], convert=[(6, other, 3)]), t.pool_layer + 1: _plan(move=[(1, t.pool_row, 2)])})
    assert len(g.reads) == n_read and g.sw.host_taken == [t] and g.sw.host_pool.live(t.layer), "a take was given up for a copy that reads no byte of it"
    assert KE.FOREIGN_STATS["gate_calls"] == 0
    g.state["phase"] = "back"
    g.sw.request_end()
    assert SW._live_same(g)


def test_a_row_that_cannot_come_home_refuses_the_grow_and_stays_named(monkeypatch):
    ok = {"grow": False}
    g, t = _placed(monkeypatch, read_ok=lambda phase: phase != "grow" or ok["grow"])
    sw, hb = g.sw, g.ing["host_blocks"]
    g.state["phase"] = "grow"
    plans = {t.pool_layer: _plan(convert=[(t.own_expert, t.pool_row, 5)])}
    with pytest.raises(KE.ElasticRefused, match="carry a foreign expert"):
        _gate(plans)
    assert sw.host_taken == [t] and KE.foreign_rows_of(t.pool_layer, [t.pool_row]) == [t.pool_row], "the row must stay named: nothing may copy it"
    assert not sw.host_pool.has(t.layer).any(), "the expert left the pool first: a pass never computes with a row that is about to change"
    assert KE.FOREIGN_STATS["gate_refused"] == 1
    ok["grow"] = True                                             # the grow's next ask
    _gate(plans)
    assert torch.equal(hb[t.pool_layer].w[t.pool_row], _own(g, t)) and not sw.host_taken and not KE._FOREIGN
    g.state["phase"] = "back"
    sw.request_end()
    assert all(torch.equal(hb[l].w, w0) for l, w0 in g.host_before.items()) and SW._live_same(g)


def test_a_taken_row_the_tables_no_longer_name_is_forgotten_not_read(monkeypatch):
    g, t = _placed(monkeypatch)
    tier, _slot = g.ing["live_map"].host_tables()
    tier[t.pool_layer, t.own_expert] = 7                           # a flip-only demotion: the row is not the swap's any more
    n_read = len(g.reads)
    g.state["phase"] = "grow"
    _gate({t.pool_layer: _plan(move=[(3, t.pool_row, 0)])})        # another expert landed there since and is moved on
    assert len(g.reads) == n_read, "the own expert was read into a row that belongs to another expert now"
    assert not g.sw.host_taken and not KE._FOREIGN
    g.state["phase"] = "back"
    g.sw.request_end()
    assert SW._live_same(g)


def test_switched_off_the_gate_and_the_readers_see_no_foreign_row(monkeypatch):
    g, t = _placed(monkeypatch)
    monkeypatch.setenv(KE.FOREIGN_GATE_ENV, "0")
    n_read = len(g.reads)
    assert KE.foreign_rows_of(t.pool_layer, [t.pool_row]) == []
    _gate({t.pool_layer: _plan(move=[(t.own_expert, t.pool_row, 0)])})
    assert len(g.reads) == n_read and g.sw.host_taken == [t]
    monkeypatch.delenv(KE.FOREIGN_GATE_ENV)
    g.state["phase"] = "back"
    g.sw.request_end()


def test_the_grow_asks_the_gate_before_its_first_copy():
    import inspect

    src = inspect.getsource(KE.HostKvElastic._grow)
    i_gate, i_zero = src.index("self._foreign_source_gate(plans)"), src.index("self._zero_source_gate(plans, k_to)")
    first_copies = [src.index("into(self.store.host.blocks[l], slots, _sink)"), src.index("mv.slots_to_cpu(self.store.host.blocks[l], slots)"),
                    src.index("fields, exact = self.store.read(TIER_HOST, l, slot)"), src.index("self._move_many(l, p.move, ready)")]
    assert i_gate < i_zero < min(first_copies), "a copy runs before the gate"


# -- the copy-down thread and the standby prestage ---------------------------------------------------------------------------------------------------
def _ahead(items, *, on_read=None):
    read = []

    class _Store:
        mover = None
        host = SimpleNamespace(blocks={0: object(), 1: object()})

        def read(self, tier, l, s):
            read.append((l, s))
            if on_read is not None:
                on_read(l, s)
            return (l, s), None

        def stage(self, tier, fields, exact):
            return SimpleNamespace(sg=1.0, su=1.0, sd=1.0, fields=fields)

        def copy_row_bytes(self, l, r, g):
            return 8

    me = SimpleNamespace(store=_Store(), commits=lambda: 0, _ahead_cuda=lambda l: contextlib.nullcontext(), kv_ahead_deliver=lambda *a, **k: None)
    job = {"items": list(items), "stop": threading.Event(), "finished": threading.Event(), "written": [], "done": [], "dropped": 0, "bytes": 0,
           "t0": time.perf_counter(), "n": 1}
    KE.HostKvElastic._ahead_run(me, job)
    assert job.get("error") is None, job.get("error")
    return job, read


def test_the_copy_down_thread_never_reads_a_slot_that_carries_a_guest():
    owner = object()
    KE.foreign_rows_set(owner, {0: {4}}, lambda reads, why: 0)
    job, read = _ahead([(0, 10, 3, 20), (0, 11, 4, 21), (1, 12, 4, 22)])
    assert (0, 4) not in read and sorted(read) == [(0, 3), (1, 4)], "the guest's bytes were converted into the own expert's standby row"
    assert sorted((l, e, s, r) for l, e, s, r, _sc in job["done"]) == [(0, 10, 3, 20), (1, 12, 4, 22)] and job["dropped"] == 1
    assert KE.FOREIGN_STATS["ahead_dropped"] == 1
    KE.foreign_rows_set(owner, {}, None)
    job, read = _ahead([(0, 11, 4, 21)])
    assert read == [(0, 4)] and job["dropped"] == 0, "a row that is home again is copied as before"


def test_a_take_that_writes_a_slot_under_the_copy_downs_read_drops_the_batch():
    owner = object()
    job, read = _ahead([(0, 10, 3, 20)], on_read=lambda l, s: KE.foreign_rows_set(owner, {0: {3}}, lambda reads, why: 0))
    assert read == [(0, 3)] and job["done"] == [] and job["dropped"] == 1, "a copy torn by the take's write became a standby copy"


def test_the_prestage_of_standby_copies_skips_a_foreign_slot():
    import inspect

    src = inspect.getsource(KE)
    i = src.index("if foreign_rows_of(l, [int(slot_row[e])]):")
    j = src.index("fields, exact = self.store.read(TIER_HOST, l, int(slot_row[e]))")
    assert 0 < j - i < 400 and src[i:j].count("continue") == 1 and "free_rows.pop(0)" in src[i:j], "the prestage reads the slot before it asks"


# -- (216b) only the experts whose rows come home leave the 5090's pool ------------------------------------------------------------------------------
def test_216b_one_row_coming_home_takes_one_expert_out_of_the_pool_not_its_layer(monkeypatch):
    """Z1D21 (49f8edf515): 8 rows came home and layers 13 / 15 / 18 / 23 left the pool whole (582 experts streamed for 8 rows), in every episode."""
    from flliper.srt.formhp_placement import TIER_HOST

    r, pool, calls = HT._pool_rig(monkeypatch, [(1, 3, 2, 0, 0), (1, 5, 2, 1, 1), (1, 7, 2, 2, 2)])
    assert pool.has(1)[[3, 5, 7]].all() and len(pool.luts(1, r.h.device)) == 1
    (t5,) = [t for t in pool.takes if t.expert == 5]
    assert pool.forget([t5], "its row comes home") == 1
    assert pool.has(1)[[3, 7]].all() and not pool.has(1)[5] and pool.live(1) and not pool.dropped, "the whole layer left the pool for one row"
    assert int(pool.luts(1, r.h.device)[0][1][5]) == -1, "the device table still names the row for the expert that left"
    # the row's own expert moves on (the grow that asked): the layer's liveness check does not look at that row any more
    tier, slot = r.rt.tier_map.host_tables()[:2]
    slot[2, 1] = 77
    assert pool.live(1) and pool.has(1)[[3, 7]].all(), "a row the pool gave up still decides the layer's liveness"
    own, rest = LS.host_parts(r.rt, r.fw, TIER_HOST, lambda: pool)(1, r.h, r.ids, r.w)
    import test_formhp_pf2b_lbhost_1121 as LH

    assert torch.allclose(own + rest + r.sh, LH._full(r, 1), atol=1e-3), "resident + pool + stream is the layer's full MoE"
    routed = {int(e) for e in r.ids.reshape(-1).tolist()}
    assert sorted({e for _l, e in r.st.taken}) == sorted(routed - {3, 7}), "the expert that left the pool is streamed, the two that stayed are not"
    # the last experts of the layer: the layer is gone from the pool, nothing dangles
    assert pool.forget([t for t in pool.takes], "the rest") == 2
    assert not pool.live(1) and not pool.has(1).any() and pool.luts(1, r.h.device) == [] and pool.takes == []
    assert pool.forget([t5], "again") == 0
