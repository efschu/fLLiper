# SPDX-License-Identifier: Apache-2.0
"""formhp-bs6-1026 FORMHP-KVELASTIC: the Form B host's KV pages and expert slots trade at run time. CPU only.

Pinned:
  * arming (FLLIPER_FORMHP + group D + FLLIPER_FORMHP_KV_ELASTIC default on), the stage list (65536 steps to 524288, env list,
    the boot stage the budget holds folds the stages below it), ``d_seat_vram.stage_form`` hands Form B ITS form (by demand,
    no Form A rows), ``kv_stage_pool_tokens`` sizes the target pool at the top, leaves the DFlash2 window-pool draft alone, fixes
    the boot stage once, and a budget at the top is no form at all;
  * the plan books the START stage's KV only (more host slots), only when armed and only for the spec posts;
  * per-layer planning: the coldest host experts with a standby CPU row go first, the tail moves into the holes, conversions
    only up to the cap, a victim without a row = ``short``; the refill takes the hottest CPU experts into the free slots;
  * the executor on a fake card: a grow demotes / moves / publishes ONE record / unmaps the arena tail / maps the KV -- in that
    order, nothing moves while ``ready()`` says busy; a shrink unmaps the KV, maps the rows back and the staged refill lands the
    hottest CPU experts (their CPU rows stay their standby copies); the map and the cascade's mirror stay equal; bytes moved are
    the experts' own;
  * ``scheduler_tick``: D-MEM-SCHED grows on demand (cap lifted, admission re-opened), a refused change rolls the machine back.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, C, P1, P2 = ke.TIER_HOST, ke.TIER_CPU, ke.TIER_PEER1, ke.TIER_PEER2
ARMED = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}


@pytest.fixture(autouse=True)
def _reset_boot():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


# ------------------------------------------------------------------------------------------------------------------------------
# arming, stages, the stage form, the pool size, the plan
# ------------------------------------------------------------------------------------------------------------------------------
def test_arming_and_stage_list():
    assert ke.armed(ARMED)
    assert not ke.armed({**ARMED, "FLLIPER_FORMHP_KV_ELASTIC": "0"})
    assert not ke.armed({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "P"})
    assert not ke.armed({"FLLIPER_PDFLIP_GROUP": "D"})
    # formhp-statecache-1029: the default ladder starts at Basalt's 4096 and doubles to the 65536 step
    assert ke.stage_tokens(ARMED) == (4096, 8192, 16384, 32768) + tuple(range(65536, 524289, 65536))
    assert ke.stage_tokens({**ARMED, "FLLIPER_FORMHP_KV_SMALLSTART": "0"}) == tuple(range(65536, 524289, 65536))
    assert ke.stage_tokens({"FLLIPER_FORMHP_KV_STAGE_TOKENS": "32768,131072"}) == (32768, 131072, 524288)
    ke.set_boot_tokens(100000)
    assert ke.resolved_stage_tokens(ARMED) == (100000, 131072, 196608, 262144, 327680, 393216, 458752, 524288)
    ke.set_boot_tokens(40000)
    assert ke.resolved_stage_tokens(ARMED)[:2] == (40000, 65536)
    ke.set_boot_tokens(4096)
    assert ke.resolved_stage_tokens(ARMED)[:3] == (4096, 8192, 16384)
    ke.set_boot_tokens(600000)
    assert ke.resolved_stage_tokens(ARMED) == (524288,)


def test_stage_form_and_pool_tokens_for_form_b(monkeypatch):
    for k, v in ARMED.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("FLLIPER_OPT_PDFLIP_D_SEAT_VRAM", raising=False)
    # a PEER process (or no boot plan yet): no stage form, its pools untouched
    monkeypatch.setattr(ke, "host_process", lambda: False)
    assert V.stage_form() is None and V.kv_stage_pool_tokens(90000) == 90000
    monkeypatch.setattr(ke, "host_process", lambda: True)
    f = V.stage_form()
    assert f is not None and f.tokens[0] == 4096 and f.tokens[-1] == 524288 and f.by_demand and f.rows_on == 0
    assert not V.armed()  # the Form A seat form stays off: only the stage form is Form B's
    # the DFlash2 window-pool draft: untouched, never a refusal
    assert V.kv_stage_pool_tokens(70000, is_draft_worker=True, draft_shares_slots=False) == 70000
    # the target: born at the top; the boot stage = what the budget holds, fixed by the FIRST sizing
    assert V.kv_stage_pool_tokens(90000) == 524288
    assert ke.boot_resolved() == 90000 and V.stage_form().tokens[:2] == (90000, 131072)
    assert V.kv_stage_pool_tokens(200000) == 524288 and ke.boot_resolved() == 90000
    # a budget at the top: every stage folds, no form, the pool is the budget's
    ke.set_boot_tokens(None)
    assert V.kv_stage_pool_tokens(524288) == 524288 and V.stage_form() is None
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ELASTIC", "0")
    ke.set_boot_tokens(None)
    assert V.stage_form() is None and V.kv_stage_pool_tokens(90000) == 90000


def test_plan_books_the_start_stage_only_when_armed(monkeypatch):
    from flliper.srt import formhp_construct as fc

    inp = fc.BootInputs((32607, 20480, 20480), host_only_heads=True)
    for k in ARMED:
        monkeypatch.delenv(k, raising=False)
    off = fc.solve_boot_plan(inp)
    for k, v in ARMED.items():
        monkeypatch.setenv(k, v)
    on = fc.solve_boot_plan(inp)
    assert on.plan.posts.context_tokens == 4096 and off.plan.posts.context_tokens == 262144
    assert on.capacity[H] > off.capacity[H]  # the KV not booked is host expert slots
    assert on.capacity[P1] == off.capacity[P1] and on.capacity[P2] == off.capacity[P2]
    # formhp-statecache-1029: the 4096 start books 0.75 GiB less KV than the 65536 start -- host expert slots
    monkeypatch.setenv("FLLIPER_FORMHP_KV_SMALLSTART", "0")
    big = fc.solve_boot_plan(inp)
    assert big.plan.posts.context_tokens == 65536 and on.capacity[H] > big.capacity[H]


# ------------------------------------------------------------------------------------------------------------------------------
# planning
# ------------------------------------------------------------------------------------------------------------------------------
def _layer(E=12):
    # host: experts 0..5 in slots 0..5; peers 6..8; CPU 9..11 in rows 0..2; standby rows 3..8 hold host experts 0..5
    tier = np.array([H] * 6 + [P1, P1, P2] + [C] * 3, np.uint8)
    slot = np.array(list(range(6)) + [0, 1, 0] + [-1] * 3, np.int16)
    row = np.array([-1] * 9 + [0, 1, 2], np.int32)
    holder = {3 + e: e for e in range(6)}
    return tier, slot, row, holder


def test_plan_shrink_coldest_with_standby_and_tail_moves():
    tier, slot, row, holder = _layer()
    heat = np.array([9, 1, 8, 2, 7, 3, 0, 0, 0, 5, 6, 4], np.float64)
    ke.row_holders(tier, row, holder)
    p = ke.plan_layer_shrink(tier, slot, row, heat, 3, holder, n_rows=9)
    assert sorted(e for e, _s, _r in p.demote) == [1, 3, 5]  # the three coldest host experts
    assert all(r == 3 + e for e, _s, r in p.demote) and not p.convert and p.short == 0
    # survivors 0, 2, 4: 0 and 2 already below k=3, 4 (slot 4) moves into the hole at slot 1
    assert p.move == [(4, 4, 1)]


def test_plan_shrink_converts_only_up_to_the_cap_and_names_short():
    tier, slot, row, _ = _layer()
    heat = np.zeros(12)
    holder = {}  # no standby copies (e.g. experts the cascade brought up from a peer)
    p = ke.plan_layer_shrink(tier, slot, row, heat, 3, holder, n_rows=9, max_convert=2)
    assert len(p.convert) == 2 and p.short >= 1  # one victim short: the change is refused
    assert {r for _e, _s, r in p.convert} <= {3, 4, 5, 6, 7, 8}
    p = ke.plan_layer_shrink(tier, slot, row, heat, 3, holder, n_rows=3, max_convert=8)
    assert p.short >= 3  # every row is a live CPU expert's: refused


def test_plan_shrink_fills_every_hole_below_k_even_without_victims():
    """Review 26.10. B1: a refill the cascade cut short leaves slot 3 empty; the tail must still move below k."""
    E = 12
    tier = np.array([H] * 9 + [C] * 3, np.uint8)
    slot = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9] + [-1] * 3, np.int16)
    row = np.array([-1] * 9 + [0, 1, 2], np.int32)
    heat = np.arange(E, dtype=np.float64)
    p = ke.plan_layer_shrink(tier, slot, row, heat, 9, {}, n_rows=3)
    assert not p.demote and p.move == [(8, 9, 3)] and p.short == 0
    holder = {3 + i: i for i in range(9)}
    p = ke.plan_layer_shrink(tier, slot, row, heat, 8, holder, n_rows=12)
    assert [e for e, _s, _r in p.demote] == [0]  # the coldest
    moved_to = sorted(d for _e, _s, d in p.move)
    assert moved_to == [0, 3]  # slot 0 (the victim's) and the old empty slot 3; slots 8 and 9 emptied
    final = {e: (d if any(e == m for m, _s, _d in p.move) else int(slot[e])) for e in range(1, 9)
             for d in [next((dd for m, _s, dd in p.move if m == e), None)]}
    assert max(final.values()) < 8


def test_plan_grow_hottest_cpu_into_free_slots():
    tier, slot, row, _ = _layer()
    tier[[1, 3]] = C
    slot[[1, 3]] = -1
    row[1], row[3] = 4, 6
    heat = np.array([0, 9, 0, 1, 0, 0, 0, 0, 0, 5, 7, 2], np.float64)
    got = ke.plan_layer_grow(tier, slot, row, heat, 6)
    assert got == [(1, 4, 1), (10, 1, 3)]


def test_slots_for_stage():
    freed = lambda k: (10 - k) * 100
    assert ke.slots_for_stage(0, freed, 10) == 10
    assert ke.slots_for_stage(250, freed, 10) == 7
    assert ke.slots_for_stage(900, freed, 10) == 1
    assert ke.slots_for_stage(1000, freed, 10) is None


# ------------------------------------------------------------------------------------------------------------------------------
# the executor on a fake card
# ------------------------------------------------------------------------------------------------------------------------------
class FakeSpans:
    available = True

    def __init__(self):
        self.calls = []

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        return 0

    def info(self, ptr):
        return None


class FakeStore:
    """Host Marlin block per layer (rows = slots, value = 1000*layer + expert) + CPU rows (value = expert)."""

    def __init__(self, L, slots, cpu_rows):
        def blk(l):
            return types.SimpleNamespace(**{f: torch.zeros(slots, 2) for f in ("w13", "w2", "s13", "s2", "gs13", "gs2")})

        self.host = types.SimpleNamespace(blocks={l: blk(l) for l in range(L)})
        self.cpu = {l: [types.SimpleNamespace(v=-1.0) for _ in range(cpu_rows)] for l in range(L)}
        self.writes = []

    def put_host(self, l, s, e):
        for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
            getattr(self.host.blocks[l], f)[s] = 1000 * l + e

    def read(self, tier, l, addr):
        if tier == H:
            return {"v": float(self.host.blocks[l].w13[addr, 0])}, (0.0, 0.0)
        return {"v": float(self.cpu[l][addr].v) + 1000 * l}, (0.0, 0.0)

    def stage(self, tier, fields, exact):
        return fields["v"]

    def write(self, tier, l, addr, staged):
        self.writes.append((tier, l, addr))
        if tier == H:
            for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
                getattr(self.host.blocks[l], f)[addr] = staged
        else:
            self.cpu[l][addr].v = staged - 1000 * l


def _world(L=2, E=12, granule=100):
    tier = np.zeros((L, E), np.uint8)
    slot = np.full((L, E), -1, np.int16)
    row = np.full((L, E), -1, np.int32)
    store = FakeStore(L, 6, 9)
    holder = {}
    for l in range(L):
        t, s, r, h = _layer(E)
        tier[l], slot[l], row[l] = t, s, r
        holder[l] = dict(h)
        for e in range(6):
            store.put_host(l, e, e)
        for rr, e in [(0, 9), (1, 10), (2, 11)] + [(3 + e, e) for e in range(6)]:
            store.cpu[l][rr].v = float(e)
    live = ExpertTierMap(torch.from_numpy(tier.copy()), torch.from_numpy(slot.copy()), torch.from_numpy(row.copy()))
    mirror = TierTables(tier.copy(), slot.copy(), row.copy())
    spans = FakeSpans()
    rb = 100  # bytes per row of the one elastic field per layer
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", 6, 6, rb, 6 * rb), True)
                          for l in range(L)], 6, granule, spans)
    arena.freed = lambda k: (6 - k) * rb * L  # exact bytes (the granule rounding is d_seat_vram's, tested there)

    class Kv:
        def __init__(self):
            self.mapped_at = []

        def need(self, tokens, boot):
            return (tokens - boot) // 10  # 1 byte per 10 tokens

        def mapped(self, tokens):
            return tokens // 10

        def map(self, tokens):
            self.mapped_at.append(tokens)
            return 0

    heat = np.array([[9, 1, 8, 2, 7, 3, 0, 0, 0, 5, 6, 4]] * L, np.float64)
    pub, state = [], {"busy": None}
    ex = ke.HostKvElastic(live_map=live, mirror=mirror, heat=lambda: heat, store=store,
                          publish=lambda cells: pub.append(np.array(cells)), ready=lambda: state["busy"],
                          arena=arena, kv=Kv(), boot_tokens=1000, holder=holder, background=False)
    return types.SimpleNamespace(ex=ex, live=live, mirror=mirror, store=store, spans=spans, pub=pub, state=state, L=L, heat=heat)


def _host_bytes_match(w):
    for l in range(w.L):
        t = w.live.tier_of[l].numpy()
        for e in np.nonzero(t == H)[0]:
            s = int(w.live.slot_of[l][e])
            assert float(w.store.host.blocks[l].w13[s, 0]) == 1000 * l + e, (l, e, s)
        for e in np.nonzero(t == C)[0]:
            r = int(w.live.cpu_row[l][e])
            assert w.store.cpu[l][r].v == float(e), (l, e, r)


def test_grow_demotes_moves_publishes_then_unmaps_and_maps():
    w = _world()
    # 6 -> 3 slots per layer: 3 x 100 B x 2 layers = 600 B freed pays 6000 tokens of KV at 1 B / 10 tokens
    ch = w.ex.grow(7000)
    assert (ch.k_from, ch.k_to, ch.demoted, ch.standby, ch.converted, ch.moved) == (6, 3, 6, 6, 0, 2)
    assert len(w.pub) == 1 and w.pub[0].shape == (8, 5)
    for l in range(w.L):
        assert int((w.live.tier_of[l] == H).sum()) == 3
        assert int(w.live.slot_of[l][w.live.tier_of[l] == H].max()) < 3  # nothing left in the unmapped tail
    _host_bytes_match(w)
    assert np.array_equal(w.mirror.tier_of, w.live.tier_of.numpy()) and np.array_equal(w.mirror.slot_of, w.live.slot_of.numpy())
    # the arena tail went (rows [0, 3) mapped = 300 B) and only then the KV pages
    assert w.spans.calls and all(sp[-1][1] == 300 for _p, sp in w.spans.calls)
    assert w.ex.kv.mapped_at == [7000] and w.ex.tokens == 7000 and w.ex.k == 3


def test_nothing_moves_while_busy():
    w = _world()
    w.state["busy"] = "the swap cascade is staging_down"
    before = [b.w13.clone() for b in w.store.host.blocks.values()]
    with pytest.raises(ke.ElasticRefused, match="staging_down"):
        w.ex.grow(7000)
    assert not w.pub and not w.spans.calls and w.ex.kv.mapped_at == []
    assert all(torch.equal(a, b.w13) for a, b in zip(before, w.store.host.blocks.values()))


def test_unreachable_stage_is_refused_by_name():
    w = _world()
    with pytest.raises(ke.ElasticRefused, match="every host slot"):
        w.ex.grow(1000 + 10 * 2000)  # 2000 B > the 1000 B five slots per layer can free


def test_shrink_unmaps_kv_maps_rows_and_lands_the_hottest():
    w = _world()
    w.ex.grow(7000)
    w.pub.clear()
    ch = w.ex.shrink(1000)
    assert (ch.k_from, ch.k_to) == (3, 6) and w.ex.kv.mapped_at[-1] == 1000
    assert w.spans.calls[-1][1][-1][1] == 600  # rows [0, 6) mapped again
    landed = w.ex.land()
    assert landed is not None and landed.promoted == 6 and len(w.pub) == 1
    for l in range(w.L):
        hosts = sorted(np.nonzero(w.live.tier_of[l].numpy() == H)[0].tolist())
        # the hottest six of all twelve by heat [9,1,8,2,7,3,.,.,.,5,6,4] that the CPU / host hold: 0,2,4 stayed, 10,9,11 came
        assert hosts == [0, 2, 4, 9, 10, 11]
        # a promoted expert's CPU row is now its standby copy
        assert any(w.ex.holder[l].get(r) == 10 for r in range(9))
    _host_bytes_match(w)


def test_busy_land_waits_for_the_next_boundary():
    w = _world()
    w.ex.grow(7000)
    w.ex.shrink(1000)
    w.state["busy"] = "a round is in flight"
    assert w.ex.land() is None and w.ex._refill is not None
    w.state["busy"] = None
    assert w.ex.land().promoted == 6


# ------------------------------------------------------------------------------------------------------------------------------
# the scheduler tick (D-MEM-SCHED decides)
# ------------------------------------------------------------------------------------------------------------------------------
def _sched(running_tokens=(), waiting_tokens=(), seats=6):
    mk = lambda i, n: types.SimpleNamespace(rid=f"r{i}", origin_input_ids=[0] * n, output_ids=[])
    return types.SimpleNamespace(
        running_batch=types.SimpleNamespace(reqs=[mk(i, n) for i, n in enumerate(running_tokens)], batch_is_full=True),
        waiting_queue=[mk(100 + i, n) for i, n in enumerate(waiting_tokens)], chunked_req=None,
        server_args=types.SimpleNamespace(max_running_requests=seats, chunked_prefill_size=0, speculative_algorithm=None),
        token_to_kv_pool_allocator=object(), page_size=1)


def test_scheduler_tick_grows_on_demand_and_rolls_back_a_refusal(monkeypatch):
    w = _world()
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 4000, 7000, 21000))
    s = _sched(waiting_tokens=(3500,))
    st = ke.scheduler_tick(s)
    assert st.changed and w.ex.tokens == 4000 and caps == [4000] and s.running_batch.batch_is_full is False
    assert s._formhp_mem_sched.stage_tokens == (1000, 4000, 7000)  # 21000 is beyond what the slots can pay: dropped
    # a refused grow: the machine stays where the executor is, the admission keeps waiting on the mapped stage, and the
    # cascade is held (no new job) until the grow ran
    holds = []
    w.ex.hold = lambda on: holds.append(bool(on))
    w.state["busy"] = "the last table record is not acked by both peers yet"
    s.waiting_queue = [types.SimpleNamespace(rid="r9", origin_input_ids=[0] * 6500, output_ids=[])]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and s._formhp_mem_sched.stage == 1 and caps == [4000] and holds[-1] is True
    w.state["busy"] = None
    ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caps == [4000, 7000] and holds[-1] is False


# ------------------------------------------------------------------------------------------------------------------------------
# the physical halves on CPU tensors (the span map faked, the arithmetic d_seat_vram's)
# ------------------------------------------------------------------------------------------------------------------------------
class InfoSpans(FakeSpans):
    """``info`` answers like the saver for the START of an allocation of ``sizes[ptr]`` bytes (None elsewhere)."""

    def __init__(self, sizes):
        super().__init__()
        self.sizes = sizes

    def info(self, ptr):
        n = self.sizes.get(int(ptr))
        return None if n is None else V.AllocInfo(size=n, mapped=n, planned=n, active=True)


def test_arena_relattice_in_place_keeps_bytes_and_names_what_stays_whole():
    g = 4096
    mods, sizes = [], {}
    for l in range(2):
        m = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(torch.arange(6 * 2048, dtype=torch.int32).view(6, 2048) + l, requires_grad=False),
            w2_weight=torch.nn.Parameter(torch.arange(6 * 1024, dtype=torch.int32).view(6, 1024) - l, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(torch.ones(6, 8), requires_grad=False),  # far below 2 granules: whole
            w2_weight_scale=torch.nn.Parameter(torch.ones(6, 8), requires_grad=False))
        mods.append(m)
        sizes[int(m.w13_weight.data_ptr())] = 6 * 8192            # exactly its own allocation
        sizes[int(m.w2_weight.data_ptr())] = 6 * 4096 + (2 << 20)  # 2 MiB slack: could hold another block -> whole, named
    want = [(m.w13_weight.data.clone(), m.w2_weight.data.clone()) for m in mods]
    ptrs = [int(m.w13_weight.data_ptr()) for m in mods]
    spans = InfoSpans(sizes)
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=spans, granule=g)
    assert arena.elastic and arena.slots_boot == 6 and "w2_weight of layer 0" in arena.reason
    assert [t.elastic for t in arena.tensors] == [True, False, False, False] * 2
    for m, (a, b), p in zip(mods, want, ptrs):
        assert torch.equal(m.w13_weight.data, a) and torch.equal(m.w2_weight.data, b)
        assert int(m.w13_weight.data_ptr()) == p  # in place: the address the graphs will bake is the loader's
    # the re-map at construction is the whole allocation cut at every row (w13 rows are 2 granules -> 6 cells)
    assert [len(sp) for _p, sp in spans.calls] == [6, 6] and spans.calls[0][1][-1][1] == 6 * 8192
    spans.calls.clear()
    assert arena.set_rows(2) == 0 and len(spans.calls) == 2 and spans.calls[0][1][-1][1] == 2 * 8192
    assert arena.freed(2) == 2 * 4 * 8192


def test_arena_relattice_maps_a_gguf_arena_elastic_like_marlin():
    # formhp-gguf-boot-1031 (formb217): the first GGUF metal boot died in relattice with AttributeError 'w13_weight' --
    # GGUFMoEMethod registers w13_qweight / w2_qweight. formhp-generic-1031: the arena is byte rows in any format, so the
    # GGUF fields are re-mapped on their own row lattice exactly like the Marlin fields (no longer kept whole).
    g = 4096
    mods, sizes = [], {}
    for l in range(2):
        m = types.SimpleNamespace(
            w13_qweight=torch.nn.Parameter(torch.randint(0, 256, (5, 8192), dtype=torch.uint8), requires_grad=False),
            w2_qweight=torch.nn.Parameter(torch.randint(0, 256, (5, 2048), dtype=torch.uint8), requires_grad=False))
        mods.append(m)
        sizes[int(m.w13_qweight.data_ptr())] = 5 * 8192
        sizes[int(m.w2_qweight.data_ptr())] = 5 * 2048
    want = [(m.w13_qweight.data.clone(), m.w2_qweight.data.clone()) for m in mods]
    spans = InfoSpans(sizes)
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=spans, granule=g)
    assert arena.slots_boot == 5 and arena.elastic and arena.reason == ""
    assert [t.elastic for t in arena.tensors] == [True, True] * 2
    assert [t.name for t in arena.tensors] == ["w13", "w2"] * 2
    for m, (a, b) in zip(mods, want):
        assert torch.equal(m.w13_qweight.data, a) and torch.equal(m.w2_qweight.data, b)  # the re-map keeps every byte
    spans.calls.clear()
    assert arena.set_rows(2) == 0 and len(spans.calls) == 4
    assert arena.freed(2) == 2 * 3 * 8192 + 2 * (5 * 2048 - 4096)  # w13 cut per row; w2 rows < 1 granule: whole cells


def test_arena_lattice_keeps_the_slack_behind_the_tensor_mapped():
    g = 4096
    geom = V.RowTensorGeom("x", 6, 6, 6000, 6 * 6000 + 900)  # 900 B of slack (< 1 MiB): the re-map is allowed
    full = ke._arena_spans(geom, 6, g)
    two = ke._arena_spans(geom, 2, g)
    assert full[0][0] == 0 and full[-1][1] == geom.alloc_bytes
    assert two[-1][1] == geom.alloc_bytes  # the slack cell stays
    assert any(hi == V.align_up(2 * 6000, g) for _lo, hi in two)
    # every extent of the smaller plan is one cell of the full lattice: nothing it keeps is re-mapped fresh
    assert V.straddling(full, two) is None


def test_kv_pages_follow_the_stage_lattice():
    g = 4096
    geom = V.KvTensorGeom(V.SlotTensorGeom("k", 1, 524288 + 64, 16, (524288 + 64) * 16), token_ratio=1, token_pad=64)
    spans = FakeSpans()
    stages = (65536, 131072, 524288)
    kv = ke.KvPages([(0xA000, geom)], stages, g, spans)
    assert kv.need(65536, 65536) == 0
    assert kv.need(131072, 65536) == 65536 * 16
    assert kv.map(131072) == 0
    plan = spans.calls[-1][1]
    assert plan[-1][1] >= (131072 + 64) * 16 and any(hi == V.align_up((65536 + 64) * 16, g) for _lo, hi in plan)


def test_build_for_host_names_what_is_missing_and_gates_on_the_cascade(monkeypatch, caplog):
    w = _world()
    arena = w.ex.arena
    parts = types.SimpleNamespace(driver=None, executor=None, control=None, tier_map=w.live,
                                  runtime=types.SimpleNamespace(next_layer=0))
    with caplog.at_level("WARNING"):
        assert ke.build_for_host(parts, arena, {}, use_cuda=False) is None
    assert "swap cascade is not wired" in caplog.text
    monkeypatch.setattr(V, "stage_form", lambda env=None: V.StageForm(tokens=(1000, 7000), by_demand=True))
    monkeypatch.setattr(V, "_KV_BORN", [])
    sent = []
    ctl = types.SimpleNamespace(acked=lambda: True, send=lambda cells, fp: sent.append((np.array(cells), fp)))
    drv = types.SimpleNamespace(state="idle", IDLE="idle", store=w.store)
    exe = types.SimpleNamespace(tables=w.mirror, heat=w.heat)
    parts = types.SimpleNamespace(driver=drv, executor=exe, control=ctl, tier_map=w.live,
                                  runtime=types.SimpleNamespace(next_layer=0))
    ke.set_boot_tokens(1000)
    ex = ke.build_for_host(parts, arena, {l: {3 + e: e for e in range(6)} for l in range(w.L)}, use_cuda=False)
    assert ex is not None and ex.ready() is None
    drv.state = "staging_down"
    assert "staging_down" in ex.ready()
    drv.state = "idle"
    ctl.acked = lambda: False
    assert "not acked" in ex.ready()
    ctl.acked = lambda: True
    parts.runtime.next_layer = 7
    assert "in flight" in ex.ready()
    parts.runtime.next_layer = 0
    ex.grow(7000)  # no born KV in this fake: the change needs no bytes -- no slot freed, no record sent
    assert ex.k == 6 and not sent
    ex.kv = w.ex.kv  # with the KV pages: three slots per layer go, ONE record with the live map's fingerprint
    ex.tokens, ex._k_cache = 1000, {}
    ex.grow(7000)
    assert ex.k == 3 and len(sent) == 1 and sent[0][0].shape == (8, 5) and len(sent[0][1]) == 8


def test_the_leased_vision_tower_lends_only_mapped_arena_bytes():
    """A grown KV unmapped the arena's tail rows: the vision lease (pdflip/vision_victim_formhp) must not lend them."""
    from flliper.srt.pdflip import vision_victim_formhp as vf

    w = _world()
    blocks = {l: types.SimpleNamespace(w13=torch.zeros(6, 25, dtype=torch.int32), w2=torch.zeros(6, 25, dtype=torch.int32))
              for l in range(w.L)}
    src = vf.FormhpHostExpertVictims(blocks=lambda: blocks)
    full = dict(src._named_storages())
    assert full["000.w13"].numel() == 600  # 6 rows x 100 B
    ke.install(w.ex)
    w.ex.grow(7000)  # 6 -> 3 rows of the elastic w13 field
    trimmed = dict(src._named_storages())
    assert trimmed["000.w13"].numel() == 300 and trimmed["000.w2"].numel() == 600  # w2 is not elastic in this world
    assert w.ex.arena.mapped_prefix_bytes(0, "w13") == 300 and w.ex.arena.mapped_prefix_bytes(0, "w2") is None


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-kvgrow-fix-1026: formb22 -- three 77-81k requests refused NO_TOKEN (gate=lifetime price=81369 budget=60416)
# while the grow 60416 -> 131072 was deferred >1024 times behind ONE cascade job in staging_down
# ------------------------------------------------------------------------------------------------------------------------------
def _req(rid, n, max_new=4096, entry=0.0):
    return types.SimpleNamespace(rid=rid, origin_input_ids=[0] * n, output_ids=[],
                                 sampling_params=types.SimpleNamespace(max_new_tokens=max_new),
                                 time_stats=types.SimpleNamespace(wait_queue_entry_time=entry))


class _Ipc:
    def __init__(self):
        self.sent = []
        self.send_to_tokenizer = self

    def send_output(self, msg, req):
        self.sent.append((msg, req))


def test_demand_charges_what_the_lifetime_gate_charges():
    s = _sched()
    s.waiting_queue = [_req("big", 77209, max_new=4096)]
    s.page_size = 64
    used, incoming, _ = ke.demand(s)
    assert used == 0 and incoming == 77209 + 4096 + 64  # the gate's price, not the bare prompt


def test_repro_formb22_request_above_the_mapped_stage_grows_through_a_busy_cascade(monkeypatch):
    """A request above the mapped stage: the cascade's unpublished job yields, the grow runs, the cap lifts, the
    admission re-opens -- instead of NO_TOKEN forever."""
    w = _world()
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 4000, 7000))
    # the cascade: a job in staging_down whose thread stops at the next unit -- one deferral, then dropped
    drv = types.SimpleNamespace(calls=0)

    def yield_to_kv():
        drv.calls += 1
        return None if drv.calls > 1 else "the cascade's staging_down thread is stopping for the KV grow"

    w.ex.ready = lambda: yield_to_kv()
    s = _sched()
    s.waiting_queue = [_req("2851fe9f", 5000, max_new=400)]
    ke.scheduler_tick(s)  # deferred once (the thread finishes its unit)
    assert w.ex.tokens == 1000 and caps == [] and w.ex.last_refusal.startswith("the cascade's staging_down")
    st = ke.scheduler_tick(s)  # the job is dropped, the grow runs
    assert st.changed and w.ex.tokens == 7000 and caps == [7000] and s.running_batch.batch_is_full is False
    assert w.ex.last_refusal is None and s.waiting_queue  # admitted by the normal pass now, not refused


def test_cascade_yield_drops_only_an_unpublished_job():
    import threading

    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips = d.IDLE, None, {}
    d._done, d._tick_ev = threading.Event(), threading.Event()
    assert d.yield_to_kv() is None
    d.state, d.job = d.PREPARED, types.SimpleNamespace(id=7, programs=[1])
    assert "PREPARE" in d.yield_to_kv() and d.state == d.PREPARED
    d.state = d.STAGING_DOWN
    assert "stopping" in d.yield_to_kv() and d._cancel and d._tick_ev.is_set()  # thread still in its unit
    d._done.set()
    d._bg_error = None
    assert d.yield_to_kv() is None and d.state == d.IDLE and d.job is None and not d._cancel
    # relocev S2 (546785019): with the safe-point step on, the answer without waiting counts kv_cancel_nowait instead of kv_cancel_wait (swap_cascade yield_to_kv)
    assert d.skips["kv_cancel"] == 1 and d.skips.get("kv_cancel_wait", 0) + d.skips.get("kv_cancel_nowait", 0) == 1
    # the paced staging loop stops at the next unit while a cancel is pending
    d._cancel, ran = True, []
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=0.0, background=False, stage_idle_s=0.0)
    d._paced([1, 2, 3], ran.append)
    assert ran == []


def test_slack_with_only_free_blocks_lets_the_field_be_elastic():
    segs = {0x1000: {"blocks": [{"size": 214630400, "state": "active_allocated"}, {"size": 1376256, "state": "inactive"}]},
            0x2000: {"blocks": [{"size": 214630400, "state": "active_allocated"}, {"size": 1376256, "state": "active_allocated"}]}}
    assert ke._slack_free(segs, 0x1000, 214630400)
    assert not ke._slack_free(segs, 0x2000, 214630400)  # a live block behind it: stays whole
    assert not ke._slack_free(segs, 0x3000, 1)  # unknown segment


def test_admit_watch_never_silent(monkeypatch, caplog):
    w = _world()
    ms = types.SimpleNamespace(stage_tokens=(1000, 4000, 7000), stage=0, air_tokens=100)
    s = _sched()
    s.ipc_channels = _Ipc()
    s.enable_hicache_storage = False
    # (1) can never fit the top stage: 400 at once
    s.waiting_queue = [_req("huge", 6950, max_new=100, entry=5.0)]
    with caplog.at_level("INFO"):
        got = ke.admit_watch(s, w.ex, ms, used=0, now=10.0)
    assert got == ["huge"] and not s.waiting_queue and s.ipc_channels.sent[0][0].finished_reason["status_code"] == 400
    assert "ADMIT-REFUSED rid=huge status=400" in caplog.text
    # (2) a grow is still possible: it waits, with a progress line (no refusal)
    caplog.clear()
    s.waiting_queue = [_req("w1", 3000, max_new=100, entry=5.0)]
    with caplog.at_level("INFO"):
        assert ke.admit_watch(s, w.ex, ms, used=500, now=10.0) == []
    assert "FORMHP-KVELASTIC waiting rid=w1" in caplog.text and s.waiting_queue
    # (3) at the top, does not fit beside the running ones, waited past the deadline: it waits WITHOUT a deadline now
    #     (formhp-qmadmit-503-1111: past the naming threshold one ADMIT-LONG-WAIT line, never a refusal)
    monkeypatch.setattr(ke, "_admit_wait_s", lambda: 60.0)
    ms.stage, w.ex.tokens = 2, 7000
    s.running_batch.reqs = [_req("run", 4000)]
    s.waiting_queue = [_req("w1", 3000, max_new=100, entry=5.0)]
    caplog.clear()
    with caplog.at_level("INFO"):
        assert ke.admit_watch(s, w.ex, ms, used=4000, now=30.0) == []  # 25 s < 60 s: still waits
        assert ke.admit_watch(s, w.ex, ms, used=4000, now=70.0) == []  # past the threshold: LONG-WAIT, never refused
    assert s.waiting_queue and len(s.ipc_channels.sent) == 1  # only the (1) 400 was ever answered
    assert caplog.text.count("ADMIT-LONG-WAIT rid=w1") == 1
    # (4) NOTHING runs and nothing chunks yet the census holds used tokens: ADMIT-DEFECT names it, it still waits
    s.running_batch.reqs = []
    s.waiting_queue = [_req("w2", 6800, max_new=50, entry=69.0)]
    assert ke.admit_watch(s, w.ex, ms, used=200, now=70.0) == []
    assert s.waiting_queue and "ADMIT-DEFECT rid=w2" in caplog.text


def test_repro_formb51_grow_without_standby_prestages_and_passes_in_rounds():
    # formb51: the convert budget is per change; host experts without standby copies (promoted ones lose theirs)
    # outnumbered it -> "found no CPU row" on every tick, kv_cancel=83, an admission waiting 53 s. A refused grow now
    # writes standby copies of the coldest host experts ahead (bounded), the next ticks pass.
    w = _world()
    for l in range(w.L):
        w.ex.holder[l].clear()  # no standby copy anywhere (rows 3..8 are free, unreferenced)
    w.ex.max_convert = 2
    tries = 0
    while True:
        tries += 1
        w.ex.hold(False)
        try:
            ch = w.ex.grow(7000)
            break
        except ke.ElasticRefused as e:
            assert "prestaged" in str(e), str(e)
            assert tries < 10
    # 3 victims x 2 layers: two refused ticks prestage 2 each, the third grow converts the last 2 inline (its own budget)
    assert tries == 3 and w.ex.counters["prestaged"] == 4
    assert ch.demoted == 6 and ch.standby == 4 and ch.converted == 2
    _host_bytes_match(w)  # every demoted expert reads its own bytes from the prestaged row


def test_prestage_never_touches_a_row_a_cpu_expert_references():
    w = _world()
    for l in range(w.L):
        w.ex.holder[l].clear()
    before = {(l, r): w.store.cpu[l][r].v for l in range(w.L) for r in range(3)}  # rows 0..2: live CPU experts 9,10,11
    w.ex.prestage(3, max_n=100)
    assert all(w.store.cpu[l][r].v == v for (l, r), v in before.items())
    for l in range(w.L):
        free = {r: e for r, e in w.ex.holder[l].items() if r >= 3}  # rows 3..8 were free
        assert set(free.values()) == {1, 3, 5}  # the three coldest host experts (heat 1, 2, 3)
        assert all(w.store.cpu[l][r].v == float(e) for r, e in free.items())  # each row holds its expert's bytes


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-kvdb-1026 FILL: free host slots get the hottest CPU experts at once (boot, every shrink), on the card mover
# ------------------------------------------------------------------------------------------------------------------------------
class _CardMover:
    """The card re-layout in the fake world: one ``cpu_to_marlin_stacked`` call per batch, fields [n, ...]."""

    mode = "gpu"
    batch = 2

    def __init__(self, store):
        self.store, self.calls = store, []

    def cpu_to_marlin_stacked(self, experts):
        self.calls.append(len(experts))
        v = torch.tensor([[float(x.v)] * 2 for x in experts])
        return {f: v.clone() for f in ("w13", "w2", "s13", "s2", "gs13", "gs2")}, torch.zeros(len(experts), 2)


def _card_world():
    w = _world()
    base_write = w.store.write

    def write(tier, l, addr, staged):
        if tier == H and isinstance(staged, tuple):  # the card form: (fields [1, ...], exact)
            w.store.writes.append((tier, l, addr))
            for f, t in staged[0].items():
                getattr(w.store.host.blocks[l], f)[addr] = t[0] + 1000 * l  # CPU row value = expert id
            return
        base_write(tier, l, addr, staged)

    w.store.write = write
    w.store.mover = _CardMover(w.store)
    holds = []
    w.ex.hold = holds.append
    w.holds = holds
    return w


def test_fill_after_shrink_lands_at_once_on_the_card_and_logs_bytes(caplog):
    # formb66: shrink 84->116 slots/layer, "refill staged=1536", promoted=0 for the whole boot (the staged
    # host-converter refill never landed before the next change voided it) -> the CPU door carried 5513 cold lookups/round
    w = _card_world()
    w.ex.grow(7000)
    w.pub.clear()
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = w.ex.shrink(1000)
    assert ch.k_to == 6 and w.ex._refill is None  # no background job: the fill ran inline
    fill = w.ex.changes[-1]
    assert fill.direction == "fill" and fill.promoted == 6 and len(w.pub) == 1
    assert w.store.mover.calls == [2, 1, 2, 1]  # per layer: 3 experts in batches of 2
    for l in range(w.L):
        assert sorted(np.nonzero(w.live.tier_of[l].numpy() == H)[0].tolist()) == [0, 2, 4, 9, 10, 11]
        assert any(w.ex.holder[l].get(r) == 10 for r in range(9))  # the CPU row stays the expert's copy
    _host_bytes_match(w)
    assert np.array_equal(w.mirror.tier_of, w.live.tier_of.numpy())
    line = [r.getMessage() for r in caplog.records if " fill " in r.getMessage()]
    assert line and "promoted=6" in line[0] and "src=cpu" in line[0] and "bytes=" in line[0] and "why=shrink" in line[0]
    assert w.ex.free_slots() == 0 and w.ex._want_fill is False


def test_fill_boot_holes_and_a_busy_channel_retries_next_tick():
    # formb66 boot: slots_per_layer=131 mapped, 5057 host experts = ~1231 slots EMPTY from the start
    w = _card_world()
    cells = [(l, e, C, ke.NO_SLOT, 3 + e) for l in range(w.L) for e in (1, 3)]  # boot left slots 1 and 3 empty
    w.ex._apply_cells(np.asarray(cells, np.int32))
    w.live.tier_of[:] = torch.from_numpy(np.asarray(w.mirror.tier_of))
    w.live.slot_of[:] = torch.from_numpy(np.asarray(w.mirror.slot_of))
    w.live.cpu_row[:] = torch.from_numpy(np.asarray(w.mirror.cpu_row))
    assert w.ex.free_slots() == 4
    w.ex.want_fill("boot")
    w.state["busy"] = "a round is in flight"
    assert w.ex.fill_free() is None and w.holds == [True] and w.ex._want_fill  # held, owed, nothing written
    assert not w.store.writes and not w.pub
    w.state["busy"] = None
    ch = w.ex.fill_free()
    assert ch.promoted == 4 and "why=boot" in ch.note and w.ex.free_slots() == 0
    for l in range(w.L):
        # the two hottest of the CPU experts {1, 3, 9, 10, 11} by heat [.,1,.,2,.,.,.,.,.,5,6,4]: 10 and 9
        assert sorted(np.nonzero(w.live.tier_of[l].numpy() == H)[0].tolist()) == [0, 2, 4, 5, 9, 10]
    _host_bytes_match(w)
    assert w.ex.fill_free() is None  # nothing owed any more


def test_fill_without_a_card_mover_keeps_the_old_staged_refill():
    w = _world()  # FakeStore has no mover: host converters -> the staged refill lands at a boundary, as before
    w.ex.grow(7000)
    w.ex.shrink(1000)
    assert w.ex._refill is not None and w.ex.fill_free() is None
    assert w.ex.land().promoted == 6


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-kvdb-1026 DEADBAND (prior art #255 regrow hold / band): no shrink right after a grow, no room for a short need
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb66_turn_end_does_not_shrink_right_after_the_grow(monkeypatch):
    # formb66: end event -> shrink 262144->215424, the next turn grew it back in the same second; 221 changes
    # in 30 min, every grow demoting experts. The shrink now waits FLLIPER_FORMHP_KV_SHRINK_HOLD_S after the last grow.
    # the static air of 26.10. (the demand air shrinks an idle machine to the first stage: test_formhp_statecache_1029)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AIR_DEMAND", "0")
    w = _world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 2000, 4000, 7000))
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    s = _sched(waiting_tokens=(3500,))
    ke.scheduler_tick(s)  # the turn arrives: grow
    assert w.ex.tokens == 4000 and w.ex.counters["grow"] == 1
    s.running_batch.reqs, s.waiting_queue = list(s.waiting_queue), []
    ke.scheduler_tick(s)
    s.running_batch.reqs = []  # the turn ends 2 s later: the end event wants the shrink
    t["now"] += 2.0
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and w.ex.counters["shrink"] == 0 and w.ex.counters["shrink_held"] == 1
    assert s._formhp_mem_sched.stage == 2 and caps == [4000]  # machine rolled back, no cap lowered
    s.waiting_queue = [types.SimpleNamespace(rid="r7", origin_input_ids=[0] * 3500, output_ids=[])]
    ke.scheduler_tick(s)  # the next turn: nothing to grow, the stage is still mapped
    assert w.ex.counters["grow"] == 1 and w.ex.tokens == 4000
    # formb69 (formhp-kvdb2-1026): the chunk room's give-back is NEVER held by the KV deadband
    w.ex.transient = 50
    w.ex._k_cache.clear()
    w.ex.set_transient(0)
    assert w.ex.transient == 0 and w.ex.counters["shrink_held"] == 1
    # past the hold, an idle machine shrinks through the no-event hysteresis (one full stage step below the need)
    s.waiting_queue, s.running_batch.reqs = [], []
    w.ex.transient = 0
    w.ex._k_cache.clear()
    t["now"] += 31.0
    for _ in range(40):
        ke.scheduler_tick(s)
    # formhp-kvahead-1027 (sustained low use, HPA window): r7 sat in the queue until now -- the need was 3500 + air until
    # this moment, so no shrink yet; after FLLIPER_FORMHP_KV_SHRINK_HOLD_S of low need it goes
    assert w.ex.tokens == 4000 and w.ex.counters["shrink"] == 0
    t["now"] += 31.0
    for _ in range(40):
        ke.scheduler_tick(s)
    # formhp-vramfill-1027: the 50-byte transient maps no row (k_for is the same with and without it) -- it is booked back
    # without a remap, so only the stage's shrink counts (before: 2, a remap to the same rows for the residue)
    assert w.ex.tokens == 2000 and w.ex.counters["shrink"] == 1
    # the chunk room grows only for a need that saves >= 2 chunks
    from flliper.srt import formhp_chunk_fit as CF

    assert CF.saved_chunks(5000, 3520, 5000, 64) == 1  # one chunk saved: a short need, no room
    assert CF.saved_chunks(132230, 3520, 16384, 64) == 38 - 9


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-kvdb-1026 LAZY RESERVE: no standby copies in host RAM; a demotion copies the expert down once (card re-layout)
# ------------------------------------------------------------------------------------------------------------------------------
def test_reserve_rows_hold_no_bytes_stay_out_of_the_shared_file_and_a_grow_copies_down_once(caplog):
    # formb66: FORMHP-CPU-PLACE experts=11194 standby=5057 gib=28.82 -- ~13 GiB of copies of experts the 5090 holds
    from flliper.srt.layers.moe import formhp_peer_cold as pc
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    L, E = 2, 12
    t, s_, r, _h = _layer(E)
    tables = types.SimpleNamespace(tier_of=np.stack([t] * L), slot_of=np.stack([s_] * L), cpu_row=np.stack([r] * L),
                                   num_layers=L)
    cpu = {l: [ExpertGGML(torch.full((4, 1, 36), e, dtype=torch.uint8), torch.full((2, 1, 36), e, dtype=torch.uint8),
                          1.0, 1.0, 2.0) for e in (9, 10, 11)] for l in range(L)}
    with caplog.at_level("INFO", logger=ke.logger.name):
        holder = ke.append_reserve_rows(cpu, tables)
    assert holder == {0: {}, 1: {}}  # no row holds a host expert's bytes
    for l in range(L):
        assert len(cpu[l]) == 3 + 6 and pc.n_shared(cpu[l]) == 3
        res = cpu[l][3:]
        assert all(e._reserve and e._arena is None and e._placed for e in res)
        assert len({e.gu.data_ptr() for e in res}) == 6 and tuple(res[0].gu.shape) == (4, 1, 36)
    assert any("RESERVE rows=12" in m.getMessage() and "committed_gib=0.00" in m.getMessage() for m in caplog.records)
    # the shared cold file sizes and relocates only the CPU tier's rows (the reserve stays private, uncommitted)
    lay = pc.ColdShare.layout_for(cpu)
    share = pc.create_local(lay)
    rep = pc.relocate_into_share(share, cpu, threads=1)
    assert rep["experts"] == 2 * 3 and lay["rows"] == 9
    assert all(getattr(cpu[l][j], "_reserve", False) for l in range(L) for j in range(3, 9))
    assert all(int(cpu[l][j].gu[0, 0, 0]) == (9, 10, 11)[j] for l in range(L) for j in range(3))
    # a grow on the card: the victims (no standby) are converted where they lie and written into free rows -- once
    w = _card_world()
    for l in range(w.L):
        w.ex.holder[l].clear()

    class _Down:
        def __init__(self, fake):
            self.fake = fake

        def slots_to_cpu(self, block, addrs):
            self.fake.down.append(len(addrs))
            return [types.SimpleNamespace(gu=torch.zeros(4), down=torch.zeros(2), v=float(block.w13[a, 0])) for a in addrs]

    mv = w.store.mover
    mv.down = []
    mv.slots_to_cpu = _Down(mv).slots_to_cpu
    base_write = w.store.write

    def write(tier, l, addr, staged):
        if tier == C and hasattr(staged, "v"):
            w.store.writes.append((tier, l, addr))
            w.store.cpu[l][addr].v = staged.v - 1000 * l
            return
        base_write(tier, l, addr, staged)

    w.store.write = write
    w.ex.max_convert = 0  # the host-converter cap does not apply with the card mover
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = w.ex.grow(7000)
    assert ch.demoted == 6 and ch.converted == 6 and ch.standby == 0 and mv.down == [3, 3]
    assert "down=6 dst=cpu" in ch.note and "via=card" in ch.note and "bytes=36" in ch.note
    _host_bytes_match(w)  # every demoted expert reads its own bytes from the row it was copied into


def test_perf1027_grow_copies_down_through_the_mover_sink(caplog):
    # formb79: down=1902 mib=5015.0 down_ms=2809.0 -- grow writes each converted expert into its row from the
    # mover's reused staging (slots_to_cpu_into); the result is the old path's: same rows, same bytes, same note
    w = _card_world()
    for l in range(w.L):
        w.ex.holder[l].clear()
    mv = w.store.mover
    mv.into = []

    def slots_to_cpu_into(block, addrs, sink):
        mv.into.append(len(addrs))
        for i, a in enumerate(addrs):
            sink(i, types.SimpleNamespace(gu=torch.zeros(4), down=torch.zeros(2), v=float(block.w13[a, 0])))

    mv.slots_to_cpu_into = slots_to_cpu_into
    mv.slots_to_cpu = lambda block, addrs: (_ for _ in ()).throw(AssertionError("old path used"))
    base_write = w.store.write

    def write(tier, l, addr, staged):
        if tier == C and hasattr(staged, "v"):
            w.store.writes.append((tier, l, addr))
            w.store.cpu[l][addr].v = staged.v - 1000 * l
            return
        base_write(tier, l, addr, staged)

    w.store.write = write
    w.ex.max_convert = 0
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = w.ex.grow(7000)
    assert ch.demoted == 6 and ch.converted == 6 and ch.standby == 0 and mv.into == [3, 3]
    assert "down=6 dst=cpu" in ch.note and "via=card" in ch.note and "bytes=36" in ch.note
    _host_bytes_match(w)


def test_repro_formb70_reserve_rows_stay_invisible_to_native_readers_until_written():
    # formb70: TP0 SIGSEGV from a native thread (no Python frame) ~60 s after demotions into RESERVE rows.
    # Hardening: an unwritten reserve row is never registered with the door adapter / CPU warm-up (gu == nullptr there:
    # refused by name, skipped by the warm-up), the write that copies an expert down registers it; the mapping has a
    # 2 MiB untouched tail behind its last row.
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    L, E = 1, 12
    t, s_, r, _h = _layer(E)
    tables = types.SimpleNamespace(tier_of=t[None], slot_of=s_[None], cpu_row=r[None], num_layers=L)
    cpu = {0: [ExpertGGML(torch.full((4, 1, 36), e, dtype=torch.uint8), torch.full((2, 1, 36), e, dtype=torch.uint8),
                          1.0, 1.0, 2.0) for e in (9, 10, 11)]}
    ke.append_reserve_rows(cpu, tables)
    res = cpu[0][3:]
    assert len(res) == 6 and not any(ke.door_visible(e) for e in res) and all(ke.door_visible(e) for e in cpu[0][:3])
    rec = ke._row_stride(4 * 36, 2 * 36)
    assert len(res[0]._reserve_map) == ke.reserve_map_bytes(6, rec) >= 6 * rec + ke.RESERVE_TAIL_BYTES
    # what the door registers at construction (formhp_graph_wiring): only the visible rows
    vis = {row: e for row, e in enumerate(cpu[0]) if ke.door_visible(e)}
    assert sorted(vis) == [0, 1, 2]
    # the copy-down write fills the row and registers it with its bytes
    reg = []
    store = sc.HostSwapStore(types.SimpleNamespace(blocks={}), cpu, door_register=lambda l, a, e: reg.append((l, a, e)))
    staged = ExpertGGML(torch.full((4, 1, 36), 7, dtype=torch.uint8), torch.full((2, 1, 36), 7, dtype=torch.uint8),
                        3.0, 3.0, 4.0)
    store.write(ke.TIER_CPU, 0, 3, staged)
    assert ke.door_visible(cpu[0][3]) and reg == [(0, 3, cpu[0][3])] and int(cpu[0][3].gu[0, 0, 0]) == 7
    assert not any(ke.door_visible(e) for e in cpu[0][4:])

# formhp-absturz-1027: the chunk room's give-back maps back only what the card holds, and a failed map-back rolls back
# ------------------------------------------------------------------------------------------------------------------------------
class _OomSpans(FakeSpans):
    """tms_set_spans with a card: mapping MORE bytes than ``free`` fails rc=2 (cuMemCreate OOM), unmapping always works."""

    def __init__(self, free):
        super().__init__()
        self.free = int(free)
        self.have = {}

    def set_spans(self, ptr, spans, now):
        new = sum(b - a for a, b in spans)
        old = self.have.get(int(ptr), 600)  # each fake field boots whole (6 rows x 100 B)
        if new - old > self.free:
            self.calls.append((int(ptr), "OOM"))
            return 2
        self.free -= new - old
        self.have[int(ptr)] = new
        return super().set_spans(ptr, spans, now)


def test_repro_formb60_failed_map_back_rolls_back_and_leaves_no_bytes_mapped(monkeypatch):
    # formhp-roomalias-1111: pinnt den Weg ohne Alias; der Alias-Weg steht in test_formhp_roomalias_arena_1111.py
    # (envs.EnvField.get liest os.getenv live -- das Setzen hier wirkt ohne Cache-Reset der envs-Schicht)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS", "0")
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 0.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)  # formhp-kvahead-1027: the map-back mechanics, not the hold
    # formb60: "give 0 MiB (was 3429) ... mapping the arena rows back to 124 failed (tms_set_spans rc=2)" -- the
    # fields walked before the failing one stayed mapped at 124 rows while k/rows_on said 92 (formb46: card free 1599 -> 43 MiB)
    w = _world()
    sp = _OomSpans(free=0)
    w.ex.arena.spans = sp
    w.ex.set_transient(600)  # 6 -> 3 rows per layer: unmapping always fits
    assert w.ex.k == 3 and w.ex.arena.rows_on == 3 and sp.free == 600
    sp.free = 400  # layer 0 maps back (300 B), layer 1 does not fit the 100 B left
    with pytest.raises(RuntimeError, match="mapping the arena rows back to 6 failed"):
        w.ex.set_transient(0)
    assert w.ex.k == 3 and w.ex.arena.rows_on == 3 and w.ex.transient == 600
    assert sp.have == {0x1000: 300, 0x2000: 300} and sp.free == 400  # layer 0 rolled back: nothing mapped for nobody


def test_repro_formb60_give_back_fit_takes_back_only_what_the_budget_pays(monkeypatch):
    # formhp-roomalias-1111: pinnt den Weg ohne Alias; der Alias-Weg steht in test_formhp_roomalias_arena_1111.py
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS", "0")
    w = _world()
    w.ex.arena.spans = _OomSpans(free=10 ** 9)
    w.ex.set_transient(600)  # k 6 -> 3, map-back of every row = 600 B
    assert w.ex.give_back_fit(0, 10 ** 9) == 0  # the card has it: all of it
    assert w.ex.give_back_fit(0, 250) == 400  # one row per layer (200 B) fits 250 B -> k 4, transient 400 stays
    assert w.ex.give_back_fit(0, 150) == 600  # not one row fits: no change
    assert w.ex.give_back_fit(0, 0) == 600 and w.ex.give_back_fit(600, 10 ** 9) == 600


def test_repro_formb60_chunk_room_gives_back_partially_and_waits_instead_of_failing(monkeypatch, caplog):
    # formhp-roomalias-1111: pinnt den Weg ohne Alias; der Alias-Weg steht in test_formhp_roomalias_arena_1111.py
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS", "0")
    import logging

    from flliper.srt import formhp_chunk_fit as CF

    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 0.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)  # formhp-kvahead-1027: the map-back mechanics, not the hold
    w = _world()
    sp = _OomSpans(free=0)
    w.ex.arena.spans = sp
    ke.install(w.ex)
    w.ex.set_transient(600)
    MIB = CF.MIB
    # formhp-swapfast-1027: the give-back keeps give_back_keep_bytes (the corridor floor / the swap staging's booked room
    # above its hard line + the decode cache an empty_cache took), no longer the bare near-OOM line
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 0)
    monkeypatch.setattr(CF, "_host_general_cache", lambda: None)
    keep = CF.give_back_keep_bytes(None)[0]
    assert keep >= CF.NEAR_OOM_MIB * MIB
    card = {"free": keep + 250}  # the kept line + 250 B: one row per layer
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (card["free"], 0))
    sp.free = 250
    fit = CF.ChunkFit(16384, 64)
    caplog.set_level(logging.INFO, logger=CF.logger.name)
    fit.room(16384, 0)  # no prefill left: the room goes back -- as far as the card pays
    assert w.ex.transient == 400 and w.ex.k == 4 and sp.free == 50
    assert "partial" in caplog.text and "RuntimeError" not in caplog.text
    card["free"] = keep + 10  # nothing more fits: it waits (no map-back attempted, no error)
    n = len(sp.calls)
    fit._room_retry_t = 0.0
    fit.room(16384, 0)
    assert w.ex.transient == 400 and len(sp.calls) == n and "pays no row back yet" in caplog.text
    card["free"], sp.free = 10 ** 9, 10 ** 9  # the decode freed the card: the rest comes back
    fit._room_retry_t = 0.0
    fit.room(16384, 0)
    assert w.ex.transient == 0 and w.ex.k == 6


def test_ladder_top_follows_max_total_tokens(monkeypatch):
    # formhp-kvtop-1101: formb230j context 1048576 but the stages ended at 524288 ("Input length (813593 tokens) exceeds ... 524282")
    import types

    from flliper.srt import formhp_kv_elastic as ke
    import flliper.srt.runtime_context as rc

    monkeypatch.delenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", raising=False)
    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(max_total_tokens=1048576))
    assert ke.ladder_top() == 1048576 and ke.stage_tokens()[-1] == 1048576
    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(max_total_tokens=262144))
    assert ke.stage_tokens()[-1] == ke.DEFAULT_TOP                        # below the default: the 26.10. ceiling
    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(max_total_tokens=None))
    assert ke.stage_tokens()[-1] == ke.DEFAULT_TOP
    assert ke.stage_tokens(top=131072)[-1] == 131072                      # an explicit top wins
