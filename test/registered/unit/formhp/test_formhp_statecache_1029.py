# SPDX-License-Identifier: Apache-2.0
"""formhp-statecache-1029: FORMHP-STATECACHE -- only the ACTIVE GDN
states in VRAM, snapshots/checkpoints/anchors in pinned host RAM behind the same addresses; the KV ladder from Basalt's 4096
start with the demand air. No GPU: the CUDA driver is a fake, the tensor a CPU buffer at the reserved address."""

from __future__ import annotations

import dataclasses
import random
import types

import pytest
import torch

from flliper.srt import formhp_gdn_state as G
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_statecache as S
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from test_formhp_gdn_state_1026 import QWEN38_FLASH_NEXT, _sa

MIB = 1 << 20
GIB = 1 << 30
G2 = 2 * MIB
SLOT_LAYER = 3 * MIB // 2  # Qwen3.8-Flash-Next: 48 v-heads x 128 x 128 bf16 = 1.5 MiB per slot and GDN layer
FORM_B = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_MAMBA_SSM_DTYPE", "bfloat16")
    for k in ("FLLIPER_FORMHP_GDN_ANCHOR_TOKENS", "FLLIPER_MAMBA_CONV_DTYPE", S.ENV, S.ENV_SPARE, S.ENV_ANCHOR_TOKENS,
              S.ENV_RECLAIM, "FLLIPER_FORMHP_KV_SMALLSTART", "FLLIPER_FORMHP_KV_STAGE_TOKENS", "FLLIPER_FORMHP_KV_AIR_DEMAND"):
        monkeypatch.delenv(k, raising=False)
    S._STATE.clear()
    S._DETACHED.clear()
    yield
    S._STATE.clear()
    S._DETACHED.clear()


# ------------------------------------------------------------------------------------------------------------------------
# switches and geometry
# ------------------------------------------------------------------------------------------------------------------------
def test_armed_default_on_form_b_group_d_only():
    assert S.armed(FORM_B)
    assert not S.armed({**FORM_B, S.ENV: "0"})
    assert not S.armed({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "P"})
    assert not S.armed({"FLLIPER_PDFLIP_GROUP": "D"})
    assert S.spare_slots({}) == 1 and S.spare_slots({S.ENV_SPARE: "3"}) == 3 and S.spare_slots({S.ENV_SPARE: "x"}) == 1
    assert S.reclaim_every_s({}) == 2.0 and S.reclaim_every_s({S.ENV_RECLAIM: "0"}) == 0.0
    assert S.anchor_tokens(524288, {}) == 524288 and S.anchor_tokens(524288, {S.ENV_ANCHOR_TOKENS: "131072"}) == 131072


def test_hot_range_ends_on_a_granule():
    # 6 seats + 1 spare = 7; (7 + 1) x 1.5 MiB = 12 MiB = 6 granules -> 7
    assert S.hot_slot_count(6, {}, layer_slot_bytes=SLOT_LAYER, granule=G2) == 7
    # 6 + 2 = 8 -> 9 slots x 1.5 MiB is not whole granules -> 11 (12 x 1.5 = 18 MiB)
    assert S.hot_slot_count(6, {S.ENV_SPARE: "2"}, layer_slot_bytes=SLOT_LAYER, granule=G2) == 11
    assert S.hot_slot_count(6, {}) == 7  # no geometry: no rounding
    # the pool's stride is whole granules: 62 -> 63 (64 x 1.5 MiB = 96 MiB)
    assert S.aligned_pool_slots(62, SLOT_LAYER, G2) == 63 and S.aligned_pool_slots(63, SLOT_LAYER, G2) == 63


@pytest.mark.parametrize("seed", range(40))
def test_plan_runs_cover_every_hot_byte_and_nothing_else_is_vram_without_need(seed):
    rnd = random.Random(seed)
    layers, slots = rnd.randint(1, 6), rnd.randint(2, 40)
    slot_bytes = rnd.choice([SLOT_LAYER, 4096, 3 * 4096, MIB + 512, 5 * MIB])
    hot = rnd.randint(0, slots - 1)
    g = rnd.choice([G2, 4096 * 16])
    runs = S.plan_runs(layers, slots, slot_bytes, hot, g)
    total = layers * slots * slot_bytes
    assert runs[0].offset == 0 and sum(r.length for r in runs) == -(-total // g) * g
    for a, b in zip(runs, runs[1:]):
        assert a.offset + a.length == b.offset and a.device != b.device  # contiguous, merged
    dev = [(r.offset, r.offset + r.length) for r in runs if r.device]

    def in_dev(x):
        return any(lo <= x < hi for lo, hi in dev)

    for layer in range(layers):
        base = layer * slots * slot_bytes
        for byte in (base, base + (hot + 1) * slot_bytes - 1):
            assert in_dev(byte)  # ids 0..hot of every layer are VRAM
        for lo, hi in dev:  # a VRAM granule always holds a hot byte of some layer
            pass
    for r in runs:
        if not r.device:
            continue
        for gi in range(r.offset // g, (r.offset + r.length) // g):
            lo, hi = gi * g, (gi + 1) * g
            assert any(max(lo, L * slots * slot_bytes) < min(hi, L * slots * slot_bytes + (hot + 1) * slot_bytes)
                       for L in range(layers))
    d, h = S.split_bytes(runs)
    assert d + h == sum(r.length for r in runs)


# ------------------------------------------------------------------------------------------------------------------------
# the plan's GDN post: 35 sets x 56.11 MiB = 2.147 GiB (boot 190b) -> active states in VRAM, the rest host RAM
# ------------------------------------------------------------------------------------------------------------------------
def test_post_books_the_active_states_only_and_names_the_host_ram(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ONE_PIECE", "0")          # the pool that lies layer by layer; the other one: test_qwen_slots_in_one_piece_1228
    sa = _sa(max_running_requests=6, chunked_prefill_size=16384)
    # the elastic all-VRAM post of boot 190b: anchors of the 65536 stage, the conv tail up to the 524288 ceiling
    off = dataclasses.replace(G.post_from_server_args(sa, "", 65536, QWEN38_FLASH_NEXT, statecache=False),
                              top_tokens=524288)
    on =G.post_from_server_args(sa, "", 524288, QWEN38_FLASH_NEXT, statecache=True)
    # the line of boot 190b: 30 seat slots + 4 anchors + 1 padding = 35 x 56.11 MiB + 7 spec rows -> 2.147 GiB
    assert off.seat_slots == 30 and off.anchors == 4 and off.pool_slots == 34
    assert abs(off.total_gib - 2.147) < 0.002
    g = on.geometry
    assert on.statecache is not None and on.hot_slots == 7 and not on.elastic
    # pool: 30 seat slots + 32 anchors (524288 / 16384) + 1 alignment = 63, born with 64 ids (slot 0)
    assert on.anchors == 32 and on.align_slots == 1 and on.pool_slots == 63
    # VRAM: ids 0..7 SSM (8 x 54 MiB) + the conv rows of all 64 ids + the 7 spec rows
    assert on.state_bytes == 8 * g.ssm_slot_bytes + 64 * g.conv_slot_bytes
    assert on.total_bytes == on.state_bytes + on.spec_bytes
    assert abs(on.total_gib - 0.726) < 0.002
    assert off.total_gib - on.total_gib > 1.42  # 1.42 GiB of the 5090 go back to expert slots
    # host RAM: 56 ids x 54 MiB pinned (24 seat track/donation/pin + 32 anchors + 1 alignment - 1 hot spare)
    assert on.host_bytes == 56 * g.ssm_slot_bytes
    line = on.line()
    assert "FORMHP-STATECACHE" in line and "pinned host RAM" in line and "56 snapshot/checkpoint ids" in line
    assert "- 1 hot spare" in line and "spec rollback holds no state set" in line
    assert on.for_context(4096) is on  # the host anchors cover their own depth
    assert G.runtime_charge_bytes(on, 63, 63, int(g.slot_bytes)) == on.state_bytes
    assert G.runtime_charge_bytes(on, 63, 63, 0) == 0  # a peer: no GDN head


def test_post_follows_the_env_switch_when_no_gathered_answer(monkeypatch):
    sa = _sa()
    for k, v in FORM_B.items():
        monkeypatch.setenv(k, v)
    assert G.post_from_server_args(sa, "", 524288, QWEN38_FLASH_NEXT).statecache is not None
    monkeypatch.setenv(S.ENV, "0")
    assert G.post_from_server_args(sa, "", 524288, QWEN38_FLASH_NEXT).statecache is None


# ------------------------------------------------------------------------------------------------------------------------
# the allocator: active states take VRAM ids, everything else host-RAM ids; success exactly as the plain allocator
# ------------------------------------------------------------------------------------------------------------------------
def _alloc(size=12, hot=3):
    a = MambaSlotAllocator(size, "cpu")
    if hot is not None:
        a.set_hot_limit(hot)
    return a


def test_active_draws_take_vram_ids_and_snapshots_host_ram_ids():
    a = _alloc()
    assert a.free_slots.tolist()[:3] == [1, 2, 3]
    acts = [int(a.alloc_hot(1)) for _ in range(3)]
    snaps = [int(a.alloc(1)) for _ in range(4)]
    assert sorted(acts) == [1, 2, 3] and all(s > 3 for s in snaps)
    # hot ids exhausted: an active draw takes a host-RAM id (correct, slower) rather than failing
    assert int(a.alloc_hot(1)) > 3
    a.free(torch.tensor([2]))
    assert int(a.alloc_hot(1)) == 2  # a freed hot id goes to the FRONT
    a.alloc_group_begin(4)
    assert a._alloc_iter is None  # no pre-draw: it would serve an active and a snapshot alike


def test_snapshot_draw_takes_a_vram_id_only_when_every_host_ram_id_is_taken():
    a = _alloc(size=6, hot=3)
    got = [int(a.alloc(1)) for _ in range(3)]
    assert sorted(got) == [4, 5, 6]
    assert int(a.alloc(1)) in (1, 2, 3)


def test_off_is_the_plain_fifo_and_alloc_hot_is_alloc():
    a = _alloc(hot=None)
    assert a.hot_limit is None
    assert [int(a.alloc_hot(1)) for _ in range(3)] == [1, 2, 3] and [int(a.alloc(1)) for _ in range(2)] == [4, 5]
    a.free(torch.tensor([2]))
    assert a.free_slots.tolist()[-1] == 2


@pytest.mark.parametrize("seed", range(25))
def test_success_pattern_equals_the_plain_allocator(seed):
    # the success / None pattern is a pure count either way (rank unanimity, the uniform mamba floor)
    rnd = random.Random(seed)
    plain, split = _alloc(size=16, hot=None), _alloc(size=16, hot=5)
    held_p, held_s = [], []
    for _ in range(200):
        op = rnd.random()
        if op < 0.55:
            n = rnd.choice([1, 1, 2])
            hot = rnd.random() < 0.4
            gp = plain.alloc(n)
            gs = (split.alloc_hot if hot else split.alloc)(n)
            assert (gp is None) == (gs is None)
            if gp is not None:
                held_p.append(gp)
                held_s.append(gs)
        elif held_p:
            i = rnd.randrange(len(held_p))
            plain.free(held_p.pop(i))
            split.free(held_s.pop(i))
        assert plain.available_size() == split.available_size()
    ids = sorted(int(x) for t in held_s for x in t.reshape(-1).tolist())
    assert len(ids) == len(set(ids))  # never one id twice


# ------------------------------------------------------------------------------------------------------------------------
# the tensor: a fake CUDA driver (the VMM calls), a CPU buffer at the reserved address
# ------------------------------------------------------------------------------------------------------------------------
class FakeDriver:
    def __init__(self, gran=G2, attrs=None):
        self.gran = gran
        self.attrs = {102: 1, 141: 1, 134: 0} if attrs is None else attrs
        self.calls = []
        self.buf = None

    def device(self, ordinal=None):
        return 0 if ordinal is None else int(ordinal)

    def attr(self, a, dev):
        if a not in self.attrs:
            raise S.StateCacheError(f"attr {a}")
        return self.attrs[a]

    def granularity(self, device, loc):
        return self.gran

    def reserve(self, size, align):
        self.buf = torch.zeros(size, dtype=torch.uint8)
        self.calls.append(("reserve", size, align))
        return int(self.buf.data_ptr())

    def create(self, size, device, loc):
        self.calls.append(("create", size, device, loc))
        return len(self.calls)

    def map(self, ptr, size, handle):
        self.calls.append(("map", ptr - int(self.buf.data_ptr()), size, handle))

    def release(self, h):
        self.calls.append(("release", h))

    def set_access(self, ptr, size, dev):
        self.calls.append(("access", ptr - int(self.buf.data_ptr()), size, dev))

    def unmap(self, ptr, size):
        self.calls.append(("unmap", ptr - int(self.buf.data_ptr()), size))

    def address_free(self, ptr, size):
        self.calls.append(("free_va", ptr - int(self.buf.data_ptr()), size))

    def as_tensor(self, ptr, nbytes):
        assert ptr == int(self.buf.data_ptr())
        return self.buf[:nbytes]


def _born(drv=None, layers=4, slots=16, hot=7):
    drv = drv or FakeDriver()
    t = S.born_temporal(layers, slots, (48, 128, 128), torch.bfloat16, "cuda:0", hot, driver=drv, as_tensor=drv.as_tensor)
    return drv, t


def test_born_tensor_maps_vram_for_the_hot_ids_and_host_numa_for_the_rest():
    drv, t = _born()
    assert tuple(t.shape) == (4, 16, 48, 128, 128) and t.dtype == torch.bfloat16
    creates = [c for c in drv.calls if c[0] == "create"]
    maps = [c for c in drv.calls if c[0] == "map"]
    assert len(creates) == len(maps) and len([c for c in drv.calls if c[0] == "release"]) == len(creates)
    runs = S._STATE["runs"]
    assert [(c[1], c[2]) for c in creates] == [(r.length, r.device) for r in runs]
    assert all(c[3] == (0 if c[2] else 0) for c in creates)  # device 0 / NUMA node 0
    assert [(m[1], m[2]) for m in maps] == [(r.offset, r.length) for r in runs]
    va = drv.calls[0][1]
    assert drv.calls[-1] == ("access", 0, va, 0)
    # 4 layers x 16 slots x 1.5 MiB = 24 MiB per layer = 12 granules; ids 0..7 = 12 MiB = 6 granules VRAM per layer
    assert S._STATE["device_bytes"] == 4 * 12 * MIB and S._STATE["host_bytes"] == 4 * 12 * MIB
    assert runs[0].device and len(runs) == 8
    assert int(t.data_ptr()) == S._STATE["ptr"] and not bool(t.any())  # zeroed


def test_born_refuses_a_tensor_that_does_not_start_in_vram():
    with pytest.raises(S.StateCacheError, match="must start with a VRAM granule"):
        S.born_temporal(1, 4, (48, 128, 128), torch.bfloat16, "cuda:0", -1, driver=FakeDriver(),
                        as_tensor=lambda p, n: None)


def test_born_refuses_vram_beyond_the_planned_granule():
    # 2 hot ids + padding = 4.5 MiB per layer: 6 MiB at the planned 2 MiB granule, 8 MiB at a 4 MiB driver granule
    with pytest.raises(S.StateCacheError, match="unbooked VRAM"):
        _born(FakeDriver(gran=4 * MIB), layers=2, slots=16, hot=2)
    S._STATE.clear()
    _drv, _t = _born(FakeDriver(gran=4 * MIB), layers=2, slots=16, hot=7)  # 12 MiB either way: equal, booked
    assert S._STATE["device_bytes"] == 2 * 12 * MIB


def test_supported_probes_the_real_path_and_is_named(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    drv = FakeDriver()
    ok, why, g = S.supported(drv)
    assert ok and g == G2 and "probe ok" in why
    kinds = [c[0] for c in drv.calls]
    # one granule of host-NUMA memory through create, reserve, map, access -- and all the way back
    assert kinds == ["create", "reserve", "map", "access", "unmap", "free_va", "release"]
    assert drv.calls[0][1:] == (G2, False, 0)
    ok, why, g = S.supported(FakeDriver(attrs={102: 1, 141: 0}))
    assert not ok and g == 0 and "attribute 141" in why
    ok, why, _g = S.supported(FakeDriver(attrs={102: 0, 141: 1}))
    assert not ok and "attribute 102" in why
    ok, why, _g = S.supported(FakeDriver(attrs={}))
    assert not ok and "StateCacheError" in why

    class MemlockDriver(FakeDriver):
        def create(self, size, device, loc):
            raise S.StateCacheError("FORMHP-STATECACHE: cuMemCreate(host NUMA 2 MiB) failed: CUresult 2 "
                                    "CUDA_ERROR_OUT_OF_MEMORY")

    ok, why, g = S.supported(MemlockDriver())
    assert not ok and g == 0 and "probe failed" in why and "OUT_OF_MEMORY" in why

    class MapFails(FakeDriver):
        def map(self, ptr, size, handle):
            raise S.StateCacheError("cuMemMap failed")

    drv = MapFails()
    ok, why, _g = S.supported(drv)
    assert not ok and [c[0] for c in drv.calls] == ["create", "reserve", "free_va", "release"]  # nothing left behind


def test_post_prices_the_probed_granule():
    sa = _sa(max_running_requests=6, chunked_prefill_size=16384)
    on2 = G.post_from_server_args(sa, "", 524288, QWEN38_FLASH_NEXT, statecache=True)
    on4 = G.post_from_server_args(sa, "", 524288, QWEN38_FLASH_NEXT, statecache=True, statecache_granule=4 * MIB)
    assert on2.statecache.granule == G2 and on4.statecache.granule == 4 * MIB
    # a 4 MiB granule: (A + 1) x 1.5 MiB must be whole 4 MiB granules -> A = 7 still (12 MiB), the pool 63 -> 63
    assert on4.hot_slots == 7 and on4.state_bytes >= on2.state_bytes


# ------------------------------------------------------------------------------------------------------------------------
# engage: the host (born pool, self-test), a peer (same id order), a host whose pool was not born with the placement
# ------------------------------------------------------------------------------------------------------------------------
def _pools(t, size):
    alloc = _alloc(size=size, hot=None)
    pool = types.SimpleNamespace(size=size, mamba_cache=types.SimpleNamespace(temporal=t))
    return types.SimpleNamespace(mamba_allocator=alloc, mamba_pool=pool), alloc


def _boot(monkeypatch, role, size, hot=7):
    from flliper.srt import formhp_construct as fc

    post = types.SimpleNamespace(statecache=S.StateCacheGeom(hot_slots=hot), pool_slots=size)
    monkeypatch.setattr(fc, "get_process_boot", lambda: (types.SimpleNamespace(gdn_post=post), role))


def test_engage_host_sets_the_limit_and_runs_the_selftest(monkeypatch):
    _drv, t = _born(slots=16, hot=7)
    rtp, alloc = _pools(t, 15)
    monkeypatch.setattr(S, "selftest", lambda pool: "FORMHP-STATECACHE selftest ok: (stub)")
    assert S.engage(rtp) == "FORMHP-STATECACHE selftest ok: (stub)"
    assert alloc.hot_limit == 7 and S.engaged()["allocator"] is alloc
    assert S.engage(rtp) is None  # once


def test_engage_refuses_a_pool_that_is_not_the_born_one(monkeypatch):
    _born(slots=16, hot=7)
    rtp, _alloc_ = _pools(torch.zeros(4), 15)
    with pytest.raises(S.StateCacheError, match="not the one born"):
        S.engage(rtp)


def test_engage_peer_keeps_the_hosts_id_order(monkeypatch):
    _boot(monkeypatch, "worker", 15)
    rtp, alloc = _pools(torch.zeros(1), 15)
    line = S.engage(rtp)
    assert alloc.hot_limit == 7 and "peer" in line


def test_engage_host_whose_pool_was_born_whole_is_a_named_refusal(monkeypatch):
    _boot(monkeypatch, "host", 15)
    rtp, _a = _pools(torch.zeros(1), 15)
    with pytest.raises(S.StateCacheError, match="born whole in VRAM"):
        S.engage(rtp)


def test_engage_without_a_priced_placement_is_a_no_op(monkeypatch):
    _boot(monkeypatch, "worker", 99)  # another pool size: not the planned GDN pool
    rtp, alloc = _pools(torch.zeros(1), 15)
    assert S.engage(rtp) is None and alloc.hot_limit is None


# ------------------------------------------------------------------------------------------------------------------------
# RECLAIM: a tree state in a VRAM id moves to a free host-RAM id (after an LRU eviction when none is free)
# ------------------------------------------------------------------------------------------------------------------------
class FakeView:
    anchors_by_test = []

    def __init__(self, cache):
        self.kind, self.why, self.cache = "unified", "", cache

    def anchors(self):
        return [a for a in FakeView.anchors_by_test if a.slot not in self.cache.evicted]


class FakeTree:
    def __init__(self, alloc, evict_slots=()):
        self.alloc, self.evict_slots, self.evicted, self.evict_calls = alloc, list(evict_slots), set(), []

    def evict(self, params):
        self.evict_calls.append(params.mamba_num)
        n = 0
        for s in self.evict_slots[: params.mamba_num]:
            self.alloc.free(torch.tensor([s]))
            self.evicted.add(s)
            n += 1
        return types.SimpleNamespace(mamba_num_evicted=n)


def _engaged_alloc(monkeypatch, size=15, hot=7):
    _drv, t = _born(slots=size + 1, hot=hot)
    rtp, alloc = _pools(t, size)
    monkeypatch.setattr(S, "selftest", lambda pool: "stub")
    S.engage(rtp)
    from flliper.srt.pdflip import d_seat_compact as C

    monkeypatch.setattr(C, "TreeView", FakeView)
    return alloc, C


def test_reclaim_moves_unpinned_tree_states_out_of_vram_ids(monkeypatch):
    alloc, C = _engaged_alloc(monkeypatch)
    # every host-RAM id but two taken by snapshots, then two snapshots land in VRAM ids 7 and 6
    cold = [int(alloc.alloc(1)) for _ in range(8)]
    assert sorted(cold) == list(range(8, 16))
    alloc.free(torch.tensor([9, 12]))
    leaked = [int(alloc.alloc(1)) for _ in range(2)] + [int(alloc.alloc(1)) for _ in range(2)]
    assert sorted(leaked[2:]) == [6, 7]  # host-RAM ids gone: the snapshots took VRAM ids
    alloc.free(torch.tensor([8]))  # a finished request's ping-pong slot
    FakeView.anchors_by_test = [C.Anchor(node="n7", slot=7, pinned=False, backed=True),
                                C.Anchor(node="n6", slot=6, pinned=True, backed=True),
                                C.Anchor(node="n10", slot=10, pinned=False, backed=True)]
    seen = {}

    def compact(cache, al, movers, free_cold):
        seen["m"], seen["d"] = [a.slot for a in movers], list(free_cold)
        return len(movers)

    tree = FakeTree(alloc)
    moved, evicted = S.reclaim(types.SimpleNamespace(tree_cache=tree), compact=compact)
    assert (moved, evicted) == (1, 0) and seen == {"m": [7], "d": [8]} and tree.evict_calls == []


def test_reclaim_evicts_lru_first_when_no_host_ram_id_is_free(monkeypatch):
    alloc, C = _engaged_alloc(monkeypatch)
    for _ in range(8):
        alloc.alloc(1)
    assert int(alloc.alloc(1)) == 7  # host-RAM ids gone
    FakeView.anchors_by_test = [C.Anchor(node="n7", slot=7, pinned=False, backed=False),
                                C.Anchor(node="n11", slot=11, pinned=False, backed=True)]
    tree = FakeTree(alloc, evict_slots=[11])
    seen = {}
    moved, evicted = S.reclaim(types.SimpleNamespace(tree_cache=tree),
                               compact=lambda c, a, m, d: seen.setdefault("p", ([x.slot for x in m], d)) and len(m))
    assert tree.evict_calls == [1] and evicted == 1 and moved == 1 and seen["p"] == ([7], [11])


def _sched(n_running=0, chunked=None, cur=None, tree=None):
    return types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[object() for _ in range(n_running)]),
                                 chunked_req=chunked, cur_batch=cur, last_batch=None, tree_cache=tree)


def test_tick_reclaims_only_in_idle_rounds_and_rate_limits_it(monkeypatch):
    alloc, _C = _engaged_alloc(monkeypatch)
    calls = []
    monkeypatch.setattr(S, "reclaim", lambda sched, now=None, cause="": calls.append((now, cause)) or (0, 0))
    busy = _sched(n_running=2)
    a1, a2 = alloc.alloc_hot(1), alloc.alloc_hot(1)  # the two running requests' active states
    S.tick(busy, now=10.0)  # issues the census
    S.tick(busy, now=10.1)  # reads it: 7 - 5 free hot - 2 actives = 0 -> nothing
    assert calls == [] and S._STATE["leak_est"] == 0
    for _ in range(8):
        alloc.alloc(1)
    alloc.alloc(1)  # a snapshot in a VRAM id (not strict: before the detach)
    for t in (10.5, 10.6, 10.7):
        S.tick(busy, now=t)
    assert S._STATE["leak_est"] == 1 and calls == []  # MUSS-2: never while a round can be in flight
    S.tick(_sched(n_running=0, chunked=object()), now=10.8)
    assert calls == []  # a chunked request is not idle
    S.tick(_sched(n_running=0, cur=types.SimpleNamespace(reqs=[object()])), now=10.9)
    assert calls == []  # a batch cut but not merged is not idle
    idle = _sched()
    S.tick(idle, now=11.0)
    assert [c[0] for c in calls] == [11.0] and "idle" in calls[0][1]
    S.tick(idle, now=11.5)
    assert len(calls) == 1  # rate-limited (2 s)
    S.tick(idle, now=13.1)
    assert [c[0] for c in calls] == [11.0, 13.1]
    monkeypatch.setenv(S.ENV_RECLAIM, "0")
    S.tick(idle, now=20.0)
    assert len(calls) == 2
    line = S.status_line()
    assert "free hot" in line and "reclaim runs=" in line and "strict=off" in line
    assert "empty_streak=2" in line   # formhp-z4f-1114 (the two empty reclaim runs of this test) (review Z4E A5): the idle quiet hold's count of empty runs is on the status line
    del a1, a2


@pytest.mark.parametrize("who", ["in the queue", "launched, its token not out"])
def test_the_reclaim_waits_behind_a_question_and_keeps_its_answer(monkeypatch, who):
    """qwen-1224: at rest, a leak in the books, and in the tick that would look a question has come (24.12.: the look at the tree's values stood 65 ms and more in front of it). It looks when the question has its token."""
    alloc, _C = _engaged_alloc(monkeypatch)
    calls = []
    monkeypatch.setattr(S, "reclaim", lambda sched, now=None, cause="": calls.append(now) or (0, 0))
    busy = _sched(n_running=2)
    a1, a2 = alloc.alloc_hot(1), alloc.alloc_hot(1)
    for _ in range(9):
        alloc.alloc(1)
    for t in (10.0, 10.1, 10.2):
        S.tick(busy, now=t)
    assert S._STATE["leak_est"] == 1 and calls == []
    asked = _sched()
    if who == "in the queue":
        asked.waiting_queue = [object()]
    else:
        asked.last_batch = types.SimpleNamespace(reqs=[], forward_mode=types.SimpleNamespace(is_extend=lambda: True))
    for t in (11.0, 11.1, 14.0):
        S.tick(asked, now=t)
    assert calls == [] and S._STATE["leak_est"] >= 1
    S.tick(_sched(), now=14.1)
    assert calls == [14.1]
    del a1, a2


def test_active_holders_count_a_batch_cut_but_not_merged():
    r1, r2, r3 = object(), object(), object()
    sched = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[r1]), chunked_req=r2,
                                  cur_batch=types.SimpleNamespace(reqs=[r1, r3]), last_batch=None)
    assert S._active_holders(sched) == 3


def test_tick_failure_turns_the_reclaim_off_by_name(monkeypatch):
    alloc, _C = _engaged_alloc(monkeypatch)

    def boom(sched, now=None, cause=""):
        raise RuntimeError("x")

    monkeypatch.setattr(S, "reclaim", boom)
    for _ in range(8):
        alloc.alloc(1)
    alloc.alloc(1)
    S.tick(_sched(), now=1.0)
    S.tick(_sched(), now=1.1)
    assert S._STATE["reclaim_broken"] == "RuntimeError: x"


def test_every_reclaim_run_is_recorded_with_ms_and_cause(monkeypatch):
    alloc, C = _engaged_alloc(monkeypatch)
    FakeView.anchors_by_test = []
    moved, evicted = S.reclaim(types.SimpleNamespace(tree_cache=FakeTree(alloc)), cause="idle, leak_est=1")
    assert (moved, evicted) == (0, 0)
    c = S._STATE["counters"]
    assert c["reclaim_runs"] == 1 and c["reclaim_empty"] == 1 and c["reclaim_ms"] >= 0.0
    cause, m, e, ms, why = S._STATE["reclaim_last"]
    assert cause == "idle, leak_est=1" and (m, e) == (0, 0) and ms >= 0.0 and "no unpinned" in why
    assert "last=" in S.status_line() and "empty=1" in S.status_line()


# ------------------------------------------------------------------------------------------------------------------------
# the REAL reclaim move (d_seat_compact.execute): copy, sync, re-point, free -- in that order (mutant M2)
# ------------------------------------------------------------------------------------------------------------------------
class OrderPool:
    def __init__(self, log, slots):
        self.log = log
        self.mamba_cache = types.SimpleNamespace(conv=[torch.zeros(1, slots, 2)], temporal=torch.zeros(1, slots, 4))

    def copy_from(self, src, dst):
        self.log.append(("copy", src.tolist(), dst.tolist()))
        self.mamba_cache.temporal[:, dst] = self.mamba_cache.temporal[:, src]

    def _sync_device(self):
        self.log.append(("sync",))


class OrderView:
    def __init__(self, cache, log, anchors):
        self.kind, self.why, self.cache, self.log, self._anchors = "unified", "", cache, log, anchors
        self.values = {a.node: torch.tensor([a.slot]) for a in anchors}

    def anchors(self):
        return list(self._anchors)

    def _value(self, node):
        return self.values[node]

    def repoint(self, node, slot):
        self.log.append(("repoint", node, int(slot)))
        self.values[node] = torch.tensor([int(slot)])

    def set_value(self, node, value):
        self.values[node] = value


def test_real_reclaim_copies_syncs_repoints_then_frees(monkeypatch):
    alloc, C = _engaged_alloc(monkeypatch)
    log = []
    for _ in range(8):
        alloc.alloc(1)  # every host-RAM id 8..15 taken
    leaked = int(alloc.alloc(1))  # a snapshot that took VRAM id 7
    assert leaked == 7
    alloc.free(torch.tensor([12]))  # a host-RAM id comes free
    pool = OrderPool(log, 16)
    pool.mamba_cache.temporal[0, 7] = 7.0
    cache = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(mamba_pool=pool), _mamba_anchor_pool={})
    anchors = [C.Anchor(node="n7", slot=7, pinned=False, backed=True)]
    view = OrderView(cache, log, anchors)
    monkeypatch.setattr(C, "TreeView", lambda c: view)
    real_free = alloc.free

    def free(idx):
        log.append(("free", [int(x) for x in idx.reshape(-1).tolist()]))
        real_free(idx)

    monkeypatch.setattr(alloc, "free", free)
    moved, evicted = S.reclaim(types.SimpleNamespace(tree_cache=cache), cause="test")
    assert (moved, evicted) == (1, 0)
    kinds = [e[0] for e in log]
    assert kinds == ["copy", "sync", "repoint", "free"], log
    assert log[0][1:] == ([7], [12]) and log[2] == ("repoint", "n7", 12) and log[3] == ("free", [7])
    assert float(pool.mamba_cache.temporal[0, 12, 0]) == 7.0 and int(view.values["n7"]) == 12
    # the VRAM id is back in the FRONT group (hot ids before every host-RAM id): an active draw takes it
    assert 7 in alloc.free_slots.tolist()[:7] and all(x > 7 for x in alloc.free_slots.tolist()[7:])


# ------------------------------------------------------------------------------------------------------------------------
# STRICT (review Q1 MUSS-1): after the detach a snapshot draw evicts the tree's LRU state instead of taking a VRAM id
# ------------------------------------------------------------------------------------------------------------------------
class LruTree:
    """The tree as the allocator sees it: LRU-ordered states (host-RAM ids under STRICT), evicted oldest first."""

    def __init__(self, alloc):
        self.alloc, self.states, self.evictions = alloc, [], 0

    def insert(self, slot):
        self.states.append(slot)

    def evict(self, n):
        got = 0
        while got < n and self.states:
            self.alloc.free(self.states.pop(0))
            got += 1
        self.evictions += got
        return got


def _census(alloc, hot):
    mark = alloc.census_mark()
    fs = alloc.free_slots
    return (int((fs <= hot).sum()), int((fs > hot).sum()), mark)


def _steady_state(strict: bool, rounds: int = 1500, seed: int = 7, size: int = 63, hot: int = 7, seats: int = 6):
    """6 seats over a full tree: admission (active + 2 ping-pong), chunk donations (the track slot goes to the tree, a
    fresh one replaces it), finish (the kept track goes to the tree, the other ping-pong and the active are freed), LRU
    eviction on a None draw like every call site. The census lags one round. Returns (active draws, cold actives,
    tree states seen in VRAM ids, the allocator)."""
    rnd = random.Random(seed)
    alloc = _alloc(size=size, hot=hot)
    tree = LruTree(alloc)
    alloc.set_cold_strict((lambda: True) if strict else None, tree.evict)

    def draw(fn, n):
        got = fn(n)
        if got is None:
            tree.evict(n)
            got = fn(n)
        assert got is not None
        return got

    running, actives, cold_active, tree_hot, pending = [], 0, 0, 0, None
    for _r in range(rounds):
        if pending is not None:
            alloc.note_census(*pending)
        pending = _census(alloc, hot)
        for req in list(running):
            if rnd.random() < 0.25:  # a chunk boundary / track crossing: the track slot is donated
                new = draw(alloc.alloc, 1)
                tree.insert(req["track"])
                req["track"] = new
            if rnd.random() < 0.08:  # finish
                tree.insert(req["track"])
                alloc.free(req["other"])
                alloc.free(req["active"])
                running.remove(req)
        while len(running) < seats:
            act = draw(alloc.alloc_hot, 1)
            actives += 1
            cold_active += int(int(act) > hot)
            pp = draw(alloc.alloc, 2)
            running.append({"active": act, "track": pp[0:1], "other": pp[1:2]})
        tree_hot += sum(1 for s in tree.states if int(s) <= hot)
    return actives, cold_active, tree_hot, alloc, tree


def test_strict_full_tree_keeps_every_active_state_in_vram():
    actives, cold_active, tree_hot, alloc, tree = _steady_state(strict=True)
    assert actives > 500 and tree.evictions > 100  # the tree ran full and was evicted from all along
    assert cold_active == 0 and tree_hot == 0
    assert alloc._strict_counters["strict_short"] == 0


def test_without_strict_the_full_tree_puts_active_states_in_host_ram():
    # the reviewer's finding (88 % cold actives without the fix): the test above is what tells the two apart (M3)
    actives, cold_active, tree_hot, _alloc_, _tree = _steady_state(strict=False)
    assert cold_active > actives // 4 and tree_hot > 0


def test_strict_is_off_before_the_detach(monkeypatch):
    alloc, _C = _engaged_alloc(monkeypatch)
    assert not S.strict_now()
    for _ in range(8):
        alloc.alloc(1)
    assert int(alloc.alloc(1)) == 7  # the pure count: the peers' replicas draw alike
    from flliper.srt import formhp_detach as D

    monkeypatch.setattr(D, "host_is_detached", lambda: True)
    assert S.strict_now()
    monkeypatch.setenv(S.ENV_STRICT, "0")
    assert not S.strict_now()


def test_strict_evicts_through_the_tree_bound_to_the_pool(monkeypatch):
    alloc, _C = _engaged_alloc(monkeypatch)
    from flliper.srt import formhp_detach as D

    monkeypatch.setattr(D, "host_is_detached", lambda: True)
    held = [alloc.alloc(1) for _ in range(8)]  # the tree's states on every host-RAM id
    tree = FakeTree(alloc, evict_slots=[int(held[0])])
    S._STATE["pool"] = None
    rtp = types.SimpleNamespace(tree_cache=tree)
    alloc.set_cold_strict(S.strict_now, S._tree_evictor(rtp))
    got = int(alloc.alloc(1))
    assert tree.evict_calls == [1] and got == int(held[0]) and got > 7
    tree.evict_slots.clear()  # the tree is empty now
    assert alloc._strict_counters == {"strict_evicted": 1, "strict_short": 0}
    # nothing evictable: the draw stays the pure count (a VRAM id), counted
    got = int(alloc.alloc(1))
    assert got <= 7 and alloc._strict_counters["strict_short"] == 1


def test_census_bounds_never_overstate_the_host_ram_part():
    alloc = _alloc(size=20, hot=5)
    assert (alloc._hot_lb, alloc._cold_lb) == (5, 15)
    mark = alloc.census_mark()
    a = alloc.alloc(3)  # 3 host-RAM ids after the census was issued
    alloc.note_census(5, 15, mark)
    assert alloc._cold_lb == 12
    alloc.free(a)  # a free of unknown kind is not counted
    assert alloc._cold_lb == 12
    alloc.note_census(5, 15, alloc.census_mark())
    assert alloc._cold_lb == 15


# ------------------------------------------------------------------------------------------------------------------------
# the KV start: Basalt's 4096 (generate.cpp:2612 kKvElasticFloorBatch), doubling to the 65536 step; the demand air
# ------------------------------------------------------------------------------------------------------------------------
def test_default_ladder_and_its_notaus():
    assert ke.default_stage_list(524288)[:6] == [4096, 8192, 16384, 32768, 65536, 131072]
    assert ke.default_stage_list(524288, small_start=False)[0] == 65536
    assert ke.default_stage_list(20000)[-1] == 16384  # below the step: only the doubling part (the top is added after)
    assert ke.small_start_on({}) and not ke.small_start_on({"FLLIPER_FORMHP_KV_SMALLSTART": "0"})
    assert ke.stage_tokens({})[:2] == (4096, 8192)


def test_boot_floor_is_the_first_stage_on_the_form_b_host_only(monkeypatch):
    env = {**FORM_B}
    monkeypatch.setattr(ke, "host_process", lambda: True)
    assert ke.boot_floor_tokens(env=env) == 4096
    assert ke.boot_floor_tokens(env={**env, "FLLIPER_FORMHP_KV_SMALLSTART": "0"}) == 4096  # never above the small start
    assert ke.boot_floor_tokens(is_draft_worker=True, env=env) == 0
    assert ke.boot_floor_tokens(is_form_a_worker=True, env=env) == 0
    assert ke.boot_floor_tokens(env={**env, "FLLIPER_FORMHP_KV_ELASTIC": "0"}) == 0
    monkeypatch.setattr(ke, "host_process", lambda: False)
    assert ke.boot_floor_tokens(env=env) == 0


def test_demand_air_follows_the_running_seats_and_the_chunk():
    req = types.SimpleNamespace
    idle = req(running_batch=req(reqs=[]), chunked_req=None)
    assert ke.demand_air(idle, 16384, 9, 2) == 0
    two = req(running_batch=req(reqs=[1, 2]), chunked_req=None)
    assert ke.demand_air(two, 16384, 9, 2) == 2 * 9 * 3
    ch = req(origin_input_ids=list(range(5000)), prefix_indices=list(range(1000)))
    busy = req(running_batch=req(reqs=[1]), chunked_req=ch)
    assert ke.demand_air(busy, 16384, 9, 2) == 27 + 4000
    big = req(origin_input_ids=list(range(50000)), prefix_indices=[])
    assert ke.demand_air(req(running_batch=None, chunked_req=big), 16384, 9, 1) == 16384
    assert ke.air_demand_on({}) and not ke.air_demand_on({"FLLIPER_FORMHP_KV_AIR_DEMAND": "0"})


def test_kv_floor_takes_the_corridor_but_never_the_near_oom_line():
    # review Q1 SOLL-4: the floor lifts a short budget out of the soft corridor, the 400 MiB line stays hard
    assert ke.floor_physical_refusal(50 * MIB, 60 * MIB, free_bytes=100 * MIB) is None  # no shortfall: no question
    assert ke.floor_physical_refusal(500 * MIB, 440 * MIB, free_bytes=1000 * MIB) is None  # 500 MiB left
    why = ke.floor_physical_refusal(500 * MIB, 440 * MIB, free_bytes=800 * MIB)
    assert why is not None and "near-OOM" in why and "300.0 MiB free" in why


def test_selftest_pattern_needs_no_float32_copy_of_the_state():
    slot = torch.zeros(48, 128, 128, dtype=torch.bfloat16)
    pat = S._pattern(slot)
    assert pat.dtype == torch.bfloat16 and pat.shape == slot.shape and len(torch.unique(pat.float())) > 100
