# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 (iii), CPU only): the Mistral host's K/V index keys on their own VMM reservation, their cap elastic -- the K/V first, the expert
tail yields (Basalt basalt-v010 include/basalt/core/expert_cache.hpp:142-154 + src/core/expert_cache.cpp:286-341).

Operation 77940b7d7f: the plan's kv post 2.61 GiB = the index keys of 2 097 152 token slots on the card (8 x 132 B a token) + the resident ring 0.53 GiB;
"#full token: 440673, full token usage: 0.21" -- ~1.6 GiB of keys nobody holds.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch

from flliper.srt import formhp_kv_index_vmm as KI

MIB = 1 << 20


class _VF:
    """A VmmFields stand-in: CPU tensors, field-relative byte claims / releases recorded, a claim refused while ``refuse`` is set."""

    def __init__(self, size):
        self.buf = torch.full((size,), 0xAB, dtype=torch.uint8)
        self.claims, self.releases, self.refuse, self.backed = [], [], False, 0

    def tensor(self, field, off, shape, dtype, fill=0):
        n = 1
        for d in shape:
            n *= int(d)
        return self.buf[off:off + n].view(dtype).view(tuple(shape))

    def claim(self, f, lo, hi):
        if self.refuse:
            raise RuntimeError("ArenaCommitRefused: CUDA_ERROR_OUT_OF_MEMORY")
        self.claims.append((f, lo, hi))
        self.buf[lo:hi] = 0                       # a newly backed granule is zero (VmmFields' claim)
        self.backed += hi - lo
        return hi - lo

    def release_many(self, spans, fence=None):
        self.releases.append(list(spans))
        self.backed -= sum(hi - lo for _f, lo, hi in spans)
        return 0

    def committed_bytes(self):
        return self.backed

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    KI.reset_for_tests()
    monkeypatch.setattr(KI, "wanted", lambda: True)
    yield
    KI.reset_for_tests()


def _alloc(monkeypatch, layers=2, rows=64, width=4, chunk=16):
    from flliper.srt.layers.moe import formhp_arena_vmm as AV

    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_CHUNK_ROWS", str(chunk))
    vf = _VF(layers * rows * width)
    monkeypatch.setattr(AV, "open_fields", lambda dev, sizes, log=print, **kw: (vf, "registered"))
    bufs = KI.alloc_index_buffers("cpu", layers, rows, width, torch.uint8)
    return vf, bufs


def test_the_keys_are_born_on_one_reservation_every_row_backed_and_zero(monkeypatch):
    vf, bufs = _alloc(monkeypatch)
    assert [tuple(b.shape) for b in bufs] == [(64, 4), (64, 4)]
    # every row backed and zero at the birth (torch.zeros), in chunks of 16 rows (64 B) a layer
    assert sorted(vf.claims) == sorted([("ik", l * 256 + c * 64, l * 256 + c * 64 + 64) for l in range(2) for c in range(4)]) and int(vf.buf.sum()) == 0
    a = KI.arena()
    assert a.mapped == a.wanted == 64 and KI.idle_mib_for_lend() == 0.0
    assert KI.device_bytes() == 512 + KI.REPLACEMENT_BYTES


def test_the_plain_buffers_stand_without_the_switch_or_the_vmm_arena(monkeypatch):
    monkeypatch.setattr(KI, "wanted", lambda: False)
    assert KI.alloc_index_buffers("cpu", 2, 64, 4, torch.uint8) is None
    monkeypatch.setattr(KI, "wanted", lambda: True)
    from flliper.srt.layers.moe import formhp_arena_vmm as AV

    monkeypatch.setattr(AV, "open_fields", lambda dev, sizes, log=print, **kw: (None, "attr vmm=0"))
    assert KI.alloc_index_buffers("cpu", 2, 64, 4, torch.uint8) is None and KI.arena() is None


def test_the_arena_releases_and_claims_the_same_rows_of_every_layer(monkeypatch):
    vf, _bufs = _alloc(monkeypatch)
    a = KI.arena()
    assert a.set_mapped(16) == 16
    assert sorted(vf.releases[-1]) == sorted([("ik", l * 256 + c * 64, l * 256 + c * 64 + 64) for l in range(2) for c in (1, 2, 3)])   # whole chunks
    assert a.set_mapped(10) == 16 and len(vf.releases) == 1                          # row 9 lives in the first chunk: it stays whole
    a.wanted = 16
    assert KI.idle_mib_for_lend() == pytest.approx(2 * 48 * 4 / MIB)
    vf.refuse = True
    assert a.set_mapped(32) == 16 and a.stats["refused"] == 1                        # the card has no room yet: nothing new stays
    vf.refuse = False
    assert a.set_mapped(20) == 32 and sorted(vf.claims[-2:]) == [("ik", 64, 128), ("ik", 320, 384)]   # a grow claims the whole chunk


# --- the replicated cap -------------------------------------------------------------------------------------------------------------------
class _Alloc:
    """A paged allocator: pages 1..n, the free ids in ``free_pages``, ``available_size`` in tokens."""

    def __init__(self, n=1000, page=4, live=()):
        self.num_pages, self.page_size = n, page
        live = set(live)
        self.free_pages = torch.tensor([p for p in range(1, n + 1) if p not in live], dtype=torch.int64)
        self.release_pages = torch.empty(0, dtype=torch.int64)

    def available_size(self):
        return int(self.free_pages.numel()) * self.page_size


class _Sched:
    def __init__(self, alloc, peer_offer=None):
        self.token_to_kv_pool_allocator = alloc
        alloc.get_kvcache = lambda: types.SimpleNamespace(index_k_buffer_pool=[])   # the Scheduler holds the allocator; the pool is its kvcache
        self.waiting_queue, self.chunked_req, self.max_running_requests = [], None, 8
        self.running_batch = types.SimpleNamespace(reqs=[])
        self.peer_offer = peer_offer
        self.offers = []

    def _pdflip_group_min_ints(self, vals):
        self.offers.append(list(vals))
        return [min(int(vals[0]), int(self.peer_offer)) if self.peer_offer is not None else int(vals[0])]


@pytest.fixture
def ctl(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_AIR_TOKENS", "40")       # 10 pages of 4 tokens
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_CHUNK_ROWS", "4")       # a chunk = one page of rows
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_EVAL_TICKS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_SHRINK_EVALS", "3")
    monkeypatch.setattr(KI, "slots_needed", lambda r: int(r.rows))
    caps = []
    monkeypatch.setattr(KI, "_engage", lambda alloc, pages, page: caps.append(int(pages)))
    c = KI.KvIndexCtl()
    c.caps = caps
    return c


def test_the_cap_shrinks_after_the_hysteresis_and_never_under_a_live_page(monkeypatch, ctl):
    """MUTANT (no hysteresis): the cap would fall at the first look -- a burst of short requests would flap it."""
    alloc = _Alloc(n=1000, page=4, live=range(1, 61))                 # 60 live pages, the highest 60
    s = _Sched(alloc)
    assert ctl.tick(s) is None and ctl.tick(s) is None and ctl.caps == []
    assert ctl.tick(s) == "shrink" and ctl.caps == [70]               # 60 live + 0 admissions + 10 air
    assert ctl.cap == 70
    alloc2 = _Alloc(n=1000, page=4, live=list(range(1, 11)) + [900])  # 11 live pages, one of them high
    c2 = KI.KvIndexCtl()
    c2.caps = ctl.caps
    monkeypatch.setattr(KI, "_engage", lambda alloc, pages, page: c2.caps.append(int(pages)))
    for _ in range(3):
        c2.tick(_Sched(alloc2))
    assert c2.cap == 901                                              # never under the live page 900


def _inline(a):
    from flliper.srt.formhp_hostkv import HostKvWorker

    a._worker = HostKvWorker(inline=True)                             # the page thread's jobs run in the caller: deterministic
    return a


def test_a_grow_maps_the_rows_first_and_engages_the_group_min(monkeypatch, ctl):
    vf, _bufs = _alloc(monkeypatch, layers=2, rows=4004, width=4, chunk=4)    # rows for 1000 pages of 4 (+ a page)
    a = _inline(KI.arena())
    alloc = _Alloc(n=1000, page=4, live=range(1, 61))
    s = _Sched(alloc, peer_offer=10 ** 9)
    for _ in range(3):
        ctl.tick(s)
    assert ctl.cap == 70 and a.mapped == (70 + 1) * 4                 # the rows above the cap went back to the driver
    assert KI.idle_mib_for_lend() == pytest.approx((4004 - 284) * 4 * 2 / MIB)
    # a 400-token request waits: 60 live + 100 pages + 10 air = 170 -> rows mapped first, then the group's MIN engaged
    s.waiting_queue = [types.SimpleNamespace(rows=400)]
    assert ctl.tick(s) == "grow" and ctl.caps[-1] == 170 and a.mapped == 172 * 4    # one chunk mapped ahead (k48 (iii) g)
    assert s.offers[-1] == [170]


def test_a_grow_the_card_cannot_back_yet_waits_and_keeps_the_lend_off_the_wanted_rows(monkeypatch, ctl):
    """MUTANT (the cap engaged before the rows are backed): a slot above the backed rows would read the replacement page."""
    vf, _bufs = _alloc(monkeypatch, layers=2, rows=4004, width=4, chunk=4)
    a = _inline(KI.arena())
    alloc = _Alloc(n=1000, page=4, live=range(1, 61))
    s = _Sched(alloc, peer_offer=10 ** 9)
    for _ in range(3):
        ctl.tick(s)
    vf.refuse = True                                                  # the lend still holds the memory
    s.waiting_queue = [types.SimpleNamespace(rows=400)]
    assert ctl.tick(s) is None and ctl.cap == 70 and s.offers[-1] == [70]     # the host offers what it backed: the cap stays
    assert a.wanted == 171 * 4                                        # ... and the lend may not fill the rows the K/V wants
    assert KI.idle_mib_for_lend() == pytest.approx((4004 - 684) * 4 * 2 / MIB)
    vf.refuse = False
    assert ctl.tick(s) == "grow" and ctl.cap == 170


def test_a_peer_that_offers_less_holds_the_whole_group(monkeypatch, ctl):
    """MUTANT (a rank-local cap): the ranks' available_size would part -- the MIN is what every rank engages."""
    alloc = _Alloc(n=1000, page=4, live=range(1, 61))
    s = _Sched(alloc, peer_offer=120)
    for _ in range(3):
        ctl.tick(s)
    s.waiting_queue = [types.SimpleNamespace(rows=400)]
    ctl.tick(s)
    assert ctl.caps[-1] == 120 and ctl.cap == 120


def test_the_lend_counts_the_released_index_rows_as_room(monkeypatch):
    from flliper.srt import formhp_lend_rows as LR

    class _Arena:
        elastic, slots_boot, k_max, rows_on, plan_gen = True, 10, 60, 10, 0
        layer_va = {0: 50, 1: 50}
        tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=MIB)) for l in range(2)]

        def rows_of(self, l, k):
            return 10 + max(0, min(int(k), 60) - 10)

    z = LR.LendRows(_Arena(), pass_post_mib=20.0)                      # 10 levels of 2 MiB in the pass post
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
    assert z.levels_lendable() == 10 and z.keep_levels(None) == 0 and z.keep_levels(8.0) == 6
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 30.0)
    assert z.levels_lendable() == 25 and z.keep_levels(None) == 15 and z.keep_levels(8.0) == 21


def test_the_ledger_leaves_the_index_reservation_out_of_the_measured_post(monkeypatch):
    from flliper.srt import formhp_lend_vmm as LV
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setattr(LV, "device_bytes", lambda: 100 * MIB)
    monkeypatch.setattr(KI, "device_bytes", lambda: 2112 * MIB)
    assert VL.lendvmm_device_mib() == pytest.approx(2212.0)


def test_the_hook_starts_the_controller_with_the_lowest_free_page_first(monkeypatch):
    alloc = _Alloc(n=100, page=4, live=range(1, 5))
    seen = []
    alloc.set_low_first = lambda every: seen.append(int(every))
    KI.tick(_Sched(alloc))
    assert seen == [64] and KI._STATE["ctl"] is not None
    KI.reset_for_tests()
    s2 = _Sched(alloc)
    alloc.get_kvcache = lambda: types.SimpleNamespace()                   # a pool without index keys (another model): nothing starts
    assert KI.tick(s2) is None and KI._STATE["ctl"] is None
    monkeypatch.setenv(KI.ENV, "0")
    assert KI.tick(_Sched(alloc)) is None and KI._STATE["ctl"] is None


def test_a_host_hit_still_needs_its_slots():
    """MUTANT (the prefill's price, formhp_chunk_fit.uncached_rows): a 300k-token session coming back from L3 would count 0 slots and the cap would not
    grow before its load-back."""
    req = types.SimpleNamespace(origin_input_ids=list(range(1000)), prefix_indices=list(range(200)), host_hit_length=800, num_matched_prefix_tokens=800)
    assert KI.slots_needed(req) == 800
    assert KI.slots_needed(types.SimpleNamespace(origin_input_ids=None, prefix_indices=None)) == 0


def test_the_pool_is_found_through_the_allocator_the_scheduler_holds():
    """MUTANT (``sched.token_to_kv_pool``, which the Scheduler does not have): a8a55e3a10 / 9f22f5027f never started the controller -- no cap line."""
    pool = types.SimpleNamespace(index_k_buffer_pool=[])
    sched = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: pool))
    assert KI.kv_pool_of(sched) is pool
    assert getattr(sched, "token_to_kv_pool", None) is None


def test_the_controller_caps_the_token_allocator_of_the_mistral_host(monkeypatch):
    """9f95a3745c: "FORMHP-KVINDEX ON" and not one cap line. The Mistral host's allocator is the TOKEN allocator (page_size 1, dcp 1:
    mem_cache/allocator/token.py), which has no ``num_pages``. MUTANT (the page count from ``num_pages`` alone, as booted): the controller sees 0 pages and
    never evaluates. MUTANT (the plain cap without the count): every cap reads as the top and is lifted."""
    from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from flliper.srt.pdflip.d_seat_vram import _engage_kv_cap_plain

    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_AIR_TOKENS", "256")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_EVAL_TICKS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_SHRINK_EVALS", "2")
    alloc = TokenToKVPoolAllocator(4096, torch.float16, "cpu", None, False)
    assert not hasattr(alloc, "num_pages") and KI.num_pages_of(alloc) == 4096
    alloc.alloc(100)                                                   # 100 live slots: ids 1..100
    s = _Sched(alloc)
    c = KI.KvIndexCtl()
    assert c.tick(s) is None                                           # the first look below: the hysteresis
    assert c.tick(s) == "shrink" and c.cap == 356                      # 100 live + 0 admissions + 256 air
    assert alloc._formhp_kvindex_cap.engaged and alloc._formhp_kvindex_cap.cap == 356 and alloc.residency_withheld_slots == 4096 - 356
    assert 0.0 <= c.stats["engage_ms_max"] < 1000.0                      # the cap line names the host's cost of every change
    assert alloc.available_size() == 256                               # the ids above the cap are withheld
    assert int(alloc.alloc(200).max()) <= 356                          # new K/V lands under the cap
    s.waiting_queue = [types.SimpleNamespace(origin_input_ids=list(range(1000)), prefix_indices=None)]
    assert c.tick(s) == "grow" and c.cap == 300 + 1000 + 256 and alloc.available_size() == 1556 - 300
    # the mutants
    m = KI.KvIndexCtl()
    alloc2 = TokenToKVPoolAllocator(4096, torch.float16, "cpu", None, False)
    alloc2.alloc(100)
    monkeypatch.setattr(KI, "num_pages_of", lambda a: int(getattr(a, "num_pages", 0) or 0))
    assert m.tick(_Sched(alloc2)) is None and m.tick(_Sched(alloc2)) is None and m.cap is None and m.stats["evals"] == 0
    assert _engage_kv_cap_plain(alloc2, 356, 1) == 356 and not alloc2._pdflip_kv_stage_cap.engaged


def test_the_census_runs_only_where_a_shrink_is_due(monkeypatch, ctl):
    """The census of the live pages costs 28 ms of CPU + the free list from the card at the operation's 2 097 152 slots, and the round tick is on the
    decode path. MUTANT (the census at every evaluation, as booted in 9f95a3745c): 200 steady evaluations = 200 censuses."""
    calls = []
    real = KI._live_pages
    monkeypatch.setattr(KI, "_live_pages", lambda a: calls.append(1) or real(a))
    alloc = _Alloc(n=1000, page=4, live=range(1, 61))
    s = _Sched(alloc)
    for _ in range(3):
        ctl.tick(s)
    assert ctl.cap == 70 and len(calls) == 1                           # the shrink: one census
    for _ in range(200):
        ctl.tick(s)                                                    # steady: the cap holds what lives
    assert len(calls) == 1 and ctl.stats["evals"] == 203
    # a live page near the top pins the cap: the census at most once per census_ticks (a tick count: replicated)
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_CENSUS_TICKS", "100")
    c2 = KI.KvIndexCtl()
    monkeypatch.setattr(KI, "_engage", lambda alloc, pages, page: None)
    pinned = _Sched(_Alloc(n=1000, page=4, live=list(range(1, 11)) + [995]))
    calls.clear()
    for _ in range(203):
        c2.tick(pinned)
    assert len(calls) == 3 and c2.cap is None and c2.said_hold      # ticks 3, 103, 203


def test_a_cap_another_controller_owns_keeps_the_index_cap_off(monkeypatch):
    """Two owners of one KvRowCap would undo each other: the K/V stage form's stage machine engages the same ``_pdflip_kv_stage_cap``. MUTANT (no
    check): the index controller starts on an allocator whose cap another controller engaged."""
    from flliper.srt.pdflip import d_seat_vram as DSV

    alloc = _Alloc(n=100, page=4, live=range(1, 5))
    alloc.set_low_first = lambda every: None
    alloc._pdflip_kv_stage_cap = types.SimpleNamespace(engaged=True, cap=50)
    assert KI.tick(_Sched(alloc)) is None and KI._STATE["ctl"] is False
    assert KI.tick(_Sched(alloc)) is None and KI._STATE["ctl"] is False     # named once, off for the boot
    KI.reset_for_tests()
    monkeypatch.setattr(DSV, "stage_form", lambda env=None: object())
    alloc2 = _Alloc(n=100, page=4, live=range(1, 5))
    alloc2.set_low_first = lambda every: None
    assert KI.tick(_Sched(alloc2)) is None and KI._STATE["ctl"] is False
    KI.reset_for_tests()
    monkeypatch.setattr(DSV, "stage_form", lambda env=None: None)
    KI.tick(_Sched(alloc2))
    assert isinstance(KI._STATE["ctl"], KI.KvIndexCtl)                  # no other owner: the controller starts


def test_an_allocation_the_cap_would_refuse_raises_the_cap_first(monkeypatch):
    """The K/V first at the allocation itself. The V100 group's divert allocates D's rows at the request's ARRIVAL (formhp_pdv100_adopt.maybe_divert:
    ``alloc(n - p)``), before any round tick saw the request: with the cap at the live pages + the air, a prompt beyond the air was refused there
    ("divert refused: no N free KV rows -- rank 0 prefills it") and D prefilled what the V100 group should. MUTANT (no hook): the allocation is refused."""
    from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_AIR_TOKENS", "256")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_EVAL_TICKS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_SHRINK_EVALS", "1")
    vf, _bufs = _alloc(monkeypatch, layers=2, rows=4100, width=4, chunk=64)    # the index rows of 4096 slots (+ a few), claimed in chunks of 64
    a = KI.arena()
    alloc = TokenToKVPoolAllocator(4096, torch.float16, "cpu", None, False)
    alloc.alloc(100)
    s = _Sched(alloc)
    assert KI.tick(s) == "shrink" and KI._STATE["ctl"].cap == 356 and a.mapped == 384       # 100 live + 256 air; the rows above the chunk go back
    x = alloc.alloc(1000)                                                                    # a 1000-token divert at the arrival: 256 free under the cap
    assert x is not None and x.numel() == 1000 and int(x.max()) <= 1356
    assert KI._STATE["ctl"].cap == 356 + 744 + 256 and a.mapped >= 1357 and KI._STATE["ctl"].stats["at_alloc"] == 1
    # the card has no room: the cap rises only over the rows it could back (the chunk end), the allocation is refused as before, the lend gives the
    # need + the air back for the next look
    assert a._job["done"].wait(10.0) and a.mapped == 1472                                    # (the page thread's chunk ahead of the cap is there: whether it came in front of the refusal was a matter of the machine's load)
    vf.refuse = True
    assert alloc.alloc(2000) is None and KI._STATE["ctl"].cap == 1471 and a.wanted == 1356 + 1744 + 256 + 1
    # room again: the bare need when the air does not fit -- here both fit
    vf.refuse = False
    y = alloc.alloc(2000)
    assert y is not None and y.numel() == 2000 and KI._STATE["ctl"].stats["at_alloc"] == 3
    # MUTANT: without the hook the arrival's allocation is refused
    vf.refuse = False
    KI.reset_for_tests()
    vf2, _b2 = _alloc(monkeypatch, layers=2, rows=4100, width=4, chunk=64)
    alloc2 = TokenToKVPoolAllocator(4096, torch.float16, "cpu", None, False)
    alloc2.alloc(100)
    assert KI.tick(_Sched(alloc2)) == "shrink"
    alloc2._kv_room_hook = None
    assert alloc2.alloc(1000) is None


def test_the_cap_grows_only_when_the_air_under_it_fell_below_half(monkeypatch, ctl):
    """8fa830120c: 75 cap lines in two minutes -- the decode took a few slots, the ask (live + air) passed the cap by them and the cap
    grew by them at every evaluation, each a KvRowCap release + engage over the whole id space. MUTANT (a grow at every ask above the cap): one
    grow a tick below."""
    alloc = _Alloc(n=1000, page=4, live=range(1, 61))
    s = _Sched(alloc)
    for _ in range(3):
        ctl.tick(s)
    assert ctl.cap == 70 and ctl.caps == [70]                          # 60 live + 10 air
    for k in range(61, 66):                                            # the decode takes a page a tick: the air 10 -> 5 pages
        alloc.free_pages = alloc.free_pages[alloc.free_pages != k]
        ctl.tick(s)
    assert ctl.caps == [70]                                            # air 5 of 10 left: no grow yet
    alloc.free_pages = alloc.free_pages[alloc.free_pages != 66]
    assert ctl.tick(s) == "grow" and ctl.caps == [70, 76]              # below half: to the full air (66 live + 10)


def test_a_grow_costs_its_growth_not_the_pool(monkeypatch):
    """8fa830120c's grows went through d_seat_vram._engage_kv_cap_plain = KvRowCap.release + engage, a torch.isin settle
    over the whole id space -- 0.5 s a grow at 2 097 152 slots on the CPU, "D-DECODE-GAP gap_ms=426 ... round_tick:405" on the card, DEC bs1
    -69 %. The TopCap grows by an append (Basalt: ElasticArray.ensure maps the next extents, KvPool only counts): no sort, no isin, no mask on
    a grow, at any pool size. MUTANT (the KvRowCap path): its grow runs a whole-pool pass and is red here."""
    import time

    from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from flliper.srt.pdflip.d_seat_vram import _engage_kv_cap_plain

    def boom(name):
        def f(*a, **k):
            raise AssertionError(f"a whole-pool pass on a grow: torch.{name}")
        return f

    took = {}
    for n in (1 << 18, 1 << 22):
        a = TokenToKVPoolAllocator(n, torch.float16, "cpu", None, False)
        a.alloc(1000)
        KI._engage(a, 4096, 1)                                             # the first cap (a shrink: sorted once)
        assert a.available_size() == 4096 - 1000 and a._formhp_kvindex_cap.withheld == n - 4096
        with monkeypatch.context() as m:
            for name in ("sort", "isin", "unique", "nonzero", "masked_select", "argsort"):
                m.setattr(torch, name, boom(name))
            ts = []
            for k in range(1, 6):
                t0 = time.perf_counter()
                KI._engage(a, 4096 + 64 * k, 1)                            # a grow by 64 ids
                ts.append(time.perf_counter() - t0)
            took[n] = min(ts)                                              # (the quickest of five: on a busy machine one of them waits for a core)
        assert a.available_size() == 4096 + 320 - 1000 and a._formhp_kvindex_cap.withheld == n - 4416
        got = a.alloc(3416)
        assert got is not None and int(got.max()) <= 4416 and a.alloc(1) is None
    assert took[1 << 22] < 0.05, took                                    # 4 Mi ids: a cat of the ~3k free ids + 64, never the pool
    # the mutant: the same grow through KvRowCap at 4 Mi ids
    b = TokenToKVPoolAllocator(1 << 22, torch.float16, "cpu", None, False)
    b.alloc(1000)
    _engage_kv_cap_plain(b, 4096, 1, num_pages=1 << 22)
    with monkeypatch.context() as m:
        m.setattr(torch, "isin", boom("isin"))
        with pytest.raises(AssertionError, match="whole-pool pass"):
            _engage_kv_cap_plain(b, 4096 + 64, 1, num_pages=1 << 22)


def test_the_top_cap_shrinks_without_a_sync_and_survives_a_clear():
    """A shrink drops exactly the ids above the new cap (all free: the census) -- sorted and sliced by the host-known count; a clear of the
    allocator brings the ids above the cap back into its free list, the cap's clear hook takes them out again."""
    from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

    a = TokenToKVPoolAllocator(1000, torch.float16, "cpu", None, False)
    held = a.alloc(50)                                                     # ids 1..50 live
    KI._engage(a, 400, 1)
    a.free(held[40:])                                                      # 41..50 back, unordered behind the rest
    KI._engage(a, 100, 1)                                                  # shrink: 101..400 leave the free list
    assert a.available_size() == 100 - 40 and sorted(int(x) for x in a.free_pages)[-1] == 100 and a._formhp_kvindex_cap.withheld == 900
    a.clear()
    assert a.available_size() == 100 and int(a.free_pages.max()) == 100 and a.residency_withheld_slots == 900
    KI._engage(a, 1000, 1)                                                 # lifted: every id circulates again
    assert a.available_size() == 1000 and a._formhp_kvindex_cap.withheld == 0 and a.residency_withheld_slots == 0


def test_a_grow_of_the_cap_claims_no_index_row_on_the_round_tick(monkeypatch, ctl):
    """k48 (iii) g: 8fa830120c's cap grows claimed index chunks inside the round tick (VMM create / map / access / memset). The page thread maps
    them beside the rounds and a chunk ahead; the tick offers what is backed. MUTANT (the claim in the tick, as booted): red against the module
    before this commit."""
    import threading

    vf, _bufs = _alloc(monkeypatch, layers=2, rows=4004, width=4, chunk=4)
    a = KI.arena()
    q = []
    a._worker = types.SimpleNamespace(run=q.append)                   # a page thread the test drives
    claims_by = []
    real_claim = vf.claim

    def claim(f, lo, hi):
        claims_by.append(threading.get_ident())
        return real_claim(f, lo, hi)

    vf.claim = claim
    alloc = _Alloc(n=1000, page=4, live=range(1, 61))
    s = _Sched(alloc, peer_offer=10 ** 9)
    for _ in range(3):
        ctl.tick(s)
    assert ctl.cap == 70 and len(q) == 0
    del claims_by[:]
    s.waiting_queue = [types.SimpleNamespace(rows=400)]
    assert ctl.tick(s) is None and ctl.cap == 70 and claims_by == [] and len(q) == 1     # asked the page thread, claimed nothing
    th = threading.Thread(target=q.pop())
    th.start()
    th.join(timeout=10.0)
    assert claims_by and all(t != threading.get_ident() for t in claims_by)
    n = len(claims_by)
    assert ctl.tick(s) == "grow" and ctl.cap == 170 and len(claims_by) == n            # the rows were backed: no claim on the tick


def test_the_measurement_switches_split_the_cap_and_the_low_first_order(monkeypatch):
    """22.12.: c07f3ac84d's GPU verify spikes at the end of a decode run -- the measurement splits the index keys on VMM (every row backed:
    FLLIPER_FORMHP_KVINDEX_CAP=0) from the released rows above a cap and from the low-first order (FLLIPER_FORMHP_KVINDEX_LOW_FIRST_EVERY=0)."""
    alloc = _Alloc(n=100, page=4, live=range(1, 5))
    seen = []
    alloc.set_low_first = lambda every: seen.append(int(every))
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_LOW_FIRST_EVERY", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_CAP", "0")
    s = _Sched(alloc)
    for _ in range(80):
        KI.tick(s)
    assert seen == [] and isinstance(KI._STATE["ctl"], KI.KvIndexCtl) and KI._STATE["ctl"].cap is None and KI._STATE["ctl"].stats["evals"] == 0
