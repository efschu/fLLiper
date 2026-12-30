# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-roomcache-1123 (79) -- the 5090 keeps experts of its stage layers in the part of the LENT ROOM its passes do not use.

Measured every episode: "ROOM-LAYOUT at the READY: ... room=11460 MiB alias_held=5962 MiB" (Z1C01) beside a pass pool of 562-1400 MiB and "HOST-CENSUS ...
resident=753 (5 %)" -- the held cells stood empty while the 5090 landed ~14 000 experts of its layers again for every piece (Z1C03: landed=70124 with two
pieces a forward against 42016 with one).

(1) what the store cannot serve from pinned memory is landed into the room cache ONCE and computed from there in every later call of the layer -- also after
    the layer's block was overwritten by other layers (the next piece); the sum stays the full MoE; every record is given back;
(2) what the store serves from pinned memory is not cached first; a full cache leaves the rest to the layer's block;
(3) a cache block is cut INSIDE the lent room: the place is asked first (whole gaps beside the pass pool's keep), a block that went to the driver is dropped;
    no lent room = no cache; the episode's end drops every block and the pool;
(4) the store in front of the stream knows what lies in pinned memory now (episode buffer, a landed ring slot).
"""
import contextlib
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

import pytest
import torch

import test_formhp_pf2b_lbhost_1121 as LH
from flliper.srt import formhp_pf2b_epbuf as EB
from flliper.srt import formhp_pf2b_lbswap as LS
from flliper.srt.formhp_placement import TIER_HOST
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

E = LH.E


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (LS.ROOM_CACHE_ENV, LS.ROOM_CACHE_KEEP_ENV, LS.ROOM_CACHE_MAX_ENV, LS.ROOM_CACHE_BLOCK_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(LS.ROOM_CACHE_ENV, "1")        # (105) the cache is off by default; these tests are the cache's


def _cached_rig(monkeypatch, *, places=64, block=4, pinned=()):
    """The rig of test_formhp_pf2b_lbhost_1121 with a room that has ``places`` expert places in blocks of ``block``."""
    r = LH._rig(monkeypatch, LH.HOST, wave=4, cache=E)
    fw = r.fw
    made = []

    def cache_block(codec, want):
        if fw._cfull is not None:
            return None
        if sum(cb[3] for cb in fw._cblocks) + block > places:
            fw._cfull = "the test's room is full"
            return None
        fw._cblocks.append([SimpleNamespace(s=torch.zeros(block)), ["plan"], 0, block])
        made.append(block)
        return len(fw._cblocks) - 1

    fw._cache_block = cache_block
    fw.pinned_fn = lambda keys: [(int(l), int(e)) in set(pinned) for l, e in keys]
    return r, made


def test_1_what_comes_from_the_file_is_landed_once_and_stays_for_the_episode(monkeypatch):
    r, made = _cached_rig(monkeypatch)
    parts = LS.host_parts(r.rt, r.fw, TIER_HOST)
    layer = 1                                                        # the 5090 holds nothing of it
    routed = sorted({int(e) for e in r.ids.reshape(-1).tolist()})
    own, rest = parts(layer, r.h, r.ids, r.w)
    assert torch.allclose(own + rest + r.sh, LH._full(r, layer), atol=1e-3)
    assert sorted(e for _l, e in r.st.taken) == routed and r.fw.stats["cached"] == len(routed) and r.fw._slot == {}   # all in the cache, none in the block
    assert sorted(r.fw._cat[layer]) == routed and len(made) == -(-len(routed) // 4)
    taken0 = len(r.st.taken)
    # another layer overwrites the layer's block (the 5090 goes on, layer by layer) ...
    own0, rest0 = parts(0, r.h, r.ids, r.w)
    assert torch.allclose(own0 + (rest0 if rest0 is not None else 0) + r.sh, LH._full(r, 0), atol=1e-3)
    taken1 = len(r.st.taken)
    assert taken1 > taken0
    # ... and the NEXT PIECE comes back to layer 1: nothing is read, nothing landed -- every expert is computed out of the room
    hits0 = r.fw.stats["cache_hits"]
    own2, rest2 = parts(layer, r.h, r.ids, r.w)
    assert len(r.st.taken) == taken1 and r.fw.stats["cache_hits"] == hits0 + len(routed)
    assert torch.allclose(own2 + rest2 + r.sh, LH._full(r, layer), atol=1e-3)
    assert all(v == 0 for v in r.st.out.values()), "a record was not given back"
    assert r.fw.stats["cache_tier"] >= 2 and "room cache: blocks=" in r.fw.cache_line()


def test_1b_without_the_cache_the_next_piece_lands_the_layer_again(monkeypatch):
    monkeypatch.setenv(LS.ROOM_CACHE_ENV, "0")
    r = LH._rig(monkeypatch, LH.HOST, wave=4, cache=E)
    parts = LS.host_parts(r.rt, r.fw, TIER_HOST)
    routed = sorted({int(e) for e in r.ids.reshape(-1).tolist()})
    parts(1, r.h, r.ids, r.w)
    parts(0, r.h, r.ids, r.w)
    n = len(r.st.taken)
    parts(1, r.h, r.ids, r.w)
    assert len(r.st.taken) == n + len(routed) and r.fw.stats["cached"] == 0     # Z1C03: "landed=70124" with two pieces a forward against 42016


def test_2_pinned_records_are_not_cached_first_and_a_full_room_leaves_the_rest_to_the_block(monkeypatch):
    routed_all = None
    r, made = _cached_rig(monkeypatch, places=4, block=4, pinned={(1, 0), (1, 1), (1, 2)})
    parts = LS.host_parts(r.rt, r.fw, TIER_HOST)
    routed = sorted({int(e) for e in r.ids.reshape(-1).tolist()})
    own, rest = parts(1, r.h, r.ids, r.w)
    assert torch.allclose(own + rest + r.sh, LH._full(r, 1), atol=1e-3)
    cached = sorted(r.fw._cat[1])
    assert len(cached) == 4 and not ({0, 1, 2} & set(cached))                      # the room's four places went to records the store reads from the file
    assert sorted(r.fw._slot) == sorted(set(routed) - set(cached))                 # everything else: the layer's block, as before
    assert r.fw._cfull == "the test's room is full" and made == [4]
    n = len(r.st.taken)
    parts(0, r.h, r.ids, r.w)
    n0 = len(r.st.taken)
    own2, rest2 = parts(1, r.h, r.ids, r.w)                                        # the next piece: only what is not in the room is read again
    assert len(r.st.taken) - n0 == len(routed) - 4
    assert torch.allclose(own2 + rest2 + r.sh, LH._full(r, 1), atol=1e-3)
    assert all(v == 0 for v in r.st.out.values())


class _Alias:
    """``usable`` = what lies in whole gaps of the keep's size (64 MiB); ``wide`` = what lies in gaps wide enough for a field above that (default: the same)."""

    def __init__(self, usable, total=6000 << 20, live=600 << 20, spill_per_alloc=0, wide=None):
        self.usable, self.total, self.live, self.spill, self.spill_per_alloc = int(usable), int(total), int(live), 0, int(spill_per_alloc)
        self.wide = self.usable if wide is None else int(wide)
        self.asked, self.pools = [], 0

    def usable_bytes(self, minblock=None):
        self.asked.append(int(minblock or 0))
        return self.wide if int(minblock or 0) > LS.ROOM_CACHE_KEEP_GAP else self.usable

    def total_bytes(self):
        return self.total

    def live_bytes(self):
        return self.live

    def spill_bytes(self):
        return self.spill

    def make_pool(self):
        self.pools += 1
        return SimpleNamespace(name="room-pool")


def _real_block_rig(monkeypatch, alias):
    """FormWave with its REAL ``_cache_block`` over a stand-in block class and a recorded pool context."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as NL

    used = []

    class Blk:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            alias.spill += alias.spill_per_alloc

    @contextlib.contextmanager
    def use_pool(pool):
        used.append(pool.name)
        yield

    monkeypatch.setattr(NL, "MarlinExpertBlock", Blk)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", use_pool, raising=False)
    monkeypatch.setattr(SC, "record_land_plan", lambda blk, codec: (["plan"], None))
    monkeypatch.setattr(LS, "_outside_pass_pool", lambda: contextlib.nullcontext(False))
    codec = SimpleNamespace(fields=("w13", "s13"), shapes={"w13": ((1 << 20,), torch.int16), "s13": ((1 << 18,), torch.uint8)})   # 2 MiB + 0.25 MiB an expert
    fw = LS.FormWave(SimpleNamespace(), lambda l: codec, torch.device("cpu"), wave=4, n_experts=64)
    fw.alias_fn = lambda: alias
    return fw, codec, used


def test_3_a_cache_block_is_cut_inside_the_lent_room_or_not_at_all(monkeypatch):
    keep = LS.room_cache_keep_bytes()
    assert keep == 1024 << 20 and LS.ROOM_CACHE_KEEP_GAP == 64 << 20
    # place for 48 experts beside the keep: 48 x 2.25 MiB = 108 MiB
    al = _Alias(usable=keep + (200 << 20))
    fw, codec, used = _real_block_rig(monkeypatch, al)
    bi = fw._cache_block(codec, 500)
    assert bi == 0 and fw._cblocks[0][3] == 48 and used == ["room-pool"] and al.pools == 1          # the default block: 48 experts, in the room's pool
    assert al.asked[0] == 48 * (2 << 20)                                                            # asked for a WHOLE gap of the widest field
    assert fw.stats["cache_bytes"] == 48 * ((2 << 20) + (1 << 18)) and fw._cblocks[0][0].w13.shape[0] == 48
    assert fw._cache_block(codec, 3) == 1 and fw._cblocks[1][3] == 48                               # always a whole block: the next layers fill it
    # the room is nearly full: half the block, then none -- named, and the cache stays as it is
    al2 = _Alias(usable=keep + (60 << 20))
    fw2, codec2, _u = _real_block_rig(monkeypatch, al2)
    assert fw2._cache_block(codec2, 500) == 0 and fw2._cblocks[0][3] == 24
    al2.usable = keep + (1 << 20)
    assert fw2._cache_block(codec2, 500) is None and "no whole gap left beside the pass pool's 1024 MiB" in fw2._cfull
    assert fw2._cache_block(codec2, 500) is None and len(fw2._cblocks) == 1
    # (81) Z1C04: the keep is asked in gaps of ITS size (64 MiB), not of the block's widest field (96 MiB at 48 experts) -- room that has the keep in
    # 64-MiB gaps and one wide gap for the block gives a WHOLE block of 48, not blocks of 12
    al6 = _Alias(usable=keep + (200 << 20), wide=150 << 20)
    fw6, codec6, _u = _real_block_rig(monkeypatch, al6)
    assert fw6._cache_block(codec6, 500) == 0 and fw6._cblocks[0][3] == 48
    al6.wide = 60 << 20                                     # no gap for a 96-MiB field any more: the block halves (48 MiB) ...
    assert fw6._cache_block(codec6, 500) == 1 and fw6._cblocks[1][3] == 24
    # a block the allocator spilled to the driver is no room block: dropped, named
    al3 = _Alias(usable=keep + (200 << 20), spill_per_alloc=100 << 20)
    fw3, codec3, _u = _real_block_rig(monkeypatch, al3)
    assert fw3._cache_block(codec3, 500) is None and "went to the driver" in fw3._cfull and fw3._cblocks == []
    # no lent room: no cache
    fw4, codec4, _u = _real_block_rig(monkeypatch, None)
    assert fw4._cache_block(codec4, 10) is None and fw4._cfull == "no lent room (nothing held)"
    # the cap of the setting
    monkeypatch.setenv(LS.ROOM_CACHE_MAX_ENV, "60")
    al5 = _Alias(usable=keep + (2000 << 20))
    fw5, codec5, _u = _real_block_rig(monkeypatch, al5)
    assert fw5._cache_block(codec5, 500) == 0 and fw5._cblocks[0][3] == 24                          # 24 x 2.25 = 54 MiB <= 60


def test_3b_the_episodes_end_drops_every_block_and_the_pool(monkeypatch):
    al = _Alias(usable=LS.room_cache_keep_bytes() + (400 << 20))
    fw, codec, _u = _real_block_rig(monkeypatch, al)
    fw._cache_block(codec, 48)
    fw._cat[3] = {7: (0, 0)}
    fw.blk = SimpleNamespace(w=torch.zeros(4))
    n = fw.stats["cache_bytes"]
    assert fw.cache_close() == n and fw._cblocks == [] and fw._cat == {} and fw._cpool is None
    assert fw.cache_close() == 0
    fw._cache_block(codec, 48)
    assert fw.close() > 0 and fw._cblocks == [] and fw._cpool is None                               # the stream's close closes the cache first
    monkeypatch.delenv(LS.ROOM_CACHE_ENV, raising=False)
    assert LS.room_cache_on() is False                 # (105) default OFF: no gain measured, and its fill was measured as the block's need (Z1C19)
    monkeypatch.setenv(LS.ROOM_CACHE_ENV, "1")
    assert LS.room_cache_on() is True
    monkeypatch.setenv(LS.ROOM_CACHE_ENV, "0")
    assert LS.room_cache_on() is False


def test_4_the_store_knows_what_lies_in_pinned_memory_now():
    buf = SimpleNamespace(record=lambda l, e: torch.zeros(1) if (l, e) == (2, 5) else None, stats={}, rec_bytes=4)
    import threading

    ring = SimpleNamespace(lock=threading.Lock(), lru={(2, 6): 0, (2, 7): 1}, inflight={(2, 7): object()})
    st = EB.EpBufStore(SimpleNamespace(), lambda: buf, ring=ring)
    assert st.pinned_now([(2, 5), (2, 6), (2, 7), (2, 8)]) == [True, True, False, False]    # buffer | landed ring slot | still being read | the file
    assert EB.EpBufStore(SimpleNamespace(), lambda: None).pinned_now([(0, 0)]) == [False]
    assert st.counts == {"buffer": 0, "ring": 0, "inner": 0}                                  # a look: nothing counted


class _Ring:
    """FormStore's keep / prefetch as the episode uses them: a kept key is never evicted by a prefetch."""

    def __init__(self, slots, lru, keep):
        import threading

        self.lock, self.n_slots = threading.Lock(), int(slots)
        self.lru = {k: i for i, k in enumerate(lru)}
        self.keep = frozenset(keep)
        self.inflight, self.evicted, self.read = {}, [], []

    def has(self, l, e):
        return True

    def set_keep(self, keys):
        self.keep = frozenset((int(a), int(b)) for a, b in keys)

    def prefetch(self, keys, limit=None):
        n = 0
        for k in keys:
            if k in self.lru:
                continue
            if len(self.lru) >= self.n_slots:
                victim = next((x for x in self.lru if x not in self.keep), None)
                if victim is None:
                    break
                del self.lru[victim]
                self.evicted.append(victim)
            self.lru[k] = len(self.lru)
            self.read.append(k)
            n += 1
        return n


def test_5_for_the_episode_the_ring_belongs_to_the_5090s_layers():
    """formhp-pf2b-ringep-1123 (82). Z1C05: "the file reader 8551 (28 %)" -- the experts of the 5090's layers that no Marlin card holds found
    "240 record(s)" of free ring slots, the ring being full of the kept records of the room's victims, a third of them of layers the stage cards compute."""
    import numpy as np

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1

    T = np.full((4, 6), TIER_PEER1, dtype=np.uint8)           # layers 0, 1 = the 5090's; 2, 3 = the stage cards'
    T[:, 0] = TIER_HOST
    T[0, 3:] = TIER_CPU                                         # layer 0: experts 3, 4, 5 lie on no Marlin card
    T[1, 4:] = TIER_CPU                                         # layer 1: experts 4, 5
    victims_host = [(0, 3), (1, 4)]                             # kept: the room's victims of the 5090's layers (the stream needs them too)
    victims_stage = [(2, 1), (2, 2), (3, 1)]                    # kept: victims of the stage cards' layers -- dead weight in the episode
    ring = _Ring(5, victims_host + victims_stage, victims_host + victims_stage)
    keys, dropped = EB.ring_take_over(ring, T, [0, 1], [int(TIER_HOST), int(TIER_PEER1)])
    assert dropped == frozenset(victims_stage)
    assert sorted(keys) == [(0, 4), (0, 5), (1, 5)] and sorted(ring.evicted) == sorted(victims_stage)       # their slots went to the 5090's records
    assert ring.keep == frozenset(victims_host) | frozenset(keys) and all(k in ring.lru for k in victims_host)
    # the episode's end: the episode's keys leave the keep, the stage layers' victims are kept again and read back (before the room's hand-back)
    n = EB.ring_give_back(ring, keys, dropped)
    assert n == 3 and ring.keep == frozenset(victims_host) | frozenset(victims_stage) and all(k in ring.lru for k in victims_stage)
    assert EB.ring_give_back(ring, (), ()) == 0


def test_6_what_the_episode_needs_and_the_ring_already_holds_is_kept_before_anything_is_read_in():
    """formhp-pf2b-ringkeep-1124 (96). Z1C16: "taken over at the READY: 7003 record(s) ... (ring before: 13960 slots, 13960 in it, 0 free, ... 3408
    kept" with 14 252 candidates -- 7249 lay in the ring unkept, the 7003 reads took their slots from exactly those: "the file reader 15457 (30 %)"."""
    import numpy as np

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

    T = np.full((4, 6), TIER_CPU, dtype=np.uint8)              # layers 0, 1 = the 5090's: experts 1..5 lie on no Marlin card of the episode
    T[:, 0] = TIER_HOST
    present = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2)]         # candidates the ring holds already (its OLDEST entries), none of them kept
    junk = [(2, 1), (2, 2), (3, 1)]                            # records of the stage cards' layers, not kept either
    ring = _Ring(8, present + junk, [])
    keys, dropped = EB.ring_take_over(ring, T, [0, 1], [int(TIER_HOST)])
    assert dropped == frozenset() and set(junk) <= set(ring.evicted)                   # the reads took the junk's slots first ...
    assert not set(present) & set(ring.evicted) and all(k in ring.lru for k in present)   # ... and never a record the episode needs and the ring held
    assert EB.TAKE_LAST["present"] == 5 and EB.TAKE_LAST["candidates"] == 10 and EB.TAKE_LAST["started"] == len(ring.read)
    assert set(present) <= set(keys) and set(keys) == set(present) | set(ring.read)
    assert ring.keep == frozenset(keys)
    assert ring.prefetch([(3, 2), (3, 3)]) == 0                                        # a later read finds no victim: nothing kept is evicted
    EB.ring_give_back(ring, keys, dropped)
    assert ring.keep == frozenset()                                                    # the episode's end: its keys leave the keep
    # a candidate that WAS kept before the episode (a room victim of the 5090's layers) stays kept after it
    ring = _Ring(8, present + junk, [(0, 1)])
    keys, dropped = EB.ring_take_over(ring, T, [0, 1], [int(TIER_HOST)])
    assert (0, 1) not in keys and (0, 1) in ring.keep and dropped == frozenset()
    EB.ring_give_back(ring, keys, dropped)
    assert ring.keep == frozenset({(0, 1)})
