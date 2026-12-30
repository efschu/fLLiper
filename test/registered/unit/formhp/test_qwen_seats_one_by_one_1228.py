# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEATS over slots in one piece (Qwen3.8-Flash-Next): the memory of a conversation comes when it comes and goes when it ends, one seat at a time. CPU only: the real pool, its allocator, the seats' runtime, the compaction,
the K/V ring's tables; the card is a stand-in that knows which pages stand (nobody works on others) and how many it can give.

(1) one conversation has the memory of one seat, with pauses and short questions behind one another as well: nothing is mapped, nothing goes back;
(2) a second one gets one more seat, and that goes when either of them ends: also when the FIRST ends, whose slot, row and part of the ring the second one moves to;
(3) any coming and going, a card that is full now and then, jobs that take their time: a request sits on pages, no id and no row without pages is ever handed out, its states stay its own, nobody waits for good."""
from __future__ import annotations

import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

from flliper.srt import formhp_one_piece as O
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt import formhp_vram_haus as H
from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateDType, Mamba2StateShape
from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_seats_dyn_1109 import FakeBoss, _clean  # noqa: F401 (the autouse fixture)
from test_formhp_statecache_1029 import FakeDriver

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
PAGE, LAYERS, CAP, STEPS, RING = 1 << 14, [0, 1], 4, 4, 16
H_, HV, K, V = 2, 4, 8, 8
CONV = (2 * H_ + HV) * K
COLD = 24


class Card(FakeDriver):
    """Every reservation of the process, the pages that stand and where they lie, and how much VRAM there is."""

    def __init__(self):
        super().__init__(gran=PAGE)
        self.bufs, self.on, self.kind, self.room, self.fails = [], {}, {}, 1 << 40, 0

    def reserve(self, size, align):
        raw = torch.full((size + PAGE,), 0x5A, dtype=torch.uint8)                       # (what nobody has zeroed is no state)
        off = -int(raw.data_ptr()) % PAGE
        self.bufs.append(raw[off: off + size])
        return int(self.bufs[-1].data_ptr())

    def create(self, size, device, loc):
        if device and self.vram() + size > self.room:
            self.fails += 1
            raise S.StateCacheError("cuMemCreate: out of memory")
        self.kind[len(self.kind) + 1] = (size, bool(device))
        return len(self.kind)

    def map(self, ptr, size, handle):
        assert ptr % PAGE == 0 and self.kind[handle][0] == size
        for a in range(ptr, ptr + size, PAGE):
            assert a not in self.on, "a page twice"
            self.on[a] = self.kind[handle][1]

    def unmap(self, ptr, size):
        for a in range(ptr, ptr + size, PAGE):
            del self.on[a]
        b, off = self._at(ptr)
        b[off: off + size] = 0x5A

    def written_without_pages(self):
        """Addresses where no page stands and somebody has written (the card would end the server)."""
        out = []
        for b in self.bufs:
            base, pages = int(b.data_ptr()), b[: b.numel() // PAGE * PAGE].view(-1, PAGE)
            away = [i for i in range(pages.shape[0]) if base + i * PAGE not in self.on]
            hit = (pages[away] != 0x5A).any(dim=1) if away else torch.zeros(0, dtype=torch.bool)
            out += [(len(out), away[int(i)]) for i in hit.nonzero().reshape(-1)]
        return out

    def release(self, h):
        pass

    def set_access(self, ptr, size, dev):
        pass

    set_access_host = None

    def as_tensor(self, ptr, nbytes):
        b, off = self._at(ptr)
        return b[off: off + nbytes]

    def _at(self, ptr):
        return next((b, ptr - int(b.data_ptr())) for b in self.bufs if 0 <= ptr - int(b.data_ptr()) < b.numel())

    def zero(self, ptr, n):
        assert self.stands(ptr, n), "zeroed where no page stands"
        b, off = self._at(ptr)
        b[off: off + n] = 0

    def stands(self, ptr, n):
        return all(a in self.on for a in range(ptr // PAGE * PAGE, ptr + n, PAGE))

    def vram(self):
        return PAGE * sum(self.on.values())


class Stream:
    def __init__(self, n):
        self.n_slots = self.live_slots = n
        self.page_table = torch.full((8,), -1)

    def set_live_slots(self, n):
        self.live_slots = n or self.n_slots
        return self.live_slots


class Thread:
    """The mapping thread: at once, or when it is told."""

    def __init__(self):
        self.later, self.todo = False, []

    def submit(self, fn, *a):
        self.todo.append((fn, a)) if self.later else fn(*a)

    def run(self):
        todo, self.todo = self.todo, []
        for fn, a in todo:
            fn(*a)


class Fence:
    def synchronize(self):
        pass


class Req:
    def __init__(self, rid):
        self.rid, self.session = rid, None
        self.req_pool_idx = self.mamba_pool_idx = self.mamba_ping_pong_track_buffer = None

    def finished(self):
        return False


class World:
    def __init__(self, monkeypatch, cap=CAP):
        for k in (O.ENV, FS.ENV, S.ENV_SPARE, S.ENV_ANCHOR_ELASTIC, S.ENV_ANCHOR_GROUP):
            monkeypatch.delenv(k, raising=False)
        for k, v in (("FLLIPER_FORMHP", "1"), ("FLLIPER_PDFLIP_GROUP", "D"), (S.ENV_ANCHOR_BOOT, "99")):
            monkeypatch.setenv(k, v)
        O.reset_for_tests()
        self.cap, self.card, self.thread, self.waiting, self.running, self.n, self.born = cap, Card(), Thread(), [], [], 0, {}
        self.fresh, self.reads = [], False                              # who has not been through a pass; is a prompt being read?
        shape = Mamba2StateShape(conv=[(CONV, 3)], temporal=(HV, V, K), intermediate_size=HV * V, conv_dim=CONV, ssm_state_size=K, num_heads=HV, head_dim=V, state_size=K, conv_kernel=4, num_k_heads_per_tp=H_)
        params = Mamba2CacheParams(shape=shape, layers=LAYERS, dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32))
        slot, row = O.entries_of(params, STEPS, PAGE, RING)
        real, geom = S.born_pool, S.StateCacheGeom(hot_slots=S.hot_slot_count(cap, layer_slot_bytes=slot.bytes, granule=PAGE), granule=PAGE, entry_bytes=slot.bytes, row_bytes=row.bytes, seats=True,
                                                   zone_floor=S.hot_slot_count(1, layer_slot_bytes=slot.bytes, granule=PAGE) if cap > 1 else 0)
        size, kw = geom.hot_slots + COLD, dict(driver=self.card, as_tensor=self.card.as_tensor)
        monkeypatch.setattr(S, "wants_pool", lambda n: geom if n == size else None)
        monkeypatch.setattr(S, "born_pool", lambda *a, **k: real(*a, **k, slots_kw=kw, rows_kw=kw))
        monkeypatch.setattr(S, "_driver", lambda: self.card)
        monkeypatch.setattr(S, "selftest", lambda pool: "not here")
        monkeypatch.setattr(S, "konto_host", lambda *a: None)
        self.pool = HybridReqToTokenPool(size=cap, mamba_size=size, mamba_spec_state_size=cap, max_context_len=32, device="cpu", enable_memory_saver=False, cache_params=params, mamba_layer_ids=LAYERS,
                                         enable_mamba_extra_buffer=True, speculative_num_draft_tokens=STEPS, speculative_eagle_topk=1, linear_replayssm_cache_len=RING, enable_linear_replayssm_spec=True)
        self.slot, self.row, self.all_rows = slot, row, self.card.vram()
        S.engage(self.pool)
        if cap == 1:                                                    # (a server for one conversation: nothing can grow, no runtime)
            assert FS.build_host(types.SimpleNamespace(req_to_token_pool=self.pool, server_args=types.SimpleNamespace(max_running_requests=1), max_running_requests=1), driver=self.card, executor=lambda: self.thread,
                                 zero=self.card.zero, fence=Fence) is None
            return
        rows = FS.ring_pages_for_seats(cap, 8) * 4
        chunk = (FS.ring_pages_for_seats(2, 8) - FS.ring_pages_for_seats(1, 8)) * 4
        arenas = [FS.PrefixArena(rows, 4, "cuda:0", chunk_rows=chunk, map_rows=chunk, **kw) for _ in range(2)]
        self.stream = Stream(rows // 4)
        FS._RING.update(streams=[self.stream], arenas=arenas, nq=8, cap=2051)
        self.boss = FakeBoss()
        n, g = cap + 1, torch.Generator().manual_seed(3)
        future = types.SimpleNamespace(output_tokens_buf=torch.randint(0, 99, (n,), generator=g), new_seq_lens_buf=torch.randint(0, 99, (n,), generator=g), topk_p_buf=None, topk_index_buf=None, hidden_states_buf=None,
                                       draft_probs_buf=None, dsa_topk_indices_buf=None, needs_confidence_relay=False)
        kvp = types.SimpleNamespace(qsa_ring_depth=3, qsa_key_state_buffer_pool=[torch.randn(n * 3, 2, 3, generator=g)], qsa_rope_position_buffer=torch.randint(0, 99, (n * 3, 3), generator=g))
        self.sched = types.SimpleNamespace(req_to_token_pool=self.pool, running_batch=None, last_batch=None, cur_batch=None, chunked_req=None, waiting_queue=self.waiting, future_map=future, tree_cache=None, tp_size=1,
                                           pdflip_d_parked=None, token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: kvp), draft_worker=None, server_args=types.SimpleNamespace(max_running_requests=cap),
                                           max_running_requests=cap, enable_overlap=False)
        with monkeypatch.context() as m:
            m.setattr(H, "BOSS", self.boss)
            self.rt = FS.build_host(self.sched, driver=self.card, executor=lambda: self.thread, zero=self.card.zero, fence=Fence)
        self.knows = True                                               # the look at the card before a seat is asked for (the real one counts from the 5090's 400 MiB line)
        self.rt._phys_fits = lambda mib, settle=False: (not self.knows or self.card.vram() + mib * (1 << 20) <= self.card.room, "test: the card is full")
        FS.install(self.rt)
        self.batch()
        self.rt.engage(0)
        self.step()

    # -- a server's turns
    def batch(self):
        rows = torch.tensor([r.req_pool_idx for r in self.running], dtype=torch.int64)
        self.sched.running_batch = types.SimpleNamespace(reqs=list(self.running), req_pool_indices=rows.clone(), req_pool_indices_cpu=rows.clone(), mix_running_indices=None,
                                                         spec_info=types.SimpleNamespace(future_indices=rows.clone(), formhp_chain_mark=None), is_empty=lambda: not self.running)

    def ask(self):
        self.n += 1
        self.waiting.append(Req(f"r{self.n}"))
        return self.waiting[-1]

    def end(self, req):
        self.running.remove(req)
        self.pool.free_mamba_cache(req)
        self.pool.free(req)
        del self.born[req.rid]
        self.batch()
        FS.note_request_end(req)

    def step(self):
        """The scheduler's turn: the seats' tick, then whoever waits comes in as far as he may, and a round of everybody who runs."""
        self.rt.tick(len(self.running), need=max(1, len(self.running) + len(self.waiting)))
        may = self.rt.want(len(self.running) + len(self.waiting)) if self.waiting else self.rt.granted
        while self.waiting and len(self.running) < may and FS.free_rows_with_pages(self.pool):
            req = self.waiting[0]
            assert self.pool.alloc([req]) is not None
            self.waiting.pop(0)
            self.running.append(req)
            self.mark(req)
            self.fresh.append(req)
        self.batch()
        self.look()
        if not self.reads:                                              # (the first pass of who came in is through)
            for req in self.fresh:
                req.mamba_needs_clear = False
            self.fresh = []

    def settle(self):
        for _ in range(6):
            self.thread.run()
            self.step()

    # -- what is a request's own
    def own(self, req):
        c, row, sid = self.pool.mamba_pool.mamba_cache, req.req_pool_idx, int(req.mamba_pool_idx)
        return [c.temporal[:, sid], c.conv[0][:, sid], *(getattr(c, n)[:, row] for n in O.LISTS), self.pool.req_to_token[row]]

    def own_rows(self):
        c = self.pool.mamba_pool.mamba_cache
        return [c.temporal[:, 1:3], c.conv[0][:, 1:3], *(getattr(c, n)[:, :2] for n in O.LISTS)]

    def mark(self, req):
        for t in self.own(req):
            t.copy_(torch.randint(1, 99, t.shape).to(t.dtype))
        self.born[req.rid] = [t.clone() for t in self.own(req)]

    def pages_of(self, sid, row):
        raw, table = int(S._STATE["ptr"]), O.rows().arena.ptr
        return self.card.stands(raw + sid * self.slot.bytes, self.slot.bytes) and self.card.stands(table + row * self.row.bytes, self.row.bytes)

    def look(self):
        """Everybody who runs sits on pages, with what is his; whatever can be handed out has pages; the ring in use lies on pages."""
        rows, ids = [r.req_pool_idx for r in self.running], [int(r.mamba_pool_idx) for r in self.running]
        assert len(set(rows)) == len(rows) and len(set(ids)) == len(ids) and 0 not in rows and 0 not in ids
        for r, row, sid in zip(self.running, rows, ids):
            assert self.pages_of(sid, row), (r.rid, row, sid)
            assert all(torch.equal(a, b) for a, b in zip(self.own(r), self.born[r.rid])), f"{r.rid}: not what it was"
        free = [int(i) for i in self.pool.mamba_allocator.free_slots.tolist()]
        limit = self.pool.mamba_allocator.zone_pend_ranges().get("hot", (None,))[0]
        for sid in (i for i in free if i <= int(S._STATE["hot"]) and (limit is None or i <= limit)):
            assert self.card.stands(int(S._STATE["ptr"]) + sid * self.slot.bytes, self.slot.bytes), f"id {sid} can be drawn without pages"
        for a in FS._RING["arenas"]:
            assert self.card.stands(a.ptr, self.stream.live_slots * 4 * 4), "the ring in use is larger than its pages"
        assert not self.card.written_without_pages()
        FS._row_guard(self.rt, self.sched.running_batch)

    def of_seats(self, n):
        """VRAM with ``n`` seats open: nobody's slot (its first page) and the spare one, nobody's row, and of each seat a slot, a row and its part of the ring."""
        ring = sum(a.chunk_bytes for a in FS._RING["arenas"])
        return PAGE + (1 + n) * self.slot.bytes + (1 + n) * self.row.bytes + n * ring


def test_one_conversation_has_the_memory_of_one_seat_from_its_first_question_to_its_last(monkeypatch):
    w = World(monkeypatch)
    assert w.rt.zp.step == 1 and w.rt.zp.pairs == CAP - 1 and w.rt.per_pair_mib[0] * (1 << 20) == w.of_seats(2) - w.of_seats(1)
    calls = len(w.card.kind)
    for _ in range(12):
        req = w.ask()
        w.step()
        assert w.running == [req] and w.card.vram() == w.of_seats(1)
        w.step()
        w.end(req)
        w.step()                                                        # (a pause)
        assert w.card.vram() == w.of_seats(1)
    assert len(w.card.kind) == calls and not w.boss.asks and w.rt.stats["books"] == 0, "nothing was mapped, nobody was asked"


@pytest.mark.parametrize("first", [True, False], ids=["the_first_ends", "the_second_ends"])
def test_a_second_conversation_takes_one_seat_more_and_whoever_ends_gives_it_back(monkeypatch, first):
    w = World(monkeypatch)
    a, b = w.ask(), None
    w.step()
    b = w.ask()
    w.step(), w.step()
    assert w.running == [a, b] and w.card.vram() == w.of_seats(2) and len(w.boss.asks) == 1
    w.end(a if first else b)
    w.step(), w.step()
    stays = b if first else a
    assert w.running == [stays] and w.card.vram() == w.of_seats(1), "one conversation, the memory of one"
    assert stays.req_pool_idx == 1 and int(stays.mamba_pool_idx) <= 2, "on the first seat (or the spare slot beside it): what came later is what goes"
    c = w.ask()
    w.step(), w.step()
    assert w.running == [stays, c] and w.card.vram() == w.of_seats(2)


@pytest.mark.parametrize("why", ["its_first_pass_is_to_come", "a_prompt_is_read_in_pieces", "its_state_goes_to_the_disk"])
def test_who_could_not_move_when_the_first_ended_moves_as_soon_as_he_can(monkeypatch, why):
    """He kept the memory of two seats until the next request ended: for all of his answer."""
    from flliper.srt import formhp_seat_compact as SC

    w = World(monkeypatch)
    a = w.ask()
    w.step()
    b = w.ask()
    w.reads = why == "its_first_pass_is_to_come"
    w.step(), w.step()
    real, tries = SC.execute, [0]
    if why == "a_prompt_is_read_in_pieces":
        w.sched.chunked_req = object()
    elif why == "its_state_goes_to_the_disk":
        def refuse(*args, **kw):
            tries[0] += 1
            raise SC.Refused("anchor_pinned", "test")

        monkeypatch.setattr(SC, "execute", refuse)
    w.end(a)
    for _ in range(40):
        w.step()
    assert w.running == [b] and b.req_pool_idx == 2 and w.card.vram() == w.of_seats(2)
    assert tries[0] in (0, 7), "the card is read for it at once, then behind 1, 2, 4, 8, 16 rounds"
    w.reads, w.sched.chunked_req = False, None
    monkeypatch.setattr(SC, "execute", real)
    for _ in range(40 if tries[0] else 3):
        w.step()
    assert b.req_pool_idx == 1 and w.card.vram() == w.of_seats(1)
    assert not w.rt.pending(), "and nobody asks any more"


@pytest.mark.parametrize("knows", [True, False], ids=["asked_before", "refused_by_the_driver"])
def test_who_waits_comes_in_when_the_card_has_the_room_and_not_all_have_to_fit(monkeypatch, knows):
    w = World(monkeypatch)
    w.card.room, w.knows = w.of_seats(2), knows
    asked = [w.ask() for _ in range(3)]
    w.settle()
    assert len(w.running) == (2 if knows else 1) and (w.card.fails == 0) == knows
    w.card.room = w.of_seats(3)
    w.rt.event("test: the card has room")
    for _ in range(8):
        w.rt.event("again"), w.step()
    assert w.running == asked and w.card.vram() == w.of_seats(3)


@pytest.mark.parametrize("fails", ["the_slot", "the_row", "the_ring"])
def test_what_a_map_that_failed_had_laid_goes_back_when_nobody_waits_any_more(monkeypatch, fails):
    w = World(monkeypatch)
    a = w.ask()
    w.step()
    w.knows, w.card.room = False, w.of_seats(1) + {"the_slot": 0, "the_row": w.slot.bytes, "the_ring": w.slot.bytes + w.row.bytes}[fails]
    w.ask()
    for _ in range(3):
        w.step()
    assert w.running == [a] and w.card.fails and w.card.vram() == w.card.room, "it goes on from there while somebody waits"
    w.waiting.clear()                                                   # (his client went away)
    w.step(), w.step(), w.step()
    assert w.card.vram() == w.of_seats(1) and not w.rt.pending()
    w.card.room = 1 << 40
    b = w.ask()
    w.rt.event("test"), w.settle()
    assert w.running == [a, b] and w.card.vram() == w.of_seats(2)


@pytest.mark.parametrize("seed", range(24))
def test_any_coming_and_going(monkeypatch, seed):
    r = random.Random(seed)
    w = World(monkeypatch)
    w.thread.later, w.knows = bool(seed % 2), seed % 3 > 0
    for turn in range(160):
        x = r.random()
        if x < 0.30 and len(w.waiting) < 3:
            w.ask()
        elif x < 0.55 and w.running:
            w.end(r.choice(w.running))
        elif x < 0.62:
            w.card.room = w.of_seats(r.randint(1, CAP)) + r.randrange(3) * PAGE if w.card.room > 1 << 39 else 1 << 40
            w.rt.event("test: the card")
        elif x < 0.80:
            w.thread.run()
        w.step()
    w.card.room = 1 << 40
    for _ in range(4):
        w.rt.event("test: the end")
        w.settle()
    assert not w.waiting or len(w.running) == CAP, "somebody waits beside free seats"
    while w.running:
        w.end(r.choice(w.running))
        w.settle()
        w.rt.event("again"), w.settle()
        n = len(w.running)
        assert w.card.vram() == w.of_seats(max(1, n)), (n, w.card.vram(), [w.of_seats(k) for k in range(1, CAP + 1)])
    assert not w.waiting


@pytest.mark.parametrize("busy", [False, True], ids=["at_rest", "while_a_seat_goes_back"])
def test_a_flush_clears_what_has_pages_and_touches_nothing_else(monkeypatch, busy):
    w = World(monkeypatch)
    a, b = w.ask(), w.ask()
    w.settle()
    w.end(a), w.end(b)
    w.thread.later, waited = busy, []
    w.step()
    if busy:
        job = w.rt.inflight
        assert job is not None and w.card.vram() == w.of_seats(2)
        monkeypatch.setattr(job.done_ev, "wait", lambda timeout=None: waited.append(timeout) or w.thread.run() or True)
    w.pool.mamba_pool.reset_state()
    assert w.rt.inflight is None and len(waited) == busy, "the pages' thread is through before anything is written"
    assert w.card.vram() == w.of_seats(1) and not w.card.written_without_pages()
    c, windows = w.pool.mamba_pool.mamba_cache, w.pool.mamba_pool._intermediate_conv_window_phys
    assert not bool(c.temporal[:, :3].any()) and not bool(c.conv[0][:, :3].any()) and not any(bool(t[:, :2].any()) for t in [*(getattr(c, n) for n in O.LISTS), *windows])
    w.ask()
    w.settle()
    assert len(w.running) == 1


def test_a_flush_writes_nothing_while_the_pages_do_not_come_to_rest_and_waits_for_a_job_behind_the_job(monkeypatch):
    w = World(monkeypatch)
    a, b = w.ask(), w.ask()
    w.settle()
    w.end(a), w.end(b)
    w.thread.later = True
    w.step()
    first = w.rt.inflight
    monkeypatch.setattr(first.done_ev, "wait", lambda timeout=None: False)
    before = S._STATE["raw"].clone()
    with pytest.raises(TimeoutError, match="nothing is written over them"):
        w.pool.mamba_pool.reset_state()
    assert torch.equal(before, S._STATE["raw"]) and bool(before.any())
    second = types.SimpleNamespace(kind="map", seats=2, done_ev=types.SimpleNamespace(wait=lambda timeout=None: waited.append("second") or setattr(w.rt, "inflight", None) or True))
    waited, real = [], w.rt.drain
    monkeypatch.setattr(first.done_ev, "wait", lambda timeout=None: waited.append("first") or w.thread.run() or True)
    monkeypatch.setattr(w.rt, "drain", lambda *a, **k: real(*a, **k) or (setattr(w.rt, "inflight", second) if waited == ["first"] else None))
    w.pool.mamba_pool.reset_state()
    assert waited == ["first", "second"] and not w.card.written_without_pages()


def test_which_rows_stand_is_known_behind_the_job_that_is_on_its_way(monkeypatch):
    """A flush has waited when it comes to the rows. Whoever asks for them alone must not count one whose pages are about to go."""
    w = World(monkeypatch)
    a, b = w.ask(), w.ask()
    w.settle()
    two = O.rows_standing()
    w.end(a), w.end(b)
    w.thread.later = True
    w.step()
    job = w.rt.inflight
    assert job is not None and O.rows().mapped == two
    monkeypatch.setattr(job.done_ev, "wait", lambda timeout=None: w.thread.run() or True)
    assert O.rows_standing() == two - 1 and w.rt.inflight is None


@pytest.mark.parametrize("lent_at", ["before_the_seat_goes", "while_it_goes", "after_it_went"])
def test_the_card_is_lent_to_somebody_else_and_comes_back(monkeypatch, lent_at):
    """The scheduler stands still for as long as another program has the card (FORMHP-VRAM-YIELD, the image phase): no turn of the seats, whatever they were at. What two conversations had goes back all the same, nobody takes
    a seat that is not there, and whoever waited meanwhile comes in."""
    w = World(monkeypatch)
    a, b = w.ask(), w.ask()
    w.settle()
    assert w.card.vram() == w.of_seats(2)
    w.thread.later = True
    w.end(a), w.end(b)
    if lent_at != "before_the_seat_goes":
        w.step()
        assert w.rt.inflight is not None
    if lent_at == "after_it_went":
        w.settle()
    w.thread.run()                                                      # the pages' thread goes on by itself; the scheduler does not come by
    lent = w.card.vram()
    assert lent == w.of_seats(2 if lent_at == "before_the_seat_goes" else 1)
    w.card.room = lent                                                  # .. and the rest of the card is somebody else's
    c, d = w.ask(), w.ask()                                             # (they come in when the card comes back, both at once)
    for _ in range(3):
        w.step(), w.thread.run()
    assert c in w.running and w.card.vram() <= lent, "the first seat was never given away"
    w.card.room = 1 << 40
    w.rt.event("test: the card is back")
    w.settle()
    assert w.running == [c, d] and w.card.vram() == w.of_seats(2)
    w.end(c), w.settle()
    assert w.card.vram() == w.of_seats(1) and w.running == [d]


def test_a_server_for_one_conversation_has_its_memory_from_the_start_and_for_good(monkeypatch):
    w = World(monkeypatch, cap=1)
    assert FS.runtime() is None and w.card.vram() == w.all_rows == PAGE + 2 * (w.slot.bytes + w.row.bytes), "one slot and the spare one, one row and nobody's"
    calls = len(w.card.kind)
    for _ in range(3):
        req = Req("r")
        assert w.pool.alloc([req]) is not None and w.pool.alloc([Req("too many")]) is None
        assert w.pages_of(int(req.mamba_pool_idx), req.req_pool_idx)
        w.mark(req)
        w.pool.free_mamba_cache(req), w.pool.free(req)
        w.pool.mamba_pool.reset_state()
        assert not any(bool(t.any()) for t in w.own_rows())
    assert len(w.card.kind) == calls and not w.card.written_without_pages()


def test_the_pipelined_prefill_reads_and_writes_the_states_of_the_seat_a_request_has_now(monkeypatch):
    """FORMHP-PF2B takes a request's states to its stages and brings them home by the request's number, asked for when it needs it. It counts on no second seat: one is open while one conversation runs, and the numbers are others
    behind a move."""
    from flliper.srt import formhp_pf2b_exec as PX
    from flliper.srt import formhp_pf2b_pools as PP

    w = World(monkeypatch)
    a, _between, b = w.ask(), w.ask(), w.ask()
    w.settle()
    pools = PX.HostPools(types.SimpleNamespace(token_to_kv_pool=types.SimpleNamespace(), req_to_token_pool=w.pool))
    away = lambda req: PP.PLS.writeback_payload([], LAYERS, pools.kv_of, pools.state_of, None, pools.state_idx(req.req_pool_idx), True)
    home = lambda req, pay: PP.apply_home(pay, [], LAYERS, pools.kv_of, pools.state_of, None, pools.state_idx(req.req_pool_idx), gdn_wb=True)
    states = lambda req: [t[:, int(req.mamba_pool_idx)].clone() for t in (w.pool.mamba_pool.mamba_cache.conv[0], w.pool.mamba_pool.mamba_cache.temporal)]
    pay, was_b = away(a), states(b)
    assert all(torch.equal(pay[f"{PP.PLS.WB_SSM}{l}.{i}"][0], t[l]) for i, t in enumerate(states(a)) for l in LAYERS), "conv windows and states of every layer, without the room up to a page"
    for t in pay.values():
        t += 1
    home(a, pay)
    assert all(torch.equal(x, y) for x, y in zip(states(b), was_b)) and torch.equal(states(a)[1], pay[f"{PP.PLS.WB_SSM}0.1"].new_tensor(torch.stack([pay[f"{PP.PLS.WB_SSM}{l}.1"][0] for l in LAYERS]).tolist()))
    w.born[a.rid] = [t.clone() for t in w.own(a)]
    first = int(b.mamba_pool_idx)
    w.end(a), w.end(_between)
    w.settle()
    assert w.card.vram() == w.of_seats(1) and first == 3 and int(b.mamba_pool_idx) < 3
    pay = away(b)
    assert all(torch.equal(pay[f"{PP.PLS.WB_SSM}{l}.{i}"][0], t[l]) for i, t in enumerate(was_b) for l in LAYERS), "found where it lies now"
    home(b, pay)
    track = int(w.pool.mamba_allocator.alloc(1)[0])                     # its state at the end of the pass is kept: a place in host RAM
    assert track > int(S._STATE["hot"])
    cut = types.SimpleNamespace(batch_index=0, host_slot=track)
    assert PX.carry_track_home(pools, [b], {0: b.req_pool_idx}, {b.rid: 0}, [cut], LAYERS) == 1
    assert all(torch.equal(t[:, track], x) for t, x in zip((w.pool.mamba_pool.mamba_cache.conv[0], w.pool.mamba_pool.mamba_cache.temporal), was_b))
    w.look()
