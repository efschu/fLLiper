# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ONE-PIECE + FORMHP-SEAT-PAGES: Mistral Large 5's recurrent states have a slot, and a row of the check, in one piece on pages of its own, and the pages of a seat stand while a request sits on it. CPU only, the driver is a stand-in.

(1) the geometry: what a slot holds lies in it, all layers behind one another, and nothing of two slots on one page; the plan books what the pool takes;
(2) the birth: the ids of running requests on the card, nobody's id 0 and every resting state in host RAM, the latter as they are needed, made ready ahead of the draws;
(3) the seats: one conversation costs one seat and no work; a second one gets its pages beside the rounds; whoever ends gives them back, whichever id it had; no id and no row without pages is ever handed out."""
from __future__ import annotations

import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

from flliper.srt import formhp_gdn_state as GS
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_one_piece as O
from flliper.srt import formhp_seat_pages as P
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt.configs.mamba_utils import Mamba2StateDType
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_statecache_1029 import FakeDriver

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
KIB, MIB = 1 << 10, 1 << 20
G = 32 * KIB
LAYERS, STEPS, CAP, SPARE = 3, 4, 4, 1
SSM, CONV = (2, 16, 32), (96, 3)                    # 4 KiB and 576 B a layer
F32, BF = torch.float32, torch.bfloat16


def params(layers=LAYERS, ssm=SSM, conv=(CONV,)):
    return types.SimpleNamespace(shape=types.SimpleNamespace(temporal=ssm, conv=list(conv)), dtype=types.SimpleNamespace(temporal=F32, conv=BF), layers=list(range(layers)))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.ENV_ANCHOR_ELASTIC, S.ENV_ANCHOR_GROUP, S.ENV_ANCHOR_BOOT, S.ENV_ANCHOR_HEADROOM, O.ENV, P.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(S, "konto_host", lambda *a: None)
    S._STATE.clear(), S._DECLARED.clear(), O.reset_for_tests(), P.reset_for_tests()
    yield
    S._STATE.clear(), S._DECLARED.clear(), O.reset_for_tests(), P.reset_for_tests()


class Vf:
    """The reservation of the rows: which bytes have pages; ``room`` more may get some."""

    def __init__(self, dev, sizes, log=None, **kw):
        self.buf, self.on, self.room, self.waited = torch.full((sizes[O.FIELD],), 7, dtype=torch.uint8), set(), 1 << 40, []

    def tensor(self, field, at, shape, dtype, fill=0):
        return self.buf[at: at + shape[0]]

    def claim_many(self, spans):
        new = {c for _f, a, b in spans for c in range(a // G, b // G)}
        assert not new & self.on and all(a % G == b % G == 0 for _f, a, b in spans)
        if len(new) * G > self.room:
            raise RuntimeError("out of memory")
        self.on |= new
        for _f, a, b in spans:
            self.buf[a:b] = 0

    def release_many(self, spans, fence=None):
        gone = {c for _f, a, b in spans for c in range(a // G, b // G)}
        assert gone <= self.on
        self.on -= gone
        self.waited.append(fence)

    def committed_bytes(self):
        return len(self.on) * G


class Driver(FakeDriver):
    """``pages``: what has pages at the moment, by granule -> on the card?"""

    def __init__(self):
        super().__init__(gran=G)
        self.pages, self.size, self.refuse = {}, {}, False

    def create(self, size, device, loc):
        if device and self.refuse:
            raise RuntimeError("out of memory")
        h = super().create(size, device, loc)
        self.size[h] = device
        return h

    def map(self, ptr, size, handle):
        super().map(ptr, size, handle)
        at = ptr - int(self.buf.data_ptr())
        for c in range(at // G, (at + size) // G):
            assert c not in self.pages
            self.pages[c] = self.size[handle]

    def unmap(self, ptr, size):
        super().unmap(ptr, size)
        at = ptr - int(self.buf.data_ptr())
        for c in range(at // G, (at + size) // G):
            del self.pages[c]

    def zero(self, ptr, n):
        at = ptr - int(self.buf.data_ptr())
        self.buf[at: at + n] = 0

    def of(self, entry, sid):
        """Where the pages of an id lie: True (card), False (host RAM), None (nowhere, not everywhere)."""
        n = entry.bytes // G
        got = {self.pages.get(sid * n + k) for k in range(n)}
        return got.pop() if len(got) == 1 else ("both" if None not in got else None)


class Now:
    """The mapping thread, done at once or when told."""

    def __init__(self):
        self.later, self.todo = False, []

    def submit(self, fn, *a):
        import concurrent.futures

        f = concurrent.futures.Future()

        def go():
            f.set_result(fn(*a))

        self.todo.append(go) if self.later else go()
        return f

    def run(self):
        todo, self.todo = self.todo, []
        for go in todo:
            go()


def born(monkeypatch, slots=24, cap=CAP, spare=SPARE, layers=LAYERS):
    """(driver, what born_pool gives, the rows' reservation)"""
    pr = params(layers)
    slot, row = O.entries_of(pr, STEPS, G)
    geom = S.StateCacheGeom(hot_slots=cap + spare, granule=G, entry_bytes=slot.bytes, row_bytes=row.bytes)
    monkeypatch.setattr(S, "wants_pool", lambda size: geom if size == slots else None)
    from flliper.srt.layers.moe import formhp_arena_vmm as AV

    vfs = []
    monkeypatch.setattr(AV, "open_fields", lambda dev, sizes, log=None, **kw: (vfs.append(Vf(dev, sizes)) or vfs[-1], "ok"))
    drv = Driver()
    assert S.born_pool(slots + 1, cap, pr, STEPS, "cpu") is None, "a pool the plan did not price: the caller's own"
    pool = S.born_pool(slots, cap, pr, STEPS, "cpu", slots_kw=dict(driver=drv, as_tensor=drv.as_tensor))
    return drv, pool, vfs[0]


# ---- (1) the geometry -----------------------------------------------------------------------------------------------------------------
def test_a_slot_and_a_row_lie_in_one_piece():
    slot, row = O.entries_of(params(), STEPS, G)
    assert slot.used == 3 * 4 * KIB + 7 * 256 and slot.bytes == G and row.bytes == 2 * G
    n = 5
    for e, shapes in ((slot, {"ssm": SSM, "conv0": CONV}), (row, {"ssm": (STEPS, *SSM), "conv0": (96, 6)})):
        raw = torch.zeros(n * e.bytes, dtype=torch.uint8)
        views = {k: e.view(raw, n, k) for k in e.parts}
        seen = torch.zeros(n * e.bytes, dtype=torch.int32)
        for name, t in views.items():
            assert tuple(t.shape) == (LAYERS, n, *shapes[name]) and t[0, 0].is_contiguous()
            for l in range(LAYERS):
                for s in range(n):
                    raw.zero_()
                    t[l, s].view(torch.uint8).fill_(1)
                    at = raw.nonzero().reshape(-1)
                    assert int(at.min()) >= s * e.bytes and int(at.max()) < (s + 1) * e.bytes and at.numel() == e.layer_bytes(name)
                    seen[at] += 1
        assert int(seen.max()) == 1, "no byte belongs to two"
        assert views["ssm"].data_ptr() == raw.data_ptr()
    with pytest.raises(ValueError):
        slot.view(torch.zeros(slot.bytes, dtype=torch.uint8), 2, "ssm")


@pytest.mark.parametrize("name, layers, ssm, conv, slot_mib, row_mib", [("95B", 32, (24, 64, 128), (16896, 3), 28, 104), ("422B", 40, (40, 64, 128), (28160, 3), 58, 214)])
def test_the_pages_of_the_two_models(name, layers, ssm, conv, slot_mib, row_mib):
    slot, row = O.entries_of(params(layers, ssm, (conv,)), 4, 2 * MIB)
    assert (slot.bytes / MIB, row.bytes / MIB) == (slot_mib, row_mib)


def test_the_plan_books_what_the_pool_takes(monkeypatch, tmp_path):
    from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
    from flliper.srt.mem_cache import mamba_pool_floor

    cp = Mamba2CacheParams(shape=types.SimpleNamespace(temporal=SSM, conv=[CONV]), layers=list(range(LAYERS)), dtype=Mamba2StateDType(conv=BF, temporal=F32))
    monkeypatch.setattr(GS, "ml5_cache_params", lambda d: cp)
    monkeypatch.setattr(mamba_pool_floor, "mamba_hard_floor", lambda sa, n: 5)
    monkeypatch.setattr(S, "anchor_tokens", lambda top, seats, spacing: 65536)
    monkeypatch.setattr(GS, "anchor_spacing_tokens", lambda sa: 8192)
    sa = types.SimpleNamespace(max_mamba_cache_size=None, speculative_algorithm="NEXTN", speculative_num_draft_tokens=STEPS, max_running_requests=CAP, speculative_eagle_topk=1)
    post = GS.post_from_server_args(sa, str(tmp_path), 1 << 20, cfg=None, statecache=True, statecache_granule=G)
    assert (post.pool_slots, post.hot_slots, post.align_slots) == (5 * CAP + 8, CAP + 1, 0)
    drv, pool, vf = born(monkeypatch, slots=post.pool_slots)
    assert post.state_bytes == S._STATE["device_bytes"] == G + 5 * G and post.spec_bytes == vf.committed_bytes() == CAP * 2 * G
    assert post.total_bytes == post.state_bytes + post.spec_bytes and post.host_bytes == S._STATE["host_bytes"]
    assert "ONE-PIECE" in post.line()
    for change in (dict(speculative_eagle_topk=4), dict(enable_hierarchical_cache=True), None):
        if change is None:
            monkeypatch.setenv(O.ENV, "0")
        old = GS.post_from_server_args(types.SimpleNamespace(**{**vars(sa), **(change or {})}), str(tmp_path), 1 << 20, cfg=None, statecache=True, statecache_granule=G)
        assert old.statecache.entry_bytes == old.statecache.row_bytes == 0 and "ONE-PIECE" not in old.line(), change


# ---- (2) the birth --------------------------------------------------------------------------------------------------------------------
def test_running_requests_on_the_card_and_everybody_else_in_host_ram(monkeypatch):
    drv, pool, vf = born(monkeypatch, layers=9)         # (two pages a slot)
    e = S.one_piece()
    assert e.bytes == 2 * G and [drv.of(e, k) for k in range(25)] == ["both"] + [True] * 5 + [False] * 4 + [None] * 15
    assert drv.pages[0] is True and drv.pages[1] is False, "nobody's id has one page on the card, the tensor's address"
    assert not pool.temporal[:, :10].any() and not pool.conv[0][:, :10].any() and not pool.row_ssm[:, :CAP].any()
    assert int(pool.temporal.data_ptr()) == S._STATE["ptr"] and S.hot_mapped() == [1, 2, 3, 4, 5]
    assert S.zone_state() is None, "the seat pairs of formhp_seats have no business here"
    at, step, n = S.layer_span(7)
    assert at == pool.temporal[0, 7].data_ptr() and at + 2 * step == pool.temporal[2, 7].data_ptr() and n == 4 * KIB


def test_a_flush_touches_only_what_has_pages(monkeypatch):
    drv, pool, vf = born(monkeypatch)
    drv.buf.fill_(9)
    assert S.zero_slots(2)
    e = S.one_piece()
    for sid in range(25):
        x = drv.buf[sid * e.bytes: (sid + 1) * e.bytes]
        assert bool((x == (0 if 2 <= sid <= 9 else 9)).all()), sid


def engaged(monkeypatch, now=None, **kw):
    drv, pool, vf = born(monkeypatch, **kw)
    now, st = now or Now(), S._STATE
    a = MambaSlotAllocator(st["slots"] - 1, "cpu")
    mp = types.SimpleNamespace(mamba_cache=types.SimpleNamespace(temporal=pool.temporal))
    monkeypatch.setattr(S, "selftest", lambda p: "ok")
    monkeypatch.setattr(S, "_anchor_zero", drv.zero)
    monkeypatch.setattr(S, "_driver", lambda: drv)
    S.engage(types.SimpleNamespace(mamba_allocator=a, mamba_pool=mp, tree_cache=None))
    monkeypatch.setattr(S, "strict_now", lambda: False)
    return drv, pool, vf, a, now


def test_a_resting_state_has_its_pages_before_somebody_draws_it(monkeypatch):
    """MUTANT (nothing ahead): the draw maps them itself, in front of a round."""
    drv, pool, vf, a, now = engaged(monkeypatch)
    e = S.one_piece()
    ahead = lambda: S.anchor_ahead(0.0, executor=now, driver=drv, zero=drv.zero)  # noqa: E731
    assert a.zone_limit("anchor") == 9
    ahead(), ahead()
    in_draw = []
    monkeypatch.setattr(S, "anchor_grow", lambda n, **kw: in_draw.append(n) or 0)
    a.set_cold_grow(lambda n: S.anchor_grow(n), 0)
    held = []
    for _ in range(19):
        sid = int(a.alloc(1)[0])
        assert drv.of(e, sid) is False and sid not in held
        held.append(sid)
        ahead(), ahead()
    assert held == list(range(6, 25)) and not in_draw, "the lowest free one first, so the top ones can go back"
    assert S.anchor_mapped_groups() == 19 and a.zone_limit("anchor") is None


def test_a_draw_waits_for_pages_that_are_being_made_and_else_makes_its_own(monkeypatch):
    now = Now()
    drv, pool, vf, a, now = engaged(monkeypatch, now)
    grow = S.anchor_grow
    a.set_cold_grow(lambda n: grow(n, driver=drv, zero=drv.zero), 0)
    for _ in range(4):
        a.alloc(1)
    now.later = True
    S.anchor_ahead(0.0, executor=now, driver=drv, zero=drv.zero)
    job = S._STATE["anchor"]["job"]
    assert job is not None and not job.done()
    real = job.result
    job.result = lambda: (now.run(), real())[1]                   # (the wait)
    assert int(a.alloc(1)[0]) == 10 and S._STATE["anchor"]["job"] is None and S.anchor_mapped_groups() == 7
    for _ in range(3):
        a.alloc(1)                                                # (two were ready, the third makes its own)
    assert S.anchor_mapped_groups() == 8


# ---- (3) the seats --------------------------------------------------------------------------------------------------------------------
class Seats:
    def __init__(self, monkeypatch, **kw):
        self.drv, self.pool, self.vf, self.a, self.now = engaged(monkeypatch, **kw)
        self.e, self.t, self.free, self.lent = S.one_piece(), 0.0, None, 0
        self.rows = O.rows()
        self.mapper = P.Mapper(P.PieceOps(self.rows, driver=self.drv, zero=self.drv.zero), executor=lambda: self.now)
        self.rt = P.SeatPages(CAP, self.a, self.mapper, slot_bytes=self.e.bytes, row_bytes=self.rows.row_bytes, spare=SPARE, free_mib=lambda: self.free, lent=lambda: self.lent, clock=lambda: self.t)
        self.reqs = {}

    def start(self, name):
        self.reqs[name] = sid = int(self.a.alloc_hot(1)[0])
        assert self.drv.of(self.e, sid) is True, "a running request's state lies on the card"
        self.pool.temporal[:, sid] = 5.0
        return sid

    def end(self, name):
        self.a.free(torch.tensor([self.reqs.pop(name)]))

    def look(self, n=None, times=3):
        for _ in range(times):
            self.rt.tick(len(self.reqs) if n is None else n)
            self.t += 0.1

    def check(self):
        on = set(S.hot_mapped())
        assert set(self.reqs.values()) <= on and all((self.drv.of(self.e, k) is True) == (k in on) for k in range(1, CAP + SPARE + 1))
        assert self.vf.on == set(range(self.rows.mapped * self.rows.row_bytes // G))
        free = set(self.a.free_slots.tolist())
        assert not {k for k in free if k <= CAP + SPARE} - on, "no id without pages can be drawn"
        assert len(self.a.free_slots) == len(free)


@pytest.mark.parametrize("kind", ["unmap", "map"])
def test_a_flush_waits_for_the_pages_that_are_on_their_way(monkeypatch, kind):
    import threading

    from flliper.srt.mem_cache import memory_pool as MP

    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.rt.want(2)
    assert s.rt.want(2) == 2 and s.start("b")
    s.look()
    s.now.later = True
    if kind == "unmap":
        s.end("b"), s.look(1, times=1)
    else:
        s.rt.want(3)
    job, did = s.rt.job, []
    assert job is not None and job.kind == kind and not job.done_ev.is_set()
    monkeypatch.setitem(P._RT, "rt", s.rt)
    real = S.zero_slots
    monkeypatch.setattr(S, "zero_slots", lambda keep=0, of=None: did.append((job.done_ev.is_set(), s.rt.job is None, set(S.hot_mapped()) == s.rt.ids)) or real(keep, of))
    pool = types.SimpleNamespace(_sync_device=lambda: None, _raw=None, mamba_cache=s.pool, replayssm_write_pos=None, SpeculativeState=type("No", (), {}))
    late = threading.Timer(0.2, s.now.run)
    late.start()
    MP.MambaPool.reset_state(pool)
    late.join()
    assert did == [(True, True, True)], "the slots are looked at when the pages are settled"
    s.check()


def test_a_flush_writes_nothing_over_pages_that_do_not_settle(monkeypatch):
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    s.now.later = True
    s.rt.want(2)
    with pytest.raises(TimeoutError):
        s.rt.barrier(0.05)
    assert s.rt.job is not None
    s.now.run(), s.rt.barrier(0.05)
    assert s.rt.job is None


def test_one_conversation_has_one_seat_and_nothing_is_done_for_it(monkeypatch):
    s = Seats(monkeypatch)
    assert s.rt.booked_bytes == 5 * G + 4 * 2 * G and s.rt.idle_bytes() == 0
    s.look(0)
    assert s.rt.ids == {1} and s.rows.mapped == 1 and s.rt.idle_bytes() == 4 * G + 3 * 2 * G
    n, calls = dict(s.rt.count), len(s.drv.calls)
    for _ in range(3):
        assert s.start("a") == 1
        s.look(), s.check()
        s.end("a")
        s.look()
    assert s.rt.count == n and len(s.drv.calls) == calls, "neither its questions nor its pauses map or give a page"


def test_the_second_one_gets_its_pages_beside_the_rounds_and_gives_them_back(monkeypatch):
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    s.now.later = True
    assert s.rt.want(2) == 1 and s.rt.pending_bytes() == 3 * G, "asked for, not there yet: it waits, the first one runs on"
    assert s.rt.idle_bytes() == 3 * G + 2 * 2 * G, "the lend may not have them any more"
    s.now.run()
    assert s.rt.want(2) == 2 and s.rt.pending_bytes() == 0 and s.start("b") == 2
    s.check()
    s.now.later = False
    s.end("b"), s.look(), s.check()
    assert s.rt.ids == {1} and s.rows.mapped == 1 and s.rt.open == 1


def test_whoever_ends_first_gives_its_own_pages(monkeypatch):
    """MUTANT (always the highest id): the one that runs on loses the state under it."""
    s = Seats(monkeypatch)
    s.look(0), s.rt.want(3), s.rt.want(3)
    for k, name in enumerate("abc"):
        assert s.start(name) == k + 1
    s.end("a"), s.look(), s.check()
    assert s.rt.ids == {2, 3} and s.rows.mapped == 2 and s.rt.count["stranded"] == 1
    assert bool((s.pool.temporal[:, 3] == 5).all()) and bool((s.pool.temporal[:, 2] == 5).all())
    assert s.rt.want(3) == 2 and s.rt.want(3) == 3 and not s.pool.temporal[:, 1].any() and s.start("d") == 1, "the free id comes back first, empty"


def test_pages_go_behind_the_rounds_that_read_them(monkeypatch):
    s = Seats(monkeypatch)
    order = []
    fence = types.SimpleNamespace(synchronize=lambda: order.append(("waited", set(S.hot_mapped()), s.rows.mapped)))
    s.rt.fence = lambda: order.append("event") or fence
    s.look(0, times=1)
    assert order == ["event", ("waited", {1, 2, 3, 4, 5}, 4)] and s.rows.mapped == 1


def test_no_room_means_the_lend_first_and_a_refusal_changes_nothing(monkeypatch):
    s = Seats(monkeypatch)
    s.look(0), s.start("a")
    s.free, s.lent = 100.0, 2
    s.look(2, times=1)
    assert s.rt.open == 1 and s.rt.job is None and s.rt.count["waited"] == 1 and s.rt.idle_bytes() == 3 * G + 4 * G
    s.lent = 0                                                    # (nothing is on its way: it is tried, whatever the figure says)
    s.drv.refuse = True
    s.look(2), s.check()
    assert s.rt.open == 1 and s.rt.count["failed"] >= 1
    s.drv.refuse, s.vf.room = False, 0                            # (the id gets pages, the row does not)
    s.look(2), s.check()
    assert s.rt.open == 1 and s.rows.mapped == 1
    s.vf.room = 1 << 40
    s.look(2), s.check()
    assert s.rt.open == 2 and s.start("b") == 2
    s.check()


def test_pages_on_their_way_are_neither_idle_nor_free(monkeypatch):
    """What stands, what is idle and what comes are all that is booked, at every moment. MUTANTS: only a job that is laying pages counts (a request that waits for lent rows has none yet); the pages count on when they stand."""
    s = Seats(monkeypatch)
    whole = lambda: s.rt.bytes_of(len(s.rt.ids), s.rt.rows) + s.rt.ring_on + s.rt.idle_bytes() + s.rt.coming_bytes() == s.rt.booked_bytes  # noqa: E731
    s.look(0), s.start("a"), s.look()
    assert s.rt.coming_bytes() == 0 and whole()
    s.free, s.lent = 100.0, 2
    s.look(2, times=1)
    assert s.rt.job is None and s.rt.wait_t is not None and s.rt.pending_bytes() == 0
    assert s.rt.coming_bytes() == s.rt.bytes_of(1, 1) > 0 and whole()
    monkeypatch.setitem(P._RT, "rt", s.rt)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 720.0)
    assert LR.free_for_rows_mib() == 720.0 - s.rt.bytes_of(1, 1) / MIB
    s.look(2)
    assert s.rt.open == 2 and s.rt.coming_bytes() == 0 and whole() and LR.free_for_rows_mib() == 720.0
    s.look(1)
    assert s.rt.coming_bytes() == 0 and whole()
    monkeypatch.setattr(LR, "driver_free_mib", lambda: None)
    assert LR.free_for_rows_mib() is None


def test_nobody_waits_for_a_line(monkeypatch):
    """The 422B: a seat is 272 MiB, 573 are free beside a decode, a lent level is 285: the seat leaves less than 400 MiB, and the lend has nothing to give for it. MUTANT (as long as rows are lent): the second request never runs."""
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    s.free, s.lent = 300.0, 7
    t0, tries = s.t, 0
    while s.rt.want(2) < 2:
        s.t += 0.01
        tries += 1
        assert tries < 50
    assert P.ROOM_S <= s.t - t0 <= P.ROOM_S + 0.03 and s.start("b") == 2
    s.check()
    s.end("b"), s.look()
    s.free = 5000.0
    n = s.rt.count["waited"]
    assert s.rt.want(2) == 1 and s.rt.want(2) == 2 and s.rt.count["waited"] == n, "with room at once"


def test_a_refusal_behind_the_wait_is_tried_again_until_it_holds(monkeypatch):
    """The wait is over, rows are still lent, and the driver has nothing: the first request goes on, nothing is half done, and the second one runs as soon as there is memory."""
    from flliper.srt import formhp_vram_mapper as VM

    trims = []
    monkeypatch.setattr(VM, "trim", lambda why, torch=None: trims.append(why) or 1.0)
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    s.free, s.lent = 300.0, 7
    real, s.drv.create = s.drv.create, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA_ERROR_OUT_OF_MEMORY"))
    for _ in range(60):
        assert s.rt.want(2) == 1
        s.t += 0.01
    assert s.rt.count["failed"] >= 5 and len(trims) == 1, "torch's unused blocks go back once, not at every refusal: it waits for the card"
    P._TRIM[0] -= P.TRIM_S
    s.t += P.AGAIN_S
    s.rt.want(2), s.rt.want(2)
    assert len(trims) == 2
    s.check()
    s.drv.create = real
    for _ in range(20):
        s.t += 0.01
        if s.rt.want(2) == 2:
            break
    assert s.start("b") == 2
    s.check()


def test_what_torch_does_not_use_is_enough(monkeypatch):
    from flliper.srt import formhp_vram_mapper as VM

    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    real, full = s.drv.create, [True]
    s.drv.create = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA_ERROR_OUT_OF_MEMORY")) if full[0] else real(*a, **k)
    monkeypatch.setattr(VM, "trim", lambda why, torch=None: full.__setitem__(0, False) or 1.0)
    from flliper.srt import formhp_blocking_sync as BS

    monkeypatch.setattr(BS, "nothing_owed", lambda: False)         # a kernel waits for a word of this thread: not now
    s.rt.want(2), s.rt.want(2)
    assert full[0] and s.rt.count["failed"] == 1
    monkeypatch.setattr(BS, "nothing_owed", lambda: True)
    s.t += P.AGAIN_S
    s.rt.want(2)
    assert s.rt.want(2) == 1 and not full[0], "it went back on this thread, and the pages are asked for again at once"
    assert s.rt.want(2) == 2 and s.rt.count["failed"] == 2 and s.start("b") == 2
    s.check()


def owners(s, reserve, lent, level=100.0):
    """A card whose owner keeps ``reserve`` MiB, and a lend of ``lent`` levels that gives back what it is told, a while after it was told."""
    s.rt.owner.reserve, s.rt.owner.level_mib, s.rt.owner.giving, s.lent = (lambda: reserve), (lambda: level), (lambda: s.giving), lent
    s.giving = False


def test_what_the_owner_of_the_card_keeps_is_not_taken_while_rows_are_lent(monkeypatch):
    """He keeps 2 000 MiB for a game. The lend is told how many levels may stand, once, exactly as many fewer as are missing: not twice while it gives back."""
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    monkeypatch.setitem(P._RT, "rt", s.rt)
    need = 3 * G / P.MIB
    s.free = 2000.0
    owners(s, 2000.0, 40)
    told = []
    for k in range(60):
        assert s.rt.want(2) == 1
        told.append(P.most_levels())
        s.giving = k > 20                                          # (from here on its rows are on their way)
        s.t += 0.01
    want = 40 - max(1, -(-need // 100))
    assert [x for x in told if x is not None] == [want] * sum(x is not None for x in told) and told[-1] == want
    lend = types.SimpleNamespace(k_max=100, k_boot=10, level_bytes=P.MIB, pass_post_mib=50.0, levels_for=lambda mib: int(mib))
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
    assert LR.LendRows.levels_lendable(lend) == want, "and it hears of it"
    s.giving, s.lent, s.free = False, int(want), 2000.0 + need     # it has given back
    s.rt.want(2)
    assert s.rt.want(2) == 2 and P.most_levels() is None and s.start("b") == 2
    s.check()


@pytest.mark.parametrize("lent", [0, 7], ids=["nothing is lent", "experts do not go"])
def test_the_second_request_waits_for_the_first_answer_rather_than_take_what_the_owner_keeps(monkeypatch, caplog, lent):
    """As long as an answer runs he waits, as with one seat, whatever is lent; the log says so. When it is over one seat stands for him, as ever. MUTANTS (five seconds, then it is taken; with the lend off at once and without a
    word): the game loses its memory."""
    caplog.set_level("WARNING")
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    s.free = 2000.0
    owners(s, 2000.0, lent)
    s.rt.owner.others = lambda: bool(s.reqs)
    for _ in range(2600):                                          # 130 s
        assert s.rt.want(2) == 1
        s.t += 0.05
    said = [r for r in caplog.records if "the owner of the card keeps free" in r.getMessage()]
    assert len(said) == 3 and {r.levelname for r in said} == {"ERROR" if lent else "WARNING"}, "behind 5 s, then once a minute"
    s.end("a")
    s.rt.tick(1)
    assert s.rt.open == 1 and s.start("b") == 1 and s.rt.wait_t is None
    s.check()


def test_who_goes_while_he_waits_leaves_nothing_behind(monkeypatch):
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    monkeypatch.setitem(P._RT, "rt", s.rt)
    s.free = 2000.0
    owners(s, 2000.0, 7)
    for _ in range(20):
        s.rt.want(2)
        s.t += 0.01
    assert P.most_levels() is not None
    s.rt.tick(1)                                                   # (the client is gone)
    assert P.most_levels() is None and s.rt.wait_t is None


def test_nothing_is_kept_and_nobody_waits_for_it(monkeypatch):
    s = Seats(monkeypatch)
    s.look(0), s.start("a"), s.look()
    s.free = 500.0 + 3 * G / P.MIB
    owners(s, 0.0, 7)
    s.rt.want(2)
    assert s.rt.want(2) == 2 and s.rt.owner.most is None
    assert s.rt.owner.may(-50.0) and s.rt.owner.most is None      # (the driver has less than is needed: he is asked, and says so himself)


def test_a_draw_between_the_look_and_the_pages(monkeypatch):
    """An id that is drawn after its seat closed is not taken away under it."""
    s = Seats(monkeypatch)
    s.now.later = True
    s.rt.tick(1)                                                  # (closing: ids 2..5 wait for the mapping thread)
    assert s.start("a") == 1
    assert s.a.alloc_hot(1)[0] > CAP + SPARE, "nobody draws one of them"
    s.now.run(), s.rt.tick(1), s.check()
    assert s.rt.ids == {1}


def test_a_round_that_is_too_wide_all_the_same_finds_pages(monkeypatch, caplog):
    s = Seats(monkeypatch)
    s.look(0)
    s.rt.ensure(1)
    assert s.rows.mapped == 1
    s.rt.ensure(3)
    assert s.rows.mapped == 3 == s.rt.rows and "pages for 1 rows" in caplog.text


@pytest.mark.parametrize("seed", range(12))
def test_requests_come_and_go(monkeypatch, seed):
    s, rnd, name = Seats(monkeypatch), random.Random(seed), 0
    waiting = 0
    for _ in range(120):
        what = rnd.random()
        if what < 0.35:
            waiting += 1
        elif what < 0.7 and s.reqs:
            s.end(rnd.choice(sorted(s.reqs)))
        s.now.later = rnd.random() < 0.4
        s.drv.refuse = rnd.random() < 0.1
        if rnd.random() < 0.5:
            s.now.run()
        s.rt.tick(len(s.reqs) + waiting)
        s.t += rnd.random() * 0.06
        may = s.rt.want(len(s.reqs) + waiting)
        assert may <= CAP
        while waiting and len(s.reqs) < may:
            waiting, name = waiting - 1, name + 1
            s.start(name)
        s.rt.ensure(len(s.reqs))
        assert len(s.reqs) <= s.rows.mapped and all(bool((s.pool.temporal[:, k] == 5).all()) for k in s.reqs.values())
        if s.rt.job is None:
            s.check()
    s.now.later = s.drv.refuse = False
    s.now.run(), s.look(len(s.reqs) + waiting, times=6)
    assert s.rt.open == max(1, min(CAP, len(s.reqs) + waiting))
    for k in list(s.reqs):
        s.end(k)
    s.look(0, times=6), s.check()
    assert len(s.rt.ids) == 1 and s.rows.mapped == 1


# ---- the places in the server ---------------------------------------------------------------------------------------------------------
def test_the_scheduler_asks_and_the_lend_hears_of_it(monkeypatch):
    from flliper.srt import formhp_detach

    drv, pool, vf, a, now = engaged(monkeypatch)
    sched = types.SimpleNamespace(max_running_requests=CAP, running_batch=types.SimpleNamespace(reqs=[]), last_batch=None, chunked_req=None, waiting_queue=[])
    alone = []
    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: bool(alone))
    P.scheduler_tick(sched)
    assert P.runtime() is None and FS.admission_cap(sched, 0) is None and FS.granted_seats() is None, "not alone yet: every seat stands"
    alone.append(1)
    monkeypatch.setattr(P.Mapper, "executor", lambda self: now)
    monkeypatch.setattr(FS, "_zero_range", drv.zero)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: None)
    for _ in range(2):
        P.scheduler_tick(sched)
    rt = P.runtime()
    assert rt.cap == CAP and rt.ids == {1} and LR._kv_index_idle_mib() == pytest.approx(rt.idle_bytes() / MIB) and rt.idle_bytes() == 4 * G + 6 * G
    sched.waiting_queue = ["x", "y"]
    assert FS.admission_cap(sched, 0) == 1 and FS.admission_cap(sched, 0) == 2 == FS.granted_seats()
    FS.guard(sched, types.SimpleNamespace(reqs=[1, 2]))
    assert not FS._engage_due()


def test_a_short_prompt_between_the_pieces_of_a_long_one_keeps_its_seat(monkeypatch, caplog):
    """The look at the seats comes before the short one joins those that run: it has left the queue, and the long one is still half read. MUTANT (beside a half-read prompt nobody of the last pass counts): its seat is taken from
    under it, and the next round of the two makes its pages anew."""
    from flliper.srt import formhp_detach

    drv, pool, vf, a, now = engaged(monkeypatch)
    long, short, third = object(), object(), object()
    of = lambda *reqs, extend=True: types.SimpleNamespace(reqs=list(reqs), forward_mode=types.SimpleNamespace(is_extend=lambda: extend))  # noqa: E731
    sched = types.SimpleNamespace(max_running_requests=CAP, running_batch=of(), last_batch=None, chunked_req=None, waiting_queue=[long])
    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)
    monkeypatch.setattr(P.Mapper, "executor", lambda self: now)
    monkeypatch.setattr(FS, "_zero_range", drv.zero), monkeypatch.setattr(LR, "driver_free_mib", lambda: None)

    def look(n):
        for _ in range(3):
            P.scheduler_tick(sched)
        rt = P.runtime()
        assert (rt.open, len(rt.ids), rt.rows) == (n, n, n) and rt.job is None

    look(1)
    given = P.runtime().count["given"]                           # (what the start had laid and nobody needs)
    sched.waiting_queue, sched.chunked_req, sched.last_batch = [short], long, of(long)
    look(2)
    for last in (of(short), of(long, short)):                    # a pass of its own (R2), and one it rides in
        sched.waiting_queue, sched.last_batch, sched.running_batch = [], last, of()
        look(2)
    sched.running_batch, sched.last_batch = of(short, extend=False), of(long)
    look(2)
    sched.waiting_queue = [third]
    look(3)
    sched.waiting_queue, sched.last_batch = [], of(long, third)
    look(3)
    sched.running_batch = sched.last_batch = of(short, third, long)      # (the batch that runs is the last pass itself: nobody counts twice)
    look(3)
    assert P.runtime().count["given"] == given, "nobody's seat was closed on the way"
    sched.running_batch, sched.last_batch, sched.chunked_req = of(long, extend=False), None, None
    look(1)


def test_an_id_without_pages_is_nobodys_leak(monkeypatch):
    """MUTANT (every VRAM id there could be): the idle server looks for eight states that somebody forgot, again and again, and waits for the card each time."""
    s = Seats(monkeypatch)
    assert S._ids_with_pages() == (5, 4)
    s.look(0)
    free = s.a.free_slots
    assert S._ids_with_pages() == (1, 4) == (int((free <= 5).sum()), int((free > 5).sum()))
    s.start("a")
    assert S._ids_with_pages()[0] - s.a.hot_free_count() == 1


def test_off_every_seat_keeps_its_pages(monkeypatch):
    from flliper.srt import formhp_detach

    drv, pool, vf, a, now = engaged(monkeypatch)
    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)
    monkeypatch.setenv(P.ENV, "0")
    P.scheduler_tick(types.SimpleNamespace(max_running_requests=CAP))
    assert P.runtime() is None and S.hot_mapped() == [1, 2, 3, 4, 5] and P.idle_mib_for_lend() == 0.0
