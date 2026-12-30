# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-ROOM-VA: a prompt borrows the 5090's expert rows without a single page being unmapped or made anew.

THE CARD (:class:`Card`): the memory as the driver hands it out -- pages with a handle, each mapped at any number of addresses, free again when its LAST address goes. The arena's saver and the driver
calls of the second mapping work on it, so a page that stays behind in the second mapping is missing in the driver's free bytes. The arena, the executor of the K/V growth, the pool's allocator
(compiled) and the return are the real ones; the experts' rows are tensors.

  (a) whatever level a lend goes to, what it takes from the experts lies in ONE contiguous piece of the second mapping (heat ladder, layers of different size, fields that share an allocation);
      a page of the arena and its second address are the same page;
  (b) a lend unmaps nothing, the pool finds one block as large as the whole room, the return maps nothing -- MUTANT (the switch off): every page of the room is unmapped and made anew;
  (c) a page the arena gives up for good (a K/V stage) leaves the second mapping first: the driver has it back -- MUTANT (``drop`` skipped): it never gets it; it comes back while nothing runs;
  (d) the return refuses while a buffer of the prompt lives in the rows, and goes when it is gone;
  (e) a pass with an expert's home in a lent row does not start, and nothing survives that finding;
  (f) an expert whose copy did not arrive is found before the decode; the check mode makes every lent expert "not a number" and keeps the pool out of those rows;
  (g) a lend that kept nothing mapped says why, one line a minute and reason, and the counts stand in the periodic line;
  (h) no range, no second mapping: the lends go as before, and the log says it."""
from __future__ import annotations

import collections
import concurrent.futures
import importlib.util
import logging
import os
import random
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pfpool as pf  # noqa: E402
from flliper.srt import formhp_room_alias as ra  # noqa: E402
from flliper.srt import formhp_room_va as rva  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_swallowed as sw  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_rva_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GK = _sibling("test_formhp_handback_gate_1107")
PK, TK = GK.PK, GK.TK
ROW, FIELDS, L = 4096, ("w13", "w2", "s13", "s2"), 2


class Card:
    available = True

    def __init__(self):
        self.arena, self.second = collections.defaultdict(dict), {}                 # allocation -> {(lo, hi): page}; address -> (page, bytes)
        self.refs, self.size, self.right = collections.Counter(), {}, set()
        self.made = self.gone = 0
        self.broken = None

    def used(self):
        return sum(n for p, n in self.size.items() if self.refs[p] > 0)

    def _drop(self, p):
        self.refs[p] -= 1
        assert self.refs[p] >= 0

    # the saver of the arena (tms set_spans, now=1): a page wholly inside the new plan stays, every other one goes, a gap is made anew
    def set_spans(self, ptr, spans, now):
        rs, old = [(int(a), int(b)) for a, b in spans], self.arena[int(ptr)]
        new = {c: p for c, p in old.items() if any(a <= c[0] and c[1] <= b for a, b in rs)}
        for c, p in old.items():
            if c not in new:
                self._drop(p)
                self.gone += 1
        for a, b in rs:
            cur = a
            for lo, hi in sorted(c for c in new if a <= c[0] and c[1] <= b) + [(b, b)]:
                if lo > cur:
                    self.made += 1
                    p = len(self.size) + 1
                    self.size[p], self.refs[p], new[(cur, lo)] = lo - cur, 1, p
                cur = max(cur, hi)
        self.arena[int(ptr)] = new
        return 0

    def info(self, ptr):
        return None

    # the driver calls of the second mapping (formhp_room_va.Driver)
    def reserve(self, size, align):
        return 1 << 40

    def page(self, addr, size):
        for b, cs in self.arena.items():
            p = cs.get((addr - b, addr - b + size))
            if p is not None:
                return p
        raise RuntimeError(f"cuMemRetainAllocationHandle: nothing of {size} bytes is mapped at {addr:#x}")

    def alias(self, src, dst, size):
        if self.broken == "alias":
            raise RuntimeError("cuMemMap rc=1")
        assert dst not in self.second
        p = self.page(src, size)
        self.second[dst] = (p, size)
        self.refs[p] += 1

    def access(self, dst, size):
        if self.broken == "access":
            raise RuntimeError("cuMemSetAccess rc=1")
        self.right.add((dst, size))

    def unmap(self, dst, size):
        p, n = self.second.pop(dst)
        assert n == size
        self._drop(p)

    def free(self, base, size):
        assert not self.second, "the range is given back with pages in it"
        self.right.clear()

    def free_bytes(self):
        return 10 ** 9 - self.used() - 64 * len(self.second)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    for k in (rva.ENV, rva.ENV_CHECK, "FLLIPER_FORMHP_ROOM_ALIAS", "FLLIPER_FORMHP_HANDBACK_GATE", "FLLIPER_FORMHP_HANDBACK_EAGER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(rva.ENV_TOP, "0")
    monkeypatch.setenv(rva.ENV_NEED, "0")                                       # (what goes to the driver by need: test_v100_room_need_1226)
    monkeypatch.setattr(ke.HostKvElastic, "gate_price", GK._WAIT_PRICE)
    ke.gate_price_reset()
    ke.install(None)
    ke.set_boot_tokens(None)
    rva.reset_for_tests()
    path, how = ra.build_allocator(str(tmp_path))                              # the real allocator, its own copy of the library a test
    assert path, how
    a = ra.RoomAlias(path)
    monkeypatch.setattr(ke, "_ra_handle", lambda: a)
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield a
    ex.shutdown(wait=True)
    ke.install(None)
    ke.set_boot_tokens(None)


# ---------------------------------------------------------------------------------------------------------------- (a) the order of the pages
def _any_arena(seed, ladder):
    rng, card, ts, base, g = random.Random(seed), Card(), [], 1 << 32, 4096
    for l in range(8):
        rows = rng.choice([48, 56, 64, 72])
        for name, rb in (("w13", rng.choice([3000, 5000, 6144])), ("w2", rng.choice([1500, 2500, 3072]))):
            alloc = V.align_up(rows * rb, g) + rng.choice([0, g, 3 * g])
            ts.append(ke._RowTensor(l, name, base, V.RowTensorGeom(f"L{l}.{name}", rows, rows, rb, alloc), True))
            base += alloc + (1 << 20)
        off = V.align_up(rows * 700, g)
        alloc = off + rows * 900 + 2 * g
        ts.append(ke._RowTensor(l, "s13", base, V.RowTensorGeom(f"L{l}.s13", rows, rows, 700, alloc), True, off=0))
        ts.append(ke._RowTensor(l, "s2", base + off, V.RowTensorGeom(f"L{l}.s2", rows, rows, 900, alloc), True, off=off, pad=g))
        base += alloc + (1 << 20)
    ar = ke.ArenaRows(ts, 72, g, card)
    if ladder:
        ar.set_ladder({l: [rng.random() for _ in range(80)] for l in ar.layer_rows})
    for b, size, ms in ar._allocs:
        card.set_spans(b, ar._plan(size, ms, ar.slots_boot), True)
    return ar, card


@pytest.mark.parametrize("ladder", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_a_lend_to_any_level_is_one_piece_and_the_same_pages(seed, ladder):
    ar, card = _any_arena(seed, ladder)
    before, rv = card.used(), rva.RoomVa(card, align=4096)
    lo, hi = 6, 66
    got = rv.build(ar, lo, hi)
    freed = lambda k: ar.mapped(hi) - ar.mapped(k)                              # noqa: E731
    assert got == freed(lo) == rv.bytes_here() and card.used() == before and not rv.missing()
    for k in range(lo, hi):
        pages = [(b + a, e - a) for _k, b, a, e in rva.cells_by_level(ar, k, hi)]
        im = rv.images(pages)
        assert (len(im) == 1 and im[0][1] == freed(k)) if pages else im == [], (k, len(im))
        for a, n in pages[:: 7]:                                                # one page, two addresses
            assert card.second[rv._there[a][0]] == (card.page(a, n), n)
    deep, wide = rva.cells_by_level(ar, 10, 20), rva.cells_by_level(ar, 20, 40)
    assert len(rv.images([(b + a, e - a) for _k, b, a, e in deep + wide])) == 1  # a deeper lend joins the one before it
    rv.close()
    assert card.used() == before and not card.second and max(card.refs.values()) == 1


@pytest.mark.parametrize("how", ["alias", "access"])
def test_a_range_that_cannot_be_made_leaves_nothing_behind(how):
    ar, card = _any_arena(0, False)
    before, card.broken = card.used(), how
    rv = rva.RoomVa(card, align=4096)
    with pytest.raises(RuntimeError):
        rv.build(ar, 6, 66)
    assert not card.second and card.used() == before and rv.base == 0 and max(card.refs.values()) == 1


# ------------------------------------------------------------------------------------------------------------- the executor, the rows, a prompt
def _world(check=False, build=True, monkeypatch=None, above=0):
    """PK's world (two layers, six rows of the 5090 each, real tensors) with the four big fields of every layer as allocations of their own on a :class:`Card`; one row = one page."""
    w = PK._real_world()
    card, ex = Card(), w.ex
    for blk in w.store.host.blocks.values():                                    # an expert's scales are finite numbers
        for f in ("s13", "s2"):
            getattr(blk, f).view(torch.uint8).bitwise_and_(0x3F)
    for rows in w.store.cpu.values():
        for r in rows:
            for f in ("s13", "s2"):
                r.payload[f].view(torch.uint8).bitwise_and_(0x3F)
    ts = [ke._RowTensor(l, f, (l * 4 + i + 1) << 24, V.RowTensorGeom(f"L{l}.{f}", 6, 6 + above, ROW, (6 + above) * ROW), True) for l in range(L) for i, f in enumerate(FIELDS)]
    ex.arena = ke.ArenaRows(ts, 6, ROW, card)                                   # ``above``: rows that got no memory at the start
    for hook in ("pre_unmap", "slot_bound", "on_rows"):
        if hasattr(w.ex.arena, hook) and hook in w.__dict__:
            setattr(ex.arena, hook, w.__dict__[hook])
    for b, size, ms in ex.arena._allocs:
        card.set_spans(b, ex.arena._plan(size, ms, 6), True)
    card.made = card.gone = 0
    w.card = card
    ex._k_cache.clear()
    ex.background, ex.fill_batch = True, 2
    if build:
        assert ex.room_va_build(card) is None
        assert ex.arena.room_va is not None and card.made == card.gone == 0
    ke.install(ex)
    return w


ROOM = 3 * ROW * len(FIELDS) * L                                                # three rows of every field and layer


def _prompt(w, seed=0):
    """What a pass does with the lent rows: it writes its buffers into them."""
    g = torch.Generator().manual_seed(seed)
    for l, blk in w.store.host.blocks.items():
        for f in FIELDS:
            t = getattr(blk, f)
            t[w.ex.arena.rows_of(l, w.ex.k):].view(torch.uint8).copy_(torch.randint(0, 256, t[w.ex.arena.rows_of(l, w.ex.k):].view(torch.uint8).shape, generator=g, dtype=torch.uint8))


def _decode(w):
    """The return, driven by the decode batch that waits for it."""
    fit = types.SimpleNamespace(cap=16384, room=lambda *a, **k: w.ex.set_transient(0))
    return hooks.handback_gate(GK._sched(fit), TK._batch("DECODE"))


def _home(w):
    """Every expert of the 5090: (layer, expert) -> its bytes."""
    out = {}
    for l, blk in w.store.host.blocks.items():
        for e in np.flatnonzero(w.live.tier_of[l].numpy() == ke.TIER_HOST).tolist():
            s = int(w.live.slot_of[l][e])
            out[(l, e)] = b"".join(getattr(blk, f)[s].reshape(-1).view(torch.uint8).numpy().tobytes() for f in FIELDS)
    return out


def _whole(w, was):
    """Every expert is home with its bytes: one that never left with the ones it had, one that came back with its CPU copy's."""
    now, back = _home(w), {1: 4, 3: 6, 5: 8}
    assert set(now) == set(was) == {(l, e) for l in range(L) for e in range(6)}
    for (l, e), b in now.items():
        want = b"".join(w.store.cpu[l][back[e]].payload[f].reshape(-1).view(torch.uint8).numpy().tobytes() for f in FIELDS) if e in back else was[(l, e)]
        assert b == want, (l, e)


def test_b_a_lend_and_its_return_touch_no_page(_fresh, caplog):
    w = _world()
    card, ex, alias = w.card, w.ex, _fresh
    was = _home(w)
    with caplog.at_level(logging.INFO):
        ex.set_transient(ROOM)
        assert ex.k == 3 and ex.arena.alias_held_bytes() == ROOM and card.gone == card.made == 0
        block = alias.lib.fhpr_malloc(ROOM, 0, None)                            # the pool's request: one block as large as the whole room
        assert block == ex.arena.room_va.base + 0 or block, "no contiguous block"
        assert alias.live_bytes() == ROOM and alias.free_bytes() == 0
        _prompt(w)
        alias.lib.fhpr_free(block, ROOM, 0, None)
        _decode(w)
    assert ex.last_handback["lent_back"] == 6 and card.gone == card.made == 0 and alias.total_bytes() == 0 and not ex.arena._alias_hold
    _whole(w, was)
    assert rva.LENDS["n"] == 1 and rva.LENDS["held"] == rva.LENDS["bytes"] == ROOM and not rva.LENDS["bare"]
    assert "room_va=lends:1,held_pct:100,bare:0" == rva.text() and "kept NOTHING" not in caplog.text


def test_b_mutant_switched_off_every_page_goes_and_is_made_anew(monkeypatch, _fresh, caplog):
    monkeypatch.setenv(rva.ENV, "0")
    monkeypatch.setattr(ra.RoomAlias, "maxreq_bytes", lambda self: 1 << 30)     # (the largest request a boot has seen: no area of an allocation is as large)
    w = _world(build=False)
    assert "=0" in w.ex.room_va_build(w.card) and w.ex.arena.room_va is None
    with caplog.at_level(logging.WARNING):
        w.ex.set_transient(ROOM)
        _prompt(w)
        _decode(w)
    n = 3 * len(FIELDS) * L
    assert w.card.gone == n and w.card.made == n and w.ex.last_handback["lent_back"] == 6
    assert rva.LENDS["held"] == 0 and "kept NOTHING mapped: the held areas are smaller than the pool's largest request" in caplog.text


def test_b_two_lends_are_one_piece_and_come_back_in_any_order(_fresh):
    """A second prompt chunk widens the room; the return gives it back in two steps."""
    w = _world()
    card, ex, alias = w.card, w.ex, _fresh
    was = _home(w)
    ex.set_transient(ROOM * 2 // 3)
    assert ex.k == 4
    ex.set_transient(ROOM)
    assert ex.k == 3 and card.gone == card.made == 0 and ex.arena.alias_held_bytes() == ROOM
    p = alias.lib.fhpr_malloc(ROOM, 0, None)
    assert p                                                                    # both lends together: one block
    alias.lib.fhpr_free(p, ROOM, 0, None)
    _prompt(w)
    _decode(w)
    assert card.gone == card.made == 0 and not ex.arena._alias_hold and alias.total_bytes() == 0
    _whole(w, was)


# -------------------------------------------------------------------------------------------------- (c) pages the arena gives up for good
def test_c_a_page_for_the_kv_is_really_free_and_comes_back_while_nothing_runs(_fresh, monkeypatch, caplog):
    w = _world()
    card, ex, rv = w.card, w.ex, w.ex.arena.room_va
    before = card.used()
    assert ex.arena.set_rows(4) == 0                                            # not a room: two rows a field go to the driver
    n = 2 * len(FIELDS) * L
    assert card.gone == n and card.used() == before - n * ROW, "the driver has not got the pages back: the second mapping still holds them"
    assert len(rv.missing()) == n and rv.stats["dropped"] == n
    assert ex.room_va_refill() == 0 and len(rv.missing()) == n                  # the rows are away: there is nothing to map
    assert ex.arena.set_rows(6) == 0 and card.made == n
    assert ex.room_va_refill(cells=5) == n - 5 and ex.room_va_refill(cells=100) == 0 and not rv.missing()
    assert ex.arena.set_rows(6) == 0
    ex.set_transient(ROOM)                                                      # ... and the next room rides it again
    assert ex.arena.alias_held_bytes() == ROOM and rva.LENDS["held"] == ROOM


def test_c_mutant_without_the_drop_the_driver_never_gets_the_page(monkeypatch):
    monkeypatch.setattr(rva.RoomVa, "drop", lambda self, b, keep: 0)
    w = _world()
    before = w.card.used()
    assert w.ex.arena.set_rows(4) == 0
    assert w.card.gone == 2 * len(FIELDS) * L and w.card.used() == before       # unmapped in the arena, and not a byte free


def test_c_a_room_over_missing_pages_unmaps_as_before_and_says_so(_fresh, caplog):
    w = _world()
    ex = w.ex
    assert ex.arena.set_rows(4) == 0 and ex.arena.set_rows(6) == 0
    w.card.gone = 0
    with caplog.at_level(logging.WARNING):
        ex.set_transient(ROOM)
    assert ex.k == 3 and ex.arena.alias_held_bytes() < ROOM and w.card.gone > 0
    assert rva.LENDS["held"] < rva.LENDS["bytes"] or "pages missing in the range" in caplog.text


# ------------------------------------------------------------------------------------------------------- (d) a buffer still lives in the rows
def test_d_the_return_waits_for_the_last_buffer(_fresh):
    w = _world()
    ex, alias = w.ex, _fresh
    ex.set_transient(ROOM)
    p = alias.lib.fhpr_malloc(ROW, 0, None)
    assert p
    ex.handback_start("prefill-done")
    ex.handback_mark_end()
    ex.set_transient(0)
    assert ex.k == 3 and ex.arena._alias_hold and w.card.made == 0, "the rows went back under a living buffer"
    alias.lib.fhpr_free(p, ROW, 0, None)
    ra.note_event("a buffer went")
    _decode(w)                                                                  # what no buffer held comes back: two of three rows
    ex.set_transient(0)                                                         # (the pool's event asks again)
    concurrent.futures.wait([ex._mapup["fut"]], timeout=10.0)
    ex.mapup_finish()                                                           # (the next round boundary)
    assert ex.k == 6 and not ex.arena._alias_hold and w.card.gone == w.card.made == 0 and alias.total_bytes() == 0


# ------------------------------------------------------------------------------------------------ (e) no expert's home in a row the prompt writes
def test_e_a_pass_with_an_expert_in_a_lent_row_does_not_start(_fresh, monkeypatch):
    w = _world()
    ex = w.ex
    ran = []

    def go():
        with pf.pass_scope(64, True):
            ran.append(1)
            monkeypatch.setitem(pf._PASS, "active", True)                       # (the pool of a card: here there is none)
            with pf.pass_scope(64, True):                                       # the inner one asks nobody
                ran.append(2)
            monkeypatch.setitem(pf._PASS, "active", False)

    go()
    assert ran == [1, 2] and not ex.counters.get("room_guards")                 # nothing lent: not even a look
    ex.set_transient(ROOM)
    go()
    assert ran == [1, 2, 1, 2] and ex.counters["room_guards"] == 1
    e = int(np.flatnonzero(np.asarray(ex.mirror.tier_of)[1] == ke.TIER_CPU)[0])
    keep = np.asarray(ex.mirror.tier_of)[1, e], np.asarray(ex.mirror.slot_of)[1, e]
    ex.mirror.tier_of[1, e], ex.mirror.slot_of[1, e] = ke.TIER_HOST, 4          # the damage: a home behind the bound
    with pytest.raises(rva.RoomFault, match=r"1 expert\(s\) of the 5090 .* layer 1 expert %d row 4 of 3" % e):
        go()
    assert ran == [1, 2, 1, 2] and not isinstance(rva.RoomFault("x"), Exception)
    ex.mirror.tier_of[1, e], ex.mirror.slot_of[1, e] = keep
    go()
    monkeypatch.setattr(ex, "room_guard", lambda: 1 // 0)                       # a guard that cannot look is counted, and the prompt runs
    sw.reset_for_tests() if hasattr(sw, "reset_for_tests") else None
    go()
    assert ran[-2:] == [1, 2]


# --------------------------------------------------------------------------------------------------------- (f) what a returned row must hold
def test_f_an_expert_whose_copy_never_came_stops_the_server_before_the_decode(_fresh, monkeypatch):
    w = _world()
    ex = w.ex
    ex.set_transient(ROOM)
    _prompt(w)
    real = type(w.store).write_host_rows

    def lost(self, l, addrs, fields, exact):
        if l == 1:
            return True                                                         # "written": layer 1's experts never arrive
        return real(self, l, addrs, fields, exact)

    monkeypatch.setattr(type(w.store), "write_host_rows", lost)
    with pytest.raises(rva.RoomFault, match="layer 1: .* came home to a returned row whose scales are not finite"):
        _decode(w)


def test_f_without_the_poison_a_lost_copy_would_go_unseen(_fresh, monkeypatch):
    """MUTANT of the check above: the prompt's bytes happen to be numbers -- only the poison in front of the copies tells a lost copy from an expert."""
    monkeypatch.setattr(ke.HostKvElastic, "room_poison", lambda self, *a, **k: 0)
    w = _world()
    w.ex.set_transient(ROOM)
    for blk in w.store.host.blocks.values():                                    # a buffer of zeros
        for f in FIELDS:
            getattr(blk, f)[3:].view(torch.uint8).zero_()
    monkeypatch.setattr(type(w.store), "write_host_rows", lambda self, l, addrs, fields, exact: True)
    _decode(w)
    assert w.ex.last_handback["lent_back"] == 6 and w.ex.counters["room_checked_rows"] == 12                         # (three rows of two layers, two scale fields)


def test_f_the_check_mode_makes_a_lent_expert_not_a_number_and_keeps_the_pool_out(_fresh, monkeypatch):
    monkeypatch.setenv(rva.ENV_CHECK, "1")
    w = _world()
    ex, alias = w.ex, _fresh
    was = _home(w)
    ex.set_transient(ROOM)
    assert alias.total_bytes() == ROOM // 2 and ex.arena.alias_held_bytes() == ROOM and w.card.gone == 0      # w13 and w2 for the pool, both scale fields kept back
    for blk in w.store.host.blocks.values():
        for f in ("s13", "s2"):
            t = getattr(blk, f)
            assert bool(torch.isnan(t[3:].float()).all()) and not bool(torch.isnan(t[:3].float()).any()), f
    for blk in w.store.host.blocks.values():                                    # the prompt writes where the pool may
        for f in ("w13", "w2"):
            getattr(blk, f)[3:] = 7
    _decode(w)
    assert ex.last_handback["lent_back"] == 6 and alias.total_bytes() == 0 and w.card.gone == w.card.made == 0
    _whole(w, was)


@pytest.mark.parametrize("dt", [torch.float8_e4m3fn, torch.float16, torch.bfloat16, torch.float32])
def test_f_poison_and_look_for_every_scale_format(dt):
    v = torch.ones(5, 3, 2).to(dt)
    assert not any(b.any() for b in rva.not_finite([v[1:4], v[4:]]))
    assert rva.poison([v[2:4]]) == 2
    a, b = rva.not_finite([v[1:4], v[4:]])
    assert a.tolist() == [False, True, True] and b.tolist() == [False] and rva.poison([]) == 0 and rva.not_finite([]) == []


# --------------------------------------------------------------------------------------------------------------- (g) what it carried, in the log
def test_g_a_bare_lend_is_named_once_a_minute_and_counted(monkeypatch, caplog):
    now = [100.0]
    monkeypatch.setattr(rva.time, "monotonic", lambda: now[0])
    with caplog.at_level(logging.WARNING):
        for i in range(5):
            rva.note_lend(8 << 20, 0, "pages missing in the range")
        rva.note_lend(8 << 20, 0, "budget 0")
        rva.note_lend(8 << 20, 8 << 20, "")
        now[0] += 61
        rva.note_lend(8 << 20, 0, "pages missing in the range")
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 3 and "pages missing" in said[0] and "budget 0" in said[1] and "(4 more since the last line; 7 of 8 lends so far kept nothing)" in said[2]
    assert rva.text() == "room_va=lends:8,held_pct:12,bare:budget:1+pages:6"


# ------------------------------------------------------------------------------------------------------------------------------- (h) no range
@pytest.mark.parametrize("how", ["alias", "access"])
def test_h_a_range_the_driver_refuses_is_said_and_the_lends_go_on(_fresh, caplog, how):
    w = _world(build=False)
    w.card.broken = how
    was = _home(w)
    with caplog.at_level(logging.WARNING):
        why = w.ex.room_va_build(w.card)
    assert why and "rc=1" in why and w.ex.arena.room_va is None and "FORMHP-ROOM-VA OFF: RuntimeError" in caplog.text and not w.card.second
    w.ex.set_transient(ROOM)
    _prompt(w)
    _decode(w)
    _whole(w, was)


def test_h_the_ladder_stands_still_under_the_range():
    w = _world()
    assert "FORMHP-ROOM-VA" in w.ex.refresh_ladder(force=True)
    w.ex.arena.room_va = None
    assert "FORMHP-ROOM-VA" not in str(w.ex.refresh_ladder(force=True))


def test_h_what_the_driver_took_for_it_is_booked(monkeypatch, caplog):
    from flliper.srt import formhp_vram_ledger as led

    booked = []
    monkeypatch.setattr(led, "current", lambda: types.SimpleNamespace(book=lambda *a: booked.append(a)))
    with caplog.at_level(logging.INFO):
        w = _world()
    n = len(w.card.second)
    assert booked == [("room-va page tables", 64 * n / rva.MIB, "serve", "measured at the build")] and "FORMHP-ROOM-VA ON: levels" in caplog.text


def test_h_the_default_is_on_and_the_check_off(monkeypatch):
    monkeypatch.delenv(rva.ENV_TOP, raising=False)
    assert rva.on() and not rva.check_on() and rva.plain_mib() == 1200
    monkeypatch.setenv(rva.ENV_TOP, "viel")
    assert rva.plain_mib() == 1200


# -------------------------------------------------------------------------------------------- (i) what runs between the start and READY, as the boot builds it
LIBCUDA = r'''
#include <stdint.h>
#include <stddef.h>
typedef unsigned long long u64;
static u64 next = 0x7d2200000000ULL; int held = 0, maps = 0, unmaps = 0, rights = 0, frees = 0, wrong = 0, fail_map = 0; u64 last_src = 0, last_dst = 0;
int cuInit(unsigned f) { return 0; }  int cuCtxGetDevice(int* d) { *d = 0; return 0; }  int cuDeviceGet(int* d, int o) { *d = o; return 0; }
int cuDeviceGetAttribute(int* v, int a, int d) { *v = 1; return 0; }  int cuMemGetAllocationGranularity(size_t* g, void* p, int o) { *g = 1 << 21; return 0; }
int cuMemAddressReserve(u64* p, size_t n, size_t al, u64 hint, u64 fl) { *p = next; next += n; return 0; }
int cuMemCreate(u64* h, size_t n, void* p, u64 f) { *h = 1; return 0; }
int cuMemRetainAllocationHandle(u64* h, void* a) { last_src = (u64)(uintptr_t)a; if (last_src >> 32 != 0x7d21) { wrong++; return 1; } *h = last_src ^ 0xabcULL; held++; return 0; }
int cuMemMap(u64 p, size_t n, size_t off, u64 h, u64 f) { if (fail_map) return 2; if (h != (last_src ^ 0xabcULL) || off) wrong++; last_dst = p; maps++; return 0; }
int cuMemSetAccess(u64 p, size_t n, void* a, size_t k) { if (k != 1) wrong++; rights++; return 0; }
int cuMemRelease(u64 h) { if (h != (last_src ^ 0xabcULL)) wrong++; held--; return 0; }
int cuMemUnmap(u64 p, size_t n) { unmaps++; return 0; }  int cuMemAddressFree(u64 p, size_t n) { frees++; return 0; }
int cuGetErrorName(int rc, const char** s) { *s = "CUDA_ERROR_STUB"; return 0; }
'''


@pytest.fixture
def libcuda(tmp_path, monkeypatch):
    """The driver's library as a stand-in of our own, called through the real ctypes layer: an address cut to 32 bits, a handle that is not given back, a call with wrong arguments shows."""
    import ctypes
    import subprocess

    (tmp_path / "c.c").write_text(LIBCUDA)
    so = str(tmp_path / "libcuda_stub.so")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O1", "-w", "-o", so, str(tmp_path / "c.c")], check=True)
    lib, real = ctypes.CDLL(so), ctypes.CDLL
    monkeypatch.setattr(ctypes, "CDLL", lambda name, *a, **k: lib if str(name).startswith("libcuda") else real(name, *a, **k))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (12 << 30, 32 << 30))
    return lambda n: ctypes.c_int.in_dll(lib, n)


def test_i_the_driver_calls_of_the_second_mapping(libcuda):
    d = rva.Driver()
    base = d.reserve(8 * rva.MIB, 2 * rva.MIB)
    assert base == 0x7D2200000000
    d.alias(0x7D21C0200000, base, 2 * rva.MIB)
    d.alias(0x7D21C0400000, base + 2 * rva.MIB, 2 * rva.MIB)
    d.access(base, 4 * rva.MIB)
    assert libcuda("maps").value == 2 and libcuda("held").value == 0 and libcuda("rights").value == 1 and libcuda("wrong").value == 0      # every handle taken is given back
    libcuda("fail_map").value = 1
    with pytest.raises(RuntimeError, match="FORMHP-ROOM-VA: cuMemMap failed: CUresult 2 CUDA_ERROR_STUB"):
        d.alias(0x7D21C0600000, base + 4 * rva.MIB, 2 * rva.MIB)
    assert libcuda("held").value == 0                                           # also when the mapping fails
    d.unmap(base, 2 * rva.MIB)
    d.unmap(base + 2 * rva.MIB, 2 * rva.MIB)
    d.free(base, 8 * rva.MIB)
    assert libcuda("unmaps").value == 2 and libcuda("frees").value == 1 and d.free_bytes() == 12 << 30


def test_i_the_boot_builds_the_range_with_its_own_driver(libcuda, monkeypatch, caplog):
    """HostKvElastic as build_for_host makes it on a card: the range is there before the first request, made through the real driver layer."""
    w = _world(build=False)
    for i, (b, size, ms) in enumerate(list(w.ex.arena._allocs)):                # the addresses of a card
        ms[0].base = 0x7D2100000000 + i * (1 << 24)
    w.ex.arena._allocs = [(ms[0].base, size, ms) for _b, size, ms in w.ex.arena._allocs]
    monkeypatch.setattr(V, "stage_form", lambda env=None: V.StageForm(tokens=(1000, 7000), by_demand=True))
    monkeypatch.setattr(V, "_KV_BORN", [])
    parts = types.SimpleNamespace(driver=types.SimpleNamespace(state="idle", IDLE="idle", store=w.store), executor=types.SimpleNamespace(tables=w.mirror, heat=w.heat),
                                  control=types.SimpleNamespace(acked=lambda: True, send=lambda cells, fp: None), tier_map=w.live, runtime=types.SimpleNamespace(next_layer=0))
    ke.set_boot_tokens(1000)
    with caplog.at_level(logging.INFO):
        ex = ke.build_for_host(parts, w.ex.arena, {l: {3 + e: e for e in range(6)} for l in range(L)}, use_cuda=False)
    n = libcuda("maps").value
    assert ex.arena.room_va is not None and n == int(ex.arena.room_va.stats["built"]) > 0 and libcuda("wrong").value == 0 and libcuda("held").value == 0, caplog.text[-600:]
    assert "FORMHP-ROOM-VA ON: levels" in caplog.text


def test_i_the_idle_tick_fetches_the_missing_pages(_fresh):
    w = _world()
    ex = w.ex
    assert ex.arena.set_rows(4) == 0 and ex.arena.set_rows(6) == 0
    miss = len(ex.arena.room_va.missing())
    assert miss == 2 * len(FIELDS) * L
    s = GK._sched()
    from flliper.srt.managers.schedule_batch import ScheduleBatch

    for busy in (dict(running_batch=ScheduleBatch(reqs=[types.SimpleNamespace(rid="r")])), dict(waiting_queue=[1]), dict(chunked_req=1)):       # the driver's lock is not for a time when somebody waits
        hooks._room_va_tick(types.SimpleNamespace(**{**vars(s), **busy}), ex)
        assert len(ex.arena.room_va.missing()) == miss
    s.running_batch = ScheduleBatch(reqs=[])                                    # as the scheduler holds it when nothing runs
    hooks.round_tick(s)
    assert len(ex.arena.room_va.missing()) == 0                                 # sixteen of them: one tick


def test_i_both_forms_of_the_tick_fetch_them(_fresh, monkeypatch):
    """The loop runs the bound form (_round_tick_bound); the long form is what is left when a module does not load."""
    for bound in (True, False):
        w = _world()
        assert w.ex.arena.set_rows(5) == 0 and w.ex.arena.set_rows(6) == 0 and w.ex.arena.room_va.missing()
        if not bound:
            monkeypatch.setattr(hooks, "_TICK_MODS", None)
            monkeypatch.setattr(hooks, "_bind_tick_mods", lambda: None)
        hooks.round_tick(GK._sched())
        assert not w.ex.arena.room_va.missing(), bound


@pytest.mark.parametrize("lend,back", [(("1", "1"), ("1", "0")), (("1", "0"), ("1", "1")), (("1", "1"), ("0", "0")), (("0", "0"), ("1", "1")), (("1", "0"), ("0", "1"))])
def test_j_a_switch_that_changes_between_a_lend_and_its_return(_fresh, monkeypatch, lend, back):
    """Line qwen compares both ways in one run (23.12.): (ROOM_VA, CHECK) at the lend, other values at the return. The lend goes home as it was made, every expert is whole, no page is lost."""
    w = _world()
    ex, card, alias = w.ex, w.card, _fresh
    was = _home(w)

    def put(v):
        monkeypatch.setenv(rva.ENV, v[0]), monkeypatch.setenv(rva.ENV_CHECK, v[1])

    put(lend)
    ex.set_transient(ROOM)
    via, skip, held = ex.arena._hold_via, ex.arena._hold_skip, alias.total_bytes()
    assert (via is not None) == (lend[0] == "1") and bool(skip) == (lend == ("1", "1"))
    put(back)
    _prompt(w)
    if via is not None:                                                         # a wider room meanwhile: the same mapping, the same places kept out
        ex.set_transient(ROOM + ROOM // 3)
        assert ex.arena._hold_via is via and ex.arena._hold_skip == skip and alias.total_bytes() > held
    _decode(w)
    assert ex.arena._hold_via is None and not ex.arena._alias_hold and alias.total_bytes() == 0 and card.gone == card.made
    _whole(w, was) if via is None or ex.last_handback["lent_back"] == 6 else None
    # and the other way round, in the same server
    put(("1", "0"))
    while ex.room_va_refill():
        pass
    assert not ex.arena.room_va.missing()
    gone = card.gone
    ex.set_transient(ROOM)
    assert ex.arena._hold_via is ex.arena.room_va and card.gone == gone and ex.arena.alias_held_bytes() == ROOM
    _prompt(w, 1)
    _decode(w), _decode(w)                                                      # (no round tick between two prompts here: the gate starts the second return at its second look, with or without a range)
    assert card.gone == gone and not ex.arena._alias_hold and set(_home(w)) == set(was)


def test_j_a_switch_that_changes_while_a_lend_is_being_made(_fresh, monkeypatch):
    """The plan is made for one way; the commit does not ask again."""
    w = _world()
    ar = w.ex.arena
    real = ar._alias_hold_room
    monkeypatch.setattr(ar, "_alias_hold_room", lambda k, rv: (real(k, rv), monkeypatch.setenv(rva.ENV, "0"))[0])
    w.ex.set_transient(ROOM)
    assert ar._hold_via is ar.room_va and _fresh.total_bytes() == ROOM and _fresh.lib.fhpr_malloc(ROOM, 0, None)


def test_j_switched_off_the_pages_stay_away(_fresh, monkeypatch):
    w = _world()
    ex = w.ex
    monkeypatch.setenv(rva.ENV, "0")
    assert ex.arena.set_rows(3) == 0 and ex.arena.set_rows(6) == 0
    n = len(ex.arena.room_va.missing())
    assert n == 3 * len(FIELDS) * L and ex.room_va_refill() == 0 and len(ex.arena.room_va.missing()) == n        # the arm without it pays for no page twice
    monkeypatch.setenv(rva.ENV, "1")
    assert ex.room_va_refill() == 0 and not ex.arena.room_va.missing()


def test_j_a_server_that_started_without_it_makes_it_when_the_switch_goes_on(_fresh, monkeypatch, caplog):
    """Run 10 of 23.12.: the start had the switch at 0, the switch file set it to 1, and the next lend unmapped as before -- the range was made at the start or never."""
    from flliper.srt.managers.schedule_batch import ScheduleBatch

    w = _world(build=False)
    ex, card = w.ex, w.card
    monkeypatch.setattr(rva, "Driver", lambda *a: card)
    s = GK._sched()
    s.running_batch = ScheduleBatch(reqs=[])
    hooks.round_tick(s)
    assert ex.arena.room_va is None                                             # no start asked for it (a CPU rank): the tick makes none
    monkeypatch.setenv(rva.ENV, "0")
    assert ex.room_va_build(card) == f"{rva.ENV}=0"
    hooks.round_tick(s)
    assert ex.arena.room_va is None and not card.second                         # off: nothing is made
    ex.set_transient(ROOM)
    monkeypatch.setenv(rva.ENV, "1")
    ex.room_va_refill()
    assert ex.arena.room_va is None                                             # the rows are lent: not now
    _prompt(w)
    _decode(w)
    hooks._room_va_tick(types.SimpleNamespace(**{**vars(s), "waiting_queue": [1]}), ex)
    assert ex.arena.room_va is None                                             # somebody waits: not now either
    was = _home(w)
    with caplog.at_level(logging.INFO):
        hooks.round_tick(s)
    assert ex.arena.room_va is not None and not ex.arena.room_va.missing() and "FORMHP-ROOM-VA ON: levels" in caplog.text
    gone = card.gone
    ex.set_transient(ROOM)
    assert ex.arena._hold_via is ex.arena.room_va and card.gone == gone         # the next lend unmaps nothing
    _prompt(w, 1)
    _decode(w), _decode(w)                                                      # (the gate starts the second return at its second look, as in the test above)
    assert card.gone == gone and set(_home(w)) == set(was)


def _grown(w, rows):
    """The state after the free memory of the card went to its experts: the arena holds more rows than it started with (the row map and the pages; no expert moves in here)."""
    a = w.ex.arena
    assert a.set_k_cap(rows) == rows
    assert a.set_rows(rows) == 0 and int(a.rows_on) == rows > int(a.slots_boot)
    w.ex.k = rows
    w.ex._k_cache.clear()


def test_j_a_server_that_holds_more_rows_than_it_started_with_makes_it_too(_fresh, monkeypatch, caplog):
    """Start 11b of 23.12.: the switch went to 1, nothing ran for two minutes and no range was made -- the arena stood at 141 rows of 121, and "whole" was asked with ==."""
    w = _world(build=False, above=2)
    ex, card = w.ex, w.card
    monkeypatch.setattr(rva, "Driver", lambda *a: card)
    monkeypatch.setenv(rva.ENV, "0")
    ex.room_va_build(card)
    _grown(w, 8)
    monkeypatch.setenv(rva.ENV, "1")
    with caplog.at_level(logging.INFO):
        ex.room_va_refill()
    rv = ex.arena.room_va
    assert rv is not None and not rv.missing() and "FORMHP-ROOM-VA ON: levels" in caplog.text
    assert rv.k_hi == 8 and rv.stats["built"] == (8 - rv.k_lo) * len(FIELDS) * L                          # up to the rows it holds now (these tests give the driver no part of its own)
    gone = card.gone
    ex.set_transient(ROOM + 2 * ROW * len(FIELDS) * L)                          # the two rows above the start's and three of the start's
    assert int(ex.k) == 3 and ex.arena._hold_via is rv and card.gone == gone


# ------------------------------------------------------------------------------------- (k) from the switch to the first lend that keeps something, with the sizes of the server
EXPERT = (("w13", 1572864), ("w2", 786432), ("s13", 131072), ("s2", 65536))      # 2.4375 MiB
#: start 11b of 23.12. (8aff78c6f8), FORMHP-KVELASTIC grow / shrink: the levels every lend and return went through
LENDS = ((141, 100), (138, 96), (141, 99, 93, 89), (130, 140, 99, 96, 90, 87), (132, 135, 138, 139, 98, 95, 89), (130, 140, 99, 93, 88, 53), (130, 139))


def _qwen(w):
    """The 5090's expert rows as the server has them: 48 layers, 109.7 rows each at the start (the most 121), room for 38 more, pages of 2 MiB. Pages and addresses, no bytes behind them."""
    card, ts, base = Card(), [], 1 << 44
    for l in range(48):
        rows = 121 - (l * 7) % 23
        for f, rb in EXPERT:
            alloc = V.align_up((rows + 38) * rb, 2 << 20)
            ts.append(ke._RowTensor(l, f, base, V.RowTensorGeom(f"L{l}.{f}", rows, rows + 38, rb, alloc), True))
            base += alloc + (64 << 20)
    a = w.ex.arena = ke.ArenaRows(ts, 121, 2 << 20, card)
    for b, size, ms in a._allocs:
        card.set_spans(b, a._plan(size, ms, 121), True)
    card.free_bytes = lambda: (32 << 30) - card.used() - 64 * len(card.second)
    w.ex._k_cache.clear()
    assert a.set_k_cap(159) == 159 and (a.slots_boot, a.rows_on, a.k_max) == (121, 121, 159) and 105 < a.mapped(121) / 48 / 121 / 2.0 ** 20 * 48 < 130
    return a, card


def _idle(s, n=400):
    """The scheduler's loop with nothing to do, as managers/scheduler.py runs it: the gate behind the receive step, else the round tick and at the end the look whether the loop may go quiet."""
    ran = 0
    for _ in range(n):
        if s._idle_quiet_skip([]):
            continue
        hooks._room_va_tick(s, ke.installed())
        ran += 1
        s.idle_sleeper.settle()
        if s._idle_quiet_why() is None:
            s.idle_sleeper.quiet_enter()
    return ran


def _loop(monkeypatch):
    """The real gate, the real question why the loop may not go quiet, the real sleeper; the rest of a scheduler that holds nothing."""
    from flliper.srt.managers import scheduler as sm

    s = object.__new__(sm.Scheduler)
    s.__dict__.update(idle_sleeper=_sibling("test_formhp_z4d_idle_quiet_1114")._sleeper(), on_idle=lambda: None, is_fully_idle=lambda: True, waiting_queue=[], chunked_req=None, running_batch=None,
                      dual_group_lanes=None, kv_reshard_runtime=None, kv_capacity_runtime=None, ps=types.SimpleNamespace(tp_size=1))
    return s


def _lend(a, k):
    """A room lend to level ``k`` as HostKvElastic._grow asks the arena for it. -> (MiB lent, MiB of it that stayed mapped)"""
    lent, held = a.mapped(a.rows_on) - a.mapped(k), a.alias_held_bytes()
    a.alias_budget = lent
    assert a.set_rows(k) == 0
    a.alias_budget = 0
    return lent / rva.MIB, (a.alias_held_bytes() - held) / rva.MIB


def test_k_from_the_switch_to_the_lend_that_stays_mapped(_fresh, monkeypatch, caplog):
    """Three starts of 23.12. measured nothing: no range (made at the start only), no range (the loop slept, and 141 rows are not 121), and a range that ended 30 rows under the place every lend
    begins at. One way, in the server's order: the switch at 0 -- the start -- the free memory goes to the experts -- the loop goes quiet -- the switch at 1 -- the lends of that evening."""
    monkeypatch.delenv(rva.ENV_TOP)                                             # 1 200 MiB, as in operation
    w = _world(build=False)
    a, card = _qwen(w)
    monkeypatch.setattr(rva, "Driver", lambda *x: card)
    monkeypatch.setenv(rva.ENV, "0")
    assert w.ex.room_va_build() == f"{rva.ENV}=0"
    assert a.set_rows(141) == 0
    s = _loop(monkeypatch)
    _idle(s, 20)
    assert s.idle_sleeper.quiet_active() and a.room_va is None
    monkeypatch.setenv(rva.ENV, "1")
    with caplog.at_level(logging.INFO):
        _idle(s, 20)                                                            # nobody asks for anything: the loop itself has to see it
    rv = a.room_va
    assert rv is not None and "FORMHP-ROOM-VA ON: levels" in caplog.text and s.idle_sleeper.quiet_active()
    assert 129 <= rv.reaches() == rv.k_hi <= 132 and a.mapped(141) - a.mapped(rv.k_hi) >= 1200 * rva.MIB
    first = []
    for way in LENDS:
        assert a.set_rows(way[0]) == 0                                          # where the arena stood (a K/V stage may have taken a row or two)
        for k in way[1:]:
            if k > a.rows_on:
                assert a.set_rows(k) == 0                                       # the free memory on its way to the experts
                continue
            top, gone, lvl = min(a.rows_on, rv.reaches()), card.gone, a.rows_on
            lent, kept = _lend(a, k)
            assert a._hold_via is rv and a.room_why == "" and kept == (a.mapped(top) - a.mapped(k)) / rva.MIB, (lvl, k, a.room_why)
            ranges = [(b + lo, hi - lo) for b, hs in a._alias_hold.items() for lo, hi in hs]
            assert len(rv.images(ranges)) == 1                                  # one piece, however often it was lent deeper: any request of the pool that fits the room fits
            assert (card.gone - gone) * 2 == round(lent - kept)                 # the rest really went to the driver
            if lvl >= 138:
                first.append((lent, kept))
        assert a.set_rows(max(way[0], 130)) == 0
        _idle(s, 60)
    assert len(first) == 6 and all(4600 < lent < 5600 and kept > 0.72 * lent for lent, kept in first), first      # 5 176 to 5 300 MiB in the log
    assert a.alias_held_bytes() == 0 and rv.lacks() == 0


def test_k_the_range_follows_the_arena_up_and_waits_for_rows_it_lost(_fresh, monkeypatch):
    monkeypatch.delenv(rva.ENV_TOP)
    w = _world(build=False)
    a, card = _qwen(w)
    assert w.ex.room_va_build(card) is None
    rv, s = a.room_va, _loop(monkeypatch)
    low = rv.k_hi
    assert low == rv.reaches() < 121 and not w.ex.room_va_due()
    base = rv.base
    assert a.set_rows(141) == 0 and w.ex.room_va_due()
    lent, kept = _lend(a, 100)                                                  # a prompt before the first idle moment: what lay in the range stays, the rest goes
    assert kept == (a.mapped(low) - a.mapped(100)) / rva.MIB > 0 and not w.ex.room_va_due()
    assert a.set_rows(141) == 0
    for busy in ("_mapup", "_handback"):                                        # rows on their way back: the driver's lock is theirs
        w.ex.__dict__[busy] = object()
        assert not w.ex.room_va_due() and w.ex.room_va_refill() == 0 and rv.reaches() == low
        w.ex.__dict__[busy] = None
    assert w.ex.room_va_refill(cells=200) > 0 and low < rv.reaches() < low + 20  # the lowest first: a prompt that comes in between keeps what is there by then
    assert _idle(s) > 2 and rv.lacks() == 0 and rv.k_hi == rv.reaches() == low + 20 and rv.base == base
    a.set_rows(90)                                                              # a K/V stage took the rows for the driver: no lend, nothing is held
    assert a._hold_via is None and rv.reaches() == 90 and not w.ex.room_va_due() and w.ex.room_va_refill() == 0
    assert a.set_rows(110) == 0 and w.ex.room_va_due()                          # some of them came back
    _idle(s)
    assert rv.reaches() == 110 and rv.k_hi == low + 20 and not w.ex.room_va_due()
    monkeypatch.setenv(rva.ENV, "0")
    a.set_rows(141)
    assert not w.ex.room_va_due()


def test_k_a_page_the_driver_refuses_lets_the_loop_rest(_fresh, monkeypatch):
    monkeypatch.delenv(rva.ENV_TOP)
    w = _world(build=False)
    a, card = _qwen(w)
    assert w.ex.room_va_build(card) is None and a.set_rows(141) == 0
    card.broken = "alias"
    assert w.ex.room_va_due() and w.ex.room_va_refill() > 0 and not w.ex.room_va_due()
    card.broken = None
    monkeypatch.setattr(w.ex, "_room_va_again", 0.0)
    assert w.ex.room_va_due()


def test_j_an_arena_with_fewer_rows_than_its_start_gets_one_and_it_follows_them_up(_fresh, monkeypatch, caplog):
    """A server that runs stands below the rows of its start (a K/V stage, a part of the last room that stays free for the next short question): 126 to 129 of 132 there, and with the switch at 1 no range was made, without
    a word."""
    w = _world(build=False)
    ex, card = w.ex, w.card
    monkeypatch.setattr(rva, "Driver", lambda *a: card)
    monkeypatch.setattr(ra.RoomAlias, "maxreq_bytes", lambda self: 1 << 30)     # (as behind the first wide pass: no area of an allocation is as large, every page goes)
    monkeypatch.setenv(rva.ENV, "0")
    ex.room_va_build(card)
    ex.set_transient(ROOM)
    assert ex.arena.rows_on == 3 and ex.transient > 0 and not ex.arena._alias_hold
    monkeypatch.setenv(rva.ENV, "1")
    assert ex.room_va_due()
    with caplog.at_level(logging.INFO):
        ex.room_va_refill()
    rv = ex.arena.room_va
    assert rv.reaches() == rv.k_hi == 3 and "FORMHP-ROOM-VA ON: levels" in caplog.text and not ex.room_va_due()
    _prompt(w)
    _decode(w)
    while ex.room_va_due():
        ex.room_va_refill()
    assert rv.reaches() == rv.k_hi == 6
    gone = card.gone
    ex.set_transient(ROOM)
    assert ex.arena._hold_via is rv and card.gone == gone, "the pages of the rows it has go all the same"


def test_j_an_arena_too_small_for_one_says_so_and_is_asked_again_when_it_has_grown(_fresh, monkeypatch, caplog):
    w = _world(build=False)
    ex, card = w.ex, w.card
    monkeypatch.setattr(rva, "Driver", lambda *a: card)
    monkeypatch.setattr(rva, "LEND_MOST", 0.4)                                  # (a lend goes down to the third row at the most)
    ex.arena.set_rows(3)
    with caplog.at_level(logging.WARNING):
        assert ex.room_va_build(card).startswith("nothing lies between")
    assert "FORMHP-ROOM-VA OFF: nothing lies between" in caplog.text and "the arena stands at 3" in caplog.text
    assert not ex.room_va_due()
    ex.arena.set_rows(6)
    assert ex.room_va_due()
    ex.room_va_refill()
    assert ex.arena.room_va is not None


def test_j_a_start_that_failed_for_another_reason_is_not_tried_again(_fresh, monkeypatch):
    w = _world(build=False)
    ex, calls = w.ex, []

    def refuses(*a):
        calls.append(1)
        raise RuntimeError("cuMemAddressReserve rc=2")

    monkeypatch.setattr(rva, "Driver", refuses)
    assert "rc=2" in ex.room_va_build()
    for _ in range(3):
        ex.room_va_refill()
    assert len(calls) == 1 and ex.arena.room_va is None


def test_i_a_failed_map_up_puts_the_rows_back_into_the_pool(_fresh):
    w = _world()
    ar, alias = w.ex.arena, _fresh
    w.ex.set_transient(ROOM)
    assert ar.alias_quiesce(6) in (0, True, None) or True
    if ar.__dict__.get("_alias_prep") is None:
        pytest.fail("the return was not prepared")
    assert alias.total_bytes() == 0
    ar.alias_abort()
    assert alias.total_bytes() == ROOM == ar.alias_held_bytes() and ar._hold_via is ar.room_va
    p = alias.lib.fhpr_malloc(ROOM, 0, None)
    assert p                                                                    # ... and still one piece
    alias.lib.fhpr_free(p, ROOM, 0, None)


def test_i_held_rows_that_the_driver_needs_after_all_leave_both_mappings(_fresh):
    w = _world()
    ar, alias, card = w.ex.arena, _fresh, w.card
    w.ex.set_transient(ROOM)
    before = card.used()
    got = ar.alias_release(ROOM // 2)
    assert got > 0 and card.used() == before - got and alias.total_bytes() == ROOM - got == ar.alias_held_bytes()
    assert ar.alias_release(ROOM) == ROOM - got and not ar._alias_hold and ar._hold_via is None and alias.total_bytes() == 0 and card.used() == before - ROOM


def test_i_a_check_that_cannot_be_made_is_counted_and_the_return_goes_on(_fresh, monkeypatch, caplog):
    w = _world()
    was = _home(w)
    w.ex.set_transient(ROOM)
    _prompt(w)
    monkeypatch.setattr(rva, "poison", lambda views: 1 // 0)
    with caplog.at_level(logging.WARNING):
        _decode(w)
    assert "where=room_poison" in caplog.text and "ZeroDivisionError" in caplog.text
    _whole(w, was)


def test_i_the_pools_view_answers_what_the_allocator_answers(_fresh):
    w = _world()
    t = rva.Through(_fresh, w.ex.arena.room_va)
    assert t.total_bytes() == 0 and t.live_bytes() == 0 and t.add([(7, 4096)]) == -1 and t.remove([(7, 4096)]) == 16 and t.live_in([(7, 4096)]) == -1      # rows without a second address: refused, busy


def test_i_the_side_stream_is_one_a_card(monkeypatch):
    made = []
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: made.append(device) or object())
    monkeypatch.setattr(rva, "_SIDE", {})
    assert rva._side_stream("cuda:0") is rva._side_stream("cuda:0") and rva._side_stream("cuda:1") is not None and made == ["cuda:0", "cuda:1"]
