# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_LEND_ZERO_ONCE (CPU only): the page thread waits once a level for the card that zeroes the level's new pages. What the 240 waits held is held by the one: nobody is shown a level before all of its
pages are mapped, may be used and are zero; memory goes back only when the card owes it no zeroing any more; a level that fails half way leaves nothing. Real arena, ledger and lend; the card is the stand-in of
test_formhp_arena_zero_1225: its streams move when somebody waits for them or when it has time."""
from __future__ import annotations

import os
import sys
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_lend_vmm as LV  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_arena_zero_1225 import SLOT, Card, expert  # noqa: E402
from v100lend_fakes import BAD, G, _fake_torch  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

LAYERS, BOOT, MORE = 8, 2, 6
ROW = {"w13": SLOT, "w2": SLOT // 2}                     # (smaller than a page: neighbours share one, a row may bring one, two or none)


class _Card(Card):
    """.. that says when memory goes which it still has to zero, and what the lend shows while it is waited for."""

    def __init__(self):
        super().__init__()
        self.at_wait = lambda: None

    def cuMemUnmap(self, va, n):  # noqa: N802
        for s, line in self.lines.items():
            assert not any(v < va + n and va < v + z for v, _value, z in line), f"the page at {va:#x} goes, stream {s} has not zeroed it yet"
        return super().cuMemUnmap(va, n)

    def cuMemSetAccess(self, *a):  # noqa: N802
        return (BAD,) if self._fails("cuMemSetAccess") else super().cuMemSetAccess(*a)

    def cuStreamSynchronize(self, stream):  # noqa: N802
        self.at_wait()
        if self._fails("cuStreamSynchronize"):
            self.waits += 1
            return (BAD,)
        return super().cuStreamSynchronize(stream)


class _Thread:
    def __init__(self):
        self.jobs = []

    def run(self, job):
        self.jobs.append(job)

    def work(self):
        while self.jobs:
            self.jobs.pop(0)()


@pytest.fixture
def card(monkeypatch):
    c = _Card()
    monkeypatch.setattr(VM, "device_attrs", lambda i: {"vmm": 1, "rdma_vmm": -1})
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.delenv(LV.ZERO_ONCE_ENV, raising=False)
    with mock.patch.multiple(backing, _driver=lambda: c, torch=_fake_torch()):
        yield c


def _lend(card):
    rows = BOOT + MORE
    vf = VM.VmmFields(torch.device("cuda", 0), {f: LAYERS * rows * n for f, n in ROW.items()}, kv=backing, log=lambda s: None)
    off = {f: {l: l * rows * n for l in range(LAYERS)} for f, n in ROW.items()}
    for f, n in ROW.items():
        for l in range(LAYERS):
            vf.claim(f, off[f][l], off[f][l] + BOOT * n)
    a = LV.VmmLendArena(vf, list(range(LAYERS)), {l: BOOT for l in range(LAYERS)}, {l: MORE for l in range(LAYERS)}, ROW, off)
    a._worker = _Thread()
    card.waits = 0
    return vf, a


def _bytes(card, vf, a, k):
    """Every row of level ``k`` (1 = the first lent one): (field, layer, its address, its bytes on the card)."""
    return [(f, l, vf.va(f, a.off[f][l]) + (BOOT + k - 1) * n, card.read(vf.va(f, a.off[f][l]) + (BOOT + k - 1) * n, n)) for f, n in ROW.items() for l in range(LAYERS)]


def _new_pages(vf, a, k):
    """The pages level ``k`` brings as things stand."""
    return len({(f, c) for f, lo, hi in a._spans(BOOT + k - 1, BOOT + k) for c in range(lo // G, -(-hi // G)) if not vf.ledger.ref.get((f, c))})


def _books(vf):
    return dict(vf.ledger.ref), dict(vf.ledger.claimed), vf.committed_bytes()


def test_a_level_is_shown_when_the_card_has_zeroed_all_of_it_and_no_wait_before(card):
    vf, a = _lend(card)
    shown = []
    card.at_wait = lambda: shown.append((a.backed_to - BOOT, a.mapped_rows(0)))
    a.prepare(BOOT + 4)
    a._worker.work()
    assert card.waits == 4 and shown == [(0, BOOT), (1, BOOT), (2, BOOT), (3, BOOT)], "one wait a level; while the card is at a level neither the lend nor the exchange (mapped_rows) knows of it"
    assert a.backed_to == BOOT + 4 and a.mapped_rows(0) == BOOT, "and switched on it is by the round tick alone"
    assert not vf.ledger.owed and all((b == 0).all() for k in range(1, 5) for *_x, b in _bytes(card, vf, a, k))


def test_an_expert_that_moves_in_as_soon_as_a_level_is_shown_stays_whole(card):
    """MUTANT (shown before the wait): the zeroing has its turn behind the expert's copy and takes a part of him away."""
    vf, a = _lend(card)

    class Watched(LV.VmmLendArena):
        def __setattr__(self, name, v):
            super().__setattr__(name, v)
            if name == "backed_to" and v > BOOT:
                for f, l, va, _b in _bytes(card, vf, self, v - BOOT):
                    card.copy(va, expert(10 * l + v, ROW[f]))

    a.__class__ = Watched
    a.prepare(BOOT + 5)
    a._worker.work()
    card.run()                                                              # everything that still waited somewhere has its turn
    for k in range(1, 6):
        assert all((b == 1 + 10 * l + BOOT + k).all() for _f, l, _va, b in _bytes(card, vf, a, k)), k


def test_a_prompt_in_the_middle_of_a_level_gets_memory_back_the_card_owes_nothing(card):
    """The prompt's word comes while the thread is at its second level: the level is brought to its end and waited for, then both go back. (:class:`_Card` sees to the order.)"""
    vf, a = _lend(card)
    before, n = _books(vf), card.creates
    real, middle = card.cuMemMap, _new_pages(vf, a, 1) + 3

    def mapped(*args):
        if card.creates - n == middle:
            a._job["cancel"] = True
        return real(*args)

    card.cuMemMap = mapped
    a.prepare(BOOT + 5)
    a._worker.work()
    assert a._job["cancel"] and a._job["done"].is_set() and a.backed_to == BOOT + 2 and card.waits == 2
    assert a.trim(BOOT) == 2 and _books(vf) == before


@pytest.mark.parametrize("call", ["cuMemCreate", "cuMemMap", "cuMemSetAccess", "cuMemsetD8Async", "cuStreamSynchronize"])
def test_a_level_that_fails_half_way_stays_off_and_leaves_nothing(card, call):
    vf, a = _lend(card)
    z = LR.LendRows(a, pass_post_mib=1024.0)
    a.prepare(BOOT + 1)
    a._worker.work()
    before, pages, n = _books(vf), len(card.handles), _new_pages(vf, a, 2)
    assert n >= 6
    nth = 1 if call == "cuStreamSynchronize" else n // 2 + 1                 # (the wait behind the level, or a call in the middle of it)
    if call == "cuMemCreate":
        card.oom_after_creates = card.creates + nth - 1
    else:
        card.fail_on(call, nth)
    a.prepare(BOOT + 3)
    a._worker.work()
    assert a._job["error"] and a._job["levels"] == 0
    assert a.backed_to == BOOT + 1 and z.claimed_levels() == 1, "off, and the books of the card do not have it"
    assert _books(vf) == before and len(card.handles) == pages, "no count, no page"
    card.oom_after_creates = None
    assert a.prepare(BOOT + 3) == "refused" and a.prepare(BOOT + 3) == "started"
    a._worker.work()
    assert a.backed_to == BOOT + 3 and all((b == 0).all() for k in (2, 3) for *_x, b in _bytes(card, vf, a, k))


def test_a_wait_that_fails_on_the_way_back_too_leaves_the_card_to_the_one_who_unmaps(card):
    """Without the stream's word the memory goes only behind a wait for the whole card, whatever fence the caller has."""
    vf, a = _lend(card)
    led, waited = vf.ledger, []
    vf.claim("w13", a.off["w13"][0], a.off["w13"][0] + (BOOT + 3) * SLOT)
    led.owed, real = True, vf.arena.decommit_span
    card.fail_on("cuStreamSynchronize", 1)
    vf.arena.decommit_span = lambda *args, **kw: (waited.append(kw), real(*args, **kw))[1]
    assert led.release_many([("w13", a.off["w13"][0], a.off["w13"][0] + (BOOT + 3) * SLOT)], fence=mock.Mock()) > 0
    assert waited and all(kw == {} for kw in waited)


@pytest.mark.parametrize("raw, on", [(None, True), ("", True), ("1", True), ("0", False), ("off", False), ("no", False)])
def test_the_switch_changes_the_waits_and_nothing_else(card, monkeypatch, raw, on):
    from flliper.srt import formhp_pf2b_switches as sw

    vf, a = _lend(card)
    if raw is not None:
        monkeypatch.setenv(LV.ZERO_ONCE_ENV, raw)
    assert LV.zero_once_on() is on and LV.ZERO_ONCE_ENV in sw.NAMES
    levels = 0
    for k in range(1, MORE + 1):
        new = _new_pages(vf, a, k)
        levels, waits = levels + (new > 0), card.waits                       # (a level may lie whole in pages its neighbours have brought)
        a.prepare(BOOT + k)
        a._worker.work()
        assert a._job["parts"]["times"] == card.waits - waits
    assert levels >= MORE - 1 and (card.waits == levels if on else card.waits > 3 * levels)
    assert vf.ledger.ref == {(f, c): sum(1 for l in range(LAYERS) for lo, hi in [(a.off[f][l], a.off[f][l] + BOOT * n_)] + [(a.off[f][l] + r * n_, a.off[f][l] + (r + 1) * n_) for r in range(BOOT, BOOT + MORE)]
                                         if lo // G <= c < -(-hi // G)) for f, n_ in ROW.items() for c in range(-(-LAYERS * (BOOT + MORE) * n_ // G))}, "every row of every level is a claim of its own"
    assert all((b == 0).all() for k in range(1, MORE + 1) for *_x, b in _bytes(card, vf, a, k))


@pytest.mark.parametrize("many", [False, True])
def test_a_piece_of_many_pages_that_fails_at_one_of_them_waits_before_the_others_go(card, many):
    """(:class:`_Card` refuses to take a page it has still to zero.)"""
    vf, a = _lend(card)
    before, pages = _books(vf), len(card.handles)
    card.oom_after_creates = card.creates + 2                                # (the first two pages come, the third does not)
    piece = ("w13", a.off["w13"][1] + BOOT * SLOT, a.off["w13"][1] + (BOOT + 5) * SLOT)
    with pytest.raises(VM.ArenaCommitRefused, match="claim w13"):
        vf.claim_many([piece]) if many else vf.claim(*piece)
    assert _books(vf) == before and len(card.handles) == pages and not vf.ledger.owed and card.waits == 1
