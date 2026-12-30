# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KV-FEW-PIECES: an order of pages comes off the free list in the fewest pieces (allocator/paged.few_pieces_first).

Ten minutes after a start a prompt's keys and values lay in more than 96 stretches of the host copy in 168 of 301 deep wide passes on the device, in 1 of 64 before; the loads that run ahead of the
attention gave up there.

* the rule, against one written out page by page: right behind the sequence's last page, else the smallest free stretch that holds the order, else the longest first; the same pages, ascending inside a
  stretch;
* nothing asks the card; the list is ordered anew only when somebody changed it or the order is larger; whoever else orders the list keeps it;
* through both ways pages leave the pool, beside the stage's cap (KvRowCap), and in two pools with the same life the same pages;
* the life of a pool of the device's size -- long prompts, their follow-up questions, answers, sessions given up leaf by leaf, the leaves as small as the device's: the pieces it ends in."""
import random

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flliper.srt.managers.kv_backing_relief import KvRowCap
from flliper.srt.mem_cache.allocator import paged as P
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
ENV = "FLLIPER_FORMHP_KV_FEW_PIECES"


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(P, "alloc_extend_kernel", _Kernel())


class _Kernel:
    """The Triton kernel's word on the CPU: page by page off the head of the list it is given."""

    def __getitem__(self, grid):
        def run(prefix, seq, last, free, out, bs, page, refused, count, pages):
            P.alloc_extend_naive(prefix, seq, last, free, out, page, "cpu")

        return run


def _alloc(pages=64, page=4, **kw):
    return PagedTokenToKVPoolAllocator(pages * page, page_size=page, dtype=torch.float16, device="cpu", kvcache=None, need_sort=kw.get("need_sort", False))


def _pieces(pages):
    pages = [int(x) for x in pages]
    return [(a, n) for a, n in _stretches(pages)]


def _stretches(pages):
    out = []
    for p in pages:
        if out and out[-1][0] + out[-1][1] == p:
            out[-1][1] += 1
        else:
            out.append([p, 1])
    return [tuple(x) for x in out]


def _written_out(pages, need, last=None):
    runs = _stretches(sorted(pages))
    on = [(a, n) for a, n in runs if last is not None and a == last + 1]
    need -= sum(n for a, n in on)
    fit = sorted((n, a) for a, n in runs if n >= need and (a, n) not in on)
    rest = sorted((-n, a) for a, n in runs if n < need and (a, n) not in on)
    return [a + i for a, n in on for i in range(n)] + [a + i for n, a in fit for i in range(n)] + [a + i for n, a in rest for i in range(-n)]


# ------------------------------------------------------------------------------------------------------------------------------------------------ the rule
def test_the_rule_by_hand():
    free = torch.tensor([41, 20, 7, 40, 21, 5, 43, 22, 6, 23, 42, 44, 24, 25, 60])                # 5-7, 20-25, 40-44, 60
    first = lambda need, n=None: P.few_pieces_first(free, need, 64)[: n or need].tolist()
    assert first(1) == [60] and first(2) == [5, 6] and first(4) == [40, 41, 42, 43] and first(6) == [20, 21, 22, 23, 24, 25]
    assert first(9) == [20, 21, 22, 23, 24, 25, 40, 41, 42]                                       # nobody holds nine: the longest first
    assert first(3, 15) == [5, 6, 7, 40, 41, 42, 43, 44, 20, 21, 22, 23, 24, 25, 60]
    behind = lambda last, need: P.few_pieces_first(free, need, 64, torch.tensor([last]))[:need].tolist()
    assert behind(4, 5) == [5, 6, 7, 40, 41] and behind(59, 2) == [60, 5]                         # the sequence goes on where it lies; the rest is an order of its own
    assert behind(5, 4) == behind(-1, 4) == [40, 41, 42, 43]                                      # page 6 is free, but its stretch begins in front of it; a sequence without a page
    two = torch.tensor([30, 31, 10, 11])
    assert P.few_pieces_first(two, 2, 64).tolist() == [10, 11, 30, 31]                            # of two alike the lower one


@pytest.mark.parametrize("seed", range(6))
def test_the_rule_against_the_one_written_out(seed):
    rnd = random.Random(seed)
    for _ in range(40):
        n = rnd.choice((3, 17, 64, 300))
        pages = [p for p in range(1, n + 1) if rnd.random() < rnd.choice((0.2, 0.6, 0.95))] or [1]
        need = rnd.randint(1, len(pages) + 2)
        rnd.shuffle(pages)
        last = rnd.choice([None, -1, rnd.randint(1, n), rnd.choice(pages) - 1])
        got = P.few_pieces_first(torch.tensor(pages), need, n, None if last is None else torch.tensor([last]))
        assert got.tolist() == _written_out(pages, need, last)


# ------------------------------------------------------------------------------------------------------------------------------------------------ the pool
def _give(a, pages):
    a.free((torch.tensor(pages)[:, None] * a.page_size + torch.arange(a.page_size)).reshape(-1))


def _take(a, n):
    got = a.alloc(n * a.page_size)
    return got.view(-1, a.page_size)[:, 0].div(a.page_size, rounding_mode="floor").tolist()


def _extend(a, *orders):
    """An order as a prompt pass makes it: (tokens, tokens before them, the row the sequence ends in) a request."""
    before, after = torch.tensor([b for _, b, _ in orders]), torch.tensor([b + n for n, b, _ in orders])
    return a.alloc_extend(before, before, after, after, torch.tensor([x for _, _, x in orders]), sum(n for n, _, _ in orders))


@pytest.mark.parametrize("way", ["alloc", "alloc_extend"])
def test_both_ways_take_the_fewest_pieces(monkeypatch, way):
    def go():
        a = _alloc(64, 4)
        _take(a, 64)
        for part in ([33, 34, 35], [9], [50, 51, 52, 53, 54, 55, 56, 57], [12, 13]):              # given back in this order: 12 and 13 lie in front
            _give(a, part)
        if way == "alloc":
            return _take(a, 8), a.free_pages.tolist()
        out = _extend(a, (8 * 4 - 1, 0, -1))                                                      # the last page is not full
        return sorted(set((out // 4).tolist())), a.free_pages.tolist()

    got, left = go()
    assert got == list(range(50, 58)) and sorted(left) == [9, 12, 13, 33, 34, 35]
    monkeypatch.setenv(ENV, "0")
    got, left = go()
    assert _pieces(sorted(got)) == [(12, 2), (50, 6)] and left[:2] == [56, 57]                     # as it was: off the front of the list


def test_the_passes_of_one_prompt_go_on_in_the_stretch_the_last_one_left(monkeypatch):
    a, orders = _alloc(300, 4), []
    real = P.few_pieces_first
    monkeypatch.setattr(P, "few_pieces_first", lambda pages, need, n, last=None: orders.append(need) or real(pages, need, n, last))
    _take(a, 300)
    _give(a, list(range(100, 200)))
    _give(a, list(range(10, 50)))
    del orders[:]
    taken = _take(a, 30) + _take(a, 5)
    assert taken == list(range(10, 45)) and orders == [30]                                        # the smaller order goes on where the larger one ended
    assert _take(a, 60) == list(range(100, 160)) and orders == [30, 60]                           # a larger one: ordered anew
    _give(a, [240])
    assert _take(a, 3) == [45, 46, 47] and orders == [30, 60, 3]                                  # somebody gave a page back in between
    assert _take(a, 1) == [48] and orders == [30, 60, 3]                                          # one page is one piece wherever it lies


def test_a_sequence_goes_on_right_behind_its_last_page(monkeypatch):
    def pool():
        a = _alloc(64, 4)
        _take(a, 64)
        for part in ([8, 9, 10, 11], [30, 31], [50, 51, 52, 53, 54]):
            _give(a, part)
        return a

    pages = lambda rows: list(dict.fromkeys((rows // 4).tolist()))
    a = pool()
    assert pages(_extend(a, (8, 20, 29 * 4 + 3))) == [30, 31]                                     # it ends with page 29
    assert pages(_extend(a, (10, 22, 49 * 4 + 1))) == [49, 50, 51]                                # it ends inside page 49: two rows there, two pages behind it
    a = pool()
    assert pages(_extend(a, (20, 20, 29 * 4 + 3))) == [30, 31, 8, 9, 10]                          # three pages do not fit there: the smallest stretch that holds three
    a = pool()
    assert pages(_extend(a, (8, 20, 29 * 4 + 3), (8, 20, 7 * 4 + 3))) == [8, 9, 10, 11]           # two sequences in one order: nobody's last page counts, the order lies in one piece
    monkeypatch.setenv(ENV, "0")
    a = pool()
    assert pages(_extend(a, (8, 20, 29 * 4 + 3))) == [50, 51]


def test_nothing_asks_the_card():
    asked = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            name = func.overloadpacket.__name__
            if name in ("_local_scalar_dense", "item", "nonzero", "_unique2", "unique_consecutive", "unique_dim", "masked_select", "equal", "is_nonzero"):
                asked.append(name)
            return func(*args, **(kwargs or {}))

    pages = torch.tensor([9, 3, 4, 20, 21, 22])
    with Watch():
        P.few_pieces_first(pages, 3, 64)
        P.few_pieces_first(pages, 3, 64, torch.tensor([19]))
    assert not asked
    with Watch():
        bool(pages.sum() > 0)
    assert asked                                                                                  # (the watch sees a question)


def test_whoever_else_orders_the_list_keeps_it(monkeypatch):
    a = _alloc(64, 1)
    _take(a, 64)
    for part in ([30, 31, 32, 33], [7]):
        _give(a, part)
    before = a.free_pages.tolist()
    monkeypatch.setattr(P, "few_pieces_first", lambda *x: pytest.fail("ordered over another author"))
    for name, value in (("_owner_bias", (4, 0, 1)), ("_owner_placement", object()), ("_pdflip_low_first_every", 5)):
        monkeypatch.setattr(a, name, value, raising=False)
        a._in_few_pieces(4)
        monkeypatch.setattr(a, name, None if name != "_pdflip_low_first_every" else 0)
    monkeypatch.setenv(ENV, "0")
    a._in_few_pieces(4)
    assert a.free_pages.tolist() == before


def test_beside_the_stages_cap():
    a = _alloc(64, 4)
    cap = KvRowCap(a)
    _take(a, 64)
    for part in ([40, 41, 42, 43, 44, 45], [10, 11, 12], [20, 21], [60]):
        _give(a, part)
    cap.engage(30)                                                                                # what lies above page 30 is held back
    assert sorted(a.free_pages.tolist()) == [10, 11, 12, 20, 21]
    assert _take(a, 4) == [10, 11, 12, 20]
    cap.release()
    assert sorted(a.free_pages.tolist()) == [21, 40, 41, 42, 43, 44, 45, 60] and _take(a, 6) == list(range(40, 46))


# ------------------------------------------------------------------------------------------------------------------------------------------------ a life
def _life(on, monkeypatch, seed=1, pages=32768, prompts=64, sess=4, size=(60_000, 205_000), turns=(0, 12), spare=0):
    """The Qwen's pool (32 768 pages of 64 tokens): prompts in passes of 15 744 rows, the turns behind each (a question of 20 to 640 tokens, an answer in grants of 512), ``sess`` sessions at a time, the
    nodes 10 to 50 pages long (on the device eight leaves went for 225 pages); is there no room, the session nobody used longest goes, leaf by leaf, the deepest first, and ``spare`` pages more than are
    asked for. -> (stretches, pages) of every session at its end."""
    monkeypatch.setenv(ENV, "1" if on else "0")
    rnd, a, out, live = random.Random(seed), _alloc(pages, 64), [], []

    def take(tokens, held):
        n = -(-tokens // 64)
        back = []
        while a.free_pages.numel() + sum(map(len, back)) < (n + spare if a.free_pages.numel() < n else n):
            while live and not live[0]:
                live.pop(0)
            if not live or live[0] is held:
                break
            back.append(live[0].pop())
        for leaf in back:
            _give(a, leaf)
        last = held[-1][-1] * 64 + 63 if held else -1
        got = _extend(a, (n * 64, 64 * sum(map(len, held)), last)).view(-1, 64)[:, 0].div(64, rounding_mode="floor").tolist()
        while got:
            k = min(len(got), rnd.randint(10, 50))
            held.append(got[:k])
            got = got[k:]

    for _ in range(prompts // sess):
        group = [[[], rnd.randint(*size), rnd.randint(*turns)] for _ in range(sess)]
        live.extend(s[0] for s in group)
        while any(s[1] > 0 or s[2] > 0 for s in group):                                           # they take turns, pass by pass
            for s in group:
                if s[1] > 0:
                    take(min(15_744, s[1]), s[0])
                    s[1] -= 15_744
                elif s[2] > 0:
                    s[2] -= 1
                    take(rnd.randint(20, 640), s[0])
                    for _ in range(rnd.randint(1, 4)):
                        take(512, s[0])
                else:
                    continue
                if s[1] <= 0 and s[2] == 0:
                    all_ = [p for leaf in s[0] for p in leaf]
                    out.append((len(_stretches(all_)), len(all_)))
    held = [p for s in live for leaf in s for p in leaf] + a.free_pages.tolist()
    assert sorted(held) == list(range(1, pages + 1)), "every page is in one hand"
    return out


def _last_quarter(life):
    end = life[len(life) * 3 // 4:]
    return 1000 * sum(a for a, _ in end) / sum(b for _, b in end)


@pytest.mark.parametrize("name, kw, less, kept", [
    ("prompts of 204 702 tokens, the measuring row", dict(prompts=48, sess=1, size=(204_702, 204_702), turns=(0, 0)), 0.6, 8),
    ("conversations, four at a time", dict(), 0.75, 30),
    ("one long agent after the other", dict(prompts=60, sess=1, size=(20_000, 60_000), turns=(20, 60)), 0.75, 20),
])
def test_the_life_of_a_pool(monkeypatch, name, kw, less, kept):
    old, new, room = (_last_quarter(_life(on, monkeypatch, spare=spare, **kw)) for on, spare in ((False, 0), (True, 0), (True, 2048)))
    print(f"{name}: pieces a thousand pages in the last quarter: before {old:.0f}, now {new:.0f}, with room made ahead {room:.0f}")
    assert new < less * old and room < kept


def test_two_pools_with_the_same_life_hand_out_the_same_pages(monkeypatch):
    kw = dict(seed=5, pages=8192, prompts=24, size=(20_000, 60_000))
    assert _life(True, monkeypatch, **kw) == _life(True, monkeypatch, **kw)
