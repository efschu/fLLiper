# SPDX-License-Identifier: Apache-2.0
"""The widest pass the card pays for is searched from where the last search ended: the same answer as halving gives, for a quarter of the prices.

Real are the search, the sizing object with all of its rules around it and the household; the card is a sum, the prices are figures that are counted."""
from __future__ import annotations

import importlib.util
import os
import pathlib
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_pfpool as pool
from flliper.srt import formhp_vram_haus as VH
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location("_soft_line_for_search", pathlib.Path(__file__).with_name("test_formhp_soft_line_1224.py"))
SL = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = SL
_spec.loader.exec_module(SL)

MIB, PAGE = 1 << 20, 64


@pytest.fixture(autouse=True)
def _as_the_operation(monkeypatch):
    for k in (cf.SMALL_PASS_ROOM_ENV, cf.SOFT_LINE_ENV, "FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "FLLIPER_FORMHP_LEND_KEEP_OOM_STEP_MIB"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (("VRAMHAUS", "1"), ("REFILL_HARD_LINE", "1"), ("VRAMLEDGER", "0"), ("CHUNK_WHOLE_REST", "0")):
        monkeypatch.setenv("FLLIPER_FORMHP_" + k, v)
    cf.PASS_LESS.update(n=0, low_mib=None)
    yield
    cf._ACTIVE_FIT[:] = []
    VH.reset_for_tests()


def test_wherever_it_begins_it_ends_at_the_same_place():
    for hi in (1, 2, 3, 7, 40):
        for edge in range(0, hi + 1):
            for lo in (1, 2):
                if lo > hi:
                    continue
                want = edge if edge >= lo else lo - 1
                for near in range(-1, hi + 3):
                    assert cf._widest(lambda m: m <= edge, lo, hi, near) == want, (lo, hi, edge, near)
    assert cf._widest(lambda m: 1 / 0, 5, 4, 3) == 4


def test_beside_the_last_answer_two_prices_are_enough():
    asked = []
    fits = lambda m: asked.append(m) or m <= 200  # noqa: E731
    assert cf._widest(fits, 1, 256, 200) == 200 and len(asked) == 2
    del asked[:]
    assert cf._widest(fits, 1, 256, 201) == 200 and len(asked) == 2
    for near in range(1, 257):
        del asked[:]
        cf._widest(fits, 1, 256, near)
        assert len(asked) <= 14 and len(set(asked)) == len(asked)


@pytest.mark.parametrize("seed", range(6))
def test_the_width_is_the_one_halving_finds(monkeypatch, seed):
    """Prices as the sizing makes them: rising with the rows, behind the range of what was measured cheaper again and rising again."""
    rng = random.Random(seed)
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 1024)
    for _ in range(400):
        cap = rng.choice((4096, 16384, 16384 + 32))
        steps = [rng.uniform(0.0, 40.0) for _ in range(cap // PAGE + 1)]
        top = rng.choice((None, rng.randrange(PAGE, cap + 2 * PAGE)))
        price, at = {}, rng.uniform(0, 500)
        for m in range(1, cap // PAGE + 1):
            if top is not None and m == max(1, top // PAGE) + 1:
                at *= rng.uniform(0.3, 1.0)
            at += steps[m]
            price[m * PAGE] = int(at * MIB)
        avail = int(rng.uniform(900, 1024 + at * 1.2) * MIB)
        kw = dict(need=price.__getitem__, fit=None if top is None else (1.0, 1.0, top), hard_budget=rng.choice((None, avail - 400 * MIB)))
        want = cf.fit_rows(cap, avail, PAGE, None, **kw)
        for near in {want, max(PAGE, want - PAGE), min(cap // PAGE * PAGE, want + PAGE), PAGE, cap, rng.randrange(PAGE, cap)}:
            assert cf.fit_rows(cap, avail, PAGE, None, near=near, **kw) == want, (cap, avail, top, near)


class Counted(SL.World):
    """The harness of the width and room decision (test_formhp_soft_line_1224), the prices counted."""

    def __init__(self, monkeypatch, *a, price_of=lambda r: 300.0 + 0.8 * r, **k):
        self.asked = []
        super().__init__(monkeypatch, *a, price_of=price_of, **k)
        monkeypatch.setattr(cf, "_net_of_pool", lambda v, r, *_a: self.asked.append(int(r)) or int(v))          # (every price goes through it, a remembered one, too)


@pytest.mark.parametrize("rest", [(9000,), (1200,), (60_000,), (5000, 700)])
def test_a_decision_asks_for_few_prices_and_comes_out_the_same(monkeypatch, rest):
    def run(near):
        with monkeypatch.context() as m:
            if not near:
                m.setattr(cf, "_widest", lambda fits, lo, hi, _near: next((x for x in range(hi, lo - 1, -1) if fits(x)), lo - 1))      # every width from the top
            w = Counted(m, 126, 3000.0)
            seen = [w.ask(*rest)[0] for _ in range(3)]
            del w.asked[:]
            w.ask(*rest)
            return seen, len(w.asked), w.ex.loans
    a, n, loans = run(True)
    b, m, loans_b = run(False)
    assert a == b and loans == loans_b
    assert n <= 0.6 * m, (n, m)


def test_a_dropped_pool_is_only_priced_through_when_it_could_buy_a_page_more(monkeypatch):
    w = Counted(monkeypatch, 126, 3000.0)
    f, dropped, asked = w.fit, [], []
    monkeypatch.setattr(pool, "drop_credit_bytes", lambda: 500 * MIB)
    monkeypatch.setattr(pool, "request_drop", lambda want: dropped.append(want))
    price = {"now": lambda r: (300 + 0.5 * r) * MIB}
    monkeypatch.setattr(f, "_need_fn", lambda hull, live=True: lambda r: asked.append(r) or int(price["now"](r)))
    avail = int((300 + 0.5 * 4096 + 1024) * MIB)                                         # 4 096 rows; 500 MiB more buy 5 120
    monkeypatch.setattr(cf, "measured_fixed_ms", lambda: (500.0, "test"))
    monkeypatch.setattr(pool, "drop_cost_ms", lambda: 1.0)
    assert f._drop_option(4096, avail, 0, None, 60_000)[:2] == (5056, 500 * MIB) and dropped == [False, True]          # (1 000 rows, the whole pages of them)
    price["now"] = lambda r: (900 + 0.5 * r) * MIB                                       # a fresh pool's price: 600 MiB dearer
    del asked[:], dropped[:]
    assert f._drop_option(4096, avail, 0, None, 60_000) == (4096, 0, "") and asked == [4160] and dropped == [False]
    hull = (1.0, 1.0, 6400)                                                              # behind what was measured the price falls back: that side is asked, too
    del asked[:]
    assert f._drop_option(4096, avail, 0, hull, 60_000) == (4096, 0, "") and asked == [4160, 6464]
    price["now"] = lambda r: ((900 if r <= 6400 else -1500) + 0.5 * r) * MIB
    assert f._drop_option(4096, avail, 0, hull, 60_000)[0] > 6400


def test_the_room_that_buys_everything_costs_one_price(monkeypatch):
    w = Counted(monkeypatch, 126, 3000.0)
    f = w.fit
    f.decide(1, first_rem=9000)
    asked = []
    monkeypatch.setattr(cf, "effective_need_bytes", lambda r, *a, **k: asked.append(r) or int((300 + 0.5 * r) * MIB))
    monkeypatch.setattr(f, "_soft_line", lambda upto: False)
    f._avail = 1024 * MIB
    assert f._rows_for_extra(int((300 + 0.5 * 8192) * MIB), 8192) == 8192 and asked == [8192]
    del asked[:]
    assert f._rows_for_extra(int((300 + 0.5 * 6000) * MIB), 8192) == 5952
    first = len(asked)
    del asked[:]
    assert f._rows_for_extra(int((300 + 0.5 * 6000) * MIB), 8192) == 5952 and len(asked) == 3 < first
    assert f._rows_for_extra(0, 8192) == 64, "a page, whatever it costs"


def test_each_search_begins_where_the_last_of_its_kind_ended(monkeypatch):
    """With the experts' room and without it are two answers far apart: each is remembered for itself."""
    w = Counted(monkeypatch, 126, 3000.0)
    seen, real = [], cf.fit_rows

    def spy(cap, avail, page, sample, *a, near=None, hard_budget=None, **k):
        got = real(cap, avail, page, sample, *a, near=near, hard_budget=hard_budget, **k)
        if hard_budget is not None:                                                       # (the decision's own search; the others are the pool's and the soft line's)
            seen.append((w.ex.transient > 0, near, got))
        return got

    monkeypatch.setattr(cf, "fit_rows", spy)
    for _ in range(3):
        w.ask(60_000)
    last = {}
    for lent, near, got in seen:
        assert near == last.get(lent), (lent, near, got)
        last[lent] = got
    assert set(last) == {False, True} and last[False] < last[True]


def test_the_soft_lines_searches_and_the_one_without_the_pool_begin_there_too(monkeypatch):
    """Four kinds beside the decision's own: what the hard line leaves room for, what it did by the line of before (for the log), a dropped pool, and what a room buys (above)."""
    w = Counted(monkeypatch, 126, 3000.0)
    f, seen, real = w.fit, [], cf.fit_rows

    def spy(*a, near=None, **k):
        got = real(*a, near=near, **k)
        seen.append((near, got))
        return got

    price = lambda r: int((300 + 0.5 * r) * MIB)  # noqa: E731
    monkeypatch.setattr(cf, "fit_rows", spy)
    monkeypatch.setattr(f, "_need_fn", lambda hull, live=True: price)
    monkeypatch.setattr(f, "_soft_rows", lambda: 16384)
    monkeypatch.setattr(f, "_known_rows", lambda: 8192)
    monkeypatch.setattr(f, "_over_hard", lambda *a, **k: price(4096))
    monkeypatch.setattr(f, "_over_hard_before", lambda *a, **k: price(2048))
    monkeypatch.setattr(f, "_meas_room", 1, raising=False)
    monkeypatch.setattr(cf, "soft_rest_on", lambda: True)
    for again in (False, True):
        assert f._pass_less(1024, 6000, 0, None)[0] == 3008                                # 6 000 rows in two passes instead of six
        assert seen == [(4096 if again else None, 4096), (2048 if again else None, 2048)]
        del seen[:]
    monkeypatch.setattr(pool, "drop_credit_bytes", lambda: 500 * MIB)
    monkeypatch.setattr(pool, "request_drop", lambda want: None)
    monkeypatch.setattr(pool, "drop_cost_ms", lambda: 1.0)
    monkeypatch.setattr(cf, "measured_fixed_ms", lambda: (500.0, "test"))
    for again in (False, True):
        assert f._drop_option(4096, price(4096) + 1024 * MIB, 0, None, 60_000)[0] == 5056
        assert seen == [(5056 if again else None, 5056)]
        del seen[:]
