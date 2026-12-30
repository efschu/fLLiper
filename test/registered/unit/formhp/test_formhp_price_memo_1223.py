# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: one width decision works every price out once (formhp_price_memo).

Between two pieces of a prompt the width decision took 24-28 ms of the Qwen's scheduler thread (run 8, 23.12.), the same prices worked out again and again.
  * the decision is the same one: width, room, booking and the line it writes, over random histories of passes, lends, dropped pools and learned points -- with the memo and without;
  * every price inside a decision is the price outside of it, also after the drop it assumes and after a pool that was let go in between;
  * nothing is kept: not behind the decision, not behind one that raised, not on another thread, not from before the pass before was learned from (MUTANT: begun too early);
  * and it saves what it is for: the form of a pass is worked out once a width, no price twice."""
from __future__ import annotations

import os
import random
import re
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_allocstamp_1222 as A  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_price_memo as PM  # noqa: E402
from flliper.srt import formhp_worker_forward as wf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
al, MIB, KEPT = A.al, 1 << 20, A.KEPT
LISTS = ("_RATIO", "_PTS", "_WIDEN", "_WIDEN_PTS", "_WIDEN_WIDE", "_FRESH", "_FRESH_ROWS", "_OUTSIDE")


@pytest.fixture(autouse=True)
def _pool(monkeypatch):
    """The pass pool as the server has it: on, the host's runtime with four sub-chunks of 2048 rows, nothing learned yet; all of it as before afterwards."""
    lists, dicts = {k: list(getattr(pp, k)) for k in LISTS}, {k: dict(getattr(pp, k)) for k in ("_OUT_FORM", "_OUT_FORM_CLEAN", "_KEPT", "_LEND", "_DROP", "_CREDIT_CACHE", "STATS")}
    geo = types.SimpleNamespace(prefill_sub_chunk_rows=2048, buffer_depth=4)
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(wf, "get_formhp_host_runtime", lambda: types.SimpleNamespace(exchange=types.SimpleNamespace(geometry=geo)))
    monkeypatch.setattr(A.pc, "sample", lambda *a, **k: None)
    _clean()
    yield
    for k, v in lists.items():
        getattr(pp, k)[:] = v
    for k, v in dicts.items():
        getattr(pp, k).clear(), getattr(pp, k).update(v)


def _clean():
    for k in LISTS:
        getattr(pp, k)[:] = []
    for d in (pp._OUT_FORM, pp._OUT_FORM_CLEAN, pp._KEPT):
        d.clear()
    pp._LEND["rows_max"], pp._DROP["assume"], pp._DROP["want"] = 0, False, False
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0, split=(), packed=0)


def _learn(r):
    """A pass ran: what the server's own note_* take from it."""
    rows = 64 * r.randrange(8, 256)
    took = int((900 + 0.17 * rows + 300 * r.random()) * MIB)
    what = r.randrange(4)
    if what == 0:
        pp.note_pass(rows, 0, took)
    elif what == 1:
        pp.note_pass(rows, took // 2, took)
    elif what == 2:
        pp.note_widen_peak(rows, took, 300 * MIB), pp.note_fresh(rows, rows, took / MIB)
    else:
        pp._OUTSIDE.append(r.randrange(100, 700) * MIB), pp.note_outside_form(rows, r.randrange(100, 700) * MIB, emptied=r.random() < 0.5)
        del pp._OUTSIDE[:-16]


def life(al, monkeypatch, seed, memo, learn_at="collect"):
    """Decisions of a prompt's pieces, of short turns, beside kept pools that grow, shrink and go. -> what each said, booked and wrote."""
    monkeypatch.setenv(PM.ENV, memo)
    _clean()
    al.__init__()
    al.rng, r = random.Random(seed + 1), random.Random(seed)
    A.sm.LAST.direct = None
    pp._SNAP_MEMO.clear()
    cf.STREAMS.update(t=-1e18, n=0, us_sum=0.0, last=None, prev={}, same=0, idle_due=False, idle_n=0, idle_key=None)
    monkeypatch.setattr(cf, "PASS_LESS", {"n": 0, "low_mib": None})                  # (the soft line's note names the line of before for its first eight, then every 64th)
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    led = A.vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=A.K._booking(reserve=0), key="k", boot="b", mem=A.K.FakeMem(total_mib=32111))
    led.book("plan entries", 26000, "load")
    monkeypatch.setattr(A.vl, "_CARD", dict(A.vl._CARD, ledger=led))
    free = [3000]
    monkeypatch.setattr(A.torch.cuda, "mem_get_info", lambda *_: (free[0] * MIB, 32607 * MIB))
    holds, real_hold = [], A.vl.hold
    monkeypatch.setattr(A.vl, "hold", lambda name, mib, **k: (holds.append((name, round(float(mib), 3))), real_hold(name, mib, **k))[1])
    f = cf.ChunkFit(16384, 64)
    f.sample = (14400, 4567 * MIB)
    real = f._collect

    def collect(torch_mod, ct):
        pp.need_bytes(8192)                                                     # the pass before is judged by its price, then learned from
        got = real(torch_mod, ct)
        if learn_at == "collect":
            for _ in range(r.randrange(4)):
                _learn(r)
        return got

    monkeypatch.setattr(f, "_collect", collect)
    out = []
    for i in range(40):
        if r.random() < 0.3:                                                    # a lend begins or ends
            if pp._KEPT:
                pp._KEPT.clear()
                pp._LEND["rows_max"] = 0
            else:
                for b in [al.malloc(r.choice((7, 20, 60)) * MIB, pool=KEPT) for _ in range(r.randrange(10, 60))]:
                    al.free(b)
                pp._KEPT["pass"], pp._LEND["rows_max"] = A.Pool(al), 64 * r.randrange(16, 256)
        pp.STATS["passes"] = 40 + i
        free[0] = r.randrange(900, 6000)
        pp.set_pass_prefix(r.choice((0, 13952, 55680)))
        w = f.decide(i + 1, first_rem=r.choice((25, 835, 14000, 60000)), more_waiting=r.random() < 0.2)
        out.append((w, f._last[0] if f._last else None, f._avail, tuple(holds), re.sub(r"(pessimistic|measured) n=\d+|(so far) \d+ passes instead of \d+", r"\1\2", str(f._said))))        # (process-wide counters)
        holds.clear()
        f.note_forward(i + 1, w)
    return out


@pytest.mark.parametrize("seed", range(6))
def test_the_decision_is_the_same_one(al, monkeypatch, seed):
    with monkeypatch.context() as m:
        a = life(al, m, seed, "1")
    with monkeypatch.context() as m:
        b = life(al, m, seed, "0")
    assert a == b
    assert len({x[1] for x in a}) > 8                                           # widths of all kinds


def test_mutant_begun_before_the_pass_is_learned_from_is_caught(al, monkeypatch):
    real = cf.ChunkFit.decide.__wrapped__

    @PM.decision
    def early(self, *a, **kw):
        PM.begin()
        monkeypatch.setattr(cf._PM, "begin", lambda: None)
        try:
            return real(self, *a, **kw)
        finally:
            monkeypatch.setattr(cf._PM, "begin", begin)

    begin, bad = PM.begin, 0
    for seed in range(4):
        with monkeypatch.context() as m:
            b = life(al, m, seed, "0")
        with monkeypatch.context() as m:
            m.setattr(cf.ChunkFit, "decide", early)
            bad += life(al, m, seed, "1") != b
    assert bad


def _prices(rows):
    out = [dict(pp.price_parts(rows)), pp.need_bytes(rows), pp.planned_form(rows), pp.kept_credit(rows), pp.outside_bytes(), pp.price_sig(), cf.plan_need_bytes(rows), list(pp._widen_pts()), list(pp._pts())]
    with pp.assume_drop():
        out += [dict(pp.price_parts(rows)), pp.price_sig()]
    return out


@pytest.mark.parametrize("seed", range(4))
def test_a_price_inside_is_the_price_outside(al, seed):
    r = random.Random(seed)
    for _ in range(40):
        _learn(r)
    for b in [al.malloc(20 * MIB, pool=KEPT) for _ in range(30)]:
        al.free(b)
    pp._KEPT["pass"], pp._LEND["rows_max"] = A.Pool(al), 9984
    widths = [64 * r.randrange(1, 257) for _ in range(30)]
    want = {w: _prices(w) for w in widths}
    pool = pp._KEPT.pop("pass")
    gone = {w: _prices(w) for w in widths}
    assert any(want[w] != gone[w] for w in widths)

    @PM.decision
    def ask():
        PM.begin()
        for w in widths * 2:
            assert _prices(w) == gone[w]                                        # no pool stands ...
        pp._KEPT["pass"] = pool
        for w in widths * 2:
            assert _prices(w) == want[w]                                        # ... one is there: its prices, in the same decision
        pp._LEND["rows_max"] = 640
        got = {w: _prices(w) for w in widths}
        return got, dict(PM._HERE.memo)

    got, memo = ask()
    assert memo and got == {w: _prices(w) for w in widths}                       # the lend's widest pass is part of the question
    assert PM._HERE.memo is None


def test_nothing_is_kept(al, monkeypatch):
    _learn(random.Random(0))
    asked = []
    monkeypatch.setattr(pp, "seed_pool_mib_per_row", lambda rows=None: asked.append(1) or 0.7)
    n = lambda: (asked.clear(), pp.price_parts(16000), len(asked))[2]           # noqa: E731
    first = n()
    assert first and n() == first                                               # outside a decision every question is worked out
    PM.begin()
    assert PM._HERE.memo is None and n() == first                               # begun outside of one: nothing begins

    @PM.decision
    def outer(boom=False, inner=False):
        assert PM._HERE.memo is None and n() == first                           # not begun: worked out
        PM.begin()
        assert n() == first and n() == 0                                        # from here once
        seen = []
        t = threading.Thread(target=lambda: seen.append((PM._HERE.memo, n())))
        t.start(), t.join()
        assert seen == [(None, first)]                                          # another thread asks for itself
        if inner:
            outer()
            assert n() == 0                                                     # and this decision goes on with its own
        if boom:
            raise RuntimeError("boom")

    outer(inner=True)
    assert PM._HERE.memo is None and PM._HERE.depth == 0 and n() == first
    with pytest.raises(RuntimeError):
        outer(boom=True)
    assert PM._HERE.memo is None and PM._HERE.depth == 0 and n() == first
    monkeypatch.setenv(PM.ENV, "0")
    asked.clear()

    @PM.decision
    def off():
        PM.begin()
        return n(), n()

    assert off() == (first, first)


def test_a_decision_works_no_price_out_twice(al, monkeypatch):
    forms, parts = [], []
    f0, p0 = pp.planned_form.__wrapped__, pp.price_parts.__wrapped__
    monkeypatch.setattr(pp, "planned_form", PM.once()(_named(lambda rows: (forms.append(rows), f0(rows))[1], "planned_form")))
    monkeypatch.setattr(pp, "price_parts", PM.once(pp._price_moves)(_named(lambda rows: (parts.append((rows, pp._price_moves())), p0(rows))[1], "price_parts")))
    life(al, monkeypatch, 3, "1", learn_at="")
    r, f = random.Random(9), cf.ChunkFit(16384, 64)
    f.sample = (14400, 4567 * MIB)
    for _ in range(40):
        _learn(r)
    for b in [al.malloc(20 * MIB, pool=KEPT) for _ in range(60)]:
        al.free(b)
    pp._KEPT["pass"], pp._LEND["rows_max"] = A.Pool(al), 9984
    monkeypatch.setattr(A.torch.cuda, "mem_get_info", lambda *_: (1500 * MIB, 32607 * MIB))
    counts = {}
    for memo in ("0", "1"):
        monkeypatch.setenv(PM.ENV, memo)
        f._need_key, f._need_memo, f._need_kept = None, {}, {}
        forms.clear(), parts.clear()
        f.decide(100 + int(memo), first_rem=60000)
        counts[memo] = (len(forms), len(parts))
        if memo == "1":
            assert len(forms) - len(set(forms)) <= 1 and len(parts) - len(set(parts)) <= 1 and 64 < f._last[0] < 16384   # (one width: before the card is read and behind it)
    assert counts["0"][0] > 5 * counts["1"][0] and counts["0"][1] > 1.8 * counts["1"][1], counts


def _named(fn, name):
    fn.__qualname__ = name
    fn.__name__ = name
    return fn


def test_the_search_with_the_dropped_pool_leaves_the_other_prices_standing(al, monkeypatch):
    """_drop_option asks under another key and back: both sets of prices stay (before, each change of the key began from nothing)."""
    for _ in range(40):
        _learn(random.Random(4))
    pp._KEPT["pass"], pp._LEND["rows_max"] = A.Pool(al), 9984
    f = cf.ChunkFit(16384, 64)
    f.sample = (14400, 4567 * MIB)
    f._need_fn(None)(8192)
    mine = f._need_memo
    with pp.assume_drop():
        f._need_fn(None)(8192)
        assert f._need_memo is not mine
    f._need_fn(None)
    assert f._need_memo is mine and 8192 in mine
    for i in range(6):                                                          # and old ones go
        pp.set_pass_prefix(64 * i)
        f._need_fn(None)(8192)
    assert len(f._need_kept) == 3 and f._need_memo is not mine
