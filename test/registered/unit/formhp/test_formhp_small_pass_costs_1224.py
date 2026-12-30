# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100, the short pass itself): what a pass of 200 rows paid for in every layer and did not need (start 15c, 24.12.2026, function by function: 225 to 350 ms).
* the allocator's table read once for several figures instead of flattened for each (``formhp_side_mem.raw_counters``);
* the converted experts' hold in the VRAM ledger is decided again only when its figure is another one: a pool
  that grows by ONE expert in the middle of a pass stands in the book at once, and the book is the same after every layer as with the old booking;
* the rows a window streams come from the CPU split's one read of the card, not from a second one;
* the NaN guard looks at every eighth layer and the last ones of a small pass: a value gone bad anywhere is still seen in that pass;
* the pass profiler finds a function inside a function."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

import test_formhp_rmcp_1104 as R
import test_formhp_scopefree_1111 as S
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pass_profile as PP
from flliper.srt import formhp_pf_layermem as LM
from flliper.srt import formhp_pfpool as PO
from flliper.srt import formhp_side_mem as SM
from flliper.srt import formhp_vram_ledger as VL
from flliper.srt import formhp_worker_forward as WF
from flliper.srt.layers import nan_guard as NG
from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
_env = R._env                                                                      # (its autouse fixture: the pool armed at once)
MIB = 1 << 20


# ---- the allocator's figures ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Card:
    """torch with one card: the raw table and the public readers over the same figures, counted."""

    def __init__(self, reserved=9000, allocated=8000, peak=8700, split=300, raw=True):
        self.n = {"raw": 0, "public": 0}
        v = {"reserved_bytes": {"all": {"current": reserved * MIB}}, "allocated_bytes": {"all": {"current": allocated * MIB, "peak": peak * MIB}}, "inactive_split_bytes": {"all": {"current": split * MIB}}}

        def stats(dev):
            self.n["raw"] += 1
            return v

        def pub(x):
            def f(device=None):
                self.n["public"] += 1
                return x
            return f

        self.cuda = types.SimpleNamespace(current_device=lambda: 0, memory_reserved=pub(reserved * MIB), memory_allocated=pub(allocated * MIB), max_memory_allocated=pub(peak * MIB),
                                          memory_stats=pub({"inactive_split_bytes.all.current": split * MIB}))
        if raw:
            self._C = types.SimpleNamespace(_cuda_memoryStats=stats)


@pytest.mark.parametrize("raw", [True, False])
def test_one_read_of_the_table_for_both_figures_and_the_same_answer(monkeypatch, raw):
    monkeypatch.setattr(CF, "graph_private_free_bytes", lambda: 100 * MIB)
    monkeypatch.setattr(PO, "on", lambda: True)
    monkeypatch.setattr(PO, "kept_free_bytes", lambda: 200 * MIB)
    t = Card(raw=raw)
    assert CF.general_cache_bytes(t) == (1000 - 100 - 200) * MIB                   # (a stand-in without the raw table: the public readers)
    assert t.n == ({"raw": 1, "public": 0} if raw else {"raw": 0, "public": 2})
    t = Card(raw=raw)
    monkeypatch.setattr("flliper.srt.planner.graph_pool_ledger.last_graph_split_free_bytes", lambda: 0)
    assert PO.general_split_free_bytes(t) == PO.general_split_free_bytes(Card(raw=not raw)) and t.n["public"] == (0 if raw else 1)


def test_the_layer_line_reads_both_figures_at_once(monkeypatch):
    t = Card()
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.setattr(SM, "_torch", lambda: t)
    assert LM._two(t.cuda) == (8000 * MIB, 8700 * MIB) and t.n == {"raw": 1, "public": 0}
    assert LM._two(types.SimpleNamespace(memory_allocated=lambda: 5, max_memory_allocated=lambda: 7)) == (5, 7)       # somebody else's card: its own readers


def test_switched_off_it_is_the_public_reader_again(monkeypatch):
    monkeypatch.setattr(SM, "lean_on", lambda: False)
    t = Card()
    assert SM.raw_counters(t) is None and CF.general_cache_bytes(t) >= 0 and t.n["raw"] == 0 and t.n["public"] == 2


# ---- the converted experts' hold ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def book(monkeypatch):
    """The real ledger of a card with room, installed as this process's."""
    monkeypatch.setattr(CF, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(CF, "lend_keep_oom_step_mib", lambda: 0)
    monkeypatch.setattr(CF, "general_cache_bytes", lambda torch, device=None: 0)
    monkeypatch.setattr(CF, "pool_book_bytes", lambda torch, general=None, device=None: 0)
    from flliper.srt import formhp_vram_mapper as vm

    monkeypatch.setattr(vm, "frei", lambda card=0, why="": 4000.0)
    led = S._led()
    asked = led.asked = []
    real = type(led)._scope_avail_mib
    monkeypatch.setattr(type(led), "_scope_avail_mib", lambda self, name: (asked.append(name), real(self, name))[1])
    monkeypatch.setitem(VL._CARD, "ledger", led)
    return led


def _old_book(self):
    """The booking of 6179bc5668 and before: every wave."""
    VL.hold(self._MCP_HOLD, float(self._mcp_held_bytes()) / 2 ** 20)


#: a pass: the CPU rows each layer streams. Layer 3 brings ONE new expert, layers 4 to 6 nothing new, layer 7 two.
PASS = [(0, [0, 1, 2]), (1, [0, 1]), (2, [0, 1, 2]), (0, [0, 1, 2, 3]), (1, [0, 1]), (2, [2, 1, 0]), (0, [3, 1]), (1, [0, 1, 4, 5])]


def _run(led, monkeypatch, old=False):
    with monkeypatch.context() as m:
        if old:
            m.setattr(GpuStreamColdWave, "_mcp_book", _old_book)
        m.setenv(R.ENV, "8")
        st, ex, seen, per = R._mk(), {l: [R._Row(8 * l + i) for i in range(6)] for l in range(3)}, [], []
        for l, ids in PASS:
            n = len(led.asked)
            R._wave(st, l, ex[l], ids)
            seen.append(led.scopes.get(st._MCP_HOLD))
            per.append((led.asked[n:].count(st._MCP_HOLD), st._mcp_held_bytes()))
        return seen, per


def test_the_book_is_the_same_after_every_layer_and_asked_only_when_it_changes(book, monkeypatch):
    seen, per = _run(book, monkeypatch)
    book.scopes.clear()
    was, per_old = _run(book, monkeypatch, old=True)
    assert seen == was and all(s == pytest.approx(h / MIB) for s, (_, h) in zip(seen, per)), (seen, was)               # main's second condition: the sum, layer by layer
    held = [h for _, h in per]
    moved = [i for i in range(len(held)) if held[i] != ([0] + held)[i]]
    assert [i for i, (n, _) in enumerate(per) if n] == moved and 3 in moved and len(moved) < len(PASS)                  # .. decided anew exactly where the figure moved
    assert sum(n for n, _ in per_old) >= len(PASS) > sum(n for n, _ in per)


def test_one_expert_more_in_the_middle_of_a_pass_is_in_the_book_at_once(book, monkeypatch):
    seen, per = _run(book, monkeypatch)
    assert per[3][1] > per[2][1] and seen[3] > seen[2] and seen[3] == pytest.approx(per[3][1] / MIB)                   # main's first condition


def test_mutant_a_caller_that_trusts_its_own_memory_of_the_book(book, monkeypatch):
    """The book asked, not a note of what was booked last: somebody dropped the hold in between."""
    st, ex = R._mk(), [R._Row(i) for i in range(4)]
    R._wave(st, 0, ex, [0, 1])
    R._wave(st, 0, ex, [0, 1])                                                     # (its staging block is there from the second wave on)
    v = book.scopes[st._MCP_HOLD]
    book.hold(st._MCP_HOLD, 0.0)
    R._wave(st, 0, ex, [0, 1])                                                     # the same figure as before
    assert book.scopes.get(st._MCP_HOLD) == v


@pytest.mark.parametrize("how", ["lent", "opportunistic", "reserved", "other figure", "nothing there", "dropped"])
def test_only_a_plain_hold_of_exactly_this_figure_stands(book, how):
    kw = {how: True} if how in ("lent", "opportunistic", "reserved") else {}
    if how != "nothing there":
        book.hold("x", 12.5, **kw)
    if how == "dropped":
        book.hold("x", 0.0)
        assert VL.stands("x", 0.0) and not VL.stands("x", 12.5)
        return
    assert not VL.stands("x", 12.5 if how != "other figure" else 12.500001) and VL.stands("y", 0.0)
    book.hold("x", 12.5)
    assert VL.stands("x", 12.5) and not VL.stands("x", 0.0)


def test_without_a_ledger_nothing_stands(monkeypatch):
    monkeypatch.setitem(VL._CARD, "ledger", None)
    assert VL.stands("x", 0.0) is False and VL.stands("x", 1.0) is False


# ---- the rows of a window -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Policy:
    def __init__(self): self.heard = []
    def observe(self, T, routed, live, layer=-1): self.heard.append((T, routed, live, layer))


def _host(n_rows=24, limit=3):
    """The runtime's own split and the stream's own lookup around a policy that listens. ``limit``: experts with fewer lookups go to the CPU engine."""
    cs = GpuStreamColdWave.__new__(GpuStreamColdWave)
    cs.stats, cs.policy, cs.arenas, cs.live_rows, cs.stream_all_min, cs.cuda, cs.device = {"stream_all": 0}, Policy(), {5: [object()] * n_rows}, None, 4096, False, torch.device("cpu")
    me = types.SimpleNamespace(cold_stream=cs, PF_SPLIT_H_BYTES=1 << 30, _pf_routed_counts=None, idle_window=False)
    me.cpu_split = types.SimpleNamespace(decide=lambda c: ([r for r, n in c.items() if n < limit], [r for r, n in c.items() if n >= limit], 0.1))
    me._split = types.MethodType(WF.FormhpHostRuntime._cpu_split_window, me)
    me._rows = types.MethodType(WF.FormhpHostRuntime._split_rows, me)
    return me


@pytest.mark.parametrize("seed,limit", [(1, 3), (2, 1), (3, 10 ** 6), (4, 3)])
def test_the_splits_rows_are_what_the_stream_finds_on_the_card(seed, limit):
    g, T, k = np.random.default_rng(seed), 200, 8
    slots = torch.from_numpy(np.where(g.random((T, k)) < (0.02 if seed != 4 else 0.0), g.integers(0, 24, (T, k)), -1).astype(np.int16))
    me = _host(limit=limit)
    sl, _w, _cpu = me._split(5, T, torch.zeros(T, 4), slots, torch.ones(T, k))
    first = list(me.cold_stream.policy.heard)
    old = me.cold_stream._rows(sl, 24, T, 5)
    heard = me.cold_stream.policy.heard[len(first):]
    del me.cold_stream.policy.heard[len(first):]
    assert me._rows(5, T) == old and me.cold_stream.policy.heard[len(first):] == heard                                  # the same rows, ascending, and the policy hears the same
    assert me._rows(6, T) is None                                                  # another layer's split says nothing here
    me._pf_routed_counts = None
    assert me._rows(5, T) is None                                                  # no split in this window: the stream finds out by itself


def test_the_window_hands_them_on():
    src = open(WF.__file__, encoding="utf-8").read()
    a = src.index("_cold_rows = host_rows if pc_on else _rl_rows")
    assert "if _cold_rows is None:\n                _cold_rows = self._split_rows(layer, T)" in src[a:a + 300] and "rows=_cold_rows, as_block=as_block" in src[a:]


# ---- the NaN guard ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def guard(monkeypatch):
    NG._reset_for_tests(True)
    looks = []
    real = NG._check
    monkeypatch.setattr(NG, "_check", lambda tag, t, l, fb=None: (looks.append((tag, l)), real(tag, t, l, fb))[1])
    yield looks
    NG._reset_for_tests(False)


def _pass(rows, layers=48, bad_at=None, draft=None):
    """The residual stream of a pass: each layer's input and output looked at; from ``bad_at`` on one row is not finite."""
    h = torch.zeros(rows, 8)
    for l in range(layers):
        if l == bad_at:
            h[rows // 2, 3] = float("nan")
        NG.check("mlp_in", h, l)
        out = h * 0.5                                                              # what is not finite stays so
        NG.check("mlp_out", out, l)
        h = h + out
    if draft is not None:
        NG.check("mlp_out", h[:4], draft)


def test_a_small_pass_is_looked_at_seven_times_and_a_wide_one_everywhere(guard):
    _pass(2000, draft=48)
    assert len(guard) == 97
    guard.clear()
    _pass(200)
    assert [l for _, l in guard] == [7, 15, 23, 31, 39, 46, 47] and {t for t, _ in guard} == {"mlp_out"}               # (48 = the draft's: the last three are 46, 47, 48)


@pytest.mark.parametrize("bad_at", [0, 5, 8, 31, 40, 46, 47])
def test_whatever_goes_bad_in_a_small_pass_is_seen_in_it_and_named_next_time(guard, bad_at):
    _pass(2000, draft=48)
    guard.clear()
    _pass(200, bad_at=bad_at)
    hits = NG.hits()
    assert hits and min(l for (_, l) in ((k if isinstance(k, tuple) else (None, k)) for k in hits)) - bad_at in range(0, NG.SMALL_EVERY), (bad_at, hits)


def test_behind_a_hit_every_layer_is_looked_at_again(guard):
    _pass(2000)
    NG._ASYNC["sync_left"] = NG.SYNC_AFTER_HIT
    guard.clear()
    _pass(200)
    assert len(guard) == 96


def test_the_first_pass_of_a_process_and_the_switch(guard, monkeypatch):
    _pass(200)                                                                     # nobody knows yet which layer is the last one
    assert len({l for _, l in guard}) == 48
    NG._reset_for_tests(True)
    monkeypatch.setenv("FLLIPER_NAN_GUARD_SMALL_ROWS", "0")
    _pass(2000)
    guard.clear()
    _pass(200)
    assert len(guard) == 96


def test_two_small_passes_in_a_row_name_each_its_own_requests(monkeypatch):
    """The flags a card writes and the host reads a round later (test_nan_guard_flag_1105's stand-in for the card): the looks a small pass does without cost neither a hit nor its requests."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layers"))
    import test_nan_guard_flag_1105 as B

    B._setup(monkeypatch, arm_every=64)
    monkeypatch.delenv("FLLIPER_NAN_GUARD_SMALL_ROWS", raising=False)
    got = []
    monkeypatch.setattr(NG, "_record_hit", lambda tag, layer, *a, rids=None, **k: got.append((layer, tuple(rids or ()))))
    looks = []
    real = NG._check
    monkeypatch.setattr(NG, "_check", lambda tag, t, l, fb=None: (looks.append(l), real(tag, t, l, fb))[1])

    def a_pass(n, bad_at=None):
        fb = B._FB(n)
        for l in range(48):
            for tag in ("mlp_in", "mlp_out"):
                NG.check(tag, B._T([1.0, B.NAN if bad_at is not None and l >= bad_at else 1.0]), l, fb)

    a_pass(0)                                                                      # (the first one teaches how many layers there are)
    looks.clear()
    a_pass(1, bad_at=3)
    a_pass(2, bad_at=17)
    a_pass(3)
    assert len(looks) == 3 * 8
    B._finish_reads()
    first = {r: min(l for l, rids in got if rids == (r,)) for r in ("r1", "r2")}
    assert first == {"r1": 7, "r2": 23} and {rids for _, rids in got} == {("r1",), ("r2",)}
    NG._reset_for_tests(False)


# ---- the profiler ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_profiler_finds_a_function_inside_a_function():
    c = PP.find("formhp_worker_forward:FormhpHostRuntime._window_body.host_tier")
    assert c is not None and c.co_name == "host_tier" and PP.find("formhp_worker_forward:FormhpHostRuntime._window_body").co_name == "_window_body"
    assert PP.find("formhp_worker_forward:FormhpHostRuntime._window_body.nobody") is None and PP.find("formhp_worker_forward:_read_to_host").co_name == "_read_to_host"
    assert PP.parse("3:33-2048+formhp_worker_forward:FormhpHostRuntime._window_body.host_tier").more == ("formhp_worker_forward:FormhpHostRuntime._window_body.host_tier",)
