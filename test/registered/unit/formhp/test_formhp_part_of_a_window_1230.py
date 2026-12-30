"""What is asked with the rows of a PART of a prompt window takes nothing from the window: a range's experts that are fetched after all, a failed partner's share.

A pass of 4 882 rows in two ranges (2 048 and 2 834). In one layer the main card had no expert of host RAM to stream, so its cold stream had no call for the window, and the first one that came for the layer was a range's
expert the choice had left to the processor and the router asked for after all. It was taken for the window's: the copies ahead were cut for the range's rows, the split of the next two layers was made for them, and what the
pass had left to the processor there was forgotten. One row in each of the two came out without one of its experts.

The real cold stream (ring, copies ahead, side calls: test_formhp_wide_after_exchange_1225), the real split with the processor's part a range (test_formhp_light_by_range_1228), every lookup counted."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import collections
import logging
import threading

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_coldh2d_1031 as side
import test_formhp_pfovl_1026 as ovl
import test_formhp_prefill_stream_1026 as p1
import test_formhp_wide_after_exchange_1225 as wide
from test_formhp_light_by_range_1228 import DEEP, ROWS, hybrid
from test_formhp_ranges_keep_their_way_1227 import once, server  # noqa: F401
from test_v100_pass_tally_1225 import counted, lib  # noqa: F401

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfhyb as HY
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _keep(routed, layer, got):
    routed.append((layer, got[0]))
    return got


@pytest.fixture
def world(server, counted):  # noqa: F811
    """``f(bare)`` -> (the server whose main card streams nothing in layer ``bare``, the right answer). In every layer the expert of host RAM the text asks for most often is left out of the stream (``left``: its row): in the
    bare one it is fetched after all, in the others it stays with the processor. ``asked`` = the layers in which anybody asks for it."""

    def make(bare):
        s = server(rows=ROWS)
        routed, route = [], ovl.route
        s.mp.setattr(ovl, "route", lambda toy, layer, h: _keep(routed, int(layer), route(toy, layer, h)))
        want = s.truth(counted)
        s.mp.setattr(ovl, "route", route)
        tm, pc = s.host.tier_map, s.pc
        s.calls, real = [], CS.GpuStreamColdWave.__call__
        s.mp.setattr(CS.GpuStreamColdWave, "__call__", lambda self, layer, h, *a, **k: s.calls.append((int(layer), int(h.shape[0]))) or real(self, layer, h, *a, **k))
        cs = s.host.cold_stream = wide.real_stream(s.rig)
        pc.live_rows, pc.arenas = tm.live_cpu_rows, cs.arenas
        cs.next_rows = lambda layer, T: pc.predict(layer, kit.E, T)
        rows = tm.host_cpu_rows()
        heat, s.left, s.asked = np.full((kit.L, kit.E), 100.0), [], set()
        for layer in range(kit.L):
            often = collections.Counter(int(e) for la, ids in routed if la == layer for e in ids.reshape(-1).tolist())
            e = max((x for x in range(kit.E) if rows[layer][x] >= 0), key=lambda x: (often[x], -x))
            heat[layer, e] = 0.01
            s.left.append(int(rows[layer][e]))
            s.asked |= {layer} if often[e] else set()
        s.hyb = hybrid(s, costs=(1.0, 400.0, 1.0))
        s.hyb.miss_hold_rounds = 0                                     # (an expert 16 rows asked for would stay out of the choice for eight passes, and the second one here had nothing left out)
        s.hyb.heat_fn = lambda: heat
        here, residual, submit = threading.local(), s.host._hyb_residual, HY.submit_cpu

        def of_layer(layer, *a, **k):
            here.layer = int(layer)
            return residual(layer, *a, **k)

        def aside(fn):
            layer = here.layer

            def run():
                here.layer = layer                                     # (the processor's thread has to know whose rows it looks at)
                return fn()

            return submit(run)

        s.mp.setattr(s.host, "_hyb_residual", of_layer)
        s.mp.setattr(HY, "submit_cpu", aside)
        s.hyb.rescue_rows = lambda counts, far=None: (sorted(counts) if here.layer == bare else [], 0.1)
        split = pc._split

        def dealt(layer, *a, **k):
            got = split(layer, *a, **k)
            some, mine = sorted(r for rows_ in got.values() for r in rows_), 0 if layer == bare else 1
            got.update({c: [] for c in got})                           # (the main card streams the first of them, the first partner the others)
            got[PC.CARD_HOST], got[PC.CARD_P1] = some[:mine], some[mine:]
            return got

        pc._split = dealt
        return s, want

    return make


@pytest.mark.parametrize("bare", range(kit.L))
def test_a_range_s_expert_in_a_layer_the_main_card_streams_nothing_in(world, counted, bare):  # noqa: F811
    """RED before, for every layer that has one behind it in which somebody asks for what was left out: the answer is wrong, and the count names the rows."""
    s, want = world(bare)
    if bare not in s.asked:
        pytest.skip("the text asks for no expert of host RAM in this layer")
    m, cs = s.host.a_rows(ROWS), s.host.cold_stream
    for _ in range(2):                                                 # (the second pass begins with what the first one left)
        s.calls.clear(), s.jobs.clear(), s.policy(1, explore=False)    # (a pass may move the threshold at its end)
        got = s.run(DEEP)
        there = [n for layer, n in s.calls if layer == bare]
        assert there and set(there) <= {m, ROWS - m}, f"the layer has no call of the whole window, and one of a range: {s.calls}"
        assert once(counted()) and torch.equal(got, want)
        assert {n for layer, n in s.calls if layer != bare} == {ROWS}, "every other layer's call is the window's"
        assert {layer for layer, _n in s.jobs} == s.asked - {bare}, "the processor has its part of every other layer"
        assert [s.pc.dropped_of(layer, ROWS) for layer in range(kit.L)] == [[r] for r in s.left]
    st = cs.stats
    assert st["side_calls"] > 0 and st["prefetch_dropped"] == 0 and st.get("plans_stale", 0) == 0, "what was brought ahead was brought for the window"
    assert s.hyb.fallbacks == 0 and s.host.cold_stream_fallbacks == 0


def test_the_split_of_a_pass_stands_whoever_asks_with_other_rows(world, counted, caplog):  # noqa: F811
    """RED before: the list was empty behind the question, without a word."""
    s, _want = world(None)
    s.policy(1, explore=False)
    s.run(DEEP)
    assert once(counted())
    pc, m = s.pc, ROWS - s.host.a_rows(ROWS)
    pc.stream_all_min = 1
    left, ahead = [pc.dropped_of(layer, ROWS) for layer in range(kit.L)], [pc.predict(layer, kit.E, ROWS) for layer in range(kit.L)]
    assert all(left)
    for layer in range(kit.L):
        pc.predict(layer, kit.E, m)
    assert [pc.dropped_of(layer, ROWS) for layer in range(kit.L)] == left and [pc.predict(layer, kit.E, ROWS) for layer in range(kit.L)] == ahead
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        assert pc.dropped_of(1, ROWS + 1) == left[1], "what no card has is the processor's"
        assert "was split for" in caplog.text and "with the rows of a part" in caplog.text


@pytest.mark.parametrize("first", [True, False])
def test_what_comes_behind_a_window_without_a_share_is_a_side_call(first):
    """The stream alone: a failed partner's share has the rows from its first missing piece on. ``first``: nothing of the pass has been streamed yet (there is no ring)."""
    arenas, cs = side._cs()
    asked, at = [], 0 if first else 1
    cs.next_rows = lambda layer, T: asked.append(int(T)) or (list(range(p1.E)) if layer != at else [])
    if not first:
        cs(0, *p1.window(40))
    before = {layer: len(v) for layer, v in cs._ahead.items()}
    cs.no_share(at, 12)
    h, slots, w = p1.window(41)
    some = sorted({int(r) for r in slots[4:].reshape(-1) if r >= 0})[:2]
    got = cs(at, h[4:], slots[4:], w[4:], rows=some)
    p1.assert_near(got, p1.dense_reference(arenas[at], h[4:], *PC.restrict_slots(slots[4:], w[4:], some, p1.E)))
    assert cs.stats["side_calls"] == 1 and cs._last_T == 12 and {layer: len(v) for layer, v in cs._ahead.items()} == before
    for layer in range(at + 1, 4):
        h, slots, w = p1.window(41 + layer)
        p1.assert_near(cs(layer, h, slots, w), p1.dense_reference(arenas[layer], h, slots, w))
    assert set(asked) == {12} and cs.stats["side_calls"] == 1 and "round_resets" not in cs.stats
    cs.no_share(0, 12)                                                 # the next pass begins with a layer without a share, and nobody has ended this one
    assert cs._main_layer == 0 and cs._ring is None and not cs._ahead and cs.stats["round_resets"] == 1
