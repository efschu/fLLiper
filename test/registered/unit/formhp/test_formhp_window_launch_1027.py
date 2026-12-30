# SPDX-License-Identifier: Apache-2.0
"""formhp-pkgc-1027: the verify round's per-round stream work through the native launcher (formhp_window_launch). CPU only.

The C++ runs in ``sim`` mode (the same call sequence over host memory); the tests hold it to the torch path op for op and
byte for byte: the device round word (+ the dry clear), the replay-done event, the stats snapshot (D2H), the heat zero, the
stats event, and the pre-planned load_batch input copies (with torch's refusals: dtype, shape, overlap, same data)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib

import pytest
import torch

from flliper.srt import formhp_graph_window as gw
from flliper.srt.layers.moe import formhp_window_launch as fwl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")

L, E = 6, 16


@pytest.fixture(autouse=True)
def _heat_zero_contract(monkeypatch):
    """This module pins the launcher against the torch path WITH the heat zero (the contract before formhp-heatcum-1120, still reachable with
    FLLIPER_FORMHP_HEAT_CUM=0); the cumulative counter has its own cases in test_formhp_heatcum_1120."""
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "0")


def _pair(seed: int, heat: bool = True):
    """Two identical (state, stats) pairs with random device words / stats."""
    out = []
    for _ in range(2):
        g = torch.Generator().manual_seed(seed)
        st = gw.GraphState("cpu")
        stats = gw.GraphStats(L, E, st, heat=heat)
        st.d_state.copy_(torch.randint(0, 1 << 40, (gw.ST_WORDS,), generator=g))
        stats.err.copy_(torch.randint(0, 3, (1,), generator=g))
        stats.cold.copy_(torch.randint(0, 9, (L,), generator=g))
        if heat:
            stats.heat.copy_(torch.randint(0, 50, (L, E), generator=g, dtype=torch.int32))
        out.append((st, stats))
    return out


def _launcher(st, stats):
    snaps = [(stats._h_err, stats.err), (stats._h_cold, stats.cold), (stats._h_state, st.d_state)]
    if stats.heat is not None:
        snaps.append((stats._h_heat, stats.heat))
    return fwl.WindowLauncher(st.d_state, snaps, stats.heat, sim=True)


def _same(a, b):
    (sa, ta), (sb, tb) = a, b
    assert torch.equal(sa.d_state, sb.d_state)
    for name in ("err", "cold", "_h_err", "_h_cold", "_h_state"):
        assert torch.equal(getattr(ta, name), getattr(tb, name)), name
    if ta.heat is not None:
        assert torch.equal(ta.heat, tb.heat) and torch.equal(ta._h_heat, tb._h_heat)
    assert sa.dry == sb.dry


@pytest.mark.parametrize("dry", [False, True])
@pytest.mark.parametrize("heat", [False, True])
def test_pre_and_post_equal_the_torch_path(dry, heat):
    ref, cpp = _pair(7, heat=heat)
    for st, _ in (ref, cpp):
        if dry:
            st.arm_dry()
    wl = _launcher(*cpp)
    for rnd in (5, 6, 1 << 33):
        # torch path (before_replay / after_replay of the Python runtime)
        ref[0].clear_dry()
        ref[0].set_round(rnd)
        ref[1].snapshot_async()
        # native path (the same two hooks with the launcher)
        st, stats = cpp
        assert wl.pre(rnd, st.dry)
        st.dry = False
        assert wl.post()
        stats._pending = True
        _same(ref, cpp)
        ra, rb = ref[1].read(), cpp[1].read()
        ha, hb = ra.pop("heat", None), rb.pop("heat", None)
        assert ra == rb
        assert (ha is None and hb is None) or torch.equal(ha, hb)
        # the next round's device stats differ again
        for _, s in (ref, cpp):
            s.cold.add_(1)
            if s.heat is not None:
                s.heat.add_(3)
    assert wl.counts() == (3, 3, 0)
    assert wl.sim_event_counts() == (3, 3)


def test_post_issues_the_torch_order_and_bytes():
    _, (st, stats) = _pair(1)
    wl = _launcher(st, stats)
    assert wl.pre(9, clear_abort=False)
    assert wl.trace() == [("H", 8)]
    assert wl.pre(9, clear_abort=True)
    assert wl.trace() == [("H", 16)]
    assert wl.post()
    assert wl.trace() == [("E", 0), ("D", 8), ("D", 8 * L), ("D", 8 * gw.ST_WORDS), ("D", 4 * L * E), ("Z", 4 * L * E), ("E", 0)]
    assert wl.post(record_replay=False)
    assert wl.trace()[0] == ("D", 8)


def test_round_word_ring_wraps_without_touching_other_words():
    _, (st, stats) = _pair(3)
    words = st.d_state.clone()
    wl = _launcher(st, stats)
    for rnd in range(fwl.RING_SLOTS * 2 + 7):
        assert wl.pre(rnd, clear_abort=False)
        assert int(st.d_state[gw.ST_ROUND]) == rnd
    assert torch.equal(st.d_state[1:], words[1:])  # ABORT and the rest untouched without the dry clear


def _bufs():
    ids = torch.full((32,), -1, dtype=torch.int64)
    pos = torch.full((32,), -1, dtype=torch.int64)
    return ids, pos


def test_copy_inputs_equals_torch_copy():
    _, (st, stats) = _pair(4)
    wl = _launcher(st, stats)
    a_ids, a_pos = _bufs()
    b_ids, b_pos = _bufs()
    src_ids = torch.arange(100, 112, dtype=torch.int64)
    src_pos = torch.arange(7, 19, dtype=torch.int64)
    a_ids[:12].copy_(src_ids)
    a_pos[:12].copy_(src_pos)
    assert wl.copy_inputs(((b_ids, src_ids), (b_pos, src_pos)), 12)
    assert torch.equal(a_ids, b_ids) and torch.equal(a_pos, b_pos)
    assert wl.trace() == [("d", 96), ("d", 96)]
    # torch's same-data early exit: src IS buf[:n] -> no copy issued
    assert wl.copy_inputs(((b_ids, b_ids[:12]),), 12)
    assert wl.trace() == []


@pytest.mark.parametrize("case", ["dtype", "numel", "dim", "stride", "overlap", "not_tensor", "too_many"])
def test_copy_inputs_refuses_what_torch_would_convert_or_broadcast(case):
    _, (st, stats) = _pair(5)
    wl = _launcher(st, stats)
    ids, pos = _bufs()
    src = torch.arange(12, dtype=torch.int64)
    n = 12
    pairs = [(ids, src), (pos, src)]
    if case == "dtype":
        pairs[1] = (pos, src.to(torch.int32))
    elif case == "numel":
        pairs[1] = (pos, src[:1])  # torch would broadcast one element
    elif case == "dim":
        pairs[1] = (torch.zeros((2, 32), dtype=torch.int64), src)
    elif case == "stride":
        pairs[1] = (pos, torch.arange(24, dtype=torch.int64)[::2])
    elif case == "overlap":
        pairs[1] = (pos, pos[2:14])
    elif case == "not_tensor":
        pairs[1] = (pos, None)
    elif case == "too_many":
        pairs = [(ids, src)] * 9
    before = (ids.clone(), pos.clone())
    assert not wl.copy_inputs(pairs, n)
    assert torch.equal(ids, before[0]) and torch.equal(pos, before[1])  # nothing issued: the caller's torch copies run
    assert wl.counts()[2] == 0


def test_switch_off_and_cpu_runtime_take_the_torch_path(monkeypatch):
    monkeypatch.setenv(fwl.ENV, "0")
    assert not fwl.switch_on()
    fake = type("G", (), {})()
    assert fwl.for_runtime(fake) is None
    monkeypatch.setenv(fwl.ENV, "1")
    assert fwl.switch_on()
    # a CPU runtime never builds a launcher (the torch path is the CPU path)
    g = object.__new__(gw.FormhpGraphRuntime)
    g._wl, g._wl_tried, g.state = None, False, gw.GraphState("cpu")
    assert g.window_launcher() is None and g._wl_tried


def test_graph_runtime_hooks_use_the_launcher_and_match_the_torch_hooks():
    """before_replay / after_replay of a runtime with the (sim) launcher leave the same device words and host mirrors as the
    torch hooks; the Python-side bookkeeping (cursor, dry, pending) is the same."""
    from types import SimpleNamespace

    def runtime(with_wl: bool):
        (st, stats), _ = _pair(11)
        stats.err.zero_()  # a nonzero count would (correctly) raise TierMapError in the drain
        st.arm_dry()
        cur = SimpleNamespace(round=4, next_layer=0, expect=lambda *a: None)
        cur.advance_round = lambda: setattr(cur, "round", cur.round + 1)
        rt = SimpleNamespace(_cursor=cur, hostclock=None, after_layer0=None, round_start=None, collector=None, observe=None,
                             exchange=SimpleNamespace(), replay_done_event="unset")
        g = object.__new__(gw.FormhpGraphRuntime)
        g.rt, g.state, g.stats, g.clock, g.window = rt, st, stats, None, SimpleNamespace(zc=None)
        g.rounds_replayed, g.errors, g._door_late_seen = 0, [], 0
        g.check_tier_map_unmoved = lambda: None
        g.check_peers_alive = lambda where: None
        g._wl_tried = True
        g._wl = _launcher(st, stats) if with_wl else None
        return g

    a, b = runtime(False), runtime(True)
    for _ in range(3):
        for g in (a, b):
            g.before_replay()
            g.after_replay()
        _same((a.state, a.stats), (b.state, b.stats))
        assert a.rt._cursor.round == b.rt._cursor.round and a.stats._pending == b.stats._pending
    assert b._wl.counts()[:2] == (3, 3)
    assert b.rt.replay_done_event is None  # sim: no CUDA event (the torch hook sets None off CUDA too)
    assert a.rt.replay_done_event is None


def test_decode_runner_wires_the_input_copies_with_the_torch_fallback():
    src = pathlib.Path(gw.__file__).parent / "model_executor" / "runner" / "decode_cuda_graph_runner.py"
    text = src.read_text()
    i = text.index("_wl = _formhp_input_launcher()")
    tail = text[i:i + 900]
    assert "copy_inputs(" in tail and ".copy_(\n                    forward_batch.input_ids" in tail
    assert "def _formhp_input_launcher():" in text and "_formhp_wf._HOST_RT" in text
