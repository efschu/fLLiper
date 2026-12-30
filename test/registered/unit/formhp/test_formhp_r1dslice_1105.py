# SPDX-License-Identifier: Apache-2.0
"""formhp-r1dslice-1105 (FORMHP-R1D-SLICE, order A5): the r1_dedup / chash walk takes a sub-ms share of a pass while a decode batch runs.
CPU only.

230cv: ``FORMHP-CHASH walk=6 released=2139 (1.62 GiB) ... release_ms=95.7`` -- the release of a 256-page unit ~11 ms, one unit per pass
overshot the 5-ms slice in the decode gap. Under KVSTREAM the walk IS needed (it drops the L2 copies of pages the KV-stream host copy
holds: 1.62 GiB of arena demand in 230cv) -- so it stays registered and is sliced finer, not moved to a Python side thread (GIL, a tree
walked while the scheduler mutates it).

Pinned:
  * with a release unit costing 45 us per page (230cv: 95.7 ms / 2139 pages), a decode pass stays <= ~1 ms (slice 0.3 ms + one 16-page unit);
    the old slice / unit (mutant) overshoots it by an order of magnitude;
  * the released pages and counts are the same as with the old units (bit-identical decisions, only the slicing differs);
  * without a running decode the old slice and units; switch 0 = the old slice in every pass;
  * FEATURE-EFFECT r1d-pass (pass_ms_decode) and the ON line; mutant "line missing" -> red.
"""
from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_r1_dedup_effect as r1d  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FULL = int(ComponentType.FULL)
PAGE_COST_S = 45e-6


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    fe.reset_for_tests()
    for k in ("t", "walk", "rel", "gate_t", "said"):
        r1d._STATE.pop(k, None)
    r1d._STATE.update(t=None, walk=None, rel=None, gate_t=None)
    for e in ("FLLIPER_FORMHP_R1_DEDUP_S", "FLLIPER_FORMHP_R1_DEDUP_SLICE_MS", "FLLIPER_FORMHP_R1_DEDUP_SLICE_DECODE_MS"):
        monkeypatch.delenv(e, raising=False)
    yield
    fe.reset_for_tests()


def _node(pages, l1=True, l3=True, children=()):
    cd = [types.SimpleNamespace(value=None, host_value=None) for _ in range(FULL + 2)]
    if l1:
        cd[FULL].value = torch.arange(64 * max(1, len(pages)))
    n = types.SimpleNamespace(component_data=cd, children={i: c for i, c in enumerate(children)})
    n.hash_value = list(pages)
    n.l3_present = l3
    return n


def _tree(n_nodes=40, pages_per=60):
    kids = [_node([f"p{i}_{j}" for j in range(pages_per)], l3=(i % 3 != 0)) for i in range(n_nodes)]
    return _node([], l1=False, children=tuple(kids))


def _lookup(keys):
    return np.arange(len(keys), dtype=np.int64), np.full(len(keys), 2, dtype=np.int8)


class _Hook:
    """chash.Releaser.on_batch shape: releases every eligible page; busy-waits PAGE_COST_S per page (the measured release cost)."""

    def __init__(self):
        self.released = []

    def __call__(self, keys, slots, states, l1, elig, nodes=None):
        end = time.perf_counter() + PAGE_COST_S * len(keys)
        while time.perf_counter() < end:
            pass
        rel = np.asarray(elig, dtype=bool)
        self.released.extend(k for k, r in zip(keys, rel) if r)
        return rel


def _run(root, decoding, decode_ms=None):
    hook = _Hook()
    w = r1d.Walk(root, FULL, lookup=_lookup, hook=hook)
    passes = []
    while True:
        if decoding:
            w.lookup_batch, w.hook_batch = r1d.LOOKUP_BATCH_DECODE, r1d.HOOK_BATCH_DECODE
            sl = r1d.slice_decode_ms() if decode_ms is None else decode_ms
        else:
            w.lookup_batch, w.hook_batch = r1d.LOOKUP_BATCH, r1d.HOOK_BATCH
            sl = r1d.slice_ms()
        t0 = time.perf_counter()
        done = w.step(sl / 1000.0)
        passes.append((time.perf_counter() - t0) * 1e3)
        if done:
            return w, hook, passes


def test_decode_pass_stays_sub_ms_and_decisions_are_identical(capsys):
    root = _tree()
    w_old, h_old, p_old = _run(root, decoding=False)
    w_new, h_new, p_new = _run(root, decoding=True)
    p_new_sorted = sorted(p_new)
    med, p90 = p_new_sorted[len(p_new) // 2], p_new_sorted[int(0.9 * len(p_new))]
    with capsys.disabled():
        print(f"\nA5 r1d pass ms: old max {max(p_old):.2f} ({len(p_old)} passes); decode median {med:.2f} p90 {p90:.2f} max {max(p_new):.2f} "
              f"({len(p_new)} passes)")
    assert sorted(h_new.released) == sorted(h_old.released) and h_new.released
    assert (w_new.l1, w_new.l2, w_new.nodes, w_new.released_pages, w_new.arena_dup_pages, w_new.stems) == \
           (w_old.l1, w_old.l2, w_old.nodes, w_old.released_pages, w_old.arena_dup_pages, w_old.stems)
    assert p90 <= 1.5, p_new
    assert max(p_old) > 5.0     # the old unit: 256 pages x 45 us = 11.5 ms in one pass (the 230cv shape)


def test_mutant_old_slice_in_decode_is_red():
    root = _tree()
    _w, _h, passes = _run(root, decoding=False)        # mutant: the decode passes keep the old slice / unit
    assert max(passes) > 1.5


def _sched(root, decoding):
    arena = types.SimpleNamespace(stats=lambda: {"slots": 16384, "complete": 10})
    hp = types.SimpleNamespace(_page_bytes=786432, _arena_page_tokens=64, arena=arena)
    group = types.SimpleNamespace(anchor_entry=types.SimpleNamespace(host_pool=hp), page_size=64)
    return types.SimpleNamespace(tree_cache=types.SimpleNamespace(root_node=root, cache_controller=types.SimpleNamespace(mem_pool_host=group)),
                                 running_batch=types.SimpleNamespace(reqs=[object()] if decoding else []))


def test_tick_uses_the_decode_units_and_writes_the_fe_line(monkeypatch, caplog):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_R1_DEDUP_S", "60")
    seen = []
    real = r1d.Walk.step

    def step(self, slice_s, clock=time.perf_counter):
        seen.append((self.lookup_batch, self.hook_batch, round(slice_s * 1e3, 3)))
        return real(self, slice_s, clock=clock)
    monkeypatch.setattr(r1d.Walk, "step", step)
    with caplog.at_level("INFO"):
        r1d.tick(_sched(_tree(4, 4), decoding=True), now=100.0)
    assert seen and seen[0] == (r1d.LOOKUP_BATCH_DECODE, r1d.HOOK_BATCH_DECODE, 0.3)
    assert any(r.getMessage().startswith("FORMHP-R1D-SLICE ON") for r in caplog.records)
    t["now"] = 5.0
    lines = [ln for ln in fe.tick() if f"name={r1d.PASS_FE}" in ln]
    assert lines and "metric=pass_ms_decode" in lines[0], lines


def test_no_decode_and_switch_off_keep_the_old_slice(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_R1_DEDUP_S", "60")
    seen = []
    real = r1d.Walk.step
    monkeypatch.setattr(r1d.Walk, "step", lambda self, s, clock=time.perf_counter: seen.append((self.hook_batch, s)) or real(self, s, clock=clock))
    r1d.tick(_sched(_tree(4, 4), decoding=False), now=100.0)
    assert seen[-1] == (r1d.HOOK_BATCH, 0.005)
    r1d._STATE.update(t=None, walk=None)
    monkeypatch.setenv("FLLIPER_FORMHP_R1_DEDUP_SLICE_DECODE_MS", "0")
    r1d.tick(_sched(_tree(4, 4), decoding=True), now=200.0)
    assert seen[-1] == (r1d.HOOK_BATCH, 0.005)


def test_mutant_line_missing_is_red(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_R1_DEDUP_S", "60")
    r1d._STATE["said"] = True                       # mutant: the ON line suppressed
    with caplog.at_level("INFO"):
        r1d.tick(_sched(_tree(4, 4), decoding=True), now=100.0)
    assert not any(r.getMessage().startswith("FORMHP-R1D-SLICE ON") for r in caplog.records)
