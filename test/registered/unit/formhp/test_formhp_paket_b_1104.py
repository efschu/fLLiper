# SPDX-License-Identifier: Apache-2.0
"""formhp-paket-b-1104 (rest of plan v7 package B on top of formhp-pbmin-1104): the chunk width against its physics, and what a prefill pass
holds per row, layer by layer.

* B3: FEATURE-EFFECT chunk-width judged the width against a full scan of its own price (``physics_src=full_scan_of_the_same_price_and_budget``,
  always OK). 230bl's narrow phase: 576-1152 rows while CHUNK-FIT showed avail 4.55-4.9 GiB. Now: physics width = (avail - fixed)
  / (persistent 0.03 + measured tensor MiB/row / K), soll = (avail - fixed) / (0.03 + 0.15) of the geometry; width / physics p50 < 0.7 = IMPL_GAP
  with the binding lock named.
* FORMHP-PF-LAYERMEM: the (04.11.) -- the allocator's host counters at
  every MoE window entry: buffers held across layers vs the one-layer physics (0.05-0.15 MiB/row).

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chunkwidth_effect as cw  # noqa: E402
from flliper.srt import formhp_pf_layermem as lm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B3: the width against its physics
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_physics_width_of_4_6_gib_free_is_16k_to_30k_rows():
    phys, soll = cw.physics_rows(4710 * MIB, 256 * MIB, 0.30, 4, 1 << 20)
    assert 16000 <= soll <= 30000 and phys >= soll, (phys, soll)
    assert cw.physics_rows(4710 * MIB, 256 * MIB, 0.30, 4, 16384) == (16384, 16384)


def test_the_chunk_width_line_judges_the_width_against_the_physics():
    fe.reset_for_tests()
    cw.reset_for_tests()
    for _ in range(5):
        cw.note(576, 576, lambda: 576, "widen_floor", "line")
        cw.note_physics(1152, 4710 * MIB, 256 * MIB, 0.30, 4, 16384, work_rows=200000)  # 230bl's narrow phase
    f = fe._FEATURES[cw.NAME]
    v, why, extra = cw._verdict(f, 60.0)
    assert v == "IMPL_GAP" and "binding: widen_floor" in why and "soll_rows_p50=16384" in extra, (v, why, extra)


def test_a_pass_bounded_by_its_work_is_not_judged():
    fe.reset_for_tests()
    cw.note_physics(500, 4710 * MIB, 256 * MIB, 0.30, 4, 16384, work_rows=500)
    f = fe._FEATURES[cw.NAME]
    assert not f.samples.get("width_over_physics") and int(f.counters.get("work_bound", 0)) == 1


def test_a_width_at_its_physics_is_not_a_gap():
    fe.reset_for_tests()
    cw.reset_for_tests()
    for _ in range(5):
        cw.note(16384, 16384, lambda: 16384, "cap", "")
        cw.note_physics(16384, 4710 * MIB, 256 * MIB, 0.30, 4, 16384, work_rows=200000)
    v, why, extra = cw._verdict(fe._FEATURES[cw.NAME], 60.0)
    assert v == "OK", (v, why)


def test_the_chunk_fit_feeds_its_measured_tensors(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    seen = []
    monkeypatch.setattr(cw, "note_physics", lambda *a, **k: seen.append(a))
    f = cf.ChunkFit(16384, 64)
    f._avail = 4710 * MIB
    f.demand_mib_per_row = 0.30
    f.note_width_physics(1152, 200000)
    assert seen and seen[0][0] == 1152 and seen[0][1] == 4710 * MIB and seen[0][3] == 0.30


# ---------------------------------------------------------------------------------------------------------------------------------------------
# FORMHP-PF-LAYERMEM
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Cuda:
    def __init__(self):
        self.a = 27000 * MIB
        self.peak = self.a

    def memory_allocated(self):
        return self.a

    def max_memory_allocated(self):
        return self.peak


def _pass(cu, rows, per_layer_held_mib, transient_mib, rnd, layers=4, t0=0.0):
    out = None
    for layer in range(layers):
        cu.peak = max(cu.peak, cu.a + transient_mib * MIB)
        out = lm.note_layer(cu, rnd, layer, rows, now=t0) or out
        cu.a += per_layer_held_mib * MIB
    return out


def test_a_pass_that_holds_buffers_across_layers_is_named():
    lm.reset_for_tests()
    cu = _Cuda()
    _pass(cu, 6144, 400, 900, rnd=1)               # 400 MiB more alive at every layer
    text = lm.note_layer(cu, 2, 0, 6144, now=100.0)  # the next pass closes it
    assert text is not None and "held_across_layers=1200 MiB" in text and "verdict=held_across_layers" in text, text


def test_a_pass_within_the_physics():
    lm.reset_for_tests()
    cu = _Cuda()
    _pass(cu, 16384, 0, 1600, rnd=1)                # 1600 MiB for 16384 rows = 0.098 MiB/row, nothing held
    text = lm.note_layer(cu, 2, 0, 16384, now=100.0)
    assert "verdict=within_physics" in text and "held_across_layers=0 MiB" in text, text


def test_lines_are_rate_limited_and_the_switch_turns_it_off(monkeypatch):
    lm.reset_for_tests()
    cu = _Cuda()
    _pass(cu, 6144, 0, 900, rnd=1, t0=0.0)
    assert lm.note_layer(cu, 2, 0, 6144, now=0.0) is not None
    _pass(cu, 6144, 0, 900, rnd=2, t0=1.0)
    assert lm.note_layer(cu, 3, 0, 6144, now=1.0) is None  # within LINE_EVERY_S
    monkeypatch.setenv("FLLIPER_FORMHP_PF_LAYERMEM", "0")
    assert lm.note_layer(cu, 4, 0, 6144, now=100.0) is None


def test_a_broken_counter_never_raises():
    lm.reset_for_tests()
    bad = types.SimpleNamespace(memory_allocated=lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert lm.note_layer(bad, 1, 0, 6144) is None


def test_the_worker_reads_it_at_every_prefill_window():
    import inspect

    from flliper.srt import formhp_worker_forward as wf

    src = inspect.getsource(wf)
    assert "_plm.note_layer(torch.cuda, round_no, int(layer), int(T), layers=int(L))" in src


def test_one_reading_a_layer_of_the_table_the_allocator_hands_over(monkeypatch):
    """24.12.2026: ``memory_allocated`` + ``max_memory_allocated`` built the flat table twice a layer, 78 to 98 us each on the rig; the one the allocator hands over has both (formhp_side_mem.raw_counters).
    Asked of the whole line, over a stand-in for the card's torch: one reading a layer, the flat table only where a sampled pass wants its four figures."""
    from flliper.srt import formhp_side_mem  # noqa: F401 -- loaded before torch has a stand-in

    lm.reset_for_tests()
    calls, flat = [], []

    def raw(dev):
        calls.append(dev)
        return {"allocated_bytes": {"all": {"current": (100 + len(calls)) * MIB, "peak": (400 + len(calls)) * MIB}}}

    def one_figure(*_a):
        raise AssertionError("the flat table for one figure")

    def stats():
        flat.append(len(calls))
        i = len(calls)
        return {"active_bytes.all.current": (130 + i) * MIB, "allocated_bytes.all.current": (100 + i) * MIB, "inactive_split_bytes.all.current": 7 * MIB, "reserved_bytes.all.current": 900 * MIB}

    cu, L = types.SimpleNamespace(current_device=lambda: 0, memory_allocated=one_figure, max_memory_allocated=one_figure, memory_stats=stats), 6
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cu, _C=types.SimpleNamespace(_cuda_memoryStats=raw)))
    lines = [x for r in range(9) for la in range(L) if (x := lm.note_layer(cu, r, la, 8192, now=100.0 * r + la, layers=L))]
    assert len(calls) == 9 * L
    assert len(lines) == 8 and all(" held_across_layers=5 MiB " in x and " peak_over_start=305 MiB " in x for x in lines), lines[0]
    sampled = [x for x in lines if "pending_max=" in x]
    assert sampled and " pending_max=30 MiB " in sampled[0] and " inactive_split_max=7 MiB " in sampled[0] and 0 < len(flat) < len(calls) / 2


def test_a_card_that_is_no_card_is_read_by_its_own_readers():
    lm.reset_for_tests()
    cu = types.SimpleNamespace(memory_allocated=lambda: 5 * MIB, max_memory_allocated=lambda: 9 * MIB)
    out = [lm.note_layer(cu, r, la, 4096, now=100.0 * r + la, layers=2) for r in range(2) for la in range(2)]
    assert out[2] is not None and " peak_over_start=4 MiB " in out[2]
