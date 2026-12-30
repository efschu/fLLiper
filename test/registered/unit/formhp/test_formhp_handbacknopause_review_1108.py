# SPDX-License-Identifier: Apache-2.0
"""Review handbacknopause-1108 (2a688a40e): the fixes of the review's findings.

B1 (memory, danger direction 1): ``prepare`` replaced a sink (moved map / new prefill view / moved readers' bound) by dropping the old one at once -- its
pinned block (the engine's raw H2D is not recorded in torch's pinned cache: an immediate reuse), its device block, its graph exec and (a graph does not own
them) the map tables it scatters into -- while a post issued from Python at a RUN end (confirmed WITHOUT its event) or a stale unissued post could still
reference them. Now they stay in ``_RETIRED`` until a later post has LANDED.

B4 (ABI / capture fallback, danger direction 4): the cell sink captured its graph with a raw ``torch.cuda.CUDAGraph``: a body / begin error left the capture
open on the scheduler thread and the default generator in capture mode (pytorch#171263, the formb174 death). Now the repo's recovering
``formhp_commit_graph._TorchGraph`` captures it.
"""

import gc
import types
import weakref

import numpy as np
import pytest
import torch

from flliper.srt import formhp_handback_nopause as NP


@pytest.fixture(autouse=True)
def _reset():
    NP.reset_for_tests()
    yield
    NP.SINK_FACTORY = None
    NP.reset_for_tests()


def _tm(L=2, E=4):
    return types.SimpleNamespace(tier_of=torch.zeros((L, E), dtype=torch.uint8), slot_of=torch.zeros((L, E), dtype=torch.int16),
                                 cpu_row=torch.zeros((L, E), dtype=torch.int32), host_slot_rows=torch.zeros(L, dtype=torch.int32), num_layers=L,
                                 num_experts=E)


class _Sink:
    def __init__(self, kind, target):
        self.kind = kind
        self.ptrs = NP._tm_ptrs(target) if kind == "cells" else (int(target.data_ptr()),)


class _Drv:
    def __init__(self):
        self.landed = False

    def post_landed(self):
        return self.landed


def test_b1_a_replaced_sink_lives_until_a_later_post_has_landed():
    NP.SINK_FACTORY = lambda kind, target, cap: _Sink(kind, target)
    ex = types.SimpleNamespace(live_map=_tm(), max_cells=8)
    assert NP.prepare(ex) is None
    old = weakref.ref(NP._SINKS["cells"])
    old_b = weakref.ref(NP._SINKS["bound"])
    ex.live_map = _tm()            # the map moved (new tables): the sinks are rebuilt
    assert NP.prepare(ex) is None
    gc.collect()
    assert old() is not None and old_b() is not None, "a replaced sink was freed while a post may still reference it"
    assert NP._SINKS["cells"] is not old()
    drv = _Drv()
    assert NP.release_retired(drv) == 0   # the last post has not landed: kept
    gc.collect()
    assert old() is not None
    drv.landed = True
    assert NP.release_retired(drv) == 2
    gc.collect()
    assert old() is None and old_b() is None and not NP._RETIRED


def test_b1_a_failed_prepare_retires_too_and_a_new_prefill_view_retires_the_old_one():
    made = []

    def fac(kind, target, cap):
        s = _Sink(kind, target)
        made.append(s)
        return s

    NP.SINK_FACTORY = fac
    tm = _tm()
    ex = types.SimpleNamespace(live_map=tm, max_cells=8)
    assert NP.prepare(ex) is None
    tm._pf_view = _tm()
    assert NP.prepare(ex) is None
    first_pf = NP._SINKS["pf"]
    tm._pf_view = _tm()             # a new prefill view: the old pf sink is retired, not dropped
    assert NP.prepare(ex) is None
    assert first_pf in NP._RETIRED
    NP.SINK_FACTORY = lambda kind, target, cap: (_ for _ in ()).throw(RuntimeError("capture refused"))
    ex.live_map = _tm()
    assert NP.prepare(ex).startswith("prepare failed")
    assert not NP._SINKS and all(s in NP._RETIRED for s in made if s is not first_pf) and first_pf in NP._RETIRED


def _cpu_capture_env(monkeypatch, capture):
    from flliper.srt import formhp_capture_gate as CG
    from flliper.srt.layers.attention import formhp_commit_graph as CGR
    from flliper.srt.speculative import formhp_round_record as RR

    monkeypatch.setattr(CG, "gated_pin", lambda fn, shape, dtype=None, what="": fn(shape, dtype=dtype))
    seen = {"captures": 0}

    class FakeTG:
        def __init__(self):
            self._g = None

        def capture(self, fn):
            seen["captures"] += 1
            capture(fn)
            self._g = "g"

    monkeypatch.setattr(CGR, "_TorchGraph", FakeTG)
    monkeypatch.setattr(RR, "graph_exec", lambda g: 77 if g == "g" else 0)
    return seen


def test_b4_the_cell_sink_captures_through_the_recovering_torchgraph(monkeypatch):
    seen = _cpu_capture_env(monkeypatch, lambda fn: fn())
    tm = _tm()
    sk = NP._cuda_cell_sink(tm, 64)
    assert seen["captures"] == 1 and sk.graph == 77
    assert any(k is tm.tier_of for k in sk.keep) and any(k is tm.cpu_row for k in sk.keep), "the graph's target tables must ride in keep"
    # the staged cells, scattered by the captured body (here: run eagerly by the fake) land in the map
    cells = np.asarray([[1, 2, 3, 5, 7]], np.int64)
    sk.stage(cells)
    assert sk.host is not None


def test_b4_a_failing_capture_is_named_and_the_pause_way(monkeypatch):
    def boom(fn):
        raise RuntimeError("capture_begin failed")

    seen = _cpu_capture_env(monkeypatch, boom)
    ex = types.SimpleNamespace(live_map=_tm(), max_cells=8)
    why = NP.prepare(ex)
    assert seen["captures"] == 1 and why is not None and why.startswith("prepare failed") and not NP._SINKS


def test_b5_the_post_line_names_rounds_to_issue_and_the_post_errors(caplog):
    import logging

    drv = types.SimpleNamespace(post=types.SimpleNamespace(round=106, errors=2, last_rc=-1017, ns_max=0))
    pend = {"what": "cells", "seq": 3, "items": 1, "cells": 4, "h2d_bytes": 64, "fill_bytes": 0, "serve_ms": 1.0, "round_submit": 100}
    with caplog.at_level(logging.INFO, logger=NP.__name__):
        NP._line(types.SimpleNamespace(), pend, drv, 2.0, False)
    msg = [r.getMessage() for r in caplog.records if r.getMessage().startswith(NP.MARK)][-1]
    assert "issued_at=round 105" in msg and "rounds_to_issue=5" in msg and "post_errors=2" in msg and "last_rc=-1017" in msg, msg
    drv.post.round = 0   # issued by Python (a flush): no engine round
    with caplog.at_level(logging.INFO, logger=NP.__name__):
        NP._line(types.SimpleNamespace(), pend, drv, 2.0, True)
    msg = [r.getMessage() for r in caplog.records if r.getMessage().startswith(NP.MARK)][-1]
    assert "issued_at=python:flush" in msg and "rounds_to_issue=-1" in msg, msg
