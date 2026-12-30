# SPDX-License-Identifier: Apache-2.0
"""§101-V2 (V2): the FORMHP-POOLS / FORMHP-OOM-POOLS lines name the CALLER that made each private pool -- ``graph_pool_handle()``, ``MemPool()``, the first
``capture_begin`` of a graph without a pool -- not the creator of the capture's side stream (§88's "st:barlink_abort_gate.py:448 make_private_poll_stream", misleading for a graph pool).

Pinned (CPU only, plain pytest, never -n, a fake ``torch.cuda``): the hooks register the caller (this file) once per pool id, keep working transparently (return values, arguments),
install once; pool_rows carries ``origin``; the line lists pools with >= 32 MiB free with their origin ("unknown (made before the hooks)" otherwise); the growth text carries ``by:``;
the switch FLLIPER_FORMHP_POOL_ORIGIN=0 installs nothing.
"""

from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_pool_census as pc

MiB = 1 << 20


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    pc.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_POOL_ORIGIN", raising=False)
    yield
    pc.reset_for_tests()


def _fake_torch():
    class MemPool:
        _n = [40]

        def __init__(self, allocator=None):
            MemPool._n[0] += 1
            self.id = (0, MemPool._n[0])

    class CUDAGraph:
        _n = [60]

        def capture_begin(self, pool=None, **kw):
            if pool is None:
                CUDAGraph._n[0] += 1
                self._p = (0, CUDAGraph._n[0])
            else:
                self._p = tuple(pool)
            return "begun"

        def pool(self):
            return self._p

    n = [20]

    def graph_pool_handle():
        n[0] += 1
        return (0, n[0])

    return types.SimpleNamespace(cuda=types.SimpleNamespace(graph_pool_handle=graph_pool_handle, MemPool=MemPool, CUDAGraph=CUDAGraph))


def test_the_hooks_register_the_caller_once_per_pool_and_stay_transparent():
    t = _fake_torch()
    assert pc.install_origin_hooks(t) is True and pc.install_origin_hooks(t) is False       # once
    h = t.cuda.graph_pool_handle()
    mp = t.cuda.MemPool()
    g = t.cuda.CUDAGraph()
    assert g.capture_begin() == "begun"                                                        # transparent: the return value
    g2 = t.cuda.CUDAGraph()
    g2.capture_begin(pool=h)                                                                   # an existing pool: its first origin stays
    assert pc.ORIGINS[tuple(h)].startswith("test_formhp_pool_origin_1106.py:")
    assert pc.ORIGINS[tuple(mp.id)].startswith("test_formhp_pool_origin_1106.py:")
    assert pc.ORIGINS[tuple(g.pool())].startswith("test_formhp_pool_origin_1106.py:") and len(pc.ORIGINS) == 3


def test_the_switch_installs_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_POOL_ORIGIN", "0")
    t = _fake_torch()
    orig = t.cuda.graph_pool_handle
    assert pc.install_origin_hooks(t) is False and t.cuda.graph_pool_handle is orig


def _seg(pool, total, active, stream=1):
    return {"segment_pool_id": pool, "total_size": total * MiB, "allocated_size": active * MiB, "active_size": active * MiB, "stream": stream, "blocks": []}


def test_the_rows_and_the_line_name_the_origin():
    pc.ORIGINS[(0, 27)] = "formhp_commit_graph.py:340 _pool_for < formhp_commit_graph.py:301 capture"
    segs = [_seg((0, 0), 100, 80), _seg((0, 27), 322, 0), _seg((0, 22), 164, 5), _seg((0, 3), 1400, 1380)]
    rows = pc.pool_rows(segs)
    by = {r["id"]: r for r in rows}
    assert by["0.27"]["origin"].startswith("formhp_commit_graph.py:340") and by["0.22"]["origin"] == ""
    txt = pc.rows_text(rows)
    assert "origins(free >= 32 MiB):" in txt
    assert "graph[0.27] free 322 by formhp_commit_graph.py:340" in txt and "graph[0.22] free 159 by unknown (made before the hooks)" in txt
    assert "graph[0.3]" not in txt.split("origins(free >= 32 MiB):")[1]                    # the arena pool's 20 MiB slack is below the line


def test_the_growth_text_carries_by():
    pc.ORIGINS[(0, 27)] = "formhp_commit_graph.py:340 _pool_for"
    base = [_seg((0, 0), 100, 80), _seg((0, 3), 1400, 1380)]
    pc.growth_since_first(pc.pool_rows(base), 0.0)                                           # the baseline
    g = pc.growth_since_first(pc.pool_rows(base + [_seg((0, 27), 160, 0)]), 5.0)
    assert "by:formhp_commit_graph.py:340 _pool_for st:" in pc.growth_text(g)
