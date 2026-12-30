# SPDX-License-Identifier: Apache-2.0
"""formhp-reviewm-1031 (M1 + H2): a staging failure BEFORE ``tms_set_spans`` leaves the field whole (WHY_RC) instead of killing the boot -- CPU only."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_kv_elastic as ke
from flliper.test.ci.ci_register import register_cpu_ci

from test_formhp_review_kvstage_1031 import G, ZeroingSpans, _group  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_alias_failure_before_set_spans_keeps_the_field_whole(monkeypatch):
    mod, flat, end, offs = _group(4 * G)  # a group allocation with a small field next to an elastic one: staging needs aliases
    snap = flat.clone()
    p = int(flat.data_ptr())
    spans = ZeroingSpans({p: end}, {p: flat})

    def boom(*a, **k):
        raise RuntimeError("alias refused")

    monkeypatch.setattr(ke, "_alias_bytes", boom)
    arena = ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments={})
    assert not spans.calls, "set_spans must not run after a failed staging"
    assert torch.equal(flat, snap)
    assert not any(t.elastic for t in arena.tensors)
    assert {t.why for t in arena.tensors} >= {ke.WHY_RC}
    assert "failed before tms_set_spans" in arena.reason and "alias refused" in arena.reason


def test_pinned_alloc_failure_before_set_spans_keeps_the_field_whole(monkeypatch):
    mod, flat, end, offs = _group(4 * G)
    snap = flat.clone()
    p = int(flat.data_ptr())
    spans = ZeroingSpans({p: end}, {p: flat})
    real = torch.empty

    def empty(*a, **k):
        if k.get("pin_memory") is not None:
            raise RuntimeError("pinned allocation failed")
        return real(*a, **k)

    monkeypatch.setattr(torch, "empty", empty)
    arena = ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments={})
    assert not spans.calls and torch.equal(flat, snap)
    assert not any(t.elastic for t in arena.tensors)
    assert {t.name: t.why for t in arena.tensors}["w2_weight_scale"] == ke.WHY_RC


def test_a_failing_allocation_does_not_block_the_next_one(monkeypatch):
    m1, f1, e1, _ = _group(4 * G)
    m2, f2, e2, _ = _group(4 * G)
    p1, p2 = int(f1.data_ptr()), int(f2.data_ptr())
    spans = ZeroingSpans({p1: e1, p2: e2}, {p1: f1, p2: f2})
    real = ke._alias_bytes

    def pick(ptr, n, like):
        if p1 <= ptr < p1 + e1:
            raise RuntimeError("only the first allocation fails")
        return real(ptr, n, like)

    monkeypatch.setattr(ke, "_alias_bytes", pick)
    arena = ke.ArenaRows.relattice([(0, m1), (1, m2)], spans=spans, granule=G, segments={})
    by = {(t.layer, t.name): t for t in arena.tensors}
    assert by[(0, "w2_weight_scale")].why == ke.WHY_RC and not by[(0, "w2_weight_scale")].elastic
    assert by[(1, "w2_weight_scale")].elastic
    assert [c[0] for c in spans.calls] == [p2]


def test_set_spans_failure_path_is_unchanged(monkeypatch):
    mod, flat, end, offs = _group(4 * G)
    p = int(flat.data_ptr())

    class Bad(ZeroingSpans):
        def set_spans(self, ptr, spans, now):
            self.calls.append((int(ptr), tuple(spans)))
            return 0 if len(self.calls) == 2 else 7  # the map fails, the restore works

    arena = ke.ArenaRows.relattice([(0, mod)], spans=Bad({p: end}, {p: flat}), granule=G, segments={})
    assert any(t.why == ke.WHY_RC for t in arena.tensors) and "restored whole" in arena.reason
