# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1225: FORMHP-MAP-READGUARD of a prompt pass is part of the classification's own kernel (formhp_pf_classify), not nine launches behind it.

Held against what it replaces: the chain of the Python path with ``readguard_slots`` on top (test_formhp_pfcpp_1026 has that chain without the guard), and a whole round of the rig, C++ against Python."""
from __future__ import annotations

import ctypes
import logging
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pfcpp_1026 as B  # noqa: E402
from test_formhp_pfcpp_1026 import rig_factory  # noqa: E402, F401

from flliper.srt.layers.moe import formhp_pfcpp as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_window_prep as WP  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import HOST_ROWS_NO_BOUND  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _cpp_on(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_MAP_READGUARD", raising=False)
    PC.reset_for_tests()
    yield
    PC.reset_for_tests()


def _rows(tmap, layer, T, ids_dtype, w_dtype):
    g = torch.Generator().manual_seed(T + layer)
    ids = torch.randint(0, tmap.num_experts, (T, 8), generator=g).to(ids_dtype)
    if T > 1:
        ids[0, 0], ids[T - 1, 7] = -3, tmap.num_experts + 5
    return ids, torch.randn((T, 8), generator=g).to(w_dtype)


@pytest.mark.parametrize("ids_dtype, w_dtype", [(torch.int64, torch.bfloat16), (torch.int32, torch.float32)])
@pytest.mark.parametrize("T", [1, 57, 300])
@pytest.mark.parametrize("bounds", [(HOST_ROWS_NO_BOUND,) * 3, (HOST_ROWS_NO_BOUND, 20, 0), (39, 40, 1)], ids=["no bound", "one layer half", "all three"])
def test_it_turns_away_and_counts_what_the_chain_did(bounds, T, ids_dtype, w_dtype):
    """Three layers with 40 experts of the 5090 each (slots 0 to 39). Twice: the counters go on."""
    a, b = B.big_tier_map(seed=T), B.big_tier_map(seed=T)
    for m in (a, b):
        m.host_slot_rows.copy_(torch.tensor(bounds, dtype=torch.int32))
    blob = torch.empty((3, PC.stats_words(a)), dtype=torch.int64)
    for layer in (0, 1, 2, 1):
        ids, w = _rows(a, layer, T, ids_dtype, w_dtype)
        got = PC.host_classify(a, layer, ids, w, blob[layer], counts=True)
        ids32, w32, hs, hw, cs, cw, n_cold, bad, counts = B.python_host_chain(b, layer, ids, w)
        hs, hw = WP.readguard_slots(b, layer, hs, hw)
        assert got is not None and all(torch.equal(B.bits(x), B.bits(y)) and x.dtype == y.dtype for x, y in zip(got, (ids32, w32, hs, hw, cs, cw)))
        assert int(hs.max()) < bounds[layer] and [int(blob[layer, 0]), int(blob[layer, 1])] == [bad, n_cold] and torch.equal(blob[layer, 2:2 + a.num_experts], counts)
        assert torch.equal(a.readguard_hits, b.readguard_hits)
    assert T < 57 or [int(x) > 0 for x in a.readguard_hits] == [x < 40 for x in bounds]


def test_switched_off_it_turns_nothing_away(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MAP_READGUARD", "0")
    m = B.big_tier_map()
    m.host_slot_rows.fill_(0)
    ids, w = _rows(m, 1, 57, torch.int64, torch.bfloat16)
    got = PC.host_classify(m, 1, ids, w, torch.empty(PC.stats_words(m), dtype=torch.int64), counts=False)
    assert int(got[2].max()) == 39 and int(m.readguard_hits.sum()) == 0


def test_a_bound_it_cannot_read_takes_the_python_way_by_name(caplog):
    m = B.big_tier_map()
    m.host_slot_rows = m.host_slot_rows.long()
    ids, w = _rows(m, 1, 9, torch.int64, torch.bfloat16)
    with caplog.at_level(logging.WARNING):
        assert PC.host_classify(m, 1, ids, w, torch.empty(PC.stats_words(m), dtype=torch.int64), counts=False) is None
    assert any("FORMHP-PFCPP FALLBACK python" in r.getMessage() and "read guard" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("cpp", [True, False], ids=["in the kernel", "as before"])
def test_a_pass_of_a_prompt_with_rows_that_have_no_memory(rig_factory, monkeypatch, cpp):  # noqa: F811
    """The rig's host and its two partners, a pass of 12 rows: the experts of the 5090 behind the bound are left out and counted, whichever way it goes, and only the Python way asks the chain."""
    def run(on, bound):
        monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "1" if on else "0")
        PC.reset_for_tests()
        rig = rig_factory()
        rig.host.cold_stream, rig.host.observe = B._Stream(rig), B._Heat()
        rig.host.prefillclock.emit = rig.host.pfpy.emit = lambda line: None
        for p in rig.peers.values():
            p.pfpy.emit = lambda line: None
        if bound is not None:
            rig.host.tier_map.host_slot_rows.fill_(bound)
        asked = []
        real = WP.readguard_slots
        monkeypatch.setattr(WP, "readguard_slots", lambda *a: asked.append(1) or real(*a))
        out = rig.forward(12, check=bound is None)
        monkeypatch.setattr(WP, "readguard_slots", real)
        hits = rig.host.tier_map.readguard_hits.clone()
        rig.close()
        assert not rig.errors, rig.errors
        return out, hits, len(asked), len(rig.host.layer_ids)

    out, hits, asked, L = run(cpp, 1)
    assert int(hits.sum()) > 0 and asked == (0 if cpp else L)
    ref, ref_hits, _n, _l = run(not cpp, 1)
    assert torch.equal(hits, ref_hits) and all(torch.equal(x, y) for x, y in zip(out, ref))
    whole, none, _n, _l = run(cpp, None)
    assert int(none.sum()) == 0 and any(not torch.equal(x, y) for x, y in zip(out, whole)), "the bound left nothing out: this test shows nothing"


def test_the_card_s_kernel_counts_what_its_store_turns_away():
    """The store is one source for both builds; the count is each build's own line."""
    src = open(os.path.join(PC.CSRC_DIR, "formhp_pf.cu"), encoding="utf-8").read()
    body = src[src.index("void fhpf_classify_kernel(FormhpPfClassify a)"):]
    assert "if (fhpf_store(a, i, o)) atomicAdd((unsigned long long*) a.over, 1ull);" in body[: body.index("\n}\n")]


# ---------------------------------------------------------------------------------------------------------------------------------- the look at the kernel before it is used
class _Wrong:
    """The library with one thing done wrong."""

    def __init__(self, change=None, after=None):
        self.change, self.after, self.real = change, after, PC.lib("cpu")

    def formhp_pf_classify(self, ref, stream):
        a = ref._obj
        if self.change is not None:
            self.change(a)
        rc = self.real.formhp_pf_classify(ref, stream)
        if self.after is not None:
            self.after(a)
        return rc


def _word(address, kind):
    return kind.from_address(address)


@pytest.mark.parametrize("wrong, named", [
    (_Wrong, ""),
    (lambda: _Wrong(lambda a: setattr(a, "bound", None)), "host, host_w, turned away"),
    (lambda: _Wrong(lambda a: setattr(a, "flags", PC.FLAG_ZERO | PC.FLAG_COLD_UNIQUE)), "counts"),
    (lambda: _Wrong(lambda a: setattr(a, "flags", PC.FLAG_ZERO | PC.FLAG_COUNTS)), "cold"),
    (lambda: _Wrong(lambda a: setattr(a, "tier_of", a.tier_of - a.E)), "host"),
    (lambda: _Wrong(after=lambda a: setattr(_word(a.w32 + 8, ctypes.c_float), "value", 9.0)), "w"),
], ids=["right", "no guard", "no counts", "no cold ones", "another layer", "a weight"])
def test_the_look_at_the_start_sees_what_is_wrong(wrong, named):
    got = PC.classify_differs(wrong(), "cpu")
    assert got == "" if not named else (got.startswith("the classification's self-test on cpu") and named in got), got


def test_a_kernel_that_is_wrong_is_not_published(monkeypatch, caplog):
    import test_formhp_pfwarm_1030 as W

    for said, there in (("", True), ("the classification's self-test on cuda:0 differs in: host", False)):
        PC._LIBS.pop("cuda", None), PC._FAILED.pop("cuda", None), PC._WARMED.clear()
        monkeypatch.setitem(PC._GATE, "closed", False)
        asked = []
        monkeypatch.setattr(PC, "_tested_on_card", lambda L, device: asked.append(device) or said)
        with monkeypatch.context() as mp, caplog.at_level(logging.WARNING):
            mp.setattr(PC, "_DEVICE", {"cuda": 3})
            W._load_fake(mp, W._FakeLib())
            PC._load("cuda")
        assert asked == [3] and ("cuda" in PC._LIBS) is there and PC._FAILED.get("cuda", "") == said
        assert there or any("FORMHP-PFCPP FALLBACK python" in r.getMessage() and said in r.getMessage() for r in caplog.records)
    PC._LIBS.pop("cuda", None), PC._FAILED.pop("cuda", None), PC._WARMED.clear()


def test_a_card_that_cannot_run_the_look_is_named_not_raised(monkeypatch):
    assert PC._tested_on_card(PC.lib("cpu"), 0) == "", "no card: nothing to look at"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda i: (_ for _ in ()).throw(RuntimeError(f"card {i} is gone")))
    assert PC._tested_on_card(PC.lib("cpu"), 2) == "the classification's self-test failed (RuntimeError: card 2 is gone)"
