# SPDX-License-Identifier: Apache-2.0
"""formhp-se5-1108 review A1 + A5 (CPU only).

A1: a V100 seat (its own route writer, BAR1 writes into the host window) is admitted to the device collect when the host card flushes remote writes
behind a stream wait OR consumes them in order (GPUDirectRDMAWritesOrdering >= OWNER: RTX 5090 measured OWNER) -- else SEAT-OFF, named.
A5: FEATURE-EFFECT se5-devcollect -- window samples per pass >= 4k, ONE verdict line per boot."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_se5_effect as E
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(E, "_STATE", {"passes": [], "said": False})
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT", "1")


def test_effect_books_small_and_fallback_passes_apart_and_says_its_verdict_once():
    assert E.note_pass(1000, 300.0, 30.0, 5.0, 4, 0) == ""          # small
    assert E.note_pass(13440, 2600.0, 800.0, 5.0, 0, 7) == ""       # every chunk fell back: no DEVCOLLECT pass
    lines = [E.note_pass(13440, 2300.0, 60.0, 20.0, 336, 0) for _ in range(E.VERDICT_AFTER + 3)]
    said = [x for x in lines if x]
    assert len(said) == 1 and lines[E.VERDICT_AFTER - 1] == said[0]
    assert said[0].startswith("FORMHP-SE5-DEVCOLLECT EFFECT verdict=OK passes=8 host_collect_ms_per_1k_p50=6.0 ")
    assert "tok_s_p50=5843" in said[0] and "fallback_share_p50=0.00" in said[0]


def test_effect_verdict_harm_when_no_better_than_the_ready_order_prior():
    lines = [E.note_pass(10000, 2200.0, 700.0, 10.0, 300, 36) for _ in range(E.VERDICT_AFTER)]
    assert lines[-1].startswith("FORMHP-SE5-DEVCOLLECT EFFECT verdict=HARM ")
    assert "fallback_share_p50=0.11" in lines[-1]


def test_effect_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT", "0")
    assert all(E.note_pass(13440, 2300.0, 60.0, 20.0, 336, 0) == "" for _ in range(10))


def test_parse_round_line():
    assert E.parse_round_line("FORMHP-SE5-DEVCOLLECT round=7 chunks=336 links=1344 modes=memop:1344 fallback_chunks=0 x") == (336, 0)
    assert E.parse_round_line("FORMHP-SE5-DEVCOLLECT round=- chunks=0 links=0 fallback_chunks=48") == (0, 48)


def _host():
    base = dict(host_rank=0, peers=(1, 2), hidden_size=16, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=8,
                buffer_depth=2, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = FormhpExchangeGeometry(**base)
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}
    return exs[0]


@pytest.mark.parametrize("flush,ordering,ok", [(False, 100, True), (False, 200, True), (True, 0, True), (True, None, True),
                                               (False, 0, False), (False, None, False)])
def test_a1_v100_seat_admitted_by_flush_or_owner_ordering(monkeypatch, flush, ordering, ok):
    host = _host()
    st = host._dc()
    st["flush"], st["ordering"] = flush, ordering
    host.window = types.SimpleNamespace(is_cuda=True, is_pinned=lambda: False)   # a device host window (the live boot's)
    monkeypatch.setattr(host, "_dc_credit_word", lambda peer, off: None)          # a V100 route: no raw credit word ...
    monkeypatch.setattr(host.transport, "flag_nonblocking", lambda peer: True, raising=False)   # ... its own ring writer
    why = host._devcollect_seat_why(1, 2)
    assert (why == "") == ok, why
    if not ok:
        assert "OWNER" in why and "CAN_FLUSH_REMOTE_WRITES" in why


def test_a1_a_3080_seat_with_a_raw_credit_word_is_not_gated(monkeypatch):
    host = _host()
    st = host._dc()
    st["flush"], st["ordering"] = False, 0
    host.window = types.SimpleNamespace(is_cuda=True, is_pinned=lambda: False)
    assert host._devcollect_seat_why(0, 1) == ""   # FabricTransport.flag_word gives the raw word: credit on the chain stream, no ring writer
