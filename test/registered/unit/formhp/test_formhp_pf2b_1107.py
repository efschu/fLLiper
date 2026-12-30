"""formhp-pf2b-1107 (plan 5k "PF2b"): the OWNERS price of the prefill -- tokens go to the expert owners, nothing streams,
the dense layers are cut over the 5090 / 3080 A / 3080 B, micro-batches of 4096 run through them as a pipeline (formhp_prompt_split.price_owners).

A PRICE (like the module's Basalt split): the stage runner is not built. What is checked is the model's own contract, not equality with any old path
(no bit-equality or determinism acceptance -- the order of summation over micro-batches and cards is free):

* PF2a (all dense on the 5090) is inside PF2b's search, so PF2b never prices worse; one micro-batch has no pipeline gain;
* the dense layers sum to the model's layers, only the dense-capable cards (5090 / 3080) get any, the V100 none;
* NOTHING STREAMS: the price does not move with the expert-stream rates (pe / cet / h2d / issue) -- the named mutant of the old streaming model;
* the 3080's attention cost binds its share: a cheaper QSA rows path on the 3080 moves dense layers onto them and prices faster;
* the episode line carries the segment (split and no-split paths), with shares, bound, Soll and today's measured tok/s; below one micro-batch / switch off: none;
* FEATURE-EFFECT pf2b-owners-price books the priced tok/s per size class, HARM below the Soll, ON line once, switch off books nothing;
* the PF2b segment is wired into the existing FORMHP-PROMPT-SPLIT line; FORMHP-PREFILLCLOCK / PFPY are untouched by this module.
"""

from __future__ import annotations

import dataclasses
import logging
import os

import numpy as np
import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_pf2b_effect as fx
from flliper.srt import formhp_prompt_split as PS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = 48


def _rates(**kw) -> PS.Rates:
    """The 16k pass of the 230v5k boot (test_formhp_prompt_split_1104: 512 experts, host ~122 resident per layer, each 3080 ~145, dense fit 18.75 ms
    per layer at 15872 rows)."""
    E = 512
    res = np.array([[122] * L, [145] * L, [145] * L], dtype=np.int64)
    base = dict(layers=L, experts=E, blob_bytes=2_764_824.0, residents=res, slots=[int(x.sum()) for x in res],
                res_ms_tl=[155.0 / (15872 * L), 4.7e-4, 4.7e-4], cet_ms=[2.0e-6, 1.5e-5, 1.5e-5], pe_ms=[0.0, 0.03, 0.03],
                h2d_ms_pe=[0.12, 0.25, 0.25], issue_pe_ms=0.197, dense_a=2.5, dense_b=(18.75 - 2.5) / 15872,
                src={"rates": "GGG", "dense": "G"})
    base.update(kw)
    return PS.Rates(**base)


def _five_cards() -> PS.Rates:
    res = np.array([[122] * L, [145] * L, [145] * L, [60] * L, [60] * L], dtype=np.int64)
    return _rates(residents=res, slots=[int(x.sum()) for x in res], res_ms_tl=[2.0e-4, 4.7e-4, 4.7e-4, 9.0e-4, 1.4e-3],
                  cet_ms=[2e-6] * 5, pe_ms=[0.0] * 5, h2d_ms_pe=[0.12, 0.25, 0.25, 0.3, 1.0])


def test_pf2a_is_inside_the_search_and_one_micro_batch_has_no_pipeline_gain():
    r = _rates()
    for t in (4096, 16384, 65536):
        a = PS.price_owners(r, t, pf2a=True)
        b = PS.price_owners(r, t)
        assert b.wall_ms <= a.wall_ms + 1e-9
        assert a.dense_layers[0] == L and sum(a.dense_layers[1:]) == 0
    one = PS.price_owners(r, 4096)
    assert one.micro_batches == 1 and one.dense_layers[0] == L  # fill only: spreading the dense layers cannot win


def test_dense_layers_sum_and_only_dense_capable_cards_get_any():
    r = _five_cards()
    b = PS.price_owners(_rates(peer_attn_ms_16k=100.0), 65536)
    assert sum(b.dense_layers) == L and b.dense_layers[1] > 0 and b.dense_layers[2] > 0 and b.micro_batches == 16
    b5 = PS.price_owners(r, 65536)
    assert sum(b5.dense_layers) == L and b5.dense_layers[3:] == [0, 0]  # the V100: no BF16, no dense stage
    assert len(b5.busy_ms) == 5 and all(x > 0 for x in b5.busy_ms)     # every card computes its own experts for every micro-batch


def test_nothing_streams_the_price_ignores_the_expert_stream_rates():
    """The named mutant: the old streaming model prices a stage card's non-resident experts at pe + issue + cet x rows."""
    r = _rates()
    heavy = dataclasses.replace(r, pe_ms=[5.0, 5.0, 5.0], cet_ms=[1e-3] * 3, h2d_ms_pe=[9.0] * 3, issue_pe_ms=3.0)
    for t in (16384, 65536):
        assert PS.price_owners(r, t).wall_ms == pytest.approx(PS.price_owners(heavy, t).wall_ms)


def test_cheaper_3080_attention_moves_dense_layers_onto_the_3080():
    spill = PS.price_owners(_rates(peer_attn_ms_16k=430.0), 65536)
    fixed = PS.price_owners(_rates(peer_attn_ms_16k=100.0), 65536)
    assert sum(fixed.dense_layers[1:]) > sum(spill.dense_layers[1:])
    assert fixed.tok_s > spill.tok_s
    # with the sm86 spill the 3080 stage pays at 64k only a little, and at 16k nothing: the model says so (the finding of the PF2b hypothesis)
    s16 = PS.price_owners(_rates(peer_attn_ms_16k=430.0), 16384)
    a16 = PS.price_owners(_rates(peer_attn_ms_16k=430.0), 16384, pf2a=True)
    assert s16.wall_ms == pytest.approx(a16.wall_ms)


def test_pipeline_orders_of_magnitude_against_the_plan_table():
    """The plan's design numbers: PF2a ~9.5k tok/s, PF2b 11-13k at long passes; today 3.7-4.1k. Ordering and band, not equality."""
    r = _rates(peer_attn_ms_16k=100.0)
    a16, b16 = PS.price_owners(r, 16384, pf2a=True), PS.price_owners(r, 16384)
    b64 = PS.price_owners(r, 65536)
    assert 8000 < a16.tok_s < 12500 and b16.tok_s >= a16.tok_s and b64.tok_s > b16.tok_s
    assert b64.tok_s > 5000 and PS.owners_soll(16384) == 9000.0 and PS.owners_soll(6000) == 5000.0


def test_owners_text_fields_and_gates(monkeypatch):
    r = _rates(peer_attn_ms_16k=100.0)
    monkeypatch.setattr(fx, "note_price", lambda *a: None)
    txt = PS.owners_text(r, [4096] * 4, wall_ms=4000.0)
    for k in ("pf2b[owners", "chunk=4096x4", "pf2a_ms=", "pf2b_ms=", "dense_share=", "fill_ms=", "steady_ms=", "soll=9000", "measured_today=4096 tok/s",
              "price only, stage runner not built"):
        assert k in txt, k
    assert PS.owners_text(r, [2000], wall_ms=500.0) == ""          # under one micro-batch: nothing
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_OWNERS_PRICE", "0")
    assert PS.owners_text(r, [4096] * 4, wall_ms=4000.0) == ""      # the segment's switch


def test_episode_line_carries_the_segment_on_both_paths(monkeypatch):
    monkeypatch.setattr(fx, "note_price", lambda *a: None)
    r = _rates()
    ep = {"rows": [9000, 9000, 9000], "wall_ms": 7000.0, "n": 1}
    line = PS.episode_line(r, ep, "idle", (50.0, 0.3), "price")
    assert "FORMHP-PROMPT-SPLIT would_cost" in line and " pf2b[owners " in line
    tiny = PS.episode_line(r, {"rows": [300], "wall_ms": 50.0, "n": 2}, "idle", None, "price")
    assert "pf2b[" not in tiny                                       # 300 tokens: under one micro-batch
    no_room = PS.episode_line(_rates(slots=[100, 100, 100]), ep, "idle", None, "price")
    assert "verdict=no-split" in no_room and " pf2b[owners " in no_room  # the no-split path keeps the segment


@pytest.fixture
def effect(monkeypatch):
    monkeypatch.setenv(fx.ENV, "1")
    fe.reset_for_tests()
    fe._FEATURES.pop(fx.NAME, None)
    fx.reset_for_tests()
    yield
    fe.reset_for_tests()
    fe._FEATURES.pop(fx.NAME, None)
    fx.reset_for_tests()


def _verdict():
    with fe._LOCK:
        fe._merge_locked()
    return fx._verdict(fe._FEATURES[fx.NAME], 60.0)


def test_effect_books_priced_tok_s_per_class_against_the_soll(effect, caplog):
    with caplog.at_level(logging.INFO):
        fx.note_price(16384, 10000.0, 9000.0)
        fx.note_price(16384, 10500.0, 9000.0)
        fx.note_price(6000, 6000.0, 5000.0)
    assert sum("FORMHP-PF2B ON" in m for m in caplog.messages) == 1
    status, why, extra = _verdict()
    assert status == "OK" and "12k+[n=2" in extra and "4k-8k[n=1" in extra and "runner is not built" in extra
    fx.note_price(16384, 7000.0, 9000.0)
    fx.note_price(16384, 7100.0, 9000.0)
    fx.note_price(16384, 7200.0, 9000.0)
    status, why, _ = _verdict()
    assert status == "HARM" and "12k+" in why and "9000" in why


def test_effect_switch_off_books_nothing(effect, monkeypatch):
    monkeypatch.setenv(fx.ENV, "0")
    fx.note_price(16384, 100.0, 9000.0)
    assert fx.NAME not in fe._FEATURES


def test_wired_into_the_prompt_split_line_and_the_env_layer():
    src = open(PS.__file__).read()
    i = src.index("def episode_line(")
    body = src[i: src.index("def note_episode_end(", i)]
    assert body.count("owners_text(") == 2
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PF2B_OWNERS_PRICE.get() is True and envs.FLLIPER_FORMHP_PF2B_EFFECT.get() is True  # new features ON by default
    assert os.path.exists(fx.__file__)
