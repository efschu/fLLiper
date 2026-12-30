# SPDX-License-Identifier: Apache-2.0
"""formhp-v100prefdec-1107: FORMHP-PFSEAT -- the per-seat PREFILL milliseconds of the compact external cards on the chunk-end event, and the online
fit of the prefill price (``formhp_class_cost.PrefillClock``). CPU only.

Pinned: the PFPY host round hands its seats' ms + hit rows to ROUND_LISTENERS at its end (none subscribed = no call); the collect paths note
the compact seat's ms from the timestamps they already take and the hit rows from ``_compact_read`` (source pin); the clock writes one line
per round, fits ``spin+pull us = a x chunks + b x hit rows`` per class, shows seed against fit, keeps the seed until the gate (rounds, t, spread)
passes, measures share / round period / chunk rate from the evidence, stores the gated values and ``prefill_price_for`` reads them with
the precedence explicit > measured > initial; the three-card form attaches nothing.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_pfpy as pp  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, K = 2560, 10
BYTES_ROW = 2 * H + 8 * K + 4 * H
M, V16, V4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:11:00.0")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(tmp_path / "tier-cost.json"))
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))   # the seed store follows the evidence dir (formhp-cost-store-1107)
    monkeypatch.delenv(cc.ENV_SEED_FILE, raising=False)
    monkeypatch.delenv(cc.ENV_PF_SHARE, raising=False)
    del pp.ROUND_LISTENERS[:]
    fe.reset_for_tests()
    yield
    del pp.ROUND_LISTENERS[:]
    fe.reset_for_tests()


def _cards():
    return topo.parse_peer_cards(CARDS, 4)


def _clock(tmp_path, persist=True, key="k", out=None):
    out = [] if out is None else out
    c = cc.PrefillClock(_cards(), 2, key, bytes_row=BYTES_ROW, emit=out.append, persist=persist)
    c.side = False
    return c, out


def _round(rno, tokens=4096, chunks=48, b4=7.0, a4=120.0, hit4=0.16, wall=800.0, noise=0.0, rng=None):
    """One host prefill round as PfPyClock hands it over: seat 3 (the compact x4) with hit rows over the windows and spin+pull ms of cost a x chunks + b x rows."""
    n = tokens * hit4 * 48
    ms = (a4 * chunks + b4 * n) / 1e3 * (1.0 + (rng.normal(0, noise) if rng is not None else 0.0))
    return {"round": rno, "tokens": tokens, "windows": 48, "chunks": chunks, "wall_ms": wall,
            "seat_ms": {0: {"spin_ms": 3.0, "pull_ms": 9.0}, 1: {"spin_ms": 3.0, "pull_ms": 9.0},
                        3: {"spin_ms": ms * 0.4, "pull_ms": ms * 0.6, "hit_rows": float(n), "dense_rows": float(tokens * 48)}}}


def test_pfpy_hands_the_round_to_its_listeners_at_the_end_and_only_the_host(monkeypatch):
    got = []
    pp.ROUND_LISTENERS.append(got.append)
    ck = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lambda s: None)
    ck.begin(7, 4096)
    ck.window_start()
    ck.window_end(chunks=2)
    ck.seat_note(3, spin_ms=4.0, pull_ms=6.0, hit_rows=655.0, dense_rows=4096.0)
    ck.seat_note(0, spin_ms=1.0, pull_ms=2.0)
    line = ck.end()
    assert len(got) == 1 and got[0]["round"] == 7 and got[0]["tokens"] == 4096 and got[0]["chunks"] == 2 and got[0]["wall_ms"] > 0
    assert got[0]["seat_ms"][3] == {"spin_ms": 4.0, "pull_ms": 6.0, "hit_rows": 655.0, "dense_rows": 4096.0}
    got[0]["seat_ms"][3]["spin_ms"] = 99.0                                      # a copy: the listener cannot disturb the clock
    assert ck.seat_ms[3]["spin_ms"] == 4.0
    assert "seat3=spin:4.0,pull:6.0,rows:655/4096" in line and "seat0=spin:1.0,pull:2.0 " in line + " "      # rows only on a compact seat
    peer = pp.PfPyClock(1, "peer", pp.PEER_SECTIONS, emit=lambda s: None)
    peer.begin(8, 64)
    peer.end()
    assert len(got) == 1                                                       # only the host role
    pp.ROUND_LISTENERS.append(lambda i: (_ for _ in ()).throw(RuntimeError("x")))   # a consumer never breaks the round
    ck.begin(9, 64)
    assert ck.end() != ""


def test_the_collect_paths_note_the_compact_seats_ms_and_rows_from_their_own_timestamps_source_pin():
    import inspect

    from flliper.srt.layers.moe import formhp_exchange as fx

    # formhp-pfcollect-1107: the per-seat body (serial order AND ready order) is ``_collect_seat_read``; the spin it books is the seat's wait for
    # its flag (passed in: the serial loop's t1 - t0, the ready order's blocked ms), the pull is its own t5 - t1
    src = inspect.getsource(fx.FormhpExchangeV2._collect_seat_read)
    i = src.index("if is_pf and peer in self._compact:")
    blk = src[i: src.index("return", i)]
    assert "seat_note(seat, spin_ms=spin_ms, pull_ms=(t5 - t1) * 1000.0" in blk
    rd = inspect.getsource(fx.FormhpExchangeV2._compact_read)
    assert 'pf.seat_note(seat, hit_rows=float(n), dense_rows=float(c))' in rd
    assert "perf_counter" not in rd.split("pf = self.pfpy")[1]                  # no clock added for the measurement


def test_one_line_per_round_names_rows_ms_and_us_per_row(tmp_path):
    c, out = _clock(tmp_path, persist=False)
    c.on_round(_round(5))
    assert len(out) == 1 and out[0].startswith("FORMHP-PFSEAT rank=0 round=5 tokens=4096 chunks=48 wall_ms=800.0 ")
    assert f"seat3[{V4}]=rows:31457/196608,share:0.1600" in out[0] and "us_per_row:" in out[0]
    assert "seat0" not in out[0] and "seat1" not in out[0]                      # only the external COMPACT seats
    # a round without hit rows (a decode-like / dense seat): no line, no point
    c.on_round({"round": 6, "tokens": 64, "windows": 48, "chunks": 48, "wall_ms": 50.0, "seat_ms": {2: {"spin_ms": 1.0, "pull_ms": 1.0}}})
    assert len(out) == 1


def test_the_fit_recovers_the_per_row_cost_keeps_the_seed_until_the_gate_and_shows_both(tmp_path):
    c, out = _clock(tmp_path, persist=False)
    rng = np.random.default_rng(3)
    for r in range(8):
        c.on_round(_round(r, tokens=int(rng.integers(1024, 8192)), chunks=int(rng.integers(8, 48)), hit4=float(rng.uniform(0.05, 0.25)), rng=rng, noise=0.02))
    assert c.measured().get("per_class") is None                                # 8 rounds < the gate: the seed stands
    fit_lines = [l for l in out if l.startswith(cc.MARK_PF_FIT)]
    assert fit_lines and "seed 4.68 us/row" in fit_lines[-1] and "REJECT" in fit_lines[-1]
    for r in range(8, 30):
        c.on_round(_round(r, tokens=int(rng.integers(1024, 8192)), chunks=int(rng.integers(8, 48)), hit4=float(rng.uniform(0.05, 0.25)), rng=rng, noise=0.02))
    m = c.measured()["per_class"][V4]
    # the fixture's spin is 0.4 of the host ms and the pull 0.6: the PRICE is now the ARRIVAL LATENCY per hit row (spin + the host's reach time; formhp-classcost-lookup-1107),
    # the legacy spin + pull fit is kept beside it
    assert m["basis"] == "latency" and m["legacy_us_per_row"] == pytest.approx(7.0, rel=0.1) and m["us_per_row"] == pytest.approx(0.4 * 7.0, rel=0.15) and m["t"] >= 3
    assert c.fits[V4].solve()[0] == pytest.approx(120.0, rel=0.3)
    last = [l for l in out if l.startswith(cc.MARK_PF_FIT)][-1]
    assert "seed 4.68 us/row -> fit 7." in last and "PASS" in last


def test_a_flat_or_narrow_prefill_is_rejected_not_written_as_measured(tmp_path):
    c, out = _clock(tmp_path)
    for r in range(30):   # the same tokens and hit rate every round: no spread -> cannot tell the fixed part from the per-row part
        c.on_round(_round(r))
    assert "per_class" not in c.measured()
    assert "per_class" not in cc.read_prefill("k")                               # only the chunk rate (evidence-gated) is stored


def test_share_round_period_and_chunk_rate_are_measured_from_the_evidence_only(tmp_path):
    c, out = _clock(tmp_path, persist=False)
    for r in range(8):
        c.on_round(_round(r, tokens=4096, wall=620.0))
    m = c.measured()
    assert m["tok_s"] == pytest.approx(4096 / 0.62, rel=1e-6) and "share" not in m      # no decode evidence yet
    c.on_decode(0.0425 * 16 * 4, 64)                                                   # 4 sampled gaps of 16 rounds at 42.5 ms
    m = c.measured()
    assert m["round_us"] == pytest.approx(42500.0) and m["share"] == pytest.approx(8 * 0.62 / (8 * 0.62 + 0.0425 * 64), rel=1e-6)


def test_seat_hits_hands_the_sampled_decode_busy_time_and_ignores_idle_gaps(monkeypatch):
    rec = cc.SeatHits((1, 2, 4, 5), layers=48, every=4, emit=lambda s: None)
    rec.side = False
    got = []
    rec.decode_cbs.append(lambda busy, n: got.append((busy, n)))
    t = [100.0]
    monkeypatch.setattr(cc.time, "perf_counter", lambda: t[0])
    heat = np.zeros((48, 512), np.int64)
    tier = np.zeros((48, 512), np.uint8)
    for i in range(1, 17):
        t[0] += 0.0425
        rec.on_rows(heat, tier)
    assert [n for _b, n in got] == [4, 4, 4] and all(b == pytest.approx(0.0425 * 4) for b, _n in got)     # the first sample has no predecessor
    t[0] += 30.0                                                                       # an idle minute / a prefill: not decode busy time
    for _ in range(4):
        t[0] += 0.0425
        rec.on_rows(heat, tier)
    assert len(got) == 3


def test_the_gated_values_are_stored_and_the_next_plan_prices_with_them_explicit_wins(tmp_path, monkeypatch):
    c, out = _clock(tmp_path)
    rng = np.random.default_rng(4)
    for r in range(40):
        c.on_round(_round(r, tokens=int(rng.integers(1024, 8192)), chunks=int(rng.integers(8, 48)), hit4=float(rng.uniform(0.05, 0.25)), rng=rng, noise=0.02, wall=620.0))
    c.on_decode(0.0425 * 16 * 8, 128)
    c.rounds = 40 - (40 % cc.PF_FIT_EVERY) + cc.PF_FIT_EVERY - 1
    c.on_round(_round(99, tokens=4096, wall=620.0, rng=rng, noise=0.02))               # the next fit event writes the store
    st = cc.read_prefill("k")
    assert st["per_class"][V4]["legacy_us_per_row"] == pytest.approx(7.0, rel=0.15) and st["per_class"][V4]["us_per_row"] == pytest.approx(0.4 * 7.0, rel=0.15) and st["share"] > 0 and st["tok_s"] > 0 and st["round_us"] == pytest.approx(42500.0)
    cards = _cards()
    price = cc.prefill_price_for(cards, 2, hidden=H, top_k=K, chunk_tokens=4096, key="k")
    # nemochonk-1220 v11: the compact x4 is priced by its stored ROUND surcharge, not per hit row (the per-row fit stays in the store)
    assert price.us_per_row == [None, None] and price.surcharge_ms[1] == pytest.approx(st["round_surcharge"][V4]["marg_ms"])
    assert price.seed_us_per_row[1] == pytest.approx(BYTES_ROW / 3300.0)                # the seed stays shown
    assert price.src["share"] == "measured" and price.src["round"] == "measured" and "compact seats [3]: measured round surcharge" in price.src["rows"]
    d = price.describe()
    assert "[measured]" in d and "[seed 4.68 us/row" not in d and "seed [None, 4.68]" in d
    other = cc.prefill_price_for(cards, 2, hidden=H, top_k=K, chunk_tokens=4096, key="other")       # another plan key: nothing measured
    assert other is None                                                                 # v11: the link seed is no price any more
    monkeypatch.setenv(cc.ENV_PF_SHARE, "0.4")                                           # explicit beats measured
    assert cc.prefill_price_for(cards, 2, hidden=H, top_k=K, chunk_tokens=4096, key="k").src["share"] == "explicit"
    # the seed writer of the class costs keeps the stored prefill block
    assert cc.write_seed("k", {V16: {"fixed_us": 1.0, "per_us": 8.5, "unit": "lookups"}}) and cc.read_prefill("k")["per_class"][V4]["us_per_row"] > 0


def test_the_feature_effect_carries_seed_against_fit(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, float(v))))
    c, out = _clock(tmp_path, persist=False)
    rng = np.random.default_rng(5)
    for r in range(32):
        c.on_round(_round(r, tokens=int(rng.integers(1024, 8192)), chunks=int(rng.integers(8, 48)), hit4=float(rng.uniform(0.05, 0.25)), rng=rng, noise=0.02))
    keys = {k for n, k, _v in seen if n == "class-balance"}
    assert {"prefill_seat3_us_per_row_seed", "prefill_seat3_us_per_row_fit", "prefill_seat3_ms_per_chunk_window"} <= keys
    d = {k: v for n, k, v in seen}
    assert d["prefill_seat3_us_per_row_seed"] == pytest.approx(BYTES_ROW / 3300.0) and d["prefill_seat3_us_per_row_fit"] == pytest.approx(7.0, rel=0.15)


def test_attach_wires_the_clock_with_external_cards_only(monkeypatch, caplog):
    import types

    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    obs = types.SimpleNamespace(seat_hits=None, class_fit=None, prefill_clock=None)
    ins = types.SimpleNamespace(external_cards=2, budgets_mib=(32607, 20480, 20480, 14500, 14500), model_dir="", top_k=10, hidden_size=2560)
    boot = types.SimpleNamespace(inputs=ins, layer_plan=None, num_layers=48)
    with caplog.at_level("INFO"):
        rec = fc.attach_seat_hits(obs, boot)
    try:
        assert obs.prefill_clock is not None and obs.prefill_clock.on_round in pp.ROUND_LISTENERS and obs.prefill_clock.on_decode in rec.decode_cbs
        assert any("FORMHP-PFSEAT ON" in r.getMessage() for r in caplog.records)
    finally:
        obs.prefill_clock.detach()
    obs3 = types.SimpleNamespace(seat_hits=None, class_fit=None, prefill_clock=None)
    assert fc.attach_seat_hits(obs3, types.SimpleNamespace(inputs=types.SimpleNamespace(external_cards=0, budgets_mib=(1, 2, 3)))) is None
    assert obs3.prefill_clock is None and not pp.ROUND_LISTENERS
