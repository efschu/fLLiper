# SPDX-License-Identifier: Apache-2.0
"""qwen-1226: what a 3080's recorded prompt pieces take is counted for the plan from what will be recorded, not written down as a figure.

The capture's measurement comes behind the plan. A fixed 60 MiB stood against 58, 68, 76 and 86 MiB in four starts; on e1d660cac9 both 3080s were 26 MiB over their line at every wide pass, and the line that says so read as if
the passes had been cut. Held here: the count's parts are the module's own (static buffers, the widest piece's pool), it covers every start measured and hardly more, it grows with layers, rows and hidden size, the capture says
both figures where it took more, and the SHORT line says whether a pass was cut."""
from __future__ import annotations

import dataclasses
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_peer_pfgraph_1110 as P  # noqa: E402
from flliper.srt import formhp_model_geometry as fmg  # noqa: E402
from flliper.srt import formhp_peer_pfgraph as PFG  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB = 1 << 20
QWEN = dataclasses.replace(fmg.SEED, hidden=2560, num_layers=48, num_experts=512, top_k=10, act_bytes=2)
MEASURED = (58, 68, 76, 86)                                      # MiB a card, "booked in the card ledger", four starts
TIERS = 6                                                        # the 5090, two 3080s, two V100s, the CPU


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PFGRAPH", raising=False)


def test_it_covers_every_start_measured_and_hardly_more():
    need = fp.peer_pf_pieces_seed_mib(QWEN)
    assert max(MEASURED) <= need <= max(MEASURED) + 4, need


def test_the_static_buffers_are_the_pieces_own(monkeypatch):
    pieces = P.make(monkeypatch, g=P.geometry(hidden_size=2560, top_k=10), build_only=True)[0]
    n, tiers, experts = 2048 * 10, 4, 16                          # (the stand-in's tiers and experts)
    small = 2048 * 4 + 4 + 4 * tiers + 4 + 8 * int(pieces.K["FORMHP_PF_STATE_WORDS"]) + 4 * experts * (2 + 3 * tiers)
    assert pieces.static_bytes == 2048 * 2560 * 2 + n * (4 + 4 + 4 + 1 + 2 + 4 + 8 * tiers) + small
    assert fp.PEER_PF_LOOKUP_BYTES == 4 + 4 + 4 + 1 + 2 + 4 + 8 * TIERS


def test_the_pool_is_the_widest_pieces_and_the_rest_goes_by_their_number():
    static = 2048 * 2560 * 2 + 2048 * 10 * fp.PEER_PF_LOOKUP_BYTES + 4 * 2048 + 4 * 512
    pool = PFG.pool_estimate_mib(2048, 2560, 10)
    assert abs(fp.peer_pf_pieces_seed_mib(QWEN) - (static / MIB + pool + 240 * fp.PEER_PF_PIECE_EXEC_MIB)) <= 2
    half = dataclasses.replace(QWEN, num_layers=24)
    assert fp.peer_pf_pieces_seed_mib(QWEN) - fp.peer_pf_pieces_seed_mib(half) == pytest.approx(120 * fp.PEER_PF_PIECE_EXEC_MIB, abs=1)
    assert fp.peer_pf_pieces_seed_mib(QWEN) > fp.peer_pf_pieces_seed_mib(QWEN, sub_chunk_rows=1024) and fp.peer_pf_pieces_seed_mib(dataclasses.replace(QWEN, hidden=4096)) > fp.peer_pf_pieces_seed_mib(QWEN)


def test_plan_and_ledger_take_it_for_the_model_that_starts(monkeypatch):
    big = dataclasses.replace(QWEN, hidden=5120)
    more = fp.peer_pf_pieces_seed_mib(big) - fp.peer_pf_pieces_seed_mib(QWEN)
    rest = lambda geo: fp.peer_runtime_measured_mib(geo) - fp.peer_prefill_transient_mib_for(geo) - fp.peer_cold_ring_mib(geo)  # noqa: E731
    assert more > 5 and rest(big) - rest(QWEN) == pytest.approx(more)
    monkeypatch.setattr(fmg, "_BOOT_GEO", big)
    pieces = fp.v100_rank_graph_extra_mib(64)[fp.V100_RANK_PIECES_ITEM]
    assert pieces == pytest.approx(fp.V100_RANK_PF_PIECES_MIB - fp.peer_pf_pieces_seed_mib(big), abs=1), "a V100's own post is what lies beyond this one"


@pytest.mark.parametrize("planned, says", [(60.0, True), (105.0, False), (200.0, False)])
def test_the_capture_says_both_figures_where_it_took_more_than_planned(monkeypatch, planned, says):
    led = types.SimpleNamespace(entries={fp.PEER_PF_PIECES_ITEM: types.SimpleNamespace(mib=planned)}, booked=[], release=lambda n: None)
    led.book = lambda name, mib, phase="serve", source="": led.booked.append((name, mib))
    pieces, _pf, _x, _ex, _rt, _gr, logs, _led = P.make(monkeypatch, ledger=led, build_only=True)
    pieces.pfg.static_mib, pieces.pfg.pool_mib = 12, 74
    pieces._book()
    said = [x for x in logs if "MORE THAN PLANNED" in x]
    assert led.booked == [(fp.PEER_PF_PIECES_ITEM, 86.0)] and bool(said) == says
    if says:
        assert "took 86 MiB (static buffers 12 + pool growth 74)" in said[0] and "the plan had 60" in said[0] and "26 MiB over its line" in said[0]


def test_a_v100s_two_posts_are_one_plan(monkeypatch):
    led = types.SimpleNamespace(entries={fp.PEER_PF_PIECES_ITEM: types.SimpleNamespace(mib=87.0), fp.V100_RANK_PIECES_ITEM: types.SimpleNamespace(mib=161.0), "experts": types.SimpleNamespace(mib=9000.0)})
    assert PFG.PeerPfPieces._planned_mib(led) == 248.0 and PFG.PeerPfPieces._planned_mib(types.SimpleNamespace()) is None


@pytest.mark.parametrize("runs, says", [(3392, "it computes the pass at its full width all the same (3392 rows), 353 MiB stay free"), (1024, "the pass is cut to 1024 of 3392 rows")])
def test_the_short_line_says_whether_a_pass_was_cut(monkeypatch, caplog, runs, says):
    monkeypatch.setitem(pv._SHORT_SAID, "n", 0)
    with caplog.at_level(logging.WARNING, logger=pv.logger.name):
        pv._short_say(1, runs, 3392, 516.0, 8.0, 155.0 / 2048, 2048, 400.0)
    assert "lacks 47 MiB above the hard line" in caplog.text and says in caplog.text and "rows a pass" not in caplog.text
