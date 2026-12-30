# SPDX-License-Identifier: Apache-2.0
"""qwen-1224, start 16 (first part): what runs at every start although its switch is off, on the objects the boot builds -- two real partner runtimes served by their real C++ loops
(test_formhp_qwen_seat_rows_real_1223)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_qwen_seat_rows_real_1223 import _env, fabric_window_pointers, pair, sim, world  # noqa: E402,F401

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


@pytest.mark.parametrize("switch", [None, "0"])
def test_a_partner_with_one_recording_of_a_round_replays_that_one(pair, monkeypatch, switch):  # noqa: F811
    """FLLIPER_FORMHP_PEER_BOTH_ROWS unset (v100-1224, a measurement): nothing is recorded twice, whatever the live switch says every round replays the recording there is, and the clock names none."""
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_BOTH_ROWS", raising=False)
    monkeypatch.delenv(pg.ONE_START_ENV, raising=False)
    if switch is not None:
        monkeypatch.setenv(pg.ONE_START_ENV, switch)
    p = pair(True)
    for without in (None, 1, 0):                                                                            # (the card that has no row in this round)
        for cards in p.round(without):
            assert [any(mine) for mine, _, _ in cards] == [without != s for s in (0, 1)]
            assert all(sent == mine and answered == mine for mine, sent, answered in cards)
    for gr in p.gr.values():
        assert gr.both_rows == () and not gr.chain_graphs and gr.one_start_now
        kept = gr.graphs
        try:
            gr.graphs = {p.rows: object()}                                                                  # (a recording needs a card; which one is picked does not)
            assert gr._round_graph(p.rows) is gr.graphs[p.rows]
            gr._follow_one_start()
            assert gr.one_start_now and gr._round_graph(p.rows) is gr.graphs[p.rows]
        finally:
            gr.graphs = kept
        assert gr.clock is None or gr.clock.recording == ""
    assert not p.w.world.errors
