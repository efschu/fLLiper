# SPDX-License-Identifier: Apache-2.0
"""(369) formhp-pfrelief-phaseblock-1129: a partner card's relief block goes back when a PF2b stage is built on the card.

THE METAL (boot ..._a90047b8b1_1129_170818.D.log, image Z1E14 = the main line's prefill relief taken into the PF2b line). A 3080 lands its share of
the relieved experts in a block of 96 slots (253 MiB) it keeps for the process. With the block standing the cards entered the first PF2b episode
253 MiB short: "FORMHP-VRAMBOSS KONTO card=1 pf2b episode 1 gebucht: ... frei=679" (Z1E13, the same chain without the relief: "frei=1005"), and in
the first block of the stage pass, twice on each 3080: "FORMHP-VRAMLEDGER OOM rank=1 card=1 role=peer tried 642 MiB with 505 MiB free
(torch allocated 20055) ... the allocation above was not booked by the plan -- find it, book it".

The normal
prefill's block and the PF2b stage never work at the same time: the block goes before the stage takes its room, the next relieved window lands again.

Pinned (CPU, the harness of test_formhp_pf_relief_1121): the release drops the block, the lookup tables and a share loaded ahead; the round after it
lands into a new block and still sums to the dense reference; no release under a window this card is computing; no block = nothing; the module call
reaches every executor of the process and forgets dead ones; the stage build asks before its first step."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import gc
import inspect

import pytest

import formhp_wp11_kit as kit
from flliper.srt import formhp_pf2b_stagesvc as svc
from flliper.srt.layers.moe import formhp_pf_relief as pr

from test_formhp_pf_relief_1121 import CODE, COUNTS, X4, _arenas, _geo, _run_round, _step2, _tier_map4


@pytest.fixture(autouse=True)
def _peers():
    pr._PEERS.clear()
    yield
    pr._PEERS.clear()


def _ran_once():
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    rl, peers, table, store = _step2(tmap)
    assert all(rp.tick() for rp in peers.values())
    _run_round(geo, tmap, arenas, rl, round_no=4, peers_rl=peers)
    assert all(rp.lander.block is not None for rp in peers.values()), "the harness' cards hold no block after a relieved round"
    return tmap, geo, arenas, rl, peers, store


def test_metal_the_block_goes_and_the_next_round_lands_again_with_the_right_sum(caplog):
    tmap, geo, arenas, rl, peers, store = _ran_once()
    w0 = {r: rp.stats["windows"] for r, rp in peers.items()}
    with caplog.at_level("INFO"):
        n, mib = pr.release_blocks("a PF2b stage is built on this card (episode 1)")
    assert n == 2, "both partner executors of the process give their block back"
    for rp in peers.values():
        assert rp.lander.block is None and rp._luts == {} and rp._staged is None and rp.stats["block_released"] == 1
    assert caplog.text.count("the relief block (4 slots") == 2 and "episode 1" in caplog.text
    assert pr.release_blocks() == (0, 0.0), "nothing is left to release"
    # the normal prefill after the episode: the cards land into a NEW block, the sums are the dense reference (_run_round holds them)
    _run_round(geo, tmap, arenas, rl, round_no=5, peers_rl=peers)
    assert all(rp.lander.block is not None and rp.stats["windows"] > w0[r] for r, rp in peers.items())
    assert rl.stats["experts"] == 2 * COUNTS[CODE[X4]] * kit.L and store.busy == 0


def test_no_release_under_a_window_this_card_is_computing():
    """DANGER DIRECTION: ``apply`` reads the block; a release between ``begin`` and ``end_window`` would take it from under the window."""
    tmap, geo, arenas, rl, peers, store = _ran_once()
    rp = peers[1]
    blk = rp.lander.block
    rp._open = (9, 0)
    assert rp.release_block("x") == 0.0 and rp.lander.block is blk and rp.stats["block_busy"] == 1
    rp._open = None
    assert rp.release_block("x") > 0.0 and rp.lander.block is None


def test_begin_marks_the_window_and_end_window_clears_it():
    tmap, geo, arenas, rl, peers, store = _ran_once()
    assert all(rp._open is None for rp in peers.values()), "a finished round left a window marked open: no block would ever go"
    src_b, src_e = inspect.getsource(pr.PfReliefPeer.begin), inspect.getsource(pr.PfReliefPeer.end_window)
    assert "self._open = (int(round_no), int(layer))" in src_b
    assert src_e.index("self._open = None") < src_e.index("if self.table is None"), "every path of end_window clears the mark"


def test_a_card_without_a_block_and_a_dead_executor_cost_nothing():
    tmap, geo = _tier_map4(), _geo()
    rl, peers, table, store = _step2(tmap)
    assert all(rp.release_block("x") == 0.0 for rp in peers.values()) and pr.release_blocks() == (0, 0.0)
    n0 = len(pr._PEERS)
    assert n0 == 2
    del peers, rl
    gc.collect()
    assert pr.release_blocks() == (0, 0.0) and len(pr._PEERS) == 0, "dead executors stay in the list"


def test_a_raising_executor_does_not_stop_the_others(monkeypatch, caplog):
    tmap, geo, arenas, rl, peers, store = _ran_once()
    monkeypatch.setattr(peers[1], "release_block", lambda why="": (_ for _ in ()).throw(RuntimeError("stream gone")))
    with caplog.at_level("WARNING"):
        n, mib = pr.release_blocks()
    assert n == 1 and peers[2].lander.block is None and peers[1].lander.block is not None
    assert "could not be released (RuntimeError: stream gone)" in caplog.text


def test_the_stage_build_asks_before_its_first_step():
    src = inspect.getsource(svc._build_real)
    i_rel = src.index('step("relief block", _relief_block_back)')
    assert i_rel < src.index('step("boot windows"'), "the block must be back before the stage's first allocation"
    assert "_PRL.release_blocks(" in src and "never a reason to refuse the ARM" in src
