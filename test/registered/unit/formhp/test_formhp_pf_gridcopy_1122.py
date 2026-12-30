# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgridcopy-1122: the request copy of a V100 prefill piece is a GRID of blocks behind a HEAD wait.

Measured (P2B123, f8a37b249b, 22.11., FORMHP-PEER-PFTIME, 14 208-token chunks = 336 pieces of 2048 rows a pass, relief on):
  x16 V100 (a full seat): req 0.9 ms (it never waits for the host), recv 509 ms, expert pass 589 ms, send 275 ms -> own 1376 ms of moe_card 1511 ms.
  The card's own time IS the MoE time of the pass, and a third of it is the request copy: 1.5 ms a piece for 10.5 MiB -- the FULL wait copies with ONE block
  of 256 threads (512 trips of 20 KiB), a copy shaped for a decode request of <= 8 rows.

The piece's wait gets a fourth phase, HEAD (spin + header check, nothing else), and the copy its own kernel with a grid of blocks; the block that completes the
count PF_COPY_DONE raises the request-consumed flag and closes the receive span. Variant ``grid`` is the default where the card has no receiver flush and the
library has the kernel (FLLIPER_PEER_PF_PHASE=full = the one-block copy).

Pinned here, CPU only (host simulation of the very kernel source + the piece harness):
  * HEAD + grid copy leave the same rows, ids, weights and n_dev as the FULL wait -- for every block count and block order, rows 0 .. the bucket;
  * the request-consumed flag is raised by the block that completes the copy's count and not by the HEAD wait (the host may overwrite the slot only
    after every load returned);
  * a whole round (five chunks over two slots, a slow receiver) runs on the grid variant with the protocol checks of the kernel suite;
  * a set abort word: nothing copied, no flag; the contract takes phase 3 and refuses 4;
  * the choice: grid where there is no receiver flush and the library has it, the env forces full / spin / grid, the block count is clamped;
  * the peer's piece body launches HEAD and the copy with the boot's block count.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import ctypes
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_peer_pfgraph_1110 as G
import test_formhp_v100_pfkern_1109 as KT
from flliper.srt.layers.moe import formhp_peer_pfkern as pfk

K = KT.K
HEAD = K["FORMHP_PF_PHASE_HEAD"]
i32, vp = ctypes.c_int32, ctypes.c_void_p


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    lib = KT._build(tmp_path_factory.mktemp("pfgrid"), "libformhp_xchg_sim.so")
    lib.formhp_sim_peer_copy_pf.argtypes = [pfk.PfEndpointC, i32, vp, vp, vp, vp, i32, i32, i32]
    return lib


def _copy(rig, layer, blocks, order=0):
    rig.lib.formhp_sim_peer_copy_pf(rig.ep, layer, rig.h.data_ptr(), rig.ids.data_ptr(), rig.w.data_ptr(), rig.n_dev.data_ptr(), rig.threads, blocks, order)


def _arm(rig, n_chunks=1):
    rig.state[KT.ROUND_W] = 0
    rig.state[KT.ABORT_W] = 0
    rig.pf[K["FORMHP_PF_NCHUNKS"]] = n_chunks
    for t in (rig.h, rig.ids, rig.w):
        t.fill_(7)            # garbage: what the copy does not write must stay


# ----------------------------------------------------------------------------------------------------------------------------------
# the kernels
# ----------------------------------------------------------------------------------------------------------------------------------
def test_the_words_and_the_contract(sim):
    assert pfk.PF_PHASES["head"] == HEAD == 3 and K["FORMHP_PF_COPY_DONE"] == 45 < K["FORMHP_PF_STATE_WORDS"]
    assert not (K["FORMHP_PF_T0"] <= K["FORMHP_PF_COPY_DONE"] < K["FORMHP_PF_T0"] + K["FORMHP_PF_T_WORDS"])      # not a time word: the window's fill leaves it alone
    rig = KT.Rig(sim)
    assert sim.formhp_sim_pf_contract(rig.ep, 0, rig.S, HEAD) == 0
    assert sim.formhp_sim_pf_contract(rig.ep, 0, rig.S, HEAD + 1) == K["FORMHP_PFC_ARG"]


@pytest.mark.parametrize("n", [0, 1, 3, 8])
@pytest.mark.parametrize("blocks,order", [(1, 0), (2, 1), (5, 0), (5, 1), (16, 1)])
def test_head_and_the_grid_copy_leave_what_the_full_wait_leaves(sim, n, blocks, order):
    full, grid = KT.Rig(sim, compact=True), KT.Rig(sim, compact=True)
    for rig in (full, grid):
        _arm(rig)
        rig.write_request(0, 0, 0, 1, 8, n)
    full.wait(0)
    use = grid.use(0, 0, 0)
    grid.wait(0, phase=HEAD)
    assert int(grid.n_dev) == n == int(full.n_dev)
    assert grid.consumed(0) != use                                                   # HEAD: the slot is still the request's
    assert grid.pf_word(K["FORMHP_PF_COPY_DONE"]) == 0 and grid.pf_word(K["FORMHP_PF_T_RECV"]) == 0
    assert torch.equal(grid.h, torch.full_like(grid.h, 7))                           # ... and not one row was copied
    _copy(grid, 0, blocks, order)
    assert grid.pf_word(K["FORMHP_PF_COPY_DONE"]) == blocks and grid.consumed(0) == use == full.consumed(0)
    for a, b in ((full.h, grid.h), (full.ids, grid.ids), (full.w, grid.w)):
        assert torch.equal(a, b)                                                     # the n rows, and the garbage behind them untouched
    assert grid.pf_word(K["FORMHP_PF_T_RECV"]) > 0 and grid.pf_word(K["FORMHP_PF_T_MARK"]) > 0
    grid.out32.fill_(1.0)
    grid.put(0)
    assert grid.verdict() is None and grid.pf_word(K["FORMHP_PF_PIECES"]) == 1


def test_the_consumed_flag_is_raised_by_the_block_that_completes_the_count(sim):
    """The slot stays the request's until the count of finished blocks reaches the grid's size: a grid of three raises once, at three; a count that never
    lands on the grid's size (as long as a block is still out) raises nothing and does not close the receive span."""
    rig = KT.Rig(sim)
    _arm(rig)
    rig.write_request(0, 0, 0, 1, 8, 8)
    use = rig.use(0, 0, 0)
    rig.wait(0, phase=HEAD)
    assert rig.consumed(0) != use
    _copy(rig, 0, 3, order=1)
    assert rig.pf_word(K["FORMHP_PF_COPY_DONE"]) == 3 and rig.consumed(0) == use
    rig2 = KT.Rig(sim)
    _arm(rig2)
    rig2.write_request(0, 0, 0, 1, 8, 8)
    rig2.wait(0, phase=HEAD)
    before = rig2.consumed(0)
    rig2.pf[K["FORMHP_PF_COPY_DONE"]] = 5                                              # the count passes 3 without ever being 3: no block is "the last"
    _copy(rig2, 0, 3)
    assert rig2.pf_word(K["FORMHP_PF_COPY_DONE"]) == 8 and rig2.consumed(0) == before != rig2.use(0, 0, 0)
    assert rig2.pf_word(K["FORMHP_PF_T_RECV"]) == 0
    # the HEAD wait zeroes the count for ITS piece: a count left over by an earlier piece never ends the next one early
    rig3 = KT.Rig(sim)
    _arm(rig3)
    rig3.pf[K["FORMHP_PF_COPY_DONE"]] = 2
    rig3.write_request(0, 0, 0, 1, 8, 8)
    rig3.wait(0, phase=HEAD)
    assert rig3.pf_word(K["FORMHP_PF_COPY_DONE"]) == 0


def test_a_set_abort_copies_nothing_and_raises_no_flag(sim):
    rig = KT.Rig(sim)
    _arm(rig)
    rig.write_request(0, 0, 0, 1, 8, 8)
    rig.state[KT.ABORT_W] = 1 << 56
    before = rig.consumed(0)
    rig.wait(0, phase=HEAD)
    assert int(rig.n_dev) == 0
    _copy(rig, 0, 4)
    assert torch.equal(rig.h, torch.full_like(rig.h, 7)) and rig.consumed(0) == before and rig.pf_word(K["FORMHP_PF_COPY_DONE"]) == 4


@pytest.mark.parametrize("blocks", [1, 3, 8])
def test_a_whole_round_runs_on_the_grid_variant(sim, blocks):
    """The kernel suite's round (five chunks over two slots, three layers; sender, receiver and the pass thread; every partial checked against the request)
    with the wait replaced by HEAD + grid copy -- and a slow receiver, so the credit and the slot reuse are exercised."""
    rig = KT.Rig(sim, D=2, L=3, deadline_ms=3000)
    full_wait = rig.wait

    def wait(layer, B=None, phase=0):
        assert phase == 0
        full_wait(layer, B, HEAD)
        _copy(rig, layer, blocks, order=layer & 1)

    rig.wait = wait
    rig.run_round(0, [(8, 8), (8, 3), (8, 0), (8, 8), (5, 5)], recv_delay=0.005)
    assert rig.verdict() is None
    assert rig.pf_word(K["FORMHP_PF_PIECES"]) == 15 and rig.pf_word(K["FORMHP_PF_WINDOWS"]) == 3
    rig.run_round(1, [(8, 8)] * 3)
    assert rig.verdict() is None and rig.pf_word(K["FORMHP_PF_PIECES"]) == 24


# ----------------------------------------------------------------------------------------------------------------------------------
# the choice and the piece body
# ----------------------------------------------------------------------------------------------------------------------------------
def test_the_variant_is_grid_where_the_card_has_no_receiver_flush_and_the_library_has_the_copy(monkeypatch):
    monkeypatch.delenv(pfk.PF_PHASE_ENV, raising=False)
    monkeypatch.delenv(pfk.PF_PHASE_ENV_ALIAS, raising=False)
    v, why = pfk.phase_choice(can_flush=False, has_grid=True)
    assert v == "grid" and "grid of blocks" in why and "FLLIPER_PEER_PF_PHASE=full" in why
    assert pfk.phase_choice(can_flush=False, has_grid=False)[0] == "full"            # an older library: as before
    assert pfk.phase_choice(can_flush=True, has_grid=True)[0] == "spin"              # the receiver flush keeps its two kernels around the memop
    assert pfk.phase_choice(env="full", can_flush=False, has_grid=True)[0] == "full"
    assert pfk.phase_choice(env="grid", can_flush=True, has_grid=True)[0] == "grid"
    v, why = pfk.phase_choice(env="grid", can_flush=False, has_grid=False)
    assert v == "full" and "no grid copy" in why                                     # asked for, not there: named, never silently
    assert pfk.copy_blocks(env="") == 64 and pfk.copy_blocks(env="8") == 8 and pfk.copy_blocks(env="0") == 1 and pfk.copy_blocks(env="x") == 64
    assert pfk.copy_blocks(env="4096", K={"FORMHP_PF_COPY_BLOCKS_MAX": 128}) == 128 == K["FORMHP_PF_COPY_BLOCKS_MAX"]


def test_the_piece_body_launches_head_and_the_copy_with_the_boots_block_count(monkeypatch):
    pieces, pf, _experts, ex, rt, _gr, _logs, *_ = G.make(monkeypatch)
    copies = []
    pf.copy_pf = lambda ep, L, h, ids, w, n_dev, blocks, st: copies.append((L, int(h.shape[0]), int(blocks)))
    pieces.variant, pieces.copy_blocks = "grid", 48
    S = 2048
    pf.wire = G.Wire(G.rand_chunks([S] * 3))
    pf.log.clear()
    pf.partials.clear()
    rt._cursor.round = 3
    rt._cursor.next_layer = 0
    ex.header = (G.pg.seq_of(3, 0, G.LAYERS), 0, 3, S)
    pieces.gr.state.d_state[G.ST_ABORT] = G.pg.soft_word(G.pg.SOFT_CHUNKS, 99)
    assert pieces.serve_window(rt) == 3 * S
    waits = [e for e in pf.log if e[0] == "wait"]
    assert len(waits) == 3 * G.LAYERS and all(e[3] == HEAD for e in waits)           # every piece waits with HEAD ...
    assert copies == [(L, S, 48) for L in range(G.LAYERS) for _k in range(3)]        # ... and copies behind it, layer-major, with the boot's blocks
    assert len(pf.partials) == 3 * G.LAYERS
