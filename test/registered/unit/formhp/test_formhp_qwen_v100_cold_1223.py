# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223: a partner card without the cold ring's kernel is not part of the cold split.

THE METAL (23.12., the first Qwen boot behind nemochonk-1219 e27, whose pinned reserve rows turned the shared cold file ON -- in December it held only host-only rows and the share was
off on every rank): ``FORMHP-PEERCOLD FALLBACK host card=3 ... No module named 'sgl_kernel'``. Card 3, a V100, was dealt 2340 of the 3237 cold experts of a 5248-token pass
(``cold_share_pct=72.3``), copied and converted 6.2 GB, computed none (``cold_compute_ms=0.0``, which made it the fastest card for the next split), and the host computed them again. Both V100s
ran their prefill windows eager, also card 4, a compact seat that never gets a cold row: the recorded pieces give way to an ACTIVE share.

  * the cards without the kernel come from the boot's card description, the rule of the prefill relief;
  * the host deals them nothing, whatever their board row says, and every row goes to exactly one of the others;
  * such a card builds no ring, publishes its memory on the same board, and its windows are served by the recorded pieces while the share is active;
  * a boot of Marlin cards alone is as before."""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_peer_pfgraph_1110 as T  # noqa: E402
import test_formhp_peercold_1026 as pc26  # noqa: E402
import test_formhp_prefill_stream_1026 as ps  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

#: the Qwen boot's own description (23.12., FLLIPER_FORMHP_PEER_CARDS)
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")
ROWS, WORLD = 40, 5


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)


def _exchange(rank, compact=(4,)):
    g = types.SimpleNamespace(layers_per_round=1, seat_of=lambda r: int(r) - 1, prefill_sub_chunk_rows=2048, hidden_size=64, peers=(1, 2, 3, 4))
    return types.SimpleNamespace(geometry=g, rank=rank, compact_peers=tuple(compact))


def _share():
    arenas = {0: ps.arena(ROWS)}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas, n_cards=WORLD))
    return sh, pc26._place_into(sh, arenas)


def _host(sh, placed, compact=(4,)):
    rt = types.SimpleNamespace(cold_stream=types.SimpleNamespace(arenas=placed, stream_all_min=16), peer_cold=None, cpu_split=None, tier_map=None)
    parts = types.SimpleNamespace(host=types.SimpleNamespace(runtime=rt), peer=None, exchange=_exchange(0, compact), role="host")
    got = fc.attach_peer_cold(parts, sh, use_cuda=False)
    assert got is rt.peer_cold and got is not None
    return got


def _peer(sh, rank):
    peer = types.SimpleNamespace(cold=None, deadline_s=1.0, lanes=None)
    parts = types.SimpleNamespace(host=None, peer=peer, exchange=_exchange(rank), role=f"peer{rank}")
    return peer, fc.attach_peer_cold(parts, sh, use_cuda=False)


def _split(pc, placed, T):
    pc.bal = None                                                                  # the plain split: the caps are what is asked here, both splits read them
    pc.stream_all_host_only = False
    pc.assign(0, 7, None, placed[0], T, stream=True, n_cold=-1)
    return pc.last[0]


def test_the_cards_without_the_kernel_are_the_descriptions(monkeypatch):
    assert fc.cards_without_cold_kernel(4) == {3: "sm70_nvfp4_fp16", 4: "sm70_nvfp4_fp16"}
    monkeypatch.delenv(topo.PEER_CARDS_ENV)
    assert fc.cards_without_cold_kernel(4) == {} == fc.cards_without_cold_kernel(2)


@pytest.mark.parametrize("compact", [(4,), ()])
def test_the_host_deals_them_nothing_even_when_the_board_calls_them_the_fastest(compact):
    sh, placed = _share()
    pc = _host(sh, placed, compact)
    assert pc.no_cold_cards == {3, 4}
    for c, cet in ((1, 1e-3), (2, 1e-3), (3, 1e-9), (4, 1e-9)):                    # what the metal's board said: no compute time at all on card 3
        sh.stats[c, PC.ST_VALID], sh.stats[c, PC.ST_CAP], sh.stats[c, PC.ST_CET] = 1.0, 64.0, cet
        sh.stats[c, PC.ST_H2D] = sh.stats[c, PC.ST_CONV] = 1e-3
    split = _split(pc, placed, 2048)
    assert split[3] == [] == split[4]
    assert sorted(r for c in (0, 1, 2) for r in split[c]) == list(range(ROWS)) and split[1] and split[2]
    own = sh.owners[0, 1:1 + ROWS].tolist()
    assert set(own) <= {0, 1, 2}
    pc.no_cold_cards = frozenset({4})                                              # the state of the metal: the card that computes nothing gets the most
    pc._predicted.clear()
    pc._pre.clear()
    was = _split(pc, placed, 2048)
    assert len(was[3]) > len(was[1])


def test_such_a_card_builds_no_ring_and_keeps_its_place_on_the_memory_board(monkeypatch):
    sh, placed = _share()
    _host(sh, placed)
    boards = []
    monkeypatch.setattr(fc, "attach_vram_board", lambda parts, board, *, use_cuda: boards.append((parts.role, board is sh)) or True)
    for rank in (3, 4):
        peer, got = _peer(sh, rank)
        assert got is None and peer.cold is None
    assert boards == [("peer3", True), ("peer4", True)]
    peer, got = _peer(sh, 1)
    assert isinstance(got, PC.PeerColdExecutor) and peer.cold is got and len(boards) == 2


def test_its_prefill_windows_are_served_by_the_recorded_pieces_while_the_share_is_active(monkeypatch):
    sh, placed = _share()
    _host(sh, placed)
    assert sh.active
    monkeypatch.setattr(fc, "attach_vram_board", lambda *a, **k: True)
    peer, _none = _peer(sh, 3)
    pieces, pf, _experts, ex, rt, *_rest = T.make(monkeypatch, cold=peer.cold)
    assert T.window(pieces, pf, ex, rt, T.rand_chunks([300], seed=2)) == 300
    assert pieces.take_eager_cause() is None and pieces.pfg.stats["eager_prefill"] == 0
    pieces, pf, _experts, ex, rt, *_rest = T.make(monkeypatch, cold=types.SimpleNamespace(share=sh))          # a card with a ring: eager, named (as before)
    assert T.window(pieces, pf, ex, rt, T.rand_chunks([300], seed=2)) is None
    assert pieces.take_eager_cause()[0] == "prefill_defect:cold_share"


def test_a_boot_of_marlin_cards_is_as_before(monkeypatch):
    monkeypatch.delenv(topo.PEER_CARDS_ENV)
    sh, placed = _share()
    pc = _host(sh, placed, ())
    assert pc.no_cold_cards == frozenset()
    for rank in (1, 2, 3, 4):
        assert isinstance(_peer(sh, rank)[1], PC.PeerColdExecutor)
    split = _split(pc, placed, 2048)
    assert all(split[c] for c in (1, 2, 3, 4))
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)                                 # a compact seat stays out for its own reason, whatever its kernel
    sh, placed = _share()
    assert _host(sh, placed, (2,)).no_cold_cards == {2, 3, 4}
