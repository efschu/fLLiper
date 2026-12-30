# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (3): the RAW landing of the buffer-swap lane -- a record into a row, nothing booked.

A layer-bound PF2b episode needs the experts of a stage card's OWN layers on that card. A 3080's arena is laid out per layer (128..145 rows each), so
the room for them is the rows of the layers the card does not compute: for the episode such a row carries an expert of another layer (the card's
episode pool), and before the first decode round after the episode its own expert is put back. The decode's tables never change -- so the landing
must book NOTHING: the row must not become a ready copy of ``(layer, expert)`` a switch could flip to. Same lane, same writer, same scale gate as
the heat exchange's load. CPU only.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402

REC = 16          # bytes of one toy record
ROWS = 6


def _rig(monkeypatch, n_layers=3, bad=()):
    """A 3080's loader over toy arena blocks: one uint8 [ROWS, REC] field per layer, ``land_records`` writes the record bytes into the row."""
    blocks = [SimpleNamespace(name=f"L{l}", w=torch.zeros(ROWS, REC, dtype=torch.uint8), gs13=torch.zeros(ROWS), gs2=torch.zeros(ROWS))
              for l in range(n_layers)]
    monkeypatch.setattr(SC, "record_land_plan", lambda block, codec: (["plan"], torch.device("cpu")))

    def land(block, plan, recs, addrs, codec):
        for rec, a in zip(recs, addrs):
            block.w[int(a)].copy_(torch.as_tensor(rec)[:REC])
        return REC * len(recs)

    monkeypatch.setattr(SC, "land_records", land)

    def gate(rows, what):
        if (rows[0][2].split()[0], rows[0][1]) in {(f"layer={l}", r) for l, r in bad}:
            raise SC.ScaleNonfiniteError("nan")
        return 2

    monkeypatch.setattr(SC, "tensor_rows_scale_gate", gate)
    data = SimpleNamespace(arenas=SimpleNamespace(blocks=blocks), mailbox=SimpleNamespace(codec=SimpleNamespace()), _flip_ev=None, _shadow={}, _shadow_at={})
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 16) // 8, np.int64), 1, 16, create=True)
    # the shared ring: record k = REC bytes of value k + 1 at offset k * REC
    ring = torch.cat([torch.full((REC,), k + 1, dtype=torch.uint8) for k in range(12)])
    pl = BP.PeerBufferLoader(data, board, 0, ring, stream=None)
    return SimpleNamespace(pl=pl, data=data, board=board, blocks=blocks, ring=ring)


def _run(r):
    r.pl.at_round()
    r.pl.at_round()


def test_a_raw_landing_writes_the_row_and_books_nothing(monkeypatch):
    r = _rig(monkeypatch)
    # record 4 is an expert of ANOTHER layer (say layer 0, expert 77): it lands in row 3 of layer 2's arena
    s = r.board.post(0, [(2, 77, 3, LN.RING_MARLIN_RAW, 4 * REC, REC, 9)])
    _run(r)
    assert r.board.status(0, s[0]) == (LN.DONE, 0)
    assert r.blocks[2].w[3].tolist() == [5] * REC and int(r.blocks[2].w.sum()) == 5 * REC          # that row, nothing else
    assert r.data._shadow == {} and r.data._shadow_at == {}, "a raw landing must not make the row a copy of (layer, expert)"
    assert r.pl.raw_done == 1


def test_a_buffer_swap_load_beside_it_still_books_its_row(monkeypatch):
    r = _rig(monkeypatch)
    s = r.board.post(0, [(1, 40, 2, LN.RING_MARLIN, 0, REC, 1), (1, 41, 5, LN.RING_MARLIN_RAW, REC, REC, 2)])
    _run(r)
    assert [r.board.status(0, x)[0] for x in s] == [LN.DONE, LN.DONE]
    assert r.data._shadow == {(1, 40): 2} and r.data._shadow_at == {(1, 2): 40} and r.pl.raw_done == 1


def test_a_shadow_copy_on_the_row_leaves_the_book_when_a_raw_landing_overwrites_it(monkeypatch):
    r = _rig(monkeypatch)
    s0 = r.board.post(0, [(1, 40, 2, LN.RING_MARLIN, 0, REC, 1), (1, 41, 4, LN.RING_MARLIN, REC, REC, 1)])
    _run(r)
    assert r.data._shadow == {(1, 40): 2, (1, 41): 4}
    s1 = r.board.post(0, [(1, 300, 2, LN.RING_MARLIN_RAW, 7 * REC, REC, 2)])
    _run(r)
    assert r.board.status(0, s1[0])[0] == LN.DONE and r.blocks[1].w[2].tolist() == [8] * REC
    assert r.data._shadow == {(1, 41): 4} and r.data._shadow_at == {(1, 4): 41}, "the overwritten shadow stayed in the book"
    assert all(r.board.status(0, x)[0] == LN.DONE for x in s0)


def test_fill_for_the_episode_then_put_back_the_row_is_what_it_was_and_no_book_changed(monkeypatch):
    """The episode's two halves on one row: layer 2's row 1 holds its own expert (record 2), is filled with an expert of another layer (record 9)
    and gets its own record back -- byte for byte what it was, with the tables' view (here: the shadow book) untouched throughout."""
    r = _rig(monkeypatch)
    r.blocks[2].w[1].copy_(r.ring[2 * REC: 3 * REC])              # the decode's content of the row
    before = r.blocks[2].w.clone()
    s = r.board.post(0, [(2, 500, 1, LN.RING_MARLIN_RAW, 9 * REC, REC, 3)])
    _run(r)
    assert r.blocks[2].w[1].tolist() == [10] * REC and r.board.status(0, s[0])[0] == LN.DONE
    s = r.board.post(0, [(2, 12, 1, LN.RING_MARLIN_RAW, 2 * REC, REC, 4)])
    _run(r)
    assert r.board.status(0, s[0])[0] == LN.DONE and torch.equal(r.blocks[2].w, before)
    assert r.data._shadow == {} and r.data._shadow_at == {} and r.pl.raw_done == 2


def test_the_scale_gate_judges_a_raw_landing_like_any_other(monkeypatch):
    r = _rig(monkeypatch, bad={(0, 4)})
    s = r.board.post(0, [(0, 9, 4, LN.RING_MARLIN_RAW, 0, REC, 1), (0, 9, 5, LN.RING_MARLIN_RAW, 0, REC, 1)])
    _run(r)
    assert r.board.status(0, s[0]) == (LN.FAIL, LN.AUX_GATE) and r.board.status(0, s[1]) == (LN.DONE, 0) and r.pl.raw_done == 1


def test_a_record_outside_the_ring_fails_by_name(monkeypatch):
    r = _rig(monkeypatch)
    s = r.board.post(0, [(0, 9, 0, LN.RING_MARLIN_RAW, len(r.ring) - 4, REC, 1)])
    _run(r)
    assert r.board.status(0, s[0]) == (LN.FAIL, LN.AUX_RING) and int(r.blocks[0].w.sum()) == 0


def test_a_v100_has_no_raw_marlin_landing():
    """The V100 computes another format: its pool comes from the 1Cat form (not built here) -- a raw Marlin command is refused by name, never landed."""
    calls = []
    ing = SimpleNamespace(dev="cpu", ingest_form=lambda L, e, rec, slot, stream: calls.append((L, e, slot)) or slot)
    fields = [{"name": "w13", "dtype": "uint8", "shape": [2, 8], "offset": 0, "nbytes": 16}]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 8) // 8, np.int64), 4, 8, create=True)
    vl = BP.V100BufferLoader(ing, fields, board, 3, torch.zeros(256, dtype=torch.uint8))
    s = board.post(3, [(10, 300, 5, LN.RING_MARLIN_RAW, 0, 16, 1)])
    vl.at_round()
    vl.at_round()
    assert calls == [] and board.status(3, s[0]) == (LN.FAIL, LN.AUX_RING)


def test_the_three_ring_ids_are_distinct_words_on_the_lane():
    assert len({LN.RING_MARLIN, LN.RING_ONECAT, LN.RING_MARLIN_RAW}) == 3


def test_135_raw_commands_have_their_own_budget_a_poll_the_lanes_own_commands_keep_theirs(monkeypatch):
    """Z1C42 / Z1C47: "FILL ... gib_s=7.5-8.7", "BACK(episode end) ... gib_s=7.0-8.3" on a link that carries 13-14 GB/s -- the card's load
    thread issued 8 commands a poll (the decode round's protection) also for the commands of an episode in which it computes no decode round."""
    monkeypatch.delenv(LN.RAW_ISSUE_ENV, raising=False)

    def rig(n_raw, n_own, order="raw-first"):
        board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 256) // 8, np.int64), 1, 256, create=True)
        landed = []
        lo = LN.SeatLoader(board, 0, {LN.RING_MARLIN: np.zeros(1 << 16, np.uint8), LN.RING_MARLIN_RAW: np.zeros(1 << 16, np.uint8)},
                           lambda l, e, r, src, rid: landed.append(rid), max_issue=8)
        raw = [(1, 100 + i, i, LN.RING_MARLIN_RAW, 0, 16, 1) for i in range(n_raw)]
        own = [(1, 300 + i, i, LN.RING_MARLIN, 0, 16, 1) for i in range(n_own)]
        board.post(0, raw + own if order == "raw-first" else own + raw)
        return lo, landed

    lo, landed = rig(100, 0)
    assert lo.max_issue == 8 and lo.raw_issue == 64
    lo.poll()
    assert len(landed) == 64 and set(landed) == {LN.RING_MARLIN_RAW}, "a poll issues 64 RAW commands, not 8"
    lo.poll()
    assert len(landed) == 100
    # the lane's own commands (the swap's shadows, beside decode rounds) keep the 8 a poll
    lo, landed = rig(0, 40)
    lo.poll()
    assert len(landed) == 8
    # mixed: the own commands in front use the lane's budget; beyond it only RAW commands go on, an own command waits for the next poll
    lo, landed = rig(20, 12, order="own-first")
    lo.poll()
    assert landed == [LN.RING_MARLIN] * 8, "the ninth own command ends the poll: the RAW ones behind it wait (the lane's order is kept)"
    lo.poll()
    assert landed[8:] == [LN.RING_MARLIN] * 4 + [LN.RING_MARLIN_RAW] * 20
    lo, landed = rig(20, 12)
    lo.poll()
    assert landed == [LN.RING_MARLIN_RAW] * 20, "RAW in front: all of them (within 64), then the own ones wait -- the 8 are used up"
    lo.poll()
    assert landed[20:] == [LN.RING_MARLIN] * 8
    # the switch: 0 = the lane's budget for everything, as before
    monkeypatch.setenv(LN.RAW_ISSUE_ENV, "0")
    lo, landed = rig(100, 0)
    lo.poll()
    assert len(landed) == 8
