# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S3: the 3080 loader -- a command from its lane lands the leased record from the shared Marlin ring through the host's writer
(land_records) into the buffer row; answered DONE after the scale gate, FAIL for a non-Marlin ring / a failed gate; driven at the round boundary only."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["FLLIPER_FORMHP_BUFSWAP_PEER_THREAD"] = "0"   # these cases pin the boundary form (one poll per round boundary); the load thread has its own test below
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402


def test_a_3080_loads_the_leased_record_into_its_buffer_row_and_answers(monkeypatch):
    landed = []
    monkeypatch.setattr(SC, "record_land_plan", lambda block, codec: (["plan"], torch.device("cpu")))
    monkeypatch.setattr(SC, "land_records", lambda block, plan, recs, addrs, codec: landed.append((block.name, int(recs[0][0]), len(recs[0]), list(addrs))) or 1)
    bad_rows = {7}

    def gate(rows, what):
        if rows[0][1] in bad_rows:
            raise SC.ScaleNonfiniteError("nan")
        return 2
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", gate)
    blocks = [SimpleNamespace(name=f"L{l}", gs13=torch.zeros(10), gs2=torch.zeros(10)) for l in range(3)]
    data = SimpleNamespace(arenas=SimpleNamespace(blocks=blocks), mailbox=SimpleNamespace(codec=SimpleNamespace()), _flip_ev=None, _shadow={}, _shadow_at={})
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 8) // 8, np.int64), 2, 8, create=True)
    ring = torch.arange(256, dtype=torch.uint8).repeat(4)
    pl = BP.PeerBufferLoader(data, board, 1, ring, stream=None)
    s = board.post(1, [(2, 11, 4, LN.RING_MARLIN, 32, 64, 1), (0, 5, 7, LN.RING_MARLIN, 0, 64, 1), (1, 3, 2, LN.RING_ONECAT, 0, 64, 2)])
    pl.at_round()          # issues (synchronous on CPU)
    pl.at_round()          # answers
    assert landed == [("L2", 32, 64, [4]), ("L0", 0, 64, [7])]
    assert board.status(1, s[0]) == (LN.DONE, 0)
    assert board.status(1, s[1]) == (LN.FAIL, LN.AUX_GATE)            # the scale gate of row 7 failed: never switched to
    assert board.status(1, s[2]) == (LN.FAIL, LN.AUX_RING)            # a 3080 has no 1Cat ring mapped


def test_a_v100_loads_the_1cat_record_through_its_ingest_and_refuses_marlin():
    calls = []
    ing = SimpleNamespace(dev="cpu", ingest_form=lambda L, e, rec, slot, stream: calls.append((L, e, slot, {k: tuple(v.shape) for k, v in rec.items()})) or slot)
    fields = [{"name": "w13", "dtype": "uint8", "shape": [2, 16], "offset": 0, "nbytes": 32}, {"name": "s", "dtype": "float32", "shape": [4], "offset": 32, "nbytes": 16}]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 8) // 8, np.int64), 4, 8, create=True)
    ring = torch.zeros(512, dtype=torch.uint8)
    vl = BP.V100BufferLoader(ing, fields, board, 3, ring)
    s = board.post(3, [(10, 300, 5, LN.RING_ONECAT, 64, 48, 1), (10, 301, 6, LN.RING_MARLIN, 0, 48, 1)])
    vl.at_round()
    vl.at_round()
    assert calls == [(10, 300, 5, {"w13": (2, 16), "s": (4,)})]
    assert board.status(3, s[0]) == (LN.DONE, 0) and board.status(3, s[1]) == (LN.FAIL, LN.AUX_RING)   # no Marlin ring on a V100


def test_s5_a_buffer_row_the_loader_landed_is_switched_by_a_plain_commit_without_a_copy(monkeypatch):
    """formhp-buffer-swap-1119 S5: the loader books its landed row in the REAL PeerSwapData shadow book (before the board's DONE); a COMMIT naming that row
    then flips it -- no mailbox read, no copy (``_copy_in`` gets nothing) -- and the shadow entry is gone. A FAILED load books nothing."""
    import types
    mb = types.SimpleNamespace(index=lambda seat, direction, job: {}, bar=None, codec=SimpleNamespace())
    tm = types.SimpleNamespace(tier_of=torch.zeros((4, 16), dtype=torch.int8), slot_of=torch.zeros((4, 16), dtype=torch.int16))
    PEER = 1
    data = SC.PeerSwapData(mb, types.SimpleNamespace(blocks={l: SimpleNamespace(gs13=torch.zeros(4), gs2=torch.zeros(4)) for l in range(4)}), PEER, 0, tm,
                           arena_io=types.SimpleNamespace())
    monkeypatch.setattr(SC, "record_land_plan", lambda block, codec: (["plan"], torch.device("cpu")))
    monkeypatch.setattr(SC, "land_records", lambda block, plan, recs, addrs, codec: 1)
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda rows, what: (_ for _ in ()).throw(SC.ScaleNonfiniteError("nan")) if rows[0][1] == 9 else 2)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)
    pl = BP.PeerBufferLoader(data, board, 0, torch.zeros(4096, dtype=torch.uint8), stream=None)
    s = board.post(0, [(2, 7, 11, LN.RING_MARLIN, 0, 64, 1), (3, 5, 9, LN.RING_MARLIN, 0, 64, 2)])
    pl.at_round()
    pl.at_round()
    assert board.status(0, s[0])[0] == LN.DONE and board.status(0, s[1])[0] == LN.FAIL
    assert data.shadow_slots() == {(2, 7): 11}                                   # only the passed load is booked
    copies = []
    data._copy_in = lambda todo, btodo, job: (copies.append((list(todo), list(btodo))) or (0, None))
    data.commit(np.asarray([[2, 7, PEER, 11, -1]], np.int64), job=40)           # the switch: a plain COMMIT cell naming the buffer row
    assert copies == [([], [])] and data.stats.get("flipped") == 1 and data.shadow_slots() == {}


def test_s5c_a_card_attaches_by_the_mailbox_name_at_its_first_boundary_and_serves_its_lane(monkeypatch, tmp_path):
    """formhp-buffer-swap-1119 S5c: peer_tick does nothing until the host's files exist; then it attaches the lane board and the shared Marlin ring named after
    the swap mailbox's file and serves the card's commands at every boundary."""
    from flliper.srt.layers.moe import formhp_formstore as FS
    BP._PEER.clear()
    mbpath = str(tmp_path / "formhp-swaps-1-abc")
    p = BP.paths_for(mbpath)
    data = SimpleNamespace(mailbox=SimpleNamespace(path=mbpath, codec=SimpleNamespace()), seat=1, _flip_ev=None, _shadow={}, _shadow_at={},
                           arenas=SimpleNamespace(blocks=[SimpleNamespace(gs13=torch.zeros(4), gs2=torch.zeros(4)) for _ in range(2)]))
    assert BP.peer_tick(data) == 0 and id(data) not in BP._PEER                 # the host has not created the files yet
    host = LN.create_shared(p["lanes"], 2, 8)
    ring = FS.PinnedBlock(1 << 16, shm_path=p["marlin"])
    monkeypatch.setattr(SC, "record_land_plan", lambda block, codec: (["plan"], torch.device("cpu")))
    landed = []
    monkeypatch.setattr(SC, "land_records", lambda block, plan, recs, addrs, codec: landed.append(list(addrs)) or 1)
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda rows, what: 2)
    seq, = host.post(1, [(1, 6, 3, LN.RING_MARLIN, 4096, 4096, 1)])
    BP.peer_tick(data)
    BP.peer_tick(data)
    assert landed == [[3]] and host.status(1, seq)[0] == LN.DONE and data._shadow == {(1, 6): 3}
    ring.close()
    BP._PEER.clear()


def test_s5c_a_v100_running_the_3080_peer_control_attaches_as_a_1cat_loader(monkeypatch, tmp_path):
    """P2B67: TP3 / TP4 (V100 members on the 3080's PeerControl) attached as Marlin loaders -- now peer_tick sees the 1Cat ingest (data.io.ing,
    data.io.form.fields) and maps the shared 1Cat ring."""
    from flliper.srt.layers.moe import formhp_formstore as FS
    BP._PEER.clear()
    mbpath = str(tmp_path / "formhp-swaps-2-def")
    p = BP.paths_for(mbpath)
    calls = []
    io = SimpleNamespace(ing=SimpleNamespace(dev="cpu", ingest_form=lambda L, e, rec, slot, stream: calls.append((L, e, slot))),
                         form=SimpleNamespace(fields=[{"name": "w", "dtype": "uint8", "shape": [64], "offset": 0, "nbytes": 64}]), stream=None)
    data = SimpleNamespace(mailbox=SimpleNamespace(path=mbpath), seat=3, io=io, _shadow={}, _shadow_at={}, _shadow_invalidate=lambda items: None)
    host = LN.create_shared(p["lanes"], 4, 8)
    ring = FS.PinnedBlock(1 << 16, shm_path=p["onecat"])
    seq, = host.post(3, [(7, 300, 5, LN.RING_ONECAT, 0, 64, 1)])
    BP.peer_tick(data)
    BP.peer_tick(data)
    assert isinstance(BP._PEER[id(data)], BP.V100BufferLoader) and calls == [(7, 300, 5)] and host.status(3, seq)[0] == LN.DONE
    ring.close()
    BP._PEER.clear()


def test_p2b71_a_v100_gives_back_the_orphan_of_a_dropped_group_before_it_lands_and_keeps_a_live_home():
    """P2B71: a dropped group left its copy LANDED; the next load into that row / of that expert failed AUX_COPY and the row was lost. Now the loader discards
    its OWN orphans (named in its shadow book) first; a LIVE home is never discarded, a row the book does not name fails by name as before."""
    slots = {}          # (L, slot) -> (expert, state)

    def ingest_form(L, e, rec, slot, stream):
        if any(k[0] == L and v[0] == e for k, v in slots.items()):
            raise RuntimeError(f"layer {L} expert {e} is already in a local slot")
        if (L, slot) in slots:
            raise RuntimeError(f"layer {L}: local slot {slot} is not free")
        slots[(L, slot)] = (e, "LANDED")
        return slot

    ing = SimpleNamespace(dev="cpu", ingest_form=ingest_form)
    data = SimpleNamespace(_shadow={}, _shadow_at={}, seat=2)

    def discard(L, e):
        for k, v in list(slots.items()):
            if k[0] == L and v[0] == e:
                if v[1] == "LIVE":
                    return False
                del slots[k]
        h = data._shadow.pop((L, e), None)
        if h is not None and data._shadow_at.get((L, h)) == e:
            del data._shadow_at[(L, h)]
        return True

    data.discard = discard
    data._shadow_invalidate = lambda items: [data._shadow.pop((l, data._shadow_at.pop((l, r))), None) for _x, l, _e, r in items if (l, r) in data._shadow_at]
    fields = [{"name": "w", "dtype": "uint8", "shape": [16], "offset": 0, "nbytes": 16}]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 16) // 8, np.int64), 4, 16, create=True)
    vl = BP.V100BufferLoader(ing, fields, board, 2, torch.zeros(256, dtype=torch.uint8), data=data)
    s1 = board.post(2, [(4, 100, 7, LN.RING_ONECAT, 0, 16, 1)])       # group A lands expert 100 in row 7 -- then the host drops group A
    vl.at_round(); vl.at_round()
    assert board.status(2, s1[0])[0] == LN.DONE and slots[(4, 7)] == (100, "LANDED")
    s2 = board.post(2, [(4, 200, 7, LN.RING_ONECAT, 0, 16, 2),         # group B: another expert into the same row
                        (4, 100, 9, LN.RING_ONECAT, 0, 16, 3)])        # group C: expert 100 again, into another row
    vl.at_round(); vl.at_round()
    assert [board.status(2, q)[0] for q in s2] == [LN.DONE, LN.DONE]
    assert slots == {(4, 7): (200, "LANDED"), (4, 9): (100, "LANDED")} and vl.orphans_dropped == 1
    slots[(4, 9)] = (100, "LIVE")                                      # a COMMIT made row 9 the home of expert 100
    slots[(4, 3)] = (55, "LANDED")                                      # another writer's landing, not in the book
    s3 = board.post(2, [(4, 100, 11, LN.RING_ONECAT, 0, 16, 4), (4, 66, 3, LN.RING_ONECAT, 0, 16, 5)])
    vl.at_round(); vl.at_round()
    assert [board.status(2, q) for q in s3] == [(LN.FAIL, LN.AUX_COPY), (LN.FAIL, LN.AUX_COPY)]   # the LIVE home and the foreign row stay
    assert slots[(4, 9)] == (100, "LIVE") and slots[(4, 3)] == (55, "LANDED")


def test_72_the_load_thread_serves_the_lane_without_any_round_boundary(monkeypatch):
    """formhp-buffer-swap-1119 7.2: a card answered and issued its loads only at its own round
    boundary -- no round, no load. With the load thread a posted command is landed, booked and answered DONE although no boundary runs at all."""
    import time as _t
    from types import SimpleNamespace as NS

    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN2
    from flliper.srt.layers.moe import formhp_bufswap_peer as BSP2

    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "1")
    board = LN2.LaneBoard(np.zeros(LN2.bytes_needed(1, 64) // 8, np.int64), 1, 64, create=True)
    landed, booked = [], []
    lo = LN2.SeatLoader(board, 0, {LN2.RING_MARLIN: np.zeros(1 << 16, np.uint8)}, lambda l, e, r, src, rid: landed.append((l, e, r)), booked=lambda c: booked.append(c.seq))
    ld = NS(loader=lo, at_round=lo.poll, _poller=None, _stop=False)
    BSP2._start_poller(ld)
    try:
        assert ld._poller is not None and lo.max_issue == 8
        seqs = board.post(0, [(l, 7 + l, 3, LN2.RING_MARLIN, 0, 4096, 1) for l in range(40)])   # 40 loads: several polls of 8
        t0 = _t.monotonic()
        while _t.monotonic() - t0 < 5.0 and any(board.status(0, q)[0] != LN2.DONE for q in seqs):
            _t.sleep(0.002)
        assert all(board.status(0, q)[0] == LN2.DONE for q in seqs), "the load thread did not serve the lane"
        assert len(landed) == 40 and booked == seqs
    finally:
        ld._stop = True
        ld._poller.join(timeout=2.0)
