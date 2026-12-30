# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (7): DirectLanes.write_cross -- the 5090's copy of an expert into a slot of the 3080's arena of ANOTHER layer.

A layer-bound PF2b episode fetches the experts of a stage card's own layers card -> card; on a 3080 their
place is the rows of the layers the card does not compute. Pinned on the direct lanes' own CPU rig (the real moves engine): a cross write puts
exactly the bytes the trusted same-layer write puts when it is handed the same source block, in ONE job with one fence; nothing else on the 3080
changes; a wrong slot is refused before a byte moves.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_directnative_1029 as DN  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


#: (src_layer, expert, 5090 slot, dst_layer, 3080 slot): experts of layer 0 into the arenas of layers 2 and 1, of layer 2 into layer 0 -- runs and gaps
CROSS = [(0, 7, 0, 2, 1), (0, 8, 1, 2, 2), (0, 9, 3, 2, 5), (0, 10, 6, 1, 7), (2, 3, 4, 0, 9), (2, 2, 5, 0, 10), (2, 1, 9, 0, 0)]


def _reference(seat):
    """What the trusted same-layer write lands when it is handed the SOURCE layer's block under the destination layer's name."""
    host, peers = DN._host(), DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    by_pair = {}
    for sl, e, ss, dl, ds in CROSS:
        by_pair.setdefault((sl, dl), []).append((dl, e, ss, ds))
    for (sl, dl), its in sorted(by_pair.items()):
        lanes.write_runs(seat, 9, its, {dl: host[sl]})
    return peers


@pytest.mark.parametrize("seat", [0, 1])
def test_a_cross_write_lands_the_bytes_of_the_same_layer_write_handed_the_source_block(seat):
    want = _reference(seat)
    host, peers = DN._host(), DN._peers()
    before = {(s, l): DN._bits(peers[s][l]) for s in (0, 1) for l in range(3)}
    lanes = sd.DirectLanes.in_process(peers)
    j0 = se.stats["jobs"]
    moved = lanes.write_cross(seat, 9, CROSS, host)
    assert moved and moved > 0 and se.stats["jobs"] - j0 == 1, "a cross write is ONE moves job"
    for l in range(3):
        assert DN._same(DN._bits(peers[seat][l]), DN._bits(want[seat][l])), f"layer {l} of seat {seat} differs from the same-layer write"
        assert DN._same(DN._bits(peers[1 - seat][l]), before[(1 - seat, l)]), "the other 3080 was touched"
    assert lanes.xfer["cross"] == len(CROSS) and lanes.xfer["cross_bytes"] == moved
    assert not DN._same(DN._bits(peers[seat][2]), before[(seat, 2)]), "nothing landed (the test would prove nothing)"


def test_the_job_is_a_direct_write_with_the_fence_on_the_down_link(monkeypatch):
    seen = []
    real = se.run_moves

    def spy(dev, host, fields, moves, **kw):
        info = real(dev, host, fields, moves, **kw)
        seen.append((kw.get("what"), kw.get("fence"), kw.get("link"), None if info is None else dict(info)))
        return info

    monkeypatch.setattr(se, "run_moves", spy)
    lanes = sd.DirectLanes.in_process(DN._peers())
    lanes.write_cross(1, 3, CROSS, DN._host())
    ((what, fence, link, info),) = seen
    assert what == "direct_write_cross" and fence[0] == lanes.fence_ptr and link == sd.LINK_DOWN and info["fence"] == 1


def test_the_same_layer_table_is_not_disturbed_by_a_cross_write():
    """The field table of a cross write has its own cache entry: the ordinary write of the destination layer keeps writing that layer's own block."""
    host, peers = DN._host(), DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    lanes.write_runs(0, 1, [(2, 5, 3, 4)], host)
    lanes.write_cross(0, 2, [(0, 7, 0, 2, 1)], host)
    lanes.write_runs(0, 3, [(2, 6, 7, 8)], host)                 # layer 2's own expert again: from host[2], not from host[0]
    ref_h, ref_p = DN._host(), DN._peers()
    ref = sd.DirectLanes.in_process(ref_p)
    ref.write_runs(0, 1, [(2, 5, 3, 4)], ref_h)
    ref.write_runs(0, 2, [(2, 7, 0, 1)], {2: ref_h[0]})
    ref.write_runs(0, 3, [(2, 6, 7, 8)], ref_h)
    assert DN._same(DN._bits(peers[0][2]), DN._bits(ref_p[0][2]))


@pytest.mark.parametrize("items, text", [
    ([(0, 7, 0, 2, DN.E_PEER)], "outside the"),
    ([(0, 7, DN.E_HOST, 2, 1)], "5090 slot"),
    ([(0, 7, 0, 2, 3), (0, 8, 1, 2, 3)], "named twice"),
    ([(0, 7, 0, 2, 3), (1, 4, 2, 2, 3)], "named twice"),
])
def test_a_wrong_slot_is_refused_before_a_byte_moves(items, text):
    host, peers = DN._host(), DN._peers()
    before = {(s, l): DN._bits(peers[s][l]) for s in (0, 1) for l in range(3)}
    lanes = sd.DirectLanes.in_process(peers)
    with pytest.raises(RuntimeError) as ei:
        lanes.write_cross(0, 1, items, host)
    assert text in str(ei.value)
    assert all(DN._same(DN._bits(peers[s][l]), before[(s, l)]) for s in (0, 1) for l in range(3))


def test_without_the_moves_path_nothing_is_written_and_the_caller_is_told(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "0")
    host, peers = DN._host(), DN._peers()
    before = DN._bits(peers[0][2])
    assert sd.DirectLanes.in_process(peers).write_cross(0, 1, CROSS, host) is None
    assert DN._same(DN._bits(peers[0][2]), before)
    assert sd.DirectLanes.in_process(peers).write_cross(0, 1, [], host) == 0


# ---- the counterpart: the 3080's copy of an expert into a row of the 5090's block of another layer (formhp-pf2b-layerbound-1121 (9)) ----

#: (src_layer, expert, 3080 slot, dst_layer, 5090 slot)
CROSS_UP = [(0, 1, 2, 2, 0), (0, 2, 3, 2, 1), (0, 3, 6, 2, 5), (2, 7, 12, 0, 4), (2, 8, 4, 0, 6), (2, 9, 5, 1, 7), (1, 4, 0, 0, 2)]


def _reference_up(seat):
    """What the trusted same-layer read lands when it is handed the DESTINATION layer's block for the source layer's slots."""
    host, peers = DN._host(), DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    by_pair = {}
    for sl, e, ss, dl, ds in CROSS_UP:
        by_pair.setdefault((sl, dl), []).append((sl, e, ss, host[dl], ds))
    for _k, its in sorted(by_pair.items()):
        lanes.read_runs(seat, 3, its)
    return host


@pytest.mark.parametrize("seat", [0, 1])
def test_a_cross_read_lands_the_bytes_of_the_same_layer_read_handed_the_destination_block(seat):
    want = _reference_up(seat)
    host, peers = DN._host(), DN._peers()
    far_before = {(s, l): DN._bits(peers[s][l]) for s in (0, 1) for l in range(3)}
    near_before = {l: DN._bits(host[l]) for l in range(3)}
    lanes = sd.DirectLanes.in_process(peers)
    j0 = se.stats["jobs"]
    moved = lanes.read_cross(seat, 3, CROSS_UP, host)
    assert moved and moved > 0 and se.stats["jobs"] - j0 == 1, "a cross read is ONE moves job"
    for l in range(3):
        assert DN._same(DN._bits(host[l]), DN._bits(want[l])), f"5090 layer {l} differs from the same-layer read"
    assert all(DN._same(DN._bits(peers[s][l]), far_before[(s, l)]) for s in (0, 1) for l in range(3)), "a read wrote a 3080"
    assert not DN._same(DN._bits(host[2]), near_before[2]), "nothing landed (the test would prove nothing)"
    assert lanes.xfer["cross_up"] == len(CROSS_UP) and lanes.xfer["cross_up_bytes"] == moved


def test_a_cross_read_is_one_job_on_the_up_link_without_a_fence(monkeypatch):
    seen = []
    real = se.run_moves

    def spy(dev, host, fields, moves, **kw):
        info = real(dev, host, fields, moves, **kw)
        seen.append((kw.get("what"), kw.get("fence", (0, 0)), kw.get("link"), None if info is None else dict(info)))
        return info

    monkeypatch.setattr(se, "run_moves", spy)
    sd.DirectLanes.in_process(DN._peers()).read_cross(0, 3, CROSS_UP, DN._host())
    ((what, fence, link, info),) = seen
    assert what == "direct_read_cross" and fence == (0, 0) and link == sd.LINK_UP and info["fence"] == 0


@pytest.mark.parametrize("items, text", [
    ([(0, 1, DN.E_PEER, 2, 0)], "outside the"),
    ([(0, 1, 2, 2, DN.E_HOST)], "5090 slot"),
    ([(0, 1, 2, 2, 3), (0, 2, 3, 2, 3)], "named twice"),
    ([(0, 1, 2, 2, 3), (1, 4, 0, 2, 3)], "named twice"),
])
def test_a_wrong_slot_of_a_cross_read_is_refused_before_a_byte_moves(items, text):
    host, peers = DN._host(), DN._peers()
    before = {l: DN._bits(host[l]) for l in range(3)}
    with pytest.raises(RuntimeError) as ei:
        sd.DirectLanes.in_process(peers).read_cross(0, 1, items, host)
    assert text in str(ei.value) and all(DN._same(DN._bits(host[l]), before[l]) for l in range(3))


def test_write_then_read_back_across_layers_returns_the_experts_bytes():
    """The episode's two card -> card halves on one expert: the 5090's expert of layer 0 goes into a row of the 3080's layer 2 (write_cross)
    and comes back from there into a row of the 5090's layer 1 (read_cross) -- the fields are the ones it started with."""
    host, peers = DN._host(), DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    assert lanes.write_cross(0, 1, [(0, 7, 5, 2, 9)], host)
    assert lanes.read_cross(0, 2, [(2, 7, 9, 0, 11)], host)          # back into ANOTHER row of the same layer's block (same sidecar layout)
    for f in sd.FIELDS:
        a = getattr(host[0], f)
        assert (a[5].reshape(-1).view(DN.torch.uint8) == a[11].reshape(-1).view(DN.torch.uint8)).all(), f
