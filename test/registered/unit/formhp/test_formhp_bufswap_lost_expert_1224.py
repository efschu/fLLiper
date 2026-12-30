"""qwen-1224: what the lost copy does to the ANSWER.

The situation of 24.12. on the V100b (test_formhp_bufswap_stale_book_1224): an expert lived in a row long ago, comes back into another one, and in the same swing somebody else is loaded into the
old row. The loader then gives the expert's fresh copy back. Two questions, one test each -- the file runs on the trees of start 14 (b85770f34f), of start 15 (519cde9957) and of the mended loader:

  (a) test_the_seat_takes_the_switch: does the card take the record that makes the row the expert's home? Start 15 refuses it, and a refused record ends the server (FormhpTierMapDivergence).
  (b) test_the_layers_sum_is_whole: is the layer's sum whole behind the switch? Where the record was taken without the bytes, the sum lacks exactly this expert's share, and nothing says so.

Real: the host's and the card's tier map and its classification, the lane board, the lane's loader, the card's book, ``discard``, the slot table of the V100's arena with its landing, its giving back and its
routing table (V100Ingest), the commit hook, the row -> expert table the V100's windows read (OneCatTierExperts). A stand-in: the products themselves -- a dictionary of weights in place of the 1Cat kernels,
read through the same two tables, a lane without a place adding nothing as the kernels have it. Whole numbers: every sum is exact."""
from __future__ import annotations

import contextlib
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_placement import NO_ROW, PlacementTables, peer_tier  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as A1  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")
L, E, H, NSH, ROWS = 2, 24, 8, 4, 16                 # layers, experts, width, the sub-slots of an expert, rows of the V100's arena a layer
FAR, SEAT = peer_tier(3), 3                          # the V100b's tier: the fifth, seat 3
FIELDS = ("w13", "w2", "c13", "c2", "g13", "g2")
LAYER, BACK, OTHER, NEW = 1, 7, 20, 21               # the expert that comes back, one beside it, the one that takes its old row


def _weights(layer, e):
    """An expert here is a diagonal: H whole numbers of its own."""
    return torch.arange(1, H + 1, dtype=torch.float32) + 10.0 * e + 1000.0 * layer


class _Stream:
    def wait_event(self, ev):
        pass


class _Event:
    def record(self, stream=None):
        pass

    def query(self):
        return True

    synchronize = wait = query


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _Event())
    monkeypatch.setattr(A1, "_lib_of", lambda x: NS(NSH=NSH, IS=1, E=E, H=H, MAX_EXPERTS_PER_LAYER=ROWS, V100ExpertsError=Exception, _unpack_codes=None, _bad_codes=None, load_layer_raw=None))
    monkeypatch.setattr(A1.V100Ingest, "_check_workspace", lambda self: (None, None, "none"))
    # the placement: the 5090 holds everything but a few cold experts of the far card
    far = {l: [0, 1, 2] for l in range(L)}
    tier, slot = np.full((L, E), fw.TIER_HOST, np.uint8), np.tile(np.arange(-3, E - 3, dtype=np.int16), (L, 1))
    for l in range(L):
        tier[l, far[l]], slot[l, far[l]] = FAR, np.arange(3)
    caps = {**{t: 0 for t in (*(peer_tier(s) for s in range(4)), fw.TIER_CPU)}, fw.TIER_HOST: E - 3, FAR: 3}
    tables = PlacementTables(tier, slot, np.full((L, E), NO_ROW, np.int32), caps, "lost-expert")
    host, card = (ExpertTierMap.from_placement(tables, device="cpu") for _ in range(2))
    # the V100's arena: the real slot table over plain memory
    mem = {f: torch.full((L * ROWS * NSH, 2), float("nan")) for f in FIELDS}
    x = NS(dev="cpu", ops=None, form="fast", interleaved=False, w13=mem["w13"], layers=list(range(L)), off={l: l * ROWS * NSH for l in range(L)}, cap={l: ROWS for l in range(L)},
           experts={l: list(far[l]) for l in range(L)}, li={l: l for l in range(L)}, g2l=torch.full((L, E), -1, dtype=torch.int32), view=lambda l: {f: mem[f][l * ROWS * NSH:(l + 1) * ROWS * NSH] for f in FIELDS})
    for l in range(L):
        for r, e in enumerate(far[l]):
            x.g2l[l, e] = r
            for f in FIELDS:
                x.view(l)[f][r * NSH:(r + 1) * NSH] = _weights(l, e).view(NSH, 2)
    ing = A1.V100Ingest(x, log=None)
    io = NS(ing=ing, stream=None, on_freed=None)
    for name in ("discard", "_freed"):
        setattr(io, name, getattr(A1.OneCatArenaIO, name).__get__(io))
    data = SC.PeerSwapData(NS(index=lambda seat, direction, job: {}, bar=None, codec=NS()), NS(blocks={l: NS(gs13=torch.zeros(4), gs2=torch.zeros(4)) for l in range(L)}), FAR, SEAT, card, arena_io=io)
    # the shared ring: one record an expert, six fields of 32 bytes
    ring = torch.stack([torch.cat([_weights(l, e).view(torch.uint8) for _f in FIELDS]) for l in range(L) for e in range(E)]).reshape(-1)
    fields = [{"name": f, "dtype": "float32", "shape": [NSH, 2], "offset": 32 * i, "nbytes": 32} for i, f in enumerate(FIELDS)]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 16) // 8, np.int64), 4, 16, create=True)
    lane = BP.V100BufferLoader(ing, fields, board, SEAT, ring, data=data)

    class _Lib:
        """The windows of a V100 as the kernels have them: an id finds its place in ``g2l``, a lane without one adds nothing."""

        dev, experts, cap, DECODE_MAX_TOKENS = "cpu", x.experts, x.cap, 64

        def work_for(self, T):
            return None

        def decode_into(self, _work, layer, h, ids, w):
            out = torch.zeros_like(h, dtype=torch.float32)
            for t in range(ids.shape[0]):
                for j in range(ids.shape[1]):
                    r = int(x.g2l[x.li[layer], int(ids[t, j])]) if int(ids[t, j]) >= 0 else -1
                    if r >= 0:
                        out[t] += w[t, j] * h[t] * x.view(layer)["w13"][r * NSH:(r + 1) * NSH].reshape(H)
            return out

    tier_experts = OT.OneCatTierExperts(_Lib())
    hooks = OT.OneCatCommitHooks(data, tier_experts, card, FAR, log=lambda s: None)
    n = [0]

    def load(*items):
        """One swing of the lane: issued back to back, booked when done, as the host asks for them."""
        cmds = []
        for l, e, r in items:
            n[0] += 1
            cmds.append((l, e, r, LN.RING_ONECAT, (l * E + e) * 192, 192, n[0]))
        seq = board.post(SEAT, cmds)
        for _ in range(3):
            lane.at_round()
        assert [board.status(SEAT, s)[0] for s in seq] == [LN.DONE] * len(seq)

    def switch(*cells):
        """One record of the host: (layer, expert, tier, slot, cpu row). The host's own map has it already; the card takes it (HostControl / PeerControl._apply_one). -> its refusal, None = taken"""
        n[0] += 1
        rec = np.asarray(cells, np.int32).reshape(-1, 5)
        FC.apply_cells(host, rec)
        refusal = hooks.pre_commit(n[0], rec, n[0])
        if refusal is None:
            FC.apply_cells(card, rec)
            hooks.post_cells(n[0], rec, n[0])
        return refusal

    def window(layer, h, ids, w):
        """The layer's sum: every card its own lookups by ITS map, the partials added. The other cards' experts are where the map says."""
        want = sum(w[:, j:j + 1] * h * torch.stack([_weights(layer, int(e)) for e in ids[:, j]]) for j in range(ids.shape[1]))
        got = torch.zeros_like(want)
        c = host.classify(layer, ids)
        for t in range(ids.shape[0]):
            for j in range(ids.shape[1]):
                if not bool(c.masks[FAR][t, j]):
                    got[t] += w[t, j] * h[t] * _weights(layer, int(ids[t, j]))
        c = card.classify(layer, ids)
        slots, mine = fw.tier_inputs(c, FAR, w)
        return got + tier_experts(layer, h, slots, mine), want

    return NS(load=load, switch=switch, window=window, ing=ing, data=data, host=host, card=card)


def _rows(seed=3, T=6, k=5):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(torch.int32)
    ids[ids == BACK] = 9
    ids[0, 0], ids[3, 2] = BACK, BACK                                                     # two of the lookups want the expert that comes back
    return torch.randint(1, 9, (T, H), generator=g).float(), ids, torch.randint(1, 5, (T, k), generator=g).float()


def _comes_back(s):
    """Expert BACK lives on the V100b in row 12, moves to the 5090, comes back into row 9; in that swing NEW is loaded into row 12."""
    s.load((LAYER, BACK, 12))
    assert s.switch((LAYER, BACK, FAR, 12, -1)) is None
    got, want = s.window(LAYER, *_rows())
    assert torch.equal(got, want)                                                         # it is computed there
    assert s.switch((LAYER, BACK, fw.TIER_HOST, BACK, -1)) is None and s.ing.local_of(LAYER, BACK) is None
    s.load((LAYER, BACK, 9), (LAYER, OTHER, 10), (LAYER, NEW, 12))
    return s.switch((LAYER, BACK, FAR, 9, -1), (LAYER, OTHER, FAR, 10, -1), (LAYER, NEW, FAR, 12, -1))


def test_the_seat_takes_the_switch(server):
    """(a) The card says every load is done, the host makes the rows homes: the card has the bytes and takes the record."""
    refusal = _comes_back(server)
    assert refusal is None, f"the seat refuses the record, the server ends: {refusal[0]}"
    assert torch.equal(server.host.tier_of, server.card.tier_of)


def test_the_layers_sum_is_whole(server):
    """(b) Behind a switch that was taken, every expert the maps name is in the sum."""
    if _comes_back(server) is not None:
        pytest.skip("the record was refused: no window follows")
    h, ids, w = _rows()
    got, want = server.window(LAYER, h, ids, w)
    lost = torch.zeros_like(want)
    for t, j in ((0, 0), (3, 2)):
        lost[t] += w[t, j] * h[t] * _weights(LAYER, BACK)
    assert not torch.equal(want - got, lost), (f"the sum lacks exactly expert ({LAYER}, {BACK}): both maps name the V100b, row 9; the card holds it in row {server.ing.local_of(LAYER, BACK)}; "
                                               f"rows {sorted(set(torch.nonzero((want - got).abs().sum(1)).reshape(-1).tolist()))} are short by its share, nothing was said")
    assert torch.equal(got, want)


def test_an_expert_that_comes_back_alone_is_whole_on_every_tree(server):
    """The same life without somebody else in its old row: nothing is lost -- the two tests above fail for that one reason."""
    server.load((LAYER, BACK, 12))
    assert server.switch((LAYER, BACK, FAR, 12, -1)) is None and server.switch((LAYER, BACK, fw.TIER_HOST, BACK, -1)) is None
    server.load((LAYER, BACK, 9), (LAYER, OTHER, 10), (LAYER, NEW, 13))
    assert server.switch((LAYER, BACK, FAR, 9, -1), (LAYER, OTHER, FAR, 10, -1), (LAYER, NEW, FAR, 13, -1)) is None
    got, want = server.window(LAYER, *_rows())
    assert torch.equal(got, want)
