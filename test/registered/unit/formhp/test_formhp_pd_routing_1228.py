# SPDX-License-Identifier: Apache-2.0
"""p2p-rest-1228, FORMHP-PD: a wide piece's routing goes to the cards that help straight from the 5090's card, behind the rows in their lent places; the page-locked memory between the processes holds what processors read
and nothing else. CPU only: the cards are threads, their lent rows runs of bytes with a guard behind them."""
import ctypes
import types

import pytest
import torch
from test_formhp_pd_help_1228 import Cards, adds, piece
from test_formhp_pd_supply_1228 import HID

from flliper.srt import formhp_pd_help as H
from flliper.srt import formhp_pd_here as HR
from flliper.srt import formhp_pd_home as HM
from flliper.srt.formhp_pd_supply import CARD, OWN, RAM, THERE, Supply
from flliper.srt.formhp_placement import peer_tier

GUARD = 4096


def helped(monkeypatch, tmp_path, toy, blocks, routes, rows, runs, slot):
    """What :func:`formhp_pd_home._helpers` makes of partner cards whose two lent runs hold ``runs[seat]`` rows of ``slot`` bytes. -> (Help, {seat: its part}, {seat: its runs with their guards}, the ranges looked at)"""
    from flliper.srt import formhp_partner_lend as PL
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt import formhp_pf2b_boot as boot
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.layers.moe import formhp_swap_direct as sd

    arena = {s: [torch.full((n * slot + GUARD,), 0xAB, dtype=torch.uint8) for n in runs[s]] for s in toy.seats}
    parts, looked, first = {}, [], 5                          # (the lent rows of both layers begin at slot 5)
    lanes = types.SimpleNamespace(layouts={s: {40 + i: {"w13": (slot, first + n)} for i, n in enumerate(runs[s])} for s in toy.seats}, _fence=lambda s: None,
                                  ptr=lambda s, l, f, r: int(arena[s][l - 40].data_ptr()) + (r - first) * slot)
    mailbox = types.SimpleNamespace(bar=lanes, path=str(tmp_path / "mailbox"))
    monkeypatch.setattr(PL, "installed", lambda: types.SimpleNamespace(rows={(peer_tier(s), 40 + i): range(first, first + n) for s in toy.seats for i, n in enumerate(runs[s])}))
    monkeypatch.setattr(boot, "host_cascade", lambda: types.SimpleNamespace(mailbox=mailbox))
    monkeypatch.setattr(sd, "check_range_known", lambda what, a, n: looked.append((a, n)))
    monkeypatch.setattr(bb, "_Cuda", lambda: types.SimpleNamespace(memcpy_async=lambda to, frm, n, _s: ctypes.memmove(to, frm, n)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: types.SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(PW, "ring_idle", lambda: None), monkeypatch.setattr(PW, "ring_busy", lambda: None)
    monkeypatch.setattr(H, "Streams", lambda _card=None, first=H.Streams: first(None))

    def post(s, cmds):
        assert [c[3] for c in cmds] == [LN.RING_HELP]
        path = HR.help_path(BP.paths_for(mailbox.path)["lanes"])
        shared = H.Shared(FS.PinnedBlock.attach(path, __import__("os").path.getsize(path)).t)
        a, b = (t[:-GUARD] for t in arena[s])                 # (as formhp_pd_here._part cuts them)
        parts[s] = H.Part(shared, toy.seats.index(s), HR.rows_in(a, shared.rows, HID), a[2 * shared.rows * HID:], HR.rows_in(b, shared.rows, HID), lambda i: toy.block(s, i), adds, lambda: "", lambda: None)
        parts[s].thread = H.start(parts[s])

    store = types.SimpleNamespace(board=types.SimpleNamespace(post=post), device=torch.device("cpu"))
    help = HM._helpers(store, HID, routes, toy.experts, blocks, rows)
    return help, parts, arena, looked


@pytest.mark.parametrize("runs", [((40, 40), (40, 40)), ((40, 41), (39, 60)), ((60, 39), (60, 60))])
def test_rows_and_routing_fit_into_the_lent_rows_and_every_sum_is_right(monkeypatch, tmp_path, runs):
    toy, routes = Cards(2, 14, 1, ways=(OWN, RAM, CARD)), 6
    slot = -(-8300 * (2 * HID + 4 * routes) // 39 // 2) * 2    # (the smallest first run has room for some rows more than a card has to have)
    help, parts, arena, looked = helped(monkeypatch, tmp_path, toy, 2, routes, 1 << 20, dict(zip(toy.seats, runs)), slot)
    try:
        rows = help.shared.rows
        room = min(min(a * slot // (2 * HID + 4 * routes), b * slot // (2 * HID)) for a, b in runs)
        assert rows == room // 8 * 8 and rows >= 8192, "as many as both runs of every card hold, the routing in the first one"
        assert sorted(n for _a, n in looked) == sorted([2 * rows * HID + 4 * rows * routes, 2 * rows * HID] * 2)
        for s in toy.seats:
            ends = {int(t.data_ptr()): int(t.data_ptr()) + int(t.numel()) - GUARD for t in arena[s]}
            assert all(a + n <= ends[a] for a, n in looked if a in ends)
        toy.open_ring(8)
        sup = Supply(toy, toy.kernel, lambda _b: 14, 8, 4, help=help)
        some = (300, help.shared.half + 300) if runs[0] != (40, 40) else (300, 2 * help.shared.half + 300)     # (one go; two, each in a half of the places; three, the last in the first one's)
        for p, n in enumerate(some):
            assert max(piece(toy, sup, 2, n, routes, p, wide=2048)) < 2e-3
        assert sup.total[THERE] == 2 * sum(w == CARD for w in toy.way.values())
        assert all((t[-GUARD:] == 0xAB).all() for some in arena.values() for t in some), "nobody writes behind the lent rows"
    finally:
        [setattr(p, "stop", True) for p in parts.values()], [p.thread.join(5) for p in parts.values()]


def test_the_partner_cards_side_rehearses_and_reads_the_routing_out_of_its_own_places(monkeypatch):
    """formhp_pd_here: what the partner's process makes of its lent rows, with a kernel that multiplies by hand."""
    from flliper.srt import formhp_pd_exl3 as X
    from flliper.srt import formhp_vram_ledger as ledger
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    hidden, experts, rows, routes, first = 32, 40, *HR.REHEARSED[:2], 36
    g = torch.Generator().manual_seed(3)

    class Block:
        def __init__(self):
            self.w, self.w2 = torch.randn((experts, hidden, hidden), generator=g), torch.zeros((experts, hidden // 16, hidden // 16, 4))

        def __getitem__(self, s):
            return self.w[s]

    class Kernel:
        def __init__(self, _device, *size):
            assert size == (hidden, hidden)
            self.places, self.calls = None, 0

        def know(self, _block):
            pass

        def open_in(self, places):
            self.places = places

        def close(self):
            self.places = None

        def __call__(self, *a):
            assert self.places is not None
            self.calls += 1
            adds(*a)

    long = 2 * rows * hidden + H.routing_bytes(rows, routes)
    runs = [torch.full((n + GUARD,), 0xAB, dtype=torch.uint8) for n in (long, 4096, 2 * rows * hidden, 4096)]
    blocks = {0: Block(), 1: Block()}
    stage = types.SimpleNamespace(areas=[LS.Area(l, first, experts - first, runs[2 * l][:-GUARD], runs[2 * l + 1][:-GUARD], {}) for l in range(2)], take=lambda s=None: "", give=lambda s=None: None,
                                  data=types.SimpleNamespace(arenas=types.SimpleNamespace(blocks=blocks)))
    monkeypatch.setattr(X, "Together", Kernel), monkeypatch.setattr(ledger, "hold", lambda *a: None)
    monkeypatch.setitem(LS.HERE, "stage", stage)
    [monkeypatch.setitem(HR._HERE, k, v) for k, v in {"wanted": True, "why": "not yet", "stream": None}.items()]
    assert HR.rehearse() == "", HR._HERE["why"]
    # a go in the second half of the places, laid there as the host's card does
    dims = (1, 2, experts, rows, routes)
    shared = H.Shared(torch.zeros(H.Shared.nbytes(*dims), dtype=torch.uint8), dims)
    part, n, k = HR._part(stage, blocks, shared, 0, hidden), 700, 4
    x, ids, w = torch.randn((n, hidden), generator=g).half(), torch.rand((n, experts), generator=g).topk(k).indices, (torch.rand((n, k), generator=g) + 0.05).half()
    shared.slots[:] = -1
    shared.slots[0, 1, ::2] = range(1, experts, 2)            # (every other expert of block 1, in a slot that is not his number)
    mine = (ids % 2 == 0).any(1)
    shared.count[1], shared.head[H.NEED] = torch.bincount(ids.reshape(-1), minlength=experts).numpy(), int(mine.sum())
    at = shared.half
    ctypes.memmove(int(part.x.data_ptr()) + at * 2 * hidden, x.data_ptr(), 2 * n * hidden)
    for where, t in zip(shared.routed(at, n, k), (ids.to(torch.int16).contiguous(), w.contiguous())):
        ctypes.memmove(int(part.routing.data_ptr()) + where.start, t.data_ptr(), 2 * n * k)
    for seq, kind in enumerate((H.BEGIN, H.COMPUTE, H.END), 1):
        for f, v in {H.KIND: kind, H.BLOCK: 1, H.AT: at, H.ROWS: n, H.ROUTES: k}.items():
            shared.head[f] = v
        part.answer(seq)
        assert int(part.mine[H.STATE]) == 1, shared.said(0)
        if kind == H.COMPUTE:
            got = part.sums[at: at + int(mine.sum())].clone()
    want = torch.stack([sum((x[t].float() @ blocks[1].w[int(e) + 1]) * w[t, i].float() for i, e in enumerate(ids[t]) if int(e) % 2 == 0) for t in mine.nonzero()[:, 0].tolist()])
    assert float((got.float() - want).norm() / want.norm()) < 2e-3 and all((r[-GUARD:] == 0xAB).all() for r in runs)


def test_the_memory_between_the_processes_has_no_room_for_a_routing():
    a, b = H.Shared.nbytes(2, 40, 384, 8192, 6), H.Shared.nbytes(2, 40, 384, 65536, 8)
    assert a == b and not hasattr(H.Shared(torch.zeros(a, dtype=torch.uint8), (2, 40, 384, 8192, 6)), "ids")
    with pytest.raises(RuntimeError, match="bytes for the routing of 64 rows of 3"):
        t = torch.zeros(H.Shared.nbytes(1, 1, 4, 64, 3), dtype=torch.uint8)
        x = torch.zeros((64, HID), dtype=torch.float16)
        H.Part(H.Shared(t, (1, 1, 4, 64, 3)), 0, x, torch.zeros(4 * 64 * 3 - 1, dtype=torch.uint8), x, None, None, None, None)


def test_the_two_halves_of_the_routing_do_not_touch():
    s = H.Shared(torch.zeros(H.Shared.nbytes(1, 1, 4, 100, 6), dtype=torch.uint8), (1, 1, 4, 100, 6))
    assert s.half == 48
    a, b = s.routed(0, 48, 6), s.routed(s.half, 48, 6)
    spans = sorted((x.start, x.stop) for x in (*a, *b))
    assert all(e <= s_ for (_a, e), (s_, _b) in zip(spans, spans[1:])) and spans[-1][1] <= H.routing_bytes(100, 6)
    narrow = s.routed(s.half, 48, 2)                          # (a model that asks fewer experts a row than there is room for)
    assert [x.stop - x.start for x in narrow] == [2 * 48 * 2] * 2 and narrow[0].start == b[0].start and narrow[1].start == b[1].start
