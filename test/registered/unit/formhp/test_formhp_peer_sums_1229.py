# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEER-SUMS (layers/moe/formhp_peer_sums): a partner card adds up a sub-chunk of a prompt in one buffer. The kernels are the cards' own files on the processor (GGUF-TILES, GGUF-FUSED); the window is the server's
(the rig of test_v100_pass_tally_1225), with the reference's experts in it. CPU only, plain pytest."""
from __future__ import annotations

import logging
import os
import shutil
import sys
import weakref
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_leaves  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip("gguf")

import test_gguf_fused_sm70_1229 as FU  # noqa: E402
import test_v100_pass_tally_1225 as PT  # noqa: E402
from test_gguf_fused_sm70_1229 import lib as fused_lib  # noqa: E402, F401
from test_gguf_fused_sm70_1229 import off, seat  # noqa: E402, F401
from test_v100_pass_tally_1225 import counted, lib, rig  # noqa: E402, F401

from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_pass_tally as T  # noqa: E402
from flliper.srt import formhp_peer_vram as PV  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.expfmt import entry, registry  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as fu  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_routed as gr  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_tiles as gt  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as cs  # noqa: E402
from flliper.srt.layers.moe import formhp_marlin_grouped as mg  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_sums as PS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

H, I, K, ROWS = 1024, 256, 6, PT.ROWS


def apart(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(PS, "_ON", {})
    monkeypatch.delenv(PS.ENV, raising=False)


# -- an RTX card ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rtx(monkeypatch, tmp_path_factory):
    """Five experts of the card's own and four that are staged, rows that ask for six of them, their exact sums. ``serves``: does GGUF-TILES."""
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp()))
    assert gt.load("sim") is not None
    monkeypatch.setattr(entry, "current_kind", lambda: registry.ExpertKind(clamp=10.0))
    monkeypatch.setattr(gt, "_ADDS", {})
    c = NS(serves=True)
    monkeypatch.setattr(gt, "takes", lambda *_a: c.serves)
    g = torch.Generator().manual_seed(11)

    def block(t1, t2, n):
        return ga.GgufArenaBlock(w13=gr.made(t1, n, 2 * I, H, 0.03 if t1 == 19 else 0.004, g), w2=gr.made(t2, n, H, I, 0.02 if t2 == 19 else 0.006, g), t1=t1, t3=t1, t2=t2)

    c.own, c.staged = block(19, 16, 5), block(16, 19, 4)
    c.experts = FC.MarlinTierExperts(NS(blocks={3: c.own}))

    def ask(rows):
        x, w = torch.randn((rows, H), generator=g).to(torch.bfloat16), torch.rand((rows, K), generator=g) + 0.1
        ids = torch.stack([torch.randperm(12, generator=g)[:K] for _ in range(rows)])                  # 0 - 4 the card's own, 5 - 8 staged, others somebody else's
        slots, pos = torch.where(ids < 5, ids, -1).to(torch.int32), torch.where((ids >= 5) & (ids < 9), ids - 5, -1).to(torch.int32)
        want = gr.exact(x, c.own.w13, c.own.w2, 19, 16, slots, w, 10.0) + gr.exact(x, c.staged.w13, c.staged.w2, 16, 19, pos, w, 10.0)
        return x, w, slots, pos, want

    c.ask = ask
    return c


def three_buffers(c, x, w, slots, pos):
    """The window's lines for every other format."""
    return c.experts(3, x, slots, w).to(torch.float32) + cs._default_tier_fn(c.staged, x, pos, w)


def one_buffer(ps, c, x, w, slots, pos):
    x = PS.once_fp16(x)
    rows = ps.own(3, x, slots, w)
    assert ps.add(cs._default_tier_fn, c.staged, x, pos, w) is None
    return ps.answer(rows)


def test_the_sums_are_as_near_to_the_exact_result(rtx):
    x, w, slots, pos, want = rtx.ask(75)
    before = apart(three_buffers(rtx, x, w, slots, pos), want)
    ps = PS.PeerSums.of(rtx.experts, 128)
    got = one_buffer(ps, rtx, x.clone(), w, slots, pos)
    assert ps.kind == "rtx" and got.dtype == torch.float32 and apart(got, want) <= 1.02 * before < 3e-3 and ps.n == {"there": 2, "pieces": 0, "anew": 0}
    none = (slots < 0).all(1) & (pos < 0).all(1)
    assert not got[none].any()


def test_the_rows_are_turned_once_in_their_place(rtx):
    """The kernel does the same with bf16 rows for itself: the same bits. A number that is none in fp16 becomes the largest, no number stays none, and nobody turns them twice. MUTANT (a second buffer): another address."""
    x, w, slots, _pos, _want = rtx.ask(40)
    at, kept = x.data_ptr(), x.clone()
    once = PS.once_fp16(x)
    assert once.dtype == torch.float16 and once.data_ptr() == at and torch.equal(once, kept.to(torch.float16)) and PS.once_fp16(once) is once
    run = lambda rows: gt.run(rows, rtx.own.w13, rtx.own.w2, 19, 16, slots, w, 10.0)  # noqa: E731
    assert torch.equal(run(once), run(kept))
    big = torch.tensor([[1e6, -1e6, float("inf"), float("nan"), 65280.0, 1e-3]], dtype=torch.bfloat16)
    got = PS.once_fp16(big.clone())[0]
    assert got[:3].tolist() == [65280.0, -65280.0, 65280.0] and bool(got[3].isnan()) and got[4] == 65280.0 and float(got[5]) == pytest.approx(1e-3, rel=1e-2)
    f = torch.ones(2, 3)
    assert PS.once_fp16(f) is f


@pytest.mark.parametrize("why", ["off", "adds wrongly"])
def test_where_no_kernel_adds_the_others_do_it_in_pieces(rtx, monkeypatch, caplog, why):
    """Switched off in the running server: the kernels with 8-bit activations, as few rows at a time as :func:`rows_beside` says; a card that adds wrongly (GGUF-TILES-ADD NOT IN USE): GGUF-TILES with a call's own sums. Said once."""
    x, w, slots, pos, want = rtx.ask(75)
    asked, whole = [], mg.marlin_masked_moe
    monkeypatch.setattr(PS, "rows_beside", lambda kind, rows, k, places, h, i, serve=False: 48 if serve else 16)
    if why == "off":
        rtx.serves = False
        monkeypatch.setattr(mg, "marlin_masked_moe", lambda h, block, s, ws, mode=None, out_fp32=False: asked.append(len(h)) or gr.exact(h, block.w13, block.w2, block.t1, block.t2, s, ws, 10.0).float())
    else:
        monkeypatch.setattr(gt, "_ADDS", {(0, 16, 19): False})
        monkeypatch.setattr(mg, "marlin_masked_moe", lambda h, *a, **k: asked.append(len(h)) or whole(h, *a, **k))
    ps = PS.PeerSums.of(rtx.experts, 128)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            asked.clear()
            assert apart(one_buffer(ps, rtx, x.clone(), w, slots, pos), want) < 1e-3
    assert asked == ([16, 16, 16, 16, 11] * 2 if why == "off" else [48, 27])
    assert sum(PS.MARK in r.getMessage() and "do not serve" in r.getMessage() for r in caplog.records) == 1


# -- the room ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Card(TorchDispatchMode):
    """A card's memory: what a call makes takes room until its last tensor goes. More than ``room`` bytes are not there. (The bookkeeping is torch.distributed._tools.mem_tracker's: a storage and the end of it.)"""

    def __init__(self, room):
        super().__init__()
        self.room, self.live, self.peak, self.has = int(room), 0, 0, {}

    def _gone(self, key):
        self.live -= self.has.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                st = t.untyped_storage()
                key = st._cdata
                if key not in self.has and st.nbytes():
                    self.has[key] = st.nbytes()
                    weakref.finalize(st, self._gone, key)
                    self.live += st.nbytes()
                    self.peak = max(self.peak, self.live)
                    if self.live > self.room:
                        raise torch.OutOfMemoryError(f"{func}: {st.nbytes()} bytes more, {self.live} of {self.room}")
        return out


def test_the_book_of_the_room_sees_what_comes_and_goes():
    with Card(3000) as card:
        a = torch.zeros(256)
        b = a.view(2, 128)[1:]
        assert card.live == 1024
        del a
        assert card.live == 1024
        del b
        assert card.live == 0
        c = torch.zeros(500)
        with pytest.raises(torch.OutOfMemoryError):
            torch.zeros(500)
        assert card.peak == 4000
        del c


def _slow(h, block, slots, w, mode=None, out_fp32=False):
    """A kernel with 8-bit activations: right, and with the memory its chain is booked at."""
    from flliper.srt.expfmt.formats import gguf as fg

    n, k = slots.shape
    area = torch.empty(max(fg.fused_transient_bytes(n, H, I, k), fg.old_transient_bytes(n, H, I, k)) + fg.first_call_bytes(n, H, k), dtype=torch.uint8)
    y = gr.exact(h, block.w13, block.w2, block.t1, block.t2, slots, w, 10.0)
    del area
    return y.float()


@pytest.mark.parametrize("way", ["tiles", "off", "off, all rows at once", "three buffers"])
def test_a_full_card_and_a_wide_prompt(rtx, monkeypatch, way):
    """Every byte beside what :func:`room_bytes` books is taken (experts live there). A prompt's sub-chunk comes: with GGUF-TILES, and with it switched off in the running server. The result is right and nothing is taken that is not
    booked. Counter-checks: the slow kernels with all the rows, and the three buffers there were, do not fit."""
    n = 1024
    x, w, slots, pos, want = rtx.ask(n)
    ps = PS.PeerSums.of(rtx.experts, n)
    if way.startswith("off"):
        rtx.serves = False
        monkeypatch.setattr(mg, "marlin_masked_moe", _slow)
        monkeypatch.setattr(gr, "exact", _on_the_side(gr.exact))
    if way == "off, all rows at once":
        monkeypatch.setattr(PS, "rows_beside", lambda *_a: n)
    small = n * K * 64 + 65536                                  # (places and weights, a few words a lookup)
    with Card(PS.room_bytes("rtx", n, K, 5, H, I) + small) as card:
        before = torch.zeros((n, H), dtype=torch.bfloat16)      # the answer of the sub-chunk before, on its way
        coming = torch.zeros((n, H), dtype=torch.bfloat16)      # the rows of the next one
        rows = x.clone()
        if way in ("tiles", "off"):
            sums = one_buffer(ps, rtx, rows, w, slots, pos)
            del before
            answer = sums.to(torch.bfloat16)
            assert coming is not None
        else:
            with pytest.raises(torch.OutOfMemoryError):
                (one_buffer(ps, rtx, rows, w, slots, pos) if way.startswith("off") else three_buffers(rtx, rows, w, slots, pos))
    if way in ("tiles", "off"):
        assert apart(answer, want) < 5e-3 and card.peak <= card.room
    if way == "tiles":
        assert card.peak > 0.9 * PS.room_bytes("rtx", n, K, 5, H, I), "the book has room nobody takes"
    assert ps.n["pieces"] == (2 if way == "off" else 0) or "at once" in way


def _on_the_side(exact):
    """The exact result is made on nobody's card."""
    def call(*a):
        from torch.utils._python_dispatch import _disable_current_modes

        with _disable_current_modes():
            return exact(*a)
    return call


def test_the_pieces_fit_at_the_real_sizes():
    """DeepSeek-V4.1's, both kinds of card, as the slow kernels are booked: they fit where the fast ones work, and 16 rows more would not. MUTANT (as many rows as before, 128 and more): does not fit."""
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.layers.moe import formhp_v100_experts_gguf as vg

    h, i, k, n = gr.HIDDEN, gr.INTER, 6, 2048
    slow = {"rtx": lambda r: max(fg.fused_transient_bytes(r, h, i, k), fg.old_transient_bytes(r, h, i, k)) + fg.first_call_bytes(r, h, k) + 4 * h * r, "v100": lambda r: vg.slab_bytes(r, h, i, k) - 4 * h * r}
    for kind, need in slow.items():
        room, rows = PS.work_bytes(kind, n, k, 384, h, i), PS.rows_beside(kind, n, k, 384, h, i)
        assert PS.LEAST <= rows < 128 and need(rows) <= room < need(rows + 16) and room < need(128), kind
    assert gt.work_bytes(PS.rows_beside("rtx", n, k, 384, h, i, True), k, 384, h, i, fp16=True) + 4 * h * PS.rows_beside("rtx", n, k, 384, h, i, True) <= PS.work_bytes("rtx", n, k, 384, h, i)


# -- a V100 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def v100(seat, fused_lib, monkeypatch):  # noqa: F811
    """The library of a card that has shown GGUF-FUSED right (test_gguf_fused_sm70_1229.fine, whose ``lib`` is another file's here), and the experts' rows by layer."""
    v, rows = seat
    monkeypatch.setitem(fu._LIB, "sm70", fused_lib)
    monkeypatch.setattr(fu, "_CHECKED", {(0, *t): True for t in FU.TYPES})
    monkeypatch.setattr(fu, "prepare", lambda _d, a, b, _c: fu.ready(torch.device("cpu"), a, b))
    v._first = v._prompt_kernels()
    assert set(v._first) == {0, 1, 2}
    return v, rows


class Seat:
    """OneCatTierExperts of a card whose rows bear their experts' own numbers."""

    decode_max_tokens = 4

    def __init__(self, lib):
        self.lib = lib

    def ids_of(self, layer, slots):
        return slots

    def __call__(self, layer, h, slots, w):
        return self.lib.partial(layer, h, slots, w).clone()


@pytest.mark.parametrize("serves", [True, False])
@pytest.mark.parametrize("layer", [0, 1, 2])
def test_a_v100_adds_there_too(v100, monkeypatch, layer, serves):
    """The experts of its own, then staged ones; with GGUF-FUSED, and with it switched off by the library's products, as few rows at a time as fit. MUTANTS: the staged ones begin the sums anew; 128 rows at a time."""
    from flliper.srt.layers.moe import formhp_v100_gguf as G
    from flliper.srt.layers.moe import formhp_v100_gguf_cold as VC

    v, rows = v100
    (gu, down), there = rows[layer], [3, 0, 8]
    g = torch.Generator().manual_seed(layer)
    h, w = torch.randn((70, v.H), generator=g).to(torch.bfloat16), torch.rand((70, FU.K), generator=g) + 0.1
    ids = torch.stack([torch.randperm(FU.E, generator=g)[:FU.K] for _ in range(70)]).to(torch.int32)
    place = (sum(torch.where(ids == e, r + 1, 0) for r, e in enumerate(there)) - 1).to(torch.int32)
    want = gr.exact(h, gu, down, *FU.TYPES[layer], torch.where(torch.isin(ids, torch.tensor([*FU.HELD, *there])), ids, -1), w, 10.0)
    tail = G.guard_tail_bytes(FU.TYPES[layer][1], v.I)
    flat = torch.zeros(3 * down[0].numel() + tail, dtype=torch.uint8)
    staged = NS(layer=layer, w13=gu[there].clone(), w2=flat[: 3 * down[0].numel()].view(3, *down.shape[1:]).copy_(down[there]))
    monkeypatch.setattr(PS, "rows_beside", lambda *_a: 32)
    if not serves:
        monkeypatch.setenv(fu.ENV, "0")
    slabs, whole = [], v._lanes_of
    monkeypatch.setattr(v, "_lanes_of", lambda L, x, *a: slabs.append(len(x)) or whole(L, x, *a))
    ps = PS.PeerSums.of(Seat(v), 2048)
    x = PS.once_fp16(h.clone())
    sums = ps.own(layer, x, ids, w)
    own = sums.clone()
    ps.add(VC.tier_fn(v), staged, x, place, w)
    assert ps.kind == "v100" and ps.answer(sums) is sums and not torch.equal(own, sums)
    assert off(sums, want) < (1.5e-3 if serves else 3e-2)
    assert slabs == ([70, 70] if serves else [32, 32, 6] * 2) and ps.n == ({"there": 2, "pieces": 0, "anew": 0} if serves else {"there": 0, "pieces": 2, "anew": 0})
    with pytest.raises(FU.vg.V100ExpertsError):
        v.staged(layer, x, place, w, {"w13": staged.w13, "w2": staged.w2}, out=torch.zeros((70, v.H), dtype=torch.float16))
    short = ps.own(layer, x[:3], ids[:3], w[:3])                 # (a round's rows)
    assert off(short, gr.exact(h[:3], gu, down, *FU.TYPES[layer], torch.where(torch.isin(ids[:3], torch.tensor(FU.HELD)), ids[:3], -1), w[:3], 10.0)) < 3e-2


def test_a_v100_that_writes_over_the_sums_is_wrong_at_the_start(fused_lib, monkeypatch):  # noqa: F811
    """The start's question to GGUF-FUSED is one that adds to sums that stand there. RED before: a kernel that begins them anew passed, all it was given were zeros."""
    whole, size = fu.sorted_lanes, []

    def sees(x, tok, w, first, inter, t1, t2, experts, limit, out, lib=None):
        before = out.clone()
        whole(x, tok, w, first, inter, t1, t2, experts, limit, out, lib)
        size.append(float(before.norm() / (out - before).norm()))

    def anew(x, tok, w, first, inter, t1, t2, experts, limit, out, lib=None):
        out.zero_()
        whole(x, tok, w, first, inter, t1, t2, experts, limit, out, lib)

    monkeypatch.setattr(fu, "sorted_lanes", sees)
    assert fu.prepare(torch.device("cpu"), 19, 16, 10.0, H, I, kind="sim")
    assert size and all(0.3 < s < 3.0 for s in size), size       # (as large as the result: at the real sizes a row is 1/800 of it, and forgetting that much would pass)
    monkeypatch.setattr(fu, "_CHECKED", {})
    monkeypatch.setattr(fu, "sorted_lanes", anew)
    assert not fu.prepare(torch.device("cpu"), 19, 16, 10.0, H, I, kind="sim")


# -- the order -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Stream:
    """A stream of a made-up card: what is given to it runs one behind the other, and behind what it was told to wait for; nothing else is certain."""

    def __init__(self, card):
        self.card, self.last, self.waits = card, None, set()

    def wait_stream(self, other):
        if other.last is not None:
            self.waits.add(other.last)

    def launch(self):
        n = len(self.card.behind)
        direct = self.waits | ({self.last} if self.last is not None else set())
        self.card.behind.append(direct.union(*(self.card.behind[m] for m in direct)) if direct else set())
        self.last, self.waits = n, set()


def play(monkeypatch, make, uses):
    """``uses``: (stream, "adds" / "reads") one behind the other. -> the pairs of uses of the same sums of which one does not certainly come behind the other, two readers excepted."""
    card = NS(behind=[], now=None, kept=[])
    streams = [Stream(card) for _ in range(3)]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: card.now)
    card.now = streams[uses[0][0]]
    sums = make(NS(is_cuda=True, device="card", record_stream=card.kept.append))
    for s, what in uses:
        card.now = streams[s]
        sums.behind() if not hasattr(sums, "reads") or what == "adds" else sums.reads()
        streams[s].launch()
    loose = [(a, b) for b in range(len(uses)) for a in range(b) if a not in card.behind[b] and "adds" in (uses[a][1], uses[b][1])]
    return loose, card.kept


def test_nobody_reads_too_early_and_no_two_add_at_once(monkeypatch):
    """Whatever stream a call or the answer comes from. On one stream nothing is waited for. Counter-checks: sums that nobody waits for are found, and those that only know their last writer (the next one writes over what is still
    being read)."""
    g = torch.Generator().manual_seed(3)
    for _ in range(50):
        uses = [(int(s), "adds" if a else "reads") for s, a in zip(torch.randint(0, 3, (12,), generator=g), torch.randint(0, 3, (12,), generator=g))]
        assert play(monkeypatch, PS.Sums, uses)[0] == []
    alone = [(1, "adds"), (1, "adds"), (1, "reads"), (1, "adds")]
    loose, kept = play(monkeypatch, PS.Sums, alone)
    assert loose == [] and kept == []
    _loose, kept = play(monkeypatch, PS.Sums, [(0, "adds"), (2, "reads"), (2, "adds")])
    assert len(kept) == 1                                        # (the memory is held for the stream that came later)

    class NobodyWaits(PS.Sums):
        def behind(self):
            return self.rows

    class OnlyWriters(PS.Sums):
        def reads(self):
            now = self._now()
            if now != self.last:
                now.wait_stream(self.last)
            return self.rows

    assert (0, 1) in play(monkeypatch, NobodyWaits, [(0, "adds"), (1, "adds")])[0]
    assert play(monkeypatch, OnlyWriters, [(0, "adds"), (1, "reads"), (0, "adds")])[0] == [(1, 2)]
    assert play(monkeypatch, PS.Sums, [(0, "adds"), (1, "reads"), (0, "adds")])[0] == []


def test_every_call_asks_for_its_turn(rtx, monkeypatch):
    """The staged experts and the answer, whichever way they go. MUTANT (one of them takes the rows as they are): its name is missing."""
    seen, whole = [], PS.Sums.behind
    monkeypatch.setattr(PS.Sums, "behind", lambda self: seen.append(sys._getframe(1).f_code.co_name) or whole(self))
    monkeypatch.setattr(mg, "marlin_masked_moe", _slow)
    monkeypatch.setattr(PS, "rows_beside", lambda *_a: 16)
    x, w, slots, pos, _want = rtx.ask(20)
    ps = PS.PeerSums.of(rtx.experts, 128)
    for rtx.serves, turns in ((True, ["add", "answer"]), (False, ["_in_pieces", "add", "_in_pieces", "answer"])):
        seen.clear()
        one_buffer(ps, rtx, x.clone(), w, slots, pos)
        assert seen == turns


# -- the server's window --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Played(PS.PeerSums):
    """The window's calls with the reference's experts. ``breaks``: calls left that give up when they have added a part."""

    breaks = 0
    #: the sums before these, and how often they were still there when new ones began
    last, held = None, 0

    def own(self, layer, h, slots, w):
        assert h.dtype == torch.float16
        self.sums = None
        self.held += self.last is not None and self.last() is not None
        self.sums = PS.Sums(self.experts(layer, h.to(torch.bfloat16), slots, w))
        self.last = weakref.ref(self.sums.rows)
        self.n["there"] += 1
        return self.sums.rows

    def _staged(self, call, staged, h, pos, w, rows):
        y = call(staged, h.to(torch.bfloat16), pos, w)
        if self.breaks and bool(y.any()):
            self.breaks -= 1
            rows[: len(rows) // 2 + 1] += y[: len(rows) // 2 + 1]
            raise RuntimeError("the launch failed")
        rows += y
        self.n["there"] += 1


@pytest.fixture
def partners(rig, monkeypatch):  # noqa: F811
    """Both partners stage as a card does (a table of places a window), and add up in one buffer. -> {rank: its sums}"""
    import formhp_wp11_kit as kit

    n = kit.COUNTS[TIER_CPU]
    for peer in rig.peers.values():
        ex, whole = peer.cold, peer.cold.stage_finish

        def tier_fn(staged, h, pos, w):
            slots = torch.where(pos >= 0, staged.rows[pos.clamp(min=0).long()], -1)
            return fw.reference_masked_partial(rig.arenas[TIER_CPU].apply, staged.layer, h, slots, w)

        def finish(pending, whole=whole):
            st = whole(pending)
            if st is None:
                return None
            rows = torch.tensor([int(r) for r in st.rows])
            table = torch.full((n + 1,), -1, dtype=torch.int32)
            table[rows + 1] = torch.arange(len(rows), dtype=torch.int32)
            return PC._Staged(st.layer, st.rows, NS(layer=st.layer, rows=rows), table, st.experts, st.nbytes)

        ex._stream = NS(tier_fn=tier_fn)
        ex.stage_finish = finish
        peer._psums = Played(peer.experts, "rtx", 8)
    return {rank: peer._psums for rank, peer in rig.peers.items()}


def test_a_pass_comes_out_and_every_lookup_is_counted_once(rig, counted, partners):  # noqa: F811
    """The rig holds the result against the dense reference, and no sub-chunk begins while the sums of the one before still take room. MUTANTS: the staged ones are not added; they are not told to FORMHP-PASS-TALLY; the window
    keeps its sums until it has new ones."""
    for _ in range(3):
        rig.forward(ROWS)
        p, wrong, _n = counted()
        assert not p.failed and wrong == []
    assert all(ps.n["there"] > ps.n["anew"] == 0 and not ps.held for ps in partners.values()) and any(isinstance(p.cold._stream.tier_fn, T.Watched) for p in rig.peers.values())
    assert sum(int(p.cold.stats["experts"]) for p in rig.peers.values()) > 0, "no partner had a share: nothing was added"


def test_a_call_that_gave_up_half_way_leaves_nothing_in_the_sums(rig, counted, partners):  # noqa: F811
    """The card begins its sums anew with its own experts, the host computes the share. MUTANT (without ``anew``): half of the share is in the sums twice."""
    for ps in partners.values():
        ps.breaks = 1
    rig.forward(ROWS)
    p, wrong, _n = counted()
    gave_up = [r for r, ps in partners.items() if not ps.breaks]
    assert gave_up and all(partners[r].n["anew"] == 1 and rig.peers[r].cold.stats["failures"] == 1 for r in gave_up)
    assert not p.failed and wrong == [] and not any(ps.held for ps in partners.values())


def test_a_share_that_fails_behind_its_count(rig, counted, partners):  # noqa: F811
    """All of it stands in the sums and is counted, then the executor fails behind the call (its clock's events, no memory): the sums begin anew, and the count goes back. MUTANTS (one of the two is left out): the share is there twice, or counted twice."""
    left = {}
    for rank, peer in rig.peers.items():
        left[rank] = 1

        def apply(staged, h, slots, w, rank=rank, whole=peer.cold.apply, **k):
            y = whole(staged, h, slots, w, **k)
            assert y is None, "the sums are the window's"
            if left[rank] and bool(torch.isin(slots, staged.mb.rows).any()):
                left[rank] -= 1
                raise RuntimeError("no event left")
            return y

        peer.cold.apply = apply
    rig.forward(ROWS)
    p, wrong, _n = counted()
    failed = [rank for rank, n in left.items() if not n]
    assert failed and all(partners[r].n["anew"] == 1 and rig.peers[r].cold.stats["failures"] == 1 for r in failed)
    assert not p.failed and wrong == [] and not any(ps.held for ps in partners.values())


def test_a_start_of_gguf_experts_that_goes_without_says_why(monkeypatch, caplog):
    """Another format's says nothing: nobody waits for it there. Else either ON or NOT IN USE stands in the log of every partner."""
    from flliper.srt import formhp_expert_format as ef

    block, library = object.__new__(ga.GgufArenaBlock), lambda **k: NS(lib=NS(**{"fmt": "gguf", "act": "q8_1", "adds_into": True, **k}))

    def said(experts, fmt="gguf"):
        monkeypatch.setattr(ef, "current", lambda: NS(name=fmt))
        caplog.clear()
        with caplog.at_level(logging.INFO):
            got = PS.PeerSums.of(experts, 8)
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(PS.MARK)]
        assert (got is not None) == any(" ON " in x for x in lines) and len(lines) <= 1
        return lines[0] if lines else ""

    assert " ON (GGUF experts of a V100)" in said(library()) and " ON (GGUF experts of an RTX card)" in said(NS(arenas=NS(blocks={0: block})))
    assert "NOT IN USE: 1 of 2 layers" in said(NS(arenas=NS(blocks={0: block, 1: object()}))) and "arithmetic fp16" in said(library(act="fp16")) and "NOT IN USE: 0 of 0 layers" in said(object())
    assert said(NS(lib=NS(fmt="exl3")), "exl3") == "" and said(object(), "nvfp4") == ""
    monkeypatch.setattr(PS, "_ON", {"on": False})
    assert f"NOT IN USE: {PS.ENV}=0 at the start" in said(library()) and said(NS(lib=NS(fmt="exl3")), "exl3") == ""


def test_other_formats_keep_their_lines(rig, counted, monkeypatch):  # noqa: F811
    """EXL3, NVFP4 and whatever is no GGUF: not a line of this file runs in their windows, the experts get the rows as they came, and the executor is asked as ever."""
    exl3, marlin = NS(lib=NS(fmt="exl3", adds_into=True, act="")), NS(arenas=NS(blocks={0: object(), 1: object()}))
    mixed = NS(arenas=NS(blocks={0: object.__new__(ga.GgufArenaBlock), 1: object()}))
    library = lambda **k: NS(lib=NS(**{"fmt": "gguf", "act": "q8_1", "adds_into": True, **k}))  # noqa: E731
    assert [PS.PeerSums.of(e, 8) for e in (exl3, marlin, mixed, object(), library(act="fp16"), library(adds_into=False), next(iter(rig.peers.values())).experts)] == [None] * 7
    assert PS.PeerSums.of(library(), 8).kind == "v100"
    for name in ("once_fp16", "rows_beside", "Sums"):
        monkeypatch.setattr(PS, name, lambda *_a, **_k: pytest.fail(name))
    for name in ("own", "add", "anew", "answer", "sent", "end_pass"):
        monkeypatch.setattr(PS.PeerSums, name, lambda *_a, **_k: pytest.fail(name))
    monkeypatch.setattr(PV, "row_takes", lambda *_a: pytest.fail("the price"))
    kinds, asked = set(), []
    for peer in rig.peers.values():
        own, apply = peer.experts, peer.cold.apply
        peer.experts = lambda layer, h, s, w, own=own: kinds.add(h.dtype) or own(layer, h, s, w)
        peer.cold.apply = lambda *a, apply=apply, **k: asked.append((len(a), k)) or apply(*a, **k)
    rig.forward(ROWS)
    p, wrong, _n = counted()
    assert not p.failed and wrong == [] and kinds == {torch.bfloat16} and asked and set(map(str, asked)) == {"(4, {})"}


def test_the_switch_is_read_once(monkeypatch):
    """Experts may live where the other buffers stood: whoever turns the switch in a running server turns nothing."""
    experts = NS(lib=NS(fmt="gguf", act="q8_1", adds_into=True))
    assert PS.PeerSums.of(experts, 8) is not None
    monkeypatch.setenv(PS.ENV, "0")
    assert PS.on() and PS.PeerSums.of(experts, 8) is not None
    monkeypatch.setattr(PS, "_ON", {})
    assert not PS.on() and PS.PeerSums.of(experts, 8) is None
    from flliper.srt import formhp_pf2b_switches as S

    assert PS.ENV not in S.NAMES


# -- the price -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_price_goes_down_with_the_first_whole_pass_and_not_before(monkeypatch):
    said = []
    monkeypatch.setattr(PV, "row_takes", lambda n, who: said.append(n))
    ps = PS.PeerSums(None, "rtx", 2048)

    def passed(chunks, **more):
        for k, v in more.items():
            ps.n[k] += v
        ps.end_pass(chunks)
        return list(said)

    assert passed(1, there=2) == []                              # one sub-chunk: no wide pass
    assert passed(3) == []                                       # nothing went this way
    assert passed(3, there=5, pieces=1) == [] and passed(3, there=5, anew=1) == []
    ps.n["there"] += 6
    ps.end_pass(3, relief=True)
    assert said == []                                            # (experts of a slow seat beside them have buffers of their own)
    assert passed(3, there=6) == [PS.ROW_BYTES] and passed(3, there=6) == [PS.ROW_BYTES]                    # once
    assert passed(3, pieces=6) == [PS.ROW_BYTES]                 # (the other kernels do with the same room: it stays)


def test_the_boards_price(monkeypatch):
    """The slope's floor on the card and on the board, down and never up, and nothing where there is no board."""
    C = PV._cols()
    share = NS(stats=torch.zeros((6, 1024), dtype=torch.float64).numpy())
    monkeypatch.setattr(PV, "_P", dict(PV._P))
    PV.attach_peer(share, 2, torch.device("cpu"))
    PV.set_room_geometry(2048, 17.4, 5120)
    row, mib = share.stats[2], 1 << 20
    assert row[C.ST_PV_PHYS] == 16 * 5120 / mib == PV._P["phys"]
    PV.row_takes(PS.ROW_BYTES, "x")
    assert row[C.ST_PV_PHYS] == 8 * 5120 / mib == PV._P["phys"]
    PV.row_takes(12, "x")
    assert row[C.ST_PV_PHYS] == 8 * 5120 / mib
    passes = [(n, 30.0 + 0.05 * n) for n in (300, 600, 900, 1200, 1500, 1800, 2048, 2048)]                 # what a row takes now: less than the old floor
    assert PV.fit_room(passes, float(PV._P["phys"]))[1] == pytest.approx(0.05, rel=0.05) and PV.fit_room(passes, 16 * 5120 / mib)[1] == pytest.approx(16 * 5120 / mib)
    PV.detach_peer()
    PV.row_takes(4, "x")
    assert PV._P["phys"] == 8 * 5120 / mib
