"""qwen-vorlauf-1223: a wide prompt pass brings a layer's earlier cells ONCE, whole, and while the layers before it compute (formhp_kvstream, THE ROLLING ARENA).

Device, runs 7 and 8 of 23.12.2026, a pass of 14 336 rows at 57-72k cells: 60-88 ms of the 5090 to find the cells the picks name (92-100 % of all), 95-110 ms to bring them, in each of the pass's
two ranges again.

Driven here: the real streamed pool (its host copy, its writer, its gather, the g++ build of the stream kernels), the real backend's extend with a prefix, the real admission, holder and pass end.
The card's two streams are played: what the loads' stream copies lands as LATE as the card may do it, at the moment the attention's stream waits for it; and it must be queued behind every attention
launched before. The attention itself is the reference on the CPU, so equal outputs mean equal cells at every pick.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_kvint8 as ki
from flliper.srt import formhp_kvstream as ks
from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
from flliper.srt.layers.attention.qsa import sparse_attn as sa
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
PAGE, LAYERS, IDS, TOPK, DIM = 16, 3, (3, 7, 11), 6, 32


class _L:
    scaling = 0.0625
    tp_q_head_num, tp_k_head_num, head_dim = 4, 2, DIM

    def __init__(self, layer_id):
        self.layer_id = layer_id


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("FLLIPER_FORMHP_KVS_ROLL", "FLLIPER_FORMHP_KVS_ROLL_AHEAD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_AHEAD_GATHER", "0")       # (the copy engine's way; the kernel that takes over from it: test_v100_ahead_gather_1226)
    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 1)
    monkeypatch.setattr(sa, "_get_best_config", lambda total_q: (16, 4, 1))
    ks.reset_holders_for_tests()
    ks.reset_arena_for_tests()
    fe.reset_for_tests()
    yield
    ks.reset_holders_for_tests()
    ks.reset_arena_for_tests()
    ks.note_geometry(0)
    ks.note_arena_backend(False)
    ks.take_staged_peak()
    ks.take_attn_stage(emit=False)
    ks._STAGE["reqs"] = ()
    ks.set_pass(None)
    ks._reset_for_tests()
    fe.reset_for_tests()


@pytest.fixture()
def pool():
    ks._reset_for_tests()
    ks.configure(8, 2051)
    return ks.pool_class()(size=1024 - PAGE, page_size=PAGE, dtype=torch.float16, head_num=2, head_dim=DIM, layer_num=LAYERS, device="cpu", enable_memory_saver=False)


@pytest.fixture()
def pool8(monkeypatch):
    """The device's cells: packed int8 with their scales, one row of bytes a cell."""
    monkeypatch.setattr(sys.modules[__name__], "DIM", 256)
    monkeypatch.setattr(_L, "head_dim", 256)
    ks._reset_for_tests()
    ki._reset_for_tests()
    geo = ki.configure(2, 256)
    ks.configure(8, 2051, int8_geometry=geo)
    yield ks.pool_class()(size=1024 - PAGE, page_size=PAGE, dtype=torch.uint8, head_num=1, head_dim=geo.row_bytes, layer_num=LAYERS, device="cpu", enable_memory_saver=False)
    ki._reset_for_tests()


class _Card:
    """The card's two streams. ``launched`` = the attentions the main stream was given; a side copy is taken out of the place again when its block ends and lands at the main stream's wait."""

    def __init__(self, monkeypatch, joins=True):
        self.launched, self.late, self.log, self.joins = 0, [], [], joins
        card = self

        class Event:
            def __init__(self, *a, **k):
                self.mark, self.on = None, None

            def record(self, stream=None):
                self.mark, self.on = card.launched, stream

        class Stream:
            def __init__(self, name):
                self.name, self.seen = name, -1

            def wait_event(self, ev):
                if self.name == "side":
                    assert ev.on is card.main
                    self.seen = ev.mark
                elif card.joins:
                    for e, k, v, h in [x for x in card.late if x[0] is ev]:
                        h.k[:k.shape[0]] = k
                        h.v[:v.shape[0]] = v
                    card.late = [x for x in card.late if x[0] is not ev]
                    card.log.append("join")

        class On:
            def __init__(self, stream):
                self.s = stream

            def __enter__(self):
                self.h = next(x for x in ks._HOLD.values() if x.arena)
                self.was = (self.h.k.clone(), self.h.v.clone())

            def __exit__(self, *exc):
                assert self.s.seen == card.launched, "the copy must be queued behind every attention launched so far"
                now = (self.h.k.clone(), self.h.v.clone())
                self.h.k.copy_(self.was[0])
                self.h.v.copy_(self.was[1])
                card.pending = (now, self.was, self.h)

        self.main, self.side = Stream("main"), Stream("side")
        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(torch.cuda, "stream", On)
        monkeypatch.setattr(ks, "_main_stream", lambda dev: card.main)
        monkeypatch.setattr(ks, "_side_stream", lambda dev: card.side)
        rec = Event.record

        def record(ev, stream=None):
            rec(ev, stream)
            if stream is card.side and getattr(card, "pending", None):           # the end of a load: what it wrote waits for the join
                (k, v), (k0, v0), h = card.pending
                rows = int((k != k0).any(dim=1).nonzero().max()) + 1 if bool((k != k0).any()) else 0
                rows = max(rows, int((v != v0).any(dim=1).nonzero().max()) + 1 if bool((v != v0).any()) else 0)
                card.late.append((ev, k[:rows], v[:rows], h))
                card.pending = None

        Event.record = record


def _kernel(card, seen):
    def ck(q, k, v, topk, cu_q, cu_k, kv_lens, scaling, max_q=None):
        n = int(kv_lens[0])
        rows = torch.where((topk >= 0) & (topk < n), topk, -1)
        seen.append(n)
        if card is not None:
            assert k.shape[0] == n and v.shape[0] == n                             # a view of exactly the sequence's cells
            card.launched += 1
        return _attend(q, k, v, rows, scaling)

    return ck


def _attend(q, k, v, rows, scaling):
    live, at = rows >= 0, rows.clamp(min=0).long()
    of = torch.arange(q.shape[1]) // (q.shape[1] // k.shape[1])                    # which K/V head a query head reads
    w = torch.einsum("mhd,mthd->mht", q.float(), k[at][:, :, of].float()) * scaling
    w = torch.softmax(w.masked_fill(~live[:, None, :], float("-inf")), -1)
    return torch.einsum("mht,mthd->mhd", w, v[at][:, :, of].float()).to(q.dtype)


class _Chat:
    """A prompt of ``end`` cells on whole pages scattered through the pool; ``cached`` cells of it lie in the host copy before it starts (an earlier turn, or a load-back)."""

    def __init__(self, pool, end, cached=0, rid="a", seed=5, free=None, scatter=True):
        self.pool, self.end, self.rid, self.cached = pool, end, rid, cached
        g = torch.Generator().manual_seed(seed)
        pages = free if free is not None else list(range(1024 // PAGE - 1))
        n = -(-end // PAGE)
        take = [pages.pop(int(torch.randint(0, len(pages), (1,), generator=g))) if scatter else pages.pop(0) for _ in range(n)]
        self.slots = (torch.tensor(take).repeat_interleave(PAGE) * PAGE + torch.arange(n * PAGE) % PAGE)[:end].to(torch.int32)
        self.kv = [(torch.randn(end, 2, DIM, generator=g).to(torch.float16), torch.randn(end, 2, DIM, generator=g).to(torch.float16)) for _ in range(LAYERS)]
        if cached:
            for i in range(LAYERS):
                pool.set_kv_buffer(_L(i), self.slots[:cached].long(), self.kv[i][0][:cached], self.kv[i][1][:cached])


class _OnCard(torch.Tensor):
    """Queries that say they are on a card: the model's whole extend path runs with them."""

    is_cuda = property(lambda self: True)


class _Server:
    """The backend over the streamed pool (the QSA layers have the model's ids 3, 7, 11), a page table with one row a chat, and a pass as the model runs it: layer by layer, range A before B."""

    def __init__(self, pool, chats, monkeypatch, card=None, wait=None):
        self.pool, self.chats, self.card, self.seen, self.waits, self.whole = pool, chats, card, [], [], False
        r2t = self.table = torch.zeros(len(chats) + 1, 1024, dtype=torch.int32)
        for i, c in enumerate(chats):
            r2t[i + 1, : c.end] = c.slots

        def waited(layer_id):
            self.waits.append(int(layer_id))
            if wait is not None:
                wait(int(layer_id))

        hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=lambda g: pool.get_key_buffer(IDS.index(g)), get_value_buffer=lambda g: pool.get_value_buffer(IDS.index(g)),
                                       set_kv_buffer=lambda layer, loc, k, v: pool.set_kv_buffer(_L(IDS.index(layer.layer_id)), loc, k, v), _transfer_full_attention_id=lambda g: IDS.index(g),
                                       _wait_for_layer=waited)
        runner = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t), device="cpu", model_config=None, is_draft_worker=False)
        self.b = be.QwenSparseAttnBackend(runner)
        assert ks._STAGE["arena_backend"] and ks._STAGE["arena_roll"]
        monkeypatch.setattr(be, "sparse_gqa_fwd_interface_triton_ck", _kernel(card, self.seen))

        def own(q, k, v, longest, topk, cu_q, scaling):                                # a prompt's first rows, on the K / V they bring along
            assert cu_q.tolist() == [0, q.shape[0]] and k.shape[0] == longest
            if card is not None:
                card.launched += 1
            return _attend(q, k, v, torch.where(topk < longest, topk, -1), scaling)

        monkeypatch.setattr(be, "sparse_gqa_fwd_interface_triton", own)
        self.mp = monkeypatch

    def admit(self, spans, left=1 << 40):
        """CHUNK-FIT's word for the coming pass: ``spans`` = [(chat, first row, rows)]."""
        ks.set_pass_requests([(p, c.end - p) for c, p, m in spans])
        rows = sum(m for _, _, m in spans)
        classic = ks.staging_need_bytes(rows, spans[0][1])
        ks.note_priced(classic)
        return ks.arena_admit(rows, left, classic)

    def run(self, spans, cut=None, layers=range(LAYERS), breaks=None):
        """One pass over ``spans``; ``cut`` = rows of range A of the LONGEST request (None: one piece; a tuple: the ends of all ranges but the last). -> the outputs, layer by layer, in row
        order."""
        parts = [spans]
        if cut:
            c, p, m = spans[-1]
            ends = [0] + list(cut if isinstance(cut, tuple) else (cut,)) + [m]
            parts = [(spans[:-1] if a == 0 else []) + [(c, p + a, b - a)] for a, b in zip(ends[:-1], ends[1:])]
        out = []
        with ks.stage_pass_scope(True):
            for li in layers:
                rows = []
                for child, part in enumerate(parts):
                    if cut:
                        pfo._TLS.wf, pfo._TLS.child = types.SimpleNamespace(_green=True, K=len(parts)), child
                    try:
                        rows.append(self._layer(li, part))
                    finally:
                        pfo._TLS.wf = None
                    if breaks is not None:
                        breaks(li, child)
                out.append(torch.cat(rows))
        return out

    def _layer(self, li, part):
        lens = [m for _, _, m in part]
        ends = [p + m for _, p, m in part]
        fb = types.SimpleNamespace(req_pool_indices=torch.tensor([self.chats.index(c) + 1 for c, _, _ in part]), rids=[c.rid for c, _, _ in part], kvs_end_lens=[c.end for c, _, _ in part],
                                   extend_seq_lens_cpu=lens, orig_seq_lens=torch.tensor(ends), seq_lens_cpu=torch.tensor(ends), seq_lens=torch.tensor(ends), forward_mode=None,
                                   out_cache_loc=torch.cat([c.slots[p: p + m] for c, p, m in part]).long(), num_token_non_padded_cpu=None, spec_info=None,
                                   extend_seq_lens=torch.tensor(lens))
        q, idx = [], []
        for c, p, m in part:
            for r in range(p, p + m):                                             # a row's query and picks belong to the row, however the pass is cut
                g = torch.Generator().manual_seed(100000 * li + 1000 * self.chats.index(c) + r)
                q.append(torch.randn(4, DIM, generator=g))
                t = torch.randint(0, r + 1, (TOPK,), generator=g)
                t[0], t[-1] = r, (-1 if r % 3 else p + m + 7)                     # its own cell; a lane that names nothing, or a cell behind the sequence
                idx.append(t)
        q, idx = torch.stack(q).to(torch.float16), torch.stack(idx).to(torch.int32)
        layer = _L(IDS[li])
        k = torch.cat([c.kv[li][0][p: p + m] for c, p, m in part])
        v = torch.cat([c.kv[li][1][p: p + m] for c, p, m in part])
        if self.whole:
            return self.b._forward_extend_impl(q.as_subclass(_OnCard), k, v, layer, fb, topk_indices=idx).as_subclass(torch.Tensor)
        roll = self.b._roll_use(layer, fb)
        self.b._set_kv_buffer(fb, layer, k, v)
        return self.b._forward_streamed_prefix_extend(q, layer, fb, idx, ends, lens, roll=roll)


def _passes(c, sizes):
    p, out = c.cached, []
    for m in sizes:
        out.append((p, m))
        p += m
    assert p == c.end
    return out


def _both(pool, monkeypatch, make, sizes, cut, left=1 << 40, judge=True, whole=False, **kw):
    """The same prompt with the staged form (the switch off) and with the rolling arena. ``judge`` False = without the arena's own self-tests; ``whole`` = through the model's whole extend."""
    if not judge:
        monkeypatch.setattr(ks, "arena_selftest_due", lambda n, how="": False)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "0")
    c = make()
    s = _Server(pool, [c], monkeypatch)
    s.whole, ref = whole, []
    for p, m in _passes(c, sizes):
        s.admit([(c, p, m)])
        assert ks._STAGE["arena_cap"] == 0
        ref.append(s.run([(c, p, m)], cut=cut))
    monkeypatch.delenv("FLLIPER_FORMHP_KVS_ROLL")
    ks.reset_holders_for_tests()
    ks.reset_arena_for_tests()
    ks.take_attn_stage(emit=False)
    c = make()
    card = _Card(monkeypatch, **kw)
    s = _Server(pool, [c], monkeypatch, card)
    s.whole, got = whole, []
    for p, m in _passes(c, sizes):
        s.admit([(c, p, m)], left)
        assert ks._STAGE["arena_cap"] == c.end, ks._STAGE["arena_why"]
        got.append(s.run([(c, p, m)], cut=cut))
    return ref, got, s, card


def _equal(ref, got):
    return all(torch.equal(x, y) for a, b in zip(ref, got) for x, y in zip(a, b))


# --------------------------------------------------------------------------------------------------------------------------------------------- the same cells
@pytest.mark.parametrize("cut", [None, 24])
@pytest.mark.parametrize("cached", [0, 48, 53])                                    # a new prompt, a cached prefix of whole pages, one that ends inside a page
def test_every_row_attends_to_the_same_cells_as_before(pool, monkeypatch, cut, cached):
    sizes = [64, 64, 64, 40 - cached % PAGE]
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, cached + sum(sizes), cached), sizes, cut)
    assert _equal(ref, got)
    assert not card.late and not [h for h in ks._HOLD.values() if h.arena]         # the prompt is through: every load was waited for, the place is given back
    st = ks.take_arena_stats()
    assert not st["fallbacks"] and st["ahead"] == 3 * (LAYERS - 1) and st["judged"] == dict.fromkeys(("own", "ahead", "load") if cut or not cached else ("ahead", "load"), "OK")


@pytest.mark.parametrize("cut", [None, 24])
def test_the_models_whole_extend_goes_this_way(pool, monkeypatch, cut):
    """``_forward_extend_impl``: the prompt's first rows attend on their own K / V; what the writer laid into the place then serves range B, and nothing is brought for it."""
    monkeypatch.setattr(ks, "attn_events", lambda q: None)
    monkeypatch.setattr(ks, "compact_events", lambda q: None)
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], cut, judge=False, whole=True)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and not st["fallbacks"] and st["ahead"] == 2 * (LAYERS - 1) and st["prefix_cells"] == LAYERS * (64 + 128)
    ends = {None: ([], [128], [192]), 24: ([64], [88, 128], [152, 192])}[cut]            # the sequence's length at every attention over a prefix, pass by pass
    assert s.seen == [n for one in ends for _ in range(LAYERS) for n in one]


def test_a_layers_prefix_comes_once_a_pass_and_ahead_of_it(pool, monkeypatch):
    sizes = [64, 64, 64]
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), sizes, 32, judge=False)
    st = ks.take_arena_stats()
    assert st["prefix_cells"] == LAYERS * (64 + 128)                              # the staged form: both ranges, every layer: LAYERS * (32 + 64 + 64 + 96 + 128 + 160 ...)
    assert st["ahead"] == 2 * (LAYERS - 1) == card.log.count("join") and s.waits.count(7) and s.waits.count(11)      # the pass's first layer brings its own when it comes
    assert s.seen == [n for p, m in _passes(s.chats[0], sizes) for _ in range(LAYERS) for n in (p + 32, p + m)]


def test_three_ranges_the_place_goes_on_behind_the_last_one(pool, monkeypatch):
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], (16, 40), judge=False)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and st["prefix_cells"] == LAYERS * (64 + 128) and st["ahead"] == 2 * (LAYERS - 1)


def test_mutant_without_the_join_the_attention_reads_the_layer_before(pool, monkeypatch):
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], 32, judge=False, joins=False)
    assert not _equal(ref, got)


def test_the_self_test_finds_wrong_cells_serves_the_right_ones_and_ends_the_arena(pool, monkeypatch):
    """The same fault with the self-test on: the first call whose cells came ahead is judged against the host copy and answered with the reference; the pass's further layers (the next one's
    prefix would have come ahead, too) and the passes behind stage their cells."""
    c = _Chat(pool, 192, 64)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "0")
    s = _Server(pool, [c], monkeypatch)
    s.admit([(c, 64, 64)])
    ref = s.run([(c, 64, 64)], cut=None)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "1")
    ks.reset_holders_for_tests()
    s = _Server(pool, [c], monkeypatch, _Card(monkeypatch, joins=False))
    s.admit([(c, 0, 64)])
    s.run([(c, 0, 64)])
    s.admit([(c, 64, 64)])
    got = s.run([(c, 64, 64)])
    assert _equal([ref], [got]) and ks.take_arena_stats()["judged"].get("ahead") == "FAILED" and not ks.arena_on()
    assert not [h for h in ks._HOLD.values() if h.arena and h.k is not None] and ks.take_arena_stats()["allocs"] == 1      # given back, and not made again for the third layer
    s.admit([(c, 128, 64)])
    assert ks._STAGE["arena_cap"] == 0 and ks._STAGE["arena_why"] == "switch-off"


def test_the_int8_cells_of_the_device_come_the_same_way(pool8, monkeypatch):
    shapes = {"0": set(), "1": set()}

    def rows_kernel(q, k, v, rows, scaling, kv_int8=None):
        assert kv_int8 is not None and rows.dtype == torch.int32 and rows.is_contiguous() and k.is_contiguous() and v.is_contiguous() and int(rows.max()) < k.shape[0]
        shapes[os.environ.get("FLLIPER_FORMHP_KVS_ROLL", "1")].add((tuple(k.shape[1:]), k.dtype, tuple(v.shape[1:]), v.dtype))
        for c in (card for card in cards if card is not None):
            c.launched += 1
        k, v = (ki.dequantize_rows(x, 2, 256, dtype=torch.float32) for x in (k, v))
        return _attend(q, k, v, rows, scaling), None

    cards = []
    born = _Server.__init__

    def server(self, pool, chats, mp, card=None, wait=None):
        cards[:] = [card]
        born(self, pool, chats, mp, card, wait)

    monkeypatch.setattr(_Server, "__init__", server)
    monkeypatch.setattr(be, "sparse_attn_rows_triton", rows_kernel)
    ref, got, s, card = _both(pool8, monkeypatch, lambda: _Chat(pool8, 192), [64, 64, 64], 32)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and not s.seen and st["ahead"] == 2 * (LAYERS - 1) and st["judged"] == {"own": "OK", "load": "OK", "ahead": "OK"} and not st["fallbacks"]
    assert shapes["0"] == shapes["1"] == {((1, pool8.head_dim), torch.uint8, (1, pool8.head_dim), torch.uint8)}


# --------------------------------------------------------------------------------------------------------------------------------------------- whose cells
def test_two_chats_of_different_length_never_see_each_others_cells(pool, monkeypatch):
    """One pass holds a short chat and the long one's next piece; then the short one comes back alone, then the long one: the place changes its owner twice."""
    def go(roll):
        monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "1" if roll else "0")
        ks.reset_holders_for_tests()
        ks.reset_arena_for_tests()
        free = list(range(1024 // PAGE - 1))
        a, b = _Chat(pool, 160, 32, "long", 5, free), _Chat(pool, 56, 16, "short", 6, free)
        s = _Server(pool, [a, b], monkeypatch, _Card(monkeypatch) if roll else None)
        out = []
        for spans, cut in (([(b, 16, 8), (a, 32, 64)], 40), ([(b, 24, 32)], None), ([(a, 96, 64)], 16)):
            s.admit(spans)
            out.append(s.run(spans, cut=cut))
        return out, ks.take_arena_stats()

    ref, _ = go(False)
    monkeypatch.setattr(torch, "empty", lambda *a, **k: torch.full(a[0] if isinstance(a[0], tuple) else a, 0x5A if k.get("dtype") is torch.uint8 else 7, **k))   # what never was written is seen
    got, st = go(True)
    assert _equal(ref, got) and st["admitted"] == 3 and st["fallbacks"].get("other-request", 0) == 0


def test_a_pick_behind_the_sequence_reads_nothing(pool, monkeypatch):
    c = _Chat(pool, 96, 32)
    s = _Server(pool, [c], monkeypatch, _Card(monkeypatch))
    s.admit([(c, 32, 64)])
    seen = {}
    real = be.sparse_gqa_fwd_interface_triton_ck

    def ck(q, k, v, topk, *a, **kw):
        seen["top"] = max(seen.get("top", -1), int(topk.max()))
        return real(q, k, v, topk, *a, **kw)

    monkeypatch.setattr(be, "sparse_gqa_fwd_interface_triton_ck", ck)
    s.run([(c, 32, 64)], cut=32)
    assert seen["top"] == 95                                                       # lanes named 103: the kernel for int8 cells has no length check of its own


def test_a_prefix_that_is_still_being_loaded_back_is_waited_for(pool, monkeypatch):
    """The cached cells come from the hierarchical cache while the pass runs: the load-back of a layer lands in the host copy when the pool's wait for THAT layer (its id in the model) returns."""
    make = lambda: _Chat(pool, 160, 0, "back", 9)
    c = make()
    for i in range(LAYERS):
        pool.set_kv_buffer(_L(i), c.slots[:64].long(), c.kv[i][0][:64], c.kv[i][1][:64])
    c.cached = 64
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "0")
    s = _Server(pool, [c], monkeypatch)
    ref = []
    for p, m in ((64, 48), (112, 48)):
        s.admit([(c, p, m)])
        ref.append(s.run([(c, p, m)], cut=16))
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "1")
    ks.reset_holders_for_tests()
    for i in range(LAYERS):                                                        # nothing there yet
        pool.set_kv_buffer(_L(i), c.slots.long(), torch.zeros_like(c.kv[i][0]), torch.zeros_like(c.kv[i][1]))
    landed = set()

    def land(layer_id):
        i = IDS.index(layer_id)
        if i not in landed:
            landed.add(i)
            pool.set_kv_buffer(_L(i), c.slots[:64].long(), c.kv[i][0][:64], c.kv[i][1][:64])

    s = _Server(pool, [c], monkeypatch, _Card(monkeypatch), wait=land)
    s.b._roll_ids.update(enumerate(IDS))
    got = []
    for p, m in ((64, 48), (112, 48)):
        s.admit([(c, p, m)])
        got.append(s.run([(c, p, m)], cut=16))
    assert _equal(ref, got) and landed == {0, 1, 2} and ks.take_arena_stats()["ahead"] == 2 * (LAYERS - 1)


# --------------------------------------------------------------------------------------------------------------------------------------------- when it cannot come ahead
def test_pages_in_too_many_pieces_come_with_the_layer_once_a_pass(pool, monkeypatch):
    monkeypatch.setattr(ks, "ROLL_MAX_RUNS", 2)
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], 32)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and st["pieces"] > 0 and st["ahead"] < 2 * (LAYERS - 1) and st["prefix_cells"] == LAYERS * (64 + 128)


def test_pages_that_are_not_known_yet_and_the_switch(pool, monkeypatch):
    real = ks.PageHeads.runs
    monkeypatch.setattr(ks.PageHeads, "runs", lambda self: None)
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 128), [64, 64], None)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and st["not_yet"] > 0 and st["ahead"] == 0
    monkeypatch.setattr(ks.PageHeads, "runs", real)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL_AHEAD", "0")
    ks.reset_holders_for_tests()
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 128), [64, 64], None)
    assert _equal(ref, got) and ks.take_arena_stats()["ahead"] == 0


@pytest.mark.parametrize("asked", [True, False])
def test_a_page_row_written_anew_between_two_passes(pool, monkeypatch, asked):
    """Another prompt put the same tokens into the tree first: from then on the row names the tree's pages, the prompt's own go back to the pool and other cells come onto them. ``asked`` False:
    the first QSA layer of the next pass staged its picks, so nobody asked for that pass's pages -- the ones an earlier pass was told are not good any more."""
    ref, _, _, _ = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], 32, judge=False)
    ks.reset_holders_for_tests()
    ks.reset_arena_for_tests()
    free = list(range(1024 // PAGE - 1))
    c, other = _Chat(pool, 192, free=free), _Chat(pool, 128, free=free)
    s = _Server(pool, [c], monkeypatch, _Card(monkeypatch))
    got = []
    for p, m in ((0, 64), (64, 64)):
        s.admit([(c, p, m)])
        got.append(s.run([(c, p, m)], cut=32))
    own = c.slots[:128].clone()
    c.slots[:128] = s.table[1, :128] = other.slots
    for i in range(LAYERS):
        pool.set_kv_buffer(_L(i), other.slots.long(), c.kv[i][0][:128], c.kv[i][1][:128])      # the same tokens' cells on the tree's pages
        pool.set_kv_buffer(_L(i), own.long(), torch.full((128, 2, DIM), 9.0, dtype=torch.float16), torch.full((128, 2, DIM), 9.0, dtype=torch.float16))
    s.admit([(c, 128, 64)])
    use = s.b._roll_use
    monkeypatch.setattr(s.b, "_roll_use", lambda layer, fb: None if layer.layer_id == IDS[0] and not asked else use(layer, fb))
    got.append(s.run([(c, 128, 64)], cut=32))
    assert _equal(ref, got) and ks.take_arena_stats()["ahead"] == (2 if asked else 1) * (LAYERS - 1)


@pytest.mark.parametrize("late", [1, 2])
def test_where_the_pages_lie_comes_late(pool, monkeypatch, late):
    """This thread may be ahead of the card: until the word is there a layer's prefix comes with the layer, once a pass all the same."""
    real = ks.PageHeads.__init__

    def born(self, *a):
        real(self, *a)
        left = [late]
        self._ev = types.SimpleNamespace(query=lambda: left.append(left.pop() - 1) or left[0] < 0)

    monkeypatch.setattr(ks.PageHeads, "__init__", born)
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], 32, judge=False)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and st["not_yet"] == 2 * late and st["ahead"] == 2 * (LAYERS - 1 - late) and st["prefix_cells"] == LAYERS * (64 + 128)


def test_where_the_pages_lie():
    s = torch.tensor([64, 65, 66, 67, 68, 69, 70, 71, 8, 9, 10, 11, 100, 101], dtype=torch.int32)
    runs = lambda n: ks.PageHeads(1, s[:n], 4).runs()
    assert runs(12) == [(0, 64, 8), (8, 8, 4)] and runs(14) == [(0, 64, 8), (8, 8, 4), (12, 100, 2)] and runs(6) == [(0, 64, 6)]
    assert ks.PageHeads(1, torch.tensor([64, 65, 67, 66], dtype=torch.int32), 4).runs() == []          # a page that is not one piece: nothing is copied by its first cell


def test_a_batchs_request_slots_are_read_from_the_card_once():
    reads = []

    class Card:
        shape = (2,)

        def tolist(self):
            reads.append(1)
            return [4, 9]

    fb = types.SimpleNamespace(req_pool_indices=Card())
    assert be._req_slots_host(fb) == [4, 9] == be._req_slots_host(fb) and len(reads) == 1
    fb.req_pool_indices = Card()                                                   # another tensor on the same object
    assert be._req_slots_host(fb) == [4, 9] and len(reads) == 2


def test_a_copy_that_fails_halfway_is_not_read(pool, monkeypatch):
    calls = {"n": 0}
    real = ks.PageHeads.runs

    def runs(self):
        r = real(self)
        calls["n"] += 1
        return r[:1] + [(0, 10 ** 9, 4)] + r[1:] if r and calls["n"] == 2 else r    # the second load ahead raises behind its first piece

    monkeypatch.setattr(ks.PageHeads, "runs", runs)
    ref, got, s, card = _both(pool, monkeypatch, lambda: _Chat(pool, 192), [64, 64, 64], 32)
    st = ks.take_arena_stats()
    assert _equal(ref, got) and st["fallbacks"].get("ahead") == 1 and not card.late


def test_the_copy_the_driver_is_asked_for(monkeypatch):
    """On a card: one cuMemcpyAsync a stretch and half, from the host copy's address as the card knows it, on the loads' stream; a refusal raises (the layer then brings its prefix itself)."""
    asked = []
    drv = types.SimpleNamespace(cuMemcpyAsync=lambda dst, src, n, st: (asked.append((dst, src, n, st)), 0 if n < 9000 else 201)[1])
    monkeypatch.setattr(ks, "_DRIVER", drv)
    ls = types.SimpleNamespace(rows=4096, row_bytes=528, _hk=1 << 40, _hv=1 << 41)
    dst = types.SimpleNamespace(shape=(100, 528), is_cuda=True, data_ptr=lambda: 1 << 30)
    ks._copy_rows(ls, "k", dst, 16, 320, 10, types.SimpleNamespace(cuda_stream=77))
    ks._copy_rows(ls, "v", dst, 0, 4090, 6, types.SimpleNamespace(cuda_stream=77))
    assert asked == [((1 << 30) + 16 * 528, (1 << 40) + 320 * 528, 5280, 77), (1 << 30, (1 << 41) + 4090 * 528, 6 * 528, 77)]
    with pytest.raises(RuntimeError):
        ks._copy_rows(ls, "k", dst, 0, 0, 20, types.SimpleNamespace(cuda_stream=77))
    for a, row, k in ((0, 4091, 6), (95, 0, 6), (-1, 0, 2), (0, 0, 0)):                 # past the host copy, past the place, before it, nothing
        with pytest.raises(ValueError):
            ks._copy_rows(ls, "k", dst, a, row, k, types.SimpleNamespace(cuda_stream=77))
    assert len(asked) == 3


def test_a_prompt_that_comes_back_shorter_and_an_error_in_the_pass(pool, monkeypatch):
    c = _Chat(pool, 192)
    card = _Card(monkeypatch)
    s = _Server(pool, [c], monkeypatch, card)
    for p, m in ((0, 64), (64, 64)):
        s.admit([(c, p, m)])
        s.run([(c, p, m)], cut=32)
    s.admit([(c, 96, 96)])                                                         # the prompt was put back and starts again at 96: the place holds 128 cells of the last layer
    got = s.run([(c, 96, 96)], cut=48)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "0")
    ks.reset_holders_for_tests()
    s2 = _Server(pool, [c], monkeypatch)
    s2.admit([(c, 96, 96)])
    assert _equal([s2.run([(c, 96, 96)], cut=48)], [got])
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "1")
    d = _Chat(pool, 192, rid="d")
    s = _Server(pool, [d], monkeypatch, card)

    def boom(li, child):
        if li == 1 and child == 1:
            assert card.late                                                       # the third layer's prefix is on its way
            raise RuntimeError("the pass dies")

    s.admit([(d, 0, 64)])
    s.run([(d, 0, 64)], cut=32)
    s.admit([(d, 64, 64)])
    with pytest.raises(RuntimeError):
        s.run([(d, 64, 64)], cut=32, breaks=boom)
    assert not card.late and not [h for h in ks._HOLD.values() if h.arena]         # given back behind the load that was still writing it


# --------------------------------------------------------------------------------------------------------------------------------------------- the booking
def test_one_place_is_the_classic_pairs_size_at_any_depth(pool, monkeypatch):
    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 4096)
    ks.note_arena_backend(True, roll=True)
    ks.note_topk_cells(2051)
    for end in (72_000, 200_000, 350_000):
        for prefix in (0, 14_336, end // 2):
            ks.set_pass_requests([(prefix, end - prefix)])
            classic = ks.staging_need_bytes(14_336, prefix)
            extra = ks.arena_admit(14_336, 1 << 40, classic)
            assert ks._STAGE["arena_cap"] == end and extra <= ks.staging_bytes(end), (end, prefix, ks._STAGE["arena_why"])
            if prefix:
                assert extra == 0                                                  # the staged form books a pair of the prompt's end length as well: no expert leaves the card for this
    ks.set_pass_requests([(60_000, 12_000)])
    assert ks.arena_admit(14_336, 0, 0) == 0 and ks._STAGE["arena_why"] == "room"  # booked at the distributor, or not there


def test_a_place_that_needs_nothing_more_is_not_refused_for_room(pool, monkeypatch):
    """Device 23.12.: the pass itself lay below the plan line, the place needed 0 MiB more than it and was refused for room."""
    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 4096)
    ks.note_arena_backend(True, roll=True)
    ks.note_topk_cells(2051)
    ks.set_pass_requests([(14_336, 57_664)])
    classic = ks.staging_need_bytes(14_336, 14_336)
    for left in (0, -(1 << 20), -(300 << 20)):
        assert ks.arena_admit(14_336, left, classic) == 0 and ks._STAGE["arena_cap"] == 72_000, (left, ks._STAGE["arena_why"])


def test_the_plan_line_is_a_target_for_the_place_and_the_physical_budget_is_not(pool, monkeypatch):
    """A short need beside free VRAM goes on. Device 23.12.: refused for 25, 72 and 87 MiB beside a free GiB."""
    from flliper.srt import formhp_chunk_fit as cf

    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 4096)
    ks.note_arena_backend(True, roll=True)
    ks.note_topk_cells(2051)
    ks.set_pass_requests([(0, 72_000)])
    mib, need = 1 << 20, ks.arena_bytes(72_000, 1)
    u = need // 100                                                                # (this geometry's place is 18 MiB, the device's 87 u were 87 MiB)
    classic = need - 87 * u                                                        # what the first pass of a long prompt has booked for its own rows
    assert ks.arena_admit(14_336, 2 * u, classic) == 0 and ks._STAGE["arena_why"] == "room"
    assert ks.arena_admit(14_336, 2 * u, classic, soft_bytes=84 * u) == 0 and ks._STAGE["arena_why"] == "room"
    assert ks.arena_admit(14_336, 2 * u, classic, soft_bytes=85 * u) == 87 * u and ks._STAGE["arena_cap"] == 72_000      # booked in full, wherever it lies
    assert ks.arena_admit(14_336, -(100 * u), classic, soft_bytes=186 * u) == 0 and ks._STAGE["arena_why"] == "room"          # the pass took its part of the corridor
    assert ks.arena_admit(14_336, -(100 * u), classic, soft_bytes=187 * u) == 87 * u
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 1024)
    half = (1024 - cf.NEAR_OOM_MIB) // 2
    assert cf._arena_soft_bytes(2 * mib, 626 * mib) == half * mib                  # half of the corridor above the near-OOM line
    assert cf._arena_soft_bytes(-(100 * mib), 524 * mib) == half * mib
    assert cf._arena_soft_bytes(2 * mib, 100 * mib) == 98 * mib                    # never past what the pass's hard budget leaves
    assert cf._arena_soft_bytes(2 * mib, -(5 * mib)) == 0


@pytest.mark.parametrize("wide_way", ["1", "0"])
@pytest.mark.parametrize("end", [72_000, 200_000, 350_000, 524_288, 1_000_000])
def test_every_pass_of_a_prompt_books_what_the_staged_form_books(pool, monkeypatch, end, wide_way):
    """With the place live from the first pass on, a later pass must not book the staged pair beside it: that would be room taken from the experts (1 GiB at a million cells)."""
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_WIDE_WAY", wide_way)
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 4096)
    monkeypatch.setattr(pp, "pass_stays_in_kept_pool", lambda rows, stream: True)
    ks.note_geometry(528, 12)
    ks.note_arena_backend(True, roll=True)
    ks.note_topk_cells(2051)

    def live(arena):
        with ks._HOLD_LOCK:
            ks._HOLD.clear()
        h = ks.StageHolder("k", layers=1, arena=arena)
        h.k = h.v = types.SimpleNamespace(device="cpu")
        h.cap, h.row_bytes, h.in_pool, h.roll, h.owners = end, 528, True, arena, {"a": (end, 1)}
        ks._HOLD["k"] = h

    try:
        turned = []
        for p in range(14_336, end, 14_336):
            ks.set_pass_requests([(p, end - p)])
            live(False)                                                            # the staged form: its pair lives since the second pass
            staged = ks.staging_need_bytes(14_336, p)
            live(True)
            need = ks.staging_need_bytes(14_336, p)
            ks.note_priced(need)
            assert need + ks.arena_admit(14_336, 1 << 40, need) == staged == ks.compact_scratch_bytes(min(14_336, end - p) * 2051, 4, min(p + 14_336, end)), p     # the index work, no cells
            rolls = ks._STAGE["arena_cap"] == end
            assert rolls or (ks._STAGE["arena_why"] == "short-turn" and not ks._HOLD and ks._STAGE["priced_credit"] == 0)   # given back, and what takes its blocks is no surprise
            if end - p >= 14_336 and (not turned or turned[-1] != rolls):          # (the prompt's last rows, a narrow pass, may go the staged way at any depth)
                turned.append(rolls)
        assert turned == ([True] if end <= 350_000 or wide_way == "1" else [True, False])      # the older rule: deeper than the picks of a pass name, from there on the staged form, once
    finally:
        with ks._HOLD_LOCK:
            ks._HOLD.clear()


def test_a_prompt_whose_first_pass_had_no_room_rolls_from_the_second_on(pool, monkeypatch):
    """The first pass of a very long prompt books nothing for its earlier cells (it has none), so the place would come on top; its range B staged them. That pair makes the room for the place."""
    c = _Chat(pool, 192)
    s = _Server(pool, [c], monkeypatch, _Card(monkeypatch))
    room = ks.staging_bytes(192) - 1
    assert s.admit([(c, 0, 64)], left=room) == 0 and ks._STAGE["arena_why"] == "room"
    out = [s.run([(c, 0, 64)], cut=32)]
    pair = [h for h in ks._HOLD.values() if not h.arena]
    assert len(pair) == 1 and pair[0].nbytes() > 0
    assert s.admit([(c, 64, 64)], left=room) == 0 and ks._STAGE["arena_cap"] == 192 and ks._STAGE["priced_credit"] == 0      # nothing on top: the pair is given back for it
    assert not [h for h in ks._HOLD.values() if not h.arena]
    out.append(s.run([(c, 64, 64)], cut=32))
    s.admit([(c, 128, 64)], left=0)
    assert ks._STAGE["arena_cap"] == 192 and ks._STAGE["arena_credit"] == 1
    out.append(s.run([(c, 128, 64)], cut=32))
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_ROLL", "0")
    ks.reset_holders_for_tests()
    s = _Server(pool, [c], monkeypatch)
    ref = []
    for p, m in ((0, 64), (64, 64), (128, 64)):
        s.admit([(c, p, m)])
        ref.append(s.run([(c, p, m)], cut=32))
    assert _equal(ref, out)


def test_a_narrow_pass_and_a_very_deep_one_stage_their_picks(pool, monkeypatch):
    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 4096)
    ks.note_arena_backend(True, roll=True)
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_WIDE_WAY", "0")                         # (the older rule; what replaced it: test_formhp_qwen_wide_way_1224.py)
    assert "names a part" in ks.roll_why_not(60_000, 900)
    assert ks.roll_why_not(300_000, 14_336) == ""
    deep = ks.roll_why_not(900_000, 14_336)
    assert "the picks of their two ranges name" in deep                            # the whole prefix would take more of the uplink than the two ranges' picks
    ks.WAY_COSTS.v["picks"] = 1.0                                                  # what this card's passes have named decides, not a fixed depth
    assert ks.roll_why_not(300_000, 14_336) != ""
    ks.set_pass_requests([(900_000, 100_000)])
    assert ks.arena_admit(14_336, 1 << 40, 0) == 0 and ks._STAGE["arena_why"] == "short-turn"


def test_both_switches_can_be_turned_in_the_running_server():
    from flliper.srt import formhp_pf2b_switches as sw

    assert {"FLLIPER_FORMHP_KVS_ROLL", "FLLIPER_FORMHP_KVS_ROLL_AHEAD"} <= set(sw.NAMES)


def test_the_backend_of_a_draft_and_a_whole_pool_ask_for_no_arena(pool):
    ks.note_arena_backend(False)
    whole = types.SimpleNamespace(token_to_kv_pool=types.SimpleNamespace(), req_to_token_pool=None, device="cpu", model_config=None, is_draft_worker=False)
    be.QwenSparseAttnBackend(whole)
    assert not ks._STAGE["arena_backend"]
    draft = types.SimpleNamespace(token_to_kv_pool=types.SimpleNamespace(full_kv_pool=pool), req_to_token_pool=None, device="cpu", model_config=None, is_draft_worker=True)
    be.QwenSparseAttnBackend(draft)
    assert not ks._STAGE["arena_backend"]
