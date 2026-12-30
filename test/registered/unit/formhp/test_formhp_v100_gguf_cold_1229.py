# SPDX-License-Identifier: Apache-2.0
"""A V100's part of the GGUF experts a prompt has out of host RAM: dealt by the host, staged by the real executor out of the real shared file, computed in the rows they come in, in layers whose experts have three sizes (UD-IQ1_S).
CPU; for 1Cat's products stands gguf-py's definition of the formats."""

from __future__ import annotations

import functools
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import test_formhp_card_direct_1228 as TD  # noqa: E402            (a card's memory in one piece)
import test_formhp_gguf_exchange_1229 as GX  # noqa: E402          (UD-IQ1_S's three kinds of layers)
import test_formhp_peercold_1026 as P26  # noqa: E402
import test_formhp_qwen_v100_cold_1223 as QC  # noqa: E402         (the host's and a partner's end of the split, by the construction itself)
import test_formhp_v100_formats_1107 as FT  # noqa: E402
import test_gguf_fused_sm70_1229 as FU  # noqa: E402
import torch  # noqa: E402
from test_gguf_fused_sm70_1229 import fine, lib, off  # noqa: E402,F401        (a V100 whose own kernel is played on the processor)
from test_gguf_routed_v100_1229 import seat  # noqa: E402,F401

from flliper.srt import expfmt as EF  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.expfmt.formats import gguf as fg  # noqa: E402
from flliper.srt.expfmt.kernel_impl.gguf_cpu import GgufCpuRows  # noqa: E402
from flliper.srt.layers.moe import formhp_card_direct as CD  # noqa: E402
from flliper.srt.layers.moe import formhp_lent_stage as LS  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_exl3 as VX  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_gguf as G  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_gguf_cold as VC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

cards = pytest.fixture(getattr(TD._cards, "__wrapped__", TD._cards))
#: .. and one more with the largest rows
TYPES = [*GX.TYPES, GX.TYPES[2]]
CPU, H, I, E, K, L = torch.device("cpu"), 512, 256, 12, 3, len(TYPES)
HELD = [1, 4, 7]                                            # experts of every layer on the card
RAM = [e for e in range(E) if e not in HELD]                # .. in RAM (row = place in the list)


@pytest.fixture
def boot(tmp_path, monkeypatch):
    d, bank = FT._mk_dir(tmp_path, TYPES, H, I, E, K)
    monkeypatch.delenv("FLLIPER_FORMHP_EXPERT_FORMAT", raising=False)
    monkeypatch.setenv(topo.PEER_CARDS_ENV, QC.CARDS)
    EF.set_current(EF.FORMATS["gguf"])
    fg.set_boot_checkpoint(d)
    lib = lambda held, spare=1: XG.V100ExpertsGguf(d, {l: list(held) for l in range(L)}, CPU, selection=FT.F.select_for_checkpoint(d), ops=FT.GgmlOpsRef(), log=lambda s: None, spare=spare)  # noqa: E731
    yield NS(dir=d, bank=bank, lib=lib)
    EF.set_current(None)
    fg.set_boot_checkpoint(None)


def ask(T, seed=0, experts=E, k=K):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(T)])
    return (torch.randn(T, H, generator=g) * 0.5).bfloat16(), ids, torch.rand(T, k, generator=g) + 0.1


def near(a, b):
    return float((a - b).norm()) <= 2e-6 * float(b.norm())


@pytest.fixture
def ram(boot):
    """The shared file with the experts of :data:`RAM`, and the host that deals them."""
    rows = {l: [GgufCpuRows(torch.cat([torch.from_numpy(boot.bank[l][p][e].copy()) for p in ("gate", "up")]), torch.from_numpy(boot.bank[l]["down"][e].copy()), *(int(t.value) for t in TYPES[l]), H, I) for e in RAM]
            for l in range(L)}
    share = PC.create_local(PC.ColdShare.layout_for(rows, n_cards=5))
    placed = P26._place_into(share, rows)
    share.publish(placed)
    return NS(share=share, placed=placed)


def peer(boot, ram, x=None):
    """A V100's end, as the construction makes it, over the library ``x``."""
    p = NS(cold=None, deadline_s=1.0, lanes=None, experts=NS(lib=x or boot.lib(HELD)))
    g = NS(layers_per_round=L, seat_of=lambda r: int(r) - 1, prefill_sub_chunk_rows=2048, hidden_size=H, peers=(1, 2, 3, 4))
    return FC.attach_peer_cold(NS(host=None, peer=p, exchange=NS(geometry=g, rank=3, compact_peers=()), role="peer3"), ram.share, use_cuda=False)


def flat(t):
    return torch.empty(0, dtype=torch.uint8).set_(t.untyped_storage())


def passes(boot, ex, most, seeds=3):
    """Prefill rounds as FormhpPeerRuntime._serve runs them, a layer's copy under way while the one before computes, against a card that holds the same experts. -> the memory the staged rows lay in, by field"""
    all_of_them, slot, tails, at = boot.lib(RAM), {e: r for r, e in enumerate(RAM)}, {l: VC.read_on(l) for l in range(L)}, {"w13": set(), "w2": set()}
    assert all(t["w2"] > 0 and not t["w13"] for t in tails.values())
    for seed in range(seeds):
        g, nxt = np.random.default_rng(seed), None
        mine = [sorted(g.permutation(len(RAM))[: int(g.integers(3, most + 1))].tolist()) for _ in range(L)]
        ex.clock.begin(False)
        for l in range(L):
            h, ids, w = ask(9, 10 * seed + l)
            rows = torch.tensor([[slot.get(int(e), -1) for e in r] for r in ids])
            st = ex.stage_finish(nxt if nxt is not None else ex.stage_copy(l, mine[l]))
            nxt = ex.stage_copy(l + 1, mine[l + 1]) if l + 1 < L else None
            got = torch.cat([ex.apply(st, h[a: a + 5], rows[a: a + 5], w[a: a + 5]) for a in (0, 5)])
            want = all_of_them.partial(l, h, torch.where(torch.isin(rows, torch.tensor(mine[l])), ids, -1), w)
            assert near(got, want) and bool(want.any()), (seed, l)
            w2 = st.mb.w2
            assert st.mb.w13.shape[0] == len(mine[l]) and not flat(w2)[w2.storage_offset() + w2.numel():][: tails[l]["w2"]].any(), "these kernels read on behind the last one"
            [at[f].add(getattr(st.mb, f).data_ptr()) for f in at]
        yield at
        ex.end_round(L)
    assert ex.stats["failures"] == 0


def test_a_v100_computes_its_part_of_what_comes_out_of_ram(boot, ram):
    """In the rows it comes in, two buffers in turn, as large as the largest layer's whatever a layer's types are. MUTANTS: a buffer of each layer's own size, a new one at every change of types; none behind the last row."""
    ex = peer(boot, ram)
    assert isinstance(ex, PC.PeerColdExecutor) and ex.compact_ok and ex.sm70 and ex.blobs == 2 and ex.wave == ex.ring_max == VX.cold_wave() and ex.reads_on == max(VC.read_on(l)["w2"] for l in range(L))
    most = [max(rows * fg.gt.row_bytes(int(tt[j].value), cols) for tt in TYPES) for j, rows, cols in ((0, 2 * I, H), (2, H, I))]
    for at in passes(boot, ex, len(RAM)):
        held = [[flat(b[j]) for b in ex._bufs] for j in (0, 1)]
        assert [{int(t.data_ptr()) for t in ts} for ts in held] == [at["w13"], at["w2"]]
        assert [[int(t.numel()) for t in ts] for ts in held] == [[ex.wave * n + ex.reads_on] * 2 for n in most]
        at["w13"].clear(), at["w2"].clear()


@pytest.mark.parametrize("layers, most", [((2, 3), 8), ((1, 2), 6)], ids=["of the largest rows", "one of them with smaller rows"])
def test_it_stages_in_the_rows_its_arena_lends(boot, ram, cards, monkeypatch, layers, most):
    """FORMHP-PARTNER-LEND on a V100: rows of its own arena that hold experts between the prompts. Not a byte beside them changes, nor do the zeros behind the arena's own fields. MUTANT (as many staged as there are rows): the
    zeros of a larger type run over the last lent row into what lies behind. And when the pass is over every row begins with zeros: 1Cat's kernels read on there from the expert in front, and where he has come home before
    his neighbour they would find the middle of somebody else's block."""
    ring = E - len(HELD) - 1
    monkeypatch.setattr(sd, "_fmt", lambda: EF.FORMATS["gguf"]), monkeypatch.setattr(sd, "born_world", lambda: 5)
    monkeypatch.setattr(XG.V100ExpertsGguf, "BORN_ON", ("cpu",))
    monkeypatch.setattr(CD, "allocator", functools.partial(CD.allocator, device=CPU, driver=TD._Pin(TD.BDF[3])))
    monkeypatch.setenv("FLLIPER_FORMHP_PARTNER_LEND_RING", f"peer:36,v100:{ring}")
    lent = {l: (len(HELD), ring + 1) for l in layers}
    x = boot.lib(HELD, spare={l: ring + 1 if l in lent else 1 for l in range(L)})
    ex, ctl = peer(boot, ram, x), NS(commit_note=None)
    st = LS.attach(ex, NS(_shadow={}), ctl, 4, x.born, lent, NS(tier_of=torch.full((L, E), 3), slot_of=torch.full((L, E), -1)))
    assert st is ex.lent and (st.bufs, st.sm70, st.built, st.cap) == (2, True, most, most) and st.vacant()
    arena = {l: x.born[l]._formhp_direct_arena for l in range(L)}
    inside = {l: torch.zeros(a.buf.numel(), dtype=torch.bool) for l, a in arena.items()}
    for l, (first, n) in lent.items():
        for f in ("w13", "w2"):
            off, per, _have = arena[l].layout.fields[f]
            inside[l][off + first * per: off + (first + n) * per] = True
    before = {l: a.buf.clone() for l, a in arena.items()}

    def rows(l, f="w2"):
        off, per, _have = arena[l].layout.fields[f]
        return arena[l].buf[off + lent[l][0] * per: off + sum(lent[l]) * per].view(lent[l][1], per)

    def begin(l):
        """Which of the layer's lent rows begin with anything but zeros?"""
        return torch.nonzero(rows(l)[:, : ex.reads_on].any(1)).flatten().tolist()

    for at in passes(boot, ex, most):
        assert all(begin(l) for l in lent)
        base = {l: int(a.buf.data_ptr()) for l, a in arena.items()}
        assert all(any(0 <= p - base[l] < inside[l].numel() and inside[l][p - base[l]] for l in lent) for f in at for p in at[f]) and all(len(p) == 2 for p in at.values())
        at["w13"].clear(), at["w2"].clear()
    assert ex.__dict__.get("_bufs") in (None, [None, None]) and st.n["rounds"] == 3 and st.n["small"] == 0 and not any(begin(l) for l in lent)
    ex.clock.begin(False)                                                        # a round that breaks off: the next record says so
    ex.stage_finish(ex.stage_copy(0, [0, 1, 2])), ex.stage_finish(ex.stage_copy(1, [0, 1, 2]))
    assert st.staging and all(begin(l) for l in lent)
    came = [rows(layers[0], f)[0].clone() for f in ("w13", "w2")]
    ctl.commit_note([(layers[0], RAM[0], 4, len(HELD), 0)])                       # .. and it brings an expert into the first of these rows, his bytes are there already
    assert not st.staging and [begin(l) for l in layers] == [[0], []] and all(torch.equal(rows(layers[0], f)[0], b) for f, b in zip(("w13", "w2"), came))
    assert all(torch.equal(a.buf[~inside[l]], before[l][~inside[l]]) for l, a in arena.items()) and all(not torch.equal(arena[l].buf, before[l]) for l in lent)


def test_a_card_that_lends_no_rows_stages_what_is_booked_for_it(boot, ram, monkeypatch):
    """Too few experts a layer, and the start's book counts on lent rows. MUTANT: two windows of 16 experts in memory nobody has booked."""
    monkeypatch.setattr(FC._fl, "prefill_runtime", lambda p: NS(cold=p, control=NS(data=None, commit_note=None), tier_map=None) if isinstance(p, PC.PeerColdExecutor) else p)
    attach = lambda ex: FC._attach_lent_stage(NS(peer=ex), NS(arena_rows={}, lent_rows={}), "peer3", [])  # noqa: E731
    ex = peer(boot, ram)
    assert ex.booked == PC.SMALL_RING < ex.ring_max == VX.cold_wave() == ram.share.stats[ex.card, PC.ST_CAP]
    assert attach(ex) is None and ex.ring == ex.ring_max == ex.wave == PC.SMALL_RING == ram.share.stats[ex.card, PC.ST_CAP]
    most = max(H * fg.gt.row_bytes(int(tt[2].value), I) for tt in TYPES)
    for _at in passes(boot, ex, PC.SMALL_RING):
        assert [int(flat(b[1]).numel()) for b in ex._bufs] == [PC.SMALL_RING * most + ex.reads_on] * 2
    monkeypatch.setenv("FLLIPER_FORMHP_PARTNER_LEND", "0")                        # (all of a window's are booked then)
    ex = peer(boot, ram)
    assert attach(ex) is None and ex.booked == ex.ring_max == VX.cold_wave()


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_where_the_card_has_a_kernel_of_its_own_it_computes_the_staged_ones_with_it(fine, monkeypatch, layer):  # noqa: F811
    """GGUF-FUSED: fp16 activations, for an expert out of RAM as for those the card holds, 150 rows in slabs of 100. MUTANT (the tables of the card's own rows): somebody else's answer. Switched off: 1Cat's products."""
    v, rows = fine
    (gu, down), there, ops = rows[layer], [3, 0, 2], v.ops.moe
    g = torch.Generator().manual_seed(layer)
    h, w = torch.randn((150, v.H), generator=g).to(torch.bfloat16), torch.rand((150, 3), generator=g) + 0.1
    ids = torch.stack([torch.randperm(int(gu.shape[0]), generator=g)[:3] for _ in range(150)])
    place = sum(torch.where(ids == e, r + 1, 0) for r, e in enumerate(there)) - 1
    want = FU.gr.exact(h, gu, down, *FU.TYPES[layer], torch.where(place >= 0, ids, -1), w, 10.0)
    behind = G.guard_tail_bytes(FU.TYPES[layer][1], v.I)
    flat_w2 = torch.zeros(3 * down[0].numel() + behind, dtype=torch.uint8)
    staged = {"w13": gu[there].clone(), "w2": flat_w2[: 3 * down[0].numel()].view(3, *down.shape[1:]).copy_(down[there])}
    v.slab, v.ops.moe = 100, None
    assert off(v.staged(layer, h, place, w, staged), want) < 1.5e-3
    v.ops.moe, asked = ops, v.ops.calls
    monkeypatch.setenv(FU.fu.ENV, "0")
    assert off(v.staged(layer, h, place, w, staged), want) < 3e-2 and v.ops.calls > asked


def test_a_layer_the_card_holds_nobody_of_is_computed_too(boot, ram):
    """MUTANT: the kernels are looked up by the layer's own rows, and there are none."""
    x = boot.lib(HELD)
    ex = peer(boot, ram, x)
    x.route[1], x.types[1] = {}, x.types[0]
    h, ids, w = ask(4, 3)
    st = NS(layer=1, w13=torch.zeros(0), w2=torch.zeros(0))
    calls = []
    x.staged = lambda layer, *a: calls.append(layer)
    ex._stream.tier_fn(st, h, ids, w)
    assert calls == [0]


def test_the_host_deals_a_v100_cold_gguf_experts_unless_told_not_to(boot, ram, monkeypatch):
    """MUTANT (by the format's name alone, EXL3): "cards [3, 4] take no cold rows", and the 5090 and the 3080s compute them all."""
    assert FC.cards_without_cold_kernel(4) == {}
    pc = QC._host(ram.share, ram.placed, compact=())
    assert not pc.no_cold_cards and VC.takes()
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "0")
    assert set(FC.cards_without_cold_kernel(4)) == {3, 4} and not VC.takes()
    pc = QC._host(ram.share, ram.placed, compact=())
    assert {3, 4} <= set(pc.no_cold_cards) and peer(boot, ram) is None


def test_the_running_server_turns_it_off_and_on(boot, ram, monkeypatch):
    """The two ways side by side in one server. MUTANT (read at the start alone): the switch file says 0 and the V100s go on."""
    pc = QC._host(ram.share, ram.placed, compact=())
    assert pc.no_cold_cards == frozenset() and pc.none_now is not None
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "0")
    assert pc.no_cold_cards == {3, 4}
    pc.no_cold_cards = frozenset({1})
    assert pc.no_cold_cards == {1, 3, 4}, "beside those the construction has left out"
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "1")
    assert pc.no_cold_cards == {1}
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "0")
    pc = QC._host(ram.share, ram.placed, compact=())
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "1")
    assert {3, 4} <= set(pc.no_cold_cards) and pc.none_now is None, "a V100 that was started without it has nothing to compute them with"


ONE_FACTOR_FIRST = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS"}


@pytest.mark.parametrize("down", [2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 29, 30, *ONE_FACTOR_FIRST], ids=lambda t: G.type_info(t)[0])
def test_a_layer_of_another_type_is_no_neighbour_for_these_kernels_unless_both_begin_with_their_one_factor(boot, ram, monkeypatch, caplog, down):
    """A V100 reads on behind an expert of its own into what is staged there. MUTANTS (by the format's name alone; Q4_K and Q5_K let in, whose second factor stands in the third byte; Q4_0, which has eight blocks there): one answer
    in thirty is no number, without a word."""
    types, fits = {l: tuple(int(t.value) for t in tt) for l, tt in enumerate(TYPES)}, down in ONE_FACTOR_FIRST
    monkeypatch.setattr(VC, "_SAID", set())
    assert VC.takes() and VC.why_not() == ""
    monkeypatch.setattr(fg, "boot_types", lambda: types)
    types[1] = (*types[1][:2], down)
    with caplog.at_level("WARNING", logger=VC.logger.name):
        assert VC.takes() is fits and VC.takes() is fits
    said = [r.getMessage() for r in caplog.records if "the V100s compute none" in r.getMessage()]
    assert len(said) == (0 if fits else 1)
    if not fits:
        assert "the layers' down projections are " in said[0] and G.type_info(down)[0] in said[0]
        assert set(FC.cards_without_cold_kernel(4)) == {3, 4} and {3, 4} <= set(QC._host(ram.share, ram.placed, compact=()).no_cold_cards)
        with monkeypatch.context() as mp:
            mp.setitem(fg._BOOT, "geometry", (H, 512))                           # (as wide as the kernels want a row: they read on nowhere)
            assert VC.takes()
    types.update({l: (*t[:2], down) for l, t in types.items()})
    assert VC.takes(), "of one type a staged block is a block like any other"


class ReadsOn(FT.GgmlOpsRef):
    """The reference, and what 1Cat's kernels do beside it: behind the last row of an expert whose rows are no multiple of 512 values wide they go on, times inputs that are zero."""

    def moe(self, kind, x, w, ids, t, rows, top_k, tokens):
        out, (_name, bv, bb), behind = super().moe(kind, x, w, ids, t, rows, top_k, tokens), G.type_info(int(t)), G.guard_tail_bytes(int(t), int(x.shape[1]))
        if behind:
            mem, per = torch.empty(0, dtype=torch.uint8).set_(w.untyped_storage()), int(w.stride(0))
            for tok in range(tokens):
                for j in range(top_k):
                    end = int(w.storage_offset()) + int(ids[tok, j]) * per + rows * int(w.shape[2])
                    out[tok, j, rows - 1] += (0.0 * FT.deq(mem[end: end + behind].view(1, -1).numpy(), FT.QT(int(t)))).sum().half()
        return out


def test_the_cards_own_expert_in_front_of_the_staged_ones_is_right_too(boot, ram, cards, monkeypatch):
    """In the middle of a pass, in the layers that lend rows: whoever lives in front of the first lent row is computed while experts of other layers, of another length, lie behind him."""
    layers = (1, 2)
    monkeypatch.setattr(sd, "_fmt", lambda: EF.FORMATS["gguf"]), monkeypatch.setattr(sd, "born_world", lambda: 5)
    monkeypatch.setattr(XG.V100ExpertsGguf, "BORN_ON", ("cpu",))
    monkeypatch.setattr(CD, "allocator", functools.partial(CD.allocator, device=CPU, driver=TD._Pin(TD.BDF[3])))
    monkeypatch.setenv("FLLIPER_FORMHP_PARTNER_LEND_RING", f"peer:36,v100:{E - len(HELD) - 1}")
    lent = {l: (len(HELD), E - len(HELD)) for l in layers}
    x, alone = boot.lib(HELD, spare={l: E - len(HELD) if l in lent else 1 for l in range(L)}), boot.lib(HELD)
    x.ops = ReadsOn()
    ex = peer(boot, ram, x)
    st = LS.attach(ex, NS(_shadow={}), NS(commit_note=None), 4, x.born, lent, NS(tier_of=torch.full((L, E), 3), slot_of=torch.full((L, E), -1)))
    last = HELD[-1]
    ids = torch.tensor([[last, HELD[0], HELD[1]]] * 4)
    h, w = torch.randn((4, H), generator=torch.Generator().manual_seed(5)).bfloat16() * 0.5, torch.ones(4, K)
    ex.clock.begin(False)
    for l in range(L):
        staged = ex.stage_finish(ex.stage_copy(l, [0, 1, 2]))
        assert st.staging and staged.mb.w13.shape[0] == 3
        for own in layers:
            got, want = x.partial(own, h, ids, w), alone.partial(own, h, ids, w)
            assert bool(torch.isfinite(got).all()) and near(got, want), (l, own)
    ex.end_round(L)
