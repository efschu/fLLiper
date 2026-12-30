"""The experts of a prompt on fp16 tensor cores (formhp_gguf_tiles.cuh, host simulation): against the exact result from ggml's own definition of the formats."""
import ctypes
import logging
import os
import shutil
import types

import numpy as np
import pytest
import torch

from flliper.srt.expfmt.kernel_impl import gguf_routed as gr, gguf_tiles as gt

H, I, CPU = 1024, 256, torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def lib(tmp_path_factory):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"] = str(tmp_path_factory.mktemp("lib"))
    yield gt.load("sim")
    del os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"]


def apart(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


def fields(t1, t2, places, g):
    return gr.made(t1, places, 2 * I, H, 0.03 if t1 == 19 else 0.004, g), gr.made(t2, places, H, I, 0.02 if t2 == 19 else 0.006, g)


def test_it_builds(lib):
    assert lib is not None


@pytest.mark.parametrize("t1,t2,kind", [(19, 19, torch.bfloat16), (19, 16, torch.float32), (16, 16, torch.float16), (16, 19, torch.bfloat16)])
def test_a_call(t1, t2, kind):
    """71 rows: an expert of 66 (two tiles), one of 29, one of two, one of a single row, one of nobody's, whose bytes are no numbers; rows without any expert here, a weight of zero, places outside the field."""
    g = torch.Generator().manual_seed(4)
    gu, down = fields(t1, t2, 6, g)
    gu[5], down[5] = 255, 255
    x, w, add = torch.randn((71, H), generator=g).to(kind), torch.rand((71, 4), generator=g) + 0.1, torch.randn((71, H), generator=g)
    ids = torch.full((71, 4), -1, dtype=torch.int32)
    ids[:67, 0], ids[20:49, 1], ids[[3, 65], 2], ids[33, 3], ids[50:53, 1] = 2, 0, 4, 3, 6
    w[7, 0] = 0.0
    for limit in (10.0, 0.0):
        want = gr.exact(x.float(), gu, down, t1, t2, ids, w, limit)
        got = gt.run(x, gu, down, t1, t2, ids, w, limit)
        assert apart(got, want) < 1e-3 and not got[67:].any() and not got[7].any()
        into = torch.full_like(got, float("nan"))
        assert gt.run(x, gu, down, t1, t2, ids, w, limit, scale=2.0, add=add, out=into) is into and apart(into, 2 * want + add) < 1e-3
    swapped = torch.where(ids == 0, 2, torch.where(ids == 2, 0, ids))
    assert apart(gt.run(x, gu, down, t1, t2, swapped, w, 10.0), want) > 0.1


def test_a_row_does_not_depend_on_its_company():
    """Whoever stands beside it in the call, in the tile or on another place of it: the same but for the order in which its few parts are added."""
    g = torch.Generator().manual_seed(6)
    gu, down = fields(19, 16, 3, g)
    x, w, ids = torch.randn((70, H), generator=g), torch.rand((70, 2), generator=g), torch.randint(0, 3, (70, 2), generator=g).to(torch.int32)
    whole = gt.run(x, gu, down, 19, 16, ids, w, 10.0)
    order = torch.randperm(70, generator=g)
    assert apart(gt.run(x[order], gu, down, 19, 16, ids[order], w[order], 10.0), whole[order]) < 3e-7
    assert apart(gt.run(x[11:14], gu, down, 19, 16, ids[11:14], w[11:14], 10.0), whole[11:14]) < 3e-7


def test_a_long_call_goes_in_pieces(monkeypatch):
    g = torch.Generator().manual_seed(7)
    gu, down = fields(19, 19, 3, g)
    x, w, ids, add = torch.randn((23, H), generator=g), torch.rand((23, 2), generator=g), torch.randint(-1, 3, (23, 2), generator=g), torch.randn((23, H), generator=g)
    whole = gt.run(x, gu, down, 19, 19, ids, w, 10.0, add=add)
    monkeypatch.setattr(gt, "ROWS", 10)
    assert apart(gt.run(x, gu, down, 19, 19, ids, w, 10.0, add=add), whole) < 3e-7
    into = add.clone()
    assert gt.run(x, gu, down, 19, 19, ids, w, 10.0, add=into, out=into) is into and apart(into, whole) < 3e-7


def test_nothing_here(lib):
    g = torch.Generator().manual_seed(1)
    gu, down = fields(19, 19, 2, g)
    x, w = torch.randn((3, H), generator=g), torch.ones((3, 6))
    assert not gt.run(x, gu, down, 19, 19, torch.full((3, 6), -1), w, 10.0).any()
    add = torch.randn((3, H), generator=g)
    assert torch.equal(gt.run(x, gu, down, 19, 19, torch.full((3, 6), 2), w, 10.0, add=add), add)
    with pytest.raises(RuntimeError, match="does not take"):
        gt.run(x, gu, down, 12, 19, torch.zeros((3, 6)), w, 10.0)
    with pytest.raises(ValueError):
        gt.run(x, gu, down, 19, 19, torch.zeros((3, 6)), w, 10.0, out=torch.zeros((3, H), dtype=torch.float16))


def test_the_work_area_is_booked_as_the_kernel_has_it(lib, monkeypatch):
    got, whole = [], torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: (got.append(a[0]) if k.get("dtype") == torch.uint8 else None, whole(*a, **k))[1])
    g = torch.Generator().manual_seed(1)
    monkeypatch.setattr(gt, "ROWS", 50)
    for rows, k, places, lanes, kind in ((1, 6, 1, None, torch.float32), (40, 2, 5, None, torch.bfloat16), (9, 6, 3, 11, torch.float32), (70, 1, 2, 65, torch.float32), (70, 1, 2, None, torch.float32), (70, 1, 2, 65, torch.float16)):
        gu, down = fields(19, 19, places, g)
        gt.run(torch.zeros((rows, H), dtype=kind), gu, down, 19, 19, torch.full((rows, k), -1), torch.ones((rows, k)), 10.0, lanes=lanes)
        assert max(got) == gt.work_bytes(rows, k, places, H, I, lanes, kind == torch.float16) and len(got) == (2 if rows > 50 and lanes is None else 1)
        got.clear()
    monkeypatch.undo()
    assert gt.work_bytes(2048, 6, 50) < 80 << 20 and gt.work_bytes(4096, 6, 384) == gt.work_bytes(30000, 6, 384) < 160 << 20


def test_a_caller_who_knows_the_number_of_lanes():
    """The same with an area for as many; with more lanes than he said no row that has one is a number, and nothing is written behind the area."""
    g = torch.Generator().manual_seed(2)
    gu, down = fields(16, 19, 4, g)
    x, w = torch.randn((90, H), generator=g).half(), torch.rand((90, 3), generator=g) + 0.1
    ids = torch.where(torch.rand((90, 3), generator=g) < 0.4, torch.randint(0, 4, (90, 3), generator=g), -1)
    here, whole = int((ids >= 0).sum()), gt.run(x, gu, down, 16, 19, ids, w, 10.0)
    assert here > 64 and torch.equal(gt.run(x, gu, down, 16, 19, ids, w, 10.0, lanes=here), whole)
    has = (ids >= 0).any(1)
    assert 0 < int(has.sum()) < 90
    for said in (here - 1, 5, 1):
        got = gt.run(x, gu, down, 16, 19, ids, w, 10.0, lanes=said)
        assert got[has].isnan().all() and not got[~has].any()
    raw, fill = torch.empty, []

    def guarded(*a, **k):
        t = raw(*a, **k)
        if k.get("dtype") != torch.uint8:
            return t
        big = raw((a[0] + 4096,), dtype=torch.uint8).fill_(171)
        fill.append(big[a[0]:])
        return big[: a[0]]

    torch.empty = guarded
    try:
        for said in (here - 1, 5, 1):
            gt.run(x, gu, down, 16, 19, ids, w, 10.0, lanes=said)
    finally:
        torch.empty = raw
    assert len(fill) == 3 and all((v == 171).all() for v in fill)


def test_a_start_asks_the_card(monkeypatch, caplog):
    """Right within fp16; with the arithmetic of 8-bit activations, with a lost limit or without a library it is not taken, and the reason stands in the log."""
    monkeypatch.setattr(gt, "_CHECKED", {})
    monkeypatch.setattr(gt, "_SAID", set())
    assert gt.prepare(CPU, 19, 16, 10.0, H, I) and gt._CHECKED == {(0, 19, 16): True}
    for wrong in (lambda x, gu, down, t1, t2, ids, w, limit: gr.run(x[:8], gu, down, t1, t2, ids[:8], w[:8], limit) if len(x) == 8 else gr.exact(x, gu, down, t1, t2, ids, w, limit),
                  lambda x, gu, down, t1, t2, ids, w, limit: gr.exact(x, gu, down, t1, t2, ids, w, 0.0), lambda *_a: 1 / 0):
        monkeypatch.setattr(gt, "_CHECKED", {})
        monkeypatch.setattr(gt, "run", wrong)
        assert not gt.prepare(CPU, 19, 16, 10.0, H, I) and gt._CHECKED == {(0, 19, 16): False}
    monkeypatch.setattr(gt, "_CHECKED", {})
    assert not gt.prepare(CPU, 12, 16, 10.0, H, I) and not gt._CHECKED
    monkeypatch.undo()
    monkeypatch.setattr(gt, "_CHECKED", {})
    monkeypatch.setattr(gt, "_SAID", set())
    monkeypatch.setenv(gt.ENV, "0")                              # switched off it is asked all the same: a server may be told to use it later
    assert gt.prepare(CPU, 19, 16, 10.0, H, I) and "off" in gt._SAID


def test_a_start_asks_whether_it_adds_rightly_too(monkeypatch, caplog):
    """Added to sums that stand there, as a prompt's experts out of host RAM are: as near to the exact result as the way with sums of a call's own. A card that does not is told so and goes on as before, with its own experts too;
    the kernel itself goes on serving."""
    pytest.importorskip("gguf")
    from flliper.srt.expfmt import entry, registry
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    monkeypatch.setattr(entry, "current_kind", lambda: registry.ExpertKind(clamp=10.0))
    whole = gt.run

    def start(run):
        for name, value in (("_CHECKED", {}), ("_ADDS", {}), ("_SAID", set())):
            monkeypatch.setattr(gt, name, value)
        monkeypatch.setattr(gt, "run", run)
        caplog.clear()
        with caplog.at_level("INFO"):
            assert gt.prepare(CPU, 19, 16, 10.0, H, I)
        monkeypatch.setattr(gt, "run", whole)
        return gt._ADDS[(0, 19, 16)], "\n".join(r.getMessage() for r in caplog.records)

    right, said = start(whole)
    assert right and "GGUF-TILES-ADD right" in said and "NOT IN USE" not in said
    line = next(r for r in said.splitlines() if "GGUF-TILES-ADD" in r)
    assert [int(p.split(" rows ")[0].split()[-1]) >= gt.NOBODYS for p in line.split("exchanged), ")[1:]] == [True, True]             # (in the call of eight rows, too: every one of those has an expert)

    def forgets(x, *a, add=None, out=None, **k):                 # what stood there is gone
        return whole(x, *a, add=None, out=out, **k)

    def twice(x, *a, add=None, out=None, **k):                   # what stood there is added once more
        return whole(x, *a, add=None if add is None else 2 * add, out=out, **k)

    def touches(x, gu, down, t1, t2, ids, w, *a, add=None, out=None, **k):          # a row without an expert is not left alone
        y = whole(x, gu, down, t1, t2, ids, w, *a, add=add, out=out, **k)
        if add is not None:
            y[(ids < 0).all(1)] *= 1 + 2e-7                      # (the last bit)
            only.append(len(x))
        return y

    only, size = [], []

    def sees(x, *a, add=None, out=None, **k):                    # how large what stands there is beside what comes to it
        if add is None:
            return whole(x, *a, add=add, out=out, **k)
        before = add.clone()
        y = whole(x, *a, add=add, out=out, **k)
        size.append(float(before.norm() / (y - before).norm()))
        return y

    def coarse(x, gu, down, t1, t2, ids, w, *a, add=None, out=None, **k):           # right, but farther away than the way there was
        before = None if add is None else add.clone()
        y = whole(x, gu, down, t1, t2, ids, w, *a, add=add, out=out, **k)
        return y if add is None else y.add_((y - before) - (y - before).to(torch.bfloat16), alpha=2.0)

    def breaks(x, *a, add=None, out=None, **k):
        if add is not None:
            raise RuntimeError("no such launch")
        return whole(x, *a, add=add, out=out, **k)

    g = torch.Generator().manual_seed(5)
    gu, down = fields(19, 16, 3, g)
    x, w, ids = torch.randn((9, H), generator=g).to(torch.bfloat16), torch.rand((9, 2), generator=g), torch.randint(-1, 3, (9, 2), generator=g)
    block = ga.GgufArenaBlock(w2=down, t1=19, t3=19, t2=16, w13=gu)
    monkeypatch.setattr(gt, "takes", lambda *_a: True)
    for wrong in (forgets, twice, touches, coarse, breaks):
        right, said = start(wrong)
        assert not right and "GGUF-TILES-ADD NOT IN USE" in said and "GGUF-TILES right" in said, wrong.__name__
        out = torch.ones((9, H))
        monkeypatch.setenv(gt.ENV_ADD, "1")                      # (whoever turns the switch on turns on nothing the start has refused)
        assert gt.add_on() and not ga.add_into(block, x, ids, w, out) and torch.equal(out, torch.ones_like(out))
        assert ga.add_into(block, x, ids, w, out, anew=True) and apart(out, gr.exact(x, gu, down, 19, 16, ids, w, 10.0)) < 1e-3
    assert start(sees)[0] and len(size) == 4 and all(0.3 < s < 3.0 for s in size), size         # (as large as the result: whoever forgets it is as far off as that, not a thousandth)
    assert only == [8 + gt.NOBODYS] * 2 + [130 + gt.NOBODYS] * 2
    assert start(whole)[0] and ga.add_into(block, x, ids, w, torch.ones((9, H)))
    monkeypatch.setattr(gt, "NOBODYS", 0)                        # the made-up eight rows alone: nobody has looked at a row without an expert, and that is not "right"
    case = gr.case(19, 16, H, I, 10.0)
    assert not (case[3][:8] < 0).all(1).any()
    monkeypatch.setattr(gr, "CASE_ROWS", (8, 8))
    assert not start(whole)[0]


def test_a_tier_call_goes_there(monkeypatch):
    """gguf_arena.masked_moe: a call outside a recording, whatever its length; scale, addend and dtype are the caller's; a recorded one, one over a strided stack and the start's question to the MMQ are not."""
    pytest.importorskip("gguf")
    from flliper.srt.expfmt import entry, registry
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    monkeypatch.setattr(entry, "current_kind", lambda: registry.ExpertKind(clamp=10.0))
    g = torch.Generator().manual_seed(3)
    gu, down = fields(19, 16, 3, g)
    x, w, ids = torch.randn((20, H), generator=g).to(torch.bfloat16), torch.rand((20, 2), generator=g), torch.randint(-1, 3, (20, 2), generator=g).to(torch.int32)
    block, want = ga.GgufArenaBlock(w2=down, t1=19, t3=19, t2=16, w13=gu), gr.exact(x, gu, down, 19, 16, ids, w, 10.0)
    asked, right = [], {"takes": True}
    monkeypatch.setattr(gt, "takes", lambda x, gu, down, t1, t3, t2, ids: asked.append((len(x), t1, t3, t2)) or right["takes"])
    plus = torch.ones((20, H), dtype=torch.bfloat16)
    assert apart(ga.masked_moe(x, block, ids, w, out_fp32=True), want) < 1e-3
    assert apart(ga.masked_moe(x, block, ids, w, out_fp32=True, add=lambda: plus, routed_scaling_factor=2.0), 2 * want + 1) < 1e-3 and torch.equal(plus, torch.ones_like(plus))
    got = ga.masked_moe(x[:2], block, ids[:2], w[:2])
    assert got.dtype == torch.bfloat16 and asked == [(20, 19, 19, 16)] * 2 + [(2, 19, 19, 16)]
    right["takes"] = False
    monkeypatch.setattr(gt, "run", lambda *_a: pytest.fail("not asked for"))
    monkeypatch.setattr(ga, "_mul_mat_id", lambda x, w, t, rows, k, n, rt, strided=False: torch.zeros((rt.ids.numel(), rows)))
    ga.masked_moe(x, block, ids, w, out_fp32=True)


def test_who_takes_it(monkeypatch):
    monkeypatch.setattr(gt, "_CHECKED", {(0, 19, 16): True})

    class Card:
        is_cuda, dtype, device = True, torch.bfloat16, torch.device("cuda", 0)

    asks = lambda t1=19, t3=19, t2=16, ids=torch.zeros((4, 6)): gt.takes(Card(), Card(), Card(), t1, t3, t2, ids)  # noqa: E731
    assert asks() and not asks(t3=16) and not asks(t2=19) and not asks(t1=12, t3=12) and not asks(ids=torch.zeros((0, 6)))
    monkeypatch.setattr(gr, "_ASIDE", True)
    assert not asks()
    monkeypatch.setattr(gr, "_ASIDE", False)
    monkeypatch.setattr(gr, "_capturing", lambda: True)          # a recorded round: of the lengths the start has found, and in the card's one work area
    monkeypatch.setattr(gt, "_need", lambda x, gu, ids: 1000 * len(ids))
    monkeypatch.setattr(gr, "_stream", lambda device: 7)
    monkeypatch.setattr(gr, "_WORK", {Card.device: torch.empty(4000, dtype=torch.uint8)})
    monkeypatch.setattr(gr, "_OWNER", {})
    monkeypatch.setattr(gt, "_ROUNDS", {})
    assert not asks() and not gr._OWNER
    monkeypatch.setattr(gt, "_ROUNDS", {(0, 19, 16): {4, 5}})
    assert asks() and not asks(ids=torch.zeros((3, 6))) and not asks(ids=torch.zeros((5, 6))) and gr._OWNER == {Card.device: 7}
    gr._OWNER[Card.device] = 8                                   # (another stream's)
    assert not asks()
    gr._OWNER.clear()
    monkeypatch.setattr(gr, "_WORK", {})
    assert not asks()
    monkeypatch.setattr(gr, "_capturing", lambda: False)
    monkeypatch.setenv(gt.ENV, "0")
    assert not asks()


def test_where_it_does_not_serve_the_mmq_goes_in_pieces(monkeypatch):
    """... that need no more than the room which is booked for these kernels, whatever the reason; another format's call, a recorded one and the start's question are left as they are."""
    pytest.importorskip("gguf")
    from flliper.srt.expfmt import entry, registry
    from flliper.srt.expfmt.formats import gguf as fmt
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga, gguf_fuse as gf

    monkeypatch.setattr(fmt, "_llama_mmq_serving", lambda: False)
    monkeypatch.setattr(gf, "price_verdict", lambda: "fused")
    for places in (35, 50, 384):
        rows = gt.rows_without(6, places, gr.HIDDEN, gr.INTER)
        assert 300 < rows < 600 and fmt.fused_transient_bytes(rows, gr.HIDDEN, gr.INTER, 6) <= gt.work_bytes(gt.ROWS, 6, places) < fmt.fused_transient_bytes(rows + 64, gr.HIDDEN, gr.INTER, 6)
    with monkeypatch.context() as m:                             # a card whose self-test has not passed has the older, dearer chain
        m.setattr(gf, "price_verdict", lambda: "not passed")
        old = gt.rows_without(6, 50, gr.HIDDEN, gr.INTER)
        assert 128 <= old < rows and fmt.old_transient_bytes(old, gr.HIDDEN, gr.INTER, 6) <= gt.work_bytes(gt.ROWS, 6, 50)

    class Card:
        is_cuda, dtype, device = True, torch.bfloat16, torch.device("cuda", 0)

        def __init__(self, rows):
            self.shape = (rows, gr.HIDDEN)

    asks = lambda rows=5000, t1=19: gt.in_pieces(Card(rows), 50, gr.INTER, t1, 16, torch.zeros((1, 6)))  # noqa: E731
    assert 300 < asks() < 600 and asks(asks()) == 0 and asks(t1=23) == 0
    monkeypatch.setattr(gr, "_ASIDE", True)
    assert asks() == 0
    monkeypatch.setattr(gr, "_ASIDE", False)
    monkeypatch.setattr(gr, "_capturing", lambda: True)
    assert asks() == 0
    monkeypatch.undo()
    monkeypatch.setattr(entry, "current_kind", lambda: registry.ExpertKind(clamp=10.0))
    g = torch.Generator().manual_seed(3)
    gu, down = fields(19, 16, 3, g)
    x, w, ids = torch.randn((23, H), generator=g), torch.rand((23, 2), generator=g), torch.randint(0, 3, (23, 2), generator=g).to(torch.int32)
    block, seen = ga.GgufArenaBlock(w2=down, t1=19, t3=19, t2=16, w13=gu), []

    def product(x, w, t, rows, top_k, tokens, rt, strided=False):
        lanes = rt.ids.reshape(-1)
        seen.append(int(rt.ids.shape[0]))
        xs = x if x.shape[0] == lanes.numel() else x.repeat_interleave(rt.ids.shape[1], 0)
        return torch.stack([gr.unpack(w[int(e)], t) @ xs[j].float() for j, e in enumerate(lanes)])

    monkeypatch.setattr(ga, "_mul_mat_id", product)
    whole = ga.masked_moe(x, block, ids, w, out_fp32=True)
    assert set(seen) == {23}
    seen.clear()
    monkeypatch.setattr(gt, "in_pieces", lambda x, *_a: 10 if len(x) > 10 else 0)
    plus = torch.ones((23, H))
    assert apart(ga.masked_moe(x, block, ids, w, out_fp32=True, add=lambda: plus), whole + 1) < 1e-6 and set(seen) == {10, 3}
    assert ga.masked_moe(x.to(torch.bfloat16), block, ids, w).dtype == torch.bfloat16


def test_the_streamed_experts_go_straight_into_the_windows_sums(monkeypatch):
    """formhp_cold_stream: a block of experts out of host RAM in one call for all rows of the window, added where the sums stand, in fp32 all the way; where the kernel does not serve, a call a sub-chunk as before."""
    pytest.importorskip("gguf")
    from flliper.srt.expfmt import entry, registry
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
    from flliper.srt.layers.moe import formhp_cold_stream as cs, formhp_tier_calls as tc

    monkeypatch.setattr(entry, "current_kind", lambda: registry.ExpertKind(clamp=10.0))
    g = torch.Generator().manual_seed(5)
    gu, down = fields(19, 16, 3, g)
    x, w, ids = torch.randn((23, H), generator=g).to(torch.bfloat16), torch.rand((23, 2), generator=g), torch.randint(-1, 3, (23, 2), generator=g)
    block, there = ga.GgufArenaBlock(w2=down, t1=19, t3=19, t2=16, w13=gu), torch.randn((23, H), generator=g)
    want, seen, serves = there + gr.exact(x, gu, down, 19, 16, ids, w, 10.0).float(), [], [True]
    whole = gt.run
    monkeypatch.setattr(gt, "takes", lambda *_a: serves[0])
    monkeypatch.setattr(gt, "run", lambda x, *a, **k: seen.append((len(x), k["add"] is k["out"])) or whole(x, *a, **k))
    stream = type("Stream", (), {"tier_fn": staticmethod(cs._default_tier_fn), "sub_chunk_rows": 10, "_iss_n": {}, "_tier_calls": cs.GpuStreamColdWave._tier_calls})()
    out = there.clone()
    assert tc.straight(block, x, ids, w, out) and seen == [(23, True)] and apart(out, want) < 1e-3 and apart(out - there, want - there) < 1e-3
    out = there.clone()
    stream._tier_calls(block, x, ids.to(torch.int32), w, out)
    assert apart(out, want) < 1e-3 and stream._iss_n == {"tier_calls": 1} and len(seen) == 2
    serves[0] = False
    out = there.clone()
    assert not tc.straight(block, x, ids, w, out) and torch.equal(out, there) and not tc.straight(object(), x, ids, w, out)
    monkeypatch.setattr(cs, "_tier_sums", lambda _b, h, s, w: seen.append(len(h)) or torch.zeros_like(h))
    stream._tier_calls(block, x, ids.to(torch.int32), w, out)
    assert seen[2:] == [10, 10, 3] and stream._iss_n == {"tier_calls": 4}


def test_the_cards_own_experts_too(monkeypatch):
    """formhp_worker_forward's host tier: a call for as many rows as the switch allows, its sums where the window has them, whatever stood there; another format's kernel, or a card where this one does not serve, is asked as before."""
    pytest.importorskip("gguf")
    import types

    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt import entry, registry
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
    from flliper.srt.layers.moe import formhp_tier_calls as tc

    monkeypatch.setattr(entry, "current_kind", lambda: registry.ExpertKind(clamp=10.0))
    g = torch.Generator().manual_seed(5)
    gu, down = fields(19, 16, 3, g)
    x, w, ids = torch.randn((9, H), generator=g).to(torch.bfloat16), torch.rand((9, 2), generator=g), torch.randint(-1, 3, (9, 2), generator=g)
    experts = types.SimpleNamespace(arenas=types.SimpleNamespace(blocks={4: ga.GgufArenaBlock(w2=down, t1=19, t3=19, t2=16, w13=gu)}))
    monkeypatch.setattr(gt, "takes", lambda *_a: True)
    out = torch.full((9, H), 7.0)
    assert tc.own(experts, 4, x, ids, w, out) and apart(out, gr.exact(x, gu, down, 19, 16, ids, w, 10.0)) < 1e-3
    assert not tc.own(experts, 5, x, ids, w, out) and not tc.own(object(), 4, x, ids, w, out)
    monkeypatch.setattr(gt, "takes", lambda *_a: False)
    before = out.clone()
    assert not tc.own(experts, 4, x, ids, w, out) and torch.equal(out, before)
    monkeypatch.setattr(tc, "any_rows", lambda: False)
    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(name="gguf"))
    for checked, rows in (({(0, 19, 19): True, (0, 19, 16): True}, 8192), ({(0, 19, 19): True, (0, 19, 16): False}, 2048), ({}, 2048), ({(1, 19, 19): True}, 2048)):
        monkeypatch.setattr(gt, "_CHECKED", checked)
        assert tc.rows_a_call(2048) == rows
    monkeypatch.setattr(gt, "_CHECKED", {(0, 19, 19): True})
    assert tc.rows_a_call(2048) == 8192
    monkeypatch.setenv(gt.ENV, "0")
    assert tc.rows_a_call(2048) == 2048
    monkeypatch.delenv(gt.ENV)
    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(name="nvfp4"))
    assert tc.rows_a_call(2048) == 2048


# ---- recorded rounds -------------------------------------------------------------------------------------------------------------------------------
def tape(call):
    """What CUDA keeps of a call that is recorded: the launches' arguments by value -- every address and every count as it was then; nothing runs. Played, they run with those and see what stands at the addresses by now."""
    kept, lib, capturing = [], gt._LIB["sim"], gr._capturing
    gt._LIB["sim"] = types.SimpleNamespace(formhp_gguf_tiles_work=lib.formhp_gguf_tiles_work, formhp_gguf_tiles_run=lambda a, stream: kept.append(gt.Args.from_buffer_copy(a._obj)) or 0)
    gr._capturing = lambda: True
    try:
        call()
    finally:
        gt._LIB["sim"], gr._capturing = lib, capturing
    assert len(kept) == 1

    def play():
        assert lib.formhp_gguf_tiles_run(ctypes.byref(kept[0]), None) == 0
    return play


@pytest.fixture
def card(monkeypatch):
    """A card whose start has shown both ways right, with its one work area, full of bytes that are no numbers."""
    assert gr.load("sim") is not None
    for m in (gr, gt):
        monkeypatch.setattr(m, "_CHECKED", {(0, 19, 19): True, (0, 19, 16): True})
    monkeypatch.setattr(gt, "_ROUNDS", {})
    monkeypatch.setattr(gr, "_OWNER", {})
    monkeypatch.setattr(gr, "_WORK", {CPU: torch.full((gr.area_bytes(),), 0xFF, dtype=torch.uint8)})


@pytest.mark.parametrize("t1,t2", [(19, 19), (16, 16), (19, 16)])
def test_a_recording_goes_on_when_experts_move(card, t1, t2):
    """Recorded once, when no row asked for anybody here, as a start records. Then round after round: other rows ask, experts change places with each other, leave the card, come to it -- fields and numbers change where they
    stand. Every time the recording's answer is that of the launches of today for the same round, asked anew, and the exact one."""
    E, places, T, K, g = 12, 7, 48, 3, torch.Generator().manual_seed(5)
    whole = fields(t1, t2, E, g)
    gu, down = (torch.full_like(f[:places], 255) for f in whole)
    lies = [-1] * E                                              # expert -> place: what the card's tables say
    x, w, ids, out = torch.empty((T, H), dtype=torch.bfloat16), torch.empty((T, K)), torch.full((T, K), -1, dtype=torch.int32), torch.empty((T, H))
    made = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(torch, "empty", lambda *a, _f=torch.empty, **k: made.append(a) or _f(*a, **k))
        play = tape(lambda: gt.run(x, gu, down, t1, t2, ids, w, 10.0, out=out))
    assert not made, "a recording brought memory of its own"

    def comes(e, place):
        for f, all_ in zip((gu, down), whole):
            f[place] = all_[e]
        lies[e] = place

    def a_round(asked):
        x.copy_(torch.randn((T, H), generator=g)), w.copy_(torch.rand((T, K), generator=g) + 0.1)
        ids.copy_(torch.tensor(lies, dtype=torch.int32)[asked])
        out.fill_(float("nan"))
        gr._WORK[CPU].fill_(0xFF)
        play()
        today = gr.rounds(x, gu, down, t1, t2, ids, w, 10.0)
        want = gr.exact(x, whole[0], whole[1], t1, t2, torch.where(ids >= 0, asked, -1), w, 10.0)       # (by the experts' names: a wrong place cannot hide in it)
        return apart(out, want), apart(out, today), int((ids >= 0).sum())

    for e in range(5):
        comes(e, e)
    hot = lambda: torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])  # noqa: E731
    seen = [a_round(hot())]
    comes(0, 3), comes(3, 0)                                     # two change places
    seen.append(a_round(hot()))
    lies[1] = -1                                                 # one goes to another card, one comes in its place, one to a place nobody had
    comes(9, 1), comes(11, 6)
    seen.append(a_round(hot()))
    seen.append(a_round(torch.stack([torch.tensor([9, 11, 0])] * T)))              # every row asks for the same three: tiles there were none of when it was recorded
    lies[:] = [-1] * E
    out.fill_(1.0), ids.fill_(-1), play()
    assert not out.any()                                         # nobody here
    assert all(far < 1e-3 and near < 3e-2 for far, near, _n in seen), seen
    assert seen[3][2] == T * K and len({n for *_x, n in seen}) > 2, seen


def _blocks(n=4, places=5, E=9):
    """Blocks of two pairs of types with ``places`` of ``E`` experts here; often: the first ones."""
    g, out = torch.Generator().manual_seed(9), []
    for i in range(n):
        t2 = 19 if i % 2 else 16
        at = torch.full((E,), -1, dtype=torch.int32)
        at[torch.randperm(E, generator=g)[:places]] = torch.arange(places, dtype=torch.int32)
        out.append((*fields(19, t2, places, g), 19, t2, at, torch.arange(E, 0, -1).double() * 100))
    return out


def _clock(us):
    """The two ways run; us(rows, types of the second field) -> what the card takes for them."""
    asked = []

    def times(ways, device, ahead):
        seen, run = [], gt.run
        gt.run = lambda x, gu, down, t1, t2, *a, **k: seen.append((len(x), t2)) or run(x, gu, down, t1, t2, *a, **k)
        try:
            ahead(), [w() for w in ways]
        finally:
            gt.run = run
        asked.append(seen[0])
        return [v * len(seen) for v in us(*seen[0])]
    times.asked = asked
    return times


@pytest.fixture
def loading():
    """What the start's questions meet: the loader has the model's own type set for all of torch."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def test_the_clock_asks_the_same_while_a_model_is_loaded(card, monkeypatch, loading):
    """The kernels get the weights in fp32 as they are: a copy more in every call would be timed with them."""
    seen, real, blocks = [], gt.run, _blocks()
    monkeypatch.setattr(gt, "run", lambda x, gu, down, t1, t2, ids, w, *a, **k: seen.append((x, ids, w)) or real(x, gu, down, t1, t2, ids, w, *a, **k))
    times = lambda ways, device, ahead: [w() and 1.0 for w in ways]  # noqa: E731
    gt._clock(blocks, 16, 3, 10.0, times)
    here, seen[:] = list(seen), []
    torch.set_default_dtype(torch.float32)
    gt._clock(blocks, 16, 3, 10.0, times)
    assert len(here) == len(seen) and all(torch.equal(a, b) and a.dtype == b.dtype for one, other in zip(here, seen) for a, b in zip(one, other)) and {w.dtype for *_x, w in here} == {torch.float32}


def test_the_start_takes_what_the_clock_says(card, caplog):
    """From the widest round down to the first that stays, for each pair of types; nothing is written for the others, and nobody's stream has the area afterwards."""
    times = _clock(lambda rows, t2: (20.0, 10.0) if rows >= (10 if t2 == 16 else 5) else (10.0, 10.0))
    with caplog.at_level(logging.INFO, logger=gt.logger.name):
        got = gt.settle(_blocks(), (2, 16, 3, 5, 10), 3, 10.0, times=times, sizes=(H, I), tape=tape)
    assert got == {(19, 19, 16): True, (19, 19, 10): True, (19, 19, 5): True, (19, 19, 3): False, (19, 16, 16): True, (19, 16, 10): True, (19, 16, 5): False}
    assert times.asked == [(16, 19), (10, 19), (5, 19), (3, 19), (16, 16), (10, 16), (5, 16)]
    assert gt._ROUNDS == {(0, 19, 19): {16, 10, 5}, (0, 19, 16): {16, 10}} and not gr._OWNER
    assert "16: 20 / 10 -> tiles (" in caplog.text and "5: 10 / 10 (stays, and so do shorter ones)" in caplog.text and "5 of 7 are these kernels'" in caplog.text
    assert not gt.settle([], (16,), 3, 10.0) and not gt.settle(_blocks(), (), 3, 10.0) and not gt.settle(_blocks(), (16,), 3, 10.0, times=times, tape=tape), "other widths than the other way is compiled for"


@pytest.mark.parametrize("what", ["the rows' numbers are recorded", "the lanes are counted", "another answer", "no recording", "the clock fails", "switched off", "the kernels are off", "not right there", "no room"])
def test_a_start_that_leaves_them_out(card, monkeypatch, caplog, what):
    gt._ROUNDS.update({(0, 19, 19): {40}, (0, 19, 16): {40}})    # (a start before this one)
    times, play, run = _clock(lambda rows, t2: (20.0, 10.0)), tape, gt.run
    if what == "the rows' numbers are recorded":                 # as if the host had read them: the places of the round that was recorded
        def play(call):
            frozen = []
            monkeypatch.setattr(gt, "run", lambda x, gu, down, t1, t2, ids, w, limit, **k: frozen.append(ids.clone()) or run(x, gu, down, t1, t2, frozen[0], w, limit, **k))
            try:
                return lambda _p=tape(call), _f=frozen: _p()
            finally:
                monkeypatch.setattr(gt, "run", run)
    if what == "the lanes are counted":                          # an area and grids for as many lanes as had an expert when it was recorded
        def play(call):
            monkeypatch.setattr(gt, "run", lambda *a, **k: run(*a, lanes=int((a[5] >= 0).sum()), **k))
            try:
                return tape(call)
            finally:
                monkeypatch.setattr(gt, "run", run)
    if what == "another answer":
        monkeypatch.setattr(gt, "run", lambda x, gu, down, t1, t2, ids, *a, **k: run(x, gu, down, t1, t2, ids if k else ids.clamp_min(0), *a, **k))
    if what == "no recording":
        play = lambda call: (_ for _ in ()).throw(RuntimeError("planted: cannot be recorded"))  # noqa: E731
    if what == "the clock fails":
        times = lambda ways, device, ahead: (_ for _ in ()).throw(RuntimeError("planted: no time"))  # noqa: E731
    if what == "switched off":
        monkeypatch.setenv(gt.ENV_ROUNDS, "0")
    if what == "the kernels are off":
        monkeypatch.setenv(gt.ENV, "0")
    if what == "not right there":
        monkeypatch.setattr(gt, "_CHECKED", {(0, 19, 19): False})
    if what == "no room":
        monkeypatch.setattr(gr, "area_bytes", lambda: 1000)
    with caplog.at_level(logging.INFO, logger=gt.logger.name):
        got = gt.settle(_blocks(), (16, 10), 3, 10.0, times=times, sizes=(H, I), tape=play)
    assert not any(got.values()) and not gt._ROUNDS and not gr._OWNER
    says = {"the rows' numbers are recorded": "a recording is 1.0e+00 from the exact result", "the lanes are counted": "a recording is inf from the exact result", "another answer": "from the answers of GGUF-ROUTED",
            "no recording": "planted: cannot be recorded", "the clock fails": "planted: no time", "switched off": f"{gt.ENV_ROUNDS}=0", "the kernels are off": f"{gt.ENV}=0", "not right there": "not both ways serve there",
            "no room": "16: stays, it would work in "}
    assert says[what] in caplog.text


def test_whom_a_round_asks_for():
    often = torch.tensor([100.0, 0.0, 30.0, 0.0, 10.0, 10.0])
    a = gt.drawn(often, 400, 2, 1)
    assert tuple(a.shape) == (400, 2) and all(len(set(r)) == 2 for r in a.tolist()) and torch.equal(a, gt.drawn(often, 400, 2, 1))
    n = torch.bincount(a.flatten(), minlength=6)
    assert n[0] > n[2] > n[4] > n[1], n


def test_the_construction_asks_for_a_cards_own_experts(card, monkeypatch, caplog):
    pytest.importorskip("gguf")
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    monkeypatch.setattr(ga, "activation_limit", lambda: 10.0)
    got = []
    monkeypatch.setattr(gt, "settle", lambda *a: got.append(a) or {(19, 16, 128): True})
    arenas = {3: types.SimpleNamespace(w13="gu3", w2="down3", t1=19, t3=19, t2=16), 1: types.SimpleNamespace(w13="gu1", w2="down1", t1=19, t3=19, t2=19), 2: types.SimpleNamespace(w13=None, w2="x", t1=19, t3=19, t2=19),
              4: types.SimpleNamespace(w13="gu4", w2="x", t1=21, t3=21, t2=19), 5: types.SimpleNamespace(gate="another format")}
    places = lambda l: np.where(np.array([1, 0, 1]) == 1, np.array([l, 7, 0], dtype=np.int16).astype(np.int32), -1)  # noqa: E731
    often = np.arange(18, dtype=np.float64).reshape(6, 3)
    assert gt.at_construction(arenas, places, often, (1, 128), 6) == {(19, 16, 128): True}
    (blocks, rows, k, limit), = got
    assert [b[:4] for b in blocks] == [("gu1", "down1", 19, 19), ("gu3", "down3", 19, 16)] and (rows, k, limit) == ([1, 128], 6, 10.0)
    assert [b[4].tolist() for b in blocks] == [[1, -1, 0], [3, -1, 0]] and blocks[1][5].tolist() == [9.0, 10.0, 11.0]
    with caplog.at_level(logging.INFO, logger=gt.logger.name):
        gt.at_construction(arenas, places, None, (128,), 6)
        assert got[1][0][0][5].tolist() == [1.0] * 3 and "as if all were alike" in caplog.text
        assert gt.at_construction({5: arenas[5]}, places, often, (128,), 6) == {} == gt.at_construction(arenas, places, often, None, 6) and len(got) == 2
        assert gt.at_construction(arenas, lambda l: 1 / 0, often, (128,), 6) == {} and "could not be looked at" in caplog.text


def test_the_recorded_rounds_of_128_rows_fit_the_area():
    """Six experts a row, as many places as a card has beside the ones it may lend out: in the area every card has booked for the recorded rounds."""
    assert gt.work_bytes(128, 6, 400) < 6 << 20 < gr.area_bytes()
