"""A prompt's GGUF experts on a V100, unpacked and multiplied in one launch (formhp_gguf_fused_sm70.cuh over its host simulation): alone, and through the calls of the V100's experts (formhp_v100_experts_gguf)."""
import logging
import shutil

import pytest
import torch

pytest.importorskip("gguf")
from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as fu, gguf_routed as gr
from flliper.srt.layers.moe import formhp_v100_experts_gguf as vg
from test_gguf_routed_v100_1229 import CPU, E, H, HELD, I, K, TYPES, seat  # noqa: F401 -- a V100's experts of three layers, made up, over exact ops


@pytest.fixture
def lib(monkeypatch, tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("needs g++")
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp()))
    monkeypatch.setattr(fu, "_CHECKED", {})
    monkeypatch.setattr(fu, "_SAID", set())
    return fu.load("sim")


def off(got, want):
    return float((got.double() - want).norm() / want.norm())


@pytest.mark.parametrize("t1,t2", TYPES)
def test_a_start_asks_the_card(lib, caplog, t1, t2):
    """130 rows, 58 and eight, a third of the products beyond the limit, place 0 full of no numbers. What the start says is read by whoever wants to know that a prompt has no 8-bit activations left."""
    with caplog.at_level(logging.INFO):
        assert fu.prepare(CPU, t1, t2, 10.0, H, I, kind="sim") and fu.ready(CPU, t1, t2) and not fu.ready(CPU, t2, 20)
    said = [r.getMessage() for r in caplog.records if fu.MARK in r.getMessage()]
    assert len(said) == 1 and said[0].startswith(f"GGUF-FUSED right on cpu, types {t1} / {t2}; from the exact result: 8 rows ") and ", 58 rows " in said[0] and ", 130 rows " in said[0]
    assert all(float(p.split(" rows ")[1].split(" ")[0]) < 1.5e-3 for p in said[0].split("result: ")[1].split(", "))


@pytest.mark.parametrize("t1,t2", TYPES)
def test_every_loop_of_the_kernel_has_a_tile_in_the_start(t1, t2):
    """DeepSeek-V4.1's own sizes, for the experts' rows are drawn behind the weights. RED before with eight and 130 rows: nobody had asked for a tile of 33 to 48."""
    ids = gr.case(t1, t2, gr.HIDDEN, gr.INTER, 10.0)[3]
    lanes = [int((ids[:rows] == e).sum()) for rows in fu.ASKED for e in (1, 2, 3)]
    assert {(m + 15) // 16 for n in lanes for m in [64] * (n // 64) + [n % 64] if m} == {1, 2, 3, 4}, lanes


def test_a_start_with_the_switch_off_asks_too(lib, monkeypatch, caplog):
    """RED before: a server that was started with 0 and told 1 later went on with 8 bits, without a word."""
    monkeypatch.setenv(fu.ENV, "0")
    with caplog.at_level(logging.INFO):
        assert fu.prepare(CPU, 19, 19, 10.0, H, I, kind="sim") and not fu.ready(CPU, 19, 19)
    said = [r.getMessage() for r in caplog.records if fu.MARK in r.getMessage()]
    assert len(said) == 2 and said[0].startswith("GGUF-FUSED off (FLLIPER_FORMHP_GGUF_FUSED=0)") and "right on cpu" in said[1]
    monkeypatch.setenv(fu.ENV, "1")
    assert fu.ready(CPU, 19, 19)


def test_the_limit_is_part_of_it(lib):
    """RED without: the same launches told no limit."""
    x, gu, down, ids, w, want = gr.case(19, 19, H, I, 10.0)
    for limit, right in ((10.0, True), (0.0, False)):
        got = fu.run(x, fu.tables(gu, down), I, 19, 19, ids, w, limit, torch.zeros((len(x), H)), lib)
        assert (off(got, want) < 1.5e-3) == right


@pytest.mark.parametrize("n", [1, 16, 17, 32, 33, 48, 49, 64, 65])
def test_a_tile_of_every_length(lib, n):
    """There is a loop for 16, 32, 48 and 64 rows; an expert's rows end anywhere in them, and the lanes lie in his order already."""
    x, gu, down, ids, _w, _want = gr.case(19, 16, H, I, 10.0)
    g = torch.Generator().manual_seed(n)
    tok, w = torch.randint(0, len(x), (n + 3,), generator=g), torch.rand((n + 3,), generator=g) + 0.1
    got = torch.zeros((len(x), H))
    fu.sorted_lanes(x.half(), tok, w, fu.tables(gu, down), I, 19, 16, [(2, 0, n), (3, n, 3)], 10.0, got, lib)
    want = torch.zeros((len(x), H), dtype=torch.float64)
    for e, lanes in ((2, slice(0, n)), (3, slice(n, n + 3))):
        for i in range(lanes.start, lanes.stop):                 # (a row may ask the same expert twice)
            want[tok[i]] += gr.exact(x[tok[i]][None], gu, down, 19, 16, torch.tensor([[e]]), w[i].view(1, 1), 10.0)[0]
    assert off(got, want) < 1.5e-3


def test_a_card_that_is_wrong_goes_on_as_before(lib, monkeypatch, caplog):
    monkeypatch.setattr(fu, "_launch", lambda *_a: None)
    with caplog.at_level(logging.INFO):
        assert not fu.prepare(CPU, 19, 19, 10.0, H, I, kind="sim") and not fu.ready(CPU, 19, 19)
    said = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("GGUF-FUSED WRONG on cpu") for m in said) and any(m.startswith("GGUF-FUSED NOT IN USE: its answers to made-up experts are wrong on cpu") for m in said)
    monkeypatch.setitem(fu._LIB, "sim", None)
    assert not fu.prepare(CPU, 16, 16, 10.0, H, I, kind="sim")
    assert not fu.prepare(CPU, 19, 16, 10.0, H, I)               # (no V100)


@pytest.fixture
def fine(seat, lib, monkeypatch):  # noqa: F811
    """The seat of a card that has shown them right."""
    v, rows = seat
    monkeypatch.setitem(fu._LIB, "sm70", lib)
    monkeypatch.setattr(fu, "_CHECKED", {(0, *t): True for t in TYPES})
    monkeypatch.setattr(fu, "prepare", lambda _d, a, b, _c: fu.ready(CPU, a, b))
    v._first = v._prompt_kernels()
    assert set(v._first) == {0, 1, 2}
    return v, rows


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_a_prompts_call(fine, monkeypatch, layer):
    """150 rows in slabs of 100: one expert with more rows than a tile has, lanes of other cards' experts and lanes without a weight add nothing, more lanes than one pair of launches takes. The 8-bit kernels are not asked."""
    v, rows = fine
    monkeypatch.setattr(fu, "ROWS", 90)
    v.slab, v.ops.moe = 100, None
    g = torch.Generator().manual_seed(layer)
    h, w = torch.randn((150, H), generator=g).to(torch.bfloat16), torch.rand((150, K), generator=g) + 0.1
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(150)]).to(torch.int32)
    ids[:, 0], w[3, 0], w[7] = HELD[1], 0.0, 0.0
    here = torch.where(torch.isin(ids, torch.tensor(HELD)), ids, -1)
    want, before = gr.exact(h, *rows[layer], *TYPES[layer], here, w, 10.0), h.clone()
    got = v.partial(layer, h, ids, w)
    assert off(got, want) < 1.5e-3 and not got[7].any() and torch.equal(h, before)
    assert not v.partial(layer, h[:3], torch.full((3, K), 1, dtype=torch.int32), w[:3]).any()               # (nobody of this card)


def test_a_place_is_read_where_it_lies_now(fine):
    """An expert that came into a free place later on is computed like any other; and the table of a prompt may name places the rounds' does not (the peer's own view)."""
    v, rows = fine
    h, w = torch.randn((9, H), generator=torch.Generator().manual_seed(2)).to(torch.bfloat16), torch.ones((9, K))
    ids = torch.tensor([[4, 0, 1, 3]] * 9, dtype=torch.int32)
    assert not v.partial(1, h, ids, w).any()
    gu, down = rows[1]
    v.write_slot(1, 4, {"w13": gu[4], "w2": down[4]})
    v.g2l[1, 4] = 4
    want = gr.exact(h, gu, down, *TYPES[1], torch.where(ids == 4, ids, -1), w, 10.0)
    assert off(v.partial(1, h, ids, w), want) < 1.5e-3


def test_the_switch_and_the_question_of_the_old_way(fine, monkeypatch):
    v, rows = fine
    h, w = torch.randn((5, H), generator=torch.Generator().manual_seed(4)).to(torch.bfloat16), torch.ones((5, K))
    ids = torch.tensor([HELD] * 5, dtype=torch.int32)
    run = fu.run
    monkeypatch.setattr(fu, "run", lambda *a, **k: pytest.fail("asked although it is off"))
    assert v._with(0, rows[0][0][:3], rows[0][1][:3], K).partial(0, h, torch.zeros_like(ids), w).any() and v.ops.calls        # (the start's question to the ops stays theirs)
    monkeypatch.setenv(fu.ENV, "0")
    v.ops.calls = 0
    old = v.partial(0, h, ids, w)
    assert v.ops.calls
    monkeypatch.setattr(fu, "run", run)
    monkeypatch.delenv(fu.ENV)
    v.ops.calls = 0
    assert off(v.partial(0, h, ids, w), old.double()) < 3e-2 and not v.ops.calls


def test_what_a_call_takes_is_within_what_is_booked(monkeypatch):
    """The start books this kernel's call, a tenth of what a slab of the 8-bit kernels takes."""
    n = vg.SLAB_TOKENS
    need, booked = fu.work_bytes(n, 6, 5120, 2304), vg.prompt_bytes(5120, 2304, 6)
    assert need + n * 5120 * 4 <= booked and vg.slab_bytes(n, 5120, 2304, 6) > 9 * booked and fu.work_bytes(2 * n, 6, 5120, 2304) < 1.6 * need
    taken, empty = [], torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: taken.append(empty(*a, **k)) or taken[-1])
    monkeypatch.setattr(fu, "groups_of", lambda *a: taken.append(a[1]))
    fu.run(torch.zeros((300, 1024), dtype=torch.bfloat16), fu.tables(torch.zeros((5, 512, 200), dtype=torch.uint8), torch.zeros((5, 1024, 50), dtype=torch.uint8)), 256, 19, 19, torch.ones((300, 6), dtype=torch.int32),
           torch.ones((300, 6)), 0.0, torch.zeros((300, 1024)), object())
    assert sum(t.numel() * t.element_size() for t in taken) <= fu.work_bytes(300, 6, 1024, 256) - 72 * 1800


def test_the_old_way_takes_no_more_than_is_booked(fine, monkeypatch):
    """Switched off in a running server, or a card that has shown it wrong: 128 rows at a time, beside the result of all of them. RED before: 192, the room of whose sums was given away twice (111 MiB of 80)."""
    v, _rows = fine
    n, few, sums = vg.SLAB_TOKENS, vg.SLAB_BESIDE, lambda rows: rows * 5120 * 4
    booked, old = vg.prompt_bytes(5120, 2304, 6), sums(n) + vg.slab_bytes(few, 5120, 2304, 6) - sums(few)
    assert old <= booked < 88 << 20 and sums(n) + fu.work_bytes(n, 6, 5120, 2304) <= booked < sums(n) + vg.slab_bytes(192, 5120, 2304, 6) - sums(192)
    assert vg.prompt_bytes(5120, 2304, 6, 8) == max(sums(8) + fu.work_bytes(8, 6, 5120, 2304), vg.slab_bytes(8, 5120, 2304, 6))
    asked = []
    monkeypatch.setattr(v, "_moe", lambda L, h, ids, w, out, static=False, fused=False: asked.append((int(h.shape[0]), fused)))
    h, ids, w = torch.zeros((500, H), dtype=torch.bfloat16), torch.zeros((500, K), dtype=torch.int32), torch.ones((500, K))
    v.partial(0, h, ids, w)
    monkeypatch.setenv(fu.ENV, "0")
    v.partial(0, h, ids, w)
    assert v.slab == 2048 and asked == [(500, True)] + [(128, False)] * 3 + [(116, False)]


def test_a_call_ends_the_way_it_began(fine, monkeypatch):
    """The switch turns beside a call that has its rows for the new kernel. RED before: the older products got all 150 of them at once."""
    v, rows = fine
    v.ops.moe = None
    turned, real = [], vg._local_slots
    monkeypatch.setattr(vg, "_local_slots", lambda *a: (monkeypatch.setenv(fu.ENV, "0"), turned.append(1)) and real(*a))
    h, w = torch.randn((150, H), generator=torch.Generator().manual_seed(5)).to(torch.bfloat16), torch.ones((150, K))
    ids = torch.tensor([HELD] * 150, dtype=torch.int32)
    assert off(v.partial(0, h, ids, w), gr.exact(h, *rows[0], *TYPES[0], ids, w, 10.0)) < 1.5e-3 and turned == [1]


def test_what_it_does_not_take(lib):
    t = torch.zeros(4096, dtype=torch.uint8)
    p = t.data_ptr() + (-t.data_ptr() % 64)
    good = dict(x=p, row=p, weight=p, tile=p, first=p, second=p, out=p, tiles=0, into=1024, width=256, type=19, limit=0.0)
    for bad in (dict(tiles=0), dict(tiles=1, into=1000), dict(tiles=1, width=100), dict(tiles=1, type=12), dict(tiles=1, x=p + 2), dict(tiles=1, second=None, weight=None), dict(tiles=1, out=None)):
        assert lib.formhp_gguf_fused_run(fu.ctypes.byref(fu.Args(**{**good, **bad})), None) == -1
    with pytest.raises(ValueError, match="rows in fp16"):
        fu.sorted_lanes(torch.zeros((2, H)), None, None, fu.tables(*gr.case(19, 19, H, I, 10.0)[1:3]), I, 19, 19, [(1, 0, 1)], 0.0, torch.zeros((2, H)), lib)
    with pytest.raises(ValueError, match="cannot go into"):
        fu.run(torch.zeros((2, H)), fu.tables(*gr.case(19, 19, H, I, 10.0)[1:3]), I, 19, 19, torch.zeros((2, 1)), torch.ones((2, 1)), 0.0, torch.zeros((2, H), dtype=torch.float16), lib)
