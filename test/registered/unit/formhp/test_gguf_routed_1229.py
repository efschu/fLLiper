"""The five launches of a decode round's GGUF experts (formhp_gguf_routed.cuh) on the host simulation: against the exact result in fp64, for every mix of the two formats."""
import os
import shutil

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")
from flliper.srt.expfmt.kernel_impl import gguf_routed as gr

H, I, CPU = 1024, 256, torch.device("cpu")
MIXES = [(19, 19), (19, 16), (16, 16)]


@pytest.fixture(scope="module", autouse=True)
def lib(tmp_path_factory):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"] = str(tmp_path_factory.mktemp("lib"))
    yield gr.load("sim")
    del os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"]


def apart(got, want):
    return float((got.double() - want).norm() / want.norm())


def test_it_builds(lib):
    assert lib is not None


@pytest.mark.parametrize("t", [19, 16])
def test_the_reference_unpacks_like_gguf_py(t):
    b = gr.made(t, 1, 64, 1024, 0.02, torch.Generator().manual_seed(t))[0]
    assert np.allclose(gr.unpack(b, t).numpy(), gguf.dequantize(b.numpy(), gguf.GGMLQuantizationType(t)), rtol=1e-6, atol=0)


@pytest.mark.parametrize("t1,t2", MIXES)
def test_the_card_check(t1, t2):
    """What a card is asked at the start: right within the 8 bits of the activations, although place 0 holds no numbers; with two experts exchanged it would be refused."""
    far, wrong = gr.probe(CPU, t1, t2, H, I)
    assert far < 3e-2 < 0.3 < wrong


@pytest.mark.parametrize("t1,t2,kind", [(19, 19, torch.bfloat16), (19, 16, torch.float16), (16, 16, torch.float32), (16, 19, torch.bfloat16)])
def test_a_round(t1, t2, kind):
    """Five rows, an expert that four of them ask for, a row without any expert here, a zero weight, a place behind the last, an addend and a scale."""
    g = torch.Generator().manual_seed(3)
    gu, down = gr.made(t1, 5, 2 * I, H, 0.03 if t1 == 19 else 0.004, g), gr.made(t2, 5, H, I, 0.02 if t2 == 19 else 0.006, g)
    x = torch.randn((5, H), generator=g).to(kind)
    ids = torch.tensor([[4, 1, -1], [1, 2, 3], [-1, 9, -1], [3, 1, 0], [1, 4, 2]], dtype=torch.int32)
    w, add = torch.rand((5, 3), generator=g), torch.randn((5, H), generator=g)
    w[3, 0] = 0.0
    for limit in (0.0, 10.0):
        want = gr.exact(x.float(), gu, down, t1, t2, ids, w, limit)
        got = gr.run(x, gu, down, t1, t2, ids, w, limit)
        assert apart(got, want) < 3e-2 and not got[2].any()
        into = torch.full((5, H), 7.0)
        assert gr.run(x, gu, down, t1, t2, ids, w, limit, scale=2.0, add=add, out=into) is into and apart(into, 2 * want + add) < 3e-2


def test_the_limit_is_asked():
    g = torch.Generator().manual_seed(4)
    gu, down, x = gr.made(19, 1, 2 * I, H, 0.1, g), gr.made(16, 1, H, I, 0.006, g), torch.randn((1, H), generator=g)
    ids, w = torch.zeros((1, 1), dtype=torch.int32), torch.ones((1, 1))
    with_it, without = (gr.exact(x, gu, down, 19, 16, ids, w, v) for v in (10.0, 0.0))
    assert apart(without, with_it) > 0.3
    assert apart(gr.run(x, gu, down, 19, 16, ids, w, 10.0), with_it) < 3e-2 and apart(gr.run(x, gu, down, 19, 16, ids, w, 0.0), without) < 3e-2


def test_a_round_is_the_same_however_many_groups_the_grid_has(monkeypatch):
    g = torch.Generator().manual_seed(6)
    gu, down, x = gr.made(16, 6, 2 * I, H, 0.004, g), gr.made(19, 6, H, I, 0.02, g), torch.randn((2, H), generator=g)
    ids, w = torch.tensor([[0, 1, 2, 3], [4, 5, 0, 1]], dtype=torch.int32), torch.rand((2, 4), generator=g)
    some = []
    for n in (1, 2, 8):
        monkeypatch.setattr(gr, "GROUPS", n)
        some.append(gr.run(x, gu, down, 16, 19, ids, w, 10.0))
    assert torch.equal(some[0], some[1]) and torch.equal(some[0], some[2])


def test_the_card_check_asks_for_every_width():
    """An expert of seven rows and one of five: 3 + 3 + 1 and 3 + 2 (or 2 + 2 + 2 + 1, 2 + 2 + 1) of the first matrix, 4 + 2 + 1 and 4 + 1 of the second."""
    x, _gu, _down, ids, _w, want = gr.case(19, 19, H, I, 10.0)
    assert gr.CASE_ROWS[0] == 8 and x.shape[0] == want.shape[0] == gr.CASE_ROWS[-1] and gr.CASE_ROWS[1] > gr.ROWS
    asked = [int((ids[:8] == e).sum()) for e in range(4)]
    assert asked == [0, 7, 5, 2] and (ids[:8] == -1).any()


@pytest.fixture
def loading():
    """What the start's questions meet: the loader has the model's own type set for all of torch."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def test_the_made_up_experts_are_the_same_while_a_model_is_loaded(loading):
    gr._CASES.clear()
    here = gr.case(19, 16, H, I, 10.0)
    gr._CASES.clear()
    torch.set_default_dtype(torch.float32)
    there = gr.case(19, 16, H, I, 10.0)
    assert all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(here, there)) and here[4].dtype == torch.float32
    gr._CASES.clear()


def test_recorded_rounds_share_one_area_and_other_calls_do_not(monkeypatch):
    g = torch.Generator().manual_seed(2)
    gu, down, x = gr.made(19, 2, 2 * I, H, 0.03, g), gr.made(19, 2, H, I, 0.02, g), torch.randn((2, H), generator=g)
    ids, w = torch.tensor([[0, 1], [1, -1]], dtype=torch.int32), torch.ones((2, 2))
    area = torch.full((gr.area_bytes(),), 9, dtype=torch.uint8)
    monkeypatch.setattr(gr, "_WORK", {CPU: area})
    monkeypatch.setattr(gr, "_OWNER", {})
    eager = gr.run(x, gu, down, 19, 19, ids, w, 10.0)
    assert (area == 9).all()
    monkeypatch.setattr(gr, "_capturing", lambda: True)
    assert torch.equal(gr.run(x, gu, down, 19, 19, ids, w, 10.0), eager) and not (area == 9).all()
    area.fill_(9)
    monkeypatch.setattr(gr, "_stream", lambda _d: 77)            # recorded on another stream than the first: memory of its own
    assert torch.equal(gr.run(x, gu, down, 19, 19, ids, w, 10.0), eager) and (area == 9).all()
    monkeypatch.setattr(gr, "_stream", lambda _d: 0)
    monkeypatch.setattr(gr, "_WORK", {CPU: area[:100]})          # too small a one is not written beyond its end
    assert torch.equal(gr.run(x, gu, down, 19, 19, ids, w, 10.0), eager)


def test_a_short_piece_is_rounds_one_behind_the_other(monkeypatch):
    """More rows than a round has, on this kernel: every row as in a round of its own; the longest such piece is a switch, and none is taken while the start asks the products behind it."""
    g = torch.Generator().manual_seed(4)
    gu, down, x = gr.made(19, 3, 2 * I, H, 0.03, g), gr.made(16, 3, H, I, 0.02, g), torch.randn((71, H), generator=g)
    ids, w = torch.randint(-1, 3, (71, 6), dtype=torch.int32, generator=g), torch.rand((71, 6), generator=g)
    sizes, run = [], gr.run
    monkeypatch.setattr(gr, "run", lambda x, *a, **k: (sizes.append(int(x.shape[0])), run(x, *a, **k))[1])
    got = gr.rounds(x, gu, down, 19, 16, ids, w, 10.0)
    assert sizes == [32, 32, 7]
    want = gr.exact(x, gu, down, 19, 16, ids, w, 10.0)
    assert float((got.double() - want).norm() / want.norm()) < 3e-2
    alone = torch.cat([run(x[i:i + 1], gu, down, 19, 16, ids[i:i + 1], w[i:i + 1], 10.0) for i in range(71)])
    assert float((got - alone).norm() / alone.norm()) < 1e-6
    into = torch.full_like(got, float("nan"))
    assert gr.rounds(x, gu, down, 19, 16, ids, w, 10.0, out=into) is into and torch.equal(into, got)
    assert gr.most_rows() == 384
    monkeypatch.setenv(gr.ENV_ROWS, "0")
    assert gr.most_rows() == gr.ROWS
    monkeypatch.setenv(gr.ENV_ROWS, "1000")
    assert gr.most_rows() == 1000
    monkeypatch.setattr(gr, "_ASIDE", True)
    assert gr.most_rows() == gr.ROWS


def test_the_work_area_is_booked_as_the_kernel_has_it(lib):
    for rows, k in ((1, 6), (3, 6), (8, 6), (32, 8)):
        assert gr.work_bytes(rows, k) == lib.formhp_gguf_routed_work(rows, k, gr.HIDDEN, gr.INTER)
    assert gr.work_bytes(8, 6) < 3 << 20
    widest = max(gr.work_bytes(t, k) for k in range(1, 13) for t in range(1, gr.ROWS + 1) if t * k <= gr.LANES)
    assert widest + 256 <= gr.area_bytes() < 11 << 20


def test_it_serves_only_where_it_was_shown_right(monkeypatch):
    class Card(torch.Tensor):
        is_cuda = True

    assert not gr.takes(torch.zeros((1, gr.HIDDEN), dtype=torch.bfloat16), torch.zeros((1, 2 * gr.INTER, 1000), dtype=torch.uint8), torch.zeros((1, gr.HIDDEN, 450), dtype=torch.uint8), 19, 19, 19,
                        torch.zeros((1, 6), dtype=torch.int32))
    monkeypatch.setenv(gr.ENV, "0")
    assert not gr.on() and not gr.prepare(CPU, 19, 19)


def test_a_start_ends_where_a_prompt_would_be_wrong(monkeypatch):
    """The check behind which nothing stands: the exact call passes and is asked once; one that forgets the limit, or loses a row, ends the start by name."""
    asked = []

    def call(x, gu, down, ids, w, limit=10.0):
        asked.append(int(x.shape[0]))
        return gr.exact(x, gu, down, 19, 16, ids, w, limit).float()

    monkeypatch.setattr(gr, "_SAID", set())
    for _ in range(2):
        gr.check_prompt(call, CPU, 19, 16, 10.0, H, I)
    assert asked == [40, 40, 40, 40, 130, 130]           # right, and with two experts exchanged; the second time not at all
    monkeypatch.setattr(gr, "_SAID", set())
    with pytest.raises(RuntimeError, match="types 19 / 16 are wrong on cpu in a call of 40 rows"):
        gr.check_prompt(lambda *a: call(*a, limit=0.0), CPU, 19, 16, 10.0, H, I)
    with pytest.raises(RuntimeError, match="wrong"):
        gr.check_prompt(lambda *a: call(*a) * float("nan"), CPU, 19, 16, 10.0, H, I)
    gr.check_prompt(lambda *a: 1 / 0, CPU, 12, 12, 10.0, H, I)   # a type it does not know is not asked
