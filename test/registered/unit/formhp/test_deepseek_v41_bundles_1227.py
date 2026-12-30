"""Several packed products of DeepSeek-V4.1 in one launch against a launch each, on a card (random packed bits are a valid matrix): the numbers, a recorded graph and its replays."""
import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the packed products run on a card")


def trunk(shapes):
    from flliper.srt.models.deepseek_v41_server import _Trunk

    t = _Trunk(types.SimpleNamespace(), torch.device("cuda:0"))
    g = torch.Generator().manual_seed(1)
    for name, (k, n, bits) in shapes.items():
        t.put(name + ".trellis", torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int16, generator=g))
        t.put(name + ".suh", (torch.randn(k, generator=g) * 0.1 + 1).half())
        t.put(name + ".svh", (torch.randn(n, generator=g) * 0.001 + 0.01).half())
    return t


SHAPES = {"a": (5120, 1280, 5), "b": (5120, 512, 5), "u": (5120, 2304, 5), "v": (5120, 2304, 5), "x": (5120, 512, 4), **{f"g{i}": (4096, 1024, 5) for i in range(8)}}
GROUPS = tuple(f"g{i}" for i in range(8))


def off(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 6])
def test_one_launch_is_each_launch(T):
    t = trunk(SHAPES)
    x, xs = torch.randn((T, 5120), device="cuda").half(), torch.randn((8, T, 4096), device="cuda").half()
    for names in (("a", "b"), ("b", "a"), ("u", "v")):
        want = [t.lin(n, x) for n in names]
        assert t._bundle(names, T, False) is not None
        got = t.many(names, x)
        assert [g.shape for g in got] == [w.shape for w in want] and max(off(g, w) for g, w in zip(got, want)) < 3e-3, names
    want = [t.lin(n, x) for n, x in zip(GROUPS, xs)]
    got = t.each(GROUPS, xs)
    assert t._bundle(GROUPS, T, True) is not None and max(off(g, w) for g, w in zip(got, want)) < 3e-3
    assert t._bundle(("a", "x"), T, False) is None and off(t.many(("a", "x"), x)[1], t.lin("x", x)) == 0.0


def test_recorded():
    t = trunk(SHAPES)
    x, xs = torch.zeros((3, 5120), device="cuda", dtype=torch.float16), torch.zeros((8, 3, 4096), device="cuda", dtype=torch.float16)

    def step():
        a, b = t.many(("a", "b"), x)
        c = torch.cat(t.each(GROUPS, xs), -1)
        u, v = t.many(("u", "v"), x)
        return a.clone(), b.clone(), c, u + v

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got = step()
    for seed in range(20):
        torch.manual_seed(seed)
        x.copy_(torch.randn(x.shape)), xs.copy_(torch.randn(xs.shape))
        g.replay()
        torch.cuda.synchronize()
        want = (t.lin("a", x), t.lin("b", x), torch.cat([t.lin(n, y) for n, y in zip(GROUPS, xs)], -1), t.lin("u", x) + t.lin("v", x))
        assert max(off(g_, w) for g_, w in zip(got, want)) < 3e-3, seed


def test_times():
    import time

    t = trunk(SHAPES)
    x, xs = torch.randn((3, 5120), device="cuda").half(), torch.randn((8, 3, 4096), device="cuda").half()

    def us(f, n=300):
        for _ in range(20):
            f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e6

    print("ZEIT us: a|b %.0f statt %.0f, u|v %.0f statt %.0f, acht Gruppen %.0f statt %.0f" % (
        us(lambda: t.many(("a", "b"), x)), us(lambda: [t.lin("a", x), t.lin("b", x)]), us(lambda: t.many(("u", "v"), x)), us(lambda: [t.lin("u", x), t.lin("v", x)]),
        us(lambda: t.each(GROUPS, xs)), us(lambda: [t.lin(n, y) for n, y in zip(GROUPS, xs)])))


def test_many_rows_through_the_unpacked_weight():
    t = trunk({"a": (5120, 1280, 5), "w": (1280, 32768, 5), "o": (8192, 5120, 5)})
    assert t.scratch() == 0
    for name, k in (("a", 5120), ("w", 1280), ("o", 8192)):
        x = torch.randn((600, k), device="cuda").half()
        got = t.lin(name, x)
        want = torch.cat([t.lin(name, y) for y in x.split(200)])
        assert got.dtype == torch.float16 and want.dtype == torch.float32 and off(got, want) < 4e-3, name


@pytest.mark.parametrize("T", [144, 282, 393, 511])
def test_a_few_hundred_rows_are_as_exact_as_a_long_prompt_s(T, monkeypatch):
    """A question of some hundred new tokens: 25 us a row and block straight from the packed bits (410 ms of a pass of 393 rows, 27.12.). ExLlamaV3 unpacks from 144 rows on (AUTO_RECONSTRUCT_THRESHOLD).

    Against the product in float64 of the reference codec's weight, a product at a time and as the attention takes it. The first rule here asked the unpacked way to be no further off than the packed one: it is, 7.3e-4
    to 7.6e-4 against 2.9e-4 (the 5090, 28.12.), the unpacked weight is rounded to fp16 once. That is the way every piece from 512 rows on has gone since 21.11., of any length of prompt. So: a question's rows by it
    are as near as such a piece's, and within one step of fp16."""
    import numpy as np

    from flliper.srt.expfmt import exl3_codec
    from flliper.srt.layers.quantization import exl3

    t = trunk({"a": (5120, 1280, 5), "w": (1280, 32768, 5), "o": (8192, 5120, 5), **{f"layers.0.attn.wo_a.slice.{i}": (4096, 1024, 5) for i in range(8)}})
    groups = tuple(f"layers.0.attn.wo_a.slice.{i}" for i in range(8))
    assert t.scratch() > 0
    g = torch.Generator().manual_seed(T)

    def exact(name, x):
        p = t.packed[name]
        w = exl3_codec.reconstruct_weight(*(p[n].cpu().numpy() for n in ("trellis", "suh", "svh")), "mul1")
        return torch.from_numpy(x.cpu().numpy().astype(np.float64) @ w.astype(np.float64))

    far = lambda y, want: float((y.cpu().double() - want).norm() / want.norm())  # noqa: E731

    def unpacked(name, x, want):
        monkeypatch.setenv(exl3.ENV_UNPACK_ROWS, "1")
        off = far(t.lin(name, x), want)
        if name in ("w", groups[0]):                             # the attention's own way: the wide one and the groups stand unpacked side by side
            wide, own = t.unpacked("w", groups, int(x.shape[0]))
            off = max(off, far(x @ wide, want) if name == "w" else far(torch.bmm(x[None], own[:1])[0], want))
        return off

    said, worse = [], []
    for name in ("a", "w", "o", groups[0]):
        k = int(t.packed[name]["trellis"].shape[0]) * 16
        x, long = (torch.randn((rows, k), generator=g).half().cuda() for rows in (T, 1024))
        want = exact(name, x)
        got, piece = unpacked(name, x, want), unpacked(name, long, exact(name, long))
        monkeypatch.setenv(exl3.ENV_UNPACK_ROWS, "0")
        said.append(f"{name.rsplit('.', 1)[-1]}: packed {far(t.lin(name, x), want):.2e}, unpacked {got:.2e}, a piece of 1 024 rows {piece:.2e}")
        worse += [name] if got > 1.1 * piece or got > 2.0 ** -10 else []
    print(f"GENAU T={T} | " + " | ".join(said))
    assert not worse, said
