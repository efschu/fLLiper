"""The two products of a prompt's attention that went through torch, the queries' (wq_b) and the output groups' (wo_a), through ExLlamaV3's launch as every other unpacked weight. On a card: times and distance
from fp64, before and now, with wo_b of today as the measure."""
import types

import pytest
import torch

from flliper.srt.models import deepseek_v41_server as S

CARDS = [i for i in range(torch.cuda.device_count()) if torch.cuda.get_device_capability(i)[0] >= 8] if torch.cuda.is_available() else []


class Card(torch.Tensor):
    """A tensor in RAM that says it lies on a card."""

    is_cuda = True


@pytest.fixture
def ext(monkeypatch):
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    calls = []

    def launch(name):
        def fn(a, b, c):
            assert a.is_contiguous() and c.is_contiguous() and c.dtype == torch.float16 and c.shape == (*a.shape[:-1], b.shape[-1])
            calls.append(name)
            c.copy_((a.float() @ b.float()).half())
        return fn

    e = types.SimpleNamespace(hgemm_recon=launch("one"), hgemm_batched=launch("groups"), calls=calls)
    monkeypatch.setattr(exl3_cuda, "ext", lambda: e)
    return e


def rows(*shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).half().as_subclass(Card)


def test_which_way_a_product_goes(ext, monkeypatch):
    t = types.SimpleNamespace()
    run = lambda x, w: S._Trunk.product(t, x, w)  # noqa: E731
    x, w, xs, ws = rows(5, 8), rows(8, 6, seed=1), rows(3, 5, 8, seed=2), rows(3, 8, 6, seed=3)
    for a, b, name in ((x, w, "one"), (xs, ws, "groups"), (rows(9, 8)[2:7], w, "one")):
        ext.calls.clear()
        got = run(a, b)
        assert ext.calls == [name] and got.dtype == torch.float16 and torch.allclose(got.float(), (a.float() @ b.float()).as_subclass(torch.Tensor), atol=1e-2)
    ext.calls.clear()
    monkeypatch.setenv(S.ENV_PRODUCTS, "0")
    assert torch.equal(run(x, w), x @ w) and torch.equal(run(xs, ws), torch.bmm(xs, ws)) and not ext.calls
    monkeypatch.delenv(S.ENV_PRODUCTS)
    run(x.as_subclass(torch.Tensor), w)                                       # (rows in RAM)
    run(x.float(), w.float())                                                 # (another type)
    del ext.hgemm_batched
    run(xs, ws)                                                               # (a module without the launch)
    assert not ext.calls


def test_the_prompt_asks_for_both(monkeypatch):
    """``V41Text._attended`` sends the queries' and the groups' products through ``product``, whichever kernel computes the attention."""
    import test_deepseek_v41_prompt_1227 as Q
    import test_deepseek_v41_step_1227 as T

    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_kernels as K

    monkeypatch.setattr(T, "HD", 64)
    m, emb = T.model()
    ids = torch.randint(0, T.VOCAB, (60,), generator=torch.Generator().manual_seed(6))
    monkeypatch.setattr(D.V41Text, "hyper", lambda self, h: None)
    monkeypatch.setattr(K, "on", lambda t: False)
    want = m.rows(ids, D.V41State.new(m.cfg), emb[ids])
    asked = []

    def product(x, w):
        asked.append((tuple(x.shape), tuple(w.shape)))
        return x @ w

    m.unpacked, m.product = lambda wide, groups, n: (m.get(wide), torch.stack([m.get(g) for g in groups])), product
    monkeypatch.setattr(D, "small", lambda x: False), monkeypatch.setattr(D, "_on_card", lambda x: True), monkeypatch.setattr(torch, "float16", torch.float32)
    monkeypatch.setattr(K, "attend", lambda q, turn, rd, near, first, sink, scale, window, groups, *own, block: Q.reference(q, turn, rd, near, first, sink, scale, window, groups, *own)[1])
    got = m.rows(ids, D.V41State.new(m.cfg), emb[ids])
    assert len(asked) == 2 * m.cfg.layers and {len(x) for x, _w in asked} == {2, 3}
    far = ((want - got).norm(dim=-1) / want.norm(dim=-1)).sort().values
    assert float(far[len(far) // 2]) < 1e-4 and float(far[-1]) < 5e-2, far


@pytest.mark.parametrize("stands,slices", [(True, [640, 640, 640, 128]), (False, [2048])])
def test_the_heads_matrix_is_opened_in_the_room_that_stands(monkeypatch, stands, slices):
    """A prompt's own log probabilities: the head is wider than any product of a block. It is multiplied by in as many slices as the scratch of the start has room for, and the scratch stays what it was; without one there is
    one, as large as the slice."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3

    g, k, n, opened = torch.Generator().manual_seed(2), 256, 2048, []
    dense = {"head": torch.randn((k, n), generator=g).half(), "layers.0.attn.wq_b": torch.randn((128, 1280), generator=g).half()}
    packed = {name: {"trellis": torch.zeros((w.shape[0] // 16, w.shape[1] // 16, 80), dtype=torch.int16), "suh": torch.ones(w.shape[0]), "svh": torch.arange(w.shape[1])} for name, w in dense.items()}

    def open_(w, trellis, suh, svh, bits, mcg, mul1, n0):
        name = next(m for m, p in packed.items() if p["trellis"] is trellis)
        assert int(svh[0]) == n0 and n0 % 128 == 0 and w.is_contiguous() and bits == 5.0
        w.copy_(dense[name][:, n0: n0 + w.shape[1]])
        opened.append((name, int(w.shape[1])))

    monkeypatch.setattr(exl3_cuda, "ext", lambda: types.SimpleNamespace(reconstruct_had_slice=open_, hgemm_recon=lambda a, w, y: y.copy_(a.float() @ w.float())))
    monkeypatch.setattr(exl3, "_UNPACK_BUF", {})
    monkeypatch.setenv(exl3.ENV_UNPACK_ROWS, "8")
    t = S._Trunk(None, torch.device("cpu"))
    t.packed = packed
    if stands:
        assert t.scratch() == 2 * 128 * 1280
    before = [b.data_ptr() for b in exl3._UNPACK_BUF.values()]
    x = torch.randn((S.D.FEW_ROWS[0] + 5, k), generator=g).half()
    y = t.lin("head", x)
    assert float((y.float() - x.float() @ dense["head"].float()).norm() / y.float().norm()) < 1e-3 and opened == [("head", v) for v in slices]
    assert not stands or [b.data_ptr() for b in exl3._UNPACK_BUF.values()] == before
    opened.clear()
    y = t.lin("layers.0.attn.wq_b", x[:, :128])                  # a block's product: in one piece, as before
    assert opened == [("layers.0.attn.wq_b", 1280)] and float((y.float() - x[:, :128].float() @ dense["layers.0.attn.wq_b"].float()).norm() / y.float().norm()) < 1e-3


# ---- on the cards ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("card", CARDS or [pytest.param(None, marks=pytest.mark.skip(reason="needs a 5090 or a 3080"))])
def test_card_times_and_distance(card, monkeypatch):
    """ms and distance from fp64 of the two products, through torch and through the launch, for 1 024 rows (what a prompt gives them) and 4 096; beside them wo_b as it is computed today."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    dev = torch.device("cuda", card)
    with torch.cuda.device(card):
        name, g, ext = torch.cuda.get_device_name(card)[-8:], torch.Generator(device=dev).manual_seed(1), exl3_cuda.ext()
        r = lambda *s: torch.randn(s, device=dev, generator=g)  # noqa: E731
        me, far = types.SimpleNamespace(), {}

        def took(f):
            f()
            ms = []
            for _ in range(5):
                a, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda.synchronize(), a.record()
                y = f()
                e.record(), torch.cuda.synchronize()
                ms.append(a.elapsed_time(e))
            return sorted(ms)[2], y

        def off(y, x, w):
            """Of the first 256 rows: the L2 of the difference over the L2 of the fp64 product."""
            want = x[..., :256, :].double() @ w.double()
            return float((y[..., :256, :].double() - want).norm() / want.norm())

        for what, k, n, groups in (("wq_b", 1280, 32768, 0), ("wo_a", 4096, 1024, 8), ("wo_b", 8192, 5120, 0)):
            w = (r(*([groups] if groups else []), k, n) * k ** -0.5).half()
            for T in (1024, 4096):
                x, said = r(*([groups] if groups else []), T, k).half(), []
                if what == "wo_b":
                    y = torch.empty((T, n), dtype=torch.float16, device=dev)
                    ms, _ = took(lambda: ext.hgemm_recon(x, w, y))
                    far[what, T] = off(y, x, w)
                    said.append(f"heute {ms:.2f} ms, Abstand {far[what, T]:.1e}")
                else:
                    for way, env in (("alt (torch)", "0"), ("neu", "1")):
                        monkeypatch.setenv(S.ENV_PRODUCTS, env)
                        ms, y = took(lambda: S._Trunk.product(me, x, w))
                        far[what, T, env] = off(y, x, w)
                        said.append(f"{way} {ms:.2f} ms, Abstand {far[what, T, env]:.1e}")
                flop = 2 * max(1, groups) * T * k * n
                print(f"ZEIT {name}, {what}, {T} Zeilen: " + " | ".join(said) + f" | {flop / 1e9:.0f} GFLOP", flush=True)
                x = y = None
            w = None
            torch.cuda.empty_cache()
        most = 1.2 * max(v for k, v in far.items() if k[0] == "wo_b")
        assert all(v <= most for k, v in far.items() if k[0] != "wo_b" and k[2] == "1"), (most, far)
