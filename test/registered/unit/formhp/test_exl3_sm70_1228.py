"""EXL3 on a Tesla V100 (expfmt/kernel_impl/exl3_sm70.py): ExLlamaV3's kernels for unpacking and hyper-connections as they stand, over a host simulation of the card's threads, against the format's numpy codec and
torch; the experts of a window through ``exl3_recon.add_experts`` with it; many rows times packed matrices (exl3_dense.py). What is compiled for the card."""
import ctypes
import os
import re
import subprocess
import types

import numpy as np
import pytest
import torch

from flliper.srt.expfmt import exl3_codec as codec
from flliper.srt.expfmt.kernel_impl import exl3_cuda, exl3_recon
from flliper.srt.expfmt.kernel_impl import exl3_sm70 as X
from flliper.srt.expfmt.kernel_impl.exl3_dense import PackedDense, shape_of
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K

NVCC = os.environ.get("FLLIPER_V100_NVCC", "/usr/local/cuda-12.8/bin/nvcc")


@pytest.fixture(scope="module")
def ext():
    return X.Ext(ctypes.CDLL(X.build_sim()))


def packed(k, n, bits, g, size=0.3):
    return torch.randint(-32768, 32768, (k // 16, n // 16, int(16 * bits)), dtype=torch.int16, generator=g), *(torch.where(torch.rand(m, generator=g) < 0.5, -size, size).half() for m in (k, n))


def plain(tr, su, sv):
    k, n, _b = shape_of(tr)
    w = torch.from_numpy(np.asarray(codec.reconstruct_weight(tr.numpy(), su.numpy(), sv.numpy(), "mul1"), dtype=np.float32))
    return w if tuple(w.shape) == (k, n) and k != n else w.reshape(k, n) if tuple(w.shape) == (k, n) else w.T


def off(got, want):
    return float((got.float() - want).norm() / want.norm())


@pytest.mark.parametrize("bits", [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8])
def test_a_matrix_unpacked_is_the_codec_s(ext, bits):
    g = torch.Generator().manual_seed(int(10 * bits))
    a, b = packed(128, 256, bits, g), packed(128, 256, bits, g)
    want, both, right = [plain(*a), plain(*b)], torch.empty((2, 128, 256), dtype=torch.float16), torch.empty((128, 128), dtype=torch.float16)
    ext.reconstruct_had_batch(both, *(torch.tensor([int(x.data_ptr()), int(y.data_ptr())]) for x, y in zip(a, b)), float(bits), False, True)
    ext.reconstruct_had_slice(right, a[0], a[1], a[2][128:], float(bits), False, True, 128)
    assert off(both[0], want[0]) < 2e-3 and off(both[1], want[1]) < 2e-3 and off(right, want[0][:, 128:]) < 2e-3
    assert off(both[0], want[1]) > 1.0


def test_what_it_does_not_unpack(ext):
    tr, su, sv = packed(128, 128, 3, torch.Generator().manual_seed(1))
    w = torch.empty((128, 128), dtype=torch.float16)
    for bad in (dict(bits=2.0), dict(mcg=True, mul1=False), dict(bits=2.75), dict(w=w.float()), dict(sv=sv[:64])):
        a = dict(w=w, tr=tr, su=su, sv=sv, bits=3.0, mcg=False, mul1=True)
        a.update(bad)
        with pytest.raises((ValueError, RuntimeError)):
            ext.reconstruct_had_slice(a["w"], a["tr"], a["su"], a["sv"], a["bits"], a["mcg"], a["mul1"], 0)


@pytest.mark.parametrize("rows", [5, 40])
def test_hyper_connections_are_torch_s(ext, rows):
    """Few rows and many go through two kernels; the first sublayer reads the first stream alone."""
    g, H, W = torch.Generator().manual_seed(rows), 4, 1024
    c = type("C", (), dict(hc=H, eps=1e-6, hc_eps=1e-6, hc_iters=20))()
    text = D.V41Text.__new__(D.V41Text)
    text.cfg = c
    h, pre = torch.randn((rows, H, W), generator=g), torch.rand((rows, H), generator=g)
    fn, scale, base = torch.randn((24, H * W), generator=g) * 0.02, torch.tensor([0.7, 1.3, 0.9]), torch.randn(24, generator=g)
    y = h.flatten(1)
    m = (y @ fn.T) * torch.rsqrt(y.square().mean(-1, keepdim=True) + c.eps)
    want_pre, want_post, want_comb = text.balance(m, scale, base)
    x, own, post, comb = K.Hyper(ext).mix(h, pre, fn, scale, base, c)
    assert off(x, (pre[..., None] * h).sum(1)) < 1e-6 and off(own, want_pre) < 1e-5 and off(post, want_post) < 1e-5 and off(comb, want_comb) < 1e-4
    u = torch.randn((rows, W), generator=g)
    want = D.V41Text.spread(u, h.clone(), post, comb)
    for new in (u, u.half()):
        got = h.clone()
        K.Hyper(ext).write(got, new, post, comb)
        assert off(got, want) < 1e-3


def test_the_router_s_pick_is_torch_s(ext):
    g = torch.Generator().manual_seed(2)
    s, bias = torch.randn((37, 384), generator=g) * 4, torch.randn(384, generator=g) * 0.3
    s[3, 7] = s[3, 200] = 9.0                                 # (a tie goes to the lower number)
    bias[7] = bias[200] = 0.0
    p = torch.nn.functional.softplus(s).sqrt()
    ids = (p + bias).sort(dim=-1, descending=True, stable=True).indices[:, :6]
    w = p.gather(1, ids)
    got, weights = ext.route(s, bias, 6, 1.5)
    assert torch.equal(got, ids) and got.dtype == torch.int64 and torch.allclose(weights, w / (w.sum(-1, keepdim=True) + 1e-20) * 1.5, rtol=1e-5)


def test_the_router_and_scores_that_are_no_numbers(ext):
    """Experts there are, each once, and no number for a weight: as ``torch.topk`` picks (no number counts as the largest), so the wrong row goes on and is found, and nothing is read or written beside a table."""
    g = torch.Generator().manual_seed(3)
    s, bias = torch.randn((6, 384), generator=g), torch.randn(384, generator=g) * 0.3
    good, _w = ext.route(s, bias, 6, 1.5)
    s[1], s[2, 37], s[4, :380] = torch.nan, torch.nan, torch.nan
    ids, w = ext.route(s, bias, 6, 1.5)
    assert ids[1].tolist() == ids[4].tolist() == list(range(6)) and ids[2].tolist() == [37] + good[2][good[2] != 37].tolist()[:5]
    assert bool(torch.isnan(w[[1, 2, 4]]).all()) and torch.equal(ids[[0, 3, 5]], good[[0, 3, 5]]) and bool(torch.isfinite(w[[0, 3, 5]]).all())


@pytest.mark.parametrize("gated", [True, False])
def test_experts_together_through_it(ext, monkeypatch, gated):
    """``exl3_recon.add_experts`` as it stands, against every expert by itself in fp32."""
    monkeypatch.setattr(exl3_recon, "_BUF", {})
    monkeypatch.setenv(exl3_recon.ENV_ROWS, "64")
    g, H, I, S, T, limit = torch.Generator().manual_seed(4), 256, 128, 5, 50, 10.0
    parts = [[packed(*shape, bits, g, 0.6) for shape, bits in (((H, I), 2.5), ((H, I), 2.5), ((I, H), 3.0))] for _ in range(S)]
    tabs = [torch.tensor([int(parts[e][m][p].data_ptr()) for e in range(S)]) for m in range(3) for p in range(3)]
    x, sel, w = torch.randn((T, H), generator=g).half(), torch.stack([torch.randperm(S + 1, generator=g)[:3] for _ in range(T)]), torch.rand((T, 3), generator=g).half()
    sel = torch.where(sel == S, -1, sel)
    counts = [int(((sel == e) & (w != 0)).sum()) for e in range(S)]
    out, want = torch.ones((T, H)), torch.ones((T, H))
    exl3_recon.add_experts(ext, x, sel, w, S, I, tabs, 2.5, 3.0, gated, limit, counts, out)
    for t in range(T):
        for j in range(3):
            e = int(sel[t, j])
            if e >= 0:
                gate, up, down = (plain(*q) for q in parts[e])
                u = x[t].float() @ up
                a = torch.nn.functional.silu((x[t].float() @ gate).clamp_max(limit)) * u.clamp(-limit, limit) if gated else (limit * torch.tanh(u.relu() / limit)).square()
                want[t] += w[t, j].float() * (a @ down)
    assert off(out - 1.0, want - 1.0) < 5e-3


def test_rows_times_packed_matrices(ext):
    """The two places: a matrix alone, and a set beside a wide one."""
    g, d = torch.Generator().manual_seed(6), PackedDense("cpu", ext)
    shapes = {"a": (128, 256, 5), "wide": (128, 512, 5), "s.0": (256, 128, 5), "s.1": (256, 128, 5)}
    have = {n: packed(*s, g) for n, s in shapes.items()}
    for n, p in have.items():
        for part, t in zip(("trellis", "suh", "svh"), p):
            assert d.put(f"{n}.{part}", t)
    assert not d.put("norm.weight", torch.ones(3)) and d.open(("s.0", "s.1")) == 2 * (128 * 512 + 2 * 256 * 128) and d.bytes() == sum(t.numel() * 2 for p in have.values() for t in p)
    x = torch.randn((20, 128), generator=g)
    assert off(d.lin("a", x), x.half().float() @ plain(*have["a"])) < 2e-3
    wide, many = d.unpacked("wide", ("s.0", "s.1"), 20)
    y = d.product(x.half(), wide)
    assert off(y, x.half().float() @ plain(*have["wide"])) < 2e-3
    z = torch.randn((2, 20, 256), generator=g).half()
    assert off(d.product(z, many), torch.stack([z[i].float() @ plain(*have[f"s.{i}"]) for i in range(2)])) < 2e-3
    out = torch.empty((20, 256))
    assert d.rows("a", x, out) is out and off(out, x.half().float() @ plain(*have["a"])) < 2e-3


def test_a_v100_gets_it_and_no_other_card(monkeypatch):
    monkeypatch.setattr(exl3_cuda, "_EXT", None), monkeypatch.setattr(X, "ext", lambda: "the V100's"), monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 0))
    assert exl3_cuda.ext() == "the V100's"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 6))
    assert not X.serves()


def test_a_card_that_answers_wrong_is_refused(ext, monkeypatch):
    """The probe a card goes through at its first call, here over the simulation: right as it is, refused with an unpacking that is off."""
    monkeypatch.setattr(ext, "PROBED", ((2.5, 5.0), (5, 40), (128, 256)))                        # (a card takes 256 x 512 and two rates more; a simulated block takes seconds)
    ext.probe(torch.device("cpu"))
    assert max(ext.off.values()) < 5e-3 and set(ext.off) == {"2.5 bits", "5.0 bits", "products", "router", "activation", "rows", "streams read", "streams written"}
    monkeypatch.setattr(ext, "PROBED", ((2.5,), (5,), (128, 256)))
    for name, at in (("reconstruct_had_slice", 0), ("exl3_moe_rows", 4), ("hc_mix_carry", 10), ("hc_apply", 0)):      # (the tensor each writes)
        good = getattr(ext, name)
        with monkeypatch.context() as m, pytest.raises(X.FormatStageRefused, match="WRONG on cpu"):
            m.setattr(ext, name, lambda *a, good=good, at=at: (good(*a), a[at].mul_(1.02)))
            ext.probe(torch.device("cpu"))


@pytest.mark.parametrize("default", ["bfloat16", "another device"])
def test_the_probe_while_a_model_is_being_loaded(ext, monkeypatch, default):
    """torch's default type is the model's own then, bfloat16; a kernel that is right was refused for made-up tensors of that type."""
    monkeypatch.setattr(ext, "PROBED", ((2.5,), (5,), (128, 256)))
    torch.set_default_dtype(torch.bfloat16) if default == "bfloat16" else torch.set_default_device("meta")
    try:
        with torch.inference_mode(default == "bfloat16"):
            ext.probe(torch.device("cpu"))
    finally:
        torch.set_default_dtype(torch.float32), torch.set_default_device(None)
    assert max(ext.off.values()) < 5e-3


def test_no_number_in_any_answer_is_a_wrong_answer(ext, monkeypatch):
    """One value that is none, in whichever tensor a launch of the probe writes: the card is refused. (``max(0.0, nan)`` is 0.0: a distance that is no number was lost among the others.)"""
    monkeypatch.setattr(ext, "PROBED", ((2.5,), (5,), (128, 256)))
    writes = {"reconstruct_had_slice": (0,), "reconstruct_had_batch": (0,), "hgemm_ragged": (2,), "silu_mul": (2,), "clamped_relu2_mul": (2,), "exl3_moe_rows": (4,), "hc_mix_carry": (8, 9, 10, 12), "hc_apply": (0,),
              "route": ("weights",)}                                             # (a launch: the tensors it writes, by their place among its arguments)
    kept, cpu = {}, torch.device("cpu")

    def once(name, good):
        def run(*a):
            out = good(*a)
            kept[name] = [a[i].clone() for i in writes[name] if i != "weights"], out
            return out
        return run

    def again(name, bad):
        """What the launch wrote the first time (a simulated one takes seconds), with one value of tensor ``bad`` that is none."""
        def run(*a):
            tensors, out = kept[name]
            if name == "route":
                out = out[0], out[1].clone()
                if bad is not None:
                    out[1][-1, -1] = torch.nan
            for i, t in zip(writes[name], tensors):
                a[i].copy_(t)
                if i == bad:
                    a[i].view(-1)[-1] = torch.nan
            return out
        return run

    with monkeypatch.context() as m:
        for name in writes:
            m.setattr(ext, name, once(name, getattr(ext, name)))
        ext.probe(cpu)
    assert set(kept) == set(writes)
    for spoiled, places in ((None, (None,)), *writes.items()):
        for at in places:
            with monkeypatch.context() as m:
                for name in writes:
                    m.setattr(ext, name, again(name, at if name == spoiled else None))
                if spoiled is None:
                    ext.probe(cpu)                                                  # (what is played back is right)
                    continue
                with pytest.raises(X.FormatStageRefused, match="WRONG on cpu.* inf"):
                    ext.probe(cpu)


def test_a_refused_card_is_refused_at_every_call(ext, monkeypatch):
    """Not at the first alone: a card whose probe failed computes nothing here. No room on the card says nothing about its kernels, the next call probes again."""
    import contextlib

    class Card(torch.Tensor):
        is_cuda, device = True, torch.device("cuda", 0)

    mine, asked, says = X.Ext(ext.lib), [], [torch.OutOfMemoryError("no room"), X.FormatStageRefused("WRONG on cuda:0: products inf"), None]
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext()), monkeypatch.setattr(torch.cuda, "current_stream", lambda d: types.SimpleNamespace(cuda_stream=None))

    def probe(dev):
        asked.append(dev)
        if says[0] is not None:
            raise says[0]
        mine._go("abi_of_a_test", like)                                         # (its own launches come through, or it would wait for itself)

    like, ran = torch.zeros(1).as_subclass(Card), []
    monkeypatch.setattr(mine, "probe", probe), monkeypatch.setattr(mine, "lib", types.SimpleNamespace(formhp_exl3_sm70_abi_of_a_test=lambda *a: ran.append(1) or 0))
    with pytest.raises(torch.OutOfMemoryError):
        mine._go("abi_of_a_test", like)
    says.pop(0)
    for _ in range(3):
        with pytest.raises(X.FormatStageRefused, match="products inf"):
            mine._go("abi_of_a_test", like)
    assert len(asked) == 2 and not ran
    says.pop(0)
    mine._sound.clear()
    mine._go("abi_of_a_test", like), mine._go("abi_of_a_test", like)
    assert len(asked) == 3 and len(ran) == 3


def test_the_router_s_rows_outlive_a_card_s_first_call(ext, monkeypatch):
    """What had to be copied into one piece is held until the launch: a first call probes the card in between, with tensors of its own."""
    s, bias, alive = torch.randn((384, 6)).T, torch.randn(768)[::2], []
    import weakref

    at = X._at
    monkeypatch.setattr(X, "_at", lambda t: alive.append(weakref.ref(t)) or at(t))
    monkeypatch.setattr(ext, "_go", lambda name, like, *a: alive.append([r() is not None for r in alive]))
    ext.route(s, bias, 6, 1.5)
    assert alive[-1] == [True] * 4


@pytest.mark.skipif(not os.path.exists(NVCC), reason="needs the V100's compiler, no card")
def test_it_is_built_for_the_v100(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(tmp_path)), monkeypatch.setenv("FLLIPER_V100_NVCC", NVCC)
    so = X.build()
    lib = ctypes.CDLL(so)
    assert lib.formhp_exl3_sm70_abi() == X.ABI and X.build() == so
    said = subprocess.run([NVCC, "-std=c++17", "-O2", "-gencode", "arch=compute_70,code=sm_70", "-Wno-deprecated-gpu-targets", "-Xptxas", "-v", "-shared", "-Xcompiler", "-fPIC", os.path.join(X.CSRC, X.SRC), "-o",
                           str(tmp_path / "v.so")], capture_output=True, text=True, timeout=200)
    text = said.stderr + said.stdout
    spilled, smem = [int(v) for v in re.findall(r"(\d+) bytes spill", text)], [int(v) for v in re.findall(r"(\d+) bytes smem", text)]
    assert text.count("Compiling entry function") == 22 + 1 + 2 + 1 + 5 and not any(spilled) and max(smem) <= 48 * 1024, text[-1500:]
