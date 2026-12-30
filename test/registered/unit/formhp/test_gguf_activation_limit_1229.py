"""An expert whose activation has a limit (DeepSeek-V4.1: ``down(silu(min(gate x, 10)) * clip(up x, -10, 10))``) through the GGUF tier call: the torch chain, the fused launch (Triton's interpreter) and the a16 reference
against fp64, with products well beyond the limit; a model without one is computed as before."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")
import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")
from flliper.srt.expfmt import entry, registry
from flliper.srt.expfmt.formats import gguf as fmt  # noqa: F401 -- registers its kernels
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga, gguf_fuse as gf

H, I, S, T, K, BLOCK = 512, 256, 4, 5, 3, {19: 50, 16: 66}


def rows(t, n, cols, scale, r):
    b = r.integers(0, 256, (S, n, cols // 256, BLOCK[t]), dtype=np.uint8)
    b[..., :2] = (r.uniform(0.5, 1.5, b.shape[:3]) * scale).astype(np.float16)[..., None].view(np.uint8).reshape(*b.shape[:3], 2)
    return b.reshape(S, n, -1)


def plain(b, t):
    return gguf.dequantize(b, gguf.GGMLQuantizationType(t)).astype(np.float64)


def product(x, w, t, n, top_k, tokens, rt, strided=False):
    lanes = rt.ids.reshape(-1)
    x = x if x.shape[0] == lanes.numel() else x.repeat_interleave(rt.ids.shape[1], 0)
    return torch.stack([x[j].double() @ torch.from_numpy(plain(w[int(e)].numpy(), t)).T for j, e in enumerate(lanes)]).float()


@pytest.fixture
def case():
    r = np.random.default_rng(5)
    gu, dn = rows(19, 2 * I, H, 0.35, r), rows(16, H, I, 0.02, r)
    x, w = torch.from_numpy(r.standard_normal((T, H))).float(), torch.from_numpy(r.dirichlet(np.ones(K), T)).float()
    ids = torch.from_numpy(r.integers(0, S, (T, K))).int()
    ids[1, 1] = -1
    return ga.GgufArenaBlock(w2=torch.from_numpy(dn), t1=19, t3=19, t2=16, w13=torch.from_numpy(gu)), x, ids, w


def exact(case, limit):
    b, x, ids, w = case
    out, x, far = np.zeros((T, H)), x.double().numpy(), 0
    for t in range(T):
        for k in range(K):
            if (e := int(ids[t, k])) >= 0:
                g, u = plain(b.w13[e, :I].numpy(), 19) @ x[t], plain(b.w13[e, I:].numpy(), 19) @ x[t]
                far += int((g > 10).sum() + (abs(u) > 10).sum())
                if limit:
                    g, u = np.minimum(g, limit), np.clip(u, -limit, limit)
                out[t] += float(w[t, k]) * (plain(b.w2[e].numpy(), 16) @ (g / (1 + np.exp(-g)) * u))
    assert far > T * K * I // 10                                 # else the limit would not be asked
    return out


def kind(monkeypatch, limit):
    monkeypatch.setattr(entry, "current_kind", lambda: registry.ExpertKind(clamp=limit) if limit else registry.ExpertKind())


def apart(got, want):
    return float(np.linalg.norm(got.double().numpy() - want) / np.linalg.norm(want))


@pytest.mark.parametrize("way", ["torch chain", "fused", "a16"])
@pytest.mark.parametrize("limit", [0.0, 10.0])
def test_the_limit(case, way, limit, monkeypatch):
    b, x, ids, w = case
    kind(monkeypatch, limit)
    monkeypatch.setattr(ga, "_mul_mat_id", product)
    if way == "a16":
        monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", "a16")
        monkeypatch.setattr(ga, "_dequant_f32", lambda q, t, n, c: torch.from_numpy(plain(q.contiguous().numpy(), t)).float())
    monkeypatch.setattr(gf, "fuse_active", lambda _d: way == "fused")
    if way == "fused" and not gf._INTERP:
        pytest.skip("Triton was imported without its interpreter")
    got = ga.masked_moe(x, b, ids, w, out_fp32=True)
    assert apart(got, exact(case, limit)) < 1e-4
    assert apart(got, exact(case, 0.0 if limit else 10.0)) > 0.1  # the other form is another result: the bound above means something


@pytest.mark.parametrize("way", ["torch chain", "fused"])
@pytest.mark.parametrize("mmq", ["1", "0"])
def test_a_lane_without_an_expert_reads_nothing_of_place_0(case, way, mmq, monkeypatch):
    """The product's stand-in computes every lane, as mmvq does: a dead one on place 0, whose scales are no numbers here."""
    b, x, _ids, w = case
    if way == "fused" and not gf._INTERP:
        pytest.skip("Triton was imported without its interpreter")
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_DECODE_MMQ", mmq)
    kind(monkeypatch, 10.0)
    monkeypatch.setattr(ga, "_mul_mat_id", product)
    monkeypatch.setattr(gf, "fuse_active", lambda _d: way == "fused")
    ids = torch.tensor([[1, -1, 2], [-1, -1, 3], [2, 3, -1], [-1, 1, -1], [-1, -1, -1]], dtype=torch.int32)
    sound = ga.masked_moe(x, b, ids, w, out_fp32=True)
    b.w13[0], b.w2[0] = 255, 255
    assert np.isnan(plain(b.w2[0].numpy(), 16)).any()
    got = ga.masked_moe(x, b, ids, w, out_fp32=True)
    assert torch.equal(got, sound) and not got[4].any() and got[:4].abs().sum(1).all()


def test_an_argument_nobody_knows_is_refused(case):
    b, x, ids, w = case
    with pytest.raises(TypeError, match="limit"):
        ga.masked_moe(x, b, ids, w, limit=10.0)


def test_a_nan_stays_one(monkeypatch):
    if not gf._INTERP:
        pytest.skip("Triton was imported without its interpreter")
    gu = torch.tensor([[float("nan"), 50.0, -50.0, 1.0, 2.0, float("nan"), 30.0, -30.0]])
    h = gf.swiglu(gu, 4, None, 10.0)[0]
    assert torch.isnan(h[:2]).all() and h[2].abs() < 1e-18 and abs(float(h[3]) + 10 * 0.7310586) < 1e-5


def test_the_entries_say_so():
    named = {k.name: k.limit for stage in ("gpu_arena", "zc") for k in registry.kernels_for(stage, fmt.DESCRIPTOR) if not k.refuses}
    assert ga.LIMIT and named.get("llama-cuda-gguf-moe", True) and named.get("gguf-zc-mapped-mmq", True)
