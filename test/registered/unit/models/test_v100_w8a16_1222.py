"""nemochonk-1222 (v100 W8A16;
no 8-bit activation in any weight GEMM, the MTP's
included -- default ON, W8A8 only as a named switch, a boot selftest against BF16 x the dequantised weight, test + mutant).

Pinned:
  * the switches: FLLIPER_ML5_MXFP8_ACT / _MTP_ACT default "bf16" (the MTP follows the first unless set), a view takes its part's mode,
    the parts line names both; mx_linear_relu2 (the fused E4M3 quantisation) refuses BF16 activations;
  * the kernels (Triton's interpreter): w8a16 at 1 .. 64 rows (BM 16 / 32 / 64) and as 64-row blocks above, within one BF16 ulp of the
    float64 product of the BF16 rows and the dequantised weight; unpack_bf16 IS the dequantised weight (rows from any 128 offset);
  * the ways of w16_product -- kernel, unpack (one chunk), unpack in row chunks, 64-row blocks (no scratch / held / forced) -- all the
    W8A16 product within the tolerance contract, mx_linear's default included;
  * the scratch: ONE rule (w16_scratch_bytes) for the planner's booked item (formhp_construct.ml5_w16_scratch_item over the meta
    declaration of the real geometry) and the card's make (the bound views): the same bytes; 0 when every part is E4M3;
  * the boot selftest against the BF16 reference passes, and a MUTANT that rounds the activations to E4M3 again is caught.
"""
import json
import os
import subprocess
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.models import ml5_mxfp8 as X  # noqa: E402

ACT_ENVS = ("FLLIPER_ML5_MXFP8_ACT", "FLLIPER_ML5_MXFP8_MTP_ACT", "FLLIPER_ML5_W8A16_SCRATCH_MIB", "FLLIPER_ML5_MX_DECODE_ROWS")


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "1")
    for p in X.PARTS:
        monkeypatch.delenv(f"FLLIPER_ML5_MXFP8_{p.upper()}", raising=False)
    for v in ACT_ENVS:
        monkeypatch.delenv(v, raising=False)
    X.reset_activation_cache()
    X.w16_scratch_drop_for_tests()
    yield monkeypatch
    X.w16_scratch_drop_for_tests()


def _view(n, k, seed=0, act=None):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.02 * 2.0 ** ((torch.arange(k) // 32) % 5).float()).to(torch.bfloat16)
    v = X.MxView(torch.empty(n, k, dtype=torch.uint8), torch.empty(X.swizzled_bytes(n, k), dtype=torch.uint8), "own", f"t{n}x{k}", act=act)
    v.fill(w)
    return v


def _rel(y, ref):
    y, ref = y.float(), ref.float()
    return float(((y - ref).norm() / ref.norm().clamp_min(1e-30)).item())


# ------------------------------------------------------------------------------------------------------------------------- switches
def test_the_default_is_bf16_everywhere_and_the_mtp_follows_unless_set(env):
    assert X.act_mode("qat") == "bf16" and X.act_mode("mtp") == "bf16" and X.act_mode("head") == "bf16"
    assert X.parts_line() == "parts head=on gdp=on qat=on mtp=on act=bf16 mtp_act=bf16"
    assert X.any_act("bf16") and not X.any_act("e4m3")
    env.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")
    assert X.act_mode("gdp") == "e4m3" and X.act_mode("mtp") == "e4m3"           # the one switch takes the MTP along
    env.setenv("FLLIPER_ML5_MXFP8_MTP_ACT", "bf16")
    assert X.act_mode("gdp") == "e4m3" and X.act_mode("mtp") == "bf16"
    assert X.parts_line().endswith("act=e4m3 mtp_act=bf16")
    env.setenv("FLLIPER_ML5_MXFP8_ACT", "fp8")
    with pytest.raises(ValueError):
        X.act_mode("qat")


def test_a_view_takes_its_mode_and_the_fused_e4m3_quantisation_refuses_bf16(env):
    v = _view(128, 128)
    assert v.act == "bf16"
    with pytest.raises(ValueError, match="W8A8 path only"):
        X.mx_linear_relu2(torch.zeros(2, 128, dtype=torch.bfloat16), v, 10.0, False)
    env.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")
    assert _view(128, 128).act == "e4m3" and _view(128, 128, act="bf16").act == "bf16"
    with pytest.raises(ValueError):
        X.MxView(v.codes, v.sw, "own", "bad", act="int8")


def test_off_the_card_the_product_is_the_reference_of_its_mode(env):
    """CPU, no interpreter: bf16 -> linear_ref16 (no activation rounding), e4m3 -> linear_ref (Basalt's E4M3 activations); the two
    differ by the activations' rounding (~2.5e-2), far above the selftest's limit."""
    v16 = _view(256, 256, seed=2)
    x = (torch.randn(8, 256, generator=torch.Generator().manual_seed(5)) * 0.5).to(torch.bfloat16)
    y16 = X.mx_linear(x, v16)
    assert torch.equal(y16, X.linear_ref16(x, v16))
    v8 = X.MxView(v16.codes, v16.sw, "own", "e4m3", act="e4m3")
    y8 = X.mx_linear(x, v8)
    assert torch.equal(y8, X.linear_ref(x, v8))
    d = _rel(y8, y16)
    assert 5e-3 < d < 8e-2, d


def test_relu2_linear_takes_the_bf16_activation_and_the_w8a16_product(env):
    from flliper.srt.models import mistral_large_5 as M

    v = _view(128, 256, seed=3)
    w2 = torch.nn.Parameter(v.codes, requires_grad=False)
    w2.mx = v
    h = (torch.randn(4, 256, generator=torch.Generator().manual_seed(6)) * 3.0).to(torch.bfloat16)
    y = M._relu2_linear(h, w2, 10.0, False)
    want = X.linear_ref16(M.clamped_relu2(h, 10.0, False), v)
    assert torch.equal(y, want)


# -------------------------------------------------------------------------------------------------------------------------- scratch
def test_scratch_rule_and_chunks(env):
    nb, why = X.w16_scratch_bytes([(12288, 3072), (3072, 12288), (4608, 3072)])
    assert nb == 72 << 20 and "cap 72" in why
    nb2, _ = X.w16_scratch_bytes([(1024, 512)])
    assert nb2 == 1 << 20                                                    # whole MiB
    env.setenv("FLLIPER_ML5_W8A16_SCRATCH_MIB", "16")
    assert X.w16_scratch_bytes([(12288, 3072)])[0] == 16 << 20
    env.setenv("FLLIPER_ML5_W8A16_SCRATCH_MIB", "0")
    assert X.w16_scratch_bytes([(12288, 3072)])[0] == 0
    env.delenv("FLLIPER_ML5_W8A16_SCRATCH_MIB")
    env.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")
    assert X.w16_scratch_bytes([(12288, 3072)])[0] == 0
    for n, fit in ((262144, 12288), (18432, 12288), (384, 128), (1000, 256), (128, 128)):
        ch = X._w16_chunks(n, fit)
        assert ch[0][0] == 0 and ch[-1][1] == n and all(a[1] == b[0] for a, b in zip(ch, ch[1:])), (n, fit, ch)
        assert all(r1 - r0 <= fit and (r1 - r0) % 128 == 0 for r0, r1 in ch[:-1]) and ch[-1][1] - ch[-1][0] <= fit, (n, fit, ch)
    assert X._w16_chunks(18432, 12288) == [(0, 9216), (9216, 18432)]


def test_the_planner_books_what_the_card_makes(env):
    """The real geometry (nc_ref_nano_params.json = NemoChonk's layer plan): the planner's item over the meta declaration and the card's
    rule over the declared projections give the same MiB -- 72 (the dense FFN's 12288 x 3072, the cap)."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params

    here = os.path.dirname(os.path.abspath(__file__))
    item, mib, why = fc.ml5_w16_scratch_item(_params_dir(here))
    assert item == X.W16_SCRATCH_ITEM and mib == 72, (item, mib, why)
    with open(os.path.join(here, "nc_ref_nano_params.json")) as fh:
        cfg = mistral_large_5_config_from_params(json.load(fh))
    text, _ = fc._ml5_mx_targets(cfg)
    card = X.w16_scratch_bytes([rk for n, rk in text.items() if n.rsplit(".", 1)[-1] != "lm_head"])[0]
    assert card == mib << 20
    env.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")
    assert fc.ml5_w16_scratch_item(_params_dir(here))[1] == 0


_PDIR = {}


def _params_dir(here):
    """A directory with the real geometry's params.json (the planner reads <dir>/params.json)."""
    if "d" not in _PDIR:
        import tempfile

        d = tempfile.mkdtemp(prefix="w8a16-params-")
        with open(os.path.join(here, "nc_ref_nano_params.json")) as fh, open(os.path.join(d, "params.json"), "w") as out:
            out.write(fh.read())
        _PDIR["d"] = d
    return _PDIR["d"]


def test_host_items_name_no_flashinfer_workspace_without_a_w8a8_part(env):
    from flliper.srt import formhp_construct as fc

    items, why = fc.ml5_host_runtime_items({})
    assert fc.ML5_MX_GEMM_WS_ITEM not in items and fc.ML5_MX_BLAS_WS_ITEM in items and "W8A16" in why, (items, why)
    env.setenv("FLLIPER_ML5_MXFP8_MTP_ACT", "e4m3")
    items, _ = fc.ml5_host_runtime_items({})
    assert fc.ML5_MX_GEMM_WS_ITEM in items


def test_bind_gives_each_part_its_mode(env):
    """The MTP head's projections follow FLLIPER_ML5_MXFP8_MTP_ACT, the text model's FLLIPER_ML5_MXFP8_ACT (mx_bind reads the part)."""
    import nc_ref as R

    from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params
    from flliper.srt.models import mistral_large_5 as M

    p = R.small_params(dim=128)
    p.update({"head_dim": 128, "n_heads": 1, "vocab_size": 256})
    p["dsa"] = {"topk": 8, "n_heads": 1, "head_dim": 128, "norm_eps": 1e-6}
    p["gdp"] = dict(p["gdp"], n_qk_heads=1, n_v_heads=1, qk_head_dim=128, v_head_dim=128)
    p["moe"] = dict(p["moe"], num_experts=4, num_experts_per_tok=2, expert_hidden_dim=128, expert_latent_dim=32)
    cfg = mistral_large_5_config_from_params(p)
    env.setenv("FLLIPER_ML5_MXFP8_MTP_ACT", "e4m3")
    model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    head = M.MistralLarge5MTPHead(cfg, torch.float32)
    assert M.mx_bind(model) > 0 and M.mx_bind(head) > 0
    tv = [q.mx for q in model.parameters() if getattr(q, "mx", None) is not None]
    hv = [q.mx for q in head.parameters() if getattr(q, "mx", None) is not None]
    assert tv and hv and {v.act for v in tv} == {"bf16"} and {v.act for v in hv} == {"e4m3"}


# ------------------------------------------------------------------------------------------------------------- the interpreter runs
CODE = r'''
import importlib.util, os, sys, tempfile, torch
mode = sys.argv[1]
from flliper.srt.models import ml5_mxfp8 as X
from flliper.kernels.ops.gemm import ml5_w8a16 as W
if mode == "mutant":
    src = open(X.__file__).read()
    a = "    x2 = x2.contiguous()\n    m = int(x2.shape[0])\n"
    assert src.count(a) == 1, "the mutant's anchor moved"
    path = tempfile.mkdtemp() + "/ml5_mxfp8_mutant.py"
    open(path, "w").write(src.replace(a, "    x2 = dequant_mxfp8(*act_quant_ref(x2), torch.float32).to(torch.bfloat16).contiguous()\n"
                                         "    m = int(x2.shape[0])\n"))
    spec = importlib.util.spec_from_file_location("ml5_mxfp8_mutant", path)
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)

def view(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.02 * 2.0 ** ((torch.arange(k) // 32) % 5).float()).to(torch.bfloat16)
    v = X.MxView(torch.empty(n, k, dtype=torch.uint8), torch.empty(X.swizzled_bytes(n, k), dtype=torch.uint8), "own", f"t{n}x{k}")
    v.fill(w)
    return v

def ulps(y, exact):
    e = torch.floor(torch.log2(exact.abs().clamp_min(2.0 ** -126)))
    return float(((y.double() - exact).abs() / 2.0 ** (e - 7)).max())

def rel(y, ref):
    y, ref = y.float(), ref.float()
    return float(((y - ref).norm() / ref.norm()).item())

torch.manual_seed(22)
if mode == "kernel":
    for (n, k) in ((128, 256), (256, 384)):
        v = view(n, k)
        wd = v.dequant(torch.float64)
        for m in (1, 4, 16, 17, 33, 64, 130):
            x = (torch.randn(m, k) * 0.5).to(torch.bfloat16)
            assert W.w8a16_fits(x, v.codes, any_rows=m > W.ROWS_MAX) and (m > W.ROWS_MAX) != W.w8a16_fits(x, v.codes)
            u = ulps(W.w8a16(x, v.codes, v.sw), x.double() @ wd.t())
            assert u <= 1.0 + 1e-6, f"[{m} x {k}] x [{n} x {k}]: {u:.2f} BF16 ulps from the float64 product"
            print("KERNEL", n, k, m)
        buf = torch.empty(n * k, dtype=torch.bfloat16)
        assert torch.equal(W.unpack_bf16(v.codes, v.sw, buf, 0, n).double(), wd), "unpack: not the dequantised weight"
        if n > 128:
            assert torch.equal(W.unpack_bf16(v.codes, v.sw, buf, 128, n).double(), wd[128:]), "unpack [128, n): not its rows"
        print("UNPACK", n, k)
    print("W8A16-KERNEL OK")
elif mode == "ways":
    v = view(384, 256, 1)
    x = (torch.randn(80, 256) * 0.5).to(torch.bfloat16)
    ref = X.linear_ref16(x, v)
    def check(y, what, lim=2e-3):
        r = rel(y, ref[:int(y.shape[0])])
        assert r < lim, f"{what}: rel_rms {r:.2e}"
        print("WAY", what, f"{r:.1e}")
    check(X.w16_product(x, v), "blocks (no scratch)")
    X.w16_scratch_make("cpu", 384 * 256 * 2)
    check(X.w16_product(x, v), "unpack")
    check(X.w16_product(x, v, how="unpack"), "unpack (asked)")
    buf, why = X.w16_scratch_acquire("cpu")
    check(X.w16_product(x, v), "blocks (held)")
    X.w16_scratch_release("cpu")
    X.w16_scratch_drop_for_tests()
    X.w16_scratch_make("cpu", 128 * 256 * 2 + 64)
    check(X.w16_product(x, v), "unpack in 3 chunks")
    check(X.w16_product(x[:4], v), "kernel")
    check(X.w16_product(x, v, how="blocks"), "blocks (forced)")
    check(X.mx_linear(x.reshape(8, 10, 256), v).reshape(80, -1), "mx_linear (default bf16)")
    print("W8A16-WAYS OK")
elif mode in ("gemv", "gemv-mutant"):
    # the split-K GEMV (FLLIPER_ML5_W8A16_DECODE_KERNEL=gemv): unsplit, split 2 and 4, 1 .. 64 rows, the arrival counters back at 0
    def ulps(y, ref):
        e = torch.floor(torch.log2(ref.abs().clamp_min(2.0 ** -126)))
        return float(((y.double() - ref).abs() / 2.0 ** (e - 7)).max())
    W.sk_drop_for_tests()
    for (n, k) in ((128, 256), (384, 512)):
        v = view(n, k, 3)
        wd = v.dequant(torch.float64)
        if mode == "gemv-mutant":                                # the scale bytes of the neighbouring rows
            v = X.MxView(v.codes, v.sw.view(-1, 32, 16).roll(1, 1).reshape(-1), "own", "mutant")
        for cfg in ((16, 128, 1, 4, 2), (16, 128, 2, 4, 2), (32, 128, 4, 4, 2)):
            os.environ["FLLIPER_ML5_W8A16_GEMV_CFG"] = ",".join(str(c) for c in cfg)
            W.sk_make("cpu", [(n, k)])
            for m in (1, 4, 17, 64):
                x = (torch.randn(m, k, generator=torch.Generator().manual_seed(m)) * 0.5).to(torch.bfloat16)
                assert W.gemv_fits(x, v.codes)
                ref = x.double() @ wd.t()
                y = W.gemv(x, v.codes, v.sw)
                rel = float((y.double() - ref).norm() / ref.norm())
                assert rel < 1.9e-3, f"gemv {cfg} [{m} x {k}] x [{n} x {k}]: rel_rms {rel:.2e}"
            for key, (ws, cnt) in W._SK["cpu"]["keys"].items():
                assert int(cnt.abs().sum()) == 0, f"arrival counters of {key} not back at 0"
    print("W8A16-GEMV OK")
else:
    v = view(384, 256, 2)
    X.w16_scratch_make("cpu", 384 * 256 * 2)
    res = X.selftest([v], n_rows=384)
    print("SELFTEST", X.selftest_text(res))
    ways = sorted({r[4] for r in res})
    assert ways == ["blocks", "tile", "unpack"], ways        # off the card the register-streaming kernel hands over to the tile kernel
    os.environ["FLLIPER_ML5_W8A16_DECODE_KERNEL"] = "gemv"
    W.sk_drop_for_tests()
    W.sk_make("cpu", [(384, 256)])
    ways = sorted({r[4] for r in X.selftest([v], n_rows=384)})
    assert ways == ["blocks", "gemv", "unpack"], ways
    print("W8A16-SELFTEST OK")
'''


def _run(mode):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    for v in ACT_ENVS + ("FLLIPER_ML5_W8A16_CFG", "FLLIPER_ML5_W8A16_DECODE", "FLLIPER_ML5_W8A16_GEMV_CFG", "FLLIPER_ML5_W8A16_DECODE_KERNEL"):
        env.pop(v, None)
    r = subprocess.run([sys.executable, "-c", CODE, mode], env=env, capture_output=True, text=True, timeout=1500)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def test_kernel_and_unpack_are_the_bf16_product_of_the_dequantised_weight():
    rc, out = _run("kernel")
    lines = out.splitlines()
    assert (rc == 0 and "W8A16-KERNEL OK" in out and sum(ln.startswith("KERNEL ") for ln in lines) == 14
            and sum(ln.startswith("UNPACK ") for ln in lines) == 2), out[-3000:]


def test_every_way_of_the_product_is_the_w8a16_product():
    rc, out = _run("ways")
    assert rc == 0 and "W8A16-WAYS OK" in out and sum(ln.startswith("WAY ") for ln in out.splitlines()) == 8, out[-3000:]


def test_the_selftest_passes_on_bf16_activations():
    rc, out = _run("selftest")
    assert rc == 0 and "W8A16-SELFTEST OK" in out, out[-3000:]


def test_the_split_k_gemv_is_the_w8a16_product_and_its_mutant_is_caught():
    rc, out = _run("gemv")
    assert rc == 0 and "W8A16-GEMV OK" in out, out[-3000:]
    rc, out = _run("gemv-mutant")
    assert rc != 0 and "rel_rms" in out, out[-3000:]


def test_mutant_e4m3_activations_fail_the_selftest():
    rc, out = _run("mutant")
    assert rc != 0 and "ML5-MXFP8 SELFTEST" in out and "the BF16 rows x the dequantised weight" in out, out[-3000:]
