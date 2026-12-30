"""nemochonk-1220 (v100 g1b / g1c, main): the routing kernel and the
selftests ON THE CARD (skipped without CUDA).

The boot of 21.12. (K3 candidate 66b2173a82, boot_..._66b2173a82_experten1m_1221_000635.D.log) stopped in glue_selftest on "the
routing kernel chose other experts than torch.topk". Cause (g1c): the loader calls the selftest inside ``set_default_torch_dtype(model
dtype)`` -- bf16 on the host --, g1 drew its rows without a dtype, torch.sigmoid rounded the REFERENCE's keys to bf16. Here:
  * the reproduction: g1's comparison on g1's rows under the bf16 default trips; under float32 it does not (the card's torch.topk takes the
    lower index at exact ties, as the kernel: route_diag);
  * the kernel exactly its rule on its own keys, torch's float32 sigmoid within the bound, set differences only at tied 10th keys -- under
    the default dtypes float32 / bfloat16 / float16, all bias modes, the selftest's rows and 64 random rows;
  * glue_selftest passes under each default dtype, with the release's routers when ML5_ROUTER_FIXTURE names the .npz
    (karte/v100/mxfp8-bench/fixtures/ml5_routers.npz);
  * the MXFP8 selftest gives the same numbers under each default dtype;
  * MUTANTS: the higher index among equal keys, and the check's torch chain in the rows' dtype (g1 / g1b) -- both caught on the card.
"""
import importlib.util
import os
import tempfile

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")

DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _default(dt):
    from flliper.srt.model_loader.utils import set_default_torch_dtype

    return set_default_torch_dtype(dt)


def _g1_rows(g):
    """g1's selftest rows, drawn as g1 drew them: no dtype -- the default's."""
    lg = torch.randn(32, 512, generator=g) * 2.0
    lg[0, 5] = lg[0, 9] = lg[0, 300] = lg[0].max() + 1.0
    lg[1, :] = 0.25
    return lg


def _rows(g):
    lg = _g1_rows(g)
    lg[2, 100] = lg[2, 400] = lg[2, 7] = lg[2].topk(10).values[-1].item()
    return lg.cuda()


def _mutant(name, pairs):
    from flliper.kernels.ops.moe import ml5_route as R

    src = open(R.__file__).read()
    for a, b in pairs:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    path = tempfile.mkdtemp() + f"/{name}.py"
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub_model():
    """The release's routers (layers.*.gate / router_biases / shortcut_moe_pre_norm) as LatentShortcutMoE stand-ins: what
    glue_selftest(model=) reads of them (gate, shortcut_norm, router_biases, bias_space, top_k, scale, router_logits)."""
    path = os.environ.get("ML5_ROUTER_FIXTURE", "")
    if not path or not os.path.exists(path):
        return None
    import numpy as np
    from torch import nn

    from flliper.srt.models.mistral_large_5 import LatentShortcutMoE

    z = np.load(path)

    def bf(a):
        return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16).cuda()

    root = nn.Module()
    root.layers = nn.ModuleDict()
    for i in sorted({int(k.split(".")[0]) for k in z.files}):
        m = LatentShortcutMoE.__new__(LatentShortcutMoE)
        nn.Module.__init__(m)
        m.gate = nn.Parameter(bf(z[f"{i}.gate"]), requires_grad=False)
        m.shortcut_norm = nn.Parameter(bf(z[f"{i}.norm"]), requires_grad=False)
        m.router_biases = nn.Parameter(torch.from_numpy(np.ascontiguousarray(z[f"{i}.bias"])).cuda(), requires_grad=False)
        m.bias_space, m.top_k, m.scale, m.num_experts = "score", 10, 3.16, int(m.gate.shape[0])
        root.layers[str(i)] = m
    return root


def test_the_boot_stop_reproduced_under_the_loaders_default_dtype():
    from flliper.kernels.ops.moe.ml5_route import route_topk

    trips = {}
    for dt in (torch.float32, torch.bfloat16):
        with _default(dt):
            lg = _g1_rows(torch.Generator().manual_seed(1220)).cuda()
            bias = torch.zeros(512).cuda()
            ids, _ = route_topk(lg.float(), bias.float(), False, 10, 3.16)
            keys_g1 = torch.sigmoid(lg) + bias                     # g1's route_reference: in the rows' dtype
            ids_g1 = keys_g1.topk(10, dim=-1).indices
            bad = [r for r in range(32) if sorted(ids[r].tolist()) != sorted(ids_g1[r].tolist())]
            trips[str(dt)] = bad
            print(f"default {dt}: rows {lg.dtype}, reference keys {keys_g1.dtype}; g1's set check trips on {len(bad)} rows {bad}")
            for r in bad[:2]:
                print(f"  row {r}: kernel {sorted(ids[r].tolist())} torch {sorted(ids_g1[r].tolist())}; reference keys at places 9-12 "
                      f"{keys_g1[r].float().sort(descending=True).values[8:12].tolist()}")
    assert trips["torch.float32"] == [], trips
    assert trips["torch.bfloat16"], trips


@pytest.mark.parametrize("dt", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("bias_kind", ["zero", "score", "logit", "none"])
def test_the_rule_on_the_card(bias_kind, dt):
    from flliper.kernels.ops.moe.ml5_route import route_check

    with _default(dt):
        g = torch.Generator().manual_seed(7)
        for lg in (_rows(torch.Generator().manual_seed(1220)), (torch.randn(64, 512, generator=g) * 2.0).cuda()):
            bias = {"zero": torch.zeros(512), "score": torch.randn(512, generator=g) * 0.05,
                    "logit": torch.randn(512, generator=g) * 0.05, "none": None}[bias_kind]
            bias = None if bias is None else bias.cuda()
            chk = route_check(lg, bias, bias_kind == "logit", 10, 3.16)
            assert not chk["rule_rows"], chk["describe"](chk["rule_rows"][0])
            assert chk["sigmoid_ulp_max"] <= chk["sigmoid_ulps_max"], chk["sigmoid_ulp_max"]
            assert not chk["unexplained_rows"], chk["describe"](chk["unexplained_rows"][0])
            print(dt, bias_kind, "rows", tuple(lg.shape), "torch rows at tied keys", chk["explained_rows"], "weights ulp", chk["weights_ulp"],
                  "sigmoid ulp max", chk["sigmoid_ulp_max"], "bits differ", chk["sigmoid_bits_differ"], "of", chk["values"])


@pytest.mark.parametrize("dt", DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_the_selftest_passes_on_the_card_under_the_loaders_default_dtype(dt):
    from flliper.srt.models.mistral_large_5 import glue_selftest

    model = _stub_model()
    with _default(dt):
        line = glue_selftest(torch.device("cuda"), model=model)
    print(dt, "ML5-GLUE SELFTEST OK", line)
    assert "route rule=exact" in line
    if model is not None:
        assert "routers rule=exact over" in line and "changed" in line, line


def test_the_mxfp8_selftest_measures_the_same_under_every_default_dtype():
    """The same rows, the same numbers (rows 256: torch's
    scaled_mm; the decode rows' b12x path reads the same activations)."""
    from flliper.srt.models import ml5_mxfp8 as X

    w = (torch.randn(256, 3072, generator=torch.Generator().manual_seed(7), dtype=torch.float32) * 0.02).to(torch.bfloat16).cuda()
    codes, sb = X.pack_mxfp8(w)
    v = X.MxView(codes, X.swizzle_128x4(sb), "own", "probe")
    res = {}
    for dt in DTYPES:
        with _default(dt):
            res[str(dt)] = X.selftest([v], rows=(256,), n_rows=256)
    print("MXFP8 selftest", res)
    assert len({repr(r) for r in res.values()}) == 1, res


def test_mutant_higher_index_among_equal_keys_is_caught_on_the_card():
    mod = _mutant("ml5_route_mutant_index", [("idx = tl.min(tl.where(keys == mx, offs, BLOCK_E), axis=0)",
                                              "idx = tl.max(tl.where(keys == mx, offs, -1), axis=0)")])
    chk = mod.route_check(_rows(torch.Generator().manual_seed(1220)), torch.zeros(512, device="cuda"), False, 10, 3.16)
    assert chk["rule_rows"], "the mutant took the higher index among equal keys and the rule check did not see it"


def test_mutant_check_in_the_rows_dtype_is_caught_on_the_card():
    """The check's torch chain in the rows' dtype (as g1 / g1b): under the loader's bf16 default the named stop fires."""
    from flliper.srt.models.mistral_large_5 import _route_raise

    mod = _mutant("ml5_route_mutant_rowsdtype",
                  [("    lf = logits.float()\n    bf = None if bias is None else bias.float()\n", "    lf = logits\n    bf = bias\n"),
                   ("    logits = logits.float()\n    bias = None if bias is None else bias.float()\n", "")])
    with _default(torch.bfloat16):
        lg = _rows(torch.Generator().manual_seed(1220))
        chk = mod.route_check(lg, torch.zeros(512).cuda(), False, 10, 3.16)
    with pytest.raises(RuntimeError, match="ML5-GLUE SELFTEST"):
        _route_raise(chk, "mutant")
