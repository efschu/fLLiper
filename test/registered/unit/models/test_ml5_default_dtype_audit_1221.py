"""nemochonk-1221 (v100 g1c).

The loader runs weight loading -- and with it the selftests -- inside ``set_default_torch_dtype(model dtype)`` (loader.py load_model; bf16 on
the host): a bare ``torch.randn(n)`` there is bf16 (the boot stop of 21.12., K3 candidate 66b2173a82). Two guards:
  * the source (ast): no tensor factory without ``dtype=`` in ml5_mxfp8, ml5_route, add_f32, clamped_relu2, formhp_mtp_draft_vocab, and in
    mistral_large_5 beyond three pre-existing forms allowed by name -- an integer ``torch.arange`` (no float literal among its arguments:
    int64 whatever the default), ``torch.empty(0).device`` (the default device, no data), the vision tower's ``torch.as_tensor(grid_thw)``
    (integers);
  * the MXFP8 selftest's rows are the same under every default dtype (its product, compared on the card, in test_ml5_glue_route_gpu_1220).
MUTANTS: an injected dtype-less factory is flagged; the MXFP8 selftest with g1's bare randn draws other rows under the bf16 default.
"""
import ast
import importlib.util
import os
import tempfile

import pytest
import torch

FACTORIES = {"empty", "zeros", "ones", "randn", "rand", "arange", "full", "tensor", "as_tensor", "linspace", "logspace", "eye",
             "empty_strided", "normal", "scalar_tensor"}
WHOLE = ("flliper.srt.models.ml5_mxfp8", "flliper.kernels.ops.moe.ml5_route", "flliper.kernels.ops.elementwise.add_f32",
         "flliper.kernels.ops.activation.clamped_relu2", "flliper.srt.speculative.formhp_mtp_draft_vocab")
MODEL = "flliper.srt.models.mistral_large_5"


def _path(mod: str) -> str:
    spec = importlib.util.find_spec(mod)
    assert spec is not None and spec.origin, mod
    return spec.origin


def violations(src: str, model_forms: bool = False) -> list:
    tree = ast.parse(src)
    parent = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parent[ch] = node
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "torch" and f.attr in FACTORIES):
            continue
        if {k.arg for k in node.keywords} & {"dtype", "out"}:
            continue
        if model_forms:
            if f.attr == "arange" and not any(isinstance(a, ast.Constant) and isinstance(a.value, float) for a in node.args):
                continue
            p = parent.get(node)
            if f.attr == "empty" and isinstance(p, ast.Attribute) and p.attr == "device":
                continue
            if ast.unparse(node) == "torch.as_tensor(grid_thw)":
                continue
        out.append(f"{node.lineno}: {ast.unparse(node)[:110]}")
    return out


@pytest.mark.parametrize("mod", WHOLE + (MODEL,))
def test_no_tensor_is_made_without_a_dtype(mod):
    bad = violations(open(_path(mod)).read(), model_forms=(mod == MODEL))
    assert not bad, f"{mod}: tensor factories without dtype= (the loader's default dtype is the model's): {bad}"


def test_mutant_a_dtypeless_factory_is_flagged():
    src = "import torch\ndef rows(g):\n    return torch.randn(32, 512, generator=g) * 2.0\n"
    assert violations(src) == ["3: torch.randn(32, 512, generator=g)"]
    assert violations("import torch\nx = torch.arange(0.5, 4.0)\n", model_forms=True), "a float arange is the default dtype's"
    assert not violations("import torch\nx = torch.arange(4)\nd = torch.empty(0).device\n", model_forms=True)


def _selftest_rows(X) -> dict:
    """The rows ml5_mxfp8.selftest hands the product, under each default dtype (the products themselves replaced by spies)."""
    w = (torch.randn(128, 128, generator=torch.Generator().manual_seed(3), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    codes, sb = X.pack_mxfp8(w)
    v = X.MxView(codes, X.swizzle_128x4(sb), "own", "probe")
    real = (X.mx_linear, X.linear_ref, X.linear_ref16)          # nemochonk-1222: the W8A16 reference too
    # nemochonk-1222: off the card (no interpreter) the selftest's products are mx_linear / the references only -- an interpreter flag
    # leaked by another module of the run would add the kernels' own ways (w16_product) beside the spies
    interp = os.environ.pop("TRITON_INTERPRET", None)
    try:
        return _selftest_rows_spied(X, v, real)
    finally:
        if interp is not None:
            os.environ["TRITON_INTERPRET"] = interp


def _selftest_rows_spied(X, v, real) -> dict:
    seen = {}
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        rows = []

        def spy(x, mx, bias=None, _rows=rows):
            _rows.append(x.clone())
            return torch.ones(x.shape[0], mx.n, dtype=torch.bfloat16)

        X.mx_linear, X.linear_ref, X.linear_ref16 = spy, spy, spy
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dt)
            X.selftest([v], rows=(4, 16), n_rows=128)
        finally:
            torch.set_default_dtype(old)
            X.mx_linear, X.linear_ref, X.linear_ref16 = real
        seen[str(dt)] = rows
    return seen


def _same(seen: dict) -> bool:
    ref = seen["torch.float32"]
    return all(len(r) == len(ref) and all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(r, ref))
               for r in seen.values())


def test_the_mxfp8_selftest_draws_the_same_rows_under_every_default_dtype():
    from flliper.srt.models import ml5_mxfp8 as X

    assert _same(_selftest_rows(X))


def test_mutant_mxfp8_selftest_with_a_bare_randn_draws_other_rows_under_bf16():
    from flliper.srt.models import ml5_mxfp8 as X

    src = open(X.__file__).read()
    a = "x = torch.randn(m, v.k, generator=g, dtype=torch.float32).to(device=v.codes.device, dtype=torch.bfloat16)"
    assert src.count(a) == 1
    path = tempfile.mkdtemp() + "/ml5_mxfp8_mutant.py"
    open(path, "w").write(src.replace(a, "x = torch.randn(m, v.k, generator=g).to(device=v.codes.device, dtype=torch.bfloat16)"))
    spec = importlib.util.spec_from_file_location("ml5_mxfp8_mutant", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not _same(_selftest_rows(mod)), "the mutant's rows did not change with the default dtype: the guard sees nothing"
