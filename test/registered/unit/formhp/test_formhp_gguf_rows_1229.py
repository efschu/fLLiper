# SPDX-License-Identifier: Apache-2.0
"""The processor's rows of GGUF experts in i-quants (DeepSeek-V4.1 as UD-IQ1_S: IQ1_S and IQ2_XXS): Basalt's, a weight block decoded once for all tokens of a call, against ggml's vec_dot, one token at a time. And the activations' int8
form, which every piece of an expert makes for itself, against ggml's scalar loop."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest
import torch

from flliper.srt.expfmt.kernel_impl import gguf_cpu as G
from flliper.srt.layers.moe import formhp_cpu_tier as CT
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

TYPES = {16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 29: "iq1_m"}
SEVERAL, ONE = G.ARITH_LLAMA, G.ARITH_GGML
#: sha256 of the files in the released version
SUMS = {"iq1_avx2_rows.inc": "0a5dbb0401e9aeef", "iq_avx2_rows.inc": "e6bea88b3fbf012a", "compiler.hpp": "3f26968932d08bab", "quantize_q8_K_avx2.inc": "f61d5f4ea40e93dd"}


@pytest.fixture(params=[0, 1], ids=["no pdep", "pdep"])
def pdep(request):
    G.lib().fgguf_pdep(request.param)
    yield request.param
    G.lib().fgguf_pdep(-1)


def close(a, b):
    """The same integer sums in the same order of floats: what is left is less than a rounding."""
    return float((a - b).abs().max()) <= 1e-6 * float(b.abs().max())


@pytest.mark.parametrize("t", list(TYPES), ids=list(TYPES.values()))
def test_many_tokens_at_once_are_ggmls_one_by_one(pdep, t):
    if t not in (19, 29) and pdep:
        pytest.skip("the indices of this type need none")
    g = torch.Generator().manual_seed(t)
    w, seen = CT._gguf_rows(t, 40, 768, g), G.lib().fgguf_rows_kind(t, SEVERAL)
    assert seen in ((1, 2) if t in (19, 29) and pdep else (1,))
    for nt in (1, 2, 3, 4, 5, 6, 7, 8, 9, 17):
        x = torch.randn((nt, 768), generator=g)
        for r0, r1, scale in ((0, 40, 1.0), (3, 4, 1.0), (17, 40, -0.5)):
            got, want = (G.rows_dot(t, w, x, r0, r1, scale, out=torch.full((nt, 40), 7.0), arith=a) for a in (SEVERAL, ONE))
            assert close(got[:, r0:r1], want[:, r0:r1]) and bool((got[:, :r0] == 7.0).all()) and bool((got[:, r1:] == 7.0).all()), (nt, r0, r1)


@pytest.mark.parametrize("types", [(19, 19, 19), (19, 19, 16), (16, 16, 16), (19, 16, 23), (2, 19, 16)], ids=lambda t: "-".join(map(str, t)))
def test_an_expert_is_the_same_expert(types):
    """Gate and up of two types, and one half that has ggml's vec_dot alone (Q4_0), go together."""
    g, h, i = torch.Generator().manual_seed(1), 512, 256
    rows = [CT._gguf_rows(t, r, c, g) for t, r, c in zip(types, (i, i, h), (h, h, i))]
    e = G.GgufCpuRows(torch.cat([rows[0].reshape(-1), rows[1].reshape(-1)]), rows[2], *types, h, i)
    for limit in (0.0, 0.05):
        G.lib().fgguf_configure(limit)
        try:
            for nt in (1, 3, 11):
                x = torch.randn((nt, h), generator=g)
                assert close(G.expert_forward(e, x, SEVERAL), G.expert_forward(e, x, ONE))
                a, b = (G.gu_rows(e, x, 5, 58, arith=k)[:, 5:58] for k in (SEVERAL, ONE))                # (53 rows: no multiple of eight)
                assert close(a, b)
        finally:
            G.lib().fgguf_configure(0.0)


def test_the_activations_int8_form_is_ggmls():
    g, blocks = torch.Generator().manual_seed(3), []
    for k in range(60):
        blocks.append(torch.randn(256, generator=g) * 10.0 ** float(torch.randint(-6, 5, (1,), generator=g)))
    one = torch.zeros(256)
    one[200] = -3.0
    tie = torch.randn(256, generator=g).clamp(-0.9, 0.9)
    tie[[31, 77, 140]] = torch.tensor([1.0, -1.0, 1.0])                                                    # (the first of the largest gives the sign)
    outlier = torch.randn(256, generator=g)
    outlier[9] = 4000.0
    blocks += [torch.zeros(256), one, -one, tie, -tie, outlier, torch.full((256,), 0.25)]
    x, zero = torch.cat(blocks), 60
    for t in (19, 16, 12):                                                                                 # (every type whose activations are q8_K, ggml's k-quants too)
        a, b = (G.quantize_act(t, x, k).view(len(blocks), 292) for k in (SEVERAL, ONE))                    # (factor, 256 values, 16 sums of 16)
        b[zero, 260:] = 0                                                                                  # (ggml leaves the sums of a block of zeros as the memory was: its factor is 0)
        assert torch.equal(a, b)


def test_a_token_that_broke_spoils_itself_alone():
    """ggml's loop, as it is built here, ends the process at a value that is no number, and at a block whose largest value is too small to divide by. RED before: a server whose round had one was gone, with every conversation in it."""
    g, h, i = torch.Generator().manual_seed(4), 512, 256
    e = G.GgufCpuRows(CT._gguf_rows(19, 2 * i, h, g), CT._gguf_rows(16, h, i, g), 19, 19, 16, h, i)
    x = torch.randn((3, h), generator=g)
    want = G.expert_forward(e, x)
    x[1, 300], x[2] = float("nan"), 1e-41
    got = G.expert_forward(e, x)
    assert torch.equal(got[0], want[0]) and not bool(torch.isfinite(got[1]).any()) and float(got[2].abs().max()) == 0.0


def test_the_library_is_named_after_everything_it_is_built_from(monkeypatch, tmp_path):
    """Another line in Basalt's files, or in the ones around them, is another library."""
    import shutil

    was, here, tree = G._hash_sources(), G._CSRC_DIR, tmp_path / "csrc"
    shutil.copytree(here, tree)
    to = lambda p: str(p).replace(here, str(tree))  # noqa: E731
    for n in ("CSRC", "GLUE", "_VENDOR", "_BASALT", "_CSRC_DIR"):
        monkeypatch.setattr(G, n, to(getattr(G, n)))
    for n in ("VENDOR_C", "VENDOR_CXX"):
        monkeypatch.setattr(G, n, tuple(map(to, getattr(G, n))))
    monkeypatch.setattr(G, "_INCLUDES", list(map(to, G._INCLUDES)))
    monkeypatch.setattr(G, "ROWS_CXX", tuple((to(s), f) for s, f in G.ROWS_CXX))
    assert G._hash_sources() == was
    names = {was}
    for f in ("third_party/basalt/iq1_avx2_rows.inc", "third_party/basalt/iq_avx2_rows.inc", "third_party/basalt/quantize_q8_K_avx2.inc", "third_party/basalt/compiler.hpp", "formhp_gguf_iq1_avx2.cpp", "formhp_gguf_iq2_avx2.cpp", "formhp_gguf_rows32.cpp", "formhp_gguf_rows32.h"):
        with open(tree / f, "a") as fh:
            fh.write("\n// another one\n")
        names.add(G._hash_sources())
    assert len(names) == 9


def test_what_was_taken_is_unchanged():
    """Basalt's files as version 0.10.0 has them, and its licence beside them."""
    import hashlib

    d = os.path.join(G._CSRC_DIR, "third_party", "basalt")
    sums = {f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()[:16] for f in SUMS}
    assert sums == SUMS and "MIT" in open(os.path.join(d, "LICENSE")).read() and "0.10.0" in open(os.path.join(d, "NOTICE")).read()
