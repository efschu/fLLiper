# SPDX-License-Identifier: Apache-2.0
"""v100 p3 g: the
SDSA top-k's writer kernels (jit_kernel/csrc/elementwise/sdsa_topk.cuh rows_kernel / merge_kernel / merge_groups_kernel) take the ROW
form's arguments first and the table form's (``prow``, ``pstride``) LAST with defaults -- pd-v100's sm_70 library
(``srt.formhp_pdv100_kern``) composes that device part and launches rows_kernel with the row form's seven arguments; p3 (fbccadc649) had
put the table form in the middle and that composition no longer compiled. Pinned from the source (CPU: no nvcc for sm_70 in the test
image): the parameter lists, and -- where the tree has formhp_pdv100_kern -- its wrapper's launch arity against them.
MUTANT caught: the table-form arguments back in the middle (the p3 order)."""
from __future__ import annotations

import importlib
import os
import re

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
CUH = os.path.join(ROOT, "python", "flliper", "jit_kernel", "csrc", "elementwise", "sdsa_topk.cuh")
#: the row form's arguments of each writer kernel (what a launch without the table form passes)
ROW_FORM = {"rows_kernel": 7, "merge_kernel": 9, "merge_groups_kernel": 9}


def params(src: str, name: str) -> list:
    """The parameter list of ``__global__ ... name(...)`` in ``src`` (the declaration, not a launch)."""
    m = re.search(r"__global__\s+void\s+__launch_bounds__\([^)]*\)\s+" + re.escape(name) + r"\(", src)
    assert m, f"{name}: no __global__ declaration"
    i, depth, j = m.end(), 1, m.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(src[j], 0)
        j += 1
    return [p.strip() for p in src[i:j - 1].split(",")]


def fits(src: str) -> list:
    """[problems]: a writer kernel whose first ROW_FORM[name] parameters carry a default, or whose further parameters do not."""
    out = []
    for name, n in ROW_FORM.items():
        ps = params(src, name)
        if len(ps) < n or any("=" in p for p in ps[:n]) or any("=" not in p for p in ps[n:]):
            out.append(f"{name}: {ps}")
        if [p for p in ps[n:] if "prow" not in p and "pstride" not in p]:
            out.append(f"{name}: extra parameters other than prow / pstride: {ps[n:]}")
    return out


def test_the_row_form_comes_first_and_the_table_form_last_with_defaults():
    src = open(CUH).read()
    assert fits(src) == []
    for name in ROW_FORM:
        tail = params(src, name)[ROW_FORM[name]:]
        assert [p.split("=")[0].split()[-1] for p in tail] == ["prow", "pstride"], (name, tail)


def test_mutant_the_table_form_in_the_middle_is_caught():
    src = open(CUH).read()
    pat = (r"int k, int32_t\* __restrict__ out, const int64_t\* __restrict__ prow = nullptr,\s+int64_t pstride = 0\) \{")
    assert len(re.findall(pat, src)) == 1                                                  # rows_kernel's tail
    bad = re.sub(pat, "const int64_t* __restrict__ prow, int64_t pstride, int k, int32_t* __restrict__ out) {", src)
    assert fits(bad) != []


def test_pdv100s_seven_argument_launch_fits_the_composed_device_part():
    try:
        K = importlib.import_module("flliper.srt.formhp_pdv100_kern")
    except ImportError:
        pytest.skip("no formhp_pdv100_kern in this tree (pd-v100's line): only the signature is pinned")
    part = K.topk_device_part(CUH)
    assert "page_row_of" in part and "struct SdsaTopKKernel" not in part          # the device part, without the host wrappers
    launches = re.findall(r"rows_kernel<(?:true|false)><<<[^>]*>>>\(([^;]*)\);", K.TOPK_WRAPPER)
    assert launches, "the wrapper's rows_kernel launches"
    ps = params(part, "rows_kernel")
    for args in launches:
        n = len([a for a in args.split(",") if a.strip()])
        assert n >= ROW_FORM["rows_kernel"] and all("=" in p for p in ps[n:]), (n, ps)
