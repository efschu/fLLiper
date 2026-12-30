# SPDX-License-Identifier: Apache-2.0
"""formhp-assertmsg-1102: every ``torch._assert_async`` names itself. CPU only, plain pytest.

230y restart (TP0): ``TensorCompare.cu:109: _assert_async_cuda_kernel ... Assertion `` failed.`` -- an EMPTY message. CUDA_COREDUMP_ON_EXCEPTION wrote
gpucore.695 (65 GB host core: the process then stood ~46 s in the dump and aborted -- no hang, no watchdog: its own stack dump shows the watchdog thread
asleep), cuda-gdb names the kernel ``at::native::_assert_async_cuda_kernel<bool>`` but not the call site. Five calls had no message
(flashinfer_backend._assert_plan_indptr_matches, dcp/owner, overlap_utils._assert_nonneg_and_invalidate, attn_head_split x2). Pinned: no
``torch._assert_async`` in the tree is called without a message (AST scan -- a new silent one fails here), and ``_assert_plan_indptr_matches`` passes its text.
"""

from __future__ import annotations

import ast
import glob
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = os.path.join(os.path.dirname(__import__("flliper").__file__))


def _silent_asserts():
    out = []
    for f in glob.glob(os.path.join(ROOT, "**", "*.py"), recursive=True):
        try:
            tree = ast.parse(open(f, encoding="utf-8").read())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_assert_async":
                nargs = len(n.args) + len([k for k in n.keywords if k.arg in ("msg", "assert_msg")])
                if nargs < 2:
                    out.append(f"{os.path.relpath(f, ROOT)}:{n.lineno}")
    return out


def test_no_torch_assert_async_is_called_without_a_message():
    assert _silent_asserts() == []  # RED before: five sites (flashinfer_backend, dcp/owner, overlap_utils, attn_head_split x2)


def test_the_plan_indptr_assert_names_itself(monkeypatch):
    from flliper.srt.layers.attention import flashinfer_backend as fb

    seen = []
    monkeypatch.setattr(torch, "_assert_async", lambda cond, msg="": seen.append((bool(cond), msg)))
    wrapper = type("W", (), {"_paged_kv_indptr_buf": torch.tensor([0, 5, 9], dtype=torch.int32)})()
    fb._assert_plan_indptr_matches(wrapper, torch.tensor([0, 5, 9], dtype=torch.int32), 2)
    assert seen and seen[0][0] is True and seen[0][1].startswith("FI-PLAN-INDPTR")
    seen.clear()
    fb._assert_plan_indptr_matches(wrapper, torch.tensor([0, 5, 10], dtype=torch.int32), 2)
    assert seen[0][0] is False and "kv_indptr" in seen[0][1]
