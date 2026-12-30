# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (tmuaf): the V100's TurboMind load checks (``V100ExpertsTm._stage_selfcheck`` and
``_grouped_selfcheck``) handed ``build_ptrs`` two TEMPORARY stacks (``torch.stack(ws)``, ``torch.stack(ss)``): the pointer tables pointed into
memory freed right after the call, and the check's x / out could get it from the allocator -- a healthy stage "computes wrong" (rel 1 after a
torch.bmm, rel 3.6e3 at 64 rows a group; with the stacks held rel 2.1e-4 everywhere, measured on both V100s). Now both stacks are held
until the stage ran and synced.

CPU only: an ops double whose ``build_ptrs`` keeps only WEAK references to its two inputs and whose stage asks whether they still live. MUTANT:
the old call (the stacks as temporaries) is caught."""
from __future__ import annotations

import inspect
import os
import textwrap
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_v100_experts_tm as tm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

K = N = 64
G = 32


class _Ops:
    """prepare -> the codes / scales as they are; build_ptrs -> weak references only (a pointer table holds no reference either); stage -> notes
    whether both inputs of the tables still live, then fails the check (the test reads the note, not the product)."""

    def __init__(self):
        self.alive = []

    def prepare(self, kernel, codes, scales, g):
        return codes, scales

    def build_ptrs(self, w, s, k_ld, q_ld, n):
        return (weakref.ref(w), weakref.ref(s))

    def _note(self, pw, ps):
        self.alive.append(pw() is not None and ps() is not None)

    def stage(self, kernel, out, x, offs, ids, pw, ps, c, k, n, g):
        self._note(pw, ps)
        raise RuntimeError("the double computes nothing")


def _self(ops, fmt="mxfp4"):
    spec = types.SimpleNamespace(kernel="mxfp4", prep_scale_dtype=torch.float16)
    return types.SimpleNamespace(spec=spec, dev=torch.device("cpu"), ops=ops, group=G, H=K, n1=N, I=K, fmt=fmt,
                                 probe={"13": {"meta": (1, 1)}, "2": {"meta": (1, 1)}})


def _run_stage(fn):
    ops = _Ops()
    with pytest.raises(tm.V100ExpertsError):
        fn(_self(ops))
    return ops.alive


def _run_grouped(fn):
    ops = _Ops()
    grouped = types.SimpleNamespace(stage=ops.stage)
    with pytest.raises((tm.V100ExpertsError, RuntimeError)):
        fn(_self(ops), grouped)
    return ops.alive


def test_the_stage_selfcheck_holds_the_stacks_its_pointer_tables_point_into():
    assert _run_stage(tm.V100ExpertsTm._stage_selfcheck) == [True]


def test_the_grouped_selfcheck_holds_the_stacks_its_pointer_tables_point_into():
    assert _run_grouped(tm.V100ExpertsTm._grouped_selfcheck) == [True]


def _old_form(fn, n):
    """The form before tmuaf exactly: the stacks as temporaries of the build_ptrs call (no held names, no del of them)."""
    src = textwrap.dedent(inspect.getsource(fn))
    new_call = f"ptrs = ops.build_ptrs(w_all, s_all, m[0], m[1], {n})"
    keep = [ln for ln in src.split("\n") if "w_all, s_all = torch.stack(ws), torch.stack(ss)" in ln]
    assert src.count(new_call) == 1 and len(keep) == 1 and src.count("del w_all, s_all, ptrs") == 1
    src = src.replace(new_call, f"ptrs = ops.build_ptrs(torch.stack(ws), torch.stack(ss), m[0], m[1], {n})")
    src = src.replace(keep[0] + "\n", "").replace("del w_all, s_all, ptrs", "del ptrs")
    ns = dict(tm.__dict__)
    exec(src, ns)
    return ns[fn.__name__]


@pytest.mark.parametrize("name,n", [("_stage_selfcheck", 2), ("_grouped_selfcheck", 3)])
def test_mutant_the_stacks_as_temporaries_are_caught(name, n):
    m = _old_form(getattr(tm.V100ExpertsTm, name), n)
    alive = _run_stage(m) if name == "_stage_selfcheck" else _run_grouped(m)
    assert alive == [False]
