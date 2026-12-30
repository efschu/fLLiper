# SPDX-License-Identifier: Apache-2.0
"""formhp-p2b-1107 (review of 8d2aef91e): the ONE tolerance module with two named profiles, ids + weights as ONE fact, and the stamp kernel's single compiled variant.

R1: ``tol_pair`` compared ids as a set per row but weights position by position: a variant that reordered the ids and left the weights in the reference order was
accepted (a weight at the wrong expert), a correct variant that reordered both was refused. ``tol_topk`` / ``tol_named`` order both sides by id and move the
weights with the same permutation. R2 (lesson of 230v6a): ``_stamp_kernel``'s integer offsets are not specialized (one variant, compiled before the capture).
Profile 'lean' (formhp-p3-1107) lives in the same module and keeps its band. CPU only."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.layers import formhp_tolerance as tol  # noqa: E402
from flliper.srt.layers.moe import formhp_marlin_grouped as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _top(T=6, E=16, k=4, seed=3):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(torch.int32)
    w = torch.rand(T, k, generator=g, dtype=torch.float32) + 0.1
    return ids, w


def _permute(ids, w, seed=9):
    g = torch.Generator().manual_seed(seed)
    p = torch.stack([torch.randperm(ids.shape[1], generator=g) for _ in range(ids.shape[0])])
    return torch.gather(ids, -1, p), torch.gather(w, -1, p)


def test_a_reorder_of_ids_and_weights_together_is_the_same_routing():
    ids, w = _top()
    ids2, w2 = _permute(ids, w)
    assert not torch.equal(ids, ids2)
    ok, why, worst = tol.tol_topk(ids, w, ids2, w2)
    assert ok, why
    assert tol.tol_named(("ids", "weights"), [ids, w], [ids2, w2])[0]


def test_mutant_ids_permuted_weights_not_is_red():
    ids, w = _top()
    ids2, _w2 = _permute(ids, w)                        # the ids reordered, the weights left in the reference order: wrong weights at the experts
    ok, why, _ = tol.tol_topk(ids, w, ids2, w)
    assert not ok and "weights" in why
    ok2, why2, _ = tol.tol_named(("x", "ids", "weights"), [w, ids, w], [w, ids2, w])
    assert not ok2 and "ids/weights" in why2
    # the old element-wise pair verdict would have passed this (ids as a set, weights equal): the bug the review found
    assert tol.tol_pair(ids, ids2, ids=True)[0] and tol.tol_pair(w, w)[0]


def test_other_routing_faults_are_red_and_a_float_wobble_is_not():
    ids, w = _top()
    assert not tol.tol_topk(ids, w, ids + 1, w)[0]                                # another id set
    w_bad = w.clone()
    w_bad[0, 0] *= 1.5
    assert not tol.tol_topk(ids, w, ids, w_bad)[0]                                # a wrong weight
    w_ok = w * (1.0 + 2.0 ** -16)
    assert tol.tol_topk(ids, w, ids, w_ok)[0]                                     # float noise
    assert not tol.tol_topk(ids, w, None, None)[0] and tol.tol_topk(None, None, None, None)[0]
    assert not tol.tol_topk(ids, w, ids[:, :3], w[:, :3])[0]                      # a shape mismatch


def test_hc_read_within_tolerance_judges_ids_and_weights_together():
    from flliper.srt.layers import hc_read_fused as hr

    ids, w = _top()
    x = torch.randn(6, 8)
    fields = ("x", "ids", "weights")
    ids2, w2 = _permute(ids, w)
    good = types.SimpleNamespace(x=x.clone(), ids=ids2, weights=w2)
    bad = types.SimpleNamespace(x=x.clone(), ids=ids2, weights=w)
    assert hr.within_tolerance([x, ids, w], good, fields)[0]
    ok, why = hr.within_tolerance([x, ids, w], bad, fields)
    assert not ok and "ids/weights" in why


def test_lean_profile_lives_in_the_one_module_and_keeps_its_band():
    assert G.lean_close is tol.lean_close and G.LEAN_REL_L2_MAX == tol.LEAN_REL_L2_MAX == 0.02
    ref = torch.randn(8, 256, dtype=torch.float32)
    # the P3 fusion's wobble: a few elements ~0.4 % of the max off is far inside the lean band
    cand = ref.clone()
    cand[0, :4] += 0.01 * ref.abs().max()
    assert tol.lean_close(cand, ref)
    assert not tol.tol_pair(ref, cand)[0]                                           # the element-wise profile is tighter: the lean chain takes ITS profile, nothing else
    assert not tol.lean_close(ref * 1.5, ref)                                      # a gross fault is red
    assert not tol.lean_close(ref.to(torch.bfloat16), ref)                         # dtype mismatch


def test_the_stamp_kernel_has_one_compiled_variant_for_its_offsets():
    """By the decorator itself (the test env may run the interpreter, whose wrapper has no ``params``): both int offsets are in ``do_not_specialize``."""
    import ast
    import inspect

    from flliper.srt.layers.moe import formhp_hostsplit as hs

    tree = ast.parse(inspect.getsource(hs))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_stamp_kernel")
    names = set()
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == "do_not_specialize":
                    names |= {c.value for c in kw.value.elts}
    assert {"OFF", "SEQ_OFF"} <= names, names                                        # 0 / 16 / 32 / 48 must not be a second variant compiled inside the capture
    params = getattr(hs._stamp_kernel, "params", None)
    if params is not None:                                                           # the compiled-mode wrapper: the same, as Triton sees it
        assert {p.name for p in params if p.do_not_specialize} >= {"OFF", "SEQ_OFF"}
