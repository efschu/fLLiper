# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 lever D: the FP8 GEMV's split-K in ONE launch (last-arriving CTA folds, casts, stores; was zeros + kernel + cast). CPU only.

Pinned (Triton interpreter, TRITON_INTERPRET=1, fp32 dot operands):
  * the one-launch kernel equals the dequantised fp64 reference to fp32 rounding for split 2 / 3 / 4, N and K tails, rows 1 / 3 / 16, native and
    arithmetic e4m3 decode, and equals the atomic-workspace variant (``sk=False``) to the same bound;
  * it is deterministic (fixed split order): repeated launches are bit-identical, and every arrival counter is back at 0 afterwards;
  * the automatic mode stays on the old path for CPU tensors (existing behaviour, existing tests);
  * the boot self-test passes for the real kernel and has teeth: a run-to-run difference (a race) and a counter that is not reset are reported;
  * the launch count: split > 1 is one kernel (``_formhp_fp8_gemv_sk``) with no workspace zeroing and no cast.
What only the GPU can prove -- the release / acquire between the partial stores and the fold -- is the boot self-test's job
(``FORMHP-GEMV-SK self-test PASSED``): 25 back-to-back launches per real shape must be bit-identical.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
import textwrap

from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_PY = fg.__file__.rsplit("/flliper/", 1)[0]


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_one_launch_split_k_equals_the_reference_and_the_atomic_variant():
    res = _run("""
        import json, torch
        from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
        g = torch.Generator().manual_seed(5)
        out = []
        for N, K in ((64, 2048), (48, 1536), (130, 1280)):
            w = torch.randn(N, K, generator=g) * 0.5
            s = (w.abs().amax(1) / 448.0).float()
            codes = (w / s[:, None]).to(torch.float8_e4m3fn)
            for M in (1, 3, 16):
                x = torch.randn(M, K, generator=g)
                ref = (x.double() @ (codes.double() * s[:, None].double()).t()).float()
                for split in (2, 3, 4):
                    bk = 128
                    for native in (False, True):
                        cfg = (16, bk, split, 4, 2)
                        a = fg.formhp_fp8_gemv(x, codes, s.unsqueeze(1), torch.float32, cfg=cfg, native=native, sk=True)
                        b = fg.formhp_fp8_gemv(x, codes, s.unsqueeze(1), torch.float32, cfg=cfg, native=native, sk=False)
                        e_ref = float((a - ref).abs().max() / ref.abs().max())
                        e_var = float((a - b).abs().max() / ref.abs().max())
                        out.append([N, K, M, split, native, e_ref, e_var])
        print("RES " + json.dumps(out))
    """)
    import json

    rows = json.loads(res)
    assert len(rows) == 3 * 3 * 3 * 2
    for N, K, M, split, native, e_ref, e_var in rows:
        assert e_ref < 1e-5 and e_var < 1e-5, (N, K, M, split, native, e_ref, e_var)


def test_deterministic_counters_reset_and_old_path_for_cpu():
    res = _run("""
        import torch
        from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
        g = torch.Generator().manual_seed(9)
        N, K, M = 64, 2048, 5
        w = torch.randn(N, K, generator=g) * 0.5
        s = (w.abs().amax(1) / 448.0).float()
        codes = (w / s[:, None]).to(torch.float8_e4m3fn)
        x = torch.randn(M, K, generator=g)
        cfg = (16, 256, 4, 4, 2)
        outs = [fg.formhp_fp8_gemv(x, codes, s.unsqueeze(1), torch.float32, cfg=cfg, sk=True) for _ in range(6)]
        same = all(torch.equal(outs[0], o) for o in outs)
        zero = all(int((c != 0).sum()) == 0 for _, c in fg.SplitKState.buffers.values())
        # automatic mode on CPU tensors: the old atomic path (no buffers touched for a new shape)
        n_before = len(fg.SplitKState.buffers)
        auto = fg.formhp_fp8_gemv(x, codes, s.unsqueeze(1), torch.float32, cfg=(16, 256, 2, 4, 2))
        print("RES", same, zero, len(fg.SplitKState.buffers) == n_before, auto is not None, fg.SplitKState.ok)
    """)
    assert res == "True True True True None", res


def test_the_boot_selftest_passes_and_has_teeth():
    res = _run("""
        import torch
        from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
        kw = dict(dtype=torch.float16, shapes=((64, 2048), (40, 1536)), rows=(1, 5, 16), repeats=3)
        verdicts = {"real": fg.sk_selftest("cpu", **kw)[0]}

        real = fg.formhp_fp8_gemv
        calls = [0]

        def racy(*a, **k):
            y = real(*a, **k)
            calls[0] += 1
            if calls[0] % 2 == 0:          # a stale read of one partial in every other launch
                y = y.clone()
                y.view(-1)[0] += 1.0
            return y

        fg.formhp_fp8_gemv = racy
        verdicts["race"] = fg.sk_selftest("cpu", **kw)[0]

        def leaky(*a, **k):
            y = real(*a, **k)
            for _, c in fg.SplitKState.buffers.values():
                c.fill_(1)                  # a counter the last CTA did not reset
            return y

        fg.formhp_fp8_gemv = leaky
        verdicts["counter"] = fg.sk_selftest("cpu", **kw)[0]
        fg.formhp_fp8_gemv = real
        print("RES", verdicts)
    """)
    assert res == "{'real': True, 'race': False, 'counter': False}", res


def test_split_k_is_one_launch_and_the_old_path_is_three():
    """Counted at the launch sites: the new variant launches exactly one kernel and allocates nothing per call; the old one zeroes a
    workspace, launches, and casts (3)."""
    import inspect

    src = inspect.getsource(fg.formhp_fp8_gemv)
    sk = src[src.index("if split > 1 and (sk is True"):src.index("    if split == 1:\n        y = torch.empty")]
    assert sk.count("_formhp_fp8_gemv_sk[grid]") == 1 and "zeros" not in sk and ".to(out_dtype)" not in sk
    old = src[src.index("    if split == 1:\n        y = torch.empty"):]
    assert "torch.zeros" in old and old.count("_formhp_fp8_gemv[grid]") == 1 and ".to(out_dtype)" in old


# ------------------------------------------------------------------------------------------------ E8 (formhp-densefix-1026): the contract
def _rz32(v):
    """fp64 -> fp32 rounded toward zero (a truncating MMA accumulator)."""
    import torch

    f = v.float()
    return torch.where(f.double().abs() > v.abs(), torch.nextafter(f, torch.zeros_like(f)), f)


def _emulate(x, w, s, cfg, k, mode, fold_order=None):
    """The kernel's arithmetic on the CPU: per split the k16-step MMA accumulation in fp32 (round-to-nearest or toward zero), times the row
    scale; the split partials folded in ``fold_order`` (default 0..SPLIT-1 = the one-launch kernel)."""
    import torch

    _, bk, split, _, _ = cfg
    kps = -(-k // split)
    kps = -(-kps // bk) * bk
    split = -(-k // kps)
    parts = []
    for j in range(split):
        acc = torch.zeros(x.shape[0], w.shape[0])
        for k0 in range(j * kps, min((j + 1) * kps, k), 16):
            c = x[:, k0:k0 + 16].double() @ w[:, k0:k0 + 16].double().t()
            acc = _rz32(acc.double() + c) if mode == "rz" else (acc.double() + c).float()
        parts.append(acc * s[None, :])
    tot = torch.zeros_like(parts[0])
    for j in (fold_order or range(split)):
        tot = tot + parts[j]
    return tot


def _boot_case():
    """The self-test's own data for its first shape [2560x4096] (seed 20261026, the generator sequence of ``sk_selftest``): w, scale, and the
    x of rows 1 / 8 / 16."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(20261026)
    n, k = 2560, 4096
    w32 = torch.randn((n, k), generator=g) * 0.5
    sc = (w32.abs().amax(1) / 448.0).float()
    w8 = (w32 / sc[:, None]).to(torch.float8_e4m3fn)
    xs = {r: torch.randn((r, k), generator=g).to(torch.bfloat16) for r in (1, 8, 16)}
    return n, k, w8, sc, xs


def test_the_boot_failure_is_the_contract_not_the_kernel():
    """formb29..formb40: 'differs from the fp64 reference [2560x4096] rows=16' on every boot (fixed seed). Reproduced on the CPU with the
    kernel's arithmetic and a truncating MMA accumulator: the pre-E8 bound (4 ulp of |y| + 4 * 2^-24 absolute) refuses an fp32 summation
    error at a cancelled element (|y| ~ 3e-4 where sum|x w| s ~ 1300) -- and the three-launch path has the identical error class (same
    partials); the condition-scaled contract accepts both with margin (measured tol_use << 1) and accepts the one-launch result against the
    three-launch one."""
    import torch

    n, k, w8, sc, xs = _boot_case()
    x = xs[16]
    cfg = fg.default_gemv_config(16, n, k, 170)
    assert cfg[:3] == (16, 256, 4)
    w = w8.float()
    ref64 = (x.double() @ w8.double().t()) * sc.double()[None, :]
    sumabs = (x.double().abs() @ w8.double().abs().t()) * sc.double()[None, :]
    one = _emulate(x.float(), w, sc, cfg, k, "rz").to(torch.bfloat16)
    three = _emulate(x.float(), w, sc, cfg, k, "rz", fold_order=(3, 1, 0, 2)).to(torch.bfloat16)
    old_ok = fg.sk_contract(one, ref64, sumabs, torch.bfloat16, acc_units=0.0)[0]
    assert not old_ok                                         # the boot verdict, reproduced
    ok1, use1, eq1 = fg.sk_contract(one, ref64, sumabs, torch.bfloat16)
    ok3, use3, _ = fg.sk_contract(three, ref64, sumabs, torch.bfloat16)
    assert ok1 and ok3 and use1 < 0.5 and use3 < 0.5 and eq1 > 0.999, (use1, use3, eq1)
    assert fg.sk_contract(one, three.double(), sumabs, torch.bfloat16, min_equal=0.0)[0]


def test_the_contract_keeps_its_teeth():
    """A dropped product, a missing split partial, a stale (doubled) partial, a wrong scale and one perturbed element are refused at the
    real shape; the correct result passes for rows 1 / 8 / 16 in both accumulation models."""
    import torch

    n, k, w8, sc, xs = _boot_case()
    w = w8.float()
    for r, x in xs.items():
        cfg = fg.default_gemv_config(r, n, k, 170)
        ref64 = (x.double() @ w8.double().t()) * sc.double()[None, :]
        sumabs = (x.double().abs() @ w8.double().abs().t()) * sc.double()[None, :]
        for mode in ("rn", "rz"):
            good = _emulate(x.float(), w, sc, cfg, k, mode).to(torch.bfloat16)
            assert fg.sk_contract(good, ref64, sumabs, torch.bfloat16)[0], (r, mode)
        xf = x.float()
        drop = xf.clone()
        drop[:, 0] = 0.0                                      # one product per output dropped
        bad = {
            "dropped_product": _emulate(drop, w, sc, cfg, k, "rn"),
            "missing_partial": _emulate(xf, w, sc, cfg, k, "rn", fold_order=(0, 1, 2)),
            "stale_partial": _emulate(xf, w, sc, cfg, k, "rn", fold_order=(0, 1, 2, 3, 3)),
            "scale": _emulate(xf, w, sc * 1.01, cfg, k, "rn"),
        }
        one = _emulate(xf, w, sc, cfg, k, "rn").clone()
        one.view(-1)[7] += 2e-2 * float(one.abs().mean())
        bad["one_element"] = one
        for name, y in bad.items():
            assert not fg.sk_contract(y.to(torch.bfloat16), ref64, sumabs, torch.bfloat16)[0], (r, name)
