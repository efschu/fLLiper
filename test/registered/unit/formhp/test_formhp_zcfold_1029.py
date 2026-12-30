# SPDX-License-Identifier: Apache-2.0
"""formhp-d2d-1029 (FORMHP-ZC-FOLD): a 3080 adds its ZC share into its bf16 partial with ONE kernel. CPU only.

Pinned: (1) the fold kernel's per-element rounding (zc_f32_to_bf16_rn_torch, mirrored here line by line) equals torch's bf16 += fp32
for every non-NaN bit class (-0.0 + 0.0, inf, denormals, ties; NaN: the card self-test) -- the arithmetic the old ``part.add_(acc)`` did; (2) the round
program takes the fold when the card self-test armed it (one call, straight into the partial that is put, no fp32 scratch) and the three
steps otherwise; (3) the switch / an older library keep the three steps by name; (4) the kernel compiles for sm_86 and sm_120 with the
production flags (no host build of the ZC kernels exists; the card self-test compares the bits at boot).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

TOPK = 4


def _kernel_round(f32: np.ndarray) -> np.ndarray:
    """zc_f32_to_bf16_rn_torch of formhp_zc_kernels.cu = cvt.rn.bf16.f32 (what torch's CUDA bf16 store uses on sm_80+): nearest-even;
    NaN -> the canonical 0x7FFF (the card self-test compares the NaN class against torch ON the card: torch's CPU path differs there)."""
    u = f32.view(np.uint32).astype(np.uint64)
    out = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    out[(u & 0x7FFFFFFF) > 0x7F800000] = 0x7FFF
    return out


def test_fold_rounding_equals_torch_bf16_add_for_every_bit_class():
    g = torch.Generator().manual_seed(7)
    n = 1 << 16
    pbits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)  # every bf16 pattern, NaN payloads included
    part = pbits.view(torch.bfloat16)
    for v in (torch.zeros(n), torch.randn(n, generator=g) * 1e-3, torch.randn(n, generator=g) * 1e30,
              torch.full((n,), float("inf")), torch.full((n,), -0.0)):
        ref = part.clone()
        ref.add_(v.float())  # the old path: bf16 += fp32
        s = (part.float() + v.float()).numpy()  # zc_add(float(part), v) -- one fp32 add, round to nearest even
        got = _kernel_round(s.astype(np.float32))
        r = ref.view(torch.int16).numpy().view(np.uint16)
        fin = ~np.isnan(s)  # the NaN class: torch CPU and CUDA canonicalise differently -> the card self-test (fold_selftest) pins it
        assert np.array_equal(r[fin], got[fin]), int((r[fin] != got[fin]).sum())
        assert np.all(got[~fin] == 0x7FFF)


class _FoldZc:
    def __init__(self, fold):
        self.fold_ok = fold
        self.calls = []
        self.ready = True

    def layer(self, layer, h, cpu_slots, w, partial, round_t):
        self.calls.append(("three", layer, partial.dtype, partial.data_ptr()))
        partial += 1.0

    def layer_bf16(self, layer, h, cpu_slots, w, part, round_t):
        self.calls.append(("fold", layer, part.dtype, part.data_ptr()))
        part += 1.0


@pytest.mark.parametrize("fold", [True, False])
def test_round_program_takes_the_fold_only_when_armed(fold):
    from flliper.srt import formhp_peer_graph as PG

    L, R, H = 2, 3, 8
    puts = []
    by_tier = torch.full((4, R, TOPK), -1, dtype=torch.int32)
    by_tier[3, :, 0] = torch.tensor([1, 2, 0], dtype=torch.int32)

    class K:
        def wait(self, layer, h, ids, w):
            pass

        def put(self, layer, part):
            puts.append((part.dtype, part.data_ptr(), float(part[0, 0])))

    rt = types.SimpleNamespace(my_tier=1, experts=types.SimpleNamespace(
        call_bf16=lambda layer, h, slots, wts: torch.zeros((R, H), dtype=torch.bfloat16)))
    zc = _FoldZc(fold)
    st = torch.zeros(8, dtype=torch.int64)
    acc = torch.zeros((R, H), dtype=torch.float32)
    gr = types.SimpleNamespace(peer=rt, kernels=K(), hidden=H, layers=L, prearm_capable=False, reset_stats=lambda: None,
                               classify_all=lambda layer, ids: by_tier, zc=zc, src_bf16=True, zc_acc_buf=acc,
                               round_word=st[0:1], snapshot=lambda: None, h_buf=torch.zeros((R, H), dtype=torch.bfloat16),
                               ids_buf=torch.zeros((R, TOPK), dtype=torch.int32), w_buf=torch.ones((R, TOPK)))
    PG.PeerRoundProgram(gr, R).run()
    kinds = {c[0] for c in zc.calls}
    assert kinds == ({"fold"} if fold else {"three"})
    if fold:  # straight into the bf16 partial that is put; the fp32 scratch is never touched
        assert [c[3] for c in zc.calls] == [p[1] for p in puts] and [c[2] for c in zc.calls] == [torch.bfloat16] * L
        assert float(acc.abs().sum()) == 0.0
    else:
        assert [c[3] for c in zc.calls] == [acc.data_ptr()] * L
    assert all(p[0] == torch.bfloat16 and p[2] == 1.0 for p in puts)


def test_fold_selftest_switch_and_older_library_are_named(monkeypatch):
    pz = Z.PeerZc.__new__(Z.PeerZc)
    pz.torch = torch
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_FOLD", "0")
    ok, why = Z.PeerZc.fold_selftest(pz)
    assert not ok and not pz.fold_ok and "FLLIPER_FORMHP_ZC_FOLD=0" in why
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_FOLD", "1")

    class _OldLib:  # an older library: ABI fine, no fold symbol
        _zc_slot_ready = True

    pz.lib = _OldLib()
    ok, why = Z.PeerZc.fold_selftest(pz)
    assert not ok and "without formhp_zc_slot_add_bf16" in why
    with pytest.raises(Z.ZcUnavailable, match="bf16 fold"):
        Z.PeerZc.add_bf16(pz, 0, None, None, None, torch.zeros((2, 4), dtype=torch.float32))


def _nvcc():
    for p in ("/usr/local/cuda/bin/nvcc", shutil.which("nvcc") or ""):
        if p and os.path.exists(p):
            return p
    return None


@pytest.mark.skipif(_nvcc() is None, reason="no nvcc")
def test_fold_kernel_compiles_with_the_production_flags(tmp_path):
    src = os.path.join(os.path.dirname(Z.__file__), "formhp_csrc", "formhp_zc_kernels.cu")
    r = subprocess.run([_nvcc(), "-std=c++17", "-gencode", "arch=compute_86,code=sm_86", "-gencode", "arch=compute_120,code=sm_120",
                        "-O3", "--fmad=false", "-prec-div=true", "-Xptxas", "-Werror", "-Werror", "all-warnings", "-c", src, "-o",
                        str(tmp_path / "zc.o")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    sym = subprocess.run(["nm", str(tmp_path / "zc.o")], capture_output=True, text=True).stdout
    assert "formhp_zc_slot_add_bf16" in sym
