# SPDX-License-Identifier: Apache-2.0
"""formhp-coldcpu-1031: the segfault on TP0 after the cold stream's copy failure (formb224, rev 731b4484e4, GGUF).

"FORMHP-COLDSTREAM FALLBACK cpu round=0 layer=0 rows=576: ColdCopyError ... FIRST FAILING row 65 gu ... attr
src=type1/dev0 dst=type2/dev0", ~1 s later "Fatal Python error: Segmentation fault" on TP0 in logging.formatTime
(PyLong_AsLongLong on a fresh float: heap corruption). Root: the diagnosis (``copy_diagnosis`` -> ``_ptr_attr``) handed a 24-byte
ctypes mirror of ``struct cudaPointerAttributes`` to ``cudaPointerGetAttributes``; the boot runs CUDA 13 (cu130), whose struct is
88 bytes (``long reserved[8]``) -- 64 bytes written past a pymalloc block of the floats' size class, twice per diagnosis.
The CPU fall-back itself (GGUF reserve rows of mixed per-layer geometry through the tier engine) is exact -- pinned here too.
CPU only, never -n.
"""

from __future__ import annotations

import ctypes
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_cold_stream as cs

#: sizeof(struct cudaPointerAttributes) of CUDA 13.0 (CUDART_VERSION 13000 driver_types.h: type, device, devicePointer,
#: hostPointer, long reserved[8]) -- what libcudart.so.13 writes
CUDA13_PTR_ATTR_BYTES = 4 + 4 + 8 + 8 + 8 * 8


class _FakeCudart:
    """A loaded libcudart: records the size of every out-buffer handed to cudaPointerGetAttributes."""

    def __init__(self):
        self.sizes = []

    def cudaPointerGetAttributes(self, out, ptr):  # noqa: N802 -- the C name
        obj = getattr(out, "_obj", out)
        self.sizes.append(ctypes.sizeof(obj))
        return 0

    def cudaGetLastError(self):  # noqa: N802
        return 0


def test_ptr_attr_hands_no_runtime_struct_to_libcudart(monkeypatch):
    from flliper.srt.pdflip import weight_exchange_bounce as wb
    from flliper.srt.utils import cuda_tolerated as ct

    rt = _FakeCudart()
    monkeypatch.setattr(ct, "loaded_runtimes", lambda: [rt])
    monkeypatch.setattr(wb, "ptr_attrs", lambda addr: (0, 1, 0))
    got = cs._ptr_attr(0x7000_0000)
    # no out-struct of a runtime-version-dependent size, and certainly none smaller than the CUDA 13 struct
    assert all(s >= CUDA13_PTR_ATTR_BYTES for s in rt.sizes), f"cudaPointerGetAttributes got a {rt.sizes} B buffer"
    assert rt.sizes == []
    assert got == "type1/dev0"


def test_ptr_attr_names_unknown_addresses_and_never_raises(monkeypatch):
    from flliper.srt.pdflip import weight_exchange_bounce as wb

    monkeypatch.setattr(wb, "ptr_attrs", lambda addr: (1, 0, -1))
    assert cs._ptr_attr(0x1000) == "rc1"  # pageable host memory: the driver does not know it
    monkeypatch.setattr(wb, "ptr_attrs", lambda addr: (-1, -1, -1))
    assert cs._ptr_attr(0x1000) == "-"

    def boom(addr):
        raise OSError("libcuda.so.1 missing")

    monkeypatch.setattr(wb, "ptr_attrs", boom)
    assert cs._ptr_attr(0x1000) == "-"


def test_copy_diagnosis_off_a_card_reads_no_attributes(monkeypatch):
    calls = []
    monkeypatch.setattr(cs, "_ptr_attr", lambda p: calls.append(p) or "x")
    e = types.SimpleNamespace(gu=torch.zeros(4, 8, dtype=torch.uint8), down=torch.zeros(2, 8, dtype=torch.uint8), _reserve=True)
    buf = (torch.zeros(1, 4, 8, dtype=torch.uint8), torch.zeros(1, 2, 8, dtype=torch.uint8))
    txt = cs.copy_diagnosis([e], [0], buf, RuntimeError("x"), cuda=False)
    assert "SIZE" not in txt and calls == []


# ---- the CPU fall-back over GGUF reserve rows of mixed per-layer geometry (formb224's layers: IQ3_S/IQ4_NL, IQ4_XS/Q8_0) ----
H, I = 512, 256
TYPES = {0: (21, 21, 20), 1: (23, 23, 8)}


@pytest.fixture()
def gguf_boot():
    from flliper.srt import formhp_expert_format as E
    from flliper.srt.expfmt import entry as en
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    old = dict(fg._BOOT)
    fg._BOOT.update(types=dict(TYPES), geometry=(H, I))
    k._reset_tier_kernel_for_tests()
    en.set_current(en.FORMATS["gguf"])
    yield
    E.set_current(None)
    fg._BOOT.clear()
    fg._BOOT.update(old)
    k._reset_tier_kernel_for_tests()


def test_cpu_fallback_on_mixed_gguf_reserve_rows_is_exact(gguf_boot):
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.formats import gguf_types as gt
    from flliper.srt.expfmt.kernel_impl.gguf_cpu import expert_forward, rows_from_projections
    from flliper.srt.formhp_construct import Avx2CpuEngine, ColdWavePrefill, CpuWaveExecutor
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as ctier

    if not k.cpu_has_avx2():
        pytest.skip("host without AVX2")
    g = torch.Generator().manual_seed(7)

    def proj(t, r, c):  # fp16 scales of small magnitude: finite results, comparable to the reference
        w = torch.randint(0, 256, (r, gt.row_bytes(t, c)), dtype=torch.uint8, generator=g)
        return fg._projection(w, t)

    def expert(l):
        a, b, c = TYPES[l]
        return rows_from_projections(proj(a, I, H), proj(b, I, H), proj(c, H, I))

    E_CPU, E_HOST, L = 2, 4, len(TYPES)
    cpu = {l: [expert(l) for _ in range(E_CPU)] for l in range(L)}
    tables = types.SimpleNamespace(
        tier_of=np.array([[ke.TIER_HOST] * E_HOST + [ke.TIER_CPU] * E_CPU] * L, np.uint8),
        slot_of=np.array([[*range(E_HOST)] + [-1] * E_CPU] * L, np.int16),
        cpu_row=np.array([[-1] * E_HOST + [*range(E_CPU)]] * L, np.int32), num_layers=L)
    ke.append_reserve_rows(cpu, tables)
    for l in range(L):
        for j, e in enumerate(cpu[l]):
            if getattr(e, "_reserve", False) and j % 2 == 0:  # a demotion filled it
                src = expert(l)
                e.gu.copy_(src.gu)
                e.down.copy_(src.down)
                e._filled = True
    kern = k.tier_kernel()
    assert kern == k.KERNEL_EXT
    with ctier.CpuTier(threads_per_ccd=2, knobs={"kernel": kern}) as tier:
        eng = Avx2CpuEngine(cpu, pool=tier, direct=True)
        for l, arena in eng.arenas.items():  # what the C side derives from the format word == the row's own bytes
            for e in arena:
                assert e.types == TYPES[l]
                assert e.n_ff * (gt.row_bytes(e.tg, H) + gt.row_bytes(e.tu, H)) == e.gu.numel()
                assert e.n_embd * gt.row_bytes(e.td, I) == e.down.numel()
        cold = ColdWavePrefill(CpuWaveExecutor(eng), expert_bytes=int(cpu[0][0].nbytes()))
        T, K = 48, 4
        for l in range(L):
            n = len(eng.arenas[l])
            slots = torch.randint(-1, n, (T, K), generator=g, dtype=torch.int64)
            w = torch.rand((T, K), generator=g)
            x = (torch.randn((T, H), generator=g) * 0.1).to(torch.bfloat16)
            out = cold(l, x, slots, w)
            assert eng.stats()["errors"] == 0
            for t in (0, T // 2, T - 1):
                ref = torch.zeros(H)
                for j in range(K):
                    r = int(slots[t, j])
                    if r >= 0:
                        ref += float(w[t, j]) * expert_forward(eng.arenas[l][r], x[t:t + 1].float())[0]
                fin = torch.isfinite(ref)
                assert torch.allclose(out[t][fin], ref[fin], rtol=1e-4, atol=1e-3)
