# SPDX-License-Identifier: Apache-2.0
"""formhp-awqpf-1031: the AWQ prefill roots after formb225 (boot_..._dkrnfawq..._133928 vs NVFP4 boot_..._dkrnfnvfp4..._142155).

1. ``formhp_kv_elastic.fill_mover`` answered None for a mover on the format's device converters (``fdev``, ``mode`` stays "cpu"):
   every KV grow / chunk room then had the host converters' budget of 16 conversions per change ("layer 0: 42 host expert(s) found
   no CPU row (standby or free)" -> the PF58 prompt in 2176-row chunks, NVFP4 10752) and the KV-AHEAD copy-down / fill ran per
   expert on the host converters ("FORMHP-KV-AHEAD copy rows=1 ... ms=351.8 gbps=0.01"). Now a card mover is either kind; the
   mover methods those paths call (slots_to_cpu / slots_to_cpu_into / cpu_to_marlin_stacked + block_write_rows) give the bytes of
   the per-expert reference.
2. The load helpers ``pack_bitstream`` / ``unpack_int32_cols`` went through bit planes (~17 ms per 640x2560 projection): the room
   RAM copy's checkpoint path cost 120-165 ms per AWQ expert ("FORMHP-ROOM-RAM-COPY ... ms_per_expert=165.58 ... src_ckpt=385"),
   the first boot's CPU placement 489 s. The byte-wise path gives the same bytes.

Plain pytest, CPU only, never -n.
"""

from __future__ import annotations

import os
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402

AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")   # cyankiwi Qwen3.8-Flash-Next AWQ
GPTQ = FormatDescriptor("int-sym", 4, 128, "bfloat16", "ct-pack-quantized")
H, I, N = 512, 256, 5


@pytest.fixture(autouse=True)
def _grouped_blk_way(monkeypatch):
    """formhp-awqway-1031: this file pins the group formats' grouped-blk way (the format's own device converters over grouped-blk rows)
    -- since the NVFP4 way is the default for the 4-bit integer descriptors, that way is FLLIPER_FORMHP_GROUPED_NVFP4WAY=0 (Notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_GROUPED_NVFP4WAY", "0")


# ---- 1. fill_mover takes the format's device converters -------------------------------------------------------------------
def _store(mv):
    return types.SimpleNamespace(mover=mv)


def test_fill_mover_gate():
    gpu = types.SimpleNamespace(mode="gpu", fdev=None, cpu_to_marlin_stacked=lambda ex: None)
    fdev = types.SimpleNamespace(mode="cpu", fdev=torch.device("cpu"), cpu_to_marlin_stacked=lambda ex: None)
    host = types.SimpleNamespace(mode="cpu", fdev=None, cpu_to_marlin_stacked=lambda ex: None)
    bare = types.SimpleNamespace(mode="cpu", fdev=torch.device("cpu"))
    assert KE.fill_mover(_store(gpu)) is gpu           # NVFP4 layout kernels: unchanged
    assert KE.fill_mover(_store(fdev)) is fdev         # the format's device converters: a card mover now
    assert KE.fill_mover(_store(host)) is None         # per-expert host converters: the old staged refill
    assert KE.fill_mover(_store(bare)) is None
    assert KE.fill_mover(_store(None)) is None
    assert KE.grow_convert_budget(KE.fill_mover(_store(fdev)), 16) == 1 << 30
    assert KE.grow_convert_budget(KE.fill_mover(_store(host)), 16) == 16


def test_fill_mover_notaus(monkeypatch):
    fdev = types.SimpleNamespace(mode="cpu", fdev=torch.device("cpu"), cpu_to_marlin_stacked=lambda ex: None)
    gpu = types.SimpleNamespace(mode="gpu", fdev=None, cpu_to_marlin_stacked=lambda ex: None)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FILL_FMT_DEVICE", "0")
    assert KE.fill_mover(_store(fdev)) is None
    assert KE.fill_mover(_store(gpu)) is gpu           # the Notaus never touches the NVFP4 path


def test_formb225_chunk_room_victims_no_longer_short():
    """The plan of formb225's refused chunk room (layer 0: 42 victims without a CPU copy, 16 conversions allowed) is short with
    the host converters' budget and complete with a card mover's."""
    E, host_n, k_new, n_rows = 128, 99, 57, 300
    tier = KE.np.full(E, KE.TIER_CPU, dtype=KE.np.int8)
    tier[:host_n] = KE.TIER_HOST
    slot = KE.np.full(E, KE.NO_SLOT, dtype=KE.np.int32)
    slot[:host_n] = KE.np.arange(host_n)
    cpu_row = KE.np.full(E, KE.NO_ROW, dtype=KE.np.int32)
    cpu_row[host_n:] = KE.np.arange(E - host_n)
    heat = KE.np.arange(E, dtype=KE.np.float64)
    fdev = types.SimpleNamespace(mode="cpu", fdev=torch.device("cpu"), cpu_to_marlin_stacked=lambda ex: None)
    old = KE.plan_layer_shrink(tier, slot, cpu_row, heat, k_new, {}, n_rows, max_convert=KE.grow_convert_budget(None, 16))
    new = KE.plan_layer_shrink(tier, slot, cpu_row, heat, k_new, {}, n_rows,
                               max_convert=KE.grow_convert_budget(KE.fill_mover(_store(fdev)), 16))
    assert old.short >= host_n - k_new - 16 > 0 and len(old.convert) == 16
    assert new.short == 0 and len(new.convert) == host_n - k_new


@pytest.mark.parametrize("d", [AWQ, GPTQ], ids=[AWQ.key, GPTQ.key])
def test_card_mover_methods_on_fdev_give_reference_bytes(d):
    """What the KV-elastic paths call on a card mover, on the format's device converters (CPU device here): the grow / copy-down
    (slots_to_cpu, slots_to_cpu_into) land the per-expert reference rows, the fill (cpu_to_marlin_stacked + block_write_rows)
    lands the reference arena bytes in the slots."""
    from flliper.srt.expfmt import entry as EN
    from flliper.srt.expfmt.formats import grouped as G
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    fmt = G.make_entry(d)
    prev = EN.current()
    EN.set_current(fmt)
    try:
        g = torch.Generator().manual_seed(41)
        ex = [(gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, H, I, g)) for _ in range(N)]
        blk = mg.native_to_marlin(d, ex, torch.bfloat16)
        rows_ref = [gc.cpu_rows(d, *e) for e in ex]
        mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2)
        assert mv.mode == "cpu" and mv.fdev is not None
        assert KE.fill_mover(_store(mv)) is mv
        slots = [3, 0, 4]
        got = mv.slots_to_cpu(blk, slots)
        for s, r in zip(slots, got):
            assert torch.equal(r.gu.reshape(-1), rows_ref[s].gu.reshape(-1)) and torch.equal(r.down.reshape(-1), rows_ref[s].down.reshape(-1))
        sunk = {}
        mv.slots_to_cpu_into(blk, slots, lambda i, r: sunk.__setitem__(i, (r.gu.clone(), r.down.clone())))
        for i, s in enumerate(slots):
            assert torch.equal(sunk[i][0].reshape(-1), rows_ref[s].gu.reshape(-1))
        # the fill: CPU rows -> stacked arena fields -> slots of a zeroed copy of the block
        dst = mg.native_to_marlin(d, ex, torch.bfloat16)
        for f in dst.fields():
            getattr(dst, f).zero_()
        fields, exact = mv.cpu_to_marlin_stacked([rows_ref[s] for s in slots])
        assert sc.block_write_rows(dst, slots, fields, exact)
        for f in blk.fields():
            a, b = getattr(dst, f)[slots], getattr(blk, f)[slots]
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), f
        mv.disable_gpu("test")
        assert KE.fill_mover(_store(mv)) is None       # a failed fdev self-check falls back to the host converters
    finally:
        EN.set_current(prev)
