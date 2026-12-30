# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 way B, CPU only): the host's expert arena with VA headroom on its OWN VMM reservation (formhp_lend_vmm) -- no memory-saver hook.

S1a A/B (e1f209f1cc): with the patched torch_memory_saver hook preloaded and --enable-memory-saver, CXXWARM's engine/python identity broke WITH
and WITHOUT the headroom (bs3 out tokens bs5 next_token_logits_buffer row 5). Way B takes Basalt's segmented expert arena
(src/core/expert_cache.cpp:171-342: one reserved range, the boot part backed, an elastic tail mapped / unmapped) on this tree's V100 lend arena
(layers/moe/formhp_arena_vmm.alloc_layer_fields: one reservation per field, granule chunks, one 0xFF replacement page).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch

from flliper.srt import formhp_lend_vmm as LV

MIB = 1 << 20


class _VF:
    """A VmmFields stand-in: records the claims / releases (field-relative byte spans), refuses a claim above ``cap_bytes`` of backed bytes."""

    def __init__(self, cap_bytes=None):
        self.claims, self.releases, self.cap = [], [], cap_bytes
        self.backed = 0

    def claim(self, f, lo, hi):
        if self.cap is not None and self.backed + (hi - lo) > self.cap:
            raise RuntimeError("ArenaCommitRefused: CUDA_ERROR_OUT_OF_MEMORY")
        self.claims.append((f, lo, hi))
        self.backed += hi - lo
        return hi - lo

    def release_many(self, spans, fence=None):
        self.releases.append(list(spans))
        self.backed -= sum(hi - lo for _f, lo, hi in spans)
        return 0

    def committed_bytes(self):
        return self.backed

    def experts_bytes(self):
        return self.backed

    def close(self):
        pass


def _arena(cap=None):
    # 2 layers with boot rows 10 / 8 and headroom 6 / 6; two fields of 4 / 2 bytes a row; layer 1 behind layer 0 in each field
    vf = _VF(cap)
    off = {"w13": {0: 0, 1: 16 * 4}, "s13": {0: 0, 1: 16 * 2}}
    return vf, LV.VmmLendArena(vf, [0, 1], {0: 10, 1: 8}, {0: 6, 1: 6}, {"w13": 4, "s13": 2}, off, ptrs={"w13": {0: 1000, 1: 2000}})


def test_the_rows_follow_the_level_above_the_boot_rows_uniformly():
    _vf, a = _arena()
    assert (a.slots_boot, a.k_max, a.rows_on) == (10, 16, 10)
    assert a.rows_of(0, 10) == 10 and a.rows_of(1, 10) == 8           # the boot level: each layer its own boot rows
    assert a.rows_of(0, 13) == 13 and a.rows_of(1, 13) == 11          # +3 levels: +3 rows in EVERY layer
    assert a.rows_of(1, 99) == 14 and a.rows_of(0, 5) == 10           # never above the headroom, never below the boot rows


def test_a_grow_claims_the_new_rows_of_every_layer_and_field_and_a_shrink_releases_them():
    vf, a = _arena()
    assert a.set_rows(12) == 0 and a.rows_on == 12 and a.mapped_rows(1) == 10
    # one claim per LEVEL (k48 (i) c: a partial give-back releases whole levels -- test_formhp_k48_lend_granule_1221)
    assert sorted(vf.claims) == sorted([("w13", 40, 44), ("s13", 20, 22), ("w13", 44, 48), ("s13", 22, 24),
                                        ("w13", 96, 100), ("s13", 48, 50), ("w13", 100, 104), ("s13", 50, 52)])
    assert a.set_rows(10) == 0 and a.rows_on == 10
    assert sorted(vf.releases[0]) == sorted(vf.claims)                 # exactly what the grow backed goes back to the replacement page


def test_a_refused_grow_keeps_nothing_mapped():
    vf, a = _arena(cap=10)                                             # the card backs 10 bytes: the second span of the grow is refused
    assert a.set_rows(12) == 2 and a.rows_on == 10 and a.stats["refused"] == 1
    assert vf.backed == 0 and vf.releases                              # the claims of the refused grow went back


def test_the_mapped_slot_bound_of_a_host_block_follows_the_lend_arena(monkeypatch):
    """formhp_exprec.mapped_slots: without the K/V ladder's executor the lend arena bounds a host block (a kernel reading every slot never reads the
    replacement page's 0xFF rows as experts). MUTANT (the old code): num_experts = slots + H."""
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_lend_rows as LR
    from flliper.srt.layers.moe import formhp_exprec as XP

    _vf, a = _arena()
    monkeypatch.setattr(ke, "installed", lambda: None)
    monkeypatch.setattr(LR, "installed", lambda: types.SimpleNamespace(arena=a))
    monkeypatch.setattr(XP, "_ARENA_LAYER_OF", {})

    class _W:
        is_cuda = True

        def __init__(self, p):
            self.p = p

        def data_ptr(self):
            return self.p

    blk = types.SimpleNamespace(num_experts=16, w13=_W(2000))
    assert XP.mapped_slots(blk) == 8                                   # layer 1: its 8 boot rows of 14
    a.rows_on = 12
    assert XP.mapped_slots(blk) == 10


def test_the_backend_is_the_span_map_with_the_hook_else_the_vmm_arena(monkeypatch):
    LV.reset_for_tests()
    monkeypatch.delenv(LV.ENV_BACKEND, raising=False)
    monkeypatch.setattr(LV, "_tms_available", lambda: False)
    monkeypatch.setattr(LV, "_vmm_available", lambda: (True, "attr vmm=1"))
    assert LV.backend() == "vmm"
    LV.reset_for_tests()
    monkeypatch.setattr(LV, "_tms_available", lambda: True)
    assert LV.backend() == "tms"
    LV.reset_for_tests()
    monkeypatch.setenv(LV.ENV_BACKEND, "off")
    assert LV.backend() == ""
    LV.reset_for_tests()


def test_alloc_claims_the_boot_rows_and_hands_out_views_or_says_off(monkeypatch):
    from flliper.srt.layers.moe import formhp_arena_vmm as AV

    LV.reset_for_tests()
    vf = _VF()

    def alloc(dev, specs, n, layers, log=print, **kw):
        out = {f: {l: torch.zeros((n[l],) + tuple(shape), dtype=dtype) for l in layers} for f, (shape, dtype, _fill) in specs.items()}
        return vf, out, "registered"

    monkeypatch.setattr(AV, "alloc_layer_fields", alloc)
    views = LV.alloc_host_fields("cpu", [0, 1], {0: 3, 1: 2}, {0: 2, 1: 2}, {"w13": ((2, 2), torch.uint8)})
    assert tuple(views[0]["w13"].shape) == (5, 2, 2) and tuple(views[1]["w13"].shape) == (4, 2, 2)
    assert vf.claims == [("w13", 0, 12), ("w13", 20, 28)]               # the boot rows only: 3 and 2 rows of 4 bytes, layer 1 behind layer 0's 5 rows
    assert LV.arena() is not None and LV.arena().rows_on == 3
    LV.reset_for_tests()
    monkeypatch.setattr(AV, "alloc_layer_fields", lambda *a, **k: (None, None, "attr vmm=0"))
    assert LV.alloc_host_fields("cpu", [0], {0: 3}, {0: 2}, {"w13": ((2, 2), torch.uint8)}) is None and LV.arena() is None
    LV.reset_for_tests()


def test_the_mxfp4_scheme_takes_the_vmm_views_registers_the_tail_and_unmaps_nothing(monkeypatch):
    from flliper.srt import formhp_va_head as VAH
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import CompressedTensorsW4A16Mxfp4MoE

    unmapped = []
    monkeypatch.setattr(VAH, "unmap_module_tails", lambda *a, **k: unmapped.append(1) or True)
    monkeypatch.setitem(VAH._DISARMED, "why", None)
    E, I, H = 12, 64, 64
    views = {"w13": torch.zeros((E, I, H // 2), dtype=torch.uint8), "w2": torch.zeros((E, H, I // 2), dtype=torch.uint8),
             "s13": torch.zeros((E, I, H // 32), dtype=torch.uint8), "s2": torch.zeros((E, H, I // 32), dtype=torch.uint8)}
    layer = torch.nn.Module()
    layer._formhp_tier_module, layer._formhp_va_rows = True, 4
    layer.moe_runner_config = types.SimpleNamespace(is_gated=False)
    with LV.views_scope(views):
        CompressedTensorsW4A16Mxfp4MoE().create_weights(layer, num_experts=E, hidden_size=H, intermediate_size_per_partition=I, params_dtype=torch.bfloat16)
    assert layer.w13_weight_packed.data.data_ptr() == views["w13"].data_ptr() and layer.w2_weight_packed.data.data_ptr() == views["w2"].data_ptr()
    assert layer.w13_weight_scale.data.data_ptr() == views["s13"].data_ptr() and layer.w2_weight_scale.data.data_ptr() == views["s2"].data_ptr()
    assert unmapped == [] and VAH.disarmed() is None
    assert VAH.tail_rows_at(views["w13"].data_ptr()) == 4
    bad = dict(views, w2=torch.zeros((E + 1, H, I // 2), dtype=torch.uint8))
    layer2 = torch.nn.Module()
    layer2._formhp_tier_module, layer2._formhp_va_rows = True, 4
    layer2.moe_runner_config = types.SimpleNamespace(is_gated=False)
    with LV.views_scope(bad), pytest.raises(ValueError, match="FORMHP-LEND-VMM"):
        CompressedTensorsW4A16Mxfp4MoE().create_weights(layer2, num_experts=E, hidden_size=H, intermediate_size_per_partition=I, params_dtype=torch.bfloat16)


def test_rows_for_gives_vmm_headroom_only_without_the_kv_ladder(monkeypatch):
    import flliper.srt.formhp_construct as fc
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_va_head as VAH
    from flliper.srt.models.mistral_large_5 import _Ml5ExpertQuant

    boot = types.SimpleNamespace(plan=types.SimpleNamespace(posts=types.SimpleNamespace(kv_top_booked_bytes=0)),
                                 inputs=types.SimpleNamespace(geometry=types.SimpleNamespace(bytes_of=lambda l: int(3.2 * MIB))), num_layers=28, num_experts=512,
                                 slots_of=lambda role, layer=None: 157)
    monkeypatch.setattr(fc, "get_process_boot", lambda: (boot, "host"))
    monkeypatch.setattr(ke, "host_process", lambda: True)
    monkeypatch.setattr(VAH, "_ROWS_CACHE", {})
    monkeypatch.setitem(VAH._DISARMED, "why", None)
    monkeypatch.setattr(LV, "backend", lambda: "vmm")
    monkeypatch.setattr(ke, "armed", lambda env=None: False)
    assert VAH.rows_for(3, _Ml5ExpertQuant(), prefix="model.layers.3.mlp.experts") > 0
    monkeypatch.setattr(VAH, "_ROWS_CACHE", {})
    monkeypatch.setattr(ke, "armed", lambda env=None: True)            # a ladder boot needs the span map: the VMM arena is not its form
    assert VAH.rows_for(3, _Ml5ExpertQuant(), prefix="model.layers.3.mlp.experts") == 0
