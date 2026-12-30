# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 S1, CPU only): the Mistral Form B host's expert arena is born with VA headroom -- the first stage of lending the decode-idle
posts of the 5090 as expert rows (switch FLLIPER_FORMHP_LEND_ROWS, default ON).

Device (H 160a929921, boot_..._1221_161020 / 172047): FORMHP-VRAMLEDGER BRACH card=0 phase=decode free=5749 = floor 400 + peak-booked posts not in use
<= 4494 (prefill pass (fixed: no lender) 3058, allocator cache 1044, swap staging 256, sampling verify 136) + room lent and held 0 + UNEXPLAINED 855.
Why the existing surplus path (formhp-surplus-1109) never ran there:
  * formhp_va_head.rows_for needed formhp_kv_elastic.armed() -- group D (FLLIPER_PDFLIP_GROUP), which the Mistral form does not run;
  * quant_supported knew only the ModelOpt NVFP4 configs -- the Mistral experts are ``_Ml5ExpertQuant`` (MXFP4 on Marlin, compressed-tensors scheme);
  * the MXFP4 scheme never unmapped a tail; models.mistral_large_5 built its tier modules without the headroom scope.
(The span map itself -- the patched memory-saver hook -- is S1a: one probe boot with --enable-memory-saver; without it rows_for stays 0.)
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_va_head as VAH

MIB = 1 << 20
LAYERS = 28
ROW_MIB = 3.2                       # one expert of one Mistral layer (expert space 14082 MiB / 4390 expert-layers)


def _boot(slots=157, experts=512):
    posts = types.SimpleNamespace(kv_top_booked_bytes=0)
    geo = types.SimpleNamespace(bytes_of=lambda l: int(ROW_MIB * MIB))
    return types.SimpleNamespace(plan=types.SimpleNamespace(posts=posts), inputs=types.SimpleNamespace(geometry=geo), num_layers=LAYERS,
                                 num_experts=experts, slots_of=lambda role, layer=None: slots)


@pytest.fixture
def mistral_host(monkeypatch):
    """The Mistral Form B host: NO armed K/V ladder (no group D), a span map present (the S1a boot with the memory saver)."""
    import flliper.srt.formhp_construct as fc
    from flliper.srt.pdflip import d_seat_vram as V

    boot = _boot()
    monkeypatch.setattr(fc, "get_process_boot", lambda: (boot, "host"))
    monkeypatch.setattr(ke, "armed", lambda env=None: False)
    monkeypatch.setattr(ke, "host_process", lambda: True)
    monkeypatch.setattr(V, "tms", lambda: types.SimpleNamespace(available=True))
    monkeypatch.setattr(VAH, "_ROWS_CACHE", {})
    monkeypatch.setattr(VAH, "_OFF_SAID", {})
    monkeypatch.setitem(VAH._DISARMED, "why", None)
    for k in ("FLLIPER_FORMHP_VA_HEADROOM", "FLLIPER_FORMHP_VA_HEADROOM_MIB", "FLLIPER_FORMHP_VA_HEADROOM_MAX_ROWS", VAH.ENV_LEND_ROWS,
              "FLLIPER_FORMHP_LEND_ROWS_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    from flliper.srt import formhp_lend_vmm as LV

    LV.reset_for_tests()                                                     # the backend is decided once a process: every test decides anew
    monkeypatch.setattr(LV, "_vmm_available", lambda: (False, "test: no VMM card"))
    yield boot
    LV.reset_for_tests()


def _ml5_quant():
    from flliper.srt.models.mistral_large_5 import _Ml5ExpertQuant

    return _Ml5ExpertQuant()


def test_the_mistral_host_gets_headroom_rows_without_the_kv_ladder(mistral_host):
    """MUTANT (the old gate ``not _fke.armed()``): 0 rows on the Mistral host -- the surplus path never ran on the 5090 of this form."""
    assert VAH.lend_rows_on() is True                                        # default ON
    h = VAH.rows_for(3, _ml5_quant(), prefix="model.layers.3.mlp.experts")
    # 16 GiB of virtual rows over one level (28 x 3.2 MiB) -> 183 rows, bounded by the experts a layer has (512 - 157)
    assert h == min(-(-(VAH.extra_mib() * MIB) // (LAYERS * int(ROW_MIB * MIB))), 512 - 157) and h >= 34


def test_the_lend_rows_switch_off_and_the_missing_span_map_give_no_headroom(mistral_host, monkeypatch):
    from flliper.srt.pdflip import d_seat_vram as V

    monkeypatch.setenv(VAH.ENV_LEND_ROWS, "0")
    assert VAH.rows_for(3, _ml5_quant(), prefix="model.layers.3.mlp.experts") == 0      # no ladder, no lend rows: as booked
    monkeypatch.delenv(VAH.ENV_LEND_ROWS)
    monkeypatch.setattr(VAH, "_ROWS_CACHE", {})
    monkeypatch.setattr(V, "tms", lambda: types.SimpleNamespace(available=False))
    from flliper.srt import formhp_lend_vmm as LV

    LV.reset_for_tests()                                                     # no span map and (this stand-in) no VMM card: no backend
    assert VAH.rows_for(3, _ml5_quant(), prefix="model.layers.3.mlp.experts") == 0      # today's Mistral boot: no hook, no span map -> never a mapped tail


def test_the_ml5_expert_quant_is_supported_and_others_stay_refused():
    assert VAH.quant_supported(_ml5_quant()) is True
    assert VAH.quant_supported(types.SimpleNamespace(get_name=lambda: "something-else")) is False
    assert VAH.quant_supported(types.SimpleNamespace()) is False


def _layer(va_rows=0, tier=False):
    layer = torch.nn.Module()
    layer._formhp_va_rows = va_rows
    layer._formhp_tier_module = tier
    return layer


def test_the_mxfp4_scheme_unmaps_the_tail_of_its_four_big_fields(monkeypatch):
    """MUTANT (the scheme without the k48 block): the H tail rows stay MAPPED -- 183 rows x 3.2 MiB a layer, the OOM direction."""
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import CompressedTensorsW4A16Mxfp4MoE

    seen = []
    monkeypatch.setattr(VAH, "unmap_module_tails", lambda layer, fields, h, spans=None: seen.append((tuple(f.shape for f in fields), h)) or True)
    layer = _layer(va_rows=5)
    CompressedTensorsW4A16Mxfp4MoE().create_weights(layer, num_experts=12, hidden_size=64, intermediate_size_per_partition=64, params_dtype=torch.bfloat16)
    assert seen == [((tuple(layer.w13_weight_packed.shape), tuple(layer.w2_weight_packed.shape), tuple(layer.w13_weight_scale.shape),
                      tuple(layer.w2_weight_scale.shape)), 5)]
    assert all(s[0] == 12 for s in seen[0][0])                               # slots + H rows: the module is born whole, the tail without pages
    seen.clear()
    CompressedTensorsW4A16Mxfp4MoE().create_weights(_layer(va_rows=0), num_experts=12, hidden_size=64, intermediate_size_per_partition=64,
                                                    params_dtype=torch.bfloat16)
    assert seen == []                                                        # no headroom: nothing to unmap


def test_a_born_arena_disarms_instead_of_unmapping(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_direct as fsd
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import CompressedTensorsW4A16Mxfp4MoE

    monkeypatch.setitem(VAH._DISARMED, "why", None)
    seen = []
    monkeypatch.setattr(VAH, "unmap_module_tails", lambda *a, **k: seen.append(1) or True)

    def born(layer, specs, host_staged=False):
        return {name: torch.empty(shape, dtype=dt) for name, shape, dt in specs}

    monkeypatch.setattr(fsd, "born_for_create", born)
    CompressedTensorsW4A16Mxfp4MoE().create_weights(_layer(va_rows=4, tier=True), num_experts=12, hidden_size=64, intermediate_size_per_partition=64,
                                                    params_dtype=torch.bfloat16)
    assert seen == [] and VAH.disarmed() and "born VMM arena" in VAH.disarmed()
    monkeypatch.setitem(VAH._DISARMED, "why", None)


def test_the_host_tier_module_is_built_with_plan_rows_plus_headroom(monkeypatch):
    """models.mistral_large_5.formb_tier_rows: the host adds H (qwen2_moe's seam); a peer never does."""
    import flliper.srt.formhp_construct as fc
    from flliper.srt.models import mistral_large_5 as M

    monkeypatch.setattr(fc, "local_expert_count", lambda n, layer_id=None: 157)
    asked = []
    monkeypatch.setattr(VAH, "rows_for", lambda layer, q=None, prefix=None: asked.append((layer, q.get_name(), prefix)) or 183)
    n, h, q = M.formb_tier_rows(7, 512, True)
    assert (n, h, q.get_name()) == (157, 183, VAH.ML5_EXPERT_QUANT) and asked == [(7, VAH.ML5_EXPERT_QUANT, "model.layers.7.mlp.experts")]
    asked.clear()
    assert M.formb_tier_rows(7, 512, False)[:2] == (157, 0) and asked == []
