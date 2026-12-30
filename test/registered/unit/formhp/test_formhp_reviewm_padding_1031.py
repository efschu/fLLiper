# SPDX-License-Identifier: Apache-2.0
"""formhp-reviewm-1031 (M3): the grouped small-field arenas' padding is a named, computed post of the host card's plan and ledger -- CPU only."""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_vram_ledger as vl
from flliper.srt.expfmt.descriptor import FormatDescriptor
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

G = 2 << 20
AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")
SYM = FormatDescriptor("int-sym", 4, 128, "bfloat16", "ct-pack-quantized")
NVF = FormatDescriptor("fp4-e2m1", 4, 16, "float8_e4m3fn", "ct-pack-quantized")
GEO = types.SimpleNamespace(hidden=2048, moe_intermediate=576, num_experts=128, num_layers=40)


def _expected(h, i, ne, gs, zp):
    """independent of group_padding_for: the create_weights shapes by hand"""
    ng13, ng2 = h // gs, i // gs
    sp = [("w13_weight_scale", (ne, ng13, 2 * i), torch.bfloat16), ("w2_weight_scale", (ne, ng2, h), torch.bfloat16)]
    if zp:
        sp += [("w13_weight_zero_point", (ne, ng13, 2 * i // 8), torch.int32), ("w2_weight_zero_point", (ne, ng2, h // 8), torch.int32)]
    return [x for x in sp if ke.spec_bytes(x[1], x[2]) < ke.OWN_SEGMENT_MIN_BYTES]


def test_padding_is_computed_from_group_layout_of_the_loaders_fields():
    sp = _expected(2048, 576, 128, 32, True)
    offs, total = ke.group_layout(sp, G)
    payload = sum(nb for _o, nb in offs.values())
    r = ke.group_padding_for(AWQ, GEO, G)
    assert r is not None and r["fields"] == [a for a, _s, _d in sp]
    assert r["per_layer_padding_bytes"] == total - payload > 0
    assert r["per_layer_alloc_bytes"] == total and r["per_layer_payload_bytes"] == payload
    assert r["padding_bytes"] == (total - payload) * GEO.num_layers and r["layers"] == 40
    # the padding is what group_alloc really leaves unused: the field offsets are the granule-aligned ones of that layout
    ends = sorted((o + nb) for o, nb in offs.values())
    assert total >= ends[-1] and all(o % G == 0 for o, _nb in offs.values())


def test_loader_and_planner_share_one_field_definition():
    sp = ke.small_field_specs(128, 64, 18, 2048, 576, sym=False, packed_factor=8, params_dtype=torch.bfloat16)
    assert sp == _expected(2048, 576, 128, 32, True)
    assert ke.small_field_specs(128, 64, 18, 2048, 576, sym=True, packed_factor=8, params_dtype=torch.bfloat16) == _expected(2048, 576, 128, 32, False)


def test_no_grouped_arena_no_padding(monkeypatch):
    assert ke.group_padding_for(NVF, GEO, G) is None          # not an integer group format: group_alloc is not used
    assert ke.group_padding_for(None, GEO, G) is None
    tiny = types.SimpleNamespace(hidden=256, moe_intermediate=128, num_experts=8, num_layers=4)
    assert ke.group_padding_for(AWQ, tiny, G) is None          # fields together under 10 MiB: the stock path
    monkeypatch.setenv("FLLIPER_FORMHP_KV_GROUP", "0")
    assert ke.group_padding_for(AWQ, GEO, G) is None


def test_ledger_books_the_padding_as_a_named_resident_host_post(monkeypatch, caplog):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt import formhp_model_geometry as fmg

    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(descriptor=AWQ))
    monkeypatch.setattr(fmg, "boot_geometry", lambda: GEO)
    r = ke.group_padding_for(AWQ, GEO)
    want = -(-r["padding_bytes"] // (1 << 20))
    with caplog.at_level(logging.INFO, logger=vl.logger.name):
        items = vl.host_side_items_mib(355)
    assert items[vl.GROUP_PADDING_ITEM] == want > 0
    assert any("FORMHP-GROUP-PADDING booked_mib=%d" % want in m.getMessage() for m in caplog.records)
    cb = vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0,
                        remainder_note="", side_mib=items)
    assert abs(cb.extra_terms_gib()[vl.GROUP_PADDING_ITEM] - want / 1024.0) < 1e-9   # a plan post of the host card
    others = {k: v for k, v in items.items() if k != vl.GROUP_PADDING_ITEM}
    cb2 = vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0,
                         remainder_note="", side_mib=others)
    assert cb.pool_holdback_mib() == cb2.pool_holdback_mib()   # resident, not held back a second time
    assert cb.runtime_line_mib() == cb2.runtime_line_mib()


def test_peers_and_other_formats_carry_no_padding_item(monkeypatch):
    from flliper.srt import formhp_expert_format as ef

    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(descriptor=NVF))
    assert vl.GROUP_PADDING_ITEM not in vl.host_side_items_mib(355)
    assert vl.group_padding_book_mib() == 0
