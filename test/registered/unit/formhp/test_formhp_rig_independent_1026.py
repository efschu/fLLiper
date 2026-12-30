# SPDX-License-Identifier: Apache-2.0
"""formhp-planer-rig-1026: the Form B plan works for any rig and any checkpoint of the family, with no code change.

Finding 26.10.
 Two fictive rigs (other VRAM sizes) with two fictive checkpoints (other hidden,
experts, layers, mix geometry) give plausible and different plans; every number comes from the checkpoint, the cards or a
boot measurement of that rig -- and a number measured on the project rig is a named seed anywhere else."""

from __future__ import annotations

import json
import pathlib
import struct

import pytest

from flliper.srt import formhp_boot_measure as fbm
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_model_geometry as fmg
from flliper.srt import formhp_plan as fp


def _config(hidden: int, layers: int, experts: int, top_k: int, inter: int, hc: int, lowrank: int, kv_heads: int):
    return {"architectures": ["Qwen4ExpForConditionalGeneration"], "text_config": {
        "hidden_size": hidden, "num_hidden_layers": layers, "full_attention_interval": 4,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * (layers // 4),
        "num_experts": experts, "num_experts_per_tok": top_k, "moe_intermediate_size": inter,
        "hc_count": hc, "hc_lowrank": lowrank, "dtype": "bfloat16", "num_attention_heads": 16,
        "num_key_value_heads": kv_heads, "head_dim": 128, "indexer_kv_heads": 1, "indexer_head_dim": 64,
        "linear_num_key_heads": 8, "linear_num_value_heads": 16, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32"}}


def _checkpoint(dest: pathlib.Path, cfg: dict) -> str:
    """Header-only safetensors: the routed experts of every MoE layer as NVFP4 (packed U8 + F8 block scales + F32 scalars)
    and a BF16 embed / lm_head, enough for the plan's header reads."""
    t = cfg["text_config"]
    h, i, e, n = t["hidden_size"], t["moe_intermediate_size"], t["num_experts"], t["num_hidden_layers"]
    rows = []
    for layer in range(n):
        for x in range(e):
            p = f"model.language_model.layers.{layer}.mlp.experts.{x}."
            rows += [(p + "gate_proj.weight", "U8", [i, h // 2]), (p + "up_proj.weight", "U8", [i, h // 2]),
                     (p + "down_proj.weight", "U8", [h, i // 2]),
                     (p + "gate_proj.weight_scale", "F8_E4M3", [i, h // 16]),
                     (p + "up_proj.weight_scale", "F8_E4M3", [i, h // 16]),
                     (p + "down_proj.weight_scale", "F8_E4M3", [h, i // 16])]
    rows += [("model.language_model.embed_tokens.weight", "BF16", [32000, h]), ("lm_head.weight", "BF16", [32000, h])]
    header = {name: {"dtype": dt, "shape": shape, "data_offsets": [0, 0]} for name, dt, shape in rows}
    blob = json.dumps(header, separators=(",", ":")).encode()
    (dest / "model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob)
    (dest / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {
        name: "model.safetensors" for name, _, _ in rows}}))
    (dest / "config.json").write_text(json.dumps(cfg))
    return str(dest)


SMALL = _config(hidden=2048, layers=32, experts=512, top_k=8, inter=2048, hc=4, lowrank=256, kv_heads=2)
BIG = _config(hidden=3072, layers=24, experts=512, top_k=6, inter=1536, hc=2, lowrank=384, kv_heads=4)
RIG_A = (24576, 16384, 16384)  # a 24 GB host card + two 16 GB peers
RIG_B = (49152, 24576, 24576)  # a 48 GB host card + two 24 GB peers


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    """Both fictive checkpoints, written once (header-only, ~100k expert tensors each)."""
    s, b = tmp_path_factory.mktemp("small"), tmp_path_factory.mktemp("big")
    return {"small": _checkpoint(s, SMALL), "big": _checkpoint(b, BIG)}


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_BOOT_MEASURE_FILE", str(tmp_path / "measure.json"))
    for k in ("FLLIPER_FORMHP_KV_ELASTIC", "FLLIPER_FORMHP", "FLLIPER_FORMHP_ALLOC_CACHE_LOGS"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True)
def _boot_geometry_restored():
    """``solve_boot_plan`` sets the PROCESS-WIDE boot geometry (formhp_model_geometry.set_boot_geometry: the fictive checkpoints' hidden / intermediate size). Left standing it
    prices every later test of the run at this file's fictive checkpoint (formhp_plan.expert_layer_bytes() reads it): test_formhp_vramboss_s4d_1109's
    test_d2_t4_unsatisfiable_... then found a 24 MiB tail 'possible' (the place price was no longer the seed's) -- green alone, red behind this file."""
    from flliper.srt import formhp_model_geometry as _fmg

    before = _fmg._BOOT_GEO
    yield
    _fmg.set_boot_geometry(before)


def _boot(model_dir: str, cards, seats: int = 6, chunk: int = 4096, chunk_room=None):
    # chunk_room None = the line's default (FLLIPER_FORMHP_CHUNK_ROOM, ON since formhp-hostslots-1026): the prefill chunk's
    # transients are lent from the host expert slots, not fixed posts. False = the fixed chunk posts this port prices.
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards, card_names=("host", "peer1", "peer2"), model_dir=model_dir,
                                            seats=seats, prefill_chunk_tokens=chunk, vision_built=False,
                                            context_tokens=65536, chunk_room=chunk_room))


def test_geometry_comes_from_the_checkpoint(ckpts):
    d = ckpts["small"]
    g = fmg.from_checkpoint(d)
    assert (g.hidden, g.num_layers, g.num_experts, g.top_k, g.hc_count, g.hc_lowrank) == (2048, 32, 512, 8, 4, 256)
    # one expert-layer = packed FP4 (2 x 2048 x 1024 + 2048 x 1024) + F8 block scales (2 x 2048 x 128 + 2048 x 128)
    assert g.expert_layer_bytes == 2 * 2048 * 1024 + 2048 * 1024 + 2 * 2048 * 128 + 2048 * 128
    assert g.kv_cell_bytes() == 8 * (2 * 2 * 128 + 64 // 2)  # 8 attention layers, fp8 K/V + indexer
    assert g.kind == "geometry" and "config.json" in g.source


def test_two_fictive_rigs_give_plausible_different_plans_without_code_changes(ckpts):
    small, big = ckpts["small"], ckpts["big"]
    plans = {(m, r): _boot(d, r) for m, d in (("small", small), ("big", big)) for r in (RIG_A, RIG_B)}
    for (m, rig), b in plans.items():
        E = 512
        assert b.inputs.geometry.num_experts == E and "checkpoint" in b.inputs.geometry.source
        assert all(s > 0 for s in b.plan.slots) and sum(b.plan.slots) < E
        assert fp.unsourced_posts(b.plan.posts) == []
    # a bigger card holds more experts of the same model; another model on the same rig is another plan
    for m in ("small", "big"):
        assert plans[(m, RIG_B)].plan.expert_gib[0] > plans[(m, RIG_A)].plan.expert_gib[0]
    assert plans[("small", RIG_A)].inputs.geometry.slot_bytes != plans[("big", RIG_A)].inputs.geometry.slot_bytes
    # the computed posts follow the checkpoint: the mix of the 3072-wide model, its KV cell
    ps, pb = plans[("small", RIG_A)].plan.posts, plans[("big", RIG_A)].plan.posts
    assert ps.kv_bytes_per_token == fmg.from_config(SMALL).kv_cell_bytes()
    assert pb.kv_bytes_per_token == fmg.from_config(BIG).kv_cell_bytes()
    # chunk room ON (default): the mix block peak is lent by the chunk room, not a fixed post
    assert ps.hc_mix_transient_gib == 0.0 and pb.hc_mix_transient_gib == 0.0
    # chunk room OFF: the fixed mix post follows the checkpoint's own mix geometry
    fs, fb = (_boot(small, RIG_A, chunk_room=False).plan.posts, _boot(big, RIG_A, chunk_room=False).plan.posts)
    assert fs.hc_mix_transient_gib != fb.hc_mix_transient_gib
    assert fs.source_of("hc_mix_transient_gib")[0] == "geometry"


def test_numbers_measured_on_the_project_rig_are_seeds_on_another_card(ckpts):
    d = ckpts["small"]
    b = _boot(d, RIG_A)
    for name in ("host_runtime_gib", "allocator_cache_gib", "peer_runtime_gib"):
        kind, note = b.plan.posts.source_of(name)
        assert kind == "seed" and "SEED" in note, (name, kind, note)
    assert any(n.startswith(fbm.MARK) and "no measurement yet" in n for n in b.notes)
    # on the card it was measured on, the same number is a measurement
    rig = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), card_names=("h", "p", "q"),
                                           vision_built=False))
    assert rig.plan.posts.source_of("allocator_cache_gib")[0] == "measured"


def test_the_boot_measurement_of_this_rig_replaces_the_seed(ckpts):
    d = ckpts["small"]
    seed = _boot(d, RIG_A)
    key = seed.measure_key
    assert key and key.endswith("/24576MiB/6seats")
    # what the host's PEAK instrument hands over for one 4096-row chunk (bytes): 600 MiB transient, 900 MiB cache
    fbm.arm(key, chunk_rows=4096, boot="boot_x", model=d, card_total_mib=24576)
    mib = 1 << 20
    assert fbm.on_chunk(4096, peak_alloc=10_600 * mib, start_alloc=10_000 * mib, peak_reserved=11_500 * mib)
    assert fbm.on_chunk(4096, peak_alloc=10_500 * mib, start_alloc=10_000 * mib, peak_reserved=11_000 * mib) is None
    # chunk room ON (default): only the DECODE allocator cache stays fixed -- measured on the project rig, a named seed here
    on = _boot(d, RIG_A)
    assert on.plan.posts.source_of("allocator_cache_gib")[0] == "seed"
    assert on.plan.posts.allocator_cache_gib * 1024 <= fp.DECODE_ALLOC_CACHE_MIB + 1e-6
    again = _boot(d, RIG_A, chunk_room=False)
    kind, note = again.plan.posts.source_of("allocator_cache_gib")
    assert kind == "measured" and "boot measurement of THIS rig" in note
    hc = fp.hc_mix_transient_mib_for(4096, fmg.from_config(SMALL))
    assert again.plan.posts.allocator_cache_gib * 1024 == pytest.approx(600 + 900 - hc)
    assert not any("no measurement yet" in n for n in again.notes)
    # another card is another key: the measurement of rig A never prices rig B
    assert _boot(d, RIG_B, chunk_room=False).plan.posts.source_of("allocator_cache_gib")[0] == "seed"


def test_two_chunk_sizes_give_this_rigs_own_slope(tmp_path):
    path = str(tmp_path / "m.json")
    fbm.record("k", 2048, 300.0, 500.0, path=path)
    fbm.record("k", 4096, 500.0, 500.0, path=path)
    m = fbm.lookup("k", 8192, path)
    assert m.slope_mib_per_row == pytest.approx(200.0 / 2048)
    assert m.transient_mib == pytest.approx(500.0 + 400.0) and "slope" in m.note
    assert fbm.lookup("k", 4096, path).transient_mib == 500.0
    assert fbm.lookup("other", 4096, path) is None
    one = str(tmp_path / "one.json")
    fbm.record("k", 4096, 500.0, 500.0, path=one)
    assert fbm.lookup("k", 8192, one) is None  # one size measured: no slope, the plan keeps its seed (named)


def test_the_host_ram_ledger_reads_this_host(tmp_path):
    mem = tmp_path / "meminfo"
    mem.write_text("MemTotal:       65536000 kB\nMemFree: 1 kB\n")
    assert fp.host_mem_total_gib(str(mem)) == pytest.approx(65536000 / 1024 / 1024)


def test_a_rig_that_holds_every_expert_is_named_not_mispriced(ckpts, monkeypatch):
    """A rig whose cards hold EVERY expert of the model: formhp-einecode LA12b (weaknesses are fixed, never refused) plans it with an EMPTY CPU tier (the slots clipped to the expert
    count, named FORMHP-PLAN slots-clip); FLLIPER_FORMHP_SLOTS_CLIP=0 keeps the old named refusal (the slot floor names the cards), never a borrowed number."""
    monkeypatch.setenv("FLLIPER_FORMHP_SLOTS_CLIP", "0")
    with pytest.raises(fc.FormhpConstructError, match="CPU tier would be empty"):
        _boot(ckpts["big"], (98304, 98304, 98304))
    monkeypatch.delenv("FLLIPER_FORMHP_SLOTS_CLIP")
    assert _boot(ckpts["big"], (98304, 98304, 98304)).capacity[fc.TIER_CPU] == 0
