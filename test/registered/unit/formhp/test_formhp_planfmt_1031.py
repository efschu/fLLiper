# SPDX-License-Identifier: Apache-2.0
"""formhp-planfmt-1031: the plan, the VRAM ledger, the host-RAM ledger and the peer booking count the REAL bytes of the loaded
checkpoint's format -- never the NVFP4 export's constants.

Metal findings (formb218, GGUF IQ4_XS, 3d0d75bdb2, boot_..._1031_080626.D.log):
1. both 3080s: ``FORMHP-PEER-PFBOOK FALLBACK ... Tried to allocate 4.69 GiB`` -- the scratch's intermediate size was read as
   ``w2.shape[1] * 16`` off a GGUF byte arena (shape[1] is the HIDDEN size);
2. dense 9.22 GiB booked against 5.39 GiB on the card (no safetensors headers -> the NVFP4 seeds);
3. host RAM: ledger anon 19.0 GiB against the watcher's 48.9 (the peers' arenas as RssAnon), cold experts 39.53 GiB booked at the
   largest layer's arena slot x the layer count;
4. ``formhp_kv_elastic`` / ``formhp_loader_plan`` constants of the NVFP4 entry / the largest layer.

NVFP4 plans stay byte-equal: ``test_nvfp4_*`` (and the before / after dry-run golden of the commit message).
"""

from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import expfmt as ef
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_model_geometry as fmg
from flliper.srt import formhp_plan as fp
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.loaders.gguf import dense_census
from flliper.srt.formhp_loader_plan import LoaderPlanError, route_tensor_table
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, deal_placement
from flliper.srt.layers.moe import formhp_peer_scratch as pscr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SIBLING = os.environ.get(
    "FLLIPER_FORMHP_GGUF_SIBLING",
    "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling",
)
NVFP4_DIR = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
H, I = 64, 32  # the tiny GGUF's hidden / intermediate (blocks of 32 values)


@pytest.fixture(autouse=True)
def _clean():
    yield
    ef.set_current(None)
    fg.set_boot_checkpoint(None)
    fmg.set_boot_geometry(None)


# ===================================================================================================== a tiny mixed-type GGUF
def _write_gguf(path: str) -> None:
    """3 expert layers (4 experts): L0 gate/up/down Q8_0, L1 gate/up Q4_0 + down Q8_0, L2 all Q4_0; token_embd Q8_0, output Q4_0, the PLE
    table (F16), one dense projection, one norm, one NEXTN tensor."""
    import gguf

    Q8, Q4 = gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_0
    w = gguf.GGUFWriter(path, "llama")
    rng = np.random.default_rng(0)

    def q(name, rows, cols, t, experts=None):
        bs, ts = gguf.GGML_QUANT_SIZES[t]
        shape = (rows, cols // bs * ts) if experts is None else (experts, rows, cols // bs * ts)
        w.add_tensor(name, rng.integers(0, 255, size=shape, dtype=np.uint8), raw_dtype=t)

    types = {0: (Q8, Q8, Q8), 1: (Q4, Q4, Q8), 2: (Q4, Q4, Q4)}
    for layer, (tg, tu, td) in types.items():
        q(f"blk.{layer}.ffn_gate_exps.weight", I, H, tg, 4)
        q(f"blk.{layer}.ffn_up_exps.weight", I, H, tu, 4)
        q(f"blk.{layer}.ffn_down_exps.weight", H, I, td, 4)
    q("token_embd.weight", 16, H, Q8)
    q("output.weight", 16, H, Q4)
    w.add_tensor("per_layer_token_embd.weight", np.zeros((8, H), dtype=np.float16))
    q("blk.0.attn_qkv.weight", H, H, Q8)
    w.add_tensor("blk.0.attn_norm.weight", np.ones(H, dtype=np.float32))
    w.add_tensor("blk.3.nextn.eh_proj.weight", np.ones((H, H), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.fixture()
def tiny_set(tmp_path):
    d = tmp_path / "gguf"
    d.mkdir()
    _write_gguf(str(d / "tiny.gguf"))
    return str(d)


# ---- the census: every role from the header, exact ------------------------------------------------------------------------
def test_dense_census_reads_every_role_exactly(tiny_set):
    c = dense_census(tiny_set)
    q8_row, q4_row = 2 * 34, 2 * 18  # 64 values = 2 blocks
    assert c.heads == 16 * q8_row + 16 * q4_row  # token_embd Q8_0 + output Q4_0
    assert c.ple_table == 8 * H * 2  # F16
    assert c.dense == H * q8_row + H * 4  # attn_qkv Q8_0 + the F32 norm
    assert c.mtp == H * H * 4  # the NEXTN block, never a dense or VRAM post of the target
    assert c.visual == 0
    expert = {0: I * (2 * q8_row) + H * 34, 1: I * (2 * q4_row) + H * 34, 2: I * (2 * q4_row) + H * 18}
    assert c.experts == 4 * sum(expert.values())
    assert c.tensors == 9 + 2 + 1 + 1 + 1 + 1 and c.files == 1  # experts, heads, PLE, qkv, norm, NEXTN
    # a part's path names the same split set
    assert dense_census(os.path.join(tiny_set, "tiny.gguf")) == c


def test_gguf_posts_are_the_checkpoints_not_the_nvfp4_seeds(tiny_set):
    seed = fp.FormHPPosts.measured_formb(mtp_gib=2.51)
    posts, why = fc._measure_posts_gguf(seed, tiny_set)
    gib = 1024.0**3
    c = dense_census(tiny_set)
    assert posts.dense_gib == c.dense / gib and posts.embed_head_gib == c.heads / gib and posts.mtp_gib == c.mtp / gib
    assert (seed.dense_gib, seed.embed_head_gib) == (6.85, 2.37)  # what the formb218 plan booked
    assert posts.dense_fp8_savings_gib is None  # as shipped: a ggml type is never requantised
    assert "measured GGUF dense set" in posts.source and "GGUF dense set as shipped" in why


def test_a_directory_without_gguf_keeps_its_seeds(tmp_path):
    assert fc._gguf_census_of(str(tmp_path)) is None
    assert fc._gguf_census_of("") is None


# ===================================================================================================== the format layer's prices
def test_gguf_prices_per_layer_from_its_own_blocks(tiny_set):
    fg.set_boot_checkpoint(tiny_set)
    row = {0: I * 2 * 68 + H * 34, 1: I * 2 * 36 + H * 34, 2: I * 2 * 36 + H * 18}
    assert [ef.GGUF.cpu_layer_bytes(H, I, l) for l in range(3)] == [row[0], row[1], row[2]]
    # the arena slot = the blocks + the int32 [3] types row (+ formhp-ggufpad-1031: the zeroed guard rows behind a slot whose K the
    # llama.cpp MMQ step reads past -- this tiny geometry's K = 64 / 128 are such Ks); the largest layer when no layer is named
    gb = [fg.guard_bytes(l, H, I) for l in range(3)]
    assert all(b > 0 for b in gb)
    assert [ef.GGUF.plan_layer_bytes(H, I, l) for l in range(3)] == [row[l] + 12 + gb[l] for l in range(3)]
    assert ef.GGUF.plan_layer_bytes(H, I, None) == row[0] + 12 + gb[0] == ef.GGUF.cpu_layer_bytes(H, I, None) + 12 + gb[0]
    assert ef.GGUF.cpu_layer_bytes(H, I, 2) < ef.GGUF.plan_layer_bytes(H, I, None)  # not the largest layer's arena slot
    os.environ["FLLIPER_FORMHP_GGUF_ROW_PAD"] = "0"  # the switch: the layout (and price) of before, byte for byte
    try:
        assert [ef.GGUF.plan_layer_bytes(H, I, l) for l in range(3)] == [row[l] + 12 for l in range(3)]
    finally:
        os.environ.pop("FLLIPER_FORMHP_GGUF_ROW_PAD", None)


def test_nvfp4_and_int4_prices_are_the_payload_the_plans_always_had():
    assert ef.NVFP4.plan_layer_bytes(2560, 640) == ef.NVFP4.ckpt_layer_bytes(2560, 640) == 2_764_824
    assert ef.NVFP4.cpu_layer_bytes(2560, 640) == 2_764_824  # the ggml rows (2 764 800 B) are below the payload: byte-equal
    assert ef.INT4G128.plan_layer_bytes(2560, 640) == ef.INT4G128.ckpt_layer_bytes(2560, 640) == 2_534_400
    assert ef.INT4G128.cpu_layer_bytes(2560, 640) == 2_764_800  # 36-byte blocks per 64 values hold 9 % more than the payload
    for f in (ef.NVFP4, ef.INT4G128):
        assert f.plan_layer_bytes(2560, 640) >= f.ckpt_layer_bytes(2560, 640)  # never under-books


def test_expert_layer_bytes_asks_the_boot_geometry_not_the_seed():
    ef.set_current(ef.INT4G128)
    assert fp.expert_layer_bytes() == 2_534_400  # the seed's 2560 x 640
    geo = dataclasses.replace(fmg.SEED, hidden=1024, moe_intermediate=256, kind="geometry")
    fmg.set_boot_geometry(geo)
    assert fp.expert_layer_bytes() == ef.INT4G128.plan_layer_bytes(1024, 256) != 2_534_400
    assert fp.swap_bar1_slot_bytes() == -(-(64 + ef.INT4G128.plan_layer_bytes(1024, 256) + 7 * 64) // 4096) * 4096
    fmg.set_boot_geometry(None)
    assert fp.expert_layer_bytes() == 2_534_400


def test_kv_elastic_fallback_is_the_boot_format_not_the_nvfp4_constant(monkeypatch):
    from flliper.srt import formhp_kv_elastic as fke

    ef.set_current(ef.INT4G128)
    monkeypatch.setattr(fp, "expert_layer_bytes", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert fke.fill_transient_estimate(4) == fke.FILL_TRANSIENT_FACTOR * 4 * 2_534_400


# ===================================================================================================== group formats: plan == built slot (conform-1031 R9)
def test_grouped_plan_price_is_the_built_arena_slot_not_the_checkpoint_payload():
    """Before: ``_GroupedOps`` had no ``plan_layer_bytes``, the plan booked ``ckpt_layer_bytes`` -- BELOW the slot that is built when the
    arena holds more than the checkpoint ships (gptq desc_act: g_idx + sort rows). Now the price is the arena's own formula, equal to
    the bytes of a built block, per format."""
    import test_formhp_expfmt_more_marlin_1030 as M  # its CPU synthetic experts per descriptor
    from flliper.srt.expfmt.formats.grouped import make_entry
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    for d in (M.D_AWQ, M.D_GPTQ_ACT, M.D_I8, M.D_MX, M.D_FP8C):
        fmt = make_entry(d)
        blk = mg.native_to_marlin(d, M.experts(d, 3), torch.bfloat16, device="cpu")
        assert blk.nbytes() % M.E == 0
        built = blk.nbytes() // M.E
        assert fmt.plan_layer_bytes(M.H, M.I, 0) == fmt.plan_layer_bytes(M.H, M.I, None) == built, d.key
        assert fmt.plan_layer_bytes(M.H, M.I) >= fmt.marlin_layer_bytes(M.H, M.I)  # never below the slot size
        assert fmt.cpu_layer_bytes(M.H, M.I, 0) == gc.cpu_layer_bytes(d, M.H, M.I), d.key  # the CPU store's own rows
    # the payload is no stand-in either way: desc_act at these dims ships 53 248 B and builds 52 736 B (the plan books what is built)
    act = make_entry(M.D_GPTQ_ACT)
    assert act.ckpt_layer_bytes(M.H, M.I) != act.plan_layer_bytes(M.H, M.I) == act.marlin_layer_bytes(M.H, M.I)


def test_uniform_gguf_and_grouped_geometry_stay_uniform():
    """A format with its own price whose layers all cost the same keeps the uniform geometry (no per-layer tuple)."""
    from flliper.srt.expfmt.formats.grouped import make_entry
    import test_formhp_expfmt_more_marlin_1030 as M

    ef.set_current(make_entry(M.D_GPTQ_ACT))
    inp = fc.BootInputs(budgets_mib=(32607, 20480, 20480), hidden_size=M.H)
    out = fc._per_layer_expert_geometry(inp, SimpleNamespace(hidden=M.H, moe_intermediate=M.I, num_experts=64, num_layers=6))
    assert out.geometry.uniform_bytes and not out.geometry.layer_bytes and out.geometry.num_layers == 6
    assert out.geometry.expert_layer_bytes == ef.current().plan_layer_bytes(M.H, M.I, None) != fp.EXPERT_LAYER_BYTES


# ===================================================================================================== the per-layer geometry
def _tiny_boot(tiny_set, **kw):
    fg.set_boot_checkpoint(tiny_set)
    ef.set_current(ef.GGUF)
    lb = tuple(ef.GGUF.plan_layer_bytes(H, I, l) for l in range(3))
    geo = fp.FormHPExpertGeometry(num_experts=4, num_layers=3, expert_layer_bytes=max(lb), layer_bytes=lb, source="tiny")
    inputs = fc.BootInputs(budgets_mib=(32607, 20480, 20480), geometry=geo, model_dir=tiny_set, hidden_size=H, **kw)
    tables = deal_placement(None, {TIER_HOST: 1, TIER_PEER1: 1, TIER_PEER2: 1, TIER_CPU: 1}, num_experts=4, num_layers=3,
                            heat_source="flat")
    plan = fp.solve_form_hp(fp.RIG_CARDS_FORM_B(), fp.FormHPPosts.section_2_3(mtp_gib=2.51), fp.QWEN38_FLASH_NEXT_GEOMETRY)
    plan = dataclasses.replace(plan, geometry=geo)
    return inputs, plan, tables, geo, lb


def test_geometry_sums_the_layers_own_bytes(tiny_set):
    _inputs, _plan, _tables, geo, lb = _tiny_boot(tiny_set)
    assert geo.slot_bytes == 3 * max(lb)  # the solver's unit stays the largest layer (never under-books)
    assert geo.layers_sum_bytes == sum(lb) < geo.slot_bytes  # the ledgers count what is really there
    uni = fp.FormHPExpertGeometry(num_experts=4, num_layers=3, expert_layer_bytes=100)
    assert uni.layers_sum_bytes == uni.slot_bytes == 300


def test_ledger_bytes_count_each_layer_at_its_own_cpu_row_bytes(tiny_set):
    inputs, plan, tables, _geo, _lb = _tiny_boot(tiny_set)
    mg = SimpleNamespace(hidden=H, moe_intermediate=I)
    got = dict(fc._ledger_bytes_of(inputs, plan, tables, mg))
    cpu = [ef.GGUF.cpu_layer_bytes(H, I, l) for l in range(3)]
    assert got["cold"] == sum(int(tables.cap(TIER_CPU, l)) * cpu[l] for l in range(3)) == sum(cpu)  # 1 cold expert per layer
    assert got["host_copies"] == sum(int(tables.cap(TIER_HOST, l)) * cpu[l] for l in range(3))
    # the peers' arenas as the processes map them: the slot price (the arena fields + the types row), per layer
    assert got["peer_arena"] == sum(2 * ef.GGUF.plan_layer_bytes(H, I, l) for l in range(3))
    assert got["ple_table"] == dense_census(inputs.model_dir).ple_table


def test_host_ledger_books_those_bytes_and_only_when_the_boot_counted_them(tiny_set):
    inputs, plan, tables, _geo, _lb = _tiny_boot(tiny_set)
    mg = SimpleNamespace(hidden=H, moe_intermediate=I)
    lb = fc._ledger_bytes_of(inputs, plan, tables, mg)
    base_plan = dataclasses.replace(fp.solve_form_hp(fp.RIG_CARDS_FORM_B(), fp.FormHPPosts.section_2_3(mtp_gib=2.51),
                                                     fp.QWEN38_FLASH_NEXT_GEOMETRY))
    base = fp.host_ram_ledger(base_plan, None, host_ram_gib=125.7, ple_backend="checkpoint")
    assert base_plan.ledger_bytes == () and "peer_arena_gib" not in base["items_gib"]  # no override: the plan before this commit
    withb = fp.host_ram_ledger(dataclasses.replace(base_plan, ledger_bytes=lb), None, host_ram_gib=125.7, ple_backend="checkpoint")
    g = dict(lb)
    assert withb["items_gib"]["cold_experts_gib"] == g["cold"] / 2**30
    assert withb["items_gib"]["host_copies_gib"] + withb["items_gib"].get("room_ram_copy_gib", 0.0) == pytest.approx(g["host_copies"] / 2**30)
    assert withb["items_gib"]["peer_arena_gib"] == g["peer_arena"] / 2**30
    assert withb["classes"]["peer_arena_gib"] == "anon"  # the watcher's anon (RssAnon of all processes) now has it
    assert withb["reclaimable_gib"] == g["ple_table"] / 2**30  # the checkpoint's PLE table, not the NVFP4 exports' 47.68 GiB
    assert base["reclaimable_gib"] == fp.PLE_TABLE_GIB


def test_cold_gib_and_the_report_follow_the_counted_cold_bytes(tiny_set):
    inputs, plan, tables, geo, _lb = _tiny_boot(tiny_set)
    mg = SimpleNamespace(hidden=H, moe_intermediate=I)
    p2 = dataclasses.replace(plan, ledger_bytes=fc._ledger_bytes_of(inputs, plan, tables, mg))
    assert p2.cold_gib == p2.ledger_bytes_of("cold") / 2**30 != plan.cold_gib
    assert "summed" in p2.report().split("geometry:", 1)[1].splitlines()[0]  # the per-layer geometry names its sum


# ===================================================================================================== INT4 / AWQ CPU rows
def test_uniform_format_with_larger_cpu_rows_books_its_rows(monkeypatch):
    ef.set_current(ef.INT4G128)
    geo = fp.FormHPExpertGeometry(num_experts=512, num_layers=48, expert_layer_bytes=2_534_400)
    tables = deal_placement(None, {TIER_HOST: 100, TIER_PEER1: 100, TIER_PEER2: 100, TIER_CPU: 212}, num_experts=512, num_layers=48,
                            heat_source="flat")
    plan = dataclasses.replace(fp.solve_form_hp(fp.RIG_CARDS_FORM_B(), fp.FormHPPosts.section_2_3(mtp_gib=2.51), geo))
    inputs = fc.BootInputs(budgets_mib=(32607, 20480, 20480), geometry=geo)
    got = dict(fc._ledger_bytes_of(inputs, plan, tables, SimpleNamespace(hidden=2560, moe_intermediate=640)))
    assert got["cold"] == plan.cold_slots * 48 * 2_764_800 and got["host_copies"] == plan.slots[0] * 48 * 2_764_800
    assert "peer_arena" not in got and "ple_table" not in got  # not measured for this format: the ledger keeps what it had


# ===================================================================================================== NVFP4: byte-equal
def test_nvfp4_plan_has_no_ledger_override_and_the_seed_geometry():
    ef.set_current(None)
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), context_tokens=65536))
    assert boot.plan.ledger_bytes == ()
    assert boot.inputs.geometry == fp.QWEN38_FLASH_NEXT_GEOMETRY and boot.plan.geometry.expert_layer_bytes == 2_764_824
    ev = fc._ledger_bytes_of(boot.inputs, boot.plan, boot.tables, fmg.SEED)
    assert ev == ()
    assert fp.expert_layer_bytes() == fp.EXPERT_LAYER_BYTES == 2_764_824
    assert fp.swap_bar1_slot_bytes() == 2_768_896 and fp.cold_ring_extra_mib(4096) == pytest.approx(506.25439453125)


@pytest.mark.skipif(not os.path.exists(os.path.join(NVFP4_DIR, "model.safetensors.index.json")), reason="no NVFP4 checkpoint")
def test_nvfp4_real_checkpoint_plan_is_unchanged():
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), model_dir=NVFP4_DIR, context_tokens=65536))
    assert boot.plan.ledger_bytes == ()
    assert boot.inputs.geometry.expert_layer_bytes == 2_764_824 and boot.inputs.geometry.uniform_bytes
    # the dry-run golden of the commit before this one (same call, base tree): slots and the byte capacity of each card
    # formhp-pfbal2-1031: the 3080s' booked cold ring is 64 rows (was 32): +253 MiB each -> 2 expert slots a layer fewer on each 3080
    # (138 -> 136 / 136 -> 134, 1.4 %); the host card is untouched. The base tree's golden was (86, 138, 136) / (4170, 6643, 6546).
    assert tuple(boot.plan.slots) == (86, 136, 134) and boot.plan.expert_layers[0] == 4170


# ===================================================================================================== the loader plan's check
def _loader_fixture(layer_bytes):
    L, E = len(layer_bytes), 4
    geo = fp.FormHPExpertGeometry(num_experts=E, num_layers=L, expert_layer_bytes=max(layer_bytes), layer_bytes=tuple(layer_bytes))
    tables = deal_placement(None, {TIER_HOST: 1, TIER_PEER1: 1, TIER_PEER2: 1, TIER_CPU: 1}, num_experts=E, num_layers=L,
                            heat_source="flat")
    plan = fp.solve_form_hp(fp.RIG_CARDS_FORM_B(), fp.FormHPPosts.section_2_3(mtp_gib=2.51), fp.QWEN38_FLASH_NEXT_GEOMETRY)
    entries = [(f"model.language_model.layers.{l}.mlp.experts.{e}.gate_proj.weight", int(layer_bytes[l]), "s0") for l in range(L) for e in range(E)]
    entries.append(("model.language_model.embed_tokens.weight", 10, "s0"))
    return plan, tables, geo, entries


def test_loader_plan_checks_the_sum_over_layers_for_a_per_layer_format():
    plan, tables, geo, entries = _loader_fixture([100, 60, 60])
    lp = route_tensor_table(entries, plan, tables, geo)  # was: LoaderPlanError (3 expert-layers x 100 B != 220 B)
    assert sum(lp.expert_bytes_per_tier.values()) == 4 * 220
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        assert lp.expert_bytes_per_tier[t] == sum(int(tables.cap(t, l)) * geo.bytes_of(l) for l in range(3))


def test_loader_plan_still_names_a_real_mismatch():
    plan, tables, geo, entries = _loader_fixture([100, 60, 60])
    entries[0] = (entries[0][0], entries[0][1] + 1, entries[0][2])
    with pytest.raises(LoaderPlanError, match="per-layer bytes"):
        route_tensor_table(entries, plan, tables, geo)


def test_loader_plan_uniform_check_is_the_old_one():
    plan, tables, geo, entries = _loader_fixture([100, 100])
    lp = route_tensor_table(entries, plan, tables, geo)
    assert all(v == 100 * int(tables.tier_totals()[t]) for t, v in lp.expert_bytes_per_tier.items())


# ===================================================================================================== the peer scratch (finding 1)
class _Blocks:
    def __init__(self, blocks):
        self.arenas = SimpleNamespace(blocks=blocks)


def test_intermediate_of_a_gguf_arena_is_not_read_off_the_hidden_dimension():
    from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

    marlin = SimpleNamespace(w2=torch.zeros((2, 640 // 16, 2560 * 4 // 2), dtype=torch.int32))
    gguf_blk = GgufArenaBlock(w2=torch.zeros((2, 2560, 100), dtype=torch.uint8), t1=8, t3=8, t2=8,
                              w13=torch.zeros((2, 1280, 100), dtype=torch.uint8))  # the real arena type: w2 [S, H, row_bytes]
    assert pscr.moe_intermediate_of(_Blocks({0: marlin})) == 640
    assert pscr.moe_intermediate_of(_Blocks({0: gguf_blk})) == 0  # was 2560 * 16 = 40960
    # the arithmetic of the formb218 failure, from the booking's own formulas: 4800 MiB (log: "tried 4800 MiB", "Tried to allocate 4.69 GiB")
    wrong = pscr.scratch_bytes(2048, 10, 2560, 2560 * 16)
    assert wrong == 4800 * 2**20
    assert pscr.scratch_bytes(2048, 10, 2560, 640) < 160 * 2**20  # what the plan books (155 MiB transient incl. io + align)


def test_book_peer_scratch_skips_an_arena_with_no_marlin_consumer():
    said = []
    peer = SimpleNamespace()
    got = pscr.book_peer_scratch(peer, device="cpu", rows=2048, top_k=10, hidden=2560, moe_intermediate=40960, emit=said.append,
                                 marlin_arena=False)
    assert got is None and not hasattr(peer, "pf_scratch")  # nothing allocated, whatever the geometry says
    assert said and "not Marlin" in said[0]


def test_book_peer_scratch_default_is_unchanged_for_marlin():
    said = []
    peer = SimpleNamespace()
    s = pscr.book_peer_scratch(peer, device="cpu", rows=16, top_k=2, hidden=64, moe_intermediate=32, emit=said.append)
    assert s is not None and peer.pf_scratch is s and s.rows == 16


# ===================================================================================================== the VRAM ledger's peer items
def test_vram_ledger_peer_items_use_the_boot_geometry_not_the_seed():
    from flliper.srt import formhp_vram_ledger as fvl

    ef.set_current(ef.INT4G128)
    boot_geo = dataclasses.replace(fmg.SEED, hidden=1024, moe_intermediate=256, top_k=4, kind="geometry",
                                   expert_layer_bytes=ef.INT4G128.plan_layer_bytes(1024, 256))
    fmg.set_boot_geometry(boot_geo)
    plan = SimpleNamespace(card_terms=({}, {"runtime": 2.0}, {}), geometry=fp.FormHPExpertGeometry(512, 48, 1), expert_layers=(), slots=(0, 0, 0))
    out = {e.name: e.mib for e in fvl.entries_for_card(SimpleNamespace(plan=plan), 1)}
    assert out["runtime: prefill sub-chunk transient"] == pytest.approx(fp.peer_prefill_transient_mib_for(boot_geo))
    assert out["runtime: cold ring"] == pytest.approx(fp.peer_cold_ring_mib(boot_geo))
    assert out["runtime: prefill sub-chunk transient"] != pytest.approx(fp.peer_prefill_transient_mib_for(fmg.SEED))


# ===================================================================================================== the real GGUF checkpoint
@pytest.mark.skipif(not os.path.isdir(SIBLING), reason="no GGUF sibling directory")
def test_real_gguf_plan_books_the_checkpoints_own_bytes():
    """The formb218 plan, CPU only: dense / heads from the header, per-layer cold bytes, the PLE table, the peers' arenas."""
    c = dense_census(SIBLING)
    gib = 1024.0**3
    assert (round(c.dense / gib, 3), round(c.heads / gib, 3), round(c.ple_table / gib, 3)) == (3.869, 1.115, 26.822)
    ef.activate_from_checkpoint(SIBLING)
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), model_dir=SIBLING, context_tokens=65536))
    p = boot.plan
    assert p.posts.dense_gib == pytest.approx(c.dense / gib) and p.posts.embed_head_gib == pytest.approx(c.heads / gib)
    assert not p.geometry.uniform_bytes and p.geometry.layers_sum_bytes < p.geometry.slot_bytes
    lb = dict(p.ledger_bytes)
    assert set(lb) == {"cold", "host_copies", "peer_arena", "ple_table"}
    old_cold_gib = p.cold_slots * p.geometry.slot_gib  # what the ledger booked before: 36.9 here (39.53 in formb218's tier mix)
    assert p.cold_gib < old_cold_gib
    led = fp.host_ram_ledger(p, None, host_ram_gib=125.7, ple_backend="checkpoint")
    assert led["reclaimable_gib"] == pytest.approx(26.822, abs=1e-3)
    # the peers' expert bytes of THIS plan (the card space floor(...) of 107 + 104 slots at per-layer bytes; formb218's 16.79 + 16.54 GiB
    # on its own smaller-host placement): the processes map them as anon
    assert led["items_gib"]["peer_arena_gib"] == pytest.approx(sum(
        int(boot.tables.cap(t, l)) * boot.inputs.geometry.bytes_of(l) for t in (TIER_PEER1, TIER_PEER2) for l in range(48)) / 2**30)
