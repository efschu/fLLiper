# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 with GGUF experts, what its memory is booked and laid out by: rows of three sizes in one lend, the posts of llama.cpp's kernels beside those of the EXL3 parts that stay, a prompt's staging in lent rows, and what does not run with these experts and says so."""
import dataclasses
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pytest
import torch

import test_deepseek_v41_gguf_experts_1229 as X
from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_layer_slots as LS
from flliper.srt import formhp_lend_vmm as LV
from flliper.srt import formhp_model_geometry as MG
from flliper.srt import formhp_partner_lend as PL
from flliper.srt import formhp_pd_home as PH
from flliper.srt import formhp_pd_tools as PT
from flliper.srt import formhp_plan as FP
from flliper.srt import formhp_vram_ledger as VL
from flliper.srt.expfmt import entry
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.layers.moe import formhp_arena_vmm as AV
from flliper.srt.layers.moe import formhp_lent_stage as ST
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import gguf_layout as gl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
H, I = X.H, X.I
two = X.two


@pytest.fixture
def gguf(two, monkeypatch):
    """A start whose experts are the folder's."""
    fmt, _why = entry.from_env_or_checkpoint(str(two[0]))
    entry.set_current(fmt)
    fg.set_boot_checkpoint(str(two[1]))
    assert fmt.name == "gguf"
    monkeypatch.setattr(PT, "_WHY", set())
    return two


class Fields:
    """The reservations, as memory: a field one buffer, what is claimed is noted."""

    def __init__(self, sizes):
        self.buf, self.claims = {f: torch.zeros(n, dtype=torch.uint8) for f, n in sizes.items()}, []

    def tensor(self, f, at, shape, dtype, fill=0):
        n = int(np.prod(shape))
        assert dtype == torch.uint8 and at + n <= len(self.buf[f]), "a layer behind the end of its field"
        return self.buf[f][at: at + n].view(shape)

    def claim(self, f, lo, hi):
        self.claims.append((f, lo, hi))

    def committed_bytes(self):
        return sum(hi - lo for _f, lo, hi in self.claims)

    experts_bytes = committed_bytes


def test_a_level_of_the_lend_is_one_row_of_every_layer_in_that_layers_size(gguf, monkeypatch):
    """MUTANT (one size for all layers): a level's memory lies across the experts of the next layer."""
    made = []
    monkeypatch.setattr(AV, "open_fields", lambda dev, sizes, log, **kw: (made.append(Fields(sizes)) or made[-1], ""))
    n, h = {0: 3, 1: 2, 2: 4}, {0: 2, 1: 2, 2: 2}
    views = LV.alloc_host_fields("cpu", [0, 1, 2], n, h, {l: fg.arena_rows(l, H, I) for l in n})
    vf, a = made[0], LV.arena()
    assert {l: tuple(v["w13"].shape) for l, v in views.items()} == {0: (5, 2 * I, 100), 1: (4, 2 * I, 100), 2: (6, 2 * I, 132)} and views[2]["w2"].shape == (6, H, 66) and views[0]["w2"].shape == (5, H, 50)
    row = lambda l, f, r: (f, views[l][f][r].storage_offset(), views[l][f][r].storage_offset() + views[l][f][r].numel())  # noqa: E731
    assert sorted(vf.claims) == sorted((f, row(l, f, 0)[1], row(l, f, n[l] - 1)[2]) for l in n for f in ("w13", "w2")), "the start's rows, and nothing of a neighbour's"
    assert sorted(a._spans(a.slots_boot, a.slots_boot + 1)) == sorted(row(l, f, n[l]) for l in n for f in ("w13", "w2"))
    assert a.level_bytes == sum(fg.gguf_arena_slot_bytes(l, H, I) - fg.TT_BYTES for l in n) == sum(t.geom.row_bytes for t in a.tensors)
    used = torch.cat([torch.cat([views[l][f].reshape(-1) for l in n]) for f in ("w13", "w2")])
    assert used.numel() == sum(len(b) for b in vf.buf.values())
    LV.reset_for_tests()


def test_layers_of_one_size_are_laid_out_as_before(monkeypatch):
    made = []
    monkeypatch.setattr(AV, "open_fields", lambda dev, sizes, log, **kw: (made.append(Fields(sizes)) or made[-1], ""))
    LV.alloc_host_fields("cpu", [0, 1], {0: 2, 1: 1}, {0: 1, 1: 1}, {"w13": ((4, 8), torch.uint8), "w2": ((2, 8), torch.uint8)})
    a = LV.arena()
    assert a.off == {"w13": {0: 0, 1: 96}, "w2": {0: 0, 1: 48}} and a.level_bytes == 2 * (32 + 16)
    LV.reset_for_tests()
    with pytest.raises(ValueError, match="different fields"):
        AV.specs_by_layer({0: {"w13": ()}, 1: {"w2": ()}}, [0, 1])
    assert AV.alloc_layer_fields(torch.device("cpu"), {0: {"a": ((3,), torch.uint8, 0)}}, {0: 1}, [0])[2].startswith("field a: slot of 3 B")


@pytest.fixture
def real(monkeypatch):
    """The model's own sizes."""
    monkeypatch.setattr(MG, "_BOOT_GEO", dataclasses.replace(MG.SEED, hidden=5120, moe_intermediate=2304, top_k=6))
    monkeypatch.setattr(FP, "_MODEL_PROFILE", {"side_by_need": True, "peer_runtime_items": FC.DS41_PEER_RUNTIME_ITEMS_MIB})


def test_the_posts_of_both_formats_kernels(gguf, real, monkeypatch):
    """MUTANTS (a format's posts by the name of the experts' alone): the drafter's and the dense parts' 252 MiB stand on the RTX 5090 and in no book; a partner card's prompt takes 630 MiB nobody has booked."""
    host = VL.host_side_items_mib(64)
    assert host[VL.EXL3_BUFFERS_ITEM] == 256 and host[VL.GGUF_KERNELS_ITEM] == 128 and VL.GGUF_PASS_ITEM not in host and VL.EXL3_ZC_ITEM not in host
    peer, v100 = VL.gguf_card_posts_mib("peer"), VL.gguf_card_posts_mib("v100")
    assert peer[VL.GGUF_PASS_ITEM] == pytest.approx(148.3 + 40 - 150, abs=1) and peer[VL.GGUF_KERNELS_ITEM] == 128
    assert v100[VL.GGUF_PASS_ITEM] == pytest.approx(147 + 40 - 150, abs=1), "the sums of the card's own experts lie there while the streamed ones are computed"
    with monkeypatch.context() as mp:                            # (one layer of another type: its calls are the MMQ's, whole)
        mp.setitem(fg._BOOT, "types", {**fg.boot_types(), 1: (17, 17, 16)})
        assert not fg.tiles_everywhere() and VL.gguf_card_posts_mib("peer")[VL.GGUF_PASS_ITEM] == pytest.approx(1559 / 2 - 150, abs=2)
    # what a prompt stages on a V100 lies in lent rows, and that of a short one beside them; without them it is two windows of 16 experts
    staged = lambda: VL.gguf_card_posts_mib("v100").get(VL.GGUF_V100_COLD_ITEM, 0) * 2 ** 20 / FP.expert_layer_bytes()  # noqa: E731
    assert staged() == pytest.approx(2 * PC.SMALL_RING, abs=0.6)
    monkeypatch.setenv(FP.PEER_SIDE_ENV, "peer:-260,v100:-1325")                # (measured when no V100 staged anything: beside it)
    assert staged() == pytest.approx(2 * PC.SMALL_RING, abs=0.6)
    for env in (PL.ENV, "FLLIPER_FORMHP_XCHG_V100"):                             # (switched off; a V100 that exchanges nothing with the RAM lends nothing)
        with monkeypatch.context() as mp:
            mp.setenv(env, "0")
            assert staged() == pytest.approx(2 * 16, abs=0.6), env
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "0")
    off = VL.gguf_card_posts_mib("v100")
    assert VL.GGUF_V100_COLD_ITEM not in off and off[VL.GGUF_PASS_ITEM] == 0, "147 of the 150 MiB the runtime's post has for a prompt's piece"
    monkeypatch.delenv(FP.PEER_SIDE_ENV)
    monkeypatch.delenv(gl.ENV_EXPERTS)
    entry.set_current(entry.FORMATS["exl3"])
    assert VL.gguf_card_posts_mib("peer") == VL.gguf_card_posts_mib("host") == {} and FC.ds41_passes(str(gguf[0])) is FC.DS41_PASSES_SEEN and VL.host_side_items_mib(64)[VL.EXL3_BUFFERS_ITEM] == 256
    entry.set_current(entry.FORMATS["nvfp4"])
    assert VL.EXL3_BUFFERS_ITEM not in VL.host_side_items_mib(64)


def test_the_partner_cards_posts_hold_what_was_seen(gguf, real, monkeypatch):
    """What the start script takes off for these experts: a card's posts beside its experts are what it held at the most beside prompts of 230 000 tokens and four answers at once (an RTX 3080 1 763 MiB; a V100 1 131, the most of three starts, behind 226 227 tokens through all cards), and little more. MUTANT (the values of
    the EXL3 experts): 0.9 GiB a 3080 and 1.6 a V100 that nobody uses. MUTANT (these without the kernels' own posts, or those of the old kernels): below what is held."""
    from pathlib import Path

    said = next(l for l in (Path(FC.__file__).parents[3] / "scripts/serve/deepseek-v4.1-flash.sh").read_text().splitlines() if "PEER_SIDE_MIB=peer:-" in l)
    side = {k: int(v) for k, v in (p.split(":") for p in said.split("PEER_SIDE_MIB=")[1].split(")")[0].split(","))}
    runtime, dispatch = sum(m for _n, m, _p in FC.DS41_PEER_RUNTIME_ITEMS_MIB), 194
    rest = {"peer": -119, "v100": 41 + 70 + 32 + 86 + 64}        # (its exchange window's empty part, not there; a V100's window and landing area, its driver's tables for its arena in BAR1 and for the experts in RAM, the rounds that read prompts)
    booked = lambda role: runtime + dispatch + sum(VL.gguf_card_posts_mib(role).values()) + rest[role] + side[role]  # noqa: E731
    for role, held in (("peer", 1763), ("v100", 1131)):          # (used_max less the experts, in the ledger's INVENTORY lines)
        assert held + 40 <= booked(role) <= held + 120, (role, booked(role))
    streams = booked("v100")
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "0")
    small = math.ceil(2 * PC.SMALL_RING * FP.expert_layer_bytes() / 2 ** 20)
    assert streams - booked("v100") == pytest.approx(small + 37, abs=2), "what it takes for them now lies on top"


def test_a_prompt_s_call_is_booked_for_whatever_kernel_serves(gguf, monkeypatch):
    """GGUF-TILES' area and the call's sums. MUTANT (the area of 2 048 rows, 74 MiB): switched off in the running server the MMQ goes in pieces of 416 rows, which take 143."""
    from flliper.srt.expfmt.kernel_impl import gguf_tiles as gt

    h, i, k, mib = 5120, 2304, 6, 2.0 ** 20
    assert fg.tiles_everywhere() and [fg.prompt_call_bytes(n, h, i, k) / mib for n in (0, 416, 2048, 8192)] == pytest.approx([0, 156.4, 188.3, 308.3], abs=0.5)
    for chain in (fg.fused_transient_bytes, fg.old_transient_bytes):
        monkeypatch.setattr(fg._GgufOps, "mmq_transient_bytes", staticmethod(lambda _f, rows, h, i, k, a=2, chain=chain: chain(rows, h, i, k, a)))
        rows = gt.rows_without(k, 384, h, i)
        for n in (400, 416, 2048):
            assert chain(min(n, rows), h, i, k) <= fg.prompt_call_bytes(n, h, i, k), (chain.__name__, rows, n)
    f = entry.FORMATS["gguf"]
    assert f.prefill_tier_transient_bytes(2048, h, i, k) == fg.prompt_call_bytes(2048, h, i, k), "what the passes of a start are priced by, too"
    monkeypatch.setitem(fg._BOOT, "types", {0: (17, 17, 16)})
    assert f.prefill_tier_transient_bytes(2048, h, i, k) == fg.old_transient_bytes(2048, h, i, k)


def test_a_v100_books_what_its_driver_keeps_for_the_experts_in_ram_it_registers(gguf, real, monkeypatch):
    """A figure of the card that was measured before it registered them does not hold it. The whole of UD-IQ1_S: 40 layers of 384 experts, 107 GiB, two fifths of it in RAM at the most, 8 B a page of 4 KiB."""
    monkeypatch.setattr(MG, "_BOOT_GEO", dataclasses.replace(MG._BOOT_GEO, num_experts=384, num_layers=40))
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SIDE_MIB", "peer:-260,v100:-1325")
    per = sum(entry.current().plan_layer_bytes(5120, 2304, l) for l in fg.boot_types())
    want = math.ceil(0.4 * 384 * per * 8 / 4096 / 2**20)
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_PIN_V100", "1")
    posts = FP.v100_member_posts_mib("v100a", 8, 16144)
    assert VL.ram_tables_post_mib() == {VL.RAM_TABLES_ITEM: want} and posts[VL.RAM_TABLES_ITEM] == want > 1 and posts[FP.PEER_SIDE_MEASURED_ITEM] == -1325
    assert VL._TERM_PHASE[VL.RAM_TABLES_ITEM] == "capture"
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_PIN_V100", "0")
    assert VL.ram_tables_post_mib() == {} and VL.RAM_TABLES_ITEM not in FP.v100_member_posts_mib("v100a", 8, 16144)
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_PIN_V100", "1")
    entry.set_current(entry.FORMATS["exl3"])
    assert VL.ram_tables_post_mib() == {}, "another form's were in the figure that was measured"


def test_the_partner_cards_experts_are_not_in_host_memory(gguf, monkeypatch):
    """They are read out of the folder straight into rows on the card. MUTANT (booked as those of a whole GGUF model, whose processes were seen to keep them): 32 GiB of RAM that is free, and the cache is cut by them."""
    from types import SimpleNamespace as NS

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, deal_placement

    lb = tuple(fg.gguf_arena_slot_bytes(l, H, I) for l in range(3))
    geo = FP.FormHPExpertGeometry(num_experts=4, num_layers=3, expert_layer_bytes=max(lb), layer_bytes=lb, source="small")
    tables = deal_placement(None, {TIER_HOST: 1, TIER_PEER1: 2, TIER_CPU: 1}, num_experts=4, num_layers=3, heat_source="flat")
    ask = lambda folder: dict(FC._ledger_bytes_of(FC.BootInputs(budgets_mib=(32607, 20480), geometry=geo, model_dir=str(folder), hidden_size=H), None, tables, NS(hidden=H, moe_intermediate=I)))  # noqa: E731
    got = ask(gguf[0])
    assert "peer_arena" not in got and got["cold"] == sum(fg.layer_bytes(H, I, l) for l in range(3))
    monkeypatch.setattr(gl, "experts_source", lambda model: model)
    assert ask(gguf[0])["peer_arena"] == 2 * sum(lb), "a model that is GGUF as a whole: as measured there"


@pytest.mark.parametrize("name", sorted(entry.FORMATS))
@pytest.mark.parametrize("folder", ["its own", "", None])
def test_experts_in_the_models_own_folder_are_booked_as_before(gguf, monkeypatch, name, folder):
    """Every format, no second folder named: what the partner cards' rows take of host memory is booked where the format says it was measured, whatever is known of the model's folder, and nowhere else."""
    from types import SimpleNamespace as NS

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, deal_placement

    monkeypatch.delenv(gl.ENV_EXPERTS)
    entry.set_current(entry.FORMATS[name])
    lb = (100, 100, 164)
    geo = FP.FormHPExpertGeometry(num_experts=4, num_layers=3, expert_layer_bytes=max(lb), layer_bytes=lb, source="small")
    tables = deal_placement(None, {TIER_HOST: 1, TIER_PEER1: 2, TIER_CPU: 1}, num_experts=4, num_layers=3, heat_source="flat")
    inputs = FC.BootInputs(budgets_mib=(32607, 20480), geometry=geo, model_dir=str(gguf[0]) if folder else folder, hidden_size=H)
    got = dict(FC._ledger_bytes_of(inputs, None, tables, NS(hidden=H, moe_intermediate=I)))
    assert got.get("peer_arena") == (2 * sum(lb) if entry.FORMATS[name].peer_arena_rss_anon else None)


def test_a_pass_of_the_host_card_is_priced_by_this_models_sizes(gguf, monkeypatch):
    """MUTANT (by the start's geometry): it does not stand yet when the profile is made, and the seed is another model's -- 670 MiB, whatever this one's calls take."""
    monkeypatch.setattr(MG, "_BOOT_GEO", None)
    monkeypatch.setattr(FP, "_MODEL_PROFILE", {})
    FC._ml5_plan_profile(FC.BootInputs(budgets_mib=(32607, 20480, 20480), card_names=("host", "peer1", "peer2"), drafter="mtp", model_dir=str(gguf[0])))
    assert FP.model_profile()["passes_seen"] is FC.DS41_GGUF_PASSES_SEEN, "what passes with these kernels took is measured: nothing is added to it"
    monkeypatch.setitem(fg._BOOT, "types", {0: (17, 17, 16)})
    FC._ml5_plan_profile(FC.BootInputs(budgets_mib=(32607, 20480, 20480), card_names=("host", "peer1", "peer2"), drafter="mtp", model_dir=str(gguf[0])))
    seen = FP.model_profile()["passes_seen"]
    more = [b[1] - a[1] for a, b in zip(FC.DS41_PASSES_SEEN, seen)]
    assert [r for r, _m in seen] == [r for r, _m in FC.DS41_PASSES_SEEN] and more[1:] == pytest.approx([(fg.old_transient_bytes(2048, H, I, 2) + fg.first_call_bytes(2048, H, 2)) / 2 ** 20] * (len(more) - 1)), "one call's buffers, as many rows as one call gets"
    assert fg.old_transient_bytes(4096, 5120, 2304, 6) / 2 ** 20 == pytest.approx(2120, abs=2), "as measured"


def test_a_card_without_the_chain_it_is_booked_by_ends_the_start(gguf, monkeypatch):
    """MUTANT (the old chain serves instead, and an error line says so): some 400 MiB a call more than the card has."""
    from flliper.srt.expfmt.kernel_impl import gguf_fuse as F

    monkeypatch.setattr(F, "_prepare", lambda device: False)
    monkeypatch.setattr(FC, "get_process_boot", lambda: (None, "peer1"))
    with pytest.raises(RuntimeError, match="no memory for the old one"):
        F.prepare("cuda:0")
    assert F.prepare("cpu") is False
    monkeypatch.setattr(FC, "get_process_boot", lambda: (None, "host"))
    assert F.prepare("cuda:0") is False, "the host card's passes are booked by the old chain"
    monkeypatch.setattr(FC, "get_process_boot", lambda: (None, "peer1"))
    monkeypatch.delenv(gl.ENV_EXPERTS)
    assert F.prepare("cuda:0") is False, "another model's start goes on, at the old chain's price"


def test_long_prompts_go_through_all_cards_where_a_card_can_unpack_the_experts(gguf, monkeypatch, caplog):
    """No launches here (or the switch says no): the prompt goes the way of the passes, and the log says why, once."""
    from flliper.srt import formhp_pd_form as form
    from flliper.srt import formhp_pd_gguf as PG
    from flliper.srt import formhp_worker_forward as WF
    from flliper.srt.expfmt.kernel_impl import gguf_unpack as U

    def none_here(_device):
        raise RuntimeError("GGUF-UNPACK: no library for this card")

    monkeypatch.setenv(PT.ENV, "1"), monkeypatch.setattr(PT, "_beside", lambda: False), monkeypatch.setattr(PT, "_WHY", set())
    monkeypatch.setattr(U, "_library", none_here)
    with caplog.at_level("WARNING"):
        assert PT.level() == PT.level() == 0
    assert sum("LINE off: this card cannot unpack GGUF experts" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: object())
    assert "cannot unpack GGUF experts" in PH.unfit()
    monkeypatch.setattr(U, "_library", lambda _device: object())
    assert PT.level() == 1 and form.no_kernel() is None and form.row() == ("w13", "w2")
    monkeypatch.setenv(PG.ENV, "0")
    assert PT.level() == 0 and "switched off" in form.no_kernel()
    for other in (entry.FORMATS["exl3"], None, entry.FORMATS["nvfp4"]):
        entry.set_current(other)
        assert PT.level() == 1 and form.row() == form.EXL3_ROW, "only GGUF is asked here; that nobody has said yet what the experts are is no answer"


def test_a_partner_card_stages_in_its_lent_rows(gguf, monkeypatch):
    """What is staged is what the arena holds, whatever layer it comes from: the largest rows are lent, and an expert of any layer lies in them in one piece."""
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: True)
    assert PC.staged_as_it_lies(entry.current()) and PL.why_none() == "" and PC.peer_ring_blobs() == 2
    size = [fg.layer_bytes(H, I, l) for l in range(3)]
    out, said = PL.plan_tails({1: False, 4: True}, {1: [40, 30, 20], 4: [40, 30, 20]}, ring={False: (6, 1), True: (6, 1)}, row_bytes=size, model_dir=str(gguf[0]))
    assert out == {1: [0, 0, 7], 4: [0, 0, 7]} and size[2] == max(size) and PL.rings()[True][1] == 2, "a V100 as well: it computes staged experts where they lie"
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SIDE_MIB", "peer:0,v100:-334")
    assert "WRONG START VALUES" not in PL.bare_posts({1: False, 4: True}, out) and "tier 1, 4," in PL.bare_posts({1: False, 4: True}, {})
    monkeypatch.setenv("FLLIPER_FORMHP_V100_COLD", "0")
    out, said = PL.plan_tails({1: False, 4: True}, {1: [40, 30, 20], 4: [40, 30, 20]}, ring={False: (6, 1), True: (6, 1)}, row_bytes=size, model_dir=str(gguf[0]))
    assert out == {1: [0, 0, 7]} and "WRONG START VALUES" not in PL.bare_posts({1: False, 4: True}, out), "switched off, it stages nothing and misses no rows"
    gu, dn = max(2 * I * b for b in (100, 132)), max(H * b for b in (50, 66))
    area = ST.Area(2, 13, 7, torch.zeros(7 * 2 * I * 132, dtype=torch.uint8), torch.zeros(7 * H * 66, dtype=torch.uint8), {"w13": torch.zeros(1), "w2": torch.zeros(1)})
    st = ST.LentStage(1, [area, area._replace(layer=1)], gu=gu, down=dn, bufs=2)
    st.round = st.staging = True
    for l in range(3):
        shape = {f: s for f, (s, _d) in fg.arena_rows(l, H, I).items()}
        a13, a2 = st.raw(7, shape["w13"], shape["w2"])
        assert a13.shape == (7, *shape["w13"]) and a2.shape == (7, *shape["w2"]) and a13.is_contiguous()
        b = entry.current().cold_convert().views(a13, a2, layer=l)
        assert b.w13.data_ptr() == a13.data_ptr() and (b.t1, b.t2) == (X.TYPES[l][0], X.TYPES[l][2]), "computed where it lies, as its own layer's types"


def test_rows_with_something_behind_them_are_not_staged_there(gguf, monkeypatch):
    monkeypatch.setattr(fg, "_guards", lambda *a: (0, 0, 1))
    assert not PC.staged_as_it_lies(entry.current()) and "not the arena's row" in PL.why_none() and PC.peer_ring_blobs() == 3


def test_a_layer_never_gets_more_than_a_cards_kernels_take():
    """The allocation by bytes knew no bound, and a V100's library ends the start above its own."""
    heat = np.zeros((3, 32)) + 1.0
    heat[0] += 100.0
    units = {0: 6, 1: 40}
    cap = {0: 6 * 10, 1: 40 * 10}
    kw = dict(num_experts=32, uniform_slots=None, layer_bytes=[8, 10, 13], cap_bytes=cap)
    assert LS.allocate_layer_slots(heat, units, **kw).counts[1][0] > 9
    p = LS.allocate_layer_slots(heat, units, layer_caps={1: 9}, **kw)
    assert max(p.counts[1]) == 9 and all(int(sum(p.counts[t][l] for t in p.counts)) == 32 for l in range(3))
