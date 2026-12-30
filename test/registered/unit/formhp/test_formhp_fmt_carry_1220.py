# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 v15: a Marlin block filled from the boot's form records carries the boot's expert format by name.

Device 20.12.2026, (B) 889901c842 (hotfix 3 + v9b + v13), TP1 (a 3080): "FORMHP-DETACH PEER rank 1 ERROR: ExpertFormatError: Marlin block
with scales float8_e8m0fnu and global scale absent: no expert format (nvfp4, int4g128, gguf, grouped) has this arena" in
formhp_pf_relief.apply -> formhp_cold_stream._default_tier_fn -> formhp_marlin_grouped.marlin_masked_moe -> expfmt.format_of_arena, one second after
"FORMHP-PFRELIEF seats=rank4:tier5:keep0 windows=1 experts=1 ... ring=2/28 ... computed_by=cards 1,2" -- the FIRST relieved window of the boot (before
v13 the ring held none of the x4's records: "0 of the 28 records wanted now are in it"; v13's moves put experts whose Marlin records lie in the ring onto
the x4). The relief's MarlinLander built its block WITHOUT ``fmt`` -- every other builder carries it (formhp_swap_cascade: ``fmt=_ef.current().name``)
-- and format_of_marlin_block guesses only the two built-in Marlin formats from the fields; the grouped MXFP4 block (e8m0 scales, no global scale) has
none. The same omission in every builder that fills a fresh block from form records: the cold stream's form block, the PF2b layer-bound swap (2x),
the direct swap's landing block. CPU only."""
from __future__ import annotations

import ast
import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402
from flliper.srt.expfmt.descriptor import ExpertFormatError  # noqa: E402
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4 as MX  # noqa: E402
from flliper.srt.layers.moe import formhp_marlin_grouped as MG  # noqa: E402
from flliper.srt.layers.moe import formhp_pf_relief as PR  # noqa: E402
from flliper.srt.layers.moe.formhp_swap_codec import MarlinPayloadCodec  # noqa: E402
from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def boot_mxfp4():
    """The boot of Mistral Large 5 (nemochonk): the grouped entry of the MXFP4 descriptor (e2m1, group 32, e8m0 scales, no global scale)."""
    old = EN._CURRENT
    ent = G.GROUPED.ops.entry_for(MX.MXFP4_DESC)
    assert ent is not None and ent.name == "grouped"
    E.set_current(ent)
    yield ent
    E.set_current(old)


def _codec():
    """The record layout of a grouped MXFP4 Marlin block (codes + e8m0 scales, no global scale) -- MarlinPayloadCodec.from_block, as the swap path makes it."""
    e8 = torch.float8_e8m0fnu
    tmpl = MarlinExpertBlock(w13=torch.zeros(1, 8, 64, dtype=torch.int32), w2=torch.zeros(1, 4, 64, dtype=torch.int32),
                             s13=torch.zeros(1, 4, 64, dtype=e8), s2=torch.zeros(1, 2, 64, dtype=e8), gs13=None, gs2=None, fmt="grouped")
    return MarlinPayloadCodec.from_block(tmpl)


class _PastTheFormat(Exception):
    pass


def test_the_relief_block_of_a_grouped_mxfp4_boot_names_its_format_and_the_marlin_call_gets_past_it(boot_mxfp4, monkeypatch):
    lander = PR.MarlinLander(torch.device("cpu"), 4)
    blk = lander.ensure(_codec())                                               # the device's builder (formhp_pf_relief.MarlinLander)
    assert blk.fmt == "grouped" and E.format_of_arena(blk) is boot_mxfp4
    assert E.has_foreign_arenas(), "the Marlin call asks format_of_arena first (the device's path)"

    # the device's call: marlin_masked_moe -> format_of_arena -> (here) the Marlin chain's own checks -- past the format, a sentinel stops the CPU run
    def stop(*a, **k):
        raise _PastTheFormat()

    monkeypatch.setattr(MG, "check_marlin_call", stop)
    h = torch.zeros(2, 64, dtype=torch.bfloat16)
    ids = torch.tensor([[0, -1], [1, -1]], dtype=torch.int32)
    w = torch.ones(2, 2, dtype=torch.float32)
    with pytest.raises(_PastTheFormat):
        MG.marlin_masked_moe(h, blk, ids, w)
    # the MUTANT: the block as the relief built it before v15 (no format name) -- the device's error, word for word
    blk.fmt = None
    with pytest.raises(ExpertFormatError, match=r"Marlin block with scales float8_e8m0fnu and global scale absent: no expert format"):
        MG.marlin_masked_moe(h, blk, ids, w)


def test_an_nvfp4_boot_keeps_its_relief_block_as_before():
    """Qwen's boot (the line's default format before any activation): the block names nvfp4 -- what the legacy rule read off its fields."""
    old = EN._CURRENT
    E.set_current(None)
    try:
        f8 = torch.float8_e4m3fn
        tmpl = MarlinExpertBlock(w13=torch.zeros(1, 8, 64, dtype=torch.int32), w2=torch.zeros(1, 4, 64, dtype=torch.int32),
                                 s13=torch.zeros(1, 4, 64, dtype=f8), s2=torch.zeros(1, 2, 64, dtype=f8),
                                 gs13=torch.zeros(1, 1, dtype=torch.float32), gs2=torch.zeros(1, 1, dtype=torch.float32))
        legacy = E.format_of_marlin_block(tmpl)
        blk = PR.MarlinLander(torch.device("cpu"), 2).ensure(MarlinPayloadCodec.from_block(tmpl))
        assert blk.fmt == E.current().name == "nvfp4" and E.format_of_arena(blk) is legacy
    finally:
        E.set_current(old)


def test_every_builder_that_fills_a_block_from_form_records_carries_the_format():
    """All ways (the rule "wiederkehrender Befund: alle Wege"): the relief lander, the cold stream's form block, the PF2b layer-bound swap (2x), the
    direct swap's landing block -- every MarlinExpertBlock(...) call of these modules names ``fmt``."""
    from flliper.srt import formhp_pf2b_lbswap as LB
    from flliper.srt.layers.moe import formhp_cold_stream as CS
    from flliper.srt.layers.moe import formhp_swap_direct as SD

    for mod in (PR, CS, LB, SD):
        tree = ast.parse(inspect.getsource(mod))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and (getattr(n.func, "attr", None) or getattr(n.func, "id", None)) == "MarlinExpertBlock"]
        bad = [n.lineno for n in calls if "fmt" not in [k.arg for k in n.keywords]]
        assert calls and not bad, f"{mod.__name__}: MarlinExpertBlock without fmt at lines {bad}"
