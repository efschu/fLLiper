"""YaRN x2 (28.09.): FR_P is the UPPER LIMIT, the launcher caps.

The YaRN-x2 dry run (tree 40abc4d9ad, profile -st-yarn2, prompt 524288,
chunk 16384) refused W132: stage 0 (5090) at f 0.324 -> 198 rows,
headroom at the last chunk -1259 MiB < near-OOM 400, so 1659 MiB too little;
the largest bearable fraction per stage was named by W132 itself (0.277,0.642,0.996).
Decision: no hand pin -- ``NF_FR_P`` is the upper limit, the
launcher caps ONLY the tearing stage to its card ceiling and writes it
to the three places where FR_P lives (like the H25 post). Refused stays
W132 if a stage would fall below its minimum residency (not even a
resident expert plus scratch) or the card also tears even when capped. Forms
that do not tear today stay byte-identical.
"""

from __future__ import annotations

import inspect
import re
import types

import pytest

from flliper.srt.planner import p_card_chunk as pc
from flliper.srt.pdflip import launcher as lc

MODEL = "Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist"
ROW_MIB = 2.4170379638671875
CUT = (29, 11, 8)
LRU = (32, 32, 32)
KV_H25 = (1904.0, 816.0, 544.0)
H160 = (0.332, 0.605, 0.733887)
YARN = (0.324, 0.637, 0.733887)


def _fit(stage, card, fraction, rows, headroom, ceiling, max_rows):
    return pc.PCardFit(
        stage=stage, card=card, fraction=fraction, buffer_rows=rows, layer_row_mib=ROW_MIB,
        row_card_mib=70.1, expert_mib=0.0, kv_mib=0.0, transient_mib=0.0,
        transient_ref_mib=0.0, transient_source="test", draft_mib=0.0,
        prompt_tokens=524288, last_chunk_index=31, growth_mib=1005.0,
        growth_extrapolated=True, lmem_mib=0.0, lmem_source="test", headroom_mib=headroom,
        near_oom_mib=400.0, ceiling_fraction=ceiling, ceiling_max_rows=max_rows)


def _yarn_fits():
    # the numbers of the dry run dry_z25_yarn2.log (PP-CUT P-CARD stage0..2)
    return (
        _fit(0, "nvml1", 0.324, 198, -1259.0, 0.277, 174),
        _fit(1, "nvml0", 0.637, 359, 458.0, 0.642, 361),
        _fit(2, "nvml2", 0.733887, 408, 3039.0, 0.996, 628),
    )


def test_only_the_tearing_stage_is_capped_to_its_ceiling():
    cap = lc.p_card_fr_cap(_yarn_fits(), YARN, 512, LRU)
    assert cap.refusal == ""
    # (a) stage 0 onto the ceiling, stage 1/2 EXACTLY as given (also the
    # higher ceiling of stage 1 is not taken)
    assert cap.fractions == (0.277, 0.637, 0.733887)
    assert cap.stages == (0,)
    (line,) = cap.lines
    assert "stage0 (nvml1): f 0.3240 -> 0.277 (198 -> 174 rows" in line
    assert "Kopfraum at the last chunk -1259 MiB < near-OOM 400, 1659 MiB are missing" in line


def test_no_ceiling_keeps_the_refusal_by_name():
    # (b) the existing minimum residency: largest_fraction_for_rows = None,
    # if not even a resident expert plus scratch fits
    fits = (_fit(0, "nvml1", 0.324, 198, -25000.0, None, 20),) + _yarn_fits()[1:]
    cap = lc.p_card_fr_cap(fits, YARN, 512, LRU)
    assert cap.fractions == YARN and cap.stages == ()
    assert "stage0 (nvml1): no capping" in cap.refusal
    assert "minimum residency, largest_fraction_for_rows" in cap.refusal
    assert "es fehlen 25400 MiB" in cap.refusal


def test_a_ceiling_not_below_the_fraction_keeps_the_refusal():
    fits = (_fit(0, "nvml1", 0.324, 198, 100.0, 0.330, 201),) + _yarn_fits()[1:]
    cap = lc.p_card_fr_cap(fits, YARN, 512, LRU)
    assert cap.fractions == YARN
    assert "f 0.330 is not below the given f 0.3240" in cap.refusal


def test_publish_writes_the_three_places():
    ns = types.SimpleNamespace(
        pp_cut_expert_device_fraction="0.324,0.637,0.39",
        extra_p="--max-total-tokens 524288 --rank-moe-resident-fraction 0.324,0.637,0.733887",
        env_p="FLLIPER_MOE_SCRATCH_SLOTS=32;FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=0.324,0.637,0.39;X=1")
    lc.publish_p_fractions(ns, (0.277, 0.637, 0.733887))
    assert ns.pp_cut_expert_device_fraction == "0.277,0.637,0.733887"
    assert "--rank-moe-resident-fraction 0.277,0.637,0.733887" in ns.extra_p
    assert ns.env_p == ("FLLIPER_MOE_SCRATCH_SLOTS=32;"
                        "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=0.277,0.637,0.733887;X=1")


def _ns(**kw):
    ns = types.SimpleNamespace(
        p_card_reference_logs="", draft_kv_on_p="off", p_card_prompt_tokens=0,
        extra_p="--speculative-draft-model-path /nonexistent/draft "
                "--rank-moe-resident-fraction 0.412,0.605,0.733887",
        extra_d="", env_p="FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=0.412,0.605,0.733887")
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def _verdict(ns, fr):
    lines = []
    out = lc.p_card_verdict(
        ns, [types.SimpleNamespace(nvml_index=i) for i in (1, 0, 2)], lines.append,
        model="/m/" + MODEL, chunk_tokens=16384, fracs=fr, lru_rows=LRU, stage_layers=CUT,
        kv_mib=KV_H25, num_experts=512, row_mib=ROW_MIB)
    return out, lines


def test_a_form_that_fits_stays_byte_identical():
    # (c) -st at 262k does not tear: nothing gets written, no row
    ns = _ns()
    before = dict(vars(ns))
    out, lines = _verdict(ns, H160)
    assert out is None
    assert vars(ns) == before
    assert not any("KAPPUNG" in ln for ln in lines)


def test_the_launcher_caps_publishes_and_records_it():
    ns = _ns()
    out, lines = _verdict(ns, (0.412, 0.605, 0.733887))
    assert out == [0.402, 0.605, 0.733887]
    # (d) the cap stands in argv/env (D and planner read the same number)
    assert ns.pp_cut_expert_device_fraction == "0.402,0.605,0.733887"
    assert "--rank-moe-resident-fraction 0.402,0.605,0.733887" in ns.extra_p
    assert ns.env_p == "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=0.402,0.605,0.733887"
    # ... im Record (BootState.p_fr_cap liest ns._w132_fr_cap) ...
    rec = ns._w132_fr_cap
    assert rec["fr_p_before"] == [0.412, 0.605, 0.733887]
    assert rec["fr_p_after"] == [0.402, 0.605, 0.733887]
    assert rec["stages"] == [0] and rec["chunk"] == 16384 and rec["prompt"] == 262144
    # ... and in dry run: the card is recomputed with the cap and fits
    card = [ln for ln in lines if ln.startswith("PP-CUT P-KARTE stage")]
    assert len(card) == 6 and "STIRBT" in card[0] and all("PASST" in c for c in card[3:])
    assert any(ln.startswith("PP-CUT W132-FR_P-KAPPUNG stage0 (nvml1): f 0.4120 -> 0.402")
               for ln in lines)


def test_the_cap_line_is_not_counted_as_a_refusal_by_the_arm():
    # the arm counts 'W[0-9]+ ' after the dry run as a W-row/refusal
    ns = _ns()
    _, lines = _verdict(ns, (0.412, 0.605, 0.733887))
    cap = [ln for ln in lines if "KAPPUNG" in ln]
    assert cap and not any(re.search(r"W[0-9]+ ", ln) for ln in cap)


def test_the_pool_model_and_the_record_read_the_capped_value():
    src = inspect.getsource(lc.solve_p_cut)
    i = src.index("_capped = p_card_verdict(")
    j = src.index("if _capped is not None:", i)
    k = src.index("fracs = list(_capped)", j)
    assert src.index("layer_mib_by_stage = tuple(", k) < src.index("model_pool = ", k)
    main = inspect.getsource(lc.main)
    a = main.index("cut = solve_p_cut(")
    assert main.index('state.p_fr_cap = dict(getattr(ns, "_w132_fr_cap", None) or {})', a) > a
    assert "p_fr_cap" in {f for f in lc.BootState.__dataclass_fields__}
