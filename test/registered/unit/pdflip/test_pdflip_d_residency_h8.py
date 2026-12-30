# SPDX-License-Identifier: Apache-2.0
"""fnFL2 H8 -- the D-FRACTION-SOLVE knows the metal rules.

THE BUG, black and white: the launcher named for D-TP1 (Ratio 137, Scratch 48,
Budget 18512 MiB) a residency ceiling of 0.807 and for D-TP2 0.661. Run
were 0.72/0.75 on TP1 -- both boots died at the KV pool (fnFL2x98/x99,
"The per-rank budget leaves no GPU memory for the KV cache ... 288 MiB more
than the budget") -- and 0.52 on TP2 ran, but served 117376 instead of the
required 262144 tokens (fnFL2x100). The ceiling did not know (a) the buffer rule
``min(ceil(f*E) + Scratch, E)`` with E = span + pad, (b) computed against
the card instead of against the budget, without KV and without activation.

All numbers here are log lines: the fixtures under
``fixtures/d_residency_h8/`` are the literal lines from
/srv/flliper/evidence-665-f1/boot_weg2_fnFL2x{98,99,100}_*.D.log.
"""

import json
import os
import re
import types

import msgspec
import pytest

from flliper.srt.planner import expert_residency as er
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "d_residency_h8")
BOOTS = ("fnFL2x98", "fnFL2x99", "fnFL2x100")
MODEL = "Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist"
# Checkpoint header of the Next-Flash-INT4 (pp_cut.checkpoint_weight_terms):
# expert_layer_weight_bytes 1297637376 over 512 experts, 48 layers.
SLOT_BYTES = 1297637376 / 512
N_LAYERS = 48
RATIOS = (183, 137, 168)
SCRATCH = (70, 48, 48)
LIVE_BUDGETS = (29312, 18512, 18504)  # fnFL2x98..x100 "budget D group=D"
VOCAB_MIB = er.draft_vocab_mib(vocab_size=248320, hidden_size=2560)


def _boot_text(name):
    with open(os.path.join(FIX, name + ".D.lines")) as fh:
        return fh.read()


def _solve(fractions, *, budgets=LIVE_BUDGETS, share=False, reference=None):
    return er.solve_d_rank_residency(
        budgets_mib=budgets,
        fractions=fractions,
        ratios=RATIOS,
        scratch_rows=SCRATCH,
        staging_rows=8,
        num_experts=512,
        pad_rows=1,
        n_layers=N_LAYERS,
        slot_bytes=SLOT_BYTES,
        reference=reference or er.D_RESIDENCY_REFERENCE_FNFL2,
        vocab_mib=VOCAB_MIB,
        share_embed=share,
        kv_tokens=262144,
    )


_RX = re.compile(
    r"TP(\d)\] MoE expert-offload active on layer 47: (\d+)/(\d+) experts resident "
    r"\+ (\d+) scratch \(buffer=(\d+), fraction=([0-9.]+)\)"
)


def test_the_buffer_rule_reproduces_every_measured_rank():
    """Derived property: E = Largest-Remainder span + 1 pad (193/145/177 --
    NOT ratio + staging, that would give 176 on TP2) and buffer = min(R+S, E),
    at all measured points (TP1 0.75/0.72/0.62, TP2 0.54/0.52, TP0 0.006)."""
    spans = er.expert_span_by_rank(num_experts=512, ratios=RATIOS)
    seen = set()
    for boot in BOOTS:
        for m in _RX.finditer(_boot_text(boot)):
            r, R, E, buf = (int(m.group(i)) for i in (1, 2, 3, 5))
            f = float(m.group(6))
            assert spans[r] + 1 == E, (boot, r)
            assert er.resident_rows(E, f) == R, (boot, r)
            assert (
                er.buffer_rows(local_experts=E, fraction=f, scratch_rows=SCRATCH[r])
                == buf
            )
            seen.add((r, f))
    assert {(1, 0.75), (1, 0.72), (1, 0.62), (2, 0.54), (2, 0.52), (0, 0.006)} <= seen


def test_the_mirrors_equal_their_runtime_sources(monkeypatch):
    """Bookkeeping: ``resident_rows``/``buffer_rows``/``expert_span_by_rank``
    are mirrors of the runtime (the launcher may not import torch). Whoever
    changes ``plan_load_time_staging`` or ``partition_units`` without pulling
    the mirror along falls here."""
    from flliper.srt.distributed.utils import partition_units
    from flliper.srt.layers.moe.expert_offload import plan_load_time_staging

    for vec in ((183, 137, 168), (60, 226, 226), (1, 1, 1), (10, 7, 7), (5, 0.5, 3)):
        want = (
            partition_units(512, list(vec))
            if all(float(v).is_integer() for v in vec)
            else None
        )
        if want is not None:
            assert list(er.expert_span_by_rank(num_experts=512, ratios=vec)) == list(
                want
            )
    for S in (8, 36, 48, 70):
        monkeypatch.setenv("FLLIPER_MOE_SCRATCH_SLOTS", str(S))
        for E in (145, 177, 193, 512):
            for f in (0.006, 0.3, 0.52, 0.62, 0.72, 0.75, 0.95, (E - 2) / E, 1.0):
                plan = plan_load_time_staging(E, fraction=f)
                rows = er.buffer_rows(local_experts=E, fraction=f, scratch_rows=S)
                assert rows == (E if plan is None else plan.buffer_slots), (S, E, f)


def test_the_shipped_reference_is_the_logs_own_measurement():
    """Bookkeeping: the built-in reference IS the measurement from the three logs
    (fixed item = 'weights + runtime state' minus buffer of the same boot,
    maximum per rank). A hand-maintained number beside it falls here."""
    measured = er.d_rank_reference_from_logs(
        [(b, _boot_text(b)) for b in BOOTS],
        n_ranks=3,
        n_layers=N_LAYERS,
        slot_bytes=SLOT_BYTES,
        model=MODEL,
        rank_tp_ratio="1,0,0",
    )
    shipped = er.D_RESIDENCY_REFERENCE_FNFL2
    assert msgspec.structs.replace(measured, source=shipped.source) == shipped


def test_072_on_tp1_dies_at_the_kv_pool_and_062_does_not():
    """Bug regression x98/x99: TP1 at 0.72 (buffer 145) -- the runtime said
    288 MiB too much BEFORE the first KV token. 0.62 (buffer 138, x100) ran."""
    bad = _solve((0.006, 0.72, 0.40))[1]
    assert bad.buffer_rows == 145
    assert bad.verdict == "STIRBT AM KV-POOL"
    assert abs(-bad.pre_kv_rest_mib - 288) <= 6
    good = _solve((0.006, 0.62, 0.40))[1]
    assert good.buffer_rows == 138
    assert good.verdict == "PASST"


def test_052_on_tp2_keeps_the_x100_rest_and_no_longer_owes_262k_keys():
    """Bug regression x100: TP2 at 0.52 survived the KV pool with 0.084 GiB
    remaining and served 117376 tokens -- the computation names the same remainder. The
    262k that x100 missed there were QSA keys (768 B/Token); since
    S0 a Form-A worker builds none, it no longer owes any KV."""
    fit = _solve((0.006, 0.62, 0.52))[2]
    assert abs(fit.pre_kv_rest_mib - 0.084 * 1024) <= 3
    assert fit.kv_mib == 0.0 and fit.verdict == "PASST"
    text = er.refusal_text(_solve((0.006, 0.62, 0.52)), label="D")
    assert text is None or "rang2" not in text


@pytest.mark.parametrize("budgets", [LIVE_BUDGETS, (29424, 18184, 17784)])
@pytest.mark.parametrize("share", [False, True])
def test_the_ceiling_is_the_largest_fraction_that_fits(budgets, share):
    """Derived property: the ceiling per rank fits, and one more resident expert
    no longer fits (otherwise it would not be the LARGEST)."""
    ceil = [
        f.ceiling_fraction
        for f in _solve((0.006, 0.5, 0.5), budgets=budgets, share=share)
    ]
    fits = _solve(tuple(ceil), budgets=budgets, share=share)
    assert all(not f.refused for f in fits), [er.describe_rank(f) for f in fits]
    for f in fits:
        E = f.local_experts
        one_more = (f.resident_rows + 1) / E
        if f.resident_rows + 1 > E - 2:
            continue
        nxt = _solve(
            tuple(one_more if g.rank == f.rank else c for g, c in zip(fits, ceil)),
            budgets=budgets,
            share=share,
        )[f.rank]
        assert nxt.refused, er.describe_rank(nxt)


def test_the_shared_draft_vocab_only_moves_the_draft_host():
    """Negative branch: FLLIPER_PDFLIP_DRAFT_SHARE_EMBED pulls its own
    BF16 tables (2 x 248320 x 2560 x 2 B = 2425 MiB) ONLY on the draft host;
    the pure expert ranks remain byte-identical."""
    assert VOCAB_MIB == pytest.approx(2425.0)
    assert er.draft_share_embed({}) is True
    assert er.draft_share_embed({"FLLIPER_PDFLIP_DRAFT_SHARE_EMBED": "0"}) is False
    own = _solve((0.006, 0.62, 0.5), share=False)
    shared = _solve((0.006, 0.62, 0.5), share=True)
    assert shared[0].pre_kv_rest_mib - own[0].pre_kv_rest_mib == pytest.approx(
        VOCAB_MIB
    )
    assert [f.pre_kv_rest_mib for f in shared[1:]] == [
        f.pre_kv_rest_mib for f in own[1:]
    ]


def test_the_p_ceiling_never_names_a_fraction_without_a_platztausch_buffer():
    """Bug regression (P side, same gap): the linear form named 1.000,
    as soon as ``f*E + LRU`` rows fit -- for f >= 1 the runtime builds no
    offload buffer (H5, W120), and above (E-LRU)/E it holds only E rows.
    The largest fraction with buffer is floor((E-2)/E) = 0.996."""
    from flliper.srt.planner import pp_cut

    got = pp_cut.solve_expert_fraction_per_stage(
        budgets_mib=[28264, 17840, 17168],
        stage_layers=[29, 11, 8],
        mean_layer_mib=61.6,
        expert_layer_mib=1297637376 / (1 << 20),
        num_experts=512,
        lru_rows=[32, 32, 32],
        reserve_mib_by_stage=[2176, 1088, 816],
    )
    assert got[1] == got[2] == 0.996
    # Stage 0 binds: 346 rows fit -> R = 346 - 32 = 314 -> 314/512.
    assert got[0] == 0.613


def _launcher_ns(tmp_path, fractions):
    cfg = {
        "text_config": {
            "num_hidden_layers": 48,
            "vocab_size": 248320,
            "hidden_size": 2560,
        }
    }
    (tmp_path / MODEL).mkdir(parents=True)
    (tmp_path / MODEL / "config.json").write_text(json.dumps(cfg))
    return types.SimpleNamespace(
        model=str(tmp_path / MODEL),
        profile="qwen27b",  # Q-694: the extend-rate reader takes ns.profile (the launcher's default --profile row)
        extra_d=(
            "--rank-tp-ratio 1,0,0 --rank-moe-ratio 183,137,168 "
            "--rank-moe-resident-fraction " + fractions
        ),
        # x98-x100 ran before H39 (H50: the state chooses the references)
        env_d=(
            "FLLIPER_MOE_POOL_STAGING=8;FLLIPER_MOE_SCRATCH_SLOTS=70,48,48;"
            "FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1;FLLIPER_PDFLIP_DRAFT_SHARE_EMBED=0;"
            "FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL=0"
        ),
        d_foreign_context_mib="",
        d_nontorch_mib="",
        d_reserve_mib="",
        d_residency_reference_logs="",
    )


def test_the_launcher_refuses_x98_before_a_rank_loads(tmp_path, monkeypatch):
    """The seam: ``log_d_rank_vram_solve`` -- called at BOTH budgets_d sites,
    also in dry-run -- refuses x98s argv (0.006,0.75,0.54) with
    W122, and lets the measured ceiling through."""
    from flliper.srt.planner import pp_cut
    from flliper.srt.pdflip import launcher

    monkeypatch.setattr(
        pp_cut,
        "checkpoint_weight_terms",
        lambda _p: types.SimpleNamespace(
            expert_layer_weight_bytes=1297637376.0, num_experts=512, n_layers=48
        ),
    )
    cards = [
        launcher.Card(1, "u1", "RTX 5090", 32607),
        launcher.Card(0, "u0", "RTX 3080", 20480),
        launcher.Card(2, "u2", "RTX 3080", 20480),
    ]
    lines = []
    with pytest.raises(launcher.PdFlipLaunchRefused, match=r"^W122 .*rang1.*rang2"):
        launcher.log_d_rank_vram_solve(
            _launcher_ns(tmp_path / "a", "0.006,0.75,0.54"),
            cards,
            LIVE_BUDGETS,
            lines.append,
            "D(dry, expectation)",
        )
    assert any("STIRBT AM KV-POOL" in ln for ln in lines)
    lines.clear()
    # H33: the BUDGET ceiling lets W122 through; since the card balance the
    # Launcher beside it, that 0.098 with own draft vocabulary (+2425 MiB on
    # the draft host) does not fit the 5090 (W130 rank0) -- the budget-
    # Ceiling was never a card ceiling (H30 R1).
    with pytest.raises(launcher.PdFlipLaunchRefused, match=r"^W130 .*rang0"):
        launcher.log_d_rank_vram_solve(
            _launcher_ns(tmp_path / "b", "0.098,0.634,0.519"),
            cards,
            LIVE_BUDGETS,
            lines.append,
            "D",
        )
    # S0: Worker without QSA key (768 B/Token), +192 MiB per Worker
    assert any("CAP per rank ['0.098', '0.648', '0.525']" in ln for ln in lines), lines
    assert not any(ln.startswith("W122") for ln in lines)
