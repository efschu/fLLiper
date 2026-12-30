# SPDX-License-Identifier: Apache-2.0
"""The D planner books the token slice of the full-attention KV.

Under form A the attention host (TP0, 5090) holds the whole KV, the workers
(3080) hold none; the planner prices each rank with the cell of its reference
(``kv_tokens x cell_r``, expert_residency.solve_d_rank_residency). The
release feature uneven-DCP-KV cuts the full-attention KV (12 FA layers x
2 kv heads x 256 x K+V x fp8 = 12288 B/token) by TOKENS across all ranks;
indexer and MTP-draft KV stay on the host. The planner must compute this
before the runtime runs it -- otherwise it sets FR for a card that does
not exist (FR is set by the planner, not manual values).

The numbers are the booking of the rc12r boot (launcher.log
docker_dkrnfh91dprbar1dauer09271632 Z.220-228): budget [26328, 17664, 17864],
fixed [7481, 1075, 953] (record + gather ring), mamba 2134.5 / spec 133.9 on
TP0, activation [1104, 1024, 1024], cell [14143, 768, 768], ceiling
[102, 132, 135] rows.
"""

import msgspec
import pytest

from flliper.srt.planner import expert_residency as er

SLOT_BYTES = 1297637376 / 512
FA_CELL = 12288
BUDGETS = (26328, 17664, 17864)
RC12R = msgspec.structs.replace(
    er.D_RESIDENCY_REFERENCE_FNFL2_H39,
    source="rc12r launcher.log Z.220-228",
    fixed_mib=(7481.0, 1075.0, 953.0),
    mamba_mib=(2134.5, 0.0, 0.0),
    spec_mib=(133.9, 0.0, 0.0),
    activation_mib=(1104.0, 1024.0, 1024.0),
)


def _solve(kv_tokens=262144, shares=None, reference=RC12R, dcp=FA_CELL):
    return er.solve_d_rank_residency(
        budgets_mib=BUDGETS,
        fractions=(0.06, 0.51, 0.48),
        ratios=(183, 137, 168),
        scratch_rows=(90, 48, 48),
        staging_rows=12,
        num_experts=512,
        pad_rows=1,
        n_layers=48,
        slot_bytes=SLOT_BYTES,
        reference=reference,
        vocab_mib=er.draft_vocab_mib(vocab_size=248320, hidden_size=2560),
        share_embed=True,
        kv_tokens=kv_tokens,
        kv_token_shares=shares,
        kv_dcp_cell_bytes=dcp if shares is not None else 0,
    )


def test_without_shares_the_booking_is_the_rc12r_log():
    fits = _solve()
    # S0: Worker without QSA key (768 B/Token), +192 MiB per Worker (rc12r still booked them)
    assert [f.ceiling_max_rows for f in fits] == [102, 134, 136]
    assert [f.kv_cell_bytes for f in fits] == [14143, 0, 0]
    assert all(f.kv_token_share == -1.0 for f in fits)
    assert all("Token-Schnitt" not in er.describe_rank(f) for f in fits)


def test_the_form_a_cut_is_the_identity():
    """Part (1,0,0) is exactly today's Form A -- same bytes."""
    plain, cut = _solve(), _solve(shares=(1, 0, 0))
    assert [f.kv_mib for f in cut] == pytest.approx([f.kv_mib for f in plain])
    assert [f.ceiling_max_rows for f in cut] == [f.ceiling_max_rows for f in plain]


def test_a_third_each_moves_the_full_attention_kv_off_the_host():
    fits = _solve(shares=(1, 1, 1))
    # Host: 14143 - 12288 + 4096; Worker: 4096 (since S0 without 768 B QSA key)
    assert [f.kv_cell_bytes for f in fits] == [5951, 4096, 4096]
    assert [round(f.kv_token_share, 6) for f in fits] == [round(1 / 3, 6)] * 3
    assert [f.ceiling_max_rows for f in fits] == [120, 125, 128]
    assert "Token-Schnitt, Anteil 0.333" in er.describe_rank(fits[0])


def test_x2_is_where_the_cut_decides_the_host():
    """YaRN x2: Form A leaves TP0 72 rows, the third-cut 107."""
    assert [f.ceiling_max_rows for f in _solve(kv_tokens=524288)] == [72, 134, 136]
    assert [f.ceiling_max_rows for f in _solve(kv_tokens=524288, shares=(1, 1, 1))] == [
        107,
        116,
        119,
    ]


def test_x4_does_not_run_on_a_single_host():
    """1M: Form A leaves TP0 11 rows -- fewer than its own scratch."""
    form_a = _solve(kv_tokens=1048576)
    assert form_a[0].ceiling_max_rows == 11
    assert form_a[0].ceiling_max_rows < form_a[0].scratch_rows
    assert _solve(kv_tokens=1048576, shares=(1, 1, 1))[0].ceiling_max_rows == 82


def test_shares_are_a_ratio_vector():
    a = _solve(shares=(2, 1, 1))
    b = _solve(shares=(0.5, 0.25, 0.25))
    assert [f.kv_mib for f in a] == pytest.approx([f.kv_mib for f in b])


@pytest.mark.parametrize(
    "shares, dcp, match",
    [
        ((1, 1), FA_CELL, "3 D ranks, but 2"),
        ((1, -1, 1), FA_CELL, "not a ratio vector"),
        ((0, 0, 0), FA_CELL, "not a ratio vector"),
        ((1, 1, 1), 14144, "not part of the host cell"),
        ((1, 1, 1), 0, "not part of the host cell"),
    ],
)
def test_a_cut_that_cannot_be_priced_is_refused(shares, dcp, match):
    with pytest.raises(ValueError, match=match):
        _solve(shares=shares, dcp=dcp)


def test_a_reference_that_is_already_a_dcp_slice_is_refused():
    ref = msgspec.structs.replace(RC12R, rank_tp_ratio="2,1,1")
    with pytest.raises(ValueError, match="ONE attention host"):
        _solve(shares=(1, 1, 1), reference=ref)
