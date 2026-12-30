# SPDX-License-Identifier: Apache-2.0
"""A V100's arena that the other cards reach (EXL3, GGUF) is one allocation: a free row has its memory from the start. It has the free rows the plan bought, each in its layer, and the host names no others. RED before,
wherever the start does not say FLLIPER_FORMHP_V100_SPARE_SLOTS: the host moved free rows from layer to layer and spoke of rows the card does not have, and a layer with fewer experts than the plan's average got rows
nobody had paid for."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import test_formhp_z2b_member_room_1116 as Z  # noqa: E402

from flliper.srt import expfmt as EF  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_v100_room as VR  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
_env = pytest.fixture(autouse=True)(getattr(Z._env, "__wrapped__", Z._env))
VB, L = Z.T_V100B, len(Z.C_V100B)
#: what the plan bought: a buffer row in every layer, three in the first
BOUGHT = [n + (3 if l == 0 else 1) for l, n in enumerate(Z.C_V100B)]


@pytest.fixture
def fmt(monkeypatch):
    def to(name):
        EF.set_current(EF.FORMATS[name])
    monkeypatch.delenv("FLLIPER_FORMHP_V100_ROWS_BY_NEED", raising=False)
    yield to
    EF.set_current(None)


def _boot():
    b = Z._boot()
    b.arena_rows = {VB: BOUGHT}
    b.tables.cap = lambda t, l: int(b.tables.layer_counts(t)[l])
    return b


def _built(monkeypatch, caplog):
    """What the card's rank asks its library for."""
    monkeypatch.setattr(Z, "_boot", lambda *a, _b=_boot(), **k: _b)
    return Z._finish(monkeypatch, caplog, rank=4, role="peer4")[0]


@pytest.mark.parametrize("name", ["gguf", "exl3"])
def test_the_arena_has_the_rows_the_plan_bought_and_no_others(monkeypatch, caplog, fmt, name):
    fmt(name)
    spare, per, note = FC.peer_headroom_for(_boot(), Z._cards())
    assert set(spare.values()) == {0} and not any(per[VB]) and "every row with its memory" in note
    kw = _built(monkeypatch, caplog)
    assert kw["spare"] == {l: BOUGHT[l] - n for l, n in enumerate(Z.C_V100B)} and "spare_booked" not in kw
    assert FC.v100_buffer_rows(_boot(), VB) == list(kw["spare"].values()), "the host books the same"


def test_a_form_whose_free_rows_have_no_memory_keeps_its_addresses(monkeypatch, caplog, fmt):
    fmt("nvfp4")
    assert FC.peer_headroom_for(_boot(), Z._cards())[0][3] == 54 and VR.rows_by_need_on()
    kw = _built(monkeypatch, caplog)
    assert kw["spare"] == {l: 128 - n for l, n in enumerate(Z.C_V100B)} and sum(kw["spare_booked"].values()) == 88 * L - sum(Z.C_V100B)


def test_a_number_the_start_names_is_made_and_nothing_beyond_it(monkeypatch, caplog, fmt):
    fmt("gguf")
    monkeypatch.setenv(VR.SPARE_ENV, "2")
    kw = _built(monkeypatch, caplog)
    assert kw["spare"] == {l: 2 for l in range(L)} and "spare_booked" not in kw


@pytest.mark.parametrize("name,moves", [("gguf", 0), ("exl3", 0), ("nvfp4", 2)])
def test_the_host_moves_no_row_that_lies_where_it_lies(fmt, name, moves):
    """Layer 0 has two experts in RAM and no free row, layer 1 five free ones on the V100."""
    fmt(name)
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d._caps, d._nackq = {(0, VB): 2, (1, VB): 6}, {}
    d._cap = lambda l, t: d._caps[(l, t)] if t == VB else 2
    T = np.array([[TIER_HOST, TIER_HOST, VB, VB, TIER_CPU, TIER_CPU], [TIER_HOST, TIER_HOST, VB] + [TIER_HOST] * 3], np.int64)
    SL = np.array([[0, 1, 0, 1, -1, -1], [0, 1, 0, 2, 3, 4]], np.int64)
    assert SC.CascadeSwapDriver._v100_rows_by_need(d, T, SL, [TIER_HOST, VB], NS(t3080=(), v100=(VB,))) == moves
    assert d._caps == {(0, VB): 2 + moves, (1, VB): 6 - moves}


def test_without_a_format_nothing_is_assumed(monkeypatch):
    from flliper.srt import formhp_expert_format as ef

    monkeypatch.setattr(ef, "current", lambda: 1 // 0)
    assert VR.arena_in_one_piece() is False
