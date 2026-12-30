# SPDX-License-Identifier: Apache-2.0
"""The exchange beside the rounds, on five cards in five processes (swap_rounds_world_1228), with experts whose size differs from layer to layer and who are two fields a row, as GGUF's are: every way of an expert between two
cards, into the RAM and out of it, the rows the 5090 lends and gives back, copies that break. In every round every expert is read whole, once, by whoever's table names him."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import swap_rounds_world_1228 as W  # noqa: E402
import test_formhp_swap_rounds_1228 as R  # noqa: E402
from test_formhp_swap_rounds_1228 import _clean  # noqa: E402, F401

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    W.use("gguf")
    c = W.Partners(tmp_path_factory.mktemp("five") / "file")
    yield c
    c.close()
    W.use("exl3")


def test_the_layers_differ_in_size():
    W.use("gguf")
    assert len({(g, d) for g, d in zip(W.GU, W.DN)}) == W.L == 3 and max(g + d for g, d in zip(W.GU, W.DN)) == W.STRIDE
    W.use("exl3")
    assert set(zip(W.GU, W.DN)) == {(72, 56)}


@pytest.mark.parametrize("off, order", [("none", o) for o in R.ORDERS] + [("all of them", "by lot")])
def test_every_round_finds_every_expert_once_and_whole(monkeypatch, cards, off, order):
    R.test_every_round_finds_every_expert_once_and_whole(monkeypatch, cards, off, order, True)


@pytest.mark.parametrize("who, moment", [("a prompt", "under way"), ("the K/V", "there"), ("the pipeline", "the switch is open")])
def test_somebody_takes_rows_while_the_exchange_is_at_work(monkeypatch, cards, who, moment):
    R.test_somebody_takes_rows_while_the_exchange_is_at_work(monkeypatch, cards, "none", who, moment)


@pytest.mark.parametrize("stops, refuses", [(None, 1), (1, 1)])
def test_a_copy_that_breaks_leaves_the_row_to_nobody(monkeypatch, cards, stops, refuses):
    R.test_a_copy_that_breaks_leaves_the_row_to_nobody(monkeypatch, cards, "by lot", stops, refuses)


@pytest.mark.parametrize("way", W.WAYS_OUT)
def test_he_leaves_a_v100_by_every_way(monkeypatch, cards, way):
    R.test_he_leaves_a_v100_while_he_is_copied_out_of_his_row(monkeypatch, cards, way, True)


def test_the_world_sees_a_wrong_order(monkeypatch, cards):
    R.test_the_world_sees_a_wrong_order(monkeypatch, cards, next(iter(R.WRONG)))
