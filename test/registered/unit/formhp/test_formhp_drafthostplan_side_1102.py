# SPDX-License-Identifier: Apache-2.0
"""formhp-drafthostplan-side-1102: beside a PDCONC side read the DFLASH draft plans from the device indptrs, not the host mirror.

230y restart and 230z: TP0 died on ``FI-PLAN-INDPTR`` (the host-planned kv_indptr differed from the
device's) each time while a side read ran a prefill chunk on thread B beside the decoding seats."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_pdconc as P
from flliper.srt.layers.attention import flashinfer_backend as fb
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _spec():
    return types.SimpleNamespace(host_lens_exact=True, draft_token_num=8, ragged_verify_layout=None)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_DFLASH_HOST_PLAN_SIDE_GUARD", raising=False)
    monkeypatch.setattr(P, "side_read_active", lambda: False)
    monkeypatch.setattr(P, "side_chunk_in_flight", lambda: False)


def _plan():
    lens = torch.tensor([137408, 179526, 4096], dtype=torch.int32)
    return fb._draft_host_plan(_spec(), 3, lens, None, False)


def test_without_a_side_read_the_host_plan_is_used():
    hp = _plan()
    assert hp is not None and hp.check_device


def test_repro_a_side_read_plans_from_the_device(monkeypatch):
    monkeypatch.setattr(P, "side_read_active", lambda: True)
    assert _plan() is None


def test_a_side_chunk_in_flight_plans_from_the_device(monkeypatch):
    monkeypatch.setattr(P, "side_chunk_in_flight", lambda: True)
    assert _plan() is None


def test_notaus_keeps_the_host_plan_beside_a_side_read(monkeypatch):
    monkeypatch.setattr(P, "side_read_active", lambda: True)
    monkeypatch.setenv("FLLIPER_DFLASH_HOST_PLAN_SIDE_GUARD", "0")
    assert _plan() is not None
