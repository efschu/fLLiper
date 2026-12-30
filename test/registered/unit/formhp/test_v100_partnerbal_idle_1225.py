# SPDX-License-Identifier: Apache-2.0
"""v100-1225: the partners' balance step sits in the plan that FORMHP-BUFSWAP replaces. A server whose exchanges the buffer swap decides says so instead of "partnerbal on". CPU only."""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_partner_balance as pb  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BSP  # noqa: E402
from flliper.srt.layers.moe import formhp_ram_refill as RAM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(pb.ENV_ON, raising=False)
    pb.replaced_by("")
    yield
    pb.replaced_by("")


def _attach(tmp_path, monkeypatch, breaks=False):
    """The construction's own function with a lane board on disk; the executor itself is a stand-in (its own tests build it)."""
    def host(*a, **kw):
        if breaks:
            raise RuntimeError("no executor")
        return types.SimpleNamespace(name="host")
    monkeypatch.setattr(BX, "BufSwapHost", host)
    monkeypatch.setattr(RAM, "attach_ram_source", lambda driver: None)
    monkeypatch.setenv(BSP.ENV_ON, "1")
    tables = types.SimpleNamespace(cpu_row=np.full((1, 4), -1, np.int64))
    driver = types.SimpleNamespace(form_marlin=types.SimpleNamespace(ring_path=str(tmp_path / "ring")), executor=types.SimpleNamespace(tables=tables), device=None)
    fc._attach_bufswap(driver, types.SimpleNamespace(path=str(tmp_path / "mail"), n_seats=2, codec=None), "")
    return driver


def _balance():
    b = pb.PartnerBalance([1, 2], layers=2, top_k=4)
    b.on_skew([[10.0, 12.0], [11.0, 13.0]], {"seat_sum_med_ms": [0.022, 0.024], "last_share": [0.4, 0.6]})
    return b


def test_a_server_with_the_buffer_swap_says_that_the_balance_does_nothing(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        assert _attach(tmp_path, monkeypatch)._bufswap is not None
    assert "FORMHP-PARTNERBAL IDLE: FORMHP-BUFSWAP decides the exchanges" in caplog.text
    b = _balance()
    assert b.summary().startswith("partnerbal idle(FORMHP-BUFSWAP) partner_finish_ms=t1:0.02,t2:0.02 "), "the finish times are measured all the same"
    assert b.on_line().startswith("FORMHP-PARTNERBAL idle(FORMHP-BUFSWAP): ")


def test_without_it_the_line_is_as_it_was_and_the_switch_wins(tmp_path, monkeypatch, caplog):
    assert _balance().summary().startswith("partnerbal on ") and _balance().on_line().startswith("FORMHP-PARTNERBAL ON: ")
    with caplog.at_level(logging.INFO):
        assert _attach(tmp_path, monkeypatch, breaks=True)._bufswap is None
    assert "IDLE" not in caplog.text and pb.state() == "on", "an executor that was not attached replaces nothing"
    monkeypatch.setenv(pb.ENV_ON, "0")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        pb.replaced_by("FORMHP-BUFSWAP")
    assert "IDLE" not in caplog.text and _balance().summary().startswith("partnerbal off ")


def test_the_effect_table_does_not_count_it_as_active(monkeypatch):
    said = []
    monkeypatch.setattr(fe, "set_active", lambda name, n: said.append((name, n)))
    _balance()
    pb.replaced_by("FORMHP-BUFSWAP")
    _balance()
    assert [n for name, n in said if name == pb.FE] == [1, 0]
