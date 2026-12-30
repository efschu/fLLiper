# SPDX-License-Identifier: Apache-2.0
"""formhp-sidepool-1102 v2: the ledger names booked > NVML total once per prefill pass. CPU only, plain pytest.

230w card 0: "VRAMLEDGER OOM ... booked=33260 open scopes={kept pass pool 2506, prefill chunk 878, chunk room lent 539}" -- booked over the
card's total 32607 MiB, silent until the OOM (the stale kept-pool scope, see test_formhp_widenledger_1102). Pinned: a hold that crosses the total logs
``OVERBOOKED`` (names, sum, excess); within one prefill pass a second hold is quiet unless the excess grows by 256 MiB; a new pass is named again
(review 4: not one line per hold of a WIDEN pass); below the total nothing is said; FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK=0 = silent.
"""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_vramledger_1029 as T  # noqa: E402,F401 -- fixtures (_store)
from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
pytestmark = pytest.mark.usefixtures("card_free")


def _led():
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(), key="k", boot="t1",
                        mem=FakeMem(total_mib=32111, free_mib=30000))      # the card reads free, the BOOKS overflow: what the line is for
    led.book("weights", 27000, "load")
    led.book("kv", 1500, "pools")
    return led


def _said(caplog):
    return [r.getMessage() for r in caplog.records if "OVERBOOKED" in r.getMessage()]


def test_repro_230w_kept_pool_chunk_and_room_over_the_total_are_named(caplog, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK", raising=False)
    led = _led()
    with caplog.at_level(logging.WARNING):
        led.hold("kept pass pool (FORMHP-PFPOOL)", 2506)
        assert _said(caplog) == []  # 31006 < 32607
        led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 878)  # 31884: still under
        led.hold("extra decode round", 1200)  # 33084 > 32607
    msgs = _said(caplog)
    assert len(msgs) == 1 and "booked 33084 MiB > NVML total 32607 MiB by 477 MiB" in msgs[0] and "extra decode round" in msgs[0]
    assert "kept pass pool" in msgs[0] and led.overbooked == 1


def test_once_per_pass_a_bigger_excess_or_a_new_pass_is_named_again(caplog, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK", raising=False)
    pid = {"v": 7}
    monkeypatch.setattr(PP, "last_pass", lambda: {"id": pid["v"]})
    led = _led()
    with caplog.at_level(logging.WARNING):
        led.hold("a", 5000)  # 33500: over by 893
        led.hold("a", 5100)  # same pass, +100: quiet
        led.hold("a", 5400)  # same pass, +400 more: named again
        pid["v"] = 8
        led.hold("a", 5400)  # a new pass: named again
    assert len(_said(caplog)) == 3


def test_the_switch_off_is_silent_and_nothing_is_refused(caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK", "0")
    led = _led()
    with caplog.at_level(logging.WARNING):
        led.hold("a", 9000)
    assert _said(caplog) == [] and led.scopes["a"] == 9000.0
