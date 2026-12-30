# SPDX-License-Identifier: Apache-2.0
"""formhp-l3oomreserve-1103: the first-serve sync must not push a boot's OWN OOM raise back down.

Boot 230ap2 attempt one (boot auto-1103_021336, boot_weg2_dkrnfnvfp4bbar1sw311030212_d279c394bc_1103_021252.D.log):
the OOM observer raises card 0 ``1408 -> 1536 MiB`` for the next boot (real OOM at the prefill graph capture);
the SAME boot logs ``OOM-RESERVE card=0 lowered -> 1408 MiB (... boot auto-1103_011501: oom=False
margin=-186.9 serve=3246s busy=1022s)`` -- ``_first_serve`` wrote this boot's PLAN booking (computed BEFORE its own
OOM, from the PREVIOUS boot's records) over the raise; the parenthetical is the plan's KEEP note, not a lowering
decision, and the sync consults no margin/oom guard at all. The second attempt (..._022210.D.log, PLAN line 374:
floor=1808 = near-OOM 400 + OOM step 1408) shows the raise was really lost. The raised step stays
until a later CLEAN loaded boot lowers it stepwise. Tests pin: own uncought raise survives the sync; the PREVIOUS
verdict still lowers when this boot did not OOM; a CAUGHT raise (MUSS 3 give-back) does not block lowering. CPU only.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _bk(step):
    return vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=step,
                          oom_note=f"OOM step {step} MiB (boot auto-1103_011501: oom=False margin=-186.9)",
                          remainder_mib=512, remainder_note="")


def _led(tmp_path, booking_step, boot="auto-1103_021336"):
    path = str(tmp_path / "store.json")
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_bk(booking_step), key="K", boot=boot,
                        mem=object(), path=path, async_io=False, async_eval=False, totals_mib=(32607, 20480, 20480))
    return led, path


def _seed_store(path, step):
    with open(path, "w") as fh:
        json.dump({"K": {"t": 1.0, "cards": {"0": {"oom_step_mib": step,
                 "events": [{"kind": "up", "boot": "auto-1103_021336", "old": 1408, "new": step}]}}}}, fh)


def test_own_raise_survives_the_first_serve_sync(tmp_path):
    led, path = _led(tmp_path, booking_step=1408)
    _seed_store(path, 1536)  # the observer already wrote the raise for the NEXT boot
    led._step = {"old": 1408, "new": 1536, "t": 0.0, "caught": False, "rescinded": False}
    led._first_serve()
    assert vl.card_entry("K", 0, path)["oom_step_mib"] == 1536  # OLD shape: wrote the stale booking 1408 back


def test_previous_verdict_still_lowers_without_own_raise(tmp_path):
    led, path = _led(tmp_path, booking_step=1408)
    _seed_store(path, 1536)
    led._first_serve()  # no own raise: the previous verdict's lowering behaves as before
    assert vl.card_entry("K", 0, path)["oom_step_mib"] == 1408


def test_caught_raise_does_not_block_lowering(tmp_path):
    led, path = _led(tmp_path, booking_step=1408)
    _seed_store(path, 1536)
    led._step = {"old": 1408, "new": 1536, "t": 0.0, "caught": True, "rescinded": False}
    led._first_serve()
    assert vl.card_entry("K", 0, path)["oom_step_mib"] == 1408
