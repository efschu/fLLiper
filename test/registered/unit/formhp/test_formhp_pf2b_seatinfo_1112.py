# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b F3 (review of 7e2510baaa, 12.11.): install_seat reads the compute part's handshake words AFTER the boot capture.

The words (``stage_compute``, ``stage_bytes``: pool_mib, graph_need_mib) were read before ``boot_capture`` and never refreshed: the host saw 0 and refused every V100
episode ("graph not measured"). Pinned through install_seat + reply_info with a boot_capture hook that measures: the reply carries the measured numbers.
Source mutant: dropping the second read -> red."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_einecode_s5a_seat_1110 import GEOM, _reset  # noqa: E402,F401

from flliper.srt import formhp_card_profile as CP  # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS  # noqa: E402


def _measured_world(monkeypatch):
    st = {"captured": False}
    monkeypatch.setattr(C1, "boot_capture", lambda svc: st.update(captured=True))
    monkeypatch.setattr(C1, "stage_compute_info", lambda: {"stage_compute": int(st["captured"]), "boot_capture": int(st["captured"])})
    monkeypatch.setattr(C1, "stage_bytes_info", lambda: ({"graph_need_mib": 160, "pool_mib": 96, "rewire_pending_mib": 12} if st["captured"]
                                                         else {"graph_need_mib": 0, "pool_mib": 0, "rewire_pending_mib": 0}))
    monkeypatch.setattr(C1, "probe_qsa", lambda: {"qsa": 0, "qsa_why": "test"})
    return st


def test_the_handshake_of_an_installed_seat_carries_the_numbers_the_boot_capture_measured(monkeypatch):
    st = _measured_world(monkeypatch)
    svc = SS.install_seat(rank=3, host_rank=0, device=torch.device("cpu"), profile=CP.SM70, geometry=dict(GEOM), bdfs={3: "0000:14:00.0"})
    assert st["captured"]
    info = svc.reply_info()
    assert info["stage_compute"] == 1 and info["boot_capture"] == 1
    assert info["stage_bytes"] == {"graph_need_mib": 160, "pool_mib": 96, "rewire_pending_mib": 12}


def test_mutant_without_the_second_read_the_host_sees_zeros(monkeypatch):
    st = _measured_world(monkeypatch)
    monkeypatch.setattr(SS, "_read_compute_infos", (lambda orig: (lambda svc, _n=[0]: (_n.__setitem__(0, _n[0] + 1), orig(svc) if _n[0] == 1 else None)[1]))(SS._read_compute_infos))
    svc = SS.install_seat(rank=3, host_rank=0, device=torch.device("cpu"), profile=CP.SM70, geometry=dict(GEOM), bdfs={3: "0000:14:00.0"})
    with pytest.raises(AssertionError):
        assert svc.reply_info()["stage_bytes"]["pool_mib"] == 96
