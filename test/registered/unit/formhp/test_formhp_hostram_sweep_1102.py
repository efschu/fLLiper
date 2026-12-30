"""formhp-hostram-sweep-1102 (host RAM warns, it never refuses / parks / defers; NF 230t: the ZC host-RSS brake switched the decode assist off at its first plan):
the remaining host-RAM gates are opt-in now. Pinned: the three ENFORCE switches default OFF (= warn), the dual front's stage-2 P sleep and the phase flip's host-headroom deferral
carry the warn-only branch in front of the old gate (the pure verdict functions are unchanged: their own tests stay green), and the switches turn the old gate back on."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect

import pytest

from flliper.srt.environ import envs


def test_the_enforce_switches_default_to_warning(monkeypatch):
    for n in ("FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE", "FLLIPER_PDFLIP_DUAL_P_SLEEP_HOST_ENFORCE", "FLLIPER_FLIP_HOST_HEADROOM_ENFORCE"):
        monkeypatch.delenv(n, raising=False)
        assert getattr(envs, n).get() is False, n
        monkeypatch.setenv(n, "1")
        assert getattr(envs, n).get() is True, n


def test_the_dual_sleep_gate_is_a_warning_unless_enforced():
    from flliper.srt.pdflip import front

    src = inspect.getsource(front)
    i = src.index("host_ok = _ddp.host_allows_sleep(_mem_available_bytes(), rd[\"weights_bytes\"])")
    blk = src[i:i + 1800]
    assert "FLLIPER_PDFLIP_DUAL_P_SLEEP_HOST_ENFORCE.get()" in blk and "host_ok = True" in blk and "WARNING ONLY" in blk
    from flliper.srt.pdflip import dual_d_priority as DP

    GiB = 2**30
    assert DP.host_allows_sleep(17 * GiB, 10 * GiB) and not DP.host_allows_sleep(15 * GiB, 10 * GiB)    # the pure verdict is untouched


def test_the_flip_host_headroom_deferral_is_a_warning_unless_enforced():
    from flliper.srt.managers import phase_flip_runtime as pfr

    src = inspect.getsource(pfr)
    i = src.index("allow_host, escalated, host_detail = flip_host_headroom_verdict(")
    blk = src[i:i + 2200]
    assert "FLLIPER_FLIP_HOST_HEADROOM_ENFORCE.get()" in blk and "allow_host = True" in blk and "WARNING ONLY" in blk
    GB = 1024 ** 3
    allow, _esc, detail = pfr.flip_host_headroom_verdict(10 * GB, 20 * GB, 0)
    assert allow is False and "DEFERRED-HOST-RAM" in detail                                            # the pure verdict is untouched
