# SPDX-License-Identifier: Apache-2.0
"""formhp-decodeutil-1026: the D host-gap switches are ON under Form B with a DFLASH drafter. CPU only.

Pinned:
  * every FORMB_HOSTGAP_SWITCHES switch reads ON through its own reader (the deferred length read and its stages, the sync-free
    plan / window pool, early draft, fused accept sync) when FLLIPER_FORMHP=1 and the drafter is DFLASH (or unset);
  * CANON_ORDER is not part of it; the flip forms (no FLLIPER_FORMHP) and a Form B MTP drafter keep the profile row (off);
  * an explicitly set value still wins (0 stays off).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.pdflip import form as F
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ALL = F.FORMB_HOSTGAP_SWITCHES + ("FLLIPER_BARLINK_BAR1_CANON_ORDER",)


@pytest.fixture
def clean_env(monkeypatch):
    for k in _ALL + ("FLLIPER_FORMHP", "FLLIPER_FORMHP_DRAFTER", F.FORM_ENV):
        monkeypatch.delenv(k, raising=False)
    from flliper.srt.managers import pdflip_d_hostgap as hg

    hg._profile_switch_on.cache_clear()
    yield monkeypatch
    hg._profile_switch_on.cache_clear()


def _readers():
    from flliper.srt.distributed.device_communicators.barlink_bar1 import canon_order_on
    from flliper.srt.environ import envs
    from flliper.srt.managers import pdflip_d_hostgap as hg
    from flliper.srt.speculative.dflash_worker_v2 import accept_sync_fused_on

    hg._profile_switch_on.cache_clear()
    return {
        "FLLIPER_PDFLIP_D_DEFER_SEQ_LENS_CPU": hg.defer_seq_lens_cpu_on(),
        "FLLIPER_PDFLIP_D_DEFER_REBUILD": hg.defer_rebuild_on(),
        "FLLIPER_PDFLIP_D_EARLY_DRAFT": hg.early_draft_on(),
        "FLLIPER_DFLASH_PLAN_SYNC_FREE": bool(envs.FLLIPER_DFLASH_PLAN_SYNC_FREE.get()),
        "FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE": bool(envs.FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE.get()),
        "FLLIPER_DFLASH_ACCEPT_SYNC_FUSED": accept_sync_fused_on(),
        "FLLIPER_BARLINK_BAR1_CANON_ORDER": canon_order_on(),
    }


def test_switch_set_is_the_hg_base_plus_early_draft_and_fused_accept():
    assert set(F.FORMB_HOSTGAP_SWITCHES) == set(F.HG_BASE_SWITCHES) | {
        "FLLIPER_PDFLIP_D_EARLY_DRAFT", "FLLIPER_DFLASH_ACCEPT_SYNC_FUSED"}
    assert "FLLIPER_BARLINK_BAR1_CANON_ORDER" not in F.FORMB_HOSTGAP_SWITCHES


@pytest.mark.parametrize("drafter", ["", "dflash2", "dflash"])
def test_formb_dflash_turns_every_switch_on(clean_env, drafter):
    clean_env.setenv("FLLIPER_FORMHP", "1")
    if drafter:
        clean_env.setenv("FLLIPER_FORMHP_DRAFTER", drafter)
    got = _readers()
    assert all(got[k] for k in F.FORMB_HOSTGAP_SWITCHES), got
    assert got["FLLIPER_BARLINK_BAR1_CANON_ORDER"] is False


def test_no_formb_keeps_the_row_default(clean_env):
    got = _readers()
    assert not any(got.values()), got


def test_formb_with_mtp_drafter_keeps_the_row_default(clean_env):
    clean_env.setenv("FLLIPER_FORMHP", "1")
    clean_env.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    got = _readers()
    assert not any(got.values()), got


def test_explicit_zero_wins_under_formb(clean_env):
    clean_env.setenv("FLLIPER_FORMHP", "1")
    for k in F.FORMB_HOSTGAP_SWITCHES:
        clean_env.setenv(k, "0")
    got = _readers()
    assert not any(got[k] for k in F.FORMB_HOSTGAP_SWITCHES), got


def test_formb_default_reads_the_passed_mapping_first(clean_env):
    assert F.formb_hostgap_default("FLLIPER_PDFLIP_D_EARLY_DRAFT", {"FLLIPER_FORMHP": "1"}) is True
    assert F.formb_hostgap_default("FLLIPER_PDFLIP_D_EARLY_DRAFT", {"FLLIPER_FORMHP": "0"}) is None
    assert F.formb_hostgap_default("FLLIPER_BARLINK_BAR1_CANON_ORDER", {"FLLIPER_FORMHP": "1"}) is None
    assert F.profile_switch_default("FLLIPER_DFLASH_PLAN_SYNC_FREE", False, {"FLLIPER_FORMHP": "1"}) is True


# ---------------------------------------------------------------------------------------------------------------------------
# the host-sync census (DFLASH-SYNC-ROUND) runs by default under Form B
# ---------------------------------------------------------------------------------------------------------------------------


def test_sync_trace_plan(clean_env):
    from flliper.srt.speculative import dflash_worker_v2 as dw

    clean_env.delenv("FLLIPER_DEBUG_DFLASH_SYNC_TRACE", raising=False)
    assert dw.dflash_sync_trace_plan() == (0, 0)
    clean_env.setenv("FLLIPER_FORMHP", "1")
    assert dw.dflash_sync_trace_plan() == (dw.SYNC_TRACE_FORMB_ROUNDS, dw.SYNC_TRACE_FORMB_SKIP)
    clean_env.setenv("FLLIPER_DEBUG_DFLASH_SYNC_TRACE", "0")
    assert dw.dflash_sync_trace_plan() == (0, 0)  # explicit off wins
    clean_env.setenv("FLLIPER_DEBUG_DFLASH_SYNC_TRACE", "5")
    assert dw.dflash_sync_trace_plan() == (5, 0)  # explicit = the old behaviour


def test_sync_trace_skips_then_traces_budget_rounds(monkeypatch, caplog):
    import logging
    import warnings

    from flliper.srt.speculative import dflash_worker_v2 as dw

    monkeypatch.setattr(dw.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dw.torch.cuda, "get_sync_debug_mode", lambda: 0)
    monkeypatch.setattr(dw.torch.cuda, "set_sync_debug_mode", lambda m: None)

    class _Mode:
        def is_extend(self):
            return False

        def is_idle(self):
            return False

    class _Batch:
        forward_mode = _Mode()
        is_extend_in_batch = False

    calls = []

    def fn(batch):
        calls.append(1)
        warnings.warn("called a synchronizing CUDA operation")
        return len(calls)

    traced = dw._dflash_sync_traced(fn, 2, 0, skip=3)
    with caplog.at_level(logging.WARNING, logger=dw.logger.name):
        for _ in range(7):
            traced(_Batch())
    rounds = [r.getMessage() for r in caplog.records if "DFLASH-SYNC-ROUND" in r.getMessage()]
    assert len(calls) == 7
    assert rounds == ["DFLASH-SYNC-ROUND rank=0 round=1 syncs=1", "DFLASH-SYNC-ROUND rank=0 round=2 syncs=1"]
    assert sum("DFLASH-SYNC-SITE" in r.getMessage() for r in caplog.records) == 1  # one site, named once
