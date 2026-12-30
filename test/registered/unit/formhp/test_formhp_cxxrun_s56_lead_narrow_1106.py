# SPDX-License-Identifier: Apache-2.0
"""§56 (230dz under agent load: 367 key_unarmed + 59 no_chain rounds outside the RUN in 3 min):
CXXWARM arms ONLY narrow tail keys (masked adaptive-K form), the lead search filtered ``not narrow`` and so found no lead at every batch change.
A batch change bs6 -> bs5 -> bs6 with both sampling families must find its key (0 refusals); the old filter goes red; the refusal names its details."""

from __future__ import annotations

import logging
import types

import pytest
import torch

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402


def _samp_batch(n=1):
    t = lambda v: torch.tensor([v])  # noqa: E731
    si = types.SimpleNamespace(is_all_greedy=False, need_top_k_sampling=False, need_top_p_sampling=False, need_min_p_sampling=False,
                               temperatures=t(0.7), top_ks=t(1 << 30), top_ps=t(1.0), min_ps=t(0.0))
    return types.SimpleNamespace(sampling_info=si, spec_info=types.SimpleNamespace(max_top_k=1 << 30, uniform_top_k_value=1 << 30),
                                 reqs=[object()] * n)


def _greedy_batch(n=1):
    return types.SimpleNamespace(sampling_info=types.SimpleNamespace(is_all_greedy=True), spec_info=None, reqs=[object()] * n)


def _run(monkeypatch, narrow_only=True):
    monkeypatch.delenv("FLLIPER_FORMHP_SELACC_FAMILY", raising=False)
    try:
        from flliper.srt.speculative import dflash_worker_v2 as dw

        monkeypatch.setattr(dw, "_verify_adjust_noop", lambda si: True)
    except Exception:  # noqa: BLE001
        pass
    st = dfr.DfRun.__new__(dfr.DfRun)
    st.w = types.SimpleNamespace(_draft_chain=types.SimpleNamespace(mode="armed"))
    st.counts, st._said = {}, set()
    entries = {}
    for bs in range(1, 7):   # CXXWARM's 12 keys: bs1..6 x {greedy, selacc}, all track=True / interval=256 / narrow
        for samp in (None, ("selacc",)):
            entries[(bs, True, 256, True, samp)] = types.SimpleNamespace(state="armed", lead={"i0": 0}, program=object(), outs=object())
    ct = types.SimpleNamespace(entries=entries)
    dff = types.SimpleNamespace(entries={(bs, "p"): types.SimpleNamespace(state="pass") for bs in range(1, 7)})
    return st, ct, dff


def _changes(st, ct, dff) -> int:
    refused = 0
    for bs in (6, 5, 6, 1, 6):
        for mk, samp in ((_greedy_batch, None), (_samp_batch, ("selacc",))):
            got = st._lead_keys(mk(bs), ct, dff, bs)
            if isinstance(got, str):
                refused += 1
                continue
            assert got[1] == (bs, True, 256, True, samp) and got[2] is ct.entries[got[1]]
    return refused


def test_a_batch_change_bs6_bs5_bs6_finds_a_narrow_key_for_both_sampling_families(monkeypatch):
    st, ct, dff = _run(monkeypatch)
    assert _changes(st, ct, dff) == 0


def test_danger_the_old_wide_only_filter_goes_red(monkeypatch):
    """Mutant: the lead search wants a NON-narrow key again (what the old filter saw: no narrow key) -> every batch change of the production key set
    is refused and the check above fails."""
    class WideOnly(dict):
        def items(self):
            return [(k, e) for k, e in dict.items(self) if not k[3]]

    st, ct, dff = _run(monkeypatch)
    ct.entries = WideOnly(ct.entries)
    assert _changes(st, ct, dff) == 10
    with pytest.raises(AssertionError):
        assert _changes(st, ct, dff) == 0


def test_the_wide_key_is_still_found_when_the_runtime_is_not_masked(monkeypatch):
    st, ct, dff = _run(monkeypatch)
    wide = (3, True, 256, False, None)
    ct.entries[wide] = types.SimpleNamespace(state="armed", lead={"i0": 0}, program=object(), outs=object())
    st.ak_fn = lambda: types.SimpleNamespace(_masked_on=False)
    assert st._lead_keys(_greedy_batch(3), ct, dff, 3)[1] == wide      # the form of the adaptive-K runtime goes first
    st.ak_fn = lambda: types.SimpleNamespace(_masked_on=True)
    assert st._lead_keys(_greedy_batch(3), ct, dff, 3)[1] == (3, True, 256, True, None)


def test_a_refusal_names_the_keys_it_looked_at_and_each_detail_is_counted(monkeypatch, caplog):
    st, ct, dff = _run(monkeypatch)
    for k in list(ct.entries):
        if k[0] == 2:
            ct.entries[k].lead = None
    why = st._lead_keys(_greedy_batch(2), ct, dff, 2)
    assert isinstance(why, str) and "keys at bs=2 armed=2 sampling_match=1 with_lead=0" in why and "bs2/track=True/interval=256/narrow[armed,no_lead]" in why
    dfr.NO_DETAILS.clear()
    with caplog.at_level(logging.INFO, logger=dfr.logger.name):
        st._no("key_unarmed", "A")
        st._no("key_unarmed", "A")
        st._no("key_unarmed", "B")
    txt = " ".join(r.getMessage() for r in caplog.records)
    assert "NEW DETAIL (B)" in txt and "NEW DETAIL (A)" not in txt          # the first detail is the line of the reason itself
    assert dfr.no_detail_text("key_unarmed").startswith("A x2 | B x1")


def test_the_defect_line_carries_the_details(monkeypatch, caplog):
    from flliper.srt.speculative import formhp_round_run_sched as rs

    dfr.NO_DETAILS.clear()
    dfr.NO_DETAILS["key_unarmed"] = {"no armed tail key for bs 1": 5}
    sc = rs.SchedRun.__new__(rs.SchedRun)
    if sc is None:
        pytest.skip("no RunSched class")
    sc.fallbacks = {}
    with caplog.at_level(logging.ERROR, logger=rs.logger.name):
        sc.fallback("key_unarmed")
    assert any("detail=[no armed tail key for bs 1 x5]" in r.getMessage() for r in caplog.records)


# -- §62 (item 0b): the variant captured AFTER READY in 230ea, and the warm phases' own Python rounds are no defect ----------------------------
def test_62_cxxwarm_warms_the_agents_mix_of_top_k20_top_p_rows_with_greedy_rows_for_every_bs_above_one(monkeypatch):
    from flliper.srt import formhp_cxxwarm as cw

    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "0")   # CX1B3: the phase route; with the sweep the agent mix is one of the twelve swept variants (SELACC_SWEEP_BASE)

    for bs in range(2, 7):
        mixes = dict(cw.variant_mixes(bs))
        assert "mixagent" in mixes, bs
        rows = mixes["mixagent"]
        assert len(rows) == bs and any(r.get("top_k") == 20 and r.get("top_p") == 0.95 for r in rows) and any(r.get("temperature") == 0.0 for r in rows)
    assert "mixagent" not in dict(cw.variant_mixes(1))
    names = {p.name for p in cw.plan(6, 2048, 8, 16384)}
    assert {f"varmixagent-bs{k}" for k in range(2, 7)} <= names


def test_62_a_warm_phases_python_round_is_counted_apart_and_a_service_round_is_a_defect(caplog):
    from flliper.srt.speculative import formhp_round_run_sched as rs

    st = rs.SchedRun.__new__(rs.SchedRun)
    st.fallbacks, st.warm_fallbacks = {}, {}
    with caplog.at_level(logging.ERROR, logger=rs.logger.name):
        assert st.fallback("selacc_capture", warm=True) is False
    assert st.fallbacks == {} and st.warm_fallbacks == {"selacc_capture": 1}
    assert not any("DEFECT" in r.getMessage() for r in caplog.records)
    with caplog.at_level(logging.ERROR, logger=rs.logger.name):
        st.fallback("selacc_capture")
    assert st.fallbacks == {"selacc_capture": 1} and any("DEFECT not_in_run reason=selacc_capture" in r.getMessage() for r in caplog.records)
    warm = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="cxxwarm-x")])
    from flliper.srt import formhp_cxxwarm as cw

    assert rs._warm_batch(types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=cw.RID_PREFIX + "greedy-bs1-0")])) is True
    assert rs._warm_batch(types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="abc")])) is False and warm is not None
