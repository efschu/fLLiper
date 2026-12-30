# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-1111 part 3: the episode's end-dependent VRAM is re-priced at the ACTUAL prefix end before the booking.

Boot int9 (d78f04f825, log 065038), episodes 25/46: "V100 QSA planned for a prefix end 43831, the episode ends at 55799 (> +2048): the
V100's KV hold was booked for the planned end" -- the gate priced the episode at the planning event with fewer rows than the executor
started it with; the ARM already carries the actual max_ctx (exec.py), but the ask read plan.need_mib. reprice_end re-runs ONLY the
end-dependent sizing (vram) over the same cut with the household's current offer/caps; the executor calls it before the precheck.

Pinned (CPU):
  * within tol / verdict pf2a: the same plan object comes back;
  * a larger end grows tokens and the V100 KV hold exactly as a direct vram() at that end; the cut stays; end_repriced names the end;
  * a short offer / cap refuses by name (None, reason) -- the episode runs today's path, never on a short hold;
  * the executor's _qsa_check re-prices BEFORE the precheck (the boot's refusal becomes a pass), updates ep.plan, and the switch off
    restores the old refusal;
  * MUTANT: a reprice that keeps the old tokens is caught by the executor test (the precheck refuses again).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import types

import pytest

from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_qsa as Q
from flliper.srt import formhp_pf2b_stages as S


def _rates(name):
    return S.CardRates(name=name, gdn=((2048, 8.0),), qsa0=((2048, 27.0),), qsa_per_1k=0.1, moe_ms_per_row=0.05,
                       link_gbps=20.45, free_mib=30000.0, expert_mib=17000.0)


def _rs():
    return {c: _rates(c) for c in ("5090", "3080a", "3080b", "v100a", "v100b")}


def _fam():
    fam = [False] * 48
    for l in (3, 11, 19, 27, 35, 43, 47):
        fam[l] = True
    return fam


def _plan(prefix0=19968, tokens=23863):
    stages = [S.Stage("5090", 0, 41, 5), S.Stage("v100a", 41, 48, 2)]
    need, limit, swap, ok = S.vram(stages, 2048, prefix0 + tokens, 1, _fam(), _rs(), 2)
    return S.StagePlan(verdict="stages", reason="test", width=2048, micro_batches=12, stages=stages, steady_ms=100.0,
                       wall_ms=2000.0, pf2a_ms=2400.0, tokens=tokens, prefix0=prefix0, bound="test",
                       swap_mib=swap, need_mib=need, limit_mib=limit, vram_ok=ok, src="test")


def test_within_tol_and_pf2a_return_the_same_plan():
    p = _plan()
    got, why = S.reprice_end(p, p.prefix0 + p.tokens + 2048, rs=_rs())
    assert got is p and why == ""
    pf2a = S.StagePlan(verdict="pf2a", reason="x", width=2048, micro_batches=1, stages=[], steady_ms=0.0, wall_ms=1.0,
                       pf2a_ms=1.0, tokens=100, prefix0=0, bound="x", swap_mib={}, need_mib={}, limit_mib={}, vram_ok=True, src="t")
    got, why = S.reprice_end(pf2a, 10 ** 6, rs=_rs())
    assert got is pf2a and why == ""


def test_larger_end_grows_the_hold_exactly_like_vram():
    p = _plan()
    end = p.prefix0 + p.tokens + 12000
    got, why = S.reprice_end(p, end, rs=_rs())
    assert why == "" and got is not p
    assert got.tokens == end - p.prefix0 and got.end_repriced == end
    assert got.stages == p.stages and got.width == p.width          # the cut stays
    need, limit, swap, ok = S.vram(p.stages, 2048, end, 1, _fam(), _rs(), 2, episode_tokens=end - p.prefix0)
    assert got.need_mib == need and got.limit_mib == limit and got.swap_mib == swap and ok
    assert got.need_mib["v100a"] > p.need_mib["v100a"]              # the KV hold grew with the end


def test_short_offer_and_cap_stay_named_on_the_plan():
    """D2 (review to 787a436596): the re-priced plan comes BACK with its figures (vram_ok False) and the short is named in the reason;
    the booking decides it at the Hauptverteiler. None stays only for 'nothing to re-size'."""
    p = _plan()
    end = p.prefix0 + p.tokens + 12000
    got, why = S.reprice_end(p, end, rs=_rs(), cap_mib={"v100a": 1.0})
    assert got is not None and got.end_repriced == end and got.vram_ok is False      # the plan stays; the cap rides as its limit
    assert "re-priced" in why and "v100a" in why                                     # the short is named, never silent
    short = {"v100a": S.Offer("v100a", free_mib=10.0, ceiling_mib=0.0, lend_ok=False)}
    got, why = S.reprice_end(p, end, rs=_rs(), offers=short)
    assert got is not None and got.vram_ok is False and why                          # a short offer: same -- named on the plan, not refused
    generous = {"v100a": S.Offer("v100a", free_mib=30000.0, ceiling_mib=0.0, lend_ok=False)}
    got, why = S.reprice_end(p, end, rs=_rs(), offers=generous)
    assert got is not None and why == ""


def _run(plan, rest_rows, monkeypatch):
    ep = types.SimpleNamespace(prefix0=plan.prefix0, rest_rows=rest_rows, requests=1, v100_qsa=True, qsa_why="", plan=plan, ended=False)
    env = types.SimpleNamespace(v100_replies=lambda: None)
    run = X.EpisodeRun(ep, env, episode=25)
    run.plan = plan
    monkeypatch.setattr(S, "QSA_CAPABLE", frozenset({"5090", "3080a", "3080b", "v100a", "v100b"}))
    monkeypatch.setattr(Q, "refresh_capability", lambda replies=None: S.QSA_CAPABLE)   # the seats reported capable; no reset here
    from flliper.srt import formhp_pf2b_book as PB
    offers = {c: S.Offer(c, free_mib=1169.0, ceiling_mib=11792.0, lend_ok=True) for c in ("v100a", "v100b")}
    monkeypatch.setattr(PB, "offers", lambda *a, **k: offers)   # the household offer of boot int9 (free1169/ceil11792/lend1)
    monkeypatch.setattr(PB, "cover_caps", lambda *a, **k: {})
    return run, ep


def test_exec_qsa_check_reprices_before_the_precheck(monkeypatch):
    p = _plan()                                   # planned end 43831
    run, ep = _run(p, rest_rows=35831, monkeypatch=monkeypatch)   # actual end 55799 (the boot's episode 25)
    why = run._qsa_check(None)
    assert why is None, why
    assert run.plan.end_repriced == 55799 and ep.plan is run.plan
    assert run.plan.tokens == 55799 - p.prefix0


def test_exec_switch_off_restores_the_old_refusal(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_ENDREPRICE", "0")
    p = _plan()
    run, ep = _run(p, rest_rows=55831, monkeypatch=monkeypatch)   # +31968 beyond the plan: past the chunk-quantum tolerance (Q.prefix_tol() = 16384, decision 12.11.)
    why = run._qsa_check(None)
    assert why and "KV hold was booked for the planned end" in why
    assert run.plan is p                          # nothing re-priced


def _plan_3080(prefix0=19968, tokens=23863):
    stages = [S.Stage("5090", 0, 20, 5), S.Stage("3080a", 20, 41, 2)]   # a 3080-only plan: NO V100 QSA layer
    need, limit, swap, ok = S.vram(stages, 2048, prefix0 + tokens, 1, _fam(), _rs(), 2)
    return S.StagePlan(verdict="stages", reason="test", width=2048, micro_batches=12, stages=stages, steady_ms=100.0,
                       wall_ms=2000.0, pf2a_ms=2400.0, tokens=tokens, prefix0=prefix0, bound="test",
                       swap_mib=swap, need_mib=need, limit_mib=limit, vram_ok=ok, src="test")


def test_exec_reprices_even_without_a_v100_layer(monkeypatch):
    """A3a: the reprice runs for EVERY stages plan, not only one with V100 QSA -- the early return is AFTER the reprice. A 3080-only plan's
    staging ring / mirror cells / RoPE cache grow with the end too. MUTANT (source run): the early return moved back BEFORE the reprice ->
    reprice_end never called for this plan -> this test red."""
    import dataclasses
    p = _plan_3080()
    run, ep = _run(p, rest_rows=35831, monkeypatch=monkeypatch)
    assert not Q.v100_attn_layers(run.plan)                       # no V100 attn layer in this plan
    called = []

    def spy(plan, end, **kw):
        called.append(int(end))
        return dataclasses.replace(plan, tokens=int(end) - plan.prefix0, end_repriced=int(end)), ""

    monkeypatch.setattr(S, "reprice_end", spy)
    why = run._qsa_check(None)
    assert why is None
    assert called == [55799]                                      # the reprice ran for the 3080-only plan (A3a)
    assert run.plan.end_repriced == 55799 and ep.plan is run.plan


def test_reprice_refusal_without_a_v100_layer_writes_a_neutral_line(monkeypatch, caplog):
    """A3a (review): a reprice REFUSAL of a plan without a V100 attn layer names itself neutrally and writes NO V100-QSA line (Q.note_episode); a plan
    WITH a V100 layer keeps the QSA line. MUTANT (source run): the unconditional _qsa_note back -> the 3080-only part below goes red."""
    import logging
    noted = []
    monkeypatch.setattr(Q, "note_episode", lambda *a, **k: noted.append(a[4]))
    monkeypatch.setattr(S, "reprice_end", lambda plan, end, **kw: (None, "offer short for the new end"))
    p3 = _plan_3080()
    run, _ep = _run(p3, rest_rows=35831, monkeypatch=monkeypatch)
    with caplog.at_level(logging.INFO):
        why = run._qsa_check(None)
    assert why == "offer short for the new end"
    assert not noted                                                  # no V100-QSA line for a plan with no V100 layer
    assert any("ENDREPRICE-REFUSED" in r.getMessage() for r in caplog.records)
    pv = _plan()
    run2, _ep2 = _run(pv, rest_rows=35831, monkeypatch=monkeypatch)
    assert run2._qsa_check(None) == "offer short for the new end"
    assert noted and "end-reprice-refused" in noted[0]                # a V100 plan keeps its QSA line


def test_mutant_reprice_without_new_tokens_is_caught(monkeypatch):
    """MUTANT: reprice keeps the old tokens (the hold stays short) -> the executor's precheck refuses again (the boot's defect)."""
    p = _plan()
    real = S.reprice_end

    def stale(plan, prefix_end, **kw):
        got, why = real(plan, prefix_end, **kw)
        if got is not None and got is not plan:
            import dataclasses
            got = dataclasses.replace(got, tokens=plan.tokens, end_repriced=0)
        return got, why

    monkeypatch.setattr(S, "reprice_end", stale)
    run, ep = _run(p, rest_rows=55831, monkeypatch=monkeypatch)   # past the chunk-quantum tolerance
    why = run._qsa_check(None)
    assert why and "KV hold was booked for the planned end" in why
