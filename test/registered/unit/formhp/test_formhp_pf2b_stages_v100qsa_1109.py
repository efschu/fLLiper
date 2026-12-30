"""formhp-pf2b-v100qsa-plan-1109 (Teil 1c; answers P1-P4, 09.11.): the stage planner PRICES
QSA layers on the V100 instead of excluding them.

* the seed is the MEASURED v100graph rate (src G), QSA converted to the prefix-free base; a later measurement keeps replacing it (P2);
* new cost items: the fp16 KV hold (2112 B / token / QSA layer), the KV_IN receive buffer (1120 B / prefix token / layer), the RoPE table (per
  episode), the select workspace, KV_OUT / KV_IN over the link of EVERY non-5090 card (P1);
* a layer lands on a V100 when that is cheaper; it is excluded ONLY for correctness: capability not reported (P3: no report = not capable, named once
  per boot), the request ends beyond the staged-YaRN stage-1 limit, the episode has image positions (False) or is not KNOWN to be text-only (None, P4:
  the planner never sees the batch's mm_inputs; in doubt no V100 QSA, the episode is planned and run, never refused);
* every danger point has a mutant test: the invariant is a ``check_*`` function, the mutant test patches the module and the check must go RED.

CPU only (box_pytest.sh). No bit-equality.
"""

from __future__ import annotations

import dataclasses as dc
import importlib.util
import itertools
import json
import logging
import os
import sys
import threading
import time

import pytest

from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")

CAP = frozenset({"v100a", "v100b"})
MIB = float(1 << 20)
ROWS = [13440] * 5
PRE = 32768
_REAL_RATES = S.rates   # the tests that monkeypatch S.rates with crafted_rates must not recurse


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.ENV, S.RUNNER_ENV, S.ORDER_ENV, S.V100_QSA_ENV, S.V100_GRAPH_ENV, S.SEGMENTS_ENV, "FLLIPER_FORMHP_PF2B_PLE_LAYERS"):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    S.set_ple_layers({1})
    yield
    S.set_ple_layers({1})
    S.reset_for_tests()


def crafted_rates():
    """Rates where a V100 QSA layer is clearly the cheapest one that is left: 3080 QSA x4, fast V100 owners (the real seed is close to a tie at deep
    prefix, this makes the cost decision unambiguous)."""
    rs = _REAL_RATES()
    for c in ("3080a", "3080b"):
        rs[c] = dc.replace(rs[c], qsa0=tuple((w, 4.0 * v) for w, v in rs[c].qsa0), qsa_per_1k=4.0 * rs[c].qsa_per_1k)
    for c in ("v100a", "v100b"):
        rs[c] = dc.replace(rs[c], moe_ms_per_row=20.0 / 4096.0)
    return rs


def v100_attn(p):
    return sum(st.attn for st in p.stages if st.card in S.V100_CARDS)


def _drop(kind):
    """A mutant of ``no_qsa_reasons`` that forgets ONE correctness reason."""
    real = S.no_qsa_reasons

    def mutant(prefix_end, v100_qsa):
        out = {}
        for c, why in real(prefix_end, v100_qsa).items():
            keep = [w for w in why.split("+") if not w.startswith(kind)]
            if keep:
                out[c] = "+".join(keep)
        return out
    return mutant


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the seed: measured, prefix-free (P2)
# ---------------------------------------------------------------------------------------------------------------------------------------------

GRAPH = {"v100a": {"gdn": {2048: 8.2007, 4096: 16.2212, 8192: 33.1059}, "qsa": {2048: 29.5491, 4096: 53.8368, 8192: 103.6160}},
         "v100b": {"gdn": {2048: 8.393, 4096: 16.472, 8192: 33.272}, "qsa": {2048: 29.559, 4096: 53.792, 8192: 107.753}}}


def check_seed_measured_and_prefix_free(seed):
    for c in ("v100a", "v100b"):
        r = seed[c]
        assert r.src == "G"                                                       # measured, not the estimate (P2)
        for w, g in GRAPH[c]["gdn"].items():
            assert r.layer_ms(False, w, 0) == pytest.approx(g, abs=0.05)
        for w, g in GRAPH[c]["qsa"].items():                                      # the bench ran at prefix 32768: layer_ms with that prefix = the graph time
            assert r.layer_ms(True, w, 32768) == pytest.approx(g, abs=0.06), (c, w)
        assert r.layer_ms(True, 4096, 0) < r.layer_ms(True, 4096, 32768) - 2.5   # ... and the prefix-free base is LOWER (the prefix costs)


def test_seed_v100_is_measured_and_prefix_free():
    check_seed_measured_and_prefix_free(S.SEED)
    assert S.SEED["v100a"].layer_ms(True, 4096, 32768) == pytest.approx(53.84, abs=0.05)   # design §5.6 test 1
    assert S.SEED["v100a"].layer_ms(False, 4096, 0) == pytest.approx(16.22, abs=0.05)
    assert S.SEED["v100a"].qsa_rate == "bench9" and S.SEED["v100b"].qsa_rate == "bench9"   # the measurement gap is named, not guessed


def test_mutant_graph_value_taken_as_prefix_free_is_red():
    seed = dict(S.SEED)
    for c in ("v100a", "v100b"):   # the graph time stored as if it were prefix-free
        seed[c] = dc.replace(seed[c], qsa0=tuple(sorted(GRAPH[c]["qsa"].items())))
    with pytest.raises(AssertionError):
        check_seed_measured_and_prefix_free(seed)


def test_measurement_json_converts_with_its_prefix_and_carries_qsa_rate(tmp_path, monkeypatch):
    """A later measurement (V100_GRAPH_ENV) keeps replacing the seed; its QSA time is converted with the JSON's own prefix; ``qsa_rate`` is carried."""
    f = tmp_path / "v100a.json"
    f.write_text(json.dumps({"label": "v100a", "prefix": 16384, "qsa_rate": "stage", "results": [
        {"layer": "gdn", "width": 4096, "graph_ms": 15.0}, {"layer": "qsa", "width": 4096, "graph_ms": 60.0}]}))
    monkeypatch.setenv(S.V100_GRAPH_ENV, str(f))
    r = S.rates()["v100a"]
    k = S.SEED["v100a"].qsa_per_1k
    assert r.layer_ms(False, 4096, 0) == pytest.approx(15.0) and r.layer_ms(True, 4096, 0) == pytest.approx(60.0 - k * 16.384)
    assert r.layer_ms(True, 4096, 16384) == pytest.approx(60.0) and r.qsa_rate == "stage" and r.src == "G"
    assert S.rates()["v100b"].qsa_rate == "bench9"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. exclusion only for correctness; a layer lands on a V100 when it is cheaper
# ---------------------------------------------------------------------------------------------------------------------------------------------


def test_no_exclusion_by_rate_source():
    """GDN_ONLY and the 'rates are an estimate' rule are gone: whatever the rate source, a capable V100 is not excluded."""
    assert not hasattr(S, "GDN_ONLY") and not hasattr(S, "gdn_only_cards") and not hasattr(S, "_EFFECTIVE_GDN_ONLY")
    S.set_qsa_capable(CAP)
    fam = S.families()
    S.set_rope_stage1_limit(None)
    toy = {c: dc.replace(S.rates()[c], src="E") for c in CAP}   # vramask-1110: from rates() (the measured free figure stands in via conftest), the seed rows carry no free any more
    assert S.no_qsa_reasons(10000, True) == {}
    assert S._range_ok("v100a", fam, 4, 8) and S._range_ok("v100b", fam, 4, 8) and toy["v100a"].src == "E"   # layer 7 is QSA
    p = S.plan(ROWS, PRE, rs=dict(S.rates(), **toy), v100_qsa=True)
    assert p.no_qsa == {} and p.verdict == "stages"


def test_mutant_unconditional_exclusion_of_the_v100_is_red(monkeypatch):
    S.set_qsa_capable(CAP)
    real = S._range_ok
    monkeypatch.setattr(S, "_range_ok", lambda card, fam, l0, l1, *a, **k: real(card, fam, l0, l1, *a, **k) and not (
        card in S.V100_CARDS and any(fam[l] for l in range(l0, l1))))
    with pytest.raises(AssertionError):
        test_no_exclusion_by_rate_source()


def test_qsa_lands_on_a_v100_when_cheaper():
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    rs = crafted_rates()
    p = S.plan(ROWS, PRE, rs=rs, v100_qsa=True)
    q = S.plan(ROWS, PRE, rs=rs, v100_qsa=False)
    assert p.verdict == "stages" and v100_attn(p) > 0, p.stages
    assert v100_attn(q) == 0
    assert p.tok_s > (q.tok_s if q.verdict == "stages" else q.pf2a_tok_s)           # the freedom pays in the price
    for st in p.stages:                                                                # every V100 range is legal: PLE-free, fits, priced
        if st.card in S.V100_CARDS:
            assert S._ple_free(st.card, st.l0, st.l1) and p.need_mib[st.card] <= p.limit_mib[st.card]
    assert set(p.qsa_cost) >= {c for c in S.V100_CARDS if any(st.card == c and st.attn for st in p.stages)}


def setup_allowed(mp):
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    return dict(v100_qsa=True), PRE


def setup_capability(mp):
    S.set_qsa_capable({"5090", "3080a", "3080b"})
    S.set_rope_stage1_limit(262144)
    return dict(v100_qsa=True), PRE


def setup_yarn(mp):
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(50000)            # the episode ends at 32768 + 67200 = 99968 > 50000
    return dict(v100_qsa=True), PRE


def setup_image(mp):
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    return dict(v100_qsa=False), PRE


def setup_unknown(mp):
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    return dict(v100_qsa=None), PRE


def setup_switch(mp):
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    mp.setenv(S.V100_QSA_ENV, "0")
    return dict(v100_qsa=True), PRE


FORBIDDEN = {"capability": setup_capability, "yarn": setup_yarn, "image": setup_image, "mm-unknown": setup_unknown, "switch-off": setup_switch}


def check_forbidden_means_no_v100_qsa(kind, mp):
    """The baseline (allowed) puts QSA on a V100 -- else the check proves nothing -- and the forbidden episode puts none, with a named reason."""
    kw, pre = setup_allowed(mp)
    rs = crafted_rates()
    assert v100_attn(S.plan(ROWS, pre, rs=rs, **kw)) > 0
    kw, pre = FORBIDDEN[kind](mp)
    p = S.plan(ROWS, pre, rs=rs, **kw)
    assert p.verdict in ("stages", "pf2a")                                            # planned, never refused
    assert v100_attn(p) == 0, (kind, p.stages)
    assert all(kind in why for why in p.no_qsa.values()) and set(p.no_qsa) == set(S.V100_CARDS), p.no_qsa


@pytest.mark.parametrize("kind", sorted(FORBIDDEN))
def test_each_correctness_condition_excludes_the_v100_from_qsa(kind, monkeypatch):
    check_forbidden_means_no_v100_qsa(kind, monkeypatch)


@pytest.mark.parametrize("kind", sorted(FORBIDDEN))
def test_mutant_forgetting_one_exclusion_is_red(kind, monkeypatch):
    """'Ausschluss vergessen': every condition alone, removed from ``no_qsa_reasons``, puts QSA on the V100 and the check goes red."""
    monkeypatch.setattr(S, "no_qsa_reasons", _drop(kind))
    with pytest.raises(AssertionError):
        check_forbidden_means_no_v100_qsa(kind, monkeypatch)


def test_plan_level_check_holds_even_if_the_dp_rule_is_lost(monkeypatch):
    """Defence in depth: a ``_range_ok`` that ignores the exclusion set (the DP's rule lost) still never yields a plan with V100 QSA -- ``_plan``
    checks the stages it builds again (the planned episode is planned, never refused)."""
    real = S._range_ok
    monkeypatch.setattr(S, "_range_ok", lambda card, fam, l0, l1, wpre=None, wbudget=None, no_qsa=None: real(card, fam, l0, l1, wpre, wbudget, frozenset()))
    kw, pre = setup_capability(monkeypatch)
    p = S.plan(ROWS, pre, rs=crafted_rates(), **kw)
    assert v100_attn(p) == 0 and p.verdict in ("stages", "pf2a")


def check_capability_default_none():
    assert S.QSA_CAPABLE == S.CUDA_CARDS and not (S.QSA_CAPABLE & S.V100_CARDS)
    S.set_rope_stage1_limit(None)
    rs = crafted_rates()
    a = S.plan(ROWS, PRE, rs=rs, v100_qsa=True)
    assert v100_attn(a) == 0
    assert a.no_qsa == {"v100a": "capability", "v100b": "capability"}
    S.set_qsa_capable({"v100a"})                                                      # one V100 reports: only the other stays out
    assert S.no_qsa_reasons(1000, True) == {"v100b": "capability"}
    S.set_qsa_capable({"v100a", "v100b"})
    assert S.no_qsa_reasons(1000, True) == {}
    assert v100_attn(S.plan(ROWS, PRE, rs=rs, v100_qsa=True)) > 0                     # with the report: priced, and used where cheaper
    S.set_qsa_capable(set())                                                          # a lapsed capability is dropped by the next report
    assert set(S.no_qsa_reasons(1000, True)) == set(S.V100_CARDS) and S.QSA_CAPABLE == S.CUDA_CARDS


def test_capability_is_a_reported_fact_default_none(caplog):
    """P3: no report = not capable. Named once per boot; the report makes it priced; the CUDA cards are always capable."""
    caplog.set_level(logging.INFO, logger=S.__name__)
    S.set_rope_stage1_limit(None)
    S.plan(ROWS, PRE, rs=crafted_rates(), v100_qsa=True)
    S.plan(ROWS, PRE, rs=crafted_rates(), v100_qsa=True)
    lines = [r.getMessage() for r in caplog.records if "V100-QSA OFF reason=capability" in r.getMessage()]
    assert len(lines) == 1 and "v100a,v100b" in lines[0] and "once per boot" in lines[0]
    S.reset_for_tests()                                                               # a new boot says it again
    S.plan(ROWS, PRE, rs=crafted_rates(), v100_qsa=True)
    assert len([r for r in caplog.records if "V100-QSA OFF reason=capability" in r.getMessage()]) == 2
    S.reset_for_tests()
    check_capability_default_none()


def test_mutant_capability_by_default_is_red(monkeypatch):
    monkeypatch.setattr(S, "QSA_CAPABLE", S.CUDA_CARDS | S.V100_CARDS)                 # 'every card capable' (the design's first draft, now refused)
    with pytest.raises(AssertionError):
        check_capability_default_none()


def test_image_and_unknown_episodes_are_planned_never_refused(caplog):
    """P4: the planner is called with rows + prefix (gate: ``S.plan(rows, prefix0)``, chunk_fit: ``note_episode(rows, wall_ms)``) -- the batch's
    mm_inputs do not reach it (formhp_pf2b_exec.pass_refusal sees them per PASS, after the plan). So v100_qsa defaults to None = not known text-only:
    no V100 QSA, named once per boot, and the episode is planned like any other (vision episodes are never turned away)."""
    caplog.set_level(logging.INFO, logger=S.__name__)
    S.set_qsa_capable(CAP)
    p = S.plan(ROWS, PRE)                         # exactly the gate's call
    assert p.verdict in ("stages", "pf2a") and v100_attn(p) == 0 and p.no_qsa == {"v100a": "mm-unknown", "v100b": "mm-unknown"}
    S.plan(ROWS, PRE)
    assert len([r for r in caplog.records if "V100-QSA OFF reason=mm-unknown" in r.getMessage()]) == 1
    img = S.plan(ROWS, PRE, v100_qsa=False)
    assert img.verdict in ("stages", "pf2a") and img.no_qsa == {"v100a": "image", "v100b": "image"}
    assert S.no_qsa_reasons(1000, True) == {}


def test_yarn_boundary_and_default():
    S.set_qsa_capable(CAP)
    assert S._ROPE_STAGE1 == S.ROPE_STAGE1_DEFAULT == 262144                           # conservative default
    assert S.no_qsa_reasons(262144, True) == {}                                        # the limit itself is still stage 1
    assert set(S.no_qsa_reasons(262145, True)) == set(S.V100_CARDS)
    assert S.no_qsa_reasons(262145, True)["v100a"] == "yarn>262144"
    S.set_rope_stage1_limit(None)                                                      # no staged YaRN in this deployment: no bound
    assert S.no_qsa_reasons(10 ** 7, True) == {}
    S.set_rope_stage1_limit(131072)
    assert set(S.no_qsa_reasons(131073, True)) == set(S.V100_CARDS)


def test_yarn_exclusion_on_a_real_300k_episode():
    """Design §5.6 test 4: prefix0 + tokens = 300k > 262144 -> no V100 QSA (GDN is free)."""
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(262144)
    rows = [13440] * 22 + [4000]
    p = S.plan(rows, 4000, rs=crafted_rates(), widths=(4096,), v100_qsa=True)
    assert p.prefix0 + p.tokens > 262144 and v100_attn(p) == 0
    assert p.no_qsa == {"v100a": "yarn>262144", "v100b": "yarn>262144"}
    assert any(st.card in S.V100_CARDS for st in p.stages) or p.verdict == "pf2a"      # the GDN layers stay allowed


def test_planning_context_is_per_thread():
    """The gate's worker and the stages worker may plan two episodes at once: the exclusion set of one plan never leaks into another thread."""
    S._CTX.no_qsa = frozenset({"v100a"})
    try:
        seen = []
        t = threading.Thread(target=lambda: seen.append(S._no_qsa_now()))
        t.start()
        t.join()
        assert seen == [S._no_qsa_cards(0, True)] and S._no_qsa_now() == frozenset({"v100a"})
    finally:
        S._CTX.no_qsa = None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. more freedom is never worse (the DP is exact), cost monotonicity, the order of the cards
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _dp_pace(order, no_qsa, prefix0=PRE, tokens=67200, W=4096):
    rs = S.rates()
    fam = S.families()
    pm = prefix0 + tokens // 2
    pre = {}
    for c in order:
        acc, a = [0.0], 0.0
        for l in range(48):
            a += rs[c].layer_ms(fam[l], W, pm) + (S.kv_wire_ms(rs[c], W, 1) if fam[l] else 0.0)
            acc.append(a)
        pre[c] = acc
    moe = {c: rs[c].moe_ms_per_row * W for c in rs}
    S._CTX.no_qsa = frozenset(no_qsa)
    try:
        wbudget, wpre, _ = S.weight_budget(rs, W, prefix0 + tokens, 1, 5, None, episode_tokens=tokens)
        return S.best_partition(order, pre, fam, moe, 48, True, wpre, wbudget)[0]
    finally:
        S._CTX.no_qsa = None


def test_more_freedom_never_worse_pace():
    """For EVERY order the best partition with V100 QSA allowed has a pace <= the one without (the DP is exact: a superset of cuts)."""
    S.set_qsa_capable(CAP)
    strict = 0
    for perm in itertools.permutations(["3080a", "3080b", "v100a", "v100b"]):
        order = ("5090",) + perm
        for pre in (0, PRE, 131072):
            free = _dp_pace(order, frozenset(), pre)
            held = _dp_pace(order, S.V100_CARDS, pre)
            assert free <= held + 1e-9, (order, pre, free, held)
            strict += free < held - 1e-6
    assert strict > 0                                   # and the freedom is used somewhere


def test_kv_hold_is_priced_and_grows_with_prefix_and_layers():
    check_kv_hold_priced()


def _hold(ntok, reqs):
    """The V100 stage's page bemessung (formhp_pf2b_compute_1cat.Pages, dd9215af9) as an INDEPENDENT oracle with the literal geometry (hkv 2, head_dim 256,
    idx_dim 128, ratio 4, page 64): per request ceil(ntok/64) K/V pages and ceil(ceil(ntok/4)/64) indexer pages, + one scratch page of each, per layer."""
    n = -(-ntok // 64)
    ni = max(-(-(-(-ntok // 4)) // 64), 1)
    return 2 * 2 * (reqs * n + 1) * 64 * 256 * 2 + (reqs * ni + 1) * 64 * 128 * 2


def check_kv_hold_priced():
    """What a V100 QSA layer holds: fp16 K/V of the prefix end + the KV_IN buffer + the per-episode RoPE table + the select workspace. A card whose
    budget fits the episode at 8k with 1500 MiB to spare does NOT fit it at 200k (the real delta is ~1800 MiB: 1159 KV + 615 KV_IN + 47 RoPE)."""
    fam = S.families()
    rs = S.rates()
    stages = [S.Stage("5090", 0, 36, 9), S.Stage("v100a", 36, 48, 3)]   # v100a holds the QSA layers 39, 43, 47
    tok = 4096

    def need(rs_, prefix_end):
        n, lim, _sw, ok = S.vram(stages, 4096, prefix_end, 1, fam, rs_, 2, episode_tokens=tok)
        return n["v100a"], lim["v100a"], ok

    n8, _l8, _ = need(rs, 8192)
    tight = dict(rs, v100a=dc.replace(rs["v100a"], free_mib=S.PLAN_LINE_MIB + n8 + 1500.0))
    n8t, l8, _ok8 = need(tight, 8192)
    n200, l200, ok200 = need(tight, 200000)
    assert n8t <= l8, "fits at 8k"
    assert n200 > l200 and not ok200, "does not fit at 200k: the fp16 KV hold + KV_IN buffer + RoPE table are priced"
    # exact deltas of the three per-token items
    d = n200 - n8t
    want = 3 * (_hold(200000, 1) - _hold(8192, 1)) / MIB + 3 * ((200000 - tok) - (8192 - tok)) * 1120 / MIB + (200000 - 8192) * 256 / MIB
    assert d == pytest.approx(want, rel=1e-6)
    # monotone in the prefix and in the number of QSA layers
    ns = [need(rs, pe)[0] for pe in (8192, 32768, 65536, 131072, 200000)]
    assert ns == sorted(ns) and len(set(ns)) == len(ns)
    one = [S.Stage("5090", 0, 40, 10), S.Stage("v100a", 40, 48, 2)]
    two = [S.Stage("5090", 0, 36, 9), S.Stage("v100a", 36, 48, 3)]
    n1 = S.vram(one, 4096, 65536, 1, fam, rs, 2, episode_tokens=tok)[0]["v100a"]
    n2 = S.vram(two, 4096, 65536, 1, fam, rs, 2, episode_tokens=tok)[0]["v100a"]
    assert n2 > n1
    # the weight budget (DP constraint) counts the hold per QSA layer too
    _b, wpre8, _f = S.weight_budget(rs, 4096, 8192, 1, 5, None, episode_tokens=tok)
    _b, wpre200, _f = S.weight_budget(rs, 4096, 200000, 1, 5, None, episode_tokens=tok)
    q = 3
    dq = (wpre200["v100a"][q + 1] - wpre200["v100a"][q]) - (wpre8["v100a"][q + 1] - wpre8["v100a"][q])
    assert dq == pytest.approx(((_hold(200000, 1) - _hold(8192, 1)) + ((200000 - tok) - (8192 - tok)) * 1120) / MIB, rel=1e-6)
    assert wpre200["v100a"].fixed_qsa == pytest.approx(200000 * 256 / MIB + 128.0) and wpre8["3080a"].fixed_qsa == 0.0
    g = 0
    assert (wpre200["v100a"][g + 1] - wpre200["v100a"][g]) == pytest.approx(wpre8["v100a"][g + 1] - wpre8["v100a"][g])   # a GDN layer: prefix-free
    # max_reqs: the V100 stage sizes its pages PER REQUEST for the full length (Pages: reqs = [[r, 0, ntok] for r in range(max_reqs)]) -> the hold
    # scales with the requests (here 3 vs 1: +2 x the pages of 3 QSA layers; the 9 GDN layers add their state per request, as before)
    n_r1 = S.vram(stages, 4096, 65536, 1, fam, rs, 2, episode_tokens=tok)[0]["v100a"]
    n_r3 = S.vram(stages, 4096, 65536, 3, fam, rs, 2, episode_tokens=tok)[0]["v100a"]
    assert n_r3 - n_r1 == pytest.approx(3 * (_hold(65536, 3) - _hold(65536, 1)) / MIB + 9 * S.GDN_STATE_MIB * 2, rel=1e-9)
    _b, wp_r1, _f = S.weight_budget(rs, 4096, 65536, 1, 5, None, episode_tokens=tok)
    _b, wp_r3, _f = S.weight_budget(rs, 4096, 65536, 3, 5, None, episode_tokens=tok)
    assert (wp_r3["v100a"][q + 1] - wp_r3["v100a"][q]) - (wp_r1["v100a"][q + 1] - wp_r1["v100a"][q]) == pytest.approx((_hold(65536, 3) - _hold(65536, 1)) / MIB)


@pytest.mark.parametrize("name", ["hold-zero", "hold-1088-mirror", "hold-without-max-reqs", "kv-in-zero", "rope-zero"])
def test_mutant_kv_hold_not_priced_is_red(name, monkeypatch):
    """'KV-Halt nicht bepreist': the hold 0, the CUDA cards' 1088 B mirror in place of the V100's fp16 pages, the hold WITHOUT max_reqs (the V100
    sizes its pages per request), or any other item dropped -> the check is red."""
    real = S.v100_kv_hold_bytes
    if name == "hold-zero":
        monkeypatch.setattr(S, "v100_kv_hold_bytes", lambda n, r=1: 0)
    elif name == "hold-1088-mirror":
        monkeypatch.setattr(S, "v100_kv_hold_bytes", lambda n, r=1: real(n, r) * 1088 // 2112)
    elif name == "hold-without-max-reqs":
        monkeypatch.setattr(S, "v100_kv_hold_bytes", lambda n, r=1: real(n, 1))
    elif name == "kv-in-zero":
        monkeypatch.setattr(S, "V100_QSA_KVIN_BYTES", 0)
        monkeypatch.setattr(S, "KV_WIRE_BYTES", 0)
    else:
        monkeypatch.setattr(S, "V100_ROPE_BYTES", 0)
    with pytest.raises(AssertionError):
        check_kv_hold_priced()


def test_kv_hold_is_per_request_pages_like_the_stage():
    """The hold is the stage's page bemessung: per request ceil(ntok/64) K/V pages + ceil(ceil(ntok/4)/64) indexer pages, + 1 scratch page of each,
    x max_reqs; ~2112 B per token and request. (A shared page pool, later, makes it smaller again: then this formula changes with the stage.)"""
    for ntok, reqs in ((1, 1), (63, 1), (64, 2), (4096, 1), (8192, 3), (65537, 2), (200000, 4)):
        assert S.v100_kv_hold_bytes(ntok, reqs) == _hold(ntok, reqs), (ntok, reqs)
    assert S.v100_kv_hold_bytes(65536, 3) > 2.9 * S.v100_kv_hold_bytes(65536, 1) - 5e6                         # ~linear in max_reqs
    assert S.v100_kv_hold_bytes(10 ** 6, 1) == pytest.approx(10 ** 6 * S.V100_QSA_KV_BYTES, rel=2e-3)          # ~2112 B/token and layer
    assert S.v100_kv_hold_bytes(1000, 0) == S.v100_kv_hold_bytes(1000, 1)                                       # at least one request


def test_hold_items_and_episode_level_costs_are_booked_once():
    """RoPE table and select workspace: per card once (not per layer), never when the card holds no QSA layer; the RoPE table is a per-episode item."""
    a = S.v100_qsa_items(1, 100000, 20000)
    b = S.v100_qsa_items(3, 100000, 20000)
    assert b["kv"] == pytest.approx(3 * a["kv"]) and b["kv_in"] == pytest.approx(3 * a["kv_in"])
    assert b["rope"] == a["rope"] == pytest.approx(100000 * 256 / MIB) and b["select"] == a["select"] == S.V100_SELECT_MIB
    assert a["kv"] == pytest.approx(_hold(100000, 1) / MIB) and a["kv_in"] == pytest.approx(80000 * 1120 / MIB)
    assert S.v100_qsa_items(1, 100000, 20000, 4)["kv"] == pytest.approx(_hold(100000, 4) / MIB)       # max_reqs pages per request
    assert all(v == 0.0 for v in S.v100_qsa_items(0, 100000, 20000).values())


def test_the_order_of_the_cards_by_qsa_price():
    """The seed's order of the cards for ONE QSA layer at 4096 rows incl. the link (KV_OUT): prefix-free the CUDA cards are far ahead; at the bench's
    32k prefix the 3080 QSA (4.4x slower with a prefix) falls behind the V100 -- the reason the planner prices instead of excluding."""
    rs = S.rates()

    def eff(c, pre):
        return rs[c].layer_ms(True, 4096, pre) + S.kv_wire_ms(rs[c], 4096, 1)

    zero = sorted(rs, key=lambda c: eff(c, 0))
    deep = sorted(rs, key=lambda c: eff(c, 32768))
    assert zero == ["5090", "3080a", "3080b", "v100a", "v100b"], zero
    assert deep == ["5090", "v100a", "v100b", "3080a", "3080b"], deep
    for c in rs:                                                                        # the price rises with the prefix and with the rows
        assert eff(c, 65536) > eff(c, 32768) > eff(c, 0)
        assert rs[c].layer_ms(True, 8192, 32768) > rs[c].layer_ms(True, 4096, 32768) > rs[c].layer_ms(True, 2048, 32768)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. KV_OUT / KV_IN over the link (P1: every non-5090 card)
# ---------------------------------------------------------------------------------------------------------------------------------------------


def check_kv_wire_priced():
    rs = S.rates()
    fam = S.families()
    # the unit: 1120 B / row / layer over the card's link
    assert S.kv_wire_ms(rs["v100b"], 4096, 1) == pytest.approx(4096 * 1120 / 3.3e9 * 1e3, rel=1e-9)        # ~1.39 ms (design §5.4)
    assert S.kv_wire_ms(rs["3080a"], 4096, 1) == pytest.approx(4096 * 1120 / 20.45e9 * 1e3, rel=1e-9)      # P1: the 3080 pays the same physics
    assert S.kv_wire_ms(rs["v100a"], 4096, 1) > 0 and S.kv_wire_ms(rs["5090"], 4096, 8) == 0.0              # the host card keeps the pools
    assert S.kv_wire_ms(rs["v100b"], 4096, 0) == 0.0
    assert S.kv_in_ms(rs["v100b"], 2, 65536) == pytest.approx(2 * 65536 * 1120 / 3.3e9 * 1e3, rel=1e-9)    # KV_IN: ~22 ms per layer at 64k (design §10)
    # the flow shop's stage time carries it (one QSA layer 47 + the GDN layers 44-46)
    for c in ("v100b", "3080a"):
        m = S._StageModel(rs[c], fam, 44, 48, False)
        assert m.n_attn == 1
        base = m.dense_ms(4096, 0) + rs[c].moe_ms_per_row * 4096 + 4096 * S.HC_ROW_BYTES / (rs[c].link_gbps * 1e9) * 1e3
        assert m.forward_ms(4096, 4096, 0, False) == pytest.approx(base + S.kv_wire_ms(rs[c], 4096, 1))
    mh = S._StageModel(rs["5090"], fam, 44, 48, False)
    assert mh.forward_ms(4096, 4096, 0, False) == pytest.approx(
        mh.dense_ms(4096, 0) + rs["5090"].moe_ms_per_row * 4096 + 4096 * S.HC_ROW_BYTES / (rs["5090"].link_gbps * 1e9) * 1e3)
    # the segment estimate: KV_IN once per episode is a fill latency, bigger on the slow link
    moe = {c: rs[c].moe_ms_per_row * 4096 for c in rs}
    own = ["5090"] * 40 + ["3080a"] * 4 + ["3080b"] * 4
    own_v = ["5090"] * 40 + ["3080a"] * 4 + ["v100b"] * 4
    w0 = S.segment_estimate(own_v, fam, rs, 4096, 0, 16, moe, 0)[0]
    w1 = S.segment_estimate(own_v, fam, rs, 4096, 0, 16, moe, 32768)[0]
    v0 = S.segment_estimate(own, fam, rs, 4096, 0, 16, moe, 0)[0]
    v1 = S.segment_estimate(own, fam, rs, 4096, 0, 16, moe, 32768)[0]
    # KV_IN fills over every card's OWN link in parallel -> the slowest card (review B4; was: the sum, which disagreed with the flow shop's wall)
    assert w1 - w0 == pytest.approx(max(32768 * 1120 / 3.3e9 * 1e3, 32768 * 1120 / 20.45e9 * 1e3), rel=1e-6)   # v100b + 3080a, one QSA layer each
    assert v1 - v0 == pytest.approx(32768 * 1120 / 20.45e9 * 1e3, rel=1e-6)                                  # two 3080: one fill time, not two


def test_kv_wire_is_priced_on_every_non_host_card():
    check_kv_wire_priced()


def test_mutant_kv_wire_only_for_the_v100_is_red(monkeypatch):
    """Planner P1 violated (the design's open question answered the other way): the wire priced for the V100 only."""
    real = S.kv_wire_ms
    monkeypatch.setattr(S, "kv_wire_ms", lambda r, rows, n: real(r, rows, n) if r.name in S.V100_CARDS else 0.0)
    with pytest.raises(AssertionError):
        check_kv_wire_priced()


def test_mutant_kv_wire_not_priced_is_red(monkeypatch):
    monkeypatch.setattr(S, "KV_WIRE_BYTES", 0)
    with pytest.raises(AssertionError):
        check_kv_wire_priced()


def test_plan_names_the_wire_cost_of_every_non_host_card_with_qsa():
    """The plan carries KV_OUT per micro-batch and KV_IN once per episode for every non-5090 card that holds a QSA layer (none without a cached prefix)."""
    S.set_qsa_capable(CAP)
    rs = crafted_rates()
    p = S.plan(ROWS, PRE, rs=rs, v100_qsa=True, widths=(4096,))
    for c, d in p.qsa_cost.items():
        assert d["wire_ms"] > 0 and d["kv_in_ms"] > 0                                   # PRE > 0: KV_IN is paid
        assert ("kv" in d) == (c in S.V100_CARDS)                                       # the fp16 hold items are the V100's
    assert "5090" not in p.qsa_cost
    q = S.plan(ROWS, 0, rs=rs, v100_qsa=True, widths=(4096,))
    assert all(d["kv_in_ms"] == 0.0 for d in q.qsa_cost.values())                       # no cached prefix, no KV_IN


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. constants vs the V100 stage module; the plan line and the FEATURE-EFFECT
# ---------------------------------------------------------------------------------------------------------------------------------------------


def test_constants_follow_the_geometry():
    """Derived from the model geometry the V100 stage module's G holds (hkv 2, head_dim 256, idx_dim 128, idx_ratio 4, rotary_dim 64, int8_g64)."""
    hkv, hd, idx, ratio, rot = 2, 256, 128, 4, 64
    row = hkv * hd + hkv * (hd // 64) * 2                           # int8_g64: codes + one fp16 scale per 64 values = 528
    assert row == 528
    assert S.V100_QSA_KV_BYTES == 2 * hkv * hd * 2 + idx * 2 // ratio == 2112
    assert S.V100_QSA_KVIN_BYTES == 2 * row + idx * 2 // ratio == 1120 == S.KV_WIRE_BYTES
    assert S.V100_ROPE_BYTES == rot * 4 == 256


def test_constants_match_stage_module():
    """Design §5.6 test 7: the numbers equal what the V100 stage module's geometry gives (loaded BY PATH, it imports no flliper); named skip when
    the module is not in this tree (the V100 branch merges it)."""
    from flliper.srt import formhp_pf2b_compute_1cat as m     # S5a: the stage's geometry is the compute part's (a normal import)

    g = m.G
    row = m.kv_int8_row_bytes(g["hkv"], g["head_dim"])
    assert S.V100_QSA_KV_BYTES == 2 * g["hkv"] * g["head_dim"] * 2 + g["idx_dim"] * 2 // g["idx_ratio"]
    assert S.V100_QSA_KVIN_BYTES == 2 * row + g["idx_dim"] * 2 // g["idx_ratio"]
    assert S.V100_ROPE_BYTES == g["rotary_dim"] * 4
    # the page bemessung: the planner's hold == the stage's own Pages (dd9215af9) for several lengths / request counts
    for ntok, reqs in ((1, 1), (4096, 1), (8192, 3), (65537, 2), (200000, 4)):
        pg = m.Pages([(r, 0, ntok) for r in range(reqs)], g)
        want = 2 * g["hkv"] * pg.pages_total * g["kv_page"] * g["head_dim"] * 2 + pg.ipages_total * g["kv_page"] * g["idx_dim"] * 2
        assert S.v100_kv_hold_bytes(ntok, reqs) == want, (ntok, reqs)
    assert (S.V100_KV_HKV, S.V100_KV_HEAD_DIM, S.V100_IDX_DIM, S.V100_IDX_RATIO, S.V100_KV_PAGE) == (g["hkv"], g["head_dim"], g["idx_dim"], g["idx_ratio"], g["kv_page"])


def test_plan_line_names_the_v100_qsa_effect():
    S.set_qsa_capable(CAP)
    p = S.plan(ROWS, PRE, rs=crafted_rates(), v100_qsa=True)
    line = S.plan_line(p, episode=3, today_ms=14000.0, v100_gain=0.25)
    na = S._card_attn(p.stages)
    assert f"v100_qsa={na.get('v100a', 0)}/{na.get('v100b', 0)} " in line and "v100_qsa=0/0" not in line
    assert " no_qsa=- " in line and " qsa_rate=v100a:bench9/v100b:bench9 " in line and " v100_qsa_gain=+25.0%" in line
    for c in S.V100_CARDS:
        if na.get(c):
            assert f"{c}[" in line.split("qsa_cost_mib_ms=")[1]
    for f in ("kv=", "kv_in=", "rope=", "select=", "wire_ms=", "kv_in_ms="):
        assert f in line, f
    S.set_qsa_capable(set())                                                          # no report, no word about the batch: both reasons named
    off = S.plan_line(S.plan(ROWS, PRE, rs=crafted_rates()), episode=3)
    assert "v100_qsa=0/0" in off and "no_qsa=v100a:capability+mm-unknown,v100b:capability+mm-unknown" in off
    mutant = line.replace(" no_qsa=", " x=")
    assert " no_qsa=" in line and " no_qsa=" not in mutant


def _wait(pred, s=20.0):
    t0 = time.time()
    while time.time() - t0 < s:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_episode_hook_logs_the_v100_effect_once_and_books_the_layers(caplog, monkeypatch):
    booked = []
    from flliper.srt import feature_effect as fe

    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": booked.append((name, key, v)))
    monkeypatch.setattr(S, "rates", crafted_rates)
    caplog.set_level(logging.INFO, logger=S.__name__)
    S.set_qsa_capable(CAP)
    assert S.note_episode(ROWS, 14000.0, episode=1, prefix0=PRE, v100_qsa=True)
    assert S.note_episode(ROWS, 14000.0, episode=2, prefix0=PRE)                     # the chunk_fit call: nothing said about the batch -> no V100 QSA
    assert _wait(lambda: S._STATE["lines"] >= 2)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(S.MARK)]
    on = [ln for ln in lines if " V100-QSA ON " in ln]
    assert len(on) == 1 and "cost-based" in on[0] and "capable_v100=v100a,v100b" in on[0] and "2112 B/token/layer" in on[0]
    ep = {int(ln.split(" episode=")[1].split()[0]): ln for ln in lines if " episode=" in ln}
    assert "v100_qsa_gain=" in ep[1] and "v100_qsa=0/0" not in ep[1] and "no_qsa=- " in ep[1]
    assert "v100_qsa=0/0" in ep[2] and "no_qsa=v100a:mm-unknown" in ep[2]
    n_layers = [b for b in booked if b[1] == "v100_qsa_layers"]
    assert len(n_layers) == 2 and sorted(b[2] for b in n_layers)[0] == 0 and sorted(b[2] for b in n_layers)[1] > 0
    assert booked[0][1].startswith("tok_s:")                                           # the main quantity first, as before


def test_feature_verdict_names_the_v100_layers():
    from flliper.srt import feature_effect as fe

    class F:
        samples = {"tok_s:ge12k": [9500.0], "v100_qsa_layers": [3.0, 3.0, 0.0]}

    v, _why, extra = S._verdict(F(), 60.0)
    assert v == "OK" and "v100_qsa_layers[n=3 p50=3.00]" in extra and fe.pct([3.0, 3.0, 0.0], 0.5) == 3.0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 6. review 09.11.: B1-B7 and the surviving price mutants M7 / M8 / M10 / M12
# ---------------------------------------------------------------------------------------------------------------------------------------------


def test_household_caps_are_per_thread_two_plans_at_once(monkeypatch):
    """B2: the gate's plan (with the household's caps) and the stages worker's plan (without) overlap: plan A is paused INSIDE its search (event
    driven, no sleep) while plan B runs to its end; A must still obey its caps afterwards (a module global was reset to None by B)."""
    S.set_rope_stage1_limit(None)
    real = S.best_partition
    a_in, b_done, res = threading.Event(), threading.Event(), {}

    def spy(*a, **k):
        if threading.current_thread().name == "plan-A" and not a_in.is_set():
            a_in.set()
            assert b_done.wait(60)
        return real(*a, **k)

    monkeypatch.setattr(S, "best_partition", spy)
    caps = {"3080a": 4000.0, "3080b": 4000.0}
    ta = threading.Thread(name="plan-A", target=lambda: res.update(a=S.plan(ROWS, PRE, cap_mib=caps, widths=(4096,))))
    ta.start()
    assert a_in.wait(60)
    res["b"] = S.plan(ROWS, PRE, widths=(4096,))                # no caps; its ``finally`` used to wipe A's
    b_done.set()
    ta.join(120)
    a = res["a"]
    assert a.limit_mib and all(a.limit_mib[c] <= 4000.0 for c in ("3080a", "3080b") if c in a.limit_mib), a.limit_mib
    assert any(res["b"].limit_mib[c] > 4000.0 for c in ("3080a", "3080b") if c in res["b"].limit_mib)    # B had none
    assert getattr(S._CTX, "cap", None) is None                    # nothing leaks into this thread


def test_price_plans_search_only_the_winners_width(monkeypatch):
    """B1: the plan beside the winner (``v100_qsa_gain``) and the Option-2 prices search the winner's width only, not all three widths again
    (measured on the test box: 0.38 s instead of 0.70 s per plan, the same gain). The comparison is the best plan WITHOUT V100 QSA (``v100_qsa=False``)."""
    calls = []
    real = S.plan
    from flliper.srt import feature_effect as fe

    monkeypatch.setattr(fe, "observe", lambda *a, **k: None)
    monkeypatch.setattr(S, "rates", crafted_rates)
    monkeypatch.setattr(S, "plan", lambda *a, **k: calls.append(dict(k)) or real(*a, **k))
    S.set_qsa_capable(CAP)
    assert S.note_episode(ROWS, 14000.0, episode=1, prefix0=PRE, v100_qsa=True)
    assert _wait(lambda: S._STATE["lines"] >= 1)
    base, rest = calls[0], calls[1:]
    assert base["v100_qsa"] is True and "widths" not in base                       # the winner search: all widths
    won = real(ROWS, PRE, rs=crafted_rates(), v100_qsa=True).width
    assert rest and rest[0]["v100_qsa"] is False and tuple(rest[0]["widths"]) == (won,)       # the comparison: the winner's width
    assert all(tuple(c["widths"]) == (won,) and c["v100_qsa"] is True for c in rest[1:])        # Option 2 (default on): same width, same freedom


def test_refined_plan_is_checked_at_plan_level(monkeypatch):
    """B3: a segment refinement that put QSA on an excluded card is refused by ``_refined`` itself (not only by the search's own guard)."""
    S.set_qsa_capable(CAP)
    rs = _REAL_RATES()
    rs["v100a"] = dc.replace(rs["v100a"], free_mib=30000.0)
    fam = S.families()
    own = ["5090"] * 20 + ["v100a"] * 3 + ["3080a"] * 13 + ["v100b"] * 3 + ["3080b"] * 9      # contiguous; the V100 ranges hold GDN layers only
    assert len(own) == 48 and not any(fam[l] for l, c in enumerate(own) if c in S.V100_CARDS)
    base = S.StagePlan("stages", "", 4096, 17, S.segments_of(own, fam), 1.0, 100.0, 0.0, sum(ROWS), PRE, "5090", {}, {}, {}, True, "x")
    bad = list(own)
    bad[7] = "v100a"                                                 # layer 7 is QSA
    assert fam[7] and own[7] != "v100a"
    W, mbs = 4096, S.micro_batches(ROWS, 4096)
    moe = {c: rs[c].moe_ms_per_row * W for c in rs}
    wbudget, wpre, _ = S.weight_budget(rs, W, PRE + sum(ROWS), 1, 5, None, episode_tokens=sum(ROWS))
    monkeypatch.setattr(S, "refine_segments", lambda *a, **k: list(bad))
    real_est = S.segment_estimate
    monkeypatch.setattr(S, "segment_estimate", lambda o, *a, **k: (1.0, 1.0, {c: 1.0 for c in set(o)}, 5) if list(o) == bad else real_est(o, *a, **k))
    monkeypatch.setattr(S, "vram", lambda *a, **k: ({}, {}, {}, True))     # so only the plan-level check can say no
    args = (base, ROWS, PRE, W, mbs, fam, rs, moe, wpre, wbudget, 1, None, PRE + sum(ROWS) // 2)
    S._CTX.no_qsa = frozenset(S.V100_CARDS)
    try:
        assert S._refined(*args) is None
        S._CTX.no_qsa = frozenset()                                   # control: allowed, the same refinement is taken
        assert S._refined(*args) is not None
    finally:
        S._CTX.no_qsa = None


def test_option2_price_carries_the_v100_freedom(monkeypatch):
    """B5: the Option-2 price is compared with the base plan under the SAME freedom (v100_qsa passed on)."""
    seen = []
    real = S.plan
    monkeypatch.setattr(S, "plan", lambda *a, **k: seen.append(k.get("v100_qsa", "missing")) or real(*a, **k))
    S.option2_price(ROWS, PRE, _REAL_RATES(), fracs=(0.3,), v100_qsa=True)
    S.option2_price(ROWS, PRE, _REAL_RATES(), fracs=(0.3,))
    assert seen == [True, None]


def test_capability_change_is_named(caplog):
    """B6: every change of the capability set says old -> new (an event); no change, no line."""
    caplog.set_level(logging.INFO, logger=S.__name__)
    S.set_qsa_capable({"v100a"})
    S.set_qsa_capable({"v100a"})                                      # same set: silent
    S.set_qsa_capable_card("v100b", True)
    S.set_qsa_capable_card("v100a", False)
    lines = [r.getMessage() for r in caplog.records if "V100-QSA capability changed" in r.getMessage()]
    assert len(lines) == 3, lines
    assert "[none] -> [v100a]" in lines[0] and "[v100a] -> [v100a,v100b]" in lines[1] and "[v100a,v100b] -> [v100b]" in lines[2]


def test_per_peer_events_do_not_drop_the_other_v100():
    """B7: the handshake / peer-loss API per card; the set API still replaces."""
    S.set_qsa_capable_card("v100a", True)
    S.set_qsa_capable_card("v100b", True)
    assert S.QSA_CAPABLE == S.CUDA_CARDS | S.V100_CARDS and S.no_qsa_reasons(1000, True) == {}
    S.set_qsa_capable_card("v100a", False)                            # one peer lost: only that one goes
    assert S.QSA_CAPABLE == S.CUDA_CARDS | {"v100b"} and set(S.no_qsa_reasons(1000, True)) == {"v100a"}
    S.set_qsa_capable_card("5090", False)                             # a CUDA card is always capable
    assert S.CUDA_CARDS <= S.QSA_CAPABLE
    S.set_qsa_capable({"v100a"})                                      # the set variant REPLACES (v100b drops)
    assert S.QSA_CAPABLE == S.CUDA_CARDS | {"v100a"}
    # concurrent single events from two threads: neither is lost
    for _ in range(100):
        S.set_qsa_capable(set())
        bar = threading.Barrier(2)
        ts = [threading.Thread(target=lambda c=c: (bar.wait(10), S.set_qsa_capable_card(c, True))) for c in ("v100a", "v100b")]
        [t.start() for t in ts]
        [t.join(10) for t in ts]
        assert S.QSA_CAPABLE == S.CUDA_CARDS | S.V100_CARDS


def check_kv_in_is_in_the_wall(mp):
    """M7: the plan's wall pays KV_IN (the slowest card's fill) on top of the same stages."""
    S.set_qsa_capable(CAP)
    S.set_rope_stage1_limit(None)
    mp.setenv(S.SEGMENTS_ENV, "0")
    rs = crafted_rates()
    kw = dict(rs=rs, widths=(4096,), v100_qsa=True, order=("5090", "3080a", "3080b", "v100a", "v100b"))
    p = S.plan(ROWS, PRE, **kw)
    fill = max(S.kv_in_ms(rs[c], na, PRE) for c, na in S._card_attn(p.stages).items() if c in rs)
    # pf2b5k-1110 (Ae4): the V100's dense weights now cross THEIR link in the wall (v100b: x4), so this crafted five-card order can fall below MIN_GAIN (verdict pf2a);
    # the check is about the wall of the stage plan, which stands either way
    assert fill > 0 and p.vram_ok and len([st for st in p.stages if st.layers > 0]) > 1
    mp.setattr(S, "kv_in_ms", lambda *a, **k: 0.0)
    p0 = S.plan(ROWS, PRE, **kw)
    assert [(st.card, st.l0, st.l1) for st in p0.stages] == [(st.card, st.l0, st.l1) for st in p.stages]
    assert p.wall_ms - p0.wall_ms == pytest.approx(fill, rel=1e-6)


def test_kv_in_is_priced_in_the_flow_shop_wall(monkeypatch):
    check_kv_in_is_in_the_wall(monkeypatch)


def check_dp_ranks_with_kv_out():
    """M8: the DP's per-layer price of a QSA layer on a non-host card is layer_ms + KV_OUT (as the flow shop's stage time), a GDN layer's is layer_ms."""
    captured = []
    real = S.best_partition

    def spy(order, pre, *a, **k):
        captured.append(pre)
        return real(order, pre, *a, **k)

    import pytest as _p
    mp = _p.MonkeyPatch()
    try:
        mp.setattr(S, "best_partition", spy)
        S.set_qsa_capable(CAP)
        S.set_rope_stage1_limit(None)
        rs = S.rates()
        S.plan(ROWS, PRE, rs=rs, widths=(4096,), v100_qsa=True)
    finally:
        mp.undo()
    assert captured
    fam, W, pm = S.families(), 4096, PRE + sum(ROWS) // 2
    seen_wire = set()
    for pre in captured:
        for c, acc in pre.items():
            for l in range(48):
                want = rs[c].layer_ms(fam[l], W, pm) + (S.kv_wire_ms(rs[c], W, 1) if fam[l] else 0.0)
                assert acc[l + 1] - acc[l] == pytest.approx(want, rel=1e-9), (c, l)
                if fam[l] and want > rs[c].layer_ms(True, W, pm):
                    seen_wire.add(c)
    assert seen_wire == {"3080a", "3080b", "v100a", "v100b"}          # every non-host card pays KV_OUT in the ranking, the 5090 does not


def test_dp_ranking_carries_kv_out():
    check_dp_ranks_with_kv_out()


def check_budget_checks_charge_rope_and_select():
    """M10: a range that holds a QSA layer pays the V100's once-per-card items (RoPE table + select workspace) in ``_range_ok`` AND in the segment
    search's ``fits``; a GDN-only range pays nothing."""
    S.set_qsa_capable(CAP)
    rs, fam = S.rates(), S.families()
    wbudget, wpre, _ = S.weight_budget(rs, 4096, 40000, 1, 5, None, episode_tokens=8000)
    fx = wpre["v100b"].fixed_qsa
    assert fx >= S.V100_SELECT_MIB
    need_q = wpre["v100b"][48] - wpre["v100b"][44]                     # layers 44-47: three GDN + the QSA layer 47
    need_g = wpre["v100b"][47] - wpre["v100b"][44]
    assert S._range_ok("v100b", fam, 44, 48, wpre, dict(wbudget, v100b=need_q + fx + 0.1))
    assert not S._range_ok("v100b", fam, 44, 48, wpre, dict(wbudget, v100b=need_q + 0.5 * fx))
    assert S._range_ok("v100b", fam, 44, 47, wpre, dict(wbudget, v100b=need_g + 0.1))
    # the segment search: v100a holds layer 0; moving the QSA layer 3 to it fits ONLY if the once-per-card items are not charged
    W = 4096
    wb, wp, _ = S.weight_budget(rs, W, 1000, 1, 5, None, episode_tokens=1000)
    moe = {c: rs[c].moe_ms_per_row * W for c in rs}
    rs2 = dict(rs, **{c: dc.replace(rs[c], moe_ms_per_row=20.0 / 4096.0) for c in CAP})
    rs2["5090"] = dc.replace(rs["5090"], qsa0=tuple((w, 10.0 * v) for w, v in rs["5090"].qsa0), qsa_per_1k=10.0 * rs["5090"].qsa_per_1k)   # its QSA is the lever
    moe = {c: rs2[c].moe_ms_per_row * W for c in rs2}
    own = ["v100a"] + ["5090"] * 47
    one_qsa = wp["v100a"][1] - wp["v100a"][0] + wp["v100a"][4] - wp["v100a"][3] + S.inbox_mib(W)
    tight = dict(wb, v100a=one_qsa + 1.0)                             # < one_qsa + fixed_qsa
    res = S.refine_segments(list(own), fam, rs2, W, 1000, 200, moe, wp, tight, ["5090", "v100a"], 0)
    assert not any(fam[l] for l, c in enumerate(res) if c == "v100a"), res
    roomy = dict(wb, v100a=one_qsa + wp["v100a"].fixed_qsa + 1.0)      # control: the move is taken when the budget really has the room
    res2 = S.refine_segments(list(own), fam, rs2, W, 1000, 200, moe, wp, roomy, ["5090", "v100a"], 0)
    assert any(fam[l] for l, c in enumerate(res2) if c == "v100a"), res2


def test_budget_checks_charge_rope_and_select():
    check_budget_checks_charge_rope_and_select()


def check_link_bound_pace_carries_kv_out(mp):
    """M12: on a link-bound card the segment estimate's pace includes KV_OUT (the QSA layers' wire time)."""
    rs = _REAL_RATES()
    rs["v100b"] = dc.replace(rs["v100b"], link_gbps=0.1)
    fam = S.families()
    moe = {c: rs[c].moe_ms_per_row * 4096 for c in rs}
    own = ["5090"] * 44 + ["v100b"] * 4                                # v100b holds the QSA layer 47; only the 5090 -> v100b boundary
    pace = S.segment_estimate(own, fam, rs, 4096, 0, 16, moe, 0)[1]
    assert pace > max(moe.values()) + 100.0                           # link-bound: the hand-off into v100b dominates
    mp.setattr(S, "kv_wire_ms", lambda *a, **k: 0.0)
    pace0 = S.segment_estimate(own, fam, rs, 4096, 0, 16, moe, 0)[1]
    assert pace - pace0 == pytest.approx(4096 * 1120 / 0.1e9 * 1e3, rel=1e-6)


def test_link_bound_pace_carries_kv_out(monkeypatch):
    check_link_bound_pace_carries_kv_out(monkeypatch)


def test_mutant_no_kv_out_anywhere_is_red_in_the_ranking_and_the_link_term(monkeypatch):
    """M8 / M12 as monkeypatch mutants (the source-level removals of the single lines were run on tree copies): without KV_OUT the DP's per-layer
    price and the segment estimate's link-bound pace both lose their term."""
    monkeypatch.setattr(S, "kv_wire_ms", lambda *a, **k: 0.0)
    with pytest.raises(AssertionError):
        check_dp_ranks_with_kv_out()
    with pytest.raises(AssertionError):
        check_link_bound_pace_carries_kv_out(monkeypatch)


def test_mutant_no_rope_select_in_the_budget_checks_is_red(monkeypatch):
    """M10 as a monkeypatch mutant: no once-per-card items -> a QSA-holding range is no dearer than a GDN-only one."""
    monkeypatch.setattr(S, "V100_SELECT_MIB", 0.0)
    monkeypatch.setattr(S, "V100_ROPE_BYTES", 0)
    with pytest.raises(AssertionError):
        check_budget_checks_charge_rope_and_select()


def test_mutant_kv_in_not_in_the_wall_is_red(monkeypatch):
    """M7 as a monkeypatch mutant: a KV_IN price of zero everywhere cannot satisfy the check's wall difference."""
    monkeypatch.setattr(S, "kv_in_ms", lambda *a, **k: 0.0)
    with pytest.raises(AssertionError):
        check_kv_in_is_in_the_wall(monkeypatch)
