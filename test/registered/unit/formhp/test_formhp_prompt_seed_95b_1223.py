# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the first exchange
behind a prompt follows the prompt's routing, on the 95B -- every expert on a card, the 5090 against the 3080s.

Taken: the 422B's ea2ecd5290 (Basalt v0.10.0 seed_usage_from_prompt; its own test is test_formhp_prompt_seed_1223). What the 95B needs beyond it:
  * a prompt-hot expert on a 3080 is a CANDIDATE at once: the rule admits after two uses in decode drains, and with the host rounds ahead those come at the end
    of a RUN (c13: every 70-220 rounds of an answer) -- looks alone move nothing until then
  * a short follow-up does not wipe a long conversation's looks; beside other sessions theirs are not aged at all
  * nothing is taken from a prompt that is still being read (no re-placement in the prefill), though decode rounds of other sessions scan
    between its chunks
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402

L, E, K = 3, 96, 4
HOST = 32                                     # experts 0..31 on the 5090, 32..63 and 64..95 on the 3080s


class Ex:
    def __init__(self):
        self.L, self.E, self.tuner = L, E, NS(top_k=K)
        self.tables = NS(tier_of=np.repeat(np.array([0, 1, 2]), HOST)[None, :].repeat(L, 0).astype(np.int8))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(PM.TRACE_ENV, "0")
    monkeypatch.setenv(PM.PRICE_ENV, "0")                  # who is ranked above whom; what a lead must be worth: test_formhp_promo_price_1223
    monkeypatch.delenv("FLLIPER_FORMHP_PROMO_PROMPT_SEED", raising=False)


def _counters(ex, looks=0.0):
    c = ex.__dict__["_promo"] = PM.Counters(L, E, K, PM.Settings())
    c.looks[:] = looks
    return c


def _prompt(ex, tokens, hot, chunks=1):
    h = np.zeros(E)
    h[hot] = tokens * K / len(hot) / chunks
    for _ in range(chunks):
        for l in range(L):
            PM.note_prompt(ex, l, h)


def _pick(ex, c):
    pk = PM.pick(c, np.asarray(ex.tables.tier_of), np.ones((L, E), bool), 0, (1, 2))
    c.consume_admitted()
    return pk


# -- candidates without a decode drain ---------------------------------------------------------------------------------------------------------------


def test_a_prompt_hot_expert_on_a_3080_is_promoted_by_the_first_scan(monkeypatch):
    ex = Ex()
    c = _counters(ex)
    c.looks[:, 0:HOST] = 6.0                                            # the old topic, all of the 5090
    _prompt(ex, 4000, np.arange(40, 56))                                # 16 experts of a 3080, a quarter of the rows each
    PM._take_prompt(ex, c)
    assert c.seed_admitted == L * 16
    for _ in range(int(PM.SEED_SCANS)):                                 # and it stays one while the rule hears nothing from the decode
        pk = _pick(ex, c)
        assert pk.ok.all() and np.isin(pk.hot, np.arange(40, 56)).all() and (pk.cold < HOST).all()
    assert not _pick(ex, c).ok.any()                                    # after that the decode's own uses decide


def test_the_looks_alone_move_nothing(monkeypatch):
    """The 422B's form (its RAM exchange ranks by the looks, no admission there): on the 95B the scan has no candidate."""
    ex = Ex()
    c = _counters(ex)
    h = np.zeros((L, E))
    h[:, 40:56] = 1000.0
    c.seed_from_prompt(h, 4000.0, ex.tables.tier_of)
    assert (c.looks[:, 40:56] >= 2.0 + c.looks[:, :HOST].max()).all()   # hot enough by the margin
    assert not _pick(ex, c).ok.any()


def test_an_expert_the_prompt_hardly_used_is_no_candidate():
    ex = Ex()
    c = _counters(ex)
    h = np.zeros(E)
    h[40:56] = 1000.0
    h[70] = 1000.0 * 64 / 4000 / 16                                     # one lookup in the 64 rows the prompt stands for
    for l in range(L):
        PM.note_prompt(ex, l, h)
    PM._take_prompt(ex, c)
    assert (c.admitted_now[:, 40:56] == PM.SEED_SCANS).all() and (c.admitted_now[:, 70] == 0).all() and (c.admitted_now[:, :HOST] == 0).all()


@pytest.mark.parametrize("in_ram", [False, True])
def test_a_few_experts_on_the_cpu_just_now_do_not_make_it_the_422bs_seed(monkeypatch, in_ram):
    """main-1224: a prompt that borrowed the 5090's rows leaves some of its experts on the CPU for a moment. The seed goes by the model (its plan profile says that experts live in RAM), not by that moment.
    MUTANT: any expert on the CPU tier switches a model whose experts all have a card to the looks of the RAM exchange: no candidate, the long conversation's looks at a third."""
    from flliper.srt import formhp_chunk_fit as CF

    monkeypatch.setattr(CF, "saturating_model", lambda: in_ram)
    ex = Ex()
    ex.tables.tier_of[:, 28:32] = PM.TIER_CPU
    c = _counters(ex, looks=10.0)
    _prompt(ex, 25, np.arange(40, 56))
    PM.note_prompt_state(ex, False, 1)
    PM._take_prompt(ex, c)
    assert (c.looks[:, 0:28] == pytest.approx(10.0 * (PM.SEED_KEEP if in_ram else 0.5 ** (25 / 256.0)))), c.looks[0, 0]
    ex2, c2 = Ex(), None
    ex2.tables.tier_of[:, 28:32] = PM.TIER_CPU
    c2 = _counters(ex2)
    _prompt(ex2, 4000, np.arange(40, 56))
    PM._take_prompt(ex2, c2)
    assert c2.__dict__.get("seed_admitted", 0) == (0 if in_ram else L * 16)


# -- what is left of the old looks ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tokens,lo,hi", [(25, 9.2, 9.5), (256, 4.9, 5.1), (4000, 2.99, 3.01)])
def test_a_short_follow_up_does_not_wipe_a_long_conversation(tokens, lo, hi):
    ex = Ex()
    c = _counters(ex, looks=10.0)
    _prompt(ex, tokens, np.arange(40, 56))
    PM._take_prompt(ex, c)
    assert (c.looks[:, :HOST] > lo).all() and (c.looks[:, :HOST] < hi).all(), c.looks[0, 0]


def test_beside_other_sessions_their_looks_stay_and_the_prompt_comes_on_top():
    ex = Ex()
    c = _counters(ex, looks=10.0)
    c.looks[:, 40:56] = 0.0
    PM.note_prompt_state(ex, False, 3)
    _prompt(ex, 4000, np.arange(40, 56))
    PM._take_prompt(ex, c)
    assert (c.looks[:, :HOST] == 10.0).all() and (c.looks[:, 40:56] == c.s.look_cap).all()


# -- the estimate: long heat, prompt and answer weighed together (the default rule) ----------------------------------------------------------------------


def _drain(e, hot, rows, windows=1):
    R = np.zeros((L, E))
    R[:, hot] = rows * K / len(hot)
    e.observe(R, rows, windows)


def _last_boot(hot, rows=100_000.0):
    """The lookups of a boot that decoded ``rows`` rows, nearly all of them on ``hot``."""
    p = np.full((L, E), 1e-3)
    p[:, hot] = 1.0
    return p / p.sum(axis=1, keepdims=True) * rows * K


def _est(prior_hot=None, rows=100_000.0):
    return PM.Estimate(L, E, K, None if prior_hot is None else _last_boot(prior_hot, rows))


def test_the_estimate_is_lookups_in_64_rows_and_weighs_its_sources_by_rows():
    e = _est(np.arange(0, 16))                                          # the last boot's decode: 16 experts, a quarter of the rows each
    assert np.allclose(e.looks[:, :16], 16.0, atol=0.2) and (e.looks[:, 16:] < 0.2).all()
    _prompt_rows = np.zeros((L, E))
    _prompt_rows[:, 40:56] = 4000 * K / 16
    e.prompt(_prompt_rows, 4000.0, 1)                                   # 64 rows of prompt beside 256 of long heat: a fifth
    assert np.allclose(e.looks[:, 40:56], 16.0 * 64 / 320, atol=0.1) and np.allclose(e.looks[:, :16], 16.0 * 256 / 320, atol=0.2)
    for _ in range(2000):
        _drain(e, np.arange(60, 76), 4.0)                               # the answer takes over, up to its own memory (HALF / ln 2 = 369 rows)
    n = e.HALF / np.log(2)
    assert np.allclose(e.looks[:, 60:76], 16.0 * (n + 256 * e.total[0, 60] / e.rows * 4) / (n + 256), rtol=0.02)
    assert e.looks[0, 0] > e.looks[0, 90] + e.MARGIN                    # and what the traffic before it used is still known


@pytest.mark.parametrize("rows,told", [(100, 100.0), (4_096, 4_096.0), (100_000, 4_096.0)])
def test_the_last_boot_weighs_as_many_rows_as_it_decoded(rows, told):
    """Candidates often run a minute: a boot of 100 rows is no long heat. This boot's own rows outweigh it at once."""
    e = _est(np.arange(16), float(rows))
    assert np.isclose(e.rows, told)
    _drain(e, np.arange(60, 76), 400.0, windows=100)
    long_share = e.total[0, :16].sum() / e.total[0].sum()
    assert np.isclose(long_share, told / (told + 400.0), atol=0.02)


def test_a_drain_of_many_rounds_counts_like_its_rounds():
    a, b = _est(np.arange(16)), _est(np.arange(16))
    for _ in range(100):
        _drain(a, np.arange(40, 56), 4.0)
    _drain(b, np.arange(40, 56), 400.0, windows=100)
    assert np.allclose(a.looks, b.looks, rtol=0.02) and np.isclose(a.n, b.n, rtol=0.02) and a.rows == b.rows


@pytest.mark.parametrize("tokens,sessions,left", [(30, 1, 0.92), (4000, 1, 0.30), (4000, 3, 1.0)])
def test_what_a_prompt_leaves_of_the_answer_before(tokens, sessions, left):
    e = _est()
    _drain(e, np.arange(16), 200.0)
    s0 = e.S[0, 0]
    h = np.zeros((L, E))
    h[:, 40:56] = tokens * K / 16
    e.prompt(h, float(tokens), sessions)
    assert np.isclose(e.S[0, 0] / s0, left, atol=0.01)
    assert np.isclose(e.S[0, 40], min(tokens, 64) * K / 16)


def test_the_exchange_ranks_by_the_estimate_unless_told_otherwise(monkeypatch, caplog):
    ex = Ex()
    ex.__dict__["_heat_prior"] = _last_boot(np.arange(HOST))
    c = _counters(ex)
    R = np.zeros((L, E))
    R[:, 40:56] = 200 * K / 16
    ex._take_windows = 50
    PM.feed(ex, R, L, E)                                                # an answer of 200 rows that a 3080 served
    T = np.asarray(ex.tables.tier_of)
    pk = PM.pick(PM.rule_of(ex, c), T, np.ones((L, E), bool), 0, (1, 2))
    assert pk.ok.all() and np.isin(pk.hot, np.arange(40, 56)).all() and pk.admitted.all()
    monkeypatch.setenv(PM.RULE_ENV, "looks")
    assert PM.rule_of(ex, c) is c                                       # (it counts from here on: only the rule in force is kept up)
    monkeypatch.setenv(PM.RULE_ENV, "estimate")
    assert PM.rule_of(ex, c) is ex.__dict__["_promo_est"]


def test_an_expert_the_traffic_always_used_is_not_thrown_out_for_a_little_heat():
    """The start of a new topic: what c13's rule had thrown out for the topic before it."""
    ex = Ex()
    ex.__dict__["_heat_prior"] = _last_boot(np.arange(HOST))            # every one of the 32: 8 lookups in 64 rows
    c = _counters(ex)
    e = PM.estimate_of(ex, c)
    R = np.zeros((L, E))
    R[:, 40:56] = 20 * K / 16                                           # 20 rows of an answer: 5 lookups of each, all off the 5090
    e.observe(R, 20.0, 5)
    T = np.asarray(ex.tables.tier_of)
    assert not PM.pick(e, T, np.ones((L, E), bool), 0, (1, 2)).ok.any()
    c.observe(R, (T != 0).astype(float), windows=5)
    assert PM.pick(c, T, np.ones((L, E), bool), 0, (1, 2)).ok.all()     # Basalt's counters know nothing of the 32: up at once


def _exchange(ex, c, scans):
    """``scans`` scans, one exchange a layer each -> how many there were."""
    T, n = np.asarray(ex.tables.tier_of), 0
    for _ in range(scans):
        PM._take_prompt(ex, c)
        pk = PM.pick(PM.rule_of(ex, c), T, np.ones((L, E), bool), 0, (1, 2))
        for l in np.flatnonzero(pk.ok):
            T[l, pk.hot[l]], T[l, pk.cold[l]] = T[l, pk.cold[l]], T[l, pk.hot[l]]
            n += 1
    return n


@pytest.mark.parametrize("arm", ["estimate", "looks"])
def test_between_two_arms_the_exchange_goes_back_to_a_fresh_start(monkeypatch, arm):
    """A measurement compares arms in one boot: each begins at the start placement and knows nothing of the arm before."""
    ex = Ex()
    ex.__dict__["_heat_prior"] = _last_boot(np.arange(HOST))
    c, T0 = _counters(ex), np.asarray(ex.tables.tier_of).copy()
    monkeypatch.setenv(PM.RULE_ENV, arm)
    R = np.zeros((L, E))
    R[:, 40:72] = 1000 * K / 32
    ex._take_windows = 250
    PM.feed(ex, R, L, E)                                                # the arm before: an answer of 1000 rows none of whose experts lay on the 5090
    assert _exchange(ex, c, 60) > 0 and not (np.asarray(ex.tables.tier_of) == T0).all()
    monkeypatch.setenv(PM.RULE_ENV, "start")
    _exchange(ex, c, 60)
    assert ((np.asarray(ex.tables.tier_of) == 0) == (T0 == 0)).all() and _exchange(ex, c, 5) == 0      # there, and it stays
    PM.feed(ex, R, L, E)                                                # the answer that carried it back is forgotten too
    monkeypatch.setenv(PM.RULE_ENV, arm)
    PM.note_prompt(ex, 0, R[0])
    PM.note_prompt(ex, 1, R[1])
    PM._take_prompt(ex, c)                                              # the arm's first prompt counts, nothing before it does
    e = PM.estimate_of(ex, c)
    assert e.n == PM.SEED_TOKENS and e.rows == e.PRIOR_ROWS and (c.looks[:, :40] == 0).all() and c.uses.sum() == 0


def test_without_a_last_boot_the_switch_of_the_measurement_changes_nothing(monkeypatch):
    ex = Ex()
    c = _counters(ex)
    monkeypatch.setenv(PM.RULE_ENV, "start")
    assert PM.rule_of(ex, c) is PM.estimate_of(ex, c)


def test_the_estimate_starts_from_the_last_boots_decode_not_its_prefills(tmp_path):
    import json

    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    live, dec = np.ones((L, E)), np.ones((L, E))
    live[:, 60:70] = 50_000.0                                           # what the prefills used
    dec[:, 5:15] = 50_000.0                                             # what the answers used
    for name, h in (("formhp-heat-live.json", live), (SC.DECODE_FILE, dec)):
        (tmp_path / name).write_text(json.dumps({str(l): h[l].tolist() for l in range(L)}))
    rec = SC.HeatRecorder(L, E, path="", prior_path=str(tmp_path / "formhp-heat-live.json"))
    assert (rec.prior == dec).all() and rec.counts.sum() == 0           # a start for the estimate, never this boot's heat
    from flliper.srt import formhp_construct as FC

    ex = Ex()
    FC.ExecutorObserver(ex, E, rec)
    assert (ex.__dict__["_heat_prior"] == dec).all()
    e = PM.estimate_of(ex, _counters(ex))
    assert (e.looks[:, 5:15].min() > e.looks[:, 60:70].max()) and e.rows == e.PRIOR_ROWS
    (tmp_path / SC.DECODE_FILE).unlink()
    assert (SC.HeatRecorder(L, E, path="", prior_path=str(tmp_path / "formhp-heat-live.json")).prior == live).all()


# -- a prompt that is still being read -----------------------------------------------------------------------------------------------------------------


def test_half_a_prompt_waits_and_all_its_chunks_count_together():
    ex = Ex()
    c = _counters(ex, looks=10.0)
    _prompt(ex, 2000, np.arange(40, 48))
    PM.note_prompt_state(ex, True, 2)                                   # another session's decode rounds scan and drain between the chunks
    R = np.zeros((L, E))
    R[:, :K] = 1.0
    PM._take_prompt(ex, c)
    PM.feed(ex, R, L, E)
    assert (c.looks[:, 40:48] == 10.0).all() and c.__dict__.get("seeds", 0) == 0 and "_prompt_hist" in ex.__dict__
    _prompt(ex, 2000, np.arange(48, 56))                                # the last chunk routes elsewhere
    PM.note_prompt_state(ex, False, 1)
    PM._take_prompt(ex, c)
    assert c.seeds == 1 and "_prompt_hist" not in ex.__dict__
    assert (c.admitted_now[:, 40:56] == PM.SEED_SCANS).all()            # both chunks, taken once
    before = c.looks.copy()
    PM._take_prompt(ex, c)
    assert (c.looks == before).all()


def _sched(reading=False, running=0, last=None):
    reqs = lambda n: [object()] * n  # noqa: E731
    lb = None if last is None else NS(reqs=reqs(last[1]), forward_mode=NS(is_extend=lambda: last[0]))
    return NS(chunked_req=object() if reading else None, running_batch=NS(reqs=reqs(running)), last_batch=lb)


@pytest.mark.parametrize("sched,want", [
    (_sched(), (False, 0)),
    (_sched(reading=True, running=2, last=(True, 1)), (True, 3)),
    (_sched(running=0, last=(True, 1)), (False, 1)),                    # alone: its last chunk just ran, it is not merged yet
    (_sched(running=1, last=(True, 1)), (False, 2)),                    # beside another session
    (_sched(running=2, last=(False, 2)), (False, 2)),                   # a decode batch is the running one
])
def test_the_scheduler_says_whether_a_prompt_is_half_read_and_how_many_sessions_run(sched, want):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    d = NS(executor=Ex())
    SC.note_prompt_state(d, sched)
    assert d.executor.__dict__["_prompt_state"] == want


def test_the_idle_tick_notes_it_before_any_scan():
    import inspect

    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    src = inspect.getsource(SC.scheduler_idle_tick)
    assert src.index("note_prompt_state(d, sched)") < src.index("_EVENTS[")


# -- the whole way: the prefill's rows in, the exchange on the cards ---------------------------------------------------------------------------------


def test_every_routed_lookup_of_a_prefill_pass_reaches_the_seed(monkeypatch):
    """The way the host's prefill rounds take: ``_observe_prefill`` -> ``ExecutorObserver.prefill_counts`` -> the cascade executor (c13's log: the lookups counted
    in a minute are the tokens read in it, 130 489 of 130 523)."""
    import test_formhp_rundenaufwand_1027 as RA
    import torch

    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_worker_forward as WF

    ex = RA._executor(RA._settings(), RA._ConstClock())
    ob = FC.ExecutorObserver(ex, int(ex.E))
    rng = np.random.default_rng(3)
    want = np.zeros((int(ex.L), int(ex.E)))
    for _ in range(3):                                                  # three chunks of a prompt
        for l in range(int(ex.L)):
            n = rng.integers(0, 50, int(ex.E))
            want[l] += n
            WF._observe_prefill(ob, l, counts=torch.from_numpy(n))
    assert (ex.__dict__["_prompt_hist"] == want).all()


def _rig(monkeypatch):
    import test_formhp_bufswap_integration_1120 as BI

    BI.ke.set_boot_tokens(None)
    BI.ke.install(None)
    for key in list(BI.BX.STATS):
        BI.BX.STATS[key] = 0.0 if isinstance(BI.BX.STATS[key], float) else (0 if isinstance(BI.BX.STATS[key], int) else BI.BX.STATS[key])
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH", "0")
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    return BI, rig


@pytest.mark.parametrize("how", ["prompt", "off", "half_read"])
def test_in_the_rig_the_prompts_expert_comes_up_without_one_decode_count(monkeypatch, how):
    monkeypatch.setenv("FLLIPER_FORMHP_PROMO_PROMPT_SEED", "0" if how == "off" else "1")
    BI, rig = _rig(monkeypatch)
    try:
        rig.bx.promo = True
        ex = rig.d.executor
        ex.L, ex.E = rig.L, rig.E
        T = np.asarray(rig.w.mirror.tier_of)
        l = 0
        e = int(np.flatnonzero(T[l] == BI.P1)[0])
        ex.__dict__["_promo"] = PM.Counters(rig.L, rig.E, top_k=1, settings=PM.Settings())
        rig.heat[:, e] = 0.0                                            # the long heat says: stay
        PM.note_prompt_state(ex, how == "half_read", 1)
        row = np.zeros(rig.E)
        row[e] = 3000.0
        for l_ in range(rig.L):
            PM.note_prompt(ex, l_, row)
        for _ in range(60):
            rig.heat += 1e-6
            rig.boundary()
        up = int(np.asarray(rig.w.mirror.tier_of)[l, e]) == BI.H
        assert up == (how == "prompt"), (how, BI.BX.STATS.get("promo_launched"), BI.BX.STATS.get("promo_held"))
        if how == "half_read":
            PM.note_prompt_state(ex, False, 1)                          # the last chunk is through
            for _ in range(60):
                rig.heat += 1e-6
                rig.boundary()
            assert int(np.asarray(rig.w.mirror.tier_of)[l, e]) == BI.H
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


def test_the_measuring_switch_is_taken_at_run_time():
    from flliper.srt import formhp_pf2b_switches as SW

    assert {"FLLIPER_FORMHP_PROMO_PROMPT_SEED", PM.RULE_ENV} <= set(SW.NAMES)


# -- the instrument: how the first rounds behind a prompt went ------------------------------------------------------------------------------------------


class _Card:
    """The graph's counters on a CPU device: the real GraphStats, its mirror filled round by round."""

    def __init__(self, ex):
        from flliper.srt import formhp_graph_window as GW

        self.stats = GW.GraphStats(L, E, GW.GraphState("cpu"))
        assert self.stats.heat_cum
        self.gr = NS(rt=NS(observe=NS(executor=ex)), stats=self.stats)
        self.GW = GW

    def round(self, experts):
        self.stats._h_heat[:, experts] += 1
        self.GW.FormhpGraphRuntime._after_prompt(self.gr)


@pytest.fixture
def clock(monkeypatch, caplog):
    import logging

    t = [100.0]
    monkeypatch.setattr(PM, "time", NS(perf_counter=lambda: t[0], monotonic=lambda: t[0], time=lambda: t[0]))
    caplog.set_level(logging.INFO, logger=PM.logger.name)
    t.append(lambda: [r.getMessage() for r in caplog.records if "AFTER-PROMPT" in r.getMessage()])
    return t


def _go(card, clock, n, experts, ms=9.0):
    for _ in range(n):
        clock[0] += ms / 1e3
        card.round(experts)


@pytest.mark.parametrize("seed", ["1", "0"])
def test_the_line_names_share_and_round_time_behind_a_prompt(clock, monkeypatch, seed):
    monkeypatch.setenv("FLLIPER_FORMHP_PROMO_PROMPT_SEED", seed)
    ex = Ex()
    card = _Card(ex)
    _go(card, clock, 30, np.arange(4))                                  # no prompt: nothing measured
    _prompt(ex, 3000, np.arange(40, 56), chunks=3)
    PM.note_prompt_state(ex, True, 1)
    _go(card, clock, 5, np.arange(4))                                   # half read: other sessions' rounds do not count
    PM.note_prompt_state(ex, False, 1)
    clock[0] += 0.5
    card.round(np.arange(4))                                            # the base
    take0 = card.stats.heat_take()
    _go(card, clock, 50, np.r_[0:2, 40:42], ms=9.0)                     # half of the lookups on the 5090
    _go(card, clock, 50, np.r_[0:3, 40:41], ms=8.0)
    ex.tables.tier_of[:, 40:42] = 0                                     # exchanged up
    _go(card, clock, 100, np.r_[0:2, 40:42], ms=7.0)
    (ln,) = clock[1]()
    assert f"tokens=3000 sessions=1 rule=- seed={seed} ring=0 hold=0 margin=" in ln
    assert "rounds 1-50 share=0.500 ms=9.00 prefill=0 | rounds 51-100 share=0.750 ms=8.00 prefill=0 | rounds 101-200 share=1.000 ms=7.00 prefill=0" in ln
    assert int(take0.sum()) == 36 * 4 * L and int(card.stats.heat_take().sum()) == 200 * 4 * L      # the rule's own takes miss nothing
    _go(card, clock, 300, np.arange(4))
    assert len(clock[1]()) == 1


def test_a_short_answer_says_what_it_reached_and_idle_rounds_do_not_count(clock):
    ex = Ex()
    card = _Card(ex)
    _prompt(ex, 500, np.arange(40, 56))
    _go(card, clock, 81, np.arange(4))
    clock[0] += 5.0                                                     # the answer is over; a health check comes every few seconds
    card.round(np.arange(4))
    (ln,) = clock[1]()
    assert "rounds 1-50 " in ln and "51-100" not in ln
    _prompt(ex, 500, np.arange(40, 56))
    _go(card, clock, 20, np.arange(4))
    _prompt(ex, 500, np.arange(40, 56))                                 # the next prompt after 19 rounds: nothing reached, no line
    assert len(clock[1]()) == 1 and ex.__dict__["_after"].n == -1


def test_the_measure_never_breaks_a_round(clock):
    ex = Ex()
    _prompt(ex, 500, np.arange(40, 56))
    a = ex.__dict__["_after"]
    a.round(ex, NS(heat_peek=lambda: (_ for _ in ()).throw(RuntimeError("gone"))))
    assert "_after" not in ex.__dict__


def test_both_ways_a_decode_round_is_counted_ask_the_measure():
    import inspect

    from flliper.srt import formhp_graph_window as GW

    for fn in (GW.FormhpGraphRuntime.run_lagged, GW.FormhpGraphRuntime.after_replay):
        src = inspect.getsource(fn)
        assert src.count("rounds_replayed += 1") == 1 and "FormhpGraphRuntime._after_prompt(self)" in src.split("rounds_replayed += 1")[1][:120]
