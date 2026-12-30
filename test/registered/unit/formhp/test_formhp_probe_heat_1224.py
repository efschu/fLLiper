# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 FORMHP-PROBES: what only answers a probe teaches the placement nothing.

An idle Nano was asked for its health 574 times in 43 minutes (24.12.2026), by nobody for anything else: 1 560 moves of experts, 28 of the 5090's 154 a layer exchanged for those of the health
token. The host here is the one of ``test_formhp_heat_ring_1222`` (the real hooks, a card that lags); the scheduler's word comes through the real hook in front of every forward.
Every docstring names the MUTANT that turns the test red."""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fcn  # noqa: E402
from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_probes as P  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_heat_ring_1222 import Host  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def req(rid="r1", new=512, n=3000):
    return types.SimpleNamespace(rid=rid, sampling_params=types.SimpleNamespace(max_new_tokens=new), origin_input_ids=[1] * n)


HEALTH = req("HEALTH_CHECK_4ea0", 1, 1)
PING = req("ping", 1, 12)
REAL = req()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    P.NOW[0] = False
    P.STATS.update(takes=0, rounds=0, prompts=0)
    yield
    P.NOW[0] = False


def batch(*reqs, extend=False):
    return types.SimpleNamespace(reqs=list(reqs), extend_num_tokens=3, forward_mode=types.SimpleNamespace(is_extend=lambda: extend))


def forward(*reqs, extend=False):
    """The scheduler sends a batch on its way (a host without a chunk fit)."""
    hooks.chunk_fit_note_forward(types.SimpleNamespace(forward_ct=1), batch(*reqs, extend=extend))


@pytest.mark.parametrize("r, probe", [(HEALTH, True), (PING, True), (REAL, False), (req("warm", 1, 5000), False), (req("short", 2, 5), False), (req("open", None, 5), False),
                                      (types.SimpleNamespace(rid=None), False), (req("score", 0, 64), True)])
def test_what_a_probe_is(r, probe):
    """The server's own question, and one of at most 64 tokens that asks for one token at most. A client that warms its cache with a long prompt and one token is none: it comes back for more.
    MUTANT: the rid alone; or one token whatever the prompt."""
    assert P.is_probe(r) is probe


def test_a_batch_counts_as_soon_as_somebody_real_is_in_it(monkeypatch):
    """MUTANT: the first request decides."""
    for reqs, only in (((HEALTH,), True), ((HEALTH, PING), True), ((HEALTH, REAL), False), ((REAL,), False), ((), False)):
        forward(*reqs)
        assert P.NOW[0] is only, reqs
    forward(HEALTH)
    hooks.chunk_fit_note_forward(types.SimpleNamespace(forward_ct=1), types.SimpleNamespace(reqs=[object()], forward_mode=types.SimpleNamespace(is_extend=lambda: False)))
    assert P.NOW[0] is False
    monkeypatch.setenv(P.ENV, "1")
    forward(HEALTH)
    assert P.NOW[0] is False


@pytest.mark.parametrize("ring", [False, True])
def test_the_rounds_of_a_probe_reach_no_heat_and_no_clock(monkeypatch, caplog, ring):
    """A conversation, an hour of health questions, the conversation goes on: the exchange hears of the conversation's rounds only, each once, and its round clock counts those only.
    MUTANT: probes are fed; or their lookups come along with the next real take (the difference is not taken away)."""
    h, rng = Host(monkeypatch, on=ring), np.random.default_rng(3)
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        for block in (REAL, HEALTH, REAL):
            for _ in range(24):
                forward(block)
                h.round(rng)
                h.idle()                      # nothing else runs: every round is taken by itself
    real = [a for i, a in enumerate(h.adds) if not 24 <= i < 48]
    assert np.array_equal(h.taken(), np.sum(real, axis=0))
    assert sum(n for _h, _r, n in h.obs.calls) == 48
    assert P.STATS["takes"] == 24 and P.STATS["rounds"] == 24
    assert len([r for r in caplog.records if r.getMessage().startswith(P.MARK)]) == 5      # at the 1st, 2nd, 4th, 8th, 16th


def test_counts_that_come_a_round_late_smear_the_border_and_nothing_else(monkeypatch):
    """Without the native launcher the mirror is a round behind here: a take holds the counts of the round before. The conversation's last round is left out with the first probe, the last probe comes
    along with the next real round: one round each, never the hour in between. MUTANT: none (it pins what a late copy costs)."""
    h, rng = Host(monkeypatch, on=False, native=False), np.random.default_rng(3)
    for block in (REAL, HEALTH, REAL):
        for _ in range(24):
            forward(block)
            h.round(rng)
            h.idle()
    a = h.adds
    assert np.array_equal(h.taken(), sum(a[:23]) + a[47] + sum(a[48:71])) and P.STATS["takes"] == 24


def test_a_real_round_among_probes_brings_its_take(monkeypatch):
    """The host is ahead of the card: one take covers several rounds. One real request among them, and all of them count. MUTANT: the last round of a take decides."""
    h, rng = Host(monkeypatch, on=False), np.random.default_rng(4)
    for r in (HEALTH, REAL, HEALTH, HEALTH):
        forward(r)
        h.round(rng)                          # the card lags: no round's copies are through when the next one is launched
    h.idle()
    assert np.array_equal(h.taken(), np.sum(h.adds, axis=0)) and P.STATS["takes"] == 0


def test_a_count_that_lands_after_its_take_is_not_lost(monkeypatch):
    """No round since the last take, but counts of the conversation's last round land now: they are fed. MUTANT: "no real round since" alone is read as a probe."""
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "1")
    st = gw.GraphStats(2, 4, gw.GraphState("cpu"), heat=True)
    st.heat.fill_(5)
    st.snapshot_async()
    snap = st.read(force=True)
    assert snap["heat_probe"] is False and int(snap["heat"].sum()) == 40


def test_inside_a_run_the_heat_alone_is_fed_and_not_for_a_probe(monkeypatch):
    """``_consume_heat``, the feed without a stats snapshot. MUTANT: it does not ask."""
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "1")
    st = gw.GraphStats(2, 4, gw.GraphState("cpu"), heat=True)
    fed = []
    obs = types.SimpleNamespace(takes_rounds=True, counts_all=lambda h, rnd=None, rounds=1: fed.append((int(h.sum()), rounds)))
    g = types.SimpleNamespace(stats=st, rt=types.SimpleNamespace(observe=obs, _cursor=types.SimpleNamespace(round=9)))
    for r, add in ((HEALTH, 1), (REAL, 10)):
        for _ in range(3):
            forward(r)
            st.heat.add_(add)
            gw._one_more_round(st)
        st.snapshot_async()
        gw.FormhpGraphRuntime._consume_heat(g)
    assert fed == [(3 * 10 * 8, 3)] and P.STATS == {"takes": 1, "rounds": 3, "prompts": 0}
    assert st.heat_rounds == 0 and st.heat_probes == 0


def test_the_prompt_of_a_probe_seeds_nothing():
    """A one-token prompt aged what the last prompt had taught and ended its measure. MUTANT: ``prefill_counts`` does not ask."""
    seen, rec = [], []
    ob = object.__new__(fcn.ExecutorObserver)
    ob.executor = types.SimpleNamespace(observe_prefill_row=lambda l, row: seen.append((l, int(row.sum()))))
    ob.recorder = types.SimpleNamespace(add=lambda l, row: rec.append(l), mark_prefill=lambda l, row: None)
    ob.tier_cost, ob.num_experts = None, 8
    for r in (HEALTH, REAL):
        forward(r, extend=True)
        for layer in range(3):
            ob.prefill_counts(layer, torch.full((8,), 2))
    assert seen == [(0, 16), (1, 16), (2, 16)] and rec == [0, 1, 2] and P.STATS["prompts"] == 1


def test_a_probes_round_is_no_round_behind_a_prompt(monkeypatch):
    """The measure behind a prompt (AFTER-PROMPT) counts the answer's rounds. MUTANT: the health rounds in the pause behind it count as well."""
    n = []
    g = types.SimpleNamespace(stats=None, rt=types.SimpleNamespace(observe=types.SimpleNamespace(executor=types.SimpleNamespace(_after=types.SimpleNamespace(round=lambda ex, st: n.append(1))))))
    for r in (REAL, HEALTH, HEALTH):
        forward(r)
        gw.FormhpGraphRuntime._after_prompt(g)
    assert len(n) == 1
