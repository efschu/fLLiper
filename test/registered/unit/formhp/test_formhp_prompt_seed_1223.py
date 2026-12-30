"""nemochonk-422b-1223: the prompt's routing seeds the exchange's looks (Basalt seed_usage_from_prompt)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_promo as PM

L, E, K = 2, 64, 4


class Ex:
    def __init__(self):
        self.L, self.E, self.tuner = L, E, NS(top_k=K)
        T = np.zeros((L, E), np.int64)
        T[:, 20:] = 3                                                    # 0..19 on the card, the rest in RAM
        self.tables = NS(tier_of=T)


def _hist(tokens, hot):
    h = np.zeros(E)
    h[hot] = tokens * K / len(hot)
    return h


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(PM.TRACE_ENV, "0")
    monkeypatch.delenv("FLLIPER_FORMHP_PROMO_PROMPT_SEED", raising=False)


def test_a_long_prompt_makes_its_experts_hot_before_the_answer():
    ex = Ex()
    PM.feed(ex, np.zeros((L, E)) + (np.arange(E) < 4), L, E)
    c = PM.counters_of(ex)
    c.looks[:] = 0.0
    c.looks[:, 5] = 10.0                                                 # the old topic, resident
    hot = np.arange(30, 40)
    for _ in range(2):                                                   # two chunks
        for l in range(L):
            PM.note_prompt(ex, l, _hist(1000, hot))
    R = np.zeros((L, E))
    R[:, :K] = 1.0
    PM.feed(ex, R, L, E)
    assert (c.looks[:, hot] >= 2.0 + c.looks[:, 10:11]).all()            # RAM_MARGIN_LOOKS over a resident expert nobody asks for
    assert (c.looks[:, 5] < 4.0).all() and c.looks.max() <= c.s.look_cap
    before = c.looks.copy()
    PM.feed(ex, R, L, E)
    assert (c.looks[:, hot] <= before[:, hot]).all() and "_prompt_hist" not in ex.__dict__          # taken once


def test_only_the_top_experts_in_ram_are_seeded_and_a_short_prompt_is_not_scaled_up():
    c = PM.Counters(L, E, K)
    T = Ex().tables.tier_of
    h = np.tile(np.arange(E, dtype=float) + 1.0, (L, 1))
    assert c.seed_from_prompt(h, 640.0, T) == L * PM.SEED_TOP
    assert (c.looks[:, 20:E - PM.SEED_TOP] == 0).all() and (c.looks[:, E - PM.SEED_TOP:] > 0).all() and (c.looks[:, :20] > 0).all()
    s = PM.Counters(L, E, K)
    one = np.zeros((L, E))
    one[:, 50] = 1.0
    s.seed_from_prompt(one, 25.0, T)
    assert (s.looks[:, 50] == 1.0).all()                                 # one lookup: below the margin of 2
    assert s.seed_from_prompt(np.zeros((L, E)), 0.0, T) == 0


def test_the_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PROMO_PROMPT_SEED", "0")
    ex = Ex()
    PM.note_prompt(ex, 0, _hist(100, np.arange(30, 40)))
    assert "_prompt_hist" not in ex.__dict__
