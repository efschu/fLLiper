# SPDX-License-Identifier: Apache-2.0
"""What lies between a prompt and the first round of the answers behind it (models/deepseek_v41_ahead.First): a clock that only looks. Where the server asks it is played by test_deepseek_v41_ride_1229's world."""
import re

import pytest
from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, played, text_of, toy  # noqa: F401
from test_deepseek_v41_ride_1229 import Riding
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41_ahead as A
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


class Event:
    """Of the card's clock, ms."""

    def __init__(self, at):
        self.at = at

    def elapsed_time(self, other):
        return other.at - self.at


def first(monkeypatch, card):
    now = [0.0]
    f = A.First(False, clock=lambda: now[0])
    if card:
        monkeypatch.setattr(f, "_mark", lambda: Event(max(1e3 * now[0], card[0])))
    return f, lambda ms: now.__setitem__(0, now[0] + ms / 1e3), lambda: 1e3 * now[0]


def test_the_parts_add_up(monkeypatch):
    """A card that is at the prompt for 9 ms more when the first round is made, a drafter of 5 ms, and three rounds."""
    card = [0.0]
    f, wait, now = first(monkeypatch, card)
    lines = []
    for i in range(2 * f.PROMPTS):
        f.read("a pass" if i % 4 == 0 else "rounds")
        wait(3.0), f.begins()
        wait(1.0), f.starts()
        card[0] = now() + 9.0
        f.marks = [f._mark()]                                                                      # (recorded now, reached when the card is through with the prompt)
        wait(14.0), f.drafted()
        wait(2.0), f.launched()
        for ms, rows in ((40.0, 8), (20.0, 6), (18.0, 6)):
            line = f.round(Event(0.0), Event(ms), rows)
            lines += [line] if line else []
        assert f.round(Event(0.0), Event(99.0), 9) is None, "the fourth one is a round as any other"
    assert len(lines) == 2 and lines[0] == lines[1]
    assert "the last 64 (16 read by a pass, 48 read by rounds): 20.0 ms from its forward to the first round's launch: scheduler 3.0 + begin 1.0 + card 9.0 + drafter 5.0 + launch 2.0 (" in lines[0], lines[0]
    assert lines[0].endswith("on the card the first three rounds took 40.0 ms (8.0 rows), 20.0 ms (6.0 rows), 18.0 ms (6.0 rows)")


def test_who_is_not_asked_in_turn_is_not_counted(monkeypatch):
    f, wait, _now = first(monkeypatch, None)
    f.begins(), f.starts(), f.drafted(), f.launched()                                               # an answer that goes on, no prompt in front of it
    assert f.round(None, None, 3) is None and f.n == 0 and not f.left
    f.read("rounds"), f.read("rounds"), wait(2.0), f.begins(), wait(1.0), f.begins(), f.starts(), f.launched()      # (two prompts one behind the other; nobody had to propose)
    assert f.round(None, None, 3) is None and f.n == 1 and f.sums["scheduler"] == pytest.approx(2.0) and f.sums["drafter"] == f.sums["card"] == 0.0
    f.read("rounds")                                                                                # (the next prompt comes before three rounds are over)
    assert f.left == 0 and f.round(None, None, 3) is None and f.n == 1


@played
def test_the_server_asks_it(toy, caplog):  # noqa: F811
    """Every prompt has one entry, whatever rides or is held back beside it, and what is said is the same as without."""
    x = Riding(toy, 3, 0.9)
    x.ahead.first.PROMPTS = 3
    x.comes(0, text_of(20, 1), 60)
    x.ahead.first.read("a pass")                                                                    # (this world reads its first prompt without the server's forward)
    caplog.set_level("INFO")
    x.decode([0], True)
    for k, n in enumerate((30, 9), 1):
        for _ in range(3):
            x.decode(sorted(x.states))
        x.reads(text_of(n, k))
        x.ahead.first.read("rounds")
        x.decode(sorted(x.states), True)
    for _ in range(3):
        x.decode(sorted(x.states))
    line, = [r.getMessage() for r in caplog.records if "DS41 behind a prompt" in r.getMessage()]
    assert "the last 3 (1 read by a pass, 2 read by rounds)" in line and x.ahead.first.n == 0
    ms, parts = float(re.search(r": ([\d.]+) ms from", line)[1]), [float(v) for v in re.findall(r"(?:scheduler|begin|card|drafter|launch) ([\d.]+)", line)]
    assert len(parts) == 5 and ms == pytest.approx(sum(parts), abs=0.3)
