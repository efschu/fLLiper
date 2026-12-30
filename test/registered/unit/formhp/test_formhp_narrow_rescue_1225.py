# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: a pass of one row beside a kept pool of 3 GiB (98 rows, 97 passes, 13 s) drops the pool and asks for the width again."""
import types

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pfpool as PP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
MIB = 1 << 20


@pytest.fixture
def card(monkeypatch):
    c = types.SimpleNamespace(free=722, kept=2973, drops=0, returned=2900)
    monkeypatch.delenv("FLLIPER_FORMHP_NARROW_RESCUE", raising=False)
    monkeypatch.setattr(PP, "on", lambda: True)

    def release(why=""):
        n, c.kept = c.kept, 0
        c.drops += bool(n)
        c.pending = n
        return n * MIB

    monkeypatch.setattr(PP, "release", release)

    def empty():
        c.free += min(getattr(c, "pending", 0), c.returned)

    c.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(mem_get_info=lambda *a: (c.free * MIB, 32111 * MIB), empty_cache=empty))
    c.fit = CF.ChunkFit.__new__(CF.ChunkFit)
    return c


def test_the_pool_goes_and_the_width_is_asked_again(card):
    assert card.fit._narrow_rescue(card.torch, 1, 98) is True
    assert card.drops == 1 and card.free == 722 + 2900
    assert card.fit._narrow_rescue(card.torch, 1, 98) is False                  # nothing is kept any more: the narrow pass runs, no loop


@pytest.mark.parametrize("w,rem", [(64, 98), (4096, 9000), (1, 1), (12, 12), (1, None), (1, 0)])
def test_a_pass_as_wide_as_what_waits_or_wide_enough_touches_nothing(card, w, rem):
    assert card.fit._narrow_rescue(card.torch, w, rem) is False and card.drops == 0


def test_no_second_round_inside_a_rescue_off_by_the_switch_and_no_gain(card, monkeypatch):
    card.fit._rescuing = True
    assert card.fit._narrow_rescue(card.torch, 1, 98) is False and card.drops == 0
    card.fit._rescuing = False
    monkeypatch.setenv("FLLIPER_FORMHP_NARROW_RESCUE", "0")
    assert card.fit._narrow_rescue(card.torch, 1, 98) is False and card.drops == 0
    monkeypatch.delenv("FLLIPER_FORMHP_NARROW_RESCUE")
    card.returned = 40                                                          # live blocks hold it: asking again would say the same
    assert card.fit._narrow_rescue(card.torch, 1, 98) is False and card.drops == 1


def test_decide_asks_exactly_once_more(monkeypatch, card):
    """The real tail of decide: MUTANT (no call, or no guard): one decision, or a recursion."""
    src = open(CF.__file__).read()
    body = src[src.index("        self._pend_run = (int(rows), int(w))\n"):src.index("    #: rows below which a pass counts as narrow")]
    ns, calls = {}, []
    exec("def tail(self, torch, rows, w, first_rem, forward_ct=0, more_waiting=False, first_prefix=None):\n" + body, ns)
    fit = card.fit

    def decide(forward_ct, first_rem=None, more_waiting=False, first_prefix=None):
        calls.append(card.free)
        w = 98 if card.free > 1500 else 1
        return ns["tail"](fit, card.torch, w, w, first_rem)

    fit.decide = decide
    assert decide(0, 98) == 98 and calls == [722, 3622] and fit._rescuing is False
    card.kept, card.free, card.returned = 500, 700, 200
    calls.clear()
    assert decide(0, 98) == 1 and len(calls) == 2                                # it won something, but not enough: the narrow pass runs
