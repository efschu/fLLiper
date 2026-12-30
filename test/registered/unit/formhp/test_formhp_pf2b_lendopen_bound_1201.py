# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-lendopen-bound-1201 (446): an attempt whose region the 5090's household never covers ends by name after a bound.

Z1E72 (4489d57e2e) 01.12., the third long session of the boot: 148 asks "grant room 4700->9216 (+4516) warte=victims-moved
max 2157 ms", the attempt stood 368 s in lendopen ("covered 7672 < need 7672 MiB" at the close), today's path beside it took 369.9 s."""

import types

import pytest

from flliper.srt import formhp_pf2b_book as PB
from flliper.srt import formhp_pf2b_exec as EX


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    saved = dict(PB._EXTRA_GRANT)
    monkeypatch.delenv(EX.LENDOPEN_MAX_ENV, raising=False)
    yield
    PB._EXTRA_GRANT.clear()
    PB._EXTRA_GRANT.update(saved)


def _grant(ok=True, wait="", covered=None):
    return types.SimpleNamespace(ok=ok, wait=wait, covered_mib=covered)


def test_446_a_grant_that_waits_is_not_covered_and_says_what_for():
    PB.note_extra_grant(7672.0, _grant(ok=True, wait="victims-moved", covered=7672.0))
    assert PB.extra_granted(PB.extra_grant_gen() - 1) is False                # the measured case: enough MiB, but only after a wait
    assert PB.extra_grant_info() == (7672.0, 7672.0) and PB.extra_grant_wait() == "victims-moved"
    PB.note_extra_grant(7672.0, _grant(ok=True, covered=7672.0))
    assert PB.extra_granted(PB.extra_grant_gen() - 1) is True and PB.extra_grant_wait() == ""
    PB.note_extra_grant(7672.0, _grant(ok=False, covered=4700.0))
    assert PB.extra_granted(PB.extra_grant_gen() - 1) is False and PB.extra_grant_wait() == ""


def test_446_the_refusal_names_the_time_the_asks_and_the_wait():
    txt = EX.lendopen_refusal(16.2, 9, (7672.0, 7672.0), "victims-moved")
    assert txt.startswith("5090 household did not cover the episode region within 16 s (9 ask(s); covered 7672 of 7672 MiB, the grant waits for: "
                          "victims-moved")
    assert "refused or smaller than the need" in EX.lendopen_refusal(20.0, 3, (4700.0, 7672.0), "")


def _run(monkeypatch, clock):
    monkeypatch.setattr(EX.time, "monotonic", lambda: clock[0])
    refused = []
    run = types.SimpleNamespace(own=None, host_open_due=("cfg", "lay", {}, 4), extra_gen=PB.extra_grant_gen(), uncovered=0, episode=4,
                                refuse=lambda why: refused.append(why), _open_host_region=lambda: refused.append("OPENED"))
    return run, refused


def test_446_an_uncovered_attempt_is_refused_after_the_bound(monkeypatch):
    clock = [100.0]
    run, refused = _run(monkeypatch, clock)
    assert EX.EpisodeRun._lendopen(run) is False and refused == [] and run.uncovered == 0      # no ask carried the region yet: nothing counts
    for k in range(8):                                                                       # an ask every 2 s, each one waits for its victims
        clock[0] += 2.0
        PB.note_extra_grant(7672.0, _grant(ok=True, wait="victims-moved", covered=7672.0))
        assert EX.EpisodeRun._lendopen(run) is False
        assert refused == [], k                                                              # 14 s since the first uncovered ask: it still stands
    clock[0] += 2.0
    PB.note_extra_grant(7672.0, _grant(ok=True, wait="victims-moved", covered=7672.0))
    assert EX.EpisodeRun._lendopen(run) is False
    assert len(refused) == 1 and refused[0].startswith("5090 household did not cover the episode region within 16 s (9 ask(s)")
    assert "the grant waits for: victims-moved" in refused[0]


def test_446_a_covered_ask_opens_the_region_and_the_switch_takes_the_bound_away(monkeypatch):
    clock = [100.0]
    run, refused = _run(monkeypatch, clock)
    PB.note_extra_grant(7672.0, _grant(ok=True, wait="victims-moved", covered=7672.0))
    assert EX.EpisodeRun._lendopen(run) is False and run.uncovered == 1
    clock[0] += 4.7                                                                          # "room_granted kind=copies span_ms=4733": the late grant
    PB.note_extra_grant(7672.0, _grant(ok=True, covered=7672.0))
    assert EX.EpisodeRun._lendopen(run) is False and refused == ["OPENED"]
    monkeypatch.setenv(EX.LENDOPEN_MAX_ENV, "0")                                             # no bound, as before
    run2, refused2 = _run(monkeypatch, clock)
    for _ in range(40):
        clock[0] += 10.0
        PB.note_extra_grant(7672.0, _grant(ok=True, wait="victims-moved", covered=7672.0))
        assert EX.EpisodeRun._lendopen(run2) is False
    assert refused2 == [] and run2.uncovered == 40
    assert EX.lendopen_max_s() == 0.0
    monkeypatch.setenv(EX.LENDOPEN_MAX_ENV, "lang")
    assert EX.lendopen_max_s() == 15.0
