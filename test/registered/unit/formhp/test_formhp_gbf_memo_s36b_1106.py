# SPDX-License-Identifier: Apache-2.0
"""§36b: a give-back that does not fit is remembered -- the round tick's next ask with the same inputs and a budget no larger gets ``held``
without walking every level's plan again (230do py-spy: round_tick -> handback_tick -> room -> give_back_fit -> mapped -> _plan_bytes;
ROUNDGAP rt_handback p50 0.245 / max 27 ms per tick)."""

import pytest

from flliper.srt import formhp_kv_elastic as ke

MIB = 1 << 20
LEVEL = int(48 * 2.6367 * MIB)


class _Arena:
    slots_boot = 175
    rows_on = 175

    def __init__(self):
        self.calls = 0
        self.level = LEVEL

    def mapped(self, k):
        self.calls += 1
        return int(k) * self.level

    def freed(self, k):
        return (self.slots_boot - int(k)) * self.level


class _Kv:
    def __init__(self, need):
        self._need = need

    def need(self, tokens, boot):
        return self._need


def _ex(kv_need_mib=900, transient_mib=1500):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.arena, ex.kv, ex.gdn = _Arena(), _Kv(kv_need_mib * MIB), None
    ex.tokens, ex.boot_tokens, ex._k_cache = 131072, 59776, {}
    ex.transient = transient_mib * MIB
    ex.k = ke.slots_for_stage(kv_need_mib * MIB + transient_mib * MIB, ex.arena.freed, ex.arena.slots_boot)
    ex.counters = {}
    return ex


def _fresh(ex):
    """The same question to an elastic without the memo (the old function)."""
    ex.__dict__.pop("_gbf_memo", None)


def test_a_refused_give_back_is_answered_from_the_memo_for_a_budget_no_larger():
    ex = _ex()
    assert ex.give_back_fit(0, 100 * MIB) == ex.transient       # one level costs ~127 MiB: nothing fits
    walked = ex.arena.calls
    assert ex.give_back_fit(0, 100 * MIB) == ex.transient and ex.give_back_fit(0, 50 * MIB) == ex.transient
    assert ex.arena.calls == walked and ex.gbf_memo_hits == 2   # no walk for the same or a smaller budget
    assert ex.give_back_fit(0, 10_000 * MIB) < ex.transient       # a larger budget asks afresh -- and fits
    assert ex.arena.calls > walked


def test_any_input_change_asks_afresh_and_the_answers_equal_the_unmemoised_function():
    ex = _ex()
    budgets = [100, 90, 300, 120, 120, 10_000, 60]
    for b in budgets:
        got = ex.give_back_fit(0, b * MIB)
        _fresh(ex)
        assert got == ex.give_back_fit(0, b * MIB), b               # bit-identical to the walk
    ex.give_back_fit(0, 100 * MIB)
    walked = ex.arena.calls
    ex.arena.plan_gen = 1                                          # a floor / ladder change
    ex.give_back_fit(0, 100 * MIB)
    assert ex.arena.calls > walked
    walked = ex.arena.calls
    ex.k += 1                                                      # the host's level moved
    ex.give_back_fit(0, 100 * MIB)
    assert ex.arena.calls > walked
    walked = ex.arena.calls
    ex.kv._need += MIB                                             # the KV need moved
    ex.give_back_fit(0, 100 * MIB)
    assert ex.arena.calls > walked
    walked = ex.arena.calls
    ex.give_back_fit(5 * MIB, 100 * MIB)                           # another want
    assert ex.arena.calls > walked


def test_a_success_never_stays_in_the_memo():
    ex = _ex()
    assert ex.give_back_fit(0, 10_000 * MIB) < ex.transient
    assert ex.__dict__.get("_gbf_memo") is None


def test_the_arena_bumps_its_plan_generation_on_a_floor_and_a_ladder_change():
    import inspect

    assert "self.plan_gen = int(getattr(self, \"plan_gen\", 0)) + 1" in inspect.getsource(ke.ArenaRows._floors_changed)
    assert inspect.getsource(ke.ArenaRows.set_ladder).count("self.plan_gen = int(getattr(self, \"plan_gen\", 0)) + 1") == 1
