# SPDX-License-Identifier: Apache-2.0
"""formhp-fillcycle-1112 (CPU only) INSTRUMENT, no behaviour change: how many experts the FILL brought up to the host and a GROW sent down again within 5 / 30 s (up -> down), and how many a grow's
victims the next fill brought up again (down -> up) -- the saw tooth of the host rows as a count, per grow (``cycle_up_dn=`` in the grow line) and per fill (``cycle_dn_up=``), with totals.
Boot hf7c: fills promoted 194087, grows demoted 151313 after READY, the same heat order on both sides -- the log names no expert identity, this counter does."""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_kv_elastic_1026 as base  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_SRC = os.path.join(os.path.dirname(ke.__file__), "formhp_kv_elastic.py")


def _ns(t=100.0):
    return types.SimpleNamespace(clock=lambda: t, counters={})


def test_up_then_down_inside_the_windows_counts_and_a_late_down_counts_only_in_the_long_window():
    ns = _ns(100.0)
    ke.HostKvElastic._cycle_up(ns, [(0, 1, 5), (0, 2, 6)])                         # the fill brought two experts up at t=100
    acc = [0, 0, 0]
    ke.HostKvElastic._cycle_down(ns, 0, 1, 103.0, acc)                              # a grow sent expert 1 down after 3 s
    ke.HostKvElastic._cycle_down(ns, 0, 2, 120.0, acc)                              # ... expert 2 after 20 s
    ke.HostKvElastic._cycle_down(ns, 0, 9, 121.0, acc)                              # an expert the fill never brought up: demoted, no cycle
    assert acc == [3, 1, 2]                                                         # [demoted, within 5 s, within 30 s]
    ke.HostKvElastic._cycle_down(ns, 0, 1, 130.0, acc)                              # the same expert again without a new fill: stamped once only
    assert acc == [4, 1, 2]


def test_down_then_up_is_counted_per_fill_and_the_text_is_read_once():
    ns = _ns(200.0)
    acc = [0, 0, 0]
    ke.HostKvElastic._cycle_down(ns, 1, 3, 200.0, acc)                              # a grow's victim at t=200
    ns2 = types.SimpleNamespace(clock=lambda: 210.0, counters=ns.counters, __dict__=ns.__dict__)
    ns.clock = lambda: 210.0
    ke.HostKvElastic._cycle_up(ns, [(1, 3, 7), (1, 4, 8)])                          # the next fill brings (1, 3) and (1, 4) up 10 s later
    assert ns._cyc_fill_last == (2, 0, 1)
    txt = ke.HostKvElastic._cycle_fill_text(ns)
    assert txt == " cycle_dn_up=0/5s,1/30s_of_2" and ke.HostKvElastic._cycle_fill_text(ns) == ""
    assert ns.counters["cycle_dn_up_30"] == 1 and ns.counters["cycle_promoted"] == 2


def test_a_real_grow_names_the_up_down_cycle_in_its_line():
    w = base._world()                                                               # host experts 0..5, heat [9,1,8,2,7,3,...]: a 6 -> 3 grow demotes 1, 3, 5 per layer
    now = float(w.ex.clock())
    w.ex.__dict__["_cyc_up"] = {(l, e): now - 2.0 for l in range(w.L) for e in (1, 3)}   # the fill brought these four up 2 s ago; (l, 5) was never brought up
    ch = w.ex.grow(7000)
    assert ch.demoted == 6 and "cycle_up_dn=4/5s,4/30s_of_6" in ch.note, ch.note
    assert "totals: up_dn 4/4 of 6 demoted" in ch.note
    assert w.ex.counters["cycle_demoted"] == 6 and w.ex.counters["cycle_up_dn_5"] == 4


def test_a_grow_without_any_fill_history_counts_demoted_only():
    w = base._world()
    ch = w.ex.grow(7000)
    assert "cycle_up_dn=0/5s,0/30s_of_6" in ch.note


def _mutant(old, new, name):
    s = open(_SRC).read()
    assert s.count(old) >= 1, f"the mutant's anchor is gone: {old[:70]!r}"
    m = types.ModuleType("flliper.srt._mut_" + name)
    m.__dict__["__file__"] = _SRC
    m.__package__ = "flliper.srt"
    sys.modules[m.__name__] = m
    exec(compile(s.replace(old, new, 1), f"<{name}>", "exec"), m.__dict__)  # noqa: S102 -- a mutant of OUR OWN module source, in a test
    return m


def _check(mod):
    ns = _ns(100.0)
    mod.HostKvElastic._cycle_up(ns, [(0, 1, 5)])
    acc = [0, 0, 0]
    mod.HostKvElastic._cycle_down(ns, 0, 1, 103.0, acc)
    assert acc == [1, 1, 1]
    ns.clock = lambda: 110.0
    mod.HostKvElastic._cycle_up(ns, [(0, 1, 5)])
    assert ns._cyc_fill_last == (1, 0, 1)


def test_the_checks_hold_on_the_real_module():
    _check(ke)


def test_mutant_the_up_stamp_is_lost_is_red():
    m = _mutant("                up[k] = now\n", "                pass\n", "m_noup")
    with pytest.raises(AssertionError):
        _check(m)


def test_mutant_the_short_window_counts_everything_is_red():
    m = _mutant("                acc[1] += int(now - t0 <= w5)", "                acc[1] += 1", "m_win")
    ns = _ns(100.0)
    m.HostKvElastic._cycle_up(ns, [(0, 1, 5)])
    acc = [0, 0, 0]
    m.HostKvElastic._cycle_down(ns, 0, 1, 190.0, acc)                               # 90 s later: the 5 s window must NOT count it
    assert acc[1] == 1 and acc[2] == 0                                              # the mutant counts it; the real module does not (below)
    ns2 = _ns(100.0)
    ke.HostKvElastic._cycle_up(ns2, [(0, 1, 5)])
    acc2 = [0, 0, 0]
    ke.HostKvElastic._cycle_down(ns2, 0, 1, 190.0, acc2)
    assert acc2 == [1, 0, 0]
