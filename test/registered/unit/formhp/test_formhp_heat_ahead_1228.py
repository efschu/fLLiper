# SPDX-License-Identifier: Apache-2.0
"""ds41-1228 FORMHP-HEAT-AHEAD: behind a window of a short prompt pass the 5090 sends for the experts of host RAM the next layer will most likely ask for; none of them is ever in the way of one that is asked for.

Device (DeepSeek-V4.1, 1 082 rows): 7 of the 50 ms of a window nobody read the host's RAM. CPU only, one file, plain pytest.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_routed_ring_1228 as rt  # noqa: E402  (experts whose every byte counts, a stream over them, the stand-ins of the card)
from test_v100_card_book_1225 import card  # noqa: E402,F401  (a card whose queues run as far apart as its events allow, and a book of its memory)
from test_v100_cold_views_1225 import cold  # noqa: E402,F401
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.srt.layers.moe import formhp_heat_ahead as HA  # noqa: E402
from flliper.srt.layers.moe import formhp_pfhyb as HY  # noqa: E402
from flliper.srt.layers.moe import formhp_pflevel as LV  # noqa: E402
from flliper.srt.layers.moe import formhp_routed_ring as RR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_env = rt._env                                                                  # (nothing measured before, the wave of a window is the stream's own)
E, LAYERS = rt.E, rt.LAYERS


@pytest.fixture(autouse=True)
def _on(_env, monkeypatch):
    monkeypatch.delenv(HA.ENV, raising=False)


def _all(cs, n=99):
    cs.routed.ahead.fit = cs.routed.ahead.used = float(n)                       # as many as a group holds


# ---------------------------------------------------------------------------------------------------------------------
# the sums
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("twice", [False, True])
@pytest.mark.parametrize("begun", [True, False])
@pytest.mark.parametrize("wave", [1, 3, 4, 32])
def test_every_window_is_exact_whatever_went_ahead(wave, begun, twice, monkeypatch):
    """What went ahead: all of it asked for, some of it, none; a window computes the lookups it was given and no others. ``twice``: into two groups, as in a pass of many rows."""
    monkeypatch.setattr(HA, "TWICE_FROM", 1 if twice else 1025)
    cs, n, front, most = rt._stream(wave), 0, 0, wave * (1 + twice)
    for turn in range(3):
        for l in range(LAYERS):
            n += 1
            h, slots, w, rows = rt._window(n, cold=1 + (3 * n) % E)
            theirs = rows[::3] if len(rows) > 2 and n % 2 else []               # another side computes these; the call sees their lookups all the same
            mine = [r for r in rows if r not in theirs]
            here = cs.ca_rows_here(l)
            if begun:
                cs.routed.begin(l, mine, 12)
                cs.routed.more()
            got = cs(l, h, slots, w, rows=mine)
            only = torch.where(torch.isin(slots, torch.tensor(mine, dtype=slots.dtype)), slots, torch.full_like(slots, -1))
            rt._same(got, rt._exact(cs, l, h, only, w))
            front += len(set(here) & set(mine))
            if l + 1 < LAYERS:
                _all(cs)
                nxt = rt._window(n + 1, cold=1 + (3 * (n + 1)) % E)[3]
                want = {0: nxt, 1: nxt[:2] + [r for r in range(E) if r not in nxt], 2: [r for r in range(E) if r not in nxt] or nxt}[n % 3]
                assert cs.routed.send_ahead(l + 1, want) == min(len(want), most)
                assert cs.ca_rows_here(l + 1) == want[:most] and cs.ca_rows_here(l) == []
        cs.end_round()
        assert cs.ca_rows_here(1) == [] and not cs.routed.bufs
    c = cs.routed.ahead.count
    assert c["used"] == front > 0 and c["windows"] == 3 * (LAYERS - 1) and c["sent"] >= c["used"] and c["late"] == 0


def test_nothing_is_loaded_twice():
    cs, copied = rt._stream(3), []
    real = cs._copy_wave
    cs._copy_wave = lambda experts, wave, *a, **k: copied.extend(wave) or real(experts, wave, *a, **k)
    h, slots, w, rows = rt._window(3, cold=8)
    cs.routed.begin(0, rows, 12)
    cs(0, h, slots, w, rows=rows)
    del copied[:]
    _all(cs)
    cs.routed.send_ahead(1, rows[2:5])
    cs.routed.begin(1, rows, 12)
    rt._same(cs(1, h, slots, w, rows=rows), rt._exact(cs, 1, h, slots, w))
    assert sorted(copied) == rows and copied[:3] == rows[2:5]


@pytest.mark.parametrize("what", ["version", "scales", "bytes"])
def test_an_expert_that_changed_its_place_since_is_loaded_anew(what):
    """An exchange between the two windows: the bytes on the card may be another expert's."""
    cs = rt._stream(4)
    ver = [5]
    cs.ca_tier_version = lambda: ver[0]
    h, slots, w, rows = rt._window(2, cold=6)
    cs(0, h, slots, w, rows=rows)
    _all(cs)
    cs.routed.send_ahead(1, rows[:4])
    assert cs.ca_rows_here(1) == rows[:4]
    new = rt._expert(4711)
    e = cs.arenas[1][rows[0]]
    if what != "scales":
        e.gu.copy_(new.gu), e.down.copy_(new.down)
        ver[0] += 1
    else:
        e.sg = e.su = 2.5
    assert cs.ca_rows_here(1) == []
    cs.routed.begin(1, rows, 12)
    rt._same(cs(1, h, slots, w, rows=rows), rt._exact(cs, 1, h, slots, w))
    assert cs.routed.ahead.count["used"] == 0 and cs.routed.ahead.count["sent"] == 4


@pytest.mark.parametrize("ahead,then", [(None, None), ("raises", "raises"), (5, "raises"), (5, None), ("raises", 5)])
def test_without_a_version_nobodys_bytes_are_taken_for_an_experts(ahead, then, caplog):
    """Two experts have changed places and have the same scales, as all EXL3 experts do: the version of the table alone tells. Where it cannot be read, then or now, nothing that went ahead is used, and the log says so once.
    RED before: "unreadable" was a version like any other, equal to itself, and the other expert was computed without a word."""
    def says(what):
        return None if what is None else (lambda: 1 // 0) if what == "raises" else (lambda: what)

    cs = rt._stream(4)
    h, slots, w, rows = rt._window(2, cold=6)
    cs(0, h, slots, w, rows=rows)
    _all(cs)
    cs.ca_tier_version = says(ahead)
    with caplog.at_level("WARNING"):
        went = cs.routed.send_ahead(1, rows[:4])
        assert went == (4 if ahead == 5 else 0)
        cs.ca_tier_version = says(then)
        a, b = cs.arenas[1][rows[0]], cs.arenas[1][rows[1]]
        old = a.gu.clone(), a.down.clone()
        a.gu.copy_(b.gu), a.down.copy_(b.down), b.gu.copy_(old[0]), b.down.copy_(old[1])
        b.sg, b.su, b.sd = a.sg, a.su, a.sd
        assert cs.ca_rows_here(1) == []
        cs.routed.begin(1, rows, 12)
        rt._same(cs(1, h, slots, w, rows=rows), rt._exact(cs, 1, h, slots, w))
    assert cs.routed.ahead.count["used"] == 0 and sum("version of the expert table cannot be read" in r.getMessage() for r in caplog.records) == 1


# ---------------------------------------------------------------------------------------------------------------------
# never in the way
# ---------------------------------------------------------------------------------------------------------------------
def test_a_copy_that_is_needed_takes_the_group_and_never_waits(monkeypatch):
    cs, log = rt._card(monkeypatch)
    done = [True]
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: done[0], raising=False)
    h, slots, w, rows = rt._window(3, cold=10)
    cs.routed.begin(0, rows, 12)
    cs(0, h, slots, w, rows=rows)
    assert len(cs.routed.bufs) == 3, "one group more than the window's own two"
    _all(cs)
    cs.routed.send_ahead(1, rows[:3])
    group = cs.routed._kept.waves[0].group
    cs(0, h, slots, w, rows=rows)                                               # experts of the SAME window that another side could not do, more than the other groups hold
    assert cs.ca_rows_here(1) == [], "their copies took the group"
    waits = [e for e in log if e[0] == "wait_event" and e[1] == "copy"]
    assert waits and all(any(e2[0] == "record" and e2[1] == e[2] and e2[2] == "cur" for e2 in log) for e in waits), "a copy waits for a call that read its group, for nothing else"
    before = len(log)
    cs.routed.send_ahead(1, rows[:3])
    assert ("wait_stream", "copy", "cur") not in log[before:] and group in (0, 1, 2)
    cs.routed.begin(1, rows, 12)
    cs.routed.more()
    win = cs.routed._win
    assert sorted(win.sent) == [0, 1, 2] and len({g for g, _ev in win.sent.values()}) == 3, "the one that went ahead and the window's first two waves, three groups"
    rt._same(cs(1, h, slots, w, rows=rows), rt._exact(cs, 1, h, slots, w))


@pytest.mark.parametrize("what", ["asked for", "half", "nobody's"])
def test_what_goes_ahead_is_there_when_it_is_read_and_overwrites_nothing_that_is(cold, card, monkeypatch, what):  # noqa: F811
    monkeypatch.setattr(CS._pfl, "wave_slots", lambda wave: 2)

    def routed(*a, **k):
        cs = cold.make(*a, **k)
        cs.stream_all_min, cs.ca_tier_version = 1 << 30, lambda: 0
        return cs

    def between(cs, i):
        if i + 1 < len(calls):
            (l, h, _s, _w), k = calls[i + 1]
            _all(cs)
            rows, others = k["rows"], [r for r in range(10) if r not in k["rows"]] or [0]
            these = {"asked for": rows[-2:], "half": [rows[1], others[0]], "nobody's": others[:2]}[what]
            if l:                                                               # (behind a pass's last layer nothing goes ahead)
                assert cs.routed.send_ahead(l, these) == len(these)
                used.append(len(set(these) & set(rows)))
            cs.routed.begin(l, rows, int(h.shape[0]))
            cs.routed.more()

    calls, used = rt.book_calls(cold), []
    cs, got = card.run(calls, make=routed, between=between)
    plain = routed()
    for g, (a, k) in zip(got, calls):                                           # (the same summands in another order)
        ref = plain(*a, **k)
        torch.testing.assert_close(g, ref, rtol=1e-4, atol=1e-5 * float(ref.abs().max()))
    assert card.book.wrong == [] and cs.routed.ahead.count["used"] == sum(used) and (0 in used) == (what == "nobody's")
    assert sum(b.gone for b in card.book.blocks) == len(card.book.blocks) == 2 * 3 * 2


@pytest.mark.parametrize("what", ["both", "the first", "the second", "one of each", "nobody's"])
def test_two_waves_that_went_ahead_are_read_before_anything_is_written_over_them(cold, card, monkeypatch, what):  # noqa: F811
    """MUTANT (the turn of the groups goes on behind the second wave when nobody asks for that one): the window's next copy lands on the first, which has not been computed yet."""
    monkeypatch.setattr(CS._pfl, "wave_slots", lambda wave: 2)
    monkeypatch.setattr(HA, "TWICE_FROM", 1)

    def routed(*a, **k):
        cs = cold.make(*a, **k)
        cs.stream_all_min, cs.ca_tier_version = 1 << 30, lambda: 0
        return cs

    def between(cs, i):
        if i + 1 < len(calls):
            (l, h, _s, _w), k = calls[i + 1]
            _all(cs)
            rows, others = k["rows"], [r for r in range(10) if r not in k["rows"]]
            a, b = (rows + others)[:2], (others + rows)[:2]
            these = {"both": rows[:4], "the first": a + b, "the second": b + a, "one of each": [rows[0], b[0], rows[1], b[1]], "nobody's": others[:4]}[what]
            these = list(dict.fromkeys(these))
            if l:
                assert cs.routed.send_ahead(l, these) == len(these)
                used.append(len(set(these) & set(rows)))
            cs.routed.begin(l, rows, int(h.shape[0]))
            cs.routed.more()
            sent = cs.routed._win.sent
            assert len({g for g, _ev in sent.values()}) == len(sent), "no group has two waves under way"

    calls, used = rt.book_calls(cold), []
    cs, got = card.run(calls, make=routed, between=between)
    plain = routed()
    for g, (a, k) in zip(got, calls):
        ref = plain(*a, **k)
        torch.testing.assert_close(g, ref, rtol=1e-4, atol=1e-5 * float(ref.abs().max()))
    assert card.book.wrong == [] and cs.routed.ahead.count["used"] == sum(used)


def test_what_went_ahead_stands_until_it_is_read_though_the_last_window_loaded_more_behind_it(monkeypatch):
    """A call of the last window behind it has gone round all other groups: the next copy's turn is the one that went ahead. MUTANT (as it was): the next window's second wave is written over its first one, and the rows of
    both are computed with the second's bytes. (No window does that today: what goes ahead goes when the window has nothing left to load.)"""
    cs = rt._stream(3)
    h, slots, w, rows = rt._window(3, cold=9)
    cs(0, h, slots, w, rows=rows)
    n = len(cs.routed.bufs)
    _all(cs)
    cs.routed.send_ahead(1, rows[:3])
    cs(0, h, slots, w, rows=rows[: 3 * (n - 1)])                                # n - 1 waves behind it
    assert cs.ca_rows_here(1) == rows[:3]
    cs.routed.begin(1, rows, 12)
    cs.routed.more()
    sent = cs.routed._win.sent
    assert len({g for g, _ev in sent.values()}) == len(sent) == n
    rt._same(cs(1, h, slots, w, rows=rows), rt._exact(cs, 1, h, slots, w))


def test_as_many_as_are_through_in_time_and_are_asked_for():
    a = HA.Ahead()
    assert a.many(12) == HA.FIRST
    for _ in range(20):                                                         # all through, nearly all asked for: up to the group
        n = a.many(12)
        a.note(n, n - n // 6, True, 12)
    assert a.many(12) == 12 and a.many(5) == 5 and a.many(0) == 0
    seen = []
    for _ in range(40):                                                         # eight are through before the next split, never nine
        n = a.many(12)
        seen.append(n)
        a.note(n, n, n <= 8, 12)
    assert 6 <= min(seen[10:]) and max(seen[10:]) <= 9 and seen[10:].count(9) <= 12, seen
    left = []
    for _ in range(12):                                                         # another subject: nobody asks for what the heat names
        n = a.many(12)
        left.append(n)
        a.note(n, 0, True, 12)
    assert left[0] >= 6 and left[2] <= 7 and left[3] <= 3 and left[4:] == [1] * 8, left
    for _ in range(12):                                                         # .. and the one that goes on asking brings the others back
        n = a.many(12)
        a.note(n, n, True, 12)
    assert a.many(12) >= 8
    a.take()
    a.note(5, 3, False, 12), a.note(0, 0, True, 12), a.note(4, 4, True, 12)
    assert a.take().startswith("ahead=sent:9,used:7,late:1/2,") and a.take() == ""


def test_late_is_what_was_not_all_there_when_the_split_was_known(monkeypatch):
    cs, _log = rt._card(monkeypatch)
    done = [False]
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: done[0], raising=False)
    h, slots, w, rows = rt._window(3, cold=9)
    for l in range(3):
        cs.routed.begin(l, rows, 12)
        cs(l, h, slots, w, rows=rows)
        cs.routed.send_ahead(l + 1, rows)
        done[0] = l == 1
    cs.routed.begin(3, rows, 12)
    c = cs.routed.ahead.count
    assert (c["late"], c["windows"]) == (2, 3) and c["used"] == c["sent"] > 0


# ---------------------------------------------------------------------------------------------------------------------
# which
# ---------------------------------------------------------------------------------------------------------------------
def _hyb(heat, rows, k=6):
    hyb = HY.HybridColdSet(heat_fn=lambda: heat, rows_fn=lambda: rows, cpu_costs_fn=lambda: (300.0, 100.0, 1.0), expert_bytes=1 << 20, top_k=k, emit=lambda s: None)
    hyb.freeze(500)
    return hyb


def test_the_hottest_of_host_ram_and_none_a_card_holds_or_nobody_registered():
    heat = np.zeros((2, 8))
    heat[1] = [50, 40, 30, 20, 10, 5, 0, 1]
    rows = np.array([[-1] * 8, [-1, 3, 6, 0, 1, 2, 4, 5]], dtype=np.int32)      # expert 0 lies on a card
    hyb = _hyb(heat, rows)
    assert hyb.likely(1, 500, 8) == [3, 6, 0, 1, 2, 5]                          # by heat; the one nobody ever asked for (row 4) is not named
    assert hyb.likely(1, 500, 2) == [3, 6] and hyb.likely(1, 500, 8, below=5) == [3, 0, 1, 2]
    assert hyb.likely(1, 1, 8) == [3, 6]                                        # one row, six lookups: 1.5 and 1.2 times, the next 0.8
    assert hyb.likely(0, 500, 8) == [] and hyb.likely(5, 500, 8) == [] and hyb.likely(1, 500, 0) == []
    hyb._obs[1] = (2048, np.array([0.0, 0.0, 0.0, 900.0, 0.0, 0.0, 0.0, 0.0]))  # what this prompt has shown of the layer says more
    assert hyb.likely(1, 500, 3)[0] == 0
    assert _hyb(None, rows).likely(1, 500, 8) == []


def test_the_heat_speaks_before_the_first_wide_pass_was_measured(monkeypatch):
    monkeypatch.setattr(HY, "wait_measured_enabled", lambda: True)
    rows = np.array([[0, 1, 2]], dtype=np.int32)
    hyb = _hyb(np.array([[1.0, 3.0, 2.0]]), rows)
    assert hyb._share is None and hyb.likely(0, 500, 2) == [1, 2]


# ---------------------------------------------------------------------------------------------------------------------
# the whole window, the price, the switch
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("on", ["1", "0"])
def test_a_pass_with_its_partner_cards_is_exact_and_sends_when_every_side_is_done(monkeypatch, on):
    import test_formhp_pflevel_1225 as lv
    import test_formhp_worker_forward_wp11 as wp11

    monkeypatch.setenv(HA.ENV, on)
    rig = wp11.Rig()
    try:
        stream, calls, _lines = lv._wire(rig, cpu_us=1.0)                       # (the CPU takes its part, too)
        pc, order = rig.host.peer_cold, []
        pc.no_cold_cards = frozenset(range(1, pc.n_cards))                      # (few experts a window: the rig's one card that has any is this one)
        ring = RR.RoutedRing(types.SimpleNamespace(arenas=stream.arenas))
        kept = {}
        ring.size = 2
        ring.begin = lambda layer, rows, T: order.append(("begin", layer))
        ring.more = lambda: None
        ring.here = lambda layer: kept.get(layer, [])
        ring.send_ahead = lambda layer, rows: order.append(("ahead", layer, list(rows))) or kept.update({layer: list(rows)})
        ring.end_round = lambda round_no: order.append(("over",))
        stream.routed, stream.ca_rows_here = ring, ring.here
        pc.hyb = types.SimpleNamespace(likely=lambda layer, T, most, below: list(range(most)) if HA.on() else [], freeze=lambda *a, **k: None, end_round=lambda *a: None, select=lambda layer, rows, T: (list(rows), [], 0.0))
        for rows in (12, 30):
            del order[:]
            kept.clear()
            rig.forward(rows)                                                   # held against the dense reference, exactly
            ahead = [x for x in order if x[0] == "ahead"]
            assert [x[1] for x in ahead] == (list(range(1, len(stream.arenas))) if on == "1" else []) and all(x[2] == [0, 1] for x in ahead)
            assert all(order.index(("ahead", l, [0, 1])) < order.index(("begin", l)) for l in range(1, len(stream.arenas)) if ("begin", l) in order and on == "1")
    finally:
        rig.close()


def test_the_pass_is_priced_with_the_group_more(monkeypatch):
    from flliper.srt import formhp_plan as P

    cs = rt._stream(32)
    e0 = cs.arenas[0][0]
    per = int(e0.gu.numel() + e0.down.numel())
    monkeypatch.setattr(P, "expert_layer_bytes", lambda: per)
    monkeypatch.setattr(cf, "ring_bytes_geometry", lambda rows: 1000 * per)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "routed")
    CS.ROUTED_MEASURED[CS._bucket(200)] = [CS.ROUTED_MIN_CALLS, [6], 6]
    got = {}
    for on in ("1", "0"):
        monkeypatch.setenv(HA.ENV, on)
        cs.routed.begin(0, [0, 1, 2], 200)
        got[on] = (cf.ring_parts(200)[0] // per, cs.held_bytes() // per, RR.state())
        cs.end_round()
    assert got == {"1": (16, 16, (True, 2)), "0": (8, 8, (True, 0))}
    monkeypatch.setenv(HA.ENV, "1")
    monkeypatch.setenv(RR.ENV, "0")
    assert RR.state() == (False, 0) and cf.ring_parts(200)[0] == 8 * per        # without the ring nothing goes ahead: nothing is booked for it


def test_a_pass_of_many_rows_is_priced_with_two_groups_more_and_has_them(monkeypatch):
    """MUTANT (booked as before): a group of experts nobody has booked. The rows of a part of a pass are fewer than the pass's, so the price is never short."""
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt import formhp_plan as P

    assert HA.TWICE_ENV in sw.NAMES and [HA.groups(t) for t in (64, 1024, 1025, 4096)] == [1, 1, 2, 2] and HA.TWICE_FROM - 1 in cf.TOOK_EDGES
    cs = rt._stream(32)
    e0 = cs.arenas[0][0]
    per = int(e0.gu.numel() + e0.down.numel())
    monkeypatch.setattr(P, "expert_layer_bytes", lambda: per)
    monkeypatch.setattr(cf, "ring_bytes_geometry", lambda rows: 1000 * per)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "routed")
    CS.ROUTED_MEASURED[CS._bucket(1500)] = [CS.ROUTED_MIN_CALLS, [6], 6]
    got, signs = {}, set()
    for twice in ("1", "0"):
        monkeypatch.setenv(HA.TWICE_ENV, twice)
        cs.routed.begin(0, [0, 1, 2], 1500)
        got[twice] = (cf.ring_parts(1500)[0] // per, cs.held_bytes() // per, cs.routed.most_ahead(), cs.routed.second)
        signs.add(cf._ring_sig())
        cs.end_round()
    assert got == {"1": (24, 24, 16, 8), "0": (16, 16, 8, 0)} and len(signs) == 2                 # (a price that is remembered is asked for again when the switch turns)
    monkeypatch.setenv(HA.ENV, "0")
    assert HA.groups(4096) == 0 == RR.front(4096)


def test_a_model_that_sends_nothing_ahead_has_no_group_for_it(monkeypatch):
    """With the switches Qwen3.8-Flash-Next starts with: its windows do not end together (FORMHP-PFLEVEL off), nobody asks for the next one's experts. RED before: a group more, booked and allocated, up to 32 experts."""
    from flliper.srt import formhp_model_switches as MS
    from flliper.srt import formhp_plan as P
    from flliper.srt.layers.moe import formhp_pflevel as PL

    cs = rt._stream(32)
    e0 = cs.arenas[0][0]
    per = int(e0.gu.numel() + e0.down.numel())
    monkeypatch.setattr(P, "expert_layer_bytes", lambda: per)
    monkeypatch.setattr(cf, "ring_bytes_geometry", lambda rows: 1000 * per)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "routed")
    CS.ROUTED_MEASURED[CS._bucket(200)] = [CS.ROUTED_MIN_CALLS, [6], 6]
    got = {}
    for name, switches in (("qwen", MS.DEFAULTS[MS.QWEN]), ("a model with it", {})):
        for k in (PL.ENV, HA.ENV, RR.ENV):
            monkeypatch.delenv(k, raising=False)
            if k in switches:
                monkeypatch.setenv(k, switches[k])
        cs.routed.begin(0, [0, 1, 2], 200)
        got[name] = (RR.state(), cf.ring_parts(200)[0] // per, cs.held_bytes() // per, cs.routed.send_ahead(1, [3, 4]) > 0)
        got[name + ", remembered by"] = cf._ring_sig()
        cs.end_round()
    assert got["qwen"] == ((True, 0), 8, 8, False) and got["a model with it"] == ((True, 2), 16, 16, True)             # (what is booked is what is allocated, both times)
    assert got["qwen, remembered by"] != got["a model with it, remembered by"]                                           # (a price that is remembered is asked for again when the switch turns)


def test_switched_off_nothing_goes_ahead(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as sw

    assert HA.ENV in sw.NAMES and HA.on()
    cs = rt._stream(3)
    h, slots, w, rows = rt._window(1, cold=5)
    cs.routed.begin(0, rows, 12)
    cs(0, h, slots, w, rows=rows)
    monkeypatch.setenv(HA.ENV, "0")                                             # in the middle of a pass, too
    assert cs.routed.send_ahead(1, rows) == 0 and cs.ca_rows_here(1) == []
    rt._same(cs(1, h, slots, w, rows=rows), rt._exact(cs, 1, h, slots, w))
