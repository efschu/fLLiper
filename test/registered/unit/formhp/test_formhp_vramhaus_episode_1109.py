# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 EPISODE: the chunk room stands across the prefill episode; the victims' wait follows the running relocation.

Evidence: boot 230v7x2 (image rev e8c8224e6, ``boot_weg2_dkrnfnvfp4bbar1sw311090608_e8c8224e66_1109_060911.D.log``), card 0 = RTX 5090:
  * every pass_end gave the room back -- "zurück 3429 MiB grund=kein zugelassener nächster Pass (Gate/Sitz nehmen keinen wartenden Prefill)" with
    "#queue-req: 3, #pending-token: 301318", then with #queue-req 1;
  * the victims came home: "job=235 room=back moves=752 ... dauer=1346 ms", "job=236 room=back moves=490 ... dauer=1202 ms";
  * the next pass_start lent again, the grow was refused "KV-AHEAD: 301 / 633 / 483 room victim(s) are moving to free partner places", job 237
    "room=out moves=298 ... dauer=9627 ms";
  * "gemessene Obergrenze 5796 ms überschritten (5819 ms seit der ersten Ablehnung)" -> "Prefill batch, #new-token: 64 ... input
    throughput (token/s): 3.51".
Order: (1) while a prefill waits the room is not given back at pass_end, a decode round does not end the episode; (2) the return comes at the episode's
end (or the decode break); (3) no 64-row pass while the relocation runs -- the prefill waits for it. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VRAMHAUS_ON = True
MIB = 1 << 20
REFUSED_483 = ("KV-AHEAD: 483 room victim(s) are moving to free partner places over the lane (job due); the grow waits for their commit "
               "(FLLIPER_FORMHP_LEND_NOCPU)")


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _haus(room=3429.0, relend=True):
    clk = _Clock()
    s = vh._LineSink()
    s.keep_lines = 400
    h = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=clk, sink=s)
    h.measure(free_mib=751.0, owners={vh.ROOM: room, vh.EXPERTS: 20000.0}, slot_mib=857.0, room_ceiling_mib=12040.0, partner_free_places=2000)
    if relend:
        _relend(h)
    return h, clk


def _relend(h):
    """review §9 E2: the episode holds only once a return + re-lend was measured (230v7x2 jobs 235 back / 237 out)."""
    h.note_relocation(job_id=235, room="back", to_v100=0, to_peer=0, to_cpu=0, moves=752, job_ms=1346.0, rounds=37)
    h.note_relocation(job_id=237, room="out", to_v100=298, to_peer=0, to_cpu=0, moves=298, job_ms=9627.0, rounds=230)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "0")   # formhp-7xb5-1109 F5: this file pins the EPISODE-DECODE rules (the room stands / trims beside a decode batch); the F5 rule is test_formhp_vramhaus_f5_1109.py
    vh.reset_for_tests()
    hooks._HAUS_EV.update(n=0, force=False)
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    yield
    vh.reset_for_tests()
    hooks.HAUS_HOLD["active"] = False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the household: the room stands across the episode
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_repro_230v7x2_the_one_event_rule_gives_the_room_back_at_every_pass_end():
    h, clk = _haus()
    r = h.pass_end(False, event=6517, why="Gate/Sitz nehmen keinen wartenden Prefill", room_mib=3429.0)
    assert not r.stand and r.give_mib == 3429.0


def test_an_open_episode_keeps_the_room_across_pass_ends_decode_rounds_and_ticks():
    h, clk = _haus()
    r = h.pass_end(False, event=6517, why="Gate/Sitz nehmen keinen wartenden Prefill", room_mib=3429.0, episode_open=True)
    assert r.stand and r.give_mib == 0.0 and h.standing()
    n_lines = len(h.sink.lines)
    for ev in range(6518, 6530):              # decode rounds / ticks without a pass, a decode batch at the gate
        clk.t += 0.5
        assert h.pass_end(False, event=ev, why="eine Decode-Runde lief in der Kette", room_mib=3429.0, episode_open=True).stand
        assert h.decode_break(room_mib=3429.0, episode_open=True).stand
    assert h.standing() and h.snapshot.owners[vh.ROOM] == 3429.0
    assert len(h.sink.lines) == n_lines, "an episode tick writes no line (every round tick asks)"
    assert h.counters.get("episode_decode_beside", 0) == 12 and not h.counters.get("decode_break")


def test_the_episode_end_gives_everything_back():
    h, clk = _haus()
    h.pass_end(False, event=1, room_mib=3429.0, episode_open=True)
    r = h.pass_end(False, event=2, why="kein Prefill wartet", room_mib=3429.0, episode_open=False)
    assert not r.stand and r.give_mib == 3429.0 and not h.standing()


def test_the_next_pass_consumes_the_standing_room():
    h, clk = _haus()
    h.pass_end(False, event=1, room_mib=3429.0, episode_open=True)
    h.note_pass()
    assert not h.standing() and h.counters.get("stand_consumed") == 1


def test_no_pass_for_longer_than_the_measured_return_and_relend_gives_it_back():
    h, clk = _haus(relend=False)
    h.note_relocation(job_id=235, room="back", to_v100=0, to_peer=0, to_cpu=0, moves=752, job_ms=1346.0, rounds=37)
    h.note_relocation(job_id=237, room="out", to_v100=298, to_peer=0, to_cpu=0, moves=298, job_ms=9627.0, rounds=230)
    assert h.relend_ms() == pytest.approx(1346.0 + 9627.0)
    h.pass_end(False, event=1, room_mib=3429.0, episode_open=True)
    clk.t += 10.0
    assert h.pass_end(False, event=2, room_mib=3429.0, episode_open=True).stand
    clk.t += 1.5                                # 11.5 s without a pass > 10.97 s return + re-lend
    r = h.pass_end(False, event=3, room_mib=3429.0, episode_open=True)
    assert not r.stand and r.give_mib == 3429.0 and h.counters.get("episode_relend_bound") == 1
    assert "Rückgabe + Neu-Leihe" in r.reason


def test_review_e2_unmeasured_relend_is_the_one_event_rule_never_an_unbounded_hold():
    """§9 E2 (was: test_unmeasured_relend_holds_until_the_episode_ends): without a measured return + re-lend the episode had no bound -- a queue that never
    empties (every seat taken under load) held the room beside cold decode rounds for minutes. Until measured: the stand lasts one event."""
    h, clk = _haus(relend=False)
    assert h.relend_ms() is None
    assert h.pass_end(False, event=1, room_mib=3429.0, episode_open=True).stand
    clk.t += 0.05
    r = h.pass_end(False, event=2, room_mib=3429.0, episode_open=True)
    assert not r.stand and r.give_mib == 3429.0 and "noch nicht gemessen" in r.reason


def test_a_return_already_running_is_not_restood_by_the_episode():
    h, clk = _haus()
    h.pass_end(False, event=1, room_mib=3429.0)            # given back (no episode)
    r = h.pass_end(False, event=2, room_mib=1714.0, episode_open=True)
    assert not r.stand, "the running return goes on (review B2: a return is never re-stood)"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. the victims' wait follows the running relocation
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _victims_haus():
    h, clk = _haus(room=0.0)
    h.measure(move_ms_per_slot=9627.0 / 298.0)            # job 237: 32.3 ms per move
    h.wait_spans["victims"] = [5796.0] * 4                 # the p90 of the boot's spans
    return h, clk


def test_repro_230v7x2_without_the_victim_count_the_p90_bound_ends_in_a_64_row_pass():
    h, clk = _victims_haus()
    assert h.room_refused("victims", True, rest_rows=5192)[0]
    for _ in range(6):
        clk.t += 1.0
        wait, _b, why = h.room_refused("victims", True, rest_rows=5192)
    assert not wait and "5796 ms überschritten" in why


def test_the_running_relocation_bounds_the_wait_while_it_progresses():
    h, clk = _victims_haus()
    wait, bound, why = h.room_refused("victims", True, rest_rows=5192, victims=483)
    assert wait and bound == pytest.approx(483 * 9627.0 / 298.0) and "laufende Verlagerung" in why
    n = 483
    for _ in range(9):                                     # 9 s, the job moves ~31 victims per second
        clk.t += 1.0
        n -= 31
        wait, bound, why = h.room_refused("victims", True, rest_rows=5192, victims=n)
        assert wait, (clk.t, bound, why)                   # past the 5796 ms p90: still waiting
    assert bound > 9000.0


def test_a_stalled_relocation_ends_the_wait_at_its_bound():
    h, clk = _victims_haus()
    h.room_refused("victims", True, rest_rows=5192, victims=483)
    clk.t += 1.0
    h.room_refused("victims", True, rest_rows=5192, victims=301)       # progress, faster than measured: the first estimate stands (never shrinks)
    b = max(483 * 9627.0 / 298.0, 1000.0 + 301 * 9627.0 / 298.0)
    while (clk.t - 1000.0) * 1e3 < b - 1.0:
        clk.t += 1.0
        h.room_refused("victims", True, rest_rows=5192, victims=301)   # no progress: no extension
    clk.t += 1.0
    wait, _b, why = h.room_refused("victims", True, rest_rows=5192, victims=301)
    assert not wait and "überschritten" in why


def test_hooks_read_the_victim_count_of_the_refusal(monkeypatch):
    assert int(hooks._VICTIMS_RE.search(REFUSED_483).group(1)) == 483
    h = vh.arm(0, 32607)
    h.measure(free_mib=751.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 20000.0}, slot_mib=857.0, move_ms_per_slot=9627.0 / 298.0)
    h.wait_spans["victims"] = [5796.0] * 4
    monkeypatch.setattr(hooks, "live_decode", lambda _s: True)
    s = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(haus_refusal=REFUSED_483, haus_refusal_rest=5192), chunked_req=None)
    assert hooks.haus_room_wait(s)
    ep = h._wait_ep
    assert (hooks.HAUS_HOLD["deadline"] - float(ep["t0"])) * 1e3 == pytest.approx(483 * 9627.0 / 298.0, rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. wiring: handback_tick and the gate
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _TickFit:
    cap = 16384

    def __init__(self):
        self.rooms = []

    def room(self, cap, rows, **kw):
        self.rooms.append((cap, rows, kw))


def _tick(monkeypatch, waiting=True, admitted=0):
    monkeypatch.setattr(hooks, "_side_pause", lambda *_a, **_k: False)
    monkeypatch.setattr(hooks, "_longrest_holds", lambda: False)
    monkeypatch.setattr(hooks, "_after_room", lambda *_a, **_k: None)
    monkeypatch.setattr(hooks, "_foreign_lazy_on", lambda: False)
    monkeypatch.setattr(hooks, "decode_waits", lambda _s: True)
    monkeypatch.setattr(hooks, "long_prefill_waiting", lambda self, gate=None, tick=False, min_rows=None: admitted)
    fit = _TickFit()
    s = types.SimpleNamespace(_formhp_chunk_fit=fit, waiting_queue=[object()] if waiting else [], chunked_req=None, last_batch=None,
                              _cxxrun=types.SimpleNamespace(rounds=100))
    ex = types.SimpleNamespace(lendack_drv=None, transient=3429 * MIB, _handback=None, _owed_tail=None, starts=[])
    ex.handback_start = lambda why: ex.starts.append(why)
    ex.handback_mark_end = lambda: None
    cf.note_prefill_chain_open(hooks._run_rounds(s))
    h = vh.arm(0, 32607)
    h.measure(owners={vh.ROOM: 3429.0}, free_mib=751.0)
    _relend(h)
    ex.counters = {}
    hooks._HAUS_EV.pop("kvb", None)
    return s, ex, fit, h


def test_tick_keeps_the_room_while_a_prefill_waits_the_gate_does_not_take_and_a_decode_round_ran(monkeypatch):
    s, ex, fit, h = _tick(monkeypatch, admitted=0)
    s._cxxrun.rounds = 101                                  # a decode round ran in the chain
    for n in (1, 2, 3):
        hooks._HAUS_EV["n"] = n
        did = hooks.handback_tick(s, ex)
        assert did.startswith("held: vramhaus: prefill episode open"), did
    assert fit.rooms == [] and ex.starts == [] and h.standing()


def test_tick_gives_back_when_the_episode_ends(monkeypatch):
    s, ex, fit, h = _tick(monkeypatch)
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    s.waiting_queue = []
    hooks._HAUS_EV["n"] = 2
    assert hooks.handback_tick(s, ex) == "give-back" and fit.rooms[-1][1] == 0 and ex.starts == ["prefill-done"]


def test_gate_launches_the_decode_beside_the_episode_room_and_never_waits(monkeypatch):
    s, ex, fit, h = _tick(monkeypatch)
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    steps = []
    ex._handback = {"gate_t0": None}                        # even with a return open the decode must not wait for a step
    ex.handback_gate = lambda room_step=None, **_k: steps.append(room_step())
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: True)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)
    did = hooks._handback_gate_body(s, object())
    assert str(did).startswith("held: vramhaus") and steps == [] and fit.rooms == [] and h.standing()
    assert not h.counters.get("decode_break")


def test_switch_off_is_the_one_event_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "0")
    s, ex, fit, h = _tick(monkeypatch, admitted=0)
    hooks._HAUS_EV["n"] = 1
    assert hooks.handback_tick(s, ex) == "give-back"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. 230v7w2: map-up / LAND ack before the kind's span is measured -- the prefill waits for the event, narrow only when that is longer
# ---------------------------------------------------------------------------------------------------------------------------------------------
NARROW_MS = 870.0   # 230v7w2: 64-row passes 250-873 ms (73-254 tok/s)


def _narrow_measured(h):
    for _ in range(vh.WAIT_MIN_SAMPLES):
        h.note_prefill_pass(64, NARROW_MS)


def test_repro_unmeasured_spans_ran_the_64_row_passes():
    h, clk = _haus(room=0.0)
    wait, _b, why = h.room_refused("mapup", True, rest_rows=190)
    assert not wait and "noch nicht gemessen" in why


def test_mapup_chain_waits_for_the_commit_with_the_narrow_passes_as_its_bound():
    """The room went back (queue 6, 528968 pending) "a map-up to 122 rows runs on the map thread" for a 192-row chunk (rest 190)."""
    h, clk = _haus(room=0.0)
    _narrow_measured(h)
    wait, bound, why = h.room_refused("mapup", True, rest_rows=190)
    assert wait and bound == pytest.approx(NARROW_MS * 3) and "schmale Pässe für den Rest" in why


def test_land_ack_chain_waits_for_the_ack_also_without_a_decode():
    """"LAND record 192 ... not acked" for a 2816-row chunk: 6 x 64-row passes until the ack after 3992 ms."""
    h, clk = _haus(room=0.0)
    _narrow_measured(h)
    wait, bound, why = h.room_refused("ack-land", False, rest_rows=2816)   # the V100 acks a LAND on its own: no decode needed
    # review A15: the unmeasured span's bound is the narrow passes for the rest, capped at the measured re-lend (the helpers measure one)
    rl = h.relend_ms()
    assert wait and bound == pytest.approx(min(NARROW_MS * 44, rl if rl is not None else NARROW_MS * 44))
    for _ in range(4):                                                       # the ack comes after 3992 ms: still waiting until then
        clk.t += 1.0
        assert h.room_refused("ack-land", False, rest_rows=2816)[0]


def test_measured_wait_longer_than_the_narrow_passes_runs_narrow():
    h, clk = _haus(room=0.0)
    _narrow_measured(h)
    h.wait_spans["mapup"] = [3000.0] * vh.WAIT_MIN_SAMPLES                  # the map-up lands in 3 s median, the 64-row rest takes 870 ms
    wait, _b, why = h.room_refused("mapup", True, rest_rows=64)
    assert not wait and "kein Warten" in why


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. the effect line keeps the episode's price apart from the held_after_end alarm
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_episode_stand_is_counted_as_the_episode_price_not_as_held_after_end():
    h, clk = _haus()
    h.pass_end(False, event=1, room_mib=3429.0, episode_open=True)
    clk.t += 10.0
    e = h.effect()
    assert e["episode_held_mib_s_per_min"] > 0 and e["held_after_end_mib_s_per_min"] == 0.0
    h.note_pass()                                                            # the next pass consumes the stand
    h.pass_end(True, event=5, room_mib=3429.0)                               # a plain one-event stand (no episode)
    clk.t += 1.0
    e2 = h.effect()
    assert e2["held_after_end_mib_s_per_min"] > 0 and e2["episode_held_mib_s_per_min"] == pytest.approx(e["episode_held_mib_s_per_min"] * 10 / 11)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-vramhaus-s1-1108 §9: the decode's KV outranks the episode's room
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_review_e1_a_kv_grow_blocked_by_the_room_ends_the_episode(monkeypatch):
    """§9 E1: KVELASTIC counts a KV stage / relief grow refused while the room is lent (kv_blocked_by_room); only the Pass-Hold read it (off in household
    mode). A room standing across the episode then outranked the decode's KV. The next tick after such a refusal gives the room back."""
    s, ex, fit, h = _tick(monkeypatch, admitted=0)
    s._cxxrun.rounds = 101
    hooks._HAUS_EV["n"] = 1
    assert hooks.handback_tick(s, ex).startswith("held: vramhaus: prefill episode open")
    hooks._HAUS_EV["n"] = 2
    assert hooks.handback_tick(s, ex).startswith("held: vramhaus")      # nothing blocked: still standing
    ex.counters["kv_blocked_by_room"] = 1                                # the decode's KV stage grow was refused (this tick's KVELASTIC ran first)
    hooks._HAUS_EV["n"] = 3
    assert hooks.handback_tick(s, ex) == "give-back" and fit.rooms and fit.rooms[-1][1] == 0
    assert h.counters.get("episode_kv_break") == 1 and not h.standing()


def test_review_e1_the_gate_also_breaks_the_episode_for_a_blocked_kv(monkeypatch):
    s, ex, fit, h = _tick(monkeypatch)
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    assert h.standing()
    ex.counters["kv_blocked_by_room"] = 2
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: False)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)
    assert hooks._handback_gate_body(s, object()) == "give-back" and not h.standing()


def test_review_v1_a_stalled_relocation_ends_at_its_own_bound_not_at_the_older_spans_p90():
    """§10 V1: the wait for a running relocation ends once the victim count stops falling -- at the relocation's own bound (elapsed at the last progress +
    the victims left x measured ms per move), never at a larger p90 of older spans."""
    h, clk = _victims_haus()
    h.wait_spans["victims"] = [60000.0] * 4                # older spans: 60 s (narrow passes ran beside them)
    ms = 9627.0 / 298.0
    assert h.room_refused("victims", True, rest_rows=276332, victims=483)[0]
    vb = 483 * ms                                          # ~15.6 s: the relocation's own expected end
    while (clk.t - 1000.0) * 1e3 < vb - 1.0:
        clk.t += 1.0
        h.room_refused("victims", True, rest_rows=276332, victims=483)   # stalled: the count does not fall
    clk.t += 1.0
    wait, bound, why = h.room_refused("victims", True, rest_rows=276332, victims=483)
    assert not wait and bound == pytest.approx(vb) and "überschritten" in why, (bound, why)
