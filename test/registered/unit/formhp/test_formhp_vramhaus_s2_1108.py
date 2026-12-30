# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 S2: physical waits instead of 64-row passes, the relocation measurement (S2).

 230v7v (…194905) READY+5..+25: 122 of the 64-row
CHUNK-FIT decisions came from a refused lend (LAND to the V100 seat) and ran a 64-row pass
(0.6-1.1 s) instead of waiting for the ack. Pinned (CPU only):
  * the refusal texts map to their physical kind; a non-physical refusal is no wait;
  * no wait before the refusal -> lend span of the kind is measured (>= 4 spans); the bound = p90 of the spans, never above the measured narrow passes
    the rest would take; a kind that needs rounds waits only while the decode runs (a V100 LAND acks on its own);
  * the hook holds a NEW request's pass back (no prefill batch, the decode runs) -- never a chunked continuation (its req-pool slot is already freed);
  * replay 230v7v: three refusals (LAND unacked) then the lend -- old: three 64-row passes; S2: held, then the full width;
  * relocation: destination, duration and the prefill passes' extra ms inside the job window against same-width passes outside.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402

VRAMHAUS_ON = True

#: the refusal texts as the boot writes them (230v7v …194905, formhp_kv_elastic / lend-nocpu)
LAND = ("ElasticRefused: the last table record is not acked by both peers yet (LAND record 136 sent 1651 ms ago, unacked seat(s) [3]; lendack on "
        "refused=22 (COMMIT 0 PREPARE 0 LAND 22)")
COMMIT = "ElasticRefused: the last table record is not acked by both peers yet (COMMIT record 12 sent 30 ms ago, unacked seat(s) [1]"
PREPARE = "ElasticRefused: the cascade's PREPARE record is not acked yet"
MAPUP = "ElasticRefused: FORMHP-KVELASTIC: a map-up to 127 rows runs on the map thread (committed at the next round boundary)"
LANE = "ElasticRefused: FORMHP-KVELASTIC-AHEAD 12 room victim(s) are moving to free partner places over the lane"
#: the measured refusal -> lend spans of 230v7v (lendack "granted after N refused decision(s), X ms after the first", 68 episodes: 12 quantiles)
V_SPANS_MS = (444, 611, 792, 850, 1076, 1404, 2973, 4083, 5716, 7055, 9305, 33039)


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _haus():
    clk = _Clock()
    s = vh._LineSink()
    s.keep_lines = 200
    h = vh.Haushalt(0, 32607, clock=clk, sink=s)
    h.measure(free_mib=1200.0, owners={vh.ROOM: 0.0}, slot_mib=127.0, room_ceiling_mib=18000.0)
    return h, clk


def _measure_spans(h, clk, kind_text, spans_ms):
    kind = vh.classify_refusal(kind_text)
    for sp in spans_ms:
        left = sp / 1e3
        h.room_refused(kind, True)
        while left > 0:                                 # the waiting prefill asks at every iteration (here every <= 1 s)
            step = min(1.0, left)
            clk.t += step
            left -= step
            if left > 0:
                h.room_refused(kind, True)
        h.room_landed(h.snapshot.room_mib() + 127.0)   # the lend landed
        h.room_landed(0.0)                              # given back after its pass
        clk.t += 10.0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    hooks.HAUS_WAIT.update(held=0, narrow=0, chunked=0)
    yield
    vh.reset_for_tests()


def test_refusal_texts_map_to_their_physical_kind():
    assert vh.classify_refusal(LAND) == "ack-land"
    assert vh.classify_refusal(COMMIT) == "ack-commit"
    assert vh.classify_refusal(PREPARE) == "ack-prepare"
    assert vh.classify_refusal(MAPUP) == "mapup"
    assert vh.classify_refusal(LANE) == "victims"
    assert vh.classify_refusal("ElasticRefused: no CPU row free in layer 3") is None
    assert vh.classify_refusal("") is None


def test_no_wait_before_the_span_is_measured_then_p90_bounds_it():
    h, clk = _haus()
    w, _, why = h.room_refused("ack-land", True)
    assert not w and "noch nicht gemessen" in why
    h._close_wait(granted=False)
    _measure_spans(h, clk, LAND, V_SPANS_MS)
    b = h.wait_bound_ms("ack-land")
    assert b == pytest.approx(9305.0)            # p90 of the 230v7v spans
    w, bound, why = h.room_refused("ack-land", True)
    assert w and bound == pytest.approx(9305.0) and "Decode läuft weiter" in why
    for _ in range(9):                            # the prefill asks again at every iteration ...
        clk.t += 1.0
        h.room_refused("ack-land", True)
    clk.t += 0.4                                  # ... past the measured bound: the narrow pass runs as before
    w, _, why = h.room_refused("ack-land", True)
    assert not w and "überschritten" in why


def test_wait_never_longer_than_the_narrow_passes_the_rest_would_take():
    h, clk = _haus()
    _measure_spans(h, clk, LAND, V_SPANS_MS)
    for _ in range(8):
        h.note_prefill_pass(64, 800.0)            # 230v7v: a 64-row pass costs 0.6-1.1 s
    w, bound, why = h.room_refused("ack-land", True, rest_rows=256)
    assert w and bound == pytest.approx(4 * 800.0) and "schmale Pässe" in why   # 256 rows = 4 narrow passes = 3.2 s < p90 9.3 s
    h._close_wait(granted=False)
    w, bound, _ = h.room_refused("ack-land", True, rest_rows=4488)
    assert bound == pytest.approx(9305.0)         # a long rest: the p90 binds


def test_a_kind_that_needs_rounds_waits_only_while_the_decode_runs(monkeypatch):
    # a COMMIT ack needs a peer round only without the peers' ack event (formhp-ackevent-1107); with it every kind moves by events
    # formhp-relocev-1109 S1a: a COMMIT ack rings the bell too (FLLIPER_FORMHP_ACK_BELL_ALL, default on) and then moves without a round whatever the peers' release switch
    # says -- this block is the premise with BOTH off (pinned with the switch on in test_formhp_relocev_s1_1109)
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL_ALL", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    h, clk = _haus()
    _measure_spans(h, clk, COMMIT, (20, 25, 30, 38, 40))
    w, _, why = h.room_refused("ack-commit", False)
    assert not w and "ohne Runde nicht voran" in why
    w, _, _ = h.room_refused("ack-commit", True)
    assert w
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "1")
    h3, clk3 = _haus()
    _measure_spans(h3, clk3, COMMIT, (20, 25, 30, 38, 40))
    assert h3.room_refused("ack-commit", False)[0], "the armed idle kernel acks a COMMIT without a host round"
    h2, clk2 = _haus()
    _measure_spans(h2, clk2, LAND, V_SPANS_MS)
    assert h2.room_refused("ack-land", False)[0]  # a V100 LAND acks on its own (its swap thread)


def test_episode_gap_ends_an_unasked_episode_unmeasured():
    h, clk = _haus()
    h.room_refused("ack-land", True)
    clk.t += vh.EPISODE_GAP_S + 1.0               # the asking prefill went away
    h.room_landed(127.0)                          # a later lend is not this wait's end
    assert not h.wait_spans.get("ack-land")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the scheduler hook
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _sched(why, chunked=None, decoding=True, rest=4488):
    fit = types.SimpleNamespace(haus_refusal=why, haus_refusal_rest=rest)
    rb = types.SimpleNamespace(reqs=[object()] if decoding else [], is_empty=lambda: not decoding)
    return types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=chunked, running_batch=rb)


def test_hook_holds_a_new_requests_pass_back_and_never_a_chunked_continuation():
    h = vh.arm(0, 32607)
    clk = _Clock()
    h.clock = clk
    _measure_spans(h, clk, LAND, V_SPANS_MS)
    assert hooks.haus_room_wait(_sched(LAND)) is True and hooks.HAUS_WAIT["held"] == 1
    assert hooks.haus_room_wait(_sched(LAND, chunked=object())) is False and hooks.HAUS_WAIT["chunked"] == 1
    assert hooks.haus_room_wait(_sched("ElasticRefused: no CPU row free")) is False
    assert hooks.haus_room_wait(_sched(None)) is False
    s = _sched(LAND)
    hooks.haus_room_wait(s)
    assert s._formhp_chunk_fit.haus_refusal is None   # consumed: the next iteration's grow names its own


def test_hook_switch_off_is_the_old_narrow_pass(monkeypatch):
    h = vh.arm(0, 32607)
    clk = _Clock()
    h.clock = clk
    _measure_spans(h, clk, LAND, V_SPANS_MS)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "0")
    assert hooks.haus_room_wait(_sched(LAND)) is False


def test_replay_230v7v_20_05_34_three_refusals_then_the_lend():
    """230v7v, :35, :35 refused (LAND record 394 unacked, rest 4488 rows, longest 3929) lent. Old: three 64-row passes (192 rows in
    ~2 s). S2: the three decisions hold the pass back (the decode runs), the fourth lends -- the request starts at the full width."""
    h = vh.arm(0, 32607)
    clk = _Clock()
    h.clock = clk
    h.sink = vh._LineSink()
    h.sink.keep_lines = 200
    _measure_spans(h, clk, LAND, V_SPANS_MS)
    for _ in range(8):
        h.note_prefill_pass(64, 800.0)
    g0 = h.counters.get("wait_granted", 0)   # the measuring episodes above already waited once their spans counted
    held = []
    for dt in (0.0, 0.6, 0.5):
        clk.t += dt
        held.append(hooks.haus_room_wait(_sched(LAND, rest=4488)))
    assert held == [True, True, True]             # no 64-row pass
    clk.t += 0.8
    h.room_landed(5080.0)                          # The lend landed
    assert h.counters.get("wait_granted") == g0 + 1 and len(h.wait_spans["ack-land"]) == len(V_SPANS_MS) + 1
    assert any("ev=room_granted" in ln for ln in h.sink.lines)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# relocation measurement
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_relocation_names_destination_duration_and_the_prefill_extra_ms():
    h, clk = _haus()
    for _ in range(10):                            # outside any job: 64-row passes at 0.55 ms per row x 64 = 35 ms
        h.note_prefill_pass(64, 35.0)
        clk.t += 1.0
    clk.t += 10.0
    for _ in range(3):                             # inside job 289's window: the V100 seat converts, the passes slow down
        h.note_prefill_pass(64, 600.0)
        clk.t += 1.5
    rec = h.note_relocation(job_id=289, room="out", to_v100=192, to_peer=0, to_cpu=0, moves=192, job_ms=5720.0, rounds=57)
    assert rec["passes"] == 3 and rec["prefill_excess_ms"] == pytest.approx(3 * (600.0 - 35.0))
    assert rec["to_v100"] == 192 and rec["to_cpu"] == 0
    assert h.snapshot.move_ms_per_slot == pytest.approx(5720.0 / 192)
    assert any("ev=relocation" in ln and "ziel v100=192" in ln and "Mehrkosten" in ln for ln in h.sink.lines)
    eff = h.effect()
    assert eff["relocations"] == 1.0 and eff["reloc_to_cpu"] == 0.0 and eff["reloc_prefill_excess_ms"] > 0


def test_relocation_and_waits_are_in_the_effect_line(monkeypatch):
    seen = []
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key)))
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    h, _ = _haus()
    fel.vram_haushalt(h.effect())
    keys = {k for n, k in seen if n == fel.VH}
    assert {"wait_held", "wait_narrow", "relocations", "reloc_to_v100", "reloc_to_cpu", "reloc_prefill_excess_ms"} <= keys
