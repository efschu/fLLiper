# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 (7x6): right after READY of 230v7x5 the prefill ran 126 of 130 passes at 64 rows (112 tok/s). CPU only.

Evidence: boot 230v7x5 (image rev 1b93365bb, ``boot_weg2_dkrnfnvfp4bbar1sw311090735_1b93365bb7_1109_073549.D.log``), card 0 = RTX 5090:
  * "VRAMHAUS ev=pass_start need=921 rows=640 ... grant room 4->1673" -> "CHUNK-ROOM give 1673 MiB ... for a 640-row chunk (fits 64, remaining 609) ->
    ElasticRefused: KV-AHEAD: 628 room victim(s) are moving to free partner places over the lane (a foreign cascade job 60 is in flight ...)" ->
    "room_refused kind=victims decode_live=0 ... schmaler Pass grund=victims kommt ohne Runde nicht voran und kein Decode läuft";
  * then "need=15685 rows=16384 ... grant room 4->12094 ... grund=room ceiling 12094 MiB" -> the same refusal for "remaining 276332" -> "CHUNK-FIT rows=64";
    43x room_refused, among them "die Leihe kommt im Median (1460 ms) nicht vor den schmalen Pässen für den Rest (1422 ms): kein Warten".
Pinned: (b) the relocation moves by events (the cascade's idle tick, the peers' ack event) -- no decode needed to wait for it; (c) the no-wait decision is made
for THIS rest at every refusal, with the victims in flight x the measured ms per move as the expected wait; A15: an unmeasured span's bound is capped at the
measured re-lend. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VRAMHAUS_ON = True
REFUSED = ("KV-AHEAD: 628 room victim(s) are moving to free partner places over the lane (a foreign cascade job 60 is in flight, the room job follows "
           "its commit); the grow waits (FLLIPER_FORMHP_LEND_NOCPU)")
NARROW_MS = 142.2          # 609 rows = 10 narrow passes = 1422 ms (the log's figure)
MOVE_MS = 15.0             # the V100 landing: 7-23 ms per expert
SPANS = (1400.0, 1460.0, 1460.0, 1600.0)   # the boot's measured refusal -> lend spans (median 1460)


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", raising=False)
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()
    hooks.HAUS_HOLD["active"] = False


def _haus(clock=None):
    clk = clock or _Clock()
    s = vh._LineSink()
    s.keep_lines = 200
    h = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=clk, sink=s)
    h.measure(free_mib=565.0, owners={vh.ROOM: 4.0, vh.EXPERTS: 13577.0}, slot_mib=857.0, room_ceiling_mib=12094.0, partner_free_places=2000,
              move_ms_per_slot=MOVE_MS)
    h.wait_spans["victims"] = list(SPANS)
    for _ in range(vh.WAIT_MIN_SAMPLES):
        h.note_prefill_pass(64, NARROW_MS)
    return h, clk


def test_victims_move_by_events_no_decode_needed():
    assert vh.progresses_without_rounds("victims") and vh.progresses_without_rounds("mapup")
    h, clk = _haus()
    wait, bound, why = h.room_refused("victims", False, rest_rows=276332, victims=628)
    assert wait, why
    assert "ohne Runde nicht voran" not in why and "per Ereignis" in why


def test_the_no_wait_of_a_short_rest_does_not_stick_to_the_next_long_request():
    h, clk = _haus()
    w1, _b, why1 = h.room_refused("victims", True, rest_rows=609, victims=628)   # 628 x 15 ms = 9.4 s > 10 narrow passes 1.4 s: narrow is right here
    assert not w1 and "kein Warten" in why1
    clk.t += 0.2
    w2, b2, why2 = h.room_refused("victims", True, rest_rows=276332, victims=628)  # the next request: 4318 narrow passes = 614 s
    assert w2, why2
    assert b2 == pytest.approx(628 * MOVE_MS, rel=1e-6), "the relocation in flight bounds the wait (from the episode's first refusal)"


def test_the_expected_wait_of_victims_is_the_relocation_in_flight_not_the_old_median():
    h, clk = _haus()
    h.wait_spans["victims"] = [60000.0] * 4        # old spans measured beside narrow passes
    w, _b, why = h.room_refused("victims", True, rest_rows=2048, victims=50)   # 50 x 15 ms = 750 ms < 32 narrow passes 4.5 s
    assert w, why


def test_a15_unmeasured_bound_is_capped_at_the_measured_relend():
    h, clk = _haus()
    h.note_relocation(job_id=1, room="back", to_v100=0, to_peer=0, to_cpu=0, moves=100, job_ms=1500.0, rounds=10)
    h.note_relocation(job_id=2, room="out", to_v100=100, to_peer=0, to_cpu=0, moves=100, job_ms=1500.0, rounds=10)
    w, bound, why = h.room_refused("mapup", False, rest_rows=300000)   # unmeasured: the narrow passes would be 666 s
    assert w and bound == pytest.approx(3000.0) and "Neu-Leihe" in why


def test_hooks_hold_the_long_request_on_the_logged_refusal(monkeypatch):
    h = vh.arm(0, 32607)
    h.measure(free_mib=565.0, owners={vh.ROOM: 4.0, vh.EXPERTS: 13577.0}, slot_mib=857.0, move_ms_per_slot=MOVE_MS)
    h.wait_spans["victims"] = list(SPANS)
    for _ in range(vh.WAIT_MIN_SAMPLES):
        h.note_prefill_pass(64, NARROW_MS)
    monkeypatch.setattr(hooks, "live_decode", lambda _s: False)          # No decode ran
    s = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(haus_refusal=REFUSED, haus_refusal_rest=276332), chunked_req=None)
    assert hooks.haus_room_wait(s), "the prefill waits for the relocation instead of a 64-row pass"
    assert hooks.HAUS_HOLD["active"] and hooks.HAUS_HOLD["kind"] == "victims"
