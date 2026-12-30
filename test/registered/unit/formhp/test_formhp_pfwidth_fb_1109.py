# SPDX-License-Identifier: Apache-2.0
"""formhp-pfwidth-1109 F-B instrument: the relocation's pace -- wall ms per move p50 / p90 per target, work vs wait, ticks per move, and the warning when
a move waits for a tick (ticks per move > 1).

The finding behind it: the analysis' "~4 moves per decode round" is the cascade's TICK count (``rounds`` = ticks since the plan:
scheduler iterations while idle, round boundaries beside a decode, one per pass gap while a forward is in flight), not decode rounds; the staging pace budget
does not bind (pace_waits 0-1, gated 0). A job's wall is mostly WAITING for ticks and the peers' acks at pass boundaries (7xa job 3: 194 moves, work 78 ms of
980 ms; job 325: 2 moves, work 15 ms of 45.7 s). The instrument makes that visible per boot instead of leaving it to a log archaeology.
230v7xa figures used below: job 3 (194 moves, 980 ms wall, 78 ms work, 294 ticks), job 2 (319 moves, 3670 ms, 3 ticks), job 325 (2 moves, 45730 ms, 15 ms work,
1138 ticks)."""

from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _Clock:
    def __call__(self):
        return 1000.0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def _haus():
    s = vh._LineSink()
    s.keep_lines = 400
    h = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=_Clock(), sink=s)
    h.measure(free_mib=1197.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, partner_free_places=2000)
    return h, s


def test_move_ms_per_target_p50_p90_and_work_vs_wait():
    h, _s = _haus()
    # job 3 of 230v7xa to a V100 (194 moves, 980 ms, work 78 ms, 294 ticks); partner jobs of 100 moves at 200..1000 ms
    h.note_relocation(job_id=3, room="out", to_v100=194, to_peer=0, to_cpu=0, moves=194, job_ms=980.0, rounds=294, work_ms=78.0)
    for i, ms in enumerate((200.0, 300.0, 400.0, 500.0, 1000.0)):
        h.note_relocation(job_id=10 + i, room="out", to_v100=0, to_peer=100, to_cpu=0, moves=100, job_ms=ms, rounds=50, work_ms=100.0)
    eff = h.effect()
    assert eff["reloc_move_ms_p50_v100"] == pytest.approx(980.0 / 194.0) and eff["reloc_move_ms_p90_v100"] == pytest.approx(980.0 / 194.0)
    assert eff["reloc_move_ms_p50_partner"] == pytest.approx(4.0)            # 400 ms / 100 moves
    assert eff["reloc_move_ms_p90_partner"] == pytest.approx(10.0)           # the 1000 ms job
    assert eff["reloc_move_ms_p50_cpu"] == 0.0                               # no CPU move: nothing booked
    assert eff["reloc_wait_ms_p50"] == pytest.approx(400.0)                  # waits 902, 100, 200, 300, 400, 900: sorted 100,200,300,400,900,902 -> index 3
    assert 0.0 < eff["reloc_wait_share_p50"] < 1.0 and eff["reloc_work_ms_p50"] == pytest.approx(100.0)
    assert eff["reloc_ticks_per_move_p50"] == pytest.approx(0.5)


def test_warning_when_ticks_per_move_exceed_one_first_and_every_32nd(caplog):
    h, _s = _haus()
    with caplog.at_level(logging.INFO, logger=vh.__name__):
        # job 325 of 230v7xa: 2 moves, 1138 ticks, 45.7 s wall, 15 ms of work
        h.note_relocation(job_id=325, room="-", to_v100=2, to_peer=0, to_cpu=0, moves=2, job_ms=45730.0, rounds=1138, work_ms=15.0)
        warns = [r.getMessage() for r in caplog.records if "FORMHP-RELOC-PACE WARN" in r.getMessage()]
        assert len(warns) == 1
        assert "ticks_per_move=569.00" in warns[0] and "work_ms=15" in warns[0] and "wait_ms=45715" in warns[0] and "not for work" in warns[0]
        for i in range(2, 33):
            h.note_relocation(job_id=325 + i, room="-", to_v100=2, to_peer=0, to_cpu=0, moves=2, job_ms=900.0, rounds=40, work_ms=15.0)
    warns = [r.getMessage() for r in caplog.records if "FORMHP-RELOC-PACE WARN" in r.getMessage()]
    assert len(warns) == 2                                                   # the first and the 32nd
    assert h.effect()["reloc_wait_warn"] == 32.0


def test_no_warning_when_a_move_never_waits_for_a_tick(caplog):
    h, _s = _haus()
    with caplog.at_level(logging.INFO, logger=vh.__name__):
        h.note_relocation(job_id=1, room="out", to_v100=0, to_peer=96, to_cpu=0, moves=96, job_ms=900.0, rounds=96, work_ms=500.0)   # ticks per move 1.0
        h.note_relocation(job_id=2, room="out", to_v100=0, to_peer=96, to_cpu=0, moves=96, job_ms=900.0, rounds=3, work_ms=500.0)
    assert not [r for r in caplog.records if "FORMHP-RELOC-PACE WARN" in r.getMessage()]
    assert h.effect()["reloc_wait_warn"] == 0.0


def test_relocation_line_carries_work_wait_and_ticks_per_move():
    h, s = _haus()
    h.note_relocation(job_id=3, room="out", to_v100=194, to_peer=0, to_cpu=0, moves=194, job_ms=980.0, rounds=294, work_ms=78.0)
    line = next(ln for ln in s.lines if "ev=relocation" in str(ln))
    text = line[1] if isinstance(line, tuple) else str(line)
    assert "Arbeit 78 ms, Warten 902 ms, Ticks je Zug 1.52" in text


def test_old_callers_without_work_ms_still_work():
    h, _s = _haus()
    rec = h.note_relocation(job_id=1, room="out", to_v100=5, to_peer=0, to_cpu=0, moves=5, job_ms=100.0, rounds=3)
    assert rec["work_ms"] == 0.0 and rec["wait_ms"] == 0.0
    eff = h.effect()
    assert eff["reloc_work_ms_p50"] == 0.0 and eff["reloc_wait_share_p50"] == 0.0 and eff["reloc_move_ms_p50_v100"] == pytest.approx(20.0)
