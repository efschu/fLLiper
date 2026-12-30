"""qwen-uebertrag-1223 (q12): a prompt starts with the width that fits, and the room it was lent is not given back unused.

Device run 5, 23.12.2026, a prompt of 71 234 tokens: 6 844 MiB were lent, 7 168 rows fitted, the chunk fit had priced two such passes as faster than waiting for the
expert copies -- and the household held the pass all the same: it priced the alternative as 1 113 passes of 64 rows ("copy-down-ended: 0 von 191987 ms"). The room stood unused, went back
at the next event (since the buffer swap no room job runs, so that price never exists), and the prompt began with two passes
of 64 rows. The first wide pass came 2.5 s after the first.

The real room path (ChunkFit.room -> haus_room_wait -> the household), as in test_formhp_vramhaus_s2b_1108.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramhaus_s2b_1108 as s2b  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

#: the refusal of the device run, shortened
COPIES = "KV-AHEAD: 1488 of 2068 victim(s) have no CPU copy yet (at most 512 are copied on the scheduler thread); the copy-down runs beside the rounds"


@pytest.fixture
def held(monkeypatch):
    """The room path in the state in which a refused widening is held: the span of ``copies`` is measured."""
    monkeypatch.setattr(s2b, "LAND", COPIES)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")

    def reset():
        VH.reset_for_tests()
        hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="")
        for k in list(hooks.HAUS_WAIT):
            hooks.HAUS_WAIT[k] = 0

    reset()
    f, ex, clk, s = s2b._real_path(monkeypatch)
    for _ in range(VH.WAIT_MIN_SAMPLES):
        ex.refuse = True
        f.room(64, 71234, decode_live=False, long_queued=True, long_rest=71234)
        hooks.haus_room_wait(s, 64)
        clk.t += 1.5
        ex.refuse = False
        f.room(64, 71234, decode_live=False, long_queued=True, long_rest=71234)
        f.room(f.cap, 0, decode_live=False, long_queued=False)
        clk.t += 10.0
    ex.refuse = True
    f.room(64, 71234, decode_live=False, long_queued=True, long_rest=71234)
    assert "have no CPU copy yet" in f.haus_refusal
    yield f, ex, clk, s
    reset()


def test_the_width_that_fits_runs(held, caplog):
    _f, _ex, _clk, s = held
    with caplog.at_level("INFO", logger=hooks.logger.name):
        assert hooks.haus_room_wait(s, 7168) is False
    assert not hooks.HAUS_HOLD["active"] and hooks.haus_wait_pending(s) is False and hooks.HAUS_WAIT["fits"] == 1
    assert "the pass runs with the 7168 rows that fit now, it is not held for a wider room (rest 71234 rows" in caplog.text


@pytest.mark.parametrize("width", [64, 512, None])
def test_a_page_of_rows_is_still_held(held, width):
    _f, _ex, _clk, s = held
    got = hooks.haus_room_wait(s, width) if width is not None else hooks.haus_room_wait(s)       # (the callers before q12 name no width)
    assert got is True and hooks.HAUS_HOLD["active"] and hooks.HAUS_HOLD["kind"] == "copies" and not hooks.HAUS_WAIT.get("fits")


def test_the_scheduler_names_the_width():
    import inspect

    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    assert src.index("chunked_prefill_size = _formhp_hooks.chunk_fit_width(self, chunked_prefill_size)") < src.index("_formhp_hooks.haus_room_wait(self, chunked_prefill_size)")


def _haushalt():
    VH.reset_for_tests()
    clk = s2b._Clock()
    VH.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=clk)
    return VH.get(0), clk


def test_the_open_episodes_bound_comes_from_the_room_itself(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    h, clk = _haushalt()
    try:
        assert h.relend_ms() is None                                     # nothing measured: the one-event rule, as before
        h._granted_spans.extend([589.0, 405.0, 745.0])
        assert h.relend_ms() is None                                     # half a price is none
        h._returned_spans.extend([1060.0, 980.0, 1100.0])
        assert h.relend_ms() == pytest.approx(589.0 + 1060.0) and "am Raum selbst" in VH.BOSS.relend_basis
        # a room standing in an open episode stays for that long, and goes back after it
        h.state, h._stand_t = VH.STANDING, clk()
        clk.t += 1.0
        keep, why = h.episode_keeps()
        assert keep and "1649 ms gemessen" in why
        clk.t += 1.0
        keep, why = h.episode_keeps()
        assert not keep and "2000 ms ohne Pass > gemessene Rückgabe + Neu-Leihe 1649 ms" in why
    finally:
        VH.reset_for_tests()


def test_a_measured_room_job_still_wins(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    h, _clk = _haushalt()
    try:
        h._granted_spans.extend([589.0])
        h._returned_spans.extend([1060.0])
        h._reloc_ms["out"] = [300.0]
        h._reloc_ms["back"] = [200.0]
        assert h.relend_ms() == pytest.approx(500.0)
    finally:
        VH.reset_for_tests()


def test_counter_check_the_way_before_holds_the_7168_rows(held, monkeypatch):
    _f, _ex, _clk, s = held
    monkeypatch.setattr(hooks, "HAUS_HOLD_MAX_ROWS", 1 << 30)
    assert hooks.haus_room_wait(s, 7168) is True and hooks.HAUS_HOLD["active"]
