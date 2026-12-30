"""P0D 0d-I: ``writing_check`` counts an own drain only when the write was still running (230az: HARM "1 blocking own drain of 0 ms" --
``synchronize()`` on an event that had already fired returned at once). The drain's caller is named in the line."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import re
import types

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC


class _Ev:
    def __init__(self, done):
        self.done, self.waited = done, 0

    def query(self):
        return self.done

    def synchronize(self):
        self.waited += 1


@pytest.fixture(autouse=True)
def _fe():
    fe.reset_for_tests()
    yield
    fe.reset_for_tests()


def _drain(done, wrapped=False):
    ev = _Ev(done)
    t = types.SimpleNamespace(ongoing_write_through={7: object()}, cache_controller=types.SimpleNamespace(ack_write_queue=[(None, ev, [7])]),
                              _s108_drain_only={7})
    orig = URC._s108_ack
    try:
        URC._s108_ack = lambda self, ack, finish: self.ongoing_write_through.pop(ack, None)
        if wrapped:
            def _s108_drain_own():          # a wrapper frame the caller's name must skip
                URC.writing_check(t, write_back=True)

            def the_real_caller():
                _s108_drain_own()

            the_real_caller()
        else:
            URC.writing_check(t, write_back=True)
    finally:
        URC._s108_ack = orig
    fe._STATE["t0"] = fe._clock() - 1e6
    return ev, [x for x in fe.tick() if "name=evict_nowait" in x]


def test_a_drain_on_an_event_that_had_already_fired_is_not_counted():
    ev, lines = _drain(done=True)
    assert ev.waited == 1, "the ack is still processed through synchronize()"
    assert lines == [] or "verdict=HARM" not in lines[0], lines


def test_a_drain_that_really_waited_is_counted_with_its_caller():
    ev, lines = _drain(done=False)
    assert lines and "verdict=HARM" in lines[0] and "drains=1" in lines[0]
    assert re.search(r"callers=\S+:1", lines[0]), lines[0]


def test_the_caller_is_the_first_frame_above_the_drain_wrappers():
    """Review N4: the name is the real caller of ``writing_check`` (``the_real_caller``), not the wrapper frame ``_s108_drain_own``."""
    ev, lines = _drain(done=False, wrapped=True)
    assert "callers=the_real_caller:1" in lines[0], lines[0]
