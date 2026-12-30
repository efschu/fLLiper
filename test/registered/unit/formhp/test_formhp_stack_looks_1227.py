# SPDX-License-Identifier: Apache-2.0
"""Who looks at a thread's stack lets go of it: every instrument of the server that asks ``sys._current_frames``.

A frame holds the locals of its function and, through ``f_back``, of all that called it: as long as anybody has a name for it, the tensors in there stay on the card, whether the functions have returned or not. The load
sampler kept 450 MiB that way (model_loader/loader.py), FORMHP-PFGAP-WHERE 683 MiB of a prompt's first piece through its other pieces and the answer (27.12.; test_formhp_pfgap_where_1223). Two ways into it: a thread that
sleeps with the frame in a local, and a function whose own frame is the last one it looked at -- a frame in its own locals is a cycle, nobody but the next garbage collection takes it apart, and it has the callers in it."""
from __future__ import annotations

import gc
import io
import os
import threading
import time
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_capture_gate as CG  # noqa: E402
from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt.debug_utils import host_anon_probe as HA  # noqa: E402
from flliper.srt.pdflip import first_fwd_timing as FT  # noqa: E402
from flliper.srt.pdflip import sleep_staging as SL  # noqa: E402
from flliper.srt.pdflip import stall_sampler as SS  # noqa: E402
from flliper.srt.speculative import formhp_record_reads as RR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LOOKS = {
    "formhp_capture_gate.thread_heads": lambda: CG.thread_heads(),
    "formhp_record_reads.InvalidTrace._threads": lambda: RR.InvalidTrace()._threads(),
    "formhp_peer_rows._frame_locals_index": lambda: PR._frame_locals_index(),
    "stall_sampler.dump_stacks": lambda: SS.dump_stacks(io.StringIO(), "all of them"),
    "sleep_staging._stack_locals": lambda: SL._stack_locals(),
    "host_anon_probe.thread_stacks": lambda: HA.thread_stacks(),
}


class Streams:
    """What a piece of a prompt has on the card."""


@pytest.fixture(autouse=True)
def _nobody_sweeps_up():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _gone(ref, within=0.0):
    end = time.monotonic() + within
    while ref() is not None and time.monotonic() < end:
        time.sleep(0.002)
    return ref() is None


@pytest.mark.parametrize("look", LOOKS)
def test_a_thread_that_looks_at_all_stacks_and_so_at_its_own(look):
    def piece():
        h = Streams()
        LOOKS[look]()
        return weakref.ref(h)

    assert _gone(piece()), "the frame that looked is in its own locals"


@pytest.mark.parametrize("look", LOOKS)
def test_another_thread_that_looks_and_goes_on_living(look):
    looked, over = threading.Event(), threading.Event()

    def other():
        LOOKS[look]()
        looked.set()
        over.wait(20)

    def piece():
        h = Streams()
        t = threading.Thread(target=other, daemon=True)
        t.start()
        assert looked.wait(20)
        return weakref.ref(h), t

    try:
        ref, t = piece()
        assert _gone(ref, 0.2) and t.is_alive()
    finally:
        over.set()


def _first_forwards():
    s = FT._Sampler(threading.get_ident(), period_s=0.4)
    return s.start(), lambda: bool(s.funcs), s.stop_ev.set


def _load():
    from flliper.srt.model_loader import loader

    s = loader._LoadSampler(hz=1.0)
    s.start()
    return s, lambda: s._n > 0, s._stop.set


@pytest.mark.parametrize("sampler", [_first_forwards, _load])
def test_a_thread_that_looks_again_and_again_holds_nothing_in_between(sampler):
    s, has_looked, stop = sampler()

    def piece():
        h = Streams()
        end = time.monotonic() + 20
        while not has_looked() and time.monotonic() < end:
            time.sleep(0.001)
        assert has_looked()
        return weakref.ref(h)

    try:
        assert _gone(piece(), 0.1), "held until the next look"
    finally:
        stop()
