"""(21.09.): the load profiler runs WHILE loading and is off,
as long as nobody switches it on.

The finding that triggered it: fnFL2v75 loads with 86 % CPU idle and
0,5 % iowait -- so neither disk nor machine, but a serial
loop. py-spy from outside only caught it by chance; this sampler counts
the whereabouts of the load thread itself.
"""

import inspect
import logging
import threading
import time

from flliper.srt.model_loader.loader import DefaultModelLoader, _LoadSampler


class _Sink(logging.Logger):
    def __init__(self):
        super().__init__("sink")
        self.lines = []

    def info(self, msg, *args):
        self.lines.append(msg % args if args else msg)


def test_the_sampler_counts_the_thread_that_built_it():
    s = _LoadSampler(hz=200.0)
    s.start()
    t_end = time.perf_counter() + 0.2
    while time.perf_counter() < t_end:
        pass
    sink = _Sink()
    s.report(sink, 0.2)
    assert len(sink.lines) == 1
    line = sink.lines[0]
    assert "PDFLIP LOAD-PROFILE" in line and "samples over 0.2 s" in line
    # the busy loop above lives in THIS file, so it must be the top site
    assert "test_load_profile_sampler_0921.py" in line


def test_a_sampler_with_no_samples_says_nothing():
    s = _LoadSampler(hz=1.0)
    sink = _Sink()
    s.report(sink, 1.0)   # never started
    assert sink.lines == []


def test_report_stops_the_thread():
    s = _LoadSampler(hz=100.0)
    s.start()
    time.sleep(0.05)
    s.report(_Sink(), 0.05)
    assert not any(t.name == "load-sampler" and t.is_alive() for t in threading.enumerate())


def test_it_is_off_unless_the_env_says_on_and_never_blocks_the_load():
    src = inspect.getsource(DefaultModelLoader.load_model)
    assert 'os.environ.get("FLLIPER_LOAD_PROFILE") == "1"' in src
    # both the start and the report are wrapped: a broken sampler must never
    # keep a model from loading
    assert src.count("except Exception:") == 2
    assert "_prof, _prof_t0 = None, time.perf_counter()" in src


def test_the_sampler_holds_no_frame_across_its_wait():
    """THE PROPERTY that cost three boots.

    sys._current_frames() returns the frames of ALL threads, and a frame
    holds its locals alive -- during loading the weight tensors. The first
    version captured the frame and THEN waited 50 ms; at 20 Hz this
    permanently stuck a batch. MEASURED: with the profiler, the allocator
    reserved 29,01-29,04 GiB on the 5090 (0,01-0,05 GiB free), without it 28,56 GiB
    (0,49 free), with identical `allocated` -- and two boots died in the
    graph capture because of it.
    """
    import inspect

    src = inspect.getsource(_LoadSampler._run)
    # the references are deleted BEFORE the waiting
    i_del = src.index("del _f, _frames")
    i_wait = src.index("self._stop.wait(")
    assert i_del < i_wait, "Frame reference survives the wait"
    # and nothing else is bound that holds a frame
    assert "frame = sys._current_frames()" not in src
    # the location at this point is already a string
    assert 'site = "%s:%d %s" %' in src


def test_it_still_counts_after_the_fix():
    s = _LoadSampler(hz=200.0)
    s.start()
    t_end = time.perf_counter() + 0.15
    while time.perf_counter() < t_end:
        pass
    sink = _Sink()
    s.report(sink, 0.15)
    assert len(sink.lines) == 1 and "PDFLIP LOAD-PROFILE" in sink.lines[0]
    assert "test_load_profile_sampler_0921.py" in sink.lines[0]
