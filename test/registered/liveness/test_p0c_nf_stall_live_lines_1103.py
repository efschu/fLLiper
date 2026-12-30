"""P0C NF-STALL (03.11., port of htsglang fdcaa39da9 + 2052bc34d6 + the red test f8557ccf20): the live lines of the port.

Boot ``..._1103_110138.D.log``: ``flliper.srt.liveness.watchdog.ConsumerGone ... accepted no bytes for 90.9s``, four times, agents that write long
files -- the tool-call parser holds a long parameter back, the producer is silent for > 90 s, the old clock charged it to the consumer: 503 and a
retried turn. The behaviour tests of the port are in ``test_liveness_park_1014.py`` (67 tests of the directory); this file pins what P0C adds around
it, in the form of the other P0C functions: ``NF-STALL ON`` with its inputs (once), ``NF-STALL BLOCKED`` with its reason, ``FEATURE-EFFECT
name=nf-stall``.
"""

import asyncio
import importlib.util
import logging
from pathlib import Path

from flliper.srt import feature_effect as fe
from flliper.srt.liveness import ConsumerWatchdog, EndpointClass, LivenessPolicy, guarded_stream
from flliper.srt.liveness import watchdog as wdmod
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_p0c_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _sibling("test_liveness_park_1014")
FakeClock, Released, llm_policy, settle = P.FakeClock, P.Released, P.llm_policy, P.settle


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


class LiveLinesTest(CustomTestCase):
    def setUp(self):
        wdmod.nf_stall_reset_for_tests()
        fe.reset_for_tests()
        self.h = _Lines()
        self.lg = logging.getLogger("flliper.srt.liveness")
        self._lvl = self.lg.level
        self.lg.setLevel(logging.INFO)
        self.lg.addHandler(self.h)

    def tearDown(self):
        self.lg.removeHandler(self.h)
        self.lg.setLevel(self._lvl)
        wdmod.nf_stall_reset_for_tests()
        fe.reset_for_tests()

    def test_on_line_names_its_inputs_once(self):
        clock = FakeClock()

        async def run():
            wd = ConsumerWatchdog(job_id="stream-a", policy=llm_policy(), release=Released(), clock=clock, engine_progress=lambda: 7)
            wd.start()
            for _ in range(3):  # three chunks: one line
                wd.note_source_wait(True)
                wd.note_source_wait(False)
            await wd.stop()

        asyncio.run(run())
        on = [m for m in self.h.msgs if "NF-STALL ON" in m]
        self.assertEqual(len(on), 1, self.h.msgs)
        for field in ("class=llm_stream", "limit_s=90.0", "engine_bound=1", "pinned_classes=llm_stream"):
            self.assertIn(field, on[0])

    def test_blocked_line_when_no_engine_probe(self):
        clock = FakeClock()

        async def run():
            wd = ConsumerWatchdog(job_id="stream-b", policy=llm_policy(), release=Released(), clock=clock)
            wd.start()
            wd.note_source_wait(True)
            await wd.stop()

        asyncio.run(run())
        self.assertTrue(any("NF-STALL BLOCKED fn=engine_bound reason=no_engine_probe" in m for m in self.h.msgs), self.h.msgs)

    def test_blocked_line_for_a_class_that_is_not_pinned(self):
        async def source():
            yield b"x"

        async def run():
            policy = LivenessPolicy(endpoint_class=EndpointClass.AUDIO_TRANSCRIPTION, poll_interval_s=0.01)
            wd = ConsumerWatchdog(job_id="stream-c", policy=policy, release=Released(), clock=FakeClock())
            async for _ in guarded_stream(source(), wd):
                pass

        asyncio.run(run())
        blocked = [m for m in self.h.msgs if "NF-STALL BLOCKED class=audio_transcription reason=class_not_pinned" in m]
        self.assertEqual(len(blocked), 1, self.h.msgs)

    def test_feature_effect_counts_the_wait_over_the_limit_that_the_old_clock_would_have_reaped(self):
        clock = FakeClock()

        # the engine probe must move for the pin to hold: a counter that grows at every reading
        n = {"v": 0}

        def probe():
            n["v"] += 1
            return n["v"]

        async def run2():
            released = Released()
            wd = ConsumerWatchdog(job_id="stream-e", policy=llm_policy(), release=released, clock=clock, engine_progress=probe)
            wd.start()
            wd.note_source_wait(True)
            await settle()
            for _ in range(3):
                clock.advance(60.0)
                await settle()
            self.assertEqual(released.calls, 0, "a silent producer is not a dead consumer")
            wd.note_source_wait(False)
            await wd.stop()

        asyncio.run(run2())
        fe._STATE["t0"] = fe._clock() - 1e6
        lines = [ln for ln in fe.tick() if "name=nf-stall" in ln]
        self.assertTrue(lines, "no FEATURE-EFFECT line")
        self.assertIn("metric=source_wait_s", lines[0])
        self.assertIn("producer_silent=1", lines[0])
        self.assertIn("target=90", lines[0])
