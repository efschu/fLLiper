"""The deadline of a silent answer stands still while the server computes, whatever request it computes for (26.12.2026).

While a long prompt of somebody else is read, a running answer gets nothing for minutes. The watchdog knew one sign of the
engine, what it delivered for this very request, took the wait for a stalled engine and ended the answer after the limit of
its class (90 s). Now the passes the server finishes count as well (LoadSnapshot.forward_ct, which the scheduler publishes
after every prompt pass, every few decode rounds and while it is idle), and the checkpoints inside a pass that takes long
(LoadSnapshot.checkpoints: a stage pass of PF2b reads a quarter of a million rows in one go).

Recognized as before: a server that stands (its count stands, however often it says that it lives) and a client that takes
nothing more (an offered chunk is not taken, whatever the server does).

No GPU, no model: run with CUDA_VISIBLE_DEVICES=99.
"""

from flliper.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import asyncio
import os
import tempfile
import time
import unittest
import unittest.mock
from types import SimpleNamespace
from unittest.mock import MagicMock

from flliper.srt.liveness import (
    ConsumerWatchdog,
    EndpointClass,
    LivenessConfig,
    LivenessPolicy,
    guard_generate_stream,
    guarded_stream,
    producer_silence_counters,
)
from flliper.srt.managers import load_snapshot as ls
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

LOGGER = "flliper.srt.liveness.watchdog"
LIMIT = 90.0


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Released:
    def __init__(self):
        self.calls = 0

    async def __call__(self):
        self.calls += 1


class Rig:
    """One answer under its watchdog; ``own`` = what the engine delivered for it, ``passes`` = what the server finished."""

    def __init__(self, server_progress="passes"):
        self.clock, self.released = Clock(), Released()
        self.own, self.passes = 7, 40
        if server_progress == "passes":
            server_progress = lambda: self.passes  # noqa: E731
        self.dog = ConsumerWatchdog(
            job_id="stream-waits",
            policy=LivenessPolicy(endpoint_class=EndpointClass.LLM_STREAM, poll_interval_s=0.001),
            release=self.released,
            clock=self.clock,
            engine_progress=lambda: self.own,
            server_progress=server_progress,
        )

    async def goes_on(self, seconds, step=3.0, own=0, passes=1):
        """``seconds`` pass; in every ``step`` of them the engine delivers ``own`` outputs and the server finishes ``passes``."""
        for _ in range(int(round(seconds / step))):
            self.clock.now += step
            self.own += own
            self.passes += passes
            await asyncio.sleep(0.01)

    async def until_released(self, **more):
        """It goes on until the answer is ended: six seconds are enough, a slow machine that misses a tick may take some more."""
        for _ in range(20):
            if self.released.calls:
                break
            await self.goes_on(6.0, **more)
        return self.released.calls


async def _end(task):
    task.cancel()
    try:
        await task
    except BaseException:  # noqa: BLE001
        pass


class TestTheServerComputesForOthers(CustomTestCase):
    def test_a_long_prompt_of_somebody_else_does_not_end_the_answer(self):
        async def run():
            rig = Rig()
            rig.dog.start()
            rig.dog.note_source_wait(True)
            await rig.goes_on(300.0)  # a pass every three seconds, none of them for this answer
            during = rig.released.calls
            rig.dog.note_source_wait(False)  # its next token
            rig.dog.note_progress(10)
            rig.dog.note_source_wait(True)
            await rig.goes_on(60.0, own=1)
            await rig.dog.stop()
            return during, rig.released.calls

        before = producer_silence_counters()
        with self.assertLogs(LOGGER, level="INFO") as logs:
            during, after = asyncio.run(run())
        self.assertEqual((during, after), (0, 0))
        moved = {k: v - before[k] for k, v in producer_silence_counters().items()}
        self.assertEqual(moved, {"producer_silent": 1, "producer_busy": 1, "producer_stall_released": 0})
        named = [m for m in logs.output if "PRODUCER-SILENT" in m]
        self.assertEqual(len(named), 1, named)
        self.assertIn("the server computes for other requests", named[0])

    def test_a_parser_that_holds_text_back_is_named_as_before(self):
        async def run():
            rig = Rig()
            rig.dog.start()
            rig.dog.note_source_wait(True)
            await rig.goes_on(200.0, own=1)
            await rig.dog.stop()
            return rig.released.calls

        before = producer_silence_counters()["producer_busy"]
        with self.assertLogs(LOGGER, level="INFO") as logs:
            self.assertEqual(asyncio.run(run()), 0)
        self.assertEqual(producer_silence_counters()["producer_busy"], before)
        self.assertTrue(any("no chunk to offer" in m for m in logs.output), logs.output)


class TestStillRecognized(CustomTestCase):
    def test_a_server_that_stands(self):
        async def run():
            rig = Rig()
            rig.dog.start()
            rig.dog.note_source_wait(True)
            await rig.goes_on(201.0)  # it computes for somebody else, and then it stands
            await rig.goes_on(LIMIT - 3.0, passes=0)
            early = rig.released.calls
            late = await rig.until_released(passes=0)
            await rig.dog.stop()
            return early, late, rig.dog.state.declared_dead

        before = producer_silence_counters()["producer_stall_released"]
        with self.assertLogs(LOGGER, level="WARNING") as logs:
            early, late, dead = asyncio.run(run())
        self.assertEqual((early, late, dead), (0, 1, True))
        self.assertEqual(producer_silence_counters()["producer_stall_released"], before + 1)
        self.assertTrue(any("PRODUCER-STALL" in m and "standing" in m for m in logs.output), logs.output)

    def test_a_client_that_takes_nothing_while_the_server_computes(self):
        async def source():
            while True:
                yield b"chunk"

        async def run():
            rig = Rig()
            stream = guarded_stream(source(), rig.dog)
            self.assertEqual(await stream.__anext__(), b"chunk")  # offered; nobody comes back for the next one
            await rig.goes_on(LIMIT - 3.0, own=1)
            early = rig.released.calls
            late = await rig.until_released(own=1)
            await stream.aclose()
            return early, late

        self.assertEqual(asyncio.run(run()), (0, 1))

    def test_without_a_view_of_the_server_the_answers_own_outputs_decide(self):
        def broken():
            raise RuntimeError("no snapshot")

        for name, view in (("none given", None), ("no snapshot yet", lambda: None), ("broken", broken), ("not a number", object)):
            with self.subTest(name):

                async def run():
                    rig = Rig(server_progress=view)
                    rig.dog.start()
                    rig.dog.note_source_wait(True)
                    await rig.goes_on(LIMIT - 3.0)
                    early = rig.released.calls
                    late = await rig.until_released()
                    await rig.dog.stop()
                    return early, late

                self.assertEqual(asyncio.run(run()), (0, 1))


class TestFromTheSchedulerToTheDeadline(CustomTestCase):
    """The real way of the count: scheduler -> shared memory -> tokenizer manager -> watchdog."""

    def setUp(self):
        from flliper.srt.managers.scheduler import Scheduler
        from flliper.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        self.Scheduler = Scheduler
        self.folder = tempfile.TemporaryDirectory()
        path = os.path.join(self.folder.name, "loads.shm")
        self.writer = ls.ShmLoadSnapshotWriter(path, dp_size=1, dp_rank=0, publish_interval=15)
        self.reader = ls.ShmLoadSnapshotReader(path, dp_size=1)
        self.scheduler = SimpleNamespace(load_snapshot_writer=self.writer, forward_ct=0)
        self.scheduler.load_inquirer = SimpleNamespace(
            get_loads=lambda: ls.LoadSnapshot(dp_rank=0, timestamp=time.time(), forward_ct=self.scheduler.forward_ct)
        )
        reader = self.reader

        class Manager:
            server_progress = TokenizerControlMixin.server_progress
            load_snapshot_reader = reader

            def __init__(self):
                self.rid_to_state = {"r1": SimpleNamespace(engine_outputs=3)}
                self.aborted = []

            def abort_request(self, rid="", abort_all=False):
                self.aborted.append(rid)

        self.manager = Manager()

    def tearDown(self):
        self.reader.close()
        self.writer.close()
        self.folder.cleanup()

    def _publish(self, force):
        self.Scheduler.publish_load_snapshot(self.scheduler, force=force)

    def test_passes_for_others_keep_the_answer_and_an_idle_loop_does_not(self):
        async def first_then_nothing():
            yield b"data: tok0\n\n"
            await asyncio.Event().wait()

        async def run():
            response = guard_generate_stream(
                SimpleNamespace(body_iterator=first_then_nothing()),
                tokenizer_manager=self.manager,
                obj=SimpleNamespace(rid="r1"),
                config=LivenessConfig(timeouts_s={EndpointClass.LLM_STREAM.value: 1.0}, poll_interval_s=0.02),
            )

            async def consume():
                async for _ in response.body_iterator:
                    pass

            task = asyncio.create_task(consume())
            for _ in range(60):  # 3 s: a pass every 50 ms
                self.scheduler.forward_ct += 1
                self._publish(force=True)
                await asyncio.sleep(0.05)
            computing = list(self.manager.aborted)
            for _ in range(100):  # nothing is computed any more, the loop goes on saying that it lives
                if self.manager.aborted:
                    break
                self._publish(force=True)
                await asyncio.sleep(0.05)
            await _end(task)
            return computing, list(self.manager.aborted)

        self.assertEqual(asyncio.run(run()), ([], ["r1"]))

    def test_slow_decode_rounds_are_told_in_time(self):
        self._publish(force=True)
        self.assertEqual(self.manager.server_progress(), 0)
        self.scheduler.forward_ct = 1
        self._publish(force=False)  # one of fifteen rounds, and the last snapshot is new
        self.assertEqual(self.manager.server_progress(), 0)
        self.writer.published_at -= ls.PUBLISH_LATEST_S
        self._publish(force=False)
        self.assertEqual(self.manager.server_progress(), 1)
        self.scheduler.forward_ct = 16
        for _ in range(15):
            self._publish(force=False)
        self.assertEqual(self.manager.server_progress(), 16)

    def test_the_snapshot_carries_the_schedulers_count(self):
        from flliper.srt.disaggregation.utils import DisaggregationMode
        from flliper.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer

        scheduler = MagicMock(forward_ct=11)
        self.Scheduler.init_load_inquirer(scheduler)
        self.assertEqual(scheduler.load_inquirer.get_forward_ct(), 11)
        scheduler.forward_ct = 12
        self.assertEqual(scheduler.load_inquirer.get_forward_ct(), 12)

        inquirer = MagicMock(disaggregation_mode=DisaggregationMode.NULL, get_forward_ct=scheduler.load_inquirer.get_forward_ct)
        inquirer.get_waiting_queue.return_value = []
        inquirer.get_running_batch.return_value.reqs = []
        inquirer.pool_stats_observer.get_pool_stats.return_value.get_kv_token_stats.return_value = (0, 0.0)
        inquirer.spec_algorithm.is_none.return_value = True
        inquirer.server_args.enable_lora = False
        inquirer.ps.dp_rank = 0
        self.assertEqual(SchedulerLoadInquirer.get_loads(inquirer).forward_ct, 12)

    def test_a_long_pass_is_told_from_inside(self):
        from flliper.srt import formhp_pf2b_exec

        runner = SimpleNamespace(run=SimpleNamespace(stage_failed=None))
        with unittest.mock.patch.dict(ls._OWN, {"writer": self.writer}):
            self.scheduler.forward_ct = 3
            self._publish(force=True)
            formhp_pf2b_exec._PassRunner._failed_check(runner)  # a block of the pass, right behind the last snapshot
            self.assertEqual(self.manager.server_progress(), 3)
            for blocks in (1, 2):
                self.writer.published_at -= ls.PUBLISH_LATEST_S
                formhp_pf2b_exec._PassRunner._failed_check(runner)
                self.assertEqual(self.manager.server_progress(), 3 + blocks)
            self.scheduler.forward_ct = 4
            self._publish(force=True)  # the pass has ended: the count never goes back
            self.assertEqual(self.manager.server_progress(), 6)
        with unittest.mock.patch.dict(ls._OWN, {"writer": None}):
            formhp_pf2b_exec._PassRunner._failed_check(runner)  # a rank without a writer

    def test_the_writer_of_the_scheduler_is_the_one_that_is_told(self):
        with unittest.mock.patch.dict(ls._OWN, {"writer": None}), unittest.mock.patch.object(ls, "shm_path_for", return_value=self.writer.path):
            writer = ls.create_load_snapshot_writer(SimpleNamespace(enable_dp_attention=False, nnodes=1), SimpleNamespace(instance_id="x"), 1, 0)
            try:
                self.assertIs(ls._OWN["writer"], writer)
            finally:
                writer.close()

    def test_before_the_first_snapshot_nothing_is_known(self):
        empty = SimpleNamespace(load_snapshot_reader=ls.ShmLoadSnapshotReader(os.path.join(self.folder.name, "none.shm"), dp_size=1))
        self.assertIsNone(type(self.manager).server_progress(empty))


if __name__ == "__main__":
    unittest.main()
