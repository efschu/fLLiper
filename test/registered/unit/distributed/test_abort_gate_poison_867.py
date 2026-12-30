"""the watchdog swallowed a fault the process cannot survive.

SPECIMEN (W40, boot_w40_857strict_0825_2113.log, CUDA_LAUNCH_BLOCKING=1 arm).
The FIRST CUDA fault in the whole log, immediately after
`SEAM DRAIN tp_to_pp: device-tier streams quiesced at the no-return point`:

    barlink_abort_gate.py:351 poll_status_words -> barlink_bar1.py:4937
      self._abort_poll_dst.copy_(self._ctl_dev[0:1], non_blocking=True)
    torch.AcceleratorError: CUDA error: an illegal memory access was encountered

`poll_status_words` caught it, logged "barlink-BAR1 status poll failed", and
CONTINUED. The scheduler then died in `get_cpu_copy` inside the seam CAPTURE;
the boot before it died in `load_cpu_copy` inside the seam RESTORE. Three sites,
one fault, two of them innocent -- and this shift chased two wrong roots because
of it.

THE CLASS. An exception handler that assumes its failure is survivable. A CUDA
illegal access poisons the context: every later CUDA call in the process raises
the same error at whatever site runs next. Swallowing it does not keep serving
alive; it only decides that the crash will be reported somewhere innocent. The
handler is right for a poll that hiccups (an OOM, a transient) and wrong here,
and it could not tell the two apart because it caught bare `Exception`.

THIS MODULE ALREADY OWNS THE CLASS. Its own docstring opens on a run that
tripped the cap on every collective produced a file with ZERO matching lines, so
"nothing tripped" and "everything tripped" were indistinguishable. The handler
had made "a poll hiccuped" and "the CUDA context is dead" indistinguishable in
exactly the same way, inside the module written to end that.

WHAT IS FIXED HERE is the ATTRIBUTION, not the fault: the origin is recorded and
named, device polling stops for the round, and the watchdog still does not die.
WHICH POINTER IS FREED UNDERNEATH IS NOT ESTABLISHED and nothing here assumes
it -- see docs/dev/note 867.

Hermetic: no CUDA. The poison is a real `torch.AcceleratorError` carrying the
specimen's message, raised by a stub transport.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ast
import os
import pathlib
import subprocess
import sys
import unittest

import torch

from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate
from flliper.test.test_utils import CustomTestCase

IMA = "CUDA error: an illegal memory access was encountered"


class _Transport:
    def __init__(self, name, behaviour):
        self._name = name
        self._behaviour = behaviour
        self.polls = 0

    def poll_status_word(self):
        self.polls += 1
        if self._behaviour == "ok":
            return False
        if self._behaviour == "trip":
            return True
        if self._behaviour == "benign":
            raise RuntimeError("transient poll failure")
        if self._behaviour == "poison":
            raise torch.AcceleratorError(IMA)
        if self._behaviour == "oom":
            # An AcceleratorError that is RECOVERABLE. The class alone cannot
            # separate this from the poison above; only the message can.
            raise torch.AcceleratorError("CUDA out of memory. Tried to allocate")
        raise AssertionError(self._behaviour)


def _clear():
    """Absent before the fix. Guarded so the CONTROLS below genuinely run on
    unpatched code -- an all-red file proves nothing about which behaviour the
    change is responsible for."""
    fn = getattr(gate, "clear_poison_record", None)
    if fn is not None:
        fn()


def _is_poison(exc):
    fn = getattr(gate, "is_poison_error", None)
    return fn(exc) if fn is not None else False


def _poison():
    fn = getattr(gate, "poison_record", None)
    return fn() if fn is not None else None


class _GateFixture(CustomTestCase):
    def setUp(self):
        gate.reset_for_test()
        gate.rearm_gate()   # a poll that raised in an earlier test ends the device reads of the process
        _clear()
        self._registered = []

    def tearDown(self):
        for t in self._registered:
            try:
                gate.unregister(t)
            except Exception:
                pass
        _clear()
        gate.rearm_gate()
        gate.reset_for_test()

    def _register(self, *transports):
        for t in transports:
            gate.register(t)
            self._registered.append(t)
        return transports


class TestPoisonIsDistinguishedFromAHiccup(_GateFixture):
    def test_a_poison_fault_is_recorded_as_the_origin(self):
        (bad,) = self._register(_Transport("bad", "poison"))
        gate.poll_status_words()
        rec = _poison()
        self.assertIsNotNone(
            rec,
            "an unsurvivable CUDA fault must leave a record naming itself as "
            "the origin; without it the crash that lands later is attributed to "
            "an innocent site",
        )
        self.assertIn(IMA, rec["error"])
        self.assertIn("poll_status_word", rec["source"])

    def test_a_benign_poll_failure_is_still_only_swallowed(self):
        """CONTROL. The handler exists for this case and must not change."""
        (bad,) = self._register(_Transport("bad", "benign"))
        gate.poll_status_words()
        self.assertIsNone(_poison())

    def test_a_recoverable_oom_is_not_treated_as_poison(self):
        """CONTROL, and the reason the check reads the MESSAGE not the class:
        torch raises AcceleratorError for OOM too, and an OOM is survivable."""
        (bad,) = self._register(_Transport("bad", "oom"))
        gate.poll_status_words()
        self.assertIsNone(
            _poison(),
            "matching on the exception class alone would over-refuse here",
        )

    def test_polling_stops_after_a_poison_but_continues_after_a_hiccup(self):
        bad, later = self._register(
            _Transport("bad", "poison"), _Transport("later", "ok")
        )
        gate.poll_status_words()
        self.assertEqual(bad.polls, 1)
        self.assertEqual(
            later.polls,
            0,
            "after the context is poisoned every further device read returns "
            "the same error and multiplies the misattribution",
        )

    def test_a_poll_that_raised_ends_the_device_reads_of_the_process(self):
        """W113: an unmapped control word is a fact about this process's device
        memory, not about one transport. The pass ends at the first one that
        raised, the gate says why, and no later round asks again -- the second
        attempt once took the process down instead of raising."""
        bad, later = self._register(
            _Transport("bad", "benign"), _Transport("later", "trip")
        )
        self.assertEqual(gate.poll_status_words(), 0)
        self.assertEqual(later.polls, 0)
        self.assertIn("transient poll failure", gate.gate_disarmed())
        gate.poll_status_words()
        self.assertEqual((bad.polls, later.polls), (1, 0))
        self.assertIsNone(_poison(), "a hiccup is no dead context")

    def test_the_first_poison_wins_not_the_latest(self):
        """The record is the ORIGIN. A record that tracked the newest fault
        would name the innocent site, which is the whole defect."""
        (bad,) = self._register(_Transport("bad", "poison"))
        gate.poll_status_words()
        first = _poison()
        gate.poll_status_words()
        self.assertIsNotNone(first)
        self.assertEqual(_poison()["monotonic"], first["monotonic"])

    def test_a_clean_round_records_nothing(self):
        """CONTROL."""
        (ok,) = self._register(_Transport("ok", "ok"))
        gate.poll_status_words()
        self.assertIsNone(_poison())
        self.assertEqual(ok.polls, 1)


class TestAHandlerThatGoesOnNamesTheFirstOne(_GateFixture):
    """``note_poison``: one call for the broad handlers that must not raise."""

    def test_the_first_one_is_said_once_by_the_name_of_its_place(self):
        with self.assertLogs(gate.logger, "ERROR") as log:
            self.assertTrue(gate.note_poison("the drain", torch.AcceleratorError(IMA)))
            self.assertTrue(gate.note_poison("later on", torch.AcceleratorError(IMA)))
        self.assertEqual(len(log.output), 1)
        self.assertIn("the drain", log.output[0])
        self.assertEqual(_poison()["source"], "the drain")

    def test_any_other_error_passes_in_silence(self):
        with self.assertNoLogs(gate.logger, "ERROR"):
            for exc in (
                RuntimeError("transient poll failure"),
                torch.AcceleratorError("CUDA out of memory. Tried to allocate"),
            ):
                self.assertFalse(gate.note_poison("the drain", exc))
        self.assertIsNone(_poison())


class TestAProcessWithoutTheTransports(_GateFixture):
    """The V100s' own process (``formhp_v100_container/v100_rank.py``) loads a part of the tree and none of the transports. A handler there that
    imported the gate would raise in the very moment it is to go on."""

    ROOT = pathlib.Path(__file__).resolve().parents[4] / "python"

    def _run(self, code, *args):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHONPATH", "FLLIPER_", "DREI_"))}
        env.update(CUDA_VISIBLE_DEVICES="", DREI_V100_TREE_PYTHON=str(self.ROOT))
        r = subprocess.run([sys.executable, "-I", "-c", code, *args], capture_output=True, text=True, timeout=300, env=env)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
        return r.stdout

    def test_the_question_loads_nothing_and_the_error_is_counted(self):
        self._run(
            "import sys, types\n"
            "for n in ('flliper', 'flliper.srt'):\n"
            f"    m = sys.modules[n] = types.ModuleType(n); m.__path__ = [{str(self.ROOT)!r} + '/' + n.replace('.', '/')]\n"
            "from flliper.srt.formhp_swallowed import COUNTS, note_poison\n"
            f"assert note_poison('a handler', RuntimeError({IMA!r})) is False\n"
            "assert COUNTS == {'a handler': 1}\n"
            "assert not [k for k in sys.modules if k.startswith('flliper.srt.distributed')]\n"
        )

    def test_a_rank_that_carries_them_asks_the_gate(self):
        from flliper.srt.formhp_swallowed import note_poison

        with self.assertLogs(gate.logger, "ERROR"):
            self.assertTrue(note_poison("a handler", torch.AcceleratorError(IMA)))
        self.assertEqual(_poison()["source"], "a handler")

    def test_no_handler_of_a_module_it_loads_imports_them(self):
        """The list is the process's own: its dry run (no card, no peer) loads what it loads."""
        rank = self.ROOT / "flliper/srt/layers/moe/formhp_v100_container/v100_rank.py"
        out = self._run(
            "import atexit, runpy, sys\n"
            "atexit.register(lambda: print('LOADED ' + ' '.join(getattr(m, '__file__', None) or '' for k, m in list(sys.modules.items()) if k.startswith('flliper.'))))\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n",
            str(rank), "--lean-dry-run",
        )
        files = [f for f in out.rsplit("LOADED ", 1)[1].split() if f.endswith(".py")]
        self.assertGreater(len(files), 100, out[-2000:])
        found = []
        for f in files:
            for handler in ast.walk(ast.parse(pathlib.Path(f).read_text(encoding="utf-8"))):
                if isinstance(handler, ast.ExceptHandler):
                    found += [f"{pathlib.Path(f).name}:{n.lineno}" for n in ast.walk(handler)
                              if isinstance(n, ast.ImportFrom) and ".distributed" in (n.module or "")]
        self.assertEqual(sorted(set(found)), [], "ask with flliper.srt.formhp_swallowed.note_poison there")


class TestTheClassifierItself(_GateFixture):
    def test_it_matches_the_specimen_text(self):
        self.assertTrue(_is_poison(torch.AcceleratorError(IMA)))

    def test_it_matches_the_other_context_killers(self):
        for msg in (
            "CUDA error: unspecified launch failure",
            "CUDA error: misaligned address",
            "device-side assert triggered",
        ):
            self.assertTrue(_is_poison(RuntimeError(msg)), msg)

    def test_it_does_not_match_recoverable_faults(self):
        """CONTROL, both directions of the classifier can fail."""
        for msg in (
            "CUDA out of memory. Tried to allocate 2.00 GiB",
            "transient poll failure",
            "NCCL timeout",
            "CUDA error: out of memory",
            "CUDA error: invalid argument",
            "CUDA error: invalid resource handle",
            "CUDA error: operation not supported",
            "CUDA error: operation not permitted when stream is capturing",
            "cudaMemcpyAsync rc=1 invalid argument (libcudart=/x/libcudart.so.13)",
            "the launch of the server timed out",
        ):
            self.assertFalse(_is_poison(RuntimeError(msg)), msg)

    #: driver_types.h of CUDA 13.0: "the process must be terminated and relaunched"
    ENDS_THE_PROCESS = {
        226: "Invalid access of peer GPU memory over nvlink or a hardware error",
        700: "an illegal memory access was encountered",
        702: "the launch timed out and was terminated",
        710: "device-side assert triggered",
        714: "hardware stack error",
        715: "an illegal instruction was encountered",
        716: "misaligned address",
        717: "operation not supported on global/shared address space",
        718: "invalid program counter",
        719: "unspecified launch failure",
        721: "tensor memory not completely freed",
        810: "the MPS client has been terminated by the server",
        911: "an async error has occured in external entity outside of CUDA",
    }

    def test_every_error_that_ends_a_process_as_it_arrives(self):
        """From torch, and from the calls the lanes make themselves (weight_exchange_transport.CudartDeviceOps._check)."""
        for code, text in self.ENDS_THE_PROCESS.items():
            for exc in (torch.AcceleratorError(f"CUDA error: {text}\nCUDA kernel errors might be asynchronously reported"),
                        RuntimeError(f"cudaStreamSynchronize rc={code} {text} (libcudart=/x/libcudart.so.13)")):
                self.assertTrue(_is_poison(exc), str(exc))

    def test_the_words_are_those_of_the_cuda_that_is_installed(self):
        """Its header names the errors, its runtime says the words: all of them are known, and of the others none."""
        import ctypes
        import re

        header = next((h for h in sorted(pathlib.Path("/usr/local").glob("cuda*/include/driver_types.h"), reverse=True)), None)
        runtime = next((f for f in sorted(header.parents[1].glob("lib*/libcudart.so.*"))), None) if header else None
        if runtime is None:
            self.skipTest("no CUDA toolkit here")
        lib = ctypes.CDLL(str(runtime))
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        dead, others = set(), set()
        for comment, name, code in re.findall(r"/\*\*((?:(?!\*/).)*)\*/\s*(cudaError\w+|cudaSuccess)\s*=\s*(\d+)", header.read_text(errors="ignore"), re.S):
            (dead if "terminated and relaunched" in " ".join(comment.replace("*", " ").split()) else others).add((int(code), name))
        self.assertGreaterEqual({code for code, _name in dead}, set(self.ENDS_THE_PROCESS))
        self.assertGreater(len(others), 80)
        for code, name in sorted(dead):
            self.assertTrue(_is_poison(RuntimeError(lib.cudaGetErrorString(code).decode())), f"{code} {name}")
        said = {name for code, name in others if _is_poison(RuntimeError(lib.cudaGetErrorString(code).decode()))}
        self.assertEqual(said, {"cudaErrorPriorLaunchFailure"}, "an error after which the process goes on")


if __name__ == "__main__":
    unittest.main()
