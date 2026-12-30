"""What a rank does at BOOT for a mistral_common tokenizer, in the order ``Scheduler.__init__`` does it (nemochonk-1219, f1d).

Device 19.12.: f1 ended every boot after ~45 s -- ``Scheduler.init_tokenizer`` asked ``get_parallel().tp_rank``
for a log line, and the tokenizer is built BEFORE the model worker: ``AssertionError: tensor model parallel group is not
initialized`` on every rank. No CPU test had run a scheduler's boot steps; the tests of f1 called the pieces directly. This
file runs the REAL methods on a stand-in scheduler, in the scheduler's order and with no parallel state in the process (as on a
rank before ``init_model_worker``):

    ParallelState (``self.ps``)  ->  Scheduler.init_tokenizer  ->  [model worker]  ->  GrammarManager(scheduler)

so a step that reaches for something later in the boot fails here as it did on the device. It also prints what the steps
cost a rank (the hook ``init_xgrammar`` builds 262 144 token byte strings on EVERY rank, the peers included: they build a
scheduler before they detach).

Needs mistral_common >= 2 (tekken v15) and xgrammar; NOT RUN otherwise -- see the head of
test/registered/unit/constrained/test_mistral_structured_1219.py for the command (the private copy on PYTHONPATH).
"""
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import types
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "constrained"))

try:
    import mistral_common
    import xgrammar  # noqa: F401

    _OK = int(str(mistral_common.__version__).split(".")[0]) >= 2
except Exception:  # noqa: BLE001
    _OK = False

REAL_DIRS = (os.environ.get("NEMOCHONK_TEKKEN_DIR", ""), "/srv/flliper/work/nemochonk-1219/karte/front/tok")


def rss_mib() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize() / 2**20


def server_args(path: str, **over):
    kw = dict(skip_tokenizer_init=False, tokenizer_path=path, model_path=path, tokenizer_mode="auto", trust_remote_code=False,
              revision=None, tokenizer_backend="huggingface", disable_fast_image_processor=False, reasoning_parser="mistral",
              grammar_backend="xgrammar", constrained_json_disable_any_whitespace=False,
              constrained_json_whitespace_pattern=None, enable_strict_thinking=False, model_impl="auto",
              allowed_media_domains=None, media_url_max_file_size_mb=64, keep_mm_feature_on_device=False, mm_process_config={},
              tokenizer_worker_num=1, base_gpu_id=0, override=lambda *a, **k: None)
    kw.update(over)
    return types.SimpleNamespace(**kw)


def stand_in_scheduler(sa, model_config, tp_rank=0):
    """What ``Scheduler.__init__`` has set when it reaches ``init_tokenizer`` -- and nothing of what comes after."""
    return types.SimpleNamespace(server_args=sa, model_config=model_config,
                                 ps=types.SimpleNamespace(tp_rank=tp_rank, tp_size=3, pp_rank=0, pp_size=1))


def after_the_model_worker(sched):
    """The groups ``init_model_worker`` leaves on the scheduler, as the grammar manager reads them (one rank)."""
    sched.dp_tp_cpu_group = None
    sched.dp_tp_group = types.SimpleNamespace(world_size=1, first_rank=0, is_first_rank=True)
    sched.pp_group = None
    return sched


@unittest.skipUnless(_OK, "NOT RUN: needs mistral_common >= 2 and xgrammar -- put the private copy on PYTHONPATH (the command is "
                          "in test_mistral_structured_1219.py's head); a skipped run proves nothing")
class TestMistralBootPath(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from test_mistral_structured_1219 import write_small_tekken

        cls._tmp = tempfile.TemporaryDirectory()
        cls.dirs = {"small": write_small_tekken(cls._tmp.name)}
        for d in REAL_DIRS:
            if d and os.path.isfile(os.path.join(d, "tekken.json")):
                cls.dirs["real"] = d
                break

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_no_parallel_state_in_this_process(self):
        """The premise: a rank before its model worker has no TP group -- asking for one raises, as on the device."""
        from flliper.srt.runtime_context import get_parallel

        with self.assertRaises(Exception):
            _ = get_parallel().tp_rank

    def boot(self, path, tp_rank=0, **mc_over):
        from flliper.srt.constrained.grammar_manager import GrammarManager
        from flliper.srt.managers.scheduler import Scheduler

        mc = types.SimpleNamespace(is_generation=True, is_multimodal=False, hf_config=None, think_end_id=None,
                                   think_start_id=None, hf_eos_token_id={2})
        for k, v in mc_over.items():
            setattr(mc, k, v)
        sched = stand_in_scheduler(server_args(path), mc, tp_rank)
        t0, r0 = time.perf_counter(), rss_mib()
        Scheduler.init_tokenizer(sched)                                  # the real method, the scheduler's own order
        t1, r1 = time.perf_counter(), rss_mib()
        mc.vocab_size = len(sched.tokenizer)
        after_the_model_worker(sched)
        gm = GrammarManager(sched)
        t2, r2 = time.perf_counter(), rss_mib()
        return sched, gm, (t1 - t0, r1 - r0, t2 - t1, r2 - r1)

    def test_text_boot_of_every_rank(self):
        from flliper.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend
        from flliper.srt.constrained.xgrammar_backend import XGrammarGrammarBackend

        for name, path in self.dirs.items():
            for rank in (0, 1):                                          # the host and a peer: both build a scheduler
                with self.subTest(tokenizer=name, rank=rank):
                    with self.assertLogs("flliper.srt.managers.scheduler", level="INFO") if rank == 0 else _NoLogs():
                        sched, gm, cost = self.boot(path, tp_rank=rank)
                    mc = sched.model_config
                    inner = sched.tokenizer.tokenizer.instruct_tokenizer.tokenizer
                    self.assertEqual(mc.think_end_id, inner.get_special_token("[/THINK]"))
                    self.assertEqual(mc.think_start_id, inner.get_special_token("[THINK]"))
                    self.assertIsNone(sched.processor if hasattr(sched, "processor") else None)
                    self.assertIsInstance(gm.grammar_backend, ReasonerGrammarBackend)
                    self.assertIsInstance(gm.grammar_backend.grammar_backend, XGrammarGrammarBackend)
                    self.assertEqual(gm.grammar_backend.think_start_id, mc.think_start_id)
                    self.assertEqual(gm.grammar_backend.think_end_id, mc.think_end_id)
                    self.assertEqual(sched.server_args.grammar_backend, "xgrammar")       # no fall back to 'none'
                    print(f"BOOT-COST tokenizer={name} rank={rank} vocab={mc.vocab_size}: init_tokenizer {cost[0]:.2f} s "
                          f"{cost[1]:+.0f} MiB RSS, grammar manager (init_xgrammar + compiler + reasoner) {cost[2]:.2f} s "
                          f"{cost[3]:+.0f} MiB RSS", file=sys.stderr)
                    if name == "real":
                        self.assertLess(cost[2], 20.0)                    # seconds a rank, not minutes
                        self.assertLess(cost[3], 600.0)                   # MiB of host RAM a rank

    def test_multimodal_boot_of_a_rank(self):
        """With the vision lease served (f2) the scheduler builds the processor too: the checkpoint's tekken.json alone, no
        processor files -- the tokenizer IS the processor, and the multimodal processor of the model is found."""
        if "real" not in self.dirs:
            self.skipTest("NOT RUN: needs the real checkpoint's params.json + tekken.json (image section)")
        from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params
        from flliper.srt.multimodal.processors.mistral_large_5 import MistralLarge5Processor

        with open(os.path.join(self.dirs["real"], "params.json")) as f:
            hf = mistral_large_5_config_from_params(json.load(f))
        sched, gm, cost = self.boot(self.dirs["real"], is_multimodal=True, hf_config=hf)
        self.assertIs(sched.processor, sched.tokenizer)
        self.assertEqual(type(sched.tokenizer).__name__, "MistralCommonBackend")
        self.assertIsInstance(sched._mm_processor, MistralLarge5Processor)
        self.assertTrue(sched.tokenizer._ml_image_standins)
        self.assertEqual((sched.model_config.think_start_id, sched.model_config.think_end_id), (34, 35))
        self.assertIsNotNone(gm.grammar_backend)
        # no converted tokenizer.json was written beside the checkpoint's files (the directory is read-only on the server)
        self.assertEqual(sorted(os.listdir(self.dirs["real"])), ["params.json", "tekken.json"])
        print(f"BOOT-COST multimodal rank: init_tokenizer (tokenizer + every processor module) {cost[0]:.2f} s "
              f"{cost[1]:+.0f} MiB RSS, grammar manager {cost[2]:.2f} s {cost[3]:+.0f} MiB RSS", file=sys.stderr)
        sched._mm_processor.io_executor.shutdown(wait=False)
        sched._mm_processor.cpu_executor.shutdown(wait=False)


class _NoLogs:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    unittest.main()
