"""loop-guard-1102: a request whose decode tail is an exact repetition of a short pattern is finished by ``Req.update_finish_state``
(managers/loop_guard.py), not left to run to max_new_tokens. Real Req, spec-style accepts of 8 tokens, pure CPU.

Evidence the thresholds come from (NF boots of 02.11., DEGEN-SUSPECT + SPEC-ACCEPT-PROFILE): `` hmm`` (token 84485, period 1) repeated for
64000 tokens (145213 rid f9791179, 165056 rid 84b8d68f, 193243 rid e9243a91), first detected at 549-756 repetitions."""

import os
import random
import time
import unittest
from array import array

from flliper.srt.managers.schedule_batch import Req
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HMM = 84485


class _Tok:
    eos_token_id = -1
    additional_stop_token_ids = None

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))

    def decode(self, ids):
        return ""


def _req(max_new=64000, rid="t"):
    sp = SamplingParams(max_new_tokens=max_new)
    sp.normalize(tokenizer=_Tok())
    r = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", [0] * 1000), sampling_params=sp,
            eos_token_ids=frozenset(), vocab_size=250_000)
    r.tokenizer = _Tok()
    r.output_ids = array("q")
    return r


def _coherent(n, seed=1):
    rng = random.Random(seed)
    return [rng.randrange(100, 80000) for _ in range(n)]


def _run(req, ids, step=8, limit=None):
    """Append ``ids`` in steps of ``step`` (the spec accept length) calling update_finish_state; -> output length when it finished."""
    for i in range(0, len(ids), step):
        req.output_ids.extend(ids[i:i + step])
        req.update_finish_state(new_accepted_len=len(ids[i:i + step]))
        if req.finished():
            return len(req.output_ids)
        if limit is not None and len(req.output_ids) >= limit:
            break
    return None


class TestLoopGuard(unittest.TestCase):
    def setUp(self):
        from flliper.srt import feature_effect as fe
        from flliper.srt.managers import loop_guard as lg

        for k in ("FLLIPER_LOOP_GUARD", "FLLIPER_LOOP_GUARD_STOP", "FLLIPER_LOOP_GUARD_STOP_SPAN", "FLLIPER_LOOP_GUARD_MAX_PERIOD",
                  "FLLIPER_LOOP_GUARD_STOP_SPAN_CONTENT"):
            os.environ.pop(k, None)
        fe.reset_for_tests()
        lg._TOKENS.clear()

    def test_the_hmm_loop_ends_the_request_near_the_stop_span(self):
        """RED before: nothing finished the request, it ran to 64000 (boots 145213 / 165056 / 193243)."""
        from flliper.srt.managers.schedule_batch import FINISH_REPETITION

        req = _req()
        start = 3000
        end = _run(req, _coherent(start) + [HMM] * 20000)
        self.assertIsNotNone(end, "the loop was never stopped")
        self.assertIsInstance(req.finished_reason, FINISH_REPETITION)
        self.assertLessEqual(end - start, 2048 + 256 + 16)          # stop span + one check interval + one accept step
        self.assertGreaterEqual(end - start, 2048 - 16)
        j = req.finished_reason.to_json()
        self.assertEqual((j["type"], j["matched"], j["period"]), ("stop", "repetition_loop", 1))

    def test_a_period_two_and_a_period_sixteen_loop_end_too(self):
        for pat in ([510, 198], list(range(300, 316))):
            req = _req()
            end = _run(req, _coherent(1500, seed=len(pat)) + pat * 1500)
            self.assertIsNotNone(end, pat)
            self.assertEqual(req.finished_reason.period, len(pat))

    def test_healthy_text_never_finishes_and_costs_little(self):
        req = _req()
        t0 = time.perf_counter()
        self.assertIsNone(_run(req, _coherent(30000)))
        self.assertLess(time.perf_counter() - t0, 3.0)            # 3750 update_finish_state calls incl. ~117 checks

    def test_a_long_but_shorter_run_or_a_long_period_is_left_alone(self):
        req = _req()
        self.assertIsNone(_run(req, _coherent(2000) + [0] * 1500 + _coherent(500, seed=2)))   # a 1500-token zero run: below the span
        req = _req()
        self.assertIsNone(_run(req, _coherent(2000) + _coherent(40, seed=3) * 120))           # period 40 > 16
        self.assertFalse(req.finished())

    def test_switch_off_does_nothing_and_stop_off_only_counts(self):
        from flliper.srt import feature_effect as fe
        from flliper.srt.managers import loop_guard as lg

        os.environ["FLLIPER_LOOP_GUARD"] = "0"
        self.assertIsNone(_run(_req(), _coherent(500) + [HMM] * 6000))
        os.environ["FLLIPER_LOOP_GUARD"] = "1"
        os.environ["FLLIPER_LOOP_GUARD_STOP"] = "0"
        self.assertIsNone(_run(_req(), _coherent(500) + [HMM] * 6000))
        f = fe._FEATURES[lg.NAME]
        self.assertEqual((f.counters.get("loops"), f.counters.get("unstopped")), (1, 1))
        now = time.monotonic()
        fe._STATE["t0"] = now
        line = [ln for ln in fe.tick(now + 61) if " name=loop-guard " in ln][0]
        self.assertIn(" verdict=IMPL_GAP ", line)

    def test_visible_content_needs_the_longer_span(self):
        """review 68: after </think> a 2048..8191-token exact repetition (zero array, base64 padding) is left alone; 8192 ends it."""
        req = _req()
        req._is_reasoning_over = True
        self.assertIsNone(_run(req, _coherent(1000) + [0] * 6000 + _coherent(500, seed=4)))   # 6000 zeros in an answer: kept
        req = _req()
        req._is_reasoning_over = True
        start = 1000
        end = _run(req, _coherent(start) + [HMM] * 20000)
        self.assertIsNotNone(end)
        self.assertLessEqual(end - start, 8192 + 256 + 16)
        self.assertGreaterEqual(end - start, 8192 - 16)

    def test_ranks_decide_identically(self):
        ids = _coherent(2500) + [HMM] * 5000
        a, b = _req(rid="r0"), _req(rid="r1")
        self.assertEqual(_run(a, ids), _run(b, ids))

    def test_the_effect_line_after_a_stop(self):
        from flliper.srt import feature_effect as fe

        _run(_req(), _coherent(3000) + [HMM] * 20000)
        now = time.monotonic()
        fe._STATE["t0"] = now
        line = [ln for ln in fe.tick(now + 61) if " name=loop-guard " in ln][0]
        kv = dict(t.partition("=")[::2] for t in line.split()[1:])
        self.assertEqual((kv["metric"], kv["verdict"], kv["loops"], kv["stopped"], kv["unstopped"]), ("loop_tokens_past_stop_span", "OK", "1", "1", "0"))
        self.assertEqual((kv["period_max"], kv["token"], kv["target"]), ("1", f"{HMM}x1", "272"))
        self.assertEqual((kv["stopped_reasoning"], kv["stopped_content"]), ("1", "0"))
        self.assertIn(kv["physics"], ("unknown", "0.00"))

    def test_no_loop_no_line(self):
        from flliper.srt import feature_effect as fe

        _run(_req(), _coherent(3000))
        now = time.monotonic()
        fe._STATE["t0"] = now
        self.assertEqual([ln for ln in fe.tick(now + 61) if " name=loop-guard " in ln], [])


if __name__ == "__main__":
    unittest.main()
