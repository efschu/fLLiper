# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p10): the indexer's CARD ms of a Mistral prefill round -- the runtime's own instrument (formhp_qsacard: breaks field
``qsa_card:MS/N`` of FORMHP-PREFILLCLOCK, FEATURE-EFFECT ``qsa-indexer-card`` per prefix band) hung onto the index selection of
``models.mistral_large_5._mqa_pool_attend``. Device 20.12. (ladder boot ncl11, 252 976 tokens): ``PFDENSE layer.mixer_attn`` grew
227 -> 672 ms from 4k to 233k context and the log carried 0 x ``qsa_card`` -- the instrument sat on Qwen's selection only, so the growth
could not be split into selection and attention. CPU only (the real body on the real pools, fake CUDA events)."""

from __future__ import annotations

import os
import sys
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_ml5_pfgraph_1219 as PF  # noqa: E402  (the module: the harness of the real body, its cases stay in their own file)
import test_formhp_qsacard_1110 as QT  # noqa: E402  (the instrument's fake event)

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_qsacard as QC  # noqa: E402
from flliper.srt.layers.attention import sparse_mqa_backend as BE  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class _Card:
    """What ``begin`` reads of the pass's rows on the card (the harness's rows are CPU tensors)."""

    is_cuda = True


class TestMl5IndexerCardClock(PF.TestMl5PrefillGraphSeams):
    test_the_layer_model_contract = None
    test_a_padded_replay_is_the_eager_pass_on_the_live_rows_and_nothing_else = None
    test_the_selftests_slot_snapshot_works_on_the_gdp_state_pool = None
    test_a_mixer_that_returns_other_rows_is_refused_by_name = None
    test_the_block_takes_the_break_only_inside_the_runners_scope = None

    def setUp(self):
        super().setUp()
        fe.reset_for_tests()
        QC.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)
        self.addCleanup(QC.reset_for_tests)
        self.tokens = {1: self.seqs[1], 2: self.seqs[1]}
        self.n_attn = sum(isinstance(self.m32.blocks[str(i)].mixer, M.SparseMQAMixer) for i in self.m32.block_ids)
        self.assertGreaterEqual(self.n_attn, 1)

    def _card(self, capturing=False):
        """The instrument as on the card: fake events, the stream not capturing; ``calls`` = what the model handed to ``begin``."""
        made, calls = [], []
        real = QC.begin

        class Ev(QT.Ev):
            def __init__(self, enable_timing=False):
                super().__init__(done=True, t=float(len(made)))     # event i completes at i ms: every pair is 1 ms
                made.append(self)

        def begin(h, fb=None, n_ctx=0):
            calls.append((tuple(h.shape), fb, int(n_ctx)))
            return real(_Card(), fb, n_ctx)

        ps = (mock.patch.object(torch.cuda, "Event", Ev), mock.patch.object(torch.cuda, "is_available", lambda: True),
              mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: capturing), mock.patch.object(QC, "begin", begin))
        for p in ps:
            p.start()
            self.addCleanup(p.stop)
        return made, calls

    # ---- the pair sits on every selection call of an extend pass ------------------------------------------------------------------
    def test_an_extend_pass_queues_one_pair_a_selection_call_and_names_its_depth(self):
        made, calls = self._card()
        live = self._live(1, 0, 20)
        self._eager(live)
        self.assertEqual(len(calls), self.n_attn)                    # 20 rows fit one call of every attention block
        self.assertTrue(all(fb is live and n == 20 for _s, fb, n in calls))   # the pass's own forward batch, the sequence length
        self.assertEqual(len(QC._Q), self.n_attn)
        self.assertEqual(len(made), 2 * self.n_attn)
        self.assertEqual(QC._CTX[0], 20)
        kind, ev = QC.take(20)
        self.assertEqual((kind, ev), (f"qsa_card:{float(self.n_attn):.1f}/{self.n_attn}", f"qsa_card_ev={self.n_attn}/{self.n_attn}"))
        self.assertEqual((QC._Q, QC._CTX[0]), ([], 0))
        self._eager(self._live(1, 20, 9))                            # the next chunk: the depth is prefix + rows
        self.assertEqual(QC._CTX[0], 29)
        self.assertTrue(all(n == 29 for _s, _fb, n in calls[self.n_attn:]))

    def test_the_calls_of_a_round_are_the_rows_over_the_rows_of_a_call(self):
        _made, calls = self._card()
        for i in self.m32.block_ids:
            mx = self.m32.blocks[str(i)].mixer
            if isinstance(mx, M.SparseMQAMixer):
                old = mx.query_chunk
                self.addCleanup(setattr, mx, "query_chunk", old)
                mx.query_chunk = 4
        self._eager(self._live(1, 0, 18))
        self.assertEqual(len(calls), 5 * self.n_attn)                # 18 rows in calls of 4: the N of qsa_card:MS/N
        self.assertEqual(QC.take(18)[0], f"qsa_card:{5.0 * self.n_attn:.1f}/{5 * self.n_attn}")

    def test_two_requests_of_one_pass_name_the_deeper_one(self):
        _made, calls = self._card()
        self._eager(self._live(1, 0, 30))
        self._eager(self._live(2, 0, 12))
        QC.discard()
        del calls[:]
        from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

        with forward_context(ForwardContext(attn_backend=self.backend)):
            self._pass("EXTEND", [1, 2], [30, 12], [6, 5])
        self.assertEqual(sorted({n for _s, _fb, n in calls}), [17, 36])
        self.assertEqual(len(calls), 2 * self.n_attn)
        self.assertEqual(QC._CTX[0], 36)

    # ---- what is NOT measured ---------------------------------------------------------------------------------------------------
    def test_a_decode_pass_queues_nothing_and_names_no_depth(self):
        made, calls = self._card()
        self._eager(self._live(1, 0, 20))
        QC.discard()
        del made[:], calls[:]
        from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

        with forward_context(ForwardContext(attn_backend=self.backend)):
            self._pass("DECODE", [1], [20], [1])
        self.assertEqual(len(calls), self.n_attn)                    # the model asks, the instrument's own mode gate says no
        self.assertEqual((made, QC._Q, QC._CTX[0]), ([], [], 0))

    def test_a_captured_pass_queues_nothing(self):
        made, _calls = self._card(capturing=True)
        self._eager(self._live(1, 0, 20))
        self.assertEqual((made, QC._Q, QC._CTX[0]), ([], [], 0))

    def test_a_call_without_the_clock_argument_is_not_measured(self):
        _made, calls = self._card()
        real = M.SparseMQAMixer.pool_attend

        def no_clock(mixer, *a, **k):
            k.pop("clock")
            return real(mixer, *a, **k)

        with mock.patch.object(M.SparseMQAMixer, "pool_attend", no_clock):
            self._eager(self._live(1, 0, 20))
        self.assertEqual((calls, QC._Q), ([], []))

    def test_the_switch_off_records_nothing(self):
        made, calls = self._card()
        with mock.patch.dict(os.environ, {QC.ENV: "0"}):
            self._eager(self._live(1, 0, 20))
        self.assertEqual(len(calls), self.n_attn)
        self.assertEqual((made, QC._Q, QC._CTX[0]), ([], [], 0))

    # ---- the pass itself ----------------------------------------------------------------------------------------------------------
    def test_the_pass_is_the_same_with_and_without_the_pairs(self):
        ref = self._eager(self._live(1, 0, 20))                      # CPU rows: begin() says no by itself
        self.assertEqual(QC._Q, [])
        self._card()
        got = self._eager(self._live(2, 0, 20))
        self.assertTrue(QC._Q)
        self.assertTrue(torch.equal(got, ref))

    def test_a_replayed_break_is_measured_with_the_sequence_length_not_the_bucket(self):
        _made, calls = self._card()
        self._eager(self._live(2, 0, 20))
        QC.discard()
        del calls[:]
        self._replay(self._live(2, 20, 9), 16)
        self.assertEqual(len(calls), self.n_attn)
        self.assertTrue(all(n == 29 for _s, _fb, n in calls), calls)  # the live rows' context: 20 + 9, not the page width, not 20 + 16
        self.assertTrue(all(s[0] == 9 for s, _fb, _n in calls), calls)
        self.assertEqual((len(QC._Q), QC._CTX[0]), (self.n_attn, 29))


# ---------------------------------------------------------------------------------------------------------------------------------
# the instrument: the depth a caller names
# ---------------------------------------------------------------------------------------------------------------------------------
class TestTheDepthACallNames(PF.ML5T.CustomTestCase):
    def setUp(self):
        fe.reset_for_tests()
        QC.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)
        self.addCleanup(QC.reset_for_tests)
        for p in (mock.patch.object(torch.cuda, "Event", lambda enable_timing=False: QT.Ev()),
                  mock.patch.object(torch.cuda, "is_available", lambda: True),
                  mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False)):
            p.start()
            self.addCleanup(p.stop)

    def _samples(self):
        with fe._LOCK:
            fe._merge_locked()
        f = fe._FEATURES[QC.NAME]
        return {k: list(v) for k, v in f.samples.items() if v}, dict(f.counters)

    def test_the_deepest_call_of_the_round_is_its_depth(self):
        for n in (61000, 237056, 120000, 0):
            QC.end(QC.begin(_Card(), None, n))
        self.assertEqual(QC._CTX[0], 237056)
        QC._Q[:] = [(QT.Ev(t=0.0), QT.Ev(t=55.6))]
        self.assertEqual(QC.take(4080), ("qsa_card:55.6/1", "qsa_card_ev=1/1"))
        s, c = self._samples()
        band = QC.band_of(237056 - 4080)
        self.assertEqual(s["pfx:" + band], [float(237056 - 4080)])
        self.assertAlmostEqual(s["ms1k:" + band][0], 55.6 / 4.08, places=6)
        self.assertNotIn("noprefix", c)
        self.assertEqual(QC._CTX[0], 0)

    def test_the_staged_extends_depth_still_counts_and_the_deeper_of_the_two_wins(self):
        QC.end(QC.begin(_Card(), None, 50000))
        QC._Q[:] = [(QT.Ev(t=0.0), QT.Ev(t=10.0))]
        QC.take(4000, 180000)                                        # formhp_kvstream.ATT_LAST n_max of a staged extend
        QC.end(QC.begin(_Card(), None, 50000))
        QC._Q[:] = [(QT.Ev(t=0.0), QT.Ev(t=10.0))]
        QC.take(4000, 30000)
        s, _c = self._samples()
        self.assertEqual(sorted(v for k, vs in s.items() if k.startswith("pfx:") for v in vs), [46000.0, 176000.0])

    def test_a_round_without_a_named_depth_is_counted_as_before(self):
        QC.end(QC.begin(_Card()))                                    # Qwen's call: no depth of its own
        QC._Q[:] = [(QT.Ev(t=0.0), QT.Ev(t=10.0))]
        QC.take(4000, 0)
        s, c = self._samples()
        self.assertEqual((s, c.get("noprefix")), ({}, 1))

    def test_a_depth_never_outlives_its_round(self):
        QC.end(QC.begin(_Card(), None, 200000))
        QC.discard()                                                 # layer 0 of the next clocked round
        self.assertEqual((QC._Q, QC._CTX[0]), ([], 0))
        QC.end(QC.begin(_Card(), None, 200000))
        QC._Q[:] = []
        self.assertEqual(QC.take(4000), ("", ""))                    # nothing queued: no field, and the depth is gone with the take
        self.assertEqual(QC._CTX[0], 0)

    def test_a_call_that_is_not_measured_names_no_depth(self):
        self.assertIsNone(QC.begin(torch.zeros(1), None, 99999))     # a CPU tensor
        self.assertIsNone(QC.begin(_Card(), QT._FB(extend=False), 99999))
        QC._Q.extend([(QT.Ev(), QT.Ev())] * QC.CAP)
        self.assertIsNone(QC.begin(_Card(), None, 99999))            # the buffer is full
        self.assertEqual(QC._CTX[0], 0)


# ---------------------------------------------------------------------------------------------------------------------------------
# the place
# ---------------------------------------------------------------------------------------------------------------------------------
class TestThePlace(PF.ML5T.CustomTestCase):
    def _src(self, fn):
        import inspect

        return inspect.getsource(fn)

    def test_the_pair_holds_scores_and_top_k_and_ends_before_the_rows_are_staged(self):
        s = self._src(M._mqa_pool_attend)
        a, z = s.index("_qsacard.begin("), s.index("_qsacard.end(")
        self.assertEqual((s.count("_qsacard.begin("), s.count("_qsacard.end(")), (1, 1))
        inside = s[a:z]
        self.assertEqual(inside.count("dsa_index_scores("), 2)       # both kernels' score calls
        for word in ("index_topk(sc, k_n)", "fast_topk(", "sc.topk(k_n"):
            self.assertIn(word, inside)
        for word in ("stage(rows)", "resolve(rows)", "sparse_attn_rows_triton(", "set_kv_buffer("):
            self.assertNotIn(word, inside)                           # staging, the ring and the attention are not the indexer
        self.assertLess(s.index("for a in (range(r0, r1, step) if buf is None else ())"), a)  # one pair a call, inside the loop over the calls
        # nemochonk-1222 (v100 d1): the persistent buffer's steps (index_request_picks) keep ONE pair a step -- begun before the scores,
        # ended after the top-k, nothing of the staging or the attention inside
        g = self._src(M.index_request_picks)
        self.assertEqual((g.count("_qsacard.begin("), g.count("_qsacard.end(")), (1, 1))
        b, e = g.index("_qsacard.begin("), g.index("_qsacard.end(")
        self.assertLess(b, g.index("dsa_index_scores_tile("))
        self.assertLess(g.index("sdsa_topk_slots("), e)
        for word in ("stage(", "resolve(", "sparse_attn_rows_triton(", "set_kv_buffer("):
            self.assertNotIn(word, g)
        self.assertIn("index_request_picks(", s)

    def test_no_wait_and_no_sync_in_the_place(self):
        s = self._src(M._mqa_pool_attend)
        for word in ("synchronize(", ".item()", "elapsed_time(", ".wait("):
            self.assertNotIn(word, s)

    def test_the_backend_hands_the_pass_on(self):
        self.assertIn("clock=forward_batch", self._src(BE.SparseMqaAttnBackend._forward))

    def test_the_clock_line_takes_the_pairs_for_every_model(self):
        from flliper.srt import formhp_worker_forward as FW

        s = open(FW.__file__).read()
        self.assertEqual(s.count("_qsac.take(int(pclk.tokens)"), 1)   # one take a clocked round, not behind a model name
        self.assertEqual(s.count("_qsac0.discard()"), 1)


if __name__ == "__main__":
    import unittest

    unittest.main()
