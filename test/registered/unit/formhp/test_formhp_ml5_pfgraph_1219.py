# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p2): the Form B host's prefill graph (formhp_pfgraph) on Mistral Large 5 -- the seams, on the CPU.

The standing Mistral server (boot 19.12.) said ``FORMHP-PFGRAPH off: model MistralLarge5ForCausalLM has no Form B prefill-graph
seams (qwen4_exp only) -- prefill runs eagerly``. The runner is not Qwen's: it captures ``layer_model.forward`` per token bucket as
graph segments with eager breaks. What a model owes it:

* a layer model whose ``forward(input_ids, positions, forward_batch, input_embeds)`` is the body (``MistralLarge5TextModel.pool_body``);
* every reader of live state behind a break. Mistral calls the runtime's attention backend itself (GDP state mixer, sparse MQA with
  its indexer): ``formhp_pfgraph.mixer_break`` -- the eager body's own call on the LIVE rows; the MoE window already takes
  ``moe_window_break`` in ``formhp_host_routed``;
* the runner's layer census per decoder layer (``decoder_layers``: 40 blocks, the Form B view has 28).

What a REPLAY does to a chunk is replayed here without a card: the token axis padded to the bucket (garbage ids, slot 0 as the padded
rows' K/V slot, graph-pool garbage in the padded activations), the backend's metadata built from the LIVE batch, the body run with the
STATIC batch -- which carries no track fields under a speculative algorithm. The live rows must be the eager pass's, the state / K/V /
index keys / prefix-tree snapshot the eager pass's, and slot 0 untouched. Real pools, real hybrid backend (the harness of
test_mistral_large_5_1219.TestMistralLarge5RuntimePools).
"""

from __future__ import annotations

import inspect
import os
import sys
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import test_mistral_large_5_1219 as ML5T  # noqa: E402  (the module, not the class: its cases are collected in their own file)

from flliper.srt import formhp_pfgraph as PG  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

rel = ML5T.rel


class TestMl5PrefillGraphSeams(ML5T.TestMistralLarge5RuntimePools):
    # the harness's own cases run in the model's file
    test_prefill_in_chunks_then_decode = None
    test_verify_passes_with_partial_acceptance = None
    test_prefix_snapshot_is_what_another_request_continues_from = None
    test_config_and_pool_shapes = None

    # ---- batches ---------------------------------------------------------------------------------------------------------------
    def _live(self, r, start, n, track=None):
        from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

        ids = self.tokens[r][start: start + n]
        fb = ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=1, input_ids=ids, req_pool_indices=torch.tensor([r]),
                          seq_lens=torch.tensor([start + n]), out_cache_loc=self._slots(r, start, n), seq_lens_sum=n)
        fb.positions = start + torch.arange(n)
        fb.extend_seq_lens, fb.extend_prefix_lens = torch.tensor([n]), torch.tensor([start])
        fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = [n], [start]
        fb.extend_start_loc = torch.tensor([0])
        if track is not None:                              # (tracked sequence length, state slot of the snapshot)
            fb.mamba_track_mask = torch.tensor([True])
            fb.mamba_track_seqlens = torch.tensor([track[0]])
            fb.mamba_track_indices = torch.tensor([track[1]])
            fb.mamba_track_aligned_lens = lambda: ((fb.mamba_track_seqlens - fb.extend_prefix_lens) // 16) * 16
        return fb

    def _static(self, live, bucket):
        """The runner's static batch of a replay: token-axis slots padded to the bucket, lengths and slots the live batch's, NO
        track fields (they are graph slots only without a speculative algorithm; ``carry_live_fields`` never carries them)."""
        from flliper.srt.model_executor.forward_batch_info import ForwardBatch

        n = int(live.input_ids.shape[0])

        def pad(t, fill):
            return torch.cat([t, torch.full((bucket - n,), fill, dtype=t.dtype)])

        fb = ForwardBatch(forward_mode=live.forward_mode, batch_size=1, input_ids=pad(live.input_ids, 5),
                          req_pool_indices=live.req_pool_indices, seq_lens=live.seq_lens,
                          out_cache_loc=pad(live.out_cache_loc, 0), seq_lens_sum=n)
        fb.positions = pad(live.positions, 0)
        fb.extend_seq_lens, fb.extend_prefix_lens = live.extend_seq_lens, live.extend_prefix_lens
        fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = live.extend_seq_lens_cpu, live.extend_prefix_lens_cpu
        fb.extend_start_loc = live.extend_start_loc
        fb.num_token_non_padded_cpu = n
        assert fb.mamba_track_mask is None and fb.mamba_track_seqlens is None
        return fb

    def _eager(self, live):
        from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

        self.backend.init_forward_metadata(live)
        with forward_context(ForwardContext(attn_backend=self.backend)):
            assert not PG.active()
            return self.m32.pool_body(live.input_ids, live.positions, live, None)

    def _replay(self, live, bucket, poison=True):
        """The body as a replay runs it (no card: the segments run as plain torch on the padded rows, the breaks as breaks)."""
        from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

        n = int(live.input_ids.shape[0])
        static = self._static(live, bucket)
        self.backend.init_forward_metadata(live)          # the runner: metadata from the LIVE batch (_prepare_forward_metadata_for_replay)
        ctx = types.SimpleNamespace(forward_batch=static, num_tokens=bucket, raw_num_tokens=n)
        seen = []
        inner = PG._pf_mixer
        PG._BREAKS.pop("_pf_mixer_spy", None)             # the break wrappers are cached by name: this call's spy, not the last one's

        def spy(layer, x, out, state_mixer):
            if poison and n < bucket:
                x[n:] = float("nan")                      # what a graph pool leaves in the padded rows of a segment's output
            seen.append((int(layer.layer_id), bool(state_mixer), tuple(x.shape)))
            return inner(layer, x, out, state_mixer)

        spy.__name__ = "_pf_mixer_spy"
        with mock.patch.object(PG, "_context", lambda: ctx), mock.patch.object(PG, "_pf_mixer", spy), \
                forward_context(ForwardContext(attn_backend=self.backend)), PG.pf_scope(moe_live=False):
            assert PG.active()
            hidden = self.m32.pool_body(static.input_ids, static.positions, static, None)
        PG._BREAKS.pop("_pf_mixer_spy", None)
        # the token-axis views of the static batch are the runner's again after every break
        assert static.out_cache_loc.shape[0] == bucket and static.positions.shape[0] == bucket
        return hidden, seen

    def _req_state(self, r, n):
        c = self.r2t.mamba_pool.mamba_cache
        m = int(self.r2t.req_index_to_mamba_index_mapping[r])
        slots = self.r2t.req_to_token[r, :n].to(torch.int64)
        kv = self.pool.full_kv_pool
        rows = [b[slots].clone() for b in list(kv.k_buffer) + list(kv.v_buffer) + list(self.pool.index_k_buffer_pool)]
        return c.temporal[:, m].clone(), c.conv[0][:, m].clone(), rows

    # ---- the cases -------------------------------------------------------------------------------------------------------------
    def test_the_layer_model_contract(self):
        params = list(inspect.signature(self.m32.pool_body).parameters)
        self.assertEqual(params, ["input_ids", "positions", "forward_batch", "input_embeds"])   # the runner reads input_embeds' index
        self.tokens = self.seqs
        live = self._live(1, 0, 14)
        h = self._eager(live)
        self.assertLess(rel(h, self.ref[1][:14]), 2e-4)   # the body = the pass the serving entry ran block by block

    def test_a_padded_replay_is_the_eager_pass_on_the_live_rows_and_nothing_else(self):
        """Request 1 eager, request 2 (the same tokens) as replays in buckets wider than its chunks: a fresh chunk with a tracked
        prefix, then a chunk on that prefix."""
        self.tokens = {1: self.seqs[1], 2: self.seqs[1]}
        c = self.r2t.mamba_pool.mamba_cache
        kv = self.pool.full_kv_pool
        slot0 = [b[0].clone() for b in list(kv.k_buffer) + list(kv.v_buffer) + list(self.pool.index_k_buffer_pool)]
        blocks = len(self.cfg.blocks)
        # chunk 1: 24 fresh tokens, the prefix tree asks for the state after 21 -> floored to 16
        e1 = self._eager(self._live(1, 0, 24, track=(21, 6)))
        g1, seen = self._replay(self._live(2, 0, 24, track=(21, 7)), 32)
        self.assertEqual(g1.shape[0], 32)
        self.assertLess(rel(g1[:24], e1), 1e-5)
        self.assertLess(rel(e1, self.ref[1][:24]), 2e-4)
        # every block's mixer went through the break, on the bucket's rows, state mixers and attentions told apart
        self.assertEqual([s[0] for s in seen], list(range(blocks)))
        self.assertEqual({s[0] for s in seen if s[1]}, set(self.cfg.gdp_layer_ids))
        self.assertTrue(all(s[2][0] == 32 for s in seen))
        # the prefix tree's snapshot was taken although the static batch carries no track field
        self.assertGreater(float(c.temporal[:, 6].abs().sum()), 0.0)
        self.assertLess(rel(c.temporal[:, 7], c.temporal[:, 6]), 1e-5)
        self.assertLess(rel(c.conv[0][:, 7], c.conv[0][:, 6]), 1e-5)
        # chunk 2: 13 tokens on the 24-token prefix, bucket 16
        e2 = self._eager(self._live(1, 24, 13))
        g2, _ = self._replay(self._live(2, 24, 13), 16)
        self.assertLess(rel(g2[:13], e2), 1e-5)
        self.assertLess(rel(e2, self.ref[1][24:37]), 2e-4)
        # what the passes left: the request's state, its K/V rows and index keys = the eager request's; finite everywhere
        s1, cv1, rows1 = self._req_state(1, 37)
        s2, cv2, rows2 = self._req_state(2, 37)
        self.assertLess(rel(s2, s1), 1e-5)
        self.assertLess(rel(cv2, cv1), 1e-5)
        for a, b in zip(rows2, rows1):
            self.assertTrue(bool(torch.isfinite(a).all()))
            self.assertLess(rel(a, b), 1e-5)
        # the padded rows wrote nowhere: their K/V slot is slot 0
        for was, buf in zip(slot0, list(kv.k_buffer) + list(kv.v_buffer) + list(self.pool.index_k_buffer_pool)):
            self.assertTrue(torch.equal(buf[0], was))
        # and a decode continues from it like from the eager request
        from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

        with forward_context(ForwardContext(attn_backend=self.backend)):
            h = self._pass("DECODE", [1, 2], [37, 37], [1, 1])
        self.assertLess(rel(h[1], h[0]), 1e-5)
        self.assertLess(rel(h[0], self.ref[1][37]), 2e-4)

    def test_the_selftests_slot_snapshot_works_on_the_gdp_state_pool(self):
        """``formhp_pfgraph._SlotState`` (every self-test run starts from the same recurrent state; the build guard writes request
        slot 0 back): through the state pool's own copy API on the GDP shape -- not the PLE-rows fallback of a pool without it."""
        self.tokens = self.seqs
        c = self.r2t.mamba_pool.mamba_cache
        m = int(self.r2t.req_index_to_mamba_index_mapping[1])
        before = (c.temporal[:, m].clone(), c.conv[0][:, m].clone())          # setUp: random content
        st = PG._SlotState(self.r2t, 1, "cpu", self.m32)
        self.assertIsNotNone(st.mp)
        st.start_fresh()                                                      # what a newly admitted request gets
        self.assertEqual(float(c.temporal[:, m].abs().sum()) + float(c.conv[0][:, m].abs().sum()), 0.0)
        self._eager(self._live(1, 0, 16))                                     # the prefix run of the self-test's prefix case
        st.save()
        after_prefix = (c.temporal[:, m].clone(), c.conv[0][:, m].clone())
        self.assertGreater(float(after_prefix[0].abs().sum()), 0.0)
        e1 = self._eager(self._live(1, 16, 9))                                # a run moves the state on ...
        self.assertFalse(torch.equal(c.temporal[:, m], after_prefix[0]))
        st.load()                                                             # ... the next run starts where the prefix ended
        self.assertTrue(torch.equal(c.temporal[:, m], after_prefix[0]) and torch.equal(c.conv[0][:, m], after_prefix[1]))
        e2 = self._eager(self._live(1, 16, 9))
        self.assertTrue(torch.equal(e1, e2))
        st.restore_original()
        self.assertTrue(torch.equal(c.temporal[:, m], before[0]) and torch.equal(c.conv[0][:, m], before[1]))

    def test_a_mixer_that_returns_other_rows_is_refused_by_name(self):
        self.tokens = self.seqs
        live = self._live(1, 0, 10)
        static = self._static(live, 16)
        ctx = types.SimpleNamespace(forward_batch=static, num_tokens=16, raw_num_tokens=10)
        layer = types.SimpleNamespace(layer_id=3)
        backend = types.SimpleNamespace(forward=lambda **kw: torch.zeros(9, 4))
        from flliper.srt.model_executor import forward_context as fc

        with mock.patch.object(PG, "_context", lambda: ctx), mock.patch.object(fc, "get_attn_backend", lambda: backend), \
                PG.pf_scope(moe_live=False):
            with self.assertRaisesRegex(PG.PfGraphRefused, "layer 3 returned"):
                PG.mixer_break(layer, torch.zeros(16, 4), True)
        with mock.patch.object(PG, "_context", lambda: types.SimpleNamespace(forward_batch=None, raw_num_tokens=4)), \
                PG.pf_scope(moe_live=False):
            with self.assertRaisesRegex(PG.PfGraphRefused, "no forward batch"):
                PG.mixer_break(layer, torch.zeros(16, 4), True)

    def test_the_block_takes_the_break_only_inside_the_runners_scope(self):
        """Outside the scope (every eager pass, decode, verify) the block calls the backend as before: one context-variable read."""
        self.tokens = self.seqs
        live = self._live(1, 0, 8)
        with mock.patch.object(PG, "mixer_break", side_effect=AssertionError("an eager pass took the break")):
            self._eager(live)
            with PG.pf_scope(moe_live=False):             # the scope alone is not enough: no piecewise context (a warm-up dummy forward)
                self.assertFalse(PG.active())
                self._eager(self._live(2, 0, 8))


class TestMl5PassScope(TestMl5PrefillGraphSeams):
    """nemochonk-1219 (p5): an EXTEND pass of the Form B host enters the runtime's pass scopes (formhp_pfpool.pass_scope: own pool,
    ledger hold released, the measured price a row; formhp_kvstream.stage_pass_scope) -- the seams of Qwen4ExpModel.forward. Device
    19.12. without them: 0 x 'FORMHP-PFPOOL PASS id=', the chunk fit kept its start price of 0.90 MiB a row."""

    test_the_layer_model_contract = None
    test_a_padded_replay_is_the_eager_pass_on_the_live_rows_and_nothing_else = None
    test_the_selftests_slot_snapshot_works_on_the_gdp_state_pool = None
    test_a_mixer_that_returns_other_rows_is_refused_by_name = None
    test_the_block_takes_the_break_only_inside_the_runners_scope = None

    def _scopes(self, formb=True):
        import contextlib

        from flliper.srt import formhp_kvstream as KS
        from flliper.srt import formhp_pfpool as PP
        from flliper.srt import formhp_worker_forward as FW

        seen = []

        @contextlib.contextmanager
        def pool(rows, eligible):
            seen.append(("pool", int(rows), bool(eligible)))
            yield True
            seen.append(("pool_end",))

        @contextlib.contextmanager
        def stage(active):
            seen.append(("stage", bool(active)))
            yield
            seen.append(("stage_end",))

        return seen, (mock.patch.object(PP, "pass_scope", pool), mock.patch.object(KS, "stage_pass_scope", stage),
                      mock.patch.object(FW, "formhp_active", lambda: formb))

    def test_an_extend_pass_of_the_host_enters_the_scopes_and_nothing_else_does(self):
        self.tokens = {1: self.seqs[1], 2: self.seqs[1]}
        ref = self._eager(self._live(1, 0, 20))           # no Form B in this process: no scope, the pass as before
        seen, patches = self._scopes()
        with patches[0], patches[1], patches[2]:
            got = self._eager(self._live(2, 0, 20))
            self.assertEqual(seen, [("pool", 20, True), ("stage", True), ("stage_end",), ("pool_end",)])
            self.assertTrue(torch.equal(got, ref))        # the scopes change nothing of the pass
            del seen[:]
            self._replay(self._live(2, 20, 9), 16)        # a captured body (the runner's scope): the graph pool, not a pass pool
            self.assertEqual(seen, [])
            from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

            with forward_context(ForwardContext(attn_backend=self.backend)):
                self._pass("DECODE", [1, 2], [20, 29], [1, 1])   # the harness's block loop: decode never goes through the body's scope
            self.assertEqual(seen, [])
        seen, patches = self._scopes(formb=False)
        with patches[0], patches[1], patches[2]:
            self._eager(self._live(1, 20, 5))
        self.assertEqual(seen, [])

    def test_a_pass_that_raises_still_leaves_the_scopes(self):
        self.tokens = self.seqs
        seen, patches = self._scopes()
        live = self._live(1, 0, 6)
        with patches[0], patches[1], patches[2], mock.patch.object(type(self.m32.blocks["0"]), "forward", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self._eager(live)
        self.assertEqual(seen[0], ("pool", 6, True))
        self.assertNotIn(("pool_end",), seen)             # the stand-in scope does not swallow: the real one releases in its finally


    def test_the_pass_hold_leaves_the_ledger_on_every_exit(self):
        """The REAL formhp_pfpool.pass_scope around the body (its pool part and the small-pass watch stood in: they need a card): the
        CHUNK-FIT hold of the pass leaves the VRAM ledger exactly once a pass -- done or raised. Without the seam it never left
        ('FORMHP-VRAMLEDGER OVERBOOKED card=0 ... a hold of 'prefill chunk (FORMHP-CHUNK-FIT need)' made it so', standing boot)."""
        import contextlib

        from flliper.srt import formhp_pfpool as PP
        from flliper.srt import formhp_worker_forward as FW

        self.tokens = self.seqs
        ends, inner = [], []

        @contextlib.contextmanager
        def pool_part(rows, eligible):
            inner.append((int(rows), bool(eligible)))
            yield False

        with mock.patch.object(PP, "_pass_scope_inner", pool_part), mock.patch.object(PP, "_small_window_open", lambda rows: None), \
                mock.patch.object(PP, "_small_window_end", lambda opened, rows: None), \
                mock.patch.object(PP, "_ledger_pass_end", lambda: ends.append(1)), mock.patch.object(PP, "stage_exempt_on", lambda: False), \
                mock.patch.object(FW, "formhp_active", lambda: True):
            self._eager(self._live(1, 0, 12))
            self.assertEqual((inner, ends), ([(12, True)], [1]))
            with mock.patch.object(type(self.m32.blocks["0"]), "forward", side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    self._eager(self._live(2, 0, 7))
            self.assertEqual(ends, [1, 1])                # the raised pass released its hold too
            self._replay(self._live(1, 12, 9), 16)        # a replay books through the graph's price point, not through a pass hold
            self.assertEqual(ends, [1, 1])


class TestMl5GraphCensusAndBlocker(ML5T.CustomTestCase):
    def test_blocker_takes_the_models_declaration(self):
        from flliper.srt import formhp_worker_forward as fw

        rt = types.SimpleNamespace(graph=object())
        fw.install_formhp_host_runtime(rt)
        try:
            with mock.patch.object(torch.cuda, "is_available", lambda: True):
                mr = types.SimpleNamespace(is_draft_worker=False, pp_size=1, model=types.SimpleNamespace(formhp_pfgraph_seams=True))
                self.assertIsNone(PG.pfgraph_blocker(mr))
                mr.model = types.SimpleNamespace(formhp_pfgraph_seams=False)   # Mistral on its own buffers (FLLIPER_ML5_STATE=static)
                self.assertIn("no Form B prefill-graph seams", PG.pfgraph_blocker(mr))
                self.assertIn("formhp_pfgraph_seams", PG.pfgraph_blocker(mr))
                mr.model = type("Qwen4ExpVLForConditionalGeneration", (), {})()   # Qwen needs no declaration
                self.assertIsNone(PG.pfgraph_blocker(mr))
                self.assertIn("pipeline parallel", PG.pfgraph_blocker(types.SimpleNamespace(is_draft_worker=False, pp_size=2, model=mr.model)))
        finally:
            fw.clear_formhp_runtimes()

    def test_the_serving_entry_declares_the_seams_on_the_pools_only(self):
        src = inspect.getsource(M.MistralLarge5ForCausalLM.__init__)
        self.assertIn("self.formhp_pfgraph_seams = self.pool_state", src)
        self.assertIn("self.model.forward = self.model.pool_body", src)
        fwd = inspect.getsource(M.MistralLarge5ForCausalLM.forward)
        self.assertIn("self.model.forward(input_ids, positions, forward_batch, None)", fwd)   # what a replay puts the captured body in place of

    def test_the_runners_census_counts_decoder_layers(self):
        """``ModelRunner.init_prefill_cuda_graph`` refuses a model whose census is shorter than num_hidden_layers ("some layers do
        not apply Standard GQA"): over Mistral's Form B view it counted 0 of 40. The census loop walks ``decoder_layers``."""
        from flliper.srt.configs.mistral_large_5 import FFN_MOE, mistral_large_5_config_from_params

        cfg = mistral_large_5_config_from_params(ML5T.R.small_params())
        model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
        moe_blocks = [int(i) for i in model.block_ids if model.blocks[str(i)].spec.ffn == FFN_MOE]
        M.formb_layer_views(model, moe_blocks, [torch.nn.Identity() for _ in moe_blocks])
        from flliper.srt.model_executor import model_runner as MR

        src = inspect.getsource(MR.ModelRunner.init_prefill_cuda_graph)
        self.assertIn('getattr(layer_model, "decoder_layers", None)', src)
        self.assertIn("for layer in _census_layers:", src)
        # the census rule on the blocks (the loop body's branch for a `mixer` without `attn`): one entry a block
        entries = [None for layer in model.decoder_layers if hasattr(layer, "mixer") and not hasattr(layer.mixer, "attn")]
        self.assertEqual(len(entries), cfg.num_hidden_layers)
        self.assertLess(len([v for v in model.layers if hasattr(v, "mixer")]), cfg.num_hidden_layers)   # the view alone: refused
        init = inspect.getsource(M.MistralLarge5ForCausalLM._init_formb)
        self.assertIn("self.decoder_layers = self.model.decoder_layers", init)   # the census finds `layers` on the serving entry
