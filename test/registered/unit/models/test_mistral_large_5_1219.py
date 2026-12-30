"""Mistral Large 5 (NemoChonk) text stack against the plain reference ``nc_ref.py`` (the "Orakel") on small random models.

Every building block of ``flliper.srt.models.mistral_large_5`` is fed the reference's inputs and must give the
reference's outputs: float32 modules against the reference without rounding (tight), bfloat16 modules against the
reference with its rounding points (loose -- the CPU's bf16 GEMM rounds differently from a card's).

The checkpoint plan (every tensor assigned, none left, no weights read) runs on a checkpoint-shaped random header here and,
when ``NEMOCHONK_HEADER_DIR`` (the 4 safetensors JSON headers) or ``NEMOCHONK_MODEL_DIR`` is set, on the real one.

CPU, no weights, < 1 GiB.
"""
import glob
import json
import os
import struct
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import (KIND_FP8_SCALE, KIND_MTP, KIND_PARAM, KIND_VISION,  # noqa: E402
                                                 map_checkpoint_name, mistral_large_5_config_dict,
                                                 mistral_large_5_config_from_params, parse_hybrid_layer_pattern)
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def build(params, weights, dtype):
    cfg = mistral_large_5_config_from_params(params)
    model = M.MistralLarge5TextModel(cfg, dtype=dtype)
    counts = M.load_checkpoint(model, weights.items())
    return cfg, model, counts


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


class TestMistralLarge5Blocks(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        cls.params = R.small_params()
        cls.rcfg = R.Cfg.from_params(cls.params)
        cls.w = R.random_weights(cls.params, seed=11)
        cls.get = cls.w.__getitem__
        cls.cfg, cls.m32, cls.counts = build(cls.params, cls.w, torch.float32)
        _, cls.m16, _ = build(cls.params, cls.w, torch.bfloat16)
        cls.ids = torch.randint(0, cls.rcfg.vocab_size, (23,))
        # the reference's per-block traces
        cls.tr32, cls.tr16 = {}, {}
        cls.ref32 = R.forward(R.P("fp32"), cls.rcfg, cls.get, cls.ids,
                              on_block=lambda i, s, tr: cls.tr32.__setitem__(i, (s.clone(), tr)))
        cls.ref16 = R.forward(R.P("bf16"), cls.rcfg, cls.get, cls.ids,
                              on_block=lambda i, s, tr: cls.tr16.__setitem__(i, (s.clone(), tr)))

    def test_00_loader_fills_every_parameter(self):
        n_params = sum(1 for _ in self.m32.named_parameters())
        self.assertEqual(self.counts["loaded"], len(self.w))
        self.assertGreater(n_params, 0)
        self.assertEqual(self.counts[KIND_MTP] + self.counts[KIND_VISION] + self.counts["skipped_other_block"], 0)

    def test_01_pattern(self):
        b = parse_hybrid_layer_pattern(NANO_PATTERN)
        self.assertEqual(len(b), 40)
        self.assertEqual([x.idx for x in b if x.mixer == "attn"], [3, 7, 12, 17, 22, 27, 32, 36])
        self.assertEqual([x.idx for x in b if x.ffn == "dense"], [0, 1, 38, 39])
        self.assertEqual(sum(x.ffn == "moe" for x in b), 28)
        self.assertEqual(sum(x.ffn == "none" for x in b), 8)
        self.assertEqual([(x.mixer_sub, x.ffn_sub) for x in R.parse_pattern(NANO_PATTERN)],
                         [(x.mixer_sublayer, x.ffn_sublayer) for x in b])
        for bad in ("-M", "ME-", "MEE", "MX"):
            with self.assertRaises(ValueError):
                parse_hybrid_layer_pattern(bad)

    def test_02_mxfp4_decode(self):
        pk, sc = R.mxfp4_quant(torch.randn(8, 64))
        self.assertTrue(torch.equal(M.mxfp4_decode(pk, sc, torch.float32), R.mxfp4_dequant(pk, sc)))
        # stacked experts and bfloat16: exact
        self.assertTrue(torch.equal(M.mxfp4_decode(pk[None], sc[None], torch.bfloat16)[0].float(), R.mxfp4_dequant(pk, sc)))
        t = M.mxfp4_decode(torch.full((1, 16), 0x9B, dtype=torch.uint8), torch.tensor([[128]], dtype=torch.uint8), torch.float32)
        self.assertEqual((t[0, 0].item(), t[0, 1].item()), (-3.0, -1.0))      # low nibble first; 2^(128 - 127)

    def test_03_clamped_relu2_rounding_points(self):
        x = (torch.randn(4096) * 12).to(torch.bfloat16)
        for rb in (True, False):
            want = R.clamped_relu2(R.P("bf16"), x.float(), 16.0, rb)
            self.assertTrue(torch.equal(M.clamped_relu2(x, 16.0, rb).float(), want), f"round_before_square={rb}")
        a, b = M.clamped_relu2(x, 16.0, True), M.clamped_relu2(x, 16.0, False)
        self.assertFalse(torch.equal(a, b), "the two rounding points must differ somewhere, else the test is blind")
        self.assertLessEqual(M.clamped_relu2(x, 16.0, False).max().item(), 256.0)

    def test_04_wide_connection(self):
        blk = self.m32.blocks["0"]
        s = torch.randn(5, 3, self.cfg.hidden_size)
        upd = torch.randn(5, self.cfg.hidden_size)
        p = R.P("fp32")
        self.assertLess(rel(blk.mixer_conn.read(s), R.wide_read(p, s, self.get("layers.0.attention_connection.reader.read_logit"))), 1e-6)
        want = R.wide_write(p, s, upd, self.get("layers.0.attention_connection.writer.write_logit"),
                            self.get("layers.0.attention_connection.writer.discount.retention_logit"), self.rcfg.max_forget)
        self.assertLess(rel(blk.mixer_conn.write(s, upd), want), 1e-6)

    def _mixer_case(self, kind):
        return next(b for b in self.rcfg.blocks if b.mixer == kind)

    def test_05_gdp_mixer_fp32(self):
        b = self._mixer_case("gdp")
        x = self.tr32[b.idx][1]["mixer_in"]
        got = self.m32.blocks[str(b.idx)].mixer(x)
        self.assertLess(rel(got, self.tr32[b.idx][1]["mixer_out"]), 2e-5)

    def test_06_gdp_state_continues(self):
        b = self._mixer_case("gdp")
        mixer = self.m32.blocks[str(b.idx)].mixer
        x = self.tr32[b.idx][1]["mixer_in"]
        st = {}
        parts = [mixer(x[:9], st)] + [mixer(x[i:i + 1], st) for i in range(9, x.shape[0])]
        self.assertLess(rel(torch.cat(parts), mixer(x)), 2e-5)
        self.assertEqual(tuple(st["S"].shape), self.cfg.gdp_state_shape)
        self.assertEqual(st["S"].dtype, torch.float32)
        # the reference's state after the same tokens
        rst = {}
        R.gdp_mixer(R.P("fp32"), self.rcfg, self.get, f"layers.{b.mixer_sub}.", x, rst)
        self.assertLess(rel(st["S"], rst["S"]), 2e-5)

    def test_07_gdp_expansion_is_the_naive_rule(self):
        t, h, r, kd, vd = 31, 4, 3, 8, 4
        q, k, v = torch.randn(t, h, kd), torch.randn(t, h, r, kd), torch.randn(t, h, r, vd)
        g, beta = -torch.rand(t, h), torch.rand(t, h, r)
        s0 = torch.randn(h, vd, kd) * 0.1
        o_ref, s_ref = R.gdp_recurrence_naive(q, k, v, g, beta, s0)
        o, s = M.delta_rule_torch(*M.gdp_expand(q, k, v, g, beta), s0)
        self.assertLess((o.unflatten(0, (t, r))[:, -1] - o_ref).abs().max().item(), 1e-5)
        self.assertLess((s - s_ref).abs().max().item(), 1e-5)

    def test_07b_monotone_chunk_cumsum(self):
        """the chunk-local cumulative decay of an expanded sequence: equal on the steps that add nothing, the float64
        sum elsewhere, restarting at every 64th step"""
        t, h, r = 300, 5, 3
        g = -torch.rand(t, h) * 0.3
        g[17] = 0.0                                                   # a token without decay
        eg = torch.zeros(t, r, h)
        eg[:, 0] = g
        eg = eg.flatten(0, 1)
        got = M.monotone_chunk_cumsum(eg)
        want = torch.empty_like(got, dtype=torch.float64)
        for s0 in range(0, t * r, 64):
            want[s0:s0 + 64] = torch.cumsum(eg[s0:s0 + 64].double(), 0)
        self.assertLess((got.double() - want).abs().max().item(), 1e-6)
        steps = torch.arange(t * r)
        same_chunk = (steps[1:] // 64) == (steps[:-1] // 64)
        no_decay = (eg[1:] == 0).all(-1)
        self.assertTrue(torch.equal(got[1:][same_chunk & no_decay], got[:-1][same_chunk & no_decay]))
        self.assertTrue((got[1:][same_chunk] <= got[:-1][same_chunk]).all())      # never rises inside a chunk
        self.assertTrue(torch.equal(got[::64][:, 0] == 0, (eg[::64][:, 0] == 0)))    # a chunk starts from its own first step
        # a plain float32 prefix scan is the thing this replaces: equal inputs, and (on some backends) unequal neighbours
        self.assertEqual(M.monotone_chunk_cumsum(torch.zeros(10, 2)).abs().max().item(), 0.0)

    def test_08_sparse_mqa_fp32_dense_and_topk(self):
        b = self._mixer_case("attn")
        x = self.tr32[b.idx][1]["mixer_in"]
        self.assertGreater(x.shape[0], self.cfg.index_topk, "the case must exceed top-k, else the selection is not tested")
        mixer = self.m32.blocks[str(b.idx)].mixer
        self.assertLess(rel(mixer(x), self.tr32[b.idx][1]["mixer_out"]), 2e-5)
        # below top-k: every causal key
        self.assertLess(rel(mixer(x[:6]), self.tr32[b.idx][1]["mixer_out"][:6]), 2e-5)
        # carried K/V rows + one query per call
        st = {}
        parts = [mixer(x[:5], st)] + [mixer(x[i:i + 1], st) for i in range(5, x.shape[0])]
        self.assertLess(rel(torch.cat(parts), self.tr32[b.idx][1]["mixer_out"]), 2e-5)
        # query chunking does not change the result
        old, mixer.query_chunk = mixer.query_chunk, 4
        try:
            self.assertLess(rel(mixer(x), self.tr32[b.idx][1]["mixer_out"]), 2e-5)
        finally:
            mixer.query_chunk = old

    def test_09_dense_ffn_and_moe_fp32(self):
        for b in self.rcfg.blocks:
            tr = self.tr32[b.idx][1]
            blk = self.m32.blocks[str(b.idx)]
            if b.ffn == "dense":
                self.assertLess(rel(blk.mlp(tr["ffn_in"]), tr["ffn_out"]), 2e-5, f"dense block {b.idx}")
            elif b.ffn == "moe":
                # the shortcut is the read at the block START: recompute it from the streams before the block
                before = self.tr32[b.idx - 1][0]
                p = R.P("fp32")
                f = f"layers.{b.ffn_ckpt}."
                shortcut = R.rms_norm(p, R.wide_read(p, before, self.get(f + "shortcut_moe_reader.read_logit")),
                                      self.get(f + "shortcut_moe_pre_norm.weight"), self.rcfg.norm_eps)
                got = blk.moe(shortcut, tr["ffn_in"])
                self.assertTrue(torch.equal(blk.moe.last_route[0].sort(-1).values, tr["router_ids"].sort(-1).values),
                                f"router ids of block {b.idx}")
                self.assertLess(rel(got, tr["ffn_out"]), 2e-5, f"moe block {b.idx}")

    def test_10_router_bias_moves_the_choice_not_the_weight(self):
        b = next(b for b in self.rcfg.blocks if b.ffn == "moe")
        moe = self.m32.blocks[str(b.idx)].moe
        x = torch.randn(7, self.cfg.hidden_size)
        ids, w = moe.route(x)
        self.assertTrue(torch.allclose(w.sum(-1), torch.full((7,), self.cfg.routed_scaling_factor), atol=1e-5))
        saved = moe.router_biases.data.clone()
        try:
            moe.router_biases.data.zero_()
            moe.router_biases.data[5] = 10.0                       # score space: sigmoid <= 1, so expert 5 always wins
            ids2, w2 = moe.route(x)
            self.assertTrue((ids2 == 5).any(-1).all())
            sc = torch.sigmoid(torch.nn.functional.linear(x, moe.gate))
            sel = sc.gather(1, ids2)
            self.assertTrue(torch.allclose(w2, sel / sel.sum(-1, keepdim=True) * self.cfg.routed_scaling_factor, atol=1e-5))
        finally:
            moe.router_biases.data.copy_(saved)

    def test_11_every_block_fp32(self):
        for b in self.rcfg.blocks:
            before = self.tr32[b.idx - 1][0]
            got = self.m32.blocks[str(b.idx)](before)
            self.assertLess(rel(got, self.tr32[b.idx][0]), 2e-5, f"block {b.idx} ({b.mixer}/{b.ffn})")

    def test_12_model_fp32_logits(self):
        hidden, logits = self.m32(self.ids)
        self.assertLess(rel(hidden, self.ref32[0]), 5e-4)
        self.assertLess(rel(logits, self.ref32[1]), 5e-4)
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.equal(logits.argmax(-1), self.ref32[1].argmax(-1)))

    def test_13_prefill_then_decode_is_one_prefill(self):
        st = self.m32.new_state()
        outs = [self.m32(self.ids[:10], st)[1]] + [self.m32(self.ids[i:i + 1], st)[1] for i in range(10, len(self.ids))]
        full = self.m32(self.ids)[1]
        self.assertLess(rel(torch.cat(outs), full), 5e-4)

    def test_14_every_block_bf16(self):
        worst = 0.0
        for b in self.rcfg.blocks:
            before = self.tr16[b.idx - 1][0].to(torch.bfloat16)
            got = self.m16.blocks[str(b.idx)](before)
            r = rel(got, self.tr16[b.idx][0])
            worst = max(worst, r)
            self.assertLess(r, 1e-3, f"block {b.idx} ({b.mixer}/{b.ffn}) bf16")
        hidden, logits = self.m16(self.ids)
        print(f"\n[ml5] bf16 module against bf16 reference: worst block rel {worst:.2e}, logits rel "
              f"{rel(logits, self.ref16[1]):.2e}, top1 equal "
              f"{(logits.argmax(-1) == self.ref16[1].argmax(-1)).float().mean().item():.3f}")

    def test_15_partial_model_loads_its_blocks_only(self):
        cfg = mistral_large_5_config_from_params(self.params)
        part = M.MistralLarge5TextModel(cfg, dtype=torch.float32, first_block=1, last_block=3, with_embed=False,
                                        with_head=False)
        counts = M.load_checkpoint(part, self.w.items())
        self.assertGreater(counts["skipped_other_block"], 0)
        before = self.tr32[0][0]
        got = part.run_blocks(before)
        self.assertLess(rel(got, self.tr32[3][0]), 5e-5)


    def test_16_expert_device_plan(self):
        nano = mistral_large_5_config_from_params(json.load(open(os.path.join(os.path.dirname(__file__), "nc_ref_nano_params.json"))))
        # one MoE block of NemoChonk-Nano: 512 x (4096 x 384 + 4096 x 24 + 768 x 2048 + 768 x 128) bytes = 1632 MiB
        plan = M.plan_expert_devices(nano, {"cuda:1": 18756, "cuda:2": 18756, "cuda:0": 16000})
        self.assertEqual(len(plan), 28)
        per = {d: sum(1 for v in plan.values() if v == d) for d in ("cuda:0", "cuda:1", "cuda:2")}
        self.assertEqual(per, {"cuda:1": 11, "cuda:2": 11, "cuda:0": 6})
        with self.assertRaises(ValueError) as cm:
            M.plan_expert_devices(nano, {"cuda:1": 18756, "cuda:2": 18756})
        self.assertIn("fit no device", str(cm.exception))
        # placing experts elsewhere does not change the result (same device here: the move is the code path)
        b = next(b for b in self.rcfg.blocks if b.ffn == "moe")
        M.place_experts(self.m32, {b.idx: torch.device("cpu")})
        self.assertLess(rel(self.m32.blocks[str(b.idx)](self.tr32[b.idx - 1][0]), self.tr32[b.idx][0]), 2e-5)


    def test_17_marlin_activation_is_the_routed_experts_activation(self):
        from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import clamped_relu2_rounded

        x = (torch.randn(8192) * 10).to(torch.bfloat16)
        self.assertTrue(torch.equal(clamped_relu2_rounded(x, 16.0), M.clamped_relu2(x, 16.0, True)))
        self.assertTrue(torch.equal(clamped_relu2_rounded(x, 16.0).float(), R.clamped_relu2(R.P("bf16"), x.float(), 16.0, True)))


class TestMistralLarge5VerifyPass(CustomTestCase):
    """Speculative decoding on the static per-slot state (nemochonk-1219, MTP): verify passes of W tokens with partial
    acceptance leave what a token-by-token decode leaves; the MTP head's rows by position equal its sequence form."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        torch.set_num_threads(2)
        cls.params = R.small_params()
        cls.w = R.random_weights(cls.params, seed=11)
        cls.cfg, cls.m32, _ = build(cls.params, cls.w, torch.float32)
        cls.vocab = R.Cfg.from_params(cls.params).vocab_size

    def test_verify_passes_with_partial_acceptance(self):
        model, W, n0 = self.m32, 4, 9
        seqs = {1: torch.randint(0, self.vocab, (44,)), 2: torch.randint(0, self.vocab, (44,))}
        ref = {s: model(ids, model.new_state())[0] for s, ids in seqs.items()}            # final-normed hidden, sequence form
        ss = M.SlotState(model, ctx=64, device=torch.device("cpu"), spec_w=W)
        ss.ensure(3)
        for s, ids in seqs.items():                                                        # prefill through the sequence form
            state = ss.dicts(s)
            model.run_blocks(model.embed(ids[:n0]), state)
            ss.store(s, state, n0)
        slots = torch.tensor([1, 2])
        pos = {1: n0, 2: n0}
        accepts = {1: [1, 3, 4, 2, 1, 4, 3, 2], 2: [4, 1, 2, 4, 3, 1, 1, 4]}
        checked = 0
        for rnd in range(8):
            toks, prow = [], []
            for s in (1, 2):
                a = accepts[s][rnd]
                t = seqs[s][pos[s]: pos[s] + W].clone()
                t[a:] = (t[a:] + 7) % self.vocab                                            # the rejected drafts: wrong tokens
                toks.append(t)
                prow.append(pos[s] + torch.arange(W))
            p = torch.stack(prow)
            acc = (p[:, 0] - ss.lens.index_select(0, slots)).clamp(0, W)
            ss.lens.index_copy_(0, slots, p[:, 0])
            verify = (acc, W, slots.repeat_interleave(W), p.reshape(-1))
            streams = model.embed(torch.cat(toks))
            for i in model.block_ids:
                streams = model.blocks[str(i)](streams, slot_state=ss, slots=slots, block=i, verify=verify)
            hidden = model.final_hidden(streams).reshape(2, W, -1)
            for b, s in enumerate((1, 2)):
                a = accepts[s][rnd]
                self.assertLess(rel(hidden[b, :a], ref[s][pos[s]: pos[s] + a]), 2e-4, f"round {rnd} slot {s} accepted rows")
                checked += a
                pos[s] += a
        self.assertGreater(checked, 30)

    def test_mtp_head_rows_by_position(self):
        cfg = self.cfg
        head = M.MistralLarge5MTPHead(cfg, torch.float32)
        g = torch.Generator().manual_seed(5)
        for n, p_ in head.named_parameters():
            if p_.dtype == torch.uint8:
                p_.data.copy_(torch.randint(0, 256, p_.shape, generator=g, dtype=torch.uint8) if "packed" in n
                              else torch.randint(118, 124, p_.shape, generator=g, dtype=torch.uint8))
            else:
                p_.data.copy_(torch.randn(p_.shape, generator=g) * (1.0 if p_.dim() == 1 else p_.shape[-1] ** -0.5))
        t_n, d = 21, cfg.hidden_size
        emb, hid = torch.randn(t_n, d, generator=g), torch.randn(t_n, d, generator=g)
        seq = head(emb, hid, {})                                                           # the sequence form
        ctx, slot = 32, 2
        kv = torch.zeros(3 * ctx, 2 * head.mixer.hd)
        ik = torch.zeros(3 * ctx, head.mixer.indexer.dim)
        slots = torch.tensor([slot])
        outs = []
        for a, b in ((0, 1), (1, 5), (5, 6), (6, 12), (12, 21)):                           # one row, and chains of several rows
            n = b - a
            x0 = head.fuse(emb[a:b], hid[a:b])
            pos_t, slots_t = torch.arange(a, b), slots.repeat_interleave(n)
            outs.append(head.layer(x0, lambda x: head.mixer.decode_step(x, kv, ik, pos_t, slots_t, ctx)))
        self.assertLess(rel(torch.cat(outs), seq), 2e-4)
        # a speculative row behind the sequence's end does not disturb the rows before it
        x0 = head.fuse(emb[3:4], hid[3:4])
        again = head.layer(x0, lambda x: head.mixer.decode_step(x, kv, ik, torch.tensor([3]), slots, ctx))
        self.assertLess(rel(again, seq[3:4]), 2e-4)

    def test_mtp_names(self):
        from flliper.srt.configs.mistral_large_5 import map_mtp_name

        self.assertEqual(map_mtp_name("mtp_linear.weight").target, "proj")
        self.assertEqual(map_mtp_name("mtp_layers.0.attention.indexer.wq_b.weight").target, "mixer.indexer.wq")
        a = map_mtp_name("mtp_layers.0.experts.17.w2.weight_scale")
        self.assertEqual((a.target, a.expert), ("moe.experts_w2_scale", 17))
        self.assertEqual(map_mtp_name("mtp_layers.0.shared_experts.w1.qscale_weight").kind, KIND_FP8_SCALE)
        with self.assertRaises(KeyError):
            map_mtp_name("mtp_layers.1.attention.wq.weight")


class TestStateDefaultAndLaunchWords(unittest.TestCase):
    """nemochonk-1219 (s4e): the runtime's pools are the default home of the sequence state, and the launch names the
    attention backend that goes with them (or refuses another one by name)."""

    def _args(self, **kw):
        from types import SimpleNamespace

        base = dict(attention_backend=None, prefill_attention_backend=None, decode_attention_backend=None)
        base.update(kw)
        sa = SimpleNamespace(**base)
        sa.is_attention_backend_not_set = lambda: (sa.attention_backend is None and sa.prefill_attention_backend is None
                                                   and sa.decode_attention_backend is None)
        return sa

    def test_pool_is_the_default(self):
        from unittest import mock

        from flliper.srt.configs import mistral_large_5 as c

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(c.STATE_ENV, None)
            self.assertEqual(c.state_mode(), "pool")
            os.environ[c.STATE_ENV] = "static"
            self.assertEqual(c.state_mode(), "static")
            os.environ[c.STATE_ENV] = "nonsense"
            with self.assertRaises(ValueError):
                c.state_mode()

    def test_the_launch_picks_or_refuses_the_backend(self):
        from unittest import mock

        from flliper.srt.arg_groups import overrides as o
        from flliper.srt.configs import mistral_large_5 as c

        self.assertIn(o._mistral_large_5_overrides, o._MODEL_OVERRIDE_FNS.get("MistralLarge5ForCausalLM", ()))
        with mock.patch.dict(os.environ, {c.STATE_ENV: "pool"}):
            self.assertEqual(o._mistral_large_5_overrides(self._args(), None), {"attention_backend": "sparse_mqa"})
            self.assertEqual(o._mistral_large_5_overrides(self._args(attention_backend="sparse_mqa"), None), {})
            with self.assertRaises(ValueError) as cm:
                o._mistral_large_5_overrides(self._args(attention_backend="triton"), None)
            self.assertIn("sparse_mqa", str(cm.exception))
        with mock.patch.dict(os.environ, {c.STATE_ENV: "static"}):
            self.assertEqual(o._mistral_large_5_overrides(self._args(attention_backend="triton"), None), {})


class TestLauncherReadsParamsJson(unittest.TestCase):
    """nemochonk-1219 (k1): the pdflip launcher (the launch chain of the serving rig: group D, K/V ladder, hierarchy) reads a
    Mistral-format checkpoint -- ``params.json``, no ``config.json`` -- through the config the server itself builds."""

    def test_declared_view_and_launcher_readers(self):
        import json
        import tempfile

        hdr = "/srv/flliper/work/nemochonk-1219/hdr/mistralai_NemoChonk-Nano-95B-A7B-Preview.params.json"
        if not os.path.isfile(hdr):
            self.skipTest("the checkpoint's params.json is not on this box")
        from flliper.srt.configs import mistral_large_5 as c
        from flliper.srt.pdflip import form, launcher

        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "params.json"), "w") as fh:
                json.dump(json.load(open(hdr)), fh)
            v = c.declared_config_view(d)
            self.assertEqual(v["num_hidden_layers"], 40)
            self.assertEqual(v["num_experts"], 512)
            self.assertEqual(v["layer_types"].count("full_attention"), 8)
            self.assertEqual(len(v["layer_types"]), 40)
            self.assertEqual(form.checkpoint_arch(d)[0], "moe")
            self.assertEqual(os.path.basename(launcher.model_config_path(d)), "params.json")
            self.assertEqual(launcher._model_config(d)["num_hidden_layers"], 40)
            self.assertEqual(launcher.model_num_layers(d), 40)
            self.assertEqual(sum(launcher.model_layer_kinds(d)), 8)
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(c.declared_config_view(d))
            with self.assertRaises(FileNotFoundError):
                launcher.model_config_path(d)
            with open(os.path.join(d, "params.json"), "w") as fh:
                json.dump({"dim": 8}, fh)                      # a params.json of another architecture: not ours
            self.assertIsNone(c.declared_config_view(d))
            with self.assertRaises(FileNotFoundError):
                launcher.model_config_path(d)


class TestIndexTopkTiled(unittest.TestCase):
    """nemochonk-1219 (s4e): ``index_topk`` -- the exact top-k of the indexer's scores in two stages (tile maxima, then the keys of
    the k best tiles) returns the set ``topk`` returns."""

    def _check(self, n, k, t=5, seed=0, causal=True):
        from flliper.srt.models import mistral_large_5 as m

        g = torch.Generator().manual_seed(seed)
        sc = torch.randn(t, n, generator=g)
        pos = torch.randint(0, n, (t,), generator=g)
        pos[0], pos[-1] = n - 1, max(0, k // 3)             # the full row and a row with fewer than k causal keys
        if causal:
            sc = sc.masked_fill(torch.arange(n)[None, :] > pos[:, None], float("-inf"))
        got = m.index_topk(sc, k)
        ref = sc.topk(min(k, n), dim=-1).indices
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertLess(int(got.max()), n)
        for r in range(t):
            p = int(pos[r]) if causal else n - 1
            a = sorted(int(x) for x in got[r].tolist() if x <= p)
            b = sorted(int(x) for x in ref[r].tolist() if x <= p)
            self.assertEqual(a, b, f"row {r} n={n} k={k} pos={p}")
            self.assertEqual(len(set(a)), len(a))

    def test_two_stages_return_the_exact_set(self):
        from flliper.srt.models import mistral_large_5 as m

        self.assertGreater(m.INDEX_TOPK_TILED_FROM, 0)
        for n, k in ((4096, 32), (4099, 32), (8192, 16), (70000, 64), (1 << 15, 8), (2053, 32)):
            self.assertGreaterEqual(n, m.INDEX_TOPK_TILED_FROM * k)
            self._check(n, k, seed=n)
            self._check(n, k, seed=n + 1, causal=False)

    def test_below_the_threshold_it_is_one_topk(self):
        self._check(1000, 32)
        self._check(20, 32)

    def test_the_tile_follows_the_keys_a_pick(self):
        import math

        for n, k, want in ((1 << 20, 2048, 16), (262144, 2048, 8), (524288, 2048, 16), (2 << 20, 2048, 32), (131072, 2048, 8)):
            self.assertEqual(1 << max(1, int(math.log2(math.sqrt(n / k)))), want)


class TestMistralLarge5RuntimePools(CustomTestCase):
    """nemochonk-1219 (s4): the sequence state in the RUNTIME's pools -- K/V rows + token-exact indexer keys in the hybrid K/V
    pool (by the slots of the page table), the GDP state in the state pool (by state slot) -- through the runtime's hybrid
    attention backend (``HybridLinearAttnBackend`` of ``SparseMqaAttnBackend`` + ``GDPAttnBackend``). Prefill in chunks with a
    prefix, decode steps and verify passes with partial acceptance (committed the way the runtime commits: the accepted step's
    intermediate state and conv window into the slot) leave what the sequence form computes."""

    W, CTX = 4, 96

    @classmethod
    def _full_pool_class(cls):
        return None                                       # the K / V rows whole in the pool (the stock MHA pool)

    @classmethod
    def setUpClass(cls):
        import dataclasses
        import types

        from flliper.srt.configs.mamba_utils import Mamba2StateDType
        from flliper.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
        from flliper.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
        from flliper.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend
        from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

        torch.manual_seed(5)
        torch.set_num_threads(2)
        cls.params = R.small_params()
        cls.w = R.random_weights(cls.params, seed=11)
        cls.cfg, cls.m32, _ = build(cls.params, cls.w, torch.float32)
        cls.vocab = R.Cfg.from_params(cls.params).vocab_size
        cfg = cls.cfg
        cp = dataclasses.replace(cfg.mamba2_cache_params, dtype=Mamba2StateDType(conv=torch.float32, temporal=torch.float32))
        cls.r2t = HybridReqToTokenPool(
            size=4, mamba_size=8, mamba_spec_state_size=4, max_context_len=cls.CTX, device="cpu", enable_memory_saver=False,
            cache_params=cp, mamba_layer_ids=cfg.gdp_layer_ids, enable_mamba_extra_buffer=False,
            speculative_num_draft_tokens=cls.W, speculative_eagle_topk=1)
        cls.pool = SparseMqaTokenToKVPool(
            sparse_mqa_index_head_dim=cfg.index_head_dim, size=512, dtype=torch.float32, page_size=1, head_num=1,
            head_dim=cfg.head_dim, full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu",
            mamba_pool=cls.r2t.mamba_pool, full_kv_pool_class=cls._full_pool_class())
        runner = types.SimpleNamespace(
            device="cpu", server_args=types.SimpleNamespace(speculative_eagle_topk=1, enable_unified_memory=False),
            is_draft_worker=False, req_to_token_pool=cls.r2t, token_to_kv_pool=cls.pool)
        cls.backend = HybridLinearAttnBackend(SparseMqaAttnBackend(runner), GDPAttnBackend(runner), cfg.full_attention_layer_ids)

    def setUp(self):
        # request slot r: state slot r + 3, K/V slots 100 r + 7 + position (scattered on purpose: nothing may assume slot = position)
        self.reqs = (1, 2)
        for r in self.reqs:
            self.r2t.req_index_to_mamba_index_mapping[r] = r + 3
            self.r2t.req_to_token[r] = 100 * r + 7 + torch.arange(self.CTX, dtype=self.r2t.req_to_token.dtype)
        c = self.r2t.mamba_pool.mamba_cache
        c.temporal.normal_()                              # a slot's old content must not matter to a fresh request
        c.conv[0].normal_()
        self.seqs = {r: self._tie_free_sequence(60) for r in self.reqs}
        self.ref = {r: self.m32(ids, self.m32.new_state())[0] for r, ids in self.seqs.items()}

    def _tie_free_sequence(self, n):
        """Random tokens whose indexer scores have NO exact tie at the top-k boundary in any attention block: with the small
        model's 8 keys of 8 values several rows score exactly 0.0 (all ReLUs off), and which of equal scores a top-k takes is
        not defined -- the sequence form and a step form may then read different rows (found 19.12.: 4 rows tied at 0.0 on rank
        8 at one position). The real model picks 2048 of >= 2048 rows far above zero."""
        model = self.m32
        for _ in range(200):
            ids = torch.randint(0, self.vocab, (n,))
            streams, state, tie = model.embed(ids), model.new_state(), False
            for i in model.block_ids:
                blk = model.blocks[str(i)]
                if isinstance(blk.mixer, M.SparseMQAMixer):
                    x = blk.mixer_conn.read_norm(streams, blk.input_norm, blk.eps, streams.dtype)
                    iq, ik, iw = blk.mixer.indexer.qkw(x)
                    sc = torch.einsum("thn,th->tn", torch.relu(torch.einsum("thd,nd->thn", iq.float(), ik.float())), iw.float())
                    sc = sc.masked_fill(torch.arange(n)[None, :] > torch.arange(n)[:, None], float("-inf"))
                    k = blk.mixer.indexer.topk
                    v = sc.topk(k + 1, dim=-1).values[k:]                    # rows with more than k causal keys
                    tie = tie or bool((v[:, k - 1] == v[:, k]).any())
                streams = blk(streams, state[i])
            if not tie:
                return ids
        raise AssertionError("no tie-free sequence in 200 draws")

    def _slots(self, r, a, n):
        return self.r2t.req_to_token[r, a: a + n].to(torch.int64)

    def _pass(self, mode, reqs, starts, lens, spec_w=0, track=None, end_lens=None, turn=None):
        """One pass of the runtime: request ``reqs[i]`` brings ``lens[i]`` tokens from position ``starts[i]``. ``end_lens``: the
        requests' end lengths (``ForwardBatch.kvs_end_lens``: the persistent staging buffer's capacity source). ``turn``: the
        TURN ANCHOR's second tracks {batch row: (absolute position, state slot)} or a ready ``TurnTracks`` (k29)."""
        import types

        from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

        model = self.m32
        ids = torch.cat([self.tokens[r][a: a + n] for r, a, n in zip(reqs, starts, lens)])
        pos = torch.cat([a + torch.arange(n) for a, n in zip(starts, lens)])
        fb = ForwardBatch(
            forward_mode=getattr(ForwardMode, mode), batch_size=len(reqs), input_ids=ids, req_pool_indices=torch.tensor(reqs),
            seq_lens=torch.tensor([a + n for a, n in zip(starts, lens)]),
            out_cache_loc=torch.cat([self._slots(r, a, n) for r, a, n in zip(reqs, starts, lens)]), seq_lens_sum=sum(lens))
        fb.positions = pos
        if mode == "EXTEND":
            fb.extend_seq_lens = torch.tensor(lens)
            fb.extend_prefix_lens = torch.tensor(starts)
            fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = list(lens), list(starts)
            fb.extend_start_loc = torch.tensor([sum(lens[:i]) for i in range(len(lens))])
        if spec_w:
            fb.spec_info = types.SimpleNamespace(draft_token_num=spec_w, retrieve_next_token=None, retrieve_next_sibling=None)
        if end_lens is not None:
            fb.kvs_end_lens = list(end_lens)
            fb.rids = [f"r{r}" for r in reqs]
        if track:                                         # {batch row: (tracked sequence length, state slot of the snapshot)}
            fb.mamba_track_mask = torch.tensor([i in track for i in range(len(reqs))])
            fb.mamba_track_indices = torch.tensor([track.get(i, (0, 0))[1] for i in range(len(reqs))])
            fb.mamba_track_seqlens = torch.tensor([track.get(i, (0, 0))[0] for i in range(len(reqs))])
            # ForwardBatch.mamba_track_aligned_lens reads the snapshot chunk off the server args; here the chunk is 16
            fb.mamba_track_aligned_lens = lambda: ((fb.mamba_track_seqlens - fb.extend_prefix_lens) // 16) * 16
        if turn is not None:
            from flliper.srt.pdflip.turn_anchor import TurnTracks

            tt = turn
            if not isinstance(turn, TurnTracks):
                tt = TurnTracks(len(reqs))
                for row, (t_abs, slot) in turn.items():
                    tt.add(row, torch.tensor([slot]), t_abs, starts[row], lens[row])
            fb.pdflip_turn_tracks = tt
        self.backend.init_forward_metadata(fb)
        streams = model.embed(ids)
        for i in model.block_ids:
            streams = model.blocks[str(i)](streams, backend=self.backend, forward_batch=fb)
        return model.final_hidden(streams)

    def _commit(self, reqs, steps):
        """What ``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`` does (its kernels are CUDA-only): the state and
        the conv window after the last accepted token of batch row i go into the request's state slot."""
        c = self.r2t.mamba_pool.mamba_cache
        for row, (r, step) in enumerate(zip(reqs, steps)):
            if step < 0:
                continue
            slot = int(self.r2t.req_index_to_mamba_index_mapping[r])
            c.temporal[:, slot] = c.intermediate_ssm[:, row, step]
            c.conv[0][:, slot] = c.intermediate_conv_window[0][:, row, step]

    def test_prefill_in_chunks_then_decode(self):
        self.tokens = self.seqs
        got = {r: [] for r in self.reqs}
        # chunk 1: both requests fresh, different lengths; chunk 2: with a prefix; then one request alone
        h = self._pass("EXTEND", [1, 2], [0, 0], [11, 6])
        got[1].append(h[:11]); got[2].append(h[11:])
        h = self._pass("EXTEND", [2, 1], [6, 11], [9, 5])
        got[2].append(h[:9]); got[1].append(h[9:])
        h = self._pass("EXTEND", [1], [16], [4])
        got[1].append(h)
        pos = {1: 20, 2: 15}
        for _ in range(12):                               # decode: one token of each request a pass
            h = self._pass("DECODE", [1, 2], [pos[1], pos[2]], [1, 1])
            for b, r in enumerate((1, 2)):
                got[r].append(h[b: b + 1]); pos[r] += 1
        h = self._pass("DECODE", [2], [pos[2]], [1])       # and one alone
        got[2].append(h); pos[2] += 1
        for r in self.reqs:
            out = torch.cat(got[r])
            self.assertEqual(out.shape[0], pos[r])
            self.assertLess(rel(out, self.ref[r][: pos[r]]), 2e-4, f"request {r}")

    def test_verify_passes_with_partial_acceptance(self):
        W, n0 = self.W, 9
        self.tokens = self.seqs
        self._pass("EXTEND", [1, 2], [0, 0], [n0, n0])
        pos = {1: n0, 2: n0}
        accepts = {1: [1, 3, 4, 2, 1, 4, 3, 2], 2: [4, 1, 2, 4, 3, 1, 1, 4]}
        checked = 0
        for rnd in range(8):
            self.tokens = {}
            for r in self.reqs:                           # the pass's tokens: the accepted ones right, the rejected drafts wrong
                t = self.seqs[r].clone()
                a = accepts[r][rnd]
                t[pos[r] + a: pos[r] + W] = (t[pos[r] + a: pos[r] + W] + 7) % self.vocab
                self.tokens[r] = t
            hidden = self._pass("TARGET_VERIFY", [1, 2], [pos[1], pos[2]], [W, W], spec_w=W).reshape(2, W, -1)
            self._commit([1, 2], [accepts[r][rnd] - 1 for r in self.reqs])
            for b, r in enumerate(self.reqs):
                a = accepts[r][rnd]
                self.assertLess(rel(hidden[b, :a], self.ref[r][pos[r]: pos[r] + a]), 2e-4, f"round {rnd} request {r}")
                checked += a
                pos[r] += a
        self.assertGreater(checked, 30)
        # the committed state is what a decode continues from
        self.tokens = self.seqs
        h = self._pass("DECODE", [1, 2], [pos[1], pos[2]], [1, 1])
        for b, r in enumerate(self.reqs):
            self.assertLess(rel(h[b], self.ref[r][pos[r]]), 2e-4, f"decode after the verify passes, request {r}")

    def test_prefix_snapshot_is_what_another_request_continues_from(self):
        """The prefix tree's contract: a prefill leaves the state after the tracked prefix in a snapshot slot; a later request
        that shares the prefix's K/V slots and starts from the snapshot computes what the sequence form computes."""
        self.tokens = self.seqs
        c = self.r2t.mamba_pool.mamba_cache
        # request 1: 40 tokens in one pass, 20 more in a second; snapshots after 32 (inside the first pass: cut 32 of 40) and
        # after 48 (second pass, prefix 40: cut 0 of the pass would be 40 -> tracked 57 floors to 16 -> 56)
        self._pass("EXTEND", [1], [0], [40], track={0: (37, 6)})
        snap32 = (c.temporal[:, 6].clone(), c.conv[0][:, 6].clone())
        self._pass("EXTEND", [1], [40], [20], track={0: (57, 7)})
        for cut, slot, (s_ref, c_ref) in ((32, 6, snap32), (56, 7, (c.temporal[:, 7].clone(), c.conv[0][:, 7].clone()))):
            # request 2 = another request with the same prefix: the tree hands it the prefix's K/V slots and the snapshot
            self.r2t.req_to_token[2, :cut] = self.r2t.req_to_token[1, :cut]
            self.r2t.req_to_token[2, cut:] = 300 + torch.arange(self.CTX - cut, dtype=self.r2t.req_to_token.dtype)
            m2 = int(self.r2t.req_index_to_mamba_index_mapping[2])
            c.temporal[:, m2] = s_ref
            c.conv[0][:, m2] = c_ref
            self.tokens = {2: self.seqs[1]}
            h = self._pass("EXTEND", [2], [cut], [60 - cut])
            self.assertLess(rel(h, self.ref[1][cut:60]), 2e-4, f"continuing from the snapshot after {cut} tokens")
        # a snapshot with cut 0 is the incoming state: a fresh request's is the empty one
        self.tokens = self.seqs
        self._pass("EXTEND", [2], [0], [10], track={0: (9, 8)})
        self.assertEqual(float(c.temporal[:, 8].abs().sum()), 0.0)
        self.assertEqual(float(c.conv[0][:, 8].abs().sum()), 0.0)

    def test_k29_turn_anchor_second_track_of_one_pass(self):
        """nemochonk-1220 (k29) TURN ANCHOR on GDP: one pass writes TWO snapshots -- the step's own track (tracked 37 -> cut 32 into
        slot 6) and the turn anchor's second track (position 16 into slot 7) -- and the request's slot its final state; a request
        sharing either prefix continues from that snapshot to what the sequence form computes. The descriptor is marked ``gdn``
        (the tree inserts the node with its state); a batch not of the planned geometry gets no row and no mark."""
        from flliper.srt.pdflip import turn_anchor as ta

        self.tokens = self.seqs
        c = self.r2t.mamba_pool.mamba_cache
        tt = ta.TurnTracks(1)
        tt.add(0, torch.tensor([7]), 16, 0, 40)
        self._pass("EXTEND", [1], [0], [40], track={0: (37, 6)}, turn=tt)
        self.assertEqual(tt.done, {"gdn"})
        self.assertEqual(ta.insert_verdict((16, tt.slots[0], tt, 0, 40)), (True, "ok"))
        snaps = {16: (c.temporal[:, 7].clone(), c.conv[0][:, 7].clone()), 32: (c.temporal[:, 6].clone(), c.conv[0][:, 6].clone())}
        for cut, (s_ref, c_ref) in snaps.items():
            self.r2t.req_to_token[2, :cut] = self.r2t.req_to_token[1, :cut]
            self.r2t.req_to_token[2, cut:] = 300 + torch.arange(self.CTX - cut, dtype=self.r2t.req_to_token.dtype)
            m2 = int(self.r2t.req_index_to_mamba_index_mapping[2])
            c.temporal[:, m2] = s_ref
            c.conv[0][:, m2] = c_ref
            self.tokens = {2: self.seqs[1]}
            h = self._pass("EXTEND", [2], [cut], [40 - cut])
            self.assertLess(rel(h, self.ref[1][cut:40]), 2e-4, f"continuing from the snapshot after {cut} tokens")
        # the request's own slot after the pass with two snapshots: the state after 40 tokens (decode continues it)
        self.tokens = self.seqs
        h = self._pass("DECODE", [1], [40], [1])
        self.assertLess(rel(h, self.ref[1][40:41]), 2e-4, "decode after the pass with two snapshots")
        # planned for another geometry (extend 39, the forward runs 40): no row, no mark, the slot untouched
        c.temporal[:, 7].fill_(7.0)                       # slot 7: no request's own slot (requests 1 / 2 own 4 / 5)
        tt2 = ta.TurnTracks(1)
        tt2.add(0, torch.tensor([7]), 16, 0, 39)
        self._pass("EXTEND", [2], [0], [40], track={0: (37, 6)}, turn=tt2)
        self.assertEqual(tt2.done, set())
        self.assertEqual(ta.insert_verdict((16, tt2.slots[0], tt2, 0, 39)), (False, "unmarked:gdn"))
        self.assertTrue(bool((c.temporal[:, 7] == 7.0).all()))

    def test_k29_mutant_without_the_backend_rows_the_turn_slot_stays_unwritten(self):
        """Mutant: the GDP backend without :meth:`_turn_rows` (the state before k29) -- the plan is consumed unmarked, the tree
        inserts the node split-only and frees the slot; the slot holds no state."""
        from unittest import mock

        from flliper.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
        from flliper.srt.pdflip import turn_anchor as ta

        self.tokens = self.seqs
        c = self.r2t.mamba_pool.mamba_cache
        c.temporal[:, 7].fill_(5.0)
        tt = ta.TurnTracks(1)
        tt.add(0, torch.tensor([7]), 16, 0, 40)
        with mock.patch.object(GDPAttnBackend, "_turn_rows", lambda self, fb, plan: None):
            self._pass("EXTEND", [1], [0], [40], track={0: (37, 6)}, turn=tt)
        self.assertEqual(ta.insert_verdict((16, tt.slots[0], tt, 0, 40)), (False, "unmarked:gdn"))
        self.assertTrue(bool((c.temporal[:, 7] == 5.0).all()))

    def test_config_and_pool_shapes(self):
        cfg, cp = self.cfg, self.cfg.mamba2_cache_params
        self.assertEqual(sorted(cfg.gdp_layer_ids + cfg.full_attention_layer_ids), list(range(len(cfg.blocks))))
        self.assertEqual(tuple(cp.shape.temporal), tuple(cfg.gdp_state_shape))
        self.assertEqual(cp.shape.conv, [(cfg.gdp_conv_dim, cfg.linear_conv_kernel_dim - 1)])
        self.assertEqual(len(self.pool.index_k_buffer_pool), len(cfg.full_attention_layer_ids))
        self.assertEqual(self.pool.index_k_buffer_pool[0].shape[0], self.pool.full_kv_pool.k_buffer[0].shape[0])
        # K/V rows and their keys move together
        lid = cfg.full_attention_layer_ids[0]
        self.pool.get_index_k_buffer(lid)[5].fill_(3.0)
        self.pool.move_index_rows(torch.tensor([9]), torch.tensor([5]))
        self.assertTrue(bool((self.pool.get_index_k_buffer(lid)[9] == 3.0).all()))


class TestMistralLarge5RuntimePoolsStreamed(TestMistralLarge5RuntimePools):
    """The same passes with the K / V rows in HOST RAM and a resident ring (``formhp_kvstream``: the streamed MHA pool class under
    the hybrid pool, here over the host simulation of its kernels): decode / verify rows go through ``resolve`` (the ring), a
    prefill chunk through the staging gather. Before every pass the ring is filled with other pages, so every page a pass
    reads was evicted and comes back from the host copy (the smallest ring holds 1024 pages; a pass of this model names tens)."""

    @classmethod
    def _full_pool_class(cls):
        from flliper.srt import formhp_kvstream as ks
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import ring_slots, stream_cap

        cfg = mistral_large_5_config_from_params(R.small_params())
        cls.ring = ks.configure(2 * cls.W, stream_cap(cfg.index_topk))
        assert cls.ring.n_slots == ring_slots(2, cls.W, cfg.index_topk) == max(1024, 2 * cls.W * (cfg.index_topk + 2))
        return ks.pool_class()

    @classmethod
    def tearDownClass(cls):
        from flliper.srt import formhp_kvstream as ks

        ks._reset_for_tests()
        super().tearDownClass()

    def _pass(self, *args, **kwargs):
        sp = self.pool.full_kv_pool
        self.assertTrue(sp.kv_streamed)
        for ls in sp.layer_streams:                       # 1024 pages nobody of the test reads: the ring holds nothing else after
            other = (2048 + 4 * torch.arange(ls.n_slots, dtype=torch.int32)).reshape(1, -1) % (ls.n_blocks * 4)
            ls.resolve(other.contiguous())
        return super()._pass(*args, **kwargs)

    def test_ring_served_and_never_overflowed(self):
        self.tokens = self.seqs
        self._pass("EXTEND", [1, 2], [0, 0], [20, 20])
        for t in range(6):
            self._pass("DECODE", [1, 2], [20 + t, 20 + t], [1, 1])
        for ls in self.pool.full_kv_pool.layer_streams:
            c = ls.counters()
            self.assertEqual(c["overflow"], 0)
            self.assertEqual(c["bad_ids"], 0)
            self.assertGreater(c["misses_evicted"] + c["misses_new"], 6)      # the passes' pages were not resident: they were fetched
            self.assertTrue(ls.consistent())

    # ---- nemochonk-1219 (k24): Qwen's staged extend -- ONE gather a request, layer and chunk ---------------------------------------------
    def _mixers(self):
        return [blk.mixer for blk in self.m32.blocks.values() if isinstance(blk.mixer, M.SparseMQAMixer)]

    def _count_gathers(self, fn):
        """Run ``fn`` with every layer stream's ``gather_rows`` counted: ``{layer: [(half, rows), ...]}``."""
        sp = self.pool.full_kv_pool
        calls = {}
        saved = []
        for ls in sp.layer_streams:
            orig = ls.gather_rows

            def counted(idx, half, _orig=orig, _l=ls.layer, **kw):
                calls.setdefault(_l, []).append((half, int(idx.shape[0])))
                return _orig(idx, half, **kw)

            ls.gather_rows = counted
            saved.append(ls)
        try:
            out = fn()
        finally:
            for ls in saved:
                del ls.gather_rows
        return out, calls

    def test_k24_a_chunk_stages_once_per_request_and_layer(self):
        """Device 20.12. (ks1): the stage ran per indexer step of 128 rows (32 gathers a 4096-row chunk and layer, the same cells each time).
        Here the indexer runs 3 steps over an 11-row chunk (``query_chunk`` 4) and the pass still gathers K and V ONCE a request and layer."""
        self.tokens = self.seqs
        mixers = self._mixers()
        old = [mx.query_chunk for mx in mixers]
        try:
            for mx in mixers:
                mx.query_chunk = 4
            h, calls = self._count_gathers(lambda: self._pass("EXTEND", [1, 2], [0, 0], [11, 6]))
            h2, calls2 = self._count_gathers(lambda: self._pass("EXTEND", [2, 1], [6, 11], [9, 5]))   # with a prefix
        finally:
            for mx, q in zip(mixers, old):
                mx.query_chunk = q
        layers = len(self.pool.full_kv_pool.layer_streams)
        self.assertEqual(len(calls), layers)
        for got in calls.values():
            self.assertEqual(sorted(got), sorted([("k", 11), ("v", 11), ("k", 6), ("v", 6)]))   # the whole sequence of each request, once
        for got in calls2.values():
            self.assertEqual(sorted(got), sorted([("k", 15), ("v", 15), ("k", 16), ("v", 16)]))
        self.assertLess(rel(h[:11], self.ref[1][:11]), 2e-4)
        self.assertLess(rel(h[11:], self.ref[2][:6]), 2e-4)
        self.assertLess(rel(h2[:9], self.ref[2][6:15]), 2e-4)
        self.assertLess(rel(h2[9:], self.ref[1][11:16]), 2e-4)

    def test_k24_compact_staging_reads_the_named_cells_and_computes_the_same(self):
        """A pass priced with the width compacts (``stage_plan``): the buffer is ``min(n, rows x top-k)`` cells, only the named ones read the
        host copy (the -1 lanes are zero rows), and the picks renumbered into it give what the sequence form computes."""
        from flliper.srt import formhp_kvstream as ks

        self.tokens = self.seqs
        old = ks._STAGE.get("priced_cpr", 0)
        c0 = int(ks._ATT["cmp_calls"])
        ks._STAGE["priced_cpr"] = 1 << 20
        try:
            got1 = self._pass("EXTEND", [1], [0], [40])
            got2 = self._pass("EXTEND", [1], [40], [20])                    # a chunk with a prefix of 40
        finally:
            ks._STAGE["priced_cpr"] = old
        self.assertEqual(int(ks._ATT["cmp_calls"]) - c0, 2 * len(self.pool.full_kv_pool.layer_streams))   # every call compacted
        self.assertLess(rel(torch.cat([got1, got2]), self.ref[1][:60]), 2e-4)

    def test_k24_the_prompt_stages_into_one_persistent_pair(self):
        """Inside the model's pass scope with the end lengths known, every layer and request of the pass re-uses ONE K/V pair
        (``stage_acquire``, formhp-stagepersist-1103) -- no per-call buffer, nothing unbooked."""
        from flliper.srt import formhp_kvstream as ks

        ks.reset_holders_for_tests()
        self.tokens = self.seqs
        try:
            with ks.stage_pass_scope(True):
                h = self._pass("EXTEND", [1, 2], [0, 0], [11, 6], end_lens=[60, 60])
            self.assertEqual(int(ks._HSTAT["allocs"]), 1)                     # ONE pair for both requests and every layer
            self.assertEqual(int(ks._HSTAT["fallbacks"]), 0, dict(ks._HSTAT["fb"]))
            self.assertEqual(int(ks._HSTAT["unbooked"]), 0)
            self.assertLess(rel(h[:11], self.ref[1][:11]), 2e-4)
            self.assertLess(rel(h[11:], self.ref[2][:6]), 2e-4)
        finally:
            ks.reset_holders_for_tests()


class TestMistralLarge5CheckpointPlan(CustomTestCase):
    def _header(self, params):
        w = R.random_weights(params, seed=1)
        names = {torch.bfloat16: "BF16", torch.float32: "F32", torch.uint8: "U8"}
        return {k: (names[v.dtype], tuple(v.shape)) for k, v in w.items()}

    def test_plan_assigns_everything(self):
        params = R.small_params()
        cfg = mistral_large_5_config_from_params(params)
        header = self._header(params)
        header["layers.1.ffn.ffn.w1.qscale_weight"] = ("F32", (256, 2))
        header["mtp_layers.0.gate.weight"] = ("BF16", (12, 64))
        header["mtp_norm.weight"] = ("BF16", (64,))
        header["vision_encoder.patch_conv.weight"] = ("BF16", (8, 3, 14, 14))
        plan = M.plan_checkpoint(cfg, header)
        self.assertEqual(len(plan["assign"]), len(header))
        self.assertEqual(plan["counts"][KIND_FP8_SCALE], 1)
        self.assertEqual(plan["counts"][KIND_MTP], 2)
        self.assertEqual(plan["counts"][KIND_VISION], 1)
        self.assertEqual(plan["fp8_scaled"], ["blocks.0.mlp.w1"])
        self.assertEqual(plan["counts"][KIND_PARAM], len(header) - 4)

    def test_plan_refuses_by_name(self):
        params = R.small_params()
        cfg = mistral_large_5_config_from_params(params)
        header = self._header(params)
        for mutate, word in (
            (lambda h: h.__setitem__("layers.0.attention.surprise.weight", ("BF16", (1,))), "not a tensor of a gdp mixer"),
            (lambda h: h.__setitem__("layers.2.ffn_norm.weight", ("BF16", (64,))), "not a tensor of block 1"),
            (lambda h: h.__setitem__("something_new.weight", ("BF16", (1,))), "no known family"),
            (lambda h: h.pop("layers.0.attention.wq.weight"), "no checkpoint tensor"),
            (lambda h: h.__setitem__("layers.0.attention.wq.weight", ("BF16", (3, 3))), "shape"),
            (lambda h: h.pop("layers.5.experts.7.w2.weight_scale"), "of 12 experts"),
            (lambda h: h.__setitem__("layers.99.attention_norm.weight", ("BF16", (64,))), "not in the pattern"),
            (lambda h: h.__setitem__("layers.1.gate.weight", ("BF16", (12, 64))), "not a tensor of block 0"),
        ):
            h = dict(header)
            mutate(h)
            with self.assertRaises(ValueError) as cm:
                M.plan_checkpoint(cfg, h)
            self.assertIn(word, str(cm.exception))

    def test_name_families(self):
        blocks = parse_hybrid_layer_pattern(NANO_PATTERN)
        cases = {
            "layers.0.attention.wk.weight": "blocks.0.mixer.wk",
            "layers.1.ffn.ffn.w2.weight": "blocks.0.mlp.w2",
            "layers.1.ffn_connection.writer.discount.retention_logit": "blocks.0.ffn_conn.retention_logit",
            "layers.5.attention.indexer.wq_b.weight": "blocks.3.mixer.indexer.wq",
            "layers.5.attention.wo.weight": "blocks.3.mixer.wo",
            "layers.5.shortcut_moe_reader.read_logit": "blocks.3.moe.shortcut_read_logit",
            "layers.5.routed_expert_down_proj.weight": "blocks.3.moe.down_proj",
            "layers.5.ffn_norm.weight": "blocks.3.ffn_norm",
            "layers.5.ffn_connection.writer.write_logit": "blocks.3.ffn_conn.write_logit",
            "layers.6.gate.weight": "blocks.3.moe.gate",              # by block: also under the E position
            "layers.71.ffn_norm.weight": "blocks.39.ffn_norm",
            "layers.70.attention.decay.A_log": "blocks.39.mixer.A_log",
            "tok_embeddings.weight": "embed_tokens", "output.weight": "lm_head",
            "wide_residual_readout.read_logit": "readout_logit",
        }
        for name, target in cases.items():
            a = map_checkpoint_name(name, blocks)
            self.assertEqual((a.kind, a.target), (KIND_PARAM, target), name)
        a = map_checkpoint_name("layers.5.experts.511.w1.weight_scale", blocks)
        self.assertEqual((a.target, a.expert), ("blocks.3.moe.experts_w1_scale", 511))
        self.assertEqual(map_checkpoint_name("layers.5.shared_experts.w1.qscale_weight", blocks).kind, KIND_FP8_SCALE)
        self.assertEqual(map_checkpoint_name("mtp_layers.0.experts.3.w1.weight", blocks).kind, KIND_MTP)
        self.assertEqual(map_checkpoint_name("mtp_linear.qscale_weight", blocks).kind, KIND_MTP)
        self.assertEqual(map_checkpoint_name("vision_language_adapter.w_in.weight", blocks).kind, KIND_VISION)

    def test_config_refuses_what_it_does_not_compute(self):
        for path, value, word in ((("nope",), "rope", "nope"), (("gdp", "output_gate"), "none", "gdp.output_gate"),
                                  (("moe", "renorm_strategy"), "SOFTMAX", "renorm_strategy"),
                                  (("ffn_type",), "swiglu", "ffn_type")):
            p = json.loads(json.dumps(R.small_params()))
            d = p
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = value
            with self.assertRaises(ValueError) as cm:
                mistral_large_5_config_dict(p)
            self.assertIn(word, str(cm.exception))

    def test_params_json_of_nemochonk_nano(self):
        """the real params.json (a copy lies next to this test) through flliper's Mistral config parser"""
        import shutil
        import tempfile

        from flliper.srt.configs.mistral_large_5 import MistralLarge5Config
        from flliper.srt.utils.hf_transformers.mistral_utils import MistralConfigParser

        from flliper.srt.utils.hf_transformers.mistral_utils import is_mistral_model

        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(is_mistral_model(d))                      # nothing to look at, no family name
            shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nc_ref_nano_params.json"),
                        os.path.join(d, "params.json"))
            self.assertTrue(is_mistral_model(d))                       # params.json and no config.json: native format
            _, cfg = MistralConfigParser().parse(d)
            open(os.path.join(d, "config.json"), "w").write("{}")
            self.assertFalse(is_mistral_model(d))                      # both: the name rules decide as before
        self.assertTrue(is_mistral_model("mistralai/NemoChonk-Nano-95B-A7B-Preview"))
        self.assertFalse(is_mistral_model("Qwen/Qwen3.8-Flash-Next"))
        self.assertIsInstance(cfg, MistralLarge5Config)
        self.assertEqual((cfg.num_hidden_layers, len(cfg.hybrid_layer_pattern), cfg.hidden_size), (40, 72, 3072))
        self.assertEqual(cfg.gdp_state_shape, (24, 64, 128))
        self.assertEqual((cfg.gdp_q_dim, cfg.gdp_k_dim, cfg.gdp_v_dim, cfg.gdp_out_dim, cfg.gdp_conv_dim),
                         (3072, 9216, 4608, 1536, 16896))
        self.assertEqual((cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.moe_latent_size, cfg.moe_intermediate_size),
                         (512, 10, 768, 4096))
        self.assertEqual((cfg.router_bias_space, cfg.routed_scaling_factor, cfg.experts_format), ("score", 3.16, "mxfp4"))
        self.assertEqual((cfg.index_topk, cfg.index_n_heads, cfg.index_head_dim), (2048, 4, 128))
        self.assertEqual((cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim), (16, 1, 256))
        self.assertEqual((cfg.num_residual_streams, cfg.wide_residual_max_forget, cfg.activation_clamp), (3, 0.1, 16.0))
        self.assertEqual((len(cfg.moe_block_ids), cfg.max_position_embeddings, cfg.vocab_size), (28, 1048576, 262144))
        self.assertTrue(cfg.lm_head_in_fp32 and cfg.dsa_fp8_kv_cache and cfg.dsa_fp8_indexer and cfg.has_vision)
        self.assertEqual(cfg.mtp_depth, 3)
        self.assertEqual(cfg.architectures, ["MistralLarge5ForCausalLM"])

    def test_real_checkpoint_header(self):
        hdr_dir, model_dir = os.environ.get("NEMOCHONK_HEADER_DIR"), os.environ.get("NEMOCHONK_MODEL_DIR")
        if not hdr_dir and not model_dir:
            self.skipTest("set NEMOCHONK_HEADER_DIR (mistralai.[1-4].json + params.json) or NEMOCHONK_MODEL_DIR")
        header = {}
        if hdr_dir:
            for f in sorted(glob.glob(os.path.join(hdr_dir, "mistralai.[0-9].json"))):
                d = json.load(open(f))
                d.pop("__metadata__", None)
                header.update({k: (v["dtype"], tuple(v["shape"])) for k, v in d.items()})
            params = json.load(open(glob.glob(os.path.join(hdr_dir, "*params.json"))[0]))
        else:
            for f in sorted(glob.glob(os.path.join(model_dir, "consolidated-*.safetensors"))):
                with open(f, "rb") as fh:
                    d = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
                d.pop("__metadata__", None)
                header.update({k: (v["dtype"], tuple(v["shape"])) for k, v in d.items()})
            params = json.load(open(os.path.join(model_dir, "params.json")))
        cfg = mistral_large_5_config_from_params(params)
        plan = M.plan_checkpoint(cfg, header)
        c = plan["counts"]
        print(f"\n[ml5] real header: {len(header)} tensors -> param {c[KIND_PARAM]}, fp8-scale {c[KIND_FP8_SCALE]}, "
              f"mtp {c[KIND_MTP]}, vision {c[KIND_VISION]}; unassigned {len(header) - len(plan['assign'])}; "
              f"model parameters {sum(1 for _ in M.MistralLarge5TextModel.__mro__[0].named_parameters(self._meta(cfg)))}")
        self.assertEqual(len(plan["assign"]), len(header))
        self.assertEqual(sum(c.values()), len(header))
        self.assertEqual(cfg.num_hidden_layers, 40)

    @staticmethod
    def _meta(cfg):
        with torch.device("meta"):
            return M.MistralLarge5TextModel(cfg)


if __name__ == "__main__":
    unittest.main()
