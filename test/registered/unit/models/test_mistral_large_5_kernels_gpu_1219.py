"""Mistral Large 5 (NemoChonk) on a card: the kernels the text stack takes on CUDA against the step-by-step arithmetic.

  * the gated delta rule over the 3x expanded GDP sequence -- fla's recurrent kernel and fla's chunked kernels with
    ``monotone_chunk_cumsum`` -- against the torch loop (which the CPU tests tie to the reference ``nc_ref``);
  * the property that makes the wrapper necessary: fla's chunk entry with its own cumsum is WRONG on an expanded sequence
    with ordinary decays and right with dyadic ones (see ``monotone_chunk_cumsum``). If that test fails because the entry
    became right, the wrapper may go;
  * the Triton sparse-MQA kernel against the torch gather-and-attend, real row width (256 | 256), below and above top-k;
  * a GDP mixer of the real size on the card (bfloat16, kernels "auto") against the same module on the CPU.

Needs ~1.5 GiB on one card. Skipped without CUDA.
"""
import json
import os
import unittest

import torch

from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params
from flliper.srt.models import mistral_large_5 as M
from flliper.test.ci.ci_register import register_cuda_ci
from flliper.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

H, K, V, R = 24, 128, 64, 3


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)).item()


def expanded(t, dev, dyadic=False, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(t, H, K, generator=gen).to(dev, torch.bfloat16)
    k = torch.randn(t, H, R, K, generator=gen).to(dev, torch.bfloat16)
    v = torch.randn(t, H, R, V, generator=gen).to(dev, torch.bfloat16)
    if dyadic:
        g = -torch.randint(0, 52, (t, H), generator=gen).float() / 256.0
    else:
        g = -torch.rand(t, H, generator=gen) * 0.2
    beta = torch.rand(t, H, R, generator=gen)
    s0 = (torch.randn(H, V, K, generator=gen) * 0.1).to(dev)
    return M.gdp_expand(q, k, v, g.to(dev), beta.to(dev)), s0


def reads(o, t):
    return o.unflatten(0, (t, R))[:, -1]


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA card")
class TestMistralLarge5KernelsOnCard(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        cls.dev = torch.device("cuda:0")
        here = os.path.dirname(os.path.abspath(__file__))
        cls.cfg = mistral_large_5_config_from_params(json.load(open(os.path.join(here, "nc_ref_nano_params.json"))))

    def test_recurrent_kernel_is_the_rule(self):
        for t in (1, 5, 64, 300):
            e, s0 = expanded(t, self.dev)
            o_t, s_t = M.delta_rule(*e, s0, "torch")
            o, s = M.delta_rule(*e, s0, "fla-recurrent")
            self.assertLess(rel(reads(o, t), reads(o_t, t)), 1e-3, f"T={t}")
            self.assertLess(rel(s, s_t), 1e-5, f"T={t}")

    def test_chunked_kernels_with_monotone_cumsum_are_the_rule(self):
        for t in (1, 5, 67, 300, 2000):
            e, s0 = expanded(t, self.dev)
            o_t, s_t = M.delta_rule(*e, s0, "torch")
            o, s = M.delta_rule(*e, s0, "fla-chunk")
            self.assertLess(rel(reads(o, t), reads(o_t, t)), 2e-2, f"T={t}")      # bfloat16 level, measured 4.8e-3
            self.assertLess(rel(s, s_t), 2e-2, f"T={t}")
            self.assertTrue(torch.equal(s0, expanded(t, self.dev)[1]), "the caller's state must not be written")

    def test_fla_entry_needs_the_monotone_cumsum(self):
        t = 67
        e, s0 = expanded(t, self.dev)
        o_t, _ = M.delta_rule(*e, s0, "torch")
        o_bad, _ = M.delta_rule(*e, s0, "fla-chunk-kernel-cumsum")
        e_d, s0_d = expanded(t, self.dev, dyadic=True)
        o_td, _ = M.delta_rule(*e_d, s0_d, "torch")
        o_d, _ = M.delta_rule(*e_d, s0_d, "fla-chunk-kernel-cumsum")
        self.assertLess(rel(reads(o_d, t), reads(o_td, t)), 2e-2, "dyadic decays: every prefix exact, the entry is right")
        self.assertGreater(rel(reads(o_bad, t), reads(o_t, t)), 3e-2,
                           "fla's chunk entry is right on an expanded sequence now (was 1.07e-1 on 19.12.): "
                           "monotone_chunk_cumsum / _delta_rule_fla_chunk may go")

    def test_sparse_mqa_triton_is_the_torch_attention(self):
        with torch.device(self.dev):
            mq = M.SparseMQAMixer(self.cfg, torch.bfloat16)
        gen = torch.Generator().manual_seed(2)
        for _, p in mq.named_parameters():
            p.data.copy_((torch.randn(p.shape, generator=gen) * (p.shape[-1] ** -0.5 if p.dim() > 1 else 1.0)).to(p.dtype))
        for t in (7, 300, self.cfg.index_topk + 552):
            x = torch.randn(t, self.cfg.hidden_size, generator=gen).to(self.dev, torch.bfloat16)
            mq.kernel = "torch"
            y_t = mq(x)
            mq.kernel = "triton"
            y_k = mq(x)
            self.assertLess(rel(y_k, y_t), 2e-2, f"T={t}")                          # measured 2.1e-3 .. 3.2e-3
            st = {}
            parts = [mq(x[:t - 2], st), mq(x[t - 2:t - 1], st), mq(x[t - 1:], st)]
            self.assertLess(rel(torch.cat(parts), y_k), 2e-2, f"T={t}: prefill + 2 steps")
            self.assertEqual(tuple(st["KV"].shape), (t, 2 * self.cfg.head_dim))

    def test_gdp_mixer_on_the_card_is_the_cpu_mixer(self):
        cpu = M.GDPMixer(self.cfg, torch.bfloat16)
        gen = torch.Generator().manual_seed(3)
        for name, p in cpu.named_parameters():
            if name in ("A_log", "dt_bias"):
                p.data.copy_(torch.randn(p.shape, generator=gen) * 0.5)
            elif name == "o_norm":
                p.data.copy_((1 + 0.1 * torch.randn(p.shape, generator=gen)).to(p.dtype))
            else:
                p.data.copy_((torch.randn(p.shape, generator=gen) * p.shape[-1] ** -0.5).to(p.dtype))
        with torch.device(self.dev):
            gpu = M.GDPMixer(self.cfg, torch.bfloat16)
        gpu.load_state_dict(cpu.state_dict())
        for t in (10, 400):                                                         # recurrent kernel / chunked kernels
            x = torch.randn(t, self.cfg.hidden_size, generator=gen).to(torch.bfloat16)
            st_c, st_g = {}, {}
            y_c = cpu(x, st_c)
            y_g = gpu(x.to(self.dev), st_g)
            self.assertLess(rel(y_g.cpu(), y_c), 3e-2, f"T={t}")
            self.assertLess(rel(st_g["S"].cpu(), st_c["S"]), 3e-2, f"T={t}")
            self.assertLess(rel(st_g["conv"].cpu(), st_c["conv"]), 1e-2)           # raw q | k | v rows: two GEMMs, two roundings


if __name__ == "__main__":
    unittest.main()
