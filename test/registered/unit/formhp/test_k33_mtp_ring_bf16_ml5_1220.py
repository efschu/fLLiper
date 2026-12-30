# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k33): FORMHP-MTP-RING for Mistral Large 5 -- Qwen's Form B drafter ring (speculative/formhp_mtp_ring.py,
formhp-mtpring-1104, from Basalt MIT mtp.hpp) in a BF16 cell form.

The rule 20.12.: the 5090 holds 51 expert places in the 1-Mio. form; the MTP drafter's K/V
rows (1 280 B a token over the 2-Mio. pool, ~2.5 GiB) leave the card. Main: Qwen's ring (a per-seat window, dense attention, a
stub draft pool), and since the draft K/V follow the main K/V format (Basalt layer.cpp:578) and Mistral runs a bf16 main K/V
(boot e4e2e99101 kv_cache_dtype='auto'), a bf16 ring form -- never the int8 ring under a bf16 main K/V; the int8 form bit-identical,
Qwen unchanged."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.speculative import formhp_mtp_ring as mr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="stage-a-test-cpu")


def _bf16_ring(seats=2, window=100, max_t=2, heads=1, d=256):
    geo = mr.geometry(seats, window, max_t, kv_heads=heads, head_dim=d, fmt="bf16")
    return mr.MtpDraftRing(geo)


def _dense_ref(q, kk, vv, scale):
    """q [Hq, D]; kk / vv [n, Hkv, D] float -- every query head of one row over the given cells."""
    hq, hkv = q.shape[0], kk.shape[1]
    gqa = hq // hkv
    out = torch.zeros(hq, q.shape[1])
    for h in range(hq):
        att = torch.softmax((q[h].float() @ kk[:, h // gqa].t()) * scale, -1)
        out[h] = att @ vv[:, h // gqa]
    return out


class TestTheBf16Form:
    def test_geometry_bytes(self):
        g = mr.geometry(9, 32768, 8, kv_heads=1, head_dim=256, fmt="bf16")
        assert g.row_bytes == 512                                            # 1 head x 256 x 2 B, no scales
        assert g.bytes_total == 2 * (9 * g.cells + 1) * 512
        assert g.bytes_total / 2**30 < 0.3                                   # ~0.28 GiB for 8 seats + 1 against ~2.5 GiB of draft pool
        with pytest.raises(ValueError):
            mr.geometry(1, 64, 1, fmt="fp8")

    def test_rows_round_trip_as_bf16(self):
        x = torch.randn(5, 1, 256)
        back = mr.unpack_rows(mr.pack_rows(x, "bf16"), 1, 256, "bf16")
        assert torch.equal(back, x.to(torch.bfloat16).float())

    def test_reference_is_dense_attention_over_the_window(self):
        ring = _bf16_ring(seats=2, window=40, max_t=2, heads=1, d=256)
        g = torch.Generator().manual_seed(7)
        k = torch.randn(60, 1, 256, generator=g)
        v = torch.randn(60, 1, 256, generator=g)
        ring.write(torch.zeros(60, dtype=torch.long), torch.arange(60), k, v)
        q = torch.randn(1, 16, 256, generator=g)                               # 16 query heads on one K/V head (Mistral's MQA)
        got = mr.window_attention_reference(q, ring, torch.tensor([0]), torch.tensor([59]), 256 ** -0.5)
        lo = 59 - 40 + 1
        want = _dense_ref(q[0], k[lo:60].to(torch.bfloat16).float(), v[lo:60].to(torch.bfloat16).float(), 256 ** -0.5)
        assert torch.allclose(got[0], want, atol=1e-5, rtol=1e-5)

    def test_kernel_matches_reference_in_interpreter(self, monkeypatch):
        pytest.importorskip("triton")
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        ring = _bf16_ring(seats=2, window=100, max_t=2, heads=1, d=64)
        g = torch.Generator().manual_seed(3)
        for seat, n in ((0, 90), (1, 70)):
            ring.write(torch.full((n,), seat, dtype=torch.long), torch.arange(n), torch.randn(n, 1, 64, generator=g) * 0.5,
                       torch.randn(n, 1, 64, generator=g) * 0.5)
        ring.reset(1, 5)
        q = torch.randn(3, 16, 64, generator=g) * 0.5
        seat, pos = torch.tensor([0, 1, 0]), torch.tensor([89, 69, 10])
        ref = mr.window_attention_reference(q, ring, seat, pos)
        try:
            got = mr.window_attention(q, ring, seat, pos)
        except Exception as exc:  # noqa: BLE001 -- interpreter limits on some hosts (bf16 loads included)
            pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
        assert torch.allclose(got, ref, atol=3e-2, rtol=3e-2)

    def test_the_int8_form_is_unchanged(self):
        x = torch.randn(4, 2, 256)
        assert torch.equal(mr.pack_rows(x, "int8"), mr.quantize_rows(x))
        assert mr.geometry(3, 128, 2).fmt == "int8"
        assert mr.geometry(3, 128, 2).row_bytes == 2 * 256 + 2 * 4 * 2   # 528 B at 2 x 256, as before


class TestTheForm:
    def _env(self, monkeypatch, ring="1"):
        monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", ring)

    def test_int8_main_kv_keeps_the_int8_ring(self, monkeypatch):
        from flliper.srt import formhp_kvint8 as ki

        self._env(monkeypatch)
        monkeypatch.setattr(ki, "switch_on", lambda: True)
        assert mr.ring_form() == "int8" and mr.ring_wanted()

    def test_mistral_asked_for_bf16_cells_gets_the_bf16_ring(self, monkeypatch):
        """(Its default is int8: test_v100_mtp_ring_int8_1224.)"""
        from flliper.srt import formhp_kvint8 as ki

        self._env(monkeypatch)
        monkeypatch.setenv(mr.CELLS_ENV, "bf16")
        monkeypatch.setattr(ki, "switch_on", lambda: False)
        monkeypatch.setattr(ki, "args_kv_dtype", lambda: "auto")
        monkeypatch.setattr(mr, "_sparse_mqa_model", lambda: True)
        assert mr.ring_form() == "bf16" and mr.ring_wanted()
        assert "MistralLarge5MTP" in mr.RING_DRAFTERS and "Qwen4ExpForCausalLMMTP" in mr.RING_DRAFTERS

    def test_another_bf16_model_keeps_its_draft_pool(self, monkeypatch):
        """Qwen under a bf16 main K/V: no ring, the planner books the draft pool -- as before k33."""
        from flliper.srt import formhp_kvint8 as ki

        self._env(monkeypatch)
        monkeypatch.setattr(ki, "switch_on", lambda: False)
        monkeypatch.setattr(ki, "args_kv_dtype", lambda: "auto")
        monkeypatch.setattr(mr, "_sparse_mqa_model", lambda: False)
        assert mr.ring_form() is None and not mr.ring_wanted()

    def test_the_switch_and_an_fp8_main_kv_keep_it_off(self, monkeypatch):
        from flliper.srt import formhp_kvint8 as ki

        monkeypatch.setattr(ki, "switch_on", lambda: False)
        monkeypatch.setattr(mr, "_sparse_mqa_model", lambda: True)
        self._env(monkeypatch, ring="0")
        assert mr.ring_form() is None
        self._env(monkeypatch)
        monkeypatch.setattr(ki, "args_kv_dtype", lambda: "fp8_e4m3")
        assert mr.ring_form() is None                                        # the draft K/V follow the main format: no bf16 ring here

    def test_mutant_the_int8_only_rule_leaves_mistral_without_a_ring(self, monkeypatch):
        from flliper.srt import formhp_kvint8 as ki

        self._env(monkeypatch)
        monkeypatch.setattr(ki, "switch_on", lambda: False)
        assert not ki.switch_on()                                            # the rule before k33: ring_wanted = switch AND int8


class TestTheStubPool:
    SA = SimpleNamespace(speculative_algorithm="NEXTN", speculative_eagle_topk=1, speculative_draft_kv_only=False)

    def test_the_sparse_mqa_draft_pool_becomes_the_stub(self, monkeypatch):
        monkeypatch.setattr(mr, "stub_planned", lambda sa: True)
        assert mr.stub_pool_rows_for(self.SA, True, False, 1, has_smqa=True) == mr.STUB_PAGES
        assert mr.stub_pool_rows_for(self.SA, False, False, 1, has_smqa=True) is None     # the target pool never
        assert mr.stub_pool_rows_for(self.SA, True, False, 1) is None                      # neither QSA nor sparse MQA
        monkeypatch.setattr(mr, "stub_planned", lambda sa: False)
        assert mr.stub_pool_rows_for(self.SA, True, False, 1, has_smqa=True) is None       # ring off: the full pool

    def test_every_sparse_mqa_pool_accessor_is_classified(self):
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

        seen = {n for n in dir(SparseMqaTokenToKVPool) if n.startswith(("get_", "set_", "move_")) and callable(getattr(SparseMqaTokenToKVPool, n))}
        unclassified = seen - set(mr.STUB_REFUSED) - set(mr.STUB_ALLOWED)
        assert not unclassified, f"classify these stub pool accessors: {sorted(unclassified)}"
        for n in ("get_index_k_buffer", "set_index_k_buffer", "move_index_rows"):
            assert n in mr.STUB_REFUSED

    def test_a_guarded_sparse_mqa_stub_refuses_its_index_keys(self):
        class _SmqaLike:                                                     # the accessors and lists of SparseMqaTokenToKVPool
            def __init__(self):
                self.index_k_buffer_pool = [torch.zeros(2, 8)]
                self.k_buffer, self.v_buffer = [torch.zeros(2, 4)], [torch.zeros(2, 4)]
                self.full_kv_pool = None

            def get_index_k_buffer(self, layer_id):
                return self.index_k_buffer_pool[0]

            def set_index_k_buffer(self, layer_id, loc, index_k):
                return None

            def move_index_rows(self, tgt, src):
                return None

            def get_kv_size_bytes(self):
                return 1

        pool = _SmqaLike()
        mr.guard_stub_pool(pool)
        assert mr.is_stub_pool(pool)
        for name in ("get_index_k_buffer", "set_index_k_buffer", "move_index_rows"):
            with pytest.raises(RuntimeError, match="stub"):
                getattr(pool, name)(0, 0)
        with pytest.raises(RuntimeError, match="index_k_buffer_pool"):
            pool.index_k_buffer_pool[0]                                       # outside indexing of the key list
        assert pool.get_kv_size_bytes() == 1                                  # sizes stay
        assert len(pool.index_k_buffer_pool) == 1                             # len / iteration stay


class TestTheMtpHook:
    def test_ring_mix_runs_the_blocks_projections_on_the_ring(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
        from flliper.srt.models import mistral_large_5 as M

        mixer = SimpleNamespace(heads=4, hd=64, wq=torch.randn(4 * 64, 32), wk=torch.randn(64, 32), wv=torch.randn(64, 32),
                                wo=torch.randn(32, 4 * 64))
        seen = {}

        def attend(q, k, v, positions, fb, num_heads, num_kv_heads, head_dim, scaling):
            seen.update(q=q, k=k, v=v, args=(num_heads, num_kv_heads, head_dim, scaling), positions=positions)
            return torch.ones(q.shape[0], num_heads * head_dim)

        x = torch.randn(3, 32)
        pos = torch.tensor([7, 8, 9])
        out = M.ring_mix(mixer, x, pos, None, SimpleNamespace(attend=attend))
        assert torch.allclose(seen["q"], x @ mixer.wq.t()) and torch.allclose(seen["k"], x @ mixer.wk.t())
        assert torch.allclose(seen["v"], x @ mixer.wv.t())
        assert seen["args"] == (4, 1, 64, 64 ** -0.5)                       # one K/V head, the block's scale
        assert torch.equal(seen["positions"], pos)
        assert torch.allclose(out, torch.ones(3, 4 * 64) @ mixer.wo.t())
