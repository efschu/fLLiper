import sys

import torch

from flliper.srt.layers.attention import vision
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def test_vision_flash3_uses_precomputed_max_seqlen(monkeypatch):
    """A vision encoder can provide one host max-seqlen for all its blocks."""

    recorded = {}

    def fake_flash_attn(q, k, v, **kwargs):
        recorded.update(kwargs)
        return q

    monkeypatch.setattr(vision, "_is_cuda", True)
    # This symbol is imported only on CUDA/MUSA hosts; inject the stub on the
    # CPU CI path too so the backend-selection behavior stays unit-testable.
    monkeypatch.setattr(
        vision, "flash_attn_varlen_func", fake_flash_attn, raising=False
    )

    attention = vision.VisionFlash3Attention(use_data_parallel=True)
    q = torch.zeros(3, 1, 8)
    cu_seqlens = torch.tensor([0, 1, 3], dtype=torch.int32)
    output = attention(
        q,
        q,
        q,
        cu_seqlens=cu_seqlens,
        bsz=1,
        seq_len=3,
        max_seqlen=17,
    )

    assert output is q
    assert recorded["max_seqlen_q"] == 17
    assert recorded["max_seqlen_k"] == 17


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
