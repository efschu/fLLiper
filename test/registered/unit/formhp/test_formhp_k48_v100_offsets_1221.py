# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48):
a V100 member of the Mistral checkpoint reads an expert by its cached tensor offsets; the landing time per card is a line.

Pinned:
  * ``read_raw_u8`` gives the bytes ``safe_open(...).get_tensor(k).contiguous().view(torch.uint8)`` gave, for 1-, 2- and 4-byte dtypes;
  * each shard's header is parsed ONCE however many experts are read;
  * ``Mxfp4Spec.load_experts`` (the ml5 convention) gives the same records with the offsets as with safe_open -- MUTANT: a header parse per call;
  * the checkpoint loader of a V100 lane says FORMHP-V100-CKPT-LOAD with p50 / p90 of its landings.
"""

from __future__ import annotations

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_tm as TM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def test_read_raw_u8_gives_the_safe_open_bytes(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(4)
    ts = {"a.u8": torch.randint(0, 255, (5, 7), dtype=torch.uint8, generator=g),
          "b.bf16": torch.randn(3, 4, generator=g).to(torch.bfloat16),
          "c.f32": torch.randn(2, 3, 2, generator=g)}
    path = str(tmp_path / "s.safetensors")
    save_file(ts, path)
    TM._SHARDS.pop(path, None)
    with safe_open(path, framework="pt") as f:
        for k in ts:
            want = f.get_tensor(k).contiguous().view(torch.uint8)
            got = TM.read_raw_u8(path, k)
            assert got.dtype == torch.uint8 and tuple(got.shape) == tuple(want.shape) and torch.equal(got, want), k


def test_load_experts_with_offsets_equals_safe_open_and_parses_each_header_once(tmp_path, monkeypatch):
    import test_formhp_v100_ml5_1220 as V

    d = str(tmp_path / "ml5")
    V.ml5_checkpoint(d)
    spec = TM.Mxfp4Spec(d, 128, 256)
    assert spec.convention == "ml5"
    monkeypatch.setenv("FLLIPER_FORMHP_V100_SHARD_OFFSETS", "0")
    want = spec.load_experts(0, [0, 3, 5])
    monkeypatch.setenv("FLLIPER_FORMHP_V100_SHARD_OFFSETS", "1")
    for k in list(TM._SHARDS):
        TM._SHARDS.pop(k, None)
    parses = []
    real = TM.json.loads
    monkeypatch.setattr(TM.json, "loads", lambda b, *a, **kw: (parses.append(1), real(b, *a, **kw))[1])
    got = spec.load_experts(0, [0, 3, 5])
    got2 = spec.load_experts(1, [1, 2])
    assert len(parses) == 1                                                   # one shard, parsed once for five experts
    for e in (0, 3, 5):
        for p in want[e]:
            for a, b in zip(want[e][p], got[e][p]):
                assert a.dtype == b.dtype == torch.uint8 and torch.equal(a, b), (e, p)
    assert set(got2) == {1, 2}


def test_the_v100_lane_says_the_landing_times_per_card(caplog):
    class _Ing:
        dev = "cuda:3"

        def ingest_checkpoint(self, L, e, slot, stream):
            return 0

    ld = BP.V100CkptLoader.__new__(BP.V100CkptLoader)
    ld.ing, ld.data, ld.stream, ld.orphans_dropped = _Ing(), None, None, 0
    ld.ckpt_stats = {"landed": 0, "ms": 0.0}
    with caplog.at_level(logging.INFO):
        for i in range(5):
            ld._land(0, i, i, None, BP.LN.RING_CKPT)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-V100-CKPT-LOAD" in r.getMessage()]
    assert len(lines) == 1 and "card=cuda:3" in lines[0] and "p50_ms=" in lines[0] and "p90_ms=" in lines[0]   # one line a minute
    assert ld.ckpt_stats["landed"] == 5
