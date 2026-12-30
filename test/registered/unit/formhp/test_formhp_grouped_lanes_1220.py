# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (e29a): the grouped-blk tier call (``grouped_gpu.masked_moe``) computes all K lanes of a window in THREE launches (the first
GEMM over (T x K, I / R), the down projection over (T x K, H / R) into one y per lane, the combine over (T, H / R) in ascending k) instead of
2 K -- the SAME BITS as the per-lane loop of before (``masked_moe_per_lane``, kept as this reference).

Device 20.12.2026 (boot ``…_betrieb_1220_102512``): the zero-copy assist's format path ran its 20 launches a layer as captured graph
nodes with nothing owned -- GRAPHCLOCK ``host_zc_ms`` 0.72-0.75 (0.05 without it), the 3080s' ``peer_wait_ms`` 1.73-2.00 (0.98), decode
113.9-117.2 against 129.4. The programs of a dead lane return at once; the nodes are what cost.

Pinned here (CPU, Triton interpreter, plain pytest, never -n): the one-matrix kind of Mistral Large 5 (MXFP4, clamped_relu2) and the gated
SwiGLU kind (int4), with and without the per-slot factors, windows with dead lanes, an expert in several lanes and tokens, an all-dead window,
the routed scaling and the fp32 add -- bit for bit, and the tolerance contract (formhp_tolerance.tol_pair) on top. MUTANT (by hand): the
combine in descending k -> other bits.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.descriptor import FormatDescriptor as FD  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4  # noqa: E402
from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2, ExpertKind  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

H, I, N = 128, 64, 5
ONE = ExpertKind(1, ACT_CLAMPED_RELU2, 16.0)
GATED = ExpertKind()
CASES = [("mxfp4-one-matrix", mxfp4.MXFP4_DESC, ONE), ("int4-gated", FD("int-sym", 4, 32, "bfloat16", "ct-int-quantized"), GATED)]


def _block(d, kind, factors: bool, seed=3):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(N):
        up = gc.synthetic_record(d, I, H, g)
        down = gc.synthetic_record(d, H, I, g)
        gate = gc.synthetic_record(d, I, H, g) if int(kind.shards) == 2 else None
        rows.append(gc.cpu_rows(d, gate, up, down))
    w13 = torch.stack([r.gu for r in rows])
    w2 = torch.stack([r.down for r in rows])
    if not factors:
        return gg.GroupedBlkBlock(w13, w2, d)
    f = lambda lo: (torch.rand(N, generator=g) * 0.5 + lo).float()  # noqa: E731
    return gg.GroupedBlkBlock(w13, w2, d, f(0.75), f(0.5), f(0.9))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


WINDOWS = {
    "dead lanes and repeats": [[0, 2, -1], [1, 1, 4], [-1, -1, -1], [3, 0, 2]],
    "one expert everywhere": [[4, -1, 4], [4, 4, -1], [-1, 4, 4], [4, 4, 4]],
    "all dead": [[-1, -1, -1]] * 4,
}


@pytest.mark.parametrize("factors", [False, True], ids=["no-factors", "factors"])
@pytest.mark.parametrize("name,d,kind", CASES, ids=[c[0] for c in CASES])
def test_e29a_three_launches_are_the_per_lane_loop_bit_for_bit(name, d, kind, factors):
    blk = _block(d, kind, factors)
    g = torch.Generator().manual_seed(29)
    x = (torch.randn(4, H, generator=g) * 0.6).to(torch.bfloat16)
    for wname, slots in WINDOWS.items():
        s = torch.tensor(slots, dtype=torch.int32)
        w = torch.rand(4, 3, generator=g) + 0.05
        got = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind)
        ref = gg.masked_moe_per_lane(x, blk, s, w, out_fp32=True, kind=kind)
        ok, why, worst = tol_pair(ref, got)
        assert ok, f"{name} / {wname}: tolerance {why} (worst {worst:.3g})"
        assert torch.equal(_bits(got), _bits(ref)), f"{name} / {wname}: the three launches differ from the per-lane loop"
        if wname == "all dead":
            assert not got.abs().any()                                        # dead lanes add exactly 0
    # the routed scaling and the fp32 add of the caller (the host total), and the dtype of the hidden states without out_fp32
    s = torch.tensor(WINDOWS["dead lanes and repeats"], dtype=torch.int32)
    w = torch.rand(4, 3, generator=g) + 0.05
    a = torch.randn(4, H, generator=g)
    got = gg.masked_moe(x, blk, s, w, out_fp32=True, add=a, routed_scaling_factor=0.75, kind=kind)
    ref = gg.masked_moe_per_lane(x, blk, s, w, out_fp32=True, add=a, routed_scaling_factor=0.75, kind=kind)
    assert torch.equal(_bits(got), _bits(ref))
    got16 = gg.masked_moe(x, blk, s, w, kind=kind)
    assert got16.dtype == torch.bfloat16 and torch.equal(got16, gg.masked_moe_per_lane(x, blk, s, w, kind=kind))


def test_e29a_more_tokens_than_a_row_tile_and_many_lanes():
    """T = 9 tokens, K = 6 lanes (the grids' first axis T x K = 54), H / R and I / R tails -- the same bits."""
    d, kind = mxfp4.MXFP4_DESC, ONE
    blk = _block(d, kind, True, seed=5)
    g = torch.Generator().manual_seed(31)
    x = (torch.randn(9, H, generator=g) * 0.6).to(torch.bfloat16)
    s = torch.randint(-1, N, (9, 6), generator=g, dtype=torch.int32)
    w = torch.rand(9, 6, generator=g) + 0.05
    got = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind)
    ref = gg.masked_moe_per_lane(x, blk, s, w, out_fp32=True, kind=kind)
    assert torch.equal(_bits(got), _bits(ref))
