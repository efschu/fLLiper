"""Form B WP15 part B3: Marlin masked-id grouped call wrapper (formhp_marlin_grouped).

CPU only. ``fused_marlin_moe`` needs a GPU, so the wrapper's CONTRACT is pinned in two ways:

  * shapes / dtypes / refusals with ``meta`` tensors at the real geometry (hidden 2560, inter 640,
    92 host slots, T=8, top-10): ``check_marlin_call`` and the call path with a recording stub for the
    fused op (argument contract: arena stacks, ``global_num_experts`` = slots, no expert map, filtered-lane
    form active exactly during the call in ``filtered`` mode, -1 lanes zero-weighted);
  * semantics with a torch EMULATION of ``fused_marlin_moe`` (dequantise the Marlin arena, skip id < 0
    lanes, silu(gate) * up, weighted sum): classify (Triton under TRITON_INTERPRET) -> per-tier masked ids
    -> one call per tier arena -> the SUM of the tiers' partial outputs equals the dense reference over all
    experts (fp32, the arenas hold different experts at different slot numbers), in both modes, and the
    compacted wave path (``wave_inputs`` + Marlin->native scratch) equals the masked arena call.

The real kernel's parity is the GPU-window test in test_formhp_wp15_gpu.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flliper.srt.layers.moe.formhp_marlin_grouped as G
import flliper.srt.layers.quantization.nvfp4_expert_layouts as L
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, deal_placement
from flliper.srt.layers.moe import filtered_lanes
from flliper.srt.layers.moe.formhp_classify_kernel import classify_triton
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

E_VAL = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


# ---------------------------------------------------------------------------------------------
# helpers: random experts, dequantisation, emulated fused op, dense reference
# ---------------------------------------------------------------------------------------------
def rand_native(e: int, h: int, i: int, seed: int = 0) -> L.NativeExpertBlock:
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (e, 2 * i, h // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, generator=g)
    # small scales keep the activations O(1); exactly-representable bf16 global scales (Marlin keeps bf16)
    s13 = torch.randint(0x20, 0x34, (e, 2 * i, h // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    s2 = torch.randint(0x20, 0x34, (e, h, i // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    gs13 = torch.randint(32, 96, (e,), generator=g).float() / 64
    gs2 = torch.randint(32, 96, (e,), generator=g).float() / 64
    return L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)


def _fp4(codes_u8: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """native uint8 [E, rows, cols/2] -> float32 [E, rows, cols] (nibble 2j = low)."""
    lo, hi = codes_u8 & 0xF, codes_u8 >> 4
    nib = torch.stack((lo, hi), dim=-1).reshape(codes_u8.shape[0], rows, cols)
    mag = E_VAL[(nib & 7).long()]
    return torch.where((nib & 8) != 0, -mag, mag)


def dequant_native(nb: L.NativeExpertBlock):
    """-> (W13 [E, 2I, H], W2 [E, H, I]) float32 (value x block scale x global scale)."""
    h, i = nb.hidden, nb.inter
    s13 = L.unswizzle_blockscale_batched(nb.s13, 2 * i, h // 16).to(torch.float32)
    s2 = L.unswizzle_blockscale_batched(nb.s2, h, i // 16).to(torch.float32)
    w13 = _fp4(nb.w13, 2 * i, h) * s13.repeat_interleave(16, dim=2) * nb.gs13.reshape(-1, 1, 1)
    w2 = _fp4(nb.w2, h, i) * s2.repeat_interleave(16, dim=2) * nb.gs2.reshape(-1, 1, 1)
    return w13, w2


def _moe(x, w13, w2, ids, weights, gate_first):
    t, k = ids.shape
    i = w2.shape[2]
    out = torch.zeros(t, w2.shape[1], dtype=torch.float32)
    for tt in range(t):
        for kk in range(k):
            e = int(ids[tt, kk])
            if e < 0:
                continue
            hh = w13[e] @ x[tt].float()
            gate, up = (hh[:i], hh[i:]) if gate_first else (hh[i:], hh[:i])
            out[tt] += float(weights[tt, kk]) * (w2[e] @ (F.silu(gate) * up))
    return out


class FusedStub:
    """Torch emulation of ``fused_marlin_moe`` for NVFP4-Marlin (CPU)."""

    def __init__(self):
        self.calls = []

    def __call__(self, hidden_states, w1, w2, w1_scale, w2_scale, gating_output, topk_weights, topk_ids,
                 global_num_experts=-1, expert_map=None, w1_global_scale=None, w2_global_scale=None,
                 workspace=None, num_bits=8, inplace=False, routed_scaling_factor=None, **kw):
        self.calls.append(dict(active=filtered_lanes.is_active(), ids=topk_ids.clone(), weights=topk_weights.clone(),
                               global_num_experts=global_num_experts, expert_map=expert_map, num_bits=num_bits,
                               w1=w1, gating_output=gating_output, compact=bool(kw.get("compact_lanes", False))))
        assert num_bits == 4 and w1_global_scale is not None and expert_map is None
        if hidden_states.device.type == "meta":
            return torch.empty_like(hidden_states)
        mb = L.MarlinExpertBlock(w1, w2, w1_scale, w2_scale, w1_global_scale, w2_global_scale)
        nb = L.marlin_to_native(mb, impl="ref")
        w13, w2d = dequant_native(nb)  # native order [up, gate]
        out = _moe(hidden_states, w13, w2d, topk_ids, topk_weights, gate_first=False)
        return out.to(hidden_states.dtype)


@pytest.fixture
def stub(monkeypatch):
    s = FusedStub()
    monkeypatch.setattr(G, "FUSED_MARLIN_MOE", s)
    return s


# ---------------------------------------------------------------------------------------------
# meta tensors at the real geometry
# ---------------------------------------------------------------------------------------------
def meta_arena(s=92, h=2560, i=640) -> L.MarlinExpertBlock:
    m = lambda *shape, dt: torch.empty(*shape, dtype=dt, device="meta")
    return L.MarlinExpertBlock(
        w13=m(s, h // 16, 4 * i, dt=torch.int32), w2=m(s, i // 16, 2 * h, dt=torch.int32),
        s13=m(s, h // 16, 2 * i, dt=torch.float8_e4m3fn), s2=m(s, i // 16, h, dt=torch.float8_e4m3fn),
        gs13=m(s, 1, dt=torch.bfloat16), gs2=m(s, 1, dt=torch.bfloat16),
    )


def meta_call(t=8, k=10, h=2560):
    x = torch.empty(t, h, dtype=torch.bfloat16, device="meta")
    ids = torch.empty(t, k, dtype=torch.int32, device="meta")
    w = torch.empty(t, k, dtype=torch.float32, device="meta")
    return x, ids, w


def test_meta_shapes_real_geometry_plan():
    plan = G.check_marlin_call(*(lambda x, ids, w: (x, meta_arena(), ids, w))(*meta_call()))
    assert (plan.tokens, plan.topk, plan.slots, plan.hidden, plan.inter) == (8, 10, 92, 2560, 640)
    assert plan.output_shape == (8, 2560) and plan.mode == "filtered"  # 26.10.: filtered is the default form (formhp-n compact is opt-in)
    assert plan.block_size_m == 8  # 8*10/92 per block of 8 < 0.9: the small-M form of the decode window
    big = G.check_marlin_call(*(lambda x, ids, w: (x, meta_arena(134), ids, w))(*meta_call(t=4096)))
    assert big.block_size_m == 64


def test_meta_call_goes_through_the_fused_op_contract(stub):
    x, ids, w = meta_call()
    arena = meta_arena()
    out = G.marlin_masked_moe(x, arena, ids, w)
    assert out.device.type == "meta" and tuple(out.shape) == (8, 2560) and out.dtype == torch.bfloat16
    call = stub.calls[-1]
    assert call["active"] is True and call["compact"] is False, "default = filtered-lane form (26.10.), no compact call"
    assert call["global_num_experts"] == 92 and call["expert_map"] is None and call["num_bits"] == 4
    assert call["w1"] is arena.w13
    G.marlin_masked_moe(x, arena, ids, w, mode="compact")
    call = stub.calls[-1]
    assert call["compact"] is True and call["active"] is False, "opt-in compact call, no filtered-lane mask"
    G.marlin_masked_moe(x, arena, ids, w, mode="filtered")
    call = stub.calls[-1]
    assert call["active"] is True and call["compact"] is False, "filtered-lane form must be active during the call"
    assert not filtered_lanes.is_active(), "context must be left after the call"
    G.marlin_masked_moe(x, arena, ids, w, mode="zero_row")
    assert stub.calls[-1]["active"] is False and stub.calls[-1]["compact"] is False


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda a, x, ids, w: (a, x.float(), ids, w), "bf16/fp16"),
        (lambda a, x, ids, w: (a, x, ids.long(), w), "int32"),
        (lambda a, x, ids, w: (a, x, ids[:, :9], w), "topk_weights"),
        (lambda a, x, ids, w: (a, x[:, :2048], ids, w), "arena hidden"),
        (lambda a, x, ids, w: (a, x[:5], ids, w), "ids_local must be"),
        (lambda a, x, ids, w: (meta_arena(h=2048), x, ids, w), "arena hidden"),
    ],
)
def test_contract_refusals(mutate, match):
    x, ids, w = meta_call()
    a, x, ids, w = mutate(meta_arena(), x, ids, w)
    with pytest.raises(G.MarlinCallError, match=match):
        G.check_marlin_call(x, a, ids, w)


def test_arena_shape_and_dtype_refusals():
    x, ids, w = meta_call()
    a = meta_arena()
    a.s13 = torch.empty(92, 160, 1281, dtype=torch.float8_e4m3fn, device="meta")
    with pytest.raises(G.MarlinCallError, match=r"arena\.s13 shape"):
        G.check_marlin_call(x, a, ids, w)
    a = meta_arena()
    a.s2 = torch.empty(92, 40, 2560, dtype=torch.bfloat16, device="meta")
    with pytest.raises(G.MarlinCallError, match="float8_e4m3fn"):
        G.check_marlin_call(x, a, ids, w)
    a = meta_arena()
    a.gs13 = torch.empty(92, dtype=torch.bfloat16, device="meta")
    with pytest.raises(G.MarlinCallError, match=r"gs13 must be \[S, 1\]"):
        G.check_marlin_call(x, a, ids, w)
    with pytest.raises(G.MarlinCallError, match="mode"):
        G.check_marlin_call(x, meta_arena(), ids, w, mode="fast")


# ---------------------------------------------------------------------------------------------
# semantics: tier partials sum to the dense MoE
# ---------------------------------------------------------------------------------------------
H, I, E, T, K = 128, 64, 12, 6, 3
CAPS = {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2, TIER_CPU: 3}


def _setup(seed=0):
    nb = rand_native(E, H, I, seed)
    heat = np.random.default_rng(seed).integers(0, 1000, (1, E))
    tables = deal_placement(heat, CAPS, num_experts=E, num_layers=1, heat_source="wp15-test")
    tmap = ExpertTierMap.from_placement(tables, device="cpu")
    marlin_all = L.native_to_marlin(nb)
    arenas = {}
    experts_of = {}
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        members = [e for e in range(E) if int(tmap.tier_of[0, e]) == t]
        members.sort(key=lambda e: int(tmap.slot_of[0, e]) if t != TIER_CPU else int(tmap.cpu_row[0, e]))
        experts_of[t] = members
        arenas[t] = marlin_all.select(members)  # arena slot s holds expert members[s]
    return nb, tmap, arenas, experts_of


def _inputs(seed):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, H, generator=g)).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).to(torch.int64)
    w = torch.rand(T, K, generator=g)
    return x, ids, w


def _dense(nb, x, ids, w):
    w13, w2 = dequant_native(nb)
    return _moe(x, w13, w2, ids, w, gate_first=False)


@pytest.mark.parametrize("mode", ["compact", "filtered", "zero_row"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tier_partials_sum_to_dense_moe(stub, mode, seed):
    nb, tmap, arenas, experts_of = _setup(seed)
    x, ids, w = _inputs(seed)
    win = classify_triton(tmap, 0, ids)
    total = torch.zeros(T, H, dtype=torch.float32)
    nonempty = 0
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        local = win.ids_by_tier[t]
        nonempty += int((local >= 0).any())
        total += G.marlin_masked_moe(x, arenas[t], local, w, mode=mode).float()
    assert nonempty >= 3, "the test must exercise several tiers"
    ref = _dense(nb, x, ids, w)
    # output is rounded to bf16 by the emulated op: compare in bf16 resolution
    torch.testing.assert_close(total, ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))
    # lane contract seen by the fused op
    host_call = [c for c in stub.calls][0]
    assert host_call["active"] is (mode == "filtered") and host_call["compact"] is (mode == "compact")
    if mode == "compact":
        assert bool((host_call["ids"] == -1).any()), "compact: the runner derives the structure from the -1 lanes"
    if mode == "filtered":
        assert bool((host_call["ids"] == -1).any()) and bool((host_call["weights"][host_call["ids"] == -1] == 0).all())
    elif mode == "zero_row":
        assert bool((host_call["ids"] >= 0).all()), "zero_row mode never hands a -1 lane to the runner"


def test_masked_call_only_touches_the_local_tier(stub):
    nb, tmap, arenas, experts_of = _setup(4)
    x, ids, w = _inputs(4)
    win = classify_triton(tmap, 0, ids)
    out = G.marlin_masked_moe(x, arenas[TIER_PEER1], win.ids_by_tier[TIER_PEER1], w)
    # lanes of other tiers contribute nothing: equals the dense MoE restricted to peer1's experts
    keep = win.mask(TIER_PEER1)
    restricted = _dense(nb, x, torch.where(keep, ids, torch.full_like(ids, -1)), w)
    torch.testing.assert_close(out.float(), restricted, rtol=2e-2, atol=2e-2 * float(restricted.abs().max() + 1e-6))
    # all ids -1: exact zero
    z = G.marlin_masked_moe(x, arenas[TIER_PEER2], torch.full((T, K), -1, dtype=torch.int32), w)
    assert float(z.abs().max()) == 0.0


def test_wave_scratch_path_equals_masked_arena_call(stub):
    """wave_inputs + Marlin->native scratch addressed by compact ids == the masked arena call (host tier)."""
    from flliper.srt.layers.quantization.nvfp4_expert_layout_kernels import marlin_to_native_gpu

    nb, tmap, arenas, experts_of = _setup(6)
    x, ids, w = _inputs(6)
    win = classify_triton(tmap, 0, ids)
    t = TIER_HOST
    cap = CAPS[t]
    slots, compact = G.wave_inputs(win, t, cap)
    assert slots.dtype == torch.int32 and tuple(slots.shape) == (cap,) and compact.dtype == torch.int32
    n_uniq = int(win.uniq_count[t])
    assert 0 < n_uniq <= cap
    scratch = marlin_to_native_gpu(arenas[t], ids=slots.tolist())
    w13, w2 = dequant_native(scratch)
    via_scratch = _moe(x, w13, w2, compact, torch.where(compact >= 0, w, torch.zeros_like(w)), gate_first=False)
    via_arena = G.marlin_masked_moe(x, arenas[t], win.ids_by_tier[t], w).float()
    torch.testing.assert_close(via_scratch, via_arena, rtol=2e-2, atol=2e-2 * float(via_arena.abs().max() + 1e-6))
    # the scratch holds exactly the arena slots of the unique experts, in ascending expert order
    want = [int(tmap.slot_of[0, e]) for e in win.uniq_expert[t, :n_uniq].tolist()]
    assert slots[:n_uniq].tolist() == want
    with pytest.raises(G.MarlinCallError, match="capacity"):
        G.wave_inputs(win, t, 0)
