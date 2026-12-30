"""Shared tiny-model kit of the WP11 tests (not a test module).

A 4-layer, 12-expert, top-3 MoE on hidden 16 with a REAL four-tier placement
(``deal_placement``: host / peer1 / peer2 / cpu, different per layer because
the heat is random), the per-tier expert ARENAS built from the tier map (a tier
holds only its own experts -- a peer that reached for a foreign expert would
KeyError), and a dense fp32 reference.

Two expert kinds:
  * ``exact``  relu MLP on integer-valued operands: every float32 intermediate
    is an exact integer / dyadic rational, so ANY grouping or summation order
    gives the same bits -- the dense reference then equals the tiered sum
    bit-for-bit (the WP3 trick);
  * ``swiglu`` realistic fp32 SwiGLU: compared with a tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

from flliper.srt.formhp_placement import (
    GPU_TIERS,
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    PlacementTables,
)
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

L, E, K, H, I = 4, 12, 3, 16, 8
COUNTS = {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2, TIER_CPU: 3}
DT = torch.bfloat16
HOST, P1, P2 = 0, 1, 2


def make_tier_map(seed: int = 0) -> ExpertTierMap:
    """Counts per tier as the real plan, but WHICH experts sit where differs per
    layer (a random permutation per layer): the v1 builder deals one placement
    for all layers, which would hide a layer-indexing bug."""
    rng = np.random.default_rng(seed)
    tier_of = np.full((L, E), TIER_CPU, np.uint8)
    slot_of = np.full((L, E), -1, np.int16)
    cpu_row = np.full((L, E), -1, np.int32)
    for layer in range(L):
        order = rng.permutation(E)
        pos = 0
        for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
            chunk = order[pos : pos + COUNTS[tier]]
            tier_of[layer, chunk] = tier
            slot_of[layer, chunk] = np.arange(COUNTS[tier], dtype=np.int16)
            pos += COUNTS[tier]
        cold = order[pos:]
        cpu_row[layer, cold] = np.arange(cold.size, dtype=np.int32)
    tables = PlacementTables(tier_of, slot_of, cpu_row, dict(COUNTS), "wp11-test")
    tables.validate()
    return ExpertTierMap.from_placement(tables, device="cpu")


@dataclass
class Weights:
    kind: str
    wgu: torch.Tensor  # [L, E, H, 2I]
    wd: torch.Tensor  # [L, E, I, H]
    ws: torch.Tensor  # [H, H] shared expert


def make_weights(kind: str = "exact", seed: int = 1) -> Weights:
    g = torch.Generator().manual_seed(seed)
    if kind == "exact":
        wgu = torch.randint(-2, 3, (L, E, H, 2 * I), generator=g).float()
        wd = torch.randint(-2, 3, (L, E, I, H), generator=g).float()
        ws = torch.randint(-1, 2, (H, H), generator=g).float()
    else:
        wgu = torch.randn(L, E, H, 2 * I, generator=g) * 0.3
        wd = torch.randn(L, E, I, H, generator=g) * 0.3
        ws = torch.randn(H, H, generator=g) * 0.1
    return Weights(kind, wgu, wd, ws)


def expert_forward(wgu: torch.Tensor, wd: torch.Tensor, x: torch.Tensor, kind: str) -> torch.Tensor:
    z = x.float() @ wgu
    if kind == "exact":
        a = torch.relu(z[:, :I])
    else:
        a = torch.nn.functional.silu(z[:, :I]) * z[:, I:]
    return a @ wd


class Arena:
    """One tier's experts only, addressed by arena row (cpu tier: cpu row)."""

    def __init__(self, tier: int, tmap: ExpertTierMap, w: Weights):
        self.kind = w.kind
        self.rows: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        for layer in range(L):
            for e in range(E):
                if int(tmap.tier_of[layer, e]) != tier:
                    continue
                key = int(tmap.cpu_row[layer, e]) if tier == TIER_CPU else int(tmap.slot_of[layer, e])
                assert (layer, key) not in self.rows
                self.rows[(layer, key)] = (w.wgu[layer, e].clone(), w.wd[layer, e].clone())
        self.n_experts = len(self.rows)

    def apply(self, layer: int, slot: int, x: torch.Tensor) -> torch.Tensor:
        wgu, wd = self.rows[(layer, slot)]  # KeyError = a foreign expert was requested
        return expert_forward(wgu, wd, x, self.kind)


def geometry(*, sub_chunk_rows: int = 8, max_decode_rows: int = 4, depth: int = 2) -> FormhpExchangeGeometry:
    base = dict(
        host_rank=HOST, peers=(P1, P2), hidden_size=H, top_k=K, dtype_bytes=2,
        max_decode_rows=max_decode_rows, prefill_sub_chunk_rows=sub_chunk_rows,
        buffer_depth=depth, layers_per_round=L, window_bytes=1,
    )
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def make_h(round_no: int, layer: int, T: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 + round_no * 17 + layer)
    return torch.randint(-3, 4, (T, H), generator=g).float().to(DT)


def make_route(round_no: int, layer: int, T: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Distinct top-K ids per row (int64, like the router) and dyadic weights."""
    g = torch.Generator().manual_seed(5000 + round_no * 31 + layer)
    ids = torch.rand(T, E, generator=g).topk(K).indices
    w = torch.randint(1, 9, (T, K), generator=g).float() / 8.0
    return ids, w


def shared_out(w: Weights, h: torch.Tensor) -> torch.Tensor:
    return h.float() @ w.ws


def dense_reference(w: Weights, layer: int, h: torch.Tensor, ids: torch.Tensor,
                    wt: torch.Tensor, with_shared: bool = True) -> torch.Tensor:
    """Dense fp32 MoE: every lookup against the GLOBAL expert table, no tiers."""
    out = torch.zeros(h.shape[0], H)
    x = h.float()
    for t in range(h.shape[0]):
        for j in range(K):
            e = int(ids[t, j])
            out[t] += wt[t, j] * expert_forward(w.wgu[layer, e], w.wd[layer, e], x[t : t + 1], w.kind)[0]
    if with_shared:
        out = out + shared_out(w, h)
    return out
