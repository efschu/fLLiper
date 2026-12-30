"""formhp-pf2b-runner-1108 S1f (part 3): the row -> expert assignment of an owner for PREFILL widths, ON THE CARD, with fixed shapes and no host
sync -- the precondition of the owner service's device form (formhp_pf2b_owner: the chain enqueues a window's experts BEFORE its request has
arrived, so nothing may read the request on the host).

Today the peer's prefill path classifies on the host (formhp_pfcpp.peer_classify: row counts / expert ids read back), the decode peer graph
already does it on the device for decode widths. For a stage window of up to ``max_rows`` rows this module gives, from the window's top-k ids
and weights and the layer's expert -> owner table:

* ``owned``      [T, K] bool   which (row, k) pairs this card computes;
* ``rows``       [max_rows] i32 the rows with at least one owned expert, compacted in order, -1 padded (cumsum + scatter, never nonzero);
* ``ids``/``w``  [max_rows, K]  their top-k ids (-1 where not owned) and weights (0 there) -- what a compact seat (V100 x4) receives;
* ``counts``     [E] i32        selections per expert of this card (0 for foreign experts) -- the per-expert sizes a Marlin MoE launch needs;
* ``n_rows``     [1] i32        how many of ``rows`` are real (a device tensor; the host never reads it in the hot path).

A FULL seat (3080, V100 x16: every row travels) uses ``owned`` / ``counts`` on the uncompacted window. Every shape depends only on (T, K, E,
max_rows), so the whole thing can be enqueued ahead and captured in a CUDA graph per width.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class OwnerRoute(NamedTuple):
    owned: torch.Tensor
    rows: torch.Tensor
    ids: torch.Tensor
    w: torch.Tensor
    counts: torch.Tensor
    n_rows: torch.Tensor


def owner_route(topk_ids: torch.Tensor, topk_w: torch.Tensor, owner_of: torch.Tensor, card: int, max_rows: int) -> OwnerRoute:
    """``topk_ids`` [T, K] int (global expert ids), ``topk_w`` [T, K], ``owner_of`` [E] int (the card owning each expert of this layer, the
    episode's table), ``card`` = this owner. ``max_rows`` >= T (the window's slot stride)."""
    T, K = topk_ids.shape
    E = owner_of.shape[0]
    dev = topk_ids.device
    ids64 = topk_ids.to(torch.int64)
    owned = owner_of.to(torch.int64)[ids64] == int(card)                       # [T, K]
    hit = owned.any(dim=1)                                                     # [T]
    pos = torch.cumsum(hit.to(torch.int64), dim=0) - 1                          # target slot of a hit row
    dump = torch.full_like(pos, int(max_rows))                                  # non-hit rows land in the dump slot
    tgt = torch.where(hit, pos, dump)
    rows = torch.full((int(max_rows) + 1,), -1, dtype=torch.int32, device=dev)
    rows.scatter_(0, tgt, torch.arange(T, dtype=torch.int32, device=dev))
    ids_m = torch.where(owned, ids64, torch.full_like(ids64, -1)).to(torch.int32)
    w_m = torch.where(owned, topk_w, torch.zeros_like(topk_w))
    ids_c = torch.full((int(max_rows) + 1, K), -1, dtype=torch.int32, device=dev)
    w_c = torch.zeros((int(max_rows) + 1, K), dtype=topk_w.dtype, device=dev)
    ids_c.scatter_(0, tgt.unsqueeze(1).expand(T, K), ids_m)
    w_c.scatter_(0, tgt.unsqueeze(1).expand(T, K), w_m)
    counts = torch.zeros(E + 1, dtype=torch.int32, device=dev)
    counts.scatter_add_(0, (ids_m.to(torch.int64) + 1).reshape(-1), torch.ones(T * K, dtype=torch.int32, device=dev))
    n_rows = hit.to(torch.int32).sum().reshape(1)
    # slot max_rows is the dump of the non-hit rows; it is cut off
    return OwnerRoute(owned=owned, rows=rows[:max_rows], ids=ids_c[:max_rows], w=w_c[:max_rows], counts=counts[1:], n_rows=n_rows)
