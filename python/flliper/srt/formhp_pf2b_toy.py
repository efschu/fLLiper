"""formhp-pf2b-runner-1108: a TORCH toy model with the structure of the NF stage pipeline, for the device runner's coherence checks on the CPU
(tests) and on the cards. Not a model of the numbers -- of the DEPENDENCIES:

* every 4th layer "QSA": out_t = x_t + mean(v_0 .. v_t) over the WHOLE prefix of the layer (v = x Wv) -- a running sum + count per (card,
  layer): every micro-batch of the layer must run on one card, in order (the KV of a stage);
* the other layers "GDN": s_t = a s_{t-1} + x_t Wg, out_t = x_t + s_t -- a recurrent state per (card, layer), vectorised over the micro-batch
  (decay matrix), carried across micro-batches;
* a router (top-2 of E) and experts tanh(out We[e]) OWNED by the cards (owner table) -- the MoE exchange.
fp32 throughout (the coherence gate compares a pipelined run with a sequential one; TF32 is the caller's switch).
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import torch


class TorchToy:
    def __init__(self, rows: Sequence[int], *, layers: int, dim: int, experts: int, topk: int, owners: Sequence[str],
                 devices: Mapping[str, torch.device], seed: int = 0, decay: float = 0.9,
                 expert_counts: "Sequence[int] | None" = None):
        g = torch.Generator().manual_seed(seed)
        L, D, E = int(layers), int(dim), int(experts)
        self.L, self.D, self.E, self.K, self.a = L, D, E, int(topk), float(decay)
        self.qsa = [(l % 4) == 3 for l in range(L)]
        sc = D ** -0.5
        cpu = dict(Wv=torch.randn(L, D, D, generator=g) * sc, Wg=torch.randn(L, D, D, generator=g) * sc * 0.5,
                   Wr=torch.randn(L, D, E, generator=g), We=torch.randn(L, E, D, D, generator=g) * sc)
        self.owners = list(owners)
        if expert_counts is None:
            self.owner_of = torch.arange(E) % len(self.owners)         # expert e -> owner index (round robin)
        else:                                                          # the first counts[0] experts to owner 0, the next counts[1] to owner 1, ...
            if sum(int(c) for c in expert_counts) != E:
                raise ValueError(f"expert_counts {list(expert_counts)} must sum to {E}")
            self.owner_of = torch.cat([torch.full((int(c),), i, dtype=torch.long) for i, c in enumerate(expert_counts)])
        self.devices = dict(devices)
        self.w: Dict[str, Dict[str, torch.Tensor]] = {}
        for c, dev in self.devices.items():
            self.w[c] = {k: v.to(dev) for k, v in cpu.items()}
        self.x0 = torch.randn(sum(int(r) for r in rows), D, generator=g)
        self.off = [0]
        for r in rows:
            self.off.append(self.off[-1] + int(r))
        self.kv_sum: Dict[Tuple[str, int], torch.Tensor] = {}
        self.kv_n: Dict[Tuple[str, int], int] = {}
        self.st: Dict[Tuple[str, int], torch.Tensor] = {}

    def embed(self, mb: int) -> torch.Tensor:
        return self.x0[self.off[mb]:self.off[mb + 1]].clone()

    def dense(self, card: str, layer: int, mb: int, x: torch.Tensor):
        w = self.w[card]
        T = x.shape[0]
        if self.qsa[layer]:
            v = x @ w["Wv"][layer]
            s0 = self.kv_sum.get((card, layer))
            n0 = self.kv_n.get((card, layer), 0)
            cs = torch.cumsum(v, dim=0) + (s0 if s0 is not None else 0.0)
            cnt = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).unsqueeze(1) + n0
            self.kv_sum[(card, layer)] = cs[-1].clone()
            self.kv_n[(card, layer)] = n0 + T
            return x + cs / cnt, v
        u = x @ w["Wg"][layer]
        t = torch.arange(T, device=x.device, dtype=x.dtype)
        A = torch.tril(self.a ** (t.unsqueeze(1) - t.unsqueeze(0)).clamp(min=0))
        s = A @ u
        s0 = self.st.get((card, layer))
        if s0 is not None:
            s = s + (self.a ** (t + 1)).unsqueeze(1) * s0
        self.st[(card, layer)] = s[-1].clone()
        return x + s, None

    def route(self, layer: int, out: torch.Tensor):
        dev = out.device
        card = next(c for c, d in self.devices.items() if d == dev)
        logits = out @ self.w[card]["Wr"][layer]
        val, ids = torch.topk(logits, self.K, dim=1)
        return ids, torch.softmax(val, dim=1)

    def experts(self, card: str, layer: int, out: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        me = self.owners.index(card)
        We = self.w[card]["We"][layer]
        y = torch.zeros_like(out)
        for e in range(self.E):
            if int(self.owner_of[e]) != me:
                continue
            gate = (w * (ids == e)).sum(dim=1, keepdim=True)          # 0 where e is not among the row's top-k
            y = y + gate * torch.tanh(out @ We[e])
        return y

    def state(self, card: str, layer: int) -> torch.Tensor:
        return self.st[(card, layer)]

    def kv_total(self, card: str, layer: int) -> torch.Tensor:
        return self.kv_sum[(card, layer)]


def sequential(model: TorchToy, card: str, n_mb: int):
    """Every layer of every micro-batch on one card, in order (the reference)."""
    out = {}
    for j in range(n_mb):
        h = model.embed(j).to(model.devices[card])
        for l in range(model.L):
            o, _ = model.dense(card, l, j, h)
            ids, w = model.route(l, o)
            h = o + _all_experts(model, card, l, o, ids, w)
        out[j] = h
    return out


def _all_experts(model: TorchToy, card: str, layer: int, out, ids, w):
    """Every expert's contribution computed on ``card`` (the reference has no owners)."""
    We = model.w[card]["We"][layer]
    y = torch.zeros_like(out)
    for e in range(model.E):
        gate = (w * (ids == e)).sum(dim=1, keepdim=True)
        y = y + gate * torch.tanh(out @ We[e])
    return y
