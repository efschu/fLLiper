#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline logit-KLD of the DFlash2 drafter: each FLLIPER_FORMHP_DRAFT_QUANT mode vs BF16, on the CPU.

formhp-draftq-1030. The window measures the
real thing (accept len, FORMHP-DSTEP draft_gpu_ms, VRAM); this script ranks the modes BEFORE the window by how far
their numerics move the drafter's output, with no GPU:

* the REAL ``DFlash2DraftModel`` of this tree, built on the CPU (tp_size 1, as on the Form B solo host) and loaded
  through its own ``load_weights`` from the BF16 checkpoint;
* every ``RadixAttention`` replaced by a torch stub with the DFLASH materialisation semantics of
  ``dflash_worker_v2._append_target_hidden_sequential``: per layer the context K/V are
  ``kv_proj_only(project_target_hidden(features)) -> apply_k_norm -> apply_k_rope(ctx positions)``; the draft block
  ``[anchor, mask x 7]`` at positions ``p .. p+7`` attends NON-causally (``AttentionType.ENCODER_ONLY``) over
  ``[context 0..p-1 ; block]``, GQA, ``attn.scaling``, the layer's sliding window (window_left convention);
* every ``LinearBase`` served by an emulating method: ``F.linear(fake_quant_act(x, mode), emulate_weight(W, mode))``
  from ``flliper.srt.formhp_draft_quant`` -- the SAME quantisers the runtime loader runs (per-row codes, fp32 scale for
  the W8A8 modes, bf16 scale for the Marlin W8A16 modes) and the per-token activation quantiser of the W8A8 kernels.
  The reference is the same method with mode ``bf16`` (so ``bf16`` vs ``bf16`` is exactly 0, bit for bit). A module
  whose shard the mode's kernel would refuse (``formhp_draft_quant.shape_ok``) stays BF16, as at run time;
* logits = draft hidden (block positions 1..7) x the TARGET lm_head (the drafter has none), in fp32.

Metrics per mode, over all (prompt, anchor, draft position): KLD(P_bf16 || P_mode) mean / p50 / p95 / max, top-1
agreement, top-16 candidate overlap (DFlash2 keeps ``selector_top_k`` = 16 candidates per slot), relative error of the
draft hidden, and the greedy SELECTOR PATH (the model's own ``compute_candidates`` + ``build_lattice`` +
``sample_path``): per-slot agreement and the mean matching prefix (a proxy for the accept-length loss).

Context features. The real ones are the HC-mean outputs of target layers 5/15/25/35/45 (12800 = 5 x 2560 per token),
which need the 80 B target. ``--features <file.pt>`` takes a dump ``{"target_hidden": [T, 12800], "input_ids": [T]}``;
WITHOUT it the script uses a PROXY (default): the target's input embedding of each prompt token, RMS-normalised,
concatenated 5 times. ``fc`` is followed by an RMSNorm and the W8A8 activation quantisers are per token, so the proxy's
scale does not matter -- its DIRECTION does: proxy numbers rank the modes against each other, they are not the
drafter's true KLD on live traffic. The output says which features were used.

Memory: one model (BF16, ~1.15 GiB) + the BF16 head (~1.2 GiB); the weights are restored per mode through
``load_weights`` and emulated in place; the reference is kept as hidden states only; logits are formed in vocab chunks.

Usage (paths of the NF Form B profile; on the rig they are bind-mounted from /mnt/fast):
  PYTHONPATH=<worktree>/python /srv/flliper/shvllm/.venv/bin/python devtools/formhp_draft_quant_kld.py \
      --draft <DFlash2 dir> --target <target dir or a safetensors file with embed_tokens + lm_head> \
      [--tokenizer <dir>] [--modes fp8_w8a8,fp8_w8a16,int8_w8a16,int8_w8a8] [--prompts file.txt] \
      [--features dump.pt] [--anchors-per-prompt 8] [--json out.json]
"""

from __future__ import annotations

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # the dflash conv / selector are torch.compile'd; eager on the CPU

import argparse
import contextlib
import glob
import json
import sys
import time
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from flliper.srt import formhp_draft_quant as dq

BLOCK = 8  # The DFlash2 draft block stays 8 tokens
QUANT_MODES = tuple(m for m in dq.MODES if m != "bf16")

DEFAULT_PROMPTS = (
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n",
    "import numpy as np\n\ndef softmax(x, axis=-1):\n    x = x - x.max(axis=axis, keepdims=True)\n",
    "Solve for x: 3x + 7 = 22. First subtract 7 from both sides, which gives 3x = 15. Then divide by 3, so",
    "The integral of x^2 from 0 to 3 equals [x^3/3] evaluated between the bounds, that is 27/3 - 0 = 9. Next we",
    "The history of the Roman Empire spans more than a thousand years, from the founding of the city to the fall",
    "Write a short email to a colleague asking whether the quarterly report can be moved to next Tuesday, because",
    "Die Bundesrepublik Deutschland ist ein föderaler Staat mit sechzehn Ländern. Jedes Land hat eine eigene",
    "Erkläre in einfachen Worten, wie ein Kühlschrank funktioniert: Ein Kältemittel zirkuliert durch einen",
)


# ===================================================================================================== build / load
def _config_from_json(path: str) -> SimpleNamespace:
    with open(path) as fh:
        raw = json.load(fh)
    return SimpleNamespace(**raw)


@contextlib.contextmanager
def cpu_parallel_context():
    """tp_size 1 parallel context + stubbed TP group (no collective is ever issued) + overridable server args, held
    for the whole run (construction AND forward: the row-parallel linears ask for the group in forward)."""
    import flliper.srt.layers.linear as linear_mod
    import flliper.srt.layers.vocab_parallel_embedding as vpe_mod
    from flliper.srt.runtime_context import get_context, get_parallel

    sa = get_context().override_server_args()
    sa.install()
    try:
        with contextlib.ExitStack() as st:
            for mod in (vpe_mod, linear_mod):
                st.enter_context(patch.object(mod, "get_tp_group", lambda: None))
            st.enter_context(get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0))
            yield
    finally:
        sa.restore()


def build_model(config, dtype: torch.dtype = torch.bfloat16):
    """The tree's DFlash2DraftModel with parameters in ``dtype`` (call inside ``cpu_parallel_context``)."""
    from flliper.srt.models import dflash as dflash_mod

    dflash_mod._flashinfer_top_k = None  # the CPU top-k (torch.topk); flashinfer's runs on CUDA tensors only
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = dflash_mod.DFlash2DraftModel(config)
    finally:
        torch.set_default_dtype(prev)
    model.eval()
    install_stub_attention(model)
    return model


def iter_safetensors(path_or_dir: str) -> Iterable[Tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    files = sorted(glob.glob(os.path.join(path_or_dir, "*.safetensors"))) if os.path.isdir(path_or_dir) else [path_or_dir]
    for f in files:
        with safe_open(f, framework="pt") as fh:
            for name in fh.keys():
                yield name, fh.get_tensor(name)


# ===================================================================================================== attention stub
class SdpaStubAttention(nn.Module):
    """Stand-in for ``RadixAttention`` on the CPU: the block's queries attend over the layer's materialised context
    K/V (``ctx_k``/``ctx_v`` [T, KV, D], positions ``ctx_pos``) and the block's own K/V, non-causal (ENCODER_ONLY) or
    causal (DECODER), with the sliding window ``window_left`` (keys with q_pos - k_pos > window_left are masked)."""

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, scaling: float, window_left: int,
                 causal: bool):
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = int(num_heads), int(num_kv_heads), int(head_dim)
        self.scaling, self.window_left, self.causal = float(scaling), int(window_left), bool(causal)
        self.layer_id = -1  # RadixAttention's name for its layer (models/dflash.py reads it for the draft's clock); no layer here
        self.ctx_k: Optional[torch.Tensor] = None
        self.ctx_v: Optional[torch.Tensor] = None
        self.ctx_pos: Optional[torch.Tensor] = None
        self.block_pos: Optional[torch.Tensor] = None

    def forward(self, q, k, v, forward_batch=None, **_kw):
        n = q.shape[0]
        qh = q.reshape(n, self.num_heads, self.head_dim)
        kb = k.reshape(n, self.num_kv_heads, self.head_dim)
        vb = v.reshape(n, self.num_kv_heads, self.head_dim)
        if self.ctx_k is not None and self.ctx_k.shape[0]:
            keys = torch.cat([self.ctx_k.to(kb.dtype), kb], 0)
            vals = torch.cat([self.ctx_v.to(vb.dtype), vb], 0)
            kpos = torch.cat([self.ctx_pos, self.block_pos], 0)
        else:
            keys, vals, kpos = kb, vb, self.block_pos
        out = attention_reference(qh, keys, vals, self.block_pos, kpos, self.scaling, self.window_left, self.causal)
        return out.reshape(n, self.num_heads * self.head_dim).to(q.dtype)


def attention_reference(q, keys, vals, qpos, kpos, scaling: float, window_left: int, causal: bool) -> torch.Tensor:
    """q [N, H, D], keys/vals [M, KV, D] -> [N, H, D]; GQA by head groups, fp32 softmax (as the GPU kernels)."""
    h, kvh = q.shape[1], keys.shape[1]
    rep = h // kvh
    kx = keys.repeat_interleave(rep, dim=1).float()   # [M, H, D]
    vx = vals.repeat_interleave(rep, dim=1).float()
    scores = torch.einsum("nhd,mhd->hnm", q.float(), kx) * scaling
    diff = qpos.view(-1, 1) - kpos.view(1, -1)          # [N, M]
    mask = torch.zeros_like(diff, dtype=torch.bool)
    if window_left is not None and window_left >= 0:
        mask |= diff > window_left
    if causal:
        mask |= diff < 0
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hnm,mhd->nhd", probs, vx)


def install_stub_attention(model) -> None:
    from flliper.srt.layers.radix_attention import AttentionType

    for layer in model.layers:
        a = layer.self_attn
        r = a.attn
        window = getattr(r, "sliding_window_size", None)
        window = -1 if window is None else int(window)
        causal = getattr(a, "attn_type", AttentionType.ENCODER_ONLY) == AttentionType.DECODER
        a.attn = SdpaStubAttention(a.num_heads, a.num_kv_heads, a.head_dim, a.scaling, window, causal)


@torch.no_grad()
def materialize_context(model, features: torch.Tensor, positions: torch.Tensor) -> None:
    """``_append_target_hidden_sequential`` without the pool: per layer K/V of the context tokens into the stub."""
    ctx_hidden = model.project_target_hidden(features)
    for layer in model.layers:
        a = layer.self_attn
        k, v = a.kv_proj_only(model.prepare_context_hidden_for_kv(layer, ctx_hidden))
        k = a.apply_k_norm(k)
        k = a.apply_k_rope(positions, k)
        a.attn.ctx_k = k.reshape(-1, a.num_kv_heads, a.head_dim)
        a.attn.ctx_v = v.reshape(-1, a.num_kv_heads, a.head_dim)
        a.attn.ctx_pos = positions


def _set_context_window(model, upto: int, block_pos: torch.Tensor, full) -> None:
    for layer, (k, v, pos) in zip(model.layers, full):
        st = layer.self_attn.attn
        st.ctx_k, st.ctx_v, st.ctx_pos = k[:upto], v[:upto], pos[:upto]
        st.block_pos = block_pos


def _snapshot_context(model):
    return [(l.self_attn.attn.ctx_k, l.self_attn.attn.ctx_v, l.self_attn.attn.ctx_pos) for l in model.layers]


@torch.no_grad()
def draft_block_hidden(model, block_embeds: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    ids = torch.zeros(positions.shape[0], dtype=torch.long)
    out = model.forward(ids, positions, None, input_embeds=block_embeds)
    return out.hidden_states


# ===================================================================================================== emulation
class EmuLinearMethod:
    """``apply`` = the numerics of a draft-quant mode on a weight that ALREADY holds the emulated (dequantised) values."""

    def __init__(self, mode: str):
        self.mode = mode

    def apply(self, layer, x, bias=None):
        return F.linear(dq.fake_quant_act(x, self.mode), layer.weight, bias)


def linear_modules(model) -> List[Tuple[str, nn.Module]]:
    from flliper.srt.layers.linear import LinearBase

    return [(n, m) for n, m in model.named_modules() if isinstance(m, LinearBase)]


@torch.no_grad()
def apply_mode(model, mode: str, weights_source) -> Dict[str, int]:
    """Restore the BF16 weights (``load_weights``), then emulate ``mode`` in place on every quantisable linear."""
    model.load_weights(weights_source())
    counts = {"emulated": 0, "kept_shape": 0}
    for _name, m in linear_modules(model):
        n, k = int(m.weight.shape[0]), int(m.weight.shape[1])
        if mode != "bf16" and not dq.shape_ok(mode, n, k):
            m.quant_method = EmuLinearMethod("bf16")
            counts["kept_shape"] += 1
            continue
        if mode != "bf16":
            m.weight.data.copy_(dq.emulate_weight(m.weight.data, mode, m.weight.dtype))
        m.quant_method = EmuLinearMethod(mode)
        counts["emulated"] += 1
    return counts


# ===================================================================================================== head + metrics
class _HeadStub:
    """What ``DFlash2DraftModel.compute_candidates`` reads off the target head: a dense tp_size-1 vocabulary. A plain
    object, not a module: a registered parameter would join the drafter's ``named_parameters`` and trip its
    unloaded-parameter check on the next ``load_weights``."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight
        self.org_vocab_size = int(weight.shape[0])
        self.tp_size = 1
        self.quant_method = None


@torch.no_grad()
def head_logprobs(hidden: torch.Tensor, head_w: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """log_softmax(hidden x head^T) in fp32, the head converted chunk by chunk ([R, V] fp32 out)."""
    h = hidden.float()
    parts = [h @ head_w[i : i + chunk].float().T for i in range(0, head_w.shape[0], chunk)]
    return torch.log_softmax(torch.cat(parts, dim=-1), dim=-1)


@torch.no_grad()
def selector_path(model, hidden_block: torch.Tensor, anchor: int) -> torch.Tensor:
    """The greedy selector path of one block ([7] token ids): candidates via the head, lattice, argmax walk."""
    pred = hidden_block[1:].unsqueeze(0)
    cand, unary = model.compute_candidates(pred.reshape(-1, pred.shape[-1]))
    cand = cand.view(1, pred.shape[1], -1)
    scores = model.candidate_selector.build_lattice(
        candidate_ids=cand, unary_logits=unary.view(1, pred.shape[1], -1), hidden_states=pred,
        anchor_token_ids=torch.tensor([anchor], dtype=torch.long))
    tokens, _q = model.candidate_selector.sample_path(
        candidate_ids=cand, scores=scores, uniforms=torch.full((1, pred.shape[1]), 0.5),
        temperatures=torch.ones(1), greedy_mask=torch.ones(1, dtype=torch.bool))
    return tokens.reshape(-1)


def _pct(xs: List[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _draft_rows(blocks: List[torch.Tensor]) -> torch.Tensor:
    """The draft positions (block slots 1..7) of all blocks stacked: [blocks * 7, H]."""
    return torch.cat([h[1:] for h in blocks], 0)


def compare(ref: Dict, got: Dict, head_w: torch.Tensor, top_k: int, row_chunk: int = 64) -> Dict[str, float]:
    """Metrics of one mode over all blocks; ``ref``/``got`` = {"hidden": [blocks x [8, H]], "path": [blocks x [7]]}.
    All draft rows go through the head in ONE vocab-chunked pass per side (the head chunk is converted to fp32 once);
    ``ref["logprobs"]`` caches the reference side across modes; the KLD is formed in row chunks (no [R, V] temporaries
    beyond the two log-prob tables)."""
    h_r, h_q = _draft_rows(ref["hidden"]), _draft_rows(got["hidden"])
    lr_all = ref.get("logprobs")
    if lr_all is None:
        lr_all = ref["logprobs"] = head_logprobs(h_r, head_w)
    lq_all = head_logprobs(h_q, head_w)
    klds, top1, overlap, herr, path_agree, prefix = [], [], [], [], [], []
    for r0 in range(0, lr_all.shape[0], row_chunk):
        lr, lq = lr_all[r0 : r0 + row_chunk], lq_all[r0 : r0 + row_chunk]
        kld = (lr.exp() * (lr - lq)).sum(dim=-1).clamp_min(0.0)
        klds += kld.tolist()
        top1 += (lr.argmax(-1) == lq.argmax(-1)).float().tolist()
        tr, tq = lr.topk(top_k, dim=-1).indices, lq.topk(top_k, dim=-1).indices
        for a, b in zip(tr.tolist(), tq.tolist()):
            overlap.append(len(set(a) & set(b)) / float(top_k))
    del lq_all
    herr = ((h_q.float() - h_r.float()).norm(dim=-1) / h_r.float().norm(dim=-1).clamp_min(1e-12)).tolist()
    for p_r, p_q in zip(ref["path"], got["path"]):
        if p_r is not None and p_q is not None:
            eq = (p_r == p_q)
            path_agree += eq.float().tolist()
            run = 0
            for e in eq.tolist():
                if not e:
                    break
                run += 1
            prefix.append(float(run))
    n = len(klds)
    return {
        "positions": n,
        "kld_mean": sum(klds) / max(1, n), "kld_p50": _pct(klds, 0.5), "kld_p95": _pct(klds, 0.95),
        "kld_max": max(klds) if klds else float("nan"),
        "top1_agree": sum(top1) / max(1, len(top1)),
        f"top{top_k}_overlap": sum(overlap) / max(1, len(overlap)),
        "hidden_rel_err_mean": sum(herr) / max(1, len(herr)), "hidden_rel_err_p95": _pct(herr, 0.95),
        "path_slot_agree": (sum(path_agree) / len(path_agree)) if path_agree else float("nan"),
        "path_prefix_mean": (sum(prefix) / len(prefix)) if prefix else float("nan"),
        "path_prefix_max": float(BLOCK - 1),
    }


# ===================================================================================================== inputs
def load_head_tensors(target: str) -> Tuple[torch.Tensor, "callable"]:
    """(lm_head [V, H] bf16, embed_rows(ids) -> [n, H]) from a target dir (index json) or one safetensors file."""
    from safetensors import safe_open

    def find(names: Sequence[str], suffix: str) -> Optional[str]:
        hits = [n for n in names if n.endswith(suffix) and "mtp" not in n and "visual" not in n]
        hits.sort(key=len)
        return hits[0] if hits else None

    if os.path.isdir(target):
        idx = os.path.join(target, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as fh:
                wmap = json.load(fh)["weight_map"]
        else:
            wmap = {}
            for f in sorted(glob.glob(os.path.join(target, "*.safetensors"))):
                with safe_open(f, framework="pt") as fh:
                    wmap.update({n: os.path.basename(f) for n in fh.keys()})
        base = target
    else:
        with safe_open(target, framework="pt") as fh:
            wmap = {n: os.path.basename(target) for n in fh.keys()}
        base = os.path.dirname(target)
    head_name, emb_name = find(list(wmap), "lm_head.weight"), find(list(wmap), "embed_tokens.weight")
    if head_name is None or emb_name is None:
        raise SystemExit(f"target {target}: lm_head.weight / embed_tokens.weight not found (have {len(wmap)} tensors)")
    with safe_open(os.path.join(base, wmap[head_name]), framework="pt") as fh:
        head = fh.get_tensor(head_name).to(torch.bfloat16)
    emb_file = os.path.join(base, wmap[emb_name])

    def embed_rows(ids: torch.Tensor) -> torch.Tensor:
        with safe_open(emb_file, framework="pt") as fh:
            sl = fh.get_slice(emb_name)
            uniq = sorted(set(int(i) for i in ids.tolist()))
            rows = {i: sl[i : i + 1] for i in uniq}
        return torch.cat([rows[int(i)] for i in ids.tolist()], 0).to(torch.bfloat16)

    return head, embed_rows


def proxy_features(embeds: torch.Tensor, num_features: int) -> torch.Tensor:
    """PROXY context features: RMS-normalised input embeddings, ``num_features`` times concatenated ([T, F*H])."""
    e = embeds.float()
    e = e / e.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    return e.repeat(1, num_features).to(torch.bfloat16)


def anchor_positions(t: int, per_prompt: int, min_ctx: int = 4) -> List[int]:
    """Anchors p (context = tokens 0..p-1, anchor = token p), spread evenly over [min_ctx, t-1]."""
    if t - 1 < min_ctx:
        return []
    span = list(range(min_ctx, t))
    if len(span) <= per_prompt:
        return span
    step = (len(span) - 1) / float(per_prompt - 1) if per_prompt > 1 else 0
    return sorted(set(span[int(round(i * step))] for i in range(per_prompt)))


# ===================================================================================================== run
def run_mode(model, mode: str, weights_source, sequences, mask_id: int, embed_rows, with_path: bool) -> Dict:
    counts = apply_mode(model, mode, weights_source)
    hidden, path = [], []
    for seq in sequences:
        ids, feats, anchors = seq["ids"], seq["features"], seq["anchors"]
        pos_all = torch.arange(ids.shape[0], dtype=torch.long)
        materialize_context(model, feats, pos_all)
        full = _snapshot_context(model)
        for p in anchors:
            block_ids = torch.tensor([int(ids[p])] + [mask_id] * (BLOCK - 1), dtype=torch.long)
            bpos = torch.arange(p, p + BLOCK, dtype=torch.long)
            _set_context_window(model, p, bpos, full)
            h = draft_block_hidden(model, embed_rows(block_ids), bpos)
            hidden.append(h.detach().clone())
            path.append(selector_path(model, h, int(ids[p])) if with_path else None)
    return {"hidden": hidden, "path": path, "counts": counts}


def evaluate(model, modes: Sequence[str], weights_source, sequences, mask_id: int, embed_rows, head_w: torch.Tensor,
             top_k: int, with_path: bool = True, log=None) -> Dict[str, Dict]:
    """Reference (bf16 through the emulating method) first, then each mode; {mode: metrics}."""
    log = log or (lambda msg: print(msg, flush=True))
    if with_path:
        model.lm_head = _HeadStub(head_w)
    t0 = time.time()
    ref = run_mode(model, "bf16", weights_source, sequences, mask_id, embed_rows, with_path)
    log(f"[kld] reference bf16: {len(ref['hidden'])} blocks in {time.time() - t0:.1f}s")
    out = {}
    for mode in modes:
        t0 = time.time()
        got = run_mode(model, mode, weights_source, sequences, mask_id, embed_rows, with_path)
        res = compare(ref, got, head_w, top_k)
        res.update({f"linears_{k}": v for k, v in got["counts"].items()})
        out[mode] = res
        log(f"[kld] {mode}: {res['positions']} positions in {time.time() - t0:.1f}s kld_mean={res['kld_mean']:.5f}")
    return out


def format_table(results: Dict[str, Dict], top_k: int) -> str:
    cols = ["kld_mean", "kld_p50", "kld_p95", "kld_max", "top1_agree", f"top{top_k}_overlap", "hidden_rel_err_mean",
            "path_slot_agree", "path_prefix_mean"]
    head = ["mode", "positions"] + cols
    rows = [head]
    for mode, r in results.items():
        rows.append([mode, str(r["positions"])] + [f"{r[c]:.5f}" if isinstance(r[c], float) else str(r[c]) for c in cols])
    w = [max(len(row[i]) for row in rows) for i in range(len(head))]
    return "\n".join("  ".join(c.rjust(w[i]) for i, c in enumerate(row)) for row in rows)


def _tokenize(tokenizer_dir: str, texts: Sequence[str]) -> List[torch.Tensor]:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
        return [torch.tensor(tok.encode(t, add_special_tokens=False), dtype=torch.long) for t in texts]
    except Exception as exc:  # noqa: BLE001 -- fall back to the bare tokenizers package
        from tokenizers import Tokenizer

        print(f"[kld] AutoTokenizer unavailable ({type(exc).__name__}: {exc}); tokenizers.Tokenizer", file=sys.stderr)
        tok = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
        return [torch.tensor(tok.encode(t, add_special_tokens=False).ids, dtype=torch.long) for t in texts]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draft", required=True, help="DFlash2 checkpoint dir (config.json + model.safetensors)")
    ap.add_argument("--target", required=True, help="target dir (index json) or a safetensors file holding "
                                                     "embed_tokens.weight + lm_head.weight")
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir (default: --target if it is a dir)")
    ap.add_argument("--modes", default=",".join(QUANT_MODES))
    ap.add_argument("--prompts", default=None, help="text file, one prompt per paragraph (blank-line separated)")
    ap.add_argument("--features", default=None, help="real feature dump .pt {target_hidden [T, F*H], input_ids [T]}")
    ap.add_argument("--anchors-per-prompt", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--no-path", action="store_true", help="skip the selector-path metric")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    modes = [dq.parse_mode(m) for m in args.modes.split(",") if m.strip()]
    modes = [m for m in modes if m != "bf16"]

    config = _config_from_json(os.path.join(args.draft, "config.json"))
    dcfg = getattr(config, "dflash_config", {}) or {}
    mask_id = int(dcfg.get("mask_token_id"))
    top_k = int(dcfg.get("selector_top_k", 16))
    if int(dcfg.get("block_size", BLOCK)) != BLOCK:
        print(f"[kld] note: checkpoint block_size={dcfg.get('block_size')}, measuring the served block {BLOCK}")
    head_w, embed_rows = load_head_tensors(args.target)

    if args.features:
        dump = torch.load(args.features, map_location="cpu")
        ids_list = [dump["input_ids"].long().reshape(-1)]
        feat_list = [dump["target_hidden"].to(torch.bfloat16)]
        feature_kind = f"real dump {args.features}"
    else:
        texts = DEFAULT_PROMPTS
        if args.prompts:
            with open(args.prompts) as fh:
                texts = [p.strip() for p in fh.read().split("\n\n") if p.strip()]
        ids_list = [t[: args.max_tokens] for t in _tokenize(args.tokenizer or args.target, texts)]
        feat_list = None
        feature_kind = "PROXY (RMS-normalised target input embeddings x num_context_features; not live target features)"

    with cpu_parallel_context():
        model = build_model(config)
        nfeat = int(model.num_context_features)
        model.set_block_size(BLOCK)
        sequences = []
        for i, ids in enumerate(ids_list):
            feats = feat_list[i] if feat_list is not None else proxy_features(embed_rows(ids), nfeat)
            sequences.append({"ids": ids, "features": feats, "anchors": anchor_positions(int(ids.shape[0]),
                                                                                        args.anchors_per_prompt)})
        n_blocks = sum(len(s["anchors"]) for s in sequences)
        print(f"[kld] {len(sequences)} sequences, {n_blocks} blocks x {BLOCK - 1} draft positions; features: "
              f"{feature_kind}; modes: {','.join(modes)}")
        results = evaluate(model, modes, lambda: iter_safetensors(args.draft), sequences, mask_id, embed_rows, head_w,
                           top_k, with_path=not args.no_path)

    print()
    print(format_table(results, top_k))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"features": feature_kind, "sequences": len(sequences), "blocks": n_blocks, "block": BLOCK,
                       "draft": args.draft, "target": args.target, "results": results}, fh, indent=1)
        print(f"[kld] json -> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
