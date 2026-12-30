# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_block -- pd-v100 (21.12.2026): ONE block of Mistral Large 5 / NemoChonk-Nano for a chunk of a prefill on a V100 of the prefill
group (P), in 16 bit:
activations fp16 (the V100 has no bf16 tensor cores), the routed experts MXFP4 x fp16 (W4A16), the dense projections'
weights as fp16 (MXFP8 unpacked to fp16 on the card, never 8-bit activations), the residual streams in the model dtype (bf16, fp32 math),
the GDP recurrence in fp32.

ONE CODE: the arithmetic is the model's own (models/mistral_large_5.py) -- the residual read / write (``WideConnection``), the read norm of the
MoE shortcut (``_read_rms``), the causal convolution (``GDPMixer._conv_chain``, fp32 sum rounded once), the router (``LatentShortcutMoE.route``,
fp32), the activations (``clamped_relu2`` with the model's rounding points), the latent norm (``_rms``) -- called on fp16 tensors. Only FIVE
points are the card's (:class:`Kernels`): the dense GEMM, the GDP rule over a chunk, the routed experts, the indexer scores, the sparse
attention. :class:`Kernels` is their torch form (any device; the CPU tests' side and the reference of the V100 kernels); the V100 form
subclasses it (cuBLAS fp16, the sm_70 scan of Basalt's scan_rows, the 1Cat TurboMind stages over the host store's TM blocks).

THE GDP STATE (what a hand-off moves, punkt 1): per GDP block ``S`` float32 [H, V, K] (the runtime pool's layout) and the conv
window [kernel - 1, C] (the model's sequence form; the pool keeps it as [C, kernel - 1] in the model dtype: :func:`state_for_pool`). Anchors
(punkt 2): ``cuts`` = positions inside the chunk after which the state is snapshotted, the sequence then runs in parts -- the rule of
``GDPMixer.extend_pool``'s track (the same recurrence, cut).

THE SPARSE-MQA BLOCKS (variant S): the request's index keys (fp8 rows, 132 B at 128 dims) live on the card, its K / V
rows (int8, 272 B) in the ONE host copy -- :class:`RowsPool` is that pair in the model's pool interface, one row per POSITION, and the mixer
is the model's own pool path (``_mqa_pool_attend``: the new rows written through the pool's quantisers, the indexer over the request's
keys, the top-k, the attention over the picked rows) on the fp16 module. The V100's speed points (cuBLAS-tile indexer, gather + bmm
attention) replace its torch scorer / reader later; the arithmetic stays the pool path's.
"""
from __future__ import annotations

import dataclasses
import os
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

MARK = "PDV100-BLOCK"

#: The CHUNK is the unit of the
#: weight stream (every streamed block crosses the link once a chunk), so it should be as long as the card holds -- and what a chunk row
#: costs on the card is then only its residual streams (+ the MoE shortcut): the mixer and the feed-forward half run over PIECES of the
#: chunk (the weights stay on the card for all pieces, the streams are updated in place piece by piece). Device 21.12.: 8k / 16k
#: chunks ran out of memory in the GDP mixer's conv chain (four float32 [T, 16 896] tensors: "Tried to allocate 528 MiB / 1.03 GiB").
#: Rows a piece of the mixer half (GDP / sparse MQA) computes at once:
MIX_ROWS = 4096
#: rows the GDP conv chain (the model's fp32 sum, elementwise per row after its 3-row tail) computes at once -- the same bits in steps
CONV_ROWS = 1024
#: bytes the indexer's scores of one step may hold (qk fp16 [rows x heads, ctx] + scores fp32 [rows, ctx]): the step shrinks with the depth
#: (256 query rows at 1M keys would be 3 GiB)
INDEX_STEP_BYTES = 512 << 20
#: rows of a chunk whose picks are marked / renumbered at once in the variant-S staging (candidate aaeae2c6f2 21.12.: the old staging
#: mapped EVERY pick through the page table and sorted them -- int64 copies of the whole [rows, top-k] picks, ~66 KB a chunk row at its peak,
#: unbooked: stage 2 ran out of memory at a 32k chunk of the 200k job): its temporaries are this many rows' worth
PICK_PIECE_ROWS = 2048


def sdsa_depth_bytes(ctx: int, index_dim: int, row_bytes: int) -> int:
    """What a sparse-MQA layer holds on the card beyond its chunk rows at depth ``ctx`` (one layer at a time): the fp16 index keys
    (ctx x dim x 2), the staged K / V rows of the picked positions (at most ctx of them, 2 x row_bytes each + their int64 position and slot),
    the position mark and the renumbering map (1 + 4 B a position), the pieces' temporaries (PICK_PIECE_ROWS rows of 2048 picks, int64 +
    int32). The planner and the stage's block cache book it."""
    c = max(0, int(ctx))
    return c * (2 * int(index_dim) + 2 * int(row_bytes) + 16 + 5) + PICK_PIECE_ROWS * 2048 * 12


#: the V100 group's GDP mixer through the prompt kernels (:attr:`Kernels.prompt_prep`; default ON); 0 = the model's torch chain. The group's start
#: holds them to the chain on its card (:func:`prompt_prep_check`) and puts it back by name when they differ.
PROMPT_PREP = os.environ.get("FLLIPER_PDV100_PROMPT_PREP", "1").strip() != "0"


def _ml5():
    from flliper.srt.models import mistral_large_5 as m

    return m


def l2n(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The model's l2 normalisation of q / k before the rule (mistral_large_5._l2n), float32."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


class Kernels:
    """The card's five points, in torch (fp16 emulation where the V100 rounds: a GEMM accumulates in fp32 and rounds its output to fp16 once,
    as cuBLAS's fp16 GEMM with fp32 compute does)."""

    act = torch.float16
    name = "torch"
    #: piece rows of a chunk's mixer / feed-forward half (:func:`block_forward`); None = the whole chunk at once (the reference)
    mix_rows: Optional[int] = None
    ffn_rows: Optional[int] = None
    pace: Any = None                     # stage 2's pauses beside a computing stage 1 (formhp_pdv100_load.Pacer); None = piece after piece

    def __init__(self) -> None:
        self._w16: Dict[int, Tuple[weakref.ref, torch.Tensor]] = {}
        #: (an instrument): the experts a job routed to, per MoE module (id) -- bool [E] on the card, or'ed per piece;
        #: the worker reads and clears them per job (the bytes of the experts NOT routed did not have to cross)
        self.routed: Dict[int, torch.Tensor] = {}
        #: (lever 1, routed-only streaming): the routing the stage computed AHEAD of a block (its experts fetched by
        #: it) -- {id(moe): (ids, weights)}, taken (popped) by that block's moe_update, so the experts used are the experts fetched
        self.route_given: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        #: (Basalt's copied/done pattern, prompt.cpp:612-623): the stage's wait for a block's routed experts, called
        #: at the start of the expert products -- the copies run while the block's mixer (and its latent projection) compute
        self.before_experts = None

    def count_routed(self, moe, ids: torch.Tensor) -> None:
        e = int(getattr(moe, "num_experts", 0) or 0)
        if e <= 0 or ids.numel() == 0:
            return
        hit = torch.bincount(ids.reshape(-1).to(torch.int64), minlength=e)[:e] > 0
        got = self.routed.get(id(moe))
        self.routed[id(moe)] = hit if got is None else (got | hit)

    def weight(self, w: torch.Tensor) -> torch.Tensor:
        """The fp16 form of a model weight. A weight already in fp16 as it is (the P worker binds its blocks' weights in fp16: no copy, no
        cache -- a streamed block's tensors change every time); an MXFP8 projection (``w.mx``, ml5_mxfp8.MxView) dequantised exactly in
        fp32 and rounded once; else cast once, cached per TENSOR (a weak reference checks the cache entry: a freed tensor's id is never
        served again)."""
        mx = getattr(w, "mx", None)
        if mx is None and w.dtype == self.act:
            return w
        hit = self._w16.get(id(w))
        if hit is not None and hit[0]() is w and hit[1].device == w.device:
            return hit[1]
        got = mx.dequant(torch.float32).to(self.act) if mx is not None else w.detach().to(self.act)
        self._w16[id(w)] = (weakref.ref(w), got)
        return got

    def gemm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x [T, K] fp16, w [N, K] -> [T, N] fp16."""
        return F.linear(x.float(), self.weight(w).float()).to(self.act)

    def delta(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, decay: torch.Tensor, beta: torch.Tensor,
              state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The GDP rule over T tokens, float32: q [T, H, K] and k [T, H, R, K] l2-normalised, v [T, H, R, V], decay [T, H] = exp(g),
        beta [T, H, R], state [H, V, K] -> (o [T, H, V] with q scaled by K^-1/2, the final state). Per token: S <- decay S; R times
        S <- S + beta_j (v_j - S k_j) k_j^T; o = S q -- the semantics of the sm_70 scan (gdp_scan_sm70.cu, Basalt scan_rows)."""
        t_n, h_n, r_n, kd = k.shape
        s = state.float().clone()
        qs = q.float() * kd ** -0.5
        out = torch.empty(t_n, h_n, v.shape[-1], dtype=torch.float32, device=q.device)
        for t in range(t_n):
            s = s * decay[t].float()[:, None, None]
            for j in range(r_n):
                kj = k[t, :, j].float()
                u = (v[t, :, j].float() - torch.einsum("hvk,hk->hv", s, kj)) * beta[t, :, j].float()[:, None]
                s = s + u[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", s, qs[t])
        return out, s

    #: The GDP mixer's inputs made ready by the prompt kernels
    #: (kernels.ops.mamba.gdp_prompt) instead of the model's torch chain; the reference keeps the chain
    prompt_prep = False

    def conv_prep(self, raw: torch.Tensor, tail: torch.Tensor, taps: torch.Tensor, vec: int = 0) -> torch.Tensor:
        from flliper.kernels.ops.mamba import gdp_prompt as GP

        return (GP.conv_prep if raw.is_cuda else GP.conv_prep_ref)(raw, tail, taps, vec)

    def gate_norm(self, o: torch.Tensor, gate: torch.Tensor, o_norm: torch.Tensor, eps: float, heads: int) -> torch.Tensor:
        from flliper.kernels.ops.mamba import gdp_prompt as GP

        return (GP.gate_norm if o.is_cuda else GP.gate_norm_ref)(o, gate, o_norm, eps, heads, self.act)

    def sdsa(self, mixer, x: torch.Tensor, rows: "RowsPool", first_pos: int) -> torch.Tensor:
        """The sparse-MQA mixer: the model's own pool path (:func:`sdsa_mixer`)."""
        return sdsa_mixer(mixer, x, rows, first_pos)

    def experts(self, moe, latent: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """sum_e w_e W2_e act(W1_e latent) for the token's experts -> float32 [T, latent]. W4A16: the MXFP4 weights decoded EXACTLY to fp16
        (an e2m1 code times a power-of-two scale), fp16 activations, fp32 accumulation, the model's activation with its rounding points
        (``clamped_relu2(..., round_before_square=True)`` in the activation dtype)."""
        m = _ml5()
        if self.before_experts is not None:
            self.before_experts(moe)
        self.count_routed(moe, ids)
        acc = torch.zeros(latent.shape[0], latent.shape[1], dtype=torch.float32, device=latent.device)
        for e in torch.unique(ids).tolist():
            rows, cols = (ids == e).nonzero(as_tuple=True)
            w1, w2 = moe.expert_weights(e, self.act)
            h = F.linear(latent[rows].float(), w1.float()).to(self.act)
            y = F.linear(m.clamped_relu2(h, float(moe.cfg_clamp), True).float(), w2.float()).to(self.act)
            acc.index_add_(0, rows, y.float() * w[rows, cols, None].float())
        return acc



class V100Kernels(Kernels):
    """The card's form of the five points on a V100: cuBLAS fp16 GEMMs on the fp16 weights (fp32 accumulation), the sm_70 GDP scan
    (formhp_pdv100_kern.gdp_scan, Basalt's scan_rows), the routed experts on 1Cat's TurboMind stages over the streamed slot's TM block
    (formhp_pdv100_moe.routed_tm) --
    ``tm_blocks[id(moe)]`` = the slot a worker sets per block, ``tm_stage`` = its stage (formhp_pdv100_moe.open_tm). Without either: the
    exact-fp16 decode + grouped cuBLAS bmm (formhp_pdv100_moe.routed_bmm) over ``expert_source(moe)``, logged once by name."""

    name = "v100"

    def __init__(self, group: int = 32, tm_stage=None, moe_slab: Optional[int] = None, log=None, mix_rows: Optional[int] = MIX_ROWS,
                 ffn_rows: Optional[int] = None) -> None:
        """``mix_rows`` / ``ffn_rows`` = the pieces of a chunk (:func:`block_forward`); ffn_rows None = the MoE slab (the MoE pass's own
        unit), else MIX_ROWS."""
        super().__init__()
        self.prompt_prep = PROMPT_PREP
        self.group = int(group)
        self.sources: Dict[int, Dict[str, torch.Tensor]] = {}
        self.tm_stage = tm_stage
        self.tm_blocks: Dict[int, object] = {}
        self.moe_slab = moe_slab
        self.mix_rows = int(mix_rows) if mix_rows else None
        self.ffn_rows = int(ffn_rows) if ffn_rows else (int(moe_slab) if moe_slab else self.mix_rows)
        self.log = log or (lambda _m: None)
        self._fallback_said: set = set()

    def gemm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight(w))

    def delta(self, q, k, v, decay, beta, state):
        from flliper.srt import formhp_pdv100_kern as K

        if not q.is_cuda:                                          # off the card: the rule's torch form (the scan's reference)
            return Kernels.delta(self, q, k, v, decay, beta, state)
        st = state.float().contiguous().clone()
        out = torch.empty(q.shape[0], q.shape[1], v.shape[-1], dtype=torch.float32, device=q.device)
        K.gdp_scan(q.float().contiguous(), k.float().contiguous(), v.float().contiguous(), decay.float().contiguous(), beta.float().contiguous(),
                   st, out)
        return out, st

    def sdsa(self, mixer, x, rows, first_pos):
        """:func:`sdsa_mixer_v100` (the indexer GEMM + epilogue, the radix top-k, the WMMA attention; variant S: K / V by the request's slots,
        the index keys by position) -- on the card its kernels, off it (the CPU tests) their torch forms. The model's pool path reads K / V
        and the index keys through ONE page and cannot serve the split addressing of variant S."""
        return sdsa_mixer_v100(mixer, x, rows, first_pos, self)

    def expert_source(self, moe) -> Dict[str, torch.Tensor]:
        from flliper.srt import formhp_pdv100_moe as MO

        return self.sources.get(id(moe)) or MO.expert_tensors(moe)

    def experts(self, moe, latent, ids, w):
        from flliper.srt import formhp_pdv100_moe as MO

        clamp = float(moe.cfg_clamp)
        if self.before_experts is not None:
            self.before_experts(moe)
        self.count_routed(moe, ids)
        blk = self.tm_blocks.get(id(moe))
        if blk is not None and self.tm_stage is not None:
            m = _ml5()
            return MO.routed_tm(latent, ids, w, blk, lambda x: m.clamped_relu2(x, clamp, True), self.tm_stage, slab=self.moe_slab)
        why = "no TM stage on this worker" if self.tm_stage is None else "no TM block set for this MoE block"
        if why not in self._fallback_said:
            self._fallback_said.add(why)
            self.log(f"{MARK} MoE FALLBACK routed_bmm (exact fp16 decode + grouped cuBLAS bmm): {why}")
        return MO.routed_bmm(latent, ids, w, self.expert_source(moe), clamp, group=self.group)

@dataclasses.dataclass
class GdpState:
    """One GDP block's sequence state between chunks (and what a hand-off moves): S float32 [H, V, K], the conv window [kernel - 1, C]."""
    S: torch.Tensor
    conv: Optional[torch.Tensor] = None


def gdp_mixer(mixer, x: torch.Tensor, st: GdpState, kernels: Kernels, cuts: Sequence[int] = ()) -> Tuple[torch.Tensor, List[GdpState]]:
    """GDPMixer.forward for the fp16 rows ``x`` [T, D] of a chunk, the state carried in ``st`` (updated in place). ``cuts`` = positions in the
    chunk after which the state is snapshotted (anchors): the sequence runs in parts, the snapshots come back in order."""
    t_n = int(x.shape[0])
    prep = bool(kernels.prompt_prep) and int(mixer.q_conv1d.shape[1]) == 4
    parts = (kernels.gemm(x, mixer.wq), kernels.gemm(x, mixer.wk), kernels.gemm(x, mixer.wv))
    raw = None if prep else torch.cat(parts, dim=-1)
    gate = kernels.gemm(x, mixer.wo_gate)
    decay_l = kernels.gemm(x, mixer.w_decay)
    beta_l = kernels.gemm(x, mixer.w_beta)
    h, kd, vd, r = int(mixer.h), int(mixer.kd), int(mixer.vd), int(mixer.r)
    g = -torch.exp(mixer.A_log.float()) * F.softplus(decay_l.float() + mixer.dt_bias.float())
    if mixer.lower is not None:
        g = g.clamp_min(mixer.lower)
    beta = torch.sigmoid(beta_l.float()).reshape(t_n, h, r)
    decay = torch.exp(g)
    snaps: List[GdpState] = []
    outs = []
    edges = [0] + sorted({int(c) for c in cuts if 0 < int(c) < t_n}) + [t_n]
    want = {int(c) for c in cuts}
    if 0 in want:
        snaps.append(GdpState(st.S.clone(), None if st.conv is None else st.conv.clone()))
    for a, b in zip(edges[:-1], edges[1:]):
        n = b - a
        if prep:                                                        # conv, SiLU and the norms of q / k in one kernel a part, float32
            q, k, v, st.conv = _prep_qkv(mixer, [p[a:b] for p in parts], st.conv, kernels)
        else:
            mixed, st.conv = conv_rows(mixer, raw[a:b], st.conv)        # the model's fp32 sum, rounded once to fp16
            q, k, v = mixed.split([h * kd, h * r * kd, h * r * vd], dim=-1)
            q, k, v = l2n(q.reshape(n, h, kd)), l2n(k.reshape(n, h, r, kd)), v.float()
        o, st.S = kernels.delta(q.reshape(n, h, kd), k.reshape(n, h, r, kd), v.reshape(n, h, r, vd), decay[a:b], beta[a:b], st.S)
        del q, k, v
        outs.append(o)
        if b in want and b < t_n:
            snaps.append(GdpState(st.S.clone(), st.conv.clone()))
    if t_n in want:
        snaps.append(GdpState(st.S.clone(), st.conv.clone()))
    o = torch.cat(outs, 0).reshape(t_n, h * vd) if len(outs) > 1 else outs[0].reshape(t_n, h * vd)
    if prep:
        return kernels.gemm(kernels.gate_norm(o.float(), gate, mixer.o_norm, float(mixer.eps), h), mixer.wo), snaps
    y = (o.float() * F.silu(gate.float())).reshape(t_n, h, vd)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + mixer.eps)
    y = (y.reshape(t_n, h * vd) * mixer.o_norm.float()).to(kernels.act)
    return kernels.gemm(y, mixer.wo), snaps


def _prep_qkv(mixer, parts: List[torch.Tensor], tail: Optional[torch.Tensor], kernels: Kernels
              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The raw q, k, v rows of a slice (one GEMM's output each) after the conv window ``tail`` [3, C] -> (q normed, k normed, v; float32), the new
    window. Each part's columns of the window are read where they lie (a row stride of C), nothing is concatenated but the three new rows."""
    taps = mixer._conv_taps32(parts[0].device)
    c = sum(int(p.shape[1]) for p in parts)
    if tail is None:
        tail = parts[0].new_zeros(3, c)
    tail = tail.to(parts[0].dtype)
    out, at = [], 0
    for p, vec in zip(parts, (int(mixer.kd), int(mixer.kd), 0)):
        w = int(p.shape[1])
        out.append(kernels.conv_prep(p.contiguous(), tail[:, at:at + w], taps[at:at + w], vec))
        at += w
    n = int(parts[0].shape[0])
    last = torch.cat([p[max(0, n - 3):] for p in parts], dim=-1)
    new = last if n >= 3 else torch.cat((tail[n:], last), dim=0)
    return out[0], out[1], out[2], new.contiguous()


def conv_rows(mixer, raw: torch.Tensor, tail: Optional[torch.Tensor], step: int = CONV_ROWS) -> Tuple[torch.Tensor, torch.Tensor]:
    """``GDPMixer._conv_chain`` over ``raw`` [T, C] in steps of ``step`` rows, each after the previous one's 3-row tail: every output row is
    the same float32 sum of the same four products (elementwise after its tail), so the bits are the whole chain's -- its four float32
    [T, C] temporaries only for a step."""
    t_n = int(raw.shape[0])
    if t_n <= int(step):
        return mixer._conv_chain(raw, tail)
    out = torch.empty_like(raw)
    for a in range(0, t_n, int(step)):
        b = min(t_n, a + int(step))
        out[a:b], tail = mixer._conv_chain(raw[a:b], tail)
    return out, tail


class RowsPool:
    """The sparse-MQA rows of ONE request as the model's pool interface sees them (variant S): per attention layer the K / V rows int8
    (formhp_kvint8, ``align`` = the operation's row pad: 272 B at 1 x 256) -- on the card a view of the ONE host copy, here tensors -- and
    the index keys fp8 (``quant_index_rows``: e4m3 codes + fp32 pow2 scale), one row per position. Writes go through the pool's own
    quantisers (the stores of the real pool are bit-identical to them)."""

    def __init__(self, rows: int, layers: Sequence[int], kv_heads: int, head_dim: int, index_dim: int, align: int, device,
                 kv_device=None, kv_bufs: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
                 kv_page: Optional[torch.Tensor] = None, kv_dev: Optional[Dict[int, Tuple[int, int]]] = None):
        """``kv_bufs`` {layer: (K, V)} = the ONE host copy's per-layer rows (variant S: [slots, 1, row_bytes] uint8, row = token SLOT, rank 0's
        formhp_kvstream host copy) and ``kv_page`` int64 [positions] = the request's position -> slot (rank 0's req_to_token row): K / V are
        written to and read from the request's slots there; the index keys stay by POSITION on the card."""
        from flliper.srt import formhp_kvint8 as ki
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import index_row_bytes

        self.kv_int8_geometry = ki.geometry(kv_heads, head_dim, align)
        self.index_fp8 = True
        self.align = int(align)
        self.head_dim = int(head_dim)
        kd = device if kv_device is None else kv_device
        rb = int(self.kv_int8_geometry.row_bytes)
        self.kv_page = kv_page
        self.kv_dev = dict(kv_dev or {})     # {layer: (K, V) device pointers of THIS process's registration} (formhp_pdv100_kvshm)
        # one packed row a cell holds every K/V head ([cells, 1, row_bytes], what _rows_attend reads)
        if kv_bufs is not None:
            self.k = {int(L): kv_bufs[int(L)][0] for L in layers}
            self.v = {int(L): kv_bufs[int(L)][1] for L in layers}
        else:
            self.k = {int(L): torch.zeros(rows, 1, rb, dtype=torch.uint8, device=kd) for L in layers}
            self.v = {int(L): torch.zeros(rows, 1, rb, dtype=torch.uint8, device=kd) for L in layers}
        self.ik = {int(L): torch.zeros(rows, index_row_bytes(index_dim, True), dtype=torch.uint8, device=device) for L in layers}

    def page_on(self, dev) -> Optional[torch.Tensor]:
        """The page (position -> the request's row in the host copy) on ``dev``, copied once a job (None: K / V by position).

        PStage.run_chunks asks for it BEFORE it starts a pass's block fetches. ``kv_rows`` sent the page to the card at every
        K / V write, five times a sparse-MQA block, on the compute stream -- and a copy host -> card queues behind the block fetches in flight on
        the copy stream (one copy engine a direction): the block stood until the NEXT block's bytes were there. Replayed over ten 19.6k passes
        of the operation's logs (v100prof/pass_modell.py) that rule gives their times within 2 %: +0.15 s a sparse-MQA block on stage 1, up to
        +1.15 s on stage 2 (x4). Jobs whose page is under 64 KB (6659 positions: the driver sends such a copy with the command) never stood."""
        if self.kv_page is None:
            return None
        got = getattr(self, "_page_dev", None)
        if got is None or got.device != torch.device(dev):
            got = self.kv_page.to(dev)
            self._page_dev = got
        return got

    def kv_rows(self, pos: torch.Tensor) -> torch.Tensor:
        """The K / V rows of positions ``pos`` (-1 kept): their slots through ``kv_page``, else the positions themselves."""
        if self.kv_page is None:
            return pos
        page = self.page_on(pos.device)        # the job's ONE copy on the card (it was sent anew at every write, see page_on)
        return torch.where(pos >= 0, page[pos.clamp_min(0).to(torch.int64)].to(pos.dtype), pos)

    def set_kv_buffer(self, layer, loc, cache_k, cache_v, *a, **kw) -> None:
        from flliper.srt import formhp_kvint8 as ki

        L = int(getattr(layer, "layer_id", layer))
        loc = self.kv_rows(loc.reshape(-1).to(torch.int64))
        g = self.kv_int8_geometry
        for buf, x in ((self.k[L], cache_k), (self.v[L], cache_v)):
            rows = ki.quantize_rows(x.reshape(-1, g.kv_heads, g.head_dim).float(), self.align)
            buf.index_copy_(0, loc.to(buf.device), rows.reshape(-1, 1, g.row_bytes).to(buf.device))

    def set_index_k_buffer(self, layer_id: int, loc, index_k: torch.Tensor) -> None:
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows

        buf = self.ik[int(layer_id)]
        buf.index_copy_(0, loc.reshape(-1).to(torch.int64), quant_index_rows(index_k.reshape(loc.numel(), -1)))

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        return self.ik[int(layer_id)]

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.k[int(layer_id)]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.v[int(layer_id)]


def sdsa_mixer(mixer, x: torch.Tensor, rows: RowsPool, first_pos: int) -> torch.Tensor:
    """The sparse-MQA mixer for the fp16 rows ``x`` [T, D] at positions [first_pos, first_pos + T) of one request: the model's pool path
    (``_mqa_pool_attend``) over ``rows`` (positions = rows, an identity page table). The module must hold its weights in fp16 (the V100's
    trunk is built in the activation dtype)."""
    m = _ml5()
    t_n = int(x.shape[0])
    if mixer.wq.dtype != x.dtype:
        raise TypeError(f"{MARK}: the sparse-MQA module holds {mixer.wq.dtype}, the rows are {x.dtype} -- build the V100's trunk in fp16")
    dev = x.device
    loc = torch.arange(first_pos, first_pos + t_n, dtype=torch.int64, device=dev)
    page = torch.arange(first_pos + t_n, dtype=torch.int32, device=dev)[None]
    return m._mqa_pool_attend(mixer, x, rows, loc, page, [0, t_n], loc, [first_pos + t_n], save=True)


def sdsa_mixer_v100(mixer, x: torch.Tensor, rows: RowsPool, first_pos: int, kernels: Kernels, step: int = 256) -> torch.Tensor:
    """The sparse-MQA mixer on the V100's kernels (the indexer as one top-k over the whole row, the attention as a WMMA
    kernel) -- the pool path's arithmetic (``_mqa_pool_attend``): the new rows' K / V and index keys written through the pool's quantisers,
    the indexer over the request's fp8 keys (formhp_pdv100_kern.index_scores: the cuBLAS GEMM + the epilogue kernel; index_picks: Basalt's
    radix select), the attention over the picked int8 rows (formhp_pdv100_kern.sparse_attn, scale hd^-1/2). Variant S: K / V rows in the
    host copy -> the chunk's picked rows staged ONCE onto the card (formhp_pdv100_kern.gather_rows over UVA), the picks renumbered. Off the
    card every point is its torch form (the CPU tests)."""
    from flliper.srt import formhp_pdv100_kern as K

    t_n = int(x.shape[0])
    L = int(mixer.layer_id)
    dev = x.device
    heads, hd = int(mixer.heads), int(mixer.hd)
    q = kernels.gemm(x, mixer.wq).reshape(t_n, heads, hd)
    iq, ik_new, iw = mixer.indexer.qkw(x)
    loc = torch.arange(first_pos, first_pos + t_n, dtype=torch.int64, device=dev)
    rows.set_kv_buffer(mixer, loc, kernels.gemm(x, mixer.wk).unsqueeze(1), kernels.gemm(x, mixer.wv).unsqueeze(1))
    rows.set_index_k_buffer(L, loc, ik_new)
    ctx = first_pos + t_n
    keys16 = K.index_keys_fp16(rows.get_index_k_buffer(L)[:ctx].to(dev), int(iq.shape[-1]))
    topk = int(mixer.indexer.topk)
    pos = loc.to(torch.int32)
    picks = torch.full((t_n, min(topk, ctx)), -1, dtype=torch.int32, device=dev)
    step = index_step(int(step), ctx, int(iq.shape[1]))
    for a in range(0, t_n, step):
        e = min(t_n, a + step)
        sc = K.index_scores(iq[a:e].to(torch.float16), keys16, iw[a:e], pos[a:e])
        picks[a:e] = K.index_picks(sc, pos[a:e], topk)
    kb, vb = rows.get_key_buffer(L), rows.get_value_buffer(L)
    if kb.device != dev:                    # variant S: the picked positions' rows staged from the host copy, the picks renumbered into them
        kb, vb, picks = stage_picks(kb, vb, picks, dev, rows.kv_dev.get(L), page=rows.page_on(dev), ctx=ctx, inplace=True)
    else:
        picks = rows.kv_rows(picks)                                    # positions -> the K / V rows (the request's slots, if paged)
    out = K.sparse_attn(q.to(torch.float16), kb, vb, picks, float(hd) ** -0.5, rows.kv_int8_geometry)
    return kernels.gemm(out.reshape(t_n, heads * hd).to(kernels.act), mixer.wo)


def index_step(step: int, ctx: int, heads: int) -> int:
    """Query rows an indexer step scores at once: ``step``, fewer at a depth where its scores (qk fp16 [rows x heads, ctx] + fp32 [rows,
    ctx]) would pass INDEX_STEP_BYTES -- a multiple of 16, at least 16."""
    per_row = max(1, int(ctx)) * (2 * int(heads) + 4)
    fit = INDEX_STEP_BYTES // per_row
    return int(max(16, min(int(step), fit // 16 * 16)))


def stage_picks(kb: torch.Tensor, vb: torch.Tensor, picks: torch.Tensor, dev, dev_ptrs: Optional[Tuple[int, int]] = None,
                page: Optional[torch.Tensor] = None, ctx: Optional[int] = None, inplace: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Variant S: the rows a chunk's picks name, gathered ONCE from the host copy (``kb`` / ``vb`` [rows, 1, row_bytes], pinned) onto the card
    -> (K, V [U, 1, row_bytes] on ``dev``, the picks renumbered into them IN PLACE, -1 kept). ``picks`` int32 [T, k] are POSITIONS
    (< ``ctx``) when ``page`` (position -> the request's row in the host copy) is given, else rows. The distinct picked positions are marked
    in a [ctx] map piece by piece (PICK_PIECE_ROWS rows of picks at a time), only THEIR rows go through the page and cross over UVA, the
    picks are renumbered through a [ctx] inverse map -- no int64 copy of the whole picks, no sort of them (candidate aaeae2c6f2 21.12.:
    that cost ~66 KB a chunk row, unbooked: OOM at a 32k chunk). The order of a row's picks is kept (the attention reads the same rows
    in the same order: the same bits). Pinned host memory: the UVA gather kernel; otherwise (the CPU tests) an index_select."""
    from flliper.srt import formhp_pdv100_kern as K

    if not inplace:                                     # the caller's picks stay as they are (the mixer passes its own: renumbered in place)
        picks = picks.clone()
    t_n = int(picks.shape[0])
    rb = int(kb.shape[-1])
    n = int(ctx) if ctx is not None else (int(page.numel()) if page is not None else int(kb.reshape(-1, rb).shape[0]))
    pdev = picks.device
    mark = torch.zeros(n + 1, dtype=torch.bool, device=pdev)        # [n] = the slot of -1
    for a in range(0, t_n, PICK_PIECE_ROWS):
        idx = picks[a:a + PICK_PIECE_ROWS].reshape(-1).to(torch.int64)
        idx.masked_fill_(idx < 0, n)
        mark[idx] = True
    u_pos = mark[:n].nonzero().squeeze(1)                               # the distinct picked positions, ascending (int64)
    del mark
    src = page.to(pdev)[u_pos] if page is not None else u_pos           # their rows in the host copy
    inv = torch.full((n + 1,), -1, dtype=torch.int32, device=pdev)
    inv[u_pos] = torch.arange(int(u_pos.numel()), dtype=torch.int32, device=pdev)
    for a in range(0, t_n, PICK_PIECE_ROWS):
        idx = picks[a:a + PICK_PIECE_ROWS].to(torch.int64)
        idx.masked_fill_(idx < 0, n)
        picks[a:a + PICK_PIECE_ROWS] = inv[idx].to(picks.dtype)
    del inv
    if torch.device(dev).type == "cuda" and (dev_ptrs is not None or kb.is_pinned()):
        u = src.to(dev)
        ks = torch.empty(int(u.numel()), rb, dtype=torch.uint8, device=dev)
        vs = torch.empty_like(ks)
        pk, pv = dev_ptrs if dev_ptrs is not None else (kb.data_ptr(), vb.data_ptr())   # the registration's device pointers (UVA)
        K.gather_rows(pk, u, ks, rb)
        K.gather_rows(pv, u, vs, rb)
    else:
        u = src.to(kb.device)
        ks = kb.reshape(-1, rb).index_select(0, u).to(dev)
        vs = vb.reshape(-1, rb).index_select(0, u).to(dev)
    return ks.reshape(-1, 1, rb), vs.reshape(-1, 1, rb), picks.to(dev)


def mtp_prompt_rows(head, hidden: torch.Tensor, next_embeds: torch.Tensor, rows: RowsPool, first_pos: int, kernels: Kernels,
                    layer_id: Optional[int] = None) -> None:
    """The MTP head's OWN sparse-MQA rows of a prompt chunk (what its draft steps read later):
    row i of the head's attention = its K / V and index key of ``attn_norm(fuse(embed(token i + 1), hidden_i))``
    (MistralLarge5MTPHead.fuse / layer: the attention input of position i). Only the attention's INPUT is needed for the rows -- the
    head's MoE and its output belong to the draft steps, not to the prompt. ``hidden`` [T, D] = the target's final-normed hidden
    (MistralLarge5TextModel.final_hidden), ``next_embeds`` [T, D] = the embeddings of tokens i + 1 (the last prompt row's next token is
    the first sampled one: its row is the decode's)."""
    m = _ml5()
    t_n = int(hidden.shape[0])
    dt = kernels.act
    x0 = head.fuse(next_embeds.to(dt), hidden.to(dt))
    xn = m._rms(x0, head.attn_norm, head.eps, dt)
    mixer = head.mixer
    L = int(getattr(mixer, "layer_id", 0) if layer_id is None else layer_id)
    loc = torch.arange(first_pos, first_pos + t_n, dtype=torch.int64, device=hidden.device)
    _, ik_new, _ = mixer.indexer.qkw(xn)
    rows.set_kv_buffer(L, loc, kernels.gemm(xn, mixer.wk).unsqueeze(1), kernels.gemm(xn, mixer.wv).unsqueeze(1))
    rows.set_index_k_buffer(L, loc, ik_new)


def moe_update(moe, shortcut: torch.Tensor, x: torch.Tensor, kernels: Kernels) -> torch.Tensor:
    """LatentShortcutMoE.forward in fp16: the model's router (fp32) on the fp16 shortcut, the latent, the card's experts, the latent norm,
    the shared expert -> float32 [T, D]."""
    m = _ml5()
    given = getattr(kernels, "route_given", None)
    g = given.pop(id(moe), None) if given else None
    ids, w = g if g is not None else moe.route(shortcut)
    acc = kernels.experts(moe, kernels.gemm(shortcut, moe.down_proj), ids, w)
    routed = kernels.gemm(m._rms(acc, moe.latent_norm, moe.eps, kernels.act), moe.up_proj)
    shared = kernels.gemm(m.clamped_relu2(kernels.gemm(x, moe.shared_w1), float(moe.cfg_clamp), False), moe.shared_w2)
    return routed.float() + shared.float()


def dense_update(mlp, x: torch.Tensor, kernels: Kernels) -> torch.Tensor:
    m = _ml5()
    return kernels.gemm(m.clamped_relu2(kernels.gemm(x, mlp.w1), float(mlp.clamp), False), mlp.w2)


def block_forward(blk, streams: torch.Tensor, st: Optional[GdpState], kernels: Kernels, cuts: Sequence[int] = (),
                  rows: Optional[RowsPool] = None, first_pos: int = 0) -> Tuple[torch.Tensor, List[GdpState]]:
    """MistralLarge5Block.forward (sequence form) for a chunk on the card: streams [T, S, D] (model dtype) -> streams after the block, and the
    GDP block's anchor snapshots. A GDP block carries ``st``; a sparse-MQA block reads / writes ``rows`` at [first_pos, first_pos + T).

    A chunk longer than ``kernels.mix_rows`` / ``kernels.ffn_rows`` runs in PIECES (the chunk as long as the card holds,
    the weights on the card for all of its pieces): the mixer half piece by piece in order (the GDP state and the request's rows carry over
    the pieces exactly as over chunks; the MoE shortcut of each row read BEFORE its mixer write, kept [T, D]), then the feed-forward half piece
    by piece (row-wise) -- ``streams`` is updated IN PLACE and returned. ``kernels.pace`` (22.12.: the V100s share one supply) says how long the next
    piece may be and rests after it; the arithmetic of a row does not depend on its piece."""
    m = _ml5()
    gdp = blk.spec.mixer == m.MIXER_GDP
    if gdp and st is None:
        raise ValueError(f"{MARK}: a GDP block needs its GdpState (zeros for a fresh sequence: new_gdp_state)")
    if not gdp and rows is None:
        raise ValueError(f"{MARK}: a sparse-MQA block needs the request's rows (RowsPool: index fp8 on the card, K/V int8 in the host copy)")
    act = kernels.act
    t_n = int(streams.shape[0])
    mix = int(getattr(kernels, "mix_rows", None) or t_n)
    ffn = int(getattr(kernels, "ffn_rows", None) or t_n)
    pace = getattr(kernels, "pace", None)
    if t_n <= mix and t_n <= ffn and (pace is None or pace.rows(t_n) >= t_n):
        out = _block_whole(blk, streams, st, kernels, cuts, rows, first_pos)
        if pace is not None:
            pace.after()
        return out
    moe = blk.spec.ffn == m.FFN_MOE
    sc = torch.empty(t_n, int(streams.shape[-1]), dtype=act, device=streams.device) if moe else None
    snaps: List[GdpState] = []
    want = sorted({int(c) for c in cuts})
    b = 0
    while b < t_n:
        a, b = b, min(t_n, b + (mix if pace is None else pace.rows(mix)))
        s = streams[a:b]
        if moe:                                 # the mixer's read and the MoE shortcut's of the same streams: one kernel on the card
            x, sc[a:b] = m._read_rms2(s, (blk.mixer_conn.read_logit, blk.input_norm, blk.mixer_conn, "_f_read"),
                                      (blk.moe.shortcut_read_logit, blk.moe.shortcut_norm, blk.moe, "_pdv100_shortcut"), blk.eps, act)
        else:
            x = blk.mixer_conn.read_norm(s, blk.input_norm, blk.eps, act)
        if gdp:
            pc = [c - a for c in want if a < c <= b] + ([0] if a == 0 and 0 in want else [])
            upd, sn = gdp_mixer(blk.mixer, x, st, kernels, pc)
            snaps.extend(sn)
        else:
            upd = kernels.sdsa(blk.mixer, x, rows, first_pos + a)
        del x
        blk.mixer_conn.write_(s, upd)
        del upd
        if pace is not None:
            pace.after()
    if blk.spec.ffn == m.FFN_NONE:
        return streams, snaps
    b = 0
    while b < t_n:
        a, b = b, min(t_n, b + (ffn if pace is None else pace.rows(ffn)))
        s = streams[a:b]
        x = blk.ffn_conn.read_norm(s, blk.ffn_norm, blk.eps, act)
        upd = dense_update(blk.mlp, x, kernels) if blk.spec.ffn == m.FFN_DENSE else moe_update(blk.moe, sc[a:b], x, kernels)
        del x
        blk.ffn_conn.write_(s, upd)
        del upd
        if pace is not None:
            pace.after()
    return streams, snaps


def prompt_prep_check(kernels: "V100Kernels", device, heads: int = 4, steps: int = 3, vd: int = 64, rows: int = 101,
                      log=lambda _m: None) -> str:
    """The prompt kernels of the GDP mixer on THIS card against their torch form (random rows after a window, a row count that is no multiple of the
    kernel's; the first launch compiles them for the card), by the tolerance contract. A difference or a failing build puts the model's torch
    chain back (``kernels.prompt_prep``), named. -> the line."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    if not kernels.prompt_prep:
        return f"{MARK} GDP conv + norms: the torch chain (switched off)"
    from flliper.kernels.ops.mamba import gdp_prompt as GP

    dev = torch.device(device)
    try:
        g = torch.Generator().manual_seed(1222)
        parts, bad = [], []
        cq, ck, cv = heads * 128, heads * steps * 128, heads * steps * vd
        raw = (torch.randn(rows, cq + ck + cv, generator=g) * 1.5).to(kernels.act).to(dev)
        tail = (torch.randn(3, cq + ck + cv, generator=g) * 1.5).to(kernels.act).to(dev)
        taps = (torch.randn(cq + ck + cv, 4, generator=g) * 0.5).to(dev)
        at = 0
        for name, w, vec in (("q", cq, 128), ("k", ck, 128), ("v", cv, 0)):
            r, t, p = raw[:, at:at + w].contiguous(), tail[:, at:at + w], taps[at:at + w].contiguous()
            ok, why, worst = tol_pair(GP.conv_prep_ref(r, t, p, vec), kernels.conv_prep(r, t, p, vec))
            parts.append(f"{name} {worst:.1e}")
            bad += [] if ok else [f"{name}: {why}"]
            at += w
        o, gate = torch.randn(rows, heads * vd, generator=g).to(dev), (torch.randn(rows, heads * vd, generator=g) * 1.5).to(kernels.act).to(dev)
        on = (1.0 + 0.2 * torch.randn(heads * vd, generator=g)).to(torch.bfloat16).to(dev)
        ok, why, worst = tol_pair(GP.gate_norm_ref(o, gate, on, 1e-6, heads, kernels.act), kernels.gate_norm(o, gate, on, 1e-6, heads))
        parts.append(f"gate + norm {worst:.1e}")
        bad += [] if ok else [f"gate + norm: {why}"]
        if bad:
            raise RuntimeError("; ".join(bad))
        line = f"{MARK} GDP conv + norms in one kernel OK on {dev} (worst relative difference to their torch form: {', '.join(parts)})"
    except Exception as exc:  # noqa: BLE001 -- the chain computes the same rule
        kernels.prompt_prep = False
        line = f"{MARK} GDP conv + norms FALLBACK to the torch chain: {type(exc).__name__}: {str(exc)[:240]}"
    log(line)
    return line


def glue_fp16_check(device, d: int = 4096, streams: int = 3, rows: int = 96, log=lambda _m: None) -> str:
    """The read / norm / write kernels in fp16 on THIS card against the torch chains they replace (random rows, the model's shapes; the first launch
    also compiles them for the card, before any request). By the tolerance contract (layers.formhp_tolerance.tol_pair: the reduction order is
    free). A difference or a failing build puts the chain back (``mistral_large_5.GLUE_FP16``), named: slower, never wrong. -> the line."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    m = _ml5()
    dev = torch.device(device)
    if not (m.GLUE_FUSED and m.GLUE_FP16):
        return f"{MARK} fp16 read / norm / write: the torch chain (switched off)"
    from flliper.kernels.ops.layernorm import wide_residual as WR

    g = torch.Generator().manual_seed(1222)
    eps, f16 = 1e-6, torch.float16
    x = (torch.randn(rows, streams, d, generator=g) * 0.7).to(torch.bfloat16).to(dev)
    f1, f2 = (torch.sigmoid(torch.randn(streams, generator=g)).to(torch.bfloat16).float().to(dev) for _ in range(2))
    w1, w2 = ((1.0 + 0.2 * torch.randn(d, generator=g)).to(torch.bfloat16).to(dev) for _ in range(2))
    ret, wr = (torch.rand(streams, generator=g).to(dev) for _ in range(2))
    u16, u32 = (torch.randn(rows, d, generator=g) * 0.3).to(f16).to(dev), (torch.randn(rows, d, generator=g) * 0.3).to(dev)

    def rms(r, w):
        r = r.to(f16).float()
        return (r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(f16)

    def read(f, w):
        return rms(torch.einsum("s,tsd->td", f, x.float()), w)

    def write(u):
        return (x.float() * ret[None, :, None] + u.float()[:, None, :] * wr[None, :, None]).to(x.dtype)

    try:
        a, b = WR.read_rms2(x, f1, w1, f2, w2, eps, f16)
        one = torch.ones(1, dtype=torch.float32, device=dev)
        own = x.clone()
        WR.wide_write(own, u16, ret, wr, out=own)
        got = {"read": (read(f1, w1), WR.read_rms(x, f1, w1, eps, f16)), "read x2 (a)": (read(f1, w1), a), "read x2 (b)": (read(f2, w2), b),
               "norm of an fp32 sum": (rms(u32, w1), WR.read_rms(u32, one, w1, eps, f16)), "write fp16": (write(u16), WR.wide_write(x, u16, ret, wr)),
               "write fp16 in place": (write(u16), own), "write fp32": (write(u32), WR.wide_write(x, u32, ret, wr))}
        parts, bad = [], []
        for name, (want, have) in got.items():
            ok, why, worst = tol_pair(want, have)
            parts.append(f"{name} {worst:.1e}")
            if not ok:
                bad.append(f"{name}: {why}")
        if bad:
            raise RuntimeError("; ".join(bad))
        line = f"{MARK} fp16 read / norm / write kernels OK on {dev} (worst relative difference to the torch chain: {', '.join(parts)})"
    except Exception as exc:  # noqa: BLE001 -- the chain computes the same thing
        m.GLUE_FP16 = False
        line = f"{MARK} fp16 read / norm / write FALLBACK to the torch chain: {type(exc).__name__}: {str(exc)[:240]}"
    log(line)
    return line


def _block_whole(blk, streams: torch.Tensor, st: Optional[GdpState], kernels: Kernels, cuts: Sequence[int], rows: Optional[RowsPool],
                 first_pos: int) -> Tuple[torch.Tensor, List[GdpState]]:
    """:func:`block_forward` of a chunk in one piece."""
    m = _ml5()
    act = kernels.act
    x = blk.mixer_conn.read_norm(streams, blk.input_norm, blk.eps, act)
    shortcut = None
    if blk.spec.ffn == m.FFN_MOE:
        shortcut = m._read_rms(streams, blk.moe.shortcut_read_logit, blk.moe.shortcut_norm, blk.eps, act, blk.moe, "_pdv100_shortcut")
    if blk.spec.mixer == m.MIXER_GDP:
        upd, snaps = gdp_mixer(blk.mixer, x, st, kernels, cuts)
    else:
        upd, snaps = kernels.sdsa(blk.mixer, x, rows, first_pos), []
    streams = blk.mixer_conn.write(streams, upd)
    if blk.spec.ffn == m.FFN_NONE:
        return streams, snaps
    x = blk.ffn_conn.read_norm(streams, blk.ffn_norm, blk.eps, act)
    upd = dense_update(blk.mlp, x, kernels) if blk.spec.ffn == m.FFN_DENSE else moe_update(blk.moe, shortcut, x, kernels)
    return blk.ffn_conn.write(streams, upd), snaps


def new_gdp_state(mixer, device) -> GdpState:
    return GdpState(torch.zeros(int(mixer.h), int(mixer.vd), int(mixer.kd), dtype=torch.float32, device=device), None)


def state_for_pool(st: GdpState, conv_dtype: torch.dtype, conv_rows: int, channels: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The runtime pool's form of a hand-off / anchor state: (S float32 [H, V, K], conv [C, kernel - 1] in the pool's dtype) -- the layout
    ``GDPMixer.extend_pool``'s ``put`` writes (``conv_buf [slot, C, kernel - 1]``); a fresh sequence's missing window = zeros."""
    conv = (torch.zeros(channels, conv_rows, dtype=conv_dtype, device=st.S.device) if st.conv is None
            else st.conv.transpose(0, 1).to(conv_dtype).contiguous())
    return st.S.float().contiguous(), conv


def state_from_pool(S: torch.Tensor, conv: torch.Tensor, dtype: torch.dtype, device=None) -> GdpState:
    """The inverse of :func:`state_for_pool`: a GDP block's state in the runtime pool's form (S float32 [H, V, K], conv [C, kernel - 1])
    -> the P worker's GdpState (S float32, the conv window [kernel - 1, C] in the activation dtype) -- a PREFIX job starts from the
    anchor rank 0's tree holds."""
    dev = S.device if device is None else device
    return GdpState(S.to(dev, dtype=torch.float32).clone(), conv.to(dev).transpose(0, 1).to(dtype).contiguous())


def state_bytes(mixer, conv_dtype: torch.dtype) -> int:
    """Bytes of one GDP block's hand-off state: S float32 [H, V, K] + the conv window [C, kernel - 1] in ``conv_dtype``."""
    c = int(mixer.wq.shape[0]) + int(mixer.wk.shape[0]) + int(mixer.wv.shape[0])
    width = int(mixer.q_conv1d.shape[1])
    return int(mixer.h) * int(mixer.vd) * int(mixer.kd) * 4 + c * (width - 1) * torch.empty((), dtype=conv_dtype).element_size()
