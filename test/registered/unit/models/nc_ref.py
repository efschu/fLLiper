# SPDX-License-Identifier: Apache-2.0
"""NemoChonk (Mistral Large 5 family) -- plain torch reference of the text forward ("Orakel").

Rechenvorschrift: mistral/Mistral5-NemoChonk-Preview (vLLM fork @16916ca, Apache-2.0), files
vllm/models/mistral/mistral_large5/nvidia/{model,gdp,moe,mlp,wide_residual,indexer,sparse_mqa}.py and
vllm/models/mistral/common/layer_pattern.py; cross-read against llama.cpp src/models/nemochonk.cpp (MIT).
Nothing is imported from either: this file is the sequential, unfused form of the same arithmetic.

What is NOT reproduced (named, so that nobody reads more into a match than there is):
  * the dynamic MXFP8 quantisation of activations in front of the FP8 linears and the FP8 K/V and indexer rows
    (`quantization.qformat_act`, `dsa.fp8_kv_cache`, `dsa.fp8_indexer`) -- the reference here runs W(bf16) A(bf16);
  * tensor parallelism, MTP, vision.

Rounding points (prec="bf16"): every linear output, every norm output, the residual streams and the activations are
rounded to bfloat16, the arithmetic between two rounding points is float32 -- the layout of the fused kernels of the
fork (wide_residual._fused_wide_read_rms_norm_kernel, mlp._clamped_relu2_kernel, moe.clamped_relu2).
prec="fp32" rounds nowhere (for algebraic identities in tests).

Weights come through a callable ``get(name) -> torch.Tensor`` with the CHECKPOINT names (``layers.<sublayer>....``),
so the same code runs on the streamed checkpoint and on small random dicts.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


# ----------------------------------------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Block:
    idx: int
    mixer: str            # "gdp" | "attn"
    ffn: str              # "none" | "dense" | "moe"
    mixer_sub: int        # sublayer index of the mixer (checkpoint ``layers.<n>``)
    ffn_sub: Optional[int]

    @property
    def ffn_ckpt(self) -> int:
        """Where the checkpoint files the feed-forward's tensors (megatron naming, read from the safetensors headers):
        a MoE's -- router, experts, shared expert, ffn_norm, ffn_connection, shortcut read -- under the MIXER's position
        (the ``E`` positions carry no tensors), a dense feed-forward's under its own ``-`` position."""
        return self.mixer_sub if self.ffn == "moe" else self.ffn_sub


def parse_pattern(pattern: str) -> List[Block]:
    """``M`` GDP, ``*`` attention, ``-`` dense FFN, ``E`` MoE; an FFN belongs to the mixer right before it."""
    out: List[Block] = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            out.append(Block(len(out), "gdp" if ch == "M" else "attn", "none", i, None))
        elif ch in "-E" and out and out[-1].ffn == "none" and out[-1].ffn_sub is None:
            out[-1].ffn = "dense" if ch == "-" else "moe"
            out[-1].ffn_sub = i
        else:
            raise ValueError(f"unexpected {ch!r} at {i} of {pattern!r}")
    return out


@dataclass
class Cfg:
    dim: int
    pattern: str
    n_heads: int
    head_dim: int
    n_kv_heads: int
    hidden_dim: int
    norm_eps: float
    vocab_size: int
    streams: int
    max_forget: float
    clamp: float
    # gdp
    g_heads: int
    g_kdim: int
    g_vdim: int
    g_conv: int
    g_house: int
    g_lower: Optional[float]
    # moe
    n_experts: int
    top_k: int
    routed_scale: float
    e_hidden: int
    e_latent: int
    bias_space: str
    use_bias: bool
    # dsa
    i_topk: int
    i_heads: int
    i_dim: int
    i_eps: float
    blocks: List[Block] = field(default_factory=list)

    @staticmethod
    def from_params(p: dict) -> "Cfg":
        gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
        wr = p["residual"]["wide_residual"]
        for name, got, want in (("layer_naming_convention", p.get("layer_naming_convention"), "megatron"),
                                ("ffn_type", p.get("ffn_type"), "squared_relu"), ("nope", p.get("nope"), "nope"),
                                ("moe.shortcut_moe_pos1", moe.get("shortcut_moe_pos1"), True),
                                ("moe.expert_latent_rms_norm", moe.get("expert_latent_rms_norm"), True),
                                ("gdp.output_gate", gdp.get("output_gate"), "mamba2"),
                                ("moe.renorm_strategy", moe.get("renorm_strategy"), "NORMALIZED_SIGMOID")):
            if got != want:
                raise ValueError(f"{name}={got!r}, this reference computes {want!r} only")
        if gdp["n_qk_heads"] != gdp["n_v_heads"]:
            raise ValueError("gdp needs n_qk_heads == n_v_heads")
        if len(p["hybrid_layer_pattern"]) != p["n_layers"]:
            raise ValueError("pattern length != n_layers")
        decay = gdp.get("decay") or {}
        c = Cfg(dim=p["dim"], pattern=p["hybrid_layer_pattern"], n_heads=p["n_heads"], head_dim=p["head_dim"],
                n_kv_heads=p["n_kv_heads"], hidden_dim=p["hidden_dim"], norm_eps=p["norm_eps"], vocab_size=p["vocab_size"],
                streams=wr["num_residuals"], max_forget=float(wr["retention"]["max_forget"]),
                clamp=float(p["squared_relu_tanh_clamp_scale"]),
                g_heads=gdp["n_qk_heads"], g_kdim=gdp["qk_head_dim"], g_vdim=gdp["v_head_dim"], g_conv=gdp["conv_kernel_size"],
                g_house=gdp["num_householder"], g_lower=decay.get("lower_bound"),
                n_experts=moe["num_experts"], top_k=moe["num_experts_per_tok"], routed_scale=float(moe.get("routed_scale", 1.0)),
                e_hidden=moe["expert_hidden_dim"], e_latent=moe["expert_latent_dim"],
                bias_space=moe.get("router_bias_space", "score"), use_bias=bool(moe.get("use_load_balancing_bias", True)),
                i_topk=int(dsa["topk"]), i_heads=int(dsa["n_heads"]), i_dim=int(dsa["head_dim"]),
                i_eps=float(dsa.get("norm_eps", 1e-6)))
        c.blocks = parse_pattern(c.pattern)
        return c


# ----------------------------------------------------------------------------------------------------------------------
# small pieces
# ----------------------------------------------------------------------------------------------------------------------
class P:
    """Rounding policy. ``quant``: what is done with the linears whose weight ships QAT block scales
    (``<name>.qscale_weight``, FP8-E4M3, 1 x 32): "none" -- the stored BF16 weight as it is (what llama.cpp computes);
    "w8" -- the weight rounded onto its FP8 grid (the Mistral reference's ``quantize_weight_to_mxfp8``); "w8a8" -- also
    the input of those linears quantised dynamically to MXFP8 (blocks of 32, power-of-two scale from amax / 448, as the
    reference's ``wide_residual._rms_norm_store``). The stored BF16 weights are NOT on the grid (measured: ~6 % of the
    values), so these are three different models; the routed experts' activations stay 16 bit in all three."""

    def __init__(self, prec: str = "bf16", quant: str = "none"):
        assert prec in ("bf16", "fp32") and quant in ("none", "w8", "w8a8")
        self.prec = prec
        self.quant = quant

    def r(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.bfloat16).to(torch.float32) if self.prec == "bf16" else x


def lin(p: P, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return p.r(F.linear(x, w.to(torch.float32)))


def fp8_round(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)


def fp8_weight(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """BF16 weight [N, K] and its float32 power-of-two block scales [N, K / 32] -> the weight on its FP8 grid."""
    rows, blocks = scale.shape
    sc = scale.to(torch.float32).unsqueeze(-1)
    return (fp8_round(w.to(torch.float32).view(rows, blocks, -1) / sc) * sc).view(w.shape)


def mxfp8_act(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Dynamic MXFP8 of an activation along its last dim: per block of 32 the scale 2^ceil(log2(amax / 448)), values
    rounded to E4M3 (nearest even), dequantised."""
    shape = x.shape
    y = x.to(torch.float32).reshape(*shape[:-1], shape[-1] // block, block)
    amax = y.abs().amax(-1, keepdim=True) / 448.0
    e = torch.ceil(torch.log2(amax.clamp_min(1e-38)))
    sc = torch.where(amax > 0, torch.pow(2.0, e), torch.ones_like(amax))
    return (fp8_round(y / sc) * sc).reshape(shape)


def qlin(p: P, x: torch.Tensor, get: Callable, name: str) -> torch.Tensor:
    """linear ``name`` (``name.weight``), honouring ``p.quant`` when the checkpoint ships ``name.qscale_weight``."""
    w = get(name + ".weight")
    if p.quant != "none":
        try:
            sc = get(name + ".qscale_weight")
        except KeyError:
            sc = None
        if sc is not None:
            w = fp8_weight(w, sc)
            if p.quant == "w8a8":
                x = mxfp8_act(x)
    return lin(p, x, w)


def wide_read(p: P, streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    """streams [T, S, D] -> sum_s r(sigmoid(l_s)) * x_s (float32, not rounded: the norm rounds its input)."""
    f = p.r(torch.sigmoid(read_logit.to(torch.float32)))
    return torch.einsum("s,tsd->td", f, streams)


def rms_norm(p: P, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = p.r(x)
    var = x.pow(2).mean(-1, keepdim=True)
    return p.r(x * torch.rsqrt(var + eps) * w.to(torch.float32))


def wide_write(p: P, streams: torch.Tensor, update: torch.Tensor, write_logit: torch.Tensor, retention_logit: torch.Tensor,
               max_forget: float) -> torch.Tensor:
    """x_s <- x_s * (1 - max_forget * sigmoid(-ret_s)) + update * 2 * sigmoid(w_s)."""
    wr = 2.0 * torch.sigmoid(write_logit.to(torch.float32))
    ret = 1.0 - max_forget * torch.sigmoid(-retention_logit.to(torch.float32))
    return p.r(streams * ret[None, :, None] + update[:, None, :] * wr[None, :, None])


def clamped_relu2(p: P, x: torch.Tensor, clamp: float, round_before_square: bool) -> torch.Tensor:
    """relu(clamp * tanh(x / clamp))^2. ``round_before_square``: the routed experts' rounding point (moe.clamped_relu2
    rounds the clamped value to the activation dtype and squares in it); the dense / shared FFN kernel squares in float32."""
    c = clamp * torch.tanh(x / clamp)
    if round_before_square:
        c = p.r(c)
    return p.r(torch.relu(c).square())


def mxfp4_dequant(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """packed uint8 [N, K/2] (value 2j in the low nibble), scale uint8 [N, K/32] (E8M0: 2^(e-127)) -> float32 [N, K]."""
    n, half = packed.shape
    pk = packed.to(torch.int64)
    codes = torch.stack((pk & 0xF, pk >> 4), dim=-1).reshape(n, half * 2)
    val = E2M1[codes & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)
    sc = torch.pow(torch.tensor(2.0, dtype=torch.float64), scale.to(torch.float64) - 127.0).to(torch.float32)
    return val * sc.repeat_interleave(32, dim=1)


def layer_norm(p: P, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return p.r(F.layer_norm(x, (x.shape[-1],), w.to(torch.float32), b.to(torch.float32), eps))


# ----------------------------------------------------------------------------------------------------------------------
# Gated DeltaProduct
# ----------------------------------------------------------------------------------------------------------------------
def gdp_gates(cfg: Cfg, decay: torch.Tensor, beta_logits: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor):
    """log decay g [T, H] (<= 0) and beta [T, H, R], both float32 (gdp.compute_log_decay / _gates)."""
    g = -torch.exp(a_log.to(torch.float32)) * F.softplus(decay.to(torch.float32) + dt_bias.to(torch.float32))
    if cfg.g_lower is not None:
        g = g.clamp_min(cfg.g_lower)
    return g, torch.sigmoid(beta_logits.to(torch.float32))


def l2n(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def gdp_recurrence_naive(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                         state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """The rule, token by token, in float32.

    q [T, H, K], k [T, H, R, K], v [T, H, R, V], g [T, H], beta [T, H, R]; state [H, V, K].
    Per token: S <- exp(g) S; then R times S <- S + beta_j (v_j - S k_j) k_j^T with k_j l2-normalised;
    o = S (l2norm(q) * K^-1/2).  Returns o [T, H, V], final state.
    """
    t_n, h_n, r_n, k_n = k.shape
    v_n = v.shape[-1]
    s = torch.zeros(h_n, v_n, k_n, dtype=torch.float32) if state is None else state.to(torch.float32).clone()
    qn = l2n(q.to(torch.float32)) * (k_n ** -0.5)
    kn = l2n(k.to(torch.float32))
    vf = v.to(torch.float32)
    out = torch.empty(t_n, h_n, v_n, dtype=torch.float32)
    for t in range(t_n):
        s = s * torch.exp(g[t])[:, None, None]
        for j in range(r_n):
            kk = kn[t, :, j]                                              # [H, K]
            u = (vf[t, :, j] - torch.einsum("hvk,hk->hv", s, kk)) * beta[t, :, j, None]
            s = s + u[:, :, None] * kk[:, None, :]
        out[t] = torch.einsum("hvk,hk->hv", s, qn[t])
    return out, s


def gdp_expand(q, k, v, g, beta):
    """The fork's ``_expand_householder_updates``: T tokens -> T*R steps of the single-update rule. Decay on a token's
    first step only, q reads on its last step only. Shapes [1, T*R, H, *]."""
    t_n, h_n, r_n, _ = k.shape
    eq = q.new_zeros(t_n, r_n, *q.shape[1:])
    eq[:, -1] = q
    eg = g.new_zeros(t_n, r_n, g.shape[1])
    eg[:, 0] = g
    return (eq.flatten(0, 1).unsqueeze(0), k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
            v.transpose(1, 2).flatten(0, 1).unsqueeze(0), eg.flatten(0, 1).unsqueeze(0),
            beta.transpose(1, 2).flatten(0, 1).unsqueeze(0))


def causal_conv_silu(x: torch.Tensor, w: torch.Tensor, tail: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """x [T, C], w [C, W]; y[t] = sum_j w[:, j] x[t - (W-1) + j]; zero history unless ``tail`` [W-1, C]. -> silu(y), new tail."""
    width = w.shape[1]
    hist = x.new_zeros(width - 1, x.shape[1]) if tail is None else tail.to(x.dtype)
    xx = torch.cat((hist, x), 0)
    y = F.conv1d(xx.t().unsqueeze(0), w.to(torch.float32).unsqueeze(1), groups=x.shape[1])[0].t()
    return F.silu(y), xx[-(width - 1):].clone()


def gdp_mixer(p: P, cfg: Cfg, get: Callable, pre: str, h: torch.Tensor, st: Optional[dict] = None,
              recurrence: Callable = gdp_recurrence_naive) -> torch.Tensor:
    """h [T, D] (normed read) -> update [T, D]. ``st``: dict with 'S' and 'conv' carried across calls."""
    hh, kd, vd, r = cfg.g_heads, cfg.g_kdim, cfg.g_vdim, cfg.g_house
    a = pre + "attention."
    q = lin(p, h, get(a + "wq.weight"))
    k = lin(p, h, get(a + "wk.weight"))
    v = lin(p, h, get(a + "wv.weight"))
    gate = lin(p, h, get(a + "wo_gate.weight"))
    decay = lin(p, h, get(a + "w_decay.weight"))
    beta_l = lin(p, h, get(a + "w_beta.weight"))
    cw = torch.cat((get(a + "q_conv1d.weight"), get(a + "k_conv1d.weight"), get(a + "v_conv1d.weight")), 0)
    mixed, tail = causal_conv_silu(torch.cat((q, k, v), -1), cw, None if st is None else st.get("conv"))
    mixed = p.r(mixed)
    t_n = h.shape[0]
    q, k, v = mixed.split([hh * kd, hh * r * kd, hh * r * vd], dim=-1)
    q = q.reshape(t_n, hh, kd)
    k = k.reshape(t_n, hh, r, kd)
    v = v.reshape(t_n, hh, r, vd)
    g, beta = gdp_gates(cfg, decay, beta_l.reshape(t_n, hh, r), get(a + "decay.A_log"), get(a + "decay.dt_bias"))
    o, s = recurrence(q, k, v, g, beta, None if st is None else st.get("S"))
    if st is not None:
        st["S"], st["conv"] = s, tail
    o = p.r(o).reshape(t_n, hh * vd)
    # RMSNormGated(group_size=v_dim, norm_before_gate=False, silu): norm(o * silu(gate)) per head group
    x = (o * F.silu(gate)).reshape(t_n, hh, vd)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.norm_eps)
    x = p.r(x.reshape(t_n, hh * vd) * get(a + "o_norm.weight").to(torch.float32))
    return lin(p, x, get(a + "wo.weight"))


# ----------------------------------------------------------------------------------------------------------------------
# sparse MQA + DSA indexer
# ----------------------------------------------------------------------------------------------------------------------
def indexer_qkw(p: P, cfg: Cfg, get: Callable, pre: str, h: torch.Tensor):
    i = pre + "attention.indexer."
    qin = layer_norm(p, h, get(i + "q_input_norm.weight"), get(i + "q_input_norm.bias"), cfg.i_eps)
    q = qlin(p, qin, get, i + "wq_b").reshape(-1, cfg.i_heads, cfg.i_dim)
    k = layer_norm(p, lin(p, h, get(i + "wk.weight")), get(i + "k_norm.weight"), get(i + "k_norm.bias"), cfg.i_eps)
    w = lin(p, h, get(i + "weights_proj.weight")) * (cfg.i_dim ** -0.5 * cfg.i_heads ** -0.5)
    return q, k, w


def indexer_scores(q: torch.Tensor, k_all: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """q [T, Hi, Di], k_all [N, Di], w [T, Hi] -> [T, N]: sum_h w_h relu(q_h . k)."""
    return torch.einsum("thn,th->tn", torch.relu(torch.einsum("thd,nd->thn", q, k_all)), w)


def sparse_select(cfg: Cfg, scores: torch.Tensor, first_pos: int) -> torch.Tensor:
    """bool [T, N]: token t (absolute position first_pos + t) may read key n: n <= pos and n in its top-k scores."""
    t_n, n_n = scores.shape
    pos = first_pos + torch.arange(t_n)
    causal = torch.arange(n_n)[None, :] <= pos[:, None]
    if n_n <= cfg.i_topk:
        return causal
    sc = scores.masked_fill(~causal, float("-inf"))
    idx = sc.topk(cfg.i_topk, dim=-1).indices
    sel = torch.zeros_like(causal)
    sel.scatter_(1, idx, True)
    return sel & causal


def attn_mixer(p: P, cfg: Cfg, get: Callable, pre: str, h: torch.Tensor, st: Optional[dict] = None,
               trace: Optional[dict] = None) -> torch.Tensor:
    a = pre + "attention."
    t_n = h.shape[0]
    q = qlin(p, h, get, a + "wq").reshape(t_n, cfg.n_heads, cfg.head_dim)
    k = qlin(p, h, get, a + "wk")
    v = qlin(p, h, get, a + "wv")
    if cfg.n_kv_heads != 1:
        raise ValueError("one K/V head only")
    iq, ik, iw = indexer_qkw(p, cfg, get, pre, h)
    first = 0
    if st is not None:
        if "K" in st:
            first = st["K"].shape[0]
            k, v, ik = torch.cat((st["K"], k)), torch.cat((st["V"], v)), torch.cat((st["IK"], ik))
        st["K"], st["V"], st["IK"] = k, v, ik
    sel = sparse_select(cfg, indexer_scores(iq, ik, iw), first)
    if trace is not None:
        trace["sel_count"] = sel.sum(-1)
    att = torch.einsum("thd,nd->thn", q, k) * (cfg.head_dim ** -0.5)
    att = att.masked_fill(~sel[:, None, :], float("-inf")).softmax(-1)
    o = p.r(torch.einsum("thn,nd->thd", att, v)).reshape(t_n, cfg.n_heads * v.shape[-1])
    return qlin(p, o, get, a + "wo")


# ----------------------------------------------------------------------------------------------------------------------
# FFN / MoE
# ----------------------------------------------------------------------------------------------------------------------
def dense_ffn(p: P, cfg: Cfg, get: Callable, name: str, x: torch.Tensor) -> torch.Tensor:
    """``name``.w1 / ``name``.w2 with the float32-squared clamped ReLU^2 between."""
    return qlin(p, clamped_relu2(p, qlin(p, x, get, name + ".w1"), cfg.clamp, False), get, name + ".w2")


def route(cfg: Cfg, logits: torch.Tensor, bias: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """float32 logits [T, E] -> ids [T, k], weights [T, k] = sigmoid(l)[ids] / sum * routed_scale; the bias moves the
    selection only (score space: sigmoid(l) + b; logit space: l + b)."""
    scores = torch.sigmoid(logits)
    keys = scores
    if bias is not None:
        keys = (logits + bias) if cfg.bias_space == "logit" else (scores + bias)
    ids = keys.topk(cfg.top_k, dim=-1).indices
    w = scores.gather(1, ids)
    return ids, w / w.sum(-1, keepdim=True) * cfg.routed_scale


def latent_moe(p: P, cfg: Cfg, get: Callable, pre: str, shortcut: torch.Tensor, ffn_in: torch.Tensor,
               expert: Callable[[int], Tuple[torch.Tensor, torch.Tensor]], trace: Optional[dict] = None) -> torch.Tensor:
    """shortcut: normed read taken at the block start (before the mixer); ffn_in: normed read after the mixer's write.
    ``expert(e)`` -> (w1 [He, L], w2 [L, He]) float32. Returns routed + shared [T, D] (float32 sum, the write rounds)."""
    logits = F.linear(shortcut, get(pre + "gate.weight").to(torch.float32))
    bias = get(pre + "router_biases").to(torch.float32) if cfg.use_bias else None
    ids, w = route(cfg, logits, bias)
    lat = lin(p, shortcut, get(pre + "routed_expert_down_proj.weight"))
    acc = torch.zeros(shortcut.shape[0], cfg.e_latent, dtype=torch.float32)
    for e in torch.unique(ids).tolist():
        rows, cols = (ids == e).nonzero(as_tuple=True)
        w1, w2 = expert(e)
        y = lin(p, clamped_relu2(p, lin(p, lat[rows], w1), cfg.clamp, True), w2)
        acc.index_add_(0, rows, y * w[rows, cols, None])
    routed = lin(p, rms_norm(p, acc, get(pre + "routed_expert_norm.weight"), cfg.norm_eps),
                 get(pre + "routed_expert_up_proj.weight"))
    shared = dense_ffn(p, cfg, get, pre + "shared_experts", ffn_in)
    if trace is not None:
        trace.update(router_ids=ids, router_w=w, routed=routed, shared=shared)
    return routed + shared


# ----------------------------------------------------------------------------------------------------------------------
# block / model
# ----------------------------------------------------------------------------------------------------------------------
def block_forward(p: P, cfg: Cfg, get: Callable, b: Block, streams: torch.Tensor, st: Optional[dict] = None,
                  trace: Optional[dict] = None, recurrence: Callable = gdp_recurrence_naive) -> torch.Tensor:
    m = f"layers.{b.mixer_sub}."
    h = rms_norm(p, wide_read(p, streams, get(m + "attention_connection.reader.read_logit")),
                 get(m + "attention_norm.weight"), cfg.norm_eps)
    shortcut = None
    if b.ffn == "moe":
        f = f"layers.{b.ffn_ckpt}."
        shortcut = rms_norm(p, wide_read(p, streams, get(f + "shortcut_moe_reader.read_logit")),
                            get(f + "shortcut_moe_pre_norm.weight"), cfg.norm_eps)
    if b.mixer == "gdp":
        upd = gdp_mixer(p, cfg, get, m, h, st, recurrence)
    else:
        upd = attn_mixer(p, cfg, get, m, h, st, trace)
    if trace is not None:
        trace["mixer_in"], trace["mixer_out"] = h, upd
    streams = wide_write(p, streams, upd, get(m + "attention_connection.writer.write_logit"),
                         get(m + "attention_connection.writer.discount.retention_logit"), cfg.max_forget)
    if b.ffn == "none":
        return streams
    f = f"layers.{b.ffn_ckpt}."
    x = rms_norm(p, wide_read(p, streams, get(f + "ffn_connection.reader.read_logit")), get(f + "ffn_norm.weight"), cfg.norm_eps)
    if b.ffn == "dense":
        upd = dense_ffn(p, cfg, get, f + "ffn.ffn", x)
    else:
        def expert(e: int):
            b_ = f"{f}experts.{e}."
            return (mxfp4_dequant(get(b_ + "w1.weight"), get(b_ + "w1.weight_scale")),
                    mxfp4_dequant(get(b_ + "w2.weight"), get(b_ + "w2.weight_scale")))
        upd = latent_moe(p, cfg, get, f, shortcut, x, expert, trace)
    if trace is not None:
        trace["ffn_in"], trace["ffn_out"] = x, upd
    return wide_write(p, streams, upd, get(f + "ffn_connection.writer.write_logit"),
                      get(f + "ffn_connection.writer.discount.retention_logit"), cfg.max_forget)


def embed(p: P, cfg: Cfg, get: Callable, ids: torch.Tensor) -> torch.Tensor:
    e = get("tok_embeddings.weight")[ids].to(torch.float32)
    return e[:, None, :].repeat(1, cfg.streams, 1)


def head(p: P, cfg: Cfg, get: Callable, streams: torch.Tensor, chunk: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """final normed hidden [T, D] and float32 logits [T, V] (``unemb_logits_in_fp32``)."""
    x = rms_norm(p, wide_read(p, streams, get("wide_residual_readout.read_logit")), get("norm.weight"), cfg.norm_eps)
    w = get("output.weight")
    return x, torch.cat([F.linear(x[i:i + chunk], w.to(torch.float32)) for i in range(0, x.shape[0], chunk)], 0)


def forward(p: P, cfg: Cfg, get: Callable, ids: torch.Tensor, state: Optional[List[dict]] = None, on_block=None,
            last_block: Optional[int] = None, recurrence: Callable = gdp_recurrence_naive):
    """ids [T] -> (final hidden [T, D], logits [T, V]). ``state``: list of per-block dicts (decode continues on it).
    ``on_block(i, streams, trace)`` after each block."""
    streams = embed(p, cfg, get, ids)
    if on_block is not None:
        on_block(-1, streams, {})
    for b in cfg.blocks:
        if last_block is not None and b.idx > last_block:
            return streams, None
        tr: dict = {}
        streams = block_forward(p, cfg, get, b, streams, None if state is None else state[b.idx], tr, recurrence)
        if on_block is not None:
            on_block(b.idx, streams, tr)
    return head(p, cfg, get, streams)


# ----------------------------------------------------------------------------------------------------------------------
# random small models (unit tests of ports)
# ----------------------------------------------------------------------------------------------------------------------
def small_params(pattern: str = "M-M*EMEM*EM-", dim: int = 64) -> dict:
    return {"dim": dim, "n_layers": len(pattern), "head_dim": 16, "hidden_dim": 4 * dim, "n_heads": 4, "n_kv_heads": 1,
            "norm_eps": 1e-5, "vocab_size": 97, "nope": "nope", "hybrid_layer_pattern": pattern, "yarn": None,
            "max_position_embeddings": 4096, "tied_embeddings": False, "unemb_logits_in_fp32": True,
            "converted": {"PackMxfp4RoutedExperts": True},
            "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
            "dsa": {"topk": 8, "n_heads": 6, "head_dim": 8, "norm_eps": 1e-6},   # 6 heads: with 2 the relu scores tie at 0
           
            "moe": {"num_experts": 12, "num_experts_per_tok": 3, "routed_scale": 3.16, "expert_hidden_dim": 64,
                    "num_shared_experts": 1, "expert_latent_dim": 32, "expert_latent_rms_norm": True,
                    "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
                    "router_bias_space": "score"},
            "gdp": {"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 8, "v_head_dim": 4, "conv_kernel_size": 4,
                    "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}}}


def mxfp4_quant(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """float [N, K] (K % 32 == 0) -> (packed uint8 [N, K/2], scale uint8 [N, K/32]); nearest E2M1 code per group of 32."""
    n, k = w.shape
    g = w.to(torch.float32).reshape(n, k // 32, 32)
    amax = g.abs().amax(-1).clamp_min(1e-30)
    e = torch.ceil(torch.log2(amax / 6.0)).clamp(-127, 127)
    x = g / torch.pow(2.0, e)[..., None]
    code = (x.abs()[..., None] - E2M1).abs().argmin(-1)
    code = code | ((x < 0) & (code != 0)).to(torch.int64) * 8
    code = code.reshape(n, k // 2, 2)
    return (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8), (e + 127).to(torch.uint8)


def random_weights(params: dict, seed: int = 0, scale: float = 1.0) -> Dict[str, torch.Tensor]:
    """A checkpoint-shaped dict (checkpoint names and dtypes: BF16 trunk, uint8 MXFP4 experts, F32 router bias)."""
    cfg = Cfg.from_params(params)
    gen = torch.Generator().manual_seed(seed)
    d = cfg.dim
    w: Dict[str, torch.Tensor] = {}

    def rnd(*shape, s=None):
        s = (shape[-1] ** -0.5 if len(shape) > 1 else 1.0) * scale if s is None else s
        return (torch.randn(*shape, generator=gen) * s).to(torch.bfloat16)

    def conn(prefix):
        w[prefix + "reader.read_logit"] = rnd(cfg.streams, s=1.0)
        w[prefix + "writer.write_logit"] = rnd(cfg.streams, s=1.0)
        w[prefix + "writer.discount.retention_logit"] = rnd(cfg.streams, s=2.0)

    w["tok_embeddings.weight"] = rnd(cfg.vocab_size, d, s=1.0)
    w["output.weight"] = rnd(cfg.vocab_size, d)
    w["norm.weight"] = (1 + 0.1 * torch.randn(d, generator=gen)).to(torch.bfloat16)
    w["wide_residual_readout.read_logit"] = rnd(cfg.streams, s=1.0)
    for b in cfg.blocks:
        m = f"layers.{b.mixer_sub}."
        conn(m + "attention_connection.")
        w[m + "attention_norm.weight"] = (1 + 0.1 * torch.randn(d, generator=gen)).to(torch.bfloat16)
        a = m + "attention."
        if b.mixer == "gdp":
            hh, kd, vd, r = cfg.g_heads, cfg.g_kdim, cfg.g_vdim, cfg.g_house
            w[a + "wq.weight"] = rnd(hh * kd, d)
            w[a + "wk.weight"] = rnd(hh * r * kd, d)
            w[a + "wv.weight"] = rnd(hh * r * vd, d)
            w[a + "wo_gate.weight"] = rnd(hh * vd, d)
            w[a + "w_decay.weight"] = rnd(hh, d)
            w[a + "w_beta.weight"] = rnd(hh * r, d)
            w[a + "wo.weight"] = rnd(d, hh * vd)
            w[a + "q_conv1d.weight"] = rnd(hh * kd, cfg.g_conv, s=0.5)
            w[a + "k_conv1d.weight"] = rnd(hh * r * kd, cfg.g_conv, s=0.5)
            w[a + "v_conv1d.weight"] = rnd(hh * r * vd, cfg.g_conv, s=0.5)
            w[a + "decay.A_log"] = rnd(hh, s=0.5)
            w[a + "decay.dt_bias"] = rnd(hh, s=1.0)
            w[a + "o_norm.weight"] = (1 + 0.1 * torch.randn(hh * vd, generator=gen)).to(torch.bfloat16)
        else:
            w[a + "wq.weight"] = rnd(cfg.n_heads * cfg.head_dim, d)
            w[a + "wk.weight"] = rnd(cfg.head_dim, d)
            w[a + "wv.weight"] = rnd(cfg.head_dim, d)
            w[a + "wo.weight"] = rnd(d, cfg.n_heads * cfg.head_dim)
            i = a + "indexer."
            w[i + "q_input_norm.weight"] = (1 + 0.1 * torch.randn(d, generator=gen)).to(torch.bfloat16)
            w[i + "q_input_norm.bias"] = rnd(d, s=0.1)
            w[i + "wq_b.weight"] = rnd(cfg.i_heads * cfg.i_dim, d)
            w[i + "wk.weight"] = rnd(cfg.i_dim, d)
            w[i + "k_norm.weight"] = (1 + 0.1 * torch.randn(cfg.i_dim, generator=gen)).to(torch.bfloat16)
            w[i + "k_norm.bias"] = rnd(cfg.i_dim, s=0.1)
            w[i + "weights_proj.weight"] = rnd(cfg.i_heads, d)
        if b.ffn == "none":
            continue
        f = f"layers.{b.ffn_ckpt}."
        conn(f + "ffn_connection.")
        w[f + "ffn_norm.weight"] = (1 + 0.1 * torch.randn(d, generator=gen)).to(torch.bfloat16)
        if b.ffn == "dense":
            w[f + "ffn.ffn.w1.weight"] = rnd(cfg.hidden_dim, d)
            w[f + "ffn.ffn.w2.weight"] = rnd(d, cfg.hidden_dim)
            continue
        w[f + "shortcut_moe_reader.read_logit"] = rnd(cfg.streams, s=1.0)
        w[f + "shortcut_moe_pre_norm.weight"] = (1 + 0.1 * torch.randn(d, generator=gen)).to(torch.bfloat16)
        w[f + "gate.weight"] = rnd(cfg.n_experts, d, s=1.0 * d ** -0.5 * 3)
        w[f + "router_biases"] = (0.05 * torch.randn(cfg.n_experts, generator=gen)).to(torch.float32)
        w[f + "routed_expert_down_proj.weight"] = rnd(cfg.e_latent, d)
        w[f + "routed_expert_norm.weight"] = (1 + 0.1 * torch.randn(cfg.e_latent, generator=gen)).to(torch.bfloat16)
        w[f + "routed_expert_up_proj.weight"] = rnd(d, cfg.e_latent)
        w[f + "shared_experts.w1.weight"] = rnd(cfg.e_hidden, d)
        w[f + "shared_experts.w2.weight"] = rnd(d, cfg.e_hidden)
        for e in range(cfg.n_experts):
            for nm, shape in (("w1", (cfg.e_hidden, cfg.e_latent)), ("w2", (cfg.e_latent, cfg.e_hidden))):
                pk, sc = mxfp4_quant(torch.randn(*shape, generator=gen) * shape[1] ** -0.5 * scale)
                w[f"{f}experts.{e}.{nm}.weight"], w[f"{f}experts.{e}.{nm}.weight_scale"] = pk, sc
    return w
