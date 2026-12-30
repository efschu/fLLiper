# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash: the text model's arithmetic with a running state (a prompt in pieces, then token by token) over an EXL3 checkpoint.

40 blocks = 20 causal-encoder + 20 decoder blocks. Every block attends over a sliding window of 128 raw K rows; blocks 2.. add compressed rows of a
source block (``kv_source_layer_ids`` 2 / 8 / 14 / 20: one shared K = V row of 512 values per ``ratio`` tokens), of which an indexer keeps 512 a query
(``index_source_layer_ids``; the blocks between reuse its answer; from block 20 on the indexers see the candidate blocks of block 20 only). The
residual stream is four copies (hyper-connections); a block's attention reads with the mix the block before it left. N-gram rows (Engram) enter
before blocks 1 and 14.

Fremdprojekte: deepseek-ai/DeepSeek-V4.1-Flash-1214 ``inference/model.py``, ``engram.py``, ``kernel.py`` (MIT) -- the definition, followed value by
value (quantised K rows, index keys and attention outputs; the inputs of the linears stay unquantised, the weights are EXL3 here); ExLlamaV3 (MIT) --
the kernels of the packed linears.

The routed experts are not in this file: ``experts(layer, x, ids, weights)`` returns their weighted sum (Form B's tiers, or a test's reference).

AN IMAGE is a run of tokens whose numbers lie outside the vocabulary (the runtime writes a number made of the image's content there, so that its prefix tree tells two images apart); their rows come from the image's
encoder (``deepseek_v41_vision``) in ``embeds``. The model treats such a token like one of the text but for two things (:meth:`V41Text.pictured`): a router adds a bias of its own (``ffn.gate.bias_vl``), and it is part of
no n-gram -- a gram's look-back ends in front of it, and it gets no Engram row itself.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from flliper.srt import projection as _projection
from flliper.srt.formhp_denseclock import dense_mark
from flliper.srt.models import deepseek_v41_index as index
from flliper.srt.models import deepseek_v41_short
from flliper.srt.models.deepseek_v41_over import send

logger = logging.getLogger(__name__)

ARCHITECTURE = "DeepseekV41ForCausalLM"
#: a token of an image among the mapped tokens of the n-grams (``engram.py`` DEAD), and which of a range's tokens are an image's (bool, a row a token) in what its blocks share; nothing there = none is
DEAD, IMAGE = -1, "image"
#: queries of one attention / index step: bounds the gathered rows (640 x 512 values a query)
QUERY_ROWS = 128
#: tokens from which a piece's Engram rows are read in bulk, and rows of one call to the reader
BULK_TOKENS, BULK_ROWS = 16, 8192
#: ``FLLIPER_DS41_ENGRAM_AHEAD`` = 0: a prompt piece's Engram rows are read when the piece begins, as before; else the next piece's are read while this one runs (:class:`Ahead`)
AHEAD = os.environ.get("FLLIPER_DS41_ENGRAM_AHEAD", "1").strip() != "0"
#: tokens of a prompt piece the hyper-connections work on at once
PIECE_ROWS = 512
#: tokens from which the streams of a prompt piece stand in fp16 on their way through the lower blocks, where the card has the launches (:meth:`V41Text.halved`)
HALF_ROWS = 64
#: rows every block computes of a prompt piece, read or not: every card expects a window of every block, one of a prompt pass's kind
MIN_ROWS = 64
#: ``FLLIPER_DS41_PROMPT_SKIP`` = 0: a prompt piece computes its last :data:`MIN_ROWS` tokens in the upper blocks, too, when a later piece holds every token that counts there
SKIP = os.environ.get("FLLIPER_DS41_PROMPT_SKIP", "1").strip() != "0"
#: tokens of one launch of a prompt's attention (:func:`deepseek_v41_kernels.attend`; their queries stand meanwhile, 64 KiB a token)
ATTEND_ROWS = 1024
#: fp32 scores (heads x queries x compressed rows) that stand at once while the rows of a piece are picked
SCORE_BYTES = 256 << 20


@dataclass(frozen=True)
class V41Config:
    hidden: int
    inter: int
    layers: int
    heads: int
    head_dim: int
    rope_dim: int
    groups: int
    window: int
    ratios: Tuple[int, ...]
    kv_sources: Tuple[int, ...]
    index_sources: Tuple[int, ...]
    index_heads: int
    index_dim: int
    index_topk: int
    candidate_layer: int
    candidate_blocks: int
    candidate_size: int
    rope_theta: float
    compress_theta: float
    yarn: Dict[str, float]
    experts: int
    top_k: int
    route_scale: float
    limit: float
    eps: float
    hc: int
    hc_iters: int
    hc_eps: float
    engram_layers: Tuple[int, ...]
    engram: Dict[str, Any]
    vocab: int
    max_positions: int

    @classmethod
    def from_dir(cls, path: str) -> "V41Config":
        with open(os.path.join(path, "config.json")) as f:
            c = json.load(f)
        if c.get("architectures") != [ARCHITECTURE]:
            raise ValueError(f"{path}: architectures {c.get('architectures')}, expected [{ARCHITECTURE!r}]")
        t = c["text_config"]
        n = int(t["num_hidden_layers"])
        if t.get("scoring_func") != "sqrtsoftplus" or not t.get("norm_topk_prob") or int(t.get("n_shared_experts", 0)) != 1 or int(t["num_key_value_heads"]) != 1:
            raise ValueError(f"{path}: a router / attention variant this model does not compute")
        return cls(hidden=int(t["hidden_size"]), inter=int(t["moe_intermediate_size"]), layers=n, heads=int(t["num_attention_heads"]), head_dim=int(t["head_dim"]),
                   rope_dim=int(t["qk_rope_head_dim"]), groups=int(t["o_groups"]), window=int(t["sliding_window"]), ratios=tuple(int(r) for r in t["compress_ratios"][:n]),
                   kv_sources=tuple(t["kv_source_layer_ids"]), index_sources=tuple(t["index_source_layer_ids"]), index_heads=int(t["index_n_heads"]),
                   index_dim=int(t["index_head_dim"]), index_topk=int(t["index_topk"]), candidate_layer=int(t["candidate_source_layer_id"]),
                   candidate_blocks=int(t["candidate_topk_blocks"]), candidate_size=int(t["candidate_block_size"]), rope_theta=float(t["rope_theta"]),
                   compress_theta=float(t["compress_rope_theta"]), yarn=dict(t["rope_scaling"]), experts=int(t["n_routed_experts"]), top_k=int(t["num_experts_per_tok"]),
                   route_scale=float(t["routed_scaling_factor"]), limit=float(t["swiglu_limit"]), eps=float(t["rms_norm_eps"]), hc=int(t["hc_mult"]),
                   hc_iters=int(t["hc_sinkhorn_iters"]), hc_eps=float(t["hc_eps"]), engram_layers=tuple(t["engram_layer_ids"]),
                   engram={k: v for k, v in t.items() if k.startswith("engram_")}, vocab=int(t["vocab_size"]), max_positions=int(t["max_position_embeddings"]))

    def source_of(self, layer: int) -> int:
        """The block whose compressed rows ``layer`` reads (-1 = window only)."""
        return max((s for s in self.kv_sources if s <= layer), default=-1) if self.ratios[layer] else -1

    def index_of(self, layer: int) -> int:
        return max((s for s in self.index_sources if s <= layer), default=-1) if self.ratios[layer] else -1


# ---- the model's own number formats --------------------------------------------------------------------------------------------------------------
def _pow2_up(a: torch.Tensor) -> torch.Tensor:
    m, e = torch.frexp(a)                                       # a = m 2^e, m in [0.5, 1): a power of two stays itself
    return torch.ldexp(torch.ones_like(a), torch.where(m == 0.5, e - 1, e))


def quant_e4m3(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """``act_quant(..., inplace=True)``: fp8 e4m3 with one power-of-two scale per ``block`` values, back in fp32."""
    y = x.float().unflatten(-1, (-1, block))
    s = _pow2_up(y.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)
    return ((y / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).flatten(-2)


def _to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Nearest of 0, .5, 1, 1.5, 2, 3, 4, 6 with the sign (ties to the even mantissa); ``x`` in [-6, 6]."""
    a = x.abs()
    step = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0))
    return torch.copysign(torch.round(a / step) * step, x)       # round() goes to even; the grid changes its step at 2 and 4, both on it


def _e2m1_parts(x: torch.Tensor, block: int, e4m3_scale: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    y = x.float().unflatten(-1, (-1, block))
    m = y.abs().amax(-1, keepdim=True)
    s = (m.clamp_min(6 * 2.0 ** -9) / 6.0).to(torch.float8_e4m3fn).float() if e4m3_scale else _pow2_up(m.clamp_min(6 * 2.0 ** -126) / 6.0)
    return _to_e2m1((y / s).clamp(-6.0, 6.0)), s


def quant_e2m1(x: torch.Tensor, block: int, e4m3_scale: bool) -> torch.Tensor:
    """``fp4_act_quant(..., inplace=True)``: fp4 e2m1; the scale is a power of two (index keys / queries, block 32) or an e4m3 value (K rows, block 16)."""
    q, s = _e2m1_parts(x, block, e4m3_scale)
    return (q * s).flatten(-2)


#: what a token's compressed row takes in the tables: 512 values of 4 bits and an e4m3 scale per 16 of them (as fp16 it took 1 024 B); a key value is a power
#: of two times 1, 1.5 or 3 and stands in fp8 e5m2 as it is
ROW_BLOCK = 16
KEY_DTYPE = torch.float8_e5m2
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def row_bytes(width: int) -> int:
    return int(width) // 2 + int(width) // ROW_BLOCK


def pack_rows(x: torch.Tensor) -> torch.Tensor:
    """uint8 [n, :func:`row_bytes`] of ``quant_e2m1(x, 16, True)``, nothing lost."""
    q, s = _e2m1_parts(x, ROW_BLOCK, True)
    a = (q.abs() * 2).to(torch.uint8)                             # 0 1 2 3 | 4 6 | 8 12 -> 0 .. 7
    code = (torch.where(a < 4, a, torch.where(a < 8, 4 + (a - 4) // 2, 6 + (a - 8) // 4)) | ((q < 0).to(torch.uint8) << 3)).flatten(-2)
    return torch.cat([code[..., 0::2] | (code[..., 1::2] << 4), s.squeeze(-1).to(torch.float8_e4m3fn).view(torch.uint8)], -1)


def unpack_rows(t: torch.Tensor) -> torch.Tensor:
    """fp32 [..., width] of packed rows."""
    n = int(t.shape[-1]) * ROW_BLOCK // (ROW_BLOCK // 2 + 1) // 2                                     # bytes of codes
    lut = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=t.device) if not t.is_cuda else _lut(t.device)
    c, s = t[..., :n], t[..., n:].contiguous().view(torch.float8_e4m3fn).float()
    v = lut.index_select(0, torch.stack([c & 15, c >> 4], -1).flatten().int())
    return (v.view(*t.shape[:-1], -1, ROW_BLOCK) * s[..., None]).flatten(-2)


_LUT: Dict[Any, torch.Tensor] = {}


def _lut(device: Any) -> torch.Tensor:
    """Kept a card: a recorded round reads its address."""
    if device not in _LUT:
        _LUT[device] = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=device)
    return _LUT[device]


def rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * weight


class Rope:
    """cos / sin of the last ``rope_dim`` values at given positions; ``compressed`` = the YaRN table of the blocks with compressed rows."""

    def __init__(self, cfg: V41Config, compressed: bool, device: Any):
        d = cfg.rope_dim
        base = cfg.compress_theta if compressed else cfg.rope_theta
        f = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        if compressed:
            y = cfg.yarn
            at = lambda turns: d * math.log(y["original_max_position_embeddings"] / (turns * 2 * math.pi)) / (2 * math.log(base))   # noqa: E731
            lo, hi = max(math.floor(at(y["beta_fast"])), 0), min(math.ceil(at(y["beta_slow"])), d - 1)
            keep = 1 - ((torch.arange(d // 2, dtype=torch.float32) - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
            f = f / y["factor"] * (1 - keep) + f * keep
        self.freq, self.dim = f.to(device), d

    def at(self, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = pos.to(torch.float32)[:, None] * self.freq
        return a.cos(), a.sin()

    def turn(self, x: torch.Tensor, cs: Tuple[torch.Tensor, torch.Tensor], back: bool = False) -> torch.Tensor:
        """``x`` [rows, (heads,) d] fp32, the last ``dim`` values turned as neighbouring (real, imaginary) pairs."""
        c, s = cs
        if x.dim() == 3:
            c, s = c[:, None], s[:, None]
        s = -s if back else s
        t = x[..., -self.dim:].unflatten(-1, (-1, 2))
        r, i = t[..., 0], t[..., 1]
        return torch.cat([x[..., : -self.dim], torch.stack([r * c - i * s, r * s + i * c], -1).flatten(-2)], -1)


# ---- the running state of one conversation -------------------------------------------------------------------------------------------------------
@dataclass
class V41State:
    pos: int = 0
    #: per block: the last (up to) window - 1 raw K rows, oldest first
    window: List[Optional[torch.Tensor]] = field(default_factory=list)
    #: per source block: compressed K = V rows, index keys (grown by doubling), and the tokens of an open group (value, score)
    rows: Dict[int, torch.Tensor] = field(default_factory=dict)
    keys: Dict[int, torch.Tensor] = field(default_factory=dict)
    open: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = field(default_factory=dict)
    ngram: Optional[torch.Tensor] = None
    talk: int = 0                                                # which conversation's part of the rounds' buffers it stands in (deepseek_v41_step.Fixed)
    gone: bool = False                                           # nobody goes on from it any more: its request is over
    ahead = None                                                 # (no field: the Engram rows read for the piece behind this one, :class:`Ahead`; they go with it, or with the request)
    #: what the drafter reads of the last (up to) window tokens (:attr:`V41Text.taps`), one tensor a tapped block
    tapped: Dict[int, torch.Tensor] = field(default_factory=dict)
    #: where the windows [blocks, rows, width] and the open groups (source block -> (values, scores)) stand between two pieces of a prompt (deepseek_v41_step.Fixed); None = in tensors of their own
    place: Optional[Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]] = None

    @classmethod
    def new(cls, cfg: V41Config) -> "V41State":
        return cls(window=[None] * cfg.layers, open={s: None for s in cfg.kv_sources})

    def keep(self, also: Sequence[torch.Tensor] = ()) -> List[torch.Tensor]:
        """What a prompt piece left here (some 10 MiB) goes out of the piece's memory pool, which goes back behind it: to its standing place, so that nothing is allocated for it beside the pool, or into tensors
        of its own. -> ``also``, whatever else outlives the piece, in tensors of its own.

        All that asks for memory comes first, the standing places are written over last: they hold the state in front of the piece until then, and who goes back to it (a piece that fails) has nothing but its views of
        them. An allocation that is refused changes nothing here."""
        windows, groups = self.place or (None, None)
        also, tapped, later = [t.clone() for t in also], {l: t.clone() for l, t in self.tapped.items()}, []

        def to(place: Optional[torch.Tensor], t: torch.Tensor) -> torch.Tensor:
            if place is None:
                return t.clone()
            later.append((place[: int(t.shape[0])], t))
            return later[-1][0]

        window = [None if w is None else to(None if windows is None else windows[l], w) for l, w in enumerate(self.window)]
        open_ = {s: None if o is None else tuple(to(p, t) for p, t in zip(groups[s] if groups else (None, None), o)) for s, o in self.open.items()}
        for place, t in later:
            place.copy_(t)
        self.window, self.open, self.tapped = window, open_, tapped
        return also

    def put(self, table: Dict[int, torch.Tensor], src: int, at: int, new: torch.Tensor) -> None:
        have = table.get(src)
        need = at + int(new.shape[0])
        if have is None or int(have.shape[0]) < need:
            n = max(1024, 0 if have is None else int(have.shape[0]))
            while n < need:
                n *= 2
            grown = torch.zeros((n, int(new.shape[1])), dtype=new.dtype, device=new.device)
            if have is not None:
                grown[:at] = have[:at]
            table[src] = have = grown
        have[at:need] = new


# ---- the blocks ------------------------------------------------------------------------------------------------------------------------------------
#: ``FLLIPER_DS41_FUSED`` = 0: a round's small arithmetic as torch wrote it
FUSED = os.environ.get("FLLIPER_DS41_FUSED", "1").strip() != "0"
#: ``FLLIPER_DS41_PROMPT_ATTEND`` = 0: a prompt's attention through a round's launches, :data:`QUERY_ROWS` tokens at a time; ``FLLIPER_DS41_PROMPT_HC`` = 0: its hyper-connections as torch wrote them
ATTEND = os.environ.get("FLLIPER_DS41_PROMPT_ATTEND", "1").strip() != "0"
HYPER = os.environ.get("FLLIPER_DS41_PROMPT_HC", "1").strip() != "0"


def _on_card(x: torch.Tensor) -> bool:
    from flliper.srt.models.deepseek_v41_kernels import on

    return on(x)


#: rows up to which they are a round's (:func:`small`); more inside :func:`few_rows` alone
FEW_ROWS = [16]


@contextlib.contextmanager
def few_rows(n: int):
    """``n`` rows are few while this is open: the drafter's, for four conversations at once. (The kernels take any number of them; whether a prompt's piece of so many is better off with them is another question.)"""
    was, FEW_ROWS[0] = FEW_ROWS[0], max(FEW_ROWS[0], int(n))
    try:
        yield
    finally:
        FEW_ROWS[0] = was


def small(x: torch.Tensor) -> bool:
    """A decode round's rows on a card: the block's small arithmetic runs as fused kernels (deepseek_v41_kernels), a prompt's pieces as torch wrote it."""
    if not 0 < int(x.shape[0]) <= FEW_ROWS[0] or not FUSED:
        return False
    from flliper.srt.models.deepseek_v41_kernels import on

    return on(x)


class V41Text:
    """``lin(name, x)`` = the packed linear ``name`` (``layers.3.attn.wq_a``) of fp32 rows, ``get(name)`` = a plain tensor in fp32 on the model's device."""

    def __init__(self, cfg: V41Config, lin: Callable[[str, torch.Tensor], torch.Tensor], get: Callable[[str], torch.Tensor],
                 experts: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor], device: Any, engram: Any = None):
        self.cfg, self.lin, self.get, self.experts, self.device, self.engram = cfg, lin, get, experts, torch.device(device), engram
        self.rope = {False: Rope(cfg, False, self.device), True: Rope(cfg, True, self.device)}
        self.tap: Optional[Callable[[str, int, torch.Tensor], None]] = None
        #: a plain tensor as the checkpoint has it
        self.raw: Callable[[str], torch.Tensor] = get
        #: blocks before which the mean of the streams is kept for the drafter (deepseek_v41_dspark). What a prompt keeps computing there is what the block
        #: itself needs: its last ``window`` tokens
        self.taps: Tuple[int, ...] = ()
        #: rows a conversation keeps of every block in front of its window: so many tokens in front of the end of a prompt it can be taken up as well (deepseek_v41_keep)
        self.back = 0
        #: ``wave(T)`` = how a prompt piece of T tokens runs as ranges (``bounds``, ``run``: formhp_pf_overlap.Wavefront), None = as one
        self.wave: Optional[Callable[[int], Any]] = None
        #: ds41-1229: ``begin(rows, shared)`` starts a block's shared expert in front of its router; what it returns goes to :meth:`mixture` in ``shared``'s place. None, or None back = ``mixture`` runs it
        self.begin: Optional[Callable[[torch.Tensor, Callable[[], torch.Tensor]], Any]] = None
        #: width -> a piece of so many rows takes the rounds' kernels for its small arithmetic (deepseek_v41_short.settle)
        self.short: Dict[int, bool] = {}
        #: FORMHP-PROJECTION: the batch whose requests' strengths :meth:`projected` applies; None = a pass outside the server, the model as it is
        self.batch: Any = None

    # -- hyper-connections
    def mixes(self, h: torch.Tensor, name: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c, n = self.cfg, self.cfg.hc
        if small(h):
            from flliper.srt.models import deepseek_v41_kernels as K

            return K.mixes(h.flatten(1), self.get(name + "_fn"), self.get(name + "_scale"), self.get(name + "_base"), n, c.hc_iters, c.eps, c.hc_eps)
        fn, m = self.get(name + "_fn").T, []
        for part in h.split(PIECE_ROWS):                              # (squares of the four streams: 80 KiB a token)
            y = part.float().flatten(1)
            m.append((y @ fn) * torch.rsqrt(y.square().mean(-1, keepdim=True) + c.eps))
        m = m[0] if len(m) == 1 else torch.cat(m)
        s, b = self.get(name + "_scale"), self.get(name + "_base")
        if m.is_cuda and int(m.shape[0]):
            from flliper.srt.models.deepseek_v41_kernels import hc_mix

            return hc_mix(m, s, b, n, c.hc_iters, c.hc_eps)
        return self.balance(m, s, b)

    def balance(self, m: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The torch form of ``deepseek_v41_kernels.hc_mix``."""
        c, n = self.cfg, self.cfg.hc
        pre = torch.sigmoid(m[:, :n] * s[0] + b[:n]) + c.hc_eps
        post = 2.0 * torch.sigmoid(m[:, n: 2 * n] * s[1] + b[n: 2 * n])
        a = (m[:, 2 * n:] * s[2] + b[2 * n:]).unflatten(-1, (n, n)).softmax(-1) + c.hc_eps
        a = a / (a.sum(-2, keepdim=True) + c.hc_eps)
        for _ in range(c.hc_iters - 1):
            a = a / (a.sum(-1, keepdim=True) + c.hc_eps)
            a = a / (a.sum(-2, keepdim=True) + c.hc_eps)
        return pre, post, a

    @staticmethod
    def collapse(h: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        if int(h.shape[0]) <= PIECE_ROWS:
            return (pre[..., None] * h.float()).sum(1)
        return torch.cat([(p[..., None] * x.float()).sum(1) for p, x in zip(pre.split(PIECE_ROWS), h.split(PIECE_ROWS))])

    @staticmethod
    def spread(x: torch.Tensor, h: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """``h`` is written over when it is wider than one piece: a prompt's four streams stand once, not three times."""
        one = lambda x, h, post, comb: (post[..., None] * x[:, None] + torch.einsum("tij,tid->tjd", comb, h.float())).to(h.dtype)   # noqa: E731
        if int(h.shape[0]) <= PIECE_ROWS:
            return one(x, h, post, comb)
        for a in range(0, int(h.shape[0]), PIECE_ROWS):
            e = a + PIECE_ROWS
            h[a:e] = one(x[a:e], h[a:e], post[a:e], comb[a:e])
        return h

    # -- attention
    def _compress(self, l: int, x: torch.Tensor, st: V41State) -> Tuple[Optional[torch.Tensor], int]:
        """(the new groups' rows before RoPE, the first new group's number); an unfinished group waits in the state."""
        r, p = self.cfg.ratios[l], f"layers.{l}.attn.compressor."
        first = st.pos // r
        v = x @ self.get(p + "wkv.weight").T
        if r > 1:
            g = x @ self.get(p + "wgate.weight").T
            if st.open[l] is not None:
                v, g = torch.cat([st.open[l][0], v]), torch.cat([st.open[l][1], g])
            n = int(v.shape[0]) // r
            st.open[l] = (v[n * r:].clone(), g[n * r:].clone()) if int(v.shape[0]) % r else None
            if not n:
                return None, first
            v = (v[: n * r].unflatten(0, (n, r)) * g[: n * r].unflatten(0, (n, r)).softmax(1)).sum(1)
        return rms(v, self.get(p + "norm.weight"), self.cfg.eps), first

    def _select(self, l: int, x: torch.Tensor, qr: torch.Tensor, pos: torch.Tensor, cs, keys: torch.Tensor, shared: Dict[str, Any]) -> torch.Tensor:
        """int64 [T, k]: the compressed rows of every query (-1 = none), k = min(index_topk, rows there are)."""
        c, p = self.cfg, f"layers.{l}.attn.indexer."
        n, r = int(keys.shape[0]), c.ratios[l]
        q = quant_e2m1(self.rope[True].turn(self.lin(p + "wq_b", qr).float().unflatten(-1, (c.index_heads, c.index_dim)), cs), 32, False)
        w = (x @ self.get(p + "weights_proj.weight").T) * (c.index_dim ** -0.5 * c.index_heads ** -0.5)
        seen = (pos + 1) // r                                                     # a group is visible once its last token has passed
        if (index.on() and index.serves(c)) if l <= c.candidate_layer else "cand" not in shared:      # (the block that names candidates says how the piece is searched)
            return self._search(l, q, w, keys, seen, shared)
        k, B, out, cand = min(c.index_topk, n), c.candidate_size, [], []
        at, kt = torch.arange(n, device=x.device), keys.float().T
        rows = max(1, min(QUERY_ROWS, SCORE_BYTES // (4 * c.index_heads * n)))
        for a in range(0, int(x.shape[0]), rows):
            e = a + rows
            ln = seen[a:e, None]
            s = torch.einsum("sht,sh->st", (q[a:e] @ kt).relu_(), w[a:e]).masked_fill_(at[None] >= ln, -torch.inf)
            if l == c.candidate_layer:
                b = F.pad(s, (0, -n % B), value=-torch.inf).unflatten(-1, (-1, B)).amax(-1)
                b.masked_fill_(torch.arange(int(b.shape[1]), device=x.device)[None] == (ln - 1) // B, torch.inf)
                t = b.topk(min(c.candidate_blocks, int(b.shape[1])), -1)
                cand.append(torch.zeros_like(b, dtype=torch.bool).scatter_(-1, t.indices, t.values > -torch.inf))
            elif l > c.candidate_layer:
                s.masked_fill_(~shared["cand"][a:e].repeat_interleave(B, -1)[:, :n], -torch.inf)
            t = s.topk(k, -1, sorted=False).indices.sort(-1).values
            # the reference drops a pick only when the query cannot see it: a visible row outside the candidates may fill a place that stayed free
            out.append(torch.where(t < ln, t, -1))
        if cand:
            shared["cand"] = torch.cat(cand)
        return torch.cat(out)

    def _search(self, l: int, q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, seen: torch.Tensor, shared: Dict[str, Any]) -> torch.Tensor:
        """:meth:`_select` through ``deepseek_v41_index``: ``q`` [T, heads, dim], ``w`` [T, heads]; the candidates stand in ``shared["blocks"]``."""
        c, n, fused = self.cfg, int(keys.shape[0]), FUSED and _on_card(q)
        named = shared.get("blocks") if l > c.candidate_layer else None
        wide = index.width(c, n, named is not None)
        # The search's memory is no post of its own: it is in what a prompt's pass is booked at, which is measured as a whole (formhp_construct.DS41_PASSES_SEEN, the pass's pool). So the rows packed for the FP4
        # tensor cores (80 bytes each, 40 MiB at a million tokens) come out of the scores' half of SCORE_BYTES: together they take what the scores took alone.
        packed = index.packed(c, keys, int(q.shape[0]), named is not None, fused)
        room = SCORE_BYTES // 2 - (0 if packed is None else int(packed.numel()))
        rows = max(1, room // (4 * wide) if fused else min(QUERY_ROWS, SCORE_BYTES // (4 * c.index_heads * wide)))
        if fused:                                                    # (whole tiles; and an odd first token would be a pointer off its 16 bytes: another kernel, compiled in the middle of a prompt)
            rows = max(2, rows // index.TILE[0] * index.TILE[0] or rows // 8 * 8 or rows // 2 * 2)
        out, blocks = [], []
        for a in range(0, int(q.shape[0]), rows):
            e = a + rows
            t, b = index.pick(c, l, q[a:e], w[a:e], keys, seen[a:e], None if named is None else named[a:e], fused, packed)
            t = t.sort(-1).values
            out.append(torch.where(t < seen[a:e, None], t, -1))
            if b is not None:
                blocks.append(b)
        if blocks:
            shared["blocks"] = torch.cat(blocks)
        return torch.cat(out)

    def _store(self, l: int, x: torch.Tensor, st: V41State) -> None:
        """The compressed rows and index keys of the groups that end in ``x`` (the tokens from ``st.pos`` on) into the tables."""
        lat, first = self._compress(l, x, st)
        if lat is not None:
            n, rope, i = int(lat.shape[0]), self.rope[True], f"layers.{l}.attn.indexer."
            gcs = rope.at((first + torch.arange(n, device=x.device)) * self.cfg.ratios[l])          # a group stands at its first token
            st.put(st.keys, l, first, quant_e2m1(rope.turn(rms(lat @ self.get(i + "wk.weight").T, self.get(i + "k_norm.weight"), self.cfg.eps), gcs), 32, False).to(KEY_DTYPE))
            st.put(st.rows, l, first, pack_rows(rope.turn(lat, gcs)))

    def attention(self, l: int, x: torch.Tensor, st: V41State, shared: Dict[str, Any]) -> torch.Tensor:
        c, p, T = self.cfg, f"layers.{l}.attn.", int(x.shape[0])
        r, H, D = c.ratios[l], c.heads, c.head_dim
        rope, quick = self.rope[bool(r)], self.briefly(x)
        kept, which = self._turns, (bool(r), st.pos, T, x.device)
        pos, cs = (None, None) if kept is None else kept.get(which, (None, None))
        if pos is None:
            pos = torch.arange(st.pos, st.pos + T, device=x.device)
            cs = rope.at(pos)
            if kept is not None:
                kept[which] = pos, cs
        x16 = x.to(torch.float16) if quick else x                                  # (once for both products)
        qr = self.narrow(l, self.lin(p + "wq_a", x16), quick)
        new = self.turned(l, self.lin(p + "wkv", x16), cs, quick)
        old = st.window[l]
        kv = new if old is None else torch.cat([old, new])
        m = int(kv.shape[0]) - T                                                   # raw rows before this piece
        st.window[l] = kv[-(c.window - 1 + self.back):].clone()
        pick = None
        if r:
            src = c.source_of(l)
            if l == src:
                self._store(l, x, st)
            n = (st.pos + T) // r
            if n:
                if l in c.index_sources:
                    shared["pick"] = self._select(l, x, qr, pos, cs, st.keys[src][:n], shared)
                pick = shared["pick"]
        if T > 16 and FUSED and _on_card(x):
            return self._attended(l, qr, kv, m, cs, pick, None if pick is None else (pos + 1) // r, None if pick is None else st.rows[src])
        take = torch.arange(T, device=x.device)[:, None] + m + torch.arange(1 - c.window, 1, device=x.device)[None]
        take = torch.where(take >= 0, take, -1)                                    # [T, 128] rows of kv
        sink, out = self.get(p + "attn_sink")[None, :, None], []
        for a in range(0, T, QUERY_ROWS):                                          # (a token's heads are 128 KiB: they stand for one piece only)
            t, at = take[a: a + QUERY_ROWS], tuple(v[a: a + QUERY_ROWS] for v in cs)
            q = rope.turn(self.lin(p + "wq_b", qr[a: a + QUERY_ROWS]).float().unflatten(-1, (H, D)), at)
            rows = kv[t.clamp_min(0)]                                              # [t, k, D]
            if pick is not None:                                                   # only the picked rows are widened: a million of them would be 2 GiB
                far = pick[a: a + QUERY_ROWS]
                near = far.clamp_min(0).flatten()
                rows = torch.cat([rows, unpack_rows(st.rows[src].index_select(0, near)).unflatten(0, far.shape)], 1)
                t = torch.cat([t, far], 1)
            s = (q @ rows.transpose(1, 2)) * D ** -0.5                             # [t, H, k]
            s = torch.cat([s.masked_fill(t[:, None] < 0, -torch.inf), sink.expand(int(t.shape[0]), H, 1)], -1).softmax(-1)[..., :-1]
            o = quant_e4m3(rope.turn(s @ rows, at, back=True).reshape(int(t.shape[0]), c.groups, -1))
            out.append(torch.cat([self.lin(f"{p}wo_a.slice.{g}", o[:, g]).float() for g in range(c.groups)], -1))
        return self.lin(p + "wo_b", torch.cat(out)).float()

    def _attended(self, l: int, qr: torch.Tensor, kv: torch.Tensor, before: int, cs, pick: Optional[torch.Tensor], seen: Optional[torch.Tensor], table: Optional[torch.Tensor]) -> torch.Tensor:
        """A prompt piece's attention through the round's fused kernels (deepseek_v41_step.attended), :data:`QUERY_ROWS` tokens at a time: they share the raw rows from the first one's
        window to the last one, a ring as long as it is; the two wide products' weights stand unpacked for the whole block."""
        from flliper.srt.models import deepseek_v41_kernels as K
        from flliper.srt.models.deepseek_v41_step import attended

        c, T, p = self.cfg, int(qr.shape[0]), f"layers.{l}.attn."
        names, half, out = tuple(f"{p}wo_a.slice.{g}" for g in range(c.groups)), qr.to(torch.float16), []
        wide = self.unpacked(p + "wq_b", names, T)
        if ATTEND and (pick is None or int(table.shape[1]) % 4 == 0):              # (one launch, the queries' turn and the sums' rounding in it)
            near, sink = kv.to(torch.float16), self.get(p + "attn_sink")
            for a in range(0, T, ATTEND_ROWS):
                e = min(T, a + ATTEND_ROWS)
                q = self.product(half[a:e], wide[0]) if wide is not None else self.lin(p + "wq_b", half[a:e])
                o = K.attend(q.reshape(-1, c.heads, c.head_dim), tuple(v[a:e] for v in cs), c.rope_dim, near, before + a, sink, c.head_dim ** -0.5, c.window, c.groups,
                             *((table, pick[a:e], seen[a:e]) if pick is not None else ()), block=ROW_BLOCK)
                out.append(self.product(o, wide[1]) if wide is not None else torch.stack([self.lin(n, y).to(torch.float16) for n, y in zip(names, o)]))
                q = o = None                                                       # (64 MiB each: gone before the next ones come)
            return self.lin(p + "wo_b", torch.cat(out, 1).transpose(0, 1).reshape(T, -1)).float()
        for a in range(0, T, QUERY_ROWS):
            e = min(T, a + QUERY_ROWS)
            lo = max(0, before + a - c.window + 1)
            at = torch.arange(before + a - lo, before + e - lo, device=qr.device)
            t = tuple(v[a:e] for v in cs)
            q = self.product(half[a:e], wide[0]) if wide is not None else self.lin(p + "wq_b", half[a:e])
            q = K.rows(q.reshape(-1, c.head_dim), turn=t, rope_dim=c.rope_dim, per=c.heads).view(-1, c.heads, c.head_dim)
            far = own = None
            if pick is not None:
                far = pick[a:e]
                own, far = K.take(table, far, ROW_BLOCK), torch.where(far < 0, 1 << 40, far)
            o = attended(self, p, q, kv[lo: before + e], at, own, far, None if seen is None else seen[a:e], None, t, fused=True)
            out.append(self.product(o, wide[1]) if wide is not None else torch.stack([self.lin(n, y).to(torch.float16) for n, y in zip(names, o)]))
        return self.lin(p + "wo_b", torch.cat(out, 1).transpose(0, 1).reshape(T, -1)).float()

    def product(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Rows times a matrix that :meth:`unpacked` gave, [T, k] x [k, n] or a group each, [G, T, k] x [G, k, n]; fp16."""
        return x @ w

    def unpacked(self, wide: str, groups: Tuple[str, ...], rows: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """(the matrix ``wide`` [k, n], the matrices ``groups`` [G, k, n]) in fp16 for a piece of ``rows`` rows, good until the next packed product of many rows; None = not kept apart here."""
        return None

    # -- experts
    def pictured(self, ids: torch.Tensor) -> Optional[torch.Tensor]:
        """bool [T] on the model's card: which of the tokens ``ids`` (on the host) are an image's; None = none of them."""
        got = ids >= self.cfg.vocab
        return got.to(self.device) if bool(got.any()) else None

    def bias(self, l: int, image: Optional[torch.Tensor]) -> torch.Tensor:
        """What a router adds to its scores before it picks, [E], or a row a token [T, E] where ``image`` (:meth:`pictured`) names some."""
        p = f"layers.{l}.ffn.gate."
        return self.get(p + "bias") if image is None else torch.where(image[:, None], self.get(p + "bias_vl"), self.get(p + "bias"))

    # -- a block's small arithmetic; ``quick`` = through the rounds' kernels, one launch each (deepseek_v41_short), else as torch wrote it
    def briefly(self, x: torch.Tensor) -> bool:
        """Do the rows ``x`` of a prompt's piece take the kernels?"""
        return bool(self.short) and int(x.shape[0]) > 16 and FUSED and _on_card(x) and deepseek_v41_short.on() and deepseek_v41_short.quick(self.short, int(x.shape[0]))

    def normed(self, name: str, x: torch.Tensor, quick: bool) -> torch.Tensor:
        """fp32 [T, hidden]: what a sublayer reads of the streams' sum ``x``."""
        if quick:
            from flliper.srt.models import deepseek_v41_kernels as K

            return K.read_rms(x[:, None], x, self.get(name), self.cfg.eps)[0]
        return rms(x, self.get(name), self.cfg.eps)

    def narrow(self, l: int, a: torch.Tensor, quick: bool) -> torch.Tensor:
        """The normed narrow rows the queries come from, of the product ``wq_a``."""
        norm = self.get(f"layers.{l}.attn.q_norm.weight")
        if quick:
            from flliper.srt.models import deepseek_v41_kernels as K

            return K.rms16(a, norm, self.cfg.eps)
        return rms(a, norm, self.cfg.eps)

    def turned(self, l: int, kv: torch.Tensor, cs: Tuple[torch.Tensor, torch.Tensor], quick: bool) -> torch.Tensor:
        """The window's rows, of the product ``wkv``."""
        c, norm = self.cfg, self.get(f"layers.{l}.attn.kv_norm.weight")
        if quick:
            from flliper.srt.models import deepseek_v41_kernels as K

            return K.rows(kv, norm, c.eps, cs, c.rope_dim, quant=True)
        return quant_e4m3(self.rope[bool(c.ratios[l])].turn(rms(kv, norm, c.eps), cs))

    def picked(self, l: int, x: torch.Tensor, image: Optional[torch.Tensor], quick: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """The experts of rows ``x`` and their weights. (An image's tokens have a bias of their own, and the kernel reads one row of it for all.)"""
        if not quick or image is not None:
            return self.route(l, x, image)
        from flliper.srt.models import deepseek_v41_kernels as K

        return K.route(x.float() @ self.get(f"layers.{l}.ffn.gate.weight").T, self.bias(l, None), self.cfg.top_k, self.cfg.route_scale)

    def opened(self, g: torch.Tensor, u: torch.Tensor, quick: bool) -> torch.Tensor:
        """A gated unit's inner rows, by its two products."""
        lim = self.cfg.limit
        if quick:
            from flliper.srt.models import deepseek_v41_kernels as K

            return K.gated(g, u, lim)
        return F.silu(g.clamp_max(lim)) * u.clamp(-lim, lim)

    def route(self, l: int, x: torch.Tensor, image: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        c, p = self.cfg, f"layers.{l}.ffn.gate."
        s = F.softplus(x.float() @ self.get(p + "weight").T).sqrt()
        ids = (s + self.bias(l, image)).topk(c.top_k, -1).indices
        w = s.gather(1, ids)
        return ids, w / (w.sum(-1, keepdim=True) + 1e-20) * c.route_scale

    def ffn(self, l: int, x: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.tap:
            return self._ffn_tapped(l, x, image)
        ids, w = self.picked(l, x, image, self.briefly(x))
        dense_mark("route")
        return self.experts(l, x, ids, w).float() + self.gated(f"layers.{l}.ffn.shared_experts.", x)

    def _ffn_tapped(self, l: int, x: torch.Tensor, image: Optional[torch.Tensor]) -> torch.Tensor:
        """:meth:`ffn` with somebody listening (deepseek_v41_trace), who may also have other rows read in the place of these."""
        other = self.tap("read", l, x)
        x = x if other is None else other
        ids, w = self.route(l, x, image)
        dense_mark("route")
        at = self.tap("route", l, ids)
        less = self.tap("weights", l, (ids, w))
        w = w if less is None else less
        self.tap("rows", l, (at, x))
        y = self.experts(l, x, ids, w).float()
        self.tap("experts", l, (at, y))
        return y + self.gated(f"layers.{l}.ffn.shared_experts.", x)

    def many(self, names: Tuple[str, ...], x: torch.Tensor) -> List[torch.Tensor]:
        """Several packed products of the same rows (one launch where the caller has a kernel for it)."""
        return [self.lin(n, x) for n in names]

    def each(self, names: Tuple[str, ...], xs: torch.Tensor) -> List[torch.Tensor]:
        """Packed product g of the rows ``xs[g]``."""
        return [self.lin(n, x) for n, x in zip(names, xs)]

    def mixture(self, l: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, shared: Callable[[], torch.Tensor], owe: Any = None, xb: Optional[torch.Tensor] = None) -> Any:
        """The routed experts of rows ``x`` plus ``shared()``, the shared expert's update: whoever sends rows to other cards computes it while they work. ``xb`` = the rows in bf16, if they are there; ``owe(routed, shared)`` =
        the two are handed on as they are."""
        y, s = self.experts(l, x, ids, w), shared()
        return y.float() + s if owe is None else owe(y, s)

    def gated(self, p: str, x: torch.Tensor) -> torch.Tensor:
        """The gated unit ``p`` (the shared expert) of rows ``x``."""
        lim = self.cfg.limit
        if small(x):
            from flliper.srt.models import deepseek_v41_kernels as K

            g, u = self.many((p + "w1", p + "w3"), x)
            return self.lin(p + "w2", K.gated(g, u, lim)).float()
        quick = self.briefly(x)
        x = x.to(torch.float16) if quick else x                       # (once for both products)
        return self.lin(p + "w2", self.opened(self.lin(p + "w1", x).float(), self.lin(p + "w3", x).float(), quick)).float()

    def projected(self, l: int, upd: torch.Tensor, site: str = "mixer") -> torch.Tensor:
        """FORMHP-PROJECTION: the request's strength on what block ``l``'s attention (``mixer``, behind ``wo_b``) or its experts (``ffn``, the shared one's and the routed sum) write, before it goes into
        the four streams."""
        rt = _projection.runtime()
        if rt is None or (l, site) not in rt.layers:
            return upd
        if torch.is_tensor(upd):
            return rt.apply(upd, l, self.batch, site)
        upd.terms = rt.terms(int(upd.y.shape[0]), l, self.batch, site)          # (deepseek_v41_round_turn.Owed: the launch that writes it takes this along)
        return upd

    def block(self, l: int, h: torch.Tensor, pre: torch.Tensor, st: V41State, shared: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The mix a sublayer computes is read by the NEXT one: attention reads with ``pre`` (the block before), the experts with attention's."""
        p, image = f"layers.{l}.", shared.get(IMAGE)
        hyper = self.hyper(h)
        if hyper is not None:
            for site, sublayer in (("attn", lambda x: self.projected(l, self.attention(l, x, st, shared))), ("ffn", lambda x: self.projected(l, self.ffn(l, x, image), "ffn"))):
                x, pre, post, comb = hyper.mix(h, pre, *(self.get(f"{p}hc_{site}_{n}") for n in ("fn", "scale", "base")), self.cfg)
                x = self.normed(f"{p}{site}_norm.weight", x, self.briefly(x))
                dense_mark(f"hc_{site}")
                y = sublayer(x)
                dense_mark(site)
                hyper.write(h, y, post, comb)
            return h, pre
        a_pre, post, comb = self.mixes(h, p + "hc_attn")
        h = self.spread(self.projected(l, self.attention(l, rms(self.collapse(h, pre), self.get(p + "attn_norm.weight"), self.cfg.eps), st, shared)), h, post, comb)
        f_pre, post, comb = self.mixes(h, p + "hc_ffn")
        return self.spread(self.projected(l, self.ffn(l, rms(self.collapse(h, a_pre), self.get(p + "ffn_norm.weight"), self.cfg.eps), image), "ffn"), h, post, comb), f_pre

    def hyper(self, h: torch.Tensor) -> Any:
        """Who runs the hyper-connections of a prompt's streams ``h`` on a card, writing them in place (:class:`deepseek_v41_kernels.Hyper`); None = :meth:`mixes`, :meth:`collapse`, :meth:`spread`."""
        if int(h.shape[0]) <= 16 or not (FUSED and HYPER) or not h.is_cuda:
            return None
        from flliper.srt.models.deepseek_v41_kernels import hyper

        return hyper()

    def owed(self, l: int) -> int:
        """How many of a prompt's last tokens block ``l`` has to compute, from the last source of compressed rows on (:meth:`spared`)."""
        return 1 + self.back + (self.cfg.layers - l) * (self.cfg.window - 1)

    def spared(self, l: int, T: int, after: int) -> int:
        """How many leading tokens of a prompt piece of ``T`` tokens, with ``after`` prompt tokens behind it, block ``l`` need not compute.

        Behind the last source of compressed rows a block hands nothing on but its output and its last ``window`` - 1 raw rows, so the prompt's last token
        reaches back ``window`` - 1 tokens a block: block l owes the blocks above it the last 1 + (layers - 1 - l) (window - 1) tokens, and its own window
        to the token after the prompt. The source block itself still writes the rows of every token (:meth:`block`)."""
        last = max(self.cfg.kv_sources, default=self.cfg.layers)
        if l < last:
            return 0
        need = self.owed(l)
        if SKIP and after >= need and T >= MIN_ROWS:             # the pieces behind this one hold every row that counts
            return T
        return max(0, min(T - MIN_ROWS, T + after - need))

    def halved(self, T: int) -> Any:
        """Who reads and writes the streams of a prompt piece of ``T`` tokens where they stand in fp16 (``deepseek_v41_streams.Streams``); None = they stand in fp32."""
        if T < HALF_ROWS or self.tap or not (FUSED and HYPER) or min(self.taps, default=self.cfg.layers) < max(self.cfg.kv_sources, default=0):
            return None
        from flliper.srt.models import deepseek_v41_pd as PD
        from flliper.srt.models import deepseek_v41_stage as G

        small = G.streams(self.device) if PD.halves_on() else None
        return small if small is not None and small.fits(self.cfg.hc, self.cfg.hidden) else None

    def _lower(self, small: Any, end: int, h: torch.Tensor, scale: torch.Tensor, pre: torch.Tensor, st: V41State, shared: Dict[str, Any], asked: Any) -> None:
        """The blocks 0 .. ``end`` - 1 over streams ``h`` fp16 times ``scale``, all three in place (:meth:`_span`, :meth:`block`)."""
        from flliper.srt.models.deepseek_v41_stage import narrow, widened

        c, image = self.cfg, shared.get(IMAGE)
        for l in range(end):
            if asked is not None and l in c.engram_layers:
                got = self.engram.table[l].load(asked[c.engram_layers.index(l)], self.device)
                for a in range(0, int(h.shape[0]), PIECE_ROWS):
                    e = min(a + PIECE_ROWS, int(h.shape[0]))
                    scale[a:e] = narrow(self.engram.mix(self, l, widened(h[a:e], scale[a:e]), got(a, e), None if image is None else image[a:e]), h[a:e])
                got = None
            p = f"layers.{l}."
            for site, sublayer in (("attn", lambda x: self.projected(l, self.attention(l, x, st, shared))), ("ffn", lambda x: self.projected(l, self.ffn(l, x, image), "ffn"))):
                x, own, post, comb = small.read(h, scale, pre, *(self.get(f"{p}hc_{site}_{n}") for n in ("fn", "scale", "base")), self.get(f"{p}{site}_norm.weight"), c)
                pre.copy_(own)
                if site == "attn" and (l in c.kv_sources or l in c.index_sources):       # (their plain matrices multiply in fp32)
                    x = x.float()
                dense_mark(f"hc_{site}")
                y = sublayer(x)
                x = None
                dense_mark(site)
                small.write(h, scale, y, post, comb)
                y = None

    def _span(self, first: int, end: int, h: torch.Tensor, pre: torch.Tensor, st: V41State, shared: Dict[str, Any], asked: Any):
        for l in range(first, end):
            if asked is not None and l in self.cfg.engram_layers:
                h = self.engram.add(self, l, h, asked[self.cfg.engram_layers.index(l)], shared.get(IMAGE))
            h, pre = self.block(l, h, pre, st, shared)
            if self.tap:
                self.tap("h", l, h)
        return h, pre, shared

    #: of the short piece that is computed now: {(which angles, the first position, how many, the card): (the positions, their cosines and sines)}, for all blocks that turn these rows alike. None = nobody keeps any: of a long
    #: piece they are megabytes. (They are no part of what goes from block to block: a piece's last rows leave with that, and are booked.)
    _turns: Optional[Dict[Any, Any]] = None

    def rows(self, ids: torch.Tensor, st: V41State, embeds: Optional[torch.Tensor] = None, after: Optional[int] = None, last: bool = False,
             coming: Optional[torch.Tensor] = None) -> torch.Tensor:
        """:meth:`_rows`; what its blocks have in common goes with it."""
        self._turns = {} if int(ids.shape[0]) <= deepseek_v41_short.WIDTHS[-1] else None
        given, embeds = [embeds], None                           # (the rows are gone when the first block computes: 152 MiB of a wide piece, and nobody up here may hold them)
        try:
            return self._rows(ids, st, given, after, last, coming)
        finally:
            self._turns = None

    def _rows(self, ids: torch.Tensor, st: V41State, given: List[Optional[torch.Tensor]], after: Optional[int], last: bool, coming: Optional[torch.Tensor]) -> torch.Tensor:
        """fp32 [T, hidden], normed for the head, of the next piece ``ids`` [T]; ``st`` moves on by T. ``after`` = prompt tokens still to come behind this
        piece: only the rows the prompt's LAST token depends on are computed (:meth:`spared`), the others come back as zeros. ``last``: the piece's last row alone, [1, hidden] (7 767 rows are 152 MiB,
        the zeros behind them another 152). ``coming`` = the tokens behind this piece whose Engram rows are to be read meanwhile."""
        c, T = self.cfg, int(ids.shape[0])
        if st.pos + T > c.max_positions:
            raise ValueError(f"{st.pos} + {T} tokens exceed the model's {c.max_positions} positions")
        embeds = given.pop()
        x = self.get("embed.weight")[ids.to(self.device)] if embeds is None else embeds
        small, scale = self.halved(T), None
        if small is not None:
            from flliper.srt.models.deepseek_v41_stage import spread_out, widened

            h, scale = spread_out(x, c.hc, PIECE_ROWS)
        else:
            h = x.float()[:, None].repeat(1, c.hc, 1)
        x = embeds = None                                        # (76 MiB of a wide piece that nobody reads again)
        pre = torch.zeros((T, c.hc), dtype=torch.float32, device=self.device)
        pre[:, 0] = 1.0
        start, first = st.pos, 0
        ids = ids.cpu()                                          # (the n-grams are worked out on the host)
        image = self.pictured(ids)
        some = (lambda a, e: {}) if image is None else (lambda a, e: {IMAGE: image[a:e]})
        hashes = self.engram.hashes(ids, st) if self.engram is not None else None
        ahead, st.ahead = st.ahead, None
        wave = self.wave(T) if self.wave is not None else None
        if wave is not None or small is not None:
            # up to the last source of compressed rows every block computes every token: there the piece runs as ranges, one after the other a block, so that
            # the partner cards compute one range's experts while this card computes the next range's attention
            first, at = max(c.kv_sources), [0, T] if wave is None else list(wave.bounds)
            asked = [None] * (len(at) - 1) if hashes is None else self.engram.ask_all([hashes[a:e] for a, e in zip(at, at[1:])], ahead)
            ahead = None
            self._ahead(coming, st)
            views = [dataclasses.replace(st, pos=start + a) for a in at[:-1]]            # the conversation's own tables, a place in it of their own

            def part(k: int) -> Callable[[], None]:
                a, e = at[k], at[k + 1]

                def run() -> None:
                    if small is not None:
                        return self._lower(small, first, h[a:e], scale[a:e], pre[a:e], views[k], some(a, e), asked[k])
                    got, own, _ = self._span(0, first, h[a:e], pre[a:e], views[k], some(a, e), asked[k])
                    if got.data_ptr() != h[a:e].data_ptr():
                        h[a:e] = got
                    pre[a:e] = own

                return run

            try:
                if wave is None:
                    part(0)()
                else:
                    wave.run(*(part(k) for k in range(len(at) - 1)))
            except BaseException:
                if hashes is not None:
                    self.engram.forget(asked)
                raise
            asked = None
            if small is not None:
                # block ``first`` writes the compressed rows of the tokens it does not compute, a range at a time; the others' streams go on in fp32
                gone = 0 if after is None else self.spared(first, T, after)
                for k, view in enumerate(views):
                    a, e = at[k], min(at[k + 1], gone)
                    if e > a:
                        self._sources_only(first, widened(h[a:e], scale[a:e]), pre[a:e], view)
                own = [widened(h[gone:], scale[gone:]), pre[gone:]]
                h = scale = pre = None
                return self._from(first, own, some(gone, T), st, start, T, after, None, last, gone)
        else:
            asked = None if hashes is None else self.engram.ask_all([hashes], ahead)[0]
            ahead = None
            self._ahead(coming, st)
        own = [h, pre]
        h = pre = None                                           # (the blocks below let go of the rows nobody reads any more)
        return self._from(first, own, some(0, T), st, start, T, after, asked, last)

    def rest(self, own: List[torch.Tensor], shared: Dict[str, Any], st: V41State) -> torch.Tensor:
        """fp32 [1, hidden], the last row of a prompt, normed: the blocks from the last source of compressed rows on, over the rows ``own`` = [h, pre], the prompt's last :meth:`owed` ones as the block in front of
        it left them (``deepseek_v41_pd``: the lower blocks have been computed another way); ``st`` stands behind the prompt."""
        first, T = max(self.cfg.kv_sources), int(own[0].shape[0])
        for l in range(first):                                   # (a pass begins with its widest window: a partner card holds every later one against the first)
            self.idle(l, 0 if l else T)
        return self._from(first, own, shared, st, st.pos - T, T, 0, None, True)

    def _from(self, first: int, own: List[torch.Tensor], shared: Dict[str, Any], st: V41State, start: int, T: int, after: Optional[int], asked: Any, last: bool, gone: int = 0) -> torch.Tensor:
        """The blocks from ``first`` on over the T rows ``own`` = [h, pre] (taken out of the list), the tokens from ``start`` on, and what :meth:`rows` gives back. ``gone`` = as many of the first of them block
        ``first`` does not compute: their compressed rows are written, and ``own`` and ``shared`` begin behind them."""
        c = self.cfg
        pre, h = own.pop(), own.pop()
        for l in range(first, c.layers):
            cut = 0 if after is None else self.spared(l, T, after)
            if cut == T:
                # no row of this piece is read from here on: the last source still writes its compressed rows, a block's window goes out empty (every card walks all of them)
                if gone < T and l == max(c.kv_sources):
                    self._sources_only(l, h, pre, st)
                h, pre, gone, st.window[l] = h[:0], pre[:0], T, None
                self.idle(l)
                continue
            if l in self.taps:
                n = c.window + self.back
                seen = h[-n:].float().mean(1)
                st.tapped[l] = seen if l not in st.tapped else torch.cat([st.tapped[l], seen])[-n:]
            if cut > gone and l == max(c.kv_sources):
                self._sources_only(l, h[: cut - gone], pre[: cut - gone], st)
            if cut > gone:
                h, pre = h[cut - gone:], pre[cut - gone:]
                shared = {k: v[cut - gone:] for k, v in shared.items()}          # picks and candidates stand a row a token
                gone = cut
            st.pos = start + gone
            h, pre, shared = self._span(l, l + 1, h, pre, st, shared, asked)
        st.pos = start + T
        if last:
            h, pre = h[-1:], pre[-1:]
        out = rms(self.collapse(h, pre), self.get("norm.weight"), c.eps)
        if last:
            return out if gone < T else out.new_zeros((1, c.hidden))
        return out if not gone else torch.cat([torch.zeros((gone, c.hidden), dtype=out.dtype, device=out.device), out])

    def _ahead(self, coming: Optional[torch.Tensor], st: V41State) -> None:
        """Behind the asking for this piece's own rows (``st.ngram`` = its last tokens by now): the next piece's."""
        if AHEAD and coming is not None and int(coming.shape[0]) >= BULK_TOKENS and self.engram is not None:
            st.ahead = Ahead.of(self.engram, coming, st.ngram, places=True)

    def idle(self, l: int, rows: int = 0) -> None:
        """Block ``l`` has nothing to compute in a prompt piece: what its experts' other cards have to hear (the caller's business; without other cards nothing). ``rows`` = the least its window has to have: the
        pass's first one is as wide as any that follows."""

    def _sources_only(self, l: int, h: torch.Tensor, pre: torch.Tensor, st: V41State) -> None:
        """The compressed rows and index keys block ``l`` writes for tokens nothing else is computed for."""
        x = rms(self.collapse(h, pre), self.get(f"layers.{l}.attn_norm.weight"), self.cfg.eps)
        self._store(l, x, st)

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, st: V41State, all_logits: bool = False, embeds: Optional[torch.Tensor] = None) -> torch.Tensor:
        """fp32 logits of the last token (or of every token) of the next piece."""
        x = self.rows(ids, st, embeds)
        return self.lin("head", x if all_logits else x[-1:]).float()


class Engram:
    """The n-gram rows: hashes of the 2-, 3- and 4-grams that end at a token (8 heads each) -> rows of the block's fp8 table, read from the file."""

    #: who reads those of a round in one call (deepseek_v41_engram_rows.Rows); None = row by row
    rounds: Any = None

    def __init__(self, cfg: V41Config, token_map: Sequence[int], table_dir: str, device: Any):
        import numpy as np

        e = cfg.engram
        self.cfg, self.device, self.n, self.heads, self.dim = cfg, torch.device(device), int(e["engram_max_ngram_size"]), int(e["engram_n_heads"]), int(e["engram_head_dim"])
        self.map, self.pad = torch.tensor(token_map, dtype=torch.int64), int(token_map[int(e["engram_pad_token_id"])])
        self.primes, mult, seen = [], [], set()
        for l in cfg.engram_layers:
            per = []
            for _ in range(self.n - 1):
                cur, row = int(e["engram_vocab_size"]) - 1, []
                for _ in range(self.heads):
                    cur += 1
                    while cur in seen or not _is_prime(cur):
                        cur += 1
                    seen.add(cur)
                    row.append(cur)
                per.append(row)
            self.primes.append(torch.tensor(per))
            bound = max(1, (np.iinfo(np.int64).max // int(e["engram_compressed_vocab_size"])) // 2)
            mult.append(torch.from_numpy(np.random.default_rng(10007 * l).integers(0, bound, size=(self.n,), dtype=np.int64) * 2 + 1))
        self.mult = mult
        flat = [p.flatten() for p in self.primes]
        self.offs = [torch.cumsum(f, 0) - f for f in flat]
        for l, f, rows in zip(cfg.engram_layers, flat, e["engram_num_embeddings"]):
            if int(f.sum()) != int(rows):
                raise ValueError(f"Engram table of block {l}: {int(f.sum())} buckets against {rows} rows")
        self.table = {l: _Fp8Table(table_dir, l, self.dim) for l in cfg.engram_layers}
        #: the blocks' matrices in six bits (deepseek_v41_engram_pack.Pack); None = the checkpoint's, among the text model's plain tensors
        self.pack: Any = None

    def mapped(self, ids: Any) -> Any:
        """int64 (numpy) of the tokens ``ids`` (numpy, or a list of a few): the number of each one's normalised text; :data:`DEAD` for a token of an image."""
        import numpy as np                      # (as in _Fp8Table.read)

        m, some = self.map.numpy(), isinstance(ids, list)
        if not len(ids) or int(max(ids) if some else ids.max()) < len(m):
            return m[ids]
        ids = np.asarray(ids, np.int64) if some else ids
        text = ids < len(m)
        return np.where(text, m[np.where(text, ids, 0)], DEAD)

    def hashes(self, ids: torch.Tensor, st: V41State) -> torch.Tensor:
        """int64 [T, blocks, 24] on the host; before the first token, and from the first token of an image on that the look-back meets, a gram is filled up with the pad id."""
        import numpy as np

        new = self.mapped(ids.to("cpu", torch.int64).numpy())
        seq = np.concatenate([np.full(self.n - 1, self.pad, np.int64) if st.ngram is None else st.ngram.numpy(), new])
        st.ngram = torch.from_numpy(seq[-(self.n - 1):].copy())
        t = np.stack([seq[self.n - 1 - s: len(seq) - s] for s in range(self.n)], -1)                   # [T, n]: the token, the one before, ...
        if seq.min(initial=0) == DEAD:
            t = np.where(np.logical_or.accumulate(t == DEAD, -1), self.pad, t)
        out = []
        for mult, primes, offs in zip(self.mult, self.primes, self.offs):
            pr = t * mult.numpy()
            roll, per = pr[:, 0], []
            for i in range(1, self.n):
                roll = roll ^ pr[:, i]
                per.append(roll[:, None] % primes[i - 1].numpy())
            out.append(np.concatenate(per, -1) + offs.numpy())
        return torch.from_numpy(np.stack(out, 1))

    def behind(self, tokens: Sequence[int], at: int) -> Optional[torch.Tensor]:
        """:attr:`V41State.ngram` of a text whose first ``at`` tokens have been read."""
        import numpy as np

        last = np.asarray(tokens[max(0, at - self.n + 1): at], dtype=np.int64)
        return None if at <= 0 else torch.from_numpy(np.concatenate([np.full(self.n - 1 - len(last), self.pad, np.int64), self.mapped(last)]))

    def ask(self, hashes: torch.Tensor) -> List[torch.Tensor]:
        """-> the rows a block, as :meth:`add` wants them."""
        self.asked = self.ask_all([hashes])[0]
        return self.asked

    def ask_all(self, parts: List[torch.Tensor], ahead: Optional["Ahead"] = None) -> List[List[torch.Tensor]]:
        """:meth:`ask` of a piece's ranges. The first block's rows go out for all of them before the next block's do: the pass stands at it at once, at the other one much later. ``ahead`` = what was read of them already."""
        if ahead is not None:
            ahead.over = True                                    # (what has not come by now is read with the rest)
        asked = [[h[:, i] for i in range(len(self.cfg.engram_layers))] for h in parts]
        for i, l in enumerate(self.cfg.engram_layers):
            came = None if ahead is None else ahead.table.get(l)
            at = None if came is None else came.whole([rows[i].numpy().reshape(-1) for rows in asked])
            for k, rows in enumerate(asked):
                self.table[l].ask(rows[i], came if at is None else _Lies(came, at[k]))
        return asked

    def forget(self, asked: Sequence[Optional[List[torch.Tensor]]]) -> None:
        """What :meth:`ask_all` gave for a pass that has failed: nobody will load it, and it may hold memory of the card."""
        for part in asked:
            for l, rows in zip(self.cfg.engram_layers, part or ()):
                getattr(self.table[l], "under_way", {}).pop(id(rows), None)

    def add(self, m: V41Text, l: int, h: torch.Tensor, rows: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``h`` is written over: a token's intermediates are 0.4 MiB, they stand for one piece only. ``image`` = which of them are an image's (None = none): their streams stay as they are."""
        got = self.table[l].load(rows, self.device)
        if self.pack is not None:
            def write(a: int, e: int, gate: torch.Tensor, value: torch.Tensor) -> None:
                h[a:e] = (h[a:e].float() + gate * value).to(h.dtype)

            self.pack.many(l, int(h.shape[0]), got, lambda a, e, c: h[a:e, c].float(), write, image)
            return h
        for a in range(0, int(h.shape[0]), PIECE_ROWS):
            e = min(a + PIECE_ROWS, int(h.shape[0]))
            h[a:e] = self.mix(m, l, h[a:e], got(a, e), None if image is None else image[a:e])
        return h

    def mix(self, m: V41Text, l: int, h: torch.Tensor, got: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``got`` = the tokens' table rows [T, 24, dim] on the card; ``image`` as :meth:`add`."""
        if self.pack is not None:
            return self.pack.mix(l, h, got, image)
        p, d, n, eps = f"layers.{l}.engram.", self.cfg.hidden, self.cfg.hc, self.cfg.eps
        w = m.raw(p + "wkv.weight")                                  # (157 million values: as fp32 600 MiB, for a product of a few rows)
        kv = (got.flatten(1).to(w.dtype) @ w.T).float()
        key, x = kv[:, : n * d].unflatten(-1, (n, d)), h.float()
        dot = (x * (m.get(p + "q_weight") * m.get(p + "k_weight")) * key).sum(-1) * torch.rsqrt(x.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps) * d ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        if image is not None:
            gate = gate.masked_fill(image[:, None], 0.0)
        return (x + gate[..., None] * kv[:, None, n * d:]).to(h.dtype)


_READERS: List[Any] = []


def _readers() -> Any:
    """The two threads that wait for the native readers of all tables, one job behind the other: a table's codes beside its scales."""
    if not _READERS:
        from concurrent.futures import ThreadPoolExecutor

        _READERS.append(ThreadPoolExecutor(2, thread_name_prefix="ds41-engram"))
    return _READERS[0]


def _here(v: Any) -> Any:
    """A future whose answer has come."""
    from concurrent.futures import Future

    f: Any = Future()
    f.set_result(v)
    return f


class _Came:
    """The distinct rows of one table that were asked for ahead, in their order, and of their codes and scales as many as have come. The bytes lie in a mapping of their own: gone from the host's memory with the object."""

    def __init__(self, rows: Any, widths: Sequence[int], asked: Any = None, at: Any = None):
        import mmap

        import numpy as np

        self.rows, self.upto = rows, [0] * len(widths)
        #: the rows as they were asked for, token by token, and where each of them stands in :attr:`rows` (int32); None = nobody keeps it
        self.asked, self.at = asked, at
        self.card: Optional[List[torch.Tensor]] = None
        own = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        self.data = [np.frombuffer(mmap.mmap(-1, max(1, len(rows) * w), flags=own), np.uint8, len(rows) * w).reshape(len(rows), w) for w in widths]

    def whole(self, parts: Sequence[Any]) -> Any:
        """Where each row of a piece's ranges ``parts`` stands here, a range each, if all of it has come and they are the ones that were asked for, from the first one on; else None. (A comparison, instead of a search and a copy
        for every row of a piece, with the card standing still meanwhile.) None as well where more has come than the piece has rows: it goes over whole, and the card's memory is reckoned by the piece."""
        import numpy as np

        ends = np.cumsum([0, *(len(p) for p in parts)]).tolist()
        if self.at is None or any(u < len(self.rows) for u in self.upto) or not len(self.rows) <= ends[-1] <= len(self.asked):
            return None
        if not all(np.array_equal(p, self.asked[a:e]) for p, a, e in zip(parts, ends, ends[1:])):
            return None
        return [self.at[a:e] for a, e in zip(ends, ends[1:])]

    def on(self, device: Any, over: Any = None) -> List[torch.Tensor]:
        """Codes and scales on ``device``: they go over once, for the first range that needs them, and stay until the last one has them."""
        if self.card is None:
            self.card = [send(over, torch.from_numpy(d), device) for d in self.data]
        return self.card

    def look(self, k: int, rows: Any) -> Tuple[Any, Any]:
        """(which of ``rows`` have come, their bytes, one behind the other) of the codes (``k`` 0) or the scales (1)."""
        import numpy as np

        have = self.rows[: self.upto[k]]
        at = np.searchsorted(have, rows)
        came = at < len(have)
        came[came] = have[at[came]] == rows[came]
        return came, self.data[k][at[came]]


class _Lies(NamedTuple):
    """The rows of a range that have all come: where, and which of them each one is (:meth:`_Came.whole`)."""

    came: _Came
    at: Any


class Ahead:
    """ds41-1227: the Engram rows of the tokens behind a prompt's piece, read while the piece runs. (Block 1 stood 256 to 417 ms a piece in front of the drive: 96 reads a token out of 100 GB.)

    What it has is looked up by the row's number in the table, never by the token's place: the next piece may be cut anywhere, be wider than was foreseen or not come at all. A row that is not here in time, or whose read
    failed, is read as ever, when the piece asks. It holds one piece's distinct rows (264 bytes each, some 60 MiB for 7 767 tokens), hangs on the request and is let go by the piece it was read for; where none comes any
    more (a request given up), after :data:`KEEP_S` seconds."""

    KEEP_S = 60.0
    LIVE: "weakref.WeakSet[Ahead]" = weakref.WeakSet()
    _sweeper: Optional[threading.Timer] = None

    def __init__(self) -> None:
        self.table: Dict[int, _Came] = {}
        #: nobody waits for more: the piece has begun, or the request is gone
        self.over, self.born = False, time.monotonic()

    @classmethod
    def _sweep(cls) -> None:
        """Every now and then while there are any: what nobody came for goes."""
        for a in list(cls.LIVE):
            if time.monotonic() - a.born >= cls.KEEP_S:
                a.over, a.table = True, {}
                cls.LIVE.discard(a)
        a = None
        cls._sweeper = threading.Timer(cls.KEEP_S / 4, cls._sweep) if len(cls.LIVE) else None
        if cls._sweeper is not None:
            cls._sweeper.daemon = True
            cls._sweeper.start()

    @classmethod
    def of(cls, engram: "Engram", ids: torch.Tensor, gram: Optional[torch.Tensor], places: bool = False) -> Optional["Ahead"]:
        """The rows of ``ids`` behind the mapped tokens ``gram`` are on their way; None = there is no native reader here. ``places``: there is time to note where every token's rows will stand (a piece's time, not the half second in
        front of a prompt's first one)."""
        if not all(t._open_bulk() for t in engram.table.values()):
            return None
        me = cls()
        cls.LIVE.add(me)
        if cls._sweeper is None:
            cls._sweep()
        _readers().submit(cls._begin, weakref.ref(me), engram, ids, gram, places)
        return me

    @staticmethod
    def _begin(ref: Any, engram: "Engram", ids: torch.Tensor, gram: Optional[torch.Tensor], places: bool = False) -> None:
        """On a reader's thread. Block 1's rows first. (Weak: whoever drops the object, or the request it hangs on, has its memory back when the call under way is over.)"""
        import types

        import numpy as np

        try:
            h = engram.hashes(ids, types.SimpleNamespace(ngram=gram)).numpy()
            for i, l in enumerate(engram.cfg.engram_layers):
                t, me = engram.table[l], ref()
                if me is None or me.over:
                    return
                rows, at = np.unique(h[:, i], return_inverse=True) if places else (np.unique(h[:, i]), None)
                me.table[l] = _Came(rows, [w for _fd, _at, w, _dt in t.part], *(() if at is None else (h[:, i].reshape(-1), at.reshape(-1).astype(np.int32))))
                me = None
                for k in range(len(t.part)):
                    _readers().submit(Ahead._fetch, ref, t, l, k)
        except Exception as exc:  # noqa: BLE001 -- an attempt: the piece reads its rows itself
            logger.warning("DS41 Engram: nothing is read ahead for this piece (%s: %s)", type(exc).__name__, str(exc)[:200])

    @staticmethod
    def _fetch(ref: Any, t: "_Fp8Table", l: int, k: int) -> None:
        _fd, at, w, _dt = t.part[k]
        while True:
            me = ref()
            if me is None or me.over:
                return
            c = me.table[l]
            a = c.upto[k]
            rows = c.rows[a: a + BULK_ROWS]
            if not len(rows):
                return
            try:
                t._gather(t.bulk[k], at, w, rows, c.data[k][a: a + len(rows)])
            except Exception as exc:  # noqa: BLE001 -- what has come stays, the rest is read when the piece asks
                logger.warning("DS41 Engram: %d of %d rows of block %d were read ahead (%s: %s)", a, len(c.rows), l, type(exc).__name__, str(exc)[:200])
                return
            c.upto[k] = a + len(rows)
            me = c = rows = None


class _Fp8Table:
    """Rows of one fp8 table (codes + one e8m0 scale per 32) by ``pread``; equal rows of a call are read once."""

    #: the page-locked ring a prompt's rows go over through (deepseek_v41_over), None = by ``Tensor.to``
    over: Any = None

    def __init__(self, path: str, layer: int, dim: int):
        import struct

        #: of all prompts: ms the host stood here until the rows had been read, and until they were on their way to the card; how often it was here
        self.stood = [0.0, 0.0, 0]

        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            names = json.load(f)["weight_map"]
        base = next((k[: -len("weight")] for k in names if f"layers.{layer}.engram.embed" in k and k.endswith("weight")), None)
        if base is None:
            raise ValueError(f"{path}: no Engram table of block {layer}")
        self.part = []
        self.path = os.path.join(path, names[base + "weight"]), os.path.join(path, names[base + "scale"])
        self.bulk, self.under_way = None, {}
        codes = torch.arange(256, dtype=torch.uint8)
        self.lut = [codes.view(dt).float().numpy() for dt in (torch.float8_e4m3fn, torch.float8_e8m0fnu)]
        for name, width, dt in ((base + "weight", dim, torch.float8_e4m3fn), (base + "scale", dim // 32, torch.float8_e8m0fnu)):
            fd = os.open(os.path.join(path, names[name]), os.O_RDONLY)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            ent = json.loads(os.pread(fd, n, 8))[name]
            if int(ent["shape"][1]) != width:
                raise ValueError(f"{name}: rows of {ent['shape'][1]} values, expected {width}")
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)                     # (no read-ahead: the rows of a token stand anywhere)
            self.part.append((fd, 8 + n + int(ent["data_offsets"][0]), width, dt))

    def _open_bulk(self) -> Any:
        """Two native readers (codes, scales); False = none can be had here (then :meth:`read` serves prompts, too)."""
        if self.bulk is None:
            try:
                from flliper.srt.models.qwen4_exp_ple_prefetch import native_reader_lib
                from flliper.srt.models.qwen4_exp_ple_pread_worker import _NativeReader

                self.bulk = [_NativeReader(native_reader_lib(), [p], w, 64, 0) for p, (_fd, _at, w, _dt) in zip(self.path, self.part)]
            except Exception as exc:  # noqa: BLE001 -- named; the plain way is slower, not wrong
                logger.warning("DS41 Engram: no native reader (%s: %s), prompts read row by row", type(exc).__name__, str(exc)[:200])
                self.bulk = False
        return self.bulk

    def _gather(self, reader: Any, at: int, w: int, rows: Any, out: Any = None) -> Any:
        import array

        import numpy as np

        out = np.empty((len(rows), w), np.uint8) if out is None else out
        for a in range(0, len(rows), BULK_ROWS):                     # (the reader holds 8 KiB a page of a call)
            k = rows[a: a + BULK_ROWS]
            err = reader.gather(out[a:].ctypes.data, array.array("q", (at + k * w).tobytes()), array.array("q", np.arange(len(k), dtype=np.int64).tobytes()))
            if err:
                raise OSError(err, "Engram table read")
        return out

    def _fetch(self, k: int, rows: Any, came: Optional[_Came]) -> torch.Tensor:
        """The codes (``k`` 0) or the scales (1) of ``rows``: what was read ahead from there, everything else from the drive."""
        import numpy as np

        _fd, at, w, _dt = self.part[k]
        if came is None:
            return torch.from_numpy(self._gather(self.bulk[k], at, w, rows))
        here, got = came.look(k, rows)
        out = np.empty((len(rows), w), np.uint8)
        out[here] = got
        if not here.all():
            out[~here] = self._gather(self.bulk[k], at, w, rows[~here])
        return torch.from_numpy(out)

    def load(self, rows: torch.Tensor, device: Any) -> Callable[[int, int], torch.Tensor]:
        """``got(a, e)`` = :meth:`read` of the tokens a..e on ``device``; what :meth:`ask` sent for in bulk goes over packed and is decoded there, piece by
        piece (24 KiB a token in fp32)."""
        asked = self.under_way.pop(id(rows), None)
        if asked is None or asked[0] is not rows:
            whole = self.read(rows).to(device)
            return lambda a, e: whole[a:e]
        t0 = time.perf_counter()
        came = asked[1] if isinstance(asked[1], _Came) else [f.result() for f in asked[1]]
        at = asked[2].result() if len(asked) > 2 else None                                     # (deepseek_v41_rows: every row stands there once, and ``at`` says which one a token has)
        t1 = time.perf_counter()
        codes, scales = came.on(device, self.over) if isinstance(came, _Came) else (send(self.over, t, device) for t in came)
        at = None if at is None else send(self.over, at, device)
        lut, per, dt = send(self.over, torch.from_numpy(self.lut[1]), device), int(rows.shape[1]), self.part[0][3]
        self.stood = [self.stood[0] + 1e3 * (t1 - t0), self.stood[1] + 1e3 * (time.perf_counter() - t1), self.stood[2] + 1]

        def got(a: int, e: int) -> torch.Tensor:
            code, scale = (t[a * per: e * per] if at is None else t.index_select(0, at[a * per: e * per]) for t in (codes, scales))
            val = code.view(dt).float()
            return (val.unflatten(-1, (-1, 32)) * lut[scale.long()][..., None]).flatten(-2).unflatten(0, (-1, per))

        return got

    def ask(self, rows: torch.Tensor, came: Union[_Came, _Lies, None] = None) -> None:
        """Have these rows fetched, all of them at once (the drive serves them side by side): a prompt's by native threads past the page cache -- 96 reads a
        token, and under memory pressure pages asked for ahead are gone before they are read --, a round's into the page cache for :meth:`read`. What has all come
        (:class:`_Lies`) goes over once, for all ranges, and the card looks up which row a token has, as in :mod:`deepseek_v41_rows`."""
        lies = isinstance(came, _Lies)
        if lies or int(rows.shape[0]) >= BULK_TOKENS and self._open_bulk():
            while len(self.under_way) > 8:                              # (what a pass that failed never fetched)
                self.under_way.pop(next(iter(self.under_way)))
            if lies:
                self.under_way[id(rows)] = rows, came.came, _here(torch.from_numpy(came.at))
                return
            flat = rows.numpy().reshape(-1)
            self.under_way[id(rows)] = rows, [_readers().submit(self._fetch, k, flat, came) for k in range(len(self.part))]
            return
        for r in rows.reshape(-1).unique().tolist():
            for fd, at, w, _dt in self.part:
                os.posix_fadvise(fd, at + r * w, w, os.POSIX_FADV_WILLNEED)

    def read(self, rows: torch.Tensor) -> torch.Tensor:
        """numpy, not torch: an indexing op of torch wakes every OpenMP thread for a token's few KiB (5.5 ms a table against 0.07 ms for all of this)."""
        import numpy as np

        uniq, back = np.unique(rows.numpy().reshape(-1), return_inverse=True)
        code, scale = (lut[np.frombuffer(b"".join([os.pread(fd, w, at + r * w) for r in uniq.tolist()]), np.uint8)].reshape(len(uniq), w)
                       for (fd, at, w, _dt), lut in zip(self.part, self.lut))
        out = (code.reshape(len(uniq), -1, 32) * scale[..., None]).reshape(len(uniq), -1)
        return torch.from_numpy(out[back.reshape(-1)].reshape(*rows.shape, -1))


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin below 3.3e24."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def compressed_token_map(tokenizer_file: str, size: int, expected: int) -> List[int]:
    """Token id -> id of its normalised text (`` The`` = ``the``); every hash depends on the count, so another count is refused.
    ``deepseek-ai/DeepSeek-V4.1-Flash-1214 inference/engram.py build_compressed_token_map`` (MIT)."""
    from tokenizers import Regex, Tokenizer, normalizers

    tok, hold = Tokenizer.from_file(tokenizer_file), "\ue000"
    norm = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                                 normalizers.Replace(Regex(r"^ $"), hold), normalizers.Strip(), normalizers.Replace(hold, " ")])
    ids: Dict[str, int] = {}
    out = []
    for i in range(size):
        text = tok.decode([i], skip_special_tokens=False)
        key = tok.id_to_token(i) if "\ufffd" in text else (norm.normalize_str(text) or text)
        out.append(ids.setdefault(key, len(ids)))
    if len(ids) != int(expected):
        raise ValueError(f"{tokenizer_file}: {len(ids)} normalised tokens, the checkpoint's hashes were built on {expected}")
    return out
