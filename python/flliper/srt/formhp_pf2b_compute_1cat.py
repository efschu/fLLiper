"""formhp_pf2b_compute_1cat -- the 1Cat COMPUTE part of a PF2b stage (Tesla V100, sm70, fp16, ALWAYS under a CUDA graph per layer and width).

S5a step 4 ("ein Code"): the stage's compute part used to live in the V100 seat's own stage module (deleted in step 5) next to a SECOND frame (its own
order queue, window, settle / bell / quorum). That frame is the doubling; this module is what stays when it goes: ``V100Stage`` (alloc, capture,
passes, the byte links), ``OneCatParts`` (the 1Cat kernels of the native probe, exactly as the probe calls them), ``CudaOps`` (the status-gated
device operations), ``Acts`` / ``Meta`` / ``Pages`` / ``Pools``, ``LayerGraph``, the QSA pre-indexer helpers and the device-test helpers.
The frame is the shared one: ``formhp_pf2b_stagesvc.WorkerStageService`` plugs this part in over its exchangeable compute part
(``build=`` -> ``StageBuild.runner``): see :func:`build_stage` / :class:`OneCatRunner` at the end of this file.

MOVED, not rewritten (git history of the text: the V100 stage module @ pf2bfest-v100 U2 557edb71d). Card differences stay in the card profile
(``formhp_card_profile``); there is no V100 branch of the frame.
"""
from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import hashlib
import importlib.util
import json
import logging
import os
import queue
import re
import struct
import time
import zlib
import sys
import threading
import time
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

import torch

# S5a step 4 (1.2-1.5): the wire formats, the frame, the credit bands, the byte links and the int8 KV formula are the SHARED modules' -- imported, one instance
from flliper.srt import formhp_kvint8 as _KV
from flliper.srt import formhp_pf2b_boot as _BT
from flliper.srt import formhp_pf2b_epreg as _EPR
from flliper.srt import formhp_pf2b_exec as _EX
from flliper.srt import formhp_pf2b_frame as _FR
from flliper.srt import formhp_pf2b_link as _LK
from flliper.srt import formhp_pf2b_program as _PG


HERE = os.path.dirname(os.path.abspath(__file__))
SRT = HERE
PPR_FLOOR_TOKENS = 131072
ONECAT_DIR = os.path.join(SRT, "layers", "moe", "v100_1cat")
SCHEMA = "flliper.formhp.pf2b.v100stage"
VERSION = 1
LINE = "PF2B-V100-STAGE"
FE_NAME = "pf2b-v100-stage"


class StageRefused(RuntimeError):
    """Every refusal of the V100 stage, by name (a spec it cannot serve, a gap it cannot close)."""


class QsaRefused(StageRefused):
    """The V100 cannot compute this episode's QSA layers CORRECTLY (``StageSpec.qsa_refusal``): the ARM is refused with a machine-readable detail
    (``NACK_QSA`` + reason) and the host runs the episode without V100 QSA. Never a rejected request."""

    def __init__(self, reason: str, text: str, limit: int = 0):
        super().__init__(f"QSA_REFUSED reason={reason}: {text}")
        self.reason, self.limit = reason, int(limit)


#: pf2bv100lazy-1110: the one HARD VRAM limit of the rig (near-OOM, nothing else) -- the episode's stage window is pinned only if the card
#: keeps at least this much free AFTER it (a fresh cudaMemGetInfo at the ARM, never a cached figure)
NEAR_OOM_FLOOR_MIB = 400
#: the NACK detail of an ARM refused for VRAM (4 x u16 after the op): (op, NACK_VRAM, need MiB, free MiB), both clipped at 0xFFFF
NACK_VRAM = 0x564D
WINDOW_PIN_ALIGN = _EPR.PIN_ALIGN   # the 64 KiB pin granule: formhp_pf2b_epreg's one definition (einecode S2 C11)
WINDOW_PAD = 4096                # PeerWindow: MoE slots + control tail + the probe page


class VramRefused(StageRefused):
    """pf2bv100lazy-1110: the episode does not fit the card above the near-OOM floor (+ the graph pool's known peak): a NEW stage window plus the stage's
    planned allocations -- the ARM is refused BY NAME, with no pin left and no allocation made (``reason=vram need=<MiB> free=<MiB> floor=400``); the host
    reads (NACK_VRAM, need, free) from the ack and runs the episode without this V100's stage. Never a rejected request, and no reason to bar the card
    for the boot."""

    def __init__(self, need_b: int, free_b: int, floor_mib: int = NEAR_OOM_FLOOR_MIB, what: str = "stage window", graph_b: int = 0, stage_b: int = 0):
        self.need_mib, self.free_mib, self.floor_mib = -(-int(need_b) // (1 << 20)), int(free_b) >> 20, int(floor_mib)
        self.graph_mib, self.stage_mib = -(-int(graph_b) // (1 << 20)), -(-int(stage_b) // (1 << 20))
        left = (int(free_b) - int(need_b)) >> 20
        super().__init__(f"reason=vram need={self.need_mib} free={self.free_mib} floor={self.floor_mib}"
                         + (f" graph={self.graph_mib}" if self.graph_mib else "") + (f" stage={self.stage_mib}" if self.stage_mib else "")
                         + f" ({what}: {int(need_b)} B would leave {left} MiB free, under the {self.floor_mib} MiB near-OOM floor"
                         + (f" + the {self.graph_mib} MiB graph-pool peak" if self.graph_mib else "") + ")")


def log(msg: str) -> None:
    print(f"[v100stage {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _al(n: int, a: int = 16) -> int:
    return -(-int(n) // a) * a


# =====================================================================================================================================
# wire formats -- IMPORTED from formhp_pf2b_program (ArgBlock / ReqSeg / HandoffLayout) and formhp_pf2b_frame (Fix A): ONE definition, ONE module instance
# (S5a step 4, 1.2 / 1.3). The local names stay; test_formhp_pf2b_compute_1cat_1110 pins that they ARE the shared objects.
# =====================================================================================================================================
ARG_MAGIC, ARG_VERSION, ARG_MAX_REQS = _PG.ARG_MAGIC, _PG.ARG_VERSION, _PG.ARG_MAX_REQS
F_LAST_OF_PASS, F_LAST_OF_EPISODE = _PG.F_LAST_OF_PASS, _PG.F_LAST_OF_EPISODE
_HDR, _SEG, ARG_BYTES, SLOT_ALIGN = _PG._HDR, _PG._SEG, _PG.ARG_BYTES, _PG.SLOT_ALIGN
FR_DATA, FR_PACKET, FR_TILE = _FR.DATA, _FR.PACKET, _FR.TILE
KIND_PF2B = _FR.KIND_PF2B
BULK_CHUNK = 16 << 20          # the bulk lane's piece (two framed slots in the stage window)
framed_bytes = _FR.framed_bytes
frame_salt = _FR.salt
frame_round = _FR.frame_round
BULK_SALT = frame_salt(0, 0xB0)

# ---- A5 (REAL_RUNNER, BINDING 09.11.): K1 segment index = index in the PADDED list of formhp_pf2b_exec.link_segments; K2 credit bands 4 x 16:
# hand = li, kv = 16 + li, aux = 32 + li, state (in and out) = 48 + li; li >= 16 is refused. IMPORTED (S5a step 4, 1.4) from formhp_pf2b_exec /
# formhp_pf2b_boot; the local names stay and the refusals stay StageRefused (the shared functions raise ValueError).
HOST_CARD = _EX.HOST
CREDIT_STRIDE = _BT.CREDIT_STRIDE
BAND_SIZE = _EX.BAND_SIZE
CREDIT_BLOCKS = 4 * BAND_SIZE                       # the V100's own credit area: the four link bands (the host's has the bulk band too)
CREDIT_AREA = CREDIT_BLOCKS * CREDIT_STRIDE
HAND_BAND, KV_BAND, AUX_BAND, STATE_BAND = _EX.HAND_BAND, _EX.KV_BAND, _EX.AUX_BAND, _EX.STATE_BAND
CREDIT_BANDS = {"hand": HAND_BAND, "kv": KV_BAND, "aux": AUX_BAND, "state": STATE_BAND}


def credit_index(kind: str, li: int) -> int:
    """formhp_pf2b_exec.credit_index (K2) with the stage's refusal type."""
    try:
        return _EX.credit_index(kind, li)
    except ValueError as exc:
        raise StageRefused(f"{exc} -- refused before ARM (K2)") from None


def credit_offset(kind: str, li: int) -> int:
    return credit_index(kind, li) * CREDIT_STRIDE


#: the HOST's (TP) credit region: the four bands + BULK_BAND (64 + li) for the V100 bulk lane's credits (formhp_pf2b_boot)
BULK_BAND = _BT.BULK_BAND
HOST_CREDIT_BLOCKS = _BT.CREDIT_BLOCKS


def bulk_credit_offset(li: int) -> int:
    try:
        return _BT.bulk_credit_offset(li)
    except ValueError as exc:
        raise StageRefused(str(exc)) from None


#: A10: the AUX link's frame salt kind (formhp_pf2b_frame): the hand salt and the aux salt of the same (li, sender) differ
KIND_AUX = _FR.KIND_AUX
aux_salt = _FR.aux_salt


def link_segments(segments: Sequence[Tuple[str, int, int]], host: str = HOST_CARD) -> Tuple[List[Tuple[str, int, int]], int]:
    """formhp_pf2b_exec.link_segments (K1) with the stage's refusal type."""
    try:
        return _EX.link_segments(segments, host)
    except ValueError as exc:
        raise StageRefused(str(exc)) from None


Seg = _PG.ReqSeg                 # formhp_pf2b_program.ReqSeg / ArgBlock / HandoffLayout: the very objects (S5a step 4, 1.3)
Block = _PG.ArgBlock
Layout = _PG.HandoffLayout


def layout_from_dict(d: Mapping[str, Any]) -> Layout:
    """The spec's ``layout`` mapping -> the shared HandoffLayout (defaults as the spec always had them)."""
    return Layout(width=int(d["width"]), depth=int(d.get("depth", 2)), hc_row_bytes=int(d.get("hc_row_bytes", 4 * 2560 * 2)),
                  ple_row_bytes=int(d.get("ple_row_bytes", 0)), ids_row_bytes=int(d.get("ids_row_bytes", 4)), framed=bool(d.get("framed", False)))


#: Rev. 9/10 (Fix A): a receiver that sees remote posted writes UNORDERED (3080: writes_ordering NONE, no flush; V100) gets every hand-off
#: FRAMED, whoever writes; the 5090 orders them (OWNER) and gets them plain. Never setpci / relaxed ordering.
RECEIVER_FRAMED = {"5090": False, "3080": True, "v100": True}


def framed_for(receiver: str) -> bool:
    try:
        return RECEIVER_FRAMED[str(receiver).lower()]
    except KeyError:
        raise StageRefused(f"hand-off receiver {receiver!r}: one of {sorted(RECEIVER_FRAMED)}") from None


#: formhp_pf2b_link._framed_payload: [argument block | HC rows | ids]; ``arg`` = bytes OR the block's argument bytes already on the card (the stage's Meta view)
framed_payload = _LK._framed_payload


# =====================================================================================================================================
# model geometry, parts, weights (the NF checkpoint: Qwen3.8-Flash-Next text config; same numbers as the graph bench's G)
# =====================================================================================================================================
G = dict(hidden=2560, hq=24, hkv=2, head_dim=256, attn_qkv_out=13312, attn_o_in=6144, idx_heads=4, idx_dim=128, idx_qk_out=640,
         idx_budget=2048, idx_ratio=4, topk_cols=2051, gdn_hk=16, gdn_hv=48, gdn_dk=128, gdn_dv=128, gdn_qkvz=16384, gdn_qkv=10240,
         gdn_z=6144, gdn_ba=96, gdn_out_in=6144, conv_w=4, shared_inter=640, router_out=512, top_k=10, hc_count=4, hc_dim=10240,
         hc_lowrank=320, hc_pad=12, rms_eps=1e-6, rotary_dim=64, kv_page=64, head_group=6)
#: formhp-pf2b-v100gate-1126 (268): the GDN layer's gated RMSNorm multiplies its normed rows by a GATE of z -- which one is the MODEL's
#: ``output_gate_type`` (models/qwen3_5.py: ``RMSNormGated(..., activation=self.output_gate_type)``), NOT the norm kernel's default. The NF
#: checkpoint (config.json text_config, the source of ``G`` above; the wheel's own qwen4_exp/config.py default too): "sigmoid" = norm(x) * sigmoid(z).
#: The stage called the wheel's ``rmsnorm_fn`` with ``activation="swish"`` (= norm(x) * z * sigmoid(z), the kernel's default) from its first day:
#: every GDN layer on a V100 answered a different vector (number probe Z1D60: ``normed`` rel 3.7 against a 3080 on the same prompt; the needle
#: chain 17-92 of 96 marks wrong with a V100 stage in the cut, 0 without). The host TELLS the gate (formhp_pf2b_boot.model_facts_of: the live
#: module's ``linear_attn.norm.activation``) in the boot spec and in the offer (``model``); not told = the checkpoint's value below, named.
GDN_GATES = ("sigmoid", "swish", "silu")
GDN_GATE_DEFAULT = "sigmoid"
#: what the stage's own parts IMPLEMENT of the model's other conventions (``shared`` / conv: silu; ``router``: top-k weights renormalised); a model
#: that says otherwise is REFUSED by name (StageSpec.from_dict) -- never computed differently in silence
STAGE_HIDDEN_ACT = "silu"
STAGE_NORM_TOPK_PROB = True


def model_facts_checked(model: Optional[Mapping[str, Any]], g: Mapping[str, Any]) -> Tuple[str, str]:
    """(the GDN gate the stage's norm kernel gets, where it came from "told" / "default") for the spec's ``model`` facts; raises StageRefused
    by name for a gate the kernel does not know and for a convention the stage's parts do not implement."""
    m = dict(model or {})
    told = m.get("gdn_gate")
    gate = str(told if told else GDN_GATE_DEFAULT).lower()
    if gate not in GDN_GATES:
        raise StageRefused(f"model.gdn_gate {gate!r}: the wheel's gated norm knows {GDN_GATES} only")
    act = m.get("hidden_act")
    if act is not None and str(act).lower() not in (STAGE_HIDDEN_ACT, "swish"):
        raise StageRefused(f"model.hidden_act {act!r}: the stage's conv / shared-expert parts implement {STAGE_HIDDEN_ACT!r} only")
    ntp = m.get("norm_topk_prob")
    if ntp is not None and bool(ntp) != STAGE_NORM_TOPK_PROB:
        raise StageRefused(f"model.norm_topk_prob {ntp!r}: the stage's router part renormalises the top-k weights (norm_topk_prob True) only")
    eps = m.get("rms_norm_eps")
    if eps is not None and abs(float(eps) - float(g["rms_eps"])) > 1e-9 * max(1.0, abs(float(g["rms_eps"]))) + 1e-12:
        raise StageRefused(f"model.rms_norm_eps {eps!r}: the stage's geometry says {g['rms_eps']!r}")
    return gate, ("told" if told else "default")


#: the layers of the V100 graph bench -- every one of them is a part of the stage's layer (pinned by the test)
BENCH_PARTS = {
    "gdn": ("gemm.gdn_qkvz", "gemm.gdn_ba", "gdn.conv", "gdn.gating", "gdn.chunk", "gdn.norm", "gemm.gdn_out",
            "dense.hc_attn", "dense.hc_mlp", "dense.shared", "dense.router"),
    "qsa": ("gemm.qkv", "gemm.idx_proj", "idx.select", "qsa.rows.std", "gemm.o_proj", "dense.hc_attn", "dense.hc_mlp", "dense.shared",
            "dense.router"),
}
#: the stage's layer program in execution order = the wheel's Qwen4ExpDecoderLayer.forward (attn HC mix / combine_and_mix -> block -> mlp HC
#: combine_and_mix -> MoE) with the bench parts plus the glue a stage needs (state slots, KV append, the routed experts' place)
STAGE_PARTS = {
    "gdn": ("dense.hc_attn", "gemm.gdn_qkvz", "gemm.gdn_ba", "gdn.conv", "gdn.gating", "gdn.state_in", "gdn.chunk", "gdn.state_out",
            "gdn.norm", "gemm.gdn_out", "dense.hc_mlp", "dense.router", "dense.shared", "moe.routed", "moe.combine"),
    "qsa": ("dense.hc_attn", "gemm.qkv", "qsa.qk_norm_rope", "gemm.idx_proj", "idx.q_norm_rope", "qsa.kv_append", "idx.select", "qsa.rows.std",
            "qsa.gate",
            "gemm.o_proj", "dense.hc_mlp", "dense.router", "dense.shared", "moe.routed", "moe.combine"),
}
HEAD_PART, TAIL_PART, AUX_PART = "stage.hc_in", "stage.hc_out", "stage.aux"


def aux_buffer(a: "Acts", n_aux: int, g: Mapping[str, int]) -> torch.Tensor:
    """The static aux capture of one width: bf16 [n_aux, W, hidden] (A4 payload order: capture layers ascending)."""
    buf = getattr(a, "aux", None)
    if buf is None or buf.shape[0] != n_aux:
        a.aux = buf = torch.zeros(n_aux, a.W, g["hidden"], dtype=torch.bfloat16, device=a.x_in.device)
    return buf


def byte_layout(nbytes: int, *, depth: int = 2, framed: bool = False) -> Layout:
    """formhp_pf2b_exec.byte_layout with the stage's refusal type."""
    try:
        return _EX.byte_layout(nbytes, depth=depth, framed=framed)
    except ValueError as exc:
        raise StageRefused(str(exc)) from None


#: what this stage computes by an assumption the coherence test against the host layer (REAL_RUNNER's card test) must confirm -- printed in
#: the ON line, never hidden
SEMANTIC_ASSUMPTIONS = (
    "qsa.qk_norm_rope: per-head RMSNorm with the host's EFFECTIVE weight (y = x*rsqrt(mean x^2+eps)*w), neox RoPE on the first rotary_dim dims",
    "idx (wheel qsa_pre_indexer, the sm70 route; torch F4 rebuild only if the module is missing, named in idx_prep=): q/k Gemma-norm with the RAW w "
    "(kernel adds 1; w = table - 1), mean fp32 of the group's 4 raw keys -> fp16 -> norm -> neox RoPE on 64 dims at the group's FIRST position (1D "
    "positions, plain rope_theta: text-only, request end <= the staged-YaRN stage-1 limit, else QSA_REFUSED), stored at the cell pos // 4 (the kernel "
    "writes at the group's LAST row); the last min(len, 4) raw keys per request go to the per-slot ring -- the ring tail does NOT reach the host yet "
    "(pf2b_qsa_ks not on the wire: ks_pending, the host closes an open end group from a stale ring)",
    "aux: the DFLASH capture = mean over the hc streams of the COMPLETED layer stream (qwen4_exp.dflash_completed_layer_capture: unflatten + "
    "mean(-2)); 'completed' = the pending MLP combine applied with the wheel's hc_combine",
    "moe.routed: the routed experts come from the owner channel (REAL_RUNNER); 'zero' only for purpose=devtest",
    "wire: HC rows bf16 on the wire, fp16 on the V100 (cast at land / send)",
)


def weight_table(kind: str, g: Mapping[str, int] = G) -> List[Tuple[str, Tuple[int, ...], torch.dtype]]:
    """(name, shape, dtype) of one layer's dense weights as the stage USES them (in place): fp16, fused in the order named here -- the host
    de-interleaves its fused checkpoint layouts (in_proj_qkvz grouping, q/gate per head) and casts / dequantizes to fp16 BEFORE the bulk."""
    down = g["hc_lowrank"] + g["hc_count"] + g["hc_pad"]
    common = [("hc_attn.down", (down, g["hc_dim"]), torch.float16), ("hc_attn.up", (g["hc_dim"], g["hc_lowrank"]), torch.float16),
              ("hc_attn.norm", (g["hc_dim"],), torch.float16),
              ("hc_mlp.down", (down, g["hc_dim"]), torch.float16), ("hc_mlp.up", (g["hc_dim"], g["hc_lowrank"]), torch.float16),
              ("hc_mlp.norm", (g["hc_dim"],), torch.float16),
              ("router", (g["router_out"], g["hidden"]), torch.float16),
              ("shared.gate_up", (2 * g["shared_inter"], g["hidden"]), torch.float16), ("shared.down", (g["hidden"], g["shared_inter"]), torch.float16),
              ("shared.expert_gate", (1, g["hidden"]), torch.float16)]
    if kind == "gdn":
        return [("gdn.qkvz", (g["gdn_qkvz"], g["hidden"]), torch.float16),       # rows [q | k | v | z]
                ("gdn.ba", (g["gdn_ba"], g["hidden"]), torch.float16),           # rows [b | a]
                ("gdn.conv", (g["gdn_qkv"], g["conv_w"]), torch.float16),
                ("gdn.A_log", (g["gdn_hv"],), torch.float32), ("gdn.dt_bias", (g["gdn_hv"],), torch.float16),
                ("gdn.norm", (g["gdn_dv"],), torch.float16),
                ("gdn.out", (g["hidden"], g["gdn_out_in"]), torch.float16)] + common
    if kind == "qsa":
        return [("qsa.qkv", (g["attn_qkv_out"], g["hidden"]), torch.float16),   # rows [q (24x256) | gate (24x256) | k (2x256) | v (2x256)]
                ("qsa.q_norm", (g["head_dim"],), torch.float16), ("qsa.k_norm", (g["head_dim"],), torch.float16),
                ("qsa.idx", (g["idx_qk_out"], g["hidden"]), torch.float16),      # rows [idx q (4x128) | idx k (128)]
                ("qsa.idx_q_norm", (g["idx_dim"],), torch.float16), ("qsa.idx_k_norm", (g["idx_dim"],), torch.float16),   # F4: effective 1 + w
                ("qsa.o", (g["hidden"], g["attn_o_in"]), torch.float16)] + common
    raise StageRefused(f"layer kind {kind!r}: gdn or qsa")


def _nbytes(shape, dtype) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n * torch.empty(0, dtype=dtype).element_size()


# ---- KV in the HOME format int8_g64 (decision 09.11.: stored is ONLY int8_g64; the V100 dequantizes it losslessly to its fp16 cache and
# quantizes its new cells with EXACTLY the host's formula): formhp_pf2b / formhp_kvint8's geometry and quantize_rows are IMPORTED (S5a step 4, 1.5).
# The dequantizer stays local: its fp16 cast CLAMPS (L1, the cache is fp16; the host's returns inf past 65504) -- the one V100-specific difference.
KV_GROUP = _KV.GROUP
KV_CODE_MAX = _KV.CODE_MAX
KV_F16_MAX = _KV.F16_MAX


def kv_int8_row_bytes(kv_heads: int, head_dim: int) -> int:
    """formhp_kvint8.geometry(...).row_bytes: one packed K (or V) row = int8 codes + one fp16 scale per 64 values (528 B at 2 x 256)."""
    try:
        return int(_KV.geometry(kv_heads, head_dim).row_bytes)
    except ValueError as exc:
        raise StageRefused(str(exc)) from None


kv_quantize_rows = _KV.quantize_rows


def kv_dequantize_rows(packed: torch.Tensor, kv_heads: int, head_dim: int, dtype=torch.float16) -> torch.Tensor:
    """Packed ``[N, row_bytes]`` uint8 -> ``[N, kv_heads, head_dim]`` ``code * scale`` (fp32 math as formhp_kvint8.dequantize_rows), cast to ``dtype``;
    the fp16 cast is clamped (L1)."""
    v = _KV.dequantize_rows(packed, kv_heads, head_dim)
    if dtype == torch.float16:
        v = v.clamp(-KV_F16_MAX, KV_F16_MAX)
    return v.to(dtype)


#: KV row of one QSA layer on the wire (KV_IN / KV_OUT): [K int8_g64 (528 B) | V int8_g64 (528 B) | idx key fp16 (128 x 2 B)]
def kv_row_bytes(g: Mapping[str, int] = G) -> int:
    return 2 * kv_int8_row_bytes(g["hkv"], g["head_dim"]) + 2 * g["idx_dim"]


#: GDN state record of one (layer, request) on the wire (STATE_IN / STATE_OUT): [ssm fp32 (Hv x V x K) | conv fp16 (qkv x (w-1))]
def state_rec_bytes(g: Mapping[str, int] = G) -> int:
    return 4 * g["gdn_hv"] * g["gdn_dv"] * g["gdn_dk"] + 2 * g["gdn_qkv"] * (g["conv_w"] - 1)


# =====================================================================================================================================
# the spec the host hands the stage (plan acceptance)
# =====================================================================================================================================
@dataclasses.dataclass
class LinkSpec:
    layout: Layout
    peer: str                       # the other end's card kind ("5090" / "3080" / "v100")
    salt: int
    region: Optional[Dict[str, Any]] = None   # IN: the upstream's CREDIT window (HostRegion spec); OUT: the downstream's INBOX window
    offset: int = 0                 # OUT: byte offset of the inbox (HandoffLayout) inside ``region``; IN: of the credit words inside ``region``
    last: bool = False              # OUT: this stage is the last (only the logit rows of finished requests go)


@dataclasses.dataclass
class StageSpec:
    episode: int
    rank: int
    card: str
    layers: Tuple[int, int]
    kinds: Tuple[str, ...]
    shapes: Tuple[Tuple[int, int], ...]   # (width, nreq) captured at acceptance
    reqs: Tuple[Tuple[int, int, int], ...]   # (req ordinal, prefix tokens before the episode, tokens in the episode)
    max_seq: int
    rope_theta: float
    inbox: Optional[LinkSpec]
    out: Optional[LinkSpec]
    moe: str = "owners"
    purpose: str = "serve"
    weights: str = "bulk"
    wire_dtype: torch.dtype = torch.bfloat16
    # A4 / F5 byte links (formhp_pf2b_exec.byte_layout over the route's bytes): KV_OUT per block, STATE_OUT per request per pass (OUT:
    # {"region", "offset", "nbytes", "framed", "salt"}), STATE_IN + KV_IN per request at its first appearance (IN: {"offset" in THIS window,
    # "nbytes", "framed", "salt", "credit_region"})
    kv_link: Optional[Dict[str, Any]] = None
    state_out_link: Optional[Dict[str, Any]] = None
    state_in_link: Optional[Dict[str, Any]] = None
    input_embed: bool = False                   # the FIRST remote segment: the input link carries embedding rows [rows, hidden] (A4)
    bulk_lane_at_end: bool = False              # F-C3 1: the bulk lane(s) end the offered window (lane(j) = size - (j + 1) * lane_bytes)
    bulk_credit: Optional[Dict[str, Any]] = None  # {"region": spec, "offset": int} -- the HOST's window the stage credits bulk chunks into
    li: int = 1                                 # K1: this segment's index in the PADDED link list (hand in = li, hand out = li + 1)
    inbox_offset: int = CREDIT_AREA             # the inbox (HandoffLayout) inside this card's window, behind the credit blocks
    aux: Optional[Dict[str, Any]] = None        # A4 DFLASH aux link: {"layers": [...], "region", "offset", "nbytes", "framed", "depth"}
    #: S2 (review to 02ce9066af): the REGION-MODEL credit layout. {"hand_out": ref, "kv": ref, "state_out": ref, "aux": ref} = the card's OWN credit block of each
    #: outgoing link (the credit view of BootWindows: ONE 64 B block, the receiver writes its consumed words into it), waited on at ``consumed_flag(k)`` from the BLOCK START.
    #: None = the legacy single-window layout (credit blocks at ``credit_offset`` inside the card's own window: devtests / relay), unchanged.
    credit_wait: Optional[Dict[str, Any]] = None
    #: S4 (review to 02ce9066af): the REGION-MODEL bulk lane. The dense-weight lane is its own part of the card's episode region ("bulk", formhp_pf2b_epreg: one lane per V100 segment,
    #: ``lane(j) = j x lane_size()``, the host writes it through ``Route("bulk", host, rank, ..., j x lane)``): a ref to the card's OWN bulk part. None = the legacy layout (lane at the END of
    #: the one inbox window, ``bulk_lane_at_end``), unchanged.
    bulk_window: Optional[Dict[str, Any]] = None
    qsa_text_only: Optional[bool] = None        # ARM cell H_QSA (None = not told); False = the episode has image / mRoPE positions
    rope_stage1_max: int = 0                    # ARM cell H_QSA: staged-YaRN stage-1 limit in tokens (0 = none); QSA only while max_seq <= it
    rope_stage: int = 1                         # (403) ARM cell -9 word 5: the episode's staged-YaRN stage (1 = the original context)
    #: (406) ARM cells -17 / -18: the ANGLES of that stage -- the host's inverse frequencies (rotary_dim / 2 fp32 values) and its YaRN attention scale
    #: (``StagedYaRNMRotaryEmbedding._stage_inv_freq(f)`` / ``_stage_mscale(f)``). () = not sent: stage 1 computes the plain ``rope_theta`` RoPE as
    #: before; a stage > 1 WITHOUT them is refused by name (``qsa_refusal``), with them the QSA layers compute the stage's RoPE.
    rope_inv: Tuple[float, ...] = ()
    rope_mscale: float = 1.0
    prefix0: int = 0                            # ARM: the episode's initial prefix (the planner's pre0: the KV_IN receive buffer is sized after it)
    rest_tokens: int = 0                        # ARM: the episode's tokens (max_seq - rest_tokens = the largest request prefix)
    wait_s: float = 30.0
    #: (268) the GDN gated norm's gate (the model's ``output_gate_type``; baked into the boot capture) + "told" / "default" (the host's ``model`` facts)
    gdn_gate: str = GDN_GATE_DEFAULT
    gdn_gate_src: str = "default"
    g: Dict[str, Any] = dataclasses.field(default_factory=lambda: dict(G))

    @property
    def nslots(self) -> int:
        return len(self.reqs)

    @property
    def prefix_end(self) -> int:
        """The episode's END position (the planner's ``prefix_end``): what ARM states (``max_seq`` of a spec built from an ARM = max(max_ctx,
        rest_tokens + prefix0) -- the episode's own extent, NEVER the model's maximum length). Sizes the RoPE table and the KV hold."""
        return max(int(self.max_seq), int(self.prefix0) + int(self.rest_tokens), 1)

    @property
    def kv_in_prefix(self) -> int:
        """The largest request prefix the KV_IN receive buffer has to hold: the planner's pre0, or (max_seq - rest_tokens) when a request's own
        prefix is larger than the episode's initial one."""
        return max(int(self.prefix0), int(self.max_seq) - int(self.rest_tokens)) if self.rest_tokens else int(self.prefix0)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StageSpec":
        if d.get("schema") != SCHEMA or int(d.get("version", 0)) != VERSION:
            raise StageRefused(f"spec schema {d.get('schema')!r} v{d.get('version')}: expected {SCHEMA} v{VERSION}")
        purpose = str(d.get("purpose", "serve"))
        if purpose not in ("serve", "devtest", "relay"):
            raise StageRefused(f"purpose {purpose!r}: serve, devtest or relay (the realstage5 file relay)")
        l0, l1 = (int(x) for x in d["layers"])
        kinds = tuple(str(k) for k in d["kinds"])
        if not (0 <= l0 < l1) or len(kinds) != l1 - l0 or any(k not in STAGE_PARTS for k in kinds):
            raise StageRefused(f"layers [{l0},{l1}) with kinds {kinds}: one kind (gdn / qsa) per layer")
        ple = {int(x) for x in d.get("ple_layers", ())} if str(d.get("card", "")).startswith("v100") else set()
        # the PLE port is a property of the V100 seat (no PLE port on sm70): a CUDA stage keeps its PLE layer, the V100 range must not hold one
        hit = sorted(ple & set(range(l0, l1)))
        if hit:
            raise StageRefused(f"layers {hit} carry a PLE layer; the V100 stage has no PLE port (the planner keeps PLE layers off the V100)")
        g = dict(G)
        g.update({k: v for k, v in dict(d.get("geometry", {})).items() if k in G})
        gate, gate_src = model_facts_checked(d.get("model"), g)      # (268) named refusals for what the stage's parts do not implement
        shapes = tuple(sorted({(int(w), int(n)) for w, n in d["shapes"]}))
        for w, n in shapes:
            if w <= 0 or not (1 <= n <= ARG_MAX_REQS) or n > w:
                raise StageRefused(f"shape (width {w}, requests {n})")
        reqs = tuple((int(r), int(p), int(t)) for r, p, t in d["reqs"])
        if not reqs or len({r for r, _, _ in reqs}) != len(reqs):
            raise StageRefused(f"reqs {reqs}: distinct request ordinals")
        moe = str(d.get("moe", "owners"))
        if moe not in ("owners", "zero", "local") or (moe == "zero" and purpose != "devtest") or (moe == "local" and purpose != "relay"):
            raise StageRefused(f"moe {moe!r}: 'owners' (the routed experts through the owner channel); 'zero' only for purpose=devtest; "
                               "'local' (all experts of the segment on this card) only for purpose=relay")
        weights = str(d.get("weights", "bulk"))
        if weights not in ("bulk", "random", "relay") or (weights == "random" and purpose != "devtest") or (weights == "relay" and purpose != "relay"):
            raise StageRefused(f"weights {weights!r}: 'bulk' (fp16 from the host); 'random' only for purpose=devtest; 'relay' only for purpose=relay")

        def link(key: str) -> Optional[LinkSpec]:
            x = d.get(key)
            if x is None:
                return None
            L = layout_from_dict(x["layout"])
            if L.ple_row_bytes:
                raise StageRefused(f"{key}: PLE rows on the hand-off are not carried by the V100 stage (ple_row_bytes {L.ple_row_bytes})")
            peer = str(x["peer"]).lower()
            recv = "v100" if key == "inbox" else peer
            want = framed_for(recv)
            if L.framed != want:
                raise StageRefused(f"{key}: hand-off into a {recv} must be {'FRAMED (Fix A)' if want else 'plain'} -- the layout says "
                                   f"framed={L.framed}")
            return LinkSpec(layout=L, peer=peer, salt=int(x.get("salt", 0)), region=x.get("region"), offset=int(x.get("offset", 0)),
                            last=bool(x.get("last", False)))

        inbox, out = link("inbox"), link("out")
        if inbox is None and purpose not in ("devtest", "relay"):
            raise StageRefused("inbox missing: a serving V100 stage always receives its HC rows (the first stage from the 5090)")
        for lk, nm in ((inbox, "inbox"), (out, "out")):
            if lk is not None and any(w > lk.layout.width for w, _ in shapes):
                raise StageRefused(f"{nm}: a planned width exceeds the inbox width {lk.layout.width}")
        if out is not None and out.region is None:
            raise StageRefused("out: the downstream inbox region is missing")
        wd = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(str(d.get("wire_dtype", "bf16")))
        if wd is None:
            raise StageRefused(f"wire_dtype {d.get('wire_dtype')!r}: bf16 or fp16")
        return cls(episode=int(d["episode"]), rank=int(d.get("rank", 0)), card=str(d.get("card", "v100")), layers=(l0, l1), kinds=kinds,
                   shapes=shapes, reqs=reqs, max_seq=int(d.get("max_seq", max(p + t for _, p, t in reqs))), rope_theta=float(d["rope_theta"]),
                   inbox=inbox, out=out, moe=moe, purpose=purpose, weights=weights, wire_dtype=wd, kv_link=d.get("kv_link"),
                   state_out_link=d.get("state_out_link"), state_in_link=d.get("state_in_link"), input_embed=bool(d.get("input_embed", False)),
                   bulk_lane_at_end=bool(d.get("bulk_lane_at_end", False)), wait_s=float(d.get("wait_s", 30.0)), g=g,
                   bulk_credit=d.get("bulk_credit"), li=int(d.get("li", 1)), inbox_offset=int(d.get("inbox_offset", CREDIT_AREA)),
                   aux=d.get("aux"), qsa_text_only=(None if (d.get("qsa") or {}).get("text_only") is None else bool(d["qsa"]["text_only"])),
                   rope_stage1_max=int((d.get("qsa") or {}).get("rope_stage1_max", 0) or 0),
                   rope_stage=max(1, int((d.get("qsa") or {}).get("rope_stage", 1) or 1)), prefix0=int(d.get("prefix0", 0) or 0),
                   rope_inv=tuple(float(x) for x in ((d.get("qsa") or {}).get("rope_inv") or ())),
                   rope_mscale=float((d.get("qsa") or {}).get("rope_mscale", 1.0) or 1.0),
                   rest_tokens=int(d.get("rest_tokens", 0) or 0), credit_wait=d.get("credit_wait"),
                   bulk_window=d.get("bulk_window"), gdn_gate=gate, gdn_gate_src=gate_src)._checked()

    def _checked(self) -> "StageSpec":
        for kind, li in (("hand", self.li), ("hand", self.li + 1), ("kv", self.li), ("state", self.li), ("aux", self.li)):
            credit_index(kind, li)                    # K2: li + 1 < 16 (the hand-out link), named refusal otherwise
        # layout note (step B): the BOOT-era floor "inbox >= CREDIT_AREA" assumed the card's OWN pinned window with the credit blocks inside it.
        # Today's BOOT keeps the credits in their own region (formhp_pf2b_boot.capacity_specs: a separate "credit" kind; BootWindows.credit_view),
        # the hand region is inboxes only (formhp_pf2b_regions: side by side per card, from 0) -- so the inbox offset is window-relative from the
        # route's offset. What still binds is the 16 B alignment the hand-off layout reads at.
        if self.inbox_offset % 16:
            raise StageRefused(f"inbox offset {self.inbox_offset}: not 16 B aligned")
        if self.aux is not None:
            for k in ("layers", "region", "offset", "nbytes"):
                if k not in self.aux:
                    raise StageRefused(f"aux: {k!r} missing")
            if not set(int(x) for x in self.aux["layers"]) <= set(range(*self.layers)):
                raise StageRefused(f"aux layers {self.aux['layers']} outside [{self.layers[0]},{self.layers[1]})")
        return self

    def qsa_refusal(self) -> Optional[Tuple[str, str]]:
        """Design section 6 R-D: (reason, text) when this segment holds QSA layers and the V100 cannot compute them CORRECTLY, else None. The V100 has
        no staged-YaRN port (plain ``rope_theta`` RoPE, right up to the stage-1 limit only) and no mRoPE (1D positions): a QSA segment of an episode
        that ends beyond the limit, or that carries image positions, is REFUSED BY NAME at the ARM (the host then runs the episode without V100 QSA --
        no request is ever rejected). GDN layers are free. An ARM without the H_QSA cell (older host) states neither: accepted as before."""
        if "qsa" not in self.kinds:
            return None
        if self.qsa_text_only is False:
            return "mrope", ("QSA layers on a V100 with non-text (image / mRoPE) positions in the episode: the V100 stage computes 1D positions only")
        st = max(1, int(self.rope_stage))
        if st > 1:
            # (406) by STAGE ((403): the re-prefill at a crossing is at most the stage-1 limit long and stage 2 all the same). The stage's RoPE needs the
            # host's angles: with them the QSA layers compute it (``stage_rope``), without them (an older host, the port switched off) refused by name.
            half = int(self.g.get("rotary_dim", 0)) // 2
            if not self.rope_inv:
                return "yarn", (f"QSA layers in an episode of staged-YaRN stage {st}: the ARM carries no angles for the stage (cells -17 / -18) -- "
                                "the V100 computes the plain RoPE of stage 1 only")
            if len(self.rope_inv) != half:
                return "yarn", (f"QSA layers in an episode of staged-YaRN stage {st}: the ARM carries {len(self.rope_inv)} angles, the layer's "
                                f"rotary_dim {2 * half} needs {half}")
        lim = int(self.rope_stage1_max) * st          # a stage f block holds positions below stage-1 limit x f (yarn_staged)
        if self.rope_stage1_max and int(self.max_seq) > lim:
            return "yarn", (f"QSA layers with request end {int(self.max_seq)} > {lim} (rope_stage1_max {int(self.rope_stage1_max)} x staged-YaRN "
                            f"stage {st}): beyond the stage's positions")
        return None

    def bulk_plan(self) -> Dict[str, Any]:
        """Offsets inside the bulk PAYLOAD (before framing): the WEIGHTS only (F-C3 4: STATE_IN / KV_IN go over the state routes, A4), per
        layer ascending, entries in weight_table order, each at a 256 B aligned offset (= formhp_pf2b_v100w's layout)."""
        off = 0
        w: Dict[str, Tuple[int, Tuple[int, ...], str]] = {}
        if self.weights == "bulk":
            for l, kind in zip(range(*self.layers), self.kinds):
                for name, shape, dt in weight_table(kind, self.g):
                    off = _al(off, 256)
                    w[f"{l}/{name}"] = (off, shape, str(dt).replace("torch.", ""))
                    off += _nbytes(shape, dt)
        return {"weights": w, "payload_bytes": _al(off, 16)}


PF_MAX_BLOCKS = 128            # blocks per pass the metadata ring holds ((339): a pass carries up to 128 blocks; an image is ~0.11 MiB of pinned host memory)


@dataclasses.dataclass
class Manifest:
    seq: int                         # 1-based pass sequence of the episode on this stage
    episode: int
    flags: int
    blocks: Tuple[Block, ...]
    out_rows: Tuple[Optional[Tuple[int, ...]], ...]   # per block: rows to send (None = all rows; () = none)


# =====================================================================================================================================
# device operations (injectable: ``CudaOps`` on the V100; the tests drive the same stage with a CPU form)
# =====================================================================================================================================
def _load_by_path(name: str, path: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_program():
    """formhp_pf2b_program: the normal import (one module instance, S5a step 4)."""
    return _PG


def load_frame():
    """formhp_pf2b_frame: the normal import (one module instance)."""
    return _FR


#: the wheel's fused Vor-Indexer (1Cat vLLM wheel, Apache-2.0): q Gemma-norm + RoPE, group mean -> fp16 -> k Gemma-norm -> RoPE at the first position
#: -> cell store, raw-key ring. It imports torch and ``vllm.triton_utils`` only (the stub of attnbench_v100.install_stubs); NOT flliper.
PRE_INDEXER_MODULE = "vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer"


def pre_indexer_assumptions(g: Mapping[str, Any]) -> Optional[str]:
    """Why the wheel pre-indexer cannot serve this geometry (None = it can): neox RoPE on exactly half the head dim, a power-of-two ratio > 1."""
    R, D, rd = int(g["idx_ratio"]), int(g["idx_dim"]), int(g["rotary_dim"])
    if rd * 2 != D:
        return f"rotary_dim {rd} * 2 != idx_dim {D} (the kernel rotates D / 2 dims)"
    if R < 2 or R & (R - 1):
        return f"idx_ratio {R} is not a power of two > 1"
    if D not in (64, 128, 256):
        return f"idx_dim {D} not in (64, 128, 256)"
    return None


def load_pre_indexer(g: Mapping[str, Any]) -> Tuple[Optional[Callable[..., None]], str]:
    """(qsa_pre_indexer | None, why not). The caller has installed the wheel stubs (load_native_ops). A missing / unusable module is NAMED and
    answered by the torch F4 form (``compress_group_keys``); it is never a silent fallback."""
    why = pre_indexer_assumptions(g)
    if why is not None:
        return None, why
    try:
        import importlib

        return importlib.import_module(PRE_INDEXER_MODULE).qsa_pre_indexer, ""
    except Exception as exc:  # noqa: BLE001 -- named
        return None, f"{PRE_INDEXER_MODULE}: {type(exc).__name__}: {exc}"[:200]


def _d1_fixed() -> bool:
    """A FACT of the code (not a switch): the scratch request's indexer cells wrap inside their one page (D1) -- group_store_locs takes ``wrap`` and
    Pages has ``icell``."""
    import inspect

    return "wrap" in inspect.signature(group_store_locs).parameters and hasattr(Pages, "icell")


def prewarm_pre_indexer(pre: Callable[..., None], dev: Any, g: Mapping[str, Any] = G) -> Dict[str, float]:
    """J1: run the wheel pre-indexer once for EACH Triton specialisation it has (the wheel tiles q 2x2 up to 4096 rows, 2x4 above) so no JIT compile happens inside an
    ARM's capture or a pass. The call is made on a REAL :class:`Meta` (its 16-byte aligned views, the very argument kinds the stage passes -- Triton specialises pointers on
    16-byte alignment, a differently aligned warm-up would leave the compile to the first ARM, D-J1a) and the stage's own buffers' shapes. It waits on its OWN side
    stream (never a device-wide sync against an armed spin) and gives its buffers back (cache emptied) -- run at service start, in a quiet moment.
    -> {"small": ms, "large": ms}: the compile time of that variant, 0.0 on a Triton cache HIT (a first call under JIT_MISS_MS, C8)."""
    out: Dict[str, float] = {}
    nih, idd, R, rd = g["idx_heads"], g["idx_dim"], g["idx_ratio"], g["rotary_dim"]
    cuda = getattr(dev, "type", "") == "cuda"
    side = torch.cuda.Stream(dev) if cuda else None
    for name, W in (("small", 64), ("large", 4100)):
        t0 = time.perf_counter()
        with (torch.cuda.stream(side) if cuda else contextlib.nullcontext()):
            pages = Pages([(0, 0, W)], g)
            m = Meta(W, 1, ppr=pages.ppr, ippr=pages.ippr, dev=dev, pin=False, ring=1)
            m.load(m.prime_image(pages))
            mv = m.v
            idxp = torch.zeros(W, g["idx_qk_out"], dtype=torch.float16, device=dev)
            qi = torch.zeros(W, nih, idd, dtype=torch.float16, device=dev)
            ks = torch.zeros(2, R, idd, dtype=torch.float16, device=dev)
            ik = torch.zeros(pages.ipages_total, g["kv_page"], 1, idd, dtype=torch.float16, device=dev)
            cs = rope_cos_sin_table(W, rd, 1.0e7, dev)
            wz = torch.zeros(idd, dtype=torch.float16, device=dev)
            pre(idxp[:, : nih * idd], idxp[:, nih * idd: nih * idd + idd], mv["pos"], cs, wz, wz, g["rms_eps"], qi, ks, mv["ks_slot"], mv["slot32"].view(1, 1),
                mv["cu"], mv["pos"], ik, mv["ck_end"], mv["k_work"].view(-1, 2), compress_ratio=R, mrope_section=None, rope_pos_offset=None)
        if cuda:
            side.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        out[name] = ms if ms > JIT_MISS_MS else 0.0
        del m, mv, idxp, qi, ks, ik, cs, wz, pages
    if cuda:
        torch.cuda.empty_cache()
    return out


def probe_qsa(g: Mapping[str, Any] = G) -> Dict[str, Any]:
    """The V100's QSA capability for the handshake (design section 6 R-G; V1): ``qsa`` is 1 ONLY when ALL of these are facts of this
    code -- (1) the 1Cat ops a QSA stage needs import under the stubs and the key compression has a form (the wheel pre-indexer or the NAMED torch
    rebuild), (2) D1 is fixed, (3) the ring payload ``pf2b_qsa_ks`` (R-C) is on this card's wire (``V100Stage.KS_WIRE``, set together with the code that
    packs it): without it the host closes an open end group from a stale ring. Today (3) is not built: ``qsa`` = 0 with the reason "ring payload
    pf2b_qsa_ks pending (R-C)", and it flips to 1 by itself once the wire exists -- no switch. The buffers (ring, RoPE table, raw norm weights) are
    EPISODE-scoped, reserved in each ARM's quiet window (PF2b room only per episode, never at boot): the handshake reports the capability, each
    ARM its acceptance (QSA_REFUSED)."""
    ring = int(V100Stage.KS_WIRE)
    try:
        nat = load_onecat()
        ops, errors = nat.load_native_ops(cuda_ok=False)
    except Exception as exc:  # noqa: BLE001 -- named
        return dict(qsa=0, qsa_ring=ring, qsa_form="-", qsa_why=f"1Cat ops: {type(exc).__name__}: {exc}"[:200])
    miss = [k for k in ("qsa", "gdn", "hc", "conv") if getattr(ops, k, None) is None]
    if miss:
        return dict(qsa=0, qsa_ring=ring, qsa_form="-", qsa_why=f"1Cat ops not importable: {miss}"[:200])
    pre, why = load_pre_indexer(g)
    form = "wheel qsa_pre_indexer" if pre is not None else f"torch F4 ({why})"
    if not _d1_fixed():
        return dict(qsa=0, qsa_ring=ring, qsa_form=form, qsa_why="D1 not fixed (the scratch indexer cells do not wrap inside their page)")
    if not ring:
        return dict(qsa=0, qsa_ring=0, qsa_form=form, qsa_why="ring payload pf2b_qsa_ks pending (R-C): the open end group's raw keys do not reach the host yet")
    return dict(qsa=1, qsa_ring=1, qsa_form=form, qsa_why="")


def load_onecat():
    """The native 1Cat probe (v100_1cat/attnbench_v100_native.py, capture fix of 08.11.) BY PATH."""
    return _load_by_path("attnbench_v100_native_stage", os.path.join(ONECAT_DIR, "attnbench_v100_native.py"))


#: flag words on the card: a one-thread spin with back-off (__nanosleep) and a cycle cap -> status word (the peer's door-kernel pattern,
#: formhp_pf.cu's kernel mode); built by NVRTC like the frame kernels (device code only, no host headers -- the host nvcc glibc clash
#: cannot arise). ld.global.cv: the word is written remotely (BAR1); the half-space compare is seq_not_older.
FLAG_SRC = r"""
// M1 (review 7cdfb3184): the status is STICKY -- once a wait timed out or the host aborted (abort word, mapped pinned host memory), every later
// wait returns at once and no write lands (no arrive / credit word over a failed pass); status 1 = timeout, 2 = abort
extern "C" __global__ void v100st_wait_u32(const unsigned int *addr, unsigned int want, unsigned long long cap, int *status,
                                           const int *abort_w)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (*(volatile int *)status != 0) return;
    const long long t0 = clock64();
    unsigned int ns = 64;
    for (;;) {
        unsigned int v;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
        if ((int)(v - want) >= 0) break;
        if (*(volatile const int *)abort_w != 0) { atomicExch(status, 2); break; }
        if ((unsigned long long)(clock64() - t0) > cap) { atomicExch(status, 1); break; }
        __nanosleep(ns);
        if (ns < 8192) ns <<= 1;
    }
    __threadfence_system();
}
extern "C" __global__ void v100st_write_u32(unsigned int *addr, unsigned int v, const int *status, const int *abort_w)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (*(volatile const int *)status != 0 || *(volatile const int *)abort_w != 0) return;
    __threadfence_system();
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
    __threadfence_system();
}
"""


#: M1 rest (review 0e966ff34): the stage's OWN status-gated senders -- a Fix-A frame send (pf2b_frame_send_k of formhp_pf2b_frame, the same
#: frSendTile, plus the status / abort gate) and a plain copy for the unframed paths (5090 hand-off, KV_OUT / STATE_OUT / aux plain). After a
#: timeout or an abort NO byte lands in a receiver's slot. Compiled together with formhp_pf2b_frame's device code (its cuda_source(): one copy
#: of barlink's FRAME_CUDA_SRC); the shared frame module itself is unchanged (its kernels keep their signatures for 5090 / 3080).
GATED_SRC = r"""
extern "C" __global__ void v100st_frame_send_k(uint4 *slot, const uint4 *payload, long long n4, u64 round, unsigned int salt,
                                               const int *status, const int *abort_w)
{
    if (*(volatile const int *)status != 0 || *(volatile const int *)abort_w != 0) return;   // block-uniform: every warp leaves
    const long long tile = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const long long T = (n4 + FR_DATA - 1) / FR_DATA;
    if (tile >= T) return;
    const long long idx = tile * FR_DATA + lane;
    const bool valid = lane < FR_DATA && idx < n4;
    const uint4 v = valid ? payload[idx] : make_uint4(0u, 0u, 0u, 0u);
    frSendTile(slot, tile, lane, valid, v, frKey(round, salt, tile), round);
}
// formhp-pf2b-v100gate-1128 (302): ONE thread reads the abort word (pinned HOST memory) and leaves its copy on the card -- the wide kernels
// below read that copy. Before, every thread of a wide kernel read the host word itself: 2.7 million reads over the bus for one framed
// 40 MiB block ("sent 147" / "sent 140" ms a block on the two V100, whether the kernel stored into the mapped slot or into local memory).
extern "C" __global__ void v100st_latch_k(int *abort_d, const int *abort_w)
{
    *abort_d = *(volatile const int *)abort_w;
}
extern "C" __global__ void v100st_copy_k(unsigned char *dst, const unsigned char *src, unsigned long long n, const int *status, const int *abort_w)
{
    if (*(volatile const int *)status != 0 || *(volatile const int *)abort_w != 0) return;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if ((((unsigned long long)dst | (unsigned long long)src | n) & 15ull) == 0ull) {
        uint4 *d = (uint4 *)dst; const uint4 *s = (const uint4 *)src;
        for (unsigned long long k = i; k < n / 16ull; k += stride) d[k] = s[k];
    } else {
        for (unsigned long long k = i; k < n; k += stride) dst[k] = src[k];
    }
}
"""


class CudaOps:
    """The V100's device form, ONE per service (H1): its own driver stream, the flag kernels, the status-gated senders (M1), the abort word,
    TWO allocator pools of the stage (eager / graph, point 3 of 0e966ff34: a graph's freed temporaries never become an eager tensor's memory),
    graphs captured with ``capture_begin(capture_error_mode="thread_local")`` (no device-wide sync against the decode thread's armed spin)."""

    def __init__(self, dev: torch.device, *, wait_s: float = 30.0, frame=None):
        self.dev = dev
        self.F = frame or load_frame()
        self.cu = self.F._lib(("libcuda.so.1", "libcuda.so"))
        hs = ctypes.c_void_p()
        if self.cu.cuStreamCreate(ctypes.byref(hs), ctypes.c_uint(1)) != 0:
            raise StageRefused("stage stream: cuStreamCreate(CU_STREAM_NON_BLOCKING) failed")
        self.stream = torch.cuda.ExternalStream(int(hs.value), device=dev)
        self.abort_h = torch.zeros(1, dtype=torch.int32).pin_memory()       # M1: UVA pinned word, written by request_abort, read by the kernels
        self.abort_dptr = int(self.abort_h.data_ptr())
        self.status = torch.zeros(1, dtype=torch.int32, device=dev)
        #: (302) the abort word's copy ON the card: latched by one thread in front of every wide kernel (:meth:`_gate_wide`)
        self.abort_d = torch.zeros(1, dtype=torch.int32, device=dev)
        self.pool_eager = self.pool_graph = None
        self.has_mempool = hasattr(torch.cuda, "MemPool")
        maj, mnr = torch.cuda.get_device_capability(dev)
        self.mod = ctypes.c_void_p()
        cub = self.F.compile_cubin(f"sm_{maj}{mnr}", FLAG_SRC + self.F.cuda_source() + GATED_SRC)
        if self.cu.cuModuleLoadData(ctypes.byref(self.mod), cub) != 0:
            raise StageRefused("stage kernels: cuModuleLoadData failed")
        self.fn = {}
        for nm in ("v100st_wait_u32", "v100st_write_u32", "v100st_frame_send_k", "v100st_copy_k", "v100st_latch_k"):
            f = ctypes.c_void_p()
            if self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, nm.encode()) != 0:
                raise StageRefused(f"stage kernels: {nm} missing")
            self.fn[nm] = f
        clk = int(getattr(torch.cuda.get_device_properties(dev), "clock_rate", 1_500_000) or 1_500_000)   # kHz
        self.cap_cycles = int(wait_s * clk * 1000)
        self.counts = {"waits": 0, "writes": 0, "fences": 0, "copies": 0, "frame_sends": 0}
        self.graphs: List[Any] = []

    def _launch(self, nm: str, args, grid: int = 1, block: int = 32) -> None:
        ct = ctypes
        ptrs = (ct.c_void_p * len(args))(*[ct.cast(ct.pointer(a), ct.c_void_p) for a in args])
        rc = self.cu.cuLaunchKernel(self.fn[nm], int(grid), 1, 1, int(block), 1, 1, 0, ct.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream),
                                    ptrs, None)
        if rc != 0:
            raise StageRefused(f"stage kernel {nm}: cuLaunchKernel {rc}")

    def _gate(self):
        return [ctypes.c_uint64(self.status.data_ptr()), ctypes.c_uint64(self.abort_dptr)]

    def _gate_wide(self):
        """formhp-pf2b-v100gate-1128 (302): the gate of a WIDE kernel (the framed send: one thread per 16 bytes; the plain copy: up to 262 144
        threads). The abort word lies in pinned HOST memory (``abort_h``: ``request_abort`` writes it from the host) and every thread of a
        gated kernel reads its gate: with the host word that was one bus read PER THREAD -- 2.7 million for a 40 MiB block. Measured, Z1D75 /
        Z1D77 28.11. (werkzeug/pf2b_takt.py, 56 episodes): a V100 'computed 20' (60) and 'sent 147' (140) ms a block; Z1D77 moved the frame's
        stores into local memory and the copy into pinned host memory ((300): 'relay=748 out') and the send stayed 135-161 ms -- the stores
        were never the cost. So ONE thread latches the word into device memory on the same stream right in front of the wide kernel, and the
        wide kernel reads the copy. An abort raised behind the latch is not seen by THIS kernel; the arrive word that follows is written by
        the single-thread kernel with the live gate (``_gate``) and never follows a raised abort -- the receiver never takes that block."""
        self._launch("v100st_latch_k", [ctypes.c_uint64(self.abort_d.data_ptr()), ctypes.c_uint64(self.abort_dptr)], grid=1, block=1)
        self.counts["latches"] = int(self.counts.get("latches", 0)) + 1
        return [ctypes.c_uint64(self.status.data_ptr()), ctypes.c_uint64(self.abort_d.data_ptr())]

    def wait_u32(self, buf: torch.Tensor, off: int, want: int) -> None:
        self._launch("v100st_wait_u32", [ctypes.c_uint64(buf.data_ptr() + int(off)), ctypes.c_uint32(int(want) & 0xFFFFFFFF),
                                         ctypes.c_uint64(self.cap_cycles)] + self._gate())
        self.counts["waits"] += 1

    def write_u32(self, buf: torch.Tensor, off: int, value: int) -> None:
        self._launch("v100st_write_u32", [ctypes.c_uint64(buf.data_ptr() + int(off)), ctypes.c_uint32(int(value) & 0xFFFFFFFF)] + self._gate())
        self.counts["writes"] += 1

    def copy(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        """M1: the status-gated plain copy (unframed paths): nothing lands after a timeout / abort."""
        src = src.contiguous().view(torch.uint8).reshape(-1)
        n = int(src.numel())
        if n == 0:
            return
        if dst.numel() < n:
            raise StageRefused(f"gated copy: {n} B into {dst.numel()} B")
        if n >= _FR.ENGINE_BYTES and v100_engine_copy_on():
            # p2p-rest-1228: the K/V rows, the states, the drafter's rows and an unframed block into the 5090 leave as one copy of this card's engine.
            # The kernel stores 16 bytes at a time across the bus. The copy itself is not gated (as (209)'s frame is not): behind a wait that gave up
            # it lands in a slot whose arrive word, written by the gated kernel, never comes, and the region stays the receiver's until this card's
            # STOP has drained this stream (END2)
            _FR.engine_copy(dst[:n], src)
            self.counts["engine_copies"] = int(self.counts.get("engine_copies", 0)) + 1
            return
        self._launch("v100st_copy_k", [ctypes.c_uint64(dst.data_ptr()), ctypes.c_uint64(src.data_ptr()), ctypes.c_uint64(n)] + self._gate_wide(),
                     grid=min(1024, max(1, -(-n // (256 * 16)))), block=256)
        self.counts["copies"] += 1

    def request_abort(self) -> None:
        self.abort_h[0] = 1

    def reset(self) -> None:
        """A new episode on the SAME ops (H1): status and abort word back to 0, behind everything of the stage stream."""
        self.sync_stream()
        with torch.cuda.stream(self.stream):
            self.status.zero_()
        self.sync_stream()
        self.abort_h[0] = 0

    def mark_stream(self) -> Any:
        """review-end2-v3 P4: an event recorded NOW on the stage stream (behind everything queued for the failed episode). The caller asks it later, NON-
        blocking, through ``mark_done`` -- never stream.query() (the stream carries later work) and never an event that was not recorded (it answers True)."""
        ev = torch.cuda.Event()
        ev.record(self.stream)
        return ev

    def mark_done(self, ev: Any) -> bool:
        return bool(ev.query())

    def fence(self, buf: torch.Tensor, off: int, word: torch.Tensor) -> None:
        """Read-back fence: 4 bytes of the window read back on the SAME stream (a read never passes a posted write)."""
        word.view(torch.uint8).reshape(-1)[:4].copy_(buf[int(off): int(off) + 4], non_blocking=True)
        self.counts["fences"] += 1

    def frame_stats(self, link: str):
        return self.F.DeviceFrameStats(link, self.dev)

    #: (209) this ops' frame_send takes ``img`` (the stage allocates the image buffer only for such ops)
    frame_send_local = True

    def frame_send(self, dst: torch.Tensor, payload: torch.Tensor, round_: int, salt: int, stats, fence_word: torch.Tensor,
                   img: Optional[torch.Tensor] = None, relay: Optional[torch.Tensor] = None) -> None:
        """M1: the gated frSendTile kernel (formhp_pf2b_frame's tile code), then the read-back fence on the same stream.

        formhp-pf2b-v100framelocal-1125 (209): with ``img`` (a buffer of THIS card, made in the ARM's quiet window) the kernel frames into it
        and the frame goes into the receiver's slot as ONE copy -- the form (207) gave the 5090's and the 3080s' framed sends. The direct
        form stores 16 bytes at a time into the mapped slot: "handoff_ms=152.964" / 167.510 / 86.999 for the 40 MiB of one block (Z1D06,
        the event-timed block 0 of a pass: no credit wait in it) against 3-4 ms of a plain copy into a neighbour's slot (the 3080s' device
        clock, Z1D10: "its puts 3.8"). The kernel stays gated; the copy is torch's (the copy engine), NOT gated: after a wait that gave up
        it carries a frame of no valid round, which the receiver's check rejects as it rejects any torn tile -- and the arrive word, written
        by the gated kernel, never follows. The region it lands in stays the receiver's until this card's STOP (END2)."""
        n = int(payload.numel())
        n4 = -(-n // 16)
        if n % 16:
            payload = torch.cat([payload.reshape(-1), torch.zeros(n4 * 16 - n, dtype=torch.uint8, device=payload.device)])
        payload = payload.contiguous()
        T = -(-n4 // FR_DATA)
        fb = framed_bytes(n)
        if relay is not None:
            # formhp-pf2b-v100relay-1128 (300): the frame is built on THIS card (the kernel's stores land in local memory) and leaves as ONE copy
            # of the copy engine into the edge's block of pinned HOST memory -- this card's fast link (FLLIPER_FORMHP_PEER_CARDS link=11.1 /
            # 3.3 GB/s). Measured without it, Z1D75 28.11., 43 episodes: "sent 147" / "sent 140" ms a 40 MiB block (0.3 GiB/s into the
            # 3080's mapped slot, whether the kernel stores there 16 bytes at a time or (209) copies the image there: 110-130 ms). The receiver
            # copies the block's frame into its own slot behind its arrival wait and verifies it as before; no fence: nothing of the payload
            # is a posted write into the peer's window any more (the arrive word that follows is the gated kernel's, as before).
            if img is None or int(img.numel()) < fb or int(relay.numel()) < fb:
                raise StageRefused(f"relay send: the frame of {fb} B needs this card's image buffer "
                                   f"({'none' if img is None else int(img.numel())} B) and the edge's block ({int(relay.numel())} B)")
            if n4:
                self._launch("v100st_frame_send_k", [ctypes.c_uint64(img.data_ptr()), ctypes.c_uint64(payload.data_ptr()), ctypes.c_longlong(n4),
                                                     ctypes.c_uint64(int(round_) & ((1 << 64) - 1)), ctypes.c_uint(int(salt))] + self._gate_wide(),
                             grid=(T + 3) // 4, block=128)
                relay[:fb].copy_(img[:fb], non_blocking=True)
            self.counts["frame_sends"] += 1
            self.counts["frame_relay"] = int(self.counts.get("frame_relay", 0)) + 1
            return
        local = img is not None and int(img.numel()) >= fb and int(dst.numel()) >= fb
        tgt = img if local else dst
        if n4:
            self._launch("v100st_frame_send_k", [ctypes.c_uint64(tgt.data_ptr()), ctypes.c_uint64(payload.data_ptr()), ctypes.c_longlong(n4),
                                                 ctypes.c_uint64(int(round_) & ((1 << 64) - 1)), ctypes.c_uint(int(salt))] + self._gate_wide(),
                         grid=(T + 3) // 4, block=128)
            if local:
                _FR.engine_copy(dst[:fb], img[:fb])
                self.counts["frame_local"] = int(self.counts.get("frame_local", 0)) + 1
        fence_word.view(torch.uint8).reshape(-1)[:4].copy_(dst[fb - 4: fb], non_blocking=True)
        if stats is not None:
            stats.n_fences = getattr(stats, "n_fences", 0) + 1
        self.counts["frame_sends"] += 1
        self.counts["fences"] += 1

    def frame_recv(self, win: torch.Tensor, nbytes: int, round_: int, salt: int, out: torch.Tensor, stats) -> None:
        self.F.device_receive(win, nbytes, round_, salt, out, stats)

    # -- the stage's two pools (point 3: eager / graph separate; point 1 / 2: made and dropped only in a quiet window) ------------------------
    def new_pools(self) -> None:
        if self.has_mempool and self.pool_eager is None:
            self.pool_eager, self.pool_graph = torch.cuda.MemPool(), torch.cuda.MemPool()

    def drop_pools(self) -> None:
        """END, in the quiet window: the pools' segments go back to the card (empty_cache only here, never against the armed spin)."""
        self.pool_eager = self.pool_graph = None
        self.graphs.clear()
        import gc

        gc.collect()
        torch.cuda.empty_cache()

    def reserve(self, nbytes: int) -> None:
        """H3a: allocate ``nbytes`` in the eager pool and free them again -- the pool keeps the segment, later allocations of the episode
        (pass work space) are served from it without a cudaMalloc against the armed spin."""
        if nbytes > 0:
            with self.stream_ctx():
                t = torch.empty(int(nbytes), dtype=torch.uint8, device=self.dev)
                # review-v100lease-1109: allocations <= 1 MiB come from the allocator's SMALL pool (2 MiB segments), never from the large
                # segment above -- the pass's small temporaries (frame padding, index rows, conv state casts) get their segment here too
                s = torch.empty(512, dtype=torch.uint8, device=self.dev)
                del t, s

    def reserve_graph(self, nbytes: int) -> None:
        """A12 D-1: the same for the GRAPH pool -- ``nbytes`` allocated in it (on the stage stream) and freed again, the segment stays in the pool. The
        capture that follows (outside the quiet window, thread_local) is then served from it and meets no cudaMalloc against the armed spin."""
        if nbytes > 0 and self.pool_graph is not None and hasattr(torch.cuda, "use_mem_pool"):
            with torch.cuda.stream(self.stream), torch.cuda.use_mem_pool(self.pool_graph):
                t = torch.empty(int(nbytes), dtype=torch.uint8, device=self.dev)
                del t

    def stream_ctx(self):
        """The stage stream + the eager pool. RE-ENTRANT (pf5f-1113): ``torch.cuda.use_mem_pool(pool)`` registers the pool id with the allocator and a SECOND entry with the same id raises
        ``RuntimeError: beginAllocateToPool: already recording to mempool_id`` -- and the capture path nests it: ``V100Stage._ensure`` holds ``stream_ctx()`` while ``LayerGraph`` opens ``warmup_ctx()`` (= this)
        for its warm-up. Only the OUTERMOST entry of a thread enters the pool; an inner one is the stream only (the pool is already the thread's allocation target)."""
        es = contextlib.ExitStack()
        es.enter_context(torch.cuda.stream(self.stream))
        if self.pool_eager is not None and hasattr(torch.cuda, "use_mem_pool") and not getattr(self._pool_tls(), "eager", False):
            tl = self._pool_tls()
            es.enter_context(torch.cuda.use_mem_pool(self.pool_eager))
            tl.eager = True
            es.callback(setattr, tl, "eager", False)      # runs BEFORE the pool's own exit (LIFO): the outermost entry clears the mark
        return es

    def _pool_tls(self) -> threading.local:
        tl = self.__dict__.get("_ptls")
        if tl is None:
            tl = self.__dict__.setdefault("_ptls", threading.local())
        return tl

    def warmup_ctx(self):
        return self.stream_ctx()

    def event(self, timing: bool = False):
        return torch.cuda.Event(enable_timing=timing, blocking=True)

    def sync_stream(self) -> None:
        self.stream.synchronize()

    def capture(self, fns: Sequence[Callable[[], Any]]) -> Callable[[], None]:
        """Capture ``fns`` in order into ONE graph on the stage stream, its memory in the GRAPH pool (point 3). Raises when a part is not
        capturable."""
        g = torch.cuda.CUDAGraph()
        self.stream.synchronize()
        err: Optional[BaseException] = None
        pool = self.pool_graph.id if self.pool_graph is not None else None
        with torch.cuda.stream(self.stream):
            g.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                for f in fns:
                    f()
            except BaseException as exc:  # noqa: BLE001 -- the part's own exception is the one to name
                err = exc
            try:
                g.capture_end()
            except BaseException as exc:  # noqa: BLE001
                err = err or exc
        self.stream.synchronize()
        if err is not None:
            raise err
        self.graphs.append(g)
        return g.replay

    def wait_status(self) -> int:
        return int(self.status.item())

    def pool_bytes(self) -> Tuple[int, int]:
        out = []
        for p in (self.pool_eager, self.pool_graph):
            try:
                out.append(int(sum(int(seg.get("total_size", 0)) for seg in p.snapshot())) if p is not None else 0)
            except Exception:  # noqa: BLE001
                out.append(0)
        return out[0], out[1]

    def reserved(self) -> int:
        """Bytes of the stage's two pools (M4 + point 3); without MemPool in this torch the process-wide reserved bytes (named)."""
        if self.has_mempool:
            return sum(self.pool_bytes())
        return int(torch.cuda.memory_reserved(self.dev))

    @property
    def mib_source(self) -> str:
        if not self.has_mempool:
            return "process reserved delta (no MemPool in this torch)"
        e, g = self.pool_bytes()
        return f"stage pools eager {e >> 20} MiB + graph {g >> 20} MiB"

    @property
    def mempool(self):
        return self.pool_eager


# =====================================================================================================================================
# parts: closures over STATIC buffers (the native probe's closures re-bound to the stage's buffers instead of random inputs)
# =====================================================================================================================================
@dataclasses.dataclass
class Part:
    name: str
    fn: Callable[[], Any]
    host_planned: bool = False       # plans on the host (a CPU tensor / int it reads at call time): captured only for nreq == 1
    eager: bool = False              # ALWAYS a named gap between graph pieces (the owner channel's MoE exchange: stream waits + flag writes of the episode's sender)


#: pf2bfest-v100-1110 (U2, order of 10.11.): the activation buffers of a width come in four GROUPS; a segment allocates only the groups its layer kinds
#: touch (a GDN-only segment has no QSA buffers: 75 KiB / row = 146 MiB at width 2048). The same table gives the booked bytes (``acts_bytes``) -- one source
#: for the allocation and for the booking, so the floor check can never count less than the stage takes.
ACT_GROUPS = ("common", "gdn", "qsa", "moe")


def _act_fields(W: int, g: Mapping[str, int], groups: Sequence[str], dt=torch.float16) -> List[Tuple[str, Tuple[int, ...], torch.dtype]]:
    f32, i32 = torch.float32, torch.int32
    out: List[Tuple[str, Tuple[int, ...], torch.dtype]] = []
    if "common" in groups:
        out += [("x_in", (W, g["hc_dim"]), dt), ("ids", (W,), i32), ("h", (W, g["hc_dim"]), dt), ("pend_blk", (W, g["hidden"]), dt),
                ("pend_inj", (W, g["hc_count"]), dt), ("inj", (W, g["hc_count"]), dt), ("blk_in", (W, g["hidden"]), dt),
                ("blk_out", (W, g["hidden"]), dt), ("y", (W, g["hc_dim"]), dt)]
    if "gdn" in groups:
        out += [("qkvz", (W, g["gdn_qkvz"]), dt), ("ba", (W, g["gdn_ba"]), dt), ("conv", (W, g["gdn_qkv"]), dt),
                ("q", (1, W, g["gdn_hk"], g["gdn_dk"]), dt), ("k", (1, W, g["gdn_hk"], g["gdn_dk"]), dt), ("v", (1, W, g["gdn_hv"], g["gdn_dv"]), dt),
                ("gg", (1, W, g["gdn_hv"]), f32), ("beta", (1, W, g["gdn_hv"]), dt), ("core", (1, W, g["gdn_hv"], g["gdn_dv"]), dt),
                ("normed", (W * g["gdn_hv"], g["gdn_dv"]), dt)]
    if "qsa" in groups:
        out += [("qkv", (W, g["attn_qkv_out"]), dt), ("qh", (W, g["hq"], g["head_dim"]), dt), ("kh", (W, g["hkv"], g["head_dim"]), dt),
                ("idxp", (W, g["idx_qk_out"]), dt), ("attn", (W, g["hq"], g["head_dim"]), dt), ("sel", (W, g["topk_cols"]), i32),
                ("qi", (W, g["idx_heads"], g["idx_dim"]), dt), ("gated", (W, g["hq"] * g["head_dim"]), dt)]
    if "moe" in groups:
        out += [("logits", (W, g["router_out"]), f32), ("topk_w", (W, g["top_k"]), f32), ("topk_ids", (W, g["top_k"]), i32),
                ("shared", (W, g["hidden"]), dt), ("routed", (W, g["hidden"]), dt), ("gu", (W, 2 * g["shared_inter"]), dt)]
    return out


def acts_groups_for(kinds: Sequence[str]) -> Tuple[str, ...]:
    """The groups a segment of these layer kinds needs: common + moe always (HC mix / router / shared expert / combine run in every layer), gdn / qsa by kind."""
    return tuple(["common", "moe"] + (["gdn"] if "gdn" in kinds else []) + (["qsa"] if "qsa" in kinds else []))


def acts_bytes(W: int, g: Mapping[str, int], groups: Sequence[str] = ACT_GROUPS) -> int:
    """Device bytes of ``Acts(W, g, groups=groups)`` (each tensor 16 B aligned as the caching allocator hands it out is NOT added: the sum of the payloads
    plus a 512 B round-up per tensor, the allocator's smallest block)."""
    return int(sum(-(-_nbytes(shape, dt) // 512) * 512 for _n, shape, dt in _act_fields(W, g, groups)))


class Acts:
    """Activation buffers of one width (shared by every layer and request count of that width: the replays run in order on one stream). ``groups`` =
    which of ACT_GROUPS to allocate (default all: the tests and the relay); a group left out reads ``None``."""

    def __init__(self, W: int, g: Mapping[str, int], dev, dt=torch.float16, groups: Sequence[str] = ACT_GROUPS):
        self.W = W
        self.groups = tuple(groups)
        self.nbytes = 0
        have = {n for n, _s, _d in _act_fields(W, g, self.groups, dt)}
        for nm, shape, d in _act_fields(W, g, ACT_GROUPS, dt):
            if nm in have:
                setattr(self, nm, torch.zeros(*shape, dtype=d, device=dev))
                self.nbytes += _nbytes(shape, d)
            else:
                setattr(self, nm, None)
        self._g, self._dt = dict(g), dt

    def narrowed(self, W: int) -> "Acts":
        """pf2bfest-v100-1110: the same buffers for a SMALLER width as views of THIS allocation (every tensor is row-major with the width as its outermost
        factor, so the first ``numel`` elements of the flat tensor are exactly the narrower tensor) -- no second allocation for a tail width. Replays of
        different widths run one after the other on the one stage stream, the same way the replays of one width already share these buffers."""
        if W > self.W:
            raise StageRefused(f"Acts.narrowed({W}) of a width-{self.W} allocation")
        out = object.__new__(Acts)
        out.W, out.groups, out.nbytes, out._g, out._dt = W, self.groups, 0, self._g, self._dt
        for nm, shape, _d in _act_fields(W, self._g, ACT_GROUPS, self._dt):
            base = getattr(self, nm, None)
            if base is None:
                setattr(out, nm, None)
                continue
            n = 1
            for x in shape:
                n *= int(x)
            setattr(out, nm, base.reshape(-1)[:n].view(*shape))
        return out


class Meta:
    """Static metadata of one (width, nreq): ONE flat device buffer of typed views, filled per block by ONE H2D copy from a pinned image ring
    (stream-ordered before the replay). Conv grid = ceil(W/8) + nreq programs, -1 padded (PAD_SLOT_ID: the wheel's kernel returns early)."""

    @staticmethod
    def layout(W: int, n: int, ppr: int, ippr: int) -> List[Tuple[str, torch.dtype, int]]:
        P = -(-W // 8) + n
        return [("cu", torch.int32, n + 1), ("slot32", torch.int32, n), ("slot64", torch.int64, n), ("has_init", torch.uint8, n),
                ("bp", torch.int32, P), ("tco", torch.int32, P), ("pos", torch.int64, W), ("t2r", torch.int32, W),
                ("seqlens", torch.int32, n), ("kv_loc", torch.int64, W), ("idx_loc", torch.int64, W), ("bt", torch.int32, n * ppr),
                ("ibt", torch.int32, n * ippr), ("outsel", torch.int64, ARG_MAX_REQS), ("ck_cell", torch.int64, W),
                # QSA pre-indexer (wheel qsa_pre_indexer, design v100-attention-pf2b-design-1109 section 4.2): the compressed key sits at the cell of the
                # group's LAST row (``ck_end``, -1 = none), the raw-key ring slot of every row, the kernel's work list (request, group-in-request)
                # per group-to-compress (work 0 of a request also commits the ring), the ring cells of the open tail group (-> KV_OUT, R-C)
                ("ck_end", torch.int64, W), ("ks_slot", torch.int64, W), ("k_work", torch.int32, 2 * (W // G["idx_ratio"] + n)),
                ("ks_tail", torch.int64, n * (G["idx_ratio"] - 1)), ("ks_rows", torch.int64, n * (G["idx_ratio"] - 1)),
                ("arg", torch.uint8, ARG_BYTES)]

    @staticmethod
    def device_bytes(W: int, n: int, ppr: int, ippr: int) -> int:
        """The device buffer's bytes (``dev_buf``): every view on a 16 B start (the pinned image ring is host memory and not counted)."""
        off = 0
        for _nm, dt, cnt in Meta.layout(W, n, ppr, ippr):
            off = _al(off, 16) + cnt * torch.empty(0, dtype=dt).element_size()
        return _al(off, 16)

    def __init__(self, W: int, n: int, *, ppr: int, ippr: int, dev, ring: int = PF_MAX_BLOCKS, pin: bool = True):
        self.W, self.n, self.ppr, self.ippr = W, n, ppr, ippr
        self.P = -(-W // 8) + n
        lay = Meta.layout(W, n, ppr, ippr)
        off, self.spans = 0, {}
        for nm, dt, cnt in lay:
            es = torch.empty(0, dtype=dt).element_size()
            off = _al(off, 16)       # D-J1a: Triton specialises POINTER arguments on 16-byte alignment -- every view starts on 16 B, as a freshly allocated tensor does
            self.spans[nm] = (off, dt, cnt, es)
            off += cnt * es
        self.nbytes = _al(off, 16)
        self.dev_buf = torch.zeros(self.nbytes, dtype=torch.uint8, device=dev)
        self.v = {nm: self._view(self.dev_buf, nm) for nm in self.spans}
        self.v["has_init_b"] = self.v["has_init"].view(torch.bool)
        self.pin = bool(pin and torch.cuda.is_available())
        # H3: the pinned images are allocated ONCE here (acceptance), never inside a pass
        self.ring: List[Optional[torch.Tensor]] = [(torch.zeros(self.nbytes, dtype=torch.uint8).pin_memory() if self.pin
                                                    else torch.zeros(self.nbytes, dtype=torch.uint8)) for _ in range(int(ring))]
        self.ring_ev: List[Any] = [None] * int(ring)                    # the pass event that last read each image
        self.ring_waits = 0
        self.qsl_cpu = torch.zeros(n + 1, dtype=torch.int32)    # the host-planned QSA top-k reads it at call time (named gap for nreq > 1)
        self.n_ck = 0
        self.n_ks = 0                                           # rows of the open tail groups of the last image (the ring tail, R-C)
        self.n_groups = 0                                       # groups completed (compressed) by the last image's block

    def _view(self, buf: torch.Tensor, nm: str) -> torch.Tensor:
        off, dt, cnt, es = self.spans[nm]
        return buf[off: off + cnt * es].view(dt)

    def slot_img(self, i: int) -> torch.Tensor:
        """Ring image ``i``; an image whose last H2D copy has not run yet is never overwritten (its pass event is waited -- counted)."""
        i %= len(self.ring)
        ev = self.ring_ev[i]
        if ev is not None and not ev.query():
            self.ring_waits += 1
            ev.synchronize()
        if self.ring[i] is None:
            t = torch.zeros(self.nbytes, dtype=torch.uint8)
            self.ring[i] = t.pin_memory() if self.pin else t
        return self.ring[i]

    def image(self, blk: Block, i: int, pages: "Pages", out_rows: Optional[Sequence[int]] = None) -> torch.Tensor:
        """The block's metadata into ring image ``i`` (host arithmetic only -- the block came with the manifest)."""
        img = self.slot_img(i)
        img.zero_()
        v = {nm: self._view(img, nm) for nm in self.spans}
        segs = blk.segs
        if len(segs) != self.n or blk.rows != self.W:
            raise StageRefused(f"block {blk.seq}: shape (width {blk.rows}, requests {len(segs)}) is not this meta's ({self.W}, {self.n})")
        bp, tco = v["bp"], v["tco"]
        bp.fill_(-1)
        tco.fill_(-1)
        p = 0
        R = G["idx_ratio"]
        for i_s, s in enumerate(segs):
            slot = pages.slot_of(s.req)
            v["cu"][i_s] = s.start
            v["slot32"][i_s] = slot
            v["slot64"][i_s] = slot
            v["has_init"][i_s] = 1 if s.prefix > 0 else 0
            v["seqlens"][i_s] = s.prefix + s.length
            pos = torch.arange(s.pos0, s.pos0 + s.length, dtype=torch.int64)
            v["pos"][s.start: s.start + s.length] = pos
            v["t2r"][s.start: s.start + s.length] = i_s
            v["kv_loc"][s.start: s.start + s.length] = pages.cell0(s.req) + (pos % pages.page if s.req < 0 else pos)
            # F4 (formhp_pf2b_exec.ck_locs / qsa_indexer): a group's compressed key sits at its START (pos % R == 0, slot pos // R); it is
            # written when the group is COMPLETE inside this segment (micro-batches cut on the QSA grain); an open tail group writes scratch
            # D1: the scratch request (warm-up / capture, req < 0) owns ONE indexer page -- its cells WRAP inside that page exactly like kv_loc does
            # (``wrap``); without it W=4096 wrote up to iscratch_cell + 1023, past the pool (ipages_total * page)
            v["idx_loc"][s.start: s.start + s.length] = group_store_locs(pos, s.pos0 + s.length, R, pages.icell0(s.req), pages.iscratch_cell,
                                                                         wrap=pages.page if s.req < 0 else None)
            v["bt"][i_s * self.ppr: (i_s + 1) * self.ppr] = pages.table(s.req, self.ppr)
            v["ibt"][i_s * self.ippr: (i_s + 1) * self.ippr] = pages.itable(s.req, self.ippr)
            npg = -(-s.length // 8)
            bp[p: p + npg] = i_s
            tco[p: p + npg] = torch.arange(npg, dtype=torch.int32)
            p += npg
        v["cu"][self.n] = blk.rows
        self._pre_indexer_image(segs, v, pages)
        ck = []                                   # KV_OUT: the compressed-key cells of the block's group starts, in row order (ck_locs)
        n_home, n_ck_home, pad_seen = 0, 0, False
        for s in segs:
            pos_l = list(range(s.pos0, s.pos0 + s.length))
            # the SHARED rule (formhp_pf2b_program.ck_cells: locs[i] // ratio at every position % ratio == 0): this stage's token "slot" of a position is its indexer cell * R + p % R
            ck.extend(load_program().ck_cells([pages.icell(s.req, p // R) * R + p % R for p in pos_l], pos_l, R))
            if int(s.req) < 0:
                # formhp-pf2b-v100kvpad-1126 (250): the padding scratch segment of a short last block (formhp_pf2b_passes._pad_block: "the scratch is
                # LAST, so the real rows stay the prefix -- the peer's KV_OUT sends that prefix") writes nothing home: no key of it, no row of it. Its
                # cells stay in the image (the prime's contract: every cell of a scratch segment lies in the scratch page).
                pad_seen = True
                continue
            if pad_seen:
                raise StageRefused(f"block {blk.seq}: a real segment (request {s.req}) behind the padding scratch segment -- KV_OUT sends the real rows "
                                   "as the block's prefix")
            n_home += int(s.length)
            n_ck_home = len(ck)
        self.n_ck = len(ck)
        # (250) the block's REAL rows and their group starts = the prefix of the rows / of ``ck_cell``: what KV_OUT sends (the host's ``_block_locs`` counts the same)
        self.n_home, self.n_ck_home = n_home, n_ck_home
        if ck:
            v["ck_cell"][: len(ck)] = torch.as_tensor(ck, dtype=torch.int64)
        if out_rows:
            v["outsel"][: len(out_rows)] = torch.as_tensor(list(out_rows), dtype=torch.int64)
        v["arg"][:] = torch.frombuffer(bytearray(blk.pack()), dtype=torch.uint8)
        return img

    def _pre_indexer_image(self, segs: Sequence[Seg], v: Mapping[str, torch.Tensor], pages: "Pages") -> None:
        """The wheel pre-indexer's metadata (host arithmetic only), the same groups as ``idx_loc`` but stored at the group's LAST row:
        ``ck_end[row]`` = the compressed cell of the group that ENDS at this row (``pos % R == R - 1``) when the whole group lies inside the segment
        (``pos - (R - 1) >= pos0``; micro-batches are cut on the grain, so every group of a chunk is whole), else -1 (the kernel skips it).
        ``ks_slot[row]`` = ring slot ``slot * R + pos % R``. ``k_work`` = one (request index, group index in request) per group to compress; work item 0
        of EVERY request is present even without a group (it commits the request's raw-key ring). ``ks_tail`` = the ring cells of the rows of the
        OPEN tail group (``[end - end % R, end)``), ``n_ks`` their count."""
        R = G["idx_ratio"]
        v["ck_end"].fill_(-1)
        kw = v["k_work"].view(-1, 2)
        kw[:, 0] = -1
        kw[:, 1] = 0
        k = 0
        tail: List[int] = []
        rows_tail: List[int] = []
        self.n_groups = 0
        for i_s, s in enumerate(segs):
            pos = torch.arange(s.pos0, s.pos0 + s.length, dtype=torch.int64)
            slot = pages.slot_of(s.req)
            end = s.pos0 + s.length
            fin = (pos % R == R - 1) & (pos - (R - 1) >= s.pos0)
            v["ck_end"][s.start: s.start + s.length] = torch.where(fin, pages.icell(s.req, pos // R), torch.full_like(pos, -1))
            v["ks_slot"][s.start: s.start + s.length] = slot * R + pos % R
            groups = end // R - s.pos0 // R
            self.n_groups += groups
            for g in range(max(1, groups)):
                if k >= kw.shape[0]:
                    raise StageRefused(f"pre-indexer work list: more than {kw.shape[0]} items for width {self.W} / {self.n} requests")
                kw[k, 0] = i_s
                kw[k, 1] = g
                k += 1
            tail.extend(slot * R + p % R for _r, p in ks_tail_positions([s], R))
            rows_tail.extend(s.start + (p - s.pos0) for _r, p in ks_tail_positions([s], R))
        self.n_ks = len(tail)
        # fixed-shape tail copy of the torch rebuild: unused entries write the SCRATCH slot's cell 0 from block row 0 (never a real request's ring)
        v["ks_tail"].fill_(pages.scratch_slot * G["idx_ratio"])
        v["ks_rows"].zero_()
        if tail:
            v["ks_tail"][: len(tail)] = torch.as_tensor(tail, dtype=torch.int64)
            v["ks_rows"][: len(rows_tail)] = torch.as_tensor(rows_tail, dtype=torch.int64)

    def prime_image(self, pages: "Pages") -> torch.Tensor:
        """Warm-up / capture metadata: every segment on the SCRATCH slot and scratch pages (the capture executes nothing real, the warm-up
        runs the layers -- it must not write a real request's state or cells)."""
        W, n = self.W, self.n
        cuts = [W * i // n for i in range(n + 1)]
        segs = tuple(Seg(req=-1, start=cuts[i], length=cuts[i + 1] - cuts[i], prefix=0, pos0=0) for i in range(n))
        blk = Block(seq=0, pass_no=0, row0=0, rows=W, layer0=0, layer1=1, segs=segs)
        return self.image(blk, 0, pages)

    def load(self, img: torch.Tensor) -> None:
        self.dev_buf.copy_(img, non_blocking=True)


class Pages:
    """The episode's state slots and KV pages: request r -> its own slot and a contiguous page run sized prefix + episode tokens (+1 scratch
    slot, +1 scratch page). Own code (gap): the host's pools are not on this card."""

    def __init__(self, reqs: Sequence[Tuple[int, int, int]], g: Mapping[str, int]):
        self.page = int(g["kv_page"])
        R = int(g["idx_ratio"])
        self.slot: Dict[int, int] = {}
        self.base: Dict[int, int] = {}
        self.ibase: Dict[int, int] = {}
        self.npages: Dict[int, int] = {}
        self.inpages: Dict[int, int] = {}
        pb = ib = 0
        for i, (r, pre, tok) in enumerate(reqs):
            n = -(-(pre + tok) // self.page)
            ni = -(-(-(-(pre + tok) // R)) // self.page)
            self.slot[r], self.base[r], self.ibase[r], self.npages[r], self.inpages[r] = i, pb, ib, n, max(ni, 1)
            pb += n
            ib += max(ni, 1)
        self.scratch_slot = len(reqs)
        self.scratch_page, self.iscratch_page = pb, ib
        self.pages_total, self.ipages_total = pb + 1, ib + 1
        self.iscratch_cell = self.iscratch_page * self.page
        self.ppr = max(self.npages.values()) if self.npages else 1
        self.ippr = max(self.inpages.values()) if self.inpages else 1

    def _known(self, r: int) -> int:
        """Safety net: a request ordinal the ARM did not size pages for (>= max_reqs) is a NAMED refusal, never a bare KeyError."""
        if r not in self.slot:
            raise StageRefused(f"request ordinal {r} is not one of the {len(self.slot)} the ARM sized this stage for (max_reqs {len(self.slot)}, ordinals "
                               f"0..{len(self.slot) - 1}): the pass is refused by name (no request is rejected; the host runs the rest of the episode its own way)")
        return r

    def slot_of(self, r: int) -> int:
        return self.scratch_slot if r < 0 else self.slot[self._known(r)]

    def cell0(self, r: int) -> int:
        return self.scratch_page * self.page if r < 0 else self.base[self._known(r)] * self.page

    def icell0(self, r: int) -> int:
        return self.iscratch_cell if r < 0 else self.ibase[self._known(r)] * self.page

    def icell(self, r: int, j: Any) -> Any:
        """The indexer cell of compressed slot ``j`` of request ``r`` (int or tensor). D1: the scratch request has ONE page, its slots wrap in it
        (same pattern as the KV cells); a real request's pages are sized to hold every slot."""
        return self.iscratch_cell + j % self.page if r < 0 else self.ibase[self._known(r)] * self.page + j

    def table(self, r: int, width: int) -> torch.Tensor:
        t = torch.full((width,), self.scratch_page, dtype=torch.int32)
        if r >= 0:
            t[: self.npages[r]] = torch.arange(self.base[r], self.base[r] + self.npages[r], dtype=torch.int32)
        return t

    def itable(self, r: int, width: int) -> torch.Tensor:
        t = torch.full((width,), self.iscratch_page, dtype=torch.int32)
        if r >= 0:
            t[: self.inpages[r]] = torch.arange(self.ibase[r], self.ibase[r] + self.inpages[r], dtype=torch.int32)
        return t


#: formhp-pf2b-fprint-1126 (265): the NUMBER PROBE on this card -- the same sketch as formhp_pf2b_meta.fprint_row (re-stated: this module stays
#: importable by path; the test compares the two). For the first block of a pass and the blocks on the absolute grid, ROWS of the stage's static
#: buffers are copied into a small device buffer made at ``alloc`` (a copy queued on the stage stream between the layers' replays: no
#: allocation, no host sync inside the pass) and read ONCE behind the pass (``finish_pass``): the stage's input (row 0 and the middle row),
#: behind EACH layer row 0 of the attention block's output, the MLP's input, the shared and the routed experts' sums and the MLP's output,
#: and the stage's output. The 3080 stage logs the same names for its first layer (formhp_pf2b_stagesvc._fprint_begin): two chains that give
#: the same layers the same prompt must log the same numbers up to rounding. FLLIPER_FORMHP_PF2B_FPRINT (default on; 0 = off).
FPRINT_ENV = "FLLIPER_FORMHP_PF2B_FPRINT"
FPRINT_K = 12
FPRINT_EVERY = 16
FPRINT_SEED = 1126000
FPRINT_SLOTS = 256
FPRINT_DIM_MAX = 10240
_FP_PROJ: Dict[int, torch.Tensor] = {}
#: formhp-pf2b-fprint2-1126 (266): what the probe takes behind EACH layer -- (name, Acts field). ``attn_in`` is not a field: the attention block's
#: input is overwritten by the MLP's in ``blk_in``, so the part that makes it copies row 0 into ``Pools.fp_tap[layer]`` (inside the graph).
FPRINT_LAYER_FIELDS = (("qkvz", "qkvz"), ("ba", "ba"), ("normed", "normed"), ("attn_out", "blk_out"), ("mlp_in", "blk_in"), ("logits", "logits"),
                       ("shared", "shared"), ("routed", "routed"), ("mlp_out", "pend_blk"))


def fprint_on() -> bool:
    return str(os.environ.get(FPRINT_ENV, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def fprint_values(row: torch.Tensor) -> List[float]:
    """FPRINT_K seeded projections of one row (on the host, fp32) and its rms -- formhp_pf2b_meta.fprint_row."""
    v = row.detach().reshape(-1)[:FPRINT_DIM_MAX].to(device="cpu", dtype=torch.float32)
    n = int(v.numel())
    pj = _FP_PROJ.get(n)
    if pj is None:
        pj = _FP_PROJ[n] = torch.randn(FPRINT_K, n, generator=torch.Generator().manual_seed(FPRINT_SEED + n), dtype=torch.float32)
    return [float(x) for x in (pj @ v) / float(n) ** 0.5] + [float(v.pow(2).mean().sqrt())]


def hc_mix_reference(x: torch.Tensor, norm_mult: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, lowrank: int,
                     eps: float) -> torch.Tensor:
    """formhp-pf2b-fprint2-1126 (266): the model's HC read of ONE row in fp32 torch on the host (layers/hyperconnection: GroupedGemmaRMSNorm a
    stream, ``_mix_compute``) from THIS card's weight tables -- ``x`` the row's HC streams [hc * H], ``norm_mult`` what the normalised row is
    multiplied with [hc * H], ``down`` [lowrank + hc + pad, hc * H] (the rows behind ``lowrank`` are the injection's), ``up`` [hc * H, lowrank].
    -> the block's input [H]. The probe says it for ``norm_mult`` = the table's value (1 + w, the model's own norm) and = 1 + the table's value
    (what a kernel that adds 1 makes of the table): which of the two a 3080 computes for the same row is read off the two lines."""
    return hc_read_reference(x, norm_mult, down, up, hc, lowrank, eps)[0]


def hc_read_reference(x: torch.Tensor, norm_mult: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, lowrank: int,
                      eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """:func:`hc_mix_reference` and the read's injection logits [hc] (the ``hc`` rows of ``down`` behind the low rank: block_inject_weight on the
    normalised row) -- what the NEXT combine weighs the block's output with (``_combine_compute``: 2 * sigmoid(logits / hc))."""
    x = x.detach().reshape(int(hc), -1).to(device="cpu", dtype=torch.float32)
    H = int(x.shape[1])
    xn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(eps))).reshape(-1) * norm_mult.detach().reshape(-1).to(device="cpu", dtype=torch.float32)
    dn = down.detach().to(device="cpu", dtype=torch.float32)
    dl = dn[: int(lowrank)] @ xn
    gate = torch.sigmoid(up.detach().to(device="cpu", dtype=torch.float32) @ torch.nn.functional.silu(dl / float(hc)))
    return (gate.view(int(hc), H) * xn.view(int(hc), H)).mean(0), dn[int(lowrank): int(lowrank) + int(hc)] @ xn


def hc_combine_reference(x: torch.Tensor, block: torch.Tensor, inj_logits: torch.Tensor, hc: int) -> torch.Tensor:
    """The model's combine of ONE row in fp32 (layers/hyperconnection ``_combine_compute``): every stream + the block's output x 2 * sigmoid(its
    injection logit / hc) -> the HC streams [hc * H]."""
    R = x.detach().reshape(int(hc), -1).to(device="cpu", dtype=torch.float32)
    w = 2.0 * torch.sigmoid(inj_logits.detach().reshape(-1).to(device="cpu", dtype=torch.float32) / float(hc))
    return (R + block.detach().reshape(1, -1).to(device="cpu", dtype=torch.float32) * w[:, None]).reshape(-1)


#: formhp-pf2b-v100hcraw-1126 (264): the two HC norms of a layer. The weight table carries their EFFECTIVE weight ``1 + w`` (formhp_pf2b_v100w
#: "gemma": "GemmaRMSNorm stores w and applies (1 + w): the table carries 1 + w"), and the wheel's HC kernels ADD THE 1 THEMSELVES
#: (vllm.models.qwen4_exp.nvidia.ops.hc: "Gemma's (1 + w) affine is written this way to lower to an FMA: y = x * rrms; y += y * w", in
#: ``_grouped_gemma_rmsnorm_kernel`` and ``_hc_combine_norm_kernel``). Fed with the table they computed ``x * rrms * (2 + w)``: the input of BOTH
#: sub-blocks of EVERY layer on a V100 stage (GDN / QSA projections, router, shared and routed experts, the injection logits) about twice too
#: large. The model's own norm: layers/hyperconnection.GroupedGemmaRMSNorm ``x_norm * (1.0 + self.weight.float())``.
#: Measured Z1D57 (dfac25ee9e) 26.11., 72k tokens with 96 marker lines, each asked from the cache after the request: today's path 0 of
#: 96 wrong | PF2b on 5090 + both 3080 0 / 0 | with v100a (layers 36-38) 17 | with v100b (26) + v100a 71 / 77 -- the rows that went through a V100
#: stage are badly encoded; a single constant asked in the same request still came right ("0.03 s"), which is why the checks before saw "1 wrong
#: of 40". The device test of the stage ran random weights against itself and could not see it.
#: The fix as the pre-indexer's norms have it since round 3 (``Pools.wraw``): the RAW weight ``w = t - 1`` in a buffer of its own, derived
#: whenever the weights land or are kept (``V100Stage._derive_weights``); the kernels get that buffer. Switch (default on; 0 = the table's value
#: goes into the buffer unchanged = the behaviour before, for the comparison at the device -- the buffer's ADDRESS is what the graphs baked,
#: its content follows the switch at the next episode).
HC_NORMS = ("hc_attn.norm", "hc_mlp.norm")
V100_HC_RAW_ENV = "FLLIPER_FORMHP_PF2B_V100_HC_RAW"


def v100_hc_raw_on() -> bool:
    return str(os.environ.get(V100_HC_RAW_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-pf2b-v100pool-nobackup-1128 (324): the stage pool's tensors that every ARM zeroes are paused / resumed without their content
#: (default on; 0 = the whole pool goes to system RAM and comes back, as before)
SCRATCH_NOBACKUP_ENV = "FLLIPER_FORMHP_PF2B_V100_POOL_SCRATCH_NOBACKUP"
#: set by the boot capture inside its saver region: () -> a context in which allocations carry no CPU backup (the adapter's ``backup_off``)
_SCRATCH: Dict[str, Any] = {"ctx": None, "pools": [], "said": False}


def scratch_nobackup_on() -> bool:
    return str(os.environ.get(SCRATCH_NOBACKUP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


@contextlib.contextmanager
def scratch_alloc(dev: Any):
    """formhp-pf2b-v100pool-nobackup-1128 (324): what is allocated inside is the saver's WITHOUT a CPU backup -- a pause gives its pages back
    without copying them to system RAM, a resume maps fresh pages and copies nothing -- and lies in a ``torch.cuda.MemPool`` of its own (a
    block the saver resumes empty is never handed to a tensor whose content must stay: the bulk weights, the graphs' constants). Yields
    True when that holds; False = the allocations of before (no saver region open here, the switch off, a CPU build).

    Z1D84 / Z1D85, every episode: v100b "ARM steps ... stage: acquire 2338-2421" with "pool_mib=4360", v100a "acquire 1014-1070" with
    "pool_mib=4392"; at the END "STOP card=v100b ... teardown 2015-2212", "card=v100a ... teardown 1486-1932". The boot capture allocates
    the whole stage under ``region(BOOT_TAG, enable_cpu_backup=True)``: every byte of the pool goes to system RAM at the END and comes back
    over the card's link at the ARM (x4 for v100b) -- and ``_alloc_rewired`` then ZEROES the K/V pages, the indexer keys and the GDN
    state."""
    fn = _SCRATCH.get("ctx")
    if fn is None or not scratch_nobackup_on() or getattr(torch.device(dev), "type", "cpu") != "cuda":
        yield False
        return
    stack = contextlib.ExitStack()
    try:
        pool = torch.cuda.MemPool()
        stack.enter_context(fn())                        # the saver's flag: no CPU backup for what is allocated from here
        stack.enter_context(torch.cuda.use_mem_pool(pool, device=dev))
    except Exception as exc:  # noqa: BLE001 -- named once: the allocations of before (whatever was entered is left again)
        stack.close()
        if not _SCRATCH.get("said_fail"):
            _SCRATCH["said_fail"] = True
            log(f"{LINE} SCRATCH-NOBACKUP not used ({type(exc).__name__}: {str(exc)[:160]}): the whole stage pool keeps its CPU backup, as before")
        yield False
        return
    _SCRATCH["pools"].append(pool)                       # alive for the process: the tensors' blocks are its
    with stack:
        yield True


def scratch_say(nbytes: int, dev: Any) -> None:
    """(324) one line a boot: how much of the stage pool is paused / resumed without its content."""
    if _SCRATCH.get("said"):
        return
    _SCRATCH["said"] = True
    log(f"{LINE} SCRATCH-NOBACKUP card={dev}: {int(nbytes) >> 20} MiB of the stage pool (K/V pages, indexer keys, key rings, GDN state: what every "
        f"ARM zeroes) are paused and resumed WITHOUT their content -- no copy to system RAM at the END, none back at the ARM "
        f"({SCRATCH_NOBACKUP_ENV}=0 = the whole pool is copied, as before; formhp-pf2b-v100pool-nobackup-1128)")


class Pools:
    """Per layer of the stage: GDN ssm state fp32 [slots+1, Hv, V, K] + conv state fp16 [slots+1, qkv, w-1]; QSA K / V fp16 caches per kv
    head [pages+1, 64, 1, 256] (the wheel's page4 route, kv_cache_dtype "auto", takes ONE kv head per call; filled from the home's int8_g64:
    code x scale exact in fp32, cast to fp16 with <= 0.5 ulp rounding, clamped at +-65504) + indexer keys fp16 [ipages+1, 64, 1, 128]."""

    def __init__(self, spec: StageSpec, pages: Pages, dev, *, pre: bool = False):
        g = spec.g
        S = spec.nslots + 1
        self.ssm: Dict[int, torch.Tensor] = {}
        self.conv: Dict[int, torch.Tensor] = {}
        self.kc: Dict[int, List[torch.Tensor]] = {}
        self.vc: Dict[int, List[torch.Tensor]] = {}
        self.ik: Dict[int, torch.Tensor] = {}
        # EPISODE-scoped, allocated in the ARM's quiet window, freed with the pools -- never held at boot: the raw-key ring per QSA layer
        # [slots+1, R, idx_dim] fp16 (the open tail group's keys; slot = request slot, scratch last; BOTH forms), and with the wheel pre-indexer (``pre``) the RoPE
        # cos|sin table [rows, rotary_dim] fp32 (one per card), the RAW k / q norm weights (w, the kernel adds 1) per QSA layer
        self.ks: Dict[int, torch.Tensor] = {}
        self.wraw: Dict[int, Dict[str, torch.Tensor]] = {}
        # (266) the number probe's tap: row 0 of the attention block's input of every layer (written inside the layer's graph), fp16 [hidden]
        self.fp_tap: Dict[int, torch.Tensor] = {}
        # (264) the RAW weights of the layer's two HC norms (EVERY layer kind has both), fp16 [hc_dim] each -- what the wheel's HC kernels read
        self.hcraw: Dict[int, Dict[str, torch.Tensor]] = {}
        self.cos_sin: Optional[torch.Tensor] = None
        for l, kind in zip(range(*spec.layers), spec.kinds):
            if "hidden" in g:
                self.fp_tap[l] = torch.zeros(g["hidden"], dtype=torch.float16, device=dev)
            if "hc_dim" in g:
                self.hcraw[l] = {k: torch.zeros(g["hc_dim"], dtype=torch.float16, device=dev) for k in HC_NORMS}
            if kind != "gdn" and pre:
                self.wraw[l] = {"qsa.idx_q_raw": torch.zeros(g["idx_dim"], dtype=torch.float16, device=dev),
                                "qsa.idx_k_raw": torch.zeros(g["idx_dim"], dtype=torch.float16, device=dev)}
        # formhp-pf2b-v100pool-nobackup-1128 (324): the tensors EVERY ARM zeroes (:meth:`zero_`, called by ``_alloc_rewired``: "a previous
        # episode's state / KV must not leak into this one") -- allocated where the saver pauses and resumes them WITHOUT their content
        # (:func:`scratch_alloc`); exactly the six groups ``zero_`` names, nothing else of the stage
        self.scratch_bytes = 0
        with scratch_alloc(dev) as _scr:
            for l, kind in zip(range(*spec.layers), spec.kinds):
                if kind == "gdn":
                    self.ssm[l] = torch.zeros(S, g["gdn_hv"], g["gdn_dv"], g["gdn_dk"], dtype=torch.float32, device=dev)
                    self.conv[l] = torch.zeros(S, g["gdn_qkv"], g["conv_w"] - 1, dtype=torch.float16, device=dev)
                else:
                    mk = lambda: torch.zeros(pages.pages_total, g["kv_page"], 1, g["head_dim"], dtype=torch.float16, device=dev)   # noqa: E731
                    self.kc[l] = [mk() for _ in range(g["hkv"])]
                    self.vc[l] = [mk() for _ in range(g["hkv"])]
                    self.ik[l] = torch.zeros(pages.ipages_total, g["kv_page"], 1, g["idx_dim"], dtype=torch.float16, device=dev)
                    self.ks[l] = torch.zeros(S, g["idx_ratio"], g["idx_dim"], dtype=torch.float16, device=dev)     # R-C: both forms carry the ring tail to the host
        self.scratch = bool(_scr)
        if self.scratch:
            self.scratch_bytes = sum(int(t.numel()) * int(t.element_size()) for t in self._zeroed())
            scratch_say(self.scratch_bytes, dev)
        if pre and self.wraw:
            _inv, _m = stage_rope(spec, int(g["rotary_dim"]), dev)        # (406) the table of the episode's staged-YaRN stage
            self.cos_sin = rope_cos_sin_table(rope_rows(spec), g["rotary_dim"], spec.rope_theta, dev, inv=_inv, mscale=_m)

    def rope_refresh(self, spec: StageSpec) -> int:
        """(406) A held stage's next episode: the pre-indexer's table with THIS episode's angles, written in place (the wheel kernel's graphs hold
        the table). -> rows written (0 = no table)."""
        if self.cos_sin is None:
            return 0
        rows, rd = int(self.cos_sin.shape[0]), int(self.cos_sin.shape[1])
        inv, m = stage_rope(spec, rd, self.cos_sin.device)
        rope_cos_sin_table(rows, rd, spec.rope_theta, self.cos_sin.device, inv=inv, mscale=m, out=self.cos_sin)
        return rows

    def _zeroed(self) -> List[torch.Tensor]:
        """The tensors :meth:`zero_` zeroes (the stage's state and K/V of an episode) -- and ONLY these lie in the scratch allocation ((324))."""
        out: List[torch.Tensor] = []
        for d in (self.ssm, self.conv, self.ik, self.ks):
            out.extend(d.values())
        for d in (self.kc, self.vc):
            for ts in d.values():
                out.extend(ts)
        return out

    def zero_(self) -> None:
        for t in self._zeroed():
            t.zero_()


class PartFactory:
    """Interface of the part builders: ``parts(layer, kind, acts, meta, pools, w, first, last) -> [Part]`` in STAGE_PARTS order (+ head / tail)."""

    name = "abstract"
    needs_weights = True

    def parts(self, layer: int, kind: str, acts: Acts, meta: Meta, pools: Pools, w: Mapping[str, torch.Tensor], *, first: bool,
              last: bool) -> List[Part]:
        raise NotImplementedError


class OneCatParts(PartFactory):
    """The 1Cat kernels of the native probe (attnbench_v100_native: wheel ops.hc / causal_conv1d_fn with static metadata / flash_qla sm70
    with validate_cu_seqlens=False / fla rmsnorm_fn gated / QSA qsa_select_paged_tokens + qsa_sparse_paged_attention page4 / cuBLAS fp16),
    called exactly as the probe calls them, on the stage's static buffers. GDN prep = the wheel's fused_post_conv_prep (split + l2norm +
    gating, one Triton kernel) when importable, else the same math in torch (named in ``self.forms``)."""

    name = "1cat"

    def __init__(self, spec: StageSpec, routed: Optional[Callable[..., None]] = None):
        self.spec, self.g = spec, spec.g
        nat = load_onecat()
        ops, errors = nat.load_native_ops(cuda_ok=True)
        errors.pop("deferred", None)
        need = {"qsa": ops.qsa, "gdn": ops.gdn, "hc": ops.hc, "conv": ops.conv}
        miss = [k for k, v in need.items() if v is None]
        if miss:
            raise StageRefused(f"1Cat ops not importable: {miss} ({ {k: errors.get(k) for k in miss} })")
        if getattr(ops, "norm", None) is None:
            import importlib

            ops.norm = importlib.import_module("vllm.model_executor.layers.fla.ops.layernorm_guard")
        self.ops, self.nat = ops, nat
        self.forms: Dict[str, str] = {}
        try:
            import importlib

            self.prep = importlib.import_module("vllm.model_executor.layers.fla.ops.fused_gdn_prefill_post_conv").fused_post_conv_prep
            self.forms["gdn.gating"] = "fused_post_conv_prep"
        except Exception as exc:  # noqa: BLE001 -- named; the torch form is captured just as well
            self.prep = None
            self.forms["gdn.gating"] = f"torch l2norm+gating ({type(exc).__name__})"
        # the pre-indexer (design v100-attention-pf2b-design-1109 section 4.1): importable CUDA-free under the same stubs; assumptions checked
        # here; a failure keeps the NAMED torch F4 form (never a switch, never silent)
        self.pre, why = load_pre_indexer(spec.g)
        self.uses_pre = self.pre is not None
        self.jit_ms: Optional[float] = None          # the Triton compile time of the first pre-indexer call (0.0 = a cache HIT); None = the kernel did not run
        self.first_call_ms: Optional[float] = None   # the raw wall time of that first call
        self.forms["idx.prep"] = "wheel qsa_pre_indexer" if self.uses_pre else f"torch F4 ({why})"
        log(f"{LINE} IDX-PREP rank={spec.rank} episode={spec.episode} form={self.forms['idx.prep']}")
        self.routed = routed
        if spec.moe in ("owners", "local") and routed is None:
            raise StageRefused("moe.routed: the owner channel of the routed experts is not wired (REAL_RUNNER) -- a serving stage without it "
                               "would drop the routed experts")
        self._inv_freq: Dict[Any, torch.Tensor] = {}
        self._ms: Dict[Any, torch.Tensor] = {}          # (406) the staged-YaRN attention scale per (device, rotary_dim): a one-element fp32 tensor
        self._sb: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}

    def rope_refresh(self, spec: StageSpec) -> int:
        """(406) A held stage's next episode: the QSA layers' inverse frequencies and scale of THIS episode's staged-YaRN stage, written into the
        tensors the recorded graphs read (same addresses, new values). -> tensors written."""
        n = 0
        for key, inv in self._inv_freq.items():
            new, m = stage_rope(spec, int(key[1]), inv.device)
            inv.copy_(new)
            self._ms[key].fill_(m)
            n += 1
        self.spec = dataclasses.replace(self.spec, rope_stage=int(spec.rope_stage), rope_inv=tuple(spec.rope_inv), rope_mscale=float(spec.rope_mscale))
        return n

    def _state_bufs(self, n: int, dev) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.g
        if (n, str(dev)) not in self._sb:
            mk = lambda: torch.zeros(n, g["gdn_hv"], g["gdn_dv"], g["gdn_dk"], dtype=torch.float32, device=dev)   # noqa: E731
            self._sb[(n, str(dev))] = (mk(), mk())
        return self._sb[(n, str(dev))]

    # -- HC (wheel Qwen4ExpDecoderLayer.forward / GatedResidual) -------------------------------------------------------------------
    def _project(self, xn, w, pre: str, a: Acts):
        g, ops = self.g, self.ops
        lr, hc = g["hc_lowrank"], g["hc_count"]
        dl = torch.nn.functional.linear(xn, w[f"{pre}.down"])
        lora, inj, _ = dl.split([lr, hc, g["hc_pad"]], dim=-1)
        lora = ops.hc._hc_silu(lora.contiguous(), hc)
        gate = torch.nn.functional.linear(lora, w[f"{pre}.up"])
        a.blk_in.copy_(ops.hc._hc_gate_mix(xn, gate, hc))
        a.inj.copy_(inj)

    def _mix(self, a: Acts, w, pre: str, nw: Optional[torch.Tensor] = None) -> None:
        # (264) ``nw`` = the norm's RAW weight (the kernel adds the 1); without it the table's (the form before)
        xn = self.ops.hc._grouped_gemma_rmsnorm(a.h, w[f"{pre}.norm"] if nw is None else nw, self.g["rms_eps"], self.g["hc_count"])
        self._project(xn, w, pre, a)

    def _combine_and_mix(self, a: Acts, w, pre: str, blk, inj, nw: Optional[torch.Tensor] = None) -> None:
        h, xn = self.ops.hc._hc_combine_norm(a.h, blk, inj, w[f"{pre}.norm"] if nw is None else nw, self.g["rms_eps"], self.g["hc_count"])
        a.h.copy_(h)
        self._project(xn, w, pre, a)

    def parts(self, layer, kind, a: Acts, m: Meta, pools: Pools, w, *, first: bool, last: bool) -> List[Part]:
        g, ops, lin = self.g, self.ops, torch.nn.functional.linear
        W, n = a.W, m.n
        mv = m.v
        P: List[Part] = []
        if first:
            def hc_in():
                a.h.copy_(a.x_in)
            P.append(Part(HEAD_PART, hc_in))

        _tap = (getattr(pools, "fp_tap", None) or {}).get(layer)      # (266) the number probe's tap of this layer (a static buffer)
        _hcr = (getattr(pools, "hcraw", None) or {}).get(layer) or {}      # (264) the norms' RAW weights (static buffers of the pools)
        nw_attn, nw_mlp = _hcr.get("hc_attn.norm"), _hcr.get("hc_mlp.norm")

        def hc_attn():
            if first:
                self._mix(a, w, "hc_attn", nw_attn)          # the stage's HC stream arrives combined (the upstream applied its last combine)
            else:
                self._combine_and_mix(a, w, "hc_attn", a.pend_blk, a.pend_inj, nw_attn)
            a.pend_inj.copy_(a.inj)
            if _tap is not None:
                _tap.copy_(a.blk_in[0])             # (266) row 0 of the attention block's input: blk_in is the MLP's later
        P.append(Part("dense.hc_attn", hc_attn))

        if kind == "gdn":
            hk, hv, dk, dv = g["gdn_hk"], g["gdn_hv"], g["gdn_dk"], g["gdn_dv"]
            nq = hk * dk
            ssm, cst = pools.ssm[layer], pools.conv[layer]
            init, fsb = self._state_bufs(n, a.x_in.device)     # shared by every GDN layer (the replays run in order)
            meta_ns = _ConvMeta(mv["bp"], mv["tco"], m.P)

            P.append(Part("gemm.gdn_qkvz", lambda: torch.matmul(a.blk_in, w["gdn.qkvz"].t(), out=a.qkvz)))
            P.append(Part("gemm.gdn_ba", lambda: torch.matmul(a.blk_in, w["gdn.ba"].t(), out=a.ba)))

            def conv():
                x = a.qkvz[:, : g["gdn_qkv"]].t()      # (dim, W) view of channel-last storage, x.stride(0) == 1
                out = ops.conv.causal_conv1d_fn(x, w["gdn.conv"], None, cst, mv["cu"], cache_indices=mv["slot32"],
                                                has_initial_state=mv["has_init_b"], activation="silu", metadata=meta_ns)
                a.conv.copy_(out.t())
            P.append(Part("gdn.conv", conv))

            def gating():
                b, av = a.ba[:, : hv].contiguous(), a.ba[:, hv:].contiguous()
                if self.prep is not None:
                    q, k, v, gg, beta = self.prep(a.conv, av, b, w["gdn.A_log"], w["gdn.dt_bias"], hk, dk, dv, apply_l2norm=True)
                    a.q.view(W, hk, dk).copy_(q)
                    a.k.view(W, hk, dk).copy_(k)
                    a.v.view(W, hv, dv).copy_(v)
                    a.gg.view(W, hv).copy_(gg)
                    a.beta.view(W, hv).copy_(beta)
                    return
                q = a.conv[:, :nq].view(W, hk, dk).float()
                k = a.conv[:, nq: 2 * nq].view(W, hk, dk).float()
                a.q.view(W, hk, dk).copy_(q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6))
                a.k.view(W, hk, dk).copy_(k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6))
                a.v.view(W, hv, dv).copy_(a.conv[:, 2 * nq:].view(W, hv, dv))
                a.gg.view(W, hv).copy_(-torch.exp(w["gdn.A_log"]) * torch.nn.functional.softplus(av.float() + w["gdn.dt_bias"].float()))
                a.beta.view(W, hv).copy_(torch.sigmoid(b.float()))
            P.append(Part("gdn.gating", gating))

            def state_in():
                torch.index_select(ssm, 0, mv["slot64"], out=init)
                init.mul_(mv["has_init"].to(torch.float32).view(n, 1, 1, 1))
            P.append(Part("gdn.state_in", state_in))

            def chunk():
                o, fs = ops.gdn(a.q, a.k, a.v, a.gg, a.beta, mv["cu"], initial_state=init, output_final_state=True, validate_cu_seqlens=False,
                                output=a.core)
                fsb.copy_(fs)                              # every tensor that crosses parts is STATIC (a gap may sit between them)
                if o.data_ptr() != a.core.data_ptr():
                    a.core.copy_(o)
            P.append(Part("gdn.chunk", chunk))
            P.append(Part("gdn.state_out", lambda: ssm.index_copy_(0, mv["slot64"], fsb)))

            gate = str(getattr(self.spec, "gdn_gate", GDN_GATE_DEFAULT))      # (268) the MODEL's output gate, never the kernel's default

            def norm():
                z = a.qkvz[:, g["gdn_qkv"]:].reshape(W * hv, dv)
                a.normed.copy_(ops.norm.rmsnorm_fn(a.core.view(W * hv, dv), w["gdn.norm"], None, z=z, eps=g["rms_eps"], group_size=None,
                                                   norm_before_gate=True, activation=gate))
            P.append(Part("gdn.norm", norm))
            P.append(Part("gemm.gdn_out", lambda: torch.matmul(a.normed.view(W, hv * dv), w["gdn.out"].t(), out=a.blk_out)))
        else:
            hq, hkv, hd, rd = g["hq"], g["hkv"], g["head_dim"], g["rotary_dim"]
            kc, vc, ik = pools.kc[layer], pools.vc[layer], pools.ik[layer]
            key = (a.x_in.device, rd)
            if key not in self._inv_freq:
                # (406) the angles of the spec's staged-YaRN stage (stage 1: the plain rope_theta arithmetic of before); a held stage's later episodes
                # get theirs written into THESE tensors (``rope_refresh``)
                _inv0, _m0 = stage_rope(self.spec, rd, a.x_in.device)
                self._inv_freq[key] = _inv0
                self._ms[key] = torch.full((1,), float(_m0), dtype=torch.float32, device=a.x_in.device)
            inv, ms = self._inv_freq[key], self._ms[key]
            P.append(Part("gemm.qkv", lambda: torch.matmul(a.blk_in, w["qsa.qkv"].t(), out=a.qkv)))

            def qk_norm_rope():
                q = a.qkv[:, : hq * hd].view(W, hq, hd).float()
                k = a.qkv[:, 2 * hq * hd: 2 * hq * hd + hkv * hd].view(W, hkv, hd).float()
                q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + g["rms_eps"]) * w["qsa.q_norm"].float()
                k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + g["rms_eps"]) * w["qsa.k_norm"].float()
                a.qh.copy_(_rope(q, mv["pos"], inv, rd, ms))
                a.kh.copy_(_rope(k, mv["pos"], inv, rd, ms))
            P.append(Part("qsa.qk_norm_rope", qk_norm_rope))
            P.append(Part("gemm.idx_proj", lambda: torch.matmul(a.blk_in, w["qsa.idx"].t(), out=a.idxp)))
            nih, idd, R = g["idx_heads"], g["idx_dim"], g["idx_ratio"]

            if self.pre is not None:
                # wheel qsa_pre_indexer (sm70 route): q Gemma-norm + neox RoPE -> a.qi; per completed group the fp32 mean -> fp16 -> k Gemma-norm ->
                # RoPE at the group's FIRST position -> the compressed cell of the group's LAST row (ck_end); work item 0 of each request commits the
                # raw-key ring. Raw norm weights (the kernel adds 1), 1D positions (text-only, the planner / ARM guarantee it), fp32 cos|sin table.
                ks, cs, wr = pools.ks[layer], pools.cos_sin, pools.wraw[layer]
                pre_fn = self.pre

                def idx_prep():
                    t0 = time.perf_counter() if self.jit_ms is None else 0.0
                    pre_fn(a.idxp[:, : nih * idd], a.idxp[:, nih * idd: nih * idd + idd], mv["pos"], cs, wr["qsa.idx_q_raw"], wr["qsa.idx_k_raw"],
                        g["rms_eps"], a.qi, ks, mv["ks_slot"], mv["slot32"].view(n, 1), mv["cu"], mv["pos"], ik, mv["ck_end"],
                        mv["k_work"].view(-1, 2), compress_ratio=R, mrope_section=None, rope_pos_offset=None)
                    if self.jit_ms is None:     # the first call of the process = the Triton JIT (warm-up, outside any capture); host wall time
                        self.first_call_ms = (time.perf_counter() - t0) * 1e3
                        self.jit_ms = self.first_call_ms if self.first_call_ms > JIT_MISS_MS else 0.0
                P.append(Part("idx.q_norm_rope", idx_prep))

                def kv_append():
                    v = a.qkv[:, 2 * hq * hd + hkv * hd:].view(W, hkv, hd)
                    for h in range(hkv):
                        kc[h].view(-1, hd).index_copy_(0, mv["kv_loc"], a.kh[:, h])
                        vc[h].view(-1, hd).index_copy_(0, mv["kv_loc"], v[:, h].contiguous())
            else:
                def idx_q():     # F4 (torch fallback): qsa_indexer.project_qk (non-fused form): q_layernorm (Gemma, effective weight) + RoPE
                    q = a.idxp[:, : nih * idd].view(W, nih, idd).float()
                    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + g["rms_eps"]) * w["qsa.idx_q_norm"].float()
                    a.qi.copy_(_rope(q, mv["pos"], inv, rd, ms))
                P.append(Part("idx.q_norm_rope", idx_q))

                def kv_append():
                    v = a.qkv[:, 2 * hq * hd + hkv * hd:].view(W, hkv, hd)
                    for h in range(hkv):
                        kc[h].view(-1, hd).index_copy_(0, mv["kv_loc"], a.kh[:, h])
                        vc[h].view(-1, hd).index_copy_(0, mv["kv_loc"], v[:, h].contiguous())
                    # F4: _compress_planned_groups (extend form): members = the group's R rows (micro-batches are cut on the grain), fp32 mean
                    # (average_pool_qsa_keys), normalize_compressed_keys (k_layernorm + RoPE at the first member's position), stored at the group
                    # START; rows that start no complete group write the scratch cell (idx_loc)
                    tk = a.idxp[:, nih * idd: nih * idd + idd]
                    ik.view(-1, idd).index_copy_(0, mv["idx_loc"],
                                                 compress_group_keys(tk, mv["pos"], w["qsa.idx_k_norm"], inv, rd, g["rms_eps"], R, ms).to(ik.dtype))
                    # R-C (H5): the torch rebuild fills the ring too -- ONLY the open tail rows (what the host needs), a fixed-shape copy (unused entries go to
                    # the scratch slot), so the handshake's qsa may be 1 for this form as well
                    pools.ks[layer].view(-1, idd).index_copy_(0, mv["ks_tail"], tk.index_select(0, mv["ks_rows"]))
            P.append(Part("qsa.kv_append", kv_append))

            def select():
                r = ops.qsa.qsa_select_paged_tokens(a.qi, ik, mv["ibt"].view(n, m.ippr), mv["t2r"], mv["pos"], mv["seqlens"], g["idx_budget"],
                                                    g["idx_ratio"], query_start_loc_cpu=m.qsl_cpu, max_seq_len=self.spec.max_seq)
                if a.sel.shape != r.shape or a.sel.dtype != r.dtype:    # L2: never re-allocated (a captured graph holds the old address) -- refused
                    raise StageRefused(f"idx.select answered {tuple(r.shape)} {r.dtype}, the static buffer is {tuple(a.sel.shape)} {a.sel.dtype}")
                a.sel.copy_(r)
            P.append(Part("idx.select", select, host_planned=True))
            per_kv, HG = hq // hkv, g["head_group"]
            qs = [torch.zeros(W, HG, hd, dtype=torch.float16, device=a.x_in.device) for _ in range(0, hq, HG)]
            os_ = [torch.zeros_like(t) for t in qs]

            def rows():
                for j, h0 in enumerate(range(0, hq, HG)):
                    qs[j].copy_(a.qh[:, h0: h0 + HG])
                    kvh = h0 // per_kv
                    ops.qsa.qsa_sparse_paged_attention(qs[j], kc[kvh], vc[kvh], a.sel, mv["bt"].view(n, m.ppr), mv["t2r"], out=os_[j],
                                                       query_positions=mv["pos"], sequence_lengths=mv["seqlens"], kv_cache_dtype="auto",
                                                       k_scale=1.0, v_scale=1.0)
                    a.attn[:, h0: h0 + HG].copy_(os_[j])
            P.append(Part("qsa.rows.std", rows))

            def gate():
                gt = a.qkv[:, hq * hd: 2 * hq * hd]
                torch.mul(a.attn.view(W, hq * hd), torch.sigmoid(gt), out=a.gated)
            P.append(Part("qsa.gate", gate))
            P.append(Part("gemm.o_proj", lambda: torch.matmul(a.gated, w["qsa.o"].t(), out=a.blk_out)))

        def hc_mlp():
            self._combine_and_mix(a, w, "hc_mlp", a.blk_out, a.pend_inj, nw_mlp)
            a.pend_inj.copy_(a.inj)
        P.append(Part("dense.hc_mlp", hc_mlp))

        def router():
            torch.matmul(a.blk_in.float(), w["router"].float().t(), out=a.logits)
            p = torch.softmax(a.logits, dim=-1)
            tw, ti = torch.topk(p, g["top_k"], dim=-1)
            a.topk_w.copy_(tw / tw.sum(-1, keepdim=True))       # norm_topk_prob
            a.topk_ids.copy_(ti)
        P.append(Part("dense.router", router))

        def shared():
            torch.matmul(a.blk_in, w["shared.gate_up"].t(), out=a.gu)
            si = g["shared_inter"]
            hs = torch.nn.functional.silu(a.gu[:, :si]) * a.gu[:, si:]
            torch.matmul(hs, w["shared.down"].t(), out=a.shared)
            a.shared.mul_(torch.sigmoid(lin(a.blk_in, w["shared.expert_gate"])))
        P.append(Part("dense.shared", shared))

        if self.spec.moe == "zero":
            P.append(Part("moe.routed", lambda: a.routed.zero_()))
        elif self.spec.moe == "local":
            P.append(Part("moe.routed", lambda: self.routed(layer, a.blk_in, a.topk_ids, a.topk_w, a.routed)))
        else:
            # the owners' exchange (StageMoeSender: stream waits on the partials + flag writes of the EPISODE'S windows) cannot be baked into a graph made
            # at boot: it is the one named gap of the layer (graph | routed | graph), bound per episode through :class:`RoutedSlot`
            P.append(Part("moe.routed", lambda: self.routed(layer, a.blk_in, a.topk_ids, a.topk_w, a.routed), eager=True))
        P.append(Part("moe.combine", lambda: (torch.add(a.shared, a.routed, out=a.pend_blk))))
        aux_layers = sorted(int(x) for x in (self.spec.aux or {}).get("layers", ()))
        if layer in aux_layers:
            j = aux_layers.index(layer)
            buf = aux_buffer(a, len(aux_layers), g)

            def aux():   # A4: the DFLASH capture = mean over the HC streams of the COMPLETED layer (the pending MLP combine applied)
                hc = ops.hc._hc_combine(a.h, a.pend_blk, a.pend_inj, g["hc_count"])
                buf[j].copy_(hc.view(W, g["hc_count"], g["hidden"]).float().mean(dim=1))
            P.append(Part(AUX_PART, aux))
        if last:
            P.append(Part(TAIL_PART, lambda: a.y.copy_(ops.hc._hc_combine(a.h, a.pend_blk, a.pend_inj, g["hc_count"]))))
        return P


def _rope(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, rd: int, ms: Optional[torch.Tensor] = None) -> torch.Tensor:
    """neox RoPE on the first ``rd`` dims of the last axis (x [W, heads, dim] float, pos [W] int64). ``ms`` ((406)): the staged-YaRN attention scale
    of the episode's stage as a one-element fp32 tensor -- the host's cos / sin rows carry it (``_stage_rows``: cos * m | sin * m); 1.0 at stage 1
    (x * 1.0 is exact: the bytes of before). A TENSOR, not a number: the stage's graphs are recorded at boot and read its value at every replay."""
    f = pos.float()[:, None] * inv[None, :]
    cos, sin = torch.cos(f)[:, None, :], torch.sin(f)[:, None, :]
    if ms is not None:
        cos, sin = cos * ms, sin * ms
    x1, x2, rest = x[..., : rd // 2], x[..., rd // 2: rd], x[..., rd:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)


def compress_group_keys(tk: torch.Tensor, pos: torch.Tensor, k_norm_w: torch.Tensor, inv: torch.Tensor, rd: int, eps: float, ratio: int,
                        ms: Optional[torch.Tensor] = None) -> torch.Tensor:
    """F4 key compression, torch form of the host's ``_compress_planned_groups`` (extend form) for one block of ``W`` rows.

    ``tk`` [W, idd] the rows' raw index keys (the k part of idx_proj), ``pos`` [W] int64 their positions, ``k_norm_w`` [idd] the EFFECTIVE k_layernorm
    weight (Gemma style, 1 + w), ``inv`` the attention RoPE's inverse frequencies, ``rd`` its rotary dim. Returns float32 [W, idd]: row ``i`` is the
    compressed key of the group whose members are rows ``i .. i + ratio - 1`` (clamped to the last row): the fp32 mean (``average_pool_qsa_keys``, but
    NOT cast back to the key dtype before the norm -- the one allowed difference to the host), ``normalize_compressed_keys`` (k_layernorm, then RoPE
    at the position of the FIRST member = ``pos[i]``). Which rows are stored is :func:`group_store_locs`' business. Pinned against the host's own code
    by test_formhp_v100_f4_compress_1109 (tolerance, never bit equality); a later kernel replacement keeps this signature."""
    W, idd = tk.shape
    mem = (torch.arange(W, device=tk.device)[:, None] + torch.arange(ratio, device=tk.device)[None, :]).clamp_max(W - 1)
    pooled = tk[mem].float().mean(dim=1)
    pooled = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + eps) * k_norm_w.float()
    return _rope(pooled.view(W, 1, idd), pos, inv, rd, ms).view(W, idd)


def group_store_locs(pos: torch.Tensor, seg_end: int, ratio: int, icell0: Any, scratch: Any, wrap: Optional[int] = None) -> torch.Tensor:
    """F4 placement (formhp_pf2b_exec.ck_locs): a group's compressed key sits at its START row (``pos % ratio == 0``) in cell ``icell0 + pos // ratio``,
    and is written only when the group is COMPLETE inside the segment (``pos + ratio - 1 < seg_end``); every other row writes the scratch cell.
    ``wrap`` (D1): the page size when the request is the SCRATCH request -- its slots wrap inside its one page (``(pos // ratio) % wrap``)."""
    start = (pos % ratio == 0) & (pos + ratio - 1 < seg_end)
    slot = pos // ratio
    if wrap:
        slot = slot % int(wrap)
    return torch.where(start, icell0 + slot, torch.full_like(pos, scratch))


def rope_rows(spec: "StageSpec") -> int:
    """Rows of the pre-indexer's cos|sin table: sized after the episode's ``prefix_end`` (not the model's maximum length; the planner books
    ``prefix_end * 256 B``) and at least the widest captured width (the prime starts at position 0)."""
    return max(spec.prefix_end, max((int(w) for w, _n in spec.shapes), default=1), 1)


def stage_rope(spec: Any, rd: int, dev: Any) -> Tuple[torch.Tensor, float]:
    """(406) (inverse frequencies [rd // 2] fp32 on ``dev``, attention scale) of the spec's staged-YaRN stage. Stage 1 (or no angles sent): the plain
    ``rope_theta`` RoPE, the arithmetic of before, scale 1.0. A stage > 1 with the ARM's angles: the host's own numbers, bit for bit
    (formhp_pf2b_order cells -17 / -18) -- this card never recomputes the YaRN formula."""
    inv_in = tuple(getattr(spec, "rope_inv", ()) or ())
    if int(getattr(spec, "rope_stage", 1) or 1) > 1 and inv_in:
        if len(inv_in) != int(rd) // 2:
            raise StageRefused(f"staged-YaRN stage {int(spec.rope_stage)}: {len(inv_in)} angles for rotary_dim {int(rd)}")
        return torch.tensor([float(x) for x in inv_in], dtype=torch.float32, device=dev), float(getattr(spec, "rope_mscale", 1.0) or 1.0)
    return 1.0 / (float(spec.rope_theta) ** (torch.arange(0, rd, 2, dtype=torch.float32, device=dev) / rd)), 1.0


def rope_key_of(spec: Any) -> Tuple[Any, ...]:
    """What the RoPE numbers of a stage depend on: (theta, stage, scale, angles). Equal key = the held stage's values stand."""
    st = max(1, int(getattr(spec, "rope_stage", 1) or 1))
    inv_in = tuple(float(x) for x in (getattr(spec, "rope_inv", ()) or ())) if st > 1 else ()
    return (float(spec.rope_theta), st if inv_in else 1, float(getattr(spec, "rope_mscale", 1.0) or 1.0) if inv_in else 1.0, inv_in)


def rope_cos_sin_table(rows: int, rd: int, theta: float, dev: Any, chunk: int = 16384, *, inv: Optional[torch.Tensor] = None,
                       mscale: float = 1.0, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The pre-indexer's RoPE table [rows, rd] fp32: cos of the ``rd // 2`` pairs, then sin (the kernel reads ``pos * rd + pair`` and ``+ rd // 4``).
    The SAME arithmetic as ``_rope`` (angle = pos * inv_freq in fp32), as a table, built in chunks so the temporaries stay small (the build runs
    inside the ARM's quiet window). (406) ``inv`` / ``mscale``: a staged-YaRN stage's angles and scale (``stage_rope``; default = the plain
    ``theta`` RoPE, scale 1.0 -- the table of before); ``out``: refill THIS table in place (a held stage: the graphs hold its address)."""
    if inv is None:
        inv = 1.0 / (float(theta) ** (torch.arange(0, rd, 2, dtype=torch.float32, device=dev) / rd))
    if out is not None:
        if tuple(out.shape) != (int(rows), int(rd)):
            raise StageRefused(f"RoPE table refill: the held table is {tuple(out.shape)}, asked {(int(rows), int(rd))}")
        tab = out
    else:
        tab = torch.empty(int(rows), rd, dtype=torch.float32, device=dev)
    m = float(mscale)
    for r0 in range(0, int(rows), int(chunk)):
        r1 = min(int(rows), r0 + int(chunk))
        f = torch.arange(r0, r1, dtype=torch.float32, device=dev)[:, None] * inv[None, :]
        if m == 1.0:
            tab[r0:r1, : rd // 2] = torch.cos(f)
            tab[r0:r1, rd // 2:] = torch.sin(f)
        else:
            tab[r0:r1, : rd // 2] = torch.cos(f) * m
            tab[r0:r1, rd // 2:] = torch.sin(f) * m
    return tab


class _ConvMeta:
    """causal_conv1d_fn's ``metadata=`` (vLLM's compute_causal_conv1d_metadata shape, BLOCK_M 8), over the STATIC bp / tco views."""

    def __init__(self, bp: torch.Tensor, tco: torch.Tensor, tot: int):
        self.batch_ptr, self.token_chunk_offset_ptr = bp, tco
        self.nums_dict = {8: dict(tot=int(tot), mlist=None, mlist_len=int(tot), offsetlist=None, batch_ptr=bp, token_chunk_offset_ptr=tco)}


# =====================================================================================================================================
# a layer's graph(s)
# =====================================================================================================================================
class LayerGraph:
    """One (layer, width, nreq): the parts captured as ONE graph, or -- when a part refuses the capture -- ordered pieces [graph | eager gap |
    graph ...]. ``replay()`` is the only way the stage runs a layer. Order of attempts: the layer is split only at host-planned parts (nreq > 1);
    each remaining run is captured whole; a run whose capture fails is probed part by part (probe graphs are thrown away), consecutive
    capturable parts are captured together again and every refusing part becomes a NAMED gap with its reason."""

    def __init__(self, key: Tuple[int, int, int], parts: Sequence[Part], ops: Any, *, warmup: int = 2):
        self.key = key
        self.gaps: List[Tuple[str, str]] = []
        self.pieces: List[Tuple[str, Callable[[], None]]] = []   # ("graph", replay) | ("eager", fn), in part order
        self.probes = 0
        nreq = key[2]
        with ops.warmup_ctx():           # warm-up: Triton autotune / route choice / lazy loads happen here, never inside a capture
            for _ in range(int(warmup)):
                for p in parts:
                    p.fn()
        runs: List[Any] = [[]]
        for p in parts:
            if (p.host_planned and nreq > 1) or p.eager:
                runs.append(p)
                runs.append([])
            else:
                runs[-1].append(p)
        for r in runs:
            if isinstance(r, Part):
                self._gap(r, "the owner channel's exchange (eager by design)" if r.eager else "host-planned (query_start_loc_cpu) with nreq > 1")
            elif r:
                self._run(r, ops)

    def _gap(self, p: Part, why: str) -> None:
        self.pieces.append(("eager", p.fn))
        self.gaps.append((p.name, why))

    def _run(self, run: List[Part], ops: Any) -> None:
        try:
            self.pieces.append(("graph", ops.capture([q.fn for q in run])))
            return
        except Exception:  # noqa: BLE001 -- find the part(s) that refuse it, by name
            pass
        ok: List[Part] = []
        for p in run:
            self.probes += 1
            try:
                ops.capture([p.fn])
                ok.append(p)
            except Exception as exc:  # noqa: BLE001
                if ok:
                    self.pieces.append(("graph", ops.capture([q.fn for q in ok])))
                    ok = []
                self._gap(p, f"capture refused: {type(exc).__name__}: {str(exc)[:120]}")
        if ok:
            self.pieces.append(("graph", ops.capture([q.fn for q in ok])))

    @property
    def graphs(self) -> int:
        return sum(1 for k, _ in self.pieces if k == "graph")

    def replay(self) -> int:
        """Run the layer; returns the number of eager gap calls (0 when the whole layer is one graph)."""
        n = 0
        for kind, fn in self.pieces:
            fn()
            n += kind == "eager"
        return n


# =====================================================================================================================================
# the stage
# =====================================================================================================================================
@dataclasses.dataclass
class PassTicket:
    man: Manifest
    t_queue: float
    ev_end: Any
    ev_sample: Dict[str, Any]
    rows: int
    gap_calls: int
    sends: int
    late: int
    keep: Any = None


#: the QSA select's logits work space (qsa_select_paged_tokens, capped at the wheel's _LOGITS_WORKSPACE_BYTES): reserved with the pass headroom of every
#: stage that holds a QSA layer; the planner books the same 128 MiB (formhp_pf2b_stages.V100_SELECT_MIB; its constants test compares)
SELECT_WORKSPACE_BYTES = 128 << 20
#: C8: a FIRST pre-indexer call faster than this is a Triton cache HIT (compiling the kernel takes seconds, loading it from the cache
#: milliseconds): jit_ms is reported as 0 then, so ``jit_ms > 0`` on a second run with the same cache is a real finding (JIT-BUILD=0)
JIT_MISS_MS = 500.0
#: H3a: the pass work space reserved in the eager pool at ARM (framed payloads, KV_OUT rows, eager gap temporaries) beyond the planned buffers
HEADROOM_MIN = 64 << 20
#: STATE_IN / KV_IN: prefix rows dequantized per step (int8_g64 -> fp16 cache); bounds the fp32 temporaries to ~7 KiB x 4096 = ~28 MiB, inside
#: HEADROOM_MIN, whatever the prefix (review-v100lease-1109)
STATE_IN_CHUNK = 4096
#: STATE_ARG of a STATE_IN / KV_IN byte payload (formhp_pf2b_exec.STATE_ARG "<iiq": request ordinal, layers, prefix)
STATE_ARG = struct.Struct("<iiq")
#: formhp_pf2b_pools / pdflip.p_layer_split write-back keys (re-stated; the test compares)
WB_K, WB_V, WB_SSM, WB_QK, WB_QS = _PG.WB_K, _PG.WB_V, _PG.WB_SSM, _PG.WB_QK, _PG.WB_QS


def _nb(shape: Sequence[int], dtype: torch.dtype) -> int:
    return _nbytes(tuple(int(x) for x in shape), dtype)


class _Row:
    """A pool row as payload_spec reads it: ``.shape`` (leading row axis first) and ``.dtype`` -- no tensor is made."""

    def __init__(self, shape: Tuple[int, ...], dtype: torch.dtype):
        self.shape, self.dtype = shape, dtype


def ks_tail_positions(segs: Sequence[Any], ratio: int) -> List[Tuple[int, int]]:
    """``(request ordinal, position)`` of the open end group of every segment -- THE shared function (formhp_pf2b_program.ks_tail_positions), called through."""
    return load_program().ks_tail_positions(segs, ratio)


def kv_payload_spec(attn: Sequence[int], gdn: Sequence[int], n_loc: int, n_state: int, n_ck: int, *, gdn_wb: bool,
                    g: Mapping[str, int] = G, n_ks: int = 0) -> List[Tuple[str, Tuple[int, ...], torch.dtype]]:
    """The write-back payload of this card in the wire order: a THIN call of the shared ``formhp_pf2b_program.payload_spec`` (the host's and the 3080's function)
    with this stage's ROW descriptors -- K / V = the int8_g64 packed rows (1, 528) uint8, the compressed key and the ring row (1, 128) bf16 (index_state_dtype),
    GDN state conv (n, 10240, 3) bf16 / temporal (n, 48, 128, 128) fp32. The layout, the keys and the order are the shared function's."""
    row = kv_int8_row_bytes(g["hkv"], g["head_dim"])
    kv = _Row((0, 1, row), torch.uint8)
    ck = _Row((0, 1, g["idx_dim"]), torch.bfloat16)
    conv = _Row((0, g["gdn_qkv"], g["conv_w"] - 1), torch.bfloat16)
    tmp = _Row((0, g["gdn_hv"], g["gdn_dv"], g["gdn_dk"]), torch.float32)
    return load_program().payload_spec(attn, gdn, lambda l: (kv, kv), lambda l: (conv, tmp), n_loc, n_state, gdn_wb=gdn_wb,
                                       qsa_ck=lambda l: ck, n_ck=n_ck, qsa_ks=lambda l: ck, n_ks=n_ks)


def spec_bytes(spec: Sequence[Tuple[str, Tuple[int, ...], torch.dtype]]) -> int:
    return sum(_nb(shp, dt) for _k, shp, dt in spec)


def kv_in_bytes_of(attn: Sequence[int], gdn: Sequence[int], pre: int, g: Mapping[str, int] = G) -> int:
    """THE one formula of the STATE_IN / KV_IN receive buffer (review A1, 12.11.): ``kv_payload_spec`` of the stage's layers at the largest request prefix ``pre`` -- K / V
    int8_g64 + compressed keys of the QSA layers AND the GDN layers' conv / temporal state (gdn_wb), aligned. The card's ``V100Stage.kv_in_bytes`` and the host's ask
    (``formhp_pf2b_exec.EpisodeRun._v100_kv_in_mib``) both call it -- no second formula."""
    pre = int(pre)
    if pre <= 0 or not (attn or gdn):
        return 0
    n_ck = -(-pre // g["idx_ratio"]) if attn else 0
    return _al(spec_bytes(kv_payload_spec(attn, gdn, pre, 1, n_ck, gdn_wb=bool(gdn), g=g)))


@contextlib.contextmanager
def _no_quiet(reason: str):
    """Without a peer (tests, the device test's own process): a quiet window is granted at once."""
    yield


class V100Stage:
    """One segment of one episode on this card. ``ops`` = CudaOps (one per service) or the CPU form of the tests, ``factory`` = the part
    builder (OneCatParts), ``regions(spec)`` maps a remote window (HostRegion, cached by the service), ``windows(nbytes)`` the service's pinned
    stage window, ``quiet(reason)`` = the peer's QUIET WINDOW at its round edge (H3: every allocation / free of the stage happens inside one --
    never a cudaMalloc / empty_cache against the armed idle spin)."""

    def __init__(self, spec: StageSpec, ops: Any, factory: PartFactory, *, regions: Callable[[Dict[str, Any]], Any],
                 windows: Callable[[int], Any], dev: Any, logf: Callable[[str], None] = log,
                 mib_fn: Optional[Callable[[float], None]] = None, guard: Optional[Callable[[], Any]] = None,
                 quiet: Optional[Callable[[str], Any]] = None, lane_index: int = 0,
                 graph_need: Optional[Dict[Any, int]] = None):
        self.spec, self.ops, self.factory, self.dev, self.log = spec, ops, factory, dev, logf
        self.mib_fn, self.guard = mib_fn, guard
        self.quiet_fn = quiet or _no_quiet
        self.lane_index = int(lane_index)
        self._qdepth = 0
        self.quiet_log: List[Tuple[str, float]] = []
        # A12 D-1: the graph pool's bytes a capture of this (layer kinds, shapes) needed LAST time -- the service's dict, kept across episodes (a stage
        # lives for one episode). A known key reserves them in the alloc window and captures outside any window; an unknown key captures per
        # (layer, shape) in a window of its own and measures them.
        self.graph_need: Dict[Any, int] = graph_need if graph_need is not None else {}
        self.graph_reserve_bytes = 0
        self.pool_reserved = False
        self.capture_windows = 0
        self.capture_pool_growth = 0
        self._mem_base = 0 if getattr(ops, "has_mempool", False) else (int(ops.reserved()) if hasattr(ops, "reserved") else 0)
        self.mib = 0
        self.capture_forbidden = False         # S5a: set once the boot capture is done -- any later capture (a shape the boot did not cover) is a named refusal
        self.kept = False                      # v100a12fix-1109: the drain of this episode was NOT proven -- release() keeps everything (never recycled)
        self.kept_mib = 0
        self._kept_refs: Any = None
        self.regions, self.windows = regions, windows
        self.uses_pre = bool(getattr(factory, "uses_pre", False))     # the wheel pre-indexer serves the QSA layers (else torch F4, named)
        self.layers = list(range(*spec.layers))
        self.attn_layers = [l for l, k in zip(self.layers, spec.kinds) if k == "qsa"]
        self.gdn_layers = [l for l, k in zip(self.layers, spec.kinds) if k == "gdn"]
        self.pages = Pages(spec.reqs, spec.g)
        # pf2bfest-v100-1110: the CAPACITY the pools, the metadata and the captured graphs were made for. A warm rewire takes an episode only if it fits in it
        # (``fit_reason``); the numbers never fall on a rewire, because the buffers do not shrink
        # (the pages-per-request width of the metadata tables has a floor of PPR_FLOOR_TOKENS: it is a few KiB per request and keeps a short first episode from
        # fixing the capacity of every later one; a request's table row is padded with the scratch page)
        _page, _R = int(spec.g["kv_page"]), int(spec.g["idx_ratio"])
        self.cap = dict(nslots=int(spec.nslots), pages=int(self.pages.pages_total), ipages=int(self.pages.ipages_total),
                        ppr=max(int(self.pages.ppr), -(-PPR_FLOOR_TOKENS // _page)),
                        ippr=max(int(self.pages.ippr), -(-(-(-PPR_FLOOR_TOKENS // _R)) // _page)), max_seq=int(spec.max_seq),
                        prefix_end=int(spec.prefix_end), rope_rows=int(rope_rows(spec)), shapes=len(spec.shapes))
        self.holds = self.reuses = 0
        self.warm_mono = 0.0
        self.graphs: Dict[Tuple[int, int, int], LayerGraph] = {}
        self.acts: Dict[int, Acts] = {}
        self.metas: Dict[Tuple[int, int], Meta] = {}
        self.weights: Dict[int, Dict[str, torch.Tensor]] = {}
        self.host_weights: Optional[Dict[int, Dict[str, torch.Tensor]]] = None   # relay: copied into the pool by alloc()
        self.stats = {"captured": 0, "replayed": 0, "gap_calls": 0, "late_capture": 0, "passes": 0, "blocks": 0, "rows": 0, "sends": 0,
                      "takes": 0, "eager_layers": 0, "capture_ms": 0.0, "kv_out": 0, "state_out": 0, "state_in": 0, "aux_out": 0,
                      "ck": 0, "groups": 0, "ks_tail": 0, "ks_sent": 0, "ks_pending": 0}
        self.ms_per_layer: List[float] = []
        self.qsa_ms: List[float] = []                     # ms of the QSA layers only (the effect line's qsa_ms_per_layer)
        self.state = "new"
        self.allocated = False
        self.n_take = 0
        self.n_put = 0
        self._ring_ctr = 0
        self.seen: Dict[int, int] = {}
        self.links: Dict[str, Dict[str, Any]] = {}
        self.in_stats = self.out_stats = self.aux_stats = None
        self.inbox_win = self.out_region = self.in_credit = self.bulk_credit = self.bulk_win = None
        self.credit_blocks = {}
        self.bulk_bytes = 0
        self._bulk_buf = None
        self._bulk_key = None            # (224) nothing landed

    # -- quiet windows (H3, points 1 / 2 of the 0e966ff34 re-review) ----------------------------------------------------------------
    @contextlib.contextmanager
    def in_quiet(self, reason: str):
        if self._qdepth:
            yield
            return
        t0 = time.perf_counter()
        with self.quiet_fn(reason):
            self._qdepth += 1
            try:
                yield
            finally:
                self._qdepth -= 1
        ms = (time.perf_counter() - t0) * 1e3
        self.quiet_log.append((reason, ms))
        self.log(f"{LINE} QUIET rank={self.spec.rank} episode={self.spec.episode} reason={reason!r} held_ms={ms:.1f}")

    def _need_quiet(self, what: str) -> None:
        if not self._qdepth:
            raise StageRefused(f"{what} outside a quiet window (H3: no allocation / free against the armed idle spin)")

    def graph_key(self) -> Tuple[Any, ...]:
        """A12 D-1: what a capture's pool need depends on = the layer kinds of the segment and the shapes captured."""
        return (tuple(self.spec.kinds), tuple((int(w), int(n)) for w, n in self.spec.shapes))

    def _need_reserved(self, what: str) -> None:
        """A12 D-1: a capture outside a quiet window is allowed only on a pool that was reserved in the alloc window (the key was known)."""
        if not self._qdepth and not (self.allocated and self.pool_reserved):
            raise StageRefused(f"{what} outside a quiet window and without a reserved pool (A12 D-1: the key was unknown, or alloc did not run)")

    def _graph_pool_bytes(self) -> Optional[int]:
        """The graph pool's segment bytes; None = not measurable here (no pool API / the snapshot failed) -> the key stays UNKNOWN (the safe path:
        a window per capture), never a measured 0 that a later episode would take for "nothing needed"."""
        fn = getattr(self.ops, "pool_bytes", None)
        if fn is None or not getattr(self.ops, "has_mempool", True):
            return None
        try:
            return int(fn()[1])
        except Exception:  # noqa: BLE001
            return None

    # -- the household (formhp-vramhaus-1108 V100: set_stage_mib, MEASURED) ------------------------------------------------------
    def measured_mib(self) -> int:
        res = max(0, int(self.ops.reserved()) - self._mem_base) if hasattr(self.ops, "reserved") else 0
        return -(-res // (1 << 20)) + -(-self.pinned_bytes() // (1 << 20))

    def planned_bytes(self) -> int:
        """M4: what the episode books before it allocates: weights (bulk) + GDN state / conv state + KV / indexer pages + headroom. The graph
        pools follow measured (MIB phase capture)."""
        sp, g, pg = self.spec, self.spec.g, self.pages
        S = sp.nslots + 1
        b = len(self.gdn_layers) * S * (4 * g["gdn_hv"] * g["gdn_dv"] * g["gdn_dk"] + 2 * g["gdn_qkv"] * (g["conv_w"] - 1))
        b += len(self.attn_layers) * (2 * g["hkv"] * pg.pages_total * g["kv_page"] * g["head_dim"] * 2 + pg.ipages_total * g["kv_page"] * g["idx_dim"] * 2)
        b += (len(self.gdn_layers) + len(self.attn_layers)) * len(HC_NORMS) * int(g.get("hc_dim", 0)) * 2      # (264) the HC norms' raw weights
        if self.attn_layers:
            b += self.pre_indexer_bytes()
        b += FPRINT_SLOTS * int(g.get("hc_dim", 0)) * 2      # (265) the number probe's rows
        b += (len(self.gdn_layers) + len(self.attn_layers)) * int(g.get("hidden", 0)) * 2      # (266) its tap a layer
        return b + self.kv_in_bytes() + int(self.bulk_bytes) + self.headroom() + self.activation_bytes()

    def acts_width(self, sp: Optional[StageSpec] = None) -> int:
        """The ONE width the activation buffers are allocated for: the widest planned shape; every narrower width is a view of it (``Acts.narrowed``).
        ``sp`` = another episode's spec (the ARM floor asks before the rewire), default the stage's own."""
        return max((int(w) for w, _n in (sp or self.spec).shapes), default=0)

    def activation_bytes(self) -> int:
        """pf2bfest-v100-1110 (U2, review F-acts): what the stage takes for its ACTIVATIONS and was never booked -- the widest width's buffers of the groups its
        layer kinds use (``acts_bytes``: 372 MiB GDN-only / 519 MiB with QSA at width 2048, was 519 MiB per width before the trim), the device metadata of every
        (width, nreq) shape, and the framed hand-off's receive buffer (``_in_buf``: width x 20 480 B = 40 MiB at 2048). The same tables allocate them, so the
        booking cannot fall below the allocation. NOT counted: the byte links' scratch (kv / state / aux payload, small) and a lazily made ``aux`` capture."""
        sp = self.spec
        W = self.acts_width()
        if W <= 0:
            return 0
        b = acts_bytes(W, sp.g, acts_groups_for(sp.kinds))
        for w, n in sp.shapes:
            b += Meta.device_bytes(int(w), int(n), self.cap["ppr"], self.cap["ippr"])
        if sp.inbox is not None and sp.inbox.layout.framed:
            b += _al(sp.inbox.layout.payload_bytes)
        b += self.out_img_bytes(sp)              # (209) booked with the receive buffer: the same table allocates it
        return int(b)

    def _relay_block(self, sp: StageSpec) -> Any:
        """formhp-pf2b-v100relay-1128 (300): the block of pinned host memory this episode's hand-off goes through, or None (the mapped
        slot). Asked at the ARM, when the out window is opened: a framed hand-off into a Marlin card, over a real window (the boot capture's
        throw-away view is none). ``formhp_pf2b_relay.edge`` answers the same on the receiver's end; an end that has to relay and cannot
        refuses the episode by name."""
        try:
            ref, L = sp.out.region, sp.out.layout
            if not L.framed or str(getattr(sp.out, "peer", "") or "") in ("", "v100"):
                return None
            if not isinstance(ref, Mapping) or "route" not in ref or self.out_region is None:
                return None
            kind, src, dst, li = ref["route"]
            nb = int(self.out_region.t.numel())
            if str(kind) != "hand" or nb < int(L.slot_bytes):
                return None
        except Exception:  # noqa: BLE001 -- a spec this question cannot read: the mapped slot
            return None
        from flliper.srt import formhp_pf2b_relay as _rl

        img = getattr(self, "_out_img", None)
        can = bool(getattr(self.ops, "frame_send_local", False)) and (img is not None or int(self.out_img_bytes(sp)) > 0)
        try:
            return _rl.edge(str(kind), int(src), int(dst), int(li), nb, "src", int(sp.episode), can=can)
        except _rl.RelayBroken as exc:
            raise StageRefused(str(exc)) from None

    def _relay_block_in(self, sp: StageSpec) -> Any:
        """formhp-pf2b-v100relay-1128 (301): the block of pinned host memory this episode's INCOMING hand-off comes through, or None (the
        sender stores into this card's mapped window, as before). The edge is named by the inbox's credit reference (kind, src, dst, li); its
        size is the route's (the same number the sender names the block with). Only from a Marlin card, only over a real window."""
        try:
            ib = sp.inbox
            if ib is None or not ib.layout.framed or str(getattr(ib, "peer", "") or "") in ("", "v100"):
                return None
            ref = ib.region
            if not isinstance(ref, Mapping) or "credit" not in ref:
                return None
            kind, src, dst, li = ref["credit"]
            if str(kind) != "hand":
                return None
            nb = int(self.regions({"route": [str(kind), int(src), int(dst), int(li)], "side": "dst"}).t.numel())
            if nb < int(ib.layout.slot_bytes):
                return None
        except Exception:  # noqa: BLE001 -- a spec / a window this question cannot read: no mark of this end, the mapped window on both
            return None
        from flliper.srt import formhp_pf2b_relay as _rl

        try:
            return _rl.edge(str(kind), int(src), int(dst), int(li), nb, "dst", int(sp.episode))
        except _rl.RelayBroken as exc:
            raise StageRefused(str(exc)) from None

    def out_img_bytes(self, sp: Optional[StageSpec] = None) -> int:
        """(209) bytes of the framed hand-off's image buffer: the out slot's bytes when the out link is framed, the ops take an image and
        ``FLLIPER_FORMHP_PF2B_V100_FRAME_LOCAL`` is on (default) -- else 0 (the direct form, nothing allocated)."""
        sp = sp or self.spec
        if sp.out is None or not sp.out.layout.framed or not getattr(self.ops, "frame_send_local", False):
            return 0
        if not (v100_frame_local_on() or v100_relay_on()):      # (300) the relay frames on this card too: it needs the image
            return 0
        return int(_al(int(sp.out.layout.slot_bytes)))

    def planned_bytes_pre(self) -> int:
        """``planned_bytes`` as it stands BEFORE ``open_windows`` / ``alloc`` (``bulk_bytes`` is set by open_windows): the weights' payload is counted from the
        spec. The ARM's VRAM floor check (review F4) uses this one."""
        b = self.planned_bytes()
        if not self.bulk_bytes and self.spec.weights == "bulk":
            b += int(self.spec.bulk_plan()["payload_bytes"])
        return b

    def kv_in_bytes(self, sp: Optional[StageSpec] = None) -> int:  # noqa: D102 -- docstring below
        """EPISODE-scoped: the STATE_IN / KV_IN receive buffer (allocated in a quiet window at the first request that arrives with a prefix): K / V
        int8_g64 + the compressed keys of the largest prefix = 1120 B per prefix token and QSA layer (the planner's V100_QSA_KVIN_BYTES) plus, for
        GDN layers of the segment, their conv / temporal state. ``sp`` = another episode's spec (same layers: a rewire needs ``fit_reason`` None)."""
        sp = sp or self.spec
        pre = sp.kv_in_prefix
        if sp.state_in_link is None:
            return 0
        return kv_in_bytes_of(self.attn_layers, self.gdn_layers, pre, sp.g)

    def rewire_pending_bytes(self, sp: Optional[StageSpec] = None) -> int:
        """pf2b-prefill-pf2b-1111 part 4b review B4 (ported from the deleted formhp_v100_stage.V100Stage into the Ein-Code stage): the bytes a WARM REWIRE
        still allocates although the boot-captured stage holds its pools / weights / graphs -- the part of the ARM's VRAM floor that the pool's resume does
        NOT bring back. Mirrors ``_alloc_rewired`` / ``_alloc_wiring``: the widest width's activation buffers when none is held at that width, the device
        metadata of every (width, nreq) shape without a buffer, the framed hand-off receive buffer when its size differs, EVERY byte link's scratch
        (``hold`` cleared the links, each is made fresh), and the STATE_IN / KV_IN receive buffer the episode's first prefix request allocates in a quiet window
        (the WHOLE ``kv_in_bytes()`` as soon as the buffer left from an earlier episode is smaller -- ``_state_in`` allocates a fresh full-size one -- and 0 when it is large enough). The pools / weights /
        headroom / graph reservation are the pool's and are NOT counted again. ``sp`` = the next episode's spec (the floor asks BEFORE the rewire)."""
        sp = sp or self.spec
        b = 0
        top = self.acts_width(sp)
        if top > 0 and top not in self.acts:
            b += acts_bytes(top, sp.g, acts_groups_for(sp.kinds))
        for w, n in sp.shapes:
            if (int(w), int(n)) not in self.metas:
                b += Meta.device_bytes(int(w), int(n), self.cap["ppr"], self.cap["ippr"])
        if sp.inbox is not None and sp.inbox.layout.framed:
            want = _al(sp.inbox.layout.payload_bytes)
            if getattr(self, "_in_buf", None) is None or int(self._in_buf.numel()) != want:
                b += want
        want = self.out_img_bytes(sp)            # (209)
        if want and (getattr(self, "_out_img", None) is None or int(self._out_img.numel()) != want):
            b += want
        for name in ("kv_link", "state_out_link", "state_in_link", "aux"):
            d = getattr(sp, name, None)
            if d is not None:
                b += _al(byte_layout(int(d["nbytes"]), depth=int(d.get("depth", 2)), framed=bool(d.get("framed", True))).payload_bytes)
        # review R7 (11.11.): ``_state_in`` makes a NEW buffer of the full size as soon as the held one is smaller (``torch.empty`` runs BEFORE the old
        # reference is dropped), so a held buffer that is too small saves NOTHING -- the share is the whole kv_in, not the difference. A held buffer that
        # is large enough costs 0.
        kv = int(self.kv_in_bytes(sp))
        have = getattr(self, "_state_buf", None)
        if kv > 0 and (have is None or int(have.numel()) < kv):
            b += kv
        return int(b)

    def pre_indexer_bytes(self) -> int:
        """EPISODE-scoped bytes of the QSA index machinery (booked before the allocation, freed at END, never held at boot): the raw-key ring per QSA layer
        (both forms: it carries the open end group to the host), and with the wheel pre-indexer the raw norm weights per QSA layer and the cos|sin table once."""
        sp, g = self.spec, self.spec.g
        n = len(self.attn_layers)
        if not n:
            return 0
        b = n * (sp.nslots + 1) * g["idx_ratio"] * g["idx_dim"] * 2
        if self.uses_pre:
            b += n * 2 * g["idx_dim"] * 2 + rope_rows(sp) * g["rotary_dim"] * 4
        return b

    def headroom(self) -> int:
        sp = self.spec
        h = HEADROOM_MIN
        if sp.out is not None:
            h += 3 * sp.out.layout.payload_bytes
        W = max(w for w, _ in sp.shapes)
        h += 2 * W * (kv_row_bytes(sp.g) + 64) * max(1, len(self.attn_layers))
        if self.attn_layers:
            h += SELECT_WORKSPACE_BYTES                     # the QSA select's logits work space (planner: V100_SELECT_MIB = 128)
        return int(h)

    def publish_booked(self) -> int:
        mib = -(-self.planned_bytes() // (1 << 20)) + -(-self.pinned_bytes() // (1 << 20))
        self.mib = max(self.mib, mib)
        if self.mib_fn is not None:
            self.mib_fn(self.mib)
        self.log(f"{LINE} MIB rank={self.spec.rank} episode={self.spec.episode} phase=booked stage_mib={self.mib} (plan: weights + state + KV pages "
                 f"+ headroom, BEFORE the allocation; graph pools follow measured)")
        return self.mib

    def pinned_bytes(self) -> int:
        fn = getattr(self, "pinned_fn", None)
        if fn is not None:
            return int(fn())
        w = self.inbox_win
        return int(getattr(w, "size", 0) or (w.t.numel() if w is not None else 0)) if w is not None else int(getattr(self, "_win_bytes", 0))

    def publish_mib(self, phase: str, *, rising_only: bool = False) -> int:
        mib = self.measured_mib()
        if rising_only and mib <= self.mib:
            return self.mib
        self.mib = mib
        if self.mib_fn is not None:
            self.mib_fn(mib)
        self.log(f"{LINE} MIB rank={self.spec.rank} episode={self.spec.episode} phase={phase} stage_mib={mib} (measured: "
                 f"{getattr(self.ops, 'mib_source', 'allocator delta')} + pinned windows; published to the household via set_stage_mib)")
        return mib

    # -- acceptance ---------------------------------------------------------------------------------------------------------------
    def open_windows(self, zero: bool = True) -> Dict[str, Any]:
        """The stage's view of the service's ONE pinned window: [64 credit blocks x 64 B (K2) | inbox at the hand route's offset | ... | bulk
        lane(s)]. The bulk lane of this card's j-th segment ends the window: ``lane(j) = window_size - (j + 1) * lane_bytes`` (F-C3 1, fixed,
        no reply needed), else (no offered window) right behind the inbox. ``zero`` = the whole window zeroed synchronously (H2)."""
        sp = self.spec
        L = sp.inbox.layout if sp.inbox is not None else None
        in_bytes = L.required_bytes if L is not None else 0
        self.out_credit_off = credit_offset("hand", sp.li + 1)
        self.kv_credit_off = credit_offset("kv", sp.li)
        self.aux_credit_off = credit_offset("aux", sp.li)
        self.state_credit_off = credit_offset("state", sp.li)
        self.inbox_off = int(sp.inbox_offset)
        self.credit_blocks = {}
        if sp.credit_wait is not None:
            # S2: region-model credits -- each credit ref resolves to ONE credit block; every flag sits at consumed_flag(k) from the block's start
            self.out_credit_off = self.kv_credit_off = self.aux_credit_off = self.state_credit_off = 0
            for nm, ref in sp.credit_wait.items():
                self.credit_blocks[str(nm)] = self.regions(ref)
        self.bulk_slot = _al(framed_bytes(BULK_CHUNK), 64)
        lane_bytes = lane_size()
        self.bulk_win = None
        if sp.bulk_window is not None:
            # S4: the lane is the card's OWN bulk part (lane(j) = j x lane_bytes); the hand window holds the inbox ONLY -- the bulk lane is no longer behind it
            # formhp-pf2b-v100stage-1124 (159): ... so the window must hold the inbox's bytes, not their 64-byte round-up (that padding placed the
            # lane BEHIND the inbox in the other branch). The episode's hand window is cut to the plan's bytes: Z1C66 (adbb6a83c9),
            # both V100: "ARM refused: ... StageRefused: episode needs 86609984 B of window, this card's hand window holds 86609936 B" -- 48 B
            # of round-up that nothing lies in.
            need = int(self.inbox_off + in_bytes)
            self.inbox_win = self.windows(need)
            self.bulk_win = self.regions(sp.bulk_window)
            bsize = int(getattr(self.bulk_win, "size", 0) or self.bulk_win.t.numel())
            self.bulk_off = self.lane_index * lane_bytes
            if self.bulk_off + lane_bytes > bsize:
                raise StageRefused(f"bulk part of {bsize} B holds no lane {self.lane_index} ({lane_bytes} B per lane): the plan's layout carries one lane per V100 segment "
                                   "(formhp_pf2b_epreg.layout bulk_bytes) -- refused by name")
        else:
            need = _al(self.inbox_off + in_bytes, 64) + (self.lane_index + 1) * lane_bytes
            self.inbox_win = self.windows(need)
            size = int(getattr(self.inbox_win, "size", 0) or self.inbox_win.t.numel())
            self.bulk_off = size - (self.lane_index + 1) * lane_bytes if sp.bulk_lane_at_end else _al(self.inbox_off + in_bytes, 64)
        if zero:
            with self.ops.stream_ctx():
                self.inbox_win.t.zero_()
                if self.bulk_win is not None:
                    self.bulk_win.t[self.bulk_off: self.bulk_off + lane_bytes].zero_()     # this segment's lane: header words 0 before the host's first chunk
            self.ops.sync_stream()
        self.bulk_bytes = sp.bulk_plan()["payload_bytes"] if sp.weights == "bulk" else 0
        info: Dict[str, Any] = {"window": dict(getattr(self.inbox_win, "reply", {}) or {}), "inbox_offset": self.inbox_off, "credit_base": 0,
                                "li": sp.li, "aux_credit_offset": self.aux_credit_off, "out_credit_offset": self.out_credit_off,
                                "kv_out_credit_offset": self.kv_credit_off,
                                "bulk": {"lane_offset": self.bulk_off, "lane_bytes": lane_bytes, "chunk": BULK_CHUNK, "slot_bytes": self.bulk_slot,
                                         "slots_offset": self.bulk_off + 64, "payload_bytes": self.bulk_bytes,
                                         "chunks": -(-self.bulk_bytes // BULK_CHUNK), "salt": BULK_SALT, "weights": sp.bulk_plan()["weights"]}}
        self._out_relay = None
        if sp.out is not None:
            self.out_region = self.regions(sp.out.region)
            self._out_relay = self._relay_block(sp)          # (300) this episode's hand-off through pinned host memory, or None
            _ref = getattr(sp.out, "region", None)
            if isinstance(_ref, Mapping) and "route" in _ref and str(_ref["route"][0]) == "hand":
                from flliper.srt.formhp_pf2b_relay import say_way

                say_way(int(_ref["route"][1]), int(_ref["route"][2]), self._out_relay)
        self._in_relay = self._relay_block_in(sp)            # (301) the same for the block this card TAKES from a Marlin card
        if sp.inbox is not None and sp.inbox.region is not None:
            self.in_credit = self.regions(sp.inbox.region)
        if self.bulk_bytes and sp.bulk_credit is not None:
            self.bulk_credit = self.regions(sp.bulk_credit["region"])
        elif self.bulk_bytes:
            raise StageRefused("bulk: the host's bulk credit window (spec.bulk_credit) is missing")
        for name in ("kv_link", "state_out_link", "state_in_link", "aux"):
            d = getattr(sp, name)
            if d is not None:
                self._open_link(name, d)
        return info

    def _open_link(self, name: str, d: Mapping[str, Any]) -> None:
        """A BYTE link (formhp_pf2b_exec.byte_layout over the route's bytes). OUT (kv / state_out / aux): the receiver's window = ``region`` at
        ``offset``; this card's credit block = band + li. IN (state_in): the link sits in THIS window at ``offset``; the credit goes into the
        sender's credit window ``credit_region`` at band + li."""
        sp = self.spec
        L = byte_layout(int(d["nbytes"]), depth=int(d.get("depth", 2)), framed=bool(d.get("framed", True)))
        kind = {"kv_link": "kv", "state_out_link": "state", "state_in_link": "state", "aux": "aux"}[name]
        lk: Dict[str, Any] = {"L": L, "kind": kind, "n": 0, "salt": int(d.get("salt", 0)), "stats": None}
        cw = sp.credit_wait is not None          # S2: region-model credits are block-relative (offset 0 in the credit block the ref resolves to)
        if name == "state_in_link":
            # formhp-pf2b-v100stage-1125 (202): the link sits in this card's STATE part where the ARM names it (``window``: the region
            # model, S5a -- the state route's offset is relative to THAT part); without the name it is the hand window, as before the parts.
            # The takes read the hand window at the state route's offset: the arrive word of a STATE_IN the host had written into the state
            # part never came. Z1C99 (a7ecca198c), the first V100 stage pass with a request that brought a prefix: "QUIET rank=4
            # episode=1 reason='STATE_IN buffer 3 MiB'", then 32 s nothing -- "pass=1 ... pass_ms=32348.58 ... state_in=1 ...
            # in_final_bad=2537400 ... wait_status=1", "DEFECT ... wait_status=1 (timeout)"; the host stood in _first_appearance ->
            # send_bytes -> link.put behind the credit of a put nobody took.
            win = self.regions(d["window"]) if d.get("window") else self.inbox_win
            lk.update(dst=win.t, base=int(d["offset"]), credit=self.regions(d["credit_region"]),
                      credit_off=0 if cw else credit_offset("state", sp.li))
        else:
            # formhp-pf2b-v100stage-1125 (203): a ROUTE reference resolves to the route's OWN bytes (BootWindows.view: [offset, offset +
            # nbytes) of the receiver's region) -- the link starts at 0 of that view. The route's offset was added a second time: right
            # only for the first remote segment (offset 0). Z1D02 (070f619be7), v100a = the third remote segment (its STATE_OUT
            # route lies 21.5 MiB into the 5090's state part, the view is 9.2 MiB): "card=v100a episode=1 pass 0: StageRefused: gated
            # copy: 432 B into 0 B" out of end_pass -> _state_out -> _bsend -> _plain. A whole-window reference keeps its offset.
            lk.update(dst=self.regions(d["region"]).t, base=_link_base(d.get("region"), d["offset"]),
                      credit_off=0 if cw else credit_offset(kind, sp.li))
            if cw:
                blk = self.credit_blocks.get({"kv_link": "kv", "state_out_link": "state_out", "aux": "aux"}[name])
                if blk is None:
                    raise StageRefused(f"credit_wait carries no credit block for the link {name!r} (the region-model layout names every outgoing link's own block)")
                lk["wait_t"] = blk.t
        self.links[name] = lk

    def alloc(self) -> None:
        """ARM build, IN the quiet window: the pools of the episode (eager / graph), everything the episode will touch -- GDN / KV pools,
        the bulk buffer (the weights are views of it, zero until the bulk lands), activation and metadata buffers of every planned shape,
        frame counters, the pass work space reserve (H3a: after this no allocation until END)."""
        if self.state == "rewired":
            return self._alloc_rewired()
        self._need_quiet("alloc")
        sp = self.spec
        if hasattr(self.ops, "new_pools"):
            self.ops.new_pools()
        self.publish_booked()
        with self.ops.stream_ctx():
            self.pools = Pools(sp, self.pages, self.dev, pre=self.uses_pre)
            if self.bulk_bytes:
                self._bulk_buf = torch.zeros(_al(self.bulk_bytes) + 16, dtype=torch.uint8, device=self.dev)
                for key, (off, shape, dt) in sp.bulk_plan()["weights"].items():
                    l, name = key.split("/", 1)
                    dtype = getattr(torch, dt)
                    self.weights.setdefault(int(l), {})[name] = self._bulk_buf[off: off + _nbytes(shape, dtype)].view(dtype).view(*shape)
                self.bulk_stats_obj = self.ops.frame_stats(f"bulk->v100 e{sp.episode} li{sp.li}")
            elif sp.weights == "random" and getattr(self.factory, "needs_weights", True):
                self._random_weights()
            elif sp.weights == "relay" and self.host_weights is not None:
                self.weights = {l: {k: t.to(self.dev) for k, t in d.items()} for l, d in self.host_weights.items()}
            if not self.bulk_bytes:
                self._derive_weights()                     # weights are here already (random / relay); the bulk path derives after it lands
            if "gdn" in sp.kinds:
                src = "told by the host: the model's output_gate_type" if sp.gdn_gate_src == "told" else "NOT told by the host -- the NF checkpoint's value, the default"
                self.log(f"{LINE} GDN-GATE rank={sp.rank} episode={sp.episode} layers=[{sp.layers[0]},{sp.layers[1]}): the gated norm of the GDN layers "
                         f"multiplies by {sp.gdn_gate}(z) ({src}; formhp-pf2b-v100gate-1126)")
            for W, n in sp.shapes:
                self._acts(W)
                self._meta(W, n)
            self._alloc_wiring()
            # (265) the number probe's rows: made HERE (the alloc's quiet window, the stage's eager pool), never inside a pass
            self._fp_dev = torch.zeros(FPRINT_SLOTS, int(sp.g["hc_dim"]), dtype=torch.float16, device=self.dev) if "hc_dim" in sp.g else None
        if hasattr(self.ops, "reserve"):
            self.ops.reserve(self.headroom())
        # A12 D-1: the GRAPH pool too, in this same short window -- the bytes the last capture of this key took; the capture then runs outside
        key = self.graph_key()
        self.graph_reserve_bytes = int(self.graph_need.get(key, 0))
        self.pool_reserved = key in self.graph_need
        if self.graph_reserve_bytes > 0 and hasattr(self.ops, "reserve_graph"):
            self.ops.reserve_graph(self.graph_reserve_bytes)
        self.allocated = True

    def _alloc_wiring(self) -> None:
        """The part of the build that belongs to THIS episode's wiring (frame counters of the links, the byte links' scratch, the hand-off receive buffer, the
        fence word). Called inside the ARM's quiet window, by the cold ``alloc`` and by the warm rewire alike (the receive buffer is kept when it has the
        size already)."""
        sp = self.spec
        if sp.inbox is not None and sp.inbox.layout.framed:
            self.in_stats = self.ops.frame_stats(f"{sp.inbox.peer}->v100 li{sp.li}")
            want = _al(sp.inbox.layout.payload_bytes)
            if getattr(self, "_in_buf", None) is None or int(self._in_buf.numel()) != want:
                self._in_buf = torch.empty(want, dtype=torch.uint8, device=self.dev)
        if sp.out is not None and sp.out.layout.framed:
            self.out_stats = self.ops.frame_stats(f"v100->{sp.out.peer} li{sp.li + 1}")
            want = self.out_img_bytes(sp)        # (209) the frame image of ONE hand-off, kept like the receive buffer
            if want and (getattr(self, "_out_img", None) is None or int(self._out_img.numel()) != want):
                self._out_img = torch.empty(want, dtype=torch.uint8, device=self.dev)
        for lk in self.links.values():
            if lk["L"].framed:
                lk["stats"] = self.ops.frame_stats(f"{lk['kind']} li{sp.li}")
            lk["scratch"] = torch.empty(_al(lk["L"].payload_bytes), dtype=torch.uint8, device=self.dev)
        if getattr(self, "_fence", None) is None:
            self._fence = torch.zeros(1, dtype=torch.int32, device=self.dev)
        if getattr(self, "_zero_arg", None) is None:
            self._zero_arg = torch.zeros(ARG_BYTES, dtype=torch.uint8, device=self.dev)

    # -- WARM: the stage kept between two large prefills (pf2bfest-v100-1110) --------------------------------------------------------
    def fit_reason(self, sp: StageSpec) -> Optional[str]:
        """None = the next episode ``sp`` runs on THIS held stage (graphs, pools, weights, metadata stay); else the NAMED reason it does not (the service then
        releases the held stage and builds afresh). What a graph bakes (layer kinds, geometry, RoPE theta, MoE / weight mode, the aux capture layers, the
        hand-off width) must be EQUAL; what the pools and the metadata were sized for (request slots, KV / indexer pages, pages per request, the RoPE
        table, the select's max length) must be at least what the episode needs. A shape the graphs do not cover yet is not a reason: it is captured."""
        if self.state != "warm":
            return f"the held stage is {self.state}, not warm"
        old = self.spec
        if (old.layers, tuple(old.kinds)) != (sp.layers, tuple(sp.kinds)):
            return f"layers/kinds differ (held [{old.layers[0]},{old.layers[1]}) {''.join(k[0] for k in old.kinds)}, new [{sp.layers[0]},{sp.layers[1]}) {''.join(k[0] for k in sp.kinds)})"
        if tuple(sorted(old.g.items())) != tuple(sorted(sp.g.items())):
            return "geometry differs"
        for nm in ("rope_theta", "moe", "purpose", "weights", "wire_dtype", "input_embed", "gdn_gate"):     # (268) the gate is baked into the graphs
            if getattr(old, nm) != getattr(sp, nm):
                return f"{nm} differs"
        aux = lambda x: tuple(sorted(int(y) for y in ((x.aux or {}).get("layers", ()))))   # noqa: E731
        if aux(old) != aux(sp):
            return "aux capture layers differ"
        li_, lo_ = old.inbox, sp.inbox
        sig = lambda l: None if l is None else (l.layout.width, l.layout.depth, bool(l.layout.framed), l.layout.payload_bytes)   # noqa: E731
        if sig(li_) != sig(lo_):
            return "hand-off inbox layout differs"
        pg = Pages(sp.reqs, sp.g)
        need = dict(nslots=int(sp.nslots), pages=int(pg.pages_total), ipages=int(pg.ipages_total), ppr=int(pg.ppr), ippr=int(pg.ippr), max_seq=int(sp.max_seq),
                    prefix_end=int(sp.prefix_end), rope_rows=int(rope_rows(sp)))
        for k, v in need.items():
            if k in ("pages", "ipages", "max_seq", "prefix_end", "rope_rows") and not self.attn_layers:
                continue          # no KV pools / RoPE table / select on a GDN-only stage; the table width (ppr) matters for every stage
            if v > self.cap[k]:
                return f"the episode needs {k}={v}, the held stage was built for {self.cap[k]}"
        return None

    def hold(self) -> bool:
        """END, WARM: keep graphs, pools, weights, activations and metadata. The stage stream is drained first (nothing of the episode may still run when the
        window is handed back to the writers' quorum); the wiring of the episode (windows, remote regions, links) is dropped -- the next ARM opens it afresh.
        -> False when the drain failed (the caller releases: ``release`` has the KEPT path for exactly that)."""
        try:
            self.ops.sync_stream()
        except Exception as exc:  # noqa: BLE001
            self.log(f"{LINE} WARM HOLD refused rank={self.spec.rank} episode={self.spec.episode}: stage stream sync failed ({type(exc).__name__}: {exc}) -- released instead")
            return False
        self._win_bytes = int(getattr(self.inbox_win, "size", 0) or 0) if self.inbox_win is not None else 0
        self.inbox_win = self.out_region = self.in_credit = self.bulk_credit = self.bulk_win = None
        self.credit_blocks = {}
        self.links.clear()
        self.in_stats = self.out_stats = self.aux_stats = None
        self.state = "warm"
        self.holds += 1
        self.warm_mono = time.monotonic()
        self.publish_mib("hold")
        return True

    def rewire(self, sp: StageSpec, lane_index: int) -> None:
        """ARM, WARM: the next episode on the held stage. Everything episode-scoped starts from zero (pages / slots mapping, counters, the pass sequence,
        statistics), nothing that a graph or a pool is made of is touched. The service calls ``open_windows`` and ``alloc`` next, as for a cold stage;
        ``alloc`` then only zeroes the pools and makes the wiring (``_alloc_rewired``)."""
        why = self.fit_reason(sp)
        if why is not None:
            raise StageRefused(f"warm rewire refused: {why}")
        self.spec, self.lane_index = sp, int(lane_index)
        self.pages = Pages(sp.reqs, sp.g)
        self.seen, self.n_take, self.n_put, self._ring_ctr, self._pass_ctr = {}, 0, 0, 0, 0
        for k in ("replayed", "gap_calls", "passes", "blocks", "rows", "sends", "takes", "eager_layers", "kv_out", "state_out", "state_in", "aux_out",
                  "ck", "groups", "ks_tail", "ks_sent", "ks_pending", "late_capture"):
            self.stats[k] = 0
        self.ms_per_layer, self.qsa_ms, self.quiet_log = [], [], []
        self.capture_windows = self.capture_pool_growth = 0
        self.mib = 0
        self.bulk_bytes = 0
        self.allocated = False
        self.state = "rewired"
        self.reuses += 1

    def _rope_refresh(self, sp: StageSpec) -> None:
        """(406) The held stage's RoPE numbers for THIS episode's staged-YaRN stage (inside the warm ARM's quiet window, on the stage's stream): the
        QSA layers' inverse frequencies + scale and the pre-indexer's table, in place. Nothing to do while the key stands (every episode of one
        stage after the first)."""
        if "qsa" not in sp.kinds:
            return
        key = rope_key_of(sp)
        if key == getattr(self, "_rope_key", None):
            return
        t0 = time.perf_counter()
        fac, pools = self.factory, getattr(self, "pools", None)
        n = int(fac.rope_refresh(sp)) if callable(getattr(fac, "rope_refresh", None)) else 0
        rows = int(pools.rope_refresh(sp)) if pools is not None and callable(getattr(pools, "rope_refresh", None)) else 0
        self._rope_key = key
        self.log(f"{LINE} ROPE-STAGE rank={sp.rank} episode={sp.episode} yarn_stage={key[1]} mscale={key[2]:.6f} angles={'host' if key[3] else 'plain'} "
                 f"tensors={n} table_rows={rows} ms={(time.perf_counter() - t0) * 1e3:.1f} (the held stage's RoPE numbers set in place for this episode)")

    def _alloc_rewired(self) -> None:
        """The quiet-window part of a warm ARM: pools back to zero (a previous episode's state / KV must not leak into this one), this episode's frame counters
        and scratch, planned shapes the stage has no buffers for yet. No new pools, no graph reservation: both stand."""
        self._need_quiet("alloc")
        sp = self.spec
        with self.ops.stream_ctx():
            if getattr(self, "pools", None) is not None:
                self.pools.zero_()
            self._rope_refresh(sp)
            if self.bulk_bytes:
                self.bulk_stats_obj = self.ops.frame_stats(f"bulk->v100 e{sp.episode} li{sp.li}")
            for W, n in sp.shapes:
                self._acts(W)
                self._meta(W, n)
            self._alloc_wiring()
        key = self.graph_key()
        self.graph_reserve_bytes = 0
        self.pool_reserved = key in self.graph_need
        self.allocated = True
        self.state = "new"
        self.publish_mib("rewire")

    def capture_all(self) -> Dict[str, Any]:
        """A12 D-1. KEY KNOWN (the pool was reserved in the alloc window): the capture runs OUTSIDE any quiet window -- on the stage stream with
        capture_error_mode=thread_local (CudaOps.capture), the round thread stays armed; the pool growth is measured, a growth > 0 is a named WARN
        and raises the need for the next episode. KEY UNKNOWN (the first episode of this key): every (layer, shape) is captured in a quiet window of
        its own (decode rounds run between them) and the pool bytes it took are recorded for next time. Under an enclosing window (``accept``) the
        per-layer windows are nested into it."""
        key = self.graph_key()
        known = key in self.graph_need
        if known:
            self._need_reserved("capture")
        before = self._graph_pool_bytes()
        for W, n in self.spec.shapes:
            self.ensure(W, n)
        self.ops.sync_stream()
        after = self._graph_pool_bytes()
        if before is not None and after is not None:
            grown = max(0, after - before)
            if known and grown > 0:
                self.capture_pool_growth += grown
                self.graph_need[key] = int(self.graph_need[key]) + grown
                self.log(f"{LINE} WARN rank={self.spec.rank} episode={self.spec.episode} capture_pool_growth_mib={grown / (1 << 20):g} "
                         f"(the capture grew the graph pool beyond the {self.graph_reserve_bytes >> 20} MiB reserved in the alloc window -- a cudaMalloc "
                         f"outside a quiet window; the need of this key is raised to {self.graph_need[key] >> 20} MiB, the next episode reserves it)")
            elif not known:
                self.graph_need[key] = grown
        self.publish_mib("capture")
        self.state = "ready"
        gaps = sorted({f"{nm}@{k[0]}" for k, lg in self.graphs.items() for nm, _ in lg.gaps})
        return {"graphs": self.stats["captured"], "layer_graphs": len(self.graphs), "gaps": gaps, "capture_ms": round(self.stats["capture_ms"], 1)}

    def accept(self) -> Dict[str, Any]:
        """alloc + capture in ONE quiet window (tests, the device test, the relay; the service does the same around ARM)."""
        with self.in_quiet("accept"):
            if not self.allocated:
                self.alloc()
            return self.capture_all()

    def land_bulk(self) -> None:
        """AFTER the ARM ack (F-C3 3: the host streams the weights once ARM is acked): chunk c on lane slot c % 2 -> WAIT arrive >= c // 2 + 1 ->
        frRecvTile into the bulk buffer (no allocation) -> CREDIT into the host's credit block BULK_BAND + li. One event at the end."""
        sp, ops = self.spec, self.ops
        if not self.bulk_bytes:
            return
        if not self.allocated:
            raise StageRefused("land_bulk before alloc")
        self._bulk_key = None          # (224) the buffer is being written: it holds no whole payload until this landing ends well
        nb, buf, st = self.bulk_bytes, self._bulk_buf, self.bulk_stats_obj
        win, lane = (self.bulk_win if self.bulk_win is not None else self.inbox_win).t, self.bulk_off
        with ops.stream_ctx():
            for c in range(-(-nb // BULK_CHUNK)):
                k, u = c % 2, c // 2 + 1
                n_c = min(BULK_CHUNK, nb - c * BULK_CHUNK)
                ops.wait_u32(win, lane + 4 * k, u)
                s0 = lane + 64 + k * self.bulk_slot
                ops.frame_recv(win[s0: s0 + self.bulk_slot], n_c, frame_round(sp.episode, c), BULK_SALT, buf[c * BULK_CHUNK: c * BULK_CHUNK + _al(n_c)], st)
                ops.write_u32(self.bulk_credit.t, int(sp.bulk_credit["offset"]) + 4 * k, u)
            ev = ops.event()
            ev.record()
        ev.synchronize()
        status = st.check() if hasattr(st, "check") else 0
        if status != 0 or int(st.c.get("final_bad", 0)) or ops.wait_status():
            raise StageRefused(f"bulk: {st.c.get('final_bad', 0)} tile(s) never matched / wait status {ops.wait_status()} -- episode refused")
        self.bulk_stats = dict(st.c)
        self._derive_weights()
        self._bulk_key = self.bulk_key_of(sp, nb)      # (224) what stands in the bulk buffer now
        self._bulk_key_episode = int(getattr(sp, "episode", 0) or 0)

    @staticmethod
    def bulk_key_of(sp: Any, nbytes: int) -> Tuple[int, int, int]:
        """formhp-pf2b-bulkkeep-1125 (224): what a landed bulk payload IS -- the stage's layer range and its byte count. The host computes the same key
        from the same weight table (formhp_pf2b_swapbuild: "PF2B-V100W ... layers=[36,39) ... bytes=465855744")."""
        return (int(sp.layers[0]), int(sp.layers[1]), int(nbytes))

    def keep_bulk(self) -> bool:
        """(224) The host sent NO weights for this episode ("they stand"): True = the bulk buffer holds exactly this episode's payload (the same layers,
        the same bytes, landed whole in an earlier episode of this boot on this held stage) and the episode's derived weights were made from it again;
        False = it does not (the caller refuses the ARM by name -- the host then sends them again).

        Why they can stay: a warm ARM (``rewire`` / ``_alloc_rewired``) zeroes the pools and makes the wiring, it never touches the bulk buffer; the V100's
        stage layers are fixed for the boot ((190)). Z1D27 / Z1D30, every episode: "PF2B-V100W card=v100a ... bytes=465855744 chunks=28" + "BULK LANDED
        rank=3 ... 28 chunk(s) in 187-272 ms" (v100b: 155 MB, 93 ms), host "v100w 91-93" ms -- the same 592 MiB again, behind the seats' ARM answer."""
        sp = self.spec
        if not self.bulk_bytes or self._bulk_buf is None or not self.allocated:
            return False
        if getattr(self, "_bulk_key", None) != self.bulk_key_of(sp, self.bulk_bytes):
            return False
        with self.ops.stream_ctx():
            self._derive_weights()
        return True

    def _derive_weights(self) -> None:
        """The pre-indexer's RAW norm weights: the table (like q_norm / k_norm / the hc norms) holds the EFFECTIVE weight ``1 + w``, the wheel
        kernel adds the 1 itself -> ``w = t - 1`` into the buffers reserved in the ARM's quiet window (no allocation here: copy + in-place sub, the
        same as ``(t.float() - 1).half()``, rounding <= 0.5 ulp for |w| >= 0.5 and exact inside [0.5, 2]). Stream-ordered before the first pass."""
        pools = getattr(self, "pools", None)
        hcraw = getattr(pools, "hcraw", None) or {}
        if pools is None or not (pools.wraw or hcraw):
            return
        raw_on = v100_hc_raw_on()
        with self.ops.stream_ctx():
            for l, d in pools.wraw.items():
                w = self.weights.get(l, {})
                for raw, eff in (("qsa.idx_q_raw", "qsa.idx_q_norm"), ("qsa.idx_k_raw", "qsa.idx_k_norm")):
                    if eff in w:
                        d[raw].copy_(w[eff])
                        d[raw].sub_(1.0)
            # formhp-pf2b-v100hcraw-1126 (264): the two HC norms of every layer, the same way -- the wheel's HC kernels add the 1 themselves
            for l, d in hcraw.items():
                w = self.weights.get(l, {})
                for k in HC_NORMS:
                    if k in w and tuple(w[k].shape) == tuple(d[k].shape):
                        d[k].copy_(w[k])
                        if raw_on:
                            d[k].sub_(1.0)
        if hcraw and not getattr(self, "_hcraw_said", None) == raw_on:
            self._hcraw_said = raw_on
            log(f"{LINE} HC-NORM rank={self.spec.rank} episode={self.spec.episode} layers={sorted(hcraw)}: the HC norms' weights for the wheel kernels are "
                + ("RAW (table - 1; the kernel adds the 1 -- formhp-pf2b-v100hcraw-1126)" if raw_on else
                   f"the TABLE's 1 + w ({V100_HC_RAW_ENV}=0: the kernel adds 1 again = the form before)"))

    def _random_weights(self) -> None:
        """purpose=devtest only (StageSpec refuses it otherwise): seeded fp16 weights of the checkpoint shapes."""
        gen = torch.Generator(device=self.dev).manual_seed(1109)
        for l, kind in zip(self.layers, self.spec.kinds):
            d = {}
            for name, shape, dt in weight_table(kind, self.spec.g):
                t = torch.randn(*shape, generator=gen, device=self.dev, dtype=torch.float32)
                if name.endswith("norm"):
                    t = 1.0 + 0.05 * t
                elif name == "gdn.A_log":
                    t = 0.1 * t
                else:
                    t = t * (0.5 / max(1.0, float(shape[-1])) ** 0.5)
                d[name] = t.to(dt)
            self.weights[l] = d

    def _acts(self, W: int) -> Acts:
        """pf2bfest-v100-1110: ONE allocation for the widest planned width (only the groups the layer kinds use), narrower widths = views of it (tail widths cost
        nothing). A width beyond the allocation (an unplanned late shape) gets an allocation of its own (made in the late capture's quiet window)."""
        if W not in self.acts:
            top = self.acts_width()
            base = self.acts.get(top) if top else None
            if base is None and W <= top:
                base = self.acts[top] = Acts(top, self.spec.g, self.dev, groups=acts_groups_for(self.spec.kinds))
            if base is not None and W <= top:
                self.acts[W] = base if W == top else base.narrowed(W)
            else:
                self.acts[W] = Acts(W, self.spec.g, self.dev, groups=acts_groups_for(self.spec.kinds))
        return self.acts[W]

    def _meta(self, W: int, n: int) -> Meta:
        if (W, n) not in self.metas:
            self.metas[(W, n)] = Meta(W, n, ppr=self.cap["ppr"], ippr=self.cap["ippr"], dev=self.dev,
                                      pin=bool(getattr(self.dev, "type", str(self.dev)) == "cuda"))
        return self.metas[(W, n)]

    def ensure(self, W: int, n: int, *, late: bool = False) -> None:
        """Capture every layer at (width W, n requests): warm-up + capture on the scratch slot / page, the parts' buffers made on the stage
        stream in the stage pool, all inside a quiet window (a late shape opens its own: point 2)."""
        if all((l, W, n) in self.graphs for l in self.layers):
            return
        if late:
            with self.in_quiet(f"late capture W{W} n{n}"):
                self._ensure(W, n)
            self.publish_mib("late_capture", rising_only=True)
            self.stats["late_capture"] += 1
            self.log(f"{LINE} LATE CAPTURE width {W} nreq {n} (in a quiet window, before the pass was queued): the plan's shapes "
                     f"{list(self.spec.shapes)} did not list it")
            return
        # A12 D-1: a known key (the pool reserved in the alloc window) captures with no window; an unknown one takes a short window per layer
        if self.graph_key() in self.graph_need:
            self._need_reserved("capture")
            self._ensure(W, n, windows=False)
        else:
            self._ensure(W, n, windows=True)

    def _ensure(self, W: int, n: int, windows: bool = False) -> None:
        if self.capture_forbidden:
            raise StageRefused(f"graph capture for width {W} nreq {n} at run time is FORBIDDEN (graphs are recorded at boot only; the boot "
                               "capture did not cover this shape) -- refused by name, the host runs the episode without this card's stage")
        t0 = time.perf_counter()
        with self.ops.stream_ctx():
            a, m = self._acts(W), self._meta(W, n)
            m.load(m.prime_image(self.pages))
            m.qsl_cpu.copy_(torch.tensor([W * i // n for i in range(n + 1)], dtype=torch.int32))
            with (self.guard() if self.guard is not None else contextlib.nullcontext()):
                for i, (l, kind) in enumerate(zip(self.layers, self.spec.kinds)):
                    if (l, W, n) in self.graphs:
                        continue
                    own = windows and not self._qdepth      # a window of this layer's own (not when an enclosing one holds the round thread)
                    self.capture_windows += int(own)
                    with (self.in_quiet(f"capture l{l} W{W}") if windows else contextlib.nullcontext()):
                        parts = self.factory.parts(l, kind, a, m, self.pools, self.weights.get(l, {}), first=i == 0, last=i == len(self.layers) - 1)
                        lg = LayerGraph((l, W, n), parts, self.ops)
                    self.graphs[(l, W, n)] = lg
                    self.stats["captured"] += lg.graphs
                    for nm, why in lg.gaps:
                        self.log(f"{LINE} GAP layer {l} width {W} nreq {n}: {nm} runs eager between graph pieces -- {why}")
        self.stats["capture_ms"] += (time.perf_counter() - t0) * 1e3

    # -- transport --------------------------------------------------------------------------------------------------------------------
    def _plain(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        """M1: an unframed write into a receiver goes through the status-gated copy (CudaOps.copy); the CPU form copies."""
        cp = getattr(self.ops, "copy", None)
        if cp is not None:
            cp(dst, src)
        else:
            dst[: src.numel()].copy_(src.reshape(-1), non_blocking=True)

    def _take(self, blk: Block, a: Acts) -> None:
        sp, ops = self.spec, self.ops
        if getattr(self, "relay", None) is not None:     # the realstage5 FILE relay (test path): same stage, other transport
            self.relay.take(blk, a)
            self.n_take += 1
            self.stats["takes"] += 1
            return
        if sp.inbox is None:     # devtest first stage: synthetic HC rows (StageSpec refuses a serving stage without inbox)
            gen = torch.Generator(device=self.dev).manual_seed(77 + blk.seq)
            a.x_in.copy_(torch.randn(a.x_in.shape, generator=gen, device=self.dev).to(a.x_in.dtype))
            a.ids.copy_(torch.arange(blk.rows, dtype=torch.int32, device=self.dev))
            return
        L = sp.inbox.layout
        k, u = L.slot_of(self.n_take), L.use_of(self.n_take)
        win = self.inbox_win.t[self.inbox_off:]
        ops.wait_u32(win, L.arrive_flag(k), u)
        _mk = getattr(self, "_blk_mark", None)
        if _mk is not None:
            _mk("arrived")                    # (212) the wait for the block's arrival ends here
        nb = blk.rows * L.hc_row_bytes
        if L.framed:
            _rin = getattr(self, "_in_relay", None)
            if _rin is not None:
                # (301) the sender framed on its card and copied the frame into the edge's block: this copy (same stream, behind the
                # arrival wait) puts it into this card's OWN slot; the check below is unchanged
                _nf = min(int(framed_bytes(L.payload_bytes)), int(L.slot_bytes))
                win[L.slot(k): L.slot(k) + _nf].copy_(_rin[L.slot(k): L.slot(k) + _nf], non_blocking=True)
                ops.counts["take_relay"] = int(ops.counts.get("take_relay", 0)) + 1
            ops.frame_recv(win[L.slot(k): L.slot(k) + L.slot_bytes], L.payload_bytes, frame_round(sp.episode, self.n_take), sp.inbox.salt,
                           self._in_buf, self.in_stats)
            body, io = self._in_buf, ARG_BYTES + L.width * L.hc_row_bytes
            ids = body[io: io + blk.rows * 4]
            hc_base = ARG_BYTES
        else:
            body, hc_base = win, L.hc_off(k)
            ids = win[L.ids_off(k): L.ids_off(k) + blk.rows * 4]
        if sp.input_embed:   # the FIRST remote segment: the input link carries the EMBEDDING rows [rows, hidden] (A4) -> the stream = 4 copies
            H = sp.g["hidden"]
            e = body[hc_base: hc_base + blk.rows * H * 2].view(sp.wire_dtype).view(blk.rows, H)
            a.x_in[: blk.rows].copy_(e.repeat(1, sp.g["hc_count"]))
        else:
            a.x_in.copy_(body[hc_base: hc_base + nb].view(sp.wire_dtype).view(blk.rows, -1))
        a.ids.copy_(ids.view(torch.int32))
        if self.in_credit is not None:
            ops.write_u32(self.in_credit.t, sp.inbox.offset + L.consumed_flag(k), u)
        self.n_take += 1
        self.stats["takes"] += 1

    def _send(self, blk: Block, a: Acts, m: Meta, rows: Optional[Tuple[int, ...]]) -> int:
        """SEND (the FlagHandoffSender order): WAIT own credit >= u-1 -> payload -> framed (gated frSendTile + read-back fence) or plain (gated
        copies + read-back fence) -> arrive = u. The argument bytes and the output rows come from the block's meta image (on the card)."""
        sp, ops = self.spec, self.ops
        if getattr(self, "relay", None) is not None:
            if rows is not None and len(rows) == 0:
                return 0
            self.relay.send(blk, a, rows)
            self.n_put += 1
            self.stats["sends"] += 1
            return 1
        if sp.out is None or (rows is not None and len(rows) == 0):
            return 0
        L = sp.out.layout
        k, u = L.slot_of(self.n_put), L.use_of(self.n_put)
        y, ids = a.y[: blk.rows], a.ids[: blk.rows]
        if rows is not None:
            idx = m.v["outsel"][: len(rows)]
            y, ids = y.index_select(0, idx), ids.index_select(0, idx)
        hc = y.to(sp.wire_dtype).contiguous().view(torch.uint8).reshape(-1)
        if u > 1:
            hb = self.credit_blocks.get("hand_out")
            if sp.credit_wait is not None and hb is None:
                raise StageRefused("credit_wait carries no credit block for the hand-out link")
            ops.wait_u32(hb.t if hb is not None else self.inbox_win.t, self.out_credit_off + L.consumed_flag(k), u - 1)
        _mk = getattr(self, "_blk_mark", None)
        if _mk is not None:
            _mk("credit")                     # (212) the wait for the receiver's credit ends here
        dst, base = self.out_region.t, _link_base(sp.out.region, sp.out.offset)      # (203)
        if L.framed:
            pay = framed_payload(L, m.v["arg"], hc, ids)
            _rl = getattr(self, "_out_relay", None)            # (300) decided at this episode's ARM, the same on both ends of the edge
            if _rl is not None:
                ops.frame_send(dst[base + L.slot(k): base + L.slot(k) + L.slot_bytes], pay, frame_round(sp.episode, self.n_put), sp.out.salt,
                               self.out_stats, self._fence, img=getattr(self, "_out_img", None),
                               relay=_rl[base + L.slot(k): base + L.slot(k) + L.slot_bytes])
            else:
                _img = getattr(self, "_out_img", None) if v100_frame_local_on() else None      # (209) read per send: the switch file turns it off
                ops.frame_send(dst[base + L.slot(k): base + L.slot(k) + L.slot_bytes], pay, frame_round(sp.episode, self.n_put), sp.out.salt,
                               self.out_stats, self._fence, **({"img": _img} if _img is not None else {}))
        else:
            self._plain(dst[base + L.arg_off(k): base + L.arg_off(k) + ARG_BYTES], m.v["arg"])
            self._plain(dst[base + L.hc_off(k): base + L.hc_off(k) + hc.numel()], hc)
            ib = ids.contiguous().view(torch.uint8).reshape(-1)
            self._plain(dst[base + L.ids_off(k): base + L.ids_off(k) + ib.numel()], ib)
            ops.fence(dst, base + L.ids_off(k) + max(0, ib.numel() - 4), self._fence)
        ops.write_u32(dst, base + L.arrive_flag(k), u)
        self.n_put += 1
        self.stats["sends"] += 1
        return 1

    def _bsend(self, name: str, buf: torch.Tensor, arg: Optional[torch.Tensor] = None, mark: Optional[str] = None) -> int:
        """formhp_pf2b_exec.send_bytes: ``buf`` over the byte link in ceil(n / row) puts (each: credit wait, framed / plain body, fence,
        arrive). Rounds frame_round(episode, n) per put, n counting the link's puts in the episode."""
        sp, ops, lk = self.spec, self.ops, self.links[name]
        L, row = lk["L"], int(lk["L"].hc_row_bytes)
        arg = self._zero_arg if arg is None else arg
        n = int(buf.numel())
        puts = 0
        for o in range(0, max(n, 1), row):
            piece = buf[o: o + row]
            k, u = L.slot_of(lk["n"]), L.use_of(lk["n"])
            if u > 1:
                ops.wait_u32(lk.get("wait_t", self.inbox_win.t), lk["credit_off"] + L.consumed_flag(k), u - 1)
            if mark is not None and o == 0:
                _mk = getattr(self, "_blk_mark", None)
                if _mk is not None:
                    _mk(mark)                 # (254) the wait for the link's credit (the first put's) ends here
            dst, base = lk["dst"], lk["base"]
            if L.framed:
                ops.frame_send(dst[base + L.slot(k): base + L.slot(k) + L.slot_bytes], framed_payload(L, arg, piece, None),
                               frame_round(sp.episode, lk["n"]), lk["salt"], lk["stats"], self._fence)
            else:
                self._plain(dst[base + L.arg_off(k): base + L.arg_off(k) + ARG_BYTES], arg)
                if piece.numel():
                    self._plain(dst[base + L.hc_off(k): base + L.hc_off(k) + piece.numel()], piece)
                ops.fence(dst, base + L.arrive_flag(k), self._fence)
            ops.write_u32(dst, base + L.arrive_flag(k), u)
            lk["n"] += 1
            puts += 1
        return puts

    def _brecv(self, name: str, n: int, out: torch.Tensor) -> int:
        """formhp_pf2b_exec.recv_bytes: ``n`` bytes of the byte link into ``out`` (ceil(n / row) takes; framed: frRecvTile verify)."""
        sp, ops, lk = self.spec, self.ops, self.links[name]
        L, row = lk["L"], int(lk["L"].hc_row_bytes)
        win, base = lk["dst"], lk["base"]
        takes = 0
        for o in range(0, max(int(n), 1), row):
            m_ = min(row, int(n) - o)
            k, u = L.slot_of(lk["n"]), L.use_of(lk["n"])
            ops.wait_u32(win, base + L.arrive_flag(k), u)
            if L.framed:
                ops.frame_recv(win[base + L.slot(k): base + L.slot(k) + L.slot_bytes], L.payload_bytes, frame_round(sp.episode, lk["n"]),
                               lk["salt"], lk["scratch"], lk["stats"])
                if m_ > 0:
                    out[o: o + m_].copy_(lk["scratch"][ARG_BYTES: ARG_BYTES + m_])
            elif m_ > 0:
                out[o: o + m_].copy_(win[base + L.hc_off(k): base + L.hc_off(k) + m_])
            ops.write_u32(lk["credit"].t, lk["credit_off"] + L.consumed_flag(k), u)
            lk["n"] += 1
            takes += 1
        return takes

    def _send_aux(self, blk: Block, a: Acts, m: Meta) -> None:
        """A4 / K2: ONE byte payload per block over the aux route -- bf16 [n_aux, rows, hidden], capture layers ascending."""
        if self.spec.aux is None or getattr(self, "relay", None) is not None:
            return
        self._bsend("aux", a.aux[:, : blk.rows].contiguous().view(torch.uint8).reshape(-1))
        self.stats["aux_out"] += 1

    def _kv_out(self, blk: Block, m: Meta) -> None:
        """KV_OUT, one payload per BLOCK of a QSA segment (A4 / F5): the block's K / V rows quantized to int8_g64 with the host's formula (F3) +
        the QSA compressed keys of its group starts (bf16), packed in the sorted-key wire order (kv_payload_spec), over the kv byte link."""
        if self.spec.kv_link is None or not self.attn_layers:
            return
        g = self.spec.g
        hd, hkv = g["head_dim"], g["hkv"]
        # formhp-pf2b-v100kvpad-1126 (250): only the block's REAL rows go home. Z1D48 (bd4946fd22), the first episode with an attention
        # layer on a V100 that ran: 63808 rows = 31 x 2048 + 320, the last block padded to 2048 with the scratch segment ("blocks=32 rows=65536 ...
        # kv_out=32 ... ck=16384") -- this payload carried all 2048 rows and the scratch groups' keys, the host unpacked the 320 rows it expects
        # (formhp_pf2b_exec.HostPass._block_locs: "the peer sends only the real rows"): V and the bf16 index keys came out of shifted int8 bytes, and
        # the next pass of today's path ended in "[nan-guard] FIRST non-finite mlp_in at layer 27 ... rows=64, context depth=72064", "NAN-RESPONSE
        # HALT" -- the server stopped by name. (226) had closed the same gap for STATE_OUT.
        rows = int(getattr(m, "n_home", blk.rows))
        if rows <= 0:
            return                                # a block of scratch rows alone: nothing goes home
        cells = m.v["kv_loc"][:rows]
        n_ck = int(getattr(m, "n_ck_home", getattr(m, "n_ck", 0)))      # (250) the keys of the real rows' groups only
        ckc = m.v["ck_cell"][:n_ck]
        n_ks = int(getattr(m, "n_ks", 0)) if self.KS_WIRE else 0
        ksc = m.v["ks_tail"][:n_ks]
        pay: Dict[str, torch.Tensor] = {}
        for l in self.attn_layers:
            kf = torch.stack([self.pools.kc[l][h].view(-1, hd).index_select(0, cells) for h in range(hkv)], dim=1)
            vf = torch.stack([self.pools.vc[l][h].view(-1, hd).index_select(0, cells) for h in range(hkv)], dim=1)
            pay[f"{WB_K}{l}"] = kv_quantize_rows(kf).view(rows, 1, -1)
            pay[f"{WB_V}{l}"] = kv_quantize_rows(vf).view(rows, 1, -1)
            if n_ck:
                pay[f"{WB_QK}{l}"] = self.pools.ik[l].view(-1, g["idx_dim"]).index_select(0, ckc).to(torch.bfloat16).view(n_ck, 1, -1)
            if n_ks:
                # R-C: the RAW index keys of the open end group (positions [end - end % 4, end) per segment, segment order) from the per-slot ring. The ring is
                # fp16 (the V100 computes in fp16), the wire is bf16 (index_state_dtype of the host): THE CAST fp16 -> bf16 (3 mantissa bits, rel. 2^-8) is named
                # here and tested by tolerance. The host sets the RoPE positions itself; none go over the wire.
                pay[f"{WB_QS}{l}"] = self.pools.ks[l].view(-1, g["idx_dim"]).index_select(0, ksc).to(torch.bfloat16).view(n_ks, 1, -1)
        spec = kv_payload_spec(self.attn_layers, [], rows, 0, n_ck, gdn_wb=False, g=g, n_ks=n_ks)
        buf = torch.cat([pay[k].contiguous().view(torch.uint8).reshape(-1) for k, _s, _d in spec])
        _mk = getattr(self, "_blk_mark", None)
        if _mk is not None:
            _mk("kvg")                        # (254) the K/V rows are gathered and packed; the link's credit wait begins
        self._bsend("kv_link", buf, mark="kvw")
        self.stats["kv_out"] += 1

    #: R-C (design section 6 (a)): the raw-key RING TAIL of an open end group goes to the host as ``pf2b_qsa_ks:<l>`` (bf16, between ``pf2b_qsa_ck:`` and
    #: ``swing_k:``), packed in ``_kv_out`` from ``pools.ks`` at ``Meta.ks_tail``. ON: the ring is filled by the wheel pre-indexer (its work item 0) AND by the
    #: torch rebuild (a fixed-shape copy of the tail rows in ``qsa.kv_append``), so both forms carry it and the handshake's ``qsa`` may be 1. KS_WIRE False
    #: (a test switch of the pending path) would send ``n_ks = 0`` and NAME the rows held back (``ks_pending``).
    KS_WIRE = True

    def _ks_out(self, m: Meta, n_ck: int) -> None:
        self.stats["ck"] += int(n_ck)
        self.stats["groups"] += int(getattr(m, "n_groups", 0)) * len(self.attn_layers)
        n_ks = int(getattr(m, "n_ks", 0))
        self.stats["ks_tail"] += n_ks
        if n_ks and self.KS_WIRE and self.spec.kv_link is not None:
            self.stats["ks_sent"] += n_ks
        if n_ks and not self.KS_WIRE:
            self.stats["ks_pending"] += n_ks
            if not getattr(self, "_ks_warned", False):
                self._ks_warned = True
                self.log(f"{LINE} WARN rank={self.spec.rank} episode={self.spec.episode} ks_pending={n_ks} (the open end group's raw keys stay on "
                         "this card: the pf2b_qsa_ks ring payload is not on the wire yet, design section 6 R-C -- the host closes that group from "
                         "a stale ring; named, once per episode)")

    def _state_out(self, ords: Sequence[int], snaps: Optional[Sequence[Mapping[int, Tuple[torch.Tensor, torch.Tensor]]]] = None) -> None:
        """STATE_OUT: per request of the pass in batch order, ONE payload of every GDN layer of the segment (conv fp16 -> bf16 = the host's
        model dtype, F12; temporal fp32 unchanged), over the state link. (227) behind them the states saved at the pass's marks
        (``snaps``, in block order), in the same layout."""
        if self.spec.state_out_link is None or not self.gdn_layers:
            return
        for o in ords:
            if int(o) < 0:
                # formhp-pf2b-v100pad-1125 (226): the padding SCRATCH ordinal of a short block sends no STATE_OUT -- the 3080 stage's rule
                # (formhp_pf2b_stagesvc._state_out, part 4c review C2: "the host receives one payload per REAL request; an extra one shifts every
                # later pass onto request 0 / hangs credits"), missing here. Z1D25 (3581f3568d) and Z1D27,
                # the first passes with a short last block inside an episode (the corridor had cut 81920 rows to 78272 / 74624): both V100
                # computed all 39 blocks, "state_out=3" after two passes (1 + 2), then "DEFECT ... wait_status=1 (timeout)", "pass 2: a flag
                # never came", "PEER-DEAD rank 3" -- the scheduler ended, the server was gone.
                continue
            s = self.pages.slot_of(o)
            pay = {}
            for l in self.gdn_layers:
                pay[f"{WB_SSM}{l}.0"] = self.pools.conv[l][s: s + 1].to(torch.bfloat16)
                pay[f"{WB_SSM}{l}.1"] = self.pools.ssm[l][s: s + 1]
            spec = kv_payload_spec([], self.gdn_layers, 0, 1, 0, gdn_wb=True, g=self.spec.g)
            self._bsend("state_out_link", torch.cat([pay[k].contiguous().view(torch.uint8).reshape(-1) for k, _s, _d in spec]))
            self.stats["state_out"] += 1
        for snap in (snaps or ()):
            pay = {}
            for l in self.gdn_layers:
                conv, ssm = snap[l]
                pay[f"{WB_SSM}{l}.0"] = conv.to(torch.bfloat16)
                pay[f"{WB_SSM}{l}.1"] = ssm
            spec = kv_payload_spec([], self.gdn_layers, 0, 1, 0, gdn_wb=True, g=self.spec.g)
            self._bsend("state_out_link", torch.cat([pay[k].contiguous().view(torch.uint8).reshape(-1) for k, _s, _d in spec]))
            self.stats["snap_out"] = int(self.stats.get("snap_out", 0)) + 1

    def _state_buf_for(self, need: int, n: int) -> torch.Tensor:
        """The STATE_IN receive buffer for a payload of ``n`` bytes (allocation size ``need``): the standing one while it is big enough, else a new one made in a quiet window.
        formhp-einecode H1 (review 12.11.): the OLD buffer is let go BEFORE the new one is allocated -- the allocator then reuses its block for the new one instead of holding
        both (old + new at the pass's longest prefix, on a card the V100 plan books to the MiB). The reference drops under the quiet window, on the stream the copies use."""
        buf = getattr(self, "_state_buf", None)
        if buf is None or buf.numel() < n:
            with self.in_quiet(f"STATE_IN buffer {need >> 20} MiB"):
                with self.ops.stream_ctx():
                    self._state_buf = buf = None
                    self._state_buf = buf = torch.empty(need, dtype=torch.uint8, device=self.dev)
        return buf

    def _state_in(self, o: int, prefix: int) -> None:
        """STATE_IN + KV_IN of a request at its FIRST appearance with a prefix (A4): one combined payload over the state link (STATE_ARG);
        K / V int8_g64 -> fp16 cache (cast, <= 0.5 ulp, clamped), compressed keys bf16 -> fp16 at the group starts, conv bf16 -> fp16 (F12),
        temporal fp32. The receive buffer is made in a quiet window (its size depends on the prefix)."""
        sp, g = self.spec, self.spec.g
        if sp.state_in_link is None:
            raise StageRefused(f"request {o} arrives with prefix {prefix}, but no STATE_IN / KV_IN route ('state', host, this card, li {sp.li})")
        R = g["idx_ratio"]
        n_ck = -(-int(prefix) // R) if self.attn_layers else 0
        spec = kv_payload_spec(self.attn_layers, self.gdn_layers, int(prefix), 1, n_ck, gdn_wb=bool(self.gdn_layers), g=g)
        n = spec_bytes(spec)
        # Review A1b: the size of the receive buffer is THE one formula (``kv_in_bytes_of``, the same the card's ``kv_in_bytes`` and the host's ask use) -- not a second ``_al(spec_bytes(...))`` here
        need = kv_in_bytes_of(self.attn_layers, self.gdn_layers, int(prefix), g)
        if need < n:
            raise StageRefused(f"request {o}: kv_in_bytes_of says {need} B but the STATE_IN payload is {n} B (the formula and the payload spec drifted apart)")
        buf = self._state_buf_for(need, n)
        with self.ops.stream_ctx():
            self._brecv("state_in_link", n, buf)
            off = 0
            hd, hkv, kq = g["head_dim"], g["hkv"], kv_int8_row_bytes(g["hkv"], g["head_dim"])
            s = self.pages.slot_of(o)
            cells = torch.arange(int(prefix), device=self.dev) + self.pages.cell0(o)
            for key, shp, dt in spec:
                nbk = _nb(shp, dt)
                t = buf[off: off + nbk]
                off += nbk
                kind, rest = key.split(":", 1)
                if key.startswith(WB_K) or key.startswith(WB_V):
                    l = int(rest)
                    pool = self.pools.kc[l] if key.startswith(WB_K) else self.pools.vc[l]
                    rows_ = t.view(-1, kq)
                    # review-v100lease-1109: dequantized in chunks of STATE_IN_CHUNK rows -- the fp32 temporaries of a whole prefix (~7 KiB per
                    # row: 100k tokens = ~700 MiB) would outgrow the pass reserve and cudaMalloc outside a quiet window, unbooked (H3a / M4)
                    for c0 in range(0, int(rows_.shape[0]), STATE_IN_CHUNK):
                        f = kv_dequantize_rows(rows_[c0: c0 + STATE_IN_CHUNK], hkv, hd)
                        cc = cells[c0: c0 + STATE_IN_CHUNK]
                        for h in range(hkv):
                            pool[h].view(-1, hd).index_copy_(0, cc, f[:, h].contiguous())
                elif key.startswith(WB_QK):
                    l = int(rest)
                    ic = torch.arange(n_ck, device=self.dev) + self.pages.icell0(o)
                    self.pools.ik[l].view(-1, g["idx_dim"]).index_copy_(0, ic, t.view(torch.bfloat16).view(n_ck, -1).to(torch.float16))
                else:
                    l, i = (int(x) for x in rest.split("."))
                    if i == 0:
                        self.pools.conv[l][s].copy_(t.view(torch.bfloat16).view(shp[1:]).to(torch.float16))
                    else:
                        self.pools.ssm[l][s].copy_(t.view(torch.float32).view(shp[1:]))
        self.stats["state_in"] += 1

    # -- a pass ---------------------------------------------------------------------------------------------------------------------
    def begin_pass(self, man: Manifest) -> Dict[str, Any]:
        """Shapes the plan did not list are captured FIRST (in a quiet window); STATE_IN / KV_IN of requests new to the episode with a prefix;
        then the pass's blocks are queued (queue_block) and closed (end_pass) -- nothing in between waits on the device."""
        if self.state != "ready":
            raise StageRefused(f"pass {man.seq}: the stage is {self.state}, not ready")
        unknown = sorted({s_.req for b_ in man.blocks for s_ in b_.segs if s_.req >= 0 and s_.req not in self.pages.slot})
        if unknown:        # before any capture / copy: the pass is lost BY NAME (the order thread NACKs / fails the episode), no request is rejected
            raise StageRefused(f"pass {man.seq}: request ordinal(s) {unknown} beyond the ARM's max_reqs {len(self.pages.slot)} (ordinals 0..{len(self.pages.slot) - 1})")
        for b in man.blocks:
            self.ensure(b.rows, len(b.segs), late=True)
        ords: List[int] = []
        for b in man.blocks:
            for s in b.segs:
                if s.req not in ords:
                    ords.append(s.req)
                if s.req not in self.seen:
                    self.seen[s.req] = int(s.prefix)
                    if s.prefix > 0 and (self.gdn_layers or self.attn_layers):
                        self._state_in(s.req, int(s.prefix))
        ops = self.ops
        return {"man": man, "t0": time.perf_counter(), "ords": ords, "rows": 0, "gap": 0, "sends": 0, "used": [], "i": 0,
                "sample": {nm: ops.event(timing=True) for nm in ("a", "b", "c")}, "lev": [ops.event(timing=True) for _ in self.layers],
                "blk": [] if v100_blockclock_on() else None}

    def queue_block(self, ctx: Dict[str, Any], b: Block, outs: Optional[Tuple[int, ...]]) -> None:
        if self.attn_layers:
            R_ = self.spec.g["idx_ratio"]
            off = [s_.pos0 for s_ in b.segs if s_.pos0 % R_]
            if off:     # S1: micro-batches are cut on the QSA grain; a group that starts BEFORE the chunk would be skipped silently -- refused by name instead
                raise StageRefused(f"block {b.seq}: QSA layers need every segment to start on the grain of {R_} positions, got pos0 {off} (a group over the "
                                   "chunk start would be skipped without a key)")
        cs = getattr(self.pools, "cos_sin", None)
        if cs is not None:      # the pre-indexer reads cos|sin at pos * 64 UNCHECKED: a position past the table is refused by name, never read out of bounds
            top = max(s.pos0 + s.length for s in b.segs)
            if top > cs.shape[0]:
                raise StageRefused(f"block {b.seq}: position {top - 1} is past the RoPE table ({cs.shape[0]} rows = the episode's prefix_end "
                                   f"{self.spec.prefix_end}) -- the ARM's lengths do not cover this block")
        if self.attn_layers:
            top_ = max(s_.pos0 + s_.length for s_ in b.segs)
            if top_ > self.spec.prefix_end:     # the pages hold the episode end and not a position more
                raise StageRefused(f"block {b.seq}: position {top_ - 1} is past the episode end {self.spec.prefix_end} (prefix0 {self.spec.prefix0} + "
                                   f"{self.spec.rest_tokens} tokens): the stage's pages are sized after it -- refused by name")
        i = ctx["i"]
        ctx["i"] += 1
        W, n = b.rows, len(b.segs)
        sample, lev = ctx["sample"], ctx["lev"]
        bk = ctx.get("blk")
        mk: Optional[Dict[str, Any]] = {} if bk is not None else None

        def mark(nm: str) -> None:
            # formhp-pf2b-v100clock-1125 (212): one timing event on the stage stream (nothing waits; read in finish_pass)
            if mk is not None:
                try:
                    ev_ = self.ops.event(timing=True)
                    ev_.record()
                    mk[nm] = ev_
                except Exception:  # noqa: BLE001 -- an instrument
                    pass

        self._blk_mark = mark if mk is not None else None      # _take / _send mark "arrived" / "credit" behind their waits
        with self.ops.stream_ctx():
            a, m = self.acts[W], self.metas[(W, n)]
            if i == 0:
                sample["a"].record()
            mark("a")
            self._take(b, a)
            ri = self._ring_ctr
            self._ring_ctr += 1
            m.load(m.image(b, ri, self.pages, outs))
            ctx["used"].append((m, ri % len(m.ring)))
            m.qsl_cpu.copy_(torch.tensor([s.start for s in b.segs] + [W], dtype=torch.int32))
            if i == 0:
                sample["b"].record()
            mark("b")
            fpb = self._fp_block(ctx, b)                 # (265) the number probe takes this block (None = not this one)
            if fpb is not None:
                self._fp_take(fpb, "x0", a.x_in, 0)
                self._fp_take(fpb, "xm", a.x_in, W // 2)
            for j, l in enumerate(self.layers):
                ctx["gap"] += self.graphs[(l, W, n)].replay()
                self.stats["replayed"] += 1
                if fpb is not None:
                    _tp = (getattr(self.pools, "fp_tap", None) or {}).get(l)
                    if _tp is not None:
                        self._fp_take(fpb, f"L{l}.attn_in", _tp.view(1, -1), 0)
                    for nm, fld in FPRINT_LAYER_FIELDS:
                        _t = getattr(a, fld, None)
                        if _t is not None and torch.is_tensor(_t) and _t.numel() % W == 0:
                            _t = _t.reshape(W, -1)       # a buffer a head a row (the gated norm's) is a block row again
                        self._fp_take(fpb, f"L{l}.{nm}", _t, 0)
                if i == 0:
                    lev[j].record()
            if fpb is not None:
                self._fp_take(fpb, "y0", getattr(a, "y", None), 0)
                self._fp_take(fpb, "ym", getattr(a, "y", None), W // 2)
            if int(getattr(b, "flags", 0) or 0) & _PG.F_SNAP:
                self._snap_take(ctx, b)
            mark("l")
            ctx["sends"] += self._send(b, a, m, outs)
            mark("s")
            self._send_aux(b, a, m)
            self._kv_out(b, m)
            if self.attn_layers:
                self._ks_out(m, int(getattr(m, "n_ck", 0)))          # the QSA accounting (ck / groups / the ring tail held back) does not depend on the KV link
            if i == 0:
                sample["c"].record()
            mark("c")
        self._blk_mark = None
        if mk is not None:
            bk.append(mk)
        ctx["rows"] += W

    # -- (265) the number probe ---------------------------------------------------------------------------------------------------------
    def _fp_block(self, ctx: Dict[str, Any], b: Block) -> Optional[Dict[str, Any]]:
        """The probe's record of block ``b`` when it is taken (the switch on, the buffer there, the pass's first block or a block on the absolute
        grid ``pos0 // rows % FPRINT_EVERY == 0`` -- formhp_pf2b_meta.fprint_due --, slots left). The records ride on the PASS (``ctx['fp']`` ->
        the ticket's sample): a pass has one half of the buffer (its number's parity), so the rows of a pass queued behind this one do not land
        in the slots this one is read from."""
        buf = getattr(self, "_fp_dev", None)
        if buf is None or not fprint_on():
            return None
        pos0 = min([int(s_.pos0) for s_ in b.segs if int(s_.req) >= 0] or [-1])
        rows_b = int(getattr(b, "rows", 0) or 0)
        if not (int(getattr(b, "seq", -1)) == 0 or (rows_b > 0 and pos0 >= 0 and (pos0 // rows_b) % FPRINT_EVERY == 0)):
            return None
        notes = ctx.setdefault("fp", [])
        half = int(buf.shape[0]) // 2
        used = sum(len(x["rows"]) for x in notes)
        if used + 4 + (1 + len(FPRINT_LAYER_FIELDS)) * len(self.layers) > half:
            return None
        base = (int(getattr(ctx.get("man"), "seq", 0) or 0) % 2) * half + used
        rec = {"seq": int(b.seq), "pos0": pos0, "rows": [], "base": base}
        notes.append(rec)
        return rec

    def _fp_take(self, rec: Dict[str, Any], name: str, t: Optional[torch.Tensor], row: int) -> None:
        """ONE row of a static buffer into the probe's next slot (a device copy on the stage stream, behind what wrote the row)."""
        if t is None or not torch.is_tensor(t) or t.dim() < 2 or int(t.shape[0]) <= int(row):
            return
        r = t[int(row)].reshape(-1)
        n = min(int(r.numel()), int(self._fp_dev.shape[1]))
        i = int(rec["base"]) + len(rec["rows"])
        self._fp_dev[i, :n].copy_(r[:n])
        rec["rows"].append((name, n))

    def fprint_lines(self, notes: Optional[Sequence[Dict[str, Any]]]) -> List[str]:
        """Behind a pass (the stream reached its end): the pass's probe rows read ONCE and said, one line a probed block. Never raises."""
        out: List[str] = []
        notes = [x for x in (notes or ()) if x.get("rows")]
        if not notes:
            return out
        try:
            sp = self.spec
            lo = min(int(x["base"]) for x in notes)
            hi = max(int(x["base"]) + len(x["rows"]) for x in notes)
            host = self._fp_dev[lo:hi].to("cpu")
            for j_, rec in enumerate(notes):
                words = []
                got = {}
                for k, (name, n) in enumerate(rec["rows"]):
                    got[name] = host[int(rec["base"]) - lo + k, :n]
                    words.append(f"{name}=" + ",".join(f"{v:.5g}" for v in fprint_values(got[name])))
                if j_ == 0 and "x0" in got:              # (266) once a pass: the first layer's two HC reads of this row, recomputed from the tables
                    words.extend(self._fp_mix_reference(got["x0"], got.get(f"L{int(self.layers[0])}.attn_out")))
                out.append(f"{LINE} FPRINT rank={sp.rank} episode={sp.episode} layers=[{sp.layers[0]},{sp.layers[1]}) block={rec['seq']} pos0={rec['pos0']} "
                           f"{' '.join(words)} -- {FPRINT_K} projections + rms of single rows (x = this card's input, L<n>.* = row 0 behind layer n's "
                           f"parts, y = its output; formhp-pf2b-fprint-1126; {FPRINT_ENV}=0 = off)")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            out.append(f"{LINE} FPRINT rank={getattr(self.spec, 'rank', '?')}: not read ({type(exc).__name__}: {str(exc)[:120]})")
        return out

    def _fp_mix_reference(self, x0: torch.Tensor, attn_out: Optional[torch.Tensor] = None) -> List[str]:
        """(266) The first layer's attention-block input of the row ``x0`` (the stage's input: the HC streams as they arrived), recomputed on the
        host from this card's weight tables (:func:`hc_read_reference`) under the two readings of a norm's table -- ``.ref1w``: the normalised
        row times the table (1 + w), ``.ref2w``: times 1 + the table. Beside them the kernels' own ``L<n>.attn_in``. With the row of the
        attention block's output the kernels gave (``attn_out``), the MLP's input the same way (``L<n>.mlp_in.ref1w`` / ``.ref2w``: the combine
        with the read's injection, then the MLP's own read). Never raises."""
        try:
            sp, g = self.spec, self.spec.g
            l0 = int(self.layers[0])
            w = self.weights.get(l0) or {}
            if not all(k in w for k in ("hc_attn.norm", "hc_attn.down", "hc_attn.up")) or int(x0.numel()) != int(g["hc_dim"]):
                return []
            hc, lr, eps = int(g["hc_count"]), int(g["hc_lowrank"]), float(g["rms_eps"])
            tab = w["hc_attn.norm"].to("cpu").float()
            dn, up = w["hc_attn.down"].to("cpu"), w["hc_attn.up"].to("cpu")
            mlp = all(k in w for k in ("hc_mlp.norm", "hc_mlp.down", "hc_mlp.up")) and attn_out is not None and int(attn_out.numel()) == int(g["hidden"])
            if mlp:
                tab_m = w["hc_mlp.norm"].to("cpu").float()
                dn_m, up_m = w["hc_mlp.down"].to("cpu"), w["hc_mlp.up"].to("cpu")
            out = []
            for tag, one in (("ref1w", 0.0), ("ref2w", 1.0)):
                r, inj = hc_read_reference(x0, one + tab, dn, up, hc, lr, eps)
                out.append(f"L{l0}.attn_in.{tag}=" + ",".join(f"{v:.5g}" for v in fprint_values(r)))
                if mlp:
                    h2 = hc_combine_reference(x0, attn_out, inj, hc)
                    r2 = hc_read_reference(h2, one + tab_m, dn_m, up_m, hc, lr, eps)[0]
                    out.append(f"L{l0}.mlp_in.{tag}=" + ",".join(f"{v:.5g}" for v in fprint_values(r2)))
            return out
        except Exception as exc:  # noqa: BLE001 -- an instrument
            return [f"mixref_failed={type(exc).__name__}"]

    def _snap_take(self, ctx: Dict[str, Any], b: Block) -> None:
        """formhp-pf2b-marksnap-1125 (227): behind a block flagged ``F_SNAP`` (queued on the stage stream, behind the block's layers) the GDN
        state of its last real segment's request is COPIED -- the state at the mark the host named. It goes home at the pass end as one more
        STATE_OUT payload (:meth:`_state_out`), like the 3080 stage's (formhp_pf2b_stagesvc._RealStage._snap_take)."""
        if self.spec.state_out_link is None or not self.gdn_layers:
            return
        sr = _PG.snap_request(b)
        if sr is None:
            return
        sl = self.pages.slot_of(int(sr[0]))
        ctx.setdefault("snaps", []).append({l: (self.pools.conv[l][sl: sl + 1].clone(), self.pools.ssm[l][sl: sl + 1].clone()) for l in self.gdn_layers})

    def end_pass(self, ctx: Dict[str, Any]) -> PassTicket:
        with self.ops.stream_ctx():
            self._state_out(ctx["ords"], ctx.get("snaps"))
            ev = self.ops.event()
            ev.record()
        for m, ri in ctx["used"]:
            m.ring_ev[ri] = ev
        ctx["sample"]["layers"] = ctx["lev"]
        self.stats["gap_calls"] += ctx["gap"]
        ctx["sample"]["blk"] = ctx.get("blk")                       # (212) the per-block marks ride on the sample
        ctx["sample"]["fp"] = ctx.get("fp")                         # (265) the number probe's records of this pass
        return PassTicket(man=ctx["man"], t_queue=ctx["t0"], ev_end=ev, ev_sample=ctx["sample"], rows=ctx["rows"], gap_calls=ctx["gap"],
                          sends=ctx["sends"], late=self.stats["late_capture"])

    def queue_pass(self, man: Manifest) -> PassTicket:
        ctx = self.begin_pass(man)
        for b, outs in zip(man.blocks, man.out_rows):
            self.queue_block(ctx, b, outs)
        return self.end_pass(ctx)

    def finish_pass(self, tk: PassTicket) -> str:
        """After the pass event (the waiter thread slept on it): ONE read of the frame counters and the wait status; the effect line."""
        ops, sp = self.ops, self.spec
        wall_ms = (time.perf_counter() - tk.t_queue) * 1e3
        ws = ops.wait_status()
        in_bad = out_f = 0
        if self.in_stats is not None:
            st = self.in_stats.check() if hasattr(self.in_stats, "check") else 0
            in_bad = max(int(self.in_stats.c.get("final_bad", 0)), 1 if st else 0)
        if self.out_stats is not None:
            out_f = int(getattr(self.out_stats, "n_fences", 0) or self.out_stats.c.get("fences", 0))
        s = tk.ev_sample
        try:
            land_ms = s["a"].elapsed_time(s["b"])
            lay = [s["b"].elapsed_time(s["layers"][0])] + [s["layers"][j - 1].elapsed_time(s["layers"][j]) for j in range(1, len(self.layers))]
            send_ms = s["layers"][-1].elapsed_time(s["c"])
        except Exception:  # noqa: BLE001 -- a CPU form has no timing events
            land_ms, lay, send_ms = 0.0, [0.0] * len(self.layers), 0.0
        self.ms_per_layer.extend(lay)
        self.qsa_ms.extend(x for x, k in zip(lay, sp.kinds) if k == "qsa")
        self.stats["passes"] += 1
        self.stats["blocks"] += len(tk.man.blocks)
        self.stats["rows"] += tk.rows
        kinds = "+".join(f"{k}{sp.kinds.count(k)}" for k in ("gdn", "qsa") if k in sp.kinds)
        gaps = sorted({f"{nm}@{k[0]}" for k, lg in self.graphs.items() for nm, _ in lg.gaps})
        W = tk.man.blocks[0].rows
        line = (f"{LINE} rank={sp.rank} episode={sp.episode} pass={tk.man.seq} li={sp.li} layers=[{sp.layers[0]},{sp.layers[1]}) kinds={kinds} "
                f"width={W} blocks={len(tk.man.blocks)} rows={tk.rows} graph=1 captured={self.stats['captured']} replayed={self.stats['replayed']} "
                f"eager_layers={self.stats['eager_layers']} gap_calls={tk.gap_calls} gaps={','.join(gaps) or '-'} late_capture={tk.late} "
                f"pass_ms={wall_ms:.2f} land_ms={land_ms:.3f} ms_per_layer={'/'.join(f'{x:.2f}' for x in lay)} handoff_ms={send_ms:.3f} "
                f"framed_in={int(bool(sp.inbox and sp.inbox.layout.framed))} framed_out={int(bool(sp.out and sp.out.layout.framed))} "
                f"target={sp.out.peer if sp.out else '-'} sends={tk.sends} kv_out={self.stats['kv_out']} state_out={self.stats['state_out']} "
                f"state_in={self.stats['state_in']} aux_out={self.stats['aux_out']} ck={self.stats['ck']} ks={self.stats['ks_sent']} "
                f"ks_pending={self.stats['ks_pending']} idx_prep={self.factory.forms.get('idx.prep', '-') if hasattr(self.factory, 'forms') else '-'} "
                f"in_final_bad={in_bad} out_fences={out_f} wait_status={ws}")
        self.log(line)
        for fl in self.fprint_lines(s.get("fp")):    # (265) the number probe of this pass's probed blocks
            self.log(fl)
        try:   # (212) where a block's time goes on THIS card, over every block of the pass
            bl = block_clock_line(s.get("blk"), LINE, sp.rank, sp.episode, tk.man.seq,
                                  int(getattr(self.ops, "counts", {}).get("frame_local", 0)), getattr(self, "_out_img", None) is not None,
                                  relay=int(getattr(self.ops, "counts", {}).get("frame_relay", 0)),
                                  relay_in=int(getattr(self.ops, "counts", {}).get("take_relay", 0)))
            if bl:
                self.log(bl)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.log(f"{LINE} BLOCK-CLOCK rank={sp.rank} episode={sp.episode}: not read ({type(exc).__name__}: {str(exc)[:120]})")
        if ws != 0:
            self.log(f"{LINE} DEFECT rank={sp.rank} episode={sp.episode} pass={tk.man.seq} wait_status={ws} "
                     f"({'timeout' if ws == 1 else 'abort' if ws == 2 else 'status'}): no arrive / credit word and no payload byte was written "
                     "after it (gated kernels); the episode ends")
        tk.keep = None
        self.publish_mib("pass", rising_only=True)
        if ws != 0 or in_bad:
            raise StageRefused(f"pass {tk.man.seq}: a flag never came (wait status {ws}) or {in_bad} inbound tile(s) never matched -- the episode "
                               "ends here (its rows are not trusted)")
        return line

    def effect_line(self) -> str:
        xs = sorted(self.ms_per_layer)
        p50 = xs[len(xs) // 2] if xs else 0.0
        q = sum(ms for _r, ms in self.quiet_log)
        return (f"FEATURE-EFFECT name={FE_NAME} rank={self.spec.rank} episode={self.spec.episode} li={self.spec.li} passes={self.stats['passes']} "
                f"blocks={self.stats['blocks']} rows={self.stats['rows']} graphs={self.stats['captured']} replayed={self.stats['replayed']} "
                f"gap_calls={self.stats['gap_calls']} late_capture={self.stats['late_capture']} ms_per_layer_p50={p50:.2f} "
                f"capture_ms={self.stats['capture_ms']:.0f} quiet_windows={len(self.quiet_log)} quiet_ms={q:.0f} "
                f"target_ms_per_layer=gdn16.2/qsa53.8@4096(v100graph 08.11.) " + self.qsa_effect())

    def qsa_effect(self) -> str:
        """Design section 7: what the QSA layers of this episode did -- the form of the key compression, the groups it compressed, the ring tail it
        holds (``ks_pending`` = rows NOT on the wire), the QSA layers' own p50 ms and the Triton JIT of the pre-indexer's first call (a value > 0
        on a second run with the same cache is a finding)."""
        if not self.attn_layers:
            return "qsa_layers=0"
        xs = sorted(self.qsa_ms)
        p50 = xs[len(xs) // 2] if xs else 0.0
        form = getattr(self.factory, "forms", {}).get("idx.prep", "-")
        jit = getattr(self.factory, "jit_ms", None)
        first = getattr(self.factory, "first_call_ms", None)
        return (f"qsa_layers={len(self.attn_layers)} idx_prep={'wheel' if self.uses_pre else 'torch'} qsa_groups={self.stats['groups']} "
                f"ks_tail={self.stats['ks_tail']} ks_pending={self.stats['ks_pending']} qsa_ms_per_layer={p50:.2f} "
                f"jit_ms={'-' if jit is None else f'{jit:.0f}'} first_call_ms={'-' if first is None else f'{first:.0f}'} form={form!r}")

    def end_episode(self, hold: bool = False) -> None:
        self.log(self.effect_line())
        if hold and self.hold():
            return
        self.release()

    def release(self) -> None:
        """Episode end: the stage stream is drained (H4: nothing is freed while it may still use it -- bounded, M1 ends every wait on abort),
        then EVERYTHING of the episode goes -- graphs, buffers, pools, weights -- and the stage's two allocator pools are returned to the card
        IN A QUIET WINDOW of the peer's round edge (H3b: no reservation outside the prefill, and no empty_cache against the armed spin). What
        stays is the service's pinned stage window; the household is lowered to it (set_stage_mib)."""
        with self.in_quiet("END release"):
            self._win_bytes = int(getattr(self.inbox_win, "size", 0) or 0) if self.inbox_win is not None else 0
            try:
                self.ops.sync_stream()
            except Exception as exc:  # noqa: BLE001
                self.log(f"{LINE} release: stage stream sync failed ({type(exc).__name__}: {exc})")
                # v100a12fix-1109 (planner rule 3): a kernel of this episode may still run and read / write these buffers -- NOTHING of the episode is
                # freed or recycled: the buffers, graphs and both pools stay referenced by this object (the service keeps it, named, in the
                # household); the ops get fresh pools for the next episode. The memory is held until the process exits.
                self.kept = True
                res = max(0, int(self.ops.reserved()) - self._mem_base) if hasattr(self.ops, "reserved") else 0
                self.kept_mib = -(-res // (1 << 20))
                self._kept_refs = (getattr(self.ops, "pool_eager", None), getattr(self.ops, "pool_graph", None), list(getattr(self.ops, "graphs", []) or []))
                for nm in ("pool_eager", "pool_graph"):
                    if hasattr(self.ops, nm):
                        setattr(self.ops, nm, None)
                self.state = "kept"
                self.log(f"{LINE} KEPT stage rank={self.spec.rank} episode={self.spec.episode} kept_stage_mib={self.kept_mib}: the drain is not proven, "
                         "buffers / graphs / pools are NOT released and never reused (held until this process exits)")
                return
            self.graphs.clear()
            self.acts.clear()
            self.metas.clear()
            self.weights.clear()
            self.pools = None
            self._bulk_buf = None
            self._state_buf = None
            self.links.clear()
            if hasattr(self.factory, "_sb"):
                self.factory._sb.clear()
            self.inbox_win = self.out_region = self.in_credit = self.bulk_credit = self.bulk_win = None
            self.credit_blocks = {}
            if hasattr(self.ops, "drop_pools"):
                self.ops.drop_pools()
            self.state = "released"
        self.publish_mib("end")


#: V4 (review of the planner): the device test's rate file in the planner's input format (formhp_pf2b_stages.v100_graph_rates reads
#: ``results[{layer, width, graph_ms}]`` and ``prefix``): ``prefix`` = the prefix the measurement ran at (the planner converts the QSA time to the
#: prefix-free base with it), ``qsa_rate`` = "stage" (the stage's own per-layer time with ALL its parts) or "bench9" (the 9-part bench).
RATES_KIND = "PF2B-V100GRAPH"
RATE_LABELS = frozenset(_PG.EXTERNAL_CARDS)      # (478) the external cards of the world the launch describes (was the two names v100a / v100b)


def rates_json(label: str, results: Sequence[Mapping[str, Any]], prefix: int, *, qsa_rate: str = "stage", device: str = "", total_mib: int = 0,
               free_mib: int = 0, started_utc: str = "", elapsed_s: float = 0.0, notes: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The rate file of a measurement: the keys of the v100graph files (device / elapsed_s / errors / free_mib / label / notes / prefix / results /
    started_utc / total_mib) plus ``kind`` and ``qsa_rate``. Refuses by name what the planner could not read."""
    if label not in RATE_LABELS:
        raise StageRefused(f"label {label!r}: the planner reads only {sorted(RATE_LABELS)} (formhp_pf2b_stages.v100_graph_rates skips any other label WITHOUT a line)")
    if qsa_rate not in ("stage", "bench9"):
        raise StageRefused(f"qsa_rate {qsa_rate!r}: 'stage' or 'bench9'")
    if int(prefix) < 0:
        raise StageRefused(f"prefix {prefix}: the prefix of the measurement, >= 0")
    rows = []
    for r in results:
        if r.get("layer") not in ("gdn", "qsa") or int(r.get("width", 0)) <= 0 or not float(r.get("graph_ms", 0.0)) > 0.0:
            raise StageRefused(f"rate row {dict(r)}: layer gdn|qsa, width > 0, graph_ms > 0")
        rows.append(dict(r, width=int(r["width"]), graph_ms=float(r["graph_ms"])))
    if not {r["layer"] for r in rows} >= {"gdn", "qsa"}:
        raise StageRefused("a rate file carries both layer kinds (gdn and qsa)")
    return {"kind": RATES_KIND, "label": str(label), "prefix": int(prefix), "qsa_rate": qsa_rate, "results": rows, "device": device,
            "total_mib": int(total_mib), "free_mib": int(free_mib), "started_utc": started_utc, "elapsed_s": float(elapsed_s), "errors": {},
            "notes": dict(notes or {})}


# ---- device-test instruments (pure torch, CPU-testable; the device test calls them with the stage's own buffers) --------------------------------
def _rel_cos(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float]:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a - b).norm() / b.norm().clamp_min(1e-12)), float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-12))


def check_idx_against_reference(idxp: torch.Tensor, qi: torch.Tensor, ik_flat: torch.Tensor, pos: torch.Tensor, idx_loc: torch.Tensor, scratch_cell: int,
                                w_q_eff: torch.Tensor, w_k_eff: torch.Tensor, theta: float, g: Mapping[str, Any] = G) -> Dict[str, float]:
    """Device test (design section 9.2, C2): the indexer of ONE block against an fp32 reference computed from the stage's own ``idxp`` (the idx_proj output
    [W, 640] = q 4x128 | k 128). q: Gemma-norm (effective weight) + neox RoPE; keys: the fp32 group mean -> Gemma-norm -> RoPE at the group's first position
    (``compress_group_keys``, itself pinned to the host code by tolerance). Compares ``qi`` [W, 4, 128] and the keys the stage STORED (cells ``idx_loc``
    of the complete groups in ``ik_flat`` [cells, 128]). -> {groups, q_rel, q_cos, k_rel_max, k_cos_min}; the caller applies rel_l2 <= 2e-2, cos >= 0.999
    (a tolerance, never bit equality)."""
    nih, idd, R, rd, eps = g["idx_heads"], g["idx_dim"], g["idx_ratio"], g["rotary_dim"], g["rms_eps"]
    W = int(idxp.shape[0])
    inv = 1.0 / (float(theta) ** (torch.arange(0, rd, 2, dtype=torch.float32, device=idxp.device) / rd))
    q = idxp[:, : nih * idd].reshape(W, nih, idd).float()
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + eps) * w_q_eff.float()
    q_rel, q_cos = _rel_cos(qi[:W], _rope(q, pos, inv, rd))
    rows = compress_group_keys(idxp[:, nih * idd: nih * idd + idd], pos, w_k_eff, inv, rd, eps, R)
    sel = (idx_loc != scratch_cell).nonzero().flatten()
    k_rel_max, k_cos_min = 0.0, 1.0
    if sel.numel():
        got = ik_flat.index_select(0, idx_loc.index_select(0, sel)).float()
        want = rows.index_select(0, sel)
        k_rel_max = float(((got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)).max())
        k_cos_min = float(((got * want).sum(-1) / (got.norm(dim=-1) * want.norm(dim=-1)).clamp_min(1e-12)).min())
    return dict(groups=int(sel.numel()), q_rel=q_rel, q_cos=q_cos, k_rel_max=k_rel_max, k_cos_min=k_cos_min)


def ring_tail_rows(segs: Sequence[Seg], ratio: int = 4) -> List[int]:
    """Block rows of the open tail groups, in ``Meta.ks_tail`` order -- the positions come from the SHARED :func:`ks_tail_positions`, mapped to the segment's rows."""
    by_req = {s.req: s for s in segs}
    return [by_req[r].start + (p - by_req[r].pos0) for r, p in ks_tail_positions(segs, ratio)]


def check_ring_tail(ks_flat: torch.Tensor, ks_tail: torch.Tensor, n_ks: int, idxp: torch.Tensor, segs: Sequence[Seg], g: Mapping[str, Any] = G) -> Dict[str, Any]:
    """Device test (C4): the ring holds the RAW keys of the open tail rows at ``ks_tail`` (a copy: exact)."""
    nih, idd, R = g["idx_heads"], g["idx_dim"], g["idx_ratio"]
    rows = ring_tail_rows(segs, R)
    ok = len(rows) == int(n_ks)
    if ok and rows:
        ri = torch.as_tensor(rows, dtype=torch.long, device=idxp.device)
        ok = bool(torch.equal(ks_flat.index_select(0, ks_tail[: int(n_ks)].to(torch.long)), idxp.index_select(0, ri)[:, nih * idd: nih * idd + idd]))
    return dict(n_ks=int(n_ks), expected=len(rows), equal=ok)


def index_checksum(pools: "Pools", pages: "Pages") -> float:
    """Device test (C1): the sum of |x| over the REAL indexer pages (every page but the scratch one) of every QSA layer."""
    return float(sum(float(t[: pages.iscratch_page].float().abs().sum()) for t in pools.ik.values()))


def qsa_export(stage: "V100Stage", blk: Block) -> Dict[str, Any]:
    """Device test (C3): CPU copies of the LAST QSA layer's block data after its pass -- the same input and the V100's output, for a
    script to lay against the 5090 (the QSA layer must be the segment's last layer: the activation buffers are shared across layers)."""
    if not stage.attn_layers or stage.layers[-1] != stage.attn_layers[-1]:
        raise StageRefused("qsa_export: the QSA layer must be the last layer of the segment (the activation buffers are overwritten by a later layer)")
    W, n, l = blk.rows, len(blk.segs), stage.attn_layers[-1]
    a, m, g = stage.acts[W], stage.metas[(W, n)], stage.spec.g
    cpu = lambda t: t.detach().to("cpu").clone()   # noqa: E731
    keep = (m.v["idx_loc"][:W] != stage.pages.iscratch_cell).nonzero().flatten()
    cells = m.v["idx_loc"][:W].index_select(0, keep)
    return dict(block=blk.pack().hex(), layer=l, width=W, nreq=n, rope_theta=stage.spec.rope_theta, eps=g["rms_eps"],
                form=getattr(stage.factory, "forms", {}).get("idx.prep", "-"), pos=cpu(m.v["pos"][:W]), blk_in=cpu(a.blk_in[:W]), idxp=cpu(a.idxp[:W]),
                qi=cpu(a.qi[:W]), ik_cells=cpu(cells), ik_keys=cpu(stage.pools.ik[l].view(-1, g["idx_dim"]).index_select(0, cells)),
                ks_tail=cpu(stage.pools.ks[l].view(-1, g["idx_dim"]).index_select(0, m.v["ks_tail"][: m.n_ks])) if l in stage.pools.ks else None,
                gated=cpu(a.gated[:W]), blk_out=cpu(a.blk_out[:W]),
                w_idx_q_eff=cpu(stage.weights[l]["qsa.idx_q_norm"]) if "qsa.idx_q_norm" in stage.weights.get(l, {}) else None,
                w_idx_k_eff=cpu(stage.weights[l]["qsa.idx_k_norm"]) if "qsa.idx_k_norm" in stage.weights.get(l, {}) else None)


def lane_size() -> int:
    """One bulk lane: [arrive x 2 | consumed x 2 (64 B) | 2 framed BULK_CHUNK slots]."""
    return 64 + 2 * _al(framed_bytes(BULK_CHUNK), 64)


# =====================================================================================================================================
# S5a step 4: the STAGE BUILDER of the 1Cat card profile (formhp_card_profile.SM70.stage_builder() -> build_stage; the shared frame is
# formhp_pf2b_stagesvc.WorkerStageService, which calls ``build(order, svc) -> StageBuild`` at ARM exactly as for a 3080)
# =====================================================================================================================================
#: the handshake field of the OWNER SERVICE capability (the same field on every card; the planner's generic mechanism: only seats that report it are
#: owners / senders of an episode). 1 = this process runs the stage service AND has an expert tier to answer foreign stage senders with.
OWNER_FIELD = "pf2b_owner"

#: what a stage SEGMENT on this card profile refuses with today (named, never silent)
NO_STAGE_COMPUTE = ("stage compute of the 1Cat profile: no capture in a running server (graphs are recorded at boot only, between "
                    "episodes the pool goes to system RAM at the same VA and comes back, torch_memory_saver pattern; on 580 / sm70 that needs VMM) -- "
                    "refused by name, the host runs the episode without this card's stage; the OWNER service of this card (experts for the other stage "
                    "senders) is wired")
#: the boot capture + offload stands (BootStage), but the RUNNER that drives a rewired BootStage over the shared StageWire (hand-off / byte links from
#: ``BootWindows.view`` instead of the old HostRegion windows, the RoutedSlot bound to the episode's StageMoeSender) is not built: until it is, the card's
#: stage stays refused by name and ``stage_compute`` stays 0 (the planner must not plan a stage that every ARM would refuse)
RUNNER_WIRED = True        # step B (decision 11.11., Vorgabe AN): build_stage rewires the boot-captured stage over the shared wire; the flag stays readable for the A/B line
RUNNER_NOT_WIRED = "the boot capture stands, but the stage runner over the shared wire (OneCatRunner on StageWire / BootWindows.view) is not wired"

# ---- BOOT CAPTURE + OFFLOAD (the graphs are recorded ONCE at the start of the service;
# between episodes the pool is offloaded to system RAM at the SAME virtual addresses and comes back to the episode: the torch_memory_saver pattern of the seat graphs
# (formhp_seats.BigPool: tag, pause / resume through the shared TorchMemorySaverAdapter). On 580 / sm70 it needs VMM (device attribute 102); without it the stage
# is refused BY NAME ("no vmm offload"), never replaced by a capture at run time. A capability, not a switch.)
BOOT_TAG = "pf2b_stage_graphs"
VMM_ATTR = 102          # CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED (VMM: cuMemCreate / cuMemMap)
NO_VMM = "no vmm offload"

_BOOT: Dict[str, Any] = {"boot": None, "why": "boot capture has not run", "spec": None}


def set_boot_spec(spec: Any) -> None:
    """The stage this seat records at boot: a StageSpec (or its dict) of the planner's FIXED layer split of this card (layer range and kinds, the widths
    and request counts to capture, the episode's largest extent). ``None`` removes it. Called by whoever knows the split, before ``install_seat``."""
    _BOOT["spec"] = spec


def boot_spec_from_offer(offer: Any) -> Tuple[Optional[Any], str]:
    """(spec_dict, "") when the handshake offer carries the host's fixed layer split under ``boot_spec`` (a non-empty Mapping with at least the keys
    "layers" and "kinds"); else (None, the named reason). Never raises: an unreadable offer is NAMED, the capture stays a named refusal."""
    try:
        if not isinstance(offer, Mapping):
            return None, "the host offer carries no boot_spec (the planner's fixed layer split is not sent yet)"
        spec = offer.get("boot_spec")
        if not isinstance(spec, Mapping) or not spec:
            return None, "the host offer carries no boot_spec (the planner's fixed layer split is not sent yet)"
        if "layers" not in spec or "kinds" not in spec:
            return None, "boot_spec lacks layers/kinds"
        return spec, ""
    except Exception as exc:  # noqa: BLE001 -- unreadable is named, never a raise into the handshake
        return None, f"the boot_spec of the offer is unreadable ({type(exc).__name__}: {str(exc)[:80]})"


def vmm_capability(device: Any = None) -> Tuple[bool, str]:
    """(ok, why): the device supports virtual memory management (attribute 102) -- the precondition of an offload at stable addresses."""
    try:
        dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        cu = ctypes.CDLL("libcuda.so.1")
        val = ctypes.c_int(0)
        rc = cu.cuDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(VMM_ATTR), ctypes.c_int(int(dev.index or 0)))
        if rc != 0:
            return False, f"cuDeviceGetAttribute({VMM_ATTR}) rc={rc}"
        return (True, "") if int(val.value) == 1 else (False, f"device attribute {VMM_ATTR} = {int(val.value)}")
    except Exception as exc:  # noqa: BLE001 -- unreadable = not capable, named
        return False, f"{type(exc).__name__}: {str(exc)[:80]}"


def _load_adapter_module() -> Any:
    """THE adapter module of the seat graphs (``flliper.srt.utils.torch_memory_saver_adapter``). In the lean hull of a V100 rank the package ``flliper.srt.utils``
    cannot be imported (its ``__init__`` pulls orjson & co.), so the SAME file is loaded by path under a name of its own -- one code, no copy."""
    try:
        from flliper.srt.utils import torch_memory_saver_adapter as m

        return m
    except ImportError:
        import importlib.util

        name = "flliper_tms_adapter_lean"
        if name in sys.modules:
            return sys.modules[name]
        path = os.path.join(SRT, "utils", "torch_memory_saver_adapter.py")
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m


@contextlib.contextmanager
def _scratch_hook(adapter: Any):
    """(324) while the boot capture's saver region is open: :func:`scratch_alloc` may flip the saver's CPU-backup flag (the adapter's
    ``backup_off``); an adapter without it (a test's stand-in, an older saver) leaves the hook empty -- the allocations of before."""
    fn = getattr(adapter, "backup_off", None)
    prev = _SCRATCH.get("ctx")
    _SCRATCH["ctx"] = fn if callable(fn) else None
    try:
        yield
    finally:
        _SCRATCH["ctx"] = prev


def offload_adapter() -> Tuple[Optional[Any], str]:
    """(adapter, why): THE adapter the seat graphs use (``TorchMemorySaverAdapter``), real only when torch_memory_saver is importable AND its preload hook is on
    LD_PRELOAD of this process (the hook is what makes an allocation of a region pausable)."""
    try:
        if "torch_memory_saver" not in os.environ.get("LD_PRELOAD", ""):
            return None, "the torch_memory_saver preload hook is not on LD_PRELOAD of this process"
        m = _load_adapter_module()
        ad = m.TorchMemorySaverAdapter.create(True)
        return (ad, "") if getattr(ad, "enabled", False) else (None, "torch_memory_saver is not enabled in this process")
    except Exception as exc:  # noqa: BLE001
        return None, f"torch_memory_saver unavailable ({type(exc).__name__}: {str(exc)[:80]})"


class StagePool:
    """The stage's pool as the seat graphs' big pool is: ``mapped`` (born at the boot capture) -> ``paused`` (content in system RAM, pages given back) -> ``resumed``
    (verified), through the adapter's ``pause(tag)`` / ``resume(tag)``. The state machine of formhp_seats.BigPool, for a tag of its own."""

    def __init__(self, adapter: Any, tag: str = BOOT_TAG):
        self.adapter, self.tag = adapter, tag
        self.state = "mapped"
        self.bytes = 0
        self.pauses = self.resumes = 0

    def pause(self) -> int:
        if self.state == "paused":
            return 0
        try:
            self.bytes = int(self.adapter.tag_bytes(self.tag) or self.bytes)
        except Exception:  # noqa: BLE001 -- the size is an instrument
            pass
        self.adapter.pause(self.tag)
        self.state = "paused"
        self.pauses += 1
        return self.bytes

    def resume(self) -> int:
        if self.state != "paused":
            return 0
        self.adapter.resume(self.tag)         # verifies the map; a failure raises
        self.state = "resumed"
        self.resumes += 1
        return self.bytes


class RoutedSlot:
    """The owner channel's exchange of the graph's eager gap (``moe.routed``): bound per episode by the runner to the episode's StageMoeSender; unbound (boot
    capture, between episodes) it writes zeros -- the placeholder is never run in an episode (``bound`` says so)."""

    def __init__(self) -> None:
        self.fn: Optional[Callable[..., None]] = None

    @property
    def bound(self) -> bool:
        return self.fn is not None

    def bind(self, fn: Optional[Callable[..., None]]) -> None:
        self.fn = fn

    def __call__(self, layer: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        if self.fn is None:
            out.zero_()
        else:
            self.fn(layer, x, ids, w, out)


def _tensor_ptrs(obj: Any, path: str, out: Dict[str, int], depth: int = 0) -> None:
    """{path: data_ptr} of every CUDA tensor reachable from ``obj`` (attributes of Acts / Meta / Pools-like objects, dicts, lists, tuples; depth-limited). What a captured graph
    baked is an ADDRESS: this is the list of addresses to keep."""
    if depth > 4:
        return
    if isinstance(obj, torch.Tensor):
        if obj.numel():
            out[path] = int(obj.data_ptr())              # CPU too: pinned host buffers (the metadata) are baked into the graphs just the same
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _tensor_ptrs(v, f"{path}[{k}]", out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _tensor_ptrs(v, f"{path}[{i}]", out, depth + 1)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (type, types.ModuleType)) and type(obj).__module__.startswith(__name__.rpartition(".")[0] or __name__):
        for k, v in vars(obj).items():
            if not k.startswith("__"):
                _tensor_ptrs(v, f"{path}.{k}", out, depth + 1)


def stage_va_map(stage: "V100Stage") -> Dict[str, int]:
    """The addresses the stage's captured graphs read and write: activations, metadata, pools (state / KV / index), the weights views, the bulk buffer, the frame scratch."""
    out: Dict[str, int] = {}
    for name in ("acts", "metas", "pools", "weights", "_bulk_buf", "_fence", "_zero_arg"):
        _tensor_ptrs(getattr(stage, name, None), name, out)
    return out


class BootStage:
    """The stage recorded at boot, parked WARM between episodes. ``acquire(sp)`` (the Hauptverteiler / the ARM): pool back at its addresses, ``rewire`` onto the
    episode (a spec the captured graphs / pools do not fit is a NAMED refusal, the pool is parked again); ``give_back()``: hold + offload."""

    def __init__(self, stage: "V100Stage", pool: StagePool, routed: RoutedSlot, graph_need_mib: int):
        self.stage, self.pool, self.routed = stage, pool, routed
        self.graph_need_mib = int(graph_need_mib)
        self.episodes = 0
        #: the addresses the boot capture baked (Dense-copy target buffers included: the weights are views of the bulk buffer). Every episode must find the SAME addresses -- the
        #: reservation is fixed, only the physical memory is mapped / offloaded (torch_memory_saver); a re-recording is forbidden, so a moved address is a named refusal
        self.va0: Dict[str, int] = stage_va_map(stage)
        #: what the BOOT itself owns: the addresses of the receive buffers that already stood at boot (_state_buf / _in_buf, None when the boot had none) and
        #: the shape keys the capture made in acts / metas. Everything an episode adds on top of these lies OUTSIDE the BOOT_TAG pool, so pause() does not
        #: offload it -- give_back frees exactly that (review R7 11.11.), while the boot's own buffers and everything check_unmoved verifies stay untouched
        _sb, _ib, _oi = getattr(stage, "_state_buf", None), getattr(stage, "_in_buf", None), getattr(stage, "_out_img", None)
        self.boot_refs = {"_state_buf": None if _sb is None else int(_sb.data_ptr()),
                          "_in_buf": None if _ib is None else int(_ib.data_ptr()),
                          "_out_img": None if _oi is None else int(_oi.data_ptr()),        # (209)
                          "acts": set(stage.acts), "metas": set(stage.metas)}

    def check_unmoved(self) -> None:
        """Pattern of formhp_peer_graph.check_unmoved: the stage's tensors must sit where the boot capture left them. -> StageRefused naming the first moved tensor."""
        now = stage_va_map(self.stage)
        for k, v in self.va0.items():
            if now.get(k) != v:
                raise StageRefused(f"boot-captured stage: {k} moved from {v:#x} to {now.get(k) if now.get(k) is None else format(now[k], '#x')} after the capture "
                                   "(the graphs read the old address; a re-recording at run time is forbidden) -- the stage is refused for this episode")


    def vram_check(self, sp: "StageSpec", window_bytes: int = 0, free_fn: Optional[Callable[[], int]] = None) -> int:
        """The ARM's VRAM floor of a boot-captured stage (pf2bv100lazy-1110 F4/F5 + part 4b review B4, in the Ein-Code stage): the pool's pages that come back
        at ``resume`` (``pool.bytes`` while it is paused) + the not-yet-allocated share of the rewire (``rewire_pending_bytes``) + the episode's NEW stage
        window (``window_bytes``, 0 when a held one is taken again) must leave the card its near-OOM floor (:data:`NEAR_OOM_FLOOR_MIB`) against a FRESH free
        reading. -> the need in bytes; :class:`VramRefused` (reason=vram need free floor) BEFORE the pool is resumed or anything is pinned / allocated."""
        pool_b = int(self.pool.bytes) if self.pool.state == "paused" else 0
        pend = int(self.stage.rewire_pending_bytes(sp))
        need = pool_b + pend + int(window_bytes)
        if free_fn is None:
            if getattr(self.stage.dev, "type", str(self.stage.dev)) != "cuda":
                return need                      # a CPU stage (the tests) has no card to read; the floor is the card's
            free = int(torch.cuda.mem_get_info(self.stage.dev)[0])
        else:
            free = int(free_fn())
        if free - need < (NEAR_OOM_FLOOR_MIB << 20):
            raise VramRefused(need, free, what=f"boot stage pool {pool_b >> 20} MiB + rewire allocations {pend >> 20} MiB + window {int(window_bytes) >> 20} MiB",
                              stage_b=pool_b + pend)
        return need

    def acquire(self, sp: "StageSpec", lane_index: int = 0, *, regions: Optional[Callable[[Dict[str, Any]], Any]] = None,
                windows: Optional[Callable[[int], Any]] = None, window_bytes: int = 0, free_fn: Optional[Callable[[], int]] = None) -> "V100Stage":
        """``regions`` / ``windows``: this episode's views of the remote regions / the stage's own window (the boot capture had throw-away ones).
        ``window_bytes`` / ``free_fn``: the ARM floor's inputs (:meth:`vram_check`); the floor runs BEFORE the pool is resumed."""
        why = self.stage.fit_reason(sp)
        if why is not None:
            raise StageRefused(f"warm rewire refused: {why}")
        self.vram_check(sp, window_bytes, free_fn)
        self.pool.resume()
        try:
            self._ops_new_episode(sp)
            if regions is not None:
                self.stage.regions = regions
            if windows is not None:
                self.stage.windows = windows
            self.check_unmoved()                  # the pool is back: its tensors must be where the graphs expect them
            self.stage.rewire(sp, lane_index)
        except BaseException:
            self.pool.pause()
            raise
        self.episodes += 1
        return self.stage

    def _ops_new_episode(self, sp: Any = None) -> None:
        """formhp-pf2b-v100stage-1125 (198): a new episode on the SAME ops starts with the gate words at 0 -- ``CudaOps.reset`` ("H1: status and
        abort word back to 0") had NO caller left after the port to the boot-captured stage. The status word gates every kernel of the stage
        (wait, write, copy, frame receive: "nothing lands after a timeout / abort"), so ONE wait that gave up made every later episode on that
        card fail. Z1C96 (d47b3ae6ba): episode 1 was ended at the READY (the first stage pass never came -- v100b is the stage the
        5090 feeds, its armed arrival wait ran into its cap); episode 2 "BULK landing FAILED rank=4 episode=2 after 31829 ms: ... 313084
        tile(s) never matched / wait status 1 (handoffs 10, tiles 0)", episode 3 the same after 1967 ms -- while v100a, whose status was 0,
        "BULK LANDED ... 28 chunk(s) in 43 ms" both times. The abort word first: a wait of the episode before that still spins ends at once,
        so the stream's sync inside ``reset`` does not wait for its cap. An ops without these calls (the CPU form of the tests): nothing."""
        ops = getattr(self.stage, "ops", None)
        rst = getattr(ops, "reset", None)
        if not callable(rst):
            return
        was = None
        try:
            ab = getattr(ops, "request_abort", None)
            if callable(ab):
                ab()
            sync = getattr(ops, "sync_stream", None)
            if callable(sync):
                sync()
            ws = getattr(ops, "wait_status", None)
            was = int(ws()) if callable(ws) else None
        except Exception:  # noqa: BLE001 -- the reset below is what counts
            was = None
        rst()
        if was:
            logger.info("%s OPS RESET rank=%s episode=%s: the stage's gate word stood at %d (%s) from the episode before -- back to 0 (every "
                        "kernel of the stage is gated by it; formhp-pf2b-v100stage-1125 (198))", LINE, getattr(sp, "rank", "?"),
                        getattr(sp, "episode", "?"), was, "timeout" if was == 1 else "abort" if was == 2 else "status")

    def give_back(self) -> bool:
        """(160) The pool goes back WHATEVER the steps before it do: Z1C68, an ARM refused behind ``acquire`` (the pool resumed) --
        "MIB rank=3 episode=2 phase=rewire", "phase=hold", and the card's free VRAM stayed 1386 MiB lower ("VRAMHAUS card=3 ... live_frei=2979"
        before, "live_frei=1593" after; the pool is 1382 MiB): every later episode of the boot "booking refused: card 3: ... min 1588 MiB does not
        fit (covers 457)". A step that raises here no longer keeps the pause from running; it is named."""
        ok = False
        try:
            ok = self.stage.hold()
            if ok:                   # only a PROVEN drain may free: without it the episode's buffers could still be in flight (kept path as before)
                self._free_episode_buffers()
        except Exception as exc:  # noqa: BLE001 -- named; the pause below runs all the same
            log(f"{LINE} GIVE-BACK step failed ({type(exc).__name__}: {str(exc)[:200]}) -- the pool is paused all the same")
        finally:
            self.routed.bind(None)
            state0 = getattr(self.pool, "state", "?")
            self.pool.pause()
            _ec = BootStage.EMPTY_CACHE_STATS
            log(f"{LINE} GIVE-BACK pool {state0} -> {getattr(self.pool, 'state', '?')} ({int(getattr(self.pool, 'bytes', 0)) >> 20} MiB, "
                f"pauses={getattr(self.pool, 'pauses', '?')}, hold={'ok' if ok else 'NOT PROVEN'}; empty_cache refused {int(_ec['refused'])} of "
                f"{int(_ec['calls'])}, {_ec['left_mib']:.0f} MiB cached behind the last)")
        return ok

    def _free_episode_buffers(self) -> None:
        """Review R7 (11.11.): ``hold`` keeps graphs / pools / weights / activations / metadata -- all of it BOOT_TAG's, ``pause`` parks it in RAM. What a
        episode added AFTER the capture sits outside the tag and would stay on the card between episodes: the STATE_IN / KV_IN receive buffer and the
        framed hand-off buffer when they are not the boot's own tensors (another address, or none at boot), and the acts / metas entries of shapes the
        boot did not cover. Free those, hand the pages back on a cuda card, touch nothing the boot baked."""
        st = self.stage
        refs = self.boot_refs
        for name in ("_state_buf", "_in_buf", "_out_img"):
            buf = getattr(st, name, None)
            ref = refs.get(name)
            if buf is not None and (ref is None or int(buf.data_ptr()) != ref):
                setattr(st, name, None)
        for key in [k for k in st.acts if k not in refs["acts"]]:
            del st.acts[key]
        for key in [k for k in st.metas if k not in refs["metas"]]:
            del st.metas[key]
        if getattr(st.dev, "type", str(st.dev)) == "cuda" and torch.cuda.is_available():
            self._empty_cache_measured()     # the freed episode pages go back to the card (a CPU stage has no card)

    #: formhp-pf2b-v100giveback-1126 (275): what the give-back's ``empty_cache`` did, per process -- calls, refusals, MiB it handed back
    EMPTY_CACHE_STATS: Dict[str, float] = {"calls": 0, "refused": 0, "freed_mib": 0.0, "left_mib": 0.0}

    def _empty_cache_measured(self) -> None:
        """(275) The give-back's ``torch.cuda.empty_cache()``, MEASURED and with its refusal named apart from the hold's.

        Every episode of every boot of 26.11. (both V100, 477 episodes) logged "GIVE-BACK step failed (AcceleratorError: CUDA
        error: invalid argument ... cudaErrorInvalidValue ...) -- the pool is paused all the same": ``release_block`` hands a cached block
        back with ``cudaFree`` and the driver refuses it. The allocator stops at the FIRST such block, so whether the episode's own pages went
        back before it was never known -- and the same line would have hidden a ``hold`` that failed. Read from the code, NOT measured: the
        refused block lies in a torch_memory_saver region that is paused at that moment (the V100's residents yield for the episode, (246)).
        Here: reserved bytes before / after (what DID go back), the refusal counted, named once per process and then every 32nd time, never
        raised -- the hold above it keeps its own exception. The cause is open; this is the instrument for it."""
        st = self.stage
        S = BootStage.EMPTY_CACHE_STATS
        S["calls"] += 1
        try:
            r0 = int(torch.cuda.memory_reserved(st.dev))
        except Exception:  # noqa: BLE001 -- an instrument
            r0 = -1
        why = ""
        try:
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 -- named below; the pool's pause runs all the same
            why = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120] if str(exc) else ''}"
        try:
            r1 = int(torch.cuda.memory_reserved(st.dev))
            a1 = int(torch.cuda.memory_allocated(st.dev))
        except Exception:  # noqa: BLE001
            r1, a1 = -1, -1
        freed = max(0, r0 - r1) / float(1 << 20) if r0 >= 0 and r1 >= 0 else 0.0
        left = max(0, r1 - a1) / float(1 << 20) if r1 >= 0 and a1 >= 0 else 0.0
        S["freed_mib"] += freed
        S["left_mib"] = left
        if why:
            S["refused"] += 1
            n = int(S["refused"])
            if n == 1 or n % 32 == 0:
                log(f"{LINE} GIVE-BACK empty_cache REFUSED rank={getattr(getattr(st, 'spec', None), 'rank', '?')} ({why}) -- #{n} of {int(S['calls'])} "
                    f"call(s) of this process: it handed {freed:.0f} MiB back before the block the driver refused, {left:.0f} MiB stay cached on the "
                    f"card (reserved {r1 >> 20 if r1 >= 0 else -1} MiB, allocated {a1 >> 20 if a1 >= 0 else -1} MiB); named at the first and every "
                    "32nd time, counted always (formhp-pf2b-v100giveback-1126)")


def _pin_failed_stage_pools(ops: Any, st: Any, sp: Any, exc: BaseException, logf: Callable[[str], None]) -> Tuple[int, int]:
    """LA14c, called in the except block of :func:`boot_capture` BEFORE the stage is dropped and released. -> (pools pinned, their MiB). Never raises.

    1. The FIRST exception of a failed capture is logged with its traceback, rank, episode and the stage's booked MiB (boot LA14b: the 'BOOT-CAPTURE refused' line comes after the release, the
       release killed the process, and the exception that started it was nowhere in the log).
    2. The stage's two pools (``CudaOps.pool_eager`` / ``pool_graph``, ``torch.cuda.MemPool``) hold segments cudaMalloc'd inside torch_memory_saver's BOOT_TAG region -- the saver's pausable VMM
       allocations. Handing them back through the caching allocator fails (``cudaFree`` 'invalid argument'), and ``~MemPool`` is noexcept: the process aborts
       (managers/pdflip_memory_saver.py ``_transient_pool``: "fnFL2x6 aborted in MemPool::~MemPool -> release_block", "the same message v56 died on"; LA14b TP3 / TP4 did the same after pf5f's release made
       the refusal drop the stage). The pool objects get a reference that is never dropped (formhp_pool_exit.pin, LEAK ON PURPOSE, like pdflip_memory_saver._KEPT_TRANSIENT_POOLS): no destructor runs, the
       stage's tensors are still released (their blocks go back into the pools' free lists), the pools' SEGMENTS stay reserved on the card until the process ends -- the line names that cost."""
    pinned = 0
    mib = 0
    try:
        pools = [p for p in (getattr(ops, "pool_eager", None), getattr(ops, "pool_graph", None)) if p is not None]
        try:
            mib = -(-int(sum(int(b) for b in ops.pool_bytes())) // (1 << 20)) if (pools and hasattr(ops, "pool_bytes")) else 0
        except Exception:  # noqa: BLE001 -- the size is an instrument
            mib = 0
        if pools:
            try:
                from flliper.srt import formhp_pool_exit as _pe

                pin = _pe.pin
            except Exception:  # noqa: BLE001 -- the lean hull cannot import the package: the same Py_IncRef by hand
                import ctypes

                def pin(obj: Any) -> None:
                    ctypes.pythonapi.Py_IncRef(ctypes.py_object(obj))
                    _FAILED_POOLS_KEPT.append(obj)

            for p in pools:
                pin(p)
                pinned += 1
        import traceback

        tb = " | ".join(" ".join(ln.split()) for ln in "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).splitlines())[-2400:]
        rank, episode = [(sp.get(k) if isinstance(sp, Mapping) else getattr(sp, k, None)) for k in ("rank", "episode")]   # the spec is a dict until StageSpec.from_dict ran
        stage_mib = getattr(st, "mib", None)
        logf(f"{LINE} BOOT-CAPTURE FAILED rank={rank} episode={episode} stage_mib={stage_mib} exc={type(exc).__name__}: {str(exc)[:480]} pools_pinned={pinned} pool_mib={mib} "
             f"(the stage's pools are kept on purpose -- a destructor of a pool whose segments came from the memory saver's region aborts the process; their {mib} MiB stay reserved until the process ends; "
             f"the stage's tensors are released) traceback={tb}")
    except Exception as e2:  # noqa: BLE001 -- an instrument of the refusal: the refusal below still answers
        try:
            logf(f"{LINE} BOOT-CAPTURE FAILED line not written: {type(e2).__name__}: {str(e2)[:120]} (pools pinned so far {pinned})")
        except Exception:  # noqa: BLE001
            pass
    return pinned, mib


#: LA14c: pool objects kept by hand when formhp_pool_exit cannot be imported (the Py_IncRef is the real keep; the list only lets a test see them)
_FAILED_POOLS_KEPT: List[Any] = []


def _release_failed_capture(logf: Callable[[str], None]) -> None:
    """pf5f-1113: after a refused boot capture -- collect the cycles the half-built stage lives in and hand torch's cached blocks back to the driver. Never raises."""
    import gc

    try:
        gc.collect()
        if torch.cuda.is_available():
            before = (torch.cuda.memory_reserved(), torch.cuda.memory_allocated())
            torch.cuda.empty_cache()
            logf(f"{LINE} BOOT-CAPTURE released what the refused capture held: torch reserved {before[0] >> 20} -> {torch.cuda.memory_reserved() >> 20} MiB, allocated {before[1] >> 20} -> {torch.cuda.memory_allocated() >> 20} MiB")
    except Exception as exc:  # noqa: BLE001 -- the refusal below is the answer; a failed release is named, not raised
        logf(f"{LINE} BOOT-CAPTURE release after the refusal failed: {type(exc).__name__}: {str(exc)[:120]}")


def boot_throwaway_regions(sp: "StageSpec", lanes: int = 2) -> Callable[[Any], Any]:
    """pf5c-1113: the boot capture's throw-away views of the remote regions (an episode's ARM hands the real ones to ``acquire``). Boot evidence (PX2B5 4266353684, D log, rank 4 and 3):
    ``BOOT-CAPTURE refused: StageRefused: bulk part of 1 B holds no lane 0 (34637888 B per lane)`` -- the default view was ONE zero element for every ref, and since S4 the bulk lane is the card's OWN bulk part
    (``spec.bulk_window``, ``open_windows`` refuses a part with no room for its lane), so both V100 seats refused their stage at the first contact with the device. The bulk window's view holds ``lanes``
    lanes now (one segment of this card = lane 0; a spare keeps a second segment of the same card from refusing); every other ref stays the one-element throw-away it was."""
    bw = getattr(sp, "bulk_window", None)

    def view(ref: Any) -> Any:
        if bw is not None and ref == bw:
            n = int(lane_size()) * max(1, int(lanes))
            return types.SimpleNamespace(t=torch.zeros(n, dtype=torch.uint8), size=n)
        return types.SimpleNamespace(t=torch.zeros(1))

    return view


def member_aux_ids(svc: Any) -> Optional[List[int]]:
    """(157) The DFLASH capture ids as THIS rank's model declares them (the same checkpoint as the host's: ``_dflash_completed_layer_ids``, read
    like the 3080 stage does -- formhp_pf2b_exec._aux_ids -- else what formhp_pf2b_boot.register_model noted for the offer). None = not known on
    this rank: the plan then names no aux route and a segment of an aux episode refuses by name, as before."""
    try:
        from flliper.srt import formhp_pf2b_exec as EX

        mr = getattr(svc, "model_runner", None)
        if mr is not None:
            inner = getattr(getattr(mr, "model", None), "model", None)
            if getattr(inner, "_dflash_completed_layer_ids", None) is not None:
                return [int(i) for i in EX._aux_ids(mr)]
    except Exception:  # noqa: BLE001 -- the offer's note below
        pass
    try:
        from flliper.srt import formhp_pf2b_boot as BT

        ids = BT._HOST.get("aux_ids")
        return sorted(int(i) for i in ids) if ids is not None else None
    except Exception:  # noqa: BLE001
        return None


PAD_SHAPE_ENV = "FLLIPER_FORMHP_PF2B_V100_PAD_SHAPE"


def shape_requests(max_reqs: int) -> int:
    """formhp-pf2b-v100padshape-1201 (447): the largest request count a spec lists graph shapes for. In the layer-bound form a block's narrow end is
    PADDED with one scratch segment behind its real rows (formhp_pf2b_passes._pad_block), so a block of R requests has R + 1 segments -- the shape
    list goes one further than the request slots. The POOLS (K/V and indexer pages, the request slots) stay sized for ``max_reqs``.

    Z1E75 (bcb365f770) 01.12., the first boot whose V100 pools were sized for ONE request (of the full 1 056 768 tokens): both V100
    "STAGE PASS FAILED ... StageRefused: graph capture for width 2048 nreq 2 at run time is FORBIDDEN" in pass 0 of a single request's episode.
    Until then the boot always sized 2-4 request slots, and the padded block rode on their shapes. ``FLLIPER_FORMHP_PF2B_V100_PAD_SHAPE=0`` = the
    shapes 1..max_reqs, as before."""
    r = max(1, int(max_reqs))
    if str(os.environ.get(PAD_SHAPE_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return r
    return r + 1 if lb_blocks_padded() else r


def lb_blocks_padded() -> bool:
    """(160) The layer-bound form is on: every block a stage card gets has the episode's width (a narrow tail is padded by the host's pass)."""
    try:
        from flliper.srt import formhp_pf2b_lbpool as _LBP

        return bool(_LBP.on())
    except Exception:  # noqa: BLE001 -- no such module: the old form, its tail shape stays
        return False


def hand_window_bytes(bw: Any, rank: int) -> int:
    """formhp-pf2b-v100stage-1124 (155): this rank's size of the boot windows' hand region -- ``specs["hand"].sizes`` is a TUPLE indexed by the
    rank (formhp_pf2b_boot ``spec``: ``sz = tuple(...)``, read as ``sizes[int(rank)]`` everywhere else); the stage's ARM read it with ``.get``.
    Z1C64 (8324672e3e), the first ARM a V100 stage ever reached in this form, both V100: "PF2B-STAGE card=v100a episode=2 ARM
    refused: ... ARM step stage compute: AttributeError: 'tuple' object has no attribute 'get'", the episode ran today's path. A mapping (a
    test's stand-in) is read as one; no specs / no such rank = 0 (the stage's own open_windows sizes what it needs)."""
    specs = getattr(bw, "specs", None)
    if not specs:
        return 0
    try:
        sizes = specs["hand"].sizes
    except Exception:  # noqa: BLE001 -- no hand region in these specs
        return 0
    r = int(rank)
    if isinstance(sizes, Mapping):
        return int(sizes.get(r, 0) or 0)
    return int(sizes[r]) if 0 <= r < len(sizes) else 0


def boot_throwaway_window(ops: Any, dev: Any) -> Callable[[int], Any]:
    """formhp-pf2b-v100stage-1124 (153): the boot capture's throw-away hand window, allocated in the STAGE'S OWN eager pool (``ops.stream_ctx``).

    It was a plain ``torch.zeros(n, device=dev)`` -- the general allocator, INSIDE the memory saver's region: the segment it cut carries the
    boot tag. ``hold()`` drops the episode's wiring, the window's block goes back to the general cache, and ``pool.pause()`` unmaps everything
    the tag holds -- that cached block too. The next allocation of the process that fits it (any thread, any purpose) gets an address without
    pages and faults at its first touch.

    Z1C62 (880184f1e1), the first boots whose V100 stage capture SUCCEEDED (no D log since 13.11. has "BOOT-CAPTURE ok"; (151) removed the
    refusal in front): "BOOT-CAPTURE ok layers=[36,39) graphs=24 pool_mib=1382 graph_need_mib=142" beside "stage pools eager 1156
    MiB + graph 142 MiB + pinned windows" -- 84 MiB of the tag outside the two pools --, "208-PROBE ... launch[uint8]=ok cuCtxSynchronize=0",
    and in the same second "Scheduler hit an exception ... set_random_seed ... torch.AcceleratorError: CUDA error: an illegal memory access
    was encountered" on rank 3, the kernel journal "NVRM: Xid (PCI:0000:11:00): 13, Graphics SM Global Exception ... Multiple Warp Errors" on
    every SM; the second boot attempt the same on rank 4 (PCI 14:00). In the stage's pool the block returns to a cache only the
    stage allocates from (inside ``stream_ctx``, with the pool resumed)."""
    def make(n: int) -> Any:
        ctx = ops.stream_ctx() if hasattr(ops, "stream_ctx") else contextlib.nullcontext()
        with ctx:
            t = torch.zeros(int(n), dtype=torch.uint8, device=dev)
        return types.SimpleNamespace(t=t, size=int(n))

    return make


#: (153) tagged bytes outside the stage's pools above which the boot capture names them (one allocator granule of slack)
BOOT_TAG_OUTSIDE_SLACK = 2 << 20


def boot_tag_outside(adapter: Any, ops: Any, logf: Callable[[str], None] = log) -> int:
    """(153) Bytes the boot tag holds that are NOT in the stage's two pools, read right before the first pause -- memory of the general allocator
    that will be unmapped with the stage although any allocation may be handed it. 0 = the tag is the pools. Named above the slack; never raises."""
    try:
        tagged = int(adapter.tag_bytes(BOOT_TAG) or 0)
        pools = int(sum(ops.pool_bytes())) if hasattr(ops, "pool_bytes") else 0
    except Exception:  # noqa: BLE001 -- an instrument
        return 0
    out = max(0, tagged - pools) if pools > 0 else 0
    if out > BOOT_TAG_OUTSIDE_SLACK:
        # Z1C63 (f668eef6b2): "TAG-OUTSIDE 84 MiB of the boot tag (1382 MiB) lie outside the stage's pools (1298 MiB)" on both V100 WITH
        # the window inside ops.stream_ctx() -- the pools are made later (alloc, in the quiet window), so the window is the general allocator's
        # still, but cut on the STAGE'S STREAM: torch caches a freed block per stream, nobody else allocates on that one, and the boot went on
        # (no Xid, no fault). The line stays as the figure to watch: more than the window here = something else of the capture.
        logf(f"{LINE} BOOT-CAPTURE TAG-OUTSIDE {out >> 20} MiB of the boot tag ({tagged >> 20} MiB) lie outside the stage's pools ({pools >> 20} MiB): "
             "the general allocator's, unmapped with the pause -- harmless only while cut on the stage's own stream (the throw-away window, "
             "84 MiB at the boots of 24.11.: a freed block stays in that stream's cache); anything beyond it could be handed to another "
             "allocation of this process (formhp-pf2b-v100stage-1124)")
    return out


#: pf5l3b-1113 (review (d)): the graph pool the capture adds on top of ``planned_bytes`` (which has none: compute_1cat ``planned_bytes`` docstring "The graph pools follow measured"). MEASURED at
#: every boot capture so far: ``BOOT-CAPTURE ok ... graph_need_mib=142`` on both V100 stages (boots 81d545a1a5_1113_224113, d1cf2f9f09_1113_235933) -> 160 MiB seed (one
#: 2-MiB-granule margin above, rounded to 32), replaced by the stage's own ``graph_need`` once one is known. ``FLLIPER_FORMHP_PF2B_BOOT_GRAPH_MIB`` overrides it (0 = none).
BOOT_GRAPH_POOL_SEED_MIB = 160
BOOT_GRAPH_MIB_ENV = "FLLIPER_FORMHP_PF2B_BOOT_GRAPH_MIB"


def boot_graph_reserve_bytes(st: Any) -> int:
    known = [int(v) for v in (getattr(st, "graph_need", None) or {}).values()]
    try:
        seed = int(float(os.environ.get(BOOT_GRAPH_MIB_ENV, "") or BOOT_GRAPH_POOL_SEED_MIB))
    except ValueError:
        seed = BOOT_GRAPH_POOL_SEED_MIB
    return max(max(known) if known else 0, max(0, seed) << 20)


def boot_capture_vram_check(st: "V100Stage", dev: Any, free_fn: Optional[Callable[[], int]] = None, logf: Callable[[str], None] = log) -> int:
    """pf5l3-1113 (boot fdddb8d01d_1114_010725, D log 01:10:0x: rank 3 "PF2B-V100-STAGE MIB ... phase=booked stage_mib=1166" -> "[torch_memory_saver.cpp] CUresult error: 2
    (out of memory) cu_mem_create" -> "Rank 3 scheduler died during initialization"): the boot capture allocates the stage's pools inside the torch_memory_saver region, whose C++ calls
    ``abort()`` on an out-of-memory ``cu_mem_create`` -- not an exception Python can catch. The stage's booked bytes are no item of the V100 expert plan (``vram_plan``), so
    on a card whose arena is fully committed the free is the plan's forecast (rank 3: ~1.1 GiB) and the stage does not fit. The check runs AFTER the windows are open (their bytes are
    out of the free reading) and BEFORE ``accept``: the stage's planned allocations (:meth:`V100Stage.planned_bytes`) must leave the card its near-OOM floor
    (:data:`NEAR_OOM_FLOOR_MIB`) against a FRESH free reading, else :class:`VramRefused` (``reason=vram need=<MiB> free=<MiB> floor=400``) -> the caller's named
    ``BOOT-CAPTURE refused`` (the stage of this card is refused by name at every ARM; the rank lives, nothing was allocated). A CPU stage (tests) without ``free_fn`` has no card
    to read. -> the need in bytes."""
    stage_b = int(st.planned_bytes())
    graph_b = boot_graph_reserve_bytes(st)
    need = stage_b + graph_b                       # the capture's graph pool is allocated in the same window (review (d))
    if free_fn is None:
        if getattr(dev, "type", str(dev)) != "cuda":
            return need
        free = int(torch.cuda.mem_get_info(dev)[0])
    else:
        free = int(free_fn())
    booked = -(-stage_b // (1 << 20)) + -(-int(st.pinned_bytes()) // (1 << 20))
    logf(f"{LINE} BOOT-CAPTURE-VRAM check: stage needs {-(-need // (1 << 20))} MiB (planned {-(-stage_b // (1 << 20))} + graph pool {-(-graph_b // (1 << 20))}; booked {booked} MiB with the pinned windows), free {free >> 20} MiB, "
         f"near-OOM floor {NEAR_OOM_FLOOR_MIB} MiB -> {'REFUSED' if free - need < (NEAR_OOM_FLOOR_MIB << 20) else 'fits'}")
    if free - need < (NEAR_OOM_FLOOR_MIB << 20):
        raise VramRefused(need, free, what=f"BOOT-CAPTURE of the stage: planned allocations of the {booked} MiB booked (pinned windows already open) + the graph pool; the V100 expert plan reserves no "
                                           "stage MiB for this need: a BOOKING ERROR -- book the stage as a post of the V100 expert plan (formhp_plan.v100_stage_mib / V100_STAGE_ITEM; the "
                                           "member's vram_plan stage_bytes), never raise a reserve or an OOM step'", graph_b=graph_b, stage_b=stage_b)
    return need


#: formhp-pf2b-bootroom-1128 (307): rounds of residents the boot capture may ask for its room (each against a fresh free reading)
BOOT_ROOM_TRIES = 3


def _boot_room(vr: "VramRefused", logf: Callable[[str], None]) -> Dict[int, List[Tuple[int, int, int]]]:
    """(307) the residents that leave for the capture's room: what the refusal lacks above the near-OOM floor (+ 64 MiB: the arena's granules). {} = nobody."""
    try:
        from flliper.srt import formhp_pf2b_v100yield as _vy

        lack = (int(vr.need_mib) + int(vr.floor_mib) - int(vr.free_mib) + 64) << 20
        return _vy.boot_room(lack, logf)
    except Exception as exc:  # noqa: BLE001 -- named: the refusal stands
        logf(f"{LINE} BOOT-ROOM failed ({type(exc).__name__}: {str(exc)[:160]}) -- the capture's refusal stands")
        return {}


def _boot_home(away: Mapping[int, Sequence[Tuple[int, int, int]]], logf: Callable[[str], None]) -> None:
    """(307) the residents come home; a card that cannot bring them home must not serve (it would answer without them): the rank's start ends by name."""
    if not away:
        return
    from flliper.srt import formhp_pf2b_v100yield as _vy

    why = _vy.boot_home(away, logf)
    if why:
        raise RuntimeError(f"{LINE} BOOT-ROOM: the residents that made the boot capture's room are NOT home ({why}) -- this card would serve without them: "
                           "the start of the rank ends here by name (formhp-pf2b-bootroom-1128)")


def boot_capture(svc: Any = None, spec: Any = None, *, adapter: Any = None, vmm: Optional[Callable[[], Tuple[bool, str]]] = None, ops: Any = None,
                 factory: Optional[Callable[["StageSpec", RoutedSlot], Any]] = None, regions: Any = None, windows: Any = None, dev: Any = None,
                 logf: Callable[[str], None] = log, free_fn: Optional[Callable[[], int]] = None) -> Optional[BootStage]:
    """The boot hook of ``install_seat``: record the stage's graphs ONCE, then offload the pool. By capability: with VMM offload (attribute 102 + the shared
    adapter) it captures, parks the pool and reports ``stage_compute = 1``; otherwise a named refusal (:data:`NO_VMM`, :data:`NO_STAGE_COMPUTE`). Returns the
    :class:`BootStage` or None. Never raises into the service start."""
    def refuse(why: str) -> None:
        _BOOT.update(boot=None, why=why)
        logf(f"{LINE} BOOT-CAPTURE refused: {why} offload=none -- the stage of this card is refused by name at every ARM (no capture at run time)")

    sp = spec if spec is not None else _BOOT["spec"]
    failed: Optional[str] = None
    st = o = fac = slot = pool = None
    away_boot: Dict[int, List[Tuple[int, int, int]]] = {}       # (307) residents that gave the capture its room
    try:
        ok, why = (vmm or (lambda: vmm_capability(dev)))()
        if not ok:
            return refuse(f"{NO_VMM} ({why})")
        ad, awhy = (adapter, "") if adapter is not None else offload_adapter()
        if ad is None:
            return refuse(f"{NO_VMM} ({awhy})")
        if sp is None:
            return refuse("no boot spec (the planner's layer split of this card was not given: formhp_pf2b_compute_1cat.set_boot_spec)")
        sp = StageSpec.from_dict(sp) if isinstance(sp, Mapping) else sp
        slot = RoutedSlot()
        dv = dev if dev is not None else (getattr(getattr(svc, "rt", None), "device", None) or torch.device("cuda", torch.cuda.current_device()))
        o = ops if ops is not None else CudaOps(dv, wait_s=sp.wait_s)
        fac = factory(sp, slot) if factory is not None else OneCatParts(sp, routed=slot)
        region = getattr(ad, "region_config", None) or ad.region
        with region(BOOT_TAG, enable_cpu_backup=True), _scratch_hook(ad):      # everything the stage allocates below is the tag's: it can go to RAM and come back
            st = V100Stage(sp, o, fac, regions=regions or boot_throwaway_regions(sp), dev=dv, logf=logf,
                           windows=windows or boot_throwaway_window(o, dv))
            st.open_windows()
            for _try in range(BOOT_ROOM_TRIES + 1):
                try:
                    boot_capture_vram_check(st, dv, free_fn, logf)  # pf5l3-1113: a named refusal BEFORE the allocation -- the torch_memory_saver C++ aborts the process on cu_mem_create OOM
                    break
                except VramRefused as _vr:
                    # formhp-pf2b-bootroom-1128 (307): the card is full of its own residents, not too small -- they give the capture its room and
                    # come home behind it (formhp_pf2b_v100yield.boot_room / boot_home), as they do for an episode ((246))
                    _more = _boot_room(_vr, logf) if _try < BOOT_ROOM_TRIES else {}
                    if not _more:
                        raise
                    for _l, _occ in _more.items():
                        away_boot.setdefault(int(_l), []).extend(_occ)
            st.accept()                                         # alloc + capture_all in one quiet window: the ONLY capture of this process
        st.capture_forbidden = True
        st.hold()                                               # warm: graphs, pools, weights, activations stay; the wiring of the episode is dropped
        pool = StagePool(ad)
        boot_tag_outside(ad, o, logf)                           # (153) named: tagged bytes that are NOT the stage's pools
        pool.pause()                                            # between episodes: the pages go back, the addresses stay
        _boot_home(away_boot, logf)                             # (307) behind the pause: the residents that made the capture's room are home before this card serves
        away_boot = {}
        need = int(o.pool_bytes()[1]) if hasattr(o, "pool_bytes") else 0
        bs = BootStage(st, pool, slot, -(-need // (1 << 20)))
        _BOOT.update(boot=bs, why="")
        logf(f"{LINE} BOOT-CAPTURE ok layers=[{sp.layers[0]},{sp.layers[1]}) graphs={st.stats['captured']} pool_mib={pool.bytes >> 20} graph_need_mib={bs.graph_need_mib} card={dv} stages={st.stats['captured']} offload=tms "
             "(captured once; the pool is offloaded between episodes, no capture at run time)")
        return bs
    except BaseException as exc:  # noqa: BLE001 -- a failed boot capture is a refusal of the stage, not a dead service
        failed = f"{type(exc).__name__}: {str(exc)[:(480 if isinstance(exc, VramRefused) else 160)]}"
        # LA14c (boot LA14b, D log boot_weg2_dkrnfnvfp4bbar1sw311151815_03befb7780_1115_181542.D.log Z.8340-8433): name the exception and keep the stage's pools BEFORE anything is released
        _pin_failed_stage_pools(o, st, sp, exc, logf)
    # pf5f-1113: the refusal RELEASES what the capture had allocated. Boot PF5D: the capture refused AFTER its allocation ("MIB ... stage_mib=846", then "already recording to mempool_id") and the stage's tensors
    # stayed on the card -- torch reserved 2.11 GiB / allocated 0.86 GiB (D log) while rank 3's card had 49 MiB free (VRAMASK): the arena's next LAND claim hit OOM and the peer NACKed it.
    # Outside the except block (the traceback's frames hold the stage), locals dropped, cycles collected, torch's cache returned.
    st = o = fac = slot = pool = None
    _release_failed_capture(logf)
    _boot_home(away_boot, logf)                                 # (307) a capture that failed after residents left: they come home all the same
    refuse(failed)
    return None


def boot_stage() -> Optional[BootStage]:
    return _BOOT["boot"]


def _boot_layers_info(bs: "BootStage") -> Dict[str, Any]:
    """pf2bspec-b2-1113: the layer range the boot capture recorded -- ``boot_layers`` [l0, l1) -- so the host's planner gives this card exactly that range
    (``formhp_pf2b_stages.set_boot_ranges``, via ``formhp_pf2b_qsa.refresh_capability``): the captured graphs fit no other (``fit_reason``)."""
    try:
        l0, l1 = bs.stage.spec.layers
        info: Dict[str, Any] = {"boot_layers": [int(l0), int(l1)]}
        sp_ = bs.stage.spec
        w = int(sp_.inbox.layout.width) if sp_.inbox is not None else max((int(x[0]) for x in sp_.shapes), default=0)   # the captured shapes are [W, n] (+ tail widths <= W)
        if w > 0:
            info["boot_width"] = w     # pf5d-1113: the planner prices a plan with this stage at this width only
        cap = getattr(bs.stage, "cap", None) or {}
        if cap.get("nslots") and cap.get("ppr"):
            info["boot_cap"] = {"nslots": int(cap["nslots"]), "tokens": int(cap["ppr"]) * int(sp_.g["kv_page"])}     # pf5e-1113: the pools the capture was sized for
        return info
    except Exception:  # noqa: BLE001 -- a stage without a readable spec reports no range (the planner then plans free and the ARM refuses by name)
        return {}


def stage_compute_info() -> Dict[str, Any]:
    """What the handshake (``pf2b_stage_info``) tells the planner about the stage COMPUTE: ``stage_compute = 1`` once the boot capture stands (graphs recorded,
    pool parked in RAM); else 0 with the named reason."""
    bs = _BOOT["boot"]
    if bs is not None and RUNNER_WIRED:
        return {"stage_compute": 1, "boot_capture": 1, "graph_need_mib": int(bs.graph_need_mib), **_boot_layers_info(bs)}
    if bs is not None:
        return {"stage_compute": 0, "boot_capture": 1, "graph_need_mib": int(bs.graph_need_mib), "stage_compute_why": RUNNER_NOT_WIRED, **_boot_layers_info(bs)}
    return {"stage_compute": 0, "boot_capture": 0, "stage_compute_why": str(_BOOT["why"])}


def stage_bytes_info() -> Optional[Dict[str, Any]]:
    """``stage_bytes`` of the handshake: ``graph_need_mib`` = the graph pool measured at the boot capture; 0 and named (``graph_need_why``) until then.
    ``pool_mib`` adds the boot pool's own pages (what ``resume`` brings back), ``rewire_pending_mib`` the estimate for an episode switch with the boot's
    spec: link scratch + KV_IN receive buffer -- the binding ceiling stays :meth:`BootStage.vram_check` on the card."""
    bs = _BOOT["boot"]
    if bs is None:
        return {"graph_need_mib": 0, "graph_need_why": "not measured: no boot capture", "pool_mib": 0, "rewire_pending_mib": 0}
    pend = int(bs.stage.rewire_pending_bytes(bs.stage.spec))
    return {"graph_need_mib": int(bs.graph_need_mib),
            "pool_mib": -(-int(bs.pool.bytes) // (1 << 20)),
            "rewire_pending_mib": -(-pend // (1 << 20))}


_TIER: Dict[str, Any] = {"fn": None, "lock": threading.Lock()}


def set_expert_tier(fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]]) -> None:
    """THE profile hook of the owner service: ``fn(layer, h, ids, w) -> fp32 [T, H]`` = THIS card's expert share of a request (the V100 peer's expert
    library, ``lib.partial``: ids are the GLOBAL expert ids of the router, a foreign id contributes exactly 0; ``h`` bf16 as it came over the wire,
    the library casts it). It replaces what ``formhp_pf2b_sender.peer_tier_partial(rt)`` is for a 3080 (the tier map + Marlin experts of its runtime).
    Called from several owner chains (one per foreign sender) and next to the peer's own serve path: the wrapper takes ONE lock around every call, so the
    library's shared prefill scratch buffers are never used by two chains at once. ``None`` removes it."""
    if fn is None:
        _TIER["fn"] = None
        return
    lock = _TIER["lock"]

    def locked(layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        with lock:
            return fn(int(layer), h, ids, w)

    _TIER["fn"] = locked


def expert_tier() -> Optional[Callable[..., torch.Tensor]]:
    return _TIER["fn"]


def _devorder_kind(device: Any) -> str:
    try:
        return "cuda" if torch.device(device).type == "cuda" else "cpu"
    except Exception:  # noqa: BLE001 -- no / unreadable device = the CPU form
        return "cpu"


def owner_capability(svc: Any = None, *, device: Any = None) -> int:
    """The OWNER SERVICE capability for the handshake (:data:`OWNER_FIELD`): 1 only when the stage service of this process runs, an expert tier is
    registered and the device-ordered wait / flag ops exist on this card; else 0 -- a seat without the running service never reports it."""
    from flliper.srt import formhp_devorder as DO
    from flliper.srt import formhp_pf2b_stagesvc as SS

    svc = svc if svc is not None else SS.active()
    if svc is None or expert_tier() is None:
        return 0
    dev = device if device is not None else getattr(getattr(svc, "rt", None), "device", None)
    try:
        return int(bool(DO.available(_devorder_kind(dev))))
    except Exception:  # noqa: BLE001 -- unknown = not capable
        return 0


def build_stage(order: Any, svc: Any) -> Any:
    """ARM on a card of the 1Cat profile, the same steps as ``formhp_pf2b_stagesvc.build_real`` (boot windows, region plan, zeroed windows, the
    OWNER service for the foreign stage senders), then -- for a segment of THIS card -- the named refusal :data:`NO_STAGE_COMPUTE`. Raises
    ``formhp_pf2b_stagesvc._ArmRefused`` naming the step."""
    from flliper.srt import formhp_devorder as DO
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_passes as PS
    from flliper.srt import formhp_pf2b_program as PG
    from flliper.srt import formhp_pf2b_regions as RG
    from flliper.srt import formhp_pf2b_sender as SD
    from flliper.srt import formhp_pf2b_stagesvc as SS

    rt, me, host = svc.rt, int(svc.rank), int(svc.host_rank)
    b = SS.StageBuild(order=order, passes=None, workers=[])

    def step(name: str, fn: Callable[[], Any]) -> Any:
        _t_step = time.perf_counter()
        try:
            try:
                return fn()
            finally:
                # formhp-pf2b-v100arm-1125 (225c): this build's steps by name, into the same table as the 3080 build's (formhp_pf2b_stagesvc
                # ._ARM_MS -> "ARM steps ms (sum N): ..."). Z1D31 (c5a23000d2), episode 2 with the weights kept: "card=v100a ...
                # ARM total ms: build 945 | stream sync 0 (... named steps 0)", v100b 899 -- against 59 / 71 ms on the 3080s, and no line
                # said where.
                SS._ARM_MS[str(name)] = float(SS._ARM_MS.get(str(name), 0.0)) + (time.perf_counter() - _t_step) * 1e3
        except SS._ArmRefused:
            raise
        except Exception as exc:  # noqa: BLE001 -- every step is a named refusal
            raise SS._ArmRefused(SS._nack(name, exc)) from exc

    def part(name: str, fn: Callable[[], Any]) -> Any:
        """(225c) a timed PART inside a step (the step's refusal stays the step's): its wall ms under ``<name>`` in the same table."""
        _t_part = time.perf_counter()
        try:
            return fn()
        finally:
            SS._ARM_MS[str(name)] = float(SS._ARM_MS.get(str(name), 0.0)) + (time.perf_counter() - _t_part) * 1e3

    try:
        dev = getattr(rt, "device", None)
        bw = step("boot windows", lambda: svc.windows_factory(order, None, None, me))
        b.ms = ms = getattr(bw, "ms", None)
        if ms is None:
            raise SS._ArmRefused(f"{SS.MARK} ARM step geometry: the boot windows carry no multi-sender geometry (formhp_pf2b_boot.BootWindows.ms)")
        mine = order.mine(me)
        if mine and boot_stage() is None:       # before any owner chain exists: nothing to tear down
            raise SS._ArmRefused(f"{SS.MARK} ARM step stage compute: " + NO_STAGE_COMPUTE + f" [{_BOOT['why']}]")
        L = int(ms.base.layers_per_round)
        b.framed_to = tuple(o for o in ms.owners if o != host)
        segs = order.plan_segments()
        padded, pad_in = EX.link_segments(segs)
        fam = EX._qsa_layers(max(bb for _c, _a, bb in segs))
        boot = BT.get()
        tpw = int(getattr(boot, "tp_world", 0) or getattr(svc, "tp_world", 0) or me)
        owners = tuple(sorted(set(range(tpw)) | {int(p.owner) for p in (getattr(order, "parts", None) or ())}))
        # formhp-pf2b-v100stage-1124 (157): the SAME region plan as the host's and the 3080 stages' (formhp_pf2b_stagesvc._build_real, (18)) --
        # the ARM's owner cell is the host's owner set, and the aux ring is planned with the capture ids. This build named neither: its plan
        # held no aux route, and with no ids in the offer every layer of the segment counted as a capture layer. Z1C65 (f53c48a3a6),
        # the first ARM that got past the windows: "ARM refused: ... StageRefused: aux on and capture layer(s) [36, 37, 38] here, but no aux
        # route ('aux', 3, 0, 3)" (v100b: "[25, 26] ... ('aux', 4, 0, 1)") -- the capture layers are [5, 15, 25, 35, 45]
        # ("Q4EXP_DFLASH_CAPTURE completed_layers=[5, 15, 25, 35, 45]" on every rank, the V100 members included).
        if getattr(order, "owners", None):
            owners = tuple(sorted(int(o) for o in order.owners))
        aux_ids = member_aux_ids(svc) if bool(getattr(order, "aux", False)) else None
        aux_plan = tuple(aux_ids or ())
        rp = step("regions", lambda: RG.plan_regions(ms, padded, PG.HandoffLayout(width=int(order.width), depth=int(order.depth)),
                                                     ranks=SS.OR_RANKS(), tp_world=tpw, host=EX.HOST, kv_depth=int(order.kv_depth),
                                                     requests=int(order.max_reqs), qsa=fam, aux_layers=aux_plan, owners=owners))
        step("zero windows", lambda: SS._zero_own(bw))
        b.passes = PS.EpisodePasses(int(order.width), L, episode=int(getattr(order, "episode", 0)), max_reqs=int(order.max_reqs))
        b.host_layers = SS._layers_of(order, host)
        stage_senders = sorted({s.card_rank for s in order.segments if s.card_rank not in (host, me)})
        b.sender_layers = {s: SS._layers_of(order, s) for s in stage_senders}
        b.owner_count = {s: 0 for s in b.sender_layers}
        # S1: the episode's OWN sender (StageMoeSender over this card's views) is built in the SAME step names as build_real -- the
        # graph's eager gap answers its layer through it, so it must not depend on foreign senders existing. The owner service stays behind
        # sender_layers: it only answers FOREIGN senders. Without a registered tier the sender uses the runtime tier (peer_tier_partial), as on a 3080.
        ti = expert_tier()
        # formhp-pf2b-v100stage-1124 (145): the LAYER-BOUND form -- this card computes its stage layers alone (every expert of them on the card: its
        # own view + pool views, formhp_pf2b_v100pool). No sender to other owners, no owner service for other cards' senders, no MoE windows:
        # what the 3080 stage does with StageMoeLocal + its pool table (formhp_pf2b_stagesvc._build_real's layer-bound branch).
        from flliper.srt import formhp_pf2b_lbpool as _LBP

        lb = bool(_LBP.on())
        if lb:
            b.sender_layers, b.owner_count = {}, {}
            # formhp-pf2b-v100stage-1125 (200): ... and it serves NO window of the host's layers -- the 5090 computes them itself (the 3080
            # build: ``b.host_layers = [] if lb else ...``, formhp_pf2b_stagesvc._build_real). (145) left the host's layers in: the member's
            # pass then waited for the request of the host's first layer, which the layer-bound 5090 never sends. Z1C99 (a7ecca198c), the
            # first five-card episode whose first stage pass began: "card=v100b episode=1 ARMED segments=[(1, 26, 27)] host_layers=26" (the
            # 3080s: host_layers=0) "DEADLINE-DUMP rank=4 ... waited_s=10.0 expected=use >= 4592641 on request slot 0 (seq 71760
            # chunk 0)" "PEER-DEAD rank 4: ... StageServiceError: card=v100b episode=1 pass 0: FormhpPeerDeadline: arrival wait
            # on rank 0 exceeded its deadline after 10.000021s" out of _run_pass_body -> serve_layer -> await_request; rank 3 the same -- both
            # V100 ranks gone, the server with them.
            b.host_layers = []
        if (mine or b.sender_layers) and not lb:      # a card without an own segment and without foreign senders to answer builds no views (as before S1)
            owner_views, part_views = step("window views", lambda: SD.whole_window_views(bw, rp, ms, me))
        if mine and not lb:              # the OWN sender only for a card that computes a segment (fix of 4cabdd2f6d: an owner-only card has b.sender None)
            snd_own = ti if ti is not None else SD.peer_tier_partial(rt)
            b.sender = step("sender", lambda: SD.StageMoeSender(ms, me, owner_views=owner_views, inbox=bw.own("part"),
                                                                own_partial=snd_own, framed_to=set(b.framed_to), card=svc.card,
                                                                episode=int(getattr(order, "episode", 0))))
        if b.sender_layers:
            # the experts of the OTHER stage cards' MoE are answered here: the same owner service as on a 3080, over this card's expert tier
            if ti is None:
                raise SS._ArmRefused(f"{SS.MARK} ARM step owner service: owner channel not wired -- this card registered no expert tier "
                                     "(formhp_pf2b_compute_1cat.set_expert_tier), the foreign stage senders would wait for a partial that never comes")
            if not DO.available(_devorder_kind(dev)):
                raise SS._ArmRefused(f"{SS.MARK} ARM step owner service: owner channel not wired -- the device-ordered wait / flag ops are not available on "
                                     "this card (formhp_pfcpp build for its architecture)")
            b.owner = step("owner service", lambda: SD.make_owner_service(ms, me, bw.own("req"), part_views, ti, framed_to=set(b.framed_to),
                                                                          device=dev, episode=int(getattr(order, "episode", 0))))
        if mine:
            # B3: the SM70 compute of THIS card -- one frame, no second one: the boot-captured stage is rewired onto the episode's spec and the
            # episode's sender is bound into the graph's eager gap (the same per-layer shape the 3080 path uses); the runner is the frame's.
            bs = boot_stage()

            def wire_stage():
                if not RUNNER_WIRED:        # the A/B reading of the wiring flag: named, never a silent half-frame
                    raise StageRefused(RUNNER_NOT_WIRED)
                if len(mine) > 1:
                    raise StageRefused(f"{len(mine)} segments on this card: the boot-captured stage carries ONE spec per card -- refuse by name "
                                       "(the planner gives each card one contiguous range)")
                s0 = mine[0]
                offer: Dict[str, Any] = {"window_bytes": hand_window_bytes(bw, me)}
                if aux_ids is not None:
                    offer["dflash_layers"] = list(aux_ids)      # (157) known ids: only THESE layers of the segment are capture layers
                sp = part("stage: spec", lambda: spec_from_order(order, me, rp, offer=offer))
                regions_fn, windows_fn = part("stage: views", lambda: make_view_callables(bw, rp, order, me))
                try:
                    window_bytes = int(bw.window("hand", int(me)).numel())
                except Exception:  # noqa: BLE001 -- no boot window of this kind: the stage's own open_windows sizes what it needs
                    window_bytes = 0
                # (316) the layers this episode builds on the card start loading NOW, beside the pool's resume and the wiring below
                _lays = [l for sg in mine for l in range(int(sg.l0), int(sg.l1))]
                _pre = lb_pool_preload(b, rt, _lays, dev, episode=int(getattr(order, "episode", 0)), card=str(getattr(svc, "card", "?"))) if lb else None
                stage = part("stage: acquire", lambda: bs.acquire(sp, 0, regions=regions_fn, windows=windows_fn, window_bytes=window_bytes, free_fn=None))
                b.teardown.append(bs.give_back)       # S5: DIRECTLY behind acquire -- a later failing step (sender, runner) must still give the pool back
                # the episode's wiring (the service's steps around ARM, formerly the old V100 half's): the windows over the resolved views, then alloc of the rewired wiring +
                # the (no-new-capture) accept -> state 'ready'. Without these the first pass would refuse ("the stage is rewired, not ready").
                part("stage: open windows", stage.open_windows)
                part("stage: accept", stage.accept)
                snd, ti = b.sender, expert_tier()
                if lb:
                    # (145) the stage layers' experts land in this card's pool views NOW (the residents of the pool layers leave for the
                    # episode); the layer's routed part is the sum of the library's call over its views. The way back stands in the teardown
                    # BEFORE the first row moves.
                    bs.routed.bind(part("stage: experts whole", lambda: lb_pool_routed(
                        b, rt, _lays, dev, episode=int(getattr(order, "episode", 0)), card=str(getattr(svc, "card", "?")), pre=_pre)))
                    return stage

                def routed_fn(layer: int, x: Any, ids: Any, w: Any, out: Any) -> None:
                    lay = int(layer)
                    if snd is not None:
                        own = snd.own_partial(lay, x, ids, w)
                        if own is None:
                            out.zero_()
                        else:
                            out.copy_(own.to(out.dtype))
                        snd.exchange(lay, x, ids.to(torch.int32), w.to(torch.float32), out, seq=int(snd.c.get("windows", 0)))
                        snd.c["windows"] = int(snd.c.get("windows", 0)) + 1
                        snd.c["rows"] = int(snd.c.get("rows", 0)) + int(x.shape[0])
                    elif ti is not None:
                        out.copy_(ti(lay, x, ids, w).to(out.dtype))
                    else:
                        out.zero_()

                bs.routed.bind(routed_fn)
                return stage

            stage = step("stage compute", wire_stage)
            b.runner = OneCatRunner(bs, stage)     # the give_back already stands in the teardown (S5): a failing runner step still parks the pool
            _kept224 = int(me) in tuple(int(r) for r in (getattr(order, "bulk_kept", ()) or ()))
            if _kept224:
                # formhp-pf2b-bulkkeep-1125 (224): the host sends this card NO weights for this episode -- they must stand in the bulk buffer
                if not step("weights kept", stage.keep_bulk):
                    raise SS._ArmRefused(f"{SS.MARK} ARM step weights kept: the host names this card's dense weights as standing, the bulk buffer holds "
                                         f"{getattr(stage, '_bulk_key', None)} and this episode's payload is {stage.bulk_key_of(stage.spec, stage.bulk_bytes)} "
                                         "-- they have to be sent (the host empties its book at this refusal)")
                b.runner._bulk_landed = True
                logger.info("%s BULK kept rank=%d episode=%s: layers [%d,%d) %d B stand in the bulk buffer since episode %s -- no payload, no landing "
                            "(formhp-pf2b-bulkkeep-1125)", LINE, me, getattr(stage.spec, "episode", "?"), int(stage.spec.layers[0]), int(stage.spec.layers[1]),
                            int(stage.bulk_bytes), getattr(stage, "_bulk_key_episode", "?"))
            if lb and not _kept224:
                # (162) layer-bound: the host's weight jobs must FINISH before its READY -- the card takes the chunks from now on. The teardown
                # waits briefly for that thread before the pool goes (appended last = run first).
                if b.runner.start_bulk_landing():
                    b.teardown.append(lambda r=b.runner: r.join_bulk(5.0))
        return b
    except BaseException:
        errs = b.release()
        if errs:        # (160) a teardown step that failed after a refused ARM is NAMED (it was dropped: the pool then stayed on the card unseen)
            logger.warning("%s ARM refused on rank %d: %d teardown step(s) of the refused build failed: %s", SS.MARK, me, len(errs), "; ".join(errs)[:400])
        raise


POOL_FATAL_ENV = "FLLIPER_FORMHP_PF2B_V100_POOL_FATAL"


def member_arena_io(rt: Any) -> Any:
    """The member's arena io (``ing`` = V100Ingest, ``form`` = the 1Cat form store) behind its swap data plane, or None
    (formhp_onecat_tier.build_onecat_swap_data -> PeerSwapData.io)."""
    data = getattr(getattr(rt, "control", None), "data", None)
    return next((x for x in (getattr(data, n, None) for n in ("io", "arena_io", "_io")) if x is not None and hasattr(x, "ing")), None)


def _keep_range(card: str, boot_layers: Any) -> Optional[Tuple[int, int]]:
    """(248) the stage layers of ``card`` whose blocks stand for good: ``formhp_pf2b_bootspec.keep_cut`` (FIXED_KEEP inside the cut) cut to the boot
    spec's range ``boot_layers``; without a readable keep the boot spec's whole range (as before); None = no boot range known."""
    if not boot_layers or len(boot_layers) != 2:
        return None
    l0, l1 = int(boot_layers[0]), int(boot_layers[1])
    try:
        from flliper.srt import formhp_pf2b_bootspec as _BS

        k = _BS.keep_cut().get(str(card).lower())
    except Exception:  # noqa: BLE001 -- unreadable: the boot spec's range
        k = None
    if not k:
        return (l0, l1)
    k0, k1 = max(l0, int(k[0])), min(l1, int(k[1]))
    return (k0, max(k0, k1))


def episodic_ahead_keys(limit: int = 711) -> List[Tuple[int, int]]:
    """formhp-pf2b-v100fixed-ahead-1128 (314): the first record keys of the stage layers THIS member builds for an episode -- the layers of its
    boot spec's range that do not stand for good ((248) ``_keep_range``) -- in the order ``formhp_pf2b_v100fixed.ensure`` reads them. [] = no
    boot spec, no such layer, the layer-bound form / the episodic layers off. Never raises (the yield's LEND asks with it)."""
    try:
        spec = _BOOT.get("spec")
        lay = spec.get("layers") if isinstance(spec, Mapping) else None
        if not lay or len(lay) != 2:
            return []
        from flliper.srt import formhp_pf2b_order as OR
        from flliper.srt import formhp_pf2b_v100fixed as VF

        if not VF.on() or not VF.episodic_on():
            return []
        l0, l1 = int(lay[0]), int(lay[1])
        card = {int(v): k for k, v in OR.RANKS.items()}.get(int(spec.get("rank", -1)), "")
        keep = _keep_range(str(card), (l0, l1))
        if keep is None:
            return []
        epi = [l for l in range(l0, l1) if not (int(keep[0]) <= l < int(keep[1]))]
        return VF.ahead_keys(epi, 512, int(limit)) if epi else []
    except Exception:  # noqa: BLE001
        return []


def boot_fixed_layers(rt: Any, spec: Any, dev: Any, *, card: str = "?") -> str:
    """formhp-pf2b-v100fixed-1125 (192): the member's stage layers (the boot spec's fixed split) stand WHOLE on this card from its BOOT on:
    they lie on the NVMe in its format and are loaded once. The first episode's ARM then finds them standing
    (``formhp_pf2b_v100fixed.ensure`` reuses), no record is read inside an episode. -> "" = they stand; else why not, named (the ARM of
    :func:`lb_pool_routed` tries again and refuses by name). Never raises: the member's boot is not the stage's."""
    try:
        from flliper.srt import formhp_pf2b_lbpool as _LBP
        from flliper.srt import formhp_pf2b_v100fixed as VF

        if not _LBP.on():
            return "the layer-bound form is off"
        if not VF.on():
            return f"{VF.ENV}=0"
        lay = (spec or {}).get("layers") if isinstance(spec, Mapping) else None
        if not lay or len(lay) != 2:
            return "the boot spec names no layer range"
        l0, l1 = (int(x) for x in lay)
        io = member_arena_io(rt)
        ing, form = getattr(io, "ing", None), getattr(io, "form", None)
        if ing is None or form is None or not callable(getattr(ing, "alloc_stage_view", None)):
            return "this member has no arena io with a form store and field-shaped buffers"
        keep = _keep_range(card, (l0, l1))             # (248) only the layers that stand for good are loaded at the boot; the cut's others are the episode's
        VF.ensure(ing, form, list(range(int(keep[0]), int(keep[1]))), getattr(ing, "dev", None) or dev, getattr(io, "stream", None), card=card, episode=0)
        return ""
    except Exception as exc:  # noqa: BLE001 -- named by the caller's line
        return f"{type(exc).__name__}: {str(exc)[:240]}"


def boot_fixed_line(rank: int, card: str, layers: Any, keep: Any, ms: float, why: str) -> str:
    """(365) the ONE ``FORMHP-PF2B-V100FIXED BOOT`` line, saying what really stands. Z1E11 29.11. (chain g25zr38k,
    FIXED_KEEP=v100b:28-28 = nothing stands for good): "the stage layers [28, 29] stand whole on this card (0 ms)" -- nothing had been
    loaded (``boot_fixed_layers`` loads the KEEP range only, (248)); the line named the cut and read as the defect the chain removes
    (stage layers that take the decode's expert homes for good). Pure."""
    head = f"FORMHP-PF2B-V100FIXED BOOT rank {rank} card={card}: "
    if why:
        return head + f"not loaded at the boot -- {why}; the first ARM loads them"
    lay = [int(x) for x in layers] if layers and len(layers) == 2 else None
    kp = (int(keep[0]), int(keep[1])) if keep and len(keep) == 2 else None
    if lay is None or kp is None or (kp[0] <= lay[0] and kp[1] >= lay[1]):
        return head + (f"the stage layers {list(layers) if layers else []} stand whole on this card ({ms:.0f} ms) -- no record is read inside an "
                       "episode")
    epi = f"[{lay[0]},{lay[1]})"
    if kp[1] <= kp[0]:
        return head + (f"NO stage layer stands on this card for good ({ms:.0f} ms): the cut {epi} is the episode's -- loaded at its LEND, "
                       "dropped at its END (FLLIPER_FORMHP_PF2B_FIXED_KEEP); between the episodes the place is the decode's expert homes")
    return head + (f"the stage layers [{kp[0]},{kp[1]}) of the cut {epi} stand whole on this card for good ({ms:.0f} ms); the cut's other "
                   "layers are the episode's -- loaded at its LEND, dropped at its END (FLLIPER_FORMHP_PF2B_FIXED_KEEP)")


def member_boot_fixed(rt: Any, rank: int, dev: Any = None, log: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """(193) the call of a tree MEMBER's boot (``formhp_pf2b_stagesvc._member_seat``, behind the boot capture: Z1C92 -- the V100 of a
    five-card launch are stage seats through it, never through the external peer's ``_start_stage``). The boot spec is the one it set. One line ``FORMHP-PF2B-V100FIXED BOOT``. -> "" = stand, the reason, or None = not a
    1Cat stage member (no spec: nothing said). Never raises."""
    try:
        spec = _BOOT.get("spec")
        if not isinstance(spec, Mapping) or not spec.get("layers"):
            return None
        from flliper.srt import formhp_pf2b_order as OR

        card = {int(v): k for k, v in OR.RANKS.items()}.get(int(rank), f"rank{rank}")
        t0 = time.perf_counter()
        why = boot_fixed_layers(rt, spec, dev, card=str(card))
        say = log or logger.info
        say(boot_fixed_line(rank, str(card), spec.get("layers"), _keep_range(str(card), spec.get("layers")), (time.perf_counter() - t0) * 1e3, why))
        return why
    except Exception as exc:  # noqa: BLE001 -- the member's boot is not the stage's
        logger.warning("FORMHP-PF2B-V100FIXED BOOT rank %s: %s: %s", rank, type(exc).__name__, str(exc)[:200])
        return f"{type(exc).__name__}"


ARM_PARALLEL_ENV = "FLLIPER_FORMHP_PF2B_V100_ARM_PARALLEL"


def arm_parallel_on() -> bool:
    """formhp-pf2b-v100arm-parallel-1128 (316), default ON: the stage layers a V100 builds for an episode are loaded on a thread of their own
    WHILE the ARM brings the stage's working memory back (``BootStage.acquire``: the pool's resume is the driver's, the layers are plain device
    memory -- the two share nothing but the card's free bytes, which must hold both either way). 0 = one behind the other, as before."""
    return str(os.environ.get(ARM_PARALLEL_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def lb_pool_preload(b: Any, rt: Any, layers: Sequence[int], dev: Any, *, episode: int = 0, card: str = "?") -> Optional[Dict[str, Any]]:
    """(316) Start the build of the stage layers this episode needs BESIDE the ARM's next steps -> a handle for :func:`lb_pool_routed` (``pre=``),
    or None = not this way (the switch off, no fixed-layer form on this member, nothing to build): the routed part builds them itself, as before.

    Z1D81 (a12e156008), v100b, every episode: "ARM steps ms (sum 8836): stage compute 4406 | stage: experts whole 2613 | stage:
    acquire 1782" -- the working memory first, then the three layers, the host "armwait 3733-3805" meanwhile.

    What an episode's own layers need at its END stands in the build's teardown BEFORE the thread starts (``drop_extra`` waits for the thread
    first: a refused ARM never drops a layer that is still being written). The thread only loads (``formhp_pf2b_v100fixed.ensure``); its error is
    raised by :func:`lb_pool_routed` at the place the build raised it before. Never raises."""
    try:
        if not arm_parallel_on():
            return None
        from flliper.srt import formhp_pf2b_v100fixed as VF

        io = member_arena_io(rt)
        ing, form = getattr(io, "ing", None), getattr(io, "form", None)
        if ing is None or form is None or not hasattr(ing, "ingest_form") or not VF.on() or not callable(getattr(ing, "alloc_stage_view", None)):
            return None
        lib = ing.x
        lays = [int(x) for x in layers]
        # formhp-pf2b-v100lend-preload-1128 (323): the layers this card's LEND started loading are THIS episode's -- taken over (their END
        # drop goes into the build's teardown now); layers of another cut are dropped first
        with _EARLY_LOCK:
            early = _EARLY.pop("pre", None)
        if early is not None:
            if early.get("layers") == lays and early.get("lib") is lib:
                if early["extra"]:
                    b.teardown.append(_drop_extra_fn(early, dev, card, int(episode)))
                logger.info("%s card=%s episode=%d: the stage layers %s began loading at the LEND, %.0f ms before this ARM (%s=0 = at the ARM; "
                            "formhp-pf2b-v100lend-preload-1128)", VF.MARK, card, int(episode), early["extra"],
                            (time.perf_counter() - float(early["t0"])) * 1e3, LEND_PRELOAD_ENV)
                return early
            _early_drop_now(early, dev, card, "another cut is armed")
        if all(L in VF.held(lib) for L in lays):
            return None                                   # every layer stands (today's cut): nothing to load
        _spec = _BOOT.get("spec")
        keep = _keep_range(card, (_spec or {}).get("layers") if isinstance(_spec, Mapping) else None)
        extra = VF.episodic_layers(lib, lays, keep)
        pre = _layer_thread(ing, form, lays, dev, getattr(io, "stream", None), card, int(episode), lib, extra, keep)
        if extra:
            b.teardown.append(_drop_extra_fn(pre, dev, card, int(episode)))      # BEFORE the first block is built, as in lb_pool_routed
        pre["thread"].start()
        return pre
    except Exception as exc:  # noqa: BLE001 -- the routed part builds the layers itself
        logger.info("FORMHP-PF2B-V100FIXED card=%s episode=%d: the stage layers are not loaded beside the ARM (%s: %s) -- built behind it, as before",
                    card, int(episode), type(exc).__name__, str(exc)[:160])
        return None


def _layer_thread(ing: Any, form: Any, lays: Sequence[int], dev: Any, stream: Any, card: str, episode: int, lib: Any, extra: Sequence[int],
                  keep: Any) -> Dict[str, Any]:
    """(316) / (323) The handle of a thread that loads ``lays`` (``formhp_pf2b_v100fixed.ensure``); NOT started here."""
    import threading

    from flliper.srt import formhp_pf2b_v100fixed as VF

    box: Dict[str, Any] = {}

    def work() -> None:
        t0 = time.perf_counter()
        try:
            box["fx"] = VF.ensure(ing, form, list(lays), dev, stream, card=card, episode=int(episode))
        except BaseException as exc:  # noqa: BLE001 -- raised by lb_pool_routed, where the build raised it before
            box["exc"] = exc
        box["ms"] = (time.perf_counter() - t0) * 1e3

    th = threading.Thread(target=work, name="pf2b-v100-layers", daemon=True)
    return {"thread": th, "box": box, "extra": list(extra), "keep": keep, "layers": [int(x) for x in lays], "lib": lib, "t0": time.perf_counter()}


#: formhp-pf2b-v100lend-preload-1128 (323): a V100 member starts loading the layers it builds per episode when its LEND is done (default on;
#: 0 = at the ARM, as (316) made it)
LEND_PRELOAD_ENV = "FLLIPER_FORMHP_PF2B_V100_LEND_PRELOAD"
_EARLY: Dict[str, Any] = {}
_EARLY_LOCK = threading.Lock()


def lend_preload_on() -> bool:
    return str(os.environ.get(LEND_PRELOAD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def lend_preload(ing: Any, form: Any, dev: Any, stream: Any = None) -> bool:
    """formhp-pf2b-v100lend-preload-1128 (323): the END of this member's LEND -- its residents have left, the bytes the episode's own stage
    layers need are free -- starts loading those layers (the boot spec's range without the layers that stand for good). The ARM takes
    the thread over (:func:`lb_pool_preload`); a RETURN without an ARM drops what was loaded BEFORE the lent rows are mapped again
    (:func:`early_drop`). -> True = started. Never raises.

    Z1D84 (0a7a5f580c), episode 15: "HOST sent LEND" :55, "tier=5 LEND_ROOM ... ms=739.2" (v100b's residents gone at
    :56), "HOST sent ARM" :57 -- the 5090 runs one of today's forwards between the two orders -- then v100b "the stage layers were
    loaded BESIDE the ARM's other steps in 3148 ms", "stage compute 3149 | stage: acquire 2421", the host "ARM-WAIT: ... waited 2028 ms
    more for the V100 seats' answer"; "READY IN THE SEAM after 4883-5427 ms" in every episode of that cut (26|1|9|3|9: 1666-1777). The
    card stood idle for ~1.3 s with its bytes free and its layers known (the boot spec)."""
    try:
        if not lend_preload_on() or not arm_parallel_on():
            return False
        from flliper.srt import formhp_pf2b_order as OR
        from flliper.srt import formhp_pf2b_v100fixed as VF

        spec = _BOOT.get("spec")
        lay = spec.get("layers") if isinstance(spec, Mapping) else None
        if not lay or len(lay) != 2 or ing is None or form is None:
            return False
        if not VF.on() or not VF.episodic_on() or not hasattr(ing, "ingest_form") or not callable(getattr(ing, "alloc_stage_view", None)):
            return False
        l0, l1 = int(lay[0]), int(lay[1])
        card = str({int(v): k for k, v in OR.RANKS.items()}.get(int(spec.get("rank", -1)), "?"))
        lays = list(range(l0, l1))
        lib = ing.x
        with _EARLY_LOCK:
            stale = _EARLY.pop("pre", None)
        if stale is not None:                               # a LEND whose episode neither armed nor returned: its layers go first
            _early_drop_now(stale, dev, card, "a new LEND")
        keep = _keep_range(card, (l0, l1))
        extra = VF.episodic_layers(lib, lays, keep)
        if not extra or all(L in VF.held(lib) for L in lays):
            return False                                    # nothing this card builds per episode (the cut 26|1|9|3|9)
        pre = _layer_thread(ing, form, lays, dev, stream, card, -1, lib, extra, keep)
        with _EARLY_LOCK:
            _EARLY["pre"] = pre
        pre["thread"].start()
        return True
    except Exception as exc:  # noqa: BLE001 -- the ARM loads them, as before
        logger.info("FORMHP-PF2B-V100FIXED the stage layers are not loaded at the LEND (%s: %s) -- at the ARM, as before", type(exc).__name__,
                    str(exc)[:160])
        return False


def _early_drop_now(pre: Dict[str, Any], dev: Any, card: str, why: str) -> None:
    """(323) layers a LEND started and no ARM took over: the thread is waited for, the layers it built for the episode go back to the driver."""
    from flliper.srt import formhp_pf2b_v100fixed as VF

    try:
        th = pre.get("thread")
        if th is not None and th.is_alive():
            th.join()
        n = VF.drop_layers(pre["lib"], pre["extra"], dev)
        logger.info("%s card=%s: the stage layer(s) %s loaded at the LEND are dropped (%s; %.2f GiB back to the driver) -- no ARM took them over "
                    "(formhp-pf2b-v100lend-preload-1128)", VF.MARK, card, pre["extra"], why, n / float(1 << 30))
    except Exception as exc:  # noqa: BLE001 -- named: the bytes stay until the next END drops them
        logger.warning("%s card=%s: the stage layers loaded at the LEND could not be dropped (%s: %s)", VF.MARK, card, type(exc).__name__, str(exc)[:160])


def early_drop(dev: Any, why: str = "the RETURN came without an ARM") -> bool:
    """(323) Before a RETURN maps the lent rows again: what the LEND loaded and no ARM took over goes. -> True = something was dropped."""
    with _EARLY_LOCK:
        pre = _EARLY.pop("pre", None)
    if pre is None:
        return False
    _early_drop_now(pre, dev, "?", why)
    return True


def _drop_extra_fn(pre: Dict[str, Any], dev: Any, card: str, episode: int) -> Callable[[], None]:
    """(316) the END's drop of the episode's own layers for a build whose layers were loaded on a thread: the thread is waited for first."""
    def drop_extra() -> None:
        from flliper.srt import formhp_pf2b_v100fixed as VF

        th = pre.get("thread")
        if th is not None and th.is_alive():
            th.join()
        t0 = time.perf_counter()
        lib, extra = pre["lib"], pre["extra"]
        n = VF.drop_layers(lib, extra, dev)
        logger.info("%s card=%s episode=%d END: the episode's own stage layer(s) %s are dropped (%.2f GiB back to the driver in %.0f ms) -- %d "
                    "layer(s) %s stand on%s (formhp-pf2b-v100fixed-episodic-1126)", VF.MARK, card, int(episode), extra, n / float(1 << 30),
                    (time.perf_counter() - t0) * 1e3, len(VF.held(lib)), sorted(VF.held(lib)), VF.last_drop_note())

    return drop_extra


def lb_pool_routed(b: Any, rt: Any, layers: Sequence[int], dev: Any, *, episode: int = 0, card: str = "?",
                   pre: Optional[Dict[str, Any]] = None) -> Callable[..., None]:
    """formhp-pf2b-v100stage-1124 (145): the routed (expert) part of a LAYER-BOUND V100 stage -- plan the pool of ``layers`` on this card's
    arena, put the way back into the build's teardown, place it, and return ``routed_fn(layer, x, ids, w, out)`` = the sum of the library's
    call over the layer's views (formhp_pf2b_v100pool.whole). Measured at the member's boot (Z1C57 d1de0a6008, probe (143)): a whole
    layer 15.3 ms per 2048 rows on v100a (6 views), 22.1 ms on v100b (19 views).

    During the episode the pool layers' rows carry the stage layers' experts under their own numbers: the card answers NO window of today's
    path meanwhile (the episode's hold; nothing decodes in an episode). At the end every resident is back in its row and PROVEN
    (formhp_pf2b_v100pool.proof); a way back that fails or cannot be proven leaves an arena that differs from the host's tables -- this
    member must not compute another window with it: it ends by name (``FLLIPER_FORMHP_PF2B_V100_POOL_FATAL``=0: the error is only raised)."""
    from flliper.srt import formhp_pf2b_stagesvc as SS
    from flliper.srt import formhp_pf2b_v100pool as VO

    io = member_arena_io(rt)
    ing, form = getattr(io, "ing", None), getattr(io, "form", None)
    # formhp-pf2b-v100pool-1124 (158): the arena's OWN landing stream (OneCatArenaIO.stream: "the card made its own ... a swap stream that aliases
    # the round stream would queue every LAND behind the idle armed wait"), as every landing of the swap does -- not the calling thread's current
    # stream. The ARM thread's current stream is the LEGACY DEFAULT stream: every op on it synchronises with the context's other streams. Boot
    # probe Z1C64 (same calls, same stream): "landed 423 expert(s) = 1.09 GiB in 1798 ms (... records read 465 | rows written 1332 | waited for
    # the card 1 ms)" -- 0.82 GiB/s through the x16 link and 1.08 GiB/s through the x4 one (the slower link the faster: not the link), the wait
    # behind the batch 1 ms (the copies had run inside the calls), against 3.2 / 6.7 GB/s of the swap's own form landing on its stream
    # (formhp_arena_1cat land_run, measured 17.11.).
    lstream = getattr(io, "stream", None)
    if ing is None or form is None or not hasattr(ing, "ingest_form"):
        raise SS._ArmRefused(f"{SS.MARK} ARM step stage pool: this member has no arena io with a form store (the 1Cat swap data plane / "
                             "FLLIPER_FORMHP_FORMSTORE): the stage layers' experts cannot land")
    lib = ing.x
    from flliper.srt import formhp_pf2b_v100fixed as VF

    if VF.on() and callable(getattr(ing, "alloc_stage_view", None)):      # (an arena without field-shaped buffers -- the grouped form -- keeps the pool)
        # formhp-pf2b-v100fixed-1125 (190), the card holds its stage layers' experts whole and for good, in blocks of their own
        # beside the arena -- no pool, nothing placed or taken back at an episode, no row of the heat placement touched. Built at the first
        # ARM that names the layer; every later ARM finds it standing.
        # formhp-pf2b-v100fixed-episodic-1126 (248): a layer OUTSIDE the boot spec's cut (a cut changed in the running server, more layers on this
        # card for a long prompt) stands for THIS episode only -- its block is built here from the form ring and dropped at the END, BEFORE the
        # STOP word: the residents that yielded their slots for the episode (formhp_pf2b_v100yield) come home into those bytes. The way back is in
        # the teardown BEFORE the first block is built (a build that fails half-way is taken back by the build's release).
        if pre is not None:
            # (316) the layers were started beside the ARM's steps before this one: wait for them; their END drop stands in the teardown already
            th = pre["thread"]
            _tj = time.perf_counter()
            th.join()
            box = pre["box"]
            if box.get("exc") is not None:
                exc = box["exc"]
                if isinstance(exc, VF.FixedRefused):
                    raise SS._ArmRefused(f"{SS.MARK} ARM step fixed stage layers: {exc}") from exc
                raise exc
            fx = box["fx"]
            extra, _keep = pre["extra"], pre["keep"]
            logger.info("%s card=%s episode=%d: the stage layers were loaded BESIDE the ARM's other steps in %.0f ms (thread pf2b-v100-layers; this step "
                        "waited %.0f ms for them; %s=0 = behind them; formhp-pf2b-v100arm-parallel-1128)", VF.MARK, card, int(episode),
                        float(box.get("ms", 0.0)), (time.perf_counter() - _tj) * 1e3, ARM_PARALLEL_ENV)
            if extra:
                logger.info("%s card=%s episode=%d: layer(s) %s are outside the kept range %s -- built for THIS episode from the form store, dropped at its END "
                            "(%s=0 = they would stay for good)", VF.MARK, card, int(episode), extra, list(_keep or ()), VF.EPISODIC_ENV)

            def routed_pre(layer: int, x: Any, ids: Any, w: Any, out: Any) -> None:
                out.copy_(VF.whole(lib, fx[int(layer)], x, ids.to(torch.int32), w.to(torch.float32)).to(out.dtype))

            return routed_pre
        _spec = _BOOT.get("spec")
        _keep = _keep_range(card, (_spec or {}).get("layers") if isinstance(_spec, Mapping) else None)
        extra = VF.episodic_layers(lib, [int(x) for x in layers], _keep)
        if extra:
            def drop_extra() -> None:
                t0 = time.perf_counter()
                n = VF.drop_layers(lib, extra, dev)
                logger.info("%s card=%s episode=%d END: the episode's own stage layer(s) %s are dropped (%.2f GiB back to the driver in %.0f ms) -- %d "
                            "layer(s) %s stand on%s (formhp-pf2b-v100fixed-episodic-1126)", VF.MARK, card, int(episode), extra, n / float(1 << 30),
                            (time.perf_counter() - t0) * 1e3, len(VF.held(lib)), sorted(VF.held(lib)), VF.last_drop_note())

            b.teardown.append(drop_extra)
        try:
            fx = VF.ensure(ing, form, [int(x) for x in layers], dev, lstream, card=card, episode=int(episode))
        except VF.FixedRefused as exc:
            raise SS._ArmRefused(f"{SS.MARK} ARM step fixed stage layers: {exc}") from exc
        if extra:
            logger.info("%s card=%s episode=%d: layer(s) %s are outside the kept range %s -- built for THIS episode from the form store, dropped at its END "
                        "(%s=0 = they would stay for good)", VF.MARK, card, int(episode), extra, list(_keep or ()), VF.EPISODIC_ENV)

        def routed_fixed(layer: int, x: Any, ids: Any, w: Any, out: Any) -> None:
            out.copy_(VF.whole(lib, fx[int(layer)], x, ids.to(torch.int32), w.to(torch.float32)).to(out.dtype))

        return routed_fixed
    try:
        pl = VO.plan(ing.owner, ing.state, [int(x) for x in layers], n_experts=int(getattr(ing, "E", 0) or lib.g2l.shape[1]), has=form.has)
    except VO.PoolRefused as exc:
        raise SS._ArmRefused(f"{SS.MARK} ARM step stage pool: {exc}") from exc
    touched: List[int] = []

    def way_back() -> None:
        t0 = time.perf_counter()
        try:
            res = VO.back(pl, ing, form, dev, lstream, touched=touched)
            why = VO.proof(pl, ing)
            if why is not None:
                raise VO.PoolRefused(f"{VO.MARK}: {why}")
        except BaseException as exc:  # noqa: BLE001
            logger.error("%s card=%s episode=%d: the stage pool's way BACK failed (%s: %s) -- this card's arena differs from the host's tables; "
                         "the member ends (it must not answer another window with these rows; %s=0 = only raise)", VO.MARK, card, int(episode),
                         type(exc).__name__, str(exc)[:300], POOL_FATAL_ENV)
            if str(os.environ.get(POOL_FATAL_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off"):
                logging.shutdown()
                os._exit(87)
            raise
        logger.info("%s card=%s episode=%d BACK: %d resident(s) in their rows again in %.0f ms (%.0f ms in all; %s), proven by the slot lists",
                    VO.MARK, card, int(episode), int(res["restored"]), float(res["back_ms"]), (time.perf_counter() - t0) * 1e3,
                    VO.split_text(res.get("split")))

    b.teardown.append(way_back)          # BEFORE the first row moves: a placement that fails half-way is taken back by the build's release
    try:
        got = VO.place(pl, ing, form, dev, lstream, touched=touched)
    except VO.PoolRefused as exc:
        raise SS._ArmRefused(f"{SS.MARK} ARM step stage pool: {exc}") from exc
    rec = int(got["bytes"]) // max(1, len(pl.land))
    logger.info("%s card=%s episode=%d: %s | placed in %.0f ms (release of %d resident(s) %.0f ms, landing %.2f GiB %.0f ms = %.2f GiB/s: %s) "
                "-- the stage layers are computed on this card alone (no window to another card; formhp-pf2b-v100stage-1124)", VO.MARK, card,
                int(episode), pl.line(rec).replace(VO.MARK + " ", ""), float(got["release_ms"]) + float(got["land_ms"]), int(got["released"]),
                float(got["release_ms"]), int(got["bytes"]) / float(1 << 30), float(got["land_ms"]),
                int(got["bytes"]) / float(1 << 30) / max(1e-9, float(got["land_ms"]) / 1e3), VO.split_text(got.get("split")))

    def routed_fn(layer: int, x: Any, ids: Any, w: Any, out: Any) -> None:
        out.copy_(VO.whole(lib, pl, int(layer), x, ids.to(torch.int32), w.to(torch.float32)).to(out.dtype))

    return routed_fn


# =====================================================================================================================================
# The PURE CONNECTORS of the stage runner (formhp-prefill-pf2b-1111, step A). One code for host, 3080 and V100: ONE frame
# (``formhp_pf2b_stagesvc.WorkerStageService.build`` -> ``StageBuild.runner``), only the compute part comes from the card profile -- and the
# compute part is everything above this line. These are the ports of the old V100 half's pure functions (the template: formhp_v100_stage @
# a5c60e4a41^, deleted in S5a step 5) onto TODAY's types: ``formhp_pf2b_order.StageOrder`` / ``formhp_pf2b_regions.RegionPlan`` /
# ``formhp_pf2b_passes.PassBlocks``. Unlike the template there is no offer dict of HostRegion specs any more: every ``region`` field of the
# built dicts is a small NAMED reference -- ``{"route": [kind, src, dst, li], "side": "dst"|"src"}`` or ``{"credit": [kind, src, dst, li]}`` --
# that a later step (``build_stage``, not these functions) resolves over ``formhp_pf2b_boot.BootWindows.view(route, side)`` / ``credit_view(route)``.
# ``StageSpec.from_dict`` takes region fields as opaque dicts (it validates only the aux keys and the out-region presence, never HostRegion keys).
# =====================================================================================================================================


def card_kind(card: Any) -> str:
    """The card KIND of a stage card: the board name of ``formhp_pf2b_program.RANKS`` shortened to its family ("3080a" -> "3080", "v100a" ->
    "v100", "5090" stays). Derived from RANKS -- not from a fixed list of three ranks -- because the hand-off framing keys on the kind
    (:func:`framed_for`). Accepts a rank int or a name."""
    names = {int(v): str(k) for k, v in _PG.RANKS.items()}
    name = str(card)
    if name.lstrip("-").isdigit() and int(name) in names:
        name = names[int(name)]
    return re.sub(r"(?<=\d)[a-z]$", "", name)


def padded_index(order: Any, i: int) -> int:  # noqa: D401
    """K1: the PADDED link index of the order's segment cell ``i``. An order whose cells already carry the padding (an empty host segment in
    front) answers ``i``; an unpadded one ``i + pad_in`` (:func:`link_segments`) -- both give the same index."""
    card = {int(v): str(k) for k, v in _PG.RANKS.items()}
    bad = sorted({s.card_rank for s in order.segments if s.card_rank not in card})
    if bad:
        raise StageRefused(f"segment card rank(s) {bad} unknown ({sorted(card)})")
    segs = order.plan_segments()
    if segs and segs[0][0] == HOST_CARD and segs[0][1] == segs[0][2]:
        return int(i)
    _padded, pad_in = link_segments(segs)
    return int(i) + pad_in


def _route(rp: Any, kind: str, src: int, dst: int, li: int) -> Any:
    """The route of ``rp`` (a ``formhp_pf2b_regions.RegionPlan`` or its routes dict) for the key ``(kind, src, dst, li)``, the -1 segment cell
    as the fallback -- the same match the template's ``_route`` made over order.routes."""
    routes = getattr(rp, "routes", rp)
    for key in ((kind, int(src), int(dst), int(li)), (kind, int(src), int(dst), -1)):
        try:
            r = routes.get(key)
        except AttributeError:
            r = next((x for k, x in routes.items() if k == key), None)
        if r is not None:
            return r
    return None


V100_BLOCKCLOCK_ENV = "FLLIPER_FORMHP_PF2B_STAGE_DEVCLOCK"      # the switch of (205): one switch for the stage cards' clocks


def v100_blockclock_on() -> bool:
    return str(os.environ.get(V100_BLOCKCLOCK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def block_clock_line(blk: Any, tag: str, rank: Any, episode: Any, seq: Any, frame_local: int = 0, has_img: bool = False,
                     relay: int = 0, relay_in: int = 0) -> Optional[str]:
    """formhp-pf2b-v100clock-1125 (212): the V100 stage's own time a block, over EVERY block of a pass -- the stage's line said it for block 0
    only ('land_ms', 'ms_per_layer', 'handoff_ms'), where no credit wait is and the card behind it is idle.

    Z1D14 / Z1D16 (five cards): 'DEVCLOCK card=3080a ... waited for its input 241.8 | computed 230.0' -- behind a V100 a 3080 stage waits
    ~250 ms a block; the framed receive there is 0.1 ms with no re-read ('FRAME ... tiles=2791140 trailer_bad=0 reread=0 ...
    recv_kernel_ms ... mean 0.1'), the 5090's and the 3080s' framed send built locally or directly gives the same times ((207)); the V100
    'pass_ms=20157.78' for 40 blocks = 504 ms a block with 'ms_per_layer=21.49'. Five marks a block on the stage stream: waited for the
    arrival | received (frame check, meta) | computed | waited for the receiver's credit | sent (frame, fence, arrive) | the rest (aux,
    K/V). None without marks."""
    rows = [m for m in (blk or ()) if all(k in m for k in ("a", "b", "l", "s", "c"))]
    if not rows:
        return None
    tot = {"arrive": 0.0, "recv": 0.0, "compute": 0.0, "credit": 0.0, "send": 0.0, "rest": 0.0}
    n = 0
    kv = {"gather": 0.0, "credit": 0.0, "put": 0.0, "n": 0}
    for m in rows:
        if not all(e.query() for e in m.values()):
            continue
        arr, cre = m.get("arrived", m["a"]), m.get("credit", m["l"])
        tot["arrive"] += m["a"].elapsed_time(arr)
        tot["recv"] += arr.elapsed_time(m["b"])
        tot["compute"] += m["b"].elapsed_time(m["l"])
        tot["credit"] += m["l"].elapsed_time(cre)
        tot["send"] += cre.elapsed_time(m["s"])
        tot["rest"] += m["s"].elapsed_time(m["c"])
        if "kvg" in m and "kvw" in m:         # (254) the K/V send's own marks: where the rest of the block goes
            kv["gather"] += m["s"].elapsed_time(m["kvg"])
            kv["credit"] += m["kvg"].elapsed_time(m["kvw"])
            kv["put"] += m["kvw"].elapsed_time(m["c"])
            kv["n"] += 1
        n += 1
    if n == 0:
        return None
    kv_s = ""
    if kv["n"]:
        # formhp-pf2b-kvclock-1126 (254): Z1D49 (ba4ea04dd3) episode 3, the first cut with an attention layer on each V100: "BLOCK-CLOCK rank=4 ... computed
        # 54.2 | ... sent 100.1 | aux + K/V 226.5 = 439.2", rank 3 "aux + K/V 104.0" -- 2.2 MiB of K/V a block take longer than the layer; this names whether
        # the time is the gather on the card, the wait for the 5090's landing ring or the write itself
        kv_s = (f" -- of the aux + K/V ({int(kv['n'])} block(s) with a K/V send): aux + gather {kv['gather'] / kv['n']:.1f} | waited for the K/V link's credit "
                f"{kv['credit'] / kv['n']:.1f} | payload, fence, arrive {kv['put'] / kv['n']:.1f}")
    return (f"{tag} BLOCK-CLOCK rank={rank} episode={episode} pass={seq} blocks={n} of {len(blk)}: the stage's STREAM a block ms -- waited for "
            f"the arrival {tot['arrive'] / n:.1f} | received {tot['recv'] / n:.1f} | computed {tot['compute'] / n:.1f} | waited for the credit "
            f"{tot['credit'] / n:.1f} | sent {tot['send'] / n:.1f} | aux + K/V {tot['rest'] / n:.1f} = {sum(tot.values()) / n:.1f}{kv_s}; frame_local="
            f"{int(frame_local)} (sends framed on this card since the boot; image buffer {'held' if has_img else 'NONE'}) "
            f"relay={int(relay)} out / {int(relay_in)} in (hand-offs through the edge's pinned host block since the boot, (300)/(301)) "
            f"({V100_BLOCKCLOCK_ENV}=0 = no marks; formhp-pf2b-v100clock-1125)")


V100_FRAME_LOCAL_ENV = "FLLIPER_FORMHP_PF2B_V100_FRAME_LOCAL"


def v100_frame_local_on() -> bool:
    """(209) a V100 stage frames its hand-off on its own card and ships the frame as one copy (0 = tile by tile into the receiver's slot).
    Read at the ARM (the image buffer) and at every send.

    p2p-rest-1228: ON. (213b) had switched it off on 'sent 129.1' ms a block against 145-230 of the direct form (Z1D16 / Z1D17, 25.11.). Neither
    figure was the way's: every thread of the send kernel read the abort word in host memory over the bus, 2.7 million reads a block, until (302)
    put a copy of it on the card three days later (:meth:`CudaOps._gate_wide`). What is left is the frame, made in this card's memory, and one copy
    of its engine (:func:`formhp_pf2b_frame.engine_copy`)."""
    return str(os.environ.get(V100_FRAME_LOCAL_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def v100_engine_copy_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_V100_ENGINE_COPY`` (default ON, read at every send: also in the switch file): what a V100 stage sends unframed goes over by
    its copy engine; 0 = by the gated kernel, 16 bytes a store."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_V100_ENGINE_COPY", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def v100_relay_on() -> bool:
    """(300) ``FLLIPER_FORMHP_PF2B_V100_RELAY`` as this process reads it (default OFF, :func:`formhp_pf2b_relay.relay_on`): whether the stage keeps its
    image buffer for a relay send. WHETHER an edge relays both ends decide at the ARM (formhp_pf2b_relay.edge), not this switch."""
    from flliper.srt import formhp_pf2b_relay as _rl

    return _rl.relay_on()


def _link_base(region_ref: Any, offset: Any) -> int:
    """(203) Where a link starts inside the view its region reference resolves to: 0 for a ROUTE reference (the view IS the route's bytes),
    the stated offset for a whole window (a part window, a pre-S5a region spec)."""
    return 0 if isinstance(region_ref, Mapping) and "route" in region_ref else int(offset)


def _route_ref(kind: str, src: int, dst: int, li: int, side: str) -> Dict[str, Any]:
    """The named reference a ``region`` field becomes: the route's key plus the side THIS stage reads it from; the resolver is
    ``BootWindows.view(route, side)`` (``build_stage``, the later step)."""
    return {"route": [str(kind), int(src), int(dst), int(li)], "side": str(side)}


def _credit_ref(kind: str, src: int, dst: int, li: int) -> Dict[str, Any]:
    """The named reference of a CREDIT window: the hand-off route whose credit block is meant (``route.segment`` names it); the resolver is
    ``BootWindows.credit_view(route)``."""
    return {"credit": [str(kind), int(src), int(dst), int(li)]}


def make_view_callables(bw: Any, rp: Any, order: Any, me: int) -> Tuple[Callable[[Dict[str, Any]], Any], Callable[[int], Any]]:
    """B2: the two resolver callables the episode's ``BootStage.acquire`` installs on the stage. Every ``region`` field of a spec built here is a
    NAMED reference (step A); these turn a reference into the byte view over the REAL boot windows:

    * ``regions_fn(ref)``: ``{"route": [kind, src, dst, li], "side": ...}`` -> ``bw.view(route, side)`` of the rp route, ``{"credit": [kind, src,
      dst, li]}`` -> ``bw.credit_view(route)`` -- a missing route / a rank that is not an end of it is refused BY NAME;
    * ``windows_fn(n)``: this card's OWN hand window (the region of kind "hand" of rank ``me``; plan_regions lays the segment inboxes side by side
      in it). ``n`` must fit -- else a named ``StageRefused`` with both sizes. The returned object carries ``.t`` and, for ``V100Stage.open_windows``,
      ``.size`` and ``.reply``; the layout open_windows expects (credit bands from 0 in the credit region, inbox at the hand-in route's offset -- see
      spec_from_order B1a -- bulk lane at the end) is exactly what plan_regions / BootWindows stand for this card.
    """

    def _window_ref(ref: Dict[str, Any]) -> Any:
        k = ref.get("window")
        if not isinstance(k, (list, tuple)) or len(k) != 2:
            raise StageRefused(f"region reference {ref!r}: not a named window key")
        kind, rank = str(k[0]), int(k[1])
        if rank != int(me):
            raise StageRefused(f"region reference {ref!r}: a card resolves only ITS OWN part window (rank {me}, not {rank})")
        try:
            t = bw.window(kind, rank)
        except Exception as exc:  # noqa: BLE001 -- named, never a silent fallback
            raise StageRefused(f"card of rank {me} has no {kind} part window in this episode ({type(exc).__name__}: {exc})") from None
        return types.SimpleNamespace(t=t, size=int(t.numel()), reply={"window": [kind, rank]})

    def _unwrap_key(ref: Any) -> Tuple[Any, ...]:
        k = ref.get("route") if "route" in ref else ref.get("credit")
        if not isinstance(k, (list, tuple)) or len(k) != 4:
            raise StageRefused(f"region reference {ref!r}: not a named route/credit key")
        return (str(k[0]), int(k[1]), int(k[2]), int(k[3]))

    def regions_fn(ref: Dict[str, Any]) -> Any:
        if "window" in ref:
            return _window_ref(ref)
        key = _unwrap_key(ref)
        if "credit" in ref:
            # S2: the ref names the DATA route's direction (kind, src = the sender, dst = the receiver, li); the credit route is the shared code's own
            # (StageWire.sender / receiver): block = credit_index(kind, li) (K2 bands; "bulk" = BULK_BAND + li), written by the RECEIVER into the SENDER's region
            # -> this card sees its OWN block when it is the sender, its mapping of the sender's block when it is the receiver.
            kind, src, dst, li = key
            try:
                idx = int(_BT.bulk_credit_offset(li)) // int(_BT.CREDIT_STRIDE) if kind == "bulk" else int(credit_index(kind, li))
                W = max(int(getattr(bw, "tp_world", 0) or 0), int(getattr(rp, "world", 0) or 0))
                cr = _BT.credit_route_of(int(src), int(dst), idx, W)
                if int(me) not in (int(src), int(dst)):
                    raise StageRefused(f"region reference {ref!r}: rank {me} is neither end of the hand-off {src}->{dst}")
                t = bw.view(cr, "dst" if int(me) == int(src) else "src")
            except StageRefused:
                raise
            except Exception as exc:  # noqa: BLE001 -- named, never a guessed address
                raise StageRefused(f"region reference {ref!r}: credit block of {kind} li {li} ({src}->{dst}): {type(exc).__name__}: {exc}") from None
            return types.SimpleNamespace(t=t, size=int(t.numel()), reply={"credit": list(key)})
        r = _route(rp, *key)
        if r is None:
            raise StageRefused(f"region reference {ref!r}: no route {key} in this episode's region plan")
        t = bw.view(r, str(ref.get("side", "dst")))
        return types.SimpleNamespace(t=t, size=int(t.numel()), reply={"route": list(key)})

    def windows_fn(n: int) -> Any:
        try:
            t = bw.window("hand", int(me))
        except Exception as exc:  # noqa: BLE001 -- named, never a silent fallback: a card without its boot hand window cannot take the episode
            raise StageRefused(f"card of rank {me} has no hand window at boot ({type(exc).__name__}: {exc})") from None
        size = int(t.numel())
        if int(n) > size:
            raise StageRefused(f"episode needs {int(n)} B of window, this card's hand window holds {size} B -- refused by name")
        return types.SimpleNamespace(t=t, size=size, reply={"kind": "hand", "rank": int(me), "bytes": size})

    return regions_fn, windows_fn


def specs_from_order(order: Any, me: int, rp: Any, offer: Optional[Mapping[str, Any]] = None) -> List[StageSpec]:
    """ARM -> the StageSpecs of THIS card's segments (several allowed; each gets its own lane in segment order). The stage computes no address:
    offsets come from the region plan's routes (window-relative), and every window is a named reference the boot's ``BootWindows`` resolves. The
    layer kinds follow the layer family (``formhp_pf2b_exec._qsa_layers``; an offer's ``layer_kinds`` overrides); a request PREFIX is served
    through the state routes (STATE_IN / KV_IN) -- without one a prefix is refused."""
    off = dict(offer or {})
    return [_spec_of_segment(order, s, int(me), rp, off) for s in order.mine(me)]


def spec_from_order(order: Any, me: int, rp: Any, *, offer: Optional[Mapping[str, Any]] = None) -> StageSpec:
    """The FIRST own segment's spec (for callers that serve one); None when this card holds no segment."""
    sp = specs_from_order(order, me, rp, offer)
    return sp[0] if sp else None


def _spec_of_segment(order: Any, s: Any, me: int, rp: Any, offer: Mapping[str, Any]) -> StageSpec:
    """One segment -> its StageSpec (the template's ``_spec_of_segment`` on today's types; see ``specs_from_order``)."""
    return StageSpec.from_dict(spec_dict_of_segment(order, s, me, rp, offer))


def spec_dict_of_segment(order: Any, s: Any, me: int, rp: Any, offer: Mapping[str, Any]) -> Dict[str, Any]:
    """One segment -> the spec DICT ``StageSpec.from_dict`` reads (JSON-able: ints, bools, strings, lists, named region references -- no addresses).
    pf2bspec-b2-1113: split out of ``_spec_of_segment`` so the host can send the SAME dict as the boot spec in the handshake offer
    (formhp_pf2b_bootspec) -- the boot capture and every episode's ARM build the stage's spec by one code."""
    li = padded_index(order, s.idx)
    names = {int(v): str(k) for k, v in _PG.RANKS.items()}
    if s.src_rank not in names or s.dst_rank not in names:
        raise StageRefused(f"segment {s.idx}: neighbour rank {s.src_rank} / {s.dst_rank} unknown ({sorted(names)})")
    host = int(order.segments[0].src_rank)          # order_from_plan: the first segment's input comes from the host
    rin = _route(rp, "hand", s.src_rank, me, li)
    if rin is None:
        raise StageRefused(f"hand-in route ('hand', {s.src_rank}, {me}, {li}) into this card's window missing")
    rout = _route(rp, "hand", me, s.dst_rank, li + 1)
    if rout is None:
        raise StageRefused(f"hand-out route ('hand', {me}, {s.dst_rank}, {li + 1}) missing")
    kinds_all = offer.get("layer_kinds")
    if kinds_all:
        kinds = [str(kinds_all[l]) for l in range(s.l0, s.l1)]
    else:
        fam = _EX._qsa_layers(max(bb for _c, _a, bb in order.plan_segments()))
        kinds = ["qsa" if fam[l] else "gdn" for l in range(s.l0, s.l1)]
    # The pages, the RoPE table and the KV_IN buffer are sized after the EPISODE END (prefix0 + rest_tokens) -- the planner's prefix_end -- and nothing else.
    # An ARM without the length cell (rest_tokens 0, an old host) keeps max_ctx as the only length it was told.
    if not int(order.rest_tokens) and "qsa" in kinds:
        raise StageRefused("QSA layers here but the ARM carries no episode length (rest_tokens 0): the pages, the RoPE table and the KV_IN buffer would be sized after the "
                           f"host's pool size (max_ctx {int(order.max_ctx)}) instead of the episode end -- refused by name")
    ntok = max(int(order.rest_tokens) + int(order.prefix0), 1) if int(order.rest_tokens) else max(int(order.max_ctx), int(order.prefix0), 1)
    W = int(order.width)
    shapes = [[W, n] for n in range(1, shape_requests(int(order.max_reqs)) + 1)]
    tail = (int(order.rest_tokens) % W) // 4 * 4 if order.rest_tokens else 0      # the episode's tail width captured at ARM
    if tail and lb_blocks_padded():
        # formhp-pf2b-v100stage-1124 (160): in the layer-bound form a pass's narrow last block arrives PADDED to the width (one scratch segment behind
        # its real rows: formhp_pf2b_passes._pad_block, as the 3080 stage takes it -- stagesvc (30)), so no graph of a tail width is ever run -- and none
        # may be captured at run time. Z1C68 (a4112dd6a9), the first ARM past the windows ((159)), both V100: "ARM refused: ...
        # StageRefused: graph capture for width 384 nreq 1 at run time is FORBIDDEN (graphs are recorded at boot only; the boot
        # capture did not cover this shape)". The boot capture holds the width with 1-4 requests ("GAP layer 36 width 2048 nreq 1..4").
        tail = 0
    if tail:
        shapes += [[tail, n] for n in range(1, min(int(order.max_reqs), tail) + 1)]
    d: Dict[str, Any] = dict(
        schema=SCHEMA, version=VERSION, episode=order.episode, rank=int(me), card=card_kind(me), layers=[s.l0, s.l1],
        kinds=kinds, shapes=shapes, reqs=[[r, 0, ntok] for r in range(int(order.max_reqs))], max_seq=ntok,
        rope_theta=float(offer.get("rope_theta", 1.0e7)), purpose="serve", moe="owners", weights="bulk", li=li, inbox_offset=int(rin.offset),
        # B1a: the inbox sits AT the hand-in route's offset inside THIS card's window -- plan_regions lays the card's hand inboxes side by side
        # from 0 (formhp_pf2b_regions "stage hand-offs"), the credit bands are their OWN region (boot capacity_specs "credit"), so the window-
        # relative offset of rin IS the inbox position in the window windows_fn hands out. Verified against BootWindows.view + credit_route_of.
        ple_layers=list(offer.get("ple_layers", [1])), input_embed=bool(s.src_rank == host and s.idx == 0),
        bulk_lane_at_end=int(offer.get("window_bytes", 0) or 0) > 0,
        inbox=dict(layout=dict(width=W, depth=order.depth, framed=bool(rin.framed)), peer=card_kind(s.src_rank),
                   salt=frame_salt(li, s.src_rank), region=_credit_ref("hand", s.src_rank, me, li), offset=0),   # S2: block-relative, ref = the credit BLOCK
        out=dict(layout=dict(width=W, depth=order.depth, framed=bool(rout.framed)), peer=card_kind(s.dst_rank),
                 salt=frame_salt(li + 1, me), region=_route_ref("hand", me, s.dst_rank, li + 1, "src"),
                 offset=int(rout.offset), last=s.dst_rank == host and s.idx == len(order.segments) - 1),
        bulk_credit=dict(offer.get("bulk_credit")) if offer.get("bulk_credit") else
        {"region": _credit_ref("bulk", host, me, li), "offset": 0},       # S2: BULK_BAND + li block, words at 4 * k from the block start
        qsa=dict(text_only=order.qsa_text_only, rope_stage1_max=int(order.rope_stage1_max or 0), rope_stage=max(1, int(getattr(order, "rope_stage", 1) or 1)),
                 rope_inv=[float(x) for x in (getattr(order, "rope_inv", ()) or ())], rope_mscale=float(getattr(order, "rope_mscale", 1.0) or 1.0)),
        prefix0=int(order.prefix0),
        rest_tokens=int(order.rest_tokens))
    if offer.get("model"):
        d["model"] = {str(k): v for k, v in dict(offer["model"]).items()}      # (268) the host's model facts (the GDN gate): boot spec = episode spec
    attn = any(k == "qsa" for k in kinds)
    gdn = any(k == "gdn" for k in kinds)
    rk = _route(rp, "kv", me, host, li)
    if attn:
        if rk is None:
            raise StageRefused(f"QSA layers here but no KV_OUT route ('kv', {me}, {host}, {li})")
        d["kv_link"] = dict(region=_route_ref("kv", me, host, li, "src"), offset=int(rk.offset), nbytes=int(rk.nbytes), framed=bool(rk.framed), depth=int(getattr(rk, "depth", 2) or 2),      # (255)
                            salt=frame_salt(li, me))
    rso = _route(rp, "state", me, host, li)
    if gdn:
        if rso is None:
            raise StageRefused(f"GDN layers here but no STATE_OUT route ('state', {me}, {host}, {li})")
        d["state_out_link"] = dict(region=_route_ref("state", me, host, li, "src"), offset=int(rso.offset), nbytes=int(rso.nbytes),
                                   framed=bool(rso.framed), salt=frame_salt(li, me))
    rsi = _route(rp, "state", host, me, li)
    if rsi is not None:
        d["state_in_link"] = dict(offset=int(rsi.offset), nbytes=int(rsi.nbytes), framed=bool(rsi.framed), salt=frame_salt(li, host),
                                  credit_region=_credit_ref("state", host, me, li),
                                  window={"window": ["state", int(me)]})          # (202) the card's own state part: where the route lies
    elif int(order.prefix0) > 0 and (attn or gdn):
        raise StageRefused(f"the episode starts with a prefix of {order.prefix0} tokens, but no STATE_IN / KV_IN route ('state', {host}, {me}, {li}) "
                           "-- refused instead of computing with a zero state")
    if order.aux:
        # capture layers inside this segment: the ARM's offer names them; without an offer every layer of the segment is a capture candidate
        # (the plan's aux ring is laid for exactly the segments holding a capture layer, see formhp_pf2b_regions "aux")
        dl = offer.get("dflash_layers")
        aux_layers = [int(x) for x in (dl if dl is not None else range(s.l0, s.l1)) if s.l0 <= int(x) < s.l1]
        if aux_layers:
            ra = _route(rp, "aux", me, host, li)
            if ra is None:
                raise StageRefused(f"aux on and capture layer(s) {aux_layers} here, but no aux route ('aux', {me}, {host}, {li})")
            d["aux"] = dict(layers=aux_layers, region=_route_ref("aux", me, host, li, "src"), offset=int(ra.offset), nbytes=int(ra.nbytes),
                            framed=bool(ra.framed), depth=int(getattr(ra, "depth", 2) or 2), salt=aux_salt(li, me))      # (312) the aux route carries its depth, as the kv route (255)
    # S2 (review to 02ce9066af): the credit words of the card's OUTGOING links live in the card's OWN credit blocks (the credit region of the boot, BootWindows
    # .credit_view), one 64 B block per (kind, li): named here, resolved by make_view_callables; every flag sits at consumed_flag(k) from the block start.
    cw: Dict[str, Any] = {"hand_out": _credit_ref("hand", me, s.dst_rank, li + 1)}
    if "kv_link" in d:
        cw["kv"] = _credit_ref("kv", me, host, li)
    if "state_out_link" in d:
        cw["state_out"] = _credit_ref("state", me, host, li)
    if "aux" in d:
        cw["aux"] = _credit_ref("aux", me, host, li)
    d["credit_wait"] = cw
    d["bulk_window"] = {"window": ["bulk", int(me)]}          # S4: the lane is the card's own bulk part (one lane per V100 segment), not the tail of the hand window
    return d


def manifest_from_pb(pb: Any, stage: "V100Stage") -> Manifest:
    """PassBlocks (the GO's manifest, F1) -> the Manifest of the pass. Output rows: a LAST stage sends only the logit rows of its blocks."""
    blocks = tuple(pb.blocks)
    if not blocks:
        raise StageRefused(f"pass {getattr(pb, 'pass_no', '?')}: no blocks (the manifest is required, F1)")
    last = bool(stage.spec.out is not None and stage.spec.out.last)
    lr = getattr(pb, "logit_rows", None) or {}
    outs = tuple((tuple(r for _o, r in lr.get(b.seq, ())) if last else None) for b in blocks)
    stage._pass_ctr = getattr(stage, "_pass_ctr", 0) + 1
    flags = F_LAST_OF_EPISODE if getattr(pb, "last", False) else 0
    return Manifest(seq=stage._pass_ctr, episode=stage.spec.episode, flags=flags, blocks=blocks, out_rows=outs)


class OneCatRunner:
    """The ``StageBuild.runner`` of a card whose profile computes with this module: what ``WorkerStageService._run_pass_body`` calls per pass.
    The R1 checkpoint (the host's END at a micro-batch edge) and the exception style follow ``formhp_pf2b_stagesvc._RealStage.run``: a part that
    raises is passed through (the frame names it), nothing is swallowed."""

    def __init__(self, bs: BootStage, stage: V100Stage):
        self.bs, self.stage = bs, stage
        self.should_stop: Optional[Callable[[], bool]] = None      # set per pass by the frame (``WorkerStageService._end_seen``)
        self._bulk_landed = False                                  # one runner per episode (build_stage makes it): the weights land before its first pass
        # Review F2 (12.11.): the frame's effect line (stagesvc._end_teardown) reads ``runner.clock`` at EVERY end -- the runner had none, so the teardown raised
        # and the A11 path never reached _release_lent. Same keys as the 3080 stage runner's clock; this stage's wait / send run inside the stage's own events (not split
        # here), so wait_ms / send_ms stay 0 and compute_ms is the pass wall time; the counters are the stage's own where it has them.
        self.clock: Dict[str, Any] = {"wait_ms": 0.0, "compute_ms": 0.0, "send_ms": 0.0, "kv_out": 0, "state_out": 0, "state_in": 0, "aux_out": 0}

    def run(self, pb: Any, reqs: Any = None) -> str:
        """One stage pass over the PassBlocks: manifest -> begin -> per block (checkpoint, queue) -> end -> drain the stage stream -> finish."""
        t0 = time.perf_counter()
        try:
            return self._run(pb, reqs)
        finally:
            self.clock["compute_ms"] += (time.perf_counter() - t0) * 1e3

    def start_bulk_landing(self) -> bool:
        """formhp-pf2b-v100stage-1124 (162): the dense weights are taken off the bulk lane FROM THE ARM ON, on a thread of its own -- not at the
        first pass. True = a landing thread was started.

        ``_run`` landed them "BEFORE the first pass of the episode": right for the form whose host queues the weight jobs behind the ARM's ack and
        sends GO at once. The layer-bound host waits for its weight jobs to FINISH before it becomes READY (the swap's ``v100w`` jobs): its
        stream stood in the lane's credit wait behind the second chunk, the card waited for a pass that could not come. Z1C69 (210118c2e4),
        the first episode whose V100 stages ARMED ("PF2B-V100POOL card=v100a episode=1: stage layers [36, 37, 38]: 1290 expert(s)
        ... placed in 4619 ms", "ARMED segments=[(3, 36, 39)]"): "PF2B-V100W card=v100a episode=1 layers=[36,39) ... bytes=465855744
        chunks=28", then nothing; "FORWARD-HANG ... 30.0s"; five minutes later the host's scheduler thread (py-spy) in tier_map_digest <-
        host_send <- _send_end <- refuse <- advance -- the placement's deadline had refused the episode and the END's digest read the tier tables
        behind the same blocked stream. The landing only queues waits, frame receives and credits on the stage stream and waits for their one
        event; the first pass joins the thread (the weights stand before its first block, as before)."""
        st = self.stage
        sp = getattr(st, "spec", None)     # read for the lines below only: a stage without one still lands (test_162 was red on the line since (194))
        # formhp-pf2b-v100stage-1125 (194): the landing SAYS what it does. Z1C92 (543b7bc8ea), both V100 "ARMED", the host
        # "PF2B-V100W card=v100a episode=1 ... chunks=28" -- then 90 s nothing and "refused: layer-bound: phase v100w not finished"; py-spy of
        # the members 5 min later: no landing thread, no line of it in the D log (it had ended -- landed or failed -- unseen: its error was
        # kept for a first pass that never came).
        if not st.bulk_bytes or self._bulk_landed or getattr(self, "_bulk_thread", None) is not None:
            logger.info("%s BULK landing NOT started rank=%s episode=%s: %s", LINE, getattr(sp, "rank", "?"), getattr(sp, "episode", "?"),
                        "the stage has no bulk payload (bulk_bytes=0)" if not st.bulk_bytes else
                        "the weights stand already" if self._bulk_landed else "a landing thread runs")
            return False
        import threading

        self._bulk_error: Optional[BaseException] = None
        chunks = -(-int(st.bulk_bytes) // BULK_CHUNK)
        logger.info("%s BULK landing STARTED rank=%s episode=%s: %d B in %d chunk(s), lane offset %d of the %s window, credit %s (thread "
                    "pf2b-v100-bulk, from the ARM on)", LINE, getattr(sp, "rank", "?"), getattr(sp, "episode", "?"), int(st.bulk_bytes), chunks,
                    int(getattr(st, "bulk_off", -1)), "bulk part's" if getattr(st, "bulk_win", None) is not None else "inbox",
                    dict(sp.bulk_credit) if isinstance(getattr(sp, "bulk_credit", None), Mapping) else getattr(sp, "bulk_credit", None))

        def work() -> None:
            t0 = time.perf_counter()
            try:
                # (195) this thread's raw driver calls (the frame module's load, its kernels' launches, the stream ops) need the card's
                # context current HERE: Z1C94 "BULK landing FAILED ... PF2B-FRAME: cuModuleLoadData 201" on both V100
                from flliper.srt import formhp_pf2b_frame as _FRc

                how = _FRc.ensure_thread_context(getattr(getattr(st, "dev", None), "index", None))
                if how:
                    logger.info("%s BULK landing thread rank=%s: CUDA context %s", LINE, getattr(sp, "rank", "?"), how)
                st.land_bulk()
                self._bulk_landed = True
                logger.info("%s BULK LANDED rank=%s episode=%s: %d chunk(s) in %.0f ms", LINE, getattr(sp, "rank", "?"),
                            getattr(sp, "episode", "?"), chunks, (time.perf_counter() - t0) * 1e3)
            except BaseException as exc:  # noqa: BLE001 -- raised by the first pass (named there), or named by join_bulk at the teardown
                self._bulk_error = exc
                try:
                    ws = st.ops.wait_status()
                except Exception:  # noqa: BLE001
                    ws = "?"
                logger.error("%s BULK landing FAILED rank=%s episode=%s after %.0f ms: %s: %s (wait status %s; lane stats %s) -- the host's "
                             "weight job cannot finish, its episode is refused there by its deadline", LINE, getattr(sp, "rank", "?"),
                             getattr(sp, "episode", "?"), (time.perf_counter() - t0) * 1e3, type(exc).__name__, str(exc)[:300], ws,
                             dict(getattr(getattr(st, "bulk_stats_obj", None), "c", {}) or {}))

        self._bulk_thread = threading.Thread(target=work, name="pf2b-v100-bulk", daemon=True)
        self._bulk_thread.start()
        return True

    def abort_waits(self) -> int:
        """formhp-pf2b-abortclose-1126 (283): the episode ended INSIDE a pass (formhp_pf2b_stagesvc._end2_close_body) -- the gate's abort word is
        set: every wait kernel queued on the stage stream returns at once (status 2), no later kernel of the ended pass writes ("M1"). Without
        it the teardown's stream sync sat out the wait's cap: Z1D66 "STOP card=v100b ... teardown 30561" (CudaOps.wait_s = 30 s;
        431-489 ms in every normal episode), and every card that waits for this card's STOP waited with it. The next episode's start puts the
        gate back ((198) ``_ops_new_episode``: "OPS RESET ... abort"). -> 1 when the word was set. Never raises."""
        ab = getattr(getattr(self.stage, "ops", None), "request_abort", None)
        if not callable(ab):
            return 0
        try:
            ab()
        except Exception:  # noqa: BLE001 -- a release never raises
            return 0
        self.aborted = int(getattr(self, "aborted", 0)) + 1
        return 1

    def landing_pending(self) -> bool:
        """formhp-pf2b-landabort-1128 (309): the landing thread the ARM started still runs (the weights do not stand: no pass of this episode
        can have run -- ``_run`` joins it first). The close of an episode that ends in this state ends the landing's device waits by the
        abort word (formhp_pf2b_stagesvc._end2_close_body) instead of sitting out their 30-s cap."""
        t = getattr(self, "_bulk_thread", None)
        return bool(t is not None and t.is_alive() and not getattr(self, "_bulk_landed", False))

    def join_bulk(self, timeout_s: Optional[float] = None) -> None:
        """(162) Wait for the landing thread (the first pass: without a bound -- the lane's own waits are bounded; the teardown: briefly)."""
        t = getattr(self, "_bulk_thread", None)
        if t is None:
            return
        t.join(timeout_s)
        if not t.is_alive():
            self._bulk_thread = None

    def _run(self, pb: Any, reqs: Any = None) -> str:
        st = self.stage
        if getattr(self, "_bulk_thread", None) is not None:          # (162) the landing the ARM started
            self.join_bulk()
            err, self._bulk_error = getattr(self, "_bulk_error", None), None
            if err is not None:
                raise err
        if st.bulk_bytes and not self._bulk_landed:
            # the dense weights stream through the bulk lane once per episode (the host starts the jobs after ARM's ack; GO comes after they are queued):
            # land them BEFORE the first pass of the episode (blocks until the chunks arrive, the lane's own waits are bounded)
            st.land_bulk()
            self._bulk_landed = True
        man = manifest_from_pb(pb, st)
        ctx = st.begin_pass(man)
        for blk, outs in zip(man.blocks, man.out_rows):
            chk = self.should_stop
            if chk is not None and chk():             # R1 checkpoint (micro-batch edge): the host ended the episode
                from flliper.srt import formhp_pf2b_stagesvc as SS      # lazy: stagesvc reaches this module over the profile
                raise SS._PassEnded(f"{SS.MARK}: the host ended the episode")
            st.queue_block(ctx, blk, outs)
        tk = st.end_pass(ctx)
        ev = getattr(tk, "ev_end", None)
        if ev is not None and hasattr(ev, "synchronize"):           # wait on the stage stream before reading the counters (the CPU fake's is a no-op)
            ev.synchronize()
        return st.finish_pass(tk)
