# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-FORMAT (D4-M1, formhp-mtpfmt-1104): the MTP drafter of the Form B host in Basalt's formats.

On requantising a drafter
 (the MAIN model keeps its checkpoint weights);
 -> the drafter Basalt ships is taken over, our own quantisation is the fallback.

WHAT. ``FLLIPER_FORMHP_MTP_FORMAT`` (read only on the Form B host while it builds its MTP draft, drafter=mtp):

=========  ==================================================  =======================================================  ==============
format     routed experts (512 x [1280x2560 | 2560x640])        projections (Basalt ``MTP_Q8`` set)                       MTP layer VRAM
=========  ==================================================  =======================================================  ==============
``q2q8``   Basalt Q2_0: blocks of 64, fp16 d, codes {-1,0,1,2}   Q8_0 (ggml: blocks of 32, fp16 d, int8)                  see MTP_BYTES
           (DEFAULT)                                             source ``FLLIPER_FORMHP_MTP_DENSE`` (below)
``nvfp4``  NVFP4 W4A16 (ModelOpt recipe, the main experts'       BF16 as the checkpoint ships them                         (fallback)
           Marlin path, ``nvfp4_online`` loader)
``ckpt``   as the checkpoint ships them: FP8 in 128 x 128       BF16 as the checkpoint ships them                         nvidia: 2.513 GiB
           blocks (nvidia/...-NVFP4), BF16 (dealignai: 4.856 GiB)
=========  ==================================================  =======================================================  ==============

``bf16`` was ``ckpt``'s name until qwen-mtp-1224 (right for the first checkpoint, wrong for nvidia's: its MTP experts are FP8); it is still
accepted and means the same.

``FLLIPER_FORMHP_MTP_DENSE`` (q2q8 only): ``basalt_tuned`` (DEFAULT) = Basalt's self-distilled ``mtp/dense`` section (sha256 dfe18647...,
"self-distilled on IQ3_S output", every tensor but the indexer re-tuned) read from ``FLLIPER_FORMHP_MTP_BASALT_DIR``; ``basalt_orig`` = the
``mtp/dense`` of the Q8_0 / UD packs (c724dc0b..., Basalt's Q8_0 of the ORIGINAL BF16 MTP); ``own`` = our own Q8_0 of OUR checkpoint's MTP dense
(the dealignai abliteration changed ``mtp.layers.0.self_attn.o_proj``, rel. Frobenius 12.7 %, the other 30 MTP tensors are bit-identical to
Basalt's BF16 source). A missing / mismatching Basalt file falls back to ``own`` BY NAME.

The routed experts are quantised here from OUR checkpoint's BF16 experts with the bit-exact port of Basalt's ``q2_0``
(tools/convert/model_sections.py:360-384 @ bbf2f5bb, MIT, Copyright (c) 2026 Jesus Gulfo): our experts are bit-identical to Basalt's BF16 source
(sha256 of ``mtp.layers.0.mlp.experts.gate_up_proj`` / ``down_proj``), so the result equals Basalt's ``mtp/experts`` section
(sha256 09398406...) -- pinned by a test against the downloaded file when it is present.

Numerics are the DRAFTER's only: every emitted token is decided by the exact verify of the target (Basalt mtp.hpp:12-13: "a trade of
exactness for simplicity that only affects DRAFT quality, never the output").

This module is torch/numpy only and device-free: the quantisers, dequantisers, Basalt's section readers, the exact byte accounting and the arm
(the construction seams in ``layers/linear.py`` and ``FusedMoE.__init__`` call :func:`linear_method` / :func:`moe_method` while armed).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-MTP-FORMAT"
ENV_FORMAT = "FLLIPER_FORMHP_MTP_FORMAT"
ENV_DENSE = "FLLIPER_FORMHP_MTP_DENSE"
ENV_DIR = "FLLIPER_FORMHP_MTP_BASALT_DIR"
ENV_EXPERTS = "FLLIPER_FORMHP_MTP_EXPERTS"
EXPERT_SOURCES = ("basalt", "own")
DEFAULT_EXPERTS = "basalt"
FORMATS = ("q2q8", "nvfp4", "ckpt")
#: names a start command may still carry -> the format they mean (qwen-mtp-1224)
OLD_NAMES = {"bf16": "ckpt"}
DEFAULT_FORMAT = "q2q8"
DENSE_SOURCES = ("basalt_tuned", "basalt_orig", "own")
DEFAULT_DENSE = "basalt_tuned"
#: where the downloaded Basalt drafter sections lie unless :data:`ENV_DIR` says it (Hugging Face: jesdga/Qwen3.8-Flash-Next-Basalt @ 21b8357, convert/mtp/rt/*)
DEFAULT_BASALT_DIR = os.environ.get("FLLIPER_MODELS_DIR", "/models") + "/Qwen3.8-Flash-Next-Basalt"

#: the sha256 of the sections (identical in every official pack of 21b8357; read from the 64 KiB pack headers)
BASALT_SHA256 = {
    "experts": "09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f",
    "dense_tuned": "dfe18647e0c95d05302907be88f021590119645a1567fcd770c8d309df852d75",
    "dense_orig": "c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a",
    "draft_vocab": "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91",
    "dense_index": "991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd",
}
BASALT_FILES = {
    "experts": "convert/mtp/rt/experts.bin",
    "dense_tuned": "convert/mtp/rt/dense.bin",
    "dense_orig": "convert/mtp/rt/dense-original.bin",
    "dense_index": "convert/mtp/rt/dense.txt",
    "draft_vocab": "convert/mtp/rt/draft_vocab.bin",
}

# ------------------------------------------------------------------------------------------------------------------- geometry
MTP_H, MTP_FF, MTP_NE = 2560, 640, 512
Q2_BLOCK, Q2_BYTES = 64, 18
Q8_BLOCK, Q8_BYTES = 32, 34
NVFP4_GROUP = 16
#: Basalt's Q8_0 set of the drafter (model_sections.py:352-356), as short names (``mtp.`` and ``layers.0.`` stripped)
MTP_Q8 = frozenset({
    "fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight", "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
})
EXPERT_TENSORS = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")
#: the dealignai (= Qwen) MTP layer as shipped: 31 BF16 tensors (mtp-inventory.md of Basalt's convert/, our safetensors headers)
BF16_MTP_BYTES = 5214301696


def short_name(name: str) -> str:
    """``mtp.layers.0.self_attn.q_proj.weight`` -> ``self_attn.q_proj.weight`` (Basalt's dense.index names)."""
    s = name[len("mtp."):] if name.startswith("mtp.") else name
    return s[len("layers.0."):] if s.startswith("layers.0.") else s


# ------------------------------------------------------------------------------------------------------------------- switches
def parse_format(raw: Optional[str]) -> str:
    v = str(raw if raw is not None else DEFAULT_FORMAT).strip().lower() or DEFAULT_FORMAT
    v = OLD_NAMES.get(v, v)
    if v not in FORMATS:
        raise ValueError(f"{ENV_FORMAT}={raw!r} is not one of {FORMATS} (a typo must not silently measure another drafter)")
    return v


def parse_dense(raw: Optional[str]) -> str:
    v = str(raw if raw is not None else DEFAULT_DENSE).strip().lower() or DEFAULT_DENSE
    if v not in DENSE_SOURCES:
        raise ValueError(f"{ENV_DENSE}={raw!r} is not one of {DENSE_SOURCES}")
    return v


def parse_experts(raw: Optional[str]) -> str:
    v = str(raw if raw is not None else DEFAULT_EXPERTS).strip().lower() or DEFAULT_EXPERTS
    if v not in EXPERT_SOURCES:
        raise ValueError(f"{ENV_EXPERTS}={raw!r} is not one of {EXPERT_SOURCES}")
    return v


#: nemochonk-1219 (d1): Basalt's sections are the drafter of ONE model -- the MTP head of Qwen3.8-Flash-Next (hidden MTP_H, a vocabulary of
#: BASALT_VOCAB ids; dense / experts are tensors of that head, draft_vocab is a list of its token ids). The switches' defaults
#: (``basalt_tuned`` / ``basalt`` / the folder) ASKED every model for them: a Mistral boot (hidden 3072, 262 144 ids) logged two WARNING
#: lines and ``requested_dense=basalt_tuned refused requested_experts=basalt refused`` about files that cannot be its own, and its draft
#: head had no vocabulary list at all (boot 19.12.). The default now follows the model: a drafter of another geometry asks for
#: ``own`` (no line of refusal -- nothing was refused); a Flash-Next boot whose folder is missing is refused by name exactly as before,
#: and so is ANY model whose start command names a Basalt source itself.
BASALT_VOCAB = 248320


def basalt_fits(hidden: Optional[int] = None, vocab: Optional[int] = None) -> bool:
    """Can Basalt's sections be this model's? ``hidden`` / ``vocab`` of the loaded model (None = unknown: yes, the question of before)."""
    if hidden is not None and int(hidden) != MTP_H:
        return False
    if vocab is not None and int(vocab) != BASALT_VOCAB:
        return False
    return True


def current_experts(fits: Optional[bool] = None) -> str:
    """``fits`` = :func:`basalt_fits` of the loaded model (None = not asked: the switch's own default)."""
    from flliper.srt.environ import envs

    if fits is False and not envs.FLLIPER_FORMHP_MTP_EXPERTS.is_set():
        return "own"
    return parse_experts(envs.FLLIPER_FORMHP_MTP_EXPERTS.get())


def basalt_experts_path(root: Optional[str] = None, verify: bool = True) -> str:
    """Basalt's ``mtp/experts`` section (Q2_0, 512 blobs): the path when it is there and hashes to the section, else raises by name."""
    root = root or basalt_dir()
    path = os.path.join(root, BASALT_FILES["experts"])
    if os.path.getsize(path) != MTP_NE * EXPERT_BLOB_BYTES:
        raise ValueError(f"{MARK}: {path} is {os.path.getsize(path)} B, expected {MTP_NE * EXPERT_BLOB_BYTES}")
    if verify:
        got = sha256_of(path)
        if got != BASALT_SHA256["experts"]:
            raise ValueError(f"{MARK}: {path} sha256 {got[:16]}... != {BASALT_SHA256['experts'][:16]}...")
    return path


def experts_decision(fmt: str, experts_src: str, ckpt_experts_bf16: bool, basalt_ok: bool) -> str:
    """ONE decision for the planner and the loader (review M1 blocker 2): which routed experts the drafter holds.
    'basalt' = Basalt's Q2_0 section; 'own_q2' / 'own_nvfp4' = our conversion of the checkpoint's BF16 experts; 'shipped' = as the
    checkpoint ships them (fmt ckpt). A checkpoint whose MTP experts are already quantised (nvidia/...-NVFP4: FP8 blocks) and no Basalt
    section for q2q8, or nvfp4 on such a checkpoint, is REFUSED by name -- never loaded as FP8 while the plan books Q2_0."""
    if OLD_NAMES.get(fmt, fmt) == "ckpt":
        return "shipped"
    if fmt == "q2q8" and experts_src == "basalt" and basalt_ok:
        return "basalt"
    if ckpt_experts_bf16:
        return "own_q2" if fmt == "q2q8" else "own_nvfp4"
    raise MtpFormatRefused(
        f"{MARK}: FLLIPER_FORMHP_MTP_FORMAT={fmt} needs Basalt's mtp/experts (q2q8) or BF16 MTP experts in the checkpoint; this checkpoint "
        f"ships them quantised and the Basalt section is {'not requested' if experts_src != 'basalt' else 'not reachable'} under "
        f"FLLIPER_FORMHP_MTP_BASALT_DIR -- bind the folder (e.g. {DEFAULT_BASALT_DIR}) or set FLLIPER_FORMHP_MTP_FORMAT=ckpt (books "
        "and loads the shipped experts)")


class MtpFormatRefused(RuntimeError):
    """A drafter format the boot cannot honour without unbooked VRAM -- refused by name (VRAM refusals are allowed)."""


def basalt_experts_reachable(root: Optional[str] = None) -> bool:
    """The planner's check (no hash: the loader hashes): Basalt's experts section exists with the right size."""
    try:
        path = os.path.join(root or basalt_dir(), BASALT_FILES["experts"])
        return os.path.getsize(path) == MTP_NE * EXPERT_BLOB_BYTES
    except OSError:
        return False


def ckpt_experts_bf16(rows: Iterable[Tuple[str, Sequence[int], int]]) -> bool:
    """Whether the checkpoint's MTP routed experts are 16-bit: 2 bytes per element over every expert weight tensor (scale tensors such
    as ``weight_scale_inv`` mark a quantised export)."""
    n_el = n_b = 0
    for name, shape, nb in rows:
        if ".mlp.experts." not in name:
            continue
        if not name.endswith((".weight", "gate_up_proj", "down_proj")):
            return False
        el = 1
        for x in shape:
            el *= int(x)
        n_el += el
        n_b += int(nb)
    return n_el > 0 and n_b == 2 * n_el


def current_format() -> str:
    from flliper.srt.environ import envs

    return parse_format(envs.FLLIPER_FORMHP_MTP_FORMAT.get())


def current_dense(fits: Optional[bool] = None) -> str:
    """``fits`` = :func:`basalt_fits` of the loaded model (None = not asked: the switch's own default)."""
    from flliper.srt.environ import envs

    if fits is False and not envs.FLLIPER_FORMHP_MTP_DENSE.is_set():
        return "own"
    return parse_dense(envs.FLLIPER_FORMHP_MTP_DENSE.get())


def drafter_is_mtp() -> bool:
    from flliper.srt.environ import envs

    return str(envs.FLLIPER_FORMHP_DRAFTER.get() or "").startswith("mtp")


def plan_format() -> str:
    """The MTP format the PLAN books: read (and validated) only when the Form B drafter is the MTP head; a DFlash2 boot never reads the
    switch, so a typo in it cannot stop a boot it does not apply to (review M1 item 6)."""
    return current_format() if drafter_is_mtp() else "ckpt"


def basalt_dir() -> str:
    from flliper.srt.environ import envs

    return str(envs.FLLIPER_FORMHP_MTP_BASALT_DIR.get() or DEFAULT_BASALT_DIR)


# ------------------------------------------------------------------------------------------------------------------- Q2_0
def quantize_q2_0(x: torch.Tensor) -> torch.Tensor:
    """Basalt's ``q2_0`` (model_sections.py:360-384) in torch: float rows [N, K] (K % 64 == 0) -> uint8 [N, K/64, 18] blocks
    (fp16 d little-endian, then 16 bytes of 2-bit codes, code = q + 1, four per byte, element 4j+i in bits 2i of byte j).

    The block scale minimises the squared error over {-1, 0, 1, 2} x d for d = amax x f, f in linspace(0.5, 1, 17) (float32),
    the first strict improvement wins (numpy's ``err < best_err`` scan order), then the codes are rounded against the STORED fp16 d.
    The squared-error sum runs in float64 here (numpy sums float32 pairwise): the choice can differ from numpy only where two candidate
    errors tie to ~1e-7 relative -- the test pins byte equality against the numpy reference and against Basalt's section."""
    if x.dim() != 2 or x.shape[1] % Q2_BLOCK:
        raise ValueError(f"quantize_q2_0: need [N, K % 64 == 0], got {tuple(x.shape)}")
    n, k = x.shape
    b = x.detach().to(torch.float32).reshape(-1, Q2_BLOCK)
    amax = b.abs().amax(dim=1, keepdim=True)
    best_err = torch.full_like(amax, float("inf"), dtype=torch.float64)
    best_d = torch.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32).tolist():
        d = amax * torch.tensor(f, dtype=torch.float32, device=b.device)
        inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
        q = torch.clamp(torch.round(b * inv), -1.0, 2.0)   # torch.round = rint (half to even), as numpy
        err = ((q * d - b).to(torch.float64) ** 2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_d = torch.where(better, d, best_d)
    d16 = best_d.to(torch.float16)
    d = d16.to(torch.float32)
    inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
    codes = (torch.clamp(torch.round(b * inv), -1.0, 2.0) + 1.0).to(torch.uint8).reshape(-1, 16, 4)
    packed = codes[:, :, 0] | (codes[:, :, 1] << 2) | (codes[:, :, 2] << 4) | (codes[:, :, 3] << 6)
    out = torch.empty((b.shape[0], Q2_BYTES), dtype=torch.uint8, device=b.device)
    out[:, :2] = d16.contiguous().view(torch.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(n, k // Q2_BLOCK, Q2_BYTES)


def q2_0_split(blocks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[N, K/64, 18] blocks -> (codes uint8 [N, K/4] row-contiguous, d float16 [N, K/64]) -- the planar device layout the kernel reads
    (element k of a row: byte k // 4, bits 2 (k % 4))."""
    n, nb, _ = blocks.shape
    d = blocks[:, :, :2].contiguous().view(torch.float16).reshape(n, nb)
    codes = blocks[:, :, 2:].contiguous().reshape(n, nb * 16)
    return codes, d


def dequantize_q2_0_planar(codes: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """(codes [.., N, K/4], d [.., N, K/64]) -> float32 [.., N, K]: (code - 1) * d (exact in float32)."""
    c = codes.to(torch.int32)
    q = torch.stack([(c >> s) & 3 for s in (0, 2, 4, 6)], dim=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 4)
    v = (q - 1).to(torch.float32)
    k = v.shape[-1]
    return (v.reshape(*v.shape[:-1], k // Q2_BLOCK, Q2_BLOCK) * d.to(torch.float32).unsqueeze(-1)).reshape(*v.shape[:-1], k)


def dequantize_q2_0(blocks: torch.Tensor) -> torch.Tensor:
    codes, d = q2_0_split(blocks)
    return dequantize_q2_0_planar(codes, d)


# ------------------------------------------------------------------------------------------------------------------- Q8_0
def quantize_q8_0(x: torch.Tensor) -> torch.Tensor:
    """ggml's reference Q8_0 (Basalt model_sections.py:387-398): float rows [N, K] (K % 32 == 0) -> uint8 [N, K/32 * 34]
    (fp16 d = amax / 127, int8 q = sign(v) * floor(|v| + 0.5) with v = x * (1/d) in float32). The byte layout is GGUF Q8_0
    (``fused_mul_mat_gguf(..., 8)`` reads it as is)."""
    if x.dim() != 2 or x.shape[1] % Q8_BLOCK:
        raise ValueError(f"quantize_q8_0: need [N, K % 32 == 0], got {tuple(x.shape)}")
    n, k = x.shape
    b = x.detach().to(torch.float32).reshape(-1, Q8_BLOCK)
    d = b.abs().amax(dim=1) / 127.0
    inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
    v = b * inv[:, None]
    q = (torch.sign(v) * torch.floor(v.abs() + 0.5)).to(torch.int8)
    out = torch.empty((b.shape[0], Q8_BYTES), dtype=torch.uint8, device=b.device)
    out[:, :2] = d.to(torch.float16).contiguous().view(torch.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(torch.uint8)
    return out.reshape(n, (k // Q8_BLOCK) * Q8_BYTES)


def dequantize_q8_0(raw: torch.Tensor, k: int) -> torch.Tensor:
    """uint8 [N, K/32 * 34] -> float32 [N, K] (Basalt ``q8_0_values``)."""
    n = raw.shape[0]
    b = raw.reshape(n * (k // Q8_BLOCK), Q8_BYTES)
    d = b[:, :2].contiguous().view(torch.float16).to(torch.float32)
    q = b[:, 2:].contiguous().view(torch.int8).to(torch.float32)
    return (q * d).reshape(n, k)


# ------------------------------------------------------------------------------------------------------------------- NVFP4 (fallback)
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E4M3_MAX = 448.0


def quantize_nvfp4(w: torch.Tensor, global_scale: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The ModelOpt NVFP4 recipe (group 16, e4m3 block scale, fp32 tensor-global ``weight_scale_2``), device-agnostic and bit-identical to
    ``formhp_tier_numerics.quantize_nvfp4_reference`` (the CPU yardstick of the tier numerics): float [N, K] -> (packed uint8 [N, K/2] with
    element 2i in the low nibble, e4m3 scales [N, K/16], fp32 scalar). E2M1 rounding is to nearest, exact ties to the even code."""
    if w.dim() != 2 or w.shape[1] % NVFP4_GROUP:
        raise ValueError(f"quantize_nvfp4: need [N, K % 16 == 0], got {tuple(w.shape)}")
    n, k = w.shape
    w32 = w.detach().to(torch.float32)
    if global_scale is None:
        amax = float(w32.abs().max().item())
        global_scale = amax / (6.0 * _E4M3_MAX) if amax > 0.0 else 1.0
    gs = float(global_scale)
    g = w32.reshape(n, k // NVFP4_GROUP, NVFP4_GROUP)
    scales = (g.abs().amax(dim=-1) / 6.0 / gs).clamp(0.0, _E4M3_MAX).to(torch.float8_e4m3fn)
    eff = scales.to(torch.float32) * gs
    safe = torch.where(eff > 0, eff, torch.ones_like(eff))
    v = torch.where(eff.unsqueeze(-1) > 0, g / safe.unsqueeze(-1), torch.zeros_like(g))
    a = v.abs().clamp(max=6.0)
    mids = torch.tensor(_E2M1_MIDS, dtype=torch.float32, device=a.device)
    lo = torch.bucketize(a, mids, right=False)
    hi = torch.bucketize(a, mids, right=True)
    idx = torch.where(lo != hi, torch.where(lo % 2 == 0, lo, hi), lo)
    codes = (idx + (v < 0).to(idx.dtype) * 8).to(torch.uint8).reshape(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, scales.contiguous(), torch.tensor(gs, dtype=torch.float32, device=w.device)


_E2M1_LUT = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))


def dequantize_nvfp4(packed: torch.Tensor, scales: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    n = packed.shape[0]
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(n, -1).to(torch.int64)
    vals = _E2M1_LUT.to(packed.device)[codes]
    k = vals.shape[1]
    out = vals.reshape(n, k // NVFP4_GROUP, NVFP4_GROUP) * scales.to(torch.float32).unsqueeze(-1)
    return (out * gs.to(torch.float32)).reshape(n, k)


# ------------------------------------------------------------------------------------------------------------------- Basalt sections
def sha256_of(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class DenseEntry:
    name: str   # short name (dense.index)
    kind: str   # q8_0 | bf16 | f32
    rows: int
    cols: int
    offset: int
    nbytes: int


def parse_dense_index(text: str) -> Dict[str, DenseEntry]:
    """Basalt's ``mtp/dense.index`` (model_sections.py Mtp.dense_index): one ``name kind rows cols offset bytes`` line per tensor."""
    out: Dict[str, DenseEntry] = {}
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if len(p) != 6 or p[1] not in ("q8_0", "bf16", "f32"):
            raise ValueError(f"{MARK}: malformed dense.index line {line!r}")
        e = DenseEntry(p[0], p[1], int(p[2]), int(p[3]), int(p[4]), int(p[5]))
        want = {"q8_0": e.rows * e.cols // Q8_BLOCK * Q8_BYTES, "bf16": e.rows * e.cols * 2, "f32": e.rows * e.cols * 4}[e.kind]
        if want != e.nbytes:
            raise ValueError(f"{MARK}: dense.index {e.name}: {e.nbytes} B, expected {want} for {e.kind} {e.rows}x{e.cols}")
        out[e.name] = e
    return out


class BasaltDense:
    """The ``mtp/dense`` section of a Basalt pack (raw bytes, as ``ModelFile(path).read("mtp/dense")`` returns them) + its index."""

    def __init__(self, blob: bytes, index: Mapping[str, DenseEntry], source: str):
        self.blob = blob
        self.index = dict(index)
        self.source = source

    def tensor(self, short: str) -> Tuple[str, torch.Tensor]:
        """(kind, tensor): q8_0 -> uint8 [rows, cols/32*34] (GGUF Q8_0 bytes); bf16 -> bfloat16 [rows, cols]; f32 -> the norm weight
        WITHOUT Basalt's folded "+1" (model_sections.py:475: ``arr = bf16 + 1.0``), float32 [cols] (``GemmaRMSNorm`` adds the 1 itself)."""
        e = self.index[short]
        raw = np.frombuffer(self.blob, dtype=np.uint8, count=e.nbytes, offset=e.offset)
        t = torch.from_numpy(raw.copy())
        if e.kind == "q8_0":
            return e.kind, t.reshape(e.rows, e.cols // Q8_BLOCK * Q8_BYTES)
        if e.kind == "bf16":
            return e.kind, t.view(torch.bfloat16).reshape(e.rows, e.cols)
        f = t.view(torch.float32).reshape(e.rows * e.cols) - 1.0
        return e.kind, f


def load_basalt_dense(which: str, root: Optional[str] = None, verify: bool = True) -> BasaltDense:
    """``which`` = 'basalt_tuned' | 'basalt_orig'. Raises FileNotFoundError / ValueError by name (the caller falls back to ``own``)."""
    root = root or basalt_dir()
    key = {"basalt_tuned": "dense_tuned", "basalt_orig": "dense_orig"}[which]
    path = os.path.join(root, BASALT_FILES[key])
    ipath = os.path.join(root, BASALT_FILES["dense_index"])
    if verify:
        for k_, p_ in ((key, path), ("dense_index", ipath)):
            got = sha256_of(p_)
            if got != BASALT_SHA256[k_]:
                raise ValueError(f"{MARK}: {p_} sha256 {got[:16]}... != {BASALT_SHA256[k_][:16]}... (not Basalt's {k_} section)")
    with open(path, "rb") as f:
        blob = f.read()
    with open(ipath, "r", encoding="utf-8") as f:
        idx = parse_dense_index(f.read())
    return BasaltDense(blob, idx, f"{key}@{root}")


def basalt_expert_blob_split(blob: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One expert of Basalt's ``mtp/experts`` (``mtp_blob``, model_sections.py:404-416) -> its Q2_0 blocks in OUR row order:
    (gate_up [1280, 40, 18]: gate rows 0..639 then up rows 640..1279; down [2560, 10, 18]). The blob interleaves gate/up rows
    (2r = gate r, 2r+1 = up r) and stores all codes in one plane, the fp16 scales in another."""
    n_gu, nb_gu, n_dn, nb_dn = 2 * MTP_FF, MTP_H // Q2_BLOCK, MTP_H, MTP_FF // Q2_BLOCK
    b = np.asarray(blob, dtype=np.uint8)
    o = 0
    gu_c = b[o:o + n_gu * nb_gu * 16].reshape(n_gu, nb_gu, 16); o += n_gu * nb_gu * 16
    dn_c = b[o:o + n_dn * nb_dn * 16].reshape(n_dn, nb_dn, 16); o += n_dn * nb_dn * 16
    gu_s = b[o:o + n_gu * nb_gu * 2].reshape(n_gu, nb_gu, 2); o += n_gu * nb_gu * 2
    dn_s = b[o:o + n_dn * nb_dn * 2].reshape(n_dn, nb_dn, 2); o += n_dn * nb_dn * 2
    if o != b.size:
        raise ValueError(f"{MARK}: expert blob of {b.size} B, layout consumes {o}")
    inter = np.concatenate([gu_s, gu_c], axis=2)
    gu = np.empty_like(inter)
    gu[:MTP_FF] = inter[0::2]
    gu[MTP_FF:] = inter[1::2]
    dn = np.concatenate([dn_s, dn_c], axis=2)
    return gu, dn


EXPERT_BLOB_BYTES = 3 * (MTP_H * MTP_FF * Q2_BYTES // Q2_BLOCK)


def read_basalt_expert(path: str, e: int) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        f.seek(e * EXPERT_BLOB_BYTES)
        blob = np.frombuffer(f.read(EXPERT_BLOB_BYTES), dtype=np.uint8)
    return basalt_expert_blob_split(blob)


# ------------------------------------------------------------------------------------------------------------------- byte accounting
def tensor_bytes_in_format(name: str, shape: Sequence[int], src_bytes: int, fmt: str) -> int:
    """VRAM bytes the MTP drafter holds for the checkpoint tensor ``name`` [shape] under ``fmt`` (exact, by the formats' block sizes).
    Experts: Q2_0 18 B / 64; NVFP4 1/2 B + 1/16 B (e4m3 scale) per weight + fp32 scale_2 per expert and shard (the Marlin repack keeps
    the byte count). Projections of ``MTP_Q8``: Q8_0 34 B / 32 under q2q8. Everything else as shipped."""
    numel = 1
    for s in shape:
        numel *= int(s)
    if ".mlp.experts." in name and name not in EXPERT_TENSORS and fmt in ("q2q8", "nvfp4"):
        # a checkpoint with per-expert MTP tensors (nvidia/...-NVFP4: FP8 [out, in] + weight_scale_inv blocks): the drafter holds the
        # format's bytes of each weight, the checkpoint's scales are not kept
        if not name.endswith(".weight"):
            return 0
        if fmt == "q2q8":
            return numel // Q2_BLOCK * Q2_BYTES
        return numel // 2 + numel // NVFP4_GROUP + 4
    if name in EXPERT_TENSORS:
        if fmt == "q2q8":
            return numel // Q2_BLOCK * Q2_BYTES
        if fmt == "nvfp4":
            e = int(shape[0])
            shards = 2 if name.endswith("gate_up_proj") else 1
            return numel // 2 + numel // NVFP4_GROUP + 4 * e * shards
        return int(src_bytes)
    if fmt == "q2q8" and short_name(name) in MTP_Q8 and len(shape) == 2:
        return numel // Q8_BLOCK * Q8_BYTES
    return int(src_bytes)


def mtp_post_bytes_planned(tensors: Iterable[Tuple[str, Sequence[int], int]], fmt: str, experts_src: str = DEFAULT_EXPERTS,
                           basalt_ok: Optional[bool] = None) -> Dict[str, int]:
    """The planner's MTP post through THE SAME decision the loader takes (:func:`experts_decision`): raises ``MtpFormatRefused`` where
    the loader would refuse, books the shipped bytes under ckpt, the format's bytes otherwise."""
    rows = list(tensors)
    ok = basalt_experts_reachable() if basalt_ok is None else bool(basalt_ok)
    decision = experts_decision(fmt, experts_src, ckpt_experts_bf16(rows), ok)
    out = mtp_post_bytes(rows, "ckpt" if decision == "shipped" else fmt)
    out["decision"] = decision
    return out


def mtp_post_bytes(tensors: Iterable[Tuple[str, Sequence[int], int]], fmt: str) -> Dict[str, int]:
    """{'experts', 'projections', 'rest', 'total'} bytes of the MTP layer under ``fmt`` from (name, shape, checkpoint bytes) rows."""
    out = {"experts": 0, "projections": 0, "rest": 0}
    for name, shape, nb in tensors:
        if not name.startswith("mtp."):
            continue
        b = tensor_bytes_in_format(name, shape, nb, fmt)
        if name in EXPERT_TENSORS or ".mlp.experts." in name:
            out["experts"] += b
        elif short_name(name) in MTP_Q8:
            out["projections"] += b
        else:
            out["rest"] += b
    out["total"] = out["experts"] + out["projections"] + out["rest"]
    return out


def mtp_tensor_rows_from_dir(model_dir: str) -> List[Tuple[str, Tuple[int, ...], int]]:
    """(name, shape, bytes) of every ``mtp.*`` tensor of a safetensors checkpoint, headers only."""
    import json
    import struct

    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    rows = []
    heads: Dict[str, dict] = {}
    for name, shard in wm.items():
        if not name.startswith("mtp."):
            continue
        if shard not in heads:
            with open(os.path.join(model_dir, shard), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                heads[shard] = json.loads(fh.read(n))
        h = heads[shard][name]
        a, b = h["data_offsets"]
        rows.append((name, tuple(int(s) for s in h["shape"]), int(b - a)))
    return rows


# ------------------------------------------------------------------------------------------------------------------- arm (construction seams)
@dataclass
class MtpFormatArm:
    fmt: str
    dense: str
    basalt: Optional[BasaltDense] = None
    #: Basalt's mtp/experts section (q2q8, FLLIPER_FORMHP_MTP_EXPERTS=basalt): the experts are read from it, the checkpoint's are ignored
    experts_path: Optional[str] = None
    decisions: Counter = field(default_factory=Counter)
    modules: List[str] = field(default_factory=list)
    note: str = ""


_ARM: Optional[MtpFormatArm] = None
_EFFECTIVE: Dict[str, str] = {"fmt": "ckpt", "dense": "-"}


def arm(fmt: str, dense: str = DEFAULT_DENSE, basalt: Optional[BasaltDense] = None, note: str = "",
        experts_path: Optional[str] = None) -> MtpFormatArm:
    global _ARM
    _ARM = MtpFormatArm(parse_format(fmt), parse_dense(dense), basalt, experts_path=experts_path, note=note)
    return _ARM


def disarm() -> Optional[MtpFormatArm]:
    global _ARM
    a, _ARM = _ARM, None
    return a


def armed() -> Optional[MtpFormatArm]:
    return _ARM


#: qwen-mtp-1224: the drafter is being built and loaded in the checkpoint's own format (``ckpt``): no arm, but its experts' method asks (:func:`in_shipped_scope`)
_SHIPPED = {"on": False}


@contextlib.contextmanager
def shipped_scope(on: bool = True):
    """Around the build and the load of an MTP drafter that keeps the checkpoint's format (``formhp_construct.mtp_format_load_scope``)."""
    old, _SHIPPED["on"] = _SHIPPED["on"], bool(on)
    try:
        yield
    finally:
        _SHIPPED["on"] = old


def in_shipped_scope() -> bool:
    return bool(_SHIPPED["on"])


def set_effective(fmt: str, dense: str) -> None:
    _EFFECTIVE["fmt"], _EFFECTIVE["dense"] = fmt, dense


def effective() -> Dict[str, str]:
    return dict(_EFFECTIVE)


def _is_mtp_prefix(prefix: str) -> bool:
    return prefix == "mtp" or prefix.startswith("mtp.") or ".mtp." in prefix


def _ckpt_short(prefix: str) -> str:
    """Module prefix -> the Basalt short name of its weight. The MTP model drops ``self_attn`` from its module names (qwen3_5_mtp
    load_weights: ``.self_attn.`` -> ``''``) and merges q/k/v into ``qkv_proj`` and the shared expert's gate/up into ``gate_up_proj``."""
    s = short_name(prefix if prefix.endswith(".weight") else prefix + ".weight")
    s = s.replace("model.", "", 1) if s.startswith("model.") else s
    if s.startswith("layers.0."):
        s = s[len("layers.0."):]
    return s


#: merged module (MTP model name, without ``self_attn``) -> the Basalt short names of its shards in shard order
MERGED_Q8 = {
    "qkv_proj.weight": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
    "o_proj.weight": ("self_attn.o_proj.weight",),
    "indexer.index_qk_proj.weight": ("self_attn.indexer.index_qk_proj.weight",),
    "mlp.shared_expert.gate_up_proj.weight": ("mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"),
    "mlp.shared_expert.down_proj.weight": ("mlp.shared_expert.down_proj.weight",),
    "fc_embedding.weight": ("fc_embedding.weight",),
    "fc_hidden.weight": ("fc_hidden.weight",),
}


def q8_shards_of(prefix: str) -> Optional[Tuple[str, ...]]:
    s = _ckpt_short(prefix)
    for key, shards in MERGED_Q8.items():
        if s == key or s.endswith("." + key) or s.replace("self_attn.", "") == key:
            return shards
    return None


def linear_method(layer, prefix: str, current):
    """``LinearBase.__init__`` seam: the Q8_0 method for an MTP projection of Basalt's Q8_0 set while armed with q2q8, else ``current``."""
    a = _ARM
    if a is None or a.fmt != "q2q8" or not _is_mtp_prefix(prefix):
        return current
    if type(current).__name__ != "UnquantizedLinearMethod":
        a.decisions[f"skip:{type(current).__name__}"] += 1
        return current
    shards = q8_shards_of(prefix)
    if shards is None:
        a.decisions["keep:bf16"] += 1
        return current
    from flliper.srt.layers.quantization.formhp_mtp_quant_methods import FormhpMtpQ8_0LinearMethod

    a.decisions["q8_0"] += 1
    a.modules.append(prefix)
    return FormhpMtpQ8_0LinearMethod(prefix, shards)


def moe_method(layer, prefix: str, current):
    """``FusedMoE.__init__`` seam: the MTP routed experts' method of the armed format (q2q8: Q2_0; nvfp4: the ModelOpt NVFP4 MoE method on
    the Marlin backend with load-time conversion), else ``current``. Only an MTP layer, only over the unquantised method."""
    a = _ARM
    if a is None or a.fmt == "ckpt" or not _is_mtp_prefix(prefix):
        return current
    # a checkpoint that ships its MTP experts quantised (nvidia/...-NVFP4: FP8 128x128 blocks) builds them with that method; Basalt's
    # section replaces them whatever they are, our own quantisers need the BF16 experts -- anything else is REFUSED by name: the plan
    # books the drafter format (experts_decision), so loading the shipped FP8 experts would be unbooked VRAM (review M1 blocker 2)
    from_file = a.fmt == "q2q8" and a.experts_path is not None
    if type(current).__name__ != "UnquantizedFusedMoEMethod" and not from_file:
        raise MtpFormatRefused(
            f"{MARK}: {prefix} ships its experts as {type(current).__name__} and no Basalt mtp/experts section is armed -- "
            f"FLLIPER_FORMHP_MTP_FORMAT={a.fmt} cannot convert them (bind the Basalt folder or set FLLIPER_FORMHP_MTP_FORMAT=ckpt)")
    from flliper.srt.layers.quantization import formhp_mtp_quant_methods as m

    a.decisions[f"moe:{a.fmt}" + (":basalt" if from_file else "")] += 1
    a.modules.append(prefix)
    if a.fmt == "q2q8":
        return m.FormhpMtpQ2_0MoEMethod(prefix, experts_path=a.experts_path)
    return m.make_nvfp4_marlin_moe_method(prefix)


def basalt_dense_tensor(short: str) -> Optional[Tuple[str, torch.Tensor]]:
    """The armed Basalt dense section's tensor ``short`` (None = no section armed or not in it: the checkpoint tensor loads)."""
    a = _ARM
    if a is None or a.basalt is None or short not in a.basalt.index:
        return None
    return a.basalt.tensor(short)


def boot_line(fmt: str, dense: str, census: Optional[Mapping[str, float]], *, rank="?", note: str = "",
              decisions: Optional[Mapping[str, int]] = None) -> str:
    c = dict(census or {})
    parts = [f"{MARK} rank={rank} fmt={fmt} dense={dense}"]
    for k in ("experts_mib", "projections_mib", "rest_mib", "total_mib", "bf16_total_mib", "saves_mib"):
        if k in c:
            parts.append(f"{k}={c[k]:.1f}")
    if decisions:
        parts.append("decisions=" + ",".join(f"{k}:{v}" for k, v in sorted(decisions.items())))
    if note:
        parts.append(note)
    return " ".join(parts)
