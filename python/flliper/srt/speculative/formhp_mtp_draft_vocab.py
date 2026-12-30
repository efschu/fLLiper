# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-DVOCAB (formhp-mtp-dvocab-1105, D4 fix 3): the MTP drafter's head computes logits over Basalt's draft vocabulary only.

WHY. 230co (RING=1) bs1: the round is GPU-bound (DECODE-HOST-SPLIT gpu_idle 0.1 ms) and the MTP's own GPU share is draft 3.0 ms (3 steps) +
draft extend 1.7 ms. Each draft step and the draft extend's last-row head read the WHOLE target lm_head: 248320 x 2560 BF16 = 1.27 GB,
~0.7 ms at 1.8 TB/s, four times a round. Basalt drafts over a token subset (``mtp/draft_vocab``: 106 299 ids, ``src/core/mtp/head.cpp``) --
0.54 GB a step, ~0.3 ms: ~1.6 ms a round less on the GPU.

WHAT. ``DraftVocabHead`` replaces the draft model's ``lm_head`` (the target's shared module) after ``init_lm_head``: its ``quant_method.apply``
gathers the subset's rows of the SAME BF16 weight straight out of the target's table inside a Triton kernel (no copy of the rows, no extra
VRAM besides the 0.85 MB id map) and returns logits [rows, n_ids]. The EAGLE worker's existing hot-token map (``hot_token_id``, sglang
FR-Spec) translates the drafter's top-k index back to the vocabulary id. Only the DRAFT proposal changes: the target verifies every token
with its full head, the output stays exact.

NOT (yet). Basalt's 2-bit pre-check of the subset with exact recomputation of the near-best rows (643cb978: 185 -> 133 us a step) and its
per-request context rows (``kDraftCtxRows``): the subset alone first (the order of the order). The id list is Basalt's as shipped
(base ids ascending, added ids after); kept unique and sorted ascending here (row locality), the map carries the order.

NUTZEN. One ON line per boot with a measured head time: full head vs subset head on the draft's real weight at bs rows (CUDA events,
eager, before any capture), plus the round's ``gpu_draft_ms`` / ``gpu_dext_ms`` in DECODE-HOST-SPLIT and the ``accept len`` of the
Decode batch lines for the A/B (FLLIPER_FORMHP_MTP_DRAFT_VOCAB=0 = the full head).

Switch ``FLLIPER_FORMHP_MTP_DRAFT_VOCAB`` (default ON); the list follows the MODEL (nemochonk-1219 d1, :func:`source`): Qwen3.8-Flash-Next
reads ``<FLLIPER_FORMHP_MTP_BASALT_DIR>/convert/mtp/rt/draft_vocab.bin`` (sha256 pinned in ``formhp_mtp_basalt.BASALT_SHA256``), any other
model the list that ships in ``speculative/draft_vocab/`` for its tokenizer (built by ``formhp_mtp_draft_vocab_build``, proven by the
tokenizer file's sha256), ``FLLIPER_FORMHP_MTP_DRAFT_VOCAB_FILE`` names a list of the operator's own. (v100-1224: Qwen3.8-Flash-Next has a
shipped list of its own now, qwen38_next_248320 -- the DFlash draft reads it, formhp_draft_vocab; Basalt's misses 27 % of the German that
model writes. This MTP path still reads Basalt's: nobody has measured it there.) A missing / foreign file or an
ineligible head leaves the full head with a named OFF line (the drafter still runs, exactly as before).
Fremdprojekte: Basalt (MIT) -- the subset and its file; sglang FR-Spec ``--speculative-token-map`` -- the hot-token index map the worker
already applies. Not taken: FR-Spec slices a COPY of the head rows (+544 MiB here, and it forbids the vocab module share the host
embedding needs); the gathered-row kernel is ours.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-MTP-DVOCAB"
FE_NAME = "mtp-draft-vocab"
DRAM_BPS = 1.792e12   # RTX 5090

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False


# ------------------------------------------------------------------------------------------------------------------- the id list
def wanted() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_MTP_DRAFT_VOCAB.get())


def vocab_path(root: Optional[str] = None) -> str:
    from flliper.srt import formhp_mtp_basalt as mb

    return os.path.join(root or mb.basalt_dir(), mb.BASALT_FILES["draft_vocab"])


# nemochonk-1219 (d1): THE LIST FOLLOWS THE MODEL. Basalt's ``draft_vocab.bin`` is a list of Qwen3.8-Flash-Next token ids; every other
# model asked for the same file and ran with the full head (Mistral boot 19.12.: ``FORMHP-MTP-DVOCAB OFF: ... /Qwen3.8-Flash-Next-
# MTP-Basalt-21b8357/convert/mtp/rt/draft_vocab.bin is missing`` -- four reads of a 1.5 GiB head a round). Three sources, in this order:
#   1. ``FLLIPER_FORMHP_MTP_DRAFT_VOCAB_FILE`` -- a list the operator names (Basalt's format: int32 LE ids), range-checked only;
#   2. a model Basalt's sections fit (formhp_mtp_basalt.basalt_fits: hidden 2560, 248 320 ids), or a start command that names
#      ``FLLIPER_FORMHP_MTP_BASALT_DIR`` itself -> Basalt's file, sha256 pinned, as before;
#   3. any other model -> the list that SHIPS WITH THE TREE for its tokenizer (``speculative/draft_vocab/<name>.bin`` + ``.bin.json``,
#      built by formhp_mtp_draft_vocab_build from token counts of public texts): chosen by vocabulary size and PROVEN to be the model's by
#      the sha256 of the tokenizer file in the model folder (a list of another tokenizer's ids would draft nonsense that verifies as wrong
#      -- exact output, no accepted token). No list for the tokenizer = a named OFF line, the full head.
SHIPPED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft_vocab")
ENV_FILE = "FLLIPER_FORMHP_MTP_DRAFT_VOCAB_FILE"


def shipped_lists(root: Optional[str] = None) -> list:
    """``(list path, facts)`` of every list in the tree (facts = its ``.bin.json``)."""
    import json

    root = root or SHIPPED_DIR
    out = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else ():
        if name.endswith(".bin.json"):
            try:
                with open(os.path.join(root, name), encoding="utf-8") as f:
                    out.append((os.path.join(root, name[: -len(".json")]), json.load(f)))
            except (OSError, ValueError):
                continue
    return out


def shipped_for(vocab: int, model_dir: str, root: Optional[str] = None) -> Tuple[str, dict]:
    """The tree's list of this model's tokenizer; FileNotFoundError names what was looked for."""
    from flliper.srt import formhp_mtp_basalt as mb

    tried = []
    for path, meta in shipped_lists(root):
        if int(meta.get("vocab", -1)) != int(vocab):
            continue
        tok = os.path.join(str(model_dir or ""), str(meta.get("tokenizer_file", "")))
        if not os.path.isfile(tok):
            tried.append(f"{os.path.basename(path)}: {tok} is missing")
            continue
        got = mb.sha256_of(tok)
        if got != meta.get("tokenizer_sha256"):
            tried.append(f"{os.path.basename(path)}: {tok} sha256 {got[:16]}... is not the list's tokenizer {str(meta.get('tokenizer_sha256'))[:16]}...")
            continue
        return path, meta
    raise FileNotFoundError(f"{MARK}: no draft vocabulary ships for this model's tokenizer (vocabulary {int(vocab)}, model folder {model_dir or '?'}"
                            + ("; " + "; ".join(tried) if tried else "") + f") -- build one with formhp_mtp_draft_vocab_build into {root or SHIPPED_DIR} or name a list in {ENV_FILE}")


def source(vocab: int, hidden: int, model_dir: str = "") -> Tuple[str, str, Optional[str], dict]:
    """``(path, kind, pinned sha256 or None, facts)`` of the list for a model with this head -- see the block comment above."""
    from flliper.srt import formhp_mtp_basalt as mb

    named = str(os.environ.get(ENV_FILE, "") or "").strip()
    if named:
        return named, "file", None, {}
    if mb.basalt_fits(hidden, vocab) or mb.ENV_DIR in os.environ:   # the folder named in the start command is asked whatever the model (refused by name)
        return vocab_path(), "basalt", mb.BASALT_SHA256["draft_vocab"], {}
    path, meta = shipped_for(vocab, model_dir)
    return path, "shipped", meta.get("list_sha256"), meta


def load_ids(path: str, vocab: int, verify: bool = True, sha256: Optional[str] = "basalt") -> np.ndarray:
    """A draft vocabulary file (Basalt's format: little-endian int32 ids) -> unique ids sorted ascending (int64). ``sha256`` = the hash the
    file must have (default: Basalt's ``draft_vocab``; None = no pin, the range check alone). Named ValueError on a foreign file, a size
    that is no int32 list, or an id outside the vocabulary; FileNotFoundError when it is missing."""
    from flliper.srt import formhp_mtp_basalt as mb

    if not os.path.isfile(path):
        raise FileNotFoundError(f"{MARK}: {path} is missing")
    want = mb.BASALT_SHA256["draft_vocab"] if sha256 == "basalt" else sha256
    if verify and want:
        got = mb.sha256_of(path)
        if got != want:
            raise ValueError(f"{MARK}: {path} sha256 {got[:16]}... != {str(want)[:16]}... (not the draft vocabulary this model was given)")
    raw = np.fromfile(path, dtype="<i4")
    if raw.size == 0 or os.path.getsize(path) % 4:
        raise ValueError(f"{MARK}: {path} is not an int32 id list ({os.path.getsize(path)} B)")
    if int(raw.min()) < 0 or int(raw.max()) >= int(vocab):
        raise ValueError(f"{MARK}: {path} holds ids outside the vocabulary 0..{vocab - 1} (min {int(raw.min())}, max {int(raw.max())})")
    return np.unique(raw.astype(np.int64))


# ------------------------------------------------------------------------------------------------------------------- the subset head
if _HAVE_TRITON:

    @triton.jit
    def _load16(ptr, mask, IS_BF16: tl.constexpr):
        """A 16-bit float tile as fp32. bf16 goes through its bits (int16 << 16, the exact widening) -- the Triton interpreter has no
        bf16 arithmetic, the card does not care: bandwidth-bound, the shift is free."""
        if IS_BF16:
            bits = tl.load(ptr.to(tl.pointer_type(tl.int16)), mask=mask, other=0)
            return (bits.to(tl.int32) << 16).to(tl.float32, bitcast=True)
        else:
            return tl.load(ptr, mask=mask, other=0.0).to(tl.float32)

    @triton.jit
    def _dvocab_logits_kernel(x_ptr, w_ptr, ids_ptr, o_ptr, R, NV, H, stride_xr, stride_w, stride_or,
                              BLOCK_R: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr, IS_BF16: tl.constexpr):
        pv = tl.program_id(0)
        pr = tl.program_id(1)
        vo = pv * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = vo < NV
        rows = tl.load(ids_ptr + vo, mask=vm, other=0).to(tl.int64)   # vocabulary rows of the target head, read in place
        ro = pr * BLOCK_R + tl.arange(0, BLOCK_R)
        rm = ro < R
        acc = tl.zeros([BLOCK_R, BLOCK_V], tl.float32)
        for k0 in range(0, H, BLOCK_K):
            ko = k0 + tl.arange(0, BLOCK_K)
            km = ko < H
            xb = _load16(x_ptr + ro[:, None] * stride_xr + ko[None, :], rm[:, None] & km[None, :], IS_BF16)
            wb = _load16(w_ptr + rows[:, None] * stride_w + ko[None, :], vm[:, None] & km[None, :], IS_BF16)
            acc += tl.dot(xb, tl.trans(wb))   # tf32 holds a bf16 / fp16 value exactly (10-bit mantissa): exact products, fp32 sum
        tl.store(o_ptr + ro[:, None] * stride_or + vo[None, :], acc, mask=rm[:, None] & vm[None, :])

    @triton.jit
    def _dvocab_logits_mx_kernel(x_ptr, c_ptr, s_ptr, ids_ptr, o_ptr, R, NV, H, NCB, stride_xr, stride_c, stride_or,
                                 BLOCK_R: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr, IS_BF16: tl.constexpr):
        """nemochonk-1220 (MXFP8 head): the subset's rows read as E4M3 codes (1 byte a weight, half the BF16 bytes) with their UE8M0
        block scales in the GEMMs' 128x4 blocked layout (``models.ml5_mxfp8.swizzle_128x4``), dequantised in registers -- W8A16:
        the draft's activations stay as they are. Products exact in tf32 (an E4M3 value x 2^e has 4 significant bits, bf16 8)."""
        pv = tl.program_id(0)
        pr = tl.program_id(1)
        vo = pv * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = vo < NV
        rows = tl.load(ids_ptr + vo, mask=vm, other=0).to(tl.int64)
        rb = (rows // 128) * NCB
        rin = (rows % 32) * 16 + ((rows % 128) // 32) * 4
        ro = pr * BLOCK_R + tl.arange(0, BLOCK_R)
        rm = ro < R
        acc = tl.zeros([BLOCK_R, BLOCK_V], tl.float32)
        for k0 in range(0, H, BLOCK_K):
            ko = k0 + tl.arange(0, BLOCK_K)
            km = ko < H
            xb = _load16(x_ptr + ro[:, None] * stride_xr + ko[None, :], rm[:, None] & km[None, :], IS_BF16)
            wm = vm[:, None] & km[None, :]
            cb = tl.load(c_ptr + rows[:, None] * stride_c + ko[None, :], mask=wm, other=0)
            wv = cb.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            blk = ko // 32
            sidx = (rb[:, None] + (blk // 4)[None, :]) * 512 + rin[:, None] + (blk % 4)[None, :]
            sb = tl.load(s_ptr + sidx, mask=wm, other=127).to(tl.int32)
            scale = tl.where(sb == 0, 5.877471754111438e-39, (sb << 23).to(tl.float32, bitcast=True))
            acc += tl.dot(xb, tl.trans(wv * scale))
        tl.store(o_ptr + ro[:, None] * stride_or + vo[None, :], acc, mask=rm[:, None] & vm[None, :])


if _HAVE_TRITON:

    @triton.jit
    def _dvocab_logits_mx_a_kernel(x_ptr, c_ptr, s_ptr, ids_ptr, o_ptr, R, NV, H, NCB, stride_xr, stride_c, stride_or,
                                   BLOCK_R: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr, IS_BF16: tl.constexpr,
                                   INTERP: tl.constexpr):
        """nemochonk-1221 (v100 dvocab A, main): the same values as ``_dvocab_logits_mx_kernel`` -- E4M3
        codes x UE8M0 block scales, W8A16, exact products, float32 sums -- a 32-group at a time: the group's codes [BLOCK_V, 32] and ITS
        scale [BLOCK_V] (one load a row and group; the old kernel loads the scale once an ELEMENT, 32 times over, with the blocked
        layout's index arithmetic an element), the group's dot. Only the summation order differs from the old kernel. INTERP: float32
        operands (Triton's interpreter dots bf16 on its raw bits); the card: bf16 (an E4M3 value x 2^e has 4 significant bits)."""
        pv = tl.program_id(0)
        pr = tl.program_id(1)
        vo = pv * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = vo < NV
        rows = tl.load(ids_ptr + vo, mask=vm, other=0).to(tl.int64)
        rb = (rows // 128) * NCB
        rin = (rows % 32) * 16 + ((rows % 128) // 32) * 4
        ro = pr * BLOCK_R + tl.arange(0, BLOCK_R)
        rm = ro < R
        k32 = tl.arange(0, 32)
        acc = tl.zeros([BLOCK_R, BLOCK_V], tl.float32)
        for k0 in range(0, H, BLOCK_K):
            for j in tl.static_range(BLOCK_K // 32):
                ko = k0 + 32 * j + k32
                blk = k0 // 32 + j
                sb = tl.load(s_ptr + (rb + blk // 4) * 512 + rin + blk % 4, mask=vm, other=127).to(tl.int32)
                sc = tl.where(sb == 0, 5.877471754111438e-39, (sb << 23).to(tl.float32, bitcast=True))
                cb = tl.load(c_ptr + rows[:, None] * stride_c + ko[None, :], mask=vm[:, None], other=0)
                w = cb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc[:, None]
                if INTERP:
                    xb = _load16(x_ptr + ro[:, None] * stride_xr + ko[None, :], rm[:, None], IS_BF16)
                    acc += tl.dot(xb, tl.trans(w))
                else:
                    xb = tl.load(x_ptr + ro[:, None] * stride_xr + ko[None, :], mask=rm[:, None], other=0.0).to(tl.bfloat16)
                    acc += tl.dot(xb, tl.trans(w.to(tl.bfloat16)))
        tl.store(o_ptr + ro[:, None] * stride_or + vo[None, :], acc, mask=rm[:, None] & vm[None, :])


def dvocab_kernel() -> str:
    """FLLIPER_ML5_DVOCAB_KERNEL: "new" (default) = ``_dvocab_logits_mx_a_kernel``,
    "old" = ``_dvocab_logits_mx_kernel`` (the A/B against it)."""
    v = str(os.environ.get("FLLIPER_ML5_DVOCAB_KERNEL", "new") or "new").strip().lower()
    return "old" if v == "old" else "new"


def _mx_of(weight: torch.Tensor):
    """The MXFP8 view of a head weight (nemochonk-1220: ``param.mx``, models.ml5_mxfp8.MxView), None for a 16-bit head."""
    return getattr(weight, "mx", None)


def _mx_rows(mx, ids: torch.Tensor) -> torch.Tensor:
    """The subset's rows of an MXFP8 head as float32 values (the reference)."""
    from flliper.srt.models import ml5_mxfp8 as _mx

    idx = ids.to(torch.long).to(mx.codes.device)
    return _mx.dequant_mxfp8(mx.codes.index_select(0, idx), mx.sbytes().index_select(0, idx), torch.float32)


def subset_logits_reference(x: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """x [R, H] @ weight[ids]^T in fp32 -> [R, n_ids] fp32 (the yardstick; CPU tests). An MXFP8 head: its rows' values (W8A16)."""
    mx = _mx_of(weight)
    if mx is not None:
        return x.float() @ _mx_rows(mx, ids).to(x.device).t()
    return x.to(weight.dtype).float() @ weight.index_select(0, ids.to(torch.long)).float().t()


def _subset_logits_mx(x: torch.Tensor, mx, ids: torch.Tensor) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    if x2.dtype not in (torch.bfloat16, torch.float16):
        x2 = x2.to(torch.bfloat16)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    r_n, h = int(x2.shape[0]), int(x2.shape[1])
    n = int(ids.shape[0])
    out = torch.empty(r_n, n, dtype=torch.float32, device=x2.device)
    if r_n == 0:
        return out
    if dvocab_kernel() == "old":
        bv, br, bk = 64, 16, 128
        grid = (triton.cdiv(n, bv), triton.cdiv(r_n, br))
        _dvocab_logits_mx_kernel[grid](x2, mx.codes, mx.sw, ids, out, r_n, n, h, h // 128, x2.stride(0), mx.codes.stride(0),
                                       out.stride(0), BLOCK_R=br, BLOCK_V=bv, BLOCK_K=bk, IS_BF16=x2.dtype == torch.bfloat16)
        return out
    bv, br, bk = 64, 16, 256
    grid = (triton.cdiv(n, bv), triton.cdiv(r_n, br))
    interp = str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")
    _dvocab_logits_mx_a_kernel[grid](x2, mx.codes, mx.sw, ids, out, r_n, n, h, h // 128, x2.stride(0), mx.codes.stride(0),
                                     out.stride(0), BLOCK_R=br, BLOCK_V=bv, BLOCK_K=bk, IS_BF16=x2.dtype == torch.bfloat16,
                                     INTERP=interp, num_warps=4, num_stages=3)
    return out


def subset_logits(x: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Logits of the draft rows ``x`` [R, H] over the token subset ``ids`` [n] (vocabulary rows of ``weight`` [V, H], read in place):
    [R, n] fp32 (the LogitsProcessor turns logits to fp32 anyway), fp32 accumulation. CUDA / TRITON_INTERPRET: the gathered-row kernel
    (an MXFP8 head: its codes + blocked scales, nemochonk-1220); else the reference."""
    interp = str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")
    if not _HAVE_TRITON or not (x.is_cuda or interp):
        return subset_logits_reference(x, weight, ids)
    mx = _mx_of(weight)
    if mx is not None:
        return _subset_logits_mx(x, mx, ids)
    x2 = x.reshape(-1, x.shape[-1]).to(weight.dtype)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if weight.dtype not in (torch.bfloat16, torch.float16):
        return subset_logits_reference(x2, weight, ids)
    if weight.stride(-1) != 1:
        raise ValueError(f"{MARK}: the head weight must be row-major (stride {tuple(weight.stride())})")
    r_n, h = int(x2.shape[0]), int(x2.shape[1])
    n = int(ids.shape[0])
    out = torch.empty(r_n, n, dtype=torch.float32, device=x2.device)
    if r_n == 0:
        return out
    bv, br, bk = 64, 16, 128
    grid = (triton.cdiv(n, bv), triton.cdiv(r_n, br))
    _dvocab_logits_kernel[grid](x2, weight, ids, out, r_n, n, h, x2.stride(0), weight.stride(0), out.stride(0),
                                BLOCK_R=br, BLOCK_V=bv, BLOCK_K=bk, IS_BF16=weight.dtype == torch.bfloat16)
    return out


# ------------------------------------------------------------------------------------------------------------------- dvB: the 2-bit screen
#: nemochonk-1221 (v100 dvB).
#: Basalt's draft-head screen (include/basalt/kernels/head_proxy.cuh, MIT -- the
#: algorithm; the kernels are ours, Triton): a 2-bit copy of the subset's rows (four levels (l - 1.5) * s a 32-group, s the fp16 scale of
#: least squared error among amax / 1.5 * (1 - 0.1 t), t = 0..5 -- Basalt's fit_group -- stored PLANAR: byte 64 c + j of a row holds the
#: weights 256 c + 64 i + j at bits 2 i), 960 B a row; approximate scores of every row (fp16 products of the draft row as it is, Basalt's
#: q8 activation is a dp4a optimisation), the two best rows of every 64-row block kept, the SCREEN_CANDIDATES best of those rescored
#: EXACTLY from the MXFP8 rows (W8A16, as the subset head), logits -inf elsewhere: the chain's top-1 takes the best exact row. Bench
#: out_1221_033250 (release head, shipped ids, 5090): A 162 us a call at 1 row, the prototype B 126 us; agreement with the exact argmax
#: 99.61 % on 256 random rows (one miss at an exact gap of 0.054), 100 % on rows near a head row.
#: How many rows are rescored goes by the list (:func:`screen_keep`): 64 for one of up to 65 792 rows, twice as many for each doubling begun beyond that. The longer the list, the more of its rows lie closer to the
#: best than the copy can tell. Reckoned with the release head's own rows (the self-test's 512 draft rows): 65 792 rows with 64 find 99.22 %, 94 528 rows with 64 99.02 %, with 96 99.22 %, with 128 99.41 %.
SCREEN_CANDIDATES = 64
SCREEN_CANDIDATES_ROWS = 65_792
SCREEN_BLOCK = 64
#: v100 (3a): the exact rescore of the candidates, RESCORE_CB candidates a
#: program (program axis 1) and RESCORE_BK keys a step. Trace 21.12. (Betrieb b455429624, bs1): ``_dvocab_rescore_mx_kernel`` 43.7 us
#: a call, 3 calls a round -- ONE program a draft row walking the 3072 keys 32 at a time (96 dependent steps on one SM, latency-bound) for
#: 64 candidates; Basalt's pick (kernels/cuda/mx_screen.cu:79, MIT) 10.1 us. Here 8 programs a row x 12 steps of 256 keys, the candidate's
#: subset index read through the top-k positions inside the kernel (no gather), the exact value written straight into the -inf logits row
#: (no scatter). The sums run 256 keys a step instead of 32: the same products, another association (the boot line names the difference).
RESCORE_CB = 8
RESCORE_BK = 256


def screen_keep(n: int) -> int:
    """How many of a list's ``n`` rows the screen reads exactly: a power of two (the one-program rescore's tl.arange)."""
    k = SCREEN_CANDIDATES
    while int(n) * SCREEN_CANDIDATES > SCREEN_CANDIDATES_ROWS * k:
        k *= 2
    return k


def screen_wanted() -> bool:
    """FLLIPER_ML5_DVOCAB_SCREEN (default ON; "0" = the subset head's full row read, kernel A)."""
    return str(os.environ.get("FLLIPER_ML5_DVOCAB_SCREEN", "1") or "1").strip() != "0"


#: v100 3c: trace
#: (Betrieb b455429624, bs1): ``_dvocab_screen_kernel`` 76 us a call (3 a round) -- the 2-bit copy of 65 792 rows is 63 MB, ~42 us at
#: 1.5 TB/s; the fp16 tl.dot ran a 16-row activation tile (R_PAD 16) for ONE draft row. Basalt (include/basalt/kernels/head_proxy.cuh:104
#: score_tile, MIT; kernels/cuda/mx_screen.cu:43 mx_screen_score_kernel 23.7 us for 33 280 rows) quantizes the draft row to q8_1 (an int8
#: code a value, a scale and the scaled code sum a 32-group) and scores a 32-weight group as ONE integer dot of the 2-bit levels and the
#: codes (dp4a, 4 products an instruction): score += s_g (d_g sum(lev x q) - 1.5 d_g sum(q)). Taken over: the q8 rows (``_q8_rows_kernel``)
#: and the dp4a group dot on OUR planar copy (a 32-bit word of a row's chunk holds 4 consecutive weights' levels of every plane, the codes'
#: words line up) with the activation tile at the call's own row count (R_PAD = the next power of two, 1 at bs1). The approximate scores
#: move by the activation's int8 rounding (Basalt's); the exact rescore of the candidates decides the pick, the boot's 99 % agreement stop
#: holds it. FLLIPER_ML5_DVOCAB_SCREEN_KERNEL: "q8" / "fp16" (the tl.dot kernel).
#: nemochonk-1223 (v100): "basalt" (default) = Basalt's own score_tile (jit_kernel.draft_screen_basalt) on the same copy with its bits in
#: Basalt's order. The q8 kernel computes the same sums but reads the planar copy in dependent steps: 95 us a draft row and 180 us for the four rows of the draft extend (trace
#: 22.12.), 24 us a row in Basalt's profile of 21.12. for the same 65 792 x 3072.
def screen_kernel() -> str:
    v = str(os.environ.get("FLLIPER_ML5_DVOCAB_SCREEN_KERNEL", "basalt") or "basalt").strip().lower()
    return v if v in ("fp16", "q8") else ("q8" if "screen" in _OFF else "basalt")


def rescore_kernel() -> str:
    """FLLIPER_ML5_DVOCAB_RESCORE: "par" (default, v100 3a) = ``_dvocab_rescore_par_kernel`` (RESCORE_CB candidates a program, RESCORE_BK keys a
    step, gather and scatter inside), "one" = ``_dvocab_rescore_mx_kernel`` (one program a row, 32 keys a step) with torch's gather / scatter."""
    v = str(os.environ.get("FLLIPER_ML5_DVOCAB_RESCORE", "par") or "par").strip().lower()
    return "one" if v == "one" or "rescore" in _OFF else "par"


#: what the boot's self-test turned off, {"rescore" | "pick" | "screen": why} (a tie may turn a way off, it must not keep the server from starting)
_OFF: Dict[str, str] = {}


#: v100 3b: the screen knows its best row -- the drafter's torch.argmax over the whole -inf row (trace:
#: reduce_kernel ArgMaxOps 10.5 us a call over 65 792 columns) reads it from ``_dvocab_pick_kernel`` instead: the logits row carries
#: its pick (attribute ``DVOCAB_PICK_ATTR``, [rows, 1] int64), the LogitsProcessor's copy into its buffer carries it on, the EAGLE worker's
#: top-1 takes it when it is there and falls back to torch.argmax when it is not (another head, a gather, a slice).
DVOCAB_PICK_ATTR = "_dvocab_pick"


def pick_wanted() -> bool:
    """FLLIPER_ML5_DVOCAB_PICK (default ON; "0" = the drafter's torch.argmax over the row as before)."""
    return "pick" not in _OFF and str(os.environ.get("FLLIPER_ML5_DVOCAB_PICK", "1") or "1").strip() != "0"


def _ratio_steps_on() -> bool:
    from flliper.srt.speculative import formhp_ratio_meter as _rm

    return _rm.steps_on()


def row_pick(logits: torch.Tensor) -> Optional[torch.Tensor]:
    """The screen's pick [rows, 1] int64 a logits tensor carries -- the argmax of every row (the first index of the largest value, NaN first,
    as torch.argmax) -- or None."""
    p = getattr(logits, DVOCAB_PICK_ATTR, None)
    if p is None or not isinstance(p, torch.Tensor) or logits.dim() != 2 or int(p.shape[0]) != int(logits.shape[0]):
        return None
    return p


def screen_bytes(n_ids: int, hidden: int) -> int:
    """The screen's copy on the card: H / 4 bytes of levels + H / 32 fp16 scales a row (65 792 x 3072: 60.2 MiB)."""
    return int(n_ids) * (int(hidden) // 4 + int(hidden) // 32 * 2)


@torch.no_grad()
def pack_proxy(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """w [C, H] float32 (H a multiple of 256) -> (levels uint8 [C, H / 4] planar, scales fp16 [C, H / 32]): Basalt's fit_group."""
    c, h = (int(v) for v in w.shape)
    g = w.view(c, h // 32, 32)
    amax = g.abs().amax(-1).clamp_min(1e-9)
    best_e = torch.full_like(amax, float("inf"))
    best_s = amax / 1.5
    for t in range(6):
        sv = amax / 1.5 * (1.0 - 0.1 * t)
        sh = sv.half().float()
        lev = torch.clamp(torch.floor(g / sh[..., None] + 2.0), 0, 3)
        e = (((lev - 1.5) * sh[..., None] - g) ** 2).sum(-1)
        better = e < best_e
        best_e = torch.where(better, e, best_e)
        best_s = torch.where(better, sv, best_s)
    sh = best_s.half()
    lev = torch.clamp(torch.floor(g / sh.float()[..., None] + 2.0), 0, 3).to(torch.uint8).view(c, h // 256, 4, 64)
    packed = lev[:, :, 0] | (lev[:, :, 1] << 2) | (lev[:, :, 2] << 4) | (lev[:, :, 3] << 6)
    return packed.reshape(c, h // 4).contiguous(), sh.contiguous()


def proxy_values(lv: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """The copy's weight values [C, H] float32 (the screen kernel's reference)."""
    c, h = int(lv.shape[0]), int(lv.shape[1]) * 4
    p = lv.view(c, h // 256, 64).to(torch.int32)
    lev = torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=2).reshape(c, h).to(torch.float32) - 1.5
    return (lev.view(c, h // 32, 32) * sc.float()[..., None]).view(c, h)


if _HAVE_TRITON:

    @triton.jit
    def _dvocab_screen_kernel(x_ptr, lv_ptr, sc_ptr, cv_ptr, ci_ptr, R, NV, H, stride_xr, stride_lv, stride_sc, stride_c,
                              BLOCK_V: tl.constexpr, R_PAD: tl.constexpr, IS_BF16: tl.constexpr, INTERP: tl.constexpr):
        """Approximate scores of a block of BLOCK_V subset rows (four 64-wide planes a 256-chunk, fp16 products, float32 sums); the two
        best rows of the block for every draft row to (cv, ci)[row, 2 * block + 0 / 1] (the lower index on a tie)."""
        pv = tl.program_id(0)
        vo = pv * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = vo < NV
        ro = tl.arange(0, R_PAD)
        rm = ro < R
        acc = tl.zeros([R_PAD, BLOCK_V], tl.float32)
        for c in range(0, H // 256):
            lb = tl.load(lv_ptr + vo[:, None].to(tl.int64) * stride_lv + (c * 64 + tl.arange(0, 64))[None, :], mask=vm[:, None],
                         other=0).to(tl.int32)
            for i in tl.static_range(4):
                s2 = tl.load(sc_ptr + vo[:, None].to(tl.int64) * stride_sc + (c * 8 + 2 * i + tl.arange(0, 2))[None, :],
                             mask=vm[:, None], other=0.0).to(tl.float32)
                lev = ((lb >> (2 * i)) & 3).to(tl.float32) - 1.5
                w = tl.reshape(tl.reshape(lev, [BLOCK_V, 2, 32]) * s2[:, :, None], [BLOCK_V, 64])
                xb = _load16(x_ptr + ro[:, None] * stride_xr + (c * 256 + 64 * i + tl.arange(0, 64))[None, :], rm[:, None], IS_BF16)
                if INTERP:
                    acc += tl.dot(xb, tl.trans(w))
                else:
                    acc += tl.dot(xb.to(tl.float16), tl.trans(w.to(tl.float16)))
        acc = tl.where(vm[None, :], acc, float("-inf"))
        col = tl.arange(0, BLOCK_V)
        m1 = tl.max(acc, axis=1)
        i1 = tl.min(tl.where(acc == m1[:, None], col[None, :], BLOCK_V), axis=1)
        acc2 = tl.where(col[None, :] == i1[:, None], float("-inf"), acc)
        m2 = tl.max(acc2, axis=1)
        i2 = tl.min(tl.where(acc2 == m2[:, None], col[None, :], BLOCK_V), axis=1)
        tl.store(cv_ptr + ro * stride_c + 2 * pv, m1, mask=rm)
        tl.store(cv_ptr + ro * stride_c + 2 * pv + 1, m2, mask=rm)
        tl.store(ci_ptr + ro * stride_c + 2 * pv, (pv * BLOCK_V + i1).to(tl.int64), mask=rm)
        tl.store(ci_ptr + ro * stride_c + 2 * pv + 1, (pv * BLOCK_V + i2).to(tl.int64), mask=rm)

    @triton.jit
    def _dp4a_u8s8(a, b, INTERP: tl.constexpr):
        """v100 3c: the sum over the 4 bytes of the products a_k (unsigned, the levels 0..3) x b_k (signed int8 codes) -- PTX dp4a.u32.s32
        on the card; the interpreter (no inline PTX) unpacks the bytes."""
        if INTERP:
            acc = (a & 0xFF) * ((b << 24) >> 24)
            acc += ((a >> 8) & 0xFF) * ((b << 16) >> 24)
            acc += ((a >> 16) & 0xFF) * ((b << 8) >> 24)
            acc += ((a >> 24) & 0xFF) * (b >> 24)
            return acc
        else:
            return tl.inline_asm_elementwise("dp4a.u32.s32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, tl.zeros_like(a)], dtype=tl.int32,
                                             is_pure=True, pack=1)

    @triton.jit
    def _q8_rows_kernel(x_ptr, q_ptr, d_ptr, s_ptr, G, stride_xr, stride_q, stride_d, GB: tl.constexpr, IS_BF16: tl.constexpr):
        """v100 3c: draft row r as q8_1 (Basalt's): a 32-group's scale d = max|x| / 127, codes q = round(x / d) (half away from zero)
        clamped to +-127, and d x sum(q) -- GB groups a program."""
        r = tl.program_id(0)
        g = tl.program_id(1) * GB + tl.arange(0, GB)
        gm = g < G
        k = tl.arange(0, 32)
        x = _load16(x_ptr + r * stride_xr + g[:, None] * 32 + k[None, :], gm[:, None], IS_BF16)
        d = tl.max(tl.abs(x), axis=1) / 127.0
        inv = tl.where(d > 0, 1.0 / d, 0.0)
        v = x * inv[:, None]
        q = tl.where(v >= 0, tl.floor(v + 0.5), -tl.floor(0.5 - v))
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        tl.store(q_ptr + r * stride_q + g[:, None] * 32 + k[None, :], q.to(tl.int8), mask=gm[:, None])
        tl.store(d_ptr + r * stride_d + g, d, mask=gm)
        tl.store(s_ptr + r * stride_d + g, d * tl.sum(q, axis=1), mask=gm)

    @triton.jit
    def _dvocab_screen_q8_kernel(xq_ptr, xd_ptr, xs_ptr, lv_ptr, sc_ptr, cv_ptr, ci_ptr, R, NV, H, stride_xq, stride_xd, stride_lv,
                                 stride_sc, stride_c, BLOCK_V: tl.constexpr, R_PAD: tl.constexpr, INTERP: tl.constexpr):
        """v100 3c: approximate scores of BLOCK_V subset rows from the 2-bit copy and the q8 draft rows -- a 32-weight group a dp4a dot
        of 8 level words and 8 code words, score += s_g (d_g dot - 1.5 d_g sum(q)) (Basalt's score_tile arithmetic on our planar copy);
        the two best rows of the block for every draft row to (cv, ci)[row, 2 * block + 0 / 1] (the lower index on a tie)."""
        pv = tl.program_id(0)
        vo = pv * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = vo < NV
        ro = tl.arange(0, R_PAD)
        rm = ro < R
        w8 = tl.arange(0, 8)
        lv32 = lv_ptr.to(tl.pointer_type(tl.int32))
        xq32 = xq_ptr.to(tl.pointer_type(tl.int32))
        acc = tl.zeros([R_PAD, BLOCK_V], tl.float32)
        for c in range(0, H // 256):
            for gh in tl.static_range(2):
                wd = tl.load(lv32 + vo[:, None].to(tl.int64) * (stride_lv // 4) + (c * 16 + gh * 8 + w8)[None, :], mask=vm[:, None], other=0)
                for i in tl.static_range(4):
                    lev = (wd >> (2 * i)) & 0x03030303
                    xw = tl.load(xq32 + ro[:, None].to(tl.int64) * (stride_xq // 4) + (c * 64 + 16 * i + 8 * gh + w8)[None, :],
                                 mask=rm[:, None], other=0)
                    p = _dp4a_u8s8(tl.broadcast_to(lev[None, :, :], [R_PAD, BLOCK_V, 8]), tl.broadcast_to(xw[:, None, :], [R_PAD, BLOCK_V, 8]),
                                   INTERP)
                    pg = tl.sum(p, axis=2).to(tl.float32)
                    grp = c * 8 + 2 * i + gh
                    sg = tl.load(sc_ptr + vo.to(tl.int64) * stride_sc + grp, mask=vm, other=0.0).to(tl.float32)
                    d8 = tl.load(xd_ptr + ro * stride_xd + grp, mask=rm, other=0.0)
                    xs = tl.load(xs_ptr + ro * stride_xd + grp, mask=rm, other=0.0)
                    acc += sg[None, :] * (d8[:, None] * pg - 1.5 * xs[:, None])
        acc = tl.where(vm[None, :], acc, float("-inf"))
        col = tl.arange(0, BLOCK_V)
        m1 = tl.max(acc, axis=1)
        i1 = tl.min(tl.where(acc == m1[:, None], col[None, :], BLOCK_V), axis=1)
        acc2 = tl.where(col[None, :] == i1[:, None], float("-inf"), acc)
        m2 = tl.max(acc2, axis=1)
        i2 = tl.min(tl.where(acc2 == m2[:, None], col[None, :], BLOCK_V), axis=1)
        tl.store(cv_ptr + ro * stride_c + 2 * pv, m1, mask=rm)
        tl.store(cv_ptr + ro * stride_c + 2 * pv + 1, m2, mask=rm)
        tl.store(ci_ptr + ro * stride_c + 2 * pv, (pv * BLOCK_V + i1).to(tl.int64), mask=rm)
        tl.store(ci_ptr + ro * stride_c + 2 * pv + 1, (pv * BLOCK_V + i2).to(tl.int64), mask=rm)

    @triton.jit
    def _dvocab_rescore_mx_kernel(x_ptr, c_ptr, s_ptr, ids_ptr, cand_ptr, o_ptr, H, NCB, NV, stride_xr, stride_c, stride_cand,
                                  stride_o, NC: tl.constexpr, IS_BF16: tl.constexpr):
        """The NC candidates of draft row r (subset indices) exactly: x[r] . W[ids[cand]] from the MXFP8 rows (E4M3 codes x the
        group's UE8M0 scale, float32), one 32-group at a time."""
        r = tl.program_id(0)
        j = tl.arange(0, NC)
        cand = tl.load(cand_ptr + r * stride_cand + j)
        cand = tl.minimum(tl.maximum(cand, 0), NV - 1)
        rows = tl.load(ids_ptr + cand).to(tl.int64)
        rb = (rows // 128) * NCB
        rin = (rows % 32) * 16 + ((rows % 128) // 32) * 4
        k32 = tl.arange(0, 32)
        acc = tl.zeros([NC], tl.float32)
        for k0 in range(0, H, 32):
            blk = k0 // 32
            sb = tl.load(s_ptr + (rb + blk // 4) * 512 + rin + blk % 4).to(tl.int32)
            sc = tl.where(sb == 0, 5.877471754111438e-39, (sb << 23).to(tl.float32, bitcast=True))
            cb = tl.load(c_ptr + rows[:, None] * stride_c + (k0 + k32)[None, :])
            w = cb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc[:, None]
            xk = _load16(x_ptr + r * stride_xr + k0 + k32, k32 < 32, IS_BF16)
            acc += tl.sum(w * xk[None, :], axis=1)
        tl.store(o_ptr + r * stride_o + j, acc)

    @triton.jit
    def _dvocab_rescore_par_kernel(x_ptr, c_ptr, s_ptr, ids_ptr, ci_ptr, pick_ptr, o_ptr, H, NCB, NV, NC, stride_xr, stride_c,
                                   stride_ci, stride_pick, stride_o, CB: tl.constexpr, BK: tl.constexpr, IS_BF16: tl.constexpr):
        """v100 3a: candidates [CB pid(1), CB pid(1) + CB) of draft row r exactly, BK keys a step: the candidate's subset index is
        ci[r, pick[r, j]] (the screen's block winners at the top-k positions), x[r] . W[ids[cand]] from the MXFP8 rows (E4M3 codes x the
        group's UE8M0 scale, float32) written straight into the logits row o[r, cand] (the -inf row). The arithmetic of
        ``_dvocab_rescore_mx_kernel`` per product; the sum associates BK keys a step."""
        r = tl.program_id(0)
        j = tl.program_id(1) * CB + tl.arange(0, CB)
        jm = j < NC
        p = tl.load(pick_ptr + r * stride_pick + j, mask=jm, other=0)
        cand = tl.load(ci_ptr + r * stride_ci + p, mask=jm, other=0)
        cand = tl.minimum(tl.maximum(cand, 0), NV - 1)
        rows = tl.load(ids_ptr + cand, mask=jm, other=0).to(tl.int64)
        rb = (rows // 128) * NCB
        rin = (rows % 32) * 16 + ((rows % 128) // 32) * 4
        kk = tl.arange(0, BK)
        acc = tl.zeros([CB], tl.float32)
        for k0 in range(0, H, BK):
            blk = (k0 + kk) // 32                                                   # [BK] the key's 32-group
            sb = tl.load(s_ptr + (rb[:, None] + (blk // 4)[None, :]) * 512 + rin[:, None] + (blk % 4)[None, :],
                         mask=jm[:, None], other=0).to(tl.int32)                    # [CB, BK]: a warp's 32 keys read ONE scale (broadcast)
            scl = tl.where(sb == 0, 5.877471754111438e-39, (sb << 23).to(tl.float32, bitcast=True))
            cb = tl.load(c_ptr + rows[:, None] * stride_c + (k0 + kk)[None, :], mask=jm[:, None], other=0)
            w = cb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scl
            xk = _load16(x_ptr + r * stride_xr + k0 + kk, kk < BK, IS_BF16)
            acc += tl.sum(w * xk[None, :], axis=1)
        tl.store(o_ptr + r * stride_o + cand, acc, mask=jm)

    @triton.jit
    def _dvocab_pick_kernel(o_ptr, ci_ptr, pick_ptr, best_ptr, NV, NC, stride_o, stride_ci, stride_pick, KP: tl.constexpr):
        """v100 3b: draft row r's argmax over its -inf logits row from the candidates alone (every other column is -inf): the largest exact
        value, NaN counted largest, the lowest subset index on a tie -- torch.argmax's answer (an all -inf row: 0)."""
        r = tl.program_id(0)
        j = tl.arange(0, KP)
        jm = j < NC
        pk = tl.load(pick_ptr + r * stride_pick + j, mask=jm, other=0)
        sub = tl.load(ci_ptr + r * stride_ci + pk, mask=jm, other=0)              # the candidate's subset index
        sub = tl.minimum(tl.maximum(sub, 0), NV - 1)
        v = tl.load(o_ptr + r * stride_o + sub, mask=jm, other=float("-inf"))
        v = tl.where(v != v, float("inf"), v)
        v = tl.where(jm, v, float("-inf"))
        m = tl.max(v, axis=0)
        best = tl.min(tl.where(jm & (v == m), sub, NV), axis=0)
        best = tl.where(m == float("-inf"), 0, best)
        tl.store(best_ptr + r, best.to(tl.int64))


def q8_rows(x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The draft rows [R, H] as q8_1: (codes int8 [R, H], a 32-group's scale d float32 [R, H / 32], d x sum of its codes)."""
    r_n, h = int(x2.shape[0]), int(x2.shape[1])
    g = h // 32
    xq = torch.empty(r_n, h, dtype=torch.int8, device=x2.device)
    xd = torch.empty(r_n, g, dtype=torch.float32, device=x2.device)
    xs = torch.empty(r_n, g, dtype=torch.float32, device=x2.device)
    _q8_rows_kernel[(r_n, triton.cdiv(g, 32))](x2, xq, xd, xs, g, x2.stride(0), xq.stride(0), xd.stride(0), GB=32,
                                               IS_BF16=x2.dtype == torch.bfloat16, num_warps=4)
    return xq, xd, xs


def _q8_candidates(xq: torch.Tensor, xd: torch.Tensor, xs: torch.Tensor, lv: torch.Tensor, sc: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The two best of every SCREEN_BLOCK rows of the planar copy for each draft row, by ``_dvocab_screen_q8_kernel``."""
    interp = str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")
    r_n, h, nblk = int(xq.shape[0]), int(xq.shape[1]), triton.cdiv(n, SCREEN_BLOCK)
    cv = torch.empty(r_n, 2 * nblk, dtype=torch.float32, device=xq.device)
    ci = torch.empty(r_n, 2 * nblk, dtype=torch.int64, device=xq.device)
    for r0 in range(0, r_n, 16):
        r1 = min(r_n, r0 + 16)
        _dvocab_screen_q8_kernel[(nblk,)](xq[r0:r1], xd[r0:r1], xs[r0:r1], lv, sc, cv[r0:r1], ci[r0:r1], r1 - r0, n, h, xq.stride(0),
                                          xd.stride(0), lv.stride(0), sc.stride(0), cv.stride(0), BLOCK_V=SCREEN_BLOCK,
                                          R_PAD=triton.next_power_of_2(r1 - r0), INTERP=interp, num_warps=4)
    return cv, ci


def screen_candidates(x2: torch.Tensor, lv: torch.Tensor, sc: torch.Tensor, n: int, kernel: Optional[str] = None
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """The screen's block winners: (cv, ci) [R, 2 x blocks] -- the two best approximate scores of every SCREEN_BLOCK subset rows and their
    subset indices, for every draft row of x2 [R, H] (bf16 / fp16, unit column stride). ``kernel`` "q8" / "fp16" (None = the switch).
    A copy in Basalt's order (``lv`` 4-dim, :func:`basalt_copy`) goes through Basalt's kernel: the two best of every 32 rows."""
    r_n, h = int(x2.shape[0]), int(x2.shape[1])
    if lv.dim() == 4:
        from flliper.jit_kernel import draft_screen_basalt as _dsb

        return _dsb.candidates(*q8_rows(x2), lv, sc, n)
    kernel = kernel if kernel in ("q8", "fp16") else ("fp16" if screen_kernel() == "fp16" else "q8")
    if kernel == "q8":
        return _q8_candidates(*q8_rows(x2), lv, sc, n)
    interp = str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")
    nblk = triton.cdiv(n, SCREEN_BLOCK)
    cv = torch.empty(r_n, 2 * nblk, dtype=torch.float32, device=x2.device)
    ci = torch.empty(r_n, 2 * nblk, dtype=torch.int64, device=x2.device)
    for r0 in range(0, r_n, 16):
        r1 = min(r_n, r0 + 16)
        _dvocab_screen_kernel[(nblk,)](x2[r0:r1], lv, sc, cv[r0:r1], ci[r0:r1], r1 - r0, n, h, x2.stride(0), lv.stride(0), sc.stride(0),
                                       cv.stride(0), BLOCK_V=SCREEN_BLOCK, R_PAD=16, IS_BF16=x2.dtype == torch.bfloat16,
                                       INTERP=interp, num_warps=4, num_stages=3)
    return cv, ci


def q8_rows_reference(x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """torch's q8_1 of the draft rows (the arithmetic of ``_q8_rows_kernel``): codes int8 [R, H], d [R, H / 32], d x sum(q)."""
    x = x2.float().view(x2.shape[0], -1, 32)
    d = x.abs().amax(-1) / 127.0
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    v = x * inv[..., None]
    q = torch.where(v >= 0, torch.floor(v + 0.5), -torch.floor(0.5 - v)).clamp(-127, 127)
    return q.to(torch.int8).view(x2.shape[0], -1), d, d * q.sum(-1)


def screen_scores_q8_reference(x2: torch.Tensor, lv: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """The q8 screen's approximate scores [R, n] in float64 (its arithmetic: per 32-group s_g (d_g sum(lev x q) - 1.5 d_g sum(q)))."""
    q, d, s = q8_rows_reference(x2)
    n, h = int(lv.shape[0]), int(lv.shape[1]) * 4
    p = lv.view(n, h // 256, 64).to(torch.int64)
    lev = torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=2).reshape(n, h)
    dot = torch.einsum("rgk,ngk->rng", q.view(q.shape[0], h // 32, 32).to(torch.float64), lev.view(n, h // 32, 32).to(torch.float64))
    return (sc.double()[None, :, :] * (d.double()[:, None, :] * dot - 1.5 * s.double()[:, None, :])).sum(-1)


def subset_logits_screen(x: torch.Tensor, mx, ids: torch.Tensor, lv: torch.Tensor, sc: torch.Tensor,
                         ncand: Optional[int] = None, rescore: Optional[str] = None) -> torch.Tensor:
    """The screen (dvB): [R, n] float32 -- the ``ncand`` (None = :func:`screen_keep`) best rows by the 2-bit copy (two a 64-row block kept) exact, -inf elsewhere.
    ``rescore`` = "par" / "one" (None = :func:`rescore_kernel`, the switch; the boot's selftest holds the two against each other)."""
    rescore = rescore if rescore in ("par", "one") else rescore_kernel()
    x2 = x.reshape(-1, x.shape[-1])
    if x2.dtype not in (torch.bfloat16, torch.float16):
        x2 = x2.to(torch.bfloat16)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    r_n, h = int(x2.shape[0]), int(x2.shape[1])
    n = int(ids.shape[0])
    out = torch.full((r_n, n), float("-inf"), dtype=torch.float32, device=x2.device)
    if r_n == 0:
        return out
    cv, ci = screen_candidates(x2, lv, sc, n)
    k = min(screen_keep(n) if ncand is None else int(ncand), int(cv.shape[1]))
    # v100 3a: the candidate SET is torch.topk's (the k-th value's threshold); its order is free -- sorted=False drops the radix sort
    # (trace: radixSortKVInPlace 3.7 us a call behind gatherTopK)
    pick = torch.topk(cv, k, dim=-1, sorted=False).indices
    if rescore == "par":
        bk = RESCORE_BK if h % RESCORE_BK == 0 else 32
        _dvocab_rescore_par_kernel[(r_n, triton.cdiv(k, RESCORE_CB))](
            x2, mx.codes, mx.sw, ids, ci, pick, out, h, h // 128, n, k, x2.stride(0), mx.codes.stride(0), ci.stride(0), pick.stride(0),
            out.stride(0), CB=RESCORE_CB, BK=bk, IS_BF16=x2.dtype == torch.bfloat16, num_warps=4)
        if pick_wanted():
            best = torch.empty(r_n, 1, dtype=torch.int64, device=x2.device)
            _dvocab_pick_kernel[(r_n,)](out, ci, pick, best, n, k, out.stride(0), ci.stride(0), pick.stride(0),
                                        KP=triton.next_power_of_2(k), num_warps=1)
            if _ratio_steps_on():
                best._dvocab_candidates = (ci, pick)        # nemochonk-1224 (formhp_ratio_meter.CANDIDATES_ATTR): which columns of the row are finite, for the instrument that writes them aside
            setattr(out, DVOCAB_PICK_ATTR, best)
        return out
    cand = ci.gather(1, pick).contiguous()
    exact = torch.empty(r_n, int(cand.shape[1]), dtype=torch.float32, device=x2.device)
    _dvocab_rescore_mx_kernel[(r_n,)](x2, mx.codes, mx.sw, ids, cand, exact, h, h // 128, n, x2.stride(0), mx.codes.stride(0),
                                      cand.stride(0), exact.stride(0), NC=int(cand.shape[1]), IS_BF16=x2.dtype == torch.bfloat16)
    return out.scatter_(1, cand, exact)


@torch.no_grad()
def rescore_selftest(mx, ids: torch.Tensor, lv: torch.Tensor, sc: torch.Tensor, rows: int = 8, seed: int = 3) -> str:
    """v100 3a, the boot's hard stop: the parallel rescore ("par") against the one-program rescore ("one") on the card, random and peaked
    draft rows at 1 and ``rows`` rows: the same finite positions (the candidates), their logits to 1e-5 of the row's largest, the same
    argmax. -> one text for the SCREEN ON line; a difference turns the parallel rescore or the pick off (:data:`_OFF`), named."""
    dev = mx.codes.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    h = int(mx.codes.shape[1])
    worst = 0.0
    # the one-program kernel needs a power-of-two candidate count (tl.arange): the largest one the screen can offer, at most as many as it keeps
    avail = min(screen_keep(int(ids.shape[0])), 2 * triton.cdiv(int(ids.shape[0]), SCREEN_BLOCK))
    nc = 1 << (int(avail).bit_length() - 1)
    for n_r in (1, rows):
        for kind in ("random", "peaked"):
            if kind == "random":
                x = torch.randn(n_r, h, generator=g, dtype=torch.float32)
            else:
                t = torch.randint(0, int(ids.shape[0]), (n_r,), generator=g)
                wr = _mx_rows(mx, ids[t.to(ids.device)]).cpu()
                x = wr / wr.norm(dim=-1, keepdim=True).clamp_min(1e-30) * 30.0 + torch.randn(n_r, h, generator=g, dtype=torch.float32)
            x = x.to(device=dev, dtype=torch.bfloat16)
            a = subset_logits_screen(x, mx, ids, lv, sc, ncand=nc, rescore="par")
            b = subset_logits_screen(x, mx, ids, lv, sc, ncand=nc, rescore="one")
            fa, fb = torch.isfinite(a), torch.isfinite(b)
            if not torch.equal(fa, fb):
                _OFF["rescore"] = f"{kind} rows {n_r}: the parallel rescore's candidates differ from the one-program rescore's"
                break
            scale = float(b[fb].abs().max().clamp_min(1e-30))
            rel = float((a[fa] - b[fb]).abs().max()) / scale if bool(fa.any()) else 0.0
            # another argmax counts only where the two best are not a tie within that bound (the drafter proposes, the target's full head decides)
            ia, ib = a.argmax(-1), b.argmax(-1)
            gap = float((b.gather(1, ib[:, None]) - b.gather(1, ia[:, None])).abs().max()) / scale
            if rel > 1e-5 or gap > 1e-5:
                _OFF["rescore"] = f"{kind} rows {n_r}: max_rel {rel:.2e}, the best tokens {gap:.2e} apart (limit 1e-5)"
                break
            worst = max(worst, rel)
            pk = row_pick(a)
            if pick_wanted() and (pk is None or not torch.equal(pk, a.argmax(-1, keepdim=True))):
                _OFF["pick"] = f"{kind} rows {n_r}: the screen's pick is not torch.argmax of its row"
        if "rescore" in _OFF:
            break
    if _OFF:
        txt = "; ".join(f"{k} OFF: {v}" for k, v in _OFF.items())
        logger.error("%s RESCORE SELFTEST FAILED %s -- the way before it stays (as FLLIPER_ML5_DVOCAB_RESCORE=one / FLLIPER_ML5_DVOCAB_PICK=0), the boot goes on", MARK, txt)
        return txt
    return (f"rescore par=one (candidates, argmax; logits max_rel {worst:.1e}) at 1 and {rows} rows, random + peaked, {nc} candidates"
            f"{'; pick = torch.argmax' if pick_wanted() else '; pick off (FLLIPER_ML5_DVOCAB_PICK=0)'}")


def _draft_rows(mx, ids: torch.Tensor, rows: int, kind: str, g: torch.Generator) -> torch.Tensor:
    """``rows`` bf16 draft rows on the head's card: "random" (flat logits) or "peaked" (near a head row)."""
    h = int(mx.codes.shape[1])
    x = torch.randn(rows, h, generator=g, dtype=torch.float32)
    if kind == "peaked":
        wr = _mx_rows(mx, ids[torch.randint(0, int(ids.shape[0]), (rows,), generator=g).to(ids.device)]).cpu()
        x = wr / wr.norm(dim=-1, keepdim=True).clamp_min(1e-30) * 30.0 + x
    return x.to(device=mx.codes.device, dtype=torch.bfloat16)


@torch.no_grad()
def basalt_copy(mx, ids: torch.Tensor, lv: torch.Tensor, sc: torch.Tensor, seed: int = 1223) -> Optional[Tuple[torch.Tensor, torch.Tensor, str]]:
    """nemochonk-1223: the planar copy (lv, sc) in Basalt's order and both kernels' times, once Basalt's has held against the q8 kernel on it -- or None, named (:data:`_OFF`
    "screen"): the q8 kernel stays.
    One, two, four and five draft rows, random and peaked:

      * the kernel's answer is the sums' (torch, float64) for the first 512 tiles, scores to 1e-5 of the row's largest;
      * every row the q8 kernel keeps is kept, with its score: two of every 32 rows hold the two of every 64. So the rows scored exactly afterwards are the same or better ones, and
        neither the hit rate nor the accepted length can fall by the change."""
    from flliper.jit_kernel import draft_screen_basalt as _dsb

    n, h = int(ids.shape[0]), int(mx.codes.shape[1])
    try:
        why = _dsb.unfit(lv.device, h)
        if why is None:
            wq, sq = _dsb.pack(lv, sc)
            g = torch.Generator(device="cpu").manual_seed(seed)
            t = min(int(wq.shape[0]), 512)
            for rows in (1, 2, 4, 5):
                for kind in ("random", "peaked"):
                    q = q8_rows(_draft_rows(mx, ids, rows, kind, g))
                    if why is None:
                        head = (wq[:t], sq[:t], min(n, t * _dsb.TILE))
                        why = _screen_differs(_dsb.candidates(*q, *head), _dsb.candidates_reference(*q, *head))
                        why = why or _screen_differs(_dsb.candidates(*q, wq, sq, n), _q8_candidates(*q, lv, sc, n))
                        why = why and f"{kind}, {rows} draft row(s): {why}"
            if why is None:
                us = [[_card_us(lambda q=q, f=f: f(*q), lv.device) for q in (q8_rows(_draft_rows(mx, ids, r, "random", g)) for r in (1, 4))]
                      for f in (lambda *q: _q8_candidates(*q, lv, sc, n), lambda *q: _dsb.candidates(*q, wq, sq, n))]
                return wq, sq, "us on the card at 1 / 4 draft rows: q8 {} / {}, Basalt's {} / {}".format(*us[0], *us[1])
    except Exception as exc:  # noqa: BLE001 -- no compiler, no library: the way before it stays
        why = f"{type(exc).__name__}: {str(exc)[:300]}"
    _OFF["screen"] = why
    logger.error("%s SCREEN-KERNEL SELFTEST FAILED: %s -- the q8 kernel on the planar copy stays (as FLLIPER_ML5_DVOCAB_SCREEN_KERNEL=q8), the boot goes on", MARK, why)
    return None


def _screen_differs(new: Tuple[torch.Tensor, torch.Tensor], old: Tuple[torch.Tensor, torch.Tensor], rel: float = 1e-5) -> Optional[str]:
    """Why ``new`` = (scores, rows) with the two best of every 32 rows in order does not hold every row of ``old`` with its score, None = it does. Scores count as equal within ``rel`` of
    the draft row's largest; an old row may be missing where the second kept row of its 32 scores the same within that."""
    (cv, ci), (ov, oi) = new, old
    if bool(torch.isnan(cv).any()):
        return "a score that is no number"
    live = ~torch.isinf(ov)
    tol = rel * ov.masked_fill(~live, 0.0).abs().amax(1, keepdim=True).clamp_min(1e-30)
    at = (oi // 32)[..., None] * 2 + torch.arange(2, dtype=torch.int64, device=oi.device)
    kept, rows = (t.gather(1, at.flatten(1)).view(*oi.shape, 2) for t in (cv, ci))
    there = rows == oi[..., None]
    same = (there & ((kept - ov[..., None]).abs() <= tol[..., None])).any(-1)
    tied = ~there.any(-1) & ((kept[..., 1] - ov).abs() <= tol)
    bad = int((live & ~same & ~tied).sum())
    return None if bad == 0 else f"{bad} of {int(live.sum())} rows kept before are gone or score otherwise"


@torch.no_grad()
def build_screen(mx, ids: torch.Tensor, chunk: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
    """The 2-bit copy of the subset's MXFP8 rows on the head's card (the rows dequantised a chunk at a time)."""
    from flliper.srt.models import ml5_mxfp8 as _mx

    idx = ids.to(torch.long).to(mx.codes.device)
    sb = mx.sbytes().index_select(0, idx)
    lvs, scs = [], []
    for c0 in range(0, int(idx.shape[0]), chunk):
        c1 = min(int(idx.shape[0]), c0 + chunk)
        rows = _mx.dequant_mxfp8(mx.codes.index_select(0, idx[c0:c1]), sb[c0:c1], torch.float32)
        lv, sc = pack_proxy(rows)
        lvs.append(lv)
        scs.append(sc)
    return torch.cat(lvs), torch.cat(scs)


@torch.no_grad()
def screen_selftest(weight: torch.Tensor, ids: torch.Tensor, lv: torch.Tensor, sc: torch.Tensor, rows: int = 256,
                    seed: int = 1221) -> Tuple[float, float, list]:
    """The screen's argmax against the exact subset head's: ``rows`` random draft rows (flat logits) and ``rows`` near a head row
    (peaked) -> (agreement % random, agreement % peaked, the exact top-1 / top-2 gaps of the misses)."""
    mx = _mx_of(weight)
    g = torch.Generator(device="cpu").manual_seed(seed)
    h = int(weight.shape[1])
    res, gaps = [], []
    for kind in ("random", "peaked"):
        if kind == "random":
            x = torch.randn(rows, h, generator=g, dtype=torch.float32)
        else:
            t = torch.randint(0, int(ids.shape[0]), (rows,), generator=g)
            w = _mx_rows(mx, ids[t.to(ids.device)]).cpu()
            x = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-30) * 30.0 + torch.randn(rows, h, generator=g, dtype=torch.float32)
        x = x.to(device=weight.device, dtype=torch.bfloat16)
        ok = 0
        for r0 in range(0, rows, 16):
            xb = x[r0:r0 + 16]
            ref = subset_logits(xb, weight, ids)
            got = subset_logits_screen(xb, mx, ids, lv, sc)
            same = got.argmax(-1) == ref.argmax(-1)
            top2 = ref.topk(2, dim=-1).values
            gaps += [float(v) for v in (top2[:, 0] - top2[:, 1])[~same].tolist()]
            ok += int(same.sum())
        res.append(100.0 * ok / rows)
    return res[0], res[1], sorted(gaps)[:8]


class _DraftVocabMethod:
    """The ``quant_method`` the LogitsProcessor calls for a head without ``.weight`` (``_compute_lm_head`` else-branch)."""

    def apply(self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        screen = getattr(layer, "screen", None)
        w = layer.base_weight()
        if screen is not None and (x.is_cuda or str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")):
            y = subset_logits_screen(x, _mx_of(w), layer.ids, screen[0], screen[1])
        else:
            y = subset_logits(x, w, layer.ids)
        if bias is not None:
            y = y + bias.index_select(-1, layer.ids.to(torch.long))
        return y


class DraftVocabHead(torch.nn.Module):
    """The draft model's ``lm_head`` over the token subset: holds the target head (NOT as a submodule -- no second owner of its weight in
    any census or state dict) and the subset's ids on the card. No ``weight`` attribute on purpose: the LogitsProcessor then takes
    ``quant_method.apply``."""

    def __init__(self, base: torch.nn.Module, ids: torch.Tensor):
        super().__init__()
        self.__dict__["_base"] = base
        self.ids = ids
        self.quant_method = _DraftVocabMethod()
        self.n_ids = int(ids.shape[0])
        self.screen: Optional[Tuple[torch.Tensor, torch.Tensor]] = None     # dvB: (levels, scales) of the 2-bit copy, or None

    def base_weight(self) -> torch.Tensor:
        return self.__dict__["_base"].weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x)


# ------------------------------------------------------------------------------------------------------------------- install + Nutzen
def eligibility(worker) -> Optional[str]:
    """Why the subset head is not installed on this EAGLE draft worker (None = it is)."""
    if not wanted():
        return "FLLIPER_FORMHP_MTP_DRAFT_VOCAB=0"
    try:
        from flliper.srt.environ import envs

        drafter = str(envs.FLLIPER_FORMHP_DRAFTER.get() or "")
        if not (bool(envs.FLLIPER_FORMHP.get()) and drafter.startswith("mtp")):
            return "not the Form B MTP drafter (FLLIPER_FORMHP, FLLIPER_FORMHP_DRAFTER=mtp)"
    except Exception as exc:  # noqa: BLE001
        return f"Form B state unreadable ({type(exc).__name__})"
    algo = getattr(worker, "speculative_algorithm", None)
    if algo is None or not algo.is_eagle() or algo.is_eagle3():
        return f"algorithm {algo} (NEXTN/EAGLE chain only)"
    if int(getattr(worker, "topk", 1) or 1) != 1:
        return f"topk {worker.topk} (chain only)"
    if getattr(worker, "hot_token_id", None) is not None:
        return "a --speculative-token-map is already installed"
    sa = getattr(worker, "server_args", None)
    if getattr(sa, "speculative_use_rejection_sampling", False):
        return "rejection sampling needs the full draft distribution"
    if getattr(worker, "_spec_solo_active", False) and not getattr(worker, "_spec_solo_is_host", False):
        return "solo shadow rank (no draft forward)"
    model = getattr(getattr(worker, "draft_runner", None), "model", None)
    head = getattr(model, "lm_head", None)
    w = getattr(head, "weight", None)
    if type(w).__name__ == "X3Weight":
        return "draft lm_head is packed EXL3 (its rows are not addressable one by one: the draft computes the full head)"
    if head is None or not isinstance(w, torch.Tensor) or w.dim() != 2:
        return f"draft lm_head {type(head).__name__} has no 2-D weight"
    if _mx_of(w) is not None:
        return None                                 # nemochonk-1220: an MXFP8 head (codes + blocked scales, the MX kernel)
    if w.dtype not in (torch.bfloat16, torch.float16):
        return f"draft lm_head weight is {w.dtype} (a 16-bit head only)"
    return None


def _bench(fn, iters: int = 20) -> float:
    for _ in range(3):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000.0 / iters


def _card_us(fn, device, iters: int = 20) -> str:
    """The card's own time of one call in us, for a kernel shorter than its launch: the calls are queued behind work that outlasts their launching (0.25 GiB for that moment). A
    leading "<" = the queue ran dry all the same, the host's launches are in the number."""
    fn()
    busy = torch.ones(64 << 20, dtype=torch.float32, device=device)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(16):
        busy.mul_(1.0)
    a.record()
    for _ in range(iters):
        fn()
    dry = a.query()
    b.record()
    b.synchronize()
    return f"{'<' if dry else ''}{a.elapsed_time(b) * 1000.0 / iters:.0f}"


def selftest(weight: torch.Tensor, ids: torch.Tensor, rows: int = 4, seed: int = 0) -> Tuple[float, bool]:
    """The kernel against the full head at the subset's columns on ``rows`` random rows: (max relative error, argmax identical)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    xdt = torch.bfloat16 if _mx_of(weight) is not None else weight.dtype     # an MXFP8 head: the draft's bf16 rows
    # float32 BY NAME (g1c audit: the default dtype is the model's inside a loader block)
    x = (torch.randn(rows, weight.shape[1], generator=g, dtype=torch.float32) * 0.5).to(device=weight.device, dtype=xdt)
    got = subset_logits(x, weight, ids).float()
    ref = subset_logits_reference(x, weight, ids)
    err = float(((got - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item())
    return err, bool(torch.equal(got.argmax(-1), ref.argmax(-1)))


def _full_head(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The full head the subset replaces (the bench's yardstick): the MXFP8 head's product (ml5_mxfp8.mx_linear: W8A16 by the decided
    activations, nemochonk-1222), the matmul otherwise."""
    mx = _mx_of(w)
    if mx is not None:
        from flliper.srt.models import ml5_mxfp8 as _mx

        return _mx.mx_linear(x, mx)
    return torch.matmul(x, w.t())


#: in how many of a hundred draft rows the screen has to find the exact best row, the start's 256 random and 256 peaked ones taken together
SCREEN_AGREEMENT = 99.0
#: below this it is no close call but a defect, of the copy or of a kernel: said as an error
SCREEN_DEFECT = 90.0


def _put_the_screen_in(head: "DraftVocabHead", w: torch.Tensor, ids: torch.Tensor) -> None:
    """The start's 2-bit screen into the draft's head, once it has shown that it finds the best row. If it misses too many the head stays without one and reads the list's rows exactly; the start goes on. What
    breaks in here (rows of another shape, no memory) ends the start as before."""
    # dvB: the 2-bit screen -- built here, held by the head, booked by the planner (formhp_construct, mtp post);
    # below SCREEN_AGREEMENT on random + peaked rows it is left out
    t_b = __import__("time").time()
    lv, sc = build_screen(_mx_of(w), ids)
    agree_r, agree_p, gaps = screen_selftest(w, ids, lv, sc)
    if screen_kernel() == "basalt":
        moved = basalt_copy(_mx_of(w), ids, lv, sc)     # nemochonk-1223: the planar copy goes with it; the hit rate is read again, with the kernel that serves
        if moved is not None:
            planar = (agree_r, agree_p)
            lv, sc, times = moved
            agree_r, agree_p, gaps = screen_selftest(w, ids, lv, sc)
            logger.info("%s SCREEN-KERNEL SELFTEST OK: Basalt's score_tile on the 2-bit copy keeps every row the q8 kernel keeps, 1 to 5 draft rows; agreement with the exact argmax "
                        "random %.2f%% -> %.2f%%, peaked %.2f%% -> %.2f%%; %s", MARK, planar[0], agree_r, planar[1], agree_p, times)
    agree = (agree_r + agree_p) / 2.0
    if agree < SCREEN_AGREEMENT:
        # "self-test" and "OFF": the words the start's closing line counts by (formhp_selftest_report)
        logger.log(logging.ERROR if agree < SCREEN_DEFECT else logging.WARNING,
                   "%s SCREEN OFF (self-test): the 2-bit copy of the list's %d rows, %d of them kept, finds the exact best row for %.2f %% of the draft rows (random %.2f, peaked %.2f; the exact gaps of the misses %s), less "
                   "than %.0f %%%s -- the draft reads every row of the list exactly, as with FLLIPER_ML5_DVOCAB_SCREEN=0: the same drafts or better ones, but each round takes a little longer. The %.1f MiB "
                   "booked for the copy stay free", MARK, int(ids.numel()), screen_keep(int(ids.numel())), agree, agree_r, agree_p, gaps, SCREEN_AGREEMENT,
                   f", and less than {SCREEN_DEFECT:.0f} %: no close call, the copy or a kernel is wrong" if agree < SCREEN_DEFECT else "", screen_bytes(int(ids.numel()), int(w.shape[1])) / 2**20)
        return
    head.screen = (lv, sc)
    xs = torch.randn(1, w.shape[1], device=w.device, dtype=torch.float32).to(torch.bfloat16)   # dtype BY NAME (g1c audit)
    rs_txt = rescore_selftest(_mx_of(w), ids, lv, sc)
    scr_us = _bench(lambda: subset_logits_screen(xs, _mx_of(w), ids, lv, sc))
    one_us = _bench(lambda: subset_logits_screen(xs, _mx_of(w), ids, lv, sc, rescore="one"))
    a_us = _bench(lambda: subset_logits(xs, w, ids))
    logger.info("%s SCREEN ON proxy_mib=%.1f candidates=%d agreement random=%.2f%% peaked=%.2f%% (misses' exact gaps %s) "
                "us_per_call screen=%.0f (screen kernel %s, rescore %s; with rescore=one %.0f) subset=%.0f at 1 row, built in %.1f s; %s "
                "(Basalt head_proxy, MIT; FLLIPER_ML5_DVOCAB_SCREEN, FLLIPER_ML5_DVOCAB_SCREEN_KERNEL, FLLIPER_ML5_DVOCAB_RESCORE)",
                MARK, sum(t.numel() * t.element_size() for t in (lv, sc)) / 2**20, screen_keep(int(ids.numel())), agree_r, agree_p, gaps, scr_us, screen_kernel(),
                rescore_kernel(), one_us, a_us, __import__("time").time() - t_b, rs_txt)


def install(worker) -> Optional[DraftVocabHead]:
    """After ``init_lm_head``: replace the draft's head by the subset head and set the worker's hot-token map. Returns the head or None
    (ineligible / file problem: a named OFF line, the full head stays)."""
    why = eligibility(worker)
    if why is not None:
        logger.info("%s OFF: %s (the drafter keeps the full head)", MARK, why)
        return None
    model = worker.draft_runner.model
    base = model.lm_head
    w = base.weight
    kind, meta = "?", {}
    try:
        sa = getattr(worker, "server_args", None)
        path, kind, pin, meta = source(int(w.shape[0]), int(w.shape[1]), str(getattr(sa, "speculative_draft_model_path", None) or getattr(sa, "model_path", "") or ""))
        ids_np = load_ids(path, int(w.shape[0]), sha256=pin)
    except (OSError, ValueError) as exc:
        logger.warning("%s OFF: %s (the drafter keeps the full head: four reads of %.0f MiB a round)", MARK, exc,
                       w.shape[0] * w.shape[1] * w.element_size() / 2**20)
        return None
    ids = torch.from_numpy(ids_np).to(device=w.device)
    head = DraftVocabHead(base, ids)
    err, same = (float("nan"), True)
    full_us = sub_us = float("nan")
    if w.is_cuda and not torch.cuda.is_current_stream_capturing():
        err, same = selftest(w, ids)
        if not (err < 2e-2 and same):
            logger.warning("%s OFF: selftest max_rel=%.2e argmax_same=%s (the drafter keeps the full head)", MARK, err, same)
            return None
        bs = max(1, int(getattr(worker.server_args, "max_running_requests", None) or 1))
        x = torch.zeros(bs, w.shape[1], dtype=torch.bfloat16 if _mx_of(w) is not None else w.dtype, device=w.device)
        full_us = _bench(lambda: _full_head(x, w))
        sub_us = _bench(lambda: subset_logits(x, w, ids))
        if _mx_of(w) is not None and screen_wanted() and _HAVE_TRITON:
            _put_the_screen_in(head, w, ids)
    model.lm_head = head
    worker.hot_token_id = ids
    full_mib = w.shape[0] * w.shape[1] * w.element_size() / 2**20
    sub_mib = ids.numel() * w.shape[1] * w.element_size() / 2**20
    phys_us = sub_mib * 2**20 / DRAM_BPS * 1e6
    src = kind + (f":{meta.get('tokenizer', '?')}" if meta else "")
    cov = (f" list_coverage={100.0 * float(meta['coverage_held_out']):.3f}% of held-out generated tokens ({meta.get('miss_per_1000_generated', '?')} misses a 1000: a "
           "miss costs that round's accepted length, never the output)") if meta.get("coverage_held_out") is not None else ""
    logger.info("%s ON source=%s ids=%d of %d head_read_mib=%.0f (full %.0f) head_us full=%.0f subset=%.0f (physics %.0f%s) per call, x4 a round "
                "(3 draft steps + the draft extend's last rows) -> saves ~%.2f ms a round; selftest max_rel=%.1e argmax_same=%s;%s "
                "the target verifies every token with its full head (output exact); Nutzen: DECODE-HOST-SPLIT gpu_draft_ms/gpu_dext_ms "
                "and the Decode batch accept len against FLLIPER_FORMHP_MTP_DRAFT_VOCAB=0",
                MARK, src, ids.numel(), w.shape[0], sub_mib, full_mib, full_us, sub_us, phys_us,
                f"; MXFP8 kernel {dvocab_kernel()} (FLLIPER_ML5_DVOCAB_KERNEL)" if _mx_of(w) is not None else "",
                max(0.0, (full_us - sub_us)) * 4 / 1000.0 if full_us == full_us else float("nan"), err, same, cov)
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "head_us", target=phys_us * 1.3, physics=phys_us,
                    cost=f"id map {ids.numel() * 8 / 2**20:.2f} MiB, no row copy", physics_src=f"{sub_mib:.0f} MiB / 1792 GB/s")
        if sub_us == sub_us:
            fe.observe(FE_NAME, sub_us)
            fe.observe(FE_NAME, full_us, key="full_head_us")
    except Exception:  # noqa: BLE001 -- the effect line never kills a boot
        pass
    return head
