# SPDX-License-Identifier: Apache-2.0
"""A token's raw K = V row goes from the packed product straight to its place in the ring of a DeepSeek-V4.1 round (``round_put``, layers/moe/formhp_csrc/formhp_ds41_round.cuh).

A block normed, turned and rounded the row in one launch (``deepseek_v41_step.raw_rows``) and copied it into the ring in a second one, whose place a third had worked out. Basalt (v0.10.0, MIT, attn_index_window.cu,
``kv_window_kernel``) writes it there at once; that launch is taken over, and a token may be of a conversation whose ring lies some bytes behind the first one's.

``FLLIPER_DS41_RING_ROW`` = 1 (default) | 0: row and copy one behind the other, as before. Read once, when a conversation's buffers are made; a launch that cannot be had or writes other rows (:func:`_wrong`) is not used, and
a line says so."""
from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Optional, Tuple

import torch

from flliper.srt.models import deepseek_v41_prompt_attn as P
from flliper.srt.models import deepseek_v41_round_attn as R

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-RING-ROW", "FLLIPER_DS41_RING_ROW"
#: what its rows may be off those of the torch form: rounded to e4m3 both, a value on the edge of two steps goes either way
APART = 5e-3


class Args(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("raw", "w", "c", "s", "ring", "at", "ring_from")), *((n, ctypes.c_int32) for n in ("T", "ring_rows", "half")), ("eps", ctypes.c_float)]


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


class RingRow:
    """The launch of one card (a test: of the host simulation, ``suffix`` = "_sim")."""

    def __init__(self, lib: Any, suffix: str = ""):
        self.run, size = getattr(lib, "formhp_ds41_put_run" + suffix), getattr(lib, "formhp_ds41_put_abi" + suffix)()
        if size != ctypes.sizeof(Args):
            raise RuntimeError(f"ABI drift: library {size} bytes, python {ctypes.sizeof(Args)}")
        self.run.argtypes, self.run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int

    def __call__(self, raw: torch.Tensor, weight: torch.Tensor, eps: float, turn: Tuple[torch.Tensor, torch.Tensor], ring: torch.Tensor, at: torch.Tensor, ring_from: Optional[torch.Tensor] = None) -> None:
        """The rows ``raw`` [T, D] (fp16 or fp32, as the product ``wkv`` made them) of the tokens at ``at`` int64 [T], as ``deepseek_v41_step.raw_rows`` has them, into ``ring`` fp32 [R, D]: position p at p modulo R.
        ``ring_from`` int64 [T] = how many bytes behind ``ring`` a token's own ring of as many rows begins; None = 0."""
        raw, weight, at, turn = raw.contiguous(), weight.contiguous(), at.contiguous(), tuple(v.contiguous() for v in turn)
        for name, t, kinds in (("rows", raw, (torch.float16, torch.float32)), ("weight", weight, (torch.float32,)), ("angles", turn[0], (torch.float32,)), ("angles", turn[1], (torch.float32,)),
                               ("ring", ring, (torch.float32,)), ("positions", at, (torch.int64,)), *((() if ring_from is None else (("offsets", ring_from, (torch.int64,)),)))):
            if t.dtype not in kinds:
                raise ValueError(f"{MARK}: the {name} have to be {' or '.join(str(k) for k in kinds)}, they are {t.dtype}")
        if tuple(raw.shape[1:]) != (P.DIM,) or tuple(ring.shape[1:]) != (P.DIM,) or not ring.is_contiguous():
            raise ValueError(f"{MARK}: rows of {tuple(raw.shape)} into a ring of {tuple(ring.shape)}, it is written for {P.DIM} values a row, in one piece")
        ring_from = None if ring_from is None else ring_from.contiguous()
        a = Args(raw.data_ptr(), weight.data_ptr(), turn[0].data_ptr(), turn[1].data_ptr(), ring.data_ptr(), at.data_ptr(), None if ring_from is None else ring_from.data_ptr(), int(raw.shape[0]), int(ring.shape[0]),
                 int(raw.dtype == torch.float16), float(eps))
        code = self.run(ctypes.byref(a), torch.cuda.current_stream(raw.device).cuda_stream if raw.is_cuda else None)
        if code:
            raise RuntimeError(f"{MARK}: {'it does not take these arguments' if code == -1 else f'the launch failed, CUDA error {code}'}")


def _wrong(put: RingRow, device: torch.device) -> str:
    """"" or why not. Made-up rows of several sizes, where the ring goes round between two of them, into two rings some bytes apart; what nobody writes has to stay."""
    from flliper.srt.models import deepseek_v41 as D

    g, T, rows, eps = torch.Generator("cpu").manual_seed(1), 5, 138, 1e-20
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    me = type("Turn", (), {"dim": P.TURN})()
    raw, w, a = made(T, P.DIM) * torch.logspace(-2, 2, T, dtype=torch.float32, device=device)[:, None], 1 + 0.1 * made(P.DIM), made(T, P.TURN // 2)
    turn, at = (a.cos(), a.sin()), torch.arange(7 * rows - 2, 7 * rows - 2 + T, device=device)
    for kind in (torch.float16, torch.float32):
        x = raw.to(kind)
        want = D.quant_e4m3(D.Rope.turn(me, D.rms(x, w, eps), turn))
        for behind in (None, torch.arange(T, device=device) % 2 * (rows + 3) * P.DIM * 4):
            place = torch.full((2 * rows + 3, P.DIM), 7.0, dtype=torch.float32, device=device)
            put(x, w, eps, turn, place[:rows], at, behind)
            here = at % rows + (0 if behind is None else behind // (P.DIM * 4))
            far = P.apart(place[here], want)
            if not far <= APART:
                return f"its rows are {far:.1e} off the torch form's"
            if int((place != 7.0).any(-1).sum()) != T:
                return "it writes where no token of the round stands"
    return ""


def of(t: Any) -> Optional[RingRow]:
    """For the rounds of the text ``t``; None = the row first and then the copy. Never inside a recording."""
    if t.device.type != "cuda":
        return None
    if not on():
        logger.info("%s off (%s=0): a round's raw rows are copied into the ring", MARK, ENV)
        return None
    put = R.brought(t, MARK, RingRow, lambda r: _wrong(r, t.device), "A round's raw rows are made and then copied into the ring, as before")
    if put is not None:
        logger.info("%s right: a round's raw rows are written straight into the ring (%s=0: made and then copied)", MARK, ENV)
    return put
