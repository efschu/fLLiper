# SPDX-License-Identifier: Apache-2.0
"""A sublayer's update goes into the four streams of a DeepSeek-V4.1 round, and what the next sublayer reads of them is made in the same launch (``round_turn``, layers/moe/formhp_csrc/formhp_ds41_round.cuh).

A block wrote the update (``deepseek_v41_kernels.write``), and the next launch read the four streams it had just stored twice over, once for the norm and once for the values (``read_rms``): twice a block. The mixed streams
are in the registers of the launch that writes them, so it sums them up by the read weights, norms them and stores both. ExLlamaV3 (hc_fuse.cuh, MIT) folds such pairs of a decode round, too, and measured 6 to 11 % of these
launches for one row and nothing from eight rows on; it does not fold where the read weights are the sublayer's before, as DeepSeek-V4.1 has them, so this launch is ours.

Between two blocks it is only taken where nothing changes the streams in between (:meth:`deepseek_v41_step.Fixed.step`: the Engram rows do).

AN UPDATE IN ITS PARTS (:class:`Owed`). Three launches stood between a sublayer's last product and this one, 5 us a block: the routed experts' rows widened from bf16, the shared expert's added, and the direction a request
wants less of taken out (srt/projection), which also stood behind the attention, 2 us, whether a request asked for it or not. ``round_close`` is the same launch with these in front: a token's row is in its registers
anyway, and where the strength is 0 nothing is computed for it. It also leaves what the experts are asked with in bf16, a launch of its own before.

``FLLIPER_DS41_WRITE_WHOLE`` = 1 (default) | 0: the update is put together first. It needs the launch below.

``FLLIPER_DS41_WRITE_READ`` = 1 (default) | 0: two launches, as before. Read once, when a conversation's buffers are made; a launch that cannot be had or whose streams are others (:func:`_wrong`) is not used, and a line says
so."""
from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, List, Optional, Tuple

import torch

from flliper.srt.models import deepseek_v41_prompt_attn as P
from flliper.srt.models import deepseek_v41_round_attn as R

logger = logging.getLogger(__name__)
MARK, ENV, ENV_WHOLE = "DS41-WRITE-READ", "FLLIPER_DS41_WRITE_READ", "FLLIPER_DS41_WRITE_WHOLE"
#: what its streams may be off the torch form's: sums of the same products in another order
APART = 1e-5
#: values of a stream at the most (4 kTVec kTThreads)
WIDEST = 6144


class Args(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("y", "h", "post", "comb", "pre", "w", "to", "x32", "x16")), ("T", ctypes.c_int32), ("D", ctypes.c_int32), ("eps", ctypes.c_float)]


class CloseArgs(ctypes.Structure):
    _fields_ = [("turn", Args), *((n, ctypes.c_void_p) for n in ("y16", "more", "direction", "strength", "xb")), ("gain", ctypes.c_float), ("per", ctypes.c_int32)]


def on(env: str = ENV) -> bool:
    return os.environ.get(env, "1").strip().lower() not in ("0", "false", "off", "no")


class Owed:
    """A sublayer's update that nobody has put together yet: ``y`` [T, D] in fp32 or bf16, ``more`` fp32 [T, D] to add or None, ``terms`` = what srt/projection takes out of the sum (``Runtime.terms``) or None."""

    def __init__(self, y: torch.Tensor, more: Optional[torch.Tensor] = None):
        self.y, self.more, self.terms = y, more, None

    def paid(self) -> torch.Tensor:
        """The update as one tensor, launch by launch."""
        y = self.y.float()
        y = y if self.more is None else y + self.more
        if self.terms is None:
            return y
        from flliper.srt.projection.kernel import project_rows_

        return project_rows_(y, *self.terms)


class WriteRead:
    """The launch of one card (a test: of the host simulation, ``suffix`` = "_sim")."""

    def __init__(self, lib: Any, suffix: str = ""):
        self.run, size = getattr(lib, "formhp_ds41_turn_run" + suffix), getattr(lib, "formhp_ds41_turn_abi" + suffix)()
        if size != ctypes.sizeof(Args):
            raise RuntimeError(f"ABI drift: library {size} bytes, python {ctypes.sizeof(Args)}")
        self.run.argtypes, self.run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int
        self.close, size = getattr(lib, "formhp_ds41_close_run" + suffix), getattr(lib, "formhp_ds41_close_abi" + suffix)()
        if size != ctypes.sizeof(CloseArgs):
            raise RuntimeError(f"ABI drift: library {size} bytes, python {ctypes.sizeof(CloseArgs)}")
        self.close.argtypes, self.close.restype = [ctypes.POINTER(CloseArgs), ctypes.c_void_p], ctypes.c_int
        #: are updates taken in their parts (:meth:`whole`)?
        self.closes = False

    def __call__(self, y: torch.Tensor, h: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """The streams ``h`` [T, 4, D] behind the update ``y`` [T, D] (``deepseek_v41_kernels.write``), and what is read of them by ``pre`` [T, 4], normed by ``weight`` [D], in fp32 and in fp16
        (``deepseek_v41_kernels.read_rms``). All fp32."""
        ts = [v.contiguous() for v in (y, h, post, comb, pre, weight)]
        if any(v.dtype != torch.float32 for v in ts):
            raise ValueError(f"{MARK}: everything it reads has to be fp32, it is {[str(v.dtype) for v in ts]}")
        T, D = int(h.shape[0]), int(h.shape[-1])
        if [tuple(v.shape) for v in ts] != [(T, D), (T, 4, D), (T, 4), (T, 4, 4), (T, 4), (D,)]:
            raise ValueError(f"{MARK}: shapes {[tuple(v.shape) for v in ts]}")
        to, x32, x16 = torch.empty_like(ts[1]), torch.empty_like(ts[0]), torch.empty((T, D), dtype=torch.float16, device=h.device)
        a = Args(*(v.data_ptr() for v in (*ts, to, x32, x16)), T, D, float(eps))
        code = self.run(ctypes.byref(a), torch.cuda.current_stream(h.device).cuda_stream if h.is_cuda else None)
        if code:
            raise RuntimeError(f"{MARK}: {'it does not take these arguments' if code == -1 else f'the launch failed, CUDA error {code}'}")
        return to, (x32, x16)


    def whole(self, y: Owed, h: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float, bf16: bool = False) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """:meth:`__call__` of an update in its parts. ``bf16``: what is read of the streams a third time, in bf16."""
        ts = [v.contiguous() for v in (h, post, comb, pre, weight)]
        T, D = int(h.shape[0]), int(h.shape[-1])
        d, strength, gain, per = y.terms or (None, None, 0.0, 1)
        rows = [v.contiguous() for v in (y.y, y.more) if v is not None]
        if any(v.dtype != torch.float32 for v in (*ts, *rows[1:], *(v for v in (d, strength) if v is not None))) or rows[0].dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{MARK}: an update in {[str(v.dtype) for v in rows]} into streams in {[str(v.dtype) for v in ts]}")
        if [tuple(v.shape) for v in ts] != [(T, 4, D), (T, 4), (T, 4, 4), (T, 4), (D,)] or any(tuple(v.shape) != (T, D) for v in rows) or d is not None and (tuple(d.shape) != (D,) or (T - 1) // int(per) >= strength.numel()):
            raise ValueError(f"{MARK}: shapes {[tuple(v.shape) for v in (*rows, *ts)]}")
        d, strength = (None if v is None else v.contiguous() for v in (d, strength))
        to, x32, x16, xb = torch.empty_like(ts[0]), *(torch.empty((T, D), dtype=k, device=h.device) for k in (torch.float32, torch.float16)), torch.empty((T, D), dtype=torch.bfloat16, device=h.device) if bf16 else None
        at = lambda v: None if v is None else v.data_ptr()  # noqa: E731
        half = rows[0].dtype == torch.bfloat16
        a = CloseArgs(Args(None if half else at(rows[0]), *(at(v) for v in (*ts, to, x32, x16)), T, D, float(eps)), at(rows[0]) if half else None, at(rows[1]) if len(rows) > 1 else None, at(d), at(strength), at(xb), float(gain),
                      int(per))
        code = self.close(ctypes.byref(a), torch.cuda.current_stream(h.device).cuda_stream if h.is_cuda else None)
        if code:
            raise RuntimeError(f"{MARK}: {'it does not take these arguments' if code == -1 else f'the launch failed, CUDA error {code}'}")
        return to, ((x32, x16) if xb is None else (x32, x16, xb))


def _wrong_whole(turn: WriteRead, width: int, eps: float, device: torch.device, tokens: Tuple[int, ...] = (4, 1)) -> str:
    """"" or why updates are not taken in their parts: every kind of them against the same one put together by torch and written by the launch that is known to be right."""
    from flliper.srt.projection.kernel import project_rows_reference

    g = torch.Generator("cpu").manual_seed(3)
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    d = made(width)
    d, strengths = d / d.norm(), torch.tensor([0.0, 0.8], dtype=torch.float32, device=device)
    for T in tokens:
        y, more, h, post, comb, pre, w = made(T, width), made(T, width), made(T, 4, width) * 3, made(T, 4), made(T, 4, 4), made(T, 4), 1 + 0.1 * made(width)
        y = y + 2.0 * d                                      # (something to take out)
        for half, added, terms in ((True, True, (d, strengths, 1.0, max(1, T // 2))), (True, True, None), (False, False, (d, strengths, 1.0, max(1, T // 2))), (False, False, (d, strengths[1:], 0.5, 1 << 30))):
            owed = Owed(y.to(torch.bfloat16) if half else y, more if added else None)
            owed.terms = terms
            true = owed.y.float() + (more if added else 0.0)
            true = true if terms is None else project_rows_reference(true.clone(), *terms)
            (to, x), (got, xs) = turn(true, h, post, comb, pre, w, eps), turn.whole(owed, h, post, comb, pre, w, eps, bf16=half)
            for what, a, b, most in (("streams", got, to, APART), ("rows", xs[0], x[0], APART), ("rows in fp16", xs[1], x[1], 1e-3), *((("rows in bf16", xs[2].float(), xs[0].to(torch.bfloat16).float(), 0.0),) if half else ())):
                far = P.apart(a, b)
                if not far <= most:
                    return f"its {what} behind an update of {1 + added} part(s) in {owed.y.dtype} for {T} token(s) are {far:.1e} off"
    return ""


def _wrong(turn: WriteRead, width: int, eps: float, device: torch.device, tokens: Tuple[int, ...] = (3, 1)) -> str:
    """"" or why not: made-up streams of the model's width against the torch forms, part by part."""
    from flliper.srt.models import deepseek_v41 as D

    g = torch.Generator("cpu").manual_seed(1)
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    for T in tokens:
        y, h, post, comb, pre, w = made(T, width), made(T, 4, width) * 3, made(T, 4), made(T, 4, 4), made(T, 4), 1 + 0.1 * made(width)
        to = post[..., None] * y[:, None] + torch.einsum("tij,tid->tjd", comb, h)
        x = D.rms((pre[..., None] * to).sum(1), w, eps)
        got, (x32, x16) = turn(y, h, post, comb, pre, w, eps)
        for what, a, b, most in (("streams", got, to, APART), ("rows", x32, x, APART), ("rows in fp16", x16, x, 1e-3)):
            far = P.apart(a, b)
            if not far <= most:
                return f"its {what} for {T} token(s) are {far:.1e} off the torch form's"
    return ""


def of(t: Any) -> Optional[WriteRead]:
    """For the rounds of the text ``t``; None = the write and then the read. Never inside a recording."""
    if t.device.type != "cuda":
        return None
    if not on():
        logger.info("%s off (%s=0): a round's streams are written in one launch and read in the next", MARK, ENV)
        return None
    without, c = "A round's streams are written in one launch and read in the next, as before", t.cfg
    if c.hc != 4 or c.hidden % 4 or c.hidden > WIDEST:
        logger.error("%s NOT IN USE: it is written for four streams of at most %d values, the model has %d of %d. %s", MARK, WIDEST, c.hc, c.hidden, without)
        return None
    turn = R.brought(t, MARK, WriteRead, lambda r: _wrong(r, c.hidden, c.eps, t.device), without)
    if turn is not None:
        why = f"{ENV_WHOLE}=0" if not on(ENV_WHOLE) else ""
        try:
            why = why or _wrong_whole(turn, c.hidden, c.eps, t.device)
        except Exception as exc:  # noqa: BLE001 -- a start does not end for it: said, and the update is put together first
            why = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
        turn.closes = not why
        logger.info("%s right: a round's streams are written and read in one launch (%s=0: in two), %s", MARK, ENV, f"which puts the update together as well ({ENV_WHOLE}=0: in launches of its own)" if not why else
                    f"the update is put together before ({why})")
    return turn
