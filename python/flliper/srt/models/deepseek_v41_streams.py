# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's hyper-connections over a prompt's streams that stay in fp16, on every card of a pipeline (kernels: layers/moe/formhp_csrc/formhp_ds41_streams.cuh, in the library of ``deepseek_v41_prompt_attn``).

WHY. The streams travel from card to card in fp16, four a token, each divided by a power of two of its own (``deepseek_v41_stage``). A sublayer used to widen a range of them, mix (ExLlamaV3's launches read fp32),
norm by torch, widen the same range once more, write, look for the new powers of two and round: nine to ten passes over 80 or 40 KiB a token, 3.1 us a row and block on a 3080 and 2.9 on a V100, a third of a block's dense
part (by the launches' times). :meth:`Streams.read` and :meth:`Streams.write` make three of it, compute in fp32 in the registers and need no copy of the range.

RIGHT OR NOT USED. The first use on a card holds both against torch over made-up rows (:meth:`Streams.probe`); a card that answers otherwise goes on as before, and that is said once. So does one whose library is not there.
``FLLIPER_DS41_STREAMS`` = 0: as before (read at every call of :func:`of`).

FROM: Basalt v0.10.0 (MIT) and ExLlamaV3 1.7.5 (MIT): what is taken of whom stands in the kernels' header."""

from __future__ import annotations

import ctypes
import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

import torch

from flliper.srt.models import deepseek_v41_prompt_attn as P

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-STREAMS", "FLLIPER_DS41_STREAMS"
HALF = torch.float16
_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
#: ... of :func:`of`: a card -> its :class:`Streams`, None = it goes on as before
_CARDS: Dict[int, Optional["Streams"]] = {}


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def of(device: Any, wait: bool = False) -> Optional["Streams"]:
    """The launches for this card; None = its library is not there (yet), it answers wrong, or switched off. ``wait`` = for the library (a stage's rehearsal: a prompt waits for no compiler)."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    if wait:                                                     # (switched off, too: the attention's kernel is in the same library, and whoever waits here waits for that one as well)
        P.prepare(device, wait=True)
    if not on():
        return None
    at = torch.cuda.current_device() if device.index is None else device.index
    if at not in _CARDS:
        if not wait and P._LIB.get(P.kind_of(device)) is None:
            P.prepare(device)
        run = P._LIB.get(P.kind_of(device))
        if run is None:
            return None                                          # (asked again at the next call: it may be under way)
        try:
            mine, t0 = Streams(run.lib), time.perf_counter()
            far = mine.probe(torch.device("cuda", at))
            _CARDS[at] = mine if all(v < 2e-3 for v in far) else None
            (logger.info if _CARDS[at] else logger.error)("%s %s on %s: %.1e (what a sublayer reads), %.1e (its weights), %.1e (the streams behind it) from the torch form, %.0f ms", MARK, "right" if _CARDS[at] else
                                                          "WRONG, the streams go through fp32 as before", device, *far, 1e3 * (time.perf_counter() - t0))
        except Exception as exc:  # noqa: BLE001 -- the way through fp32 computes the same
            _CARDS[at] = None
            logger.error("%s NOT IN USE on %s, the streams go through fp32 as before: %s: %s", MARK, device, type(exc).__name__, str(exc)[:300])
    return _CARDS[at]


class Streams:
    """``lib`` = a library with the two launches (a card's, or the tests' host simulation)."""

    def __init__(self, lib: Any):
        self._read, self._write = lib.formhp_ds41_streams_read, lib.formhp_ds41_streams_write
        self._read.argtypes, self._read.restype = [_P] * 7 + [_F, _F, _I] + [_P] * 5 + [_I, _I, _P], _I
        self._write.argtypes, self._write.restype = [_P, _P, _P, _I, _P, _P, _I, _I, _P], _I

    @staticmethod
    def _go(call: Any, h: torch.Tensor, args: Tuple[Any, ...], tensors: Tuple[torch.Tensor, ...]) -> None:
        if any(not t.is_contiguous() for t in tensors):
            raise ValueError(f"{MARK}: a tensor that does not lie in one piece among {[tuple(t.shape) for t in tensors]}")
        ptr = [a.data_ptr() if torch.is_tensor(a) else a for a in args]
        if h.is_cuda:
            with torch.cuda.device(h.device):
                code = call(*ptr, torch.cuda.current_stream(h.device).cuda_stream)
        else:
            code = call(*ptr, None)
        if code:
            raise RuntimeError(f"{MARK}: " + (f"the launch does not take streams {tuple(h.shape)}" if code == -1 else f"CUDA error {code}"))

    @staticmethod
    def fits(n: int, d: int) -> bool:
        """Streams of this many a token, this wide."""
        return n == 4 and d % 1280 == 0 and 1280 <= d <= 5120

    @staticmethod
    def takes(h: torch.Tensor) -> bool:
        T, n, d = (int(v) for v in h.shape)
        return 1 <= T <= 65535 and Streams.fits(n, d) and h.dtype == HALF

    def read(self, h: torch.Tensor, scale: torch.Tensor, pre: torch.Tensor, fn: torch.Tensor, hc_scale: torch.Tensor, base: torch.Tensor, weight: torch.Tensor, c: Any) -> Tuple[torch.Tensor, ...]:
        """Of the streams ``h`` fp16 [T, 4, D] times ``scale`` fp32 [T, 4]: (what the sublayer reads, fp16 [T, D] = ``rms(sum_i pre_i h_i) * weight``; the read weights for the next sublayer [T, 4]; the write
        weights [T, 4]; the mixing matrix [T, 4, 4]). ``pre`` fp32 [T, 4] = the read weights the sublayer before has left. ``c``: ``eps``, ``hc_eps``, ``hc_iters`` (V41Config)."""
        T, n, d = (int(v) for v in h.shape)
        if not self.takes(h) or tuple(fn.shape) != (24, 4 * d) or any(t.dtype != torch.float32 for t in (scale, pre, fn, hc_scale, base, weight)):
            raise ValueError(f"{MARK}: streams {tuple(h.shape)} {h.dtype} by {tuple(fn.shape)}")
        new = lambda *s: torch.empty(s, dtype=torch.float32, device=h.device)  # noqa: E731
        part, own, post, comb, x = new(T, 4, 25), new(T, 4), new(T, 4), new(T, 4, 4), torch.empty((T, d), dtype=HALF, device=h.device)
        given = (h, scale, pre, fn, hc_scale, base, weight)
        self._go(self._read, h, (*given, float(c.eps), float(c.hc_eps), int(c.hc_iters), part, own, post, comb, x, T, d), given)
        return x, own, post, comb

    def write(self, h: torch.Tensor, scale: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> None:
        """``h`` = ``post_j y + sum_i comb_ij h_i`` in place, each stream of a row divided by the power of two that brings its largest value to 2^14 .. 2^15; ``scale`` = these. ``y`` [T, D] fp16 or fp32."""
        T, _n, d = (int(v) for v in h.shape)
        if not self.takes(h) or y.dtype not in (HALF, torch.float32) or tuple(y.shape) != (T, d) or any(t.dtype != torch.float32 for t in (scale, post, comb)):
            raise ValueError(f"{MARK}: streams {tuple(h.shape)} {h.dtype} and an update {tuple(y.shape)} {y.dtype}")
        self._go(self._write, h, (h, scale, y, int(y.dtype == HALF), post, comb, T, d), (h, scale, y, post, comb))

    def probe(self, device: torch.device) -> Tuple[float, float, float]:
        """How far three rows of made-up streams are from the torch form (``V41Text.mixes``, ``collapse``, ``rms``, ``spread``): (what is read, the weights, the streams behind)."""
        from flliper.srt.models import deepseek_v41 as D

        T, W, g = 67, 5120, torch.Generator("cpu").manual_seed(4)
        plain = dict(dtype=torch.float32, device="cpu")          # (said at every tensor: while a server loads a model torch's default is the model's own type)
        made = lambda *s: torch.randn(s, generator=g, **plain)  # noqa: E731
        c = type("C", (), dict(hc=4, eps=1e-6, hc_eps=1e-6, hc_iters=20))()
        text = D.V41Text.__new__(D.V41Text)
        text.cfg = c
        h, scale = made(T, 4, W).mul_(3000.0).half(), torch.ldexp(torch.ones((T, 4), **plain), torch.randint(-12, 3, (T, 4), generator=g, device="cpu"))
        pre, fn, hs, base, weight = made(T, 4).abs(), made(24, 4 * W) * 0.01, torch.tensor([0.7, 1.3, 0.9], **plain), made(24), made(W).abs() + 0.5
        put = lambda t: t.to(device)  # noqa: E731
        full = put(h).float() * put(scale)[..., None]
        flat = full.flatten(1)
        want = text.balance((flat @ put(fn).T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.eps), put(hs), put(base))
        far = P.apart
        x, *got = self.read(put(h), put(scale), put(pre), put(fn), put(hs), put(base), put(weight), c)
        read = far(x, D.rms((put(pre)[..., None] * full).sum(1), put(weight), c.eps))
        y, now, s = put(made(T, W)), put(h).clone(), put(scale).clone()
        self.write(now, s, y, got[1], got[2])
        behind = far(now.float() * s[..., None], got[1][..., None] * y[:, None] + torch.einsum("tij,tid->tjd", got[2], full))
        return read, max(far(a, b) for a, b in zip(got, want)), behind
