# SPDX-License-Identifier: Apache-2.0
"""A DeepSeek-V4.1 round's hyper-connection coefficients are computed BESIDE the sublayer that does not read them.

A sublayer reads the four streams with the weights the one before it left (``deepseek_v41_step.read``). What it computes of its own streams -- how its update is spread over them, how they mix, what the next
sublayer reads them with -- nobody asks for before its update is there. The round still ran these launches first, two of them a sublayer and four a block, and the attention or the router behind them waited.

Here they go to a side stream once the streams stand, and the main stream meets them where it writes the update. Same kernels, same input, same numbers; only their order in time changes. The place for their results is
taken on the main stream, so a recording needs no memory pool of the side stream's, and it is held until the two streams have met.

Third-party projects: Basalt v0.10.0 (MIT), src/models/deepseek41/session_step.cpp (``mix_st_``: "each sublayer's mixes run beside its collapse: only its expansion reads them") -- the order, and that the collapse is
launched first; no code of it. The guard that sees a launch on the wrong stream is this tree's (formhp_window_fork.tail).

``FLLIPER_DS41_MIX_BESIDE`` = 1 (default) | 0: one after the other on the main stream, as before. Read once, when a conversation's buffers are made. A side stream that cannot be had, and one whose answers are others or
come too late (:func:`_wrong`), leave the round as it was, and a line says so."""
from __future__ import annotations

import logging
import os
from typing import Any, Optional, Tuple

import torch

from flliper.srt.models import deepseek_v41_kernels as K

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-BESIDE", "FLLIPER_DS41_MIX_BESIDE"
#: what the coefficients may be off in the check: the same kernels over the same numbers
APART = 1e-5


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


class Beside:
    """The side stream of one card, and what was started on it."""

    def __init__(self, stream: Any):
        self.stream = stream
        #: why the launches are back on the main stream; None = they are not
        self.off: Optional[str] = None

    def start(self, t: Any, h: torch.Tensor, name: str) -> "Started":
        """The coefficients ``name`` (``layers.3.hc_attn``) of the streams ``h`` fp32 [T, n, D], as ``V41Text.mixes`` has them. Whoever calls keeps ``h`` until :meth:`Started.join`; what else the side stream
        reads and writes is kept here: the main stream would hand its place to the next launch."""
        from flliper.srt.formhp_window_fork import tail

        c, T, n = t.cfg, int(h.shape[0]), int(h.shape[1])
        fn, scale, base = (t.get(f"{name}_{k}") for k in ("fn", "scale", "base"))
        m, pre, post, comb = (torch.empty(s, dtype=torch.float32, device=h.device) for s in ((K.room_between(T, n),), (T, n), (T, n), (T, n, n)))

        def launch() -> None:
            K.mixes(h.flatten(1), fn, scale, base, n, c.hc_iters, c.eps, c.hc_eps, between=m, out=(pre, post, comb))

        main = torch.cuda.current_stream(h.device)
        if self.off is None:
            self.stream.wait_stream(main)
            before = tail(main)
            with torch.cuda.stream(self.stream):
                launch()
            if tail(main) == before:
                return Started(self.stream, main, (m, fn, scale, base), (pre, post, comb))
            self.off = "a launch went to the main stream"        # (it could read what the side stream has not written yet)
            logger.error("%s OFF: %s, at %s: it is done again there, and the blocks behind it run one after the other", MARK, self.off, name)
            main.wait_stream(self.stream)
        launch()
        return Started(None, main, (), (pre, post, comb))


class Started:
    def __init__(self, side: Any, main: Any, held: Tuple[torch.Tensor, ...], got: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        self.side, self.main, self.held, self.got = side, main, held, got

    def join(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(read weights of the next sublayer, write weights, mixing matrix); what the main stream launches from here on comes behind them."""
        if self.side is not None:
            self.main.wait_stream(self.side)
            self.side, self.held = None, ()
        return self.got


def _wrong(b: Beside, t: Any, name: str, device: torch.device) -> str:
    """"" or why not. The coefficients of made-up streams with the weights ``name``, against the ones computed on the main stream, once with the main stream late (the side stream has to wait for the streams) and once with the
    side stream late (the main stream has to wait for the coefficients)."""
    c, g = t.cfg, torch.Generator("cpu").manual_seed(1)
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    width = int(t.get(name + "_fn").shape[1]) // c.hc
    h, y, work = made(3, c.hc, width), made(3, width), made(1024, 1024)
    turns = [torch.empty_like(work) for _ in range(2)]                  # (no memory of the side stream's own)

    def busy() -> None:
        for i in range(24):
            torch.mm(work, work, out=turns[i % 2])

    first = t.mixes(h, name)
    want = (first[0], K.write(y, h, first[1], first[2]))
    for late in ("main", "side"):
        streams = torch.full_like(h, torch.nan)
        spoilt = [torch.full(tuple(v.shape), torch.nan, dtype=torch.float32, device=device) for v in first]
        del spoilt                                              # (what is taken next is likely to stand there)
        if late == "main":
            busy()
        else:
            with torch.cuda.stream(b.stream):
                busy()
        streams.copy_(h)
        pre, post, comb = b.start(t, streams, name).join()
        got = (pre + 0.0, K.write(y, streams, post, comb))
        if b.off is not None:
            return b.off
        for a, w in zip(got, want):
            far = float((a - w).norm() / w.norm())
            if not far <= APART:                                 # (no number is no answer either)
                return f"its coefficients are {far:.1e} off those of the main stream, with the {late} stream late"
    return ""


def of(t: Any, name: str) -> Optional[Beside]:
    """For the rounds of the text ``t``; None = its blocks run as before. ``name`` = the coefficients that are tried (``layers.0.hc_attn``). Never inside a recording."""
    device = t.device
    if device.type != "cuda":
        return None
    if not on():
        logger.info("%s off (%s=0): a round's hyper-connections run in front of their sublayers", MARK, ENV)
        return None
    try:
        from flliper.srt.layers.attention.formhp_commit_graph import private_capture_stream

        b = Beside(private_capture_stream(device))
        why = _wrong(b, t, name, device)
    except Exception as exc:  # noqa: BLE001 -- a start does not end for an order of launches: said, and they stay where they were
        why = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
    if why:
        logger.error("%s NOT IN USE: %s. A round's hyper-connections run in front of their sublayers, as before", MARK, why)
        return None
    logger.info("%s right: a round's hyper-connections are computed beside the sublayers that do not read them, four launches a block off the main stream (%s=0: in front of them)", MARK, ENV)
    return b
