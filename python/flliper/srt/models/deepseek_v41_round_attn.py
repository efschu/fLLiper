# SPDX-License-Identifier: Apache-2.0
"""A DeepSeek-V4.1 decode round's attention in two launches (layers/moe/formhp_csrc/formhp_ds41_round.cuh) in the place of eight.

Between the packed product that makes the queries and the one that takes the heads' sums a block launched eight small kernels one behind the other: turn the queries, their products with the window and with the picked rows,
the weights, the two weighted sums, turn back and round, and put in order; and the block that names picks one more, which wrote the picked rows out in fp32. Each waited for the one before. Basalt (v0.10.0, MIT, attn_mqa.cu)
has two for a decode window: a block for 16 heads of a token and 64 of its rows, and one a head that puts these parts together. They stand in the library of the prompts' attention (deepseek_v41_prompt_attn), which walks
through all rows of a token in one block and is the longer way for a few tokens.

``FLLIPER_DS41_ROUND_ATTN`` = 1 (default): its products add up in fp32, as the launches do that it replaces; 16 = in fp16, as Basalt has it; 0 = the eight launches, as before. Read once, when a conversation's buffers are
made. Without the library, on another card's shapes, or if its answers to made-up tokens are others (:func:`_wrong`), the round keeps the eight, and a line says so."""
from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Callable, Optional, Tuple

import torch

from flliper.srt.models import deepseek_v41_prompt_attn as P

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-ROUND-ATTN", "FLLIPER_DS41_ROUND_ATTN"
#: rows of a block of the first launch (kRRows)
ROWS = 64
#: what its sums may be off those of the torch form: both are rounded to e4m3, a value on the edge of two steps goes either way
APART = 2e-2


class Args(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_void_p) for n in ("q", "c", "s", "ring", "at", "table", "pick", "seen", "sink", "ring_from", "table_from", "part", "ml", "out")), *((n, ctypes.c_int32) for n in ("T", "ring_rows", "own", "window", "G")),
                ("scale", ctypes.c_float), ("acc", ctypes.c_int32), ("parts", ctypes.c_int32)]


def adds_up_in() -> int:
    """32 or 16 = the bits the products add up in, 0 = the launches it replaces."""
    said = os.environ.get(ENV, "1").strip().lower()
    return 0 if said in ("0", "false", "off", "no") else 16 if said == "16" else 32


class RoundAttention:
    """The two launches of one card. ``lib`` = the prompts' library (a test: its host simulation, ``suffix`` = "_sim")."""

    def __init__(self, lib: Any, acc: int, suffix: str = ""):
        self.acc, self.run = acc, getattr(lib, "formhp_ds41_round_run" + suffix)
        size = getattr(lib, "formhp_ds41_round_abi" + suffix)()
        if size != ctypes.sizeof(Args):
            raise RuntimeError(f"ABI drift: library {size} bytes, python {ctypes.sizeof(Args)}")
        self.run.argtypes, self.run.restype = [ctypes.POINTER(Args), ctypes.c_void_p], ctypes.c_int

    def __call__(self, q: torch.Tensor, turn: Tuple[torch.Tensor, torch.Tensor], ring: torch.Tensor, at: torch.Tensor, sink: torch.Tensor, scale: float, window: int, groups: int,
                 table: Optional[torch.Tensor] = None, pick: Optional[torch.Tensor] = None, seen: Optional[torch.Tensor] = None, ring_rows: int = 0, ring_from: Optional[torch.Tensor] = None,
                 table_from: Optional[torch.Tensor] = None) -> torch.Tensor:
        """fp16 [groups, T, H / groups x D] of the queries ``q`` fp32 [T, H, D] (not turned) of the tokens at ``at`` int64 [T]: over the ``window`` rows of ``ring`` fp32 [R, D] up to each one's own (position p stands at
        p modulo R; what stands there of later tokens is not looked at) and the rows ``pick`` int64 [T, k] of the packed ``table`` (< 0 or >= ``seen`` [T] = none), with the heads' sinks; turned back and rounded as
        ``deepseek_v41.quant_e4m3`` does.

        Several conversations: ``ring`` and ``table`` are the first one's, ``ring_rows`` = the rows of ONE ring (0 = all of ``ring``), ``ring_from`` / ``table_from`` int64 [T] = how many bytes behind them a
        token's own begin (multiples of 16; None = 0). ``pick`` and ``seen`` count from there. A row behind ``seen`` is never read: there may be no memory."""
        T, own, dev = int(q.shape[0]), 0 if pick is None else int(pick.shape[1]), q.device
        q, ring, at, sink, turn = q.contiguous(), ring.contiguous(), at.contiguous(), sink.contiguous(), tuple(v.contiguous() for v in turn)
        if own:
            table, pick, seen = table.contiguous(), pick.contiguous(), seen.contiguous()
        ring_from, table_from = (None if v is None else v.contiguous() for v in (ring_from, table_from if own else None))
        ring_rows = int(ring_rows) or int(ring.shape[0])
        parts = -(-window // ROWS) + -(-own // ROWS)
        fp32 = lambda *s: torch.empty(s, dtype=torch.float32, device=dev)  # noqa: E731
        part, ml, out = fp32(T, P.HEADS, parts, P.DIM), fp32(T, P.HEADS, parts, 2), torch.empty((groups, T, P.HEADS // groups * P.DIM), dtype=torch.float16, device=dev)
        for name, t, kind in (("queries", q, torch.float32), ("ring", ring, torch.float32), ("sinks", sink, torch.float32), ("angles", turn[0], torch.float32), ("angles", turn[1], torch.float32),
                              ("positions", at, torch.int64), *((("picks", pick, torch.int64), ("limits", seen, torch.int64)) if own else ()),
                              *(("offsets", v, torch.int64) for v in (ring_from, table_from) if v is not None)):
            if t.dtype != kind:
                raise ValueError(f"{MARK}: the {name} have to be {kind}, they are {t.dtype}")
        ptr = lambda t: None if t is None or not own else t.data_ptr()  # noqa: E731
        a = Args(q.data_ptr(), turn[0].data_ptr(), turn[1].data_ptr(), ring.data_ptr(), at.data_ptr(), ptr(table), ptr(pick), ptr(seen), sink.data_ptr(), None if ring_from is None else ring_from.data_ptr(), ptr(table_from),
                 part.data_ptr(), ml.data_ptr(), out.data_ptr(), T, ring_rows, own, int(window), P.HEADS // groups, float(scale), self.acc, parts)
        code = self.run(ctypes.byref(a), torch.cuda.current_stream(dev).cuda_stream if q.is_cuda else None)
        if code:
            raise RuntimeError(f"{MARK}: {'it does not take these arguments' if code == -1 else f'the launch failed, CUDA error {code}'}")
        return out


def fits(c: Any) -> str:
    """"" or why a model's attention is not what the kernels are written for."""
    if (c.heads, c.head_dim, c.rope_dim) != (P.HEADS, P.DIM, P.TURN) or P.HEADS % c.groups:
        return f"it is written for {P.HEADS} heads x {P.DIM} values, {P.TURN} of them turned, and the model has {c.heads} x {c.head_dim}, {c.rope_dim}, in {c.groups} output groups"
    return ""


def _wrong(run: RoundAttention, device: torch.device, tokens: Tuple[int, ...] = (3, 1), several: int = 24) -> str:
    """"" or why not. Made-up tokens in the middle of a conversation (the ring goes round between them, later tokens' rows stand in it) and at its start, with picks that are none, against the rule in torch; then ``several``
    tokens (0 = leave it out) of two conversations in one launch, the later one's first, whose rings and tables lie some rows apart."""
    from flliper.srt.models import deepseek_v41 as D

    g = torch.Generator("cpu").manual_seed(1)
    made = lambda *s: torch.randn(s, generator=g, dtype=torch.float32, device="cpu").to(device)  # noqa: E731
    H, W, rows, held, window, groups = P.HEADS, P.DIM, 138, 900, 128, 8
    me = type("Turn", (), {"dim": P.TURN})()
    rings, tables, sink = D.quant_e4m3(made(2 * (rows + 3), W)).view(2, rows + 3, W), D.pack_rows(made(2 * (held + 5), W)).view(2, held + 5, -1), made(H)
    for T, talks, own in (*((T, 1, own) for T in tokens for own in (512, 0)), *((several, 2, own) for own in (512, 0) if several)):
        start = 5 * rows - 2 if own else 0
        who = torch.zeros(T, dtype=torch.int64, device=device)
        at = torch.arange(start, start + T, device=device)
        if talks > 1:                                            # (the other one is still shorter than the window)
            who[: T - T // 2] = 1
            at = torch.cat([at[: T - T // 2], torch.arange(40, 40 + T // 2, device=device)])
        q, a = made(T, H, W), made(T, P.TURN // 2)
        turn = (a.cos(), a.sin())
        pick = seen = None
        back = at[:, None] - torch.arange(window, device=device)
        near, free = rings[who[:, None], back.clamp_min(0) % rows], back < 0
        if own:
            pick = torch.stack([torch.randperm(held, generator=g)[:own] for _ in range(T)]).to(device)
            pick[:, -5:] = -1
            seen = torch.full((T,), 700, device=device) + torch.arange(T, device=device)
            near = torch.cat([near, D.unpack_rows(tables[who[:, None], pick.clamp_min(0)].flatten(0, 1)).view(T, own, W)], 1)
            free = torch.cat([free, (pick < 0) | (pick >= seen[:, None])], 1)
        s = (D.Rope.turn(me, q, turn) @ near.transpose(1, 2) * W ** -0.5).masked_fill(free[:, None], -torch.inf)
        s = torch.cat([s, sink[None, :, None].expand(T, -1, 1)], -1).softmax(-1)[..., :-1]
        want = D.quant_e4m3(D.Rope.turn(me, s @ near, turn, back=True).reshape(T, groups, -1)).transpose(0, 1)
        apart = {} if talks == 1 else {"ring_rows": rows, "ring_from": who * (rows + 3) * W * 4, "table_from": who * (held + 5) * int(tables.shape[-1]) if own else None}
        far = P.apart(run(q, turn, rings[0, :rows], at, sink, W ** -0.5, window, groups, tables[0] if own else None, pick, seen, **apart), want)
        if not far <= APART:
            return f"its sums for {T} token(s) of {talks} conversation(s) at position {start} are {far:.1e} off the torch form's"
    return ""


def library(device: torch.device) -> Tuple[Any, str]:
    """(the prompts' library, in which a round's launches stand as well, or None; why not). Never inside a recording."""
    P.prepare(device, wait=True)                                 # (built or loaded by now, or on its way)
    if P.kind_of(device) != "cuda":
        return None, f"there is no code for a card of compute capability {'.'.join(str(v) for v in torch.cuda.get_device_capability(device))}"
    loaded = P._LIB.get("cuda")
    return (None, "the library of the prompts' attention cannot be had") if loaded is None else (loaded.lib, "")


def brought(t: Any, mark: str, make: Callable[[Any], Any], wrong: Callable[[Any], str], without: str) -> Any:
    """A launch of the round for the text ``t``: ``make(library)`` once ``wrong`` of it is ""; None = not in use, and the line says why and what goes on in its place (``without``)."""
    run, why = None, fits(t.cfg)
    if not why:
        try:
            lib, why = library(t.device)
            if lib is not None:
                run = make(lib)
                why = wrong(run)
        except Exception as exc:  # noqa: BLE001 -- a start does not end for a faster kernel: said, and what it had goes on
            why = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
    if why:
        logger.error("%s NOT IN USE: %s. %s", mark, why, without)
        return None
    return run


def of(t: Any) -> Optional[RoundAttention]:
    """For the rounds of the text ``t``; None = the eight launches. Never inside a recording."""
    acc = adds_up_in()
    if t.device.type != "cuda":
        return None
    if not acc:
        logger.info("%s off (%s=0): a round's attention in eight launches a block", MARK, ENV)
        return None
    run = brought(t, MARK, lambda lib: RoundAttention(lib, acc), lambda r: _wrong(r, t.device), "A round's attention takes eight launches a block, as before")
    if run is not None:
        logger.info("%s right: a round's attention in two launches a block, sums in fp%d (%s=0: in eight)", MARK, acc, ENV)
    return run
