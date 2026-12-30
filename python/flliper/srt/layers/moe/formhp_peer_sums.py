# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEER-SUMS: a partner card's part of a prompt's sub-chunk is added up in one buffer (GGUF experts only).

WHY. A sub-chunk of 2 048 rows had its sums three times over: those of the card's own experts, those of the experts staged out of host RAM, and the two added up, fp32 each, and the staged ones were rounded to bf16
on their way. And every call turned the rows it was sent into fp16 for itself. Counted from the code and seen in the peak of a pass (V100, 2 000 rows: 136 MiB counted, 137 seen).

WHAT. The card's own experts write the sums, the staged ones are added where they stand (``gguf_tiles`` and ``gguf_fused_sm70`` add of themselves), in fp32 to the end. The rows are turned into fp16 once, in the place they came
in: they are this card's copy, and nobody reads them as bf16 any more. 5120 values a row and 2 048 rows: 40 MiB less for the sums, 20 for the rows.

THE ROOM IS SMALLER, SO THE OTHER WAY HAS TO FIT, TOO. Where those kernels do not serve -- switched off in the running server, another type, not right on this card -- the kernels with 8-bit activations compute, which take several times
as much a row. They get as few rows at a time as fit where the others would have worked (:func:`rows_beside`), and every piece is added to the same sums. Slow, and nothing is taken that nobody has booked. That is why there is no way
back to the three buffers while the server runs: ``FLLIPER_FORMHP_PEER_SUMS`` = 0 is read once, at the start.

ORDER. All calls and the answer's rounding go out on one stream, each behind the one before. Should one of them ever come from another stream, that one waits for everybody who used the sums before it, writer or reader
(:meth:`Sums.behind`): none reads what is not finished, no two add at once.

The sums of a sub-chunk go before the next one's are made: the window kept them until then, and at that moment there were two again.

A CALL THAT FAILS may have added a part. Nobody can take that out again, so the sums begin anew with the card's own experts and the host computes the staged ones, as it does whenever a card's share fails.

Third-party projects: none taken; that a kernel adds into the window's sums is what the host card does (``formhp_tier_calls``)."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional

import torch

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-PEER-SUMS", "FLLIPER_FORMHP_PEER_SUMS"
#: bf16's last value in front of fp16's largest, 65504 (which bf16 rounds up to a number that is none in fp16)
LARGEST = 65280.0
#: bytes a value of a row takes on the card while its sub-chunk is computed: the row, its sums, the answer. (``formhp_peer_vram.ROW_BYTES_PER_HIDDEN`` has it for three buffers of sums.)
ROW_BYTES = 2 + 4 + 2
#: the fewest rows the other kernels are given at a time
LEAST = 16

_ON: Dict[str, bool] = {}


def on() -> bool:
    """Read once: experts may live where the second and the third buffer stood, there is no way back to them."""
    if "on" not in _ON:
        _ON["on"] = os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")
    return _ON["on"]


def kind_of(experts: Any) -> str:
    """"rtx" (GGUF experts in this tree's arenas), "v100" (in 1Cat's library), or "" = another format's: nothing of this file is for them."""
    try:
        from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

        if ga.arith() != "llama":                                # (a16: the measuring switch)
            return ""
        blocks = getattr(getattr(experts, "arenas", None), "blocks", None)
        some = list(blocks.values()) if isinstance(blocks, dict) else []
        if some and all(isinstance(b, ga.GgufArenaBlock) for b in some):
            return "rtx"
        lib = getattr(experts, "lib", None)
        if lib is not None and str(getattr(lib, "fmt", "")) == "gguf" and getattr(lib, "adds_into", False) and getattr(lib, "act", "") != "fp16":
            return "v100"                                        # (a measuring switch of the library's own: fp16 all the way, dense over the layer)
    except Exception as exc:  # noqa: BLE001 -- the three buffers serve every format
        logger.warning("%s not in use: the experts' format could not be asked (%s: %s)", MARK, type(exc).__name__, exc)
    return ""


def why_not(experts: Any) -> str:
    """Why :func:`kind_of` has none for these experts, or the switch is off, in a start of GGUF experts; "" = they are another format's, and nobody expected this to serve them."""
    try:
        from flliper.srt import formhp_expert_format as ef
        from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

        blocks, lib = getattr(getattr(experts, "arenas", None), "blocks", None), getattr(experts, "lib", None)
        ours = [isinstance(b, ga.GgufArenaBlock) for b in blocks.values()] if isinstance(blocks, dict) else []
        if not any(ours) and str(getattr(lib, "fmt", "")) != "gguf" and str(getattr(ef.current(), "name", "")) != "gguf":
            return ""
        if not on():
            return f"{ENV}=0 at the start"
        if ga.arith() != "llama":
            return f"this start's arithmetic is {ga.arith()}, a measuring switch"
        if lib is not None:
            return f"this card's library ({type(lib).__name__}, format {getattr(lib, 'fmt', '?')}, arithmetic {getattr(lib, 'act', '?')}) does not add into sums it is given"
        return f"{sum(ours)} of {len(ours)} layers of this card's experts ({type(experts).__name__}) lie in GGUF arenas"
    except Exception as exc:  # noqa: BLE001 -- a line of the log
        return f"it could not be asked ({type(exc).__name__}: {exc})"


def once_fp16(h: torch.Tensor) -> torch.Tensor:
    """The rows in fp16, in the memory they came in as bf16; other rows as they are. A number too large for fp16 becomes the largest, as in the kernels; what is no number stays none."""
    if h.dtype != torch.bfloat16:
        return h
    there = h.view(torch.float16)
    there.copy_(h.clamp_(-LARGEST, LARGEST))
    return there


def work_bytes(kind: str, rows: int, top_k: int, places: int, hidden: int, inter: int) -> int:
    """What the kernels that add take beside the sums, for ``rows`` rows that come in fp16."""
    if kind == "v100":
        from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as fused

        return fused.work_bytes(rows, top_k, hidden, inter) - int(rows) * int(hidden) * 2
    from flliper.srt.expfmt.kernel_impl import gguf_tiles as tiles

    return tiles.work_bytes(rows, top_k, places, hidden, inter, fp16=True)


def room_bytes(kind: str, rows: int, top_k: int, places: int, hidden: int, inter: int) -> int:
    """What a sub-chunk of ``rows`` rows takes on a card at the most while its experts are computed, whichever kernel serves, for whoever books it: the rows and the next sub-chunk's, which come over meanwhile, the sums, the kernels'
    area, and the answer of the sub-chunk before, which may still be on its way. (The staged experts are the cold ring's.)"""
    return int(rows) * int(hidden) * (ROW_BYTES + 2) + work_bytes(kind, rows, top_k, places, hidden, inter)


def rows_fitting(room: int, need: Callable[[int], int]) -> int:
    """How many rows a call that takes ``need(rows)`` bytes may have in ``room`` bytes: a multiple of 16, :data:`LEAST` at the fewest."""
    each = (need(2048) - need(1024)) / 1024.0
    return max(LEAST, int((int(room) - (need(1024) - 1024 * each)) / each) // 16 * 16)


def rows_beside(kind: str, rows: int, top_k: int, places: int, hidden: int, inter: int, tiles_serve: bool = False) -> int:
    """Rows of a call for the kernels with 8-bit activations, so that they work where the others would for ``rows`` rows that come in fp16. (With their result, and with both copies of the inputs of a type's first call.)
    ``tiles_serve``: for GGUF-TILES itself with sums of a call's own, on a card that has been seen to add wrongly."""
    room = work_bytes(kind, rows, top_k, places, hidden, inter)
    if kind == "v100":
        from flliper.srt.layers.moe.formhp_v100_experts_gguf import slab_bytes

        return rows_fitting(room, lambda n: slab_bytes(n, hidden, inter, top_k) - n * hidden * 4)       # (a slab's sums are where they belong)
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.kernel_impl import gguf_tiles as tiles

    def need(n: int) -> int:
        if tiles_serve:
            return tiles.work_bytes(n, top_k, places, hidden, inter, fp16=True) + 4 * hidden * n
        chain = max(fg.fused_transient_bytes(n, hidden, inter, top_k), fg.old_transient_bytes(n, hidden, inter, top_k))
        return chain + fg.first_call_bytes(n, hidden, top_k) + 4 * hidden * n

    return rows_fitting(room, need)


class Sums:
    """fp32 [rows, hidden] of one sub-chunk, and the stream that used them last."""

    def __init__(self, rows: torch.Tensor):
        self.rows, self.last = rows, None if not rows.is_cuda else torch.cuda.current_stream(rows.device)

    def _now(self) -> Any:
        return torch.cuda.current_stream(self.rows.device) if self.rows.is_cuda else None

    def behind(self) -> torch.Tensor:
        """The sums, for whoever adds to them or reads them next on the current stream: behind everybody who did before."""
        now = self._now()
        if now is not None and self.last is not None and now != self.last:
            now.wait_stream(self.last)
            self.rows.record_stream(now)                         # (or the memory is somebody else's while that stream still uses it)
        self.last = now
        return self.rows


class PeerSums:
    """One card's. :meth:`own`, then :meth:`add` for the staged experts, then :meth:`answer`, a sub-chunk each."""

    def __init__(self, experts: Any, kind: str, sub_rows: int):
        self.experts, self.kind, self.sub_rows = experts, kind, int(sub_rows)
        self.sums: Optional[Sums] = None
        #: calls that added of themselves, calls in pieces, sums begun anew behind a call that failed
        self.n = {"there": 0, "pieces": 0, "anew": 0}
        self._said = self._less = False
        self._rows: Dict[Any, int] = {}
        self._seen = dict(self.n)

    @staticmethod
    def of(experts: Any, sub_rows: int) -> Optional["PeerSums"]:
        """None = the three buffers, as ever: another format's experts, or switched off at the start. (Asked at a card's first prompt window; with GGUF experts either answer stands in the log.)"""
        kind = kind_of(experts) if on() else ""
        if not kind:
            why = why_not(experts)
            if why:
                logger.warning("%s NOT IN USE: %s. A prompt's sub-chunk has three buffers of sums on this card, as before", MARK, why)
            return None
        logger.info("%s ON (%s): the staged experts of a prompt are added where the card's own have their sums, the rows are turned into fp16 once, in their place; where the kernels that do so do not serve, the others "
                    "compute as few rows at a time as fit in the same room", MARK, "GGUF experts of an RTX card" if kind == "rtx" else "GGUF experts of a V100")
        return PeerSums(experts, kind, sub_rows)

    # -- the calls -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def own(self, layer: int, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """The sums of this card's own experts, in a new buffer: whatever is added comes behind this."""
        T, x = int(h.shape[0]), self.experts
        self.sums = None
        if self.kind == "v100":
            if T <= int(x.decode_max_tokens):                    # (a round's rows, in the round's own buffers: a copy of them)
                out = x(layer, h, slots, w)
            else:
                out = self._library(layer).partial(int(layer), h, x.ids_of(layer, slots), w.to(torch.float32).contiguous())
            self.sums = Sums(out)
            return out
        from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

        block = x.arenas.blocks[layer]
        self.sums = Sums(torch.empty((T, int(h.shape[1])), dtype=torch.float32, device=h.device))
        if not ga.add_into(block, h, slots, w, self.sums.rows, anew=True):
            self.sums.rows.zero_()
            self._in_pieces(lambda *a: x(layer, *a), h, slots, w, block)
        else:
            self.n["there"] += 1
        return self.sums.rows

    def add(self, tier_fn: Any, staged: Any, h: torch.Tensor, pos: torch.Tensor, w: torch.Tensor) -> None:
        """The experts of ``staged`` (``pos`` [T, k]: a lookup's place among them, -1 = not here), added. ``tier_fn``: the executor's call for them."""
        from flliper.srt import formhp_pass_tally as tally

        self._staged(tally.plain(tier_fn), staged, h, pos, w, self.sums.behind())
        tally.past(tier_fn, h, pos, w)                           # (FORMHP-PASS-TALLY: once, however many pieces it took)

    def _staged(self, call: Any, staged: Any, h: torch.Tensor, pos: torch.Tensor, w: torch.Tensor, rows: torch.Tensor) -> None:
        if self.kind == "v100":
            self._library(staged.layer)
            call(staged, h, pos, w, out=rows)
            return
        from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

        if isinstance(staged, ga.GgufArenaBlock) and ga.add_into(staged, h, pos, w, rows):
            self.n["there"] += 1
        else:
            self._in_pieces(self._own_sums(call, staged), h, pos, w, staged)

    def anew(self, layer: int, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Behind a call that failed: the card's own experts alone."""
        self.n["anew"] += 1
        return self.own(layer, h, slots, w)

    def answer(self, rows: torch.Tensor) -> torch.Tensor:
        """``rows`` for whoever reads them now: behind the last call that added to them."""
        return self.sums.behind() if self.sums is not None and rows is self.sums.rows else rows

    def sent(self) -> None:
        """The answer is made: nothing here holds on to the sums."""
        self.sums = None

    def end_pass(self, sub_chunks: int, relief: bool = False) -> None:
        """Behind a pass's last sub-chunk. The first one of several sub-chunks that went this way from end to end tells the card's price that a row takes less (``formhp_peer_vram``); from then on that holds, whichever kernel serves.
        ``relief``: this card may compute experts a slow seat was relieved of (``formhp_pf_relief``). Their sums are a buffer of their own, added up into a third: a row takes what it did."""
        went = {k: v - self._seen[k] for k, v in self.n.items()}
        self._seen = dict(self.n)
        if self._less or relief or int(sub_chunks) < 2 or not went["there"] or went["pieces"] or went["anew"]:
            return
        self._less = True
        from flliper.srt import formhp_peer_vram

        formhp_peer_vram.row_takes(ROW_BYTES, MARK)

    # -- where the kernels that add do not serve -----------------------------------------------------------------------------------------------------------------------------------------------------
    def beside(self, top_k: int, places: int, hidden: int, inter: int, tiles_serve: bool = False) -> int:
        key = (int(top_k), int(places), int(hidden), int(inter), bool(tiles_serve))
        if key not in self._rows:
            self._rows[key] = rows_beside(self.kind, self.sub_rows, *key)
        return self._rows[key]

    def _library(self, layer: int) -> Any:
        """A V100's library, told how many rows its own products get at a time where GGUF-FUSED does not serve the types of ``layer``."""
        from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as fused

        lib = self.experts.lib
        tg, tu, td = next(t for t in (lib.types.get(int(layer)), *lib.types.values()) if t is not None)
        lib.beside = self.beside(lib.K, 0, lib.H, lib.I)
        if tg == tu and fused.ready(lib.dev, tg, td):
            self.n["there"] += 1
        else:
            self._slow(lib.beside)
        return lib

    @staticmethod
    def _own_sums(call: Any, staged: Any) -> Callable[..., torch.Tensor]:
        """The executor's call for the staged experts, with sums in fp32 where that is the tree's own (it rounds them to the rows' type, and those are fp16 here)."""
        from flliper.srt.layers.moe import formhp_cold_stream as cs

        if call is not cs._default_tier_fn:
            return lambda h, slots, w: call(staged, h, slots, w).to(torch.float32)
        from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

        return lambda h, slots, w: marlin_masked_moe(h, staged, slots.to(torch.int32).contiguous(), w.to(torch.float32).contiguous(), out_fp32=True)

    def _slow(self, rows: int) -> None:
        self.n["pieces"] += 1
        if not self._said:
            self._said = True
            logger.warning("%s the kernels that add a prompt's experts of themselves do not serve on this card now: the others compute them, %d rows at a time, in the same room. A prompt takes longer", MARK, rows)

    def _in_pieces(self, call: Callable[..., torch.Tensor], h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor, block: Any) -> None:
        from flliper.srt.expfmt.kernel_impl import gguf_tiles as tiles

        serve = tiles.takes(h, block.w13, block.w2, block.t1, block.t3, block.t2, slots)            # (they do, but this card does not add: GGUF-TILES-ADD NOT IN USE)
        n = self.beside(int(slots.shape[1]), int(block.num_experts), int(h.shape[1]), int(block.inter), serve)
        self._slow(n)
        rows = self.sums.behind()
        for a in range(0, int(h.shape[0]), n):
            rows[a:a + n].add_(call(h[a:a + n], slots[a:a + n], w[a:a + n]))
