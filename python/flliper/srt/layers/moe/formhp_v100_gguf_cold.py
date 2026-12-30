# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEERCOLD on a V100 with GGUF experts: its part of the experts a prompt's pass has out of host RAM (``formhp_peer_cold.PeerColdExecutor``), as ``formhp_v100_experts_exl3.cold_tier_fn`` has it for EXL3. Without it the
5090 and the 3080s compute them all: the 3080s' way for GGUF is llama.cpp's kernels as this tree compiles them, and a V100 has 1Cat's.

An expert in RAM is byte for byte what the card holds of its own. A staged one is computed where he was staged, by the same call (``V100ExpertsGguf.staged``): two buffers in turn as on a 3080, no third one and no copy on the
card. One thing these kernels ask for: behind the last row of a field whose width is no multiple of 512 values (the down projection of DeepSeek-V4.1, 2304) they read on, and have to find zeros. The buffers have room for that
(``convert().reads_on``), and it is cleared in front of every window.

The buffers are rows of the card's own arena that hold experts between the prompts (FORMHP-PARTNER-LEND), so they cost no memory; what is staged beside them lies in free memory that is booked (:func:`booked_bytes`). What a
pass computed here and how long that took says the card's own line: FORMHP-PREFILLCLOCK rank=<the V100's>, cold_experts, cold_h2d_ms, cold_compute_ms. ``FLLIPER_FORMHP_V100_COLD`` = 0 at the start: as before."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Callable, Dict

import torch

from flliper.srt.layers.moe import formhp_v100_gguf as G
from flliper.srt.layers.moe.formhp_v100_experts_exl3 import cold_on

logger = logging.getLogger(__name__)


#: ggml types whose block has 256 values and one factor for them, in its first two bytes (ggml-common.h): IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS. The others have it behind the values (Q2_K, Q3_K, Q6_K), a second
#: one behind the first (Q4_K, Q5_K, Q4_1, Q5_1, Q8_1), eight blocks where these have one (32 values each), or none of its own (IQ1_M)
FACTOR_FIRST = frozenset((16, 17, 18, 19, 21, 22, 23))
_SAID: set = set()


def why_not() -> str:
    """"" or why no V100 of this start computes any of these experts.

    While a pass stages in the lent rows of a layer the card computes its own experts of that layer, too, and behind the last row of the one who lives in front of the first lent row its kernels read on into what is being staged
    there (:func:`read_on`), times inputs that are zero. A staged expert begins there with a block of his own. Of the same type it is a block like any other: its factors are numbers, and times zero they are nothing. He may be of
    another layer and of another type, and then the kernel has to find a factor where that block has one, too (:data:`FACTOR_FIRST`): two bytes out of the middle of a block are no number once in thirty times, and that stays none
    times nothing."""
    from flliper.srt.expfmt.formats import gguf as fg

    types, bad = fg.boot_types(), []
    for what, f, js in (("gate and up", "w13", (0, 1)), ("down", "w2", (2,))):
        some = sorted({int(t[j]) for t in types.values() for j in js})
        if len(some) > 1 and any(read_on(layer)[f] for layer in types) and not FACTOR_FIRST.issuperset(some):
            bad.append(f"the layers' {what} projections are {', '.join(G.type_info(t)[0] for t in some)}, which do not all begin a block with its one factor")
    return "; ".join(bad)


def takes() -> bool:
    """Do the V100s of this start take part? GGUF experts whose rows in RAM are a card's rows, of types these kernels can compute beside staged ones (:func:`why_not`, said once), and nobody has switched it off."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe.formhp_peer_cold import MARK, staged_as_it_lies

    fmt = ef.current()
    if str(getattr(fmt, "name", "")) != "gguf" or not staged_as_it_lies(fmt) or not cold_on():
        return False
    why = why_not()
    if why and why not in _SAID:
        _SAID.add(why)
        logger.warning("%s the V100s compute none of a prompt's experts out of host RAM: %s. Their kernels read on behind an expert's last row, into what is staged there. The other cards compute them, as before", MARK, why)
    return not why


def in_free_memory() -> int:
    """Experts of a window a V100 may stage in its free memory, two buffers of so many: all of a window's where no V100 lends rows in this start, else what a short prompt streams while experts live in them
    (``formhp_peer_cold.SMALL_RING``) -- and no prompt more on a card that has too few experts a layer to lend rows (``PeerColdExecutor.keep_to_booked``)."""
    from flliper.srt import formhp_partner_lend as pl
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.layers.moe.formhp_peer_cold import SMALL_RING
    from flliper.srt.layers.moe.formhp_v100_experts_exl3 import cold_wave

    return min(SMALL_RING, cold_wave()) if pl.lends(True, str(fg._BOOT["model_dir"] or "")) else cold_wave()


def booked_bytes() -> int:
    """.. and the bytes of both, for the card's book: beside whatever was measured of such a card, which staged none of these."""
    from flliper.srt import formhp_plan as fp

    return int(2 * in_free_memory() * float(fp.expert_layer_bytes()))


def read_on(layer: int) -> Dict[str, int]:
    """{field of an expert of ``layer``: bytes these kernels read behind the last row}"""
    from flliper.srt.expfmt.formats import gguf as fg

    (h, i), (tg, _tu, td) = fg._BOOT["geometry"], fg.boot_types()[int(layer)]
    return {"w13": G.guard_tail_bytes(tg, h), "w2": G.guard_tail_bytes(td, i)}


def convert() -> Callable[..., Any]:
    """The executor's converter: the staged rows as they lie, with zeros behind them. (On the compute stream, in front of the window's kernels and behind those of the window that had this buffer before.)"""
    from flliper.srt.expfmt.formats import gguf as fg

    def views(w13: torch.Tensor, w2: torch.Tensor, _sg: Any = None, _sd: Any = None, *, layer: Any) -> Any:
        got = SimpleNamespace(layer=int(layer), w13=w13, w2=w2)
        for f, n in read_on(layer).items():
            if n:
                rows = getattr(got, f)
                torch.empty(0, dtype=torch.uint8, device=rows.device).set_(rows.untyped_storage(), rows.storage_offset() + rows.numel(), (n,)).zero_()
        return got

    def conv(*a: Any, **k: Any) -> Any:
        return views(*a, **k)

    conv.wants_layer, conv.views, conv.sm70 = True, views, True  # type: ignore[attr-defined]
    conv.reads_on = max(max(read_on(layer).values()) for layer in fg.boot_types())  # type: ignore[attr-defined]
    return conv


def tier_fn(x: Any) -> Callable[..., torch.Tensor]:
    """``tier_fn(staged, h, pos, w)`` of the executor over this card's library: ``pos`` [T, k] = the expert's row among the staged ones, -1 = not streamed here."""

    def run(staged: Any, h: torch.Tensor, pos: torch.Tensor, w: torch.Tensor, **into: Any) -> torch.Tensor:
        # (the kernels were looked up by the layer's own rows; a layer this card has none of computes with those of one with the same types)
        layer = staged.layer if x.route.get(staged.layer) else next(l for l in x.layers if x.route.get(l) and x.types[l] == x.types[staged.layer])
        return x.staged(layer, h, pos, w, {"w13": staged.w13, "w2": staged.w2}, **into)

    return run
