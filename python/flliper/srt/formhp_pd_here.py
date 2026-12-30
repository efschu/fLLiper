# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, a partner card's part in the wide pieces (``formhp_pd_help.Part``) out of what its process has: the experts of its arena, its lent rows, the joint kernel of their format (``formhp_pd_form``).

The lent rows (``layers/moe/formhp_lent_stage``) are four runs of bytes, two fields in two layers. The rows of a piece come into the first long one, their routing behind them, their sums go into the second, the
kernel's buffers lie in the two shorter ones: nothing is allocated here but a few tables (:func:`room_mib`, in the card's books while a piece is computed). Whose the rows are says the stage, as in every window of a prompt:
they are taken for a piece while no expert lives in them and no load into them is under way, and given back behind it.

While a piece is computed no round of the card's own waits on it (``formhp_pd_help``): a part begins once the host's word for that has come and the round has left (:func:`_free`). :func:`rehearse` runs one for nobody
at the boot, in front of the card's first round: what does not work shows there. A card that has not been through it takes no part."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from typing import Any, Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
#: its name in the card's books
BOOKED = "a part in the host card's wide pieces (FORMHP-PD)"
_PARTS: Dict[str, Any] = {}
#: does this process's model read prompts in wide pieces (:func:`wanted`), why its card takes no part in them ("" = it does), the part's stream (what torch keeps for a stream serves no other)
_HERE: Dict[str, Any] = {"wanted": False, "why": "its part was not rehearsed at the boot", "stream": None}
#: what is rehearsed: rows of a piece, routes a row, experts. Enough lanes for the sort a real piece takes (torch has another one up to 4 096 keys), several groups of the kernel, an expert in more than one tile
REHEARSED = (2048, 6, 32)


def help_path(lanes_path: str) -> str:
    return str(lanes_path) + "-pd-help"


def rows_in(run: torch.Tensor, rows: int, hidden: int) -> torch.Tensor:
    """fp16 [rows, hidden] at the beginning of a run of bytes."""
    return run[: 2 * int(rows) * int(hidden)].view(torch.float16).view(int(rows), int(hidden))


def room_mib(rows: int, routes: int, hidden: int) -> float:
    """What a piece of ``rows`` rows takes of the card beside the lent rows, at the most: some hundred bytes a lane (its expert, its row, its weight; sorted, twice), a step of the sums, and what torch's segments
    are larger than that."""
    from flliper.srt.formhp_pd_help import SMALL

    return (100 * int(rows) * int(routes) + 2 * SMALL * int(hidden)) / 2**20 + 20


def wanted(device: Any) -> None:
    """This process's model reads long prompts in wide pieces: its card is asked to compute what it holds. A V100 is not: the joint kernel is none of its."""
    device = torch.device(device)
    _HERE["wanted"] = device.type != "cuda" or torch.cuda.get_device_capability(device)[0] >= 8


def _free(seconds: float = 0.5) -> None:
    """In front of a piece: the host has said that no round comes (``formhp_peerwake``), and this card's own, that waited for one, is off it. From that word on none stays there: one that is just being launched
    leaves again by itself. Raises after ``seconds``."""
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt import formhp_worker_forward as fw

    wake, graph, t0 = PW.peer_wake(), getattr(fw.get_formhp_peer_runtime(), "graph", None), time.perf_counter()
    while wake is None or not wake.idle_signalled() or getattr(graph, "_cpp_round", None) is not None:
        if wake is None or time.perf_counter() - t0 > seconds:
            raise RuntimeError("the card's next round waits on it" + (", and the host's word that none comes does not reach it (FORMHP-PEERWAKE)" if wake is None or not wake.idle_signalled() else " still"))
        time.sleep(1e-4)


def _part(stage: Any, blocks: Any, shared: Any, card: int, hidden: int, free: Callable[[], None] = lambda: None) -> Any:
    """The card's part, as number ``card`` of ``shared``; not started. ``free()`` = in front of every piece, comes back when the card is free for it."""
    from flliper.srt import formhp_pd_help as PH
    from flliper.srt import formhp_vram_ledger as ledger
    from flliper.srt.formhp_pd_form import kernel as made, sizes_of

    a, b = stage.areas[:2]
    x, routing, sums = rows_in(a.w13, shared.rows, hidden), a.w13[2 * shared.rows * hidden:], rows_in(b.w13, shared.rows, hidden)
    size = sizes_of(blocks[a.layer])
    if size[0] != hidden:
        raise RuntimeError(f"experts of width {size[0]}, rows of {hidden}")
    kernel, known = made(x.device, *size), {}

    def block(i: int) -> Any:
        if i not in known:
            known[i] = blocks[i]
            kernel.know(known[i])
        return known[i]

    def enter() -> str:
        free()
        try:                                                 # (the card's distributor is asked: without the room it takes no part in this piece)
            ledger.hold(BOOKED, room_mib(shared.rows, shared.routes, hidden))
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {str(exc)[:200]}"
        why = stage.take(part.stream)
        if why:
            ledger.hold(BOOKED, 0)
            return why
        try:
            if part.stream is not None:                      # (the host's card writes there as soon as it hears that it may)
                part.stream.synchronize()
            kernel.open_in((a.w2, b.w2))
        except BaseException:
            leave()
            raise
        return ""

    def leave() -> None:
        kernel.close()                                       # (nobody of this process finds buffers where experts live again)
        stage.give(part.stream)
        ledger.hold(BOOKED, 0)

    part = PH.Part(shared, card, x, routing, sums, block, kernel, enter, leave, _HERE["stream"])
    _HERE["stream"] = part.stream
    return part


def rehearse() -> Optional[str]:
    """In front of this card's first waiting round (``formhp_peer_warm``): its part in a small piece nobody reads, by the code and in the places of a real one. -> None = no model here reads prompts in wide pieces,
    "" = done, else why the card takes no part. Never raises."""
    if not _HERE["wanted"]:                                  # (in front of the import: a model that reads no prompt so loads nothing of it)
        return None
    from flliper.srt.formhp_pd_form import no_kernel

    if no_kernel() is not None:
        return None
    t0 = time.perf_counter()
    try:
        _rehearse(*REHEARSED)
        _HERE["why"] = ""
    except Exception as exc:  # noqa: BLE001 -- its experts go over to the host's card, as they do without a part
        _HERE["why"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    logger.log(logging.WARNING if _HERE["why"] else logging.INFO, "%s HELP rehearsed in %.0f ms, before this card's first round: %s", MARK, 1e3 * (time.perf_counter() - t0),
               _HERE["why"] or "every kernel of a part has been launched")
    return _HERE["why"]


def _rehearse(rows: int, routes: int, experts: int) -> None:
    from flliper.srt import formhp_pd_help as PH
    from flliper.srt.formhp_capture_gate import gated_pin_if
    from flliper.srt.formhp_pd_form import sizes_of
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    stage = LS.HERE["stage"]
    if stage is None:
        raise RuntimeError("this card has no lent rows")
    blocks, a = stage.data.arenas.blocks, stage.areas[0]
    hidden, n, cuda = sizes_of(blocks[a.layer])[0], min(int(experts), int(a.first)), bool(a.w13.is_cuda)              # (in front of its lent rows a layer has experts in every place)
    dims = (1, 1, n, int(rows), int(routes))
    shared = PH.Shared(gated_pin_if(cuda, torch.zeros, PH.Shared.nbytes(*dims), dtype=torch.uint8, what="formhp_pd_here.rehearse"), dims)
    part = _part(stage, blocks, shared, 0, hidden)
    ids = torch.arange(rows * routes).view(rows, routes) % n                 # (as many rows an expert as a real piece gives it)
    shared.slots[0, 0], shared.count[:] = range(n), torch.bincount(ids.reshape(-1), minlength=n).numpy()
    shared.head[PH.FIRST], shared.head[PH.NEED] = a.layer, rows
    wrong = ""
    with torch.inference_mode(), (torch.cuda.stream(part.stream) if cuda else contextlib.nullcontext()):
        for seq, kind in enumerate((PH.BEGIN, PH.COMPUTE, PH.END), 1):                             # (all three, whatever happens: the last one has it leave its places)
            shared.head[PH.KIND], shared.head[PH.ROWS], shared.head[PH.ROUTES] = kind, rows, routes
            if kind == PH.COMPUTE:                           # (as the host's card lays them there)
                part.x[:rows].zero_()
                for at, t in zip(shared.routed(0, rows, routes), (ids.to(torch.int16), torch.full((rows, routes), 1.0 / routes, dtype=torch.float16))):
                    part.routing[at].copy_(t.reshape(-1).view(torch.uint8))
            part.answer(seq)
            if not wrong and int(part.mine[PH.STATE]) != 1:
                wrong = shared.said(0)
    if wrong:
        raise RuntimeError(wrong)
    if cuda:
        part.stream.synchronize()
        torch.cuda.empty_cache()                             # (the last time: from its first round on this card frees nothing beside one)


def open_part(ld: Any, lanes_path: str) -> Any:
    """On the lane's thread, when the host asks for it (``formhp_bufswap_lanes.RING_HELP``). ``ld`` = this card's lane loader. None = this card takes no part: the host reads why."""
    path = help_path(lanes_path)
    if path in _PARTS:
        return _PARTS[path]
    from flliper.srt import formhp_pd_help as PH
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    seat, memory, part, why = int(ld.loader.seat), FS.PinnedBlock.attach(path, os.path.getsize(path)), None, _HERE["why"]
    shared = PH.Shared(memory.t)
    card, hidden = [int(s) for s in shared.head[PH.SEATS: PH.SEATS + shared.cards]].index(seat), int(shared.head[PH.HIDDEN])
    if not why:
        try:
            part = _part(LS.HERE["stage"], ld.data.arenas.blocks, shared, card, hidden, _free)
        except Exception as exc:  # noqa: BLE001 -- said to the host
            why = f"{type(exc).__name__}: {str(exc)[:300]}"
    _PARTS[path] = part
    if part is None:
        logger.warning("%s HELP: this card (seat %d) takes no part in the host card's wide pieces: %s", MARK, seat, why)
        shared.say(card, why)
        shared.words[card][PH.STATE], shared.words[card][PH.THERE] = -1, 1
        return None
    part.memory = memory
    PH.start(part)
    a, b = LS.HERE["stage"].areas[:2]
    logger.info("%s HELP: this card (seat %d) computes the experts it holds in the host card's wide pieces, in goes of up to %d rows of %d, in its lent rows (layers %d and %d)", MARK, seat, shared.half, hidden, a.layer,
                b.layer)
    return part
