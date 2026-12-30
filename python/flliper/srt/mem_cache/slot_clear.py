# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SLOT-CLEAR: at the start, before the first request, a look at what empties the recurrent state of a new request.

``MambaPool.clear_slots`` runs once for every admitted request and nothing looks at what it leaves: a slot that keeps a part of its last owner's state gives an answer that reads well and belongs to
another conversation. Two free slots and the one beside them are filled with garbage in every state that rides along with a slot (the conv rows, the recurrent states, the side states registered with
the pool); ``clear_slots`` empties the two, as at an admission; then the two hold bit for bit what the pool was born with, and the one beside them still its garbage.

BOTH WAYS ARE JUDGED, the index-put and the fill kernel, for ``FLLIPER_MAMBA_SLOT_ZERO_FILL`` turns in the running server. The fill kernel failing leaves the index-put for this run, whatever the switch
says, with an error line; the index-put found wrong ends the start: no other way empties a slot. A look that could not be made keeps the index-put as well. The slots are left as the pool was born."""
from __future__ import annotations

import logging
import time
from typing import Any, List, Optional, Tuple

import torch

from flliper.srt.mem_cache import memory_pool as MP

logger = logging.getLogger(__name__)

MARK = "FORMHP-SLOT-CLEAR"
#: what the slots are filled with: a number every float format holds exactly, and a token id no token has
FLOAT_GARBAGE, INT_GARBAGE = 3.0, -7


class SlotClearError(RuntimeError):
    """A new request's slot is not emptied."""


def _sync(device: Any) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _nonzero_bytes(t: torch.Tensor, slot: int) -> torch.Tensor:
    """Bytes of ``slot`` ([layers, slots, ...]) that are not zero, a layer at a time: a slot of all layers may be more than the card has free."""
    return torch.stack([torch.count_nonzero(t[layer, slot].reshape(-1).view(torch.uint8)) for layer in range(int(t.shape[0]))]).sum()


def _not_garbage(t: torch.Tensor, slot: int) -> torch.Tensor:
    return torch.stack([torch.count_nonzero(t[layer, slot] != FLOAT_GARBAGE) for layer in range(int(t.shape[0]))]).sum()


def look(pool: Any, slots: Tuple[int, int, int], fill: bool) -> float:
    """One way (``fill``: the fill kernel, else the index-put) on the slots (a, the one beside b, b). Raises :class:`SlotClearError` with what is wrong; -> ms of the call that empties the two."""
    a, beside, b = (int(s) for s in slots)
    states = [(f"conv {i}", t) for i, t in enumerate(pool.mamba_cache.conv)] + [("the recurrent state", pool.mamba_cache.temporal)]
    device = pool.mamba_cache.temporal.device
    all3, two = torch.tensor([a, beside, b], device=device, dtype=torch.int64), torch.tensor([a, b], device=device, dtype=torch.int64)
    side = [(s, s.get_cpu_slots(all3)) for s in getattr(pool, "_slot_siblings", None) or ()]
    _sync(device)
    side = [(s, born.clone(), torch.full_like(born, FLOAT_GARBAGE if born.is_floating_point() else INT_GARBAGE)) for s, born in side if born is not None]
    before = MP._SLOT_WAY[0]
    try:
        for _name, t in states:
            for s in (a, beside, b):
                t[:, s].fill_(FLOAT_GARBAGE)
        for s, _born, garbage in side:
            s.load_cpu_slots(garbage, all3)
        _sync(device)
        MP._SLOT_WAY[0] = bool(fill)
        t0 = time.perf_counter()
        pool.clear_slots(two)
        _sync(device)
        ms = (time.perf_counter() - t0) * 1e3
        found: List[Tuple[str, torch.Tensor]] = []
        for name, t in states:
            found += [(f"{name} of slot {s}: bytes that are not zero:", _nonzero_bytes(t, s)) for s in (a, b)]
            found.append((f"{name} of slot {beside}, which nobody gave back: values lost:", _not_garbage(t, beside)))
        wrong = [f"{text} {n}" for (text, _), n in zip(found, torch.stack([n for _, n in found]).tolist()) if n]
        for s, born, garbage in side:
            now = s.get_cpu_slots(all3)
            _sync(device)
            dim = 1 if now.dim() > 2 else 0                      # ([layers, slots, ...] as the conv rows, or [slots, tokens])
            wrong += [f"{type(s).__name__} of slot {slot}: {'values lost' if slot == beside else 'not as the pool was born'}" for i, slot in enumerate((a, beside, b))
                      if not torch.equal(now.select(dim, i), (garbage if slot == beside else born).select(dim, i))]
        if wrong:
            raise SlotClearError("; ".join(wrong[:6]))
        return ms
    finally:
        MP._SLOT_WAY[0] = before
        for _name, t in states:
            for s in (a, beside, b):
                t[:, s].zero_()
        for s, born, _garbage in side:
            s.load_cpu_slots(born, all3)
        _sync(device)


def free_slots(req_to_token_pool: Any) -> Tuple[Optional[Tuple[int, int, int]], str]:
    """(a, the one beside b, b), free and with pages behind them, or (None, why)."""
    from flliper.srt import formhp_statecache as SC

    if SC._STATE:
        hot, cold, cold2, skip = SC.selftest_ids(SC._STATE)      # (one on the card, two in host RAM side by side: the ids that look at the copies uses)
        return (None, skip) if skip else ((hot, cold2, cold), "")
    alloc = getattr(req_to_token_pool, "mamba_allocator", None)
    free = getattr(alloc, "free_slots", None)
    if free is None:
        return None, f"the allocator {type(alloc).__name__} names no free slots"
    first = int(alloc._zone_pend_n()) if hasattr(alloc, "_zone_pend_n") else 0      # (the ids in front have no pages yet)
    ids = sorted(int(x) for x in torch.as_tensor(free)[first: first + 3].tolist())
    return (None, f"fewer than three free slots ({len(ids)})") if len(ids) < 3 else ((ids[0], ids[1], ids[2]), "")


def at_the_start(req_to_token_pool: Any) -> Optional[str]:
    """After the pools exist and before a graph is recorded. -> the line; None = no recurrent states on this card."""
    pool = getattr(req_to_token_pool, "mamba_pool", None)
    t = getattr(getattr(pool, "mamba_cache", None), "temporal", None)
    if t is None or not int(t.numel()):
        return None
    slots, why = free_slots(req_to_token_pool)
    if slots is None:
        line = f"{MARK} not looked at: {why}"
        logger.warning(line)
        return line
    ms = {}
    for name, fill in (("the index-put", False), ("the fill kernel", True)):
        try:
            look(pool, slots, fill)                              # (the first call loads its kernels)
            ms[name] = look(pool, slots, fill)
        except Exception as exc:  # noqa: BLE001 -- a look that could not be made is no verdict: the way of before stays
            if isinstance(exc, SlotClearError) and not fill:
                raise SlotClearError(f"{MARK} SELFTEST FAILED: the index-put does not empty a slot ({exc}) -- a new request would begin with another one's state") from exc
            MP._SLOT_WAY[0] = False
            line = (f"{MARK} SELFTEST FAILED: {name} {'does not empty a slot' if isinstance(exc, SlotClearError) else 'could not be looked at'} ({type(exc).__name__}: {exc}) -- the index-put empties "
                    f"the slots of this run, whatever {MP.SLOT_FILL_ENV} says")
            logger.error(line)
            return line
        finally:
            if t.is_cuda:
                torch.cuda.empty_cache()                         # (the few MiB of the look go back)
    n = len(pool.mamba_cache.conv)
    side = [type(s).__name__ for s in getattr(pool, "_slot_siblings", None) or ()]
    line = (f"{MARK} selftest ok: slots {slots[0]} and {slots[2]}, full of garbage in {int(t.shape[0])} layers ({n} conv state{'' if n == 1 else 's'}, the recurrent state"
            f"{', ' + ', '.join(side) if side else ''}), are empty to the bit behind clear_slots, slot {slots[1]} beside them keeps its own; two slots take "
            + ", ".join(f"{name} {v:.2f} ms" for name, v in ms.items()) + f"; in use: {'the fill kernel' if MP.slot_zero_fill_on() else 'the index-put'} ({MP.SLOT_FILL_ENV})")
    logger.info(line)
    return line
