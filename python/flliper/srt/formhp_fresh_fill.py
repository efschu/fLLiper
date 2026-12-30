# SPDX-License-Identifier: Apache-2.0
"""FORMHP-FRESH-FILL: the memory a prompt pass is given is filled before anybody writes to it -- who reads what nobody wrote is found in the first pass, not in one of many. For a search, off by default.

WHY. A block the allocator hands out holds what its last user left there. A kernel that reads a row nobody has written gives the right numbers as long as that is the same tensor of the pass before, or zeros,
and wrong ones when the block came from somewhere else: now and then, never where one looks. A pass with other neighbours (places handed back to the experts, blocks returned to the driver beside it) is such
a moment.

HOW TO ASK. The same prompt with two different values must come out the same, within the noise of two runs without any. If it does not, somebody reads what nobody wrote, and it shows in every pass. Then one
part at a time says where.

``FLLIPER_FORMHP_FRESH_FILL`` = 0 (default) | zero | odd (or 1) | big | nan, each with ``+wait`` (``wait`` = ``odd+wait``); also in the switch file, read at every prompt pass:

  ``zero``  every float, byte and whole number is 0.
  ``odd``   every float is 48.5, some fifty times what rows and states are made of, every byte 0x42 (read as BF16 or FP32: 48.5 again), every whole number -1: nobody, never an address. Finite on purpose:
            the server takes a NaN in front of or behind the experts for a damaged expert and ends itself by name (formhp_nan_response), and a reader that multiplies what it read by zero gets its zero.
  ``big``   every float is 30 000 (a number in FP16, too), every byte 0x46, every whole number -1.
  ``nan``   every bit set: a float is NaN. Not in a server whose guard is on (FLLIPER_FORMHP_NAN_HALT).
  ``+wait`` the host waits for every filling of the part ``pass``. It tells three finds apart: rows nobody ever writes are off either way; a reader that comes too early is so without it alone, for nobody is
            early on a card that is waited for; and so is a tensor another stream writes first without waiting for this one -- right in the server, where fresh memory has nothing on its way, and overtaken by
            the filling here.

``FLLIPER_FORMHP_FRESH_FILL_WHAT`` = all (default) | any of these, with commas:

  ``pass``  the floats and bytes an eager prompt pass makes without a value (``torch.empty``, ``empty_like``, ``new_empty``, ``empty_strided``), on the stream they are made on, in front of whatever writes them.
            On the 5090 around the layers; on a 3080 around each window it serves from Python.
  ``whole`` the whole numbers and flags among them. A part of its own: only here can a find be a row number or an address, and end in a fault of the card instead of a wrong answer. Last.
  ``ring``  the buffers streamed experts land in, before EVERY copy into them, on the copy's stream: what is left of the experts before them, a slot whose copy did not come, a kernel that did not wait. The
            5090's ring, side calls and copies made ahead; a 3080's staging buffers.
  ``page``  the one page every expert row without memory of its own is mapped to (0xFF else). Before it is filled it is looked at: a byte that changed since the last look was written through the address of a
            row that had been taken away -- an ERROR line, whatever the pass gives.
  ``inbox`` where a partner's answer lies for the 5090: the payload of its slots, at the begin of a pass (a 3080 the 5090 reads from: of its own slot, before every answer). Headers and flags stay.

NOT FILLED, and said in the line: recorded rounds and the recorded pieces of a pass (their memory is the recording's; a partner card's windows are such pieces where it runs them recorded). Nor work areas made
once, what a kernel library or one operation of torch takes for itself, what another thread of the pass makes, the expert rows themselves. A pass that is right with everything filled clears only the rest.

Every part costs small kernels. Fremdprojekte: torch.utils.deterministic.fill_uninitialized_memory (BSD) is the same idea and hangs on the deterministic mode, which swaps kernels and refuses some -- the pass
looked at would be another one; jemalloc's junk fill (BSD) for host memory. Taken over: the idea."""
from __future__ import annotations

import contextlib
import logging
import os
import sys
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional

import torch
from torch.utils._python_dispatch import TorchDispatchMode

logger = logging.getLogger(__name__)

MARK, ENV, WHAT_ENV = "FORMHP-FRESH-FILL", "FLLIPER_FORMHP_FRESH_FILL", "FLLIPER_FORMHP_FRESH_FILL_WHAT"
MAKERS = frozenset(("aten::empty", "aten::empty_like", "aten::new_empty", "aten::empty_strided", "aten::new_empty_strided"))
PARTS = ("pass", "whole", "ring", "page", "inbox")


class Value(NamedTuple):
    number: float           # of every float
    byte: int               # of every byte, whatever it is read as
    whole: int              # of every other whole number


#: ``odd``: far from every row and state, and small enough that nothing made of it overflows (e^48.5 is a number in FP32)
VALUES: Dict[str, Value] = {"zero": Value(0.0, 0, 0), "odd": Value(48.5, 0x42, -1), "big": Value(30000.0, 0x46, -1), "nan": Value(float("nan"), 0xFF, -1)}
#: what the page behind the rows without memory holds else (mem_cache/kv_vmm_backing._init_sink)
PAGE_BYTE = 0xFF
#: passes said: the first so many, then every 64th; a card without such a pass says its first copy into a filled buffer, then every RING_SAID-th
SAID, RING_SAID = 8, 1024


class Asked(NamedTuple):
    name: str
    value: Value
    wait: bool
    parts: FrozenSet[str]


_STATE: Dict[str, Any] = {"passes": 0, "tensors": 0, "bytes": 0, "ring": 0, "inbox": 0, "page": PAGE_BYTE, "strays": 0, "words": None}


def asked(part: Optional[str] = None) -> Optional[Asked]:
    """What the switch asks for now; None = nothing, or not for ``part``. A word nobody knows asks for nothing, and is said once."""
    raw = str(os.environ.get(ENV, "") or "0").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return None
    what = str(os.environ.get(WHAT_ENV, "") or "all").strip().lower()
    name, _, more = raw.partition("+")
    if name == "wait":
        name, more = "odd", "wait"
    name = "odd" if name in ("1", "on", "true", "yes") else name
    parts = frozenset(PARTS) if what == "all" else frozenset(w.strip() for w in what.split(",") if w.strip())
    if name not in VALUES or more not in ("", "wait") or not parts or parts - set(PARTS):
        if _STATE["words"] != (raw, what):
            _STATE["words"] = (raw, what)
            logger.error("%s %s=%s %s=%s is not understood, nothing is filled (%s, +wait; %s)", MARK, ENV, raw, WHAT_ENV, what, " | ".join(VALUES), ", ".join(PARTS))
        return None
    return Asked(name, VALUES[name], bool(more), parts) if part is None or part in parts else None


def part_of(t: torch.Tensor) -> str:
    """``pass`` for floats and bytes, ``whole`` for what can be a number of a row, an address or a flag."""
    return "pass" if t.is_floating_point() or t.is_complex() or t.dtype in (torch.uint8, torch.int8) else "whole"


def fill(t: torch.Tensor, v: Value) -> int:
    """``t`` has no value yet and gets one nobody can take for its own -> the bytes written."""
    if t.is_meta or t.numel() == 0 or t.layout != torch.strided:
        return 0
    if t.dtype == torch.bool:
        t.fill_(v.whole != 0)
    elif t.element_size() == 1 and not t.is_floating_point():                  # bytes, whatever they are read as
        t.fill_(v.byte if t.dtype == torch.uint8 or v.byte < 128 else v.byte - 256)
    elif not t.is_floating_point() and not t.is_complex():
        t.fill_(v.whole)
    else:
        t.fill_(v.number)
    return t.numel() * t.element_size()


def settle(t: torch.Tensor) -> None:
    """The filling is through: nobody on another stream can be overtaken by it."""
    if t.is_cuda:
        torch.cuda.current_stream(t.device).synchronize()


class _Fill(TorchDispatchMode):
    """Everything made on this thread without a value is filled at once, on the stream that is current where it is made."""

    def __init__(self, how: Asked):
        super().__init__()
        self.how, self.tensors, self.bytes = how, 0, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func._schema.name in MAKERS and part_of(out) in self.how.parts and not (out.is_cuda and torch.cuda.is_current_stream_capturing()):
            self.bytes += fill(out, self.how.value)
            self.tensors += 1
            if self.how.wait:
                settle(out)
        return out


# -- the parts that are not made in the pass ------------------------------------------------------------------------------------------------------------------------------------------------------------
def slot(*buffers: Any) -> None:
    """``ring``: the buffers a copy of experts is about to be queued into, called on the copy's stream behind its wait for whoever read them last."""
    a = asked("ring")
    if a is None:
        return
    for t in buffers:
        fill(t, a.value)
    n = _STATE["ring"] = _STATE["ring"] + 1
    if not _STATE["passes"] and n % RING_SAID == 1:
        logger.info("%s copy %d of streamed experts on this card goes into buffers filled with %s (%s, %s; recorded pieces are not filled)", MARK, n, a.name, ENV, WHAT_ENV)


def answer(t: torch.Tensor) -> None:
    """``inbox``, on a card the 5090 reads its answers from: the slot an answer is about to be copied into, on the stream of that copy, behind the wait for its last reader."""
    a = asked("inbox")
    if a is not None:
        _STATE["inbox"] += fill(t, a.value)


def _pages() -> List[torch.Tensor]:
    """The page behind the rows without memory, of every arena of this process that has one."""
    av, out = sys.modules.get("flliper.srt.layers.moe.formhp_arena_vmm"), []
    for name in ("flliper.srt.mem_cache.kv_vmm_backing", "kv_vmm_backing_v100") if av is not None else ():      # (a V100's process loads the file by its path)
        for x in list(getattr(sys.modules.get(name), "_LIVE_ARENAS", {}).values()):
            if getattr(x, "_sink_home", None) and not getattr(x, "_closed", False):
                out.append(av.device_tensor(int(x._sink_home), int(x.granularity), torch.device("cuda", int(x.device_id))))
    return out


def page(a: Optional[Asked], who: str) -> None:
    """``page``: a look for bytes somebody wrote there since the last one, then the filling. With the switch off (or without this part) the page gets its own bytes back, once."""
    on = a is not None and "page" in a.parts
    want, held = a.value.byte if on else PAGE_BYTE, int(_STATE["page"])
    if not on and held == PAGE_BYTE:
        return
    pages = _pages()
    for i, p in enumerate(pages):
        at = (p != held).nonzero().flatten()
        n = int(at.numel())
        if n:
            _STATE["strays"] += 1
            first = int(at[0])
            logger.error("%s %s: %d bytes of the page behind the rows without memory were written since the last look (page %d of %d; it held 0x%02X everywhere; the first at byte %d: %s ...): somebody "
                         "writes to an expert row that had been taken away (%d looks found such)", MARK, who, n, i + 1, len(pages), held, first, p[first:first + 16].tolist(), _STATE["strays"])
        p.fill_(want)
    _STATE["page"] = want


def inbox(a: Optional[Asked], ex: Any) -> None:
    """``inbox`` on the 5090, at a pass's begin: nobody has been asked for an answer of it, and what the pass before still reads is waited for."""
    w = getattr(ex, "window", None)
    if a is None or "inbox" not in a.parts or w is None:
        return
    from flliper.srt.layers.moe.formhp_exchange import HEADER_BYTES

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    g = ex.geometry
    for seat in range(g.n_peers):
        for s in range(g.buffer_depth):
            o = g.host_part_slot(seat, s)
            _STATE["inbox"] += fill(w[o + HEADER_BYTES: o + g.part_chunk_bytes], a.value)


# -- where a pass begins ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _exchange() -> Any:
    fw = sys.modules.get("flliper.srt.formhp_worker_forward")
    return getattr(getattr(fw, "_HOST_RT", None), "exchange", None)


def _say(a: Asked, rows: int, made: Optional[_Fill], ring0: int, inbox0: int, who: str) -> None:
    _STATE["passes"] += 1
    if made is not None:
        _STATE["tensors"] += made.tensors
        _STATE["bytes"] += made.bytes
    n = _STATE["passes"]
    if n <= SAID or n % 64 == 0:
        logger.info("%s %s: a prompt pass of %d rows with %s%s in %s: %d tensors made without a value (%.1f MiB), %d copies of streamed experts into filled buffers, %.1f MiB of answer slots, %d page(s) behind "
                    "rows without memory; not filled: recorded rounds and recorded pieces, expert rows, work areas made once (%d passes so far; %s, %s)", MARK, who, rows, a.name, " (waited for)" if a.wait else "",
                    "+".join(p for p in PARTS if p in a.parts), made.tensors if made else 0, (made.bytes if made else 0) / 2**20, _STATE["ring"] - ring0, (_STATE["inbox"] - inbox0) / 2**20,
                    len(_pages()) if "page" in a.parts else 0, n, ENV, WHAT_ENV)


@contextlib.contextmanager
def _filled(a: Asked, rows: int, who: str):
    ring0, inbox0 = _STATE["ring"], _STATE["inbox"]
    page(a, who)
    inbox(a, _exchange())
    with (_Fill(a) if a.parts & {"pass", "whole"} else contextlib.nullcontext()) as f:
        yield f
    _say(a, rows, f, ring0, inbox0, who)


def scope(forward_batch: Any) -> Any:
    """The 5090, around the layers of an eager pass: the filling, where the switch asks for it and the pass reads a prompt."""
    if not forward_batch.forward_mode.is_plain_prefill():
        return contextlib.nullcontext()
    a = asked()
    if a is None:
        page(None, "the 5090")
        return contextlib.nullcontext()
    return _filled(a, int(forward_batch.input_ids.shape[0]), "the 5090")


def window() -> Any:
    """A partner card, around one window it serves from Python."""
    a = asked()
    return _Fill(a) if a is not None and a.parts & {"pass", "whole"} else contextlib.nullcontext()


def begin(rows: int, who: str) -> None:
    """A partner card, at the first rows of a prompt's pass: the page behind its rows without memory."""
    a = asked()
    page(a, who)
    if a is not None:
        _say(a, rows, None, _STATE["ring"], _STATE["inbox"], who)
