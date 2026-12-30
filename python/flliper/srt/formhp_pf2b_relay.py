# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100relay-1128 (300): a V100 stage hands its block on through PINNED HOST MEMORY instead of the neighbour's mapped slot.

OFF BY DEFAULT since p2p-rest-1228 (what goes from card to card goes over barlink or the NVIDIA driver). It was built on a wrong
diagnosis: the 140-147 ms a block below were no property of the way into the neighbour's slot. Every thread of the V100's send kernel read the abort
word, which lies in host memory, over the bus: 2.7 million reads a block of 40 MiB. The relay changed nothing about them, a block still took 135-161 ms
through it (Z1D77, 28.11.); (302), an hour later, put a copy of the word on the card (formhp_pf2b_compute_1cat.CudaOps._gate_wide), and that was it.
Now a V100 frames a block in its own memory and its copy engine writes the frame into the receiver's; a Marlin card does the same towards a V100. The
relay stays for a comparison (``FLLIPER_FORMHP_PF2B_V100_RELAY=1``), and formhp_way_guard names it as an error while it is on.

MEASURED (Z1D75 d1181287ce, 28.11., two boots, 43 episodes of >= 30 blocks; tool werkzeug/pf2b_takt.py), ms a 2048-row block of the five-card chain
5090 [0,26) | v100b [26,27) | 3080a [27,36) | v100a [36,39) | 3080b [39,48):

    v100b  computed 20  + sent 147 = 167      3080a  computed 231 + its puts 27 = 258-260   (the pace)
    v100a  computed 60  + sent 140 = 200      3080b  computed 251 + its puts 2  = 252-254

A V100 computes a GDN layer in 20.0 ms -- as fast as a 3080 (20-21 ms, FORMHP-PF2B-STAGE TIMES per_layer_ms) -- and then needs 140-147 ms to SEND the
40 MiB of the block: 0.3 GiB/s. Its frame kernel stores 16 bytes at a time into the receiver's slot as this card maps it (the 3080's BAR1,
``CudaOps.frame_send``); the local form (209) -- frame on the card, ONE copy into the mapped slot -- gave 110-130 ms: the copy into the mapped slot is
the slow part, whatever writes it. The other way round the same 40 MiB take 17-27 ms (a Marlin card into a V100's window), 3080 -> 3080 3-4 ms. That
send is why a V100 cannot carry more than a GDN run: 3 GDN + 1 attention layer = 105 ms of work and 147 ms of sending = the whole pace.

The copy engine of a V100 into PINNED HOST RAM is its proven fast link (``link=11.1`` / ``3.3`` GB/s in FLLIPER_FORMHP_PEER_CARDS, the swap mailbox):
40 MiB in 4-12 ms, and 2 ms more for the receiver's copy onto its card. So a hand-off edge V100 -> Marlin card gets ONE shared block in host memory
of the size of the route's window (same offsets): the sender frames on its own card and copies the frame into the block, the arrive word goes into
the receiver's window as before, the receiver copies the frame from the block into its own slot behind its arrival wait and verifies it with the
SAME receive kernel as before (round, salt, every tile -- a frame that is not this hand-off's is rejected and re-read; nothing about the check changes).

BOTH ENDS MUST DECIDE ALIKE (a sender that relays to a receiver that reads its slot would hand it an old frame; the check would end the episode by
name, never silently, but it must not happen). The regions of an episode are opened per episode, each card on its own (no collective, the V100
seats are no members of the TP group), so the agreement is made of three facts both ends read the same way:

  1. the HOST's switch, written once at its boot into ``<dir>/flliper-pf2b-relay.on`` (behind a sweep of every older relay file);
  2. each end, at its ARM, opens the edge's block (creates it or attaches to it), page-locks it and then leaves a MARK that names the episode it
     became ready in;
  3. an episode E uses the block if and only if BOTH marks name an episode < E. Episodes are serial: a mark written at the ARM of an earlier
     episode is complete before any card's ARM of E, and a mark written during the ARMs of E names E and is excluded whether the other end sees it
     or not -- both ends get the same answer without talking. The first episode of an edge runs the mapped slot, every later one the block.

An end that cannot open or lock the block never leaves its mark: the edge keeps the mapped slot on both ends, named once. A directory the two
processes do not share has the same effect (no end ever sees the other's mark).

(301) THE OTHER DIRECTION, the same block mechanism: a Marlin card that sends INTO a V100 (measured: the 3080a's puts 27 ms a block -- and
the 3080a is the chain's pace: computed 231 + puts 27 = 258; the 5090's put into v100b 17 ms) frames on its own card and copies the frame
into the edge's block (formhp_pf2b_frame.relay_send); the V100 copies it into its own slot behind its arrival wait and verifies as before.

``FLLIPER_FORMHP_PF2B_V100_RELAY`` (default 0; read by the HOST at boot -- 0 = no relay on any card).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-RELAY"
ENV = "FLLIPER_FORMHP_PF2B_V100_RELAY"
DIR_ENV = "FLLIPER_FORMHP_PF2B_V100_RELAY_DIR"
PREFIX = "flliper-pf2b-relay"
#: this process's opened blocks {path: block} and what was said once {key: text}
_BLOCKS: Dict[str, Any] = {}
_SAID: Dict[str, str] = {}
_LOCK = threading.Lock()
STATS: Dict[str, int] = {"opened": 0, "used": 0, "not_yet": 0, "off": 0, "failed": 0}


def relay_on() -> bool:
    return str(os.environ.get(ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def relay_dir() -> str:
    return str(os.environ.get(DIR_ENV, "") or "/dev/shm")


def decision_path() -> str:
    return os.path.join(relay_dir(), f"{PREFIX}.on")


def block_path(kind: str, src: int, dst: int, li: int, nbytes: int) -> str:
    return os.path.join(relay_dir(), f"{PREFIX}-{kind}-{int(src)}-{int(dst)}-{int(li)}-{int(nbytes)}.bin")


def mark_path(path: str, role: str) -> str:
    return f"{path}.{role}"


def _write(path: str, text: str) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def host_boot() -> str:
    """The HOST at its boot (before any episode): every relay file of an earlier server in this directory goes -- blocks, marks, the old switch --
    and the switch of THIS boot is written. -> the boot line. Never raises (a directory that cannot be written = no switch file = no relay)."""
    d = relay_dir()
    swept = 0
    try:
        for n in os.listdir(d):
            if n.startswith(PREFIX):
                try:
                    os.unlink(os.path.join(d, n))
                    swept += 1
                except OSError:
                    pass
        on = relay_on()
        _write(decision_path(), "1" if on else "0")
        with _LOCK:
            _BLOCKS.clear()
            _SAID.clear()
        if not on:
            return (f"{MARK} host switch OFF in {decision_path()} ({swept} older relay file(s) removed): every hand-off goes from card to card, a V100's "
                    f"too -- framed on the sender, one copy of its engine into the receiver's memory ({ENV}=1 = through pinned host memory, for a comparison)")
        return (f"{MARK} host switch ON ({ENV}=1) in {decision_path()} ({swept} older relay file(s) removed): a hand-off between a V100 and a Marlin card "
                f"goes through a block of pinned host memory from the edge's second episode on (both ends ready in an earlier episode), not from card to card")
    except Exception as exc:  # noqa: BLE001
        return f"{MARK} host switch NOT written ({type(exc).__name__}: {str(exc)[:120]}): no relay, every hand-off goes from card to card"


def decided() -> bool:
    """The host's switch of this boot as every process reads it (a missing file = off)."""
    return _read_int(decision_path()) == 1


def _say(key: str, text: str) -> None:
    with _LOCK:
        if _SAID.get(key) == text:
            return
        _SAID[key] = text
    logger.info("%s %s", MARK, text)


def _block_cls() -> Any:
    from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

    return PinnedBlock


def _open(path: str, nbytes: int, block_cls: Any, need_pinned: bool) -> Tuple[Any, str]:
    """Create the block or attach to the one the other end created (it may be between its create and its truncate: a short retry)."""
    with _LOCK:
        got = _BLOCKS.get(path)
    if got is not None:
        return got, ""
    last = ""
    for _ in range(40):
        try:
            try:
                blk = block_cls(int(nbytes), shm_path=path)
            except FileExistsError:
                blk = block_cls.attach(path, int(nbytes))
            if need_pinned and not bool(getattr(blk, "pinned", False)):
                rel = getattr(blk, "release", None)
                if rel is not None:
                    try:
                        rel()
                    except Exception:  # noqa: BLE001
                        pass
                return None, f"the block of {nbytes} B is not page-locked in this process (cudaHostRegister refused it)"
            with _LOCK:
                _BLOCKS[path] = blk
            STATS["opened"] += 1
            return blk, ""
        except Exception as exc:  # noqa: BLE001 -- the other end's file is not at its size yet, or a real failure: named after the retries
            last = f"{type(exc).__name__}: {str(exc)[:120]}"
            time.sleep(0.05)
    return None, last


def card_of_rank(rank: int) -> str:
    """The world's card name of ``rank`` (formhp_pf2b_program.RANKS: "5090", "3080a", "v100b" ...), '' when the world does not name it."""
    try:
        from flliper.srt import formhp_pf2b_program as _pg

        return {int(r): str(c) for c, r in _pg.RANKS.items()}.get(int(rank), "")
    except Exception:  # noqa: BLE001
        return ""


def is_v100_rank(rank: int) -> bool:
    return card_of_rank(rank).startswith("v100")


def say_way(src: int, dst: int, relay: Any) -> None:
    """FORMHP-WAY: which way the blocks of this hand-off go, from the sender as it stands. Never raises."""
    try:
        from flliper.srt import formhp_way_guard as WG

        WG.note("handoff", int(src), int(dst), WG.BARLINK if relay is None else WG.RAM, None, "" if relay is None else f"{ENV}=1: through a block of pinned host memory")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s the way %s -> %s is not reported: %s: %s", MARK, src, dst, type(exc).__name__, exc)


class RelayBroken(RuntimeError):
    """Both ends were ready in an earlier episode -- the other end relays this one -- and THIS end cannot: the caller refuses the episode by name
    (never the mapped slot: the two ends would disagree)."""


def edge(kind: str, src: int, dst: int, li: int, nbytes: int, role: str, episode: int, *, can: bool = True, block_cls: Any = None,
         need_pinned: Optional[bool] = None) -> Any:
    """One END's question at its ARM of ``episode``: the edge's block (a uint8 host tensor of ``nbytes``, the offsets of the route's window) when
    THIS episode goes through it, else None (the mapped slot). ``role`` = "src" (the V100 that sends) or "dst" (the card that receives); ``can`` =
    this end has what the relay needs besides the block (the sender: its image buffer).

    The answer hangs on the two MARKS alone (module text, point 3), so both ends give the same one: both marks name an earlier episode -> the
    block, and an end that cannot deliver it then raises :class:`RelayBroken`. Otherwise None -- and this end, if the host's switch is on and it
    can, opens the block and leaves its mark for the episodes to come (that part never raises)."""
    who = f"{kind} {int(src)}->{int(dst)} li{int(li)}"
    E = int(episode)
    if E <= 0 or role not in ("src", "dst"):
        return None
    path = block_path(kind, src, dst, li, nbytes)
    if need_pinned is None:
        try:
            import torch

            need_pinned = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            need_pinned = True
    a, b = _read_int(mark_path(path, "src")), _read_int(mark_path(path, "dst"))
    if a is not None and b is not None and max(a, b) < E:
        if not can:
            raise RelayBroken(f"{MARK} {who} ({role}): both ends are ready since episode {max(a, b)} but this end lacks its part of the relay "
                              f"(the sender's image buffer)")
        try:
            blk, why = _open(path, int(nbytes), block_cls or _block_cls(), bool(need_pinned))
        except Exception as exc:  # noqa: BLE001
            blk, why = None, f"{type(exc).__name__}: {str(exc)[:120]}"
        if blk is None:
            raise RelayBroken(f"{MARK} {who} ({role}): both ends are ready since episode {max(a, b)} but this end cannot open the block: {why}")
        STATS["used"] += 1
        _say(f"use:{who}:{role}", f"{who} ({role}): from episode {E} on the hand-off goes through the block (both ends ready since episode "
                                  f"{max(a, b)})")
        return blk.t[: int(nbytes)]
    STATS["not_yet"] += 1
    mine = mark_path(path, role)
    try:
        if _read_int(mine) is None:
            if not decided():
                STATS["off"] += 1
                _say(f"off:{who}:{role}", f"{who} ({role}): the host's switch is off or not readable here ({decision_path()}) -- the mapped slot")
                return None
            if not can:
                STATS["failed"] += 1
                _say(f"can:{who}:{role}", f"{who} ({role}): this end lacks its part of the relay (the sender's image buffer) -- no mark, the mapped slot")
                return None
            blk, why = _open(path, int(nbytes), block_cls or _block_cls(), bool(need_pinned))
            if blk is None:
                STATS["failed"] += 1
                _say(f"open:{who}:{role}", f"{who} ({role}): block not opened ({why}) -- this end leaves no mark, the edge keeps the mapped slot")
                return None
            _write(mine, str(E))
            _say(f"ready:{who}:{role}", f"{who} ({role}): block of {int(nbytes) / float(1 << 20):.0f} MiB open and page-locked, ready since episode {E} "
                                        f"({path})")
    except Exception as exc:  # noqa: BLE001 -- becoming ready failed: no mark, the mapped slot (the other end sees no mark of this one)
        STATS["failed"] += 1
        _say(f"err:{who}:{role}", f"{who} ({role}): {type(exc).__name__}: {str(exc)[:140]} -- the mapped slot")
    return None
