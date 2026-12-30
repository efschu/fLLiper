# SPDX-License-Identifier: Apache-2.0
"""ds41-1228 FORMHP-LANDED: an expert of the host's RAM that no process registered comes to this card through page-locked memory; nobody stands in the copy call for it.

WHY. The last 13 or 14 rows of every layer are registered with no driver (``FLLIPER_FORMHP_COLD_PAGED_GIB``), so that the host may page them out. The driver stages such a row inside the copy call, and before that it lets the
card do all that is queued in front of it: a call for one of them took the 5090's thread 50 ms in the middle, up to 135, and that thread serves every card. Most of them the processor computes or a V100 trades for
(``formhp_peer_cold.trade_paged``, ``_far_beside``). What is left are the ones a prompt on another subject than the last ones asks for in earnest: DeepSeek-V4.1, 11 970 tokens behind short prompts, 156 of them in the
card's own share and 46 loaded late, for 225 lookups each in the middle -- 60 ms each for the processor, and 1.64 s of a pass of 3.75 the thread stood in their copy calls.

WHAT. The landing place (``formhp_landing.Landing``: page-locked, as long as 32 experts) is there for them. A wave that has such rows (:meth:`Landed.sources`) has them copied
there by three threads and takes them from there, like any registered row: the caller waits for the threads, never for the card. A place is free again once the wave's copies are through.

BEFORE THEIR WAVE. They are the last rows of a layer and so in its last wave, 14 of them where no V100 takes any: the thread waited 26 ms a layer for 155 MB (0.53 to 0.56 s a pass; 0.4 to 0.5 in a prompt on another subject).
So they set out with the layer's first wave (:meth:`Landed.prepare`), as many as there are places free for; nobody waits for that, and the rest set out with their wave, as before. The wave finds them there, or waits for
the rest of a copy. One that is not asked for after all gives its place to the next that needs it, once nobody writes into it any more. One whose row an exchange has written since, or may have (``stand``: the row's
generation, ``formhp_row_gen``, and the version of the tier map), is brought anew. The host has to be able to tell: a row of which it knows nothing sets out with its wave.

ONE BLOCK, TWO WAYS. It is made at the first row that needs it, by whichever way comes first, and it is one way's at a time. The other way begins every piece with ``Landing.begin``, this one takes the block back at its next
such row (:meth:`Landed._open`), with the same call: whoever has it next waits there until every copy out of it is through and nobody writes into a place any more -- a piece that was given up leaves threads and cards behind
that still do. Somebody who never comes back keeps his place, both ways do with the others (``Landing.places``). A block that cannot be had: named once, the driver stages the rows as before.

``FLLIPER_FORMHP_LANDED=0`` (also in the switch file, read at every wave) = the driver stages them, as before. ``FLLIPER_FORMHP_LANDED_EARLY=0`` (the same) = they set out with their own wave.

Third-party projects: the landing place is this tree's own. Basalt (MIT) registers all of its RAM; llama.cpp and ExLlamaV3 copy with a waiting thread."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Collection, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK, ENV, ENV_EARLY = "FORMHP-LANDED", "FLLIPER_FORMHP_LANDED", "FLLIPER_FORMHP_LANDED_EARLY"
THREADS = 3


def _set(name: str) -> bool:
    return str(os.environ.get(name, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def on() -> bool:
    return _set(ENV)


def early_on() -> bool:
    return on() and _set(ENV_EARLY)


class Early(NamedTuple):
    """A row that set out before its wave: where to, the threads' copies, whose bytes it held then."""

    place: int
    jobs: List[Any]
    stand: Any


class Landed:
    """``make(bytes an expert)`` -> the page-locked block (``formhp_landing.Landing``: ``ptr``, ``per``, ``slots``, ``block.t``), asked for at the first row that needs it; ``locked(address)`` = the driver knows this memory;
    ``move(to, from, bytes)`` = one thread's copy."""

    def __init__(self, make: Callable[[int], Any], locked: Callable[[int], bool], move: Callable[[int, int, int], Any], emit: Optional[Callable[[str], None]] = None):
        self._make, self._locked, self.move = make, locked, move
        self.emit = emit if emit is not None else logger.info
        self.land: Any = None
        self.off = ""                                      # why there is none
        self._pool: Optional[ThreadPoolExecutor] = None
        self._known: Dict[int, bool] = {}                  # address of a row -> the driver knows it
        self._mine, self._next = False, 0
        self._busy: Dict[int, Any] = {}                    # place -> the event behind the last copy out of it
        self._early: Dict[int, Early] = {}                 # address of a row -> it set out before its wave
        self.count = dict.fromkeys(("rows", "early", "waves", "ms", "full_ms"), 0.0)

    # -- whose the block is
    def _open(self, per: int) -> bool:
        """The block, made or taken over from the other way: whoever still writes into a place for it is waited for, and so are its copies out of them."""
        if self.land is None:
            try:
                self.land = self._make(per)
                begin = self.land.begin

                def begun(coming: Any) -> None:            # the other way begins a piece: the block is its own from here on
                    self._leave()
                    begin(coming)

                self.land.begin, self._begin = begun, begin
            except Exception as exc:  # noqa: BLE001 -- as before
                self.off = f"{type(exc).__name__}: {str(exc)[:300]}"
                logger.warning("%s OFF: %s -- the driver stages the rows no process registered inside the copy call, as before", MARK, self.off)
                return False
        if not self._mine:
            self._begin(())
            self._mine, self._next = True, 0
        return bool(self.land.places)

    def _leave(self) -> None:
        """The copies this way still has under way are noted at their places (``Landing.busy``): there whoever has the block next waits for them. What set out for a wave that will not come has landed by then."""
        self._forget(list(self._early))
        for place, ev in self._busy.items():
            self.land.busy[place] = ev
        self._busy.clear()
        self._mine = False

    # -- a wave
    def _far(self, t: torch.Tensor) -> bool:
        if t.device.type != "cpu":
            return False
        at = int(t.data_ptr())
        got = self._known.get(at)
        if got is None:
            got = self._known[at] = bool(self._locked(at))
        return not got

    def _forget(self, rows: Sequence[int]) -> None:
        """What set out early for these addresses is not taken from there: its place is free once nobody writes into it any more."""
        for job in [j for at in rows for j in self._early.pop(at).jobs]:
            job.exception()

    def _send(self, place: int, gu: torch.Tensor, down: torch.Tensor) -> List[Any]:
        """The threads' copies of one row into ``place``."""
        if self._pool is None:
            self._pool = ThreadPoolExecutor(THREADS, thread_name_prefix="formhp-landed")
        to, n = int(self.land.ptr) + place * int(self.land.per), int(gu.numel() * gu.element_size())
        return [self._pool.submit(self.move, to, int(gu.data_ptr()), n), self._pool.submit(self.move, to + n, int(down.data_ptr()), int(down.numel() * down.element_size()))]

    def prepare(self, gu: Sequence[torch.Tensor], down: Sequence[torch.Tensor], stand: Callable[[int], Any]) -> int:
        """Rows of waves to come, in their order: those no driver knows set out for the landing place now. Nobody waits for a place: what finds none is brought by its own wave. ``stand(j)`` = whose bytes the ``j``-th row
        holds now (None = nobody can tell, it is brought by its wave). -> how many set out"""
        n = 0
        for j, (g, d) in enumerate(zip(gu, down) if not self.off and early_on() else ()):
            at, whose = int(g.data_ptr()), stand(j) if self._far(g) else None
            if whose is None:
                continue
            if at in self._early:
                if self._early[at].stand == whose:
                    continue
                self._forget([at])
            size = sum(int(t.numel() * t.element_size()) for t in (g, d))
            if not self._open(size) or size > int(self.land.per):
                break
            place = self._place(wait=False)
            if place is None:
                break
            self._early[at] = Early(place, self._send(place, g, d), whose)
            n += 1
        return n

    def sources(self, gu: List[torch.Tensor], down: List[torch.Tensor], stand: Callable[[int], Any] = lambda j: None) -> List[int]:
        """The wave's rows, ``gu[j]`` and ``down[j]``: those no driver knows are copied into the landing place, unless they lie there already as what they are now (``stand``), and stand for themselves from there. -> the
        places taken (:meth:`gone` frees them)."""
        far = [j for j, t in enumerate(gu) if self._far(t)] if not self.off and on() else []
        if not far:
            return []
        size = [[int(t[j].numel() * t[j].element_size()) for t in (gu, down)] for j in far]
        if not self._open(sum(size[0])) or any(sum(v) > int(self.land.per) for v in size) or len(far) > len(self.land.places):
            return []                                      # (another size, or a wave longer than the block: the driver's way)
        t0, memory, jobs = time.perf_counter(), self.land.block.t, []
        there = [int(gu[j].data_ptr()) for j in far]
        self._forget([at for j, at in zip(far, there) if at in self._early and self._early[at].stand != stand(j)])
        early = [self._early.pop(at, None) for at in there]
        used = [e.place if e is not None else -1 for e in early]
        for i, (j, (n, m), e) in enumerate(zip(far, size, early)):
            if e is None:
                used[i] = self._place(used)
            jobs += self._send(used[i], gu[j], down[j]) if e is None else e.jobs
            at = used[i] * int(self.land.per)
            gu[j], down[j] = memory[at : at + n].view(gu[j].shape), memory[at + n : at + n + m].view(down[j].shape)
        failed = [x for x in [job.exception() for job in jobs] if x is not None]      # (whatever one of them met: nobody writes any more)
        if failed:
            raise failed[0]
        self.count["rows"] += len(used)
        self.count["early"] += sum(e is not None for e in early)
        self.count["waves"] += 1
        self.count["ms"] += (time.perf_counter() - t0) * 1000.0
        return used

    def _place(self, taken: Collection[int] = (), wait: bool = True) -> Optional[int]:
        """The next place that is none of ``taken``, once the copy out of it is through and nothing that set out early lies there. None = it is not free now (``wait`` False)."""
        places = self.land.places
        while places[self._next % len(places)] in taken:
            self._next += 1
        s = places[self._next % len(places)]
        early, ev = [at for at, e in self._early.items() if e.place == s], self._busy.get(s)
        if not wait and (early or (ev is not None and not ev.query())):
            return None
        self._forget(early)
        self._next += 1
        self._busy.pop(s, None)
        if ev is not None and not ev.query():
            t0 = time.perf_counter()
            ev.synchronize()
            self.count["full_ms"] += (time.perf_counter() - t0) * 1000.0
        return s

    def gone(self, places: Sequence[int], event: Any) -> None:
        """``event`` = behind the copies out of ``places`` (None = they are over)."""
        if event is not None:
            self._busy.update(dict.fromkeys(places, event))

    def end_round(self, round_no: int = -1) -> str:
        """The pass is over: so are its copies. -> the round's line, "" = no such row."""
        c, self.count = self.count, dict.fromkeys(self.count, 0.0)
        self._forget(list(self._early))                    # (between two passes the host may exchange the experts of these rows)
        if not c["rows"]:
            return ""
        for ev in self._busy.values():
            ev.synchronize()
        self._busy.clear()
        line = f"{MARK} round={int(round_no)} rows={c['rows']:.0f} waves={c['waves']:.0f} wait_ms={c['ms']:.1f} full_ms={c['full_ms']:.1f} early={c['early']:.0f} (experts no process registered, through the landing " \
               "place; wait = the thread for their copies there, full = of it for a free place, early = rows that had set out before their wave)"
        self.emit(line)
        return line


_MINE: Dict[str, Any] = {"landed": None}


def _block(per: int) -> Any:
    """The landing place of this process: the one there is, else made here, for whoever needs it next."""
    from flliper.srt.layers.moe import formhp_landing as home
    from flliper.srt import formhp_pf2b_boot as boot
    from flliper.srt.formhp_host_konto import note_shared
    from flliper.srt.layers.moe import formhp_bufswap_peer as bp

    with home.LOCK:
        land = home.HERE["landing"]
        if land is None:
            path = str(getattr(getattr(boot.host_cascade(), "mailbox", None), "path", "") or "")
            land = home.Landing(home.landing_path(bp.paths_for(path)["lanes"]) if path else "", per)
            if land.path:
                import atexit

                atexit.register(lambda p=land.path: os.path.exists(p) and os.unlink(p))
            if getattr(land.block, "pinned", False):
                home.HERE["landing"] = land
                note_shared("pd_landing", land.slots * land.per, f"{MARK}: {land.slots} experts on their way to the 5090 through page-locked memory")
    if land.per != per:
        raise RuntimeError(f"the landing place holds experts of {land.per} bytes, not {per}")
    if not getattr(land.block, "pinned", False):
        raise RuntimeError("the host has no page-locked memory left for the landing place")
    logger.info("%s ON: the rows no process registered come to this card through %d places of %.1f MiB, copied there by %d threads (%s=0 = staged by the driver inside the copy call)", MARK, land.slots, land.per / 2**20,
                THREADS, ENV)
    return land


def usable() -> bool:
    """A row no process registered can be loaded without holding the thread that asks."""
    ld = _MINE["landed"]
    return on() and (ld is None or not ld.off)


def mine() -> Optional[Landed]:
    """This process's; its block is made at the first row that needs one."""
    if _MINE["landed"] is None:
        from flliper.srt.layers.moe.formhp_landing import moved
        from flliper.srt.layers.moe.formhp_copy_gate import Driver

        try:
            _MINE["landed"] = Landed(_block, Driver().locked, moved)
        except Exception as exc:  # noqa: BLE001 -- no driver to ask: as before
            _MINE["landed"] = ld = Landed(_block, lambda at: True, moved)
            ld.off = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("%s OFF: %s", MARK, ld.off)
    return _MINE["landed"]
