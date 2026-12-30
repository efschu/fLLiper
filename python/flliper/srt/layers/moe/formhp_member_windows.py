# SPDX-License-Identifier: Apache-2.0
"""FORMHP-V100-WINDOWS: what the experts compute with goes from the 5090 to a V100 and back card to card, as between the 5090 and a 3080.

WHAT IT REPLACES. A V100 that is a rank of the world had its inbox in the host's RAM and answered into the host's RAM (``formhp_transport``, ``members``: "the pin routes that give a member BAR1 speed are the stage after
this one"). Every request of a round and every sum crossed the processor's memory twice.

THE WAY THERE. The V100 has its window in its own memory: ``cuMemAlloc`` and one pin into its BAR1 (``formhp_pf2b_epreg.PinDriver``: its driver exports nothing, barlink's module in it pins). The 5090 maps that range as it
maps a 3080's (``CudaDriver.map``) and writes requests, flags and table records into it. What stands behind this is a region with the surface of ``barlink_user_region.DirectedRegion``, so everything that writes into a 3080
writes into a V100: the C++ puts, the captured kernels, the sending of whole windows, the read-back in front of a flag.

THE WAY BACK is the 3080s' own, a region in the 5090's memory (``formhp_transport.select_exchange_link``, ``near_bytes``): a V100 binds a region of the 5090 as it binds the 3080s' arenas.

PROVED BEFORE IT IS USED (:func:`prove`), for each of these pairs and direction: every place of the window is written by the one side and read by the other, places that differ from each other; a flag behind a payload and a
flag alone arrive; and what the way carries, in GB/s. A pair that fails keeps the way through the RAM, and the log says so loudly, with the reason (``FORMHP-TRANSPORT PARTNER``). One V100 at a time.

``FLLIPER_FORMHP_V100_WINDOWS`` (default on; read at the start): 0 = the RAM, as before."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.distributed.device_communicators.barlink_user_region import DirectedRegion

logger = logging.getLogger(__name__)
MARK = "FORMHP-V100-WINDOWS"
#: bytes of one copy of the proof, and how often the way is timed
PIECE, TIMES = 16 << 20, 2


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_V100_WINDOWS.get())
    except Exception:  # noqa: BLE001 -- a stub environment: the default
        return True


class PinnedRegion(DirectedRegion):
    """Windows of the cards whose driver pins instead of exporting. ``own`` stays empty: the memory is the driver's (``holder`` = (driver, what it gave), ``binder`` = the host's driver, which has mapped the others')."""

    def _on(self, stream: Optional[int]) -> int:
        """The caller's stream; a stand-in without a card has none."""
        if stream is not None or torch.device(self.device).type != "cuda":
            return int(stream or 0)
        return int(torch.cuda.current_stream(torch.device(self.device)).cuda_stream)

    def put(self, dst: int, source_ptr: int, nbytes: int, offset: int = 0, stream: Optional[int] = None) -> None:
        super().put(dst, source_ptr, nbytes, offset, self._on(stream))

    def get(self, src: int, offset: int, out_ptr: int, nbytes: int, stream: Optional[int] = None) -> None:
        super().get(src, offset, out_ptr, nbytes, self._on(stream))

    def fence(self, dst: int, stream: Optional[int] = None) -> None:
        super().fence(dst, self._on(stream))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.tensor = self.fence_word = None
        maps, self.peers = self.peers, {}
        for m in maps.values():
            try:
                self.binder.unmap(m)
            except Exception as exc:  # noqa: BLE001 -- the other steps run all the same
                logger.warning("%s rank %d: a window stays mapped: %s: %s", MARK, self.rank, type(exc).__name__, exc)
        if self.holder is not None:
            driver, a = self.holder
            self.holder = None
            driver.free(a)


class Opened(NamedTuple):
    region: Optional[Any]                                    # of this rank: the windows it writes into, or its own; None = it has no part in any
    why: Dict[int, str]                                      # member -> why the host does not write into its memory; and
    at: Dict[int, Tuple[int, int]]                           # member -> (offset, bytes) of its window in its card's BAR1: the same on every rank


def open_windows(rv: Any, device: Any, *, host_rank: int, members: Sequence[int], window_bytes: int, pin: Optional[Callable[[], Any]] = None, reach: Optional[Callable[[], Any]] = None,
                 cuda: Optional[Callable[[], Any]] = None) -> Opened:
    """COLLECTIVE, the same call on every rank; never raises for one rank's failure. ``pin()`` = the driver a member makes its window with, ``reach()`` = the one the host maps it with, ``cuda()`` = who copies (tests)."""
    from flliper.srt import formhp_pf2b_epreg as EPR

    rank, size = int(rv.rank), EPR.pin_size(int(window_bytes))
    why: Dict[int, str] = {}
    offers: Dict[int, Dict[str, Any]] = {}
    mine: Optional[Tuple[Any, Dict[str, Any]]] = None
    for m in members:                                        # one card after the other: a window is zeroed as it is made
        said: Any = None
        if rank == m:
            try:
                driver = (pin or EPR.PinDriver)()
                a = driver.alloc(device, size)
                mine, said = (driver, a), {"bdf": driver.bdf(device), "at": int(a["bar1_offset"])}
            except Exception as exc:  # noqa: BLE001
                said = f"no window of {size >> 20} MiB in its BAR1: {type(exc).__name__}: {str(exc)[:300]}"
        said = rv.gather(said)[m]
        if isinstance(said, dict):
            offers[m] = said
        else:
            why[m] = str(said)
    maps: Dict[int, Any] = {}
    bad: Dict[int, str] = {}
    driver = None
    if rank == host_rank and offers:
        try:
            driver = (reach or EPR.CudaDriver)()
        except Exception as exc:  # noqa: BLE001
            bad = {m: f"{type(exc).__name__}: {str(exc)[:300]}" for m in offers}
        for m, o in offers.items():
            if m in bad:
                continue
            try:
                maps[m] = driver.map(o["bdf"], o["at"], size)
            except Exception as exc:  # noqa: BLE001
                bad[m] = f"the host card does not map its window: {type(exc).__name__}: {str(exc)[:300]}"
        bad.update({m: w for m, w in _pending(device, maps).items() if m not in bad})
    why.update(rv.gather(bad)[host_rank])
    good = [m for m in offers if m not in why]
    for m in [m for m in maps if m not in good]:
        driver.unmap(maps.pop(m))
    if mine is not None and rank not in good:
        mine[0].free(mine[1])
        mine = None
    at = {m: (int(offers[m]["at"]), size) for m in good}     # (of every rank: the proofs behind this are collective)
    if rank not in (host_rank, *good) or not good:
        return Opened(None, why, at)
    region = PinnedRegion(name="formhp-exchange-v100", sizes=tuple(size if r in good else 0 for r in range(rv.world)), edges=tuple((host_rank, m) for m in good), rank=rank, device=device, own=(0, 0, 0),
                          peers=maps, tensor=mine[1]["tensor"] if mine is not None else None, dmabuf_fd=-1, foreign_fds=[], cuda=(cuda or _cuda)(), holder=mine, binder=driver,
                          fence_word=torch.zeros(1, dtype=torch.int32, device=device))
    return Opened(region, why, at)


def _cuda() -> Any:
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

    return bb._Cuda()


def _pending(device: Any, maps: Any) -> Dict[int, str]:
    """An error the mapping left behind in the runtime: read here, or the next allocation of somebody else raises it."""
    if not maps or torch.device(device).type != "cuda":
        return {}
    from flliper.srt.distributed.device_communicators.barlink_user_region import pending_cuda_error

    text = pending_cuda_error(_cuda(), device)
    return {m: f"CUDA error pending behind the mapping: {text}" for m in maps} if text else {}


# ---- the proof --------------------------------------------------------------------------------------------------------------------------------------------
def _piece(seed: int, i: int, n: int, device: Any) -> torch.Tensor:
    """uint8 [n], another one for every place ``i``."""
    x = torch.arange(n // 4 + 1, dtype=torch.int32, device=device)
    return (x * (2 * seed + 2654435) + i * 40503 + seed).view(torch.uint8)[:n]


def prove(rv: Any, device: Any, make: Callable[[], Any], *, src: int, dst: int, nbytes: int, own: Callable[[], torch.Tensor], piece: int = 0) -> Tuple[str, float]:
    """COLLECTIVE (the others only listen). ``make()`` on ``src`` = its transport into the region (``Bar1ExchangeTransport``), ``own()`` on ``dst`` = the region's first ``nbytes``, which nobody uses yet: they are zero again
    afterwards. -> ("" or what is wrong, GB/s), the same on every rank."""
    rank, card, piece = int(rv.rank), torch.device(device).type == "cuda", int(piece) or PIECE
    ends = [(a, min(piece, nbytes - 64 - a)) for a in range(0, nbytes - 64, piece)]
    flags, seed, rate, why = (nbytes - 64, nbytes - 32), 7 * src + dst + 1, 0.0, ""

    def settle() -> None:
        if card:
            torch.cuda.current_stream(torch.device(device)).synchronize()

    if rank == src:
        try:
            t = make()

            def put(x: torch.Tensor, at: int) -> None:
                t.stage(x)
                t.put(dst, x.data_ptr(), int(x.numel()), at)

            for i, (at, n) in enumerate(ends):
                put(_piece(seed, i, n, device), at)
                settle()                                     # (the piece's memory goes with the next one)
            t.set_flag(dst, flags[0], 41)                    # behind a payload: read back first
            t.set_flag(dst, flags[1], 43)                    # alone
            settle()
            last = _piece(seed, len(ends) - 1, ends[-1][1], device)
            settle()
            for _ in range(TIMES):
                t0 = time.perf_counter()
                for _k in range(4):
                    put(last, ends[-1][0])
                t.set_flag(dst, flags[0], 41)
                settle()
                rate = max(rate, 4 * int(last.numel()) / max(1e-9, time.perf_counter() - t0) / 1e9)
        except Exception as exc:  # noqa: BLE001 -- the pair's verdict
            why = f"the writes failed: {type(exc).__name__}: {str(exc)[:300]}"
    told = rv.gather((why, rate))[src]
    why, seen = told[0], ""
    if rank == dst:
        try:
            win = own()
            if not why:
                settle()
                for i, (at, n) in enumerate(ends):
                    wrong = int((win[at: at + n] != _piece(seed, i, n, win.device)).sum())
                    if wrong:
                        seen = f"{wrong} of {n} bytes at {at} are not what rank {src} wrote"
                        break
                got = [int(win[f: f + 4].view(torch.int32).item()) for f in flags]
                if not seen and got != [41, 43]:
                    seen = f"the flags read {got} instead of [41, 43]"
            win[:nbytes].zero_()
            settle()
        except Exception as exc:  # noqa: BLE001
            seen = f"the owner could not look: {type(exc).__name__}: {str(exc)[:300]}"
    return why or rv.gather(seen)[dst], float(told[1])


def tell(src: int, dst: int, way: str, gbps: float, why: str) -> None:
    """What the pair does, for the one place that knows every way between the cards (``formhp_way_guard``), where the tree has it."""
    try:
        from flliper.srt import formhp_way_guard as guard

        guard.note("compute", src, dst, way, gbps or None, why)
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s: the guard did not take %d -> %d: %s: %s", MARK, src, dst, type(exc).__name__, exc)
