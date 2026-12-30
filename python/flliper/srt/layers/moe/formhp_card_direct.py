"""v100-direkt-1228: a V100's expert slots, open to every other card: to the 5090 and the 3080s over barlink, to the other V100 by the NVIDIA driver's own peer to peer.

``formhp_card_paths`` asked the V100s for a dma-buf of every layer. Their driver (580) has none to give (NV_ESC_EXPORT_TO_DMABUF_FD status 0x56), so no card ever had a V100's rows and
every expert that left one went over the host's RAM. Here is the way each card really has:

  * THE ARENA of a V100 lies in one range of addresses with its layers one behind the other (:class:`Block`), each an allocation of its own: a card that gives its memory back while the server runs has it again where it was
    (``formhp_card_leave``). ``cuMemAlloc`` never gives an address twice (14 GiB freed and taken again three times: three other places);
  * THE 3080s do nothing: the V100 reads their slots and writes them itself (``formhp_card_paths``, ``formhp_card_push``), 12 GB/s both ways;
  * THE 5090 maps both arenas where they have their place, every layer pinned into the V100's BAR1 by barlink's module (``formhp_pf2b_epreg.bar1_pin`` / ``CudaDriver.map``): then its engine reads and writes a
    V100's rows as it does a 3080's, 13.7 GB/s from each of them, as many experts in one call as somebody wants. A card on its driver registers about 125 GiB of addresses at the most, mapped BAR1 included, and refuses
    the rest. With EXL3 the experts in RAM (82) and the 3080s' arenas (36) nearly fill it: with both V100s' arenas on top the 5090 went without 22.5 GiB of the experts in RAM, and the first prompt stood still.
    With GGUF experts 40 lie in RAM: 102 with everything (:func:`wanted`, :func:`no_room`);
  * WHERE THEY HAVE NOT, and for the 3080s: who needs more than the V100 does by itself goes by its landing area, a few experts' room pinned and mapped that way (``formhp_card_station``). There an expert at a
    time is asked for, laid down by the V100's lane, told and fetched: in a prompt of 102 000 tokens the 5090 stood still for 1.4 of 18 s for nothing but these;
  * THE OTHER V100 opens the same block with the NVIDIA driver, peer to peer: every layer by the file its owner shares it with (:class:`_Shared`), one from ``cuMemAlloc`` with ``cuIpcOpenMemHandle`` (:class:`_Opened`). For that a
    V100's process sees both cards, its own one first (``entrypoints.foreign_rank_cards``).

A pair stands when a pattern written over it has arrived in every layer. One that does not stand is named with its reason, on every rank."""

from __future__ import annotations

import ctypes as C
import errno
import logging
import os
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_swallowed import note_poison
from flliper.srt.layers.moe import formhp_swap_direct as sd

logger = logging.getLogger(__name__)
MARK = "FORMHP-CARD-DIRECT"
GRANULE = 2 << 20                  # a layer begins and ends on the driver's own page: 64 KiB is what a pin needs
IPC_LAZY_PEER = 0x1                # CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS


ENV = "FLLIPER_FORMHP_V100_DIRECT"


def on() -> bool:
    """``FLLIPER_FORMHP_V100_DIRECT`` (default 1; read at the boot, and asked by ``formhp_card_station.open_now`` before every exchange). 0 = a V100's arena as before, no landing area."""
    return sd._env_flag(ENV, True)


#: ``FLLIPER_FORMHP_V100_ARENA_OPEN`` (read at the start): 1 = every V100 pins its arena into its BAR1 and the 5090 maps it if there is room, 0 = nobody does. Not set: with GGUF experts
ENV_ARENA = "FLLIPER_FORMHP_V100_ARENA_OPEN"


def wanted() -> bool:
    """Is a V100's arena to be open to the 5090? (Whether the 5090 has room for it is asked when it is offered: :func:`no_room`.)"""
    try:
        said = str(os.environ.get(ENV_ARENA, "") or "").strip().lower()
        return on() and (said not in ("0", "false", "off", "no") if said else str(getattr(sd._fmt(), "name", "")) == "gguf")
    except Exception as exc:  # noqa: BLE001 -- then as before
        logger.warning("%s: whether the V100s' arenas are to be open is not known: %s: %s", MARK, type(exc).__name__, exc)
        return False


def tables_mib(totals_mib: Iterable[int]) -> int:
    """MiB a card's driver keeps for arenas it maps, or pins into its own BAR1: 8 B a page of 4 KiB at the most, reckoned for the V100s' whole memory (``totals_mib``); 0 = none is to be open."""
    n = sum(int(t) for t in totals_mib) if wanted() else 0
    return -(-n * 8 // 4096)


def no_room(offers: Mapping[int, Mapping[str, Any]], coming: int = 0) -> str:
    """Why the 5090's driver has no room for the arenas it is offered, "" = it has: what is registered already and the experts in RAM that will be (``coming``) come first (``formhp_registered.beside``)."""
    from flliper.srt import formhp_registered as reg

    n = sum(sum(o["sizes"]) for o in offers.values() if o["pins"])
    return reg.beside("the V100s' arenas", n, {"the experts in RAM": int(coming)}) if n else ""


NOT_MAPPED = {True: "the 5090 does not map a V100's whole arena: with it more than the 127 GiB its driver registers for a card would be asked for",
              False: "the V100 reads and writes this card itself"}


class IpcHandle(C.Structure):
    _fields_ = [("reserved", C.c_ubyte * 64)]


def _up(n: int) -> int:
    return -(-int(n) // GRANULE) * GRANULE


def _vmm(driver: Any) -> Any:
    """Who allocates at an address of the caller's choice, for the card of ``driver`` (``barlink_bar1._Cuda``); None = no card here."""
    if not torch.cuda.is_available():
        return None
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

    return bb._Cuda()


class Block:
    """The arena of one V100, or its landing area (``pin``: into its BAR1): one range of addresses, ``sizes[i]`` bytes for its i-th part, handed out in that order (:meth:`alloc`)."""

    def __init__(self, sizes: Sequence[int], device: Any, *, driver: Any = None, view: Optional[Callable[[int, int, Any], torch.Tensor]] = None, pin: bool = False):
        from flliper.srt import formhp_pf2b_epreg as EPR

        self.device, self.drv, self._epr, self._view = device, driver or EPR.PinDriver(), EPR, view
        self.sizes = [_up(s) for s in sizes]
        self.at = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.total, self._given, self.fd, self.pins, self.why = sum(self.sizes), 0, -1, [], ""
        self.drv._ensure_ctx(device)
        #: karten-1229: its memory is the driver's for now (:meth:`give_back`); has it pins when it has memory?
        self.out, self.pinned = False, False
        #: who allocates its parts at their places, their handles and the files they are shared by; ``stays`` = why it is one cuMemAlloc instead, and cannot be given back
        self.vmm: Any = None
        self.ordinal, self.base = int(getattr(device, "index", None) or 0), 0
        self.handles: List[int] = []
        self.files: List[int] = []
        self.stays = self._in_parts()
        if self.vmm is None:
            p = C.c_uint64()
            self.drv._ck(self.drv._cu().cuMemAlloc_v2(C.byref(p), C.c_size_t(self.total)), f"cuMemAlloc(the arena, {self.total >> 20} MiB)")
            self.base = int(p.value)
        if pin:
            self._pin()
            self.pinned = bool(self.pins)

    def _in_parts(self) -> str:
        """The range of addresses that stays this block's, and memory for every part in it. -> "" or why not: then it has nothing. (The other V100 gets at a part by a file of this process alone, so that is asked first, of the process
        above this one: of itself every process is allowed to. Without it two V100s would have no way to each other.)"""
        from flliper.srt.distributed.device_communicators.barlink_user_region import fetch_fd

        try:
            v = _vmm(self.drv)
            if v is None:
                return "there is no card"
            try:
                os.close(fetch_fd(os.getppid(), 0))
            except OSError as exc:
                if exc.errno != errno.EBADF:                   # (it is allowed, and there is no such file)
                    raise
            self.base = int(v.vmm_reserve(self.ordinal, self.total)[0])
            self.vmm = v
            self._fill()
            return ""
        except Exception as exc:  # noqa: BLE001 -- as before then, and by name
            if self.vmm is not None:
                self.vmm.drv.cuMemAddressFree(C.c_ulonglong(self.base), C.c_size_t(self.total))
            self.vmm = None
            logger.warning("%s: %d MiB do not lie in parts at addresses of their own (%s: %s): one cuMemAlloc, and this card cannot leave a running server", MARK, self.total >> 20, type(exc).__name__, exc)
            return f"{type(exc).__name__}: {exc}"

    def _fill(self) -> None:
        """Memory for every part, at its place, and a file to share it by. All of it or none."""
        try:
            for at, size in zip(self.at, self.sizes):
                self.handles.append(int(self.vmm.vmm_alloc_at(self.ordinal, size, self.base + at, rdma=True)[1]))
                self.files.append(int(self.vmm.export_shareable(self.handles[-1])))
        except Exception:
            self._empty()
            raise

    def _empty(self) -> None:
        """.. and gone. The card is through with everything first: cuMemUnmap does not wait for whoever still reads or writes there."""
        if self.handles:
            self.vmm._d("cuCtxSynchronize")
        while self.files:
            os.close(self.files.pop())
        while self.handles:
            i = len(self.handles) - 1
            self.vmm.vmm_drop(self.base + self.at[i], self.handles[i], self.sizes[i])
            self.handles.pop()

    def _pin(self) -> None:
        """Every layer into BAR1, or none of them: half an arena is no source, and what it holds of BAR1 others need."""
        got: List[Dict[str, Any]] = []
        self.why = ""
        try:
            if self.base % self._epr.PIN_ALIGN:
                raise self._epr.PinError(f"the arena begins at {self.base:#x}, not on a pin's granule")
            self.fd = self.fd if self.fd >= 0 else self.drv._ctl()
            for at, size in zip(self.at, self.sizes):
                got.append(self._epr.bar1_pin(self.fd, self.base + at, size, self.drv.bdf(self.device), ioctl=self.drv._ioctl))
            self.pins = got
        except Exception as exc:  # noqa: BLE001 -- the arena serves its own card all the same, and the other V100
            self.why = f"BAR1 took {sum(self.sizes[:len(got)]) >> 20} of {self.total >> 20} MiB of the arena: {type(exc).__name__}: {exc}"
            for p in got:
                self._epr.bar1_unpin(self.fd, p["handle"], ioctl=self.drv._ioctl)

    def alloc(self, size: int) -> Tuple[Tuple[int, int, int], torch.Tensor]:
        """``formhp_swap_direct.born_tensors``' allocator: the next layer's part."""
        i = self._given
        if i >= len(self.sizes) or _up(size) != self.sizes[i]:
            raise ValueError(f"{MARK}: layer {i} asks for {size} B, the arena was made for {self.sizes[i] if i < len(self.sizes) else 'no further layer'}")
        self._given += 1
        at, full = self.base + self.at[i], self.sizes[i]
        if self._view is not None:
            return (at, 0, full), self._view(at, full, self.device)
        from flliper.srt.distributed.device_communicators.barlink_user_region import _CudaArrayView

        return (at, 0, full), torch.as_tensor(_CudaArrayView(at, full, keep=self), device=self.device)

    def give_back(self) -> int:
        """karten-1229: the memory is the driver's again. The addresses stay this block's: every field, the tables of a prompt's kernels and the recorded rounds go on pointing there, and nobody uses them until
        :meth:`take_again`. Only behind everybody who has it mapped (``formhp_card_leave.give_back`` asks for that): a pin ends with its memory, and what a card writes through an old mapping lands in whoever gets that place in
        BAR1 next. -> its bytes, 0 = it has none. Raises where it is one cuMemAlloc (:attr:`stays`)."""
        if self.vmm is None:
            raise RuntimeError(f"{MARK}: this memory has no addresses of its own, it would not come back to them: {self.stays}")
        if self.out and not self.handles:                      # (an attempt before this one may have come to a stop halfway: then the rest goes now)
            return 0
        self.drv._ensure_ctx(self.device)
        pins, self.pins = self.pins, []
        bad = [w for w in (self._epr.bar1_unpin(self.fd, p["handle"], ioctl=self.drv._ioctl) for p in pins) if w]
        if bad:
            logger.warning("%s: %d of %d pins were not taken back (%s); they end with the memory", MARK, len(bad), len(pins), bad[0])
        self.out = True
        self._empty()
        return self.total

    def take_again(self) -> None:
        """karten-1229: memory at the addresses it had, all zeros, pinned as it was. Raises, and has none, where the driver has no room for all of it or does not pin it. A block that has its memory keeps it, with what lies there."""
        was = self.out
        try:
            if was:
                self.drv._ensure_ctx(self.device)
                self._fill()
                self.out = False
                for at, size in zip(self.at, self.sizes):
                    self.vmm.memset_d8(self.base + at, 0, size)
                self.vmm._d("cuCtxSynchronize")
            if self.pinned and not self.pins:
                self._pin()
                if not self.pins:
                    raise RuntimeError(self.why)
        except Exception:
            if was:
                self.give_back()
            raise

    def offer(self) -> Dict[str, Any]:
        """What the other cards need: the pins for the 5090 and the 3080s, the files of its parts or the driver's handle for the other V100. ``stays`` = why its card cannot leave ("" = it can)."""
        h, ipc, why = IpcHandle(), None, ""
        try:
            if self.vmm is not None:
                return dict(self._offer(None, ""), pid=os.getpid(), fds=list(self.files))
            self.drv._ensure_ctx(self.device)
            self.drv._ck(self.drv._cu().cuIpcGetMemHandle(C.byref(h), C.c_uint64(self.base)), "cuIpcGetMemHandle(the arena)")
            ipc = bytes(h)
        except Exception as exc:  # noqa: BLE001
            why = f"{type(exc).__name__}: {exc}"
        return self._offer(ipc, why)

    def _offer(self, ipc: Optional[bytes], why: str) -> Dict[str, Any]:
        return {"bdf": self.drv.bdf(self.device), "sizes": list(self.sizes), "at": list(self.at), "pins": [int(p["bar1_offset"]) for p in self.pins], "why": self.why, "ipc": ipc,
                "ipc_why": why, "stays": self.stays}


_BLOCK: List[Block] = []           # this process's arena (one V100 a process)
_REFUSED: List[str] = []           # ... or why it has none


def allocator(sizes: Sequence[int], device: Any = None, **kw: Any) -> Optional[Callable[[int], Any]]:
    """The allocator of a V100's library, or None: switched off, another card, or refused (named) -- then the arena is made as before."""
    if not on() or not (kw or torch.cuda.is_available()):
        return None
    try:
        device = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        if not kw:
            from flliper.srt import formhp_card_profile as CPF

            if CPF.current(device).region_driver != "pin":
                return None
        b = Block(sizes, device, **{"pin": wanted(), **kw})
    except Exception as exc:  # noqa: BLE001
        _REFUSED[:] = [f"{type(exc).__name__}: {exc}"]
        logger.warning("%s: no arena the other cards can reach (%s) -- this card's experts leave over the host's RAM", MARK, _REFUSED[0])
        return None
    _BLOCK[:] = [b]
    logger.info("%s arena of %d layers, %d MiB in one piece at %#x: %s", MARK, len(b.sizes), b.total >> 20, b.base, b.why or f"open to {'the 5090 and ' if b.pins else ''}the other V100")
    return b.alloc


def _nothing(why: str) -> Dict[str, Any]:
    return {"why": why, "ipc_why": why, "pins": [], "ipc": None, "sizes": [], "at": [], "check": [], "bdf": "", "stays": why}


def block_of(arenas: Sequence[Any]) -> Optional[Block]:
    """The block these arenas are, in their layers' order, None = they are not in one."""
    return next((b for b in _BLOCK if [int(a.handle[0]) for a in arenas] == [b.base + at for at in b.at]), None)


def offered(arenas: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """This rank's offer for the arenas in their layers' order; None = they are not of this kind (a card whose driver exports)."""
    if not _BLOCK:
        return _nothing(_REFUSED[0]) if _REFUSED else None
    b = block_of(arenas)
    if b is None:
        return None
    try:
        return dict(b.offer(), check=[int(a.layout.check_off) for a in arenas])
    except Exception as exc:  # noqa: BLE001 -- the other ranks stand at the gather: they get the reason, not silence
        return _nothing(f"{type(exc).__name__}: {exc}")


class _Away:
    """Where somebody's memory was seen whose card is out (karten-1229): whoever asks is told, and gets no address."""

    def __init__(self, owner: int):
        self.owner = int(owner)

    def __getitem__(self, _i: Any) -> int:
        raise RuntimeError(f"{MARK}: this card does not see the memory of rank {self.owner} now: that card is out, or on its way")

    def __int__(self) -> int:
        return self[0]


class Reach:
    """One V100's arena as this card sees it. ``ptr(owner, i)`` like ``barlink_user_region.AdoptedRegions``. ``way`` (:class:`_Slices`, :class:`_Opened`) takes it down while the server runs and puts it back."""

    def __init__(self, owner: int, at: Sequence[int], way: Any = None, sizes: Sequence[int] = ()):
        self.owner, self.at, self.way, self.sizes = int(owner), [int(x) for x in at], way, [int(n) for n in sizes]

    def ptr(self, owner: int, i: int) -> int:
        if int(owner) != self.owner:
            raise RuntimeError(f"{MARK}: rank {owner} asked of the arena of rank {self.owner}")
        return self.at[int(i)]

    def spans(self) -> List[Tuple[int, int]]:
        """[(from, behind)] of what this card sees now."""
        return [] if isinstance(self.at, _Away) else [(a, a + n) for a, n in zip(self.at, self.sizes)]

    def pieces(self) -> int:
        """How many pieces of it are mapped here."""
        return self.way.pieces()

    def going(self) -> Iterator[int]:
        """karten-1229: taken down piece by piece, behind each how many are left; returned at the end what is still mapped here ([] = nothing), asked again it tries those again. From the first step on nobody gets an address of it.
        No copy may name it: whoever calls has asked."""
        self.at = _Away(self.owner)
        return (yield from self.way.going())

    def let_go(self) -> List[str]:
        return ended(self.going())

    def coming(self, o: Mapping[str, Any]) -> Iterator[int]:
        """karten-1229: the owner's new :meth:`Block.offer`, piece by piece. Raises, and this card sees nothing of it."""
        if list(o["sizes"]) != self.sizes:
            raise RuntimeError(f"{MARK}: rank {self.owner} offers {len(o['sizes'])} pieces of {sum(o['sizes']) >> 20} MiB, this card had {len(self.sizes)} of {sum(self.sizes) >> 20}")
        self.at = yield from self.way.coming(o)


def ended(steps: Iterator[Any]) -> Any:
    """What a generator returns, all its steps at once."""
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


class _Slices:
    """The 5090's way to a V100's memory (:func:`over_barlink`): a registration a pin, all of them or none."""

    def __init__(self, driver: Any, bdf: str):
        self.driver, self.bdf, self.maps, self.held = driver, bdf, [], set()

    def coming(self, o: Mapping[str, Any]) -> Iterator[int]:
        if len(o["pins"]) != len(o["sizes"]) or not o["pins"]:
            raise RuntimeError(o["why"] or "the arena is not in BAR1")
        n = len(self.maps)
        try:
            for i, (off, size) in enumerate(zip(o["pins"], o["sizes"])):
                if i >= n:
                    self.maps.append(self.driver.map(self.bdf, int(off), int(size)))
                elif i not in self.held or not self.driver.whole(self.maps[i]):
                    self.held.add(i)                                                         # (where it does not come, :meth:`going` finds out what is left of it)
                    self.driver.occupy(self.maps[i], self.bdf, int(off))                     # (at the address it had, or not at all)
                self.held.add(i)
                yield len(o["pins"]) - 1 - i
        except Exception:
            for m in self.maps[n:]:
                self.driver.unmap(m)
            self.maps, self.held = self.maps[:n], {i for i in self.held if i < n}
            ended(self.going())
            raise
        return [int(m.dev_ptr) for m in self.maps]

    def pieces(self) -> int:
        return len(self.held)

    def going(self) -> Iterator[int]:
        left, held = [], sorted(self.held)
        for k, i in enumerate(held):
            why = self.driver.vacate(self.maps[i])
            if why:
                left.append(f"piece {i}: {why}")
            else:
                self.held.discard(i)
            yield len(held) - 1 - k
        return left


class _Shared:
    """The other V100's way (:func:`over_nvidia`) to a block in parts: each opened by the file its owner shares it with, at its place in a range of addresses of this process that stays, too. The driver keeps a part until the last
    process has let go of it."""

    def __init__(self, driver: Any, device: Any):
        self.driver, self.device, self.vmm, self.ordinal, self.base = driver, device, _vmm(driver), int(getattr(device, "index", None) or 0), None
        self.held: Dict[int, Tuple[int, int, int]] = {}                        # {part: (where, its handle here, bytes)}

    def coming(self, o: Mapping[str, Any]) -> Iterator[int]:
        from flliper.srt.distributed.device_communicators.barlink_user_region import fetch_fd

        self.driver._ensure_ctx(self.device)
        if self.base is None:
            self.base = int(self.vmm.vmm_reserve(self.ordinal, sum(int(n) for n in o["sizes"]))[0])
        try:
            for i, (at, size, fd) in enumerate(zip(o["at"], o["sizes"], o["fds"])):
                if i not in self.held:
                    f = fetch_fd(int(o["pid"]), int(fd))
                    try:
                        self.held[i] = (self.base + int(at), int(self.vmm.vmm_open(self.ordinal, int(size), self.base + int(at), f)), int(size))
                    finally:
                        os.close(f)
                yield len(o["fds"]) - 1 - i
        except Exception:
            ended(self.going())
            raise
        return [self.base + int(at) for at in o["at"]]

    def pieces(self) -> int:
        return len(self.held)

    def going(self) -> Iterator[int]:
        left, held = [], sorted(self.held)
        for k, i in enumerate(held):
            try:
                self.driver._ensure_ctx(self.device)
                self.vmm._d("cuCtxSynchronize")                              # (cuMemUnmap does not wait for a copy)
                self.vmm.vmm_drop(*self.held[i])
                del self.held[i]
            except Exception as exc:  # noqa: BLE001 -- told: the owner keeps its memory
                left.append(f"piece {i}: {type(exc).__name__}: {exc}")
            yield len(held) - 1 - k
        return left


class _Opened:
    """The other V100's way (:func:`over_nvidia`) to a block from one cuMemAlloc: the allocation opened in one piece by the driver both cards run on. Its owner's ``cuMemFree`` with it open is an error nobody hears of."""

    def __init__(self, driver: Any, device: Any):
        self.driver, self.device, self.base = driver, device, None

    def coming(self, o: Mapping[str, Any]) -> Iterator[int]:
        if not o["ipc"]:
            raise RuntimeError(o["ipc_why"] or "the driver gave no handle")
        if self.base is None:
            self.driver._ensure_ctx(self.device)
            f = self.driver._cu().cuIpcOpenMemHandle_v2
            f.argtypes = [C.c_void_p, IpcHandle, C.c_uint]
            p = C.c_uint64()
            self.driver._ck(f(C.byref(p), IpcHandle.from_buffer_copy(o["ipc"]), IPC_LAZY_PEER), "cuIpcOpenMemHandle (this process has to see both V100s: CUDA_VISIBLE_DEVICES)")
            self.base = int(p.value)
            yield 0
        return [self.base + int(at) for at in o["at"]]

    def pieces(self) -> int:
        return int(self.base is not None)

    def going(self) -> Iterator[int]:
        if self.base is not None:
            try:
                self.driver._ensure_ctx(self.device)
                self.driver._ck(self.driver._cu().cuIpcCloseMemHandle(C.c_uint64(self.base)), "cuIpcCloseMemHandle")
            except Exception as exc:  # noqa: BLE001 -- told: the owner keeps its memory
                return [f"{type(exc).__name__}: {exc}"]
            self.base = None
            yield 0
        return []


def over_barlink(owner: int, o: Mapping[str, Any], driver: Any = None) -> Reach:
    """The 5090's and the 3080s' way: every pin of the owner mapped by this card."""
    if len(o["pins"]) != len(o["sizes"]) or not o["pins"]:
        raise RuntimeError(o["why"] or "the arena is not in BAR1")
    if driver is None:
        from flliper.srt import formhp_pf2b_epreg as EPR

        driver = EPR.CudaDriver()
    way = _Slices(driver, o["bdf"])
    return Reach(owner, ended(way.coming(o)), way, o["sizes"])


def over_nvidia(owner: int, o: Mapping[str, Any], device: Any, driver: Any = None) -> Reach:
    """The other V100's way: the owner's memory opened by the driver both cards run on."""
    if not o["ipc"] and not o.get("fds"):
        raise RuntimeError(o["ipc_why"] or "the driver gave no handle")
    if driver is None:
        from flliper.srt import formhp_pf2b_epreg as EPR

        driver = EPR.PinDriver()
    way = _Shared(driver, device) if o.get("fds") else _Opened(driver, device)
    return Reach(owner, ended(way.coming(o)), way, o["sizes"])


class Still:
    """What :func:`open_direct` opened, did not find standing, and could not close: {owner: this card's}, and every rank's as (reader, owner). Nobody uses it; its owner's memory is seen all the same (``formhp_card_leave``)."""

    def __init__(self) -> None:
        self.mine: Dict[int, Reach] = {}
        self.pairs: set = set()


def open_direct(cpu_group: Any, device: Any, offers: Mapping[int, Mapping[str, Any]], arenas: Sequence[Any], *, rank: int, members: Sequence[int], world: int, cuda: Any,
                host_rank: int = 0, ways: Optional[Tuple[Callable, Callable]] = None, whole: bool = False, coming: int = 0, still: Optional[Still] = None) -> Tuple[Dict[int, Reach], Dict[Tuple[int, int], str]]:
    """COLLECTIVE, never raises for one rank's failure. ``offers`` = {V100 rank: its :func:`offered`}. ``whole``: they are arenas, not landing areas. Of the cards on the other driver the 5090 alone maps those, if it
    has room beside the ``coming`` bytes of RAM it has still to register. -> ({owner: this card's way to it}, {(reader, owner): why there is none})."""
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    slot = ur.USER_REGION_CHECK_SLOT
    barlink, nvidia = ways or (over_barlink, lambda w, o: over_nvidia(w, o, device))
    mine: Dict[int, Reach] = {}
    bad: Dict[int, str] = {}
    card = getattr(device, "type", "cpu") == "cuda"
    full = no_room(offers, coming) if whole and rank == host_rank else ""
    for w, o in sorted(offers.items()):
        if w == rank:
            continue
        if rank not in members and (whole and rank != host_rank or not o["pins"] and not o["why"]):
            bad[w] = NOT_MAPPED[rank == host_rank]
            continue
        if full and o["pins"]:
            bad[w] = full
            continue
        try:
            r = mine[w] = (nvidia if rank in members else barlink)(w, o)
            st = torch.cuda.Stream(device=device) if card else None
            sh = int(st.cuda_stream) if st is not None else 0
            pat = ur.user_region_check_pattern(rank, w, slot).to(device)
            word = torch.zeros(1, dtype=torch.int32, device=device)
            for i, c in enumerate(o["check"]):
                to = r.ptr(w, i) + int(c) + rank * slot
                cuda.memcpy_async(to, int(pat.data_ptr()), slot, sh)
                cuda.memcpy_async(int(word.data_ptr()), to, 4, sh)             # a read passes no write: behind it the pattern is there
            if st is not None:
                st.synchronize()
        except Exception as exc:  # noqa: BLE001 -- this pair's verdict
            note_poison("formhp_card_direct, the way to a V100", exc)          # (a dead context is more than that: the log says where it was seen first)
            bad[w] = f"{type(exc).__name__}: {exc}"[:300]
        if card:
            pend = ur.pending_cuda_error(cuda, device)                         # consumed: it must not surface in somebody's next allocation
            if pend and w not in bad:
                bad[w] = f"CUDA error pending behind the opening: {pend}"
    wrote = sd._gather(cpu_group, dict(bad))
    seen: Dict[int, str] = {}
    if rank in offers and arenas:
        try:
            for i, a in enumerate(arenas):
                c = int(a.layout.check_off)
                for r in range(world):
                    if r == rank or rank in wrote[r] or r in seen:
                        continue
                    if not torch.equal(a.buf[c + r * slot: c + (r + 1) * slot].cpu(), ur.user_region_check_pattern(r, rank, slot)):
                        seen[r] = f"what rank {r} wrote into layer {i} did not arrive"
                a.buf[c: c + world * slot].zero_()
        except Exception as exc:  # noqa: BLE001
            note_poison("formhp_card_direct, the look at what the others wrote", exc)
            seen = {r: f"the owner could not look: {type(exc).__name__}: {exc}"[:300] for r in range(world) if r != rank}
    looked = sd._gather(cpu_group, seen)
    why = {(r, w): wrote[r].get(w) or looked[w].get(r, "") for w in offers for r in range(world) if r != w}
    why = {k: v for k, v in why.items() if v}
    still = still if still is not None else Still()
    for w, r in mine.items():
        if (rank, w) in why and r.way is not None:                             # (nobody uses it, so nobody would close it before that card's memory goes: karten-1229)
            try:
                left = r.let_go()
            except Exception as exc:  # noqa: BLE001 -- this pair's matter as well
                left = [f"{type(exc).__name__}: {exc}"]
            if left:
                still.mine[w] = r
                logger.warning("%s: the way to rank %d does not stand and is not closed either: %s", MARK, w, "; ".join(left)[:300])
    still.pairs = {(r, w) for r, ws in enumerate(sd._gather(cpu_group, sorted(still.mine))) for w in ws}
    return {w: r for w, r in mine.items() if (rank, w) not in why}, why
