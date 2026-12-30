# SPDX-License-Identifier: Apache-2.0
"""A foreign card's BAR1 slice, mapped into its OWN 2 MiB-aligned, guarded host VA before ``cudaHostRegister(IoMemory)``.

formhp-va208-1026 (formb64/65/67/68: both 3080s died with 208 'resource already mapped' in the first ``torch.zeros`` of
the eager runners, ONLY in the boots where the 3080s map the 5090's BAR1 -- the push path; the pull boots, where only the
5090 maps foreign BAR1, never did). The checkpoints right in front of that allocation found no pending runtime error in
any loaded libcudart, so torch's own allocation / launch got the 208 from the driver: a FRESH device-VA mapping met a
range the card's page tables already map. The one mapping the 3080s hold only in the push boots is the IoMemory
registration of the 5090 BAR1 slice (UVA: device VA == host VA), and it sat wherever the kernel's top-down ``mmap`` put
it: formb68 TP1 ``[0x7a051fffb000, 0x7a052fbfb000)``, 4 KiB-aligned only, so the 2 MiB blocks at its head
``[0x7a051fe00000, ..)`` and tail ``[.., 0x7a052fc00000)`` were shared with free host VA -- VA the kernel and the driver
may hand to later mappings (the next big top-down mmap, e.g. the 26 GiB cold file registered right after, goes just
below). Which driver call exactly returned the 208 is not visible from the CPU side (closed user-mode driver). The shadow claim of
formb67 (``barlink_user_region.shadow_reserve``) could not close it: the driver refused the 2 MiB-rounded hint ("gave
0x7a0b70000000 for 0x7a051fe00000"), so nothing was ever held.

Here the slice gets 2 MiB blocks nobody else can enter: a private ``PROT_NONE`` reservation (one guard block each side,
plus alignment slack), the slice mapped ``MAP_FIXED`` at its first 2 MiB boundary. The rest of the reservation stays
``PROT_NONE`` and OURS until ``close`` -- neither the kernel (another ``mmap``) nor the CUDA driver (its UVA reservations)
can place anything in a 2 MiB block the IoMemory mapping touches, whatever page size the GPU maps it with.

Teardown order (``release``): ``cudaHostUnregister`` FIRST, checked; the host mapping is closed ONLY if it succeeded. A
failed unregister keeps the mapping (named, cleared) -- a GPU mapping left over FREED host VA is exactly the stale-range
class (the 712 of ``formhp_transport.register_host_range``; the 208 when the driver reuses the VA).
"""
from __future__ import annotations

import ctypes
import fcntl
import logging
import mmap
import os
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

#: alignment of the slice's start and of its reservation (the GPU's largest page below 512 MiB / a PDE span)
IO_VA_ALIGN = 2 << 20
#: guard blocks of PROT_NONE before and after the slice (each IO_VA_ALIGN-sized)
IO_VA_GUARD = 2 << 20

_PROT_NONE = 0
_MAP_FIXED = getattr(mmap, "MAP_FIXED", 0x10)
_MAP_NORESERVE = getattr(mmap, "MAP_NORESERVE", 0x4000)
_MAP_FAILED = ctypes.c_void_p(-1).value

_LIBC: Optional[Any] = None


def _libc() -> Any:
    global _LIBC
    if _LIBC is None:
        lib = ctypes.CDLL(None, use_errno=True)
        lib.mmap.restype = ctypes.c_void_p
        lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
        lib.munmap.restype = ctypes.c_int
        lib.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _LIBC = lib
    return _LIBC


def _up(x: int, a: int) -> int:
    return -(-int(x) // int(a)) * int(a)


class GuardedIoMap:
    """The slice ``[address, address + length)`` inside the private reservation ``[base, base + span)``. Stands in for the
    ``mmap.mmap`` object a ``barlink_bar1.Mapping`` holds (``mmap_obj``): only ``close`` and the address are used."""

    __slots__ = ("base", "span", "address", "length", "closed", "there")

    def __init__(self, base: int, span: int, address: int, length: int):
        self.base, self.span, self.address, self.length = int(base), int(span), int(address), int(length)
        self.closed = False
        self.there = True                  # karten-1229: a slice lies at the address (:meth:`vacate`)

    def __len__(self) -> int:
        return self.length

    def close(self) -> None:
        """Unmap the WHOLE reservation (slice + guards). Idempotent. Call it only after the registration is gone."""
        if self.closed:
            return
        self.closed = True
        if _libc().munmap(ctypes.c_void_p(self.base), ctypes.c_size_t(self.span)) != 0:
            e = ctypes.get_errno()
            logger.warning("barlink-BAR1 IOMAP munmap([%#x, +%d)) failed: %s", self.base, self.span, os.strerror(e))

    def _put(self, fd: int, prot: int, flags: int, offset: int) -> None:
        pages = _up(self.length, mmap.PAGESIZE)
        got = _libc().mmap(ctypes.c_void_p(self.address), pages, prot, flags | _MAP_FIXED, int(fd), int(offset))
        if got is None or got == _MAP_FAILED or int(got) != self.address:
            e = ctypes.get_errno()
            raise OSError(e, f"mmap(MAP_FIXED at {self.address:#x}, {pages} bytes, offset {int(offset):#x}) failed: {os.strerror(e)}")

    def vacate(self) -> None:
        """karten-1229: the slice goes, its addresses stay in the reservation, empty, for :meth:`occupy`. Only after the registration is gone. Raises ``OSError``."""
        self._put(-1, _PROT_NONE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _MAP_NORESERVE, 0)
        self.there = False

    def occupy(self, fd: int, offset: int) -> None:
        """karten-1229: ``fd`` from ``offset`` on at the slice's addresses, as many bytes as before. Raises ``OSError``."""
        self.there = True                  # (also where it fails: what lies there then is not known)
        self._put(fd, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, offset)

    def describe(self) -> str:
        return (f"iomap=[{self.address:#x},{self.address + self.length:#x}) in "
                f"reservation=[{self.base:#x},{self.base + self.span:#x}) align={IO_VA_ALIGN >> 20}MiB "
                f"guard={IO_VA_GUARD >> 20}MiB")


def map_io_guarded(fd: int, length: int, offset: int, *, align: int = IO_VA_ALIGN, guard: int = IO_VA_GUARD) -> GuardedIoMap:
    """``mmap(fd, length, MAP_SHARED, RW, offset)`` -- the same mapping ``mmap.mmap`` made -- but at an ``align``-aligned
    address inside a private ``PROT_NONE`` reservation with ``guard`` bytes before and after the ``align``-rounded slice.
    ``offset`` must be page aligned (as for ``mmap``). Raises ``OSError`` (the caller's ``except (OSError, ValueError)``)."""
    page = mmap.PAGESIZE
    if int(offset) % page:
        raise ValueError(f"offset {int(offset):#x} is not page aligned")
    if int(length) <= 0:
        raise ValueError(f"length {int(length)} <= 0")
    lib = _libc()
    pages = _up(length, page)
    span = int(guard) + _up(pages, align) + int(guard) + int(align)   # + align: slack to put the slice on a boundary
    base = lib.mmap(None, span, _PROT_NONE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _MAP_NORESERVE, -1, 0)
    if base is None or base == _MAP_FAILED:
        e = ctypes.get_errno()
        raise OSError(e, f"VA reservation of {span} bytes for the BAR1 slice failed: {os.strerror(e)}")
    addr = _up(int(base) + int(guard), align)
    got = lib.mmap(ctypes.c_void_p(addr), pages, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | _MAP_FIXED,
                   int(fd), int(offset))
    if got is None or got == _MAP_FAILED or int(got) != addr:
        e = ctypes.get_errno()
        lib.munmap(ctypes.c_void_p(base), ctypes.c_size_t(span))
        raise OSError(e, f"mmap(MAP_FIXED at {addr:#x}, {pages} bytes, offset {int(offset):#x}) failed: {os.strerror(e)}")
    return GuardedIoMap(int(base), span, addr, int(length))


class Turns:
    """Another card's memory is registered by one process at a time, among those whose driver looks for that card anew at every page (:data:`SLOW_PAGE_S`). The V100s' does (tools/v100_driver/barlink.patch), in the
    kernel's list of all PCI devices, and two of them there keep each other from it: 3.1 us a page for one alone, 5.9 for two together. At the start of DeepSeek-V4.1 both registered both 3080s at once, 36 GiB each: 110 s.

    Who is slow says the clock, no name. The lock is the kernel's (``flock``): it goes with a process that dies, and whoever has waited :data:`TURN_S` for it once waits no more. ``FLLIPER_BARLINK_TURNS=0``: all at once, as before."""

    #: s a page of 4 KiB above which a process waits for its turn (driver 595: 0.09 us); so many bytes at once say how long a page takes, fewer are mostly the call itself; s somebody waits at the most
    SLOW_PAGE_S, TELLS, TURN_S = 1e-6, 64 << 20, 60.0

    def __init__(self, path: str = "/dev/shm/flliper-barlink-register.turn"):
        self.path = path
        self.page_s: Optional[float] = None          # as the last large piece took, None = none yet: whoever does not know waits for his turn, too
        self.waited = 0.0                            # s this process has waited for the others in all
        self.hung = False                            # somebody has had his turn for so long that he hangs: nobody is waited for from then on (a start registers 80 pieces, one after the other)

    def _take(self) -> int:
        """-> the file this process has the lock of, -1 = it goes on without."""
        t0, fd, why = time.monotonic(), -1, ""
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o666)
            while not why:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fd
                except BlockingIOError:
                    if time.monotonic() - t0 > self.TURN_S:
                        self.hung, why = True, f"somebody else has had his turn for {self.TURN_S:.0f} s, and this process waits for nobody any more"
                    time.sleep(0.002)
        except OSError as e:
            why = f"{type(e).__name__}: {e}"
        finally:
            self.waited += time.monotonic() - t0
        if fd >= 0:
            os.close(fd)
        logger.warning("barlink-BAR1 IOMAP: another card's memory is registered out of turn, %s: %s", self.path, why)
        return -1

    @contextmanager
    def one(self, nbytes: int) -> Iterator[None]:
        """Around one registration of ``nbytes``."""
        tells, fd = int(nbytes) >= self.TELLS, -1
        if tells and not self.hung and (self.page_s is None or self.page_s > self.SLOW_PAGE_S) and str(os.environ.get("FLLIPER_BARLINK_TURNS", "1")).strip().lower() not in ("0", "false", "off", "no"):
            fd = self._take()
        t0 = time.monotonic()
        try:
            yield
            if tells:
                self.page_s = (time.monotonic() - t0) * mmap.PAGESIZE / int(nbytes)
        finally:
            if fd >= 0:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)          # (a child forked meanwhile has the file, too: closing it here would leave the lock with him)
                finally:
                    os.close(fd)


#: this process's
TURNS = Turns()


def unregister_io(rt: Any, address: int) -> bool:
    """``cudaHostUnregister(address)`` through ``rt``, CHECKED: a failure is named and its last-error cleared
    (``cuda_tolerated``). -> True only when the registration is gone."""
    from flliper.srt.utils import cuda_tolerated

    try:
        rc = rt.cudaHostUnregister(ctypes.c_void_p(int(address)))
    except Exception as e:  # noqa: BLE001 -- no runtime (torn down): the registration state is unknown
        logger.warning("%s cudaHostUnregister(%#x) raised %s: %s; the host mapping is KEPT", cuda_tolerated.MARK,
                       int(address), type(e).__name__, e)
        return False
    if cuda_tolerated.code_of(rc):
        cuda_tolerated.tolerate(f"cudaHostUnregister({int(address):#x})", rc, rts=[rt] + cuda_tolerated.loaded_runtimes(),
                                consequence="the host mapping is KEPT (a GPU mapping over freed host VA is the 712/208 class)")
        return False
    return True


def release_mapping(cuda: Any, m: Any) -> bool:
    """Teardown of one ``barlink_bar1.Mapping``: unregister at ``reg_address`` (checked), THEN close the host mapping --
    never the other way round, never after a failed unregister. -> True when both happened."""
    ok = True
    if cuda is not None:
        ok = cuda.unregister(m.reg_address) is not False
    if not ok:
        logger.warning("barlink-BAR1 IOMAP: registration at %#x still present -> mapping %s kept until exit",
                       int(m.reg_address), getattr(getattr(m, "mmap_obj", None), "describe", lambda: "")())
        return False
    try:
        m.mmap_obj.close()          # type: ignore[attr-defined]
    except Exception as e:  # noqa: BLE001 -- a still-exported buffer: named, the mapping lives on
        logger.warning("barlink-BAR1 IOMAP: closing the host mapping at %#x failed: %s: %s", int(m.reg_address),
                       type(e).__name__, e)
        return False
    return True


def stands(m: Any) -> bool:
    """karten-1229: is any of it still here, the registration or the slice?"""
    return bool(m.registered or m.mmap_obj.there)


def whole(m: Any) -> bool:
    """karten-1229: .. or all of it, as if nobody had asked it to go?"""
    return bool(m.registered and m.mmap_obj.there)


def vacate(cuda: Any, m: Any) -> str:
    """karten-1229: one ``barlink_bar1.Mapping`` is taken down while the process goes on, and its addresses stay empty and ours, so that :func:`occupy` can put a slice there again: unregistered first, checked, then
    unmapped. -> "", or what still stands (:func:`stands`): a registration the driver has not let go of keeps its mapping. Asked again it goes on where it stopped."""
    if m.registered:
        if cuda.unregister(m.reg_address) is False:
            return f"the driver keeps the registration at {int(m.reg_address):#x}"
        m.registered = False
    try:
        m.mmap_obj.vacate()
    except OSError as e:
        return f"no registration any more, but the slice at {int(m.reg_address):#x} is still mapped: {e}"
    return ""


def occupy(cuda: Any, m: Any, fd: int, bar1_offset: int) -> None:
    """karten-1229, behind :func:`vacate`: the slice that begins at ``bar1_offset`` at the addresses ``m`` had. The card has to see it under the address it saw the one before (the address of a registration on the card is
    its address in the process), or whoever has kept that address reads somewhere else: then it raises, as with every other failure, and nothing is left there -- or the text says what, and :func:`stands` does."""
    lead = int(m.host_address) - int(m.reg_address)
    if (int(bar1_offset) - lead) % mmap.PAGESIZE:
        raise ValueError(f"the slice at {int(bar1_offset):#x} does not begin {lead} bytes behind a page, as the one before did")
    try:
        m.mmap_obj.occupy(fd, int(bar1_offset) - lead)
        cuda.register_io(m.reg_address, len(m.mmap_obj))
        m.registered = True
        at = int(cuda.dev_ptr(m.reg_address)) + lead
        if at != int(m.dev_ptr):
            raise RuntimeError(f"the card sees the slice at {at:#x} now and saw it at {int(m.dev_ptr):#x} before")
    except Exception as exc:
        why = vacate(cuda, m)
        if why:
            raise RuntimeError(f"{type(exc).__name__}: {exc}; and {why}") from exc
        raise
    m.bar1_offset = int(bar1_offset)
