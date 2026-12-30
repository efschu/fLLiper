"""formhp-pf2b-runner-1108 PF2b REGIONS PER EPISODE (replaces the boot regions of formhp_pf2b_boot.boot_open): every TP rank allocates its
region for ONE episode out of a lease of the central VRAM decider (formhp_pf2b_lease), exports it, holds it AS each partner that writes into it,
and frees it at the episode's end. No collective, nothing held between episodes.

ONE REGION PER RANK AND EPISODE = the episode's region plan (formhp_pf2b_regions.plan_regions, exact sizes of THIS plan) laid side by side
(:func:`layout`): req | part | hand | kv | state (+ the dense MANIFEST tail on a non-host card) | aux | credit (CREDIT_BLOCKS x 64) | lease (the
host only: one reply slot per TP rank), each part 64 KiB aligned. A partner maps the WHOLE region once; a kind's view = base + part offset.

THE HOLD (no fd crosses a process): the OWNER allocates (VMM), exports a dma-buf and holds it with the dmabuf holder AS the writer's BDF -- the
holder programs the owner's BAR1 pages for that writer and answers the sg-table; the contiguous BAR1 prefix gives ``bar1_offset``
(formhp_v100_host._hold_inbox_for, se5_pf2b_smoke_1108.part_mb_tp: the V100 -> 5090 path of 06.11.). The WRITER maps the owner's
``resource1_wc`` at that offset and registers it (cudaHostRegister IoMemory -> device pointer; barlink_bar1._bind_region without the attach).
A spec ``{kind: "bar1", bdf, bar1_offset, size}`` is all a writer needs -- 3080, 5090 and V100 alike (R3-2).

PROTOCOL (formhp_pf2b_order, KIND_STAGE over the control channel; host = 5090; driven by formhp_pf2b_exec at pass-boundary events):
  host   lease (all TP cards, one decision) -> open its own region (side thread: alloc, zero, export, hold as every writer) -> LEND record
         [grants per TP rank, card BDFs, the host region's spec as each 3080]
  3080   LEND (deferred answer, own thread): open its region (the granted bytes), map the host's region, write its REPLY (its spec as every
         writer + hold ms) into its slot of the host's lease part, read-back fence -> ack
  host   LEND acked -> (side thread) read the replies, map every 3080 region, build the episode windows, write the dense manifests -> ARM
         [+ every region spec (owner x writer), every part (owner x kind), card BDFs] -> every owner (a V100 too, S5a) maps the other owners' regions from the ARM cells
  3080   ARM: map the other 3080's region from the ARM cells, the episode windows, the stage build -> ack
  END    every rank unmaps its partners and frees its own region; the host gives the leases back (formhp_pf2b_lease) once END went out.
"""

from __future__ import annotations

import dataclasses
import logging
import struct
import time
import zlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-EPREG"
MIB = 1 << 20
PART_ALIGN = 64 * 1024
#: part kinds in layout order; the first six = formhp_pf2b_order.KIND_CODES (the route region codes), then credit and lease
PART_KINDS = ("req", "part", "hand", "kv", "state", "aux", "credit", "lease", "bulk")
CREDIT_CODE = 6
LEASE_CODE = 7
#: S5a (10.11., Ein Code): the V100 weight lane -- ``n_segs(card) x lane_bytes`` on a V100 owner only, while its dense weights stream (the host writes
#: layer rows into it through the same mapping every other part is written through; formhp_pf2b_swapbuild.start_v100_jobs takes its view from it)
BULK_CODE = 8
LEASE_REGION = "formhp-pf2b-lease"
BULK_REGION = "formhp-pf2b-bulk"
#: one reply slot per TP rank in the host's lease part: [magic u32 | episode u32 | size u64 | hold_us u32 | n u32 | crc u32 | rsv u32]
#: + n x (writer u32 | rsv u32 | bar1_offset u64)
LEASE_SLOT = 256
LEASE_MAX_RANKS = 8
REPLY_MAGIC = 0x4C324650          # "PF2L"
_RH = struct.Struct("<IIQIIII")   # 32 B
_RW = struct.Struct("<IIQ")       # 16 B


#: S5a (Ein Code, 10.11.): the V100 is a region owner like a 3080 (default ON; 0 = the TP ranks only: a plan with a V100 stage is refused by name)
V100_OWNER_ENV = "FLLIPER_FORMHP_PF2B_V100_OWNER"


def v100_owner_on() -> bool:
    import os

    return str(os.environ.get(V100_OWNER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: z1b29-1115 (boot Z1B28 eb0e68ab36, D log ..._1116_054412.D.log Z.39442: ``card=rank3 episode=7 LEND refused: Bar1Unavailable: NV_ESC_EXPORT_TO_DMABUF_FD ... status=0x00000056`` on TP3 and TP4): a V100 WORLD MEMBER
#: (a rank of the TP world, ``rank < tp_world``, named in FLLIPER_FOREIGN_RANKS) took the config ``boot_open`` builds for the 3080 / 5090 ranks -- the :class:`CudaDriver` (VMM + dma-buf export), and the 580 module's dma-buf
#: export is a stub (NV_ERR_NOT_SUPPORTED). The card profile of the V100 (sm70) names the other region driver (``region_driver="pin"``: :class:`PinDriver`, cuMemAlloc + the barlink module's BAR1 pin 240/241, no dma-buf), and
#: the V100 SEAT (``formhp_pf2b_stagesvc.install_seat``) has always used it. With this switch ON the member's config gets that driver and the layout pads the member's region to the pin granule (grant = pinned size, as
#: for a V100 owner outside the TP group). 0 = the CudaDriver as before (the LEND of a member then refuses, named).
MEMBER_PIN_ENV = "FLLIPER_FORMHP_PF2B_MEMBER_PIN"


def member_pin_on() -> bool:
    import os

    return str(os.environ.get(MEMBER_PIN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def pin_member_ranks() -> frozenset:
    """The ranks of the TP world that are V100 world members (FLLIPER_FOREIGN_RANKS, the same list on the host and on every member) -- their regions are pinned (:class:`PinDriver`), not VMM; empty with the switch off.
    Never raises."""
    if not member_pin_on():
        return frozenset()
    try:
        from flliper.srt import formhp_vram_ledger as VL

        return frozenset(int(r) for r in VL._foreign_cards())
    except Exception:  # noqa: BLE001 -- no member ranks: the layout as before
        return frozenset()


def _al(n: int, a: int = PART_ALIGN) -> int:
    return -(-int(n) // int(a)) * int(a)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# pure: the layout of one episode
# ---------------------------------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Part:
    kind: str
    offset: int
    size: int


@dataclasses.dataclass(frozen=True)
class EpisodeLayout:
    world: int                                # the rank space (S5a: TP ranks + V100 owners; was ``tp_world``)
    host_rank: int
    manifest_bytes: int
    parts: Tuple[Tuple[Part, ...], ...]       # per rank, in PART_KINDS order (only nonzero parts; a rank that is no owner has none)
    manifest_ranks: Tuple[int, ...] = ()      # the ranks whose state part ends with the dense manifest (the TP ranks other than the host)

    @property
    def tp_world(self) -> int:                # the old name (an alias: the layout spans the world)
        return self.world

    def part(self, rank: int, kind: str) -> Optional[Part]:
        for p in self.parts[int(rank)]:
            if p.kind == kind:
                return p
        return None

    def total(self, rank: int) -> int:
        ps = self.parts[int(rank)]
        return max((p.offset + p.size for p in ps), default=0)

    def specs(self) -> Dict[str, Any]:
        """kind -> RegionSpec (name, sizes per rank) -- the BootWindows-compatible table (``view`` bounds, ``fits``, the manifest tail)."""
        from flliper.srt import formhp_pf2b_boot as BT
        from flliper.srt import formhp_pf2b_regions as RG

        names = dict(RG.REGION, credit=BT.CREDIT_REGION, lease=LEASE_REGION, bulk=BULK_REGION)
        out = {}
        for k in PART_KINDS:
            sizes = tuple(int(getattr(self.part(r, k), "size", 0) or 0) for r in range(self.world))
            if any(sizes):
                out[k] = RG.RegionSpec(names[k], sizes, ())
        return out

    def mib(self, rank: int) -> float:
        return self.total(rank) / float(MIB)


def layout(region_plan: Any, world: Optional[int] = None, *, host_rank: int = 0, manifest_bytes: int = 256 * 1024,
           credit_bytes: Optional[int] = None, bulk_bytes: Optional[Mapping[int, int]] = None) -> EpisodeLayout:
    """The episode's parts per rank (S5a: every OWNER of the plan, the V100 owners too -- ``region_plan.owners``; world = ``region_plan.world`` unless
    given) from its region plan: the plan's sizes, the dense manifest tail on every TP rank other than the host with a state part
    (formhp_pf2b_boot.BootWindows: ``usable`` / ``zero_own`` / ``_manifest_view`` take the state part's last ``manifest_bytes``; a V100 has none: its
    dense weights stream through the ``bulk`` lane), the credit blocks on every owner, the lease slots on the host, the ``bulk`` lane
    (``bulk_bytes`` = {V100 rank: bytes}) LAST, after ``lease``. A rank that is no owner has no part (``total`` = 0, no grant)."""
    from flliper.srt import formhp_pf2b_boot as BT

    hr = int(host_rank)
    W = int(world if world is not None else getattr(region_plan, "world", 0))
    W = max(W, int(getattr(region_plan, "world", 0) or 0))
    owners = set(int(r) for r in (getattr(region_plan, "owners", None) or range(W)))
    bulk = {int(r): int(n) for r, n in (bulk_bytes or {}).items()}
    mb = _al(int(manifest_bytes), 16)
    cb = int(credit_bytes if credit_bytes is not None else BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE)
    tp = int(getattr(region_plan, "tp_world", 0) or 0)
    per: List[Tuple[Part, ...]] = []
    mranks = []
    pins = pin_member_ranks()          # z1b29: a V100 world member's region is pinned too (PinDriver): its total ends on the pin granule
    for r in range(W):
        off = 0
        ps: List[Part] = []
        for k in PART_KINDS:
            if r not in owners:
                break
            if k == "credit":
                n = cb
            elif k == "lease":
                n = LEASE_SLOT * LEASE_MAX_RANKS if r == hr else 0
            elif k == "bulk":
                n = bulk.get(r, 0)
            else:
                spec = region_plan.regions.get(k)
                n = int(spec.sizes[r]) if spec is not None and r < len(spec.sizes) else 0
                if k == "state" and r != hr and n > 0 and (not tp or r < tp):
                    n += mb
                    mranks.append(r)
            if n <= 0:
                continue
            ps.append(Part(k, off, int(n)))
            off = _al(off + int(n))
        if tp > 0 and (r >= tp or r in pins) and ps:
            # GRANT = PINNED SIZE (H3-1110): PinDriver.alloc never rounds above the grant, so a V100 OWNER (r >= tp_world -- it carries
            # the bulk lane last) ends its LAST part on a PIN_ALIGN boundary HERE: lay.total(rank) is then already pin-aligned and ONE number is
            # the grant of the Hauptverteiler, the ARM cells (part_cells / layout_from_parts carry these host numbers), the reply size and the size
            # cuMemAlloc gets -- no silent surplus. TP ranks (r < tp) keep their parts as they are: their CudaDriver (VMM + dma-buf) needs none of it.
            last = ps[-1]
            ps[-1] = Part(last.kind, last.offset, _al(last.offset + last.size, PIN_ALIGN) - last.offset)
        per.append(tuple(ps))
    return EpisodeLayout(W, hr, mb, tuple(per), tuple(mranks))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# pure: the reply a 3080 writes into the host's lease part
# ---------------------------------------------------------------------------------------------------------------------------------------------


def pack_reply(episode: int, size: int, offsets: Mapping[int, int], hold_us: int = 0) -> bytes:
    body = b"".join(_RW.pack(int(w), 0, int(o)) for w, o in sorted(offsets.items()))
    crc = zlib.crc32(body + struct.pack("<IQ", int(episode) & 0xFFFFFFFF, int(size))) & 0xFFFFFFFF
    raw = _RH.pack(REPLY_MAGIC, int(episode) & 0xFFFFFFFF, int(size), int(hold_us) & 0xFFFFFFFF, len(offsets), crc, 0) + body
    if len(raw) > LEASE_SLOT:
        raise ValueError(f"{MARK}: reply of {len(offsets)} writers does not fit a {LEASE_SLOT} B slot")
    return raw + bytes(LEASE_SLOT - len(raw))


class ReplyEmpty(ValueError):
    """formhp-pf2b-replywait-1125 (233): a peer's reply slot holds no reply YET (its magic is not there) -- not a torn or a foreign one."""


def unpack_reply(raw: bytes, episode: int) -> Tuple[int, Dict[int, int], int]:
    """-> (size, {writer: bar1_offset}, hold_us); ValueError by name when the slot is empty (:class:`ReplyEmpty`), of another episode or torn."""
    if len(raw) < _RH.size:
        raise ValueError(f"{MARK}: reply slot short ({len(raw)} B)")
    magic, ep, size, hold_us, n, crc, _r = _RH.unpack_from(raw, 0)
    if magic != REPLY_MAGIC:
        raise ReplyEmpty(f"{MARK}: reply slot empty (magic {magic:#x})")
    if ep != (int(episode) & 0xFFFFFFFF):
        raise ValueError(f"{MARK}: reply of episode {ep}, expected {int(episode)}")
    body = bytes(raw[_RH.size: _RH.size + n * _RW.size])
    if len(body) != n * _RW.size or zlib.crc32(body + struct.pack("<IQ", ep, size)) & 0xFFFFFFFF != crc:
        raise ValueError(f"{MARK}: reply of episode {ep} fails its crc (torn / not landed)")
    offs = {}
    for i in range(n):
        w, _x, o = _RW.unpack_from(body, i * _RW.size)
        offs[int(w)] = int(o)
    return int(size), offs, int(hold_us)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the driver (CUDA + dmabuf holder + BAR1 mapping) -- one seam, a fake in the CPU tests
# ---------------------------------------------------------------------------------------------------------------------------------------------


class CudaDriver:
    """The real side: barlink_bar1._Cuda (VMM, dma-buf export, IoMemory registration), barlink_bar1.Holder, the BAR1 window arithmetic."""

    def __init__(self) -> None:
        from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

        self.bb = bb
        self.cuda = bb._Cuda()

    @staticmethod
    def bdf(device: Any) -> str:
        from flliper.srt.distributed.device_communicators.barlink_matrix import bdf_of_card

        return str(bdf_of_card(device))

    def alloc(self, device: Any, nbytes: int) -> Dict[str, Any]:
        import torch

        from flliper.srt.distributed.device_communicators.barlink_user_region import _CudaArrayView

        ordinal = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
        dptr, handle, size = self.cuda.vmm_alloc(int(ordinal), max(1, int(nbytes)))
        fd, keep, a = -1, [], None
        try:
            # review-pf2b-epreg-1109 B4: zeroed on a PRIVATE stream and synchronized -- cuMemsetD8 runs on the legacy NULL stream, asynchronous
            # to the host and queued behind every blocking stream (a peer's round waits on flags there): a partner's BAR1 write after the
            # LEND ack (the reply in the host's lease slot, the host's manifest in a 3080's state tail) could land BEFORE it and be wiped
            dev = torch.device("cuda", int(ordinal))
            z = torch.as_tensor(_CudaArrayView(dptr, int(size)), device=dev)
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                z.zero_()
            s.synchronize()
            del z
            fd, keep, how = self.cuda.dmabuf_fd(dptr, handle, size, int(ordinal))
            a = {"dptr": int(dptr), "handle": int(handle), "size": int(size), "fd": int(fd), "keep": list(keep), "how": how,
                 "holder": None, "holds": []}
            a["holder"] = self.bb.Holder()
            a["tensor"] = torch.as_tensor(_CudaArrayView(dptr, int(nbytes), keep=a), device=device)
        except Exception:
            # nothing of a half-made region stays: the fds (export + keep) closed, the holder closed, the VMM range freed
            import os

            h = a.get("holder") if a is not None else None
            if h is not None:
                try:
                    h.close()
                except Exception:  # noqa: BLE001
                    pass
            for f in [fd] + list(keep or ()):
                try:
                    if f is not None and int(f) >= 0:
                        os.close(int(f))
                except (OSError, TypeError, ValueError):
                    pass
            self.cuda.vmm_free(dptr, handle, size)
            raise
        return a

    def hold(self, a: Dict[str, Any], own_bdf: str, writer_bdf: str, need: int) -> int:
        """Hold the allocation AS ``writer_bdf`` -> the region's offset in the OWNER's BAR1 (contiguous for ``need`` bytes, page aligned)."""
        h, sg, _total = a["holder"].hold(int(a["fd"]), str(writer_bdf))
        win = self.bb.bar1_window(str(own_bdf))
        start, length, _n = self.bb.bar1_contiguous_prefix(sg, win)
        off = int(start) - int(win.base)
        if length < int(need) or off % 4096:
            a["holder"].release(h)
            raise self.bb.Bar1Unavailable(f"{MARK}: hold as {writer_bdf}: {length} B contiguous of {need} B in {own_bdf}'s BAR1 (offset {off:#x})")
        a["holds"].append(h)
        return off

    def free(self, a: Dict[str, Any]) -> None:
        import os

        for h in a.get("holds", ()):
            try:
                a["holder"].release(h)
            except Exception:  # noqa: BLE001 -- teardown never masks
                pass
        a["holds"] = []
        try:
            a["holder"].close()
        except Exception:  # noqa: BLE001
            pass
        a["tensor"] = None
        for f in [a.get("fd", -1)] + list(a.get("keep", ())):
            try:
                if f is not None and int(f) >= 0:
                    os.close(int(f))
            except OSError:
                pass
        self.cuda.vmm_free(a["dptr"], a["handle"], a["size"])

    def map(self, bdf: str, bar1_offset: int, nbytes: int) -> Any:
        """Map ``nbytes`` of ``bdf``'s BAR1 at ``bar1_offset`` for writing from THIS card -> barlink_bar1.Mapping (``dev_ptr``)."""
        import mmap
        import os

        from flliper.srt.distributed.device_communicators.barlink_iomap import map_io_guarded

        bb = self.bb
        win = bb.bar1_window(str(bdf))
        page = mmap.PAGESIZE
        m_off = (int(bar1_offset) // page) * page
        lead = int(bar1_offset) - m_off
        m_len = int(nbytes) + lead
        fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource1_wc", os.O_RDWR | os.O_SYNC)
        try:
            mapped = map_io_guarded(fd, m_len, m_off)
        finally:
            os.close(fd)
        host = int(mapped.address) + lead
        try:
            self.cuda.register_io(host - lead, m_len)
        except Exception:
            mapped.close()
            raise
        dev = self.cuda.dev_ptr(host - lead)
        return bb.Mapping(bar1_base=win.base, bar1_offset=int(bar1_offset), length=int(nbytes), mmap_obj=mapped, reg_address=host - lead,
                          host_address=host, dev_ptr=dev + lead, holder_handle=0)

    def unmap(self, m: Any) -> None:
        from flliper.srt.distributed.device_communicators.barlink_iomap import release_mapping

        release_mapping(self.cuda, m)

    def vacate(self, m: Any) -> str:
        """karten-1229: :meth:`map` taken back for a while, its addresses stay (``barlink_iomap.vacate``). -> "" or what still stands."""
        from flliper.srt.distributed.device_communicators.barlink_iomap import vacate

        return vacate(self.cuda, m)

    def whole(self, m: Any) -> bool:
        """karten-1229: is it mapped and registered as :meth:`map` left it?"""
        from flliper.srt.distributed.device_communicators.barlink_iomap import whole

        return whole(m)

    def occupy(self, m: Any, bdf: str, bar1_offset: int) -> None:
        """karten-1229: ``bdf``'s BAR1 from ``bar1_offset`` on at the addresses ``m`` had, for this card, too (``barlink_iomap.occupy``). Raises, and they are empty."""
        import os

        from flliper.srt.distributed.device_communicators.barlink_iomap import occupy

        fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource1_wc", os.O_RDWR | os.O_SYNC)
        try:
            occupy(self.cuda, m, fd, int(bar1_offset))
        finally:
            os.close(fd)

    def alias(self, ptr: int, nbytes: int, device: Any) -> Any:
        from flliper.srt.formhp_pf2b_boot import _default_alias

        return _default_alias(int(ptr), int(nbytes), device)

    def write_fenced(self, m: Any, offset: int, data: bytes, device: Any) -> None:
        """``data`` through the mapping at ``offset``, then a 4-byte read-back (a read cannot pass the posted writes ahead of it): the bytes
        landed before the caller acks. Synchronous on a side stream of its own (the caller is the ARM / LEND thread, never a round)."""
        import torch

        s = torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            # review-pf2b-epreg-1109 B4: the staging copies on the private stream too (outside it they ran on the legacy NULL stream: queued
            # behind the peer round's flag waits, unordered with ``s``)
            src = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
            back = torch.zeros(4, dtype=torch.uint8, device=device)
            self.cuda.memcpy_async(int(m.dev_ptr) + int(offset), int(src.data_ptr()), len(data), int(s.cuda_stream))
            self.cuda.memcpy_async(int(back.data_ptr()), int(m.dev_ptr) + int(offset), 4, int(s.cuda_stream))
        s.synchronize()

    def fence(self, m: Any, device: Any) -> Any:
        """formhp-pf2b-end2-1109 A12.12: the READ-BACK FENCE over the mapping ``m`` -- 4 bytes read through it on a stream of its own, an event
        recorded behind the read (blocking). A non-posted read does not pass the posted writes of the same requester on that path: when the
        event fired, every write this process issued through ``m`` before the call has landed (the rule barlink's "read-back fence at the sender"
        stands on, 07.11.). Like :meth:`write_fenced` without the write; never waits (the caller syncs the event)."""
        import torch

        s = fence_stream(device)
        with torch.cuda.stream(s):
            back = torch.zeros(4, dtype=torch.uint8, device=device)
            self.cuda.memcpy_async(int(back.data_ptr()), int(m.dev_ptr), 4, int(s.cuda_stream))
            ev = torch.cuda.Event(blocking=True)
            ev.record(s)
        return FenceEvent(ev, keep=(back, s))

    def read(self, t: Any, offset: int, nbytes: int) -> bytes:
        """``nbytes`` of an own tensor (synchronous on a side stream: the caller is a side thread)."""
        return _read_own(t, offset, nbytes)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the 580-driver region driver (V100): cuMemAlloc + BAR1 pin (ioctl 240) / unpin (241) -- the card profile's ``region_driver`` (S5a step 3)
# ---------------------------------------------------------------------------------------------------------------------------------------------

#: nvidia_v barlink module (Patch B): NV_IOCTL_BASE (200) + 40 = the pin, + 41 = the unpin. MOVED here from
#: formhp_v100_peer.PeerWindow (one implementation; the peer's decode window and the episode regions pin through the same functions)
NV_ESC_NVV_BAR1_PIN = 240
NV_ESC_NVV_BAR1_UNPIN = 241
PIN_ALIGN = 64 << 10
PIN_FMT = "<QQQIIQQIIIi16s"      # nv_ioctl_nvv_bar1_pin_t: va, len, ranges ptr, max ranges, ... handle, bar1, page size, entries, nr runs, status, uuid
UNPIN_FMT = "<QiI"               # nv_ioctl_nvv_bar1_unpin_t: handle u64, status s32, pad u32


class PinError(RuntimeError):
    """A pin / unpin / region step of the 580 driver that failed (named by step)."""


def _nvv_request(nbytes: int, nr: int) -> int:
    return (3 << 30) | (int(nbytes) << 16) | (ord("F") << 8) | int(nr)


def pin_size(nbytes: int) -> int:
    """The size a region is pinned with: ``nbytes`` rounded UP to the 64 KiB pin granule (never counts for offsets: those come from the parts)."""
    return -(-max(1, int(nbytes)) // PIN_ALIGN) * PIN_ALIGN


def pci_bar_start(bdf: str, bar: int) -> Tuple[int, int]:
    with open(f"/sys/bus/pci/devices/{bdf}/resource") as f:
        lines = f.read().split("\n")
    a, b, _ = (int(x, 16) for x in lines[int(bar)].split())
    return a, b - a + 1


def bar1_pin(fd: int, dptr: int, size: int, bdf: str, *, ioctl: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
    """NV_ESC_NVV_BAR1_PIN on ``fd`` (/dev/nvidiactl under the nvv namespace): VRAM [dptr, dptr + size) into the card's BAR1 -> {handle, bar1_offset,
    runs, uuid} (the offset relative to the BAR1 start of ``bdf``). The pin must be ONE contiguous run (the host maps one range); a pin that came back
    in several runs is taken back at once and raises."""
    import ctypes as C

    if ioctl is None:
        import fcntl

        ioctl = fcntl.ioctl
    rng = (C.c_uint64 * 32)()
    sz = struct.calcsize(PIN_FMT)
    a = bytearray(struct.pack(PIN_FMT, int(dptr), int(size), C.addressof(rng), 16, 0, 0, 0, 0, 0, 0, 0, b"\0" * 16))
    try:
        ioctl(int(fd), _nvv_request(sz, NV_ESC_NVV_BAR1_PIN), a, True)
    except OSError as exc:
        raise PinError(f"NV_ESC_NVV_BAR1_PIN ioctl failed: errno {exc.errno} (nvidia_v barlink module?)") from exc
    _va, _ln, _, _, _, handle, bar1, _psz, _ent, nr, st, uuid = struct.unpack(PIN_FMT, a)
    if st != 0:
        raise PinError(f"NV_ESC_NVV_BAR1_PIN status {st}")
    if nr != 1:
        err = bar1_unpin(fd, handle, ioctl=ioctl)    # nothing of a refused pin stays
        raise PinError(f"region pinned in {nr} BAR1 runs; the host maps ONE contiguous range" + (f" ({err})" if err else ""))
    start, _bsz = pci_bar_start(bdf, 1)
    return {"handle": int(handle), "bar1_offset": int(bar1) - int(start), "runs": int(nr), "uuid": bytes(uuid).hex()}


def bar1_unpin(fd: int, handle: int, *, ioctl: Optional[Callable[..., Any]] = None) -> Optional[str]:
    """NV_ESC_NVV_BAR1_UNPIN (ioctl 241, {handle u64, status s32, pad u32}) -> None, or the error text. A module without Patch B's unpin is NAMED, never
    fatal here: the cuMemFree revokes the pin ("revoked by RM") and closing the fd releases it."""
    if ioctl is None:
        import fcntl

        ioctl = fcntl.ioctl
    try:
        a = bytearray(struct.pack(UNPIN_FMT, int(handle), 0, 0))
        ioctl(int(fd), _nvv_request(struct.calcsize(UNPIN_FMT), NV_ESC_NVV_BAR1_UNPIN), a, True)
        st = struct.unpack(UNPIN_FMT, a)[1]
        return f"NV_ESC_NVV_BAR1_UNPIN status {st}" if st != 0 else None
    except OSError as exc:
        return f"NV_ESC_NVV_BAR1_UNPIN errno {exc.errno}"


class _CAI:
    """A device pointer as a __cuda_array_interface__ (memory torch does not own)."""

    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {"shape": (int(n),), "typestr": "|u1", "data": (int(ptr), False), "version": 3, "strides": None}


def _device_tensor(ptr: int, nbytes: int, device: Any) -> Any:
    import torch

    return torch.as_tensor(_CAI(ptr, nbytes), device=device)


def _read_own(t: Any, offset: int, nbytes: int) -> bytes:
    """``nbytes`` of an own tensor (synchronous on a side stream: the caller is a side thread). Shared by both drivers."""
    import torch

    if getattr(t, "is_cuda", False):
        s = torch.cuda.Stream(device=t.device)
        with torch.cuda.stream(s):
            h = t[int(offset): int(offset) + int(nbytes)].to("cpu", non_blocking=False)
        s.synchronize()
        return bytes(h.numpy().tobytes())
    return bytes(t[int(offset): int(offset) + int(nbytes)].numpy().tobytes())


class _PinMapping:
    """A partner's BAR1 slice registered on this card (cuMemHostRegister IOMEMORY over resource1_wc): ``dev_ptr`` = the device pointer of its first byte."""

    def __init__(self, bdf: str, bar1_offset: int, nbytes: int, mm: Any, hp: int, dev_ptr: int, lead: int):
        self.bdf, self.bar1_offset, self.length = bdf, int(bar1_offset), int(nbytes)
        self.mm, self.hp, self.dev_ptr, self.lead = mm, int(hp), int(dev_ptr), int(lead)


class PinDriver:
    """The REGION DRIVER of a card on the 580 driver (V100; the card profile's ``region_driver``): same seam as :class:`CudaDriver`
    (``alloc / hold / free / map / unmap / fence / read / write_fenced / alias`` + ``bdf``), other mechanism. 595 (5090, 3080): VMM + dma-buf export +
    one holder per writer BDF, the BAR1 offset differs per writer. 580 (V100): ``cuMemAlloc`` + the barlink module's BAR1 pin (ioctl 240) -- ONE
    contiguous BAR1 range, the same offset for EVERY writer ``hold`` -- and ``free`` = unpin (241) -> ``cuMemFree``. The own region arrives PIN-aligned:
    ``alloc`` takes the EXACT grant bytes and refuses a misaligned ask by name BEFORE ``cuMemAlloc`` -- grant = pinned size, one number (see :func:`layout`).

    ``quiet(reason)`` = a context manager that grants a QUIET window of the card's round loop (the peer's ``request_quiet``): ``cuMemAlloc`` + the
    zero fill + ``cuMemFree`` synchronise the device and must never run against an armed idle spin (rule 05.11., memory v100 lazy windows). Default:
    no window (CPU tests, a card without a persistent round loop). ``cuda`` / ``ioctl`` / ``open_ctl`` / ``tensor`` are test seams (libcuda handle,
    fcntl.ioctl, the /dev/nvidiactl opener, the device-tensor maker)."""

    def __init__(self, quiet: Optional[Callable[[str], Any]] = None, *, own_bdf: str = "", cuda: Any = None, ioctl: Optional[Callable[..., Any]] = None,
                 open_ctl: Optional[Callable[[], int]] = None, tensor: Optional[Callable[[int, int, Any], Any]] = None) -> None:
        self._quiet_fn, self._own_bdf = quiet, str(own_bdf or "")
        self._cuda, self._ioctl, self._open_ctl, self._tensor = cuda, ioctl, open_ctl, tensor or _device_tensor

    # -- helpers ---------------------------------------------------------------------------------------------------------------------------
    def _quiet(self, reason: str) -> Any:
        import contextlib

        return self._quiet_fn(reason) if self._quiet_fn is not None else contextlib.nullcontext()

    def _cu(self) -> Any:
        if self._cuda is None:
            import ctypes

            self._cuda = ctypes.CDLL("libcuda.so.1")
        return self._cuda

    def _ck(self, rc: int, what: str) -> None:
        if rc:
            text = ""
            try:
                import ctypes as C

                s = C.c_char_p()
                self._cu().cuGetErrorString(rc, C.byref(s))
                text = s.value.decode() if s.value else ""
            except Exception:  # noqa: BLE001
                pass
            raise PinError(f"{what}: CUresult {rc} {text} [{self._ctx_note()}]")

    def _ctx_note(self) -> str:
        """z1b30-1115 (boot Z1B29 TP3/TP4 ``ARM step boot windows: PinError: cuMemHostRegister(bar1 ...): CUresult 201 invalid device context``): the thread and the CUDA context current in it, for every failed driver call.
        Never raises."""
        import threading

        try:
            cu = self._cu()
            f = getattr(cu, "cuCtxGetCurrent", None)
            cur = "?"
            if f is not None:
                import ctypes as C

                c = C.c_void_p()
                rc = f(C.byref(c))
                cur = f"{int(c.value):#x}" if (rc == 0 and c.value) else (f"NULL (rc {rc})" if rc == 0 else f"unreadable (rc {rc})")
            return f"thread={threading.current_thread().name} cuCtxGetCurrent={cur}"
        except Exception as exc:  # noqa: BLE001
            return f"thread={threading.current_thread().name} cuCtxGetCurrent raised {type(exc).__name__}"

    def _ensure_ctx(self, device: Any = None) -> None:
        """z1b30-1115 (boot Z1B29, TP3 and TP4: the LEND thread's ``cuMemAlloc`` ran -- ``alloc`` calls ``torch.cuda.set_device`` -- and the ARM thread's ``cuMemHostRegister`` of the partner's BAR1 failed with CUresult 201
        CUDA_ERROR_INVALID_CONTEXT: a raw driver call needs a context CURRENT in the CALLING thread, and the ARM runs on another thread than the LEND). Every raw driver call of this driver (alloc, map, unmap, free) first makes the
        device's PRIMARY context current in this thread when none is (``cuDevicePrimaryCtxRetain`` once per device, ``cuCtxSetCurrent``) -- the context torch uses, so the later torch work of the thread finds the same one. A
        thread that has a current context keeps it. A fake libcuda without these entry points (the CPU tests): nothing. A failure raises by name (PinError) with the thread and the context state."""
        import ctypes as C

        cu = self._cu()
        get = getattr(cu, "cuCtxGetCurrent", None)
        if get is None:
            return
        cur = C.c_void_p()
        self._ck(get(C.byref(cur)), "cuCtxGetCurrent")
        if cur.value:
            return
        ordinal = self._ordinal(device)
        ctx = self._primary.get(ordinal) if hasattr(self, "_primary") else None
        if ctx is None:
            if not hasattr(self, "_primary"):
                self._primary = {}
            dev = C.c_int()
            self._ck(cu.cuDeviceGet(C.byref(dev), C.c_int(ordinal)), f"cuDeviceGet({ordinal})")
            h = C.c_void_p()
            self._ck(cu.cuDevicePrimaryCtxRetain(C.byref(h), dev), f"cuDevicePrimaryCtxRetain({ordinal})")
            ctx = self._primary[ordinal] = h
        self._ck(cu.cuCtxSetCurrent(ctx), f"cuCtxSetCurrent(primary of {ordinal})")
        if not getattr(self, "_ctx_said", False):
            self._ctx_said = True
            import threading

            logger.info("%s PinDriver: thread %s had no CUDA context -- the primary context of device %d made current (cuDevicePrimaryCtxRetain / cuCtxSetCurrent; named once)", MARK,
                        threading.current_thread().name, ordinal)

    def _ordinal(self, device: Any = None) -> int:
        """The CUDA ordinal this driver works on: the device it was asked about (``alloc`` remembers it), else torch's current one (a member process sees ONE card)."""
        dev = device if device is not None else getattr(self, "_device", None)
        idx = getattr(dev, "index", None)
        if idx is not None:
            return int(idx)
        try:
            import torch

            return int(torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            return 0

    def _ctl(self) -> int:
        if self._open_ctl is not None:
            return int(self._open_ctl())
        import os

        return os.open("/dev/nvidiactl", os.O_RDWR)

    def bdf(self, device: Any) -> str:
        """The PCI address of this card: the one the process was told (``own_bdf``: the peer's own BDF from its join), else torch's device properties
        (domain, bus, device; function 0)."""
        if self._own_bdf:
            return self._own_bdf
        import torch

        p = torch.cuda.get_device_properties(device)
        return f"{int(p.pci_domain_id):04x}:{int(p.pci_bus_id):02x}:{int(p.pci_device_id):02x}.0"

    # -- the own region --------------------------------------------------------------------------------------------------------------------
    def alloc(self, device: Any, nbytes: int) -> Dict[str, Any]:
        """Own region: ``cuMemAlloc`` of EXACTLY the grant's bytes -- no rounding. The grant comes in pin-aligned already (``layout`` pads the V100 owners'
        total to the granule, and the Hauptverteiler books THAT number), so a byte count that is not a multiple of the granule is a miscount: refused by
        name BEFORE ``cuMemAlloc``, never silently rounded up -- the pin never rises above the grant. (``pin_size`` stays for the peer's own decode window,
        formhp_v100_peer.PeerWindow.)"""
        import ctypes as C
        import os

        nbytes = int(nbytes)
        if nbytes % PIN_ALIGN:
            raise PinError(f"{MARK}: region of {nbytes} B is not a multiple of the 64 KiB pin granule ({PIN_ALIGN}): the grant must be asked pin-aligned (layout pads the V100 owners); the pin never rounds above the grant")
        size = nbytes
        own_bdf = self.bdf(device)
        with self._quiet("PF2b region alloc"):
            if device is not None and getattr(device, "type", "cuda") == "cuda":
                import torch

                torch.cuda.set_device(device)
                self._device = device
            self._ensure_ctx(device)
            cu = self._cu()
            buf = C.c_uint64()
            self._ck(cu.cuMemAlloc_v2(C.byref(buf), C.c_size_t(size)), "cuMemAlloc(region)")
            dptr, fd, pin = int(buf.value), -1, None
            try:
                if dptr % PIN_ALIGN:
                    raise PinError(f"region VA {dptr:#x} is not 64 KiB aligned")
                self._ck(cu.cuMemsetD8_v2(buf, 0, C.c_size_t(size)), "memset(region)")
                self._ck(cu.cuCtxSynchronize(), "sync(region)")
                fd = self._ctl()
                pin = bar1_pin(fd, dptr, size, own_bdf, ioctl=self._ioctl)
                tensor = self._tensor(dptr, int(nbytes), device)
            except Exception:
                # nothing of a half-made region stays: unpin (if pinned), cuMemFree, the fd
                if pin is not None:
                    bar1_unpin(fd, pin["handle"], ioctl=self._ioctl)
                try:
                    self._ck(cu.cuMemFree_v2(C.c_uint64(dptr)), "cuMemFree(region)")
                except PinError:
                    pass
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                raise
        return {"dptr": dptr, "size": size, "fd": fd, "pin": pin, "tensor": tensor, "holds": [], "bar1_offset": int(pin["bar1_offset"])}

    def hold(self, a: Dict[str, Any], own_bdf: str, writer_bdf: str, need: int) -> int:
        """The pin is ONE BAR1 range every writer reaches at the same offset: the 'hold' for ``writer_bdf`` is that offset (checked against ``need``)."""
        off = int(a["bar1_offset"])
        if int(need) > int(a["size"]) or off % 4096:
            raise PinError(f"{MARK}: hold as {writer_bdf}: pinned {a['size']} B of {need} B needed in {own_bdf}'s BAR1 (offset {off:#x})")
        a["holds"].append(str(writer_bdf))
        return off

    def unpin(self, a: Dict[str, Any]) -> Optional[str]:
        """UNPIN (241) of the region's pin -> None, or the error text (named, never fatal: the cuMemFree revokes the pin, closing the fd releases it).
        Idempotent. ``free`` runs it first; a caller that must do something between the unpin and the cuMemFree (the peer window's munmap) calls it itself."""
        pin = a.get("pin")
        if pin is None:
            return None
        a["pin"] = None
        return bar1_unpin(int(a["fd"]), pin["handle"], ioctl=self._ioctl)

    def free(self, a: Dict[str, Any]) -> None:
        """The views drop -> UNPIN (241) -> cuMemFree (inside a quiet window) -> the pin's fd. Idempotent; a failed step is raised AFTER every later
        step ran (no half-open region)."""
        import ctypes as C
        import os

        if a.get("freed"):
            return
        a["freed"] = True
        a["tensor"] = None
        errs: List[str] = []
        err = self.unpin(a)
        if err:
            errs.append(err)
        try:
            with self._quiet("PF2b region free"):
                self._ensure_ctx()
                self._ck(self._cu().cuMemFree_v2(C.c_uint64(int(a["dptr"]))), "cuMemFree(region)")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{type(exc).__name__}: {exc}")
        if int(a.get("fd", -1)) >= 0:
            try:
                os.close(int(a["fd"]))
            except OSError as exc:
                errs.append(f"close(fd) errno {exc.errno}")
        if errs:
            raise PinError(f"region free: {'; '.join(errs)}")

    # -- the partners' regions -------------------------------------------------------------------------------------------------------------
    def map(self, bdf: str, bar1_offset: int, nbytes: int) -> Any:
        """Map ``nbytes`` of ``bdf``'s BAR1 at ``bar1_offset`` for writing from THIS card: resource1_wc + cuMemHostRegister(DEVICEMAP | IOMEMORY) + the
        device pointer (the V100 peer's HostRegion path, MOVED here)."""
        import ctypes as C
        import mmap
        import os

        page = mmap.PAGESIZE
        m_off = (int(bar1_offset) // page) * page
        lead = int(bar1_offset) - m_off
        m_len = int(nbytes) + lead
        with self._quiet("PF2b region map"):
            fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource1_wc", os.O_RDWR | os.O_SYNC)
            try:
                mm = mmap.mmap(fd, m_len, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=m_off)
            finally:
                os.close(fd)
            hp = C.addressof(C.c_char.from_buffer(mm))
            cu = self._cu()
            try:
                self._ensure_ctx()
                self._ck(cu.cuMemHostRegister_v2(C.c_void_p(hp), C.c_size_t(m_len), 0x02 | 0x04),
                         f"cuMemHostRegister(bar1 {bdf}+{int(bar1_offset):#x})")
                dp = C.c_uint64()
                self._ck(cu.cuMemHostGetDevicePointer_v2(C.byref(dp), C.c_void_p(hp), 0), "cuMemHostGetDevicePointer(bar1)")
            except Exception:
                try:
                    mm.close()
                except BufferError:
                    pass
                raise
        return _PinMapping(bdf, bar1_offset, nbytes, mm, hp, int(dp.value) + lead, lead)

    def unmap(self, m: Any) -> None:
        """cuMemHostUnregister FIRST (the GPU no longer maps it), then the CPU view goes (munmap); a failed unregister is raised after the munmap."""
        import ctypes as C

        err: Optional[BaseException] = None
        try:
            with self._quiet("PF2b region unmap"):
                self._ensure_ctx()
                self._ck(self._cu().cuMemHostUnregister(C.c_void_p(int(m.hp))), f"cuMemHostUnregister(bar1 {m.bdf})")
        except Exception as exc:  # noqa: BLE001
            err = exc
        mm, m.mm = m.mm, None
        try:
            if mm is not None:
                mm.close()
        except BufferError as exc:    # an exported pointer still lives: the mapping stays until it goes (unregistered anyway)
            err = err or exc
        if err is not None:
            raise err

    def alias(self, ptr: int, nbytes: int, device: Any) -> Any:
        return self._tensor(int(ptr), int(nbytes), device)

    def write_fenced(self, m: Any, offset: int, data: bytes, device: Any) -> None:
        """``data`` through the mapping at ``offset``, then a 4-byte read-back (a read cannot pass the posted writes ahead of it): the bytes landed before
        the caller acks. Synchronous on a private stream (the caller is the ARM / LEND thread, never a round)."""
        import torch

        with self._quiet("PF2b region write"):
            s = torch.cuda.Stream(device=device)
            with torch.cuda.stream(s):
                src = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
                back = torch.zeros(4, dtype=torch.uint8, device=device)
                self.alias(int(m.dev_ptr) + int(offset), len(data), device).copy_(src)
                back.copy_(self.alias(int(m.dev_ptr) + int(offset), 4, device))
            s.synchronize()

    def fence(self, m: Any, device: Any) -> Any:
        """The READ-BACK FENCE over the mapping ``m`` (4 bytes read through it on a private stream, an event recorded behind the read): when the event
        fired, every write this process issued through ``m`` before the call has landed. Never waits (the caller syncs the event)."""
        import torch

        s = fence_stream(device)
        with torch.cuda.stream(s):
            back = torch.zeros(4, dtype=torch.uint8, device=device)
            back.copy_(self.alias(int(m.dev_ptr), 4, device))
            ev = torch.cuda.Event(blocking=True)
            ev.record(s)
        return FenceEvent(ev, keep=(back, s))

    def read(self, t: Any, offset: int, nbytes: int) -> bytes:
        return _read_own(t, offset, nbytes)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the own region of one episode (owner side) and the partner mappings (writer side)
# ---------------------------------------------------------------------------------------------------------------------------------------------


class OwnRegion:
    """This rank's episode region: allocated, zeroed, exported, held as every writer. ``offsets`` = writer rank -> bar1 offset."""

    def __init__(self, driver: Any, device: Any, own_bdf: str, nbytes: int, writers: Mapping[int, str], *, episode: int):
        t0 = time.perf_counter()
        self.driver, self.device, self.bdf, self.episode = driver, device, str(own_bdf), int(episode)
        self.nbytes = int(nbytes)
        self.alloc = driver.alloc(device, self.nbytes)
        self.offsets: Dict[int, int] = {}
        try:
            for w, wbdf in sorted(writers.items()):
                self.offsets[int(w)] = int(driver.hold(self.alloc, self.bdf, str(wbdf), self.nbytes))
        except Exception:
            driver.free(self.alloc)
            self.alloc = None
            raise
        self.hold_ms = (time.perf_counter() - t0) * 1e3
        self.release_ms = 0.0

    @property
    def tensor(self) -> Any:
        return None if self.alloc is None else self.alloc["tensor"]

    @property
    def alloc_bytes(self) -> int:
        return 0 if self.alloc is None else int(self.alloc.get("size", self.nbytes))

    def close(self) -> float:
        if self.alloc is None:
            return 0.0
        t0 = time.perf_counter()
        try:
            self.driver.free(self.alloc)
        finally:
            self.alloc = None
        self.release_ms = (time.perf_counter() - t0) * 1e3
        return self.release_ms


def fence_stream(device: Any) -> Any:
    """formhp-pf2b-fencestream-1124 (149): the stream a read-back fence runs on -- the device's DEDICATED release stream
    (formhp_devorder.release_stream: made by the driver with the device's first chain, never a torch pool stream), not ``torch.cuda.Stream()``.

    ``torch.cuda.Stream()`` hands out a pool of 32 streams round robin; the one a fence got could be a stream that stands parked -- the round
    stream in its armed wait for the host's next request, a stage stream behind a wait. The fence's 4-byte read then ran when THAT wait ended.
    Z1C59 (afd8dd7a03) after an abort inside a pass: "STOP card=3080b ... drain_ms=0.1 fence_ms=9626.4", its close thread in
    cuEventSynchronize <- FenceEvent.synchronize (py-spy --native); Z1C60 (a8b3908118), both cards: "the fence released
    the stage's waits 192 / 194 time(s) until it was through", "fence_ms=9925.3" / "9995.2" -- and the host's put-back stood exactly as long
    ("waited 10001 ms for the STOP of the stage cards [1, 2] ... missing=[1, 2]"): each side waited for the other until the bounds ran out.
    An end at a pass boundary: "fence_ms=0.5-1.3". The rule the fence stands on is the path's (a non-posted read does not pass the posted
    writes of the same requester), not the stream's: the caller drained its streams before."""
    import torch

    try:
        from flliper.srt import formhp_devorder as _DO

        return _DO.release_stream(torch.device(device))
    except Exception:  # noqa: BLE001 -- no dedicated stream on this build: the pool stream, as before
        return torch.cuda.Stream(device=device)


class FenceEvent:
    """The event behind a read-back fence (formhp-pf2b-end2-1109): ``query()`` / ``synchronize()`` of the CUDA event, the read-back buffer and
    stream kept alive until it fired."""

    def __init__(self, ev: Any, keep: Any = None):
        self.ev, self.keep = ev, keep

    def query(self) -> bool:
        return bool(self.ev.query())

    def synchronize(self) -> None:
        self.ev.synchronize()


def fence(driver: Any, m: Any, device: Any) -> Any:
    """formhp-pf2b-end2-1109 A12.12: the read-back fence over one foreign mapping -> an event with ``synchronize()`` / ``query()`` (None = the
    driver has no fence: nothing posted, nothing to wait for -- a CPU test double). Never waits."""
    f = getattr(driver, "fence", None)
    if f is None:
        return None
    return f(m, device)


class _Ptr:
    __slots__ = ("dev_ptr",)

    def __init__(self, p: int):
        self.dev_ptr = int(p)


@dataclasses.dataclass
class _KindRegion:
    tensor: Any
    peers: Dict[int, Any]
    sizes: Tuple[int, ...]


def make_windows(cfg: Any, lay: EpisodeLayout, rank: int, own: Optional[OwnRegion], maps: Mapping[int, Any], driver: Any) -> Any:
    """The episode windows of ``rank`` (a formhp_pf2b_boot.BootWindows: ``own`` / ``view`` / ``window`` / ``credit_view`` / ``write_manifest`` /
    ``manifest`` / ``zero_own`` unchanged) over its own region + its partners' mappings (``maps[r]`` = a Mapping with ``dev_ptr``, or in the
    CPU tests anything with a ``tensor``)."""
    from flliper.srt import formhp_pf2b_boot as BT

    specs = lay.specs()
    regions: Dict[str, Any] = {}
    for k, sp in specs.items():
        mine = lay.part(rank, k)
        t = None
        if mine is not None and own is not None and own.tensor is not None:
            t = own.tensor[mine.offset: mine.offset + mine.size]
        peers: Dict[int, Any] = {}
        for r, m in maps.items():
            p = lay.part(int(r), k)
            if p is None:
                continue
            mt = getattr(m, "tensor", None)
            peers[int(r)] = mt[p.offset: p.offset + p.size] if mt is not None else _Ptr(int(m.dev_ptr) + p.offset)
        regions[k] = _KindRegion(t, peers, tuple(sp.sizes))
    base = getattr(cfg, "capacity", None) or BT.Capacity()
    cap = dataclasses.replace(base, manifest_bytes=int(lay.manifest_bytes))
    bw = BT.BootWindows(rank=int(rank), tp_world=int(lay.world), specs=specs, regions=regions, device=getattr(cfg, "device", None),
                        alias=getattr(driver, "alias", None), ms=getattr(cfg, "ms", None), capacity=cap,
                        manifest_ranks=frozenset(int(r) for r in lay.manifest_ranks))
    return bw


# ---------------------------------------------------------------------------------------------------------------------------------------------
# BDF packing for the int32 cells
# ---------------------------------------------------------------------------------------------------------------------------------------------


def pack_bdf(bdf: str) -> Tuple[int, int]:
    """'0000:41:00.0' -> (domain, bus << 8 | dev << 3 | fn)."""
    s = str(bdf).strip()
    dom, rest = (s.split(":", 1) if s.count(":") == 2 else ("0", s))
    bus, df = rest.split(":")
    dev, fn = df.split(".")
    return int(dom, 16), (int(bus, 16) << 8) | (int(dev, 16) << 3) | int(fn, 16)


def unpack_bdf(domain: int, bdf_word: int) -> str:
    w = int(bdf_word)
    return f"{int(domain):04x}:{(w >> 8) & 0xFF:02x}:{(w >> 3) & 0x1F:02x}.{w & 0x7}"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the static boot config (formhp_pf2b_boot.boot_open installs it; no memory)
# ---------------------------------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class EpisodeConfig:
    """What every episode's regions are planned with on this rank: the all-owner multi-sender geometry (equal offsets on every rank), the
    capacity limits, this rank's identity, every TP rank's BDF (gathered once at boot). (S5a: the V100 providers are gone: a
    V100 window is a part of the V100's own region, viewed like any other.)"""

    rank: int
    tp_world: int
    host_rank: int
    ms: Any
    capacity: Any
    device: Any = None
    bdfs: Dict[int, str] = dataclasses.field(default_factory=dict)
    #: formhp-pf2bswmm-1110: the geometry with EVERY seat an owner and a sender; ``ms`` is the one of the running episode, cut out of it by the ARM's owner cell
    #: (:func:`apply_order_owners`; the host cuts its own from the V100 handshakes). None = no cutting (``ms`` is the only geometry)
    ms_full: Any = None
    driver_factory: Optional[Callable[[], Any]] = None
    _driver: Any = None
    #: formhp_pf2b_exec / formhp_pf2b_stagesvc tell a per-episode config from the boot windows of the emergency switch by this flag
    per_episode: bool = True

    def driver(self) -> Any:
        if self._driver is None:
            self._driver = self.driver_factory() if self.driver_factory is not None else CudaDriver()
        return self._driver


def writers_of(owner: int, tp_world: int, v100_bdfs: Mapping[int, str], bdfs: Mapping[int, str]) -> Dict[int, str]:
    """Every rank that may write into ``owner``'s region this episode: the other TP ranks + the V100 owners of the episode (S5a: a V100 owner's
    own BDF is no writer of its own region)."""
    out = {int(r): str(b) for r, b in bdfs.items() if int(r) != int(owner) and 0 <= int(r) < int(tp_world)}
    out.update({int(r): str(b) for r, b in v100_bdfs.items() if int(r) != int(owner)})
    return out


def world_of_parts(parts: Sequence[Any], tp_world: int = 0) -> int:
    """S5a: the rank space of an ARM -- the TP world, or one past the highest owner that carries a part (a V100 owner), whichever is larger."""
    top = max((int(p.owner) for p in parts or ()), default=-1)
    return max(int(tp_world), top + 1)


def layout_from_parts(parts: Sequence[Any], world: int, *, host_rank: int = 0, manifest_bytes: int = 256 * 1024,
                      tp_world: int = 0) -> EpisodeLayout:
    """The layout a peer takes from the ARM's part cells (formhp_pf2b_order.PartCell: code, owner, offset, size) -- the host's numbers, never
    recomputed. ``world`` = the rank space (raised to the highest owner in the cells: S5a V100 owners); ``tp_world`` = the TP ranks (those, other
    than the host, with a state part carry the dense manifest tail; 0 = every rank, the old reading)."""
    W = world_of_parts(parts, int(world))
    per: List[List[Part]] = [[] for _ in range(W)]
    for p in parts:
        o = int(p.owner)
        if 0 <= o < W and 0 <= int(p.code) < len(PART_KINDS):
            per[o].append(Part(PART_KINDS[int(p.code)], int(p.offset), int(p.size)))
    order = {k: i for i, k in enumerate(PART_KINDS)}
    tpw = int(tp_world) or W
    mranks = tuple(r for r in range(W) if r != int(host_rank) and r < tpw and any(q.kind == "state" for q in per[r]))
    return EpisodeLayout(W, int(host_rank), _al(int(manifest_bytes), 16),
                         tuple(tuple(sorted(ps, key=lambda q: order[q.kind])) for ps in per), mranks)


def part_cells(lay: EpisodeLayout) -> List[Tuple[int, int, int, int]]:
    """(code, owner, offset, size) of every part of every owner (S5a: the V100 owners too) -- the ARM's -13 cells."""
    code = {k: i for i, k in enumerate(PART_KINDS)}
    return [(code[p.kind], r, p.offset, p.size) for r in range(lay.world) for p in lay.parts[r]]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the protocol steps (pure orchestration over a driver; formhp_pf2b_exec and formhp_pf2b_stagesvc sequence them at their events)
# ---------------------------------------------------------------------------------------------------------------------------------------------


def host_open(cfg: EpisodeConfig, lay: EpisodeLayout, writers: Mapping[int, str], *, episode: int) -> OwnRegion:
    """HOST (side thread): its own region of the episode, held as every writer."""
    drv = cfg.driver()
    own_bdf = cfg.bdfs.get(int(cfg.rank)) or drv.bdf(cfg.device)
    return OwnRegion(drv, cfg.device, own_bdf, lay.total(int(cfg.rank)), writers, episode=episode)


def host_map(cfg: EpisodeConfig, lay: EpisodeLayout, own: OwnRegion, *, episode: int,
             ranks: Sequence[int], bdfs: Optional[Mapping[int, str]] = None) -> Tuple[Dict[int, Tuple[int, Dict[int, int], int]], Dict[int, Any], Any]:
    """HOST (side thread, after the LEND was acked): read every peer's reply from the own lease part, map every peer region (as the host),
    build the episode windows -> (replies {rank: (size, {writer: bar1_offset}, hold_us)}, maps {rank: Mapping}, windows). A torn / missing
    reply or a region smaller than its layout raises by name (the maps made so far are undone). ``bdfs`` = the BDFs of the owners the boot gather
    (the TP group) does not know -- the V100 owners' (S5a: the same map for every owner, whatever group it sits in)."""
    drv = cfg.driver()
    lp = lay.part(int(cfg.rank), "lease")
    if lp is None:
        raise ValueError(f"{MARK}: the host layout has no lease part")
    replies: Dict[int, Tuple[int, Dict[int, int], int]] = {}
    maps: Dict[int, Any] = {}
    try:
        for r in ranks:
            raw = drv.read(own.tensor, lp.offset + int(r) * LEASE_SLOT, LEASE_SLOT)
            size, offs, hold_us = unpack_reply(raw, episode)
            if size < lay.total(int(r)):
                raise ValueError(f"{MARK}: rank {r} opened {size} B, its layout needs {lay.total(int(r))} B")
            if size > lay.total(int(r)):
                # the Hauptverteiler decides, the consumer EXECUTES: a rank that
                # opened more than the grant of this episode (the layout's bytes) took VRAM nobody booked -- refused by name, the episode ends, its region is freed
                raise ValueError(f"{MARK}: rank {r} opened {size} B, more than its grant of {lay.total(int(r))} B (the Hauptverteiler grants, the owner "
                                 "executes: it never opens, pins or rounds up beyond the grant)")
            if int(cfg.rank) not in offs:
                raise ValueError(f"{MARK}: rank {r} did not hold its region for the host (writers {sorted(offs)})")
            bdf = (bdfs or {}).get(int(r)) or cfg.bdfs.get(int(r))
            if not bdf:
                raise ValueError(f"{MARK}: no BDF of rank {r} (boot gather / the join's replies)")
            replies[int(r)] = (size, offs, hold_us)
            maps[int(r)] = drv.map(bdf, offs[int(cfg.rank)], size)
        win = make_windows(cfg, lay, int(cfg.rank), own, maps, drv)
    except Exception:
        for m in maps.values():
            try:
                drv.unmap(m)
            except Exception:  # noqa: BLE001
                pass
        raise
    return replies, maps, win


#: formhp-pf2b-v100mapkeep-1126 (261): a pin driver's (V100) mapping of another card's BAR1 slice STAYS between episodes and is taken again when the next
#: episode's region of that card sits at the same BAR1 offset with the same size. Z1D54 (848bdce710) / Z1D56 (d6247c60cd), every episode on both V100:
#: "EPREG card=v100b episode=1 LENT ... open_ms=883.0 (own region 10.5 | host map 865.5 for 276.7 MiB | reply 4.3)", "card=v100a episode=12 LENT ...
#: host map 712.6 for 245.7 MiB" against a 3080's "host map 3.5 for 245.7 MiB" -- resource1_wc + cuMemHostRegister(IOMEMORY) costs the 580 driver ~3 ms
#: per MiB (12 us a page), the host waits for it ("lendwait 716-868"), and the ARM maps the other owners' regions the same way ("boot windows 664-714" on a
#: V100, 20 on a 3080; "armwait 339-393"). A kept mapping is a CPU view of BAR addresses registered on this card: it holds no VRAM and nothing of the
#: owner's region, nobody writes through it between episodes, and it is used again ONLY when the LEND / ARM names the very same slice (else it is unmapped
#: before the new one is made). A card whose slice moved twice in a row is no longer kept (its unmap is back at the END), said once.
V100_MAP_KEEP_ENV = "FLLIPER_FORMHP_PF2B_V100_MAP_KEEP"
V100_MAP_KEEP_MOVES_MAX = 2
_KEPT_MAPS: Dict[str, Any] = {}                     # owner BDF -> the mapping kept from the episode before
_KEPT_MOVES: Dict[str, int] = {}                    # owner BDF -> how often in a row its slice had moved
#: formhp-pf2b-v100mapkeep-rearm-1127 (294): owner BDF -> (BAR1 offset, bytes) of the mapping that was NOT kept at the END before (the card had
#: moved V100_MAP_KEEP_MOVES_MAX times in a row). The same slice at the next END = the card stands still again: its mapping is kept from there on.
_UNKEPT_LAST: Dict[str, Tuple[int, int]] = {}
KEPT_STATS: Dict[str, int] = {"kept": 0, "new": 0, "moved": 0}


def v100_map_keep_on() -> bool:
    import os as _os

    return str(_os.environ.get(V100_MAP_KEEP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def take_kept(drv: Any, bdf: str, bar1_offset: int, nbytes: int) -> Any:
    """-> the mapping of ``bdf``'s BAR1 slice kept from the episode before WHEN it is this very slice (offset and size), else None; a kept mapping of
    another slice of that card (or any while the switch is off) is unmapped here, before the caller maps the new one. Never raises."""
    m = _KEPT_MAPS.pop(str(bdf), None)
    if m is None:
        return None
    if (v100_map_keep_on() and getattr(m, "mm", None) is not None and int(m.bar1_offset) == int(bar1_offset) and int(m.length) == int(nbytes)):
        KEPT_STATS["kept"] += 1
        _KEPT_MOVES[str(bdf)] = 0
        return m
    KEPT_STATS["moved"] += 1
    _KEPT_MOVES[str(bdf)] = int(_KEPT_MOVES.get(str(bdf), 0)) + 1
    logger.info("%s BAR1 map of %s kept from the episode before is not the slice asked now (kept %#x + %d B, asked %#x + %d B; moved %d time(s) in a row%s): "
                "unmapped, mapped anew (formhp-pf2b-v100mapkeep-1126)", MARK, bdf, int(m.bar1_offset), int(m.length), int(bar1_offset), int(nbytes),
                _KEPT_MOVES[str(bdf)], "" if _KEPT_MOVES[str(bdf)] < V100_MAP_KEEP_MOVES_MAX else f" -- this card's mapping is no longer kept ({V100_MAP_KEEP_ENV})")
    try:
        drv.unmap(m)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s unmap of the kept BAR1 map of %s failed: %s: %s", MARK, bdf, type(exc).__name__, str(exc)[:120])
    return None


def keep_mapping(drv: Any, m: Any) -> bool:
    """END: True when the mapping stays for the next episode (a pin driver's own mapping, the switch on, its card's slice not moving) -- the caller
    then does NOT unmap it. An older kept mapping of the same card is unmapped here."""
    if not (isinstance(drv, PinDriver) and isinstance(m, _PinMapping) and getattr(m, "mm", None) is not None and v100_map_keep_on()):
        return False
    if int(_KEPT_MOVES.get(str(m.bdf), 0)) >= V100_MAP_KEEP_MOVES_MAX:
        # (294) Z1D73 (84c3746501): the host's region was 245.7 MiB in an episode planned for one request and 294.6 MiB in one
        # planned with a second request standing ("BAR1 map of 0000:15:00.0 kept from the episode before is not the slice asked now (kept
        # 0x600000 + 257624064 B, asked 0x600000 + 308938752 B; moved 1 time(s) in a row)"); after two such changes in a row the card's mapping
        # was never kept again in that boot -- nothing ever reset the count, a take finds no kept mapping to compare. Every later episode:
        # "EPREG card=v100a episode=12 LENT ... open_ms=825.4 (... host map 822.8 for 245.7 MiB ...)" (Z1D72: 1-6 ms), "PREP phases ms: ...
        # lendwait 764-827 ... armwait 312-496" (17-29 / 0), 125k requests 28.6-28.7 s instead of 26.4-27.5 s. The END that finds the SAME
        # slice as the END before knows the card stands still again: the count starts anew and the mapping is kept.
        sl = (int(m.bar1_offset), int(m.length))
        if getattr(m, "_unkept_seen", False) or _UNKEPT_LAST.get(str(m.bdf)) != sl:      # (the same mapping asked twice is one END, not two)
            _UNKEPT_LAST[str(m.bdf)] = sl
            try:
                m._unkept_seen = True
            except Exception:  # noqa: BLE001 -- a mapping that takes no mark: never re-armed by itself
                _UNKEPT_LAST.pop(str(m.bdf), None)
            return False
        _UNKEPT_LAST.pop(str(m.bdf), None)
        _KEPT_MOVES[str(m.bdf)] = 0
        KEPT_STATS["rearmed"] = int(KEPT_STATS.get("rearmed", 0)) + 1
        logger.info("%s BAR1 map of %s: the slice stood still for an episode (%#x + %d B) -- its mapping is kept again "
                    "(formhp-pf2b-v100mapkeep-rearm-1127)", MARK, m.bdf, sl[0], sl[1])
    old = _KEPT_MAPS.pop(str(m.bdf), None)
    _KEPT_MAPS[str(m.bdf)] = m
    if old is not None and old is not m:
        try:
            drv.unmap(old)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s unmap of an older kept BAR1 map of %s failed: %s: %s", MARK, m.bdf, type(exc).__name__, str(exc)[:120])
    return True


def drop_kept(drv: Any) -> int:
    """Unmap every kept mapping (shutdown, a test's end) -> how many."""
    n = 0
    for bdf in list(_KEPT_MAPS):
        m = _KEPT_MAPS.pop(bdf)
        try:
            drv.unmap(m)
            n += 1
        except Exception:  # noqa: BLE001
            pass
    _KEPT_MOVES.clear()
    _UNKEPT_LAST.clear()
    return n


def peer_open(cfg: EpisodeConfig, lend: Any, *, me: int) -> Tuple[OwnRegion, Dict[int, Any]]:
    """3080 (the LEND's own thread): open the granted region held as every card of the episode, map the host's region, write the reply into
    the host's lease slot (read-back fenced: landed before the ack) -> (own, {host: Mapping})."""
    drv = cfg.driver()
    n = int(lend.grant(int(me)))
    if n <= 0:
        raise ValueError(f"{MARK}: LEND of episode {lend.episode} grants rank {me} nothing")
    host = int(cfg.host_rank)
    writers = {int(c.rank): c.bdf for c in lend.cards if int(c.rank) != int(me)}
    own_bdf = cfg.bdfs.get(int(me)) or lend.bdf(int(me)) or drv.bdf(cfg.device)
    own = OwnRegion(drv, cfg.device, own_bdf, n, writers, episode=int(lend.episode))
    maps: Dict[int, Any] = {}
    try:
        rc = lend.region(host, int(me))
        if rc is None:
            raise ValueError(f"{MARK}: LEND of episode {lend.episode} carries no host region held for rank {me}")
        hb = lend.bdf(host) or cfg.bdfs.get(host)
        _t_map = time.perf_counter()
        _kept = take_kept(drv, hb, int(rc.bar1_offset), int(rc.size)) if isinstance(drv, PinDriver) else None      # (261)
        if _kept is not None:
            maps[host] = _kept
        else:
            maps[host] = drv.map(hb, int(rc.bar1_offset), int(rc.size))
            KEPT_STATS["new"] += int(isinstance(drv, PinDriver))
        # formhp-pf2b-lendclock-1126 (256): where the LEND's time on this card goes (read by the LENT line; an instrument)
        own.map_ms, own.map_mib = (time.perf_counter() - _t_map) * 1e3, int(rc.size) / float(1 << 20)
        own.map_kept = _kept is not None
        _t_rep = time.perf_counter()
        raw = pack_reply(int(lend.episode), n, own.offsets, int(own.hold_ms * 1e3))
        drv.write_fenced(maps[host], int(lend.lease_offset) + int(me) * int(lend.lease_slot), raw, cfg.device)
        own.reply_ms = (time.perf_counter() - _t_rep) * 1e3
    except Exception:
        for m in maps.values():
            try:
                drv.unmap(m)
            except Exception:  # noqa: BLE001
                pass
        own.close()
        raise
    return own, maps


def apply_order_owners(cfg: EpisodeConfig, order: Any) -> None:
    """formhp-pf2bswmm-1110: the episode's geometry on a TP rank = the full one cut to the ARM's owner cell (no cell = every seat, as before). The host
    decides the set alone (it alone reads the V100 handshakes); no rank decides for itself."""
    full = getattr(cfg, "ms_full", None)
    if full is None:
        return
    from flliper.srt import formhp_pf2b_boot as BT

    owners = tuple(getattr(order, "owners", ()) or ())
    cfg.ms = BT.restrict_owners(full, owners) if owners else full


#: formhp-pf2b-v100arm-1125 (225a): the V100 <-> V100 BAR1 mappings the driver refused this boot (me, owner). Z1D24-Z1D27, EVERY episode on both V100:
#: "EPREG rank=3 V100<->V100 BAR1 map of rank 4 REFUSED (PinError: cuMemHostRegister(bar1 ...): CUresult 1 invalid argument ...)" inside the ~2 s the V100
#: seats need from the ARM to ARMED (a 3080: 0.08 s) -- the 580 driver's answer is the same every time.
_V100_MAP_REFUSED: set = set()
V100_MAP_RETRY_ENV = "FLLIPER_FORMHP_PF2B_V100_MAP_RETRY"


def _v100_map_retry() -> bool:
    import os as _os

    return str(_os.environ.get(V100_MAP_RETRY_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def peer_windows(cfg: EpisodeConfig, order: Any, *, me: int, own: OwnRegion, maps: Dict[int, Any]) -> Any:
    """3080 / V100 (ARM thread): map every other owner's region named in the ARM (as this rank) -- EVERY owner with parts, a V100 owner too (S5a;
    it was ``range(cfg.tp_world)``) -- the layout from the ARM's part cells -> the episode windows. ``maps`` grows by the new mappings (the END
    unmaps them)."""
    apply_order_owners(cfg, order)
    drv = cfg.driver()
    lay = layout_from_parts(order.parts, int(cfg.tp_world), host_rank=int(cfg.host_rank),
                            manifest_bytes=int(getattr(cfg.capacity, "manifest_bytes", 256 * 1024)), tp_world=int(cfg.tp_world))
    if lay.total(int(me)) > int(own.nbytes):
        raise ValueError(f"{MARK}: the ARM's layout of rank {me} needs {lay.total(int(me))} B, the LEND opened {own.nbytes} B")
    _pin, _t_w, _k_w, _n_w = isinstance(drv, PinDriver), time.perf_counter(), [], []
    for o in range(int(lay.world)):
        if o == int(me) or o in maps or not lay.parts[o]:
            continue
        rc = order.region(o, int(me))
        bdf = order.bdf(o) or cfg.bdfs.get(o)
        if rc is None or not bdf:
            raise ValueError(f"{MARK}: the ARM carries no region of rank {o} held for rank {me}")
        pins = pin_member_ranks()
        if int(me) in pins and o in pins and (int(me), int(o)) in _V100_MAP_REFUSED and not _v100_map_retry():
            continue        # (225a) refused once this boot: the driver's answer does not change with the episode
        if int(me) in pins and o in pins:
            # z1b29: V100 <-> V100: the binary RM of the 580 driver refuses a BAR1 mapping of another V100 (kernel-v-barlink os-mlock.c:60). An owner-only member writes into its SENDERS' regions (3080 / 5090), never into the
            # other member's: try it, and when it is refused say so (named, once per episode) and go on without that window -- a later step that really needs it refuses by name.
            _t225 = time.perf_counter()
            try:
                maps[o] = drv.map(bdf, int(rc.bar1_offset), int(rc.size))
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s rank=%d V100<->V100 BAR1 map of rank %d REFUSED after %.0f ms (%s: %s) -- no window to that member (an owner-only member writes into its senders' regions "
                               "only); not tried again this boot (%s=1 = every episode, as before; formhp-pf2b-v100arm-1125)", MARK, int(me), o, (time.perf_counter() - _t225) * 1e3,
                               type(exc).__name__, str(exc)[:200], V100_MAP_RETRY_ENV)
                _V100_MAP_REFUSED.add((int(me), int(o)))
            continue
        _kept = take_kept(drv, bdf, int(rc.bar1_offset), int(rc.size)) if _pin else None      # (261)
        if _kept is not None:
            maps[o] = _kept
            _k_w.append(o)
            continue
        maps[o] = drv.map(bdf, int(rc.bar1_offset), int(rc.size))
        _n_w.append(o)
        KEPT_STATS["new"] += int(_pin)
    if _pin and (_k_w or _n_w):
        logger.info("%s rank=%d ARM: the other owners' regions mapped in %.1f ms -- kept from the episode before: rank(s) %s | mapped anew: rank(s) %s "
                    "(this boot: %d kept, %d new, %d moved; %s)", MARK, int(me), (time.perf_counter() - _t_w) * 1e3, ",".join(map(str, _k_w)) or "-",
                    ",".join(map(str, _n_w)) or "-", KEPT_STATS["kept"], KEPT_STATS["new"], KEPT_STATS["moved"], V100_MAP_KEEP_ENV)
    return make_windows(cfg, lay, int(me), own, maps, drv)


def unmap_all(driver: Any, maps: Mapping[int, Any]) -> List[str]:
    """formhp-pf2b-end2-1109 A12.12 phase 1: unmap every partner mapping (no mapping of a foreign region stays) -> the errors. Never raises."""
    errs: List[str] = []
    for r, m in sorted(maps.items()):
        try:
            if keep_mapping(driver, m):       # (261) a V100's mapping stays for the next episode (no VRAM, nothing of the owner's region)
                continue
            driver.unmap(m)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"unmap {r}: {type(exc).__name__}: {str(exc)[:80]}")
    return errs


def free_own(own: Optional[OwnRegion]) -> Tuple[float, List[str]]:
    """formhp-pf2b-end2-1109 A12.12 phase 2: free the own region -> (ms, errors). Never raises."""
    t0 = time.perf_counter()
    errs: List[str] = []
    if own is not None:
        try:
            own.close()
        except Exception as exc:  # noqa: BLE001
            errs.append(f"free: {type(exc).__name__}: {str(exc)[:80]}")
    return (time.perf_counter() - t0) * 1e3, errs


def close_episode(driver: Any, own: Optional[OwnRegion], maps: Mapping[int, Any]) -> Tuple[float, List[str]]:
    """Unmap every partner (first: no mapping of a freed region stays), then free the own region -> (ms, errors). Never raises. (The A11 path;
    the two-phase END runs :func:`unmap_all` at STOP and :func:`free_own` at the quorum.)"""
    t0 = time.perf_counter()
    errs = unmap_all(driver, maps)
    _ms, ferrs = free_own(own)
    return (time.perf_counter() - t0) * 1e3, errs + ferrs


__all__ = ["EpisodeLayout", "Part", "layout", "layout_from_parts", "world_of_parts", "BULK_CODE", "BULK_REGION", "part_cells", "pack_reply", "unpack_reply", "CudaDriver", "PinDriver", "PinError", "bar1_pin", "bar1_unpin", "pin_size", "OwnRegion",
           "make_windows", "apply_order_owners", "pack_bdf", "unpack_bdf", "EpisodeConfig", "writers_of", "host_open", "host_map", "peer_open", "peer_windows",
           "close_episode", "unmap_all", "free_own", "take_kept", "keep_mapping", "drop_kept", "v100_map_keep_on", "V100_MAP_KEEP_ENV", "KEPT_STATS", "fence", "FenceEvent", "PART_KINDS", "CREDIT_CODE", "LEASE_CODE", "LEASE_SLOT", "MARK"]
