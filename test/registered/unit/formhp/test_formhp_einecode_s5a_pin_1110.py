# SPDX-License-Identifier: Apache-2.0
"""einecode-s5a-1110 step 3: the 580-driver region driver (formhp_pf2b_epreg.PinDriver), CPU with a fake libcuda + a fake nvidia_v ioctl.

Pinned: the ioctl numbers and struct formats of the barlink module (pin 240, unpin 241 {handle u64, status s32, pad u32}); alloc = cuMemAlloc ->
zero -> sync -> pin, hold = ONE offset for every writer, free = unpin -> cuMemFree -> fd (in that order, inside quiet windows); a pin in several
BAR1 runs is taken back at once; a failed unpin is named AFTER cuMemFree and the fd ran; OwnRegion over the driver gives every writer the same offset
and the reply round-trips. Mutants: a free without unpin and a refused pin that stays pinned are red.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import ctypes as C
import errno
import struct
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_epreg as EPR

BAR1_START = 0x4000000000
PIN_AT = BAR1_START + 0x2000000


class Fake:
    """libcuda + /dev/nvidiactl + the quiet-window factory in one recorder."""

    def __init__(self, runs=1, unpin_status=0, unpin_errno=0):
        self.log = []
        self.runs, self.unpin_status, self.unpin_errno = runs, unpin_status, unpin_errno
        self.live = set()
        self.reasons = []
        self.next_handle = 0x77
        self.cuda = types.SimpleNamespace(
            cuMemAlloc_v2=self.alloc, cuMemsetD8_v2=self.memset, cuCtxSynchronize=self.sync, cuMemFree_v2=self.free,
            cuGetErrorString=lambda *a: 0)

    # libcuda
    def alloc(self, ref, size):
        ref._obj.value = 0x7F0000000000
        self.log.append(("cuMemAlloc", int(size.value)))
        return 0

    def memset(self, buf, v, size):
        self.log.append(("memset", int(v), int(size.value)))
        return 0

    def sync(self):
        self.log.append(("sync",))
        return 0

    def free(self, ptr):
        self.log.append(("cuMemFree", int(ptr.value)))
        return 0

    # nvidia_v
    def open_ctl(self):
        self.log.append(("open_ctl",))
        return 99

    def ioctl(self, fd, req, arg, mutate):
        nr, typ, size = req & 0xFF, (req >> 8) & 0xFF, (req >> 16) & 0x3FFF
        assert typ == ord("F") and (req >> 30) == 3 and mutate is True
        if nr == 240:
            assert size == struct.calcsize(EPR.PIN_FMT) == len(arg)
            va, ln, rng, mx, *_ = struct.unpack(EPR.PIN_FMT, bytes(arg))
            h = self.next_handle
            self.live.add(h)
            self.log.append(("pin", fd, va, ln))
            struct.pack_into(EPR.PIN_FMT, arg, 0, va, ln, rng, mx, 0, h, PIN_AT, 4096, 1, self.runs, 0, b"\x11" * 16)
        elif nr == 241:
            assert size == struct.calcsize("<QiI") == 16 and len(arg) == 16
            h, _st, _pad = struct.unpack("<QiI", bytes(arg))
            self.log.append(("unpin", fd, h))
            if self.unpin_errno:
                raise OSError(self.unpin_errno, "x")
            self.live.discard(h)
            struct.pack_into("<QiI", arg, 0, h, self.unpin_status, 0)
        else:
            raise AssertionError(nr)

    def quiet(self, reason):
        self.reasons.append(reason)
        self.log.append(("quiet-enter", reason))

        @contextlib.contextmanager
        def cm():
            yield
            self.log.append(("quiet-exit", reason))
        return cm()

    def driver(self, cls=EPR.PinDriver):
        d = cls(self.quiet, cuda=self.cuda, ioctl=self.ioctl, open_ctl=self.open_ctl,
                tensor=lambda p, n, dev: torch.zeros(n, dtype=torch.uint8))
        d.bdf = staticmethod(lambda device: "0000:0a:00.0")
        return d


@pytest.fixture(autouse=True)
def _bar(monkeypatch):
    monkeypatch.setattr(EPR, "pci_bar_start", lambda bdf, bar: (BAR1_START, 32 << 30))
    import os

    monkeypatch.setattr(os, "close", lambda fd: Fake_closed.append(fd))
    Fake_closed.clear()


Fake_closed = []


def _ops(f):
    return [x[0] for x in f.log]


def test_numbers_and_formats():
    assert (EPR.NV_ESC_NVV_BAR1_PIN, EPR.NV_ESC_NVV_BAR1_UNPIN, EPR.PIN_ALIGN) == (240, 241, 64 << 10)
    assert EPR.UNPIN_FMT == "<QiI" and struct.calcsize(EPR.UNPIN_FMT) == 16
    assert EPR.pin_size(1) == 64 << 10 and EPR.pin_size(65536) == 65536 and EPR.pin_size(65537) == 131072


def test_alloc_hold_free_order_quiet_and_one_offset_for_every_writer():
    f = Fake()
    d = f.driver()
    a = d.alloc(None, 327680)         # pin-aligned grant (4 x the granule): alloc takes the EXACT bytes now, a misaligned ask is refused by name
    assert a["size"] == 327680 and a["bar1_offset"] == PIN_AT - BAR1_START
    assert _ops(f) == ["quiet-enter", "cuMemAlloc", "memset", "sync", "open_ctl", "pin", "quiet-exit"]
    assert f.log[1] == ("cuMemAlloc", 327680) and f.log[2] == ("memset", 0, 327680)
    o1 = d.hold(a, "0000:0a:00.0", "0000:01:00.0", 300000)
    o2 = d.hold(a, "0000:0a:00.0", "0000:41:00.0", 300000)
    assert o1 == o2 == PIN_AT - BAR1_START and a["holds"] == ["0000:01:00.0", "0000:41:00.0"]
    assert a["tensor"].numel() == 327680                      # the tensor spans the whole granted region
    f.log.clear()
    d.free(a)
    assert _ops(f) == ["unpin", "quiet-enter", "cuMemFree", "quiet-exit"] and f.log[0] == ("unpin", 99, 0x77)
    assert Fake_closed == [99] and not f.live and a["tensor"] is None
    f.log.clear()
    d.free(a)                       # idempotent
    assert f.log == []
    assert f.reasons == ["PF2b region alloc", "PF2b region free"]


def test_the_drivers_own_bdf_is_the_one_the_process_was_told():
    assert EPR.PinDriver(own_bdf="0000:14:00.0").bdf(None) == "0000:14:00.0"


def test_hold_refuses_a_grant_larger_than_the_pin():
    f = Fake()
    d = f.driver()
    a = d.alloc(None, 131072)          # pin-aligned grant (2 x the granule): the driver takes the exact bytes, a misaligned ask is refused before cuMemAlloc
    with pytest.raises(EPR.PinError, match="hold as"):
        d.hold(a, "x", "y", a["size"] + 1)


def test_a_pin_in_several_runs_is_taken_back_and_nothing_stays():
    f = Fake(runs=2)
    d = f.driver()
    with pytest.raises(EPR.PinError, match="2 BAR1 runs"):
        d.alloc(None, 131072)          # pin-aligned grant (2 x the granule): the driver takes the exact bytes, a misaligned ask is refused before cuMemAlloc
    ops = _ops(f)
    assert ops.index("unpin") < ops.index("cuMemFree") and not f.live and Fake_closed == [99]


def test_a_failed_unpin_is_named_after_free_and_fd_ran():
    f = Fake(unpin_errno=errno.ENOTTY)
    d = f.driver()
    a = d.alloc(None, 131072)          # pin-aligned grant (2 x the granule): the driver takes the exact bytes, a misaligned ask is refused before cuMemAlloc
    f.log.clear()
    with pytest.raises(EPR.PinError, match=r"NV_ESC_NVV_BAR1_UNPIN errno 25"):
        d.free(a)
    assert "cuMemFree" in _ops(f) and Fake_closed == [99]


def test_unpin_status_nonzero_is_named():
    f = Fake(unpin_status=3)
    d = f.driver()
    a = d.alloc(None, 131072)          # pin-aligned grant (2 x the granule): the driver takes the exact bytes, a misaligned ask is refused before cuMemAlloc
    with pytest.raises(EPR.PinError, match="UNPIN status 3"):
        d.free(a)


def test_own_region_over_the_pin_driver_one_reply_offset_for_all_writers():
    f = Fake()
    d = f.driver()
    writers = {0: "0000:01:00.0", 1: "0000:41:00.0", 2: "0000:42:00.0"}
    own = EPR.OwnRegion(d, None, "0000:0a:00.0", 196608, writers, episode=7)     # grant = 3 x the pin granule: alloc pins exactly this, no rounding
    assert set(own.offsets.values()) == {PIN_AT - BAR1_START} and own.alloc_bytes == 196608
    raw = EPR.pack_reply(7, 196608, own.offsets, 5)
    assert EPR.unpack_reply(raw, 7) == (196608, own.offsets, 5)
    own.close()
    assert not f.live


# -- mutants (the danger direction: a pin that stays) --------------------------------------------------------------------------------------------
class _NoUnpin(EPR.PinDriver):
    def free(self, a):
        a["pin"] = None                  # mutant: forgets the unpin
        return super().free(a)


def _no_pin_left(f, cls):
    d = f.driver(cls)
    a = d.alloc(None, 131072)          # pin-aligned grant (2 x the granule): the driver takes the exact bytes, a misaligned ask is refused before cuMemAlloc
    d.free(a)
    assert not f.live, "a pin stays after free"


def test_mutant_free_without_unpin_is_red():
    _no_pin_left(Fake(), EPR.PinDriver)
    with pytest.raises(AssertionError, match="a pin stays"):
        _no_pin_left(Fake(), _NoUnpin)


# -- H3-1110: grant = pinned size (layout pads the V100 owners to the pin granule; the pin never rounds above the grant) ------------------------------------
MB = 64 * 1024                                    # manifest_bytes for the fake plans (aligned by 16 already: _al keeps it)
CREDIT = 5 * 16 * 64                              # BT.CREDIT_BLOCKS x BT.CREDIT_STRIDE (formhp_pf2b_boot: 80 x 64) -- explicit, keeps the mutant copy small
RAW = 1_000_001                                   # the bulk lane: deliberately NOT a multiple of the pin granule


def _plan(owners=(0, 1, 2, 3)):
    """A region plan over a world of TP ranks 0..2 + one V100 owner (rank >= tp_world carries the bulk lane last)."""
    from flliper.srt import formhp_pf2b_regions as RG

    sz = {"req": (0, 300000, 300000, 200000), "part": (200000, 0, 0, 0), "hand": (0, 500000, 70000, 90000), "kv": (90000, 0, 0, 0),
          "state": (100000, 120000, 0, 60000)}
    return types.SimpleNamespace(regions={k: RG.RegionSpec(RG.REGION[k], v, ()) for k, v in sz.items()}, world=len(owners), owners=tuple(owners), tp_world=3)


def test_the_layout_of_a_v100_owner_ends_pin_aligned_and_the_tp_ranks_stay():
    lay = EPR.layout(_plan(), manifest_bytes=MB, credit_bytes=CREDIT, bulk_bytes={3: RAW})
    bulk = lay.part(3, "bulk")
    raw_end = bulk.offset + RAW                                      # the old total: the raw end of the last part
    assert bulk.offset % EPR.PART_ALIGN == 0                         # offsets unchanged
    assert lay.total(3) == -(-raw_end // EPR.PIN_ALIGN) * EPR.PIN_ALIGN     # grant = pinned size: ONE number, exact
    assert lay.total(3) % EPR.PIN_ALIGN == 0 and bulk.size == lay.total(3) - bulk.offset
    assert 0 < lay.total(3) - raw_end < EPR.PIN_ALIGN                # grown, and by less than one granule
    lay2 = EPR.layout(_plan((0, 1, 2)), manifest_bytes=MB, credit_bytes=CREDIT)     # the same episode without the V100 owner
    assert all(lay.total(r) == lay2.total(r) for r in (0, 1, 2))     # TP ranks byte for byte unchanged


def test_alloc_refuses_an_unaligned_grant_before_the_driver_and_keeps_an_aligned_one_exact():
    f = Fake()
    d = f.driver()
    with pytest.raises(EPR.PinError, match="pin granule"):
        d.alloc(None, RAW)
    assert "cuMemAlloc" not in _ops(f)                               # refused BEFORE the driver was touched
    a = d.alloc(None, 2 * EPR.PIN_ALIGN)
    assert a["size"] == 2 * EPR.PIN_ALIGN
    assert [x for x in f.log if x[0] == "cuMemAlloc"] == [("cuMemAlloc", 2 * EPR.PIN_ALIGN)]
    assert [x[3] for x in f.log if x[0] == "pin"] == [2 * EPR.PIN_ALIGN]     # the pin length IS the grant: no second, rounded number
    d.free(a)


def test_the_own_region_of_a_v100_owner_pins_the_grant_exactly():
    f = Fake()
    d = f.driver()
    lay = EPR.layout(_plan(), manifest_bytes=MB, credit_bytes=CREDIT, bulk_bytes={3: RAW})
    grant = lay.total(3)                                             # the padded total: already pin-aligned
    assert grant % EPR.PIN_ALIGN == 0
    own = EPR.OwnRegion(d, None, "0000:0a:00.0", grant, {1: "0000:41:00.0"}, episode=3)
    assert own.alloc_bytes == grant and own.alloc["size"] == grant   # grant = pinned size: no silent surplus
    assert [x[3] for x in f.log if x[0] == "pin"] == [grant]
    own.close()
    assert not f.live


def _m1_totals(plan, bulk_bytes, *, host_rank=0, credit_bytes=CREDIT, manifest_bytes=MB):
    """M1: a copy of the ``layout`` walk WITHOUT the padding step at the end (the last part keeps its raw end)."""
    mb = -(-manifest_bytes // 16) * 16
    owners, tp = set(plan.owners), plan.tp_world
    out = {}
    for r in range(plan.world):
        off = end = 0
        for k in EPR.PART_KINDS:
            if r not in owners:
                break
            if k == "credit":
                n = credit_bytes
            elif k == "lease":
                n = EPR.LEASE_SLOT * EPR.LEASE_MAX_RANKS if r == host_rank else 0
            elif k == "bulk":
                n = bulk_bytes.get(r, 0)
            else:
                spec = plan.regions.get(k)
                n = int(spec.sizes[r]) if spec is not None and r < len(spec.sizes) else 0
                if k == "state" and r != host_rank and n > 0 and (not tp or r < tp):
                    n += mb
            if n <= 0:
                continue
            end = off + n
            off = -(-(off + n) // EPR.PART_ALIGN) * EPR.PART_ALIGN
        out[r] = end
    return out


def test_mutant_M1_layout_without_the_padding_is_red():
    """M1: the layout without the V100 padding step -- a) and c) of the tests above turn red against it."""
    plan = _plan()
    lay = EPR.layout(plan, manifest_bytes=MB, credit_bytes=CREDIT, bulk_bytes={3: RAW})
    assert lay.total(3) % EPR.PIN_ALIGN == 0                                          # green against the real layout
    m1 = _m1_totals(plan, {3: RAW})
    assert m1[3] < lay.total(3) and m1[3] % EPR.PIN_ALIGN                             # a) red: short AND unaligned against the mutant's number
    assert {r: lay.total(r) for r in range(3)} == {r: m1[r] for r in range(3)}        # the TP ranks match in both readings (nothing padded there)
    with pytest.raises(EPR.PinError, match="pin granule"):                            # c) red: the short grant is refused, never quietly pinned
        EPR.OwnRegion(Fake().driver(), None, "0000:0a:00.0", m1[3], {1: "0000:41:00.0"}, episode=3)


class _Rounds(EPR.PinDriver):
    """Mutant M2: rounds the size again (size = pin_size(nbytes)) and never refuses."""

    def alloc(self, device, nbytes):
        return super().alloc(device, EPR.pin_size(int(nbytes)))


def _refuses_a_short_grant(f, cls):
    """The predicate of the b)/c) tests: an unaligned ask is refused BY NAME before the driver is touched, never rounded up."""
    d = f.driver(cls)
    try:
        size = d.alloc(None, RAW)["size"]
    except EPR.PinError:
        size = None
    assert size is None or size == RAW, "never rounds above the grant"
    assert "cuMemAlloc" not in _ops(f), "never rounds above the grant"


def test_mutant_M2_that_rounds_again_is_red():
    _refuses_a_short_grant(Fake(), EPR.PinDriver)
    with pytest.raises(AssertionError, match="never rounds above the grant"):
        _refuses_a_short_grant(Fake(), _Rounds)


# -- the seam: BOTH region drivers carry the whole driver interface, each method once (b56183e8d4 had moved CudaDriver's fence / read / write_fenced into PinDriver) --
SEAM = ("alloc", "hold", "free", "map", "unmap", "alias", "write_fenced", "fence", "read", "bdf")


@pytest.mark.parametrize("cls", ["CudaDriver", "PinDriver"])
def test_every_region_driver_has_the_whole_seam_each_method_once(cls):
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(EPR))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    names = [f.name for f in node.body if isinstance(f, ast.FunctionDef)]
    assert not [n for n in set(names) if names.count(n) > 1], ("duplicated", cls, names)
    assert not [m for m in SEAM if m not in names], ("missing", cls, [m for m in SEAM if m not in names])
    assert cls == "PinDriver" or "write_fenced" in names    # the 3080's LEND answer goes through CudaDriver.write_fenced
