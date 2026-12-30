# SPDX-License-Identifier: Apache-2.0
"""formhp-hostpeer-1029: the mailbox units of the seat lanes are ONE swap-engine job each. CPU only (the engine's CPU build, the
layout kernels in the Triton interpreter, ``_FORCE_STAGING`` = the card's staged branch on CPU tensors).

The lanes stay serial beside the decode until every unit kind they run is native (formhp-unitgate-1028). Last load boot before
p2pdirect (db0068606f, lane CPU by step over the boot): down_cpu_mailbox_seat (put_fields_run) 15.3 s, up_mailbox_to_cpu_seat
32.0 s, down_mailbox_seat (put_block_runs) 0.75 s, up_mailbox_to_host_seat 2.8 s. Before: the staged puts ran per chunk a
torch.zeros + pack + copy_ + sync, the headers were tensor ops on the host mapping, the non-flip mailbox -> CPU rows ran ~10
device scale ops, four launches and two views per expert.

Pinned: put_block_runs / put_fields_run (staged, chunked) / rows_to_cpu write the same bytes and scales as the torch path; one
engine job per call; the same number of tensor ops for 2 and for 8 experts; the switch off / a refused engine = the torch path;
the headers are written and checked in the host mapping without a tensor op.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

E, N_FF, HID = 6, 128, 128


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "1")
    monkeypatch.setattr(sc, "_FORCE_STAGING", True)  # the card's staged branch, on CPU tensors
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _block(seed, sidecar=True):
    g = torch.Generator().manual_seed(seed)
    ri = lambda *s: torch.randint(-2**31, 2**31 - 1, s, generator=g, dtype=torch.int32)  # noqa: E731
    f8 = lambda *s: torch.randint(0, 255, s, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)  # noqa: E731
    gs13 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    gs2 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    s13 = torch.randn(E, generator=g) if sidecar else None
    s2 = torch.randn(E, generator=g) if sidecar else None
    return nl.MarlinExpertBlock(ri(E, 2, 24), ri(E, 3, 8), f8(E, 2, 12), f8(E, 3, 5), gs13, gs2, s13, s2)


BLOCKS = {0: _block(1), 1: _block(2, sidecar=False), 2: _block(3)}
CODEC = sc.MarlinPayloadCodec.from_block(BLOCKS[0])


def _mailbox(codec=CODEC, slots=16):
    return sc.SwapMailbox(torch.full((sc.SwapMailbox.bytes_needed(codec, slots),), 0x5A, dtype=torch.uint8), codec, slots)


def _bytes(mb):
    """The mailbox without the one word that says WHEN a slot was written (the writer's mark, header bytes 28..31)."""
    t = mb.tensor.clone()
    for seat, direction, k0 in mb._last_writer:
        b = mb._base(seat, direction, k0)
        t[b + 28:b + 32] = 0
    return t


def _items(n, k0=1):
    return [(k0 + i, i % 3, 20 + i, (5 * i + 1) % E) for i in range(n)]


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n, self.on = 0, True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.on:
            self.n += 1
        return func(*args, **(kwargs or {}))


def _count(fn):
    fn()  # steady state (lru-cached tables)
    m = _Ops()
    with m:
        fn()
    return m.n


@pytest.mark.parametrize("room_rows", [None, 3])
def test_put_block_runs_native_same_bytes_one_job(monkeypatch, room_rows):
    def run(native):
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "1" if native else "0")
        mb = _mailbox()
        if room_rows is not None:
            monkeypatch.setattr(sc, "_device_chunk", lambda dev, n, per: min(n, room_rows))
        j0 = se.stats["jobs"]
        moved = mb.put_block_runs(1, sc.DOWN, 9, _items(7), BLOCKS)
        return mb, moved, se.stats["jobs"] - j0

    a, ma, _ = run(False)
    b, mb_, jobs = run(True)
    assert ma == mb_ and torch.equal(_bytes(a), _bytes(b))
    assert jobs == 1 and b.xfer.get("native") == 1
    assert a.xfer["chunks"] == b.xfer["chunks"] and a.xfer["staged"] == b.xfer["staged"]
    b.check_run(1, sc.DOWN, 1, 9, [it[1] for it in _items(7)], [it[2] for it in _items(7)])  # headers as published


def _fields(n, seed=4):
    blk = _block(seed)
    idx = torch.arange(n) % E
    f = {fn: getattr(blk, fn)[idx].contiguous() for fn in sc.MARLIN_FIELDS}
    ex = torch.stack([blk.gs13_f32[idx], blk.gs2_f32[idx]], 1).contiguous()
    return f, ex


@pytest.mark.parametrize("room_rows", [None, 2])
def test_put_fields_run_native_same_bytes_one_job(monkeypatch, room_rows):
    f, ex = _fields(5)

    def run(native):
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "1" if native else "0")
        if room_rows is not None:
            monkeypatch.setattr(sc, "_device_chunk", lambda dev, n, per: min(n, room_rows))
        mb = _mailbox()
        j0 = se.stats["jobs"]
        moved = mb.put_fields_run(0, sc.DOWN, 3, 7, [0, 1, 2, 0, 1], [10, 11, 12, 13, 14], f, ex)
        return mb, moved, se.stats["jobs"] - j0

    a, ma, _ = run(False)
    b, mb_, jobs = run(True)
    assert ma == mb_ and torch.equal(_bytes(a), _bytes(b)) and jobs == 1


def _without_the_mark(monkeypatch):
    """The writer's mark (who wrote a slot, and when) and the check sum of what was put are instruments, some microseconds an expert; what is counted here is the payload's way."""
    monkeypatch.setattr(sc.SwapMailbox, "note_writer", lambda *a, **k: None)
    monkeypatch.setattr(sc, "stamp_put_crc", lambda *a, **k: None)


def test_repro_down_mailbox_units_have_no_tensor_op_per_expert(monkeypatch):
    _without_the_mark(monkeypatch)
    monkeypatch.setattr(sc, "_device_chunk", lambda dev, n, per: min(n, 2))
    f8_, e8 = _fields(8)
    f2, e2 = _fields(2)
    blk = lambda n: (lambda: _mailbox().put_block_runs(0, sc.DOWN, 3, _items(n), BLOCKS))  # noqa: E731
    fld = lambda f, e, n: (lambda: _mailbox().put_fields_run(0, sc.DOWN, 0, 3, [0] * n, list(range(n)), f, e))  # noqa: E731
    nb2, nb8 = _count(blk(2)), _count(blk(8))
    nf2, nf8 = _count(fld(f2, e2, 2)), _count(fld(f8_, e8, 8))
    assert nb2 == nb8 and nf2 == nf8, (nb2, nb8, nf2, nf8)  # the mailbox itself is built inside: a constant
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "0")  # the torch path: ops per chunk and header
    assert _count(blk(8)) > _count(blk(2)) and _count(fld(f8_, e8, 8)) > _count(fld(f2, e2, 2))


def test_headers_are_written_and_checked_without_a_tensor_op(monkeypatch):
    _without_the_mark(monkeypatch)
    mb = _mailbox()
    mb._hdr_np(0, sc.UP, 0, 1)  # the host mapping's numpy view is made once per mailbox
    m = _Ops()
    with m:
        mb.invalidate(0, sc.UP, 2, 5)
        mb.publish(0, sc.UP, 2, 4, [1, 2, 3, 4, 5], [9, 8, 7, 6, 5])
        mb.check_run(0, sc.UP, 2, 4, [1, 2, 3, 4, 5], [9, 8, 7, 6, 5])
    assert m.n == 0, m.n
    h = mb.rows(0, sc.UP, 2, 5)[:, :16].contiguous().view(torch.int32)
    assert h.tolist() == [[4, l, e, 1] for l, e in zip([1, 2, 3, 4, 5], [9, 8, 7, 6, 5])]
    mb.invalidate(0, sc.UP, 3, 1)
    with pytest.raises(sc.FormhpControlError):
        mb.check_run(0, sc.UP, 2, 4, [1, 2, 3, 4, 5], [9, 8, 7, 6, 5])


def _experts(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        gu = torch.randint(0, 256, (2 * N_FF, HID // 64, 36), dtype=torch.uint8, generator=g)
        dn = torch.randint(0, 256, (HID, N_FF // 64, 36), dtype=torch.uint8, generator=g)
        s = float(torch.rand(1, generator=g)) * 3 + 1e-3
        out.append(k.ExpertGGML(gu, dn, s, s, float(torch.rand(1, generator=g)) * 2 + 1e-4))
    return out


def _run(n, seed, nan_at=()):
    fields, exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(_experts(n, seed=seed))
    exact = exact.clone()
    for i in nan_at:
        exact[i] = float("nan")
    codec = sc.MarlinPayloadCodec.from_block(SimpleNamespace(**fields))
    rows = torch.zeros((n, sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)), dtype=torch.uint8)
    sc.pack_fields_rows(codec, fields, exact, rows)
    return codec, rows


@pytest.mark.parametrize("nan_at", [(), (0, 2)])
def test_rows_to_cpu_native_same_rows_and_scales(monkeypatch, nan_at):
    codec, rows = _run(4, 7, nan_at)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "0")
    ref = sc.ExpertLayoutMover("cpu", mode="gpu").rows_to_cpu(codec, rows)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "1")
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    j0 = se.stats["jobs"]
    got = mv.rows_to_cpu(codec, rows)
    assert se.stats["jobs"] - j0 == 2  # the four fields onto the card, the landing into the host run
    assert mv.experts == 4
    for a, b in zip(ref, got):
        assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down) and (a.sg, a.su, a.sd) == (b.sg, b.su, b.sd)
        assert tuple(b.gu.shape) == tuple(a.gu.shape) and tuple(b.down.shape) == tuple(a.down.shape)


def test_repro_rows_to_cpu_has_no_tensor_op_per_expert(monkeypatch):
    c2, r2 = _run(2, 8)
    c8, r8 = _run(8, 9)
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    one = kx._convert_codes_kernel

    def silent(m):
        class _L:
            def __getitem__(self, grid):
                launch = one[grid]

                def run(*a, **kw):
                    m.on = False
                    try:
                        return launch(*a, **kw)
                    finally:
                        m.on = True
                return run
        return _L()

    def count(c, r):
        mv.rows_to_cpu(c, r)
        m = _Ops()
        monkeypatch.setattr(kx, "_convert_codes_kernel", silent(m))
        try:
            with m:
                mv.rows_to_cpu(c, r)
        finally:
            monkeypatch.setattr(kx, "_convert_codes_kernel", one)
        return m.n

    a, b = count(c2, r2), count(c8, r8)
    assert a == b, (a, b)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "0")
    assert count(c8, r8) > count(c2, r2)


def test_a_refused_engine_takes_the_torch_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "0")
    ref = _mailbox()
    ref.put_block_runs(1, sc.DOWN, 9, _items(5), BLOCKS)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "1")
    monkeypatch.setattr(se, "submit_copies", lambda *a, **kw: None)
    mb = _mailbox()
    mb.put_block_runs(1, sc.DOWN, 9, _items(5), BLOCKS)
    assert torch.equal(_bytes(ref), _bytes(mb)) and not mb.xfer.get("native")


def test_host_peer_is_native_only_on_the_path_the_units_take(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_direct as sd

    def drv(bar):
        return SimpleNamespace(mailbox=SimpleNamespace(bar=bar))

    hp = sc.CascadeSwapDriver._host_peer_native
    assert hp(drv(None)) is True  # host <-> peer through the mailbox: every mailbox unit native
    peer = {s: {0: _block(10 + s)} for s in range(2)}
    direct = sd.DirectLanes.in_process(peer)
    assert hp(drv(direct)) is True  # p2pdirect with its raw addresses: write_runs / read_runs native
    direct.ptr = None
    assert hp(drv(direct)) is False  # no raw addresses: the Python write/read path
    direct.disabled = "fallback"
    assert hp(drv(direct)) is True  # fallen back: the moves go through the (native) mailbox
    slot_lanes = sc.SwapBar1Lanes.in_process(CODEC, slots=8, n_seats=2)
    assert hp(drv(slot_lanes)) is False  # BAR1 slot lanes: their UP landing (land_runs) is still Python
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "0")
    assert hp(drv(sd.DirectLanes.in_process(peer))) is False
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE", "0")
    assert hp(drv(None)) is False


def test_a_stage_with_a_python_unit_stays_serial_beside_the_decode(monkeypatch):
    """A unit marked Python (a 5090 -> CPU rows unit off its native form since formhp-h2cnative-1029): its stage stays serial
    beside the decode even when every other kind is native (formhp-decodelanes-1028 coupling, per stage); a repair /
    idle-push job keeps its parallel lanes."""
    ran = []
    drv = SimpleNamespace(lane_serial=0, lane_parallel=0, lane_cpu_ms=0.0)
    drv._decode_live = lambda: True
    drv._lanes_on = lambda job: True
    drv._paced = lambda units, call, **kw: [call(u) for u in units]
    drv._lane_cpu = lambda ms: None
    drv._lane_pool = lambda n: (_ for _ in ()).throw(AssertionError("parallel lanes beside the decode"))

    def unit(tag, native=True):
        u = lambda: ran.append(tag)  # noqa: E731
        if not native:
            u.native = False
        return u

    job = SimpleNamespace(urgent=False, unbounded=False, lanes=1)
    sc.CascadeSwapDriver._run_lanes(drv, {"host_cpu": [unit("h2c", native=False)], "seat0": [unit("s0")]}, job)
    assert ran == ["h2c", "s0"] and drv.lane_serial == 1 and drv.lane_python_stage == 1
