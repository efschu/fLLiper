# SPDX-License-Identifier: Apache-2.0
"""formhp-putruns-1029: the BAR1 host -> peer unit (``SwapBar1Lanes.put_runs``) is ONE swap-engine job. CPU only (the engine's
CPU build, in-process regions).

formb169 bs1 py-spy, staging thread: put_runs 1.8 ms of a 21-ms round -- per staging chunk a ``torch.zeros``, a header tensor
built per expert + H2D + slice copy, a ctypes put from Python, then the fence. The host <-> peer units sit in the seat lanes, so
until they are native the lanes stay serial beside the decode (formhp-unitgate-1028; formb171 parallel Python units: GIL wait
10.1 vs 6.4 ms).

Pinned: the same bytes in the same DOWN slots as the Python path (several layers, chunked by the staging room, a block without
sidecar = NaN exact words); one engine job per call; the same number of tensor ops for 2 and for 8 experts; the p2p read-back
check sees the same experts; no raw BAR1 address / the switch off / the engine off = the Python path.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E = 6


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PUTRUNS_NATIVE", "1")
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _block(seed, sidecar=True):
    g = torch.Generator().manual_seed(seed)

    def ri(*shape):
        return torch.randint(-2**31, 2**31 - 1, shape, generator=g, dtype=torch.int32)

    def f8(*shape):
        return torch.randint(0, 255, shape, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)

    gs13 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    gs2 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    s13 = torch.randn(E, generator=g) if sidecar else None
    s2 = torch.randn(E, generator=g) if sidecar else None
    return nl.MarlinExpertBlock(ri(E, 2, 24), ri(E, 3, 8), f8(E, 2, 12), f8(E, 3, 5), gs13, gs2, s13, s2)


BLOCKS = {0: _block(1), 1: _block(2, sidecar=False), 2: _block(3)}
CODEC = sc.MarlinPayloadCodec.from_block(BLOCKS[0])


def _items(n, k0=1):
    return [(k0 + i, i % 3, 20 + i, (5 * i + 1) % E) for i in range(n)]


def _put(native, monkeypatch, n=7, room_rows=None, check_every=None):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PUTRUNS_NATIVE", "1" if native else "0")
    if room_rows is not None:
        lanes0 = sc.SwapBar1Lanes.in_process(CODEC, slots=16, n_seats=2)
        monkeypatch.setattr(sc, "staging_room_bytes", lambda dev: room_rows * lanes0.stride)
    if check_every is not None:
        monkeypatch.setattr(sc, "p2p_check_every", lambda: check_every)
    lanes = sc.SwapBar1Lanes.in_process(CODEC, slots=16, n_seats=2)
    j0 = se.stats["jobs"]
    moved = lanes.put_runs(1, 9, _items(n), BLOCKS)
    return lanes, moved, se.stats["jobs"] - j0


@pytest.mark.parametrize("room_rows", [None, 3])
def test_native_put_runs_writes_the_same_bytes(monkeypatch, room_rows):
    a, ma, ja = _put(False, monkeypatch, room_rows=room_rows)
    b, mb, jb = _put(True, monkeypatch, room_rows=room_rows)
    assert ma == mb == 7 * a.stride
    assert torch.equal(a.regions[1], b.regions[1]) and torch.equal(a.regions[0], b.regions[0])
    assert b.xfer.get("native") == 1 and not a.xfer.get("native")
    assert jb == 1, jb  # ONE engine job for the whole call (zero, pack, headers, chunk writes, fence)
    assert (a.xfer["down"], a.xfer["down_bytes"]) == (b.xfer["down"], b.xfer["down_bytes"])


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += 1
        return func(*args, **(kwargs or {}))


def _count(native, n, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PUTRUNS_NATIVE", "1" if native else "0")
    monkeypatch.setattr(sc, "staging_room_bytes", lambda dev: 2 * 4096)  # small chunks: the Python path's cost per chunk
    lanes = sc.SwapBar1Lanes.in_process(CODEC, slots=16, n_seats=2)
    m = _Ops()
    with m:
        lanes.put_runs(0, 3, _items(n), BLOCKS)
    return m.n


def test_repro_formb169_put_runs_has_no_tensor_op_per_expert(monkeypatch):
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    assert _count(True, 2, monkeypatch) == _count(True, 8, monkeypatch) <= 4
    assert _count(False, 8, monkeypatch) > _count(False, 2, monkeypatch)  # the Python path: ops per chunk and header


def test_the_read_back_check_sees_the_same_experts(monkeypatch):
    a, _, _ = _put(False, monkeypatch, n=9, room_rows=4, check_every=3)
    b, _, _ = _put(True, monkeypatch, n=9, room_rows=4, check_every=3)
    assert a.check["down_checked"] == b.check["down_checked"] == 3
    assert a._ck_n == b._ck_n == 9 and b.check["mismatch"] == 0


def test_without_raw_addresses_or_engine_the_python_path_runs(monkeypatch):
    lanes = sc.SwapBar1Lanes.in_process(CODEC, slots=16, n_seats=2)
    lanes.addr = None
    lanes.put_runs(0, 3, _items(3), BLOCKS)
    assert not lanes.xfer.get("native")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    lanes = sc.SwapBar1Lanes.in_process(CODEC, slots=16, n_seats=2)
    lanes.put_runs(1, 9, _items(3), BLOCKS)
    assert not lanes.xfer.get("native")
    ref, _, _ = _put(False, monkeypatch, n=3)
    assert torch.equal(lanes.regions[1], ref.regions[1])


def test_the_native_job_writes_once_per_staging_chunk(monkeypatch):
    seen = []
    real = se.submit_copies
    monkeypatch.setattr(se, "submit_copies", lambda dev, host, ops, what: seen.append(ops.copy()) or real(dev, host, ops, what))
    lanes, _, _ = _put(True, monkeypatch, n=7, room_rows=3)
    (ops,) = seen
    region = lanes.regions[1]
    lo, hi = region.data_ptr(), region.data_ptr() + region.numel()
    into = ops[(ops["dst"] >= lo) & (ops["dst"] < hi)]
    assert len(into) == 3 and list(into["width"]) == [3 * lanes.stride, 3 * lanes.stride, lanes.stride]  # 3 + 3 + 1 rows
    assert ops[-1]["dst"] == lanes.fence_ptr and ops[-1]["src"] == lo and ops[-1]["width"] == 4  # the fence comes last


def _corrupt_after_engine(monkeypatch, lanes_box, times):
    """The link flips one payload byte of the first DOWN slot the engine wrote (the next ``times`` engine jobs) and of the
    next ``times`` - 1 Python rewrites."""
    real = se.submit_copies
    left = {"n": int(times)}

    def submit(dev, host, ops, what):
        r = real(dev, host, ops, what)
        if what == "put_runs" and left["n"] > 0:
            left["n"] -= 1
            lanes = lanes_box[0]
            lanes.regions[1][lanes.offset(sc.DOWN, 1) + sc._HDR_BYTES + 5] ^= 0xFF
        return r

    monkeypatch.setattr(se, "submit_copies", submit)
    return left


def test_a_corrupt_native_write_is_read_back_and_rewritten(monkeypatch):
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    ref, _, _ = _put(False, monkeypatch, n=4)
    box = [sc.SwapBar1Lanes.in_process(CODEC, slots=16, n_seats=2)]
    _corrupt_after_engine(monkeypatch, box, 1)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PUTRUNS_NATIVE", "1")
    box[0].put_runs(1, 9, _items(4), BLOCKS)
    lanes = box[0]
    assert lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1 and lanes.xfer.get("native") == 1
    assert torch.equal(lanes.regions[1], ref.regions[1])  # the 3080's slots hold the right bytes
    assert lanes.disabled.startswith("DOWN seat 1 job 9")


def test_mutant_guard_a_persistently_corrupt_native_write_raises(monkeypatch):
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 1)
    box = [sc.SwapBar1Lanes.in_process(CODEC, slots=16, n_seats=2)]
    _corrupt_after_engine(monkeypatch, box, 1)
    lanes = box[0]
    orig = lanes._put

    def bad_put(seat, off, src):  # the rewrite over the Python put lands corrupt too
        orig(seat, off, src)
        lanes.regions[seat][off + sc._HDR_BYTES + 5] ^= 0xFF

    lanes._put = bad_put
    with pytest.raises(sc.FormhpControlError, match="rewrite over BAR1 mismatches too"):
        lanes.put_runs(1, 9, _items(4), BLOCKS)
    assert lanes.disabled
