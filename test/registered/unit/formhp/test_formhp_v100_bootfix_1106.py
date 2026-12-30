# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 boot fixes (CPU, mocks):

  (a) formhp_v100_peer: a shutdown the host REQUESTED (board shutdown_seq) that arrives while the peer waits inside a round (an eager /
      prefill wait on layer k > 0) ends cleanly -- V100PeerStop, main() rc 0, reply "exited", board EXITED; a dead host stays an error
      (V100PeerError, rc 1).
  (b) formhp_v100_host.ensure_cuda_context: HostBar1Window.create works without a current CUDA context (the host ordinal's PRIMARY
      context is retained + made current, released at close); a current context (torch's) is left as it is.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import importlib.util
import json
import sys
import types

import pytest

from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MOE = os.path.dirname(vh.__file__)


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_bootfix", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m  # the module's dataclasses look themselves up there
    spec.loader.exec_module(m)
    return m


P = _peer_mod()


def _spinner(reason):
    return types.SimpleNamespace(_stop_reason=lambda: reason, v={"deadline_s": 30.0})


def test_a_requested_shutdown_mid_round_is_a_stop_a_dead_host_an_error():
    with pytest.raises(P.V100PeerStop, match="host requested shutdown"):
        P.V100Peer._spin(_spinner(P.SHUTDOWN_REASON), lambda: False, "request round 3 layer 7 chunk 0")
    with pytest.raises(P.V100PeerError, match="host gone while waiting") as ei:
        P.V100Peer._spin(_spinner("host heartbeat silent for 31.0 s (> 30 s)"), lambda: False, "request round 3 layer 7 chunk 0")
    assert not isinstance(ei.value, P.V100PeerStop)


class _FakePeer:
    closed = []

    def __init__(self, exc):
        self.exc, self.stats = exc, {"rounds": 3}

    def serve_forever(self):
        raise self.exc

    def close(self, state, reason, code=0):
        _FakePeer.closed.append((state, reason, code))


@pytest.mark.parametrize("exc,rc,state", [
    ("stop", 0, "EXITED"),
    ("gone", 1, "ERROR"),
])
def test_main_exits_clean_on_a_requested_shutdown_and_fails_on_a_dead_host(tmp_path, monkeypatch, exc, rc, state):
    shm = str(tmp_path)
    with open(P.handshake_path(shm, 3), "w") as f:
        json.dump({"boot_id": "t"}, f)
    e = P.V100PeerStop("request round 3 layer 7 chunk 0: host requested shutdown") if exc == "stop" else \
        P.V100PeerError("request round 3 layer 7 chunk 0: host gone while waiting (host heartbeat silent)")
    _FakePeer.closed = []
    monkeypatch.setattr(P, "V100Peer", lambda hs, shm_dir, bdf, model_dir=None: _FakePeer(e))
    # aa53a5881: main takes only a handshake of a LIVE host (board + host slot); this test is about the exit codes -> a live host
    monkeypatch.setattr(P, "_fresh_handshake", lambda hp, shm_dir, rank: json.load(open(hp)))
    assert P.main(["--shm-dir", shm, "--rank", "3", "--bdf", "0000:14:00.0", "--wait-s", "1"]) == rc
    st, reason, code = _FakePeer.closed[-1]
    assert st == getattr(P, f"STATE_{state}") and (code == 0) == (rc == 0)
    assert ("host requested shutdown" in reason) == (exc == "stop")


class _Drv:
    def __init__(self, current):
        self.current, self.calls = current, []

    def cuDevicePrimaryCtxRelease_v2(self, dev):
        self.calls.append(("release", int(getattr(dev, "value", dev))))
        return 0


class _Cu:
    """barlink_bar1._Cuda's surface for ensure_cuda_context: ``_d(name, *args)`` (rc-checked) and ``drv``."""

    def __init__(self, current):
        self.drv = _Drv(current)

    def _d(self, name, *args):
        self.drv.calls.append((name,))
        if name == "cuCtxGetCurrent":
            ctypes.cast(args[0], ctypes.POINTER(ctypes.c_void_p))[0] = self.drv.current
        elif name == "cuDeviceGet":
            ctypes.cast(args[0], ctypes.POINTER(ctypes.c_int))[0] = 7  # the CUdevice of the ordinal
        elif name == "cuDevicePrimaryCtxRetain":
            ctypes.cast(args[0], ctypes.POINTER(ctypes.c_void_p))[0] = 0xC0FFEE
        elif name == "cuCtxSetCurrent":
            self.drv.current = args[0].value


def test_b_no_current_context_retains_and_sets_the_primary_one():
    cu = _Cu(current=None)
    dev = vh.ensure_cuda_context(cu, 0)
    names = [c[0] for c in cu.drv.calls]
    assert dev == 7 and names == ["cuInit", "cuCtxGetCurrent", "cuDeviceGet", "cuDevicePrimaryCtxRetain", "cuCtxSetCurrent"]
    assert cu.drv.current == 0xC0FFEE


def test_b_a_current_context_is_left_unchanged():
    cu = _Cu(current=0xABC)
    assert vh.ensure_cuda_context(cu, 0) is None
    assert [c[0] for c in cu.drv.calls] == ["cuInit", "cuCtxGetCurrent"] and cu.drv.current == 0xABC


def test_b_create_uses_it_and_close_releases_the_retained_context(monkeypatch):
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

    order = []

    class Cuda(_Cu):
        def __init__(self):
            super().__init__(current=None)

        def vmm_alloc(self, ordinal, size):
            order.append(("alloc", self.drv.current))
            return 0x10000, 5, size

        def memset_d8(self, dptr, value, n):
            order.append(("memset", self.drv.current))

        def dmabuf_fd(self, dptr, handle, size, ordinal):
            return 11, [], "fake"

        def vmm_free(self, dptr, handle, size):
            order.append(("free", dptr))

    class Holder:
        def hold(self, fd, bdf):
            return 1, [(0x2000_0000, 1 << 20)], 1 << 20

        def release(self, h):
            order.append(("release_hold", h))

    monkeypatch.setattr(bb, "_Cuda", Cuda)
    monkeypatch.setattr(bb, "Holder", Holder)
    monkeypatch.setattr(bb, "bar1_window", lambda bdf: types.SimpleNamespace(base=0x2000_0000))
    monkeypatch.setattr(bb, "bar1_contiguous_prefix", lambda sg, win: (0x2000_0000, 1 << 20, 1))
    monkeypatch.setattr(os, "close", lambda fd: None)
    w = vh.HostBar1Window.create(0, "0000:01:00.0", "0000:14:00.0", 1 << 16)
    assert order[:2] == [("alloc", 0xC0FFEE), ("memset", 0xC0FFEE)]  # the driver calls run INSIDE the retained primary context
    assert w._retained == 7 and w.descriptor()["bar1_offset"] == 0
    cu = w._cuda
    w.close()
    assert ("release", 7) in cu.drv.calls and w._retained is None


def test_stale_handshake_is_skipped_until_the_wait_ends(tmp_path, monkeypatch):
    """aa53a5881: a handshake whose board is gone (dead boot) is named and skipped; main waits and ends with rc 2, never crashes."""
    shm = str(tmp_path)
    with open(P.handshake_path(shm, 3), "w") as f:
        json.dump({"boot_id": "dead", "board": {"path": "gone.board", "world": 5}, "geometry": {"host_rank": 0}}, f)
    monkeypatch.setattr(P, "V100Peer", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not construct a peer")))
    assert P.main(["--shm-dir", shm, "--rank", "3", "--bdf", "0000:14:00.0", "--wait-s", "0.5"]) == 2
