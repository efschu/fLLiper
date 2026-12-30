"""formhp-pdconcfix-1030: the first metal run of pdconc (boot 2eab684f82 1030_071049) died under a bs6 probe.

Root (log + py-spy of TP1): lane D's main thread sat in ``PeerControl.ack_due`` -> ``formhp_pf_read`` -> ``dev_read`` ->
``cudaStreamSynchronize`` inside the IDLE armed round (``formhp_peer_graph._run_cpp``), holding the process-wide read lock of
``formhp_pf.cu``; lane P's thread waited in ``pthread_mutex_lock`` for that lock inside ``await_request`` with seq 96's request
already in its window; the host's prefill ran into ``FormhpPeerDeadline`` on rank 1 after 10 s. The ``CUDA error:
invalid argument`` lines come later, from ``MemPool::~MemPool`` at interpreter exit (teardown after the SIGQUIT), on TP0 and TP2.

Fix: (1) the device reads of formhp_pf.cu run on one stream + pinned buffer PER THREAD, without a lock across the device wait;
(2) lane D's ack-release poll reads with a budget (``formhp_pf_read_try`` / ``PeerControl.ack_due_nowait``) and never stalls the
thread that alone can release the armed spin. Plus the side-thread device index (``formhp_pdconc._runner_device_index``).
"""

from __future__ import annotations

import os
import re
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_peer_graph as pg
from flliper.srt.layers.moe import formhp_lane as fl
from flliper.srt.layers.moe import formhp_pfcpp as PC
from flliper.srt.layers.moe.formhp_control import (
    KIND_COMMIT,
    KIND_LAND,
    KIND_PREPARE,
    HostControl,
    PeerControl,
    geometry_with_control,
    tier_map_digest,
)
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")

HOST, P1, P2 = kit.HOST, kit.P1, kit.P2
MAXC = 64
CSRC = os.path.join(os.path.dirname(PC.__file__), "formhp_csrc")


class _Rig:
    """Host control + the two peers' controls over the in-process fabric (the real PeerControl / FormhpExchangeV2)."""

    def __init__(self):
        import numpy as np

        self.np = np
        g = fl.geometry_with_lane(geometry_with_control(kit.geometry(sub_chunk_rows=8, max_decode_rows=4, depth=2), MAXC), MAXC)
        fabric = InProcessFabric()
        mk = lambda r: FabricTransport(fabric, r)  # noqa: E731
        ex = {r: FormhpExchangeV2(mk(r), g, r, dtype=kit.DT) for r in (HOST, P1, P2)}
        self.ctl_ex = {r: fl.clone_exchange(ex[r], mk) for r in (HOST, P1, P2)}
        self.tmaps = {r: kit.make_tier_map(0) for r in (HOST, P1, P2)}
        self.host = HostControl(self.ctl_ex[HOST], MAXC)
        self.pc = {r: PeerControl(self.ctl_ex[r], self.tmaps[r], MAXC) for r in (P1, P2)}

    def publish(self, kind, job=5):
        np = self.np
        tm = self.tmaps[HOST]
        cells = np.array([[0, 0, int(tm.tier_of[0, 0]), int(tm.slot_of[0, 0]), int(tm.cpu_row[0, 0])]], np.int32)
        self.host.send(cells, tier_map_digest(self.tmaps[HOST]), kind=kind, job=job)


# ---------------------------------------------------------------------------------------------------------------------
# (2) the ack-release poll: same verdict as ack_due when the reads land, NO blocking read when they do not
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", [None, KIND_PREPARE, KIND_COMMIT, KIND_LAND])
def test_ack_due_nowait_equals_ack_due_when_the_reads_land(kind):
    rig = _Rig()
    if kind is not None:
        rig.publish(kind)
    ctl = rig.pc[P1]
    assert ctl.ack_due_nowait() == ctl.ack_due() == (kind is not None and kind != KIND_PREPARE)


def test_ack_due_nowait_gives_no_verdict_and_never_calls_the_blocking_read_when_a_read_does_not_land(monkeypatch):
    rig = _Rig()
    rig.publish(KIND_COMMIT)
    ctl = rig.pc[P1]
    ex = ctl.ex

    def blocking(_off):  # the old path: on the card this was cudaStreamSynchronize behind the armed spin
        raise AssertionError("ack_due_nowait used the blocking window read")

    monkeypatch.setattr(ex, "_read_u32", blocking)
    monkeypatch.setattr(ex, "_try_read_u32", lambda off, budget_s: None)  # the copy did not land in its budget
    assert ctl.ack_due_nowait() is None
    # flag lands, header does not: still no verdict (never a release on half a record)
    flag_off = ctl.layout.inbox_flag

    def flag_only(off, budget_s):
        if off == flag_off:
            return (ctl.next_want) % (2 ** 32)
        return None

    monkeypatch.setattr(ex, "_try_read_u32", flag_only)
    assert ctl.ack_due_nowait() is None


def test_ack_release_poll_returns_at_once_while_a_read_is_stalled_and_counts_it():
    """The armed round's poll (``FormhpPeerGraphRuntime._ack_release_due``) with a read that never lands: it returns False within
    the budget instead of stalling the thread that alone writes the mirror's idle / stop word."""
    stall = threading.Event()

    class _Ctl:
        def ack_due(self):  # the blocking verdict must not be asked when the bounded one exists
            stall.wait(30.0)
            raise AssertionError("blocking ack_due used")

        def ack_due_nowait(self):
            return None

    stub = SimpleNamespace(peer=SimpleNamespace(control=_Ctl()))
    t0 = time.monotonic()
    assert pg.FormhpPeerGraphRuntime._ack_release_due(stub) is False
    assert time.monotonic() - t0 < 1.0
    assert stub.ack_polls_busy == 1
    stub.peer.control.ack_due_nowait = lambda: True
    assert pg.FormhpPeerGraphRuntime._ack_release_due(stub) is True


def test_the_armed_round_keeps_its_idle_release_with_a_stalled_ack_read():
    """Model of the death on the real poll function: lane D is in its idle armed round (a request of lane P does not end it), the
    ack-read stalls behind the card's work. Before the fix the poll blocked and the idle release never came; now the loop goes
    on and writes the idle word after ``idle_release_s`` (the spin leaves, whatever was queued behind it drains)."""

    class _Ctl:
        def ack_due_nowait(self):
            return None  # stalled copy

        def ack_due(self):
            raise AssertionError("blocking")

    stub = SimpleNamespace(peer=SimpleNamespace(control=_Ctl()))
    idle_release_s, period = 0.05, 0.005
    t0 = time.monotonic()
    released = None
    while time.monotonic() - t0 < 2.0:  # the shape of _run_cpp's idle branch
        now = time.monotonic()
        if pg.FormhpPeerGraphRuntime._ack_release_due(stub):
            released = "ctrl"
            break
        if now - t0 > idle_release_s:
            released = "idle"
            break
        time.sleep(period)
    assert released == "idle" and time.monotonic() - t0 < 1.0


# ---------------------------------------------------------------------------------------------------------------------
# the bounded read in Python
# ---------------------------------------------------------------------------------------------------------------------
def test_try_read_u32_never_falls_back_to_item_for_a_device_window(monkeypatch):
    ex = FormhpExchangeV2.__new__(FormhpExchangeV2)
    ex.window = SimpleNamespace(is_cuda=True)
    monkeypatch.setattr(FormhpExchangeV2, "_read_u32", lambda self, off: (_ for _ in ()).throw(AssertionError(".item()")))
    monkeypatch.setattr(FormhpExchangeV2, "_pf_on", lambda self: False)
    assert ex._try_read_u32(0, 0.002) is None  # no C++ path: no verdict, never the compute-stream .item()
    monkeypatch.setattr(FormhpExchangeV2, "_pf_on", lambda self: True)
    monkeypatch.setattr(PC, "read_words_try", lambda w, off, n, b: PC.BUSY)
    assert ex._try_read_u32(0, 0.002) is None
    monkeypatch.setattr(PC, "read_words_try", lambda w, off, n, b: (7,))
    assert ex._try_read_u32(0, 0.002) == 7


def test_read_words_try_maps_ebusy_and_reads_a_host_window(monkeypatch):
    w = torch.arange(8, dtype=torch.int32).view(torch.uint8)

    class _L:
        rc = PC.EBUSY

        def formhp_pf_read_try(self, r, budget):
            return self.rc

    monkeypatch.setattr(PC, "_lib_for_window", lambda window: _L())
    n0 = PC.stats["reads_busy"]
    assert PC.read_words_try(w, 0, 1, 0.002) is PC.BUSY and PC.stats["reads_busy"] == n0 + 1
    monkeypatch.setattr(PC, "_lib_for_window", lambda window: None)
    assert PC.read_words_try(w, 0, 1, 0.002) is None


def test_cpu_library_read_try_reads_a_host_window():
    """The CPU build carries the same entry point (ABI 5): a host window is a plain read."""
    import shutil

    if shutil.which("make") is None or (shutil.which("g++") is None and shutil.which("c++") is None):
        pytest.skip("no host compiler")
    PC.prepare(("cpu",), wait=True)
    if "cpu" not in PC._LIBS:
        pytest.skip(f"cpu library unavailable: {PC._FAILED.get('cpu')}")
    w = torch.arange(8, dtype=torch.int32).view(torch.uint8)
    assert PC.read_words_try(w, 8, 2, 0.002) == (2, 3)


# ---------------------------------------------------------------------------------------------------------------------
# (1) the CUDA source: per-thread read context, no lock across the device wait, every read of a spin / poll bounded
# ---------------------------------------------------------------------------------------------------------------------
def _cu() -> str:
    with open(os.path.join(CSRC, "formhp_pf.cu")) as f:
        return f.read()


def _body(src: str, head: str) -> str:
    i = src.index(head)
    j = src.index("\n}\n", i)
    return src[i:j]


def test_device_reads_are_per_thread_and_hold_no_lock_across_the_wait():
    src = _cu()
    assert re.search(r"thread_local\s+ReadCtx\s+t_read\[64\]", src)
    body = _body(src, "int dev_read(")
    assert "lock_guard" not in body and "g_mu" not in src  # the shared read lock is gone
    assert "cudaFreeHost(" not in body  # growing the pinned buffer never synchronizes the device
    assert "drain(" in body


def test_spin_and_poll_reads_carry_a_budget_and_the_blocking_read_is_explicit():
    src = _cu()
    wait = _body(src, "int formhp_pf_wait_u32(")
    assert "dev_read(dev, w->addr, &v, 4, -1)" not in wait and "cudaErrorNotReady" in wait
    try_ = _body(src, "int formhp_pf_read_try(")
    assert "FORMHP_PF_EBUSY" in try_ and ", -1)" not in try_
    rd = _body(src, "int formhp_pf_read(")
    assert "dev_read(dev, r->src, r->dst, (size_t) r->nbytes, -1)" in rd  # the unbounded read stays (own thread only)
    with open(os.path.join(CSRC, "formhp_pf_common.h")) as f:
        h = f.read()
    assert int(re.search(r"#define FORMHP_PF_ABI_VERSION (\d+)u", h).group(1)) == PC.ABI_VERSION == 7  # 7: the read guard in the classify; 6: formhp_pf_warm (pfwarm-1030)
    assert int(re.search(r"#define FORMHP_PF_EBUSY (\d+)", h).group(1)) == PC.EBUSY
    with open(os.path.join(CSRC, "formhp_pf_sim.cpp")) as f:
        assert "int formhp_pf_read_try(" in f.read()


def test_cuda_library_compiles_werror_sm86_sm120():
    import shutil

    if not (os.path.exists("/usr/local/cuda/bin/nvcc") or shutil.which("nvcc")):
        pytest.skip("no nvcc")
    path = PC.build_library("cuda")
    assert os.path.exists(path) and path.endswith(".so")


# ---------------------------------------------------------------------------------------------------------------------
# side thread: the model runner's device index (L1780 of the boot)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "device,gpu_id,want",
    [("cuda", 0, 0), ("cuda", 2, 2), ("cuda:1", 0, 1), (torch.device("cuda", 3), 0, 3), (torch.device("cuda"), 1, 1),
     (None, None, None), ("cuda", None, None)],
)
def test_runner_device_index_never_hands_str_index_to_torch(device, gpu_id, want):
    from flliper.srt import formhp_pdconc as PD

    got = PD._runner_device_index(SimpleNamespace(device=device, gpu_id=gpu_id))
    assert got == want and (got is None or isinstance(got, int))
