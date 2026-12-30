"""nemochonk-1221 (pd-v100's finding): a formhp_formstore.PinnedBlock the collector takes WITHOUT release() freed its pages
without cudaHostUnregister -- the next mapping at the same address got "cudaHostRegister -> 712 already registered" and every H2D copy out of it read
the OLD pages (silently wrong weights). Every block now carries a finalizer: the collected block's registration and mapping go to the next safe
point (a block is made / released, never while the current stream captures) -- unregister first, then unmap; idempotent with release().

The CUDA runtime is a stand-in here (a registry of registered addresses that answers 712 for an address registered twice, as the driver does)."""

from __future__ import annotations

import gc
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_formstore as FS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")


class _Runtime:
    """cudaHostRegister / cudaHostUnregister over a registry of addresses (712 = already registered, as the driver answers)."""

    def __init__(self):
        self.reg = {}
        self.calls = []

    def cudaHostRegister(self, ptr, n, flags):  # noqa: N802 -- the runtime's name
        self.calls.append(("reg", int(ptr)))
        if int(ptr) in self.reg:
            return 712
        self.reg[int(ptr)] = int(n)
        return 0

    def cudaHostUnregister(self, ptr):  # noqa: N802
        self.calls.append(("unreg", int(ptr)))
        return 0 if self.reg.pop(int(ptr), None) is not None else 713


@pytest.fixture
def rt(monkeypatch):
    r = _Runtime()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: r)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    FS._PB_PENDING.clear()
    for k in FS.PB_STATS:
        FS.PB_STATS[k] = 0
    yield r
    FS._PB_PENDING.clear()


def _gone():
    gc.collect()


def test_a_collected_block_is_unregistered_before_the_next_block_registers(rt):
    a = FS.PinnedBlock(1 << 16)
    assert a.pinned and int(a.ptr) in rt.reg
    p = int(a.ptr)
    del a
    _gone()
    assert FS.PB_STATS["collected"] == 1
    assert p in rt.reg                                                          # no CUDA call inside the collection: deferred
    b = FS.PinnedBlock(1 << 16)                                                 # the safe point: unregister the old address first
    assert ("unreg", p) in rt.calls and rt.calls.index(("unreg", p)) < rt.calls.index(("reg", int(b.ptr)))
    assert p not in rt.reg and b.pinned and FS.PB_STATS["unregistered"] == 1
    assert b.release() and not rt.reg


def test_mutant_without_the_finalizer_the_address_stays_registered(rt):
    """MUTANT (the block before the fix): collected without release() -- its address stays registered for good; a mapping that takes it again gets 712
    and its H2D copies would read the old pages."""
    a = FS.PinnedBlock(1 << 16)
    a._fin.detach()                                                             # the block as it was: no finalizer
    p = int(a.ptr)
    del a
    _gone()
    FS.PinnedBlock(1 << 16).release()
    assert p in rt.reg                                                          # the leak the fix closes
    assert rt.cudaHostRegister(p, 1 << 16, 1) == 712


def test_release_then_collection_unregisters_once(rt):
    a = FS.PinnedBlock(1 << 16)
    p = int(a.ptr)
    assert a.release()
    del a
    _gone()
    FS.drain_collected()
    assert rt.calls.count(("unreg", p)) == 1 and FS.PB_STATS["collected"] == 0 and not rt.reg


def test_a_view_alive_at_the_collection_keeps_its_bytes(rt):
    a = FS.PinnedBlock(1 << 16)
    a.t[:4] = torch.tensor([7, 8, 9, 10], dtype=torch.uint8)
    view = a.t[:4]
    p = int(a.ptr)
    del a
    _gone()
    assert FS.drain_collected() == 1
    assert p not in rt.reg and FS.PB_STATS["kept_mapped"] == 1                  # unregistered; the mapping stays while the view lives
    assert view.tolist() == [7, 8, 9, 10]                                        # MUTANT (close() in the drain): this read would hit unmapped pages


def test_no_unregister_while_the_stream_captures(rt, monkeypatch):
    a = FS.PinnedBlock(1 << 16)
    p = int(a.ptr)
    del a
    _gone()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert FS.drain_collected() == 0 and p in rt.reg and FS.PB_STATS["deferred_capturing"] == 1
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert FS.drain_collected() == 1 and p not in rt.reg


def test_an_attached_shared_block_is_unregistered_in_this_process_too(rt, tmp_path):
    path = str(tmp_path / "ring.blk")
    own = FS.PinnedBlock(1 << 16, shm_path=path)
    att = FS.PinnedBlock.attach(path, 1 << 16)
    assert att.pinned and int(att.ptr) in rt.reg
    p = int(att.ptr)
    del att
    _gone()
    FS.drain_collected()
    assert p not in rt.reg and int(own.ptr) in rt.reg
    assert own.release() and not os.path.exists(path)
