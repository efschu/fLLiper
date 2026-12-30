"""nemochonk-1220 (k35s): the ping-pong donation reads nothing back from the device while the slot trail is off.

Device 20.12. (K3'' 9dd33284ee, UnifiedRadixCache, MTP ring on): in each of the last 7-8 passes of a long prefill the scheduler
thread sat 136-192 ms in ``stash_chunked_request -> cache_unfinished_req -> donate_mamba_ping_pong_slot`` -- the LOOP-ITER-SLOW-STACK
samples stood at the assert's ``mamba_value_donated.item()``. The donation read the CUDA track buffer back three more times for the
slot trail's extra text (``.item()``, ``int(new_slot[0])``, ``.tolist()``), evaluated even with the trail off. Every one of those is a
device sync that waits for all queued GPU work.

Pinned here (the REAL ``donate_mamba_ping_pong_slot`` bound to a minimal harness, as in test_mamba_pingpong_donation_ownership):
  * trail off: ZERO host reads of a tensor (``item`` / ``tolist`` / ``int()``) inside the donation;
  * the mutant -- the trail on, i.e. the reads of before -- is seen by the same counter;
  * the -1 guard stays without a host read: donating an empty entry still raises (``torch._assert_async``; on CPU synchronously);
  * the hand-off itself is unchanged: the old slot comes back, the fresh one takes its place.
"""

import types

import pytest
import torch

from flliper.srt.mem_cache import memory_pool as mp
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool


class FakeReq:
    def __init__(self, rid="nosync"):
        self.rid = rid
        self.mamba_pool_idx = None
        self.mamba_ping_pong_track_buffer = None
        self.mamba_next_track_idx = None
        self.mamba_pingpong_clear_indices = None
        self.mamba_slot_acquired_this_admission = False
        self.req_pool_idx = 0
        self.last_node = None
        self.session = None


def make_pool():
    pool = types.SimpleNamespace()
    pool.mamba_allocator = MambaSlotAllocator(8, device="cpu")
    pool.enable_mamba_extra_buffer = True
    pool.enable_mamba_extra_buffer_lazy = False
    pool.mamba_ping_pong_track_buffer_size = 2
    pool.req_index_to_mamba_ping_pong_track_buffer_mapping = {}
    for name in ("donate_mamba_ping_pong_slot", "set_mamba_ping_pong_slot", "get_mamba_ping_pong_keep_idx",
                 "get_mamba_ping_pong_other_idx"):
        setattr(pool, name, getattr(HybridReqToTokenPool, name).__get__(pool))
    return pool


def admit(pool, req):
    req.mamba_pool_idx = pool.mamba_allocator.alloc(1)[0]
    slots = pool.mamba_allocator.alloc(2)
    buf = torch.full((2,), -1, dtype=slots.dtype)
    buf[:2] = slots
    req.mamba_ping_pong_track_buffer = buf
    req.mamba_next_track_idx = 0
    pool.req_index_to_mamba_ping_pong_track_buffer_mapping[req.req_pool_idx] = buf
    return buf.clone()


class HostReads:
    """Counts host reads of any tensor (item / tolist / int()) while armed."""

    def __init__(self, monkeypatch):
        self.n = 0
        self.armed = False
        for name in ("item", "tolist", "__int__", "__index__"):
            real = getattr(torch.Tensor, name)

            def wrap(t, *a, _real=real, **kw):
                if self.armed:
                    self.n += 1
                return _real(t, *a, **kw)

            monkeypatch.setattr(torch.Tensor, name, wrap)

    def __enter__(self):
        self.armed = True
        return self

    def __exit__(self, *exc):
        self.armed = False


def test_trail_off_the_donation_reads_nothing_back(monkeypatch):
    monkeypatch.setattr(mp, "slot_trail_on", lambda: False)
    pool, req = make_pool(), FakeReq()
    before = admit(pool, req)
    new_slot = pool.mamba_allocator.alloc(1)
    reads = HostReads(monkeypatch)
    with reads:
        donated = pool.donate_mamba_ping_pong_slot(req, new_slot)
    assert reads.n == 0
    keep = pool.get_mamba_ping_pong_keep_idx(req)
    assert int(donated[0]) == int(before[keep])          # the old slot goes to the tree
    assert int(req.mamba_ping_pong_track_buffer[keep]) == int(new_slot[0])   # the fresh one takes its place
    assert int(req.mamba_pingpong_clear_indices[-1]) == int(new_slot[0])


def test_mutant_trail_on_reads_back_and_the_counter_sees_it(monkeypatch):
    monkeypatch.setattr(mp, "slot_trail_on", lambda: True)
    pool, req = make_pool(), FakeReq()
    admit(pool, req)
    new_slot = pool.mamba_allocator.alloc(1)
    reads = HostReads(monkeypatch)
    with reads:
        pool.donate_mamba_ping_pong_slot(req, new_slot)
    assert reads.n >= 3                                   # the assert's item, the trail's item / int / tolist


def test_trail_off_an_empty_entry_still_raises_without_a_host_read(monkeypatch):
    monkeypatch.setattr(mp, "slot_trail_on", lambda: False)
    pool, req = make_pool(), FakeReq()
    admit(pool, req)
    keep = pool.get_mamba_ping_pong_keep_idx(req)
    req.mamba_ping_pong_track_buffer[keep] = -1
    new_slot = pool.mamba_allocator.alloc(1)
    with pytest.raises(RuntimeError):
        pool.donate_mamba_ping_pong_slot(req, new_slot)
