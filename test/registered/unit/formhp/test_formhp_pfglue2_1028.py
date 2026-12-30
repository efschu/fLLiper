# SPDX-License-Identifier: Apache-2.0
"""formhp-pfglue2-1028: the rest of P6/P5's per-call Python on the prefill put / flag / unpack path.

Desk measurement (sim region, CPU build): put_parts 15.8 us, set_flag 4.8 us a call, ~5.5 us of each in two
``formhp_pfcpp.enabled()`` reads through the environ registry; ``_pf_target`` rebuilt the destination (torch.device, region
lookup) on every put / flag; the peer's ``_unpack`` cloned h, ids and weights separately (three copy kernels + Python).
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_exchange_1025 as wp4  # noqa: E402
import test_formhp_pfcpp_1026 as T  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp as PC  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _lib():
    PC.prepare(("cpu",), wait=True)


def test_enabled_reads_the_registry_once_per_process(monkeypatch):
    from flliper.srt.environ import envs

    calls = []
    real = envs.FLLIPER_FORMHP_PF_CPP.get
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PF_CPP, "get", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "1")
    PC.reset_for_tests()
    assert all(PC.enabled() for _ in range(20))
    assert len(calls) == 1
    # formhp-pfcppenv-1105: a boot switch, decided once per process -- only reset_for_tests reads it again
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "0")
    assert PC.enabled() and len(calls) == 1
    PC.reset_for_tests()
    assert not PC.enabled() and len(calls) == 2


def test_pf_target_resolves_the_destination_once(monkeypatch):
    c, rc = T._bar1(True)
    looks = []
    peers = rc.peers

    class Counting(dict):
        def get(self, k, d=None):
            looks.append(k)
            return dict.get(self, k, d)

    rc.peers = Counting(peers)
    h = torch.zeros((3, 16), dtype=torch.bfloat16)
    for i in range(5):
        assert c.put_parts(2, 0, (i, 0, 1, 3), (h,), flag=(2048, i))
        c.set_flag(2, 2052, i)
    assert looks == [2]
    rc.closed = True  # a closed region is looked at again (and declines)
    assert not c.put_parts(2, 0, (9, 0, 1, 3), (h,))


def test_unpack_copies_the_slot_once_and_owns_its_bytes():
    geo = wp4._geo()
    _, _, ex = wp4._make(geo, "put")
    peer = ex[wp4.P1]
    h, ids, w = wp4._request(rows=5)
    base = geo.peer_req_slot(0)
    payload = peer._pack(1, 0, 1, (h, ids, w))
    peer.window[base : base + payload.numel()] = payload
    hh, ii, ww = peer._unpack(base, 5)
    assert torch.equal(hh, h) and torch.equal(ii, ids) and torch.equal(ww, w)
    ptr = hh.untyped_storage().data_ptr()
    assert ii.untyped_storage().data_ptr() == ptr and ww.untyped_storage().data_ptr() == ptr   # one copy
    assert ptr != peer.window.untyped_storage().data_ptr()                                     # not a view of the slot
    peer.window[base : base + payload.numel()] = 0
    assert torch.equal(hh, h) and torch.equal(ii, ids) and torch.equal(ww, w)


def test_a_rebound_region_is_resolved_again():
    c, rc = T._bar1(True)
    h = torch.zeros((3, 16), dtype=torch.bfloat16)
    assert c.put_parts(2, 0, (1, 0, 1, 3), (h,))
    rc.peers = {}  # the region re-bound (closed then re-opened without that edge)
    assert not c.put_parts(2, 0, (2, 0, 1, 3), (h,))
