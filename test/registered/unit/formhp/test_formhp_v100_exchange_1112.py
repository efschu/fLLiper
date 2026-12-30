# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode R2 + R2b (decision 12.11., Ein Code): the V100 peer's endpoint comes from the SHARED builder (formhp_peer_graph.peer_endpoint) over a REAL
FormhpExchangeV2 / Bar1ExchangeTransport with the Bar1Like shim of the host window (layers/moe/formhp_v100_exchange) -- and it is BYTE-FOR-BYTE the endpoint the
V100's own copy built before.

Pinned (CPU, no card: a uint8 CPU tensor stands for the peer window, plain ints for the device pointers):
  * for several geometries (hidden size, top-k, decode partial 2 / 4 bytes, seat, layers per round) and both readback switches, ``V100Peer._endpoint`` (now
    the shared builder) equals the REFERENCE copy of the old body field by field, as bytes;
  * the readback word stays the V100's 1 / 0 (the shared builder would add FENCE_ONCE, default on, measured on the 3080s only): a named profile difference;
  * R2b: the exchange object is the real FormhpExchangeV2 (class pinned), its transport the real Bar1ExchangeTransport, its window the seat's own tensor, its counter
    base the boot's; the idempotent flag fill of the constructor writes the very words ``_init_window`` wrote;
  * the shim hands the host window's device pointer for the host rank only (any other rank / an unmapped window is a NAMED refusal) and its ``put`` lands bytes in
    the HOST window at the offset, refusing an overrun and a foreign destination by name;
  * the endpoint struct is the shared class (one copy of the layout).
MUTANTS (pytest.raises): the factory without its counter base -> the equivalence pin goes red; a shim ``put`` that ignores the offset -> the put pin goes red."""

from __future__ import annotations

import dataclasses
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

from flliper.srt import formhp_peer_graph as PG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_exchange as VX  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: E402


def _geo(hidden=2560, top_k=10, dpb=2, rows=8, sub=2048, lpr=48, peers=(1, 2, 3, 4)):
    g0 = FormhpExchangeGeometry(host_rank=0, peers=peers, hidden_size=hidden, top_k=top_k, dtype_bytes=2, max_decode_rows=rows,
                                prefill_sub_chunk_rows=sub, buffer_depth=2, layers_per_round=lpr, window_bytes=1 << 22,
                                prefill_partial_bytes=2, decode_partial_bytes=dpb, partial_slot_bytes=2)
    return dataclasses.replace(g0, window_bytes=int(max(g0.required_peer_window_bytes, g0.required_host_window_bytes)))


def _peer(g, rank, cb=0x1234):
    """The attributes ``V100Peer._endpoint`` reads (the real method is called on this stand-in): CPU uint8 tensors stand for the two windows, an int table for
    the device pointers, ``device_tensor`` is monkeypatched by the tests that put."""
    win_t = torch.zeros(g.window_bytes, dtype=torch.uint8)
    win = types.SimpleNamespace(dptr=0x7F0000100000, t=win_t)
    host_t = torch.zeros(g.window_bytes, dtype=torch.uint8)
    host = types.SimpleNamespace(dptr=0x7F0000900000, t=host_t)
    return types.SimpleNamespace(g=g, rank=rank, seat=g.seat_of(rank), win=win, host=host, cb=cb, v={"deadline_s": 3.5}, dev=torch.device("cpu"))


def _reference(self):
    """The body of ``V100Peer._endpoint`` BEFORE R2 (the V100's own copy of the arithmetic) -- the reference this test holds the shared builder to."""
    g, s = self.g, self.seat
    ep = PG.PeerEndpointC()
    ep.own_win, ep.host_win = self.win.t.data_ptr(), self.host.dptr
    ep.d_state = None
    ep.abort_mirror = None
    ep.trace = None
    ep.deadline_ns = int(self.v["deadline_s"] * 1e9)
    ep.layers_per_round, ep.max_uses_per_window = g.layers_per_round, g.max_uses_per_window
    ep.req_flag_off, ep.req_slot_off = g.peer_req_arrive_flag(0), g.peer_req_slot(0)
    ep.host_consumed_flag_off = g.host_req_consumed_flag(0)
    ep.host_part_flag_off = g.host_part_arrive_flag(s, 0)
    ep.host_part_slot_off = g.host_part_slot(s, 0)
    ep.counter_base, ep.hidden, ep.topk = self.cb, g.hidden_size, g.top_k
    import os

    ep.readback = 1 if os.environ.get("FLLIPER_V100_READBACK", "1") != "0" else 0
    ep.probe_mask, ep.seat = 255, s
    ep.part_bytes, ep.src_bf16 = g.decode_partial_bytes, 0
    return ep


@pytest.mark.parametrize("kw", [dict(), dict(hidden=64, top_k=2, rows=16, sub=16, lpr=4, dpb=4), dict(dpb=4, lpr=24),
                                dict(peers=(1, 2, 3, 4, 5), hidden=128, top_k=4)], ids=["nf", "tiny-fp32", "fp32-24", "five-seats"])
@pytest.mark.parametrize("rank_idx", [0, 1])
@pytest.mark.parametrize("readback", ["1", "0"])
def test_the_shared_builder_gives_exactly_the_endpoint_of_the_v100s_own_copy(monkeypatch, kw, rank_idx, readback):
    monkeypatch.setenv("FLLIPER_V100_READBACK", readback)
    g = _geo(**kw)
    rank = g.peers[-1 - rank_idx]
    me = _peer(g, rank)
    new = VP.V100Peer._endpoint(me)
    old = _reference(me)
    assert bytes(new) == bytes(old)
    assert int(new.readback) == int(readback)                                       # the V100's 1 / 0, not the shared word with FENCE_ONCE


def test_the_endpoint_struct_is_the_shared_class_and_not_a_second_copy():
    assert VP.PeerEndpointC is PG.PeerEndpointC


def _factory(g, rank=3, cb=7, host_dptr=0x1000, host_t=None, win=None, view=None):
    win = win if win is not None else torch.zeros(g.window_bytes, dtype=torch.uint8)
    host_t = host_t if host_t is not None else torch.zeros(g.window_bytes, dtype=torch.uint8)
    return VX.make_v100_exchange(g, rank, win, host_dptr, host_t, cb, view or (lambda p, n: None), torch.device("cpu")), win, host_t


def test_the_exchange_is_the_real_exchange_over_the_real_transport_with_the_shim():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_transport import Bar1ExchangeTransport

    g = _geo()
    ex, win, _ = _factory(g, 3, 7)
    assert type(ex) is FormhpExchangeV2 and type(ex.transport) is Bar1ExchangeTransport and isinstance(ex.transport.bar1, VX.V100Bar1Shim)
    assert ex.is_host is False and ex.exchange_mode == "put" and ex._counter_base == 7 and ex.rank == 3
    assert ex.window is win                                                     # the seat's OWN window, not a copy
    n = g.peer_flag_bytes // 4
    assert bool((win[: n * 4].view(torch.uint32) == 7).all())                   # the constructor's flag fill = the words _init_window wrote (idempotent)


def test_the_shim_hands_out_the_host_window_only_and_names_every_other_case():
    g = _geo()
    ex, _, _ = _factory(g, 3, 7)
    assert ex.transport.graph_window_ptr(g.host_rank) == 0x1000
    from flliper.srt.layers.moe.formhp_transport import FormhpTransportUnavailable

    with pytest.raises(FormhpTransportUnavailable, match="no mapped window of rank 2"):
        ex.transport.graph_window_ptr(2)
    ex0, _, _ = _factory(g, 3, 7, host_dptr=0)
    with pytest.raises(FormhpTransportUnavailable, match="no mapped window"):
        ex0.transport.graph_window_ptr(g.host_rank)
    with pytest.raises(VX.V100TransportError, match="host's window"):
        ex.transport.bar1.put(2, 1, 4, 0)


def test_a_put_lands_in_the_host_window_at_the_offset_and_refuses_an_overrun():
    g = _geo()
    src = torch.arange(32, dtype=torch.uint8)
    ex, _, host_t = _factory(g, 3, 7, view=lambda p, n: src[:n])
    ex.transport.stage(src[:32])
    ex.transport.put(g.host_rank, src.data_ptr(), 32, 64)
    assert bytes(host_t[64:96]) == bytes(src) and not bool(host_t[:64].any()) and not bool(host_t[96:128].any())
    with pytest.raises(VX.V100TransportError, match="overruns"):
        ex.transport.bar1.put(g.host_rank, src.data_ptr(), 32, int(host_t.numel()) - 8)


def test_mutant_a_factory_without_its_counter_base_is_red(monkeypatch):
    orig = VX.make_v100_exchange

    def broken(geometry, rank, window, host_dptr, host_t, counter_base, view_fn, device=None):
        return orig(geometry, rank, window, host_dptr, host_t, 0, view_fn, device)

    monkeypatch.setattr(VX, "make_v100_exchange", broken)
    with pytest.raises(AssertionError):
        test_the_shared_builder_gives_exactly_the_endpoint_of_the_v100s_own_copy(monkeypatch, dict(), 0, "1")


def test_mutant_a_shim_put_that_ignores_the_offset_is_red(monkeypatch):
    orig = VX.V100Bar1Shim.put

    def broken(self, dst, source_ptr, nbytes, offset=0, stream=None):
        return orig(self, dst, source_ptr, nbytes, 0, stream)

    monkeypatch.setattr(VX.V100Bar1Shim, "put", broken)
    with pytest.raises(AssertionError):
        test_a_put_lands_in_the_host_window_at_the_offset_and_refuses_an_overrun()
