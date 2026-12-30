# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbal-1026 R1/R2/R3 (P2P over BAR1 must be used in prefill).

R1 -- a 3080's prefill partial stays in its own BAR1 region (an out-slot of the pull area) and the 5090 READS it across the
switch; the arrival flag still lands in the host's window, the out-slot comes back through a consumed flag in the peer's window.
R2 -- the host puts a 3080's next request as soon as THAT 3080's partial of chunk - depth arrived (from its collect spin).
R3 -- the cold ring's prefetch keeps at most ``inflight_cap_experts`` queued while the partials still have to come in
(Basalt prefill.cpp :756-760 kPeerInFlight, MIT), refilled from the host's spin, deep once the window's partials are in.

Pinned here (CPU only, one file, plain pytest, never -n):
  * the pull area: the production geometry has 5 bf16 out-slots between the 3080's request slots and the control tail, the
    window does not grow, nothing overlaps; pull uses are strictly monotone per out-slot;
  * selection: a region with a read path passes the read-back byte check -> ``to_host=bar1 to_host_path=pull_bar1_read`` on
    the one FORMHP-TRANSPORT line and pull on every rank's transport; a corrupt read, a region without ``get`` and
    FLLIPER_FORMHP_TO_HOST_PULL=0 fall back to host_staged by name; the check slot is zero again afterwards;
  * end to end (three thread-ranks over the fake region): a prefill window with more chunks than out-slots sums exactly, its
    partials never touch the host's inbox slots (all pulled), a decode window still goes host-staged;
  * ``put_ready`` (R2) reads the peer's own arrival flag; the WP11 rig in pull mode with eager puts stays exact;
  * R3: a capped prefetch queues one wave, a capped pump adds none while it is in flight, the uncapped pump fills the ring, and
    the outputs stay exact; the env defaults.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import (
    HEADER_BYTES,
    FormhpExchangeGeometry,
    FormhpExchangeV2,
    seq_not_older,
)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import test_formhp_transport_select_wp11c as sel  # noqa: E402

H, K = sel.H, sel.K


# ---------------------------------------------------------------------------------------------------------------------
# the pull area
# ---------------------------------------------------------------------------------------------------------------------
def prod_geometry() -> FormhpExchangeGeometry:
    base = dict(host_rank=0, peers=(1, 2), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=48,
                prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=1, prefill_partial_bytes=2)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def test_the_production_window_holds_five_bf16_out_slots_without_growing():
    g = prod_geometry()
    assert g.pull_depth == 5 and g.pull_slot_bytes == HEADER_BYTES + 2048 * 2560 * 2
    assert g.pull_base >= g.required_peer_window_bytes  # behind the request slots
    end = g.peer_out_slot(g.pull_depth - 1) + g.pull_slot_bytes
    assert end <= max(g.required_host_window_bytes, g.required_peer_window_bytes) <= g.window_bytes
    assert g.peer_out_consumed_flag(g.pull_depth - 1) + 4 <= g.peer_out_slot(0)
    assert all(g.peer_out_slot(s) % 16 == 0 for s in range(g.pull_depth))
    # strictly increasing per out-slot across chunks and windows
    uses = [g.pull_use(r, l, k) for r in range(2) for l in range(3) for k in range(0, 12, g.pull_depth)]
    assert uses == sorted(uses) and len(set(uses)) == len(uses)
    assert g.is_prefill_window(2048, 2) and g.is_prefill_window(49, 1) and not g.is_prefill_window(48, 1)


# ---------------------------------------------------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------------------------------------------------
class ReadRegion(sel.FakeRegion):
    """The fake region with the aperture READ the real ``DirectedRegion.get`` does (from ``src``'s owned region)."""

    corrupt = False

    def get(self, src, offset, out_ptr, nbytes, stream=None):
        data = self.registry[src].tensor[offset: offset + nbytes].clone()
        if self.corrupt and nbytes == ft.CHECK_SLOT_BYTES:
            data[7] ^= 0xFF
        ctypes.memmove(out_ptr, data.data_ptr(), nbytes)
        self.log.append(("get", src, nbytes, offset))


def read_opener(registry, corrupt=False, cls=ReadRegion):
    def opener(cpu_group, device, sizes, edges, report):
        rank = int(threading.current_thread().name.removeprefix("rank"))
        r = cls(rank, sizes, registry)
        r.corrupt = corrupt
        return r

    return opener


def test_a_readable_region_gives_to_host_bar1_on_every_rank(tmp_path):
    reg = {}
    links, lines = sel.select_with(tmp_path, read_opener(reg))
    assert [l.to_host for l in links] == ["bar1"] * 3 and all(l.pull for l in links)
    assert len(lines) == 1 and "to_peers=bar1 to_host=bar1" in lines[0] and "to_host_path=pull_bar1_read" in lines[0]
    assert "chosen=bar1 " in lines[0]
    assert all(l.make(r).pull_partials for r, l in enumerate(links))
    assert torch.count_nonzero(reg[1].tensor[: ft.CHECK_SLOT_BYTES]) == 0  # the check slot is zero again
    assert [e[0] for e in reg[0].log].count("get") == 2  # one read-back per 3080


@pytest.mark.parametrize("case", ["corrupt", "no_get", "env_off"])
def test_the_pull_falls_back_to_host_staged_by_name(tmp_path, monkeypatch, case):
    reg = {}
    if case == "env_off":
        monkeypatch.setenv("FLLIPER_FORMHP_TO_HOST_PULL", "0")
    opener = read_opener(reg, corrupt=True) if case == "corrupt" else (
        sel.make_opener("ok", None, reg) if case == "no_get" else read_opener(reg))
    links, lines = sel.select_with(tmp_path, opener)
    assert [l.to_host for l in links] == ["host_staged"] * 3 and not any(l.pull for l in links)
    assert "to_peers=bar1 to_host=host_staged" in lines[0] and "to_host_path=host_staged_d2h_h2d" in lines[0]
    needle = {"corrupt": "bytes differ", "no_get": "no read path", "env_off": "FLLIPER_FORMHP_TO_HOST_PULL=0"}[case]
    assert needle in lines[0]
    assert not any(l.make(r).pull_partials for r, l in enumerate(links))


# ---------------------------------------------------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------------------------------------------------
def test_prefill_partials_are_pulled_exactly_and_never_touch_the_host_inbox(tmp_path):
    geo = sel.geometry()  # H=16, 8-row sub-chunks, fp32 partial slots
    P = geo.pull_depth
    assert P >= 1
    rows = 8 * (P + 3)  # more chunks than out-slots: the out-slot credit is exercised
    reg = {}
    h = torch.randn(rows, H).to(torch.bfloat16)
    ids = torch.randint(0, 12, (rows, K), dtype=torch.int32)
    w = torch.rand(rows, K)
    out, stats, inbox = {}, {}, {}

    def rank(rv):
        link = ft.select_exchange_link(rv, geo.window_bytes, group=object(), device=torch.device("cpu"),
                                       directory=str(tmp_path), bar1_opener=read_opener(reg), log=lambda s: None)
        ex = FormhpExchangeV2(link.make(rv.rank), geo, rv.rank, dtype=torch.bfloat16)
        assert ex.pull
        rv.barrier()
        for layer, n in ((1, rows), (2, 3)):  # a prefill window, then a decode window
            if rv.rank == 0:
                plan = ex.send_request(h[:n], ids[:n], w[:n], 0, layer) if n <= 8 else None
                if plan is None:
                    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

                    plan = plan_chunks(n, geo.prefill_sub_chunk_rows)
                    total = torch.zeros(n, H)
                    placed = 0
                    for k in range(plan.n_chunks):  # puts interleaved with the collects (one thread)
                        while placed < min(plan.n_chunks, k + geo.buffer_depth):
                            s = sum(plan.counts[:placed])
                            c = plan.counts[placed]
                            for peer in (1, 2):
                                ex.place_request_chunk(peer, h[s:s + c], ids[s:s + c], w[s:s + c], 0, layer, placed,
                                                       plan.n_chunks, deadline_s=20.0)
                            placed += 1
                        ex.collect_chunk(0, layer, k, plan, total, deadline_s=20.0)
                    out[layer] = total
                else:
                    out[layer] = ex.collect_partials(0, layer, torch.zeros(n, H), plan.n_chunks, deadline_s=20.0)
                stats[layer] = dict(ex.stats)
                if layer == 1:
                    inbox["before_decode"] = ex.window[geo.host_flag_bytes:].clone()
            else:
                k, n_chunks = 0, None
                while n_chunks is None or k < n_chunks:
                    gh, gi, gw, n_chunks = ex.await_request(0, layer, k, deadline_s=20.0)
                    ex.send_partial(torch.full((gh.shape[0], H), float(rv.rank) * (k + 1)), 0, layer, k, n_chunks,
                                    deadline_s=20.0)
                    k += 1

    sel.run_ranks(rank)
    n_chunks = rows // 8
    want = torch.cat([torch.full((8, H), 3.0 * (k + 1)) for k in range(n_chunks)])
    assert torch.equal(out[1], want)
    assert stats[1]["pulls"] == 2 * n_chunks  # every prefill partial of both 3080s was READ out of their regions
    assert torch.count_nonzero(inbox["before_decode"]) == 0  # ... and none was put into the host-staged inbox
    assert torch.equal(out[2], torch.full((3, H), 3.0))  # the decode window: host-staged, as before
    assert stats[2]["pulls"] == stats[1]["pulls"]


def test_put_ready_reads_that_peers_own_arrival_flag():
    fab = ft.InProcessFabric()
    geo = sel.geometry()
    ex = FormhpExchangeV2(ft.FabricTransport(fab, 0), geo, 0, dtype=torch.bfloat16)
    assert ex.put_ready(1, 0, 3, 0) and ex.put_ready(2, 0, 3, 1)  # the first depth chunks need no credit
    assert not ex.put_ready(1, 0, 3, 2) and not ex.put_ready(2, 0, 3, 2)
    use0 = ex._use(0, 3, 0)
    ex.window[geo.host_part_arrive_flag(0, 0): geo.host_part_arrive_flag(0, 0) + 4].view(torch.uint32).fill_(use0)
    assert ex.put_ready(1, 0, 3, 2) and not ex.put_ready(2, 0, 3, 2)  # peer 1's partial of chunk 0 is in, peer 2's is not
    assert seq_not_older(use0, use0)


def test_rig_in_pull_mode_with_eager_puts_stays_exact():
    import test_formhp_worker_forward_wp11 as wp11

    rig = wp11.Rig()
    try:
        assert rig.geo.pull_depth >= 1
        for ex in rig.ex.values():  # the fabric reads like the aperture; the group verdict set by hand on all three
            tr = ex.transport

            def get(src, offset, out, stream=None, tr=tr):
                flat = out.view(torch.uint8).reshape(-1)
                flat.copy_(tr.fabric.windows[src][offset: offset + flat.numel()])

            tr.get = get
            ex.pull = True
        assert rig.host.eager_puts_on
        rig.forward(12)
        rig.forward(40)  # 5 chunks of 8: eager puts and the out-slot credit both run
        rig.forward(3)   # decode: host-staged
        rig.close()
        assert rig.ex[0].stats["pulls"] >= 2 * (2 + 5)
    finally:
        rig.stop.set()
        for t in rig.threads:
            t.join(10.0)


# ---------------------------------------------------------------------------------------------------------------------
# R3: the capped ring
# ---------------------------------------------------------------------------------------------------------------------
def test_a_capped_prefetch_keeps_one_wave_in_flight_and_the_window_end_fills_the_ring(monkeypatch):
    # Package G (687bf5805, formhp-coldgroup-nvfp4-1104) defaulted the NVFP4 converter to the GROUPED form and pinned the wave-structure tests of
    # test_formhp_pfbw_1026 / coldh2d to the wave form (A/B off) -- this test was missed. Its subject is the ring's WAVES (one wave of 2 in flight,
    # the groups the pump queues), so it pins the same: FLLIPER_FORMHP_COLD_GROUPED_NVFP4=0. The result is compared within a tolerance (float32
    # accumulation order, the grouped form sums in another order: 7.6e-6 on values of 88), not bit for bit.
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    import test_formhp_pfbw_1026 as pfbw

    p1, arenas, cs = pfbw._cs()
    _p, _a, ref = pfbw._cs(prefetch=False)
    live = {l: list(range(p1.E)) for l in arenas}
    cs.live_rows = lambda layer: live[layer]
    ref.live_rows = cs.live_rows
    cs.inflight_cap_experts = 2  # one wave of 2
    # CPU copies retire at once; count every queued prefetch as still on the copy engine (what the cap guards against)
    monkeypatch.setattr(cs, "_inflight_waves", lambda: sum(len(v) for v in cs._ahead.values()))
    h, slots, w = p1.window(20)
    got = cs(0, h, slots, w)
    torch.testing.assert_close(got, ref(0, h, slots, w), rtol=1e-5, atol=1e-4)
    assert sum(len(v) for v in cs._ahead.values()) == 1 and cs.stats["prefetch_capped"] >= 1
    assert cs.pump(capped=True) == 0  # the one wave is still in flight
    assert cs.pump(capped=False) == 5  # the partials are in: deep (6 groups)
    assert len(cs._ahead[1]) == 5 and len(cs._ahead[2]) == 1
    for layer in (1, 2, 3):
        h, slots, w = p1.window(20 + layer)
        torch.testing.assert_close(cs(layer, h, slots, w), ref(layer, h, slots, w), rtol=1e-5, atol=1e-4)
        cs.pump(capped=False)
    assert cs.stats["pumped_waves"] >= 5
    cs.end_round()
    assert cs.pump() == 0  # no round: nothing to pump


def test_env_defaults(monkeypatch):
    from flliper.srt.environ import envs

    for k in ("FLLIPER_FORMHP_TO_HOST_PULL", "FLLIPER_FORMHP_EAGER_PUTS", "FLLIPER_FORMHP_COLD_STREAM_INFLIGHT"):
        monkeypatch.delenv(k, raising=False)
    assert envs.FLLIPER_FORMHP_TO_HOST_PULL.get() is True and envs.FLLIPER_FORMHP_EAGER_PUTS.get() is True
    assert envs.FLLIPER_FORMHP_COLD_STREAM_INFLIGHT.get() == 16


# ---------------------------------------------------------------------------------------------------------------------
# arrival-order collect (the 3080s at ~50 % each -- one served after the other)
# ---------------------------------------------------------------------------------------------------------------------
def _three(geo=None):
    geo = geo or sel.geometry()
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}
    for ex in exs.values():
        ex.pull = True
    return geo, exs


def _collect(arrival, first_seat, seed=5):
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    geo, exs = _three()
    host = exs[0]
    host.arrival_order = arrival
    g = torch.Generator().manual_seed(seed)
    parts = {r: torch.randn(8, H, generator=g) * 1e3 for r in (1, 2)}
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)  # a prefill window: 2 chunks of 8
    first, second = (1, 2) if first_seat == 0 else (2, 1)
    exs[first].send_partial(parts[first], 0, 2, 0, plan.n_chunks)
    seen = {}

    def idle():
        if "late" not in seen:
            ps = 0 % geo.pull_depth
            off = geo.peer_out_consumed_flag(ps)
            seen["first_consumed"] = int(exs[first].window[off: off + 4].view(torch.uint32).item())
            seen["late"] = True
            exs[second].send_partial(parts[second], 0, 2, 0, plan.n_chunks)

    host.idle = idle
    total = torch.full((16, H), 0.5)
    if arrival:
        host.collect_chunk(0, 2, 0, plan, total, deadline_s=5.0)
    else:
        exs[second].send_partial(parts[second], 0, 2, 0, plan.n_chunks)
        host.collect_chunk(0, 2, 0, plan, total, deadline_s=5.0)
    return host, total, seen, parts, geo


@pytest.mark.parametrize("first_seat", [0, 1])
def test_the_first_3080_in_is_pulled_and_released_before_the_other_arrives(first_seat):
    host, total, seen, parts, geo = _collect(True, first_seat)
    want_use = host._pull_use(0, 2, 0)
    assert seen["first_consumed"] == want_use  # its out-slot was handed back while the other 3080 was still computing
    assert host.stats["arrival_collects"] == 1 and host.stats["pulls"] == 2
    assert host.stats.get("out_of_seat_order", 0) == (1 if first_seat == 1 else 0)
    # bit for bit the serial path's sum (adds in seat order)
    _h2, ref, _s, _p, _g = _collect(False, first_seat)
    assert torch.equal(total, ref)
    exp = torch.full((8, H), 0.5)
    exp += parts[1].to(torch.float32)
    exp += parts[2].to(torch.float32)
    assert torch.equal(total[:8], exp) and torch.equal(total[8:], torch.full((8, H), 0.5))


def test_a_silent_3080_is_named_by_the_deadline():
    from flliper.srt.layers.moe.formhp_exchange import FormhpPeerDeadline, plan_chunks

    geo, exs = _three()
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    exs[1].send_partial(torch.ones(8, H), 0, 2, 0, plan.n_chunks)
    with pytest.raises(FormhpPeerDeadline) as ei:
        exs[0].collect_chunk(0, 2, 0, plan, torch.zeros(16, H), deadline_s=0.05)
    assert "peers [2]" in str(ei.value)


def test_pfpy_line_carries_per_seat_spin_pull_and_the_overlap():
    from flliper.srt.formhp_pfpy import HOST_SECTIONS, PfPyClock
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    geo, exs = _three()
    lines = []
    pf = PfPyClock(0, "host", HOST_SECTIONS, emit=lines.append)
    pf.begin(0, 16)
    exs[0].pfpy = pf
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    for r in (1, 2):
        exs[r].send_partial(torch.ones(8, H), 0, 2, 0, plan.n_chunks)
    exs[0].collect_chunk(0, 2, 0, plan, torch.zeros(16, H), deadline_s=5.0)
    pf.end()
    assert "seat0=spin:" in lines[0] and "seat1=spin:" in lines[0] and ",pull:" in lines[0] and "pull_overlap_ms=" in lines[0]


def test_the_switches_default_on(monkeypatch):
    from flliper.srt.environ import envs

    for k in ("FLLIPER_FORMHP_COLLECT_ARRIVAL", "FLLIPER_FORMHP_PER_PEER_PUT_STREAMS"):
        monkeypatch.delenv(k, raising=False)
    assert envs.FLLIPER_FORMHP_COLLECT_ARRIVAL.get() is True and envs.FLLIPER_FORMHP_PER_PEER_PUT_STREAMS.get() is True
    geo, exs = _three()
    assert exs[0].arrival_order is True
    monkeypatch.setenv("FLLIPER_FORMHP_COLLECT_ARRIVAL", "0")
    _g, exs2 = _three()
    assert exs2[0].arrival_order is False
