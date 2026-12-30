# SPDX-License-Identifier: Apache-2.0
"""formhp-push-1026 (H1): 3080 -> 5090 by POSTED BAR1 WRITES into a region the 5090 owns.

The old blocker (TO_HOST_BAR1_BLOCKER) came from a static-window probe without a dma-buf importer; barlink's dma-buf path
writes 3080 -> 5090 (BYTE_BELEG_DMABUF bad_bytes = 0, pdflip lane p1 16-19 GB/s). Pinned here (CPU only, fake regions):
selection by the host-owned region's byte check (push_bar1_write), the named fallbacks (pull, env off), and three
thread-ranks pushing prefill + decode partials into the host's own region exactly, with no read across the link.
"""

from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import test_formhp_pfp2p_1026 as pf  # noqa: E402
import test_formhp_transport_select_wp11c as sel  # noqa: E402

H, K = sel.H, sel.K
read_opener = pf.read_opener


# ---------------------------------------------------------------------------------------------------------------------
# formhp-push-1026 (H1): peer -> host by POSTED WRITES into a region owned by the 5090
# ---------------------------------------------------------------------------------------------------------------------
def up_opener(registry, behaviour="ok"):
    def opener(cpu_group, device, sizes, edges, report):
        if behaviour == "none":
            report.update(stage="byte_check", reason="rank 1 -> rank 0: 9 of 65536 bytes differ (PAT)")
            return None
        rank = int(threading.current_thread().name.removeprefix("rank"))
        assert sizes[0] > 0 and sizes[1] == sizes[2] == 0 and sorted(edges) == [(1, 0), (2, 0)]
        return sel.FakeRegion(rank, sizes, registry)

    return opener


def select_push(tmp_path, reg, up_reg, behaviour="ok"):
    lines = []

    def rank(rv):
        return ft.select_exchange_link(rv, sel.geometry().window_bytes, group=object(), device=torch.device("cpu"),
                                       directory=str(tmp_path), bar1_opener=read_opener(reg),
                                       bar1_up_opener=up_opener(up_reg, behaviour), log=lines.append)

    return sel.run_ranks(rank), lines


def test_a_host_owned_region_gives_push_bar1_write(tmp_path):
    reg, up = {}, {}
    links, lines = select_push(tmp_path, reg, up)
    assert all(l.push and not l.pull and l.to_host == "bar1" for l in links)
    assert len(lines) == 1 and "to_host=bar1" in lines[0] and "to_host_path=push_bar1_write" in lines[0]
    t0, t1 = links[0].make(0), links[1].make(1)
    assert isinstance(t0.own, ft.Bar1ExchangeTransport) and t0.local_window(64).data_ptr() == up[0].tensor.data_ptr()
    assert isinstance(t1.routes[0], ft.Bar1ExchangeTransport) and not t1.pull_partials


def test_push_falls_back_to_the_pull_by_name(tmp_path):
    reg, up = {}, {}
    links, lines = select_push(tmp_path, reg, up, behaviour="none")
    assert all(not l.push and l.pull for l in links)
    assert "to_host_path=pull_bar1_read" in lines[0] and "PAT" in lines[0] and "to_host push:" in lines[0]


def test_push_env_off(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_TO_HOST_PUSH", "0")
    reg, up = {}, {}
    links, lines = select_push(tmp_path, reg, up)
    assert all(not l.push for l in links) and "FLLIPER_FORMHP_TO_HOST_PUSH=0" in lines[0]


def test_partials_are_pushed_into_the_host_region_exactly(tmp_path):
    """Three thread-ranks: the 3080s' partials (prefill + decode) land by posted writes in the 5090's own region; the host
    spins on its own region, reads nothing across the link (no ``get``), and the sums are exact."""
    geo = sel.geometry()
    reg, up = {}, {}
    rows = 8 * 4
    h = torch.randn(rows, H).to(torch.bfloat16)
    ids = torch.randint(0, 12, (rows, K), dtype=torch.int32)
    w = torch.rand(rows, K)
    out = {}

    def rank(rv):
        link = ft.select_exchange_link(rv, geo.window_bytes, group=object(), device=torch.device("cpu"),
                                       directory=str(tmp_path), bar1_opener=read_opener(reg),
                                       bar1_up_opener=up_opener(up), log=lambda s: None)
        assert link.push
        ex = FormhpExchangeV2(link.make(rv.rank), geo, rv.rank, dtype=torch.bfloat16)
        assert not ex.pull
        rv.barrier()
        for layer, n in ((1, rows), (2, 3)):
            if rv.rank == 0:
                from flliper.srt.layers.moe.formhp_exchange import plan_chunks

                if n <= 8:
                    ex.send_request(h[:n], ids[:n], w[:n], 0, layer)
                    out[layer] = ex.collect_partials(0, layer, torch.zeros(n, H), 1, deadline_s=20.0)
                    continue
                plan = plan_chunks(n, geo.prefill_sub_chunk_rows)
                total = torch.zeros(n, H)
                placed = 0
                for k in range(plan.n_chunks):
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
                k, n_chunks = 0, None
                while n_chunks is None or k < n_chunks:
                    gh, gi, gw, n_chunks = ex.await_request(0, layer, k, deadline_s=20.0)
                    ex.send_partial(torch.full((gh.shape[0], H), float(rv.rank) * (k + 1)), 0, layer, k, n_chunks,
                                    deadline_s=20.0)
                    k += 1

    sel.run_ranks(rank)
    want = torch.cat([torch.full((8, H), 3.0 * (k + 1)) for k in range(4)])
    assert torch.equal(out[1], want) and torch.equal(out[2], torch.full((3, H), 3.0))
    assert not any(e[0] == "get" for e in reg[0].log)  # the host read nothing across the link
    assert any(e[0] == "put" and e[1] == 0 for p in (1, 2) for e in up[p].log)  # the 3080s wrote into the host region
    assert any(e[0] == "fence" for p in (1, 2) for e in up[p].log)  # a fence in front of their flags


# ---------------------------------------------------------------------------------------------------------------------
# formb64 (7074378b0): both 3080s died in their first torch.zeros of init_cuda_graphs with a PENDING 'CUDA error: resource
# already mapped' after the push regions opened -- each 3080 had mapped TWO 5090 regions ('formhp-exchange-up' and
# 'formhp-swap-up'). Fix: ONE host-owned region (the swap UP zone is its tail), and every region phase checks for a pending
# CUDA error and names it with region + phase instead of handing it on to the next allocation.
# ---------------------------------------------------------------------------------------------------------------------
class MapLedger:
    """Fake driver: per process (thread rank) the destination ranks it has mapped; mapping the same destination's memory
    a second time leaves a PENDING 'already mapped' error, which the next allocation of that process raises (the formb64
    signature)."""

    def __init__(self):
        self.maps = {}
        self.pending = {}

    def bind(self, rank, dst):
        n = self.maps.setdefault((rank, dst), 0)
        self.maps[(rank, dst)] = n + 1
        if n >= 1:
            self.pending[rank] = "resource already mapped"

    def allocate(self, rank):
        err = self.pending.pop(rank, None)
        if err:
            raise RuntimeError(f"CUDA error: {err}")


def ledger_opener(ledger, registry):
    def opener(cpu_group, device, sizes, edges, report):
        rank = int(threading.current_thread().name.removeprefix("rank"))
        for src, dst in edges:
            if src == rank:
                ledger.bind(rank, dst)
        return sel.FakeRegion(rank, sizes, registry)

    return opener


def test_old_sequence_two_up_regions_then_an_allocation_trips_the_fake_driver():
    """The fake reproduces formb64: open 'formhp-exchange-up', then 'formhp-swap-up' (both owned by the 5090), then the
    first allocation of the 3080 process raises 'resource already mapped'."""
    ledger, reg = MapLedger(), {}
    op = ledger_opener(ledger, reg)
    errs = {}

    def rank(rv):
        r = rv.rank
        threading.current_thread().name = f"rank{r}"
        op(None, None, [100, 0, 0], [(1, 0), (2, 0)], {})  # exchange-up
        op(None, None, [100, 0, 0], [(1, 0), (2, 0)], {})  # swap-up (the old second region)
        try:
            ledger.allocate(r)
        except RuntimeError as e:
            errs[r] = str(e)

    sel.run_ranks(rank)
    assert errs == {1: "CUDA error: resource already mapped", 2: "CUDA error: resource already mapped"}


def test_one_host_owned_region_carries_the_swap_zone_and_each_3080_maps_the_5090_once(tmp_path):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ledger, reg, up = MapLedger(), {}, {}
    geo = sel.geometry()
    codec = sc.MarlinPayloadCodec({"w13": ((64,), torch.uint8), "w2": ((32,), torch.uint8), "s13": ((8,), torch.uint8),
                                   "s2": ((4,), torch.uint8), "gs13": ((1,), torch.bfloat16), "gs2": ((1,), torch.bfloat16)})
    zone = sc.SwapBar1Lanes.up_zone_bytes(codec, 4)
    out = {}

    def rank(rv):
        link = ft.select_exchange_link(rv, geo.window_bytes, group=object(), device=torch.device("cpu"),
                                       directory=str(tmp_path), bar1_opener=read_opener(reg),
                                       bar1_up_opener=ledger_opener(ledger, up), up_extra_bytes=zone, log=lambda s: None)
        assert link.push and link.up_extra_offset == ft.up_extra_offset_of(geo.window_bytes)
        lanes = sc.SwapBar1Lanes(codec, 4, world=3)
        sc.attach_shared_up(lanes, link.up_region, link.up_extra_offset, rank=rv.rank, host_rank=0, stream=lambda: 0)
        assert lanes.push_up and lanes.up_why == ""
        ledger.allocate(rv.rank)  # nothing pending: each 3080 mapped the 5090 once
        out[rv.rank] = (link, lanes)
        return link

    sel.run_ranks(rank)
    assert ledger.maps == {(1, 0): 1, (2, 0): 1}
    host_region = up[0]
    assert host_region.tensor.numel() == ft.up_extra_offset_of(geo.window_bytes) + zone
    # a 3080 writes one UP slot into the zone; it lands behind the exchange window, the inbox stays untouched
    lanes1 = out[1][1]
    rows = torch.arange(lanes1.stride, dtype=torch.int64).remainder(251).to(torch.uint8)
    lanes1.up_put(1, lanes1.up_offset(1, 2), rows)
    off = out[1][0].up_extra_offset + (1 * 4 + 2) * lanes1.stride
    assert torch.equal(host_region.tensor[off:off + lanes1.stride], rows)
    assert torch.count_nonzero(host_region.tensor[:geo.window_bytes]) == 0
    assert out[0][1].up_own() is host_region.tensor  # the host lands from its own region


def test_a_pending_cuda_error_is_named_and_consumed():
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    class Rt:
        def __init__(self):
            self.err = 208

        def cudaPeekAtLastError(self):
            return self.err

        def cudaGetLastError(self):
            e, self.err = self.err, 0
            return e

    class C:
        rt = Rt()

    got = ur.pending_cuda_error(C(), None)
    assert "208" in got and "cudaErrorAlreadyMapped" in got
    assert C.rt.err == 0 and ur.pending_cuda_error(C(), None) == ""  # consumed: it cannot reach the next allocation


def test_attach_shared_up_without_a_region_keeps_the_read_path():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    codec = sc.MarlinPayloadCodec({"w13": ((64,), torch.uint8), "w2": ((32,), torch.uint8), "s13": ((8,), torch.uint8),
                                   "s2": ((4,), torch.uint8), "gs13": ((1,), torch.bfloat16), "gs2": ((1,), torch.bfloat16)})
    lanes = sc.SwapBar1Lanes(codec, 4)
    sc.attach_shared_up(lanes, None, 0, rank=1)
    assert not lanes.push_up and "no host-owned exchange region" in lanes.up_why


# ---------------------------------------------------------------------------------------------------------------------
# formb65 (24dbe584a, one host region): the 3080s died the same way -- a 208 left pending AFTER the region opens and
# BEFORE the eager runners. The formb64 check could not see it: it peeked barlink's own CDLL("libcudart.so") and
# torch.cuda.cudart() (no cudaPeekAtLastError). Now every loaded libcudart is peeked at named checkpoints, the last one
# right before the eager runners; the push is dropped BY VOTE when a rank has a pending error right after the region opened.
# ---------------------------------------------------------------------------------------------------------------------
class FakeCudart:
    """One libcudart instance with a per-process pending error (peek / get), and an allocation that raises it."""

    def __init__(self):
        self.err = 0

    def cudaPeekAtLastError(self):
        return self.err

    def cudaGetLastError(self):
        e, self.err = self.err, 0
        return e

    def allocate(self):
        if self.err:
            raise RuntimeError("CUDA error: resource already mapped")


def test_the_formb65_sequence_is_named_at_the_checkpoint_and_the_allocation_survives():
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    torch_rt, barlink_rt = FakeCudart(), FakeCudart()  # two instances: the formb64 check only saw the second one
    logs = []
    log = lambda fmt, *a: logs.append(fmt % a)
    steps = ["construct: after select_exchange_link", "construct: after the swap mailbox + open_swap_bar1 + attach_shared_up",
             "construct: after construct_rank (exchange, transports, peer graph capture)",
             "model_runner.init_cuda_graphs: after _run_formhp_construct, before the eager runners"]
    named = {}
    for i, step in enumerate(steps):
        if i == 2:
            torch_rt.err = 208  # some call of the peer graph / transport build leaves 208 pending in torch's instance
        if i == 2:  # the formb64 check (barlink's instance only) sees nothing of it
            assert barlink_rt.cudaPeekAtLastError() == 0
        named[step] = ur.checkpoint(step, rts=[barlink_rt, torch_rt], log=log)
    assert named[steps[2]].startswith("208 (cudaErrorAlreadyMapped)") and not named[steps[3]]
    assert any("step=construct: after construct_rank" in l and "208" in l for l in logs)
    torch_rt.allocate()  # consumed: register_slot's torch.zeros would no longer die


def test_a_pending_error_after_the_up_region_opened_drops_the_push_by_vote(tmp_path, monkeypatch):
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    def fake_checkpoint(step, *, device=None, rts=None, log=None):
        r = int(threading.current_thread().name.removeprefix("rank"))
        return "208 (cudaErrorAlreadyMapped)" if r == 2 else ""

    monkeypatch.setattr(ur, "checkpoint", fake_checkpoint)
    reg, up = {}, {}
    links, lines = select_push(tmp_path, reg, up)
    assert all(not l.push and l.pull for l in links)  # every rank, the same verdict
    assert "after the peer -> host region opened: rank 2: 208" in lines[0]
    assert "to_host_path=pull_bar1_read" in lines[0]
    assert all(r.closed for r in up.values())  # the region was closed on every rank


def test_loaded_cudarts_reads_the_process_maps():
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    got = ur.loaded_cudarts()
    assert isinstance(got, list)
    assert ur.checkpoint("test: clean", rts=[]) == ""


# ---------------------------------------------------------------------------------------------------------------------
# formb67 (no FORMHP-CUDA-PENDING line at all): the first torch.zeros of init_cuda_graphs ITSELF got 208 on both 3080s.
# torch allocates through the torch_memory_saver preload, cuMemAddressReserve(addr=0) + cuMemMap (pdflip/tms_csrc/
# core.cpp:160-161). Class pinned here: an allocation AFTER the region mapped the 5090's BAR1 collides with that mapping,
# because the VA allocator hands out a range the IO registration already occupies. Fix: shadow_reserve claims the range
# (kept until the region closes), va_probe reserves + maps like the allocator right after the open, a collision / 208 on
# ANY rank closes the region and falls back to the pull by name, group-consistent.
# ---------------------------------------------------------------------------------------------------------------------
GRAN = 2 << 20


class FakeVaDriver:
    """Fake CUDA driver of ONE process: a bump VA allocator that does NOT know the IO registrations (``io``), and a map
    table; cuMemMap onto a range an IO registration occupies raises 208 like the real one (CUDA_ERROR_ALREADY_MAPPED).
    ``knows_io=True`` = a driver whose allocator does know them (the reserve then never lands there)."""

    def __init__(self, base, io, knows_io=False):
        self.next = base
        self.io = list(io)
        self.knows_io = knows_io
        self.reserved = []          # (lo, size)
        self.mapped = []            # (lo, size)
        self.drv = self

    def granularity(self, ordinal):
        return GRAN

    def _prop(self, ordinal):
        import ctypes

        return ctypes.c_int(0)

    def _busy(self, lo, size):
        spans = self.reserved + self.mapped + (self.io if self.knows_io else [])
        return any(lo < a + n and a < lo + size for a, n in spans)

    def reserve(self, size, addr=0):
        if addr and not self._busy(addr, size):
            self.reserved.append((addr, size))
            return addr
        lo = self.next
        while self._busy(lo, size):
            lo += GRAN
        self.next = lo + size
        self.reserved.append((lo, size))
        return lo

    def _d(self, name, *args):
        if name == "cuMemAddressReserve":
            out, size, _align, addr, _flags = args
            out._obj.value = self.reserve(size.value, addr.value)
        elif name == "cuMemCreate":
            args[0]._obj.value = 1
        elif name == "cuMemMap":
            at, size = args[0].value, args[1].value
            if any(at < a + n and a < at + size for a, n in self.io + self.mapped):
                raise RuntimeError("cuMemMap: CUDA_ERROR_ALREADY_MAPPED (208)")
            self.mapped.append((at, size))
        else:
            raise AssertionError(name)

    def cuMemUnmap(self, at, size):
        self.mapped.remove((at.value, size.value))

    def cuMemRelease(self, h):
        pass

    def cuMemAddressFree(self, lo, size):
        self.reserved.remove((lo.value, size.value))

    def tms_malloc(self, size):
        """torch_memory_saver's malloc (core.cpp:160-161): reserve with addr=0, then map."""
        import ctypes

        d = ctypes.c_ulonglong(0)
        self._d("cuMemAddressReserve", ctypes.byref(d), ctypes.c_size_t(size), ctypes.c_size_t(0),
                ctypes.c_ulonglong(0), ctypes.c_ulonglong(0))
        self._d("cuMemMap", ctypes.c_ulonglong(d.value), ctypes.c_size_t(size), ctypes.c_size_t(0), 1,
                ctypes.c_ulonglong(0))
        return d.value


class IoMapping:
    """barlink_bar1.Mapping's address fields: the registration starts at ``reg_address`` (host VA), the region ``lead``
    bytes into it, ``dev_ptr`` is this card's device pointer to the region."""

    def __init__(self, dev_ptr, length, lead=4096):
        self.dev_ptr, self.length = dev_ptr, length
        self.reg_address, self.host_address = 0x7F0000000000, 0x7F0000000000 + lead


BASE = 0x7000_0000_0000


def va_region(drv, mappings):
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    return ur.DirectedRegion(name="formhp-exchange-up", sizes=(1, 0, 0), edges=((1, 0),), rank=1,
                             device=torch.device("cpu"), own=(0, 0, 0), peers=mappings, tensor=None, dmabuf_fd=-1,
                             foreign_fds=[], cuda=drv)


def test_formb67_class_an_allocation_after_the_bar1_map_collides_in_the_fake_driver():
    """The fake reproduces formb67: the IO registration sits where the allocator's next reserve goes -> the very next
    reserve + map (the torch allocation) gets 208, with no error pending before it."""
    io = IoMapping(BASE + 4096, 64 << 20)
    drv = FakeVaDriver(BASE, [(BASE, (64 << 20) + 4096)])
    try:
        drv.tms_malloc(32 << 20)
        raise AssertionError("expected 208")
    except RuntimeError as e:
        assert "208" in str(e)
    assert io.dev_ptr - (io.host_address - io.reg_address) == BASE


def test_va_probe_names_the_collision_and_shadow_reserve_removes_it():
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    span = (64 << 20) + 4096
    drv = FakeVaDriver(BASE, [(BASE, span)])
    region = va_region(drv, {0: IoMapping(BASE + 4096, 64 << 20)})
    err, info = ur.va_probe(region)
    assert "VA collision" in err and "formhp-exchange-up" in err and "dev[0x700000000000," in info
    assert drv.reserved == [] and drv.mapped == []  # the probe leaves nothing behind

    shadow = ur.shadow_reserve(region)
    assert "was FREE to the VA allocator although mapped -> claimed" in shadow
    assert region.va_shadow == [(BASE, -(-span // GRAN) * GRAN)]
    err, info = ur.va_probe(region)
    assert err == "", err  # the allocator now steps over the claimed range
    ptr = drv.tms_malloc(32 << 20)  # and torch's allocation lands clean
    assert ptr >= BASE + region.va_shadow[0][1]
    region.close()
    assert region.va_shadow == [] and (BASE, -(-span // GRAN) * GRAN) not in drv.reserved  # the claim ends with the region


def test_shadow_reserve_frees_at_once_when_the_allocator_knows_the_mapping():
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    drv = FakeVaDriver(BASE, [(BASE, (64 << 20) + 4096)], knows_io=True)
    region = va_region(drv, {0: IoMapping(BASE + 4096, 64 << 20)})
    assert "it knows the mapping" in ur.shadow_reserve(region)
    assert region.va_shadow == [] and drv.reserved == []
    assert ur.va_probe(region)[0] == ""


def va_up_opener(registry, drivers):
    """up_opener whose regions carry a FakeVaDriver + one foreign BAR1 mapping on every peer (the 3080s)."""

    def opener(cpu_group, device, sizes, edges, report):
        rank = int(threading.current_thread().name.removeprefix("rank"))
        r = sel.FakeRegion(rank, sizes, registry)
        r.device, r.name, r.va_shadow = torch.device("cpu"), "formhp-exchange-up", []
        if rank in drivers:
            r.cuda, r.peers = drivers[rank], {0: IoMapping(BASE + 4096, 64 << 20)}
        return r

    return opener


def select_va(tmp_path, drivers):
    reg, up, lines = {}, {}, []

    def rank(rv):
        return ft.select_exchange_link(rv, sel.geometry().window_bytes, group=object(), device=torch.device("cpu"),
                                       directory=str(tmp_path), bar1_opener=read_opener(reg),
                                       bar1_up_opener=va_up_opener(up, drivers), log=lines.append)

    return sel.run_ranks(rank), lines, up


def test_the_shadow_claim_keeps_the_push_when_the_allocator_did_not_know_the_mapping(tmp_path):
    span = (64 << 20) + 4096
    drivers = {r: FakeVaDriver(BASE, [(BASE, span)]) for r in (1, 2)}
    links, lines, up = select_va(tmp_path, drivers)
    assert all(l.push for l in links), lines
    assert all(len(d.reserved) == 1 for d in drivers.values())  # the shadow claim stays while the region lives
    for d in drivers.values():
        d.tms_malloc(32 << 20)  # torch's next allocation lands clean


def test_a_208_that_survives_the_shadow_drops_the_push_by_vote_and_falls_back_to_pull(tmp_path):
    """rank 2's driver maps NOTHING (every cuMemMap 208): the probe names it, every rank closes the region and takes the
    pull by name -- one verdict for the group, never a death in register_slot."""

    class Always208(FakeVaDriver):
        def _d(self, name, *args):
            if name == "cuMemMap":
                raise RuntimeError("cuMemMap: CUDA_ERROR_ALREADY_MAPPED (208)")
            return super()._d(name, *args)

    span = (64 << 20) + 4096
    drivers = {1: FakeVaDriver(BASE, [(BASE, span)]), 2: Always208(BASE, [(BASE, span)])}
    links, lines, up = select_va(tmp_path, drivers)
    assert all(not l.push and l.pull for l in links)
    assert "VA probe failure after the peer -> host region opened: rank 2: cuMemMap of a granule" in lines[0]
    assert "208" in lines[0] and "to_host_path=pull_bar1_read" in lines[0]
    assert all(r.closed for r in up.values())
