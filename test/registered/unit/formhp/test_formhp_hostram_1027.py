# SPDX-License-Identifier: Apache-2.0
"""formhp-hostram-1027: the Form B host holds only what is physically needed. CPU only.

Measured on formb91 (7af1747e2a, container flliper-nf-formb, smaps / cgroup memory.stat, 27.10.):
  * the CPU tier is ONE memfd (12.92 GiB, mapped by TP0/TP1/TP2, PSS 4.31 each) -- no second host copy of a cold expert;
  * the KVELASTIC RESERVE rows (demoted 5090 experts) commit per demotion (kv_reserve=7975/16482 MiB) and were NEVER given
    back: the shrink + fill put 897 experts back on the card and their rows stayed committed + pinned;
  * the FORMHP-PLAN host RAM ledger said 103.60 GiB (47.68 of it the PLE table, which the checkpoint backend leaves in the page
    cache) while the container's processes held 48.06 GiB (PSS sum); the HiCache pinned posts (4.11 GiB) were never booked;
  * FORMHP-HOSTMEM cpu_arena kept reading the closed private store ranges after the relocation into the memfd.

Pinned here:
  * ``HostSwapStore.release_cpu_row``: unpin exactly the registered range, MADV_DONTNEED the row's whole pages (a neighbour row
    keeps its bytes), unfill (door invisible); a queued pin or a refused syscall releases nothing; a later write re-commits and
    re-pins;
  * ``HostKvElastic.release_reserve``: only filled reserve rows no CPU expert referenced for ``hold_s``; the holder entry goes
    (a later grow converts instead of flipping onto zero pages); nothing while not quiet / a chunk transient / a staged refill;
    a grow's flip or copy-down is a use; a refused release keeps the standby copy;
  * the ledger: PLE by backend (checkpoint -> 0, reclaimable named), the HiCache pinned posts and the exchange booked, total =
    peak, boot = without the elastic posts; never refuses;
  * FORMHP-HOSTMEM ``replace_regions``.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_hostmem as fhm
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_plan as fp
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

H, C, P1, P2 = ke.TIER_HOST, ke.TIER_CPU, ke.TIER_PEER1, ke.TIER_PEER2


@pytest.fixture(autouse=True)
def _reset_boot():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


# ------------------------------------------------------------------------------------------------------------------------------
# HostSwapStore.release_cpu_row on a real reserve mapping (page geometry: gu 2 pages + down 1 page = one 3-page row)
# ------------------------------------------------------------------------------------------------------------------------------
GU, DN = (2, 1, 4096), (1, 1, 4096)


def _reserve_world(n_cpu=1, n_host=3):
    tier = np.array([H] * n_host + [C] * n_cpu, np.uint8)
    slot = np.array(list(range(n_host)) + [-1] * n_cpu, np.int16)
    row = np.array([-1] * n_host + list(range(n_cpu)), np.int32)
    tables = types.SimpleNamespace(tier_of=tier[None], slot_of=slot[None], cpu_row=row[None], num_layers=1)
    cpu = {0: [ExpertGGML(torch.full(GU, 1, dtype=torch.uint8), torch.full(DN, 1, dtype=torch.uint8), 1.0, 1.0, 1.0)
               for _ in range(n_cpu)]}
    ke.append_reserve_rows(cpu, tables)
    store = sc.HostSwapStore(types.SimpleNamespace(blocks={}), cpu, door_register=None)
    store.pin_async = False
    pins, unpins = [], []
    store.pin_fn = lambda a, s: pins.append((a, s)) or 0
    store.unpin_fn = lambda a: unpins.append(a) or 0
    return types.SimpleNamespace(cpu=cpu, store=store, pins=pins, unpins=unpins, first=n_cpu)


def _staged(v):
    return ExpertGGML(torch.full(GU, v, dtype=torch.uint8), torch.full(DN, v, dtype=torch.uint8), 2.0, 2.0, 3.0)


def test_release_unpins_the_exact_range_drops_the_pages_and_keeps_the_neighbour():
    w = _reserve_world()
    r0, r1 = w.first, w.first + 1
    assert ke._row_stride(int(np.prod(GU)), int(np.prod(DN))) == 3 * 4096  # whole pages: the release is the row itself
    w.store.write(C, 0, r0, _staged(7))
    w.store.write(C, 0, r1, _staged(9))
    e0, e1 = w.cpu[0][r0], w.cpu[0][r1]
    assert e0._filled and e0._row_pinned and e0._pin_settled and e0._pin_addr == e0.gu.data_ptr()
    assert w.store.reserve_pin["rows"] == 2
    got = w.store.release_cpu_row(0, r0)
    assert got == 3 * 4096
    assert w.unpins == [e0.gu.data_ptr()]  # exactly the registered start
    assert int(e0.gu.sum()) == 0 and int(e0.down.sum()) == 0  # MADV_DONTNEED on a private anonymous map: zero pages
    assert int(e1.gu[0, 0, 0]) == 9 and int(e1.down[0, 0, -1]) == 9  # the neighbour row keeps every byte
    assert not e0._filled and not e0._row_pinned and not ke.door_visible(e0) and ke.door_visible(e1)
    assert w.store.reserve_pin["rows"] == 1 and w.store.reserve_release["rows"] == 1
    # a second release of the same row: nothing to give back
    assert w.store.release_cpu_row(0, r0) == 0
    # a later demotion writes it again: committed and pinned again
    n_pins = len(w.pins)
    w.store.write(C, 0, r0, _staged(5))
    assert e0._filled and int(e0.gu[1, 0, 7]) == 5 and len(w.pins) == n_pins + 1 and ke.door_visible(e0)


def test_release_waits_for_a_queued_pin_and_keeps_the_row_when_the_kernel_refuses():
    w = _reserve_world()
    r0 = w.first
    w.store.write(C, 0, r0, _staged(7))
    e0 = w.cpu[0][r0]
    e0._pin_settled = False  # the async worker has not run for this row yet
    assert w.store.release_cpu_row(0, r0) == 0 and e0._filled and w.unpins == []
    e0._pin_settled = True
    w.store.unpin_fn = lambda a: 1  # cudaErrorInvalidValue
    assert w.store.release_cpu_row(0, r0) == 0 and e0._filled and int(e0.gu[0, 0, 0]) == 7
    assert w.store.reserve_release["failed"] == 1 and "cudaHostUnregister" in w.store.reserve_release["error"]
    w.store.unpin_fn = lambda a: 0
    w.store.madvise_fn = lambda a, s: 22  # EINVAL: the bytes stay, the row stays filled (unpinned, re-pinned by a write)
    assert w.store.release_cpu_row(0, r0) == 0 and e0._filled and int(e0.gu[0, 0, 0]) == 7
    # a CPU-tier (non-reserve) row is never released
    assert w.store.release_cpu_row(0, 0) == 0


def test_coldh2d_a_row_inside_a_foreign_registration_is_covered_and_never_released():
    # formhp-coldh2d-1031 (formb222 FORMHP-RESERVE-PIN failed=2796 error=712 -> COLDSTREAM CUDA invalid argument): a reserve
    # row inside the boot's arena-wide cudaHostRegister is already page-locked; MADV_DONTNEED on it split the CPU's pages from
    # the DMA's. It counts as covered (not failed), and release_cpu_row keeps it filled with every byte
    w = _reserve_world()
    r0 = w.first
    w.store.pin_fn = lambda a, s: 712
    madv = []
    w.store.madvise_fn = lambda a, s: madv.append(a) or 0
    w.store.write(C, 0, r0, _staged(7))
    e0 = w.cpu[0][r0]
    assert e0._arena_pinned and e0._pin_addr is None
    assert w.store.reserve_pin["covered"] == 1 and w.store.reserve_pin["failed"] == 0
    assert w.store.release_cpu_row(0, r0) == 0 and e0._filled and int(e0.gu[0, 0, 0]) == 7
    assert madv == [] and w.unpins == [] and w.store.reserve_release["kept_pinned"] == 1
    # any other pin refusal leaves the row pageable: released as before
    r1 = r0 + 1
    w.store.pin_fn = lambda a, s: 2
    w.store.write(C, 0, r1, _staged(9))
    assert not w.cpu[0][r1]._arena_pinned and w.store.reserve_pin["failed"] == 1
    assert w.store.release_cpu_row(0, r1) == 3 * 4096 and len(madv) == 1


def test_inner_pages_never_cross_into_a_neighbour():
    e = types.SimpleNamespace(gu=torch.empty(0), down=torch.empty(0))
    buf = torch.zeros(5 * 4096, dtype=torch.uint8)
    base = buf.data_ptr()
    off = (4096 - base % 4096) % 4096 + 100  # a row starting 100 B into a page and ending mid-page
    e.gu = buf[off:off + 5000]
    e.down = buf[off + 5000:off + 9000]
    a, n = sc._inner_pages(e)
    assert a % 4096 == 0 and a >= e.gu.data_ptr() and a + n <= e.down.data_ptr() + 4000 and n == 4096


# ------------------------------------------------------------------------------------------------------------------------------
# HostKvElastic.release_reserve on the fake card world (rows 3..8 = standby copies of host experts 0..5, reserve-marked)
# ------------------------------------------------------------------------------------------------------------------------------
class FakeSpans:
    available = True

    def set_spans(self, ptr, spans, now):
        return 0

    def info(self, ptr):
        return None


class FakeStore:
    def __init__(self, L, slots, cpu_rows):
        def blk():
            return types.SimpleNamespace(**{f: torch.zeros(slots, 2) for f in ("w13", "w2", "s13", "s2", "gs13", "gs2")})

        self.host = types.SimpleNamespace(blocks={l: blk() for l in range(L)})
        self.cpu = {l: [types.SimpleNamespace(v=-1.0) for _ in range(cpu_rows)] for l in range(L)}
        self.released = []
        self.refuse = False

    def put_host(self, l, s, e):
        for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
            getattr(self.host.blocks[l], f)[s] = 1000 * l + e

    def read(self, tier, l, addr):
        if tier == H:
            return {"v": float(self.host.blocks[l].w13[addr, 0])}, (0.0, 0.0)
        return {"v": float(self.cpu[l][addr].v) + 1000 * l}, (0.0, 0.0)

    def stage(self, tier, fields, exact):
        return fields["v"]

    def write(self, tier, l, addr, staged):
        if tier == H:
            for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
                getattr(self.host.blocks[l], f)[addr] = staged
        else:
            row = self.cpu[l][addr]
            row.v = staged - 1000 * l
            row._filled = True

    def release_cpu_row(self, l, r):
        row = self.cpu[l][r]
        if self.refuse or not (getattr(row, "_reserve", False) and getattr(row, "_filled", False)):
            return 0
        self.released.append((l, r))
        row.v = -999.0  # zero pages
        row._filled = False
        return 100


def _world(L=2, E=12):
    tier = np.zeros((L, E), np.uint8)
    slot = np.full((L, E), -1, np.int16)
    row = np.full((L, E), -1, np.int32)
    store = FakeStore(L, 6, 9)
    holder = {}
    for l in range(L):
        tier[l] = np.array([H] * 6 + [P1, P1, P2] + [C] * 3, np.uint8)
        slot[l] = np.array(list(range(6)) + [0, 1, 0] + [-1] * 3, np.int16)
        row[l] = np.array([-1] * 9 + [0, 1, 2], np.int32)
        holder[l] = {3 + e: e for e in range(6)}
        for e in range(6):
            store.put_host(l, e, e)
        for rr, e in [(0, 9), (1, 10), (2, 11)] + [(3 + e, e) for e in range(6)]:
            store.cpu[l][rr].v = float(e)
        for rr in range(3, 9):  # the reserve rows, filled (standby copies of the host experts)
            store.cpu[l][rr]._reserve = True
            store.cpu[l][rr]._filled = True
    live = ExpertTierMap(torch.from_numpy(tier.copy()), torch.from_numpy(slot.copy()), torch.from_numpy(row.copy()))
    mirror = TierTables(tier.copy(), slot.copy(), row.copy())
    rb = 100
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", 6, 6, rb, 6 * rb), True)
                          for l in range(L)], 6, 100, FakeSpans())
    arena.freed = lambda k: (6 - k) * rb * L

    class Kv:
        def need(self, tokens, boot):
            return (tokens - boot) // 10

        def mapped(self, tokens):
            return tokens // 10

        def map(self, tokens):
            return 0

    heat = np.array([[9, 1, 8, 2, 7, 3, 0, 0, 0, 5, 6, 4]] * L, np.float64)
    pub = []
    ex = ke.HostKvElastic(live_map=live, mirror=mirror, heat=lambda: heat, store=store,
                          publish=lambda cells: pub.append(np.array(cells)), arena=arena, kv=Kv(), boot_tokens=1000,
                          holder=holder, background=False)
    ex.quiet = lambda: True
    return types.SimpleNamespace(ex=ex, live=live, store=store, L=L)


def _host_bytes_match(w):
    for l in range(w.L):
        t = w.live.tier_of[l].numpy()
        for e in np.nonzero(t == H)[0]:
            s = int(w.live.slot_of[l][e])
            assert float(w.store.host.blocks[l].w13[s, 0]) == 1000 * l + e, (l, e, s)
        for e in np.nonzero(t == C)[0]:
            r = int(w.live.cpu_row[l][e])
            assert w.store.cpu[l][r].v == float(e), (l, e, r)


def test_repro_formb91_standby_rows_are_released_after_the_hold_and_the_next_grow_converts():
    w = _world()
    ex = w.ex
    rep = ex.release_reserve(now=0.0, hold_s=100.0, every_s=0.0)
    assert rep["candidates"] == 0 and rep["committed_bytes"] == 0  # first seen unreferenced: the hold starts now
    assert ex.release_reserve(now=50.0, hold_s=100.0, every_s=0.0)["candidates"] == 0
    rep = ex.release_reserve(now=150.0, hold_s=100.0, every_s=0.0)
    assert rep["rows"] == 12 and rep["bytes"] == 1200 and not rep["skipped"]
    assert sorted(w.store.released) == [(l, r) for l in range(2) for r in range(3, 9)]
    assert all(not h for h in ex.holder.values())  # no released row stays a standby copy
    assert ex.reserve_released == {"rows": 12, "bytes": 1200, "passes": 1}
    # the next grow finds no standby copy: it converts the victims into free rows (bytes from the card, not zero pages)
    ch = ex.grow(7000)
    assert ch.demoted == 6 and ch.standby == 0 and ch.converted == 6
    _host_bytes_match(w)


def test_referenced_and_recently_used_rows_are_never_released():
    w = _world()
    ex = w.ex
    ex.clock = staticmethod(lambda: 10.0)
    ch = ex.grow(7000)  # flips 6 host experts onto their standby rows: those rows are referenced now
    assert ch.standby == 6
    used = {(l, r) for (l, r), t in ex._row_seen.items() if t == 10.0}
    assert len(used) == 6  # the flip is a use of the row
    ex.release_reserve(now=11.0, hold_s=100.0, every_s=0.0)
    rep = ex.release_reserve(now=500.0, hold_s=100.0, every_s=0.0)
    # only the 6 rows still unreferenced (standby copies of the 3+3 host experts that stayed) can go; the referenced never
    assert rep["rows"] == 6
    for l in range(w.L):
        t = w.live.tier_of[l].numpy()
        ref = {int(w.live.cpu_row[l][e]) for e in np.nonzero(t == C)[0]}
        assert not ref & {r for (ll, r) in w.store.released if ll == l}
    _host_bytes_match(w)


def test_nothing_is_released_while_not_quiet_with_a_transient_or_a_staged_refill():
    w = _world()
    ex = w.ex
    ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0)
    ex.quiet = lambda: False
    rep = ex.release_reserve(now=100.0, hold_s=10.0, every_s=0.0)
    assert rep["rows"] == 0 and "busy" in rep["skipped"] and w.store.released == []
    ex.quiet = lambda: True
    ex.transient = 1
    assert "transient" in ex.release_reserve(now=101.0, hold_s=10.0, every_s=1e9)["skipped"]  # a skip retries next tick
    ex.transient = 0
    ex._refill = {"items": []}
    assert "refill" in ex.release_reserve(now=102.0, hold_s=10.0, every_s=0.0)["skipped"]
    ex._refill = None
    ex.quiet = None
    assert "quiet" in ex.release_reserve(now=103.0, hold_s=10.0, every_s=0.0)["skipped"]
    assert w.store.released == [] and all(len(h) == 6 for h in ex.holder.values())


def test_a_refused_release_keeps_the_standby_copy_and_hold_zero_is_off():
    w = _world()
    ex = w.ex
    ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0)
    w.store.refuse = True
    rep = ex.release_reserve(now=100.0, hold_s=10.0, every_s=0.0)
    assert rep["rows"] == 0 and all(len(h) == 6 for h in ex.holder.values())
    assert ex.release_reserve(now=200.0, hold_s=0.0, every_s=0.0) is None  # 0 = never
    # every_s throttles the pass
    w.store.refuse = False
    assert ex.release_reserve(now=300.0, hold_s=10.0, every_s=60.0)["rows"] == 12
    assert ex.release_reserve(now=310.0, hold_s=10.0, every_s=60.0) is None


def test_defaults_are_on():
    # formhp-hostram2-1027: 300/30 -> 5/5 (formb94: 8.1 GiB committed 5 min after the fill, every grow standby=0)
    assert ke.reserve_release_s() == 5.0 and ke.reserve_release_every_s() == 5.0


# ------------------------------------------------------------------------------------------------------------------------------
# the ledger
# ------------------------------------------------------------------------------------------------------------------------------
def _a_plan():
    g = fp.QWEN38_FLASH_NEXT_GEOMETRY
    return types.SimpleNamespace(geometry=g, slots=(129, 139, 139), cold_gib=12.24)


def test_repro_formb91_ledger_books_ple_by_backend_and_the_unbooked_pinned_posts():
    plan = _a_plan()
    # formb91 ran on the 116-GiB project rig; the ledger default is THIS host's MemTotal since formhp-planer-rig-1026
    led = fp.host_ram_ledger(plan, ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0, host_ram_gib=116.0)
    it = led["items_gib"]
    g = plan.geometry
    copies = 129 * g.num_layers * g.expert_layer_bytes / 2**30
    assert it["ple_table_gib"] == 0.0 and led["reclaimable_gib"] == pytest.approx(47.68)
    assert it["hicache_pinned_gib"] == pytest.approx(4.11) and it["exchange_gib"] == pytest.approx(0.24)
    # formhp-lendcopy2-1030: the lend band's permanent copies are a STANDING post cut out of the elastic host-copies bound
    room = it.get("room_ram_copy_gib", 0.0)
    assert it["host_copies_gib"] + room == pytest.approx(copies)
    assert led["total_gib"] == pytest.approx(sum(it.values()))
    assert led["boot_gib"] == pytest.approx(led["total_gib"] - (copies - room) - 6.0)
    # formb91: peak ~60 GiB (measured 48.06 PSS with 7.8 GiB of reserve committed), at boot ~38 -- not 103.60 (+ the standing
    # room RAM copy since lendcopy2-1030)
    assert 55.0 < led["total_gib"] < 65.0 and 33.0 < led["boot_gib"] - room < 42.0
    assert not led["over_host_ram"]
    # an unknown backend keeps the spec post (the old ledger's PLE number)
    old = fp.host_ram_ledger(plan, ple_gib=None, pinned_cache_gib=6.0)
    assert old["items_gib"]["ple_table_gib"] == pytest.approx(47.68) and old["reclaimable_gib"] == 0.0
    assert fp.ple_resident_gib("pinned") == pytest.approx(47.68) and fp.ple_resident_gib("checkpoint") == 0.0
    # a ledger longer than the host warns, never refuses
    assert fp.host_ram_ledger(plan, ple_gib=None, host_ram_gib=10.0)["over_host_ram"] is True


def test_ple_backend_from_server_args_or_the_launcher_argv(monkeypatch):

    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: None)
    assert fp.ple_backend_of_this_process(["x", "--ple-offload-backend", "pinned"]) == "pinned"
    assert fp.ple_backend_of_this_process(["x", "--ple-offload-backend=file"]) == "file"
    extra = "--max-total-tokens 262144 --ple-offload-embedding --ple-offload-backend checkpoint --hicache-size 4"
    assert fp.ple_backend_of_this_process(["launcher", "--extra-d", extra]) == "checkpoint"
    assert fp.ple_backend_of_this_process(["launcher"]) is None
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: types.SimpleNamespace(ple_offload_embedding=True, ple_offload_backend="checkpoint"))
    assert fp.ple_backend_of_this_process(["x", "--ple-offload-backend", "pinned"]) == "checkpoint"


def test_mailbox_default_still_read_by_the_swap_cascade():
    import inspect

    # formhp-swapfast2-1027 part 3b: 2.0 GiB (~192 slots per 3080 and direction; formb94/97 jobs sat at the 96-slot bound)
    assert float(inspect.signature(fp.host_ram_ledger).parameters["mailbox_gib"].default) == 2.0


# ------------------------------------------------------------------------------------------------------------------------------
# FORMHP-HOSTMEM: the cpu_arena region follows the bytes into the shared file
# ------------------------------------------------------------------------------------------------------------------------------
def test_replace_regions_points_the_name_at_the_new_range_only():
    import mmap

    fhm.clear_regions()
    a = mmap.mmap(-1, 8 * 4096)
    b = mmap.mmap(-1, 4 * 4096)
    try:
        assert fhm.register_region("cpu_arena", a, len(a)) and fhm.register_region("cpu_arena", 0x10000, 4096)
        assert fhm.replace_regions("cpu_arena", b, len(b))
        got = fhm.read_regions()
        assert got["cpu_arena"][1] == 4 * 4096
        assert not fhm.replace_regions("cpu_arena", 0, 10)
    finally:
        fhm.clear_regions()


def test_relocation_re_points_cpu_arena_at_the_shared_file():
    from flliper.srt.layers.moe import formhp_peer_cold as pc

    fhm.clear_regions()
    try:
        cpu = {l: [ExpertGGML(torch.full((4, 1, 36), e, dtype=torch.uint8), torch.full((2, 1, 36), e, dtype=torch.uint8),
                              1.0, 1.0, 2.0) for e in range(3)] for l in range(2)}
        fhm.register_region("cpu_arena", 0x7000_0000, 1 << 20)  # a private store range that the relocation closes
        share = pc.create_local(pc.ColdShare.layout_for(cpu))
        rep = pc.relocate_into_share(share, cpu, threads=1)
        assert rep["experts"] == 6
        with fhm._REG_LOCK:
            regs = list(fhm._REGIONS["cpu_arena"])
        assert regs == [(share.base_ptr(), share.base_ptr() + share.size)]
    finally:
        fhm.clear_regions()


def test_decregress_formb98_a_skipped_release_pass_does_not_rescan_the_rows_every_tick(monkeypatch):
    """formhp-decregress-1027 (formb98 d04fcaf41: FORMHP-DSTEP s_rest_ms 2.94 -> 12.58 per round after the 13k prefill): a
    skip reset _release_at, so every scheduler tick re-scanned every CPU row of every layer while the cascade was busy.
    The skipped scan's candidates wait; the ticks until the next scan (every_s) look at no row."""
    w = _world()
    ex = w.ex
    ex.release_reserve(now=0.0, hold_s=10.0, every_s=5.0)  # first seen unreferenced: the hold starts
    scans = []
    orig_rows = ex._rows
    monkeypatch.setattr(ex, "_rows", lambda l: (scans.append(l), orig_rows(l))[1])
    busy = [True]
    ex.quiet = lambda: not busy[0]
    rep = ex.release_reserve(now=20.0, hold_s=10.0, every_s=5.0)  # a full scan: 12 candidates, held by the busy cascade
    assert rep["candidates"] == 12 and "busy" in rep["skipped"] and len(scans) == w.L
    scans.clear()
    for i in range(50):  # 50 busy ticks inside every_s: predicates only
        rep = ex.release_reserve(now=20.01 + i * 0.03, hold_s=10.0, every_s=5.0)
        assert rep is not None and "busy" in rep["skipped"] and rep["candidates"] == 12
    assert scans == [] and w.store.released == []
    busy[0] = False  # quiet: the waiting candidates are re-validated (their layers only) and released
    rep = ex.release_reserve(now=22.0, hold_s=10.0, every_s=5.0)
    assert rep["rows"] == 12 and not rep["skipped"] and len(scans) == w.L
    assert ex._release_pending is None
    assert ex.release_reserve(now=23.0, hold_s=10.0, every_s=5.0) is None  # nothing waits: no pass until every_s


def test_decregress_waiting_candidates_referenced_or_written_since_the_scan_are_not_released():
    w = _world()
    ex = w.ex
    ex.release_reserve(now=0.0, hold_s=10.0, every_s=5.0)
    ex.quiet = lambda: False
    rep = ex.release_reserve(now=20.0, hold_s=10.0, every_s=5.0)
    assert rep["candidates"] == 12 and "busy" in rep["skipped"]
    # layer 0: expert 0 (a host expert whose standby copy is row 3) goes to the CPU tier on its row -> row 3 referenced now
    w.ex.mirror.tier_of[0][0] = C
    w.ex.mirror.cpu_row[0][0] = 3
    # layer 1: row 4 written after the scan (same monotonic clock: use_written only when the clock is the store's)
    w.store.cpu[1][4]._written_at = 21.0
    ex.quiet = lambda: True
    cand = ex._release_revalidate(w.store.cpu, ex._release_pending[1], 22.0, 20.0, use_written=True)
    keys = {(l, r) for l, r, _nb in cand}
    assert (0, 3) not in keys and (1, 4) not in keys and len(keys) == 10
    assert ex._row_seen[(0, 3)] == 22.0 and ex._row_seen[(1, 4)] == 21.0  # a use restarts the hold
    rep = ex.release_reserve(now=22.0, hold_s=10.0, every_s=5.0)  # test clock (now given): writes are not compared
    assert (0, 3) not in set(w.store.released) and rep["rows"] == 11


def test_a_failing_release_turns_off_only_the_release_never_the_executor(caplog):
    w = _world()
    ex = w.ex

    def boom(l, r):
        raise RuntimeError("driver gone")

    w.store.release_cpu_row = boom
    ex.release_reserve(now=0.0, hold_s=1.0, every_s=0.0)
    ex.clock = staticmethod(lambda: 100.0)
    ex._release_at = None
    import flliper.srt.formhp_kv_elastic as kmod

    orig = ke.reserve_release_s
    kmod.reserve_release_s = lambda: 1.0
    try:
        with caplog.at_level("ERROR", logger=ke.logger.name):
            assert ke.release_tick(ex) is None
    finally:
        kmod.reserve_release_s = orig
    assert ex.quiet is None and any("release OFF" in r.getMessage() for r in caplog.records)
    assert "quiet" in ex.release_reserve(now=500.0, hold_s=1.0, every_s=0.0)["skipped"]  # later passes skip by name


def test_central_k_the_release_pass_is_time_bounded_and_the_rest_waits(monkeypatch):
    # P2B32 0e42463b16: one scheduler iteration 19 s releasing rows one by one -- a pass stops at the budget, the rest goes next tick
    import time as _t
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_RELEASE_MS", "1")
    w = _world()
    ex, store = w.ex, w.store
    slow = store.release_cpu_row

    def _slow(l, r):
        _t.sleep(0.002)
        return slow(l, r)

    store.release_cpu_row = _slow
    ex.release_reserve(now=0.0, hold_s=10.0, every_s=0.0)
    rep = ex.release_reserve(now=100.0, hold_s=10.0, every_s=5.0)
    assert 0 < rep["rows"] < 12 and rep.get("deferred", 0) == 12 - rep["rows"]
    total = rep["rows"]
    for i in range(40):
        rep = ex.release_reserve(now=100.1 + i * 0.01, hold_s=10.0, every_s=5.0)
        total += 0 if rep is None else rep["rows"]
    assert total == 12


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-hostkonto-reserve-1130 (425): the RESERVE rows are a post of the host account and GIVE below its floor.
# Device 30.11.: "FORMHP-HOSTMEM ... regions kv_reserve=10909/14464" flat at idle with slots_per_layer=141 of 142 (pinned copies
# of experts the 5090 holds, in no account); MemAvailable 241 MiB with 11.9 GiB of them standing.
from flliper.srt import formhp_host_konto as hk  # noqa: E402


def _sized(w, nb=100):
    """The reserve rows get a size (the fake rows have none: committed would read 0)."""
    for l in range(w.L):
        for r in range(3, 9):
            row = w.store.cpu[l][r]
            row.gu, row.down = torch.zeros(nb - 36, dtype=torch.uint8), torch.zeros(36, dtype=torch.uint8)


def _account(monkeypatch, avail, floor=1000):
    """The host account the SERVER's executor joins (``attach_host_konto``) -- here a test's own."""
    k = hk.HostKonto(avail_fn=lambda: avail[0], floor_bytes=floor)
    monkeypatch.setattr(ke, "_host_konto", lambda: k)
    return k


def test_425_note_post_books_measured_bytes_without_asking_the_givers():
    asked, freed = [], []
    k = hk.HostKonto(avail_fn=lambda: 100, floor_bytes=1000)
    k.register_giver("g", lambda need: asked.append(need) or 0, 0.0)
    k.add_sized_listener(freed.append)
    r = k.note_post("kv_reserve", 5000 * hk.MIB, "counted")
    assert asked == [] and k.posts["kv_reserve"] == 5000 * hk.MIB and r.granted and r.shortfall == 0
    assert "note kv_reserve 5000.00 MiB" in hk.LINES[-1]
    n0 = len(hk.LINES)
    k.note_post("kv_reserve", 5000 * hk.MIB + 5, "counted")
    assert len(hk.LINES) == n0, "a move below the step is no line (the post is looked at every few seconds)"
    k.note_post("kv_reserve", 1000 * hk.MIB, "counted")
    assert freed == [4000 * hk.MIB + 5] and "note kv_reserve 1000.00 MiB" in hk.LINES[-1], "a shrink is a relief event"
    assert k.shortfall() == 900 and k.shortfall(100) == 1000
    assert hk.HostKonto(avail_fn=lambda: None, floor_bytes=1000).shortfall() is None
    assert hk.HostKonto(avail_fn=lambda: 5000, floor_bytes=1000).shortfall() == 0


def test_425_the_filled_reserve_rows_are_a_post_of_the_host_account(monkeypatch):
    k = _account(monkeypatch, [10_000])
    w = _world()
    _sized(w)
    assert w.ex.host_konto is None and w.ex.release_reserve(now=-1.0, hold_s=100.0, every_s=0.0)["committed_bytes"] == 1200
    assert "kv_reserve" not in k.posts, "an executor nobody attached books nothing (and gives nothing)"
    assert ke.attach_host_konto(w.ex) and w.ex.host_konto is k
    rep = w.ex.release_reserve(now=0.0, hold_s=100.0, every_s=0.0)
    assert rep["committed_bytes"] == 1200 and k.posts["kv_reserve"] == 1200 and w.ex._host_give is None
    rep = w.ex.release_reserve(now=150.0, hold_s=100.0, every_s=0.0)
    assert rep["rows"] == 12 and k.posts["kv_reserve"] == 0, "what the release gave back left the post"


def test_425_below_the_floor_standby_copies_go_first_whatever_protects_them(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_HOST_GIVE_STEP_MIB", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_STANDING_HEADROOM_MIB", "0")
    avail = [10_000]
    k = _account(monkeypatch, avail)
    w = _world()
    _sized(w)
    ex = w.ex
    ke.attach_host_konto(ex)
    ex._room_back_t = 0.0                               # a room came back just now: the room hold keeps every standby copy
    assert ex.release_reserve(now=1.0, hold_s=100.0, every_s=0.0)["candidates"] == 0 and not ex._host_tight
    avail[0] = 750                                      # 250 bytes below the floor
    with caplog.at_level("INFO"):
        rep = ex.release_reserve(now=2.0, hold_s=100.0, every_s=0.0)
        assert rep["rows"] == 3 and rep["bytes"] == 300, "just what the host lacks (3 rows of 100), not all 12"
        assert ex._host_give["given"] == 300 and ex._host_give["rows"] == 3 and ex._host_tight
        assert ex.host_given == {"events": 1, "asked": 250, "rows": 3, "bytes": 300} and k.posts["kv_reserve"] == 900
        assert all(len(h) == 6 - 3 * (l == 0) for l, h in ex.holder.items()), "a released row is no standby copy any more"
        avail[0] = 5000
        rep = ex.release_reserve(now=3.0, hold_s=100.0, every_s=0.0)
    assert ex._host_give is None and rep["candidates"] == 0, "over: hold_s and the room hold protect the copies again"
    assert "HOST-GIVE: MemAvailable is 250 MiB BELOW" not in caplog.text       # (bytes here, MiB in the line: 0 MiB)
    assert "HOST-GIVE: MemAvailable is" in caplog.text and "HOST-GIVE over" in caplog.text and "HOST-GIVE need=" in caplog.text


def test_425_a_referenced_row_is_never_given_and_an_empty_give_holds_nothing(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_HOST_GIVE_STEP_MIB", "0")
    avail = [10_000]
    _account(monkeypatch, avail)
    w = _world()
    _sized(w)
    ex = w.ex
    ke.attach_host_konto(ex)
    ex.clock = staticmethod(lambda: 10.0)
    assert ex.grow(7000).standby == 6                   # six host experts flip onto their standby rows: referenced now
    avail[0] = 0                                        # the host lacks 1000 bytes
    with caplog.at_level("INFO"):
        rep = ex.release_reserve(now=11.0, hold_s=100.0, every_s=0.0)
        assert rep["rows"] == 6 and sorted(w.store.released) == sorted(set(w.store.released))
        _host_bytes_match(w)                            # the experts that LIVE in their rows kept their bytes
        rep = ex.release_reserve(now=12.0, hold_s=100.0, every_s=0.0)
    assert rep["candidates"] == 0 and ex._host_give is None, "nothing left to give: no give stands (the idle loop is not held)"
    assert "NO RESERVE row can go" in caplog.text


def test_425_the_accounts_ask_makes_the_next_tick_look_at_once_and_install_registers_the_giver(monkeypatch):
    avail = [10_000]
    k = _account(monkeypatch, avail)
    w = _world()
    _sized(w)
    ex = w.ex
    ke.install(ex)
    assert ex.host_konto is None, "install alone attaches no account (the server's construction does)"
    ke.attach_host_konto()
    ke.attach_host_konto(ex)
    g = [x for x in k.givers if x.name == "kv_reserve"]
    assert len(g) == 1 and g[0].benefit == 2.0, "one giver, behind the K/V prefetch pages (1.0)"
    ex.release_reserve(now=0.0, hold_s=100.0, every_s=5.0)
    assert ex.release_reserve(now=1.0, hold_s=100.0, every_s=5.0) is None     # the next scan would be 5 s away
    avail[0] = 500
    assert k.make_room(4096, why="a booking below the floor") == 0 and ex._host_give_req == 4096   # nothing is freed on the asker's thread
    rep = ex.release_reserve(now=1.5, hold_s=100.0, every_s=5.0)
    assert rep is not None and rep["rows"] == 12 and ex._host_give_req == 0 and k.posts["kv_reserve"] == 0


def test_425_no_new_standing_copy_while_the_host_is_near_its_floor(monkeypatch):
    avail = [10_000]
    k = _account(monkeypatch, avail, floor=2048 * hk.MIB)
    w = _world()
    ex = w.ex
    ke.attach_host_konto(ex)
    sched = types.SimpleNamespace()
    avail[0] = (2048 + 1024 + 3072) * hk.MIB            # floor + step + headroom: room enough
    ex.release_reserve(now=0.0, hold_s=100.0, every_s=0.0)
    assert not ex._host_tight and ke.predict_room(sched, ex)[1] is True
    avail[0] = (2048 + 1024) * hk.MIB                   # qwen-uebertrag-1223: no give was made -- the host's free RAM is there for the copies down to floor + step (12b: 1 178 of 3 167 written, 6.9 GiB free)
    ex.release_reserve(now=0.5, hold_s=100.0, every_s=0.0)
    assert not ex._host_tight and ke.predict_room(sched, ex)[1] is True
    avail[0] -= 1
    ex.release_reserve(now=1.0, hold_s=100.0, every_s=0.0)
    assert ex._host_tight and ex._host_give is None and ke.predict_room(sched, ex) == (0, False)
    clock = [50.0]
    monkeypatch.setattr(ex, "clock", lambda: clock[0])
    ex._host_gave_at = 40.0                             # a give ten seconds ago: what it gave back is not written again before the host has the headroom on top
    avail[0] = (2048 + 1024 + 3072) * hk.MIB - 1
    ex.release_reserve(now=1.2, hold_s=100.0, every_s=0.0)
    assert ex._host_tight
    clock[0] = 40.0 + ke.HOST_GAVE_HOLD_S
    ex.release_reserve(now=1.4, hold_s=100.0, every_s=0.0)
    assert not ex._host_tight
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_HOST_GIVE", "0")
    ex.release_reserve(now=2.0, hold_s=100.0, every_s=0.0)
    assert not ex._host_tight and k.posts.get("kv_reserve", 0) == 0, "switched off: the copies stay whatever the host has left"


def test_426_the_idle_poke_asks_only_below_the_floor_with_rows_booked_and_an_ask_never_outlives_its_look(monkeypatch):
    avail = [10_000]
    k = _account(monkeypatch, avail)
    w = _world()
    _sized(w)
    ex = w.ex
    ke.install(ex)
    assert ke.host_idle_poke() is False, "an executor without the account is never asked"
    ke.attach_host_konto(ex)
    assert ke.host_idle_poke() is False and ex._host_give_req == 0, "the host has room"
    avail[0] = 500
    assert ke.host_idle_poke() is False, "below the floor, but no RESERVE row is booked yet"
    avail[0] = 10_000
    ex.release_reserve(now=0.0, hold_s=100.0, every_s=5.0)             # the post: 1200 bytes
    avail[0] = 500
    assert ke.host_idle_poke() is True and ex._host_give_req == 500    # the shortfall (floor 1000 - 500)
    rep = ex.release_reserve(now=1.0, hold_s=100.0, every_s=5.0)       # looked at once (not after every_s), given
    assert rep["rows"] == 12 and ex._host_give_req == 0 and k.posts["kv_reserve"] == 0
    assert ke.host_idle_poke() is False, "nothing booked any more: no further ask (the idle loop is quiet)"
    # an ask with the release switched off is taken and dropped: the idle loop is never held on it
    ex._host_give_req = 7
    assert ex.release_reserve(now=2.0, hold_s=0.0, every_s=0.0) is None and ex._host_give_req == 0 and ex._host_give is None
    ex.quiet = None                                                     # the release is off for this boot
    for l in range(w.L):
        for r in range(3, 9):
            w.store.cpu[l][r]._filled = True
    ex.release_reserve(now=10.0, hold_s=100.0, every_s=0.0)
    assert ex._host_give is None, "no give stands behind a release that is off"


def test_427_a_poke_that_gave_nothing_is_not_repeated_every_period(monkeypatch):
    """The poke runs every few seconds (427): an ask whose look gave no row (every filled row in use) is repeated after the
    back-off only -- the idle loop is not pulled out of its quiet state for nothing; a give that moved rows is asked on at once."""
    avail = [10_000]
    _account(monkeypatch, avail)
    w = _world()
    _sized(w)
    ex = w.ex
    ke.install(ex)
    ke.attach_host_konto(ex)
    ex.release_reserve(now=0.0, hold_s=100.0, every_s=5.0)             # the post: 1200 bytes
    avail[0] = 500
    assert ke.host_idle_poke(now=100.0) is True and ex._host_give_req == 500
    assert ke.host_idle_poke(now=105.0) is False, "the ask waits for its look: no second ask"
    ex._host_give_req = 0                                               # the look ran and gave nothing (rows in use)
    assert ke.host_idle_poke(now=110.0) is False and ex._host_give_req == 0, "inside the back-off"
    assert ke.host_idle_poke(now=100.0 + ke.HOST_POKE_BACKOFF_S + 1.0) is True, "after the back-off the host is asked again"
    ex._host_give_req = 0
    ex.host_given["rows"] += 3                                          # that look gave rows: the next poke asks on at once
    assert ke.host_idle_poke(now=100.0 + ke.HOST_POKE_BACKOFF_S + 6.0) is True
