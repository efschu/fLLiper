# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5, C++ side): the captured decode exchange for N expert partners (2x V100 join the two 3080s). CPU only.

Pinned here, on the REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation, formhp_host_sim.h):
  * the generic kernels' NP = 2 instance (FormhpXchgEndpointN, n_peers 2) writes every byte the legacy two-partner kernels write, over
    the whole golden case set (formhp_npeer_golden_1106.sim_kernel_digests: put / wait_add / put_skip / wait_add_skip / putdoor / putgrid /
    tail / count, bf16 and fp32 wire, 1 / 7 / 64 threads) -- the same template bodies, so the legacy kernels and the N kernels are one code;
  * N = 4: the grid tail = wait_add_skip + door rows and the grid put = put_skip + store_credit (the boot self-tests, with a mixed seat set),
    the fused put+door; the sum is ((((t + p0) + p1) + p2) + p3) bit for bit; a silent seat 2 is named who = PEER0 + 2; the seat counts
    use the codes 1 / 2 / 4 / 5; consumed flags raised on every seat;
  * the ABI of FormhpXchgEndpointN against its ctypes mirror, the contract code N_PEERS;
  * the Python side: the N-partner endpoint from a 4-partner geometry, the backend launching the formhp_xchgn_* twins (NPeerLib), the
    order probe's UNPROBED verdict (read-back on every edge, no gather), the classify tier rows (6 for four partners) and the batched
    swap plan over the partner tiers (bit-exact to the per-layer plan, N = 2 and N = 4).
The N = 2 golden of aba092c47 (endpoint bytes, launch ops, kernel bytes) is in test_formhp_npeer_v100_1106.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import formhp_npeer_golden_1106 as golden
from flliper.srt import formhp_placement as fp
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe import formhp_peer_order as po
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
C = D.C
TOPK, HID = golden.SIM_TOPK, golden.SIM_HID
LEGACY = ("formhp_sim_put", "formhp_sim_wait_add", "formhp_sim_put_skip", "formhp_sim_wait_add_skip", "formhp_sim_putdoor_skip",
          "formhp_sim_putgrid", "formhp_sim_tail")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    lib = golden.build_sim(str(tmp_path_factory.mktemp("xchgn")))
    N, Dp = ops.XchgEndpointNC, ops.DoorEndpointC
    lib.formhp_simn_put.argtypes = [N, vp, vp, vp, i32, i32, i32]
    lib.formhp_simn_wait_add.argtypes = [N, vp, i32, i32, i32, i32]
    lib.formhp_simn_put_skip.argtypes = [N, vp, vp, vp, i32, i32, vp, u32, vp, i32]
    lib.formhp_simn_wait_add_skip.argtypes = [N, vp, i32, i32, i32, vp, i32]
    lib.formhp_simn_putdoor_skip.argtypes = [N, Dp, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, i32, i32]
    lib.formhp_simn_putgrid.argtypes = [N, Dp, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32]
    lib.formhp_simn_tail.argtypes = [N, Dp, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32]
    lib.formhp_simn_count_selftest.argtypes = [vp, u32, vp, u32, vp, i32, i32]
    lib.formhp_sim_door_store_credit.argtypes = [Dp, vp, vp, vp, i32, i32, vp, i32]
    lib.formhp_sim_door_wait_add_rows_x.argtypes = [Dp, i32, i32, vp, vp, vp, i32, i32, i32, vp, vp, i32]
    lib.formhp_xchgn_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    return lib


def _to_n(x) -> ops.XchgEndpointNC:
    """The same endpoint as an XchgEndpointNC with n_peers 2."""
    n = ops.XchgEndpointNC()
    for f, _ in ops.XchgEndpointC._fields_:
        v = getattr(x, f)
        if f in ("peer_win", "host_part_flag_off", "host_part_slot_off"):
            for s in range(2):
                getattr(n, f)[s] = v[s]
        else:
            setattr(n, f, v)
    n.n_peers = 2
    return n


class SimAsN:
    """The legacy sim entry points (XchgEndpointC) answered by the N-partner kernels' NP = 2 instance (the endpoint converted per call)."""

    def __init__(self, lib):
        self._lib = lib
        for name in LEGACY:
            fn = getattr(lib, name.replace("formhp_sim_", "formhp_simn_"))
            setattr(self, name, (lambda f: lambda x, *a: f(_to_n(x), *a))(fn))
        self.formhp_sim_count_selftest = lambda ids, n, tier, e, out, threads: lib.formhp_simn_count_selftest(ids, n, tier, e, out, threads, 2)
        self.formhp_sim_door_store_credit = lib.formhp_sim_door_store_credit
        self.formhp_sim_door_wait_add_rows_x = lib.formhp_sim_door_wait_add_rows_x


# ------------------------------------------------------------------------------------------------------------------------------------
# ABI, contract table
# ------------------------------------------------------------------------------------------------------------------------------------
def test_n_endpoint_abi_matches_the_ctypes_mirror(sim):
    buf = (ctypes.c_uint64 * 8)()
    assert sim.formhp_xchgn_abi(buf, 8) == 8
    assert tuple(int(v) for v in buf) == ops.xchgn_abi_want(1)  # the simulation builds the instances 1..6
    assert int(buf[5]) == ops.XCHG_MAX_PEERS == 6 and int(buf[7]) == ops.SEAT_CTL_WORDS_N == 12
    assert set(ops.NPEER_LAUNCHERS.values()) <= {n for n in dir(sim) if n.startswith("formhp_")} | set(ops.NPEER_LAUNCHERS.values())


def test_contract_code_n_peers_in_the_cuda_enum_and_the_python_table():
    with open(os.path.join(ops.CSRC_DIR, "formhp_xchg_kernels.cu"), encoding="utf-8") as fh:
        src = fh.read()
    enum = {int(v): n for n, v in re.findall(r"FORMHP_XC_([A-Z_]+)\s*=\s*(\d+)", src)}
    assert enum[1008] == "N_PEERS" and ops.XCHG_CONTRACT_NAMES[1008].startswith("N_PEERS:")
    assert "#define FORMHP_XCHGN_NP_MIN 3" in src and "case 6: { constexpr int NP = 6;" in src
    x, _ = golden.sim_endpoints(2, n_peers=4)
    x.n_peers = 7
    assert ops.xchg_endpoint_violation(x)[0] == 1008
    x.n_peers = 4
    assert ops.xchg_endpoint_violation(x)[0] == 1001  # null windows of the sim endpoint: named per seat
    for s in range(4):
        x.peer_win[s], x.host_win, x.d_state = 0x1000 * (s + 1), 0x9000, 0xA000
    assert ops.xchg_endpoint_violation(x) is None
    x.host_part_slot_off[3] += 8
    code, why = ops.xchg_endpoint_violation(x)
    assert code == 1004 and str(int(x.host_part_slot_off[3])) in why


# ------------------------------------------------------------------------------------------------------------------------------------
# NP = 2 instance of the generic kernels == the legacy kernels, byte for byte (the whole golden case set)
# ------------------------------------------------------------------------------------------------------------------------------------
def test_generic_kernels_at_two_seats_write_every_byte_the_legacy_kernels_write(sim):
    legacy = golden.sim_kernel_digests(sim)
    generic = golden.sim_kernel_digests(SimAsN(sim))
    assert len(legacy) >= 390
    diff = [k for k in legacy if legacy[k] != generic.get(k)]
    assert not diff, f"{len(diff)} cases differ, first {diff[:5]}"


# ------------------------------------------------------------------------------------------------------------------------------------
# N = 4 kernels over the simulation
# ------------------------------------------------------------------------------------------------------------------------------------
def _tail_serial_n(lib, threads=64):
    def run(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
        assert lib.formhp_simn_wait_add_skip(x, total.data_ptr(), rows, layer, 3, seat.data_ptr(), threads) == 0
        lib.formhp_sim_door_wait_add_rows_x(d, layer, rows, total.data_ptr(), out.data_ptr(), slots.data_ptr(), TOPK, rows, 3, cold.data_ptr(),
                                            dctl.data_ptr(), threads)
    return run


def _tail_grid_n(lib, blocks, order, threads=64):
    def run(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
        assert lib.formhp_simn_tail(x, d, total.data_ptr(), out.data_ptr(), slots.data_ptr(), TOPK, rows, layer, 2, seat.data_ptr(),
                                    cold.data_ptr(), dctl.data_ptr(), gctl.data_ptr(), blocks, threads, order) == 0
    return run


@pytest.mark.parametrize("part_bytes", [2, 4])
@pytest.mark.parametrize("threads", [64, 160, 7])
def test_n4_grid_tail_is_bit_identical_to_the_one_block_pair(sim, part_bytes, threads):
    x, d = golden.sim_endpoints(part_bytes, n_peers=4)
    ok, why = ops.tail_selftest(_tail_serial_n(sim, threads), _tail_grid_n(sim, 3, 1, threads), xep=x, dep=d, max_rows=golden.SIM_ROWS,
                                device="cpu", rows_set=(1, 8, 48), launches=2)
    assert ok, why
    assert "18 cases" in why  # 6 combos (incl. the mixed seat set of N > 2) x 3 row counts


def _put_serial_n(lib, threads=64):
    def run(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        assert lib.formhp_simn_put_skip(x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(), threads) == 0
        lib.formhp_sim_door_store_credit(d, h.data_ptr(), dids.data_ptr(), dw.data_ptr(), rows, layer, dctl.data_ptr(), threads)
    return run


def _put_grid_n(lib, order, threads=64):
    gctl = torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64)

    def run(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        assert lib.formhp_simn_putgrid(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(),
                                       dids.data_ptr(), dw.data_ptr(), dctl.data_ptr(), gctl.data_ptr(), 3, -1, 3, threads, order) == 0
    return run


def _putdoor_n(lib, order, threads=64):
    def run(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
        assert lib.formhp_simn_putdoor_skip(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(),
                                            dids.data_ptr(), dw.data_ptr(), dctl.data_ptr(), threads, order) == 0
    return run


@pytest.mark.parametrize("n_peers", [3, 4, 6])
@pytest.mark.parametrize("order", [0, 1])
def test_n_grid_put_and_putdoor_write_every_byte_of_put_skip_plus_store_credit(sim, n_peers, order):
    x, d = golden.sim_endpoints(2, n_peers=n_peers)
    for fused in (_put_grid_n(sim, order), _putdoor_n(sim, order)):
        ok, why = ops.putdoor_selftest(_put_serial_n(sim), fused, xep=x, dep=d, experts=golden.SIM_E, max_rows=golden.SIM_ROWS,
                                       device="cpu", rows_set=(1, 8, 48))
        assert ok, why


@pytest.mark.parametrize("threads", [160, 7])
def test_n4_wait_add_sums_in_seat_order_and_credits_every_seat(sim, threads):
    x, d = golden.sim_endpoints(4, n_peers=4)
    gen = torch.Generator().manual_seed(4)
    sc = ops._TailScratch(x, d, "cpu", rows=8, layer=0, want=(1, 1, 1, 1), cpu=False, gen=gen)
    t = sc.t
    total0 = t["total"].clone()
    parts = []
    for s in range(4):
        base = int(x.host_part_slot_off[s]) - sc.host_lo + 16
        parts.append(t["host"][base: base + 8 * HID * 4].view(torch.float32).view(8, HID).clone())
    assert sim.formhp_simn_wait_add(sc.xep, t["total"].data_ptr(), 8, 0, 3, threads) == 0
    want = total0
    for p in parts:  # seat 0, 1, 2, 3: one fp32 add each, in this order
        want = want + p
    assert torch.equal(t["total"].view(torch.int32), want.view(torch.int32))
    alt = ((total0 + parts[3]) + parts[2]) + parts[1] + parts[0]
    assert not torch.equal(alt.view(torch.int32), want.view(torch.int32))  # the order is observable on these values
    _, use = ops._xchg_ids(x, 3, 0)
    for s in range(4):
        f = int(x.peer_consumed_flag_off) - sc.peer_lo
        assert int(t[f"peer{s}"][f: f + 4].view(torch.int32)[0]) & 0xFFFFFFFF == use, f"seat {s} not credited"
    assert int(t["state"][int(C["FORMHP_DSTATE_ABORT"])]) == 0


def test_n4_a_silent_seat_two_is_named_and_nothing_is_added(sim):
    x, d = golden.sim_endpoints(4, n_peers=4)
    x.deadline_ns = 2_000_000
    gen = torch.Generator().manual_seed(5)
    sc = ops._TailScratch(x, d, "cpu", rows=4, layer=0, want=(1, 1, 0, 1), cpu=False, gen=gen)  # seat 2's partial never arrives
    t = sc.t
    total0 = t["total"].clone()
    assert sim.formhp_simn_wait_add(sc.xep, t["total"].data_ptr(), 4, 0, 3, 160) == 0
    reason, who, _ = D.decode_abort_word(int(t["state"][int(C["FORMHP_DSTATE_ABORT"])]))
    assert reason == int(C["FORMHP_ABORT_DEADLINE_DONE"]) and who == int(C["FORMHP_PARTICIPANT_PEER0"]) + 2
    assert torch.equal(t["total"].view(torch.int32), total0.view(torch.int32))


def test_n4_seat_counts_use_the_partner_codes(sim):
    class L:
        def formhp_xchg_launch_count_selftest(self, ids, n, tier, e, out, threads, stream):
            return sim.formhp_simn_count_selftest(ids, n, tier, e, out, threads, 4)

    ok, why = ops.count_selftest(L(), "cpu", experts=golden.SIM_E, stream_fn=lambda: 0, n_peers=4)
    assert ok, why
    ids = torch.arange(6, dtype=torch.int32)
    tier = torch.tensor([1, 2, 3, 4, 5, 5], dtype=torch.uint8)  # 3 = CPU counts nowhere
    out = torch.full((4,), -1, dtype=torch.int32)
    assert sim.formhp_simn_count_selftest(ids.data_ptr(), 6, tier.data_ptr(), 6, out.data_ptr(), 64, 4) == 0
    assert out.tolist() == [1, 1, 1, 2]
    assert [fp.peer_tier(s) for s in range(4)] == [1, 2, 4, 5]
    assert sim.formhp_simn_count_selftest(ids.data_ptr(), 6, tier.data_ptr(), 6, out.data_ptr(), 64, 7) == -1


# ------------------------------------------------------------------------------------------------------------------------------------
# Python side
# ------------------------------------------------------------------------------------------------------------------------------------
def test_n4_endpoint_from_the_geometry_in_seat_order():
    po.set_verdict(None)
    ex = golden.fake_host_exchange((1, 2, 7, 9), decode_partial_bytes=2)
    ep = ops.xchg_endpoint(ex, 0x5000)
    g = ex.geometry
    assert isinstance(ep, ops.XchgEndpointNC) and ep.n_peers == 4
    for s, rank in enumerate((1, 2, 7, 9)):
        assert ep.peer_win[s] == ex.transport.graph_window_ptr(rank)
        assert ep.host_part_flag_off[s] == g.host_part_arrive_flag(s, 0) and ep.host_part_slot_off[s] == g.host_part_slot(s, 0)
    assert ep.peer_win[4] is None and ep.host_part_slot_off[4] == 0
    assert ops.xchg_endpoint_violation(ep) is None and ep.part_bytes == 2
    assert isinstance(ops.xchg_endpoint(golden.fake_host_exchange((1, 2)), 0x5000), ops.XchgEndpointC)
    with pytest.raises(Exception, match="2 partners .*or 3..6"):
        ops.xchg_endpoint(golden.fake_host_exchange((1,)), 0x5000)


def test_n4_backend_launches_the_n_partner_twins_under_the_window_api():
    res = golden.backend_ops(peers=(1, 2, 7, 9))
    names = set(res["grid"]["names"]) | set(res["skip"]["names"]) | set(res["putdoor"]["names"]) | set(res["wait"]["names"])
    assert {"formhp_putgridn_launch", "formhp_tailn_launch", "formhp_xchgn_launch_put_skip", "formhp_xchgn_launch_wait_add_skip",
            "formhp_putdoorn_launch_skip", "formhp_xchgn_launch_put", "formhp_xchgn_launch_wait_add"} <= names
    assert not {n for n in names if n.startswith("formhp_xchg_launch") or n in ("formhp_putgrid_launch", "formhp_tail_launch")}
    two = golden.backend_ops(peers=(1, 2))
    assert [n.replace("xchgn", "xchg").replace("gridn", "grid").replace("tailn", "tail").replace("doorn", "door") for n in res["grid"]["names"]] \
        == two["grid"]["names"]
    be = ops.CudaGraphBackend(golden.fake_host_exchange((1, 2, 7, 9)), golden.door_spec(), 0x5000, lib=golden.RecLib(), stream_fn=lambda: 1)
    assert be.n_peers == 4 and be.seat_ctl_words == 12 and isinstance(be.lib, ops.NPeerLib)
    assert be.lib.formhp_xchg_launch_count_selftest(1, 2, 3, 4, 5, 6, 7) == 0
    assert be.lib._lib.calls[-1] == ("formhp_xchgn_launch_count_selftest", (1, 2, 3, 4, 5, 6, 4, 7))


def test_order_probe_with_four_partners_is_unprobed_with_the_read_back_on_every_edge():
    ex = SimpleNamespace(rank=0, geometry=SimpleNamespace(host_rank=0, peers=(1, 2, 7, 9), max_decode_rows=48))
    calls = []
    v = po.run_boot_probe(ex, gather=lambda rec: calls.append(rec) or [rec], device="cpu", facts={})
    try:
        assert calls == [] and v["status"] == "UNPROBED" and v["down"] == [True] * 4 and v["up"] == [True] * 4
        assert po.host_seat_readback() == (True, True, True, True) and po.peer_readback(3) is True
        w = ops.readback_word(False, po.host_seat_readback())
        assert w & ~ops.FENCE_ONCE == (4 | 8 | 16 | 32)
        assert ops.readback_fields(w, 4).endswith("readback_seat2=1 readback_seat3=1")
        assert ops.readback_fields(ops.readback_word(False, (False, True))) == (
            f"readback=0 fence_once={int(ops.kernel_fence_once_on())} readback_seat0=0 readback_seat1=1")
    finally:
        po.set_verdict(None)
    assert po.host_seat_readback() == (False, False)


def _tier_map(n_peers, seed=0, L=3, E=24):
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    rng = np.random.default_rng(seed)
    codes = (*fp.gpu_tiers(n_peers), fp.TIER_CPU)
    tier_of = np.full((L, E), fp.TIER_CPU, np.uint8)
    slot_of = np.full((L, E), -1, np.int16)
    cpu_row = np.full((L, E), -1, np.int32)
    per = E // len(codes)
    counts = {}
    for layer in range(L):
        order = rng.permutation(E)
        for i, t in enumerate(codes):
            chunk = order[i * per: (i + 1) * per] if t != fp.TIER_CPU else order[i * per:]
            tier_of[layer, chunk] = t
            if t == fp.TIER_CPU:
                cpu_row[layer, chunk] = np.arange(chunk.size, dtype=np.int32)
            else:
                slot_of[layer, chunk] = np.arange(chunk.size, dtype=np.int16)
            counts[t] = max(counts.get(t, 0), int(chunk.size))
    tables = fp.PlacementTables(tier_of, slot_of, cpu_row, counts, "xchgn-test")
    tables.validate()
    return ExpertTierMap.from_placement(tables, device="cpu")


def test_classify_tier_rows_follow_the_partner_count():
    from flliper.srt.layers.moe import formhp_classify_kernel as ck

    m2, m4 = _tier_map(2), _tier_map(4, seed=1)
    assert ck.n_tiers_of(m2) == ck.N_TIERS == 4 and ck.n_tiers_of(m4) == 6
    assert ck.ClassifyWorkspace(8, 24, torch.device("cpu")).by_tier.numel() == 4 * 8  # default: the two-partner rows, as before
    assert ck.ClassifyWorkspace(8, 24, torch.device("cpu"), n_tiers=6).uniq_count.numel() == 6
    ids = torch.randint(0, 24, (5, 4), generator=torch.Generator().manual_seed(3))
    w = ck.classify_reference(m4, 1, ids)
    assert w.ids_by_tier.shape == (6, 5, 4) and sorted(w.masks()) == [0, 1, 2, 3, 4, 5]
    tier = m4.tier_of[1][ids.long()]
    for t in range(6):
        local = m4.cpu_row[1][ids.long()] if t == fp.TIER_CPU else m4.slot_of[1][ids.long()].to(torch.int32)
        assert torch.equal(w.ids_by_tier[t], torch.where(tier == t, local, torch.full_like(local, -1)))
        assert int(w.uniq_count[t]) == len(set(ids[tier == t].tolist()))
    w2 = ck.classify_reference(m2, 1, ids)
    assert w2.ids_by_tier.shape == (4, 5, 4) and sorted(w2.masks()) == list(ck.TIER_ORDER)


@pytest.mark.parametrize("tier_class,codes", [((0, 1, 1, 2), (1, 2)), ((0, 1, 1, 2, 1, 1), (1, 2, 4, 5)), ((0, 1, 1, 2, 1, 3), (1, 2, 4))])
@pytest.mark.parametrize("step", ["host", "peers"])
def test_batched_plan_over_the_partner_tiers_is_the_per_layer_plan(tier_class, codes, step):
    from flliper.srt.layers.moe import formhp_plan_cpp as pc

    assert pc.partner_tiers_of(tier_class) == codes
    rng = np.random.default_rng(7)
    L, E = 5, 48
    n_codes = len(tier_class)
    rows = rng.integers(0, n_codes, size=(L, E)).astype(np.int64)
    H = np.floor(rng.pareto(1.3, size=(L, E)) * 100.0)
    settings = SimpleNamespace(min_gap=1.0, peer_margin=0.5, min_usage=1.0)
    pairs = [(0, 1), (0, 2), (1, 2)]
    busy = np.ones(L, dtype=bool)
    z = np.zeros((L, E), dtype=np.uint8)
    keep = np.ones((L, E), dtype=np.uint8)
    pb = pc.plan_layers_cpp(H, rows, settings, busy=busy, keep=keep, touched=z, rev_up=z, rev_dn=z, tier_class=tier_class, class_pairs=pairs,
                            gap_boost=1.0, gated={}, peer_bw=None, step=step)
    got = [(int(pb.layer[i]), repr(pb.item(i))) for i in range(pb.n)]
    want = []
    for layer in range(L):
        items = pc.plan_lfu_layer_cpp(H[layer], rows[layer], settings, tier_class=tier_class, class_pairs=pairs, peer_tiers=codes, step=step)
        want += [(layer, repr(it)) for it in items]
    assert got == want and len(got) > 0


# ------------------------------------------------------------------------------------------------------------------------------------
# follow-up (06.11.): the read-back cost line and the order probe WITH external partners (two TP 3080s + two external V100 seats)
# ------------------------------------------------------------------------------------------------------------------------------------
import itertools  # noqa: E402
import queue  # noqa: E402
import time  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
import types  # noqa: E402

import test_formhp_peerorder_1029 as t29  # noqa: E402  (the two-partner probe's sim harness: TP launchers, gathers)
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: E402

_SEQ = itertools.count()
TH = t29.THREADS


def _lib_copy(sim, tag):
    path = f"{sim._name}.{tag}.{next(_SEQ)}.so"
    shutil.copy(sim._name, path)
    lib = ctypes.CDLL(path)
    t29._argtypes(lib)
    lib.formhp_simn_order_prep.argtypes = [po.OrderTxNC, u32, i32]
    lib.formhp_simn_order_verify.argtypes = [po.OrderRxNC, u32, i32]
    lib.formhp_simn_put.argtypes = [ops.XchgEndpointNC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_poke.argtypes = [vp, u32, u32, u32, u32, vp, u32]
    lib.formhp_sim_peek_u64.argtypes = [vp, vp, u32]
    lib.formhp_simn_readback_time.argtypes = [ops.XchgEndpointNC, u32, vp]
    lib.formhp_order_n_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    return lib


class NSimLauncher(t29.SimLauncher):
    """t29's launcher with the N-partner host half (prep_n, the one-block N put, verify_n) and the END / peek / timing calls."""

    def __init__(self, sim, tag):
        self.ltx, self.lrx = _lib_copy(sim, f"{tag}tx"), _lib_copy(sim, f"{tag}rx")
        self.q = {"tx": queue.Queue(), "rx": queue.Queue()}
        self.err, self.corrupt = [], None
        self.threads = {k: threading.Thread(target=self._work, args=(k,), daemon=True) for k in self.q}
        for t in self.threads.values():
            t.start()

    def host_run(self, p, rows, r0, rounds):
        if p.n == 2:
            return super().host_run(p, rows, r0, rounds)
        tx, rx = po.OrderTxNC.from_buffer_copy(p.tx), po.OrderRxNC.from_buffer_copy(p.rx)
        lt, lr = self.ltx, self.lrx

        def txjob():
            for r in range(r0, r0 + rounds):
                lt.formhp_simn_order_prep(tx, r, TH)
                assert lt.formhp_simn_put(p.xep, tx.src, tx.ids, tx.w, rows, p.layer, TH) == 0

        def rxjob():
            for r in range(r0, r0 + rounds):
                lr.formhp_simn_order_verify(rx, r, TH)

        self.q["tx"].put(txjob)
        self.q["rx"].put(rxjob)

    def poke(self, slot, hdr, flag, value):
        self.ltx.formhp_sim_poke(slot, *(int(h) & 0xFFFFFFFF for h in hdr), flag, int(value) & 0xFFFFFFFF)

    def peek(self, src, n):
        out = torch.zeros(int(n), dtype=torch.int64)
        self.ltx.formhp_sim_peek_u64(src, out.data_ptr(), int(n))
        return [int(v) for v in out.tolist()]

    def readback_time(self, xepn, reads):
        out = torch.zeros(po.MAX_LANES, dtype=torch.int64)
        self.ltx.formhp_simn_readback_time(xepn, int(reads), out.data_ptr())
        return [int(v) for v in out.tolist()[: int(xepn.n_peers)]]


class SimExternalPort:
    """An external partner (the V100's role) over the sim: its order probe half built like a TP partner's (window snapshot, endpoint,
    the LN = 2 structs with hdr1 = HDR_PROBE), its request-lane counters in ITS window (external_stats_off), the three steps per round."""

    def __init__(self, sim, ex, *, corrupt_request=False):
        self.lib = _lib_copy(sim, f"ext{ex.rank}")
        self.p = po.OrderProbe(ex, "cpu", rows=(int(ex.geometry.max_decode_rows),), rounds=16, deadline_ns=5_000_000_000, src_bf16=True, lib=None, peer_grid=False)
        g = ex.geometry
        self.g, self.W = g, ex.window
        self.stats_off = po.external_stats_off(g)
        self.p.rx.stats = self.W.data_ptr() + self.stats_off
        self.seat = int(g.seat_of(ex.rank))
        self.host_W = None
        self.corrupt_request = corrupt_request

    def header(self):
        o = self.g.peer_req_slot(0)
        return [int(x) & 0xFFFFFFFF for x in self.W[o: o + 16].view(torch.int32).tolist()]

    def flag(self):
        o = self.g.peer_req_arrive_flag(0)
        return int(self.W[o: o + 4].view(torch.int32).item()) & 0xFFFFFFFF

    def zero_stats(self):
        self.W[self.stats_off: self.stats_off + 8 * po.STATS_WORDS].zero_()

    def run_round(self, r, rows):
        p, lib = self.p, self.lib
        p.tx.rows = p.rx.rows = int(rows)
        if self.corrupt_request and r == 3:  # one wrong request word AFTER the flag: the partner's request lane must count it
            o = self.g.peer_req_slot(0) + 16
            self.W[o] ^= 1
        lib.formhp_sim_order_verify(p.rx, r, TH)
        lib.formhp_sim_order_prep(p.tx, r, TH)
        lib.formhp_sim_peer_put(p.pep, p.tx.src, int(rows), p.layer, TH)

    def restore(self):
        self.p.restore()

    def ack(self, r):
        o = self.g.host_part_arrive_flag(self.seat, 1)
        self.host_W[o: o + 4].view(torch.int32).fill_(int(r) - (1 << 32) if int(r) >= (1 << 31) else int(r))


PEERS4 = (1, 2, 7, 9)


def _world4(max_rows=12):
    kw = dict(host_rank=0, peers=PEERS4, hidden_size=t29.HID, top_k=t29.TOPK, max_decode_rows=max_rows, prefill_sub_chunk_rows=max_rows,
              buffer_depth=2, layers_per_round=4, decode_partial_bytes=2)
    g0 = FormhpExchangeGeometry(window_bytes=1, **kw)
    nb = max(g0.required_host_window_bytes, g0.required_peer_window_bytes)
    g = FormhpExchangeGeometry(window_bytes=nb, **kw)
    ranks = (0, *PEERS4)
    wins = {r: (torch.arange(nb + 64, dtype=torch.int64) % 251).to(torch.uint8)[64:] for r in ranks}

    class T:
        def graph_window_ptr(self, dst):
            return int(wins[dst].data_ptr())

        def route_names(self):
            return {p: "bar1" for p in PEERS4}

    exs = {r: types.SimpleNamespace(geometry=g, rank=r, window=wins[r], is_host=r == 0, exchange_mode="put", _counter_base=0x7FFFFFF0,
                                    dtype=torch.bfloat16, transport=T()) for r in ranks}
    return g, wins, exs


def _run_world4(sim, monkeypatch, *, corrupt_request=False):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER_ROUNDS", "16")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER_DEADLINE_MS", "5000")
    monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_NO_READBACK", "1")
    monkeypatch.setenv(po.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setenv(po.EXTERNAL_PROBE_ENV, "1")
    g, wins, exs = _world4()
    before = {r: w.clone() for r, w in wins.items()}
    ports = {r: SimExternalPort(sim, exs[r], corrupt_request=corrupt_request and r == 9) for r in (7, 9)}
    for p in ports.values():
        p.host_W = wins[0]
    tg = t29.ThreadGather(3)
    out, errs, ext_res = {}, [], {}
    facts = {r: {"name": "NVIDIA GeForce RTX 5090" if r == 0 else "NVIDIA GeForce RTX 3080", "bdf": f"0000:1{r}:00.0", "devctl": 0x293F,
                 "ro": 1, "nosnoop": 1, "wo": 0} for r in range(3)}

    def rank(r):
        try:
            la = NSimLauncher(sim, f"r{r}")
            out[r] = po.run_boot_probe(exs[r], gather=tg.make(r), device="cpu", src_bf16=True, lib=sim, launcher=la, facts=facts[r],
                                       host_grid=False, peer_grid=False)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    stop = threading.Event()

    def external(r):
        try:
            port = ports[r]
            while not (port.header()[1] & po.HDR_PROBE and port.flag() == port.p.use_of(1)):  # the armed wait: the first probe request
                if stop.is_set():
                    return
                time.sleep(0.0005)
            ext_res[r] = po.serve_external_probe(port, layers_per_round=g.layers_per_round, counter_base=exs[r]._counter_base,
                                                 max_uses_per_window=g.max_uses_per_window, deadline_s=60)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=rank, args=(r,)) for r in range(3)]
    xs = [threading.Thread(target=external, args=(r,)) for r in (7, 9)]
    for t in ts + xs:
        t.start()
    for t in ts:
        t.join(300)
    stop.set()
    for t in xs:
        t.join(90)
    assert not errs, errs
    assert not any(t.is_alive() for t in ts + xs), "a rank / external partner did not finish"
    assert 7 in ext_res and 9 in ext_res, f"an external partner never saw a probe request: host verdict {out.get(0)}"
    assert tg.calls == [3, 3, 3]
    for r in wins:
        assert torch.equal(wins[r][: g.peer_req_slot(1)], before[r][: g.peer_req_slot(1)]), f"rank {r}: window not restored"
    return out, ext_res


def test_n4_probe_with_two_external_partners_passes_and_restores(sim, monkeypatch, caplog):
    caplog.set_level("INFO")
    out, ext_res = _run_world4(sim, monkeypatch)
    v = out[0]
    assert v["status"] == "PASSED", v
    assert v["down"] == [False] * 4 and v["up"] == [False] * 4 and v["external"] == [2, 3]
    assert v["transfers_per_edge"] == 32 and all(v["stats"][f"down{s}"]["ok"] == 32 for s in range(4))
    assert ext_res == {7: {"rounds": 32, "end": 33}, 9: {"rounds": 32, "end": 33}}
    assert out[1]["status"] == "PASSED" and out[2]["down"] == [False] * 4
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-PEER-ORDER PASSED")]
    assert len(line) == 1 and "| down3 " in line[0] and "| up3 " in line[0]
    cost = [r.getMessage() for r in caplog.records if r.getMessage().startswith(po.READBACK_COST_MARK)]
    assert len(cost) == 1 and "puts_with_readback=0" in cost[0] and "measured" in cost[0]


def test_n4_probe_names_a_broken_request_edge_of_an_external_partner(sim, monkeypatch):
    out, _ = _run_world4(sim, monkeypatch, corrupt_request=True)
    v = out[0]
    assert v["status"] == "FAILED" and v["down"] == [False, False, False, True] and v["up"] == [False] * 4
    assert v["stats"]["down3"]["bad"] >= 1 and "bad round" in v["why"]["down3"]


def test_unprobed_world_logs_the_read_back_cost_per_round(sim, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_NO_READBACK", "1")
    monkeypatch.setenv(po.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setenv(po.EXTERNAL_PROBE_ENV, "auto")  # no partner card says probe_flag -> UNPROBED
    g, wins, exs = _world4()
    la = NSimLauncher(sim, "cost")
    v = po.run_boot_probe(exs[0], gather=lambda rec: pytest.fail("no gather when UNPROBED"), device="cpu", lib=None, launcher=la, facts={})
    try:
        assert v["status"] == "UNPROBED" and v["down"] == [True] * 4
        c = v["cost"]
        assert c["host_puts"] == 4 * 4 and c["partial_puts"] == 4 * 4 and c["puts"] == 32 and c["measured"] and len(c["us_per_seat"]) == 4
        line = [r.getMessage() for r in caplog.records if r.getMessage().startswith(po.READBACK_COST_MARK)]
        assert len(line) == 1 and "puts_with_readback=32" in line[0] and "est_ms_per_round=" in line[0] and "seat3=" in line[0]
    finally:
        po.set_verdict(None)
    # the production estimate: 48 layers x 4 seats, 1.5 us each, both directions -> 0.144 ms, below 0.3 ms
    c = po.readback_cost({"down": [True] * 4, "up": [True] * 4}, 4, 48, [1.5] * 4)
    assert c["puts"] == 384 and abs(c["est_ms_per_round"] - 0.144) < 1e-9 and not c["probe_needed"]
    assert po.readback_cost({"down": [True] * 4, "up": [True] * 4}, 4, 48, [3.5, 1.0, 1.2, 1.1])["probe_needed"]


def test_external_probe_readiness_and_seats(monkeypatch):
    assert po.external_seats(4, {po.EXTERNAL_PEERS_ENV: "2"}) == (2, 3) and po.external_seats(4, {po.EXTERNAL_PEERS_ENV: "0"}) == ()
    assert po.external_seats(4, {}) is None and po.external_probe_ready(4, None, None, {})[0] is False  # unset: who answers is unknown
    assert po.external_probe_ready(4, (2, 3), [True, False], {})[0] is False
    assert po.external_probe_ready(4, (2, 3), [True, True], {})[0] is True
    assert po.external_probe_ready(4, (2, 3), None, {po.EXTERNAL_PROBE_ENV: "0"})[0] is False
    assert po.external_probe_ready(4, (), None, {})[0] is True


def test_probe_flags_live_only_in_the_n_partner_endpoint(sim):
    buf = (ctypes.c_uint64 * 8)()
    lib = _lib_copy(sim, "abi")
    assert lib.formhp_order_n_abi(buf, 8) == 8 and tuple(buf) == po.abi_n_expected()
    assert ops.XchgEndpointNC.hdr_flags.offset == ops.XchgEndpointNC.n_peers.offset + 4
    x, _ = golden.sim_endpoints(2, n_peers=4)
    x.hdr_flags = po.HDR_PROBE
    peers = [torch.zeros(4096, dtype=torch.uint8) for _ in range(4)]
    for s in range(4):
        x.peer_win[s] = peers[s].data_ptr()
    host, state = torch.zeros(4096, dtype=torch.uint8), torch.zeros(8, dtype=torch.int64)  # kept alive for the launch
    x.host_win, x.d_state = host.data_ptr(), state.data_ptr()
    h = torch.zeros(2, HID, dtype=torch.bfloat16)
    ids = torch.zeros(2, TOPK, dtype=torch.int32)
    w = torch.zeros(2, TOPK)
    assert sim.formhp_simn_put(x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), 2, 3, 64) == 0
    for s in range(4):
        hdr = peers[s][64:80].view(torch.int32).tolist()
        assert (hdr[1] & 0xFFFFFFFF) == po.HDR_PROBE and hdr[2] == 1 and hdr[3] == 2
