# SPDX-License-Identifier: Apache-2.0
"""formhp-peerzc-1031 (a stage that refuses a format is a defect):
the 3080s' zero-copy share exists for the FORMAT path too (``zc_wfmt() < 0``: GGUF, grouped / AWQ ...).

  * the board's layout plans WHERE every layer's rows will sit (``ColdShare.regions``) -- the captured peer window bakes the mapped view's
    address before the host relocated / published; ``fmt_rows_ok`` is the pure function host and peer share about which rows a 3080 owns;
  * ``PeerZc`` of the format path: one mapped strided view per layer built at ATTACH, the format's own kernel (``zc_row_moe``), the slot
    path's board protocol (split kernel, owner tables, ring, scales, READY word), the card self-test, the bf16 fold, ``warm_fmt``;
  * the host side: arena registration before the views (Triton rejects pageable pointers), views only over addressable memory, the
    peers' rows planned from ``fmt_rows_ok``, one arithmetic word for host and peers;
  * the slot path (NVFP4 / INT4) is untouched.

CPU only (Triton interpreter), one file, plain pytest, never -n. The card-side checks are test/manual/formhp_peerzc_gpu_check_1031.py.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.expfmt.descriptor import FormatDescriptor as FD
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import flliper.srt.expfmt.formats.grouped as G  # noqa: E402

D = FD("int-sym", 3, 32, "float16", "ct-pack-quantized")
H, I, K, R, L = 128, 64, 4, 6, 2


def _experts(n, seed=3, i=I):
    g = torch.Generator().manual_seed(seed)
    return [gc.cpu_rows(D, gc.synthetic_record(D, i, H, g), gc.synthetic_record(D, i, H, g), gc.synthetic_record(D, H, i, g))
            for _ in range(n)]


def _door(ex, x, slots, w):
    """The CPU door: per token o = fma(w, y, o) over the live slots in ascending k."""
    T, KK = slots.shape
    out = torch.zeros(T, H)
    for t in range(T):
        o = torch.zeros(H, dtype=torch.float32)
        for k in range(KK):
            s = int(slots[t, k])
            if s >= 0:
                y = gc.expert_forward(ex[s], x[t:t + 1], D)[0]
                o = (float(w[t, k]) * y.double() + o.double()).float()
        out[t] = o
    return out


def _near(a, b, rel=2e-6):
    r = float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))
    assert r < rel, r


def _copy(rows):
    return [gc.GroupedCpuRows(e.gu.clone(), e.down.clone(), e.n_embd, e.n_ff) for e in rows]


@pytest.fixture
def fmt_world(monkeypatch):
    """The host's CPU tier (grouped rows) relocated into a single-process shared board, published; the format path on every side."""
    from flliper.srt import formhp_expert_format as EF

    entry = G.make_entry(D)
    monkeypatch.setattr(G, "current", lambda: entry)
    monkeypatch.setattr(EF, "current", lambda: entry)
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setattr(Z, "zc_mode", lambda dev: 1)
    ex = _experts(R)
    arenas = {l: _copy(ex) for l in range(L)}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))

    def view_fn(ptr, shape, strides, device):
        return sh.flat.as_strided(shape, strides, int(ptr) - sh.base_ptr())

    monkeypatch.setattr(Z, "mapped_view", view_fn)
    PC.relocate_into_share(sh, arenas, threads=1)
    return types.SimpleNamespace(ex=ex, arenas=arenas, sh=sh, view_fn=view_fn)


def _peer(w, seat=0, **kw):
    return Z.PeerZc(w.sh, device="cpu", seat=seat, hidden=H, top_k=K, max_rows=8, z_max=8, ptr_fn=lambda p: int(p), **kw)


def _host(w, **kw):
    return Z.ZcHost(w.arenas, device="cpu", layers=L, hidden=H, top_k=K, max_rows=8, lib_obj=None, ptr_fn=lambda p: int(p), z_max=8,
                    share=w.sh, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# the board plans the lattice
# ---------------------------------------------------------------------------------------------------------------------
def test_layout_plans_the_regions_the_relocation_then_allocates(fmt_world):
    w = fmt_world
    sh = w.sh
    assert sh.regions() == {0: (2 * 2**20, R), 1: (4 * 2**20, R)}
    inside, outside = sh.publish(w.arenas)
    assert (inside, outside) == (L * R, 0)
    assert sh.fmt_rows_ok().all()
    assert sh.row_pitch == 10752 and sh.down_off == 7168
    for l, (start, n) in sh.regions().items():
        for r in range(n):
            assert tuple(int(v) for v in sh.offs[l, r]) == (start + r * sh.row_pitch, start + r * sh.row_pitch + sh.down_off)


def test_a_layer_with_another_row_shape_gets_its_own_region_and_does_not_move_the_plan_of_the_next_ones(monkeypatch):
    # formhp-coldshape-1031: the layout is per layer (GGUF types differ per layer); the old rule kept such a layer private
    ex, odd = _experts(R), _experts(R, i=128)
    arenas = {0: _copy(ex), 1: _copy(odd), 2: _copy(ex)}
    lay = PC.ColdShare.layout_for(arenas)
    assert sorted(lay["regions"]) == [0, 1, 2]   # layer 1 has another row shape: its own pitch
    assert lay["regions"][1][4] != lay["regions"][0][4] == lay["regions"][2][4]
    sh = PC.create_local(lay)
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["kept_private"] == 0 and rep["layers"] == 3
    inside, outside = sh.publish(arenas)
    assert (inside, outside) == (3 * R, 0)
    ok = sh.fmt_rows_ok()
    assert ok[0].all() and ok[1].all() and ok[2].all()   # the bump replay: every region sits where it was planned


def test_a_row_off_the_lattice_or_without_a_reserve_slot_is_not_a_peer_row(fmt_world):
    w = fmt_world
    sh = w.sh
    sh.publish(w.arenas)
    sh.offs[0, 2, 0] += 64   # a row published somewhere else than the planned lattice
    sh.offs[1, 3] = -1       # a row outside the file
    ok = sh.fmt_rows_ok()
    assert not ok[0, 2] and not ok[1, 3] and ok[0, 1] and ok[1, 2] and int(ok.sum()) == L * R - 2
    sh.layout.pop("regions")   # a layout of a host older than this table: no row is claimed
    assert not sh.fmt_rows_ok().any() and sh.regions() == {}


# ---------------------------------------------------------------------------------------------------------------------
# the host side
# ---------------------------------------------------------------------------------------------------------------------
def test_host_plan_gives_a_peer_only_rows_on_the_planned_lattice(fmt_world):
    w = fmt_world
    sh = w.sh
    sh.publish(w.arenas)
    sh.offs[0, 1, 0] += 64   # published off the planned lattice
    sh.zc_ctl[0] = sh.zc_ctl[1] = Z.ZC_READY
    zc = _host(w)
    assert zc.fmt_path and zc.share is sh
    assert zc.peers_ready() == (True, True)
    assert not zc.peer_ok[0, 1] and zc.peer_ok[0, 0] and zc.peer_ok[1, 1]
    assert zc.stats["peer_rows_ok"] == L * R - 1


def test_host_views_are_never_built_over_memory_the_driver_cannot_address(fmt_world):
    w = fmt_world
    w.sh.publish(w.arenas)
    zc = _host(w)
    assert zc._views and zc.ok_h.all() and zc.stats.get("unregistered", 0) == 0   # CPU world: no driver question
    seen = []

    def vis(ptr):
        seen.append(int(ptr))
        return (False, "cuPointerGetAttribute rc=1")

    # the AWQ boot of 31.10.: cudaHostGetDevicePointer answered for rows of an arena the host had not page-locked yet; Triton's
    # launcher then refused the pointer. With the driver's answer injected, no layer gets a view and no row is owned
    zc.visible_fn = vis
    zc._views.clear()
    zc._build_views()
    assert zc._views == {} and not zc.ok_h.any() and zc.stats["unregistered"] == L * R
    assert "rc=1" in zc.stats["unregistered_why"] and len(seen) == 2 * L   # gu and down base of each layer's view
    zc.visible_fn = lambda p: (True, "ok")
    zc.ok_h[:] = True
    zc._build_views()
    assert sorted(zc._views) == [0, 1]


def test_register_arenas_pins_each_distinct_mapping_once_and_the_cold_pin_then_counts_it(fmt_world, monkeypatch):
    from flliper.srt.layers.moe import formhp_cold_stream as CS
    from flliper.srt.layers.moe import formhp_transport as TR

    w = fmt_world
    calls = []

    def reg(addr, size):
        calls.append((addr, size))
        TR._REGISTERED[addr] = size
        return True

    try:
        rep = Z.register_arenas(w.arenas, register=reg)
        assert rep["arenas"] == 1 and rep["registered"] == 1 and rep["failed"] == 0 and rep["bytes"] == w.sh.size and len(calls) == 1
        assert TR.is_registered_range(*calls[0]) and not TR.is_registered_range(calls[0][0], calls[0][1] + 1)
        # the cold stream's pin finds the range registered: pinned, never a tolerated 712
        fake_rt = types.SimpleNamespace(cudaHostRegister=lambda *a: (_ for _ in ()).throw(AssertionError("registered twice")))
        monkeypatch.setattr(torch.cuda, "cudart", lambda: fake_rt)
        pin = CS.pin_cold_arenas(w.arenas)
        assert (pin.arenas, pin.pinned, pin.failed) == (1, 1, 0) and pin.pinned_bytes == w.sh.size
    finally:
        TR._REGISTERED.clear()
    bad = Z.register_arenas(w.arenas, register=lambda a, s: False)
    assert bad["failed"] == 1 and bad["registered"] == 0


def test_the_arithmetic_word_of_the_format_path_is_one_for_host_and_peers():
    # the GGUF tier's CPU arithmetic is a8, a 3080's environment default a16: the format path must not care
    assert Z.arith_code(True, -1) == Z.arith_code(False, -1) == Z.ZC_ARITH_FMT | (0xFF << 8)
    assert Z.arith_name(Z.arith_code(True, -1)) == "fmt/wfmt255"
    # the slot path's words are unchanged
    assert Z.arith_code(True, 0) == Z.ZC_ARITH_A16 and Z.arith_code(False, 0) == Z.ZC_ARITH_A8
    assert Z.arith_code(True, 1) == Z.ZC_ARITH_A16 | (1 << 8)


def test_check_zc_card_names_a_format_without_a_kernel_for_the_card(monkeypatch):
    from flliper.srt import formhp_expert_format as EF
    from flliper.srt.expfmt import counters

    asked = []

    class Fmt:
        def stage_kernel(self, stage, cc=None):
            asked.append((stage, cc))
            if cc == 61:
                raise EF.FormatStageRefused("stage zc has no kernel for k-quant on sm_61")
            return types.SimpleNamespace(name="k")

    monkeypatch.setattr(EF, "current", lambda: Fmt())
    monkeypatch.setattr(counters, "card_of", lambda dev: {"a": "sm86", "b": "sm120", "c": "sm61", "d": "cpu"}[dev])
    Z.check_zc_card("a")
    Z.check_zc_card("b")
    Z.check_zc_card("d")   # off a card: nothing to ask
    with pytest.raises(Z.ZcUnavailable, match="sm_61"):
        Z.check_zc_card("c")
    assert asked == [("zc", 86), ("zc", 120), ("zc", 61)]


# ---------------------------------------------------------------------------------------------------------------------
# the peer
# ---------------------------------------------------------------------------------------------------------------------
def test_peer_format_path_builds_its_views_at_attach_before_the_host_published(fmt_world):
    w = fmt_world   # relocated, NOT published: the captured window bakes the addresses now
    sh = w.sh
    assert not sh.active
    pz = _peer(w)
    assert pz.fmt_path and pz.wfmt < 0 and sorted(pz._views) == [0, 1] and not pz.ready
    base = sh.base_ptr()
    for l, (start, n) in sh.regions().items():
        gv, dv, r0, gp0, st, dp0, st2 = pz._views[l]
        assert r0 == 0 and gp0 == base + start and dp0 == gp0 + sh.down_off and st == st2 == sh.row_pitch
        assert tuple(gv.shape) == (n,) + tuple(sh.gu_shape) and tuple(dv.shape) == (n,) + tuple(sh.down_shape)
        sh.publish(w.arenas)
        for r in range(n):   # the views read exactly the rows the host's arena objects hold
            assert torch.equal(gv[r], w.arenas[l][r].gu) and torch.equal(dv[r], w.arenas[l][r].down)
    assert Z.PeerZc.fmt_path is False   # the slot path's class default is unchanged


def test_peer_format_path_without_a_region_table_or_a_visible_arena_is_refused_by_name(fmt_world, monkeypatch):
    w = fmt_world
    regions = w.sh.layout.pop("regions")
    with pytest.raises(Z.ZcUnavailable, match="region table"):
        _peer(w)
    w.sh.layout["regions"] = regions
    monkeypatch.setattr(Z, "device_visible", lambda p: (False, "cuPointerGetAttribute rc=1"))
    pz = None
    cuda_like = types.SimpleNamespace(type="cuda")   # the visibility question exists only on a card
    pz = Z.PeerZc.__new__(Z.PeerZc)
    pz.share, pz.device, pz.base_dev, pz.view_fn, pz.L, pz.R, pz._views = w.sh, cuda_like, 1, Z.mapped_view, L, R, {}
    with pytest.raises(Z.ZcUnavailable, match="not page-locked"):
        pz._build_views()


def test_peer_activation_runs_the_card_selftest_and_writes_ready(fmt_world):
    w = fmt_world
    sh = w.sh
    sh.publish(w.arenas)
    Z.publish_zc_arith(sh, host_a16=False)   # the GGUF-like host word (a8); the peer's environment says a16: the format path ignores both
    pz = _peer(w, seat=1)
    assert pz.activate() is True and pz.ready
    assert int(sh.zc_ctl[1]) == Z.ZC_READY and int(sh.zc_ctl[2 + 1]) == L * R and pz.rows_mapped == L * R
    assert pz.ok_h.shape == (L, R) and pz.ok_h.all()


def test_peer_activation_refuses_a_foreign_arithmetic_word_and_a_bad_card_selftest(fmt_world, monkeypatch):
    w = fmt_world
    sh = w.sh
    sh.publish(w.arenas)
    Z.publish_zc_arith(sh, host_a16=False)
    sh.zc_ctl[Z.ZC_CTL_ARITH_SEAT + 0] = Z.arith_code(True, 0)   # the host assigned a slot-kernel word to seat 0
    pz = _peer(w, seat=0)
    assert pz.activate() is False and pz.failed and "arithmetic mismatch" in pz.failed and int(sh.zc_ctl[0]) != Z.ZC_READY
    pz1 = _peer(w, seat=1)
    real = G._GroupedOps.zc_row_moe

    def broken(layer, gu, dn, hs, slots, weights, sg=None, su=None, sd=None):
        return real(layer, gu, dn, hs, slots, weights, sg, su, sd) + 1e-3   # a kernel that disagrees with itself
    # the mapped call and the reference call both go through the ops: make only the SECOND (reference) one differ
    n = {"i": 0}

    def flaky(*a, **kw):
        n["i"] += 1
        return broken(*a, **kw) if n["i"] % 2 == 0 else real(*a, **kw)

    monkeypatch.setattr(G._GroupedOps, "zc_row_moe", staticmethod(flaky))
    assert pz1.activate() is False and "card self-test FAILED" in pz1.failed and int(sh.zc_ctl[1]) != Z.ZC_READY


def test_peer_compute_add_layer_and_fold_equal_the_door(fmt_world):
    w = fmt_world
    sh = w.sh
    sh.publish(w.arenas)
    Z.publish_zc_arith(sh, host_a16=False)
    pz = _peer(w, seat=0)
    assert pz.activate()
    g = torch.Generator().manual_seed(9)
    T = 5
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    slots = torch.tensor([[1, 2, -1, 4], [3, 1, 0, -1], [-1, -1, -1, -1], [5, 5, 2, 3], [0, -1, 4, 1]], dtype=torch.int32)
    wt = torch.rand(T, K, generator=g)
    # the board scales / owner tables are the host's: hand the slots over as the split would
    for i, tab in enumerate((pz.tab_sg, pz.tab_su, pz.tab_sd)):
        tab[0, :] = torch.from_numpy(sh.zc_scale[i, 0].copy())
    want = _door(w.ex, x, slots, wt)
    total = torch.zeros(T, H)
    pz.compute(0, x, slots, wt)
    pz.add(0, x, slots, wt, total)
    _near(total, want)
    assert not pz._part   # nothing left behind between compute and add
    # the bf16 fold == the three steps (zero_ + add + add_)
    part = (torch.randn(T, H, generator=g) * 3).to(torch.bfloat16)
    ref = part.clone()
    acc = torch.zeros(T, H)
    pz.compute(0, x, slots, wt)
    pz.add(0, x, slots, wt, acc)
    ref.add_(acc)
    got = part.clone()
    pz.compute(0, x, slots, wt)
    pz.add_bf16(0, x, slots, wt, got)
    assert torch.equal(ref.view(torch.int16), got.view(torch.int16)) and not pz._part
    ok, why = pz.fold_selftest()
    assert ok and pz.fold_ok and "format path" in why, why
    with pytest.raises(Z.ZcUnavailable, match="fp32"):
        pz.layer(0, x, slots, wt, torch.zeros(T, H, dtype=torch.bfloat16), torch.zeros(1, dtype=torch.int64))


def test_warm_fmt_runs_the_kernel_once_per_layer_and_size(fmt_world, monkeypatch):
    w = fmt_world
    pz = _peer(w)
    calls = []
    real = pz._fmt_compute
    monkeypatch.setattr(pz, "_fmt_compute", lambda l, x, s, wt: (calls.append((l, int(x.shape[0]), int((s >= 0).sum()))), real(l, x, s, wt))[1])
    ok, why = pz.warm_fmt(tokens=(1, 3))
    assert ok and sorted({c[0] for c in calls}) == [0, 1] and sorted({c[1] for c in calls}) == [1, 3, 8]
    assert all(c[2] == c[1] for c in calls)   # one live lane per token: the real kernels run, not the dead-lane early exit
    monkeypatch.setattr(pz, "_fmt_compute", lambda *a: (_ for _ in ()).throw(RuntimeError("module load refused")))
    with pytest.raises(Z.ZcUnavailable, match="warm-up failed.*module load refused"):
        pz.warm_fmt(tokens=(1,))


def test_attach_peer_zc_names_a_failed_warmup_and_attaches_a_warm_format_path(fmt_world, monkeypatch, caplog):
    w = fmt_world
    monkeypatch.setattr(Z, "_SHARE", w.sh)
    monkeypatch.setattr(Z, "lib", lambda: None)
    ex = types.SimpleNamespace(rank=1, geometry=types.SimpleNamespace(seat_of=lambda r: 0, hidden_size=H, top_k=K, max_decode_rows=8))
    peer = types.SimpleNamespace(exchange=ex)
    state = {"warm": None}

    class Stub:
        fmt_path = True

        def __init__(self, share, **kw):
            pass

        def warm_fmt(self):
            if state["warm"] is None:
                raise Z.ZcUnavailable("format path warm-up failed (RuntimeError: module load refused)")
            return True, state["warm"]

    monkeypatch.setattr(Z, "PeerZc", Stub)
    dev = torch.device("cuda", 0)   # a device object only: nothing is allocated (the stub)
    with caplog.at_level("INFO"):
        assert Z.attach_peer_zc(peer, device=dev) is None and not hasattr(peer, "zc")
        assert "peer seat 0 off" in caplog.text and "module load refused" in caplog.text
        caplog.clear()
        state["warm"] = "2 layer views warm at window sizes [1, 8]"
        got = Z.attach_peer_zc(peer, device=dev)
    assert isinstance(got, Stub) and peer.zc is got
    assert "peer seat 0 attached (rank 1), format path (2 layer views warm" in caplog.text


# ---------------------------------------------------------------------------------------------------------------------
# the whole protocol: host + two peers + the door compute every CPU lookup exactly once
# ---------------------------------------------------------------------------------------------------------------------
def test_every_cpu_lookup_of_the_format_path_is_computed_exactly_once_by_door_host_and_two_peers(fmt_world):
    w = fmt_world
    sh = w.sh
    sh.publish(w.arenas)
    Z.publish_zc_arith(sh, host_a16=False)
    peers = [_peer(w, seat=s) for s in (0, 1)]
    assert all(p.activate() for p in peers)
    zc = _host(w)
    zc.split_captured = True
    assert zc.peers_ready() == (True, True)
    E = 3 * R
    tier = np.zeros((L, E), dtype=np.int64)
    cpu_row = np.full((L, E), -1, dtype=np.int64)
    for l in range(L):
        for j, e in enumerate(range(E - R, E)):
            tier[l, e], cpu_row[l, e] = 3, j
    heat = np.ones((L, E))
    heat[:, E - R:] = np.arange(R, 0, -1)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0})
    assert zc.stats["owned_peer"] > 0
    # give the 5090 row 0 of every layer as well (the cost model of this tiny world sends every owned row to the 3080s): four owners
    zc.owner_h[:, 0] = Z.OWNER_HOST
    zc.owner.copy_(torch.from_numpy(zc.owner_h.copy()))
    sh.zc_owner[zc._sel][:, :] = zc.owner_h
    host_lanes = 0
    g = torch.Generator().manual_seed(21)
    rnd = 7
    zc.announce(rnd)
    for l in range(L):
        T = 6
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
        slots = torch.randint(-1, R, (T, K), generator=g, dtype=torch.int32)
        wt = torch.rand(T, K, generator=g)
        door, mine = zc.split(l, slots)
        rt = torch.tensor([rnd], dtype=torch.int64)
        total = torch.zeros(T, H)
        zc.compute(l, x, mine, wt)
        zc.add(l, x, mine, wt, total)
        n_lane = (door >= 0).int() + (mine >= 0).int()
        host_lanes += int((mine >= 0).sum())
        for p in peers:
            part = torch.zeros(T, H)
            p_mine = p.split(l, slots, rt)
            p.layer(l, x, slots, wt, part, rt)
            total += part
            n_lane = n_lane + (p_mine >= 0).int()
        assert torch.equal(n_lane, (slots >= 0).int())   # exactly once, nothing lost, nothing twice
        total += _door(w.ex, x, door, wt)                  # the door's share
        _near(total, _door(w.ex, x, slots, wt), rel=5e-6)
    assert host_lanes > 0   # the 5090's share took part too


def test_the_slot_path_peer_is_unchanged_by_the_format_path_wiring():
    # NVFP4: zc_wfmt() == 0 -> no views, no check_zc_card, the class default, the slot kernels' tables at activation
    pz = Z.PeerZc.__new__(Z.PeerZc)
    assert Z.PeerZc.fmt_path is False and not hasattr(pz, "_views")
    assert Z.PeerZc.compute is Z.ZcHost.compute and Z.PeerZc.add is Z.ZcHost.add and Z.PeerZc._args is Z.ZcHost._args
