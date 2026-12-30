# SPDX-License-Identifier: Apache-2.0
"""formhp-coldshape-1031 (a stage fixed to ONE row form is a defect):
the shared CPU arena (``ColdShare``) carries the row form of EVERY layer -- ``layout["regions"][layer] = (offset, rows, gu_shape,
down_shape, pitch)``.

Boot evidence (GGUF, boot_weg2_dkrnfggufbbar1sw310311322_a1152642b4_1031_132322.D.log): ``FORMHP-PEERCOLD arena relocated into the shared
file: layers=43 experts=1547 ... kept_private=440 private_maps_closed=43`` -- gate/up IQ3_S x47 + IQ4_XS x1, down IQ4_NL x43 + Q8_0 x5: the five
layers with another row form stayed private (no 3080 read their cold rows, the host held them twice).

  * a uniform format (NVFP4, grouped) yields byte for byte the file it always did (``_legacy_layout_for`` = the pre-1031 algorithm);
  * layers with other row forms are planned, relocated, published and on the peers' lattice (``kept_private == 0``);
  * the peer's mapped views, ``expert_view``, ``fmt_rows_ok`` and the ring size take the layer's own form.

CPU only (Triton interpreter), one file, plain pytest, never -n.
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

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import flliper.srt.expfmt.formats.grouped as G  # noqa: E402

D = FD("int-sym", 3, 32, "float16", "ct-pack-quantized")
H, K, R = 128, 4, 5
MIB2 = 2 * 2**20


def _experts(n, i, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [gc.cpu_rows(D, gc.synthetic_record(D, i, H, g), gc.synthetic_record(D, i, H, g), gc.synthetic_record(D, H, i, g))
            for _ in range(n)]


def _copy(rows):
    return [gc.GroupedCpuRows(e.gu.clone(), e.down.clone(), e.n_embd, e.n_ff) for e in rows]


def _legacy_layout_for(cpu_arenas):
    """The layout algorithm before formhp-coldshape-1031 (verbatim): ONE row form for every layer, a layer with another one private."""
    a64 = lambda n: (int(n) + 63) // 64 * 64  # noqa: E731
    al = lambda n, a=2 << 20: (int(n) + a - 1) // a * a  # noqa: E731
    layers = sorted(int(l) for l in cpu_arenas)
    L = (max(layers) + 1) if layers else 0
    Rr = max((len(v) for v in cpu_arenas.values()), default=0)
    e0 = next((v[0] for v in cpu_arenas.values() if len(v)), None)
    gu, dn = tuple(e0.gu.shape), tuple(e0.down.shape)
    per = a64(int(np.prod(gu))) + a64(int(np.prod(dn)))
    board = PC.HEADER_BYTES + sum(a64(n) for n in (L * (Rr + 1) * 8, 2 * L * 2 * 8, PC.N_CARDS * PC.N_ST * 8, L * Rr * 2 * 4,
                                                    L * Rr * 2 * 8, L * 8, 2 * L * Rr, 3 * L * Rr * 4, PC.ZC_RING * 8, PC.ZC_CTL * 8))
    data = sum(al(per * PC.n_shared(cpu_arenas[l])) for l in cpu_arenas)
    regions, bump = {}, al(board)
    for l in sorted(int(x) for x in cpu_arenas):
        lst = cpu_arenas[l]
        n = PC.n_shared(lst)
        if not n or any(tuple(e.gu.shape) != gu or tuple(e.down.shape) != dn for e in lst[:n]):
            continue
        start = al(bump)
        regions[l] = (start, n)
        bump = start + per * n
    return {"layers": L, "rows": Rr, "gu_shape": gu, "down_shape": dn, "size": al(board) + data, "expert_bytes": per, "regions": regions}


def _legacy_bytes(share, arenas, layer):
    """What the pre-1031 relocation wrote into the layer's region: row r at r * pitch, gu then down, each zero padded to 64 B."""
    a64 = lambda n: (int(n) + 63) // 64 * 64  # noqa: E731
    out = bytearray()
    for e in arenas[layer]:
        g, d = e.gu.reshape(-1).numpy().tobytes(), e.down.reshape(-1).numpy().tobytes()
        out += g + b"\0" * (a64(len(g)) - len(g)) + d + b"\0" * (a64(len(d)) - len(d))
    return bytes(out)


def _ggml_arenas(n_layers=3, rows=4):
    import test_formhp_prefill_stream_1026 as ps

    return {l: [ps.expert(100 * l + 10 * i + 1) for i in range(rows)] for l in range(n_layers)}


# ---------------------------------------------------------------------------------------------------------------------
# a uniform format: the file it always was
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("make", ["ggml", "grouped"])
def test_a_uniform_format_yields_byte_for_byte_the_layout_it_always_did(make):
    arenas = _ggml_arenas() if make == "ggml" else {l: _copy(_experts(R, 64)) for l in range(4)}
    new, old = PC.ColdShare.layout_for(arenas), _legacy_layout_for(arenas)
    for k in ("layers", "rows", "gu_shape", "down_shape", "size", "expert_bytes"):
        assert new[k] == old[k], k
    assert {l: (v[0], v[1]) for l, v in new["regions"].items()} == old["regions"]
    # the layer's own form of a uniform format IS the one form
    assert all(v[2] == old["gu_shape"] and v[3] == old["down_shape"] and v[4] == old["expert_bytes"] for v in new["regions"].values())
    assert new["expert_bytes_max"] == old["expert_bytes"]
    # the file that comes out: every region's bytes are the pre-1031 relocation's, the board's words are where they were
    sh = PC.create_local(new)
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["kept_private"] == 0 and rep["off_plan"] == 0 and rep["row_shapes"] == 1 and rep["layers"] == len(arenas)
    mv = memoryview(sh.buf)
    for l, (start, n) in old["regions"].items():
        want = _legacy_bytes(sh, arenas, l)
        assert bytes(mv[start:start + len(want)]) == want
    assert sh.size == old["size"] and sh.data_off == PC._align(sh.data_off)
    assert (sh.row_pitch, sh.down_off) == (old["expert_bytes"], PC._pad64(int(np.prod(old["gu_shape"]))))
    sh.publish(arenas)
    assert sh.fmt_rows_ok()[: len(arenas), :4].all()


def test_golden_numbers_of_the_grouped_world_are_unchanged():
    arenas = {l: _copy(_experts(6, 64)) for l in range(2)}
    lay = PC.ColdShare.layout_for(arenas)
    assert {l: (v[0], v[1]) for l, v in lay["regions"].items()} == {0: (MIB2, 6), 1: (2 * MIB2, 6)}
    assert lay["expert_bytes"] == 10752 and lay["expert_bytes_max"] == 10752 and lay["regions"][0][4] == 10752


# ---------------------------------------------------------------------------------------------------------------------
# per-layer row forms (GGUF)
# ---------------------------------------------------------------------------------------------------------------------
def _mixed():
    """Layers 0 and 2 one row form, layer 1 another (more rows' bytes), layer 3 a third: GGUF types differ per layer."""
    return {0: _copy(_experts(R, 64)), 1: _copy(_experts(R, 128, seed=4)), 2: _copy(_experts(R, 64)), 3: _copy(_experts(R, 192, seed=5))}


def test_every_layer_is_planned_with_its_own_row_form():
    arenas = _mixed()
    lay = PC.ColdShare.layout_for(arenas)
    assert sorted(lay["regions"]) == [0, 1, 2, 3]
    a64 = lambda n: (int(n) + 63) // 64 * 64  # noqa: E731
    tot, mx = 0, 0
    for l in range(4):
        start, n, gu, dn, pitch = lay["regions"][l]
        e = arenas[l][0]
        assert (n, gu, dn) == (R, tuple(e.gu.shape), tuple(e.down.shape)) and pitch == a64(e.gu.numel()) + a64(e.down.numel())
        assert start % MIB2 == 0
        tot += pitch * n
        mx = max(mx, pitch)
    assert lay["regions"][1][4] != lay["regions"][0][4] and lay["regions"][0][4] == lay["regions"][2][4]
    assert lay["expert_bytes_max"] == mx == lay["regions"][3][4] and lay["expert_bytes"] == -(-tot // (4 * R))
    # regions follow each other, 2 MiB aligned, and the file holds exactly their sizes
    ends = [lay["regions"][l][0] + lay["regions"][l][4] * R for l in range(4)]
    for l in range(1, 4):
        assert lay["regions"][l][0] == PC._align(ends[l - 1])
    assert lay["size"] == PC._align(ends[3])


def test_relocation_moves_every_layer_by_its_own_form_and_the_peers_see_every_row():
    arenas = _mixed()
    want = {l: [(e.gu.clone(), e.down.clone()) for e in v] for l, v in arenas.items()}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    rep = PC.relocate_into_share(sh, arenas, threads=2)
    assert rep["kept_private"] == 0 and rep["layers"] == 4 and rep["experts"] == 4 * R and rep["off_plan"] == 0
    assert rep["row_shapes"] == 3
    inside, outside = sh.publish(arenas)
    assert (inside, outside) == (4 * R, 0)
    ok = sh.fmt_rows_ok()
    assert ok[:4, :R].all()   # every row of every layer sits on its layer's planned lattice
    for l in range(4):
        _gsh, _dsh, pitch, doff = sh.geometry_of(l)
        start = sh.regions()[l][0]
        for r in range(R):
            assert tuple(int(v) for v in sh.offs[l, r]) == (start + r * pitch, start + r * pitch + doff)
            assert torch.equal(arenas[l][r].gu, want[l][r][0]) and torch.equal(arenas[l][r].down, want[l][r][1])   # rebound, same bytes
            v = sh.expert_view(l, r)   # the peer ring's row: the layer's own shape, the host's bytes
            assert tuple(v.gu.shape) == tuple(want[l][r][0].shape) and torch.equal(v.gu, want[l][r][0]) and torch.equal(v.down, want[l][r][1])
            assert arenas[l][r]._arena is sh.keep
    # an in-place swap write of the host is what the peer reads, in the layer with the other form too
    arenas[1][2].gu.view(-1)[0] = 77
    assert int(sh.expert_view(1, 2).gu.view(-1)[0]) == 77


def test_a_layer_whose_own_rows_disagree_stays_private_and_does_not_move_the_plan_of_the_next_ones():
    odd = _copy(_experts(R, 64))
    odd[2] = _copy(_experts(1, 128, seed=9))[0]   # one row of another form inside the layer: no lattice
    arenas = {0: _copy(_experts(R, 64)), 1: odd, 2: _copy(_experts(R, 128, seed=4))}
    lay = PC.ColdShare.layout_for(arenas)
    assert sorted(lay["regions"]) == [0, 2]
    sh = PC.create_local(lay)
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["kept_private"] == R and rep["layers"] == 2 and rep["off_plan"] == 0
    inside, outside = sh.publish(arenas)
    assert (inside, outside) == (2 * R, R)
    ok = sh.fmt_rows_ok()
    assert ok[0].all() and ok[2].all() and not ok[1].any()


def test_reserve_rows_stay_out_of_every_layers_region():
    arenas = _mixed()
    for l in (0, 1):
        for _ in range(2):
            e = _copy(_experts(1, 64 if l == 0 else 128))[0]
            e._reserve = True
            arenas[l].append(e)
    lay = PC.ColdShare.layout_for(arenas)
    assert lay["regions"][0][1] == R and lay["regions"][1][1] == R and lay["rows"] == R + 2
    sh = PC.create_local(lay)
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["kept_private"] == 0 and rep["experts"] == 4 * R


def test_a_region_that_does_not_land_where_planned_is_counted_and_is_no_peer_row():
    arenas = _mixed()
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    assert sh.alloc(64) is not None   # something else took the first bump: every later region lands behind its plan
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["off_plan"] > 0 or rep["kept_private"] > 0
    sh.publish(arenas)
    ok = sh.fmt_rows_ok()
    assert int(ok.sum()) + rep["off_plan"] + rep["kept_private"] <= 4 * R + 4 * R   # never claims a row off the lattice
    for l in range(4):
        _g, _d, pitch, doff = sh.geometry_of(l)
        start = sh.regions()[l][0]
        for r in range(R):
            if ok[l, r]:
                assert int(sh.offs[l, r, 0]) == start + r * pitch


def test_a_layout_of_the_two_field_table_takes_the_default_row_form():
    arenas = {l: _copy(_experts(R, 64)) for l in range(2)}
    lay = PC.ColdShare.layout_for(arenas)
    lay["regions"] = {l: (v[0], v[1]) for l, v in lay["regions"].items()}   # a host from before the shapes were in the table
    sh = PC.create_local(lay)
    assert sh.geometry_of(1) == (sh.gu_shape, sh.down_shape, sh.row_pitch, sh.down_off) and sh.regions() == {0: (MIB2, R), 1: (2 * MIB2, R)}
    PC.relocate_into_share(sh, arenas, threads=1)
    sh.publish(arenas)
    assert sh.fmt_rows_ok()[:2, :R].all()


# ---------------------------------------------------------------------------------------------------------------------
# the peer's zero-copy views and the ring
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def mixed_world(monkeypatch):
    from flliper.srt import formhp_expert_format as EF

    entry = G.make_entry(D)
    monkeypatch.setattr(G, "current", lambda: entry)
    monkeypatch.setattr(EF, "current", lambda: entry)
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setattr(Z, "zc_mode", lambda dev: 1)
    ex = {64: _experts(R, 64), 128: _experts(R, 128, seed=4)}
    arenas = {0: _copy(ex[64]), 1: _copy(ex[128]), 2: _copy(ex[64])}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))

    def view_fn(ptr, shape, strides, device):
        return sh.flat.as_strided(shape, strides, int(ptr) - sh.base_ptr())

    monkeypatch.setattr(Z, "mapped_view", view_fn)
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["kept_private"] == 0
    return types.SimpleNamespace(ex=ex, arenas=arenas, sh=sh, L=3)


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


def _peer(w, seat=0):
    return Z.PeerZc(w.sh, device="cpu", seat=seat, hidden=H, top_k=K, max_rows=8, z_max=8, ptr_fn=lambda p: int(p))


def test_peer_views_are_built_per_layer_with_the_layers_own_shapes_and_pitch(mixed_world):
    w = mixed_world
    sh = w.sh
    pz = _peer(w)
    assert sorted(pz._views) == [0, 1, 2]
    sh.publish(w.arenas)
    pitches = set()
    for l, (start, n) in sh.regions().items():
        gsh, dsh, pitch, doff = sh.geometry_of(l)
        gv, dv, r0, gp0, st, dp0, st2 = pz._views[l]
        pitches.add(pitch)
        assert r0 == 0 and gp0 == sh.base_ptr() + start and dp0 == gp0 + doff and st == st2 == pitch
        assert tuple(gv.shape) == (n,) + gsh and tuple(dv.shape) == (n,) + dsh
        for r in range(n):
            assert torch.equal(gv[r], w.arenas[l][r].gu) and torch.equal(dv[r], w.arenas[l][r].down)
    assert len(pitches) == 2   # two row forms, two pitches


def test_peer_computes_a_layer_of_the_other_row_form_like_the_door(mixed_world):
    w = mixed_world
    sh = w.sh
    sh.publish(w.arenas)
    Z.publish_zc_arith(sh, host_a16=False)
    pz = _peer(w, seat=0)
    assert pz.activate() and pz.ok_h[:3, :R].all()
    g = torch.Generator().manual_seed(9)
    T = 4
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    slots = torch.tensor([[1, 2, -1, 4], [3, 1, 0, -1], [-1, -1, -1, -1], [4, 4, 2, 3]], dtype=torch.int32)
    wt = torch.rand(T, K, generator=g)
    for i, tab in enumerate((pz.tab_sg, pz.tab_su, pz.tab_sd)):
        tab[1, :] = torch.from_numpy(sh.zc_scale[i, 1].copy())
    want = _door(w.ex[128], x, slots, wt)   # layer 1 is the one with the other row form
    total = torch.zeros(T, H)
    pz.compute(1, x, slots, wt)
    pz.add(1, x, slots, wt, total)
    _near(total, want)


def test_host_plan_gives_a_peer_the_rows_of_every_layer(mixed_world):
    w = mixed_world
    h = Z.ZcHost(w.arenas, device="cpu", layers=3, hidden=H, top_k=K, max_rows=8, lib_obj=None, ptr_fn=lambda p: int(p), z_max=8,
                 share=w.sh)
    w.sh.publish(w.arenas)
    Z.publish_zc_arith(w.sh, host_a16=False)
    h.peers_ready()
    assert h.peer_ok[:3, :R].all()   # before: the layers of another form were off the lattice of layer 0's form


def test_the_ring_is_sized_by_the_largest_row_form_the_price_by_the_mean():
    arenas = _mixed()
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    pitches = [sh.geometry_of(l)[2] for l in range(4)]
    assert sh.expert_bytes_max == max(pitches) and min(pitches) <= sh.expert_bytes <= max(pitches)
    assert sh.expert_bytes == -(-sum(p * R for p in pitches) // (4 * R))
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", stager=lambda *a: None)
    ex.mem_fn = lambda: 10**12
    seen = {}

    class Lender:
        def lend(self, mib, why):
            seen["mib"] = mib
            return mib

        def give_back(self, why):
            pass

    ex._stand_in = Lender()
    ex._round_max = ex.ring
    ex.ring_max = ex.ring + 10
    ex.update_ring()
    assert seen["mib"] == -(-10 * PC.PEER_RING_BLOBS_PER_ROW * sh.expert_bytes_max // (1 << 20))
