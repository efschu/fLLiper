# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (e27):
the RESERVE rows the host RAM holds are page-locked at boot INSIDE the shared cold file.

Device evidence (Leiter-Boot ncl12, ``karte/kette/launcher_boot_ncl12.D.log``, CPU tier empty at boot, the ladder demoted 840 experts):
``FORMHP-ZC selftest=FAILED(no layer has rows on a mapped lattice (format path))`` -- every demoted expert went through the CPU door,
``door_wait_ms`` 17-51 a round at ``cold_total`` 38-65 (Lauf A, 364 CPU rows at boot: ZC on, ``door_wait_ms`` 0.07). A RESERVE row was a
private lazy mapping that neither the 5090's zero-copy views nor the 3080s' (the shared file's regions) could reach.

Pinned here (CPU only, Triton interpreter, one file, plain pytest, never -n):
  * ``plan_reserve_pin``: rounds over the layers, a prefix per layer, never more than the room, idempotent, no room = none;
  * ``n_shared`` / ``layout_for``: a pinned reserve row is a shared row (the region runs on through it), a lazy one ends it, a non-reserve
    row behind the reserve rows stays host-only; only pinned rows -> the share opens;
  * ``relocate_into_share``: an empty pinned row copies no byte and keeps its markers (reserve, pin, unfilled, the file's page lock);
  * ``ZcHost``: the view covers the empty pinned rows (never owned), a row the ladder fills is owned and computes like the door; without an
    ownable row both self-tests run on the probe row (and leave it unowned);
  * the release scan never takes a pinned row;
  * the construction: booked before the file exists, booked back once the file's note carries it, rows that did not land are lazy again,
    the probe row only when no filled shared row exists.
Each test names its MUTANT (applied by hand, the test fails).
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.expfmt.descriptor import FormatDescriptor as FD
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

import flliper.srt.expfmt.formats.grouped as G  # noqa: E402

D = FD("int-sym", 3, 32, "float16", "ct-pack-quantized")
H, I = 128, 64


def _experts(n, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [gc.cpu_rows(D, gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, H, I, g))
            for _ in range(n)]


def _cpu(rows):
    return [gc.GroupedCpuRows(e.gu.clone(), e.down.clone(), e.n_embd, e.n_ff) for e in rows]


def _reserve(n, like, fill=0):
    """``n`` RESERVE rows of ``like``'s form in ONE private buffer, as ``append_reserve_rows`` builds them (unfilled, no arena)."""
    gb, db = like.gu.numel(), like.down.numel()
    pitch = PC._pad64(gb) + PC._pad64(db)
    buf = torch.full((pitch * n,), int(fill), dtype=torch.uint8)
    out = []
    for j in range(n):
        gu = buf[j * pitch:j * pitch + gb].view(like.gu.shape)
        dn = buf[j * pitch + PC._pad64(gb):j * pitch + PC._pad64(gb) + db].view(like.down.shape)
        e = gc.GroupedCpuRows(gu, dn, like.n_embd, like.n_ff)
        e._arena = None
        e._placed = True
        e._reserve = True
        e._filled = False
        e._reserve_map = buf
        out.append(e)
    return out


def _pins(rows):
    return [bool(getattr(e, "_reserve_pin", False)) for e in rows]


def _fmt(monkeypatch):
    """The grouped format as the boot format, the zero-copy assist on its format path (as ``test_formhp_fmtzc_1031._zc_world``)."""
    from flliper.srt import formhp_expert_format as EF
    from flliper.srt.layers.moe import formhp_zc as Z

    entry = G.make_entry(D)
    monkeypatch.setattr(G, "current", lambda: entry)
    monkeypatch.setattr(EF, "current", lambda: entry)
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setattr(Z, "zc_mode", lambda dev: 1)
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_STAGE", "1")
    return Z


def _zc_over(monkeypatch, Z, sh, arenas, layers):
    base = sh.flat
    monkeypatch.setattr(Z, "mapped_view", lambda ptr, shape, strides, device: base.as_strided(shape, strides, int(ptr) - base.data_ptr()))
    return Z.ZcHost(arenas, device="cpu", layers=layers, hidden=H, top_k=2, max_rows=8, lib_obj=None, ptr_fn=lambda q: int(q))


def _door(by_slot, x, slots, w):
    """The CPU door: per token o = fma(w, y, o) over the live slots in ascending k."""
    T, K = slots.shape
    out = torch.zeros(T, H)
    for t in range(T):
        o = torch.zeros(H, dtype=torch.float32)
        for k in range(K):
            s = int(slots[t, k])
            if s >= 0:
                y = gc.expert_forward(by_slot[s], x[t:t + 1], D)[0]
                o = (float(w[t, k]) * y.double() + o.double()).float()
        out[t] = o
    return out


def _near(a, b, rel=2e-6):
    r = float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))
    assert r < rel, r


# ---------------------------------------------------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------------------------------------------------
def test_e27_plan_pins_in_rounds_a_prefix_per_layer_and_never_more_than_the_room():
    """MUTANT: the whole room to the first layer (no rounds) -> layer 0 takes 4, layer 2 none."""
    ex = _experts(1)[0]
    arenas = {0: _cpu([ex, ex]) + _reserve(4, ex), 1: _reserve(4, ex), 2: _reserve(4, ex)}
    p = ke.shared_row_pitch(arenas[1][0])
    rep = ke.plan_reserve_pin(arenas, 5 * p + p // 2)
    assert rep["per_layer"] == {0: (2, 4), 1: (2, 4), 2: (1, 4)}
    assert rep["rows_pinned"] == 5 and rep["bytes_pinned"] == 5 * p and rep["rows_lazy"] == 7 and rep["bytes_lazy"] == 7 * p
    assert rep["layers_partial"] == 3 and rep["layers_whole"] == 0 and rep["room"] == 5 * p + p // 2
    assert _pins(arenas[0]) == [False, False, True, True, False, False]   # the CPU rows untouched, a PREFIX of the reserve rows
    assert _pins(arenas[1]) == [True, True, False, False] and _pins(arenas[2]) == [True, False, False, False]
    # idempotent: a pinned row is never counted again, the next pass continues each prefix
    rep2 = ke.plan_reserve_pin(arenas, 5 * p)
    assert rep2["per_layer"] == {0: (2, 2), 1: (2, 2), 2: (1, 3)} and rep2["layers_whole"] == 2
    assert _pins(arenas[2]) == [True, True, False, False]


def test_e27_no_room_pins_nothing_and_refuses_nothing():
    """Host RAM warns, never refuses -- no room is no pinned row, the boot goes on (no exception)."""
    ex = _experts(1)[0]
    arenas = {0: _reserve(3, ex), 1: _reserve(3, ex)}
    p = ke.shared_row_pitch(arenas[0][0])
    rep = ke.plan_reserve_pin(arenas, p - 1)
    assert rep["rows_pinned"] == 0 and rep["layers_none"] == 2 and rep["rows_lazy"] == 6 and not any(_pins(arenas[0]) + _pins(arenas[1]))
    assert ke.plan_reserve_pin(arenas, -5)["room"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# the shared file
# ---------------------------------------------------------------------------------------------------------------------
def test_e27_a_pinned_reserve_row_is_a_shared_row_a_lazy_one_ends_the_region():
    """MUTANT: ``n_shared`` of before (any reserve row ends the region) -> 2 instead of 4, and ``layout_for`` refuses the pinned-only arena."""
    ex = _experts(1)[0]
    cpu = _cpu([ex, ex])
    res = _reserve(3, ex)
    res[0]._reserve_pin = res[1]._reserve_pin = True
    assert PC.n_shared(cpu + res) == 4
    assert PC.n_shared(res) == 2
    lazy_first = _reserve(2, ex)
    lazy_first[1]._reserve_pin = True
    assert PC.n_shared(cpu + lazy_first) == 2          # a lazy row ends the region (the pin is a prefix only)
    assert PC.n_shared(cpu + res[:2] + _cpu([ex])) == 4  # a non-reserve row BEHIND the reserve rows stays host-only (S5e copies)
    only = {0: _reserve(3, ex)}
    with pytest.raises(ValueError, match="nothing to share"):
        PC.ColdShare.layout_for(only)
    only[0][0]._reserve_pin = only[0][1]._reserve_pin = True
    assert PC.ColdShare.layout_for(only)["regions"][0][1] == 2   # the CPU tier empty at boot: the share opens on the pinned rows


def test_e27_relocation_moves_pinned_rows_without_a_byte_and_the_views_cover_them(monkeypatch):
    """MUTANTS: no ``carry_reserve_pin`` -> the moved row is no reserve row; ``_read_row`` without the pinned branch (or ``_build_views``
    over ``ok_h``) -> layer 1 gets no view, the row the ladder fills is never owned."""
    Z = _fmt(monkeypatch)
    ex = _experts(4)
    arenas = {0: _cpu(ex[:2]) + _reserve(3, ex[0], fill=0xAB), 1: _reserve(3, ex[0], fill=0xAB)}
    p = ke.shared_row_pitch(arenas[1][0])
    ke.plan_reserve_pin(arenas, 4 * p)
    lazy0, lazy1 = arenas[0][4], arenas[1][2]
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["experts"] == 6 and rep["pinned_reserve"] == 4 and rep["kept_private"] == 0 and rep["off_plan"] == 0
    for l, r in ((0, 2), (0, 3), (1, 0), (1, 1)):
        e = arenas[l][r]
        assert e._arena is sh.keep and e._reserve and e._reserve_pin and not e._filled
        assert e._arena_pinned and e._row_pinned and e._pin_settled and e._pin_addr is None
        assert int(e.gu.view(-1).max()) == 0 and int(e.down.view(-1).max()) == 0   # no byte copied: the private rows held 0xAB
        assert not ke.door_visible(e)
    assert torch.equal(arenas[0][0].gu, ex[0].gu) and torch.equal(arenas[0][1].down, ex[1].down)   # the CPU rows moved with their bytes
    assert arenas[0][4] is lazy0 and arenas[1][2] is lazy1 and lazy0._arena is None and not getattr(lazy0, "_reserve_pin", False)
    assert sh.publish(arenas) == (6, 2)
    assert sh.fmt_rows_ok()[0, :4].all() and sh.fmt_rows_ok()[1, :2].all()   # the 3080s' planned lattice holds the pinned rows
    zc = _zc_over(monkeypatch, Z, sh, arenas, 2)
    assert sorted(zc._views) == [0, 1]
    assert int(zc._views[0][0].shape[0]) == 4 and int(zc._views[1][0].shape[0]) == 2
    assert zc.ok_h[0, :2].all() and not zc.ok_h[0, 2:].any() and not zc.ok_h[1].any()   # an empty pinned row is never owned
    assert zc._lat_h[0, :4].all() and not zc._lat_h[0, 4] and zc._lat_h[1, :2].all() and not zc._lat_h[1, 2]
    ok, why = Z.selftest_fmt(zc)
    assert ok and "probe" not in why, why
    # the ladder demotes an expert into pinned row 0 of layer 1: the store's write -> row_rewritten -> the next read owns it
    e = arenas[1][0]
    e.gu.copy_(ex[3].gu)
    e.down.copy_(ex[3].down)
    e._filled = True
    zc._read_row(1, 0, e)
    assert zc.ok_h[1, 0] and zc._on_lattice(1, 0)
    zc.owner_h[1, :] = Z.OWNER_CPU
    zc.owner_h[1, 0] = Z.OWNER_HOST
    zc.owner[1].copy_(torch.from_numpy(zc.owner_h[1].copy()))
    g = torch.Generator().manual_seed(9)
    x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
    slots = torch.tensor([[0, -1], [1, 0], [0, 2]], dtype=torch.int32)
    w = torch.rand(3, 2, generator=g)
    door, mine = zc.split(1, slots)
    assert mine.tolist() == [[0, -1], [-1, 0], [0, -1]] and door.tolist() == [[-1, -1], [1, -1], [-1, 2]]
    total = torch.zeros(3, H)
    zc.compute(1, x, mine, w)
    zc.add(1, x, mine, w, total)
    _near(total, _door({0: ex[3]}, x, mine, w))


def test_e27_without_an_ownable_row_both_self_tests_run_on_the_probe_row(monkeypatch):
    """The CPU tier empty at boot (ncl12): before e27 ``selftest=FAILED(no layer has rows on a mapped lattice)``. MUTANTS: no probe
    fallback in ``selftest_rows_fmt`` -> FAILED; the staged test without the probe's validity row -> "did not give every lookup"."""
    Z = _fmt(monkeypatch)
    ex = _experts(2, seed=5)
    arenas = {0: _reserve(3, ex[0]), 1: _reserve(3, ex[0])}
    ke.plan_reserve_pin(arenas, 1 << 40)
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    PC.relocate_into_share(sh, arenas, threads=1)
    zc = _zc_over(monkeypatch, Z, sh, arenas, 2)
    ok, why = Z.selftest_fmt(zc)
    assert not ok and "6 empty pinned reserve row(s) on the lattice, no probe row to test" in why, why
    pr = arenas[0][0]   # what formhp_construct._reserve_pin_probe writes: one real expert, the row stays EMPTY
    pr.gu.copy_(ex[1].gu)
    pr.down.copy_(ex[1].down)
    pr._zc_probe = (0, 7)
    zc = _zc_over(monkeypatch, Z, sh, arenas, 2)
    ok, why = Z.selftest_fmt(zc)
    assert ok and "probe: expert 7 of layer 0" in why, why
    assert zc.stage, zc.stage_reason
    ok2, why2 = Z.selftest_staged(zc)
    assert ok2 and "probe: expert 7 of layer 0" in why2, why2
    assert not zc.ok_h.any() and int(zc.zc_ok.sum()) == 0 and not pr._filled   # the probe row stays unowned, the validity row restored


# ---------------------------------------------------------------------------------------------------------------------
# the release scan
# ---------------------------------------------------------------------------------------------------------------------
def test_e27_the_release_scan_never_takes_a_pinned_row():
    """A pinned row is committed from the boot on (its pages cannot go back: ``release_cpu_row`` keeps it, kept_pinned) and booked in the
    shared file's post -- the scan neither counts it in ``kv_reserve`` nor offers it. MUTANT: no skip -> 12 rows released instead of 8."""
    from test_formhp_hostram_1027 import _world

    w = _world()
    for l in range(w.L):
        for rr in (3, 4):
            w.store.cpu[l][rr]._reserve_pin = True
    ex = w.ex
    assert ex.release_reserve(now=0.0, hold_s=100.0, every_s=0.0)["candidates"] == 0
    rep = ex.release_reserve(now=150.0, hold_s=100.0, every_s=0.0)
    assert rep["rows"] == 8
    assert sorted(w.store.released) == [(l, r) for l in range(2) for r in range(5, 9)]


# ---------------------------------------------------------------------------------------------------------------------
# the construction
# ---------------------------------------------------------------------------------------------------------------------
def _konto(avail):
    from flliper.srt import formhp_host_konto as hk

    hk.reset_for_tests()
    return hk.HostKonto(avail_fn=lambda: int(avail), floor_bytes=2 << 30)


def test_e27_the_boot_books_first_and_books_back_once_the_file_carries_it(monkeypatch, caplog):
    """The room = MemAvailable - floor - the ring booked after the cold share; booked BEFORE a page is committed, booked back WITHOUT a
    relief event once the shared file's note carries the landed rows; a row that did not land is lazy again (named)."""
    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv("FLLIPER_FORMHP_HOST_KONTO", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_RESERVE_PIN", raising=False)
    ex = _experts(1)[0]
    arenas = {0: _cpu([ex]) + _reserve(4, ex), 1: _reserve(4, ex)}
    p = ke.shared_row_pitch(arenas[1][0])
    k = _konto((2 << 30) + 5 * p + 3 * p)
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: True)
    monkeypatch.setattr(fc, "_reserve_pin_upcoming", lambda d: (3 * p, "form ring marlin (test)"))
    relief = []
    k.add_listener(lambda: relief.append(1))
    rep = fc._reserve_pin_boot(arenas, "", konto=k)
    assert rep["rows_pinned"] == 5 and rep["per_layer"] == {0: (3, 4), 1: (2, 4)} and rep["room"] == 5 * p
    assert k.posts["kv_reserve_pin"] == 5 * p
    # the relocation put layer 0's pinned rows into the file; layer 1's region was not allocated (they stay private)
    for e in arenas[0][1:4]:
        e._arena = object()
    monkeypatch.setattr(fc, "_reserve_pin_probe", lambda a, t, s: "probe (test)")
    with caplog.at_level(logging.INFO):
        fc._reserve_pin_landed(arenas, rep, None, lambda: None, konto=k)
    assert k.posts["kv_reserve_pin"] == 0 and not relief
    assert _pins(arenas[0]) == [False, True, True, True, False] and not any(_pins(arenas[1]))
    line = next(r.getMessage() for r in caplog.records if "FORMHP-RESERVE-PIN boot:" in r.getMessage())
    assert "pinned=3 rows" in line and "taken back=2 rows" in line and "form ring marlin (test)" in line and "probe (test)" in line


def test_e27_switch_off_or_no_shared_file_leaves_every_row_lazy(monkeypatch):
    from flliper.srt import formhp_construct as fc

    ex = _experts(1)[0]
    arenas = {0: _reserve(3, ex)}
    k = _konto(1 << 40)
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP_RESERVE_PIN", "0")
    assert fc._reserve_pin_boot(arenas, "", konto=k) is None and not any(_pins(arenas[0]))
    monkeypatch.setenv("FLLIPER_FORMHP_RESERVE_PIN", "1")
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: False)
    assert fc._reserve_pin_boot(arenas, "", konto=k) is None and not any(_pins(arenas[0]))
    monkeypatch.setattr(PC, "peer_cold_enabled", lambda: True)
    assert fc._reserve_pin_boot({0: _cpu([ex])}, "", konto=k) is None   # no reserve row: nothing to decide


def test_e27_the_probe_is_one_real_expert_in_the_first_pinned_row_only_when_no_filled_shared_row_exists(monkeypatch):
    """MUTANT: the probe also marks the row filled -> the door / the planner would take a row no CPU expert maps to."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as EF

    ex = _experts(2, seed=11)
    arenas = {0: _reserve(3, ex[0]), 1: _reserve(3, ex[0])}
    ke.plan_reserve_pin(arenas, 1 << 40)
    for v in arenas.values():
        for e in v:
            e._arena = object()   # in the file
    got = []
    src = types.SimpleNamespace(native_expert=lambda l, e: (got.append((l, e)) or types.SimpleNamespace(gate=1, up=2, down=3)),
                                layer_done=lambda l: None)
    monkeypatch.setattr(EF, "current", lambda: types.SimpleNamespace(ggml_from_native=lambda g, u, d: ex[1]))
    monkeypatch.setattr(fc, "_layer_order", lambda tables, l, tier: [9, 4])
    what = fc._reserve_pin_probe(arenas, None, lambda: src)
    assert what.startswith("probe: expert 9 of layer 0 written into pinned reserve row 0"), what
    pr = arenas[0][0]
    assert got == [(0, 9)] and pr._zc_probe == (0, 9) and not pr._filled and not ke.door_visible(pr)
    assert torch.equal(pr.gu, ex[1].gu) and torch.equal(pr.down, ex[1].down)
    assert not hasattr(arenas[0][1], "_zc_probe") and not hasattr(arenas[1][0], "_zc_probe")
    # a filled shared row on the lattice: no probe at all
    arenas2 = {0: _cpu([ex[0]]) + _reserve(2, ex[0])}
    ke.plan_reserve_pin(arenas2, 1 << 40)
    assert "no probe needed" in fc._reserve_pin_probe(arenas2, None, lambda: src)
