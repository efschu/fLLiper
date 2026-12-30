# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (Qwen, the reserve pinned at boot): the 3080s test their zero-copy path BEFORE they record their round graphs, on rows the host names; the 5090's slot path knows the probe row.

Qwen 92787686a3, 23.12.: the 5090 "selftest=FAILED(no CPU row is mapped for the device ...)" with 5395 mapped, empty reserve rows and one expert written into the first of them for
exactly this test; both 3080s, at the first round, "card self-test FAILED: layer 0 rows [0, 1] x 7 tokens: bit-equal 85.714%" -- in the second in which the 5090's first K/V step copied 920
experts into those rows; and 64 round graphs a card recorded with the zero-copy steps for nothing."""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as A
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_transport as TR
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from test_formhp_peerzc_1031 import H as FH, K as FK, _peer as _fmt_peer, fmt_world  # noqa: E402,F401
from test_formhp_zc3_1027 import N_EMBD, N_FF, TOPK, _expert  # noqa: E402

L, R = 2, 6


@pytest.fixture(autouse=True)
def _no_probe(monkeypatch):
    monkeypatch.setattr(Z, "_PROBE", None)


def _reserve_rows(n, like):
    """Empty RESERVE rows in one private buffer (formhp_kv_elastic.append_reserve_rows)."""
    gb, db = like.gu.numel(), like.down.numel()
    pitch = PC._pad64(gb) + PC._pad64(db)
    buf = torch.zeros(pitch * n, dtype=torch.uint8)
    out = []
    for j in range(n):
        o = j * pitch
        e = A.ExpertGGML(buf[o:o + gb].view(like.gu.shape), buf[o + PC._pad64(gb):o + PC._pad64(gb) + db].view(like.down.shape), 0.0, 0.0, 0.0)
        e._arena, e._placed, e._reserve, e._filled, e._reserve_map = None, True, True, False, buf
        out.append(e)
    return out


def _put(e, x):
    e.gu.copy_(x.gu)
    e.down.copy_(x.down)
    e.sg, e.su, e.sd = x.sg, x.su, x.sd


def _boot(empty=True):
    """The host's side of a boot up to the probe row: the slot path's CPU tier (empty, or with two placed experts a layer) and its reserve, pinned, in the shared file -- not published."""
    g = torch.Generator().manual_seed(3)
    like = _expert(g)
    arenas = {l: ([] if empty else [_expert(g, sg=0.01 * (r + 1)) for r in range(2)]) + _reserve_rows(R - (0 if empty else 2), like) for l in range(L)}
    KE.plan_reserve_pin(arenas, 1 << 40)
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    PC.relocate_into_share(sh, arenas, threads=1)
    if empty:
        _put(arenas[0][0], _expert(g, sg=0.02, su=0.03, sd=0.05))
        arenas[0][0]._zc_probe = (0, 117)
    return arenas, sh, g


class Card(Z.PeerZc):
    """A 3080 without a card: the split, the slot kernels and the add with the contracts of formhp_zc_kernels.cu, over the very addresses the object gives them."""

    after = None                                            # called between the card's run and the host's reference

    def _at(self, p, ct, shape):
        n = int(np.prod(shape))
        return np.ctypeslib.as_array((ct * n).from_address(int(p))).reshape(shape)

    def split(self, layer, cpu_slots, round_t):
        l, T, k = int(layer), *cpu_slots.shape
        ring, own, sc = self._at(self.p_ring, ctypes.c_int64, (Z.ZC_RING,)), self._at(self.p_owner, ctypes.c_int8, (2, self.L, self.R)), self._at(self.p_scale, ctypes.c_float, (3, self.L, self.R))
        mine = Z.peer_split_reference(ring, own, int(round_t[0]), l, cpu_slots.numpy(), self.me)
        for r in np.unique(mine[mine >= 0]).tolist():
            for i, tab in enumerate((self.tab_sg, self.tab_su, self.tab_sd)):
                tab[l, r] = float(sc[i, l, r])
        self.meta[l, 2] = int((mine >= 0).sum())
        return torch.from_numpy(mine)

    def compute(self, layer, x, slots, w):
        l = int(layer)
        rows = {r: types.SimpleNamespace(gu=types.SimpleNamespace(data_ptr=lambda p=int(self.tab_gu[l, r]): p), down=types.SimpleNamespace(data_ptr=lambda p=int(self.tab_dn[l, r]): p),
                                         sg=float(self.tab_sg[l, r]), su=float(self.tab_su[l, r]), sd=float(self.tab_sd[l, r])) for r in np.unique(slots[slots >= 0].numpy()).tolist()}
        assert all(e.gu.data_ptr() and e.down.data_ptr() for e in rows.values()), "a row without an address"
        self.out, rc = Z._sim_total(Z.sim_lib(), x, slots.numpy(), w, rows, self.R, self.H, self.n_ff, Z.zc_word(self.a16, getattr(self, "wfmt", 0)))
        assert rc == 0

    def add(self, layer, x, slots, w, total):
        total.add_(self.out)
        if self.after is not None:
            self.after()


def _card(sh, seat=0):
    return Card(sh, device="cpu", seat=seat, hidden=N_EMBD, top_k=TOPK, max_rows=8, ptr_fn=lambda p: int(p))


def _ready_to_activate(sh, arenas):
    sh.publish(arenas)
    Z.publish_zc_arith(sh, host_a16=Z.env_arith() == Z.ZC_ARITH_A16)


# --------------------------------------------------------------------------------------------------------------------------------------------- the host names the rows
def test_the_host_names_a_placed_expert_else_the_probe_else_nothing():
    arenas, sh, _ = _boot()
    p = Z.probe_rows(sh, arenas)
    (r, og, od, sg, su, sd), = p["rows"]
    assert (p["layer"], r) == (0, 0) and "expert 117" in p["what"] and (sg, su, sd) == (0.02, 0.03, 0.05)
    v = sh.view_at(0, og, od, sg, su, sd)
    assert torch.equal(v.gu, arenas[0][0].gu) and torch.equal(v.down, arenas[0][0].down) and v.gu.data_ptr() == arenas[0][0].gu.data_ptr()
    placed, sh2, _ = _boot(empty=False)
    placed[0][3]._zc_probe = (0, 9)                          # (a probe row beside them: what the cards will serve goes first)
    p = Z.probe_rows(sh2, placed)
    assert p["layer"] == 0 and [x[0] for x in p["rows"]] == [0, 1] and p["what"] == "placed experts"
    del arenas[0][0]._zc_probe
    p = Z.probe_rows(sh, arenas)
    assert p["layer"] is None and not p["rows"] and Z.probe_rows(sh, None)["layer"] is None
    out = _expert(torch.Generator().manual_seed(1))         # a row outside the file is nobody's
    assert Z.probe_rows(sh, {0: [out]})["layer"] is None


@pytest.mark.parametrize("broken", [False, True])
def test_every_card_hears_it_and_nobody_waits_for_a_host_that_failed(monkeypatch, broken):
    arenas, sh, _ = _boot()
    if broken:
        monkeypatch.setattr(Z, "probe_rows", lambda *a: (_ for _ in ()).throw(RuntimeError("no arena")))
    rv, got = TR.ThreadRendezvous.make(3), {}
    th = [threading.Thread(target=lambda i=i: got.__setitem__(i, FC._share_zc_probe(rv[i], sh, arenas if i == 0 else None, "host" if i == 0 else f"peer{i}"))) for i in range(3)]
    [t.start() for t in th]
    [t.join(30) for t in th]
    assert len(got) == 3 and got[0] == got[1] == got[2]
    assert (got[2]["layer"] is None and "RuntimeError: no arena" in got[2]["what"]) if broken else got[2]["layer"] == 0


# ------------------------------------------------------------------------------------------------------------------------------------------------------ the 3080s
def test_a_card_tests_itself_before_the_publication_and_never_again_under_the_ladder():
    arenas, sh, g = _boot()
    assert not sh.active
    pz = _card(sh)
    ok, why = pz.test_before_capture(Z.probe_rows(sh, arenas))
    assert ok and "bit-equal 100.000%" in why and "expert 117" in why, why
    assert not pz.tab_gu.any() and not pz.tab_dn.any() and not pz.ready
    _ready_to_activate(sh, arenas)
    new = _expert(g)

    def ladder():                                           # the K/V's first step fills the first rows while the cards activate
        for r in (0, 1):
            _put(arenas[0][r], new)

    pz.after = ladder
    assert pz.activate() and pz.ready and int(sh.zc_ctl[0]) == Z.ZC_READY
    assert int(pz.tab_gu[0, 1]) == arenas[0][1].gu.data_ptr()      # ... and the tables are the publication's


def test_the_way_of_before_fails_when_the_ladder_writes_into_the_rows_under_test():
    """The Qwen's boot of 23.12.: the test at the first round, on the arena's first two rows."""
    arenas, sh, g = _boot()
    _ready_to_activate(sh, arenas)
    pz = _card(sh)
    new = _expert(g)
    pz.after = lambda: [_put(arenas[0][r], new) for r in (0, 1)]
    assert pz.activate() is False and "card self-test FAILED: layer 0 rows [0, 1] x 7 tokens" in pz.failed, pz.failed


def test_a_wrong_card_is_found_before_the_recording(monkeypatch):
    arenas, sh, _ = _boot()
    pz = _card(sh)
    real = Card.compute

    def wrong(self, *a):
        real(self, *a)
        self.out[3] = self.out[3] * 2 + 1

    monkeypatch.setattr(Card, "compute", wrong)
    ok, why = pz.test_before_capture(Z.probe_rows(sh, arenas))
    assert not ok and "bit-equal 85.714%" in why and not pz.tested
    assert not pz.tab_gu.any()


def test_two_results_of_nothing_are_no_test():
    """An empty reserve row, or a probe whose scales never reached the card: zeros on both sides, equal on any card."""
    arenas, sh, _ = _boot()
    p = Z.probe_rows(sh, arenas)
    pz = _card(sh)
    ok, why = pz.test_before_capture(dict(p, rows=[(r, og, od, 0.0, 0.0, 0.0) for r, og, od, *_ in p["rows"]]))
    assert not ok and "layer 0 row(s) [0] compute only zeros" in why
    _ready_to_activate(sh, {0: arenas[0][1:], 1: arenas[1]})               # the old way, and only empty rows on the board
    pz = _card(sh)
    assert pz.activate() is False and "nothing was tested" in pz.failed


def test_the_format_path_tests_on_its_planned_view(fmt_world):  # noqa: F811
    w = fmt_world
    pz = _fmt_peer(w)
    p = Z.probe_rows(w.sh, w.arenas)
    ok, why = pz.test_before_capture(p)
    assert ok and "expert" in why and pz.tested, why
    bad = dict(p, rows=[(r, og + 64, od, *s) for r, og, od, *s in p["rows"]])
    assert pz.test_before_capture(bad) == (False, f"row(s) [0, 1] of layer 0 lie off this card's planned view ({p['what']})")
    w.sh.publish(w.arenas)
    Z.publish_zc_arith(w.sh, host_a16=False)
    assert pz.activate() and pz.ready


@pytest.mark.parametrize("case", ["good", "bad", "nothing", "no exchange"])
def test_the_round_graphs_get_the_steps_only_behind_a_passed_test(monkeypatch, caplog, case):
    arenas, sh, _ = _boot()
    monkeypatch.setattr(Z, "_SHARE", sh)
    monkeypatch.setattr(Z, "lib", lambda: None)
    monkeypatch.setattr(Z, "PeerZc", lambda share, **k: _card(share, k["seat"]))
    monkeypatch.setattr(Z, "_PROBE", {"good": Z.probe_rows(sh, arenas), "bad": Z.probe_rows(sh, arenas), "nothing": Z.probe_rows(sh, {}), "no exchange": None}[case])
    if case == "bad":
        monkeypatch.setattr(Card, "add", lambda self, l, x, s, w, total: total.add_(self.out * 1.5))
    geo = types.SimpleNamespace(seat_of=lambda r: 0, hidden_size=N_EMBD, top_k=TOPK, max_decode_rows=8)
    peer = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=1, geometry=geo))
    with caplog.at_level("INFO"):
        got = Z.attach_peer_zc(peer, device=torch.device("cuda", 0))
    if case in ("good", "no exchange"):
        assert got is not None and peer.zc is got and bool(got.tested) == (case == "good")
        assert ("card self-test, then READY" in caplog.text) == (case == "no exchange")
    else:
        assert got is None and not hasattr(peer, "zc")
        assert ("self-test before the recording FAILED: layer 0 rows [0]" if case == "bad" else "self-test before the recording not possible: no row of the shared file") in caplog.text


# ------------------------------------------------------------------------------------------------------------------------------------------------------ the 5090
def _host(arenas, sh):
    zc = Z.ZcHost(arenas, device="cpu", layers=L, hidden=N_EMBD, top_k=TOPK, max_rows=8, ptr_fn=lambda p: int(p), z_max=8, share=sh)

    def compute(l, x, slots, w):
        s = slots.numpy()
        zc.meta[l, 1], zc.meta[l, 2] = 0, int((s >= 0).sum())
        zc.out, rc = Z._sim_total(Z.sim_lib(), x, s, w, zc.arenas[l], zc.R, zc.H, zc.n_ff, Z.zc_word(zc.a16, getattr(zc, "wfmt", 0)))
        assert rc == 0

    zc.compute, zc.add = compute, lambda l, x, s, w, total: total.add_(zc.out)
    return zc


def test_the_5090s_slot_path_tests_on_the_probe_row_of_an_empty_tier(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    arenas, sh, _ = _boot()
    zc = _host(arenas, sh)
    assert not zc.ok_h.any() and Z.selftest_rows_slot(zc)[:2] == (0, [0])
    ok, why = Z.selftest(zc)
    assert ok and "expert 117 of layer 0 in the pinned reserve" in why, why
    assert not zc.owner_h.any() and not zc.ok_h.any()       # nobody owns the row for it
    del arenas[0][0]._zc_probe
    ok, why = Z.selftest(zc)
    assert not ok and f"{L * R} empty pinned reserve row(s) are mapped" in why
    arenas, sh, _ = _boot(empty=False)
    zc = _host(arenas, sh)
    assert Z.selftest_rows_slot(zc) == (0, [0, 1], "") and Z.selftest(zc)[0]


# ------------------------------------------------------------------------------------------------------------------------------------------------------ the booking
def test_the_steps_are_booked_while_a_boot_can_record_them(monkeypatch):
    from flliper.srt import formhp_plan as P

    names = ("FLLIPER_FORMHP_ZC", "FLLIPER_FORMHP_ZC_PEERS", "FLLIPER_FORMHP_RESERVE_PIN")
    for n in names:
        monkeypatch.delenv(n, raising=False)
    want = P.peer_ladder_zc_mib(64)
    assert P.peer_ladder_graph_mib(64) + want >= 296.0 > P.peer_ladder_graph_mib(64) and P.peer_ladder_zc_mib(0) == 0.0
    whole = P.peer_runtime_measured_mib(ladder_rungs=64)
    for n in names:
        monkeypatch.setenv(n, "0")
        assert P.peer_ladder_zc_mib(64) == 0.0 and abs(whole - P.peer_runtime_measured_mib(ladder_rungs=64) - want) < 1e-6
        monkeypatch.setenv(n, "1")
    from test_formhp_ladder3080b_1110 import _ledger

    lump, got = _ledger(64)
    e = got[P.PEER_LADDER_ZC_ITEM]
    assert abs(e.mib - want) < 1e-6 and e.phase == "capture" and abs(sum(x.mib for x in got.values()) - lump) < 1e-6
    monkeypatch.setenv(names[2], "0")
    lump0, got0 = _ledger(64)
    assert P.PEER_LADDER_ZC_ITEM not in got0 and abs(lump - lump0 - want) < 1e-6
