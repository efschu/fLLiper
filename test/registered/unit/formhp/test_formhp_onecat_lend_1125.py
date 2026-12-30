# SPDX-License-Identifier: Apache-2.0
"""formhp-onecat-lend-1125 (221): the V100 MEMBER seat (one-code form, rank 3 / 4 of five cards) lends by RELEASE like the external V100 partner did.

(the V100 stage's attention K/V did not fit). Z1D24 (66e57a5681): "FORMHP-PEER-ROWS
HOST card=3 lendable_mib=0 lend_ok=False" -- the member built no lender and the host never got its geometry (a member has no join answer). Pinned here:

  * the member's side: ``formhp_onecat_tier.build_onecat_lend`` builds ``ReleaseBackend`` + ``ReleaseLend`` over the library's VMM arena with THIS ingest as the guard,
    registers it for the tier (PeerControl's ROWS record reaches it through ``formhp_peer_rows.apply``) and keeps the geometry for the member's EXISTING reply
    (``formhp-pf2b-member-r<rank>.json``, section ``vram``: no second file); a seat that cannot lend says so by name, reports ``backend=none`` and never raises;
  * the host's side: ``formhp_peer_release`` takes ``vram.geometry`` where the reply is read (``register_member``) and at its first question about the card
    (``geometry`` / ``ready`` -> the reply's reader), once; a reply without one, a 3080's card or the switch off change nothing.

CPU only, plain pytest, never -n."""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_v100lend_host_1110 as H  # noqa: E402
from flliper.srt import formhp_peer_release as rel  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.delenv(rel.MEMBER_ENV, raising=False)
    rel.reset_for_tests()
    OT._LEND.clear()
    yield
    rel.reset_for_tests()
    OT._LEND.clear()


class _Rows:
    """The ROWS library's three names the builder uses, recording what it was given."""

    def __init__(self):
        self.registered = []

    class SimpleLayout:
        def __init__(self, rows):
            self.rows = rows

    class ReleaseBackend:
        def __init__(self, arena, fields, demand=False, events=None):
            self.arena, self.fields, self.demand, self.events = arena, dict(fields), bool(demand), events

    class ReleaseLend:
        def __init__(self, backend, geo, tier, ingest, *, layers, nsh, per_sub_vmm, logf=None):
            self.backend, self.geo, self.tier, self.ing, self.layers, self.nsh, self.per_sub_vmm = backend, dict(geo), int(tier), ingest, dict(layers), int(nsh), dict(per_sub_vmm)

    def register_release(self, rl, tier):
        self.registered.append((rl, int(tier)))


def _lib(geo):
    vm = types.SimpleNamespace(arena=types.SimpleNamespace(backed_bytes=6497 << 20), demand=True, event=lambda *a, **k: None,
                               sizes={"w13": 8 << 20, "w2": 4 << 20}, offsets={"w13": 0, "w2": 8 << 20}, va=lambda f, off=0: 0x302000000 + off)
    layers = [int(o) for o, _off, _cap in geo["layers"]]
    return types.SimpleNamespace(vmm=vm, layers=layers, vmm_geometry=lambda: dict(geo),
                                 field_rows=lambda L: {"w13": (0x302000000, 409600, 4), "w2": (0x302800000, 204800, 4)})


def test_221_the_member_builds_the_lender_registers_it_and_its_reply_carries_the_geometry():
    geo, R, said, ing = H.geo_dict(), _Rows(), [], object()
    assert OT.member_geometry() is None
    out = OT.build_onecat_lend(_lib(geo), ing, tier=4, card=3, profile=types.SimpleNamespace(name="v100", arena_backend="release"), log=said.append, rows_lib=R)
    rl, tier = R.registered[0]
    assert out["lend"] is rl and tier == 4 and rl.ing is ing and rl.backend.demand is True and rl.nsh == int(geo["nsh"])
    assert rl.layers == {int(o): (int(off), int(cap)) for o, off, cap in geo["layers"]} and set(rl.geo) == set(rl.layers)
    assert any("member card 3 tier 4 ON: backend=release" in m for m in said)
    assert OT.member_geometry() == geo                                   # what formhp_pf2b_stagesvc._member_vram_start puts into the reply's vram
    # the member's stage service: the reply's vram section carries it whatever the ask socket does (here: switched off)
    from flliper.srt import formhp_pf2b_stagesvc as SV

    svc = types.SimpleNamespace(rank=3)
    os.environ[SV.MEMBER_VRAMASK_ENV] = "0"
    try:
        vram = SV._member_vram_start(svc, None)
    finally:
        os.environ.pop(SV.MEMBER_VRAMASK_ENV, None)
    assert vram["geometry"] == geo and "error" in vram
    # the HOST: nothing registered -- its first question about card 3 asks the reply's reader, once
    asked = []
    rel._MEMBER_SOURCE[0] = lambda c: (asked.append(c), {"rank": c, "vram": vram} if c == 3 else None)[1]
    assert rel.ready(3) is True and rel.geometry(3).layers == tuple(sorted((int(o), int(off), int(cap)) for o, off, cap in geo["layers"]))
    assert rel.ready(3) is True and asked == [3]                         # registered: not asked again
    assert rel.ready(4) is False and "no member seat published one" in rel.why_not(4) and rel.ready(1) is False and asked == [3, 4]   # a 3080 is never looked up


def test_221_a_seat_that_cannot_lend_says_so_reports_none_and_never_raises():
    geo, said = H.geo_dict(), []
    for kw, word in (({"profile": types.SimpleNamespace(name="x", arena_backend="pool")}, "lends by 'pool'"), ({"ing": None}, "no swap lane")):
        R = _Rows()
        args = {"ing": object(), "profile": types.SimpleNamespace(name="v100", arena_backend="release")}
        args.update(kw)
        out = OT.build_onecat_lend(_lib(geo), args["ing"], 5, 4, profile=args["profile"], log=said.append, rows_lib=R)
        assert out["lend"] is None and not R.registered and out["geometry"]["backend"] == "none" and word in out["geometry"]["why"]
        assert OT.member_geometry()["backend"] == "none"
    # a library without a VMM arena, and a builder that raises inside
    out = OT.build_onecat_lend(types.SimpleNamespace(layers=[]), object(), 5, 4, log=said.append, rows_lib=_Rows())
    assert out["lend"] is None and "no VMM arena" in out["geometry"]["why"]
    bad = _lib(geo)
    bad.field_rows = lambda L: (_ for _ in ()).throw(RuntimeError("boom"))
    out = OT.build_onecat_lend(bad, object(), 5, 4, log=said.append, rows_lib=_Rows())
    assert out["lend"] is None and "did not build (RuntimeError: boom)" in out["geometry"]["why"] and any("OFF" in m for m in said)
    # the host reads "none" in the reply: refused by name, the card lends nothing
    assert rel.register_member(4, {"geometry": OT.member_geometry()}) is False and rel.ready(4) is False and "no geometry" in rel.why_not(4)


def test_221_a_reply_without_a_geometry_or_the_switch_off_changes_nothing(monkeypatch):
    geo = H.geo_dict()
    assert rel.register_member(3, {"ask_sock": "x"}) is None and rel.register_member(3, None) is None       # an older member image: no verdict, asked again later
    assert rel.register_member(1, {"geometry": geo}) is None                                                # a 3080 has no release geometry
    monkeypatch.setenv(rel.MEMBER_ENV, "0")
    rel._MEMBER_SOURCE[0] = lambda c: {"vram": {"geometry": geo}}
    assert rel.register_member(3, {"geometry": geo}) is None and rel.ready(3) is False                      # the switch: the host does not look, the member reports none
    monkeypatch.delenv(rel.MEMBER_ENV)
    assert rel.register_member(3, {"geometry": geo}) is True and rel.ready(3) is True
    assert rel.register_member(3, {"geometry": dict(geo, backend="none")}) is None and rel.ready(3) is True  # once per card and boot
    # a reader that raises, a reply that is no dict: never an error, asked again later (rate-limited)
    rel._MEMBER_SOURCE[0] = lambda c: (_ for _ in ()).throw(OSError("gone"))
    assert rel.ready(4) is False and rel._MEMBER.get(4, 0) != float("inf")


def test_221c_a_demand_arenas_caps_follow_the_hosts_tier_map():
    """Z1D27: "card=3 NO GEOMETRY: layer 0: the peer's geometry says cap 128, the host's tier map 51" -- the demand arena reserves addresses for 128 slots a
    layer, the host fills 51 (v100a) / 70 (v100b). For the host a layer ends at its own cap; the offsets stay the arena's."""
    geo = dict(H.geo_dict(cap=128, layers=3), demand=1)
    assert rel.register(3, geo)[0] is True
    before = rel.geometry(3)
    full = sum(rel.layer_yield(before, o, cap) for o, _off, cap in before.layers)
    g = rel.clamp_caps(3, {0: 51, 1: 70, 2: 128})
    assert [c for _o, _off, c in g.layers] == [51, 70, 128] and [off for _o, off, _c in g.layers] == [off for _o, off, _c in before.layers]
    assert rel.geometry(3) is g and g.cap_of(0) == 51
    part = sum(rel.layer_yield(g, o, cap) for o, _off, cap in g.layers)
    assert 0 < part < full                                              # the never-committed slots above the host's cap yield nothing
    # the tail [kept, host cap) of layer 0 lies at the arena's own offset: the same bytes as that slot range of the 128-slot layer
    off0 = before.layers[0][1]
    assert rel.layer_yield(g, 0, 51 - 10) == rel.yield_bytes(g.granule, g.nsh, g.fields, off0, 51, 41)
    assert rel.clamp_caps(3, {0: 51, 1: 70, 2: 128}) is g                # settled: nothing changes, nothing is said again
    # the host counts MORE slots than the layer has: untouched (the caller's equality check refuses the card by name)
    assert rel.clamp_caps(3, {0: 60}).cap_of(0) == 51
    # a plain (non-demand) geometry is never clamped
    assert rel.register(4, H.geo_dict(cap=128, layers=2))[0] is True and rel.clamp_caps(4, {0: 51}).cap_of(0) == 128


def test_221d_a_member_with_a_release_geometry_is_a_release_card_for_the_room(monkeypatch):
    """Z1D28: the household granted v100a a room of 2595 MiB and never started it -- ``_account_rows`` looked for an asking card in ``_V100`` (registered seats
    only). A world member with a registered release geometry counts; a 3080, a member without one, and an unregistered card do not."""
    import sys as _sys

    from flliper.srt import formhp_vram_haus as VH

    assert VH.is_release_card(3) is False and VH.is_release_card(1) is False
    assert rel.register(3, dict(H.geo_dict(), demand=1))[0] is True
    assert VH.is_release_card(3) is True and VH.is_release_card(4) is False and VH.is_release_card(1) is False and VH.is_release_card(0) is False
    # the account's rows: the member's release row is read now (before: {} without a look at the rows)
    rows = {3: {"backend": "release", "lend_ok": True, "ceiling_mib": 5866.0}, 1: {"backend": "pool", "lend_ok": True}}
    monkeypatch.setitem(_sys.modules, "flliper.srt.formhp_peer_rows", types.SimpleNamespace(peer_room_info=lambda: rows))
    asks = {3: (object(), object()), 1: (object(), object())}
    assert VH.BOSS._account_rows(asks) == {3: rows[3]}
    assert VH.BOSS._account_rows({1: asks[1]}) == {}                    # no release card asks: the decision as before
    rel.reset_for_tests()
    assert VH.BOSS._account_rows(asks) == {}                            # the geometry is gone (refused / another boot): no release room
