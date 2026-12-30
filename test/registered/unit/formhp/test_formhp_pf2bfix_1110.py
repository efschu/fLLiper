# SPDX-License-Identifier: Apache-2.0
"""pf2bfix-1110: the three locks that made every 7xc3 PF2b episode "verdict=pf2a".

(A) HANDSHAKE KEY. The host wrote the PF2b offer under ``pf2b_offer``, the V100 peer read ``pf2b_stage`` -> the stage service never started on a V100, the reply carried
    no ``pf2b_stage: 1``, ``QSA CAPABLE v100=none not_capable=[...no stage service...]``. ONE key host -> peer now (``pf2b_offer``), the legacy name accepted for
    the transition and NAMED (FORMHP-PF2B-HS-KEY); ``pf2b_stage`` stays the peer -> host reply flag. The round trip below builds the host's handshake from the real
    classes, validates it with the peer's own ``validate_handshake``, STARTS the real StageService through ``V100Peer._start_stage`` and reads the reply the way the
    host does (formhp_pf2b_qsa.refresh_capability -> the line ``QSA CAPABLE v100=v100a``). Mutant: unequal keys -> the round trip is red.
(B) ROOM CEILING of a 3080. The household lends only with a measured ``room_ceiling_mib``; only ChunkFit set it (the host). ``_peer_refresh`` now sets it at the SAME
    event that read the card's free by NVML, from the cascade mirror (formhp_peer_rows.lendable_mib).
(C) NO PERMANENT CAP. A refusal's cap (``_COVER``) held for every later plan until a *granted* booking cleared it -- which could never come, the plan no longer booked.
    Now it stands while the household's reading stands, is re-measured at the next planning event and dropped when it moved; the planner's reason is on the plan line.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_pf2b_book as B  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as VH  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

MOE = pathlib.Path(VP.__file__).parent


# ======================================================================================================================================
# (A) the handshake key, round trip host <-> peer
# ======================================================================================================================================
def _offer():
    """The host's static offer from the real ``formhp_pf2b_boot.pf2b_offer`` pieces (no global server args: layer_kinds None)."""
    from flliper.srt import formhp_pf2b_boot as BT

    ms = types.SimpleNamespace(owners=(0, 1, 2, 3, 4), required_owner_window_bytes=lambda o: 1000 * 4096)
    BT.all_owner_geometry, keep = (lambda g: ms), BT.all_owner_geometry
    BT._HOST["aux_ids"], BT._HOST["rope_theta"] = [1, 22, 46], 1e7
    try:
        return VH._pf2b_offer(types.SimpleNamespace(), 3)
    finally:
        BT.all_owner_geometry = keep
        BT._HOST.pop("aux_ids", None)
        BT._HOST.pop("rope_theta", None)


def _host_handshake(offer, rank=3):
    import test_formhp_v100_join_1106 as j

    g = j._geometry()
    from flliper.srt.layers.moe.formhp_control import ControlLayout

    ctl_end = ControlLayout.of(g, j.MAX_CELLS).end
    return VH.build_handshake(
        geometry=g, rank=rank, boot_id="pf2bfix-1110", tier_map=j._tier_map(), prefill=(rank != 4), max_cells=j.MAX_CELLS, counter_base=0,
        host_window={"kind": "shm", "path": f"formhp-v100-host-r{rank}.win", "size": ctl_end}, peer_window={"kind": "shm", "path": f"formhp-v100-peer-r{rank}.win"},
        board_path="formhp-detach-pf2bfix.board", board_world=5, model_dir="/models/nf-nvfp4", deadline_s=300.0, host_timeout_s=60.0,
        decode_buckets=(1, 2, 4, 6, 8), prefill_tiers=((5,) if rank == 3 else ()), pf2b_offer=offer)


class _Win:
    def __init__(self, n):
        self.size, self.t, self.reply = int(n), torch.zeros(1, dtype=torch.uint8), {"kind": "bar1", "bytes": int(n)}


def _peer_stub(rank=3, g=None):
    return types.SimpleNamespace(rank=rank, dev=torch.device("cpu"), shm_dir="/x", bdf="0000:14:00.0", reply={}, request_quiet=lambda r: None, g=g)


def _round_trip(monkeypatch, handshake_fn=None, *, rank=3):
    """host handshake -> JSON (the file) -> the peer's validate_handshake -> V100Peer._start_stage with the REAL StageService (CPU, windows / probe stubbed)
    -> the reply as the host reads it. -> (peer log lines, reply, the QSA capable set, why-not map)."""
    lines = []
    monkeypatch.setattr(VP, "log", lines.append)
    # S5a (Ein Code): the stage service is the SHARED WorkerStageService (formhp_pf2b_stagesvc.install_seat); a CPU box has no sm70 card -> the profile is fixed
    from flliper.srt import formhp_card_profile as CP
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt import formhp_pf2b_order as OR
    from flliper.srt import formhp_pf2b_stagesvc as SS

    monkeypatch.setattr(CP, "current", lambda device=None: CP.SM70)
    SS.reset_for_tests()
    BT.reset_for_tests()
    OR.reset_for_tests()
    hs = (handshake_fn or (lambda: _host_handshake(_offer(), rank)))()
    hs = json.loads(json.dumps(hs, sort_keys=True))                                         # the handshake FILE
    v = VP.validate_handshake(hs)
    peer = _peer_stub(rank, v["geometry"])
    VP.V100Peer._note_offer_key(peer, v)
    if v.get("pf2b_stage") is not None:
        VP.V100Peer._start_stage(peer, v["pf2b_stage"])
    svc = getattr(peer, "stage_svc", None)
    reply = json.loads(json.dumps(peer.reply))                                                # the reply FILE
    cards, why = Q.capable_cards([{**reply, "rank": rank}])
    return lines, reply, cards, why, svc


def test_a_the_host_writes_and_the_peer_reads_one_key_the_stage_service_starts_and_the_host_sees_capable(monkeypatch, caplog):
    lines, reply, cards, why, svc = _round_trip(monkeypatch)
    assert svc is not None, lines
    assert reply["pf2b_stage"] == 1 and reply["pf2b_stage_info"]["state"] == "listening" and reply["pf2b_stage_info"]["profile"] == "sm70"
    from flliper.srt import formhp_pf2b_order as _OR

    assert _OR.opens_region(reply) and _OR.v100_lease_capable([{**reply, "rank": 3}])[0]       # the host's own reading of the capability
    assert reply["pf2b_stage_info"]["stage_bytes"]["graph_need_mib"] == 0.0                   # no seed: the stage compute is refused by name
    assert reply["pf2b_lease"] == 1 and reply["pf2b_lease_ver"] == 2                           # S5a: the V100 answers the LEND like a 3080 (the host checks the version)
    # the compute part is not wired in P1: the card reports qsa=0 BY NAME (the planner gives it no QSA layer), never a silent "capable"
    assert reply["pf2b_stage_info"]["qsa"] == 0 and reply["pf2b_stage_info"]["qsa_why"] and "v100a" in why   # CPU box: no 1Cat ops (or not wired): named
    assert any("FORMHP-PF2B-HS-KEY rank 3" in x and "came under 'pf2b_offer'" in x and "LEGACY" not in x for x in lines), lines
    assert svc.rank == 3 and svc.card == "v100a" and svc.profile.name == "sm70" and svc.tp_world == 3   # ONE WorkerStageService, registered as the process's handler
    from flliper.srt import formhp_pf2b_order as OR

    assert OR._PEER["handler"] == svc.handler
    # the host's line, as refresh_capability writes it: the V100 is NOT QSA-capable until the compute part (step 4) reports qsa=1 -- named
    caplog.set_level(logging.INFO, logger=Q.__name__)
    prev = Q._STATE["cap"]
    try:
        Q._STATE["cap"] = None
        Q.refresh_capability([{**reply, "rank": 3}])
        assert any("QSA CAPABLE v100=none" in r.getMessage() and "qsa=0" in r.getMessage() for r in caplog.records), [r.getMessage() for r in caplog.records]
    finally:
        Q._STATE["cap"] = prev
        S.set_qsa_capable(prev or frozenset())


def test_a_the_two_constants_are_one_by_source():
    h = (MOE / "formhp_v100_host.py").read_text()
    p = (MOE / "formhp_v100_peer.py").read_text()
    assert 'PF2B_OFFER_KEY = "pf2b_offer"' in h and 'PF2B_OFFER_KEY = "pf2b_offer"' not in p   # einecode S2: defined once, the peer imports it
    assert VH.PF2B_OFFER_KEY is VP.PF2B_OFFER_KEY and VH.PF2B_OFFER_KEY == "pf2b_offer" and VP.PF2B_OFFER_LEGACY_KEY == "pf2b_stage"
    assert "hs[PF2B_OFFER_KEY] = dict(pf2b_offer)" in h and 'hs["pf2b_stage"]' not in h
    assert "pf2b_offer_of(hs)" in p


def test_a_mutant_unequal_keys_the_round_trip_is_red(monkeypatch):
    monkeypatch.setattr(VH, "PF2B_OFFER_KEY", "pf2b_offer_x")                                  # the host writes another name
    lines, reply, cards, why, svc = _round_trip(monkeypatch)
    assert svc is None and "pf2b_stage" not in reply                                           # no stage service, no reply flag ...
    assert cards == frozenset() and why["v100a"] == "no stage service (pf2b_stage != 1)"       # ... = the 7xc3 line
    assert any("carries no PF2b offer" in x for x in lines), lines                             # and the peer SAYS so (before: silence)


def test_a_legacy_key_is_accepted_and_named(monkeypatch):
    def old_host():
        hs = _host_handshake(_offer())
        hs["pf2b_stage"] = hs.pop("pf2b_offer")                                                # a host of before 10.11. (the doc's first reading)
        return hs

    lines, reply, cards, why, svc = _round_trip(monkeypatch, old_host)
    assert svc is not None and reply["pf2b_stage"] == 1
    assert any("came under 'pf2b_stage'" in x and "LEGACY" in x and "canonical 'pf2b_offer'" in x for x in lines), lines


def test_a_both_keys_the_canonical_one_wins(monkeypatch):
    def both():
        hs = _host_handshake(_offer())
        hs["pf2b_stage"] = {"version": 1, "window_bytes": 12345}                               # a stale alias beside it
        return hs

    lines, reply, cards, why, svc = _round_trip(monkeypatch, both)
    assert svc is not None and reply["pf2b_stage"] == 1
    assert any("came under 'pf2b_offer'" in x for x in lines)


@pytest.mark.parametrize("key", ["pf2b_offer", "pf2b_stage"])
def test_a_a_wrong_type_under_either_key_is_refused_by_name(key):
    import test_formhp_v100_join_1106 as j

    hs = json.loads(json.dumps(j._handshake(3, "/tmp/unused")))
    hs[key] = "yes"
    with pytest.raises(VP.V100PeerError, match=key):
        VP.validate_handshake(hs)


def test_a_no_offer_at_all_is_no_service_and_the_golden_handshake_is_unmoved():
    import test_formhp_v100_join_1106 as j

    hs = json.loads(json.dumps(j._handshake(3, "/tmp/unused")))
    assert "pf2b_offer" not in hs and "pf2b_stage" not in hs
    v = VP.validate_handshake(hs)
    assert v["pf2b_stage"] is None and v["pf2b_offer_key"] is None


def test_a_the_peer_imports_the_tree_only_where_the_one_list_allows():
    """einecode S2: the V100 peer is a member of the tree; the flliper modules it may import are ONE exact list (test_formhp_nocpu_1108.PEER_TREE_MODULES, shared by
    the pins), the stage service and END2 among them -- no second copy of the list here."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_nocpu_1108 as nc

    got = nc.peer_tree_modules(str(MOE / "formhp_v100_peer.py"))
    assert got == nc.PEER_TREE_MODULES, (sorted(set(got) - set(nc.PEER_TREE_MODULES)), sorted(set(nc.PEER_TREE_MODULES) - set(got)))
    assert "flliper.srt.formhp_pf2b_stagesvc" in got and "flliper.srt.formhp_pf2b_end2" in got


# ======================================================================================================================================
# (B) the 3080's room ceiling, set at the planning event
# ======================================================================================================================================
def _board(views, nvml=None):
    ns = types.SimpleNamespace(view=lambda c: views.get(int(c)))
    if nvml is not None:
        ns.nvml_free_mib = lambda c: nvml.get(int(c))
    return ns


def _rows(lend=None, host_not_lendable=None):
    return types.SimpleNamespace(enabled=lambda: True, HOST_NOT_LENDABLE=dict(host_not_lendable or {}), lendable_mib=lend)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PEER", raising=False)
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_vram_ledger", raising=False)
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_peer_rows", raising=False)
    monkeypatch.setattr(vh._LOG, "keep_lines", 400)
    vh._LOG.lines.clear()
    vh.reset_for_tests()
    B._COVER.clear()
    B._COVER_FP.clear()
    B._COVER_NEED.clear()
    yield
    vh.reset_for_tests()
    B._COVER.clear()
    B._COVER_FP.clear()
    B._COVER_NEED.clear()


STAGE = lambda need: vh.Ask("pf2b-stage", need, min_mib=need, need_src="priced", rows=4096, may_lend=True)   # noqa: E731 -- what formhp_pf2b_book asks


def test_b_without_a_ceiling_a_stage_ask_beyond_free_is_refused_the_7xc3_line(monkeypatch):
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 1200.0, "ret": 0.0}}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", _rows(lend=lambda c: 0.0))        # the mirror has nothing / no driver
    h = vh.get(1)
    assert h.snapshot.lend_ok and h.snapshot.room_ceiling_mib == 0.0
    g = vh.BOSS.pass_start(h, STAGE(3099.0), dry=True)
    assert not g.ok and "Decke der leihbaren Zeilen nicht gemessen" in g.reason


def test_b_the_ceiling_comes_from_the_mirror_at_the_event_and_the_stage_ask_is_granted(monkeypatch):
    views = {1: {"free": 3000.0, "ret": 0.0}}                                                            # the board's figure is NOT what counts ...
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board(views, nvml={1: 1200.0}))    # ... NVML's free at this event is
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", _rows(lend=lambda c: 6000.0 if c == 1 else 0.0))
    h = vh.get(1)
    s = h.snapshot
    assert s.room_ceiling_mib == 6000.0 and s.free_mib == 1200.0 and "NVML" in s.src["frei"] and "lendable_mib" in s.src["decke"]
    g = vh.BOSS.pass_start(h, STAGE(3099.0), dry=True)
    assert g.ok and g.room_target_mib > 0 and "Peer-Leihweg fehlt" not in g.reason
    assert any("PEER card=1 room ceiling 0 -> 6000 MiB" in ln and "by NVML" in ln and "1200" in ln for ln in vh._LOG.lines), list(vh._LOG.lines)[-5:]


def test_b_the_ceiling_follows_the_mirror_at_every_event_and_is_clamped_by_it(monkeypatch):
    mirror = {1: 6000.0}
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 1500.0, "ret": 0.0}}, nvml={1: 1500.0}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", _rows(lend=lambda c: mirror.get(c, 0.0)))
    h = vh.get(1)
    assert h.snapshot.room_ceiling_mib == 6000.0
    mirror[1] = 800.0                                                                                    # the placement changed: fewer tail rows to empty
    assert vh.get(1).snapshot.room_ceiling_mib == 800.0
    g = vh.BOSS.pass_start(h, STAGE(3099.0), dry=True)                                                            # the ask beyond what free + the ceiling carry is cut at it
    assert "room ceiling 800 MiB" in g.reason and not g.ok and "min 3099 MiB does not fit" in g.reason     # cut at the ceiling, then refused for its minimum (named)
    mirror[1] = 0.0
    assert vh.get(1).snapshot.room_ceiling_mib == 0.0                                                    # gone again: nothing to lend, never a stale ceiling


def test_b_a_card_the_rows_never_lend_keeps_lend_ok_false_and_a_failing_mirror_is_named_once(monkeypatch):
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 1500.0, "ret": 0.0}}))
    boom = []

    def bad(c):
        boom.append(c)
        raise RuntimeError("no driver")

    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", _rows(lend=bad, host_not_lendable={1: "refused"}))
    h = vh.get(1)
    vh.get(1)
    assert not h.snapshot.lend_ok and h.snapshot.room_ceiling_mib == 0.0 and len(boom) == 2
    assert sum("room ceiling not read" in ln for ln in vh._LOG.lines) == 1


def test_b_the_real_rows_module_answers_through_its_driver(monkeypatch):
    from flliper.srt import formhp_peer_rows as pr

    # the autouse ``_clean`` of this file deletes the module from sys.modules before every test (the "rows mechanism not loaded" scenarios). ``from flliper.srt import X`` then
    # answers from the package attribute when ANY earlier test of the process imported the real module -- sys.modules stays empty and the household (which looks the module up
    # there, "no import inside a decision") reads no ceiling. Register the module this test drives where the household looks.
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", pr)
    drv = types.SimpleNamespace(peer_room_boss_info=lambda: {1: {"lend_ok": True, "ceiling_mib": 4321.0}})
    monkeypatch.setitem(pr._HOST, "driver", drv)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 1500.0, "ret": 0.0}}, nvml={1: 1500.0}))
    assert vh.get(1).snapshot.room_ceiling_mib == 4321.0
    assert "_peer_ceiling(h, int(card), nv)" in inspect.getsource(vh._peer_refresh)                      # set at the event that read NVML's free


def test_b_mutant_no_ceiling_call_is_caught(monkeypatch):
    monkeypatch.setattr(vh, "_peer_ceiling", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 1200.0, "ret": 0.0}}, nvml={1: 1200.0}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", _rows(lend=lambda c: 6000.0))
    g = (lambda h: vh.BOSS.pass_start(h, STAGE(3099.0), dry=True))(vh.get(1))
    assert not g.ok                                                                                      # the lock of 7xc3: the ask is refused without the ceiling


# ======================================================================================================================================
# (C) no permanent cap
# ======================================================================================================================================
def _stage_refusal(monkeypatch, views, nvml, mirror):
    """The 7xc3 episode 1: the 3080a household refuses a stage ask beyond free + trimmable (no measured ceiling) -> book.begin stores a cap."""
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board(views, nvml=nvml))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", _rows(lend=lambda c: mirror.get(c, 0.0)))
    b = B.begin({1: 3099.0, 2: 3099.0}, 0.0, rows=4096)
    return b


def test_c_a_single_refusal_does_not_cap_every_later_plan_the_cap_is_re_measured_at_the_planning_event(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=B.__name__)
    monkeypatch.setattr(S, "_v100_free", lambda card: (5000.0, "nvml"))                                  # vramask-1110: a V100 without a measured free is no stage candidate; here they are measured
    views = {1: {"free": 1200.0, "ret": 0.0}, 2: {"free": 6000.0, "ret": 0.0}}
    nvml = {1: 1200.0, 2: 6000.0}
    mirror = {1: 0.0, 2: 0.0}                                                                           # 7xc3: no ceiling measured anywhere
    b = _stage_refusal(monkeypatch, views, nvml, mirror)
    assert not b.ok and "Peer-Leihweg fehlt" in b.reason
    assert B._COVER.get(1) is not None and B._COVER_FP.get(1) is not None                              # the cap stands for now ...
    caps = B.cover_caps()
    assert caps.get("3080a") == pytest.approx(B._COVER[1])                                             # ... while the SAME reading stands (nothing moved)
    capped = S.plan([13440] * 5, 0, cap_mib=caps)
    # pf2bplan-1110 + decision 11.11.: the 7xc3 verdict (for the whole plan) is gone, AND room is no longer even a leaving reason --
    # the capped card KEEPS its stage, the cap stays its limit, the need over it rides on the plan for the booking (the Hauptverteiler creates the room).
    assert "no cut fits" not in capped.reason and capped.verdict == "stages", (capped.reason, capped.verdict)
    assert any(st.card == "3080a" and st.layers > 0 for st in capped.stages), capped.stages
    assert capped.limit_mib["3080a"] <= caps.get("3080a", capped.limit_mib["3080a"]) + 1e-6 and capped.need_mib.get("3080a") is not None
    # the cause moves: the card has free room now that COULD cover the refused need (NVML at this planning event) -> the cap is dropped, no clock, no booking needed
    nvml[1] = 4500.0
    assert B.cover_caps() == {} or "3080a" not in B.cover_caps()
    assert 1 not in B._COVER and 1 not in B._COVER_FP
    assert any("card=1 cap" in r.getMessage() and "dropped at this planning event" in r.getMessage() and "could cover" in r.getMessage() for r in caplog.records)
    assert S.plan([13440] * 5, 0, cap_mib=B.cover_caps() or None).verdict == "stages"                   # re-planned afresh: the stages the planner wants


def test_c_the_ceiling_arriving_ends_the_cap_without_any_booking(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=B.__name__)
    views = {1: {"free": 1200.0, "ret": 0.0}, 2: {"free": 6000.0, "ret": 0.0}}
    nvml = {1: 1200.0, 2: 6000.0}
    mirror = {1: 0.0, 2: 0.0}
    _stage_refusal(monkeypatch, views, nvml, mirror)
    assert "3080a" in B.cover_caps()
    mirror[1] = 6000.0                                                                                  # fix B: the mirror's rows are measured as the ceiling
    assert "3080a" not in B.cover_caps()
    assert any("dropped at this planning event" in r.getMessage() and "could cover" in r.getMessage() and "ceiling 0" in r.getMessage() for r in caplog.records)
    assert B.begin({1: 3099.0}, 0.0, rows=4096).ok                                                     # and the household now books the stage (A+B+C together)


def test_c_mutant_a_cap_that_is_never_re_measured_stays_forever_and_is_caught(monkeypatch):
    monkeypatch.setattr(B, "_cover_revalidate", lambda *a, **k: None)                                  # the old behaviour
    views = {1: {"free": 1200.0, "ret": 0.0}, 2: {"free": 6000.0, "ret": 0.0}}
    nvml = {1: 1200.0, 2: 6000.0}
    _stage_refusal(monkeypatch, views, nvml, {1: 0.0, 2: 0.0})
    nvml[1] = 9000.0
    assert "3080a" in B.cover_caps()                                                                    # stale: the very lock; the real code drops it (test above)


def test_c_a_cap_stands_while_the_reading_cannot_cover_the_need_a_granted_booking_clears_it(monkeypatch):
    views = {1: {"free": 1200.0, "ret": 0.0}, 2: {"free": 6000.0, "ret": 0.0}}
    nvml = {1: 1200.0, 2: 6000.0}
    _stage_refusal(monkeypatch, views, nvml, {1: 0.0, 2: 0.0})
    nvml[1] = 1200.0 + B.COVER_TOL_MIB - 1.0                                                            # inside the tolerance: the same cause
    assert "3080a" in B.cover_caps()
    nvml[1] = 1200.0 + B.COVER_TOL_MIB + 5.0                                                            # moved, but cannot cover 3099 MiB: the cap STANDS (pf2bfix2 N1)
    assert "3080a" in B.cover_caps()
    B._COVER[1], B._COVER_FP[1], B._COVER_NEED[1] = 99.0, (1.0, 0.0, True, True), 3099.0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", _rows(lend=lambda c: 6000.0))
    nvml[1] = 5000.0
    assert B.begin({1: 3099.0}, 0.0, rows=4096).ok and B._COVER == {} and B._COVER_FP == {} and B._COVER_NEED == {}


def test_c_an_account_that_cannot_be_re_measured_does_not_keep_a_cap(monkeypatch):
    B._COVER[1], B._COVER_FP[1] = 133.0, (133.0, 0.0, True, True)
    assert B.cover_caps(haus_get=lambda c: None) == {} and B._COVER == {}                              # no household = no cause = no cap
    B._COVER[1], B._COVER_FP[1] = 133.0, (133.0, 0.0, True, True)

    def boom(c):
        raise RuntimeError("nvml")

    assert B.cover_caps(haus_get=boom) == {} and B._COVER == {}


def test_c_a_test_double_without_a_snapshot_keeps_the_old_rule(monkeypatch):
    """Accounts without a snapshot (the book tests' doubles) have no reading to re-measure: the cap stands until a booking clears it, as before."""
    class Fake:
        def pass_start(self, ask):
            return types.SimpleNamespace(ok=False, covered_mib=1500.0, reason="x", lend_slots=0, to_partner=0)

        def pass_end(self, *a, **k):
            return None

    b = B.begin({1: 3000.0}, 0.0, rows=4096, haus_get={1: Fake()}.get)
    assert not b.ok and B.cover_caps() == {"3080a": 1500.0} and B._COVER_FP == {}


def test_c_the_plan_line_names_the_planners_reason_and_the_household_caps(monkeypatch, caplog):
    log = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "pf2bfix_smoke.log"
    log.write_text("PF2B-STAGESMOKE coherence ... ok=1\nPF2B-STAGESMOKE DONE rc=0\n")
    monkeypatch.setenv(G.SMOKE_ENV, str(log))
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_RUNNER", raising=False)
    monkeypatch.setattr(G, "REAL_RUNNER", True)
    monkeypatch.setattr(G, "build_sites", lambda srt_dir=None: {k: (2, 2) for k in G.REQUIRED_KINDS})
    G.reset_for_tests()
    G.ensure_selftest(sync=True)
    caplog.set_level(logging.INFO, logger=G.__name__)
    B._COVER[1] = 133.0                                                                                 # a cap without a reading (a double): stands, and is NAMED
    ep = G.episode_begin(13440 * 5, 0, sync=True)
    msgs = [r.getMessage() for r in caplog.records if "plan episode:" in r.getMessage()]
    assert ep is not None and msgs, caplog.text
    line = msgs[-1]
    # pf2bplan-1110 + decision 11.11.: a cap below what a stage needs on that card (133 MiB < one layer) takes NEITHER the card out of the chain NOR the
    # plan down ("require_all": Boot 0512, cap 0 on 3080a -> 33 x). The cap rides on the line as the household's figure (household_caps=),
    # the card holds its stage, the plan is priced; only SERVICE refusals still name cards out in stage_dropped.
    assert "household_caps={'3080a': 133}" in line and "reason=vram / rules: no cut fits" not in line, line
    assert "stage_dropped=-" in line and "3080a[" in line.split("stages=", 1)[1].split(" ", 1)[0], line                       # the capped card keeps its stage, room names nothing out
    B._COVER.clear()
    caplog.clear()
    ep2 = G.episode_begin(13440 * 5, 0, sync=True)
    line2 = [r.getMessage() for r in caplog.records if "plan episode:" in r.getMessage()][-1]
    assert ep2.ready and "verdict=stages" in line2 and "reason=gain" in line2 and "household_caps=-" in line2, line2
    G.reset_for_tests()
