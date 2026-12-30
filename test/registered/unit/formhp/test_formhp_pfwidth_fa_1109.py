# SPDX-License-Identifier: Apache-2.0
"""formhp-pfwidth-1109 F-A: the plan books the PF2b stage regions only when they are HELD (prefill-7xa-ursache-1109.md U3).

230v7xa booked 2146 MiB on the 5090 / 1058 MiB on each 3080 into the expert-space arithmetic (92 / 134 expert seats, 7w5: 109 / 142) although
the regions never opened (``formhp-pf2b-credit: precondition ... credit=0.0/0.0/0.0``) and the runner was inactive (``device_smoke not given``);
REBOOK gave the bytes back after the seats were counted. Pinned:
  * ``formhp_plan.pf2b_regions_mib`` is 0 (i) without the device smoke, (ii) with a DONE smoke AND a credit region that can open: the planned
    bytes, (iii) when the credit precondition fails for the planned topology, smoke or not;
  * ``barlink_user_region.edges_precondition_why`` is the one rule of the plan and of the open (a pure function);
  * the rig plan (``propose_formhp``) keeps its expert seats without the smoke and pays them with it (the 109 -> 92 cell, here at test golden);
  * REBOOK stays for "booked but not opened" (the plan may still book, e.g. FLLIPER_FORMHP_PF2B_REGIONS_BOOK default with a smoke);
  * DEFAULT since 09.11.:
    PF2b EPISODE-ONLY -- nothing booked, nothing opened at boot, no PF2b item in the boot ledger,
    the rig plan keeps its full expert seats even with a smoke and a credit region that could open; boot_open names "PF2b episode-only", no error (7xc: with the epreg of v100lease it installs the per-episode EpisodeConfig and names "per-episode").
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import types

import pytest

from flliper.srt import formhp_pf2b_boot as B
from flliper.srt import formhp_plan as FP
from flliper.srt.distributed.device_communicators import barlink_user_region as BUR
from flliper.srt.pdflip import propose_formhp as PF
from test_formhp_gdn_state_1026 import QWEN38_FLASH_NEXT

SMOKE_ENV = "FLLIPER_FORMHP_PF2B_DEVICE_SMOKE"
RIG = [PF.FormhpCard("RTX 5090", 32607, 0, 256), PF.FormhpCard("RTX 3080", 20480), PF.FormhpCard("RTX 3080", 20480)]
COSTS = PF.CostLookups(0.164, 1.01, 7.65, "formb22 FORMHP-SWAP-TUNE 12:36:15")


@pytest.fixture(autouse=True)
def _production_booking(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS", raising=False)
    monkeypatch.delenv(SMOKE_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_MAMBA_SSM_DTYPE", "bfloat16")
    # the "booking follows what is held" rules (F-A) are the EMERGENCY form since 09.11. (FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0 = boot regions);
    # the episode-only default is pinned at the end of this file
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")
    FP._PF2B_NOT_BOOKED_LOGGED.clear()


def _smoke(monkeypatch, tmp_path, text="PF2B-STAGESMOKE DONE rc=0\n"):
    f = tmp_path / "smoke.log"
    f.write_text(text)
    monkeypatch.setenv(SMOKE_ENV, str(f))


def _credit_can_open(monkeypatch):
    """A topology whose credit region holds the byte-check area (the PF2b strand's fix of the 12 KiB credit region, simulated by the slot size)."""
    monkeypatch.setattr(BUR, "USER_REGION_CHECK_SLOT", 1024)


def _rig_slots():
    return PF.propose_formhp(RIG, "", PF.FormhpGoals(), COSTS, gdn_cfg=QWEN38_FLASH_NEXT)["plan"]["slots"]


# --- the pure rule -------------------------------------------------------------------------------------------------------------------------
def test_edges_precondition_is_one_pure_rule():
    big = 3 * BUR.USER_REGION_CHECK_SLOT
    assert BUR.edges_precondition_why([big] * 3, [(0, 1), (1, 2)], 3) == ""
    assert "do not name valid owners of >= %d bytes" % big in BUR.edges_precondition_why([big - 1] * 3, [(0, 1)], 3)
    assert BUR.edges_precondition_why([big] * 3, [(1, 1)], 3) != ""          # an edge to oneself
    assert BUR.edges_precondition_why([big] * 3, [(0, 3)], 3) != ""          # a rank outside the group
    assert BUR.edges_precondition_why([big] * 3, [], 3) == ""


def test_credit_precondition_is_met_since_the_check_slot_fix_of_the_pf2b_runner():
    # 7xc: desk/formhp-v100lease-1109 (b774a640c "Regionen CHECK_SLOT") sizes the credit region tp_world x 64 KiB -- the 7xa failure below is gone
    from flliper.srt import formhp_pf2b_regions as G

    assert G.CHECK_SLOT_BYTES == BUR.USER_REGION_CHECK_SLOT
    assert B.credit_precondition_why(3) == ""
    assert set(B.capacity_specs(B.all_owner_geometry(_base()), 3)["credit"].sizes) == {3 * G.CHECK_SLOT_BYTES}


def test_credit_precondition_fails_for_the_planned_capacity_as_in_7xa(monkeypatch):
    # the 7xa form (check slot 4 KiB in the plan): capacity_specs: max(CREDIT_BLOCKS x CREDIT_STRIDE = 5 KiB, tp_world x 4 KiB) = 12 KiB < 3 x 64 KiB
    # -- exactly the 7xa boot's credit=0.0/0.0/0.0
    from flliper.srt import formhp_pf2b_regions as G

    monkeypatch.setattr(G, "CHECK_SLOT_BYTES", 4096)
    why = B.credit_precondition_why(3)
    assert why.startswith("formhp-pf2b-credit: precondition:") and "12288" in why
    specs_credit = B.capacity_specs(B.all_owner_geometry(_base()), 3)["credit"]
    assert set(specs_credit.sizes) == {12288}
    assert BUR.edges_precondition_why(specs_credit.sizes, specs_credit.edges, 3) != ""   # the open's own rule says the same on the real specs


def _base():
    import dataclasses

    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=48,
                                  prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    return dataclasses.replace(base, window_bytes=max(base.required_host_window_bytes, base.required_peer_window_bytes))


def test_credit_precondition_with_a_credit_region_that_can_open(monkeypatch):
    _credit_can_open(monkeypatch)
    assert B.credit_precondition_why(3) == ""


# --- pf2b_regions_mib: the three cases -------------------------------------------------------------------------------------------------------
def test_regions_mib_without_smoke_is_zero(monkeypatch):
    _credit_can_open(monkeypatch)                                           # the credit is fine, only the smoke is missing
    assert FP.pf2b_regions_mib(True) == 0 and FP.pf2b_regions_mib(False) == 0
    assert "device_smoke not given" in B.booking_blocked_why(3)


def test_regions_mib_with_done_smoke_and_valid_edges_is_the_planned_bytes(monkeypatch, tmp_path):
    from flliper.srt import formhp_topology as topo

    _credit_can_open(monkeypatch)
    _smoke(monkeypatch, tmp_path)
    n = 1 + topo.PLANNED_PEERS + topo.external_peers()
    h, p = FP.pf2b_regions_mib(True), FP.pf2b_regions_mib(False)
    assert h > p > 0
    assert h == -(-B.planned_bytes(True, n_owners=n) // (1 << 20)) and p == -(-B.planned_bytes(False, n_owners=n) // (1 << 20))
    assert FP.host_post_pool_items_mib()[FP.PF2B_REGIONS_ITEM] == h
    _smoke(monkeypatch, tmp_path, "PF2B-STAGESMOKE FAILED rc=1\n")           # a smoke that did not pass books nothing either
    assert FP.pf2b_regions_mib(True) == 0 and "not passed" in B.booking_blocked_why(3)


def test_regions_mib_with_credit_precondition_failing_is_zero_even_with_smoke(monkeypatch, tmp_path):
    from flliper.srt import formhp_pf2b_regions as G

    monkeypatch.setattr(G, "CHECK_SLOT_BYTES", 4096)                        # the 7xa plan form (check slot 4 KiB): the 12 KiB credit region cannot open
    _smoke(monkeypatch, tmp_path)
    assert FP.pf2b_regions_mib(True) == 0 and FP.pf2b_regions_mib(False) == 0
    assert FP.PF2B_REGIONS_ITEM not in FP.host_post_pool_items_mib()


def test_off_switches_still_win(monkeypatch, tmp_path):
    _credit_can_open(monkeypatch)
    _smoke(monkeypatch, tmp_path)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS", "0")
    assert FP.pf2b_regions_mib(True) == 0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "0")
    assert FP.pf2b_regions_mib(True) == 0


def test_the_not_booked_effect_line_names_card_mib_and_reason_once(caplog):
    with caplog.at_level(logging.INFO, logger=FP.__name__):
        FP.pf2b_regions_mib(True)
        FP.pf2b_regions_mib(True)
        FP.pf2b_regions_mib(False)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PF2B-BOOK not booked" in r.getMessage()]
    assert len(lines) == 2 and "host" in lines[0] and "tp-peer" in lines[1] and "MiB" in lines[0] and "device_smoke not given" in lines[0]


# --- the rig plan: expert seats --------------------------------------------------------------------------------------------------------------
def test_rig_plan_keeps_the_expert_seats_without_smoke_and_pays_them_with_it(monkeypatch, tmp_path):
    no_smoke = _rig_slots()
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "0")
    never_booked = _rig_slots()
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK")
    assert no_smoke == never_booked                                          # F-A: 7w5's seats (109 / 142 on the rig, here at test golden 110 / ...)
    _credit_can_open(monkeypatch)
    _smoke(monkeypatch, tmp_path)
    booked = _rig_slots()                                                    # the regions held: their MiB come off the expert space (92 / 134)
    assert booked["host"] < no_smoke["host"] and booked["peer1"] < no_smoke["peer1"] and booked["peer2"] < no_smoke["peer2"]
    # with the smoke but the 7xa credit region (cannot open: plan check slot 4 KiB against the real 64 KiB): back to the unbooked seats
    from flliper.srt import formhp_pf2b_regions as G

    monkeypatch.setattr(BUR, "USER_REGION_CHECK_SLOT", 64 * 1024)
    monkeypatch.setattr(G, "CHECK_SLOT_BYTES", 4096)
    assert _rig_slots() == no_smoke


# --- REBOOK regression -----------------------------------------------------------------------------------------------------------------------
def test_rebook_still_releases_a_booked_but_not_opened_entry():
    class Led:
        def __init__(self, name, mib):
            self._lock = __import__("threading").Lock()
            self.entries = {name: types.SimpleNamespace(name=name, mib=float(mib), phase="load", source="")}

        def release(self, name):
            self.entries.pop(name, None)

        def book(self, name, mib, phase="serve", source=""):
            self.entries[name] = types.SimpleNamespace(name=name, mib=float(mib), phase=phase, source=source)

    led = Led("runtime: pf2b stage regions (formhp_pf2b_boot)", 2146.0)
    assert B.rebook_ledger(0, 0, "not opened", ledger=led) == (2146.0, 0.0)
    assert not led.entries


def test_boot_open_names_regions_that_opened_unbooked(monkeypatch, caplog):
    """The plan did not book (smoke not given) but the regions opened (credit fixed): an unbooked peak is named, not hidden."""
    _credit_can_open(monkeypatch)
    ms = types.SimpleNamespace(owners=(0, 1, 2))
    monkeypatch.setattr(B, "all_owner_geometry", lambda g: ms)
    sizes = (1 << 20,) * 3
    monkeypatch.setattr(B, "capacity_specs", lambda *a, **k: {"credit": types.SimpleNamespace(name="c", sizes=sizes, edges=((0, 1),))})
    monkeypatch.setattr(B, "open_regions", lambda *a, **k: (types.SimpleNamespace(regions={}, ms=None, capacity=None), ""))
    monkeypatch.setattr(B, "planned_bytes", lambda *a, **k: 4 << 20)
    monkeypatch.setattr(B, "publish_household", lambda *a, **k: {})
    monkeypatch.setattr(B, "rebook_ledger", lambda *a, **k: None)
    with caplog.at_level(logging.WARNING):
        bw = B.boot_open(types.SimpleNamespace(cpu_group=None, unique_name="tp"), None, types.SimpleNamespace(window_bytes=1), rank=0,
                         tp_world=3)
    assert bw is not None
    assert any("OPENED" in r.getMessage() and "did not book" in r.getMessage() and "device_smoke" in r.getMessage() for r in caplog.records)
    B.install(None)


# --- the default since 09.11.: PF2b episode-only ---------------------------------------------------------------------------------------------
def test_episode_only_default_books_nothing_even_with_smoke_and_valid_credit(monkeypatch, tmp_path):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS")
    assert B.episode_regions_on()
    _credit_can_open(monkeypatch)
    _smoke(monkeypatch, tmp_path)
    assert FP.pf2b_regions_mib(True) == 0 and FP.pf2b_regions_mib(False) == 0
    assert FP.PF2B_REGIONS_ITEM not in FP.host_post_pool_items_mib()           # no PF2b item in the host's post-pool (KV pool budget) items
    for off in ("0", "false", "off", "no"):
        monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", off)
        assert not B.episode_regions_on()


def test_episode_only_rig_plan_keeps_all_expert_seats_without_any_boot_region(monkeypatch, tmp_path):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS")
    _credit_can_open(monkeypatch)
    _smoke(monkeypatch, tmp_path)
    episode_only = _rig_slots()
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "0")                # 7w5's plan: no PF2b post at all
    assert episode_only == _rig_slots()                                         # 5090 109 / 3080 142 seats on the rig (here: the test golden's)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")
    assert _rig_slots()["host"] < episode_only["host"]                          # the emergency form pays them (smoke + valid credit)


def test_episode_only_no_pf2b_item_in_the_boot_ledger(monkeypatch):
    """The ledger of the host / a TP peer carries no PF2b entry, and boot_open leaves nothing booked (a stale entry of an older plan is released)."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS")
    from flliper.srt import formhp_vram_ledger as fvl

    class Led:
        def __init__(self, *entries):
            self._lock = __import__("threading").Lock()
            self.entries = {n: types.SimpleNamespace(name=n, mib=float(m), phase="load", source="") for n, m in entries}

        def release(self, name):
            self.entries.pop(name, None)

        def book(self, *a, **k):
            raise AssertionError("episode-only boot books nothing")

    led = Led(("runtime: pf2b stage regions (formhp_pf2b_boot)", 2146.0), ("runtime: something else", 5.0))
    monkeypatch.setattr(fvl, "current", lambda: led)
    assert B.boot_open(types.SimpleNamespace(cpu_group=None, unique_name="tp"), None, types.SimpleNamespace(), rank=0, tp_world=3) is None
    assert list(led.entries) == ["runtime: something else"]
    assert not [n for n in led.entries if "pf2b" in n]


def test_episode_only_boot_names_itself_and_raises_nothing(monkeypatch, caplog):
    # 7xc: desk/formhp-v100lease-1109 brings formhp_pf2b_epreg -- boot_open now installs the EpisodeConfig (nothing opened, nothing booked)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS")
    opened = []
    with caplog.at_level(logging.INFO, logger=B.__name__):
        r = B.boot_open(types.SimpleNamespace(cpu_group=None, unique_name="tp"), None, _base(), rank=1, tp_world=3,
                        opener=lambda *a, **k: opened.append(1), gather=lambda own: ["", "", ""])
    assert r is not None and B.get() is r and r.per_episode and not opened     # the per-episode config, nothing opened, no collective
    assert B.why_not() in ("", "-")                                              # armed: no reason to be off
    msgs = [x.getMessage() for x in caplog.records]
    assert any("per-episode" in m and "FORMHP-PF2B-REGIONS ON rank=1" in m for m in msgs)
    assert not any(x.levelno >= logging.WARNING for x in caplog.records)       # a named state, not a warning / error
    # PF2b itself stays ON: the switch the gate reads is untouched
    from flliper.srt import formhp_pf2b_gate as G

    assert G.switch_on()
    # the emergency switch restores the boot form (opener asked)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")
    B.boot_open(types.SimpleNamespace(cpu_group=None, unique_name="tp"), None, types.SimpleNamespace(), rank=1, tp_world=3,
                opener=lambda *a, **k: opened.append(1))
    B.install(None)
