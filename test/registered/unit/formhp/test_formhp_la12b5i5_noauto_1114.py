# SPDX-License-Identifier: Apache-2.0
"""LA12B5i5:

the AUTOMATIC reserve is gone for EVERY card (host 5090 and the 3080s too, not only the V100 members): no learned remainder, no OOM step (stored value and the protocol seeds ignored),
no raise at an OOM or a NEAR-OOM death, nothing written to the store; at an OOM only "OOM-RESERVE card=N NOT raised: ... find it, book it" with the allocation. The user's own reserve stays.
Switch ``FLLIPER_FORMHP_VRAMLEDGER_AUTO=1`` = the old machinery (bisect form only). CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOTALS = (32607, 20480, 20480)
KEY = "K"
MIB = 1 << 20
SRT = pathlib.Path(vl.__file__).parent


def _bk(card, role, step=0):
    return vl.CardBooking(card=card, role=role, total_mib=TOTALS[card], user_reserve_mib=0, oom_step_mib=step, oom_note="", remainder_mib=0, remainder_note="")


def _led(tmp_path, card=0, role="host", step=0):
    path = str(tmp_path / "store.json")
    led = vl.CardLedger(card=card, role=role, rank=card, nvml_total_mib=TOTALS[card], booking=_bk(card, role, step), key=KEY, boot="b1", mem=object(), path=path,
                        async_io=False, async_eval=False, totals_mib=TOTALS)
    return led, path


def _store(path, card, **ent):
    with open(path, "w") as fh:
        json.dump({KEY: {"t": 1.0, "cards": {str(card): ent}}}, fh)


# ---------------------------------------------------------------------------------------------------------------- the plan books no automatic reserve on ANY card
@pytest.mark.parametrize("card,role", [(0, "host"), (1, "peer"), (2, "peer")])
def test_no_card_gets_a_step_or_a_remainder_from_the_store_or_the_seed(card, role):
    ent = {"oom_step_mib": 640, "boots": [{"boot": "x", "arm": "", "oom": False, "serve_s": 4000.0, "busy_s": 2000.0, "worst": {"serve": 900.0, "capture": 900.0}, "booked_remainder_mib": 0}]}
    assert vl.oom_step_for_plan(ent, "b", card=card, totals_mib=TOTALS) == (0, vl.NO_AUTO_NOTE)
    assert vl.remainder_for_plan(ent, role, card, TOTALS, "b") == (0, vl.NO_AUTO_NOTE)
    assert vl.oom_step_for_plan({}, "b", card=card, totals_mib=TOTALS) == (0, vl.NO_AUTO_NOTE)       # the protocol seed (640 / 0 / 256) is ignored
    assert vl.remainder_for_plan({}, role, card, TOTALS, "b") == (0, vl.NO_AUTO_NOTE)                 # the remainder seed (0 / 320 / 320) is ignored


def test_plan_floor_is_the_users_reserve_plus_near_oom_only(tmp_path):
    kw = dict(key="k/" + "-".join(map(str, TOTALS)) + "MiB/8seats", totals_mib=TOTALS, roles=("host", "peer", "peer"), path=str(tmp_path / "none.json"), names=("a", "b", "c"))
    led = vl.plan_ledger(user_reserve_mib=(0, 0, 0), **kw)
    assert [c.floor_mib for c in led.cards] == [400, 400, 400] and [c.remainder_mib for c in led.cards] == [0, 0, 0]
    led2 = vl.plan_ledger(user_reserve_mib=(0, 1000, 0), **kw)      # the user's reserve stays, additive to the near-OOM line, nothing on top
    assert [c.floor_mib for c in led2.cards] == [400, 1400, 400]
    assert led2.cards[1].user_reserve_mib == 1000


def test_switch_on_restores_the_old_seed_machinery(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "1")
    assert vl.auto_on() is True and vl.no_auto_card(0) is False
    assert vl.oom_step_for_plan({}, "b", card=0, totals_mib=TOTALS)[0] == 640
    assert vl.oom_step_for_plan({}, "b", card=2, totals_mib=TOTALS)[0] == 256


def test_default_is_off():
    assert vl.auto_on() is False and vl.no_auto_card(0) and vl.no_auto_card(1) and vl.no_auto_card(2)


# ---------------------------------------------------------------------------------------------------------------- an OOM names the unbooked allocation, raises nothing
@pytest.mark.parametrize("card,role", [(0, "host"), (1, "peer")])
def test_on_oom_raises_nothing_writes_nothing_and_names_the_allocation(tmp_path, card, role):
    led, path = _led(tmp_path, card, role)
    line = led.on_oom(None, 186 * MIB, 20000 * MIB, 47 * MIB)
    assert "NOT raised" in line and "find it, book it" in line and f"OOM-RESERVE card={card}" in line and "tried 186 MiB" in line and "47 MiB free" in line
    assert led.oom is True and not os.path.exists(path)                     # nothing written to the store
    assert led._step is None
    led.on_oom(None, 100 * MIB, 0, 10 * MIB)                                # a second one is named too, never raised
    assert not os.path.exists(path)


def test_on_oom_with_the_switch_on_raises_as_before(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "1")
    led, path = _led(tmp_path)
    led.on_oom(None, 186 * MIB, 20000 * MIB, 47 * MIB)
    assert vl.card_entry(KEY, 0, path).get("oom_step_mib", 0) > 0


def test_near_oom_death_is_named_not_raised(tmp_path, monkeypatch):
    led, path = _led(tmp_path, 1, "peer")
    monkeypatch.setitem(vl._CARD, "ledger", led)
    line = vl.near_oom_death(1, 161.0, "peer card 1 died")
    assert "NOT raised" in line and "find it, book it" in line and not os.path.exists(path)


def test_first_serve_and_seed_store_write_nothing(tmp_path):
    led, path = _led(tmp_path, 0, "host", step=0)
    _store(path, 0, oom_step_mib=640)
    before = open(path).read()
    led._first_serve()
    assert led.seed_store() is None
    assert open(path).read() == before


# ---------------------------------------------------------------------------------------------------------------- the list of known unbooked host / 3080 allocations
def test_the_known_unbooked_list_names_file_and_status():
    assert len(vl.KNOWN_UNBOOKED_HOST_3080) >= 8
    for card, what, where, status in vl.KNOWN_UNBOOKED_HOST_3080:
        assert card and what and where and status.split(":")[0].split(" ")[0] in ("OPEN", "BOOKED", "CHECK")
        assert ".py" in where


# ---------------------------------------------------------------------------------------------------------------- mutants
def _mutant(old, new):
    path = SRT / "formhp_vram_ledger.py"
    src = path.read_text()
    assert src.count(old) == 1, old
    name = f"_mutant_la12b5i5_{abs(hash(old))}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def test_mutant_auto_default_on_is_caught():
    m = _mutant('_env("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "0")', '_env("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "1")')
    with pytest.raises(AssertionError):
        assert m.auto_on() is False


def test_mutant_host_only_exempt_from_no_auto_is_caught():
    m = _mutant("    return (not auto_on()) or member_card_no_auto(card)", "    return (not auto_on() and card != 0) or member_card_no_auto(card)")
    with pytest.raises(AssertionError):
        assert m.oom_step_for_plan({}, "b", card=0, totals_mib=TOTALS) == (0, m.NO_AUTO_NOTE)


def test_mutant_on_oom_raising_again_is_caught(tmp_path):
    m = _mutant("        if no_auto_card(self.card):   # LA12l / LA12B5i5: an OOM is a BOOKING finding", "        if False and no_auto_card(self.card):   # LA12l / LA12B5i5: an OOM is a BOOKING finding")
    path = str(tmp_path / "store.json")
    led = m.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTALS[0], booking=_bk(0, "host"), key=KEY, boot="b1", mem=object(), path=path, async_io=False, async_eval=False,
                       totals_mib=TOTALS)
    with pytest.raises(AssertionError):
        led.on_oom(None, 186 * MIB, 0, 47 * MIB)
        assert not os.path.exists(path)


def test_mutant_near_oom_death_raising_again_is_caught(tmp_path, monkeypatch):
    m = _mutant("    if no_auto_card(int(card)) or not _near_death_switch():\n        if no_auto_card(int(card)):", "    if not _near_death_switch():\n        if False:")
    path = str(tmp_path / "store.json")
    led = m.CardLedger(card=1, role="peer", rank=1, nvml_total_mib=TOTALS[1], booking=_bk(1, "peer"), key=KEY, boot="b1", mem=object(), path=path, async_io=False, async_eval=False,
                       totals_mib=TOTALS)
    monkeypatch.setitem(m._CARD, "ledger", led)
    with pytest.raises(AssertionError):
        m.near_oom_death(1, 161.0, "x")
        assert not os.path.exists(path)


def test_mutant_seed_store_active_is_caught(tmp_path):
    m = _mutant("or self.card not in SEED_OOM_STEP_MIB or no_auto_card(self.card):", "or self.card not in SEED_OOM_STEP_MIB:")
    path = str(tmp_path / "store.json")
    led = m.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTALS[0], booking=_bk(0, "host"), key=KEY, boot="b1", mem=object(), path=path, async_io=False, async_eval=False,
                       totals_mib=TOTALS)
    with pytest.raises(AssertionError):
        assert led.seed_store() is None
