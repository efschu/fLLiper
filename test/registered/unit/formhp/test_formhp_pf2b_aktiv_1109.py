"""formhp-pf2b-aktiv-1109: what turns the PF2b runner from ``active=0`` into an episode that really runs (230v7xb4:
``FORMHP-PF2B-RUNNER ON switch=1 active=0 ... reasons=['device_smoke not given']``, and ``FORMHP-PF2B-SWAPBUILD registered (ingredient(s) ['control']
missing: every episode with a 3080 segment refuses by name)``).

Pinned:
  * the gate's ONLY open reason in a tree like 230v7xb4's is the device smoke: with a smoke log ending ``PF2B-STAGESMOKE DONE rc=0`` named by
    ``FLLIPER_FORMHP_PF2B_DEVICE_SMOKE`` the selftest gives active=1 (the gate half of the activation);
  * ``formhp_construct.host_part_attr``: ``control`` / ``driver`` are fields of ``parts.host`` (HostParts), not of the RankParts the process entry
    holds -- the PF2b wiring in construct_for_model_runner reads them through it (AST: no ``getattr(parts, "control"|"driver", ...)`` is left in the
    PF2b blocks), so ``register_from_construct`` no longer names ``control`` missing;
  * the swap builder with the registered ingredients builds a swap for a 3080 segment instead of refusing ``ingredient 'control'`` (the refusal
    that the 7xb4 wiring caused).
"""

from __future__ import annotations

import ast
import os
import types

import pytest

from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_pf2b_gate as G
from flliper.srt import formhp_pf2b_swapbuild as SB
from flliper.srt import formhp_pf2b_xfer as X
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = os.path.dirname(G.__file__)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.SMOKE_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_RUNNER", raising=False)
    G.reset_for_tests()
    SB.reset_for_tests()
    yield
    G.reset_for_tests()
    SB.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------- the gate
def test_without_the_smoke_the_only_open_reason_is_device_smoke():
    G.ensure_selftest(sync=True)
    st = G.state()
    assert not st.active
    assert st.reasons == ["device_smoke not given"], st.reasons          # nothing else is missing in this tree: the seams, sites, effect lines hold


def test_with_a_smoke_log_ending_rc0_the_gate_is_active(tmp_path, monkeypatch):
    log = tmp_path / "pf2b-stagesmoke-ok.log"
    log.write_text("PF2B-STAGESMOKE BEGIN\nPF2B-STAGESMOKE DONE rc=0\n")
    monkeypatch.setenv(G.SMOKE_ENV, str(log))
    G.ensure_selftest(sync=True)
    st = G.state()
    assert st.active, st.reasons
    assert st.checks["device_smoke"] is True


def test_a_smoke_log_that_failed_keeps_the_gate_inactive_by_name(tmp_path, monkeypatch):
    log = tmp_path / "bad.log"
    log.write_text("PF2B-STAGESMOKE DONE rc=3\n")
    monkeypatch.setenv(G.SMOKE_ENV, str(log))
    G.ensure_selftest(sync=True)
    assert not G.state().active
    assert G.state().reasons == ["device_smoke not passed"]


# ---------------------------------------------------------------------------------------------------------------- host_part_attr
def test_host_part_attr_reads_the_host_parts_not_the_rank_parts():
    ctl, drv = object(), object()
    parts = types.SimpleNamespace(host=types.SimpleNamespace(control=ctl, driver=drv))   # RankParts has no control / driver of its own
    assert FC.host_part_attr(parts, "control") is ctl
    assert FC.host_part_attr(parts, "driver") is drv
    assert getattr(parts, "control", None) is None                                        # what the old wiring read


def test_host_part_attr_real_dataclasses_have_the_fields_on_host():
    fields_rank = {f for f in FC.RankParts.__dataclass_fields__}
    fields_host = {f for f in FC.HostParts.__dataclass_fields__}
    assert "control" not in fields_rank and "driver" not in fields_rank
    assert {"control", "driver"} <= fields_host


def test_host_part_attr_falls_back_to_the_parts_itself_and_to_none():
    flat = types.SimpleNamespace(control="c", driver="d")
    assert FC.host_part_attr(flat, "control") == "c"
    nohost = types.SimpleNamespace(host=None, driver="d2")
    assert FC.host_part_attr(nohost, "driver") == "d2"
    assert FC.host_part_attr(types.SimpleNamespace(host=types.SimpleNamespace(control=None)), "control") is None


def _pf2b_wiring_calls():
    tree = ast.parse(open(os.path.join(SRT, "formhp_construct.py")).read())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = getattr(f, "attr", getattr(f, "id", ""))
            if name in ("register_host", "register_from_construct"):
                out.append(n)
    return out


def test_the_pf2b_wiring_in_construct_reads_control_and_driver_through_the_helper():
    calls = _pf2b_wiring_calls()
    assert {getattr(c.func, "attr", "") for c in calls} >= {"register_host", "register_from_construct"}
    for c in calls:
        for kw in c.keywords:
            if kw.arg in ("control", "driver", "cascade"):
                v = kw.value
                assert isinstance(v, ast.Call) and getattr(v.func, "id", "") == "host_part_attr", (
                    f"{getattr(c.func, 'attr', '')}({kw.arg}=...) must read the host parts through host_part_attr, not getattr(parts, ...)")


def test_register_from_construct_names_no_missing_control_when_the_helper_feeds_it():
    ctl = object()
    parts = types.SimpleNamespace(host=types.SimpleNamespace(control=ctl, driver=None))
    why = SB.register_from_construct(lanes=object(), control=FC.host_part_attr(parts, "control"), live_map=object(), driver=None, model=object(),
                                     moe_blocks=[], tp_world=3, host_blocks={0: object()})
    assert why == "", why
    assert SB._ING["control"] is ctl
    old = types.SimpleNamespace(host=types.SimpleNamespace(control=ctl))
    SB.reset_for_tests()
    why_old = SB.register_from_construct(lanes=object(), control=getattr(old, "control", None), live_map=object(), driver=None, model=object(),
                                         moe_blocks=[], tp_world=3, host_blocks={0: object()})
    assert "control" in why_old                                                           # the 7xb4 line, reproduced by the old read


def test_build_with_control_registered_does_not_refuse_by_the_ingredient_name():
    """Without ``control`` a 3080 segment refuses ``ingredient 'control' not registered`` (XferRefused) before anything else is looked at."""
    SB.reset_for_tests()
    SB.register_ingredients(lanes=object(), control=None, live_map=object(), model=object(), host_blocks={0: object()}, tp_world=3)
    plan = types.SimpleNamespace(stages=[types.SimpleNamespace(card="3080a", l0=4, l1=8)])
    with pytest.raises(X.XferRefused, match="control"):
        SB.build(plan, None, None)
    SB.register_ingredients(control=object())
    with pytest.raises(Exception) as ei:
        SB.build(plan, None, None)
    assert "control" not in str(ei.value)                                                 # it now gets further (the toy ingredients are not real)


# ---------------------------------------------------------------------------------------------------------------- S4d peer room wiring
class _Drv:
    def __init__(self):
        self.attached = None
        self.link_row_bytes = 0

    def peer_room_attach(self, control, live_map, rows_api=None):
        self.attached = (control, live_map)

    def _peer_room_start(self, card, kept, mib):
        return None

    def _peer_room_exec_return(self, card, why):
        return True


def _rank_parts(drv, ctl):
    return types.SimpleNamespace(host=types.SimpleNamespace(driver=drv, control=ctl, runtime=types.SimpleNamespace(tier_map="TM")),
                                 exchange=types.SimpleNamespace(geometry=types.SimpleNamespace(hidden_size=8)))


def test_the_s4d_peer_room_mechanism_is_wired_from_the_host_parts(caplog, monkeypatch):
    import logging

    from flliper.srt import formhp_peer_rows as PR
    from flliper.srt import formhp_vram_haus as VH

    monkeypatch.setattr(VH.BOSS, "peer_room_starter", None, raising=False)
    monkeypatch.setattr(VH.BOSS, "peer_room_executor", None, raising=False)
    seen = []
    monkeypatch.setattr(PR, "register_host_driver", lambda d: seen.append(d))
    drv, ctl = _Drv(), object()
    with caplog.at_level(logging.INFO):
        assert FC._wire_peer_room(_rank_parts(drv, ctl)) is True
    assert "FORMHP-PEER-ROOM mechanism wired" in caplog.text           # the line 230v7xb4 never wrote
    assert drv.attached == (ctl, "TM") and drv.link_row_bytes == 32 and seen == [drv]
    assert VH.BOSS.peer_room_starter == drv._peer_room_start and VH.BOSS.peer_room_executor == drv._peer_room_exec_return


def test_the_s4d_peer_room_without_a_driver_is_not_wired_and_says_nothing_false(caplog):
    import logging

    with caplog.at_level(logging.INFO):
        assert FC._wire_peer_room(_rank_parts(None, object())) is False
    assert "mechanism wired" not in caplog.text


def test_no_getattr_parts_control_or_driver_is_left_in_construct():
    tree = ast.parse(open(os.path.join(SRT, "formhp_construct.py")).read())
    bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "getattr" and len(n.args) >= 2
           and isinstance(n.args[0], ast.Name) and n.args[0].id == "parts" and isinstance(n.args[1], ast.Constant) and n.args[1].value in ("control", "driver")]
    # host_part_attr itself reads getattr(parts, name) with a variable name, not a constant -- so a constant read is always the old defect
    assert bad == [], f"getattr(parts, 'control'|'driver') on RankParts at line(s) {bad}"
