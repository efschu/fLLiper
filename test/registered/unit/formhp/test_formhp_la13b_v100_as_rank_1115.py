# SPDX-License-Identifier: Apache-2.0
"""LA13B: boot 7ed743a318_1115_094359 started the V100 as ``[v100rank`` / ``formhp_v100_peer.serve_rank`` (D log Z.40-57): their
FLLIPER_FOREIGN_RANKS specs carried no ``mode`` and ``foreign_rank.resolve_mode`` made every rank outside the 3-rank world an external board peer. Now a spec without an explicit mode is a world MEMBER
(the real run_scheduler_process in the card's interpreter, the clone venv) -- the launcher's world size / --rank-gpu-id / vectors see the 5-rank world, EXTERNAL_PEERS follows. CPU only, never -n."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_topology as ft  # noqa: E402
from flliper.srt import formhp_v100_home as home  # noqa: E402
from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HOME_PYTHON = "/opt/flliper/v100/bin/python"
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")


def _specs(mode=None, python=None):
    out = []
    for r, b in ((3, "0000:14:00.0"), (4, "0000:11:00.0")):
        d = {"tp_rank": r, "bdf": b, **({"python": python} if python else {})}
        if mode is not None:
            d["mode"] = mode
        out.append(d)
    return out


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FOREIGN_RANKS", "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_EXTERNAL_PEERS", "DREI_V100_PEERS", ft.V100_AS_RANK_ENV, home.PYTHON_ENV, home.ENV):
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------------------------------------------- the view of the specs
def test_a_spec_without_a_mode_is_a_member_on_the_scheduler_clone():
    raw = _specs()
    got = ft.promote_specs(raw, {})
    assert [x["mode"] for x in got] == ["scheduler", "scheduler"] and all(x["python"] == HOME_PYTHON for x in got)
    assert all("mode" not in x and "python" not in x for x in raw)                         # the input is untouched


def test_explicit_peer_and_a_custom_interpreter_stay_as_they_are():
    assert ft.promote_specs(_specs("peer"), {})[0]["mode"] == "peer" and "python" not in ft.promote_specs(_specs("peer"), {})[0]
    got = ft.promote_specs(_specs("auto", python="/opt/own/bin/python"), {})
    assert got[0]["mode"] == "scheduler" and got[0]["python"] == "/opt/own/bin/python"
    assert ft.promote_specs(_specs("scheduler", python="/x/bin/python"), {})[0]["python"] == "/x/bin/python"


def test_the_interpreter_can_be_named_and_the_switch_turns_it_all_off():
    assert ft.promote_specs(_specs(), {home.PYTHON_ENV: "/c/bin/python"})[0]["python"] == "/c/bin/python"
    assert ft.promote_specs(_specs(), {home.ENV: "/env"})[0]["python"] == "/env/bin/python"
    raw = _specs()
    assert ft.promote_specs(raw, {ft.V100_AS_RANK_ENV: "0"}) is raw


def test_the_planners_world_sees_the_members(monkeypatch):
    env = {"FLLIPER_FOREIGN_RANKS": json.dumps(_specs()), "FLLIPER_FORMHP_PEER_CARDS": CARDS}
    assert ft.world_member_count(env) == 2
    cards = ft.world_member_cards(3, env)
    assert [c.name for c in cards] == ["v100a", "v100b"] and [c.vram_mib for c in cards] == [16144, 16144]
    assert ft.member_ranks(5, env) == (3, 4)
    off = {**env, ft.V100_AS_RANK_ENV: "0"}
    assert ft.world_member_count(off) == 0 and ft.world_member_cards(3, off) == ()          # the old external-peer form


def test_parse_specs_hands_the_launch_a_scheduler_spec(monkeypatch):
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", json.dumps(_specs()))
    s = fr.parse_specs(os.environ["FLLIPER_FOREIGN_RANKS"])
    assert s[3].mode == "scheduler" and s[3].python == HOME_PYTHON and fr.resolve_mode(s[3], 5) == "scheduler"
    assert fr.resolve_mode(s[3], 3) == "scheduler"                                          # also in a 3-rank world: no external board peer any more
    monkeypatch.setenv(ft.V100_AS_RANK_ENV, "0")
    s2 = fr.parse_specs(os.environ["FLLIPER_FOREIGN_RANKS"])
    assert s2[3].mode == "auto" and fr.resolve_mode(s2[3], 3) == "peer" and s2[3].python == HOME_PYTHON


# ---------------------------------------------------------------------------------------------------------------- the environment follows
def test_apply_empties_the_external_peers_and_the_board_starter():
    e = {"FLLIPER_FOREIGN_RANKS": json.dumps(_specs()), "FLLIPER_FORMHP_EXTERNAL_PEERS": "2", "DREI_V100_PEERS": "3@0000:14:00.0,4@0000:11:00.0"}
    assert fr.apply_v100_as_rank(e) == 2
    assert e["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "0" and e["DREI_V100_PEERS"] == ""
    assert fr.apply_v100_as_rank(e) == 2 and e["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "0"       # idempotent


def test_apply_leaves_a_real_external_peer_and_the_explicit_forms_alone():
    e = {"FLLIPER_FOREIGN_RANKS": json.dumps(_specs()), "FLLIPER_FORMHP_EXTERNAL_PEERS": "3"}
    fr.apply_v100_as_rank(e)
    assert e["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "1"                                         # one process outside the world that is no member stays counted
    for mode in ("scheduler", "peer"):
        e2 = {"FLLIPER_FOREIGN_RANKS": json.dumps(_specs(mode)), "FLLIPER_FORMHP_EXTERNAL_PEERS": "2", "DREI_V100_PEERS": "x"}
        assert fr.apply_v100_as_rank(e2) == 0 and e2["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "2" and e2["DREI_V100_PEERS"] == "x"
    e3 = {"FLLIPER_FORMHP_EXTERNAL_PEERS": "2"}
    assert fr.apply_v100_as_rank(e3) == 0 and e3 == {"FLLIPER_FORMHP_EXTERNAL_PEERS": "2"}   # no FOREIGN_RANKS: nothing happens
    e4 = {"FLLIPER_FOREIGN_RANKS": json.dumps(_specs()), "FLLIPER_FORMHP_EXTERNAL_PEERS": "2", ft.V100_AS_RANK_ENV: "0"}
    assert fr.apply_v100_as_rank(e4) == 0 and e4["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "2"


def test_a_malformed_variable_is_the_readers_business_not_the_applys():
    assert fr.apply_v100_as_rank({"FLLIPER_FOREIGN_RANKS": "{not json"}) == 0


def test_the_launcher_and_the_server_both_call_apply_before_they_read_the_specs():
    import pathlib

    root = pathlib.Path(fr.__file__).parent.parent
    eng = (root / "entrypoints" / "engine.py").read_text()
    lau = (root / "pdflip" / "launcher.py").read_text()
    assert eng.index("foreign_rank.apply_v100_as_rank()") < eng.index("_foreign_cards = foreign_rank_cards.bound_specs_from_env()")
    assert lau.index("_fr_m.apply_v100_as_rank()") < lau.index("_n_members = _ft_m.world_member_count()")
