# SPDX-License-Identifier: Apache-2.0
"""Z3 -- launcher dry run with the environment of ``gapA_la1.sh`` (the standard start of the 5-rank world): no device, no boot, no process is started.

The values below are the ones ``/tmp/gapA_la1.sh`` exports (FE / FORMB_EXTRA_DENV_ADD): ``FLLIPER_FOREIGN_RANKS`` with ``"mode":"scheduler"`` for the two V100,
``FLLIPER_FORMHP_EXTERNAL_PEERS=0``, ``DREI_V100_PEERS=`` (empty), ``FLLIPER_FORMHP_PEER_CARDS`` with ``vram=16144`` for both V100. Pinned:

  * the launcher's D argv is ONE argv for all five ranks: ``--tp-size 5``, ``--rank-gpu-id 0,1,2,1003,1004`` (virtual ordinals 1000 + tp_rank for the members), the MiB vector carries 16144 for ranks 3 / 4;
  * the server's spawn loop sees ranks 0-2 as ordinary scheduler ranks (``spec_for_rank`` None) and ranks 3 / 4 as ``scheduler`` members started with ``foreign_scheduler_main.py`` (the same
    ``run_scheduler_process`` as 0-2); nobody lies outside the world (``external_specs`` empty), so no external-peer start exists;
  * no start line of an own V100 peer process: no ``v100_rank.py`` / ``serve_rank`` / ``--shm-dir`` board-peer word in any child argv, EXTERNAL_PEERS and DREI_V100_PEERS stay empty/0,
    and the external form (``mode: peer``) is a named refusal that starts nothing.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_topology as ft  # noqa: E402
from flliper.srt import formhp_v100_home as home  # noqa: E402
from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GAPA = pathlib.Path("/tmp/gapA_la1.sh")        # read only (never written by this file)


def _gapa_readable() -> bool:
    try:
        return GAPA.is_file()
    except OSError:                                                          # the CPU test box (another user) cannot even stat /root
        return False


SCHED_PY = "/opt/flliper/v100/bin/python"
PEER_CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
              "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
              "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")
FOREIGN = json.dumps([{"tp_rank": 3, "bdf": "0000:14:00.0", "python": SCHED_PY, "mode": "scheduler"},
                      {"tp_rank": 4, "bdf": "0000:11:00.0", "python": SCHED_PY, "mode": "scheduler"}], separators=(",", ":"))
ENV = {"FLLIPER_FOREIGN_RANKS": FOREIGN, "FLLIPER_FORMHP_PEER_CARDS": PEER_CARDS, "FLLIPER_FORMHP_EXTERNAL_PEERS": "0", "DREI_V100_PEERS": ""}
HOST_MIB = [26160, 17288, 17480]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FOREIGN_RANKS", "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_EXTERNAL_PEERS", "DREI_V100_PEERS", ft.V100_AS_RANK_ENV, home.ENV, home.PYTHON_ENV, "FLLIPER_FOREIGN_LAUNCH"):
        monkeypatch.delenv(k, raising=False)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


def _val(argv, flag):
    return argv[argv.index(flag) + 1]


def _argv_d():
    from flliper.srt.pdflip import launcher as L

    return L.argv_d("py", "model", HOST_MIB, 1, 1, L.RING_FORM_SENTINEL_STORE_CFG, [], d_bs=2)


# ------------------------------------------------------------------------------------------------------ the script's values are the ones pinned here
@pytest.mark.skipif(not _gapa_readable(), reason="gapA_la1.sh is not on this machine")
def test_the_embedded_values_are_the_ones_gapA_la1_exports():
    txt = GAPA.read_text(encoding="utf-8")
    fe = re.search(r'^FE="([^"]*)"', txt, re.M).group(1)
    assert re.search(r"FLLIPER_FORMHP_PEER_CARDS=([^ ]+)", fe).group(1) == PEER_CARDS
    ex = re.search(r"FORMB_EXTRA_DENV_ADD='([^\n]*)'$", txt, re.M).group(1)
    assert "FLLIPER_FORMHP_EXTERNAL_PEERS=0" in ex and "DREI_V100_PEERS=" in ex
    got = re.search(r"FLLIPER_FOREIGN_RANKS=.{0,6}(\[\{.*?\}\])", ex).group(1)
    assert json.loads(got) == json.loads(FOREIGN)


# ------------------------------------------------------------------------------------------------------ the launcher: one argv, five ranks
def test_d_argv_has_five_ranks_with_the_two_members_behind_virtual_ordinals():
    a = _argv_d()
    assert _val(a, "--tp-size") == "5"
    assert _val(a, "--rank-gpu-id") == "0,1,2,1003,1004"
    assert _val(a, "--rank-gpu-memory-mib") == "26160,17288,17480,16144,16144"
    assert _val(a, "--barlink-transport") == "host"                                # LA8: the group transport of a world with members


def test_the_members_are_world_members_of_the_planner_too():
    env = dict(ENV)
    assert ft.world_member_count(env) == 2 and ft.member_ranks(5, env) == (3, 4)
    cards = ft.world_member_cards(3, env)
    assert [c.name for c in cards] == ["v100a", "v100b"] and [c.vram_mib for c in cards] == [16144, 16144]


# ------------------------------------------------------------------------------------------------------ the server's spawn loop: ranks 0-2 ordinary, 3 / 4 members of the same scheduler
def _child_for(rank: int, monkeypatch):
    """What ``engine._launch_foreign`` builds for a member (the same calls, in the same order), without Popen."""
    spec = fr.spec_for_rank(rank)
    assert spec is not None
    assert fr.resolve_mode(spec, 5) == "scheduler"
    if spec.entry == fr.default_peer_entry():
        import dataclasses

        spec = dataclasses.replace(spec, entry=fr.scheduler_main_path())
    spec = fr.with_member_env(spec)
    return spec, fr.child_argv(spec, 9, "/tmp/payload.pkl"), fr.child_env(spec, parent=dict(os.environ))


def test_ranks_0_to_2_are_ordinary_and_3_4_are_scheduler_members(monkeypatch):
    assert [fr.spec_for_rank(r) is None for r in range(5)] == [True, True, True, False, False]
    assert fr.external_specs(5) == {}                                              # nobody outside the 5-rank world: the external-peer start loop has nothing to start
    for r in (3, 4):
        spec, argv, env = _child_for(r, monkeypatch)
        assert spec.mode == "scheduler" and spec.python == SCHED_PY
        assert os.path.basename(spec.entry) == fr.SCHEDULER_MAIN                  # the real run_scheduler_process of rank 0-2, in the card's interpreter
        assert argv[argv.index("-I") + 1] == fr.scheduler_main_path() and argv[argv.index("--tp-rank") + 1] == str(r)


def test_no_child_argv_or_env_names_an_own_v100_peer_process(monkeypatch):
    for r in (3, 4):
        spec, argv, env = _child_for(r, monkeypatch)
        joined = " ".join(argv)
        for word in ("v100_rank.py", "serve_rank", "formhp_v100_peer", "--shm-dir", "formhp_scheduler_rank"):
            assert word not in joined, (word, joined)
        assert env.get("FLLIPER_FORMHP_EXTERNAL_PEERS") == "0"                    # follows the server's value into the member
        assert "DREI_V100_PEERS" not in env or env["DREI_V100_PEERS"] == ""


def test_apply_keeps_external_peers_at_zero_and_the_board_starter_empty(monkeypatch):
    e = {k: v for k, v in ENV.items()}
    assert fr.apply_v100_as_rank(e) == 0                                           # explicit mode: nothing to promote, nothing to rewrite
    assert e["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "0" and e["DREI_V100_PEERS"] == ""


def test_the_external_peer_form_is_a_named_refusal_that_starts_nothing(monkeypatch):
    peer = json.dumps([{"tp_rank": 3, "bdf": "0000:14:00.0", "mode": "peer"}, {"tp_rank": 4, "bdf": "0000:11:00.0", "mode": "peer"}])
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", peer)
    spec = fr.spec_for_rank(3)
    assert fr.resolve_mode(spec, 5) == "peer"
    with pytest.raises(fr.ForeignRankError, match="retired"):
        fr.refuse_external_peer(spec, 3)
