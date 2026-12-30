# SPDX-License-Identifier: Apache-2.0
"""LA13A.

Boot LA12B5i4 (D log): ``FORMHP-PF2B-STAGES STAGE-CARDS no stage on v100a(no reply),v100b(no reply)`` and ``QSA CAPABLE v100=none not_capable=[v100a=no reply,v100b=no reply]``:
the V100 WORLD MEMBERS (ranks 3 / 4 of the TP world) were installed with the 3080's stage service (card ``rank3``, no card profile -> the sglang builder on a Volta card, no compute infos, no
boot capture, no reply) and the host reads V100 replies only from the external join (``formhp_v100_host.pf2b_peer_replies``: members never join). Now a member runs ``_member_seat`` (the
steps of ``install_seat``), publishes its reply as ``formhp-pf2b-member-r<rank>.json`` and the host's ``pf2b_peer_replies`` reads it. The peer graph clock carries the per-rank OWNER COUNTER
(rows served, expert lookups). CPU only, plain pytest, never -n; the device parts (boot capture, the episode) have never run."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_card_profile as CP  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as QSA  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SRT = pathlib.Path(SS.__file__).parent


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", json.dumps([{"tp_rank": 3, "mode": "scheduler"}, {"tp_rank": 4, "mode": "scheduler"}]))
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_BOOT_TAG", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "v100a,v100b,5090")      # Z3 / LA14d: a V100 member is a stage seat only when PF2b NAMES its card (test_formhp_z3_member_pf2b_named_1115: unset = an ordinary rank)
    monkeypatch.setattr(VH, "_PF2B_JOINED", [])
    return tmp_path


def _svc(rank=3, card="rank3", end2=True, info=None):
    info = info if info is not None else {"card": card, "rank": rank, "state": "listening", "qsa": 1, "stage_compute": 1, "stage_bytes": {"graph_need_mib": 160.0}}
    return NS(rank=rank, card=card, rt=NS(device="cpu"), _end2_ready=lambda: end2, reply_info=lambda: dict(info), profile=None, quiet=None, build_fn=None)


# ---------------------------------------------------------------------------------------------------------------- the member answers, the host reads it
def test_member_reply_carries_the_keys_the_planner_reads(monkeypatch):
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_end2 as E2

    monkeypatch.setattr(C1, "owner_capability", lambda svc, device=None: 1)
    rep = SS.member_reply(_svc())
    assert rep["rank"] == 3 and rep["pf2b_stage"] == 1 and rep["pf2b_lease"] == 1 and rep["pf2b_lease_ver"] == 2 and rep["pf2b_owner"] == 1
    assert rep["pf2b_end2"] == 1 and rep["pf2b_end2_ver"] == E2.VERSION and rep["pf2b_stage_info"]["qsa"] == 1


def test_member_reply_end2_not_ready_and_error_are_named():
    r = SS.member_reply(_svc(end2=False))
    assert r["pf2b_end2"] == 0 and r["pf2b_end2_why"]
    e = SS.member_reply(_svc(), error="RuntimeError: boom")
    assert e["pf2b_stage"] == 0 and e["pf2b_owner"] == 0 and e["pf2b_stage_info"]["state"] == "error" and "boom" in e["pf2b_stage_info"]["error"]


def test_round_trip_write_by_the_member_read_by_the_host_and_the_planner_sees_the_card(monkeypatch, _env):
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    monkeypatch.setattr(C1, "owner_capability", lambda svc, device=None: 1)
    for rank, card in ((3, "v100a"), (4, "v100b")):
        assert SS.write_member_reply(_svc(rank, card)) == str(_env / f"formhp-pf2b-member-r{rank}.json")
    reps = VH.pf2b_peer_replies()
    assert sorted(r["rank"] for r in reps) == [3, 4]
    cards, why = QSA.capable_cards(reps)
    assert cards == frozenset({"v100a", "v100b"}) and not why        # before: 'no reply' for both
    assert QSA.capable_cards(None)[1] == {"v100a": "no reply", "v100b": "no reply"}


def test_no_member_file_means_no_reply_and_none(monkeypatch):
    assert VH.pf2b_member_replies() == [] and VH.pf2b_peer_replies() is None


def test_a_reply_file_of_another_boot_is_no_reply(monkeypatch, _env):
    (_env / "formhp-pf2b-member-r3.json").write_text(json.dumps({"rank": 3, "boot": "old", "pf2b_stage": 1}))
    monkeypatch.setenv("FLLIPER_BOOT_TAG", "new")
    assert VH.pf2b_member_replies() == []
    monkeypatch.setenv("FLLIPER_BOOT_TAG", "old")
    assert [r["rank"] for r in VH.pf2b_member_replies()] == [3]


def test_only_member_ranks_are_read(monkeypatch, _env):
    (_env / "formhp-pf2b-member-r1.json").write_text(json.dumps({"rank": 1, "pf2b_stage": 1}))      # a 3080 rank is no member: its file (if any) is not read
    assert VH.pf2b_member_replies() == []


def test_a_wrong_rank_inside_the_file_is_ignored(_env):
    (_env / "formhp-pf2b-member-r3.json").write_text(json.dumps({"rank": 4, "pf2b_stage": 1}))
    assert VH.pf2b_member_replies() == []


def test_stale_member_reply_is_cleaned_with_the_dead_boots_files(_env):
    from flliper.srt.entrypoints import foreign_rank_gate as G

    f = _env / "formhp-pf2b-member-r3.json"
    f.write_text("{}")
    G.clean_stale_shm([3, 4], shm_dir=str(_env))
    assert not f.exists()


# ---------------------------------------------------------------------------------------------------------------- the member is a stage seat of its card
def _prof(kernel_lib="1cat", graph=False):
    return NS(kernel_lib=kernel_lib, graph_required=graph, stage_builder=lambda: "sm70-builder")


def test_member_profile_only_for_a_foreign_rank_with_the_1cat_library(monkeypatch):
    # the module object the function imports NOW (an earlier test of a full run may have replaced the package attribute: patch what the code under test sees)
    from flliper.srt import formhp_card_profile as CPN

    monkeypatch.setattr(CPN, "current", lambda device=None: CPN.SM70)
    assert SS._member_profile(3, "cpu") is CPN.SM70 and SS._member_profile(1, "cpu") is None         # a 3080 rank: unchanged
    monkeypatch.setattr(CPN, "current", lambda device=None: CPN.SM86)
    assert SS._member_profile(3, "cpu") is None


def test_member_seat_sets_card_profile_builder_and_publishes(monkeypatch):
    calls = []
    monkeypatch.setattr(SS, "_member_profile", lambda rank, dev: _prof())
    monkeypatch.setattr(SS, "_read_compute_infos", lambda svc: calls.append("infos"))
    monkeypatch.setattr(SS, "_member_boot_spec", lambda rt, rank: {"layers": (20, 30)})
    monkeypatch.setattr(SS, "_member_expert_tier", lambda: calls.append("tier"))
    monkeypatch.setattr(SS, "write_member_reply", lambda svc, error="": calls.append(("write", error)))
    svc = _svc()
    SS._member_seat(svc, svc.rt)
    assert svc.card == "v100a" and svc.build_fn == "sm70-builder" and svc.profile.kernel_lib == "1cat"
    assert calls == ["infos", "tier", ("write", "")]


def test_member_seat_runs_the_boot_capture_on_a_graph_card(monkeypatch):
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    seen = []
    monkeypatch.setattr(SS, "_member_profile", lambda rank, dev: _prof(graph=True))
    monkeypatch.setattr(SS, "_read_compute_infos", lambda svc: seen.append("infos"))
    monkeypatch.setattr(SS, "_member_boot_spec", lambda rt, rank: {"layers": (20, 30)})
    monkeypatch.setattr(SS, "_member_expert_tier", lambda: None)
    monkeypatch.setattr(SS, "write_member_reply", lambda svc, error="": seen.append("write"))
    monkeypatch.setattr(C1, "boot_capture", lambda svc: seen.append("capture"))
    SS._member_seat(_svc(), None)
    assert seen == ["infos", "capture", "infos", "write"]            # the words are read again after the capture (the pool numbers)


def test_member_seat_failure_is_named_and_the_reply_says_error(monkeypatch):
    calls = []
    monkeypatch.setattr(SS, "_member_profile", lambda rank, dev: _prof())

    def boom(svc):
        raise RuntimeError("no compute part")

    monkeypatch.setattr(SS, "_read_compute_infos", boom)
    monkeypatch.setattr(SS, "write_member_reply", lambda svc, error="": calls.append(error))
    SS._member_seat(_svc(), None)                                      # never raises
    assert calls and "no compute part" in calls[0]


def test_a_3080_rank_is_untouched(monkeypatch):
    monkeypatch.setattr(SS, "_member_profile", lambda rank, dev: None)
    called = []
    monkeypatch.setattr(SS, "write_member_reply", lambda *a, **k: called.append(1))
    svc = _svc(1, "3080a")
    SS._member_seat(svc, None)
    assert svc.card == "3080a" and svc.profile is None and not called


def test_install_runs_the_member_seat_for_every_rank_and_registers(monkeypatch):
    seen = []
    monkeypatch.setattr(SS, "enabled", lambda: True)
    monkeypatch.setattr(SS, "_member_seat", lambda svc, rt: seen.append((svc.rank, svc.card)))
    monkeypatch.setattr(SS, "_register", lambda svc, how: svc)
    rt = NS(exchange=NS(rank=3, geometry=NS(host_rank=0)), device="cpu")
    svc = SS.install(rt)
    assert seen == [(3, svc.card)] and svc.rank == 3


def test_boot_spec_is_computed_from_the_exchange_geometry(monkeypatch):
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    got = {}
    monkeypatch.setattr(BT, "pf2b_offer", lambda g, r: {"boot_spec": {"layers": (20, 30), "kinds": [1]}, "g": g, "r": r})
    monkeypatch.setattr(C1, "set_boot_spec", lambda spec: got.setdefault("spec", spec))
    spec = SS._member_boot_spec(NS(exchange=NS(geometry="GEO")), 3)
    assert spec["layers"] == (20, 30) and got["spec"] == spec
    monkeypatch.setattr(BT, "pf2b_offer", lambda g, r: {})
    assert SS._member_boot_spec(NS(exchange=NS(geometry="GEO")), 4) is None and got["spec"] == spec   # first set only (setdefault); the None path is named, not raised


def test_expert_tier_answers_through_the_ranks_one_cat_library(monkeypatch):
    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    reg = {}
    monkeypatch.setattr(C1, "set_expert_tier", lambda fn: reg.setdefault("fn", fn))
    SS._member_expert_tier()
    monkeypatch.setitem(FC._ONECAT, "lib", NS(partial=lambda layer, h, ids, w: ("partial", layer, h, ids, w)))
    assert reg["fn"](5, "h", "ids", "w") == ("partial", 5, "h", "ids", "w")
    FC._ONECAT.pop("lib", None)
    with pytest.raises(RuntimeError):
        reg["fn"](5, "h", "ids", "w")


# ---------------------------------------------------------------------------------------------------------------- the owner counter per rank
def _clock(topk=10, layers=4):
    from flliper.srt import formhp_peer_graph as PG

    c = PG.PeerGraphClock(layers, "cpu", rank=3, seat=2)
    c.topk = topk
    return c


def test_owner_counter_counts_rows_and_expert_lookups_per_rank():
    c = _clock()
    for rows in (8, 8, 4):
        c.after(rows=rows, wall_s=0.02, arm_s=0.0, replays=1, eager_rounds=0)
    assert c.rows_served == 20 and c.rounds_served == 3 and c.expert_lookups() == 20 * 10 * 4
    f = c.owner_fields()
    assert "rows_served=20" in f and "served_rounds=3" in f and "expert_lookups=800" in f and "lookups_per_round=266.7" in f


def test_a_rank_that_served_nothing_shows_zero_lookups():
    f = _clock().owner_fields()
    assert "rows_served=0" in f and "expert_lookups=0" in f and "lookups_per_round=0.0" in f


def test_the_peergraph_line_carries_the_owner_fields():
    src = (SRT / "formhp_peer_graph.py").read_text()
    assert "{self.owner_fields()}" in src and "self.clock.topk = int(self.topk)" in src


# ---------------------------------------------------------------------------------------------------------------- mutants (each one red)
def _mutant(path, old, new):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    name = f"_mutant_la13a_{abs(hash((path.name, old)))}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def test_mutant_counter_without_rows_is_caught():
    m = _mutant(SRT / "formhp_peer_graph.py", "        self.rows_served += max(0, int(rows or 0))\n", "")
    c = m.PeerGraphClock(4, "cpu", rank=3, seat=2)
    c.topk = 10
    c.after(rows=8, wall_s=0.02, arm_s=0.0, replays=1, eager_rounds=0)
    with pytest.raises(AssertionError):
        assert c.expert_lookups() == 8 * 10 * 4


def test_mutant_install_without_the_member_seat_is_caught(monkeypatch):
    m = _mutant(SRT / "formhp_pf2b_stagesvc.py", "    _member_seat(svc, rt)        # LA13A", "    pass        # LA13A")
    seen = []
    monkeypatch.setattr(m, "enabled", lambda: True)
    monkeypatch.setattr(m, "_member_seat", lambda svc, rt: seen.append(1))
    monkeypatch.setattr(m, "_register", lambda svc, how: svc)
    m.install(NS(exchange=NS(rank=3, geometry=NS(host_rank=0)), device="cpu"))
    with pytest.raises(AssertionError):
        assert seen == [1]


def test_mutant_host_reads_no_member_replies_is_caught(_env):
    m = _mutant(SRT / "layers/moe/formhp_v100_host.py", "    out += pf2b_member_replies()\n", "")
    (_env / "formhp-pf2b-member-r3.json").write_text(json.dumps({"rank": 3, "pf2b_stage": 1}))
    m._PF2B_JOINED[:] = []
    with pytest.raises(AssertionError):
        assert m.pf2b_peer_replies()


def test_mutant_member_reply_without_stage_flag_is_caught():
    m = _mutant(SRT / "formhp_pf2b_stagesvc.py", "    rep.update(pf2b_stage=1, pf2b_lease=1, pf2b_lease_ver=2)\n", "    rep.update(pf2b_stage=0, pf2b_lease=1, pf2b_lease_ver=2)\n")
    with pytest.raises(AssertionError):
        assert m.member_reply(_svc())["pf2b_stage"] == 1


def test_mutant_stale_cleanup_without_the_member_file_is_caught(_env):
    m = _mutant(SRT / "entrypoints/foreign_rank_gate.py", '                  os.path.join(d, f"formhp-pf2b-member-r{r}.json")]', "                  ]")
    f = _env / "formhp-pf2b-member-r3.json"
    f.write_text("{}")
    m.clean_stale_shm([3], shm_dir=str(_env))
    with pytest.raises(AssertionError):
        assert not f.exists()
