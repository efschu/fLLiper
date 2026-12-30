# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-cardrates-1202 (478): a row for every card of the world the launch describes.

Before: ``rates()`` started from the built-in table (five names of this rig); a launch naming other cards died in the planner ("KeyError: 'exta'", CPU probe
02.12.). The table itself is the bench tool's output of 07.11., copied in by hand.

Now the planner reads the tool's FILE (``FLLIPER_FORMHP_PF2B_RATES_JSON``) for any label, by the rule the built-in rows were written by -- pinned here: the file
of 07.11. gives the built-in rows of the three CUDA cards. A card with neither a built-in row nor a file plans on a START row and is named. The strongest
test: this rig under FOREIGN NAMES, with its measurement files, plans exactly as under its own names.

Mutants: the per-1k coefficient from the standard config alone (the 3080's override ignored), a foreign card left out instead of planned, the built-in
names' expert space taken from the boot plan (that would move the operating rig's prices). CPU only.
Fremdprojekte: none new -- the measuring tool is this fork's own (branch desk/attnbench-1107), the file format is its output."""
import dataclasses
import json
import os
import subprocess
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_pf2b_bootspec as BS  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures_cardrates", "attnbench-20261107.json")
TOL_MS = 0.07          # the built-in rows were written with two decimals
PRE = 32768


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.RATES_ENV, S.V100_GRAPH_ENV, "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_HOST_CARD"):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    yield
    S.reset_for_tests()


def doc():
    return json.load(open(FIX))


def same_curve(got, want, tol=TOL_MS):
    return [w for w, _ in got] == [w for w, _ in want] and all(abs(a - b) <= tol for (_, a), (_, b) in zip(got, want))


def free():
    return {c: (8192.0, "nvml", 0) for c in S.V100_CARDS}


# ---- the built-in rows ARE the tool's file ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("card", ["5090", "3080a", "3080b"])
def test_478_the_file_of_0711_gives_the_built_in_row(card):
    r = S.attnbench_rows(doc())[card]
    assert same_curve(r["gdn"], S.SEED[card].gdn), (r["gdn"], S.SEED[card].gdn)
    assert same_curve(r["qsa0"], S.SEED[card].qsa0), (r["qsa0"], S.SEED[card].qsa0)
    assert abs(r["qsa_per_1k"] - S.SEED[card].qsa_per_1k) < 0.003, (r["qsa_per_1k"], S.SEED[card].qsa_per_1k)


def test_mutant_478_the_coefficient_from_the_standard_config_alone_is_not_the_3080_row():
    p = doc()["layers"]["3080a"]
    std_only = (p["tot_qsa_std"]["4096"] - (p["qsa0_std"]["4096"] + p["dense"]["4096"])) / (PRE / 1000.0)
    assert std_only > 2.0 * S.SEED["3080a"].qsa_per_1k           # 2.90 against 1.19: the 3080 runs the override at a prefix
    assert abs(S.attnbench_rows(doc())["3080a"]["qsa_per_1k"] - S.SEED["3080a"].qsa_per_1k) < 0.003


def test_478_parts_without_the_sums_give_the_same_row_and_a_label_without_them_is_left_out():
    d = doc()
    whole = S.attnbench_rows(d)["5090"]
    for k in ("tot_gdn", "tot_qsa_std", "tot_qsa_ovr"):
        d["layers"]["5090"].pop(k)
    d["layers"]["bare"] = {"gdn": {"2048": 1.0}}
    d["layers"]["broken"] = "x"
    rows = S.attnbench_rows(d)
    assert same_curve(rows["5090"]["gdn"], whole["gdn"], 1e-9) and abs(rows["5090"]["qsa_per_1k"] - whole["qsa_per_1k"]) < 1e-9
    assert "bare" not in rows and "broken" not in rows and set(rows) == {"5090", "3080a", "3080b"}
    assert S.attnbench_rows({}) == {} and S.attnbench_rows({"layers": {"x": {}}, "meta": {"prefix": "?"}}) == {}


# ---- the rig's own world is untouched --------------------------------------------------------------------------------------------------------------------
def test_478_the_rig_world_keeps_its_rows_and_names_nobody(caplog):
    with caplog.at_level("WARNING"):
        rs = S.rates(v100_free=free(), live=False)
    for c in S.CARDS:
        assert rs[c] == dataclasses.replace(S.SEED[c], free_mib=rs[c].free_mib), c
    assert rs.unrated == frozenset() and S.unrated_cards() == frozenset() and "NO measured layer times" not in caplog.text
    assert S.known_cards() == tuple(S.SEED) and S.OPT2_SPLIT == {"v100a": 0.6, "v100b": 0.4}
    assert S.kind_ref("5090") == "5090" and S.kind_ref("3080b") == "3080a" and S.kind_ref("v100b") == "v100a"


def fake_boot(rows_by_rank, row_b=1 << 20, layers=4, width=64):
    T = np.full((layers, width), int(FC.TIER_CPU), dtype=np.int64)
    at = 0
    for rank, n in rows_by_rank.items():
        T[:, at:at + n] = int(FC.TIER_OF_ROLE["host" if rank == 0 else f"peer{rank}"])
        at += n
    geo = types.SimpleNamespace(expert_layer_bytes=int(row_b), uniform_bytes=True)
    return types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=T), inputs=types.SimpleNamespace(geometry=geo))


def test_478_the_boot_plan_names_every_cards_expert_arena(monkeypatch):
    monkeypatch.setattr(FC, "get_process_boot", lambda: None)
    assert BS.expert_arena_from_boot() is None
    boot = fake_boot({0: 20, 1: 12, 2: 11, 3: 6, 4: 2})
    monkeypatch.setattr(FC, "get_process_boot", lambda: (boot, "host"))
    assert BS.expert_arena_from_boot() == {0: 80.0, 1: 48.0, 2: 44.0, 3: 24.0, 4: 8.0}        # rows a layer x 4 layers x 1 MiB


def check_a_built_in_card_keeps_its_expert_space(monkeypatch):
    boot = fake_boot({0: 20, 1: 12, 2: 11, 3: 6, 4: 2})
    monkeypatch.setattr(FC, "get_process_boot", lambda: (boot, "host"))
    rs = S.rates(v100_free=free(), live=False)
    assert [rs[c].expert_mib for c in S.CARDS] == [S.SEED[c].expert_mib for c in S.CARDS]


def test_478_a_built_in_card_keeps_its_expert_space_with_a_boot_plan(monkeypatch):
    check_a_built_in_card_keeps_its_expert_space(monkeypatch)


def test_mutant_478_the_boot_plans_arena_for_the_rigs_own_names_is_red(monkeypatch):
    real = S.rates

    def mutant(*a, **k):
        out = real(*a, **k)
        for c in S.CARDS[1:]:
            got = S._arena_mib(c)
            if got is not None:
                out[c] = dataclasses.replace(out[c], expert_mib=got)
        return out

    monkeypatch.setattr(S, "rates", mutant)
    with pytest.raises(AssertionError):
        check_a_built_in_card_keeps_its_expert_space(monkeypatch)


# ---- a file replaces a row -----------------------------------------------------------------------------------------------------------------------------------
def scaled(label, x):
    d = doc()
    d["layers"] = {label: {k: {w: v * x for w, v in part.items()} for k, part in d["layers"]["3080a"].items()}}
    return d


def test_478_a_measurement_file_replaces_the_row_of_its_label_and_a_changed_file_is_read(tmp_path, monkeypatch):
    p = tmp_path / "karten.json"
    p.write_text(json.dumps(scaled("3080a", 2.0)))
    monkeypatch.setenv(S.RATES_ENV, str(p))
    rs = S.rates(v100_free=free(), live=False)
    assert rs["3080a"].src == S.FILE_SRC and same_curve(rs["3080a"].gdn, tuple((w, 2.0 * v) for w, v in S.SEED["3080a"].gdn), 2 * TOL_MS)
    assert abs(rs["3080a"].qsa_per_1k - 2.0 * S.SEED["3080a"].qsa_per_1k) < 0.006
    assert (rs["3080a"].expert_mib, rs["3080a"].moe_ms_per_row, rs["3080a"].link_gbps) == (S.SEED["3080a"].expert_mib, S.SEED["3080a"].moe_ms_per_row, S.SEED["3080a"].link_gbps)
    assert rs["3080b"] == S.SEED["3080b"] and rs.unrated == frozenset()
    n = S.RATES_STATS["reads"]
    S.rates(v100_free=free(), live=False)
    assert S.RATES_STATS["reads"] == n                                                   # read once, not at every planning event
    p.write_text(json.dumps(scaled("3080a", 3.0)))
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    assert abs(S.rates(v100_free=free(), live=False)["3080a"].gdn[0][1] - 3.0 * S.SEED["3080a"].gdn[0][1]) < 3 * TOL_MS


def test_478_a_directory_is_its_json_files_and_an_unreadable_one_is_skipped(tmp_path, monkeypatch):
    (tmp_path / "a.json").write_text(json.dumps(scaled("3080b", 2.0)))
    (tmp_path / "b.json").write_text("{ not json")
    (tmp_path / "c.txt").write_text(json.dumps(scaled("3080a", 9.0)))
    (tmp_path / "d.json").write_text(json.dumps(scaled("nobody", 2.0)))
    monkeypatch.setenv(S.RATES_ENV, f"{tmp_path}, {tmp_path / 'missing.json'}")
    rs = S.rates(v100_free=free(), live=False)
    assert rs["3080b"].src == S.FILE_SRC and rs["3080a"] == S.SEED["3080a"] and "nobody" not in rs


def graph_doc(label, row, k=None):
    res = [{"layer": "gdn", "width": w, "graph_ms": v} for w, v in row.gdn]
    kk = row.qsa_per_1k if k is None else k
    res += [{"layer": "qsa", "width": w, "graph_ms": v + kk * (w / S.REF_W) * PRE / 1000.0} for w, v in row.qsa0]
    d = {"kind": "PF2B-V100GRAPH", "label": label, "prefix": PRE, "results": res, "qsa_rate": "stage"}
    if k is not None:
        d["qsa_per_1k"] = k
    return d


def test_478_a_graph_file_may_carry_its_own_coefficient(tmp_path):
    p, q = tmp_path / "own.json", tmp_path / "plain.json"
    p.write_text(json.dumps(graph_doc("v100a", S.SEED["v100a"], k=0.25)))
    q.write_text(json.dumps(graph_doc("v100a", S.SEED["v100a"])))
    own, plain = S.v100_graph_rates([str(p)], S.SEED)["v100a"], S.v100_graph_rates([str(q)], S.SEED)["v100a"]
    assert own.qsa_per_1k == 0.25 and same_curve(own.qsa0, S.SEED["v100a"].qsa0, 1e-9) and own.src == "G"
    assert plain.qsa_per_1k == S.SEED["v100a"].qsa_per_1k and same_curve(plain.qsa0, S.SEED["v100a"].qsa0, 1e-9)


def test_478_the_shares_follow_the_number_of_external_cards():
    assert S.opt2_split(["a"]) == {"a": 1.0} and S.opt2_split(["a", "b"]) == {"a": 0.6, "b": 0.4} and S.opt2_split([]) == {}
    assert S.opt2_split(["a", "b", "c"]) == {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}


# ---- another world: a fresh process, as the launch gives it -------------------------------------------------------------------------------------------------
FOREIGN = ("name=cudaa,link=20.45,prefill=1;name=cudab,link=20.45,prefill=1;name=exta,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1;"
           "name=extb,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1")
RIG = ("5090", "3080a", "3080b", "v100a", "v100b")
OTHER = ("hostx", "cudaa", "cudab", "exta", "extb")
_PROBE = r'''
import json, os, sys, logging
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
from flliper.srt import formhp_pf2b_stages as S
S._ARENA.update(json.loads(os.environ.get("T_ARENA", "{}")))
for c, v in json.loads(os.environ.get("T_OWNER", "{}")).items():
    assert S.note_owner(c, v), c
rs = S.rates(v100_free={c: (8192.0, "nvml", 0) for c in S.V100_CARDS}, live=True)
out = {"cards": list(S.CARDS), "host": S.HOST_CARD, "unrated": sorted(rs.unrated), "said": S.RATES_STATS["said"], "opt2": S.OPT2_SPLIT,
       "rows": {c: {"src": rs[c].src, "gdn": rs[c].gdn, "qsa0": rs[c].qsa0, "k": rs[c].qsa_per_1k, "moe": rs[c].moe_ms_per_row, "link": rs[c].link_gbps,
                    "exp": rs[c].expert_mib} for c in S.CARDS},
       "owner_nobody": S.note_owner("nobody", 1.0), "plans": {}}
for prefix in (131072, 524288, 1048576):
    p = S.plan([2048] * 4, prefix, rs=rs, requests=1, v100_qsa=True)
    out["plans"][str(prefix)] = {"verdict": p.verdict, "cut": [[S.CARDS.index(s.card), s.l0, s.l1] for s in p.stages if s.layers > 0]}
os.environ[S.STAGE_CARDS_ENV] = ",".join(S.CARDS[:2])
out["stage_cards"] = list(S.stage_cards_env())
os.environ[S.STAGE_CARDS_ENV] = S.HOST_CARD + ",nobody"
try:
    S.stage_cards_env(); out["refused"] = ""
except ValueError as e:
    out["refused"] = str(e)
print("RESULT " + json.dumps(out))
'''


def probe(world, tmp_path=None, files=(), arena=None, owner=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLLIPER_")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if world == "other":
        env["FLLIPER_FORMHP_PEER_CARDS"], env["FLLIPER_FORMHP_HOST_CARD"] = FOREIGN, "hostx"
    if files:
        env[S.RATES_ENV] = ",".join(str(f) for f in files)
    env["T_ARENA"], env["T_OWNER"] = json.dumps(arena or {}), json.dumps(owner or {})
    r = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=300)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert r.returncode == 0 and line, r.stderr[-2000:]
    return json.loads(line[-1][7:]), r.stderr


def check_foreign_cards_plan_on_start_rows(got, err):
    assert got["cards"] == list(OTHER) and got["host"] == "hostx" and got["unrated"] == sorted(OTHER) and got["said"] == 1
    assert "NO measured layer times" in err and "python -m flliper.srt.pdflip.tools.attnbench --out" in err and "hostx = the built-in row of 5090" in err
    assert {c: got["rows"][c]["src"] for c in OTHER} == dict.fromkeys(OTHER, S.START_SRC)
    assert [got["rows"][c]["link"] for c in OTHER] == [20.45, 20.45, 20.45, 11.1, 3.3]          # the launch's links, not the start row's
    assert all({rank for rank, _l0, _l1 in p["cut"]} == {0, 1, 2, 3, 4} for p in got["plans"].values()), got["plans"]     # every card has its stage: planned, not left out


def test_478_a_world_of_other_names_plans_on_start_rows_and_says_so():
    got, err = probe("other")
    check_foreign_cards_plan_on_start_rows(got, err)
    assert got["stage_cards"] == ["hostx", "cudaa"] and "nobody" in got["refused"] and "include the hostx" in got["refused"]
    assert got["owner_nobody"] is False and got["opt2"] == {"exta": 0.6, "extb": 0.4}


def test_mutant_478_a_foreign_card_left_out_of_the_stages_is_red():
    got, err = probe("other")
    got["plans"] = {k: {"verdict": "stages", "cut": [[0, 0, 48]]} for k in got["plans"]}      # "an unmeasured card is an owner only"
    with pytest.raises(AssertionError):
        check_foreign_cards_plan_on_start_rows(got, err)


def test_478_this_rig_under_other_names_with_its_files_plans_as_under_its_own(tmp_path):
    """The numbers are the same in both worlds -- the bench file of 07.11. for the CUDA cards, a graph file per external card, the owner shares, the expert
    space -- only the NAMES differ: every plan must name the same ranks and layers."""
    owner = {c: S.SEED[c].moe_ms_per_row for c in RIG}
    arena = {c: S.SEED[c].expert_mib for c in RIG[1:]}
    plans = {}
    for world, names in (("rig", RIG), ("other", OTHER)):
        to = dict(zip(RIG, names))
        d = doc()
        d["layers"] = {to[c]: d["layers"][c] for c in RIG[:3]}
        files = [tmp_path / f"{world}-cuda.json"]
        files[0].write_text(json.dumps(d))
        for c in RIG[3:]:
            files.append(tmp_path / f"{world}-{c}.json")
            files[-1].write_text(json.dumps(graph_doc(to[c], S.SEED[c], k=S.SEED[c].qsa_per_1k)))
        got, _err = probe(world, files=files, arena={to[c]: v for c, v in arena.items()}, owner={to[c]: v for c, v in owner.items()})
        assert got["unrated"] == [] and got["said"] == 0, got["unrated"]
        assert [got["rows"][to[c]]["src"] for c in RIG] == ["G"] * 5                    # the owner share is live in both worlds (it marks the row "G")
        rows = {c: got["rows"][to[c]] for c in RIG}
        plans[world] = (got["plans"], rows)
    assert plans["rig"][1] == plans["other"][1]                                          # the same numbers under both sets of names
    assert plans["rig"][0] == plans["other"][0], (plans["rig"][0], plans["other"][0])
    assert all(len(p["cut"]) >= 3 for p in plans["rig"][0].values()), plans["rig"][0]
