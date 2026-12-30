# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v16): the plan's window rows are the BOOT's; the store keeps its fits per rows value.

main.
The window model of the plan (layer slots: ``formhp_layer_slots.WindowCurves``; class balance: ``formhp_class_cost.WindowModel``) took
``rows`` from the tier-cost store entry, i.e. the median decode rows of the boot that wrote it LAST. K3 dry 20.12. (9867f82811,
today's input copies, ``karte/v100/plan_trocken.py``), only that field changed: 4 rows -> class split [658, 981], host per layer [25..104];
8 rows -> [664, 975], [1..121]; 32 rows -> [684, 955], [41..76]. Pinned here:

  * two writers at 4 and 8 rows with the same measurements -> the SAME five-card boot plan (every tier's per-layer counts, the capacity, the
    tier totals); the mutant "price at the source's rows" (the code before) gives two plans;
  * the plan's rows come from the launch, seats x verify width (8 x MTP 4 = 32; ``FLLIPER_FORMHP_PLAN_ROWS`` pins), handed by the construct to
    BOTH ``plan_costs`` calls; every source (store entry, same-name alias, seed) is priced at them, an explicit override naming its rows keeps them;
  * the writer files its OWN fits under its rows value (``by_rows``), copies every other value untouched, and a key it did not measure keeps the
    older record at its value; the legacy ``rows`` field stays for the older trees' readers, this tree's plan never reads it.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import re
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_rows as fr  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

L, E = 48, 512
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=14500,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,swaps=0,lane_d=0,pull=0,vram=14500,bdf=0000:11:00.0")
M, V16, V4 = "marlin/bf16", "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for k in (cc.ENV, cc.ENV_US, cc.ENV_STEP, cc.ENV_HITS, fc.KV_TOP_AT_PLAN_ENV, kss.ENV, "FLLIPER_FORMHP_PLAN_ROWS", "FLLIPER_FORMHP_TIER_COST_US"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_FILE", str(tmp_path / "tier-cost.json"))
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()
    yield
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()


def _heat(seed=7):
    rng = np.random.default_rng(seed)
    alpha = np.linspace(0.8, 2.0, L)[rng.permutation(L)]
    h = np.stack([rng.pareto(a, size=E) for a in alpha]) + 1e-3
    return h / h.sum(axis=1, keepdims=True) * 1e6


def _prior(tmp_path):
    path = os.path.join(str(tmp_path), "heat.json")
    if not os.path.exists(path):
        h = _heat()
        with open(path, "w") as fh:
            json.dump({str(l): h[l].tolist() for l in range(L)}, fh)
    return path


def _env5(monkeypatch):
    for k, v in {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", topo.PEER_CARDS_ENV: CARDS, topo.EXTERNAL_PEERS_ENV: "2"}.items():
        monkeypatch.setenv(k, v)


def _measured(rows, by_rows=None):
    """The production store's numbers (evidence-betrieb/formhp-tier-cost.json, written 20.12.): tiers, the cards' per-lookup classes --
    what one writer hands on at ``rows``; the second writer the SAME measurements at its own rows."""
    fit = lambda fx, pe: {"fixed_us": fx, "per_expert_us": pe, "status": "fit", "n": 999}   # noqa: E731
    lk = lambda fx, pl, n: {"fixed_us": fx, "per_lookup_us": pl, "se_us": 0.5, "df": 60.0, "n": n, "lines": 60.0, "status": "fit",  # noqa: E731
                            "converged": True}
    ent = {"host": fit(47.485, 0.6778), "peer": fit(84.293, 1.8592), "cpu": fit(250.0, 78.0), "rows": int(rows), "boot": f"writer{rows}", "t": 1.0,
           "peer_classes": {V16: fit(142.223, 3.8483), V4: fit(188.869, 1.0657)},
           "lookup_classes": {M: lk(92.634, 0.5104, 2304.0), V16: lk(133.011, 2.4578, 867.0), V4: lk(199.857, 2.9212, 360.0)},
           "peer_class_of_tier": {"1": M, "2": M, "4": V16, "5": V4}, "peer_ref_class": M}
    if by_rows is not None:
        ent["by_rows"] = by_rows
    return ent


def _plan5(tmp_path, plan_rows=32):
    ext = topo.external_cards(2)
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                            prefill_mirror=fc._mirror_cards(3, ext), heat_prior=_prior(tmp_path),
                                            plan_rows=plan_rows, plan_rows_how=f"{plan_rows} rows = the boot's decode window (unit)"))


def _sig(boot):
    """The plan: every tier's per-layer counts, the per-layer slot capacity, the tier totals."""
    t = boot.tables
    tiers = sorted(t.tier_totals())
    return ({int(k): int(v) for k, v in t.tier_totals().items()}, {int(k): int(v) for k, v in boot.capacity.items()},
            {int(k): tuple(np.asarray(t.layer_counts(k)).tolist()) for k in tiers},
            {int(k): tuple(np.asarray(v).tolist()) for k, v in boot.layer_plan.counts.items()})


def _two_writers(monkeypatch, tmp_path):
    monkeypatch.setattr(tc, "plan_key", lambda *a, **k: "k")
    store = str(tmp_path / "tier-cost.json")
    rec4 = {"tiers": {}, "lookup_classes": {}, "rows_hist": {"4": 300}, "boot": "writer4", "t": 1}
    rec8 = {"tiers": {}, "lookup_classes": {}, "rows_hist": {"8": 300}, "boot": "writer8", "t": 2}
    assert tc.write_entry("k", _measured(4, {"4": rec4}), store)
    first = _plan5(tmp_path)
    assert tc.write_entry("k", _measured(8, {"4": rec4, "8": rec8}), store)      # the second writer: the same measurements, a busier boot
    second = _plan5(tmp_path)
    return first, second


def test_two_writers_at_4_and_8_rows_with_the_same_measurements_give_the_same_plan(monkeypatch, tmp_path):
    _env5(monkeypatch)
    first, second = _two_writers(monkeypatch, tmp_path)
    assert _sig(first) == _sig(second)
    for b, last in ((first, 4), (second, 8)):
        c = b.layer_plan.costs
        assert c.rows == 32 and "priced at 32 rows = the boot's decode window" in c.source and f"not at the {last} rows the source carried" in c.source
        assert f"the store's last writer ran {last} rows" in c.source
    assert "records at 4, 8 rows (by_rows)" in second.layer_plan.costs.source
    # the class balance: one split, one modelled effect -- the ON lines differ only by the writer's name (``boot=writer4`` / ``boot=writer8``)
    on = [re.sub(r"boot=writer\d+", "boot=W", n) for b in (first, second) for n in b.notes if n.startswith("FORMHP-CLASS-COST ON")]
    assert len(on) == 2 and on[0] == on[1] and "after=" in on[0]


def test_the_mutant_priced_at_the_writers_rows_gives_two_plans(monkeypatch, tmp_path):
    """The code before v16: ``plan_costs`` handed the entry's ``rows`` on -- the same measurements, two plans."""
    _env5(monkeypatch)
    monkeypatch.setattr(tc, "_at_plan_rows", lambda c, *a, **k: c)
    first, second = _two_writers(monkeypatch, tmp_path)
    assert first.layer_plan.costs.rows == 4 and second.layer_plan.costs.rows == 8
    assert _sig(first) != _sig(second)


def test_the_plan_rows_come_from_the_launch_and_the_operator_may_pin_them(monkeypatch):
    sa = types.SimpleNamespace(max_running_requests=8, speculative_algorithm="EAGLE", speculative_num_draft_tokens=4, speculative_num_steps=3)
    assert fr.plan_rows(sa, env_rows=0) == (32, "32 rows = the boot's decode window (8 seats x verify width 4)")   # the production launch 20.12.
    one = types.SimpleNamespace(max_running_requests=1, speculative_algorithm=None)
    assert fr.plan_rows(one, env_rows=0)[0] == 1 and fr.decode_rows(one, env_rows=0) == fr.PROTOCOL_MIN_ROWS   # the door's floor is no window
    big = types.SimpleNamespace(max_running_requests=64, speculative_algorithm="DFLASH", speculative_num_draft_tokens=16)
    r, how = fr.plan_rows(big, env_rows=0)
    assert r == fr.DOOR_ADAPTER_MAX_ROWS and f"capped at {fr.DOOR_ADAPTER_MAX_ROWS}" in how
    assert fr.plan_rows(sa, env_rows=8) == (8, "8 rows pinned (FLLIPER_FORMHP_PLAN_ROWS)")
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ROWS", "12")
    assert fr.plan_rows(sa)[0] == 12                                     # through the registry
    monkeypatch.delenv("FLLIPER_FORMHP_PLAN_ROWS")
    assert fr.plan_rows(sa)[0] == 32
    from flliper.srt.environ import envs

    assert int(envs.FLLIPER_FORMHP_PLAN_ROWS.get()) == 0                 # default: derived
    assert fc._plan_rows(fc.BootInputs((32607, 20480, 20480), plan_rows=32, plan_rows_how="x")) == (32, "x")
    r, how = fc._plan_rows(fc.BootInputs((32607, 20480, 20480)))
    assert r == 48 and "instrument_rows[0]" in how                       # a BootInputs without a launch: the field's default, named


def _calls(fn, name):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == name]


def test_the_construct_hands_the_launch_rows_to_both_plan_cost_calls():
    prep = _calls(fc.formhp_prepare_process, "BootInputs")
    assert len(prep) == 1 and {"plan_rows", "plan_rows_how"} <= {k.arg for k in prep[0].keywords}
    assert _calls(fc.formhp_prepare_process, "plan_rows")                # formhp_rows.plan_rows(sa)
    for fn in (fc._layer_slot_plan, fc._external_balance):
        pc = _calls(fn, "plan_costs")
        assert len(pc) == 1 and {"rows_hint", "rows_how"} <= {k.arg for k in pc[0].keywords}, fn.__name__
        hint = [k for k in pc[0].keywords if k.arg == "rows_hint"][0]
        assert _calls(fn, "_plan_rows"), fn.__name__                     # the one source of the hint
        assert "instrument_rows" not in ast.unparse(hint.value), fn.__name__


def _model_dir(tmp_path, name="Model-X"):
    md = tmp_path / name
    md.mkdir(parents=True)
    for n, body in (("config.json", "{}"), ("model.safetensors.index.json", "{}")):
        (md / n).write_text(body)
    return str(md)


def test_every_source_is_priced_at_the_boots_rows_an_explicit_override_with_rows_keeps_them(tmp_path):
    cards = (32607, 20480, 20480)
    store = str(tmp_path / "tc.json")
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": store}
    md = _model_dir(tmp_path)
    seed = tc.plan_costs("", md, cards, env=env, rows_hint=32, rows_how="32 rows = the boot's decode window (8 seats x verify width 4)")
    assert seed.source.startswith("seed") and seed.rows == 32 and "priced at 32 rows = the boot's decode window" in seed.source
    key = tc.plan_key(md, cards)
    assert key and tc.write_entry(key, {"rows": 8, "model": md, "host": {"fixed_us": 1.0, "per_expert_us": 2.0, "status": "fit"},
                                        "peer": {"fixed_us": 3.0, "per_expert_us": 4.0, "status": "fit"},
                                        "cpu": {"fixed_us": 5.0, "per_expert_us": 6.0, "status": "fit"}}, store)
    c = tc.plan_costs("", md, cards, env=env, rows_hint=32)
    assert c.source.startswith("measured") and c.rows == 32 and "not at the 8 rows the source carried" in c.source
    assert (c.host_us, c.peer_us, c.cpu_us, c.host_fixed_us) == (2.0, 4.0, 6.0, 1.0)     # the numbers stay the store's
    assert tc.plan_costs("", md, cards, env=env).rows == 8                               # no boot (no hint): the source's rows, as before
    same = tc.plan_costs("", md, cards, env=env, rows_hint=8)
    assert same.rows == 8 and "window at 8 rows" in same.source and "the store's last writer ran 8 rows" in same.source
    other = _model_dir(tmp_path / "copy", "Model-X")
    with open(os.path.join(other, "config.json"), "a") as fh:
        fh.write("\n")                                                                   # another fingerprint, the same dir name: the alias
    al = tc.plan_costs("", other, cards, env=env, rows_hint=32)
    assert "same checkpoint dir name" in al.source and al.rows == 32
    over = tc.plan_costs("", md, cards, env=dict(env, FLLIPER_FORMHP_TIER_COST_US="1,2,3,0,10,20,16"), rows_hint=32)
    assert over.rows == 16                                                               # the operator named his rows
    bare = tc.plan_costs("", md, cards, env=dict(env, FLLIPER_FORMHP_TIER_COST_US="1,2,3"), rows_hint=32)
    assert bare.rows == 32 and bare.source.startswith("FLLIPER_FORMHP_TIER_COST_US")


def _rec(prev, boot, tmp_path):
    return tc.TierCostRecorder("k", layers=2, top_k=1, max_decode_rows=8, every=1, previous=prev, path=str(tmp_path / "s.json"), boot=boot)


def _feed(rec, tiers, a=30.0, b=5.0):
    for x in (1.0, 2.0, 3.0, 4.0) * 4:           # 8 lines x 2 layers per card tier, 16 host lines: every fed tier passes the evidence bound
        for t in tiers:
            rec._add(t, 1.0, x, a + b * x, None, 0.0)


def test_the_writer_files_its_own_fits_under_its_rows_and_never_touches_another_rows_value(tmp_path):
    prev = {"host": {"fixed_us": 9.0, "per_expert_us": 1.0, "status": "fit", "n": 9}, "peer": {"fixed_us": 9.0, "per_expert_us": 1.0, "status": "fit", "n": 9},
            "cpu": {"fixed_us": 9.0, "per_expert_us": 1.0, "status": "fit", "n": 9}, "rows": 8, "boot": "writer8", "t": 1.0,
            "by_rows": {"8": {"tiers": {"host": {"fixed_us": 11.0, "per_expert_us": 2.0, "n": 64, "status": "fit", "boot": "writer8", "t": 1}},
                              "lookup_classes": {}, "rows_hist": {"8": 500}, "boot": "writer8", "t": 1}}}
    rec = _rec(prev, "writer4", tmp_path)
    rec.rows_hist = {4: 30, 8: 5}
    _feed(rec, ("host", "peer", "cpu"))
    ent = rec.entry()
    assert ent["rows"] == 4                                                  # the legacy field: this boot's median (older trees read it)
    assert ent["by_rows"]["8"] == prev["by_rows"]["8"]                       # the other rows value: as stored, byte for byte
    four = ent["by_rows"]["4"]
    assert four["boot"] == "writer4" and four["rows_hist"] == {"4": 30, "8": 5}
    for t in ("host", "peer", "cpu"):
        assert four["tiers"][t]["boot"] == "writer4" and four["tiers"][t]["fixed_us"] == pytest.approx(30.0, abs=0.01)
        assert four["tiers"][t]["per_expert_us"] == pytest.approx(5.0, abs=0.001) and four["tiers"][t]["status"] == "fit"
    assert tc.write_entry("k", ent, str(tmp_path / "s.json"))
    # a third writer, again at 4 rows, measures only the CPU tier: its record replaces the cpu fit at 4, the host / peer fits at 4 stay writer4's
    rec3 = _rec(tc.lookup("k", str(tmp_path / "s.json")), "writer4b", tmp_path)
    rec3.rows_hist = {4: 40}
    _feed(rec3, ("cpu",), a=50.0, b=7.0)
    ent3 = rec3.entry()
    assert ent3["by_rows"]["8"] == prev["by_rows"]["8"]
    t4 = ent3["by_rows"]["4"]["tiers"]
    assert t4["cpu"]["boot"] == "writer4b" and t4["cpu"]["fixed_us"] == pytest.approx(50.0, abs=0.01)
    assert t4["host"] == four["tiers"]["host"] and t4["peer"] == four["tiers"]["peer"]
    assert ent3["by_rows"]["4"]["boot"] == "writer4b" and ent3["by_rows"]["4"]["rows_hist"] == {"4": 40}


def test_a_boot_without_a_decode_round_keeps_the_records_as_stored(tmp_path):
    prev = {"host": {"fixed_us": 9.0, "per_expert_us": 1.0, "status": "fit"}, "peer": {"fixed_us": 9.0, "per_expert_us": 1.0, "status": "fit"},
            "cpu": {"fixed_us": 9.0, "per_expert_us": 1.0, "status": "fit"}, "rows": 4,
            "by_rows": {"4": {"tiers": {}, "lookup_classes": {}, "rows_hist": {"4": 1}, "boot": "w", "t": 1}}}
    rec = _rec(prev, "quiet", tmp_path)
    assert rec.by_rows_entry(None) == prev["by_rows"]
    assert _rec(None, "first", tmp_path).by_rows_entry(None) == {}
