"""heat-guard-1224 (CPU only): a boot that dies early leaves the list of the boot before it in place, and an empty list is never planned with in silence.
On the 422B a boot that ended 90 s after its start put 0 decode counts over 4.5 million; the next one was dealt alike in every layer (host 17 .. 17), its decode 47 instead of 59 tok/s.

When a boot's counts take an older file's place is one rule for the three models (``HeatRecorder._kept_back``, test_formhp_heat_file_1223): as many decode lookups as that file knew, at most
:data:`FILE_LOOKUPS_A_LAYER` a layer -- an older line of the 422B took 50 a cell for enough. Here: what stays aside then, and what a plan does with a thin or empty list."""
import json

import numpy as np
import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt import formhp_placement as fp
from flliper.srt.layers.moe import formhp_swap_cascade as sc

L, E = 2, 4
ENOUGH = fp.HEAT_ENOUGH_PER_CELL * L * E            # 400


@pytest.fixture(autouse=True)
def _cap(monkeypatch):
    monkeypatch.setattr(sc.HeatRecorder, "FILE_LOOKUPS_A_LAYER", 1000.0)      # 2 000 decode lookups are enough for any file


def _boot(tmp_path, decode=0.0, prefill=0.0, hot=0):
    """One boot's recorder with ``decode`` lookups, most of them on expert ``hot``; every call is a new process."""
    rec = sc.HeatRecorder(L, E, path=str(tmp_path / "formhp-heat-live.json"))
    for l in range(L):
        row = np.full(E, decode / L / (2 * E))
        row[hot] += decode / L / 2
        rec.add(l, row)
        pre = np.full(E, prefill / L / E)
        rec.add(l, pre), rec.mark_prefill(l, pre)
    return rec


def _files(tmp_path):
    return str(tmp_path / sc.DECODE_FILE), str(tmp_path / "formhp-heat-live.json")


def test_a_boot_that_dies_early_replaces_nothing(tmp_path, caplog):
    dec, live = _files(tmp_path)
    _boot(tmp_path, decode=4000, hot=1).dump()                                   # a good boot
    before = {p: open(p).read() for p in (dec, live)}
    with caplog.at_level("INFO"):
        _boot(tmp_path, decode=0, prefill=10000).dump()                          # one with its warm-up prompts alone. MUTANT: 0 counts over 4 000
    assert {p: open(p).read() for p in (dec, live)} == before and fp.heat_lookups(dec) == fp.heat_lookups(live) == 4000
    assert sum("dump kept back" in r.getMessage() for r in caplog.records) == 1
    assert fp.usable_heat_prior(dec) == (dec, "")                                # the third plans with the first one's


def test_a_list_of_nothing_takes_nobodys_place(tmp_path):
    """Whatever lies there: a ranking says nothing about its counts, and an empty list would lie over it a minute after the start."""
    dec, live = _files(tmp_path)
    json.dump({str(l): [3.0, 2.0, 1.0, 0.0] for l in range(L)}, open(live, "w"))
    rec = _boot(tmp_path, decode=0, prefill=10000)
    assert rec.dump() == "" and fp.heat_from_ranking_json(live)[0].tolist() == [3.0, 2.0, 1.0, 0.0]
    rec.add(0, np.full(E, 2.0))
    assert rec.dump() and fp.heat_lookups(live) == 8                              # the first counts do, as before


def test_a_boot_with_enough_counts_takes_over_and_keeps_the_good_one_aside(tmp_path):
    dec, _live = _files(tmp_path)
    _boot(tmp_path, decode=40000, hot=1).dump()                                  # a long session
    rec = _boot(tmp_path, decode=1992, hot=2)
    rec.dump()
    assert fp.heat_lookups(dec) == 40000
    rec.add(0, np.full(E, 2.0)), rec.add(1, np.full(E, 2.0))
    rec.dump()                                                                    # "never fewer than before" would freeze the list
    assert fp.heat_lookups(dec) == 2008 and fp.heat_from_ranking_json(dec)[0].argmax() == 2
    for good in (dec + fp.HEAT_GOOD_SUFFIX, _live + fp.HEAT_GOOD_SUFFIX):
        assert fp.heat_lookups(good) == 40000 and fp.heat_from_ranking_json(good)[0].argmax() == 1
    rec.add(0, np.full(E, 2.0))
    rec.dump()
    assert fp.heat_lookups(dec) == 2016 and fp.heat_lookups(dec + fp.HEAT_GOOD_SUFFIX) == 40000      # its own file from then on, the copy is made once


def test_a_thin_list_gives_way_to_a_fuller_one(tmp_path):
    dec, _live = _files(tmp_path)
    _boot(tmp_path, decode=40).dump()
    _boot(tmp_path, decode=80, hot=3).dump()
    assert fp.heat_lookups(dec) == 80 and fp.heat_lookups(dec + fp.HEAT_GOOD_SUFFIX) is None      # a thin one is no good one


def _write(path, n, layers=L, experts=E):
    json.dump({str(l): [n / layers / experts] * experts for l in range(layers)}, open(path, "w"))
    json.dump({"schema": sc.DECODE_SCHEMA, "layers": layers, "experts": experts, "decode_lookups": n}, open(f"{path}.meta.json", "w"))


@pytest.mark.parametrize("n", [0.0, 40.0])
def test_an_empty_or_thin_prior_is_named_and_the_last_good_one_taken(tmp_path, n):
    p = str(tmp_path / "h.json")
    _write(p, n)
    path, said = fp.usable_heat_prior(p)
    assert path == p and ("EMPTY" in said) == (n == 0) and said                   # nothing better there: said aloud
    _write(p + fp.HEAT_GOOD_SUFFIX, 4000.0)
    path, said = fp.usable_heat_prior(p)
    assert path == p + fp.HEAT_GOOD_SUFFIX and "4000" in said


def test_another_models_good_one_is_none(tmp_path):
    p = str(tmp_path / "h.json")
    _write(p, 0.0)
    _write(p + fp.HEAT_GOOD_SUFFIX, 4000.0, layers=L + 1)
    path, said = fp.usable_heat_prior(p)
    assert path == p and "EMPTY" in said


def test_a_ranking_without_counts_is_left_alone(tmp_path):
    p = str(tmp_path / "basalt.json")
    json.dump({"0": [3.0, 2.0, 1.0, 0.0]}, open(p, "w"))
    assert fp.usable_heat_prior(p) == (p, "") and fp.usable_heat_prior("") == ("", "") and fp.usable_heat_prior(str(tmp_path / "none")) == (str(tmp_path / "none"), "")


QWEN, NANO = (48, 512), (28, 512)


def _start(folder, shape, lookups, hot):
    """One start of a model of ``shape`` that counts ``lookups`` a layer, all of them on expert ``hot`` -> (its heat or None, what is said of the list it found, its recorder)."""
    dec = str(folder / sc.DECODE_FILE)
    heat, said = fp.heat_prior_for(dec, *shape)
    rec = sc.HeatRecorder(*shape, path=str(folder / "formhp-heat-live.json"), prior_path=dec if heat is not None else "")
    m = np.zeros(shape)
    m[:, hot] = lookups
    rec.add_all(m)
    return heat, said, rec


@pytest.mark.parametrize("one, other", [(QWEN, NANO), (NANO, QWEN)])
def test_two_models_with_one_folder(tmp_path, one, other):
    """The second one finds the first one's list. It starts without it, begins its own from nothing, and the first one's keeps nobody's place. MUTANT: a list of fewer layers is taken for the layers it has."""
    dec = str(tmp_path / sc.DECODE_FILE)
    assert _start(tmp_path, one, 90000.0, 3)[2].dump()
    heat, said, rec = _start(tmp_path, other, 10.0, 7)
    assert heat is None and said == f"the heat prior {dec} is another model's: it counts {one[0]} layers of 512 experts, this one has {other[0]} of 512"
    assert rec.prior is None and rec.dump()
    own = fp.heat_from_ranking_json(dec)
    assert own.shape == other and own.sum() == 10.0 * other[0] and (own[:, 7] == 10.0).all()
    heat, said, _rec = _start(tmp_path, other, 0.0, 0)
    assert np.array_equal(heat, own) and said == ""


def test_a_torn_list_keeps_nobodys_place(tmp_path):
    """Its meta still says how much it held."""
    dec = tmp_path / sc.DECODE_FILE
    assert _start(tmp_path, NANO, 90000.0, 3)[2].dump()
    dec.write_text(dec.read_text()[:5000])
    heat, said, rec = _start(tmp_path, NANO, 10.0, 7)
    assert heat is None and said.startswith(f"the heat prior {dec} cannot be read (JSONDecodeError: ")
    assert rec.dump() and fp.heat_from_ranking_json(str(dec)).sum() == 10.0 * NANO[0]


@pytest.mark.parametrize("what", ["more layers", "fewer layers", "other experts", "torn", "not there"])
def test_the_boot_plan_goes_without_a_list_that_does_not_fit(tmp_path, caplog, what):
    """It said "heat table has 5 layers, geometry has 4" and ended. Now it deals as without a list, and says which file it was and what both shapes are."""
    import dataclasses

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc

    inp = tiny_inputs(tmp_path, heat=False)
    want = fc.solve_boot_plan(inp)
    n_l, n_e = want.num_layers, len(want.tables.tier_of[0])
    layers, experts = {"more layers": (n_l + 1, n_e), "fewer layers": (n_l - 1, n_e), "other experts": (n_l, n_e + 4)}.get(what, (n_l, n_e))
    p = tmp_path / "prior.json"
    if what != "not there":
        _write(str(p), 1e6, layers, experts)
        p.write_text(json.dumps({str(l): [float(1 + e) for e in range(experts)] for l in range(layers)}))
    if what == "torn":
        p.write_text(p.read_text()[:40])
    with caplog.at_level("WARNING"):
        got = fc.solve_boot_plan(dataclasses.replace(inp, heat_prior=str(p)))
    assert np.array_equal(np.asarray(got.tables.tier_of), np.asarray(want.tables.tier_of)) and got.inputs.heat_prior == ""
    said = [r.getMessage() for r in caplog.records if "HEAT-PRIOR" in r.getMessage()]
    assert len(said) == 1 and str(p) in said[0] and "every layer gets the same share" in said[0]
    if (layers, experts) != (n_l, n_e):
        assert f"it counts {layers} layers of {experts} experts, this one has {n_l} of {n_e}" in said[0]


def test_the_boot_plan_itself_deals_by_the_last_good_list(tmp_path, caplog):
    """The real plan (tiny model): an empty list beside a good one gives the good one's tables, named in the log. MUTANT: dealt by the id."""
    import dataclasses

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc

    inp = tiny_inputs(tmp_path)
    boot = fc.solve_boot_plan(inp)
    n_l, n_e = boot.num_layers, len(boot.tables.tier_of[0])
    p = str(tmp_path / "prior.json")
    _write(p, 0.0, n_l, n_e)
    g = p + fp.HEAT_GOOD_SUFFIX
    _write(g, 1e6, n_l, n_e)
    json.dump({str(l): [float(1 + e) for e in range(n_e)] for l in range(n_l)}, open(g, "w"))      # the last id is the hottest
    with caplog.at_level("WARNING"):
        got = fc.solve_boot_plan(dataclasses.replace(inp, heat_prior=p))
    want = fc.solve_boot_plan(dataclasses.replace(inp, heat_prior=g))
    assert np.array_equal(np.asarray(got.tables.tier_of), np.asarray(want.tables.tier_of)) and int(got.tables.tier_of[0][n_e - 1]) == 0
    assert got.inputs.heat_prior == g and any("HEAT-PRIOR" in r.getMessage() for r in caplog.records)
