# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: whose heat plans the next boot -- not the warm-up's, and not a short boot's while a long one's file lies there.

b5e6766289, 23.12., planned from the file of a boot that had run its warm phases and little else (22,514 decode rows): four layers whole on the 5090, 52-78 experts in most others, at eight
sessions 3.0 ms a round of waiting for the 3080s instead of 0.16."""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from flliper.srt import formhp_boot_window as BW
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

L, E = 2, 4


@pytest.fixture(autouse=True)
def booting(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    st = {"on": False, "asked": 0}

    def host_booting():
        st["asked"] += 1
        return st["on"]

    monkeypatch.setattr(BW, "host_booting", host_booting)
    monkeypatch.setattr(SC.HeatRecorder, "FILE_LOOKUPS_A_LAYER", 100.0)
    return st


def _boot(tmp_path):
    p = tmp_path / "formhp-heat-live.json"
    return SC.HeatRecorder(L, E, path=str(p), prior_path=str(p) if p.exists() else "")


def _traffic(rec, a_layer, expert=0):
    m = np.zeros((L, E))
    m[:, expert] = a_layer
    rec.add_all(m)


def _files(tmp_path):
    return {n: (tmp_path / n).read_text() for n in ("formhp-heat-live.json", SC.DECODE_FILE, SC.DECODE_FILE + ".meta.json")}


def _knows(tmp_path):
    return json.loads((tmp_path / (SC.DECODE_FILE + ".meta.json")).read_text())["decode_lookups"]


def test_the_first_boot_writes_at_once_and_a_short_one_after_it_does_not(tmp_path, caplog):
    a = _boot(tmp_path)
    _traffic(a, 5000.0, expert=1)
    assert a.dump() and _knows(tmp_path) == 10_000.0
    long = _files(tmp_path)
    b = _boot(tmp_path)
    _traffic(b, 60.0, expert=3)
    assert b.dump() == "" and _files(tmp_path) == long                      # also at its orderly end, which is the same call
    assert "dump kept back: 120 decode lookups so far, 200 needed" in caplog.text
    c = _boot(tmp_path)
    assert (c.prior[:, 1] > c.prior[:, 3]).all()                            # the boot behind the short one still plans from the long one
    _traffic(b, 40.0, expert=3)                                             # ... which has decoded enough by now
    assert b.dump() and _knows(tmp_path) == 200.0 and "the heat file is its own" in caplog.text
    _traffic(b, 1.0, expert=3)
    assert b.dump() and _knows(tmp_path) == 202.0


def test_the_load_mix_is_written_in_every_beat(tmp_path, monkeypatch):
    from flliper.srt import formhp_load_mix as LM

    got = []
    monkeypatch.setattr(LM, "dump_beside", got.append)
    a = _boot(tmp_path)
    _traffic(a, 5000.0)
    p = a.dump()
    b = _boot(tmp_path)
    assert b.dump() == "" and got == [p, p]


def test_a_poor_file_gives_way_as_soon_as_this_boot_knows_as_much(tmp_path):
    a = _boot(tmp_path)
    _traffic(a, 7.0)
    assert a.dump() and _knows(tmp_path) == 14.0
    b = _boot(tmp_path)
    _traffic(b, 6.0)
    assert b.dump() == ""
    _traffic(b, 1.0)
    assert b.dump() and _knows(tmp_path) == 14.0


def test_prefill_does_not_count_as_knowing(tmp_path):
    a = _boot(tmp_path)
    _traffic(a, 5000.0)
    a.dump()
    b = _boot(tmp_path)
    for l in range(L):
        row = np.array([0.0, 0.0, 9000.0, 0.0])
        b.add(l, row)
        b.mark_prefill(l, row)
    assert b.dump() == "" and _knows(tmp_path) == 10_000.0


@pytest.mark.parametrize("case", ["no meta", "torn meta", "another model", "no heat file"])
def test_a_file_that_says_nothing_about_itself_is_replaced_as_before(tmp_path, case):
    a = _boot(tmp_path)
    _traffic(a, 5000.0)
    a.dump()
    meta = tmp_path / (SC.DECODE_FILE + ".meta.json")
    if case == "no meta":
        meta.unlink()
    elif case == "torn meta":
        meta.write_text('{"decode_lookups": ')
    elif case == "another model":
        meta.write_text(json.dumps(dict(json.loads(meta.read_text()), experts=512)))
    else:
        (tmp_path / "formhp-heat-live.json").unlink()
    b = _boot(tmp_path)
    _traffic(b, 1.0)
    assert b.dump() and _knows(tmp_path) == 2.0


def test_the_warm_phases_heat_goes_when_they_are_over(tmp_path, booting, caplog, monkeypatch):
    r = _boot(tmp_path)
    r.every_s = 1e-9
    r.maybe_dump()                                                          # before the window opens
    booting["on"] = True
    _traffic(r, 900.0, expert=2)
    r.mark_prefill(0, np.array([0.0, 0.0, 100.0, 0.0]))
    r.maybe_dump()
    assert r.counts.sum() == 1800.0 and not list(tmp_path.iterdir())        # nothing of it reaches the file while they run
    booting["on"] = False
    r.maybe_dump()
    assert r.counts.sum() == 0.0 and r.prefill_acc.sum() == 0.0 and "their 1800 lookups (synthetic tokens) are dropped" in caplog.text
    asked = booting["asked"]
    _traffic(r, 3.0)
    booting["on"] = True                                                    # (another boot's marker is not this one's)
    for _ in range(5):
        r.maybe_dump()
    assert booting["asked"] == asked and r.counts.sum() == 6.0


def test_a_boot_without_warm_phases_keeps_its_heat(tmp_path):
    r = _boot(tmp_path)
    _traffic(r, 3.0)
    for _ in range(5):
        r.maybe_dump()
    assert r.counts.sum() == 6.0 and r.dump() and _knows(tmp_path) == 6.0


def test_the_residency_line_takes_a_new_beginning_for_one():
    from types import SimpleNamespace as NS

    from flliper.srt.formhp_residency import Residency

    D = [np.full((L, E), 100.0)]
    r = Residency(NS(tables=NS(tier_of=np.zeros((L, E), int)), tier_lookups={}), NS(decode_counts=lambda: D[0]), every=1, emit=lambda s: None)
    r._prev = r.compute()["D"]
    D[0] = D[0] + np.eye(L, E) * 5
    assert r.compute()["win_lookups"] == 10.0
    D[0] = np.full((L, E), 1.0) + np.eye(L, E) * 200                        # counts that fell: the recorder began anew, all of it came since
    assert r.compute()["win_lookups"] == 408.0
