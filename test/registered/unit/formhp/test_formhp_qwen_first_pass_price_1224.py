# SPDX-License-Identifier: Apache-2.0
"""qwen-1224: what the FIRST wide prompt pass behind a start is priced at (the server reads what this model's last boots on this card took, the highest of them; the model's own figure
only where nothing stands there; never another model's; never less booked than needed -- where the room is short the pass runs narrower).

Device, start 15c, 24.12.: the first 72k prompt was priced at October's 0.90 MiB a row -- "rows=9408 .. need=10161 .. pool=10090 MiB [pool terms: ratio 8467 + fmt-fixed 1350 + ctx term 64 + outside 64" --,
12 GiB of experts left the 5090 and it ran in ten passes of at most 8960 rows; "WIDEN-PEAK .. rows=8960 peak_mib=2998" is what the pass took. Real: the store, the price, the search for the width. CPU only."""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_roomalias_poolcal_1111 as PC  # noqa: E402
from test_formhp_roomalias_poolcal_1111 import env  # noqa: E402,F401
from flliper.srt import formhp_boot_measure as BM  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.srt import formhp_plan as FP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

MIB, QWEN, MISTRAL = 1 << 20, "Qwen4ExpForConditionalGeneration", "MistralLarge5ForCausalLM"
KEY, OTHER = "aa11/32607MiB/8seats", "bb22/32607MiB/3seats"
ROOM = 11125                                                   # "avail=11125 MiB" of that pass: the lend's 12 GiB less what stands in it


@pytest.fixture
def boot(env, monkeypatch, tmp_path):  # noqa: F811
    """A start: nothing measured in it yet, the terms beside the rows as the device printed them, the store in a folder of its own, written at once."""
    path = str(tmp_path / "formhp-boot-measure.json")
    monkeypatch.setenv("FLLIPER_FORMHP_BOOT_MEASURE_FILE", path)
    monkeypatch.setattr(BM, "_side_job", lambda: False)
    for d in (BM._PEND, BM._SEEN_MAX, BM._PEND_POOL, BM._POOL_SEEN, BM._ACTIVE):
        d.clear()
    for fn, mib in (("fmt_fixed_bytes", 1350), ("context_term_bytes", 64), ("rot_term_bytes", 0)):
        monkeypatch.setattr(PP, fn, lambda rows, mib=mib: mib * MIB)
    monkeypatch.setattr(PP, "outside_price_bytes", lambda rows, fresh=False: 64 * MIB)
    monkeypatch.setattr(PP, "outside_bytes", lambda: 0)
    monkeypatch.setattr(PP, "fresh_pool_pass", lambda rows: True)
    monkeypatch.setattr(CF, "plan_line_mib", lambda: 1024)     # the line of that boot
    monkeypatch.setattr(PP, "_BOOT_SEED", {"model": 0.0, "stored": 0.0, "rows": 0})
    FP.set_model_profile(None)
    yield path
    FP.set_model_profile(None)


def _earlier(path, *boots, key=KEY):
    """(name, [(rows, MiB), ..]) of each earlier boot, written as that boot wrote them."""
    for i, (name, passes) in enumerate(boots):
        BM.arm(key, chunk_rows=16384, boot=name, model="m", card_total_mib=32607)
        for rows, mib in passes:
            BM.note_pool(rows, mib)
        d = json.load(open(path))
        d[key]["pool"][name]["t"] = 1000 + i                   # one after the other
        json.dump(d, open(path, "w"))
    BM._ACTIVE.clear()
    BM._POOL_SEEN.clear()


def _need(rows):
    return int(PP.price_parts(rows)["need"])


def _width(avail_mib, cap=16384):
    return CF.fit_rows(cap, int(avail_mib) * MIB, 64, None, need=_need)


START14 = ("b85770f34f", [(2112, 908), (5504, 2233), (7808, 2513), (9024, 2651), (12864, 2707), (14272, 2960), (13888, 3670), (14464, 3400)])
START13 = ("2d1c9a3a92", [(3328, 1384), (9920, 3338), (11904, 4006), (14464, 3130)])


def test_the_first_prompt_behind_a_start_goes_whole(boot):
    # as it was: October's figure for everybody -- the device's own numbers
    assert PP.seed_pool_mib_per_row() == PP.SEED_POOL_MIB_PER_ROW == 0.9
    assert _need(9408) >> 20 == 8467 + 1350 + 64 + 64 and 9344 <= _width(ROOM) <= 9664
    # nothing stored: the model's own figure
    PP.arm_seed(KEY, QWEN)
    assert PP.seed_pool_mib_per_row() == 0.45 and _width(ROOM) == 16384 and _need(14272) >> 20 == int(0.45 * 14272) + 1350 + 64 + 64
    # the last two starts: the largest share any of their passes took, with the margin
    _earlier(boot, START13, START14)
    PP.arm_seed(KEY, QWEN)
    assert PP.seed_pool_mib_per_row(14272) == pytest.approx(908 / 2112 * 1.1, abs=1e-4) and _width(ROOM) == 16384
    assert max(m for _n, ps in (START13, START14) for r, m in ps if r >= 13888) < _need(13888) / MIB              # .. and no less than a pass like theirs takes


def test_the_store_keeps_the_worst_share_of_each_of_the_last_boots(boot):
    names = [f"boot{i}" for i in range(11)]
    _earlier(boot, *[(n, [(4096, 1000 + 100 * i), (12000, 2000), (1024, 9999)]) for i, n in enumerate(names)])     # (a pass below 2048 rows says nothing about a wide one)
    pool = json.load(open(boot))[KEY]["pool"]
    assert sorted(pool) == sorted(names[-BM.POOL_BOOTS:]) and all(v["rows"] == 12000 for v in pool.values())
    assert pool["boot10"]["mib_per_row"] == pytest.approx(2000 / 4096, abs=1e-4)
    share, widest, where = BM.pool_share(KEY)
    assert (share, widest) == (pytest.approx(2000 / 4096, abs=1e-4), 12000) and "boot10" in where and "8 boot(s)" in where
    # within a boot: a smaller share changes nothing, a wider pass widens what it speaks for, a larger share is written at once
    BM.arm(KEY, chunk_rows=16384, boot="now")
    assert BM.note_pool(8192, 2000) and not BM.note_pool(8192, 1500) and BM.note_pool(14000, 3000) and BM.note_pool(8192, 4000)
    assert json.load(open(boot))[KEY]["pool"]["now"]["mib_per_row"] == pytest.approx(4000 / 8192, abs=1e-4) and json.load(open(boot))[KEY]["pool"]["now"]["rows"] == 14000
    # the row sizes beside it are untouched, and a chunk's own record leaves the pool's alone
    assert BM.record(KEY, 512, 10.0, 5.0) and "pool" in json.load(open(boot))[KEY] and "512" in json.load(open(boot))[KEY]["rows"]


def test_a_width_the_last_boots_never_ran_is_priced_as_before(boot):
    _earlier(boot, ("narrow", [(4096, 1500), (6000, 1800)]))
    PP.arm_seed(KEY, QWEN)
    share = 1500 / 4096 * 1.1
    assert PP.seed_pool_mib_per_row(8000) == pytest.approx(share, abs=1e-3) and PP.seed_pool_mib_per_row(8064) == 0.45      # 6000 / 0.75 = 8000
    PP.arm_seed(KEY, "SomebodyElse")
    assert PP.seed_pool_mib_per_row(8064) == 0.9 and 8000 <= _width(ROOM) < 12000                                          # .. so the pass runs narrower, not into the unknown
    _earlier(boot, ("hungry", [(4096, 5000)]))
    PP.arm_seed(KEY, QWEN)
    assert PP.seed_pool_mib_per_row(16384) == PP.seed_pool_mib_per_row(4096) == pytest.approx(5000 / 4096 * 1.1, abs=1e-3)     # never below what was measured


def test_no_model_starts_at_another_ones_figure(boot):
    _earlier(boot, START14)
    for arch in (MISTRAL, "", "Qwen3ForCausalLM"):
        PP.arm_seed(OTHER, arch)
        assert PP.seed_pool_mib_per_row() == 0.9 and BM.pool_share(OTHER) is None
    FP.set_model_profile({"pool_seed_mib_per_row": 0.33})                   # the 95B's plan profile names its own: a floor, also beside a stored share
    assert PP.seed_pool_mib_per_row(8192) == 0.33 == PP.mib_per_row(8192)
    _earlier(boot, ("m1", [(8192, 1600)]), key=OTHER)
    PP.arm_seed(OTHER, MISTRAL)
    assert PP.seed_pool_mib_per_row(8192) == 0.33                           # 0.215 measured: its price does not move down ..
    _earlier(boot, ("m2", [(8192, 3300)]), key=OTHER)
    PP.arm_seed(OTHER, MISTRAL)
    assert PP.seed_pool_mib_per_row(8192) == pytest.approx(3300 / 8192 * 1.1, abs=1e-3)      # .. only up
    assert BM.pool_share(KEY)[1] == 14464                                   # and the Qwen's is still its own


@pytest.mark.parametrize("room", [600, 2000, 3500, 5000, 7000, 9000, 12918, 20000])
def test_what_the_room_does_not_hold_runs_narrower(boot, room):
    _earlier(boot, START13, START14)
    PP.arm_seed(KEY, QWEN)
    w = _width(room)
    line = CF.plan_line_mib()
    assert 64 <= w <= 16384 and w % 64 == 0
    assert w == 64 or _need(w) / MIB <= room - line                         # never a pass whose price the room does not hold
    assert w == 16384 or _need(w + 64) / MIB > room - line


def test_a_pass_that_takes_more_than_the_last_boots_did_narrows_the_next_one_and_the_next_start(boot):
    _earlier(boot, ("before", [(14464, 3000)]))
    PP.arm_seed(KEY, QWEN)
    BM.arm(KEY, chunk_rows=16384, boot="now")
    room = 6000
    first = _width(room)
    assert first > 8192
    took = 0.62 * first                                                     # new code, a hungrier pass: it is measured at its end as every fresh pass is
    r = PP.note_widen_peak(first, int(took * MIB), 0)
    PP.note_fresh(first, first, took)
    PP._RATIO.append(r)
    assert _width(room) < first and _need(_width(room)) / MIB <= room - CF.plan_line_mib()
    PP._RATIO.clear(), PP._FRESH.clear(), PP._WIDEN.clear(), PP._WIDEN_PTS.clear(), PP._WIDEN_WIDE.clear()
    BM._ACTIVE.clear()
    PP.arm_seed(KEY, QWEN)                                                  # the next start knows it
    assert PP.seed_pool_mib_per_row(first) == pytest.approx(0.62 * 1.1, abs=2e-3) and _width(room) < first


@pytest.mark.parametrize("bad", ["", "{", "[]", '{"%s": {"pool": {"b": {"mib_per_row": "x", "rows": 3}, "c": {"rows": 9000}, "d": {"mib_per_row": -1, "rows": 9000}}}}' % KEY, '{"%s": {"pool": null}}' % KEY])
def test_a_store_that_cannot_be_read_costs_the_start_nothing(boot, bad):
    open(boot, "w").write(bad)
    assert "no boot of this model" in PP.arm_seed(KEY, QWEN) and PP.seed_pool_mib_per_row() == 0.45
    assert "no boot of this model" in PP.arm_seed(None, QWEN)


def test_the_switch(boot, monkeypatch):
    from flliper.srt import environ

    assert environ.envs.FLLIPER_FORMHP_PFPOOL_BOOT_SEED.get() is True
    _earlier(boot, START14)
    PP.arm_seed(KEY, QWEN)
    assert PP.seed_pool_mib_per_row(8192) < 0.5
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_BOOT_SEED", "0")
    assert PP.arm_seed(KEY, QWEN) == "off" and PP.seed_pool_mib_per_row(8192) == 0.9


def test_the_boot_reads_it_before_the_first_price_and_only_the_host_does():
    import inspect

    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_pf2b_gate as G

    src = inspect.getsource(FC)
    at = src.index("_pp_seed.arm_seed(boot.measure_key")
    assert src.rindex("_fbm.arm(boot.measure_key", 0, at) > 0 and src.rindex('if role == "host":', 0, at) > src.rindex("_fbm.arm(boot.measure_key", 0, at)
    assert callable(G.architecture_of) and set(PP.MODEL_SEED_MIB_PER_ROW) == {QWEN}


def test_counter_check_the_first_price_follows_neither_store_nor_model_where_nobody_asks_for_them(boot):
    """The guard taken away: a boot that never arms the seed prices as October did -- the test above that reads the device's numbers would be blind otherwise."""
    _earlier(boot, START13, START14)
    assert PP.seed_pool_mib_per_row(14272) == 0.9 and _width(ROOM) <= 9664
