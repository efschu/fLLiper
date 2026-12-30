# SPDX-License-Identifier: Apache-2.0
"""ds41-1228 FORMHP-LEVEL-KEEP: the first short prompt behind a start is shared out by what every card took in the starts before; a disturbed pass or start does not decide it.

Device (DeepSeek-V4.1, start 57): 921 rows took 4.5 s as the first prompt, 3.2 as the second, some 2 from the fourth on. CPU only, one file, plain pytest.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_pflevel_1225 as lvt  # noqa: E402  (one link and one RAM for the CPU and five cards)
from flliper.srt.layers.moe import formhp_level_keep as LK  # noqa: E402
from flliper.srt.layers.moe import formhp_pflevel as LV  # noqa: E402
from flliper.srt.layers.moe import formhp_stream_learn as SL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

#: what a copy takes a card that has the link to itself: the two slow cards look like the best ones
PUBLISHED = (0.8, 1.3, 1.3, 0.5, 0.5)
NORMAL = (6.0, 1.2, 30.0, 8.0)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (LK.ENV, LV.ENV):
        monkeypatch.delenv(k, raising=False)


def _shelf(tmp_path, key="model|cards|cpu", links=(26.0, 26.0, 12.0, 12.0), ring=""):
    s = SL.Shelf(key, links, ring, path=str(tmp_path / "formhp-level-price.json"))
    s.put = lambda what: (setattr(s, "_next", what), s.write())                 # (at once, not three seconds later)
    return s


def _start(tmp_path, seed, keep=True, **kw):
    srv = lvt._Server(seed=seed, published=PUBLISHED)
    if keep:
        srv.lv.keep = LK.Keep(_shelf(tmp_path, **kw), srv.lv.nc)
        srv.lv.keep.begin(srv.lv)
    return srv


# ---------------------------------------------------------------------------------------------------------------------
# what it is for
# ---------------------------------------------------------------------------------------------------------------------
def test_the_first_prompt_behind_a_start_is_shared_out_like_the_later_ones(tmp_path):
    first, later, kept = [], [], []
    for seed in range(4):
        cold = _start(tmp_path, 40 + seed, keep=False)
        took = [cold.pass_(900)[0] for _ in range(6)]
        first.append(took[0]), later.append(np.mean(took[3:]))
        warm = _start(tmp_path, 40 + seed)                                      # the same prompts, behind the starts before (none, for the first of them)
        kept.append(warm.pass_(900)[0])
        for T in (220, 900, 428, 60, 926):
            warm.pass_(T)
    assert kept[0] == pytest.approx(first[0]), "no start has left anything yet"
    assert np.mean(first[1:]) > 1.3 * np.mean(later[1:]), (first, later)
    assert np.mean(kept[1:]) < 1.08 * np.mean(later[1:]), (kept, later)


# ---------------------------------------------------------------------------------------------------------------------
# nothing that was disturbed says anything
# ---------------------------------------------------------------------------------------------------------------------
def test_the_middle_one():
    dear, cheap = (12.0, 9.0, 60.0, 8.0), (0.0, 0.5, 60.0, 8.0)
    assert LK.middle([NORMAL]) == NORMAL and LK.middle([dear, NORMAL]) == NORMAL
    assert LK.middle([dear, NORMAL, cheap]) == NORMAL and LK.middle([dear, dear, NORMAL, NORMAL, cheap]) == NORMAL
    early, late = (0.0, 2.0, 30.0, 8.0), (12.0, 0.2, 30.0, 8.0)                 # 16 and 13.6 ms for eight experts; NORMAL 15.6
    assert LK.middle([early, late, NORMAL]) == NORMAL, "beginning and price belong together: neither line's half with another's"


def _level(lines):
    lv = LV.Level(len(lines), emit=lambda s: None)
    for c, (lead, per, size2, _n) in enumerate(lines):
        lv.lead[c], lv.per[c], lv.size2[c] = lead, per, size2
    return lv


def test_a_disturbed_pass_is_not_what_a_start_leaves_behind(tmp_path):
    k = LK.Keep(_shelf(tmp_path), 2)
    pts = [[(8, 15.0)] * 20] * 2
    for i in range(5):
        k.note(_level([(6.0 + 0.1 * i, 1.2, 30.0, 8.0)] * 2), pts)
    k.note(_level([(12.0, 22.0, 60.0, 8.0)] * 2), pts)                          # the last one: something else had the link
    lv = LV.Level(2, emit=lambda s: None)
    assert LK.Keep(_shelf(tmp_path), 2).begin(lv) == 2 and lv.per == [1.2, 1.2] and 6.0 <= lv.lead[0] <= 6.4 and lv.size2 == [30.0, 30.0]


def test_a_disturbed_start_is_not_where_the_next_one_begins(tmp_path):
    pts = [[(8, 15.0)] * 20] * 2
    for i, per in enumerate((1.2, 1.3, 25.0, 1.25)):                             # the third start had nothing but disturbed passes
        k = LK.Keep(_shelf(tmp_path), 2)
        assert len(k.before) == i
        for _ in range(12):
            k.note(_level([(6.0, per, 30.0, 8.0)] * 2), pts)
        lv = LV.Level(2, emit=lambda s: None)
        LK.Keep(_shelf(tmp_path), 2).begin(lv)
        assert lv.per[0] <= 1.3
    for _ in range(6):
        LK.Keep(_shelf(tmp_path), 2).note(_level([(6.0, 1.4, 30.0, 8.0)] * 2), pts)
    got = json.load(open(tmp_path / "formhp-level-price.json"))["model|cards|cpu"]
    assert len(got) == 1 and len(got[0]["starts"]) == LK.STARTS, "one entry a start, the last ones"


def test_the_worst_a_start_can_leave_behind_is_put_right_by_the_next_ones_first_prompts(tmp_path):
    k, lv = LK.Keep(_shelf(tmp_path), 5), _level([(12.0, 45.0, 64.0, 8.0)] * 5)
    k.note(lv, [[(8, 372.0)] * 20] * 5)                                         # at such a price no card gets one, and nothing would ever put it right: not kept
    assert not any(k.mine) and not (tmp_path / "formhp-level-price.json").exists()
    lv.per = [LK.MOST_MS - 12.0] * 5
    k.note(lv, [[(8, 60.0)] * 20] * 5)                                          # the only start there is, and it was disturbed
    bad, none = _start(tmp_path, 7), _start(tmp_path, 7, keep=False)
    assert bad.lv.per == lv.per
    a, b = [bad.pass_(900)[0] for _ in range(6)], [none.pass_(900)[0] for _ in range(6)]
    assert a[0] < b[0] and np.mean(a[4:]) < 1.06 * np.mean(b[4:]), (a, b)        # no worse than without on the first one, through within five


# ---------------------------------------------------------------------------------------------------------------------
# what is kept, and for whom
# ---------------------------------------------------------------------------------------------------------------------
def test_a_card_says_something_when_it_loaded_in_a_few_windows(tmp_path):
    k = LK.Keep(_shelf(tmp_path), 3)
    k.note(_level([NORMAL] * 3), [[(8, 15.0)] * 20, [(2, 9.0)] * (LK.LEAST - 1), []])
    lv = LV.Level(3, emit=lambda s: None)
    assert LK.Keep(_shelf(tmp_path), 3).begin(lv) == 1 and lv.per == [1.2, None, None] and lv.lead[1:] == [LV.LEAD_SEED_MS] * 2
    k.note(_level([NORMAL] * 3), [[], [], []])                                  # a pass that says nothing writes nothing
    assert [len(v) for v in k.mine] == [1, 0, 0]


def test_another_build_learns_anew_and_what_is_no_price_is_none(tmp_path):
    LK.Keep(_shelf(tmp_path), 2).note(_level([NORMAL] * 2), [[(8, 15.0)] * 20] * 2)
    lv = LV.Level(2, emit=lambda s: None)
    for other in (dict(key="another model"), dict(links=(26.0, 12.0, 12.0, 12.0)), dict(ring="16,16")):
        assert LK.Keep(_shelf(tmp_path, **other), 2).begin(lv) == 0
    assert LK.Keep(_shelf(tmp_path), 3).before == [], "another number of cards"
    assert LK.Keep(_shelf(tmp_path, links=(25.0, 27.0, 11.5, 12.4)), 2).begin(lv) == 2, "the same links, measured again"
    p = tmp_path / "formhp-level-price.json"
    data = json.load(open(p))
    data["model|cards|cpu"][0]["starts"] = [[[6, 1.2, 30], "x"], [[float("inf"), 1, 1, 1], [1, -2, 4, 5]], [[1, 2, 900, 4], None], "no", [[5.0, 1.1, 16.0, 6.0], None]]
    json.dump(data, open(p, "w"))
    lv = LV.Level(2, emit=lambda s: None)
    assert LK.Keep(_shelf(tmp_path), 2).begin(lv) == 1 and lv.per == [1.1, None]
    p.write_text("{ no json")
    assert LK.Keep(_shelf(tmp_path), 2).begin(LV.Level(2, emit=lambda s: None)) == 0


def test_the_pass_itself_hands_them_over(tmp_path, monkeypatch):
    srv = _start(tmp_path, 3)
    srv.pass_(900)
    assert all(len(v) == 1 for v in srv.lv.keep.mine[:3]) and srv.lv.keep.mine[0][0][:3] == (srv.lv.lead[0], srv.lv.per[0], srv.lv.size2[0])
    srv.lv.keep.note = lambda *a: (_ for _ in ()).throw(OSError("disk"))
    assert srv.pass_(900)[0] > 0, "a price that cannot be kept is no failure of the pass"


def test_at_the_start(tmp_path, monkeypatch, caplog):
    LK.Keep(_shelf(tmp_path), 5).note(_level([NORMAL] * 5), [[(8, 15.0)] * 20] * 5)
    with caplog.at_level(logging.INFO, logger=LK.logger.name):
        lv = LV.Level(5, emit=lambda s: None)
        said = LK.attach(lv, None, shelf=_shelf(tmp_path))
        assert "in the last 1 start(s): card 0 6.0+1.20 ms an expert" in said and lv.per == [1.2] * 5 and lv.keep is not None and said in caplog.text
        assert "no start of this build has left any" in LK.attach(LV.Level(4, emit=lambda s: None), None, shelf=_shelf(tmp_path))
        broken = types.SimpleNamespace(read=lambda: (_ for _ in ()).throw(RuntimeError("no")))
        lv = LV.Level(5, emit=lambda s: None)
        assert LK.attach(lv, None, shelf=broken) == "" and lv.keep is None and "FORMHP-LEVEL-KEEP off" in caplog.text
        assert LK.attach(None, None) == ""
        monkeypatch.setenv(LK.ENV, "0")
        lv = LV.Level(5, emit=lambda s: None)
        assert LK.attach(lv, None, shelf=_shelf(tmp_path)) == "" and lv.keep is None and lv.per == [None] * 5


def test_a_model_without_the_rule_reads_and_says_nothing(tmp_path, monkeypatch, caplog):
    """Qwen3.8-Flash-Next starts with FORMHP-PFLEVEL off. RED before: the file was read, and the log said "on"."""
    from flliper.srt import formhp_model_switches as MS

    LK.Keep(_shelf(tmp_path), 5).note(_level([NORMAL] * 5), [[(8, 15.0)] * 20] * 5)
    monkeypatch.setenv(LV.ENV, MS.DEFAULTS[MS.QWEN][LV.ENV])
    lv = LV.Level(5, emit=lambda s: None)
    with caplog.at_level("INFO"):
        assert LK.attach(lv, None, _shelf(tmp_path)) == ""
    assert lv.keep is None and lv.per == [None] * 5 and LK.MARK not in caplog.text
    monkeypatch.setenv(LV.ENV, "1")
    assert LK.attach(lv, None, _shelf(tmp_path)).startswith(LK.MARK) and lv.keep is not None
