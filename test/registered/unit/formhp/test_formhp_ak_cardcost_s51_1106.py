# SPDX-License-Identifier: Apache-2.0
"""§51: the adaptive-K controller prices a RUN's widths by the card time of RUN rounds (§45 stamps, widths frozen for the RUN) instead of
the rare eager Python windows (230dw bs6: window fit 44.7+127.9U, the card 38+60U); width variety per RUN start; seat models shrunk
toward the global model by their evidence; one FORMHP-AK-CARDCOST line (card fit, chosen vs optimal rows, effective tok/s)."""

from __future__ import annotations

import logging
import random
import re
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_adaptive_k as ak  # noqa: E402
from flliper.srt.speculative import formhp_adaptive_k_rt as akrt  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402

BLOCK, BS = 8, 6
Q = 10.0 / 512.0
CARD = (38.0, 60.0)       # 230dw: the card's round time a + b U(N)
WIN = (44.7, 127.9)       # 230dw: the window fit of the eager Python windows


def _cost(c):
    return lambda n: c[0] + c[1] * ak.distinct_fraction(n, Q)


def _ctrl(p=None, monkeypatch=None):
    c = ak.AdaptiveK(BLOCK, 10, 512)
    if p is not None:
        c.glob.p = [p] * (BLOCK - 1)
    return c


def _feed_card(c, bs=BS, widths=(3, 8), n=30):
    for _ in range(n):
        for w in widths:
            c.observe_card(bs, bs * w, _cost(CARD)(bs * w))


def _feed_win(c, bs=BS, n=30):
    for _ in range(n):
        for w in (3, 8):
            c.observe_period(bs, bs * w, _cost(WIN)(bs * w))


def test_the_card_fit_learns_the_card_and_prices_the_run_widths():
    c = _ctrl(p=0.6)
    _feed_win(c)
    _feed_card(c)
    a, b = c.cfits[BS].coef()
    assert a == pytest.approx(CARD[0], abs=1e-6) and b == pytest.approx(CARD[1], abs=1e-6)
    assert c.pfits[BS].coef()[1] == pytest.approx(WIN[1], abs=1e-6)            # two separate fits: nothing mixed
    keys = list("abcdef")
    run = c.choose(keys, run_start=2)
    assert run == [4] * BS                                                     # the card's tok/s optimum at p = 0.6
    c.pending.clear()
    c.round = 2                                                                # a model window (not FULL_EVERY / PROBE_EVERY)
    assert c.choose(keys) == [3] * BS                                          # a Python window: still its own period fit


def test_a_python_window_uses_the_card_fit_while_it_has_no_window_fit():
    c = _ctrl(p=0.6)
    _feed_card(c)
    c.round = 2
    assert c.choose(list("abcdef")) == [4] * BS


def test_the_run_start_cadence_gives_the_card_fit_two_widths():
    c = _ctrl(p=0.6)
    keys = list("abcdef")
    got = [c.choose(keys, run_start=n) for n in (1, 2, 3)]
    assert got == [[3] * BS, [8] * BS, [3] * BS]                             # no fit: probe / full alternate per start
    _feed_card(c, widths=(5, 8))                                               # ready, narrowest N = 30 > 6 x 3
    assert c.choose(keys, run_start=9) == [3] * BS                            # the narrow end is probed at RUN scale
    assert c.choose(keys, run_start=10) == [4] * BS                           # else the model
    _feed_card(c, widths=(3,), n=1)                                            # the narrow end measured
    assert c.choose(keys, run_start=17) == [4] * BS
    modes = c._st["modes"]
    assert modes.get("run_probe", 0) == 3 and modes.get("run_full", 0) == 1 and modes.get("run_model", 0) == 2


def test_a_few_unlucky_windows_of_a_seat_do_not_cut_its_width():
    c = _ctrl(p=0.6)
    _feed_card(c)
    keys = list("abcdef")
    c.seat_model("a")
    for _ in range(3):                                                         # three full windows of seat a: nothing accepted
        c.seats["a"].observe(BLOCK, 0)
    assert c.seats["a"].p[0] == pytest.approx(0.6 * 0.88 ** 3) and c.seats["a"].n[:2] == [3, 0]
    assert c.choose(keys, run_start=2) == [4] * BS                             # shrunk: p_eff[0] = (3 x 0.41 + 16 x 0.6) / 19
    c.seat_shrink = 0.0                                                        # the plain seat model (before §51)
    assert c.choose(keys, run_start=2) == [3] + [4] * (BS - 1)


def test_a_seat_whose_low_acceptance_is_real_still_narrows():
    c = _ctrl(p=0.6)
    _feed_card(c)
    c.seat_model("a")
    for _ in range(80):
        c.seats["a"].observe(BLOCK, 0)
    assert c.choose(list("abcdef"), run_start=2) == [1] + [4] * (BS - 1)


def test_a_new_seat_equals_the_global_model():
    c = _ctrl(p=0.7)
    assert c.seat_p("new") == pytest.approx(c.glob.p)


def test_the_card_line_reports_fit_choice_and_effective_tps(monkeypatch):
    c = _ctrl(p=0.6)
    _feed_card(c)
    keys = list("abcdef")
    c._reset_card_stats()
    w = c.choose(keys, run_start=2)
    c.pending.clear()                                                          # run_widths pops the start's own choice
    t = _cost(CARD)(sum(w))                                                    # ~60.6 ms: the card of 24 rows
    for _ in range(10):
        c.pending.append((keys, list(w), 0.0, None))                          # note_run_round
        c.observe_card(BS, sum(w), t)
        assert c.pending[-1][3] == t
        c.observe_result([1] * BS)                                             # 2 tokens a seat, 12 a round
    ln = c.format_card_line()
    assert "FORMHP-AK-CARDCOST" in ln and "bs6:fit=38.0+60.0U(N=18..48)" in ln
    assert "w_chosen/opt/glob=4.00/4.00/4.00(1)" in ln
    tps = f"{12000.0 / t:.0f}"
    assert f"tps={tps}" in ln and f"tps_by_k=4:{tps}(10)" in ln              # 12 tokens / the card ms
    assert re.search(r"tps_pred=full=\d+@8/opt=\d+@\d\.\d\d ", ln)           # the global model moved with the accepts
    monkeypatch.setattr(ak, "CARD_LINE_EVERY", 5)
    assert c.maybe_card_line() is not None and c._cst["rounds"] == 0


def test_a_python_window_never_gets_a_card_time():
    c = _ctrl()
    c.choose(list("ab"))
    c.observe_card(2, 16, 30.0)
    assert len(c.pending[-1]) == 3                                             # only an entry queued by note_run_round (None slot) of a RUN
    c.observe_result([7, 7])
    assert c._cst["eff"] == {}


def _rt(monkeypatch):
    monkeypatch.setattr(akrt, "_rank_uniform", lambda: True)
    rt = akrt.AdaptiveKRuntime.__new__(akrt.AdaptiveKRuntime)
    rt.block = BLOCK
    rt.rank = 0
    rt.ctrl = ak.AdaptiveK(BLOCK, 10, 512)
    return rt


def test_the_runtime_feeds_the_card_and_logs_the_line(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(ak, "CARD_LINE_EVERY", 4)
    rt = _rt(monkeypatch)
    for i in range(4):
        rt.note_run_round(["a", "b"], [8, 8])
        rt.note_run_cost(2, 16, 30.0 + i)
    assert rt.ctrl.cfits[2].count == 4
    assert [len(e) for e in rt.ctrl.pending] == [4] * 4 and [e[3] for e in rt.ctrl.pending] == [30.0, 31.0, 32.0, 33.0]
    assert any("FORMHP-AK-CARDCOST" in m for m in caplog.messages)


def test_run_widths_passes_the_start_count(monkeypatch):
    rt = _rt(monkeypatch)
    seen = []
    monkeypatch.setattr(rt.ctrl, "choose", lambda keys, run_start=None, **k: (seen.append(run_start), [8] * len(keys))[1])
    monkeypatch.delenv("FLLIPER_FORMHP_AK_RUN_FULL_EVERY", raising=False)
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="a")])
    for _ in range(5):
        rt.run_widths(batch, 1)
    assert seen == [1, 2, 3, 5]                                               # the 4th start is full width without asking


class _Stamps:
    def __init__(self, tab):
        self.tab = tab

    def read(self, r):
        return self.tab.get(int(r), (0, 0))


def test_the_df_run_reads_the_rounds_card_time():
    got = []
    ak_rt = types.SimpleNamespace(note_run_cost=lambda bs, rows, ms: got.append((bs, rows, ms)))
    cur = types.SimpleNamespace(ent=types.SimpleNamespace(driver=types.SimpleNamespace(stamps=_Stamps({7: (1_000_000, 41_500_000)}))),
                                ak=ak_rt, bs=6, ak_widths=[4, 4, 3, 8, 8, 1])
    dfr._ak_card_cost(cur, 7)
    assert got == [(6, 28, pytest.approx(40.5))]
    dfr._ak_card_cost(cur, 8)                                                  # no stamp for the round: nothing
    cur.ent.driver.stamps = None
    dfr._ak_card_cost(cur, 7)
    assert len(got) == 1


def test_the_result_hook_feeds_the_card_after_queueing_the_round():
    import inspect

    src = inspect.getsource(dfr.DfRun.result)
    i_round = src.index("cur.ak.note_run_round(cur.ak_keys, cur.ak_widths)")
    i_cost = src.index("_ak_card_cost(cur, int(out.round))")
    assert i_round < i_cost                                                    # the card time lands on the round's own queue entry


def test_runs_converge_to_the_card_optimum_and_beat_the_window_fit(monkeypatch):
    """A sim card of 38+60U ms a round, every draft position accepted with p = 0.6; the window fit is the 230dw one. RUN starts of 15
    rounds each: the card-priced controller ends at the card's optimum (4 rows a seat), the window-priced one (§50) at 3, and the
    card-priced one commits more tokens per card second."""
    monkeypatch.delenv("FLLIPER_FORMHP_AK_RUN_FULL_EVERY", raising=False)

    def sim(card_priced):
        rt = _rt(monkeypatch)
        rt.ctrl.glob.p = [0.6] * (BLOCK - 1)
        _feed_win(rt.ctrl)
        rng = random.Random(51)
        batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=f"s{i}") for i in range(BS)])
        tok = ms = 0.0
        last = None
        for _ in range(39):                                                    # start 39: a model start (every 4th is full)
            w = rt.run_widths(batch, BS)
            last = w
            for _ in range(15):
                rt.note_run_round(rt._run_keys, w)
                t = _cost(CARD)(sum(w))
                if card_priced:
                    rt.note_run_cost(BS, sum(w), t)
                correct = []
                for wi in w:
                    c = 0
                    while c < wi - 1 and rng.random() < 0.6:
                        c += 1
                    correct.append(c)
                rt.on_verify_complete_cpu(correct)
                tok += sum(c + 1 for c in correct)
                ms += t
        return last, 1000.0 * tok / ms

    w_card, tps_card = sim(True)
    w_win, tps_win = sim(False)
    print("S51 card-priced", w_card, round(tps_card), "window-priced", w_win, round(tps_win))
    assert sum(w_card) / BS >= 3.5 and sum(w_win) / BS <= 3.5
    assert tps_card > tps_win
