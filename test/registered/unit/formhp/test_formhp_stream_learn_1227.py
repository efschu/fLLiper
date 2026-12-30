"""ds41-1227 (FORMHP-STREAM-LEARN): the way of a prompt's window -- its experts by the routes, or all of them ahead -- by what the windows of earlier prompts took.

A server is played through whole prompts: the policy the real one, the clock a truth nobody told it. An empty file and one long prompt, then the choice is right for 900 and for 4 000 rows; no request goes the slow way to find
out; the next start begins where this one ended; another build of the machine begins anew; the models that choose by the price of passes try a width out once, not once a start."""

from __future__ import annotations

import json
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit  # noqa: F401 -- the stand-ins of a rank
import test_formhp_pfhyb_1027 as hyt
import test_formhp_pfovl_1026 as ov
from test_formhp_pfhyb_1027 import rig_factory  # noqa: F401 -- the fixture
from test_formhp_ranges_keep_their_way_1227 import PREFIX, once, server  # noqa: F401 -- a rig whose passes run in two ranges, every one counted
from test_v100_pass_tally_1225 import counted, lib  # noqa: F401

from flliper.srt import formhp_pdconc as P  # noqa: F401 -- (a policy without it explores nothing)
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_stream_learn as SL
from flliper.srt.layers.quantization import exl3 as X3
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

NS = types.SimpleNamespace
WAVES = 2816                    # a streamed piece from here on runs in two ranges
BLOCKS, SOURCE, STEP = 40, 20, 127

#: ms a window by its rows. A: the ranges side by side win from some 3 000 rows on. B: they never do
ALONE = lambda r: 62.0 + 0.024 * r  # noqa: E731
TRUTHS = {"A": {"routed": lambda r: 30.0 + 0.022 * r, "stream_all": ALONE, "wave": lambda r: 10.0 + 0.0195 * r},
          "B": {"routed": lambda r: 30.0 + 0.012 * r, "stream_all": ALONE, "wave": lambda r: 10.0 + 0.0195 * r}}


@pytest.fixture(autouse=True)
def _no_recorded_prompts(monkeypatch):
    monkeypatch.setattr(CS, "_graph_max_rows", lambda: 0)       # (a pass that replays a recording is no measured one; these models record none)
    monkeypatch.setattr(X3, "MEASURED_ROWS", [None])
    monkeypatch.delenv(X3.ENV_UNPACK_ROWS, raising=False)


class Server:
    """The policy of a start and the prompts that come."""

    def __init__(self, truth, shelf=None, frac=0.5, windows=True, seed=1):
        self.truth, self.rng, self.lines, self.cs = TRUTHS[truth], np.random.default_rng(seed), [], NS(stream_all_min=0)
        self.pol = CS.StreamAllPolicy(6144, frac=frac, floor=256, grid=64, emit=self.lines.append, q_seed=0.0004)
        self.pol.add_target(self.cs)
        self.said = self.pol.learn(SL.Windows() if windows else None, lambda r: r >= WAVES, shelf)
        self.ran = []

    def rows_of(self, T, after, flat):
        """The rows every block computes: behind the last source of compressed rows only what the prompt's last token still reads (V41Text.spared); None = nothing."""
        for l in range(BLOCKS):
            need = 1 + (BLOCKS - l) * STEP
            yield l, T if flat or l < SOURCE else None if after >= need else min(T, need - after)

    def piece(self, T, after=0, prefix=0, flat=False):
        mode, wins, last, wall = self.pol.begin_round(T, prefix), [], None, 0.0
        for l, rows in self.rows_of(T, after, flat):
            if rows is None:
                wins.append((17, None, 4.0))
                last = None
                continue
            kind = "routed" if rows < self.cs.stream_all_min else "wave" if rows == T and T >= WAVES else "stream_all"
            ms = self.truth[kind](rows) * float(self.rng.uniform(0.9, 1.1)) * (1.0 if kind == last else 1.6) + (250.0 if l in (0, 13) else 0.0)       # (no copies ahead behind the other kind; a wait for a table)
            if kind == "routed":
                self.pol.observe(rows, int(213 * (1 - (1 - 0.0003) ** rows)), 213, layer=l)
            wins.append((rows, kind, ms))
            last, wall = kind, wall + ms
        wins[-1] = (*wins[-1][:2], None)
        self.ran.append((T, mode))
        self.pol.end_round()
        self.pol.note_pass(T, wall, True, prefix)
        self.pol.note_windows(wins, prefix)
        return wall

    def prompt(self, n, wide=7768, prefix=0, flat=False):
        while n > 0:
            T = min(n, wide)
            self.piece(T, n - T, prefix, flat)
            n, prefix = n - T, prefix + T

    def right(self, rows):
        t = self.truth
        return "routed" if t["routed"](rows) < t["wave" if rows >= WAVES else "stream_all"](rows) else "stream_all"


# ---- the played course --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("frac", [0.5, 0.7])
def test_an_empty_file_one_long_prompt_and_the_choice_is_right(frac, seed):
    s = Server("A", frac=frac, seed=seed)
    s.prompt(100_000)
    assert [s.pol.mode_of(r) for r in (300, 900, 1500, 2500, 4000, 6000)] == [s.right(r) for r in (300, 900, 1500, 2500, 4000, 6000)] == ["routed"] * 4 + ["stream_all"] * 2, s.pol.windows.say()
    assert not s.pol.explore_passes and not any("explore" in line for line in s.lines)
    for _ in range(3):                      # .. and stays so, whatever comes
        for n in (900, 30_000, 480, 4000, 1235, 12_000):
            s.prompt(n)
    assert s.pol.mode_of(900) == "routed" and s.pol.mode_of(4000) == "stream_all" and s.pol.explore_passes == 0


@pytest.mark.parametrize("seed", range(6))
def test_a_way_that_never_pays_is_left_for_good(seed):
    """Routed is the cheaper one far above the widest routed window of the first prompt: the line reaches so far, the next prompt measures on."""
    s = Server("B", frac=0.5, seed=seed)
    s.prompt(100_000)
    assert s.pol.mode_of(900) == s.pol.mode_of(2500) == "routed"
    s.prompt(100_000)
    s.prompt(4000)
    assert s.pol.mode_of(4000) == s.right(4000) == "routed" and s.pol.explore_passes == 0, s.pol.windows.say()


@pytest.mark.parametrize("truth", ["A", "B"])
def test_a_model_with_one_width_a_pass_learns_it_too(truth):
    """The 422B: every block computes all rows. Follow-up questions and long prompts in any order; behind the first forty passes the way is the right one wherever the two are 6 % apart."""
    s = Server(truth, seed=3)
    rng = np.random.default_rng(7)
    for i in range(160):
        T = int(rng.choice([300, 480, 900, 1235, 1700, 2100, 2550, 3000, 3600, 4400, 5776, 7768]))
        s.piece(T, flat=True)
        if i >= 40 and T < 6144 and not s.pol._look:            # (a look at the way that lost is one)
            r, o = s.truth["routed"](T), s.truth["wave" if T >= WAVES else "stream_all"](T)
            assert abs(r - o) < 0.06 * max(r, o) or s.ran[-1][1] == s.right(T), (i, T, s.pol.windows.say())
    assert s.pol.explore_passes == 0


def test_only_short_prompts_are_never_sent_the_slow_way():
    """Before anything wide was read nobody knows the streamed way: the quota decides, and it routes them."""
    s = Server("A")
    for n in (296, 342, 368, 392, 481, 891, 1235) * 3:
        s.prompt(n)
    assert {m for _, m in s.ran} == {"routed"} and s.pol.threshold > 1235


#: start 42 (27.12.2026), the first four pieces of its first two prompts: rows, the threshold they ran under, the last piece of its prompt, ms of every window on the card until the next one began
START_42 = (
    (7088, 1728, False, (575, 394, 115, 114, 126, 113, 127, 156, 143, 130, 129, 131, 135, 180, 124, 133, 121, 155, 159, 127) + (4,) * 20),
    (4882, 1728, True, (374, 1000, 62, 70, 73, 68, 67, 81, 61, 75, 60, 75, 58, 95, 58, 66, 66, 68, 69, 84, 134, 135, 148, 119, 121, 152, 104, 93, 76, 72, 59, 170, 121, 120, 129, 54, 32, 28, 28, 20)),
    (6577, 2496, False, (504, 112, 91, 94, 97, 91, 108, 119, 105, 102, 92, 103, 107, 144, 79, 105, 109, 101, 101, 90) + (4,) * 20),
    (5393, 2496, True, (460, 65, 57, 70, 67, 81, 67, 86, 63, 65, 70, 63, 71, 94, 61, 56, 66, 73, 69, 89, 139, 82, 51, 76, 48, 67, 61, 71, 70, 65, 52, 64, 61, 46, 45, 47, 33, 29, 27, 20)))


@pytest.mark.parametrize("frac", [0.5, 0.7])
def test_what_a_start_of_the_rig_measured(frac):
    """The first prompt was a disturbed one: its routed windows of 763 to 1 144 rows took 120 to 170 ms, half as much in the next."""
    s = Server("A", frac=frac)
    for i, (T, thr, last, ms) in enumerate(START_42):
        rows = [T if l < SOURCE else min(T, 1 + (BLOCKS - l) * STEP) if last else None for l in range(BLOCKS)]
        s.pol.begin_round(T, 0)
        s.pol.end_round()
        s.pol.note_pass(T, sum(ms), True, 0)
        s.pol.note_windows([(17 if r is None else r, None if r is None else "wave" if r >= WAVES else "stream_all" if r >= thr else "routed", float(m)) for r, m in zip(rows, ms)], 0)
        if i:                       # one prompt read: the short questions and the long prompts go the right way; two: every block of a last piece, too
            assert [s.pol.mode_of(r) for r in (300, 900, 1500, 4000, 6000)] == ["routed"] * 3 + ["stream_all"] * 2, (i, s.pol.threshold, s.pol.windows.say())
    assert s.pol.mode_of(2041) == s.pol.mode_of(2549) == "routed" and s.pol.mode_of(WAVES) == "stream_all", (s.pol.threshold, s.pol.windows.say())


@pytest.mark.parametrize("seed", range(6))
def test_a_disturbed_first_prompt_does_not_stand_for_good(seed):
    """Everything routed took twice as long in it: the narrower windows of the next prompts say that the wider ones cannot."""
    s = Server("A", seed=seed)
    fine = s.truth
    s.truth = {**fine, "routed": lambda r: 2.0 * fine["routed"](r)}
    s.prompt(12_000)
    s.truth = fine
    for _ in range(4):
        s.prompt(30_000)
    assert [s.pol.mode_of(r) for r in (300, 900, 1500, 2500, 4000)] == ["routed"] * 4 + ["stream_all"], s.pol.windows.say()


# ---- the file ------------------------------------------------------------------------------------------------------------------------------------
def _shelf(tmp_path, key="m/32607+20480MiB/cpu/ext-exl3", links=(20.45, 13.32), ring="peer:36,v100:16"):
    return SL.Shelf(key, links, ring, path=str(tmp_path / "formhp-stream-price.json"))


def test_the_next_start_begins_where_this_one_ended(tmp_path):
    a = Server("A", _shelf(tmp_path))
    assert "nothing learned yet, threshold 1728" in a.said
    a.prompt(100_000)
    assert a.pol.shelf.write() and not a.pol.shelf.write()                  # what was put is written once
    b = Server("A", _shelf(tmp_path, links=(20.1, 13.1)))                  # (the links measured anew)
    assert b.pol.threshold == a.pol.threshold == b.cs.stream_all_min and b.pol.windows.rows() == a.pol.windows.rows() and "measured windows of earlier starts" in b.said
    b.prompt(6204)                                                          # the first prompt: no window from 1 728 to 2 549 rows goes the slow way any more
    assert (0, "stream_all", SL.Windows.cell(2200)) not in b.pol.windows.seen or len(b.pol.windows.seen[(0, "stream_all", SL.Windows.cell(2200))]) == len(a.pol.windows.seen[(0, "stream_all", SL.Windows.cell(2200))])


@pytest.mark.parametrize("other", [dict(key="m/32607+20480MiB/cpu/ext-other"), dict(links=(20.45, 3.2)), dict(links=(20.45,)), dict(ring="")])
def test_another_build_begins_anew_and_leaves_the_first_ones_entry(tmp_path, other):
    a = Server("A", _shelf(tmp_path))
    a.prompt(100_000)
    a.pol.shelf.write()
    b = Server("B", _shelf(tmp_path, **other))
    assert "nothing learned yet" in b.said and not b.pol.windows.seen
    b.prompt(50_000)
    b.pol.shelf.write()
    assert Server("A", _shelf(tmp_path)).pol.threshold == a.pol.threshold
    assert Server("B", _shelf(tmp_path, **other)).pol.windows.rows() == b.pol.windows.rows()


@pytest.mark.parametrize("text", ["", "{", "[1]", '{"m/32607+20480MiB/cpu/ext-exl3": 5}', '{"m/32607+20480MiB/cpu/ext-exl3": [{"links": [20.45, 13.32], "ring": "peer:36,v100:16", "windows": [[0, "routed"]]}]}'])
def test_a_file_that_says_nothing_is_no_harm(tmp_path, text, monkeypatch):
    (tmp_path / "formhp-stream-price.json").write_text(text)
    pol = CS.StreamAllPolicy(6144, emit=lambda line: None)
    monkeypatch.setattr(SL, "shelf_of", lambda boot: _shelf(tmp_path))
    SL.attach(pol, None, windows=True, waves=lambda r: r >= WAVES)
    assert pol.threshold == 1728 and pol.mode_of(900) == "routed"
    pol.shelf.put({"windows": []})
    assert pol.shelf.write() and json.loads((tmp_path / "formhp-stream-price.json").read_text())


def test_switched_off_nothing_is_read_or_kept(tmp_path, monkeypatch):
    monkeypatch.setenv(SL.ENV, "0")
    pol = CS.StreamAllPolicy(6144, emit=lambda line: None)
    assert SL.attach(pol, None, windows=True) == "" and pol.windows is None and pol.shelf is None


# ---- the models that choose by the price of passes -----------------------------------------------------------------------------------------------------
def _start(tmp_path, *passes):
    s = Server("A", _shelf(tmp_path), windows=False)
    s.pol.EXPLORE_COST_FRAC = 1.0                                           # (what it may cost is another rule)
    for n in passes:
        s.piece(n, flat=True)
    s.pol.shelf.write()
    return s


def test_a_width_is_tried_out_once_and_looked_at_once_a_start(tmp_path):
    passes = (300,) * 4 + (500,) * 4 + (900,) * 4
    a = _start(tmp_path, *passes)
    assert a.pol.explore_passes == 6 and sum("price explore pass" in line for line in a.lines) == 6        # two a width, as before
    b = _start(tmp_path, *passes)
    said = [line for line in b.lines if "price explore pass" in line]
    assert "12 measured passes of earlier starts" in b.said and b.pol.explore_passes == len(said) == 3 and all("one looks again" in line for line in said)
    assert [m for _, m in b.ran] == ["stream_all", "routed", "routed", "routed"] * 3                      # one pass a width, and what it said is what the first start knew
    long = Server("A", _shelf(tmp_path), windows=False)
    long.piece(500, prefix=200_000, flat=True)                              # behind a long prefix, never tried there
    assert long.pol.explore_passes == 0


@pytest.mark.parametrize("prefix", [0, 200_000])
def test_two_disturbed_passes_do_not_keep_a_way_out_for_good(tmp_path, prefix):
    """The only two streamed passes of a width stood behind something else and took four times as long. RED before: no later start ever streamed there again."""
    truth = {"routed": lambda r: 90.0 + 0.05 * r, "stream_all": ALONE, "wave": ALONE}                    # (streaming is a good third faster)

    def start(slow=1.0):
        s = Server("A", _shelf(tmp_path), windows=False)
        s.truth, s.pol.EXPLORE_COST_FRAC = {**truth, "stream_all": lambda r: slow * ALONE(r)}, 1.0
        for _ in range(8):
            s.piece(900, prefix=prefix, flat=True)
        s.pol.shelf.write()
        return [m for _, m in s.ran]

    assert start(4.0).count("stream_all") == 2
    second = start()
    assert second[0] == "stream_all" and second.count("stream_all") >= 7, second                          # the look says it, and from then on they stream
    assert start().count("routed") <= 1                                                                    # (and the next start begins there: it looks at the other way once)


def test_a_look_that_is_disturbed_itself_changes_nothing(tmp_path):
    passes = (900,) * 6
    assert _start(tmp_path, *passes).pol.explore_passes == 2
    s = Server("A", _shelf(tmp_path), windows=False)
    s.pol.EXPLORE_COST_FRAC, real = 1.0, s.truth["stream_all"]
    s.truth = {**s.truth, "stream_all": lambda r: 5.0 * real(r)}
    for n in passes:
        s.piece(n, flat=True)
    assert [m for _, m in s.ran] == ["stream_all"] + ["routed"] * 5


def test_a_way_that_lost_with_the_better_cards_is_not_tried(tmp_path):
    """Streaming lost with 900 rows: with 300 it can only lose more."""
    assert _start(tmp_path, *(900,) * 5).pol.explore_passes == 2
    assert _start(tmp_path, *(300,) * 5).pol.explore_passes == 0
    assert _start(tmp_path / "x", *(300,) * 5).pol.explore_passes == 2     # (with an empty file it is tried, as before)
    assert _start(tmp_path / "x", *(900,) * 5).pol.explore_passes == 2     # wider than all it lost with: nobody knows yet


def test_without_a_file_they_choose_as_before(tmp_path):
    """The same passes, the same decisions, line for line."""
    def play(learn):
        s = Server("A", windows=False)
        if not learn:
            s.pol.shelf = None
        rng = np.random.default_rng(3)
        for _ in range(60):
            s.piece(int(rng.choice([300, 500, 900, 1235, 2100, 4400, 7768])), flat=True)
        return s.ran, s.lines, s.pol.threshold

    assert play(True) == play(False) and any("price explore pass" in line for line in play(True)[1])


# ---- the curves -----------------------------------------------------------------------------------------------------------------------------------
def test_a_curve_between_and_beyond_what_was_measured():
    w = SL.Windows()
    for x, y in ((512, 40.0), (1024, 50.0), (2048, 70.0)):
        w.note(0, "routed", x, y, 5)
    w.note(0, "wave", 6000, 120.0, 18)
    assert w.ms(0, "routed", 1536) == pytest.approx(60.0) and w.ms(0, "routed", 300) == 40.0
    slope = w.ms(0, "routed", 3000) - 70.0
    assert 0.0 < slope <= 70.0 * 3000 / 2048 - 70.0 and w.ms(0, "routed", 8000) == pytest.approx(70.0 * 8000 / 2048)       # on along the line, further out at most as much a row
    assert w.ms(0, "wave", 4000) == 120.0 and w.ms(0, "stream_all", 900) is None                        # narrower than any: no more than the narrowest took
    w.note(0, "routed", 4096, 60.0, 5)                                     # faster than a narrower one: noise, the two share their time
    y = [v for _x, v in w.points(0, "routed")]
    assert y == sorted(y) and y[-1] == pytest.approx(65.0)
    for _ in range(2 * SL.KEEP):
        w.note(0, "routed", 512, 20.0, 5)
    assert w.ms(0, "routed", 512) == 20.0 and len(w.seen[(0, "routed", w.cell(512))]) == SL.KEEP and w.ms(0, "routed", 1024) == 40.0       # twice the rows: at most twice the time


def test_who_wins_where_only_one_side_was_measured():
    w = SL.Windows()

    def three(*window):
        for _ in range(SL.SURE):
            w.note(*window)

    three(0, "routed", 1000, 50.0, 5)
    three(0, "stream_all", 2000, 74.0, 5)
    assert w.cheaper(2000, 0, False) is None and w.cheaper(900, 0, False) is None                        # the same by the line, and below nobody knows: the quota
    three(0, "routed", 1500, 56.0, 5)
    assert [w.cheaper(r, 0, False)[0] for r in (300, 1000, 2000)] == ["routed"] * 3                      # it wins where streaming was measured, so it does below
    three(0, "stream_all", 2000, 40.0, 5)
    assert w.cheaper(1500, 0, False)[0] == "stream_all" and w.cheaper(2000, 0, False)[0] == "stream_all"  # (of two passes the shorter counts) cheaper than the narrower routed one: no more below, either
    assert w.cheaper(300, 0, False)[0] == "stream_all" and w.cheaper(300, 0, True) is None


def test_a_look_puts_the_figures_of_narrower_windows_right_and_no_other_pass_does():
    def kept(look):
        w = SL.Windows()
        for c, kind, x, y in ((0, "wave", 3500, 94.0), (0, "wave", 3500, 77.0), (0, "wave", 3500, 96.0), (0, "wave", 5250, 95.0), (1, "wave", 5250, 120.0), (0, "wave", 9000, 130.0), (0, "routed", 3500, 300.0)):
            w.note(c, kind, x, y, 34)
        assert w.ms(0, "wave", 3500) > 78.0
        w.walk(0, [(5883, "wave", 160.0)] + [(5883, "wave", 78.0)] * 5 + [(5883, "wave", None)], look)
        return [r[:4] for r in w.rows()], w.ms(0, "wave", 3500)

    rows, ms = kept("stream_all")
    assert rows == [[0, "routed", 3500.0, 300.0], [0, "wave", 3500.0, 78.0], [0, "wave", 3500.0, 77.0], [0, "wave", 3500.0, 78.0], [0, "wave", 5250.0, 78.0], [0, "wave", 5883.0, 78.0], [0, "wave", 9000.0, 130.0],
                    [1, "wave", 5250.0, 120.0]]
    assert ms <= 78.0
    rows, ms = kept("")
    assert [0, "wave", 3500.0, 94.0] in rows and [0, "wave", 5250.0, 95.0] in rows and ms > 78.0         # a pass is now and then a lucky one, too: a curve that is measured every day needs no such help
    assert kept("routed")[0] == rows


@pytest.mark.parametrize("few", ["routed", "wave"])
def test_a_way_has_no_say_before_three_passes_went_it(few):
    """However many windows a pass has: they all ran beside whatever disturbed it."""
    w, many = SL.Windows(), {"routed": "wave", "wave": "routed"}[few]
    for i in range(SL.SURE):
        assert not w.both() and w.cheaper(5000, 0, True) is None
        w.note(0, many, 5000 + i, 60.0, 34)
        w.note(0, few, 3000 + 900 * i, 90.0, 34)          # (in whatever width: it is the way that is known)
    assert w.both() and w.cheaper(5000, 0, True)[0] == ("stream_all" if few == "routed" else "routed")


#: one width a pass (every block computes all rows). ms a window, measured on the rig; the ranges side by side win from some 4 000 rows on
AT = lambda *points: lambda r: float(np.interp(r, *zip(*points)))  # noqa: E731
TRUTHS["C"] = {"routed": AT((300, 29.0), (995, 37.0), (2200, 41.0), (4000, 80.0), (5250, 91.0), (5883, 104.0), (7693, 118.0)), "stream_all": AT((1500, 60.0), (2500, 62.0)),
               "wave": AT((3500, 77.0), (5250, 78.0), (5883, 85.0), (7693, 100.0))}
#: .. and the first prompts of a start with an empty file
COURSE = (995, 995, 988, 988, 988, 995, 1191, 2168, 2186, 2217, 3500, 5250, 5250, 1502, 2502)


def _disturbed(s, passes, by, wide):
    """The course; the first so many streamed passes in ranges take ``by`` times as long."""
    fine, slow = s.truth, {**s.truth, "wave": lambda r: by * s_wave(r)}
    s_wave = fine["wave"]
    for T in COURSE + (5883,) * wide:
        streamed = sum(m == "stream_all" and t >= WAVES for t, m in s.ran)
        s.truth = slow if streamed < passes else fine
        s.piece(T, flat=True)
    s.truth = fine


@pytest.mark.parametrize("seed", range(6))
def test_one_disturbed_pass_does_not_keep_a_way_out(seed):
    """3 500 rows took 94 ms a window instead of 77, once. It was all that was known of the way, and every later piece of 5 883 rows was routed in 104 where streaming takes 85."""
    s = Server("C", seed=seed)
    _disturbed(s, 1, 94.0 / 77.0, 40)
    went = [m for t, m in s.ran if t == 5883]                # (the first one looks at the routed way, which its line says would win)
    assert went[1:4] == ["stream_all"] * 3 and went.count("routed") == s.pol.looks_again <= 3, (went, s.pol.threshold, s.pol.windows.say())


@pytest.mark.parametrize("by, within", [(94.0 / 77.0, 1), (1.4, 20), (1.6, 40), (2.0, 60), (3.0, 130)])
@pytest.mark.parametrize("seed", range(4))
def test_nor_do_the_first_three_however_disturbed(by, within, seed):
    """Three disturbed ones have their say, and the way is not chosen. There is no limit beyond which it is given up: it is looked at again, later the further it is behind, and one look puts right what the narrower
    windows took."""
    s = Server("C", seed=seed)
    _disturbed(s, 3, by, 0)
    n = len(s.ran)
    for _ in range(within + 40):
        s.piece(5883, flat=True)
    went = [m for _t, m in s.ran[n:]]
    assert went[within:].count("routed") <= 3, (went.index("stream_all"), s.pol.looks_again, s.pol.windows.say())


@pytest.mark.parametrize("disturbed, by, within", [(1, 94.0 / 77.0, 1), (3, 94.0 / 77.0, 1), (3, 1.6, 40), (3, 3.0, 130)])
def test_the_file_does_not_carry_a_disturbed_figure_into_the_next_start(tmp_path, disturbed, by, within):
    """The start ends right behind its disturbed passes. One of them has no say in the next start either; three are looked at again there."""
    a = Server("C", _shelf(tmp_path), seed=4)
    fine, a.truth = a.truth, {**a.truth, "wave": lambda r: by * TRUTHS["C"]["wave"](r)}
    for T in (995, 995, 988, 988, 2168) + (3500, 5250, 5250)[:disturbed]:
        a.piece(T, flat=True)
    a.truth = fine
    assert a.pol.shelf.write()
    b = Server("C", _shelf(tmp_path), seed=5)
    assert f"wave {3500}:" in b.said
    for _ in range(within + 40):
        b.piece(5883, flat=True)
    assert [m for _t, m in b.ran[within:]].count("routed") <= 3, (b.pol.threshold, b.pol.looks_again, b.pol.windows.say())


@pytest.mark.parametrize("lead", [1.12, 1.25, 1.6, 3.0])
@pytest.mark.parametrize("slow", ["routed", "stream_all"])
def test_what_looking_again_costs(slow, lead):
    """The way that really is the slower one is looked at the less often the further it is behind: 0.4 % of the time, never two passes running."""
    fast = lambda r: 20.0 + 0.014 * r  # noqa: E731
    TRUTHS["D"] = {k: (lambda r: lead * fast(r)) if (k == "routed") == (slow == "routed") else fast for k in ("routed", "stream_all", "wave")}
    s = Server("D", seed=2)
    for T in (995,) * 4 + (4000,) * 300:                   # (both ways are known, and well)
        s.piece(T, flat=True)
    n, before = len(s.ran), s.pol.looks_again
    for _ in range(2000):
        s.piece(4000, flat=True)
    went = [i for i, (_t, m) in enumerate(s.ran[n:]) if m == slow]
    assert len(went) == s.pol.looks_again - before >= 2 and all(b - a > 50 for a, b in zip(went, went[1:])), (went, s.pol.looks_again, s.pol.windows.say())
    assert len(went) * (lead - 1.0) / 2000 < 0.0055, went
    # .. and none where it can only lose more: streaming narrower than it was ever measured, routing from the cap on
    before, n = s.pol.looks_again, len(s.ran)
    for _ in range(300):
        s.piece(995 if slow == "stream_all" else 7768, flat=True)
    went = [m for _t, m in s.ran[n:]]
    assert slow not in went[3:] and s.pol.looks_again == before                                          # (the first ones of a new width go by the lines, until both ways are measured there)


def test_the_first_look_comes_at_once_where_only_the_guess_was_against_it():
    """The 422B's file: routing was measured up to 991 rows, and twice as far a line does not go. So 2 168 rows were streamed in 60 ms where routing takes 40. DeepSeek-V4.1's: at 5 883 rows routing loses by its line, too."""
    s = Server("C", seed=3)
    for T, ms in ((302, 29.0), (482, 34.0), (991, 38.0)):
        s.pol.windows.note(0, "routed", T, ms, 34)
    for T, ms in ((1502, 60.0), (2190, 60.0), (2502, 69.0)):
        s.pol.windows.note(0, "stream_all", T, ms, 34)
    assert s.pol.windows.cheaper(2168, 0, False)[0] == "stream_all"
    for _ in range(12):
        s.piece(2168, flat=True)
    assert {m for _t, m in s.ran} == {"routed"} and s.pol.looks_again == 1, (s.ran, s.pol.windows.say())
    d = Server("C", seed=3)
    for T, ms in ((1071, 76.0), (2041, 80.0), (2841, 89.0), (3840, 111.0)):
        d.pol.windows.note(0, "routed", T, ms, 34)
    for T, ms in ((4011, 104.0), (5928, 109.0), (7750, 126.0)):
        d.pol.windows.note(0, "wave", T, ms, 34)
    d.piece(5883, flat=True)
    assert d.ran == [(5883, "stream_all")] and d.pol.looks_again == 0


def test_the_first_window_behind_another_kind_says_nothing():
    w = SL.Windows()
    assert w.walk(0, [(7768, "wave", 900.0), (7768, "wave", 160.0), (7768, "wave", 164.0), (7768, None, 5.0), (2549, "routed", 300.0), (2422, "routed", 66.0), (2295, "stream_all", 200.0), (150, "routed", 9.0),
                      (150, "routed", 9.0), (2041, "stream_all", None)]) == 3
    assert w.rows() == [[0, "routed", 2422.0, 66.0, 1], [0, "wave", 7768.0, 162.0, 2]] or w.rows() == [[0, "routed", 2422.0, 66.0, 1], [0, "wave", 7768.0, 160.0, 2]]


# ---- the limit of the dense layers ------------------------------------------------------------------------------------------------------------------
#: ms of a whole pass's dense layers by its rows, from the logs: the 422B (medians of 11 to 438 passes, 512 in force) and the DeepSeek-V4.1 (starts 36 to 47)
DENSE_422B = {"packed": ((172, 148, 15), (250, 154, 438), (350, 171, 23), (455, 295, 10)), "unpacked": ((575, 216, 14), (770, 229, 8), (1000, 201, 13))}
DENSE_DS41 = {"packed": ((143, 185, 1), (250, 315, 12), (350, 394, 4), (481, 498, 1)), "unpacked": ((891, 291, 1), (1235, 335, 1))}


@pytest.mark.parametrize("data,low,high", [(DENSE_422B, 370, 420), (DENSE_DS41, 144, 184)])
def test_where_the_two_ways_of_the_dense_layers_meet(data, low, high):
    w = SL.Windows()
    for kind, name in ((SL.PACKED, "packed"), (SL.UNPACKED, "unpacked")):
        for x, ms, n in data[name]:
            w.note(0, kind, x, ms / 40, 20 * n)
    assert low <= w.unpack_rows() <= high, w.unpack_rows()
    w.note(0, SL.PACKED, 90, 45.0, 1)                                       # one layer that stood for something: no width of its own
    assert low <= w.unpack_rows() <= high


def test_without_both_ways_the_old_limit_and_a_figure_stands(monkeypatch):
    w = SL.Windows()
    assert w.unpack_rows() is None and SL.settle_unpack(w) is None and X3.unpack_min_rows() == 512
    for x in (143, 250, 481):
        w.note(0, SL.PACKED, x, x / 40.0, 5)
    assert SL.settle_unpack(w) is None and X3.unpack_min_rows() == 512
    for x in (891, 1235):
        w.note(0, SL.UNPACKED, x, 4.4 + 0.0032 * x, 5)
    said = []
    got = SL.settle_unpack(w, said.append)
    assert 150 <= got <= 240 and X3.unpack_min_rows() == got and len(said) == 1 and said[0].startswith(f"EXL3-UNPACK-ROWS 512 -> {got}: ") and "dense_packed 143:3.6" in said[0]
    assert SL.settle_unpack(w, said.append) == got and len(said) == 1
    for raw, want in (("144", 144), ("0", 0), ("-3", 0), ("x", 512), (" ", got)):
        monkeypatch.setenv(X3.ENV_UNPACK_ROWS, raw)
        assert X3.unpack_min_rows() == want
    monkeypatch.setenv(X3.ENV_UNPACK_ROWS, "144")
    X3.MEASURED_ROWS[0] = None
    SL.settle_unpack(w, said.append)
    assert "=144 stands over it" in said[1] and X3.unpack_min_rows() == 144


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("a,b,c,d", [(0.6, 0.0255, 4.4, 0.0032), (2.6, 0.007, 5.0, 0.0005), (1.0, 0.012, 20.0, 0.004)])
def test_the_limit_settles_where_they_meet_and_outlives_the_start(tmp_path, a, b, c, d, tail):
    """What every pass shows of the way it went is enough. ``tail``: a long prompt's last piece walks down through the widths; else every pass has one."""
    rng, true = np.random.default_rng(5), (c - a) / (b - d)
    pol = CS.StreamAllPolicy(6144, emit=lambda line: None)
    pol.learn(SL.Windows(), lambda r: r >= WAVES, _shelf(tmp_path))

    def pass_(T, last=False):
        rows = [min(T, 1 + (BLOCKS - l) * STEP) if last and l >= SOURCE else T for l in range(BLOCKS)][BLOCKS // 2:]
        least = X3.unpack_min_rows()
        pol.note_windows([], 0, [(r, (c + d * r if least and r >= least else a + b * r) * float(rng.uniform(0.95, 1.05)) + (40.0 if rng.random() < 0.05 else 0.0)) for r in rows])

    for T in (300, 480, 900, 200, 1500, 150, 700, 2300):
        pass_(7000, True) if tail and T > 512 else pass_(T)
    assert 0.8 * true <= X3.unpack_min_rows() <= 1.25 * true, (X3.unpack_min_rows(), true, pol.windows.say(SL.DENSE))
    for T in rng.integers(64, 2500, 60).tolist():                            # .. and stays there
        pass_(T)
        assert 0.75 * true <= X3.unpack_min_rows() <= 1.3 * true, (X3.unpack_min_rows(), true)
    want = X3.unpack_min_rows()
    pol.shelf.write()
    X3.MEASURED_ROWS[0] = None
    CS.StreamAllPolicy(6144, emit=lambda line: None).learn(SL.Windows(), None, _shelf(tmp_path))
    assert abs(X3.unpack_min_rows() - want) <= 0.13 * want


@pytest.mark.parametrize("counted", ["calls"], indirect=True)
def test_a_piece_in_ranges_is_settled_once_before_its_first_share(server, counted, caplog):  # noqa: F811
    """The windows of two prefix classes contradict each other, the threshold goes by the first one's: every pass is asked for once, before a card has a share of anything, and stays as it was settled."""
    import torch

    s = server()
    want = s.truth(counted)
    pol = s.policy(1)
    pol.learn(SL.Windows(), lambda rows: rows >= 32, None)
    for c, routed, wave in ((0, 90.0, 30.0), (1, 30.0, 90.0)) * SL.SURE:
        pol.windows.note(c, "routed", s.rows, routed, 18)
        pol.windows.note(c, "wave", s.rows, wave, 18)
    order, begin, assign = [], pol.begin_round, s.pc.assign
    pol.begin_round = lambda *a, **k: order.append("way") or begin(*a, **k)
    s.pc.assign = lambda layer, *a, **k: order.append(layer) or assign(layer, *a, **k)
    pol.note_windows = lambda *a, **k: 0                                    # (the toy's own times are no figures of the rig)
    with caplog.at_level("ERROR"):
        for cls in (0, 1, 0, 1, 1, 2):
            order.clear()
            pol.threshold = 1
            got = s.run(PREFIX[cls])
            assert once(counted()) and torch.equal(got, want) and order[0] == "way" and order.count("way") == 1 and order[1] == 0, (cls, order)
    assert s.modes == ["stream_all", "routed", "stream_all", "routed", "routed", "routed"]      # (nobody has measured class 2: the nearest one speaks for it)
    assert s.host.ways_kept == 0 and "WAY KEPT" not in caplog.text


# ---- the real pass -----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wide_from,kinds", [(1, {"wave"}), (10_000, {"routed"})])
def test_the_clock_knows_the_way_of_every_window(rig_factory, wide_from, kinds):  # noqa: F811
    r, _calls = hyt._hyb_rig(lambda: rig_factory(peer_deadline_s=60.0), True)       # (the first window of a process imports for seconds on a loaded box)
    clk = r.host.prefillclock
    clk.emit = clk.emit_bw = lambda line: None
    r.host.cold_stream.stream_all_min = r.host.peer_cold.stream_all_min = wide_from
    got, dense = [], []
    end = clk.end_window
    clk.end_window = lambda *a, **k: (end(*a, **k), got.extend(clk.windows_ms()), dense.extend(clk.dense_ms()))[0]
    x = ov.tokens(40)
    ov.wavefront(r, ov.make_toy(r), x, r.host.a_rows(40))
    L = r.host.exchange.geometry.layers_per_round
    r.close()
    assert len(got) == L and {(rows, kind) for rows, kind, _ in got} == {(40, k) for k in kinds}, got
    assert all(ms > 0 for *_, ms in got[:-1]) and got[-1][2] is None
    assert dense == [] if kinds == {"wave"} else len(dense) == L - L // 2 and all(rows == 40 and ms > 0 for rows, ms in dense)
