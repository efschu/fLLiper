# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TOOK-PRICE for a model whose plan profile has the table of what its passes took (DeepSeek-V4.1's GGUF kernels): the table and the measured passes ARE the price of a pass of up to 4 096 rows, up as well as down.

A run began with 126 000 tokens in wide pieces and went on in a conversation of 139 000. 3 136 rows were priced at 1 187 MiB, 24 of 26 lent levels stayed on the card, the pass took 1 658 MiB and died with 3 free. The price of
before had followed what the server happened to begin with: a pass of 2 549 rows through the upper half of the blocks, and passes that found their tokens computed. The table of the last starts said 1 860, and was only allowed
to lower a price.

The real price functions, fed with the passes of that run; the real rule of the lent rows, over a card made of numbers. CPU only, plain pytest."""
import itertools
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_lend_rest_1224 as LT  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_pass_price as PP  # noqa: E402
from flliper.srt import formhp_pfpool as pool  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.srt import formhp_short_room as SR  # noqa: E402
from flliper.srt import formhp_vram_rest as rest  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

MIB, ROOM = 1 << 20, cf.TOOK_ROOM // (1 << 20)
TABLE, SEEN = FC.DS41_GGUF_PASS_MISSED, FC.DS41_GGUF_PASSES_SEEN
PROFILE = {"pass_saturates": True, "pass_mib_at_4096": FC.DS41_PASS_MIB_AT_4096, "passes_seen": SEEN, "pass_missed": TABLE}
LEARNED = ("_RATIO", "_PTS", "_SAT_TOP", "_WIDEN", "_WIDEN_PTS", "_WIDEN_WIDE", "_FRESH_ROWS", "_FRESH", "_OUTSIDE", "_OUTSIDE_OOM")
#: (rows, MiB of the pool, MiB beside it) of passes behind 57 000 to 159 000 tokens, and three of a prompt's own first 4 097: what each took
TOOK = ((153, 801, 0), (274, 886, 0), (562, 953, 0), (733, 1075, 0), (896, 1099, 0), (1088, 736, 602), (1452, 816, 80), (2019, 838, 102), (2387, 920, 182), (2749, 962, 182), (2891, 1464, 264), (2975, 1662, 182), (3136, 1496, 162),
        (3189, 1680, 182), (3347, 1740, 82), (3739, 1778, 184), (3917, 1804, 182), (4097, 2318, 270), (4097, 2258, 250), (4097, 2098, 410))
#: .. of a run whose windows had taught it to stream every cold expert from 1 280 rows on, and then from 576
STREAMED = ((600, 1170, 0), (925, 1356, 0), (1049, 1156, 324), (1248, 1196, 204), (1500, 1416, 184), (1956, 1616, 184), (1964, 1680, 224), (2000, 1700, 364), (2522, 1740, 160), (2975, 1762, 262))
#: from how many rows on a pass streams them all here
WAY = {"from": 4097}
lent = LT.card


@pytest.fixture(autouse=True)
def model(monkeypatch):
    """The model's profile, a pass from 4 097 rows on streams every cold expert (:data:`WAY`), and nothing is learned yet."""
    was, kept = P.model_profile(), {n: type(getattr(pool, n))(getattr(pool, n)) for n in LEARNED if hasattr(pool, n)}
    monkeypatch.delenv(cf.TOOK_ENV, raising=False)
    monkeypatch.delenv(PP.ENV, raising=False)
    monkeypatch.setattr(pool, "on", lambda: True)
    monkeypatch.setitem(WAY, "from", 4097)
    monkeypatch.setitem(CS.BOOKED, "from", None)
    monkeypatch.setattr(PP, "_mode", lambda rows, ran: "stream_all" if int(rows) >= WAY["from"] else "routed")
    monkeypatch.setattr(cf, "plan_need_bytes", lambda r: int((300 + 0.45 * r) * MIB))
    monkeypatch.setattr(cf, "ring_bytes", lambda r: min(8, 1 + int(r) // 1024) * 64 * MIB)
    monkeypatch.setattr(cf, "second_group_bytes", lambda *rows: 0)                             # (these passes sent one group ahead: test_formhp_took_second_1229)

    def forget():
        for n in kept:
            getattr(pool, n).clear()
        pool._LEND["rows_max"] = 0
        cf.TOOK.clear(), cf.TOOK_SEED.clear(), cf.SHORT_TOOK.clear()
        cf.SMALL_MEASURED.update(fit=None)
        PP.reset(), rest.reset_for_tests()

    forget()
    P.set_model_profile(dict(PROFILE))
    yield forget
    forget()
    for n, v in kept.items():
        (getattr(pool, n).update if isinstance(v, dict) else getattr(pool, n).extend)(v)
    P.set_model_profile(was or None)


class Run:
    """What a server has learned, and the price of a width by it."""

    def __init__(self):
        self.sample, self.points = None, []

    def passes(self, *took):
        for rows, in_pool, beside in took:
            pool.note_pass(rows, 0, in_pool * MIB)
            pool._LEND["rows_max"] = 0
            pool.note_widen_peak(rows, (in_pool + beside) * MIB, 0)
            PP.note(rows, 0, in_pool * MIB, beside * MIB, 0, mode="stream_all" if rows >= WAY["from"] else "routed")
            cf.note_took(rows, in_pool * MIB, beside * MIB)
            if rows >= cf.MIN_SAMPLE_ROWS:
                self.points.append((rows, in_pool + beside))
                self.sample = (rows, (in_pool + beside) * MIB)
        return self

    def the_long_prompt(self):
        """126 000 tokens: 16 068 rows of all blocks, the rest in wide pieces; 2 549 rows of the upper half; and passes whose tokens were computed by then."""
        self.passes((16068, 4106, 1168))
        pool.note_pass(2549, 0, 776 * MIB)
        pool._LEND["rows_max"] = 0
        pool.note_widen_peak(2549, 1018 * MIB, 0)
        self.points = [(16044, 1), (7810, 1), (7810, 1), (6287, 1)]
        self.sample = (6221, 3011 * MIB)
        return self

    def price(self, rows):
        fit = cf.demand_hull(self.points)
        return cf._effective_raw(int(rows), self.sample, cf.plan_need_bytes, None, cf.ring_bytes, fit) / MIB

    def books(self, rows):
        """.. with the item of its kind, as the hold has it."""
        return cf._net_of_pool(int(self.price(rows) * MIB), int(rows), lambda r: int(self.price(r) * MIB), lambda r: 0) / MIB


def _most(rows):
    return next(m for e, m in TABLE["took"] if rows <= e)


# -------------------------------------------------------------------------------------------------------------------------------------------------- the run that died
def test_the_run_that_died_and_what_its_pass_costs_now(monkeypatch):
    """Counter-check: without the table the same passes make 3 136 rows cheaper than the 1 658 MiB it had taken when it died, and 733 rows cost 348 MiB."""
    r = Run().the_long_prompt()
    with monkeypatch.context() as m:
        m.setattr(cf, "seen_took", lambda: ())
        assert r.price(3136) < 1658 and r.price(733) == pytest.approx(256 + 1.25 * 0.1 * 733, abs=1), "the fault"
    assert r.price(3136) >= 1902 + ROOM and r.price(733) == 1075 + ROOM and r.price(2891) == 1844 + ROOM


@pytest.mark.parametrize("last", (False, True), ids=("the first start of a machine", "eight starts before it"))
def test_every_width_has_its_place_behind_the_lent_rows(lent, monkeypatch, last):
    """26 levels lent, 1 093 MiB free, nothing learned but by the long prompt: what the pass is booked at comes back, what it takes is there, and 400 MiB stay free beside the most a pass of its width took. The prices of before
    leave 3 136 rows short of memory."""
    level, free, up = 286.0, 1093.0, 26
    z = lent(post=9000.0).z
    z.level_bytes, z.arena.rows_on = int(level * MIB), z.k_boot + up
    assert z.lent_levels() == up
    monkeypatch.setattr(LR, "driver_free_mib", lambda: free)
    monkeypatch.setattr(LR, "_beside_a_pass_mib", lambda: 0.0)
    if last:
        cf.TOOK_SEED.update({3584: [7, 1596 * MIB, 0, 340 * MIB, 1860 * MIB], 4096: [4, 1716 * MIB, 0, 342 * MIB, 1980 * MIB], 1280: [32, 806 * MIB, 0, 602 * MIB, 1338 * MIB]})
    r = Run().the_long_prompt()

    def left(rows):
        need = r.books(rows)
        ask = SR.Ask(rows, need, need, 0.0, 400.0) if rows < cf.MIN_SAMPLE_ROWS else None
        return free + (up - z.keep_levels(need, 0.0, ask)) * level, need

    for rows in (274, 733, 1000, 2000, 3000, 3136, 3600, 4090, 4097):
        room, need = left(rows)
        most = max([p + b for n, p, b in TOOK if n == rows] + [_most(rows) if rows <= 4096 else 0])
        assert need >= most and room - most >= 400.0, (rows, room, need, most)
        assert room - need < 400.0 + level, "and not a level more than that goes back"
    with monkeypatch.context() as m:
        m.setattr(cf, "seen_took", lambda: ())
        room, _need = left(3136)
        assert room - 1860.0 < 400.0, "the fault"


# -------------------------------------------------------------------------------------------------------------------------------------------------- the rule
def _rises(r):
    edges = {e + d for e in (*cf.TOOK_EDGES, cf.SHORT_ROWS, 5003, 5999, 7840, 8150, 8192, 12446, 14640, 15686, 16068, 16300) for d in (-1, 0, 1, 2)}
    rows = sorted({*range(1, 16385, 13), *edges, 16384})
    at = [r.books(n) for n in rows]
    assert at == sorted(at), [(n, a, m, b) for n, a, m, b in zip(rows, at, rows[1:], at[1:]) if b < a][:6]


def _begins():
    small, wide = [p for p in TOOK if p[0] < 1000], [p for p in TOOK if p[0] > 4096]
    return {"nothing yet": lambda: Run(), "a long prompt": lambda: Run().the_long_prompt(), "short questions": lambda: Run().passes(*small), "wide ones": lambda: Run().passes(*wide), "all": lambda: Run().passes(*TOOK),
            "the long prompt, then all": lambda: Run().the_long_prompt().passes(*TOOK), "all, then the long prompt": lambda: Run().passes(*TOOK).the_long_prompt()}


@pytest.mark.parametrize("begin", list(_begins()))
def test_more_rows_never_cost_less(begin):
    _rises(_begins()[begin]())


@pytest.mark.parametrize("edge", (576, 1280, 2816, 3072))
def test_a_pass_that_streams_every_expert_costs_what_such_passes_took(edge):
    """From how many rows on that is, the server learns while it runs. MUTANT (one table for both ways): 2 000 rows were booked at 1 402 MiB and took 2 064."""
    WAY["from"] = edge
    for r in (Run(), Run().the_long_prompt(), Run().passes(*TOOK)):
        for rows, p, b in STREAMED:
            assert rows < edge or r.books(rows) >= p + b + ROOM, (rows, r.books(rows))
        _rises(r)
    WAY["from"] = 4097
    assert Run().price(2000) == 1338 + ROOM and Run().price(2815) == 1338 + ROOM and Run().price(2816) == 1844 + ROOM, "and from 2 816 rows on a pass runs in two ranges, whichever way it goes"


class _Windows:
    """The measured windows (formhp_stream_learn), as far as a round asks them: streaming all is the cheaper way."""

    def both(self):
        return True

    def cheaper(self, T, c, waves):
        return "stream_all", 1.4

    def look_every(self, *a):
        return None, False, 0


def _policy(threshold, windows=None):
    p = CS.StreamAllPolicy(6144, explore=False, emit=lambda line: None)
    p.threshold, p.windows, target = threshold, windows, NS(stream_all_min=0)
    p.add_target(target)
    return p, target


def test_no_round_streams_every_expert_that_was_not_booked_for_it(monkeypatch):
    """The threshold may move between the decision and the pass, and the windows may say otherwise for this one. MUTANT (the round asks nobody): 1 402 MiB booked, up to 2 064 taken."""
    p, target = _policy(2816)
    monkeypatch.setattr(CS, "ACTIVE_POLICY", [p])
    fit = cf.ChunkFit(16384, 64)
    fit._book_way()
    assert CS.BOOKED["from"] == 2816
    p.threshold = 1280
    assert p.begin_round(2000, 0) == "routed" and target.stream_all_min == 2001 and p.blocked["not_booked"] == 1
    assert p.begin_round(2816, 0) == "stream_all" and target.stream_all_min <= 2816
    fit._book_way(anew=False)
    assert p.begin_round(2000, 0) == "routed", "the price of an earlier decision"
    fit._book_way()
    assert p.begin_round(2000, 0) == "stream_all" and p.begin_round(1279, 0) == "routed", "the next one is booked by what has been learned"
    p.threshold = 2816
    fit.short_rest(300, 300)
    p.threshold = 256
    assert p.begin_round(300, 0) == "routed" and p.begin_round(2816, 0) == "stream_all", "a pass without a decision is booked by the threshold it was reckoned at"
    p, target = _policy(2816, _Windows())
    monkeypatch.setattr(CS, "ACTIVE_POLICY", [p])
    fit._book_way()
    assert p.begin_round(2000, 0) == "routed" and target.stream_all_min == 2816 and p.blocked["not_booked"] == 1, "the threshold says so, too: it stands"
    CS.BOOKED["from"] = None
    assert p.begin_round(2000, 0) == "stream_all" and target.stream_all_min == 2000, "counter-check: the windows want it"


def test_a_model_without_the_table_goes_its_way_as_before(monkeypatch):
    p, _target = _policy(1280)
    monkeypatch.setattr(CS, "ACTIVE_POLICY", [p])
    P.set_model_profile({"pass_over_mib": 60.0})
    CS.BOOKED["from"] = 5000
    fit = cf.ChunkFit(16384, 64)
    fit._book_way()
    assert CS.BOOKED["from"] is None and p.begin_round(2000, 0) == "stream_all"
    P.set_model_profile(dict(PROFILE))
    monkeypatch.setattr(CS, "ACTIVE_POLICY", [None])
    fit._book_way()
    assert CS.BOOKED["from"] is None


def test_whatever_a_server_begins_with_every_price_covers_what_such_passes_took(model):
    """The same passes in every order of their kinds, the price looked at in front of each."""
    kinds = {"the long prompt": None, "short": TOOK[:5], "narrow": TOOK[5:10], "wide": TOOK[10:17], "above": TOOK[17:]}
    ends = set()
    for order in itertools.permutations(kinds):
        model()
        r = Run()
        for kind in order:
            for rows, p, b in TOOK:
                assert r.books(rows) >= p + b, (order, kind, rows, r.books(rows))
            r = r.the_long_prompt() if kinds[kind] is None else r.passes(*kinds[kind])
        ends.add(tuple(r.price(n) for n in (100, 700, 1000, 2000, 3136, 4096)))
    assert len(ends) == 1, "and in the end it does not matter which came first"


def test_what_a_pass_took_is_its_price_from_then_on_up_as_well_as_down():
    """More than the table: the next one of its width and every wider one, at once. MUTANT (the last starts' figures are forgotten with it, as for the other models): 4 000 rows fall back to the table."""
    cf.TOOK_SEED.update({3584: [7, 1800 * MIB, 0, 340 * MIB, 2100 * MIB], 4096: [4, 2600 * MIB, 0, 300 * MIB, 2800 * MIB]})
    r = Run()
    assert r.price(3136) == 2100 + ROOM and r.price(4000) == 2800 + ROOM, "the last starts say more than the table"
    cf.note_took(3136, 2500 * MIB, 200 * MIB, (3136, 2164 * MIB))
    assert r.price(3136) == 2700 + ROOM and r.price(4000) == 2800 + ROOM and r.price(5000) >= 2800 + ROOM and r.price(16384) >= 2800 + ROOM
    assert r.price(2500) == 1338 + ROOM, "a narrower one is what it was: from some 2 900 rows on a pass is another kind"


def test_cheap_passes_do_not_take_the_price_down():
    r = Run().passes((3200, 1100, 100), (3300, 1120, 90), (3400, 1080, 120), (300, 200, 0), (310, 200, 0), (320, 200, 0))
    assert r.price(3136) == r.price(3500) == 1902 + ROOM and r.price(300) == 923 + ROOM


def test_a_kept_pool_pays_no_more_than_leaves_what_a_pass_takes_beside_one(monkeypatch):
    """The dearest pass took 736 in its pool and 602 beside it, another one 1 166 in its pool. MUTANT (the largest pool goes off the dearest pass): 236 MiB would be booked for a pass that may take 602."""
    Run().passes((1088, 736, 602), (1100, 1166, 0), (1200, 800, 80))
    assert cf.took_pool_bytes(1090) == (1338 - 602) * MIB
    monkeypatch.setattr(pool, "kept_credit", lambda rows: 5000 * MIB)
    assert cf.measured_price_bytes(1090) - cf._pool_credit(1090) == (602 + ROOM) * MIB


# -------------------------------------------------------------------------------------------------------------------------------------------------- whose it is
def test_the_table_is_the_models_and_of_the_kernels_it_was_seen_with():
    for took, streamed in ((TABLE["took"], TABLE["streamed"]), (FC.DS41_EXL3_TOOK["took"], FC.DS41_EXL3_TOOK["streamed"])):
        _a_table(took, streamed)
    assert all(p + b <= _most(n) for n, p, b in TOOK if n <= 4096)
    assert FC.ds41_pass_missed(SEEN) == {"pass_missed": TABLE} and FC.ds41_pass_missed(FC.DS41_PASSES_SEEN) == {"passes_took": FC.DS41_EXL3_TOOK}


def _a_table(took, streamed):
    for t in (took, streamed):
        assert [e for e, _m in t] == sorted({e for e, _m in t}) and t[-1][0] == cf.TOOK_EDGES[-1] and [m for _e, m in t] == sorted(m for _e, m in t)
    assert all(cf._up_to(streamed, n) >= cf._up_to(took, n) for n in range(65, 4097)), "who streams all takes no less"


@pytest.mark.parametrize("begin", list(_begins()))
def test_the_other_kernels_have_a_table_too_and_keep_their_measured_rest(begin):
    """EXL3's: up as well as down, no width cheaper than a narrower one, no price under what such a pass took, whatever the run began with -- in the first start of a machine as well."""
    P.set_model_profile({"pass_saturates": True, "pass_mib_at_4096": FC.DS41_PASS_MIB_AT_4096, "passes_seen": FC.DS41_PASSES_SEEN, **FC.ds41_pass_missed(FC.DS41_PASSES_SEEN)})
    assert rest.missed() is None and rest.pass_rest_mib() == rest.no_second_try_mib() + rest.PASS_OVER_MIB
    for edge in (2033, 3072, 4097):
        WAY["from"] = edge
        r = _begins()[begin]()
        _rises(r)
        for rows, took in ((123, 927), (271, 1091), (587, 1182), (922, 1480), (2446, 1260), (3006, 1442), (3474, 1466), (4096, 1638)) + (FC.DS41_PASSES_SEEN[:3] if edge == 2033 else ()):
            assert r.price(rows) >= took, (edge, rows)
    cf.note_took(2500, 1900 * MIB, 0)
    assert r.price(2500) == max(1900, 1480) + ROOM and r.price(3000) >= 1900 + ROOM


def test_the_older_chain_has_its_calls_on_top(monkeypatch, tmp_path):
    """It serves where a card has not passed GGUF-TILES' self-test, and takes its rooms out of the pass. MUTANT (EXL3's table as it is): 1 986 rows are booked at 1 544 MiB and took 1 958."""
    import types

    from flliper.srt import formhp_model_geometry as fmg

    monkeypatch.setattr(fmg, "from_checkpoint", lambda d: types.SimpleNamespace(hidden=5120, moe_intermediate=1536, top_k=6))
    chain = tuple((r, m + 1.0) for r, m in FC.DS41_PASSES_SEEN)
    took = FC.ds41_took(str(tmp_path), chain)["passes_took"]
    _a_table(took["took"], took["streamed"])
    P.set_model_profile({"pass_saturates": True, "passes_seen": chain, "passes_took": took})
    r = Run()
    for rows, most in ((1000, 1795), (1366, 1678), (1728, 1692), (1986, 1958)):
        assert r.price(rows) >= most, rows
    assert FC.ds41_took(str(tmp_path), FC.DS41_PASSES_SEEN) == {"passes_took": FC.DS41_EXL3_TOOK} and FC.ds41_took(str(tmp_path), SEEN) == {"pass_missed": TABLE}
    monkeypatch.setattr(fmg, "from_checkpoint", lambda d: 1 / 0)
    assert FC.ds41_took(str(tmp_path), chain) == {}


def test_every_other_model_keeps_its_prices_to_the_byte():
    for prof in ({**PROFILE, "pass_missed": None}, {"pass_over_mib": 60.0}, {**PROFILE, "pass_missed": {k: v for k, v in TABLE.items() if k != "took"}}):
        P.set_model_profile(prof)
        r = Run().the_long_prompt().passes(*TOOK[:12])
        fit = cf.demand_hull(r.points)
        for n in (64, 65, 700, 1024, 3136, 4096, 4097, 9000, 16384):
            assert cf.measured_price_bytes(n) is None
            before = cf._effective_before(n, r.sample, cf.plan_need_bytes, None, cf.ring_bytes, fit)
            assert int(r.price(n) * MIB) == PP.price(n, before)
        cf.TOOK_SEED.update({3584: [7, MIB, 0, 0, MIB]})
        cf.note_took(3136, 900 * MIB, 0, (3136, 800 * MIB))
        assert not cf.TOOK_SEED


def test_the_switch_puts_the_prices_of_before_back_in_the_running_server(monkeypatch):
    r = Run().the_long_prompt()
    now = r.price(3136)
    monkeypatch.setenv(cf.TOOK_ENV, "0")
    assert cf.measured_price_bytes(3136) is None and r.price(3136) < 1658 < now
    monkeypatch.setenv(cf.TOOK_ENV, "1")
    assert r.price(3136) == now


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
