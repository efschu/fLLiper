# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PASS-PRICE: a wide pass of a prompt costs what the passes of the run took that streamed every cold expert into a pool of their own.

The figures are the 422B's own, half an hour of long conversations: rows, MiB of the pass pool behind the pass, MiB beside it, MiB of it that were the prompt's keys and values, and how the pass ran. The
pool's end of a pass, the threshold between the two kinds of pass, the price's memo and the search for the width are the server's."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import statistics

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pass_price as P
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_plan as FP
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB = 1 << 20
#: every pass of 1 000 rows and more that began a pool of its own, in their order ("S" = it streamed everything, "r" = what its rows asked for)
EVENING = [(1024, 1370, 0, 41, "S"), (4096, 2560, 314, 25, "S"), (1070, 870, 0, 236, "r"), (1937, 2196, 32, 244, "S"), (1040, 850, 0, 239, "r"), (2094, 2316, 84, 250, "S"), (2540, 2458, 114, 259, "S"),
           (2526, 2480, 116, 268, "S"), (3091, 2554, 172, 267, "S"), (2514, 2520, 114, 273, "S"), (1848, 2254, 32, 270, "S"), (3709, 2516, 254, 50, "S"), (4300, 2580, 300, 60, "S"),
           (5018, 2804, 430, 86, "S"), (3082, 2436, 160, 92, "S"), (2441, 2318, 116, 100, "S"), (1704, 856, 0, 96, "r"), (3035, 2394, 152, 105, "S"), (3779, 2558, 252, 119, "S"), (3229, 2496, 196, 121, "S"),
           (1093, 752, 0, 114, "r"), (3399, 2498, 194, 129, "S"), (3660, 2578, 212, 133, "S"), (3374, 2516, 214, 147, "S"), (3914, 2618, 272, 160, "S"), (1033, 772, 0, 153, "r"), (3138, 2496, 172, 163, "S"),
           (2396, 2320, 74, 168, "S"), (2035, 978, 30, 167, "r"), (2840, 2454, 156, 171, "S"), (2669, 2422, 134, 190, "S"), (2437, 2338, 136, 190, "S"), (3138, 2702, 190, 273, "S"), (1946, 2236, 52, 200, "S"),
           (2278, 2356, 102, 206, "S"), (2310, 2416, 122, 215, "S")]
SAYS = {"S": "stream_all", "r": "routed"}


@pytest.fixture(autouse=True)
def model(monkeypatch):
    """The 422B's plan profile, the policy of the two kinds of pass (from 1 792 rows on everything is streamed), nothing learned."""
    monkeypatch.delenv(P.ENV, raising=False)
    for name in P.RING:
        monkeypatch.setenv(name, "96")                                                                  # the ring of its starts
    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True})
    policy = CS.StreamAllPolicy(6144, priced=False, explore=False, emit=lambda line: None)
    policy.threshold = 1792
    monkeypatch.setattr(CS, "ACTIVE_POLICY", [policy])
    monkeypatch.setattr(CS, "ROUND", {"mode": None, "T": 0})
    P.reset()
    yield policy
    P.reset()


def took(p):
    return p[1] + p[2] - p[3]


def run(*passes):
    for rows, pool, beside, cells, kind in passes:
        P.note(rows, 0, pool * MIB, beside * MIB, cells * MIB, mode=SAYS[kind])


def of(rows, before=1 << 40):
    return P.price(rows, before) / MIB


# -- the evening, each pass priced before it ran --------------------------------------------------------------------------------------------------------------------------------------------------------
def test_each_pass_of_the_evening_is_priced_by_those_before_it():
    over = []
    for p in EVENING:
        if p[4] == "S" and P.line() is not None:
            over.append(of(p[0]) - took(p))
        run(p)
    assert len(over) == 29 and min(over) > -100.0, "a pass took a tenth of the plan's gigabyte more than its price"
    assert 0.0 < statistics.median(over[4:]) < 130.0
    ln = P.line()
    assert ln.known and 0.30 < ln.per < 0.36 and (ln.low, ln.widest) == (1848, 5018)                 # not through the warm-up's 1 024 rows, and through none that streamed what they asked for
    assert sum(P.PASSES.count(q) for q in set(P.PASSES)) == sum(p[4] == "S" for p in EVENING)


def test_narrow_passes_do_not_make_the_wide_ones_dear():
    """With the price before, 4 000 rows cost 0.6 to 0.7 MiB a row more than 2 500 as soon as only narrow passes had run for a while."""
    run(*EVENING[:2], *[p for p in EVENING if p[4] == "S" and p[0] < 2700] * 2)
    assert 2700 < of(4000) < 3050 and (of(4000) - of(2500)) / 1500 < 0.45


def test_a_dear_pass_raises_every_width_and_cheap_ones_bring_it_down_again():
    run(*EVENING)
    was = {r: of(r) for r in (2000, 3000, 5000)}
    run((5093, 3190, 374, 127, "S"))                                                                    # another run's: 5 093 rows that went as ONE range
    assert of(5093) >= 3437 and all(of(r) > was[r] + 100 for r in was)
    run(*[p for p in EVENING if p[4] == "S" and p[0] < 3000][-P.NEWEST:])                               # no wide one has run since, and yet the wide ones cost what they did
    assert all(abs(of(r) - was[r]) < 60 for r in was) and of(5093) < 3437 - 100


# -- the edges ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_price_never_falls_with_the_rows():
    """The search halves its way through the widths. ``before`` as the price before behaves: 832 MiB for a row, a steep line behind the narrow passes."""
    before = lambda r: int((832 + 0.9 * r) * MIB)  # noqa: E731
    for n in range(len(EVENING) + 1):
        P.reset()
        run(*EVENING[:n])
        got = [P.price(r, before(r)) for r in range(64, 9000, 37)]
        assert all(b >= a for a, b in zip(got, got[1:])), n


def test_before_the_passes_say_a_slope_a_width_costs_the_next_wider_pass():
    assert P.line() is None and P.price(3000, 77) == 77                                                 # nothing ran: as before
    run((4096, 2560, 314, 25, "S"))
    assert of(3000) == of(4096) == 2849 and of(5096) == pytest.approx(2849 + 1000 * P.START_SLOPE)
    run((5888, 3208, 526, 256, "S"), (1024, 1352, 0, 41, "S"))                                          # through these three a line would say 1 723 MiB at 1 949 rows; that run's pass took 2 122
    assert not P.line().known and of(1949) == 2849 and of(4200) == 3478
    assert P.price(3000, 2000 * MIB) == 2000 * MIB                                                      # a price before that is less stands


def test_below_the_passes_a_line_runs_through_a_width_costs_what_the_narrowest_of_them_does():
    """Only wide passes have run: nothing says how much less a narrow one takes."""
    run((3900, 2600, 200, 0, "S"), (5000, 2850, 330, 0, "S"), (6300, 3100, 520, 0, "S"))
    ln = P.line()
    assert ln.known and (ln.low, ln.widest) == (3900, 6300)
    assert of(2000) == of(3000) == of(3899) == 2800 and of(4400) == pytest.approx(ln.high + ln.per * 4400, abs=1)
    run((1024, 1370, 0, 41, "S"))                                                                       # far below them, and no line goes through it: it says what 1 024 rows take, no more
    assert of(1000) == 1329 and of(1100) == 2800


def test_beyond_the_reach_of_the_passes_the_line_goes_on_steeply():
    run(*EVENING)
    ln, edge = P.line(), int(P.REACH * 5018)
    assert of(edge) == pytest.approx(ln.high + ln.per * edge, abs=1)
    assert of(edge + 1000) == pytest.approx(of(edge) + 1000 * P.START_SLOPE, abs=2)
    assert P.price(edge + 1000, 1) >= P.price(edge, 1)                                                  # and never less than at the edge, whatever the price before says


def test_a_pass_in_ranges_above_the_scheduler_s_size_lies_on_the_line(monkeypatch):
    """ds41-1228: its ranges are no longer than theirs, so its rows take what theirs took -- never less than the line, never the start's slope. Not before passes near that size are on the line."""
    from flliper.srt import formhp_piece as PIECE

    seen = [(3840, 2948), (5244, 3194), (5890, 3436), (6994, 3782), (7768, 3916), (8130, 4004)]
    run(*[(r, m, 0, 0, "S") for r, m in seen])
    ln, before = P.line(), 30000 * MIB
    steep = P.price(16384, before) / MIB
    try:
        monkeypatch.setitem(PIECE.STATE, "base", 8192)
        got = [P.price(r, before) / MIB for r in range(4096, 16385, 128)]
        assert got == sorted(got) and got[-1] == pytest.approx(ln.high + ln.per * 16384, abs=1) and steep > got[-1] + 1000
        assert P.price(12288, before) / MIB == pytest.approx(ln.high + ln.per * 12288, abs=1) and P.price(12288, 1) == P.price(12288, before)
        P.reset()
        run(*[(r, m, 0, 0, "S") for r, m in ((2033, 2510), (2993, 2532), (3990, 2880))])                # nothing near the scheduler's size has run: as before
        assert P.price(12288, before) / MIB == pytest.approx(P.mib(int(P.REACH * 3990)) + P.START_SLOPE * (12288 - P.REACH * 3990), abs=2)
    finally:
        PIECE.reset()


def test_widths_that_stream_what_they_ask_for_keep_their_price(model):
    run(*EVENING)
    assert P.price(1500, 900 * MIB) == 900 * MIB and of(1500) < 2300                                    # the old price, at most what a pass that streams everything takes
    assert P.price(1900, 900 * MIB) / MIB > 2000                                                        # where everything is streamed the passes' line counts, though the old price was less
    model.threshold = 2600
    assert P.price(2500, 900 * MIB) == 900 * MIB


def test_a_pass_in_a_pool_that_stands_or_of_the_other_kind_says_nothing():
    assert not P.note(3000, 2400 * MIB, 3158 * MIB, 0, 0, mode="stream_all")                            # the pool was cut for another one, and the prompt's cells came into it
    assert not P.note(3000, 0, 900 * MIB, 0, 0, mode="routed") and not P.note(0, 0, 900 * MIB, 0, 0, mode="stream_all")
    assert not P.note(3000, 0, 2400 * MIB, 0, 0) and P.line() is None                                   # nobody knows how it ran
    CS.ROUND.update(mode="stream_all", T=3000)
    assert P.note(3000, 0, 2400 * MIB, 150 * MIB, 100 * MIB) and list(P.PASSES) == [(3000, 2450.0)]


# -- where the server makes and reads it -------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def pool(monkeypatch):
    names = ("_RATIO", "_PTS", "_SAT_TOP", "_FRESH", "_FRESH_ROWS", "_WIDEN", "_WIDEN_PTS", "_WIDEN_WIDE", "_OUTSIDE", "_OUT_FORM", "_OUT_FORM_CLEAN", "_LASTPASS", "_BOOT_SEED", "_LEND")
    keep = {n: (list(getattr(PP, n)) if isinstance(getattr(PP, n), list) else dict(getattr(PP, n))) for n in names if hasattr(PP, n)}
    for n in keep:
        if n not in ("_LASTPASS", "_LEND", "_BOOT_SEED"):
            getattr(PP, n).clear()
    PP._LEND["rows_max"] = 0
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "pass_peak_reserved", lambda i: None)
    yield PP
    for n, v in keep.items():
        o = getattr(PP, n)
        o.clear()
        (o.extend if isinstance(o, list) else o.update)(v)


def ends(rows, before, after, beside, cells, kind="S"):
    """A pass as the runtime, ``pass_scope`` and the next decision tell it."""
    CS.ROUND.update(mode=SAYS[kind], T=rows)
    PP.note_pass(rows, before * MIB, (after - cells) * MIB)
    PP._LASTPASS.update(id=int(PP._LASTPASS["id"]) + 1, res_start=16000 * MIB, pool_start=before * MIB, pool_after=after * MIB, own_peak=0, rows=rows, emptied=0, cache_start=0, creep=0, ctx_end=rows,
                        dropped=0, pass_ms=2500)
    PP.note_outside((16000 + after - before + beside + 256) * MIB, 256 * MIB, staged=cells * MIB)


def test_the_end_of_a_pass_teaches_it(pool, caplog):
    caplog.set_level("INFO")
    for rows, after, beside, cells, kind in EVENING:
        ends(rows, 0, after, beside, cells, kind)
        ends(rows, after, after + 700, beside, 0, kind)                                                 # the prompt's next piece, in the pool that stands
    assert [tuple(p) for p in P.PASSES] == [(p[0], float(took(p))) for p in EVENING if p[4] == "S"]
    assert f"{P.MARK} a pass that streams every cold expert and begins a pool of its own: no slope yet, the widest 1024 rows" in caplog.text and " a row between 1848 and 5018 rows" in caplog.text


def _fit(sample=(3138, 2874 * MIB)):
    f = CF.ChunkFit(6144, 1)
    f.sample = sample
    return f


def _width(fit, free, cells):
    """The widest pass at ``free`` MiB with the plan's gigabyte off, ``cells`` MiB of the prompt's keys and values priced beside it."""
    raw = fit._need_fn(None).raw
    return CF.fit_rows(6144, (free - 1024 + CF.plan_line_mib()) * MIB, 1, fit.sample, need=lambda r: raw(r) + cells * MIB)


def test_the_width_a_long_prompt_is_read_in(pool, monkeypatch):
    """16 396 rows with 3 899 MiB to have went in pieces of 2 310 rows, 32 624 rows with 4 268 MiB in pieces of 3 248."""
    for rows, after, beside, cells, kind in EVENING:
        ends(rows, 0, after, beside, cells, kind)
    assert 3100 <= _width(_fit(), 3899, 215) <= 3500 and 4000 <= _width(_fit(), 4268, 230) <= 4600
    rows = _width(_fit(), 4268, 230)
    assert P.mib(rows) + 230 <= 4268 - 1024 < P.mib(rows + 8) + 230                                     # it is the passes' line that says so, and the gigabyte stays free
    monkeypatch.setenv(P.ENV, "0")
    assert _width(_fit(), 3899, 215) < 3000


def test_the_memo_hears_of_a_new_pass_of_a_new_threshold_and_of_the_switch(pool, model, monkeypatch):
    """Nothing else that its key holds changes here."""
    monkeypatch.setattr(CF, "_effective_before", lambda r, *a, **k: 500 * MIB)
    f = _fit()
    now = lambda: f._need_fn(None).raw(3000) // MIB  # noqa: E731
    assert now() == 500
    run(*[p for p in EVENING if p[4] == "S"][:9])
    a = now()
    assert a == P.price(3000, 500 * MIB) // MIB > 2300
    run((3000, 2900, 300, 0, "S"))
    b = now()
    assert b == P.price(3000, 500 * MIB) // MIB > a + 100
    model.threshold = 3500                                                                              # such a pass streams what it asks for from now on: the price before
    assert now() == 500
    model.threshold = 1792
    assert now() == b
    monkeypatch.setenv(P.ENV, "0")
    assert now() == 500


def test_switched_off_or_another_model_everything_is_as_before(pool, monkeypatch):
    for rows, after, beside, cells, kind in EVENING:
        ends(rows, 0, after, beside, cells, kind)
    f, widths = _fit(), (64, 1000, 1792, 2500, 4096, 5000)
    now = [f._need_fn(None).raw(r) for r in widths]
    before = [f._need_fn(None).before(r) for r in widths]
    assert now != before and "pass-price=" in P.words(3248, before[3])
    for off in ("switch", "model"):
        with monkeypatch.context() as m:
            m.setenv(P.ENV, "0") if off == "switch" else m.setattr(FP, "model_profile", lambda: {})
            assert [f._need_fn(None).raw(r) for r in widths] == before, off
            assert P.words(3248) == ""


def test_the_layer_window_reads_the_price_it_was_made_for(pool, monkeypatch):
    """Its transient a row is worked out from the price of one sample: a lower price there would let it plan windows nobody measured (one such window was an OOM of the 5090)."""
    for rows, after, beside, cells, kind in EVENING:
        ends(rows, 0, after, beside, cells, kind)
    f = _fit()
    now = f._wf_transient_per_range_row(5018, 2970, 3200 * MIB)
    monkeypatch.setenv(P.ENV, "0")
    assert now == f._wf_transient_per_range_row(5018, 2970, 3200 * MIB)
    import inspect

    assert 'getattr(need, "before", ' in inspect.getsource(CF.ChunkFit._virtual_window)


def test_it_is_turned_in_the_running_server():
    from flliper.srt import formhp_pf2b_switches as SW

    assert P.ENV in SW.NAMES


# -- the switches that change what a pass holds ---------------------------------------------------------------------------------------------------------------------------------------------------------
#: passes as they are with all of them on: the ring once, a row's streams once, the packed rows of one window
LIGHT = [(4096, 1660, 310, 25, "S"), (2100, 1500, 80, 60, "S"), (3000, 1580, 150, 60, "S"), (5000, 1790, 420, 60, "S"), (2600, 1540, 120, 60, "S")]


def test_the_first_width_of_a_start_knows_nothing_of_the_start_before(model):
    run(*LIGHT)
    assert of(3000) < 1800
    P.reset()                                                                                           # (a new process: the passes live in it and nowhere else)
    assert P.price(3000, 1234 * MIB) == 1234 * MIB and P.price(9000, 77 * MIB) == 77 * MIB
    import inspect

    assert not any(w in inspect.getsource(P) for w in ("open(", "json", "pickle"))


@pytest.mark.parametrize("name", P.WAYS)
def test_a_turned_switch_is_priced_by_the_passes_that_ran_that_way(monkeypatch, name):
    run(*LIGHT)
    light = of(3000)
    assert light < 1800
    monkeypatch.setenv(name, "0")
    dear = P.DEAR[0] + P.DEAR[1] * 3000
    assert of(3000, before=500 * MIB) == pytest.approx(dear, abs=1)                                     # nobody ran this way: never what the light passes took, nor the price they made
    assert of(3000, before=9000 * MIB) == 9000
    run((3000, 2500, 150, 100, "S"))
    assert of(3000) == pytest.approx(2550, abs=1)                                                       # one did
    monkeypatch.delenv(name)
    assert of(3000) == light and len(P.PASSES) == len(LIGHT)                                            # turned back: as if nothing had been
    monkeypatch.setenv(name, "0")
    assert of(3000) == pytest.approx(2550, abs=1)


def test_no_pass_of_the_eight_starts_went_beyond_the_dear_line():
    assert all(took(p) <= P.DEAR[0] + P.DEAR[1] * p[0] for p in EVENING)


def test_a_pass_that_was_turned_on_its_way_says_nothing(monkeypatch):
    run(*LIGHT)
    of(3000)
    monkeypatch.setenv(P.WAYS[0], "0")                                                                  # behind the price, before the end of the pass
    assert not P.note(3000, 0, 1900 * MIB, 150 * MIB, 100 * MIB, mode="stream_all")
    assert len(P.PASSES) == len(LIGHT)
    of(3000)
    assert P.note(3000, 0, 2500 * MIB, 150 * MIB, 100 * MIB, mode="stream_all") and len(P.PASSES) == 1


def test_the_memo_hears_of_a_turned_switch(pool, monkeypatch):
    monkeypatch.setattr(CF, "_effective_before", lambda r, *a, **k: 500 * MIB)
    f = _fit()
    now = lambda: f._need_fn(None).raw(3000) // MIB  # noqa: E731
    run(*LIGHT)
    light = now()
    assert 1500 < light < 1800
    for name in P.WAYS:
        monkeypatch.setenv(name, "0")
        assert now() == 2050 + 990, name
        monkeypatch.delenv(name)
        assert now() == light


@pytest.mark.parametrize("raw", [None, "", "1", "2", "0", "off", "no", "false"])
def test_the_switches_are_read_as_their_owners_read_them(monkeypatch, raw):
    from flliper.srt import formhp_pf2b_switches as SW
    from flliper.srt.layers.moe import formhp_transport as FT
    from flliper.srt.models import mistral_large_5 as M

    for name, owner in zip(P.WAYS, (CS.cold_views_on, M.pass_lowpeak_on, FT.staged_keep_on)):
        assert name in SW.NAMES
        monkeypatch.delenv(name, raising=False)
        if raw is not None:
            monkeypatch.setenv(name, raw)
        assert P._set(name) is owner(), (name, raw)


def test_the_passes_of_an_earlier_start_price_the_first_ones(monkeypatch):
    """Start 23 of the DeepSeek-V4.1 (27.12.) died at its second prompt: the line stood on the earlier start's passes, the price of a width below them asked for this start's, of which there were none."""
    from flliper.srt import formhp_pass_price as PP

    PP.reset()
    monkeypatch.setattr(PP, "_profile", lambda: {"pass_saturates": True, "passes_seen": ((2033, 2510.0), (2993, 2532.0), (3990, 2880.0))})
    monkeypatch.setattr(PP, "_mode", lambda rows, ran: "stream_all")
    monkeypatch.setattr(PP, "wanted", lambda: True)
    try:
        ln = PP.line()
        assert ln.known and 0.0 < ln.per < 0.5
        prices = [PP.price(r, 9000 * PP.MIB) / PP.MIB for r in (1, 20, 1024, 2033, 3000, 3990, 5985, 8192)]
        assert all(p > 0 for p in prices) and prices == sorted(prices) and prices[6] < 3600
        PP.PASSES.append(PP.Pass(4000, 2700.0))                 # this start's first pass: its height counts from here on, the slope is still the earlier one's
        PP.STATE["n"] += 1
        assert PP.line().known and all(PP.price(r, 9000 * PP.MIB) > 0 for r in (1, 20, 4000, 8192))
        PP.PASSES.clear()
        PP.STATE["n"] += 1
        monkeypatch.setattr(PP, "_profile", lambda: {"pass_saturates": True})
        assert PP.line() is None and PP.price(20, 7 * PP.MIB) == 7 * PP.MIB      # a model nobody has seen: the start's own price
    finally:
        PP.reset()


# -- ds41-1227: widths no pass lies between -------------------------------------------------------------------------------------------------------------------------------------------------------------------
TABLE = ((2033, 2510.0), (2993, 2532.0), (3990, 2880.0))


@pytest.mark.parametrize("own", [[(6871, 4240)], [(7088, 4258), (6577, 4606)], [(6871, 4240), (6771, 4826), (2658, 2708)]])
def test_a_gap_between_the_widths_is_crossed_with_the_most_a_row_ever_took(monkeypatch, caplog, own):
    """Starts 42 and 43 of the DeepSeek-V4.1: the table of an earlier start ended at 3 990 rows, this one's prompts began beyond 1.5 times that, and no width had a line until its end."""
    caplog.set_level("INFO")
    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True, "passes_seen": TABLE})
    for rows, took_mib in own:
        assert P.note(rows, 0, took_mib * MIB, 0, 0, mode="stream_all")
    ln, top = P.line(), min(r for r, _m in own if r > 3990)
    assert ln.known and ln.low == 2033 and (ln.gap.edge, ln.gap.top) == (3990, top)
    assert all(of(r) >= m - 1 for r, m in own) and of(3990) >= 2880                                    # nothing that ran is priced below what it took
    assert of(5314) == pytest.approx(min(ln.gap.at + P.START_SLOPE * (5314 - 3990), of(top)), abs=1) and 3500 < of(5314) < 4585   # .. where the price before cut the 100 962 tokens at 5 314 rows
    assert P.price(5314, 3000 * MIB) == 3000 * MIB                                                     # nobody ran it: a price before that is less stands
    assert all(ln.per >= (m - ln.gap.at) / (r - 3990) - 0.001 for r, m in own if r > 3990)
    got = [of(r) for r in range(64, 9000, 37)]
    assert all(b >= a for a, b in zip(got, got[1:]))
    assert f"no pass lies between 3990 and {top} rows" in caplog.text and f"no pass between 3990 and {top}" in P.words(5314, 1)


def test_passes_far_below_that_say_no_slope_cross_nothing(monkeypatch):
    """The 422B's warm-up of 1 024 random tokens: one width, no slope. A width between it and the wide ones costs what the next wider one took, as ever."""
    run((4096, 2560, 314, 25, "S"), (5888, 3208, 526, 256, "S"), (1024, 1352, 0, 41, "S"))
    assert not P.line().known and P.line().gap is None and of(1949) == 2849


def test_the_table_of_the_deepseek_reaches_its_widest_pass(monkeypatch):
    """Whatever width a prompt of this start begins with, up to the scheduler's 8 192 rows: a line from the first pass on, through no gap."""
    from flliper.srt import formhp_construct as FC

    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True, "passes_seen": FC.DS41_PASSES_SEEN})
    for first in (None, 2541, 4500, 5985, 6871, 7767, 8192):
        P.reset()
        if first is not None:
            P.note(first, 0, 4300 * MIB, 0, 0, mode="stream_all")
        assert P.line().known and P.line().gap is None and P.line().low == 2033, first
        assert 0.2 < P.line().per < 0.5 and of(7979) >= 4098


@pytest.mark.parametrize("first", [None, 2541, 4500, 5985, 7767, 8192, 12446, 16384])
def test_the_table_beside_gguf_experts_prices_every_pass_seen_at_what_it_took(monkeypatch, first):
    """... and so do the prices once a prompt of this start has begun with any width: none is below what such a pass took, and the widest has a price from the first prompt on that lets it run (9 492 MiB were asked for 14 640 rows by the
    table of the EXL3 experts and the older kernel's room)."""
    from flliper.srt import formhp_construct as FC

    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True, "passes_seen": FC.DS41_GGUF_PASSES_SEEN})
    P.reset()
    if first is not None:
        P.note(first, 0, int(of(first)) * MIB, 0, 0, mode="stream_all")
    assert P.line().known and all(of(r) >= took - 1 for r, took in FC.DS41_GGUF_PASSES_SEEN if r >= P.line().low)
    assert 5182 <= of(16384) <= 6300



def test_the_first_wide_pass_of_the_422b_is_not_priced_by_the_routed_ones_before_it(monkeypatch):
    """422b-1228: nacht78 and nacht79 read four pieces of 3 500 rows that streamed what they asked for (972 MiB); by those the first pass that streamed everything was booked, and 91 and 109 MiB were left on the card."""
    from flliper.srt import formhp_construct as FC

    run((3500, 1064, 0, 87, "r"), (3500, 1064, 0, 87, "r"))
    routed = 1035 * MIB                                                                                   # 1 657 MiB with the 622 of the prompt's cells
    assert P.price(1500, routed) == routed and of(4000, routed) >= P.DEAR[0] + P.DEAR[1] * 4000 - 1         # a model without a table: such a pass costs what the dearest took; it was ``routed``
    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True, "passes_seen": FC.ML5_EXL3_PASSES_SEEN, "passes_seen_slots": 96})
    P.reset()
    run((3500, 1064, 0, 87, "r"), (3500, 1064, 0, 87, "r"))
    assert not P.PASSES and P.line().known and P.line().gap is None
    assert all(took_mib <= of(rows) <= took_mib + 550 for rows, took_mib in FC.ML5_EXL3_PASSES_SEEN)       # none of them is priced below what it took
    assert 1836 <= P.price(4000, routed) / MIB < 2200 and of(11112) + 622 < 3700                          # .. nor the widest first piece, with its cells, above the post
    got = [of(r) for r in range(1792, 16385, 64)]
    assert got == sorted(got)


def test_the_first_start_of_a_machine_that_is_set_up_otherwise_is_priced_dear(monkeypatch):
    """422b-1228: the table was measured with a ring of 96 slots and the three switches that save memory on. Nothing of it is read from a file, so a machine that never started has it, too."""
    from flliper.srt import formhp_construct as FC

    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True, "passes_seen": FC.ML5_EXL3_PASSES_SEEN, "passes_seen_slots": 96})
    monkeypatch.setattr(FP, "expert_layer_bytes", lambda: 8 * MIB)
    monkeypatch.setattr(CF, "_ring_geometry_uncapped", lambda rows: 96 * 8 * MIB)
    low = 900 * MIB                                                                                       # a price before that is far too small
    usual = of(4000, low)
    assert 1855 <= usual < 2300
    for name in P.RING:
        monkeypatch.setenv(name, "192")
    assert of(4000, low) == pytest.approx(P.DEAR[0] + P.DEAR[1] * 4000, abs=1)                            # turned in the running server: dear at once
    P.reset()                                                                                             # a start with that ring
    assert of(4000, low) == pytest.approx(usual + 96 * 8, abs=1) and of(12288, low) > 3700
    for name in P.RING:
        monkeypatch.setenv(name, "48")
    P.reset()
    assert of(4000, low) == pytest.approx(usual, abs=1)                                                   # fewer slots: nobody measured what they save
    for name in P.RING:
        monkeypatch.setenv(name, "96")
    for name in P.WAYS:
        P.reset()
        monkeypatch.setenv(name, "0")
        assert P.line() is None and of(4000, low) == pytest.approx(P.DEAR[0] + P.DEAR[1] * 4000, abs=1), name
        monkeypatch.delenv(name)
    P.reset()
    assert of(4000, low) == pytest.approx(usual, abs=1)
