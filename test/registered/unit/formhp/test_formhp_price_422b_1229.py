# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TOOK-PRICE for the NemoChonk 422B (Mistral Large 5 with EXL3 experts): a pass of up to 4 096 rows costs at least what such passes took, whatever the server happened to begin with.

A pass takes one of two ways: it streams the cold experts its rows ask for, or all of them. For the second way the model had a line through the passes of earlier starts; for the first that line was a ceiling, and the price followed
the narrower passes before it. The real price functions, fed with passes the model has run. CPU only, plain pytest."""
import itertools
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_model_switches as MS  # noqa: E402
from flliper.srt import formhp_pass_price as PP  # noqa: E402
from flliper.srt import formhp_pfpool as pool  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.srt import formhp_vram_rest as rest  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB, ROOM = 1 << 20, cf.TOOK_ROOM // (1 << 20)
TABLE = FC.ML5_EXL3_PASSES_TOOK
PROFILE = {"pass_saturates": True, "pass_mib_at_4096": FC.ML5_POOL_PASS_MIB_AT_4096, "pass_peaks": FC.ML5_POOL_PASS_PEAKS, "passes_seen": FC.ML5_EXL3_PASSES_SEEN, "passes_seen_slots": 96, "passes_took": TABLE,
           "pool_seed_mib_per_row": FC.ML5_POOL_SEED_MIB_PER_ROW, "small_floor_mib_per_row": FC.ML5_POOL_SMALL_FLOOR_MIB_PER_ROW, "pass_over_mib": FC.EXL3_PASS_OVER_MIB}
LEARNED = ("_RATIO", "_PTS", "_SAT_TOP", "_WIDEN", "_WIDEN_PTS", "_WIDEN_WIDE", "_FRESH_ROWS", "_FRESH", "_OUTSIDE", "_OUTSIDE_OOM")
#: (rows, MiB of the pool, MiB beside it): the first way and the second
ASKED = ((121, 783, 0), (171, 794, 0), (449, 958, 0), (1010, 1277, 0), (1256, 890, 228), (1524, 952, 20), (2168, 1032, 52), (2524, 1156, 26))
ALL = ((1524, 1350, 2), (1502, 1372, 82), (2168, 1610, 116), (2217, 1696, 92), (2524, 1838, 150), (4000, 1938, 164), (4090, 1878, 184), (4096, 1900, 166))
WAY = {"from": 1728}


def _way(rows):
    return "stream_all" if int(rows) >= WAY["from"] else "routed"


@pytest.fixture(autouse=True)
def model(monkeypatch):
    was, kept = P.model_profile(), {n: type(getattr(pool, n))(getattr(pool, n)) for n in LEARNED if hasattr(pool, n)}
    for n in (cf.TOOK_ENV, PP.ENV, *PP.WAYS, *PP.RING):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(pool, "on", lambda: True)
    monkeypatch.setitem(WAY, "from", 1728)
    monkeypatch.setitem(CS.BOOKED, "from", None)
    monkeypatch.setattr(PP, "_mode", lambda rows, ran: _way(rows))
    monkeypatch.setattr(cf, "second_group_bytes", lambda *rows: 0)             # (these passes sent one group ahead; the second: test_a_pass_whose_ring_has_a_second_group_pays_for_it)
    monkeypatch.setattr(PP, "_slots_beyond", lambda slots: 0.0)
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 760 * MIB if int(r) >= WAY["from"] else min(8, 1 + int(r) // 1024) * 64 * MIB)

    def forget():
        for n in kept:
            getattr(pool, n).clear()
        pool._LEND["rows_max"] = 0
        cf.TOOK.clear(), cf.TOOK_SEED.clear(), cf.SHORT_TOOK.clear()
        cf.SMALL_MEASURED.update(fit=None)
        cf.SHORT_STAGES.update(dict.fromkeys(cf.SHORT_STAGES, 0))
        PP.reset(), rest.reset_for_tests()

    forget()
    P.set_model_profile(dict(PROFILE))
    yield forget
    forget()
    for n, v in kept.items():
        (getattr(pool, n).update if isinstance(v, dict) else getattr(pool, n).extend)(v)
    P.set_model_profile(was or None)


class Run:
    """What a server has learned, and what it books a width at."""

    def __init__(self):
        self.sample, self.points = None, []

    def passes(self, *took, way=None):
        for rows, in_pool, beside in took:
            pool.note_pass(rows, 0, in_pool * MIB)
            pool._LEND["rows_max"] = 0
            pool.note_widen_peak(rows, (in_pool + beside) * MIB, 0)
            PP.note(rows, 0, in_pool * MIB, beside * MIB, 0, mode=way or _way(rows))
            cf.note_took(rows, in_pool * MIB, beside * MIB)
            if rows >= cf.MIN_SAMPLE_ROWS:
                self.points.append((rows, in_pool + beside))
                self.sample = (rows, (in_pool + beside) * MIB)
        return self

    def price(self, rows):
        return cf._effective_raw(int(rows), self.sample, cf.plan_need_bytes, None, cf.ring_bytes, cf.demand_hull(self.points)) / MIB


def _without_the_table(monkeypatch):
    P.set_model_profile({k: v for k, v in PROFILE.items() if k != "passes_took"})
    monkeypatch.setenv(cf.TOOK_ENV, "0")


def test_the_fault_a_pass_priced_by_the_narrower_ones_before_it(monkeypatch):
    """The server asks for experts row by row up to 6 144 rows here; three narrow passes ran, the widest of 2 524 rows. How much a pass of 4 000 is short of what such passes take, without the table and with it."""
    WAY["from"] = 6144
    begin = ((494, 639, 0), (1544, 614, 20), (2524, 776, 28))
    with monkeypatch.context() as m:
        _without_the_table(m)
        before = Run().passes(*begin).price(4000)
    P.set_model_profile(dict(PROFILE)), PP.reset(), cf.TOOK.clear()
    now = Run().passes(*begin).price(4000)
    print("4 000 rows", round(before), "->", round(now))
    assert before < 2102 <= now - ROOM


def _booked_enough(r, where):
    for rows, p, b in ASKED + ALL:
        took = p + b
        if _way(rows) == "routed" and (rows, p, b) in ALL:
            continue                                                       # (this width goes the other way now)
        assert r.price(rows) >= took, (where, WAY["from"], rows, round(r.price(rows)), took)


@pytest.mark.parametrize("edge", (1088, 1728, 2816, 6144))
def test_whatever_a_server_begins_with_the_price_covers_what_such_passes_took(model, edge):
    WAY["from"] = edge
    kinds = {"short": ASKED[:3], "narrow": ASKED[3:6], "one range": ASKED[6:], "all of them": ALL, "cheap": ((3500, 1020, 60), (4000, 756, 20), (300, 176, 0))}
    for order in itertools.permutations(kinds):
        model()
        P.set_model_profile(dict(PROFILE))
        r = Run()
        for kind in order:
            _booked_enough(r, (order, kind))
            r.passes(*kinds[kind])
        _booked_enough(r, (order, "end"))


@pytest.mark.parametrize("edge", (1088, 1728, 6144))
def test_more_rows_never_cost_less(edge):
    WAY["from"] = edge
    for r in (Run(), Run().passes(*ASKED), Run().passes(*ASKED, *ALL)):
        rows = sorted({*range(65, 12289, 37), *(e + d for e in cf.TOOK_EDGES for d in (0, 1)), WAY["from"] - 1, WAY["from"]})
        at = [r.price(n) for n in rows]
        assert at == sorted(at), [(n, a, m, b) for n, a, m, b in zip(rows, at, rows[1:], at[1:]) if b < a][:6]


def test_the_two_passes_beyond_the_table_find_room_in_what_stays_free():
    assert rest.missed() is None and rest.pass_rest_mib() == rest.no_second_try_mib() + FC.EXL3_PASS_OVER_MIB, "the table does not touch what stays free beside a pass"
    WAY["from"] = 6144
    assert Run().price(4000) + rest.pass_rest_mib() >= 2588


def test_what_short_passes_took_is_the_least_of_every_width():
    """Up to 64 rows the table's narrowest class is a ceiling, and nothing of such a pass is in the table. MUTANTS: nobody asks what they took (it stays at 847 MiB behind a pass that took 1 300); the ceiling alone goes up (64 rows
    cost 1 700 and 65 cost 847: where there is no room for 64 the search takes a wider pass at a price that is too low)."""
    high, m = 5000 * MIB, (783 + ROOM) * MIB
    assert cf._as_measured(48, high) == m and cf._as_measured(48, 300 * MIB) == 300 * MIB
    cf.SHORT_TOOK.append(200 * MIB)
    assert cf._as_measured(48, high) == cf._as_measured(65, high) == m
    cf.SHORT_TOOK.append(1300 * MIB)
    assert cf._as_measured(48, high) == cf._as_measured(65, high) == cf._as_measured(1700, 0) == (1300 + ROOM) * MIB and cf._as_measured(48, 1000 * MIB) == 1000 * MIB
    cf.SHORT_STAGES["ring_most"] = 336 * MIB
    assert cf._as_measured(64, high) == cf._as_measured(65, 0) == (1636 + ROOM) * MIB, "with the experts of host RAM it had"
    assert cf._as_measured(4000, 0) == (2102 + ROOM) * MIB and cf._as_measured(5000, 0) >= (2102 + ROOM) * MIB, "a width that takes more by the table keeps its price"


@pytest.mark.parametrize("edge", (1728, 6144))
@pytest.mark.parametrize("short", ((), (12, 40, 9), (200, 1300, 90), (2600, 30, 30)), ids=("no short pass", "cheap ones", "one above the narrowest class", "one above the whole table"))
def test_every_width_from_the_first_row_on_costs_no_less_than_the_one_before(edge, short):
    WAY["from"] = edge
    for took in ((), ASKED, ASKED + ALL):
        r = Run().passes(*took)
        cf.SHORT_TOOK.extend(n * MIB for n in short)
        rows = sorted({*range(1, 130), *range(130, 8193, 31), *(e + d for e in (*cf.TOOK_EDGES, edge) for d in (-1, 0, 1))})
        at = [r.price(n) for n in rows]
        falls = [(n, a, b) for n, a, b in zip(rows[1:], at, at[1:]) if b < a]
        assert not falls, falls[:6]
        cf.SHORT_TOOK.clear()


def test_a_pass_whose_ring_has_a_second_group_pays_for_it(monkeypatch):
    """The table is from passes with one group ahead. Above 1 024 rows a pass that asks for its experts row by row has two; one that streams them all has none. MUTANTS: the group is missing (the first such pass takes more than its
    price); every pass pays it."""
    group = 84 * MIB
    monkeypatch.setattr(cf, "second_group_bytes", lambda *rows: group if max(rows) > 1024 else 0)
    assert cf.measured_price_bytes(1024) == (1277 + ROOM) * MIB and cf.measured_price_bytes(1700) == (1277 + ROOM) * MIB + group and cf.measured_price_bytes(2000) == (1788 + ROOM) * MIB
    WAY["from"] = 6144
    assert cf.measured_price_bytes(4000) == (2102 + ROOM) * MIB + group


def test_the_table_holds_for_a_start_set_up_as_those_behind_it(monkeypatch):
    """It IS the price, so it may not stand for passes that take more. MUTANT (it counts for every start): with a switch off a pass is booked 300 to 800 MiB short."""
    r = Run().passes(*ASKED)
    assert cf.seen_took() == tuple(TABLE["took"]) and r.price(4000) == 2102 + ROOM
    for name in PP.WAYS:
        with monkeypatch.context() as m:
            m.setenv(name, "0")
            assert cf.seen_took() == () and cf.measured_price_bytes(4000) is None and r.price(4000) >= PP.DEAR[0] + 4000 * PP.DEAR[1]
    with monkeypatch.context() as m:
        m.setattr(PP, "_slots_beyond", lambda slots: 380.0)
        assert cf.seen_took() == ()
    assert cf.seen_took()


def test_a_table_without_a_word_on_the_ring_counts_as_before(monkeypatch):
    """DeepSeek's profile names no slots: nothing changes for it, whatever those switches say."""
    for prof in ({"pass_missed": FC.DS41_GGUF_PASS_MISSED}, {"passes_took": FC.DS41_EXL3_TOOK}):
        P.set_model_profile({"passes_seen": FC.DS41_PASSES_SEEN, **prof})
        want = tuple((prof.get("pass_missed") or prof.get("passes_took"))["took"])
        for v in ("1", "0"):
            for name in PP.WAYS:
                monkeypatch.setenv(name, v)
            assert PP.as_seen() and cf.seen_took() == want


def test_the_table_is_in_order_and_on_for_this_model_alone():
    for t in TABLE.values():
        assert [e for e, _m in t] == sorted({e for e, _m in t}) and [m for _e, m in t] == sorted(m for _e, m in t) and t[-1][0] == cf.TOOK_EDGES[-1]
    assert all(cf._up_to(TABLE["streamed"], n) >= cf._up_to(TABLE["took"], n) for n in range(65, 4097)), "who streams all takes no less"
    assert all(p + b <= cf._up_to(TABLE["took"], n) for n, p, b in ASKED) and all(p + b <= cf._up_to(TABLE["streamed"], n) for n, p, b in ALL)
    env = {"FLLIPER_FORMHP": "1"}
    assert "FLLIPER_FORMHP_TOOK_PRICE" in MS.taken_over(MS.ML5_EXL3, env) and "FLLIPER_FORMHP_TOOK_PRICE" not in MS.taken_over(MS.ML5, env) and MS.DEFAULTS[MS.ML5]["FLLIPER_FORMHP_TOOK_PRICE"] == "0"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
