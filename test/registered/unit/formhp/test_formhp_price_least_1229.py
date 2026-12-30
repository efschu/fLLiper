# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PRICE-LEAST (qwen-1229): no prompt pass of the Qwen or of the 95B is priced further under what such passes took in the starts before than what stays free beside a pass for one that misses its price.

A server whose first pass had 2 112 rows and no cold expert (486 MiB) priced 3 008 rows at 1 169 MiB; 2 752 ran and took 1 454. The price of a width follows the passes a server happens to begin with, and what was measured
before it could only lower it. Of 11 499 passes of the Qwen 54 took more than their price, two of them by more than stays free beside one. The 95B's passes in a kept pool were booked at 90 MiB, and one took 652.

The real price functions, fed with passes as the protocols have them; the real width and room decisions over a card that is a sum (test_formhp_soft_line_1224). CPU only, plain pytest."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_model_switches_1224 as MT  # noqa: E402
import test_formhp_soft_line_1224 as SL  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_model_switches as MS  # noqa: E402
from flliper.srt import formhp_pass_price as PP  # noqa: E402
from flliper.srt import formhp_pfpool as pool  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.srt import formhp_vram_rest as rest  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MIB = 1 << 20
_as_the_operation = SL._as_the_operation
LEARNED = ("_RATIO", "_PTS", "_SAT_TOP", "_WIDEN", "_WIDEN_PTS", "_WIDEN_WIDE", "_FRESH_ROWS", "_FRESH", "_OUTSIDE", "_OUTSIDE_OOM", "_OUT_FORM", "_OUT_FORM_CLEAN")
#: the table, what stays free for a pass over its price, the plan profile, what formhp_model_switches starts FLLIPER_FORMHP_TOOK_PRICE with, from how many rows on a pass runs in two ranges
MODELS = {MS.QWEN: (FC.QWEN_PASSES_LEAST, 316.0, None, "1", 4096),
          MS.ML5: (FC.ML5_PASSES_LEAST, 60.0, {"pass_over_mib": FC.ML5_PASS_OVER_MIB, "pool_seed_mib_per_row": FC.ML5_POOL_SEED_MIB_PER_ROW, "small_floor_mib_per_row": FC.ML5_POOL_SMALL_FLOOR_MIB_PER_ROW}, "0", 3072)}
WIDTHS = (65, 128, 129, 175, 256, 300, 512, 700, 1000, 1024, 1025, 1500, 2000, 2048, 2112, 2496, 2752, 3000, 3008, 3392, 3600, 4090, 4096, 4097, 4608, 6144, 8192, 16384)
#: (rows, MiB of the pool, MiB beside it): what a server may begin with
CHEAP = [(r, 40 + r // 20, 0) for r in range(70, 4096, 170)]
BEGINS = {"nothing": [], "a pass without a cold expert": [(2112, 350, 136)], "small ones": [(r, 60 + r // 4, 0) for r in (150, 190, 250, 300, 500, 700, 900)] * 3, "every width, all of them cheap": CHEAP * 2,
          "one range, just below two": [(2900, 500, 20), (3050, 510, 20), (4000, 700, 40)], "a wide one": [(8192, 1500, 300)]}


@pytest.fixture(autouse=True)
def forget(monkeypatch):
    """Nothing is learned yet, and nothing of it is left behind."""
    was, kept = P.model_profile(), {n: type(getattr(pool, n))(getattr(pool, n)) for n in LEARNED if hasattr(pool, n)}
    for name in (cf.TOOK_ENV, cf.LEAST_ENV, PP.ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pool, "on", lambda: True)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda r: int((300 + 0.45 * r) * MIB))
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 84 * MIB)
    monkeypatch.setattr(cf, "second_group_bytes", lambda *rows: 0)
    monkeypatch.setattr(cf, "_took_context", lambda r: 0)

    def clear():
        for n in kept:
            getattr(pool, n).clear()
        pool._LEND["rows_max"] = 0
        cf.TOOK.clear(), cf.TOOK_SEED.clear(), cf.SHORT_TOOK.clear()
        cf.SMALL_MEASURED.update(fit=None)
        PP.reset(), rest.reset_for_tests()

    clear()
    yield clear
    clear()
    for n, v in kept.items():
        (getattr(pool, n).update if isinstance(v, dict) else getattr(pool, n).extend)(v)
    P.set_model_profile(was or None)


def _start(model, monkeypatch):
    """A server of ``model`` as its boot plan leaves it. -> (its table, what stays free for a pass over its price)"""
    table, over, profile, took, two = MODELS[model]
    P.set_model_profile(profile)
    monkeypatch.setenv(cf.TOOK_ENV, took)
    monkeypatch.setattr(pool, "planned_form", lambda r: (1, int(r)) if int(r) < two else (2, (int(r) + 1) // 2))
    rest.begin_with(table)
    assert rest.carried_mib() == over
    return table["took"], over


class Run:
    """What a server has learned, and the price of a width by it. A pass below 1 024 rows runs in no pool."""

    def __init__(self, *passes):
        self.sample, self.points = None, []
        for rows, in_pool, beside in passes:
            if rows >= cf.MIN_SAMPLE_ROWS:
                pool.note_pass(rows, 0, in_pool * MIB)
                pool._LEND["rows_max"] = 0
                pool.note_widen_peak(rows, (in_pool + beside) * MIB, 0)
                self.points.append((rows, in_pool + beside))
                self.sample = (rows, (in_pool + beside) * MIB)
            cf.note_took(rows, in_pool * MIB, beside * MIB)

    def price(self, rows):
        return cf._effective_raw(int(rows), self.sample, cf.plan_need_bytes, None, cf.ring_bytes, cf.demand_hull(self.points)) / MIB


def _most(took, rows):
    """The most a pass of ``rows`` rows or of fewer took: of up to 4 096, so many are in the table."""
    return next((m for e, m in took if rows <= e), took[-1][1])


# ------------------------------------------------------------------------------------------------------------------------------------------- the price
def test_the_passes_the_protocols_tell_of(monkeypatch, forget):
    """Counter-check: without the bound the first pass of a start makes 3 008 rows cheaper than the 1 454 MiB they took, by far more than stays free; and 175 rows behind passes without a cold expert, which took 817."""
    _took, over = _start(MS.QWEN, monkeypatch)
    for begin, rows, took in (("a pass without a cold expert", 3008, 1454), ("small ones", 175, 817), ("every width, all of them cheap", 3392, 2260)):
        r = Run(*BEGINS[begin])
        monkeypatch.setenv(cf.LEAST_ENV, "0")
        assert r.price(rows) + over < took, (begin, "the fault")
        monkeypatch.setenv(cf.LEAST_ENV, "1")
        assert r.price(rows) + over >= took, begin
        forget()
        _start(MS.QWEN, monkeypatch)


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("begin", list(BEGINS))
def test_whatever_a_server_begins_with_price_and_rest_hold_the_dearest_pass(monkeypatch, model, begin):
    """Of its width and of every narrower one, across the change to two ranges and across 4 096, where the rule of what passes took ends."""
    took, over = _start(model, monkeypatch)
    r = Run(*BEGINS[begin])
    for rows in WIDTHS:
        assert r.price(rows) + over >= _most(took, rows), rows


@pytest.mark.parametrize("model", list(MODELS))
def test_the_bound_never_falls_with_the_rows(monkeypatch, model):
    took, over = _start(model, monkeypatch)
    assert cf.least_price_bytes(64) == 0 and cf.least_price_bytes(65) == int((took[0][1] - over) * MIB) > 0
    assert cf.least_price_bytes(4096) == cf.least_price_bytes(4097) == cf.least_price_bytes(16384) == int((took[-1][1] - over) * MIB)
    # the ring's second group: a pass that asks for its experts has it from 1 025 rows on
    for second in (lambda *rows: 0, lambda *rows: 84 * MIB if max(rows) > 1024 else 0):
        monkeypatch.setattr(cf, "second_group_bytes", second)
        bound = [cf.least_price_bytes(r) for r in range(65, 4200)]
        assert bound == sorted(bound) and cf.least_price_bytes(1700) == int((_most(took, 1700) - over) * MIB) + second(1700)


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("edge", (576, 1000, 1025, 1728, 3000, 6144))
@pytest.mark.parametrize("group", ((84, 84, 84), (48, 84, 84), (84, 48, 66)), ids=("groups alike", "a wider one has more", "a wider one has fewer"))
def test_the_second_group_is_in_the_bound_whatever_the_threshold_says(monkeypatch, model, edge, group):
    """From ``edge`` rows on a pass streams every cold expert, and has no second group then. It may be tried out the other way, or launch with fewer rows than it was booked for. How large a group is, is measured by classes up to
    2 048, 4 096 and 8 192 rows. MUTANT (the group is asked for by the way and the size of 1 025 rows): behind a threshold of 1 000 it is in no price, and 2 999 rows cost more than 3 000."""
    took, over = _start(model, monkeypatch)
    size = lambda rows: 0 if rows <= 1024 else group[(int(rows) - 1).bit_length() - 11]  # noqa: E731
    monkeypatch.setattr(cf, "second_group_bytes", lambda *rows: max(size(r) for r in rows) * MIB)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "stream_all" if int(rows) >= edge else "routed")
    rows = sorted({*range(65, 8193, 61), *(e + d for e in (*cf.TOOK_EDGES, cf.SECOND_FROM, edge) for d in (-1, 0, 1)), 8192})
    at = [cf.least_price_bytes(r) for r in rows]
    assert at == sorted(at), [(n, a // MIB, m, b // MIB) for n, a, m, b in zip(rows, at, rows[1:], at[1:]) if b < a][:6]
    for r, price in zip(rows, at):
        assert price == int(max(0.0, _most(took, r) - over) * MIB) + max(size(n) for n in (r, *(top for top in (2048, 4096) if top < r))) * MIB, r


def test_what_passes_took_in_this_run_and_in_the_last_boots_counts_as_well(monkeypatch):
    took, over = _start(MS.QWEN, monkeypatch)
    cf.note_took(4000, 3000 * MIB, 200 * MIB)
    assert cf.least_price_bytes(4097) == cf.least_price_bytes(9000) == int((3200 - over) * MIB) and cf.least_price_bytes(3500) == int((2636 - over) * MIB)
    cf.TOOK_SEED.update({3584: [7, 2500 * MIB, 0, 400 * MIB, 2900 * MIB]})
    assert cf.least_price_bytes(3500) == int((2900 - over) * MIB) and cf.least_price_bytes(3000) == int((1932 - over) * MIB)
    was = cf.SMALL_MEASURED["ver"]
    cf.note_took(300, 1000 * MIB, 0, (320, 500 * MIB))                                       # more than its price: this boot's passes are not the last boots'
    assert not cf.TOOK_SEED and cf.least_price_bytes(3500) == int((2636 - over) * MIB) and cf.least_price_bytes(300) == int((1000 - over) * MIB)
    assert cf.SMALL_MEASURED["ver"] == was + 2, "the memo of the prices was filled with the last boots' passes"


def test_the_way_without_a_decision_asks_for_no_less(monkeypatch):
    """Three passes that streamed no expert (10 MiB each) let 100 rows in at 158 MiB; the dearest of up to 128 rows took 550. Up to 64 rows run in the decode window and keep their price, a dearer pass of this run keeps its own."""
    took, over = _start(MS.QWEN, monkeypatch)
    for _ in range(cf.TOOK_SURE):
        assert cf.short_rest_bytes(100) is None, "too few of them yet: sized like any other"
        cf.note_took(100, 10 * MIB, 0, cold=False)
    least = int((_most(took, 128) - over) * MIB)
    assert cf.short_rest_bytes(65) == cf.short_rest_bytes(128) == least == 234 * MIB
    cf.SHORT_TOOK.extend([4 * MIB] * cf.SHORT_SURE)
    assert cf.short_rest_bytes(64) == cf.short_pass_bytes(64) < least
    monkeypatch.setenv(cf.LEAST_ENV, "0")
    assert cf.short_rest_bytes(100) == (10 + 84) * MIB + cf.TOOK_ROOM == 158 * MIB, "the fault"
    monkeypatch.setenv(cf.LEAST_ENV, "1")
    cf.note_took(120, 300 * MIB, 0)
    assert cf.short_rest_bytes(100) == 300 * MIB + cf.TOOK_ROOM
    _start(MS.ML5, monkeypatch)
    assert cf.short_rest_bytes(100) is None, "the 95B is not priced by what passes took: every one is sized"


@pytest.mark.parametrize("bound", ("1", "0"), ids=("with the bound", "without it"))
@pytest.mark.parametrize("rows", (3000, 3600, 4090, 4096, 4097))
def test_on_a_card_that_has_lent_all_it_had_to_spare(monkeypatch, caplog, rows, bound):
    """The real decision of width and room. Behind cheap passes the pass is let in at their price, nobody gives an expert row up, and the dearest pass of its width finds less than there is. With the bound the rows come back
    first, and beside that pass stays what the rest is there for."""
    took, over = _start(MS.QWEN, monkeypatch)
    monkeypatch.setenv(cf.LEAST_ENV, bound)
    monkeypatch.setattr(rest, "no_second_try_mib", lambda: 400.0 - over)                    # (what stays free beside a pass is 400 MiB here, as the rig wants it)
    least, most = _most(took, rows) - over, _most(took, rows)

    def price(r):
        return max(84.0 if int(r) <= 64 else 100.0 + 0.1 * int(r), cf.least_price_bytes(int(r)) / MIB)

    w = SL.World(monkeypatch, 128, least - 100.0, price_of=price)
    with caplog.at_level("INFO"):
        widths, loans = w.ask(rows)
    left = w.lowest - (most - price(rows))
    assert len(widths) == 1 and bool(loans) == (bound == "1")
    assert (left >= 400.0 - over - 1e-6) == (bound == "1") and (left < 0) == (bound == "0"), left
    assert any("least-price=" in m.getMessage() for m in caplog.records) == (bound == "1")


# --------------------------------------------------------------------------------------------------------------------------------------- the kept pool
def test_beside_a_kept_pool_a_pass_of_the_95b_is_booked_for_what_such_passes_took_there(monkeypatch):
    """The pool pays all of the price, the last eight passes had taken nothing beside it, and the booking was the conversation's cells: 90 and 239 MiB with 256 beside them, 652 and 672 taken."""
    _start(MS.ML5, monkeypatch)
    monkeypatch.setattr(pool, "pool_pass_rows", lambda rows: True)
    monkeypatch.setattr(pool, "outside_price_bytes", lambda rows, fresh=None: 0)
    monkeypatch.setattr(cf, "_kept_rows", lambda: 8192)

    def need(rows, price=2664):
        return cf._net_of_pool(price * MIB, rows, lambda r: price * MIB, lambda r: 2868 * MIB) // MIB

    assert need(7653) == 618 - 60 and need(6000) == 454 - 60 and need(4000) == 92 - 60 and need(3000) == 0
    assert all(need(7653) + 256 + 60 >= took for took in (652, 672))
    assert need(7653, price=300) == 300, "never more than the pass is priced at"
    monkeypatch.setenv(cf.LEAST_ENV, "0")
    assert need(7653) == 0, "the fault"
    monkeypatch.setenv(cf.LEAST_ENV, "1")
    _start(MS.QWEN, monkeypatch)
    assert need(7653) == 0, "the Qwen's passes stayed within what is booked for them"


# ---------------------------------------------------------------------------------------------------------------------------------------- whose it is
@pytest.mark.parametrize("family, table", [(MS.QWEN, FC.QWEN_PASSES_LEAST), (MS.ML5, FC.ML5_PASSES_LEAST), (MS.ML5_EXL3, {}), ("another model", {})])
def test_the_start_registers_the_table_of_its_model_and_no_other(tmp_path, family, table):
    rest.begin_with(FC.QWEN_PASSES_LEAST)                                                    # (whatever was there)
    FC._passes_least_of_boot(NS(posts=None, model_dir=MT._checkpoint(tmp_path, family)))
    assert rest.least("took") == tuple(table.get("took") or ()) and rest.least("beside") == tuple(table.get("beside") or ())
    rest.begin_with(FC.QWEN_PASSES_LEAST)
    FC._passes_least_of_boot(NS(posts=object(), model_dir=str(tmp_path / family)))
    assert rest.least("took") == (), "somebody else's posts: nothing of ours is priced"


def test_a_checkpoint_nobody_can_read_ends_no_start(monkeypatch, caplog):
    monkeypatch.setattr(FC, "passes_least", lambda d: 1 / 0)
    FC._passes_least_of_boot(NS(posts=None, model_dir="x"))
    assert rest.least("took") == () and "prices as before" in caplog.text


@pytest.mark.parametrize("table", (FC.QWEN_PASSES_LEAST, FC.ML5_PASSES_LEAST), ids=(MS.QWEN, MS.ML5))
def test_the_tables(table):
    for rows in table.values():
        assert [e for e, _m in rows] == sorted({e for e, _m in rows}) and [m for _e, m in rows] == sorted(m for _e, m in rows)
    assert {e for e, _m in table["took"]} <= set(cf.TOOK_EDGES) and table["took"][-1][0] == cf.TOOK_EDGES[-1], "in the classes the passes of a run are kept in"


@pytest.mark.parametrize("begin", list(BEGINS))
def test_without_a_table_and_with_the_switch_off_every_price_is_to_the_byte_what_it_was(monkeypatch, begin):
    _start(MS.QWEN, monkeypatch)
    r = Run(*BEGINS[begin])

    def before(rows):
        return cf._as_measured(rows, PP.price(rows, cf._effective_before(rows, r.sample, cf.plan_need_bytes, None, cf.ring_bytes, cf.demand_hull(r.points)))) / MIB

    monkeypatch.setenv(cf.LEAST_ENV, "0")
    assert [r.price(n) for n in WIDTHS] == [before(n) for n in WIDTHS]
    monkeypatch.setenv(cf.LEAST_ENV, "1")
    assert [r.price(n) for n in WIDTHS] == [max(before(n), cf.least_price_bytes(n) / MIB) for n in WIDTHS]
    rest.begin_with(None)
    assert [r.price(n) for n in WIDTHS] == [before(n) for n in WIDTHS] and cf._outside_bytes(7653) == max(0, int(pool.outside_price_bytes(7653, fresh=False)) if pool.pool_pass_rows(7653) else 0)


def test_the_switch_acts_in_the_running_server_and_the_memo_sees_it(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert cf.LEAST_ENV in NAMES and envs.FLLIPER_FORMHP_PRICE_LEAST.get() is True and cf.price_least_on()
    _took, over = _start(MS.QWEN, monkeypatch)
    monkeypatch.setattr(cf, "_kv_staging", lambda r: 0)
    fit = cf.ChunkFit(16384, 64)
    for _ in range(cf.TOOK_SURE):
        cf.note_took(3000, 100 * MIB, 0)
    ask = lambda: fit._need_fn(None, live=False)(3008) // MIB      # noqa: E731
    assert ask() == 1932 - over
    monkeypatch.setenv(cf.LEAST_ENV, "0")
    assert ask() == 100 + cf.TOOK_ROOM // MIB
    monkeypatch.setenv(cf.LEAST_ENV, "1")
    assert ask() == 1932 - over


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
