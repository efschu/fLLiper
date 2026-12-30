# SPDX-License-Identifier: Apache-2.0
"""formhp-outnet-1102 (review of 15913e71a): an emptied pass's outside is NET of the cache its empty returned; the counter shows the empties. CPU only.

230x passes at 1055-1408 rows (PASS lines): the passes with an empty before them measured outside 984 / 712 / 256 / 996 MiB, the others 0-60.
The empty before the pass hands the general cache back (reserved falls), and the pass re-takes it from the driver beside its pool -- that re-take is no excess:
the pass's outside is recorded net of it (reserved before the empty - after; a WIDEN's dropped pool is the new pool's growth and comes off), learned by the
in-pool (clean) price too, and every empty (a device-wide sync) is counted against the passes in a line.
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pfpool_fix_1030 import MIB, env  # noqa: E402,F401 -- fixture
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()
    pp._OUTSIDE[:] = []
    pp._EMPTY_COUNT_T["t"] = -1e18
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)))
    from flliper.srt import formhp_round_transient as frt

    monkeypatch.setattr(frt, "p90_bytes", lambda seats=None: _WS["v"])
    _WS["v"] = 371 * MIB  # the 230x decode round beside the side read: p90 371 MiB
    for n in ("FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET", "FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN"):
        monkeypatch.delenv(n, raising=False)
    yield
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()
    pp._OUTSIDE[:] = []
    pp._EMPTY["want"] = False
    for lst in (pp._WIDEN, pp._WIDEN_RET, pp._FRESH, pp._FRESH_ROWS, pp._RATIO, pp._PTS):  # module state a fresh-pool pass writes
        lst[:] = []
    pp._LASTPASS.update(id=0, res_start=0, pool_start=0, pool_after=0, rows=0, emptied=0, cache_start=0, creep=0, ctx_end=0, returned=0)  # module state


_WS = {"v": 0}


class _Res:
    """reserved bytes the fake allocator holds; empty_cache hands ``back`` MiB to the driver."""

    def __init__(self, fake, start_mib=40000, back_mib=900):
        self.res, self.back = start_mib * MIB, back_mib * MIB
        fake.cuda.memory_reserved = lambda *a, **k: self.res
        fake.cuda.memory_allocated = lambda *a, **k: 30000 * MIB

        def empty():
            self.res -= self.back

        fake.cuda.empty_cache = empty


def _pass(res, rows, pool_mib, retake_mib, side_mib=256, want_empty=True):
    """One pool pass; ``retake_mib`` = what it re-takes from the driver beside its pool; returns the recorded outside (bytes)."""
    pp.request_empty(want_empty)
    with pp.pass_scope(rows, True) as used:
        assert used
        res_start = res.res
        pp._KEPT["pass"].set(pool_mib, pool_mib)
        peak = res_start + (pool_mib - 0) * MIB + retake_mib * MIB + side_mib * MIB  # the pool's growth + the re-take + CHUNK-FIT's side books
    return pp.note_outside(peak, side_mib * MIB)


def test_repro_230x_an_emptied_pass_records_its_outside_net_of_the_returned_cache(env):
    fake, _log = env
    res = _Res(fake, back_mib=900)
    out = _pass(res, 1055, 848, retake_mib=984)  # the 230x pass: outside 984 gross after an empty that returned 900; decode round p90 371
    assert pp._LASTPASS["returned"] == 900 * MIB
    assert out == (984 - 371) * MIB  # RED before: 984 MiB gross; the decode's working set (371) is the re-take, the rest is demand
    key = pp._form_key(1, 1055)
    assert pp._OUT_FORM[key] == 613 * MIB and pp._OUT_FORM_CLEAN[key] == 613 * MIB  # learned by the in-pool price too (not 984, not nothing)
    assert pp._OUTSIDE[-1] == 613 * MIB


def test_a_real_excess_beyond_the_returned_cache_is_priced_from_measurement(env):
    fake, _log = env
    res = _Res(fake, back_mib=300)
    _WS["v"] = 400 * MIB  # the working set exceeds what was returned: min(returned, ws) = 300
    out = _pass(res, 1408, 1050, retake_mib=996)  # re-took 996 after returning only 300: 696 MiB are a real excess
    assert out == 696 * MIB and pp._OUT_FORM_CLEAN[pp._form_key(1, 1408)] == 696 * MIB
    assert pp.outside_price_bytes(1408, fresh=False) == 696 * MIB


def test_a_pass_without_an_empty_is_unchanged_and_the_widen_pool_is_not_cache(env):
    fake, _log = env
    res = _Res(fake, back_mib=900)
    out = _pass(res, 1408, 1050, retake_mib=44, want_empty=False)  # no empty: returned 0, outside as measured
    assert pp._LASTPASS["returned"] == 0 and out == 44 * MIB and pp._OUT_FORM_CLEAN[pp._form_key(1, 1408)] == 44 * MIB
    # a WIDEN: the kept pool (2436 MiB wholly free) is dropped, its bytes go back with the empty -- they are the new pool's growth, not cache
    pp._KEPT["pass"].segments = [{"total_size": 2436 * MIB, "blocks": [{"state": "inactive", "size": 2436 * MIB}]}]  # wholly free
    pp._LEND["rows_max"] = 3000
    res2 = _Res(fake, back_mib=2436 + 372)  # the empty returned the pool's 2436 + 372 MiB of general cache
    _pass(res2, 3584, 3300, retake_mib=0)
    assert pp._LASTPASS["returned"] == 372 * MIB


def test_notaus_is_the_gross_figure_and_an_emptied_pass_is_not_learned_by_the_clean_price(env, monkeypatch):
    fake, _log = env
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET", "0")
    res = _Res(fake, back_mib=900)
    out = _pass(res, 1055, 848, retake_mib=984)
    assert out == 984 * MIB and pp._OUT_FORM[pp._form_key(1, 1055)] == 984 * MIB
    assert pp._form_key(1, 1055) not in pp._OUT_FORM_CLEAN  # as 15913e71a: only passes without an empty


def test_the_empty_counter_line_names_empties_against_passes_and_is_rate_limited(env):
    fake, _log = env
    res = _Res(fake, back_mib=100)
    for i in range(7):
        _pass(res, 1408, 1050, retake_mib=0, want_empty=(i % 2 == 0))
    n, passes = pp.STATS["emptied"], pp.STATS["passes"]
    assert (n, passes) == (4, 7) and pp.STATS["empty_ms"] >= 0.0 and pp.STATS["returned_mib"] == 400
    t0 = time.monotonic() + 1e6   # ahead of every line the passes wrote: a fixed 1e6 lay BEHIND the clock of a machine that is up for more than 11 days
    line = pp._empty_count_line(now=t0)
    assert line is not None and "emptied=4 of passes=7 (57 %)" in line and "returned 400 MiB" in line and "device-wide sync" in line
    assert pp._empty_count_line(now=t0 + 30) is None  # inside the period
    assert pp._empty_count_line(now=t0 + 61) is not None


def test_review7_example_900_returned_100_retaken_by_the_decode_500_real_excess_is_learned(env):
    """Review 7: 900 MiB returned, the decode's working set 100 MiB, a real excess of 500 beyond it: gross 600. Subtracting ALL the returned cache gave net 0 and
    the excess was never learned; the subtraction is min(returned, working set) = 100, net 500 and the in-pool price learns 500."""
    fake, _log = env
    _WS["v"] = 100 * MIB
    res = _Res(fake, back_mib=900)
    out = _pass(res, 1408, 1050, retake_mib=600)
    assert out == 500 * MIB
    key = pp._form_key(1, 1408)
    assert pp._OUT_FORM_CLEAN[key] == 500 * MIB and pp.outside_price_bytes(1408, fresh=False) == 500 * MIB


def test_an_unmeasured_decode_working_set_subtracts_nothing_and_an_emptied_pass_is_not_learned_by_the_clean_price(env):
    fake, _log = env
    _WS["v"] = 0  # p90 unmeasured / unreadable
    res = _Res(fake, back_mib=900)
    out = _pass(res, 1055, 848, retake_mib=984)
    assert out == 984 * MIB  # nothing is called a re-take it did not show
    assert pp._form_key(1, 1055) not in pp._OUT_FORM_CLEAN  # the gross spike must not become the in-pool price (15913e71a)
