# SPDX-License-Identifier: Apache-2.0
"""formhp-w64-1103: the outside / WIDEN peak of a pool pass is read from the PASS's own reserved peak, not from CHUNK-FIT's decision peak.

Boot 230at (desk/formhp-b230-1101 @ 5d5ab8d59, boot_weg2_dkrnfnvfp4bbar1sw311030415_5d5ab8d59e_1103_041522.D.log, TP0):

* l.41020 ``SHRINK-DROP the kept pass pool (sized for 4160 rows) is dropped before a 2560-row pass``;
* l.41062 ``WIDEN-PEAK id=125 rows=2560 peak_mib=10316 (reserved peak - start 10664, side books 348 off) mib_per_row=4.0299 learned_max=4.0299``;
* l.41063 ``PASS id=125 rows=2560 emptied=1 pool_start_mib=0 pool_after_mib=2012 ... res_start_mib=30350 ... peak_reserved_mib=41014
  outside_gross_mib=8652 side_booked_mib=348 ... outside_mib=8049``;
* l.41064 ``OUTTRACE id=125 ... pass_stream_net_mib=2180 outside_net_mib=28 measured_outside_mib=8049 peak_cum_mib=2208`` -- the pass's own cudaMalloc trace
  from its start: +2180 on its stream, +28 beside it;
* from then on every k=1 form is priced ``outside 8049 (form k=1 rmax=64, learned per form; boot max 8049)`` (232 decisions) and a fresh 4160-row pass
  at 4.0299 MiB/row: ``PRICE-GUARD floor=4160 rows need=14800 MiB avail=9370 MiB budget=8346 MiB -> rows=64`` (l.41285), ``rows=64 ... need=8306 MiB``
  = ratio 161 + ctx 26 + outside 8049 - kept credit 187 + kv staging 256; prefill 1100 -> 37-89 tok/s for a 724k-token rest.

Cause: CHUNK-FIT's decision watch opened beside the 10798-MiB kept pool (reserved 41014 MiB); the drop + empty inside ``pass_scope`` handed 10664 MiB back
(res_start 30350), and ``note_outside`` computed peak (41014, the time BEFORE the drop) - res_start (after it) - pool growth: the dropped pool became
"outside". Fix: ``pass_scope`` opens a peak watch at the pass start (same instant as res_start); ``note_outside`` reads it.

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pfpool_fix_1030 import MIB, env  # noqa: E402,F401 -- fixture
from flliper.srt import formhp_peak_watch as PW  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt.model_executor import vram_peak_window as vpw  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# the 230at figures (MiB)
RES_BEFORE = 41014     # reserved with the kept pool, CHUNK-FIT's decision watch opens here (PASS id=125 peak_reserved_mib)
KEPT_TOTAL = 10798     # PASS id=124 pool_after_mib
WHOLE_FREE = 10409     # the kept pool's wholly free segments (reserved fell by 10664 = whole + 255 general cache returned)
RES_START = 30350      # PASS id=125 res_start_mib
POOL_AFTER = 2012      # PASS id=125 pool_after_mib (fresh pool)
BESIDE = 28            # OUTTRACE id=125 outside_net_mib
SIDE = 348             # side_booked_mib
WS = 371               # the decode working set p90 (any value >= the 255 MiB returned reproduces outside 8049)


class _Alloc:
    """A caching allocator's reserved / allocated counters with torch's peak semantics (reset re-bases the peak to the current value)."""

    def __init__(self, fake, res_mib, alloc_mib=27802):
        self.res = res_mib * MIB
        self.alloc = alloc_mib * MIB
        self.peak_res = self.res
        self.peak_alloc = self.alloc
        self.back = 0
        c = fake.cuda
        c.memory_reserved = lambda *a, **k: self.res
        c.memory_allocated = lambda *a, **k: self.alloc
        c.max_memory_reserved = lambda *a, **k: self.peak_res
        c.max_memory_allocated = lambda *a, **k: self.peak_alloc
        split = c.split

        def stats(*a, **k):
            return {"inactive_split_bytes.all.current": split, "allocated_bytes.all.peak": self.peak_alloc,
                    "reserved_bytes.all.peak": self.peak_res, "allocated_bytes.all.current": self.alloc,
                    "reserved_bytes.all.current": self.res}

        c.memory_stats = stats

        def reset(*a, **k):
            self.peak_res, self.peak_alloc = self.res, self.alloc

        c.reset_peak_memory_stats = reset
        log = c.log

        def empty():
            log.append(("empty_cache",))
            self.res -= self.back
            self.back = 0

        c.empty_cache = empty

    def take(self, mib):
        self.res += int(mib) * MIB
        self.peak_res = max(self.peak_res, self.res)


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    for d in (pp._OUT_FORM, pp._OUT_FORM_CLEAN):
        d.clear()
    pp._OUTSIDE[:] = []
    for lst in (pp._WIDEN, pp._WIDEN_RET, pp._FRESH, pp._FRESH_ROWS, pp._RATIO, pp._PTS):
        lst[:] = []
    pp._DROP.update(want=False, assume=False)
    getattr(pp, "_PASS_PEAK", {}).update(watch=None, id=0)
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)))
    from flliper.srt import formhp_round_transient as frt

    monkeypatch.setattr(frt, "p90_bytes", lambda seats=None: WS * MIB)
    for n in ("FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET", "FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN", "FLLIPER_FORMHP_PFPOOL_DROP_OPTION"):
        monkeypatch.delenv(n, raising=False)
    saved = dict(vpw._STATE)
    yield
    vpw._STATE.clear()
    vpw._STATE.update(saved)
    getattr(pp, "_PASS_PEAK", {}).update(watch=None, id=0)
    pp._DROP.update(want=False, assume=False)
    for d in (pp._OUT_FORM, pp._OUT_FORM_CLEAN):
        d.clear()
    pp._OUTSIDE[:] = []
    for lst in (pp._WIDEN, pp._WIDEN_RET, pp._FRESH, pp._FRESH_ROWS, pp._RATIO, pp._PTS):
        lst[:] = []
    pp._LASTPASS.update(id=0, res_start=0, pool_start=0, pool_after=0, rows=0, emptied=0, cache_start=0, creep=0, ctx_end=0, returned=0)


def _kept_lend(fake, alloc):
    """The lend of passes 118-124: a kept pool sized for 4160 rows, 10798 MiB of which 10409 are wholly free segments."""
    with pp.pass_scope(4160, True) as used:
        assert used
        pp._KEPT["pass"].set(KEPT_TOTAL, KEPT_TOTAL)
    pp._KEPT["pass"].segments = [
        {"total_size": WHOLE_FREE * MIB, "blocks": [{"state": "inactive", "size": WHOLE_FREE * MIB}]},
        {"total_size": (KEPT_TOTAL - WHOLE_FREE) * MIB, "blocks": [{"state": "inactive", "size": 271 * MIB},
                                                                    {"state": "active_allocated", "size": (KEPT_TOTAL - WHOLE_FREE - 271) * MIB}]},
    ]
    assert pp._LEND["rows_max"] == 4160
    alloc.res = alloc.peak_res = RES_BEFORE * MIB


def _drop_pass(fake, alloc, rows=2560, beside=BESIDE, transient=0):
    """CHUNK-FIT decides with its watch open beside the kept pool, asks a SHRINK-DROP; the pass drops the pool (empty hands back 10664 MiB), cuts a
    fresh 2012-MiB pool and takes ``beside`` MiB outside it (``transient`` MiB more for a moment); then CHUNK-FIT's _collect hands its decision peak."""
    watch = PW.open_watch(fake.cuda)  # formhp_chunk_fit decide(): "re-bases the counter, survives every later re-base"
    pp.request_drop(True)
    alloc.back = RES_BEFORE * MIB - RES_START * MIB
    with pp.pass_scope(rows, True) as used:
        assert used
        assert alloc.res == RES_START * MIB  # the drop + empty ran before the pass
        alloc.take(POOL_AFTER + beside + transient)
        if transient:
            alloc.res -= transient * MIB  # freed inside the pass (stays a peak)
        pp._KEPT["pass"].set(POOL_AFTER, 0)
    _pa, peak_res = PW.read(watch, fake.cuda)
    PW.close(watch)
    return peak_res, pp.note_outside(int(peak_res), SIDE * MIB)


def test_repro_230at_pass125_the_dropped_pool_is_not_learned_as_outside(env):
    fake, _log = env
    alloc = _Alloc(fake, RES_BEFORE)
    _kept_lend(fake, alloc)
    peak_decision, out = _drop_pass(fake, alloc)
    lp = pp.last_pass()
    assert lp["dropped"] == 1 and lp["pool_start"] == 0 and lp["pool_after"] == POOL_AFTER * MIB and lp["res_start"] == RES_START * MIB
    assert lp["returned"] == (RES_BEFORE - RES_START - WHOLE_FREE) * MIB  # 255 MiB general cache, as in the log (8652 - 348 - 255 = 8049)
    # CHUNK-FIT's decision watch still holds the pre-drop peak (the pass watch's re-base folded into it): its own sample is unchanged
    assert peak_decision == RES_BEFORE * MIB
    # RED before the fix: out == 8049 MiB, outside_price_bytes(64) == 8049 MiB, widen_mib_per_row == 4.0297
    assert out == 0, out >> 20  # the pass's own excess: 2012 + 28 - 2012 = 28 MiB beside the pool, under its 348 MiB side books
    assert pp.outside_price_bytes(64, fresh=False) == 0  # the 64-row price of l.41286 carried "outside 8049"
    assert pp.outside_price_bytes(832, fresh=False) == 0
    assert pp.widen_mib_per_row() == pytest.approx((POOL_AFTER + BESIDE - SIDE) / 2560.0, rel=1e-6)  # 0.6609; was 4.0297
    assert pp.STATS["prepass_peak_mib"] == RES_BEFORE - (RES_START + POOL_AFTER + BESIDE)  # 8624 MiB named on the PASS line


def test_repro_230at_price_parts_for_64_rows_lose_the_8049_mib_term(env):
    fake, _log = env
    alloc = _Alloc(fake, RES_BEFORE)
    _kept_lend(fake, alloc)
    _drop_pass(fake, alloc)
    p = pp.price_parts(64)
    assert p["outside"] == 0  # RED before: 8049 MiB
    # a fresh 4160-row pass (wider than the new lend's 2560): never priced at 4.03 MiB/row x 4160 = 16764 MiB again
    assert pp._LEND["rows_max"] == 2560 and pp.fresh_pool_pass(4160)
    assert pp.price_parts(4160)["widen"] < int(0.7 * 4160) * MIB


def test_danger_the_pass_own_outside_is_still_learned_after_a_drop(env):
    """OOM direction: what the pass really takes beside its pool after the drop (230at id=76: the swap streams +732 MiB) is learned in full, and a transient
    peak inside the pass counts (the peak, never the reserved at the end)."""
    fake, _log = env
    alloc = _Alloc(fake, RES_BEFORE)
    _kept_lend(fake, alloc)
    _peak, out = _drop_pass(fake, alloc, beside=740, transient=300)
    assert out == (740 + 300 - SIDE - min(255, WS)) * MIB  # 437 MiB: the pass's own beside-pool bytes and its transient, side books and the re-take off
    assert pp.outside_price_bytes(64, fresh=False) == out
    assert pp.widen_mib_per_row() == pytest.approx((POOL_AFTER + 740 + 300 - SIDE) / 2560.0, rel=1e-6)


def test_a_pass_without_a_drop_reads_the_same_as_before(env):
    """No drop, no empty: the pass's own peak IS the decision's peak (the pass is the largest thing in the window) -- unchanged reading."""
    fake, _log = env
    alloc = _Alloc(fake, RES_BEFORE)
    _kept_lend(fake, alloc)
    watch = PW.open_watch(fake.cuda)
    with pp.pass_scope(2048, True) as used:
        assert used
        alloc.take(500)  # beside the kept pool (the pool serves its own allocations: no growth)
    _pa, peak_res = PW.read(watch, fake.cuda)
    PW.close(watch)
    out = pp.note_outside(int(peak_res), SIDE * MIB)
    assert peak_res == (RES_BEFORE + 500) * MIB
    assert out == (500 - SIDE) * MIB and pp.STATS["prepass_peak_mib"] == 0


def test_the_pdflip_vram_peak_window_keeps_its_peak_across_the_pass_watch(env):
    fake, _log = env
    alloc = _Alloc(fake, RES_BEFORE)
    _kept_lend(fake, alloc)
    vpw._STATE["t0"] = 1.0  # a window is open
    vpw._STATE.pop("carry_reserved", None)
    _drop_pass(fake, alloc)
    assert int(vpw._STATE["carry_reserved"]) >= RES_BEFORE * MIB  # its close reports the pre-drop peak it saw
    assert int(vpw._STATE["shadow_reserved"]) >= RES_BEFORE * MIB


def test_no_counter_no_watch_the_decision_peak_as_before(env):
    """A torch without the peak counter (the other CPU tests' fake): no pass watch, the reading is the decision's peak."""
    fake, _log = env
    with pp.pass_scope(2048, True) as used:
        assert used
        pp._KEPT["pass"].set(1000, 1000)
    assert getattr(pp, "_PASS_PEAK", {}).get("watch") is None
