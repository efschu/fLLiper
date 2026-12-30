# SPDX-License-Identifier: Apache-2.0
"""formhp-chunk64-1029: no 64-row prefill chunk where waiting for the victims' copies (or lending a small room) is cheaper.

Evidence: formb196 (``boot_weg2_dkrnfnvfp4bbar1sw310291705_df870e2fcb_1029_170559.D.log``, TP0, agent load):
1026 of 1213 prefill chunks ran at <= 64 rows (~0.30 s each, ~220 tok/s).

(A) KV-AHEAD refusal, 345 chunks / 112 s: "FORMHP-CHUNK-ROOM host expert slots give 5340 MiB (was 156) for a
    16384-row chunk (fits 64, remaining 34635) -> ElasticRefused: KV-AHEAD: 939 of 2304 victim(s) have no CPU copy yet (at
    most 48 are copied on the scheduler thread)". A decode ran (#running-req 1), so ``room_quiet`` was False and the bound
    stayed 48 -- "the round must not wait". But the round waited anyway: ten 64-row chunks ran back to back (rounds
    41148-41157, no decode round between them, chunked_req has priority) while the copy-down wrote 1470 rows in 3658 ms
    (2.2 ms/victim beside the chunks); then "converted=41 sync_ms=298.6" and one 16384-row chunk. Converting the 939 on the
    scheduler thread costs ~1.36 ms each (154 room grows, 29.10. boots) = ~1.3 s, the mini-chunk path cost 3.3 s for 640 rows.
(B) small rest, 463 chunks / 145 s: a 551-row rest of a 13120-token-cached request ran as 9 x 64 rows
    (~365 ms each): ``target < ROOM_MIN_ROWS`` (1024) lent no room at all, the card had 90-630 MiB avail beside the experts.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_kvahead_1027 as ka  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_reset_boot = ka._reset_boot  # the KV-AHEAD fixture: ahead on, sync budget 0

MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------------
# (A) the price: convert now vs. narrow chunks while the copy-down runs
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb196_1953_waiting_for_939_copies_beats_ten_64_row_chunks():
    # Line a 394 ms, b 168.2 ms/1k rows; 939 victims without a copy; fits 64; remaining 34635; target 16384
    ok, why = cf.copy_wait_price(939, 64, 34635, 16384, 64, line=(394.0, 0.1682), conv_ms=1.36, bg_ms=2.2)
    assert ok, why
    assert "convert 939" in why and "1277 ms" in why  # 939 x 1.36 ms on the scheduler thread


def test_a_wide_chunk_without_the_room_is_kept_when_waiting_costs_more():
    # 12000 rows fit without the room, 13000 remain: two chunks of 12000 + 1000 while 2000 copies run beside them is cheaper
    # than a 2.7 s wait on the scheduler thread for one 13000-row chunk
    ok, why = cf.copy_wait_price(2000, 12000, 13000, 16384, 64, line=(394.0, 0.1682), conv_ms=1.36, bg_ms=2.2)
    assert not ok, why
    assert "narrow" in why


def test_q1_must1_a_copy_down_almost_done_is_not_waited_for():
    """Q1-1029 MUSS 1 (mutant CA1: the ETA bound on k removed = every narrow chunk of the rest counted -> always wait): the
    copy-down finishes within one narrow chunk (500 victims x 0.1 ms = 50 ms), so one 64-row chunk and then the full width
    beats 680 ms of conversion on the scheduler thread, however long the rest."""
    ok, why = cf.copy_wait_price(500, 64, 34635, 16384, 64, line=(394.0, 0.1682), conv_ms=1.36, bg_ms=0.1)
    assert not ok, why
    assert "1 narrow chunk(s)" in why


def test_a_rest_the_narrow_width_finishes_quickly_is_not_waited_for():
    # 128 rows remain at a 64-row fit: two narrow chunks; 900 conversions would cost more than both
    ok, _why = cf.copy_wait_price(900, 64, 128, 128, 64, line=(394.0, 0.1682), conv_ms=1.36, bg_ms=2.2)
    assert not ok


def test_unmeasured_prices_use_named_seeds():
    ok, why = cf.copy_wait_price(500, 64, 20000, 16384, 64, line=None, conv_ms=None, bg_ms=None)
    assert ok and "seed" in why


def test_convert_ms_is_the_measured_slope_and_the_copy_down_ms_an_ewma(monkeypatch):
    monkeypatch.setattr(ke, "CONVERT_PTS", [])
    monkeypatch.setattr(ke, "COPYDOWN_MS", [0.0, 0])
    assert ke.convert_ms_per_victim()[0] == ke.CONVERT_MS_SEED
    for c in (0, 40, 80, 150, 250, 350, 450, 500, 41, 300):
        ke.note_convert(c, 145.0 + 1.36 * c)
    ms, src = ke.convert_ms_per_victim()
    assert abs(ms - 1.36) < 1e-6 and "measured" in src
    assert ke.copydown_ms_per_victim()[0] == ke.COPYDOWN_MS_SEED
    ke.note_copydown(1470, 3658.2)  # FORMHP-KV-AHEAD copy rows=1470 ms=3658.2
    ms2, src2 = ke.copydown_ms_per_victim()
    assert abs(ms2 - 3658.2 / 1470) < 1e-6 and "measured" in src2
    ke.note_copydown(5, 100.0)  # too few rows to be a rate
    assert abs(ke.copydown_ms_per_victim()[0] - ms2) < 1e-9


# ---------------------------------------------------------------------------------------------------------------------------
# (A) the executor: a priced wait converts beside a decode instead of refusing
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb196_room_beside_a_decode_converts_when_waiting_is_cheaper(caplog):
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False  # a decode runs: the sync bound stays (0 in this fixture, 48 in the boot)
    asked = []

    def price(conv, n_vic, ready_bytes=0):
        asked.append((conv, n_vic))
        return True, "test: waiting is cheaper"

    ex.room_wait = price
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = ex.set_transient(500)
    # (formhp-lendnocpu-1108: the priced wait may write the copies in front of the grow -- standby -- instead of converting at it; either way every victim has its copy)
    assert ch is not None and ex.transient == 500 and ch.converted + ch.standby == ch.demoted > 0
    assert asked and asked[0][0] > 0
    # (the first ask starts the copy-down itself, formhp-kvahead-1110 K2: then nothing is left to convert when the price has said yes)
    assert ex.counters.get("room_copy_wait", 0) + ex.counters.get("room_inflight", 0) + ex.counters.get("ahead_jobs", 0) >= 1


def test_a_priced_refusal_keeps_the_kv_ahead_refusal_and_names_the_price():
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.room_wait = lambda conv, n_vic, **k: (False, "narrow chunks cheaper (test)")
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD") as ei:
        ex.set_transient(500)
    assert "narrow chunks cheaper (test)" in str(ei.value) and ke.is_ahead_refusal(ei.value)
    assert ex.transient == 0


def test_switch_off_refuses_as_before(monkeypatch):
    monkeypatch.setattr(ke, "room_copy_wait_on", lambda: False)
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.room_wait = lambda conv, n_vic, **k: (True, "would wait")
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        ex.set_transient(500)


def test_env_default_on_and_off(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_COPY_WAIT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_SMALL_REST", raising=False)
    assert ke.room_copy_wait_on() and cf.room_small_rest_on()
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_COPY_WAIT", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SMALL_REST", "0")
    assert not ke.room_copy_wait_on() and not cf.room_small_rest_on()


# ---------------------------------------------------------------------------------------------------------------------------
# ChunkFit.room: hands the price to the executor for its grow only, and lends a small rest its room
# ---------------------------------------------------------------------------------------------------------------------------
class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self):
        self.transient = 0
        self.k = 74
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.waits = []
        self.room_wait = None

    def set_transient(self, n):
        self.waits.append(self.room_wait)
        self.transient = int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=120.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _rounds(fixed=394.0, per_tok=0.168, toks=(64, 64, 200, 500, 900, 1500, 2500, 4000, 9000, 16384)):
    return [(t, fixed + per_tok * t) for t in toks]


def _fit(monkeypatch, avail_mib=146):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", _rounds())
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    ex = _Ex()
    monkeypatch.setattr(ke, "installed", lambda: ex)
    f = cf.ChunkFit(16384, 64)
    f._avail = avail_mib * MIB
    return f, ex


def test_room_hands_its_price_to_the_grow_and_takes_it_back(monkeypatch):
    f, ex = _fit(monkeypatch)
    f.room(64, 34635, decode_live=True, long_queued=False)
    assert ex.sets and ex.transient > 0
    assert callable(ex.waits[0]) and ex.room_wait is None  # only for this grow
    ok, why = ex.waits[0](939, 2304)
    assert ok and "convert 939" in why


def test_repro_formb196_1930_a_small_rest_gets_its_room(monkeypatch, caplog):
    # A 551-row rest at a 64-row fit (avail 90-630 MiB) ran 9 chunks of 64 rows; one 576-row chunk saves 8 of them
    f, ex = _fit(monkeypatch)
    with caplog.at_level("INFO"):
        f.room(64, 551, decode_live=True, long_queued=False)
    assert ex.sets and ex.transient > 0, "a small rest must get its room (was: target < ROOM_MIN_ROWS -> no room)"
    assert f.last_room_grow
    assert any("cause=prefill-small" in r.getMessage() for r in caplog.records)


def test_small_rest_switch_off_lends_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SMALL_REST", "0")
    f, ex = _fit(monkeypatch)
    f.room(64, 551, decode_live=True, long_queued=False)
    assert ex.sets == [] and ex.transient == 0


def test_a_small_rest_that_saves_too_few_chunks_lends_nothing(monkeypatch):
    f, ex = _fit(monkeypatch)
    f.room(64, 100, decode_live=True, long_queued=False)  # 2 chunks -> 1: saves 1 < 2 (the deadband)
    assert ex.sets == []


def test_a_small_rest_that_fits_lends_nothing(monkeypatch):
    f, ex = _fit(monkeypatch)
    f.room(1024, 551, decode_live=True, long_queued=False)  # fits as it is
    assert ex.sets == []


# ---------------------------------------------------------------------------------------------------------------------------
# Q1-1029 SOLL 2-5
# ---------------------------------------------------------------------------------------------------------------------------
def test_q1_soll2_the_price_is_asked_after_the_partial_check_with_its_ready_bytes():
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.ahead_target(4)  # the 2 coldest victims per layer get copies: 400 of 500 B ready
    ex.ahead_pump()
    ex.ahead_pump(now=100.1)
    seen = []

    def price(conv, n_vic, ready_bytes=0):
        seen.append(ready_bytes)
        return False, "narrow: partial width cheaper (test)"

    ex.room_wait = price
    ch = ex.set_transient(500)
    assert seen == [400], seen  # the partial room's bytes reach the price
    assert ex.transient == 400 and ch.converted == 0 and "partial=" in ch.note and "partial width cheaper" in ch.note


def test_q1_soll2_no_partial_ready_prices_with_zero_ready_bytes():
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    seen = []
    ex.room_wait = lambda conv, n_vic, ready_bytes=0: seen.append(ready_bytes) or (True, "wait (test)")
    ch = ex.set_transient(500)
    assert seen == [0] and ex.transient == 500 and ch.converted + ch.standby == ch.demoted > 0


def test_q1_soll4_a_wait_beyond_its_bound_lends_a_partial_room(monkeypatch, caplog):
    monkeypatch.setattr(ke, "room_copy_wait_max_ms", lambda: 1.0)
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (1.4, "seed"))
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.ahead_target(5)  # only the coldest victim per layer has a copy: a 0-conversion partial room of 200 B
    ex.ahead_pump()
    ex.ahead_pump(now=100.1)
    ex.room_wait = lambda conv, n_vic, ready_bytes=0: (True, "wait (test)")
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = ex.set_transient(700)
    assert ex.transient == 200 and "wait-capped" in ch.note and ex.counters.get("room_copy_wait_capped") == 1
    assert ex._ahead is not None and ex._ahead["urgent"]  # the rest is the target


def test_q1_soll4_the_bound_is_soft_when_no_partial_room_pays(monkeypatch):
    monkeypatch.setattr(ke, "room_copy_wait_max_ms", lambda: 1.0)
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (1.4, "seed"))
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.room_wait = lambda conv, n_vic, ready_bytes=0: (True, "wait (test)")
    ch = ex.set_transient(500)  # no copies at all: the whole wait runs, never a refusal for the bound
    assert ex.transient == 500 and ch.converted + ch.standby == ch.demoted > 0


def test_q1_soll4_only_room_grows_feed_the_convert_fit_and_the_lower_bound(monkeypatch):
    monkeypatch.setattr(ke, "CONVERT_PTS", [])
    w = ka._world()
    ex = w.ex
    ex._ahead_line(ke.Change("grow", 0, 0, 6, 5, converted=10, ms=50.0), "stage", "", 0)
    assert ke.CONVERT_PTS == []
    ex._ahead_line(ke.Change("grow", 0, 0, 6, 5, converted=10, ms=50.0), "room", "", 0)
    assert ke.CONVERT_PTS == [(10, 50.0)]
    monkeypatch.setattr(ke, "CONVERT_PTS", [(c, 145.0 + 0.2 * c) for c in range(0, 400, 40)])
    assert ke.convert_ms_per_victim() == (ke.CONVERT_MS_SEED, "seed")  # 7x below the seed: not believed


def test_q1_soll3_the_price_uses_the_width_the_capped_want_buys(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")  # formhp-paket-p-1104: this pins the old gates (a long rest now gets the long-rest room, test_formhp_paket_p_1104)
    got = []
    monkeypatch.setattr(cf, "copy_wait_price", lambda conv, rf, rem, tgt, pg: got.append((rf, tgt)) or (True, "t"))
    f, ex = _fit(monkeypatch, avail_mib=146)
    monkeypatch.setattr(f, "room_cap_bytes", lambda *a, **k: 1500 * MIB)  # far below a 16384-row chunk's lack
    f.room(64, 34635, decode_live=True, long_queued=False)
    assert ex.sets and ex.transient == 1500 * MIB
    ex.waits[0](939, 2304)
    rf, tgt = got[-1]
    assert rf == 64 and 64 < tgt < 16384 and tgt == f._rows_for_extra(1500 * MIB, 16384)
    ex.waits[0](939, 2304, ready_bytes=1000 * MIB)
    rf2, tgt2 = got[-1]
    assert 64 < rf2 < tgt2 == tgt


def test_q1_soll5_a_small_rest_is_refused_by_the_measured_lend_balance(monkeypatch):
    """mutant CB2 (the lend balance skipped for a small rest) must turn this red: 8 saved chunks x 394 ms = 3152 ms <= a
    measured lend cost of 5000 ms."""
    f, ex = _fit(monkeypatch)
    f.room_cost_ms = 5000.0
    f.room(64, 551, decode_live=False, long_queued=False)
    assert ex.sets == [] and f.room_balance_refusals == 1


def test_q1_soll5_a_small_rest_is_refused_by_the_decode_balance(monkeypatch):
    """mutant CB1 (the decode balance skipped for a small rest) must turn this red: a 200-row rest at a 64-row fit saves 3
    chunks x 10 ms = 30 ms against the decode's full cold share over the lend (10 + 1.0 x 200 = 210 ms)."""
    f, ex = _fit(monkeypatch)
    monkeypatch.setattr(cf, "chunk_line", lambda points=None: (10.0, 1.0))
    monkeypatch.setattr(cf, "chunk_fixed_ms", lambda points=None: None)
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: 1.0)
    f.room(64, 200, decode_live=True, long_queued=False)
    assert ex.sets == [] and f.room_decode_refusals == 1
    f.room(64, 200, decode_live=False, long_queued=False)  # no decode: lent
    assert ex.sets and ex.transient > 0
