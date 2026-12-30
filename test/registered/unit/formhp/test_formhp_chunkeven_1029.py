# SPDX-License-Identifier: Apache-2.0
"""formhp-basaltpf-1029: Basalt's prompt chunk rule in the Form B host's chunk fit. CPU only.

formb183l (``boot_..._f49a81e1a6_1029_065234.D.log``) read the latte 32k prompt (32803 rows) as 16384 + 15296 + 1123 rows
(TTFT 7.60 s) and, one request earlier, as 12480 + 9728 + 10560 + 35 rows (TTFT 7.93 s): the width of
every pass was the greedy "largest chunk that fits now", the card lost ~300 MiB per 16k chunk, and the 2-chunk deadband
refused the room top-up ("stay at 6726 MiB for a 16384-row chunk (fits 15296, remaining 16419): saves 0 chunk(s) < 2"). Basalt
b9f9b125 reads the same prompt in the fewest equal parts (src/program/multi_gpu_plan.cpp:322 prompt_one_card_chunks) out of a
loan sized once for the read (generate.cpp lend()): 16384 + 16420, 4.87-4.97 s.

Pinned (one file, plain pytest, never -n):
  * the even rule on the formb183l shapes and its invariants (the boot self-test's table);
  * decide(): a rest above the fit runs in equal parts, a tail <= the graph buckets stays greedy, a rest that fits is one
    pass, the switch off is greedy;
  * room(): a room already lent tops up past the deadband when it saves a chunk (a tiny tail counted as none); a new lend
    keeps the deadband; a top-up above FLLIPER_FORMHP_ROOM_TOPUP_MAX_MIB keeps it too;
  * the room's rest is the sum of the seatable requests, at most --max-prefill-tokens, never below the longest one.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the rule
# ---------------------------------------------------------------------------------------------------------------------------
def test_selftest_table_passes():
    ok, text = cf.even_selftest()
    assert ok, text
    assert "32803@16384:16384x2+35" in text and "16419@15296:8256+8163" in text


@pytest.mark.parametrize("rem,fit,want", [
    (32803, 16384, (16384, 3, 35, "tiny-tail")),  # formb183l rep1 chunk 1
    (16419, 15296, (8256, 2, 8163, "even")),  # rep1 chunk 2: was 15296 + 1123
    (32803, 12480, (10944, 3, 10915, "even")),  # rep0 chunk 1: was 12480 + 9728 + 10560 + 35
    (16419, 16384, (16384, 2, 35, "tiny-tail")),  # the 16k prompt under the 16384 cap stays 16384 + 35 (P3 finding (1))
    (16419, 18432, (18432, 1, 16419, "one")),  # P3's 18432 cap: ONE part
    (32803, 18944, (16448, 2, 16355, "even")),
])
def test_even_width_on_the_formb183l_shapes(rem, fit, want):
    assert cf.even_width(rem, fit, 64, 256) == want


def test_even_width_invariants_over_a_grid():
    for rem in range(65, 70000, 997):
        for fit in (64, 100, 512, 1088, 1697, 4096, 9810, 9904, 15296, 16384, 18432, 32768):   # (experts-1225: some are no number of pages)
            w, n, last, rule = cf.even_width(rem, fit, 64, 256)
            assert w <= fit and 0 < last <= w and (n - 1) * w + last == rem, (rem, fit, w, n, last, rule)
            assert n == (-(-rem // (fit // 64 * 64)) if rem > fit else 1), (rem, fit, n)
            assert n == 1 or w % 64 == 0, (rem, fit, w)          # a part that is not the last ends with a page
            assert rule != "tiny-tail" or last <= 256


def test_a_fit_below_a_page_still_reads():
    assert cf.even_width(1000, 40, 64, 256)[0] == 40             # (nothing to round down to: the adder waits for a page)


def test_chunks_eff_counts_a_tiny_tail_as_none():
    assert cf.chunks_eff(16419, 16384, 256) == 1
    assert cf.chunks_eff(16419, 15296, 256) == 2
    assert cf.chunks_eff(32803, 16384, 256) == 2
    assert cf.chunks_eff(100, 16384, 256) == 1


# ---------------------------------------------------------------------------------------------------------------------------
# 2. decide()
# ---------------------------------------------------------------------------------------------------------------------------
class _Torch:
    class cuda:
        free = 6105 * MIB
        reserved = 0
        alloc = 0
        peak = 0

        @staticmethod
        def mem_get_info():
            return _Torch.cuda.free, 32607 * MIB

        @staticmethod
        def memory_reserved():
            return _Torch.cuda.reserved

        @staticmethod
        def memory_allocated():
            return _Torch.cuda.alloc

        @staticmethod
        def max_memory_reserved():
            return _Torch.cuda.reserved

        @staticmethod
        def max_memory_allocated():
            return _Torch.cuda.peak

        @staticmethod
        def reset_peak_memory_stats():
            _Torch.cuda.peak = _Torch.cuda.alloc


@pytest.fixture
def fit_at(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _Torch)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0))
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_EVEN", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS", raising=False)

    def make(rows, cap=16384):
        monkeypatch.setattr(cf, "fit_rows", lambda *a, **k: rows)
        return cf.ChunkFit(cap, 64)

    return make


def test_repro_formb183l_rep1_second_chunk_runs_two_equal_parts_not_a_1123_row_tail(fit_at):
    f = fit_at(15296)
    assert f.decide(1, first_rem=16419) == 8256
    assert f.last_even == (8256, 2, 8163, "even") and f.even_passes == 1


def test_repro_formb183l_rep0_first_chunk_runs_three_equal_parts(fit_at):
    assert fit_at(12480).decide(1, first_rem=32803) == 10944


def test_a_graph_bucket_tail_stays_greedy(fit_at):
    assert fit_at(16384).decide(1, first_rem=32803) == 16384  # 16384 + 16384 + 35
    assert fit_at(16384).decide(1, first_rem=16419) == 16384  # 16384 + 35


def test_a_rest_that_fits_and_no_forecast_are_unchanged(fit_at):
    assert fit_at(16384).decide(1, first_rem=8226) == 16384
    assert fit_at(15296).decide(1) == 15296
    f = fit_at(15296)
    assert f.decide(1, first_rem=8000, more_waiting=True) == 15296  # the adder fills the rest with the next request


def test_switch_off_is_greedy(fit_at, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_EVEN", "0")
    assert fit_at(15296).decide(1, first_rem=16419) == 15296


def test_the_fit_bookkeeping_keeps_the_fit(fit_at):
    f = fit_at(15296)
    f.decide(7, first_rem=16419)
    assert f._last[0] == 15296  # the floor / sample pair the ran rows with the FIT, as before


def test_a_failed_selftest_turns_the_rule_off(fit_at, monkeypatch):
    monkeypatch.setattr(cf, "even_selftest", lambda: (False, "FAILED (test)"))
    f = fit_at(15296)
    assert not f.even_on and f.decide(1, first_rem=16419) == 15296


# ---------------------------------------------------------------------------------------------------------------------------
# 3. room(): the top-up of a lent room
# ---------------------------------------------------------------------------------------------------------------------------
class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self, transient_mib):
        self.transient = transient_mib * MIB
        self.k = 93
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []

    def set_transient(self, n):
        self.transient = int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=120.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _room_fit(monkeypatch, held_mib, avail_mib, cost_ms=None):
    """A chunk fit whose last decision saw ``avail_mib``; the need of a chunk is rows x 0.25 MiB (16384 rows = 4096 MiB)."""
    ex = _Ex(held_mib)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [])
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: int(rows) * MIB // 4)
    monkeypatch.setattr(cf, "_room_drift_bytes", lambda *a, **k: 0, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_TOPUP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_TOPUP_MAX_MIB", raising=False)
    f = cf.ChunkFit(16384, 64)
    f._avail = avail_mib * MIB
    f.room_cost_ms = cost_ms
    return f, ex


def test_repro_formb183l_07_07_02_a_lent_room_tops_up_to_keep_its_width(monkeypatch, caplog):
    # held 6726 MiB, the card lost ~300 MiB: 16384 rows need 4096 MiB + the near-OOM line, the avail holds 4000 MiB
    f, ex = _room_fit(monkeypatch, 6726, 4000, cost_ms=5000.0)  # a full-lend balance that would refuse
    with caplog.at_level("INFO"):
        f.room(8256, 16419, decode_live=False, long_queued=False)
    assert ex.transient > 6726 * MIB and f.last_room_grow and f.room_topups == 1
    assert any("prefill top-up +496 MiB (saves 1 chunk(s)" in r.getMessage() for r in caplog.records)


def test_a_new_lend_keeps_the_deadband(monkeypatch):
    f, ex = _room_fit(monkeypatch, 0, 4000)
    f.room(8256, 16419, decode_live=False, long_queued=False)  # 2 -> 2 chunks by count: no new lend
    assert ex.transient == 0 and f.room_topups == 0


def test_a_top_up_above_its_cap_keeps_the_deadband(monkeypatch):
    f, ex = _room_fit(monkeypatch, 6726, 4000)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_TOPUP_MAX_MIB", "64")
    f.room(8256, 16419, decode_live=False, long_queued=False)
    assert ex.transient == 6726 * MIB and f.room_topups == 0


def test_top_up_switch_off_is_the_deadband(monkeypatch):
    f, ex = _room_fit(monkeypatch, 6726, 4000)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_TOPUP", "0")
    f.room(8256, 16419, decode_live=False, long_queued=False)
    assert ex.transient == 6726 * MIB


def test_a_top_up_that_saves_nothing_is_none(monkeypatch):
    f, _ex = _room_fit(monkeypatch, 6726, 4000)
    assert f._room_topup(6726 * MIB, 6900 * MIB, 16384, 16384, 16419) == 0  # already 16384 + 35
    assert f._room_topup(6726 * MIB, 6900 * MIB, 8256, 16384, 16419) == 1
    assert f._room_topup(0, 6900 * MIB, 8256, 16384, 16419) == 0  # nothing lent: a new lend


# ---------------------------------------------------------------------------------------------------------------------------
# 4. the room's rest: the sum of the seatable requests
# ---------------------------------------------------------------------------------------------------------------------------
def test_room_rest_is_the_sum_capped_by_max_prefill_tokens(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_SUM", raising=False)
    s = types.SimpleNamespace(max_prefill_tokens=16384)
    assert hooks.room_rest_sum(s, 4132, 6 * 4132) == 16384  # the bs6 burst: was 4132
    assert hooks.room_rest_sum(s, 4132, 2 * 4132) == 8264
    assert hooks.room_rest_sum(s, 32803, 32803 + 4132) == 32803  # never below the longest single rest
    assert hooks.room_rest_sum(types.SimpleNamespace(), 4132, 6 * 4132) == 4132  # no ceiling known: the max


def test_room_rest_sum_switch_off_is_the_max(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SUM", "0")
    assert hooks.room_rest_sum(types.SimpleNamespace(max_prefill_tokens=16384), 4132, 6 * 4132) == 4132


# ---------------------------------------------------------------------------------------------------------------------------
# 5. ds41-1227: a model whose upper blocks compute a prompt's last rows alone (set_prompt_end)
# ---------------------------------------------------------------------------------------------------------------------------
END = 2541                                                      # DeepSeek-V4.1: 1 + 20 blocks x 127


@pytest.fixture
def end(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS", raising=False)
    monkeypatch.setitem(cf.PROMPT_END, "rows", END)


def test_without_a_models_word_a_prompt_is_cut_as_before(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS", raising=False)
    assert cf.PROMPT_END["rows"] == 0 and cf.even_tiny_rows() == 256
    for rem in range(100, 40000, 397):
        for fit in (640, 2993, 5842, 8192, 16384):
            for page in (1, 64):
                assert cf.prompt_width(rem, fit, page) == cf.even_width(rem, fit, page, 256)


@pytest.mark.parametrize("first,second", [(8192, 5572), (7679, 5973), (6585, 5842)])
def test_the_second_prompt_of_starts_35_to_37_takes_two_passes(end, first, second):
    """11 970 rows; what fitted at the first and at the second decision. 5985 + 5985 did not go through: a third pass each time."""
    assert cf.even_width(11970, first, 1, 256)[0] == 5985 > second
    w, n, last, rule = cf.prompt_width(11970, first, 1)
    assert (n, rule) == (2, "ahead") and w + last == 11970 and END <= last <= second and w <= first


def test_a_small_rest_is_left_to_no_pass_of_its_own(end, monkeypatch):
    assert cf.even_tiny_rows() == 0
    assert cf.prompt_width(5985, 5842, 1) == (3444, 2, END, "ahead")              # was 5842 + 143: 5.2 s of start 37
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS", "200")               # a threshold set by hand stands
    assert cf.even_tiny_rows() == 200 and cf.prompt_width(5985, 5842, 1) == (5842, 2, 143, "tiny-tail")


def test_never_a_pass_more_and_the_last_one_holds_the_end(end):
    for total in range(300, 60000, 311):
        for fit in (1200, END, 2700, 3749, 4434, 5985, 7169, 8192):
            for page in (1, 64):
                rem, parts = total, []
                while rem > 0:
                    w = rem if rem <= fit else cf.prompt_width(rem, fit, page)[0]
                    assert 0 < w <= min(rem, fit)
                    parts.append(w)
                    rem -= w
                assert len(parts) <= -(-total // (fit // page * page)), (total, fit, page, parts)
                if len(parts) > 1 and fit >= END + page and total > END + page:
                    assert parts[-1] >= END, (total, fit, page, parts)


def test_the_decision_and_the_room_know_the_same_width(end, fit_at, monkeypatch):
    f = fit_at(6585, cap=8192)
    assert f.decide(1, first_rem=11970) == 6272 and f.last_even == (6272, 2, 5698, "ahead")
    assert f._carried_rows(6585, 11970, False) == 6272
    f, _ex = _room_fit(monkeypatch, 6726, 4000)
    assert f._room_topup(6726 * MIB, 6900 * MIB, 5842, 5985, 5985) == 1            # what keeps the rest in one pass is worth a grow ...
    monkeypatch.setitem(cf.PROMPT_END, "rows", 0)
    assert f._room_topup(6726 * MIB, 6900 * MIB, 5842, 5985, 5985) == 0            # ... and nothing where a graph takes a small tail
