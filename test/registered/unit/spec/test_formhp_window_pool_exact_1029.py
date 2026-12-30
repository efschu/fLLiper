"""formhp-drafter-1029: the Form B DFlash window pool booked by its real need.

Boot 190b (boot_weg2_dkrnfnvfp4bbar1sw310291147_4cf36229e4_1029_114814.D.log, host rank 0):
  "DFLASH small solo draft pool ACTIVE: ctx cap 2048 ..., 110641 draft slots"
  "PDFLIP-WINDOW-POOL KV charge: rank 0 draft-KV part 10240 B/token ... (W=2048, 110641 draft slots) ... draft reserve
   1081 MiB taken off the pool budget instead"
  "FORMHP-PLAN post dflash2_draft_kv_gib = 1.056 GiB"
110641 = 1 + (chunk 16384 + W 2048 + block 8) x max_running 6: the prefill chunk counted once PER running request. One
prefill forward writes at most --chunked-prefill-size rows IN ALL, so the round need is 1 + 16384 + 6 x 2056 = 28721
rows (280 MiB). These tests bind the formula, the margin resolver, the planner/worker agreement, the boot self-test on
the real mapper, and the danger direction: a live decode window must not lose a row at the exact size (the reclaim
order that keeps it, and the mutant without it). CPU only.
"""

import inspect
import os
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.speculative import dflash_solo_pool as sp
from flliper.srt.speculative.dflash_solo_pool import (
    DraftKVSlotMapper,
    selftest_round_capacity,
    solo_pool_draft_slots,
    window_pool_chunk_margin,
    window_pool_round_need,
)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

W, BLOCK, MRR, CHUNK, FACTOR = 2048, 8, 6, 16384, 2.0
DRAFT_CELL = 5 * 8 * (128 + 128) * 1  # 10240 B/token (5-layer fp8 DFlash2 drafter)
PAGE = 64


def _sa(**kw):
    d = dict(speculative_draft_window_size=W, page_size=PAGE, speculative_num_draft_tokens=BLOCK,
             max_running_requests=MRR, chunked_prefill_size=CHUNK, kv_cache_dtype="fp8_e4m3",
             enable_hierarchical_cache=True, max_total_tokens=524288)
    d.update(kw)
    return SimpleNamespace(**d)


@pytest.fixture
def exact_env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_HICACHE_DRAFT_TIER", "off")
    monkeypatch.delenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", raising=False)
    monkeypatch.delenv("FLLIPER_DFLASH_SOLO_POOL_FACTOR", raising=False)


# --- 1. the formula ---------------------------------------------------------------------------------------------------
def test_boot190b_numbers():
    assert solo_pool_draft_slots(W, BLOCK, MRR, FACTOR, CHUNK, exact=False) == 110641  # the 190b log, verbatim
    assert solo_pool_draft_slots(W, BLOCK, MRR, FACTOR, CHUNK, exact=True) == 28721
    assert window_pool_round_need(W, BLOCK, MRR, CHUNK) == 28721
    # MiB at the drafter's cell, with the pool's padding page: 1081 (the log's "draft reserve") -> 281
    assert ((110641 + PAGE) * DRAFT_CELL) >> 20 == 1081
    assert ((28721 + PAGE) * DRAFT_CELL) >> 20 == 281


def test_both_forms_agree_at_one_running_request():
    # review 26.10. RISK-1 wrote the margin at mrr 1 (formb11: 6149 slots); there the two forms are the same number
    assert solo_pool_draft_slots(2048, 4, 1, 2.0, 4096, exact=True) == 6149
    assert solo_pool_draft_slots(2048, 4, 1, 2.0, 4096, exact=False) == 6149


def test_factor_term_still_wins_when_larger_and_no_chunk_is_unchanged():
    assert solo_pool_draft_slots(W, BLOCK, MRR, 4.0, CHUNK, exact=True) == 1 + (W + BLOCK) * MRR * 4  # 49345 > 28721
    for ex in (True, False, None):
        assert solo_pool_draft_slots(W, BLOCK, MRR, FACTOR, 0, exact=ex) == 24673  # 27B / non-formhp path


def test_env_selects_the_form_when_exact_is_none(monkeypatch):
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "0")
    assert solo_pool_draft_slots(W, BLOCK, MRR, FACTOR, CHUNK) == 110641
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "1")
    assert solo_pool_draft_slots(W, BLOCK, MRR, FACTOR, CHUNK) == 28721
    monkeypatch.delenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT")
    assert solo_pool_draft_slots(W, BLOCK, MRR, FACTOR, CHUNK) == 28721  # default ON


# --- 2. which form applies --------------------------------------------------------------------------------------------
def test_margin_resolver(exact_env, monkeypatch):
    assert window_pool_chunk_margin(_sa()) == (CHUNK, "exact")  # NF: HiCache on, draft tier off
    assert window_pool_chunk_margin(_sa(enable_hierarchical_cache=False)) == (CHUNK, "exact")
    assert window_pool_chunk_margin(_sa(chunked_prefill_size=-1)) == (0, "legacy: no chunked prefill")
    monkeypatch.setenv("FLLIPER_PDFLIP_HICACHE_DRAFT_TIER", "auto")  # a restore can write a whole prefix at once
    c, why = window_pool_chunk_margin(_sa())
    assert c == CHUNK and why.startswith("legacy: HiCache draft tier on")
    monkeypatch.setenv("FLLIPER_PDFLIP_HICACHE_DRAFT_TIER", "off")
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "0")
    assert window_pool_chunk_margin(_sa()) == (CHUNK, "legacy: FLLIPER_DFLASH_WINDOW_POOL_EXACT=0")


# --- 3. the planner prices what the worker allocates -------------------------------------------------------------------
def test_planner_prices_the_exact_pool(exact_env, monkeypatch):
    from flliper.srt.model_executor import pool_configurator as pc

    sa = _sa()
    assert pc.window_pool_draft_slots(sa, W) == 28721
    assert pc.window_pool_draft_rows(sa, W) == 28721 + PAGE
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "0")
    assert pc.window_pool_draft_slots(sa, W) == 110641  # Notaus: the 190b pool, byte for byte
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_HICACHE_DRAFT_TIER", "on")
    assert pc.window_pool_draft_slots(sa, W) == 110641  # draft tier on: the per-request margin stays


def test_worker_source_uses_the_shared_calls():
    W2 = pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    src = inspect.getsource(W2)
    assert "chunk, margin_form = window_pool_chunk_margin(self.server_args)" in src
    assert "selftest_round_capacity(mapper, cap, block, mrr, chunk)" in src
    assert "DFLASH-WINDOW-POOL-EXACT SELFTEST" in src
    assert src.count('getattr(mapper, "begin_decode_round", mapper.begin_round)()') == 3  # every decode-prep site
    assert "1 + (chunk + cap + block) * mrr" not in src  # no second copy of a formula


# --- 4. the boot self-test on the real mapper -------------------------------------------------------------------------
@pytest.mark.parametrize("sync_free", [False, True])
def test_selftest_passes_at_the_exact_size_and_leaves_the_mapper_pristine(sync_free):
    w, b, m, c = 64, 8, 6, 512
    n = solo_pool_draft_slots(w, b, m, FACTOR, c, exact=True)
    mp = DraftKVSlotMapper(num_global_slots=100000, num_draft_slots=n, ctx_cap=w, device="cpu", sync_free=sync_free)
    st = selftest_round_capacity(mp, w, b, m, c)
    assert st["ok"], st
    assert st["reclaims"] == 0 and st["holes"] == 0
    s = mp.stats()
    assert s["mapped"] == 0 and s["free"] == n - 1 and s["reclaim_events"] == 0
    assert int((mp.map[1:] >= 0).sum()) == 0 and int(mp.map[0]) == 0


def test_selftest_fails_one_slot_short():
    w, b, m, c = 64, 8, 6, 512
    n = window_pool_round_need(w, b, m, c) - 1
    mp = DraftKVSlotMapper(num_global_slots=100000, num_draft_slots=n, ctx_cap=w, device="cpu")
    st = selftest_round_capacity(mp, w, b, m, c)
    assert not st["ok"] and "need" in st["why"]


# --- 5. danger direction: a live decode window keeps every row at the exact size ---------------------------------------
def _play_two_prefill_forwards(mp, w, b, ret_rows):
    """Retained prefix rows fill the pool; a decode round reads/writes two running requests' windows; then request C
    is prefilled in two forwards (no decode in between) of chunk rows each, its tail marked as the prefill does.
    Returns the windows' map entries after the second forward."""
    mp.begin_round()
    mp.translate_write(torch.arange(1000, 1000 + ret_rows, dtype=torch.int64))  # retained radix prefix
    win = torch.arange(1, 2 * (w + b) + 1, dtype=torch.int64)
    mp.begin_decode_round()
    mp.translate_write(win)
    mp.translate_read(win)
    c1 = torch.arange(5000, 5040, dtype=torch.int64)
    mp.begin_round()
    mp.translate_write(c1)
    mp.mark_window_tail(c1[-w:])
    c2 = torch.arange(5040, 5080, dtype=torch.int64)
    mp.begin_round()
    mp.unmark_window_tail(c1[-w:])
    mp.translate_write(c2)
    mp.mark_window_tail(c2[-w:])
    return mp.map[win]


def test_live_windows_survive_two_prefill_forwards(monkeypatch):
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "1")
    w, b, m, c = 16, 4, 3, 40
    n = solo_pool_draft_slots(w, b, m, 1.0, c, exact=True)  # 101
    assert n == 101
    mp = DraftKVSlotMapper(num_global_slots=10000, num_draft_slots=n, ctx_cap=w, device="cpu")
    d = _play_two_prefill_forwards(mp, w, b, ret_rows=n - 1 - 2 * (w + b))
    assert bool((d > 0).all()), "a live decode window lost a row"
    assert mp.reclaim_events == 2


def test_mutant_epoch_only_reclaim_holes_live_windows(monkeypatch):
    # the reclaim order before formhp-drafter-1029 (epoch, tail last): the prefill forward's retained rows are newer than
    # the decode windows, so the second forward takes window rows -- the exact size needs the live-first order
    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", "0")
    w, b, m, c = 16, 4, 3, 40
    n = solo_pool_draft_slots(w, b, m, 1.0, c, exact=True)
    mp = DraftKVSlotMapper(num_global_slots=10000, num_draft_slots=n, ctx_cap=w, device="cpu")
    assert not mp._live_first
    d = _play_two_prefill_forwards(mp, w, b, ret_rows=n - 1 - 2 * (w + b))
    assert not bool((d > 0).all())


def test_begin_decode_round_records_the_epoch():
    mp = DraftKVSlotMapper(num_global_slots=100, num_draft_slots=10, ctx_cap=4, device="cpu")
    mp.begin_round()
    assert mp._decode_epoch == 0
    mp.begin_decode_round()
    assert mp._decode_epoch == mp._epoch
    mp.begin_round()
    assert mp._decode_epoch == mp._epoch - 1


def test_module_default_is_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_DFLASH_WINDOW_POOL_EXACT", raising=False)
    assert sp._window_pool_exact_on() is True
