# SPDX-License-Identifier: Apache-2.0
"""formhp-stagewiden-1103 (post-commit fix of 0ce6c4b38, Boot A K4): every WIDEN booked the persistent KV staging
buffer TWICE. CHUNK-FIT books the new pass's buffer in full (a fresh pool: no holder credit), ``_widen`` frees the old buffer before ``del pool``, but the WIDEN credit
(``formhp_pfpool.kept_credit``, wider branch) counted only segments WHOLLY free at the decision -- the old buffer's segments still carry a live block then. About 768 MiB per
WIDEN of a long prompt, 4-6 % narrower chunks at 100-330k. The credit now includes the holder bytes ``_widen`` provably frees (``formhp_kvstream.releasable_holder_bytes``),
scaled by the measured WIDEN return share like the rest, and NEVER for a holder that stays (credited pass, kept_credit), is in use or release_pending.
CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1); the harness is the one of test_formhp_stagepersist_1103.py / _fix_1103.py."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402

from flliper.srt import formhp_kvstream as ks  # noqa: E402
from test_formhp_stagepersist_1103 import CELL, END, _best_config, _clean, _holder, pool  # noqa: E402,F401
from test_formhp_stagepersist_fix_1103 import _two_chunks, kept  # noqa: E402,F401

HOLDER = END * CELL                 # K + V bytes of the buffer the test prompt makes (capacity END)
WHOLE = 5 << 20                     # the kept pool's wholly free segments at the decision (the test's number)


@pytest.fixture
def widen(pool, kept, monkeypatch):
    """The kept pool of a lend whose widest pass is 100 rows; the cached credit inputs are the test's: wholly free WHOLE bytes, return share 1.0."""
    pp = kept
    monkeypatch.setitem(pp._LEND, "rows_max", 100)
    monkeypatch.setattr(pp, "_shared_whole_free_bytes", lambda: WHOLE)
    monkeypatch.setattr(pp, "_shared_free_bytes", lambda: WHOLE)
    # formhp-paketr-1103: the kept pool is modelled by its free / wholly free bytes only (no segments to place a pass in) -- HEAD's credit here; the
    # usable credit has its own tests (test_formhp_paketr_1103)
    monkeypatch.setattr(pp, "credit_usable_on", lambda: False)
    monkeypatch.setattr(pp, "widen_return_frac", lambda: 1.0)
    monkeypatch.setattr(pp, "_eligible_rows", lambda rows: True)
    pp._CREDIT_CACHE["key"] = None
    yield pp
    pp._CREDIT_CACHE["key"] = None


def _live_holder(pool):
    """A prompt's first chunk ran inside the kept pool (in_pool): a live, idle holder of END cells."""
    p, ch = _two_chunks(pool)
    p.price(*ch[0])
    p.run_chunk(*ch[0])
    ks.take_staged_peak()
    h = _holder()
    assert h is not None and h.in_pool and h.cap == END and not h.in_use
    return p, ch, h


def test_a_live_idle_holder_is_credited_in_the_widen_credit_scaled_by_the_return_share(widen, pool, monkeypatch):
    pp = widen
    _live_holder(pool)
    assert ks.releasable_holder_bytes() == HOLDER
    pp._CREDIT_CACHE["key"] = None
    assert pp.kept_credit(1000) == WHOLE + HOLDER                      # rows > rows_max: a WIDEN drops the pool, the holder goes with it
    assert pp.drop_credit_bytes() == WHOLE + HOLDER                    # the SHRINK-DROP budget: the same bytes
    monkeypatch.setattr(pp, "widen_return_frac", lambda: 0.5)          # the measured return share scales the buffer like every other byte
    assert pp.kept_credit(1000) == (WHOLE + HOLDER) // 2
    assert pp.drop_credit_bytes() == (WHOLE + HOLDER) // 2
    # unchanged where no drop happens: inside the lend's widest pass the credit is the pool's free bytes only; assume_drop prices a fresh pool: no credit
    assert pp.kept_credit(50) == WHOLE
    monkeypatch.setitem(pp._DROP, "assume", True)
    assert pp.kept_credit(1000) == 0


def test_widen_with_a_live_holder_credit_equals_the_bytes_widen_frees_and_priced_covers_ran(widen, pool):
    """The decision at a WIDEN width: the price books the new buffer in full (no kept-pool credit for a wider pass), the credit now holds the old buffer's bytes; _widen frees
    exactly those; the pass makes the new buffer: priced >= ran, and the net booking (price - credit) is the scratch, not the capacity twice."""
    pp = widen
    p, ch, h = _live_holder(pool)
    pf, m = ch[1]
    need = p.price(pf, 1000)                                            # a wider pass than the lend's 100 rows
    assert ks._STAGE["priced_credit"] == 0 and need >= HOLDER           # booked in full: a WIDEN never credits the kept pool's holder
    pp._CREDIT_CACHE["key"] = None
    credit = pp.kept_credit(1000)
    assert credit == WHOLE + HOLDER
    before = h.nbytes()
    assert pp._widen(1000) is True
    assert _holder() is None and before == HOLDER                       # the credited bytes were exactly freed before the drop
    ks.take_staged_peak()
    p.run_chunk(pf, m)
    ran = ks.take_staged_peak()
    assert ran > 0 and need >= ran and ks._HSTAT["unbooked"] == 0
    assert need - HOLDER == need - before >= 0                          # net of the credit the capacity is booked once


@pytest.mark.parametrize("what", ["priced_credit", "kept_credit", "in_use", "release_pending", "not_in_pool", "no_buffer"])
def test_no_credit_for_a_holder_that_does_not_go(widen, pool, what):
    pp = widen
    p, ch, h = _live_holder(pool)
    if what == "priced_credit":
        ks._STAGE["priced_credit"] = 1                                  # the decided pass keeps its holder (stage_release_all keep_credited)
    elif what == "kept_credit":
        h.kept_credit = True                                            # kept through an earlier drop: stays
    elif what == "in_use":
        h.in_use = True                                                 # freed later, at its lease's end
    elif what == "release_pending":
        h.release_pending = True
    elif what == "not_in_pool":
        h.in_pool = False                                               # its segments are not the dropped pool's
    elif what == "no_buffer":
        ks.stage_release_all("test")
    assert ks.releasable_holder_bytes() == 0, what
    pp._CREDIT_CACHE["key"] = None
    assert pp.kept_credit(1000) == WHOLE, what                          # only the wholly free segments, as before
    assert pp.drop_credit_bytes() == WHOLE, what
    h.in_use = False
    h.release_pending = False
    ks._STAGE["priced_credit"] = 0


def test_a_credited_pass_keeps_its_holder_and_gets_no_widen_credit(widen, pool, caplog):
    """The interaction with keep_credited: a pass priced WITH a holder credit (rows within the lend) keeps the holder through release / _widen -- the bytes stay allocated, so
    the WIDEN credit of the same moment must not count them."""
    import logging

    caplog.set_level(logging.INFO)
    pp = widen
    p, ch, h = _live_holder(pool)
    pf, m = ch[1]
    p.price(pf, m)                                                      # rows 12 <= rows_max 100: credited
    assert ks._STAGE["priced_credit"] == 1
    assert ks.releasable_holder_bytes() == 0
    pp._CREDIT_CACHE["key"] = None
    assert pp.kept_credit(1000) == WHOLE
    pp.release("room-credit")
    assert _holder() is not None                                        # kept, as in the review-v2 fix


# ======================================================================================================================================================
# review of the WIDEN credit: the virtual window books the staging too; a real decide -> note_priced -> _widen sequence; a narrow re-decide; the room-credit gap
# ======================================================================================================================================================
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_layerpf as LP  # noqa: E402
from test_formhp_layerpf2_1031 import MIB as _MIB, _reset, fit as vw_fit  # noqa: E402,F401  (the virtual-window harness)


def _book_prompt(prefix, rows_left):
    """What CHUNK-FIT's request forecast says for the live prompt (prefix + rows left = its end length)."""
    ks.set_pass_requests([(prefix, rows_left)])
    ks.set_pass(rows_left)
    from flliper.srt import formhp_pfpool as pp

    pp.set_pass_prefix(prefix)


def test_vw_the_virtual_window_books_the_staging_so_a_widen_credit_for_the_old_holder_is_not_a_net_under_booking(widen, pool, vw_fit, monkeypatch):
    """price_plain was ``gross - _pool_credit(t)`` with a ``gross`` without any staging term. With the WIDEN credit holding the old buffer's bytes a window wider than the lend got
    the old holder credited and booked no new one (586 MiB at 600k). Now ``+ _kv_staging(t)``: the full capacity at a WIDEN against the credit, net >= 0."""
    pp = widen
    p, ch, h = _live_holder(pool)
    _book_prompt(ch[0][0], END - ch[0][0])
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: pp.kept_credit(rows))     # the REAL credit (the WIDEN branch counts the holder)
    seen = {}

    def spy(first_rem, rows_now, budget, **kw):
        seen["price"] = kw["price"]
        import types

        return types.SimpleNamespace(use=False, line=lambda fr: "spy")

    monkeypatch.setattr(LP, "plan_window", spy)
    vw_fit._avail = 6000 * _MIB
    vw_fit.virtual_window(3520, 58000, False)
    price = seen["price"]
    t, k = 1000, 2                                                                # wider than the lend's 100 rows: a WIDEN
    pp._CREDIT_CACHE["key"] = None
    assert pp.kept_credit(t) == WHOLE + HOLDER                                    # the holder IS credited at this width
    with_stg = price(t, k)
    real_stg = cf._kv_staging
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    without = price(t, k)
    monkeypatch.setattr(cf, "_kv_staging", real_stg)
    booked = with_stg - without
    assert booked == ks.staging_need_bytes(t, ch[0][0]) and booked >= HOLDER      # the new buffer, in full: net of the old holder's credit >= 0
    assert booked - HOLDER >= 0
    # priced >= ran: _widen frees the old holder, the pass makes the new one
    monkeypatch.setitem(pp._LEND, "rows_max", 100)
    assert pp._widen(t) is True and _holder() is None
    ks.take_staged_peak()
    lease = ks.stage_acquire(__import__("torch").device("cpu"), 20, END, ch[0][0], 12, 1024, rid="req-1", n_seq=20, compact=False, cpr=4)
    assert lease is not None and booked >= lease.new_bytes
    lease.release()


@pytest.fixture
def decide_rig(pool, kept, monkeypatch):
    """A real ChunkFit.decide over the formb213 card of test_formhp_pfpartial_1031 with the REAL kept-pool credit and the real staging price of a live holder."""
    import test_formhp_pfpartial_1031 as base

    pp = kept
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 1099 * MIB_)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB_)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (31 * MIB_, 256 * MIB_))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda r: int(0.3 * int(r) * MIB_))
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_need", base.pool_need)
    monkeypatch.setattr(cf, "_pool_sig", lambda: None)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: pp.kept_credit(r))
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "kept_free_bytes", lambda: WHOLE)
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda torch_mod: 0)
    monkeypatch.setattr(pp, "request_empty", lambda want: None)
    monkeypatch.setattr(pp, "pool_pass_rows", lambda rows: True)
    monkeypatch.setattr(pp, "last_pass", lambda: {"id": 0})
    monkeypatch.setattr(pp, "_shared_whole_free_bytes", lambda: WHOLE)
    monkeypatch.setattr(pp, "_shared_free_bytes", lambda: WHOLE)
    # formhp-paketr-1103: the kept pool is modelled by its free / wholly free bytes only (no segments to place a pass in) -- HEAD's credit here; the
    # usable credit has its own tests (test_formhp_paketr_1103)
    monkeypatch.setattr(pp, "credit_usable_on", lambda: False)
    monkeypatch.setattr(pp, "widen_return_frac", lambda: 1.0)
    monkeypatch.setattr(pp, "_eligible_rows", lambda rows: True)
    monkeypatch.setitem(pp._LEND, "rows_max", 1024)
    f = cf.ChunkFit(16384, 64)
    f.sample = (64, int(0.3 * 64 * MIB_))
    yield f, base, pp
    base._card(0, 0)


@__import__("contextlib").contextmanager
def _fake_torch(base):
    """The formb213 card double only around ChunkFit.decide: the staging / pool code runs on the real torch."""
    import sys

    real = sys.modules["torch"]
    sys.modules["torch"] = base._Torch
    try:
        yield
    finally:
        sys.modules["torch"] = real


MIB_ = 1 << 20


def _decider_holder(pool):
    """A live in-pool holder of 60 000 cells (~58 MiB K+V at 1 KiB per cell) for a prompt of end length 60 000 whose first chunk ran."""
    import torch

    ks.note_geometry(512)
    ks._STAGE["priced_cap"] = 60_000
    ks._TLS_SCOPE.depth = 1
    lease = ks.stage_acquire(torch.device("cpu"), 4096, 60_000, 10_000, 4096, 512, rid="long-1", n_seq=14_096, compact=False, cpr=0)
    assert lease is not None
    lease.release()
    ks._STAGE["priced_cap"] = ks._STAGE["priced_credit"] = 0
    h = _holder()
    assert h is not None and h.in_pool and h.cap == 60_000
    return h


def test_decide_widen_credit_equals_what_widen_frees_and_priced_covers_ran(decide_rig, pool):
    """A REAL ChunkFit.decide at a width over the lend's widest pass (a WIDEN): the staging is booked in full (no held credit), the WIDEN credit counts the old holder, note_priced
    keeps priced_credit 0, _widen frees exactly those bytes -- and the pass's new buffer is covered by the booking."""
    f, base, pp = decide_rig
    h = _decider_holder(pool)
    holder_bytes = h.nbytes()
    base._card(2929, 9047)
    with _fake_torch(base):
        w = f.decide(forward_ct=26, first_rem=50_000, first_prefix=10_000)
    assert w > 1024, w                                                            # wider than the lend: a WIDEN
    assert ks._STAGE["priced_credit"] == 0 and ks._STAGE["priced_cap"] == 60_000  # decided without a holder credit: _widen frees it
    booked = cf._kv_staging(w)
    assert booked >= holder_bytes
    pp._CREDIT_CACHE["key"] = None
    assert pp.kept_credit(w) == WHOLE + holder_bytes                              # the credit counted the old buffer ...
    assert pp._widen(w) is True and _holder() is None                             # ... and _widen frees exactly it (the credited bytes were real)
    import torch

    lease = ks.stage_acquire(torch.device("cpu"), 4096, 60_000, 10_000, w, 512, rid="long-1", n_seq=10_000 + w, compact=False, cpr=0)
    assert lease is not None and ks.priced() >= lease.new_bytes                   # priced >= ran
    assert ks._HSTAT["unbooked"] == 0
    lease.release()


def test_decide_a_narrow_redecide_after_a_widen_decide_keeps_the_holder_and_double_books_nothing(decide_rig, pool):
    f, base, pp = decide_rig
    h = _decider_holder(pool)
    holder_bytes = h.nbytes()
    base._card(2929, 9047)
    with _fake_torch(base):
        w_wide = f.decide(forward_ct=26, first_rem=50_000, first_prefix=10_000)
    assert w_wide > 1024 and ks._STAGE["priced_credit"] == 0
    # the same round decides again at a narrow width (room converge / a smaller avail): inside the lend -> the holder stays, it is credited as the held buffer (staging ~ 0 net)
    monkey_rows = 512
    base._card(900, 400)
    with _fake_torch(base):
        w2 = f.decide(forward_ct=26, first_rem=50_000, first_prefix=10_000)
    assert w2 <= 1024, w2
    assert ks._STAGE["priced_credit"] == 1 and cf._kv_staging(w2) < holder_bytes   # held credit: the capacity is not booked again
    assert ks.releasable_holder_bytes() == 0                                      # and the WIDEN credit does not count the holder that stays
    pp._CREDIT_CACHE["key"] = None
    assert pp.kept_credit(max(w_wide, 2048)) == WHOLE                             # no WIDEN credit for bytes that stay allocated
    assert pp._widen(w2) is False and _holder() is not None                       # no drop at the narrow width: the holder lives
    del monkey_rows


@pytest.mark.xfail(strict=True, reason="old gap, Paket 4 (one price): release('room-credit') from stage_fallback_grow runs AFTER the decide; the KV maps the MEASURED returned bytes "
                   "including the holder _widen would free, then the WIDEN pass makes the buffer anew with those bytes gone. _room_credit_phys must subtract the decided pass's "
                   "_decided_credit. Not made worse in OOM direction by this fix beyond the capacity the old gap already had for the wholly free segments.")
def test_gap_room_credit_after_a_widen_decide_does_not_hand_the_credited_holder_to_the_kv(decide_rig, pool, monkeypatch):
    f, base, pp = decide_rig
    h = _decider_holder(pool)
    holder_bytes = h.nbytes()
    base._card(2929, 9047)
    with _fake_torch(base):
        w = f.decide(forward_ct=26, first_rem=50_000, first_prefix=10_000)
    assert w > 1024 and ks._STAGE["priced_credit"] == 0
    monkeypatch.setattr(pp, "_pool_bytes", lambda pool_: 1 << 20)
    returned = pp.release("room-credit")                                          # the KV's stage_fallback_grow measures this and maps it
    assert _holder() is not None and returned == (1 << 20) - holder_bytes         # desired: the credited holder stays and is not reported returned
