"""formhp-starve-distinct-1111: the starvation guard counts a shared prompt prefix ONCE (boot hf6v).

THE METAL. ``_running_split`` summed ``AB.footprint_rows`` over every running request WHOLE: the boot showed
``starve_hold ... running=2516649 > pool 2097152`` while the three running twins share one prefix that sits ONCE on the
card (shared 618816 rows). Neither the co-fit (``head_foot + running + foot <= pool``, ~line 830) nor the backfill room
check (``foot <= pool - running``, ~line 623) could ever be met, and a small request (foot 100000) waited 189 s. Same
double-counting defect as B4-2, one layer up.

THE FIX. ``distinct_rows_credit(sched, reqs)``: the census arithmetic of ``formhp_kv_elastic`` (formhp-kvplatz-1027) --
member j keeps ``max_{i<j} pair_credit(LCP(i, j), ...)`` (one credit per member, never one per pair), the LCPs from
D-MEM-SHARE's cached book (``d_mem_share.book(sched).lcp_of``), protection lengths ``cache_protected_len`` resp. the
matched ``prefix_indices``, pairs inside one ``extra_key``, page from ``d_seat_vram._page_size``. Pure read: the census's
own state (book ``refused``, ``_formhp_kvplatz_share``) stays untouched, nothing raises (error -> 0), active on the
Form-B solo host only (``sched._formhp_solo is True``; everywhere else the sums are exactly the old ones).
``_running_split`` subtracts the credit (never below 0); ``bf`` stays the RAW backfill sum -- conservative, named in the
comment. Contract ``(total, bf)`` unchanged.

Mutants (each red here): m1 -- ``_running_split`` stops subtracting the credit (tests 1, 2-sum and 4 go red on the
distinct numbers); m2 -- the solo check is dropped (test 3 goes red: a non-solo host must keep the old summed value);
A1 -- the ``share_on`` gate is dropped (test_share_off credits despite the switched-off share); A2 -- the per-pass memo
is dropped (the kernel walks the pairs again for every candidate of one pass).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.managers import admission_budget as AB  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.srt.pdflip import d_admit_refusal as DAR  # noqa: E402
from flliper.srt.pdflip import d_mem_share as dms  # noqa: E402

POOL = 2097152


# ---------------------------------------------------------------------------------------------------------------- fake clock
class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def adv(self, s):
        self.t += s


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    AS.reset_for_tests()
    for k in (AS.ENV, AS.BF_ENV, AS.AGE_ENV, AS.TINY_ENV, AS.MAX_ENV, AS.COOLDOWN_ENV, AS.X_ENV, AS.LOG_ENV,
              "FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "FLLIPER_FORMHP_KV_SHARE", "FLLIPER_PDFLIP_D_MEM_SHARE"):
        monkeypatch.delenv(k, raising=False)
    yield
    fe.reset_for_tests()
    AS.reset_for_tests()


# ------------------------------------------------------------------------------- doubles (solo Form-B shape)
def _sched(*, solo=True, pool=POOL):
    s = SimpleNamespace(chunked_req=None, page_size=1,
                        token_to_kv_pool_allocator=SimpleNamespace(size=pool))
    if solo:
        s.__dict__["_formhp_solo"] = True
    return s


def _r(rid, ctx, prot, prompt, clip_new):
    """A running member: ctx rows + a ``clip_new`` decode reserve (foot = ctx + clip_new with the clip env at
    ``clip_new``), a committed prefix of ``prot`` rows, prompt ids ``prompt``."""
    return SimpleNamespace(rid=rid, full_untruncated_fill_ids=list(range(ctx)), origin_input_ids=list(prompt),
                           output_ids=[], cache_protected_len=prot, prefix_indices=[], extra_key=None,
                           sampling_params=SimpleNamespace(max_new_tokens=clip_new))


def _split_total(sched, reqs, cand):
    """``total`` of ``_running_split`` over exactly these members (the candidate is excluded like in the walk)."""
    rb = SimpleNamespace(reqs=list(reqs), is_empty=lambda: False)
    return AS._running_split(sched, SimpleNamespace(can_run_list=[]), cand, rb)


def _twins(clip="100000"):
    """Three members, footprint 600000 each (ctx 500000 + reserve 100000), ONE shared 500000-token prefix, committed."""
    shared = [5000 + (i % 977) for i in range(500000)]
    return [_r("a", 500000, 500000, shared, int(clip)),
            _r("b", 500000, 500000, shared, int(clip)),
            _r("c", 500000, 500000, shared, int(clip))]


# ==================================================================================== 1. three twins: two credits, not three sums
def test_three_twins_one_prefix_credit_per_member(monkeypatch):
    """Booted shape: three twins each 600000 rows over one shared 500000-row prefix. The trie counts member 2 credited
    against member 1 and member 3 credited against the best earlier member -- TWO credits: total = 3*600000 - 2*500000
    = 800000, not 1800000."""
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "100000")
    s = _sched()
    a, b, c = _twins()
    assert AB.footprint_rows(a)[1] == 600000 and AB.footprint_rows(b)[1] == 600000
    assert AS.distinct_rows_credit(s, [a, b, c]) == 1000000              # two credits of 500000
    total, bf = _split_total(s, [a, b, c], _r("x", 10, 0, [1], 4096))
    assert total == 800000 and bf == 0
    # PURE READ: the census's own guard state stays untouched; the LCP book keeps its cached pairs only.
    assert getattr(s, "_formhp_kvplatz_share", None) is None
    assert dms.book(s).refused == set()
    assert len(dms.book(s).lcp) == 3                                     # a,b c x... pairs cache exactly once
    # idempotent: a second pass over the same members answers the same number (no state moved)
    assert _split_total(s, [a, b, c], _r("x", 10, 0, [1], 4096))[0] == 800000


# =========================================================================================== 2. no shared prefix: sums as before
def test_disjoint_prefixes_keep_the_plain_sum(monkeypatch):
    """Nothing shared -> nothing credited: the total is the plain footprint sum, identical to the old value."""
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "100000")
    s = _sched()
    reqs = [_r("a", 500000, 500000, list(range(500000)), 100000),
            _r("b", 500000, 500000, list(range(500000, 1000000)), 100000),
            _r("c", 500000, 500000, list(range(1000000, 1500000)), 100000)]
    assert AS.distinct_rows_credit(s, reqs) == 0
    total, _bf = _split_total(s, reqs, _r("x", 10, 0, [1], 4096))
    assert total == sum(AB.footprint_rows(r)[1] for r in reqs) == 1800000


# ==================================================================================== 3. non-solo host keeps the old summed value
def test_non_solo_hosts_keep_the_old_sum(monkeypatch):
    """The credit is a Form-B-solo reading: without the flag (attribute absent, or False) the guard sums as before --
    the twins total 1800000 and the credit is 0."""
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "100000")
    a, b, c = _twins()
    absent = _sched(solo=False)                                           # helper leaves the attr unset
    assert "_formhp_solo" not in absent.__dict__
    off = _sched(solo=False)
    off.__dict__["_formhp_solo"] = False
    for s in (absent, off):
        assert AS.distinct_rows_credit(s, [a, b, c]) == 0
        assert _split_total(s, [a, b, c], _r("x", 10, 0, [1], 4096))[0] == 1800000


# =============================================================================== 4. the effect: the episode's small request gets through
def _hf6v_episode(monkeypatch):
    """Boot hf6v shape: pool 2097152, two twins running (1150000 ctx + reserve / 750000 ctx + reserve) sharing a
    618816-row prefix, a head of footprint 353422 in the queue, a small request of footprint 100000 behind it."""
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "4096")
    clk = Clock()
    monkeypatch.setattr(AS, "_now", clk)
    s = _sched()
    shared = [7 + (i % 97) for i in range(618816)]
    run_a = _r("runA", 1150000, 618816, shared + list(range(618816, 1150000)), 4096)
    run_b = _r("runB", 750000, 618816, shared + list(range(900000, 900000 + 131184)), 4096)
    head = _r("head1", 349326, 0, list(range(349326)), 4096)
    s.__dict__[DAR.STATE_ATTR] = {"head1": {"t0": 975.0, "k": 3, "gates": {"lifetime": 3},
                                            "last": ("lifetime", "NO_TOKEN"), "nums": {}}}
    s.waiting_queue = [head]
    s.running_batch = SimpleNamespace(reqs=[run_a, run_b], is_empty=lambda: False)
    assert AS.pass_begin(s, s.running_batch, s.waiting_queue) == "head1"   # head engaged (foot 353422, age 25 s)
    assert AB.footprint_rows(head)[1] == 353422
    small = _r("small", 95904, 0, list(range(95904)), 4096)                # foot exactly 100000
    return s, clk, small


def test_hf6v_episode_small_request_passes_with_the_distinct_count(monkeypatch):
    s, _clk, small = _hf6v_episode(monkeypatch)
    st = AS.state_of(s)
    # the distinct count of the running pair: raw 1908192 - credit 618816 = 1289376 (the boot read 2516649)
    kind, foot, running, pool, bf_hold, ctx = AS._judge(s, st, SimpleNamespace(can_run_list=[]), small, s.running_batch)
    assert foot == 100000 and running == 1289376 and bf_hold == 0 and ctx == 95904 and pool == POOL
    assert kind == "cofit" and st.head_foot + running + foot <= pool       # 353422+1289376+100000 = 1742798 <= 2097152
    assert AS.verdict(s, SimpleNamespace(can_run_list=[]), small, s.running_batch) is None    # not held
    assert AS.would_hold(s, small) is None                                                   # the read-only mirror agrees
    assert AS.STATS["cofit_pass"] == 1 and AS.STATS["holds"] == 0
    # the contrast the boot lived in: with the summed count nothing fits beside the head (nor on the backfill lane)
    assert 353422 + 1908192 + 100000 > POOL


def test_hf6v_episode_backfill_room_check_passes_on_the_distinct_running(monkeypatch):
    """The backfill lane's room step (``foot <= pool - running``, _bf_check): with the distinct count it is met
    (100000 <= 2097152 - 1289376); the summed count (running 1908192) still leaves room too -- but against the BOOT's
    numbers (running 2516649 > pool) the SAME small request refused with ``no_room``. Both branches pinned here."""
    s, _clk, small = _hf6v_episode(monkeypatch)
    st = AS.state_of(s)
    ok, why, _t = AS._bf_check(st, s, small, 95904, 100000, POOL, 1289376, 0, sample=False)
    assert why != "no_room"                                               # the room step passed (later steps may refuse)
    ok2, why2, _t2 = AS._bf_check(st, s, small, 95904, 100000, POOL, 2516649, 0, sample=False)
    assert ok2 is False and why2 == "no_room"


# ================================================================================================ 5. a broken credit is 0, sums stand
def test_exception_in_the_credit_is_swallowed(monkeypatch):
    """Nothing in the credit path may raise into the admission pass: a broken LCP read credits 0 and the plain sum
    stands -- as before the feature."""
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "100000")
    s = _sched()
    a, b, c = _twins()

    def boom(x, y):
        raise RuntimeError("lcp read broke")

    monkeypatch.setattr(dms, "lcp", boom)
    monkeypatch.setattr(dms, "lcp_arrays", boom)   # formhp-central-1118 w: the numpy prefix compare is the LCP read now
    assert AS.distinct_rows_credit(s, [a, b, c]) == 0
    total, _bf = _split_total(s, [a, b, c], _r("x", 10, 0, [1], 4096))
    assert total == sum(AB.footprint_rows(r)[1] for r in (a, b, c)) == 1800000


# ====================================================================================== A1: share off -> credit 0, book uncalled
def test_share_off_credits_nothing_and_the_lcp_book_stays_empty(monkeypatch):
    """``formhp_kv_elastic.share_on()`` is the share's own switch (``FLLIPER_FORMHP_KV_SHARE`` / D-MEM-SHARE). Off, the
    credit is away -- the sums stand as before AND the book's lcp cache does not grow (the census counts whole too)."""
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "100000")
    s_on = _sched()
    a, b, c = _twins()
    assert KE.share_on() is True
    assert AS.distinct_rows_credit(s_on, [a, b, c]) == 1000000           # on: the same credit as in test 1
    monkeypatch.setenv("FLLIPER_FORMHP_KV_SHARE", "0")
    assert KE.share_on() is False
    s = _sched()
    assert AS.distinct_rows_credit(s, [a, b, c]) == 0
    bk = getattr(s, dms.ATTR, None)                                      # the book is not even opened behind the gate
    assert bk is None or bk.lcp == {}
    assert _split_total(s, [a, b, c], _r("x", 10, 0, [1], 4096))[0] == 1800000


# =========================================================================================== A2: one credit walk per admission pass
def test_credit_walk_runs_once_per_pass_memo_by_pass_counter_and_members(monkeypatch):
    """``_running_split`` runs per CANDIDATE (verdict/would_hold, review A5); the O(n^2) credit must ride the guard's own
    pass counter (``bf_pass``, raised in ``pass_begin``): the SAME members in the SAME pass walk the pairs once, a new
    pass or a grown member set recomputes. Counted on ``ShareBook.lcp_of`` -- the kernel's every pair read."""
    monkeypatch.setenv("FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION", "100000")
    calls = [0]
    orig = dms.ShareBook.lcp_of

    def counted(self, ri, rj, a, b):
        calls[0] += 1
        return orig(self, ri, rj, a, b)

    monkeypatch.setattr(dms.ShareBook, "lcp_of", counted)
    s = _sched()
    members = _twins()
    cand = _r("x", 10, 0, [1], 4096)
    assert _split_total(s, members, cand)[0] == 800000
    n1 = calls[0]
    assert n1 == 3                                                        # the three pairs, once
    assert _split_total(s, members, cand)[0] == 800000                    # second candidate, SAME pass
    assert calls[0] == n1
    st = AS.state_of(s)
    st.bf_pass += 1                                                       # the next admission pass opens
    assert _split_total(s, members, cand)[0] == 800000
    assert calls[0] > n1                                                  # recomputed for the new pass
    n2 = calls[0]
    grown = members + [_r("d", 500000, 500000, members[0].origin_input_ids, 100000)]
    assert _split_total(s, grown, cand)[0] == 900000                      # four twins: three credits of 500000
    assert calls[0] > n2                                                  # the grown set recomputed too


# ================================================================================================= Befund 5: running_ex >= 0
def test_running_ex_never_negative_with_raw_bf_hold_over_distinct_running():
    """``running`` counts distinct rows, ``bf_hold`` is the RAW sum of the phase's backfills -- the difference is clamped
    at the source, the runway never sees a negative running. Raw bf_hold over a small distinct running -> stored
    ``running_ex`` stays >= 0; the ordinary case keeps the plain difference."""
    s = _sched()
    st = AS.state_of(s)
    req = _r("small", 95904, 0, list(range(95904)), 4096)
    ok, why, _t = AS._bf_check(st, s, req, 95904, 100000, POOL, 1000, 2500, sample=True)
    assert ok is False and why != "no_room" and st.bf_eta and st.bf_eta[-1][1] == 0     # max(0, 1000 - 2500)
    s2 = _sched()
    st2 = AS.state_of(s2)
    AS._bf_check(st2, s2, req, 95904, 100000, POOL, 1000, 400, sample=True)
    assert st2.bf_eta[-1][1] == 600
