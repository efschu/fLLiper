# SPDX-License-Identifier: Apache-2.0
"""formhp-prefilloop-1030: the Form B host never dies of PrefillOutOfPages at admission. CPU only, hermetic.

THE DEATH. formb205 = wip/formhp-int205-1030 @ bcf569c18, TP0 (host) under agent load with long contexts
(D.log boot_weg2_dkrnfnvfp4bbar1sw310301344_bcf569c18f_1030_134454): ``_get_new_batch_prefill_raw`` ->
``prepare_for_extend`` -> ``alloc_for_extend`` -> ``alloc_paged_token_slots_extend`` raise PrefillOutOfPages:
"Try to allocate 178 tokens. Available full tokens: 222848 (full_available_size=0 + full_evictable_size_=222848) ...
EVICTION UNDER-DELIVERED: asked for 242 tokens, the pool received 0 ... A RESIDENCY CAP IS ENGAGED and is holding 60288
token slot ids (942 pages x page_size 64 ...; cap 458752 tokens = page 7168; available under the cap 0 tokens)".

The cap was FORMHP-KV-DOWN's STEER ("steer 524288->458752: new pages below the wanted stage (cap 7168 pages)")
while the stage 524288 stayed MAPPED. The same pass loaded a host hit of 25024 rows (SF LOADBACK-ROOM SAME-PASS evicted
24256 below the cap for it, avail 768 -> 25024 -> 0), the extend's one peel took the coldest leaves -- the OLD pages above
the cap (evictable 223232 -> 222848) -- the cap's free listener took every id back, and the paged path stopped after that
one peel. ~217k evictable tokens below the cap were payable the whole time.

Pinned here:
  (a1) the paged extend path peels until the POOL is paid (#790 twin) -- also under the Form B host's rank-alone floor;
       RED with FLLIPER_PAGED_EXTEND_CONFISCATION_PEEL=0 (= ff3dbd98b), and still declining on a TP group floor;
  (a2) the steer's cap yields the mapped ids to a starving extend (FLLIPER_FORMHP_KV_DOWN_STEER_YIELD);
  (b)  PrefillOutOfPages on the Form B host is a FORMHP-PREFILL-DEFER: the pass is taken back, the request waits at the
       head of the queue, the next pass admits it exactly once; RED with FLLIPER_FORMHP_PREFILL_DEFER=0 (re-raise).
"""

from __future__ import annotations

import logging
import math
import os
import types
from typing import List, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_down as KVD  # noqa: E402
from flliper.srt.mem_cache import common as mc  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as dsv  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402
from flliper.srt.pdflip import prefill_oom_retreat as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 64
NUM_PAGES = 128                      # the id space (formb205: 8192 pages = 524288 tokens, all MAPPED)
CAP_PAGES = 112                      # the steer's cap (formb205: page 7168 = 458752 tokens, the wanted stage)
EXTEND = 178                         # formb205: "Try to allocate 178 tokens" (+ one page per request = 242 asked)


# ---------------------------------------------------------------------------
# doubles (the shape of test_pdflip_alloc_site_cap_net_1006_07c's, with the REAL KvRowCap)
# ---------------------------------------------------------------------------
class _Pool:
    page_size = PAGE
    num_pages = NUM_PAGES

    def __init__(self, free_ids: List[int]):
        self.free_pages = torch.tensor(sorted(free_ids), dtype=torch.int64)
        self.release_pages = torch.empty(0, dtype=torch.int64)
        self.free_group: list = []
        self._on_free = []
        self._on_clear = []
        self.residency_withheld_slots = 0

    def register_free_listener(self, on_free, on_clear=None):
        self._on_free.append(on_free)
        if on_clear is not None:
            self._on_clear.append(on_clear)

    def available_size(self) -> int:
        return (int(self.free_pages.numel()) + int(self.release_pages.numel())) * PAGE

    def free_ids(self, ids: List[int]) -> None:
        self.free_pages = torch.sort(torch.cat((self.free_pages, torch.tensor(ids, dtype=torch.int64)))).values
        for cb in self._on_free:
            cb(ids)

    def alloc_extend(self, prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, extend_num_tokens, **kw):
        n = math.ceil(int(extend_num_tokens) / PAGE)
        if int(self.free_pages.numel()) < n:
            return None
        out = self.free_pages[:n].clone()
        self.free_pages = self.free_pages[n:]
        return out

    def backup_state(self):
        return None

    def flush_free_group(self):
        return 0


class _Node:
    def __init__(self, name, pages, age, parent=None):
        self.name, self.pages, self.age, self.parent = name, list(pages), age, parent
        self.children: List["_Node"] = []
        if parent is not None:
            parent.children.append(self)


class _Tree:
    """Oldest LEAF first (the product's LRU over the evictable device leaves); freed ids go to the pool, whose free
    listener (the cap) may take them straight back."""

    def __init__(self, pool: _Pool, nodes: List[_Node]):
        self.token_to_kv_pool_allocator = pool
        self.nodes = list(nodes)
        self.evicted: List[str] = []
        self.evict_calls = 0
        self.uniform_avail_floor: Optional[int] = None
        self.uniform_admitted_since_floor = 0

    def is_chunk_cache(self):
        return False

    def evictable_size(self):
        return sum(len(n.pages) for n in self.nodes) * PAGE

    full_evictable_size = evictable_size

    def available_and_evictable_str(self):
        a = self.token_to_kv_pool_allocator
        return "Available full tokens: %d (full_available_size=%d + full_evictable_size_=%d)" % (
            a.available_size() + self.evictable_size(), a.available_size(), self.evictable_size())

    def pretty_print(self):
        return None

    def evict(self, params):
        self.evict_calls += 1
        want, freed = int(params.num_tokens), 0
        while freed < want:
            leaves = [n for n in self.nodes if not n.children]
            if not leaves:
                break
            leaf = min(leaves, key=lambda n: n.age)
            self.nodes.remove(leaf)
            if leaf.parent is not None:
                leaf.parent.children.remove(leaf)
            self.evicted.append(leaf.name)
            self.token_to_kv_pool_allocator.free_ids(list(leaf.pages))
            freed += len(leaf.pages) * PAGE
        return types.SimpleNamespace(num_tokens_evicted=freed)


def _ids(lo, hi):
    return list(range(lo, hi + 1))


def _formb205_world(*, rank_alone=True, floor=768, loaded=25024):
    """The formb205 state, scaled: the mapped stage holds all 128 pages; the steer's cap sits at page 112.

    above the cap (113..128): OLD (6 pages, the oldest cached leaf -- pre-steer pages are the coldest), 2 pages a running
    request holds, 8 free pages the cap withholds;  below the cap (1..112): A (40 pages), B (50 pages), 22 pages the
    running requests and the same-pass load-back hold, 0 free.  The floor was published at the top of the iteration and
    the load-back charged its rows (``pp_slot_fidelity.note_loaded``)."""
    live_below = set(_ids(91, 112))
    live_above = {113, 114}
    old = _ids(115, 120)
    free_above = _ids(121, 128)
    pool = _Pool(free_above)                      # nothing free below the cap
    nodes = [_Node("OLD", old, 1), _Node("A", _ids(1, 40), 2), _Node("B", _ids(41, 90), 3)]
    tree = _Tree(pool, nodes)
    dsv._engage_kv_cap(pool, CAP_PAGES * PAGE, PAGE)    # the REAL KvRowCap + its free listener
    assert pool.available_size() == 0 and pool.residency_withheld_slots == len(free_above) * PAGE
    del live_below, live_above
    tree.uniform_avail_floor = floor
    tree.uniform_admitted_since_floor = loaded
    if rank_alone:
        setattr(tree, SF.FLOOR_LOCAL_PP_ATTR, True)  # the Form B host's mark (formhp-evictfloor-1027)
    return pool, tree


def _alloc(tree, tokens=EXTEND):
    t = torch.tensor([0], dtype=torch.int64)
    return mc.alloc_paged_token_slots_extend(tree_cache=tree, prefix_lens=t, prefix_lens_cpu=t, seq_lens=t,
                                             seq_lens_cpu=t, last_loc=t, extend_num_tokens=tokens)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    mc.clear_extend_relief_providers()
    for k in (mc.PAGED_CONFISCATION_PEEL_ENV, R.FORMHP_DEFER_ENV, "FLLIPER_FORMHP_KV_DOWN_STEER_YIELD",
              "FLLIPER_FORMHP_KV_DOWN_STEER_YIELD_HOLD_S", R.GROUP_ENV, "FLLIPER_PDFLIP_PARK"):
        monkeypatch.delenv(k, raising=False)
    KVD._ACTIVE[:] = []
    yield
    mc.clear_extend_relief_providers()
    KVD._ACTIVE[:] = []


# ---------------------------------------------------------------------------
# (a1) the paged extend path peels until the pool is paid
# ---------------------------------------------------------------------------
def test_repro_mutant_ff3dbd98b_dies_with_the_formb205_message(monkeypatch):
    """RED on ff3dbd98b (the switch off = the code before this branch): one peel, the oldest leaf OLD above the cap,
    the cap takes its ids back, the pool receives 0, PrefillOutOfPages -- the formb205 text."""
    monkeypatch.setenv(mc.PAGED_CONFISCATION_PEEL_ENV, "0")
    pool, tree = _formb205_world()
    with pytest.raises(mc.PrefillOutOfPages) as ei:
        _alloc(tree)
    msg = str(ei.value)
    assert "Try to allocate 178 tokens" in msg
    assert "EVICTION UNDER-DELIVERED: asked for 242 tokens, the pool received 0" in msg, msg
    assert "A RESIDENCY CAP IS ENGAGED" in msg
    assert tree.evicted == ["OLD"] and tree.evict_calls == 1
    assert ei.value.evictable_reported == (40 + 50) * PAGE  # still "evictable", payable below the cap


def test_fix_peels_past_the_confiscated_leaf_and_the_extend_is_paid(caplog):
    pool, tree = _formb205_world()
    with caplog.at_level(logging.WARNING):
        out = _alloc(tree)
    assert out is not None and int(out.numel()) == math.ceil(EXTEND / PAGE)
    assert int(out.max()) <= CAP_PAGES, "every page handed out lies below the steer's cap"
    assert tree.evicted[:2] == ["OLD", "A"], tree.evicted   # the coldest below-cap leaf paid; B (warmer) kept
    assert "B" not in tree.evicted
    assert any("#790 on the paged path" in r.getMessage() and "SUCCEEDED" in r.getMessage() for r in caplog.records)


def test_a_tp_group_floor_still_declines_replica_hazard_unchanged():
    """Without the rank-alone mark a published floor is a GROUP min (replica trees): the rung declines as before
    (07c test_02/test_10) and the error raises unchanged."""
    pool, tree = _formb205_world(rank_alone=False)
    with pytest.raises(mc.PrefillOutOfPages):
        _alloc(tree)
    assert tree.evicted == ["OLD"]


def test_no_floor_no_cap_healthy_allocation_is_untouched():
    pool = _Pool(_ids(1, 20))
    tree = _Tree(pool, [_Node("A", _ids(21, 60), 1)])
    out = _alloc(tree)
    assert out is not None and tree.evict_calls == 0 and tree.evicted == []


# ---------------------------------------------------------------------------
# (a2) the steer yields its cap to a starving extend
# ---------------------------------------------------------------------------
def _kvdown(pool, *, mapped=NUM_PAGES * PAGE, want=CAP_PAGES * PAGE, now=100.0):
    clock = types.SimpleNamespace(t=now)
    sched = types.SimpleNamespace(token_to_kv_pool_allocator=pool, page_size=PAGE, tree_cache=None)
    ex = types.SimpleNamespace(tokens=mapped, clock=lambda: clock.t)
    ms = types.SimpleNamespace(stage_tokens=[want, mapped], pending=0, air_tokens=24, compactor=None)
    kd = KVD.install(sched, ex, ms)
    kd.steer = {"want": want, "ex_tokens": mapped, "page": PAGE, "limit_page": want // PAGE}
    return kd, clock


def test_steer_yield_gives_the_mapped_ids_back_and_the_extend_is_paid(caplog):
    pool, tree = _formb205_world()
    tree.nodes = []  # nothing evictable at all: only the steer's withheld (mapped) ids can pay
    kd, _clock = _kvdown(pool)
    assert mc._extend_relief_providers == [KVD._steer_yield_relief]
    with caplog.at_level(logging.WARNING):
        out = _alloc(tree)
    assert out is not None and kd.steer is None
    assert pool.residency_withheld_slots == 0  # the mapped stage covers the whole id space: the cap is released
    assert any("FORMHP-KV-DOWN steer-yield" in r.getMessage() for r in caplog.records)
    assert kd.counters["steer_yield"] == 1


def test_steer_yield_switch_off_leaves_the_cap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_STEER_YIELD", "0")
    pool, tree = _formb205_world()
    tree.nodes = []
    kd, _clock = _kvdown(pool)
    assert mc._extend_relief_providers == []
    with pytest.raises(mc.PrefillOutOfPages):
        _alloc(tree)
    assert kd.steer is not None and pool.residency_withheld_slots == 8 * PAGE


def test_steer_yield_never_lifts_a_real_stage_cap():
    """The stage moved under the steer (the tick engaged its own cap): the ids above it are NOT mapped -- no yield."""
    pool, tree = _formb205_world()
    kd, _clock = _kvdown(pool)
    kd.ex.tokens = CAP_PAGES * PAGE  # the stage shrank to the cap: it is the tick's cap now
    assert kd.extend_relief(242) == 0
    assert pool.residency_withheld_slots == 8 * PAGE


def test_no_new_steer_within_the_yield_hold(caplog):
    pool, tree = _formb205_world()
    kd, clock = _kvdown(pool)
    assert kd.extend_relief(242) == 8 * PAGE
    clock.t += 1.0
    with caplog.at_level(logging.INFO):
        kd._steer(None, pool, CAP_PAGES * PAGE, PAGE, (CAP_PAGES + 1) * PAGE)
    assert kd.steer is None and kd.counters["steer_yield_held"] == 1
    assert any("steer held" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# (b) FORMHP-PREFILL-DEFER: the pass is taken back, the request waits and is admitted later, once
# ---------------------------------------------------------------------------
class _Req:
    def __init__(self, rid, prefix=64, total=10000):
        self.rid = rid
        self.prefix_indices = torch.arange(prefix)
        self.full_untruncated_fill_ids = list(range(total))
        self.inflight_middle_chunks = 0
        self.extend_range = None
        self.pdflip_pool_parked = False
        self.reset_calls = 0

    def set_extend_range(self, a, b):
        self.extend_range = (a, b)

    def reset_for_retract(self):
        self.reset_calls += 1


def _formb_sched(pool_tree=None):
    pool, tree = pool_tree or _formb205_world()
    s = types.SimpleNamespace(
        _formhp_solo=True,
        ps=types.SimpleNamespace(pp_rank=0, tp_size=1, pp_size=1),
        tree_cache=tree, waiting_queue=[], chunked_req=None, anchor_tails=None, running_batch=None,
        max_total_num_tokens=4096,  # a LOW current stage must never read as "the whole pool"
        queued=[], released=[],
    )

    def _queue(req, is_retracted=False):
        s.queued.append((req, is_retracted))
        s.waiting_queue.append(req)

    s._add_request_to_queue = _queue
    return s


def _exc():
    return mc.PrefillOutOfPages("Prefill out of memory", need=242, free=0, evictable_reported=222848,
                                evictable_paid=0, evict_asked=242)


def _adder(new_chunked=None):
    return types.SimpleNamespace(new_chunked_req=new_chunked, new_anchor_tails=None)


@pytest.fixture
def _no_release(monkeypatch):
    calls = []
    monkeypatch.setattr(mc, "release_kv_cache", lambda req, tree, is_insert=True: calls.append((req.rid, is_insert)))
    return calls


def test_defer_mutant_switch_off_re_raises(monkeypatch, _no_release):
    """RED form: FLLIPER_FORMHP_PREFILL_DEFER=0 is the code before this branch on the Form B host (``not_group_p``):
    retreat() answers False and the caller re-raises -- the rank dies."""
    monkeypatch.setenv(R.FORMHP_DEFER_ENV, "0")
    s = _formb_sched()
    req = _Req("4d12218c")
    assert R.retreat(s, _exc(), None, [req], _adder()) is False
    assert s.queued == [] and _no_release == []


def test_defer_fresh_request_waits_at_the_head_and_is_never_answered_503(caplog, _no_release):
    s = _formb_sched()
    other = _Req("queued-behind")
    s.waiting_queue = [other]
    req = _Req("4d12218c", prefix=65472, total=65650)  # formb205: 178 uncached after a 65472-token loaded prefix
    for i in range(10):  # far past the group P's 3-then-503: Form B waits
        with caplog.at_level(logging.WARNING):
            assert R.retreat(s, _exc(), None, [req], _adder()) is True
        assert s.waiting_queue[0] is req and s.waiting_queue.count(req) == 1, "at the head, exactly once"
        s.waiting_queue.remove(req)  # the next pass's adder takes it out again
    assert req.reset_calls == 10 and _no_release == [("4d12218c", False)] * 10
    lines = [r.getMessage() for r in caplog.records if R.FORMHP_DEFER_MARK in r.getMessage()]
    assert len(lines) == 10 and "reason=prefill_out_of_pages need=242 free=0 evictable_reported=222848" in lines[0]
    assert not any("ABORT" in r.getMessage() for r in caplog.records)


def test_defer_carried_continuation_is_parked_in_place_not_queued(_no_release):
    s = _formb_sched()
    cont = _Req("chunked", prefix=4096, total=6000)
    s.chunked_req = cont
    assert R.retreat(s, _exc(), None, [cont], _adder(), carried_before=cont) is True
    assert cont.extend_range == (4096, 4096) and s.chunked_req is cont
    assert s.queued == [] and _no_release == [] and cont.reset_calls == 0, "no second copy of the continuation"
    assert cont.pdflip_pool_parked is False  # no group-P park on the Form B host: the next pass simply continues


def test_defer_a_request_larger_than_the_whole_id_space_is_answered(monkeypatch, _no_release):
    s = _formb_sched()
    answered = []
    monkeypatch.setattr(R, "_answer_abort", lambda sched, req, msg, queued_elsewhere: answered.append(req.rid))
    big = _Req("too-big", prefix=0, total=NUM_PAGES * PAGE + 1)
    assert R.retreat(s, _exc(), None, [big], _adder()) is True
    assert answered == ["too-big"] and s.queued == []


def test_defer_then_admitted_once_the_pool_has_room(_no_release):
    """The loop the scheduler runs: pass 1 cannot pay (nothing evictable, the running request holds the pool) -> DEFER;
    the running request finishes and its pages come back; pass 2 admits the same request, exactly once."""
    pool = _Pool([])
    tree = _Tree(pool, [])
    setattr(tree, SF.FLOOR_LOCAL_PP_ATTR, True)
    tree.uniform_avail_floor = 0
    s = _formb_sched((pool, tree))
    req = _Req("agent-7", prefix=0, total=178)
    s.waiting_queue = [req]
    admitted = []

    def one_pass():
        if not s.waiting_queue:
            return
        r = s.waiting_queue.pop(0)  # the adder admits the head
        try:
            _alloc(tree)
            admitted.append(r)
        except mc.PrefillOutOfPages as exc:
            if not R.retreat(s, exc, None, [r], _adder()):
                raise

    one_pass()
    assert admitted == [] and s.waiting_queue == [req]
    pool.free_ids(_ids(1, 8))  # the running request ended
    one_pass()
    assert admitted == [req] and s.waiting_queue == []
    one_pass()
    assert admitted == [req], "never twice"


def test_scheduler_call_site_catches_the_typed_exception_and_retreats():
    """The admission site still catches PrefillOutOfPages around prepare_for_extend and hands it to retreat()."""
    import pathlib

    src = (pathlib.Path(mc.__file__).resolve().parents[1] / "managers" / "scheduler.py").read_text()
    i = src.index("            new_batch.prepare_for_extend()\n")
    tail = src[i:i + 1500]
    assert "except PrefillOutOfPages as _oom:" in tail and "_prefill_oom_retreat.retreat(" in tail
