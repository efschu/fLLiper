# SPDX-License-Identifier: Apache-2.0
"""formhp-dstall-1107: the chunk room is not lent for a request whose lifetime gate fails INSIDE the adder's lock; FORMHP-DSTALL names the cost.

Boot 230v7d (boot_weg2_dkrnfnvfp4bbar1sw311071643_36c5913ee9_1107_164333.D.log, rev 36c5913ee, KV 1048576, three 340k sessions running,
two 761k-token requests queued): ``PDFLIP D-ADMIT-REFUSED rid=c4a9ffd6 ... gate=lifetime_locked price=393097 budget=334279.67 born=389001
extend=388937 max_new=4096 prefix=372544 uncached=6793 ... parts=[available=4736 evictable=704896 offset=2808 ... rem_total=706823.67]``. The
pre-lock count (706823.67) is the pre-check's budget (RoomGate.kv_budget); the adder locks the request's own matched prefix
(``_lock_node(req.last_node)``) and judges again: 706823.67 - 372544 = 334279.67 = the line's budget. Before this change the pre-check
passed (393097 < 706823.67), the room was lent (``CHUNK-ROOM LONGREST BEGIN rest 13421 rows``, 9 GiB), the adder refused, the room went back
(``FORMHP-ROOM-PAIR``): 160 empty lends in 30 min (v6b: 4), 42.9 s of decode waiting at the hand-back gate.

Pinned (CPU only, plain pytest):
  (1) the exact 230v7d numbers: price / born / pre-lock budget / locked budget of the log line; the pre-check keeps the request out of
      the room; the control (the old pre-check: no lock drop) lends it -- the mutant "lock drop 0" is red;
  (2) ``own_lock_drop`` counts only the nodes nothing else locks (a shared, already locked ancestor does not leave the budget twice) and
      skips the bottom segment whose device value is gone; the (hi-)mamba tree shape (full_lock_ref) agrees; an unreadable tree = 0;
  (3) a request that still fits after the lock lends the room (no false refusal); a waived request (cap-blind) is not refused;
  (4) FORMHP-DSTALL: an empty lend (ChunkFit grow + shrink without a forward) and the hand-back gate wait that follows are named in one
      throttled line with the decode ms; a wait without an empty lend is not attributed to one; the ON line and the FEATURE-EFFECT feed exist;
      the mutant "the pair does not report" is red; the gate's wait site is wired into HostKvElastic.handback_gate.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
PAGE = 64


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "FLLIPER_FORMHP_ROOM_REFUSAL_MEMO", "FLLIPER_FORMHP_ROOM_SEATED",
              "FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION"):
        monkeypatch.delenv(k, raising=False)
    KE.install(None)
    RG.stall_reset_for_tests()
    from flliper.srt import formhp_pdconc as _P

    _P.reset_serial_rounds_for_tests()
    yield
    KE.install(None)
    RG.stall_reset_for_tests()
    _P.reset_serial_rounds_for_tests()


class _Fit:
    cap, page = 16384, PAGE

    def __init__(self):
        self.asked = []
        self.last_room_grow = False
        self.last_room_pair = False

    def decide(self, forward_ct: int, first_rem=None, more_waiting=False) -> int:
        return 960

    def room(self, rows_fit: int, remaining: int, decoding: bool = False, **_facts) -> None:
        self.asked.append(remaining)
        self.last_room_grow = remaining >= cf.ROOM_MIN_ROWS


class _Req:
    def __init__(self, rid, n, dev=0, host=0, max_new=4096, out=0, node=None):
        self.rid = rid
        self.origin_input_ids = list(range(n))
        self.output_ids = list(range(out))
        self.prefix_indices = list(range(dev))
        self.host_hit_length = host
        self.sampling_params = types.SimpleNamespace(max_new_tokens=max_new)
        self.last_node = node

    def finished(self):
        return False


class _Alloc:
    def __init__(self, avail):
        self.avail = avail

    def available_size(self):
        return self.avail


class _Tree:
    def __init__(self, evictable, root=None):
        self.ev = evictable
        self.root_node = root

    def evictable_size(self):
        return self.ev


def _unified_node(parent, n_tokens, lock_ref=0, value=True):
    """A node of the unified radix tree: component_data[0] is the FULL component (value = the device rows, lock_ref)."""
    cd = types.SimpleNamespace(value=list(range(n_tokens)) if value else None, lock_ref=lock_ref)
    return types.SimpleNamespace(parent=parent, component_data=[cd])


def _path(sizes, locks=None, evicted_bottom=0):
    """root -> n nodes of the given sizes; ``locks`` = lock_ref per node; the last ``evicted_bottom`` nodes have no device value."""
    root = types.SimpleNamespace(parent=None, component_data=[types.SimpleNamespace(value=None, lock_ref=0)])
    locks = locks or [0] * len(sizes)
    cur, nodes = root, []
    for i, (n, lk) in enumerate(zip(sizes, locks)):
        cur = _unified_node(cur, n, lock_ref=lk, value=(i < len(sizes) - evicted_bottom))
        nodes.append(cur)
    return root, nodes


def _sched(queue, tree, avail=4736, running=3, limiter=6, seats=1, offset_tokens=2808):
    # offset: the running requests' decode reserve (budget = avail + evictable - offset); 3 running x max_new 4096 x ratio
    ratio = offset_tokens / (running * 4096) if running else 0.0
    run = [_Req(f"run{i}", 340000, dev=340000) for i in range(running)]
    s = types.SimpleNamespace(_formhp_chunk_fit=_Fit(), forward_ct=7, chunked_req=None, waiting_queue=list(queue), page_size=PAGE,
                              running_batch=types.SimpleNamespace(reqs=run, is_empty=lambda: not run),
                              token_to_kv_pool_allocator=_Alloc(avail), tree_cache=tree,
                              new_token_ratio_tracker=types.SimpleNamespace(current=ratio),
                              admission_limiter=types.SimpleNamespace(current=limiter), last_batch=None)
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


def _v7d(prefix_sizes=(200000, 172544)):
    """rid c4a9ffd6: prompt 761481 = prefix 372544 on the device + 388937 to load back / prefill (price 393097, born 389001)."""
    root, nodes = _path(list(prefix_sizes))
    req = _Req("c4a9ffd6", 761481, dev=372544, host=0, node=nodes[-1])
    tree = _Tree(evictable=704896, root=root)
    return req, tree, nodes


# ---------------------------------------------------------------------------------------------------------------------------
# (1) the 230v7d shape
# ---------------------------------------------------------------------------------------------------------------------------
def test_v7d_the_log_numbers_and_the_request_lends_no_room():
    req, tree, _ = _v7d()
    s = _sched([req], tree)
    price, born = RG.lifetime_price(s, req)
    assert (price, born) == (393097, 389001)  # the D-ADMIT-REFUSED line's price= born=
    budget, gap = RG.kv_budget(s)
    assert abs(budget - 706823.67) < 0.5 and gap == 0  # the line's rem_total=706823.67 (the pre-lock count)
    assert RG.own_lock_drop(s, req) == 372544  # the whole prefix was evictable until the lock
    assert abs((budget - RG.own_lock_drop(s, req)) - 334279.67) < 0.5  # the line's budget=334279.67 (lifetime_locked)
    assert RG.precheck_refuses(s, req, budget, gap) is None  # the old pre-check: 393097 < 706823.67 -> admit (the defect)
    from flliper.srt.managers import admission_budget as AB

    got = RG.precheck_refuses(s, req, AB.budget_for_req(s, req), gap)  # the adder's own reading: one lock deduction
    assert got is not None and got[0] == 393097 and abs(got[1] - 334279.67) < 0.5
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [0]  # no room for it: no grow, no 9 GiB lend, no hand-back wait
    assert s._formhp_room_gate.n_locked == 1 and s._formhp_room_gate.n_precheck == 1
    assert RG.blocks(RG.pass_begin(s), s, req, count=False) == "kv-price-locked"


def _blocks_budget(s, req, monkeypatch):
    """The budget the room gate's pre-check compared the price against (captured at ``precheck_refuses``)."""
    seen = []
    orig = RG.precheck_refuses
    monkeypatch.setattr(RG, "precheck_refuses", lambda sc, r, b, g: (seen.append(b), orig(sc, r, b, g))[1])
    RG.blocks(RG.pass_begin(s), s, req, count=False)
    return seen


def test_room_gate_and_adder_first_gate_read_one_number_with_exactly_one_lock_deduction(monkeypatch):
    """follow-up 7: the room gate's refusal budget and the adder's first lifetime gate (``rem_total_tokens - own_lock_rows``, schedule_policy
    after formhp-admission-giants-1107) are ONE number on the same stub tree: 706823.67 - 372544 = 334279.67 (the log's lifetime_locked budget)."""
    from flliper.srt.managers import admission_budget as AB

    req, tree, _ = _v7d()
    s = _sched([req], tree)
    bare, _gap = RG.kv_budget(s)
    drop = AB.own_lock_rows(s.tree_cache, req.last_node)
    adder_first = bare - drop
    assert drop == 372544 and abs(adder_first - 334279.67) < 0.5
    assert _blocks_budget(s, req, monkeypatch) == [adder_first]


def test_mutant_a_double_lock_deduction_is_red(monkeypatch):
    from flliper.srt.managers import admission_budget as AB

    req, tree, _ = _v7d()
    s = _sched([req], tree)
    bare, _gap = RG.kv_budget(s)
    drop = AB.own_lock_rows(s.tree_cache, req.last_node)
    adder_first = bare - drop
    monkeypatch.setattr(AB, "budget_for_req", lambda src, r, locked=False: bare - 2 * drop)  # the old own_lock subtraction on top of the AB one
    seen = _blocks_budget(s, req, monkeypatch)
    with pytest.raises(AssertionError):
        assert seen == [adder_first]


def test_mutant_no_lock_drop_lends_the_room_again_is_red(monkeypatch):
    """The mutant = the old pre-check (``own_lock_drop`` 0): the room is lent for the request the adder refuses in its lock."""
    req, tree, _ = _v7d()
    monkeypatch.setattr(RG, "own_lock_drop", lambda sched, r: 0)
    s = _sched([req], tree)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked and s._formhp_chunk_fit.asked[0] > 0  # the room is asked for it (the 230v7d shape)
    with pytest.raises(AssertionError):
        assert s._formhp_chunk_fit.asked == [0]


def test_control_gate_off_the_room_is_lent_for_it(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_REFUSAL_MEMO", "0")
    req, tree, _ = _v7d()
    s = _sched([req], tree)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked and s._formhp_chunk_fit.asked[0] > 0  # the 230v7d shape: the room is asked for the request


def test_the_funds_flip_state_does_not_reopen_the_room(monkeypatch):
    """230v7d: the evictable count swung 704896 <-> 373376 as running sessions ended; at 704896 the old pre-check admitted, at 373376 it
    refused. After the lock the verdict is 'refuse' in BOTH states (the memo's funds lift does not matter any more)."""
    req, tree, _ = _v7d()
    s = _sched([req], tree)
    for ev in (704896, 373376, 692096, 373120):
        tree.ev = ev
        budget, gap = RG.kv_budget(s)
        from flliper.srt.managers import admission_budget as AB

        assert RG.precheck_refuses(s, req, AB.budget_for_req(s, req), gap) is not None, ev


# ---------------------------------------------------------------------------------------------------------------------------
# (2) own_lock_drop
# ---------------------------------------------------------------------------------------------------------------------------
def test_own_lock_drop_counts_only_nodes_nothing_else_locks():
    root, nodes = _path([1000, 2000, 3000], locks=[1, 0, 0])  # the root-most node is held by a running request: it left the evictable count already
    s = _sched([], _Tree(10 ** 6, root))
    assert RG.own_lock_drop(s, _Req("r", 6000, node=nodes[-1])) == 5000


def test_own_lock_drop_skips_the_evicted_bottom_segment():
    root, nodes = _path([1000, 2000, 3000], evicted_bottom=1)  # the last node's device rows are gone (host only)
    s = _sched([], _Tree(10 ** 6, root))
    assert RG.own_lock_drop(s, _Req("r", 6000, node=nodes[-1])) == 3000


def test_own_lock_drop_mamba_tree_shape_and_unreadable_trees():
    root = types.SimpleNamespace(parent=None)
    a = types.SimpleNamespace(parent=root, value=list(range(700)), full_lock_ref=0, evicted=False)
    b = types.SimpleNamespace(parent=a, value=list(range(300)), full_lock_ref=2, evicted=False)
    c = types.SimpleNamespace(parent=b, value=list(range(100)), full_lock_ref=0, evicted=False)
    s = _sched([], _Tree(10 ** 6, root))
    assert RG.own_lock_drop(s, _Req("r", 1100, node=c)) == 800  # a + c; b is locked already
    assert RG.own_lock_drop(s, _Req("r", 1100, node=None)) == 0  # no last_node
    s2 = _sched([], _Tree(10 ** 6, None))
    assert RG.own_lock_drop(s2, _Req("r", 1100, node=c)) == 0  # no root_node: no verdict change
    broken = types.SimpleNamespace(parent=None, component_data=[])  # a node chain that never reaches the root
    assert RG.own_lock_drop(s, _Req("r", 1100, node=broken)) == 0


# ---------------------------------------------------------------------------------------------------------------------------
# (3) no false refusal
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_request_that_still_fits_after_its_own_lock_lends_the_room():
    root, nodes = _path([20000])
    req = _Req("fits", 50000, dev=20000, node=nodes[-1])  # price 30000 + 64 + 4096 = 34160; budget 4736 + 700000 - 2808 - 20000 locked
    s = _sched([req], _Tree(700000, root))
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked and s._formhp_chunk_fit.asked[0] > 0
    assert s._formhp_room_gate.n_locked == 0


def test_the_cap_blind_waiver_still_applies_after_the_lock(monkeypatch):
    """The adder's ``_cap_lifetime_waiver`` (born < budget and price < budget + gap) is judged at the LOCKED budget, like the in-lock gate."""
    from flliper.srt.mem_cache import common as MC

    root, nodes = _path([20000])
    req = _Req("w", 50000, dev=20000, node=nodes[-1])  # born 30064, price 34160; raw budget 52000, locked 32000
    s = _sched([req], _Tree(48000, root), avail=4000, running=0)
    monkeypatch.setattr(MC, "cap_blind_gap_published", lambda tree: 0)
    assert RG.blocks(RG.pass_begin(s), s, req, count=False) == "kv-price-locked"  # 34160 >= 32000, no waiver
    monkeypatch.setattr(MC, "cap_blind_gap_published", lambda tree: 4000)
    assert RG.blocks(RG.pass_begin(s), s, req, count=False) is None  # born 30064 < 32000 and 34160 < 32000 + 4000: waived
    s = _sched([req], _Tree(40000, root), avail=4000, running=0)  # raw 44000, locked 24000 <= born 30064: not waivable
    assert RG.blocks(RG.pass_begin(s), s, req, count=False) == "kv-price-locked"


# ---------------------------------------------------------------------------------------------------------------------------
# (4) FORMHP-DSTALL
# ---------------------------------------------------------------------------------------------------------------------------
class _Ex:
    k = 81
    tokens = 524288
    room_owed = False

    def __init__(self):
        self.transient = 0
        self.calls = []
        self.arena = types.SimpleNamespace(mapped=lambda k: 40000 * MIB, slots_boot=132)

    def set_transient(self, n):
        self.calls.append(n // MIB)
        self.transient = n


def _real_fit(monkeypatch):
    ex = _Ex()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda rows: int((900 + 0.25 * rows) * MIB))
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    fit = cf.ChunkFit(16384, PAGE)
    fit._avail = 1500 * MIB
    return fit, ex


def test_an_empty_lend_and_its_handback_wait_are_named_in_one_line(monkeypatch, caplog):
    fit, ex = _real_fit(monkeypatch)
    fit._decide_ct = 41
    fit.room(960, 57942)
    assert ex.transient > 0
    with caplog.at_level("INFO", logger=RG.logger.name):
        fit.room(fit.cap, 0)  # the room goes back with no extend forward: an empty lend (the pair)
        assert fit.room_pairs == 1 and RG.STALL["tot"]["empty_lends"] == 1 and RG.STALL["pending_empty"] == 1
        assert not [r for r in caplog.records if "FORMHP-DSTALL" in r.getMessage()]  # the cost is not known yet: no line
        RG.note_gate_wait(744.3)  # the decode batch waited at the hand-back gate for it (230v7d: decode_wait_ms 513-758)
    assert RG.STALL["tot"]["empty_wait_ms"] == pytest.approx(744.3) and RG.STALL["pending_empty"] == 0
    lines = [r.getMessage() for r in caplog.records if "FORMHP-DSTALL" in r.getMessage()]
    assert len(lines) == 1 and "FORMHP-DSTALL cause=empty-room-lend" in lines[0]
    assert "empty_lends=1" in lines[0] and "decode_wait_ms_after_empty_lends=744" in lines[0] and "hand_back_waits=1" in lines[0]


def test_a_handback_wait_without_an_empty_lend_is_not_attributed_to_one(caplog):
    with caplog.at_level("INFO", logger=RG.logger.name):
        RG.note_gate_wait(250.0)
    assert RG.STALL["tot"]["empty_wait_ms"] == 0.0 and RG.STALL["tot"]["gate_wait_ms"] == 250.0
    lines = [r.getMessage() for r in caplog.records if "FORMHP-DSTALL" in r.getMessage()]
    assert len(lines) == 1 and "cause=room-handback" in lines[0] and "decode_wait_ms_after_empty_lends=0" in lines[0]


def test_the_stall_line_is_throttled_and_only_printed_with_something_in_the_window(monkeypatch, caplog):
    t = [100.0]
    monkeypatch.setitem(RG.STALL, "clock", lambda: t[0])
    assert RG._stall_line() is None  # nothing in the window: silence
    with caplog.at_level("INFO", logger=RG.logger.name):
        RG.note_gate_wait(250.0)  # the first wait of the process prints at once (no window clock yet)
        assert RG.STALL["win"]["gate_waits"] == 0
        RG.note_empty_lend(9043, 52)
        RG.note_gate_wait(700.0)  # 0 s after the last print: throttled, the sums wait
        assert RG.STALL["win"]["empty_lends"] == 1 and RG.STALL["win"]["gate_waits"] == 1
        t[0] += RG.STALL_LINE_EVERY_S + 0.1
        RG.note_empty_lend(9043, 52)  # an empty lend alone does not print inside two intervals (its cost is not known)
        assert RG.STALL["win"]["empty_lends"] == 2
        RG.note_gate_wait(600.0)  # the window is older than one interval: printed with both waits
        assert RG.STALL["win"]["empty_lends"] == 0 and RG.STALL["tot"]["empty_lends"] == 2
    lines = [r.getMessage() for r in caplog.records if "FORMHP-DSTALL" in r.getMessage()]
    assert len(lines) == 2 and "cause=room-handback" in lines[0]
    assert "cause=empty-room-lend" in lines[1] and "empty_lends=2" in lines[1] and "decode_wait_ms_after_empty_lends=1300" in lines[1]  # 700 + 600


def test_an_empty_lend_without_any_gate_wait_is_printed_when_overdue(monkeypatch, caplog):
    t = [100.0]
    monkeypatch.setitem(RG.STALL, "clock", lambda: t[0])
    with caplog.at_level("INFO", logger=RG.logger.name):
        RG.note_empty_lend(9043, 52)  # the window's clock starts here: no cost known, no line
        assert not [r for r in caplog.records if "FORMHP-DSTALL" in r.getMessage()]
        t[0] += 2 * RG.STALL_LINE_EVERY_S + 0.1  # no decode waited behind it for two intervals
        RG.note_empty_lend(9043, 52)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-DSTALL" in r.getMessage()]
    assert len(lines) == 1 and "empty_lends=2" in lines[0] and "decode_wait_ms_after_empty_lends=0" in lines[0]


def test_mutant_the_pair_does_not_report_is_red(monkeypatch):
    monkeypatch.setattr(RG, "note_empty_lend", lambda *a, **k: None)
    fit, ex = _real_fit(monkeypatch)
    fit._decide_ct = 41
    fit.room(960, 57942)
    fit.room(fit.cap, 0)
    assert fit.room_pairs == 1
    with pytest.raises(AssertionError):
        assert RG.STALL["tot"]["empty_lends"] == 1  # the instrument line is missing -> this pin goes red


def test_on_line_and_the_wait_site_are_wired():
    on = RG.on_line()
    assert on.startswith("FORMHP-ROOM-GATE ON:") and "lifetime_locked" in on and "FEATURE-EFFECT room-lend-waste" in on and "FORMHP-DSTALL" in on
    assert "note_gate_wait" in inspect.getsource(KE.HostKvElastic.handback_gate)  # the wait at the gate reaches the instrument
    assert "note_empty_lend" in inspect.getsource(cf.ChunkFit._note_room_shrink)
    assert "note_on" in inspect.getsource(H.chunk_fit_width)


def test_feature_effect_is_registered_and_fed(monkeypatch):
    from flliper.srt import feature_effect as fe

    monkeypatch.setattr(fe, "on", lambda: True)
    RG.note_empty_lend(9043, 52)
    RG.note_gate_wait(700.0)
    f = fe._FEATURES.get(RG.STALL_NAME)
    assert f is not None and f.hyp.metric == "decode_wait_ms_per_empty_lend" and f.hyp.target == 0.0
    assert f.samples.get("metric") and f.samples["metric"][-1] == pytest.approx(700.0)
