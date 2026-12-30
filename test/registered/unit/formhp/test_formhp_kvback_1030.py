# SPDX-License-Identifier: Apache-2.0
"""formhp-kvback-1030: three placement levers from KALT-UNTER-AGENTENLAST-1030 (formb204pd, five agents). CPU only.

Hebel 1 (FLLIPER_FORMHP_KV_BACK): the KV gives a stage back to the experts.
  (a) only a grow that RAISED the KV tokens starts the stage deadband -- a chunk-room grow re-armed it ("shrink held
      9.3/30 s" behind the room grow);
  (b) a shrink held by pages a RUNNING request locks above the wanted stage ("locked/kept 17472" to the end, the
      agents' shared prompt) moves those pages down (d_kv_compact, single rank); the DFlash window mapper re-keys its rows.
  Danger direction: a shrink although the need is above the lower stage, or a running request that loses its KV. Pinned: the
  need window still holds the shrink; a lock the running batch does not explain, a chunked prefill, an extend in flight and a
  side read refuse the move by name; the moved bytes are the same bytes, the request row names them.
Hebel 2 (FLLIPER_FORMHP_SWAP_HEAT_SPLIT): prefill windows stay out of the decode placement's heat.
Hebel 3 (FLLIPER_FORMHP_SWAP_BACKLOG_NET): spare/lane-refused pairs do not open the repair window.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_down as KDN  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.srt.mem_cache.allocator.base import (  # noqa: E402
    LISTENER_ROLE_SLOT_MIRROR,
    mark_listener,
)
from flliper.srt.pdflip import d_kv_compact as KC  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _load(_HERE / "test_formhp_kv_elastic_1026.py", "_kb_kv_elastic")
sys.path.insert(0, str(_HERE.parent / "pdflip"))
S77 = _load(_HERE.parent / "pdflip" / "test_s77_kv_compact_s9_hold_1019.py", "_kb_s77")
FULL = S77.FULL

STAGES = (1000, 2000, 4000, 7000)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_KV_BACK", "FLLIPER_FORMHP_KV_BACK_RETRY_S", "FLLIPER_FORMHP_SWAP_HEAT_SPLIT",
              "FLLIPER_FORMHP_SWAP_PREFILL_HEAT_W", "FLLIPER_FORMHP_SWAP_BACKLOG_NET", "FLLIPER_FORMHP_SWAP_BACKLOG",
              "FLLIPER_FORMHP_SWAP_BACKLOG_RATIO", "FLLIPER_FORMHP_SWAP_BACKLOG_MIN"):
        monkeypatch.delenv(k, raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def test_defaults_on():
    assert ke.kv_back_on() and sc.heat_split_on() and sc.backlog_net_on()
    assert sc.prefill_heat_w() == 0.0 and ke.kv_back_retry_s() == 5.0


# ================================================================================================================================
# Hebel 1 (a): the stage deadband counts from KV stage grows only
# ================================================================================================================================
def _ex_clock(t):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.clock = lambda: t["now"]
    return ex


def test_a_room_grow_no_longer_rearms_the_stage_deadband(monkeypatch):
    """formb204pd: the stage grew long ago, a chunk room grew 9 s ago -- the shrink was held (deadband)."""
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    t = {"now": 1000.0}
    ex = _ex_clock(t)
    ex._last_stage_grow_t = 900.0  # the last KV stage grow: 100 s ago
    ex._last_grow_t = 991.0        # a chunk room grow: 9 s ago
    assert ex.shrink_held() is None
    monkeypatch.setenv("FLLIPER_FORMHP_KV_BACK", "0")  # Notaus: the pre-1030 form holds it
    assert "9.0/30" in ex.shrink_held()


def test_a_stage_grow_still_holds_the_shrink_hysteresis(monkeypatch):
    """#255 / formb66: an end event right after a STAGE grow does not shrink (the deadband is not weakened)."""
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    t = {"now": 1000.0}
    ex = _ex_clock(t)
    ex._last_stage_grow_t = ex._last_grow_t = 995.0
    held = ex.shrink_held()
    assert held is not None and "5.0/30" in held and "KV stage" in held
    t["now"] = 1031.0
    assert ex.shrink_held() is None


def _world_tick(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AIR_DEMAND", "0")
    w = KV._world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    return w, t


def test_grow_stamps_the_stage_time_only_when_the_kv_tokens_rose(monkeypatch):
    w, t = _world_tick(monkeypatch)
    s = KV._sched(waiting_tokens=(3500,))
    ke.scheduler_tick(s)  # the turn arrives: a stage grow
    assert w.ex.tokens == 4000 and w.ex._last_stage_grow_t == 100.0 and w.ex._last_grow_t == 100.0
    t["now"] = 140.0
    w.ex._k_cache.clear()
    w.ex.grow(w.ex.tokens, why="room", waiting="chunk")  # the KV stays: a room-shaped grow
    assert w.ex._last_grow_t == 140.0 and w.ex._last_stage_grow_t == 100.0
    assert w.ex.shrink_held() is None  # 40 s after the stage grow: not held by the room


def test_no_shrink_while_the_need_was_above_the_lower_stage_within_the_window(monkeypatch):
    """Danger direction (KV shrink trotz Bedarf): with the room no longer re-arming the deadband, the sustained-low-use
    window (HPA) still holds a shrink whose need reached the mapped stage within FLLIPER_FORMHP_KV_SHRINK_HOLD_S."""
    w, t = _world_tick(monkeypatch)
    s = KV._sched(waiting_tokens=(3500,))
    ke.scheduler_tick(s)
    s.running_batch.reqs, s.waiting_queue = list(s.waiting_queue), []
    ke.scheduler_tick(s)
    t["now"] += 31.0  # past the stage deadband; the need (3500 + air) still sits in the window
    ke.scheduler_tick(s)
    s.running_batch.reqs = []  # the turn ends: the end event wants the shrink
    t["now"] += 1.0
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and w.ex.counters["shrink"] == 0, "shrank while the need was above the lower stage"
    t["now"] += 31.0
    for _ in range(40):
        ke.scheduler_tick(s)
    assert w.ex.tokens < 4000 and w.ex.counters["shrink"] >= 1  # sustained low use: it goes


# ================================================================================================================================
# Hebel 1 (b): the locked pages above the wanted stage move down
# ================================================================================================================================
P, NP, B = 4, 32, 16


def _req(rid, idx, last_node, row, prefix=None):
    return types.SimpleNamespace(rid=rid, req_pool_idx=idx, last_node=last_node, kv_allocated_len=int(row.numel()),
                                 origin_input_ids=[0] * int(row.numel()), output_ids=[], prefix_indices=prefix)


def _lock_path(node, k=1):
    x = node
    while x is not None and x.parent is not None:
        x.component_data[FULL].lock_ref += k
        x = x.parent


class _NoCarryMirror:
    """A slot mirror without an alias: its rows cannot follow a move."""

    def __init__(self):
        self.device = "cpu"
        self.q = []

    def on_global_free(self, idx):
        self.q.append(("free", idx.clone()))


class _Mirror(_NoCarryMirror):
    """The DFlash window mapper's queue as the move sees it: ordered alias / free entries (bound methods, as the real
    ``DraftKVSlotMapper``)."""

    def on_global_alias(self, src, dst):
        self.q.append(("alias", src.clone(), dst.clone()))


def _move_world(monkeypatch, *, lock_extra=0, mirror=None):
    """The agents' shared prompt (pages 20, 21) locked by the running request + its decode tail (page 25), all above the
    wanted stage (page 16); the request row and prefix name them."""
    alloc = S77._alloc(NP, P)
    tree = S77.Tree(alloc)
    cop = S77._Copier(NP, P)
    x = S77._node(tree, alloc, [20, 21], P, backed=False)
    S77._take(alloc, [25])
    _lock_path(x, 1 + lock_extra)
    row = torch.cat([x.component_data[FULL].value, S77._tokens([25], P)])
    req = _req("agent-1", 0, x, row, prefix=x.component_data[FULL].value.clone())
    rtt = torch.zeros(1, 64, dtype=torch.int32)
    rtt[0, :row.numel()] = row.to(torch.int32)
    sched = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=rtt),
                                  running_batch=types.SimpleNamespace(reqs=[req]), waiting_queue=[], chunked_req=None,
                                  last_batch=None, tree_cache=tree, token_to_kv_pool_allocator=alloc)
    if mirror is not None:
        alloc.register_free_listener(mark_listener(lambda i: mirror.on_global_free(i), LISTENER_ROLE_SLOT_MIRROR, mirror),
                                     mark_listener(lambda: None, LISTENER_ROLE_SLOT_MIRROR, mirror))
    monkeypatch.setattr(V, "kv_page_buffers", lambda sch, mirror_carry=False: ([], None))
    monkeypatch.setattr(V.KvPageCopier, "from_buffers", classmethod(lambda cls, bufs, page: cop))
    t = {"now": 10.0}
    ex = types.SimpleNamespace(tokens=NP * P, clock=lambda: t["now"])
    ms = types.SimpleNamespace(stage_tokens=(B * P, NP * P), air_tokens=8, pending=None)
    kd = KDN.KvDown(sched, ex, ms, clock=lambda: t["now"])
    return kd, alloc, tree, cop, x, req, rtt, sched, t


def test_the_locked_shared_prompt_above_the_wanted_stage_moves_down_byte_for_byte(monkeypatch, caplog):
    kd, alloc, tree, cop, x, req, rtt, sched, t = _move_world(monkeypatch)
    caplog.set_level(logging.INFO, KDN.logger.name)
    before = cop.t[rtt[0, :3 * P].long()].clone()
    floor0 = V.max_live_page(alloc) * P
    floor = kd._move_locked(tree, alloc, B * P, P, floor0, False)
    assert floor is not None and floor <= B * P, "the floor still holds the shrink"
    row = rtt[0, :3 * P].long()
    assert int((row // P).max()) <= B
    assert torch.equal(cop.t[row], before), "the running request's KV lost its bytes"
    assert torch.equal(row[:2 * P], x.component_data[FULL].value.long())
    assert torch.equal(req.prefix_indices.long(), x.component_data[FULL].value.long())
    assert kd.counters["moves"] == 1 and kd.counters["moved_pages"] == 3
    assert any("FORMHP-KV-BACK move " in r.getMessage() and "moved_pages=3" in r.getMessage() for r in caplog.records)


def test_the_draft_window_mapper_rekeys_free_dst_alias_free_src_in_that_order(monkeypatch):
    m = _Mirror()
    kd, alloc, tree, cop, x, req, rtt, sched, t = _move_world(monkeypatch, mirror=m)
    src_tok = rtt[0, :3 * P].long().clone()
    kd._move_locked(tree, alloc, B * P, P, V.max_live_page(alloc) * P, False)
    dst_tok = rtt[0, :3 * P].long()
    kinds = [e[0] for e in m.q]
    assert kinds == ["free", "alias", "free"]
    assert torch.equal(m.q[0][1].sort().values, dst_tok.sort().values)                     # free(dst): stale keys
    s_alias, d_alias = m.q[1][1], m.q[1][2]
    pair = dict(zip(s_alias.tolist(), d_alias.tolist()))
    assert all(pair[int(a)] == int(b) for a, b in zip(src_tok, dst_tok)), "a draft row would follow the wrong slot"
    assert torch.equal(m.q[2][1].sort().values, src_tok.sort().values)                     # free(src)


@pytest.mark.parametrize("who", ["unexplained_lock", "chunked", "extend_in_flight", "side_read"])
def test_a_move_that_could_lose_kv_is_refused_by_name_and_nothing_changes(monkeypatch, caplog, who):
    kd, alloc, tree, cop, x, req, rtt, sched, t = _move_world(monkeypatch, lock_extra=1 if who == "unexplained_lock" else 0)
    if who == "chunked":
        sched.chunked_req = types.SimpleNamespace(rid="pf")
    elif who == "extend_in_flight":
        sched.last_batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True))
    elif who == "side_read":
        from flliper.srt import formhp_pdconc as _pdc

        monkeypatch.setattr(_pdc, "side_read_active", lambda: True)
    caplog.set_level(logging.INFO, KDN.logger.name)
    row0, free0 = rtt.clone(), alloc.free_pages.clone()
    assert kd._move_locked(tree, alloc, B * P, P, V.max_live_page(alloc) * P, False) is None
    assert torch.equal(rtt, row0) and torch.equal(alloc.free_pages, free0) and not cop.copies
    assert kd.counters["move_refused"] == 1 and kd.counters["moves"] == 0
    assert any("FORMHP-KV-BACK move-refused" in r.getMessage() for r in caplog.records)


def test_a_refusal_is_not_repeated_within_the_retry_time_but_an_end_event_retries(monkeypatch):
    kd, alloc, tree, cop, x, req, rtt, sched, t = _move_world(monkeypatch)
    sched.chunked_req = types.SimpleNamespace(rid="pf")
    f = V.max_live_page(alloc) * P
    assert kd._move_locked(tree, alloc, B * P, P, f, False) is None
    assert kd._move_locked(tree, alloc, B * P, P, f, False) is None and kd.counters["move_skipped"] == 1
    sched.chunked_req = None
    assert kd._move_locked(tree, alloc, B * P, P, f, True) <= B * P  # an end event looks again at once
    t["now"] += 6.0


def test_kv_back_off_keeps_the_kvdown_pass_as_it_was(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_BACK", "0")
    called = []
    monkeypatch.setattr(KDN.KvDown, "_move_locked", lambda self, *a, **k: called.append(a))
    kd, alloc, tree, cop, x, req, rtt, sched, t = _move_world(monkeypatch)
    monkeypatch.setattr(KDN, "demote_above", lambda *a, **k: KDN.DownResult())
    kd._held = lambda want: None
    kd.ex.ahead_stop = lambda: None
    kd._steer = lambda *a, **k: None
    kd._pass(0, False, V.max_live_page(alloc) * P)
    assert not called


def test_listener_rule_form_a_unchanged_form_b_carries_a_carrying_mirror():
    alloc = S77._alloc(NP, P)
    m = _Mirror()
    alloc.register_free_listener(mark_listener(lambda i: m.on_global_free(i), LISTENER_ROLE_SLOT_MIRROR, m),
                                 mark_listener(lambda: None, LISTENER_ROLE_SLOT_MIRROR, m))
    assert "slot-lifetime mirror" in V.kv_listener_refusal(alloc)        # S84 default: refused
    assert V.kv_listener_refusal(alloc, mirror_carry=True) is None        # Form B: the mapper carries its rows
    alloc.register_alias_listener(m.on_global_alias)                      # its own dedup carry: still the same owner
    assert V.kv_listener_refusal(alloc, mirror_carry=True) is None
    alloc2 = S77._alloc(NP, P)
    m2 = _NoCarryMirror()                                                  # a mirror that cannot carry: refused
    alloc2.register_free_listener(mark_listener(lambda i: m2.on_global_free(i), LISTENER_ROLE_SLOT_MIRROR, m2), None)
    assert V.kv_listener_refusal(alloc2, mirror_carry=True) is not None


def test_kv_page_buffers_skips_the_window_pool_only_under_mirror_carry(monkeypatch):
    m = _Mirror()
    alloc = S77._alloc(NP, P)
    alloc.register_free_listener(mark_listener(lambda i: m.on_global_free(i), LISTENER_ROLE_SLOT_MIRROR, m), None)
    window_pool = types.SimpleNamespace(pdflip_slot_mapper=m, page_size=P, size=40,
                                        weird=torch.zeros(NP * P + P, 2))  # a tensor the walk would refuse by name
    monkeypatch.setattr(V, "_kv_pools_of", lambda s: [("target", types.SimpleNamespace(page_size=P)),
                                                      ("draft", window_pool)])
    monkeypatch.setattr(V, "_is_pool", lambda v: False)
    sched = types.SimpleNamespace(token_to_kv_pool_allocator=alloc)
    bufs, why = V.kv_page_buffers(sched, mirror_carry=True)
    assert why is None and bufs == []
    bufs, why = V.kv_page_buffers(sched)
    assert why is not None  # Form A: refused (the mirror, as before)


# ================================================================================================================================
# Hebel 2: prefill windows stay out of the decode heat
# ================================================================================================================================
E = 16
CAP = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _exec(L=2):
    s = sc.CascadeSettings(period_rounds=16, decay=0.75, min_observations=1, max_swaps_per_layer=4, slots_per_peer=8,
                           background=False, summary_every_s=0.0)
    tabs = TierTables.initial(L, E, CAP)
    return sc.CascadeExecutor(tabs, s.executor_config(), s, clock=Clock()), tabs


def _state(ex):
    return (ex.heat.copy(), ex.heat_fresh.copy(), ex.heat_fresh_dec.copy(), ex.win.copy(), ex.since.copy(), ex.block.copy(),
            ex.since_move.copy(), dict(ex.tier_lookups), ex.tuner.decode_lookups, ex.tuner.decode_windows)


@pytest.mark.parametrize("size", [40.0, 5000.0])  # a small prefill (was undamped) and a prompt-size one (was blended)
def test_a_prefill_window_leaves_every_decode_heat_input_untouched(size):
    ex, _tabs = _exec()
    for _ in range(20):
        for l in range(2):
            ex.observe_row(l, np.ones(E))
    before = _state(ex)
    pf = np.zeros(E)
    pf[[3, 7, 11]] = size
    ex.observe_prefill_row(0, pf)
    after = _state(ex)
    for a, b in zip(before, after):
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b)
        else:
            assert a == b
    assert ex.prefill_windows == 1 and ex.prefill_lookups == pf.sum() and ex.heat_prefill[0, 3] == size


def test_heat_split_off_is_observe_row():
    os.environ["FLLIPER_FORMHP_SWAP_HEAT_SPLIT"] = "0"
    try:
        a, _ = _exec()
        b, _ = _exec()
        row = np.arange(E, dtype=np.float64)
        a.observe_prefill_row(1, row)
        b.observe_row(1, row)
        assert np.array_equal(a.heat, b.heat) and np.array_equal(a.win, b.win) and a.prefill_windows == 0
    finally:
        del os.environ["FLLIPER_FORMHP_SWAP_HEAT_SPLIT"]


def test_a_damped_prefill_weight_enters_usage_and_fresh_but_never_the_decode_heat(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PREFILL_HEAT_W", "0.1")
    ex, _ = _exec()
    pf = np.zeros(E)
    pf[5] = 10.0
    ex.observe_prefill_row(0, pf)
    assert ex.heat[0, 5] > 0.0 and ex.heat_fresh[0, 5] > 0.0
    assert ex.heat_fresh_dec[0, 5] == 0.0 and int(ex.win[0]) == 0


def test_the_observer_routes_prefill_rows_to_the_split_and_keeps_the_prior_recorder():
    from flliper.srt.formhp_construct import ExecutorObserver

    got = {"pf": [], "row": [], "rec": []}
    exe = types.SimpleNamespace(observe_prefill_row=lambda l, r: got["pf"].append((l, r.copy())),
                                observe_row=lambda l, r: got["row"].append((l, r.copy())))
    rec = types.SimpleNamespace(add=lambda l, r: got["rec"].append(l))
    obs = ExecutorObserver(exe, E, recorder=rec)
    obs.prefill_counts(2, torch.ones(E, dtype=torch.int64))
    assert len(got["pf"]) == 1 and not got["row"] and got["rec"] == [2]
    from flliper.srt import formhp_worker_forward as WF

    WF._observe_prefill(obs, 3, ids=torch.tensor([[1, 2], [2, 5]]))
    assert got["pf"][-1][0] == 3 and got["pf"][-1][1][2] == 2


# ================================================================================================================================
# Hebel 3: spare/lane-refused pairs do not count in the backlog trigger
# ================================================================================================================================
def test_backlog_trigger_counts_without_the_admission_refusals(monkeypatch):
    assert sc.backlog_trigger_pairs(2406, 2406) == 0  # formb204pd: 100 % mailbox/no_spare
    assert sc.backlog_trigger_pairs(2406, 400) == 2006
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_BACKLOG_NET", "0")
    assert sc.backlog_trigger_pairs(2406, 2406) == 2406


def test_a_backlog_of_only_no_spare_pairs_opens_no_window_but_a_real_one_does(monkeypatch):
    import threading

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips = d.IDLE, None, {}
    d._done, d._tick_ev = threading.Event(), threading.Event()
    d._urgent_until = 0.0
    d.urgent_jobs = 0
    assert not d.backlog_check(False, 300, sc.backlog_trigger_pairs(1500, 1500)) and not d.urgent_now()
    assert d.backlog_check(False, 300, sc.backlog_trigger_pairs(1500, 100)) and d.urgent_now()


def test_plan_programs_counts_the_admission_refusals(monkeypatch):
    ex, tabs = _exec(L=2)
    for _ in range(40):
        row = np.zeros(E)
        cpu = np.nonzero(np.asarray(tabs.tier_of[0]) == TIER_CPU)[0]
        row[cpu] = 50.0  # the CPU experts are the hot ones: the plan wants to promote them
        for l in range(2):
            ex.observe_row(l, row)
    ex.decay_usage()
    chosen, planned, link, deferred = ex.plan_programs(lambda prog: False)  # every pair refused by the admission
    assert deferred > 0 and ex.last_deferred_admission == deferred and not chosen


def test_calm_line_once_a_minute(monkeypatch, caplog):
    caplog.set_level(logging.INFO, sc.logger.name)
    d = types.SimpleNamespace(executor=types.SimpleNamespace(prefill_windows=7, prefill_lookups=700.0), skips={"backlog": 2})
    t = {"now": 0.0}
    monkeypatch.setattr(sc.time, "monotonic", lambda: t["now"])
    job = types.SimpleNamespace(urgent=True, moves=[1] * 10, programs=[1] * 5, deferred=3)
    assert sc._calm_note(d, job) is None
    t["now"] = 61.0
    line = sc._calm_note(d, types.SimpleNamespace(urgent=False, moves=[1] * 4, programs=[1, 1], deferred=0))
    assert line is not None and "jobs=2 urgent=1 (50 %)" in line and "moves=14" in line and "prefill_windows=7" in line
