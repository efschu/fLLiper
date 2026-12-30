# SPDX-License-Identifier: Apache-2.0
"""formhp-kv-stage-lean-1111 (hard): the lean stage machine at run
time -- under FORMHP-KVSTREAM the ladder grows by event and shrinks only when nothing lives above, but ONLY the QSA index keys move
(768 B/token, 48 MiB per 65536 stage); no KV-DOWN pass / steer, no KV-BACK move, no compaction, no max_live_page device read on the
scheduler thread (the existing AsyncFloor supplies the high-water mark). CPU only.

Pinned:
  * A request of 300k tokens lets the pool grow in stages: the pool lands on the smallest holding stage (not the top,
    not byte-exact), the allocator cap follows EVERY stage; the ladder walk grows step by step;
  * PFLICHT "endet sie, schrumpft er ohne KV-BACK": the end event shrinks back to the start stage once the pages are free -- no
    KvDown._pass / _move_locked / _steer / demote_above, no KV-BACK line, compactor None;
  * shrink only when nothing lives above: a live page above the wanted stage holds the shrink PENDING (lean_held), it goes once the
    page drains; the GDN anchors follow the stage when the pool is born elastic (lift on grow, lower on shrink);
  * the ON line once, the KV-BACK boot line names LEAN; LEAN=0 = the fixed top of 23e70c1cf9 (one grow, no shrink);
  * sync guard: 0 device calls in the steady state, the kv-floor side job STAYS registered under lean;
  * mutants: a compactor under lean would compact (the guard nulls it); kv_down.install under lean is neutralized before the step;
    a floor ignored shrinks below a live page; a cap that does not follow leaves the caps list empty.

The world: test_formhp_kv_elastic_1026's fake card, scaled to the streamed cell -- the KV fake prices 768 B per token (the QSA index
keys alone, the K/V stands in host RAM), one freed arena row per layer pays half a stage (2 layers x 24 MiB = 48 MiB per 65536 step).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_down as kd  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kv_floor_async as kfa  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_roundgap as rg  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.srt.pdflip.d_mem_sched import MemSched  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_lean_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
RS = _sibling("test_formhp_round_side_1105")
guard = RS.guard  # the sync guard fixture of the round side (counts device calls on the main thread while armed)

CELL = 768                                   # the streamed index-key cell: 12 attention layers x 64 B per token
STAGES = (65536, 131072, 196608, 262144, 327680, 393216)
ROW_BYTES = CELL * 65536 // 2                # one freed row per layer pays half a stage (L=2 -> 48 MiB per step)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (kss.LEAN_ENV, kss.ENV, rs.ENV, kfa.ENV, rg.ENV):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    for m in (kss, rs, kfa, rg, fe):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ks, "_PLAN", object())  # FORMHP-KVSTREAM live: the K/V in pinned host RAM
    yield
    for m in (kss, rs, kfa, rg, fe):
        m.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


class _Kv768:
    """The stage-born tensor under KVSTREAM is ONLY qsa_compressed_flat: 768 B per token (the K/V itself stands in host RAM)."""

    def __init__(self):
        self.mapped_at = []

    def need(self, tokens, boot):
        return (int(tokens) - int(boot)) * CELL

    def mapped(self, tokens):
        return int(tokens) * CELL

    def map(self, tokens):
        self.mapped_at.append(int(tokens))
        return 0


class _Alloc:
    """Host-resident free lists (the CPU desk): the AsyncFloor reads them exactly, no device behind it."""

    def __init__(self, n):
        self.num_pages = n
        self.all = set(range(1, n + 1))
        self.live = set()
        self.release_pages = torch.zeros(0, dtype=torch.int64)
        self._sync_free()

    def _sync_free(self):
        self.free_pages = torch.tensor(sorted(self.all - self.live), dtype=torch.int64)

    def take(self, ids):
        self.live.update(ids)
        self._sync_free()

    def give(self, ids):
        self.live.difference_update(ids)
        self._sync_free()


class _Gdn:
    """The elastic-born GDN pool's half (formhp_gdn_state.GdnSlots stand-in): the anchors follow the stage, byte-free here."""

    def __init__(self, boot):
        self.tokens = int(boot)
        self.lifted = []
        self.lowered = []
        self.last_compact = (0, 0)

    def bind(self, sched):
        pass

    def need(self, tokens, boot=None):
        return 0

    def slots(self, tokens):
        return 2 + int(tokens) // 65536

    def mapped(self, tokens):
        return self.slots(tokens) * 4096

    def map(self, tokens):
        return 0

    def lift(self, tokens):
        self.tokens = int(tokens)
        self.lifted.append(int(tokens))

    def lower(self, tokens):
        self.tokens = int(tokens)
        self.lowered.append(int(tokens))
        return None


def _world(monkeypatch, gdn=None):
    w = KV._world()
    w.ex.kv = _Kv768()
    w.ex.arena.freed = lambda k: (6 - k) * ROW_BYTES * w.L
    w.ex.boot_tokens = STAGES[0]
    w.ex.tokens = STAGES[0]
    w.ex._k_cache.clear()
    if gdn is not None:
        w.ex.gdn = gdn
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(int(tokens)) or int(tokens))
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 0.0)
    alloc = _Alloc(STAGES[-1])
    s = KV._sched(seats=6)
    s.token_to_kv_pool_allocator = alloc
    return w, t, caps, alloc, s


class _Count:
    def __init__(self):
        self.n = {}

    def hit(self, what):
        self.n[what] = self.n.get(what, 0) + 1


def _instrument(monkeypatch, c):
    """Count every compaction entry (the calls that must not happen under the lean stage); the real functions still run."""
    def wrap(owner, attr, label):
        real = getattr(owner, attr)

        def f(*a, **k):
            c.hit(label)
            return real(*a, **k)
        monkeypatch.setattr(owner, attr, f)

    wrap(kd.KvDown, "_pass", "KvDown._pass")
    wrap(kd.KvDown, "_move_locked", "KvBack._move_locked")
    wrap(kd.KvDown, "_steer", "KvDown._steer")
    wrap(kd, "demote_above", "kv_down.demote_above")
    wrap(ke, "_kv_back_shrink_line", "kv_back_shrink_line")


def _req(rid, n):
    return types.SimpleNamespace(rid=rid, origin_input_ids=[0] * n, output_ids=[])


def _bad_lines(caplog):
    return [r.getMessage() for r in caplog.records
            if r.getMessage().startswith(("FORMHP-KV-DOWN pass", "FORMHP-KV-DOWN steer", "FORMHP-KV-BACK move"))]


# ------------------------------------------------------------------------------------------------------------------------------ the Pflicht
def test_300k_request_grows_in_stages_and_shrinks_without_kv_back(monkeypatch, caplog):
    c = _Count()
    gdn = _Gdn(STAGES[0])
    w, t, caps, alloc, s = _world(monkeypatch, gdn=gdn)
    _instrument(monkeypatch, c)
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)                                   # idle boot: the start stage stands
        assert w.ex.tokens == STAGES[0] and caps == []
        s.waiting_queue = [_req("big", 300000)]
        ke.scheduler_tick(s)                                   # the 300k request arrives: grow to the smallest holding stage
        assert w.ex.tokens == 327680 and w.ex.tokens != STAGES[-1]
        assert caps == [327680] and w.ex.kv.mapped_at == [327680]
        assert w.ex.k == 2                                     # 4 rows per layer pay the 192 MiB of index keys (4 x 48 MiB)
        assert gdn.lifted == [327680] and gdn.tokens == 327680  # the elastic-born anchors follow the stage
        assert s._formhp_mem_sched.compactor is None
        s.running_batch.reqs, s.waiting_queue = [_req("big", 300000)], []
        alloc.take([1, 300000])                                # the request holds pages (the head and its highest page)
        ke.scheduler_tick(s)
        assert w.ex.tokens == 327680                           # running: holds
        s.running_batch.reqs = []                              # the request ends, its pages stay cached a moment
        ke.scheduler_tick(s)
        assert w.ex.tokens == 327680 and s._formhp_mem_sched.pending is not None   # the live floor holds the shrink
        assert kss.stats()["lean_held"] >= 1
        alloc.give([1, 300000])                                # nothing lives above any more
        ke.scheduler_tick(s)
        assert w.ex.tokens == STAGES[0]                        # the end event's shrink went through
        assert caps == [327680, STAGES[0]]                     # the cap followed EVERY stage, down too
        assert w.ex.kv.mapped_at == [327680, STAGES[0]] and w.ex.k == 6
        assert gdn.lowered == [STAGES[0]] and gdn.tokens == STAGES[0]
        assert kss.stats()["lean_grow"] == 1 and kss.stats()["lean_shrink"] == 1
    assert not any(c.n.values()), c.n                          # no KvDown pass / steer / move, no demote_above, no KV-BACK line
    assert _bad_lines(caplog) == []
    assert s._formhp_mem_sched.compactor is None
    msgs = [r.getMessage() for r in caplog.records]
    assert sum(1 for m in msgs if m.startswith(kss.LEAN_MARK + " ON")) == 1
    assert sum(1 for m in msgs if m.startswith(kss.OFF_MARK + ":")) == 1
    assert any("FORMHP-KV-BACK OFF (FORMHP-KV-STAGE-LEAN" in m for m in msgs)


def test_the_pool_walks_the_ladder_step_by_step(monkeypatch):
    w, t, caps, alloc, s = _world(monkeypatch)
    ke.scheduler_tick(s)
    for n, stage in ((70000, 131072), (70000, 196608), (120000, 262144), (40000, 327680)):
        s.running_batch.reqs.append(_req(f"r{n}_{len(s.running_batch.reqs)}", n))
        ke.scheduler_tick(s)
        assert w.ex.tokens == stage, (n, stage, w.ex.tokens)
    assert caps == [131072, 196608, 262144, 327680]
    assert w.ex.kv.mapped_at == caps                            # every step mapped only its index keys
    assert STAGES[-1] not in caps                               # never the top: the pool only holds what the use needs


# ------------------------------------------------------------------------------------------------------------------------------ the floor
def test_shrink_waits_while_a_page_lives_above(monkeypatch):
    w, t, caps, alloc, s = _world(monkeypatch)
    s.waiting_queue = [_req("a", 70000)]
    ke.scheduler_tick(s)
    assert w.ex.tokens == 131072
    s.running_batch.reqs, s.waiting_queue = [_req("a", 70000)], []
    alloc.take([100000])                                       # one cached page above every lower stage
    ke.scheduler_tick(s)
    s.running_batch.reqs = []                                  # end event: the machine wants the start stage back
    ke.scheduler_tick(s)
    ms = s._formhp_mem_sched
    assert w.ex.tokens == 131072 and ms.pending is not None and ms.compactor is None
    assert caps == [131072]                                    # the cap was NOT lowered below the live page
    for _ in range(5):
        ke.scheduler_tick(s)
        assert w.ex.tokens == 131072                           # still pending: nothing compacted, nothing moved
    alloc.give([100000])
    ke.scheduler_tick(s)
    assert w.ex.tokens == STAGES[0] and caps == [131072, STAGES[0]]


def test_mutant_floor_ignored_shrinks_below_a_live_page(monkeypatch):
    """Mutant: the floor reads 0 although a page lives above -- the shrink goes below the live page (forbidden).
    The floor test above goes red on exactly this state."""
    monkeypatch.setattr(kfa, "floor_callable", lambda ex, alloc, page: (lambda: 0))
    w, t, caps, alloc, s = _world(monkeypatch)
    s.waiting_queue = [_req("a", 70000)]
    ke.scheduler_tick(s)
    s.running_batch.reqs, s.waiting_queue = [_req("a", 70000)], []
    ke.scheduler_tick(s)
    s.running_batch.reqs = []
    alloc.take([100000])
    ke.scheduler_tick(s)                                       # end event with the mutant floor
    assert w.ex.tokens == STAGES[0] and max(alloc.live) > w.ex.tokens   # the forbidden state the pin catches


# ------------------------------------------------------------------------------------------------------------------------------ mutants
def test_mutant_compactor_under_lean_would_compact(monkeypatch):
    """Mutant part 1: MemSched with a compactor and a blocking floor DOES call it (the compaction the lean stage removes)."""
    calls = []
    ms = MemSched(stage_tokens=STAGES, air_tokens=6)
    ms.stage = 1
    ms.compactor = lambda want, end, floor: calls.append((want, end, floor)) or None
    ms.step(0, 0, ended=True, floor_tokens=lambda: 100000)
    assert calls == [(0, True, 100000)]
    """Mutant part 2: the same compactor installed on the tick's machine is nulled BEFORE the step under lean -- never called."""
    w, t, caps, alloc, s = _world(monkeypatch)
    s.waiting_queue = [_req("a", 70000)]
    ke.scheduler_tick(s)
    s.running_batch.reqs, s.waiting_queue = [_req("a", 70000)], []
    ke.scheduler_tick(s)
    s.running_batch.reqs = []
    alloc.take([100000])
    ms = s._formhp_mem_sched
    ms.compactor = lambda want, end, floor: calls.append(("tick", want, floor)) or None
    ke.scheduler_tick(s)                                       # the end event's shrink: the guard nulls the compactor first
    assert ms.compactor is None and len(calls) == 1 and w.ex.tokens == 131072


def test_mutant_kv_down_install_under_lean_is_neutralized(monkeypatch):
    """Mutant: kv_down.install ran under lean (its own _kss.active() guard is False there) -- the pre-step guard still removes the
    compactor, no KvDown pass runs. Without the guard the install would arm the KV-DOWN / KV-BACK machinery the rule forbids."""
    c = _Count()
    w, t, caps, alloc, s = _world(monkeypatch)
    _instrument(monkeypatch, c)
    s.waiting_queue = [_req("a", 70000)]
    ke.scheduler_tick(s)
    s.running_batch.reqs, s.waiting_queue = [_req("a", 70000)], []
    ke.scheduler_tick(s)
    s.running_batch.reqs = []
    alloc.take([100000])
    ms = s._formhp_mem_sched
    got = kd.install(s, w.ex, ms)                              # the late install (the plan came up after the machine)
    assert got is not None and ms.compactor is got             # under lean install does not refuse by itself
    ke.scheduler_tick(s)
    assert ms.compactor is None and not any(c.n.values()), c.n
    assert w.ex.tokens == 131072                               # the shrink stays pending, nothing compacted


def test_mutant_cap_not_following_is_red(monkeypatch):
    """Mutant: _engage_kv_cap does nothing -- the caps list stays empty although the stage moves (the Pflicht pins the list)."""
    w, t, caps, alloc, s = _world(monkeypatch)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    s.waiting_queue = [_req("big", 300000)]
    ke.scheduler_tick(s)
    s.running_batch.reqs, s.waiting_queue = [_req("big", 300000)], []
    ke.scheduler_tick(s)
    s.running_batch.reqs = []
    ke.scheduler_tick(s)                                       # the end event: the shrink goes (floor 0, nothing live)
    assert w.ex.tokens == STAGES[0] and caps == []             # the forbidden state: the stage moved, the cap did not


# ------------------------------------------------------------------------------------------------------------------------------ the fallback
def test_lean_off_is_the_fixed_top(monkeypatch, caplog):
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    kss.reset_for_tests()
    c = _Count()
    w, t, caps, alloc, s = _world(monkeypatch)
    _instrument(monkeypatch, c)
    with caplog.at_level(logging.INFO):
        s.waiting_queue = [_req("big", 300000)]
        ke.scheduler_tick(s)
        assert w.ex.tokens == STAGES[-1] and caps == [STAGES[-1]]      # one grow to the top (23e70c1cf9)
        s.running_batch.reqs, s.waiting_queue = [], []
        for _ in range(40):
            t["now"] += 31.0
            ke.scheduler_tick(s)
        assert w.ex.tokens == STAGES[-1]                               # no shrink: the fixed top stands
    assert not any(c.n.values()), c.n
    assert kss.stats()["grow"] == 1 and kss.stats()["lean_grow"] == 0


# ------------------------------------------------------------------------------------------------------------------------------ sync guard
def test_lean_steady_state_has_no_device_call(monkeypatch, guard):
    """Device-like free lists + the round side: the pending shrink's floor comes from the kv-floor side job (D2H on the side thread),
    the scheduler thread never syncs -- and unlike the fixed form the job STAYS registered under lean."""
    monkeypatch.setattr(kfa.AsyncFloor, "_record", lambda self: RS._Ev())
    monkeypatch.setattr(kfa.AsyncFloor, "_copy",
                        lambda self, srcs, ev: [None if t is None else t.as_subclass(torch.Tensor).clone() for t in srcs])
    w = KV._world()
    w.ex.kv = _Kv768()
    w.ex.arena.freed = lambda k: (6 - k) * ROW_BYTES * w.L
    w.ex.boot_tokens = STAGES[0]
    w.ex.tokens = STAGES[0]
    w.ex._k_cache.clear()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: STAGES)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 0.0)
    alloc = types.SimpleNamespace(num_pages=STAGES[-1], free_pages=RS._dev(range(100001, STAGES[-1] + 1)),
                                  release_pages=RS._dev([]))
    s = KV._sched(running_tokens=(70000,))
    s.token_to_kv_pool_allocator = alloc
    ke.scheduler_tick(s)                                       # the grow (its fences are the executor's, outside the steady state)
    assert w.ex.tokens == 131072
    s.running_batch.reqs = []                                  # end event with a live page above: the shrink stays pending
    for i in range(60):
        RS._ARMED[0] = True
        try:
            rs.round_boundary(s)
            ke.scheduler_tick(s)
        finally:
            RS._ARMED[0] = False
        if i % 20 == 19:
            t["now"] += 31.0
    assert guard["n"] == 0, guard["what"]
    assert "kv-floor" in rs.stats()                            # the lean stage keeps the floor job (the fixed form unregisters it)
    assert w.ex.tokens == 131072                               # the live page held the shrink the whole time


# ------------------------------------------------------------------------------------------------------------------------------ the 2M pool
TOP_2M = 2097152


def test_ladder_top_follows_max_total_tokens_2m(monkeypatch):
    """The ladder's top is the boot's --max-total-tokens (formhp-kvtop-1101): 2M flows through, no hardcode."""
    from flliper.srt import runtime_context as rc

    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(max_total_tokens=TOP_2M))
    assert ke.ladder_top() == TOP_2M
    toks = ke.stage_tokens()
    assert toks[-1] == TOP_2M and 1048576 in toks and TOP_2M in toks
    assert all(b > a for a, b in zip(toks, toks[1:]))          # strictly rising, the top included


class _KvStage:
    """A coarse cell (1 B per 65536-token step) so the fake arena pays the whole 2M ladder -- this pins the stage progression,
    not the byte arithmetic (the 768 B index-key cell is pinned by the 300k test above)."""

    def __init__(self):
        self.mapped_at = []

    def need(self, tokens, boot):
        return (int(tokens) - int(boot)) // 65536

    def mapped(self, tokens):
        return int(tokens) // 65536

    def map(self, tokens):
        self.mapped_at.append(int(tokens))
        return 0


def _world_2m(monkeypatch):
    stages = (65536,) + tuple(t for t in ke.stage_tokens(top=TOP_2M) if t > 65536)
    w = KV._world()
    w.ex.kv = _KvStage()
    w.ex.boot_tokens = 65536
    w.ex.tokens = 65536
    w.ex._k_cache.clear()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(int(tokens)) or int(tokens))
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: stages)
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 0.0)
    alloc = _Alloc(131072)                                     # enough pages for a live page above the start stage
    s = KV._sched(seats=6)
    s.token_to_kv_pool_allocator = alloc
    return w, t, caps, alloc, s, stages


def test_2m_grows_beyond_1m_and_shrinks(monkeypatch, caplog):
    """PFLICHT 2M: a 1.5M request climbs past 1M, a 2M request reaches the top, both end -> the pool shrinks back to the start
    stage without KV-BACK; the cap follows every stage up and down."""
    c = _Count()
    w, t, caps, alloc, s, stages = _world_2m(monkeypatch)
    _instrument(monkeypatch, c)
    assert stages[-1] == TOP_2M
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)
        assert w.ex.tokens == 65536 and caps == []
        s.waiting_queue = [_req("huge", 1500000)]
        ke.scheduler_tick(s)
        first = w.ex.tokens
        assert first > 1048576 and first in stages and first >= 1500000   # past 1M, on the ladder
        assert caps == [first]
        s.running_batch.reqs, s.waiting_queue = [_req("huge", 1500000)], []
        alloc.take([1, 100000])
        ke.scheduler_tick(s)
        s.waiting_queue = [_req("top", TOP_2M)]
        ke.scheduler_tick(s)
        assert w.ex.tokens == TOP_2M and caps == [first, TOP_2M]          # the 2M top reached
        s.running_batch.reqs, s.waiting_queue = [], []
        ke.scheduler_tick(s)
        # the live page 100000 lets the shrink fall to the stage that covers it (131072); the rest to the start stays pending
        assert w.ex.tokens == 131072 and s._formhp_mem_sched.pending is not None
        alloc.give([1, 100000])
        ke.scheduler_tick(s)
        assert w.ex.tokens == 65536 and caps == [first, TOP_2M, 131072, 65536]   # back to the start, cap followed every stage down
    assert not any(c.n.values()), c.n                          # no KV-DOWN / KV-BACK / compaction
    assert _bad_lines(caplog) == []
    assert w.ex.kv.mapped_at == [first, TOP_2M, 131072, 65536]
    assert kss.stats()["lean_grow"] == 2 and kss.stats()["lean_shrink"] == 2
