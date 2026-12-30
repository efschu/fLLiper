"""A long prompt gets to the V100 group although D's cache is full (formhp_pdv100_adopt._rows_for, _free_state_slot).

1a35351800, after ~2M rows of prompts: "divert rid=... refused: no 62402 free KV rows -- rank 0 prefills it", every prompt of 59 - 62k. A server
that runs for hours has every row in cached conversations (its keeper holds ~16k free), so the bare ``alloc`` at the divert was the end of the group for
long prompts -- until the next restart. The same gap at the import: the anchor took ``free_slots[0]`` of an empty list.

On the REAL UnifiedRadixCache with its allocators (the fixture of test_pdflip_l15_tree_rewrite_1001), the pool filled with finished conversations:
the least recently used ones give up the rows -- after F2 chose the group, never a held one, never the prompt's own cached prefix, never when even all of
them would not do. A probe's leftovers go before any conversation.
Mutants: the bare alloc (the state before: red), the eviction before F2, the eviction that ends at the deficit, the anchor from an empty list."""

from __future__ import annotations

import os
import sys
from array import array

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_adopt_1221 import Pools, _fx, _req, _sched, _views, group  # noqa: E402,F401  (the fixture)

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

LEN = 80            # the fixture: 512 rows, 8 state slots -- 6 conversations fill the rows, not the states. Its bigram tree files a finished prompt without its
#                     state (exact anchors), so whatever needs a hit or a state runs on the plain one


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(AD, "_PROBES", {})
    monkeypatch.setattr(AD, "_STATS", dict(AD._STATS))


@pytest.fixture
def said(monkeypatch):
    out = []
    monkeypatch.setattr(AD, "_say", lambda x: out.append(str(x)))
    return out


def _ids(k):
    return list(range(10_000 + 100 * k, 10_000 + 100 * k + LEN))


def _put(m, fx, ids, rid, extra_key=None):
    """A finished request: its prompt is a cached conversation (the scheduler makes room for its own state slot first)."""
    if int(fx.pool.mamba_allocator.free_slots.numel()) == 0:
        fx.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
    r = m._req(fx, ids, rid)
    r.extra_key = extra_key
    m._finish(fx, r)
    if getattr(r, "req_pool_idx", None) is not None:
        fx.pool.free(r)                             # the request's own place (the fixture has 4); its state slot went into the tree


def _hit(fx, ids, extra_key=None):
    return len(_match(fx, ids, extra_key).device_indices)


def _match(fx, ids, extra_key=None):
    return fx.cache.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=array("q", ids), extra_key=extra_key,
                                                                is_bigram=bool(getattr(fx.cache, "is_eagle", False)))))


def _rows(fx, ids, extra_key=None):
    """Cached rows of a conversation read off the tree itself (a match would make it the most recently used)."""
    n, todo = 0, [c for c in fx.cache.root_node.children.values() if getattr(c.key, "extra_key", None) == extra_key and _first(c) == ids[0]]
    while todo:
        c = todo.pop()
        n += len(c.key)
        todo.extend(c.children.values())
    return n


def _first(c):
    t = c.key.token_ids[0]
    return int(t[0]) if isinstance(t, (tuple, list)) else int(t)


def _full(m, fx, leave):
    """Conversations until fewer than ``leave`` rows are free -> their prompts, the oldest first."""
    convs = []
    while int(fx.allocator.available_size()) >= leave:
        convs.append(_ids(len(convs)))
        _put(m, fx, convs[-1], f"c{len(convs)}")
        assert len(convs) < 8, "the pool does not fill"
    assert all(_rows(fx, c) >= LEN - 1 for c in convs), "a conversation left while the pool was filled"
    return convs


@pytest.mark.parametrize("bigram", [True, False])
def test_a_long_prompt_takes_the_rows_of_the_oldest_conversations(group, said, bigram):
    m, fx = _fx(bigram)
    convs = _full(m, fx, 40)
    free = int(fx.allocator.available_size())
    assert free < 60 and _rows(fx, convs[0]) and _rows(fx, convs[-1])
    s, ids = _sched(fx), list(range(500, 560))
    assert AD.maybe_divert(s, _req(ids, "long"))
    rows = AD._PARKED["long"].rows.tolist()
    assert len(rows) == 60 and len(set(rows)) == 60
    assert _rows(fx, convs[0]) == 0 and _rows(fx, convs[-1]) > 0                 # the oldest went, the newest stays
    assert int(fx.allocator.available_size()) >= free, "D's own free rows were taken along"
    assert any("made room: " in x and "least recently used prefixes evicted" in x for x in said), said
    assert AD._STATS["made_room"] == 1 and AD._STATS["rows_evicted"] >= 60
    cached = {int(x) for c in convs for x in _match(fx, c).device_indices.tolist()}
    assert not cached & set(rows), "a row is the job's and a cached conversation's"


def test_red_before_the_bare_alloc_refuses_it(group, said, monkeypatch):
    """MUTANT = the state of 1a35351800."""
    m, fx = _fx(True)
    _full(m, fx, 40)
    monkeypatch.setattr(AD, "_rows_for", lambda sched, want: (sched.token_to_kv_pool_allocator.alloc(want), ""))
    assert not AD.maybe_divert(_sched(fx), _req(range(500, 560), "long"))
    assert any("refused: no 60 free KV rows" in x for x in said) and not AD._PARKED


def test_what_a_request_holds_is_never_taken(group, said):
    m, fx = _fx(False)
    convs = _full(m, fx, 40)
    held = [_match(fx, c).last_device_node for c in convs]
    for n in held:
        fx.cache.inc_lock_ref(n)
    before = [_rows(fx, c) for c in convs]
    assert not AD.maybe_divert(_sched(fx), _req(range(500, 560), "long"))
    assert [_rows(fx, c) for c in convs] == before and AD._STATS["rows_evicted"] == 0
    assert any("refused: no 60 free KV rows" in x and "held by nobody 0" in x for x in said), said
    for n in held[1:]:                                                          # all but the oldest let go: that one stays all the same
        fx.cache.dec_lock_ref(n)
    assert AD.maybe_divert(_sched(fx), _req(range(500, 560), "long"))
    assert _rows(fx, convs[0]) == before[0]


def test_nothing_is_evicted_when_all_of_it_would_not_do(group, said):
    m, fx = _fx(False)
    convs = _full(m, fx, 40)
    held = _match(fx, convs[-1]).last_device_node
    fx.cache.inc_lock_ref(held)
    can = int(fx.allocator.available_size()) + int(fx.cache.deliverable_evictable_size())
    before = [_rows(fx, c) for c in convs]
    new, why = AD._rows_for(_sched(fx), can + 1)
    assert new is None and "held by nobody" in why and [_rows(fx, c) for c in convs] == before
    new, how = AD._rows_for(_sched(fx), can)                                      # to the last row it does
    assert new is not None and int(new.numel()) == can and "evicted" in how


def test_a_prompts_own_cached_prefix_is_not_taken_for_its_rest(group, said, monkeypatch):
    m, fx = _fx(False)
    monkeypatch.setattr(AD, "PREFIX_MIN", 16)
    convs = _full(m, fx, 40)
    long = convs[0] + list(range(500, 570))                                       # the OLDEST conversation goes on
    s, pools = _sched(fx), Pools(fx)
    monkeypatch.setattr(AD.Targets, "of_scheduler", classmethod(lambda cls, sched: pools.targets))
    monkeypatch.setattr(AD, "pack_prefix", lambda targets, slots, anchor, path: path)
    assert AD.maybe_divert(s, _req(long, "rest")), said[-3:]
    p = AD._PARKED["rest"]
    assert p.prefix > 0 and p.rows[:p.prefix].tolist() == _match(fx, convs[0]).device_indices.tolist()[:p.prefix]
    assert _rows(fx, convs[1]) == 0                                               # the next oldest paid
    assert len(set(p.rows.tolist())) == len(long)


def test_room_is_made_only_after_f2_chose_the_group(group, said, monkeypatch):
    m, fx = _fx(True)
    convs = _full(m, fx, 40)
    before = [_rows(fx, c) for c in convs]
    monkeypatch.setattr(AD, "F2_GATE", True)
    monkeypatch.setattr(AD, "_f2_to_p", lambda *a: False)                         # D is the faster place
    assert not AD.maybe_divert(_sched(fx), _req(range(500, 560), "long"))
    assert [_rows(fx, c) for c in convs] == before and AD._STATS["made_room"] == 0
    monkeypatch.setattr(AD, "_f2_to_p", lambda *a: True)
    assert AD.maybe_divert(_sched(fx), _req(range(500, 560), "long")) and AD._STATS["made_room"] == 1


def test_mutant_the_deficit_alone_takes_ds_free_rows_along(group):
    """The keeper's free rows belong to D's next rounds: the eviction asks for the whole prompt (as evict_from_tree_cache does), not for what is missing."""
    m, fx = _fx(False)
    _full(m, fx, 40)
    free = int(fx.allocator.available_size())
    want = free + LEN - 2                                                         # the deficit is within ONE conversation
    new, how = AD._rows_for(_sched(fx), want)
    assert new is not None and int(fx.allocator.available_size()) >= free, how
    m, fx = _fx(False)
    _full(m, fx, 40)
    kv = fx.allocator
    fx.cache.evict(EvictParams(num_tokens=want - free))
    assert kv.alloc(want) is not None and int(kv.available_size()) < free


# ----------------------------------------------------------------------------------------------------------------- the state slot of the adopt
def _no_state_slot(m, fx):
    k = 0
    while int(fx.pool.mamba_allocator.free_slots.numel()) > 0:
        k += 1
        _put(m, fx, _ids(200 + k)[:12], f"s{k}")
        assert k < 50, "the state pool does not fill"
    return k


def _adopt(fx, ids):
    pools, n = Pools(fx), len(ids)
    rows = fx.allocator.alloc(n)
    if rows is None:
        fx.cache.evict(EvictParams(num_tokens=n))
        rows = fx.allocator.alloc(n)
    v = _views(n - 1)
    AD.import_state(pools.targets, v, rows.to(torch.int64), n - 1, ids, False)
    return pools, v


def test_the_adopt_takes_the_oldest_cached_states_slot_when_none_is_free(group):
    m, fx = _fx(False)
    k = _no_state_slot(m, fx)
    assert k > 0
    ids = list(range(700, 741))
    pools, v = _adopt(fx, ids)
    hit = _match(fx, ids)
    assert len(hit.device_indices) == len(ids) - 1
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
    from flliper.srt.managers.scheduler_components.invariant_checker import SchedulerInvariantChecker as IC

    slot = int(hit.last_device_node.component_data[ComponentType.MAMBA].value.flatten()[0])
    assert torch.equal(pools.temporal[slot], v["gdp.0.S"])
    dup, _ids_, shared = IC._mamba_double_claimed(fx.pool.mamba_allocator, fx.cache)
    assert dup == 0 and shared == 0


def test_mutant_the_first_of_an_empty_list_throws_the_job_away(group, monkeypatch):
    m, fx = _fx(False)
    _no_state_slot(m, fx)
    monkeypatch.setattr(AD, "_free_state_slot", lambda t: int(t.mamba_allocator.free_slots[0]))   # the state of 1a35351800
    with pytest.raises(IndexError):
        _adopt(fx, list(range(700, 741)))


def test_an_anchor_never_takes_a_running_requests_slot_while_another_is_free(group, monkeypatch):
    """formhp_statecache: ids 1 .. hot_limit are the card's few slots for running requests, first in the free list; an anchor belongs behind them."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

    def slot():
        m, fx = _fx(False)
        fx.pool.mamba_allocator.set_hot_limit(3)
        ids = list(range(700, 741))
        _adopt(fx, ids)
        return int(_match(fx, ids).last_device_node.component_data[ComponentType.MAMBA].value.flatten()[0])

    assert slot() > 3
    monkeypatch.setattr(AD, "_free_state_slot", lambda t: int(t.mamba_allocator.free_slots[0]))   # MUTANT: the state of 1a35351800
    assert slot() <= 3


def test_no_slot_at_all_is_said_by_name(group, monkeypatch):
    m, fx = _fx(False)
    _no_state_slot(m, fx)
    monkeypatch.setattr(fx.cache, "evict", lambda params: None)                   # every state held by a running request
    with pytest.raises(RuntimeError, match="no state slot for the adopted prefix"):
        AD._free_state_slot(Pools(fx).targets)


# --------------------------------------------------------------------------------------------------------------- a probe's leftovers go first
def test_a_probes_leftovers_go_before_the_oldest_conversation(group, said):
    m, fx = _fx(True)
    convs = _full(m, fx, 40 + LEN)                                                # one conversation less: the probe fits
    salt, probe = AD.PROBE_SALT + "D-1", _ids(90)
    _put(m, fx, probe, "probe", salt)                                             # the most recent of all
    r = _req(probe, "probe2")
    r.extra_key = salt
    assert AD.forced_side(r) == "D"
    t = AD._PROBES[salt]
    s = _sched(fx)
    assert AD.probes_go_first(s, t + AD.PROBE_IDLE_S - 1) == 0 and salt in AD._PROBES   # its chain may still go on
    assert AD.probes_go_first(s, t + AD.PROBE_IDLE_S) >= 1 and not AD._PROBES
    assert _rows(fx, probe, salt) > 0, "nothing is freed by the mark itself"
    got = int(fx.cache.evict(EvictParams(num_tokens=5)).num_tokens_evicted)
    assert got > 0 and _rows(fx, probe, salt) == 0 and all(_rows(fx, c) for c in convs)
    # MUTANT: without the mark the oldest conversation pays and the probe stays
    m, fx = _fx(True)
    convs = _full(m, fx, 40 + LEN)                                                # one conversation less: the probe fits
    _put(m, fx, probe, "probe", salt)
    fx.cache.evict(EvictParams(num_tokens=5))
    assert _rows(fx, probe, salt) > 0 and _rows(fx, convs[0]) == 0


# ------------------------------------------------------------- without a V100 group (off since 22.12.), and out at once on request
def _probed(fx, m, k, salt, rid):
    _put(m, fx, _ids(k), rid, salt)
    r = _req(_ids(k), rid + "x"); r.extra_key = salt
    return r


@pytest.fixture
def tick(monkeypatch):
    monkeypatch.setattr(AD, "_TICK", {"next": 0.0, "drop": None})
    monkeypatch.delenv(AD.DROP_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_PDV100_GROUP", raising=False)

    def run(s):
        AD._TICK["next"] = 0.0
        AD.probes_tick(s)
    return run


def test_the_probes_are_known_and_marked_without_a_group(said, tick):
    m, fx = _fx(True)
    s, salt = _sched(fx), AD.PROBE_SALT + "D-5"
    r = _probed(fx, m, 91, salt, "p")
    AD.note_probe(_req(_ids(1), "user"))
    assert not AD.on() and not AD._PROBES
    AD.note_probe(r)
    assert list(AD._PROBES) == [salt]
    tick(s)
    assert salt in AD._PROBES                                                     # its chain may still go on
    AD._PROBES[salt] -= AD.PROBE_IDLE_S
    tick(s)
    assert not AD._PROBES and {c.last_access_time for c in fx.cache.root_node.children.values()} == {0}
    assert _rows(fx, _ids(91), salt) > 0                                          # a mark frees nothing


@pytest.mark.parametrize("bigram", [True, False])
def test_the_drop_takes_every_probe_and_nobody_else(said, tick, monkeypatch, bigram):
    m, fx = _fx(bigram)
    convs = [_ids(k) for k in range(3)]
    _put(m, fx, convs[0], "c0")
    _probed(fx, m, 90, AD.PROBE_SALT + "D-1", "p1")
    _put(m, fx, convs[1], "c1")
    _put(m, fx, _ids(90), "tenant", "tenant-a")                                   # the probe's tokens under another key
    _probed(fx, m, 91, AD.PROBE_SALT + "D-2", "p2")
    _put(m, fx, convs[2], "c2")
    s, before = _sched(fx), int(fx.allocator.available_size())
    at = {id(c): c.last_access_time for c in fx.cache.root_node.children.values()}
    monkeypatch.setenv(AD.DROP_ENV, "1655")
    tick(s)
    assert _rows(fx, _ids(90), AD.PROBE_SALT + "D-1") == 0 == _rows(fx, _ids(91), AD.PROBE_SALT + "D-2")
    assert all(_rows(fx, c) >= LEN - 1 for c in convs) and _rows(fx, _ids(90), "tenant-a") >= LEN - 1
    assert int(fx.allocator.available_size()) - before >= 2 * (LEN - 1)
    assert all(at[id(c)] == c.last_access_time for c in fx.cache.root_node.children.values()), "somebody else's age was touched"
    assert any("of 2 probe(s) dropped on request" in x for x in said), said
    n = len(said)
    tick(s)                                                                       # the same word again asks for nothing
    assert len(said) == n


def test_a_running_probe_keeps_its_own(said, tick, monkeypatch):
    m, fx = _fx(True)
    s, a, b = _sched(fx), AD.PROBE_SALT + "D-1", AD.PROBE_SALT + "D-2"
    _probed(fx, m, 90, a, "p1")
    r = _probed(fx, m, 91, b, "p2")
    s.waiting_queue = [r]
    monkeypatch.setenv(AD.DROP_ENV, "x")
    tick(s)
    assert _rows(fx, _ids(90), a) == 0 and _rows(fx, _ids(91), b) > 0


def test_an_eviction_that_takes_something_else_is_stopped_at_once(said, tick, monkeypatch):
    """The loop asks for one leaf at a time and looks whether it was a probe's: whatever is wrong with the eviction costs one leaf at most."""
    m, fx = _fx(True)
    s, salt, calls = _sched(fx), AD.PROBE_SALT + "D-1", []
    _probed(fx, m, 90, salt, "p1")

    def other(params):
        calls.append(params.num_tokens)
        return type("R", (), {"num_tokens_evicted": 64})()
    monkeypatch.setattr(fx.cache, "evict", other)
    monkeypatch.setenv(AD.DROP_ENV, "x")
    tick(s)
    assert calls == [1] and any("did not take a probe's leaf" in x for x in said), (calls, said)


def test_mutant_all_rows_in_one_call_take_a_conversation(said, tick):
    """One call for all the rows (a probe's node without rows on the card counts too) would go on into the conversations."""
    m, fx = _fx(True)
    convs = _full(m, fx, 40 + LEN)
    salt = AD.PROBE_SALT + "D-1"
    _probed(fx, m, 90, salt, "p1")
    for c in fx.cache.root_node.children.values():
        if getattr(c.key, "extra_key", None) == salt:
            c.last_access_time = 0
    fx.cache.evict(EvictParams(num_tokens=LEN + 20))                              # more than it holds
    assert _rows(fx, _ids(90), salt) == 0 and _rows(fx, convs[0]) == 0


def test_only_the_probes_own_namespace_is_marked(group):
    m, fx = _fx(True)
    ids, salt = _ids(3), AD.PROBE_SALT + "P-7"
    _put(m, fx, ids, "user")                                                      # the user's prompt, the same tokens
    _put(m, fx, ids, "tenant", "tenant-a")
    _put(m, fx, ids, "probe", salt)
    AD._PROBES[salt] = 0.0
    assert AD.probes_go_first(_sched(fx), 1e9) >= 1
    at = {getattr(c.key, "extra_key", None): c.last_access_time for c in fx.cache.root_node.children.values()}
    assert at[salt] == 0 and at[None] > 0 and at["tenant-a"] > 0
