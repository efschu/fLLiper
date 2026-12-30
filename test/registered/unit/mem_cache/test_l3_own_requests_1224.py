# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-OWN (qwen-1224): the pages of our own measuring requests stay off the disk store, a real conversation's are all there -- also where it goes on from pages a measurement made, where a measurement begins before
the writer is through with it, and where a copy comes minutes behind its turn.

Real are the arenas (the C library), the store with its index and its evictor, the write-behind's pass, the probe of a restarted server; for the way back from the card the tree's nodes and its spill."""
from __future__ import annotations

import importlib.util
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.mem_cache import l3_final_drain as FD
from flliper.srt.mem_cache import l3_own_requests as own
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
L3_ASYNC_REAL = True                                                                     # (the scheduler's forms of l3_secured, not the bench's writing ones)


def _load(name):
    spec = importlib.util.spec_from_file_location("_t_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("test_l3_reuse_after_restart_0928")
PROBE, REAL = "probe-agent-A5-087f06c9", "chatcmpl-7f3a"


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    monkeypatch.delenv(own.ENV, raising=False), monkeypatch.delenv(own.RIDS_ENV, raising=False)
    own.reset_for_tests()
    t = types.SimpleNamespace(now=1000.0)
    monkeypatch.setattr(own, "clock", lambda: t.now)
    yield t
    own.reset_for_tests()


@pytest.fixture()
def be(tmp_path, monkeypatch):
    return B._boot(tmp_path, monkeypatch, "boot1")


def _turn(be, rid, hashes, whole=True, salt=None):
    """One request: into the queue, its pages into the host RAM, its end."""
    own.begin(rid, salt)
    B._prefill(be, hashes)
    if whole:
        own.turn_end(rid, _nodes(hashes), None, salt)
        own.end(rid, salt)


def _pass(be):
    """The writer's pass to its end: a slow machine uses its time slice up behind the first arena, and the writer's thread goes on where it stopped."""
    tot = be.l3_write_behind_pass()
    while tot["sliced"]:
        more = be.l3_write_behind_pass(cont=True)
        for k in ("written", "own_off"):
            more[k] = more.get(k, 0) + tot.get(k, 0)
        tot = more
    return tot


def _nodes(hashes):
    return [types.SimpleNamespace(hash_value=hashes[i: i + 4], l3_present=False, component_data=[types.SimpleNamespace(value=1, host_value=1)]) for i in range(0, len(hashes), 4)]


def _files(be):
    return sorted(f for _d, _s, fs in os.walk(be.file_path) for f in fs if f.endswith(".bin") and not f.startswith("l3idx"))


def _slots(be, hashes, size=None):
    size = size or B.KV_TOTAL
    kind = "" if size == B.KV_TOTAL else f".{B.PoolName.QSA_INDEXER}"
    return np.asarray([s for s, _ in be._arenas[size].find_slots([be._get_suffixed_key(h + kind) for h in hashes])], dtype=np.int64)


def _may_leave(be, hashes):
    return [l3s.secured(be._arenas[size], _slots(be, hashes, size), be).tolist() for size in (B.KV_TOTAL, B.Q_TOTAL)]


def _readable_after_restart(tmp_path, monkeypatch, hashes):
    return B._probe_after_restart(tmp_path, monkeypatch, hashes)[1].kv_hit_pages


A, C = B._hashes("aa"), B._hashes("cc")


def test_our_own_request_leaves_nothing_on_the_disk_and_its_pages_may_go(be, tmp_path, monkeypatch, _clock):
    _turn(be, PROBE, A)
    assert not any(sum(_may_leave(be, A), [])), "before the writer has looked nobody may give a page up"
    tot = _pass(be)
    assert (tot["written"], tot["own_off"], _files(be)) == (0, 2 * B.PAGES, [])
    assert all(sum(_may_leave(be, A), [])) and all(l3s.unsecured_keys_lo(a, be).shape[0] == 0 for a in be._arenas.values()), "a full host RAM must be able to let them go"
    assert own.STATS["bytes"] == B.PAGES * (B.KV_TOTAL + B.Q_TOTAL)
    assert _pass(be)["written"] == 0 and _readable_after_restart(tmp_path, monkeypatch, A) == 0


@pytest.mark.parametrize("salt", ["pdv100-tkurz-5f01", "probe-sammler-77ab"])
def test_a_measurement_that_only_its_salt_names_leaves_nothing_on_the_disk(be, tmp_path, monkeypatch, salt):
    _turn(be, "2b05e2e5f0", A, salt=salt)                                                 # (a tool that lets the server name its requests)
    assert (_pass(be)["written"], _files(be), own._live) == (0, [], {})
    _turn(be, "9c1d", C, salt="a user's own")
    _pass(be)
    assert len(_files(be)) == 2 * B.PAGES and _readable_after_restart(tmp_path, monkeypatch, C) == B.PAGES


def test_a_measurement_beside_a_real_request_stays_off_the_disk_and_changes_nothing_for_it(be, tmp_path, monkeypatch, _clock):
    """Until now a real request within reach had everything written that came meanwhile."""
    own.begin(REAL)
    B._prefill(be, A[:4])
    _turn(be, PROBE, C)
    _pass(be)
    assert len(_files(be)) == 2 * 4 and all(sum(_may_leave(be, C), []))
    B._prefill(be, A[4:])
    own.turn_end(REAL, _nodes(A), None), own.end(REAL)
    _pass(be)
    assert len(_files(be)) == 2 * B.PAGES and _readable_after_restart(tmp_path, monkeypatch, A) == B.PAGES
    _clock.now += 5
    own.begin(REAL), own.turn_end(REAL, _nodes(C), None), own.end(REAL)                   # a real one goes on from the measured pages, which still lie in the host RAM: now they are wanted
    _pass(be)
    assert _readable_after_restart(tmp_path, monkeypatch, C) == B.PAGES


def test_a_real_request_is_written_as_before(be, tmp_path, monkeypatch):
    _turn(be, PROBE, C)
    _turn(be, REAL, A)
    _pass(be)
    assert _readable_after_restart(tmp_path, monkeypatch, A) == B.PAGES


def test_before_the_first_request_of_our_own_the_writer_is_the_old_one(be):
    B._prefill(be, A)                                                                    # (nobody told anything: a tool, another form)
    assert _pass(be)["written"] == 2 * B.PAGES and all(getattr(a, own._OFF, None) is None for a in be._arenas.values())


def test_a_measurement_that_begins_takes_nothing_off_the_list(be, tmp_path, monkeypatch, _clock):
    """The writer's budget leaves most of a real turn for later; then the measuring begins."""
    _turn(be, PROBE, C[:1])
    _pass(be)
    _clock.now += 1000
    _turn(be, REAL, A, whole=False), own.end(REAL)                                        # (aborted: its end hands no names over)
    first = be.l3_write_behind_pass(budget_bytes=2 * B.Q_TOTAL)
    assert 0 < first["written"] < 2 * B.PAGES
    _clock.now += 1000
    _turn(be, PROBE, C[1:])
    for _ in range(12):
        be.l3_write_behind_pass(budget_bytes=2 * B.Q_TOTAL)
    assert len(_files(be)) == 2 * B.PAGES and _readable_after_restart(tmp_path, monkeypatch, A) == B.PAGES


def test_a_real_conversation_going_on_from_measured_pages_has_no_gap(be, tmp_path, monkeypatch, _clock):
    _turn(be, PROBE, A[:5])
    _pass(be)
    _clock.now += 1000
    own.begin(REAL)
    B._prefill(be, A[5:])
    _pass(be)
    assert len(_files(be)) == 2 * 3, "its own pages go at once"
    own.turn_end(REAL, _nodes(A), None), own.end(REAL)
    be.l3_write_behind_pass(budget_bytes=B.Q_TOTAL)
    assert own.STATS["back"] == 2 * 5 and 0 < len(_files(be)) < 2 * B.PAGES
    assert not all(_may_leave(be, A[:5])[0]), "a page that waits for its copy now may not go without it any more"
    for _ in range(12):
        _pass(be)
    assert _readable_after_restart(tmp_path, monkeypatch, A) == B.PAGES


def test_a_copy_that_comes_minutes_behind_the_turn(be, tmp_path, monkeypatch, _clock):
    """The turn's end found no room; the idle sweep copies it, when only measurements are about."""
    _turn(be, PROBE, C[:1])
    _pass(be)
    own.begin(REAL), own.turn_end(REAL, _nodes(A), None), own.end(REAL)
    _pass(be)
    _clock.now += 600
    own.begin(PROBE)
    B._prefill(be, A), B._prefill(be, C[1:])
    assert _pass(be)["written"] == 2 * B.PAGES
    assert _readable_after_restart(tmp_path, monkeypatch, A) == B.PAGES and not [f for f in _files(be) if f.startswith("cc")]


def test_the_copies_of_an_aborted_request_finish_behind_its_end(be, _clock):
    own.begin(PROBE), own.begin(REAL), own.end(REAL)
    _clock.now += own.GRACE_S - 1
    B._prefill(be, A[:4])
    assert _pass(be)["written"] == 2 * 4
    _clock.now += 2
    B._prefill(be, A[4:])
    assert _pass(be)["written"] == 0


def test_a_place_given_to_another_page_is_judged_anew(be, _clock):
    _turn(be, PROBE, A)
    _pass(be)
    for size, a in be._arenas.items():
        got = a.evict_candidates(64)
        assert len(got) == B.PAGES
        B.ShmArena.free_evicted(a, [c[0] for c in got]) if hasattr(a, "free_evicted") else a.free([c[0] for c in got])
    _clock.now += 1000
    _turn(be, REAL, C)
    assert _pass(be)["written"] == 2 * B.PAGES


def test_switch_0_nothing_goes_to_the_disk_and_back_at_1_only_the_real_ones(be, tmp_path, monkeypatch, _clock):
    monkeypatch.setenv(own.ENV, "0")
    _turn(be, PROBE, C)
    _pass(be)
    _clock.now += 1000
    _turn(be, REAL, A)
    tot = _pass(be)
    assert (tot["written"], tot["own_waits"], _files(be)) == (0, 2 * B.PAGES, [])
    assert all(sum(_may_leave(be, A) + _may_leave(be, C), [])), "who switches it off wants no full host RAM"
    end = FD.drain_backend(be, 1e9, clock=lambda: 0.0)
    assert (end["stopped"], end["written"], _files(be)) == ("done", 0, []), "nor at the shutdown"
    monkeypatch.setenv(own.ENV, "1")
    _clock.now += 1000
    assert not any(_may_leave(be, A)[0]), "a page that waits for its copy stays"
    _pass(be)
    assert _readable_after_restart(tmp_path, monkeypatch, A) == B.PAGES and not [f for f in _files(be) if f.startswith("cc")]


def test_switch_2_writes_everything(be, monkeypatch):
    monkeypatch.setenv(own.ENV, "2")
    _turn(be, PROBE, A)
    assert _pass(be)["written"] == 2 * B.PAGES


def test_the_last_drain_leaves_our_own_pages_behind_and_takes_the_real_ones(be, _clock):
    _turn(be, REAL, A)
    _clock.now += 1000
    be.l3_write_behind_pass(budget_bytes=B.Q_TOTAL)
    _turn(be, PROBE, C)
    end = FD.drain_backend(be, 1e9, clock=lambda: 0.0)
    assert end["stopped"] == "done" and len(_files(be)) == 2 * B.PAGES and all(f.startswith("aa") for f in _files(be))


def test_what_the_host_ram_dropped_comes_from_the_card_again(tmp_path, monkeypatch, _clock):
    """A measured page left the host RAM without a copy; the tree calls it stored. A real turn over it: it is not, so the same turn's end copies it."""
    from flliper.srt.mem_cache import unified_radix_cache as urc

    P = _load("test_l2_passage_turn_end_1129")
    p, arena, root, t, nodes = P._prep(tmp_path)
    monkeypatch.setattr(l3s, "request", lambda arena, slots: len(slots))
    own.begin(PROBE), own.end(PROBE)
    slots, gens = arena.complete_census()[:2]
    assert own.judge(arena, slots, gens, np.arange(slots.shape[0]), {}).shape[0] == 0
    P._turn_end(t, need=2)
    assert urc.UnifiedRadixCache._s108_make_room(t, p, 2, "kv") is True
    gone = [n for n in nodes if n.component_data[P.FULL].host_value is None]
    assert len(gone) >= 2 and all(n.l3_present and n.component_data[P.FULL].value is not None for n in gone)
    on_disk = {gone[0].hash_value[0]}
    cc = types.SimpleNamespace(storage_backend=types.SimpleNamespace(_get_suffixed_key=lambda h: h + "_sfx", l3_listed=lambda stems: [s[:-4] in on_disk for s in stems]))
    own.turn_end(PROBE, nodes, cc)
    assert all(n.l3_present for n in gone), "a measurement wants nothing"
    own.turn_end(REAL, nodes, cc)
    assert gone[0].l3_present and not any(n.l3_present for n in gone[1:]) and own.STATS["again"] == len(gone) - 1
    # the turn's end asks for room by what is not backed: these nodes count now
    t._pdflip_anchor_only_candidate = None
    assert urc.UnifiedRadixCache._s108_room_demand(t, nodes)["kv"] == len(gone) - 1


def test_the_server_tells_who_comes_and_goes(_clock):
    """The queue and the tree call it: the scheduler's own method over a request, and the end of one."""
    from flliper.srt.managers import scheduler as S
    from flliper.srt.mem_cache import unified_radix_cache as urc

    class Stop(Exception):
        pass

    class Sched:
        _formhp_solo = False
        def _set_or_validate_priority(self, req): return True
        def __getattr__(self, name): raise Stop(name)

    for rid in (REAL, PROBE):
        with pytest.raises((Stop, AttributeError)):
            S.Scheduler._add_request_to_queue(Sched(), types.SimpleNamespace(rid=rid))
    with pytest.raises((Stop, AttributeError)):
        S.Scheduler._add_request_to_queue(Sched(), types.SimpleNamespace(rid="2b05", extra_key="probe-x"))
    assert list(own._live) == [REAL] and own._last["own"]

    class Tree:
        def __getattr__(self, name): raise Stop(name)

    for rid in (PROBE, REAL):
        assert bool(own._live)
        with pytest.raises((Stop, AttributeError)):
            urc.UnifiedRadixCache.cache_finished_req(Tree(), types.SimpleNamespace(rid=rid))
    assert not own._live
    own._last["real"] = 0.0
    with pytest.raises((Stop, AttributeError)):
        urc.UnifiedRadixCache.cache_finished_req(Tree(), types.SimpleNamespace(rid="2b05", extra_key="probe-x"))
    assert own._last["real"] == 0.0
    src = inspect.getsource(urc.UnifiedRadixCache._s108_turn_end_l2)
    assert 0 < src.index('_l3_own.turn_end(rid, chain, cc, getattr(req, "extra_key", None))') < src.index("publish_unbacked_sweep("), "the way back from the card has to come before the copies of the same turn"


@pytest.mark.parametrize("rid,ours", [(PROBE, True), ("pdv100-kalt-3", True), ("formhp-cxxwarm-1", True), ("boot-warmup-0", True), ("HEALTH_CHECK_ab", True), (REAL, False), ("", False), (None, False),
                                      ("2b05e2e5f0", False)])
def test_who_is_ours(rid, ours, monkeypatch):
    assert own.own(rid) is own.own("2b05e2e5f0", rid) is ours and own.own(rid, "a user's own") is ours
    monkeypatch.setenv(own.RIDS_ENV, "messung-, probe-")
    assert own.own(rid) is (rid == PROBE) and own.own("messung-4")


def test_the_line_in_the_log(be, _clock, caplog):
    with caplog.at_level("INFO"):
        _turn(be, PROBE, A)
        _pass(be)
        lines = [r.getMessage() for r in caplog.records if own.MARK in r.getMessage()]
        assert len(lines) == 1 and f"{2 * B.PAGES} pages" in lines[0] and "our own requests' do not" in lines[0]
        _pass(be), _pass(be)
        assert len([r for r in caplog.records if own.MARK in r.getMessage()]) == 1, "one line a minute, and only if something came"


def test_the_switch_file_carries_both_names():
    from flliper.srt import formhp_pf2b_switches as sw

    assert own.ENV.startswith(sw.PREFIXES) and own.RIDS_ENV in sw.NAMES
