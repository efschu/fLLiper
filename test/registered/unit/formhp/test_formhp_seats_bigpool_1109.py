# SPDX-License-Identifier: Apache-2.0
"""formhp-seats-1109 stage 4 (4): the graph pool of the LARGE buckets lives under its own torch_memory_saver tag (``seat_graphs_big``) in its own capture pool, is born at the
boot's capture, paused at the engage, resumed by the map job that books the first seat above the small pool and paused again after the end fence when the seats fall back. A fake
saver adapter; the real tag mechanics (pause / resume verifies the map) are ungemessen until a boot with a ladder above 8."""

from __future__ import annotations

import ast
import types

import pytest

from flliper.srt import formhp_seats as FS
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _clean, _zp  # noqa: F401  (the fixture)

MIB = 1 << 20


class Saver:
    def __init__(self, nbytes=1500 * MIB, fail_resume=False):
        self.calls, self.n, self.fail_resume = [], nbytes, fail_resume

    def tag_bytes(self, tag):
        return self.n

    def pause(self, tag):
        self.calls.append(("pause", tag))

    def resume(self, tag):
        if self.fail_resume:
            raise RuntimeError("PDFLIP-TMS-RESUME REFUSED (out of memory)")
        self.calls.append(("resume", tag))


def _args(monkeypatch, ladder, saver=True, cap=None):

    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(cuda_graph_bs_decode=ladder, max_running_requests=cap or max(ladder),
                                                                                      enable_memory_saver=saver))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    FS.reset_for_tests()


def test_the_split_is_on_only_with_a_rung_above_the_small_pool_the_saver_and_the_switch(monkeypatch):
    _args(monkeypatch, list(FS.default_ladder(16)))
    assert FS.small_bs() == 8 and FS.big_pool_on() is True
    assert FS.graph_tag_for(8, True) is None and FS.graph_tag_for(10, True) == FS.BIG_TAG and FS.graph_tag_for(10, False) is None  # prefill sizes are tokens
    _args(monkeypatch, list(range(1, 9)))
    assert FS.big_pool_on() is False and FS.graph_tag_for(8, True) is None  # <= 8 seats: nothing changes (7xc)
    _args(monkeypatch, list(FS.default_ladder(16)), saver=False)
    assert FS.big_pool_on() is False  # no saver, no pausable tag
    _args(monkeypatch, list(FS.default_ladder(16)))
    monkeypatch.setenv(FS.ENV_BIGPOOL, "0")
    FS.reset_for_tests()
    assert FS.big_pool_on() is False
    monkeypatch.setenv(FS.ENV_SMALL, "12")
    assert FS.small_bs() == 12


def test_each_runner_gets_its_own_private_big_pool_handle():
    dm = types.SimpleNamespace(graph_pool_handle=lambda: object())
    a, b = FS.big_pool_handle(dm, "target"), FS.big_pool_handle(dm, "draft")
    assert a is not b and FS.big_pool_handle(dm, "target") is a


def test_the_state_machine_born_mapped_paused_at_the_engage_resumed_for_seats_above_the_small_pool():
    sv = Saver()
    bp = FS.BigPool(sv, size=10)     # bs32-1110 A3: one executor per rung; it decides nothing -- the Hauptverteiler's plan names when it runs
    assert bp.mapped() and bp.pause() == -1500 * MIB and not bp.mapped() and sv.calls == [("pause", FS.BIG_TAG)] and bp.mib() == 1500.0
    assert bp.pause() == 0  # already paused
    assert bp.resume() == 1500 * MIB and bp.mapped() and bp.resume() == 0
    assert bp.pause() == -1500 * MIB and (bp.pauses, bp.resumes) == (2, 1)


def test_a_failed_resume_raises_and_leaves_the_pool_paused():
    sv = Saver(fail_resume=True)
    bp = FS.BigPool(sv, size=10)
    bp.pause()
    with pytest.raises(RuntimeError, match="REFUSED"):
        bp.resume()
    assert bp.state == "paused" and not bp.mapped()


def _runtime(boss, saver, cap=16):
    zp = _zp(cap=cap)
    log = []
    alloc = _alloc(size=220, hot=zp.a_cap)
    ex = SyncExecutor()
    class BigOps(FakeOps):
        def apply_big(self, job):
            bp = FS.big_pool()
            return bp.execute(job.graph_map, job.graph_release, take_owed=(job.kind == "unmap"), live=job.seats) if bp is not None else 0

    ops = BigOps(log)
    ops.alloc, ops.zp = alloc, zp
    FS.install_big_pool(FS.BigPool(saver, size=10))
    rt = FS.SeatRuntime(zp, alloc, FS.SeatMapper(ops, lambda: ex, notify=lambda k: None), per_pair_mib={0: 220.0}, boss=boss, fence=lambda: Fence(log))
    FS.install(rt)
    return rt, log


def test_the_big_pool_is_booked_and_resumed_with_the_first_seat_above_8_and_given_back_with_the_last():
    sv, boss = Saver(1500 * MIB), FakeBoss()
    rt, log = _runtime(boss, sv)
    rt.engage(0)
    rt.tick(0)
    assert sv.calls == [("pause", FS.BIG_TAG)] and FS.big_pool().mib() == 1500.0 and not FS.big_pool().mapped()  # paused at the engage
    boss.asks.clear()
    rt.want(8)
    rt.tick(8)
    assert rt.granted == 8 and sv.calls == [("pause", FS.BIG_TAG)] and boss.asks[0].mib == {0: 3 * 220.0}  # 8 seats: still the small pool, no big booking
    rt.want(10)
    assert boss.asks[-1].mib == {0: 220.0 + 1500.0}  # the pair above 8 books the big pool with it
    rt.tick(10)
    assert rt.granted == 10 and sv.calls[-1] == ("resume", FS.BIG_TAG) and FS.big_pool().mapped()
    FS.guard(None, types.SimpleNamespace(reqs=list(range(9))))  # a batch replaying a big bucket: its pool is mapped
    rt.note_request_end()
    rt.tick(3)
    rt.tick(3)
    assert rt.granted <= 4 and sv.calls[-1] == ("pause", FS.BIG_TAG)
    back = boss.returns[-1][2]
    assert back[0] >= 1500.0  # the big pool's MiB went back with the seats
    assert rt.effect()["big_pauses"] == 2.0 and rt.effect()["big_resumes"] == 1.0 and rt.effect()["big_pool_mib"] == 1500.0


def test_a_resume_that_fails_fails_the_job_gives_the_booking_back_and_the_request_keeps_waiting():
    sv, boss = Saver(1500 * MIB), FakeBoss()
    rt, log = _runtime(boss, sv)
    rt.engage(0)
    rt.tick(0)
    sv.fail_resume = True
    rt.want(10)
    rt.tick(10)
    assert rt.granted <= 8 and rt.stats["map_failed"] == 1 and boss.returns[-1][1].startswith("map failed")
    assert boss.returns[-1][2][0] >= 1500.0  # the big pool's share of the booking came back too


def test_the_guard_refuses_a_batch_that_would_replay_a_paused_big_graph():
    FS.install_big_pool(FS.BigPool(Saver(), size=10))
    FS.big_pool().rung(10).pause()
    rt, log = _runtime(FakeBoss(), Saver())
    FS.install_big_pool(FS.BigPool(Saver(), size=10))
    FS.big_pool().rung(10).pause()
    rt.mapped_pairs = rt._cap_pairs = rt.zp.pairs
    rt.engaged = True
    with pytest.raises(FS.SeatOverrun, match="seat_graphs_big"):
        FS.guard(None, types.SimpleNamespace(reqs=list(range(9))))
    FS.guard(None, types.SimpleNamespace(reqs=list(range(8))))


def test_ast_the_backend_routes_the_large_buckets_into_their_own_tagged_pool():
    root = __import__("pathlib").Path(__import__("flliper").__file__).parent / "srt"
    src = (root / "model_executor/runner_backend/full_cuda_graph_backend.py").read_text()
    fn = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "capture_one"][0]
    txt = ast.unparse(fn)
    assert "graph_tag_for(shape_key.size" in txt and "big_pool_handle(" in txt and "pool=_graph_pool" in txt
