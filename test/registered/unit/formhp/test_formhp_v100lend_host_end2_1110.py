# SPDX-License-Identifier: Apache-2.0
"""formhp-v100lend-host-1110 (lazy follow-up 27dd374f8): the V100 frees its per-episode window only behind the QUORUM of every writer's STOP word on the END2 board
(``End2Page.quorum``: the host, the owners of the lease part, the plan's neighbours). The host's part, pinned here on the real END2 page / executor of the end2 suite:

  * the host writes ITS STOP word for the episode on every way out of a V100 episode -- a normal END, an ABORT and a CANCEL (a refusal after the ARM) -- AFTER it fenced and
    unmapped the mapping of the V100's window (the mapping sits in ``maps`` under the V100's rank: the END2 machinery treats it like any other; S5a: no providers exist any more);
  * an episode that USES a V100 stage but is not END2 is refused by name before any record (nobody would write a STOP word: the window would stay pending for ever).

CPU only (the end2 suite's fakes). One file, plain pytest, never -n."""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_end2_1109 as T2  # noqa: E402
import test_formhp_pf2b_exec_1109 as XT  # noqa: E402
from flliper.srt import formhp_pf2b_end2 as E2  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_order as OR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

# the end2 suite's autouse fixture (page / bell / pools reset and teardown): imported so it applies here too
_end2_reset = T2._end2_reset

V100_BDF = "0000:99:00.0"


def _with_v100_window(run, cfg):
    """S5a (Ein Code): the V100 is a region OWNER -- what the host holds of it after the LEND's ack is the MAPPING of its region under its RANK, in ``maps`` like every
    3080's (no provider, no window descriptor: the END2 machinery treats it like any other owner)."""
    run.maps[3] = types.SimpleNamespace(bdf=V100_BDF, dev_ptr=0x1000)


def _v100_stop_world(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = T2._ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    assert run.end2 is True
    _with_v100_window(run, cfgs[0])
    T2.EV.clear()
    return run, ctl, pg, cfgs


def _finish_peers(run, ctl):
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert T2._until(lambda: run.close_phase == "C3")


@pytest.mark.parametrize("how", ["done", "abort", "cancel"])
def test_the_host_writes_its_stop_word_after_fencing_and_unmapping_the_v100_window(monkeypatch, how):
    run, ctl, pg, cfgs = _v100_stop_world(monkeypatch)
    epi = run.episode
    if how == "cancel":
        run.refuse("v100 window not mapped: test (a refusal after the ARM's ack)")          # the CANCEL path: END_CANCEL + release
    else:
        assert run._send_end(OR.END_DONE if how == "done" else OR.END_ABORT) is None
        run._release()
    assert T2._until(lambda: pg.stop(0) == epi), f"{how}: the host's STOP word never stood (the V100's window would stay pending for ever)"
    ev = list(T2.EV)
    fence = [i for i, e in enumerate(ev) if e[0] == "fence" and e[2] == V100_BDF]
    unmap = [i for i, e in enumerate(ev) if e[0] == "unmap" and e[2] == V100_BDF]
    assert fence and unmap and min(fence) < min(unmap), (how, ev)         # fenced, THEN unmapped (never a write into a freed window): both before the STOP word stands
    assert not hasattr(cfgs[0], "externals"), "S5a: there are no providers any more (a V100 window is a part of its own region)"
    assert int(ctl.end_cells_seen[-1][0][1]) == (OR.END_DONE if how == "done" else OR.END_ABORT if how == "abort" else OR.END_CANCEL)
    _finish_peers(run, ctl)


def test_a_drain_that_is_not_proven_withholds_the_stop_word_and_says_failed(monkeypatch):
    """The designed exception: a host whose drain / fence failed writes NO STOP (FAILED for the episode): the V100's quorum reads ``failed`` and KEEPS the window."""
    run, ctl, pg, cfgs = _v100_stop_world(monkeypatch)
    monkeypatch.setattr(T2.RecDrv, "fence", lambda self, m, device: (_ for _ in ()).throw(RuntimeError("fence failed")))
    epi = run.episode
    assert run._send_end(OR.END_DONE) is None
    run._release()
    assert T2._until(lambda: pg.verdict(0)[1] == epi), "FAILED(episode) must stand"
    assert pg.stop(0) != epi
    assert not pg.quorum([0], epi).ok and pg.quorum([0], epi).failed == [0]


def _plan_run(stages, end2, layout=True):
    run = EX.EpisodeRun.__new__(EX.EpisodeRun)
    run.layout = object() if layout else None
    run.end2 = end2
    run.plan = types.SimpleNamespace(stages=[types.SimpleNamespace(card=c, layers=n) for c, n in stages])
    return run


def test_a_v100_stage_episode_that_is_not_end2_is_refused_by_name():
    why = _plan_run([("5090", 4), ("v100a", 4)], end2=False)._v100_window_needs_end2()
    assert why and "needs END2" in why and "STOP word" in why
    assert _plan_run([("5090", 4), ("v100a", 4)], end2=True)._v100_window_needs_end2() is None             # END2: the host and the peers write their STOP words
    assert _plan_run([("5090", 4), ("3080a", 4)], end2=False)._v100_window_needs_end2() is None            # no V100 stage: nothing to wait for
    assert _plan_run([("5090", 4), ("v100a", 0)], end2=False)._v100_window_needs_end2() is None            # a V100 without layers is not used
    assert _plan_run([("5090", 4), ("v100a", 4)], end2=False, layout=False)._v100_window_needs_end2() is None   # boot windows (the emergency switch): no per-episode window


def test_the_requirement_runs_in_the_lend_phase_right_after_the_capability_gate():
    """``_lend`` (the phase before any record of the episode) refuses with this text once ``_v100_check`` decided END2 (it sets ``self.end2``): pinned on the order in the source (the
    capability tests of pf2bfix2 drive ``_v100_check`` alone on a double and stay as they are)."""
    import inspect

    src = inspect.getsource(EX.EpisodeRun._lend)
    assert src.index("self._v100_check()") < src.index("self._v100_window_needs_end2()") < src.index("self._excluded_check()")
    assert "_v100_window_needs_end2" not in inspect.getsource(EX.EpisodeRun._v100_check)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# lazy2 17ff12bb8 DF1: a verdict rings the V100 seats' RANK bells (3 / 4) -- the V100 thread sleeps on ``sem_addr(rank)`` behind the writers' quorum
# ---------------------------------------------------------------------------------------------------------------------------------------------
import threading  # noqa: E402


def _rank_page(rank):
    pg = T2._page(5)
    E2.register(pg, rank)
    return pg


def _spy_posts(pg, monkeypatch):
    """-> list of (rank bell rung, the STOP / FAILED words of rank ``self`` AT THE MOMENT of the post): a post BEFORE the store would show the old words."""
    seen = []
    real = pg.post

    def post(r):
        seen.append((int(r), pg.verdict(E2._P["rank"])))
        return real(r)
    monkeypatch.setattr(pg, "post", post)
    return seen


def test_stop_rings_the_v100_rank_bells_after_the_store(monkeypatch):
    pg = _rank_page(0)
    seen = _spy_posts(pg, monkeypatch)
    assert E2.note_stop(7) is True
    assert sorted(r for r, _v in seen) == [1, 2, 3, 4]                          # not its own rank 0; the V100 bells 3 and 4 included (RED with the old default (0, 1, 2))
    assert all(v[0] == 7 for _r, v in seen)                                      # the STOP word stood before EVERY post


def test_failed_rings_the_v100_rank_bells_after_the_store_and_a_v100_rank_skips_its_own(monkeypatch):
    pg = _rank_page(1)
    seen = _spy_posts(pg, monkeypatch)
    assert E2.note_failed(7, "drain failed", kept="kept") is True
    assert sorted(r for r, _v in seen) == [0, 2, 3, 4] and all(v[1] == 7 for _r, v in seen)    # FAILED stored first, then the bells
    E2.reset_for_tests()
    pg = _rank_page(3)                                                           # the V100 itself writing its verdict: its own bell is not rung
    seen = _spy_posts(pg, monkeypatch)
    assert E2.note_stop(8) is True and sorted(r for r, _v in seen) == [0, 1, 2, 4]


def test_a_board_without_v100_ranks_rings_only_the_ranks_it_has():
    pg = T2._page(3)
    E2.register(pg, 0)
    assert E2.note_stop(5) is True and pg.posts == 2                              # ranks 1 and 2 only: no IndexError for the V100 bells of a 3-rank board


def _v100_waiter(pg, rank):
    """What the V100 thread does behind the END: sleep in sem_wait on ITS rank bell, then read the quorum -- no further record comes."""
    out = {}
    done = threading.Event()

    def run():
        out["rc"] = pg._lib.sem_wait(__import__("ctypes").c_void_p(pg.sem_addr(rank)))
        out["q"] = pg.quorum([0, 1, 2], int(out["e"]))
        done.set()
    return out, done, run


def _pause_then_verdicts(pg, e, last_verdict):
    out, done, run = _v100_waiter(pg, 3)
    out["e"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    assert not done.wait(0.2), "the V100 sleeps until a bell rings (a pause after the END, no record)"
    pg.set_stop(1, e)                                                             # the 3080 owners' verdicts (peers' note_stop would ring too; the host's is the last one)
    pg.set_stop(2, e)
    last_verdict()
    return out, done, th


def test_a_pause_after_end_frees_the_v100_window_through_the_bell_with_the_quorum():
    pg = _rank_page(0)
    out, done, th = _pause_then_verdicts(pg, 9, lambda: E2.note_stop(9))
    assert done.wait(5.0), "the V100's bell never rang: its window would stay pending for ever"
    assert out["rc"] == 0 and out["q"].ok                                          # quorum of every writer: the window may go (cuMemFree)
    th.join(2)


def test_a_failed_host_rings_the_bell_and_the_v100_sees_failed_so_it_keeps_the_window():
    pg = _rank_page(0)
    out, done, th = _pause_then_verdicts(pg, 9, lambda: E2.note_failed(9, "fence failed", kept="kept"))
    assert done.wait(5.0)
    assert not out["q"].ok and out["q"].failed == [0]                              # FAILED(0): KEPT -- the window stays held
    th.join(2)


def test_mutant_owners_without_the_v100_ranks_never_wake_the_v100(monkeypatch):
    monkeypatch.setattr(E2.note_stop, "__defaults__", ((0, 1, 2),) + tuple((E2.note_stop.__defaults__ or ())[1:]))
    pg = _rank_page(0)
    out, done, th = _pause_then_verdicts(pg, 9, lambda: E2.note_stop(9))
    assert not done.wait(0.5), "mutant: the old default (0, 1, 2) rings no V100 bell -- the waiter must sleep on"
    pg.post(3)                                                                    # release the thread for the teardown
    th.join(2)
