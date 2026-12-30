# SPDX-License-Identifier: Apache-2.0
"""formhp-stepwait-1110 L1b (residency-luecken-design-1110, CPU only): ONE lend target per lane episode.

7xc3c: 142 room 'out' jobs for 89 room grows (1.6), 343 'back' jobs, lane delay p50 9 s / p90 25 s. The key of ``HostKvElastic._lane_hold``'s wait carried the pass width (``tokens_to``
and ``self.k``): every new width of the same episode was a new wait, a new ``ahead_target``, a new 'out' job. Now the key is the commit generation of the episode; a wider need is taken in
only before the first out job of the wait was launched; a back job is dropped once per episode; the episode's end is one FEATURE-EFFECT sample (``lane-episode``)."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_growlane_1107 as G  # noqa: E402  (the stub + the autouse fixture's world)
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

_clean = G._clean  # the fixture (autouse in the growlane file) is imported by name so pytest applies it here


@pytest.fixture(autouse=True)
def _episode_clean(monkeypatch, _clean):
    monkeypatch.delenv("FLLIPER_FORMHP_LANE_EPISODE_KEY", raising=False)
    KE.reset_lane_episode_for_tests()
    fe._FEATURES.pop("lane-episode", None)
    yield
    KE.reset_lane_episode_for_tests()
    fe._FEATURES.pop("lane-episode", None)


class EpStub(G.Stub):
    """The growlane stub with a width-dependent ``k_for`` and a counting ``ahead_target``."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.target_calls = []

    def k_for(self, tokens_to, g):
        return 9 - int(tokens_to) // 1000          # 960 -> 9, 1984 -> 8, 4096 -> 5 (self.k = 10: every one has host victims)

    def ahead_target(self, k, why="", **kw):
        self.target_calls.append(int(k))
        super().ahead_target(k, why, **kw)


def _ep(room_floor=0):
    d, _ = G._stub(room_floor=room_floor)
    ex = EpStub(d, {0: [0, 1], 1: [0, 1]})
    return d, ex


def test_the_switch_is_on_from_the_factory_and_registered():
    from flliper.srt.environ import envs

    assert KE.lane_episode_key_on() is True and envs.FLLIPER_FORMHP_LANE_EPISODE_KEY.get() is True


def test_changing_pass_widths_in_one_episode_make_one_target_and_no_second_out_job():
    d, ex = _ep()
    assert ex._lane_hold(960, "stage") is not None and ex.target_calls == [9]       # the episode's one target
    vr.STATS["out_launched"] += 1                                                    # the cascade launches THE out job for it
    for tok in (1984, 4096, 960, 2500):                                              # the next passes of the SAME episode: other widths
        assert ex._lane_hold(tok, "stage") is not None
    assert ex.target_calls == [9], "a pass width started another wait / target (-> another out job)"
    assert vr.STATS["out_launched"] == 1 and ex._lane_wait["asks"] == 5 and ex._lane_wait.get("deepened", 0) == 0


def test_the_old_key_with_the_width_restarts_the_wait_per_width_the_bisect_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LANE_EPISODE_KEY", "0")
    d, ex = _ep()
    for tok in (960, 1984, 4096):
        assert ex._lane_hold(tok, "stage") is not None
    assert ex.target_calls == [9, 8, 5]                                              # one target (-> one job) per width: what 7xc3c measured


def test_a_deeper_need_before_the_launch_is_taken_into_the_one_target_after_the_launch_it_is_not():
    d, ex = _ep()
    ex._lane_hold(960, "stage")
    ex._lane_hold(4096, "stage")                                                     # no job launched yet: the target deepens (the largest need of the episode)
    assert ex.target_calls == [9, 5] and ex._lane_wait["deepened"] == 1
    ex._lane_hold(1984, "stage")                                                     # narrower: nothing
    assert ex.target_calls == [9, 5]
    vr.STATS["out_launched"] += 1
    ex._lane_hold(8000, "stage")                                                     # launched: the target stands, the next commit re-keys the rest
    assert ex.target_calls == [9, 5] and ex._lane_wait["deepened"] == 1


def test_a_commit_is_a_new_generation_the_rest_of_the_victims_get_their_own_target():
    d, ex = _ep()
    ex._lane_hold(960, "stage")
    vr.STATS["out_launched"] += 1
    ex._lane_hold(4096, "stage")
    assert ex.target_calls == [9]
    vr.STATS["out_jobs"] += 1                                                        # the room job COMMITTED: the commit generation moved
    ex._lane_hold(4096, "stage")
    assert ex.target_calls == [9, 5]


def _fake_jobs(d, kinds):
    """room_job_state() answers the queued kinds one after the other; drop_room_back() counts."""
    q = list(kinds)
    drops = []

    def state():
        k = q[0] if len(q) > 1 else q[-1]
        if len(q) > 1:
            q.pop(0)
        return sc.RoomJobState(inflight=k in ("out", "back"), due=k == "", plans_done=0, job_id=7 if k in ("out", "back") else -1, staged=0, staging_ms=0.0, kind=k)

    d.room_job_state = state
    d.drop_room_back = lambda: drops.append(1) or True
    return drops


def test_a_back_job_is_dropped_once_per_episode_a_second_one_is_waited_for():
    d, ex = _ep()
    # ask 1: a back job in flight -> dropped, the re-read says 'due'; ask 2 and 3: a back job in flight again (re-planned) -> kept (its commit is the event)
    drops = _fake_jobs(d, ["back", "", "back", "back"])
    m1 = ex._lane_hold(960, "stage")
    assert m1 is not None and len(drops) == 1 and ex._lane_wait["back_dropped"] is True
    m2 = ex._lane_hold(960, "stage")                     # (state(): 'back' again after the one-shot sequence)
    assert m2 is not None and len(drops) == 1, "the second back job of the episode was dropped again"
    assert ex._lane_wait["back_kept"] >= 1 and ex.counters["lane_back_kept"] >= 1
    assert 7 not in ex._lane_wait["seen"], "a kept back job was taken for an out job of the wait"       # (-> never 'vanished' -> LANE_STALL_JOBS cannot end the wait for it)


def test_with_the_old_key_every_ask_drops_the_back_job(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LANE_EPISODE_KEY", "0")
    d, ex = _ep()
    drops = _fake_jobs(d, ["back", "", "back", "back"])
    ex._lane_hold(960, "stage")
    ex._lane_hold(960, "stage")
    assert len(drops) == 2


def test_the_episode_end_is_one_feature_effect_sample_with_jobs_wait_and_asks():
    d, ex = _ep()
    ex._lane_hold(960, "stage")
    vr.STATS["out_launched"] += 1
    ex._t = 2.0
    ex._lane_hold(4096, "stage")
    ex._t = 3.0
    ex._lane_stop("none", "every victim moved")
    L = KE.lane_episode_effect()
    assert L["lane_episodes"] == 1 and L["lane_out_launched"] == 1 and L["lane_out_jobs_per_episode"] == pytest.approx(1.0)
    assert L["lane_asks"] == 2 and L["lane_wait_ms_p90"] == pytest.approx(3000.0)
    f = fe._FEATURES["lane-episode"]
    assert f is not None
    d2, ex2 = _ep()
    ex2._t = 10.0
    ex2._lane_hold(960, "stage")
    ex2._t = 20.0                                         # long gone: its next ask is a new wait, the old one ended 'stale' with its own sample
    ex2._lane_hold(960, "stage")
    assert KE.lane_episode_effect()["lane_episodes"] == 2


def test_the_change_adds_no_timer_no_thread_no_new_hook():
    import inspect

    src = inspect.getsource(KE.HostKvElastic._lane_hold) + inspect.getsource(KE._lane_episode_end) + inspect.getsource(KE.lane_episode_effect)
    for bad in ("time.sleep", "threading.Timer", "Thread(", "request_safe_point", "scheduler_tick"):
        assert bad not in src, bad
