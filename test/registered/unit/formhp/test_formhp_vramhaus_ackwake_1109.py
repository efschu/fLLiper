# SPDX-License-Identifier: Apache-2.0
"""review-vramhaus-s1-1108 A15: the ack bell's DISPATCHER -- the host's one consumer of the board semaphore (a blocking sem_wait thread,
no timeout, no period). Every post raises a generation the cascade's ack wait sleeps on (no post stolen between two waiters) and calls the subscribers at
the post: a prefill held for an ack is rung at the ack's ARRIVAL, not at the cascade's next acked(). Real POSIX semaphore on a detach board. CPU only.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_detach as d  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_ack_bell as ab  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VRAMHAUS_ON = True


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(ab.ENV, raising=False)
    monkeypatch.delenv(ab.DISPATCH_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    ab.reset_for_tests()
    vh.reset_for_tests()
    vh._RING.pop("post_rings", None)
    hooks.HAUS_HOLD["active"] = False
    yield
    ab.reset_for_tests()
    vh.reset_for_tests()
    hooks.HAUS_HOLD["active"] = False


def _ready_bell(tmp_path, world=2):
    b = d.DetachBoard(str(tmp_path / "ack.board"), world, create=True)
    for r in range(world):
        b.register(r)
    bell = ab.host_bell()
    assert bell is not None
    return b, bell


def _until(pred, s=5.0):
    t_end = time.monotonic() + s
    while time.monotonic() < t_end:
        if pred():
            return True
        time.sleep(0.002)
    return pred()


def test_the_dispatcher_blocks_on_the_semaphore_and_calls_subscribers_at_each_post(tmp_path):
    _b, bell = _ready_bell(tmp_path)
    seen = []
    ab.subscribe(lambda: seen.append(time.monotonic()))
    assert ab.ensure_dispatch() and ab.dispatching(bell)
    g0 = ab._DISP["gen"]
    bell.post()
    assert _until(lambda: len(seen) == 1) and ab._DISP["gen"] == g0 + 1
    bell.post()
    bell.post()
    assert _until(lambda: len(seen) == 3) and ab._DISP["posts"] == 3
    assert "dispatch:1" in ab.fmt() and "posts:3" in ab.fmt()


def test_the_dispatcher_has_no_timeout_and_no_period():
    src = open(ab.__file__).read()
    i = src.index("def _dispatch_run")
    body = src[i:src.index("def start_dispatch")]
    assert "bell.wait_blocking()" in body and "bell.wait(" not in body and "sleep" not in body
    j = src.index("def wait_blocking")
    assert "sem_wait(" in src[j:j + 700] and "timedwait" not in src[j:j + 700] and "clockwait" not in src[j:j + 700]


def test_a_cascade_wait_and_the_dispatcher_both_see_the_same_post(tmp_path):
    """No stolen post: the cascade's ack wait (wait_until) wakes on the dispatcher's generation while the subscriber is called for the same post."""
    _b, bell = _ready_bell(tmp_path)
    seen = []
    ab.subscribe(lambda: seen.append(1))
    assert ab.ensure_dispatch()
    acked = {"v": False}

    def writer():
        time.sleep(0.05)
        acked["v"] = True
        bell.post()

    threading.Thread(target=writer, daemon=True).start()
    t0 = time.monotonic()
    assert ab.wait_until(lambda: acked["v"], 5.0, bell)
    assert time.monotonic() - t0 < 2.0, "woken by the post, not by its deadline"
    assert _until(lambda: len(seen) == 1)
    assert ab.TOTALS["timeouts"] == 0


def test_a_post_between_the_check_and_the_sleep_is_never_lost(tmp_path):
    _b, bell = _ready_bell(tmp_path)
    assert ab.ensure_dispatch()
    state = {"reads": 0, "acked": False}

    def pred():
        state["reads"] += 1
        hit = state["acked"]
        if state["reads"] == 1:          # right after the first (negative) check the writer acks and posts
            state["acked"] = True
            bell.post()
        return hit

    t0 = time.monotonic()
    assert ab.wait_until(pred, 5.0, bell)
    assert time.monotonic() - t0 < 2.0


def test_switch_off_no_dispatcher_the_semaphore_wait_as_before(tmp_path, monkeypatch):
    monkeypatch.setenv(ab.DISPATCH_ENV, "0")
    _b, bell = _ready_bell(tmp_path)
    assert not ab.ensure_dispatch() and not ab.dispatching()
    bell.post()
    assert ab.wait_until(lambda: True, 1.0, bell)


def test_a_held_ack_prefill_is_rung_at_the_ack_s_arrival(tmp_path, monkeypatch):
    _b, bell = _ready_bell(tmp_path)
    landed = []
    monkeypatch.setattr(rs, "note_landing", lambda src: landed.append(src) or True)
    hooks.HAUS_HOLD.update(active=True, kind="ack-land", deadline=time.monotonic() + 30.0, clock=time.monotonic)
    assert ab.ensure_dispatch()
    ab.subscribe(vh.ack_posted)
    bell.post()                                                 # the V100 acked its LAND: the post, not the cascade's next acked(), rings
    assert _until(lambda: landed == ["vramhaus"])
    assert vh._RING.get("post_rings") == 1


def test_a_post_outside_a_hold_or_for_another_kind_rings_nothing(tmp_path, monkeypatch):
    _b, bell = _ready_bell(tmp_path)
    landed = []
    monkeypatch.setattr(rs, "note_landing", lambda src: landed.append(src) or True)
    assert ab.ensure_dispatch()
    ab.subscribe(vh.ack_posted)
    bell.post()
    hooks.HAUS_HOLD.update(active=True, kind="victims", deadline=time.monotonic() + 30.0, clock=time.monotonic)
    bell.post()
    assert _until(lambda: ab._DISP["posts"] == 2)
    assert landed == [] and not vh._RING.get("post_rings")


def test_the_hold_of_an_ack_kind_starts_the_dispatcher_once(monkeypatch):
    calls = []
    monkeypatch.setattr(ab, "ensure_dispatch", lambda: calls.append("ensure") or True)
    monkeypatch.setattr(ab, "subscribe", lambda fn: calls.append(fn))
    h = vh.arm(0, 32607)
    h.measure(free_mib=565.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 13577.0}, slot_mib=857.0)
    for _ in range(vh.WAIT_MIN_SAMPLES):
        h.note_prefill_pass(64, 870.0)
    monkeypatch.setattr(hooks, "live_decode", lambda _s: False)
    import types

    land = "the last table record is not acked by both peers yet (LAND record 192 sent 1913 ms ago, unacked seat(s) [3])"
    s = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(haus_refusal=land, haus_refusal_rest=2816), chunked_req=None)
    assert hooks.haus_room_wait(s)
    assert calls == ["ensure", vh.ack_posted]
