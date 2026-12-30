# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112: the transport of the host's BUSY / IDLE / CTRL events to a detached peer (formhp_peerwake.py), over REAL abstract-unix sockets.

What these tests pin: a blocked peer wakes on an event and on nothing else (no timeout), the order inside one connection survives, a host's death is the EOF
of its connection (an event), the peer blocks only when the ringer announced BOTH edges, a ring never raises or blocks, and a peer that starts or restarts
late begins from the host's actual state. Every docstring names the MUTANT that turns the test red.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import uuid

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRT = os.path.join(HERE, "..", "..", "..", "..", "python", "flliper", "srt")


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRT, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


W = _load("formhp_peerwake_t1112", "formhp_peerwake.py")


@pytest.fixture(autouse=True)
def _clean():
    W.reset_for_tests()
    yield
    W.reset_for_tests()


def _key():
    return uuid.uuid4().hex[:16]


def _until(cond, secs=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        if cond():
            return True
        time.sleep(0.005)
    return False


def _changed(pw, mark, secs=3.0):
    """True when ``pw.wait_change(mark)`` returned within ``secs`` (the wait itself has no timeout, so it runs on a helper thread)."""
    t = threading.Thread(target=pw.wait_change, args=(mark,), daemon=True)
    t.start()
    t.join(secs)
    return not t.is_alive()


def _pair(rank=1, caps=W.CAPS_ALL):
    key = _key()
    pw = W.PeerWake(key, rank)
    assert pw.start()
    W.register_capability(caps)
    rg = W.PeerRinger(key, [rank])
    return key, pw, rg


def test_1_a_ring_with_both_capabilities_arms_the_peer_and_wakes_it():
    """BUSY then IDLE arrive; the peer becomes armed (both capabilities announced) and the IDLE hook runs once. MUTANT: armed ignores the capability mask -> test 2 red;
    the reader drops the hook call -> this test red."""
    key, pw, rg = _pair()
    hits = []
    pw.on_idle = lambda: hits.append(1)
    m = pw.mark()
    rg.ring(W.CODE_BUSY)
    assert _changed(pw, m) and _until(lambda: pw.armed)
    assert pw.busy is True
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.busy is False) and hits == [1]
    assert pw.idle_signalled() and not pw.busy
    pw.close()


def test_2_the_peer_blocks_only_when_the_ringer_announced_both_edges():
    """Only the idle edge announced -> armed stays False (a block without the control bell could miss a record). MUTANT: armed true with one capability."""
    key, pw, rg = _pair(caps=W.CAP_IDLE)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.counters["idle"] == 1)
    assert pw.caps == W.CAP_IDLE and pw.armed is False and not pw.idle_signalled()
    pw.close()


def test_3_wait_blocks_until_an_event_and_not_for_a_timeout():
    """The waiter does mark / check / wait; the wait must not return before the ring (0.35 s later) and must return with it. MUTANT: wait_change with a timeout (or a
    sleep poll) -> it returns early, elapsed < 0.3 -> red."""
    key, pw, rg = _pair()
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    m = pw.mark()
    t0 = time.monotonic()
    threading.Timer(0.35, lambda: rg.ring(W.CODE_IDLE)).start()   # CTRL is only rung to an idle peer (the ringer state is BUSY here): IDLE is the event
    assert _changed(pw, m, 5)
    assert time.monotonic() - t0 >= 0.3, "returned before any event: a timeout in the wait"
    assert pw.counters["idle"] >= 1
    pw.close()


def test_4_a_ring_between_the_check_and_the_wait_is_not_lost():
    """mark(); <ring lands here>; wait_change(mark) returns at once because the generation already moved. MUTANT: the reader advances the generation before it updates
    the state, or the waiter takes its mark AFTER its check -> the wait blocks (5 s) -> red."""
    key, pw, rg = _pair()
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    m = pw.mark()
    rg.ring(W.CODE_IDLE)                 # lands after the mark, before the wait
    assert _until(lambda: pw.counters["idle"] == 1)
    t0 = time.monotonic()
    assert _changed(pw, m, 5) and time.monotonic() - t0 < 1.0
    pw.close()


def test_5_the_order_inside_one_connection_is_the_hosts_order():
    """IDLE, BUSY, IDLE, BUSY in that order ends BUSY with two idle hooks; BUSY, IDLE ends IDLE. MUTANT: codes applied in another order / dropped."""
    key, pw, rg = _pair()
    hits = []
    pw.on_idle = lambda: hits.append(1)
    for c in (W.CODE_IDLE, W.CODE_BUSY, W.CODE_IDLE, W.CODE_BUSY):
        rg.ring(c)
    assert _until(lambda: pw.counters["busy"] + pw.counters["idle"] >= 4 + 0)
    assert _until(lambda: pw.counters["busy"] >= 2 and pw.counters["idle"] >= 2)
    assert pw.busy is True and len(hits) == 2
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.busy is False)
    pw.close()


def test_6_the_hosts_death_is_the_eof_of_its_connection_an_event():
    """The ringer's sockets close (host process gone): the reader wakes the peer at once, armed turns False, busy turns True (unknown = busy), the end is counted.
    MUTANT: EOF ignored -> armed stays True and the generation never moves -> red."""
    key, pw, rg = _pair()
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    m = pw.mark()
    for s in list(rg._socks.values()):
        s.close()
    assert _changed(pw, m, 3)
    assert _until(lambda: pw.armed is False) and pw.busy is True and pw.counters["closed"] == 1
    pw.close()


def test_7_a_ring_to_a_peer_that_never_listened_never_raises_and_is_counted():
    """MUTANT: ring lets the ConnectionRefused / FileNotFound out or blocks."""
    rg = W.PeerRinger(_key(), [7, 8])
    for c in (W.CODE_BUSY, W.CODE_IDLE, W.CODE_CTRL):
        assert rg.ring(c) == 0
    assert rg.counters["failed"] >= 3 and rg.first_errno != 0


def test_8_a_peer_that_starts_late_begins_from_the_hosts_actual_state():
    """IDLE rung while nobody listens (fails), then the peer starts and a CTRL ring connects: the new connection carries the capabilities and the last STATE, so the
    peer is idle-signalled without another IDLE. MUTANT: connect does not send the state -> busy stays True -> red."""
    key = _key()
    W.register_capability(W.CAPS_ALL)
    rg = W.PeerRinger(key, [1])
    assert rg.ring(W.CODE_IDLE) == 0
    pw = W.PeerWake(key, 1)
    assert pw.start()
    assert rg.ring(W.CODE_CTRL) == 1
    assert _until(lambda: pw.idle_signalled())
    pw.close()


def test_9_a_restarted_peer_is_reached_again_by_the_next_ring():
    """Peer A dies (address freed), peer B binds the same address; the ringer's old connection is broken, the next ring re-connects and B hears BUSY. MUTANT: a
    broken connection is never dropped / re-made -> B never hears anything."""
    key = _key()
    W.register_capability(W.CAPS_ALL)
    a = W.PeerWake(key, 1)
    assert a.start()
    rg = W.PeerRinger(key, [1])
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: a.idle_signalled())
    a.close()
    assert _until(lambda: a._listener is None or a._listener.fileno() == -1)
    b = W.PeerWake(key, 1)
    assert _until(b.start, 3)
    ok = _until(lambda: rg.ring(W.CODE_BUSY) >= 1 and b.armed, 3)
    assert ok and b.busy is True
    b.close()


def test_10_the_switch_off_means_no_listener_and_no_ringer(monkeypatch):
    """FLLIPER_FORMHP_PEER_BELL=0: ensure_peer and configure_ringer return None, ring_* are no-ops. MUTANT: the switch is not read / default off."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_BELL", "0")
    assert W.ensure_peer(1) is None and W.configure_ringer("k", [1]) is None
    W.ring_busy()
    W.ring_idle()
    W.ring_ctrl()
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_BELL")
    assert W.wake_enabled() is True


def test_11_key_and_address_are_the_same_for_host_and_peer_of_one_boot(monkeypatch):
    """Host and peer derive the key from the environment every process of a boot shares; another boot tag gives another key. MUTANT: the key ignores the boot tag."""
    env = {"FLLIPER_FORMHP_SHM_DIR": "/dev/shm/x", "FLLIPER_BOOT_TAG": "b1"}
    k1 = W.wake_key(env)
    assert k1 == W.wake_key(dict(env))
    assert k1 != W.wake_key({"FLLIPER_FORMHP_SHM_DIR": "/dev/shm/x", "FLLIPER_BOOT_TAG": "b2"})
    assert W.peer_addr(k1, 2) != W.peer_addr(k1, 1) and W.peer_addr(k1, 1).startswith(b"\0")


def test_12_source_has_no_timeout_in_the_reader_and_no_clock_setter():
    """The reader's poll has no timeout argument and the module touches no NVML / clock. The one place that naps is the look for a record that is known to be under way (``RecordWatch``, qwen-1224: its
    arrival in the window is no event for the CPU). MUTANT: poller.poll(<ms>) in the reader."""
    import ast

    src = open(os.path.join(SRT, "formhp_peerwake.py")).read()
    tree = ast.parse(src)
    polls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "poll"]
    assert polls and all(not n.args and not n.keywords for n in polls), "a poll() with a timeout"
    rest = [n for n in tree.body if not (isinstance(n, ast.ClassDef) and n.name == "RecordWatch")]
    assert len(rest) == len(tree.body) - 1
    assert not [n for b in rest for n in ast.walk(b) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "sleep"], "a sleep call"
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    for tok in ("SetGpuLockedClocks", "SetMemoryLockedClocks", "nvmlDevice"):
        assert tok not in code, tok
