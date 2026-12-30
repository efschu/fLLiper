"""formhp-teardown-1108 PEER-TERM-HOLD: a detached peer that gets SIGTERM (docker stop hits host and peers at once) stays alive
until the host has left, so no host GPU work runs on the windows of a dead peer (230v7w stop: 354x Xid 13 + Xid 31 on
the 5090). REAL processes: a sleeper stands in for the host pid on a real DetachBoard, the peer child runs the real
serve_detached_peer + peer_term_finish with a fake flag loop. No CUDA."""

import os
import signal
import subprocess
import sys
import textwrap
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import flliper
from flliper.srt import formhp_detach as d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(flliper.__file__)))

CHILD = textwrap.dedent("""
    import os, sys, time
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from flliper.srt import formhp_detach as d
    path, marker, out = sys.argv[1:4]
    b = d.DetachBoard(path, 2, create=False)
    b.register(1)

    class RT:
        exchange = None

        def serve_forever(self, stop):
            open(marker, "w").write("serving")
            n = 0
            while not stop():
                time.sleep(0.01)
                n += 1
            return n

    reason = "serve raised"
    try:
        reason = d.serve_detached_peer(RT(), b, 1, 0, host_timeout_s=60)
        open(out, "w").write(reason)
    finally:
        d.peer_term_finish(reason)
    sys.exit(0)
""")


class World:
    def __init__(self, tmp_path, env=None):
        self.tmp = tmp_path
        self.path = str(tmp_path / "board")
        self.board = d.DetachBoard(self.path, 2, create=True)
        self.host = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.board.register(0, pid=self.host.pid)
        self.marker = str(tmp_path / "serving")
        self.out = str(tmp_path / "reason")
        e = dict(os.environ)
        e["PYTHONPATH"] = ROOT + os.pathsep + e.get("PYTHONPATH", "")
        e.update(env or {})
        self.peer = subprocess.Popen([sys.executable, "-c", CHILD, self.path, self.marker, self.out], env=e)
        t0 = time.monotonic()
        while not os.path.exists(self.marker):
            assert self.peer.poll() is None, "peer died before serving"
            assert time.monotonic() - t0 < 60, "peer never served"
            time.sleep(0.02)

    def kill_host(self):
        self.host.kill()
        self.host.wait()   # reaped: the pid is gone

    def wait_peer(self, limit_s):
        t0 = time.monotonic()
        while self.peer.poll() is None and time.monotonic() - t0 < limit_s:
            time.sleep(0.02)
        return self.peer.poll(), time.monotonic() - t0

    def reason(self):
        return open(self.out).read() if os.path.exists(self.out) else None

    def close(self):
        for p in (self.peer, self.host):
            if p.poll() is None:
                p.kill()
                p.wait()


@pytest.fixture
def world(tmp_path):
    ws = []

    def make(env=None):
        w = World(tmp_path / f"w{len(ws)}", env)
        ws.append(w)
        return w

    for i in range(4):
        (tmp_path / f"w{i}").mkdir()
    yield make
    for w in ws:
        w.close()


def test_sigterm_is_held_until_the_host_has_left(world):
    w = world()
    w.peer.send_signal(signal.SIGTERM)
    time.sleep(0.8)
    assert w.peer.poll() is None, "the peer died at once on SIGTERM while the host still lived (the 23:04:39Z teardown)"
    w.kill_host()
    rc, took = w.wait_peer(5.0)
    assert rc == -signal.SIGTERM, f"the peer ends by the held SIGTERM (rc {rc})"
    assert took < 3.0
    assert "host pid" in (w.reason() or "") and "gone" in w.reason()


def test_held_sigterm_ends_at_the_deadline_when_the_host_stays(world):
    w = world({"FLLIPER_FORMHP_PEER_TERM_HOLD_S": "0.6"})
    t0 = time.monotonic()
    w.peer.send_signal(signal.SIGTERM)
    rc, _ = w.wait_peer(6.0)
    assert rc == -signal.SIGTERM
    assert time.monotonic() - t0 >= 0.6
    assert (w.reason() or "").startswith(d.TERM_DEADLINE)


def test_switch_zero_is_the_old_immediate_death(world):
    w = world({"FLLIPER_FORMHP_PEER_TERM_HOLD": "0"})
    w.peer.send_signal(signal.SIGTERM)
    rc, took = w.wait_peer(3.0)
    assert rc == -signal.SIGTERM and took < 1.0
    assert w.reason() is None


def test_without_sigterm_the_stop_is_unchanged(world):
    w = world()
    w.board.request_shutdown()
    rc, _ = w.wait_peer(5.0)
    assert rc == 0
    assert w.reason() == "host requested shutdown"


def test_predicate_holds_while_the_host_lives_then_the_deadline(tmp_path, monkeypatch):
    b = d.DetachBoard(str(tmp_path / "b"), 2, create=True)
    b.register(0, pid=os.getpid())
    monkeypatch.setitem(d._PEER_TERM, "hold_s", 0.2)
    why = d.peer_stop_predicate(b, 0, host_timeout_s=60, pid_every_s=10.0)
    assert why() is None
    monkeypatch.setitem(d._PEER_TERM, "at", time.monotonic())
    assert why() is None   # host alive, inside the hold
    time.sleep(0.25)
    assert (why() or "").startswith(d.TERM_DEADLINE)
    gone = d.peer_stop_predicate(b, 0, host_timeout_s=60, pid_every_s=10.0, alive=lambda pid: False)
    assert "is gone" in (gone() or ""), "a held SIGTERM checks the host pid on every call (not every pid_every_s)"
