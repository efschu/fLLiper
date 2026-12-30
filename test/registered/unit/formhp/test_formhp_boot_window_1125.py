# SPDX-License-Identifier: Apache-2.0
"""formhp-bootwindow-1125 (191): while the host boots (marker from its detach until the boot's verdict) its peers wait for it with the
boot's deadline, not the 10 s serving one -- four boots of 25.11. were lost to a first forward that stalled 16-43 s. A marker whose writer
is gone or that is older than the cap counts for nothing."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time

import pytest

from flliper.srt import formhp_boot_window as BW
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _dir(tmp_path, monkeypatch):
    monkeypatch.setenv(BW.ENV_DIR, str(tmp_path))
    for k in (BW.ENV, BW.ENV_DEADLINE_S, BW.ENV_CAP_S, BW.ENV_INROUND_S):
        monkeypatch.delenv(k, raising=False)
    BW.reset_for_tests()
    yield
    BW.reset_for_tests()


def test_the_peers_wait_with_the_boots_deadline_until_the_verdict(caplog):
    assert BW.deadline(10.0) == 10.0 and not BW.host_booting()            # no marker: the serving deadline
    with caplog.at_level(logging.INFO):
        p = BW.open_host("host detached, warm phases ahead")
        BW.reset_for_tests()                                              # (a peer is another process: its own cache)
        assert os.path.exists(p) and BW.read()[0] == os.getpid()
        assert BW.deadline(10.0, rank=3) == BW.DEFAULT_DEADLINE_S and BW.deadline(10.0, rank=3) == BW.DEFAULT_DEADLINE_S
        assert BW.deadline(400.0) == 400.0, "never shorter than the caller's own deadline"
        assert BW.close("CXXWARM verdict OK") is True and not os.path.exists(p)
    assert caplog.text.count("the host boots") == 1, "said once a rank"
    assert "OPEN pid=" in caplog.text and "CLOSE (CXXWARM verdict OK)" in caplog.text
    BW._STATE["checked"] = 0.0                                            # the cache's 0.25 s passed
    assert BW.deadline(10.0) == 10.0 and BW.close() is False


def test_a_marker_that_does_not_count(monkeypatch):
    p = BW.marker()
    # its writer is gone
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(f"{child.pid} {time.time():.3f} gone\n")
    assert BW.read() is None and BW.deadline(10.0) == 10.0
    # older than the cap
    BW.open_host()
    BW.reset_for_tests()
    old = time.time() - 2 * BW.DEFAULT_CAP_S
    os.utime(p, (old, old))
    assert BW.read() is None and BW.deadline(10.0) == 10.0
    # garbage
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("no pid here\n")
    assert BW.read() is None
    # switched off: nothing is published, nothing is read
    os.unlink(p)
    monkeypatch.setenv(BW.ENV, "0")
    assert BW.open_host() is None and not os.path.exists(p) and not BW.host_booting()
    monkeypatch.delenv(BW.ENV)
    monkeypatch.setenv(BW.ENV_DEADLINE_S, "60")
    BW.open_host()
    BW.reset_for_tests()
    assert BW.deadline(10.0) == 60.0


def test_the_wiring():
    """The host opens at its detach, the boot's verdict closes, the peer's two waits for the host take the window's deadline."""
    root = os.path.dirname(BW.__file__)
    det = open(os.path.join(root, "formhp_detach.py"), encoding="utf-8").read()
    assert det.index("world of one (peers %s detached") < det.index('_bw.open_host("host detached, warm phases ahead")')
    cxx = open(os.path.join(root, "formhp_cxxwarm.py"), encoding="utf-8").read()
    body = cxx[cxx.index("def verdict_and_log("):]
    assert body.index('_bw.close("CXXWARM verdict "') < body.index("BOOT OK keys tail")
    fw = open(os.path.join(root, "formhp_worker_forward.py"), encoding="utf-8").read()
    assert "ex.await_request(round_no, layer, k, deadline_s=_boot_window.deadline(self.deadline_s, rank=ex.rank))" in fw
    assert "time.monotonic() - t0 >= _boot_window.deadline(self.deadline_s, rank=self.exchange.rank)" in fw


def test_the_deadline_baked_into_the_peers_wait_kernels_is_the_boots(monkeypatch):
    """(191b) The lost boots died in the DEVICE window's in-round deadline (``_serve_cpp`` -> ``_verdict``: "arrival wait on rank 0 exceeded
    its deadline after 10.000003s ... in the device window"), a kernel argument of the capture: it is baked at the boot's figure. The driver's
    host-side waits follow the marker."""
    assert BW.device_deadline(10.0) == BW.DEFAULT_DEADLINE_S and BW.device_deadline(400.0) == 400.0
    monkeypatch.setenv(BW.ENV_INROUND_S, "60")
    assert BW.device_deadline(10.0) == 60.0
    monkeypatch.setenv(BW.ENV_INROUND_S, "0")
    assert BW.device_deadline(10.0) == 10.0, "0 = the serving deadline, as before"
    monkeypatch.delenv(BW.ENV_INROUND_S)
    monkeypatch.setenv(BW.ENV, "0")
    assert BW.device_deadline(10.0) == 10.0
    monkeypatch.delenv(BW.ENV)
    assert BW.guard(25.0) == 25.0
    BW.open_host()
    BW.reset_for_tests()
    assert BW.guard(25.0) == 2.0 * BW.DEFAULT_DEADLINE_S + 5.0
    # the peer graph: the endpoint takes the device figure, deadline_s / guard_s are boot-window properties
    src = open(os.path.join(os.path.dirname(BW.__file__), "formhp_peer_graph.py"), encoding="utf-8").read()
    assert "deadline_ns=int(self.device_deadline_s * 1e9)" in src and "deadline_ns=int(self.deadline_s * 1e9)" not in src
    assert "self.device_deadline_s = float(_boot_window.device_deadline(self._deadline_serving_s))" in src
    from flliper.srt import formhp_peer_graph as PG

    g = PG.FormhpPeerGraph.__new__(PG.FormhpPeerGraph) if hasattr(PG, "FormhpPeerGraph") else None
    cls = next(c for c in vars(PG).values() if isinstance(c, type) and isinstance(vars(c).get("deadline_s"), property))
    g = cls.__new__(cls)
    g.exchange = None
    g.deadline_s, g.guard_s = 10.0, 25.0
    assert (g.deadline_s, g.guard_s) == (BW.DEFAULT_DEADLINE_S, 2.0 * BW.DEFAULT_DEADLINE_S + 5.0), "the marker stands: the boot's figures"
    BW.close()
    BW._STATE["checked"] = 0.0
    assert (g.deadline_s, g.guard_s) == (10.0, 25.0)
