# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-V100-FRESH): the first pass behind a pause is not cut to 64 rows by a V100 nobody has asked for a while.

On the metal a question of 76 tokens after 22 s of rest ran in two passes (64 + 12 rows) and took 549 ms to its first token. FORMHP-CHUNK-FIT said why: "peer3 binds 64 rows
(free 1 + trimmable 0 ...); its free figure is STALE (38.6 s since the peer published)". An ask of a V100 is a pending event, its answer the figure of the NEXT planning event; behind a pause that answer is as old as
the pause, the card was priced with 1 MiB. The card had 1 921 MiB free all along.

The member's real answering thread and the host's real client; only the clock both read runs ahead, and their sockets, names in a folder, lie on the loopback (the test box refuses unix sockets)."""
from __future__ import annotations

import os
import socket
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_v100h_members_z1b27_1115 as Z  # noqa: E402
from flliper.srt import formhp_peer_vram as PV  # noqa: E402
from flliper.srt import formhp_peer_vramask as VM  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_vramask as LIB  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
shm = Z.shm


class Named:
    """A datagram socket with a path for its name."""
    PORTS = {}

    def __init__(self, family=None, kind=None):
        self._s, self._path = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), None

    def bind(self, path):
        self._s.bind(("127.0.0.1", 0))
        self.PORTS[path], self._path = self._s.getsockname()[1], path
        open(path, "w").close()

    def sendto(self, data, path):
        if path not in self.PORTS:
            raise FileNotFoundError(2, "nobody listens", path)
        return self._s.sendto(data, ("127.0.0.1", self.PORTS[path]))

    def recvfrom(self, n):
        data, (_ip, port) = self._s.recvfrom(n)
        return data, next((p for p, q in self.PORTS.items() if q == port), "")

    def close(self):
        self.PORTS.pop(self._path, None)
        self._s.close()

    def __getattr__(self, k):
        return getattr(self._s, k)


@pytest.fixture
def later(monkeypatch):
    """``later(s)``: the clocks of both sides and of the board run ``s`` seconds ahead from now on."""
    off = [0.0]
    ahead = types.SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
    ahead.monotonic, ahead.time_ns = (lambda: time.monotonic() + off[0]), (lambda: time.time_ns() + int(off[0] * 1e9))
    for m in (VM, LIB, PV):
        monkeypatch.setattr(m, "time", ahead)
    for m in (VM, LIB):
        monkeypatch.setattr(m, "socket", types.SimpleNamespace(AF_UNIX=1, SOCK_DGRAM=2, socket=Named))
    monkeypatch.delenv(VM.FRESH_ENV, raising=False)

    def go(s):
        off[0] += s

    go.now = ahead.monotonic
    return go


@pytest.fixture
def v100(shm, later, monkeypatch):
    """The V100a in operation: asked at the planning events, its figure in hand, on the board of the partner cards beside two 3080s with room."""
    monkeypatch.setattr(Z, "FREE_MIB", 5000.0)
    svc = Z._svc()
    assert Z._start(svc, shm).get("ask_sock")
    assert Z.SS.write_member_reply(svc) is not None
    assert Z._free_with_wait(3) == pytest.approx(5000.0)
    PV.nvml_free_mib(3)                                                       # the last planning event in front of the pause sends one more ask
    time.sleep(0.05)
    b = types.SimpleNamespace(stats=np.zeros((4, PC.N_ST), dtype=np.float64))
    for c in (1, 2, 3):
        b.stats[c, [PC.ST_PV_FREE, PC.ST_PV_RET, PC.ST_PV_B, PC.ST_PV_ROUNDS, PC.ST_PV_SUB, PC.ST_PV_PHYS]] = 4000.0, 0.0, 0.0391, 85, 2048, 0.0391
        b.stats[c, PC.ST_PV_PUB_T] = later.now() if c == 3 else 0.0               # (0: this board does not age the 3080s, the host reads them itself)
    monkeypatch.setitem(PV._H, "share", b)
    monkeypatch.setattr(PV, "_host_nvml_free_mib", lambda card: None if card == 3 else 4000.0)
    yield svc
    svc.vramask.close() if hasattr(svc.vramask, "close") else None


def test_behind_a_pause_the_pass_has_its_width(v100, later, monkeypatch, caplog):
    assert PV.cap_rows(4096, 64)[0] == 4096                                       # in operation nothing binds
    later(38.6)
    monkeypatch.setattr(Z, "FREE_MIB", 1921.0)                                    # what the card says NOW counts, not what it said before
    with caplog.at_level("INFO"):
        rows, note, binding = PV.cap_rows(4096, 64)
    assert (rows, binding) == (4096, None), note
    assert VM._M["last"][3]["free"] == pytest.approx(1921.0)
    assert "member card 3: the figure in hand was 38." in caplog.text and "1921 MiB free, answered in" in caplog.text
    monkeypatch.setattr(VM.AskClient, "ask_now", lambda self, bdf: 1 // 0)
    assert PV.cap_rows(4096, 64)[0] == 4096 and VM._M["fresh_n"] == {3: 1}        # the same event again: nobody waits


def test_switched_off_it_is_one_page_as_before(v100, later, monkeypatch):
    monkeypatch.setenv(VM.FRESH_ENV, "0")
    later(38.6)
    rows, note, binding = PV.cap_rows(4096, 64)
    assert (rows, binding) == (64, "peer3") and "its free figure is STALE (38." in note
    time.sleep(0.05)
    assert PV.cap_rows(4096, 64)[0] == 4096                                       # (the ask of that event is the figure of the next one)


def test_a_card_that_is_full_still_binds(v100, later, monkeypatch):
    later(38.6)
    monkeypatch.setattr(Z, "FREE_MIB", 100.0)
    rows, note, binding = PV.cap_rows(4096, 64)
    assert (rows, binding) == (1664, "peer3") and "STALE" not in note and "(free 100 " in note      # as many rows as leave half of what they take free (65 and 35 of the 100 MiB); 4 096 before the pause


def test_a_member_that_does_not_answer_costs_twenty_ms_once(v100, later, monkeypatch):
    """Its serving thread hangs: one page as before, and nobody waits for it again within half a second."""
    monkeypatch.setattr(LIB.VramAsker, "_reply", lambda self, *a, **k: None)
    later(38.6)
    t = time.perf_counter()
    assert PV.nvml_free_mib(3) is None
    first = time.perf_counter() - t
    assert 0.015 <= first < 0.25
    t = time.perf_counter()
    rows, note, _b = PV.cap_rows(4096, 64)
    assert time.perf_counter() - t < 0.015 and rows == 64 and "STALE" in note


def test_in_operation_nothing_waits(v100, later, monkeypatch):
    monkeypatch.setattr(VM.AskClient, "ask_now", lambda self, bdf: 1 // 0)
    for _ in range(5):
        later(0.5)
        assert PV.nvml_free_mib(3) == pytest.approx(5000.0)
        time.sleep(0.02)


def test_who_only_looks_never_asks(v100, later, monkeypatch):
    monkeypatch.setattr(VM.AskClient, "ask_now", lambda self, bdf: 1 // 0)
    later(38.6)
    assert VM.member_free_mib(3, ask=False) is None
