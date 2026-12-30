"""formhp-v100vramask-1110: M1 VRAM-ASK -- the host gets the V100's free VRAM FRESH at the planning event,
not from board word 7 (heartbeat, up to 2 s old).

(1) the peer's asker (formhp_v100_vramask): a PATH unix socket in the shared shm dir (the NF container is on a bridge net: abstract sockets do not cross), one thread blocking in recv, a MEASUREMENT AT EVERY ASK (never kept), ``t_ns`` after the NVML call;
(2) the host's client (formhp_peer_vramask.AskClient): THE ASK IS A PENDING EVENT, NEVER A WAIT (review A2b, 12.11.): ``send`` / ``take`` never block, the planning event takes the answer
    of the EARLIER event's ask and sends its own, an event without an answer plans without a figure for the card (AskPending, named once, counted); a late / foreign / superseded answer is dropped by
    ``seq``, a cached answer (``t_ns`` before the ask) is refused; a seat's death is a refused send or, in the host's PID namespace only (``vram.pid_ns``), its pidfd;
(3) the household (formhp_vram_haus._v100_refresh / v100_free_now) and the planner (formhp_pf2b_stages.rates): the V100 free figure is the asked one, a V100 without a current
    figure gets NO stage, the static seeds (3258 / 10475) are gone;
(3b) WHO asks: the planning event's gate worker, once per V100; the booking, the price, the ledger tick and rates() take its reading and never ask;
(4) wiring: the join reply's vram.ask_sock (relative path) is mapped and reaches the client; the peer starts the asker, names a failure and goes on; import freedom of the peer module (AST).

MUTANTS (each is the module's source with ONE line changed, run through the same scenario; the scenario must fail): the peer answers from a cache, the cached answer carries an
old t_ns, no deadline (blocks until the peer answers), the planner plans on the seed / without checking the figure, an abstract socket name (red across net
namespaces), an ask in get() / in book.begin (scheduler path).
"""

from __future__ import annotations

import ast
import ctypes
import json
import importlib.util
import itertools
import logging
import os
import pathlib
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_detach as d  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402
from flliper.srt import formhp_peer_vramask as nv  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vhost  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_vramask as vm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MOE = pathlib.Path(os.path.dirname(os.path.abspath(fc.__file__)))
SRT = MOE.parent.parent
MIB = 1 << 20
_N = itertools.count(1)
#: what a scenario raises when a MUTANT breaks it (a failed assert, or a failed ``pytest.raises`` inside the scenario)
CAUGHT = (AssertionError, pytest.fail.Exception)


_DIR = {"d": ""}


def _path(stem: str = "vask-test") -> str:
    """A fresh socket path in this test's shm dir (short: sun_path holds 107 bytes)."""
    return os.path.join(_DIR["d"], f"{stem}-{next(_N)}.sock")


def _load_mutant(path: pathlib.Path, old: str, new: str):
    """The module's source with exactly ONE occurrence of ``old`` replaced by ``new``, loaded as a fresh module."""
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old, src.count(old))
    name = f"_mutant_{path.stem}_{next(_N)}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    _DIR["d"] = tempfile.mkdtemp(prefix="vk", dir="/tmp")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_FORCE_EARLY", "0")      # formhp-pf2brun-b5-2-1113: this file pins the NATURAL planning flow of the gate worker; the early three-card forced plan is pinned in test_formhp_pf2brun_b5_1113
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_V100", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_V100_VRAMASK", raising=False)
    vh.reset_for_tests()
    nv.reset_for_tests()
    fe.reset_for_tests()
    S.reset_for_tests()
    _TLS_RESET()
    from flliper.srt import formhp_pf2b_gate as _G

    _G.reset_for_tests()        # the P1 counters are per boot (and per test)
    yield
    vh.reset_for_tests()
    nv.reset_for_tests()
    fe.reset_for_tests()
    S.reset_for_tests()
    _TLS_RESET()
    shutil.rmtree(_DIR["d"], ignore_errors=True)       # the test's own mkdtemp directory (exact path)


def _TLS_RESET():
    nv.close_client_sockets()


class _Boom(BaseException):
    """Escapes every ``except Exception`` of the asker's loop: the serving thread ENDS (a dead ask end while the seat's heartbeat lives)."""


class Peer:
    """A running asker (the real module, or a mutant of it) over a controllable memory figure."""

    def __init__(self, mod=vm, delay: float = 0.0, free_mib: float = 1047.0, total_mib: float = 16144.0, extra=None, free_seq=None, silent: bool = False):
        self.state = {"free": free_mib, "total": total_mib, "delay": delay, "n": 0, "silent": silent}
        self.gone = threading.Event()                  # a SILENT seat (hung / dead) blocks here until the test is over
        self.path = _path()

        def mem():
            self.state["n"] += 1
            if free_seq:
                self.state["free"] = free_seq[min(self.state["n"], len(free_seq)) - 1]
            if self.state.get("silent"):
                self.gone.wait()
            if self.state.get("boom"):
                raise _Boom()
            if self.state["delay"]:
                time.sleep(self.state["delay"])
            return int(self.state["free"] * MIB), int(self.state["total"] * MIB)

        self.asker = mod.VramAsker(self.path, mem, extra, log=lambda m: None, rank=3, driver="580.test").start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.gone.set()
        self.asker.close()


def _ask(cli, bdf, timeout: float = 3.0):
    """TEST HELPER: send one ask and wait (bounded, in the TEST) until its answer is readable, then take it -- what the planning event does over TWO events, compressed to one."""
    import select

    cli.send(bdf)
    r, _, _ = select.select([cli._rs[bdf].sock], [], [], timeout)
    assert r, "the seat did not answer within the test's bound"
    rep = cli.take(bdf)
    assert rep is not None
    return rep


def _two_events(vmod=None):
    """TEST HELPER: the planning events of the household over TWO events: the first sends (no figure: pending), the answer arrives, the second takes it."""
    vh.v100_event_ask()
    time.sleep(0.1)
    return vh.v100_event_ask()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the peer answers with a measurement taken NOW; the host's client checks it
# ---------------------------------------------------------------------------------------------------------------------------------------------
def scenario_fresh(vmod, nmod):
    """Two asks with the card's memory changing between them: each answer carries the figure of ITS ask, measured after the ask was sent."""
    with Peer(vmod, extra=lambda: {"stage_mib": 7.0}) as p:
        cli = nmod.AskClient({"0000:14:00.0": p.path})
        t_before = time.time_ns()
        r1 = _ask(cli, "0000:14:00.0")
        p.state["free"] = 400.0
        r2 = _ask(cli, "0000:14:00.0")
    assert r1["nvml_free_mib"] == pytest.approx(1047.0) and r1["nvml_total_mib"] == pytest.approx(16144.0)
    assert r2["nvml_free_mib"] == pytest.approx(400.0), "the second answer is the NEW measurement, not the first one again"
    assert r1["t_ns"] >= t_before and r2["t_ns"] > r1["t_ns"], "t_ns is taken after the ask"
    assert 0.0 <= r2["age_ms"] < 20.0 and r1["stage_mib"] == 7.0
    assert {"seq", "t_ns", "nvml_free_mib", "nvml_total_mib", "stage_mib", "pool_live_mib", "pool_total_mib"} <= set(r2)
    assert r2["pool_live_mib"] == 0.0 and r2["pool_total_mib"] == 0.0     # no stage pool in this tree yet: 0, named in the ON line
    return r1, r2


def test_the_answer_is_a_fresh_measurement_after_the_ask():
    scenario_fresh(vm, nv)


def test_mutant_answer_from_a_cache_is_caught():
    mut = _load_mutant(MOE / "formhp_v100_vramask.py", "free_b, total_b = self.mem_fn()                  #",
                       "free_b, total_b = self.__dict__.setdefault('_c', self.mem_fn())                  #")
    with pytest.raises(CAUGHT):
        scenario_fresh(mut, nv)


def test_mutant_a_cached_reply_with_the_old_t_ns_is_refused_by_the_host():
    """The peer re-sends its first reply's time: the host sees a measurement from BEFORE its ask -> AskStale, so the household falls back instead of trusting it."""
    mut = _load_mutant(MOE / "formhp_v100_vramask.py", "            t_ns = time.time_ns()\n            self.nvml_us_max",
                       "            t_ns = self.__dict__.setdefault('_t', time.time_ns())\n            self.nvml_us_max")
    with Peer(mut) as p:
        cli = nv.AskClient({"b": p.path})
        _ask(cli, "b")                                   # the first one is genuinely fresh
        time.sleep(0.002)
        with pytest.raises(nv.AskStale):
            _ask(cli, "b")
    nv.set_client(None)
    with Peer(mut) as p:
        nv.register_ask_socks({"b": p.path})
        assert nv.connect()
        nv.free_mib("b")                                 # event 1: sends (no figure yet)
        time.sleep(0.1)
        assert nv.free_mib("b") is not None             # event 2: takes the first (fresh) answer ...
        time.sleep(0.1)
        assert nv.free_mib("b") is None and nv.stats()["stale"] == 1       # ... event 3 takes the second: the peer's old t_ns is refused


def test_a_foreign_datagram_and_a_dead_socket_are_named_not_trusted():
    cli = nv.AskClient({"b": _path()})                  # nobody listens (no socket file)
    with pytest.raises(nv.AskError, match="not delivered"):
        cli.send("b")
    with pytest.raises(nv.AskError, match="no ask socket"):
        nv.AskClient({}).send("b")
    with Peer() as p:                                   # junk to the peer is counted, the peer lives on
        import socket

        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.bind(b"")
        s.sendto(b"not json", p.path)
        s.sendto(b'{"op": "other"}', p.path)
        s.close()
        assert _ask(nv.AskClient({"b": p.path}), "b")["nvml_free_mib"] == pytest.approx(1047.0)
        assert p.asker.bad == 2


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. the ask is a PENDING EVENT: it never holds the caller (the gate worker is the ONLY worker)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def scenario_gate_worker_is_not_held(nmod, silent: bool = True):
    """Review A2b: a seat that LIVES but whose serving thread hangs (NVML stuck after an Xid) never answers. The planning event's call (take the earlier answer, send the next ask) must return AT ONCE,
    every time, with AskPending -- in a thread whose join is bounded here: a call that waits for the answer hangs it and fails the test."""
    out: dict = {"errs": [], "t": []}

    def run():
        with Peer(silent=silent) as p:
            cli = nmod.AskClient({"b": p.path})
            for _ in range(3):
                t0 = time.monotonic()
                try:
                    cli(["b"])
                    out["errs"].append(None)
                except Exception as exc:  # noqa: BLE001
                    out["errs"].append(exc)
                out["t"].append(time.monotonic() - t0)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(2.0)
    assert not t.is_alive(), "the planning event's ask holds the gate worker: it waits for the answer of a hung seat"
    assert all(isinstance(e, nmod.AskPending) for e in out["errs"]) and max(out["t"]) < 0.3, out
    return out


def test_the_planning_events_ask_never_holds_the_gate_worker_a_hung_seat_means_no_figure_for_that_event():
    scenario_gate_worker_is_not_held(nv)


def test_mutant_gate_worker_blocks_the_ask_waits_for_the_answer():
    """The mutant is the old shape: take WAITS for the answer (a loop on the socket) -- a hung seat then holds the caller."""
    mut = _load_mutant(SRT / "formhp_peer_vramask.py", "                except (BlockingIOError, InterruptedError):\n                    break",
                       "                except (BlockingIOError, InterruptedError):\n                    time.sleep(0.005)\n                    continue")
    with pytest.raises(CAUGHT):
        scenario_gate_worker_is_not_held(mut)


def scenario_the_answer_is_the_next_events_figure(nmod, delay: float = 0.3):
    """A live but slow seat (300 ms) is NOT waited for: event 1 returns pending at once; its answer is the figure of event 2 (taken, with the seat's answer delay and the figure's age)."""
    with Peer(delay=delay) as p:
        cli = nmod.AskClient({"b": p.path})
        t0 = time.monotonic()
        with pytest.raises(nmod.AskPending):
            cli(["b"])
        assert time.monotonic() - t0 < 0.2
        time.sleep(delay + 0.2)
        out = cli(["b"])                                  # the answer of the ask of event 1; event 2's ask is on its way
        assert out["b"][0] == pytest.approx(1047.0)
        assert cli._pend["b"][0] == 2                     # the new outstanding ask
    return out


def test_a_live_but_slow_seat_answers_for_the_next_event_nobody_waits_for_it():
    scenario_the_answer_is_the_next_events_figure(nv)


def test_mutant_the_answer_of_the_earlier_ask_is_not_taken_at_the_next_event():
    mut = _load_mutant(SRT / "formhp_peer_vramask.py", "            if rep is None:\n                raise AskPending(", "            if True:\n                raise AskPending(")
    with pytest.raises(CAUGHT + (mut.AskPending,)):
        scenario_the_answer_is_the_next_events_figure(mut)


def _dead_seat_run(nmod, kill):
    """A SILENT seat's PROCESS exits (``kill``): the next event's call raises AskLate through the seat's pidfd (the seat's pid is in OUR pid namespace here: this is its own child). Nothing waits; the
    call returns at once (a hang fails the test through the bounded join)."""
    out: dict = {}

    def run():
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            with Peer(silent=True) as p:
                cli = nmod.AskClient({"b": p.path}, pids={"b": child.pid})
                try:
                    cli(["b"])                              # event 1: sends; nobody dead yet
                except Exception as exc:  # noqa: BLE001
                    out["first"] = exc
                kill(p, child)
                t0 = time.monotonic()
                try:
                    cli(["b"])
                    out["err"] = None
                except Exception as exc:  # noqa: BLE001
                    out["err"] = exc
                out["elapsed"] = time.monotonic() - t0
        finally:
            child.kill()
            child.wait()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(3.0)
    assert not t.is_alive(), "the call of a dead seat hangs"
    assert isinstance(out["first"], nmod.AskPending) and isinstance(out["err"], nmod.AskLate) and out["elapsed"] < 0.5, out
    return out


def _kill_process(p, child):
    child.kill()
    child.wait()


def _close_socket_file(p, child):
    os.unlink(p.path)


def test_a_seat_that_exits_is_seen_through_its_pidfd_at_the_next_event():
    assert "process exit" in str(_dead_seat_run(nv, _kill_process)["err"])


def test_mutant_without_the_pidfd_a_dead_seat_process_stays_pending_forever():
    mut = _load_mutant(SRT / "formhp_peer_vramask.py", "self._pidfd[bdf] = _pidfd_open(int(pid))", "raise OSError('mutant: no pidfd')")
    with pytest.raises(CAUGHT):
        _dead_seat_run(mut, _kill_process)


def test_a_seat_that_closes_its_socket_makes_the_next_send_fail_named():
    out: dict = {}
    with Peer(silent=True) as p:
        cli = nv.AskClient({"b": p.path})
        with pytest.raises(nv.AskPending):
            cli(["b"])
        _close_socket_file(p, None)
        with pytest.raises(nv.AskError, match="not delivered") as ei:
            cli(["b"])
        assert not isinstance(ei.value, nv.AskPending)


def test_a_superseded_ask_is_dropped_by_seq_only_the_latest_answer_counts():
    with Peer(free_seq=[1047.0, 555.0]) as p:
        cli = nv.AskClient({"b": p.path})
        cli.send("b")                                   # seq 1 (answered 1047) ...
        cli.send("b")                                   # ... superseded by seq 2 (answered 555)
        import select

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and p.state["n"] < 2:
            time.sleep(0.01)
        time.sleep(0.1)
        rep = cli.take("b")
        assert rep is not None and rep["nvml_free_mib"] == pytest.approx(555.0), "the answer of seq 1 must not be taken for the answer of seq 2"


def test_the_pid_of_a_seat_in_another_pid_namespace_opens_no_pidfd_and_is_named_once(caplog):
    me = os.stat("/proc/self/ns/pid").st_ino
    with caplog.at_level(logging.WARNING):
        nv.register_ask_socks({"a": "/x/a.sock", "b": "/x/b.sock", "c": "/x/c.sock"}, pids={"a": 11, "b": 22, "c": 33}, pid_ns={"a": me, "b": me + 1})
        nv.register_ask_socks({"c": "/x/c.sock"}, pids={"c": 33}, pid_ns={})
    assert nv._S["pids"] == {"a": 11}, nv._S["pids"]          # the seat in OUR namespace keeps its pid; another namespace's / an unreported one does not
    msgs = [r.getMessage() for r in caplog.records if "PID namespace" in r.getMessage()]
    assert len(msgs) == 2 and any("seat of b" in m and f"inode {me + 1}" in m for m in msgs) and any("seat of c" in m and "not reported" in m for m in msgs), msgs
    assert all("NO pidfd is opened" in m for m in msgs)


def test_mutant_a_pid_of_another_namespace_is_registered_anyway_is_caught():
    mut = _load_mutant(SRT / "formhp_peer_vramask.py", "        if mine and theirs and theirs == mine:", "        if True:")
    me = os.stat("/proc/self/ns/pid").st_ino
    mut.reset_for_tests()
    mut.register_ask_socks({"b": "/x/b.sock"}, pids={"b": 22}, pid_ns={"b": me + 1})
    with pytest.raises(CAUGHT):
        assert mut._S["pids"] == {}


def test_the_seats_join_reply_carries_its_pid_namespace_inode():
    src = (MOE / "formhp_v100_peer.py").read_text()
    assert 'self.reply["vram"]["pid_ns"] = int(os.stat("/proc/self/ns/pid").st_ino)' in src
    hsrc = (MOE / "formhp_v100_host.py").read_text()
    assert '{b: int(v.get("pid_ns") or 0) for b, v in _vr.items()}' in hsrc


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. the peer module: one blocking thread, no poll, wire names, NVML by ctypes, import freedom
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_peer_thread_blocks_in_recv_and_close_ends_it():
    p = Peer()
    th = p.asker._th
    assert th.is_alive() and th.name == "v100peer-vramask-3" and th.daemon
    src = (MOE / "formhp_v100_vramask.py").read_text()
    assert "sleep(" not in src and ".wait(" not in src and "recvfrom(" in src, "no tick, no poll: the thread blocks in recv"
    p.asker.close()
    assert not th.is_alive()


def test_socket_path_is_per_boot_and_rank_fits_and_the_join_reply_carries_it_relative():
    p = vm.sock_path("/dev/shm/flliper-formhp", "4711-1731200000123456789", 3)
    assert p.startswith("/dev/shm/flliper-formhp/vask-") and p.endswith("-r3.sock") and len(p) < vm.SUN_PATH_MAX
    assert p != vm.sock_path("/dev/shm/flliper-formhp", "4711-1731200000123456790", 3) and p != vm.sock_path("/dev/shm/flliper-formhp", "4711-1731200000123456789", 4)
    assert vm.wire_path(p, "/dev/shm/flliper-formhp") == os.path.basename(p) and vm.wire_path(p, "/dev/shm/flliper-formhp/") == os.path.basename(p)
    assert vm.wire_path("/elsewhere/x.sock", "/dev/shm/flliper-formhp") == "/elsewhere/x.sock"
    with pytest.raises(ValueError, match="sun_path"):
        vm.sock_path("/" + "d" * 120, "b", 3)
    assert not hasattr(vm, "sock_name") and not hasattr(vm, "wire_name")   # no abstract name any more


def test_the_socket_is_a_path_file_mode_0666_and_goes_away_with_the_peer():
    p = Peer()
    st = os.lstat(p.path)
    assert stat.S_ISSOCK(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o666, oct(st.st_mode)
    cli = nv.AskClient({"b": p.path})
    _ask(cli, "b")
    mine = cli._rs["b"].path                                    # the host's reply socket: a path file of ours in the SAME directory, mode 0666
    assert os.path.dirname(mine) == os.path.dirname(p.path) and os.path.basename(mine).startswith(f"vc-{os.getpid()}-") and stat.S_IMODE(os.lstat(mine).st_mode) == 0o666
    p.asker.close()
    assert not os.path.exists(p.path), "the peer removes its own socket file"
    cli.close()
    assert not os.path.exists(mine), "the reply socket file goes with its socket"


def test_a_client_that_goes_away_leaves_no_reply_socket_file_behind():
    with Peer() as p:
        cli = nv.AskClient({"b": p.path})
        _ask(cli, "b")
        mine = cli._rs["b"].path
        assert os.path.exists(mine)
        del cli
        import gc

        gc.collect()
        assert not os.path.exists(mine)


def test_claim_path_removes_only_a_dead_socket_of_exactly_that_path():
    keep = _path("vask-other")
    other = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    other.bind(keep)                                            # a LIVE neighbour: never touched
    mine = _path("vask-mine")
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    dead.bind(mine)
    dead.close()                                                # a socket file nobody listens on (a crashed earlier peer)
    assert os.path.exists(mine) and vm.claim_path(mine) is True and not os.path.exists(mine)
    assert os.path.exists(keep), "no pattern: the sibling is untouched"
    assert vm.claim_path(mine) is True                          # absent: nothing to do
    with pytest.raises(OSError, match="live listener"):
        vm.claim_path(keep)
    assert os.path.exists(keep)
    plain = _path("vask-file")
    open(plain, "w").write("not a socket")
    with pytest.raises(OSError, match="not a socket"):
        vm.claim_path(plain)
    assert open(plain).read() == "not a socket"
    other.close()
    # a restarted peer of the same boot and rank takes over the dead path through VramAsker itself
    a = vm.VramAsker(mine, lambda: (MIB, MIB), rank=3)
    a.sock.close()                                              # dies without unlinking
    b = vm.VramAsker(mine, lambda: (5 * MIB, 5 * MIB), rank=3).start()
    try:
        assert _ask(nv.AskClient({"b": mine}), "b")["nvml_free_mib"] == pytest.approx(5.0)
    finally:
        b.close()
    c = vm.VramAsker(mine, lambda: (MIB, MIB), rank=3)
    with pytest.raises(OSError, match="live listener"):
        vm.VramAsker(mine, lambda: (MIB, MIB), rank=3)         # two live peers of one boot and rank: refused by name
    c.close()


def test_nvml_by_pci_bus_id_through_a_fake_580_library():
    calls = []

    class Fn:
        def __init__(self, name, fn):
            self.name, self.fn = name, fn

        def __call__(self, *a):
            calls.append(self.name)
            return self.fn(*a)

    def by_bus(bdf, ref):
        assert bdf == b"0000:14:00.0"
        ref._obj.value = 0x1234
        return 0

    def meminfo(h, ref):
        assert h.value == 0x1234
        m = ref._obj
        m.total, m.free, m.used = 16144 * MIB, 1047 * MIB, 15097 * MIB
        return 0

    def drv(buf, n):
        buf.value = b"580.126.09"
        return 0

    lib = type("Lib", (), {})()
    lib.nvmlInit_v2 = Fn("init", lambda: 0)
    lib.nvmlSystemGetDriverVersion = Fn("drv", drv)
    lib.nvmlDeviceGetHandleByPciBusId_v2 = Fn("bus", by_bus)
    lib.nvmlDeviceGetMemoryInfo = Fn("mem", meminfo)
    m = vm.NvmlMem("0000:14:00.0", lib=lib)
    assert m.memory() == (1047 * MIB, 16144 * MIB) and calls == ["init", "drv", "bus", "mem"] and m.driver == "580.126.09"
    lib.nvmlSystemGetDriverVersion = Fn("drv", lambda b, n: 3)
    assert vm.NvmlMem("0000:14:00.0", lib=lib).driver == "unknown"          # named, not fatal
    lib.nvmlDeviceGetHandleByPciBusId_v2 = Fn("bus", lambda b, r: 6)
    with pytest.raises(OSError, match="NVML error 6"):
        vm.NvmlMem("0000:14:00.0", lib=lib)
    assert ctypes.sizeof(vm.NvmlMem._Mem) == 24


def _flliper_imports(src: str):
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "flliper":
            bad.append(node.lineno)
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "flliper" for a in node.names):
            bad.append(node.lineno)
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__"):
            bad.append(node.lineno)
    return bad


def test_the_peer_module_is_free_of_flliper_and_the_mutant_import_is_found():
    src = (MOE / "formhp_v100_vramask.py").read_text()
    assert _flliper_imports(src) == []
    assert _flliper_imports(src.replace("import threading\n", "import threading\nfrom flliper.srt import feature_effect\n", 1))
    assert _flliper_imports(src.replace("def on() -> bool:", "def on() -> bool:\n    import flliper.srt.environ", 1))
    # the peer file loads it by path, like every module of the peer
    peer = (MOE / "formhp_v100_peer.py").read_text()
    assert "import formhp_v100_vramask as lib" in peer and 'os.path.join(HERE, "formhp_v100_vramask.py")' not in peer      # Ein Code: a normal import, no path load


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. the peer's wiring (V100Peer._start_vramask): ask_sock in the join reply, a failure named, the switch
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_vramask", str(MOE / "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


class _Stub:
    def __init__(self, vp):
        self.v, self.rank, self.bdf = {"boot_id": "4711-1731200000123456789"}, 3, "0000:14:00.0"
        self.shm_dir = _DIR["d"]
        open(vp.reply_path(self.shm_dir, 3), "w").write("{}")          # the peer has written its reply file in its shm dir by then (A2 checks it is there)
        self.reply = {"vram": {"plan_mib": 5000, "free_mib": 900, "total_mib": 16144}}
        self.vramask = "unset"
        self.vp = vp


def test_peer_starts_the_asker_puts_ask_sock_in_the_join_reply_and_reports_the_stage_mib(monkeypatch, capsys):
    vp = _peer_mod()
    from flliper.srt.layers.moe import formhp_v100_vramask as lib
    monkeypatch.setattr(lib, "NvmlMem", lambda bdf: type("M", (), {"memory": staticmethod(lambda: (1047 * MIB, 16144 * MIB)), "driver": "580.126.09"})())
    vp.set_stage_mib(321)
    st = _Stub(vp)
    vp.V100Peer._start_vramask(st)
    try:
        rel = st.reply["vram"]["ask_sock"]
        assert rel == os.path.basename(lib.sock_path(_DIR["d"], st.v["boot_id"], 3)) and "/" not in rel and st.vramask is not None, rel
        assert st.reply["vram"]["nvml_driver"] == "580.126.09"
        path = os.path.join(_DIR["d"], rel)                      # the host maps the relative name into its view of the shm dir
        r = _ask(nv.AskClient({"b": path}), "b")
        assert r["nvml_free_mib"] == pytest.approx(1047.0) and r["stage_mib"] == 321.0 and r["driver"] == "580.126.09"
        out = capsys.readouterr().out
        assert "FORMHP-V100-VRAMASK ON rank 3" in out and "PATH socket" in out and path in out and "driver=580.126.09" in out
    finally:
        st.vramask.close()
        vp._VRAM_STATE["stage_mib"] = 0
    src = (MOE / "formhp_v100_peer.py").read_text()
    i = src.index("    def close(self, state: int, reason: str, code: int = 0)")
    assert "self.vramask.close()" in src[i:i + 2500] and "self._start_vramask()" in src


def test_peer_whose_nvml_does_not_start_is_named_has_no_ask_sock_and_serves_on(monkeypatch, capsys):
    vp = _peer_mod()
    from flliper.srt.layers.moe import formhp_v100_vramask as lib

    def boom(bdf):
        raise OSError("libnvidia-ml.so.1: cannot open shared object file")

    monkeypatch.setattr(lib, "NvmlMem", boom)
    st = _Stub(vp)
    vp.V100Peer._start_vramask(st)
    assert st.vramask is None and "ask_sock" not in st.reply["vram"]
    out = capsys.readouterr().out
    assert "FORMHP-V100-VRAMASK NOT AVAILABLE rank 3" in out and "board word 7" in out


def test_the_peer_without_the_env_binds_in_the_dir_of_its_handshake_and_reply(monkeypatch, capsys):
    """The V100 peers carry no FLLIPER_FORMHP_SHM_DIR: the ask socket goes where the peer's other shm files are -- its --shm-dir (handshake_path / reply_path / V100Peer.shm_dir)."""
    vp = _peer_mod()
    monkeypatch.delenv("FLLIPER_FORMHP_SHM_DIR", raising=False)
    lib = vm      # S2: the peer imports formhp_v100_vramask normally (no load_vramask_lib twin) -- the one module instance
    monkeypatch.setattr(lib, "NvmlMem", lambda bdf: type("M", (), {"memory": staticmethod(lambda: (MIB, MIB)), "driver": "580.126.09"})())
    st = _Stub(vp)
    vp.V100Peer._start_vramask(st)
    try:
        bound = os.path.join(_DIR["d"], st.reply["vram"]["ask_sock"])
        assert os.path.dirname(bound) == os.path.dirname(vp.reply_path(st.shm_dir, 3)) == os.path.dirname(vp.handshake_path(st.shm_dir, 3)) == _DIR["d"]
        assert stat.S_ISSOCK(os.lstat(bound).st_mode)
        assert "ROT" not in capsys.readouterr().out
    finally:
        st.vramask.close()
    src = (MOE / "formhp_v100_peer.py").read_text()
    assert "lib.sock_path(self.shm_dir," in src and "V100Peer(hs, shm_dir," in src and "handshake_path(shm_dir, rank)" in src and 'ap.add_argument("--shm-dir", required=True' in src
    i = src.index("    def _start_vramask(self)")
    assert "FLLIPER_FORMHP_SHM_DIR\"" in src[i:i + 4000] and "environ.get(\"FLLIPER_FORMHP_SHM_DIR\"" in src[i:i + 4000]   # read only to compare, never as the directory


def test_mutant_the_peer_binds_in_the_default_dev_shm_is_caught(monkeypatch):
    mut_src = (MOE / "formhp_v100_peer.py").read_text()
    old = "path = lib.sock_path(self.shm_dir, self.v[\"boot_id\"], self.rank)"
    assert mut_src.count(old) == 1
    spec = importlib.util.spec_from_loader("peer_mutant_devshm", loader=None)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    m.__file__ = str(MOE / "formhp_v100_peer.py")
    exec(compile(mut_src.replace(old, "path = lib.sock_path(\"/dev/shm\", self.v[\"boot_id\"], self.rank)"), m.__file__, "exec"), m.__dict__)
    monkeypatch.delenv("FLLIPER_FORMHP_SHM_DIR", raising=False)
    lib = vm      # S2: the one module instance the peer imports
    monkeypatch.setattr(lib, "NvmlMem", lambda bdf: type("M", (), {"memory": staticmethod(lambda: (MIB, MIB)), "driver": "580.126.09"})())
    st = _Stub(m)
    m.V100Peer._start_vramask(st)
    try:
        assert st.vramask is not None
        assert os.path.dirname(st.vramask.path) != os.path.dirname(m.reply_path(st.shm_dir, 3)), "the mutant's socket is NOT where the handshake is (the test must see that)"
    finally:
        if st.vramask is not None:
            st.vramask.close()


def test_a_peer_with_the_env_and_a_different_shm_dir_says_so_in_a_red_line(monkeypatch, capsys):
    vp = _peer_mod()
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", "/dev/shm")
    lib = vm      # S2: the peer imports formhp_v100_vramask normally (no load_vramask_lib twin) -- the one module instance
    monkeypatch.setattr(lib, "NvmlMem", lambda bdf: type("M", (), {"memory": staticmethod(lambda: (MIB, MIB)), "driver": "580.126.09"})())
    st = _Stub(vp)
    vp.V100Peer._start_vramask(st)
    try:
        out = capsys.readouterr().out
        assert "FORMHP-V100-VRAMASK ROT rank 3" in out and "differs from its --shm-dir" in out and os.path.dirname(st.vramask.path) == _DIR["d"]
    finally:
        st.vramask.close()


def test_the_peer_names_the_shm_dir_on_its_on_line_and_checks_the_handshake_dir_and_the_reply_file(monkeypatch, capsys):
    vp = _peer_mod()
    monkeypatch.delenv("FLLIPER_FORMHP_SHM_DIR", raising=False)
    lib = vm      # S2: the peer imports formhp_v100_vramask normally (no load_vramask_lib twin) -- the one module instance
    monkeypatch.setattr(lib, "NvmlMem", lambda bdf: type("M", (), {"memory": staticmethod(lambda: (MIB, MIB)), "driver": "580.126.09"})())
    st = _Stub(vp)
    vp.V100Peer._start_vramask(st)
    try:
        out = capsys.readouterr().out
        assert f"shm_dir={_DIR['d']};" in out and "ROT" not in out
    finally:
        st.vramask.close()
    # RED: the handshake file is not in --shm-dir (a start script that points the two at different places)
    st = _Stub(vp)
    monkeypatch.setattr(vp, "handshake_path", lambda shm_dir, rank: "/elsewhere/formhp-v100-handshake-r3.json")
    vp.V100Peer._start_vramask(st)
    try:
        out = capsys.readouterr().out
        assert "FORMHP-V100-VRAMASK ROT rank 3: dirname(handshake_path)='/elsewhere'" in out
    finally:
        st.vramask.close()
    monkeypatch.undo()
    # RED: the peer's reply file is not in --shm-dir either
    vp2 = _peer_mod()
    lib2 = vm      # S2: the one module instance the peer imports
    monkeypatch.setattr(lib2, "NvmlMem", lambda bdf: type("M", (), {"memory": staticmethod(lambda: (MIB, MIB)), "driver": "580.126.09"})())
    st = _Stub(vp2)
    os.unlink(vp2.reply_path(st.shm_dir, 3))                   # the exact file this stub created
    vp2.V100Peer._start_vramask(st)
    try:
        assert "FORMHP-V100-VRAMASK ROT rank 3" in capsys.readouterr().out
    finally:
        st.vramask.close()


def _raw_ask_from_elsewhere(peer_path: str, reply_name: str, from_dir: str):
    """Send an ask whose SENDER address is in ``from_dir`` (not where the answer should go) naming ``reply_name``; returns (what the named reply socket got, what the sender got)."""
    recv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    recv.bind(os.path.join(os.path.dirname(peer_path), reply_name))
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sender.bind(os.path.join(from_dir, "sender-view.sock"))
    got_named = got_sender = None
    try:
        sender.sendto(json.dumps({"op": "ask", "seq": 7, "reply": reply_name}).encode(), peer_path)
        recv.settimeout(1.0)
        try:
            got_named = json.loads(recv.recv(2048))
        except socket.timeout:
            pass
        sender.settimeout(0.2)
        try:
            got_sender = sender.recv(2048)
        except socket.timeout:
            pass
    finally:
        recv.close()
        sender.close()
    return got_named, got_sender


def scenario_reply_goes_to_the_name_in_the_peers_own_dir(vmod):
    other = tempfile.mkdtemp(prefix="vo", dir="/tmp")             # the asker's view of the directory is another path (another mount point)
    try:
        with Peer(vmod, free_mib=1047.0) as p:
            named, from_sender = _raw_ask_from_elsewhere(p.path, "vc-1-2-3.sock", other)
        assert named is not None and named["seq"] == 7 and named["nvml_free_mib"] == pytest.approx(1047.0), "the answer goes to the NAME in the peer's own shm dir"
        assert from_sender is None, "... not to the address recvfrom reports"
    finally:
        shutil.rmtree(other, ignore_errors=True)


def test_the_peer_answers_to_the_reply_name_in_its_own_dir_not_to_the_address_it_got():
    scenario_reply_goes_to_the_name_in_the_peers_own_dir(vm)
    with Peer() as p:                                              # a reply name that is not a plain reply-socket name is refused (no path tricks), counted
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.bind(b"")
        for bad in ("../x.sock", "/tmp/x.sock", "vc-1-2-3.sock/../../y", "other.sock"):
            s.sendto(json.dumps({"op": "ask", "seq": 1, "reply": bad}).encode(), p.path)
        s.close()
        time.sleep(0.2)
        assert p.asker.bad == 4 and p.asker.answered == 0


def test_mutant_the_peer_answers_to_the_address_recvfrom_reports_is_caught():
    mut = _load_mutant(MOE / "formhp_v100_vramask.py", "                addr = os.path.join(os.path.dirname(self.path), str(rname))", "                pass")
    with pytest.raises(CAUGHT):
        scenario_reply_goes_to_the_name_in_the_peers_own_dir(mut)


MOUNT_CHILD = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("nvml_child", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules["nvml_child"] = m; spec.loader.exec_module(m)
view = sys.argv[2]
import select, time
try:
    c = m.AskClient({"b": view + "/" + sys.argv[3]}, reply_dir=view)
    c.send("b")
    ready, _, _ = select.select([c._rs["b"].sock], [], [], 5.0)
    r = c.take("b") if ready else None
    print("OK", r["nvml_free_mib"])
except Exception as exc:
    print("FAIL", type(exc).__name__, exc)
"""


def _unshare_mount_ok() -> bool:
    d1, d2 = tempfile.mkdtemp(prefix="vm", dir="/tmp"), tempfile.mkdtemp(prefix="vm", dir="/tmp")
    try:
        return subprocess.run(["unshare", "-Urm", "sh", "-c", f"mount --bind {d1} {d2}"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        shutil.rmtree(d1, ignore_errors=True)
        shutil.rmtree(d2, ignore_errors=True)


MOUNT = pytest.mark.skipif(not _unshare_mount_ok(), reason="unshare -Urm with a bind mount is not available here")


def _ask_through_a_second_view(vmod):
    """The asker sees the shm dir under ANOTHER path (a bind mount in its own mount namespace, as the container sees the host's directory); the peer only knows the real path."""
    view = tempfile.mkdtemp(prefix="vw", dir="/tmp")
    try:
        with Peer(vmod, free_mib=1047.0) as p:
            cmd = f"mount --bind {_DIR['d']} {view} && {sys.executable} -I -c '{MOUNT_CHILD}' {SRT / 'formhp_peer_vramask.py'} {view} {os.path.basename(p.path)}"
            r = subprocess.run(["unshare", "-Urm", "sh", "-c", cmd], capture_output=True, text=True, timeout=60)
            return (r.stdout.strip().splitlines() or [r.stderr.strip()[-300:]])[-1]
    finally:
        shutil.rmtree(view, ignore_errors=True)


@MOUNT
def test_two_views_of_the_shm_dir_the_answer_finds_the_asker_whatever_path_it_has():
    assert _ask_through_a_second_view(vm) == "OK 1047.0"


@MOUNT
def test_mutant_answering_to_the_recvfrom_address_fails_with_two_views():
    mut = _load_mutant(MOE / "formhp_v100_vramask.py", "                addr = os.path.join(os.path.dirname(self.path), str(rname))", "                pass")
    assert _ask_through_a_second_view(mut).startswith("FAIL")


def _mk_sock(path, live):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    s.bind(path)
    if not live:
        s.close()
        return None
    return s


def _sweep_setup():
    d = _DIR["d"]
    names = {
        "dead_vc": f"{d}/vc-11-22-33.sock", "dead_vask_r3": f"{d}/vask-0123456789ab-r3.sock", "dead_vask_r3_other_boot": f"{d}/vask-ffffffffffff-r3.sock",
        "dead_vask_r4": f"{d}/vask-0123456789ab-r4.sock", "live_vc": f"{d}/vc-44-55-66.sock", "live_vask_r3": f"{d}/vask-aaaaaaaaaaaa-r3.sock",
        "dead_wrong_name": f"{d}/vc-evil.sock", "dead_vask_short": f"{d}/vask-0123456789a-r3.sock", "dead_other_sock": f"{d}/formhp-something.sock",
    }
    live = []
    for k, pth in names.items():
        sk = _mk_sock(pth, live=k.startswith("live_"))
        if sk is not None:
            live.append(sk)
    regular = f"{d}/vc-77-88-99.sock"
    open(regular, "w").write("x")                                  # a regular file with a matching NAME: not a socket
    os.mkdir(f"{d}/vc-1-1-1.sock.d")                               # a directory
    return names, regular, live


def test_the_peer_sweeps_exactly_its_own_dead_sockets_at_start(caplog, capsys):
    names, regular, live = _sweep_setup()
    try:
        removed = vm.sweep_dead_sockets(_DIR["d"], __import__("re").compile(vm.VASK_RE % 3), log=print)
        assert sorted(removed) == sorted([names["dead_vask_r3"], names["dead_vask_r3_other_boot"]])
        out = capsys.readouterr().out
        assert names["dead_vask_r3"] in out and "connect refused" in out
        for k, pth in names.items():
            assert os.path.exists(pth) == (k not in ("dead_vask_r3", "dead_vask_r3_other_boot")), k      # everything else untouched: other rank, live, bad names, other sockets
        assert os.path.exists(regular) and os.path.isdir(f"{_DIR['d']}/vc-1-1-1.sock.d")
    finally:
        for sk in live:
            sk.close()


def test_the_host_sweeps_exactly_its_dead_reply_sockets_at_connect(caplog):
    names, regular, live = _sweep_setup()
    try:
        nv.register_ask_socks({"b": f"{_DIR['d']}/vask-aaaaaaaaaaaa-r3.sock"})
        with caplog.at_level(logging.INFO):
            removed = nv.sweep_reply_sockets()
        assert removed == [names["dead_vc"]]
        assert any(names["dead_vc"] in r.getMessage() and "connect refused" in r.getMessage() for r in caplog.records)
        for k, pth in names.items():
            assert os.path.exists(pth) == (k != "dead_vc"), k
        assert os.path.exists(regular)                             # a regular file called vc-...: not a socket, not touched
    finally:
        for sk in live:
            sk.close()


def test_mutant_a_sweep_by_name_pattern_only_removes_live_and_foreign_sockets_and_is_caught():
    mut = _load_mutant(MOE / "formhp_v100_vramask.py", "            probe.connect(e.path)\n        except ConnectionRefusedError:", "            pass\n            raise ConnectionRefusedError()\n        except ConnectionRefusedError:")
    names, regular, live = _sweep_setup()
    try:
        removed = mut.sweep_dead_sockets(_DIR["d"], __import__("re").compile(vm.VASK_RE % 3))
        assert names["live_vask_r3"] in removed, "the mutant (no probe) removes a LIVE socket"
        assert names["live_vask_r3"] not in vm.sweep_dead_sockets(_DIR["d"], __import__("re").compile(vm.VASK_RE % 3)), "the real sweep never does"
    finally:
        for sk in live:
            sk.close()


def test_the_peer_start_runs_the_sweep_before_it_binds():
    src = (MOE / "formhp_v100_peer.py").read_text()
    i = src.index("    def _start_vramask(self)")
    seg = src[i:i + 6000]
    assert seg.index("sweep_dead_sockets") < seg.index("lib.sock_path(self.shm_dir"), "the sweep (an exact list) comes before the bind"
    assert "glob" not in seg and "rmtree" not in seg


def test_a_peer_on_another_driver_than_580_says_so(monkeypatch, capsys):
    vp = _peer_mod()
    from flliper.srt.layers.moe import formhp_v100_vramask as lib
    monkeypatch.setattr(lib, "NvmlMem", lambda bdf: type("M", (), {"memory": staticmethod(lambda: (MIB, MIB)), "driver": "595.58.03"})())
    st = _Stub(vp)
    vp.V100Peer._start_vramask(st)
    try:
        assert "driver '595.58.03'" in capsys.readouterr().out
    finally:
        st.vramask.close()


def test_switch_off_opens_no_socket(monkeypatch, capsys):
    vp = _peer_mod()
    monkeypatch.setenv("FLLIPER_FORMHP_V100_VRAMASK", "0")
    st = _Stub(vp)
    vp.V100Peer._start_vramask(st)
    assert st.vramask is None and "ask_sock" not in st.reply["vram"] and "FORMHP-V100-VRAMASK OFF" in capsys.readouterr().out
    assert nv.ask_switch_on() is False
    nv.register_ask_socks({"b": "/x/y.sock"})
    assert nv.connect() is False and "FLLIPER_FORMHP_V100_VRAMASK=0" in nv._S["err"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. the household: the asked figure, the fallback, naming, counting, the FEATURE-EFFECT line, the waiting thread
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Word:
    """The host's view of a V100 slot: (word 7, heartbeat ns)."""

    def __init__(self, free=5000, swap=512, stage=0):
        from flliper.srt.layers.moe import formhp_v100_peer as P

        self.word, self.beat = P.pack_vram(free, swap, stage, 1), time.monotonic_ns()

    def __call__(self):
        return self.word, self.beat


def _fs(readings):
    """{card: V100Reading | None} -> {card: (free, src) | None}"""
    return {c: (None if r is None else (r.free, r.src)) for c, r in readings.items()}


def _bind(p: Peer, bdf="0000:14:00.0") -> None:
    nv.register_ask_socks({bdf: p.path}, {bdf: "580.test"})
    assert nv.connect() is True


def test_household_free_is_the_asked_figure_of_the_event_before_a_foreign_allocation_is_seen_two_events_later_and_the_word_is_not_used(caplog):
    with Peer(free_mib=9000.0) as p:
        src = _Word(free=5000)                                                 # the heartbeat is fresh and its word says 5000: it must NOT win
        vh.register_v100(3, src, total_mib=16144.0, bdf="0000:14:00.0")
        with caplog.at_level(logging.INFO):
            _bind(p)
        assert any("FORMHP-V100-VRAMASK ON (host)" in r.getMessage() and "PENDING EVENT, never a wait" in r.getMessage() and "driver 0000:14:00.0=580.test" in r.getMessage()
                   and "PATH sockets" in r.getMessage() for r in caplog.records)
        assert _fs(vh.v100_event_ask()) == {3: None}                               # event 1: ONE ask sent, no figure yet: this event plans without one
        assert vh.v100_free_now(3) is None
        time.sleep(0.1)
        p.state["free"] = 2000.0                                               # a foreign allocation after the ask of event 1 was answered ...
        assert _fs(vh.v100_event_ask()) == {3: (9000.0, "nvml")}                    # event 2 takes the answer of event 1's ask (and sends its own)
        h = vh.get(3)
        assert h.snapshot.free_mib == 9000.0 and h.v100["free_src"] == "nvml" and 0.0 <= h.v100["free_age_ms"] < 5000.0
        assert vh.get(3).snapshot.free_mib == 9000.0                           # ... nobody asks between events
        time.sleep(0.1)
        assert _fs(vh.v100_event_ask()) == {3: (2000.0, "nvml")}                    # event 3 sees what event 2's ask measured
        assert vh.v100_free_now(3) == (2000.0, "nvml") and p.state["n"] >= 2
        assert nv.stats()["answered"] == 2 and nv.stats()["pending"] == 1 and nv.stats()["late"] == 0 and nv.stats()["fallback_word7"] == 1   # only event 1 had no figure


def test_the_event_reading_expires_and_a_failed_event_does_not_leave_the_old_one_standing():
    with Peer(free_mib=9000.0) as p:
        src = _Word(free=5000)
        vh.register_v100(3, src, total_mib=16144.0, bdf="0000:14:00.0")
        _bind(p)
        _two_events()
        assert vh.v100_free_now(3) == (9000.0, "nvml")
        vh._V100[3]["event"]["mono_ns"] -= int(11e9)                           # older than V100_EVENT_READING_MAX_S: no current figure (the fresh heartbeat's word is NOT one)
        assert vh.v100_free_now(3) is None and vh.get(3).v100["free_age_ms"] < 2000.0   # the heartbeat age still stands on the household's own line
        time.sleep(0.1)
        vh.v100_event_ask()                                                    # takes the answer of the ask the previous event sent: current again
        assert vh.v100_free_now(3) == (9000.0, "nvml")
        p.state["silent"] = True; src.beat = time.monotonic_ns() - int(5e9)   # the seat falls silent AND its heartbeat is gone
        time.sleep(0.1)
        vh.v100_event_ask()                                                    # this event still takes the answer of the ask before (answered) ...
        time.sleep(0.1)
        vh.v100_event_ask()                                                    # ... the NEXT one has no answer (the silent seat never answered): the earlier reading must not stand in for it
        assert vh.v100_free_now(3) is None and "event" not in vh._V100[3]


def test_an_end_in_front_of_a_full_queue_comes_through():
    """In a set of 575 files on a loaded box this file stood for 40 minutes in ``close``, whose word to its own thread waited for room among the asks nobody had read."""
    p, cli = Peer(silent=True), socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    cli.setblocking(False)
    try:
        with pytest.raises(BlockingIOError):
            for _ in range(100000):
                cli.sendto(b'{"op": "ask", "seq": 1, "reply": "vc-1-1-1.sock"}', p.path)     # (the thread takes the first one and stands in the measurement)
        done = threading.Thread(target=p.asker.close, daemon=True)
        done.start()
        done.join(5.0)
        assert not done.is_alive(), "the end waits for room in the queue"
    finally:
        p.gone.set()
        cli.close()


def test_a_seat_that_never_answers_gives_no_figure_named_counted_and_the_gate_worker_is_never_held(caplog):
    with Peer(silent=True, free_mib=9000.0) as p:
        src = _Word(free=5000)
        src.beat = time.monotonic_ns() - int(5e9)                               # dead: silent AND no heartbeat
        vh.register_v100(3, src, total_mib=16144.0, bdf="0000:14:00.0")
        _bind(p)
        with caplog.at_level(logging.WARNING):
            t0 = time.monotonic()
            r = vh.v100_event_ask()
            dt = time.monotonic() - t0
        assert dt < 0.5, f"the event waited {dt * 1e3:.0f} ms"                # ONE ask SENT, nothing waited for
        h = vh.get(3)
        assert _fs(r) == {3: None} and h.snapshot.free_mib == 0.0 and h.v100["free_src"] == "none"     # the household still measures the word for its OWN lines; planning gets nothing
        named = [r.getMessage() for r in caplog.records if "no answer of 0000:14:00.0 to the ask of an earlier event" in r.getMessage()]
        assert len(named) == 1 and "plans without a figure" in named[0]
        c = nv.stats()
        assert c["asks"] == 1 and c["pending"] == 1 and c["answered"] == 0 and c["late"] == 0 and c["fallback_none"] == 1
        t1 = time.monotonic()
        for _ in range(30):                                                  # the card stays silent: every later event is another send and returns at once, never waits
            vh.v100_event_ask()
        assert time.monotonic() - t1 < 5.0, f"30 silent events waited {(time.monotonic() - t1) * 1e3:.0f} ms"
        # the card's queue holds 513 asks on the rig, 11 in a container with a network of its own, and its thread took one: the asks that do not fit are refused at once and counted, no event waits for room
        c, room = nv.stats(), int(pathlib.Path("/proc/sys/net/unix/max_dgram_qlen").read_text()) + 2
        assert c["pending"] == min(31, room) and c["pending"] + c["errors"] == 31 and c["fallback_none"] == 31
        assert len([r for r in caplog.records if "no answer of 0000:14:00.0 to the ask of an earlier event" in r.getMessage()]) == 1     # named ONCE
        assert vh.v100_free_now(3) is None                                                                 # ... and the planning figure for these events stays None


def test_no_answer_and_a_stale_heartbeat_leave_no_current_figure():
    with Peer(silent=True) as p:
        src = _Word(free=5000)
        vh.register_v100(3, src, total_mib=16144.0, bdf="0000:14:00.0")
        _bind(p)
        src.beat = time.monotonic_ns() - int(5e9)                              # the heartbeat is 5 s old
        assert _fs(vh.v100_event_ask()) == {3: None}
        assert vh.v100_free_now(3) is None and vh.get(3).v100["free_src"] == "none"
        assert nv.stats()["fallback_none"] >= 1
    assert vh.v100_free_now(4) is None                                         # not registered at all


def test_no_board_word_is_ever_a_planning_figure():
    """Free VRAM only per NVML at the planning event, never a reported word -- WITHOUT a fresh ask answer the planner gets NOTHING for the card (a fresh heartbeat and
    its board word do not help); WITH one it gets the reading."""
    vh.register_v100(3, _Word(free=5000), total_mib=16144.0, bdf="0000:14:00.0")   # heartbeat fresh, its word says free=5000

    def no_answer(bdfs):
        raise nv.AskLate("no answer of 0000:14:00.0 within 20 ms")

    nv.set_client(no_answer)                                                       # the NVML-Ask gives nothing at this event
    assert _fs(vh.v100_event_ask()) == {3: None}                                   # -> no reading for the card, named; the word stays a household figure only
    assert vh.v100_free_now(3) is None and vh.v100_reading_source(3) is None
    nv.set_client(lambda bdfs: {"0000:14:00.0": (9000.0, 16144.0)})                # now the peer's NVML ask answers
    assert _fs(vh.v100_event_ask()) == {3: (9000.0, "nvml")}
    assert vh.v100_free_now(3) == (9000.0, "nvml") and vh.v100_reading_source(3) == "nvml"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5c. (review F6, 12.11.) the follow-up asks of formhp-v100vramask-retry-1111 are GONE. A missed ask is the
#     ONE ask's miss (named, counted, the word); the pins below are what is left of the retry's contract: one ask per card at the planning event, none on the scheduler path.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_there_is_no_retry_path_any_more_a_miss_is_one_ask_and_the_counters_carry_no_retry_words():
    assert not hasattr(nv, "ask_reading_retry") and not hasattr(nv, "RETRY_BUDGET_S") and not hasattr(nv, "RETRY_DEADLINE_MAX_S")
    assert "retries" not in nv._COUNTERS and "retry_answered" not in nv._COUNTERS
    calls: list = []

    def late(bdfs):
        calls.append(1)
        raise nv.AskLate("no answer of 0000:14:00.0 within 20 ms")

    nv.set_client(late)
    vh.register_v100(3, _Word(free=5000), total_mib=16144.0, bdf="0000:14:00.0")
    vh.v100_event_ask()
    assert len(calls) == 1 and nv.stats()["asks"] == 1 and nv.stats()["late"] == 1          # ONE ask, no follow-up inside any budget


def test_the_ask_is_made_only_at_the_planning_event_and_the_scheduler_path_never_asks():
    calls: list = []

    def counting(bdfs):
        calls.append(1)
        return {str(b): (9000.0, 16144.0) for b in bdfs}

    nv.set_client(counting)
    vh.register_v100(3, _Word(free=5000), total_mib=16144.0, bdf="0000:14:00.0")
    vh.register_v100(4, _Word(free=6000), total_mib=16144.0, bdf="0000:15:00.0")
    assert calls == []
    assert _fs(vh.v100_event_ask()) == {3: (9000.0, "nvml"), 4: (9000.0, "nvml")}                    # ONE ask per card at the event; a first answer needs no follow-up
    assert len(calls) == 2
    vh.get(3) and vh.v100_free_now(3) and vh.v100_reading_source(3) and vh.v100_reading_age_ms(3)    # the booking path, the price, the tick: they take the reading
    vh.partner_effect_tick(time.monotonic() + 100.0)
    assert len(calls) == 2 and nv.stats()["asks"] == 2


def test_a_failing_ask_is_named_first_then_every_64th(caplog):
    vh.register_v100(3, _Word(free=5000), total_mib=16144.0, bdf="0000:14:00.0")

    def late(bdfs):
        raise nv.AskLate("no answer of 0000:14:00.0 within 20 ms")

    nv.set_client(late)
    with caplog.at_level(logging.WARNING):
        for _ in range(130):
            vh.v100_event_ask()
    named = [r.getMessage() for r in caplog.records if "FORMHP-V100-NVML query for" in r.getMessage()]
    assert len(named) == 3 and "failure #1;" in named[0] and "failure #65;" in named[1] and "failure #129;" in named[2]
    assert nv.stats()["late"] == 130 and nv.stats()["fallback_word7"] == 130


def test_the_effect_line_carries_the_counters_the_driver_and_the_age_percentiles():
    with Peer() as p:
        src = _Word(free=5000)
        vh.register_v100(3, src, total_mib=16144.0, bdf="0000:14:00.0")
        _bind(p)
        for _ in range(21):
            vh.v100_event_ask()
            time.sleep(0.02)
        p.state["silent"] = True
        src.beat = time.monotonic_ns() - int(5e9)
        os.unlink(p.path)                                                      # the seat's socket is gone: the NEXT send is refused (named, counted late)
        vh.v100_event_ask()                                                    # one event on a gone seat -> no figure for this pass
    now = time.monotonic()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=v100-vramask " in ln]
    assert lines, "no FEATURE-EFFECT line"
    ln = lines[0]
    for k in ("asks=22", "answered=20", "late=0", "pending=1", "errors=1", "metric=delay_ms", " p50=", " p90=", "driver=0000:14:00.0:580.test"):
        assert k in ln, (k, ln)
    assert "verdict=IMPL_GAP" in ln          # a refused ask is a gap
    st = nv.stats()
    assert st["age_ms_p50"] >= 0.0 and st["age_ms_p90"] >= st["age_ms_p50"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5b. WHO asks: the gate worker once per planning event and V100; the scheduler path (booking, price, ledger tick, rates, get) never
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _two_v100(p3: Peer, p4: Peer, vhmod=vh, prime: bool = True):
    nv.reset_for_tests()                       # a test may bind a second pair of peers: ``connect`` binds ONE client per process (its socket table is taken then)
    vhmod.register_v100(3, _Word(free=5000), total_mib=16144.0, bdf="0000:14:00.0")
    vhmod.register_v100(4, _Word(free=6000), total_mib=16144.0, bdf="0000:15:00.0")
    nv.register_ask_socks({"0000:14:00.0": p3.path, "0000:15:00.0": p4.path}, {"0000:14:00.0": "580.test", "0000:15:00.0": "580.test"})
    assert nv.connect() is True
    if prime:     # an EARLIER event's ask, sent straight on the client (not counted as an event) and answered: the planning event under test then has a figure to take (A2b)
        for b in ("0000:14:00.0", "0000:15:00.0"):
            nv._S["client"].send(b)
        time.sleep(0.1)


def scenario_scheduler_path_never_asks(vhmod, bmod, p3: Peer, p4: Peer):
    """One planning event asks each V100 exactly once; everything the scheduler thread / the tick / the planner does afterwards reads that reading and asks nobody."""
    _two_v100(p3, p4, vhmod)
    r = vhmod.v100_event_ask()
    time.sleep(0.1)
    assert p3.state["n"] == 2 and p4.state["n"] == 2, "ONE ask per V100 per planning event (+ the priming ask)"
    assert _fs(r) == {3: (1047.0, "nvml"), 4: (2000.0, "nvml")}
    assert all(x.t_ns > 0 and x.mono_ns > 0 for x in r.values())
    # --- the scheduler thread's path: the booking (book.begin -> household get), the episode price (rates), the ledger tick, plain get / v100_free_now
    seen = {}

    def on_scheduler_thread():
        for c in (3, 4):
            vhmod.get(c)
            vhmod.v100_free_now(c)
        try:
            bmod.begin({3: 10.0, 4: 10.0}, 0.0, rows=1024, haus_get=vhmod.get)     # (a mutant household's Haushalt class differs: the booking itself may raise, the ask count is the point)
        except Exception:  # noqa: BLE001
            pass
        vhmod.partner_effect_tick(time.monotonic() + 100.0)
        seen["rates"] = S.rates()

    t = threading.Thread(target=on_scheduler_thread, name="scheduler-thread-stand-in")
    t.start()
    t.join(10)
    assert not t.is_alive()
    time.sleep(0.1)
    assert p3.state["n"] == 2 and p4.state["n"] == 2, f"the scheduler path asked: {p3.state['n']}, {p4.state['n']} (must stay 2, 2)"
    assert nv.stats()["asks"] == 2
    return seen


def test_the_scheduler_path_and_the_tick_never_ask_and_the_event_asks_once_per_v100():
    from flliper.srt import formhp_pf2b_book as B

    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        seen = scenario_scheduler_path_never_asks(vh, B, p3, p4)
    assert seen["rates"]["v100a"].free_mib == 1047.0 and seen["rates"]["v100b"].free_mib == 2000.0     # the planner took the event's reading


def test_mutant_an_ask_in_get_is_caught():
    from flliper.srt import formhp_pf2b_book as B

    mut = _load_mutant(SRT / "formhp_vram_haus.py", "def _v100_refresh(card: int, now_ns: Optional[int] = None, ask: bool = False, booking: bool = False)", "def _v100_refresh(card: int, now_ns: Optional[int] = None, ask: bool = True, booking: bool = False)")
    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        with pytest.raises(CAUGHT):
            scenario_scheduler_path_never_asks(mut, B, p3, p4)


def test_mutant_an_ask_in_book_begin_is_caught():
    from flliper.srt import formhp_pf2b_book as B

    old = "    lim = float(V100_READING_MAX_AGE_MS if v100_age_limit_ms is None else v100_age_limit_ms)\n"
    mut = _load_mutant(SRT / "formhp_pf2b_book.py", old, old + "    _vh.v100_event_ask()\n")
    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        with pytest.raises(CAUGHT):
            scenario_scheduler_path_never_asks(vh, mut, p3, p4)


def _fake_plan(monkeypatch, calls, asks=None):
    """A planner stand-in: a plan WITH a V100 stage unless the V100 are marked unmeasured in ``rs`` (then one without). ``asks`` (a callable) is read at each call."""
    from flliper.srt.formhp_pf2b_stages import Stage

    def plan(rows, prefix0=0, **kw):
        time.sleep(0.05)                                       # a plan takes time: the answer to the first ask is there at the end of it
        rs = kw.get("rs")
        no_v = bool(getattr(rs, "unmeasured", None)) and set(S.V100_CARDS) <= set(rs.unmeasured)
        calls.append(("no_v100" if no_v else "with_v100", {c: rs[c].free_mib for c in S.V100_CARDS}))
        if asks is not None:
            calls[-1] = calls[-1] + (asks(),)
        st = [Stage("5090", 0, 24, 6), Stage("3080a", 24, 48, 6)] if no_v else [Stage("5090", 0, 16, 4), Stage("3080a", 16, 32, 4), Stage("v100a", 32, 48, 4)]
        return types.SimpleNamespace(verdict="stages", reason="", stages=st, no_qsa={}, plan_ms=0.0, width=4096, wall_ms=1.0, need_mib={}, limit_mib={})

    monkeypatch.setattr(S, "plan", plan)


def test_the_gate_worker_asks_each_v100_at_the_start_and_a_second_time_at_the_end_always(monkeypatch):
    """``formhp_pf2b_gate._plan_into`` (the planning event on the gate worker): ONE ask per V100 at the start; ONE more at its end (review A1b, at most two per V100 and event) and, for a plan
    WITH a V100 stage, the plan without the V100 stage is computed beside it. formhp-einecode P1: the second ask runs ALWAYS (a plan without a V100 stage gets it too)."""
    from flliper.srt import formhp_pf2b_gate as G

    calls = []
    _fake_plan(monkeypatch, calls)
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4)
        ep = G.Episode(26880, 0)
        G._plan_into(ep, [13440, 13440])
        time.sleep(0.1)
        assert p3.state["n"] == 3 and p4.state["n"] == 3, (p3.state["n"], p4.state["n"])       # the priming ask + the two of the event
        assert [c[0] for c in calls] == ["with_v100", "no_v100"], calls                   # no re-cut: the two readings agree
        assert vh.v100_free_now(3) == (9000.0, "nvml") and vh.v100_free_now(4) == (9500.0, "nvml")
        snap = ep.v100_free                                                    # the snapshot {card name: (free, src, t_ns)} on the episode: what rates() used for the plan
        assert snap["v100a"][:2] == (9000.0, "nvml") and snap["v100b"][:2] == (9500.0, "nvml") and snap["v100a"][2] > 0
        assert any(st.card == "v100a" for st in ep.plan.stages) and not any(st.card in S.V100_CARDS for st in ep.plan_no_v100.stages)
        assert calls[1][1] == {"v100a": 0.0, "v100b": 0.0}, "the plan without the V100 stage is made with no free figure on them (owners, no stage)"
    # a plan WITHOUT a V100 stage: (P1) the second ask runs all the same, no alternative plan
    calls.clear()
    from flliper.srt.formhp_pf2b_stages import Stage

    def plan2(rows, prefix0=0, **kw):
        calls.append("p")
        return types.SimpleNamespace(verdict="stages", reason="", stages=[Stage("5090", 0, 24, 6), Stage("3080a", 24, 48, 6)], no_qsa={}, plan_ms=0.0, width=4096, wall_ms=1.0,
                                     need_mib={}, limit_mib={})

    monkeypatch.setattr(S, "plan", plan2)
    with Peer(free_mib=1047.0) as p3, Peer(free_mib=1047.0) as p4:
        _two_v100(p3, p4)
        ep = G.Episode(26880, 0)
        G._plan_into(ep, [13440, 13440])
        time.sleep(0.1)
        assert p3.state["n"] == 3 and p4.state["n"] == 3 and calls == ["p"] and ep.plan_no_v100 is None   # priming + the start ask + the END ask (P1: not only for a V100 stage)
    src = (SRT / "formhp_pf2b_gate.py").read_text()
    i = src.index("def _plan_into")
    j = src.index("S.plan(rows", i)
    assert "_pb.event_readings()" in src[i:j] and src[i:j].index("event_readings()") < src[i:j].index("cover_caps()"), "the first ask comes BEFORE cover_caps and plan"
    assert "formhp-pf2b-gate" in src


def test_the_gate_cuts_the_plan_again_when_the_second_reading_of_a_stage_card_moved(monkeypatch):
    from flliper.srt import formhp_pf2b_gate as G

    calls = []
    _fake_plan(monkeypatch, calls)
    with Peer(free_seq=[9000.0, 8000.0]) as p3, Peer(free_mib=9500.0) as p4:       # v100a: 9000 -> 8000 (> 64 MiB) between the two asks
        _two_v100(p3, p4)
        ep = G.Episode(26880, 0)
        G._plan_into(ep, [13440, 13440])
        assert [c[0] for c in calls] == ["with_v100", "no_v100", "with_v100"], calls  # first cut, the plan without the V100 stage, then (after the second ask) the re-cut on the newer figure
        assert calls[2][1]["v100a"] == 8000.0 and ep.v100_free["v100a"][0] == 8000.0
    calls.clear()
    with Peer(free_seq=[9000.0, 9000.0 - 30.0]) as p3, Peer(free_mib=9500.0) as p4:   # within the tolerance: no re-cut, but the newer figure is the one kept
        _two_v100(p3, p4)
        ep = G.Episode(26880, 0)
        G._plan_into(ep, [13440, 13440])
        assert [c[0] for c in calls] == ["with_v100", "no_v100"] and ep.v100_free["v100a"][0] == 8970.0


def test_the_gate_with_the_real_planner_asks_at_most_twice_per_v100(monkeypatch):
    from flliper.srt import formhp_pf2b_gate as G

    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4)
        ep = G.Episode(26880, 0)
        G._plan_into(ep, [13440, 13440])
        time.sleep(0.1)
        n3 = p3.state["n"]
        assert n3 == 3 and p4.state["n"] == 3      # P1: the priming ask, the start ask, the end ask -- whatever the plan turned out to be


def test_the_booking_uses_the_event_reading_the_gate_took_last():
    """After the gate's second ask the household's reading is the newer one (what the booking reads, with its age)."""
    with Peer(free_seq=[9000.0, 7000.0]) as p3, Peer(free_mib=2000.0) as p4:
        _two_v100(p3, p4)
        vh.v100_event_ask()                                                    # takes the priming answer (9000), sends ask 1 (answered 7000)
        time.sleep(0.1)
        vh.v100_event_ask()
        assert vh.v100_free_now(3) == (7000.0, "nvml") and vh.v100_reading_age_ms(3) < 2000.0


def test_the_second_ask_comes_after_the_plan_without_the_v100_stage(monkeypatch):
    """Review R1: the plan without a V100 stage is computed BEFORE the second ask, so the reading the booking sees is the one taken after all the planning work."""
    from flliper.srt import formhp_pf2b_gate as G

    calls = []
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _fake_plan(monkeypatch, calls, asks=lambda: p3.state["n"])
        _two_v100(p3, p4)
        G._plan_into(G.Episode(26880, 0), [13440, 13440])
        assert [(c[0], c[2]) for c in calls] == [("with_v100", 2), ("no_v100", 2)], calls    # the no-V100 plan is made while only the priming + the FIRST ask were done
        time.sleep(0.1)
        assert p3.state["n"] == 3                                                            # ... the second one came after it
    src = (SRT / "formhp_pf2b_gate.py").read_text()
    i = src.index("def _plan_into")
    assert src.index("ep.plan_no_v100 = q", i) < src.index("v100b = _v100_snapshot(_pb.event_readings()", i)


def scenario_event_reading_window(vhmod):
    """The planning event's NVML reading is used while it is not older than V100_EVENT_READING_MAX_S (2.5 s); past the window there is NO planning figure -- the board word never fills in."""
    with Peer(free_mib=9000.0) as p:
        vhmod.register_v100(3, _Word(free=5000), total_mib=16144.0, bdf="0000:14:00.0")
        _bind(p)
        vhmod.v100_event_ask()
        time.sleep(0.1)
        vhmod.v100_event_ask()
        assert vhmod.v100_free_now(3) == (9000.0, "nvml")
        vhmod._V100[3]["event"]["mono_ns"] -= int(2.0e9)                           # 2 s old: still the event's reading
        assert vhmod.v100_free_now(3) == (9000.0, "nvml")
        vhmod._V100[3]["event"]["mono_ns"] -= int(1.0e9)                           # 3 s old: past the window -- no figure, the word is not one
        assert vhmod.v100_free_now(3) is None, "an NVML reading older than the window must not be patched by the board word"


def test_the_event_reading_window_is_2_5_seconds():
    assert vh.V100_EVENT_READING_MAX_S == 2.5
    scenario_event_reading_window(vh)


def test_mutant_the_event_reading_window_back_at_10_seconds_is_caught():
    mut = _load_mutant(SRT / "formhp_vram_haus.py", "V100_EVENT_READING_MAX_S = 2.5", "V100_EVENT_READING_MAX_S = 10.0")
    with pytest.raises(CAUGHT):
        scenario_event_reading_window(mut)


def test_the_booking_limit_is_capped_at_the_event_window_and_the_source_is_on_the_book_line():
    from flliper.srt import formhp_pf2b_book as B

    assert B.v100_age_limit_ms(0.0) == 250.0 and B.v100_age_limit_ms(400.0) == 800.0
    assert B.v100_age_limit_ms(5000.0) == vh.V100_EVENT_READING_MAX_S * 1e3 == 2500.0, "capped: beyond 2.5 s the household gives no planning figure at all"
    from flliper.srt import formhp_vram_haus as VH

    class Granting:
        def pass_start(self, ask):
            return VH.Grant(ok=True, room_delta_mib=ask.need_mib, room_target_mib=ask.need_mib, from_free_mib=0.0, from_pool_mib=0.0, lend_slots=1, to_partner=1, to_cpu=0, wait="",
                            max_wait_ms=0.0, reason="fits")

        def pass_end(self, *a, **k):
            pass

    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        _two_v100(p3, p4)
        vh.v100_event_ask()
        b = B.begin({3: 10.0}, 0.0, rows=1024, haus_get=lambda c: Granting())
        assert b.v100_src == {3: "nvml"} and "v100_free_src={3: 'nvml'}" in B.book_line(b, episode=1)
        vh._V100[3]["event"]["mono_ns"] -= int(3e9)                                # the reading is older than the window: the household gives no figure, the BOOK line names it with src None
        b2 = B.begin({3: 10.0}, 0.0, rows=1024, haus_get=lambda c: Granting())
        assert b2.v100_src == {3: "None"} and "v100_free_src={3: 'None'}" in B.book_line(b2, episode=1) and b2.v100_age_ms[3] > 2500.0


def test_mutant_the_booking_limit_without_the_cap_is_caught():
    from flliper.srt import formhp_pf2b_book as B

    mut = _load_mutant(SRT / "formhp_pf2b_book.py", "    return min(max(V100_READING_MAX_AGE_MS, V100_READING_PLAN_FACTOR * max(0.0, float(plan_ms or 0.0))), _vh.V100_EVENT_READING_MAX_S * 1e3)",
                       "    return max(V100_READING_MAX_AGE_MS, V100_READING_PLAN_FACTOR * max(0.0, float(plan_ms or 0.0)))")
    assert B.v100_age_limit_ms(5000.0) == 2500.0 and mut.v100_age_limit_ms(5000.0) == 10000.0, "(the cap test above fails on the mutant)"


def test_an_ask_without_a_reply_name_is_named_once_and_counted(capsys):
    """Review R2: an older host sends no ``reply``: the peer answers to the address it came from (works only while both see the dir under one path) -- named once, counted."""
    logs = []
    p = Peer.__new__(Peer)
    p.state = {"free": 1047.0, "total": 16144.0, "delay": 0.0, "n": 0}
    p.path = _path()
    p.asker = vm.VramAsker(p.path, lambda: (1047 * MIB, 16144 * MIB), log=logs.append, rank=3, driver="580.test").start()
    try:
        for i in range(3):
            c = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            c.bind(os.path.join(_DIR["d"], f"old-host-{i}.sock"))
            c.settimeout(2.0)
            c.sendto(json.dumps({"op": "ask", "seq": i}).encode(), p.path)
            assert json.loads(c.recv(2048))["seq"] == i                           # answered all the same (to the recvfrom address)
            c.close()
        assert p.asker.no_reply == 3 and p.asker.stats()["no_reply"] == 3
        named = [m for m in logs if "WITHOUT a reply name" in m]
        assert len(named) == 1 and "older host" in named[0]
        assert "no_reply=3" in p.asker.effect_line()
    finally:
        p.asker.close()


def test_mutant_the_missing_reply_name_is_not_counted_is_caught():
    mut = _load_mutant(MOE / "formhp_v100_vramask.py", "                self.no_reply += 1\n", "                pass\n")
    a = mut.VramAsker(_path(), lambda: (MIB, MIB), rank=3).start()
    try:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        c.bind(_path("old"))
        c.settimeout(2.0)
        c.sendto(json.dumps({"op": "ask", "seq": 1}).encode(), a.path)
        c.recv(2048)
        c.close()
        with pytest.raises(CAUGHT):
            assert a.no_reply == 1
    finally:
        a.close()


def test_mutant_an_ask_in_the_ledger_tick_is_caught():
    from flliper.srt import formhp_pf2b_book as B

    mut = _load_mutant(SRT / "formhp_vram_haus.py", "    for card in sorted(set(c for c in list(_CARDS) if int(c) != 0) | set(_V100)):\n        try:\n            h = get(int(card))",
                       "    for card in sorted(set(c for c in list(_CARDS) if int(c) != 0) | set(_V100)):\n        try:\n            v100_event_ask()\n            h = get(int(card))")
    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        with pytest.raises(CAUGHT):
            scenario_scheduler_path_never_asks(mut, B, p3, p4)


def test_the_ledger_tick_does_not_ask_the_gate_alone_sends():
    """The ledger watch ticks every 250 ms: it reads the last gate reading (and nothing else -- no gate reading, no figure) and asks nobody; a stuck peer therefore cannot be pushed into the breaker by the tick."""
    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        _two_v100(p3, p4, prime=False)
        for _ in range(40):
            vh.partner_effect_tick(time.monotonic() + 1000.0 * _)
            vh.get(3)
        assert p3.state["n"] == 0 and p4.state["n"] == 0 and nv.stats()["asks"] == 0
        assert not nv._S["client"]._pend                                            # no tick ever sent an ask
        assert vh.v100_free_now(3) is None                                           # no gate reading yet: the fresh board word is NOT a planning figure


def test_the_booking_is_not_cancelled_for_an_old_reading_it_carries_age_and_limit_on_the_book_line():
    from flliper.srt import formhp_pf2b_book as B

    assert B.v100_age_limit_ms(0.0) == B.V100_READING_MAX_AGE_MS == 250.0 and B.v100_age_limit_ms(400.0) == 800.0
    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        _two_v100(p3, p4)
        vh.v100_event_ask()
        time.sleep(0.02)
        b = B.begin({3: 10.0}, 0.0, rows=1024, v100_age_limit_ms=1.0)               # the reading is > 1 ms old: the booking does NOT fall away for that
        assert b.reason != "" and "cancelled" not in b.reason and "free reading" not in b.reason
        assert b.v100_age_ms[3] > 1.0 and b.v100_age_limit_ms == 1.0
        line = B.book_line(b, episode=5)
        assert "v100_free_age_ms={3:" in line and "v100_age_limit_ms=1 " in line, line
        time.sleep(0.05)
        assert p3.state["n"] == 2 and p4.state["n"] == 2, "no new ask on the booking path (the priming ask + the event's)"
        if b.ok:
            B.end(b)
    # A1a: limit AND age on the BOOK line also when the booking is OK (a fake household that grants)
    from flliper.srt import formhp_vram_haus as VH

    class Granting:
        def pass_start(self, ask):
            return VH.Grant(ok=True, room_delta_mib=ask.need_mib, room_target_mib=ask.need_mib, from_free_mib=0.0, from_pool_mib=0.0, lend_slots=1, to_partner=1, to_cpu=0, wait="",
                            max_wait_ms=0.0, reason="fits")

        def pass_end(self, *a, **k):
            pass

    with Peer(free_mib=1047.0) as p3, Peer(free_mib=2000.0) as p4:
        _two_v100(p3, p4)
        vh.v100_event_ask()
        ok = B.begin({3: 10.0}, 0.0, rows=1024, haus_get=lambda c: Granting(), v100_age_limit_ms=777.0)
        line = B.book_line(ok, episode=6)
        assert ok.ok and "ok=1" in line and "v100_free_age_ms={3:" in line and "v100_age_limit_ms=777 " in line, line
    exec_src = (SRT / "formhp_pf2b_exec.py").read_text()
    assert "v100_age_limit_ms=_pb.v100_age_limit_ms(getattr(self.ep, \"plan_ms\", 0.0))" in exec_src


def test_stale_v100_stage_cards_names_only_stage_cards_with_an_old_reading(monkeypatch):
    from flliper.srt import formhp_pf2b_book as B

    st = [types.SimpleNamespace(card="5090", layers=20), types.SimpleNamespace(card="3080a", layers=10), types.SimpleNamespace(card="v100a", layers=8),
          types.SimpleNamespace(card="v100b", layers=0)]
    monkeypatch.setattr(vh, "v100_cards", lambda: (3, 4))
    ages = {3: 900.0, 4: 900.0}
    monkeypatch.setattr(vh, "v100_reading_age_ms", lambda c: ages.get(c))
    assert B.stale_v100_stage_cards(st, 250.0) == {"v100a": 900.0}                  # v100b holds no layer, the CUDA cards are not V100
    assert B.stale_v100_stage_cards(st, 1000.0) == {}
    ages[3] = None                                                                  # no event reading at all: not stale by this rule
    assert B.stale_v100_stage_cards(st, 250.0) == {}


def _exec_harness():
    spec = importlib.util.spec_from_file_location("exec_harness_vramask", str(pathlib.Path(__file__).with_name("test_formhp_pf2b_exec_1109.py")))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def scenario_stale_reading_drops_only_the_v100_stage(monkeypatch, xmod=None):
    H = _exec_harness()
    if xmod is not None:
        monkeypatch.setattr(H, "X", xmod)
    H.X.reset_for_tests()                                                            # the harness' own autouse set-up (it does not apply to this module)
    H.B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(H.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(H.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=H._all_routes(segs), regions={}))
    monkeypatch.setattr(H.BT, "fits", lambda rp, specs: None)
    monkeypatch.setattr(vh, "v100_cards", lambda: (3, 4))
    monkeypatch.setattr(vh, "v100_reading_age_ms", lambda c: 5000.0)                 # the planning event's reading is 5 s old at the booking
    ex, ep, ctl, holder, finals, haus = H.make([("5090", 0, 4), ("v100a", 4, 8)], swap=H.FakeSwap(), haus={c: H.FakeHaus() for c in range(5)})
    ep.plan_ms = 300.0
    with_v100 = ep.plan
    ep.plan_no_v100 = H.plan_of([("5090", 0, 4), ("3080a", 4, 8)])   # what the gate worker computed at the same event
    assert ex.on_forward(H.MR, H.batch([8])) is not None or ex.run.phase != "ended", getattr(ex.run, "reason", "")
    assert ep.v100_dropped == {"v100a": 5000.0}
    assert ep.plan is ep.plan_no_v100 and ep.plan is not with_v100, "the episode swapped to the plan WITHOUT a V100 stage (nothing was planned here)"
    assert ex.run.phase != "ended", getattr(ex.run, "reason", "")
    assert ep.booking is not None and haus[1].asks, "the 3080's stage is booked: the booking was not cancelled for the V100 reading"
    assert not haus[3].asks and not haus[4].asks, "nothing was booked on the V100 / on its stale reading"
    assert ep.booking.v100_dropped == {"v100a": 5000.0}, "review R5: the V100 stage this episode lost is on the booking ..."
    assert "v100_dropped={'v100a': 5000.0}" in H.B.book_line(ep.booking, episode=1), "... and on the BOOK line"
    H.X.reset_for_tests()
    return ex, ep


def test_a_too_old_reading_drops_only_the_v100_stage_the_episode_swaps_to_the_gates_plan_and_books_the_other_stages(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        scenario_stale_reading_drops_only_the_v100_stage(monkeypatch)
    assert any("the V100 STAGE of this episode is dropped" in r.getMessage() and "v100a=5000" in r.getMessage() and "limit 600 ms" in r.getMessage()
               and "gate's plan without a V100 stage" in r.getMessage() for r in caplog.records)


def test_an_old_reading_without_a_plan_without_a_v100_stage_is_todays_path_named(monkeypatch):
    H = _exec_harness()
    H.X.reset_for_tests()
    H.B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(H.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(H.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=H._all_routes(segs), regions={}))
    monkeypatch.setattr(H.BT, "fits", lambda rp, specs: None)
    monkeypatch.setattr(vh, "v100_cards", lambda: (3, 4))
    monkeypatch.setattr(vh, "v100_reading_age_ms", lambda c: 5000.0)
    ex, ep, ctl, holder, finals, haus = H.make([("5090", 0, 4), ("v100a", 4, 8)], swap=H.FakeSwap(), haus={c: H.FakeHaus() for c in range(5)})
    ep.plan_no_v100 = None
    assert ex.on_forward(H.MR, H.batch([8])) is None
    assert ex.run.phase == "ended" and "V100 reading too old (v100a) and no plan without a V100 stage" in ex.run.reason and not any(h.asks for h in haus.values())
    H.X.reset_for_tests()


def test_mutant_the_whole_booking_falls_away_for_an_old_reading_is_caught(monkeypatch):
    mut = _load_mutant(SRT / "formhp_pf2b_exec.py", "                    if not _gt.use_plan_without_v100(ep, _stale, _lim, failed=_failed or None):",
                       "                    if True:")
    with pytest.raises(CAUGHT + (AttributeError,)):
        scenario_stale_reading_drops_only_the_v100_stage(monkeypatch, mut)


def test_mutant_the_dropped_v100_stage_is_not_passed_to_the_booking_is_caught(monkeypatch):
    mut = _load_mutant(SRT / "formhp_pf2b_exec.py", "v100_dropped=getattr(self.ep, \"v100_dropped\", None))                    # review R5", "v100_dropped=None)                    # review R5")
    with pytest.raises(CAUGHT + (AttributeError,)):
        scenario_stale_reading_drops_only_the_v100_stage(monkeypatch, mut)


def test_use_plan_without_v100_swaps_once_per_episode_and_plans_nothing():
    from flliper.srt import formhp_pf2b_gate as G

    alt, old = object(), object()
    ep = types.SimpleNamespace(plan=old, plan_no_v100=alt)
    assert G.use_plan_without_v100(ep, {"v100a": 900.0}, 250.0) is True and ep.plan is alt and ep.v100_dropped == {"v100a": 900.0}
    assert G.use_plan_without_v100(ep, {"v100a": 900.0}, 250.0) is False            # once
    ep2 = types.SimpleNamespace(plan=old, plan_no_v100=None)
    assert G.use_plan_without_v100(ep2, {"v100a": 900.0}, 250.0) is False and ep2.plan is old
    src = (SRT / "formhp_pf2b_gate.py").read_text()
    body = src[src.index("def use_plan_without_v100"):src.index("def episode_begin")]
    assert "S.plan(" not in body and "submit(" not in body, "the swap never plans and never queues a job"


def test_note_episode_takes_rates_on_the_worker_not_the_scheduler_thread(monkeypatch):
    seen = []
    real = S.rates

    def spy(*a, **k):
        seen.append(threading.current_thread().name)
        return real(*a, **k)

    monkeypatch.setattr(S, "rates", spy)
    caller = threading.current_thread().name
    assert S.note_episode([13440] * 5, 14000.0, episode=1, prefix0=32768)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not seen:
        time.sleep(0.05)
    assert seen and caller not in seen, (caller, seen)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5c. across net namespaces (the NF container is on a bridge network, the V100 peers in the host netns): a PATH socket crosses, an abstract one does not
# ---------------------------------------------------------------------------------------------------------------------------------------------
CHILD = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("nvml_child", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules["nvml_child"] = m; spec.loader.exec_module(m)
addr = sys.argv[2]
if addr.startswith("@"):
    addr = "\\0" + addr[1:]
import select
try:
    c = m.AskClient({"b": addr}, reply_dir=sys.argv[3])
    c.send("b")
    ready, _, _ = select.select([c._rs["b"].sock], [], [], 5.0)
    r = c.take("b") if ready else None
    print("OK", r["nvml_free_mib"])
except Exception as exc:
    print("FAIL", type(exc).__name__, exc)
"""


def _unshare_net_ok() -> bool:
    try:
        return subprocess.run(["unshare", "-Urn", "true"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _ask_from_other_netns(addr: str) -> str:
    r = subprocess.run(["unshare", "-Urn", sys.executable, "-I", "-c", CHILD, str(SRT / "formhp_peer_vramask.py"), addr, _DIR["d"]], capture_output=True, text=True, timeout=60)
    return (r.stdout.strip().splitlines() or [r.stderr.strip()[-300:]])[-1]


NETNS = pytest.mark.skipif(not _unshare_net_ok(), reason="unshare -Urn (an unprivileged user + net namespace) is not available here")


@NETNS
def test_a_path_socket_is_reached_from_another_net_namespace_and_an_abstract_one_is_not():
    with Peer(free_mib=1047.0) as p:
        assert _ask_from_other_netns(p.path) == "OK 1047.0"
    # the premise of the fix: the SAME peer code on an abstract name is invisible from another net namespace (the NF container's), though it answers in its own
    abstract = "@flliper-test-abstract-%d-%d" % (os.getpid(), next(_N))
    a = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    a.bind(b"\0" + abstract[1:].encode())
    try:
        out = _ask_from_other_netns(abstract)
        assert out.startswith("FAIL"), out
    finally:
        a.close()


@NETNS
def test_mutant_an_abstract_peer_socket_is_red_across_net_namespaces():
    mut = _load_mutant(MOE / "formhp_v100_vramask.py", "self.sock.bind(self.path)\n            os.chmod(self.path, 0o666)", "self.sock.bind(b'\\0' + os.path.basename(self.path).encode())\n            pass")
    p = Peer(mut)
    try:
        # the mutant answers on an abstract name; the client is told the (path) address of the join reply: nothing answers there, in any namespace
        out = _ask_from_other_netns(p.path)
        assert out.startswith("FAIL"), out
        with pytest.raises(nv.AskError):
            _ask(nv.AskClient({"b": p.path}), "b", timeout=0.5)
    finally:
        p.asker.close()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 6. the join: vram.ask_sock (relative path) is mapped into this process' view of the shm dir and reaches the client; a seat without one is named
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_join_maps_each_seats_ask_sock_and_hands_it_to_the_client_and_names_a_seat_without_one(tmp_path, caplog, monkeypatch):
    with Peer(free_mib=7000.0) as p:
        hb = d.DetachBoard(str(tmp_path / "j.board"), 5, create=True)
        rel = os.path.basename(p.path)
        # the container sees the host's shm dir under another mount point: FLLIPER_V100_PATH_MAP like every other descriptor
        host_view = _DIR["d"]
        peer_view = "/host-shm-as-the-peer-sees-it"
        monkeypatch.setenv("FLLIPER_V100_PATH_MAP", f"{peer_view}={host_view}")
        reply3 = {"vram": {"total_mib": 16144, "plan_mib": 5200, "ask_sock": rel, "nvml_driver": "580.126.09"}}
        reply_abs = {"vram": {"total_mib": 16144, "plan_mib": 5200, "ask_sock": peer_view + "/" + rel}}
        vhost._map_ask_sock(reply3, host_view)
        vhost._map_ask_sock(reply_abs, host_view)
        assert reply3["vram"]["ask_path"] == p.path and reply_abs["vram"]["ask_path"] == p.path
        joined = [vhost.JoinedPeer(rank=3, seat=2, tier=4, bdf="0000:14:00.0", reply=reply3, route=None),
                  vhost.JoinedPeer(rank=4, seat=3, tier=5, bdf="0000:15:00.0", reply={"vram": {"total_mib": 16144, "plan_mib": 5100}}, route=None)]
        with caplog.at_level(logging.INFO):
            assert vhost.register_v100_households(hb, joined) == 2
        assert nv.usable() and set(nv._S["socks"]) == {"0000:14:00.0"} and nv._S["socks"]["0000:14:00.0"] == p.path
        assert nv._S["drivers"] == {"0000:14:00.0": "580.126.09"}
        msgs = [r.getMessage() for r in caplog.records]
        assert any("FORMHP-V100-VRAMASK seat bdf 0000:15:00.0: its join reply has no usable vram.ask_sock" in m for m in msgs)
        assert any("FORMHP-V100-VRAMASK ON (host)" in m and "580.126.09" in m for m in msgs)
        assert nv.free_mib("0000:14:00.0") is None                                 # event 1: the ask is sent, no figure yet
        time.sleep(0.1)
        assert nv.free_mib("0000:14:00.0") == 7000.0 and nv.free_mib("0000:15:00.0") is None   # event 2 takes it; the seat without a socket falls back (named)
    src = (MOE / "formhp_v100_host.py").read_text()
    assert "_map_ask_sock(jp.reply, self.shm_dir)" in src[src.index("def until_serving"):]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 7. the planner: no seed, the measured figure, a V100 without a figure gets no stage
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_seed_rows_carry_no_free_figure_any_more():
    assert S.SEED["v100a"].free_mib == 0.0 and S.SEED["v100b"].free_mib == 0.0
    src = (SRT / "formhp_pf2b_stages.py").read_text()
    assert "3258" not in src.split("SEED: Dict", 1)[1].split("CARDS5 =", 1)[0].replace("(they had the static seeds 3258 / 10475", "")


def _rates_with(smod, answers, mp):
    mp.setattr(smod, "_v100_free", lambda card: answers.get(card))
    return smod.rates()


def scenario_rates(smod, mp):
    rs = _rates_with(smod, {"v100a": (1047.0, "nvml"), "v100b": None}, mp)
    assert rs["v100a"].free_mib == 1047.0, "the planner's V100 free figure is the measured one"
    assert "v100b" in rs, "a V100 without a current figure STAYS in rs: it is an expert owner in every episode (review P4)"
    assert getattr(rs, "unmeasured", None) == frozenset({"v100b"}) and rs["v100b"].free_mib == 0.0, "... and is marked as no stage candidate, with no seed"
    assert {"5090", "3080a", "3080b", "v100a", "v100b"} == set(rs)
    return rs


def test_rates_take_the_measured_v100_free_and_mark_a_v100_without_one_as_no_stage_candidate(caplog, monkeypatch):
    with caplog.at_level(logging.WARNING):
        rs = scenario_rates(S, monkeypatch)
    assert any("V100 v100b is no STAGE candidate" in r.getMessage() and "stays an expert owner" in r.getMessage() and "does not plan on a seed" in r.getMessage() for r in caplog.records)
    # the planner's limit moves 1:1 with the measured figure (weight budget = free - plan line - fixed needs)
    b1, _w, _f = S.weight_budget(rs, 4096, 40000, 1, 5)
    rs2 = _rates_with(S, {"v100a": (9047.0, "nvml"), "v100b": None}, monkeypatch)
    b2, _w, _f = S.weight_budget(rs2, 4096, 40000, 1, 5)
    assert b2["v100a"] - b1["v100a"] == pytest.approx(8000.0)


def test_the_gate_snapshot_is_what_rates_uses_and_nothing_is_asked_for_it(monkeypatch):
    monkeypatch.setattr(S, "_v100_free", lambda c: pytest.fail("rates(v100_free=snapshot) must not read the household, let alone ask"))
    rs = S.rates(v100_free={"v100a": (1500.0, "nvml", 123), "v100b": None})
    assert rs["v100a"].free_mib == 1500.0 and rs.unmeasured == frozenset({"v100b"})


def pf2a_and_wall(rs):
    p = S.plan([13440] * 5, 32768, rs=rs, order=("5090", "3080a", "3080b"), widths=(4096,))
    return p.pf2a_ms, p.wall_ms, p


def scenario_owner_stays(smod, mp):
    """No V100 in the ORDER: the V100's experts compute all the same, so PF2a (all dense on the 5090, experts on their owners) and the stage plan price the same with and without a
    V100 free figure (measured on the test box by the review: dropping the owner made PF2a 10.4 % too optimistic)."""
    with_fig = _rates_with(smod, {"v100a": (1047.0, "nvml"), "v100b": (1047.0, "nvml")}, mp)
    no_fig = _rates_with(smod, {"v100a": None, "v100b": None}, mp)
    a = smod.plan([13440] * 5, 32768, rs=with_fig, order=("5090", "3080a", "3080b"), widths=(4096,))
    b = smod.plan([13440] * 5, 32768, rs=no_fig, order=("5090", "3080a", "3080b"), widths=(4096,))
    assert b.pf2a_ms == pytest.approx(a.pf2a_ms, rel=1e-9), f"PF2a {a.pf2a_ms:.0f} -> {b.pf2a_ms:.0f} ms: the V100's expert work fell out of the price"
    assert b.wall_ms == pytest.approx(a.wall_ms, rel=1e-9)
    return a, b


def test_a_v100_without_a_figure_stays_the_expert_owner_the_price_does_not_move(monkeypatch):
    a, b = scenario_owner_stays(S, monkeypatch)
    assert a.pf2a_ms > 0.0
    rs = _rates_with(S, {"v100a": None, "v100b": None}, monkeypatch)
    p = S.plan([13440] * 5, 32768, rs=rs)                                       # searched order: neither unmeasured V100 is a stage, both still own experts
    assert p.verdict == "stages" and not any(st.card in S.V100_CARDS and st.layers > 0 for st in p.stages)
    assert S.OWNERS and set(S.V100_CARDS) <= set(S.OWNERS) | set(rs)
    fixed = S.plan([13440] * 5, 32768, rs=rs, order=("5090", "3080a", "3080b", "v100a"), widths=(4096,))   # a fixed order that names the unmeasured V100 loses it
    assert not any(st.card == "v100a" and st.layers > 0 for st in fixed.stages)


def test_mutant_popping_the_unmeasured_v100_out_of_rs_is_caught(monkeypatch):
    mut = _load_mutant(SRT / "formhp_pf2b_stages.py", "            unm.add(c)\n            out[c] = dataclasses.replace(out[c], free_mib=0.0)\n",
                       "            unm.add(c)\n            out.pop(c, None)\n            continue\n")
    with pytest.raises(CAUGHT + (KeyError, TypeError)):
        scenario_owner_stays(mut, monkeypatch)
    with pytest.raises(CAUGHT + (KeyError, TypeError)):
        scenario_rates(mut, monkeypatch)


def test_no_household_means_no_v100_stage_even_if_the_old_seed_is_put_back(monkeypatch):
    import dataclasses

    seeded = dict(S.SEED)
    seeded["v100a"] = dataclasses.replace(S.SEED["v100a"], free_mib=3258.0)
    seeded["v100b"] = dataclasses.replace(S.SEED["v100b"], free_mib=10475.0)
    monkeypatch.setattr(S, "SEED", seeded)
    rs = S.rates()                              # no V100 household registered in this process
    assert rs.unmeasured == frozenset({"v100a", "v100b"}) and rs["v100a"].free_mib == 0.0 and rs["v100b"].free_mib == 0.0
    p = S.plan([13440] * 5, 32768)
    assert p.verdict == "stages", p.reason
    assert not any(st.card in S.V100_CARDS and st.layers > 0 for st in p.stages)


def test_a_v100_with_barely_any_free_gets_no_layer_the_planner_does_not_plan_room_that_is_not_there(monkeypatch):
    monkeypatch.setattr(S, "_v100_free", lambda card: (1047.0, "nvml"))        # measured: 23 MiB above the 1024 plan line
    p = S.plan([13440] * 5, 32768, order=("5090", "3080a", "3080b", "v100a", "v100b"))
    assert p.verdict != "stages" or not any(st.card in S.V100_CARDS and st.layers > 0 for st in p.stages), p.reason


def test_mutant_planning_on_the_seed_is_caught(monkeypatch):
    mut = _load_mutant(SRT / "formhp_pf2b_stages.py", "        out[c] = dataclasses.replace(out[c], free_mib=float(m[0]))", "        out[c] = dataclasses.replace(out[c], free_mib=3258.0)")
    with pytest.raises(CAUGHT):
        scenario_rates(mut, monkeypatch)
    mut2 = _load_mutant(SRT / "formhp_pf2b_stages.py", "        if m is None:\n            unm.add(c)", "        if False:\n            unm.add(c)")
    with pytest.raises(CAUGHT + (KeyError, TypeError)):
        scenario_rates(mut2, monkeypatch)


def test_the_planning_event_reads_the_figure_on_the_gate_worker_and_the_booking_never_asks():
    """Wiring (named in the report): the planner's gate worker runs cover_caps -> household get -> ask, then ``S.plan`` -> ``rates()`` -> ask; the scheduler thread's booking
    (``book_episode`` -> household get) and the episode-end price (``note_episode``: ``rates()``) do NOT ask (they take the reading); the executor's booking asks only through ``formhp_pf2b_book.fresh_v100_at_booking`` (pf2brun-b5-1113, ``ask_now``); the ask is a pending event: the gate worker never waits for the seat (review A2b)."""
    gate = (SRT / "formhp_pf2b_gate.py").read_text()
    i = gate.index("def _plan_into")
    assert "cover_caps()" in gate[i:i + 5000] and "S.plan(rows" in gate[i:i + 5000] and "formhp-pf2b-gate" in gate
    assert not hasattr(nv, "DEADLINE_S") and not hasattr(nv, "LIVENESS_SLICE_S") and not hasattr(nv, "BREAKER_S") and not hasattr(nv, "AskSkipped")      # D: no wake-up slice, no breaker


def test_every_ask_leaves_its_latency_in_the_counter_and_a_slow_one_a_line(caplog):
    """Decision 12.11. (F6): the seat's lateness (GIL / NVML under load) must be visible at the next boot -- ask_ms p50/p90/max in stats() and on the effect line, a slow ask (> 5 ms)
    also a line of its own."""
    with Peer(delay=0.03) as p:
        vh.register_v100(3, _Word(free=5000), total_mib=16144.0, bdf="0000:14:00.0")
        _bind(p)
        with caplog.at_level(logging.INFO):
            vh.v100_event_ask()
            for _ in range(5):
                time.sleep(0.1)
                vh.v100_event_ask()
    st = nv.stats()
    assert 30.0 <= st["ask_ms_p50"] < 500.0 and st["ask_ms_p90"] >= st["ask_ms_p50"] and st["ask_ms_max"] >= st["ask_ms_p90"]
    assert sum("FORMHP-V100-VRAMASK ask of 0000:14:00.0 was answered after" in r.getMessage() for r in caplog.records) == 5
    now = time.monotonic()
    fe._STATE["t0"] = now
    ln = [x for x in fe.tick(now + 61) if " name=v100-vramask " in x][0]
    assert "ask_ms_p50=" in ln and "ask_ms_p90=" in ln and "ask_ms_max=" in ln


def test_a_seat_that_rebinds_its_socket_gives_no_answer_and_nobody_waits_for_the_lost_datagram():
    with Peer(silent=True) as p:
        cli = nv.AskClient({"b": p.path})
        with pytest.raises(nv.AskPending):
            cli(["b"])
        os.unlink(p.path)                                 # the seat re-binds its ask socket: the old file goes, a new one stands; the datagram in flight is lost
        keep = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        keep.bind(p.path)
        try:
            t0 = time.monotonic()
            with pytest.raises(nv.AskPending):             # the new ask goes to the new socket (nobody answers there): no figure, returns at once
                cli(["b"])
            assert time.monotonic() - t0 < 0.3
        finally:
            keep.close()


def test_an_ask_end_whose_thread_died_while_the_seat_lives_refuses_the_next_send_named():
    """Review A2: the serving thread dies (an exception out of its loop), the heartbeat lives. The thread's own exit removes the socket file -- the next send is refused, named."""
    with Peer() as p:
        p.state["boom"] = True
        cli = nv.AskClient({"b": p.path})
        with pytest.raises(nv.AskPending):
            cli(["b"])                                    # the ask reaches the thread: it dies on it and removes its socket file
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and os.path.exists(p.path):
            time.sleep(0.01)
        assert not os.path.exists(p.path)
        with pytest.raises(nv.AskError, match="not delivered"):
            cli(["b"])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-einecode P1 (review 12.11.): the answer of the ask sent FIRST in the planning event is TAKEN at its end, always, and a V100 that had no figure at the start gets its stage
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_p1_a_v100_without_a_figure_at_the_start_gets_a_stage_from_the_first_asks_answer(monkeypatch):
    """No earlier event's answer exists (nothing primed: the production case -- the answer of the event before is always older than the 2.5 s window): the first plan has NO V100 stage
    (the planner never plans on a seed), the second ask at the end TAKES the answer of the first ask (fresh: the seat had the whole planning time) -> the plan is cut again WITH the V100
    figure by the existing re-cut way, and the plan without the V100 stage is made beside it for the booking's swap."""
    from flliper.srt import formhp_pf2b_gate as G

    calls = []
    _fake_plan(monkeypatch, calls)
    made = []
    _inner = S.plan
    monkeypatch.setattr(S, "plan", lambda *a, **k: made.append(_inner(*a, **k)) or made[-1])
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4, prime=False)
        ep = G.Episode(26880, 0)
        G._plan_into(ep, [13440, 13440])
        time.sleep(0.1)
        assert [c[0] for c in calls] == ["no_v100", "with_v100"], calls     # first plan without figures, the re-cut with them; NO third pass (review of P1)
        assert calls[1][1] == {"v100a": 9000.0, "v100b": 9500.0}
        assert any(st.card == "v100a" for st in ep.plan.stages), "the V100 carries a stage: the first ask's answer was read"
        assert ep.plan_no_v100 is not None and not any(st.card in S.V100_CARDS for st in ep.plan_no_v100.stages)
        assert ep.plan_no_v100 is made[0], "the FIRST plan of the event is the plan without a V100 stage the booking swaps to"
        assert G.P1_STATS == {"events": 1, "earned": 1, "alt_from_first": 1}, G.P1_STATS
        assert ep.v100_free["v100a"][:2] == (9000.0, "nvml") and ep.v100_free["v100b"][:2] == (9500.0, "nvml")
        assert p3.state["n"] == 2 and p4.state["n"] == 2, "at most two asks per V100 and event"
        assert vh.v100_free_now(3) == (9000.0, "nvml"), "the household's reading, which the booking uses, is the fresh one"


def test_p1_the_first_ask_is_the_very_first_thing_of_the_event():
    src = (SRT / "formhp_pf2b_gate.py").read_text()
    i = src.index("def _plan_into")
    j = src.index("S.plan(rows", i)
    body = src[i:j]
    ask = body.index("_pb.event_readings()")
    for later in ("_qsa.ensure_configured()", "_qsa.refresh_capability()", "cover_caps()", "offers()"):
        assert ask < body.index(later), f"the ask comes before {later}"


def test_p1_mutant_the_second_ask_only_for_a_v100_stage_is_red(monkeypatch):
    """The pre-P1 gate (the second ask / re-cut only when the first plan has a V100 stage) leaves the V100 without a stage: the P1 pin goes red."""
    old = "    v100b = _v100_snapshot(_pb.event_readings(), _by_rank)\n    stage_cards = "
    new = "    v100b = _v100_snapshot(_pb.event_readings(), _by_rank) if has_v100 else {}\n    stage_cards = "
    mut = _load_mutant(SRT / "formhp_pf2b_gate.py", old, new)
    calls = []
    _fake_plan(monkeypatch, calls)
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4, prime=False)
        ep = mut.Episode(26880, 0)
        mut._plan_into(ep, [13440, 13440])
        time.sleep(0.1)
        with pytest.raises(CAUGHT):
            assert any(st.card == "v100a" for st in ep.plan.stages)


def test_p1_mutant_a_recut_only_for_stage_cards_is_red(monkeypatch):
    old = "    earned = [c for c in sorted(v100b) if v100b.get(c) is not None and v100.get(c) is None and c not in moved]"
    new = "    earned = []"
    mut = _load_mutant(SRT / "formhp_pf2b_gate.py", old, new)
    calls = []
    _fake_plan(monkeypatch, calls)
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4, prime=False)
        ep = mut.Episode(26880, 0)
        mut._plan_into(ep, [13440, 13440])
        time.sleep(0.1)
        with pytest.raises(CAUGHT):
            assert any(st.card == "v100a" for st in ep.plan.stages)


def test_p1_a_silent_seat_changes_nothing_no_figure_no_stage_no_wait(monkeypatch):
    """The ask is a pending event: a seat that never answers leaves the first plan standing (no V100 stage), nothing waits, no re-cut."""
    from flliper.srt import formhp_pf2b_gate as G

    calls = []
    _fake_plan(monkeypatch, calls)
    with Peer(silent=True) as p3, Peer(silent=True) as p4:
        _two_v100(p3, p4, prime=False)
        ep = G.Episode(26880, 0)
        t0 = time.perf_counter()
        G._plan_into(ep, [13440, 13440])
        assert time.perf_counter() - t0 < 1.5
        assert [c[0] for c in calls] == ["no_v100"] and not any(st.card in S.V100_CARDS for st in ep.plan.stages)


def test_p1_a_first_plan_that_does_not_qualify_is_replaced_by_one_made_without_v100_figures(monkeypatch):
    """The first plan is taken as the alternative ONLY when it carries no V100 stage and has the verdict 'stages'; otherwise the alternative is planned (a third pass, named)."""
    from flliper.srt import formhp_pf2b_gate as G
    from flliper.srt.formhp_pf2b_stages import Stage

    calls = []
    real_plan = {}
    _fake_plan(monkeypatch, calls)
    real_plan["f"] = S.plan

    def plan(rows, prefix0=0, **kw):
        if not calls:                                      # the first plan of the event: no usable plan at all
            calls.append(("first_not_stages", {}))
            return types.SimpleNamespace(verdict="pf2a", reason="no cut fits", stages=[], no_qsa={}, plan_ms=0.0, width=4096, wall_ms=1.0, need_mib={}, limit_mib={})
        return real_plan["f"](rows, prefix0, **kw)

    monkeypatch.setattr(S, "plan", plan)
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4, prime=False)
        ep = G.Episode(26880, 0)
        G._plan_into(ep, [13440, 13440])
        assert [c[0] for c in calls] == ["first_not_stages", "with_v100", "no_v100"], calls
        assert ep.plan_no_v100 is not None and G.P1_STATS["alt_from_first"] == 0 and G.P1_STATS["earned"] == 1


def test_p1_the_counters_are_per_boot_and_on_the_plan_line(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_gate as G

    calls = []
    _fake_plan(monkeypatch, calls)
    caplog.set_level(logging.INFO)
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4, prime=False)
        G._plan_into(G.Episode(26880, 0), [13440, 13440])
        time.sleep(0.1)
        G._plan_into(G.Episode(26880, 0), [13440, 13440])      # the second event: the first event's ask answer was taken at its end, this event's start take gets a (stale or fresh) figure
    lines = [r.getMessage() for r in caplog.records if "plan episode V100 readings" in r.getMessage()]
    assert len(lines) == 2 and "p1_earned=1/1 events" in lines[0] and "alt_from_first=1" in lines[0], lines
    assert G.P1_STATS["events"] == 2


def test_p1_mutant_a_third_planning_pass_is_red(monkeypatch):
    old = "            if getattr(p_first, \"verdict\", \"\") == \"stages\" and not _has_v100_stage(p_first, S):"
    new = "            if False:"
    mut = _load_mutant(SRT / "formhp_pf2b_gate.py", old, new)
    calls = []
    _fake_plan(monkeypatch, calls)
    with Peer(free_mib=9000.0) as p3, Peer(free_mib=9500.0) as p4:
        _two_v100(p3, p4, prime=False)
        ep = mut.Episode(26880, 0)
        mut._plan_into(ep, [13440, 13440])
        with pytest.raises(CAUGHT):
            assert [c[0] for c in calls] == ["no_v100", "with_v100"]
