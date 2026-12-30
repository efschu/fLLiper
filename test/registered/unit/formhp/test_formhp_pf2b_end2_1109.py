# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-end2-1109 A12: the two-phase END (STOP -> FREE) of a PF2b episode -- board page, END cell, 3080 / host state machines.

Spec: (tests E1..E20). Orders of events are checked with a recorder, never with a clock.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import ast
import ctypes
import mmap
import os
import subprocess
import sys
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_end2 as E2
from flliper.srt import formhp_vram_haus as VH


def setup_function(_f):
    E2.reset_for_tests()


def _mm(world=5, extra=0):
    size = E2.page_offset(world) + E2.page_bytes(world) + extra
    return mmap.mmap(-1, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)


# ------------------------------------------------------------------------------------------------------------------------------ E1
def test_e1_page_layout_and_constants():
    assert E2.page_offset(5) == 64 + 256 * 5 + 64
    assert E2.page_bytes(5) == 64 + 64 * 5 and E2.SLOT == 64 and E2.HDR == 64
    assert (E2.OFF_STOP, E2.OFF_FREED, E2.OFF_KEPT, E2.OFF_DEAD, E2.OFF_SEM) == (0, 8, 16, 24, 32)
    assert E2.EP_MASK == 0x3FFFFFFF and E2.MAGIC == int.from_bytes(b"PF2BEND2", "little") and E2.VERSION == 3   # V3: one verdict word
    assert E2.bell_sem_offset(5) == 64 + 256 * 5 + 32
    assert E2.ENV == "FLLIPER_FORMHP_PF2B_END2"


def test_e1_constants_match_ack_bell_and_job_word():
    from flliper.srt import formhp_pf2b_order as O
    from flliper.srt.layers.moe import formhp_ack_bell as B

    assert (E2.BOARD_HDR, E2.BOARD_SLOT, E2.BELL_BYTES, E2.BELL_SEM_OFF) == (B.BOARD_HDR, B.BOARD_SLOT, B.BELL_BYTES, B.BELL_SEM_OFF)
    assert E2.bell_sem_offset(5) == B.bell_offset(5) + B.BELL_SEM_OFF
    assert E2.page_offset(5) == B.bell_offset(5) + B.BELL_BYTES
    assert O.split_job(O.job_word(O.OP_END, E2.EP_MASK + 5))[1] == E2.ep(E2.EP_MASK + 5)


def test_e1_loads_by_path_under_dash_I_with_flliper_forbidden():
    code = (
        "import importlib.abc,importlib.util,sys\n"
        "class F(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'flliper': raise ImportError('flliper forbidden: ' + name)\n"
        "sys.meta_path.insert(0, F())\n"
        "s = importlib.util.spec_from_file_location('e2', %r); m = importlib.util.module_from_spec(s); sys.modules['e2'] = m\n"
        "s.loader.exec_module(m)\n"
        "assert not any(k.split('.')[0] == 'flliper' for k in sys.modules)\n"
        "print(m.page_offset(5), m.on())\n"
    ) % E2.__file__
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-800:]
    assert out.stdout.split() == [str(64 + 256 * 5 + 64), "True"]


def test_e1_ast_no_flliper_import_not_even_lazy():
    tree = ast.parse(open(E2.__file__).read())
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "flliper":
            bad.append(n.lineno)
        if isinstance(n, ast.Import):
            bad += [n.lineno for a in n.names if a.name.split(".")[0] == "flliper"]
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) in ("import_module", "__import__"):
            bad.append(n.lineno)
    assert not bad, f"formhp_pf2b_end2 must not import flliper (lines {bad})"


def test_e1_switch_default_on_and_off_values(monkeypatch):
    monkeypatch.delenv(E2.ENV, raising=False)
    assert E2.on() is True
    for v in ("0", "false", "off", "no"):
        monkeypatch.setenv(E2.ENV, v)
        assert E2.on() is False
    monkeypatch.setenv(E2.ENV, "1")
    assert E2.on() is True


def test_e1_init_at_attach_magic_last_and_posts_work():
    mm = _mm()
    p = E2.End2Page.init_at(mm, 5)
    assert int.from_bytes(mm[E2.page_offset(5): E2.page_offset(5) + 8], "little") == E2.MAGIC
    q = E2.End2Page.attach(mm, 5)
    assert q is not None and q.world == 5
    assert E2.End2Page.attach(mm, 4) is None                     # WORLD mismatch -> no page
    assert E2.End2Page.attach(_mm(5, 0), 5) is None              # never initialised (MAGIC 0)
    small = mmap.mmap(-1, E2.page_offset(5), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    assert E2.End2Page.attach(small, 5) is None                  # too small
    for r in range(5):
        assert q.post(r) is True and q.drain(r) == 1 and q.drain(r) == 0
    p.close(), q.close()


# ------------------------------------------------------------------------------------------------------------------------------ E3
def test_e3_quorum_missing_dead_and_monotone_stop():
    mm = _mm()
    p = E2.End2Page.init_at(mm, 5)
    e = 7
    p.set_stop(1, e)
    p.set_stop(3, e - 1)
    q = p.quorum([1, 3], e)
    assert (q.ok, q.missing, q.dead) == (False, [3], [])
    p.set_dead(3, 12345)
    q = p.quorum([1, 3], e)
    assert (q.ok, q.missing, q.dead) == (False, [3], [3])
    assert p.dead(3) == 12345 and p.dead(1) == 0
    p.set_stop(3, e)
    assert p.quorum([1, 3], e).ok is True
    p.set_stop(1, e - 1)                                          # monotone: an older episode never lowers STOP
    assert p.stop(1) == e
    p.set_freed(1, 4), p.set_freed(1, 3), p.set_kept(2, 9), p.set_kept(2, 2)
    assert (p.freed(1), p.kept(2), p.freed(2), p.kept(1)) == (4, 9, 0, 0)
    p.set_stop(0, E2.EP_MASK + 3)                                 # the job word carries 30 bits
    assert p.stop(0) == 2
    with pytest.raises(IndexError):
        p.stop(5)
    p.close()


def test_e3_note_stop_stores_before_posting_and_posts_owners_except_self():
    from flliper.srt.layers.moe import formhp_ack_bell as B

    mm = _mm()
    bell = B.Bell.init_at(mm, B.bell_offset(5))
    p = E2.End2Page.init_at(mm, 5)
    assert E2.note_stop(3) is False                               # no page registered
    E2.register(p, 1)
    assert E2.page() is p and E2.rank() == 1
    assert E2.note_stop(5) is True
    assert p.stop(1) == 5 and p.stop(2) == 0
    # rank 1 rang the rank bells of rank 0 (the host's side job J, its ONE consumer) and rank 2 -- not its own, and NOT the board's semaphore (P5)
    assert p.drain(1) == 0 and p.drain(2) == 1 and p.drain(0) == 1
    assert bell.drain() == 0
    p.close()


def test_m1_an_old_version_page_does_not_attach():
    mm = _mm()
    E2.End2Page.init_at(mm, 5)
    base = E2.page_offset(5)
    mm[base + 16: base + 24] = (1).to_bytes(8, "little")           # a copy of the module at version 1 wrote this page
    assert E2.End2Page.attach(mm, 5) is None


def test_e3_note_dead_rings_everybody_and_never_raises():
    mm = _mm()
    p = E2.End2Page.init_at(mm, 5)
    assert E2.note_dead(3) is False
    E2.register(p, 0)
    assert E2.note_dead(3) is True
    assert p.dead(3) != 0 and p.dead(4) == 0
    assert [p.drain(r) for r in range(5)] == [1, 1, 1, 1, 1]
    p.close()


# ================================================================================================================================
# shared fakes: one event list for the driver, the page and the control channel
# ================================================================================================================================
import concurrent.futures as _cf
import logging
import math
import threading
import time

import numpy as np

import test_formhp_pf2b_epreg_1109 as ET
import test_formhp_pf2b_exec_1109 as XT
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_frame as FR
from flliper.srt import formhp_pf2b_lease as LS
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt.layers.moe import formhp_ack_bell as BELL
from flliper.srt.layers.moe import formhp_cascade_wake as CW
from flliper.srt.layers.moe import formhp_control as FC

EV: list = []


class RecPage(E2.End2Page):
    """The real page with every store / post of the END2 protocol on the shared event list."""

    def set_stop(self, r, e):
        EV.append(("stop", int(r), int(e)))
        super().set_stop(r, e)

    def set_failed(self, r, e):
        EV.append(("failed", int(r), int(e)))
        super().set_failed(r, e)

    def set_freed(self, r, e):
        EV.append(("freed", int(r), int(e)))
        super().set_freed(r, e)

    def set_kept(self, r, e):
        EV.append(("kept", int(r), int(e)))
        super().set_kept(r, e)

    def set_end(self, e, abort=False):
        EV.append(("end_seq", int(e)))
        super().set_end(e, abort)

    def post(self, r):
        EV.append(("post", int(r)))
        return super().post(r)

    def post_board(self):
        EV.append(("post_board",))
        return super().post_board()


class RecDriver(ET.FakeDriver):
    def fence(self, m, device):
        EV.append(("fence", self.me, m.bdf))
        return types.SimpleNamespace(synchronize=lambda: EV.append(("fence_done", self.me, m.bdf)), query=lambda: True)


class RecDrv(XT._Drv):
    def fence(self, m, device):
        EV.append(("fence", self.me, m.bdf))
        return types.SimpleNamespace(synchronize=lambda: EV.append(("fence_done", self.me, m.bdf)), query=lambda: True)


def _until(pred, timeout=10.0, gap=0.005):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(gap)
    return pred()


def _kinds(name):
    return [e for e in EV if e[0] == name]


@pytest.fixture(autouse=True)
def _end2_reset(monkeypatch):
    EV.clear()
    E2.reset_for_tests()
    X.reset_for_tests()
    OR.reset_for_tests()
    LS.reset_for_tests()
    BT.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_END_FENCE_S", "0.2")
    monkeypatch.delenv(E2.ENV, raising=False)
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    _release_everything()
    BELL.stop_dispatch()
    BELL.reset_for_tests()
    try:
        X._side_pool().submit(lambda: None).result(timeout=20)
    except Exception:  # noqa: BLE001
        pass
    E2.reset_for_tests()
    X.reset_for_tests()
    BT.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0


_PAGES: list = []


def _page(world=5, cls=RecPage):
    pg = cls.init_at(_mm(world), world)
    _PAGES.append(pg)
    return pg


def _release_everything():
    """Teardown: a test that failed midway leaves its side job J / close thread K waiting for a quorum -- every word of every page is raised and
    every bell rung so they finish (a stuck job would block the one-thread pool of every later test and the interpreter's exit)."""
    for pg in _PAGES:
        for r in range(pg.world):
            pg._u64[pg._w(r, E2.OFF_STOP)] = E2.EP_MASK
            pg._u64[pg._w(r, E2.OFF_FREED)] = E2.EP_MASK
        pg._lib.sem_post(ctypes.c_void_p(ctypes.addressof(pg._bell_cell)))
        for r in range(pg.world):
            pg._lib.sem_post(ctypes.c_void_p(pg.sem_addr(r)))
    _PAGES.clear()


# ================================================================================================================================
# E2: the board
# ================================================================================================================================
def _detach():
    from flliper.srt import formhp_detach as d

    return d


def test_e2_board_create_with_end2_size_magic_last_and_rank_sems_cross_the_process_boundary(tmp_path):
    d = _detach()
    W = 5
    b = d.DetachBoard(str(tmp_path / "b.board"), W, create=True)
    try:
        size = os.path.getsize(b.path)
        assert size == 64 + 256 * W + 64 + (64 + 64 * W)
        assert b.end2 is not None and E2.End2Page.attach(b._mm, W) is not None
        assert int.from_bytes(b._mm[E2.page_offset(W): E2.page_offset(W) + 8], "little") == E2.MAGIC
        # an opener attaches; its register() registers the page under its rank
        o = d.DetachBoard(b.path, W, create=False)
        assert o.end2 is not None
        o.register(3)
        assert E2.page() is o.end2 and E2.rank() == 3
        # fork: the child posts rank 2's bell and the board bell through the shared mapping, the parent takes both
        pid = os.fork()
        if pid == 0:
            try:
                ok = o.end2.post(2) and o.end2.post_board()
            finally:
                os._exit(0 if ok else 1)
        _, status = os.waitpid(pid, 0)
        assert os.WEXITSTATUS(status) == 0
        bell2 = BELL.Bell(b.end2.sem_addr(2), keep=b.end2)
        assert bell2.wait(5.0) is True
        assert b.bell.wait(5.0) is True
        o.end2.close(), o.close()
    finally:
        b.end2.close()
        b.close()


def test_e2_magic_is_written_after_every_sem_init(monkeypatch):
    mm = _mm()
    real = E2._libc()
    seen = []

    class Proxy:
        def __getattr__(self, n):
            return getattr(real, n)

        class _SI:
            pass

        @property
        def sem_init(self):
            def f(addr, shared, val):
                seen.append(int.from_bytes(mm[E2.page_offset(5): E2.page_offset(5) + 8], "little"))
                return real.sem_init(addr, shared, val)
            return f

    monkeypatch.setattr(E2, "_LIBC", Proxy())
    E2.End2Page.init_at(mm, 5)
    assert len(seen) == 5 and set(seen) == {0}          # at every sem_init the magic was still 0
    assert int.from_bytes(mm[E2.page_offset(5): E2.page_offset(5) + 8], "little") == E2.MAGIC


def test_e2_switch_zero_board_is_the_board_of_before(tmp_path, monkeypatch, caplog):
    d = _detach()
    W = 5
    monkeypatch.setenv(E2.ENV, "0")
    caplog.set_level(logging.INFO)
    b = d.DetachBoard(str(tmp_path / "off.board"), W, create=True)
    try:
        assert os.path.getsize(b.path) == 64 + 256 * W + 64      # header + slots + the bell page, nothing behind
        assert b.end2 is None
        assert any("FORMHP-PF2B-END2 OFF" in r.getMessage() and f"{E2.ENV}=0" in r.getMessage() for r in caplog.records)
    finally:
        b.close()


def test_e2_on_line_names_the_page(tmp_path, caplog):
    d = _detach()
    caplog.set_level(logging.INFO)
    b = d.DetachBoard(str(tmp_path / "on.board"), 5, create=True)
    try:
        ln = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-PF2B-END2 ON")]
        assert ln and "world=5" in ln[0] and f"page={E2.page_offset(5)}" in ln[0] and "zwei Phasen" in ln[0]
    finally:
        b.end2.close()
        b.close()


def test_e2_peer_dead_ledger_writes_the_death_verdict_and_never_raises(tmp_path):
    d = _detach()
    b = d.DetachBoard(str(tmp_path / "dead.board"), 5, create=True)
    try:
        b.register(0)
        d._peer_dead_ledger(b, {}, 3, "pid 99 is gone")          # no card for the rank: the near-OOM classification returns, the verdict stands
        assert b.end2.dead(3) != 0 and b.end2.dead(1) == 0
        d._peer_dead_ledger(None, {}, 4, "x")                    # a broken board argument: never raises
    finally:
        b.end2.close()
        b.close()


# ================================================================================================================================
# E4: the END cell
# ================================================================================================================================
def test_e4_end_cell_flag_and_decode():
    c = OR.end_cells(1, end2=True)
    assert c.reshape(-1).tolist() == [-4, 1, 1, 0, 0]
    assert OR.end_cells(OR.END_BREAK).reshape(-1).tolist() == [-4, OR.END_BREAK, 0, 0, 0]
    _op, _e, pl = OR.decode(c, OR.job_word(OR.OP_END, 9))
    assert pl["end2"] is True and pl["reason"] == 1
    old = np.array([[-4, 2, 0, 0, 0]], dtype=np.int32)            # a one-word END of an older host
    assert OR.decode(old, OR.job_word(OR.OP_END, 9))[2]["end2"] is False
    assert OR.END_FLAG_END2 == 1


def test_e4_the_shared_decoder_reads_the_end2_flag_of_the_hosts_end_cell():
    """S5a (Ein Code): the V100 peer decodes with formhp_pf2b_order.decode like every other rank (no second decoder to agree with)."""
    pl = OR.decode(OR.end_cells(1, end2=True), OR.job_word(OR.OP_END, 9))[2]
    assert pl["end2"] is True


def test_e4_v100_end2_capable():
    v = E2.VERSION
    assert OR.v100_end2_capable([{"pf2b_end2": 1, "pf2b_end2_ver": v, "rank": 3}, {"pf2b_end2": 1, "pf2b_end2_ver": v, "rank": 4}])[0] is True
    ok, why = OR.v100_end2_capable([{"pf2b_end2": 1, "pf2b_end2_ver": v, "rank": 3}, {"rank": 4}])
    assert not ok and f"v100 peer without two-phase END VERSION {v} on 4 (pf2b_end2=0 pf2b_end2_ver=-" in why
    assert OR.v100_end2_capable([{"pf2b_end2": "x", "rank": 3}])[0] is False
    ok, why = OR.v100_end2_capable([{"pf2b_end2": 1, "pf2b_end2_ver": v - 1, "rank": 3}])          # a V2 peer: capable flag but another page version
    assert not ok and f"pf2b_end2_ver={v - 1}" in why and "update the peer tree" in why
    ok, why = OR.v100_end2_capable([{"pf2b_end2": 0, "pf2b_end2_ver": v, "pf2b_end2_why": "VERSION page=2 module=3", "rank": 3}])
    assert not ok and "why=VERSION page=2 module=3" in why


# ================================================================================================================================
# the 3080: a stage service with a lent region, the page and a deferred close pool
# ================================================================================================================================
class DeferPool:
    """The service's close pool, but the job runs when the test says (so the round thread's part can be looked at alone)."""

    def __init__(self):
        self.jobs, self.threads = [], []

    def submit(self, fn, *a, **k):
        fut = _cf.Future()
        self.jobs.append((fn, a, k, fut))
        return fut

    def run(self):
        for fn, a, k, fut in self.jobs:
            def go(fn=fn, a=a, k=k, fut=fut):
                try:
                    fut.set_result(fn(*a, **k))
                except BaseException as exc:  # noqa: BLE001
                    fut.set_exception(exc)
            t = threading.Thread(target=go, name="pf2b-region-close-test", daemon=True)
            t.start()
            self.threads.append(t)
        self.jobs = []

    def join(self, timeout=10):
        for t in self.threads:
            t.join(timeout)


def _world3080():
    arenas = {ET.BDF[r]: torch.zeros(64 << 20, dtype=torch.uint8) for r in range(3)}
    nxt = {ET.BDF[r]: 0 for r in range(3)}

    def cfg(rank):
        drv = RecDriver(ET.BDF[rank], arenas, nxt, EV)
        return EPR.EpisodeConfig(rank=rank, tp_world=3, host_rank=0, ms=None, capacity=BT.Capacity(manifest_bytes=64 * 1024),
                                 bdfs={r: ET.BDF[r] for r in range(3)}, driver_factory=lambda d=drv: d)
    return cfg


def _svc(monkeypatch, *, rank=1, episode=11, lent=True, built=True, order_end=True):
    """-> svc, page, pool. The page is registered as ``rank``; LEND opened this rank's region (writers {the other two cards}); a fake build is
    armed for ``episode`` (teardown records "release")."""
    page = _page()
    E2.register(page, rank)
    pool = DeferPool()
    monkeypatch.setitem(SV._CLOSE, "pool", pool)
    cfg = _world3080()
    BT.install(cfg(rank))
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=rank, geometry=types.SimpleNamespace(host_rank=0)), device=None)
    svc = SV.WorkerStageService(rt, rank=rank, timeout_s=10.0)
    OR.register_peer_handler(svc.handler)
    svc._end2_drain = lambda b: EV.append(("drain",)) or 0
    if lent:
        hc = cfg(0)
        lay = EPR.layout(ET.plan(), 3, manifest_bytes=64 * 1024)
        host_own = EPR.host_open(hc, lay, {1: ET.BDF[1], 2: ET.BDF[2]}, episode=episode)
        cards = [OR.CardCell(r, *EPR.pack_bdf(ET.BDF[r])) for r in (0, 1, 2)]
        regs = [OR.RegionCell(0, w, o, lay.total(0)) for w, o in host_own.offsets.items()]
        cells = OR.lend_cells(episode, {1: lay.total(1), 2: lay.total(2)}, cards, regs, lease_offset=lay.part(0, "lease").offset,
                              lease_slot=EPR.LEASE_SLOT)
        h = OR.peer_apply(cells, OR.job_word(OR.OP_LEND, episode))
        assert h.done.wait(10) and h.nack_reason is None
        svc._host_own = host_own
    if built:
        b = SV.StageBuild(order=None, passes=None, workers=[], ms=None)
        b.teardown.append(lambda: EV.append(("release",)))
        svc.built, svc.episode = b, episode
    EV.clear()
    return svc, page, pool


def _end(svc, episode=11, code=None):
    return OR.peer_apply(OR.end_cells(OR.END_DONE if code is None else code, end2=True), OR.job_word(OR.OP_END, episode))


def _writers_stop(page, rank, ranks, e=11):
    for w in ranks:
        page.set_stop(w, e)
    page.post(rank)


# ------------------------------------------------------------------------------------------------------------------------------ E5
def test_e5_3080_end2_acks_at_once_and_k_runs_in_the_documented_order(monkeypatch):
    svc, page, pool = _svc(monkeypatch)
    assert _end(svc) is None                                       # the handler's answer = the control ack goes out now
    assert EV == [] and len(pool.jobs) == 1                        # the round thread: no unmap, no free, no fence, no drain, no store
    assert svc.built is None and svc.lent is None                  # detached (O(1)); nothing queued is waited for here
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV and ("post", 2) in EV)
    i = {k: EV.index(k) for k in [("drain",), ("release",), ("fence", ET.BDF[1], ET.BDF[0]), ("unmap", ET.BDF[1], ET.BDF[0]),
                                  ("stop", 1, 11), ("post", 0), ("post", 2)]}
    assert i[("drain",)] < i[("release",)] < i[("fence", ET.BDF[1], ET.BDF[0])] < i[("unmap", ET.BDF[1], ET.BDF[0])] < i[("stop", 1, 11)]
    assert i[("stop", 1, 11)] < i[("post", 0)] < i[("post", 2)]                          # the host's J (rank bell 0) first, then the other 3080
    assert ("fence_done", ET.BDF[1], ET.BDF[0]) in EV and EV.index(("fence_done", ET.BDF[1], ET.BDF[0])) < i[("unmap", ET.BDF[1], ET.BDF[0])]
    # the quorum is not there (host and the other 3080 are silent): NO free, no FREED
    time.sleep(0.4)
    assert not _kinds("free") and not _kinds("freed")
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()
    j = {k: EV.index(k) for k in [("stop", 1, 11), ("freed", 1, 11)]}
    free = [e for e in EV if e[0] == "free"]
    assert len(free) == 1 and j[("stop", 1, 11)] < EV.index(free[0]) < j[("freed", 1, 11)]
    assert EV[-1] == ("post", 0) and EV.index(("freed", 1, 11)) < len(EV) - 1             # FREED is rung to the host's J
    assert svc.lease_lines and "end2=1" in svc.lease_lines[-1] and page.freed(1) == 11


def test_e5_mutant_guard_free_before_quorum_would_be_seen(monkeypatch):
    """the test above fails for a service that frees at the END (A11): here the A11 handler path (no flag) frees without any quorum."""
    svc, page, pool = _svc(monkeypatch)
    OR.peer_apply(OR.end_cells(OR.END_DONE), OR.job_word(OR.OP_END, 11))          # no END2 bit: today's path
    pool.run()
    pool.join()
    assert _kinds("free") and not _kinds("stop")                                   # freed at the END, no STOP word, no quorum: the old behaviour


# ------------------------------------------------------------------------------------------------------------------------------ E6
def test_e6_free_needs_every_writer_warn_after_the_bound_then_free(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    svc, page, pool = _svc(monkeypatch)
    page.set_stop(0, 11)                                           # the host stopped, the other 3080 did not -- on the page BEFORE this rank's END: under load (13.11.) a stop set after
    _end(svc)                                                      # ("stop", 1, 11) could come later than the 0.2 s bound and the WAIT line then named missing=[0, 2]
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV)
    page.post(1)
    assert _until(lambda: any("FORMHP-PF2B-END2 WAIT" in r.getMessage() for r in caplog.records), 5.0)
    w = [r.getMessage() for r in caplog.records if "FORMHP-PF2B-END2 WAIT" in r.getMessage()]
    assert len(w) == 1 and "missing=[2]" in w[0] and "after_s=0.2" in w[0]       # ONE warn, the missing rank named
    assert not _kinds("free")
    time.sleep(0.3)
    assert len([r for r in caplog.records if "FORMHP-PF2B-END2 WAIT" in r.getMessage()]) == 1     # a one-shot, not a clock
    page.set_stop(2, 11)
    page.post(1)
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()
    fr = [r.getMessage() for r in caplog.records if "FORMHP-PF2B-END2 FREE" in r.getMessage()]
    assert fr and "writers=[0, 2]" in fr[0] and "quorum_ms=" in fr[0] and "wakes=" in fr[0] and "mib=" in fr[0]


# ------------------------------------------------------------------------------------------------------------------------------ E7
def test_e7_lend_only_rank_stops_after_the_host_mapping_unmap(monkeypatch):
    svc, page, pool = _svc(monkeypatch, built=False)
    assert _end(svc) is None and EV == []
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV)
    assert EV.index(("fence", ET.BDF[1], ET.BDF[0])) < EV.index(("unmap", ET.BDF[1], ET.BDF[0])) < EV.index(("stop", 1, 11))
    assert ("release",) not in EV                                  # no stage was built: nothing to tear down
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()


def test_e7_rank_without_lend_or_stage_stops_at_the_round_thread_with_no_device_call(monkeypatch):
    svc, page, pool = _svc(monkeypatch, lent=False, built=False)
    assert _end(svc) is None
    assert page.stop(1) == 11 and not pool.jobs                   # STOP written right there
    assert [e for e in EV if e[0] not in ("stop", "post", "freed")] == []                 # no device call
    assert ("post", 2) in EV and ("post", 1) not in EV
    assert page.freed(1) == 11 and ("post", 0) in EV            # review P6: "I hold no region of e" is FREED too (a NACKed LEND would leave the host in C2)


# ------------------------------------------------------------------------------------------------------------------------------ E8
def test_e8_run_pass_remembers_the_threads_that_outlived_timeout(monkeypatch):
    svc, page, pool = _svc(monkeypatch, lent=False)
    gate = threading.Event()

    class Blocker:
        l0, l1 = 10, 20
        out_select = None
        clock = {"wait_ms": 0.0, "compute_ms": 0.0, "send_ms": 0.0}

        def run_blocks(self, blocks):
            gate.wait(30)

    o = OR.order_from_plan([("5090", 0, 10), ("3080a", 10, 20), ("v100a", 20, 30), ("5090", 30, 40), ("3080b", 40, 48)], 16, 2, episode=11)
    bt = types.SimpleNamespace(extend_seq_lens_cpu=[20], extend_prefix_lens_cpu=[0], rids=["A"], req_pool_indices=torch.arange(1))
    PS = SV.__dict__["PS"] if "PS" in SV.__dict__ else __import__("flliper.srt.formhp_pf2b_passes", fromlist=["x"])
    hpb = PS.EpisodePasses(16, 48, episode=11).pass_blocks(PS.pass_reqs_from_batch(bt), last=False)
    b = SV.StageBuild(order=o, passes=PS.EpisodePasses(16, 48, episode=11, max_reqs=o.max_reqs), workers=[Blocker()], ms=None)
    svc.built, svc.episode, svc.timeout_s = b, 11, 0.3
    svc.go.append({"pass_no": 0, "n_blocks": len(hpb.blocks), "last": False, "blocks": hpb.blocks, "logit_rows": hpb.logit_rows})
    with pytest.raises(SV.StageServiceError, match="still run after"):
        svc.run_pass("mr", bt)
    assert len(svc.stuck) == 1 and svc.stuck[0][0] == 11 and svc.stuck[0][1][0].is_alive() and svc.stuck[0][2] is b
    gate.set()
    svc.stuck[0][1][0].join(5)


def test_e8_stuck_thread_withholds_the_stop_word_until_it_ends(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    svc, page, pool = _svc(monkeypatch)
    gate = threading.Event()
    th = threading.Thread(target=lambda: gate.wait(30), name="pf2b-stage", daemon=True)
    th.start()
    fb = types.SimpleNamespace(release_waits=lambda: EV.append(("release_waits",)) or 1)
    svc.stuck = [(11, [th], fb)]
    assert _end(svc) is None                                       # the control ack goes out regardless
    assert svc.stuck == []                                         # handed to K
    pool.run()
    assert _until(lambda: ("release_waits",) in EV)
    assert _until(lambda: any("stuck=1 stop=withheld" in r.getMessage() for r in caplog.records), 5.0)
    assert page.stop(1) == 0 and not _kinds("stop")                # no STOP while the thread lives
    gate.set()
    assert _until(lambda: ("stop", 1, 11) in EV)
    st = [r.getMessage() for r in caplog.records if "END2 STOP card=" in r.getMessage()]
    assert st and "stuck=1" in st[-1] and "stop=ok" in st[-1]
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()


def test_e8_mutant_guard_stop_despite_a_live_thread_is_seen(monkeypatch):
    """the withheld-STOP test above is the guard; here the same wiring without any stuck thread writes the STOP at once (nothing withheld)."""
    svc, page, pool = _svc(monkeypatch)
    svc.stuck = []
    _end(svc)
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV)


# ------------------------------------------------------------------------------------------------------------------------------ E14 (3080)
def test_e14_3080_keeps_its_region_when_a_writer_is_dead(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    svc, page, pool = _svc(monkeypatch)
    _end(svc)
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV)
    page.set_stop(0, 11)
    page.set_dead(2, 123)                                          # the other 3080 died without a STOP word
    page.post(1)
    assert _until(lambda: ("kept", 1, 11) in EV)
    pool.join()
    assert not _kinds("free") and not _kinds("freed") and page.kept(1) == 11 and page.freed(1) == 0
    assert EV[-1] == ("post", 0)
    err = [r for r in caplog.records if r.levelno >= logging.ERROR and "KEPT" in r.getMessage()]
    assert err and "dead=[2]" in err[0].getMessage()


# ------------------------------------------------------------------------------------------------------------------------------ E18 (3080)
def test_e18_no_end2_wait_on_the_round_thread_3080(monkeypatch):
    seen = []
    real = BELL._wait_until_sem
    monkeypatch.setattr(BELL, "_wait_until_sem", lambda *a, **k: seen.append(threading.current_thread().name) or real(*a, **k))
    svc, page, pool = _svc(monkeypatch)
    main = threading.current_thread().name
    _end(svc)
    assert seen == []                                              # the handler (round thread) waited for nothing
    pool.run()
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()
    assert seen and all(n != main and n.startswith("pf2b-region-close") for n in seen)


def test_e18_the_real_close_pool_thread_is_named_pf2b_region_close():
    assert SV._close_pool()._thread_name_prefix == "pf2b-region-close"
    assert X._side_pool()._thread_name_prefix == "pf2b-v100w"


# ================================================================================================================================
# the host
# ================================================================================================================================
class End2Ctl(XT._PeerCtl):
    """The control channel + the two 3080s as in-process fakes: LEND opens their regions; an END is NOT answered with an immediate free -- the
    test plays the peers' phases (``peer_stop`` / ``peer_free``). Every send records its thread."""

    def __init__(self, cfgs, page):
        super().__init__(cfgs)
        self.page, self.threads, self.end_cells_seen = page, [], []

    def send(self, cells, fp, *, kind, job):
        self.threads.append(threading.get_ident())
        op, _e = OR.split_job(job)
        if op == OR.OP_END:
            self.end_cells_seen.append(cells.copy())
            EV.append(("END",))
            return XT.FakeControl.send(self, cells, fp, kind=kind, job=job)
        return super().send(cells, fp, kind=kind, job=job)

    def peer_stop(self, r, e):
        own, maps = self.peers[r]
        EPR.unmap_all(self.cfgs[r].driver(), maps)
        self.page.set_stop(r, e)
        self.page.post(0)

    def peer_free(self, r, e):
        own, maps = self.peers[r]
        EPR.free_own(own)
        self.page.set_freed(r, e)
        self.page.post(0)


def _host_world(monkeypatch, *, page=True):
    arenas = {b: torch.zeros(16 << 20, dtype=torch.uint8) for b in XT._BDF.values()}
    nxt = {b: 0 for b in XT._BDF.values()}
    cfgs = {}
    for r in range(3):
        d = RecDrv(XT._BDF[r], arenas, nxt, EV)
        cfgs[r] = EPR.EpisodeConfig(rank=r, tp_world=3, host_rank=0, ms=None, capacity=BT.Capacity(manifest_bytes=64 * 1024),
                                    bdfs=dict(XT._BDF), driver_factory=lambda d=d: d)
    regs = {"state": XT.RG.RegionSpec(XT.RG.REGION["state"], (8192, 8192, 0), ()), "hand": XT.RG.RegionSpec(XT.RG.REGION["hand"], (4096, 4096, 0), ()),
            "req": XT.RG.RegionSpec(XT.RG.REGION["req"], (0, 4096, 4096), ())}
    monkeypatch.setattr(XT.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=XT._all_routes(segs), regions=regs))
    pg = _page()
    if page:
        E2.register(pg, 0)
    BELL.reset_for_tests()
    # the board's bell (the END2 page's rank-0 side waits on it, like production): registered as THIS process's bell, NO dispatcher running
    bell = BELL.Bell(ctypes.addressof(pg._bell_cell), keep=pg)
    pg._lib.sem_init(ctypes.addressof(pg._bell_cell), 1, 0)
    BELL.register_board(pg._u64, 5, bell)
    return cfgs, End2Ctl(cfgs, pg), pg


def _ready(monkeypatch, **kw):
    cfgs, ctl, pg = _host_world(monkeypatch, page=kw.pop("page", True))
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap(), control=ctl, boot=cfgs[0], **kw)
    return ex, ep, ctl, holder, haus, pg, cfgs


def _record_book(monkeypatch):
    real = B.end
    monkeypatch.setattr(B, "end", lambda b, **k: (EV.append(("book_end", k.get("part", "all"))), real(b, **k))[1])


def _host_free_count():
    return len([e for e in EV if e[0] == "free" and e[1] == XT._BDF[0]])


# ------------------------------------------------------------------------------------------------------------------------------ E9
def test_e9_host_two_phase_end_order_and_the_return_after_both_owners_freed(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _record_book(monkeypatch)
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    assert run.end2 is True
    EV.clear()
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    ep.pf2b_deferred = True                                         # what the gate sets when episode_ended answers "release pending"
    flags = [int(c[0][2]) for c in ctl.end_cells_seen]
    assert flags == [1]                                             # the END carries the END2 bit
    assert ("book_end", "hold") in EV and ("book_end", "haus") not in EV      # the cascade lock leaves with the record (C1), nothing else
    assert _until(lambda: ("stop", 0, run.episode) in EV)
    # C1: every mapping of a 3080 region fenced then unmapped, THEN the host's STOP word
    s = EV.index(("stop", 0, run.episode))
    for r in (1, 2):
        f, fd, u = (EV.index((k, XT._BDF[0], XT._BDF[r])) for k in ("fence", "fence_done", "unmap"))
        assert f < fd < u < s
    assert ("post", 1) in EV[s:] and ("post", 2) in EV[s:]
    # C2: no host free before the quorum (3080a / 3080b have not stopped): the region stays; the booking is NOT back
    time.sleep(0.4)
    assert _host_free_count() == 0 and run.close_phase == "C2" and not haus[2].ends and B._HOST_EXTRA["mib"] > 0.0
    assert ex.closing and ex.closing[0] is run and not ex.tick("ack") == 0
    ctl.peer_stop(1, run.episode)
    time.sleep(0.2)
    assert _host_free_count() == 0                                  # ONE writer is not the quorum
    ctl.peer_stop(2, run.episode)
    assert _until(lambda: _host_free_count() == 1)
    fr = EV.index(("free", XT._BDF[0], [e for e in EV if e[0] == "free" and e[1] == XT._BDF[0]][0][2]))
    assert EV.index(("stop", 2, run.episode)) < fr
    # the leases / booking go back only at C3, after the owners' FREED[1], FREED[2]
    time.sleep(0.3)
    assert run.close_phase == "C2" and not haus[2].ends and ("book_end", "haus") not in EV
    ctl.peer_free(1, run.episode)
    time.sleep(0.2)
    assert run.close_phase == "C2"
    ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")
    assert ex.tick("ack") == 0 and run.close_phase == "done" and not ex.closing and run.close_done
    assert ("book_end", "haus") in EV and haus[2].ends and not run.close_pending
    ls = [r.getMessage() for r in caplog.records if "FORMHP-PF2B-LEASE episode=" in r.getMessage()]
    assert ls and "end2=1" in ls[-1] and "c1_ms=" in ls[-1] and "c2_ms=" in ls[-1] and "c3_ms=" in ls[-1] and "resend=none" in ls[-1]
    assert "wait=bell" in ls[-1] and "uncovered=0" in ls[-1] and "fence=" not in ls[-1]       # the event, never the poll (no dispatcher here)
    assert any("END2 FREE card=5090 rank=0" in r.getMessage() for r in caplog.records)
    assert any("END2 STOP card=5090 rank=0" in r.getMessage() and "stop=ok" in r.getMessage() for r in caplog.records)


def test_e9_own_event_is_waited_for_before_the_stop_word(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    gate = threading.Event()
    ev = types.SimpleNamespace(query=lambda: gate.is_set(), synchronize=lambda: gate.wait(30))
    monkeypatch.setattr(X, "_own_event", lambda own: (ev, False))
    ep.ended = True
    EV.clear()
    run = ex.run
    ex.on_forward(XT.MR, XT.batch([5]))
    time.sleep(0.4)
    assert not _kinds("unmap") and not _kinds("stop") and _host_free_count() == 0     # the host's queued work is not done: nothing moves
    gate.set()
    assert _until(lambda: _kinds("stop"))
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


# ------------------------------------------------------------------------------------------------------------------------------ E10
def test_e10_no_new_episode_before_c3_and_c3k_refuses_every_later_one(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    assert _until(lambda: run.close_phase == "C2")
    asks = len(haus[1].asks)
    ep2 = XT.FakeEp(XT.plan_of([("5090", 0, 4), ("3080a", 4, 8)]))
    holder["ep"] = ep2
    assert ex.on_forward(XT.MR, XT.batch([8])) is None and ex.run is None and len(haus[1].asks) == asks      # still closing: no booking over it
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")
    ex.on_forward(XT.MR, XT.batch([8]))                              # C3 returns, then the new attempt starts
    assert not ex.closing and ex.run is not None and ex.run.ep is ep2


def test_e10_c3k_dead_writer_keeps_the_region_leases_stay_and_every_episode_is_refused(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _record_book(monkeypatch)
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    EV.clear()
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    assert _until(lambda: run.close_phase == "C2")
    ctl.peer_stop(1, run.episode)
    pg.set_dead(2, 5)                                                # the other 3080 died without a STOP word (PeerHealthMonitor)
    pg.post(0)
    assert _until(lambda: run.close_phase == "C3K")
    # E14 (host): the host region is KEPT, an ERROR names the dead rank, the leases stay booked
    assert _host_free_count() == 0 and pg.kept(0) == run.episode and run.close_kept and run.kept_dead == [2]
    assert ("book_end", "haus") not in EV and not haus[2].ends
    assert any(r.levelno >= logging.ERROR and "KEPT card=5090" in r.getMessage() and "dead=[2]" in r.getMessage() for r in caplog.records)
    ex.tick("ack")
    assert ex.closing and run.close_pending                          # stays in closing for ever
    ep2 = XT.FakeEp(XT.plan_of([("5090", 0, 4), ("3080a", 4, 8)]))
    holder["ep"] = ep2
    for _ in range(3):
        assert ex.on_forward(XT.MR, XT.batch([8])) is None and ex.run is None
    msgs = [r.getMessage() for r in caplog.records if "keeps regions (dead rank 2)" in r.getMessage()]
    assert len(msgs) == 1                                            # named once


# ------------------------------------------------------------------------------------------------------------------------------ E11 (O3)
def test_e11_busy_end_is_resent_at_the_first_record_site_after_the_ack_event(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    X.reset_for_tests(ex)                                            # the module-level seam (closing_due / tick) sees THIS executor
    assert XT._drive(ex, XT.batch([8])) is not None
    ctl.busy = True                                                  # the ARM / GO record is still out: no record can go
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    run = ex.run if ex.run is not None else ex.closing[0]
    assert run.close_phase == "C0" and not ctl.end_cells_seen and ex.closing
    assert ex.tick("tick") == 1 and not ctl.end_cells_seen          # a bare tick while busy sends nothing
    # the ack EVENT: the A15 dispatcher's subscriber notifies the cascade wake; the cascade's _advance (scheduler thread) is the record site
    CW.notify("ack")
    assert CW.pending() > 0
    sched = threading.get_ident()
    ctl.busy = False

    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    me = types.SimpleNamespace(_commit_fence=lambda: None, _pf2b_swap=None, _prerow=None, _cancel=True, yield_to_kv=lambda: None, skips={})
    SC.CascadeSwapDriver._advance(me)
    assert len(ctl.end_cells_seen) == 1 and ctl.threads[-1] == sched      # sent, from the thread that ran _advance, in the same call
    assert run.resend == "ack" and run.close_phase in ("C1", "C2") and run.end_sent
    assert _until(lambda: run.close_phase == "C2")
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_e11_advance_hook_is_one_module_read_and_one_list_read_without_a_closing_episode(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    calls = []
    monkeypatch.setattr(X, "tick", lambda src="tick": calls.append(src) or 0)
    X.reset_for_tests(None)
    me = types.SimpleNamespace(_commit_fence=lambda: None, _pf2b_swap=None, _prerow=None, _cancel=True, yield_to_kv=lambda: None, skips={})
    SC.CascadeSwapDriver._advance(me)
    assert calls == []                                               # nothing closing: tick is not even called


def test_e11_closing_due_follows_the_phase(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    X.reset_for_tests(ex)
    assert X.closing_due() is False
    run = types.SimpleNamespace(end2=True, close_phase="C2", close_due=lambda: False)
    ex.closing.append(run)
    assert X.closing_due() is False
    run2 = X.EpisodeRun(XT.FakeEp(XT.plan_of([("5090", 0, 4)])), None, episode=1)
    run2.end2, run2.close_phase = True, "C0"
    ex.closing[:] = [run2]
    assert X.closing_due() is True
    run2.close_phase = "C3"
    assert X.closing_due() is True
    run2.close_phase = "C1"
    assert X.closing_due() is False
    run2.end2 = False
    assert X.closing_due() is True                                   # the A11 retry as before
    ex.closing.clear()


# ------------------------------------------------------------------------------------------------------------------------------ E12 / E13
def _peer_ack(prepare, monkeypatch, env=None):
    posts = []
    monkeypatch.setattr(BELL, "ring_after_flag", lambda ex, dst, **k: posts.append(dst) or "hostfunc")
    if env is None:
        monkeypatch.delenv(BELL.ENV_ALL, raising=False)
    else:
        monkeypatch.setenv(BELL.ENV_ALL, env)
    ex = types.SimpleNamespace(geometry=types.SimpleNamespace(host_rank=0), _put_payload=lambda *a, **k: None, _write_flag=lambda *a, **k: None)
    me = types.SimpleNamespace(tier_map=None, ex=ex, layout=types.SimpleNamespace(ack_fp=lambda s: 0, ack_flag=lambda s: 0), seat=0,
                             _digest_now=lambda: b"fp000000")   # 7xc: relocev S1b _ack computes the digest through the method
    FC.PeerControl._ack(me, 5, b"fp000000", prepare=prepare)
    return posts


@pytest.mark.parametrize("prepare", [False, True])
def test_e12_every_ack_posts_the_bell_with_the_switch_on(prepare, monkeypatch):
    assert _peer_ack(prepare, monkeypatch) == [0]                    # COMMIT / LAND / ROWS / STAGE (prepare=False) post as well


def test_e12_switch_zero_posts_only_for_prepare(monkeypatch):
    assert _peer_ack(False, monkeypatch, env="0") == []
    assert _peer_ack(True, monkeypatch, env="0") == [0]


def test_e12_the_one_bell_switch_name_and_default(monkeypatch):
    """7xc: the A12 name ``..._ALL_KINDS`` is gone, the ack bell has ONE switch, FLLIPER_FORMHP_ACK_BELL_ALL, registered in environ."""
    monkeypatch.delenv(BELL.ENV_ALL, raising=False)
    assert BELL.ENV_ALL == "FLLIPER_FORMHP_ACK_BELL_ALL" and BELL.bell_all_on() is True
    assert not hasattr(BELL, "ALL_KINDS_ENV") and not hasattr(BELL, "post_all_kinds")
    for v in ("0", "false", "off", "no"):
        monkeypatch.setenv(BELL.ENV_ALL, v)
        assert BELL.bell_all_on() is False
    from flliper.srt import environ as ENVIRON

    monkeypatch.delenv(BELL.ENV_ALL, raising=False)
    assert ENVIRON.envs.FLLIPER_FORMHP_PF2B_END2.get() is True and ENVIRON.envs.FLLIPER_FORMHP_ACK_BELL_ALL.get() is True
    assert not hasattr(ENVIRON.envs, "FLLIPER_FORMHP_ACK_BELL_ALL_KINDS")


def test_e13_the_v100_reads_the_same_switch_name():
    """E13 proper (the V100 peer's _ack) is the V100 side's (Umsetzer B, test_formhp_pf2b_v100stage_1109.py); the shared name is pinned here."""
    assert BELL.ENV_ALL == "FLLIPER_FORMHP_ACK_BELL_ALL" and E2.ENV == "FLLIPER_FORMHP_PF2B_END2"


# ------------------------------------------------------------------------------------------------------------------------------ E15
def test_e15_v100_without_the_capability_is_refused_before_the_lend_by_name(monkeypatch):
    """pf2bfix2-1110: the END2 capability is asked of the V100 seats the PLAN USES (this plan: 5090 + 3080a -- no V100 stage, so the unused seats, which write no
    verdict for it, no longer refuse the episode; before they did, which kept every 5090 + 3080 episode on today's path). The refusal itself is the same
    function's (OR.v100_end2_capable), by name and before any record."""
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch, v100_seats=2,
                                                   replies=[{"pf2b_stage": 1, "pf2b_lease": 1, "rank": 3, "bdf": "0000:81:00.0", "pf2b_unused_ok": 1},
                                                            {"pf2b_stage": 1, "pf2b_lease": 1, "rank": 4, "bdf": "0000:82:00.0", "pf2b_unused_ok": 1}])
    assert XT._drive(ex, XT.batch([8])) is not None and ex.run.end2 is True and "two-phase END" not in (ex.run.reason or "")
    ok, why = OR.v100_end2_capable([{"pf2b_stage": 1, "pf2b_lease": 1, "rank": 3}])
    assert not ok and "v100 peer without two-phase END VERSION" in why


def test_e15_switch_zero_is_the_a11_path_without_the_flag(monkeypatch):
    monkeypatch.setenv(E2.ENV, "0")
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    assert ex.run.end2 is False
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    XT._flush()
    assert [int(c[0][2]) for c in ctl.end_cells_seen] == [0]          # END without the bit
    assert not _kinds("stop")                                         # no STOP word, the A11 release freed the regions on END
    assert ex.run is None or ex.run.close_phase == ""


def test_e15_no_page_on_the_board_is_the_a11_path_named_once(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(X, "_END2_NOPAGE", [False])      # (449) "said once" a PROCESS: test_formhp_pf2b_exec_1109 in front of this file had said it
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch, page=False)
    assert XT._drive(ex, XT.batch([8])) is not None
    assert ex.run.end2 is False
    assert any("FORMHP-PF2B-END2 OFF" in r.getMessage() and "no END2 page" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------------------------------------ E16
def test_e16_abort_releases_the_host_waits_before_the_own_event_and_holds_stop_until_it_fired(monkeypatch):
    order = []
    monkeypatch.setattr(XT.FakeWire, "release_waits", lambda self: order.append("release_waits") or 0, raising=False)
    gate = threading.Event()
    ev = types.SimpleNamespace(query=lambda: gate.is_set(), synchronize=lambda: gate.wait(30))
    monkeypatch.setattr(X, "_own_event", lambda own: order.append("ev_own") or (ev, False))
    calls = {"n": 0}

    def boom(blk, l0, l1):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("cuda says no")

    cfgs, ctl, pg = _host_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap(), control=ctl, boot=cfgs[0], stage_fn=boom)
    assert XT._drive(ex, XT.batch([12, 6])) is None                          # S3: caught at the pass boundary, the caller is never broken
    assert order[:2] == ["release_waits", "ev_own"] or order.index("release_waits") < order.index("ev_own")
    assert ctl.end_cells_seen and int(ctl.end_cells_seen[-1][0][1]) == OR.END_ABORT
    run = ex.closing[0]
    time.sleep(0.4)
    assert not _kinds("stop") and _host_free_count() == 0           # ev_own has not fired: no host STOP, no free
    gate.set()
    assert _until(lambda: _kinds("stop"))
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_e16_c1_entry_releases_the_host_waits_before_the_own_event(monkeypatch):
    """A12.4 C0 -> C1 (the END went out, whoever sent it): on ABORT ``wire.release_waits()`` runs BEFORE ``ev_own`` is recorded -- pinned at the C1
    entry itself (the StageAbort branch calls release_waits too, before the send; this is the second, independent place of the order)."""
    order = []
    monkeypatch.setattr(XT.FakeWire, "release_waits", lambda self: order.append("release_waits") or 0, raising=False)
    monkeypatch.setattr(X, "_own_event", lambda own: order.append("ev_own") or (None, False))
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    assert ex.run.wire is not None
    order.clear()
    assert ex.run._send_end(OR.END_ABORT) is None                    # the END goes out: C1 entry, straight from _send_end
    assert order == ["release_waits", "ev_own"]
    run = ex.run
    ex.run._release()
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_e16_wire_release_waits_frees_chains_and_senders():
    freed = []
    ch = types.SimpleNamespace(release_pending=lambda timeout_s=5.0: freed.append(("chain", timeout_s)) or 2)
    rcv = types.SimpleNamespace(chain=ch)
    snd = types.SimpleNamespace(release=lambda: freed.append(("sender",)) or 1)
    w = object.__new__(X.Wire)
    w.cache = {("hand", 1, "r"): rcv, ("hand", 1, "s"): snd}
    assert w.release_waits() == 3 and ("chain", 0) in freed and ("sender",) in freed


def test_e16_flag_handoff_sender_release_writes_the_queued_credit_word(monkeypatch):
    from flliper.srt import formhp_pf2b_link as LK
    from flliper.srt.layers.moe import formhp_pfcpp as PF

    written = []
    monkeypatch.setattr(PF, "release_u32", lambda word, value, **k: written.append(int(value)))
    s = object.__new__(LK.FlagHandoffSender)
    cw = types.SimpleNamespace(view=torch.zeros(1, dtype=torch.int32), addr=1)
    s._waits = {1: (cw, 3)}
    assert s.release() == 1 and written == [3] and s._waits == {}


# ------------------------------------------------------------------------------------------------------------------------------ E17
def test_e17_wait_until_inf_dispatched_waits_without_a_deadline_and_wakes_at_the_post():
    mm = _mm()
    bell = BELL.Bell.init_at(mm, BELL.bell_offset(5))
    BELL.reset_for_tests()
    assert BELL.start_dispatch(bell) and BELL.dispatching(bell)
    flag = {"v": False}
    res = {}

    def waiter():
        t0 = time.monotonic()
        res["ok"] = BELL.wait_until(lambda: flag["v"], math.inf, bell)
        res["dt"] = time.monotonic() - t0

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    time.sleep(0.3)
    assert t.is_alive()                                              # no deadline: still asleep
    flag["v"] = True
    bell.post()
    t.join(5)
    assert res.get("ok") is True and 0.25 < res["dt"] < 3.0
    BELL.stop_dispatch()


def test_e17_wait_until_inf_semaphore_path_uses_wait_blocking(monkeypatch):
    mm = _mm()
    bell = BELL.Bell.init_at(mm, BELL.bell_offset(5))
    BELL.reset_for_tests()
    calls = {"blocking": 0, "timed": 0}
    real_blocking = BELL.Bell.wait_blocking
    monkeypatch.setattr(BELL.Bell, "wait_blocking", lambda self: calls.__setitem__("blocking", calls["blocking"] + 1) or real_blocking(self))
    monkeypatch.setattr(BELL.Bell, "wait", lambda self, t: calls.__setitem__("timed", calls["timed"] + 1) or True)
    flag = {"v": False}
    t = threading.Thread(target=lambda: (time.sleep(0.2), flag.__setitem__("v", True), bell.post()), daemon=True)
    t.start()
    assert BELL.wait_until(lambda: flag["v"], math.inf, bell) is True
    assert calls == {"blocking": 1, "timed": 0}
    t.join(5)


# ------------------------------------------------------------------------------------------------------------------------------ E18 (host)
def test_e18_no_end2_wait_on_the_scheduler_thread_host(monkeypatch):
    names = []
    real = X._end2_wait
    monkeypatch.setattr(X, "_end2_wait", lambda pred, warn: names.append(threading.current_thread().name) or real(pred, warn))
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    main = threading.current_thread().name
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    run = ex.closing[0]
    assert _until(lambda: run.close_phase == "C2")
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")
    assert names and all(n != main and n.startswith("pf2b-v100w") for n in names)
    assert all(t == threading.get_ident() for t in ctl.threads)       # every record of the episode went out on the scheduler thread


# ------------------------------------------------------------------------------------------------------------------------------ E19 (B3)
def _grant(covered, need=100.0):
    return types.SimpleNamespace(ok=bool(covered), wait="", covered_mib=need if covered else need / 4)


def test_e19_region_stays_closed_until_a_covering_grant_then_opens(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert ex.on_forward(XT.MR, XT.batch([8])) is None
    run = ex.run
    assert run.phase == "lendopen" and run.host_open_due is not None
    B.host_extra_bytes()                                             # a bare READ of the extra (the old trigger) opens nothing
    ex.on_forward(XT.MR, XT.batch([8]))
    assert run.host_open_due is not None and run.region_fut is None and not [e for e in EV if e[0] == "alloc" and e[1] == XT._BDF[0]]
    B.note_extra_grant(100.0, _grant(False))                         # asked, NOT granted (covered < need)
    ex.on_forward(XT.MR, XT.batch([8]))
    assert run.host_open_due is not None and run.uncovered == 1 and not [e for e in EV if e[0] == "alloc" and e[1] == XT._BDF[0]]
    B.note_extra_grant(100.0, types.SimpleNamespace(ok=False, wait="", covered_mib=0.0))
    ex.on_forward(XT.MR, XT.batch([8]))
    assert run.host_open_due is not None and run.uncovered == 2
    B.note_extra_grant(100.0, types.SimpleNamespace(ok=True, wait="victims", covered_mib=100.0))   # granted but the prefill must WAIT: not covered yet
    ex.on_forward(XT.MR, XT.batch([8]))
    assert run.host_open_due is not None and run.uncovered == 3
    B.note_extra_grant(100.0, _grant(True))                          # the next ask covers it
    ex.on_forward(XT.MR, XT.batch([8]))
    run.region_fut.result(timeout=10)
    assert [e for e in EV if e[0] == "alloc" and e[1] == XT._BDF[0]]


def test_e19_episode_ending_before_the_grant_refuses_with_the_text(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    ex.on_forward(XT.MR, XT.batch([8]))
    run = ex.run
    B.note_extra_grant(100.0, _grant(False, need=300.0))
    ex.on_forward(XT.MR, XT.batch([8]))
    assert run.uncovered == 1
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([8]))
    assert "5090 household did not cover the episode region" in run.reason and "< need" in run.reason and run.phase == "ended"
    XT._flush()
    assert not [e for e in EV if e[0] == "alloc" and e[1] == XT._BDF[0]] and not ctl.sent


def test_e19_book_note_extra_grant_and_extra_granted():
    g0 = B.extra_grant_gen()
    assert B.extra_granted(g0) is None
    B.note_extra_grant(50.0, types.SimpleNamespace(ok=True, wait="", covered_mib=50.0))
    assert B.extra_granted(g0) is True
    B.note_extra_grant(50.0, types.SimpleNamespace(ok=True, wait="", covered_mib=49.0))
    assert B.extra_granted(g0) is False and B.extra_granted(B.extra_grant_gen()) is None
    assert B.extra_reads() >= 0


def test_e19_chunk_fit_notes_the_grant_only_while_the_extra_stands(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    B._HOST_EXTRA["mib"] = 0.0
    g0 = B.extra_grant_gen()
    CF._pf2b_note_grant(100 << 20, _grant(True))
    assert B.extra_grant_gen() == g0                                 # no extra: nothing noted
    B._HOST_EXTRA["mib"] = 64.0
    CF._pf2b_note_grant(100 << 20, _grant(True))
    assert B.extra_grant_gen() == g0 + 1 and B.extra_granted(g0) is True
    B._HOST_EXTRA["mib"] = 0.0


def test_e19_book_end_parts():
    class H:
        def __init__(self):
            self.ends = []

        def pass_end(self, nxt, event=-1, why="", room_mib=None):
            self.ends.append(why)

    h = H()
    b = B.Booking(True, {2: types.SimpleNamespace()}, 10.0, "granted")
    B._HOST_EXTRA["mib"] = 10.0
    B.end(b, haus_get=lambda c: h, part="hold")
    assert B._HOST_EXTRA["mib"] == 10.0 and not h.ends               # hold: only the cascade lock
    B.end(b, haus_get=lambda c: h, part="haus")
    assert B._HOST_EXTRA["mib"] == 0.0 and h.ends                    # haus: extra 0 + the accounts
    with pytest.raises(ValueError):
        B.end(b, part="x")


# ------------------------------------------------------------------------------------------------------------------------------ E20 (L-1)
def test_e20_aux_salt_differs_from_hand_salt_and_matches_the_formula_and_the_v100():
    for li in range(16):
        for snd in range(5):
            assert FR.aux_salt(li, snd) != FR.salt(li, snd)
            assert FR.aux_salt(li, snd) == (6 << 16) | (li << 8) | snd
    assert FR.KIND_AUX == 6 and FR.KIND_PF2B == 5
    from flliper.srt import formhp_pf2b_compute_1cat as m     # S5a: the V100 stage's salts are the compute part's (one module, imported normally)

    assert all(m.aux_salt(li, snd) == FR.aux_salt(li, snd) for li in range(16) for snd in range(5))


def test_e20_link_salt_per_kind():
    assert X._link_salt("aux", 3, 1) == FR.aux_salt(3, 1)
    for k in ("hand", "kv", "state"):
        assert X._link_salt(k, 3, 1) == X._salt(3, 1) == FR.salt(3, 1)


def _capture(monkeypatch, mod, name):
    got = {}

    class Cap:
        frame_stats = None

        def __init__(self, *a, **k):
            got.update(k)

    monkeypatch.setattr(mod, name, Cap)
    return got


def test_e20_host_wire_receiver_and_3080_wire_use_the_aux_salt(monkeypatch):
    from flliper.srt import formhp_pf2b_link as LK

    got = _capture(monkeypatch, LK, "FlagHandoffReceiver")
    rt = types.SimpleNamespace(nbytes=1 << 16, framed=True)
    w = object.__new__(X.Wire)
    w.cache, w.use, w.W, w.dev, w.timeout_s = {}, {}, 3, None, 5.0
    w.order = types.SimpleNamespace(width=8, depth=2, episode=4)
    w._route = lambda kind, src, dst, li: rt
    w._credit = lambda *a, **k: "cr"
    w.bw = types.SimpleNamespace(view=lambda r, side: torch.zeros(64, dtype=torch.uint8))
    w.chain_factory = lambda name: object()
    w.receiver("aux", 5, 3)
    assert got["frame_salt"] == FR.aux_salt(5, 3) and got["frame_salt"] != FR.salt(5, 3)
    w.cache.clear()
    w.receiver("kv", 5, 3)
    assert got["frame_salt"] == FR.salt(5, 3)
    # the 3080's wire: sender and receiver of the aux link
    gs = _capture(monkeypatch, LK, "FlagHandoffSender")
    sw = object.__new__(SV.StageWire)
    sw.cache, sw.use, sw.W, sw.dev, sw.timeout_s, sw.me = {}, {}, 3, None, 5.0, 1
    sw.order = types.SimpleNamespace(width=8, depth=2, episode=4)
    sw.rp = types.SimpleNamespace(route=lambda kind, a, b, li: rt)
    sw.credit_of = lambda *a, **k: "cr"
    sw.layout = lambda kind, r: XT.X.byte_layout(1024)
    sw.bw = types.SimpleNamespace(view=lambda r, side: torch.zeros(64, dtype=torch.uint8))
    sw.sender("aux", 7, 0)
    assert gs["frame_salt"] == FR.aux_salt(7, 1)


def test_e20_a_framed_aux_receive_verifies_a_v100_tile_with_the_aux_salt_only():
    payload = torch.arange(64, dtype=torch.uint8)
    win = torch.zeros(FR.framed_bytes(64) + 64, dtype=torch.uint8)
    rnd = FR.frame_round(4, 0)
    FR.send(win, payload, rnd, FR.aux_salt(5, 3))                     # what the V100 sends on the aux link
    out = torch.zeros(64, dtype=torch.uint8)
    assert FR.receive(win, 64, rnd, X._link_salt("aux", 5, 3), out, deadline_s=0.05) == 0 and torch.equal(out, payload)
    out2 = torch.zeros(64, dtype=torch.uint8)
    assert FR.receive(win, 64, rnd, FR.salt(5, 3), out2, deadline_s=0.05) != 0       # the old hand salt does not verify it


# ------------------------------------------------------------------------------------------------------------------------------ epreg helpers
def test_epreg_split_close_and_fence_helpers():
    cfg = _world3080()
    drv = cfg(1).driver()
    maps = {0: types.SimpleNamespace(bdf=ET.BDF[0], tensor=None)}
    assert EPR.unmap_all(drv, maps) == [] and ("unmap", ET.BDF[1], ET.BDF[0]) in EV
    ev = EPR.fence(drv, maps[0], None)
    ev.synchronize()
    assert ("fence", ET.BDF[1], ET.BDF[0]) in EV and ("fence_done", ET.BDF[1], ET.BDF[0]) in EV
    assert EPR.fence(types.SimpleNamespace(), maps[0], None) is None             # a driver without a fence: nothing posted
    own = types.SimpleNamespace(close=lambda: EV.append(("own_closed",)) or 0.0)
    ms, errs = EPR.free_own(own)
    assert errs == [] and ("own_closed",) in EV and EPR.free_own(None)[1] == []
    bad = types.SimpleNamespace(close=lambda: 1 / 0)
    assert "free: ZeroDivisionError" in EPR.free_own(bad)[1][0]
    ms, errs = EPR.close_episode(drv, types.SimpleNamespace(close=lambda: 0.0), {})
    assert errs == []


def test_stage_build_release_waits_collects_chains_and_senders():
    freed = []
    ch1 = types.SimpleNamespace(release_pending=lambda timeout_s=5.0: freed.append(("owner", timeout_s)) or 1)
    ch2 = types.SimpleNamespace(release_pending=lambda timeout_s=5.0: freed.append(("rcv", timeout_s)) or 1)
    snd = types.SimpleNamespace(release=lambda: freed.append(("snd",)) or 1)
    b = SV.StageBuild(order=None, passes=None, workers=[], ms=None)
    b.owner = types.SimpleNamespace(chains={2: ch1})
    b.wire = types.SimpleNamespace(cache={("hand", 1, "r"): types.SimpleNamespace(chain=ch2), ("hand", 1, "s"): snd})
    assert b.release_waits() == 3 and ("owner", 0) in freed and ("rcv", 0) in freed and ("snd",) in freed


# ------------------------------------------------------------------------------------------------------------------------------ Zusatzbefund 7xa
def test_boot_credit_region_at_five_owners_meets_the_openers_precondition():
    """``FORMHP-PF2B-REGIONS NOT opened ... formhp-pf2b-credit: precondition ... credit=0.0/0.0/0.0``. The credit
    payload is 80 blocks x 64 B = 5 KiB (0.0 MiB in specs_line) -- NOT a 0-byte region: capacity_specs raises every nonzero size to
    W x CHECK_SLOT_BYTES (b774a640c, in this base), and barlink_user_region refuses an edge whose owner is smaller than
    world x USER_REGION_CHECK_SLOT. Pinned at 5 owners, W = 3, for every rank and every edge, against barlink's own constant by source."""
    import re

    from flliper.srt import formhp_pf2b_regions as G
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    base = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                                  prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=256 << 20,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    ms_all = MultiSenderGeometry(base=base, senders=(0, 1, 2, 3, 4))
    W = 3
    specs = BT.capacity_specs(ms_all, W, cap=BT.Capacity())
    src = open(os.path.join(os.path.dirname(E2.__file__), "distributed", "device_communicators", "barlink_user_region.py")).read()
    slot = int(eval(re.search(r"^USER_REGION_CHECK_SLOT = (.+)$", src, re.M).group(1)))
    assert G.CHECK_SLOT_BYTES == slot
    cr = specs["credit"]
    assert tuple(cr.sizes) == (W * slot,) * W and BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE < W * slot      # raised to the floor, payload smaller
    for kind, s in specs.items():
        for a, b in s.edges:
            assert s.sizes[b] >= W * slot, (kind, a, b)                      # the opener's edge precondition, every region, every edge


def test_episode_layout_has_a_credit_part_on_every_tp_rank_no_boot_region_needed():
    """PF2b-Raum nie beim Boot -- the credit blocks of 5 owners are a PART of every TP rank's EPISODE region
    (formhp_pf2b_epreg.layout), leased with it and freed with it by the two-phase END; boot_open (episode regions on = the default) opens nothing."""
    cfg = _world3080()
    lay = EPR.layout(ET.plan(), 3, manifest_bytes=64 * 1024)
    for r in range(3):
        cp = lay.part(r, "credit")
        assert cp is not None and cp.size == BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE > 0, r
    assert BT.episode_regions_on() is True


# ================================================================================================================================
# R1: an END INSIDE a stage pass -- 3080 checkpoint, host release of the arrival words; J waits on the bell, never polls
# ================================================================================================================================
from flliper.srt import formhp_worker_forward as WF
from flliper.srt import formhp_pf2b_passes as PS
from flliper.srt.layers.moe.formhp_exchange import FormhpPeerGone

import test_formhp_pf2b_order_1109 as OT


class _Pass3080:
    """A 3080 service on the REAL runtime (formhp_worker_forward.FormhpPeerRuntime: real ``serve_layer``, real ``_Cursor``, real exchange spin with its
    liveness hook) in the in-process control world (formhp_control HostControl -> PeerControl over a FabricTransport): its round thread runs
    ``run_pass`` with one host layer; the host never sends a request. One stage thread waits on ``gate`` (= a chain wait for an arrival that never
    comes; ``release_waits`` opens it)."""

    def __init__(self, monkeypatch, *, episode=11, checkpoint=True):
        from flliper.srt.formhp_placement import TIER_PEER1

        self.host, self.host_map, self.peers = OT._world()
        self.ctl = self.peers[1]
        self.page = _page()
        E2.register(self.page, 1)
        self.gate = threading.Event()
        gate = self.gate
        ex1 = self.ctl.ex
        self.gone = threading.Event()
        self.base_live = lambda cp: "the peer is gone (test)" if self.gone.is_set() else None      # the process's own liveness hook (the board's)
        ex1.liveness = self.base_live
        self.rt = WF.FormhpPeerRuntime(ex1, self.ctl.tier_map, TIER_PEER1, lambda layer, h, ids, w: torch.zeros(h.shape[0], 64), deadline_s=20.0,
                                       control=self.ctl)
        self.rt.device = None

        class Blocker:
            l0, l1 = 10, 20
            out_select = None
            clock = {"wait_ms": 0.0, "compute_ms": 0.0, "send_ms": 0.0}

            def run_blocks(self, blocks):
                gate.wait(30)

        self.svc = SV.WorkerStageService(self.rt, rank=1, timeout_s=20.0)
        OR.register_peer_handler(self.svc.handler)
        self.svc._end2_drain = lambda b: 0
        o = OR.order_from_plan([("5090", 0, 10), ("3080a", 10, 20), ("v100a", 20, 30), ("5090", 30, 40), ("3080b", 40, 48)], 16, 2, episode=episode)
        bt = types.SimpleNamespace(extend_seq_lens_cpu=[20], extend_prefix_lens_cpu=[0], rids=["A"], req_pool_indices=torch.arange(1))
        hpb = PS.EpisodePasses(16, 48, episode=episode).pass_blocks(PS.pass_reqs_from_batch(bt), last=False)
        b = SV.StageBuild(order=o, passes=PS.EpisodePasses(16, 48, episode=episode, max_reqs=o.max_reqs), workers=[Blocker()], ms=None)
        b.host_layers = [0]
        b.release_waits = lambda: gate.set() or 1
        b.teardown.append(lambda: EV.append(("release",)))
        self.svc.built, self.svc.episode = b, episode
        self.svc.go.append({"pass_no": 0, "n_blocks": len(hpb.blocks), "last": False, "blocks": hpb.blocks, "logit_rows": hpb.logit_rows})
        self.bt, self.episode = bt, episode
        self.res = {}
        if not checkpoint:     # mutant: the checkpoint reads nothing
            self.svc._end_seen = lambda: False
        EV.clear()

    def start(self, settle=0.3):
        def go():
            t0 = time.monotonic()
            try:
                self.res["rows"] = self.svc.run_pass("mr", self.bt)
            except BaseException as exc:  # noqa: BLE001
                self.res["exc"] = exc
            self.res["dt"] = time.monotonic() - t0

        self.thread = threading.Thread(target=go, name="r1-round-thread", daemon=True)
        self.thread.start()
        time.sleep(settle)          # the pass is in: the round thread spins for the host's request, the stage thread waits on the gate
        assert self.thread.is_alive()

    def send_end(self, code=OR.END_ABORT):
        why, job = OR.host_send(self.host, self.host_map, OR.OP_END, self.episode, OR.end_cells(code, end2=True))
        assert why is None
        return job

    def announce(self, abort=True):
        self.page.set_end(self.episode, abort)

    def host_ends(self, code=OR.END_ABORT):
        """What the host does at END (exec._send_end): the record over the control channel, THEN the board word (with the abort bit)."""
        job = self.send_end(code)
        self.announce(code in (OR.END_ABORT, OR.END_CANCEL))
        return job


def test_p1_p4_a1_end_inside_a_pass_ends_at_the_checkpoint_without_poisoning_the_cursor(monkeypatch, caplog):
    """P1: REAL serve_layer + _Cursor. The host announces an abort while the 3080 waits for the first request of its next window: the pass ends in
    under a second, the cursor stays UNBROKEN on its boundary (the decode round that follows runs), the STOP word follows from K, the control record
    is applied at the next boundary (A1: nothing is spun on the round thread) and acked; verify does not raise."""
    caplog.set_level(logging.INFO)
    p = _Pass3080(monkeypatch)
    p.start()
    t_end = time.monotonic()
    job = p.host_ends()
    p.thread.join(5)
    assert not p.thread.is_alive(), "the pass did not end at the checkpoint"
    assert p.res.get("rows") == 0 and "exc" not in p.res                      # a clean return, not a named failure
    assert time.monotonic() - t_end < 1.0                                     # the round thread is out within one liveness slice
    cur = p.rt._cursor
    assert cur.broken is None and cur.next_layer == 0 and cur._range is None and cur.round == 0      # P1: not poisoned, boundary, host's round count
    assert OR.host_state(p.host, job) == "pending"                            # A1: the record is NOT applied from inside the pass ...
    assert p.ctl.n_applied == 0
    assert p.rt.apply_control() == 1                                          # ... the next round boundary applies it (the real apply_control)
    p.peers[2].apply_pending()                                                # the other 3080 (idle) acks at its boundary
    assert OR.host_state(p.host, job) == "acked"
    p.host.verify(deadline_s=10.0, block=False)                               # the host's 10 s rounds clock: no FormhpControlError
    assert _until(lambda: ("stop", 1, p.episode) in EV, 1.0)                  # K: stage threads released + joined, torn down, STOP written
    assert time.monotonic() - t_end < 1.3
    assert ("release",) in EV and p.page.stop(1) == p.episode
    assert p.svc.episode is None and p.svc.built is None and p.svc.stuck == []
    assert any("PASS-ABORT card=3080a rank=1 episode=11 at=checkpoint" in r.getMessage() for r in caplog.records)
    assert p.svc._end2_open == {}
    # the decode round that follows is NOT dead: serve_layer(0) waits for its request (no FormhpEpochBroken)
    from flliper.srt.layers.moe.formhp_exchange import FormhpPeerGone

    out = {}

    def next_round():
        try:
            p.rt.serve_layer(0)
        except BaseException as exc:  # noqa: BLE001
            out["exc"] = exc

    th = threading.Thread(target=next_round, daemon=True)
    th.start()
    time.sleep(0.3)
    assert th.is_alive() and "exc" not in out                                  # waiting for the host's request, not raising FormhpEpochBroken
    p.gone.set()                                                               # the process's own hook ends the wait: a plain FormhpPeerGone
    th.join(5)
    assert type(out.get("exc")).__name__ == "FormhpPeerGone"


def test_p1_a_pass_ended_in_the_middle_of_a_window_stays_poisoned(monkeypatch):
    """FormhpPassEnded NOT at the first wait of a window (first_wait False): the epoch is undefined, as before."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpPassEnded

    p = _Pass3080(monkeypatch)
    rt = p.rt

    def boom(layer):
        e = FormhpPassEnded(0, "arrival", "x", 0.0)
        e.first_wait = False
        raise e

    rt._serve = boom
    with pytest.raises(FormhpPassEnded):
        rt.serve_layer(0)
    assert rt._cursor.broken is not None


def test_p4_an_end_record_applied_inside_the_pass_tears_nothing_down_until_the_pass_ends(monkeypatch):
    """P4: the record arrives BEFORE the abort word, so the real serve_layer's apply_control (the first host layer of a block) applies it INSIDE
    the pass: no teardown under the running stage (built stays, no K job), the pass is still ended by the checkpoint that reads ``_pass_ep``."""
    p = _Pass3080(monkeypatch)
    pool = DeferPool()
    monkeypatch.setitem(SV._CLOSE, "pool", pool)
    p.send_end()                                                              # the record first ...
    p.start()                                                                 # ... applied by serve_layer's apply_control inside run_pass
    assert p.svc.built is not None and p.svc._end_due is not None and p.svc._end_due[0] == p.episode and p.svc._end_due[2] is True and not pool.jobs and p.svc.episode == p.episode
    assert p.ctl.n_applied == 1                                               # acked by the control channel already
    p.announce()                                                              # now the board word: the checkpoint reads _pass_ep, not the episode
    p.thread.join(5)
    assert not p.thread.is_alive() and p.res.get("rows") == 0
    assert len(pool.jobs) == 1 and p.svc._end_due is None
    pool.run()
    assert _until(lambda: p.page.stop(1) == p.episode)


def test_a1_the_round_thread_spins_on_nothing_after_the_pass():
    assert not hasattr(SV.WorkerStageService, "_ack_end_record")


def test_a2_a_done_end_never_makes_a_pass_look_aborted(monkeypatch, caplog):
    """A2: END(DONE) arrives while the stage threads still join: the abort bit is not set, ``_end_seen`` is False, the pass returns its rows normally."""
    caplog.set_level(logging.INFO)
    p = _Pass3080(monkeypatch)
    p.start()
    p.page.set_end(p.episode, False)                          # DONE: END_SEQ without the abort bit
    assert p.svc._end_seen() is False
    p.gate.set()                                              # the stage thread finishes normally; the round thread would wait for a host request:
    p.gone.set()                                              # end the wait (a plain gone, as a dead host would)
    p.thread.join(5)
    assert not p.thread.is_alive() and "exc" in p.res         # NOT the clean 0: the failure is a failure
    assert not any("PASS-ABORT" in r.getMessage() for r in caplog.records)


def test_a3_the_liveness_hook_answers_only_on_the_round_thread_about_the_host(monkeypatch):
    p = _Pass3080(monkeypatch)
    p.start()
    p.announce()
    got = {}

    def other_thread():
        got["live"] = p.rt.exchange.liveness(0) if p.rt.exchange.liveness is not None else "none"

    # while the round thread is (still) inside the pass its hook is installed; ask from ANOTHER thread, and about ANOTHER counterparty
    th = threading.Thread(target=other_thread)
    p.thread.join(5)
    assert not p.thread.is_alive()
    # after the pass the hook is restored: the previous one (None)
    assert p.rt.exchange.liveness is p.base_live
    # direct: the hook object built by _end_liveness
    svc = p.svc
    svc._pass_ep = p.episode
    with svc._end_liveness():
        live = p.rt.exchange.liveness
        p.page.set_end(p.episode, True)
        assert live(0) is not None and type(live(0)).__name__ == "PassEndedReason"          # this (the round) thread, the host
        assert live(2) is None                                                               # another counterparty (the base hook says nothing)
        th = threading.Thread(target=lambda: got.__setitem__("o", live(0)))
        th.start()
        th.join()
        assert got["o"] is None                                                              # another thread
    svc._pass_ep = None


def test_r1_checkpoint_removed_the_pass_keeps_waiting_and_the_record_stays_unapplied(monkeypatch):
    """the mutant of the first test (checkpoint reads nothing): the pass does not end, no STOP, this rank applied nothing."""
    p = _Pass3080(monkeypatch, checkpoint=False)
    p.start()
    p.host_ends()
    p.thread.join(1.5)
    assert p.thread.is_alive() and not _kinds("stop") and p.ctl.n_applied == 0
    p.gate.set()


def test_r1_the_end_record_after_a_mid_pass_end_writes_no_stop_ahead_of_k(monkeypatch):
    p = _Pass3080(monkeypatch)
    pool = DeferPool()
    monkeypatch.setitem(SV._CLOSE, "pool", pool)
    p.start()
    p.host_ends()
    p.thread.join(5)
    assert not p.thread.is_alive() and len(pool.jobs) == 1 and p.page.stop(1) == 0      # K is queued, not run: no STOP yet
    # the END record arrives at the boundary: only the ack, no STOP word
    assert p.rt.apply_control() == 1
    assert p.page.stop(1) == 0 and len(pool.jobs) == 1
    pool.run()
    assert _until(lambda: p.page.stop(1) == p.episode)


def test_r1_end_before_the_pass_is_seen_at_the_first_micro_batch_edge(monkeypatch):
    p = _Pass3080(monkeypatch)
    p.page.set_end(p.episode, True)                                           # the abort is already announced when the pass starts
    t0 = time.monotonic()
    rows = p.svc.run_pass("mr", p.bt)
    assert rows == 0 and time.monotonic() - t0 < 1.0
    assert _until(lambda: p.page.stop(1) == p.episode, 2.0)


def test_r1_normal_end_record_at_the_boundary_acks_and_verify_stays_green(monkeypatch):
    """§4 case 1: DONE after the passes -> the END record is applied at the next boundary, acked; no mid-pass machinery involved."""
    p = _Pass3080(monkeypatch)
    p.svc.built, p.svc.episode = None, None                                   # no pass in flight
    why, job = OR.host_send(p.host, p.host_map, OR.OP_END, p.episode, OR.end_cells(OR.END_DONE, end2=True))
    assert why is None
    assert p.ctl.apply_pending() == 1 and p.peers[2].apply_pending() == 1
    assert OR.host_state(p.host, job) == "acked" and p.host.verify(deadline_s=10.0, block=False) is True
    assert p.page.stop(1) == p.episode                                        # a rank with nothing of the episode: STOP at once


def test_r1_verify_deadline_semantics_rounds_clock():
    """§4 case 4: an unacked STAGE record raises after deadline_s OF ROUNDS; an idle gap re-arms the clock instead."""
    from flliper.srt.layers.moe import formhp_control as C

    host, host_map, peers = OT._world()
    why, job = OR.host_send(host, host_map, OR.OP_END, 5, OR.end_cells(OR.END_ABORT, end2=True))
    assert why is None
    t = {"now": host.t_sent}
    real_time = C.time
    try:
        C.time = types.SimpleNamespace(monotonic=lambda: t["now"], monotonic_ns=real_time.monotonic_ns, perf_counter=real_time.perf_counter,
                                       time=real_time.time, sleep=real_time.sleep)
        for _ in range(14):                       # a round every 0.9 s (< ACK_IDLE_GAP_S): the clock accumulates
            t["now"] += 0.9
            if t["now"] - host.t_sent > 10.0:
                with pytest.raises(C.FormhpControlError, match="not acked by every peer 10.0 s of rounds"):
                    host.verify(deadline_s=10.0, block=False)
                break
            assert host.verify(deadline_s=10.0, block=False) is False
        else:
            raise AssertionError("verify never raised")
        host2, hm2, _p2 = OT._world()
        OR.host_send(host2, hm2, OR.OP_END, 5, OR.end_cells(OR.END_ABORT, end2=True))
        t["now"] = host2.t_sent + 30.0                                            # an idle pause (no round for 30 s): re-armed, no raise
        assert host2.verify(deadline_s=10.0, block=False) is False
    finally:
        C.time = real_time


def test_p9_an_arm_or_lend_in_construction_suspends_the_ten_second_clock_once(caplog):
    """P9: "LEND / ARM im Bau": a peer answers these records after its build (a first episode: captures, JIT) -- verify does not raise, warns ONCE; END / GO
    keep the 10-s clock. The two op numbers are pinned to formhp_pf2b_order."""
    from flliper.srt.layers.moe import formhp_control as C

    assert C.STAGE_BUILD_OPS == {OR.OP_LEND: "LEND", OR.OP_ARM: "ARM"}
    caplog.set_level(logging.WARNING)
    real_time = C.time
    for op, cells, ok in ((OR.OP_ARM, OR.arm_cells(OR.order_from_plan(OT.SEGS, 2048, 2, episode=5)), True),
                          (OR.OP_END, OR.end_cells(OR.END_ABORT, end2=True), False)):
        host, host_map, peers = OT._world()
        why, job = OR.host_send(host, host_map, op, 5, cells)
        assert why is None
        t = {"now": host.t_sent}
        try:
            C.time = types.SimpleNamespace(monotonic=lambda: t["now"], monotonic_ns=real_time.monotonic_ns, perf_counter=real_time.perf_counter,
                                           time=real_time.time, sleep=real_time.sleep)
            raised = False
            for _ in range(40):                    # 36 s of rounds, a round every 0.9 s
                t["now"] += 0.9
                try:
                    host.verify(deadline_s=10.0, block=False)
                except C.FormhpControlError:
                    raised = True
                    break
        finally:
            C.time = real_time
        assert raised is (not ok)
    warns = [r for r in caplog.records if "ACK-BUILD" in r.getMessage()]
    assert len(warns) == 1 and "ARM" in warns[0].getMessage()


def test_r1_flag_handoff_sender_release_arrivals_writes_every_arrive_word_and_is_safe_twice():
    from flliper.srt import formhp_pf2b_link as LK
    from flliper.srt import formhp_pf2b_program as PG

    L = PG.HandoffLayout(width=4, depth=2)
    inbox = torch.zeros(L.required_bytes, dtype=torch.uint8)
    s = LK.FlagHandoffSender(L, inbox, torch.zeros(4096, dtype=torch.uint8), timeout_s=1.0)
    assert s.release_arrivals() == []                                       # host words: plain stores, no event
    for k in range(L.depth):
        assert int(inbox[L.arrive_flag(k): L.arrive_flag(k) + 4].view(torch.int32)[0]) == 0x7FFFFFF0
    assert s.release_arrivals() == []                                       # idempotent
    # credit waits: release() once, then 0 (idempotence of the A12.7 half)
    cw = types.SimpleNamespace(view=torch.zeros(1, dtype=torch.int32), addr=1)
    s._waits = {1: (cw, 3)}
    assert s.release() == 1 and s.release() == 0


def test_r1_wire_release_peers_walks_the_sender_cache():
    freed = []
    snd = types.SimpleNamespace(release_arrivals=lambda: freed.append("s") or ["ev"])
    rcv = types.SimpleNamespace(chain=object())
    w = object.__new__(X.Wire)
    w.cache = {("hand", 1, "s"): snd, ("hand", 1, "r"): rcv, ("kv", 2, "s"): snd}
    assert w.release_peers() == ["ev", "ev"] and freed == ["s", "s"]


def test_r1_host_writes_end_seq_after_the_record_and_releases_the_arrival_words_on_abort(monkeypatch):
    order = []
    monkeypatch.setattr(XT.FakeWire, "release_peers", lambda self: order.append("release_peers") or [], raising=False)
    monkeypatch.setattr(XT.FakeWire, "release_waits", lambda self: order.append("release_waits") or 0, raising=False)
    cfgs, ctl, pg = _host_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap(), control=ctl, boot=cfgs[0])
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    EV.clear()
    assert run._send_end(OR.END_ABORT) is None
    assert EV[0] == ("END",) and ("end_seq", run.episode) in EV and EV.index(("END",)) < EV.index(("end_seq", run.episode))   # the board word AFTER the record
    assert order == ["release_waits", "release_peers"] and pg.end_seq() == run.episode
    run._release()
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_r1_a_normal_done_end_does_not_release_the_peers_arrival_words(monkeypatch):
    order = []
    monkeypatch.setattr(XT.FakeWire, "release_peers", lambda self: order.append("release_peers") or [], raising=False)
    cfgs, ctl, pg = _host_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap(), control=ctl, boot=cfgs[0])
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    assert run._send_end(OR.END_DONE) is None and order == [] and pg.end_seq() == run.episode
    run._release()
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_r1_end_seq_word_page_api():
    pg = _page()
    assert pg.end_seq() == 0
    pg.set_end(7), pg.set_end(3)
    assert pg.end_seq() == 7 and pg.stop(0) == 0                          # monotone, and it is not a STOP word
    assert E2.note_end(9) is False                                          # no page registered here
    E2.register(pg, 0)
    assert E2.note_end(9) is True and pg.end_seq() == 9


# ------------------------------------------------------------------------------------------------------------------------------ J: no poll
def test_j_wakes_on_its_own_rank_bell_never_on_the_boards_semaphore(monkeypatch):
    """P5: J sleeps on rank bell 0 (ONE consumer). A second consumer of the BOARD's semaphore (the cascade's ack wait with the dispatcher switched
    off) neither steals J's wake-up nor is woken by it; no poll at all."""
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL_DISPATCH", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_END_FENCE_S", "5")
    polls = []
    monkeypatch.setattr(X, "_wait_until", lambda *a, **k: polls.append(1) or True)
    cfgs, ctl, pg = _host_world(monkeypatch)
    assert BELL.dispatching() is False
    board = BELL.process_bell()
    other = {"n": 0}

    def second_consumer():                     # e.g. formhp_kv_elastic.await_prepare_ack without the dispatcher
        board.wait_blocking()
        other["n"] += 1

    c2 = threading.Thread(target=second_consumer, daemon=True)
    c2.start()
    flag = {"v": False}
    res = {}

    def j():
        t0 = time.monotonic()
        res["r"] = X._end2_wait(lambda: flag["v"], lambda: res.setdefault("warn", True))
        res["dt"] = time.monotonic() - t0

    th = threading.Thread(target=j, name="pf2b-v100w-test", daemon=True)
    th.start()
    time.sleep(0.3)
    assert th.is_alive()
    flag["v"] = True
    pg.post(0)                                  # what note_stop of a writer / FREED of an owner does
    th.join(5)
    assert res["r"][0] == "bell" and 0.25 < res["dt"] < 3.0 and polls == [] and "warn" not in res
    assert other["n"] == 0 and c2.is_alive()    # J did not touch the board's semaphore: its consumer is still asleep
    pg.post_board()
    c2.join(5)
    assert other["n"] == 1                      # ... and gets ITS wake-up (nobody ate it)


def test_j_mutant_on_the_board_bell_loses_the_owners_post(monkeypatch):
    """the mutant: J's bell IS the board's semaphore -- a post to rank bell 0 never wakes it."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_END_FENCE_S", "5")
    cfgs, ctl, pg = _host_world(monkeypatch)
    board = BELL.process_bell()
    monkeypatch.setattr(BELL, "Bell", lambda addr, keep=None: board)
    flag = {"v": False}
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("r", X._end2_wait(lambda: flag["v"], lambda: None)), daemon=True)
    th.start()
    time.sleep(0.2)
    flag["v"] = True
    pg.post(0)
    th.join(1.0)
    assert th.is_alive()                         # still asleep: the wake-up went to the wrong semaphore
    pg.post_board()                              # release it for the teardown
    th.join(5)


def test_j_poll_remains_only_for_a_broken_bell(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfgs, ctl, pg = _host_world(monkeypatch)

    def broken(*a, **k):
        raise BELL.BellBroken(22, "sem_wait failed")

    monkeypatch.setattr(BELL, "_wait_until_sem", broken)
    X._POLL_SAID[0] = False
    n0 = X._POLL_FALLBACKS[0]
    flag = {"v": False}
    threading.Timer(0.1, lambda: flag.__setitem__("v", True)).start()
    assert X._end2_wait(lambda: flag["v"], lambda: None)[0] == "poll"
    assert X._POLL_FALLBACKS[0] == n0 + 1 and any("BellBroken" in r.getMessage() for r in caplog.records)


# ================================================================================================================================
# Review A12 host + 3080 (P2, P3, P6, P7, M3, A6, A8)
# ================================================================================================================================
def test_p2_the_3080_drain_takes_the_receiver_chains_streams():
    """P2: a RECEIVER has no ``.stream`` -- its stream is ``.chain.stream`` (it lands arrivals and writes the CREDIT into the sender's region over
    BAR1). Both wires (``b.wire`` and ``b.runner.wire``), the owner chains and the senders' streams are all in the drain set, once."""
    svc = SV.WorkerStageService(types.SimpleNamespace(exchange=None, device=None), rank=1)
    s_stage, s_arm, s_own, s_snd, s_rcv, s_rcv2 = (object() for _ in range(6))
    svc._stage_stream, svc._arm_stream = s_stage, s_arm
    rcv = types.SimpleNamespace(chain=types.SimpleNamespace(stream=s_rcv))
    rcv_dup = types.SimpleNamespace(chain=types.SimpleNamespace(stream=s_rcv))
    rcv2 = types.SimpleNamespace(chain=types.SimpleNamespace(stream=s_rcv2))
    snd = types.SimpleNamespace(stream=s_snd)
    b = SV.StageBuild(order=None, passes=None, workers=[], ms=None)
    b.owner = types.SimpleNamespace(chains={2: types.SimpleNamespace(stream=s_own)})
    b.wire = types.SimpleNamespace(cache={("hand", 1, "r"): rcv, ("hand", 1, "s"): snd, ("kv", 1, "r"): rcv_dup})
    b.runner = types.SimpleNamespace(wire=types.SimpleNamespace(cache={("state", 1, "r"): rcv2}))
    got = svc._drain_streams(b)
    assert {id(x) for x in got} == {id(x) for x in (s_stage, s_arm, s_own, s_snd, s_rcv, s_rcv2)} and len(got) == 6


def test_p2_3080_k_syncs_the_receiver_chains_before_the_fence_and_the_stop(monkeypatch):
    svc, page, pool = _svc(monkeypatch)
    chain_stream = object()
    svc.built.wire = types.SimpleNamespace(cache={("hand", 1, "r"): types.SimpleNamespace(chain=types.SimpleNamespace(stream=chain_stream))})
    svc._end2_drain = SV.WorkerStageService._end2_drain.__get__(svc)
    monkeypatch.setattr(svc, "_sync_streams", lambda streams: EV.append(("chain_sync", chain_stream in streams)) or len(streams))
    _end(svc)
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV)
    i = {k: EV.index(k) for k in [("chain_sync", True), ("fence", ET.BDF[1], ET.BDF[0]), ("stop", 1, 11)]}
    assert i[("chain_sync", True)] < i[("fence", ET.BDF[1], ET.BDF[0])] < i[("stop", 1, 11)]
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()


def test_p2_host_j_syncs_the_wire_receiver_chains_before_the_fence_and_the_stop(monkeypatch):
    chain_a, chain_b, stream_c = object(), object(), object()

    def chain_event(ch):
        EV.append(("chain_event", id(ch)))
        return types.SimpleNamespace(synchronize=lambda: EV.append(("chain_sync", id(ch))))

    monkeypatch.setattr(X, "_chain_event", chain_event)
    monkeypatch.setattr(X, "_stream_event", lambda st: types.SimpleNamespace(synchronize=lambda: EV.append(("stream_sync", id(st)))))
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    run.wire.cache = {("hand", 1, "r"): types.SimpleNamespace(chain=chain_a), ("kv", 1, "r"): types.SimpleNamespace(chain=chain_b),
                      ("hand", 1, "s"): types.SimpleNamespace(stream=stream_c)}
    EV.clear()
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    assert _until(lambda: ("stop", 0, run.episode) in EV)
    s = EV.index(("stop", 0, run.episode))
    fence = EV.index(("fence", XT._BDF[0], XT._BDF[1]))
    for k in (("chain_sync", id(chain_a)), ("chain_sync", id(chain_b)), ("stream_sync", id(stream_c))):
        assert EV.index(k) < fence < s
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_p3_k_releases_every_wait_before_the_drain_even_without_a_stuck_thread(monkeypatch):
    """P3: no stuck thread (the pass ended at its edge / the END came at the round boundary) but a chain is parked on an arrival that never comes
    (cuStreamWaitValue has no deadline): K's ``release_waits`` runs BEFORE the drain, so the drain returns and the STOP word follows."""
    svc, page, pool = _svc(monkeypatch)
    opened = threading.Event()
    svc.built.release_waits = lambda: opened.set() or 1

    def drain(b):
        EV.append(("drain_begin",))
        assert opened.wait(5), "the drain waited for a release that never came"
        EV.append(("drain_end",))
        return 0

    svc._end2_drain = drain
    _end(svc)
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV, 8.0)
    assert EV.index(("drain_end",)) < EV.index(("stop", 1, 11))
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()


def test_p7_a_fence_that_raises_withholds_the_stop_word_and_says_so_m3(monkeypatch, caplog):
    """P7 + M3 (3080): the fence raises -> NO STOP word; the rank marks itself FAILED on the END2 page ONLY (the process's global health state is
    untouched), KEEPS its region (held for the rest of the boot), counts the ERROR, and K ends (nobody waits for ever)."""
    caplog.set_level(logging.INFO)
    svc, page, pool = _svc(monkeypatch)

    def bad_fence(self, m, device):
        raise RuntimeError("cuda: an illegal memory access was encountered")

    monkeypatch.setattr(RecDriver, "fence", bad_fence)
    _end(svc)
    pool.run()
    pool.join(10)
    assert not _kinds("stop") and page.stop(1) == 0 and not _kinds("unmap") and not _kinds("free")
    assert page.failed_ep(1) and page.kept(1) == 11 and svc.errors_this_boot == 1 and len(svc.kept_regions) == 1 and svc.kept_regions[0][0] == 11
    assert any("STOP WITHHELD" in r.getMessage() for r in caplog.records) and any("FAILED card=3080a rank=1 episode=11 kept=kept" in r.getMessage() for r in caplog.records)
    assert svc._k_given_max >= 11                                  # a later END record writes no STOP either (the monotone marker, P5)
    assert OR.peer_apply(OR.end_cells(OR.END_ABORT, end2=True), OR.job_word(OR.OP_END, 11)) is None and page.stop(1) == 0


def test_p7_m3_a_drain_that_raises_withholds_the_stop_word(monkeypatch):
    svc, page, pool = _svc(monkeypatch)
    svc._end2_drain = lambda b: (_ for _ in ()).throw(RuntimeError("drain: CUDA error"))
    _end(svc)
    pool.run()
    pool.join(10)
    assert page.stop(1) == 0 and not _kinds("stop") and page.failed_ep(1) and page.kept(1) == 11


def test_p7_a_failure_after_the_fence_still_writes_stop(monkeypatch, caplog):
    """the unmap is behind the fence: its errors do not withhold the STOP word."""
    caplog.set_level(logging.INFO)
    svc, page, pool = _svc(monkeypatch)
    monkeypatch.setattr(RecDriver, "unmap", lambda self, m: (_ for _ in ()).throw(RuntimeError("unmap failed")))
    _end(svc)
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV)
    assert _until(lambda: any("unmap_errors=1" in r.getMessage() for r in caplog.records))
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()


def _owners_keep(pg, run, ranks=(1, 2)):
    """What the 3080s do when the host's DEAD[0] carries the FAILED bit: their quorum is "dead" -> KEPT, rung to J."""
    for r in ranks:
        pg.set_kept(r, run.episode)
        pg.post(0)


def test_p7_m3_host_drain_that_raises_withholds_stop_failed_kept_c3f_decode_goes_on(monkeypatch, caplog):
    """P7 + M3 (host): the host's own event / drain raises -> no STOP[0]; FAILED[0] + KEPT[0] on the END2 page only; J ends (the one side-pool thread is
    free again); the owners keep theirs; C3F: the host region stays held as a named item (never reused), the booking and the other leases go back."""
    caplog.set_level(logging.INFO)
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    ev = types.SimpleNamespace(query=lambda: False, synchronize=lambda: (_ for _ in ()).throw(RuntimeError("cuda: launch failure")))
    monkeypatch.setattr(X, "_own_event", lambda own: (ev, False))
    EV.clear()
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    ep.pf2b_deferred = True                                         # what the gate sets when episode_ended answers "release pending"
    assert _until(lambda: run.close_phase == "C2" and pg.failed_ep(0))
    _owners_keep(pg, run)
    assert _until(lambda: run.close_phase == "C3F")
    assert not _kinds("stop") and pg.stop(0) == 0 and pg.failed_ep(0) and pg.kept(0) == run.episode and not run.close_kept and run.failed_ranks == [0]
    assert not _kinds("unmap") and _host_free_count() == 0                                # nothing of the host's freed
    assert any("STOP WITHHELD" in r.getMessage() for r in caplog.records) and X._ERRORS.get("5090") == 1
    assert X._side_pool().submit(lambda: "free").result(timeout=5) == "free"             # J ended: the side pool's one thread is free
    assert pg.quorum([0], run.episode).failed == [0]                                       # an owner reading FAILED[0] KEEPS instead of waiting
    assert ex.tick("ack") == 0 and run.close_phase == "done" and not ex.closing           # C3F returns the rest ...
    assert haus[1].ends and not haus[2].ends                                              # the booking's room is back; a KEPT region's account is NOT returned
    assert B.kept_host_mib() > 0 and B._HOST_EXTRA["mib"] == 0.0                          # ... the host's region is a named kept item (the Boss's, one place)
    assert [(k.episode, k.card) for k in VH.BOSS.kept_regions() if k.card == 0] == [(run.episode, 0)]       # the host's region: ONE named item of the 5090
    assert B.host_extra_bytes() == 0                                                      # end2-v3: the kept region is in the MEASURED free, never added to an ask
    VH.BOSS._kept_regions.clear()


def test_p7_host_a_fence_that_raises_withholds_stop(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run

    def bad_fence(self, m, device):
        raise RuntimeError("fence failed")

    monkeypatch.setattr(RecDrv, "fence", bad_fence)
    EV.clear()
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    assert _until(lambda: run.close_phase == "C2" and pg.failed_ep(0))
    _owners_keep(pg, run)
    assert _until(lambda: run.close_phase == "C3F")
    assert not _kinds("stop") and not _kinds("unmap")
    VH.BOSS._kept_regions.clear()


def test_p7_host_an_unmap_error_after_the_fence_still_writes_stop(monkeypatch):
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is not None
    run = ex.run
    monkeypatch.setattr(RecDrv, "unmap", lambda self, m: (_ for _ in ()).throw(RuntimeError("unmap failed")))
    ep.ended = True
    ex.on_forward(XT.MR, XT.batch([5]))
    assert _until(lambda: pg.stop(0) == run.episode)
    ctl.peer_stop(1, run.episode), ctl.peer_stop(2, run.episode)
    ctl.peer_free(1, run.episode), ctl.peer_free(2, run.episode)
    assert _until(lambda: run.close_phase == "C3")


def test_p6_the_host_reaches_c3_when_a_granted_rank_holds_nothing_of_the_episode(monkeypatch):
    """P6 (host side of the scenario): LEND NACKed -> CANCEL -> every granted rank answers FREED ("I hold no region of e") with its STOP; the host's C2
    ends. (The 3080's rule itself: test_e7_rank_without_lend_or_stage_*.)"""
    arenas = {b: torch.zeros(16 << 20, dtype=torch.uint8) for b in XT._BDF.values()}
    cfgs, ctl, pg = _host_world(monkeypatch)
    ctl.nack_ops = {OR.OP_LEND}
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap(), control=ctl, boot=cfgs[0])
    assert XT._drive(ex, XT.batch([8])) is None
    run = ex.closing[0] if ex.closing else ex.run
    assert run.end2 and run.grant_ranks == [1, 2] and int(ctl.end_cells_seen[-1][0][1]) == OR.END_CANCEL
    assert _until(lambda: pg.stop(0) == run.episode)
    for r in (1, 2):                                   # what a rank with no region does at END (stagesvc._end2_apply: STOP + FREED, rung to J)
        pg.set_stop(r, run.episode)
        pg.set_freed(r, run.episode)
        pg.post(0)
    assert _until(lambda: run.close_phase == "C3")


def test_a6_the_boot_region_emergency_switch_never_writes_end_seq_nor_releases_words(monkeypatch):
    """A6: without episode regions (FakeBoot: no layout) END2 is off for the episode: no END_SEQ, no ``release_peers`` -- 0x7FFFFFF0 would stay in the
    arrival words of boot windows across episodes."""
    seen = []
    monkeypatch.setattr(XT.FakeWire, "release_peers", lambda self: seen.append(1) or [], raising=False)
    monkeypatch.setattr(XT.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=XT._all_routes(segs), regions={}))
    pg = _page()
    E2.register(pg, 0)
    calls = {"n": 0}

    def boom(blk, l0, l1):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("cuda says no")

    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap(), stage_fn=boom)
    assert ex.on_forward(XT.MR, XT.batch([12, 6])) is None                   # S3: the abort ends at the pass boundary, named
    assert ex.run.reason and "cuda says no" in ex.run.reason, ex.run.reason
    assert int(ctl.sent[-1][1][0][1]) == OR.END_ABORT and int(ctl.sent[-1][1][0][2]) == 0       # END without the END2 bit
    assert seen == [] and pg.end_seq() == 0 and not pg.end_abort()


def test_a8_a_decode_forward_sends_no_lend_or_arm(monkeypatch):
    """A8: LEND / ARM only at an EXTEND forward (MIXED counts as extend -- is_extend()); a DECODE forward of an open episode advances nothing."""
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    for _ in range(4):
        _room_ask = XT._room_ask
        _room_ask()
        assert ex.on_forward(XT.MR, XT.batch([1], extend=False)) is None
    assert not ctl.sent and ex.run.phase in ("plan", "book")                   # nothing booked, nothing sent
    assert ex.on_forward(XT.MR, XT.batch([8])) is None                         # the next EXTEND forward advances it
    assert ex.run.phase not in ("plan",) and (ex.run.phase != "book")


def test_a8_mutant_guard_is_the_is_extend_helper():
    assert X._is_extend(types.SimpleNamespace(forward_mode=XT.Mode(extend=True))) is True
    assert X._is_extend(types.SimpleNamespace(forward_mode=XT.Mode(extend=False))) is False
    assert X._is_extend(types.SimpleNamespace()) is True


def test_m3_note_failed_marks_the_page_only_rings_the_owners_and_the_next_episode_needs_no_reset_word():
    pg = _page()
    E2.register(pg, 3)
    assert E2.note_failed(4, "drain failed") is True
    assert pg.failed_ep(3) == 4 and pg.dead(3) == 0                       # V3: FAILED is the episode's own half, DEAD_NS stays the host's alone
    assert [pg.drain(r) for r in range(5)] == [1, 1, 1, 0, 1]               # the owners 0..2 + the other V100 seat's bell 4 (v100lend-host-1110 DF1); not rank 3 itself
    assert E2.note_stop(5) is True and pg.verdict(3) == (5, 4)              # FAILED(4) binds episode 4 only: no zeroing needed for episode 5
    assert pg.quorum([3], 4).failed == [3] and pg.quorum([3], 5).ok
    pg.set_dead(4, 777)                                                     # the health monitor's verdict
    assert pg.failed_ep(4) == 0 and pg.dead(4) == 777
    E2.reset_for_tests()
    assert E2.note_failed(6, "x") is False                                  # no page registered


def test_m3_the_detach_boards_global_health_state_is_untouched(tmp_path):
    d = _detach()
    b = d.DetachBoard(str(tmp_path / "m3.board"), 5, create=True)
    try:
        b.register(2)
        st = b.state(2)
        E2.note_failed(9, "fence failed")
        assert b.state(2) == st and b.state(2) != d.STATE_ERROR and b.end2.failed_ep(2) == 9     # decode / the peer health monitor see a healthy peer
        assert b.end2.dead(2) == 0
    finally:
        b.end2.close()
        b.close()


def test_m3_the_next_episode_names_the_reset_and_counts_it_once(monkeypatch, caplog):
    """ERROR, then the next episode's LEND: ERROR-RESET is named (never a zeroed word: FAILED(e) binds episode e), the count per boot stays; a real
    death is not touched."""
    caplog.set_level(logging.INFO)
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    pg.set_failed(1, 7)
    pg.set_dead(2, 99)
    X.note_error(1, 7)
    assert XT._drive(ex, XT.batch([8])) is not None             # the episode's LEND (first record) names the reset
    assert pg.failed_ep(1) == 7 and pg.dead(2) == 99            # nothing zeroed
    rs = [r.getMessage() for r in caplog.records if "ERROR-RESET card=3080a rank=1" in r.getMessage()]
    assert len(rs) == 1 and "errors_this_boot=1" in rs[0] and "clean=1" in rs[0]
    assert X._ERRORS == {"3080a": 1}


def test_m3_the_third_error_of_a_card_takes_it_out_of_pf2b_named_decode_goes_on(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    for e in (1, 2):
        X.note_error(1, e)
    assert X.excluded_cards() == {}
    X.note_error(1, 3)
    assert list(X.excluded_cards()) == ["3080a"] and any("EXCLUDED card=3080a after 3 ERRORs" in r.getMessage() for r in caplog.records)
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    assert XT._drive(ex, XT.batch([8])) is None                 # today's path: the episode is refused by name, nothing else is touched
    assert "excluded from PF2b" in ex.run.reason and "3080a" in ex.run.reason and not ctl.sent
    X.reset_errors_for_tests()


def test_m3_a_kept_region_stays_booked_as_a_named_item_and_is_never_returned():
    from flliper.srt import formhp_pf2b_lease as LS

    class Boss:
        def __init__(self):
            self.calls = []

        def keep_region(self, episode, card, mib, why, obj=None):
            self.calls.append(("keep", episode, card, mib, obj))

        def regions_return(self, episode, why=""):
            self.calls.append(("return", episode))

    boss = Boss()
    lender = LS.RegionLender(None, episode=9, boss=boss)
    lender.boss_lent = True
    lender.leases = {1: LS.Lease(1, 64.0, True, "boss", "boss"), 2: LS.Lease(2, 32.0, True, "boss", "boss"),
                     0: LS.Lease(0, 16.0, True, "extra", "host-extra")}
    B._HOST_EXTRA["mib"] = 16.0
    o1, o0 = object(), object()
    lender.give_back("episode 9", keep={1: "fence failed", 0: "drain failed"}, objs={1: o1, 0: o0})
    assert boss.calls[0] == ("keep", 9, 0, 16.0, o0) and ("keep", 9, 1, 64.0, o1) in boss.calls and ("return", 9) in boss.calls   # kept cards named BEFORE the Posten returns
    assert boss.calls.index(("return", 9)) > boss.calls.index(("keep", 9, 1, 64.0, o1)) and B._HOST_EXTRA["mib"] == 0.0         # the host's live extra dropped


def test_m3_the_boss_keeps_a_named_region_and_counts_it():
    boss = VH.BOSS
    ended = []
    acct = types.SimpleNamespace(pass_end=lambda nxt, why="": ended.append(why), snapshot=types.SimpleNamespace(room_mib=lambda: 0.0))
    boss._regions[9] = {1: (acct, 64.0), 2: (acct, 32.0)}
    n0 = len(boss.kept_regions())
    obj = object()
    boss.keep_region(9, 1, 64.0, "fence failed", obj)
    k = boss.kept_regions()[-1]
    assert (k.episode, k.card, k.mib, k.obj) == (9, 1, 64.0, obj) and len(boss.kept_regions()) == n0 + 1
    assert 1 not in boss._regions[9]
    assert boss.regions_mib(1) == 0.0 and boss.kept_mib(1) == 64.0 and boss.regions_mib(2) == 32.0      # P6.1: lent and kept are separate, each once
    assert len(ended) == 1 and "kept" in ended[0]                                                        # P6.2: the card's pass share is closed explicitly
    boss._regions.pop(9, None)
    del boss._kept_regions[n0:]


# ================================================================================================================================
# P8: the key-state ring of the OPEN END GROUP travels with KV_OUT
# ================================================================================================================================
class QsaPools(XT.FakePools):
    """The host's pools of a QSA model: compressed keys + the pending key-state ring (ring depth 8 = qsa_ring_depth_for(4, window 5))."""

    def __init__(self):
        super().__init__()
        self.ratio = 4
        self.ck = {l: torch.zeros(64, 2) for l in range(8)}
        self.ks = {l: torch.zeros(5 * 8, 1, 4, dtype=torch.bfloat16) for l in range(8)}
        self.ks_depth = 8
        self.rope = []

    def qsa_ck(self, l):
        return self.ck[l]

    def qsa_ks(self, l):
        return self.ks[l]

    def has_qsa(self):
        return True

    def has_ks(self):
        return True

    def set_rope(self, ks_loc, positions):
        self.rope.append((ks_loc.tolist(), positions.tolist()))


def _seg(req, pos0, length):
    return types.SimpleNamespace(req=req, pos0=pos0, length=length)


def test_p8_ks_tail_positions_are_computed_per_segment_from_pos0_and_length():
    # end 10 -> [8, 10); end 8 -> nothing; a segment that cuts a request mid-group: pos0 4, length 3 -> end 7 -> [4, 7); end 3 -> [0, 3)
    got = X.ks_tail_positions([_seg(0, 0, 10), _seg(1, 0, 8), _seg(2, 4, 3), _seg(3, 0, 3)], 4)
    assert got == [(0, 8), (0, 9), (2, 4), (2, 5), (2, 6), (3, 0), (3, 1), (3, 2)]
    assert len(got) == sum((s.pos0 + s.length) % 4 for s in [_seg(0, 0, 10), _seg(1, 0, 8), _seg(2, 4, 3), _seg(3, 0, 3)])
    assert X.ks_tail_positions([_seg(0, 0, 10)], 0) == []
    assert X.ring_slot(3, 9, 8) == 3 * 8 + 1 and X.ring_slot(3, 9, 4) == 3 * 4 + 1      # the depth, not the ratio


def test_p8_payload_spec_carries_the_ring_between_ck_and_the_state_keys():
    from flliper.srt.formhp_pf2b_pools import WB_QS, WB_QK

    pl = QsaPools()
    spec = X.payload_spec([3, 7], [], pl.kv_of, pl.state_of, 6, 0, gdn_wb=False, qsa_ck=pl.qsa_ck, n_ck=2, qsa_ks=pl.qsa_ks, n_ks=3)
    keys = [k for k, _s, _d in spec]
    assert keys == sorted(keys)
    assert f"{WB_QS}3" in keys and f"{WB_QS}7" in keys and keys.index(f"{WB_QK}3") < keys.index(f"{WB_QS}3")
    shp = {k: (s, d) for k, s, d in spec}
    assert shp[f"{WB_QS}7"] == ((3, 1, 4), torch.bfloat16)
    none = X.payload_spec([3, 7], [], pl.kv_of, pl.state_of, 6, 0, gdn_wb=False, qsa_ck=pl.qsa_ck, n_ck=2, qsa_ks=pl.qsa_ks, n_ks=0)
    assert not [k for k, _s, _d in none if k.startswith(WB_QS)]                       # end on the raster: no ring rows


def test_p8_ring_rows_are_transported_unchanged_between_pools_of_different_depth():
    """Transport check (no arithmetic bit-identity claimed): the 3080 gathers the stage ring rows of the open group at ITS slots, the host scatters them
    at ITS slots (other depth, other request row)."""
    from flliper.srt.formhp_pf2b_pools import WB_QS, apply_home
    from flliper.srt.pdflip import p_layer_split as PLS

    stage = torch.arange(6 * 6, dtype=torch.float32).reshape(36, 1, 1).repeat(1, 1, 4).to(torch.bfloat16)      # stage ring: depth 6, request row 2
    host = torch.zeros(5 * 12, 1, 4, dtype=torch.bfloat16)                                                   # host ring: depth 12, request row 4
    tail = X.ks_tail_positions([_seg(0, 0, 10)], 4)                                                          # positions 8, 9
    stage_loc = torch.as_tensor([X.ring_slot(2, p, 6) for _o, p in tail])
    host_loc = torch.as_tensor([X.ring_slot(4, p, 12) for _o, p in tail])
    pl = QsaPools()
    locs = torch.arange(2, dtype=torch.int64)
    spec = X.payload_spec([7], [], pl.kv_of, pl.state_of, 2, 0, gdn_wb=False, qsa_ks=lambda l: stage, n_ks=2)
    pay = PLS.writeback_payload([7], [], pl.kv_of, pl.state_of, locs, None, False)
    pay[f"{WB_QS}7"] = PLS.gather_rows(stage, stage_loc)
    got = X.unpack_payload(X.pack_payload(pay, spec), spec)
    apply_home(got, [7], [], pl.kv_of, pl.state_of, locs, None, gdn_wb=False, qsa_ks=lambda l: host, ks_loc=host_loc)
    assert torch.equal(host[host_loc], stage[stage_loc]) and float(host.abs().sum()) == float(stage[stage_loc].float().abs().sum())


def _qsa_run(monkeypatch, lens):
    from flliper.srt import formhp_pf2b_pools as PO

    calls = []
    real = PO.apply_home

    def spy(payload, attn, gdn, kv_of, state_of, locs, sidx, **kw):
        calls.append({"keys": sorted(payload), "ks_loc": None if kw.get("ks_loc") is None else kw["ks_loc"].tolist()})
        return real(payload, attn, gdn, kv_of, state_of, locs, sidx, **kw)

    monkeypatch.setattr(PO, "apply_home", spy)
    monkeypatch.setattr(XT.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=XT._all_routes(segs), regions={}))
    ex, ep, ctl, holder, finals, haus = XT.make([("5090", 0, 4), ("3080a", 4, 8)], swap=XT.FakeSwap())
    env = ex.env_factory()
    pools = QsaPools()
    env.pools = pools
    seen = {}
    env.final_fn = lambda mr_, fb, rows, reqs, aux, pr: seen.update(n_calls=len(calls)) or [rows[pr.run.passes.ordinal[r.rid]] for r in reqs]
    out = ex.on_forward(XT.MR, XT.batch(lens))
    return out, calls, pools, seen


def test_p8_host_collect_applies_the_ring_of_the_open_group_and_sets_the_rope_before_the_logits(monkeypatch):
    from flliper.srt.formhp_pf2b_pools import WB_QS

    out, calls, pools, seen = _qsa_run(monkeypatch, [10])                   # blocks [0,8) and [8,10): the open group [8,10) is in the LAST block
    assert out is not None
    kv_calls = [c for c in calls if any(k.startswith(WB_QS) for k in c["keys"]) or c["ks_loc"] is not None]
    assert len(kv_calls) == 1 and kv_calls[0]["ks_loc"] == [1 * 8 + 0, 1 * 8 + 1] and f"{WB_QS}7" in kv_calls[0]["keys"]   # slot 1, depth 8, positions 8, 9
    assert pools.rope == [([8, 9], [[8, 9], [8, 9], [8, 9]])]               # the host's own coordinates, three identical rows (text)
    assert seen["n_calls"] == len(calls) and len(calls) >= 2                # every block's landing was applied BEFORE the first logits were made


def test_p8_a_prompt_on_the_raster_sends_no_ring_rows(monkeypatch):
    out, calls, pools, seen = _qsa_run(monkeypatch, [8])
    assert out is not None and all(c["ks_loc"] is None for c in calls) and pools.rope == []


def test_p8_mutant_guards_ring_and_rope_are_asserted_separately(monkeypatch):
    """the two tests above go red for: ring omitted (``ks_loc`` None / no WB_QS key) and rope not set (``pools.rope`` empty) -- the mutant script
    removes them one at a time."""
    out, calls, pools, seen = _qsa_run(monkeypatch, [10])
    assert pools.rope and any(c["ks_loc"] for c in calls)


def test_p8_the_3080_kv_out_gathers_the_ring_at_its_own_slots(monkeypatch):
    """The 3080's KV_OUT (real ``_RealStage._block`` tail logic, the part before the send): same positions, ITS slots / depth."""
    from flliper.srt.pdflip import p_layer_split as PLS
    from flliper.srt.formhp_pf2b_pools import WB_QS

    tail = X.ks_tail_positions([_seg(0, 4, 3)], 4)
    assert tail == [(0, 4), (0, 5), (0, 6)]
    stage_ring = torch.arange(3 * 8, dtype=torch.float32).reshape(24, 1, 1).repeat(1, 1, 4).to(torch.bfloat16)
    rs = object.__new__(SV._RealStage)
    rs.pools = types.SimpleNamespace(geo=types.SimpleNamespace(qsa_ks_rows_per_req=8), kv_dense={7: 0},
                                     qsa_shim=types.SimpleNamespace(qsa_key_state_buffer_pool=[stage_ring]))
    rs.ratio = 4
    assert rs._ks_depth() == 8 and rs._has_qsa() and rs._qsa_ks(7) is stage_ring
    loc = torch.as_tensor([X.ring_slot(2, p, rs._ks_depth()) for _o, p in tail])
    assert loc.tolist() == [2 * 8 + 4, 2 * 8 + 5, 2 * 8 + 6]
    assert PLS.gather_rows(rs._qsa_ks(7), loc).shape == (3, 1, 4)


# ================================================================================================================================
# end2-v3 review: P1 (3080 shortcut / late END), P3 (exception between begin and verdict), P4 (reset events), P5, T2s, T8, T11, T14, T20, P10
# ================================================================================================================================
def test_t16_3080_end_record_after_midpass_never_frees_before_k(monkeypatch):
    """R1 route: K(e) is in phase 2 (its quorum is blocked), then the END(e) RECORD arrives at the round boundary: no STOP, no FREED, no post from the
    round thread; FREED(e) comes from K alone, exactly once."""
    p = _Pass3080(monkeypatch)
    p.start()
    p.host_ends()
    p.thread.join(5)
    assert not p.thread.is_alive()
    assert _until(lambda: ("stop", 1, p.episode) in EV)                                  # K(e) phase 1 done: STOP, now waiting for the quorum
    time.sleep(0.2)
    n_before, free_before = len(EV), p.page.freed(1)
    assert p.rt.apply_control() == 1                                                      # the END record at the boundary
    assert len(EV) == n_before and p.page.freed(1) == free_before == 0                    # nothing written, nothing posted, no FREED ahead of K
    assert p.svc._k_given_max == p.episode
    time.sleep(0.2)
    assert len(_kinds("stop")) == 1 and not _kinds("freed")                               # (this world lent no region: K writes STOP only)


def test_t16_k_in_phase_2_a_duplicate_end_record_writes_nothing_and_freed_comes_from_k_once(monkeypatch):
    svc, page, pool = _svc(monkeypatch)
    assert _end(svc) is None
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV)                                          # K(11): STOP written, now blocked in the quorum (phase 2)
    time.sleep(0.2)
    n = len(EV)
    assert _end(svc) is None and _end(svc) is None                                         # the END record again (R1 double / channel resend)
    assert len(EV) == n and page.freed(1) == 0 and svc._k_given_max == 11
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()
    assert len(_kinds("freed")) == 1 and [e for e in _kinds("stop") if e[1] == 1] == [("stop", 1, 11)]      # (stops of 0 and 2 are the test's writers)


def test_t16_the_no_region_shortcut_only_with_k_idle_else_through_the_pool(monkeypatch):
    svc, page, pool = _svc(monkeypatch, lent=False, built=False)
    gate = threading.Event()
    pool.jobs.append((lambda: gate.wait(5), (), {}, _cf.Future()))               # K busy with something older (a pending future)
    svc.close_fut = pool.jobs[0][3]
    assert _end(svc, episode=12) is None
    assert page.stop(1) == 0 and page.freed(1) == 0 and len(pool.jobs) == 2 and svc._k_given_max == 12      # K busy: through the pool, nothing on this thread
    svc.close_fut.set_result(None)
    pool.jobs = pool.jobs[1:]
    pool.run()
    assert _until(lambda: page.stop(1) == 12 and page.freed(1) == 12)
    pool.join()
    svc2, page2, pool2 = _svc(monkeypatch, lent=False, built=False)                       # K idle (no close_fut): the shortcut, at once
    assert _end(svc2, episode=12) is None and page2.stop(1) == 12 and page2.freed(1) == 12 and not pool2.jobs
    EV.clear()
    assert _end(svc2, episode=12) is None and _end(svc2, episode=9) is None and not EV     # a duplicate / an older END: only the ack


def test_t20_3080_a_late_end_never_tears_down_the_next_episode(monkeypatch):
    svc, page, pool = _svc(monkeypatch, episode=11)
    assert _end(svc, 11) is None
    pool.run()
    pool.join(10)
    _writers_stop(page, 1, (0, 2), 11)
    assert _until(lambda: page.freed(1) == 11)
    # LEND(12) arrives; then a late / duplicate END(11)
    svc.lent = {"episode": 12, "own": object(), "maps": {}, "cfg": None, "t0": time.monotonic(), "open_ms": 0.0}
    EV.clear()
    assert _end(svc, 11) is None
    assert svc.lent is not None and svc.lent["episode"] == 12 and not EV and page.freed(1) == 11 and page.stop(1) == 11


def test_p3_an_exception_between_begin_and_the_verdict_is_failed(monkeypatch):
    """K's job raises BEFORE any verdict (here: the stage's own release) -> FAILED(e), the region held; no open episode without a verdict."""
    svc, page, pool = _svc(monkeypatch)
    monkeypatch.setattr(svc, "_end2_close_body", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert _end(svc) is None
    pool.run()
    pool.join(10)
    assert page.verdict(1) == (0, 11) and page.kept(1) == 11 and E2.open_episodes() == [] and len(svc.kept_regions) == 1


def test_p3_the_foreign_job_that_raises_says_failed(monkeypatch):
    svc, page, pool = _svc(monkeypatch, lent=False, built=False)
    monkeypatch.setattr(svc, "_end2_hold_nothing", lambda e, w: (_ for _ in ()).throw(RuntimeError("boom")))
    gate = _cf.Future()
    svc.close_fut = gate
    assert _end(svc, episode=12) is None
    gate.set_result(None)
    pool.run()
    pool.join(10)
    assert page.verdict(1) == (0, 12) and page.freed(1) == 12 and E2.open_episodes() == []


class _Ev:
    def __init__(self, fired):
        self.fired = fired

    def query(self):
        return self.fired


def test_t14_t19_reset_check_asks_only_recorded_events_and_a_clean0_counts_per_card_episode(monkeypatch, caplog):
    """P4 (3080): the retained RECORDED events decide; one not fired -> LEND refused by name AND FAILED(e') + counted once per (card, episode) by the
    host's scan; the next LEND with the events fired goes through; a failure with NO recorded event is clean=0 for good."""
    caplog.set_level(logging.INFO)
    svc, page, pool = _svc(monkeypatch, lent=False, built=False)
    ev = _Ev(False)
    svc._end2_failed[11] = "boom"
    svc._retired_events.append(ev)
    BT.install(_world3080()(1))
    why = svc._end2_reset(12)
    assert why and "unfinished work" in why and page.verdict(1) == (0, 12) and svc._k_given_max == 12      # refused, FAILED(12) written
    assert any("ERROR-RESET card=3080a rank=1 failed_episode=11 at_episode=12 clean=0" in r.getMessage() for r in caplog.records)
    ev.fired = True
    assert svc._end2_reset(13) is None and not svc._end2_failed and not svc._retired_events                  # fired: go, the obligation is gone
    svc._end2_failed[13] = "again"                                                                           # a failure that left no recorded event at all
    svc._retired_unrecorded = True
    assert svc._end2_reset(14) and svc._retired_unrecorded and page.verdict(1) == (0, 14)
    for _ in range(2):
        assert svc._end2_reset(15)                                                                           # clean=0 for good
    # a never-recorded torch event would say query() == True: the failure branch records only events it recorded
    src = open(SV.__file__).read()
    assert "stream.query()" not in src[src.index("def _end2_reset"): src.index("def _release_lent")] and "st.query()" not in src


def test_t11_host_scan_counts_a_rank_that_wrote_only_into_other_regions(monkeypatch):
    """The host's scan reads EVERY rank's verdict word at the end of C2 (a V100 that wrote only into 3080 regions is not a writer of the host region)."""
    ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
    pg.set_failed(3, 5)                                           # rank 3: a V100 (no card of this world's host region)
    run = types.SimpleNamespace()
    X.EpisodeRun._scan_failed(types.SimpleNamespace(), 5)
    assert X._ERRORS.get(X.card_of_rank(3), 0) == 1 and (X.card_of_rank(3), 5) in X._COUNTED
    X.EpisodeRun._scan_failed(types.SimpleNamespace(), 5)         # once per (card, episode)
    assert X._ERRORS.get(X.card_of_rank(3), 0) == 1
    pg.set_failed(2, 6)
    X.EpisodeRun._scan_failed(types.SimpleNamespace(), 5)         # fa > e: an ORDER defect, named, NOT counted
    assert X._ERRORS.get(X.card_of_rank(2), 0) == 0


def test_t8_owner_precedence_kept_before_freed():
    pg = _page()
    pg.set_failed(1, 7)
    pg.set_freed(1, 7)                                            # a failed owner that holds nothing says FREED(7) and FAILED(7) together
    assert pg.owner_kept(1, 7) and pg.answered(1, 7)
    pg.set_freed(2, 7)
    assert not pg.owner_kept(2, 7) and pg.answered(2, 7)


def test_p10_the_excluded_line_says_pf2b_is_off_for_a_tp_card(caplog):
    caplog.set_level(logging.INFO)
    for e in (1, 2, 3):
        X.note_error(1, e)
    ln = [r.getMessage() for r in caplog.records if "EXCLUDED card=3080a" in r.getMessage()]
    assert ln and "pf2b=off: card owns a TP region" in ln[0]
    X.reset_errors_for_tests()


def test_p10_set_pf2b_excluded_replaces_one_immutable_mapping_planner_and_exec_read_the_same_object(caplog):
    import types as _t

    from flliper.srt import formhp_pf2b_stages as ST

    caplog.set_level(logging.INFO)
    assert ST.pf2b_excluded() == {} and isinstance(ST.pf2b_excluded(), _t.MappingProxyType)
    before = ST.pf2b_excluded()
    new = ST.set_pf2b_excluded({"v100a": "3 ERRORs"})
    assert new is ST.pf2b_excluded() and new is not before and dict(new) == {"v100a": "3 ERRORs"} and dict(before) == {}     # a NEW object, the old one untouched
    with pytest.raises(TypeError):
        new["x"] = "y"
    assert any("EXCLUDED cards=v100a(3 ERRORs)" in r.getMessage() for r in caplog.records)
    n_lines = len([r for r in caplog.records if "EXCLUDED cards" in r.getMessage()])
    ST.set_pf2b_excluded({"v100a": "3 ERRORs"})                                          # unchanged set: no second line
    assert len([r for r in caplog.records if "EXCLUDED cards" in r.getMessage()]) == n_lines
    assert X.excluded_cards() == {"v100a": "3 ERRORs"}                                    # exec reads the planner's mapping
    ST.set_pf2b_excluded(None)
    assert X.excluded_cards() == {}


def test_p10_three_errors_publish_through_the_setter_and_the_planner_drops_the_v100(monkeypatch):
    from flliper.srt import formhp_pf2b_stages as ST

    seen = []
    real = ST.set_pf2b_excluded
    monkeypatch.setattr(ST, "set_pf2b_excluded", lambda m: seen.append(dict(m)) or real(m))
    for e in (1, 2, 3):
        X.note_error(3, e)                       # rank 3 = v100a
    assert seen == [{"v100a": "3 ERRORs this boot (episode 3)"}] and X.excluded_cards() == seen[0]
    pl = ST.plan([2048, 2048], order=None)
    assert all(st.card != "v100a" for st in pl.stages)
    X.reset_errors_for_tests()
    assert X.excluded_cards() == {}


def test_t14_host_reset_check_refuses_by_name_and_counts_a_clean0_per_card_episode(caplog):
    """P4 (host, ``EpisodeRun._reset_failed``): a retired RECORDED event not fired -> refusal + the card counted once per (card, episode); an episode that
    left no recorded event at all is clean=0 for good; fired events -> go, the obligation is gone."""
    caplog.set_level(logging.INFO)
    X.reset_errors_for_tests()
    run = types.SimpleNamespace(episode=6)
    X._PENDING_RESET[0] = 5
    ev = _Ev(False)
    X._RETIRED.append({"episode": 5, "rank": 0, "own": None, "maps": {}, "events": [(ev, True)]})
    why = X.EpisodeRun._reset_failed(run)
    assert why and "unfinished work" in why and X._ERRORS.get("5090", 0) == 1 and ("5090", 6) in X._COUNTED
    assert any("ERROR-RESET card=5090 rank=0 failed_episode=5 at_episode=6 clean=0" in r.getMessage() for r in caplog.records)
    assert X.EpisodeRun._reset_failed(run) and X._ERRORS.get("5090", 0) == 1             # the same (card, episode): counted once
    run7 = types.SimpleNamespace(episode=7)
    assert X.EpisodeRun._reset_failed(run7) and X._ERRORS.get("5090", 0) == 2             # the next episode refused again: counted again
    ev.fired = True
    run8 = types.SimpleNamespace(episode=8)
    assert X.EpisodeRun._reset_failed(run8) is None and not X._PENDING_RESET              # fired: go
    X._PENDING_RESET[0] = 8
    X._RETIRED.append({"episode": 8, "rank": 0, "own": None, "maps": {}, "events": [], "unrecorded": True})
    why = X.EpisodeRun._reset_failed(types.SimpleNamespace(episode=9))
    assert why and "no recorded event" in why                                             # clean=0 for good, named
    X.reset_errors_for_tests()


# ------------------------------------------------------------------------------------------------------------------------------ (141)
def test_141_the_put_back_after_an_abort_inside_a_pass_waits_for_the_stage_cards_stop(monkeypatch, caplog):
    """Z1C52: the abort's put-back ran at once -- "XPUT job=788: 970 expert(s) ... written into another card's rows" while that card's
    stage thread still computed ("PASS-ABORT card=3080b ... stage_threads_alive=1"); 204 x Xid 13 (MMU Fault) on it the same second, no STOP,
    "BACK(episode end) of card 2 incomplete: done 0 of 5259", the server gone."""
    import logging

    from flliper.srt import formhp_pf2b_exec as EXm
    from flliper.srt import formhp_pf2b_lbswap as LS
    from flliper.srt import formhp_pf2b_order as ORm

    asked = []

    class _Page:
        def __init__(self, ok_after):
            self.n, self.ok_after = 0, ok_after

        def quorum(self, ranks, e):
            self.n += 1
            asked.append((tuple(ranks), int(e)))
            done = self.n > self.ok_after
            return E2.Quorum(done, [] if done else [2], [], [], [])

    stages = [types.SimpleNamespace(card="5090", l0=0, l1=30), types.SimpleNamespace(card="3080a", l0=30, l1=39),
              types.SimpleNamespace(card="3080b", l0=39, l1=48)]

    def run_of(**kw):
        r = types.SimpleNamespace(end2=True, went=True, end_sent=True, end_code=ORm.END_ABORT, episode=11, plan=types.SimpleNamespace(stages=stages))
        r.__dict__.update(kw)
        r._stage_ranks = lambda: EXm.EpisodeRun._stage_ranks(r)
        return r

    monkeypatch.setattr(EXm, "end_fence_s", lambda: 2.0)
    # the abort inside a pass: waited until every stage card answered
    page = _Page(ok_after=3)
    monkeypatch.setattr(E2, "page", lambda: page)
    r = run_of()
    with caplog.at_level(logging.INFO):
        EXm.EpisodeRun._await_stage_stops(r, "episode end")
    assert page.n >= 4 and asked[0] == ((1, 2), 11) and r._stops_awaited and "every card stopped" in caplog.text
    n0 = page.n
    EXm.EpisodeRun._await_stage_stops(r, "guard")                    # once per episode
    assert page.n == n0
    # an end at a pass boundary (the stage threads stand in their next take): no wait
    page2 = _Page(ok_after=10**9)
    monkeypatch.setattr(E2, "page", lambda: page2)
    for code in (ORm.END_DONE, ORm.END_BREAK):
        EXm.EpisodeRun._await_stage_stops(run_of(end_code=code), "episode end")
    EXm.EpisodeRun._await_stage_stops(run_of(went=False), "refused")
    assert page2.n == 0
    # a card that never stops: bounded by the END fence, named, the put-back goes on
    monkeypatch.setattr(EXm, "end_fence_s", lambda: 0.05)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        EXm.EpisodeRun._await_stage_stops(run_of(), "episode end")
    assert page2.n > 0 and "missing=[2]" in caplog.text and "the put-back goes on" in caplog.text
    # the swap asks it FIRST, before anything of the put-back
    order = []

    class _Stop(Exception):
        pass

    def stream_release():
        order.append("stream_release")
        raise _Stop()

    sw = types.SimpleNamespace(out=True, episode=11, before_back=lambda why: order.append(("before_back", why)), _stream_release=stream_release)
    with pytest.raises(_Stop):
        LS.LayerSwap.back(sw, "episode end")
    assert order == [("before_back", "episode end"), "stream_release"]
    sw2 = types.SimpleNamespace(out=False, before_back=lambda why: order.append("never"), _stream_release=lambda: None)
    LS.LayerSwap.back(sw2, "refused")
    assert "never" not in order


def test_141b_after_an_abort_inside_a_pass_the_hosts_own_phase_1_comes_before_the_put_back():
    """Z1C56: the put-back's wait for the stage cards' STOP stood in FRONT of the host's own phase 1 -- "waited 10000 ms ...
    missing=[1, 2]", 3080b's STOP came the moment the host went on. Order now: END (sent) -> _release_sent (side job J on its way) -> back (asks
    before_back = the bounded wait) -> the swap's end. An end at a pass boundary keeps today's order: back first."""
    from flliper.srt import formhp_pf2b_exec as EXm
    from flliper.srt import formhp_pf2b_order as ORm

    def world(code, went=True):
        order = []
        sw = types.SimpleNamespace(out=True)

        def back(why):
            order.append(("back", why))
            sw.out = False

        sw.back = back
        r = types.SimpleNamespace(end2=True, went=went, end_sent=True, end_code=code, episode=7, swap=sw, swap_end_due=False, end_due=None,
                                  close_pending=False)
        r._abort_inside_pass = lambda: EXm.EpisodeRun._abort_inside_pass(r)
        r._end_owed = lambda: False
        r._dense_peer_src = lambda: {}

        def release_sent():
            order.append("release_sent")
            if getattr(r, "_late_back", False):
                r.swap_end_due = True              # what _release_sent does with the flag: the swap's end waits
            else:
                order.append("swap_end(in release_sent)")

        r._release_sent = release_sent
        r._swap_end = lambda: order.append("swap_end")
        return r, order

    r, order = world(ORm.END_ABORT)
    EXm.EpisodeRun._release(r)
    assert order == ["release_sent", ("back", "episode end"), "swap_end"] and r._late_back is False
    for code in (ORm.END_DONE, ORm.END_BREAK):
        r, order = world(code)
        EXm.EpisodeRun._release(r)
        assert order == [("back", "episode end"), "release_sent", "swap_end(in release_sent)"]
    r, order = world(ORm.END_CANCEL, went=False)              # a refusal before any pass: nothing computes on the cards
    EXm.EpisodeRun._release(r)
    assert order == [("back", "refused"), "release_sent", "swap_end(in release_sent)"]


def test_148_a_stage_cards_release_frees_the_card_behind_it_too():
    """Z1C59 (test abort, stages 5090 -> 3080b -> 3080a): 3080b ended at its checkpoint, 3080a stood in the take of its first block --
    "released 192 more time(s) ... (alive now: 1)", "stop=withheld", py-spy --native: cudaStreamSynchronize <- bad_rows <- _finite_begin. The
    host frees the links IT fills (release_arrivals); a stage card now does the same for the links it fills."""
    from flliper.srt import formhp_pf2b_stagesvc as SVm

    calls = []
    down = types.SimpleNamespace(release=lambda: calls.append("credit") or 2, release_arrivals=lambda: calls.append("arrivals") or ["ev1", "ev2", "ev3"])
    old = types.SimpleNamespace(release=lambda: calls.append("credit-old") or 1)                       # a sender without arrive words: as before
    rcv = types.SimpleNamespace(chain=types.SimpleNamespace(release_pending=lambda timeout_s=0: calls.append("take") or 4))
    b = SVm.StageBuild(order=None, passes=None, workers=[])
    b.wire = types.SimpleNamespace(cache={"a": down, "b": old, "c": rcv})
    n = b.release_waits()
    assert n == 4 + 2 + 3 + 1 and calls.count("arrivals") == 1 and calls.index("credit") < calls.index("arrivals")
    boom = types.SimpleNamespace(release=lambda: 0, release_arrivals=lambda: (_ for _ in ()).throw(RuntimeError("window gone")))
    b.wire = types.SimpleNamespace(cache={"a": boom})
    assert b.release_waits() == 0, "a release never raises"


def test_149_a_fence_never_runs_on_a_torch_pool_stream(monkeypatch):
    """Z1C59 / Z1C60: after an abort inside a pass both stage cards' fences took the full 10 s ("fence_ms=9626.4" / "9925.3" / "9995.2") --
    ``torch.cuda.Stream()`` is a pool of 32 handed out round robin, the fence's read stood on a stream parked in a wait. The fence takes the
    device's dedicated release stream (formhp_devorder.release_stream)."""
    import inspect

    from flliper.srt import formhp_devorder as DOm
    from flliper.srt import formhp_pf2b_epreg as EPRm

    own = object()
    monkeypatch.setattr(DOm, "release_stream", lambda dev: own)
    assert EPRm.fence_stream("cpu") is own
    for name, obj in vars(EPRm).items():
        f = getattr(obj, "fence", None)
        if inspect.isclass(obj) and callable(f):
            src = inspect.getsource(f)
            assert "torch.cuda.Stream(" not in src and "fence_stream(device)" in src, f"{name}.fence must use the dedicated stream"


def test_154_a_v100_member_answers_again_once_its_end2_page_is_registered(monkeypatch, caplog):
    """Z1C61: "MEMBER REPLY rank=3 ... pf2b_end2=0", "PF2B-END2 ON board=..." on the same rank -- the reply file
    kept the 0 and the host takes an episode with a V100 stage only when every V100 seat answers pf2b_end2 = 1. The registration (the
    detach board's ``register``) has the member write its reply again."""
    import inspect
    import logging
    from types import SimpleNamespace

    from flliper.srt import formhp_detach as DT
    from flliper.srt import formhp_pf2b_stagesvc as SSm

    wrote = []
    monkeypatch.setattr(SSm, "write_member_reply", lambda svc, error="": (wrote.append(svc), "/x/r3.json")[1])
    ready = {"v": True}

    def _svc(**kw):
        d = dict(member_prof=object(), seatless="", member_owner=False, _reply_end2=0, _end2_ready=lambda: ready["v"], card="v100a", rank=3)
        d.update(kw)
        return SimpleNamespace(**d)

    monkeypatch.setattr(SSm, "_SVC", {"svc": None})
    assert SSm.member_end2_registered() is False                                # no service in this process
    SSm._SVC["svc"] = _svc(member_prof=None)
    assert SSm.member_end2_registered() is False and not wrote                  # a 3080 rank / the host: no reply file
    SSm._SVC["svc"] = _svc(seatless="v100a")
    assert SSm.member_end2_registered() is False and not wrote                  # seatless without an owner service: 0 on purpose
    SSm._SVC["svc"] = _svc(_reply_end2=1)
    assert SSm.member_end2_registered() is False and not wrote                  # the file says 1 already
    ready["v"] = False
    SSm._SVC["svc"] = _svc()
    assert SSm.member_end2_registered() is False and not wrote                  # still no page: the reply stands
    ready["v"] = True
    s = _svc()
    SSm._SVC["svc"] = s
    with caplog.at_level(logging.INFO):
        assert SSm.member_end2_registered() is True
    assert wrote == [s] and "the END2 page is registered now -- the reply is written again (it said pf2b_end2=0" in caplog.text
    SSm._SVC["svc"] = _svc(seatless="v100b", member_owner=True)                 # an owner-only member answers END2 too
    assert SSm.member_end2_registered() is True and len(wrote) == 2
    # the writer records what the file says, and the board's registration calls the refresh behind the page's registration
    src = inspect.getsource(inspect.getmodule(SSm.member_end2_registered)).split("def write_member_reply")[1].split("\ndef ")[0]
    assert "svc._reply_end2 = int(rep.get(\"pf2b_end2\", 0) or 0)" in src
    reg = inspect.getsource(DT.DetachBoard.register)
    assert reg.index("_e2.register(self.end2, rank)") < reg.index("member_end2_registered()")


def test_156_the_open_waits_behind_a_stuck_stage_thread_are_named():
    """Z1C59 / Z1C64: "released 185 more time(s) ... (alive now: 1)", "stop=withheld" -- which wait held the thread was not on any line."""
    from types import SimpleNamespace

    import torch

    from flliper.srt import formhp_pf2b_stagesvc as SSm

    class Ev:
        def __init__(self, fired):
            self.fired = fired

        def query(self):
            return self.fired

    def link(label, want, now, done, released=False, peer=2):
        return SimpleNamespace(flag=SimpleNamespace(view=torch.tensor([now], dtype=torch.int32)), want=want, label=label, done=Ev(done),
                               released=released, peer=peer)

    rcv = SimpleNamespace(chain=SimpleNamespace(links=[link("hand k=0", 1, 1, True), link("hand k=1", 2, 0x7FFFFFF0, False, released=True),
                                                        link("state k=0", 1, 0, False)]))
    snd = SimpleNamespace(_waits={64: (object(), 3)}, release=lambda: 0)
    sb = SimpleNamespace(owner=None, wire=None, runner=SimpleNamespace(wire=SimpleNamespace(cache={("hand", 4, "r"): rcv, ("hand", 5, "s"): snd})))
    txt = SSm.stuck_waits_text([sb])
    assert "hand/4/r hand k=1: wants 2 word=2147483632 released=1 peer=2" in txt, "a released wait that still has not ended, with the word's value"
    assert "hand/4/r state k=0: wants 1 word=0 released=0 peer=2" in txt and "hand k=0" not in txt.replace("hand k=1", ""), "finished links are not listed"
    assert "hand/5/s: 1 credit wait(s) not released" in txt
    none = SimpleNamespace(owner=None, wire=None, runner=SimpleNamespace(wire=SimpleNamespace(cache={("hand", 4, "r"): SimpleNamespace(
        chain=SimpleNamespace(links=[link("hand k=0", 1, 1, True)]))})))
    assert SSm.stuck_waits_text([none]).startswith("none pending in any chain")
    assert SSm.stuck_waits_text([object()]).startswith("none pending") and "reading failed" not in SSm.stuck_waits_text([None])
    many = SimpleNamespace(owner=None, wire=None, runner=SimpleNamespace(wire=SimpleNamespace(cache={("hand", 1, "r"): SimpleNamespace(
        chain=SimpleNamespace(links=[link(f"k={i}", i + 1, 0, False) for i in range(30)]))})))
    assert SSm.stuck_waits_text([many], limit=5).endswith("; ...")


def test_161_a_framed_receivers_counters_stand_on_the_stuck_waits_line():
    """Z1C68: the released arrival words were satisfied and the takes still did not end -- behind the wait a framed link runs its frame
    kernel, which re-reads every tile of a frame that never comes. Its counters name that."""
    from types import SimpleNamespace

    import torch

    from flliper.srt import formhp_pf2b_stagesvc as SSm

    class Ev:
        def query(self):
            return False

    ln = SimpleNamespace(flag=SimpleNamespace(view=torch.tensor([0x7FFFFFF0], dtype=torch.int32)), want=1, label="hand k0 u1", done=Ev(), released=True, peer=None)
    fs = SimpleNamespace(cnt=torch.tensor([0, 1354, 1354, 0], dtype=torch.int64), status=torch.tensor([0], dtype=torch.int32), n_handoffs=1)
    rcv = SimpleNamespace(chain=SimpleNamespace(links=[ln]), frame_stats=fs)
    plain = SimpleNamespace(chain=SimpleNamespace(links=[]), frame_stats=None)
    sb = SimpleNamespace(owner=None, wire=None, runner=SimpleNamespace(wire=SimpleNamespace(cache={("hand", 2, "r"): rcv, ("state", 2, "r"): plain})))
    txt = SSm.stuck_waits_text([sb])
    assert "hand/2/r frame tiles=0 trailer_bad=1354 reread=1354 final_bad=0 status=0 handoffs=1" in txt
    assert "hand/2/r hand k0 u1: wants 1 word=2147483632 released=1" in txt and "state/2/r frame" not in txt
    assert SSm._frame_stats_text(SimpleNamespace(frame_stats=SimpleNamespace(cnt=object(), status=None))).startswith("unreadable(")


def test_163_a_refused_episode_frees_the_hosts_own_waits_before_the_end(monkeypatch):
    """Z1C69: ``refuse`` -> ``_send_end`` -> ``tier_map_digest`` stood for minutes behind the V100 weight lane's credit waits and
    the refusal's reason never reached the log. The reason is said first; the wire's waits and the weight lanes' credit waits are written free
    before the END's record reads a device table."""
    import inspect
    from types import SimpleNamespace

    import torch

    from flliper.srt import formhp_pf2b_exec as EXm
    from flliper.srt import formhp_pf2b_v100w as VW
    from flliper.srt.layers.moe import formhp_pfcpp as PF

    wrote = []
    monkeypatch.setattr(PF, "release_u32", lambda view, value, stream=None, wait=True: wrote.append((int(view.data_ptr()), int(value), wait)))
    credit = torch.zeros(64, dtype=torch.uint8)
    snd = VW.BulkSender(torch.zeros(4096, dtype=torch.uint8), 1024, credit, 8, episode=3)
    from flliper.srt import formhp_devorder as DOm

    w0, w1 = DOm.Word.of(credit, 8), DOm.Word.of(credit, 12)
    snd._waits = {w0.addr: (w0, 5), w1.addr: (w1, 4)}
    assert snd.release() == 2 and sorted(v for _a, v, _w in wrote) == [4, 5] and all(w is False for _a, _v, w in wrote) and snd._waits == {}
    assert snd.release() == 0
    assert "self._waits[cw.addr] = (cw, max(int(u - 1)" in inspect.getsource(VW.BulkSender.send)
    # the episode's own release: the wire + every weight job's sender; a missing piece is skipped, a raising one too
    calls = []
    run = SimpleNamespace(wire=SimpleNamespace(release_waits=lambda: (calls.append("wire"), 3)[1]),
                          swap=SimpleNamespace(v100_jobs=[SimpleNamespace(sender=SimpleNamespace(release=lambda: (calls.append("bulk"), 2)[1])),
                                                          SimpleNamespace(sender=None),
                                                          SimpleNamespace(sender=SimpleNamespace(release=lambda: 1 / 0))]))
    assert EXm.EpisodeRun._release_own_waits(run) == 5 and calls == ["wire", "bulk"]
    assert EXm.EpisodeRun._release_own_waits(SimpleNamespace()) == 0
    src = inspect.getsource(EXm.EpisodeRun.refuse)
    assert src.index("refused: %s (today's path)") < src.index("self._release_own_waits()") < src.index("self._end_or_wait(OR.END_CANCEL)")


def test_165_an_aborts_end_that_cannot_go_out_at_once_is_told_on_the_board_and_waited_for(monkeypatch, caplog):
    """Z1C66: "END (abort) not sent now: table record 1915 is not acked by every peer yet" (the GO's ack of a V100 seat came 1.5 s
    later) -- no board word, no released arrival word, the put-back went on, its own record was never acked by the still armed 3080s, the
    server died. The END's record goes out before the put-back; while it cannot, the cards know it from the board."""
    import inspect
    import logging
    from types import SimpleNamespace

    from flliper.srt import formhp_pf2b_exec as EXm
    from flliper.srt import formhp_pf2b_order as ORm

    order = []
    monkeypatch.setattr(EXm.E2, "note_end", lambda e, abort=False: (order.append(("board", int(e), bool(abort))), True)[1])
    monkeypatch.setenv(EXm.END_SEND_WAIT_ENV, "2")

    def run_(fails):
        st = {"n": 0}
        r = SimpleNamespace(episode=16, end2=True, end_sent=False, release_evs=[],
                            wire=SimpleNamespace(release_peers=lambda: (order.append(("arrivals",)), ["ev"])[1], released_words=8),
                            _release_own_waits=lambda: (order.append(("own",)), 3)[1])

        def send(code, quiet=False):
            st["n"] += 1
            order.append(("send", bool(quiet)))
            if st["n"] > fails:
                r.end_sent = True
                return None
            return "table record 1915 is not acked by every peer yet"

        r._send_end = send
        return r, st

    # the record goes out at once: nothing else happens
    r, st = run_(0)
    assert EXm.EpisodeRun._end_or_wait(r, ORm.END_ABORT) is None and order == [("send", False)]
    # it cannot: board word, releases, then quiet retries until it is out
    order.clear()
    r, st = run_(3)
    with caplog.at_level(logging.WARNING):
        assert EXm.EpisodeRun._end_or_wait(r, ORm.END_ABORT) is None
    assert order[:4] == [("send", False), ("board", 16, True), ("own",), ("arrivals",)] and order[4:] == [("send", True)] * 3
    assert r.release_evs == ["ev"] and "went out" in caplog.text and "3 tries" in caplog.text and "3 own wait(s) and 8 arrival word(s)" in caplog.text
    # a break / a done end is not waited for (a pass boundary: nothing computes)
    order.clear()
    r, st = run_(5)
    assert EXm.EpisodeRun._end_or_wait(r, ORm.END_BREAK) is not None and order == [("send", False)]
    # never within the bound: named, the reason is returned
    order.clear()
    monkeypatch.setenv(EXm.END_SEND_WAIT_ENV, "0.02")
    r, st = run_(10 ** 6)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        why = EXm.EpisodeRun._end_or_wait(r, ORm.END_CANCEL)
    assert why and "NOT sent within" in caplog.text and ("board", 16, True) in order
    # the abort and the refusal use it; the plain send can be quiet
    assert "run._end_or_wait(OR.END_ABORT)" in inspect.getsource(EXm.HostPassExecutor._abort_pass)
    assert "self._end_or_wait(OR.END_CANCEL)" in inspect.getsource(EXm.EpisodeRun.refuse)
    assert "if not quiet:" in inspect.getsource(EXm.EpisodeRun._send_end)


def test_166_a_failed_stage_pass_of_a_detached_card_ends_the_episode_not_the_member(monkeypatch, caplog):
    """Z1C72: "DETACH PEER rank 2 ERROR: StageServiceError: ... card=3080b episode=9 pass 0: AcceleratorError: CUDA error: out of
    memory" -- the peer left, the server stopped. The pass's failure is named, the episode's verdict becomes FAILED, the card's links are
    released, and the round loop goes on."""
    import logging
    from types import SimpleNamespace

    from flliper.srt import formhp_pf2b_stagesvc as SSm

    rel = []

    def boom(mr, fb):
        raise SSm.StageServiceError("FORMHP-PF2B-STAGE card=3080b episode=9 pass 0: AcceleratorError: CUDA error: out of memory")

    svc = SimpleNamespace(go=[1], built=SimpleNamespace(release_waits=lambda: (rel.append(1), 5)[1]), model_runner=None, episode=9, card="3080b",
                          rank=2, errors_this_boot=0, _end2_failed={}, run_pass=boom)
    monkeypatch.setattr(SSm, "_SVC", {"svc": svc})
    # (166c) was DEFAULT OFF: Z1C79 -- the member served on and the HOST hung in _state_home for 6 min (the card in front of the
    # failed one waits for credits that never come); (166d) built the missing parts. With the switch at 0 the error goes out as before.
    monkeypatch.setenv(SSm.PASS_FAIL_KEEP_ENV, "0")
    with pytest.raises(SSm.StageServiceError):
        SSm.detached_round(None)
    assert rel == [] and svc.errors_this_boot == 0
    # (442) DEFAULT ON since the device run Z1E69 01.12.: without the switch the member serves on
    monkeypatch.delenv(SSm.PASS_FAIL_KEEP_ENV, raising=False)
    with caplog.at_level(logging.ERROR):
        assert SSm.detached_round(None) == 0
    assert rel == [1] and svc.errors_this_boot == 1 and "stage pass failed: StageServiceError" in svc._end2_failed[9]
    assert "STAGE PASS FAILED" in caplog.text and "this member serves on" in caplog.text and "5 wait(s)" in caplog.text
    # a pass that ran is passed through; nothing queued = None
    svc.run_pass = lambda mr, fb: 2048
    assert SSm.detached_round(None) == 2048
    svc.go = []
    assert SSm.detached_round(None) is None
    # the switch: the old way
    svc.go, svc.run_pass = [1], boom
    monkeypatch.setenv(SSm.PASS_FAIL_KEEP_ENV, "0")
    with pytest.raises(SSm.StageServiceError):
        SSm.detached_round(None)
    # another kind of error is not swallowed (only the stage service's own failure of a pass)
    monkeypatch.setenv(SSm.PASS_FAIL_KEEP_ENV, "1")
    svc.run_pass = lambda mr, fb: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        SSm.detached_round(None)


def test_167_release_waits_fails_the_framed_receivers_before_their_waits_are_released():
    """(167) the order: the framed receivers' status words FIRST, then the chains' waits -- the receive kernel queued behind a wait must find
    the frame failed when the release lets it start (Z1C73: 22 848 tiles re-read ~2 s each, the 3080a's stage thread alive after 183 releases)."""
    seq = []
    ch = types.SimpleNamespace(release_pending=lambda timeout_s=5.0: seq.append(("wait",)) or 1)
    snd = types.SimpleNamespace(release=lambda: seq.append(("snd",)) or 1)
    b = SV.StageBuild(order=None, passes=None, workers=[], ms=None)
    b.wire = types.SimpleNamespace(cache={("hand", 2, "r"): types.SimpleNamespace(chain=ch, release_frame=lambda: seq.append(("status",)) or "ev"),   # framed, on a card
                                          ("kv", 2, "r"): types.SimpleNamespace(chain=ch, release_frame=lambda: None),                           # unframed / host frame
                                          ("st", 2, "r"): types.SimpleNamespace(chain=ch),                                                        # a receiver of before
                                          ("hand", 2, "s"): snd})
    assert b.release_waits() == 1 + 3 + 1
    assert seq[0] == ("status",) and seq.count(("wait",)) == 3


def test_168_the_stop_line_names_where_the_closes_time_went():
    """Z1C74: both 3080 ended their stage at once and wrote STOP 10 s later -- "drain_ms=154.5 fence_ms=0.2" were the only
    steps the line timed. The marks of the close body become " steps_ms[...]"; an unknown start (0.0) is left out."""
    marks = [("queued", 100.0), ("start", 100.002), ("join", 100.003), ("drain", 100.158), ("teardown", 100.161), ("fence", 100.161),
             ("unmap", 110.031), ("word", 110.031)]
    assert SV.stop_steps_text(marks) == " steps_ms[start 2 | join 1 | drain 155 | teardown 3 | fence 0 | unmap 9870 | word 0]"
    assert SV.stop_steps_text([("queued", 0.0), ("start", 5.0), ("join", 5.25)]) == " steps_ms[join 250]"
    assert SV.stop_steps_text([]) == "" and SV.stop_steps_text([("start", 1.0)]) == ""
    assert SV.stop_steps_text([("a", "x"), ("b", 1.0)]) == ""


def test_169_an_end_inside_a_pass_writes_the_stop_before_the_unmap(monkeypatch):
    """Z1C74: both 3080 stood in cudaHostUnregister (unmap_all) until the host's 10-s wait for their STOP ran out -- the
    unregister waits for the card, the card's pre-armed round for the host, the host for the STOP. For an END that found a pass in flight
    the STOP word is written behind the fence, before the unmap; an END at a pass boundary keeps the reviewed order (e5 / e7)."""
    monkeypatch.delenv(SV.STOP_BEFORE_UNMAP_ENV, raising=False)
    assert SV.stop_before_unmap_on()
    assert SV.stop_first_for("ended mid-pass (END announced on the board)", 0)
    assert SV.stop_first_for("abort: X", 1), "stage threads handed to the close as stuck"
    assert not SV.stop_first_for("break", 0) and not SV.stop_first_for("done", 0) and not SV.stop_first_for(None, 0)
    monkeypatch.setenv(SV.STOP_BEFORE_UNMAP_ENV, "0")
    assert not SV.stop_first_for("ended mid-pass (END announced on the board)", 1)
    import inspect

    src = inspect.getsource(SV.WorkerStageService._end2_close_body)
    i_f, i_s, i_u = src.index("fenced_ok = True"), src.index("if stop_first_for(why, stuck_n):"), src.index("errs = EPR.unmap_all(drv, maps)")
    assert i_f < i_s < i_u, "the early STOP stands behind the completed fence and in front of the unmap"
    assert "if not stop_written:" in src, "one STOP word per close"


def test_172_the_timed_blocks_wait_is_for_the_stages_own_stream(monkeypatch):
    """Z1C77: after the host's own OOM both stage threads stood in cudaDeviceSynchronize <- _card_sync <- tick (the timed block)
    for 10.3 s -- a device-wide wait also waits for the round loop's pre-armed round, which waits for the host. The instrument waits for the
    stage's stream only."""
    import inspect

    import torch as _t

    fn = next(getattr(c, "_card_sync") for c in vars(SV).values() if inspect.isclass(c) and "_card_sync" in vars(c))
    calls = []
    monkeypatch.setattr(_t.cuda, "synchronize", lambda *a, **k: calls.append(("device",)))
    monkeypatch.setattr(_t.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(synchronize=lambda: calls.append(("stream", dev))))
    dev = types.SimpleNamespace(type="cuda", index=1)
    fn(types.SimpleNamespace(dev=dev))
    assert calls == [("stream", dev)], "never the whole device"
    calls.clear()
    fn(types.SimpleNamespace(dev=types.SimpleNamespace(type="cpu")))
    assert calls == []


def test_166d_a_failed_stage_card_raises_its_credits_says_failed_at_once_and_the_host_reads_it(monkeypatch):
    """Z1C79: 3080a (the last stage) failed its pass, the member served on -- and the host hung in _state_home: the card in front
    waited for 3080a's credits and never sent its state home. (a) the failed card raises the credit words its receivers owe, (b) it writes
    FAILED on the END2 page at once, (c) the host's pass reads the stage cards' verdicts before it applies the state that came home."""
    import torch as _t

    from flliper.srt import formhp_pf2b_end2 as E2m
    from flliper.srt import formhp_pf2b_exec as EXm
    from flliper.srt import formhp_pf2b_link as LKm
    from flliper.srt import formhp_pf2b_stagesvc as SSm

    # (a) a receiver's credit words (a host window here: a CPU store)
    L = LKm.HandoffLayout(width=4, depth=3, framed=False)
    rc = LKm.FlagHandoffReceiver.__new__(LKm.FlagHandoffReceiver)
    rc.L, rc.credit = L, _t.zeros(max(L.consumed_flag(k) for k in range(L.depth)) + 64, dtype=_t.uint8)
    assert rc.release_credits() == []                      # host words: no event, the words are written
    for k in range(L.depth):
        assert int(rc.credit[L.consumed_flag(k): L.consumed_flag(k) + 4].view(_t.int32)[0]) == 0x7FFFFFF0
    b = types.SimpleNamespace(wire=types.SimpleNamespace(cache={("hand", 2, "r"): types.SimpleNamespace(release_credits=lambda: ["e1", "e2"]),
                                                                ("hand", 3, "s"): types.SimpleNamespace(release=lambda: 1)}),
                              runner=None)
    assert SSm.release_owed_credits(b) == 2 and SSm.release_owed_credits(types.SimpleNamespace(wire=None, runner=None)) == 0
    # (b) the failed member: credits + FAILED at once (with the switch on)
    said = []
    monkeypatch.setattr(E2m, "note_failed", lambda e, why="", **kw: said.append((int(e), why, kw.get("kept"))) or True)
    monkeypatch.setenv(SSm.PASS_FAIL_KEEP_ENV, "1")
    svc = types.SimpleNamespace(built=types.SimpleNamespace(release_waits=lambda: 22, wire=b.wire, runner=None), episode=9, card="3080a", rank=1,
                                errors_this_boot=0, _end2_failed={})
    assert SSm._detached_pass_failed(svc, SSm.StageServiceError("pass 0: OutOfMemoryError: CUDA out of memory")) == 0
    assert said == [(9, "stage pass failed: StageServiceError", "kept")]
    # (c) the host: a FAILED stage rank ends the pass by name before the state comes home
    order = []

    class _Page:
        def __init__(self, failed):
            self.failed = failed

        def quorum(self, ranks, e):
            order.append(("quorum", tuple(ranks), int(e)))
            return types.SimpleNamespace(failed=list(self.failed))

    pr = types.SimpleNamespace(run=types.SimpleNamespace(_stage_ranks=lambda: [1, 2], episode=9))
    monkeypatch.setattr(EXm.E2, "page", lambda: _Page([]))
    assert EXm._PassRunner._stage_verdicts(pr) is None and order == [("quorum", (1, 2), 9)]
    monkeypatch.setattr(EXm.E2, "page", lambda: _Page([1]))
    with pytest.raises(EXm.StageAbort) as ei:
        EXm._PassRunner._stage_verdicts(pr)
    assert "rank [1] FAILED their pass of episode 9" in str(ei.value)
    monkeypatch.setattr(EXm.E2, "page", lambda: None)
    assert EXm._PassRunner._stage_verdicts(pr) is None
    import inspect

    src = inspect.getsource(EXm._PassRunner._execute)
    assert src.index("self._stage_verdicts()") < src.index("self._state_home()"), "the verdicts are read before the state that came home is applied"


# ------------------------------------------------------------------------------------------------------------- formhp-pf2b-abortclose-1126 (283)
def test_283_k_holds_nothing_of_the_ended_stage_while_it_waits_for_the_free_quorum(monkeypatch):
    """Z1D66 (b7e98e2b82): both 3080 wrote STOP and stood 22.6 s in the FREE quorum for v100b -- with the ended build in K's frame
    and in the pool's work item: 2243 x "REFUSED (NACK) RETURN: the stage pool still holds 94 MiB", the host's 20-s bound ended the server."""
    import gc
    import weakref

    svc, page, pool = _svc(monkeypatch)
    wr = weakref.ref(svc.built)
    # a build of a pass that ended inside the pass (its threads are joined by K): handed over as ``stuck``
    done = threading.Thread(target=lambda: None)
    done.start()
    done.join()
    b2 = SV.StageBuild(order=None, passes=None, workers=[], ms=None)
    wr2 = weakref.ref(b2)
    svc.stuck.append((11, [done], b2))
    del b2
    gc.collect()
    gc.disable()                                                   # what follows must go by reference count: no cycle, no collector
    try:
        assert _end(svc) is None and wr() is not None              # detached, in the job's arguments
        pool.run()
        assert _until(lambda: ("stop", 1, 11) in EV)
        time.sleep(0.3)                                            # K stands in the quorum wait now (host and the other 3080 are silent)
        assert not _kinds("free") and pool.threads[0].is_alive()
        assert wr() is None and wr2() is None, "K's frame / the work item still hold the ended build through the FREE wait"
        _writers_stop(page, 1, (0, 2))
        assert _until(lambda: ("freed", 1, 11) in EV)              # the region itself stayed K's until the quorum, as before
        pool.join()
    finally:
        gc.enable()


def test_283_a_mid_pass_end_gives_a_v100_stage_the_abort_word_and_a_normal_end_does_not(monkeypatch, caplog):
    """Z1D66: "STOP card=v100b ... steps_ms[start 1943 | join 15 | drain 0 | teardown 30561 | ...]" -- the teardown's stream sync
    sat out the wait kernel's 30-s cap (431-489 ms in a normal episode); the abort word that ends every queued wait was set by nobody."""
    import logging

    from flliper.srt import formhp_pf2b_compute_1cat as C1

    class Ops:
        def __init__(self):
            self.n = 0

        def request_abort(self):
            self.n += 1
            EV.append(("abort_word",))

    # the runner's own call: the gate's word, counted; an ops without the call / one that raises: nothing, never an error
    ops = Ops()
    r = C1.OneCatRunner.__new__(C1.OneCatRunner)
    r.stage = types.SimpleNamespace(ops=ops)
    assert r.abort_waits() == 1 and ops.n == 1 and r.aborted == 1
    r2 = C1.OneCatRunner.__new__(C1.OneCatRunner)
    r2.stage = types.SimpleNamespace(ops=types.SimpleNamespace())
    assert r2.abort_waits() == 0
    r2.stage = types.SimpleNamespace(ops=types.SimpleNamespace(request_abort=lambda: 1 / 0))
    assert r2.abort_waits() == 0
    b = SV.StageBuild(order=None, passes=None, workers=[types.SimpleNamespace(abort_waits=lambda: 1 / 0), types.SimpleNamespace()], ms=None)
    b.runner = r
    assert b.abort_waits() == 1 and ops.n == 2, "the build asks its runner and its workers; one that raises is passed over"
    EV.clear()
    # a normal END: the abort word is NOT set (the pass's last writes are queued behind its waits)
    svc, page, pool = _svc(monkeypatch)
    svc.built.runner = r
    assert _end(svc) is None
    pool.run()
    assert _until(lambda: ("stop", 1, 11) in EV) and ("abort_word",) not in EV
    _writers_stop(page, 1, (0, 2))
    assert _until(lambda: ("freed", 1, 11) in EV)
    pool.join()
    # an END inside a pass: the word goes out BEFORE the teardown (whose stream sync would wait for the cap)
    svc, page, pool = _svc(monkeypatch, episode=12)
    svc.built.runner = r
    with caplog.at_level(logging.INFO):
        assert svc._end2_apply(12, "ended mid-pass (END announced on the board)") is None
        pool.run()
        assert _until(lambda: ("stop", 1, 12) in EV)
    assert ("abort_word",) in EV and EV.index(("abort_word",)) < EV.index(("release",)) < EV.index(("stop", 1, 12))
    assert "got the abort word" in caplog.text and "formhp-pf2b-abortclose-1126" in caplog.text
    _writers_stop(page, 1, (0, 2), e=12)
    assert _until(lambda: ("freed", 1, 12) in EV)
    pool.join()


def test_309_an_end_before_the_first_pass_ends_a_pending_weight_landing_by_the_abort_word(monkeypatch, caplog):
    """Z1D80: v100b refused the ARM, the host cancelled; v100a's weight landing waited for chunks that never came -- "BULK landing
    FAILED rank=3 episode=1 after 29898 ms", "STOP card=v100a ... steps_ms[... teardown 32103 ...]"; its residents came home 20 s late and the
    host's forward ended the server. (283) gave the abort word only to an episode that ended INSIDE a pass."""
    import logging
    import threading

    from flliper.srt import formhp_pf2b_compute_1cat as C1

    class Ops:
        def request_abort(self):
            EV.append(("abort_word",))

    r = C1.OneCatRunner.__new__(C1.OneCatRunner)
    r.stage = types.SimpleNamespace(ops=Ops())
    assert r.landing_pending() is False, "no landing thread: nothing pending"
    gate = threading.Event()
    t = threading.Thread(target=gate.wait, daemon=True)
    t.start()
    try:
        r._bulk_thread, r._bulk_landed = t, False
        assert r.landing_pending() is True
        b = SV.StageBuild(order=None, passes=None, workers=[types.SimpleNamespace(landing_pending=lambda: 1 / 0), types.SimpleNamespace()], ms=None)
        b.runner = r
        assert b.landing_pending() is True, "the build asks its runner and its workers; one that raises is passed over"
        # a cancelled episode (no pass ran) whose landing still waits: the word goes out BEFORE the teardown
        svc, page, pool = _svc(monkeypatch, episode=12)
        svc.built.runner = r
        with caplog.at_level(logging.INFO):
            assert svc._end2_apply(12, "cancel") is None
            pool.run()
            assert _until(lambda: ("stop", 1, 12) in EV)
        assert ("abort_word",) in EV and EV.index(("abort_word",)) < EV.index(("stop", 1, 12))
        assert "formhp-pf2b-landabort-1128" in caplog.text
        _writers_stop(page, 1, (0, 2), e=12)
        assert _until(lambda: ("freed", 1, 12) in EV)
        pool.join()
        EV.clear()
        # the weights stand (the landing ended well): a cancel is an END without the word, as before
        r._bulk_landed = True
        assert r.landing_pending() is False
        svc, page, pool = _svc(monkeypatch, episode=13)
        svc.built.runner = r
        assert svc._end2_apply(13, "cancel") is None
        pool.run()
        assert _until(lambda: ("stop", 1, 13) in EV) and ("abort_word",) not in EV
        _writers_stop(page, 1, (0, 2), e=13)
        assert _until(lambda: ("freed", 1, 13) in EV)
        pool.join()
    finally:
        gate.set()
        t.join(2.0)
