# SPDX-License-Identifier: Apache-2.0
"""end2-v3-1109: the END2 page VERSION 3 -- ONE verdict word per rank (STOP + FAILED episodes), FAILED before STOP in the
quorum, one verdict per (rank, episode), a rank writes no verdict for e' while an older episode is open, a version mismatch fails to attach NAMED.
Module-level tests only (T1, T1b, T2, T6 module part, T9, T10, T12, AST); the side tests live in test_formhp_pf2b_end2_1109.py."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import ast
import importlib.util
import mmap
import os
import subprocess
import sys
import threading
import time

import pytest

from flliper.srt import formhp_pf2b_end2 as E2
from flliper.srt.layers.moe import formhp_ack_bell as B


def setup_function(_f):
    E2.reset_for_tests()


def _page(world=5):
    size = E2.page_offset(world) + E2.page_bytes(world)
    mm = mmap.mmap(-1, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    bell = B.Bell.init_at(mm, B.bell_offset(world))
    return E2.End2Page.init_at(mm, world), mm, bell


def test_v3_layout_constants_alignment_and_the_verdict_word():
    assert E2.VERSION == 3 and E2.OFF_VERDICT == E2.OFF_STOP == 0 and E2.FAILED_SHIFT == 32 and E2.RESERVED_MASK == (3 << 30) | (3 << 62)
    assert E2.page_offset(5) == 64 + 256 * 5 + 64 and E2.page_bytes(5) == 64 + 64 * 5
    p, mm, _b = _page()
    for r in range(5):
        assert (p._slot(r) + E2.OFF_VERDICT) % 8 == 0 and (p._slot(r) + E2.OFF_SEM) % 8 == 0
    E2.register(p, 3)
    assert E2.note_failed(7) and p.verdict(3) == (0, 7)
    assert p.verdict_raw(3) == 7 << 32                                  # FAILED lives in bits 32-61
    assert E2.note_stop(8) and p.verdict(3) == (8, 7) and p.verdict_raw(3) == (7 << 32) | 8


def test_t1_stop_e1_never_covers_failed_e():
    p, mm, _b = _page()
    E2.register(p, 3)
    assert E2.note_failed(7)
    assert E2.note_stop(8)
    q7 = p.quorum([3], 7)
    assert q7.failed == [3] and not q7.ok and q7.wake() and p.verdict(3) == (8, 7)
    q8 = p.quorum([3], 8)
    assert q8.ok and not q8.failed and q8.missing == [] and q8.order == []


def test_t1b_a_later_failed_is_order_not_free():
    p, mm, _b = _page()
    E2.register(p, 3)
    assert E2.note_failed(7) and E2.note_stop(8) and E2.note_failed(9)
    q = p.quorum([3], 7)
    assert q.order == [3] and not q.ok and q.failed == [] and q.wake()
    assert p.quorum([3], 9).failed == [3] and p.quorum([3], 8).order == [3]


def test_v3_quorum_classes_missing_dead_free():
    p, mm, _b = _page()
    p.set_stop(1, 5)
    p.set_stop(2, 4)
    p.set_dead(4, 1234)
    q = p.quorum([1, 2, 4], 5)
    assert not q.ok and q.missing == [2, 4] and q.dead == [4] and q.failed == [] and q.order == []
    assert p.quorum([1], 5).ok and p.quorum([1], 3).ok                  # st >= e is free


def test_t9_note_failed_posts_owners_not_the_board():
    p, mm, bell = _page()
    E2.register(p, 3)
    assert E2.note_failed(4, "drain failed")
    assert [p.drain(r) for r in range(5)] == [1, 1, 1, 0, 1]           # the owners 0, 1, 2 and the OTHER V100 seat's bell (4: v100lend-host-1110 DF1, a V100 waits behind the quorum) -- never the failing rank 3 itself, never the board
    assert bell.drain() == 0                                            # the BOARD's semaphore is never posted (P5)
    E2.reset_for_tests()
    E2.register(p, 1)
    assert E2.note_failed(5) and [p.drain(r) for r in range(5)] == [1, 0, 1, 1, 1]       # rank 1: not itself; the V100 bells 3 and 4 ring (DF1)
    assert E2.note_stop(6) and [p.drain(r) for r in range(5)] == [1, 0, 1, 1, 1] and bell.drain() == 0


def test_t9_owner_verdict_comes_before_the_failed_half():
    p, mm, _b = _page()
    E2.register(p, 1)
    assert E2.note_failed(5, kept="kept") and p.kept(1) == 5 and p.freed(1) == 0 and p.verdict(1) == (0, 5)
    E2.register(p, 2)
    assert E2.note_failed(5, kept="freed") and p.freed(2) == 5 and p.kept(2) == 0
    assert p.answered(1, 5) and p.owner_kept(1, 5) and p.answered(2, 5) and p.owner_kept(2, 5)      # a FAILED owner "holds" in any case
    p.set_freed(0, 9)
    p.set_kept(0, 9)
    assert p.owner_kept(0, 9) and p.answered(0, 9) and not p.answered(0, 10)


def test_t10_one_verdict_per_episode():
    p, mm, _b = _page()
    E2.register(p, 3)
    assert E2.note_failed(5)
    raw = p.verdict_raw(3)
    assert E2.note_stop(5) is False and p.verdict_raw(3) == raw         # FAILED(5) then STOP(5): refused, the word unchanged
    E2.reset_for_tests()
    E2.register(p, 4)
    assert E2.note_stop(5)
    raw = p.verdict_raw(4)
    assert E2.note_failed(5) is False and p.verdict_raw(4) == raw       # STOP(5) then FAILED(5): refused
    assert E2.note_stop(5) is True and p.verdict_raw(4) == raw          # a repeated STOP(e) is idempotent


def test_i1_t18_the_tripwire_writes_failed_never_a_refusal_and_never_hangs(caplog):
    """P3: an older episode still open when STOP(e+1) is due -> FAILED(e+1) (order line), never a refusal that leaves the verdict missing for ever."""
    p, mm, _b = _page()
    E2.register(p, 3)
    E2.begin(7)
    assert E2.open_episodes() == [7]
    assert E2.note_stop(8) is False and p.verdict(3) == (0, 8)                  # FAILED(8) written instead of STOP(8)
    assert any("END2-ORDER rank=3 episode=8" in r.getMessage() for r in caplog.records)
    assert E2.open_episodes() == []
    assert p.quorum([3], 7).order == [3] and not p.quorum([3], 7).ok            # the reader of 7 sees fa > e: held, named
    assert p.quorum([3], 8).failed == [3]                                       # the reader of 8 sees failed
    assert p.quorum([3], 7).wake() and p.quorum([3], 8).wake()                  # nobody waits for ever
    assert E2.note_stop(9) and p.verdict(3) == (9, 8)


def test_t18_note_failed_is_never_refused_by_the_open_set_and_begin_after_a_verdict_is_a_noop():
    p, mm, _b = _page()
    E2.register(p, 3)
    E2.begin(5)
    E2.begin(6)
    assert E2.note_failed(6) and p.verdict(3) == (0, 6) and E2.open_episodes() == []       # open 5 does not refuse FAILED(6); both closed
    E2.begin(6)                                                                  # no-op: a verdict of 6 stands
    E2.begin(4)                                                                  # no-op: a newer verdict stands
    assert E2.open_episodes() == []
    assert E2.note_stop(7) and E2.open_episodes() == []
    E2.begin(7)
    assert E2.open_episodes() == []
    E2.begin(8)
    assert E2.open_episodes() == [8]
    assert E2.note_failed(8) and E2.open_episodes() == []


def test_t18_a_stop_after_a_failed_of_the_same_episode_is_refused_and_named(caplog):
    p, mm, _b = _page()
    E2.register(p, 3)
    assert E2.note_failed(5) and E2.note_stop(5) is False and p.verdict(3) == (0, 5)
    assert any("END2-ORDER" in r.getMessage() for r in caplog.records)


def test_t12_reserved_bits_are_never_free():
    p, mm, _b = _page()
    for bit in (30, 62):
        p._u64[p._w(3, 0)] = (1 << bit) | 9
        q = p.quorum([3], 5)
        assert q.order == [3] and not q.ok and p.corrupt(3)


def test_t6_probe_names_every_refusal_and_attach_is_probe():
    p, mm, _b = _page()
    pg, why = E2.End2Page.probe(mm, 5)
    assert pg is not None and why == "" and E2.End2Page.attach(mm, 5) is not None
    base = E2.page_offset(5)
    mm[base + 16: base + 24] = (2).to_bytes(8, "little")
    assert E2.End2Page.probe(mm, 5) == (None, "VERSION page=2 module=3") and E2.End2Page.attach(mm, 5) is None
    mm[base + 16: base + 24] = (3).to_bytes(8, "little")
    mm[base + 8: base + 16] = (7).to_bytes(8, "little")
    assert E2.End2Page.probe(mm, 5)[1] == "world page=7 module=5"
    mm[base + 8: base + 16] = (5).to_bytes(8, "little")
    mm[base: base + 8] = b"\0" * 8
    assert E2.End2Page.probe(mm, 5) == (None, "magic")
    small = mmap.mmap(-1, E2.page_offset(5), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    got = E2.End2Page.probe(small, 5)
    assert got[0] is None and got[1].startswith("file ") and "< need" in got[1]


def _load_copy(tmp_path, version):
    src = open(E2.__file__).read().replace("VERSION = 3\n", f"VERSION = {version}\n", 1)
    f = tmp_path / f"end2_v{version}.py"
    f.write_text(src)
    s = importlib.util.spec_from_file_location(f"end2_v{version}", str(f))
    m = importlib.util.module_from_spec(s)
    sys.modules[f"end2_v{version}"] = m
    s.loader.exec_module(m)
    return m


def test_t6_a_copy_at_another_version_does_not_attach_to_a_v3_page(tmp_path):
    p, mm, _b = _page()
    old = _load_copy(tmp_path, 2)
    assert old.VERSION == 2 and old.End2Page.attach(mm, 5) is None
    assert "VERSION page=3 module=2" == old.End2Page.probe(mm, 5)[1]


def test_ast_the_module_imports_no_flliper_not_even_lazy():
    tree = ast.parse(open(E2.__file__).read())
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "flliper":
            bad.append(n.lineno)
        if isinstance(n, ast.Import):
            bad += [n.lineno for a in n.names if a.name.split(".")[0] == "flliper"]
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) in ("import_module", "__import__"):
            bad.append(n.lineno)
    assert not bad


_WRITER = r"""
import importlib.util, mmap, os, sys
spec = importlib.util.spec_from_file_location('e2', sys.argv[1]); m = importlib.util.module_from_spec(spec); sys.modules['e2'] = m; spec.loader.exec_module(m)
assert not any(k.split('.')[0] == 'flliper' for k in sys.modules)
fd = os.open(sys.argv[2], os.O_RDWR); size = os.fstat(fd).st_size
mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
page, why = m.End2Page.probe(mm, 5); assert page is not None, why
m.register(page, 3)
N = int(sys.argv[3])
for e in range(1, N + 1):
    m.begin(e)
    ok = m.note_failed(e, 'x') if e % 2 == 0 else m.note_stop(e)
    assert ok, e
"""


def test_t2_failed_e_is_visible_before_stop_e1_across_two_processes(tmp_path):
    """The writer (``python -I``, the module by path, no flliper) alternates FAILED(even) / STOP(odd); the reader wakes ONLY on its rank bell (rank 1)
    and loads the writer's verdict once per wake: it must NEVER see ``st = e+1`` with ``fa < e`` -- the 8-byte word shows both halves of one writer
    state. No poll, no clock: the wait is the semaphore."""
    N = 801
    world = 5
    size = E2.page_offset(world) + E2.page_bytes(world)
    f = tmp_path / "board.bin"
    f.write_bytes(b"\0" * size)
    fd = os.open(str(f), os.O_RDWR)
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    B.Bell.init_at(mm, B.bell_offset(world))
    page = E2.End2Page.init_at(mm, world)
    bell1 = B.Bell(page.sem_addr(1), keep=page)
    child = subprocess.Popen([sys.executable, "-I", "-c", _WRITER, E2.__file__, str(f), str(N)], stderr=subprocess.PIPE)
    seen = 0
    last = (0, 0)
    try:
        while True:
            assert bell1.wait(30.0), "the writer never posted"
            bell1.drain()
            st, fa = page.verdict(3)
            assert (st, fa) >= (0, 0) and st >= last[0] and fa >= last[1]                      # monotone
            if st >= 3:
                assert fa >= st - 1, f"STOP {st} visible with FAILED {fa} still missing"      # STOP(e+1) never without FAILED(e)
            last = (st, fa)
            seen += 1
            if fa >= N - 1 and st >= N:
                break
    finally:
        child.wait(30)
    assert child.returncode == 0, child.stderr.read()[-500:]
    assert page.verdict(3) == (N, N - 1) and seen >= 1


class _Rec:
    """Records every element access to the u64 array (index, 'get' / 'set') in program order."""

    def __init__(self, inner):
        self.inner, self.log = inner, []

    def __getitem__(self, i):
        self.log.append(("get", int(i)))
        return self.inner[i]

    def __setitem__(self, i, v):
        self.log.append(("set", int(i)))
        self.inner[i] = v

    def __getattr__(self, k):
        return getattr(self.inner, k)


def test_t17_failed_verdict_is_stored_before_freed_or_kept_and_loaded_after_them():
    p, mm, _b = _page()
    E2.register(p, 1)
    rec = _Rec(p._u64)
    p._u64 = rec
    vi, ki, fi, di = p._w(1, E2.OFF_VERDICT), p._w(1, E2.OFF_KEPT), p._w(1, E2.OFF_FREED), p._w(1, E2.OFF_DEAD)
    assert E2.note_failed(5, kept="kept")
    sets = [i for k, i in rec.log if k == "set"]
    assert sets == [vi, ki]                                         # VERDICT first, then KEPT
    rec.log.clear()
    E2.reset_for_tests()
    E2.register(p, 1)
    assert E2.note_failed(6, kept="freed")
    assert [i for k, i in rec.log if k == "set"] == [vi, fi]
    for fn in (lambda: p.answered(1, 6), lambda: p.owner_kept(1, 6), lambda: p.quorum([1], 6)):
        rec.log.clear()
        fn()
        gets = [i for k, i in rec.log if k == "get"]
        if vi not in gets:
            continue                                                   # answered by FREED / KEPT alone: no verdict load needed
        last_v = max(n for n, i in enumerate(gets) if i == vi)
        assert all(n < last_v for n, i in enumerate(gets) if i in (ki, fi, di)), gets      # answer words first, the verdict LAST


def test_p8_verdict_is_one_load_and_only_the_accessors_touch_the_word():
    """M26: a racy-array double whose second load would see the writer's NEXT step (FAILED(e) -> STOP(e+1)). Exactly ONE element load per verdict()."""
    p, mm, _b = _page()

    class Racy:
        def __init__(self, inner, vi):
            self.inner, self.vi, self.loads = inner, vi, 0

        def __getitem__(self, i):
            v = self.inner[i]
            if i == self.vi:
                self.loads += 1
                self.inner[i] = (5 << 32) | 6                       # the writer's next RMW lands between two loads
            return v

        def __setitem__(self, i, v):
            self.inner[i] = v

        def __getattr__(self, k):
            return getattr(self.inner, k)

    vi = p._w(3, E2.OFF_VERDICT)
    p._u64[vi] = 5 << 32
    racy = Racy(p._u64, vi)
    p._u64 = racy
    assert p.verdict(3) == (0, 5) and racy.loads == 1                    # one load -> a consistent writer state
    p._u64[vi] = 5 << 32
    racy.loads = 0
    assert p.stop(3) == 0 and racy.loads == 1
    p._u64[vi] = 5 << 32
    racy.loads = 0
    assert p.failed_ep(3) == 5 and racy.loads == 1
    p._u64[vi] = 5 << 32
    racy.loads = 0
    q = p.quorum([3], 5)
    assert racy.loads == 1 and q.failed == [3]


def test_p8_ast_only_the_accessors_read_or_write_the_verdict_offset():
    src = open(E2.__file__).read()
    tree = ast.parse(src)
    users = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef,)):
            for n in ast.walk(fn):
                if isinstance(n, ast.Name) and n.id in ("OFF_VERDICT", "OFF_STOP"):
                    users.add(fn.name)
    assert users <= {"verdict_raw", "set_stop", "set_failed"}, users
    vr = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "verdict_raw"][0]
    loads = [n for n in ast.walk(vr) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load) and getattr(n.value, "attr", "") == "_u64"]
    assert len(loads) == 1
    for name in ("verdict", "stop", "failed_ep", "corrupt"):
        f = [x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == name][0]
        assert not [n for n in ast.walk(f) if isinstance(n, ast.Subscript) and "_u64" in ast.dump(n.value)], name
    assert "A0" in src and "AMD64 Architecture Programmer's Manual Vol. 2 section 7.3.2" in src


def test_t22_two_copies_of_the_module_in_one_process_share_one_lock_and_one_open_set(tmp_path):
    f = tmp_path / "end2_copy.py"
    f.write_text(open(E2.__file__).read())
    s = importlib.util.spec_from_file_location("end2_copy_under_another_name", str(f))
    m = importlib.util.module_from_spec(s)
    sys.modules["end2_copy_under_another_name"] = m
    s.loader.exec_module(m)
    assert m._LOCK is E2._LOCK and m._OPEN is E2._OPEN


def test_p9_logging_happens_outside_the_lock(caplog):
    p, mm, _b = _page()
    E2.register(p, 3)

    class Probe:
        def __init__(self):
            self.held = []

        def emit(self, rec):
            self.held.append(_owned())

    def _owned():
        # RLock: probe from ANOTHER thread -- if the lock is free there, the emitting thread does not hold it
        res = []
        t = threading.Thread(target=lambda: res.append(E2._LOCK.acquire(blocking=False) and (E2._LOCK.release() or True)))
        t.start()
        t.join()
        return not res[0]

    import logging
    pr = Probe()
    h = logging.Handler()
    h.emit = pr.emit
    E2.logger.addHandler(h)
    try:
        E2.begin(7)
        E2.note_stop(8)                                              # tripwire line
        E2.note_failed(8)                                            # already-failed ... STOP not revoked line
        E2.note_stop(8)
    finally:
        E2.logger.removeHandler(h)
    assert pr.held and not any(pr.held)
