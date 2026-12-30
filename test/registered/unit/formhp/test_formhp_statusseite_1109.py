"""formhp-statusseite-1109 (FORMHP-STATUSPAGE): the round engine's live status page -- the C++ writer (formhp_statuspage.h, the engine thread
of formhp_round_loop.cpp) against the standard-library reader (formhp_statuspage_reader.py). CPU only: the host-simulated stream, the real
engine library, the real steady gate.

Pinned here:
  * the layout: the library's ABI words == the reader's constants; the header the Python side writes is what the reader parses;
  * COMMAND rounds: one record per round (round, phase decode_cmd, bs from the program, status, times), the accept of the round before it
    from the result ring (seq checked), the engine block (state, runs, end);
  * RUN rounds: phase decode_run, bs / live mask from the steady gate, the gate's decline (why = grant) on the last record and in the engine
    block, accept with the gate's lag;
  * seqlock: a concurrent reader never accepts a torn record from the production writer; the two writer MUTANTS (publish first = the tag
    written before the data; no odd mark) are caught by the same reader checks (they must be red);
  * ring overflow: a reader that comes late gets the last 256 records and the lost count; version / magic / size checks (reader and attach);
  * switch FLLIPER_FORMHP_STATUSPAGE (default on, 0 = no page), ON line with path / bytes / version, CLOSED after the engine's destroy;
  * structure: the per-round writer has no lock / syscall / clock / allocation / Python; the Python half is called only at setup / close.
"""

from __future__ import annotations

import ast
import ctypes
import logging
import mmap
import os
import re
import struct
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_statuspage as sp  # noqa: E402
from flliper.srt import formhp_statuspage_reader as R  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
PY = os.path.join(ROOT, "python", "flliper")
CSRC = os.path.join(PY, "srt", "layers", "moe", "formhp_csrc")


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.delenv("FLLIPER_FORMHP_STATUSPAGE", raising=False)
    sp.reset_for_tests()
    yield
    sp.reset_for_tests()


# ---- a fake result ring (formhp_cxx_tail.ResultRing's slot shape: u64 seq = round + 1 at 0, tokens, int32 commit[], int64 nsl[]) -------
SLOT, RING_N, OFF_TOK, OFF_COMMIT, OFF_NSL = 320, 8, 64, 192, 256


class FakeRing:
    def __init__(self):
        self.buf = (ctypes.c_uint8 * (SLOT * RING_N))()
        self.host = ctypes.addressof(self.buf)
        self.slot_bytes, self.ring, self.off_commit = SLOT, RING_N, OFF_COMMIT
        for s in range(RING_N):
            for r in range(8):
                struct.pack_into("<i", self.buf, s * SLOT + OFF_COMMIT + 4 * r, self.commit(s, r))

    @staticmethod
    def commit(slot, row):
        return 1 + (slot * 3 + row) % 9

    def seq_op(self):
        # the round's "publish": seq = round + 1 into slot round % ring (host store, synchronous on the engine thread)
        return rl.Op(rl.OP_STAGE64, a=self.host, b=1, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=SLOT, user=RING_N, name="fake.seq")


def make_engine(L, ring=RING_N):
    drv = rl.HostSimDriver()
    return rl.Engine(drv, ring=ring, L=L)


def reader():
    pages = R.find_pages(os.environ["FLLIPER_FORMHP_SHM_DIR"])
    assert len(pages) == 1, pages
    return R.StatusPageReader(pages[0])


# ---------------------------------------------------------------------------------------------------------------------------------
def test_layout_abi_matches_reader(L):
    buf = (ctypes.c_uint64 * 9)()
    assert L.formhp_rl_status_abi(buf, 9) == 9
    assert tuple(buf) == (R.VERSION, R.HDR, R.REC, R.RING, R.MAGIC, R.OFF_HEAD, R.OFF_ENGINE, R.OFF_PREFILL, R.TOTAL)
    assert R.MAGIC == int.from_bytes(b"FHPSTATP", "little")
    hdr = open(os.path.join(CSRC, "formhp_statuspage.h")).read()
    # the C header's record word indices against the reader's struct (word i at byte 8 i)
    for name, word in (("ROUND", 1), ("T_BEGIN", 2), ("WALL", 3), ("SPIN", 4), ("HOST", 5), ("PROG_OPS", 6), ("PHASE_BS", 7), ("ACC_ROUND", 8),
                       ("ACC", 9), ("ACC_SUM", 10), ("ROWS", 11), ("SLOW_NS", 12), ("SLOW_OP", 13), ("PF_WHY", 14), ("LAG", 15)):
        assert re.search(rf"#define FHPSP_R_{name} {word}\b", hdr), name
    assert struct.calcsize("<QQQQQiiHHIQ8sIIIIQiiIIII") == 120


def test_command_rounds_records_and_accept(L, caplog):
    caplog.set_level(logging.INFO)
    eng = make_engine(L)
    try:
        assert eng.status_path and os.path.exists(eng.status_path)
        on = [r.getMessage() for r in caplog.records if "FORMHP-STATUSPAGE ON" in r.getMessage()]
        assert len(on) == 1 and f"path={eng.status_path}" in on[0] and f"bytes={R.TOTAL}" in on[0] and "version=2" in on[0]
        ring = FakeRing()
        eng.status_ring(ring)
        prog = rl.Program(rows=3, kind=rl.PK_DECODE)
        prog.add(rl.Op(rl.OP_STAMP, tag=4, name="stamp"))
        prog.add(ring.seq_op())
        eng.set_program(5, prog)
        rd = reader()
        assert rd.hdr["pid"] == os.getpid() and rd.hdr["flags"] & R.FLAG_ATTACHED
        for rnd in (10, 11, 12):
            r = eng.run_command(5, rnd)
            assert r.status == rl.DONE
        recs, e = rd.poll()
        assert [x.round for x in recs] == [10, 11, 12]
        for x in recs:
            assert x.phase_name == "decode_cmd" and x.status_name == "ok" and x.bs == 3 and x.program == 5 and x.ops == 2
            assert x.t_begin_ns > 0 and x.wall_ns > 0 and x.live_mask == 0
        assert recs[0].acc_round is None  # nothing before round 10 on this page
        for x in recs[1:]:
            prev = x.round - 1
            assert x.acc_round == prev and x.lag == 1 and x.acc_rows == 3
            assert list(x.acc) == [FakeRing.commit(prev % RING_N, r) for r in range(3)]
            assert x.acc_sum == sum(x.acc)
        assert e is not None and e.state_name == "idle" and e.runs == 3 and e.end_status == 1 and e.end_round == 0 and e.end_rounds == 1
        line = R.summary(recs, e)
        assert "rounds=3" in line and "phase=decode_cmd" in line and "bs=3" in line and "engine=idle" in line, line
        assert R.main(["--path", eng.status_path]) == 0
        assert rd.lost == 0
        # a command of another kind: other_cmd; a slot overwritten by a later round (seq moved) gives no accept
        other = rl.Program(rows=1)
        other.add(rl.Op(rl.OP_NOP))
        eng.set_program(6, other)
        eng.run_command(6, 13)
        eng.run_command(5, 20)   # the record one back is round 13, whose slot (5) never carried seq 14 -> no accept
        recs, _ = rd.poll()
        assert [(x.round, x.phase_name) for x in recs] == [(13, "other_cmd"), (20, "decode_cmd")]
        assert recs[0].acc_round == 12 and recs[1].acc_round is None
    finally:
        h_path = eng.status_path
        eng.close()
    rd2 = R.StatusPageReader(h_path)
    e = rd2.engine()
    assert e.state_name == "closed" and rd2.flags() & R.FLAG_CLOSED and not rd2.flags() & R.FLAG_ATTACHED


def test_run_rounds_gate_rows_decline_and_lag(L):
    eng = make_engine(L)
    try:
        ring = FakeRing()
        eng.status_ring(ring)
        g = rl.SteadyGateC()
        g.ring_host, g.slot_bytes, g.ring_n = ring.host, SLOT, RING_N
        g.off_tokens, g.off_commit, g.off_nsl = OFF_TOK, OFF_COMMIT, OFF_NSL
        g.rows, g.block, g.lag, g.n_stop = 3, 2, 1, 0
        F = 40
        g.first_round, g.stop_round = F, F + 5
        for r in range(rl.GATE_MAX_ROWS):
            g.max_len[r] = 1 << 60
        g.reserve = 0
        prog = rl.Program(keep=[g], rows=3, kind=rl.PK_DECODE)
        prog.add(rl.steady_gate_op(g, L))
        prog.add(ring.seq_op())
        eng.set_program(7, prog)
        eng.set_stop(F + 100)
        rd = reader()
        assert eng.submit(7, F, run=True) == 0
        res = eng.wait(10.0)
        assert res is not None and res.status == rl.DECLINED and res.rounds == 5
        recs, e = rd.poll()
        assert [x.round for x in recs] == list(range(F, F + 6))
        for x in recs[:5]:
            assert x.phase_name == "decode_run" and x.status_name == "ok" and x.bs == 3 and x.live_mask == 0b111 and x.why == 0
        last = recs[5]
        assert last.status_name == "declined" and R.WHY[last.why] == "grant"
        for x in recs[1:]:
            assert x.acc_round == x.round - 1 and x.lag == 1
            assert list(x.acc) == [FakeRing.commit((x.round - 1) % RING_N, r) for r in range(3)]
        assert e.state_name == "idle" and R.END_STATUS[e.end_status] == "declined" and R.WHY[e.end_why] == "grant"
        assert e.end_round == F + 5 and e.end_rounds == 5 and e.first_round == F
        # rows from the gate win over the program's meta (a successor composition's gate load changes them)
        g.rows = 2
        g.first_round, g.stop_round = F + 5, F + 7
        assert eng.submit(7, F + 5, run=True) == 0
        eng.wait(10.0)
        recs, _ = rd.poll()
        assert [x.bs for x in recs] == [2, 2, 2] and recs[0].live_mask == 0b11
    finally:
        eng.close()


# ---- seqlock: the production writer vs the reader, and the two mutants -----------------------------------------------------------------
def _expect(n):
    rnd = 3 * n + 7
    return (rnd,) + tuple((rnd * (2 * i + 1) + i) & 0xFFFFFFFFFFFFFFFF for i in range(1, 15))


def _race(L, mutant, seconds, pause=48, stop_on_torn=True):
    page = sp.Page(os.environ["FLLIPER_FORMHP_SHM_DIR"], 0)
    rd = R.StatusPageReader(page.path)
    stop = threading.Event()
    nxt = [0]

    def writer():
        while not stop.is_set():
            L.formhp_rl_status_test_write(ctypes.c_void_p(page.addr), nxt[0], 512, mutant, pause)
            nxt[0] += 512

    th = threading.Thread(target=writer, daemon=True)
    th.start()
    torn = ok = 0
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        h = rd.head()
        if h < R.RING + 2:
            continue
        # the newest record (a publish-first writer shows it before its data) and the oldest ones (the slot the writer overwrites next)
        for n in (h - 1, h - R.RING, h - R.RING + 1):
            data, why = rd.read_raw(n, tries=1)
            if data is None:
                continue
            ok += 1
            if data != _expect(n):
                torn += 1
        if torn and stop_on_torn:
            break
    stop.set()
    th.join(10)
    rd.close()
    return torn, ok


def test_seqlock_production_writer_never_torn(L):
    torn, ok = _race(L, 0, seconds=1.5, stop_on_torn=False)
    assert ok > 1000, ok
    assert torn == 0


@pytest.mark.parametrize("mutant,name", [(1, "publish_first"), (2, "no_odd_mark")])
def test_seqlock_mutants_are_red(L, mutant, name):
    """The writer mutants (tag before the data / no odd mark): the reader's consistency check sees half records -- the test that guards the
    production writer is able to fail."""
    torn, ok = _race(L, mutant, seconds=6.0)
    assert torn > 0, f"mutant {name}: {ok} reads, none torn -- the check would not catch it"


def test_ring_overflow_and_late_reader(L):
    page = sp.Page(os.environ["FLLIPER_FORMHP_SHM_DIR"], 3)
    assert L.formhp_rl_status_test_write(ctypes.c_void_p(page.addr), 0, 1000, 0, 0) == 1000
    rd = R.StatusPageReader(page.path)
    assert rd.head() == 1000 and rd.hdr["rank"] == 3
    out = []
    for n in range(0, 1000):
        data, why = rd.read_raw(n)
        out.append(why)
        if data is not None:
            assert data == _expect(n)
    assert out.count("lost") == 1000 - R.RING and out.count("ok") == R.RING
    recs, lost, nxt = rd.records_since(0)
    assert lost == 1000 - R.RING and nxt == 1000 and len(recs) == R.RING and recs[0].n == 1000 - R.RING
    data, why = rd.read_raw(1000)
    assert data is None and why == "future"


def test_version_and_magic_checks(L, tmp_path, monkeypatch):
    page = sp.Page(str(tmp_path), 0)
    raw = bytearray(open(page.path, "rb").read())
    bad = tmp_path / "formhp-status-bad.page"
    for off, val, fmt, word in ((8, 3, "<I", "version"), (0, 0x1234, "<Q", "magic"), (28, 128, "<I", "ring")):
        b = bytearray(raw)
        struct.pack_into(fmt, b, off, val)
        bad.write_bytes(bytes(b))
        with pytest.raises(R.PageError, match=word):
            R.StatusPageReader(str(bad))
    bad.write_bytes(bytes(raw[: R.TOTAL - 8]))
    with pytest.raises(R.PageError):
        R.StatusPageReader(str(bad))
    # the C++ attach refuses the same pages by code (-100 + check code); an engine without a page (switch off) takes a good one
    monkeypatch.setenv("FLLIPER_FORMHP_STATUSPAGE", "0")
    eng = make_engine(L)
    try:
        assert eng.status_path is None
        buf = (ctypes.c_uint8 * R.TOTAL).from_buffer_copy(bytes(raw))
        struct.pack_into("<I", buf, 8, 3)
        assert L.formhp_rl_status_attach(eng.h, ctypes.addressof(buf), R.TOTAL) == -104
        struct.pack_into("<I", buf, 8, 1)
        struct.pack_into("<Q", buf, 0, 0)
        assert L.formhp_rl_status_attach(eng.h, ctypes.addressof(buf), R.TOTAL) == -103
        assert L.formhp_rl_status_attach(eng.h, ctypes.c_void_p(page.addr), R.TOTAL - 1) == -102
        assert L.formhp_rl_status_attach(eng.h, ctypes.c_void_p(page.addr), R.TOTAL) == 0
        assert L.formhp_rl_status_attach(eng.h, ctypes.c_void_p(page.addr), R.TOTAL) == -1   # one page per engine (E_BUSY)
    finally:
        eng.close()


def test_switch_off_and_default_on(L, monkeypatch, caplog):
    assert sp.enabled()
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_STATUSPAGE", "0")
    eng = make_engine(L)
    try:
        assert eng.status_path is None and sp.page_path() is None
        assert any("FORMHP-STATUSPAGE OFF by=switch" in r.getMessage() for r in caplog.records)
        assert R.find_pages(os.environ["FLLIPER_FORMHP_SHM_DIR"]) == []
    finally:
        eng.close()


def test_one_writer_per_page(L, caplog):
    caplog.set_level(logging.INFO)
    a = make_engine(L)
    b = make_engine(L)
    try:
        assert a.status_path is not None and b.status_path is None
        assert any("OFF by=page_owned" in r.getMessage() for r in caplog.records)
    finally:
        b.close()
        a.close()
    c = make_engine(L)   # the page is free again: the next engine continues its numbering
    try:
        assert c.status_path == a.status_path
    finally:
        c.close()


# ---- structure: no new work in the round path ------------------------------------------------------------------------------------------
def _body(src, head):
    i = src.index(head)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[j: k + 1]
    raise AssertionError(head)


FORBIDDEN = ("Py", "lock", "mutex", "syscall", "clock_gettime", "now_ns", "sleep", "printf", "malloc", "new ", "write(", "fn(",
             "ops.", "notify", "std::vector", "std::string", "throw")


def test_round_writer_has_no_lock_syscall_python():
    cpp = open(os.path.join(CSRC, "formhp_round_loop.cpp")).read()
    hdr = open(os.path.join(CSRC, "formhp_statuspage.h")).read()
    bodies = {"put_status": _body(cpp, "void put_status("), "fhpsp_put": _body(hdr, "static inline void fhpsp_put("),
              "fhpsp_pause": _body(hdr, "static inline void fhpsp_pause(")}
    for name, body in bodies.items():
        code = "\n".join(line.split("//", 1)[0] for line in body.splitlines())
        for tok in FORBIDDEN:
            assert tok not in code, f"{name} contains {tok!r}"
    # the page write sits behind the trace lock, never inside it, and the engine passes the literal 0 mutant / 0 pause
    pt = _body(cpp, "void put_trace(")
    assert pt.index("put_status(") > pt.index("++trace_n;") and "fhpsp_put(page, sp_n, v, 0, 0u);" in bodies["put_status"]
    # every round end records once: the three trace points carry the status
    assert cpp.count("put_trace(tr, FHPSP_ST_") == 3


ALLOWED = {
    ("speculative/formhp_round_loop.py", "Engine.__init__"): {"attach"},
    ("speculative/formhp_round_loop.py", "Engine._status_meta"): {"formhp_rl_set_program_meta"},
    ("speculative/formhp_round_loop.py", "Engine.status_ring"): {"formhp_rl_status_ring"},
    ("speculative/formhp_round_loop.py", "Engine.set_program"): {"_status_meta"},
    ("speculative/formhp_round_loop.py", "Engine.set_program_live"): {"_status_meta"},
    ("speculative/formhp_round_loop.py", "Engine.close"): {"release_handle"},
    ("speculative/formhp_cxx_tail.py", "CxxTail._ensure_engine"): {"status_ring"},
    ("speculative/formhp_mtp_cxx_tail.py", "MtpCxxTail._ensure_engine"): {"status_ring"},
    ("formhp_statuspage.py", "attach"): {"formhp_rl_status_attach"},
    # tuisignal-1109 S2: the seat block, at the two COMPOSITION EVENTS (a RUN start, a switch compose) -- still no round path, no timer
    ("speculative/formhp_round_run_sched.py", "try_start"): {"put_seats"},
    ("speculative/formhp_df_switch.py", "_compose"): {"put_seats"},
}
SEAT_IMPORTERS = {"speculative/formhp_round_run_sched.py", "speculative/formhp_df_switch.py"}
WATCHED = {"attach", "formhp_rl_set_program_meta", "formhp_rl_status_ring", "_status_meta", "release_handle", "status_ring", "formhp_rl_status_attach",
           "put_seats"}


def _calls(path):
    tree = ast.parse(open(path).read())
    out = []

    def walk(node, scope):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(ch, scope + [ch.name])
            else:
                if isinstance(ch, ast.Call) and isinstance(ch.func, ast.Attribute) and ch.func.attr in WATCHED:
                    recv = ch.func.value
                    who = recv.id if isinstance(recv, ast.Name) else (recv.attr if isinstance(recv, ast.Attribute) else "")
                    out.append((".".join(scope), ch.func.attr, who))
                walk(ch, scope)

    walk(tree, [])
    return out


def test_python_half_only_at_setup_and_close():
    """Every call into the status page's Python half (and the engine's page / meta entry points) sits in a setup / install / close
    function -- none in a round path (RunDriver.poll / step, the tails' round functions, the scheduler)."""
    seen = set()
    for dirpath, _dirs, files in os.walk(os.path.join(PY, "srt")):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(dirpath, f)
            rel = os.path.relpath(path, os.path.join(PY, "srt"))
            src = open(path, errors="replace").read()
            if not any(w in src for w in WATCHED):
                continue
            for scope, attr, who in _calls(path):
                if attr == "attach" and who != "formhp_statuspage":
                    continue   # other modules' own attach methods
                if attr == "status_ring" and who not in ("self", "engine") and not who.endswith("engine"):
                    continue
                key = (rel, scope)
                assert key in ALLOWED and attr in ALLOWED[key], f"{rel}:{scope} calls {who}.{attr} -- the page's Python half outside setup/close"
                seen.add((key, attr))
            if rel not in ("formhp_statuspage.py", "speculative/formhp_round_loop.py") and rel not in SEAT_IMPORTERS:
                for node in ast.walk(ast.parse(src)):
                    names = []
                    if isinstance(node, ast.Import):
                        names = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        names = [node.module or ""] + [a.name for a in node.names]
                    assert not any("formhp_statuspage" in n for n in names), f"{rel} imports the status page (only the engine's setup may)"
    assert seen == {(k, a) for k, v in ALLOWED.items() for a in v}


def test_reader_is_stdlib_only():
    tree = ast.parse(open(os.path.join(PY, "srt", "formhp_statuspage_reader.py")).read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "glob", "mmap", "os", "struct", "sys", "time", "dataclasses", "typing", "argparse"}, mods


# ---- review-statusseite-1109: the page is fully allocated and resident before the engine thread writes it ------------------------------
def test_page_fully_allocated_before_attach(L):
    """A sparse page (ftruncate + header only) leaves the ring's 8 pages as holes in tmpfs: the ENGINE THREAD's first store into each would
    fault the page in (allocation in the round path) and, with the container's shm full (the L2 KV / anchor arenas share it; 01.11.:
    SIGBUS when shm pages were touched), raise SIGBUS in the engine thread. The page must hold all its blocks when it gets its name."""
    import shutil
    import tempfile

    if not os.path.isdir("/dev/shm"):
        pytest.skip("no /dev/shm (tmpfs) on this machine")
    d = tempfile.mkdtemp(prefix="fhpsp-review-", dir="/dev/shm")   # tmpfs like the container's board dir (the test box's TMPDIR is ZFS)
    try:
        page = sp.Page(d, 0)
        st = os.stat(page.path)
        assert st.st_size == R.TOTAL
        assert st.st_blocks * 512 >= R.TOTAL, f"page is sparse: {st.st_blocks * 512} B allocated of {R.TOTAL}"
        assert page.touched == R.TOTAL // mmap.PAGESIZE   # every page touched by Python at setup (no first-touch fault in the engine thread)
        page.unlink()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_page_create_failure_turns_page_off_and_leaves_nothing(L, monkeypatch, caplog):
    """shm full at setup: the page is OFF by name (create_failed), the engine runs, no temporary file stays behind."""
    import errno

    caplog.set_level(logging.INFO)

    def full(fd, off, n):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(sp.os, "posix_fallocate", full)
    eng = make_engine(L)
    try:
        assert eng.status_path is None
        assert any("OFF by=create_failed" in r.getMessage() for r in caplog.records)
        assert os.listdir(os.environ["FLLIPER_FORMHP_SHM_DIR"]) == []
    finally:
        eng.close()


# ---- review-statusseite-1109: the accept read never trusts a slot another issued round of the window may still be writing ----------------
def test_accept_skips_slot_reissued_in_window(L):
    """The result ring's writer (the card) has no odd mark: its seq word is round + 1 before AND after a REISSUE of the same round (a failed
    self-test rolls the mapper epoch back, the next command takes the same round). Reading that slot while the second issue writes it would
    pass both seq checks with half-new counts -- so a slot that another issued record of the window (or the current round) also wrote is not
    read."""
    eng = make_engine(L)
    try:
        ring = FakeRing()
        eng.status_ring(ring)
        prog = rl.Program(rows=3, kind=rl.PK_DECODE)
        prog.add(ring.seq_op())
        eng.set_program(5, prog)
        rd = reader()
        for rnd in (10, 10, 11, 12):
            assert eng.run_command(5, rnd).status == rl.DONE
        recs, _ = rd.poll()
        assert [x.round for x in recs] == [10, 10, 11, 12]
        assert recs[1].acc_round is None     # one back = round 10, and the current round is round 10 again (same slot in flight)
        assert recs[2].acc_round is None     # one back = the second issue of round 10; the first one wrote the same slot (seq ABA)
        assert recs[3].acc_round == 11 and list(recs[3].acc) == [FakeRing.commit(11 % RING_N, r) for r in range(3)]
        # a round RING_N ahead takes the slot of the record before it: no accept either
        assert eng.run_command(5, 12 + RING_N).status == rl.DONE
        recs, _ = rd.poll()
        assert recs[0].round == 12 + RING_N and recs[0].acc_round is None
    finally:
        eng.close()
