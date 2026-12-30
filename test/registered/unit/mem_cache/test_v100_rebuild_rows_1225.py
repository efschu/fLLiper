# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-POOL-REBUILD, FORMHP-SEATS): making the lists anew on a server whose idle seats have given their memory back.

The request table has a row for every seat, and the rows of idle seats have no pages. The reset filled the whole table: an MMU fault on the card (Xid 13), the server ended. The boot's own proof had passed minutes
before, because during the warm phases every seat still has its memory. Here the table lies in memory whose pages are really taken away (mprotect, in a process of its own), and the proof runs on a server whose rows
have gone. The pool, the seats' plan of pages, the reset, the proof are the real ones. CPU only."""
from __future__ import annotations

import importlib.util
import os
import re
import signal
import subprocess
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pool_rebuild as R  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
_spec = importlib.util.spec_from_file_location("_t_rebuild_proof_world", os.path.join(os.path.dirname(__file__), "test_formhp_pool_rebuild_proof_1224.py"))
PW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PW)
W = PW.W


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(R.ENV, raising=False), monkeypatch.delenv(R.PROOF_ENV, raising=False)
    monkeypatch.setattr(FS, "_WARM", {"pending": True, "over": False, "peak": 0})
    R.reset_for_tests()
    yield
    FS._RT = None
    R.reset_for_tests()


CODE = r'''
import ctypes, mmap, sys, types
import torch
from flliper.srt import formhp_seats as FS
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
fault = sys.argv[1]
ROWS, LEN, G = 9, 1048663, 2 << 20                                  # the table of the server that ended: 9 rows of 1 048 663 entries, pages of 2 MiB
size = ROWS * LEN * 4
alloc = -(-size // G) * G
mem = mmap.mmap(-1, alloc + G)
base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
base += -base % G                                                    # (pages of the card: the plan counts from the table's first byte)
libc = ctypes.CDLL(None, use_errno=True)
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
table = torch.frombuffer((ctypes.c_int32 * (ROWS * LEN)).from_address(base), dtype=torch.int32).view(ROWS, LEN)


class Tms:
    """The memory saver: what a plan leaves out has no page behind it any more; what comes back holds whatever was there."""
    available = True

    def info(self, ptr):
        return types.SimpleNamespace(size=alloc)

    def set_spans(self, ptr, spans, now=True):
        global tms_now
        assert ptr == base
        tms_now = [(int(a), int(b)) for a, b in spans]
        assert libc.mprotect(base, alloc, 0) == 0
        for a, b in spans:
            assert libc.mprotect(base + a, b - a, 3) == 0
        return 0


pool = ReqToTokenPool(ROWS - 1, LEN, "cpu", False)
assert tuple(pool.req_to_token.shape) == (ROWS, LEN) and pool.req_to_token.dtype == torch.int32
pool.req_to_token = table
posts = FS.SeatPosts(Tms(), G, ROWS - 1, zero=lambda p, n: ctypes.memset(p, 0, n))
posts.add_rows("req_to_token", table, ROWS, LEN * 4)
FS._RT = types.SimpleNamespace(flush_barrier=lambda *a: None, mapper=types.SimpleNamespace(ops=types.SimpleNamespace(posts=posts)))
table.fill_(7)
assert FS.table_rows() == (9, 9) and FS.mapped_parts(table) == [(0, ROWS * LEN)]
if fault == "half":                                                  # the first shrink, whose second half failed: the pages are gone, and no plan says so
    from flliper.srt.pdflip import l15_hold_share as LX
    LX.list_extents = lambda ptr, lister=None: [(a, b - a) for a, b in tms_now]
    tms_now, posts._zero = [], lambda p, n: (_ for _ in ()).throw(RuntimeError("no stream"))
    try:
        posts.apply(2)
        raise SystemExit("it did not fail")
    except RuntimeError as exc:
        assert "no stream" in str(exc)
    assert posts.mapped_rows is None and "spans" not in posts.posts[0]
    pool.clear()
    assert FS.mapped_parts(table)[0] == (0, 7 * G // 4)
    print("DONE", flush=True)
    import os
    os._exit(0)
posts.apply(2)                                                       # two seats and the padding row
assert FS.table_rows() == (3, 9)
parts = FS.mapped_parts(table)
assert parts[0] == (0, 7 * G // 4) and parts[-1][1] == ROWS * LEN, parts
for a, b in parts:
    table.view(-1)[a:b].fill_(7)                                     # what requests leave there
if fault == "whole":
    FS.mapped_parts = lambda t: None
elif fault == "rows":
    FS.mapped_parts = lambda t: [(0, 3 * LEN)]
print("CLEAR", FS.mapped_parts(table), flush=True)
pool.clear()
assert not any(bool(table.view(-1)[a:b].any()) for a, b in parts), "an old entry is left"
posts.apply(8)
assert FS.table_rows() == (9, 9) and not bool(table.any()), "an old entry came back with its row"
assert pool.free_slots == list(range(1, ROWS)) and FS.mapped_parts(torch.zeros(3, 5, dtype=torch.int32)) is None
print("DONE", flush=True)
import os
os._exit(0)
'''


def _child(fault="0"):
    p = subprocess.run([sys.executable, "-c", CODE, fault], env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONFAULTHANDLER="0"), capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr[-2000:]


def test_the_table_is_cleared_where_it_has_memory_and_nowhere_else():
    rc, out, err = _child()
    assert rc == 0 and "DONE" in out, (rc, out, err)


def test_a_shrink_that_failed_half_way_counts_as_far_as_it_came():
    """The pages went, the plan was not written down: what the memory saver itself says is there is what is there."""
    rc, out, err = _child("half")
    assert rc == 0 and "DONE" in out, (rc, out, err)


def test_the_fill_over_the_whole_table_is_what_ended_the_server():
    rc, out, err = _child("whole")
    assert rc in (-signal.SIGSEGV, -signal.SIGBUS) and "CLEAR" in out and "DONE" not in out, (rc, out, err)


def test_whole_rows_alone_would_leave_old_entries_in_the_page_they_share():
    """Three rows are no whole number of pages: the last one reaches into the fourth row, which keeps those bytes when it comes back."""
    rc, out, err = _child("rows")
    assert rc == 1 and "an old entry is left" in err, (rc, out, err)


class _Seats:
    """The seats' runtime as the server's scheduler sees it: nine rows; when the warm phases are over the idle ones give their memory back at the next tick."""

    def __init__(self, table, stay=False):
        rb = int(table.shape[1]) * int(table.element_size())
        self.stay, self.log, self._hold_ask, self._hold_mib, self._hold_t0, self.clock = stay, [], False, 2106.0, 0.0, lambda: 0.0
        self.posts = types.SimpleNamespace(mapped_rows=int(table.shape[0]), posts=[{"name": "req_to_token", "kind": "rows", "ptr": int(table.data_ptr()), "rows": int(table.shape[0]), "row_bytes": rb,
                                                                                    "spans": ((0, int(table.numel()) * int(table.element_size())),)}], _old_extents=lambda p: p["spans"])
        self.rb, self.mapper = rb, types.SimpleNamespace(ops=types.SimpleNamespace(posts=self.posts))

    def flush_barrier(self, *a):
        self.log.append("barrier")

    def event(self, what):
        """The map thread takes a moment for it."""
        self.log.append(what)
        if not self.stay:
            threading.Timer(0.15, self._gone).start()

    def _gone(self):
        self.posts.posts[0]["spans"] = ((0, 2 * self.rb),)
        self.posts.mapped_rows = 2


def _world_with_seats(monkeypatch, stay=False):
    v = PW.Server()
    table = v.s.req_to_token_pool.req_to_token
    assert int(table.shape[0]) > 3
    seats = FS._RT = _Seats(table, stay)
    monkeypatch.setattr(FS, "_wake", lambda why: None)
    return v, table, seats


def test_the_boots_proof_runs_with_the_idle_rows_gone(monkeypatch, caplog):
    v, table, seats = _world_with_seats(monkeypatch)
    n = int(table.shape[0])
    table[2:].fill_(7)                                                             # (no memory there: whoever writes to it is seen)
    with caplog.at_level("INFO"):
        assert v.prove() == "ok"
    kinds = [re.sub(r"[\d-]+$", "", r[len(R.PROOF):]) for r in v.seen]
    assert kinds == ["first", "seats", "long", "finding", "fresh", "back"] and v.resets == 1 and "warm_end" in seats.log and FS._WARM["over"]
    assert not bool(table[:2].any()) and bool((table[2:] == 7).all()), "the reset touched rows without memory"
    assert "barrier" in seats.log[seats.log.index("warm_end"):], "a map job on its way was not waited for"
    line = next(r.getMessage() for r in caplog.records if "PROOF PASSED" in r.getMessage())
    assert f"; 2 of {n} rows of the request table had memory" in line and R.status(v.s)["rows"] == (2, n)


def test_a_proof_whose_seats_give_nothing_back_says_so_and_goes_on(monkeypatch, caplog):
    v, table, _seats = _world_with_seats(monkeypatch, stay=True)
    t = [0.0]
    with caplog.at_level("INFO"):
        try:
            got = R.prove(v.ask, v.state, clock=lambda: t[0], sleep=lambda s: (t.__setitem__(0, t[0] + 0.02), PW.time.sleep(0.001)), limit_s=600.0)
        finally:
            v.stop = True
            v.t.join(5)
    assert got == "ok" and "no seat has given its rows back" in caplog.text and "rows of the request table had memory" not in next(r.getMessage() for r in caplog.records if "PROOF PASSED" in r.getMessage())


HALF = r'''
import sys, types
from flliper.srt import formhp_pool_rebuild as R
name = "flliper.srt.formhp_seats"
assert callable(getattr(sys.modules.get(name), "table_rows", None)), "the seats' module does not come with the rebuild's"
sys.modules[name] = types.ModuleType(name)                         # what another thread that loads it for the first time leaves there meanwhile
assert R.status()["rows"] is None
R.order(R.SEATS + "1")
print("DONE")
'''


def test_the_rebuild_never_sees_the_seats_half_loaded():
    """The reading of the boot's proof took the module out of sys.modules while clear(), on the scheduler's thread, was loading it: AttributeError, and the server did not go on the air."""
    p = subprocess.run([sys.executable, "-c", HALF], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "DONE" in p.stdout, (p.returncode, p.stdout[-400:], p.stderr[-1500:])


def test_a_server_without_seats_is_asked_nothing_new():
    v = PW.Server()
    assert v.prove() == "ok" and not any(r.startswith(R.SEATS) for r in v.seen) and R.status(v.s)["rows"] is None


def test_the_first_foreign_request_finds_the_hold_gone_already(monkeypatch):
    seats = FS._RT = _Seats(torch.zeros((9, 100), dtype=torch.int32))
    monkeypatch.setattr(FS, "_wake", lambda why: None)
    FS.warm_over(R.SEATS + "1")
    FS.note_request_in("somebody")
    FS.warm_over("again")
    assert seats.log == ["warm_end"] and FS._WARM["over"] and not FS._WARM["pending"] and seats._end_flag
    monkeypatch.setattr(FS, "_WARM", {"pending": True, "over": False, "peak": 0})
    FS.note_request_in(R.SEATS + "2")                                              # (a rid of the boot's own is no foreign request)
    assert not FS._WARM["over"]
    FS.note_request_in("somebody else")
    assert FS._WARM["over"] and seats.log == ["warm_end", "warm_end"]
