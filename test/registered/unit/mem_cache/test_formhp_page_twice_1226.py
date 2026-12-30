# SPDX-License-Identifier: Apache-2.0
"""FORMHP-POOL-REBUILD, the whole way of a page with two owners: a prompt cut off the page grid, its answer filed, the idle check, the lists made anew while the idle seats' rows have no memory.

A prompt was read in two pieces, the first one no whole number of pages long. The state the second piece keeps lies on the grid counted from there, inside a page. A question for one token ends with that piece: the
tree cuts the prompt at the state and gives the rest back, then cuts it to whole pages and gives that rest back, too. The page both cuts lie in went back twice. The next idle check found it and had everything made
anew; that filled the whole table of the requests' rows with zeros, also the rows of idle seats, which have no memory: an MMU fault, and the server was gone.

Real here: the tree, the pages, the state slots, the row table and its pages, the idle check with its ledger, the finding, the reset. The table lies in memory whose pages are really taken away (mprotect), so this
part runs in a process of its own. CPU only."""
from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pool_rebuild as R  # noqa: E402
from flliper.srt.managers.scheduler_components.idle_census_cadence import IdleCensusCadence  # noqa: E402
from flliper.srt.managers.scheduler_components.invariant_checker import SchedulerInvariantChecker  # noqa: E402
from flliper.srt.mem_cache.allocator import free_trail as FT  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    spec = importlib.util.spec_from_file_location("_t_" + name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EA = _module("test_formhp_end_anchor_1225")
PAGE = 64


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_PDFLIP_FORK_ANCHOR_TOKEN", "FLLIPER_PDFLIP_TURN_ANCHOR_TOKEN", R.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D"), monkeypatch.setenv("FLLIPER_FORMHP", "1")
    R.reset_for_tests(), FT.reset_for_tests()
    yield
    R.reset_for_tests(), FT.reset_for_tests()


def one_token(w, ids, pieces):
    """A question for one token: the answer is there with the last piece, the prompt is filed by the end of the request alone."""
    filed = w.tree.cache_unfinished_req
    w.tree.cache_unfinished_req = lambda req, chunked=False, **k: filed(req, chunked=True, **k) if chunked else None
    try:
        return w.ask(ids, pieces=pieces)
    finally:
        del w.tree.cache_unfinished_req


class _Checker(SchedulerInvariantChecker):
    """The idle check as the server runs it, on this tree and these pages."""

    def __init__(self, w):
        self.w, self.tree_cache, self.server_args, self.is_hybrid_swa, self.is_hybrid_ssm = w, w.tree, w.sa, False, True
        self.pool_stats_observer = NS(session_held_tokens=lambda: 0)
        self.idle_census = IdleCensusCadence()

    def _allocator(self):
        return self.w.alloc

    def look(self):
        """-> did the ledger of the K/V pages balance? (What it does about a finding is done behind it.) A page nobody has would end the server here."""
        before = self.idle_census.agreed
        leak, msg = self._check_full_pool(NS(full_available_size=self.w.alloc.available_size(), full_evictable_size=self.w.tree.full_evictable_size()))
        assert not leak, msg
        return self.idle_census.agreed > before


CUTS = [(1283, 1040), (1283, 1072), (1280, 1040), (700, 333), (2000, 1000), (1283, 1100), (1283, 1024), (2000, 1999), (1283, 1282)]


@pytest.mark.parametrize("n,cut", CUTS, ids=[f"{n} cut at {c}" for n, c in CUTS])
def test_whatever_piece_a_prompt_is_read_in_every_page_goes_back_once(n, cut):
    w = EA.World(PAGE)
    chk = _Checker(w)
    assert chk.look()
    one_token(w, EA.text(n), (cut,))
    assert not FT.duplicated_ids(w.alloc).numel(), "a page stands on the free list twice"
    assert chk.look() and not R.closed()
    w.whole()
    again = one_token(w, EA.text(n + 200), ())                                     # ... and the next one goes on where it can, with the right rows and the right state
    assert again.found and again.found % PAGE == 0 and again.state == EA.read(0, EA.text(n + 200))
    w.whole()


def whole_way(fault):
    """In a process of its own: a page goes back twice, the idle check, the reset with rows that have no memory, a question afterwards."""
    import ctypes
    import mmap

    import torch

    from flliper.srt import formhp_seats as FS

    G = mmap.PAGESIZE
    w = EA.World(PAGE)
    old = w.pool.req_to_token
    rows, length = int(old.shape[0]), int(old.shape[1])
    size, item = rows * length * int(old.element_size()), int(old.element_size())
    alloc = -(-size // G) * G
    mem = mmap.mmap(-1, alloc + G)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mem))
    base += -base % G
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    table = torch.frombuffer((ctypes.c_uint8 * size).from_address(base), dtype=old.dtype).view(rows, length)
    table.copy_(old)
    w.pool.req_to_token = table

    class Tms:
        available = True

        def info(self, ptr):
            return NS(size=alloc)

        def set_spans(self, ptr, spans, now=True):
            assert libc.mprotect(base, alloc, 0) == 0
            for a, b in spans:
                assert libc.mprotect(base + a, b - a, 3) == 0
            return 0

    posts = FS.SeatPosts(Tms(), G, rows - 1, zero=lambda p, n: ctypes.memset(p, 0, n))
    posts.add_rows("req_to_token", table, rows, length * item)
    FS._RT = NS(flush_barrier=lambda *a: None, note_request_end=lambda: None, boss=None, mapper=NS(ops=NS(posts=posts)))
    chk, ids = _Checker(w), EA.text(1283)
    one_token(w, ids, (1040,))
    page = int(w.alloc.free_pages[-1] if w.alloc.release_pages.numel() == 0 else w.alloc.release_pages[-1])
    if not FT.duplicated_ids(w.alloc).numel():
        w.alloc.free(torch.arange(page * PAGE, page * PAGE + 16))                  # the second return of a page, as the tree made it
    posts.apply(2)                                                                 # the server is idle: two seats and the padding row keep their memory
    assert FS.table_rows() == (3, rows)
    assert not chk.look() and R.closed(), "the idle check has not seen the page"
    if fault == "whole table":
        FS.mapped_parts = lambda t: None
    sched = NS(tree_cache=w.tree, req_to_token_pool=w.pool, token_to_kv_pool_allocator=w.alloc, running_batch=NS(reqs=[]), waiting_queue=[], is_fully_idle=lambda: True, idle_blockers=lambda: [])
    print("RESET", flush=True)
    assert R.tick(sched) and not R.closed()
    assert R.count(sched) == {"pages": int(w.alloc.num_pages), "slots": int(w.pool.mamba_allocator.size), "twice": 0, "foreign": 0} and not w.kept()
    assert chk.look()
    posts.apply(rows - 1)                                                          # everybody comes back
    assert not bool(table.any()), "an old entry came back with its row"
    got = one_token(w, ids, (1024,))
    assert got.found == 0 and got.state == EA.read(0, ids) and chk.look()
    w.whole()
    print("DONE", flush=True)


def _child(fault=""):
    code = f"import importlib.util as u; s = u.spec_from_file_location('_t_page_twice', {os.path.abspath(__file__)!r}); m = u.module_from_spec(s); s.loader.exec_module(m); m.whole_way({fault!r}); import os; os._exit(0)"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", FLLIPER_PDFLIP_GROUP="D", FLLIPER_FORMHP="1", PYTHONFAULTHANDLER="0", TRITON_INTERPRET="1", PYTHONWARNINGS="ignore")
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr[-1500:]


def test_the_server_that_finds_a_page_twice_makes_everything_anew_and_answers_on():
    rc, out, err = _child()
    assert rc == 0 and "DONE" in out, f"{rc}\n{out}\n{err}"


def test_the_reset_over_the_whole_table_is_what_ended_it():
    rc, out, err = _child("whole table")
    assert rc in (-signal.SIGSEGV, -signal.SIGBUS) and "RESET" in out and "DONE" not in out, f"{rc}\n{out}\n{err}"
