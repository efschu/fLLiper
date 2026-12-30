# SPDX-License-Identifier: Apache-2.0
"""FORMHP-FLAG-VIEW: a 3080's thread reads the words of its own window with the processor, through the card's BAR1, not with a copy off the card.

24 passes of 16 384 rows written down mark by mark: the 4-byte copy a 3080 asks for its next request with lines up behind its own answer (10 MB, the same copy engine). In 270 to 280 of a pass's 380
sub-chunks the request had long arrived and the card stood 0.42 to 0.83 ms: 153 and 161 ms a pass.

The REAL link, transports and exchanges of five ranks (two 3080s, two V100 members) over a file that stands for the 3080s' memory: the window is one mapping of it, the processor's view another.
  * where a partner's window lies is told once, by the rank that has mapped it, the same call on every rank;
  * the view is read only, at any offset, and holds what the card writes; one byte more than the piece in BAR1 is refused;
  * it is taken only after a proof in the window itself; a view of another place, a file that cannot be mapped, a rank without a C++ wait keep the copies, by name, and the window is left as it was;
  * whole prefill and decode windows give the same sums, no word of a 3080's window is copied off the card, the switch turns it back in a running server;
  * a thread that sees its next request at once runs ahead, and only as far as an answer's slot is free."""
from __future__ import annotations

import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_einecode_la10_transport_1113 as la10
import test_formhp_qwen_mixed_inbox_1223 as mi
from flliper.srt.layers.moe import formhp_exchange as fx
from flliper.srt.layers.moe import formhp_pfcpp as pf
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
ENV = "FLLIPER_FORMHP_FLAG_VIEW"
LEAD = {1: 3 * 4096 + 512, 2: 7 * 4096}                                        # where the window lies in the card's memory: not at a page's begin for one of them


class CardRegion(la10._Region):
    """The region whose owner's bytes lie in a file (its card's memory); the host knows where, as ``DirectedRegion.peers`` does."""

    folder = None
    moved = 0

    def __init__(self, rank, sizes, registry):
        super().__init__(rank, sizes, registry)
        if sizes[rank] and rank in LEAD:                                          # (the host's own region, for the answers, stays plain memory)
            at, n = LEAD[rank], sizes[rank]
            self.tensor = torch.from_file(str(self.folder / f"card{rank}"), shared=True, size=at + n + 8192, dtype=torch.uint8)[at: at + n]
        self.peers = {p: types.SimpleNamespace(bar1_offset=LEAD[p] + self.moved, length=sizes[p]) for p in (1, 2)} if rank == 0 else {}


def _card():
    """The card of the thread that asks: a rank's thread its own, the test's the one it plays."""
    n = threading.current_thread().name
    return int(n.removeprefix("rank")) if n.startswith("rank") else ft._test_card


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(CardRegion, "folder", tmp_path)
    monkeypatch.setattr(la10, "_Region", CardRegion)
    monkeypatch.setattr(ft, "_own_bar1_file", lambda device: str(tmp_path / f"card{_card()}"))
    monkeypatch.setattr(ft, "_test_card", 1, raising=False)
    pf.prepare(("cpu",), wait=True)

    def make(moved=0):
        monkeypatch.setattr(CardRegion, "moved", moved)
        links, lines, down, _calls, regs, geo = mi._world(tmp_path)
        return links, down, regs, geo

    return make


def _partner(links, geo, rank, monkeypatch):
    monkeypatch.setattr(ft, "_test_card", rank)
    return fx.FormhpExchangeV2(links[rank].make(rank), geo, rank, dtype=torch.bfloat16)


# ---- where it lies, and the view --------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_place_is_told_once_to_all(world, monkeypatch):
    gathers = []
    real = ft.ThreadRendezvous.gather
    monkeypatch.setattr(ft.ThreadRendezvous, "gather", lambda self, obj: gathers.append(self.rank) or real(self, obj))
    links, _down, _regs, geo = world()
    assert {gathers.count(r) for r in range(5)} == {gathers.count(0)}                                       # nobody waits in a call the others do not make
    at = {r: getattr(links[r].make(r).own, "own_at", None) for r in range(5)}
    n = links[0].window_bytes
    assert at[1] == (LEAD[1], n) and at[2] == (LEAD[2], n) and at[0] is at[3] is at[4] is None


@pytest.mark.parametrize("rank", [1, 2])
def test_the_view_is_the_window_read_only(world, monkeypatch, rank):
    links, _down, _regs, geo = world()
    monkeypatch.setattr(ft, "_test_card", rank)
    t = links[rank].make(rank)
    win, view = t.local_window(geo.window_bytes), t.host_view(geo.window_bytes)
    assert view.data_ptr() != win.data_ptr() and view.numel() == geo.window_bytes
    win.copy_(torch.randint(0, 255, (geo.window_bytes,), dtype=torch.uint8))
    assert torch.equal(view, win)
    mm, arr = t.own._view
    assert not arr.flags.writeable
    with pytest.raises(TypeError):
        mm[0] = 1
    with pytest.raises(ft.FormhpTransportUnavailable, match="lie in one piece"):
        t.host_view(links[0].window_bytes + 1)
    assert links[0].make(0).host_view(64) is None and links[3].make(3).host_view(64) is None                  # the host's and a member's inbox is the processor's memory already


# ---- the proof ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_it_is_proven_in_the_window_and_leaves_it_as_it_was(world, monkeypatch):
    links, _down, _regs, geo = world()
    ex = _partner(links, geo, 1, monkeypatch)
    ex.window[: geo.peer_flag_bytes].view(torch.uint32).fill_(77)
    before = ex.window.clone()
    line = ex.take_flag_view(force=True)
    assert line.startswith("FORMHP-FLAG-VIEW ON rank=1:") and " us a look" in line and "? us" not in line and ex._flag_view is not None
    assert torch.equal(ex.window, before)
    assert ex._read_u32(4) == 77


@pytest.mark.parametrize("how,why", [("elsewhere", "patterns read wrong"), ("no file", "FileNotFoundError"), ("nobody said", "nobody said where"), ("no wait", "no C++ wait")])
def test_without_the_proof_the_copies_stay(world, monkeypatch, how, why):
    links, _down, _regs, geo = world(moved=4096 if how == "elsewhere" else 0)
    ex = _partner(links, geo, 1, monkeypatch)
    before = ex.window.clone()
    if how == "no file":
        monkeypatch.setattr(ft, "_own_bar1_file", lambda device: "/nowhere/resource1_wc")
    if how == "nobody said":
        ex.transport.own.own_at = None
    if how == "no wait":
        monkeypatch.setattr(pf, "wait_u32", lambda *a: None)
    line = ex.take_flag_view(force=True)
    assert line.startswith("FORMHP-FLAG-VIEW OFF rank=1:") and why in line and ex._flag_view is None
    assert torch.equal(ex.window, before)


def test_a_library_that_is_still_being_built_is_waited_for(world, monkeypatch):
    """The first start with other C++ sources: the proof came while the compiler ran, found no library and left the copies on until the next start. MUTANT: no wait in front of the second reading."""
    links, _down, _regs, geo = world()
    ex = _partner(links, geo, 1, monkeypatch)
    built, asked = dict(pf._LIBS), []
    monkeypatch.setattr(pf, "_LIBS", {})

    def prepare(kinds=("cpu", "cuda"), wait=False):
        asked.append((tuple(kinds), wait))
        if wait:                                                                      # the thread that builds has ended
            pf._LIBS.update(built)

    monkeypatch.setattr(pf, "prepare", prepare)
    line = ex.take_flag_view(force=True)
    assert line.startswith("FORMHP-FLAG-VIEW ON rank=1:") and ex._flag_view is not None
    assert asked[-1] == (("cpu",), True)


class _AnotherHead:
    """A view that shows the request slots as they are and the flag words, the head of the window, as they are not."""

    def __init__(self, view):
        self.view = view

    def __getitem__(self, part):
        got = self.view[part].clone()
        if not part.start:
            got[4] ^= 1
        return got


def test_the_flag_words_have_to_read_the_same_both_ways(world, monkeypatch):
    """The patterns go into the request slots only; the words this rank waits for lie elsewhere in the window."""
    links, _down, _regs, geo = world()
    ex = _partner(links, geo, 1, monkeypatch)
    real = ex.transport.host_view
    monkeypatch.setattr(ex.transport, "host_view", lambda n: _AnotherHead(real(n)))
    line = ex.take_flag_view(force=True)
    assert line.startswith("FORMHP-FLAG-VIEW OFF rank=1: the flag words read differently") and ex._flag_view is None


def test_the_host_a_member_and_a_window_in_the_processors_memory_have_nothing_to_do(world, monkeypatch):
    links, _down, _regs, geo = world()
    assert fx.FormhpExchangeV2(links[0].make(0), geo, 0, dtype=torch.bfloat16).take_flag_view(force=True) == ""
    assert _partner(links, geo, 1, monkeypatch).take_flag_view() == ""                                       # no card: the window is read where it lies anyway


# ---- whole windows --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _watch(monkeypatch, view=True):
    """Every partner takes its view before the barrier; -> (lines, the windows somebody asked the C++ side to read)"""
    lines, asked, mine = {}, [], {}
    push = fx.FormhpExchangeV2.set_push_peers

    def take(self, peers):
        push(self, peers)
        mine[self.rank] = (self.window.data_ptr(), self)
        if view:
            lines[self.rank] = self.take_flag_view(force=True)
        asked.clear()

    monkeypatch.setattr(fx.FormhpExchangeV2, "set_push_peers", take)
    for name in ("wait_u32", "wait_u32_hdr", "read_words"):
        real = getattr(pf, name)
        monkeypatch.setattr(pf, name, lambda win, *a, _r=real, _n=name: (asked.append((_n, win.data_ptr())), _r(win, *a))[1])
    return lines, asked, mine


@pytest.mark.parametrize("collect", [False, True], ids=["host thread", "card"])
@pytest.mark.parametrize("rows", [mi.SUB * 4, mi.SUB * 6 + 3])
def test_the_sums_are_the_same_and_no_word_of_a_3080_is_copied_off_it(world, monkeypatch, rows, collect):
    links, _down, _regs, geo = world()
    lines, asked, mine = _watch(monkeypatch)
    out, exs, errs = mi._run(links, geo, rows, device_collect=collect, monkeypatch=monkeypatch)
    assert not errs, errs
    n = fx.plan_chunks(rows, geo.prefill_sub_chunk_rows)
    want = torch.cat([torch.full((c, mi.H), 10.0 * (k + 1)) for k, c in enumerate(n.counts)])
    assert torch.equal(out[1], want) and torch.equal(out[2], torch.full((3, mi.H), 10.0))
    assert all(lines[r].startswith("FORMHP-FLAG-VIEW ON") for r in (1, 2)) and lines[0] == ""
    on_card = {mine[r][0] for r in (1, 2)}
    assert asked and not [a for a in asked if a[1] in on_card]
    # every wait of a 3080 ended in the view: a request a sub-chunk and the credits of the answers' slots
    for r in (1, 2):
        st = mine[r][1].stats
        assert st["flag_views"] == st["pf_cpp_waits"] >= n.n_chunks + 1, st


def test_the_switch_turns_it_back_in_the_running_server(world, monkeypatch):
    links, _down, _regs, geo = world()
    lines, asked, mine = _watch(monkeypatch)
    monkeypatch.setenv(ENV, "0")
    out, exs, errs = mi._run(links, geo, mi.SUB * 4, device_collect=False, monkeypatch=monkeypatch)
    assert not errs and torch.equal(out[2], torch.full((3, mi.H), 10.0))
    assert lines[1].startswith("FORMHP-FLAG-VIEW ON") and "flag_views" not in mine[1][1].stats
    assert [a for a in asked if a[1] == mine[1][0] and a[0] == "wait_u32_hdr"]
    monkeypatch.delenv(ENV)
    assert mine[1][1]._view_of(mine[1][1].window) is not None


def test_a_library_that_goes_away_falls_back_to_the_copies(world, monkeypatch):
    links, _down, _regs, geo = world()
    lines, asked, mine = _watch(monkeypatch)
    real = pf.wait_u32
    monkeypatch.setattr(pf, "wait_u32", lambda win, *a: None if threading.current_thread().name in ("rank1", "rank2") and mine.get(1) and mine[1][1]._flag_view is not None else real(win, *a))
    out, exs, errs = mi._run(links, geo, mi.SUB * 4, device_collect=False, monkeypatch=monkeypatch)
    assert not errs and torch.equal(out[2], torch.full((3, mi.H), 10.0)) and "flag_views" not in mine[1][1].stats


# ---- running ahead ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _ahead(links, geo, monkeypatch, view):
    """A partner whose card is slow: the answer of a sub-chunk leaves long after it was queued, and a copy off the card lines up behind it. -> how many requests its thread had seen before the first
    answer was out."""
    ex = _partner(links, geo, 1, monkeypatch)
    assert ex.take_flag_view(force=True).startswith("FORMHP-FLAG-VIEW ON")
    if not view:
        ex._flag_view = None
    host = fx.FormhpExchangeV2(links[0].make(0), geo, 0, dtype=torch.bfloat16)
    rows = geo.prefill_sub_chunk_rows * 4
    h, ids, w = torch.zeros(rows, mi.H, dtype=torch.bfloat16), torch.zeros(rows, mi.K, dtype=torch.int32), torch.ones(rows, mi.K)
    out, busy, seen = threading.Event(), [], []                                    # the card's answers still on their way
    win = ex.window.data_ptr()
    for name in ("wait_u32_hdr", "read_words"):
        real = getattr(pf, name)

        def off_the_card(t, *a, _r=real):
            if t.data_ptr() == win and busy:
                out.wait(5.0)                                                       # one copy engine: behind the 10 MB
            return _r(t, *a)

        monkeypatch.setattr(pf, name, off_the_card)
    for k in range(geo.buffer_depth):
        s = k * geo.prefill_sub_chunk_rows
        e = s + geo.prefill_sub_chunk_rows
        host.place_request_chunk(1, h[s: e], ids[s: e], w[s: e], 0, 1, k, 4, deadline_s=5.0)
    done = []

    def thread():
        for k in range(geo.buffer_depth):
            ex.await_request(0, 1, k, deadline_s=20.0)
            seen.append(k)
            busy.append(k)                                                          # its answer is queued, not out
        done.append(1)

    t = threading.Thread(target=thread, name="rank1", daemon=True)
    t.start()
    t.join(1.5)
    got = len(seen)
    out.set()
    t.join(20)
    assert done
    return got


def test_the_next_request_is_seen_while_the_last_answer_still_leaves(world, monkeypatch):
    links, _down, _regs, geo = world()
    assert geo.buffer_depth == 2
    assert _ahead(links, geo, monkeypatch, view=True) == 2


def test_counter_check_a_copy_off_the_card_waits_for_it(world, monkeypatch):
    links, _down, _regs, geo = world()
    assert _ahead(links, geo, monkeypatch, view=False) == 1
