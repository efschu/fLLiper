# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-COLLECT-WINDOW (layers/moe/formhp_collect_window.py): a prefill round's answers queued with its requests, whole windows at a time.

1. whole rounds: the REAL host runtime, two partner threads with their flag loop and the exchange over the in-process fabric (the rig of the wavefront tests), against the same round collected chunk by
   chunk: one to four ranges, one to eight chunks over two slots;
2. the exchange alone with three partners, one of which answers its hit rows only: sums, dead partner, old header, lead, order of a request into a used slot, what falls back and when;
3. the library: its self-test, the order landing -> credit under a partner that writes the slot the moment it may, the CUDA build.

The library's CPU build runs a thread per seat as the seat's stream: links run while the host's thread goes on, as on a card."""

from __future__ import annotations

import ctypes
import gc
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit as kit
import test_formhp_exchange_1025 as wp4
import test_formhp_pfovl_1026 as ovl
import test_formhp_pfpipe_1027 as pipe
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_collect_window as CW
from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="stage-a-test-cpu")

rig_factory = ovl.rig_factory
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _switched_on(monkeypatch):
    """The way under test is off by default since 23.12.2026."""
    monkeypatch.setenv(CW.ENV, "1")


@pytest.fixture(scope="module", autouse=True)
def _libs():
    formhp_pfcpp.prepare(("cpu",), wait=True)
    CW.prepare(("cpu",), wait=True)
    assert CW.lib("cpu") is not None, CW._FAILED
    yield


@pytest.fixture(autouse=True)
def _way(monkeypatch):
    """The card collects by itself -- on the CPU build -- whatever the width, and the rig's wires name the address of a consumed word."""
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "0")
    monkeypatch.setattr(wp4.PutTransport, "flag_word", lambda self, dst, off: (int(self.fabric.windows[dst].data_ptr()) + int(off), False), raising=False)


def _round_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SE5-DEVCOLLECT round=")]


def _value(line, key):
    return line.split(f" {key}=")[1].split()[0]


# ---------------------------------------------------------------------------------------------------------------------
# 1. whole rounds
# ---------------------------------------------------------------------------------------------------------------------
def _compare(rig_factory, caplog, T, run, seed=3):
    """The round through ``run`` the window way and, on a rig of its own, chunk by chunk; -> the rig of the window way (closed) and its round line."""
    r_ref, r = rig_factory(), rig_factory()
    r_ref.ex[0].DC_ALLOW_CPU = False
    toy, x = ovl.make_toy(r_ref), ovl.tokens(T, seed)
    y_ref, _ = ovl.sequential(r_ref, toy, x, [0])
    spins = r.ex[0].stats["waits"]
    with caplog.at_level("INFO"):
        y = run(r, toy, x)
    assert torch.equal(y, y_ref)
    assert r.ex[0].stats["waits"] == spins, "the host's thread spun on a flag"
    for a in (r_ref, r):
        a.close()
    fw.check_flag_agreement(r.traces[0], {kit.P1: r.traces[kit.P1], kit.P2: r.traces[kit.P2]}, kit.L, depth=2)
    lines = _round_lines(caplog)
    assert len(lines) == 1 and " way=window " in lines[0], lines
    n = -(-T // 8)
    assert f" chunks={n * kit.L} links={2 * n * kit.L} " in lines[0] and " hdr_unchecked=0 fallback_chunks=0 " in lines[0]
    cw = r.ex[0]._cw
    assert not cw.on and not cw.land and r.ex[0]._dc()["land"].inflight_bytes == 0       # everything of the round went back
    return r, lines[0]


@pytest.mark.parametrize("T", [8, 16, 21, 40, 61])
def test_a_round_of_one_range(rig_factory, caplog, T):
    _r, line = _compare(rig_factory, caplog, T, lambda r, toy, x: ovl.sequential(r, toy, x, [0])[0])
    groups = max(1, -(-(-(-T // 8)) // 2))      # the requests of a window go out two slots at a time
    assert int(_value(line, "calls")) == kit.L * (groups + 1)


@pytest.mark.parametrize("T,cuts", [(16, [8]), (21, [8]), (32, [8, 16]), (40, [8, 24]), (40, [24]), (40, [8, 16, 24]), (64, [16, 32, 48]), (61, [16, 32]), (24, [8, 16])])
def test_a_round_of_several_ranges(rig_factory, caplog, monkeypatch, T, cuts):
    taken, real = [], FormhpExchangeV2.collect_window_add
    monkeypatch.setattr(FormhpExchangeV2, "collect_window_add", lambda self, rnd, layer, total, k: (taken.append((layer, k)), real(self, rnd, layer, total, k))[1])
    r, _line = _compare(rig_factory, caplog, T, lambda r, toy, x: pipe.wavefront_k(r, toy, x, cuts)[0])
    # every range's answers are taken in at the range's own last chunk: an early range gets its rows and goes on while the later ones are still out
    assert taken == [(layer, -(-end // 8) - 1) for layer in range(kit.L) for end in (*cuts, T)]
    ln = [ln for ln in r.lines if "mode=wavefront" in ln]
    assert len(ln) == 1 and f" split={kit.L} joined=0 " in ln[0]
    # an early range's requests of the next window go out where it opens it: nothing waits for the thread to collect a chunk first
    assert " deferred_puts=0 " in ln[0] and " xwin_puts=0 " in ln[0], ln[0]


def test_a_window_that_cannot_go_early(rig_factory, caplog, monkeypatch):
    def run(r, toy, x):
        monkeypatch.setattr(r.host, "split_refusal", lambda T_: "routed_window")
        return pipe.wavefront_k(r, toy, x, [8, 16, 24])[0]

    r, _line = _compare(rig_factory, caplog, 40, run)
    assert f" split=0 joined={kit.L} " in [ln for ln in r.lines if "mode=wavefront" in ln][0]


def test_a_window_without_a_cold_stream_adds_to_its_own_experts(rig_factory, caplog):
    """No cold stream: this card's own experts are queued chunk by chunk in the loop -- all of a range before its answers."""
    def run(r, toy, x):
        r.host.cold_stream = None
        return ovl.sequential(r, toy, x, [0])[0]

    _compare(rig_factory, caplog, 40, run)


@pytest.mark.parametrize("T", [8, 21, 61])
def test_a_narrow_pass_goes_this_way_too(rig_factory, caplog, monkeypatch, T):
    """The width of FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS (641 rows as shipped) is the break-even of answers queued by Python one by one; a call for the whole window has none."""
    monkeypatch.delenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS")
    r, _line = _compare(rig_factory, caplog, T, lambda r, toy, x: ovl.sequential(r, toy, x, [0])[0])
    assert r.ex[0]._dc()["gate_passes"] == {"device": 1, "host": 0}      # booked as a pass the card collected


@pytest.mark.parametrize("why", ["switch", "library"])
def test_a_narrow_pass_that_cannot_go_this_way_is_collected_by_the_thread(rig_factory, caplog, monkeypatch, why):
    """Not by the chain out of Python, which costs more than it saves below that width -- also where the refusal comes after the way was asked for."""
    monkeypatch.delenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS")
    if why == "switch":
        monkeypatch.setenv(CW.ENV, "0")
    else:
        monkeypatch.setattr(CW, "lib", lambda *_a, **_k: None)
    r = rig_factory()
    toy, x = ovl.make_toy(r), ovl.tokens(21, 3)
    waits = r.ex[0].stats["waits"]
    with caplog.at_level("INFO"):
        ovl.sequential(r, toy, x, [0])
    r.close()
    assert not _round_lines(caplog) and r.ex[0].stats["waits"] > waits
    assert r.ex[0]._dc()["gate_passes"] == {"device": 0, "host": 1}


def test_partners_that_compute_cold_shares_keep_the_way_before(rig_factory, caplog):
    r = rig_factory()
    r.host.peer_cold = object()
    assert fw.FormhpHostRuntime._collect_whole(r.host, 0, plan_chunks(16, 8), CPU) is False
    r.host.peer_cold = None
    r.close()


def test_rounds_of_both_ways_share_one_exchange(rig_factory, caplog, monkeypatch):
    """The switch may change in the running server: a round keeps its way, the next one asks again."""
    r = rig_factory()
    toy = ovl.make_toy(r)
    ways = []
    with caplog.at_level("INFO"):
        for T, cuts, sw in ((40, [8, 16], "1"), (21, None, "0"), (32, [8, 16, 24], "1"), (16, [8], "0"), (40, None, "1")):
            monkeypatch.setenv(CW.ENV, sw)
            x = ovl.tokens(T, seed=T)
            y = ovl.sequential(r, toy, x, [0])[0] if cuts is None else pipe.wavefront_k(r, toy, x, cuts)[0]
            ref = rig_factory()
            ref.ex[0].DC_ALLOW_CPU = False
            assert torch.equal(y, ovl.sequential(ref, ovl.make_toy(ref), x, [0])[0]), T
            ref.close()
            ways.append(" way=window " in _round_lines(caplog)[-1])
            caplog.clear()
    r.close()
    assert ways == [True, False, True, False, True]
    fw.check_flag_agreement(r.traces[0], {kit.P1: r.traces[kit.P1], kit.P2: r.traces[kit.P2]}, kit.L, depth=2)


# ---------------------------------------------------------------------------------------------------------------------
# 2. the exchange alone
# ---------------------------------------------------------------------------------------------------------------------
H, SUB, DEPTH, PEERS = 16, 8, 2, (1, 2, 3)


def _geo():
    base = dict(host_rank=0, peers=PEERS, hidden_size=H, top_k=2, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=SUB, buffer_depth=DEPTH, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


class World:
    def __init__(self, T, compact=()):
        self.geo, fab = _geo(), ft.InProcessFabric()
        self.exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), self.geo, r, dtype=torch.bfloat16) for r in (0, *PEERS)}
        self.host, self.T, self.plan = self.exs[0], T, plan_chunks(T, SUB)
        if compact:
            self.host.set_compact_peers({p: 5 for p in compact}, tier_source=lambda: None)
            self.host._compact_ndev = {}
        self.g = torch.Generator().manual_seed(5)
        self.threads = []

    def rows(self, k):
        return self.plan.counts[k]

    def hit_rows(self, peer, rnd, layer, k0, perms, hits):
        """What a compact request leaves behind (FormhpExchangeV2.compact_open): the lists of a range's chunks one behind the other, in one tensor each."""
        ridx, n = torch.cat(perms), torch.tensor(hits, dtype=torch.int32)
        for i in range(len(perms)):
            key = (FX.seq_of(rnd, layer, 4), k0 + i, self.geo.seat_of(peer))
            self.host._compact_puts[key], self.host._compact_ndev[key] = (ridx[i * SUB: i * SUB + self.rows(k0 + i)], hits[i]), (n[i: i + 1], None)

    def part(self, k):
        return torch.randint(-8, 9, (self.rows(k), H), generator=self.g).float()

    def answer(self, peer, rnd, layer, k, part, hits=None):
        if hits is None:
            self.exs[peer].send_partial(part, rnd, layer, k, self.plan.n_chunks, deadline_s=5.0)
        else:
            self.exs[peer].send_partial_compact(part[:hits], rnd, layer, k, self.plan.n_chunks, self.rows(k), deadline_s=5.0)

    def later(self, fn):
        t = threading.Thread(target=fn, daemon=True)
        t.start()
        self.threads.append(t)

    def join(self):
        for t in self.threads:
            t.join(10.0)
            assert not t.is_alive()


def _whole_window(w, rnd, layer, *, slow=0.0):
    """One window: every partner answers every chunk from a thread of its own; -> (sum of the window way, what it must be)."""
    parts = {p: [w.part(k) for k in range(w.plan.n_chunks)] for p in PEERS}

    def work(p):
        for k, part in enumerate(parts[p]):
            time.sleep(slow)
            w.answer(p, rnd, layer, k, part)

    for p in PEERS:
        w.later(lambda p=p: work(p))
    base = torch.randint(-8, 9, (w.T, H), generator=w.g).float()
    total = base.clone()
    w.host.collect_window_queue(rnd, layer, w.plan.n_chunks)
    w.host.collect_window_add(rnd, layer, total, w.plan.n_chunks - 1)
    return total, base + sum(torch.cat(v) for v in parts.values())


def test_a_seat_of_hit_rows_between_seats_of_all_rows():
    """Rank 2 answers its hit rows only; its lists were made for two pieces of the window, so no call spans both."""
    w = World(21, compact=(2,))
    hits = [3, 0, 5]
    perm = [torch.randperm(w.rows(k), generator=w.g) for k in range(3)]
    w.hit_rows(2, 0, 1, 0, perm[:1], hits[:1])
    w.hit_rows(2, 0, 1, 1, perm[1:], hits[1:])
    assert w.host.collect_window_begin(0, w.plan, CPU)
    parts = {p: [w.part(k) for k in range(3)] for p in PEERS}
    base = w.part(0).repeat(3, 1)[:21]
    want = base.clone()
    for k in range(3):
        at = k * SUB
        want[at: at + w.rows(k)] += parts[1][k] + parts[3][k]
        want[at + perm[k][: hits[k]]] += parts[2][k][: hits[k]]

    def work(p):
        for k in range(3):
            w.answer(p, 0, 1, k, parts[p][k], hits[k] if p == 2 else None)

    w.host.collect_window_queue(0, 1, 3)
    for p in PEERS:
        w.later(lambda p=p: work(p))
    total = base.clone()
    w.host.collect_window_add(0, 1, total, 2)
    assert torch.equal(total, want)
    assert w.host._cw.calls == 4 and not w.host._compact_puts and not w.host._compact_ndev       # two pieces, queued and added; the lists went back
    line = w.host.devcollect_round_end()
    assert " links=9 " in line and w.host.compact_stats is not None
    w.join()


def test_a_seat_that_answers_another_number_of_hit_rows_is_named():
    w = World(8, compact=(2,))
    w.hit_rows(2, 0, 0, 0, [torch.arange(8)], [3])
    assert w.host.collect_window_begin(0, w.plan, CPU)
    w.host.collect_window_queue(0, 0, 1)
    for p in PEERS:
        w.answer(p, 0, 0, 0, w.part(0), 2 if p == 2 else None)
    w.host.collect_window_add(0, 0, torch.zeros(8, H), 0)
    with pytest.raises(FX.FormhpHeaderMismatch, match="the seat answered 2 rows, the host sent 3"):
        w.host.devcollect_round_end()


def test_hit_rows_whose_lists_lie_apart_go_chunk_by_chunk_and_missing_ones_are_named():
    """The kernel that finds a range's rows at once was refused: every request found its own, and the lists lie wherever they lie."""
    w = World(16, compact=(2,))
    for k in range(2):
        w.hit_rows(2, 0, 0, k, [torch.arange(8).flip(0)], [4 + k])
    assert w.host.collect_window_begin(0, w.plan, CPU)
    part = {(p, k): w.part(k) for p in PEERS for k in range(2)}
    for p in PEERS:
        for k in range(2):
            w.answer(p, 0, 0, k, part[p, k], 4 + k if p == 2 else None)
    w.host.collect_window_queue(0, 0, 2)
    total, want = torch.zeros(16, H), torch.cat([part[1, k] + part[3, k] for k in range(2)])
    for k in range(2):
        want[k * 8 + 7 - torch.arange(4 + k)] += part[2, k][: 4 + k]
    w.host.collect_window_add(0, 0, total, 1)
    assert torch.equal(total, want) and w.host._cw.calls == 4
    with pytest.raises(FX.FormhpHeaderMismatch, match="no compact put named them for seq 1 chunk 0"):
        w.host.collect_window_queue(0, 1, 2)
    w.host.devcollect_round_end()


def test_an_answer_with_an_old_header_is_named_at_the_rounds_end():
    w = World(16)
    assert w.host.collect_window_begin(3, w.plan, CPU)
    w.host.collect_window_queue(3, 2, 2)
    for p in PEERS:
        w.answer(p, 3, 2, 0, w.part(0))
    for p in PEERS:
        if p != 2:
            w.answer(p, 3, 2, 1, w.part(1))
    seat, use = w.geo.seat_of(2), w.host._use(3, 2, 1)       # rank 2, chunk 1: the flag of this window over the header of the one before
    at = w.geo.host_part_slot(seat, 1)
    w.host.window[at: at + 16] = torch.tensor([FX.seq_of(3, 1, 4), 1, 2, 8], dtype=torch.int32).view(torch.uint8)
    w.exs[2].transport.set_flag(0, w.geo.host_part_arrive_flag(seat, 1), use)
    w.host.collect_window_add(3, 2, torch.zeros(16, H), 1)
    with pytest.raises(FX.FormhpHeaderMismatch, match="seat 1, rank 2.*woke on a header with seq 13, expected 14"):
        w.host.devcollect_round_end()


def test_a_dead_partner_ends_the_round_by_name_and_the_next_round_runs():
    w = World(16)
    dead = {2}
    w.host.liveness = lambda r: "test" if r in dead else None
    assert w.host.collect_window_begin(0, w.plan, CPU)
    w.host.collect_window_queue(0, 0, 2)
    for p in PEERS:
        if p != 2:
            for k in range(2):
                w.answer(p, 0, 0, k, w.part(k))
    t0 = time.monotonic()
    w.host.collect_window_add(0, 0, torch.zeros(16, H), 1)      # the watchdog frees the links of the dead one: the thread does not stay in here
    with pytest.raises(FX.FormhpPeerGone) as e:
        w.host.devcollect_round_end()
    assert e.value.args and "2" in str(e.value) and time.monotonic() - t0 < 5.0
    assert not w.host._cw.on and w.host._dc()["land"].inflight_bytes == 0
    dead.clear()
    assert w.host.collect_window_begin(1, w.plan, CPU)
    total, want = _whole_window(w, 1, 0)
    assert torch.equal(total, want) and " way=window " in w.host.devcollect_round_end()
    w.join()


def test_a_round_that_never_ended_is_finished_before_the_next():
    w = World(16)
    assert w.host.collect_window_begin(0, w.plan, CPU)
    w.host.collect_window_queue(0, 0, 2)
    for p in PEERS:
        w.later(lambda p=p: [time.sleep(0.05), [w.answer(p, 0, 0, k, w.part(k)) for k in range(2)]])
    assert w.host.collect_window_begin(1, w.plan, CPU)       # the pass broke off: its links run out first
    total, want = _whole_window(w, 1, 0)
    assert torch.equal(total, want)
    w.host.devcollect_round_end()
    w.join()


@pytest.mark.parametrize("first,then", [((3,), ()), ((), (3,)), ((2, 3), ()), ((3,), (2,))])
def test_a_seat_that_joins_or_leaves_does_not_void_the_answers_of_the_round_before(first, then):
    """23.12.2026, the end of the server (``the event of a link could not be asked: code 1001``): a V100 took part in a round again, so the collector was opened anew -- and the first request of
    that round asked, as every first request does, whether the last answers of the round BEFORE were through (``_pfo_slot_state`` -> ``dc_slot_pending``). Their events belonged to the collector that had
    just been closed."""
    w = World(16)
    ex, last = w.host, w.plan.n_chunks - 1

    def round_(rnd, out):
        ex.sit_out(rnd, out)
        assert w.host.collect_window_begin(rnd, w.plan, CPU)
        ps = [p for p in PEERS if p not in out]
        parts = {p: [w.part(k) for k in range(2)] for p in ps}
        for p in ps:
            w.later(lambda p=p: [w.answer(p, rnd, 3, k, parts[p][k]) for k in range(2)])
        total = torch.zeros(16, H)
        ex.collect_window_queue(rnd, 3, 2)
        ex.collect_window_add(rnd, 3, total, 1)
        assert torch.equal(total, sum(torch.cat(v) for v in parts.values()))
        ex.devcollect_round_end()
        w.join()
        return ps

    ps = round_(0, first)
    old = ex._cw.hd
    ex.sit_out(1, then)
    assert ex.collect_window_begin(1, w.plan, CPU) and ex._cw.hd is not old                  # other seats: the collector was opened anew
    assert ex.dc_slot_pending(ps, 0, 3, last) == [] and ex.dc_window_pending(0, 3) is False    # the crash
    assert not any(ex.dc_order_after_read(p, 0, 3, last) for p in ps)
    round_(1, then)
    ref = weakref.ref(old)
    del old
    round_(2, then)                                                                           # the slots of both chunks have new occupants: nobody asks for the old events any more ...
    if set(PEERS) - set(then) >= set(ps):
        gc.collect()
        assert ref() is None                                                                   # ... and the old collector is closed


@pytest.mark.parametrize("ahead", [1, 2])
def test_the_thread_keeps_a_lead_of_so_many_windows(monkeypatch, ahead):
    monkeypatch.setenv(CW.LEAD_ENV, str(ahead))
    w = World(16)
    assert w.host.collect_window_begin(0, w.plan, CPU)
    monkeypatch.setenv(CW.LEAD_ENV, "3")        # changed in the running server: the round keeps its lead
    assert w.host.collect_window_lead(0, 0) == 0.0 and w.host.collect_window_lead(7, 1) == 0.0       # nothing before it; another round
    _whole_window(w, 0, 0)
    gate = threading.Event()

    def work(p):
        gate.wait(5.0)
        for k in range(2):
            w.answer(p, 0, 1, k, w.part(k))

    for p in PEERS:
        w.later(lambda p=p: work(p))
    w.host.collect_window_queue(0, 1, 2)
    last = [w.host._cw.tickets[1][s][-1] for s in range(3)]
    asked = []

    def idle():
        asked.append(all(w.host._cw.hd.query(t) for t in last))
        if len(asked) == 5:
            gate.set()

    if ahead == 2:
        assert w.host.collect_window_lead(0, 2, idle) < 0.05 and not asked      # window 1 is out, and window 2 may be opened: window 0 is answered
    waited0 = w.host.stats["waited_s"]
    s = w.host.collect_window_lead(0, 1 + ahead, idle)       # before that window is opened: every answer of window 1 is in
    assert s >= 0.004 and w.host.stats["waited_s"] - waited0 == pytest.approx(s)
    assert len(asked) >= 5 and not asked[0] and all(w.host._cw.hd.query(t) for t in last)
    w.host.collect_window_add(0, 1, torch.zeros(16, H), 1)
    assert f" ahead={ahead} " in w.host.devcollect_round_end()
    w.join()


@pytest.mark.parametrize("said,windows", [("", 1), ("1", 1), ("2", 2), ("9", 3), ("0", 1), ("two", 1)])
def test_the_lead_the_switch_names(monkeypatch, said, windows):
    from flliper.srt import formhp_pf2b_switches as SW

    monkeypatch.setenv(CW.LEAD_ENV, said)
    assert CW.lead_windows() == windows and {CW.ENV, CW.LEAD_ENV} <= set(SW.NAMES)


@pytest.mark.parametrize("T,cuts", [(40, [8, 24]), (64, [16, 32, 48])])
def test_whole_rounds_with_a_lead_of_two_windows(rig_factory, caplog, monkeypatch, T, cuts):
    monkeypatch.setenv(CW.LEAD_ENV, "2")
    _r, line = _compare(rig_factory, caplog, T, lambda r, toy, x: pipe.wavefront_k(r, toy, x, cuts)[0])
    assert " ahead=2 " in line


def test_a_request_into_a_used_slot_is_behind_the_answer_to_its_last_one():
    w = World(24)
    assert w.host.collect_window_begin(0, w.plan, CPU)
    w.host.collect_window_queue(0, 0, 2)
    assert w.host.dc_slot_pending(PEERS, 0, 0, 0) == list(PEERS) and w.host.dc_window_pending(0, 0)
    assert [ln.label for ln in w.host._dc()["chains"][1].links] == ["0:0:1", "0:1:1"]    # layer, chunk, seat: what the watchdog names
    done = []
    w.later(lambda: [w.host.dc_order_after_read(2, 0, 0, 0), done.append(time.monotonic())])
    time.sleep(0.05)
    assert not done                         # rank 2 has not answered chunk 0: its slot is not read yet
    w.answer(1, 0, 0, 0, w.part(0))         # another seat's answer says nothing about it
    time.sleep(0.05)
    assert not done
    w.answer(2, 0, 0, 0, w.part(0))
    w.join()
    assert len(done) == 1 and w.host.dc_slot_pending(PEERS, 0, 0, 0) == [3]
    w.answer(3, 0, 0, 0, w.part(0))
    for p in PEERS:
        w.answer(p, 0, 0, 1, w.part(1))
    w.host.collect_window_queue(0, 0, 3)
    for p in PEERS:
        w.answer(p, 0, 0, 2, w.part(2))
    w.host.collect_window_add(0, 0, torch.zeros(24, H), 2)
    assert w.host._xwin_credit_line(0)      # ... and is counted where it always was
    w.host.devcollect_round_end()


def test_no_room_for_the_landing_areas_keeps_the_way_before(monkeypatch, caplog):
    from flliper.srt import formhp_oom_retry

    def none(*_a, **_k):
        raise torch.cuda.OutOfMemoryError("test: nothing left")

    w = World(16)
    monkeypatch.setattr(formhp_oom_retry, "alloc_staged", none)
    with caplog.at_level("INFO"):
        assert not w.host.collect_window_begin(0, w.plan, CPU)
        assert not w.host.collect_window_begin(0, w.plan, CPU)
    assert w.host._dc()["land"].inflight_bytes == 0
    assert sum("no room for the landing areas" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.undo()


def test_a_library_that_fails_its_test_is_not_used(monkeypatch, caplog):
    w = World(16)
    monkeypatch.setattr(CW, "selftest", lambda lb, dev: "the sum is off by 1")
    with caplog.at_level("INFO"):
        assert not w.host.collect_window_begin(0, w.plan, CPU)
        assert "OFF rank=0 why=the self-test failed: the sum is off by 1" in w.host.collect_window_outlook(CPU)


def test_a_seat_without_an_address_keeps_the_way_before_and_a_copied_credit_serves(monkeypatch):
    """A route whose word takes no stream write (a V100 under another driver): with an address for a copy the seat takes part, its credit goes out by copies."""
    raw = ft.FabricTransport.flag_word
    monkeypatch.setattr(ft.FabricTransport, "flag_word", lambda self, dst, off: None if dst == 3 else raw(self, dst, off))
    monkeypatch.setattr(ft.FabricTransport, "flag_nonblocking", lambda self, dst: dst == 3, raising=False)
    w = World(24)
    assert not w.host.collect_window_begin(0, w.plan, CPU)
    monkeypatch.setattr(ft.FabricTransport, "flag_copy_address", lambda self, dst, off: raw(self, dst, off)[0], raising=False)
    w = World(24)
    assert w.host.collect_window_begin(0, w.plan, CPU)
    assert [w.host._cw.hd.spec.seat[s].credit_kind for s in range(3)] == [CW.CREDIT_WRITE, CW.CREDIT_WRITE, CW.CREDIT_COPY]
    total, want = _whole_window(w, 0, 0, slow=0.002)
    assert torch.equal(total, want)
    w.host.devcollect_round_end()
    w.join()
    assert w.exs[3]._read_u32(w.geo.peer_part_consumed_flag(0)) == w.host._use(0, 0, 2)


def test_a_v100s_route_names_where_a_copy_writes_its_flag():
    """The real route of a V100 (its window mapped, the ring of C++ copies in front of it) behind the real transport of the host."""
    from flliper.srt.layers.moe import formhp_v100_host as vh

    class Cuda:
        def register_io(self, address, length): ...
        def dev_ptr(self, host_address): return host_address
        def unregister(self, address): return True

    buf = (ctypes.c_uint8 * 8192)()
    at = types.SimpleNamespace(address=(ctypes.addressof(buf) + 4095) & ~4095, close=lambda: None)
    m = vh.PeerBar1Mapping.map({"kind": "bar1", "bdf": "0000:14:00.0", "bar1_offset": 0, "size": 4096, "runs": 1}, cuda=Cuda(), mapper=lambda path, length, offset: at, stream=object())
    m.ring_on = True
    route = ft.RoutedExchangeTransport(0, object(), {3: m})
    assert route.flag_copy_address(3, 16) == m.dev_ptr + 16
    assert [route.flag_copy_address(3, off) for off in (-4, 6, 4096)] == [None] * 3      # outside its window, not a word
    m.ring_on = False
    assert route.flag_copy_address(3, 16) is None                                        # the ring does not serve this route: neither does a copy of ours
    assert route.flag_copy_address(1, 16) is None                                        # a route without such an address


def test_the_boots_look(monkeypatch, tmp_path):
    """As construct_rank asks it: a rank without a card says nothing, a card whose library is not there or that fails says so and the boot goes on."""
    import test_formhp_construct_rank_wp11b as wp11b

    asked = []
    real = FormhpExchangeV2.collect_window_outlook
    monkeypatch.setattr(FormhpExchangeV2, "collect_window_outlook", lambda self, dev: (asked.append((self.is_host, dev)), real(self, dev))[1])
    boot, src = wp11b.nv.make_boot(tmp_path), wp11b.nv.SyntheticNvfp4Source()
    gpu = {t: wp11b.fc.MarlinArenas(wp11b.fc.build_marlin_arenas(src, boot.tables, t)) for t in (wp11b.TIER_HOST, wp11b.TIER_PEER1, wp11b.TIER_PEER2)}
    parts, errors = wp11b.run_ranks(boot, gpu, wp11b.fc.build_cpu_arenas(src, boot.tables))
    assert not errors and set(parts) == {0, 1, 2} and asked == [(True, None)]
    monkeypatch.undo()
    monkeypatch.setenv(CW.ENV, "1")
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setattr(CW, "lib", lambda kind: (_ for _ in ()).throw(OSError("no such file")))
    assert World(16).host.collect_window_outlook(torch.device("cuda", 0)) == f"{CW.MARK} BOOT OFF rank=0 why=OSError: no such file"
    monkeypatch.undo()
    monkeypatch.setenv(CW.ENV, "1")
    w = World(16)
    assert w.host.collect_window_outlook(CPU) == f"{CW.MARK} BOOT on rank=0 why=-"
    monkeypatch.setenv(CW.ENV, "0")
    assert f"BOOT OFF rank=0 why=switch {CW.ENV}=0" in w.host.collect_window_outlook(CPU)
    from flliper.srt import formhp_pf2b_switches
    from flliper.srt.environ import envs

    assert CW.ENV in formhp_pf2b_switches.NAMES
    monkeypatch.delenv(CW.ENV)
    assert envs.FLLIPER_FORMHP_COLLECT_WINDOW.get() == "0"          # off since 23.12.2026 (no gain, one end of the server)


# ---------------------------------------------------------------------------------------------------------------------
# 3. the library
# ---------------------------------------------------------------------------------------------------------------------
def test_what_the_library_refuses_is_named():
    with pytest.raises(RuntimeError, match="formhp_col_open refused: code 1001"):
        CW.Handle(CW.lib("cpu"), CW.OpenC())
    assert CW._code(1003 | (700 << 16)) == "code 1003 cuda 700"


def test_the_library_does_on_this_machine_what_it_must():
    assert CW.selftest(CW.lib("cpu"), CPU) == ""


def test_the_credit_goes_out_behind_the_landing():
    """A partner that writes its next answer into the slot the moment it may: with the credit in front of the landing the big copy would carry rows of that next answer."""
    lb = CW.lib("cpu")
    rows, hidden, n = 2048, 1024, 6
    slot = torch.zeros(64 + 16 + rows * hidden * 2, dtype=torch.uint8)
    base = int(slot.data_ptr())
    credit, header, status = torch.zeros(1, dtype=torch.int32), torch.zeros((n, 4), dtype=torch.int32), torch.zeros(2, dtype=torch.int32)
    spec = CW.OpenC()
    c = spec.seat[0]
    c.in_use, c.status = 1, int(status.data_ptr())
    c.flag[0], c.slot[0], c.credit[0] = base, base + 64, int(credit.data_ptr())
    spec.header_rows, spec.header_cap, spec.rows_max = int(header.data_ptr()), n, rows
    spec.timeout_ns, spec.events, spec.depth = int(10e9), 16, 1
    hd = CW.Handle(lb, spec, (slot, credit, header, status))
    land = torch.zeros((n * rows, hidden), dtype=torch.bfloat16)
    q = CW.QueueC()
    q.land[0], q.row_bytes, q.use0, q.seat_mask, q.rows, q.sub, q.k0, q.k1, q.header0, q.seq = int(land.data_ptr()), hidden * 2, 1, 1, n * rows, rows, 0, n, 0, 9
    assert lb.queue(hd.h, ctypes.byref(q)) == 0
    body = slot[80:].view(torch.bfloat16)
    word = credit.numpy()
    for k in range(n):
        while int(word[0]) != k:            # the slot is free: at once the next answer
            pass
        body.fill_(float(k + 1))
        slot[64:80].view(torch.int32)[:] = torch.tensor([9, k, n, rows], dtype=torch.int32)
        slot[0:4].view(torch.int32).fill_(k + 1)
    assert hd.sync(int(q.event0) + n - 1, 10.0)
    got = [land[k * rows: (k + 1) * rows].float() for k in range(n)]
    hd.close()
    assert [(float(g.min()), float(g.max())) for g in got] == [(k + 1.0, k + 1.0) for k in range(n)]
    assert lb.check is not None and header[:, 1].tolist() == list(range(n))


def test_every_kernel_of_the_file_is_loaded_at_the_start():
    src = open(os.path.join(formhp_pfcpp.CSRC_DIR, "formhp_collect.cu"), encoding="utf-8").read()
    kernels = set(re.findall(r"__global__ void (\w+)\(", src))
    table = set(re.findall(r"\{\(const void\*\) (\w+), \"\1\"\}", src))
    assert kernels and kernels == table


@pytest.mark.skipif(not (os.path.exists("/usr/local/cuda/bin/nvcc") or shutil.which("nvcc")), reason="no CUDA compiler here")
def test_the_cuda_build_compiles_for_both_cards(tmp_path):
    nvcc = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")
    so = str(tmp_path / "libformhp_collect.so")
    r = subprocess.run(["make", "-C", formhp_pfcpp.CSRC_DIR, "-f", "formhp_collect.mk", f"NVCC={nvcc}", f"COL_SO={so}", so], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    out = subprocess.run(["nm", "-D", so], capture_output=True, text=True).stdout
    for name in ("abi", "open", "close", "queue", "add", "check", "stamp", "event_query", "event_wait", "event_sync", "event_ms", "warm"):
        assert f" T formhp_col_{name}" in out
