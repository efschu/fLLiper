# SPDX-License-Identifier: Apache-2.0
"""qwen-1224: the ring for a table record can be at a partner card before the record is.

Start 16e, 24.12.: ``ACK-LAT record 2768 COMMIT: seat0=422095.1, seat1=422105.8, seat2=10.9, seat3=11.4``. The host puts a record into a 3080's window through a stream of its own card and rings
over a socket at once. Both 3080s were woken, found nothing, and blocked again; nobody rings twice, and without their answers the K/V may not grow: a prompt with 208 000 tokens stood 349 s beside idle
cards until a short question brought a round. Start 15d had the same six times in half an hour (2.3 to 6.2 s, always both 3080s, never a V100).

Here with the real classes: the host's control, the partners' controls, their loop (``FormhpPeerRuntime.serve_round``), the wake's sockets. No round runs in any of these tests.
Every docstring names the MUTANT that turns the test red."""
from __future__ import annotations

import logging
import mmap
import os
import threading
import time
import types
import uuid

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_peer_graph as PG  # noqa: E402
from flliper.srt import formhp_peerwake as W  # noqa: E402
from flliper.srt import formhp_worker_forward as FW  # noqa: E402
from flliper.srt.layers.moe import formhp_ack_bell as AB  # noqa: E402
from flliper.srt.layers.moe import formhp_control as C  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as VP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

HOST, P1, P2 = 0, 1, 2


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL", "0")
    W.reset_for_tests()
    yield
    W.reset_for_tests()


def _until(cond, secs=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        if cond():
            return True
        time.sleep(0.002)
    return bool(cond())


def _map():
    return types.SimpleNamespace(num_layers=1, num_experts=4, tier_of=torch.tensor([[HOST, P1, HOST, P1]], dtype=torch.uint8), slot_of=torch.zeros(1, 4, dtype=torch.int16),
                                 cpu_row=torch.full((1, 4), -1, dtype=torch.int32))


class Fabric:
    """The windows, and the host card's stream to the partners: what it carries lands ``late`` seconds after it was put, in order (0 = at once)."""

    def __init__(self, late=0.0):
        self.lay = C.ControlLayout(base=0, max_cells=16, n_peers=2)
        self.buf = {r: torch.zeros(self.lay.end + 64, dtype=torch.uint8) for r in (HOST, P1, P2)}
        self.late, self.t_ring, self.t_land = late, None, None
        self._lk = threading.Lock()

    def _write(self, dst, off, data):
        self.buf[dst][off:off + data.numel()] = data

    def put(self, dst, payload, off):
        data = payload.view(torch.uint8).reshape(-1).clone()
        if not self.late or dst == HOST:
            return self._write(dst, off, data)
        th = threading.Timer(self.late + (0.0 if off != self.lay.inbox_flag else 0.004), self._land, (dst, off, data))
        th.daemon = True
        th.start()

    def _land(self, dst, off, data):
        with self._lk:
            self._write(dst, off, data)
            if off == self.lay.inbox_flag:
                self.t_land = time.monotonic()

    def flag(self, dst, off, value):
        self.put(dst, torch.tensor([value], dtype=torch.uint32).view(torch.uint8), off)

    def ex(self, rank):
        buf = self.buf[rank]
        return types.SimpleNamespace(window=buf, rank=rank, is_host=rank == HOST, exchange_mode="put", _counter_base=0,
                                     geometry=types.SimpleNamespace(peers=frozenset({P1, P2}), host_rank=HOST, window_bytes=self.lay.end + 64),
                                     _read_u32=lambda off: int(buf[off:off + 4].view(torch.int32)[0]), _spin=lambda fn, **k: bool(fn()), _put_payload=self.put, _write_flag=self.flag)


class World:
    """One host control, two partners in their own loops, blocked in the host's IDLE. ``late``: how long after the ring a record lands."""

    def __init__(self, monkeypatch, late=0.0):
        self.fab = Fabric(late)
        h = self.host = C.HostControl.__new__(C.HostControl)
        h.ex, h.layout, h.counter_base = self.fab.ex(HOST), self.fab.lay, 0
        h.n_sent, h.expected_fp, h.last_kind, h.last_job, h.t_sent = 0, None, C.KIND_COMMIT, 0, 0.0
        h.gate, h.shadow, h.after_send, h.round_fn = None, None, None, None
        self.map, self.stop, self.wakes, self.rts, self.ths = _map(), False, {}, {}, []
        self.round = 0
        W.register_capability(W.CAPS_ALL)
        key = uuid.uuid4().hex[:16]
        for p in (P1, P2):
            pw = self.wakes[p] = W.PeerWake(key, p)
            assert pw.start()
        # one process here, two partners: each loop finds the wake of its own thread
        mine = threading.local()
        monkeypatch.setattr(W, "peer_wake", lambda: getattr(mine, "pw", None))
        monkeypatch.setattr(FW, "_peer_request_pending", lambda *a, **k: False)
        monkeypatch.setattr(FW, "_pf2b_detached_round", lambda rt: None)
        self.ringer = W._RINGER = W.PeerRinger(key, [P1, P2])
        for p in (P1, P2):
            pc = C.PeerControl.__new__(C.PeerControl)
            pc.ex, pc.tier_map, pc.layout, pc.seat, pc.counter_base = self.fab.ex(p), _map(), self.fab.lay, p - 1, 0
            pc.n_applied, pc.n_prepared, pc.data = 0, 0, None
            pc.round_fn = lambda: self.round
            rt = self.rts[p] = object.__new__(FW.FormhpPeerRuntime)
            rt._cursor = types.SimpleNamespace(layers=2, next_layer=0, round=0, broken=None)
            rt.graph = rt.lanes = rt.cold = rt.pf_relief_peer = None
            rt.control, rt.idle_poll_s, rt.deadline_s, rt.rounds_served, rt.exchange = pc, 2e-4, 10.0, 0, types.SimpleNamespace(rank=p)

            def go(rt=rt, pw=self.wakes[p]):
                mine.pw = pw
                rt.serve_round(lambda: self.stop)

            self.ths.append(threading.Thread(target=go, daemon=True))

    def idle(self):
        self.ringer.ring(W.CODE_IDLE)
        assert _until(lambda: all(pw.idle_signalled() for pw in self.wakes.values()))
        return self

    def start(self):
        for th in self.ths:
            th.start()
        time.sleep(0.15)
        return self

    def send(self, stamp=0):
        n = self.host.n_sent
        cells = np.array([[0, 2, P2 if n % 2 == 0 else HOST, 0, -1]], np.int32)
        C.apply_cells(self.map, cells)
        self.fab.t_ring = time.monotonic()
        return self.host.send(cells, C.tier_map_digest(self.map), job=n + 1, stamp=stamp)

    def naps(self):
        return sum(w.naps for w in (rt.__dict__.get("_rec_watch") for rt in self.rts.values()) if w is not None)

    def end(self):
        self.stop = True
        for pw in self.wakes.values():
            pw.poke(stop=True)
        for th in self.ths:
            th.join(3)
        for pw in self.wakes.values():
            pw.close()
        assert not any(th.is_alive() for th in self.ths)


@pytest.fixture
def world(monkeypatch):
    made = []

    def mk(late=0.0):
        made.append(World(monkeypatch, late))
        return made[-1]

    yield mk
    for w in made:
        w.end()


# ----------------------------------------------------------------------------------------------------------------------------------------- the partner looks until the record is there
def test_the_record_lands_after_the_ring_and_both_cards_answer(world):
    """Record 2768: the ring is there 60 ms before the record. Both partners answer as soon as it is in their windows, without a round, without a second ring, and block again afterwards.
    MUTANT: ``record_open`` answers False (a partner that finds nothing blocks, as before) -- nobody answers."""
    w = world(late=0.06).start().idle()
    time.sleep(0.1)
    w.send()
    assert _until(w.host.acked, 1.0), "the record is not answered: a partner went back to sleep beside it"
    assert w.fab.t_land - w.fab.t_ring > 0.05 and time.monotonic() - w.fab.t_land < 0.3
    assert w.host.__dict__.get("_again") is None or w.host._again is None
    for rt in w.rts.values():
        assert rt.control.n_applied == 1 and rt.control.tier_map.tier_of.tolist() == w.map.tier_of.tolist()
    time.sleep(0.05)
    n = w.naps()
    assert n > 0
    time.sleep(0.3)
    assert w.naps() == n, "the partners still look although nothing is under way"


def test_the_host_goes_to_rest_right_behind_a_record_that_has_not_landed(world):
    """The other edge: the record goes out while the host still counts as at work (no ring is sent), then the host says IDLE -- the partners look, find nothing and would block. The IDLE carries the
    newest record's number. MUTANT: IDLE without the number / the number kept only when the ring goes out."""
    w = world(late=0.06)
    w.ringer.ring(W.CODE_BUSY)
    w.start()
    w.send()
    w.idle()
    assert w.fab.t_land is None, "the test wants the IDLE there first"
    assert _until(w.host.acked, 1.0)


def test_partners_with_nothing_open_sleep(world):
    """At rest nobody looks for a record that is applied -- also after 20 records whose rings never went out (their numbers went round the four bits). MUTANT: the comparison without the fresh number at
    IDLE, or any difference counts as open: the 3080s keep polling (their idle load, 11.11.)."""
    w = world().start()
    for _ in range(20):
        w.send()
        assert _until(w.host.acked, 1.0)          # (at work the loop polls its window as it always did)
    assert w.ringer.counters.get("ctrl_skipped", 0) == 20
    w.idle()
    time.sleep(0.1)
    n = w.naps()
    time.sleep(0.3)
    assert w.naps() == n == 0
    w.send()                                      # and the next record at rest is answered at once
    assert _until(w.host.acked, 1.0)


def test_a_record_for_a_later_round_that_becomes_due_at_rest(world):
    """The host's RUN ended before the round a record was stamped for: the record lies in the windows, held; ``restamp_now`` makes it due. MUTANT: none of its own (the partners look at a held record
    themselves now, the ring of the new stamp is only faster)."""
    w = world().start().idle()
    w.send(stamp=9)
    time.sleep(0.1)
    assert not w.host.acked() and all(rt.control.n_applied == 0 for rt in w.rts.values())
    w.ringer.ring(W.CODE_BUSY)
    assert _until(lambda: not any(pw.idle_signalled() for pw in w.wakes.values()))
    assert w.host.restamp_now()                   # (at work: the ring is not sent)
    w.idle()
    assert _until(w.host.acked, 1.0)


def test_a_record_that_never_lands_is_named_and_costs_little(world, caplog):
    """The partner says after a second that it was rung for a record it does not have, and looks less often from then on. MUTANT: a nap of 0.2 ms for ever (5000 looks a second)."""
    w = world(late=60.0).start().idle()
    with caplog.at_level(logging.WARNING):
        w.send()
        time.sleep(1.3)
        n = w.naps()
        time.sleep(0.5)
    assert 0 < w.naps() - n <= 2 * 0.5 / 0.005 + 4
    said = [r.getMessage() for r in caplog.records if "it is not here" in r.getMessage()]
    assert len(said) == 2 and all("does not block" in s for s in said)


# ----------------------------------------------------------------------------------------------------------------------------------------- the bytes
class _Sock:
    def __init__(self, full=False):
        self.sent, self.full = [], full

    def send(self, data, _flags=0):
        if self.full:
            raise BlockingIOError
        self.sent.append(bytes(data))
        return len(data)

    def close(self):
        pass


def test_what_goes_over_the_wire(monkeypatch):
    """Before the first record a control ring is the plain byte; from then on it is the record's number, every IDLE carries it in front of its state, a new connection too, and a state byte owed to a card
    goes first. MUTANT: IDLE in front of the number (a loop sees the rest with the old number), a number forgotten at work."""
    r = W.PeerRinger("k", [1])
    s = r._socks[1] = _Sock()
    r.ring(W.CODE_IDLE)
    r.ring(W.CODE_CTRL)
    assert s.sent == [bytes([W.CODE_IDLE]), bytes([W.CODE_CTRL])]
    s.sent.clear()
    r.ring(W.CODE_CTRL, 2768)
    r.ring(W.CODE_IDLE)
    assert s.sent == [bytes([W.CODE_REC | 2768 % 16]), bytes([W.CODE_REC | 2768 % 16, W.CODE_IDLE])]
    s.sent.clear()
    r.ring(W.CODE_BUSY)
    assert r.ring(W.CODE_CTRL, 2769) == 0 and s.sent == [bytes([W.CODE_BUSY])]     # at work: not sent, but kept
    r.ring(W.CODE_IDLE)
    assert s.sent[-1] == bytes([W.CODE_REC | 2769 % 16, W.CODE_IDLE])
    s.full = True
    r.ring(W.CODE_IDLE)
    s.full = False
    r.ring(W.CODE_CTRL, 2770)
    assert s.sent[-1] == bytes([W.CODE_IDLE, W.CODE_REC | 2770 % 16])
    new = _Sock()
    new.setblocking = lambda _b: None
    new.connect = lambda _a: None
    monkeypatch.setattr(W.socket, "socket", lambda *a: new)
    assert r._connect(1) is new and new.sent == [bytes([W.CODE_CAP | W.registered_caps(), W.CODE_REC | 2770 % 16, W.CODE_IDLE])]


@pytest.mark.parametrize("rec, applied, is_open", [(None, 0, False), (5, 5, False), (6, 5, True), (0, 15, True), (0, 2767, True), (15, 2767, False), (5, 6, False)])
def test_which_number_is_open(rec, applied, is_open):
    pw = W.PeerWake("k", 1)
    pw.rec = rec
    assert pw.record_open(applied) is is_open


# ----------------------------------------------------------------------------------------------------------------------------------------- the host rings again
def _host(rings, answered):
    fab = Fabric()
    h = C.HostControl.__new__(C.HostControl)
    ex = fab.ex(HOST)
    ex._read_u32 = lambda off: h.n_sent if answered[0] else h.n_sent - 1
    ex._try_read_u32 = lambda off, _b: ex._read_u32(off)
    h.ex, h.layout, h.counter_base, h.last_kind, h.last_job = ex, fab.lay, 0, C.KIND_COMMIT, 7
    h.n_sent, h.t_sent = 2768, time.monotonic()
    return h


def test_whoever_waits_for_an_answer_rings_again_and_goes_on_only_with_it(monkeypatch, caplog):
    """The net under it all: a missing answer is asked for again after 0.1 s, then after twice as long each time. It is never taken for given. A host at work reaches nobody (0): then it counts nothing.
    MUTANT: no second ring; or one per question (100 a second); or ``acked`` says yes behind the ring."""
    rings, reach, answered, t = [], [2], [False], [1000.0]
    monkeypatch.setattr(C, "_ring_ctrl", lambda rec=None: rings.append((round(t[0], 3), rec)) or reach[0])
    monkeypatch.setattr(C, "time", types.SimpleNamespace(monotonic=lambda: t[0], perf_counter=time.perf_counter))
    h = _host(rings, answered)
    h.t_sent = 1000.0
    with caplog.at_level(logging.WARNING):
        for i in range(400):                           # four seconds, a question every 10 ms, by both ways
            t[0] = 1000.0 + i * 0.01
            assert not (h.acked() if i % 2 else h.acked_nowait())
    at = [a - 1000.0 for a, _r in rings]
    assert {r for _a, r in rings} == {2768} and len(at) == 6 and at[0] == pytest.approx(0.1, abs=0.011) and at[1] - at[0] == pytest.approx(0.1, abs=0.021) and at[-1] - at[-2] == pytest.approx(1.6, abs=0.03), at
    assert h.unanswered_s() == pytest.approx(t[0] - 1000.0 - at[0], abs=0.02)
    assert any("record 2768 (COMMIT, job 7) is not answered by every card" in r.getMessage() for r in caplog.records)
    answered[0] = True
    assert h.acked_nowait() and h.unanswered_s() == 0.0
    answered[0], reach[0], h.n_sent, h.t_sent = False, 0, 2769, t[0]
    n = C.ACKED_STATS["rung_again"]
    for i in range(100):
        t[0] += 0.01
        assert not h.acked()
    assert C.ACKED_STATS["rung_again"] == n and h.unanswered_s() == 0.0


# ----------------------------------------------------------------------------------------------------------------------------------------- a ring is no answer: too early, twice, for another record
def test_nothing_is_built_on_a_ring_only_on_every_cards_own_answer(monkeypatch):
    """The K/V's growth (``cascade_ready``), the next table record (``preflight`` / ``send``) and the swap's gate go by the number each card wrote into the host's window, never by the bell. The bell is
    rung before the answers are there and again and again while somebody waits; one card answers twice, the other not at all; after the next record went out both answers to the one before come once more:
    each time nothing goes on. MUTANT: the wait ends at the bell; one card's answer is enough; an answer to the record before counts."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.1")
    monkeypatch.setattr(C, "_ring_ctrl", lambda rec=None: 0)
    page = mmap.mmap(-1, 4096)
    bell = AB.Bell.init_at(page, 0)
    monkeypatch.setattr(AB, "host_bell", lambda: bell)
    fab = Fabric()
    h = C.HostControl.__new__(C.HostControl)
    h.ex, h.layout, h.counter_base, h.last_job = fab.ex(HOST), fab.lay, 0, 7
    h.expected_fp = h.gate = h.shadow = h.after_send = h.round_fn = None
    drv, rt = types.SimpleNamespace(state="idle", IDLE="idle"), types.SimpleNamespace(next_layer=0)
    cells = np.array([[0, 2, P2, 0, -1]], np.int32)

    def answer(seat, number):
        fab.flag(HOST, fab.lay.ack_flag(seat), number)
        bell.post()

    def goes(kind):
        """Would anybody go on now? The bell rings all the while."""
        h.last_kind, done = kind, threading.Event()

        def ringing():
            while not done.wait(0.005):
                bell.post()

        th = threading.Thread(target=ringing, daemon=True)
        th.start()
        try:
            says = {ke.cascade_ready(drv, h, rt) is None, ke.await_prepare_ack(h, 0.05, bell=bell), h.preflight(1) is None, h.acked()}
        finally:
            done.set()
            th.join(3)
        assert len(says) == 1, says
        if not says.copy().pop():
            with pytest.raises(C.FormhpPublishBusy, match="not acked"):
                h.send(cells, b"\0" * 16, job=8)
        return says.pop()

    h.n_sent, h.t_sent = 2768, time.monotonic()
    for kind in (C.KIND_PREPARE, C.KIND_COMMIT):
        answer(0, 2767), answer(1, 2767)              # what stands there: the answers to the record before
        assert not goes(kind)
        answer(0, 2768), answer(0, 2768)              # one card, twice
        assert not goes(kind)
        answer(1, 2767)                               # the other one repeats its old answer
        assert not goes(kind)
        answer(1, 2768)
        assert goes(kind)
        h.n_sent += 1
        answer(0, 2768), answer(1, 2768)              # both once more, behind the next record
        assert not goes(kind)
        h.n_sent -= 1
    del bell


def test_a_card_that_is_rung_many_times_applies_and_answers_a_record_once(world):
    """``_ring_again``, the IDLE edge and the publish ring may all reach a card for the same record, before it has landed and after it is applied. It is applied once and answered once; a ring for a record
    that was never sent is not answered at all. MUTANT: a card that is rung applies what lies in its window without a look at the number (the same cells again, an answer for a record that is not there)."""
    w = world(late=0.06)
    answers, put = [], w.fab.flag

    def flag(dst, off, value):
        if dst == HOST:
            answers.append(((off - w.fab.lay.ack_flag(0)) // max(1, w.fab.lay.ack_flag(1) - w.fab.lay.ack_flag(0)), int(value)))
        put(dst, off, value)

    for rt in w.rts.values():
        rt.control.ex._write_flag = flag
    w.start().idle()
    w.send()
    for _ in range(40):
        w.ringer.ring(W.CODE_CTRL, 1)
        time.sleep(0.004)
    assert _until(w.host.acked, 1.0)
    for _ in range(20):
        w.ringer.ring(W.CODE_CTRL, 1)
    w.ringer.ring(W.CODE_CTRL, 2)                     # a number nobody has sent
    time.sleep(0.15)
    assert sorted(answers) == [(0, 1), (1, 1)] and w.host.acked()
    for rt in w.rts.values():
        assert rt.control.n_applied == 1 and rt.control.tier_map.tier_of.tolist() == w.map.tier_of.tolist()
    w.send()                                          # and the real one is taken like any other
    assert not w.host.acked() and _until(w.host.acked, 1.0)
    assert sorted(answers) == [(0, 1), (0, 2), (1, 1), (1, 2)] and all(rt.control.tier_map.tier_of.tolist() == w.map.tier_of.tolist() for rt in w.rts.values())


# ----------------------------------------------------------------------------------------------------------------------------------------- the armed round, the V100, the waiting request
def test_an_armed_round_that_was_told_not_to_watch_the_inbox_is_looked_after(monkeypatch):
    """Armed blind beside a held record, nothing on the card sees that the record became due, and at work no ring is sent: such a round waits with the tick that looks itself, never in the event mode
    without a period. MUTANT: the event mode (the record waits for the host's IDLE, a second or more)."""
    g = object.__new__(PG.FormhpPeerGraphRuntime)
    g.peer, g.idle_ctrl_event = types.SimpleNamespace(lanes=None), (32, 1)
    monkeypatch.setattr(W, "peer_wake", lambda: types.SimpleNamespace(armed=True, stop_pending=False))
    g._armed_blind = False
    assert g._event_mode_why(True, object()) is None
    g._armed_blind = True
    assert "blind" in g._event_mode_why(True, object()) and g._event_mode_why(False, None) is None


def test_a_v100_looks_again_too(monkeypatch):
    """The V100's round thread blocks in the same wake. A record under way: it naps and runs its whole edge again (that applies the record). A swap job of its own under way is no such record: it blocks as
    before. MUTANT: it blocks beside a record that has not landed."""
    p = object.__new__(VP.V100Peer) if hasattr(VP, "V100Peer") else None
    assert p is not None
    waited = []
    pw = W.PeerWake("k", 3)
    pw.idle_signalled, pw.mark, pw.wait_change = lambda: True, lambda: 1, waited.append
    monkeypatch.setattr(W, "peer_wake", lambda: pw)
    p._wake_on, p.stats, p.cb, p._inflight, p.rank = True, {}, 0, None, 3
    p.__dict__["_n_applied_own"] = 41
    p._wake_refusal = lambda: None
    pw.rec = 42 % 16
    assert p._idle_block() is True and waited == [] and p._rec_watch.naps == 1
    p._inflight = object()
    assert p._idle_block() is True and waited == [1]
    p._inflight, p.__dict__["_n_applied_own"] = None, 42
    assert p._idle_block() is True and waited == [1, 1] and p._rec_watch.naps == 1


class _Env:
    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v


def _sched(running=()):
    sent = []
    req = types.SimpleNamespace(rid="long", origin_input_ids=[1] * 6000, output_ids=[], sampling_params=types.SimpleNamespace(max_new_tokens=48),
                                time_stats=types.SimpleNamespace(wait_queue_entry_time=1.0))
    s = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=list(running)), server_args=types.SimpleNamespace(max_running_requests=8), chunked_req=None, waiting_queue=[req],
                              enable_hicache_storage=False, ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=lambda out, r: sent.append(out))))
    return s, sent


@pytest.mark.parametrize("owed, limit, running, ends", [(31.0, 30.0, (), True), (29.0, 30.0, (), False), (31.0, 0.0, (), False), (31.0, 30.0, ("a",), False), (0.0, 30.0, (), False)])
def test_a_request_behind_a_card_that_never_answers_ends_by_name(monkeypatch, caplog, owed, limit, running, ends):
    """No event is coming when nothing runs and a card, rung for again for 30 s, does not answer: the request ends with a reason, the K/V has not grown. Everything else waits on as before (a running
    request brings rounds; a card that answers owes nothing; 0 = never). MUTANT: the request waits for ever / it ends although something runs."""
    from flliper.srt.environ import envs

    monkeypatch.setattr(type(envs), "FLLIPER_FORMHP_NO_ANSWER_S", _Env(limit), raising=False)
    s, sent = _sched(running)
    grown = []
    ex = types.SimpleNamespace(tokens=4000, clock=time.monotonic, unanswered_s=lambda: owed, last_refusal="the last table record is not acked by both peers yet", grow=grown.append)
    ms = types.SimpleNamespace(stage_tokens=[4000, 16000], stage=0, air_tokens=0)
    with caplog.at_level(logging.INFO):
        got = ke.admit_watch(s, ex, ms, used=0, now=60.0)
    assert got == (["long"] if ends else []) and grown == []
    assert (s.waiting_queue == []) is ends and len(sent) == int(ends)
    if ends:
        assert sent[0].finished_reason["status_code"] == 503 and "has not confirmed" in sent[0].finished_reason["message"]
        assert any("NO-ANSWER rid=long" in r.getMessage() for r in caplog.records)
