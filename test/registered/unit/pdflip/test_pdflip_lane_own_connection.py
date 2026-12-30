"""A tag of a lane has one connection from its beginning to its end (pdflip/bar1_lanes.py). A change of the 27B ended with the server: the parcel of twelve conversations is some 1 600 pieces, the stage that takes it was
still looking at its places, and its depositor gave up after a tenth of a second, because that was the timeout the last wait had left on the socket. It made a new connection and put the next piece of the weights on it. The
stage came to its turn, read the plan of the weights as that of the parcel, and hung up."""
from __future__ import annotations

import ctypes
import dataclasses
import os
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from flliper.srt.pdflip import bar1_lanes as b1
from flliper.srt.pdflip import direct_handover as DH
from flliper.srt.pdflip import direct_legs as DL
from flliper.srt.pdflip.weight_exchange import FLAT, XchgDesc
from flliper.srt.pdflip.weight_exchange_region import CROSS_PAIRS

SLOT, RING = 4096, 4
#: from the card of rank 1 to that of rank 0, and one that nobody disturbs
LANE = f"p{[tuple(p) for p in CROSS_PAIRS].index((1, 0))}"
KV, W = f"7-{DH.TAG}", "7-weights_1"


def plan_of(pieces: int) -> dict:
    return {"batches": [[["state.3.1.17", DH.TAG, 8192, 8192 * k] for k in range(pieces)]], "sum": True}


def ends(left_s=None):
    """(the depositor's end, the collector's); on the first is the timeout a wait for a credit has left there."""
    a, b = socket.socketpair()
    dep, col = b1.SocketCredits(a), b1.SocketCredits(b)
    if left_s is not None:
        dep.on_tick = lambda: False
        assert dep.recv("free", 0, left_s) is None
        dep.on_tick = None
    return dep, col


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# a frame
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_frames_behind_a_large_plan_go_out_before_anybody_reads():
    """The plan is in the buffer, and there is room for much more than nine bytes."""
    dep, col = ends(left_s=0.05)
    plan, t0 = plan_of(1612), time.monotonic()
    dep.send("plan", 0, plan)
    for g in range(4):
        dep.send("full", g)
    assert time.monotonic() - t0 < 5.0
    assert col.recv("plan", 0, 5.0) == plan and [col.recv("full", g, 5.0) for g in range(4)] == [{}] * 4


def test_a_plan_larger_than_the_buffer_waits_for_its_reader():
    dep, col = ends(left_s=0.05)
    plan, got = plan_of(12_000), []

    def late():
        time.sleep(0.6)
        got.extend((col.recv("plan", 0, 20.0), col.recv("full", 0, 20.0)))
    reader = threading.Thread(target=late, daemon=True)
    reader.start()
    dep.send("plan", 0, plan)
    dep.send("full", 0)
    reader.join(30)
    assert got == [plan, {}]


@pytest.mark.parametrize("who", ["reads nothing", "is gone"])
def test_a_reader_that_never_comes_is_given_up_by_name_and_not_before_its_time(who):
    a, _b = socket.socketpair()
    dep, t0 = b1.SocketCredits(a, liveness=lambda: who != "is gone", budget_s=0.7), time.monotonic()
    with pytest.raises(TimeoutError, match="bytes of 'plan' 0 found no room on the connection within 1 s"):
        dep.send("plan", 0, plan_of(12_000))
    took = time.monotonic() - t0
    assert took >= 0.7 if who == "reads nothing" else took < 0.6, took


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# a lane
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class HostOps:
    """The copies of a lane on host memory."""

    name = "host"

    def create_stream(self, _device):
        return 0

    def destroy_stream(self, _stream):
        pass

    def synchronize(self, _stream):
        pass

    def set_device(self, _device):
        pass

    def memcpy_async(self, dst, src, n, _stream):
        ctypes.memmove(dst, src, n)

    def memcpy2d_async(self, dst, dpitch, src, spitch, width, height, _stream):
        for r in range(height):
            ctypes.memmove(dst + r * dpitch, src + r * spitch, width)


def at(buf) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(buf))


class Lane:
    """Both ends of one lane over one window. Who connects anew gives the other end its new connection before the call returns, as the thread that serves a window does."""

    def __init__(self, tmp_path, monkeypatch):
        monkeypatch.setattr(b1, "_RB_SCRATCH", {})
        monkeypatch.setattr(DL.torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(DL.torch.cuda, "set_device", lambda _d: None)
        self.said, self.window, self.made = [], bytearray(SLOT * RING), 0
        self.dep, self.col = (b1.Bar1Lanes("n", g, r, 0, CROSS_PAIRS, log=self.said.append, root=str(tmp_path)) for g, r in (("D", 1), ("P", 0)))
        self.dep.deposit_cycle = lambda own=None: None
        self.col.recv[LANE] = NS(dptr=at(self.window), slot_bytes=SLOT, ring=RING, conn=None)
        self.dep._connect_credits = self.connect
        self.dep.peers[LANE] = NS(dev_ptr=at(self.window), slot_bytes=SLOT, ring=RING, sock=self.connect(LANE))
        self.threads, self.why, self.told = [], {}, []

    def connect(self, _lane):
        a, b = socket.socketpair()
        w = self.col.recv[LANE]
        old, w.conn = w.conn, b
        self.made += 1
        if old is not None:
            old.shutdown(socket.SHUT_RDWR)
        return a

    def run(self, role: str, seq: str, descs, budget_s=20.0, **more) -> str:
        """One tag at one end, from the depositor's word that it comes over this lane."""
        lanes = self.dep if role == "src" else self.col
        assert lanes.lane_mode(LANE, role, seq=seq, timeout_s=budget_s) == b1.MODE_BAR1
        return b1.run_bar1_units(descs, HostOps(), lanes=lanes, lane_key=LANE, role=role, seq=seq, phase="deposit" if role == "src" else "collect", budget_s=budget_s, log=self.said.append, **more)

    def beside(self, name: str, *a, **k) -> threading.Thread:
        def one():
            try:
                self.why[name] = self.run(*a, **k)
            except Exception as exc:  # noqa: BLE001 -- the test shows it
                self.why[name] = f"{type(exc).__name__}: {exc}"
        t = threading.Thread(target=one, name=name, daemon=True)
        t.start()
        self.threads.append(t)
        return t

    def over(self):
        for t in self.threads:
            t.join(40)
            assert not t.is_alive(), t.name
        self.threads.clear()


class Tag:
    """The bytes of one tag at both ends, in ``pieces`` pieces."""

    def __init__(self, seq: str, pieces: int, nbytes: int, name="model.layers.4.w"):
        self.seq, self.n = seq, nbytes
        self.src, self.dst = bytearray(os.urandom(pieces * nbytes)), bytearray(pieces * nbytes)
        self.names = [f"{name}.{k}" for k in range(pieces)]

    def descs(self, role: str):
        buf = at(self.src if role == "src" else self.dst)
        return [XchgDesc(tag=self.seq.split("-", 1)[1], src_rank=1, dst_rank=0, param_name=name, kind=FLAT, nbytes=self.n, rows=1, run_bytes=self.n, spitch=0, dpitch=0, **{f"{role}_ptr": buf + k * self.n})
                for k, name in enumerate(self.names)]

    def came(self) -> bool:
        return bytes(self.src) == bytes(self.dst)


@pytest.fixture
def lane(tmp_path, monkeypatch):
    """Behind a piece of the weights, as on the way back: its end leaves the slice of a wait on the depositor's socket."""
    lane, first = Lane(tmp_path, monkeypatch), Tag("7-weights_0", 3, 9000)
    lane.beside("w0", "dst", first.seq, first.descs("dst"))
    assert lane.run("src", first.seq, first.descs("src")) == ""
    lane.over()
    assert lane.why == {"w0": ""} and first.came() and 0 < lane.dep.peers[LANE].sock.gettimeout() <= 0.5
    for place in (0.5, 1):
        lane.col.register_turns((7, place), [LANE])
    return lane


def _goes_on(lane):
    """The next change, both kinds of tags on whatever connection the lane has now."""
    for seq, pieces, more in ((f"9-{DH.TAG}", 40, {"on_fail": lane.told.append}), ("9-weights_1", 3, {})):
        tag = Tag(seq, pieces, 1000)
        lane.beside(seq, "dst", seq, tag.descs("dst"), **more)
        assert lane.run("src", seq, tag.descs("src"), **more) == ""
        lane.over()
        assert lane.why[seq] == "" and tag.came(), lane.why


def test_a_large_parcel_waits_for_a_collector_that_is_late(lane):
    """The change that ended the server, in small: nothing goes wrong in it."""
    parcel, weights = Tag(KV, 1612, 8, "state.3.1"), Tag(W, 3, 9000)
    lane.beside("w take", "dst", W, weights.descs("dst"), order_key=(7, 1))
    lane.beside("kv give", "src", KV, parcel.descs("src"), on_fail=lane.told.append)
    time.sleep(0.7)
    assert lane.run("dst", KV, parcel.descs("dst"), order_key=(7, 0.5), on_fail=lane.told.append) == ""
    lane.threads[1].join(20)
    assert lane.run("src", W, weights.descs("src")) == ""
    lane.over()
    assert lane.told == [] and parcel.came() and weights.came() and lane.why == {"w0": "", "w take": "", "kv give": ""} and lane.made == 1, (lane.told, lane.why)


def _given_up(lane, monkeypatch, frame):
    """The parcel ends at the depositor in ``frame``, before its collector has come, and the next piece of the weights is on the lane. -> both"""
    parcel, weights, real = Tag(KV, 40, 1000, "kv"), Tag(W, 3, 9000), b1.SocketCredits.send

    def send(self, kind, g=0, payload=None):
        if threading.current_thread().name == "kv give" and (kind, g) == frame:
            raise OSError("the send has failed")
        return real(self, kind, g, payload)
    monkeypatch.setattr(b1.SocketCredits, "send", send)
    lane.beside("w take", "dst", W, weights.descs("dst"), order_key=(7, 1))
    lane.beside("kv give", "src", KV, parcel.descs("src"), on_fail=lane.told.append).join(20)
    assert len(lane.told) == 1 and "OSError: the send has failed" in lane.told.pop() and lane.why["kv give"] == "" and lane.made == 2
    lane.beside("w give", "src", W, weights.descs("src"))
    end = time.monotonic() + 20
    while not b1.select.select([lane.col.recv[LANE].conn], [], [], 0.05)[0]:                      # until its plan is there
        assert time.monotonic() < end
    return parcel, weights


@pytest.mark.parametrize("frame", [("plan", 0), ("full", 0), ("full", 2)], ids=lambda f: f"{f[0]} {f[1]}")
def test_what_a_depositor_has_given_up_costs_the_weights_behind_it_nothing(lane, monkeypatch, frame):
    """Whatever has made it give up. Its collector says why, takes nothing, and leaves the connection, which is the weights'."""
    parcel, weights = _given_up(lane, monkeypatch, frame)
    t0 = time.monotonic()
    assert lane.run("dst", KV, parcel.descs("dst"), order_key=(7, 0.5), on_fail=lane.told.append) == ""
    assert time.monotonic() - t0 < 5.0, "it waits for nothing that will not come"
    lane.over()
    assert lane.why["w take"] == lane.why["w give"] == "" and weights.came(), (lane.why, lane.told)
    assert len(lane.told) == 1 and "its depositor has given it up" in lane.told[0] and "the send has failed" in lane.told[0] and not any(parcel.dst), lane.told
    assert lane.made == 2 and not [f for f in os.listdir(lane.col.flags(LANE, "dst")) if f.startswith("gone")]
    lane.told.clear()
    _goes_on(lane)
    assert lane.told == []


def test_a_plan_of_another_tag_is_left_to_that_tag(lane, monkeypatch):
    """The word that the parcel was given up could not be written (the shared memory is full). Its collector finds out by the plan."""
    real = b1.post_flag

    def post(d, kind, *a, **k):
        if kind == "gone":
            raise OSError(28, "No space left on device")
        return real(d, kind, *a, **k)
    monkeypatch.setattr(b1, "post_flag", post)
    parcel, weights = _given_up(lane, monkeypatch, ("full", 0))
    assert any("no word that it was given up" in x for x in lane.said)
    assert lane.run("dst", KV, parcel.descs("dst"), order_key=(7, 0.5), on_fail=lane.told.append) == ""
    lane.over()
    assert lane.why["w take"] == lane.why["w give"] == "" and weights.came(), (lane.why, lane.told)
    assert len(lane.told) == 1 and f"the plan that came is that of {W}" in lane.told[0] and not any(parcel.dst), lane.told
    assert not lane.col.early
    lane.told.clear()
    _goes_on(lane)
    assert lane.told == []


@pytest.mark.parametrize("first", ["the depositor", "the collector"])
def test_who_cannot_take_a_parcel_closes_no_connection_but_the_parcels(lane, monkeypatch, first):
    """The rank that takes it has no place for it (direct_legs): who still sends it hears that at once; where it was given up before, the lane is the weights' already."""
    said = []
    wu = NS(_pdflip_bar1=lane.col, _pdflip_xchg_device_ops=lambda: HostOps(), _pdflip_rank=lambda: 0, _pdflip_cocard_peer_alive=lambda: True)
    carry = DL._carry(wu, 7, "dst", sheet=NS(turn=lambda _s: 0.5))

    def nowhere():
        raise ValueError("no place")
    if first == "the depositor":
        _parcel, weights = _given_up(lane, monkeypatch, ("full", 0))
        carry(1, 0, nowhere, said.append)
    else:
        weights, parcel, t0 = Tag(W, 3, 9000), Tag(KV, 40, 1000, "kv"), time.monotonic()
        lane.beside("w take", "dst", W, weights.descs("dst"), order_key=(7, 1))
        give = lane.beside("kv give", "src", KV, parcel.descs("src"), on_fail=lane.told.append)
        carry(1, 0, nowhere, said.append)
        give.join(20)
        assert time.monotonic() - t0 < 10.0 and len(lane.told) == 1, "it hears it, and does not wait for its patience to end"
        lane.told.clear()
        lane.beside("w give", "src", W, weights.descs("src"))
    lane.over()
    assert said == ["stage 1 -> rank 0: ValueError: no place"]
    assert lane.why["w take"] == lane.why["w give"] == "" and weights.came() and lane.made == 2, lane.why
    _goes_on(lane)
    assert lane.told == []


@pytest.mark.parametrize("what", ["names", "sizes", "places"])
def test_two_plans_of_as_many_batches_are_not_the_same_plan(lane, what):
    """Every piece is compared by its name, its tag, its bytes and its place in the slot: bytes of the weights are never taken for rows because there are as many batches of them."""
    mine, other = Tag(W, 40, 1000), Tag(W, 40, 1000, "kv" if what == "names" else "model.layers.4.w")
    theirs = other.descs("src")
    if what == "sizes":
        theirs[5] = dataclasses.replace(theirs[5], nbytes=999, run_bytes=999)
    elif what == "places":
        theirs[5], theirs[6] = theirs[6], theirs[5]
    lane.beside("give", "src", W, theirs, budget_s=1.0)
    why = lane.run("dst", W, mine.descs("dst"), budget_s=5.0)
    assert "the deposit plan (10 batches) differs from this side's cut (10) -- the two plans disagree" in why and not any(mine.dst), why
    lane.over()


def test_a_tag_nobody_can_do_without_ends_by_name_where_another_ones_plan_comes(lane):
    mine, other = Tag("7-weights_1", 3, 9000), Tag("7-weights_2", 3, 9000)
    lane.beside("give", "src", other.seq, other.descs("src"), budget_s=1.0)
    lane.dep.lane_mode(LANE, "src", seq=mine.seq)
    why = lane.run("dst", mine.seq, mine.descs("dst"), budget_s=5.0)
    assert "seq=7-weights_1: the plan that came is that of 7-weights_2" in why and not any(mine.dst), why
    lane.over()


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the places
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_driver_is_asked_once_for_a_page_however_many_places_lie_on_it(tmp_path, monkeypatch):
    import test_pdflip_direct_handover as H

    rig = H.Rig(tmp_path, monkeypatch, H.THREE)
    wire, _ = rig.agree()
    d, mem = rig.d[1], rig.d_mem[1]
    t = DH.Taker(1, DH.sheet_from(wire), d.store, rig.ops)
    t.pages = d.pages
    t.find(d.rows_of, d.states_of, rig.owned(1))
    d.pages.plan(t.first + int(t.owned.numel()), t.sheet.n)
    mem.resume()
    asked = []

    def probe(x):
        asked.append(x)
        return rig.ops.ptr_attrs(x)
    n = t.places(probe)
    bases = sorted(mem.alloc)
    page = lambda x: next((b, (x - b) // H.PAGE) for b in reversed(bases) if b <= x)  # noqa: E731
    want = {page(x) for ds in t.pieces.values() for piece in ds for a, b in DH.stretches(piece) for x in (*range(a, b, H.PAGE), b - 1)}
    assert n == len(asked) == len({page(x) for x in asked}) and {page(x) for x in asked} == want, (n, len(asked), len(want))


def test_what_the_thread_behind_a_window_does_with_the_old_connection():
    """It ends it and does not close it: a collector may still read from it, and its number would go to the next file of the process."""
    import inspect

    served = inspect.getsource(b1.Bar1Lanes.open_window)
    assert "old.shutdown(socket.SHUT_RDWR)" in served and "old.close()" not in served
