# SPDX-License-Identifier: Apache-2.0
"""The pieces of the weights that stay on their card go through one staging a leg, and the other process opens it once (pdflip/weight_exchange_bounce.py). Opening and closing it for every piece
took 107-208 ms of a change on the 27B's largest card, the copies themselves 17-34, and one opening alone 146."""
from __future__ import annotations

import ctypes
import os
import re
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.managers.pdflip_memory_saver import VramCredit
from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager as M
from flliper.srt.pdflip import wake_room
from flliper.srt.pdflip import weight_exchange as wx
from flliper.srt.pdflip import weight_exchange_bounce as bx
from flliper.srt.pdflip import weight_exchange_region as xr
from flliper.srt.pdflip import weight_exchange_transport as tp
from flliper.srt.pdflip import xchg_bounce as xb

CARD, KIB = 1, 1024
#: tag -> the bytes of its units; the largest piece is not the first, one tag has nothing on this card, and the last ones are small
LEG = {"w0": [40 * KIB, 96], "w1": [300 * KIB, 4096, 7], "w2": [], "w3": [300 * KIB, 4096, 7], "w4": [64], "w5": [11 * KIB]}
LARGEST = 304 * KIB + 7


class Card:
    """The memory both processes are on, at its real addresses; what they do to it, in order."""

    def __init__(self, full_from: int = 1 << 60):
        self.mem, self.open, self.did, self.full_from, self.lock = {}, set(), [], full_from, threading.Lock()

    def ops(self, who: str, breaks: str = ""):
        def malloc(_dev, n):
            if n >= self.full_from:
                raise RuntimeError("cudaMalloc returned cudaError 2")
            buf = ctypes.create_string_buffer(n)
            at = ctypes.addressof(buf)
            self.mem[at] = buf
            self.did.append(("alloc", n))
            return at

        def free(at):
            assert at not in self.open, "the staging is freed while the other process has it open"
            del self.mem[at]
            self.did.append(("free",))

        def opened(handle):
            at = int.from_bytes(handle[:8], "little")
            assert at in self.mem and at not in self.open
            self.open.add(at)
            self.did.append(("open",))
            return at

        def closed(at):
            self.open.remove(at)
            self.did.append(("close",))

        def copy(dst, src, n, _stream):
            if breaks and len([d for d in self.did if d == ("copy", who)]) == int(breaks):
                raise RuntimeError("cudaMemcpyAsync returned cudaError 1")
            self.did.append(("copy", who))
            ctypes.memmove(dst, src, n)

        def copy2d(dst, dpitch, src, spitch, run, rows, stream):
            for r in range(rows):
                ctypes.memmove(dst + r * dpitch, src + r * spitch, run)
        return NS(raw_malloc=malloc, raw_free=free, ipc_get_handle=lambda at: int(at).to_bytes(8, "little") + b"\0" * 56, ipc_open_handle=opened, ipc_close_handle=closed,
                  memcpy_async=copy, memcpy2d_async=copy2d, synchronize=lambda _s=0: None, ptr_attrs=lambda _p: (0, 2, 0))

    def count(self, what: str) -> int:
        return sum(d[0] == what for d in self.did)


class Rig:
    """Both sides of a leg through the updater's own lanes: the sleeping group's rank and the waking one's, a thread each."""

    def __init__(self, tmp_path, monkeypatch, card: Card, breaks: str = ""):
        self.card, self.root, self.nonce = card, str(tmp_path), f"okept{os.getpid()}{time.monotonic_ns() % 10 ** 9}"
        xr.unlink_semaphores(self.nonce)
        xr.create_semaphores(self.nonce)
        self.src, self.dst, self.descs, self.want = [], [], [], []
        for tag, units in LEG.items():
            for i, n in enumerate(units):
                data = bytes((hash((tag, i)) + k * 7) % 251 for k in range(n))
                a, b = ctypes.create_string_buffer(data, n), ctypes.create_string_buffer(n)
                self.src.append(a), self.dst.append(b), self.want.append(data)
                self.descs.append(wx.XchgDesc(tag=tag, src_rank=CARD, dst_rank=CARD, param_name=f"{tag}.{i}", kind=wx.FLAT, nbytes=n, rows=1, run_bytes=n, spitch=0, dpitch=0,
                                              src_ptr=ctypes.addressof(a), dst_ptr=ctypes.addressof(b)))
        self.descs.append(wx.XchgDesc(tag="w2", src_rank=0, dst_rank=CARD, param_name="another card's", kind=wx.FLAT, nbytes=1 << 30, rows=1, run_bytes=1 << 30, spitch=0, dpitch=0))
        self.book = VramCredit("card", credit_dir=str(tmp_path / "book"))
        self.terms = xb.BounceTerms(bytes_per_direction=64, n_layers=1, widest_layer_bytes=64, depth=1, pairs=6, slot_bytes=4096, mean_layer_bytes=64, buffer_bytes=4096, staging_bytes=4096, n_lanes=1,
                                    max_tag_bytes=0, lanes_concurrent=0)
        self.ops = {"D": card.ops("D"), "P": card.ops("P", breaks)}
        self.free, self.staged, self.behind = 1 << 40, [], {}
        self.sems = {g: tp.SemSet(self.nonce) for g in "DP"}
        order = list(LEG)

        def lane(_self, *, hook, group, rank, pair, card, tag, log=None):
            return [d for d in self.descs if str(d.tag) == str(tag) and int(d.src_rank) == int(d.dst_rank) == card]
        monkeypatch.setattr(M, "_pdflip_seq_lane_descs", lane)
        monkeypatch.setattr(wake_room, "_NEAR_OOM", 0)
        monkeypatch.setattr(bx, "ptr_attrs", lambda _p: (0, 2, 0))
        monkeypatch.setattr(tp, "refuse_unmapped_dst", lambda *_a, **_k: "")
        self.wu = {}
        for g, hook in (("D", "source"), ("P", "authoritative")):
            cls = type("Updater", (M,), {"__slots__": (), "_pdflip_group_name": lambda _s, g=g: g, "_pdflip_free_bytes": lambda _s: self.free, "_pdflip_corridor_floor_bytes": lambda _s: 0, "_pdflip_card_uuid": lambda _s: None,
                                         "_pdflip_rank": lambda _s: CARD, "_pdflip_cocard_peer_alive": lambda _s: True})
            wu = cls(tp_worker=NS(), draft_worker=None, tp_cpu_group=None, memory_saver_adapter=None, flush_cache=lambda *a, **k: True, is_fully_idle=lambda *a, **k: True)
            wu._pdflip_xchg_leg_cache = {("join", hook, g, CARD): (None, NS(descs=self.descs))}
            self.wu[g] = wu
        self.wu["D"]._pdflip_sleep_tag_order = self.wu["P"]._pdflip_leg_tag_order = order
        self.wu["D"]._pdflip_leg_credit = self.book
        self.wu["D"].scheduler = NS()
        self.book.begin_leg("7")

    def side(self, g: str, tag: str) -> str:
        descs = [d for d in self.descs if d.tag == tag and d.src_rank == d.dst_rank]
        try:
            if descs:
                self.wu[g]._pdflip_xchg_bounce_leg(descs=descs, ops=self.ops[g], boot_nonce=self.nonce, terms=self.terms, mode=wx.INJECT_AUTHORITATIVE, device=CARD,
                                                   hook={"D": "source", "P": "authoritative"}[g], sems=self.sems[g], tag=tag, rank=CARD, shm_root=self.root)
            return ""
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    def leg(self) -> dict:
        """D one piece behind the other, P beside it; then the end of both legs. -> what went wrong, by side"""
        wrong = {"D": [], "P": []}

        def run(g):
            for tag in LEG:
                why = self.side(g, tag)
                self.behind[g, tag] = len(self.card.open)
                if g == "D":
                    self.staged.append(self.book.read().get("staged_bytes", 0))
                if why:
                    wrong[g].append((tag, why))
                    return
        threads = [threading.Thread(target=run, args=(g,)) for g in "DP"]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not any(t.is_alive() for t in threads)
        if not wrong["P"]:
            rv = bx.CrossSlotRendezvous(self.sems["D"], None, card=CARD, budget_s=20)
            assert rv.wait_drained(tag="leg-end")
            bx.release_stage_buffers(None)
        bx.close_opened_stages(lambda *_a: None)
        return wrong

    def right(self) -> bool:
        return all(b.raw == w for b, w in zip(self.dst, self.want))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", "")
    monkeypatch.setenv("FLLIPER_PDFLIP_SEQ_LANES_PARALLEL", "0")
    monkeypatch.setenv(bx.SEQ_SYNC_BATCH_MIB_ENV, "1")                    # (a piece over the host has a ring of four such batches, all of its pages touched)
    made = []

    def make(**kw):
        made.append(Rig(tmp_path, monkeypatch, Card(kw.pop("full_from", 1 << 60)), **kw))
        return made[-1]
    yield make
    for r in made:
        xr.unlink_semaphores(r.nonce)
    bx._SEQ_STAGE.clear()
    bx._SEQ_OPEN.clear()
    bx._STAGE_WAITED.clear()


PIECES = sum(bool(v) for v in LEG.values())


def test_a_leg_has_one_staging_and_opens_it_once(rig):
    r = rig()
    assert r.leg() == {"D": [], "P": []} and r.right()
    assert [d for d in r.card.did if d[0] != "copy"] == [("alloc", LARGEST), ("open",), ("close",), ("free",)]
    assert set(r.staged) == {LARGEST}, "booked from the first piece to the end of the leg, as large as it is"
    assert not r.card.mem and not r.card.open and r.book.read()["staged_bytes"] == 0 and not bx._SEQ_STAGE and not bx._SEQ_OPEN


def test_the_next_leg_has_its_own(rig):
    r = rig()
    for _ in range(2):
        for b in r.dst:
            ctypes.memset(b, 0, len(b))
        r.wu["D"]._pdflip_xchg_lane_seq = r.wu["P"]._pdflip_xchg_lane_seq = None
        assert r.leg() == {"D": [], "P": []} and r.right()
    assert (r.card.count("alloc"), r.card.count("open"), r.card.count("close"), r.card.count("free")) == (2, 2, 2, 2)


@pytest.mark.parametrize("off", ["both", "the depositor", "the collector"])
def test_switched_off_on_either_side_each_piece_is_for_itself(rig, monkeypatch, off):
    """The two sides ask for themselves, and the file may have changed between: every mixture carries the bytes, and nothing is freed while it is open."""
    r = rig()
    mine = {"both": "DP", "the depositor": "D", "the collector": "P"}[off]
    local = threading.local()
    real = r.side

    def side(g, tag):
        local.g = g
        return real(g, tag)
    r.side = side
    monkeypatch.setattr(bx, "oncard_kept_on", lambda: getattr(local, "g", "") not in mine)
    assert r.leg() == {"D": [], "P": []} and r.right()
    assert r.card.count("open") == r.card.count("close") == PIECES
    assert r.card.count("alloc") == r.card.count("free") == (PIECES if "D" in mine else 1)


@pytest.mark.parametrize("who", ["the file", "its own value"])
def test_the_switch(tmp_path, monkeypatch, who):
    monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", str(tmp_path / "s.json"))
    assert bx.oncard_kept_on()
    if who == "the file":
        (tmp_path / "s.json").write_text('{"FLLIPER_PDFLIP_ONCARD_STAGE_KEPT": "0"}')
    else:
        monkeypatch.setenv("FLLIPER_PDFLIP_ONCARD_STAGE_KEPT", "0")
    assert not bx.oncard_kept_on()


@pytest.mark.parametrize("why", ["the book", "the driver"])
def test_a_card_without_room_for_the_largest_gives_each_piece_its_own(rig, monkeypatch, why):
    """The first piece needs less than the largest. What does not fit is no reason to go over host RAM: as before, each has a staging of its size, and it is closed behind each."""
    r = rig(**({"full_from": LARGEST + 1} if why == "the driver" else {}))
    if why == "the driver":
        monkeypatch.setattr(M, "_pdflip_oncard_of_leg", lambda _s, *a: (LARGEST + 1, True))
    else:
        r.free = LARGEST - 1
        real = r.side

        def side(g, tag):
            r.free = LARGEST if tag not in ("w0",) else LARGEST - 1
            return real(g, tag)
        r.side = side
    assert r.leg() == {"D": [], "P": []} and r.right()
    first = [d for d in r.card.did if d[0] != "copy"][:4]
    assert first == [("alloc", 40 * KIB + 96), ("open",), ("close",), ("free",)]
    if why == "the driver":
        assert r.card.count("alloc") == r.card.count("open") == PIECES
    else:
        assert r.card.count("alloc") == r.card.count("open") == 2, "from the second one on there was room"
    assert r.book.read()["staged_bytes"] == 0


def test_a_piece_that_fails_leaves_nothing_open(rig, monkeypatch):
    monkeypatch.setattr(bx, "LANE_RENDEZVOUS_BUDGET_S", 1.0)              # D waits for the piece to be drained, which nobody will do
    r = rig(breaks="4")                                                  # P's fifth copy, in the second piece
    wrong = r.leg()
    assert [t for t, _w in wrong["P"]] == ["w1"] and "cudaMemcpyAsync" in wrong["P"][0][1]
    assert (r.behind["P", "w0"], r.behind["P", "w1"]) == (1, 0), "closed with the piece that failed, not at the end of the leg"
    assert not r.card.open and r.card.count("open") == r.card.count("close") == 1


def test_another_staging_is_opened_behind_the_one_before_it():
    card = Card()
    a, b = (card.ops("D").raw_malloc(CARD, n) for n in (64, 128))
    name = lambda at: card.ops("D").ipc_get_handle(at).hex()  # noqa: E731
    said, ops, key = [], card.ops("P"), ("n", "lane")
    try:
        assert [bx._open_stage(ops, key, name(x), said.append, "c1") for x in (a, a, b, b)] == [a, a, b, b]
        assert [d for d in card.did if d[0] != "alloc"] == [("open",), ("close",), ("open",)] and card.open == {b}
        assert bx.close_opened_stages(said.append, ("n", "another lane")) == 0 and card.open == {b}
        bx._stage_read(key, True, said.append)                           # the collect is through, and another piece comes the same way
        assert card.open == {b}
        assert bx.close_opened_stages(said.append) == 1 and not card.open and bx.close_opened_stages(said.append) == 0
        assert sum("open_ms=" in z for z in said) == sum("close_ms=" in z for z in said) == 2
    finally:
        bx._SEQ_OPEN.clear()


def test_a_leg_that_ends_while_a_piece_is_read_leaves_the_closing_to_that_piece(rig):
    """Another lane has failed, and the leg is over while this one still copies out of the staging: it is not closed under the copy, and not left open either, although more pieces were to come."""
    r = rig()
    reads, on, real = threading.Event(), threading.Event(), r.ops["P"].memcpy_async

    def slow(*a):
        if not reads.is_set():
            reads.set()
            assert on.wait(20)
        real(*a)
    r.ops["P"].memcpy_async = slow
    t = threading.Thread(target=lambda: r.behind.update(P=r.side("P", "w0")), daemon=True)
    t.start()
    assert r.side("D", "w0") == "" and reads.wait(20)
    assert bx.close_opened_stages(lambda *_a: None) == 0 and len(r.card.open) == 1
    on.set()
    t.join(20)
    assert r.behind["P"] == "" and not r.card.open and not bx._SEQ_OPEN
    bx.release_stage_buffers(None)
    assert not r.card.mem and r.right() is False and r.dst[0].raw == r.want[0]


@pytest.mark.parametrize("which", ["w5", "w3"], ids=["the last one", "one in the middle"])
def test_a_piece_that_comes_another_way_closes_what_is_open_only_where_no_more_come(rig, monkeypatch, which):
    """The depositor cannot name its staging for this piece and sends it over the host. Behind the last piece the lane is said to be empty: nothing may be open then."""
    monkeypatch.setenv("FLLIPER_PDFLIP_ONCARD_OFF_RAM", "0")
    r = rig()
    real, tag = r.ops["D"].ipc_get_handle, []
    r.ops["D"].ipc_get_handle = lambda at: 1 / 0 if tag[-1] == which else real(at)
    side = r.side
    r.side = lambda g, t: (tag.append(t) if g == "D" else None, side(g, t))[1]
    assert r.leg() == {"D": [], "P": []} and r.right()
    assert r.behind["P", "w5"] == 0 and r.card.count("open") == r.card.count("close") == 1
    assert [d for d in r.card.did if d[0] in ("close", "free")] == [("close",), ("free",)]


def _over_the_host(r, monkeypatch):
    """What the collector says came over the host's RAM: (pieces, bytes)."""
    came = []
    monkeypatch.setattr(M, "_pdflip_over_ram", lambda _s, n: came.append(n))
    return came


@pytest.mark.parametrize("who", ["the book", "the driver"])
def test_without_room_a_piece_waits_and_nothing_goes_over_the_host(rig, monkeypatch, caplog, who):
    """Not even a staging of its own size fits at first. It waits, says so, and goes when somebody has given the room back."""
    r = rig(**({"full_from": 1} if who == "the driver" else {}))
    came = _over_the_host(r, monkeypatch)
    if who == "the book":
        r.free = 100
    back = threading.Timer(0.6, lambda: (setattr(r, "free", 1 << 40), setattr(r.card, "full_from", 1 << 60)))
    back.start()
    with caplog.at_level("WARNING", logger=bx.logger.name):
        assert r.leg() == {"D": [], "P": []} and r.right()
    back.join()
    said = [x.getMessage() for x in caplog.records if "for its staging" in x.getMessage()]
    assert came == [] and len(said) == 2 and "tag=w0: no room for its staging" in said[0] and re.search(r"tag=w0: it waited [5-9]\d\d\.\d ms for its staging", said[1]), said
    assert not [x for x in caplog.records if x.levelname == "ERROR"]
    assert [d for d in r.card.did if d[0] != "copy"] == [("alloc", LARGEST), ("open",), ("close",), ("free",)]
    assert not r.book.read().get("staging_waits") and not r.book.read().get("no_staging") and r.book.read()["staged_bytes"] == 0


def test_switched_off_it_goes_over_the_host_and_is_counted(rig, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_ONCARD_OFF_RAM", "0")
    r = rig(full_from=1)
    came = _over_the_host(r, monkeypatch)
    assert r.leg() == {"D": [], "P": []} and r.right() and not r.card.count("alloc")
    assert came == [sum(v) for v in LEG.values() if v] and r.book.read()["no_staging"] is True


PATIENCE_S = 0.6


def _loud(caplog):
    return [x.getMessage() for x in caplog.records if x.levelname == "ERROR" and "PDFLIP-ONCARD-OVER-RAM ERROR" in x.getMessage()]


@pytest.mark.parametrize("who", ["the book", "the driver"])
def test_what_finds_no_room_in_time_goes_over_the_host_and_everybody_hears_of_it(rig, monkeypatch, caplog, who):
    """Somebody else has filled the card. The first piece waits as long as a leg may, the others do not wait again, the change comes to its end, and each piece is named with what was missing."""
    monkeypatch.setattr(bx, "STAGE_PATIENCE_S", PATIENCE_S)
    monkeypatch.setattr(wake_room, "on_card", lambda uuid: f"1 MiB free, a game holds the rest of {uuid}")
    r = rig(**({"full_from": 1} if who == "the driver" else {}))
    came, asked, real = _over_the_host(r, monkeypatch), [], bx._stage_alloc
    monkeypatch.setattr(bx, "_stage_alloc", lambda *a, **k: asked.append(time.monotonic()) or real(*a, **k))
    if who == "the book":
        r.free = 10
    with caplog.at_level("WARNING", logger=bx.logger.name):
        assert r.leg() == {"D": [], "P": []} and r.right()
    sizes = {tag: sum(v) for tag, v in LEG.items() if v}
    assert came == list(sizes.values()) and not r.card.count("alloc") and r.book.read()["no_staging"] is True and not r.book.read().get("staged_bytes")
    said = _loud(caplog)
    assert [re.search(r"card=1 lane=c1 tag=(w\d): ", x)[1] for x in said] == list(sizes), said
    assert all("On the card: 1 MiB free, a game holds the rest of" in x and re.search(r"no room for a staging of 0 MiB, 0\.[6-9] s after the first piece of this leg asked for it", x) for x in said), said
    assert all(("MiB are missing, " if who == "the book" else "cudaError 2") in x for x in said), said
    late = [t for t in asked if t > asked[0] + PATIENCE_S + 0.01]
    assert len(asked) - len(late) > 5 and len(late) <= len(sizes) and bx._STAGE_WAITED == {}, "a leg waits once, and the next leg as long again"


def test_five_seconds_are_not_ten(rig, monkeypatch, caplog):
    """A staging is asked for twice, in the size of the largest piece and in the piece's own, and each time it may wait for the parcels that stand beside the weights. These do not go."""
    from flliper.srt.pdflip import direct_legs

    monkeypatch.setattr(bx, "STAGE_PATIENCE_S", PATIENCE_S)
    r, asked = rig(), []
    came, r.free = _over_the_host(r, monkeypatch), 10

    def given_for_room(_wu, within_s):
        asked.append(within_s)
        time.sleep(max(0.0, within_s))
        return False
    monkeypatch.setattr(direct_legs, "given_for_room", given_for_room)
    t0 = time.monotonic()
    assert r.side("D", "w0") == "" and time.monotonic() - t0 < 1.6 * PATIENCE_S
    assert PATIENCE_S - 0.2 < asked[0] <= PATIENCE_S and all(s < 0.1 for s in asked[1:]) and len(_loud(caplog)) == 1, asked


def test_the_pieces_of_a_leg_share_what_it_may_wait(monkeypatch):
    monkeypatch.setattr(bx, "STAGE_PATIENCE_S", PATIENCE_S)
    monkeypatch.setattr(bx, "_STAGE_WAITED", {})
    room, charge, left = [False], NS(), lambda: charge.until - time.monotonic()

    def take():
        if not room[0]:
            raise bx.NoRoomOnCard("nothing")
        return 7

    def ask(key):
        t0 = time.monotonic()
        try:
            return bx._stage_when_there_is_room(take, key=key, lane_key="c0", tag="w", nbytes=9, liveness=None, charge=charge), time.monotonic() - t0
        except bx.NoRoomOnCard as exc:
            return str(exc), time.monotonic() - t0
    threading.Timer(0.3, lambda: room.__setitem__(0, True)).start()
    got, took = ask("a")
    assert got == 7 and 0.25 < took < 0.5 and 0.1 < left() < 0.4
    room[0] = False
    got, took = ask("a")
    assert "0.6 s after the first piece" in got and 0.15 < took < 0.45 and left() < 0, (got, took)
    assert ask("a")[1] < 0.1 and ask("another slot")[1] > 0.5


@pytest.mark.parametrize("why", ["nobody gives any back", "the other process is gone"])
def test_nobody_waits_for_ever(monkeypatch, why):
    """When the leg's patience is over, or as soon as nobody is there to give anything back, it ends and names what was missing."""
    monkeypatch.setattr(bx, "STAGE_PATIENCE_S", 0.4 if why.startswith("nobody") else 60)
    monkeypatch.setattr(bx, "_STAGE_WAITED", {})
    asked, told, t0 = [], [], time.monotonic()

    def take():
        asked.append(1)
        raise bx.NoRoomOnCard("7 of 9 MiB")
    with pytest.raises(bx.NoRoomOnCard, match=r"no room for a staging of 9 MiB, 0\.\d s after the first piece of this leg asked for it" + (": 7 of 9 MiB" if why.startswith("nobody") else ".* is gone: 7 of")):
        bx._stage_when_there_is_room(take, key="k", lane_key="c0", tag="weights_2", nbytes=9 << 20, charge=NS(waits=told.append), liveness=lambda: why.startswith("nobody") or len(asked) < 5)
    assert time.monotonic() - t0 < 10 and len(asked) >= 5 and told == [9 << 20]


def test_what_is_no_lack_of_room_is_not_waited_for(rig, monkeypatch, caplog):
    """It is as loud, the piece goes over the host all the same, and an error that has killed the context is heard as one."""
    from flliper.srt import formhp_swallowed

    poison = []
    monkeypatch.setattr(formhp_swallowed, "note_poison", lambda where, exc: poison.append((where, str(exc))))
    r = rig()
    came, asked = _over_the_host(r, monkeypatch), []

    def malloc(_dev, _n):
        asked.append(1)
        raise RuntimeError("cudaMalloc returned cudaError 700")
    r.ops["D"].raw_malloc = malloc
    t0 = time.monotonic()
    assert r.leg() == {"D": [], "P": []} and r.right() and len(came) == PIECES and time.monotonic() - t0 < 10
    assert len(asked) == PIECES + sum(sum(v) < LARGEST for v in LEG.values() if v), "in the largest size and in its own, once a piece"
    assert len(_loud(caplog)) == PIECES and all("cudaError 700" in x for x in _loud(caplog))
    assert [w for w, _e in poison if "the staging of w0 on lane c1" in w] and all("700" in e for _w, e in poison)


def test_a_staging_says_what_it_lacks(tmp_path):
    from flliper.srt.managers.pdflip_memory_saver import MIB

    book = VramCredit("card", credit_dir=str(tmp_path))
    book.begin_leg("7")
    assert book.staging_lacks(9 * MIB, None, 0) == "nobody can say what is free on this card"
    assert book.staging_lacks(9 * MIB, 5 * MIB, 2 * MIB) == "6 of 9 MiB are missing, 5 MiB are free on this card, 2 of them stay free and 0 belong to others who have not taken them yet"
    book.hold("rows:P", 2 * MIB, epoch="7")
    book.publish("w0", 3 * MIB)
    # 20 free, 2 stay, 3 are promised and 2 booked: 13 are left
    assert book.staging_lacks(14 * MIB, 20 * MIB, 2 * MIB).startswith("1 of 14 MiB are missing, 20 MiB are free on this card, 2 of them stay free and 5 belong")
    assert not book.debit("s", 14 * MIB, free_bytes=lambda: 20 * MIB, floor_bytes=2 * MIB) and book.debit("s", 13 * MIB, free_bytes=lambda: 20 * MIB, floor_bytes=2 * MIB)


@pytest.mark.parametrize("ours", [True, False])
def test_who_is_on_a_card(monkeypatch, ours):
    """A game draws and does not compute; where the driver counts processes in another way than this one, a name would be somebody else's."""
    from contextlib import contextmanager

    from flliper.srt.registry import nvml

    P = lambda pid, n: NS(pid=pid, usedGpuMemory=n)  # noqa: E731
    me, asked = os.getpid() if ours else 1, []                                   # (there is a process 1 here, and it is none of the driver's)
    lib = NS(nvmlDeviceGetHandleByUUID=lambda uuid: asked.append(uuid) or "h", nvmlDeviceGetComputeRunningProcesses_v3=lambda _h: [P(me, 3 << 20), P(1 << 29, None)],
             nvmlDeviceGetGraphicsRunningProcesses=lambda _h: [P(1 << 28, 9 << 20), P(me, 2 << 20)], nvmlDeviceGetMemoryInfo=lambda _h: NS(free=5 << 20, total=32 << 20))

    @contextmanager
    def session():
        yield lib
    monkeypatch.setattr(nvml, "nvml_session", session)
    free, total, who = nvml.processes_on_uuid("GPU-1")
    mine = open("/proc/self/comm").read().strip()
    assert (free, total) == (5 << 20, 32 << 20) and asked == ["GPU-1"]
    assert who == [(1 << 28, 9 << 20, "a program that draws"), (me, 3 << 20, f"{mine}, draws" if ours else "a program that draws"), (1 << 29, None, "a program")]
    text = wake_room.on_card("GPU-1")
    assert text.startswith(f"5 of 32 MiB are free; 9 MiB a program that draws (pid {1 << 28}), 3 MiB ") and text.endswith(f"? MiB a program (pid {1 << 29})")
    monkeypatch.setattr(nvml, "processes_on_uuid", lambda _uuid: 1 / 0)
    assert wake_room.on_card("GPU-1") == "the driver does not say who (ZeroDivisionError: division by zero)"


def test_the_end_of_a_leg_closes_before_anybody_hears_of_its_failure(monkeypatch):
    from flliper.srt.managers.scheduler_components import weight_updater as WU

    order = []
    monkeypatch.setattr(bx, "close_opened_stages", lambda _log: order.append("closed"))

    class Leg:
        _pdflip_leg_failed = lambda _self, what, exc: order.append(str(exc))  # noqa: E731

        @WU._pdflip_group_stop_on_leg_failure
        def resume_memory_occupation(self, how):
            order.append("runs")
            if how == "fails":
                raise RuntimeError("another lane")
            return how
    with pytest.raises(RuntimeError, match="another lane"):
        Leg().resume_memory_occupation("fails")
    assert order == ["runs", "closed", "another lane"]
    order.clear()
    assert Leg().resume_memory_occupation("goes") == "goes" and order == ["runs", "closed"]
    monkeypatch.setattr(bx, "close_opened_stages", lambda _log: 1 / 0)
    assert Leg().resume_memory_occupation("goes") == "goes", "the closing is no reason to fail a leg"


def test_a_staging_that_stays_is_never_freed_for_a_larger_piece():
    card, key = Card(), ("n", "lane")
    try:
        at = bx._stage_alloc(card.ops("D"), CARD, key, 10, print, "c1", largest=64)
        assert bx._stage_alloc(card.ops("D"), CARD, key, 64, print, "c1", largest=64) == at
        with pytest.raises(RuntimeError, match="the largest of this leg was to be 64"):
            bx._stage_alloc(card.ops("D"), CARD, key, 65, print, "c1", largest=64)
        assert list(card.mem) == [at] and card.count("free") == 0
    finally:
        bx._SEQ_STAGE.clear()


def test_what_a_leg_has_on_a_card_comes_from_its_plan():
    wu = object.__new__(M)
    of = lambda *a: M._pdflip_oncard_of_leg(wu, *a)  # noqa: E731
    d = lambda tag, s, t, n: NS(tag=tag, src_rank=s, dst_rank=t, nbytes=n)  # noqa: E731
    wu._pdflip_xchg_leg_cache = {("join", "source", "D", 0): (None, NS(descs=[d("a", 0, 0, 5), d("a", 0, 0, 6), d("b", 0, 1, 99), d("c", 0, 0, 8), d("c", 1, 1, 77)]))}
    order = ["c", "b", "a"]
    assert [of("source", "D", 0, 0, t, order) for t in order] == [(11, True), (11, True), (11, False)]
    assert of("source", "D", 0, 1, "c", order) == (77, False) and of("source", "D", 0, 2, "c", order) == (0, False)
    for a in (("source", "D", 0, 0, "x", order), ("source", "D", 0, 0, "a", None), ("source", "D", 1, 0, "a", order), ("source", "D", None, 0, "a", order)):
        assert of(*a) is None
