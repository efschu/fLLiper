# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S2: the load lanes (shared command queue + done board per card) and the SHARED form ring (another process maps the host's ring
by path; a slot stays held until the card's board says done)."""
from __future__ import annotations

import json
import os
import tempfile
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_formstore as FS  # noqa: E402


def _board(n_seats=2, cap=4):
    return LN.LaneBoard(np.zeros(LN.bytes_needed(n_seats, cap) // 8, np.int64), n_seats, cap, create=True)


class _Ev:
    def __init__(self, done=False):
        self.done = done

    def query(self):
        return self.done


def test_post_poll_answer_round_trip_and_the_in_flight_bound():
    b = _board(cap=4)
    ring = np.arange(1000, dtype=np.uint8)
    landed, evs = [], []

    def land(l, e, r, src, rid):
        landed.append((l, r, int(src[0]), len(src), rid))
        ev = _Ev()
        evs.append(ev)
        return ev

    sl = LN.SeatLoader(b, 1, {LN.RING_MARLIN: ring}, land)
    seqs = b.post(1, [(3, 7, 2, LN.RING_MARLIN, 100, 50, 9), (4, 8, 1, LN.RING_MARLIN, 200, 50, 9)])
    assert seqs == [1, 2] and b.status(1, 1) == (LN.PENDING, 0)
    assert sl.poll() == 0 and landed == [(3, 2, 100, 50, 0), (4, 1, 200, 50, 0)]      # issued, not yet answered (copies in flight)
    assert b.free_slots(1) == 2                                                       # two of four slots still held by unanswered loads
    with pytest.raises(LN.LaneError):
        b.post(1, [(0, 0, 0, 0, 0, 1, 0)] * 3)
    evs[0].done = True
    assert sl.poll() == 1 and b.status(1, 1) == (LN.DONE, 0) and b.status(1, 2) == (LN.PENDING, 0)
    evs[1].done = True
    sl.poll()
    assert b.status(1, 2)[0] == LN.DONE and b.free_slots(1) == 4
    assert b.status(0, 1) == (LN.PENDING, 0)                                          # the other seat is untouched


def test_an_answer_nobody_has_kept_is_no_success(monkeypatch):
    """A line is used again only behind its answer. RED before: the command was "not answered yet" for good, and its group kept its rows."""
    monkeypatch.setattr(LN.LaneBoard, "ARCHIVE_MAX", 2)
    b = _board(cap=2)
    for i in range(1, 7):
        assert b.post(0, [(0, 0, 0, LN.RING_MARLIN, 0, 1, 0)]) == [i] and b.status(0, i) == (LN.PENDING, 0)
        b.answer(0, i, LN.DONE, 7)
    assert [b.status(0, i) for i in range(1, 7)] == [(LN.UNKNOWN, 0)] * 2 + [(LN.DONE, 7)] * 4 and b.status(0, 7) == (LN.PENDING, 0)
    assert b.answers(0, 1, 6) == (0, 2)


def test_a_done_carries_the_cards_number_as_it_was_when_the_copy_began():
    b, now, evs = _board(cap=8), [3], []
    sl = LN.SeatLoader(b, 0, {LN.RING_MARLIN: np.zeros(100, np.uint8)}, lambda l, e, r, src, rid: evs.append(_Ev()) or evs[-1], gate=lambda l, r: r != 9)
    b.post(0, [(0, 0, 0, LN.RING_MARLIN, 0, 1, 0)])
    sl.poll()
    evs[0].done = True
    sl.poll()
    assert b.status(0, 1) == (LN.DONE, 0), "a card that has nothing to say"
    sl.word = lambda: now[0]
    b.post(0, [(0, 0, 1, LN.RING_MARLIN, 0, 1, 0), (0, 0, 9, LN.RING_MARLIN, 0, 1, 0)])
    sl.poll()
    now[0] = 4
    evs[1].done = evs[2].done = True
    sl.poll()
    assert b.status(0, 2) == (LN.DONE, 3) and b.status(0, 3) == (LN.FAIL, LN.AUX_GATE) and not sl._words


def test_a_failed_gate_or_copy_or_bad_ring_offset_fails_only_that_command():
    b = _board(cap=8)
    ring = np.zeros(100, np.uint8)

    def land(l, e, r, src, rid):
        if l == 5:
            raise RuntimeError("copy refused")
        return None   # synchronous

    sl = LN.SeatLoader(b, 0, {LN.RING_MARLIN: ring}, land, gate=lambda l, r: r != 3)
    s = b.post(0, [(1, 1, 1, 0, 0, 10, 1), (5, 1, 1, 0, 0, 10, 2), (1, 2, 3, 0, 0, 10, 3), (1, 3, 1, 0, 95, 10, 4), (1, 4, 1, LN.RING_ONECAT, 0, 10, 5)])
    sl.poll()   # issues (synchronous copies)
    sl.poll()   # answers
    st = [b.status(0, q) for q in s]
    assert st[0] == (LN.DONE, 0)
    assert st[1] == (LN.FAIL, LN.AUX_COPY)
    assert st[2] == (LN.FAIL, LN.AUX_GATE)
    assert st[3] == (LN.FAIL, LN.AUX_RING)     # offset + nbytes beyond the ring
    assert st[4] == (LN.FAIL, LN.AUX_RING)     # no 1Cat ring mapped on this card


def test_the_shared_board_file_round_trip_and_a_foreign_header_is_refused():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "lanes")
    host = LN.create_shared(p, 3, 16)
    card = LN.attach_shared(p, 3, 16)
    host.post(2, [(9, 9, 1, 0, 0, 4, 1)])
    assert card.read(2, 1).expert == 9
    card.answer(2, 1, LN.DONE)
    assert host.status(2, 1) == (LN.DONE, 0)
    with pytest.raises(LN.LaneError):
        LN.attach_shared(p, 2, 16)


def _form_file(path, L=2, E=4, rec=4096):
    hdr = {"magic": FS.MAGIC, "version": FS.VERSION, "form": "marlin-nvfp4", "n_layers": L, "n_experts": E, "record_bytes": rec, "stride": rec,
           "crc_off": FS.HEADER_BYTES, "data_off": FS.HEADER_BYTES + 4096, "fields": [{"name": "w", "dtype": "uint8", "shape": [rec], "offset": 0, "nbytes": rec}],
           "geometry": {}, "fingerprint": None, "bad": [], "complete": True}
    import zlib
    with open(path, "wb") as f:
        raw = json.dumps(hdr).encode()
        f.write(raw + b"\0" * (FS.HEADER_BYTES - len(raw)))
        crcs = []
        recs = []
        for l in range(L):
            for e in range(E):
                r = bytes([(l * E + e) & 0xFF]) * rec
                recs.append(r)
                crcs.append(zlib.crc32(r) & 0xFFFFFFFF)
        f.write(np.array(crcs, np.uint32).tobytes().ljust(4096, b"\0"))
        for r in recs:
            f.write(r)
    return hdr


def test_the_host_ring_is_shared_a_card_reads_the_leased_record_and_the_slot_waits_for_its_board(monkeypatch):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "marlin.bin")
    hdr = _form_file(p)
    monkeypatch.setattr(FS, "check_header", lambda *a, **k: "")
    st = FS.FormStore(p, 1, form="marlin-nvfp4", geometry={}, fields=hdr["fields"], fingerprint=None, shm_dir=d)
    assert st.ring_path and os.path.exists(st.ring_path)
    (off, n), = st.lease([(1, 2)])
    card_ring = FS.PinnedBlock.attach(st.ring_path, st.ring.nbytes)            # another process's view of the SAME pages
    assert n == 4096 and int(card_ring.t[off]) == 1 * 4 + 2 and int(card_ring.t[off + n - 1]) == 6
    b = _board(cap=4)
    seq, = b.post(0, [(1, 2, 0, LN.RING_MARLIN, off, n, 1)])
    st.hold(1, 2, LN.RemoteHold(b, 0, seq))
    slot = off // st.stride
    assert not st.busy[slot].query()                                           # held while the card copies
    b.answer(0, seq, LN.DONE)
    assert st.busy[slot].query()                                               # the board released it
    st.ring.close()
    assert not os.path.exists(st.ring_path)


def test_a_loader_that_attaches_after_the_host_posted_serves_those_commands():
    b = _board(cap=4)
    s = b.post(0, [(1, 1, 1, 0, 0, 10, 1), (1, 2, 2, 0, 0, 10, 1)])
    got = []
    sl = LN.SeatLoader(b, 0, {LN.RING_MARLIN: np.zeros(100, np.uint8)}, lambda l, e, r, src, rid: got.append(e))
    sl.poll()
    sl.poll()
    assert got == [1, 2] and all(b.status(0, q)[0] == LN.DONE for q in s)


def test_p2b71_victim_moves_held_slots_to_the_lru_end_and_the_board_reads_plain_words(monkeypatch, tmp_path):
    """P2B71: a prefill chunk took ~95 s -- every FormStore._victim re-queried the buffer-swap's RemoteHolds at the LRU head through np.memmap slices. Now the
    board reads a plain ndarray view, a RemoteHold caches its answer, and a held slot the scan passes goes to the LRU end (queried once per ring turn)."""
    import collections
    p = str(tmp_path / "lanes")
    b = LN.create_shared(p, 1, 64)
    assert type(b.w) is np.ndarray
    seqs = b.post(0, [(0, e, 0, 0, 0, 1, 1) for e in range(4)])
    calls = {"n": 0}

    class _Counting(LN.RemoteHold):
        def query(self):
            calls["n"] += 1
            return super().query()

    st = FS.FormStore.__new__(FS.FormStore)
    st.free_slots, st.keep, st.prefetched, st.stats = [], set(), set(), collections.Counter()
    st.lru = collections.OrderedDict(((0, e), e) for e in range(10))
    st.slot_key = {e: (0, e) for e in range(10)}
    st.busy = {e: _Counting(b, 0, seqs[e]) for e in range(4)}          # slots 0..3 held by unanswered card loads
    got = [st._victim() for _ in range(3)]
    assert got == [4, 5, 6] and calls["n"] == 4                       # the four held slots were queried ONCE, then sat at the end
    assert list(st.lru)[-4:] == [(0, 0), (0, 1), (0, 2), (0, 3)]
    b.answer(0, seqs[0], LN.DONE)
    h = LN.RemoteHold(b, 0, seqs[0])
    assert h.query() and h._done


def test_p2b74_an_answer_survives_the_reuse_of_its_slot():
    """P2B74: in_flight stuck at 3569 with the board all answered -- post() zeroed a slot whose answer the host had not read; status(old seq) read PENDING for
    ever. The answer goes to the host's archive before the slot is reused."""
    b = _board(cap=2)
    s1 = b.post(0, [(1, 1, 1, 0, 0, 4, 1), (1, 2, 2, 0, 0, 4, 1)])
    b.answer(0, s1[0], LN.DONE)
    b.answer(0, s1[1], LN.FAIL, LN.AUX_GATE)
    s2 = b.post(0, [(1, 3, 3, 0, 0, 4, 2), (1, 4, 4, 0, 0, 4, 2)])       # both slots reused before anybody read s1
    assert b.status(0, s1[0]) == (LN.DONE, 0) and b.status(0, s1[1]) == (LN.FAIL, LN.AUX_GATE)
    assert b.status(0, s2[0]) == (LN.PENDING, 0)


def test_a_place_nobody_has_asked_about_for_long_is_not_held_for_good(monkeypatch):
    """A place of the ring is asked about only when somebody needs one. Behind more commands than the board keeps answers of (65 536: some minutes of a busy exchange) its card's answer was gone, and by the status alone it was
    held for good: 39 places of 64 after a quarter of an hour, and a long prompt through all cards stood 5 s for the next one. RED before."""
    import collections
    import threading

    from flliper.srt import formhp_pd_room as R

    monkeypatch.setattr(LN.LaneBoard, "ARCHIVE_MAX", 4)
    b = _board(cap=10)
    seqs = b.post(0, [(0, e, 0, 0, 0, 4, 1) for e in range(10)])
    st = FS.FormStore.__new__(FS.FormStore)
    st.free_slots, st.keep, st.prefetched, st.stats, st.inflight, st.lock, st.n_slots = [], set(), set(), collections.Counter(), {}, threading.RLock(), 10
    st.lru, st.slot_key = collections.OrderedDict(((0, e), e) for e in range(10)), {e: (0, e) for e in range(10)}
    st.busy = {e: LN.RemoteHold(b, 0, seqs[e], wait_s=0.2) for e in range(10)}
    assert not any(h.query() for h in st.busy.values())
    for q in seqs:
        b.answer(0, q, LN.DONE)
    for _ in range(3):                                       # (others come and go, and nobody has asked)
        for q in b.post(0, [(0, e, 0, 0, 0, 4, 2) for e in range(10)]):
            b.answer(0, q, LN.DONE)
    assert b.status(0, seqs[0]) == (LN.UNKNOWN, 0)           # (what it said nobody knows any more)
    t0 = time.monotonic()
    assert len(R.taken(st, 60)) == 6 and time.monotonic() - t0 < 0.2 and st.stats["busy_waits"] == 0
    last, = b.post(0, [(0, 0, 0, 0, 0, 4, 3)])
    assert not LN.RemoteHold(b, 0, last).query()             # (one that has not been answered is held)


def test_what_nobody_has_kept_is_not_waited_for_and_does_not_count_as_done(monkeypatch):
    """Whoever asks too late learns that the card is through, and nothing of whether it went well: the copy into RAM does not count as made, and the reason says so instead of "refused". RED before: PENDING for ever."""
    from flliper.srt.layers.moe import formhp_ram_refill as RF

    monkeypatch.setattr(LN.LaneBoard, "ARCHIVE_MAX", 2)
    b = _board(cap=2)
    q, bad = b.post(0, [(0, 0, 0, 0, 0, 4, 1), (0, 1, 0, 0, 0, 4, 1)])
    out = RF._PeerOut(b, 0, q)
    assert not b.answered(0, q) and b.answers(0, q, 2) == (2, 0) and not out.done()
    b.answer(0, q, LN.DONE), b.answer(0, bad, LN.FAIL, LN.AUX_COPY)
    assert out.done() and out.exception() is None and b.answers(0, q, 2) == (0, 1)
    assert "refused" in str(RF._PeerOut(b, 0, bad).exception())
    later = b.post(0, [(0, 2, 0, 0, 0, 4, 1), (0, 3, 0, 0, 0, 4, 1)])                          # (their lines are others' now, the archive still knows)
    assert b.status(0, q) == (LN.DONE, 0) and b.status(0, bad) == (LN.FAIL, LN.AUX_COPY) and b.status(0, later[0]) == (LN.PENDING, 0)
    for _ in range(2):
        for x in later:
            b.answer(0, x, LN.DONE)
        later = b.post(0, [(0, 2, 0, 0, 0, 4, 1), (0, 3, 0, 0, 0, 4, 1)])
    for x in (q, bad):
        assert b.status(0, x) == (LN.UNKNOWN, 0) and b.answered(0, x)
    assert b.answers(0, q, 2) == (0, 2)                      # (as if they had failed)
    assert out.done() and "not kept" in str(out.exception()) and "refused" not in str(out.exception())
    assert b.status(0, later[1]) == (LN.PENDING, 0) and not b.answered(0, later[1])
