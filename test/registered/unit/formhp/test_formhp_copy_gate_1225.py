# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 FORMHP-COPY-GATE (layers/moe/formhp_copy_gate.py): a wave of experts goes to the card in pieces, and what is small gets in between.

Finding (422B): the 5090's copy engine takes copies in the order they were queued. A wave is 32 experts of 8.29 MB, 20 to 27 ms, and behind it stood a partner's answer (0.3 ms
of link), the requests to three cards and the next layer's table; on the V100s a request's rows stood behind the experts brought ahead for the next layer, 1 180 and 1 570 ms of a pass of 2 767.

Pinned here (CPU only, plain pytest, never -n):
  * the bytes: in whatever order streams that can go on do so, every slot holds its expert once the copy stream is through -- with the word (which must never outlive its piece), over two streams in turn,
    and after a probe that wrote into the same slots;
  * the pieces: one expert of the 422B at the 5090's rate, an expert in even parts on the x4 link; in front of EVERY piece a word or a wait;
  * the switch: off = nothing is queued, a named way = no probe, "1" = what the probe says, another text = the probe again; read at every wave;
  * a form the raw copies do not take, a thread without the card's context, a refused call: the caller's own copy, over all of it;
  * who is gated: waves into the ring, never a side call's or a routed window's; a partner's staging only where the requests come over its own link (seen at the first one);
  * where nothing gets in between on such a partner, the next layer's experts go out behind the window's last rows, not behind its first -- the pass's result the same.
"""

from __future__ import annotations

import collections
import ctypes
import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_copy_gate as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

COPY, SECOND, ASIDE = 1, 2, 3
GU, DN = 5529600, 2764800          # an expert of the 422B: up rows, down rows
MIB = 1 << 20


class Stream:
    def __init__(self, card, h):
        self.card, self.cuda_stream = card, h

    def wait_stream(self, other):
        self.card.after(self.cuda_stream, other.cuda_stream)

    def query(self):
        self.card.step()
        return not self.card.q[self.cuda_stream]


class Card:
    """A card's streams: each runs its own queue in order, a wait stands until its mark was passed; which of the streams that can go on does is drawn."""

    def __init__(self, seed=0):
        self.q, self.passed, self.n, self.rnd = collections.defaultdict(collections.deque), set(), 0, random.Random(seed)
        self.log, self.refuse, self.context = [], 0, True

    def here(self):
        return self.context

    def _put(self, stream, op):
        if self.refuse and len(self.log) >= self.refuse:
            raise G.Refused("cuMemcpyHtoDAsync: CUDA error 1")
        self.log.append((stream, *op))
        self.q[stream].append(op)

    def htod(self, dst, src, n, stream):
        self._put(stream, ("copy", dst, src, n))

    def word(self, dst, n, stream):
        self._put(stream, ("word", dst, n))

    def after(self, stream, other):
        self.n += 1
        self._put(other, ("mark", self.n))
        self._put(stream, ("wait", self.n))

    def step(self, first=None):
        ready = [s for s, q in self.q.items() if q and (q[0][0] != "wait" or q[0][1] in self.passed)]
        if not ready:
            assert not any(self.q.values()), "the streams wait for each other"
            return False
        op = self.q[first if first in ready else self.rnd.choice(sorted(ready))].popleft()
        if op[0] == "copy":
            ctypes.memmove(op[1], op[2], op[3])
        elif op[0] == "word":
            ctypes.memset(op[1], 0, op[2])
        elif op[0] == "mark":
            self.passed.add(op[1])
        return True

    def drain(self, stream):
        while self.q[stream]:
            self.step()


def _experts(n, gu=GU, dn=DN, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = [(torch.randint(1, 256, (3, gu // 3), generator=g, dtype=torch.uint8), torch.randint(1, 256, (dn,), generator=g, dtype=torch.uint8)) for _ in range(n)]
    return [r[0] for r in rows], [r[1] for r in rows]


def _slots(n, gu=GU, dn=DN):
    return torch.full((n, 3, gu // 3), 7, dtype=torch.uint8), torch.full((n, dn), 7, dtype=torch.uint8)


def _landed(w13b, w2b, gu, dn):
    return all(torch.equal(w13b[j], gu[j]) and torch.equal(w2b[j], dn[j]) for j in range(len(gu)))


def _gate(card, rate=13.6e6, **kw):
    g = G.Gate("cpu", drv=card, other=Stream(card, SECOND), **kw)
    g.pace.rate = rate
    return g


@pytest.mark.parametrize("way", G.WAYS)
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("rate", (13.6e6, 3.2e6))
def test_every_slot_holds_its_expert_once_the_copy_stream_is_through(monkeypatch, way, seed, rate):
    monkeypatch.setenv(G.ENV, way)
    card = Card(seed)
    gu, dn = _experts(5, seed=seed)
    w13b, w2b = _slots(8)                                     # (a group of the ring is longer than its last wave)
    assert _gate(card, rate).wave(w13b, w2b, gu, dn, Stream(card, COPY)) is True
    card.drain(COPY)                                          # whoever waits for the stream the wave was queued on waits for every piece
    assert _landed(w13b, w2b, gu, dn) and bool((w13b[5:] == 7).all()) and bool((w2b[5:] == 7).all())


def test_a_piece_is_one_expert_on_the_5090_and_a_part_of_one_on_the_x4_link():
    segs = [x for j in range(32) for x in ((10_000_000 * j, 1, GU), (10_000_000 * j + 6_000_000, 1, DN))]
    runs = G.cut(segs, int(13.6e6 * 0.7))
    assert [r[:3] for r in runs] == segs and sum(r[3] for r in runs) == 32 and [r[3] for r in runs] == [True, False] * 32
    slow = G.cut(segs, int(3.2e6 * 0.7))
    parts = [r for r in slow if r[0] < 6_000_000]
    assert len(parts) == 3 and all(r[3] for r in parts) and max(r[2] for r in parts) - min(r[2] for r in parts) < 3 * 4096
    assert sum(r[2] for r in slow) == 32 * (GU + DN) and all(r[0] % 4096 == 0 for r in parts)
    at = 0
    for d, s, n, _g in parts:                                 # in one run, nothing left out, nothing twice
        assert (d, s) == (at, 1 + at)
        at += n
    assert at == GU


@pytest.mark.parametrize("way", G.WAYS)
def test_in_front_of_every_piece_stands_a_word_or_a_wait(monkeypatch, way):
    monkeypatch.setenv(G.ENV, way)
    card = Card()
    g = _gate(card)
    gu, dn = _experts(6)
    assert g.wave(*_slots(6), gu, dn, Stream(card, COPY))
    ops = [o for o in card.log if o[1] in ("copy", "word", "wait")]
    big = 0
    for a, b in zip([(0, "")] + ops, ops):
        if b[1] == "copy" and a[1] == "copy":
            assert b[4] + a[4] <= 13.6e6 * 0.7 * 1.25 and a[0] == b[0]
        elif b[1] == "copy":
            big += 1
            assert a[1] == {"word": "word", "event": "wait"}[way] and a[0] == b[0]
            assert way == "event" or a[2:] == (b[2], 4)        # the word is the piece's own first four bytes
    assert big == g.pieces == 6 and g.take() == "gate=%s,waves:1,pieces:6,piece_mib:9.1,link_gbps:13.6" % way and g.take() == ""
    if way == "event":
        assert {o[0] for o in card.log if o[1] == "copy"} == {COPY, SECOND}


def test_off_queues_nothing_and_a_named_way_asks_no_probe(monkeypatch):
    def timed(*a):
        raise AssertionError("no probe here")

    card = Card()
    g = _gate(card, timed=timed)
    gu, dn = _experts(6)
    w = _slots(6)
    for off in ("0", "off", "no", "FALSE"):
        monkeypatch.setenv(G.ENV, off)
        assert g.wave(*w, gu, dn, Stream(card, COPY)) is False and not card.log
    monkeypatch.setenv(G.ENV, "word")
    assert g.wave(*w, gu, dn, Stream(card, COPY)) and any(o[1] == "word" for o in card.log)
    monkeypatch.setenv(G.ENV, "event")                        # the switch file, in the running server
    card.log.clear()
    assert g.wave(*w, gu, dn, Stream(card, COPY)) and not any(o[1] == "word" for o in card.log)
    monkeypatch.setenv(G.ENV + "_MS", "0.2")
    g.take()
    assert g.wave(*w, gu, dn, Stream(card, COPY)) and g.pieces > 12


def test_the_probe_takes_the_first_way_that_does_it(monkeypatch, caplog):
    #                       in one go              in turn                the word
    assert G.choose({"": (19.8, 19.5), "event": (1.4, 20.1), "word": (0.9, 19.9)}) == "event"     # both do it: the one no kernel can hold up
    assert G.choose({"": (19.8, 19.5), "event": (19.9, 19.6), "word": (0.9, 19.9)}) == "word"
    assert G.choose({"": (19.8, 19.5), "event": (1.4, 41.0), "word": (0.9, 19.9)}) == "word"      # the experts pay for it
    assert G.choose({"": (19.8, 19.5), "event": (19.9, 19.6), "word": (1.0, 41.0)}) == ""
    assert G.choose({"": (0.5, 19.5), "event": (1.4, 20.1), "word": (0.9, 19.9)}) == ""           # nothing stands behind a wave on this card
    monkeypatch.delenv(G.ENV, raising=False)
    monkeypatch.setattr(G, "PROBE_BYTES", 32 * MIB)                                                # (the toy's waves)
    said = {"": (19.8, 19.5), "event": (1.4, 20.1), "word": (1.0, 41.0)}
    asked = []

    def timed(d, how, experts, small, stream):
        asked.append((how, len(experts), small[2]))
        return said[how]

    card = Card()
    g = _gate(card, timed=timed)
    gu, dn = _experts(6)
    w = _slots(6)
    assert g.wave(*_slots(2), gu[:2], dn[:2], Stream(card, COPY)) and not asked                    # too little to tell a wait by: the first way meanwhile
    with caplog.at_level("INFO"):
        assert g.wave(*w, gu, dn, Stream(card, COPY)) and asked == [("", 10, GU), ("event", 10, GU), ("word", 10, GU)]
    line = next(r.getMessage() for r in caplog.records if "PROBE" in r.getMessage())
    assert "behind 5 experts (40 MiB) is through after 19.8 ms | event (two streams in turn, pieces of 2.0 MiB) 1.4 | word 1.0; the experts took 19.5 | 20.1 | 41.0 ms -> event" in line
    assert g.pace.rate == pytest.approx(5 * (GU + DN) / 19.5)                                       # until a pass measured it beside all else on the link
    assert g.wave(*w, gu, dn, Stream(card, COPY)) and len(asked) == 3                               # once a process
    said[""] = (0.2, 19.5)
    assert g.stuck is False
    monkeypatch.setenv(G.ENV, "again")
    assert g.stuck is False                                                                        # (not asked yet)
    for n in (6, 9, 12):                                                                           # another text asks again: nothing stands behind a wave any more
        assert g.stuck is False and g.wave(*w, gu, dn, Stream(card, COPY)) is False and len(asked) == n
        assert g.wave(*w, gu, dn, Stream(card, COPY)) is False and len(asked) == n                   # (ds41-1227: one look at a busy link is no answer. Not twice in a pass, the next one asks again)
        g.note_round(900 * MIB, 90.0)
    assert g.stuck is True and g.wave(*w, gu, dn, Stream(card, COPY)) is False and len(asked) == 12   # three times no: it stays
    monkeypatch.setenv(G.ENV, "1")
    assert g.wave(*w, gu, dn, Stream(card, COPY)) is True and len(asked) == 12 and g.stuck is False


def test_a_probe_without_an_answer_leaves_the_wave_alone_and_ends(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    monkeypatch.setattr(G, "PROBE_BYTES", 32 * MIB)
    asked = []
    card = Card()
    g = _gate(card, timed=lambda *a: asked.append(a[1]))
    gu, dn = _experts(6)
    got = [g.wave(*_slots(6), gu, dn, Stream(card, COPY)) for _ in range(5)]
    assert got == [False, False, True, True, True] and asked == ["", "", ""] and any(o[1] == "wait" for o in card.log)


def test_a_partner_card_goes_by_turns_and_is_not_asked(monkeypatch):
    """nacht74, 28.12.: seven experts (55 MiB) on the second 3080 took 2.8 ms in one go, 3.6 in turn, 7.0 with the word -- "in one go" for the whole run, and its first answer of every layer lay for 41 to 50 ms.
    The same figures on the 5090's side of the rule: a wave of 55 MiB tells nothing."""
    import test_formhp_pfcold_1028 as T

    assert G.choose({"": (3.0, 2.8), "event": (1.2, 3.6), "word": (2.7, 7.0)}) == ""
    monkeypatch.setenv(G.ENV, "1")

    def timed(*a):
        raise AssertionError("no probe here")

    gu, dn = _experts(14)
    for n, asks in ((14, False), (7, True)):
        card = Card()
        g = _gate(card, timed=timed)
        g.asks = asks
        assert g.wave(*_slots(n), gu[:n], dn[:n], Stream(card, COPY)) is True and not g.picks and g.stuck is False
        assert any(o[1] == "wait" for o in card.log) and not any(o[1] == "word" for o in card.log)
    g = _gate(Card(), timed=timed)
    with monkeypatch.context() as m:                                                               # the 5090, a whole wave: it asks (the stand-in for the timing raises: named, the wave goes the old way)
        m.setattr(G.logger, "warning", lambda *_a: None)
        assert g.asks is True and g.wave(*_slots(14), gu, dn, Stream(Card(), COPY)) is False and "no probe here" in g.off
    ex, _sh = T._executor()
    assert ex._stream.gate.asks is False


@pytest.mark.parametrize("seed", range(4))
def test_the_probe_writes_into_the_wave_s_own_slots_and_the_wave_lands(monkeypatch, seed):
    """The probe itself, on the drawn order: its three rounds copy into the slots of the wave, which is queued behind them."""
    monkeypatch.setenv(G.ENV, "1")
    monkeypatch.setattr(G, "PROBE_BYTES", 32 * MIB)
    card = Card(seed)

    class Event:
        def record(self, stream):
            card.n += 1
            self.k = card.n
            card._put(stream.cuda_stream, ("mark", self.k))

        def query(self):
            card.step()
            return self.k in card.passed

    monkeypatch.setattr(torch.cuda, "Event", Event)
    g = _gate(card)
    g._others.append(Stream(card, ASIDE))
    gu, dn = _experts(6, seed=seed)
    w13b, w2b = _slots(6)
    done = g.wave(w13b, w2b, gu, dn, Stream(card, COPY))
    assert done is bool(g.picks.get("1")) and done is not bool(g._no)
    small = [o for o in card.log if o[0] == ASIDE and o[1] == "copy"]
    assert len(small) == 3 and all(o[2:] == (w13b[5].data_ptr(), gu[5].data_ptr(), GU) for o in small)
    if done:
        card.drain(COPY)
        assert _landed(w13b, w2b, gu, dn)


def test_a_form_the_raw_copies_do_not_take_is_left_to_the_caller(monkeypatch):
    monkeypatch.setenv(G.ENV, "word")
    card = Card()
    g = _gate(card)
    gu, dn = _experts(4)
    w13b, w2b = _slots(4)
    st = Stream(card, COPY)
    wide = torch.zeros((4, 3, GU // 3 + 64), dtype=torch.uint8)
    assert G.segments(wide[:, :, : GU // 3], w2b, gu, dn) is None                                  # a slot that is not one run
    assert G.segments(w13b, w2b, [t.to(torch.int16) for t in gu], dn) is None
    assert G.segments(w13b, w2b, gu[:3] + [gu[3][:, ::2]], dn) is None
    assert G.segments(w13b[:3], w2b, gu, dn) is None and G.segments(w13b, w2b, [], []) is None
    pad = torch.full((4, DN + 128), 7, dtype=torch.uint8)                                          # guard rows behind every slot: each at its own step
    segs = G.segments(w13b, pad[:, :DN], gu, dn)
    assert [s[0] - pad.data_ptr() for s in segs[1::2]] == [j * (DN + 128) for j in range(4)]
    card.context = False
    assert g.wave(w13b, w2b, gu, dn, st) is False and not card.log and not g.off                   # this thread never touched the card: this wave only
    assert g.wave(w13b, w2b, gu, dn, None) is False
    plain = G.Gate("cpu")                                                                          # no card, no driver asked
    assert plain.wave(w13b, w2b, gu, dn, st) is False and plain._drv is None and not plain.off


@pytest.mark.parametrize("way", G.WAYS)
@pytest.mark.parametrize("stop", (4, 9))                      # behind a piece on the second stream nobody waits for yet; between the two calls that order the streams
def test_a_refused_call_shuts_the_gate_and_the_caller_s_copy_comes_last(monkeypatch, caplog, way, stop):
    monkeypatch.setenv(G.ENV, way)
    card = Card(3)
    card.refuse = stop
    g = _gate(card)
    gu, dn = _experts(6)
    w13b, w2b = _slots(6)
    st = Stream(card, COPY)
    real = st.wait_stream

    def wait_stream(other):
        card.refuse = 0
        real(other)

    st.wait_stream = wait_stream
    with caplog.at_level("WARNING"):
        assert g.wave(w13b, w2b, gu, dn, st) is False
    assert "SHUT" in caplog.text and "CUDA error 1" in g.off and g.take() == "gate=shut"
    card.refuse = 0
    gu2, dn2 = _experts(6, seed=1)
    for up, down in ((gu, dn), (gu2, dn2)):                   # what _copy_wave does then: every byte again on the same stream -- and later the next wave into the same slots
        for j in range(6):
            card.htod(w13b[j].data_ptr(), up[j].data_ptr(), GU, COPY)
            card.htod(w2b[j].data_ptr(), down[j].data_ptr(), DN, COPY)
    while card.step(first=COPY):                              # (a piece left on the other stream takes its time)
        pass
    assert _landed(w13b, w2b, gu2, dn2)
    n = len(card.log)
    assert g.wave(w13b, w2b, gu, dn, st) is False and len(card.log) == n


def test_the_pace_is_the_pass_s_own_and_small_passes_do_not_count():
    p = G.Pace()
    assert p.piece() == int(8.0e6 * 0.7)
    p.note(1 * MIB, 0.2)
    p.note(900 * MIB, 0.0)
    assert p.rounds == 0 and p.rate == G.SEED_RATE
    p.note(11.68e9, 858.0)                                    # 4 081 rows: 1 409 experts
    assert p.rate == pytest.approx(13.6e6, rel=0.01)
    p.note(5.0e9, 1000.0)
    assert 5.0e6 < p.rate < 13.6e6
    p.note(1.0e9, 5000.0)
    p.rate = 1.0e6
    assert p.piece() == G.LEAST_BYTES


# ---------------------------------------------------------------------------------------------------------------------
# who is gated
# ---------------------------------------------------------------------------------------------------------------------
class Stand:
    """A gate that copies by itself (last expert first) and keeps which buffers it was given."""

    def __init__(self, take=True):
        self.takes, self.bufs, self.rounds = take, [], []

    def wave(self, w13b, w2b, gu, dn, stream):
        self.bufs.append((w13b.data_ptr(), len(gu)))
        if self.takes:
            for j in reversed(range(len(gu))):
                w13b[j].copy_(gu[j])
                w2b[j].copy_(dn[j])
        return self.takes

    def take(self):
        return "gate=word,waves:%d" % len(self.bufs)

    def note_round(self, nbytes, ms):
        self.rounds.append((nbytes, ms))


@pytest.mark.parametrize("take", (True, False))
def test_waves_into_the_ring_are_gated_a_side_call_s_are_not(monkeypatch, take):
    import test_formhp_coldh2d_1031 as T

    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    arenas, cs = T._cs()
    cs.gate = Stand(take)
    res = T._round_with_rescue(cs, arenas)
    for layer, (got, (h, slots, w), _q) in res.items():
        T.p1.assert_near(got, T.p1.dense_reference(arenas[layer], h, slots, w))
    assert cs.stats["side_waves"] == 1 and len(cs.gate.bufs) == cs.stats["waves"] - 1
    ring = {b[0].data_ptr() for b in cs._ring}
    assert ring and {p for p, _n in cs.gate.bufs} <= ring
    assert "gate=word,waves:%d " % len(cs.gate.bufs) in cs.issue_line()
    cs.take_times()
    assert cs.gate.rounds[-1][0] == cs.stats["bytes"] and cs.gate.rounds[-1][1] >= 0.0
    cs.take_times()
    assert cs.gate.rounds[-1][0] == 0                         # the bytes since the last round, not since the boot


def test_a_routed_window_s_waves_are_not_gated(monkeypatch):
    import test_formhp_coldh2d_1031 as T

    arenas, cs = T._cs()
    cs.stream_all_min = 1 << 30
    cs.gate = Stand()
    h, slots, w = T.p1.window(3)
    T.p1.assert_near(cs(0, h, slots, w), T.p1.dense_reference(arenas[0], h, slots, w))
    assert cs.stats["waves"] >= 1 and not cs.gate.bufs


def test_a_partner_is_gated_where_its_requests_come_over_its_own_link(monkeypatch):
    import test_formhp_pfcold_1028 as T

    monkeypatch.setenv("FLLIPER_FORMHP_COPY_GATE_ANSWERS", "0")

    rows = [1, 4, 6, 7]
    ex, _sh = T._executor()
    ref = T._bytes(ex.stage_copy(0, rows))
    ex.stage_finish(ex.stage_copy(0, rows))
    ex2, _sh2 = T._executor()
    ex2._stream.gate = Stand()
    assert ex2.rows_from_host is False
    ex2.stage_copy(0, rows)
    assert not ex2._stream.gate.bufs                          # a 3080: the rows land in its memory by themselves
    ex2.rows_from_host = True
    got = T._bytes(ex2.stage_copy(0, rows))
    assert ex2._stream.gate.bufs and all(torch.equal(a, b) for a, b in zip(got[1:], ref[1:]))


def test_a_3080_is_gated_for_its_answers_and_the_switch_works_while_the_server_runs(monkeypatch):
    """422b-1227: the header, the flag and the fence of its answers need the engine its experts come over."""
    import test_formhp_pfcold_1028 as T
    from flliper.srt import formhp_pf2b_switches as SW

    name, rows = "FLLIPER_FORMHP_COPY_GATE_ANSWERS", [1, 4, 6, 7]
    assert name in SW.NAMES
    monkeypatch.delenv(name, raising=False)
    ex, _sh = T._executor()
    ref = T._bytes(ex.stage_copy(0, rows))
    ex2, _sh2 = T._executor()
    ex2._stream.gate = Stand()
    assert ex2.rows_from_host is False
    got = T._bytes(ex2.stage_copy(0, rows))                   # on by default
    n = len(ex2._stream.gate.bufs)
    assert n and all(torch.equal(a, b) for a, b in zip(got[1:], ref[1:]))
    monkeypatch.setenv(name, "0")
    got = T._bytes(ex2.stage_copy(0, rows))
    assert len(ex2._stream.gate.bufs) == n and all(torch.equal(a, b) for a, b in zip(got[1:], ref[1:]))
    monkeypatch.setenv(name, "1")
    ex2.stage_copy(0, rows)
    assert len(ex2._stream.gate.bufs) > n
    assert ex2.rows_first is False                            # layer + 1's experts still go out behind the first sub-chunk: only its requests' sake holds them back


def test_a_partner_on_whose_link_nothing_gets_in_between_waits_for_the_last_rows(monkeypatch):
    import test_formhp_pfcold_1028 as T

    ex, _sh = T._executor()
    assert ex.rows_first is False
    ex.rows_from_host = True
    assert ex.rows_first is False                             # nothing known yet
    monkeypatch.setenv(G.ENV, "1")
    assert ex.rows_first is False
    ex._stream.gate.off = "Refused: cuMemcpyHtoDAsync: CUDA error 1"
    assert ex.rows_first is True
    monkeypatch.setenv(G.ENV, "0")                            # the state before, whole: no gate and the experts ahead behind the first rows
    assert ex.rows_first is False


@pytest.mark.parametrize("last", (False, True))
def test_the_next_layer_s_experts_go_out_behind_the_first_or_the_last_rows(monkeypatch, last):
    import test_formhp_peercold_1026 as T
    import test_formhp_worker_forward_wp11 as wp11

    from flliper.srt.layers.moe import formhp_peer_cold as PC

    monkeypatch.setattr(PC.PeerColdExecutor, "rows_first", last)
    rig = wp11.Rig()
    seen = []
    try:
        _stream, _sh, _lines = T._wire(rig)
        rig.host.prefillclock.emit = lambda line: None
        peer = rig.peers[1]
        ask, ahead = peer.exchange.await_request, peer.cold.prefetch_next

        def await_request(round_no, layer, k, **kw):
            got = ask(round_no, layer, k, **kw)
            seen.append(("rows", layer, k, got[3]))
            return got

        def prefetch_next(layer, seq, layers):
            seen.append(("ahead", layer))
            return ahead(layer, seq, layers)

        peer.exchange.await_request, peer.cold.prefetch_next = await_request, prefetch_next
        rig.forward(12)                                       # equal to the dense reference, checked in there
        rig.close()
    finally:
        rig.stop.set()
        for t in rig.threads:
            t.join(10.0)
    layers = sorted({e[1] for e in seen if e[0] == "rows"})
    assert len(layers) > 1 and max(e[3] for e in seen if e[0] == "rows") > 1
    for layer in layers:
        mine = [e for e in seen if e[1] == layer]
        n = next(e[3] for e in mine if e[0] == "rows")
        assert mine.count(("ahead", layer)) == 1 and mine[mine.index(("ahead", layer)) - 1] == ("rows", layer, n - 1 if last else 0, n)


def test_the_first_request_that_lies_on_another_device_opens_the_partner_s_gate():
    import test_formhp_peercold_1026 as T
    import test_formhp_worker_forward_wp11 as wp11

    rig = wp11.Rig()
    try:
        _stream, _sh, lines = T._wire(rig)
        rig.host.prefillclock.emit = lambda line: None
        rig.peers[1].device = "cpu"                           # not a torch.device: unequal to the rows' one, as a V100's is to host RAM
        rig.forward(12)
        rig.close()
    finally:
        rig.stop.set()
        for t in rig.threads:
            t.join(10.0)
    assert rig.peers[1].cold.rows_from_host is True and rig.peers[2].cold.rows_from_host is False
    assert len(lines[1]) == 1 and "gate=" not in lines[1][0]   # (the rig's stager has no cold stream of its own)


def test_the_round_s_line_of_a_partner_names_the_gate_and_the_next_pieces_follow_the_link():
    import test_formhp_pfcold_1028 as T

    ex, _sh = T._executor()
    lines = []
    ex.clock.emit = lines.append
    ex._stream.gate = Stand()
    ex.rows_from_host = True
    ex.clock.begin(False)
    ex.stage_finish(ex.stage_copy(0, [1, 4]))
    ex.end_round(1)
    assert "prefetch_hits=0 prefetch_stale=0 gate=word,waves:1 n=" in lines[0]
    assert ex._stream.gate.rounds and ex._stream.gate.rounds[0][0] == ex.stats["bytes"]


def test_the_switches_are_registered_on_and_the_switch_file_turns_them(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as SW
    from flliper.srt.environ import envs

    monkeypatch.delenv(G.ENV, raising=False)
    monkeypatch.delenv(G.ENV + "_MS", raising=False)
    assert G.setting() == "1" and envs.FLLIPER_FORMHP_COPY_GATE.get() == "1" and G.piece_ms() == 0.7
    assert {G.ENV, G.ENV + "_MS", "FLLIPER_FORMHP_COLD_PLAN_FIRST"} <= set(SW.NAMES)
    monkeypatch.setenv(G.ENV, "")
    assert G.setting() == "1"
    monkeypatch.setenv(G.ENV, " Event ")
    assert G.setting() == "event"
    monkeypatch.setenv(G.ENV + "_MS", "0")
    assert G.piece_ms() == 0.05
