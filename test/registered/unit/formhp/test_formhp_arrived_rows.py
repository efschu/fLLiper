# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ARRIVED on a card that gets only its rows (FORMHP-SEATROWS, a V100 whose window lies in its own memory): is every row that was sent there behind the flag?

CPU only, on the REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation), in every form the copy has: only the rows that were sent, every row by the switch, every row because the card's
self-test said so, and a card that was never told of the rule.
  * what is late in a row that was sent, in an id or in a weight is waited for and counted, also the weight that says whether a row was sent at all;
  * a row that was not sent is waited for by nobody, whatever lies in its place, and comes out as zeros;
  * an answer lays the marks over what its request has written and over nothing else, and behind each answer all of the slot carries them;
  * the self-test of the start has such requests, finds the line that turned the proof off on these cards and three more planted faults;
  * where it fails the card copies every row and is tested once more; where that fails too, it says every minute that nobody looks."""
from __future__ import annotations

import ctypes
import logging
import os
import random
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_arrived_1226 as T  # noqa: E402
import test_formhp_qwen_seat_rows_1223 as B  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt.layers.moe import formhp_arrived as A  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.srt.layers.moe.formhp_graph_ops import _i32  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

HID, TOPK, ROWS, LAYERS, HDR, SLOT = T.HID, T.TOPK, T.ROWS, T.LAYERS, T.HDR, T.SLOT
V4 = HID // 8                                                                  # 16-byte pieces of a row
#: how a card copies its request: (the word of the boot, the switch while it runs)
FORMS = {"only its rows": (SR.PUT | SR.FETCH, 0), "every row by the switch": (SR.PUT | SR.FETCH, 1), "every row since its self-test": (SR.PUT, 0), "never told of the rule": (0, 0)}
TOLD = [f for f in FORMS if FORMS[f][0]]


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return T._lib(str(tmp_path_factory.mktemp("arrived_rows")))


@pytest.fixture(autouse=True)
def _as_it_was(request, monkeypatch):
    monkeypatch.setattr(A, "_PARTNER", None)
    monkeypatch.setattr(SR, "_PARTNER", None)
    yield
    if "sim" in request.fixturenames:
        lib = request.getfixturevalue("sim")
        assert lib.formhp_xchg_arrived_config(0, None) == lib.formhp_xchg_arrived_reset(None) == lib.formhp_xchg_peerrows_config(0, None) == lib.formhp_xchg_peerrows_every(0, None) == 0


class Card(T.Card):
    def __init__(self, lib, form="only its rows", **kw):
        super().__init__(lib, **kw)
        self.form, (word, every) = form, FORMS[form]
        assert lib.formhp_xchg_peerrows_config(word, None) == lib.formhp_xchg_peerrows_every(every, None) == lib.formhp_xchg_seatrows_reset(None) == 0

    def some(self, rows, gone, late=(), kind="plain", lies="the mark", tries=T.AFTER_S):
        """One request of which the rows ``gone`` are not sent; ``late``: its 16-byte pieces that come behind the flag. ``lies``: what is in the places of the rows that do not come."""
        n, first_w = (T._bytes(rows) + 15) // 16, HDR + rows * (HID * 2 + TOPK * 4)

        def once(after):
            req = self.request(rows)
            for r in gone:
                req[HDR + r * HID * 2: HDR + (r + 1) * HID * 2] = 0
                req[first_w + r * TOPK * 4:][:4].view(torch.int32).fill_(SR.NOT_SENT)
            never = {1 + r * V4 + k for r in gone for k in range(V4)}
            if lies == "an older request":
                for r in gone:
                    old = torch.randn(HID, generator=self.gen).to(torch.bfloat16)
                    ctypes.memmove(int(self.ep.own_win) + SLOT + HDR + r * HID * 2, old.data_ptr(), HID * 2)
            comes = sorted(set(late) - never)
            self.write(req, [k for k in range(n) if k not in never and k not in comes])
            self.flag()
            t = threading.Timer(after, self.write, (req, sorted(comes, key=lambda _k: random.random())))
            t.start()
            t0 = time.monotonic()
            got = self.wait(rows, kind)
            self.took = time.monotonic() - t0
            t.join()
            self.served(rows)
            assert int(self.state[pg.ST_ABORT]) == 0, hex(int(self.state[pg.ST_ABORT]))
            if self.form == "never told of the rule":                          # it copies every row as it lies there; nobody computes with one that was not sent, its weights are masked away
                for r in gone:
                    got[r * HID * 2: (r + 1) * HID * 2] = 0
            return torch.equal(got, req[HDR:])
        return self.behind(once, tries) if late else once(0.0)


def _gone(rng, rows):
    return sorted(rng.sample(range(rows), rng.randrange(0, rows + 1)))


@pytest.mark.parametrize("lies", ["the mark", "an older request"])
@pytest.mark.parametrize("form", FORMS)
def test_nobody_waits_for_a_row_that_was_not_sent(sim, form, lies):
    c, rng = Card(sim, form), random.Random(3)
    assert c.serve(ROWS)
    for i in range(30):
        rows = rng.choice((1, 3, 8, ROWS))
        assert c.some(rows, _gone(rng, rows), lies=lies), i
        assert c.took < 1.0, (i, c.took)
    got = c.counted()
    assert got == dict(looked=30, blind=1, late=0, pieces=0, gave_up=0) and int(c.words[A.EMPTY]) == 0


@pytest.mark.parametrize("kind", ["plain", "armed", "folded"])
@pytest.mark.parametrize("form", FORMS)
def test_what_is_late_in_a_row_that_was_sent_is_waited_for_and_counted(sim, form, kind):
    c, rng, n_late = Card(sim, form), random.Random(4), 0
    assert c.serve(ROWS, kind=kind)
    for i in range(24):
        rows = rng.choice((2, 8, ROWS))
        gone = sorted(rng.sample(range(rows), rng.randrange(1, rows)))
        sent = [1 + r * V4 + k for r in range(rows) if r not in gone for k in range(V4)]
        behind = range(1 + rows * V4, (T._bytes(rows) + 15) // 16)                                       # ids and weights
        late = {*rng.sample(sent, min(len(sent), rng.choice((1, 2, 40)))), *rng.sample(behind, rng.randrange(0, 3))}
        assert c.some(rows, gone, late, kind), (i, rows, gone, sorted(late)[:5])
        n_late += 1
    got = c.counted()
    assert got["late"] == n_late and got["gave_up"] == 0 and got["looked"] == n_late + c.again and got["pieces"] >= n_late


@pytest.mark.parametrize("form", TOLD)
def test_every_place_of_such_a_request_is_looked_at_once(sim, form):
    """One piece late at a time: h of the rows that were sent, ids, weights, and among these the words that say which rows were sent. Its count is what was late, and nothing of a row that never comes."""
    c, rows, gone = Card(sim, form), 4, [0, 2]
    assert c.serve(rows)
    n, first = (T._bytes(rows) + 15) // 16, 1 + rows * V4
    never = {1 + r * V4 + k for r in gone for k in range(V4)}
    for k in range(n):
        if k in never:
            continue
        was = c.counted()
        assert c.some(rows, gone, {k}), k
        now = c.counted()
        words = 1 if k < first else min(4, (T._bytes(rows) - 16 * k) // 4)
        assert now["late"] == was["late"] + 1 and now["pieces"] - was["pieces"] == words, k


@pytest.mark.parametrize("form", FORMS)
def test_a_row_that_is_not_sent_and_says_so_late_is_counted_by_its_word_alone(sim, form):
    """Until its word is there nobody knows whether its h comes: what still shows the mark there is no late piece, on no card."""
    c, rows, gone = Card(sim, form), 6, [1, 3, 4]
    assert c.serve(rows)
    word = lambda r: (HDR + rows * (HID * 2 + TOPK * 4) + r * TOPK * 4) // 16                             # the piece of the request in which the word of a row lies  # noqa: E731
    for r in gone:
        was = c.counted()
        assert c.some(rows, gone, {word(r)}), r
        now = c.counted()
        assert now["late"] == was["late"] + 1 and now["pieces"] - was["pieces"] <= 4, (r, was, now)


def _marks(c, over):
    """The words of the slot's first ``over`` bytes that do not carry the mark."""
    words = c.own[SLOT: SLOT + (over + 15) // 16 * 16].view(torch.int32)
    return (words != _i32(A.PATTERN)).nonzero(as_tuple=True)[0].tolist()


@pytest.mark.parametrize("form", FORMS)
def test_behind_every_answer_the_whole_slot_carries_the_marks(sim, form):
    """Requests of every size, some of their rows sent, some without an h, some that end the round, some with the proof switched off in between."""
    c, rng, widest, blind, ended = Card(sim, form), random.Random(6), 0, 0, 0
    for i in range(160):
        rows, what = rng.choice((1, 3, 8, ROWS)), rng.choice(("some",) * 5 + ("no h", "ends", "off"))
        gone = _gone(rng, rows) if what != "no h" or rng.random() < 0.5 else []
        req = c.request(rows)
        for r in gone:
            req[HDR + rows * (HID * 2 + TOPK * 4) + r * TOPK * 4:][:4].view(torch.int32).fill_(SR.NOT_SENT)
        never = {1 + r * V4 + k for r in gone for k in range(V4)}
        if what == "no h":                                                     # the word that says so lies where h would begin, and nothing else of it is written
            req[HDR: HDR + 16].view(torch.int32).fill_(_i32(A.NO_ROWS))
            never = set(range(2, 1 + rows * V4))
        c.write(req, [k for k in range((T._bytes(rows) + 15) // 16) if k not in never])
        c.flag()
        if what == "off":
            assert sim.formhp_xchg_arrived_config(0, None) == 0
        c.state[pg.ST_ABORT] = 5 if what == "ends" else 0
        c.wait(rows)
        c.put(rows)
        c.state[pg.ST_ABORT] = 0
        if what in ("off", "ends"):
            ended += 1
            assert sim.formhp_xchg_arrived_config(1, None) == 0
            c.window += rng.choice((0, 1, LAYERS)) if what == "ends" else 1    # the same number once more, the next one, a round later
            continue
        c.window += 1
        widest = max(widest, T._bytes(rows))
        assert _marks(c, widest) == [], (i, what, rows, gone)
    assert ended > 20 and c.counted()["looked"] > 60 and c.counted()["late"] == 0


@pytest.mark.parametrize("told", [True, False])
def test_an_answer_lays_the_marks_over_what_was_sent_and_over_nothing_else(sim, told):
    """The h of the rows that were not sent is left alone, except where a request without one says so; a card that was never told of the rows lays all of it."""
    c, rows, gone = Card(sim, "only its rows" if told else "never told of the rule"), 8, [0, 2, 5]
    assert c.serve(rows)
    req = c.request(rows)
    for r in gone:
        req[HDR + rows * (HID * 2 + TOPK * 4) + r * TOPK * 4:][:4].view(torch.int32).fill_(SR.NOT_SENT)
    c.write(req, [k for k in range((T._bytes(rows) + 15) // 16) if k not in {1 + r * V4 + j for r in gone for j in range(V4)}])
    c.flag()
    c.wait(rows)
    for r in gone:                                                             # another word there shows who writes
        c.own[SLOT + HDR + r * HID * 2: SLOT + HDR + (r + 1) * HID * 2] = 0x11
    c.put(rows)
    left = _marks(c, T._bytes(rows))
    assert len(left) == (len(gone) * HID // 2 - 4 if told else 0), "all of these rows but the first piece of h"
    assert {(4 * w - HDR) // (HID * 2) for w in left} == ({r for r in gone if r or V4 > 1} if told else set())


def test_without_the_proof_such_a_card_computes_with_numbers_of_an_older_request(sim):
    c, rng, wrong = Card(sim, on=False), random.Random(5), 0
    assert c.serve(8)
    for _ in range(10):
        wrong += not c.some(8, [0, 3, 4], {1 + 1 * V4, 1 + 7 * V4 + V4 - 1}, tries=(0.6,))
    assert wrong == 10 and not any(c.counted().values())


@pytest.mark.parametrize("form", FORMS)
def test_a_row_that_was_sent_and_never_comes_ends_the_round_by_name(sim, form):
    c = Card(sim, form, deadline_ns=300_000_000)
    assert c.serve(8)
    req = c.request(8)
    req[HDR + 8 * (HID * 2 + TOPK * 4):][:4].view(torch.int32).fill_(SR.NOT_SENT)                        # row 0 is not sent, a piece of row 5 is missing
    c.write(req, [k for k in range((T._bytes(8) + 15) // 16) if not 1 <= k < 1 + V4 and k != 1 + 5 * V4])
    c.flag()
    t0 = time.monotonic()
    assert int(c.wait(8).count_nonzero()) == 0 and time.monotonic() - t0 < 5.0
    assert int(c.state[pg.ST_ABORT]) >> 56 == 4 and c.counted()["gave_up"] == c.counted()["late"] == 1    # FORMHP_ABORT_PROTOCOL
    c.state[pg.ST_ABORT] = 0
    c.window += 1
    assert c.serve(8) and c.some(8, [1, 2], {1 + 3 * V4})


@pytest.mark.parametrize("knows", [True, SR.PUT])
def test_whole_rounds_behind_the_5090s_own_put(sim, knows):
    """The 5090 leaves rows out for two seats; the first of them looks at every byte (one card a process: the others leave the words alone)."""
    class World(B.World):
        def partner(self, s, layer, k):
            assert self.lib.formhp_xchg_arrived_config(int(s == 3), None) == 0
            try:
                super().partner(s, layer, k)
            finally:
                assert self.lib.formhp_xchg_arrived_config(0, None) == 0
    w = World(sim, 24)
    try:
        assert sim.formhp_xchg_arrived_reset(None) == 0
        for no in range(1, 5):
            assert B.tol_pair(w.round(no, seats=(2, 3), knows=knows), B._want(w).float())[0], no
        p = T.u64()
        assert sim.formhp_xchg_arrived_stats_ptr(ctypes.byref(p)) == 0
        s = [int(x) for x in (ctypes.c_int64 * A.STATS).from_address(p.value)]
        assert s[A.BLIND] == 1 and s[A.LOOKED] == 4 * LAYERS - 1 and s[A.LATE] == s[A.PIECES] == s[A.GAVE_UP] == 0
        left_out = sum(int(((w.tier[l][w.ids[l].long()] == B.peer_tier(3)).any(dim=1)).logical_not().sum()) for l in range(LAYERS))
        assert left_out > 0, "vacuous: every row had a lookup there"
    finally:
        B._config(sim)(())


# -- the start --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _side(lib, wait=None):
    side = T._side(lib, wait)
    for k in ("peerrows_config", "peerrows_every", "seatrows_reset"):
        setattr(side.lib, f"formhp_xchg_{k}", getattr(lib, f"formhp_xchg_{k}"))
    return side


def _rows(side, word=SR.PUT | SR.FETCH):
    p = SR.PartnerRows(side.lib, word, rank=3, seat=2, device="cpu")
    assert side.lib.formhp_xchg_peerrows_config(word, 0) == 0
    return p


KW = dict(seat=2, rank=3, near=True, ordering=0, max_rows=ROWS, device="cpu")


@pytest.mark.parametrize("word", [SR.PUT | SR.FETCH, SR.PUT])
@pytest.mark.parametrize("max_rows", [ROWS, 8, 1])
def test_the_self_test_has_requests_whose_rows_are_not_all_sent(sim, word, max_rows, caplog):
    side = _side(sim)
    with caplog.at_level(logging.INFO, logger=A.logger.name):
        assert A.arm_partner(side, B._peer_ep(), rows_only=_rows(side, word), **{**KW, "max_rows": max_rows})
    line = caplog.records[-1].getMessage()
    assert line.startswith("FORMHP-ARRIVED ON rank 3 seat 2") and "self-test PASSED" in line and ("nobody waited for a row that was not sent" in line) == (max_rows > 1)
    assert A.state()["on"] is True


FAULTS = {
    "the rule turns the proof off": ("    if (a.on == 0u) return FORMHP_LOOK_OFF;\n", "    if (a.on == 0u || (g_formhp_peerrows & FORMHP_PEERROWS_FETCH) != 0u) return FORMHP_LOOK_OFF;\n", "looked 0, blind 0"),
    "a row that was not sent is waited for": ("            s_came[i] = by_rows ? 0u : ~0u;\n", "            s_came[i] = ~0u;\n", "the round ended"),
    "a late row that was sent is not looked at": ("!= 0u) h_missing += formhp_arrived_missing(v[j]);", "!= 0u) h_missing += 0u * formhp_arrived_missing(v[j]);", "a hole|counted"),
    "an answer lays no marks over the rows that were sent": ("        if (s_sent[i / per_row] != 0u) formhp_st_wt_v4(slot + 16ull * (h + i), m);", "        if (s_sent[i / per_row] == 0u) formhp_st_wt_v4(slot + 16ull * (h + i), m);", "a hole|a wrong byte|counted"),
    "an answer wipes the marks of the rows that were not sent": ("        if (s_sent[i / per_row] != 0u) formhp_st_wt_v4(slot + 16ull * (h + i), m);", "        formhp_st_wt_v4(slot + 16ull * (h + i), s_sent[i / per_row] != 0u ? m : make_uint4(1u, 1u, 1u, 1u));", "a hole|a wrong byte|counted"),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_the_self_test_finds_a_planted_fault(tmp_path, fault):
    import re

    a, b, said = FAULTS[fault]
    src = (T.CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
    assert src.count(a) == 1, (fault, src.count(a))
    lib = T._lib(str(tmp_path), src=src.replace(a, b))
    side = _side(lib)
    _rows(side)
    ok, why = A.Arrived(side, rank=3, seat=2, device="cpu").test(B._peer_ep(), max_rows=ROWS, by_rows=True)
    assert not ok and re.search(said, why), why


def test_a_card_whose_proof_fails_with_its_rows_alone_copies_every_row_from_then_on(sim, caplog):
    """The wait is broken as long as only the sent rows are copied: the card takes the other way, and there the proof holds."""
    word = [SR.PUT | SR.FETCH]

    def wait(e, h, ids, w, rows, layer, st):
        sim.formhp_sim_peer_wait(e, h, ids, w, rows, layer, T.THREADS)
        if word[0] & SR.FETCH:
            ctypes.memset(h, 0x11, 16)
    side = _side(sim, wait)
    real = side.lib.formhp_xchg_peerrows_config

    def config(w, stream):
        word[0] = int(w)
        return real(w, stream)
    side.lib.formhp_xchg_peerrows_config = config
    rows = _rows(side)
    with caplog.at_level(logging.INFO, logger=A.logger.name):
        assert A.arm_partner(side, B._peer_ep(), rows_only=rows, **KW)
    said = [r.getMessage() for r in caplog.records]
    assert any("COPIES EVERY ROW from now on" in x for x in said) and said[-1].startswith("FORMHP-ARRIVED ON rank 3 seat 2") and word[0] == rows.passed == SR.PUT
    assert "answers only the rows it was sent, but fetches every one" in rows.says() and A.state()["on"] is True


@pytest.mark.parametrize("how", ["a wrong byte", "no launch"])
def test_where_it_fails_for_good_the_log_does_not_fall_silent(sim, caplog, how):
    def wait(e, h, ids, w, rows, layer, st):
        if how == "no launch":
            raise RuntimeError(how)
        sim.formhp_sim_peer_wait(e, h, ids, w, rows, layer, T.THREADS)
        ctypes.memset(h, 0x11, 16)
    side = _side(sim, wait)
    with caplog.at_level(logging.INFO, logger=A.logger.name):
        assert not A.arm_partner(side, B._peer_ep(), rows_only=_rows(side), **KW)
        assert caplog.records[-1].levelno == logging.ERROR and how in caplog.records[-1].getMessage() and A.Unseen.SAYS in caplog.records[-1].getMessage()
        p, n = A._PARTNER, len(caplog.records)
        assert A.state()["on"] is False and how in A.state()["why"]
        A.partner_tick()
        assert len(caplog.records) == n
        assert "NOT ARMED rank 3 seat 2" in p.tick(now=p.told_at + A.EVERY_S) and p.tick(now=p.told_at + 1.0) is None and caplog.records[-1].levelno == logging.ERROR


def test_the_card_that_is_armed_is_the_one_that_was_told_of_the_rule(sim, monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_order as po

    monkeypatch.setattr(po, "writes_ordering", lambda _ordinal: 0)
    asked = []
    monkeypatch.setattr(A, "arm_partner", lambda *_a, **kw: asked.append(kw["rows_only"]) or True)
    graph = types.SimpleNamespace(kernels=_side(sim), ep=B._peer_ep(), seat=2, max_rows=ROWS)
    peer = types.SimpleNamespace(exchange=types.SimpleNamespace(window=types.SimpleNamespace(is_cuda=True)))
    rows = _rows(graph.kernels)
    for told in (None, rows, SR.PartnerRows(graph.kernels.lib, 0, rank=3, seat=2, device="cpu"), SR.PartnerRows(graph.kernels.lib, SR.PUT, rank=3, seat=1, device="cpu")):
        monkeypatch.setattr(SR, "_PARTNER", told)
        assert A.arm_for(graph, peer, rank=3, device="cpu")
    assert asked == [None, rows, None, None]
