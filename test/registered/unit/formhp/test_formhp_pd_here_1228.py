# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, a partner card's side in its process: what is rehearsed in front of its first waiting round and when a part may begin (formhp_pd_here), a round that finds its rows still with a late part
(formhp_lent_stage), and the real partner loops beside a part. On a card a call that waits for the card to be idle waits for the round that waits on it: here a kernel that comes back when none does."""
import logging
import os
import threading
import time
import types

import pytest
import torch
from test_formhp_lent_stage_1225 import _card, _own, ckpt  # noqa: F401
from test_formhp_pd_help_1228 import Cards, adds, cards_of, piece
from test_formhp_peer_ring_line_1225 import one_pass, world  # noqa: F401
from test_formhp_prompt_split_1227 import hyt, kit, rig_factory  # noqa: F401

from flliper.srt import formhp_pd_help as H
from flliper.srt import formhp_pd_here as HR
from flliper.srt import formhp_peer_warm as PW
from flliper.srt import formhp_peerwake
from flliper.srt import formhp_vram_ledger as ledger
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_pd_supply import CARD, OWN, RAM, Supply
from flliper.srt.layers.moe import formhp_lent_stage as LS

HID, INTER, FIRST, LENT, BLOCKS = 32, 48, 40, 9, (3, 7)


def test_a_round_waits_for_the_rows_of_a_late_part(world):  # noqa: F811
    """The host's board says a full ring: a round that staged in the free memory instead ran out of it (start 54, 198 MiB with 115 free)."""
    ex, st, _mods, _ctl = _card(world)
    plain, _none, _m, _c = _card(world, tails={})
    assert st.take() == "" and st.take() != ""
    threading.Timer(0.3, st.give).start()
    t0 = time.monotonic()
    a, b = one_pass(ex, 3)[0], one_pass(plain, 3)[0]
    assert time.monotonic() - t0 >= 0.25 and st.n == {"rounds": 1, "small": 0, "held": 0, "guard": 0} and all(torch.equal(x, y) for x, y in zip(a, b))
    assert not st.taken and st.take() == ""


def test_a_card_that_is_out_of_the_rounds_gives_nobody_its_rows(world, monkeypatch):  # noqa: F811
    """A part that begins late, on its own thread. MUTANT (it is not asked): the card has just said that nobody has them."""
    from flliper.srt.layers.moe import formhp_card_out as CO

    _ex, st, _mods, _ctl = _card(world)
    monkeypatch.setattr(CO, "_PARKED", threading.Event())
    CO._PARKED.set()
    assert st.take() == "the card is out of the rounds" and not st.taken
    CO._PARKED.clear()
    assert st.take() == "" and st.taken


def test_a_part_that_never_leaves_holds_no_round_up_for_good(world, monkeypatch, caplog):  # noqa: F811
    ex, st, _mods, _ctl = _card(world)
    monkeypatch.setattr(LS, "GIVEN_S", 0.2)
    assert st.take() == ""
    with caplog.at_level(logging.INFO):
        one_pass(ex, 3)
    assert st.n["small"] == 1 and st.n["rounds"] == 0 and any("GUARD" in r.getMessage() and "a wide piece of the host's card has them" in r.getMessage() for r in caplog.records)


# ---- the rehearsal
class Kernel:
    """In the place of ``formhp_pd_exl3.Together``: the toy's sums, and what the real one asks of its places."""

    made = []

    def __init__(self, device, hidden, inter, shards=2):
        self.size, self.log, self.fails = (hidden, inter), [], ""
        Kernel.made.append(self)

    def know(self, block):
        self.log.append(("know", block.layer))

    def open_in(self, runs):
        self.log.append(("open", [int(r.numel()) for r in runs]))

    def close(self):
        self.log.append(("close",))

    def settle(self):
        self.log.append(("settle",))

    def __call__(self, out, x, block, where, lanes):
        self.log.append(("compute", block.layer, [s for _e, s in where], int(lanes.ids.numel()), sum(lanes.count), x.shape))
        if Kernel.fails:
            raise RuntimeError(Kernel.fails)
        for e, s in where:
            rows, k = (lanes.ids == e).nonzero(as_tuple=True)
            out.index_add_(0, rows, x[rows].float() * block.scale[s] * lanes.weights[rows, k, None].float())


@pytest.fixture
def card(monkeypatch):
    """A partner card's process at its boot: a stage over lent rows, an arena, books that are asked."""
    booked, taken = [], []
    run = lambda n: torch.full((n,), 85, dtype=torch.uint8)   # noqa: E731
    areas = [LS.Area(l, FIRST, LENT, run(2 * 4096 * HID), run(5000), {}) for l in BLOCKS]
    blocks = {l: types.SimpleNamespace(layer=l, w2=torch.zeros((FIRST + LENT, INTER // 16, HID // 16, 40), dtype=torch.int16), scale=torch.ones(FIRST + LENT)) for l in (*BLOCKS, 9)}
    stage = types.SimpleNamespace(areas=areas, data=types.SimpleNamespace(arenas=types.SimpleNamespace(blocks=blocks)), why="",
                                  take=lambda s=None: stage.why or taken.append("in") or "", give=lambda s=None: taken.append("out"))
    monkeypatch.setattr(LS, "HERE", {"stage": stage}), monkeypatch.setattr(HR, "_HERE", {"wanted": True, "why": "not rehearsed", "stream": None}), monkeypatch.setattr(HR, "_PARTS", {})
    monkeypatch.setattr(ledger, "hold", lambda name, mib, **k: booked.append(mib))
    monkeypatch.setattr("flliper.srt.formhp_pd_exl3.Together", Kernel)
    Kernel.made, Kernel.fails = [], ""
    x = types.SimpleNamespace(stage=stage, taken=taken, booked=booked, blocks=blocks, idle=False, graph=types.SimpleNamespace(_cpp_round=(7, 1, True)))
    x.wake = types.SimpleNamespace(idle_signalled=lambda: x.idle)
    monkeypatch.setattr(formhp_peerwake, "peer_wake", lambda: x.wake), monkeypatch.setattr(fw, "get_formhp_peer_runtime", lambda: types.SimpleNamespace(graph=x.graph))
    return x


def test_the_whole_part_is_run_once_for_nobody(card):
    assert HR.rehearse() == "" == HR._HERE["why"]
    k, = Kernel.made
    said = [x[0] for x in k.log]
    assert k.size == (HID, INTER) and said == ["open", "know", "compute", "settle", "close"] and card.taken == ["in", "out"]
    _c, layer, slots, lanes, counted, shape = k.log[2]
    assert layer == BLOCKS[0] and slots == list(range(32)) and max(slots) < FIRST                # (experts of its own, none of the rows it stages in)
    assert lanes == counted > 4096 and shape == (2048, HID)                                      # (torch sorts fewer keys another way)
    assert len(card.booked) == 2 and card.booked[0] >= 20 and card.booked[1] == 0
    assert not bool(card.stage.areas[0].w13[: 2 * 2048 * HID].any())


@pytest.mark.parametrize("what", ["nobody asked", "no lent rows", "experts live there", "the kernel fails", "no room"])
def test_a_card_that_was_not_rehearsed_takes_no_part(card, monkeypatch, tmp_path, what):
    if what == "nobody asked":
        HR._HERE["wanted"] = False
    if what == "no lent rows":
        LS.HERE["stage"] = None
    if what == "experts live there":
        card.stage.why = "4 experts live there"
    if what == "the kernel fails":
        Kernel.fails = "no such launch"
    if what == "no room":
        monkeypatch.setattr(ledger, "hold", lambda name, mib, **k: (_ for _ in ()).throw(RuntimeError("over the free memory")) if mib else None)
    why = HR.rehearse()
    assert (why is None) == (what == "nobody asked") and HR._HERE["why"] and card.taken in ([], ["in", "out"])
    lanes = str(tmp_path / "lanes")
    dims = (2, 3, 8, 64, 2)
    with open(HR.help_path(lanes), "wb") as f:
        f.write(b"\0" * H.Shared.nbytes(*dims))
    host = H.Shared(torch.from_file(HR.help_path(lanes), shared=True, size=os.path.getsize(HR.help_path(lanes)), dtype=torch.uint8), dims)
    host.head[H.HIDDEN], host.head[H.SEATS: H.SEATS + 2] = HID, (2, 5)
    ld = types.SimpleNamespace(loader=types.SimpleNamespace(seat=5), data=card.stage.data)
    assert HR.open_part(ld, lanes) is None and HR.open_part(ld, lanes) is None
    assert host.words[1][H.THERE] == 1 and host.words[1][H.STATE] == -1 and host.said(1) and host.words[0][H.THERE] == 0
    assert {"no lent rows": "no lent rows", "experts live there": "live there", "the kernel fails": "no such launch", "no room": "over the free memory"}.get(what, "not rehearsed") in host.said(1)


def test_a_v100_is_not_asked(card, monkeypatch, caplog):
    """Start 55: it was, and said "KeyError: 3" (its arena has other blocks), which looked like a fault."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: {0: (7, 0), 1: (8, 6)}[torch.device(d).index])
    with caplog.at_level(logging.INFO):
        HR.wanted("cuda:0")
        assert HR.rehearse() is None and not caplog.records and not Kernel.made
        HR.wanted("cuda:1")
        assert HR.rehearse() == ""


@pytest.mark.parametrize("what", ["the word comes and the round leaves", "no word", "no wake", "the round stays"])
def test_a_part_begins_when_no_round_waits_on_the_card(card, tmp_path, what):
    """The host's word that no round comes, and the card's own round off it: both a moment after the piece has begun. Otherwise the card says so, and is not asked again."""
    assert HR.rehearse() == ""                                                                  # (at the boot no round waits yet: nobody asks)
    lanes, dims = str(tmp_path / "lanes"), (1, 10, 8, 64, 2)
    with open(HR.help_path(lanes), "wb") as f:
        f.write(b"\0" * H.Shared.nbytes(*dims))
    host = H.Shared(torch.from_file(HR.help_path(lanes), shared=True, size=os.path.getsize(HR.help_path(lanes)), dtype=torch.uint8), dims)
    host.head[H.HIDDEN], host.head[H.SEATS] = HID, 5
    part = HR.open_part(types.SimpleNamespace(loader=types.SimpleNamespace(seat=5), data=card.stage.data), lanes)
    a, b = card.stage.areas

    def rest(on):
        if on and what != "no word":
            threading.Timer(0.05, lambda: setattr(card, "idle", True)).start()
        if on and what.startswith("the word"):
            threading.Timer(0.1, lambda: setattr(card.graph, "_cpp_round", None)).start()
        if not on:
            card.idle = False

    if what == "no wake":
        card.wake = None
    x = int(a.w13.data_ptr())                                                                   # (nothing is copied here: the routing's place is behind the rows it belongs to, as formhp_pd_home lays it)
    help = H.Help(host, H.Wire({0: x}, {0: x + 2 * 64 * HID}, {0: int(b.w13.data_ptr())}, lambda *_a: None), [5], HID, rest=rest)
    t0 = time.monotonic()
    try:
        if what.startswith("the word"):
            assert help.begin([0, 64]) == [5] and part.inside and card.taken == ["in", "out", "in"] and time.monotonic() - t0 >= 0.09
            help.holds(0, [[[]]] * 10)
            help.end()
            assert not help.off and card.taken == ["in", "out"] * 2 and card.booked[-1] == 0 and not card.idle
        else:
            assert help.begin([0, 64]) == [] and not help.owed and time.monotonic() - t0 < 1.0 and card.taken == ["in", "out"] and not part.inside
            assert "next round waits on it" in help.off and ("does not reach it" in help.off) == (what != "the round stays") and help.begin([0, 64]) == []
    finally:
        part.stop = True


def test_the_boots_warm_round_rehearses_it(card, monkeypatch, caplog):
    monkeypatch.setattr(PW, "_device_index", lambda _d: 0), monkeypatch.setattr(torch.cuda, "is_available", lambda: True), monkeypatch.setattr(PW, "wait_swap_engine", lambda *_a: "ready")
    monkeypatch.setattr(PW, "torch_ops", lambda _d: ["bytes"]), monkeypatch.setattr(torch.cuda, "device", lambda _d: PW._Null()), monkeypatch.setattr(PW, "_free_mib", lambda _d: 500.0)
    with caplog.at_level(logging.INFO):
        assert PW.warm_first_launches()["wide"] == "" and card.taken == ["in", "out"]
        Kernel.fails = "no such launch"
        st = PW.warm_first_launches()
    assert "no such launch" in st["wide"] and st["state"] == "warm" and st["ops"] == ["bytes", "wide_piece:FAILED"]
    HR._HERE["wanted"] = False
    assert PW.warm_first_launches()["wide"] is None


# ---- the real loops
@pytest.mark.parametrize("rests", [True, False])
def test_the_partners_loops_beside_a_part(rig_factory, monkeypatch, rests):  # noqa: F811
    """The partner cards' real loops wait for their next round while their parts compute for a wide piece, and a part's kernels come back only when no round waits on their card: when the host has said that none
    comes, or when it has come. Told so, both compute at once, and the next round is served as ever. Not told (the stand-still of starts 54 and 55), the host hears nothing, gives the piece up in time and sends
    the round, whose sums are right, and the parts leave their places."""
    monkeypatch.setattr(H, "ANSWER_S", 0.6), monkeypatch.setattr(H, "LEAVE_S", 0.2)
    rig, _calls = hyt._hyb_rig(rig_factory, True)
    rig.host.prefillclock.emit = lambda line: None
    toy, serves, resting = Cards(3, 12, 4, ways=(OWN, RAM, CARD)), {}, threading.Event()
    for c, peer in enumerate(rig.peers.values()):
        serves[c] = threading.Event()

        def rest(blocks, _c=c, _real=peer._serve_rest):                                          # (``serve_round`` waits for the request, this serves the round)
            serves[_c].set()
            got = _real(blocks)
            serves[_c].clear()
            return got

        monkeypatch.setattr(peer, "_serve_rest", rest)
    rig.forward(12)                                                                             # (from here on both loops wait for the next one)
    until = time.monotonic() + 5
    while any(e.is_set() for e in serves.values()):
        assert time.monotonic() < until
        time.sleep(1e-3)

    def kernel(out, x, block, where, lanes):
        c, t0 = int(threading.current_thread().name[-1]), time.monotonic()
        while not serves[c].is_set() and not resting.is_set():
            assert time.monotonic() - t0 < 20
            time.sleep(1e-4)
        adds(out, x, block, where, lanes)

    help, parts, told = cards_of(toy, 3, 12, 3, kernel=kernel, rest=lambda on: rests and (resting.set if on else resting.clear)())
    toy.open_ring(8)
    sup = Supply(toy, toy.kernel, lambda _b: 12, 8, 4, help=help)
    try:
        if rests:
            assert max(piece(toy, sup, 3, 100, 3)) < 2e-3 and not help.owed and not help.off and not resting.is_set()
        else:
            t0 = time.monotonic()
            with pytest.raises(H.HelpFailed, match="has not answered"):
                piece(toy, sup, 3, 100, 3)
            assert help.owed and time.monotonic() - t0 < 2 and any(p.inside for p in parts) and not any(e.is_set() for e in serves.values())
        rig.forward(12)                                                                         # (its sums are held against the reference)
        until = time.monotonic() + 5
        while any(p.inside for p in parts):
            assert time.monotonic() < until
            time.sleep(1e-3)
        assert all(t == ["in", "out"] for t in told.values())
        rig.forward(20)
        rig.close()
    finally:
        resting.set()
        help.close()


@pytest.mark.parametrize("how", ["off", "beside"])
def test_the_card_tests_partner_on_the_cpu(monkeypatch, tmp_path, how):
    """The process test_formhp_pd_card_1228 starts on a card, up to its waiting round, here with sums of its own: a slip in it shows before a card is asked."""
    import test_formhp_pd_card_1228 as C

    from flliper.srt.expfmt import entry
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as G

    class Sums(Kernel):
        ext = types.SimpleNamespace(launch=lambda *a: None)

        def __call__(self, out, x, block, where, lanes):
            self.ext.launch(), self.ext.launch()
            for e, s in where:
                rows, k = (lanes.ids == e).nonzero(as_tuple=True)
                out.index_add_(0, rows, x[rows].float() * (s + 1) * lanes.weights[rows, k, None].float())

    path, heard = tmp_path / "word", []
    path.write_bytes(b"\0" * 4096)
    monkeypatch.setattr(Kernel, "know", lambda self, block: None), monkeypatch.setattr(Kernel, "made", [])
    monkeypatch.setattr("flliper.srt.formhp_pd_exl3.Together", Sums), monkeypatch.setattr(HR, "_HERE", dict(HR._HERE)), monkeypatch.setattr(LS, "HERE", {"stage": None})
    monkeypatch.setattr(entry, "current_kind", entry.current_kind)
    monkeypatch.setattr(G, "masked_moe", lambda x, _b, ids, w, out_fp32: x.float() * ((ids + 1).clamp_min(0) * w.float()).sum(1, keepdim=True))

    def send(what):
        heard.append(what)
        if what[0] == "computed":
            assert what[2] == (how == "off")
        if what[0] == {"off": "stands", "beside": "computed"}[how]:
            path.write_bytes(b"\1" + b"\0" * 4095)

    C.partner(types.SimpleNamespace(send=send), str(path), how, None, n=2048)
    assert [w[0] for w in heard] == ["stands", "calls", "back", "calls", "back", "computed", "off by"], heard[-1]
    assert heard[3] == ("calls", 2, "launch") and (how == "beside" or path.read_bytes()[4] in (0, 2))
    assert heard[0][2] is False and heard[-1][1] < 1e-2 and HR._HERE["why"] == ""
