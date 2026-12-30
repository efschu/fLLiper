# SPDX-License-Identifier: Apache-2.0
"""formhp-se5-1108: the shared device-ordered hand-over chain (formhp_devorder) and the shared op vocabulary (formhp_drvprog).

CPU path of the chain (the "stream" is the calling thread): WAIT -> LAND -> CREDIT in this order, a late writer, the timeout, the
not-available path. The CUDA path (stream waits, the watchdog's release, arrivals on the card) is a boot / smoke measurement."""

import threading
import time

import pytest
import torch

from flliper.srt import formhp_devorder as D
from flliper.srt import formhp_drvprog as G
from flliper.srt.layers.moe import formhp_pfcpp as P


@pytest.fixture(scope="module", autouse=True)
def _cpu_lib():
    P.prepare(("cpu",), wait=True)
    if not P.se5_available("cpu"):
        pytest.skip(f"cpu stream ops unavailable: {P._FAILED.get('cpu')}")


def _window(nbytes=64):
    return torch.zeros(nbytes, dtype=torch.uint8)


def _u32(word):
    return int(word.view[0].item()) & 0xFFFFFFFF


def test_link_runs_wait_land_credit_in_order():
    win = _window()
    flag, cred = D.Word.of(win, 0), D.Word.of(win, 4)
    flag.view[0] = 7
    order = []

    def land():
        order.append(("land", _u32(cred)))

    ch = D.DevOrderChain(name="t")
    ch.begin()
    ln = ch.link(flag, 7, land=land, credit=(cred, 7), peer=1, label="seat0 k0")
    assert ln is not None and ln.mode == "host"
    assert order == [("land", 0)]       # the land ran before the credit
    assert _u32(cred) == 7              # the slot is handed back after it
    assert ch.modes == {"host": 1} and len(ch.links) == 1
    ch.watch()                          # CPU: nothing pending


def test_link_waits_for_a_late_writer():
    win = _window()
    flag = D.Word.of(win, 8)
    flag.view[0] = 2

    def writer():
        time.sleep(0.05)
        P.stream_write_u32(flag.addr, 3, None, device=False, kind="cpu")

    th = threading.Thread(target=writer)
    th.start()
    seen = []
    ch = D.DevOrderChain(name="t", timeout_s=5.0)
    ch.begin()
    ch.link(flag, 3, land=lambda: seen.append(_u32(flag)))
    th.join(5.0)
    assert seen == [3]


def test_link_without_credit_for_state_blocks():
    win = _window()
    flag, cred = D.Word.of(win, 0), D.Word.of(win, 4)
    flag.view[0] = 1
    ch = D.DevOrderChain(name="t")
    ch.begin()
    assert ch.link(flag, 1, land=lambda: None) is not None
    assert _u32(cred) == 0


def test_timeout_raises_and_never_lands():
    win = _window()
    flag = D.Word.of(win, 0)
    flag.view[0] = 4
    landed = []
    ch = D.DevOrderChain(name="t", timeout_s=0.05)
    ch.begin()
    with pytest.raises(D.DevOrderTimeout):
        ch.link(flag, 5, land=lambda: landed.append(1))
    assert landed == []


def test_not_available_returns_none_and_queues_nothing(monkeypatch):
    monkeypatch.setattr(D, "available", lambda kind="cuda": False)
    win = _window()
    landed = []
    ch = D.DevOrderChain(name="t")
    ch.begin()
    assert ch.link(D.Word.of(win, 0), 0, land=lambda: landed.append(1)) is None
    assert landed == [] and ch.links == []


def test_word_offset_must_be_aligned():
    with pytest.raises(ValueError):
        D.Word.of(_window(), 2)


# ----- the op vocabulary --------------------------------------------------------------------------------------------------------------
A = G.Addr


def _wavefront_window(seq0=10, slots=2, seats=(1, 2)):
    """Host card 0, one window of 2 sub-chunks to two seats: PUT on the peers' request slots, the peers PUT partials back into the host's
    inbox, the host WAIT -> ADD -> CREDIT on its inbox stream, HANDOFF to compute."""
    host, peers = [], {s: [] for s in seats}
    for k in range(slots):
        for s in seats:
            host.append(G.Op(G.OpKind.PUT, 0, "put", A(0, s, k), seq0 + k))
            peers[s].append(G.Op(G.OpKind.WAIT, s, "owner", A(0, s, k), seq0 + k))
            peers[s].append(G.Op(G.OpKind.PUT, s, "owner", A(s, 0, k), seq0 + k))
    for k in range(slots):
        for s in seats:
            host.append(G.Op(G.OpKind.WAIT, 0, "inbox", A(s, 0, k), seq0 + k))
            host.append(G.Op(G.OpKind.LAND, 0, "inbox", A(s, 0, k), seq0 + k, payload="inbox_to_device"))
            host.append(G.Op(G.OpKind.ADD, 0, "inbox", A(s, 0, k), seq0 + k))
            host.append(G.Op(G.OpKind.CREDIT, 0, "inbox", A(s, 0, k), seq0 + k))
    host.append(G.Op(G.OpKind.HANDOFF, 0, "inbox"))
    return {0: host, **peers}


def test_wavefront_window_program_is_clean():
    assert G.check_program(_wavefront_window()) == []


def test_missing_credit_is_found_mutant():
    prog = _wavefront_window()
    prog[0] = [o for o in prog[0] if not (o.kind is G.OpKind.CREDIT and o.addr == A(2, 0, 1))]
    f = G.check_program(prog)
    assert len(f) == 1 and "never credited" in f[0] and "(2, 0, 1, 'req')" in f[0]


def test_wait_nobody_puts_is_found():
    prog = _wavefront_window()
    prog[0].append(G.Op(G.OpKind.WAIT, 0, "inbox", A(1, 0, 0), 99))
    assert any("no card PUTs" in x for x in G.check_program(prog))


def test_sequence_gap_is_found():
    prog = {0: [G.Op(G.OpKind.PUT, 0, "put", A(0, 1, 0), 5), G.Op(G.OpKind.PUT, 0, "put", A(0, 1, 0), 7)]}
    assert any("must rise by 1" in x for x in G.check_program(prog))


def test_stream_self_deadlock_is_found():
    prog = {0: [G.Op(G.OpKind.WAIT, 0, "s", A(0, 0, 0), 1), G.Op(G.OpKind.PUT, 0, "s", A(0, 0, 0), 1)]}
    assert any("self-deadlock" in x for x in G.check_program(prog))
    ok = {0: [G.Op(G.OpKind.PUT, 0, "s", A(0, 0, 0), 1), G.Op(G.OpKind.WAIT, 0, "s", A(0, 0, 0), 1)]}
    assert G.check_program(ok) == []


def test_op_field_checks():
    with pytest.raises(ValueError):
        G.Op(G.OpKind.PUT, 0)                      # an exchange op without addr
    with pytest.raises(ValueError):
        G.Op(G.OpKind.WAIT_ANY, 0, words=())       # 1..8 words
    with pytest.raises(ValueError):
        G.Op(G.OpKind.DENSE, 0, layers=(3, 3))     # empty layer range
    assert G.Op("DENSE", 0, layers=(0, 4)).kind is G.OpKind.DENSE


def test_credit_callable_runs_after_the_land():
    win = _window()
    flag = D.Word.of(win, 0)
    flag.view[0] = 1
    order = []
    ch = D.DevOrderChain(name="t")
    ch.begin()
    ch.link(flag, 1, land=lambda: order.append("land"), credit=lambda: order.append("credit"))
    assert order == ["land", "credit"]


def test_region_tells_two_words_of_one_slot_apart():
    """PF2b 08.11.: o -> s request (owner window of s) and o's partial for s (sender inbox) share (sender, owner, slot) -- the region separates."""
    prog = {0: [G.Op(G.OpKind.PUT, 0, "put", A(0, 1, 0, "req"), 1), G.Op(G.OpKind.PUT, 0, "put", A(0, 1, 0, "part"), 1)]}
    assert G.check_program(prog) == []          # two words, each with its own sequence 1
    same = {0: [G.Op(G.OpKind.PUT, 0, "put", A(0, 1, 0), 1), G.Op(G.OpKind.PUT, 0, "put", A(0, 1, 0), 1)]}
    assert any("must rise by 1" in x for x in G.check_program(same))
    with pytest.raises(ValueError):
        A(0, 1, 0, "inbox")


def test_ops_round_trip_through_plain_json():
    import json

    prog = _wavefront_window()
    prog[0].append(G.Op(G.OpKind.WAIT_ANY, 0, "owner", words=(A(1, 0, 0, "part"), A(2, 0, 1, "part"))))
    prog[0].append(G.Op(G.OpKind.EXPERTS, 0, layers=(3, 4), rows=4096, rng=1))
    for card, ops in prog.items():
        text = json.dumps([G.op_to_dict(o) for o in ops])
        back = [G.op_from_dict(d) for d in json.loads(text)]
        assert back == list(ops), card
    d = G.op_to_dict(G.Op(G.OpKind.CREDIT, 0, "inbox", A(2, 0, 1, "part"), 7))
    assert d == {"kind": "CREDIT", "card": 0, "stream": "inbox", "addr": [2, 0, 1, "part"], "seq": 7}
