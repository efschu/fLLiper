# SPDX-License-Identifier: Apache-2.0
"""USER-RESERVE: what another program takes of the memory the user keeps free for it costs the server nothing; what it takes beyond that, as much as it is."""
from __future__ import annotations

import json
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt.managers import corridor_guard as CG  # noqa: E402
from flliper.srt.registry import others as O  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
MIB = 1 << 20
CARD = "GPU-1"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    O.forget()
    monkeypatch.setitem(CF._USER_RESERVE, "bytes", 0)
    yield
    O.forget()


def _held(monkeypatch, mib):
    monkeypatch.setattr(O, "held", lambda uuid=None, reserve=0: mib * MIB)


@pytest.mark.parametrize("total,line,reserve,own", [(32607, 400, 640, 20000), (20480, 400, 1500, 12000)])
@pytest.mark.parametrize("game", [0, 300, 640, 1500, 1501, 4000])
def test_the_server_gives_way_for_what_is_above_the_reserve_alone(monkeypatch, total, line, reserve, own, game):
    """``free - line - reserve`` = what the server may still take, with free as the driver says it. MUTANT (the whole reserve beside the game): a game within the reserve costs the server its whole size."""
    _held(monkeypatch, game)
    CF.set_user_reserve_mib(reserve)
    may = (total - own - game) - line - CF.user_reserve_bytes() // MIB
    assert may == total - own - line - max(reserve, game), "the larger of the two is gone, never their sum"


def test_nobody_is_asked_where_nothing_is_reserved(monkeypatch):
    monkeypatch.setattr(O, "held", lambda *a: pytest.fail("asked"))
    assert CF.user_reserve_bytes() == 0 and O.left(0) == 0 and CG.user_reserve_left_by_card() == {}


def _driver(rows, used):
    return lambda uuid: ([(pid, None if mib is None else mib * MIB, who) for pid, mib, who in rows], None if used is None else used * MIB)


def test_ours_are_those_of_the_same_container():
    """This process, and a worker of the same container (the vision's, another group's). A game that draws is another program, and so is another server's container."""
    groups = {"self": "0::/\n", 11: "0::/\n", 12: "0::/../user.slice\n", 13: "0::/../docker-ab.scope\n"}
    us = os.getpid()

    def ask(*rows, used=None):
        return O.look(CARD, _driver(rows, used), groups.get)

    assert ask((us, 9000, "flliper"), (11, 700, "flliper"), (12, 500, "game, draws"), (13, 300, "other"), used=10600) == (900 * MIB, 800 * MIB, "game, draws (pid 12)")
    assert ask((us, 9000, "flliper"), used=9150) == (150 * MIB, 0, "") and ask((us, 9000, "flliper")) == (0, 0, "")
    assert ask((us, 9000, "flliper"), used=9900) == (900 * MIB, 0, ""), "the driver names no stranger to a container: in use it is all the same"
    assert ask((11, 700, "flliper"), (12, 500, "game, draws"))[1] == 500 * MIB, "a front has no memory on the card itself, its groups are named"
    assert ask((us, 9000, "x"), (12, None, "game, draws"), used=9800)[:2] == (800 * MIB, 0), "(it is named, its bytes are not)"
    assert ask((12, 500, "game, draws")) is None and ask(used=300) is None, "nobody of ours is named: nobody can tell"


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("rest", [14, 180, 304])
def test_the_drivers_own_rest_is_no_program_and_a_programs_memory_is_its_own(named, rest):
    """MUTANT (all that is in use beside ours is somebody's): 180 MiB of the reserve would be the server's, though nobody is there."""
    game, own = [0], [rest]
    w = O.Watch(CARD, lambda uuid: ((own[0] + game[0]) * MIB, game[0] * MIB if named else 0, ""), lambda: 0.0)
    for _ in range(3):
        w.step()
        assert w.held == 0
    game[0] = 640
    w.step()
    assert w.held == 0, "one look alone may stand between two of the server's own mappings"
    w.step()
    assert w.held == 640 * MIB, "all of it, not less the driver's rest"
    own[0] += 40                                                                   # (the rest grows while it is there)
    w.step(), w.step()
    assert 640 * MIB <= w.held <= 680 * MIB
    game[0] = 0
    w.step()
    assert w.held == 0


def test_who_cannot_tell_keeps_the_whole_reserve_and_says_so_once(caplog):
    now = [0.0]
    w = O.Watch(CARD, lambda uuid: None, lambda: now[0])
    w.reserve = MIB
    for now[0] in (0.0, 30.0, 61.0, 90.0):
        assert w.step() == O.UNKNOWN_S and w.held == 0
    assert sum("--pid host" in r.getMessage() for r in caplog.records) == 1

    def broken(uuid):
        raise RuntimeError("no driver")

    w = O.Watch(CARD, broken, lambda: now[0])
    w.reserve = MIB
    now[0] += 100
    w.step()
    assert w.held == 0 and "no driver" in caplog.records[-1].getMessage()


def test_a_moment_without_our_name_changes_nothing():
    now, got = [0.0], [(900 * MIB, 900 * MIB, "")]
    w = O.Watch(CARD, lambda uuid: got[0], lambda: now[0])
    w.reserve = MIB
    w.step(), w.step()
    got[0], now[0] = None, 2.0
    assert w.step() == O.EVERY_S and w.held == 896 * MIB
    now[0] = 2.0 + O.KEEP_S
    assert w.step() == O.UNKNOWN_S and w.held == 0, "for good: nobody can tell"


def test_what_is_held_follows_the_program_and_is_said(caplog):
    game, now = [0], [0.0]
    w = O.Watch(CARD, lambda uuid: (game[0] * MIB, game[0] * MIB, "game, draws (pid 12)" if game[0] else ""), lambda: now[0])
    w.reserve = 640 * MIB
    with caplog.at_level("INFO"):
        for now[0], game[0], held in ((1, 0, 0), (2, 20, 0), (3, 500, 0), (4, 505, 480), (14, 2000, 480), (15, 2000, 1984), (30, 0, 0)):
            assert w.step() == (O.CONFIRM_S if game[0] // 32 * 32 > held else O.EVERY_S) and w.held == held * MIB, "(in steps, rounded down: what is left of the reserve is never too little)"
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 3 and "480 MiB" in said[0] and "of the reserve of 640 MiB 160 stay free" in said[0] and "makes room for 1344 MiB above it" in said[1] and "hold 0 MiB" in said[2]


def test_without_a_reserve_nobody_looks_until_somebody_asks():
    """MUTANT (a look five times a second for everybody): a server without a reserve, on a card of its own, would ask the driver for nothing all day."""
    game = [0]
    w = O.Watch(CARD, lambda uuid: ((100 + game[0]) * MIB, 0, ""), lambda: 0.0)
    assert w.step() is None and w.held == 0
    game[0] = 2000
    assert w.step() == O.CONFIRM_S and w.held == 0 and w.step() == O.KNOWN_S and w.held == 1984 * MIB, "asked: two looks, and then it is watched"
    game[0] = 0
    assert w.step() is None and w.held == 0, "it has gone, and the thread sleeps again"


def test_a_nudge_wakes_the_thread_and_what_is_known_is_read_without_asking(monkeypatch):
    import time

    game, looks = [0], []
    monkeypatch.setattr(O, "look", None)
    real = O.Watch
    monkeypatch.setattr(O, "Watch", lambda uuid: real(uuid, lambda u: looks.append(1) or ((100 + game[0]) * MIB, 0, "")))
    monkeypatch.setitem(O._OWN, "uuid", CARD)
    assert O.known() == 0 and not looks
    O.nudge()
    time.sleep(0.2)
    n = len(looks)
    time.sleep(0.3)
    assert len(looks) == n >= 1 and O.known() == 0
    game[0] = 3000
    O.nudge()
    t = time.monotonic()
    while O.known() == 0 and time.monotonic() - t < 5.0:
        time.sleep(0.01)
    assert O.known() == 2976 * MIB
    game[0] = 0                                                                    # (the thread goes to sleep again)


def test_the_first_question_looks_itself_and_one_thread_a_card_goes_on(monkeypatch):
    made = []
    monkeypatch.setattr(O, "Watch", lambda uuid: made.append(uuid) or types.SimpleNamespace(held=96 * MIB, reserve=0, step=lambda: 0.2, run=lambda: None, wake=__import__('threading').Event()))
    assert O.left(640 * MIB, CARD) == 544 * MIB and O.left(64 * MIB, CARD) == 0 and O.held(CARD) == 96 * MIB and made == [CARD]
    from flliper.srt.registry import nvml as N

    card, now = [None], [0.0]
    monkeypatch.setattr(N, "current_device_uuid", lambda: card[0]), monkeypatch.setattr(O.time, "monotonic", lambda: now[0])
    assert O.left(640 * MIB) == 640 * MIB, "a process without a card"
    card[0], now[0] = CARD, O.AGAIN_S + 0.1
    assert O.left(640 * MIB) == 544 * MIB, "asked too early once: it is not off for good"


def test_the_27b_reads_what_is_left_of_it_against_the_free_bytes_and_all_of_it_for_a_plan(monkeypatch):
    monkeypatch.setenv(CG.USER_RESERVE_ENV, json.dumps({CARD: 1000, "GPU-2": 0}))
    monkeypatch.setattr(O, "held", lambda uuid=None, reserve=0: (300 if uuid == CARD else 50) * MIB)
    assert CG.user_reserve_by_card() == {CARD: 1000, "GPU-2": 0} and CG.user_reserve_left_by_card() == {CARD: 700, "GPU-2": 0}
    from flliper.srt.pdflip import front, wake_room

    assert front._reserve_by_card()[CARD] == 700
    assert wake_room.keep(types.SimpleNamespace(_pdflip_card_uuid=lambda: CARD)) == 700 * MIB


def test_the_books_line_goes_by_the_drivers_free_bytes_and_its_sums_do_not(monkeypatch):
    from flliper.srt import formhp_vram_ledger as L

    b = types.SimpleNamespace(user_reserve_mib=640, runtime_line_mib=lambda peak: 1140 + int(peak))
    led = types.SimpleNamespace(booking=b, line_peak_posts_mib=lambda: 10.0)
    for game, line in ((0, 1150), (320, 830), (2000, 510)):
        _held(monkeypatch, game)
        assert L.CardLedger.runtime_line_mib(led) == line
    import inspect

    assert "others" not in inspect.getsource(L.CardLedger.hard_room_mib)


@pytest.mark.parametrize("game,taken", [(0, 0), (300, 300), (1500, 1500), (4000, 1500)])
def test_the_first_process_goes_by_what_is_left_on_a_partners_card_too(monkeypatch, game, taken):
    """Who decides about a 3080 is the 5090's process: it reads the card's free memory itself, so it takes what others hold there off the reserve itself. MUTANT (the whole reserve): a request for room is
    refused beside a game that sits within it."""
    from flliper.srt import formhp_peer_vram as PV
    from flliper.srt import formhp_vram_haus as VH
    from flliper.srt import formhp_vram_ledger as L

    asked = []
    monkeypatch.setattr(O, "held", lambda uuid=None, reserve=0: asked.append(uuid) or game * MIB)
    monkeypatch.setattr(PV, "_UUIDS", {int(PV.hash_uuid("GPU-3080")): "GPU-3080"})
    monkeypatch.setattr(PV, "view", lambda card: {"uuid_h": PV.hash_uuid("GPU-3080")} if card == 1 else {"uuid_h": 0.0})
    cards = [types.SimpleNamespace(user_reserve_mib=r, total_mib=20480, floor_mib=r + 400) for r in (0, 1500, 1500)]
    monkeypatch.setattr(L, "plan", lambda: types.SimpleNamespace(cards=cards))
    assert PV.reserve_taken_mib(1, 1500) == taken and PV.reserve_taken_mib(2, 1500) == 0.0, "(a V100: this driver does not see it, the whole reserve stays)"
    _t, plan, hard, _s = VH._peer_lines(1)
    assert VH._peer_lines_now(1, PV) == {"plan_line_mib": plan - taken, "hard_floor_mib": hard - taken} and hard - taken >= 400
    assert VH._peer_lines_now(0, PV) == {}, "no reserve: the lines stand as they were armed"
    house = types.SimpleNamespace()
    boss = next(c for c in vars(VH).values() if isinstance(c, type) and "_card_reserve_mib" in vars(c))
    assert boss._card_reserve_mib(house, 1) == 1500 - taken and boss._card_reserve_mib(house, 2) == 1500 and boss._card_reserve_mib(house, 0) == 0.0
    assert set(asked) == {"GPU-3080"}


@pytest.mark.parametrize("asked,game,short,want", [(2048, 0, 300, "RESERVE_MIB=1748 instead of 2048"), (2048, 1000, 300, "RESERVE_MIB=1748 instead of 2048"), (2048, 1900, 300, None), (0, 0, 300, None),
                                                   (0, 5000, 300, None)])
def test_who_is_refused_is_told_the_figure_that_was_set(monkeypatch, asked, game, short, want):
    """MUTANT (what is left of the reserve is named): 748 instead of 1048, a figure nobody has ever set."""
    from flliper.srt import formhp_vram_rest as VR

    monkeypatch.setattr(O, "held", lambda uuid=None, reserve=0: game * MIB), monkeypatch.setattr(O, "known", lambda uuid=None: game * MIB)
    CF.set_user_reserve_mib(asked)
    text = VR.no_room(60000, short, VR.user_reserve_mib())
    assert f"{short} MiB are missing" in text and ("instead of" in text) == (want is not None) and (want is None or want in text)
    assert (f"what other programs hold of the card now ({game} MiB)" in text) == (game > 0) and "a shorter conversation" in text


def test_whoever_nudges_first_waits_for_nothing(monkeypatch):
    """It is the scheduler's thread, in the middle of an answer. MUTANT (the first look is the asker's): he stands for NVML to be loaded and asked."""
    import threading
    import time

    go, asked = threading.Event(), []

    def slow(uuid):
        asked.append(threading.current_thread().name)
        go.wait(5.0)
        return 0, 0, ""

    real = O.Watch
    monkeypatch.setattr(O, "Watch", lambda uuid: real(uuid, slow)), monkeypatch.setitem(O._OWN, "uuid", CARD)
    t = time.monotonic()
    O.nudge(), O.nudge()
    assert time.monotonic() - t < 1.0 and threading.current_thread().name not in asked
    go.set()
    while not O._WATCH and time.monotonic() - t < 5.0:
        time.sleep(0.01)
    assert O._WATCH and asked[0] == "user-reserve-first" and asked.count("user-reserve-first") == 1, "one of the two askers' looks, not both"


def test_nvml_is_opened_once(monkeypatch):
    """MUTANT (opened at every look): its opening reads the environment, five times a second, beside threads that change it -- a test process ended there with a segmentation fault."""
    from flliper.srt.registry import nvml as N

    opened, us = [], os.getpid()
    proc = types.SimpleNamespace(pid=us, usedGpuMemory=9000 * MIB)
    nv = types.SimpleNamespace(nvmlInit=lambda: opened.append(1), nvmlShutdown=lambda: pytest.fail("closed"), nvmlDeviceGetHandleByUUID=lambda uuid: uuid, nvmlDeviceGetComputeRunningProcesses_v3=lambda h: [proc],
                               nvmlDeviceGetGraphicsRunningProcesses_v3=lambda h: [types.SimpleNamespace(pid=1, usedGpuMemory=700 * MIB)])
    monkeypatch.setattr(O, "_NVML", {"nv": None, "cards": {}}), monkeypatch.setattr(N, "_pynvml", lambda: nv)
    monkeypatch.setattr(N, "_memory_fields", lambda nv, card: types.SimpleNamespace(tenant_used_bytes=9800 * MIB))
    monkeypatch.setattr(O, "_cgroup", lambda pid: str(pid))
    assert [O.look(CARD, group=lambda pid: str(pid)) for _ in range(5)] == [(800 * MIB, 700 * MIB, "draws (pid 1)")] * 5 and opened == [1]


def test_a_program_that_is_loading_and_one_that_moves_about():
    """MUTANT (every rise is growth): a game that takes and gives back 200 MiB all the time keeps half a gigabyte of the card empty for ever."""
    now, game = [0.0], [0]
    w = O.Watch(CARD, lambda uuid: (game[0] * MIB, game[0] * MIB, ""), lambda: now[0])
    w.reserve = MIB
    O._WATCH[CARD] = w
    grows = lambda: O.growing(30.0, CARD)  # noqa: E731

    def holds(mib, after=1.0):
        now[0], game[0] = now[0] + after, mib
        w.step(), w.step()

    holds(0)
    assert not grows()
    for mib in (1000, 1128, 1256):
        holds(mib)
        assert grows()
    for i in range(40):
        holds(1056 if i % 2 else 1256)
    assert not grows(), "it goes up and down, and holds no more than it did"
    holds(1400)
    assert grows()
    now[0] += 31.0
    assert not grows()
    holds(0), holds(1000)
    assert grows(), "the next one, or the same one again"


@pytest.mark.parametrize("asked,held,grows,want", [(2000, 1900, True, 0.0), (2000, 2000, True, 0.0), (2000, 2100, True, 512.0), (2000, 2100, False, 0.0), (0, 900, True, 0.0), (0, 0, True, 0.0)])
def test_room_for_the_next_piece_is_kept_beyond_the_users_part_alone(monkeypatch, asked, held, grows, want):
    """MUTANT (asked without a reserve as well): beside a program that comes and goes 512 MiB stay free for good, and nobody had set any aside."""
    from flliper.srt import formhp_vram_rest as VR

    monkeypatch.setattr(O, "held", lambda uuid=None, reserve=0: held * MIB), monkeypatch.setattr(O, "known", lambda uuid=None: held * MIB), monkeypatch.setattr(O, "growing", lambda s, uuid=None: grows)
    CF.set_user_reserve_mib(asked)
    assert VR.ahead_mib() == want


def test_a_picture_that_is_refused_names_the_figure_that_was_set_too(monkeypatch):
    from flliper.srt.pdflip import vision_rank_runner as V

    monkeypatch.setattr(O, "held", lambda uuid=None, reserve=0: 1000 * MIB)
    CF.set_user_reserve_mib(2048)
    text = V.what_helps(4000 * MIB, 300 * MIB, 1048.0, 4_000_000)
    assert "300 MiB are missing" in text and "RESERVE_MIB=1748 instead of 2048" in text

