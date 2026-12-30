# SPDX-License-Identifier: Apache-2.0
"""A change to group D does not begin where D would not have its room on the cards any more (pdflip/front_room.py), and it begins wherever D has it, however little is left. While group P is awake there are
gigabytes free on two cards, and somebody else may take them."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_pdflip_direct_handover as H  # noqa: E402
import test_pdflip_phase_policy_h91c as C  # noqa: E402
from flliper.srt.pdflip import front as F  # noqa: E402
from flliper.srt.pdflip import front_room as R  # noqa: E402
from flliper.srt.registry import nvml  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

front = H.front                                                                # the fixture: a front whose groups answer with what is given to it
MIB = 1 << 20
#: the 27B on a 5090 and two 3080s, in MiB: what the server has to itself on each card, and what its programs hold with P awake and with D awake
HAS, HOLDS = {0: 31400, 1: 19430, 2: 19430}, {"P": {0: 28780, 1: 8550, 2: 13285}, "D": {0: 29986, 1: 18248, 2: 18464}}
D_LEAVES = {c: HAS[c] - HOLDS["D"][c] for c in HAS}                            # 1414, 1182 and 966


# -- what is missing -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_what_will_be_left_is_what_the_server_has_less_what_it_needs():
    free, own, needs = {0: 50, 1: 70, 2: 90}, {0: 100, 1: 100, 2: 100}, [{0: 120, 1: 190}, {0: 130, 1: 180}, {1: 170, 2: 1}]
    assert R.left(free, own, needs) == {0: 30, 1: 0}, "the least of what was seen, and of two readings at the least"
    assert R.left({0: 10}, {0: 100}, needs) == {0: -10}
    assert R.left({0: 5, 1: 60}, {0: 145, 1: 110}, needs) == {0: 30, 1: 0}, "what the server's own programs take or give back changes nothing"
    assert R.left(free, own, needs[:1]) == R.left({}, own, needs) == R.left(free, {}, needs) == {}, "a card nobody can say it for is not there"


def test_the_programs_of_a_card_in_one_line():
    who = [(9, 5000 << 20, "game, draws"), (7, None, "a program")]
    assert R.on_the_card(who) == "5000 MiB game, draws (pid 9), ? MiB a program (pid 7)" and R.on_the_card([]) == "the driver names nobody else"
    assert R.on_the_card((i, 1 << 20, "x") for i in range(9)).endswith("(pid 5) and 3 more")


# -- what the driver says ----------------------------------------------------------------------------------------------------------------------------------------------------------------
class Driver:
    """NVML with two cards: the first one's free bytes still move for ``moves`` readings."""

    def __init__(self, moves=0, named=True):
        self.moves, self.named, self.asked = moves, named, 0

    def __getattr__(self, name):
        if name.startswith("nvml"):
            return lambda *_a: None
        raise AttributeError(name)

    def nvmlDeviceGetCount(self):
        return 2

    def nvmlDeviceGetHandleByIndex(self, i):
        return i

    def nvmlDeviceGetHandleByUUID(self, uuid):
        return int(uuid[-1])

    def nvmlDeviceGetMemoryInfo(self, _i, version=None):
        return NS(free=1 << 30, total=32 << 30, used=31 << 30, reserved=0)

    def nvmlDeviceGetComputeRunningProcesses_v3(self, i):
        self.asked += 1
        return [] if not self.named else [NS(pid=11, usedGpuMemory=100 * MIB), NS(pid=12, usedGpuMemory=30 * MIB), NS(pid=77, usedGpuMemory=5000 * MIB)] if i == 0 else \
            [NS(pid=11, usedGpuMemory=None), NS(pid=12, usedGpuMemory=7 * MIB)]

    def nvmlDeviceGetGraphicsRunningProcesses_v3(self, _i):
        return []


def _driver(monkeypatch, **how):
    d, left = Driver(**how), [how.get("moves", 0)]

    def fields(_nvml, handle):
        left[0] -= handle == 0
        return NS(free_bytes=(1 << 30) - max(0, left[0]) * MIB if handle == 0 else 1 << 30)
    monkeypatch.setattr(nvml, "_pynvml", lambda: d)
    monkeypatch.setattr(nvml, "_memory_fields", fields)
    return d


def test_what_is_free_and_what_these_programs_hold(monkeypatch):
    _driver(monkeypatch)
    assert nvml.held_on_cards(lambda pid: pid < 20) == {0: (1 << 30, 130 * MIB), 1: (1 << 30, None)}, "one whose memory the driver does not say: nobody knows"
    assert nvml.held_on_cards(lambda pid: pid == 12) == {0: (1 << 30, 30 * MIB), 1: (1 << 30, 7 * MIB)}
    _driver(monkeypatch, named=False)
    assert nvml.held_on_cards(lambda pid: True) == {0: (1 << 30, None), 1: (1 << 30, None)}


def test_the_two_readings_of_a_card_belong_together(monkeypatch):
    d = _driver(monkeypatch, moves=4)
    assert nvml.held_on_cards(lambda pid: pid < 20)[0] == (1 << 30, 130 * MIB) and d.asked == 4 + 1, "asked again until nothing moved between them"
    d = _driver(monkeypatch, moves=1000)
    assert nvml.held_on_cards(lambda pid: pid < 20)[0][1] == 130 * MIB and d.asked == 5 + 1, "and not for ever"


def test_names_are_told_only_where_the_numbers_are_the_same(monkeypatch):
    _driver(monkeypatch)
    me = os.getpid()
    assert [x[2] for x in nvml.processes_on_uuid("GPU-0")[2]] == ["a program"] * 3
    monkeypatch.setattr(Driver, "nvmlDeviceGetComputeRunningProcesses_v3", lambda _s, _i: [NS(pid=me, usedGpuMemory=1), NS(pid=2 ** 22 + 9, usedGpuMemory=2)])
    own = open(f"/proc/{me}/comm").read().strip()
    assert nvml.processes_on_uuid("GPU-0")[2] == [(2 ** 22 + 9, 2, "a program"), (me, 1, own)] == nvml.processes_on_uuid("GPU-0", lambda pid: pid == me)[2]
    assert [x[2] for x in nvml.processes_on_uuid("GPU-0", lambda _pid: False)[2]] == ["a program"] * 2


def test_a_group_is_every_program_of_its_session():
    child = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; p = subprocess.Popen(['sleep', '60']); print(p.pid, flush=True); p.wait()"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        grandchild = int(child.stdout.readline())
        ours = F._own_programs([NS(sid=child.pid), NS(sid=0)])
        assert ours(child.pid) and ours(grandchild) and not ours(os.getpid()) and not ours(2 ** 22 + 9) and not ours(0)
        assert not F._own_programs([NS(sid=0)])(child.pid)
    finally:
        os.killpg(child.pid, 9)
        child.wait()


# -- the front ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def cards(front, monkeypatch):
    """The front on three cards. ``taken``: what somebody else holds there, in MiB; ``on_the_way``: what he takes in the middle of the next change; ``caches``: what the group that is awake holds beside its
    pools; ``readings``: how often the driver was asked for it."""
    front.taken, front.on_the_way, front.caches, front.readings = {}, [], 0, 0
    rpc = front.rpc

    async def watched(g, path, body, timeout):
        if path == "/resume_memory_occupation" and front.on_the_way:
            for card, n in front.on_the_way.pop(0).items():
                front.taken[card] = front.taken.get(card, 0) + n
        return await rpc(g, path, body, timeout)

    def seen(ours):
        front.readings += 1
        assert ours(1) is False, "the first program of all belongs to neither group"
        return {c: ((HAS[c] - front.taken.get(c, 0) - HOLDS[front.awake][c] - front.caches) * MIB, (HOLDS[front.awake][c] + front.caches) * MIB) for c in HAS}
    front.rpc = watched
    monkeypatch.setattr(F, "_nvml_free", lambda: [F.CardFree(nvml_index=c, uuid=f"GPU-{c}", free_mib=1, reserved_mib=0) for c in HAS])
    monkeypatch.setattr(F.nvml_registry, "held_on_cards", seen)
    monkeypatch.setattr(F.nvml_registry, "processes_on_uuid", lambda uuid, _ours: (1, 2, [(77, front.taken.get(int(uuid[-1]), 0) * MIB, f"a game on {uuid}")]))
    return front


def _to(f, dst, ready=()):
    """One change, and what the front learns behind it; -> the calls it has sent to the groups."""
    async def run():
        await f.flip("P" if dst == "D" else "D", dst)
        for t in [t for t in f._dc_tasks if "_room_learn" in repr(t.get_coro())]:
            await t
    f.sent.clear()
    for rid in ready:
        f._ready_for_d.append(NS(rid=rid, fut=None, est_prompt=10, leg1_prompt_tokens=10, leg1_done=True, t_arrive=0.0))
    asyncio.run(run())
    return [p for _g, p, _b in f.sent]


def _learnt(f):
    """Two changes to group D are behind the front, and group P is awake."""
    for dst in ("P", "D", "P", "D", "P"):
        assert "/release_memory_occupation" in _to(f, dst)
    assert f.awake == "P" and len(f._room_needs) == 2
    return f


def _said(caplog, what="PDFLIP-NO-ROOM"):
    return [(r.levelname, r.getMessage()) for r in caplog.records if what in r.getMessage()]


def test_where_group_d_has_no_room_group_p_stays_awake_and_nobody_is_lost(cards, caplog):
    f = _learnt(cards)
    assert list(f._room_needs) == [{c: n * MIB for c, n in HOLDS["D"].items()}] * 2
    epoch, f.taken, f._d_parked = f.epoch, {2: 1400}, {"d1": 1}
    assert _to(f, "D", ["a", "b"]) == [], "nobody has been asked for anything"
    assert (f.awake, f.state, f.epoch, f.stops, f._d_parked) == ("P", "serving", epoch, [], {"d1": 1}) and [x.rid for x in f._ready_for_d] == ["a", "b"]
    ((level, text),) = _said(caplog)
    assert level == "ERROR" and "the change to group D does not begin" in text and "card 2 lacks 434 MiB, and beside this server there are: 1400 MiB a game on GPU-2 (pid 77)" in text and "card 1" not in text
    assert f.counters["flip_no_room"] == 1 and f.state_dict()["no_room"]["lacks_mib"] == {2: 434}
    # asked for again with every round of the controller: the driver is not, and nobody hears it again
    asked = f.readings
    assert f._no_room_for_d() and _to(f, "D") == [] and f.readings == asked and len(_said(caplog)) == 1
    # a look, and it is still so; what is said meanwhile is said after a while
    f._room_waits.look, f.taken = 0.0, {2: 1500, 0: 1500}
    assert _to(f, "D") == [] and f.readings == asked + 1 and len(_said(caplog)) == 1 and f.state_dict()["no_room"]["lacks_mib"] == {0: 86, 2: 534}
    f._room_waits.look = f._room_waits.say = 0.0
    assert _to(f, "D") == [] and _said(caplog)[1:] == [("WARNING", f"PDFLIP-NO-ROOM epoch={epoch}: still no room for group D after 0 s: card 0 lacks 86 MiB, card 2 lacks 534 MiB")]
    assert f._room_waits.say > time.time() + 20 and f.counters["flip_no_room"] == 1
    # somebody has given it back
    f._room_waits.look, f.taken = 0.0, {}
    did = _to(f, "D")
    assert "/release_memory_occupation" in did and "/resume_memory_occupation" in did and f.awake == "D" and f.stops == []
    assert _said(caplog)[2:] == [("WARNING", f"PDFLIP-NO-ROOM over epoch={epoch}: there is room for group D again after 0 s, and the change goes on")]
    assert f._room_waits is None and "no_room" not in f.state_dict()


@pytest.mark.parametrize("before", ["nobody was ever there", "he came in the middle of the last change", "he came in the middle of every change", "he went in the middle of the last change",
                                    "group P holds caches", "a group held caches when it was read"])
def test_a_change_that_leaves_100_mib_is_let_through(cards, caplog, before):
    """And one that lacks a single one is not. Whatever somebody else did in the changes before is in what is free now, once."""
    f, card = cards, 2
    if before == "he came in the middle of every change":
        f.on_the_way = [{}, {card: 150}, {}, {card: 150}, {}, {card: 150}]
    elif before == "he came in the middle of the last change":
        f.on_the_way = [{}, {}, {}, {}, {}, {card: 300}]
    elif before == "he went in the middle of the last change":
        f.taken, f.on_the_way = {card: 500}, [{}, {}, {}, {}, {}, {card: -450}]
    for n, dst in enumerate(("P", "D", "P", "D", "P", "D", "P")):
        f.caches = 200 if before == "a group held caches when it was read" and n in (1, 5) else 0
        _to(f, dst)
    assert f.awake == "P" and len(f._room_needs) == 3 and not _said(caplog)
    f.caches = 430 if before == "group P holds caches" else 0
    f.taken = {card: D_LEAVES[card] - 100}
    assert "/release_memory_occupation" in _to(f, "D") and f.awake == "D" and not _said(caplog)
    ((level, text),) = _said(caplog, "PDFLIP-ROOM TIGHT")
    assert level == "WARNING" and "100 MiB will be free on card 2 with group D awake, and beside this server there are: 866 MiB a game on GPU-2 (pid 77)" in text and "card 1" not in text
    _to(f, "P")
    f.taken = {card: D_LEAVES[card]}
    assert "/release_memory_occupation" in _to(f, "D") and len(_said(caplog, "PDFLIP-ROOM TIGHT")) == 1, "to the last byte, and said once"
    _to(f, "P")
    f.taken = {card: D_LEAVES[card] + 1}
    assert _to(f, "D") == [] and f.awake == "P" and "card 2 lacks 1 MiB" in _said(caplog)[0][1]
    f.taken, f._room_waits.look = {}, 0.0
    _to(f, "D")
    _to(f, "P")
    f.taken = {card: D_LEAVES[card] - 399}
    _to(f, "D")
    assert len(_said(caplog, "PDFLIP-ROOM TIGHT")) == 2, "it was over, and here it is again"


def test_the_way_to_group_p_and_the_first_two_changes_ask_nobody(cards, caplog):
    """One reading alone holds nobody up: it may have been taken while group D held more than it needs, and where nothing changes nobody would take another."""
    f = cards
    for n in (1, 2):
        f.taken = {0: 9000, 1: 9000, 2: 9000}
        assert "/release_memory_occupation" in _to(f, "P") and f.readings == n - 1
        assert "/release_memory_occupation" in _to(f, "D") and f.readings == n and len(f._room_needs) == n, "what it learns behind the change"
    assert "/release_memory_occupation" in _to(f, "P") and f.readings == 2 and f.awake == "P" and not _said(caplog)
    assert _to(f, "D") == [] and f.readings == 3


@pytest.mark.parametrize("then", ["it speaks again", "it speaks again and there is room", "it stays silent"])
def test_a_driver_that_falls_silent_while_a_change_waits_does_not_let_it_go(cards, monkeypatch, caplog, then):
    """What was missing a moment ago is missing still: the server would end. Only after half a minute without a word the change begins as it did before there was this look."""
    f, read = _learnt(cards), F.nvml_registry.held_on_cards
    f.taken = {2: 1400}
    assert _to(f, "D") == []
    monkeypatch.setattr(F.nvml_registry, "held_on_cards", (lambda _ours: 1 / 0) if then == "it stays silent" else lambda ours: {c: x for c, x in read(ours).items() if c != 2})
    for _ in range(3):
        f._room_waits.look = 0.0
        assert _to(f, "D") == [] and f._room_waits.mute is not None and f.state_dict()["no_room"]["lacks_mib"] == {2: 434}
    assert f._room_waits.look > time.time() + 1 and len(_said(caplog)) == 1 and len(_said(caplog, "PDFLIP-ROOM UNKNOWN")) == 1
    f._room_waits.look, f._room_waits.mute = 0.0, time.time() - R.SAY_S - 1
    if then == "it stays silent":
        assert "/release_memory_occupation" in _to(f, "D") and f.awake == "D" and "the driver has said nothing of the cards for 31 s" in _said(caplog)[-1][1]
        return
    monkeypatch.setattr(F.nvml_registry, "held_on_cards", read)
    if then == "it speaks again":
        assert _to(f, "D") == [] and f._room_waits.mute is None
        f._room_waits.look = 0.0
    f.taken = {}
    assert "/release_memory_occupation" in _to(f, "D") and "there is room for group D again" in _said(caplog)[-1][1]


@pytest.mark.parametrize("who", ["the file", "its own value"])
def test_switched_off_the_change_begins(cards, monkeypatch, tmp_path, caplog, who):
    f = _learnt(cards)
    f.taken = {2: 1400}
    assert _to(f, "D") == []
    if who == "the file":
        (tmp_path / "switches.json").write_text(json.dumps({F.ROOM_SWITCH: "0"}))
    else:
        monkeypatch.setenv(F.ROOM_SWITCH, "0")
    asked = f.readings                                                         # (while a change waits)
    assert "/release_memory_occupation" in _to(f, "D") and f.awake == "D" and f.readings == asked and f._room_waits is None and "switched off after 0 s" in _said(caplog)[-1][1]


@pytest.mark.parametrize("why", ["it cannot be read", "our programs are not named", "it is learned as the next change begins"])
def test_what_nobody_can_say_holds_nobody_up(cards, monkeypatch, caplog, why):
    f = cards
    read = F.nvml_registry.held_on_cards
    if why == "our programs are not named":
        monkeypatch.setattr(F.nvml_registry, "held_on_cards", lambda ours: {c: (free, None) for c, (free, _own) in read(ours).items()})
    elif why == "it is learned as the next change begins":
        def late(ours):
            f.state = "flipping"
            try:
                return read(ours)
            finally:
                f.after = lambda: setattr(f, "state", "serving")
        monkeypatch.setattr(F.nvml_registry, "held_on_cards", late)
    for dst in ("P", "D", "P", "D"):
        _to(f, dst)
        getattr(f, "after", lambda: None)()
    if why == "it cannot be read":
        assert len(f._room_needs) == 2
        monkeypatch.setattr(F.nvml_registry, "held_on_cards", lambda _ours: 1 / 0)
    else:
        assert not f._room_needs
    monkeypatch.setattr(F.nvml_registry, "held_on_cards", read) if why.startswith("it is learned") else None
    _to(f, "P")
    f.taken = {2: 1400}
    assert "/release_memory_occupation" in _to(f, "D") and f.awake == "D" and not _said(caplog)
    unknown = {"it cannot be read": (2, "ZeroDivisionError: division by zero"), "our programs are not named": (3, "it names none of this server's programs")}.get(why, (0, ""))
    assert f.counters["flip_room_unknown"] == unknown[0], "each time"
    assert [x[0] for x in _said(caplog, "PDFLIP-ROOM UNKNOWN")] == ["WARNING"] * bool(unknown[0]) and unknown[1] in "".join(x[1] for x in _said(caplog, "PDFLIP-ROOM UNKNOWN")), "and said once"


def test_a_card_the_driver_says_nothing_of_is_counted_and_the_others_still_hold(cards, monkeypatch, caplog):
    f = _learnt(cards)
    read = F.nvml_registry.held_on_cards
    monkeypatch.setattr(F.nvml_registry, "held_on_cards", lambda ours: {c: (free, None if c == 2 else own) for c, (free, own) in read(ours).items()})
    f.taken = {2: 1400}
    _to(f, "D")
    ((level, text),) = _said(caplog, "PDFLIP-ROOM UNKNOWN")
    assert f.awake == "D" and f.counters["flip_room_unknown"] == 1 and level == "WARNING" and "it does not say what this server holds on card 2" in text
    _to(f, "P")
    f.taken = {1: 1400, 2: 1400}
    assert _to(f, "D") == [] and "card 1 lacks 218 MiB" in _said(caplog)[0][1] and "card 2" not in _said(caplog)[0][1] and f.counters["flip_room_unknown"] == 2
    monkeypatch.setattr(F.nvml_registry, "held_on_cards", read)
    f.taken, f._room_waits.look = {}, 0.0
    _to(f, "D")
    _to(f, "P")
    monkeypatch.setattr(F.nvml_registry, "held_on_cards", lambda _ours: 1 / 0)
    _to(f, "D")
    assert len(_said(caplog, "PDFLIP-ROOM UNKNOWN")) == 2 and f._room_needs, "it could say it again in between"


def test_who_cannot_be_named_does_not_stop_the_line(cards, monkeypatch):
    monkeypatch.setattr(F.nvml_registry, "processes_on_uuid", lambda *_a: 1 / 0)
    assert F._others_on(1, []) == "the driver does not say who (ZeroDivisionError: division by zero)" and F._others_on(9, []).startswith("the driver does not say who (StopIteration")
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        monkeypatch.setattr(F.nvml_registry, "processes_on_uuid", lambda _uuid, ours: (1, 2, [(child.pid, MIB, f"ours: {ours(child.pid)}"), (2 ** 22 + 9, 3 * MIB, "a program that draws")]))
        assert F._others_on(1, [NS(sid=child.pid)]) == "3 MiB a program that draws (pid 4194313)", "its own programs are not what anybody asks for here"
    finally:
        child.kill()
        child.wait()


def test_the_controller_leaves_group_p_its_work_while_a_change_waits(monkeypatch):
    """Whole rounds of the controller: what has been read waits for group D, what comes is read, and nothing of a change begins until there is room."""
    has_room, asked = [False], [0]

    def left(self):
        asked[0] += 1
        return {2: 500 * MIB if has_room[0] else -434 * MIB}
    monkeypatch.setattr(F.Front, "_left_with_d_awake", left)
    monkeypatch.setattr(R, "LOOK_S", 0.3)
    monkeypatch.setattr(F, "_others_on", lambda *_a: "a game")
    reenter = []
    monkeypatch.setattr(F.Front, "_p_phase_reenter", lambda self, _stalled: bool(reenter.append(1)))

    async def body():
        async with C.Harness(awake="P", p_concurrency=2, d_bs=8) as h:
            h.d.hold = {}                                                      # a group that sleeps answers nobody
            first = h.post("a")
            assert await C._until(lambda: h.front._room_waits is not None, 20)
            begun, second = len(reenter), h.post("b")
            assert await C._until(lambda: "done:b" in h.p.timeline, 20), "group P reads what comes"
            await asyncio.sleep(1.0)
            assert not first.done() and not second.done() and "rpc:release_memory_occupation" not in h.p.timeline and h.front.awake == "P"
            assert len(reenter) == begun, "the round ends before it is asked whether P goes on"
            assert 2 <= asked[0] <= 12, "looked at now and then, not with every round"
            has_room[0] = True
            assert await C._until(lambda: "rpc:resume_memory_occupation" in h.d.timeline, 20) and h.front._room_waits is None
            h.d.release_all()
            assert [s for s, _t in await asyncio.wait_for(asyncio.gather(first, second), 40)] == [200, 200]
    asyncio.run(body())
