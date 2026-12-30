# SPDX-License-Identifier: Apache-2.0
"""The way back from card to card, from group D to group P (pdflip/direct_back.py): which conversations go along, what of them is told to the front, and what the front makes of it. The bytes themselves go
between six processes in test_pdflip_direct_back_processes.py, the room on the cards is in test_pdflip_direct_room.py."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_pdflip_direct_handover as H  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedLRUList, UnifiedTreeNode  # noqa: E402
from flliper.srt.pdflip import direct_back as DB  # noqa: E402
from flliper.srt.pdflip import direct_handover as DH  # noqa: E402
from flliper.srt.pdflip import direct_legs as DL  # noqa: E402
from flliper.srt.pdflip import front as F  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

front = H.front                                                                # the fixture: a front whose groups answer with what is given to it
COMPS = (ComponentType.FULL, ComponentType.MAMBA)


# -- which conversations ----------------------------------------------------------------------------------------------------------------------------------------------------------------
class Tree:
    """D's tree in small: chains of nodes, each with rows and, where it is said, a state."""

    def __init__(self):
        self.root_node, self.lru_lists, self.nodes, self.at, self.slot = UnifiedTreeNode(COMPS), {ComponentType.MAMBA: UnifiedLRUList(ComponentType.MAMBA, COMPS)}, {}, 1, 1

    def chain(self, name, *parts, on=None):
        """``parts``: (tokens, has a state) from the root, or from the node ``on``; used last."""
        parent = self.nodes[on] if on else self.root_node
        for i, (n, state) in enumerate(parts):
            node = UnifiedTreeNode(COMPS)
            node.parent, node.key, node.hash_value = parent, range(n), [f"{name}{i}"]
            node.component_data[ComponentType.FULL].value = torch.arange(self.at, self.at + n)
            self.at += n
            if state:
                node.component_data[ComponentType.MAMBA].value = torch.tensor([self.slot])
                self.slot += 1
                self.lru_lists[ComponentType.MAMBA].insert_mru(node)
            self.nodes[f"{name}{i}"] = parent = node
        return self

    def names(self, nodes):
        return [next(k for k, v in self.nodes.items() if v is x) for x in nodes]


def test_who_waits_goes_along_from_the_last_state_before_its_place():
    t = Tree().chain("a", (10, True), (5, True), (3, False)).chain("b", (7, True))
    DB.note(t, "r1", t.nodes["a2"])                                            # it could go on from here, and the last state is one node up
    DB.note(t, "r2", t.nodes["a1"])
    DB.note(t, "r3", UnifiedTreeNode(COMPS))                                   # looked up, and nothing of it lies here
    nodes, left = DB.chosen(t, ["r1", "r2", "r3", "r4"], 10 ** 6)
    assert t.names(nodes) == ["a1"], "two that go on from the same place are one"
    assert [(rid, why) for rid, _n, why in left] == [("r3", "nothing of it lies on the cards"), ("r4", "not looked up")]
    assert DB.chosen(t, ["r1"], 10 ** 6) == ([], [("r1", 0, "not looked up")]), "a change forgets what was noted before it"


def test_where_nobody_waits_what_was_used_last_goes_along_with_its_last_states():
    t = Tree().chain("a", (100, True)).chain("b", (40, True), (5, True), (5, True), (5, True)).chain("c", (60, True), (20, False))
    names = lambda more: t.names(DB.chosen(t, [], more)[0])  # noqa: E731
    assert names(0) == ["c0"], "the last one whatever its length"
    assert names(54) == ["c0"] and names(60 + 55) == ["c0", "b3", "b2", "b1"], "of each its last three states"
    assert names(10 ** 6) == ["c0", "b3", "b2", "b1", "a0"], "a state further up of one that goes along is not another conversation"
    t.chain("d", (9, True), on="b1")                                           # a second one on the same beginning
    assert names(9 + 45) == ["d0", "b1", "b0"]
    assert DB.chosen(Tree(), [], 10) == ([], [])


def test_the_list_that_is_kept_of_look_ups_ends():
    t = Tree().chain("a", (10, True))
    for i in range(DB._NOTED + 3):
        DB.note(t, f"r{i}", t.nodes["a0"])
    nodes, left = DB.chosen(t, ["r0", f"r{DB._NOTED + 2}"], 0)
    assert t.names(nodes) == ["a0"] and left == [("r0", 0, "not looked up")]


def test_what_two_of_them_share_is_laid_once_and_what_is_not_whole_is_named():
    t = Tree().chain("a", (10, True), (5, True)).chain("b", (4, True), on="a0").chain("c", (6, True)).chain("d", (6, True))
    t.nodes["c0"].component_data[ComponentType.FULL].value = None              # its rows have left the cards
    t.nodes["d0"].hash_value = None
    left = []
    items, rows, slots = DB.lay(t, [t.nodes[k] for k in ("a1", "b0", "c0", "d0")], left)
    assert [(it.n, it.key, it.path) for it in items] == [(15, "a1", [(0, 15)]), (14, "b0", [(0, 10), (15, 19)])] and [it.rid for it in items] == ["/a1", "/b0"]
    assert rows.tolist() == [*range(1, 11), *range(11, 16), *range(16, 20)] and slots == [2, 3] and DH.places([{"path": it.path} for it in items]) == 19
    assert [why for _k, _n, why in left] == ["its rows are not all on the cards", "its last page has no key"]


# -- who held which token ---------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 63, 64, 65, 1001])
def test_the_owners_come_as_they_were_sent(n):
    owners = torch.randint(0, 3, (n,), generator=torch.Generator().manual_seed(n)).to(torch.uint8)
    wire = json.loads(json.dumps(DB.pack_owners(owners)))
    assert torch.equal(DB.unpack_owners(wire, n), owners)


def test_a_sheet_whose_owners_are_other_ones_is_refused():
    owners = torch.tensor([0, 1, 2, 0, 1, 1], dtype=torch.uint8)
    import zlib

    of = lambda crc, wire=None: DB.Sheet([{"owners": wire or DB.pack_owners(owners), "crc": crc, "items": [{"path": [[0, 6]]}]}], [], 1).owners  # noqa: E731
    crc = zlib.crc32(owners.numpy().tobytes())
    assert torch.equal(of(crc), owners)
    for bad in (dict(crc=crc + 1), dict(crc=crc, wire=DB.pack_owners(owners.flip(0)))):
        with pytest.raises(DH.Refused, match="which rank held which token"):
            of(**bad)
    with pytest.raises(DH.Refused, match="two bits for each token"):
        DB.pack_owners(torch.tensor([4], dtype=torch.uint8))


def test_ps_rows_are_one_ranks_behind_the_others():
    """The rows of a parcel go to one place in one piece, and each token is found behind a list of places."""
    owners = torch.tensor([0, 2, 1, 0, 1, 1, 2, 0], dtype=torch.uint8)
    import zlib

    sheet = DB.Sheet([{"stage": r, "owners": DB.pack_owners(owners), "crc": zlib.crc32(owners.numpy().tobytes()), "items": [{"path": [[0, 5]]}, {"path": [[0, 3], [5, 8]]}]} for r in range(3)],
                     [], 1)                                                    # the first of two conversations comes
    assert sheet.rows == 5 and [sheet.count(r) for r in range(3)] == [2, 2, 1] and [sheet.count(r, packed=True) for r in range(3)] == [3, 3, 2] and [sheet.at(r) for r in range(3)] == [0, 2, 4]
    taker = DB.Taker.__new__(DB.Taker)
    taker.sheet = sheet
    assert taker._lies_at(torch.arange(5)).tolist() == [0, 4, 2, 1, 3]


# -- its place on a lane ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_place_between_two_pieces_is_one_of_its_own():
    """A parcel's turn is behind one piece of the weights and in front of the next, on its own lane and on no other."""
    import threading

    from flliper.srt.pdflip.bar1_lanes import Bar1Lanes

    lanes = Bar1Lanes.__new__(Bar1Lanes)
    vars(lanes).update(recv={"p0": 1, "p2": 1}, turn={}, turn_cv=threading.Condition())
    for place, where in ((1, None), (1.5, ["p0"]), (2, None)):
        lanes.register_turns((7, place), *([where] if where else []))
    may = lambda lane, place: lanes.take_turn(lane, (7, place), 0.0)  # noqa: E731
    assert [may("p0", x) for x in (1, 1.5, 2)] == [True, False, False] and [may("p2", x) for x in (1, 2)] == [True, False]
    for lane in ("p0", "p2"):
        lanes.leave_turn(lane, (7, 1))
    assert [may("p0", x) for x in (1.5, 2)] == [True, False] and may("p2", 2)
    lanes.leave_turn("p0", (7, 1.5))
    assert may("p0", 2)


# -- the front ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
MIB = 1 << 20


@pytest.fixture
def both(front, monkeypatch):
    """The front with groups that say both: what they have packed for this change, and what they need at the next one."""
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_BACK", "1")
    front.need = [{"rank": r, "weights": {"weights_0": 5}, "cell": 2, "granule": 0, "bufs": 1, "small": 0, "states": [0, 0], "rows": 100} for r in range(3)]
    item = lambda key, n: {"rid": f"/{key}", "n": n, "key": key, "path": [[0, n]]}  # noqa: E731
    front.gives = [{"stage": r, "cell": 2, "crc": 1, "items": [item("k1", 10), item("k2", 40)], "lay": ["/k1", "/k2"], "left": [], "why": "", "short": "", "own": [], "bytes": 10 ** 6, "free": 700, "line": 100,
                    "gives": {}, "stays": {}, "tags": ["weights_1"], "runs": [], **({"owners": "x"} if r == 0 else {})} for r in range(3)]
    front.words, front.packed = front.say, front.have
    front.have = [{**x, "needs": n} for x, n in zip(front.packed, front.need)]
    front.say = [{**x, "gives": g} for x, g in zip(front.words, front.gives)]
    return front


def _back(f, waiting=()):
    """D -> P behind a first pair of changes; -> what it sent."""
    async def run():
        await f.flip("D", "P")
        await f.flip("P", "D")
        for rid in waiting:
            f.queue.append(F.Pending(rid=rid, path="/generate", payload={}, text="", t_arrive=0.0, fut=asyncio.get_running_loop().create_future(), est_prompt=10))
        f.sent.clear()
        await f.flip("D", "P")
        f.queue.clear()
    asyncio.run(run())
    assert f.stops == []
    flush = [b for g, p, b in f.sent if p == "/flush_cache"][-1]
    kv = [b for g, p, b in f.sent if p == "/release_memory_occupation" and "kv_cache" in b["tags"]][-1]
    return flush, kv, [b for g, p, b in f.sent if p in ("/release_memory_occupation", "/resume_memory_occupation") and any(t.startswith("weights") for t in b["tags"])]


@pytest.mark.parametrize("waiting", [(), ("r1", "r2")])
def test_the_change_to_p_carries_what_lies_on_the_cards(both, waiting, caplog):
    with caplog.at_level("INFO"):
        flush, kv, (gives, takes) = _back(both, waiting)
    assert flush == {"pdflip_flip_quiesce": True, "pdflip_handover": list(waiting)}, "asked also where nobody waits"
    assert kv["direct"] == {"takers": both.need} and both._direct_takers == both.words, "what D packed is not taken for its word"
    sheet = gives["direct"]["sheet"]
    assert sheet["back"] == 1 and sheet["n"] == 2 and sheet["takers"] == both.need and sheet["behind"] == [1, 1, 1] and [g["want"] for g in sheet["givers"]] == [[22, 82]] * 3
    assert takes["direct"] == {"beside": [{"weights_0": 5}] * 3, "sheet": sheet, "went_on": ["/k1", "/k2"], "no_room": []}
    said = [r.getMessage() for r in caplog.records if " back: " in r.getMessage()]
    assert len(said) == 1 and f"2 of 2 conversations go from card to card, 3 MB packed, {len(waiting)} requests wait" in said[0], said


def test_the_first_change_to_p_has_nothing_to_go_by(both, caplog):
    asyncio.run(both.flip("D", "P"))
    flush = [b for g, p, b in both.sent if p == "/flush_cache"][-1]
    assert flush == {"pdflip_flip_quiesce": True} and "back" not in "".join(r.getMessage() for r in caplog.records if "PDFLIP-DIRECT ERROR" in r.getMessage())


def test_what_has_no_room_is_named(both, caplog):
    both.gives[1]["free"] = 100 + 81                                           # 82 for the places of both conversations, 22 for the first one's
    _flush, _kv, (gives, takes) = _back(both)
    assert gives["direct"]["sheet"]["n"] == 1 and takes["direct"]["no_room"] == ["/k2"]
    said = [r.getMessage() for r in caplog.records if " back: " in r.getMessage() and r.levelname == "WARNING"]
    assert len(said) == 1 and "1 conversations have no room on the cards beside the others and come out of L2 or L3: card 1 lacks 1 MiB for their places" in said[0]
    assert both.counters["direct_no_room"] == 1 and "PDFLIP-DIRECT ERROR" not in caplog.text
    caplog.clear()
    both.gives[1]["free"] = 100
    _flush, _kv, (gives, takes) = _back(both)
    assert "direct" not in gives and takes["direct"] == {"beside": [{"weights_0": 5}] * 3, "sheet": None, "went_on": ["/k1", "/k2"], "no_room": ["/k1", "/k2"]}
    assert any("2 conversations have no room" in r.getMessage() and "no room on a card: card 1 lacks" in r.getMessage() for r in caplog.records) and "PDFLIP-DIRECT ERROR" not in caplog.text


@pytest.mark.parametrize("case", ["the file says no", "its own value says no", "one stage of P has not said it", "the weights stay"])
def test_a_change_to_p_without_the_direct_way_is_the_one_from_before(both, monkeypatch, tmp_path, case, caplog):
    if case == "the file says no":
        (tmp_path / "switches.json").write_text('{"FLLIPER_PDFLIP_DIRECT_BACK": "0"}')
    elif case == "its own value says no":
        monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_BACK", "0")
    elif case == "one stage of P has not said it":
        both.have[1] = {**both.packed[1]}
    else:
        both._direct_needs = both.need
        assert both._handover_back() == []
        both.weights_resident = True
        assert both._handover_back() is None
        return
    flush, kv, (gives, takes) = _back(both, ["r1"])
    assert flush == {"pdflip_flip_quiesce": True} and "direct" not in kv and "direct" not in gives and takes["direct"] == {"beside": [{"weights_0": 5}] * 3, "went_on": []}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR" and "group P has not said what its stages need" in r.getMessage()]
    assert (len(errors) >= 1 and "(stage 1)" in errors[0]) if case.startswith("one stage") else not errors
    assert any("back off: what group P goes on with comes over the host's RAM" in r.getMessage() for r in caplog.records) == case.endswith("says no")


def test_a_request_that_is_answered_already_waits_for_nobody(both):
    done = asyncio.new_event_loop().create_future()
    done.set_result(None)
    both._direct_needs = both.need
    both.queue.extend([NS(rid="r1", fut=done), NS(rid="r2", fut=None)])
    assert both._handover_back() == ["r2"]
    both.queue.clear()


# -- the ranks --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_group_d_notes_a_look_up_only_where_the_way_is_there(monkeypatch):
    t = Tree().chain("a", (10, True))
    sched = NS(tree_cache=t)
    monkeypatch.setattr(DL, "_wanted_here", lambda switch=None: switch == DB.SWITCH)
    DL.note(sched, "r1", t.nodes["a0"])
    DL.note(sched, "r2", None)
    DL.note(NS(tree_cache=None), "r3", t.nodes["a0"])
    assert list(t._direct_back_noted) == ["r1"]
    monkeypatch.setattr(DL, "_wanted_here", lambda switch=None: False)
    DL.note(sched, "r4", t.nodes["a0"])
    assert list(t._direct_back_noted) == ["r1"]


def test_a_flush_that_is_no_change_forgets_the_look_ups(monkeypatch):
    t = Tree().chain("a", (10, True))
    DB.note(t, "r1", t.nodes["a0"])
    monkeypatch.setattr(DL, "_WANTED", None)
    DL.collect(NS(tree_cache=t))
    assert "_direct_back_noted" not in vars(t)


@pytest.mark.parametrize("group, rids, asked", [("D", [], []), ("D", ["r1"], ["r1"]), ("P", [], None), ("P", ["r1"], ["r1"])])
def test_group_d_is_asked_also_where_nobody_waits(monkeypatch, group, rids, asked):
    monkeypatch.setattr(DL, "_group", lambda: group)
    monkeypatch.setattr(DL, "_WANTED", None)
    DL.want(NS(), rids)
    assert DL._WANTED == asked


def test_asked_again_for_the_same_the_rank_keeps_what_it_has_packed(monkeypatch):
    """The front asks for a flush until the group is idle."""
    monkeypatch.setattr(DL, "_group", lambda: "D")
    monkeypatch.setattr(DL, "_WANTED", None)
    freed = []
    giver = DB.Giver.__new__(DB.Giver)
    vars(giver).update(asked=["r1"], items=[], left=[], free=lambda: freed.append(1))
    sched = NS(_direct_giver=giver)
    DL.want(sched, ["r1"])
    assert DL._WANTED is None and not freed and sched._direct_giver is giver
    DL.want(sched, [])
    assert DL._WANTED == [] and freed == [1] and not hasattr(sched, "_direct_giver")
