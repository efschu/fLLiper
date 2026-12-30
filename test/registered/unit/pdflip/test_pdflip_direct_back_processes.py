"""Changes in both directions between six processes (pdflip/direct_back.py): the ranks, their pages and their lanes are those of test_pdflip_direct_processes.py, with a window on every lane in either
direction. The decode group has conversations in its pool, as a tree of nodes with rows of all three ranks between each other; the change that wakes the prefill group carries them to its stages beside
three pieces of the weights a lane, and the stages ask for them by the key of their last page. What a stage gets is compared, byte for byte, with what the conversation's rows and states are."""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_pdflip_direct_processes as DP  # noqa: E402

ORDER = ("w0", "w1", "w2")
#: rank 0 has nothing of the first piece for another card, as on the 27B, where it stays on the 5090
FIRST = (1, 0, 0)
CELL = DP.CELL


def key_of(name: str, depth: int) -> str:
    return f"{name}@{depth}".ljust(64, ".")


class Both(DP.Rank):
    """One process of either group, with lanes in both directions."""

    READERS = "DP"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.told = []
        self.DL._weights = lambda _wu: {tag: DP.WEIGHTS for tag in ORDER}
        type(self.wu)._pdflip_xchg_deposit_pair_lanes = lambda _wu, _flip: ([], set(ORDER[FIRST[self.r]:]))
        if self.group == "P":
            from flliper.srt import formhp_way_guard as guard

            guard.change = lambda what, ram, room, rank: self.told.append((what, ram, room, rank))
            self._pools(self.sched, DP.P_ROWS)
            self.sched.tree_cache.cache_controller._dcp_owned_device_rows = None                 # a stage has no owner vector

    def read(self, x):
        """As P reads in the other test; its own flush clears the two free lists as well."""
        said = super().read(x)
        self.sched.token_to_kv_pool_allocator.clear()
        self.sched.req_to_token_pool.mamba_allocator.clear()
        return said

    # -- group D ----------------------------------------------------------------------------------------------------------------------------------
    def hold(self, x):
        """D has these conversations in its pool, each a chain of nodes that end on a state; the front's flush names who waits, and the pool goes."""
        torch = self.torch
        from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedLRUList, UnifiedTreeNode

        os.environ["FLLIPER_PDFLIP_SWITCH_FILE"] = os.path.join(self.folder, f"switches.D{self.r}.json")
        Path(os.environ["FLLIPER_PDFLIP_SWITCH_FILE"]).write_text(json.dumps({"FLLIPER_PDFLIP_DIRECT_CHECK": "1" if x["check"] else "0"}))
        self.saver.resume()
        sched, tree, comps = self.sched, self.sched.tree_cache, (ComponentType.FULL, ComponentType.MAMBA)
        sched.req_to_token_pool.clear()
        rows_of, states_of = sched.token_to_kv_pool_allocator, sched.req_to_token_pool.mamba_allocator
        rows_of.clear()
        rows_of.free_pages = rows_of.free_pages[torch.randperm(DP.D_ROWS, generator=torch.Generator().manual_seed(int(x["seed"])))]      # D has decoded for a while
        tree.root_node, tree.lru_lists = UnifiedTreeNode(comps), {ComponentType.MAMBA: UnifiedLRUList(ComponentType.MAMBA, comps)}
        nodes, first, older = {}, 0, []                                                          # first: a conversation's first host row
        for name, depths in x["chains"]:
            older += [(first + a, first + b) for a, b in x["twice"].get(name, ())]
            parent, at, total = tree.root_node, 0, max(depths)
            for depth in depths:
                node = UnifiedTreeNode(comps)
                rows = rows_of.alloc(depth - at)
                node.parent, node.key, node.hash_value = parent, range(depth - at), [key_of(name, depth)]
                node.component_data[ComponentType.FULL].value = rows
                node.component_data[ComponentType.FULL].host_value = torch.arange(first + at, first + depth)
                node.component_data[ComponentType.MAMBA].value = states_of.alloc(1)
                mask, mine = self.owned(rows)
                for i, layer in enumerate(self.layers):
                    for kind, tab in (("k", self.store.k), ("v", self.store.v)):
                        whole = torch.frombuffer(bytearray(DP.pattern(total * CELL, name, layer, kind)), dtype=torch.uint8).view(total, 2, CELL // 2)
                        tab[i][mine] = DP.again(torch, whole, x["twice"].get(name, ()))[at:depth][mask]
                self._states(f"{name}@{depth}", int(node.component_data[ComponentType.MAMBA].value), write=True)
                tree.lru_lists[ComponentType.MAMBA].insert_mru(node)
                nodes[f"{name}@{depth}"] = node
                parent, at = node, depth
            first += total
        tree.cache_controller.mem_pool_host = DP.ram_of(torch, None, older)
        for rid, name in x["waiting"].items():
            self.DL.note(sched, rid, nodes[name])
        self.DL.want(sched, list(x["waiting"]))
        self.DL.collect(sched)
        sched.req_to_token_pool.clear()                                                          # as Scheduler.flush_cache goes on behind it
        rows_of.clear()
        before = set(self.ops.mine)
        self.DL.pack(self.wu, NS(epoch=f"17.{x['seed']}", direct={"takers": x["takers"]}))
        self.packed = set(self.ops.mine) - before
        self.saver.pause()
        self.awake = False
        self.DL.pool_gone(self.wu)
        return self.DL.given(self.wu, ["kv_cache"])

    # -- both legs --------------------------------------------------------------------------------------------------------------------------------
    def _pieces(self, flip: int, role: str):
        """Three pieces of the weights on every lane, one behind the other as the lanes' workers and the waking loop run them. -> what is wrong."""
        import threading

        from flliper.srt.pdflip.weight_exchange import FLAT, XchgDesc

        out, lanes = {}, self.lanes.peers if role == "src" else self.lanes.recv
        has = lambda key, j: j >= FIRST[self.pairs[int(key[1:])][0]]  # noqa: E731

        def one(key, j):
            what, n = (flip, key, j), DP.WEIGHTS
            mine = self.torch.frombuffer(bytearray(DP.pattern(n, *what) if role == "src" else bytes(n)), dtype=self.torch.uint8)
            desc = XchgDesc(tag=ORDER[j], src_rank=0, dst_rank=0, param_name="w", kind=FLAT, nbytes=n, rows=1, run_bytes=n, spitch=0, dpitch=0, **{f"{role}_ptr": mine.data_ptr()})
            seq = f"{flip}-{ORDER[j]}"
            mode = self.lanes.lane_mode(key, role, seq=seq, liveness=lambda: True, timeout_s=600)
            why = "" if mode == self.b1.MODE_BAR1 else f"mode {mode}"
            why = why or self.b1.run_bar1_units([desc], self.ops, lanes=self.lanes, lane_key=key, role=role, seq=seq, phase="deposit" if role == "src" else "collect",
                                                order_key=(flip, j) if role == "dst" else None, budget_s=600, log=self.lanes.log)
            if why or role == "dst" and mine.numpy().tobytes() != DP.pattern(n, *what):
                out[f"{key} {j}"] = why or "other bytes"
            self.order.append((key, ORDER[j]))

        def worker(key):
            for j, tag in enumerate(ORDER):
                if has(key, j):
                    self.DL.lane_over(self.wu, int(key[1:]), tag)
                    one(key, j)
                self.DL.piece_over(self.wu, tag, int(key[1:]))
        self.order, threads = [], []
        if role == "src":
            threads = [threading.Thread(target=worker, args=(key,), daemon=True) for key in lanes]
        else:
            for j, _tag in enumerate(ORDER):
                self.lanes.register_turns((flip, j))
                self.lanes.release_turns((flip, j), [key for key in lanes if has(key, j)])
                threads += [threading.Thread(target=one, args=(key, j), daemon=True) for key in lanes if has(key, j)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return out

    def back(self, x):
        with self._disturbed(x["fail"].get(f"{self.group}{self.r}")):
            return self._back(x)

    def _back(self, x):
        """Both legs of the change to P."""
        flip = int(x["flip"])
        self.DL.BUDGET_S = float(x["budget_s"])
        os.environ["FLLIPER_PDFLIP_BAR1_INTEGRITY_SAMPLES"] = "8"
        os.environ["FLLIPER_PDFLIP_SWITCH_FILE"] = os.path.join(self.folder, f"switches.{self.group}{self.r}.json")
        Path(os.environ["FLLIPER_PDFLIP_SWITCH_FILE"]).write_text(json.dumps({"FLLIPER_PDFLIP_WAKE_STATES_WHOLE": "0" if x["pieces"] else "1"}))
        req, fail = NS(epoch=f"17.{flip}", direct=x["direct"]), x["fail"].get(f"{self.group}{self.r}")
        self.saver.hole = self.store.v[-1].data_ptr() if fail and fail["how"] == "page" else None
        self.saver.full = bool(fail) and fail["how"] == "full"
        self.ops.n, self.ops.fail = 0, fail if fail and "window" in fail else None
        self.wu._pdflip_sleep_tag_order = list(ORDER)
        if self.group == "D":
            freed = []
            self.book.begin_leg(req.epoch)
            self.DL.give(self.wu, req, NS(publish=lambda tag, n: freed.append(n)))
            self.DL.lanes_apart(self.wu, NS(reaches=lambda _i: True, failed=lambda: False))
            self.DL.given_first(self.wu)
            weights = self._pieces(flip, "src")
            self.DL.given_all(self.wu)
            return {"weights": weights, "freed": sum(freed), "parcels": sum(self.ops.mine[ptr][2] for ptr in self.packed)}
        self.told = []
        self.DL.count(self.wu, req)
        self.DL.take(self.wu, req)
        out = {"weights": self._pieces(flip, "dst")}
        self.DL.weights_over(self.wu)
        self.saver.resume()
        assert self.DL.arrived(self.wu) == ""
        assert self.saver.tag_bytes() == sum(a.size for a in self.saver.alloc.values()), "the pool is not whole"
        self.DL.agreed(self.wu)
        self.WR.over(self.wu)
        assert self.wu._pdflip_wake_restore_pools() is True
        self.taker = getattr(self.sched.tree_cache, "_direct_taker", None)
        return out

    # -- group P ----------------------------------------------------------------------------------------------------------------------------------
    def asks(self, x):
        """Requests that go on with these conversations, as the tree's load does it (unified_radix_cache.load_back); ``on the card``: the tokens an earlier one of them has loaded already."""
        torch, out = self.torch, {}
        from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc

        os.environ["FLLIPER_PDFLIP_SWITCH_FILE"] = os.path.join(self.folder, f"switches.P{self.r}.json")
        Path(os.environ["FLLIPER_PDFLIP_SWITCH_FILE"]).write_text(json.dumps({"FLLIPER_PDFLIP_DIRECT_CHECK": "1" if x["check"] else "0"}))
        for name, depth, have, total in x["asked"]:
            root = NS(parent=None)
            node = NS(parent=root, key=range(depth), get_last_hash_value=lambda key=key_of(name, depth): key)
            extra = [NS(name="mamba", host_indices=torch.tensor([3]), device_indices=at) for at in (None, torch.tensor([1]))]
            tree, n = self.sched.tree_cache, depth - have
            offer = None if self.taker is None else self.taker.offer_node("another name", node, root, n, extra)
            count = getattr(tree, "_direct_count", None)
            told = lambda rows: count is None or count.asked(count.by(NS(rid="another name"), node), rows, 1)  # noqa: E731
            if offer is None:
                told(self.sched.token_to_kv_pool_allocator.alloc(n))
                out[f"{name}@{depth}"] = None
                continue
            told(None)
            ctl = hcc.HybridCacheController.__new__(hcc.HybridCacheController)

            def bytes_of(layer, kind, name=name, depth=depth, have=have, total=total):
                return torch.frombuffer(bytearray(DP.pattern(total * CELL, name, layer, kind)), dtype=torch.uint8).view(total, 2, CELL // 2)[have:depth]

            slot, state = int(offer.slot), f"{name}@{depth}"
            ram = DP.ram_of(torch, lambda l, kind, of=bytes_of: of(self.layers[l], kind), (),
                            {part: self.store.state_of(part, slot).clone() for part in "tc"} if self._states(state, slot, write=False) == 0 else {part: torch.zeros(1, 1) for part in "tc"})
            vars(ctl).update(load_queue=[], _dcp_kv_transfer_pairs=lambda h, d: (h, d), mem_pool_host=ram)
            rows = ctl.take_over(offer, torch.arange(n), 7, extra)
            wrong = sum(not torch.equal(tab[l][rows], DP.again(torch, bytes_of(layer, kind), x["twice"].get(name, ()), have))
                        for l, layer in enumerate(self.layers) for kind, tab in (("k", self.store.k), ("v", self.store.v)))
            wrong += self._states(f"{name}@{depth}", int(extra[0].device_indices), write=False)
            out[f"{name}@{depth}"] = {"wrong": wrong, "rows": int(rows.numel())}
        return {"got": out, "count": dict(self.taker.count) if self.taker is not None else None, "why": getattr(self.taker, "why", None), "told": self.told}


if __name__ == "__main__":
    DP.main(json.loads(sys.argv[1]), Both)
    sys.exit(0)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the front
# ---------------------------------------------------------------------------------------------------------------------------------------------------
import pytest  # noqa: E402

from flliper.srt.managers.pdflip_memory_saver import VramCredit  # noqa: E402
from flliper.srt.pdflip.direct_sheet import back_sheet_of  # noqa: E402

EACH = [f"{g}{r}" for g in "DP" for r in range(3)]


class Front(DP.Front):
    SCRIPT, ENV = __file__, {"FLLIPER_PDFLIP_DIRECT_BACK": "1"}

    def there(self, *prompts):
        """A change from P to D; behind it P has said what it needs."""
        p, d, got = self.change(*prompts)
        self.needs = [self.answers[f"P{r}"]["needs"] for r in range(3)]
        return p, d, got

    def back(self, *chains, waiting=None, asked=None, fail=None, check=False, beside=True, budget_s=120.0, direct=True, pieces=False, twice=None):
        """D holds ``chains`` [(name, [where its states are])], the last one was used last; the change; P is asked for ``asked`` [(name, depth, tokens it has already)]. ``pieces``: the cards have no
        room for the states' tables in one. ``twice``: {name: the tokens D has computed although the RAM had them, as ranges}."""
        self.flip += 1
        gives = list(self.ask({f"D{r}": ("hold", {"chains": chains, "waiting": waiting or {}, "takers": self.needs, "seed": self.flip, "check": check, "twice": twice or {}}) for r in range(3)}).values())
        self.gives = [g.pop("gives") for g in gives]
        self.sheet, self.why = back_sheet_of(self.gives, self.needs, ORDER, beside) if direct else (None, "off")
        lay = self.gives[0]["lay"]
        sent = {"sheet": self.sheet, "went_on": lay, "no_room": []}
        legs = self.ask({k: ("back", {"flip": self.flip, "fail": fail or {}, "budget_s": budget_s, "pieces": pieces, "direct": sent if k[0] == "P" else {"sheet": self.sheet}}) for k in EACH})
        total = {name: max(depths) for name, depths in chains}
        got = self.ask({f"P{r}": ("asks", {"asked": [(*a, total[a[0]]) for a in asked or ()], "check": check, "twice": twice or {}}) for r in range(3)})
        for r in range(3):
            state = VramCredit(f"card{r}", credit_dir=str(self.folder / "book")).read()
            assert state["epoch"] == f"17.{self.flip}" and not state.get("posts") and not any(state.get(k) for k in ("staged_bytes", "live_bytes", "overdraw_bytes", "consumed_bytes")), state
        d = {k: v for k, v in legs.items() if k[0] == "D"}
        assert not any(x["weights"] for x in legs.values()), legs
        assert all(x["parcels"] == 0 and (x["freed"] > 0) == direct for x in d.values()), d
        return got


_RUNNING = []


@pytest.fixture
def front(request, tmp_path_factory):
    """As in test_pdflip_direct_processes.py: they go on from one test to the next until one fails. Every test finds P asleep, and what it said of itself."""
    failed = request.session.testsfailed
    if not _RUNNING:
        _RUNNING.append(Front(tmp_path_factory.mktemp("changes")))
        _RUNNING[0].there(("first", 100))
    _RUNNING[0].from_here()
    yield _RUNNING[0]
    if request.session.testsfailed != failed:
        _RUNNING.pop().close()


@pytest.fixture(scope="module", autouse=True)
def _nobody_stays():
    yield
    while _RUNNING:
        _RUNNING.pop().close()


def _direct(front, got, *asked):
    """``asked`` as in :meth:`Front.back`: every stage has every byte of it, and the guard hears of nothing over RAM."""
    for k, a in got.items():
        assert not a["why"], f"{k} {a}\n{front.tail()}"
        assert a["got"] == {f"{name}@{depth}": {"wrong": 0, "rows": depth - have} for name, depth, have in asked}, f"{k} {a}\n{front.tail()}"
        assert a["count"] == {"direct": sum(depth - have for _n, depth, have in asked), "arena": 0}, (k, a)
        assert all(ram == 0 for _kind, ram, _room, _rank in a["told"]), (k, a)


@pytest.mark.parametrize("check", [False, True], ids=["as it runs", "with the check"])
def test_there_and_back_again(front, check):
    """13 tokens lie on the first page of every table, 2 900 on up to 46; one state, three states of one chain, two conversations."""
    for chains, asked in (
        ([("a", [DP.SMALL])], [("a", DP.SMALL, 0)]),
        ([("b", [DP.LARGE])], [("b", DP.LARGE, 0)]),
        ([("c", [64, 1000, 1001])], [("c", 1000, 0), ("c", 1001, 1000)]),
        ([("d", [700]), ("e", [900, 1300])], [("e", 900, 0), ("d", 700, 0)]),
    ):
        got = front.back(*chains, asked=asked, check=check)
        assert front.why == "" and front.sheet["behind"] == list(FIRST)
        _direct(front, got, *asked)
        p, d, had = front.there(("x", 400), ("y", DP.SMALL))
        DP._all_direct(front, had, ("x", 400), ("y", DP.SMALL))
        DP._lanes_clean(p, d)
    said = front.log("PDFLIP-DIRECT CHECK")
    assert len(said) == (18 if check else 0) and all(x.endswith("are the RAM's") and "ERROR" not in x for x in said), said
    assert not front.log("PDFLIP-DIRECT ERROR"), front.tail()


def test_what_d_computed_a_second_time_is_known_to_the_check(front):
    """Every rank of D says it of its own tokens, P's stages have to put the three together: they have every token of their layers."""
    got = front.back(("a", [500, 800]), ("b", [600]), asked=[("a", 500, 0), ("a", 800, 500), ("b", 600, 0)], check=True, twice={"a": [(480, 530)]})
    assert all({len(g["older"]) for g in front.gives} == {2} and [x[0] for x in g["older"].values()] for g in front.gives), front.gives
    said = front.log("PDFLIP-DIRECT CHECK")
    _direct(front, got, ("a", 500, 0), ("a", 800, 500), ("b", 600, 0))
    assert len(said) == 9 and not any("ERROR" in x for x in said), said
    for what, k in (("500 tokens, ", "; 20 of its rows, tokens 480 to 499, were computed twice: rounded otherwise in "), ("300 tokens, ", "; 30 of its rows, tokens 500 to 529, were computed twice: rounded otherwise in "),
                    ("600 tokens, ", " are the RAM's")):
        assert sum(what in x and (k in x if ";" in k else x.endswith(k)) for x in said) == 3, (what, said)
    front.there(("x", 5))


@pytest.mark.parametrize("n", [63, 64, 65, 127, 128, 129, 640])
def test_the_lengths_at_the_edge_of_a_page(front, n):
    """64 rows are a page of a table here."""
    got = front.back(("a", [n]), asked=[("a", n, 0)])
    _direct(front, got, ("a", n, 0))
    front.there(("x", 5))


def test_who_waits_decides_what_goes_along(front):
    """The conversation the waiting request goes on with, up to the state it goes on from: not the one that was used last, and nothing behind that state."""
    got = front.back(("a", [500, 800]), ("b", [600]), waiting={"r1": "a@500"}, asked=[("a", 500, 0)])
    assert [(it["n"], it["key"]) for it in front.gives[0]["items"]] == [(500, key_of("a", 500))]
    _direct(front, got, ("a", 500, 0))
    front.there(("x", 5))
    got = front.back(("a", [500]), waiting={"r1": "a@500", "r2": "a@500"}, asked=[("a", 500, 0)])          # two that go on from the same place
    assert len(front.gives[0]["items"]) == 1
    _direct(front, got, ("a", 500, 0))
    front.there(("x", 5))


def test_what_nobody_asked_for_and_what_did_not_go_along(front):
    """The stage says at the end of its phase what nobody came for; a state that lay on the cards and did not come is told to the guard when somebody asks for it."""
    got = front.back(("a", [500]), ("b", [600]), asked=[("b", 600, 0)])
    _direct(front, got, ("b", 600, 0))
    front.there(("x", 5))
    assert len([x for x in front.log("the phase is over") if x[0] == "P" and "nobody asked for /a@500" in x]) == 3, front.tail()


@pytest.mark.parametrize("chains, asked", [([("a", [DP.LARGE])], [("a", DP.LARGE, 0)]), ([("c", [64, 1000, 1001]), ("e", [900])], [("e", 900, 0), ("c", 1001, 0)])], ids=["one state", "four states"])
def test_states_go_where_their_table_lies_in_many_allocations(front, chains, asked):
    """As on the 5090 when group P wakes: there was no room for the table in one piece, so the wanted slots of every layer were mapped by themselves, with holes between them. A copy with a stride through all
    layers is refused there."""
    got = front.back(*chains, asked=asked, pieces=True, check=True)
    said = [x for x in front.log(" tables lie in ") if x[0] == "P"]
    assert len(said) == 3 and all("which had no room in one" in x for x in said), said
    _direct(front, got, *asked)
    p, d, had = front.there(("x", 400), ("y", DP.SMALL))
    DP._all_direct(front, had, ("x", 400), ("y", DP.SMALL))
    DP._lanes_clean(p, d)
    assert not front.log("PDFLIP-DIRECT ERROR") and not [x for x in front.log("PDFLIP-DIRECT CHECK") if "ERROR" in x], front.tail()


FAILS = {
    "the parcel on the card": ("P1", {"window": False, "of": "opened", "at": 1, "how": "error"}),
    "a state in the parcel on the card, behind its rows": ("P0", {"window": False, "of": "opened", "at": 12, "how": "error", "pieces": True}),
    "a copy out of a window": ("P0", {"window": True, "of": "pool", "at": 20, "how": "error"}),
    "a copy into a window": ("D1", {"window": True, "of": "mine", "at": 6, "how": "error"}),
    "a copy out of a window that takes longer than the bound": ("P0", {"window": True, "of": "pool", "at": 10, "how": 7}),
    "a page that is not there": ("P2", {"how": "page"}),
    "a card without room for the places": ("P0", {"how": "full"}),
}


@pytest.mark.parametrize("what", FAILS)
def test_what_fails_costs_one_stage_its_direct_way_and_nothing_else(front, what):
    """The stage that has not got all of it reads its rows from the arena and says so; the others have theirs, the weights come over the same lanes, and the next changes are direct again."""
    who, fail = FAILS[what]
    asked = [("a", DP.LARGE, 0)]
    got = front.back(("a", [DP.LARGE]), asked=asked, fail={who: fail}, budget_s=3.0 if "bound" in what else 120.0, pieces="pieces" in fail)
    hurt = {k for k, a in got.items() if a["why"]}
    assert hurt and (who[0] == "D" or hurt == {who}), (hurt, front.tail())
    for k in hurt:
        told = {kind: (ram, room) for kind, ram, room, _rank in got[k]["told"]}
        assert got[k]["got"] == {f"a@{DP.LARGE}": None} and got[k]["count"] == {"direct": 0, "arena": DP.LARGE}
        assert told["weights"] == (0, 0) and all(ram > 0 and room >= ram for ram, room in (told["kv"], told["states"])), told
    _direct(front, {k: a for k, a in got.items() if k not in hurt}, *asked)
    assert front.log("PDFLIP-DIRECT ERROR"), front.tail()
    for _ in range(2):
        p, d, had = front.there(("x", 400))
        DP._all_direct(front, had, ("x", 400))
        DP._lanes_clean(p, d)
        got = front.back(("b", [DP.LARGE]), asked=[("b", DP.LARGE, 0)], pieces="pieces" in fail)
        _direct(front, got, ("b", DP.LARGE, 0))
    front.there(("x", 5))


def test_twelve_short_conversations_for_a_stage_that_comes_late(front):
    """The change that ended the server: a parcel of 1 600 pieces, more than a unix socket takes before it is asked whether there is room for more, and a stage that is not at it yet. Nothing goes wrong in it."""
    chains = [(f"c{i}", [40 + i]) for i in range(12)]
    asked = [(name, depths[0], 0) for name, depths in chains]
    got = front.back(*chains, asked=asked, fail={"P0": {"how": "late", "s": 1.0}})
    _direct(front, got, *asked)
    assert not front.log("PDFLIP-DIRECT ERROR") and not front.log("HUNG UP"), front.tail()
    units = [int(x.split(" units=")[1].split()[0]) for x in front.log("PDFLIP-BAR1 mapped") if x.startswith("P") and DP.DIRECT in x]
    assert max(units) > 1500, units
    front.there(("x", 5))


@pytest.mark.parametrize("frame", [1, 2, 4], ids=["the plan", "the first batch", "a later one"])
def test_a_parcel_given_up_before_its_stage_comes_costs_that_stage_its_direct_way_and_nothing_else(front, frame):
    """Whatever made its rank give up: by the time the stage comes the lane has a new connection, with the weights on it. Where their plan was taken for the parcel's, both groups ended."""
    asked = [("a", DP.LARGE, 0)]
    got = front.back(("a", [DP.LARGE]), asked=asked, fail={"P0": {"how": "late", "s": 1.5}, "D1": {"how": "send", "frame": frame}})
    hurt = {k for k, a in got.items() if a["why"]}
    assert hurt == {"P0", "P2"}, (hurt, front.tail())                                          # rank 1 has a parcel for each of them, and its own stage gets it on the card
    for k in hurt:
        assert got[k]["got"] == {f"a@{DP.LARGE}": None} and got[k]["count"] == {"direct": 0, "arena": DP.LARGE}
    _direct(front, {k: a for k, a in got.items() if k not in hurt}, *asked)
    assert [x for x in front.log("PDFLIP-DIRECT ERROR rank 0") if "its depositor has given it up" in x], front.tail()
    for _ in range(2):
        p, d, had = front.there(("x", 400))
        DP._all_direct(front, had, ("x", 400))
        DP._lanes_clean(p, d)
        _direct(front, front.back(("b", [DP.LARGE]), asked=[("b", DP.LARGE, 0)]), ("b", DP.LARGE, 0))
    front.there(("x", 5))


def test_in_front_of_the_weights_where_they_do_not_go_on_beside_it(front):
    got = front.back(("a", [DP.LARGE]), asked=[("a", DP.LARGE, 0)], beside=False)
    assert front.sheet["behind"] == [-1, -1, -1]
    _direct(front, got, ("a", DP.LARGE, 0))
    front.there(("x", 5))


def test_switched_off_the_parcels_go_and_the_guard_hears_what_came_over_ram(front):
    got = front.back(("a", [700]), asked=[("a", 700, 0)], direct=False)
    for a in got.values():
        assert a["got"] == {"a@700": None} and {kind for kind, ram, room, _r in a["told"] if ram} == {"kv", "states"}, a
    front.there(("x", 5))
