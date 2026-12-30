# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUND-TALLY (flliper.srt.formhp_round_tally): a recorded round says who computed which lookup, and the host's thread finds the one that is missing or there twice.

The counting kernel is the exchange library's own source, run on the processor (formhp_host_sim.h). Three worlds: tables made here, for every way a sum can go wrong; the whole Form B in one process (the
real host window, two real 3080 runtimes on their threads, the real control channel), where a card that is armed blind behind a RUN's end serves a round on its old table; and the owner table of the CPU rows
(formhp_zc) changing under a running round. In the last two the wrong sum is there already: the count has to find exactly the layers that are wrong."""
from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_control_ack_late_1107 as CL
import test_formhp_flip_record_stream_1222 as FR
import test_formhp_peerpipe_1026 as pp
import test_formhp_zc3_1027 as W
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt import formhp_round_tally as T
from flliper.srt import formhp_wrong_sum as WS
from flliper.srt.formhp_placement import TIER_CPU, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_control as FC
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

world, fabric_window_pointers = pp.world, pp.fabric_window_pointers
WRONG, GOOD = "WRONG SUM", "every lookup computed once"
L, ROWS, K, E = 3, 5, 10, 60


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    out = os.path.join(os.environ.get("FORMHP_TEST_SIM_DIR") or str(tmp_path_factory.mktemp("rt")), "libformhp_xchg_sim.so")     # (a folder that stays: make builds only what changed)
    r = subprocess.run(["make", "-C", pp.ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    got = ctypes.CDLL(out)
    assert T.bind(got) is None
    return got


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch, caplog):
    (tmp_path / "shm").mkdir()
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path / "shm"))
    monkeypatch.setenv(T.ENV, "1")
    monkeypatch.setattr(T.Watch, "start", lambda self: None)         # (a test looks by itself)
    monkeypatch.setattr(T, "WAIT_S", 0.0)
    monkeypatch.setattr(T.Counter, "threads", 5)                     # (of the simulation: a processor's thread each)
    caplog.set_level(logging.INFO)
    yield
    WS.reset_for_tests()                                             # (a wrong sum holds the disk until a scheduler takes it up: there is none here)


def said(caplog, what):
    return [r.getMessage() for r in caplog.records if what in r.getMessage()]


def first(caplog, what):
    got = said(caplog, what)
    assert got, f"nothing said of {what!r}"
    return got[0]


def once(caplog, what):
    got = said(caplog, what)
    assert len(got) == 1, (what, got)
    return got[0]


class Cards:
    """A host and two partners whose tables are made here: every expert of a layer has one owner, and each party's tables follow from that."""

    PARTIES = ("own", "door", "zc", "r1.own", "r1.zc", "r2.own")      # (rank 2 reads no rows by itself, like a V100)

    def __init__(self, lib, *, rows=ROWS, layers=L, memo=True, seed=0):
        self.rows, self.layers = rows, layers
        self.state = {r: torch.zeros(8, dtype=torch.int64) for r in (0, 1, 2)}
        make = lambda r, parts, ids, dev: T.Counter(lib, r, layers=layers, parts=parts, max_rows=8, topk=K, ids=ids, round_ptr=self.state[r].data_ptr(), abort_ptr=self.state[r].data_ptr() + 8,  # noqa: E731
                                                    stream_fn=lambda: 0, device=dev)
        self.host = T.HostCounter(make(0, 4, True, None), (1, 2))
        self.part = {1: make(1, 2, False, "cpu" if memo else None), 2: make(2, 1, False, "cpu" if memo else None)}
        self.rng = np.random.default_rng(seed)
        self.new()

    def new(self):
        self.ids = torch.from_numpy(np.stack([np.stack([self.rng.permutation(E)[:K] for _ in range(self.rows)]) for _ in range(self.layers)]).astype(np.int32))
        self.w = torch.from_numpy(self.rng.random((self.layers, self.rows, K)).astype(np.float32))
        owner = torch.from_numpy(self.rng.integers(0, len(self.PARTIES), (self.layers, E)))
        self.slots = {}
        for i, name in enumerate(self.PARTIES):
            mine = torch.stack([owner[l][self.ids[l].long()] == i for l in range(self.layers)])
            self.slots[name] = torch.where(mine, self.ids % 7, torch.full_like(self.ids, -1)).contiguous()
        self.weights = {name: self.w.clone() for name in self.PARTIES}
        self.owner = owner

    def lookup(self, name, nth=0):
        """(layer, row, lookup) of the nth lookup this party has."""
        return tuple(int(x) for x in torch.nonzero(self.slots[name] >= 0)[nth])

    def round(self, n, only=(0, 1, 2), stop=None):
        for r in self.state:
            self.state[r][0] = n
        for l in range(self.layers):
            if stop is not None and l == stop[0]:
                stop[1]()
            for r in (1, 2):
                if r in only:
                    self.part[r].launch(l, [[(self.slots[f"r{r}.{p}"][l].contiguous(), self.weights[f"r{r}.{p}"][l].contiguous()) for p in (("own", "zc") if r == 1 else ("own",))]])
            if 0 in only:
                self.host.layer(l, ((self.ids[l].contiguous(), self.w[l].contiguous()), *((self.slots[p][l].contiguous(), self.weights[p][l].contiguous()) for p in ("own", "door", "zc"))))

    def look(self):
        self.host.watch.look()
        w = self.host.watch
        return w.good, w.wrong, w.alone


@pytest.fixture
def cards(lib):
    c = Cards(lib)
    assert c.look() == (0, 0, 0)                                      # the first look finds the partners' files and says the switch
    return c


def test_a_round_whose_lookups_are_all_computed_is_said_once(cards, caplog, monkeypatch):
    monkeypatch.setattr(T, "SAY_S", 1e9)
    for n in range(1, 40):
        cards.new()
        cards.round(n)
        assert cards.look() == (n, 0, 0)
    assert len(said(caplog, GOOD)) == 1 and "round=1 rows=5" in first(caplog, GOOD) and not said(caplog, WRONG)


@pytest.mark.parametrize("name", Cards.PARTIES)
def test_a_lookup_that_a_card_leaves_out_is_named(cards, caplog, name):
    l, r, j = cards.lookup(name)
    cards.slots[name][l, r, j] = -1
    cards.round(7)
    assert cards.look() == (0, 1, 0)
    msg = once(caplog, WRONG)
    assert "round=7 rows=5: 1 rows in 1 of 3 layers" in msg and f"layer={l} row={r} counted=9 expected=10" in msg
    assert f"lookup {j} (expert {int(cards.ids[l, r, j])}) 0 times (nobody)" in msg


def test_a_lookup_that_two_cards_compute_is_named_with_both(cards, caplog):
    l, r, j = cards.lookup("r2.own", 3)
    cards.slots["own"][l, r, j] = 4
    cards.round(8)
    assert cards.look() == (0, 1, 0)
    assert f"layer={l} row={r} counted=11 expected=10: lookup {j} (expert {int(cards.ids[l, r, j])}) 2 times (own,r2.own)" in first(caplog, WRONG)


def test_one_expert_too_few_and_another_one_twice_do_not_cancel_out(cards, caplog):
    l, r, j = cards.lookup("own", 2)
    other = next(int(x) for x in torch.nonzero(cards.slots["own"][l, r] < 0)[0])
    cards.slots["own"][l, r, j], cards.slots["own"][l, r, other] = -1, 3
    cards.round(8)
    assert cards.look() == (0, 1, 0) and "counted=10 expected=10" in first(caplog, WRONG) and f"lookup {j} " in first(caplog, WRONG) and f"lookup {other} " in first(caplog, WRONG)


def test_other_weights_than_the_routers_are_found(cards, caplog):
    l, r, j = cards.lookup("r1.zc")
    cards.weights["r1.zc"][l, r, j] += 0.01
    cards.round(8)
    assert cards.look() == (0, 1, 0) and f"layer={l} row={r} counted=10 expected=10: the weights" in first(caplog, WRONG)


def test_a_lane_without_an_expert_is_nobodys(cards):
    """The router's padded rows and the lanes a round does not verify: -1."""
    for name in ("own", "door", "zc", "r1.own", "r1.zc", "r2.own"):
        cards.slots[name][:, 2] = -1
        cards.slots[name][:, 0, 5:] = -1
    cards.ids[:, 2] = -1
    cards.ids[:, 0, 5:] = -1
    cards.round(3)
    assert cards.look() == (1, 0, 0)


def test_a_partner_finds_its_experts_in_the_table_of_its_places(cards, caplog):
    """The V100s: no table of places a row, but the experts and where each lies on the card."""
    places = torch.full((L, E), -1, dtype=torch.int32)
    places[cards.owner == Cards.PARTIES.index("r2.own")] = 9
    real = cards.part[2].launch
    cards.part[2].launch = lambda l, tables: real(l, [[(cards.ids[l].contiguous(), cards.w[l].contiguous(), places[l].contiguous())]])
    cards.round(2)
    assert cards.look() == (1, 0, 0)
    l, r, j = cards.lookup("r2.own")
    places[l, cards.ids[l, r, j]] = -1                                # the card let it go a round too early
    cards.round(3)
    assert cards.look() == (1, 1, 0) and f"(expert {int(cards.ids[l, r, j])}) 0 times" in first(caplog, WRONG)


def test_a_partner_may_name_its_rows_in_host_ram_by_another_table(cards, caplog):
    """A V100 that reads them itself (formhp_v100_zc): the entries say which of the rows it has fetched, the last one stands for none."""
    n = 9
    mine = cards.slots["r1.zc"]
    entries, through = torch.where(mine >= 0, mine, torch.full_like(mine, n)), torch.cat([torch.arange(n, dtype=torch.int32), torch.tensor([-1], dtype=torch.int32)])
    real = cards.part[1].launch
    cards.part[1].launch = lambda l, tables: real(l, [[tables[0][0], (entries[l].contiguous(), cards.w[l].contiguous(), through)]])
    cards.round(2)
    assert cards.look() == (1, 0, 0), said(caplog, WRONG)
    through[int(mine[mine >= 0][0])] = -1
    cards.round(3)
    assert cards.look() == (1, 1, 0) and "0 times (nobody)" in first(caplog, WRONG)


@pytest.mark.skipif("define FORMHP_SEATROWS_NOT_SENT" not in open(os.path.join(pp.ops.CSRC_DIR, "formhp_xchg_kernels.cu")).read(), reason="this state sends every row")
def test_a_row_the_host_kept_back_counts_nothing_there(cards, caplog):
    """FORMHP-SEATROWS: ids and weights travel, the row's first weight marked; the host does not read that row's answer."""
    keep = next(r for r in range(ROWS) if bool((cards.slots["r2.own"][0, r] >= 0).any()))
    mark = cards.weights["r2.own"][0, keep].numpy().view(np.uint32)
    mark[0] = 0x7FC5EA75
    had = cards.slots["r2.own"][0, keep] >= 0
    cards.slots["own"][0, keep][had] = 1                              # .. it computes them itself
    cards.round(3)
    assert cards.look() == (1, 0, 0), said(caplog, WRONG)


def test_which_rounds_are_looked_at(cards, monkeypatch):
    monkeypatch.setenv(T.ENV, "4")
    cards.look()
    for n in range(1, 13):
        if n in (5, 7, 8):
            cards.host.name(n)                                        # a short piece of a prompt
        cards.round(n)
    cards.look()
    seen = sorted(int(x) - 1 for x in cards.host.watch.seen if x)
    assert seen == [4, 5, 7, 8, 12] and cards.host.watch.good == 5
    monkeypatch.setenv(T.ENV, "0")
    cards.look()
    cards.host.name(16)
    cards.round(16)
    assert cards.look() == (5, 0, 0)


def test_the_partner_reads_the_hosts_words_once_a_round(lib, monkeypatch):
    """What the first layer's launch decided holds for the round, whatever the host says meanwhile; without the word every launch asks for itself."""
    for memo, want in ((True, (1, 0, 0)), (False, (0, 0, 1))):
        c = Cards(lib, memo=memo)
        c.look()
        c.round(6, stop=(1, lambda: [r.ask.__setitem__(0, 0) for r in c.host.watch.rings.values()]))
        assert c.look() == want


def test_a_round_given_up_is_not_written_down(cards):
    cards.state[1][1] = 0x1234
    cards.round(5)
    assert cards.look() == (0, 0, 1)                                  # the host counted, the partner's counts never come
    cards.state[1][1] = 0
    cards.state[0][1] = 7
    cards.round(6)
    assert cards.look() == (0, 0, 1)
    cards.state[0][1] = 0
    cards.round(7)
    assert cards.look() == (1, 0, 1)


def test_a_partner_that_was_given_up_in_the_middle_has_no_record(cards):
    cards.round(5, stop=(2, lambda: cards.state[2].__setitem__(1, 99)))
    assert cards.look() == (0, 0, 1)


def test_a_count_that_never_judges_anything_says_so(cards, caplog):
    """A partner whose recordings have no counting kernel: its own log says why, the host's has to say what follows from it."""
    for n in range(1, T.MUTE + 9):
        cards.round(n, only=(0, 1))
        cards.look()
    msg = once(caplog, "could be judged")
    assert f"none of the first {T.MUTE} rounds could be judged (rank 2: {T.MUTE} times no counts)" in msg
    cards.round(100)
    assert cards.look() == (1, 0, T.MUTE + 8) and f"{T.MUTE + 8} left out (rank 2: {T.MUTE + 8} times no counts)" in first(caplog, GOOD)


def test_a_partner_without_a_file_is_told_the_same_way(lib, caplog):
    c = Cards(lib)
    os.unlink(T._path(1))
    for n in range(1, T.MUTE + 1):
        c.round(n)
        c.look()
    assert f"(rank 1: {T.MUTE} times no counts)" in first(caplog, "could be judged")


def test_rounds_without_a_card_are_judged_by_the_others(cards, caplog, monkeypatch):
    """A card is out of the group (formhp_card_out): its counts are not waited for, from the round on that is named and in no other; and every round about a change is looked at."""
    monkeypatch.setattr(T, "_HOST", cards.host)
    cards.round(5)
    cards.round(6, only=(0, 1))                                       # launched with it: here it is missed
    T.without([2], 7)
    assert cards.host.watch.counted(6) == (1, 2) and cards.host.watch.counted(7) == (1,) and set(range(7, 39)) <= set(cards.host.watch.asked)
    cards.look()
    own = cards.slots["r2.own"]
    cards.slots["own"], cards.slots["r2.own"] = torch.where(own >= 0, own, cards.slots["own"]).contiguous(), torch.full_like(own, -1)   # (its experts live elsewhere by now)
    cards.round(7, only=(0, 1))
    assert cards.look() == (2, 0, 1)
    l, r, j = cards.lookup("r1.own")
    keep, cards.slots["r1.own"] = cards.slots["r1.own"], cards.slots["r1.own"].clone()
    cards.slots["r1.own"][l, r, j] = -1
    cards.round(8, only=(0, 1))
    assert cards.look() == (2, 1, 1) and "r2" not in once(caplog, WRONG)
    cards.slots["r1.own"] = keep
    T.without([], 9)
    cards.round(9, only=(0, 1))
    assert cards.look() == (2, 1, 2)                                  # it is back, and its counts are missing
    cards.round(10)
    assert cards.look() == (3, 1, 2)


def test_a_partners_counts_may_come_later(cards, monkeypatch):
    monkeypatch.setattr(T, "WAIT_S", 60.0)
    cards.round(5, only=(0, 1))
    assert cards.look() == cards.look() == (0, 0, 0) and len(cards.host.watch.waiting) == 1
    cards.round(5, only=(2,))
    assert cards.look() == (1, 0, 0) and not cards.host.watch.waiting


def test_a_record_that_is_being_written_is_not_read(cards):
    cards.round(5)
    own = cards.host.watch.own
    index = 5 & 15
    own.records[index, 1] = 0                                         # the kernel's first store for that layer: "being written"
    assert cards.look() == (0, 0, 0) and own.record(index, 5) is None
    own.records[index, 1] = 6
    ring = cards.host.watch.rings[2]
    ring.records[index, 2] = 0
    assert cards.look() == (0, 0, 1) and ring.record(index, 5) is None


def test_the_kernel_takes_the_stamps_away_before_it_writes(cards, lib):
    """A record is 16 looked-at rounds old when it is written again; its stamps go first. (The kernel's own order: one thread, tables that are read behind them.)"""
    src = open(os.path.join(pp.ops.CSRC_DIR, "formhp_round_tally.cuh")).read()
    body = src[src.index("if (s_rec == 0u) return;"):src.index("what the launcher refuses")]
    away, fence, entry, done = (body.find(x) for x in ("rec + t.first + i, 0u)", "__threadfence_system", "formhp_st_wt_u32(e, digits)", "formhp_st_release_sys_u32"))
    assert 0 < away < fence < entry < body.rfind("__threadfence_system") < done


def test_what_an_earlier_start_left_behind_is_not_believed(lib, caplog):
    c = Cards(lib)
    c.slots["r1.own"][:] = -1
    c.round(5)                                                        # wrong counts of a round 5, in files that stay
    again = Cards(lib, seed=3)                                        # the next start: new files under the same names
    old = c.part[1].ring
    again.host.watch.rings[1] = T.Ring(old.u, key=(0, 0))             # .. a host that had opened the old one already
    again.round(5)
    again.look()
    assert again.host.watch.rings[1].key == T.Ring.key_of(1) and not said(caplog, WRONG)
    again.round(6)
    assert again.look()[:2] == (1, 0)


def test_an_old_file_whose_card_counts_nothing_now_is_no_wrong_round(lib, caplog):
    old = Cards(lib)
    old.slots["r1.own"][:] = -1
    old.round(5)
    keep = {r: T._path(r) + ".old" for r in (1, 2)}
    for r, p in keep.items():
        os.rename(T._path(r), p)
    c = Cards(lib, seed=3)
    for r, p in keep.items():
        os.rename(p, T._path(r))                                      # these partners have not made their files yet: the ones there are an earlier start's
    c.round(5, only=(0,))
    assert c.look() == (0, 0, 1) and not said(caplog, WRONG)


def test_a_round_that_broke_off_leaves_no_tables_for_the_next(cards):
    class Off(Exception):
        pass

    def off():
        raise Off()

    with pytest.raises(Off):
        cards.round(5, stop=(2, off))
    cards.new()
    cards.round(6)
    assert cards.look() == (1, 0, 0) and not cards.host.held


def test_wrong_rounds_do_not_flood_the_log(cards, caplog):
    l, r, j = cards.lookup("own")
    cards.slots["own"][l, r, j] = -1
    for n in range(1, 9):
        cards.round(n)
        cards.look()
    assert len(said(caplog, WRONG)) == 1 and cards.host.watch.wrong == 8 and cards.host.watch.unsaid == 7
    cards.host.watch.last_wrong = -1e9
    cards.round(9)
    cards.look()
    assert "7 of them not named" in said(caplog, WRONG)[1]


def test_the_line_says_how_many_changes_were_looked_at_and_how_many_not(cards, monkeypatch, caplog):
    monkeypatch.setenv(T.ENV, "1000")
    cards.look()
    w = cards.host.watch
    for n in (7, 8, 9):
        cards.host.name(n)
    cards.round(7)
    cards.look()
    cards.round(9)
    cards.look()
    assert (w.good, w.at_change, w.not_at_change) == (2, 2, 0)
    monkeypatch.setattr(T, "ASKED_S", -1.0)
    cards.look()
    assert (w.at_change, w.not_at_change, w.asked) == (2, 1, {})
    monkeypatch.setattr(T, "ASKED_S", 10.0)
    w.said_at = -1e9
    cards.host.name(11)
    cards.round(11)
    cards.look()
    assert "the first round behind a change of the table: 3 of these looked at, 1 not" in said(caplog, GOOD)[-1]


def test_the_line_comes_again_while_there_is_something_new(cards, monkeypatch, caplog):
    """Whoever reads the log of a short run learns how many rounds were looked at, and how many could not be judged."""
    w, ran = cards.host.watch, [0]
    w.ran = lambda: ran[0]
    for n in range(1, 4):
        ran[0] = 10 * n
        cards.round(n)
        cards.look()
    assert len(said(caplog, GOOD)) == 1 and "(rounds looked at: 1 good, 0 wrong, 0 left out, of 10 that have run; every" in first(caplog, GOOD)
    w.said_at = -1e9
    cards.look()
    assert "round=3 rows=5" in said(caplog, GOOD)[1] and "(rounds looked at: 3 good, 0 wrong, 0 left out, of 30 that have run; every" in said(caplog, GOOD)[1]
    w.said_at = -1e9
    cards.look()
    assert len(said(caplog, GOOD)) == 2                               # (nothing new)
    monkeypatch.setattr(T, "WAIT_S", 0.0)
    cards.round(4, only=(0, 1))
    cards.look()
    assert "3 good, 0 wrong, 1 left out (rank 2: 1 times no counts), of 30 that have run" in said(caplog, GOOD)[2]


def test_rounds_written_over_before_anybody_looks_are_said(cards, monkeypatch, caplog):
    """Where every round is to be looked at. Nothing is wrong of them, but nobody has checked them."""
    w, ran, part = cards.host.watch, [0], T.SHARE * 97 // 100
    w.ran, lines = (lambda: ran[0]), lambda: said(caplog, "rounds were not judged")
    monkeypatch.setenv(T.ENV, "1")
    for ran[0], w.good, n in ((T.SHARE - 1, 0, 0), (T.SHARE, part, 0), (2 * T.SHARE, part + T.SHARE * 9 // 10, 1), (3 * T.SHARE, 2 * part + T.SHARE * 9 // 10, 1)):
        cards.look()
        assert len(lines()) == n, ran
    assert f"{T.SHARE // 10} of the last {T.SHARE} rounds were not judged" in lines()[0]
    monkeypatch.setenv(T.ENV, "17")
    ran[0] *= 9
    cards.look()
    assert len(lines()) == 1, "of these only some were to be looked at"


def test_a_count_that_looks_at_nothing_says_so(cards, monkeypatch, caplog):
    """The rounds run, and no record of one comes: no kernel in the recording, no file, whatever the reason."""
    w, ran, n = cards.host.watch, [0], T.EVERY * T.BLIND
    w.ran = lambda: ran[0]
    monkeypatch.setenv(T.ENV, str(T.EVERY))
    nobody = lambda: said(caplog, "nobody has checked a round for")  # noqa: E731
    for ran[0], lines in ((n, 0), (n + 1, 1), (2 * n, 1), (2 * n + 1, 2), (4 * n, 2), (4 * n + 1, 3)):
        cards.look()
        assert len(nobody()) == lines, ran
    assert f"for {n + 1} rounds, and every {T.EVERY}-th was to be looked at (rounds looked at: 0 good, 0 wrong, 0 left out)" in nobody()[0]
    cards.round(T.EVERY)
    assert cards.look() == (1, 0, 0)                                  # one is judged: from here on anew
    ran[0] += n
    cards.look()
    assert len(nobody()) == 3
    ran[0] += 1
    cards.look()
    assert len(nobody()) == 4
    monkeypatch.setenv(T.ENV, "0")                                    # (nobody is to look)
    ran[0] += 100 * n
    cards.look()
    cards.look()
    assert len(nobody()) == 4


def test_a_record_is_read_before_the_round_sixteen_later_writes_over_it():
    """Sixteen records for the rounds asked for by their number, sixteen for every n-th: a round takes 10 ms and more. (A look every 250 ms read some four of ten of them.)"""
    assert T.LOOK_S < 0.010 * T.RECENT / 2


def test_cards_that_counted_different_numbers_of_rows_are_told(cards, caplog):
    cards.round(5, only=(0, 1))
    for name in ("r2.own",):
        cards.slots[name], cards.weights[name] = cards.slots[name][:, :3], cards.weights[name][:, :3]
    cards.round(5, only=(2,))
    assert cards.look() == (0, 1, 0) and "rows by card: r0=5 r1=5 r2=3" in first(caplog, WRONG)


def test_what_does_not_fit_is_refused(cards, lib):
    ids, w = torch.zeros((9, K), dtype=torch.int32), torch.zeros((9, K))
    for bad in ((ids, w), (ids[:4], w[:3]), (ids[:4].long(), w[:4]), (ids[:4, :5], w[:4, :5]), (ids[:4], w[:4].double())):
        with pytest.raises(RuntimeError):
            cards.part[2].launch(0, [[bad]])
    with pytest.raises(RuntimeError, match="refused"):
        cards.part[2].launch(64, [[(ids[:4], w[:4])]])
    with pytest.raises(RuntimeError, match="65 layers"):
        T.Counter(lib, 5, layers=65, parts=1, max_rows=8, topk=K, ids=False, round_ptr=1, abort_ptr=1, stream_fn=lambda: 0)


def test_more_layers_than_one_launch_takes(lib):
    c = Cards(lib, layers=62, rows=2)
    c.look()
    c.round(3)
    assert c.look() == (1, 0, 0)
    c.slots["own"][61, 1] = -1
    c.slots["own"][3, 0] = -1
    c.round(4)
    assert c.look()[:2] == (1, 1)


def test_a_library_of_another_layout_and_the_two_switches(lib, monkeypatch, caplog):
    assert T.bind(object()) == "a library from before it"
    with monkeypatch.context() as m:
        m.setattr(T, "RECENT", 16)
        assert "is not this module's" in T.bind(lib)
    state = torch.zeros(8, dtype=torch.int64)
    make = lambda: T.for_partner(3, lib, layers=L, max_rows=8, topk=K, parts=1, state=state, stream_fn=lambda: 0)  # noqa: E731
    monkeypatch.setattr(T, "_LIB", None)
    assert make() is not None and "ON rank=3" in said(caplog, T.MARK)[-1] and T.pass_kernel() is lib
    monkeypatch.setenv(T.NODES_ENV, "0")
    assert make() is None and "OFF rank=3: FLLIPER_FORMHP_ROUND_TALLY_NODES=0" in said(caplog, T.MARK)[-1]
    monkeypatch.setenv(T.NODES_ENV, "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", "")
    assert make() is None and "no shared folder" in said(caplog, T.MARK)[-1]
    assert T.for_partner(3, None, layers=L, max_rows=8, topk=K, parts=1, state=state, stream_fn=lambda: 0) is None
    assert T.ENV in SW.NAMES and T.NODES_ENV not in SW.NAMES
    assert [T.every({T.ENV: v}) for v in ("", "0", "off", "7", "x", "-3")] == [1, 0, 0, 7, 1, 0] and T.every({}) == 1, "a round nobody has asked about may be wrong, and nothing says so"


# -- the whole Form B in one process ---------------------------------------------------------------------------------------------------------------------------------------------------------------
class Recorded:
    """The host as it runs a round on the card: its window's program, not the eager runtime."""

    def __init__(self, graph, rt):
        self.__dict__.update(graph=graph, rt=rt)

    def __getattr__(self, name):
        return getattr(self.rt, name)

    def __setattr__(self, name, value):
        setattr(self.rt, name, value)

    def moe_forward(self, layer, h, ids, w, shared_out=None):
        return self.graph.moe_forward(layer, h, ids, w, shared_out=shared_out)


class HostRows:
    """The host's share of the rows in host RAM (formhp_zc.ZcHost), only its split: of three rows one is the host's, one the first partner's. (Nobody computes them here: what is judged is the count.)"""

    enabled, cpu_ok, split_captured = True, True, False

    def announce(self, round_no, *, live=False):
        pass

    def split(self, layer, slots):
        none = torch.full_like(slots, -1)
        return torch.where((slots >= 0) & (slots % 3 == 0), slots, none), torch.where((slots >= 0) & (slots % 3 == 1), slots, none)

    def compute(self, layer, h, slots, w):
        pass

    def add(self, layer, h, slots, w, total):
        pass


class PartnerRows:
    """The first partner's share of them (formhp_zc.PeerZc): one table for all layers, as there."""

    fold_ok, ready, mine = False, True, 2

    def __init__(self, n):
        self.zc_out = torch.full((n,), -1, dtype=torch.int32)

    def apply_eager(self, layer, round_no, h, slots, w, partial):
        return partial

    def counted(self, layer, rows):
        return Z.PeerZc.counted(types.SimpleNamespace(zc_out=self.zc_out, k=kit.K), layer, rows)

    def layer(self, layer, h, slots, w, partial, round_t):
        self.zc_out[: slots.numel()] = torch.where((slots >= 0) & (slots % 3 == self.mine), slots, torch.full_like(slots, -1)).reshape(-1)


class PartnerShare(PartnerRows):
    """The same rows where the host deals them out (formhp_ram_share.PeerShare): it says itself which places its kernel took."""

    def counted(self, layer, rows):
        from flliper.srt.layers.moe.formhp_ram_share import PeerShare

        return PeerShare.counted(types.SimpleNamespace(mine_buf=self.zc_out, K=kit.K), layer, rows)


def test_every_copy_of_the_simulated_library_keeps_its_own_words(lib):
    """A partner's copy is its card. What g++ makes one for the whole process (nm: u) both partners would write at once (conftest.py: SIM_DEFS)."""
    out = subprocess.run(["nm", "-C", lib._name], capture_output=True, text=True, check=True).stdout
    assert "formhp_round_tally_launch" in out
    assert [x for x in out.splitlines() if x.split()[1:2] == ["u"]] == []


@pytest.fixture(params=[PartnerRows, PartnerShare], ids=["reads them itself", "is dealt them"])
def rows_in_ram(request, monkeypatch):
    """The partner of seat 0 reads rows in host RAM itself, from its first round on."""
    real, made = pp.attach_prearmed, {}

    def attach(lib, w, **kw):
        rank = min(w.world.peers)
        peer = w.world.peers[rank]
        peer.zc = made["zc"] = request.param(int(peer.exchange.geometry.max_decode_rows) * kit.K)
        out = real(lib, w, **kw)
        tm = peer.tier_map

        def classify_all(layer, ids):
            tier, by = tm.tier_of[layer][ids.long()], torch.full((4, *ids.shape), -1, dtype=torch.int32)
            for t in range(3):
                by[t] = torch.where(tier == t, tm.slot_of[layer][ids.long()], -1)
            by[TIER_CPU] = torch.where(tier == TIER_CPU, tm.cpu_row[layer][ids.long()], -1)
            return by

        out[rank].classify_all = classify_all
        return out

    monkeypatch.setattr(pp, "attach_prearmed", attach)
    return made


@pytest.fixture
def flip(lib, world, fabric_window_pointers, monkeypatch):  # noqa: F811
    FR.pg.check_abi(lib)
    vp, i32 = ctypes.c_void_p, ctypes.c_int32
    lib.formhp_sim_peer_wait.argtypes = [FR.pg.PeerEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [FR.pg.PeerEndpointC, vp, i32, i32, i32]
    lib.formhp_sim_peer_arm_wait.argtypes = [FR.pg.PeerEndpointC, vp, vp, vp, i32, i32, vp, vp, i32]
    lib._sim_path = lib._name
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL", "0")
    monkeypatch.setattr(T, "WAIT_S", 2.0)
    monkeypatch.setattr(gw.ReferenceGraphBackend, "lib", lib, raising=False)
    monkeypatch.setattr(T, "for_partner", lambda *a, _real=T.for_partner, **kw: (_real(*a, **kw), setattr(T, "_LIB", None))[0])      # (what is remembered in the end is the host's)
    seen = []
    make = lambda **kw: (seen.append(world(**kw)), seen[0])[1]  # noqa: E731
    try:
        f = FR.Flip(make, lib)
    except Exception as exc:
        raise AssertionError(f"the world does not start: {seen and seen[0].world.errors}") from exc
    graph, be = pp.attach(f.w)
    be.deadline_s = 60.0                                              # (the cards' kernels are threads here: on a busy machine a round may take seconds)
    f.host = Recorded(graph, f.w.host)
    f.count = graph.window.count
    assert f.count is not None and all(gr.count is not None for gr in f.grs.values())
    for gr in f.grs.values():
        gr.liveness_every_s = 0.3
        if hasattr(gr, "reads_stamp"):
            gr.reads_stamp = False                                    # (a kernel that cannot read a record's round: armed blind, as every card was)
    f.count.watch.look()
    yield f
    FR.TG.reset_for_tests()


def looked(f):
    """A partner counts its last layer behind its answer: the host may be done before."""
    w = f.count.watch
    w.look()
    while w.waiting:
        time.sleep(0.02)
        w.look()
    return w.good, w.wrong


def test_rounds_of_the_real_window_and_the_real_partners_come_out(flip, caplog):
    f = flip
    assert T.pass_kernel() is not None, "the wide passes are counted by the same library"
    for i, rows in enumerate((3, 3, 2, 3, 1, 4, 3)):
        assert not f.round(rows).bad
        assert looked(f)[1] == 0
    assert looked(f)[0] >= 4, "a card that gives a round up serves it without its recording: only those are missing"
    assert f.count.watch.ran() >= 7
    for i in range(2):                                                # switches as they are meant to be: no round is wrong, and the count says so, too
        FR._armed(f)
        f.switch_during(3, 1, tier=TIER_PEER1 if i else TIER_PEER2)
        assert not f.round(3).bad
        f.settled(i + 1)
        looked(f)
    assert looked(f)[1] == 0 and not said(caplog, WRONG)
    f.w.close()


def test_a_short_piece_of_a_prompt_is_looked_at_whatever_its_number(flip, monkeypatch):
    """It comes through the window's eager twin, one round of its own: not the sixteenth part of them, all."""
    f = flip
    monkeypatch.setenv(T.ENV, "1000000")
    looked(f)
    before = looked(f)[0]
    for _ in range(3):
        assert not f.round(3).bad
        looked(f)
    assert looked(f) == (before + 3, 0)
    f.w.close()


@pytest.mark.parametrize("tier", [TIER_PEER1, TIER_PEER2])
def test_a_card_that_was_armed_blind_behind_a_runs_end_is_found_in_the_layers_it_spoils(flip, caplog, tier, monkeypatch):
    f = flip
    monkeypatch.setenv(T.ENV, "1000000")                              # no round's number asks for it, and these are no pieces of a prompt: only the changed table does
    monkeypatch.setattr(T.HostCounter, "name", lambda self, n, _real=T.HostCounter.name: _real(self, n) if sys._getframe(1).f_code.co_name == "look_at" else None)
    f.count.watch.look()
    assert not f.round(3).bad
    cells = f.cells(tier=tier)
    f.pending = cells
    assert not f.round(3, at={1: lambda: f.hc.send(cells, FC.tier_map_digest(f.tm, extra=np.asarray(cells, np.int64)), stamp=int(f.host.round_no) + 3)}).bad
    FR._armed(f)
    looked(f)
    assert not said(caplog, WRONG)
    n = int(f.host.round_no)
    assert f.hc.restamp_now()                                         # the RUN ends: the record is due at once, and the host's own table turns over with it
    f.edit()
    bad = f.round(3, check=False).bad
    assert bad, "the case must be a real one: a card serves this round on its old table"
    looked(f)
    msg = once(caplog, WRONG)
    layers = sorted({layer for _r, layer in bad})
    assert f"round={n} " in msg and f"of {kit.L} layers ({','.join(map(str, layers))})" in msg, (msg, bad)
    assert "0 times (nobody)" in msg or "2 times (own," in msg
    f.w.close()


def test_rows_in_host_ram_that_the_cards_read_themselves_are_counted_too(rows_in_ram, flip, caplog, monkeypatch):
    """.. and the guard that ends the answers of a wrong round (FORMHP-WRONG-SUM) hears of one: it knows only what the counters of all cards say."""
    from flliper.srt import formhp_wrong_sum as WS

    monkeypatch.delenv(WS.ENV, raising=False)
    WS.reset_for_tests()
    f, zc = flip, rows_in_ram["zc"]
    f.host.graph.window.zc = HostRows()
    seen = set()
    for _ in range(4):
        f.round(3, check=False)
        looked(f)
        index = (int(f.host.round_no) - 1) & 15
        rec, theirs = f.count.watch.own.record(index, int(f.host.round_no) - 1), f.count.watch.rings[min(f.grs)].record(index, int(f.host.round_no) - 1)
        seen |= {name for name, x, p in (("own", rec, 1), ("door", rec, 2), ("zc", rec, 3), ("r1.zc", theirs, 1)) if x is not None and x["digits"][:, p].any()}
    assert seen == {"own", "door", "zc", "r1.zc"}, "each of them has to have had something to count"
    assert looked(f)[0] >= 3 and looked(f)[1] == 0 and not said(caplog, WRONG)
    assert all(gr.count is not None for gr in f.grs.values()) and not said(caplog, "OFF rank=") and not WS.pending()
    zc.mine = 1                                                       # the partner goes by another table than the host
    for _ in range(3):
        f.round(3, check=False)
        looked(f)
    msg = first(caplog, WRONG)
    assert "0 times (nobody)" in msg and f"2 times (zc,r{min(f.grs)}.zc)" in msg or f"2 times (zc,r{min(f.grs)}.zc)" in msg
    assert WS.pending(), "the counters found it and the guard did not hear of it"
    f.w.close()
    WS.reset_for_tests()


def test_whoever_reads_rows_in_host_ram_for_a_partner_tells_the_counter_which():
    """A partner's rounds hold one object for the rows it reads out of host RAM, and there are several kinds (formhp_zc.PeerZc, formhp_ram_share.PeerShare, formhp_v100_zc.V100Zc). One that did not know ``counted`` switched
    the counter off at the first layer, on both cards of a running server."""
    import ast
    import pathlib

    from flliper.srt.layers.moe import formhp_zc

    seen = {}
    for p in sorted(pathlib.Path(formhp_zc.__file__).parent.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        if "def apply_eager" in text:
            for c in ast.walk(ast.parse(text)):
                names = {f.name for f in c.body if isinstance(f, ast.FunctionDef)} if isinstance(c, ast.ClassDef) else set()
                if "apply_eager" in names:
                    seen[c.name] = "counted" in names
    assert {"PeerZc", "PeerShare", "V100Zc"} <= set(seen) and all(seen.values()), seen


def test_a_count_that_cannot_be_launched_ends_itself_and_changes_no_answer(flip, caplog):
    f = flip
    f.count.counter.lib = types.SimpleNamespace(formhp_round_tally_launch=lambda *a: 4)
    next(iter(f.grs.values())).count.lib = f.count.counter.lib
    for _ in range(3):
        assert not f.round(3).bad
    assert f.host.graph.window.count is None and next(iter(f.grs.values())).count is None
    assert len(said(caplog, "OFF rank=")) == 2 and "the kernel was refused: 4" in first(caplog, "OFF rank=")
    loud = [r for r in caplog.records if "OFF rank=" in r.getMessage()]
    assert all(r.levelname == "ERROR" and "FORMHP-WRONG-SUM sees no wrong one" in r.getMessage() for r in loud), "a counter nobody switched off is gone and the log does not say so aloud"
    f.w.close()


def test_a_partner_answers_before_it_counts():
    """The answer is what the host waits for; the tables are still the layer's behind it (the next layer's wait writes them)."""
    from flliper.srt import formhp_peer_graph as PG

    log, rows, hidden = [], 3, 8
    kern = types.SimpleNamespace(wait=lambda layer, *a: log.append(("wait", layer)), put=lambda layer, part: log.append(("put", layer)))
    rt = types.SimpleNamespace(my_tier=1, experts=lambda layer, h, slots, w: (log.append(("experts", layer)), torch.zeros((rows, hidden)))[1])
    slots = torch.zeros((rows, kit.K), dtype=torch.int32)
    gr = types.SimpleNamespace(peer=rt, kernels=kern, hidden=hidden, layers=2, prearm_capable=False, reset_stats=lambda: None, classify=lambda layer, ids: slots, zc=None, src_bf16=False,
                               snapshot=lambda: log.append(("end", 2)), h_buf=torch.zeros((rows, hidden), dtype=torch.bfloat16), ids_buf=torch.zeros((rows, kit.K), dtype=torch.int32),
                               w_buf=torch.ones((rows, kit.K)), count=object(), count_layer=lambda layer, s, w, zc: log.append(("count", layer) if s is slots else ("other", layer)))
    PG.PeerRoundProgram(gr, rows).run()
    assert log == [(what, layer) for layer in range(2) for what in ("wait", "experts", "put", "count")] + [("end", 2)]


# -- the owner table of the CPU rows changes under a running round -------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("done", [0, 1, 2, 3, 4])
def test_an_owner_plan_that_reaches_a_running_round_is_found_in_the_layers_it_reaches(lib, caplog, done):
    """Four layers, sixteen CPU rows each; behind ``done`` of them the host's table turns over, while the 3080s go by the table the round was announced with. ``done`` = 4: the plan came behind the round."""
    layers, rows = 4, 16
    _a, sh, zc, tier, cpu_row, heat = W._world(L=layers, R=rows)
    zc.stage_measured = False
    plan = lambda h: zc.plan(h, tier, cpu_row, tier_cpu=3, rows=48, door=dict(W.BS6_DOOR))  # noqa: E731
    plan(heat)
    other = heat.copy()
    other[:, -rows:] = other[:, -rows:][:, ::-1]
    slots = np.random.default_rng(done).integers(-1, rows, size=(layers, 6, W.TOPK)).astype(np.int32)
    w = torch.rand(6, W.TOPK)
    state = torch.zeros(8, dtype=torch.int64)
    state[0] = 7
    make = lambda r, parts, ids: T.Counter(lib, r, layers=layers, parts=parts, max_rows=8, topk=W.TOPK, ids=ids, round_ptr=state.data_ptr(), abort_ptr=state.data_ptr() + 8, stream_fn=lambda: 0)  # noqa: E731
    host, part = T.HostCounter(make(0, 4, True), (1, 2)), {r: make(r, 2, False) for r in (1, 2)}
    host.watch.look()
    zc.announce(7)
    spoiled = []
    for l in range(layers):
        if l == done:
            plan(other)
        door, mine, p1, p2 = W._partition(zc, sh, 7, l, slots[l], True)
        if (sum((x >= 0).astype(int) for x in (door, mine, p1, p2)) != (slots[l] >= 0)).any():
            spoiled.append(l)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x).astype(np.int32))  # noqa: E731
        none = torch.full((6, W.TOPK), -1, dtype=torch.int32)
        for r, x in ((1, p1), (2, p2)):
            part[r].launch(l, [[(none, w), (t(x), w)]])
        host.layer(l, ((t(slots[l]), w), (none, w), (t(door), w), (t(mine), w)))
    host.watch.look()
    assert bool(spoiled) == (done < layers), "the case must be a real one"
    msgs = said(caplog, WRONG)
    assert (host.watch.good, host.watch.wrong) == ((0, 1) if spoiled else (1, 0))
    assert not spoiled and not msgs or f"of 4 layers ({','.join(map(str, spoiled))})" in msgs[0]


def test_what_a_v100_reads_out_of_host_ram_is_told_by_its_own_table():
    from flliper.srt.layers.moe.formhp_v100_zc import V100Zc

    z = types.SimpleNamespace(src={0: None, 2: None}, ids=torch.arange(8 * K, dtype=torch.int32), k=K, lut=torch.tensor([0, 1, -1], dtype=torch.int32))
    ids, lut = V100Zc.counted(z, 2, 3)
    assert ids.shape == (3, K) and ids.data_ptr() == z.ids.data_ptr() and lut is z.lut
    assert V100Zc.counted(z, 1, 3) is None, "a layer without such rows: its table is still the layer's before"


def test_a_change_of_the_table_names_its_round_and_a_preparation_does_not(cards, monkeypatch):
    """The real sender: what it says to the count is the round the record becomes due at."""
    said_ = []
    real = T.look_at
    monkeypatch.setattr(T, "look_at", lambda r: said_.append(r() if callable(r) else r))

    def sent(**kw):
        said_.clear()
        hc = FC.HostControl(CL._Ex())
        hc.round_fn = lambda: 7
        hc.send(np.zeros((1, FC.CELL_WORDS), np.int32), b"\x01" * 8, **kw)
        return hc

    hc = sent(kind=FC.KIND_COMMIT, stamp=9)
    assert said_ == [9]
    assert hc.restamp_now() and said_ == [9, 7]                       # the RUN ended before it: due at once, for the round that comes next
    sent(kind=FC.KIND_COMMIT)
    assert said_ == [7]
    sent(kind=FC.KIND_LAND, job=3)
    assert said_ == [7]
    sent(kind=FC.KIND_PREPARE, job=3)
    assert said_ == [], "a preparation changes no table"
    monkeypatch.setattr(T, "look_at", real)
    monkeypatch.setattr(T, "_HOST", cards.host)
    cards.host.watch.n = 16
    T.look_at(37)
    T.look_at(lambda: 38)
    T.look_at("nothing")
    assert [int(r.ask[1 + n]) for r in (cards.host.watch.own, *cards.host.watch.rings.values()) for n in (37, 38)] == [38, 39] * 3
    monkeypatch.setattr(T, "_HOST", None)
    T.look_at(5)


# -- a V100's round ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("body", ["_round_body", "_cold_body"])
def test_a_v100s_recorded_round_counts_behind_every_answer(lib, body, caplog):
    from flliper.srt.layers.moe.formhp_v100_peer import V100Peer

    log = []
    p = V100Peer.__new__(V100Peer)
    p.rank, p.stream, p.ep = 2, types.SimpleNamespace(cuda_stream=0), types.SimpleNamespace(trace=None)
    p.d_state, p.h_state = torch.zeros(16, dtype=torch.int64), torch.zeros(16, dtype=torch.int64)
    p.d_state[0] = 9
    p.g = types.SimpleNamespace(layers_per_round=L, top_k=K)
    p.h_buf, p.ids_buf, p.w_buf = torch.zeros(8, 16, dtype=torch.bfloat16), torch.zeros((8, K), dtype=torch.int32), torch.zeros((8, K))
    p.arm, p.words = torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.int64)
    p.trace = p.h_trace = None
    places = torch.full((L, E), -1, dtype=torch.int32)
    for l in range(L):
        places[l, l::3] = 5                                           # (each layer has experts of its own there)
    ids = torch.from_numpy(np.random.default_rng(1).integers(0, E, (L, ROWS, K)).astype(np.int32))
    w = torch.rand(L, ROWS, K)
    now = []

    def request(layer):
        now[:] = [layer]
        p.ids_buf[:ROWS], p.w_buf[:ROWS] = ids[layer], w[layer]

    p.K = types.SimpleNamespace(wait=lambda ep, layer, *a: (request(layer), log.append(("wait", layer))), arm_wait=lambda *a: (request(0), log.append(("wait", 0))),
                                put=lambda ep, layer, *a: log.append(("put", layer)), lib=lib)
    p.lib = types.SimpleNamespace(work_for=lambda R: None, decode_into=lambda wk, layer, h, i, ww: h, g2l=places, li={l: l for l in range(L)}, layers=list(range(L)))
    p.count = T.for_partner(2, lib, layers=L, max_rows=8, topk=K, parts=1, state=p.d_state, stream_fn=lambda: 0)
    real = p.count.launch
    p.count.launch = lambda layer, tables: (log.append(("count", layer)), real(layer, tables))
    if body == "_cold_body":
        request(0)
    getattr(p, body)(ROWS)
    assert [x for x in log if x[0] != "wait"] == [(what, l) for l in range(L) for what in ("put", "count")]
    rec = T.Ring.open(2)
    assert rec is not None                                            # (opened as the host does: what was there before is forgotten)
    getattr(p, body)(ROWS) if body == "_round_body" else (request(0), p._cold_body(ROWS))
    got = rec.record(9 & 15, 9)
    want = [[sum(1 << (2 * j) for j in range(K) if int(places[l, ids[l, r, j]]) >= 0) for r in range(ROWS)] for l in range(L)]
    assert got["digits"][:, 0].tolist() == want
    p.count.lib = types.SimpleNamespace(formhp_round_tally_launch=lambda *a: 4)
    p.count.launch = real
    log.clear()
    if body == "_cold_body":
        request(0)
    getattr(p, body)(ROWS)                                            # a launch that is refused: the round goes on, the count is over
    assert p.count is None and [x for x in log if x[0] == "put"] == [("put", l) for l in range(L)]
