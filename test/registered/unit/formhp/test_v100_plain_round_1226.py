# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PLAIN-ROUND (flliper.srt.formhp_peer_graph, formhp_peer_loop.cpp): a partner card replays a round without the steps for experts in host RAM where the host gives it none, and never where it gives it one.

Three worlds: the C++ round driver alone with a board made here, for every way a board can read; the whole Form B in one process (the real host window, two real partner runtimes on their threads, the real
C++ driver, the counting kernel), where a wrong pick makes a wrong sum; the capture on the fake CUDA graphs of test_formhp_ladder3080b_1110."""
from __future__ import annotations

import inspect
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_ladder3080b_1110 as LAD
import test_formhp_peerloop_1027 as PL
import test_formhp_peerpipe_1026 as pp
import test_v100_round_tally_1225 as RT
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_model_switches as MS
from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt import formhp_plan as fp
from flliper.srt.formhp_graph_guard import as_device_kernel
from flliper.srt.formhp_placement import TIER_CPU
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

lib, _env, flip, world, fabric_window_pointers = RT.lib, RT._env, RT.flip, pp.world, pp.fabric_window_pointers
ME, OTHER = Z.OWNER_PEER1, Z.OWNER_PEER1 + 1


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(pg.PLAIN_ENV, "1")


# -- the C++ driver and a board ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Board:
    """The host's announcements and its two owner tables (formhp_peer_cold.ColdShare's words)."""

    def __init__(self, layers=4, rows=9):
        self.zc_ring, self.zc_owner = np.zeros(Z.ZC_RING, np.int64), np.zeros((2, layers, rows), np.int8)

    def announce(self, round_no, table):
        self.zc_ring[round_no % Z.ZC_RING] = ((round_no + 1) << 1) | table


@pytest.fixture
def driver():
    made = []

    def make(board=None, me=ME):
        b = PL.Bench()
        made.append(b)
        b.ran = []
        for rows in (8, 16):
            b.register(rows, lambda: b.set_started(b.next + 1), lambda r=rows: b.ran.append(("full", r)))
        if board is not None:
            b.loop.set_board(board.zc_ring, board.zc_owner, me)
        b.loop.set_plain(8, b.drv.register(lambda: b.ran.append(("plain", 8))))

        def serve(round_no, rows=8):
            b.next = round_no
            assert b.loop.submit(round_no, rows, (-1, 0, -1)) == 0
            assert b.loop.wait(5.0).status == pg.LOOP_SERVED
            return b.ran.pop()[0]

        b.serve = serve
        return b

    yield make
    for b in made:
        b.close()


def _picks(board, me=ME):
    """Python's own driver's answer, from the same words."""
    gr = types.SimpleNamespace(zc=types.SimpleNamespace(share=board, me=me))
    return lambda round_no: "plain" if pg.FormhpPeerGraphRuntime._nothing_in_ram(gr, round_no) else "full"


def test_which_recording_a_round_takes(driver):
    b = Board()
    d, py = driver(b), _picks(b)
    both = lambda n: (d.serve(n), py(n))  # noqa: E731
    assert both(5) == ("full", "full"), "the host has not announced this round"
    b.announce(5, 0)
    assert both(5) == ("plain", "plain"), "... it has, and the table is empty"
    b.zc_owner[0, 2, 3] = OTHER
    b.zc_owner[1, 0, 0] = ME
    assert both(5) == ("plain", "plain"), "somebody else's rows, and a row of mine in the table that is not in force"
    b.announce(6, 1)
    assert both(6) == ("full", "full"), "the other table names me"
    b.zc_owner[1, 0, 0] = 0
    b.zc_owner[1, -1, -1] = ME
    assert both(6) == ("full", "full"), "... in its last place"
    b.zc_owner[1, -1, -1] = 0
    assert both(6) == ("plain", "plain")
    assert both(6 + Z.ZC_RING) == ("full", "full"), "the entry in its place of the ring is an older round's"
    assert d.loop.stats()["plain"] == 3 and d.loop.stats()["served"] == 7


def test_the_two_drivers_read_the_board_alike(driver):
    rng = np.random.default_rng(3)
    b = Board(3, 5)
    d, py = driver(b), _picks(b)
    seen = set()
    for n in range(80):
        b.zc_owner[:] = np.where(rng.random(b.zc_owner.shape) < 0.04, rng.choice([ME, OTHER, OTHER + 1], b.zc_owner.shape), 0)
        if rng.random() < 0.8:
            b.announce(n, int(rng.integers(2)))
        got = d.serve(n)
        seen.add(got)
        assert got == py(n), n
    assert seen == {"plain", "full"}


def test_without_a_board_or_a_second_recording_it_is_the_full_one(driver):
    b = Board()
    b.announce(1, 0)
    assert driver(None).serve(1) == "full"
    d = driver(b)
    assert d.serve(1, 16) == "full" and d.serve(1) == "plain", "16 rows have no second recording"
    d.loop.set_plain(8, None)
    assert d.serve(1) == "full", "taken out of use"
    with pytest.raises(Exception, match="board's words"):
        d.loop.set_board(b.zc_ring.astype(np.int32), b.zc_owner, ME)
    with pytest.raises(Exception, match="returned -2"):
        d.loop.set_plain(pg.LOOP_MAX_ROWS + 1, 1)


# -- the whole Form B in one process ----------------------------------------------------------------------------------------------------------------------------------------------------------------
class Ram:
    """The experts in host RAM, computed as every other one of the kit; ``owner``: whose they are by the board."""

    enabled, cpu_ok, split_captured, fold_ok, ready = True, True, False, False, True

    def __init__(self, share, me, w):
        self.share, self.me, self.w, self.sel, self.did, self.asked, self.silent = share, me, w, 0, 0, 0, False
        self.k, self.zc_out = kit.K, torch.full((64 * kit.K,), -1, dtype=torch.int32)

    def _sum(self, layer, h, slots, wt, total):
        out = torch.zeros(h.shape[0], kit.H)
        for t, j in torch.nonzero(slots >= 0).tolist():
            out[t] += wt[t, j] * self.w.arenas[TIER_CPU].apply(layer, int(slots[t, j]), h[t:t + 1].float())[0]
            self.did += 1
        total.add_(out)

    # the partner's side (formhp_zc.PeerZc): after the announcement of the round it is in
    def layer(self, layer, h, slots, wt, partial, round_t):
        self.asked += 1
        mine = torch.from_numpy(Z.peer_split_reference(self.share.zc_ring, self.share.zc_owner, int(round_t[0]), layer, slots.numpy(), self.me).copy())
        self.zc_out[: mine.numel()] = mine.reshape(-1)
        self._sum(layer, h, mine, wt, partial)

    counted = Z.PeerZc.counted

    def apply_eager(self, layer, round_no, h, slots, wt, partial):
        raise AssertionError("no round of these is served without a recording")


class HostRam(Ram):
    """The host's side (formhp_zc.ZcHost): what the table in force gives anybody leaves the request to the CPU, its own share it computes."""

    def announce(self, round_no, *, live=False):
        if not self.silent:
            self.share.zc_ring[round_no % Z.ZC_RING] = ((round_no + 1) << 1) | self.sel

    def split(self, layer, slots):
        none = torch.full_like(slots, -1)
        own = torch.from_numpy(self.share.zc_owner[self.sel, layer].astype(np.int64))[slots.clamp(min=0).long()]
        if self.silent:
            return slots, none
        return torch.where((slots >= 0) & (own == 0), slots, none), torch.where((slots >= 0) & (own == self.me), slots, none)

    def compute(self, layer, h, slots, wt):
        pass

    def add(self, layer, h, slots, wt, total):
        self._sum(layer, h, slots, wt, total)


@pytest.fixture
def ram(monkeypatch):
    """Both partners on the C++ driver, the one of seat 0 with a share of the rows in host RAM and rounds of 3 rows recorded twice."""
    made = types.SimpleNamespace()
    # (the kit's placement begins with experts in host RAM: the rule for that has a test of its own)
    monkeypatch.setattr(pg, "peer_plain_rows", lambda rows, windows, zc, tier_of, _real=pg.peer_plain_rows: _real(rows, windows, zc, torch.zeros_like(tier_of)))

    def attach(sim, w, **kw):
        made.share, made.w = Board(kit.L, kit.E), w
        made.host = HostRam(made.share, Z.OWNER_HOST, w)
        rank = min(w.world.peers)
        peer = w.world.peers[rank]
        made.zc = peer.zc = Ram(made.share, ME, w)
        out = {}
        for r, p in w.world.peers.items():
            gr = pg.FormhpPeerGraphRuntime(p, kernels_factory=lambda ep, _l=pp._peer_lib(sim, r): pp.PrearmSimKernels(_l, ep, (8, 16)), prearm=True, peer_loop=True, windows=(3,))
            assert gr.loop is not None and not gr.arm_in_body, gr.loop_why

            def classify_all(layer, ids, tm=p.tier_map):
                tier, by = tm.tier_of[layer][ids.long()], torch.full((4, *ids.shape), -1, dtype=torch.int32)
                for t in range(3):
                    by[t] = torch.where(tier == t, tm.slot_of[layer][ids.long()], -1)
                by[TIER_CPU] = torch.where(tier == TIER_CPU, tm.cpu_row[layer][ids.long()], -1)
                return by

            gr.classify_all = classify_all
            p.experts = as_device_kernel(p.experts)
            ok, why = gr.prearm_selftest()
            assert ok, why
            gr.prearm_ok, p.graph, out[r] = True, gr, gr
        made.gr = out[rank]
        assert sorted(made.gr.plain_programs) == [3] and not out[max(out)].plain_programs, "a card without the steps records nothing twice"
        return out

    monkeypatch.setattr(pp, "attach_prearmed", attach)
    return made


def _plain(ram):
    return ram.gr.loop.stats()["plain"]


def _owners(ram, table, to):
    """The host's next plan: every third row in RAM of every layer to ``to`` (0: nobody), the others to nobody; then the table is in force."""
    ram.share.zc_owner[table] = 0
    if to:
        ram.share.zc_owner[table, :, ::3] = to
    ram.host.sel = table


def test_the_sums_are_right_with_and_without_experts_in_host_ram(ram, flip, caplog):
    f = flip
    f.host.graph.window.zc = ram.host
    n0, asked = _plain(ram), ram.zc.asked
    f.round(3), f.round(3)
    assert _plain(ram) == n0 + 2 and ram.zc.asked == asked, "nothing in RAM for this card: both rounds without the steps"
    _owners(ram, 1, ME)
    did = ram.zc.did
    f.round(3), f.round(3)
    assert _plain(ram) == n0 + 2 and ram.zc.did > did and ram.zc.asked == asked + 2 * kit.L, "it has some: the steps ran, and the sums are the reference's (f.round)"
    _owners(ram, 0, Z.OWNER_HOST)
    did, own = ram.zc.did, ram.host.did
    ram.zc.zc_out.fill_(0)                                             # (what an earlier round left there: a round without the steps counts none of it)
    f.round(3)
    assert _plain(ram) == n0 + 3 and ram.zc.did == did and ram.host.did > own, "only the host has some"
    _owners(ram, 1, 0)
    f.round(2)
    assert _plain(ram) == n0 + 3, "two rows are recorded once"
    f.round(3)
    assert _plain(ram) == n0 + 4
    ram.host.silent = True
    f.round(3)
    assert _plain(ram) == n0 + 4, "a round nobody announced"
    ram.host.silent = False
    RT.looked(f)
    assert RT.looked(f)[0] >= 4 and RT.looked(f)[1] == 0 and not RT.said(caplog, RT.WRONG), "every lookup was computed once, in both kinds of round"
    f.w.close()


def test_the_switch_file_takes_the_second_recording_out_of_use_and_back(ram, flip, monkeypatch, caplog):
    f = flip
    f.host.graph.window.zc = ram.host
    n0 = _plain(ram)
    f.round(3)
    assert _plain(ram) == n0 + 1
    monkeypatch.setenv(pg.PLAIN_ENV, "0")
    f.round(3), f.round(3)                                             # (the first of them may have been armed before the switch turned)
    n1 = _plain(ram)
    f.round(3), f.round(3)
    assert _plain(ram) == n1 and n1 <= n0 + 2 and "is replayed with the steps for them" in RT.first(caplog, "FORMHP-PLAIN-ROUND rank")
    monkeypatch.setenv(pg.PLAIN_ENV, "1")
    f.round(3), f.round(3), f.round(3)
    assert _plain(ram) >= n1 + 2
    f.w.close()


def test_a_hand_over_that_fails_raises_nothing_and_takes_them_all_back(caplog):
    """(What it raised would end the round driver at the start, the partner's thread in the running server.)"""
    taken = {8: "old", 16: "old"}

    def refuse(*a):
        raise RuntimeError("no such board")

    fake = types.SimpleNamespace(loop=types.SimpleNamespace(set_board=refuse, set_plain=taken.__setitem__), zc=types.SimpleNamespace(share=Board(), me=ME), exchange=types.SimpleNamespace(rank=2),
                                 plain_programs={8: 1, 16: 1}, plain_graphs={8: 1, 16: 1}, plain_now=True)
    try:
        pg.FormhpPeerGraphRuntime._register_plain(fake)
    except RuntimeError:
        pytest.fail("the round driver goes with them")
    assert taken == {8: None, 16: None} and not fake.plain_programs and not fake.plain_graphs and not fake.plain_now
    assert "rank 2" in RT.once(caplog, "FORMHP-PLAIN-ROUND OFF") and "no such board" in RT.first(caplog, "FORMHP-PLAIN-ROUND OFF")


def test_a_driver_that_does_not_take_them_keeps_the_rounds_with_the_steps(ram, flip, monkeypatch, caplog):
    f, gr = flip, ram.gr
    f.host.graph.window.zc = ram.host
    n0, asked = _plain(ram), ram.zc.asked
    f.round(3)
    assert _plain(ram) == n0 + 1

    def refuse(*a):
        raise RuntimeError("no such board")

    monkeypatch.setattr(gr.loop, "set_board", refuse)
    monkeypatch.setenv(pg.PLAIN_ENV, "0")                              # (the switch is what makes the runtime hand them over once more)
    f.round(3), f.round(3)
    monkeypatch.setenv(pg.PLAIN_ENV, "1")
    n1, served = _plain(ram), gr.loop.stats()["served"]
    f.round(3), f.round(3)
    assert _plain(ram) == n1 and gr.loop is not None and gr.loop.stats()["served"] > served and ram.zc.asked > asked, "the C++ driver goes on, with the steps"
    assert "no such board" in RT.once(caplog, "FORMHP-PLAIN-ROUND OFF") and not gr.plain_programs
    f.w.close()


def test_pythons_own_driver_picks_by_the_same_board(ram, flip, monkeypatch):
    """Without the C++ driver: a round that waits for its request is launched behind the announcement, one that is armed before it runs the steps."""
    gr, went = ram.gr, []
    launch = lambda side: (pg.FormhpPeerGraphRuntime._launch(gr, 3, side=side, failed=[])[0].wait(5.0), went.pop())[1]  # noqa: E731
    flip.w.world.stop.set()                                            # (the partners' own threads are through)
    for t in flip.w.world.threads:
        t.join(5.0)
    monkeypatch.setattr(gr.programs[3], "run", lambda: went.append("full"))
    monkeypatch.setattr(gr.plain_programs[3], "run", lambda: went.append("plain"))
    n = int(gr.peer._cursor.round)
    ram.share.zc_owner[:] = 0
    ram.share.zc_ring[:] = 0
    assert launch(False) == "full"
    ram.share.announce(n, 0)
    assert launch(False) == "plain" and launch(True) == "full"
    ram.share.zc_owner[0, 1, 2] = ME
    assert launch(False) == "full"
    flip.w.close()


# -- what is recorded, and what the plan books for it -----------------------------------------------------------------------------------------------------------------------------------------------
def test_which_row_counts_are_recorded_twice(monkeypatch):
    zc, none, some = object(), torch.zeros(2, 4), torch.tensor([[0, 1, 2, 0], [0, TIER_CPU, 0, 0]])
    rows = tuple(range(1, 65))
    assert pg.peer_plain_rows(rows, range(8, 65, 8), zc, none) == (8, 16, 24, 32, 40, 48, 56, 64)
    assert pg.peer_plain_rows(rows, range(5, 65, 5), zc, none) == tuple(range(5, 5 * fp.PEER_PLAIN_ROUNDS + 1, 5)), "no more than the plan books"
    assert pg.peer_plain_rows((1, 2, 3, 16), (8, 16), zc, none) == (16,)
    assert pg.peer_plain_rows(rows, (8,), None, none) == pg.peer_plain_rows(rows, (), zc, none) == ()
    assert pg.peer_plain_rows(rows, (8,), zc, some) == (), "a placement that begins with experts in host RAM"
    monkeypatch.setenv(pg.PLAIN_ENV, "0")
    assert pg.peer_plain_rows(rows, (8,), zc, none) == ()


def test_the_windows_of_a_launch():
    sa = types.SimpleNamespace(speculative_algorithm="DFLASH", speculative_num_draft_tokens=8, max_running_requests=8)
    assert fc.peer_windows_for(sa) == tuple(range(8, 65, 8))
    assert fc.peer_windows_for(types.SimpleNamespace(speculative_algorithm=None, max_running_requests=3)) == (1, 2, 3)


def test_the_windows_reach_the_partners_runtime():
    build, launch = inspect.getsource(fc.construct_rank), open(fc.__file__, encoding="utf-8").read()
    assert "rows=peer_graph_rows, windows=peer_windows)" in build and "peer_graph_rows=_peer_rows, peer_windows=peer_windows_for(_sa)," in launch
    assert "clock=clock, windows=windows)" in inspect.getsource(pg.attach_peer_graph)
    assert inspect.getsource(pg.FormhpPeerGraphRuntime._run_cpp).index("_follow_plain()") < inspect.getsource(pg.FormhpPeerGraphRuntime._run_cpp).index("lp.submit(")


def test_the_plan_books_them_with_the_steps(monkeypatch):
    steps = 64 * fp.PEER_LADDER_ZC_MIB
    assert fp.peer_ladder_zc_mib(64) == steps + fp.PEER_PLAIN_ROUNDS * fp.PEER_LADDER_GRAPH_SEED_MIB
    assert fp.peer_ladder_zc_mib(3) == 3 * (fp.PEER_LADDER_ZC_MIB + fp.PEER_LADDER_GRAPH_SEED_MIB) and fp.peer_ladder_zc_mib(0) == 0.0
    monkeypatch.setenv(pg.PLAIN_ENV, "0")
    assert fp.peer_ladder_zc_mib(64) == steps
    monkeypatch.setenv(pg.PLAIN_ENV, "1")
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_PEERS", "0")
    assert fp.peer_ladder_zc_mib(64) == 0.0, "a card without the steps records nothing twice"


def test_the_switch_is_known_and_off_where_nobody_has_measured_it():
    assert pg.PLAIN_ENV in SW.NAMES and all(d.get(pg.PLAIN_ENV, "0") == "0" for d in MS.DEFAULTS.values())


def _capture_world(monkeypatch, plain, broken=None):
    fake, ev, lines = LAD._capture_world(monkeypatch, (1, 8, 16))
    ran = []

    def program(r):
        def run():
            if r == broken:
                raise RuntimeError("no room")
            ran.append(r)

        return types.SimpleNamespace(rows=r, op="idle", run=run)

    fake.plain_programs, fake.plain_graphs, fake.plain_now = {r: program(r) for r in plain}, {}, True
    fake._capture_plain = lambda pool: pg.FormhpPeerGraphRuntime._capture_plain(fake, pool)
    return fake, ran, lines


def test_the_second_recordings_share_the_pool_and_name_themselves(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    fake, ran, lines = _capture_world(monkeypatch, (8, 16))
    pg.FormhpPeerGraphRuntime.capture(fake)
    assert sorted(fake.graphs) == [1, 8, 16] and sorted(fake.plain_graphs) == [8, 16] and ran == [16, 16, 8, 8], "a warm-up and the recording each, the largest first"
    assert "rounds of 8,16 rows are recorded once more" in RT.once(caplog, "FORMHP-PLAIN-ROUND ON") and lines[0][0][2] == 3, "the ladder's own line counts the ladder"


def test_one_that_cannot_be_recorded_takes_only_them_down(monkeypatch, caplog):
    fake, ran, _lines = _capture_world(monkeypatch, (8, 16), broken=8)
    pg.FormhpPeerGraphRuntime.capture(fake)
    assert sorted(fake.graphs) == [1, 8, 16] and not fake.plain_graphs and not fake.plain_programs and not fake.plain_now
    assert "rows 8" in RT.once(caplog, "FORMHP-PLAIN-ROUND OFF") and "no room" in RT.first(caplog, "FORMHP-PLAIN-ROUND OFF")


def test_a_round_recorded_in_the_chain_has_no_second_one():
    fake = types.SimpleNamespace(plain_now=True, one_start_now=True, chain_graphs={8: "chain"}, capture_graphs=True, plain_graphs={8: "plain8", 16: "plain16"}, plain_programs={})
    of = lambda r: pg.FormhpPeerGraphRuntime._plain_of(fake, r)  # noqa: E731
    assert (of(8), of(16), of(24)) == ("plain8", "plain16", None)
    fake.one_start_now = False
    assert (of(8), of(16)) == (None, "plain16")
    fake.plain_now = False
    assert of(16) is None


def test_the_kits_owner_codes_are_the_boards():
    assert (Z.OWNER_CPU, Z.owner_of_seat(0), Z.owner_of_seat(1)) == (0, ME, OTHER) and Z.OWNER_HOST not in (0, ME, OTHER)
