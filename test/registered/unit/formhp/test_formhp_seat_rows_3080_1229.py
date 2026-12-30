# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEATROWS for the 3080s, and the processor's rows: in a decode round nobody is sent a row he has nothing to compute for, and a row that is missing where it is needed does not stay unseen.

The kernels are the exchange library's own, on the host simulation; whole rounds of a 5090 and four partners (test_formhp_qwen_seat_rows_1223.World), the count of FORMHP-ROUND-TALLY over them, and the processor's
own C++ on the request the 5090's put has written. The fault is planted in the put: a row is left out although a partner, or the processor, has an expert in it."""
from __future__ import annotations

import ctypes
import inspect
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_cpucost_1026 as CC
import test_formhp_qwen_seat_rows_1223 as B
from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_round_tally as T
from flliper.srt import formhp_wrong_sum as WS
from flliper.srt.formhp_placement import TIER_CPU, peer_tier
from flliper.srt.layers.formhp_tolerance import tol_pair
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe import formhp_seat_rows as SR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

HID, TOPK, ROWS, LAYERS, E = B.HID, B.TOPK, B.ROWS, B.LAYERS, B.E
PUT = (B.CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
#: the put forgets that seat 0 has an expert in row 2
SEAT0 = ("if (t == formhp_xchg_tier_of_seat(s)) formhp_atom_or_u32(s_bits + i / topk, 1u << s);", "if (t == formhp_xchg_tier_of_seat(s) && !(s == 0 && i / topk == 2u)) formhp_atom_or_u32(s_bits + i / topk, 1u << s);")
#: .. that the processor has one there
DOOR = ("need = door_ids[(size_t) r * dep.geom.topk + j] >= 0 ? 1 : 0;", "need = r != 2 && door_ids[(size_t) r * dep.geom.topk + j] >= 0 ? 1 : 0;")


def _lib(d, *fault):
    src = PUT
    for old, new in fault:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    lib = B._build(str(d), src=src) if fault else B._build(str(d))
    assert T.bind(lib) is None
    return lib


@pytest.fixture(scope="module")
def right(tmp_path_factory):
    return _lib(tmp_path_factory.mktemp("right"))


@pytest.fixture(scope="module")
def lacking(tmp_path_factory):
    return _lib(tmp_path_factory.mktemp("lacking"), SEAT0)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch, caplog):
    (tmp_path / "shm").mkdir()
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path / "shm"))
    monkeypatch.setenv(T.ENV, "1")
    monkeypatch.setattr(T.Watch, "start", lambda self: None)
    monkeypatch.setattr(T, "WAIT_S", 0.0)
    monkeypatch.setattr(T.Counter, "threads", 5)
    monkeypatch.setattr(SR, "_HOST", None)
    caplog.set_level(logging.INFO)
    yield
    WS.reset_for_tests()


class World(B.World):
    """.. whose cards count what they computed: a partner by the very call its recording has behind every answer (formhp_peer_graph.FormhpPeerGraphRuntime.count_layer)."""

    #: what a partner's count is handed as the weights: "came" = as the request has them (the recording), "masked" = as the experts' kernel had them (until 29.12.)
    hands = "came"

    def __init__(self, lib, rows, **kw):
        super().__init__(lib, rows, **kw)
        self.words = {r: torch.zeros(8, dtype=torch.int64) for r in range(5)}
        make = lambda r, parts, ids: T.Counter(lib, r, layers=LAYERS, parts=parts, max_rows=ROWS, topk=TOPK, ids=ids, round_ptr=self.words[r].data_ptr(), abort_ptr=self.words[r].data_ptr() + 8,  # noqa: E731
                                               stream_fn=lambda: 0, device=None if r == 0 else "cpu")
        self.host_count = T.HostCounter(make(0, 4, True), (1, 2, 3, 4))
        self.count = {s: make(s + 1, 1, False) for s in range(4)}
        self.host_count.watch.look()

    def partner(self, s, layer, knows):
        kept, real = {}, self.lib.formhp_sim_peer_wait_cls

        def wait(e, c, h, ids, w, rows, l, threads):
            real(e, c, h, ids, w, rows, l, threads)
            n = rows * TOPK
            f = lambda p, t, m: torch.frombuffer((ctypes.c_byte * (m * 4)).from_address(p), dtype=t).clone()  # noqa: E731
            kept.update(slots=f(c.by_tier, torch.int32, 6 * n).view(6, rows, TOPK)[peer_tier(s)].contiguous(), wts=f(c.wts_out, torch.float32, n).view(rows, TOPK).contiguous(), w=f(w, torch.float32, n).view(rows, TOPK).contiguous())

        self.lib.formhp_sim_peer_wait_cls = wait
        try:
            super().partner(s, layer, knows)
        finally:
            self.lib.formhp_sim_peer_wait_cls = real
        self.words[s + 1][0] = self.state[pg.ST_ROUND]
        me = types.SimpleNamespace(count=self.count[s], exchange=types.SimpleNamespace(rank=s + 1))
        pg.FormhpPeerGraphRuntime.count_layer(me, layer, kept["slots"], kept["w"] if self.hands == "came" else kept["wts"])
        assert me.count is not None

    def round(self, no, **kw):
        out = super().round(no, **kw)
        self.words[0][0] = no
        for l in range(LAYERS):
            t = torch.where(self.ids[l] >= 0, self.tier[l][self.ids[l].clamp(min=0).long()].int(), torch.full_like(self.ids[l], -1))
            own = torch.where((t == 0) | (t == TIER_CPU), torch.zeros_like(t), torch.full_like(t, -1)).contiguous()          # (the processor's are the 5090's here: nobody else computes them)
            none, w = torch.full_like(own, -1), self.w[l].contiguous()
            self.host_count.layer(l, ((self.ids[l].contiguous(), w), (own, w), (none, w), (none, w)))
        self.host_count.watch.look()
        return out

    def said(self):
        return self.host_count.watch.good, self.host_count.watch.wrong


ALL = (0, 1, 2, 3)


@pytest.mark.parametrize("rows", [1, 4, 12, 24])
def test_a_round_is_the_same_sum_and_the_count_says_so(right, rows):
    w = World(right, rows)
    assert tol_pair(w.round(1, seats=()), B._want(w).float())[0]
    assert tol_pair(w.round(2, seats=ALL), B._want(w).float())[0]
    assert w.said() == (2, 0)


def _lacks(w, layer_rows=2):
    """The layers in which seat 0 has an expert in the row the put forgets, and whether its first lane is one of them."""
    out = {}
    for l in range(LAYERS):
        mine = (w.tier[l][w.ids[l][layer_rows].clamp(min=0).long()] == peer_tier(0)) & (w.ids[l][layer_rows] >= 0)
        if bool(mine.any()):
            out[l] = bool(mine[0])
    return out


@pytest.mark.parametrize("first", [False, True], ids=["behind another card's lane", "in the row's first lane"])
def test_a_row_that_is_missing_is_a_wrong_answer_and_the_count_finds_it(lacking, caplog, first):
    """The fault the whole rule could have: seat 0 needs row 2 and does not get it. The sum is another one and no kernel objects; the count has to, wherever in the row the expert stands."""
    w = World(lacking, 6)
    row = w.ids[:, 2]
    for l in range(LAYERS):                                                             # exactly one expert of seat 0 in row 2, in the lane this case is about
        t = w.tier[l]
        mine, others = torch.nonzero(t == peer_tier(0))[:, 0], torch.nonzero(t == peer_tier(1))[:, 0]
        row[l] = others[torch.arange(TOPK) % len(others)].int()
        row[l, 0 if first else TOPK - 1] = int(mine[0])
    assert _lacks(w) == {l: first for l in range(LAYERS)}
    assert tol_pair(w.round(1, seats=()), B._want(w).float())[0] and w.said() == (1, 0), "with every row on its way nothing is missing"
    w.lacks = True
    got = w.round(2, seats=ALL)
    assert not tol_pair(got[:, 2], B._want(w).float()[:, 2])[0], "the planted fault changes no answer: the test shows nothing"
    others = [r for r in range(6) if r != 2]
    assert tol_pair(got[:, others], B._want(w).float()[:, others])[0]
    assert w.said() == (1, 1)
    text = next(r.getMessage() for r in caplog.records if "WRONG SUM" in r.getMessage())
    assert "round=2" in text and "0 times (nobody)" in text and "row=2" in text, text


def test_until_now_the_count_would_have_missed_it(lacking):
    """The weights as the experts' kernel had them say 0 where the row's mark was, unless the first lane is the card's own: such a row counted as computed. So the recording hands the count what came."""
    w = World(lacking, 6)
    w.hands = "masked"
    row = w.ids[:, 2]
    for l in range(LAYERS):
        mine, others = torch.nonzero(w.tier[l] == peer_tier(0))[:, 0], torch.nonzero(w.tier[l] == peer_tier(1))[:, 0]
        row[l] = others[torch.arange(TOPK) % len(others)].int()
        row[l, TOPK - 1] = int(mine[0])
    got = w.round(1, seats=ALL)
    assert not tol_pair(got[:, 2], B._want(w).float()[:, 2])[0] and w.said() == (1, 0)
    src = inspect.getsource(pg.PeerRoundProgram.run)
    assert "gr.count_layer(layer, slots, self.w, zc)" in src and src.index("kern.put(layer, part)") < src.index("gr.count_layer(")


# -- cards that compute experts out of host RAM themselves -----------------------------------------------------------------------------------------------------------
class Lib:
    """The two words of the library, in the order they are written."""

    def __init__(self):
        self.wrote = []
        self.formhp_xchg_seatrows_config = lambda seats, stream: self.wrote.append(("rows", int(seats), stream)) or 0
        self.formhp_xchg_ram_seats = lambda seats, stream: self.wrote.append(("ram", int(seats), stream)) or 0


def test_a_3080_that_gets_experts_in_host_ram_gets_every_row_again_before_the_table_goes_out(monkeypatch, caplog):
    lib = Lib()
    monkeypatch.setattr(ops, "_RAM_SEATS", 0)
    host = SR.HostRows(lib, B.topo.parse_peer_cards(B.CARDS, 4), (), "cpu")
    host.set(ALL)
    monkeypatch.setattr(SR, "_HOST", host)
    monkeypatch.setenv(SR.ENV, "auto")
    host.text = "auto"
    ops.ask_ram_seats(0b0110, lib=lib, stream=77)                                       # a 3080 (seat 1) and a V100 (seat 2)
    assert lib.wrote == [("rows", 0b1111, 0), ("rows", 0b1101, 77), ("ram", 0b0110, 77)], "the rows first, on the table's own stream; the V100 goes by the word"
    assert host.seats == (0, 2, 3) and "seats 1 get every row again" in caplog.text
    for text, want in (("0", ()), ("auto", (0, 2, 3)), ("1,3", (3,))):                  # the switch cannot give it the rule back
        monkeypatch.setenv(SR.ENV, text)
        host.tick()
        assert host.seats == want
    ops.ask_ram_seats(0b0110, lib=lib, stream=77)
    assert [x for x in lib.wrote if x[0] == "ram"] == [("ram", 0b0110, 77)]


def test_a_start_whose_cards_own_such_experts_already(monkeypatch, right):
    monkeypatch.setenv(B.topo.PEER_CARDS_ENV, B.CARDS)
    monkeypatch.delenv(SR.ENV, raising=False)
    be = types.SimpleNamespace(n_peers=4, put_grid=True, put_grid_why="", tail=True, tail_why="", lib=right, put_grid_keep=0, stream_fn=lambda: 0, max_rows=ROWS)
    monkeypatch.setattr(ops, "_RAM_SEATS", 0b0001)
    host = SR.arm_host(be, "cpu", experts=E, selftest=lambda: (True, "ok"))
    assert host is SR._HOST and host.seats == (1, 2, 3) and host.whole == (0,)
    monkeypatch.setattr(ops, "_RAM_SEATS", 0)
    assert SR.arm_host(be, "cpu", experts=E, selftest=lambda: (True, "ok")).seats == ALL
    B._config(right)(())


# -- a card that is out, and comes back -------------------------------------------------------------------------------------------------------------------------------
def test_cards_that_are_out_and_come_back_after_hours_get_their_rows(right):
    """FORMHP-SEATS-GONE beside the rule: whoever is out gets nothing, the others only theirs; and the marks go by the number of the request, not by its age."""
    lib = right
    lib.formhp_xchg_gone.argtypes, lib.formhp_xchg_gone.restype = [ctypes.c_uint32, ctypes.c_void_p], ctypes.c_int
    w = World(lib, 9)
    tier = w.tier.clone()
    assert tol_pair(w.round(1, seats=ALL), B._want(w).float())[0]
    try:
        for no, out in ((2, (0, 1)), (3, (0, 1)), (2**27 + 5, ()), (2**27 + 6, (3,)), (2**27 + 7, ())):       # (both 3080s; 134 million rounds later they are back)
            for s in range(4):
                w.tier[tier == peer_tier(s)] = 0 if s in out else peer_tier(s)          # whoever leaves has given its experts away before
            assert lib.formhp_xchg_gone(SR.mask_of(out), None) == 0
            before = [p.clone() for p in w.peer]
            real = B.World.partner
            w_partner = World.partner
            World.partner = lambda self, s, layer, knows, _r=w_partner, _o=out: None if s in _o else _r(self, s, layer, knows)
            try:
                got = w.round(no)
            finally:
                World.partner = w_partner
            assert real is B.World.partner and tol_pair(got, B._want(w).float())[0], (no, out)
            assert all(torch.equal(before[s], w.peer[s]) for s in out), "a card that is out was written to"
    finally:
        assert lib.formhp_xchg_gone(0, None) == 0


# -- the processor's rows ---------------------------------------------------------------------------------------------------------------------------------------------
def _door_put(lib, door_ids, h, keep):
    """The 5090's put of one layer: the door request it leaves -> (h, ids, weights as they lie there, bytes of h that were written)."""
    rows = int(h.shape[0])
    x, d = B.golden.sim_endpoints(2, n_peers=4)
    a = ops._PutDoorScratch(x, d, lambda n: torch.zeros(int(n), dtype=torch.uint8), rows, round_no=3)
    ids, w, tier = torch.zeros(rows, TOPK, dtype=torch.int32), torch.rand(rows, TOPK), torch.zeros(E, dtype=torch.uint8)
    door_w, gctl = torch.rand(rows, TOPK), torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64)
    assert lib.formhp_simn_putgrid(a.xep, a.dep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, 1, tier.data_ptr(), E, a.seat_ctl.data_ptr(), door_ids.data_ptr(), door_w.data_ptr(), a.door_ctl.data_ptr(),
                                   gctl.data_ptr(), 3, keep, 3, 64, 1) == 0
    g = a.dep.geom
    lay = D.MailboxLayout(max_rows=int(g.max_rows), hidden=int(g.hidden), topk=int(g.topk), nslot=int(g.nslot))
    slot = lay.req_slot_off(D.door_seq(3, 1, int(a.dep.layers_per_round)))
    return a.door[slot: slot + rows * HID * 2].view(torch.bfloat16).view(rows, HID), door_w


@pytest.fixture(scope="module")
def pool():
    if not k.cpu_has_avx2():
        pytest.skip("needs avx2/fma/f16c")
    c = CC._cpus()
    with CC.T.CpuTier(ccds=[CC.T.Ccd(0, c, c)], knobs=dict(hugepages=0)) as t:
        yield t


def _proj(n, kk, seed):
    return CC.proj(n, kk, seed)


@pytest.fixture(scope="module")
def experts(pool):
    I = 128
    return pool.place([k.expert_from_native_projections(_proj(I, HID, 10 * i), _proj(I, HID, 10 * i + 1), _proj(HID, I, 10 * i + 2)) for i in range(6)])


def _run(pool, experts, x, ids, w):
    out = torch.full((x.shape[0], HID), float("nan"))
    call = R.TierCall(1, 0, x.shape[0], x.data_ptr(), ids.data_ptr(), w.contiguous().data_ptr(), out.data_ptr(), R.Geom(x.shape[0], HID, ids.shape[1], 0))
    return k.lib().formhp_tier_run_refs(pool.group_handle, CC.refs_of(experts), len(experts), ctypes.byref(call), None), out


def _door_ids(rows):
    ids = torch.full((rows, TOPK), -1, dtype=torch.int32)
    ids[2, TOPK - 1], ids[5, 0], ids[5, 1] = 3, 1, 4                                     # rows 2 and 5 have an expert there
    return ids


def test_the_processor_gets_the_rows_it_computes_with_and_comes_to_the_same(right, pool, experts):
    h, ids = torch.randn(8, HID).to(torch.bfloat16), _door_ids(8)
    few, w = _door_put(right, ids, h, 0)
    whole, _w = _door_put(right, ids, h, 16)
    assert torch.equal(whole, h) and torch.equal(few[[2, 5]], h[[2, 5]])
    for r in (0, 1, 3, 4, 6, 7):
        assert few[r].contiguous().view(torch.uint8)[:16].view(torch.int32).tolist() == [ops.NO_H] * 4 and not few[r].contiguous().view(torch.uint8)[16:].any()
    (rc, a), (rc2, b) = _run(pool, experts, few.contiguous(), ids, w), _run(pool, experts, h, ids, w)
    assert rc == rc2 == 0 and torch.equal(a, b) and bool(a[2].any()) and bool(a[5].any()) and not a[[0, 1, 3, 4, 6, 7]].any()


def test_a_row_the_processor_lacks_ends_the_round_by_name(tmp_path, pool, experts):
    """The same fault on this side: it has an expert in row 2 and the put does not send it. The processor finds the mark and refuses; what the poller makes of a refusal is test_formhp_door_runtime_wp15c's."""
    lib = _lib(tmp_path / "door", DOOR)
    h, ids = torch.randn(8, HID).to(torch.bfloat16), _door_ids(8)
    few, w = _door_put(lib, ids, h, 0)
    rc, out = _run(pool, experts, few.contiguous(), ids, w)
    assert R.TIER_ERRORS[rc] == "not_sent" and not out.any()
    ids[2] = -1
    rc, out = _run(pool, experts, few.contiguous(), ids, w)
    assert rc == 0 and bool(out[5].any()), "a row nobody computes with may be missing"


def test_with_a_predictor_the_first_rows_travel_as_before(monkeypatch):
    """FORMHP-CPU-WARM reads the first 16 rows of every request. Whether there is one is asked before the rounds are recorded; behind that none is installed."""
    monkeypatch.delenv("FLLIPER_FORMHP_PUT_GRID_DOOR_SPARSE", raising=False)
    tier = lambda warm: types.SimpleNamespace(warm=warm, only_its_rows=False)  # noqa: E731
    be = object.__new__(ops.CudaGraphBackend)
    keep = lambda: ops.put_grid_door_keep(be.predictor())  # noqa: E731
    assert be.door_tiers is None and keep() == 16                                        # (nobody said: as before)
    be.door_tiers = (tier(object()),)
    assert keep() == 16 and not be.door_tiers[0].only_its_rows
    be.door_tiers = (types.SimpleNamespace(warm=None),)                                  # a tier that could not refuse one later
    assert keep() == 16
    be.door_tiers = (tier(None),)
    assert keep() == 0 and be.door_tiers[0].only_its_rows
    monkeypatch.setenv("FLLIPER_FORMHP_PUT_GRID_DOOR_SPARSE", "0")
    assert keep() == -1
    door = object.__new__(R.DoorCpuTier)
    door.warm, door.only_its_rows = None, True
    got = door.warm_install([], None, topk=TOPK)
    assert got["mode"] == "off" and "do not send the rows it reads" in got["line"] and door.warm is None
    from flliper.srt import formhp_graph_wiring as W

    src = inspect.getsource(W.attach_graph_runtime)
    assert src.index("backend.door_tiers = ") < src.index("FormhpGraphRuntime(rt, backend")
    build = inspect.getsource(W.build_graph_door)
    assert "door_tier.warm_install(" in build, "the predictor is installed where the door is made: before the window binds its puts"
