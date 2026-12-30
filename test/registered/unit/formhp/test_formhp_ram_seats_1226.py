# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RAM-SEATS: a partner card that computes experts out of host RAM is asked in every layer that has a lookup of one, whether it has an expert of its own there or not.

The 5090 sends a partner its rows, and adds its answer, only in layers where it counts a lookup for it (FORMHP-TIERSKIP). An expert in host RAM that the zero-copy plan has given to a partner counts for the
processor's tier: in a layer without another expert of that partner the rows were not sent, the answer was not added, and the processor had left the expert out because it was given away.

CPU only, on the REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation): whole rounds of one 5090, four partners and the processor, every expert in host RAM computed by exactly one of them."""
from __future__ import annotations

import ctypes
import logging
import os
import pathlib
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_seat_rows_1223 as B  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, peer_tier  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

HID, TOPK, ROWS, LAYERS, E = B.HID, B.TOPK, B.ROWS, B.LAYERS, B.E
CSRC = pathlib.Path(ops.CSRC_DIR)
CPU, HOST = Z.OWNER_CPU, Z.OWNER_HOST


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return B._build(str(tmp_path_factory.mktemp("ramseats")))


def _ask(lib, seats: int) -> None:
    f = getattr(lib, "formhp_xchg_ram_seats", None)
    if f is not None:
        f.argtypes, f.restype = [ctypes.c_uint32, ctypes.c_void_p], ctypes.c_int
        assert f(int(seats), None) == 0


@pytest.fixture(autouse=True)
def _nobody_asks(request):
    yield
    if "sim" in request.fixturenames:
        _ask(request.getfixturevalue("sim"), 0)
        assert request.getfixturevalue("sim").formhp_xchg_seatrows_config(0, None) == 0


class World(B.World):
    """B.World with experts in host RAM: ``owner`` [layers, experts] says who computes one (the zero-copy plan's codes): the processor, the 5090, or a partner."""

    def __init__(self, lib, rows, owners, *, empty=(), **kw):
        super().__init__(lib, rows, **kw)
        g = torch.Generator().manual_seed(77)
        self.owner = torch.tensor(owners, dtype=torch.int64)[torch.randint(0, len(owners), (LAYERS, E), generator=g)]
        for s in empty:                                                                     # no expert of this partner's own is asked for anywhere but in the last layer
            self.tier[:-1][self.tier[:-1] == peer_tier(s)] = 0
        self.computed = torch.zeros(LAYERS, rows, TOPK, dtype=torch.int64)                    # how often each lookup in host RAM was computed by somebody

    def near(self, t):
        """A tensor the 5090's kernels read or write (a card's probe puts it where the card reaches it)."""
        return t

    def ram(self, layer, owner):
        ids = self.ids[layer].clamp(min=0).long()
        return (self.ids[layer] >= 0) & (self.tier[layer][ids] == TIER_CPU) & (self.owner[layer][ids] == owner)

    def share(self, layer, owner, h, w):
        """What ``owner`` adds for its experts in host RAM, out of the rows and weights it HAS."""
        at = self.ram(layer, owner)
        self.computed[layer] += at.long()
        g = (w * torch.where(at, self.gain[self.ids[layer].clamp(min=0).long()], 0.0)).sum(dim=1, keepdim=True)
        return torch.where(at.any(dim=1, keepdim=True), g * h.float(), 0.0)

    def partner(self, s, layer, knows):
        real, w = self.lib.formhp_sim_peer_put, self

        def put(e, _part, rows, l, threads):                                                   # (its own experts are in w.part; the rows are the ones its wait has just copied)
            h = torch.zeros(rows, HID, dtype=torch.bfloat16)
            off = int(e.req_slot_off) + 16
            h.view(torch.uint8).view(-1).copy_(w.peer[s][off: off + rows * HID * 2])
            part = (w.part.float() + w.share(l, Z.owner_of_seat(s), h, w.w[l])).to(torch.bfloat16)
            real(e, part.data_ptr(), rows, l, threads)

        self.lib = types.SimpleNamespace(**{k: getattr(self.lib, k) for k in ("formhp_xchg_peerrows_config", "formhp_sim_peer_wait_cls")}, formhp_sim_peer_put=put)
        try:
            super().partner(s, layer, knows)
        finally:
            self.lib = w_lib if (w_lib := getattr(self, "_lib", None)) is not None else self.lib

    def layer(self, layer, *, seats=None, knows=True, grid=True):
        lib = self._lib = self.lib
        if seats is not None:
            B._config(lib)(seats)
        rows, t = self.rows, self.tier[layer]
        h, ids, w = self.h[layer].contiguous(), self.ids[layer].contiguous(), self.w[layer].contiguous()
        given = self.ram(layer, CPU)
        door = self.near(torch.where(given, self.ids[layer], -1).to(torch.int32).contiguous())    # (the row of an expert in the store = its number here)
        total, out = self.near(self.own[layer] + self.share(layer, HOST, self.h[layer], self.w[layer])), self.near(torch.zeros(rows, HID, dtype=torch.bfloat16))
        if grid:
            assert lib.formhp_simn_putgrid(self.x, self.d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, t.data_ptr(), E, self.seat_ctl.data_ptr(), door.data_ptr(), w.data_ptr(),
                                           self.door_ctl.data_ptr(), self.gctl.data_ptr(), 3, -1, 3, 64, layer % 2) == 0
        else:
            assert lib.formhp_simn_put_skip(self.x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, t.data_ptr(), E, self.seat_ctl.data_ptr(), 64) == 0
        for s in range(4):
            self.partner(s, layer, knows)
        lay = D.MailboxLayout(max_rows=ROWS, hidden=HID, topk=TOPK, nslot=2)
        dseq = int(self.state[0]) * LAYERS + layer + 1
        cpu = self.share(layer, CPU, self.h[layer], self.w[layer])
        if grid:
            rb = lay.resp_slot_off(dseq)
            self.door[rb: rb + rows * HID * 4].view(torch.float32).copy_(cpu.reshape(-1))
            tr = self.door[rb + lay.resp_trailer_off: rb + lay.resp_trailer_off + 16].view(torch.int64)
            tr[0], tr[1] = rows, dseq
            self.door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64)[0] = dseq
            cold = self.near(torch.tensor([int(given.sum())], dtype=torch.int64))
            assert lib.formhp_simn_tail(self.x, self.d, total.data_ptr(), out.data_ptr(), door.data_ptr(), TOPK, rows, layer, 2, self.seat_ctl.data_ptr(), cold.data_ptr(),
                                        self.door_ctl.data_ptr(), self.gctl.data_ptr(), 3, 64, layer % 2) == 0
        else:
            lib.formhp_simn_wait_add_skip(self.x, total.data_ptr(), rows, layer, 3, self.seat_ctl.data_ptr(), 64)
            total += cpu
        assert int(self.state[1]) == 0
        return total

    def round(self, no, **kw):
        self.computed.zero_()
        return super().round(no, **kw)

    def want(self):
        """Every lookup once, each card's own part rounded to its answer's bf16 as the cards do."""
        out = self.own.clone().double()
        for l in range(LAYERS):
            ids = self.ids[l].clamp(min=0).long()

            def part(at):
                return (self.w[l] * torch.where(at, self.gain[ids], 0.0)).sum(dim=1, keepdim=True) * self.h[l].float()

            for s in range(4):
                own = part((self.tier[l][ids] == peer_tier(s)) & (self.ids[l] >= 0)).to(torch.bfloat16)
                out[l] += (own.float() + part(self.ram(l, Z.owner_of_seat(s)))).to(torch.bfloat16).double()
            for owner in (CPU, HOST):
                out[l] += part(self.ram(l, owner)).double()
        return out.float()

    def every_lookup_once(self):
        ids = self.ids.clamp(min=0).long()
        at = torch.stack([(self.ids[l] >= 0) & (self.tier[l][ids[l]] == TIER_CPU) for l in range(LAYERS)])
        return bool((self.computed[at] == 1).all()) and int(self.computed[~at].sum()) == 0


SEAT0, SEAT1 = Z.owner_of_seat(0), Z.owner_of_seat(1)


# -- the finding ------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("empty", [(0,), (0, 1)])
def test_an_expert_out_of_host_ram_is_in_the_sum_where_its_card_has_no_other(sim, grid, empty):
    w = World(sim, 24, (SEAT0, SEAT1), empty=empty)
    for l in range(LAYERS - 1):
        assert bool(w.ram(l, SEAT0).any()) and not bool((w.tier[l][w.ids[l].long()] == peer_tier(0)).any())
    _ask(sim, 0b11)
    for no in (1, 2, 3):
        got = w.round(no, seats=(), grid=grid)
        assert tol_pair(got, w.want())[0], f"round {no}: the sum lacks an expert (off by {float((got - w.want()).abs().max()):.3f})"
        assert w.every_lookup_once()


def test_without_the_word_the_same_rounds_lack_it(sim):
    """The counter-check: these rounds see what they are for. And a partner that has an expert of its own in every layer was right all along."""
    w = World(sim, 24, (SEAT0, SEAT1), empty=(0,))
    _ask(sim, 0)
    assert not tol_pair(w.round(1, seats=()), w.want())[0] and w.every_lookup_once()                      # computed it was, by its card, out of rows of another request: only the sum lacks it
    w = World(sim, 24, (SEAT0, SEAT1))
    assert all(bool((w.tier[l][w.ids[l].long()] == peer_tier(s)).any()) for l in range(LAYERS) for s in (0, 1))
    assert tol_pair(w.round(2, seats=()), w.want())[0]


# -- everything together ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("seed", [5, 6, 7])
def test_every_expert_in_host_ram_is_in_the_sum_once_whoever_computes_it(sim, seed, grid):
    """The processor, the 5090 and two partners share the experts of host RAM in the same layers."""
    w = World(sim, ROWS, (CPU, HOST, SEAT0, SEAT1), empty=(0, 1) if seed == 6 else (0,), seed=seed)
    _ask(sim, 0b11)
    for no in (1, 2):
        assert tol_pair(w.round(no, seats=(), grid=grid), w.want())[0] and w.every_lookup_once(), no


def test_a_v100_that_gets_only_its_rows_gets_those_of_its_experts_in_host_ram(sim):
    """FORMHP-SEATROWS leaves out the rows a seat has no lookup in: one in host RAM that the seat may own is a lookup, too."""
    seat = Z.owner_of_seat(3)
    w = World(sim, 24, (seat,), empty=(3,))
    _ask(sim, 0b1000)
    for no, seats in ((1, (3,)), (2, (2, 3)), (3, ())):
        assert tol_pair(w.round(no, seats=seats), w.want())[0], (no, seats)
    _ask(sim, 0)
    assert not tol_pair(w.round(4, seats=(3,)), w.want())[0]


def test_seats_that_own_nothing_and_layers_without_such_a_lookup_are_left_alone(sim):
    """Nobody is asked more than before: not a seat that never got one, not a layer whose lookups all lie on cards."""
    w = World(sim, 8, (SEAT0,), empty=(0, 1))
    w.tier[1][w.tier[1] == TIER_CPU] = 0
    _ask(sim, 0b01)
    w.round(1, seats=())
    rows = slice(64 + 16 + 16, 64 + 16 + 8 * HID * 2)                                                     # (the first 16 bytes may say that none were sent)
    sent = [bool((w.peer[s][rows] != 0xFF).any()) for s in (0, 1)]
    assert sent == [True, True]                                                                              # (the last layer goes to everybody)
    for s in (0, 1):
        w.peer[s][64 + 16:] = 0xFF
    w.state[0] = 2
    for layer, want in ((0, [True, False]), (1, [False, False])):
        w.layer(layer, seats=())
        got = [bool((w.peer[s][rows] != 0xFF).any()) for s in (0, 1)]
        assert got == want, layer
        w.peer[0][64 + 16:] = 0xFF


# -- the start and the plan ---------------------------------------------------------------------------------------------------------------------------------------------------------
def _lib(sim, n=4):
    def count(ids, n_ids, tier, experts, out, threads, stream):
        f = sim.formhp_simn_count_selftest
        f.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        f(ids, n_ids, tier, experts, out, min(threads, 64), n)
        return 0

    return types.SimpleNamespace(formhp_xchg_launch_count_selftest=count, formhp_xchg_ram_seats=sim.formhp_xchg_ram_seats)


def test_the_start_tests_the_count_with_partners_that_own_experts_in_host_ram(sim, monkeypatch):
    monkeypatch.setattr(ops, "_RAM_SEATS", 0)
    ok, why = ops.count_selftest(_lib(sim), "cpu", experts=E, stream_fn=lambda: 0, n_peers=4)
    assert ok and why == "21 cases bit-equal, blocks 256/96/1, 15 with experts in host RAM a partner owns", why
    old = _lib(sim)
    del old.formhp_xchg_ram_seats
    ok, why = ops.count_selftest(old, "cpu", experts=E, stream_fn=lambda: 0, n_peers=4)
    assert ok and why == "21 cases bit-equal, blocks 256/96/1"
    deaf = _lib(sim)
    deaf.formhp_xchg_ram_seats = lambda seats, stream: 0                                                      # takes the word and does nothing with it
    _ask(sim, 0)
    ok, why = ops.count_selftest(deaf, "cpu", experts=E, stream_fn=lambda: 0, n_peers=4)
    assert not ok and "seats that own experts in host RAM 0b1" in why


def test_the_word_goes_out_ahead_of_the_table_only_grows_and_a_deaf_exchange_gets_no_such_table(monkeypatch, caplog):
    said = []
    lib = types.SimpleNamespace(formhp_xchg_ram_seats=lambda seats, stream: said.append((int(seats), stream)) or 0)
    monkeypatch.setattr(ops, "_RAM_SEATS", 0)
    monkeypatch.setattr(ops, "graph_lib", lambda *a: lib)
    host = object.__new__(Z.ZcHost)
    host.device, host.torch = torch.device("cpu"), torch
    host.owner_h = np.zeros((3, 8), dtype=np.int8)
    with caplog.at_level(logging.INFO, logger=ops.logger.name):
        host.owner_h[1, 2] = HOST
        host._ask_owners()
        assert said == []                                                                                      # the processor's and the 5090's own: nobody to ask
        host.owner_h[1, 3] = SEAT1
        host._ask_owners()
        host._ask_owners()
        assert said == [(0b10, 0)] and "seats 1 are asked in every layer with a lookup in host RAM" in caplog.text
        host.owner_h[0, 0], host.owner_h[1, 3] = SEAT0, CPU
        host._ask_owners()
        assert said[-1] == (0b11, 0) and len(said) == 2                                                         # a seat stays: the round under way may still run on the table before
        host.owner_h[:] = CPU
        host._ask_owners()
        assert len(said) == 2
    monkeypatch.setattr(ops, "_RAM_SEATS", 0)
    monkeypatch.setattr(ops, "graph_lib", lambda *a: types.SimpleNamespace())
    host.owner_h[0, 0] = SEAT0
    with pytest.raises(RuntimeError, match="FORMHP-RAM-SEATS: the exchange cannot be told"):
        host._ask_owners()
    host.device = torch.device("cuda")                                                                          # (asked before a plan: no partner is ready then)
    host.share = types.SimpleNamespace(active=True)
    assert host._can_ask_owners() is False and host.peers_ready() == (False, False)


def test_the_table_is_pushed_behind_the_word():
    import inspect

    src = inspect.getsource(Z.ZcHost._push_tables)
    assert src.index("self._ask_owners()") < src.index("self.owner.copy_(")
    code = re.sub(r"//[^\n]*", "", (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8"))
    at = [x.strip() for x in code.splitlines() if re.search(r"\bg_formhp_ram_seats\b", x)]
    assert at[0] == "__device__ uint32_t g_formhp_ram_seats;" and len(at) == 6 and sum("= *(volatile uint32_t*) &g_formhp_ram_seats;" in x for x in at) == 4


@pytest.mark.parametrize("fault", [("shared = t == (uint32_t) FORMHP_XCHG_TIER_CPU ? ram : 0u;", "shared = t == (uint32_t) FORMHP_XCHG_TIER_CPU ? 0u * ram : 0u;"),
                                   ("if (t == 3u && ram != 0u) formhp_atom_or_u32(s_bits + i / topk, ram);", "(void) ram;"),
                                   ("s_rbits, ram_here);", "s_rbits, 0u * ram_here);")])
def test_a_planted_fault_is_found(tmp_path, fault):
    src = (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
    assert src.count(fault[0]) == 1
    lib = B._build(str(tmp_path), src=src.replace(*fault))
    seat = Z.owner_of_seat(3)
    w = World(lib, 24, (seat,), empty=(3,))
    _ask(lib, 0b1000)
    assert not tol_pair(w.round(1, seats=(3,)), w.want())[0]
