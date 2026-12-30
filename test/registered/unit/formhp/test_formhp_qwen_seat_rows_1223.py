# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-SEATROWS): in a decode round a partner behind a slow link gets, and answers, only the rows with a lookup in its tier.

CPU only, on the REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation):
  * both boot self-tests (the 5090's put and tail, the partner's wait and put) on the simulated kernels, and that they see each planted fault;
  * whole rounds, 5090 -> four partners -> 5090, windows full of NaN beforehand: the sum of every combination (rows on / off at the 5090, marks known / unknown to the partner) is the sum of a
    round in which every row travels; the bytes that did not travel are untouched in both directions;
  * a round whose put knew nothing of the rule behind one that did, the switch turned between two puts, more rows than the table holds, a masked verify row;
  * which seats, the switch, the line, the wiring."""
from __future__ import annotations

import ctypes
import logging
import os
import pathlib
import re
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_npeer_golden_1106 as golden  # noqa: E402
import test_formhp_xchg_npeer_1106 as N4  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.formhp_placement import peer_tier  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
HID, TOPK, ROWS, LAYERS, E = golden.SIM_HID, golden.SIM_TOPK, golden.SIM_ROWS, golden.SIM_LAYERS, golden.SIM_E
CSRC = pathlib.Path(ops.CSRC_DIR)
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")


def _build(d: str, defs: str = "", src=None):
    if src is None:
        lib = golden.build_sim(d, defs)
    else:                                                                              # a planted fault: the same Makefile over a changed copy of the sources
        import shutil
        import subprocess

        t = pathlib.Path(d) / "csrc"
        shutil.copytree(CSRC, t)
        shutil.copy(CSRC.parent / "formhp_door_protocol.h", pathlib.Path(d) / "formhp_door_protocol.h")
        (t / "formhp_xchg_kernels.cu").write_text(src, encoding="utf-8")
        out = pathlib.Path(d) / "sim.so"
        r = subprocess.run(["make", "-C", str(t), f"SIM_SO={out}", "SIM_DEFS=", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        lib = ctypes.CDLL(str(out))
    X, Dp, P, Cl = ops.XchgEndpointNC, ops.DoorEndpointC, pg.PeerEndpointC, pg.PeerClassifyC
    lib.formhp_simn_putgrid.argtypes = [X, Dp, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32]
    lib.formhp_simn_tail.argtypes = [X, Dp, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32]
    lib.formhp_simn_put_skip.argtypes = [X, vp, vp, vp, i32, i32, vp, u32, vp, i32]
    lib.formhp_simn_wait_add_skip.argtypes = [X, vp, i32, i32, i32, vp, i32]
    lib.formhp_simn_wait_add.argtypes = [X, vp, i32, i32, i32, i32]
    lib.formhp_sim_peer_wait.argtypes = [P, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_wait_cls.argtypes = [P, Cl, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [P, vp, i32, i32, i32]
    lib.formhp_sim_door_store_credit.argtypes = [Dp, vp, vp, vp, i32, i32, vp, i32]
    assert SR.bind(lib) is None and lib.formhp_xchg_seatrows_arm(1, None) == 0
    return lib


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _build(str(tmp_path_factory.mktemp("seatrows")))


CALLS = tuple(f"formhp_xchg_{k}" for k in ("seatrows_config", "seatrows_arm", "seatrows_reset", "seatrows_stats_ptr", "seatrows_abi", "peerrows_config", "peerrows_every"))


def _config(lib):
    def config(seats):
        assert lib.formhp_xchg_seatrows_config(SR.mask_of(seats), None) == 0
    return config


def _reset(lib):
    def reset():
        assert lib.formhp_xchg_seatrows_reset(None) == 0
    return reset


def _host_ok(lib, *, part_bytes=2, threads=64, order=0, seats=(3,), n_peers=4, blocks=3):
    x, d = golden.sim_endpoints(part_bytes, n_peers=n_peers)
    return SR.host_selftest(N4._put_grid_n(lib, order, threads), N4._tail_grid_n(lib, blocks, order, threads), _config(lib), _reset(lib), xep=x, dep=d, experts=E, max_rows=ROWS, seats_=seats,
                            device="cpu")


def _peer_ep(part_bytes=2, src_bf16=1):
    p = pg.PeerEndpointC()
    p.deadline_ns, p.layers_per_round, p.max_uses_per_window, p.counter_base = 1_000_000_000, LAYERS, 1, 5
    p.req_flag_off, p.req_slot_off = 0, 64
    p.host_part_flag_off, p.host_consumed_flag_off, p.host_part_slot_off = 48, 52, 64
    p.hidden, p.topk, p.readback, p.probe_mask, p.seat, p.part_bytes, p.src_bf16 = HID, TOPK, 1, 0, 3, part_bytes, src_bf16
    return p


def _partner_ok(lib, *, threads=64, fetch=True, **kw):
    def wait(e, h, ids, w, rows, layer):
        lib.formhp_sim_peer_wait(e, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, threads)

    def put(e, part, rows, layer):
        lib.formhp_sim_peer_put(e, part.data_ptr(), rows, layer, threads)

    def config(on):
        assert lib.formhp_xchg_peerrows_config((SR.PUT | (SR.FETCH if fetch else 0)) if on else 0, None) == 0

    got = SR.partner_selftest(wait, put, config, _reset(lib), _peer_ep(**kw), max_rows=ROWS, device="cpu", fetch=fetch)
    config(False)
    return got


# -- the boot self-tests on the simulated kernels ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("part_bytes,threads,order,seats,n_peers", [(2, 64, 0, (3,), 4), (2, 160, 1, (2, 3), 4), (4, 7, 1, (3,), 4), (2, 64, 1, (0, 4), 5), (2, 1, 0, (3,), 4)])
def test_the_5090s_self_test_passes(sim, part_bytes, threads, order, seats, n_peers):
    ok, why = _host_ok(sim, part_bytes=part_bytes, threads=threads, order=order, seats=seats, n_peers=n_peers)
    assert ok, why
    assert re.search(r"6 cases .*: [1-9]\d* rows left out and never read, [1-9]\d* as before", why), why


#: qwen-uebertrag-1223: 9a82c284cd, 23.12.2026 TP0: "FORMHP-SEATROWS SELFTEST FAILED: ... you tried to allocate 137588302162176 bytes" -- the distance between the staged window (host
#: memory) and the region in the 5090 the 3080s answer into, taken off a seat's offsets twice
REAL_DISTANCE = -(137588302162176 // 4096 * 4096)


@pytest.mark.parametrize("near", [REAL_DISTANCE, -REAL_DISTANCE, 80 << 20])
def test_the_5090s_self_test_passes_while_two_seats_answer_into_another_region(sim, near):
    x, d = golden.sim_endpoints(2, n_peers=4)
    own = [(int(x.host_part_slot_off[s]), int(x.host_part_flag_off[s])) for s in range(4)]
    for s in (0, 1):
        ops.move_answers(x, s, near)
    try:
        assert (int(x.host_part_slot_off[0]), int(x.host_part_flag_off[1])) == ((own[0][0] + near) % (1 << 64), (own[1][1] + near) % (1 << 64))
        once = ops.window_offsets(x)
        assert [(int(once.host_part_slot_off[s]), int(once.host_part_flag_off[s])) for s in range(4)] == own and ops.window_offsets(once) is once     # corrected ONCE, whoever asks again
        ok, why = SR.host_selftest(N4._put_grid_n(sim, 0, 64), N4._tail_grid_n(sim, 3, 0, 64), _config(sim), _reset(sim), xep=x, dep=d, experts=E, max_rows=ROWS, seats_=(3,), device="cpu")
        assert ok, why
    finally:
        for s in (0, 1):
            ops.move_answers(x, s, 0)


def test_counter_check_the_distance_taken_off_twice_asks_for_terabytes(sim, monkeypatch):
    x, d = golden.sim_endpoints(2, n_peers=4)
    for s in (0, 1):
        ops.move_answers(x, s, REAL_DISTANCE)

    def always(xep):
        out = type(xep).from_buffer_copy(xep)
        for s in (0, 1):
            out.host_part_flag_off[s] = (int(xep.host_part_flag_off[s]) - REAL_DISTANCE) % (1 << 64)
            out.host_part_slot_off[s] = (int(xep.host_part_slot_off[s]) - REAL_DISTANCE) % (1 << 64)
        return out

    monkeypatch.setattr(ops, "window_offsets", always)
    try:
        with pytest.raises((RuntimeError, MemoryError, OverflowError), match="allocate|memory|large"):
            SR.host_selftest(N4._put_grid_n(sim, 0, 64), N4._tail_grid_n(sim, 3, 0, 64), _config(sim), _reset(sim), xep=x, dep=d, experts=E, max_rows=ROWS, seats_=(3,), device="cpu")
    finally:
        for s in (0, 1):
            ops.move_answers(x, s, 0)


@pytest.mark.parametrize("threads", [64, 7, 1])
@pytest.mark.parametrize("part_bytes,src_bf16", [(2, 1), (2, 0), (4, 1), (4, 0)])
def test_the_partners_self_test_passes(sim, threads, part_bytes, src_bf16):
    ok, why = _partner_ok(sim, threads=threads, part_bytes=part_bytes, src_bf16=src_bf16)
    assert ok, why
    assert "marked rows neither fetched nor answered" in why, why
    ok, why = _partner_ok(sim, threads=threads, part_bytes=part_bytes, src_bf16=src_bf16, fetch=False)          # the way back alone: every row is fetched, as before 23.12.
    assert ok and "marked rows not answered" in why, why


def test_the_self_tests_see_every_planted_fault(tmp_path):
    src = (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
    host = {
        "the tail reads the rows that did not travel": ("return seats == 0u ? wmask : wmask & (s_bits[r] | ~seats);", "return seats == 0u || s_bits[r] != 0x5A5A5A5Au ? wmask : 0u;"),
        "a row is stored although nobody needs it": ("(rseats == 0u ? cmask : cmask & (s_rbits[idx / per_row] | ~rseats))", "cmask + 0u * per_row"),
        "no mark": ("wb = FORMHP_SEATROWS_NOT_SENT;", "wb += 0u;"),
        "the mark on the last lane": ("if (marks && i % xep.topk == 0u &&", "if (marks && i % xep.topk == xep.topk - 1u &&"),
        "a hit row is marked": ("((s_rbits[i / xep.topk] >> p) & 1u) == 0u) wb", "((s_rbits[i / xep.topk] >> p) & 1u) != 0u) wb"),
        "the bits of the tier code, not of the seat": ("formhp_atom_or_u32(s_bits + i / topk, 1u << s);", "formhp_atom_or_u32(s_bits + i / topk, 1u << t);"),
        "the stamp of the round before": ("rst[0] = FORMHP_SEATROWS_VALID | (formhp_u64) s_seq;", "rst[0] = FORMHP_SEATROWS_VALID | (formhp_u64) (s_seq - 1u);"),
        "only the leader leaves rows out": ("const uint32_t rseats = (go >> 8) & FORMHP_PUTGRID_SEATS;", "const uint32_t rseats = s_ticket == 0ull ? (go >> 8) & FORMHP_PUTGRID_SEATS : 0u;"),
    }
    partner = {
        "marked rows are answered": ("        sent = s_sent;\n", "        sent = s_sent[0] > 5u ? s_sent : nullptr;\n"),
        "the other rows are not": ("!= FORMHP_SEATROWS_NOT_SENT ? 1u : 0u;", "== FORMHP_SEATROWS_NOT_SENT ? 1u : 0u;"),
        "the marks of any request": ("if (rows && s_rq[0] == (FORMHP_SEATROWS_VALID | (formhp_u64) s_use)) {", "if (rows && s_rq[0] != 0ull) {"),
        "half of a row": ("if (s_sent[i / per_row] == 0u) continue;", "if (s_sent[i / per_row] == 0u || i % 2u != 0u) continue;"),
        "a sent row lands in its neighbour's place": ("at[j] = s_row[i / row_v4] * row_v4 + i % row_v4;", "at[j] = (i / row_v4 + 0u * s_row[0]) * row_v4 + i % row_v4;"),
        "the last sent row is forgotten": ("const uint32_t hv = n_sent * row_v4;", "const uint32_t hv = (n_sent - (n_sent != 0u)) * row_v4;"),
        "sent rows are emptied": ("if ((s_sent[i / row_v4 / 32u] >> (i / row_v4 % 32u) & 1u) == 0u) h_out[i]", "if ((s_sent[i / row_v4 / 32u] >> (i / row_v4 % 32u) & 1u) != 0u) h_out[i]"),
        "rows of another word of the mask": ("for (uint32_t k = 0; k < w; ++k) before += formhp_popc32(s_sent[k]);", "before += 0u * w;"),
    }
    assert ROWS > 32                                                                   # "rows of another word of the mask" shows only there
    for kind, faults, run in (("host", host, _host_ok), ("partner", partner, _partner_ok)):
        for i, (name, (old, new)) in enumerate(faults.items()):
            assert src.count(old) == 1, (name, src.count(old))
            d = tmp_path / f"{kind}{i}"
            d.mkdir()
            ok, why = run(_build(str(d), src=src.replace(old, new)))
            assert not ok, f"{name}: {why}"


# -- whole rounds ----------------------------------------------------------------------------------------------------------------------------------------------------
class World:
    """One 5090 and four partners over shared windows; the experts are a stand-in that touches only the rows it has lookups for, as the cards' kernels do."""

    #: a put is planted that leaves out rows somebody needs: their mark may then stand in the weights of the very expert they were needed for
    lacks = False

    def __init__(self, lib, rows, part_bytes=2, seed=5, masked=()):
        self.lib, self.rows, self.pb = lib, rows, part_bytes
        self.x, self.d = golden.sim_endpoints(part_bytes, n_peers=4)
        g = torch.Generator().manual_seed(seed)
        self.tier = torch.randint(0, 6, (LAYERS, E), generator=g, dtype=torch.uint8)
        self.tier[self.tier == 5] = torch.where(torch.rand(int((self.tier == 5).sum()), generator=g) < 0.5, 5, 0).to(torch.uint8)
        self.slot = torch.arange(E, dtype=torch.int16).repeat(LAYERS, 1)
        self.h = torch.randn(LAYERS, rows, HID, generator=g).to(torch.bfloat16)
        self.ids = torch.randint(0, E, (LAYERS, rows, TOPK), generator=g, dtype=torch.int32)
        for r in masked:
            self.ids[:, r] = -1                                                        # a masked verify row (formhp-adaptk-1028)
        self.w = torch.rand(LAYERS, rows, TOPK, generator=g)
        self.gain = 0.5 + torch.rand(E, generator=g)
        self.own = torch.randn(LAYERS, rows, HID, generator=g)
        psize = 64 + 16 + rows * (HID * 2 + TOPK * 8) + 64
        self.peer = [torch.full((psize,), 0xFF, dtype=torch.uint8) for _ in range(4)]    # NaN wherever nobody wrote
        hsize = int(self.x.host_part_slot_off[3]) + 16 + rows * HID * part_bytes + 64
        self.host = torch.full((hsize,), 0xFF, dtype=torch.uint8)
        self.host[:64] = 0
        for p in self.peer:
            p[:64] = 0
        lay = D.MailboxLayout(max_rows=ROWS, hidden=HID, topk=TOPK, nslot=2)
        self.door, self.state = torch.zeros((lay.total_bytes + 255) // 256 * 256, dtype=torch.uint8), torch.zeros(64, dtype=torch.int64)
        self.pstate = [torch.zeros(64, dtype=torch.int64) for _ in range(4)]
        self.seat_ctl, self.door_ctl, self.gctl = torch.zeros(12, dtype=torch.int64), torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64), torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64)
        for s in range(4):
            self.x.peer_win[s] = self.peer[s].data_ptr()
        self.x.host_win, self.x.d_state = self.host.data_ptr(), self.state.data_ptr()
        self.d.door, self.d.d_state = self.door.data_ptr(), self.state.data_ptr()
        self.none = torch.full((rows, TOPK), -1, dtype=torch.int32)
        self.zero = torch.zeros(rows, TOPK)

    def partner(self, s, layer, knows):
        lib, rows, t = self.lib, self.rows, peer_tier(s)
        assert lib.formhp_xchg_peerrows_config({True: SR.PUT | SR.FETCH, False: 0}.get(knows, knows), None) == 0
        e = _peer_ep(self.pb, 1)
        e.own_win, e.host_win, e.d_state, e.seat = self.peer[s].data_ptr(), self.host.data_ptr(), self.pstate[s].data_ptr(), s
        e.host_part_flag_off, e.host_consumed_flag_off, e.host_part_slot_off = int(self.x.host_part_flag_off[s]), 16 * s + 4, int(self.x.host_part_slot_off[s])
        self.pstate[s][pg.ST_ROUND] = self.state[pg.ST_ROUND]
        h, ids, w = torch.zeros(rows, HID, dtype=torch.bfloat16), torch.zeros(rows, TOPK, dtype=torch.int32), torch.zeros(rows, TOPK)
        n = rows * TOPK
        c, keep = pg.PeerClassifyC(), {}
        for name, dt, k in (("tier_out", torch.uint8, n), ("slot_out", torch.int16, n), ("row_out", torch.int32, n), ("by_tier", torch.int32, 6 * n), ("counts", torch.int32, E), ("err", torch.int32, 1),
                            ("wts_out", torch.float32, n)):
            keep[name] = torch.zeros(k, dtype=dt)
            setattr(c, name, keep[name].data_ptr())
        cpu_row = torch.zeros(LAYERS, E, dtype=torch.int32)
        c.tier_of, c.slot_of, c.cpu_row = self.tier.data_ptr(), self.slot.data_ptr(), cpu_row.data_ptr()
        c.num_experts, c.num_layers, c.my_tier, c.n_tiers = E, LAYERS, t, 6
        lib.formhp_sim_peer_wait_cls(e, c, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, 64)
        assert int(self.pstate[s][pg.ST_ABORT]) == 0 and int(keep["err"][0]) == 0
        wts = keep["wts_out"].view(rows, TOPK)
        assert self.lacks or not bool(wts.isnan().any()), "a mark reached the weights the experts are summed with"
        mine = keep["by_tier"].view(6, rows, TOPK)[t] >= 0
        part = torch.zeros(rows, HID)
        for r in torch.nonzero(mine.any(dim=1))[:, 0].tolist():
            part[r] = (wts[r] * torch.where(mine[r], self.gain[ids[r].clamp(min=0).long()], 0.0)).sum() * h[r].float()
        self.part = part.to(torch.bfloat16)
        lib.formhp_sim_peer_put(e, self.part.data_ptr(), rows, layer, 64)

    def layer(self, layer, *, seats=None, knows=True, grid=True):
        """One layer of a round: seats = the rows' seats set before the put (None = left as they are), grid False = a put that knows no rule, with its adder."""
        lib, rows, t = self.lib, self.rows, self.tier[layer]
        if seats is not None:
            _config(lib)(seats)
        h, ids, w = self.h[layer].contiguous(), self.ids[layer].contiguous(), self.w[layer].contiguous()
        total, out = self.own[layer].clone(), torch.zeros(rows, HID, dtype=torch.bfloat16)
        if grid:
            assert lib.formhp_simn_putgrid(self.x, self.d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, t.data_ptr(), E, self.seat_ctl.data_ptr(), self.none.data_ptr(),
                                           self.zero.data_ptr(), self.door_ctl.data_ptr(), self.gctl.data_ptr(), 3, -1, 3, 64, layer % 2) == 0
        else:
            assert lib.formhp_simn_put_skip(self.x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, t.data_ptr(), E, self.seat_ctl.data_ptr(), 64) == 0
        for s in range(4):
            self.partner(s, layer, knows)
        lib.formhp_simn_wait_add_skip(self.x, total.data_ptr(), rows, layer, 3, self.seat_ctl.data_ptr(), 64) if not grid else self._tail(total, out, layer)
        assert int(self.state[pg.ST_ABORT]) == 0
        return total

    def _tail(self, total, out, layer):
        lay = D.MailboxLayout(max_rows=ROWS, hidden=HID, topk=TOPK, nslot=2)
        dseq = D.door_seq(int(self.state[pg.ST_ROUND]), layer, LAYERS)
        rb = lay.resp_slot_off(dseq)                                                    # the CPU tier's answer, zeros: the last layer always waits for the door
        self.door[rb: rb + self.rows * HID * 4] = 0
        tr = self.door[rb + lay.resp_trailer_off: rb + lay.resp_trailer_off + 16].view(torch.int64)
        tr[0], tr[1] = self.rows, dseq
        self.door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64)[0] = dseq
        cold = torch.zeros(1, dtype=torch.int64)
        assert self.lib.formhp_simn_tail(self.x, self.d, total.data_ptr(), out.data_ptr(), self.none.data_ptr(), TOPK, self.rows, layer, 2, self.seat_ctl.data_ptr(), cold.data_ptr(),
                                         self.door_ctl.data_ptr(), self.gctl.data_ptr(), 3, 64, layer % 2) == 0

    def round(self, no, **kw):
        self.state[pg.ST_ROUND] = no
        return torch.stack([self.layer(l, **kw) for l in range(LAYERS)])


def _want(w: World):
    """The sum itself: the 5090's own part and every partner's, computed here."""
    out = w.own.clone().double()
    for l in range(LAYERS):
        for s in range(4):
            mine = (w.tier[l][w.ids[l].clamp(min=0).long()] == peer_tier(s)) & (w.ids[l] >= 0)
            g = (w.w[l] * torch.where(mine, w.gain[w.ids[l].clamp(min=0).long()], 0.0)).sum(dim=1, keepdim=True)
            out[l] += (g * w.h[l].float()).to(torch.bfloat16).double()
    return out


@pytest.mark.parametrize("part_bytes", [2, 4])
@pytest.mark.parametrize("seats,knows", [((), True), ((3,), True), ((3,), False), ((2, 3), True), ((2, 3), SR.PUT), ((2, 3), SR.FETCH), ((0, 1, 2, 3), True)])
def test_a_round_is_the_same_sum_whoever_knows_the_rule(sim, part_bytes, seats, knows):
    _reset(sim)()
    w = World(sim, 24, part_bytes, masked=(5,))
    want = _want(w)
    for no in (3, 4):
        got = w.round(no, seats=seats, knows=knows)
        assert not bool(got.isnan().any()) and tol_pair(got, want.float())[0]
    hit = torch.stack([(w.tier[LAYERS - 1][w.ids[LAYERS - 1].clamp(min=0).long()] == peer_tier(s)) & (w.ids[LAYERS - 1] >= 0) for s in range(4)]).any(dim=-1)
    never = torch.stack([torch.stack([((w.tier[l][w.ids[l].clamp(min=0).long()] == peer_tier(s)) & (w.ids[l] >= 0)).any(dim=1) for l in range(LAYERS)]).any(dim=0) for s in range(4)])
    assert bool((~never[3]).any()) and bool(hit[3].any())
    for s in range(4):                                                                  # what no layer needed never travelled, in neither direction
        base = int(w.x.host_part_slot_off[s]) + 16
        for r in torch.nonzero(~never[s])[:, 0].tolist():
            req = w.peer[s][80 + r * HID * 2: 80 + (r + 1) * HID * 2]
            ans = w.host[base + r * HID * part_bytes: base + (r + 1) * HID * part_bytes]
            assert bool((req == 0xFF).all()) == (s in seats)
            assert bool((ans == 0xFF).all()) == (s in seats and (knows is True or knows == SR.PUT))


def test_a_put_that_knows_nothing_and_a_turned_switch_stay_whole(sim):
    _reset(sim)()
    w = World(sim, 16)
    want = _want(w).float()
    assert tol_pair(w.round(1, seats=(3,)), want)[0]
    assert tol_pair(w.round(2, grid=False), want)[0]                                     # an eager / one-block round: no stamp, no marks, every row
    assert tol_pair(w.round(3, seats=(3,)), want)[0]
    w.state[pg.ST_ROUND] = 4
    got = []
    for l in range(LAYERS):                                                             # the switch turns between two puts, and once between a put and its tail
        got.append(w.layer(l, seats=(3,) if l % 2 else ()))
    assert tol_pair(torch.stack(got), want)[0]
    real, turned = w._tail, []
    w._tail = lambda *a: (_config(sim)(()), turned.append(1), real(*a))
    assert tol_pair(w.round(5, seats=(3,)), want)[0] and len(turned) == LAYERS


def test_the_one_block_adders_know_the_rule_too(sim):
    """Not a pair the backend launches (the rule is armed with the tail only) -- but no adder may read a row that did not travel."""
    _reset(sim)()
    w = World(sim, 16)
    want = _want(w).float()
    w._tail = lambda total, out, layer: sim.formhp_simn_wait_add_skip(w.x, total.data_ptr(), w.rows, layer, 3, w.seat_ctl.data_ptr(), 64)
    assert tol_pair(w.round(1, seats=(3,)), want)[0]


def test_more_rows_than_the_table_holds_travel_whole():
    src = (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
    head = (CSRC / "formhp_door_kernels.cuh").read_text(encoding="utf-8")
    assert re.findall(r"#define FORMHP_DOOR_ROWS_MAX (\d+)", src) == re.findall(r"#define FORMHP_DOOR_ROWS_MAX (\d+)", head)      # one number, two fall-backs
    assert all(re.search(re.escape(g) + r"[^;{]*n_rows <= FORMHP_SEATROWS_MAX", src) for g in ("rarm = g_formhp_seatrows_armed != 0u", "if (g_formhp_seatrows_armed != 0u", "FORMHP_PEERROWS_PUT) != 0u",
                                                                                              "if (!s_skip && (fetch ||"))        # the put, the adders, the partner's put and its wait
    assert f"#define FORMHP_SEATROWS_NOT_SENT 0x{SR.NOT_SENT:X}u" in src


# -- which seats, the switch, the line, the wiring -----------------------------------------------------------------------------------------------------------------------
def test_the_seats_are_the_partners_that_take_the_rule(monkeypatch):
    cards = topo.parse_peer_cards(CARDS, 4)
    assert SR.seats(cards, {}) == (0, 1, 2, 3) == SR.seats(cards, {SR.ENV: "auto"}) and SR.seats(topo.reference_cards(2), {}) == (0, 1)
    assert SR.seats(cards, {SR.ENV: "0"}) == () and SR.seats(cards, {SR.ENV: "2,3"}) == (2, 3)
    assert [SR.armed_seats(cards, {SR.ENV: v}) for v in ("auto", "0", "off", "2")] == [(0, 1, 2, 3), (0, 1, 2, 3), (), (2,)] and SR.armed_seats((), {}) == ()
    for bad in ("4", "x"):
        with pytest.raises(SR.SeatRowsError):
            SR.seats(cards, {SR.ENV: bad})
    assert SR.seats(cards, {SR.ENV: "3,0"}) == (0, 3)


def test_the_switch_file_turns_it_and_the_line_says_what_travelled(sim, monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_switches as sw

    assert SR.ENV in sw.NAMES
    monkeypatch.setenv(SR.ENV, "auto")
    _reset(sim)()
    now = [0.0]
    host = SR.HostRows(sim, topo.parse_peer_cards(CARDS, 4), (3,), "cpu", None, clock=lambda: now[0])
    w = World(sim, 24)
    w.round(1, seats=(3,))
    assert host.tick() is None
    now[0] = 61.0
    assert host.tick() is None                                                          # the copy is out, the next round reads it
    line = host.tick()
    hits = sum(int((w.tier[l][w.ids[l].long()] == 5).any(dim=1).sum()) for l in range(LAYERS))
    assert f"seats 3: {hits} of {24 * LAYERS} rows travelled" in line and f"{LAYERS} requests" in line
    with caplog.at_level(logging.INFO, logger=SR.logger.name):
        monkeypatch.setenv(SR.ENV, "0")
        host.tick()
        assert host.seats == () and "now for seats none" in caplog.text
        monkeypatch.setenv(SR.ENV, "0,9")
        host.tick()
        assert host.seats == () and "stays for seats none" in caplog.text
        monkeypatch.setenv(SR.ENV, "2,3")
        host.tick()
        assert host.seats == (2, 3)
    assert tol_pair(w.round(2), _want(w).float())[0]


def test_both_sides_are_armed_where_their_kernels_are(monkeypatch, caplog):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    monkeypatch.delenv(SR.ENV, raising=False)
    be = types.SimpleNamespace(n_peers=4, put_grid=True, put_grid_why="", tail=True, tail_why="", lib=object(), put_grid_keep=16, stream_fn=lambda: 0, max_rows=ROWS)
    with caplog.at_level(logging.INFO, logger=SR.logger.name):
        assert SR.arm_host(be, "cpu", experts=E) is None and "has no FORMHP-SEATROWS calls" in caplog.text                                  # an older library
        be.tail = False
        assert SR.arm_host(be, "cpu", experts=E) is None and "are not both armed" in caplog.text
        monkeypatch.setenv(SR.ENV, "off")
        assert SR.arm_host(be, "cpu", experts=E) is None and "OFF: FLLIPER_FORMHP_SEAT_ROWS=off" in caplog.text
        monkeypatch.delenv(SR.ENV)
        assert SR.arm_host(be, "cpu", experts=E, cards=()) is None and "this boot has no partner" in caplog.text
    import inspect

    from flliper.srt import formhp_graph_window as gw

    b = inspect.getsource(ops.CudaWindowBackend.bind_window) if hasattr(ops, "CudaWindowBackend") else (CSRC.parent / "formhp_graph_ops.py").read_text(encoding="utf-8")
    assert b.index("self.bind_tail(tier_of.device)") < b.index("_seatrows.arm_host(self")
    a = inspect.getsource(pg)
    assert a.index("ok, why = gr.putgrid_selftest()") < a.index("_seatrows.arm_partner(gr.kernels") < a.index("        gr.capture()\n")
    g = inspect.getsource(gw)
    assert g.count("FormhpGraphRuntime._seat_rows_tick(self)") == 2


def _partner_side(sim, wait=None):
    """What a partner's ``arm_partner`` is given: its kernels, on the simulated card."""
    lib = types.SimpleNamespace(**{k: getattr(sim, k) for k in CALLS})
    lib.formhp_xchg_launch_peer_wait = wait or (lambda e, h, ids, w, rows, layer, st: sim.formhp_sim_peer_wait(e, h, ids, w, rows, layer, 64))

    def rc(v, what, layer):
        assert v in (0, None), (what, v)

    return types.SimpleNamespace(lib=lib, stream_fn=lambda: 0, grid_ctl=None, _rc=rc, put_one_ep=lambda e, part, rows, layer: sim.formhp_sim_peer_put(e, part.data_ptr(), rows, layer, 64))


def _word(sim):
    """The partner's word as its kernels read it: does a wait fetch / a put answer the marked row of a request?"""
    out = []
    for fetch in (True, False):
        def wait(e, h, ids, w, rows, layer):
            sim.formhp_sim_peer_wait(e, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, 64)

        def put(e, part, rows, layer):
            sim.formhp_sim_peer_put(e, part.data_ptr(), rows, layer, 64)

        out.append(SR.partner_selftest(wait, put, lambda on: None, _reset(sim), _peer_ep(), max_rows=ROWS, device="cpu", fetch=fetch)[0])
    return {(True, False): SR.PUT | SR.FETCH, (False, True): SR.PUT, (False, False): 0}[tuple(out)]


def test_the_partner_is_armed_both_ways_and_follows_the_switch_for_the_way_there(sim, monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert SR.FETCH_ENV in sw.NAMES and str(envs.FLLIPER_FORMHP_SEAT_ROWS_FETCH.get()) == "1"
    monkeypatch.setattr(SR, "_PARTNER", None)
    monkeypatch.delenv(SR.ENV, raising=False)
    monkeypatch.delenv(SR.FETCH_ENV, raising=False)
    cards = topo.parse_peer_cards(CARDS, 4)
    kw = dict(seat=3, n_peers=4, rank=4, max_rows=ROWS, device="cpu", cards=cards)
    with caplog.at_level(logging.INFO, logger=SR.logger.name):
        assert SR.arm_partner(_partner_side(sim), _peer_ep(), **kw) and "SELFTEST OK rank 4 seat 3" in caplog.text and "fetches only the rows it was sent and answers only those" in caplog.text
        assert _word(sim) == SR.PUT | SR.FETCH
        SR.partner_tick()                                                                         # nothing changed: nothing said
        n = len(caplog.records)
        SR.partner_tick()
        assert len(caplog.records) == n
        monkeypatch.setenv(SR.FETCH_ENV, "0")
        SR.partner_tick()
        assert _word(sim) == SR.PUT and "fetches every one (FLLIPER_FORMHP_SEAT_ROWS_FETCH=0)" in caplog.records[-1].getMessage()
        monkeypatch.setenv(SR.FETCH_ENV, "1")
        SR.partner_tick()
        assert _word(sim) == SR.PUT | SR.FETCH
        monkeypatch.setenv(SR.FETCH_ENV, "0")                                                     # a boot that begins with 0
        assert SR.arm_partner(_partner_side(sim), _peer_ep(), **kw) and _word(sim) == SR.PUT
        monkeypatch.delenv(SR.FETCH_ENV)
        SR.partner_tick()
        assert _word(sim) == SR.PUT | SR.FETCH
    assert sim.formhp_xchg_peerrows_config(0, None) == 0


def test_a_fault_on_the_way_there_alone_costs_only_the_way_there(sim, monkeypatch, caplog):
    """A wait that takes a neighbour's row under the new rule and is right without it: every row is fetched again, loudly; the way back stays."""
    monkeypatch.setattr(SR, "_PARTNER", None)
    monkeypatch.delenv(SR.FETCH_ENV, raising=False)
    words = []

    def wait(e, h, ids, w, rows, layer, st):
        sim.formhp_sim_peer_wait(e, h, ids, w, rows, layer, 64)
        if words and words[-1] & SR.FETCH:
            ctypes.memset(h, 0x11, HID * 2 * rows)

    side = _partner_side(sim, wait)
    real = side.lib.formhp_xchg_peerrows_config
    side.lib.formhp_xchg_peerrows_config = lambda v, st: (words.append(int(v)), real(v, st))[1]
    monkeypatch.setattr(SR, "bind", lambda lib: None)
    kw = dict(seat=3, n_peers=4, rank=4, max_rows=ROWS, device="cpu", cards=topo.parse_peer_cards(CARDS, 4))
    with caplog.at_level(logging.INFO, logger=SR.logger.name):
        assert SR.arm_partner(side, _peer_ep(), **kw) is True
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "FETCHES EVERY ROW" in errors[0] and words[-1] == SR.PUT
    monkeypatch.setenv(SR.FETCH_ENV, "0")
    monkeypatch.setenv(SR.FETCH_ENV, "1")
    SR.partner_tick()
    assert words[-1] == SR.PUT                                                                     # the switch cannot turn on what failed
    assert sim.formhp_xchg_peerrows_config(0, None) == 0


def test_a_fault_of_the_switched_off_way_is_found_at_the_boot(sim, monkeypatch, caplog):
    """The way the switch turns to is one the card has run: a word that turns nothing back leaves the old copy for good."""
    monkeypatch.setattr(SR, "_PARTNER", None)
    monkeypatch.delenv(SR.FETCH_ENV, raising=False)
    side = _partner_side(sim)
    side.lib.formhp_xchg_peerrows_every = lambda v, st: 0                                          # the library takes the word and does nothing with it
    monkeypatch.setattr(SR, "bind", lambda lib: None)
    assert sim.formhp_xchg_peerrows_every(0, None) == 0
    with caplog.at_level(logging.INFO, logger=SR.logger.name):
        assert SR.arm_partner(side, _peer_ep(), seat=3, n_peers=4, rank=4, max_rows=ROWS, device="cpu", cards=topo.parse_peer_cards(CARDS, 4)) is True
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "FLLIPER_FORMHP_SEAT_ROWS_FETCH=0: rows 1: not every row was fetched" in errors[0] and _word(sim) == SR.PUT
    assert sim.formhp_xchg_peerrows_config(0, None) == 0


def test_rounds_go_on_while_both_switches_are_turned_all_the_time(sim):
    """The switch file's thread writes its words at any moment, also in the middle of a kernel: a block goes by ONE reading (threads that took two ways would meet at different barriers and hang)."""
    w = World(sim, 24)
    want, stop, turns = _want(w).float(), threading.Event(), [0]
    w.round(1, seats=(2, 3))
    assert sim.formhp_xchg_seatrows_stats_ptr(ctypes.byref(p := ctypes.c_uint64())) == 0
    sums = (ctypes.c_uint64 * SR.STATS).from_address(p.value)
    before = list(sums)

    def turn():
        while not stop.is_set():
            k = turns[0] = turns[0] + 1
            sim.formhp_xchg_seatrows_config(SR.mask_of(((), (3,), (2, 3), (2,))[k % 4]), None)
            sim.formhp_xchg_peerrows_every(k // 3 % 2, None)

    t = threading.Thread(target=turn, daemon=True)
    t.start()
    try:
        for no in range(2, 26):
            assert tol_pair(w.round(no), want)[0], no
    finally:
        stop.set()
        t.join()
        _config(sim)(())
        assert sim.formhp_xchg_peerrows_every(0, None) == 0 and sim.formhp_xchg_peerrows_config(0, None) == 0
    rounds, rows, sent = (int(a) - int(b) for a, b in zip(list(sums)[:3], before[:3]))
    assert turns[0] > 1000 and 0 < rounds < 24 * LAYERS and 0 < sent < rows                         # both kinds of requests were among them


def test_the_words_of_the_switch_have_one_reader_a_block_and_the_boots_words_are_constant():
    """CUDA C++ Programming Guide, __constant__: writing one while a grid that reads it runs is undefined. What the switch turns is in the card's memory, read by one thread; what is constant is
    written by the two calls of the boot, which no tick makes."""
    import inspect

    cu = (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
    code = re.sub(r"//[^\n]*", "", cu)
    lines = [x.strip() for x in code.splitlines()]
    for word, by in (("g_formhp_seatrows", "threadIdx.x == (blockDim.x > 1u ? 1u : 0u)"), ("g_formhp_peerrows_every", "t == 0u ?")):
        n = [i for i, x in enumerate(lines) if re.search(rf"\b{word}\b", x)]
        at = [lines[i] for i in n]
        assert len(at) == 3 and at[0] == f"__device__ uint32_t {word};" and f"*(volatile uint32_t*) &{word}" in at[1] and by in lines[n[1] - 1] + at[1] and "FORMHP_SEATROWS_SET(" in at[2], at    # (the thread stands in the line or in the one above)
    for word in ("g_formhp_seatrows_armed", "g_formhp_peerrows"):
        at = [x.strip() for x in code.splitlines() if re.search(rf"\b{word}\b", x)]
        assert at[0] == f"__constant__ uint32_t {word};" and sum("FORMHP_SEATROWS_SET(" in x for x in at) == 1, at
    for f in (SR.HostRows.tick, SR.HostRows.set, SR.PartnerRows.tick):
        assert "seatrows_arm" not in inspect.getsource(f) and "peerrows_config" not in inspect.getsource(f)


def test_a_host_that_was_not_armed_sends_every_row_whatever_the_switch_says(sim):
    w = World(sim, 12)
    assert sim.formhp_xchg_seatrows_arm(0, None) == 0
    try:
        assert tol_pair(w.round(3, seats=(3,)), _want(w).float())[0]
        assert not bool((w.peer[3][80: 80 + 12 * HID * 2] == 0xFF).view(12, -1).all(dim=1).any())
    finally:
        assert sim.formhp_xchg_seatrows_arm(1, None) == 0 and sim.formhp_xchg_peerrows_config(0, None) == 0
        _config(sim)(())


def test_arming_runs_the_self_test_and_a_failed_one_leaves_every_row(sim, monkeypatch, caplog):
    x, d = golden.sim_endpoints(2, n_peers=4)
    lib = types.SimpleNamespace(**{k: getattr(sim, k) for k in CALLS})
    lib.formhp_putgrid_launch = lambda *a: sim.formhp_simn_putgrid(*a[:14], 3, a[16], 3, 64, 0)
    lib.formhp_tail_launch = lambda *a: sim.formhp_simn_tail(*a[:8], 2, *a[9:13], 3, 64, 0)

    def rc(v, what, layer):
        assert v == 0, (what, v)

    be = types.SimpleNamespace(n_peers=4, put_grid=True, put_grid_why="", tail=True, tail_why="", lib=lib, put_grid_keep=-1, stream_fn=lambda: 0, max_rows=ROWS, xchg_ep=x, door_ep=d, _rc=rc)
    cards = topo.parse_peer_cards(CARDS, 4)
    monkeypatch.delenv(SR.ENV, raising=False)
    with caplog.at_level(logging.INFO, logger=SR.logger.name):
        host = SR.arm_host(be, "cpu", experts=E, cards=cards)
        assert host is not None and host.seats == (0, 1, 2, 3) and "FORMHP-SEATROWS SELFTEST OK" in caplog.text
        assert SR.arm_host(be, "cpu", experts=E, cards=cards, selftest=lambda: (False, "planted")) is None and "FORMHP-SEATROWS SELFTEST FAILED: planted" in caplog.text
    from flliper.srt import formhp_selftest_report as rep

    assert rep.verdict("FORMHP-SEATROWS SELFTEST FAILED: planted", logging.ERROR) is False and rep.name_of("FORMHP-SEATROWS SELFTEST FAILED: planted") == "FORMHP-SEATROWS"
    w = World(sim, 12)                                                                  # the failed one configured no seat: every row travels
    assert tol_pair(w.round(1), _want(w).float())[0]
    for s in range(4):                                                                  # ... to the 3080s as to the V100s: no row is left as nobody wrote it
        assert not bool((w.peer[s][80: 80 + 12 * HID * 2] == 0xFF).view(12, -1).all(dim=1).any()), s
