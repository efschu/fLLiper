# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-DOOR-EARLY): the put asks for the host's answer to the layer before at its first step, not when it settles the door.

The put kernel's own source on the CPU (formhp_xchg_sim), through the boot's own self-test: an answer that is there, one that comes late, somebody else's stamp. A kernel that takes the flag for the whole
answer has to fail it; the switch, a failed check and a card where it brings nothing have to leave the way of before, in the endpoint every recorded put carries."""
from __future__ import annotations

import ctypes
import itertools
import logging
import os
import re
import subprocess
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_graph_ops as ops

import test_formhp_barput_1029 as B

C = D.C


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return B._build(tmp_path_factory, "early")


def check(lib, blocks=3, order=1, rows=8, timed=0):
    x, d = B._eps(2)
    return ops.door_early_selftest(B._put_serial(lib), B._put_grid(lib, blocks, order), xep=x, dep=d, experts=32, rows=rows, device="cpu", timed=timed)


@pytest.mark.parametrize("blocks, order, rows", [(1, 0, 8), (3, 0, 8), (3, 1, 1), (4, 1, 8)])
def test_what_was_asked_early_is_taken_only_when_it_is_the_answer(sim, blocks, order, rows):
    ok, why = check(sim, blocks, order, rows)
    assert ok, why
    assert "one that comes late" in why and "somebody else's stamp" in why


LOOK = ctypes.CFUNCTYPE(None, ctypes.c_int)


def between(lib, blocks=1):
    """Every place the CPU can be at while the put reads the three words, in every order of them: (accepted from what was asked, the CPU's steps done by then, the request overwritten before the CPU
    was done with it, the put's bytes right, abort) a case. One slot, so that this put writes where the CPU still reads the last request."""
    rows, seq = 8, D.door_seq(3, 0, B.LAYERS)
    x, d = B._eps(2)
    d.geom = ops.GeomC(B.ROWS, B.HID, B.TOPK, 1)
    lay = D.MailboxLayout(max_rows=B.ROWS, hidden=B.HID, topk=B.TOPK, nslot=1)
    at, slot = lay.resp_slot_off(seq) + lay.resp_trailer_off, lay.req_slot_off(seq)
    g = torch.Generator().manual_seed(4)
    h, ids, w = torch.randn(rows, B.HID, generator=g).to(torch.bfloat16), torch.randint(0, 32, (rows, B.TOPK), generator=g, dtype=torch.int32), torch.rand(rows, B.TOPK, generator=g)
    tier = torch.randint(0, 3, (32,), generator=g, dtype=torch.uint8)
    lib.formhp_sim_ask.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    reference = None
    for reads in itertools.permutations((0, 2, 3)):                                              # flag, rows, stamp in every order; the word behind the flag means nothing
        order = (ctypes.c_int32 * 4)(*reads, 1)
        for when in itertools.combinations_with_replacement(range(5), 3):                         # before which read the CPU writes rows, stamp, flag; 4: after all of them
            for old_rows in (rows, rows + 1):
                s = ops._PutDoorScratch(x, d, lambda n: torch.zeros(int(n), dtype=torch.uint8), rows, round_no=3)
                q = s.door[at: at + 16].view(torch.int64)
                flag, req = s.door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64), s.door[slot: slot + 256]
                q[0], q[1], flag[0] = old_rows, seq - B.LAYERS, seq - 1
                req.fill_(0x5A)
                s.door_ctl[0], s.door_ctl[1] = 1, rows
                seen = {"steps": 0, "at_the_end": None, "early": False}

                def cpu(upto, q=q, flag=flag, req=req, seen=seen):
                    while seen["steps"] < upto:
                        if seen["steps"] == 0:
                            q[0] = rows
                        elif seen["steps"] == 1:
                            q[1] = seq
                        else:
                            seen["early"] = not bool((req == 0x5A).all())                       # its last look at the request
                            flag[0] = seq
                        seen["steps"] += 1

                def look(k, when=when, seen=seen):
                    cpu(sum(at_ <= k for at_ in when if at_ < 4))
                    if k == 4:
                        seen["at_the_end"] = seen["steps"]
                        rest.start()                                                            # what is still open comes while the put waits the old way

                cb, rest = LOOK(look), threading.Timer(0.001, cpu, (3,))
                lib.formhp_sim_ask(ctypes.cast(order, ctypes.c_void_p), ctypes.cast(cb, ctypes.c_void_p))
                try:
                    B._put_grid(lib, blocks, 0)(s.xep, s.dep, h, ids, w, rows, 1, tier, 32, s.seat_ctl, ids, w, s.door_ctl)
                finally:
                    rest.join()
                    lib.formhp_sim_ask(None, None)
                bytes_ = [t.clone() for t in (*s.peer, s.door, s.seat_ctl, s.door_ctl)]
                if reference is None:
                    reference = bytes_
                yield (reads, when, old_rows), (int(s.state[int(C["FORMHP_DSTATE_WAIT_NS"])]) == 0, seen["at_the_end"], seen["early"], all(torch.equal(a, b) for a, b in zip(bytes_, reference)),
                                                int(s.state[int(C["FORMHP_DSTATE_ABORT"])]), int(s.state[int(C["FORMHP_DSTATE_SEQ"])]) == seq)


def test_the_cpu_writes_between_any_two_of_the_reads(sim):
    n = taken = 0
    for case, (accepted, steps, early, same, abort, seq_ok) in between(sim):
        assert not abort and same and seq_ok, (case, abort, same)
        assert not early, (case, "the request was overwritten while the CPU still read it")
        assert not accepted or steps == 3, (case, "taken before the CPU was done")
        n, taken = n + 1, taken + accepted
    assert n == 6 * 35 * 2 and 0 < taken < n // 2, (n, taken)


def test_a_kernel_that_does_not_look_at_the_flag_goes_on_before_the_cpu_is_done(tmp_path_factory):
    lib = B._build(tmp_path_factory, "early_mut2", "-DFORMHP_DOOR_EARLY_MUTANT=2")
    assert any(accepted and steps < 3 or early for _case, (accepted, steps, early, *_rest) in between(lib))


def test_a_kernel_that_takes_the_flag_for_the_whole_answer_is_found(tmp_path_factory):
    ok, why = check(B._build(tmp_path_factory, "early_mut", "-DFORMHP_DOOR_EARLY_MUTANT=1"))
    assert not ok and "somebody else's stamp" in why, why


def test_asked_late_is_the_way_of_before(sim):
    """The word in the endpoint: with it nothing is asked early, the wait body leaves its own time behind; without it the wait's word is 0."""
    took = {}
    for how in (0, ops.DOOR_ASK_LATE):
        x, d = B._eps(2)
        s = ops._PutDoorScratch(x, d, lambda n: torch.zeros(int(n), dtype=torch.uint8), 8, round_no=3)
        lay = D.MailboxLayout(max_rows=B.ROWS, hidden=B.HID, topk=B.TOPK, nslot=2)
        seq = D.door_seq(3, 0, B.LAYERS)
        at = lay.resp_slot_off(seq) + lay.resp_trailer_off
        s.door[at: at + 16].view(torch.int64)[:] = torch.tensor([8, seq])
        s.door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64)[0] = seq
        s.door_ctl[0], s.door_ctl[1], s.dep.how = 1, 8, how
        g = torch.Generator().manual_seed(1)
        h, ids, w = torch.randn(8, B.HID, generator=g).to(torch.bfloat16), torch.randint(0, 32, (8, B.TOPK), generator=g, dtype=torch.int32), torch.rand(8, B.TOPK, generator=g)
        B._put_grid(sim, 3, 0)(s.xep, s.dep, h, ids, w, 8, 1, torch.zeros(32, dtype=torch.uint8), 32, s.seat_ctl, ids, w, s.door_ctl)
        assert int(s.state[int(C["FORMHP_DSTATE_ABORT"])]) == 0 and int(s.door_ctl[0]) == 0 and int(s.state[int(C["FORMHP_DSTATE_SEQ"])]) == seq
        took[how] = int(s.state[int(C["FORMHP_DSTATE_WAIT_NS"])])
    assert took[0] == 0 < took[ops.DOOR_ASK_LATE], took


def test_the_boots_whole_check_with_the_cpu_writing_while_the_put_runs(sim):
    ok, why = check(sim, timed=6)
    assert ok and "64 that come while the put runs" in why or why.startswith("no gain"), why


def test_a_round_without_a_wait_put_off_asks_nothing(sim):
    x, d = B._eps(2)
    ok, why = ops.putdoor_selftest(B._put_serial(sim), B._put_grid(sim, 3, 0), xep=x, dep=d, experts=32, max_rows=B.ROWS, device="cpu", rows_set=(1, 8))
    assert ok, why


def backend():
    be = object.__new__(ops.CudaGraphBackend)
    be.xchg_ep, be.door_ep = B._eps(2)
    return be


def test_the_boot_arms_it_only_where_it_is_right_and_quicker(monkeypatch, caplog):
    monkeypatch.delenv("FLLIPER_FORMHP_DOOR_EARLY", raising=False)
    be = backend()
    assert ops.door_early_enabled() and be.door_ep.how == 0
    with caplog.at_level(logging.INFO):
        assert be.bind_door_early("cpu", experts=32, selftest=lambda: (True, "6.0 -> 2.9 us")) and be.door_ep.how == 0 and be.door_early
        assert "FORMHP-DOOR-EARLY ON, self-test PASSED (6.0 -> 2.9 us)" in caplog.text
        assert not be.bind_door_early("cpu", experts=32, selftest=lambda: (False, "no gain: 3.0, 3.1")) and be.door_ep.how == ops.DOOR_ASK_LATE
        assert not any(r.levelno >= logging.ERROR for r in caplog.records)
        assert not be.bind_door_early("cpu", experts=32, selftest=lambda: (False, "an answer that is there: door differs")) and be.door_ep.how == ops.DOOR_ASK_LATE

        def broken():
            raise RuntimeError("no card")
        assert not be.bind_door_early("cpu", experts=32, selftest=broken) and "no card" in be.door_early_why
        assert sum(r.levelno >= logging.ERROR for r in caplog.records) == 2
        monkeypatch.setenv("FLLIPER_FORMHP_DOOR_EARLY", "0")
        be = backend()
        assert not be.bind_door_early("cpu", experts=32, selftest=lambda: (True, "")) and be.door_ep.how == ops.DOOR_ASK_LATE and "FLLIPER_FORMHP_DOOR_EARLY=0" in be.door_early_why


def test_the_put_grids_own_binding_calls_it_with_the_cards_kernels(monkeypatch):
    """``bind_put_grid`` as the boot calls it: behind its own check the early one runs, with the launchers the grid's check used."""
    be, seen = backend(), []
    be.put_door, be.max_rows, be.seat_ctl, be.stream_fn = True, B.ROWS, torch.zeros(4, dtype=torch.int64), lambda: 0
    be.lib = types.SimpleNamespace(formhp_putgrid_launch=lambda *a: seen.append(a[1].how) or 0, formhp_xchg_launch_put_skip=lambda *a: 0, formhp_door_launch_store_credit=lambda *a: 0)
    monkeypatch.setattr(ops, "set_grid_argtypes", lambda L: True)
    monkeypatch.setattr(ops, "putdoor_selftest", lambda serial, fused, **kw: (True, "played"))
    monkeypatch.setattr(be, "_rc", lambda rc, what, layer: None, raising=False)

    def early(serial, fused, *, xep, dep, experts, rows, device, sync):
        h = torch.zeros(1)
        fused(xep, dep, h, h, h, rows, 1, h, experts, h, h, h, h)
        return True, "played"

    monkeypatch.setattr(ops, "door_early_selftest", early)
    try:
        be._arm_seat_rows = lambda *a, **k: None
    except AttributeError:
        pass
    assert be.bind_put_grid("cpu", experts=32) and be.put_grid and be.door_early and seen == [0]


def test_the_word_travels_in_the_endpoint_both_sides_know():
    src = open(os.path.join(ops.CSRC_DIR, "formhp_door_device.cuh"), encoding="utf-8").read()
    assert int(re.search(r"#define FORMHP_DOOR_HOW_ASK_LATE (\d+)u", src).group(1)) == ops.DOOR_ASK_LATE
    fields = [f[0] for f in ops.DoorEndpointC._fields_]
    body = src[src.index("    int32_t n_mirrors;"): src.index("} FormhpDoorEndpoint;")]
    assert re.findall(r"^ +[\w*]+ (\w+);", body, re.M) == ["n_mirrors", "probe_mask", "load_mode", "claim_mode", "how", "trace"] == fields[fields.index("n_mirrors"):]


def test_only_the_card_that_can_ask_does(tmp_path):
    """sm_70 has no asynchronous copy: the source stands there without one; on sm_120 the ask lies in front of the leader's first barrier behind the ticket."""
    nvcc = B._nvcc()
    ptx = tmp_path / "x.ptx"
    r = subprocess.run([nvcc, "-std=c++17", "-ptx", "-arch=sm_120", "-O2", os.path.join(ops.CSRC_DIR, "formhp_xchg_kernels.cu"), "-o", str(ptx)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    s = ptx.read_text()
    i = s.index(".entry _Z20formhp_putgrid_kernel") if ".entry _Z20formhp_putgrid_kernel" in s else s.index("formhp_putgrid_kernel")
    body = s[i: s.index("\n}\n", i)]
    asks = [m.start() for m in re.finditer(r"cp\.async\.cg\.shared\.global", body)]
    assert len(asks) == 2 and body.index("cp.async.wait_all") > asks[1]
    assert re.search(r"bar\.sync|barrier\.sync", body[asks[1]: body.index("cp.async.wait_all")]), "the block goes on in between"
