# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-TAIL-QUICK): the window's tail that asks for everything it needs at once (formhp_xchg_kernels.cu, formhp_tail_quick).

The kernels are the real bodies in the host simulation, the classes the ones the boot runs, the card is host memory (formhp_card_on_host_1223):

  * against the unfused pair, for two to six partners, any order and number of blocks, without and with a shared expert's update -- and that the quick way was the one taken;
  * partners that answer while it waits, one that never does, one whose header belongs to another request, an abort that is already there;
  * the partners' credit comes when every block has read, not before;
  * the boot arms it after that and a race; whole rounds with rows left out (FORMHP-SEATROWS); planted faults show."""
from __future__ import annotations

import logging
import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_card_on_host_1223 as coh  # noqa: E402
import test_formhp_barput_1029 as B  # noqa: E402
import test_formhp_qwen_seat_rows_1223 as T  # noqa: E402
import test_formhp_qwen_seat_rows_real_1223 as R  # noqa: E402
import test_formhp_graphclock_1026 as tg  # noqa: E402
import test_v100_tail_shared_1224 as S  # noqa: E402
from flliper.srt import formhp_graphclock as gc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

world = tg.world

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

C, ENV, Q = D.C, "FLLIPER_FORMHP_TAIL_QUICK", ops.TAIL_HOW_QUICK
KERNELS = os.path.join(ops.CSRC_DIR, "formhp_xchg_kernels.cu")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return T._build(str(tmp_path_factory.mktemp("tail_quick")))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
    for name in (SR.ENV, ENV, S.ENV):
        monkeypatch.delenv(name, raising=False)


def scratch(partners, rows=24, want=None, layer=1, seed=5, deadline_ns=2_000_000_000):
    x, d = S._endpoints(partners, 2)
    x.deadline_ns = d.deadline_ns = deadline_ns
    s = ops._TailScratch(x, d, "cpu", rows=rows, layer=layer, want=want or (1,) * partners, cpu=False, gen=torch.Generator().manual_seed(seed))
    s.clock = torch.zeros((B.LAYERS, ops.TRACE_STRIDE if hasattr(ops, "TRACE_STRIDE") else 8), dtype=torch.int64), torch.zeros((B.LAYERS, 8), dtype=torch.int64)
    s.xep.trace, s.dep.trace = (t.data_ptr() for t in s.clock)
    return s


def tail_of(sim, partners, how=Q, blocks=5, order=0, threads=128):
    fn = S._ways(sim, partners, blocks, order, 2, threads, how=how)[1]

    def run(s, more=None):
        x, d, total, out, *rest = s.args()
        fn(x, d, total, out, more, *rest)
        return s
    return run


def was_quick(s):
    """Its one stamp for the flags, the door and the end of the wait (the other way takes a stamp each)."""
    x, d = (t[s.layer].tolist() for t in s.clock)
    return x[gc.WAIT_OK] > 0 and x[gc.WAIT_OK] == x[gc.COPY_END] == d[gc.WAIT_ENTER] == d[gc.WAIT_OK]


def word(s, name):
    return int(s.t["state"][int(C[f"FORMHP_DSTATE_{name}"])])


def credits(s):
    lo = int(s.xep.peer_consumed_flag_off) - s.peer_lo
    return [int(s.t[f"peer{i}"][lo: lo + 4].view(torch.int32)[0]) for i in range(s.n)]


# -- against the unfused pair ----------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("partners", [2, 3, 4, 6])
@pytest.mark.parametrize("blocks,order,threads", [(1, 0, 256), (3, 1, 128), (10, 2, 64), (5, 0, 200)])
def test_the_sum_and_every_word_are_the_ones_of_the_unfused_pair(sim, partners, blocks, order, threads):
    x, d = S._endpoints(partners, 2)
    serial, tail = S._ways(sim, partners, blocks, order, 2, threads, how=Q)
    ok, why = ops.tail_selftest(serial, lambda x, d, total, out, *rest: tail(x, d, total, out, None, *rest), xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=2, seed=partners)
    assert ok, why
    a, b = ops.tail_shared_pair(serial, tail)
    ok, why = ops.tail_selftest(a, b, xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=1, seed=partners + 100)
    assert ok, why


def test_fp32_partials_go_the_other_way(sim):
    x, d = S._endpoints(4, 4)
    serial, tail = S._ways(sim, 4, 3, 0, 2, 64, how=Q)
    ok, why = ops.tail_selftest(serial, lambda x, d, total, out, *rest: tail(x, d, total, out, None, *rest), xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=2)
    assert ok, why


@pytest.mark.parametrize("partners", [2, 4])
def test_which_way_a_layer_goes(sim, partners):
    run = tail_of(sim, partners)
    s = run(scratch(partners))
    assert was_quick(s) and word(s, "ABORT") == 0
    x, dtrace = (t[1].tolist() for t in s.clock)
    assert 0 < x[gc.WAIT_ENTER] <= x[gc.WAIT_OK] <= dtrace[gc.COPY_END] and dtrace[int(C["FORMHP_TRACE_DOOR_SKIPPED"])] == 1
    legs = gc.legs_from_trace(torch.where(torch.arange(8) == gc.REQ_STORED, s.clock[0][:, gc.WAIT_ENTER: gc.WAIT_ENTER + 1], s.clock[0]), B.LAYERS)
    assert len(legs["seat0"]) == len(legs["seat1"]) == 1, "the clock reads its stamps as before"
    none = run(scratch(partners, want=(0,) * partners))
    assert was_quick(none) and credits(none) == credits(scratch(partners)), "no partner asked: nobody waited for, nobody credited"
    last = run(scratch(partners, layer=B.LAYERS - 1))                                                    # the round's last layer waits for the door: here nobody answers it
    assert not was_quick(last)
    cold = scratch(partners)
    cold.t["n_cold"] += 1
    assert not was_quick(run(cold)), "a layer with an expert of the CPU's"
    over = scratch(partners)
    over.t["state"][int(C["FORMHP_DSTATE_ABORT"])] = 77
    before = credits(over)
    assert not was_quick(run(over)) and word(over, "ABORT") == 77 and credits(over) == before


# -- partners that take their time -------------------------------------------------------------------------------------------------------------------------------------------
def taken_back(s, seat):
    """The seat's answer is not there yet: another request's bytes lie in its slot, the flag is the last use's. -> what the partner does when it answers: payload, header, then the flag."""
    host, base, f = s.t["host"], int(s.xep.host_part_slot_off[seat]) - s.host_lo, int(s.xep.host_part_flag_off[seat]) - s.host_lo
    n = s.rows * B.HID * 2
    head, body, up = host[base: base + 16].clone(), host[base + 16: base + 16 + n].clone(), host[f: f + 4].clone()
    host[base: base + 16].view(torch.int32)[0] -= 1
    host[base + 16: base + 16 + n].view(torch.bfloat16).fill_(1000.0)
    host[f: f + 4].view(torch.int32)[0] -= 1

    def answer():
        host[base + 16: base + 16 + n] = body
        host[base: base + 16] = head
        host[f: f + 4].view(torch.int32)[0] = int(up.view(torch.int32)[0])
    return answer


@pytest.mark.parametrize("partners", [2, 4])
@pytest.mark.parametrize("seed", range(4))
def test_partners_answer_while_it_waits(sim, partners, seed):
    want = tail_of(sim, partners)(scratch(partners, seed=seed)).t["total"]
    s = scratch(partners, seed=seed)
    order = torch.randperm(partners, generator=torch.Generator().manual_seed(seed)).tolist()
    late = [taken_back(s, i) for i in order[: 1 + seed % partners]]
    through = threading.Event()

    def partner():
        for fn in late:
            time.sleep(0.03)
            assert not through.is_set(), "it went on without an answer"
            fn()
    t = threading.Thread(target=partner)
    t.start()
    tail_of(sim, partners)(s)
    through.set()
    t.join()
    assert word(s, "ABORT") == 0 and was_quick(s) and tol_pair(want, s.t["total"])[0]


def test_a_partner_that_never_answers_and_one_whose_header_is_anothers(sim):
    for how in (0, Q):                                                                                   # both ways name the same seat for the same reason
        s = scratch(4, deadline_ns=60_000_000)
        taken_back(s, 2), taken_back(s, 3)
        before = credits(s)
        tail_of(sim, 4, how=how)(s)
        dead = word(s, "ABORT")
        assert dead and credits(s) == before and bool(torch.isfinite(s.t["out"].float()).all())
        h = scratch(4)
        h.t["host"][int(h.xep.host_part_slot_off[1]) - h.host_lo:][:16].view(torch.int32)[0] += 4
        before = credits(h)
        tail_of(sim, 4, how=how)(h)
        assert credits(h) == before and bool(torch.isfinite(h.t["out"].float()).all())
        said = (dead, word(h, "ABORT")) if how == 0 else said if (dead, word(h, "ABORT")) == said else pytest.fail(f"{dead:#x} {word(h, 'ABORT'):#x} against {said[0]:#x} {said[1]:#x}")
    assert said[0] != said[1]


def _credit_is_watched(sim, s, seat, tail):
    """A partner that uses its slot again the moment it has the credit."""
    base, lo = int(s.xep.host_part_slot_off[seat]) - s.host_lo, int(s.xep.peer_consumed_flag_off) - s.peer_lo
    flag, old, over = s.t[f"peer{seat}"][lo: lo + 4].view(torch.int32), None, threading.Event()
    old = int(flag[0])

    def partner():
        while int(flag[0]) == old and not over.is_set():
            pass
        s.t["host"][base + 16: base + 16 + s.rows * B.HID * 2].view(torch.bfloat16).fill_(500.0)
    t = threading.Thread(target=partner)
    t.start()
    tail(s)
    over.set()
    t.join()
    assert int(flag[0]) != old
    return s.t["total"]


def test_the_credit_comes_when_every_block_has_read(sim):
    want = tail_of(sim, 4)(scratch(4)).t["total"]
    got = _credit_is_watched(sim, scratch(4), 3, tail_of(sim, 4, blocks=8, threads=64))
    assert tol_pair(want, got)[0]


# -- planted faults ----------------------------------------------------------------------------------------------------------------------------------------------------------
FAULTS = {
    "it goes on without the flag": ("if (!there) res = formhp_xchg_spin_part(xep, s, use, &sq_val[s], &sq_el[s]);", ";", "late"),
    "the header is not looked at": ("return hdr.x == seq && hdr.y == 0u && hdr.z == 1u && hdr.w == (uint32_t) n_rows; }", "return hdr.x != 0u || seq != 0u || n_rows != 0; }", "header"),
    "the first block gives the credit": ("+ 1ull == (formhp_u64) gridDim.x;\n        }\n        sq_last", "== 0ull;\n        }\n        sq_last", "credit"),
    "a skipped seat is not settled": ("if ((((want | gone) >> s) & 1u) == 0u) ctl[NP + s] = FORMHP_XCHG_PENDING_BIT | (formhp_u64) use;  // settled", "if ((((want | gone) >> s) & 1u) == 0u) ctl[NP + s] = 0ull;  // settled", "pair"),
    "the door's wait is forgotten": ("dctl[0] = (formhp_u64) layer + 1ull;\n                }\n                formhp_u64 at", "}\n                formhp_u64 at", "pair"),
    "the shared expert's update is left out": ("if (more != nullptr) formhp_tail_add8(t0, t1, m);", ";", "shared"),
    "the end is not counted back": ("c[FORMHP_GRID_DONE] = 0ull;\n            c[FORMHP_GRID_LAUNCH] = c[FORMHP_GRID_LAUNCH] + 1ull;\n        }\n        if (good)", "c[FORMHP_GRID_LAUNCH] = c[FORMHP_GRID_LAUNCH] + 1ull;\n        }\n        if (good)", "pair"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_planted_faults_show(tmp_path, fault):
    a, b, case = FAULTS[fault]
    src = open(KERNELS, encoding="utf-8").read()
    assert src.count(a) == 1, (src.count(a), a)
    bad = T._build(str(tmp_path), src=src.replace(a, b))
    x, d = S._endpoints(4, 2)
    serial, tail = S._ways(bad, 4, 5, 0, 2, 64, how=Q)
    if case in ("pair", "shared"):
        pair = ops.tail_shared_pair(serial, tail) if case == "shared" else (serial, lambda x, d, total, out, *rest: tail(x, d, total, out, None, *rest))
        ok, why = ops.tail_selftest(*pair, xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=2)
        assert not ok, why
        return
    s = scratch(4)
    if case == "late":
        answer = taken_back(s, 1)
        tail_of(bad, 4)(s)
        answer()
        assert word(s, "ABORT") or not tol_pair(tail_of(bad, 4)(scratch(4)).t["total"], s.t["total"])[0]
    elif case == "header":
        s.t["host"][int(s.xep.host_part_slot_off[1]) - s.host_lo:][:16].view(torch.int32)[0] += 4
        tail_of(bad, 4)(s)
        assert word(s, "ABORT") == 0                                                                      # what test_a_partner_.. asks for does not come
    else:
        want = tail_of(bad, 4, blocks=1)(scratch(4)).t["total"]
        assert not tol_pair(want, _credit_is_watched(bad, s, 3, tail_of(bad, 4, blocks=8, threads=64)))[0]


# -- the boot --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _said(caplog):
    return [r for r in caplog.records if r.getMessage().startswith(ops.TAIL_QUICK_TAG)]


def test_the_boot_arms_it_and_rounds_with_rows_left_out_are_right(sim, monkeypatch, caplog):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        lib = coh.CardLib(sim)
        rig = R.Rig(lib)
        assert rig.bind() is True and rig.be.tail_quick and rig.be.tail_shared, (rig.be.tail_quick_why, rig.be.tail_shared_why)
        assert len(_said(caplog)) == 1 and "ON, self-test PASSED" in _said(caplog)[0].getMessage() and "8 rows 12.00 -> 4.00" in _said(caplog)[0].getMessage()
        assert rig.be.seat_rows.seats == (0, 1, 2, 3) and [rig.arm_partner(s) for s in range(4)] == [True] * 4
        lib.log.clear()
        for no in (1, 2, 3):                                                                              # the last layer of each goes the other way, through the same launch
            assert tol_pair(rig.want(), rig.round(no)[0])[0] and R._only_theirs(rig), (rig.sent, rig.answered)
        assert lib.log.count("formhp_tailnx_launch") == 3 * R.LAYERS and "formhp_tailn_launch" not in lib.log
        rig.be.tail_quick = False                                                                         # and one of each kind behind each other: they share their counters
        assert tol_pair(rig.want(), rig.round(4)[0])[0]
        rig.be.tail_quick = True
        assert tol_pair(rig.want(), rig.round(5)[0])[0]


@pytest.mark.parametrize("how", ["switch", "library", "differs", "slower"])
def test_whatever_keeps_it_off_leaves_the_tail(sim, monkeypatch, caplog, how):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        if how == "switch":
            monkeypatch.setenv(ENV, "0")
        if how == "library":
            monkeypatch.setattr(ops, "NPEER_LAUNCHERS_MAYBE", {"formhp_tailx_launch": "formhp_no_such_launch"})
        if how == "slower":
            monkeypatch.setattr(ops, "tail_quick_race", lambda way, **kw: [(8, 4.0, 4.5), (48, 8.0, 7.9)])
        if how == "differs":
            real, n = ops.tail_selftest, []

            def third(*a, **kw):                                                                          # the tail's own, the shared expert's, then this one's
                n.append(1)
                return real(*a, **kw) if len(n) < 3 else (False, "rows 8 host: total differs in 3 elements")
            monkeypatch.setattr(ops, "tail_selftest", third)
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind() is True and rig.be.tail and not rig.be.tail_quick
        said = _said(caplog)
        assert len(said) == 1 and " OFF (" in said[0].getMessage() and said[0].levelno == (logging.INFO if how in ("switch", "slower") else logging.ERROR), [r.getMessage() for r in said]
        assert ("no gain: us a tail" in said[0].getMessage()) is (how == "slower") and rig.be.tail_shared is (how != "library")
        assert tol_pair(rig.want(), rig.round(1)[0])[0]


def test_the_race_times_both_ways_out_of_recorded_graphs_that_take_turns(sim):
    """The first card probe said "no gain: 8.39 -> 8.33" where the recorded graphs said 7.1 -> 4.4: launched one by one from Python the card waits for the host. Only what a graph replays counts."""
    x, d = S._endpoints(4, 2)
    now, taping, played, closed = [0.0], [False], [], []

    def way(quick):
        run = S._ways(sim, 4, 3, 0, 2, 64, how=Q if quick else 0)[1]

        def launch(x, d, total, out, *rest):
            run(x, d, total, out, None, *rest)
            now[0] += 0.0 if taping[0] else (0.010 if quick else 0.030) if played and played[-1] == "replay" else 5.0      # ms: a launch from Python costs what the host costs
        return launch

    class Card:
        def __init__(self, device):
            assert device == "cpu"

        def capture(self, fn):
            taping[0] = True
            out = fn()
            taping[0] = False

            def replay():
                played.append("replay")
                fn()
            return replay, out

        def close(self):
            closed.append(self)

    class Event:
        def record(self):
            self.t = now[0]

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.t - self.t
    got = ops.tail_quick_race(way, xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=3, turns=2, card=Card, events=Event)
    assert [(r, round(a, 6), round(b, 6)) for r, a, b in got] == [(8, 30.0, 10.0), (32, 30.0, 10.0), (B.ROWS, 30.0, 10.0)]
    assert len(closed) == 6 and len(played) == 3 * (2 + 2 * 2)                                           # two graphs a row count, each once ahead of the clock, then in turn


def test_the_cost_tables_samples_are_judged_as_under_the_tail_before(monkeypatch):
    """That one saw an answer that was already there 3 to 5 us behind the start of its wait: more than the clock's 2, so every layer counted as waited for, and the cost table is made of samples judged like
    that. This one sees it after one. The prices must not move in the start that measures it."""
    import numpy as np

    from flliper.srt import formhp_tier_cost as tc

    monkeypatch.delenv("FLLIPER_FORMHP_SEAT_TRACE", raising=False)
    L, us = 3, 1000

    def counted_as_arrivals(sees_after_us, quick):
        c = gc.FormhpGraphClock(L, "cpu", every=1, per_line=1, seats=4, emit=lambda line: None)
        c.tail_quick_fn = lambda: quick
        for l in range(L):
            t0 = 1_000_000 + l * 400 * us
            wait, seen = t0 + 70 * us, t0 + (70 + sees_after_us) * us                                   # the answers had been there since long before the wait
            x = [0] * gc.TRACE_STRIDE
            x[gc.STORE_ENTER], x[gc.REQ_STORED], x[gc.WAIT_ENTER], x[gc.WAIT_OK], x[gc.COPY_END] = t0, t0 + 10 * us, wait, seen + 1, seen + 2 * us
            x[gc.SEAT_SEEN[0]], x[gc.SEAT_SEEN[1]], x[gc.SEATS_STAMPED] = seen, seen, 1
            d = [0] * gc.TRACE_STRIDE
            d[gc.STORE_ENTER], d[gc.REQ_STORED], d[gc.WAIT_ENTER], d[gc.WAIT_OK], d[gc.COPY_END] = t0 + 11 * us, t0 + 12 * us, seen + 2 * us, seen + 2 * us, seen + 2 * us
            c.xchg_trace[l].copy_(torch.tensor(x))
            c.door_trace[l].copy_(torch.tensor(d))
            c.seat_trace[l].copy_(torch.tensor([seen] * 4 + [0] * (gc.SEAT_TRACE_STRIDE - 4)))
        got = []
        real = gc.seat_legs_from_trace
        monkeypatch.setattr(gc, "seat_legs_from_trace", lambda *a, **kw: got.append(real(*a, **kw)) or got[-1])
        c.before_replay()
        c.after_replay()
        monkeypatch.setattr(gc, "seat_legs_from_trace", real)
        (legs,) = got
        y = np.array([v[0] for v in legs["seat_n"]])
        level = np.array([float("nan") if v is None else v for v in legs["seat_c"]])
        assert len(y) == L and abs(y[0] - (60 + sees_after_us)) < 1e-9
        return int((~tc._cens_mask(y, level, tc.censor_tol_us())).sum())
    assert counted_as_arrivals(4, False) == L, "the tail before: every layer counted"
    assert counted_as_arrivals(1, True) == L, "this one: they go on counting"
    assert counted_as_arrivals(1, False) == 0, "without the word they would all have fallen away"


def test_the_real_wiring_tells_the_clock_which_tail_runs(world, monkeypatch):
    class Backend:
        max_rows, tail_quick = 4, False

        def __init__(self, exchange, spec, state_ptr, **kw):
            pass

    monkeypatch.delenv("FLLIPER_FORMHP_PEER_CARDS", raising=False)                                       # (that server has two partners)
    monkeypatch.setattr(ops, "CudaGraphBackend", Backend)
    g = tg.wiring.attach_graph_runtime(world().host, tg._Svc, device="cpu", deadline_ns=7)
    assert g.clock.tail_quick_fn() is False
    g.backend.tail_quick = True                                                                         # bound later than the clock, asked at every sample
    assert g.clock.tail_quick_fn() is True


def test_the_switch_is_on():
    assert ops.tail_quick_enabled()
