# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-1029: decode rounds beside a long prompt read (Basalt's variant).

CPU tests of formhp_pdconc: the kReadAlone rule, the gate's state machine on a stand-in scheduler driven like the overlap loop
(a decode round between every two chunks of a read beside the seats, none for a read <= 16384, no livelock when the hold
produces no decode), bit-identical decode and prefill outputs against the serialized order (a deterministic CPU model), the
1216-row lend cap through a laddered arena, the least-routed victim order, the SideRead mailbox (decode windows run WHILE a
chunk runs on the side thread; outputs bit-identical), the self-test, and the scheduler hook's place before the prefill pass.
"""

from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pdconc as P
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    yield
    P.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------
# stand-ins + a deterministic CPU model
# ---------------------------------------------------------------------------------------------------------------------------
class FM:
    def __init__(self, extend):
        self.e = extend

    def is_extend(self):
        return self.e

    def is_decode(self):
        return not self.e


class Batch:
    def __init__(self, reqs, extend, chunked_req=None):
        self.reqs = list(reqs)
        self.forward_mode = FM(extend)
        self.is_prefill_only = False
        self.chunked_req = chunked_req

    def is_empty(self):
        return not self.reqs


class Req:
    def __init__(self, rid, total):
        self.rid = rid
        self.origin_input_ids = list(range(total))
        self.prefix_indices = []
        self.extend_range = None


H = 16
_W = torch.Generator().manual_seed(7)
W1 = torch.randn(H, H, generator=_W, dtype=torch.float32)
W2 = torch.randn(H, 97, generator=_W, dtype=torch.float32)
EMB = torch.randn(97, H, generator=_W, dtype=torch.float32)


class Seat:
    """A decoding request: state h, one token per round (argmax of a fixed CPU model)."""

    def __init__(self, seed):
        self.h = torch.randn(H, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
        self.toks = []

    def step(self):
        self.h = torch.tanh(self.h @ W1 + EMB[self.toks[-1] if self.toks else 0])
        self.toks.append(int(torch.argmax(self.h @ W2)))


def prefill_chunk(state, ids):
    """A recurrent prefill over a chunk (order-dependent, like GDN): the read's state after the chunk."""
    for t in ids:
        state = torch.tanh(state @ W1 + EMB[t % 97])
    return state


def drive(total, width, seats, gate=True, dt_chunk=1.0, dt_decode=0.1, max_iter=400):
    """The overlap loop's order of a Form B host, reduced: each pass asks the gate, then runs a chunk of the read (prefill
    first) or a decode round. Returns (kinds, seat tokens, read state)."""
    t = [0.0]
    P.reset_for_tests(lambda: t[0])
    P.state().selftested = True
    req = Req("r1", total)
    sched = type("S", (), {})()
    sched.chunked_req = None
    sched.running_batch = Batch([object() for _ in range(len(seats))], extend=False)
    sched.last_batch = None
    st = torch.zeros(H)
    done = 0
    kinds = []
    for _ in range(max_iter):
        lb = sched.last_batch
        if lb is not None and sched.chunked_req is not None and lb.forward_mode.is_extend():
            # get_next_batch_to_run's merge: last_batch.filter_batch(chunked_req_to_exclude=[chunked_req]) BEFORE the gate
            lb.reqs = [r for r in lb.reqs if r is not sched.chunked_req]
        held = P.decode_turn(sched, sched.running_batch, sched.last_batch) if gate else False
        if not held and done < total:
            n = min(width, total - done)
            st = prefill_chunk(st, req.origin_input_ids[done:done + n])
            req.extend_range = Range(done, done + n)
            done += n
            req.prefix_indices = list(range(done))  # the stash after the chunk
            sched.chunked_req = req if done < total else None
            sched.last_batch = Batch([req], extend=True, chunked_req=sched.chunked_req)
            kinds.append("P")
            t[0] += dt_chunk
        elif any(len(s.toks) < 40 for s in seats):
            for s in seats:
                s.step()
            sched.last_batch = Batch(sched.running_batch.reqs, extend=False)
            kinds.append("D")
            t[0] += dt_decode
        else:
            break
    return "".join(kinds), [list(s.toks) for s in seats], st


# ---------------------------------------------------------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------------------------------------------------------
def test_read_alone_rule_is_basalts_16384():
    assert P.READ_ALONE_ROWS == 16384 and P.LEND_CAP_DECODING_ROWS == 1216 and P.DECODE_SHARE == 0.5
    assert not P.is_beside(16384)
    assert P.is_beside(16385)


def test_decode_runs_between_every_two_chunks_of_a_long_read():
    kinds, _, _ = drive(total=3 * 16384, width=16384, seats=[Seat(1), Seat(2)])
    head = kinds[: kinds.rindex("P") + 1]
    # P, decode turn, P, decode turn, P: never two chunks back to back, and 0.5 x 1.0 s / 0.1 s = 5 decode rounds a turn
    assert head == "P" + "DDDDD" + "P" + "DDDDD" + "P", head


def test_short_read_runs_alone_as_today(monkeypatch):
    """Basalt's kReadAlone order (the seats wait for a read <= 16384) -- kept under FLLIPER_FORMHP_PDCONC_DEADLINE_MS=0."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DEADLINE_MS", "0")
    kinds, _, _ = drive(total=16384, width=8192, seats=[Seat(1)])
    assert kinds.startswith("PP"), kinds


def test_short_read_gives_the_seats_a_turn_after_each_chunk():
    """formhp-k4-deadline-1102 (no multi-second stall while seats decode): a read <= kReadAlone gets a decode
    turn after each of its chunks too (0.5 x 1.0 s / 0.1 s = 5 rounds), outputs unchanged."""
    kinds, toks, st = drive(total=16384, width=8192, seats=[Seat(1)])
    head = kinds[: kinds.rindex("P") + 1]
    assert head == "P" + "DDDDD" + "P", kinds
    _, toks0, st0 = drive(total=16384, width=8192, seats=[Seat(1)], gate=False)
    assert toks == toks0 and torch.equal(st, st0)


def test_no_seats_no_hold():
    kinds, _, _ = drive(total=3 * 16384, width=16384, seats=[])
    assert kinds == "PPP", kinds


def test_switch_off_is_prefill_first(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    kinds, _, _ = drive(total=3 * 16384, width=16384, seats=[Seat(1)])
    assert kinds.startswith("PPP"), kinds


def test_decode_share_zero_holds_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", "0")
    kinds, _, _ = drive(total=3 * 16384, width=16384, seats=[Seat(1)])
    assert kinds.startswith("PPP"), kinds


def test_outputs_bit_identical_to_serialized_order():
    a_seats, b_seats = [Seat(1), Seat(2), Seat(3)], [Seat(1), Seat(2), Seat(3)]
    k_on, tok_on, st_on = drive(total=40000, width=16384, seats=a_seats, gate=True)
    k_off, tok_off, st_off = drive(total=40000, width=16384, seats=b_seats, gate=False)
    assert "PD" in k_on and k_off.startswith("PPP")
    assert tok_on == tok_off  # every seat's tokens, in order
    assert torch.equal(st_on, st_off)  # the read's state, bitwise


def test_hold_without_decode_ends_the_turn():
    t = [0.0]
    P.reset_for_tests(lambda: t[0])
    P.state().selftested = True
    req = Req("r", 3 * 16384)
    req.extend_range = Range(0, 16384)
    req.prefix_indices = list(range(16384))
    sched = type("S", (), {})()
    sched.chunked_req = None
    run = Batch([object()], extend=False)
    assert not P.decode_turn(sched, run, None)  # the pass that builds the first chunk
    sched.chunked_req = req
    t[0] = 1.0
    assert P.decode_turn(sched, run, Batch([], extend=True, chunked_req=req))  # turn opens after the (filtered) chunk
    t[0] = 1.01
    # the held pass ran nothing (retract / grow hold): last batch None -> the turn ends, the prefill goes on
    assert not P.decode_turn(sched, run, None)
    assert P.state().stats["nodecode"] == 1


def test_selftest_passes_on_a_scheduler_shape():
    s = type("S", (), {"chunked_req": None, "running_batch": None, "last_batch": None})()
    ok, why = P.selftest(s)
    assert ok, why
    ok, why = P.selftest(object())
    assert not ok and "chunked_req" in why


def test_failed_selftest_switches_gate_off():
    P.reset_for_tests()
    assert P.decode_turn(object(), None, None) is False
    assert P.state().disabled and not P.on()


# ---------------------------------------------------------------------------------------------------------------------------
# the lend cap
# ---------------------------------------------------------------------------------------------------------------------------
class Arena:
    """48 layers x 170 rows, 2.6367 MiB a row (granule-free stand-in); optional ladder: odd layers give up rows twice as fast."""

    def __init__(self, ladder=False):
        self.slots_boot = 170
        self.layer_rows = {l: 170 for l in range(48)}
        self.ladder = ladder
        self.row = 2_764_800

    def rows_of(self, l, k):
        if not self.ladder:
            return k
        d = self.slots_boot - k  # the ladder: odd layers give up two rows a level, even layers none
        return max(1, self.slots_boot - 2 * d) if l % 2 else self.slots_boot

    def freed(self, k):
        return sum((self.slots_boot - self.rows_of(l, k)) * self.row for l in self.layer_rows)


def test_loan_cap_counts_rows_not_bytes():
    a = Arena()
    cap, k0, k, rows = P.loan_cap_bytes(0, a.freed, a.rows_of, list(range(48)), 170, 1216)
    assert k0 == 170 and k == 170 - 25 and rows == 25 * 48 == 1200  # 26 stages would lend 1248 > 1216
    assert cap == 1200 * a.row
    # with a KV stage already taken (need0 = 10 stages): the loan counts beyond it
    need0 = a.freed(160)
    cap2, k0b, kb, rows2 = P.loan_cap_bytes(need0, a.freed, a.rows_of, list(range(48)), 170, 1216)
    assert (k0b, kb, rows2) == (160, 135, 1200) and cap2 == a.freed(135) - need0


def test_loan_cap_with_a_ladder():
    a = Arena(ladder=True)
    cap, k0, k, rows = P.loan_cap_bytes(0, a.freed, a.rows_of, list(range(48)), 170, 1216)
    assert rows <= 1216 and P.loan_rows(a.rows_of, list(range(48)), k0, k - 1) > 1216


class Ex:
    def __init__(self):
        self.arena = Arena()
        self.kv = None
        self.gdn = None
        self.tokens = 0
        self.boot_tokens = 0


def test_room_cap_only_beside_decode_and_never_forces_a_give_back():
    ex = Ex()
    P.state().proven = True
    assert P.room_cap_bytes(ex, decode_live=False, remaining=40000, held=0) is None
    assert P.room_cap_bytes(ex, decode_live=True, remaining=16000, held=0) is None  # read alone: no cap
    cap = P.room_cap_bytes(ex, decode_live=True, remaining=40000, held=0)
    assert cap == 1200 * 2_764_800
    big = 3000 * 2_764_800
    assert P.room_cap_bytes(ex, decode_live=True, remaining=40000, held=big) == big  # the loan it has is kept


def test_room_cap_switches(monkeypatch):
    ex = Ex()
    P.state().proven = True
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_LEND_CAP_ROWS", "0")
    assert P.room_cap_bytes(ex, True, 40000, 0) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_LEND_CAP_ROWS", "1216")
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    assert P.room_cap_bytes(ex, True, 40000, 0) is None


# ---------------------------------------------------------------------------------------------------------------------------
# stage 2: least routed
# ---------------------------------------------------------------------------------------------------------------------------
def test_routed_order_keeps_the_decodes_experts():
    dec = np.array([[0.0, 9.0, 0.0, 1.0]])  # the decode routes expert 1 (and 3)
    vict = np.array([[0.9, 0.1, 0.5, 0.2]])  # the old (prefill-heavy) victim heat says 1 is coldest
    h = P.routed_order_heat(dec, vict)
    order = list(np.argsort(h[0], kind="stable"))
    assert order[-1] == 1 and order[-2] == 3  # the routed ones are the last victims
    assert order[:2] == [2, 0]  # among the unrouted: the old heat breaks the tie (2 colder than 0)


class ExL:
    _lending = True

    def decode_heat(self):
        return np.array([[0.0, 5.0]])


def test_routed_heat_only_while_a_read_runs_beside(monkeypatch):
    heat = np.array([[0.1, 0.9]])
    ex = ExL()
    assert P.routed_heat(ex, heat) is heat  # no read beside the seats
    P.state().read = P._Read(rid="x", total=40000, beside=True, t0=0.0)
    assert P.routed_heat(ex, heat) is heat  # MUSS 2: not before a turn really decoded between two chunks
    P.state().proven = True
    got = P.routed_heat(ex, heat)
    assert got[0, 1] > got[0, 0]  # the decode's expert 1 is hot now
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_ROUTED", "0")
    assert P.routed_heat(ex, heat) is heat


def test_capture_stream_off_without_formhp(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    assert P.capture_stream(0) is None
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert P.capture_stream(1) is None  # a peer rank
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_PRIO", "0")
    assert P.capture_stream(0) is None


# ---------------------------------------------------------------------------------------------------------------------------
# stage 1b building block: the read on a side thread
# ---------------------------------------------------------------------------------------------------------------------------
def test_side_read_decode_rounds_run_while_a_chunk_runs_and_outputs_are_bitwise_equal():
    total, width = 4 * 512, 512
    ids = list(range(total))
    seats = [Seat(11), Seat(12)]
    ref = [Seat(11), Seat(12)]
    in_chunk = threading.Event()
    rounds_in_chunk = [0]
    jobs_on_main = []

    def decode_step():
        for s in seats:
            s.step()
        if in_chunk.is_set():
            rounds_in_chunk[0] += 1
        time.sleep(0.001)
        return True

    def read(post, should_stop):
        st = torch.zeros(H)
        for a in range(0, total, width):
            in_chunk.set()
            st = prefill_chunk(st, ids[a:a + width])
            time.sleep(0.03)  # the chunk's GPU time: the decode windows run meanwhile
            in_chunk.clear()
            post(lambda a=a: jobs_on_main.append((a, threading.current_thread().name)))
        return st

    sr = P.SideRead(decode_step, batch_on=lambda: len(seats[0].toks) < 10_000)
    ok, st_side, stats = sr.run(read)
    assert ok
    assert rounds_in_chunk[0] > 0 and stats.windows_during_read > 0  # decode WHILE the chunk runs
    assert [a for a, _ in jobs_on_main] == [0, 512, 1024, 1536]
    assert all(name == threading.current_thread().name for _, name in jobs_on_main)  # the mailbox jobs ran here
    for s in ref:
        for _ in range(len(seats[0].toks)):
            s.step()
    assert [s.toks for s in ref] == [s.toks for s in seats]
    assert torch.equal(st_side, prefill_chunk(torch.zeros(H), ids))


def test_side_read_failed_window_aborts_the_read():
    calls = [0]

    def decode_step():
        calls[0] += 1
        return calls[0] < 3

    def read(post, should_stop):
        for _ in range(1000):
            if should_stop():
                return "stopped"
            time.sleep(0.002)
        return "ran through"

    ok, out, _ = P.SideRead(decode_step, batch_on=lambda: True).run(read)
    assert not ok and out == "stopped"


# ---------------------------------------------------------------------------------------------------------------------------
# the hooks are where the design says
# ---------------------------------------------------------------------------------------------------------------------------
def _src(rel):
    with open(os.path.join(os.path.dirname(P.__file__), rel), encoding="utf-8") as f:
        return f.read()


def test_scheduler_gate_sits_before_the_prefill_pass():
    s = _src("managers/scheduler.py")
    g = s.index('self._admission_decline_note = "gate=formhp_pdconc_decode_turn"')
    p = s.index("prefill_plan = self.get_new_batch_prefill(running_batch)")
    assert g < p
    assert s.index('"gate=congruent_lane_cadence"') < g  # in the same elif chain, after the congruent lane's gate


def test_room_and_grow_and_capture_hooks_present():
    assert "_pdc.room_cap_bytes(ex, decode_live" in _src("formhp_chunk_fit.py")
    assert "_pdc.routed_heat(self, heat)" in _src("formhp_kv_elastic.py")
    assert "_pdc.capture_stream(_rank)" in _src("distributed/parallel_state.py")
    assert "def decode_heat(self)" in _src("layers/moe/formhp_swap_cascade.py")


# ---------------------------------------------------------------------------------------------------------------------------
# Q1 review 759fc483b: MUSS 1 / MUSS 2 / SOLL
# ---------------------------------------------------------------------------------------------------------------------------
def _real_filtered_chunk_batch(req):
    """A real ``ScheduleBatch`` after ``get_next_batch_to_run``'s merge filter: built with ``chunked_req`` as
    ``ScheduleBatch.init_new`` sets it, then the REAL ``filter_batch(chunked_req_to_exclude=[req])``."""
    from flliper.srt.managers.schedule_batch import ScheduleBatch
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    sb = ScheduleBatch.__new__(ScheduleBatch)
    sb.reqs = [req]
    sb.forward_mode = ForwardMode.EXTEND
    sb.chunked_req = req
    sb.filter_batch(chunked_req_to_exclude=[req])
    return sb


class RealReq(Req):
    finished_reason = None
    output_ids = []

    def finished(self):
        return False


def test_musst1_gate_opens_after_the_real_filter_batch():
    sb = _real_filtered_chunk_batch(RealReq("r", 3 * 16384))
    assert sb.reqs == [] and sb.forward_mode.is_extend()  # the request list no longer says it
    t = [0.0]
    P.reset_for_tests(lambda: t[0])
    P.state().selftested = True
    req = sb.chunked_req
    req.extend_range = Range(0, 16384)
    req.prefix_indices = list(range(16384))
    sched = type("S", (), {})()
    sched.chunked_req = None
    run = Batch([object(), object()], extend=False)
    assert not P.decode_turn(sched, run, None)  # the pass that builds the first chunk
    sched.chunked_req = req
    t[0] = 2.0
    assert P.decode_turn(sched, run, sb)  # the turn opens on the filtered real batch
    assert abs(P.state().turn_budget_s - 1.0) < 1e-9  # 0.5 x 2 s


def test_selftest_simulates_the_filter():
    s = type("S", (), {"chunked_req": None, "running_batch": None, "last_batch": None})()
    assert P.selftest(s) == (True, "ok")


def test_musst2_cap_and_routed_only_after_a_turn_really_decoded(monkeypatch):
    # formhp-lendcap-decoding-1102: this test pins the OLD gate (cap only after a proven turn); the new default caps a long read
    # with seats decoding from its first chunk (test_lendcap_decoding_caps_a_long_read_before_the_gate_is_proven)
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CAP_ON_DECODE", "0")
    ex = Ex()
    assert P.room_cap_bytes(ex, decode_live=True, remaining=40000, held=0) is None  # gate not proven: no cap
    assert P.lend_time_factor(40000) == 1.0
    # one read beside two seats through the gate: the first turn's held pass is followed by a decode round
    drive(total=3 * 16384, width=16384, seats=[Seat(1), Seat(2)])
    assert P.state().proven
    assert P.room_cap_bytes(ex, decode_live=True, remaining=40000, held=0) == 1200 * 2_764_800
    assert P.lend_time_factor(40000) == 1.5


def test_musst2_a_turn_without_decode_does_not_arm_the_cap(monkeypatch):
    # formhp-lendcap-decoding-1102: this test pins the OLD gate (cap only after a proven turn); the new default caps a long read
    # with seats decoding from its first chunk (test_lendcap_decoding_caps_a_long_read_before_the_gate_is_proven)
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CAP_ON_DECODE", "0")
    t = [0.0]
    P.reset_for_tests(lambda: t[0])
    P.state().selftested = True
    req = Req("r", 3 * 16384)
    req.extend_range = Range(0, 16384)
    req.prefix_indices = list(range(16384))
    sched = type("S", (), {})()
    sched.chunked_req = None
    run = Batch([object()], extend=False)
    P.decode_turn(sched, run, None)
    sched.chunked_req = req
    t[0] = 1.0
    assert P.decode_turn(sched, run, Batch([], extend=True, chunked_req=req))
    t[0] = 1.01
    assert not P.decode_turn(sched, run, None)  # no decode ran: no-decode
    assert not P.state().proven
    assert P.room_cap_bytes(Ex(), True, 40000, 0) is None


def test_decode_share_is_clamped(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", "50")
    assert P.decode_share() == P.DECODE_SHARE_MAX == 2.0
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", "-1")
    assert P.decode_share() == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_DECODE_SHARE", "nan")
    assert P.decode_share() == P.DECODE_SHARE


def test_decode_balance_prices_the_turns():
    from flliper.srt import formhp_chunk_fit as cf

    base = cf.decode_balance(2, 16384, 40000, line=(800.0, 0.13))
    P.state().proven = True
    P.state().read = P._Read(rid="x", total=40000, beside=True, t0=0.0)
    beside = cf.decode_balance(2, 16384, 40000, line=(800.0, 0.13))
    assert beside[0] == base[0] and abs(beside[1] - 1.5 * base[1]) < 1e-6


def test_prio_capture_only_inside_the_decode_runners_scope(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    made = []

    class FakeStream:
        @staticmethod
        def priority_range():
            return (0, -5)

        def __init__(self, priority=0):
            made.append(priority)

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    assert P.capture_stream(0) is None and made == []  # a prefill / other capture on rank 0: the stock stream
    with P.decode_capture_scope():
        assert P.capture_stream(0) is not None and made == [-4]  # one below the greatest: the round's branches have that (qwen-v100-1223)
        monkeypatch.setenv("FLLIPER_FORMHP_BRANCH_FIRST", "0")
        assert P.capture_stream(0) is not None and made == [-4, -5]
        assert P.capture_stream(1) is None  # a peer
    assert not P.in_decode_capture()
    src = _src("model_executor/runner/decode_cuda_graph_runner.py")
    assert "_pdc_decode_capture(), graph_capture()" in src


def test_room_applies_the_cap_through_the_real_chunkfit_room(monkeypatch):
    """Kills the mutant 'cap never applied in ChunkFit.room': the real room() grows to the pdconc cap, not to its own."""
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LONGREST", "0")  # formhp-paket-p-1104: this pins the old gates (a long rest now gets the long-rest room, test_formhp_paket_p_1104)
    import sys
    import types

    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_kv_elastic as ke

    MIB = 1 << 20

    class Ex2:
        def __init__(self):
            self.transient = 0
            self.k = 170
            self.arena = types.SimpleNamespace(slots_boot=170, mapped=lambda k: int(k) * 127 * MIB)
            self.room_owed = False
            self.sets = []
            self.last_handback = None

        def set_transient(self, n):
            self.transient = int(n)
            self.sets.append(int(n))
            return types.SimpleNamespace(ms=100.0, arena_mib=0.0, demoted=0)

    ex = Ex2()
    card = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None, empty_cache=lambda: None,
                                   mem_get_info=lambda *a, **k: (1000 * MIB, 32111 * MIB), current_device=lambda: 0,
                                   current_stream=lambda: types.SimpleNamespace(cuda_stream=0)),
        device=lambda *a, **k: None)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (1944 * MIB, 400 * MIB, 0))
    monkeypatch.setitem(sys.modules, "torch", card)
    f = cf.ChunkFit(16384, 64)
    f._avail = 1000 * MIB
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: int(rows) * MIB)  # 1 MiB a row
    monkeypatch.setattr(cf.ChunkFit, "room_cap_bytes", lambda self, *a, **k: 30000 * MIB)  # the room's own cap: large
    monkeypatch.setattr(cf.ChunkFit, "room_balance", lambda self, sv: None)
    monkeypatch.setattr(cf, "decode_balance", lambda *a, **k: None)
    monkeypatch.setattr(P, "room_cap_bytes", lambda ex_, dl, rem, held: 3000 * MIB if dl else None)
    f.room(2048, 40000, decode_live=True, long_queued=False)
    assert ex.sets, "room() did not grow at all"
    assert ex.sets[-1] == 3000 * MIB, ex.sets[-1] // MIB  # the pdconc cap, not the room's own 30000 MiB


# ---------------------------------------------------------------------------------------------------------------------------
# stage 1b: green-context partitions (f bench: priority alone f=3.3, green 88/82 f=1.6)
# ---------------------------------------------------------------------------------------------------------------------------
class _Res:
    def __init__(self, n):
        self.sm = type("SM", (), {"smCount": n})()


def test_green_split_only_when_the_side_path_is_ready(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    calls = []

    def splitter(dev, counts):
        calls.append(list(counts))
        return ["P-stream", "D-stream"], [_Res(88), _Res(82)]

    import flliper.srt.formhp_pdconc as M

    class FakeStream:
        @staticmethod
        def priority_range():
            return (0, -5)

        def __init__(self, priority=0):
            self.priority = priority

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    # stage 1 (side path not ready): the decode capture keeps the priority stream, no partition is made
    with P.decode_capture_scope():
        assert isinstance(P.capture_stream(0), FakeStream)
    assert P.prefill_side_stream() is None and calls == []
    # 1b ready: the decode graphs are captured IN the decode partition, the side read gets the prefill partition
    P.set_side_ready(lambda: (True, "test"))
    try:
        assert P.green_split(device="cuda:0", splitter=splitter, selftest=lambda s, d: (True, "ok")) == ("P-stream", "D-stream")
        assert calls == [[88]]
        with P.decode_capture_scope():
            # Q1 pdconc1b MUSS 2: the decode graphs stay on the whole card by default (partition decode +22 % alone)
            assert isinstance(P.capture_stream(0), FakeStream)
        monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_GREEN_DECODE", "1")
        with P.decode_capture_scope():
            assert P.capture_stream(0) == "D-stream"
        monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_GREEN_DECODE")
        assert P.prefill_side_stream() == "P-stream"
        monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_GREEN", "0")
        assert P.green_split() is None
    finally:
        P.set_side_ready(lambda: (False, "stage 1b not wired"))


def test_green_split_refusal_is_named_and_keeps_priority(monkeypatch):
    def bad(dev, counts):
        raise RuntimeError("sum of SMs exceeds the device")

    assert P.green_split(device="cuda:0", splitter=bad) is None
    assert "exceeds" in P._GREEN["why"]
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_PREFILL_SM", "3")
    assert P.prefill_sm() == 8  # never below the sm_120 granularity


def test_lendcap_decoding_caps_a_long_read_before_the_gate_is_proven(monkeypatch):
    """formhp-lendcap-decoding-1102 (230z5: 11632 MiB lent for a 249495-row read while 3-4 seats decoded): with seats
    decoding, a read longer than kReadAlone is capped from its first chunk, also before the pdconc gate is proven."""
    ex = Ex()
    P.state().proven = False
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_CAP_ON_DECODE", raising=False)
    cap = P.room_cap_bytes(ex, decode_live=True, remaining=249495, held=0)
    assert cap == 1200 * 2_764_800
    assert P.room_cap_bytes(ex, decode_live=True, remaining=16000, held=0) is None  # a short read still runs alone
    assert P.room_cap_bytes(ex, decode_live=False, remaining=249495, held=0) is None  # nobody decodes: no cap
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_CAP_ON_DECODE", "0")
    assert P.room_cap_bytes(ex, decode_live=True, remaining=249495, held=0) is None  # old rule: only a proven gate
