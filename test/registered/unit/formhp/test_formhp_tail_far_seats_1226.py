# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TAIL-QUICK where a partner's answers lie in the host's memory (the V100s): one block of the grid looks for them, the others read this card's memory only (formhp_xchg_kernels.cu, formhp_tail_quick).

The real kernel bodies in the host simulation, whose loads are counted by block for the stretch a far seat's flag and header lie in:

  * the sums, words and credits of the unfused pair for every set of far seats, orders and numbers of blocks, without and with a shared expert's update;
  * the first look goes nowhere near the far flags, a seat that is not asked is not looked at, and the switch at 0 costs what the tail before cost;
  * some blocks one way, some the other (the switch's word came in between), whoever leads: nothing is left out;
  * the start: where the answers lie, a card that promises no order of writes, a library that cannot say; the race with the answers where they are; planted faults show."""
from __future__ import annotations

import ctypes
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
import test_v100_tail_quick_1224 as K  # noqa: E402
import test_v100_tail_shared_1224 as S  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_order as po  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

FAR = 0b1100                                                                                             # the Qwen's world: seats 0 and 1 are 3080s, 2 and 3 V100s
u64 = ctypes.c_uint64


def _typed(lib):
    lib.formhp_sim_watch.argtypes, lib.formhp_sim_watched.argtypes, lib.formhp_sim_far.argtypes = [u64, u64], [ctypes.c_void_p, ctypes.c_int], [ctypes.c_uint32]
    return lib


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _typed(T._build(str(tmp_path_factory.mktemp("tail_far"))))


@pytest.fixture(autouse=True)
def _env(monkeypatch, sim):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
    for name in (SR.ENV, K.ENV, S.ENV):
        monkeypatch.delenv(name, raising=False)
    sim.formhp_sim_far(0)
    yield
    sim.formhp_sim_far(0)
    sim.formhp_sim_watch(0, 0)


def how(far, quick=True):
    return (ops.TAIL_HOW_QUICK if quick else 0) | far << ops.TAIL_HOW_FAR


def scratch(partners=4, far=FAR, rows=24, want=None, layer=1, seed=5, deadline_ns=2_000_000_000):
    x, d = S._endpoints(partners, 2)
    x.deadline_ns = d.deadline_ns = deadline_ns
    s = ops._TailScratch(x, d, "cpu", rows=rows, layer=layer, want=want or (1,) * partners, cpu=False, gen=torch.Generator().manual_seed(seed), far=far)
    s.clock = torch.zeros((B.LAYERS, 8), dtype=torch.int64), torch.zeros((B.LAYERS, 8), dtype=torch.int64)
    s.xep.trace, s.dep.trace = (t.data_ptr() for t in s.clock)
    return s


def looks(sim, s, seat, run, blocks):
    """How often each block's loads began in the far seat's flag or header."""
    p = s.t[f"far{seat}"].data_ptr()
    sim.formhp_sim_watch(p, p + s.FAR_SLOT + 16)
    run(s)
    out = (u64 * 128)()
    sim.formhp_sim_watched(out, 128)
    sim.formhp_sim_watch(0, 0)
    assert not any(out[blocks:])
    return list(out[:blocks])


# -- the same sums ----------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("partners,far", [(2, 0b10), (2, 0b11), (4, FAR), (4, 0b0101), (4, 0b1111), (6, 0b110010)])
@pytest.mark.parametrize("blocks,order,threads", [(1, 0, 256), (3, 1, 128), (10, 2, 64)])
def test_the_sum_and_every_word_are_the_ones_of_the_unfused_pair(sim, partners, far, blocks, order, threads):
    x, d = S._endpoints(partners, 2)
    serial, tail = S._ways(sim, partners, blocks, order, 2, threads, how=how(far))
    ok, why = ops.tail_selftest(serial, lambda x, d, total, out, *rest: tail(x, d, total, out, None, *rest), xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=2, seed=partners, far=far)
    assert ok, why
    ok, why = ops.tail_selftest(*ops.tail_shared_pair(serial, tail), xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=1, seed=partners + 100, far=far)
    assert ok, why


def test_the_scratch_leaves_nothing_of_a_far_answer_in_the_window():
    s, near = scratch(), scratch(far=0)
    for seat in range(4):
        slot, flag = int(near.xep.host_part_slot_off[seat]) - near.host_lo, int(near.xep.host_part_flag_off[seat]) - near.host_lo
        size = 16 + s.rows * B.HID * 2
        far = bool(FAR >> seat & 1)
        there = s.t["host"][slot: slot + size], s.t["host"][flag: flag + 4]
        assert all(bool((t == 0x5A).all()) for t in there) is far
        mine = near.t["host"][slot: slot + size], near.t["host"][flag: flag + 4]
        if far:
            buf = s.t[f"far{seat}"]
            assert torch.equal(buf[s.FAR_SLOT: s.FAR_SLOT + size], mine[0]) and torch.equal(buf[:4], mine[1])
            assert (int(s.xep.host_win) + int(s.xep.host_part_flag_off[seat])) % (1 << 64) == buf.data_ptr()
    again = ops._TailScratch(*S._endpoints(4, 2), "cpu", rows=24, layer=1, want=(1,) * 4, cpu=False, gen=torch.Generator(), src=s, far=FAR)
    assert torch.equal(again.t["far2"], s.t["far2"]) and again.t["far2"].data_ptr() != s.t["far2"].data_ptr()


# -- who looks where --------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", [0, 1])
def test_one_block_looks_for_a_far_answer(sim, order):
    blocks = 10
    got = looks(sim, scratch(), 3, K.tail_of(sim, 4, how=how(FAR), blocks=blocks, order=order, threads=64), blocks)
    first = 0 if order == 0 else blocks - 1
    assert [bool(n) for n in got] == [i == first for i in range(blocks)] and got[first] == 2, got           # its header and its flag, one way over the bus
    every = looks(sim, scratch(), 3, K.tail_of(sim, 4, how=how(0), blocks=blocks, order=order, threads=64), blocks)
    assert all(every), "not told where the answers lie every block looks itself: that was the cost"


def test_a_far_seat_that_is_not_asked_is_not_looked_at(sim):
    s = scratch(want=(1, 1, 0, 1))
    assert not any(looks(sim, s, 2, K.tail_of(sim, 4, how=how(FAR), blocks=5), 5)) and K.was_quick(s) and K.word(s, "ABORT") == 0


def test_the_switch_at_0_looks_no_more_often_than_the_tail_before(sim):
    def ways(word):
        assert sim.formhp_xchg_ways(word, None) == 0
    before = looks(sim, scratch(), 3, K.tail_of(sim, 4, how=0, blocks=6), 6)
    ways(2)
    try:
        s = scratch()
        now = looks(sim, s, 3, K.tail_of(sim, 4, how=how(FAR), blocks=6), 6)
    finally:
        ways(0)
    assert now == before and not K.was_quick(s) and sum(1 for n in now if n) == 1
    assert tol_pair(K.tail_of(sim, 4, how=0)(scratch()).t["total"], s.t["total"])[0]


@pytest.mark.parametrize("want", [(1, 1, 0, 0), (0, 0, 1, 0)])
def test_whoever_finds_everything_here_waits_for_nobody(sim, want, tmp_path):
    """The same kernel, but the first block's word never comes: only a block that needs it may miss it."""
    src = open(K.KERNELS, encoding="utf-8").read()
    a = "            formhp_grid_publish(tctl, sq_w[LAUNCH], fine ? "
    assert src.count(a) == 1
    b = "    for (;;) {\n        const formhp_u64 v = formhp_ld_acquire_gpu_u64(ctl + FORMHP_GRID_GO);\n"
    assert src.count(b) == 1
    mute = _typed(T._build(str(tmp_path), src=src.replace(a, "            if (false) formhp_grid_publish(tctl, sq_w[LAUNCH], fine ? ").replace(b, "    for (;;) {\n        if (ctl != nullptr) return 0u;\n        const formhp_u64 v = 0ull;\n")))
    s = K.tail_of(mute, 4, how=how(FAR), blocks=5)(scratch(want=want))
    good = K.tail_of(sim, 4, how=how(FAR), blocks=5)(scratch(want=want)).t["total"]
    assert tol_pair(good, s.t["total"])[0] is (want == (1, 1, 0, 0))


# -- both ways in one grid --------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("odd", [0, 1])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("far,want", [(FAR, (1, 1, 1, 1)), (FAR, (1, 0, 0, 1)), (0, (1, 1, 1, 1))])
def test_blocks_that_go_different_ways_leave_nothing_out(tmp_path_factory, sim, odd, order, far, want):
    """The switch's word can change while a grid runs. Whoever has the first ticket gives a word the others understand."""
    src = open(K.KERNELS, encoding="utf-8").read()
    a = "(sq_w[WAYS] & FORMHP_WAYS_TAIL_OLD) != 0ull) return FORMHP_QUICK_ENTERED;"
    assert src.count(a) == 1
    key = f"mixed{odd}"
    lib = _MIXED.get(key)
    if lib is None:
        lib = _MIXED[key] = _typed(T._build(str(tmp_path_factory.mktemp(key)), src=src.replace(a, f"(blockIdx.x & 1u) == {odd}u) return FORMHP_QUICK_ENTERED;")))
    good = K.tail_of(sim, 4, how=0, blocks=6)(scratch(far=far, want=want))
    s = scratch(far=far, want=want)
    before = [int(v) for v in s.t["grid_ctl"]]
    for _ in range(2):                                                                                   # the counters are left as they were found
        s = scratch(far=far, want=want)
        K.tail_of(lib, 4, how=how(far), blocks=6, order=order)(s)
        assert tol_pair(good.t["total"], s.t["total"])[0] and tol_pair(good.t["out"].float(), s.t["out"].float())[0]
        assert K.credits(s) == K.credits(good) and K.word(s, "ABORT") == 0 and torch.equal(s.t["seat_ctl"], good.t["seat_ctl"]) and torch.equal(s.t["door_ctl"], good.t["door_ctl"])
        assert [int(v) for v in s.t["grid_ctl"]][8:10] == before[8:10] == [0, 0]


_MIXED = {}


# -- partners that take their time ------------------------------------------------------------------------------------------------------------------------------------------
def taken_back(s, seat):
    """As K.taken_back, for an answer in the host's memory too."""
    if f"far{seat}" not in s.t:
        return K.taken_back(s, seat)
    buf = s.t[f"far{seat}"]
    n = s.rows * B.HID * 2
    head, body = buf[s.FAR_SLOT: s.FAR_SLOT + 16], buf[s.FAR_SLOT + 16: s.FAR_SLOT + 16 + n]
    keep, up = (head.clone(), body.clone()), int(buf[:4].view(torch.int32)[0])
    head.view(torch.int32)[0] -= 1
    body.view(torch.bfloat16).fill_(1000.0)
    buf[:4].view(torch.int32)[0] -= 1

    def answer():
        body.copy_(keep[1])
        head.copy_(keep[0])
        buf[:4].view(torch.int32)[0] = up
    return answer


@pytest.mark.parametrize("late", [(2,), (3, 0), (1,), (2, 3, 0, 1)])
@pytest.mark.parametrize("order", [0, 1])
def test_answers_that_come_while_it_waits(sim, late, order):
    want = K.tail_of(sim, 4, how=0)(scratch()).t["total"]
    s = scratch()
    fns, through = [taken_back(s, i) for i in late], threading.Event()

    def partner():
        for fn in fns:
            time.sleep(0.03)
            assert not through.is_set(), "it went on without an answer"
            fn()
    t = threading.Thread(target=partner)
    t.start()
    K.tail_of(sim, 4, how=how(FAR), blocks=6, order=order)(s)
    through.set()
    t.join()
    assert K.word(s, "ABORT") == 0 and K.was_quick(s) and tol_pair(want, s.t["total"])[0]


def test_a_far_partner_that_never_answers_and_one_whose_header_is_anothers(sim):
    said = []
    for h in (0, how(FAR)):                                                                              # both ways name the same seat for the same reason
        s = scratch(deadline_ns=60_000_000)
        taken_back(s, 3)
        before = K.credits(s)
        K.tail_of(sim, 4, how=h)(s)
        assert K.word(s, "ABORT") and K.credits(s) == before and bool(torch.isfinite(s.t["out"].float()).all())
        o = scratch()
        o.t["far2"][o.FAR_SLOT: o.FAR_SLOT + 16].view(torch.int32)[0] += 4
        K.tail_of(sim, 4, how=h)(o)
        assert K.word(o, "ABORT") and K.credits(o) == before and bool(torch.isfinite(o.t["out"].float()).all())
        said.append((K.word(s, "ABORT"), K.word(o, "ABORT")))
    assert said[0] == said[1] and said[0][0] != said[0][1]


# -- the start --------------------------------------------------------------------------------------------------------------------------------------------------------------
def _said(caplog):
    return [r for r in caplog.records if r.getMessage().startswith(ops.TAIL_QUICK_TAG)]


@pytest.mark.parametrize("far", [FAR, 0])
def test_the_start_asks_where_the_answers_lie_and_every_round_says_so(sim, monkeypatch, caplog, far):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        sim.formhp_sim_far(far)
        raced, hows = [], []
        monkeypatch.setattr(ops, "tail_quick_race", lambda way, **kw: raced.append(kw["far"]) or [(8, 7.0, 4.5)])
        lib = coh.CardLib(sim)
        real = lib.formhp_tailnx_launch
        lib.formhp_tailnx_launch = lambda *a: hows.append(int(a[5])) or real(*a)
        rig = R.Rig(lib)
        assert rig.bind() is True and rig.be.tail_quick and rig.be.far_seats == far, rig.be.tail_quick_why
        assert raced == [far] and f"answers in the host's memory: seats {'2,3' if far else 'none'}" in _said(caplog)[0].getMessage()
        hows.clear()
        for no in (1, 2):                                                                                # (its windows are all in one memory: what is far here is only said to be)
            assert tol_pair(rig.want(), rig.round(no)[0])[0]
        assert set(hows) == {how(far)}


@pytest.mark.parametrize("word,far,on", [(100, FAR, True), (200, FAR, True), (0, FAR, False), (None, FAR, False), (0, 0b1111, True)])
def test_a_card_that_promises_no_order_of_writes_keeps_the_tail_before(sim, monkeypatch, caplog, word, far, on):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        monkeypatch.setattr(po, "writes_ordering", lambda ordinal: word)
        sim.formhp_sim_far(far)
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind() is True and rig.be.tail and rig.be.tail_quick is on
        line = _said(caplog)[0].getMessage()
        assert (" ON" in line) is on and (on or "GPU_DIRECT_RDMA_WRITES_ORDERING" in line)
        assert tol_pair(rig.want(), rig.round(1)[0])[0]


def test_a_library_that_cannot_say_keeps_the_tail_before(sim, monkeypatch, caplog):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        monkeypatch.setattr(ops, "NPEER_LAUNCHERS_MAYBE", {"formhp_tailx_launch": "formhp_tailnx_launch", "formhp_xchg_far_seats": "formhp_no_such_launch"})
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind() is True and rig.be.tail and rig.be.tail_shared and not rig.be.tail_quick
        assert "cannot say which answers" in _said(caplog)[0].getMessage()


def test_the_race_lays_the_answers_where_they_are(sim):
    x, d = S._endpoints(4, 2)
    seen = []

    class Card:
        def __init__(self, device):
            pass

        def capture(self, fn):
            fn()
            return fn, None

        def close(self):
            pass

    class Event:
        record = synchronize = lambda self: None
        elapsed_time = lambda self, other: 1.0

    def way(quick):
        run = S._ways(sim, 4, 3, 0, 2, 64, how=how(FAR, quick))[1]

        def launch(x, d, total, out, *rest):
            at = [(int(x.host_win) + int(x.host_part_flag_off[s])) % (1 << 64) for s in range(4)]
            seen.append(([a - int(x.host_win) for a in at], [ctypes.c_uint32.from_address(a).value for a in at]))
            run(x, d, total, out, None, *rest)
        return launch
    got = ops.tail_quick_race(way, xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=1, turns=1, far=FAR, card=Card, events=Event)
    assert [r for r, _a, _b in got] == [8, 32, B.ROWS]
    assert len(seen) == 3 * 2 * 4 and all(off[:2] == [0, 16] and off[2:] != [32, 48] and len(set(flags)) == 1 for off, flags in seen)


# -- planted faults ---------------------------------------------------------------------------------------------------------------------------------------------------------
FAULTS = {
    "every block looks at the far flags": ("if (((far >> (i - FLAG)) & 1u) == 0u) v =", "v =", "looks"),
    "the far answer is taken without its flag": ("const uint32_t away = want & far;", "const uint32_t away = want & far;\n    want &= ~far;", "sum"),
    "the word leaves the seats out": ("fine ? FORMHP_TAIL_XADD | want * FORMHP_TAIL_WANT0 : 0u", "fine ? FORMHP_TAIL_XADD : 0u", "mixed"),
    "the two ways share the rows out differently": ("formhp_tail_body<NP, 1>(xep, dep, total, out, cpu_slots, topk, n_rows, layer, 1, seat_ctl", "formhp_tail_body<NP, 2>(xep, dep, total, out, cpu_slots, topk, n_rows, layer, 2, seat_ctl", "mixed"),
    "a wrong far header goes through": ("if (res == 0 && !formhp_header_fits(hdr, seq, n_rows)) {", "if (false) {", "header"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_planted_faults_show(tmp_path, sim, fault):
    a, b, case = FAULTS[fault]
    src = open(K.KERNELS, encoding="utf-8").read()
    assert src.count(a) == 1, (src.count(a), a)
    src = src.replace(a, b)
    if case == "mixed":
        src = src.replace("(sq_w[WAYS] & FORMHP_WAYS_TAIL_OLD) != 0ull) return FORMHP_QUICK_ENTERED;", "(blockIdx.x & 1u) == 1u) return FORMHP_QUICK_ENTERED;")
    bad = _typed(T._build(str(tmp_path), src=src))
    good = K.tail_of(sim, 4, how=how(FAR), blocks=6)(scratch()).t["total"]
    if case == "looks":
        assert sum(1 for n in looks(bad, scratch(), 3, K.tail_of(bad, 4, how=how(FAR), blocks=6), 6) if n) > 1
    elif case == "header":
        o = scratch()
        o.t["far2"][o.FAR_SLOT: o.FAR_SLOT + 16].view(torch.int32)[0] += 4
        K.tail_of(bad, 4, how=how(FAR))(o)
        assert K.word(o, "ABORT") == 0                                                                    # what test_a_far_partner_.. asks for does not come
    else:
        assert not tol_pair(good, K.tail_of(bad, 4, how=how(FAR), blocks=6)(scratch()).t["total"])[0]
