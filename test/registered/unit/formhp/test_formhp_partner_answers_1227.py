"""ds41-1227 (FORMHP-COPY-GATE, a lane's copies): a V100's answer gets in between the experts it brings ahead for the next layer; and what the 5090's probe asks with.

A V100 whose process did not register the experts brings them through a ring of 16 MiB. An answer needs the card's copy engine three times, one after the other (header, flag, fence), and stood behind up to all of the ring each
time: 20 to 23 ms for the first answer of a layer, 0.3 where nothing was loading (DeepSeek-V4.1, start 42). The lane sends its pieces over two streams in turn now, every turn behind the event of the one before.

  * the engine (its CPU build): a gated plan lands the bytes of the plain one, whatever the ring's and the piece's size, from several threads, too; without a piece, or without the ring, as before;
  * the partner: the lane is asked for turns by its own link's pace, the switches turn that off in the running server, the round's line says it;
  * the 5090's probe: rows the driver does not queue at once say nothing of the queue (start 47 went without a gate for it);
  * on a card (skipped without one): the bytes, what the experts take, and what an answer waits, in one go and in turns.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

import test_formhp_copy_gate_1225 as gate_kit
import test_formhp_pfcold_1028 as cold
from test_formhp_lane_ring_1227 import KEY, ROWS, _engine, _plan, _ring, partner  # noqa: F401 -- the engine's CPU build, a partner on it

from flliper.srt.layers.moe import formhp_copy_gate as G
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

CPU = torch.device("cpu")
UP, DOWN = 7_404_544, 3_702_272                               # an expert of DeepSeek-V4.1


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    for name in (G.ENV, G.ENV + "_ANSWERS", G.ENV + "_MS"):
        monkeypatch.delenv(name, raising=False)


# ---- the engine --------------------------------------------------------------------------------------------------------------------------------
def _send(L, h, ops, flags, key=16):
    t, out = ctypes.c_int64(0), (ctypes.c_int64 * len(se.INFO_KEYS))()
    assert L.formhp_swap_submit(h, ops.ctypes.data, len(ops), key, se.F_STREAM | flags, ctypes.byref(t)) == 1 and L.formhp_swap_wait(h, t.value, 0) == 1
    L.formhp_swap_job_info(h, t.value, out, len(out))
    L.formhp_swap_release(h, t.value)
    return dict(zip(se.INFO_KEYS, out))


@pytest.mark.parametrize("slots", [2, 3, 8])
def test_a_plan_in_turns_lands_the_same_bytes(slots):
    L, h, buf = _ring(4096, slots)
    widths = [1, 4095, 4096, 4097, 5 * 4096 + 17, 100, 9 * 4096]
    pieces = [n for w in widths for n in [4096] * (w // 4096) + [w % 4096] * (w % 4096 > 0)]
    for piece in (0, 4096, 6000, 3 * 4096, 1 << 20):
        seams, have = 0, 0
        for n in pieces:                                     # a seam in front of the piece that would make it more than a quarter too long
            if piece and have and have + n > piece + piece // 4:
                seams, have = seams + 1, 0
            have += n
        src, dst, ops, end = _plan(widths, slots + piece)
        assert L.formhp_swap_gate(h, piece) == 1
        n0 = se.gate_counts(CPU)
        info = _send(L, h, ops, se.F_STAGED | se.F_GATE)
        n1 = se.gate_counts(CPU)
        assert np.array_equal(dst[:end], src[:end]) and not dst[end:].any() and not buf[4096 * slots:].any()
        assert info["runs"] == len(pieces) and info["device_ns"] > 0 and (n1[0] - n0[0], n1[1] - n0[1]) == (int(piece > 0), seams)


def test_plans_of_several_threads_take_turns_on_one_ring():
    L, h, _buf = _ring(4096, 4)
    assert L.formhp_swap_gate(h, 8192) == 1
    bad = []

    def work(k):
        for i in range(30):
            src, dst, ops, end = _plan([(k * 977 + i * 131) % 20000 + 1 for _ in range(5)], 100 * k + i)
            _send(L, h, ops, se.F_STAGED | (se.F_GATE if i % 3 else 0), key=16 * (k + 1))
            if not np.array_equal(dst[:end], src[:end]):
                bad.append((k, i))

    ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert not bad and se.gate_counts(CPU)[0] == 6 * 20


def test_without_the_ring_or_the_flag_a_plan_goes_as_before():
    L, h, _buf = _ring(4096, 2)
    assert L.formhp_swap_gate(h, 100) == se.EARG and L.formhp_swap_gate(h, -1) == se.EARG and L.formhp_swap_gate(h, 4096) == 1
    for flags in (0, se.F_GATE, se.F_STAGED):
        src, dst, ops, end = _plan([50_000, 30_000], flags)
        _send(L, h, ops, flags)
        assert np.array_equal(dst[:end], src[:end]) and se.gate_counts(CPU) == (0, 0)


# ---- the partner card --------------------------------------------------------------------------------------------------------------------------
def test_the_lane_takes_turns_until_a_switch_says_no(partner, monkeypatch):  # noqa: F811
    asked, lane = [], se.submit_async
    monkeypatch.setattr(se, "submit_async", lambda *a, piece=0, **k: asked.append(piece) or lane(*a, piece=piece, **k))
    ref = cold._bytes(partner(pinned=True).stage_copy(0, ROWS))
    ex = partner()
    ex._stream.gate.pace.rate = 5.5e6
    want = int(5.5e6 * 0.7)
    for env, value, piece in ((None, None, want), (G.ENV + "_ANSWERS", "0", 0), (G.ENV + "_ANSWERS", "1", want), (G.ENV, "0", 0), (G.ENV, "event", want), (G.ENV + "_MS", "0.5", int(5.5e6 * 0.5))):
        if env is not None:
            monkeypatch.setenv(env, value)
        pend = ex.stage_copy(0, ROWS)
        ex.stage_finish(pend)
        assert isinstance(pend[8], PC._LaneCopy) and asked == [piece], (env, value)
        assert all(torch.equal(a, b) for a, b in zip(cold._bytes(pend)[1:], ref[1:]))
        asked.clear()


def test_the_round_s_line_says_it(partner, monkeypatch):  # noqa: F811
    ex = partner()
    ex._stream.gate.pace.rate = 1.0                                                            # (a slow link: pieces of the least size; the toy's experts are smaller than one)
    for off, tail in (("1", "lane=windows:2,ring_mib:16,gated:2,seams:0,piece_mib:2.0"), ("0", "lane=windows:2,ring_mib:16 ")):
        monkeypatch.setenv(G.ENV + "_ANSWERS", off)
        ex.clock.begin(False)
        for _ in range(2):
            ex.stage_finish(ex.stage_copy(0, ROWS))
        ex.end_round(1)
        assert tail in ex.clock.last_line, ex.clock.last_line


# ---- the 5090's probe --------------------------------------------------------------------------------------------------------------------------
def test_the_probe_asks_only_with_rows_the_driver_queues_at_once(monkeypatch):
    """Start 47: "through after 37.4 ms | event 33.3 | word 23.0", 30 experts. The thread stands in the copy of a row that is not registered: whatever way they go, the copy behind them comes last."""
    monkeypatch.setenv(G.ENV, "1")
    monkeypatch.setattr(G, "PROBE_BYTES", 32 << 20)                                            # (the toy's waves)
    asked = []

    def timed(d, how, experts, small, stream):
        asked.append((how, [s[1] for s in experts] + [small[1]]))
        return {"": (12.4, 12.2), "event": (0.6, 12.5), "word": (0.6, 12.9)}[how]

    card = gate_kit.Card()
    g = gate_kit._gate(card, timed=timed)
    gu, dn = gate_kit._experts(8)
    away = {gu[2].data_ptr(), dn[7].data_ptr()}
    card.locked = lambda src: src not in away
    st = gate_kit.Stream(card, gate_kit.COPY)
    w = gate_kit._slots(8)
    assert g.wave(*w, gu, dn, st) and g.picks == {"1": "event"}
    rows = [gu[j].data_ptr() for j in (0, 1, 3, 4, 5, 6)]
    assert [a[0] for a in asked] == ["", "event", "word"] and all(a[1][-1] == rows[-1] and a[1][:-1:2] == rows[:-1] for a in asked)
    card.drain(gate_kit.COPY)
    assert gate_kit._landed(*w, gu, dn)                                                        # the wave itself goes out whole
    card.locked = lambda src: False                                                            # nothing to ask with: the first way, and the question stays open
    g = gate_kit._gate(card, timed=timed)
    asked.clear()
    assert g.wave(*gate_kit._slots(8), gu, dn, st) and not asked and not g.picks and g.stuck is False


# ---- a card ------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the times of a card")
def test_the_answer_of_a_card_gets_in_between():
    """16 experts of DeepSeek-V4.1 on their way in through the ring; an answer goes out meanwhile: 16 bytes in, 2 048 rows (21 MB) out, 4 bytes in, on a stream of its own. In one go and in turns."""
    dev, n = torch.device("cuda:0"), 16
    se.prepare([dev], wait=True)
    assert se.staged_ring(dev, PC.LANE_MIB << 20), (se._FAILED, se._RINGS)
    src = torch.randint(1, 256, (n, UP + DOWN), dtype=torch.uint8)
    answer, out = torch.randn(2048, 5120, device=dev, dtype=torch.float16), torch.empty((2048, 5120), dtype=torch.float16).pin_memory()
    word, there = torch.arange(8, dtype=torch.int32).pin_memory(), torch.zeros(8, dtype=torch.int32, device=dev)
    experts, aside = torch.cuda.Stream(), torch.cuda.Stream()
    took = {}
    for piece in (0, 2 << 20, 4 << 20, 8 << 20) * 5:
        dst = torch.zeros_like(src, device=dev)
        ops = se.copy_ops(2 * n)
        for j in range(n):
            a, b = int(dst[j].data_ptr()), int(src[j].data_ptr())
            ops[2 * j], ops[2 * j + 1] = (a, b, UP, 1, 0, 0, se.COPY, 0), (a + UP, b + UP, DOWN, 1, 0, 0, se.COPY, 0)
        out.zero_()
        torch.cuda.synchronize()
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        got = se.submit_async(dev, src, ops, "test", stream=int(experts.cuda_stream), staged=True, piece=piece)
        time.sleep(0.003)                                                                      # (the answer comes while the experts are on their way)
        marks[0].record(aside)
        with torch.cuda.stream(aside):
            there[:4].copy_(word[:4], non_blocking=True)
            out.copy_(answer, non_blocking=True)
            there[4:5].copy_(word[4:5], non_blocking=True)
        marks[1].record(aside)
        assert got is not None and se.async_after(got, int(experts.cuda_stream))
        torch.cuda.synchronize()
        ms = se.async_info(got)["device_ns"] / 1e6
        se.async_release(got)
        assert torch.equal(dst.cpu(), src) and torch.equal(out, answer.cpu()) and there[:5].tolist() == word[:5].tolist(), piece
        took.setdefault(piece, []).append((marks[0].elapsed_time(marks[1]), ms))
    for piece, v in took.items():
        a, b = (sorted(x)[len(v) // 2] for x in zip(*v))
        print(f"ZEIT {'in einem Zug' if not piece else f'Stücke von {piece >> 20} MiB'}: Antwort {a:.2f} ms, {n} Experten {b:.1f} ms")
