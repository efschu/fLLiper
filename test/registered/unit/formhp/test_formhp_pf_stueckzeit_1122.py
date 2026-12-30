# SPDX-License-Identifier: Apache-2.0
"""formhp-pfstueckzeit-1122 FORMHP-PEER-PFTIME: where the time of a V100's prefill piece goes, summed on the device.

Measured (P2B119, d697f12ddc, 22.11., 14 208-token chunks, 336 pieces a pass): with 0 rows in every request and no expert pass the host thread still waits
~1.75 ms (x16 V100) / ~2.08 ms (x4 V100) a chunk for the card's answer; the same card turns a decode layer round in 0.15-0.27 ms. Nothing in the logs says whether
the card waits for the request, works, or waits for its credit: the piece endpoint carries no trace slots.

The piece kernels (formhp_xchg_peer_wait_pf_kernel / formhp_xchg_peer_put_pf_kernel) now add the ns of every phase into words of ``pf_state`` (VRAM, thread 0, no
PCIe access): REQ0 / REQ (spin for the request of chunk 0 / a later chunk), GAP (a put's end -> the next wait's entry), RECV, MID (the expert pass), CREDIT (spin
for the host to consume the slot's previous partial), SEND, FLAG, the counts of pieces that really waited and the two maxima. Python zeroes the words before a
window and writes one line per multi-chunk window.

Pinned here, CPU only:
  * the kernels (host simulation of the very source): the sums are there, a slow receiver shows up as CREDIT (and nowhere else), a request that comes late as
    REQ of the chunks k > 0, a late layer as REQ0; the sums never exceed the wall time; the split SPIN / COPY wait books the same words;
  * the words: inside pf_state, behind the credit memory, the Python restatement agrees;
  * the peer (piece harness of test_formhp_peer_pfgraph_1110): the words are zeroed before every window, a multi-chunk window writes the line with the sums of
    THAT window, a one-chunk window writes none, a library without the words writes none and breaks nothing.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

import os
import sys
import threading
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_peer_pfgraph_1110 as G
import test_formhp_v100_pfkern_1109 as KT
from flliper.srt.layers.moe import formhp_peer_pfpieces as pfp
from flliper.srt.layers.moe import formhp_prefill_compact as pc
from flliper.srt.layers.moe import formhp_v100_peer as v100

K = KT.K
S = 2048   # the sub-chunk of the piece harness (G.geometry)
T_NAMES = ("FORMHP_PF_T_MARK", "FORMHP_PF_T_REQ0", "FORMHP_PF_T_REQ", "FORMHP_PF_T_GAP", "FORMHP_PF_T_RECV", "FORMHP_PF_T_MID", "FORMHP_PF_T_CREDIT",
           "FORMHP_PF_T_SEND", "FORMHP_PF_T_FLAG", "FORMHP_PF_N_REQ_LATE", "FORMHP_PF_N_CREDIT_LATE", "FORMHP_PF_T_REQ_MAX", "FORMHP_PF_T_CREDIT_MAX")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return KT._build(tmp_path_factory.mktemp("pfzeit"), "libformhp_xchg_sim.so")


def _t(rig):
    return {n[len("FORMHP_PF_"):]: rig.pf_word(K[n]) for n in T_NAMES}


# ----------------------------------------------------------------------------------------------------------------------------------
# the words
# ----------------------------------------------------------------------------------------------------------------------------------
def test_the_time_words_lie_behind_the_credit_memory_and_inside_the_state():
    t0, n = K["FORMHP_PF_T0"], K["FORMHP_PF_T_WORDS"]
    assert sorted(K[x] for x in T_NAMES) == list(range(t0, t0 + n))                      # one contiguous block: ONE fill zeroes it
    assert K["FORMHP_PF_PREV_USE0"] + K["FORMHP_PF_DEPTH_MAX"] <= t0 and t0 + n <= K["FORMHP_PF_STATE_WORDS"]
    assert v100.PF_STATE_WORDS == K["FORMHP_PF_STATE_WORDS"]                              # the V100 hull restates the size (its drift check raises at the boot)
    assert K["FORMHP_PF_LATE_NS"] == 20000


# ----------------------------------------------------------------------------------------------------------------------------------
# the kernels (host simulation)
# ----------------------------------------------------------------------------------------------------------------------------------
def test_a_slow_receiver_is_booked_as_credit_and_the_sums_stay_inside_the_wall_time(sim):
    """D = 2, five chunks, the host reads every partial 30 ms late: the put of chunk k >= 2 waits for the credit of chunk k - 2. That wait is CREDIT -- not SEND,
    not MID -- and the pieces that waited are counted."""
    rig = KT.Rig(sim, D=2, L=2, deadline_ms=3000)
    t0 = time.perf_counter()
    rig.run_round(0, [(8, 8)] * 5, recv_delay=0.03)
    wall_ns = (time.perf_counter() - t0) * 1e9
    assert rig.verdict() is None
    t = _t(rig)
    assert rig.pf_word(K["FORMHP_PF_PIECES"]) == 10 and t["T_MARK"] > 0
    assert t["N_CREDIT_LATE"] >= 4 and t["T_CREDIT"] >= 4 * 0.02e9 and t["T_CREDIT_MAX"] >= 0.02e9      # of 10 pieces at least 2 a layer waited ~30 ms each
    assert t["T_CREDIT_MAX"] <= t["T_CREDIT"]
    assert t["T_SEND"] < 0.02e9 * 10 and t["T_FLAG"] < 0.02e9 * 10                       # the wait is not smeared into the send
    phases = ("T_REQ0", "T_REQ", "T_GAP", "T_RECV", "T_MID", "T_CREDIT", "T_SEND", "T_FLAG")
    assert all(t[p] >= 0 for p in phases) and t["T_RECV"] > 0 and t["T_SEND"] > 0
    assert sum(t[p] for p in phases) <= wall_ns                                          # disjoint spans of ONE timeline: never more than the wall


def test_a_late_request_is_req_of_the_later_chunks_and_a_late_layer_is_req0(sim):
    """The pass thread waits in the wait kernel; the host writes chunk 0 of the layer 40 ms late and chunk 1 another 60 ms late."""
    rig = KT.Rig(sim, D=2, L=1, deadline_ms=3000)
    rig.state[KT.ROUND_W] = 0
    rig.state[KT.ABORT_W] = 0
    rig.pf[K["FORMHP_PF_NCHUNKS"]] = 2
    rig.out32.fill_(1.0)

    def host():
        time.sleep(0.04)
        rig.write_request(0, 0, 0, 2, 8, 8)
        time.sleep(0.06)
        rig.write_request(0, 0, 1, 2, 8, 8)

    th = threading.Thread(target=host)
    th.start()
    for _k in range(2):
        rig.wait(0)
        rig.put(0)
    th.join()
    assert rig.verdict() is None
    t = _t(rig)
    assert 0.03e9 <= t["T_REQ0"] <= 0.5e9                                                # chunk 0: the layer came late
    assert 0.04e9 <= t["T_REQ"] <= 0.5e9 and t["N_REQ_LATE"] == 1 and t["T_REQ_MAX"] == t["T_REQ"]   # chunk 1: the host was late INSIDE the layer
    assert t["T_CREDIT"] == 0 and t["N_CREDIT_LATE"] == 0                                # fresh slots: no credit spin at all
    assert t["T_GAP"] > 0 and t["T_MID"] > 0                                             # put -> wait and wait -> put: the pass thread's own way


def test_the_split_wait_books_the_same_words(sim):
    """SPIN + COPY (two kernels around the stream memop): the request spin is booked by SPIN, the copy by COPY, RECV spans the memop between them."""
    rig = KT.Rig(sim, D=2, L=1)
    rig.state[KT.ROUND_W] = 0
    rig.state[KT.ABORT_W] = 0
    rig.pf[K["FORMHP_PF_NCHUNKS"]] = 1
    rig.out32.fill_(1.0)
    rig.write_request(0, 0, 0, 1, 8, 8)
    rig.wait(0, phase=K["FORMHP_PF_PHASE_SPIN"])
    mark = rig.pf_word(K["FORMHP_PF_T_MARK"])
    assert mark > 0 and rig.pf_word(K["FORMHP_PF_T_RECV"]) == 0
    time.sleep(0.02)                                                                     # "the memop"
    rig.wait(0, phase=K["FORMHP_PF_PHASE_COPY"])
    t = _t(rig)
    assert t["T_RECV"] >= 0.015e9 and t["T_MARK"] > mark and t["T_GAP"] == 0            # the first piece of a window has no gap before it
    rig.put(0)
    assert rig.verdict() is None and _t(rig)["T_SEND"] > 0


# ----------------------------------------------------------------------------------------------------------------------------------
# the line
# ----------------------------------------------------------------------------------------------------------------------------------
def _pf_words(**ns):
    pf = [0] * K["FORMHP_PF_STATE_WORDS"]
    for name, v in ns.items():
        pf[K["FORMHP_PF_" + name]] = int(v)
    return pf


def test_the_line_names_every_phase_and_who_made_the_card_wait():
    pf = _pf_words(T_REQ0=1_433_000_000, T_REQ=576_000_000, T_GAP=3_360_000, T_RECV=6_720_000, T_MID=33_600_000, T_CREDIT=12_000_000, T_SEND=16_800_000,
                   T_FLAG=3_360_000, N_REQ_LATE=250, N_CREDIT_LATE=3, T_REQ_MAX=4_210_000, T_CREDIT_MAX=5_000_000)
    t = pfp.piece_time(K, pf)
    line = pfp.piece_time_line(t, rank=4, seat=3, round_no=3192, bucket=2048, n_chunks=7, layers=48, pieces=336, win_ms=2851.04)
    assert line.startswith("FORMHP-PEER-PFTIME rank=4 seat=3 round=3192 bucket=2048 chunks=7 pieces=336 empty=0 win_ms=2851.0 ")
    for part in ("req0_ms=1433.0", "req_ms=576.0", "req_late=250/288", "req_max_ms=4.21", "gap_ms=3.4", "recv_ms=6.7", "mid_ms=33.6", "credit_ms=12.0",
                 "credit_late=3/336", "credit_max_ms=5.00", "send_ms=16.8", "flag_ms=3.4", "own_ms=63.8", "waits_for_host_ms=588.0",
                 "us_per_piece=req:2000,gap:10,recv:20,mid:100,credit:36,send:50,flag:10"):
        assert f" {part} " in line, part
    assert "the HOST is late" in line                                                    # the legend says how to read it
    assert pfp.piece_time({k: v for k, v in K.items() if not k.startswith("FORMHP_PF_T")}, pf) is None      # a library without the words: no line


# ----------------------------------------------------------------------------------------------------------------------------------
# the peer: zeroed before a window, one line per multi-chunk window
# ----------------------------------------------------------------------------------------------------------------------------------
def _window(pieces, pf, ex, rt, n_chunks, round_no):
    pf.wire = G.Wire(G.rand_chunks([S] * n_chunks))
    pf.log.clear()
    pf.partials.clear()
    rt._cursor.round = round_no
    rt._cursor.next_layer = 0
    ex.header = (G.pg.seq_of(round_no, 0, G.LAYERS), 0, n_chunks, S)
    pieces.gr.state.d_state[G.ST_ABORT] = G.pg.soft_word(G.pg.SOFT_CHUNKS, 99)
    return pieces.serve_window(rt)


def test_the_peer_zeroes_the_words_before_a_window_and_writes_one_line_per_multi_chunk_window(monkeypatch):
    pieces, pf, _experts, ex, rt, _gr, logs, *_ = G.make(monkeypatch)
    KK = pf.K
    wait0, put0 = pf.wait_pf, pf.put_pf

    def wait_pf(ep, L, h, ids, w, n_dev, B, phase, st):       # the device's bookkeeping, as the kernel does it: 2 ms for a later chunk's request
        k = int(pieces.pf_state[KK["FORMHP_PF_K"]])
        wait0(ep, L, h, ids, w, n_dev, B, phase, st)
        pieces.pf_state[KK["FORMHP_PF_T_REQ" if k else "FORMHP_PF_T_REQ0"]] += 2_000_000
        if k:
            pieces.pf_state[KK["FORMHP_PF_N_REQ_LATE"]] += 1

    def put_pf(ep, L, out, n_dev, st):                         # ... and 1 ms of send a piece
        put0(ep, L, out, n_dev, st)
        pieces.pf_state[KK["FORMHP_PF_T_SEND"]] += 1_000_000

    monkeypatch.setattr(pf, "wait_pf", wait_pf)
    monkeypatch.setattr(pf, "put_pf", put_pf)
    t0 = KK["FORMHP_PF_T0"]
    pieces.pf_state[t0: t0 + KK["FORMHP_PF_T_WORDS"]] = 777          # what an earlier window left
    n_logs = len(logs)
    assert _window(pieces, pf, ex, rt, 3, 3) == 3 * S
    lines = [ln for ln in logs[n_logs:] if ln.startswith(pfp.PFTIME_MARK)]
    assert len(lines) == 1
    L = G.LAYERS
    for part in (f"round=3 bucket={S} chunks=3 pieces={3 * L} ", f"req0_ms={2.0 * L:.1f} ", f"req_ms={4.0 * L:.1f} ", f"req_late={2 * L}/{2 * L} ",
                 f"send_ms={3.0 * L:.1f} ", "gap_ms=0.0 ", "credit_ms=0.0 ", f"waits_for_host_ms={4.0 * L:.1f} ", "us_per_piece=req:2000,gap:0,recv:0,mid:0,credit:0,send:1000,flag:0 "):
        assert part in lines[0], (part, lines[0])
    assert pieces.last_piece_time["send"] == pytest.approx(3.0 * L)
    # the next window starts from zero again (the 777 and the first window's sums are gone), a ONE-chunk window writes no line
    n_logs = len(logs)
    assert _window(pieces, pf, ex, rt, 1, 4) == S
    assert not [ln for ln in logs[n_logs:] if ln.startswith(pfp.PFTIME_MARK)]
    assert pieces.last_piece_time["req0"] == pytest.approx(2.0 * L) and pieces.last_piece_time["req"] == 0.0 and pieces.last_piece_time["send"] == pytest.approx(1.0 * L)


def test_a_library_without_the_time_words_serves_the_window_and_writes_no_line(monkeypatch):
    pieces, pf, _experts, ex, rt, _gr, logs, *_ = G.make(monkeypatch)
    for name in [k for k in pieces.K if k.startswith("FORMHP_PF_T") or k.startswith("FORMHP_PF_N_")]:
        if name != "FORMHP_PF_NCHUNKS":
            del pieces.K[name]
    n_logs = len(logs)
    assert _window(pieces, pf, ex, rt, 3, 3) == 3 * S
    assert not [ln for ln in logs[n_logs:] if pfp.PFTIME_MARK in ln] and pieces.last_piece_time is None
