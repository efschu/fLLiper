"""cxx-dauerschleife-1105 S2b GPU single test (5090 only, no peers, no server): the PLE part of a RUN round on the card -- the round
number written on the device and the ``formhp_rl_native_note`` ROUND message (REAL driver path: cuLaunchHostFunc on a side stream behind
an event of the round stream, the PLE-CPU pattern).

Variants, each a RUN of K rounds over the same calibrated card load (the period from the seq words, seen by a GIL-free spin -- never
wall / K: the first run of this test, ad878309c, measured 0.55 ms "per round" that way, start and drain included):
  base       load + ring copies                                    (the reference period)
  seq        + the round number as ONE device stream write (WRITE64, round + base) + the mailbox flag D2H
  note       + the note op (event record + side-stream wait + cuLaunchHostFunc)       <- formhp_ple_run today
  old        STAGE64 + H2D of the round number instead of the write, + flag + note     (ad878309c, for the comparison)
Pinned: every ROUND message carries exactly round + base, a reader that wakes on it ALWAYS finds the flag already at that round (never
earlier than the mailbox copy); the note variant's idle over base < 0.15 ms and < 0.5 ms absolute (ROUNDGAP target): the note is not on
the round's critical path. The line ``FORMHP-CXXRUN-PLE-NOTE-GPU variant=..`` prints period / idle of every variant.

Self-checked load: cuBLAS warmed before the calibration, card_ms must reach 0.5 x the target.

Run (5090 by NVML name):
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}') \
  TRITON_INTERPRET=0 PYTHONPATH=python /srv/flliper/shvllm/.venv/bin/python -m pytest -q -s \
  test/registered/unit/formhp/test_formhp_cxxrun_ple_note_gpu_1105.py
VRAM peak ~0.9 GiB (context + cuBLAS ~0.7, W 32 MiB, activations); book mib 1536.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="GPU single test: needs CUDA")

from flliper.srt.speculative import formhp_ple_run as pr  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_record as rrec  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

H = 4096
ROWS, BLOCK = 2, 8
K = 40


@pytest.fixture(scope="module")
def dev():
    name = torch.cuda.get_device_name(0)
    if "5090" not in name and os.environ.get("FORMHP_CXXRUN_GPU_ANY") != "1":
        pytest.skip(f"card 0 is {name!r}, not the RTX 5090 (resolve it by name into CUDA_VISIBLE_DEVICES)")
    print(f"FORMHP-CXXRUN-PLE-NOTE-GPU card={name}")
    return torch.device("cuda", 0)


def _load_graph(dev, target_ms=10.0):
    g = torch.Generator(device=dev).manual_seed(0)
    w = (torch.randn(H, H, device=dev, generator=g) / 64).to(torch.bfloat16)
    x = torch.randn(ROWS * BLOCK * 8, H, device=dev, generator=g).to(torch.bfloat16)
    y = torch.empty_like(x)
    for _ in range(3):  # cuBLAS first: never in the calibration
        torch.matmul(x, w)
    torch.cuda.synchronize(dev)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        torch.matmul(x, w)
    b.record()
    torch.cuda.synchronize(dev)
    reps = max(1, int(round(target_ms / max(a.elapsed_time(b) / 20, 1e-3))))

    def load():
        z = x
        for _ in range(reps):
            z = torch.matmul(z, w)
        y.copy_(z)

    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        load()
    torch.cuda.current_stream(dev).wait_stream(s)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        load()
    torch.cuda.synchronize(dev)
    a.record()
    for _ in range(10):
        graph.replay()
    b.record()
    torch.cuda.synchronize(dev)
    card_ms = a.elapsed_time(b) / 10
    assert card_ms >= 0.5 * target_ms, f"calibration failed: card_ms={card_ms:.2f} (reps={reps})"
    return graph, card_ms, reps, (w, x, y)


def _watch(ring, first, n):
    times = {}

    def run():
        for r in range(first, first + n):
            ok, t = rl.wait_u64(ring.seq_host(r), r + 1, spin_us=2000.0, nap_us=5.0, timeout_s=30.0)
            times[r] = t if ok else None

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, times


def test_ple_round_number_and_note_are_off_the_round_path_on_the_card(dev, monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    graph, card_ms, reps, hold = _load_graph(dev)
    print(f"FORMHP-CXXRUN-PLE-NOTE-GPU card_ms={card_ms:.2f} reps={reps}")
    stream = torch.cuda.Stream(dev)
    ring = ct.ResultRing(block=BLOCK, ring=8, backend="cuda")
    drv = rl.CudaDriver(dev, stream)
    eng = rl.Engine(drv, ring=8, spin_timeout_ns=int(10e9))
    seq_dev = torch.zeros(1, dtype=torch.int64, device=dev)
    flag = torch.zeros(1, dtype=torch.int64, pin_memory=True)
    words = rrec._PinnedRing(1, 8)
    out = torch.zeros(ROWS * BLOCK, dtype=torch.int64, device=dev)
    commit = torch.zeros(ROWS, dtype=torch.int32, device=dev)
    bonus = torch.zeros(ROWS, dtype=torch.int32, device=dev)
    nsl = torch.zeros(ROWS, dtype=torch.int64, device=dev)
    launch, record, wait = pr._cuda_driver()
    assert launch and record and wait, "libcuda entry points"
    side = torch.cuda.Stream(dev)
    ev = torch.cuda.Event()
    ev.record(side)
    BASE = 7000
    load_op = rl.Op(rl.OP_GRAPH, a=rrec.graph_exec(graph), name="load")
    ring_ops = ring.ops(out, commit, bonus, nsl, ROWS)
    flag_op = rl.Op(rl.OP_D2H, a=int(flag.data_ptr()), b=int(seq_dev.data_ptr()), n=8, name="ple.flag")
    res = {}
    try:
        for vi, variant in enumerate(("base", "seq", "note", "old")):
            F = 1000 * (vi + 1)
            rfd, wfd = os.pipe()
            note = rl.NoteC()
            note.fds[0], note.nfds = wfd, 1
            msg = pr.round_message(ROWS, 10)
            note.len = len(msg)
            for i, c in enumerate(msg):
                note.msg[i] = c
            note.seq_off, note.seq_add = pr.SEQ_OFF, BASE
            note.launch_host, note.event_record, note.stream_wait = launch, record, wait
            note.side_stream, note.event = int(side.cuda_stream), int(ev.cuda_event)
            if variant == "base":
                body = [load_op, *ring_ops]
            elif variant == "seq":
                body = [pr.seq_op(seq_dev, BASE), load_op, flag_op, *ring_ops]
            elif variant == "note":
                body = [pr.seq_op(seq_dev, BASE), load_op, flag_op, rl.note_op(note), *ring_ops]
            else:
                body = [rl.Op(rl.OP_STAGE64, a=words.addr(0), b=BASE, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=8, name="s"),
                        rl.Op(rl.OP_H2D, a=int(seq_dev.data_ptr()), b=words.addr(0), n=8, flags=rl.F_RING_B, ring_stride=8, user=8, name="h"),
                        load_op, flag_op, rl.note_op(note), *ring_ops]
            seen = []
            noted = variant in ("note", "old")

            def reader():
                for _ in range(K):
                    raw = b""
                    while len(raw) < pr.REQ.size:
                        raw += os.read(rfd, pr.REQ.size - len(raw))
                    seen.append((pr.REQ.unpack(raw)[1], int(ctypes.c_int64.from_address(flag.data_ptr()).value)))

            rth = threading.Thread(target=reader, daemon=True) if noted else None
            if rth is not None:
                rth.start()
            run = rr.RunDriver(eng, ring, rows=ROWS, block=BLOCK, on_round=lambda o: None)
            run.install(3 + vi, body, keep=[note, words, seq_dev, flag, graph, out, commit, bonus, nsl, hold])
            wth, times = _watch(ring, F, K)
            assert run.start(3 + vi, F, grant=K)
            end = run.finish(timeout_s=60.0)
            wth.join(30.0)
            if rth is not None:
                rth.join(30.0)
            os.close(rfd)
            os.close(wfd)
            assert end.error is None and end.rounds == K, (variant, end)
            ts = [times[r] for r in range(F + 3, F + K) if times.get(r)]
            d = sorted((ts[i + 1] - ts[i]) / 1e6 for i in range(len(ts) - 1))
            period = d[len(d) // 2]
            res[variant] = (period, period - card_ms)
            if noted:
                seqs = [q for q, _f in seen]
                early = [(q, f) for q, f in seen if f < q]
                assert int(note.refused) == 0 and int(note.posts) == K, (variant, int(note.posts), int(note.refused))
                assert seqs == [F + k + BASE for k in range(K)], (variant, seqs[:5])
                assert not early, (variant, early[:5])
            elif variant == "seq":
                assert int(ctypes.c_int64.from_address(flag.data_ptr()).value) == F + K - 1 + BASE  # the device write carried round + base
            print(f"FORMHP-CXXRUN-PLE-NOTE-GPU variant={variant} period_ms={period:.3f} idle_ms={period - card_ms:+.3f} p90_ms={d[int(0.9 * (len(d) - 1))]:.3f}")
        free, total = torch.cuda.mem_get_info(dev)
        print(f"FORMHP-CXXRUN-PLE-NOTE-GPU mem: torch_reserved={torch.cuda.max_memory_reserved(dev) / 2**20:.0f} MiB "
              f"card_used={(total - free) / 2**20:.0f} MiB")
        base = res["base"][0]
        assert res["note"][0] - base < 0.15, res   # the note is not on the round's critical path
        assert res["note"][1] < 0.5, res           # ROUNDGAP target over the card time
        assert res["seq"][0] - base < 0.1, res     # the device write of the round number costs (almost) nothing
    finally:
        eng.close()
        ring.close()
