"""cxx-dauerschleife-1105: the RUN mode of the C++ round engine ON THE CARD (short GPU single test, no server, one card, no partners).

What it proves that the CPU tests cannot: the engine thread drives a real card through libcuda (cuGraphLaunch of a captured torch graph,
cuMemcpyDtoHAsync into mapped pinned memory, cuStreamWriteValue64 seq words, host spins on mapped words, the steady gate reading the
ring), K rounds back to back without Python; the rounds are byte-identical to the reference; the card's idle time between rounds does
not depend on the host's time with the RUN and does on today's coupled path; a boundary event from another thread ends a run cleanly.

The round is a device-resident stand-in (a matmul load sized to ~10 ms + the integer round function of the CPU tests): the real DFlash
verify + tail recording (S2b) is NOT in it -- this pins the engine / ring / gate / RunDriver mechanics on the card first.

Run ONLY inside a booked gpuq window, on the RTX 5090 resolved by NAME (never by index), plain pytest, never -n:

    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}') \
    PYTHONPATH=python /srv/flliper/shvllm/.venv/bin/python -m pytest -q -s test/registered/unit/formhp/test_formhp_cxxrun_gpu_1105.py

Memory (printed per test as ``FORMHP-CXXRUN-GPU mem``): CUDA context + torch/cuBLAS libraries ~600-750 MiB, tensors ~70 MiB (W
4096x4096 bf16 32 MiB x2, activations, ring), graph pool < 50 MiB -> peak ~0.9 GiB per nvidia-smi; book ``mib: 1536``.
Skipped without CUDA, under TRITON_INTERPRET, and on any card whose name lacks ``5090`` (``FORMHP_CXXRUN_GPU_ANY=1`` overrides).
"""

from __future__ import annotations

import os
import threading
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="GPU single test: needs CUDA")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_record as rrec  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

V, ROWS, BLOCK, H = 997, 2, 8, 4096
MOD = 1 << 31


@pytest.fixture(scope="module")
def dev():
    name = torch.cuda.get_device_name(0)
    if "5090" not in name and os.environ.get("FORMHP_CXXRUN_GPU_ANY") != "1":
        pytest.skip(f"card 0 is {name!r}, not the RTX 5090 (resolve it by name into CUDA_VISIBLE_DEVICES)")
    print(f"FORMHP-CXXRUN-GPU card={name}")
    return torch.device("cuda", 0)


def ref_rounds(n, last=(5, 9), length=(100, 200)):
    last, length, out = list(last), list(length), []
    for _ in range(n):
        toks, commit, bonus = [], [], []
        for r in range(ROWS):
            h = (last[r] * 1103515245 + length[r] * 12345 + r * 7 + 11) % MOD
            c = 1 + h % BLOCK
            t = [(h // 3 + 31 * j) % V for j in range(BLOCK)]
            toks.extend(t)
            commit.append(c)
            bonus.append(t[c - 1])
            last[r], length[r] = t[c - 1], length[r] + c
        out.append((toks, commit, bonus, list(length)))
    return out


class GpuCard:
    def __init__(self, dev, target_ms=10.0):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.dev = dev
        self.stream = torch.cuda.Stream(dev)
        self.last = torch.tensor([5, 9], dtype=torch.int64, device=dev)
        self.length = torch.tensor([100, 200], dtype=torch.int64, device=dev)
        self.out = torch.zeros(ROWS * BLOCK, dtype=torch.int64, device=dev)
        self.commit = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        self.bonus = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        self.nsl = torch.zeros(ROWS, dtype=torch.int64, device=dev)
        self.rowid = torch.arange(ROWS, dtype=torch.int64, device=dev)
        self.j = torch.arange(BLOCK, dtype=torch.int64, device=dev)
        g = torch.Generator(device=dev).manual_seed(0)
        self.w = (torch.randn(H, H, device=dev, generator=g) / 64).to(torch.bfloat16)
        self.x = torch.randn(ROWS * BLOCK * 8, H, device=dev, generator=g).to(torch.bfloat16)
        self.y = torch.empty_like(self.x)
        self.reps = self._calibrate(target_ms)
        self.graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        snap = (self.last.clone(), self.length.clone())
        with torch.cuda.stream(s):
            self._round()  # warm-up (lazy kernels / cuBLAS handle) -- state put back below
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        self.last.copy_(snap[0])
        self.length.copy_(snap[1])
        with torch.cuda.graph(self.graph):
            self._round()
        torch.cuda.synchronize(dev)
        self.card_ms = self._card_ms()
        assert self.card_ms >= 0.5 * target_ms, f"calibration failed: card_ms={self.card_ms:.2f} vs target {target_ms} ms (reps={self.reps})"
        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="cuda")
        self.drv = rl.CudaDriver(dev, self.stream)
        self.eng = rl.Engine(self.drv, ring=8, spin_timeout_ns=int(10e9))
        self.ex = rrec.graph_exec(self.graph)
        self.body = [rl.Op(rl.OP_GRAPH, a=self.ex, name="round")] + self.ring.ops(self.out, self.commit, self.bonus, self.nsl, ROWS)
        cmd = rl.Program(keep=[self])
        for op in self.body:
            cmd.add(op)
        self.eng.set_program(1, cmd)

    def _round(self):
        y = self.x
        for _ in range(self.reps if hasattr(self, "reps") else 1):
            y = torch.matmul(y, self.w)
        self.y.copy_(y)
        h = (self.last * 1103515245 + self.length * 12345 + self.rowid * 7 + 11) % MOD
        c = 1 + h % BLOCK
        t = (h // 3).unsqueeze(1) + 31 * self.j.unsqueeze(0)
        t = t % V
        b = t.gather(1, (c - 1).unsqueeze(1)).squeeze(1)
        self.out.copy_(t.reshape(-1))
        self.commit.copy_(c.to(torch.int32))
        self.bonus.copy_(b.to(torch.int32))
        self.last.copy_(b)
        self.length.add_(c)
        self.nsl.copy_(self.length)

    def _calibrate(self, target_ms):
        # warm-up first: the first matmul carries the cuBLAS handle/workspace setup and would make one rep look
        # like the whole target (reps=1 -> card_ms 0.05 ms, an empty round -> the idle comparison says nothing)
        for _ in range(3):
            torch.matmul(self.x, self.w)
        torch.cuda.synchronize(self.dev)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):
            torch.matmul(self.x, self.w)
        b.record()
        torch.cuda.synchronize(self.dev)
        one = a.elapsed_time(b) / 20
        return max(1, int(round(target_ms / max(one, 1e-3))))

    def _card_ms(self):
        """The card's own time per round: the graph replayed back to back (state put back afterwards)."""
        snap = (self.last.clone(), self.length.clone())
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(self.dev)
        a.record()
        for _ in range(10):
            self.graph.replay()
        b.record()
        torch.cuda.synchronize(self.dev)
        self.last.copy_(snap[0])
        self.length.copy_(snap[1])
        torch.cuda.synchronize(self.dev)
        return a.elapsed_time(b) / 10

    def watch(self, first, n):
        """Arrival time of each round's seq word, seen by a GIL-free spin (independent of the consumer)."""
        times = {}

        def run():
            for r in range(first, first + n):
                ok, t = rl.wait_u64(self.ring.seq_host(r), r + 1, spin_us=2000.0, nap_us=5.0, timeout_s=20.0)
                times[r] = t if ok else None

        th = threading.Thread(target=run, daemon=True)
        th.start()
        return th, times

    def mem_line(self, tag):
        free, total = torch.cuda.mem_get_info(self.dev)
        print(f"FORMHP-CXXRUN-GPU mem {tag}: torch_reserved={torch.cuda.max_memory_reserved(self.dev) / 2**20:.0f} MiB "
              f"card_used={(total - free) / 2**20:.0f} MiB (incl. context + libraries + other processes on the card)")

    def close(self):
        self.eng.close()
        self.ring.close()


def _period_ms(times, first, n):
    ts = [times[r] for r in range(first + 2, first + n) if times.get(r)]
    d = sorted((ts[i + 1] - ts[i]) / 1e6 for i in range(len(ts) - 1))
    return d[len(d) // 2]


def _check(got, base=2):
    """Round ``base`` is the card's first round (state = the initial lengths): round r = reference index r - base."""
    ref = ref_rounds(max(r for r, _ in got) - base + 1)
    for r, vals in got:
        assert vals == ref[r - base], f"round {r} differs from the reference"


def _consume_rows(o):
    return (o.round, (o.tokens.tolist(), o.commit.tolist(), o.bonus.tolist(), o.nsl.tolist()))


def test_run_on_the_card_is_byte_identical_and_the_card_idle_does_not_depend_on_host_time(dev):
    card = GpuCard(dev)
    try:
        print(f"FORMHP-CXXRUN-GPU card_ms={card.card_ms:.2f} reps={card.reps}")
        n = 40
        res = {}
        nxt = 2
        got_total = []
        for host_ms in (0.0, 0.6 * card.card_ms):
            got = []

            def consume(o, _h=host_ms):
                got.append(_consume_rows(o))
                if _h:
                    time.sleep(_h / 1e3)

            drv = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=consume)
            drv.install(0, card.body)
            th, times = card.watch(nxt, n)
            assert drv.start(0, nxt, grant=n)
            end = drv.finish()
            th.join(30)
            assert end.error is None and end.why == "grant" and end.rounds == n, end
            res[("run", host_ms)] = _period_ms(times, nxt, n)
            got_all = got_total
            got_all.extend(got)
            nxt = end.next_round
            # today's coupled path on the same state: launch host L + COMMAND + wait + consume (host S), L + S > card
            L_ms = S_ms = 0.6 * card.card_ms if host_ms else 0.0
            th, times = card.watch(nxt, n)
            for r in range(nxt, nxt + n):
                if L_ms:
                    time.sleep(L_ms / 1e3)
                rr_ = card.eng.run_command(1, r)
                assert rr_.status == rl.DONE, card.eng.describe_error(rr_)
                ok, _ = rl.wait_u64(card.ring.seq_host(r), r + 1, timeout_s=10.0)
                assert ok
                got_all.append((r, (card.ring.tokens(r, ROWS).tolist(), card.ring.commit(r, ROWS).tolist(),
                                    card.ring.bonus(r, ROWS).tolist(), card.ring.nsl(r, ROWS).tolist())))
                if S_ms:
                    time.sleep(S_ms / 1e3)
            th.join(30)
            res[("today", host_ms)] = _period_ms(times, nxt, n)
            nxt += n
            _check(got_all)
        card.mem_line("after")
        c = card.card_ms
        idle = {k: v - c for k, v in res.items()}
        print("FORMHP-CXXRUN-GPU period_ms=" + " ".join(f"{k[0]}@host{k[1]:.1f}={v:.2f}" for k, v in res.items())
              + f" card_ms={c:.2f} idle_ms=" + " ".join(f"{k[0]}@host{k[1]:.1f}={v:.2f}" for k, v in idle.items()))
        h = 0.6 * c
        assert idle[("run", 0.0)] < 0.5 and idle[("run", h)] < 0.5, idle                  # RUN: the card does not wait for the host
        assert abs(idle[("run", h)] - idle[("run", 0.0)]) < 0.3, idle                       # ... whatever the host does
        assert idle[("today", h)] - idle[("today", 0.0)] > 0.15 * c, idle                   # today: L + S > card -> the card waits
    finally:
        card.close()


def test_a_boundary_event_on_the_card_ends_the_run_cleanly_and_a_new_run_continues(dev):
    card = GpuCard(dev, target_ms=4.0)
    try:
        got = []
        five = threading.Event()

        def consume(o):
            got.append(_consume_rows(o))
            if len(got) == 5:
                five.set()

        drv = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=consume)
        drv.install(0, card.body)
        th = threading.Thread(target=lambda: (five.wait(10.0), drv.request("new_request", "req")))
        th.start()
        assert drv.start(0, 2, grant=100_000)
        end = drv.finish()
        th.join()
        assert end.why == "boundary" and end.events == ["new_request"] and end.error is None and end.rounds >= 5
        assert drv.start(0, end.next_round, grant=7)
        end2 = drv.finish()
        assert end2.why == "grant" and end2.rounds == 7
        _check(got)
        assert [r for r, _ in got] == list(range(2, end2.next_round))
        card.mem_line("after")
    finally:
        card.close()
