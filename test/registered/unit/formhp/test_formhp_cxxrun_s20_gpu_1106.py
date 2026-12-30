# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §20 GPU single test (5090 only, no peers, no server): the CARD cost of the parts a RUN round carries beyond
today's tail round, in us, on the real round engine (CudaDriver + RunDriver, the composition of test_formhp_cxxrun_s2b2_gpu_1105).

Why: 230dg bs1 RUN period p50 19.35 ms vs 230dc's tail path 18.9 ms (+0.45 ms). The logs cannot split it. Measured here, each part as
its own A/B against the same calibrated card-bound round (prep + verify load + tail + ring), the period from the seq-word publish times
(median of ~150 steady rounds), the part repeated K times per round so that one copy's cost stands out of the round's jitter:

  op classes the RUN body issues as ENGINE stream ops (outside any captured graph):
    d2d      the chain copies (chain.prep.* / chain.tail.*: ~7 per round, int64[bs])
    h2d      a pinned 8-byte H2D (ak.rowmask / window words)
    stage    a STAGE64 + H2D word pair on the ring (stage.epoch / h2d.epoch, the window's round word)
    d2h      a pinned 8-byte D2H (the ring copies)
    write64  a WRITE64 to a device word (the ring seq / flags)
    memset   a MEMSET32 of 64 bytes
    graph    an OP_GRAPH launch of a one-kernel graph (every recorded segment / nested graph is one)
  graph content of the masked accept form (§15) against the plain accept, bs 1 and 6, block 8, as ONE graph each (the launch cancels):
    accept_plain   cumprod accept of the block
    accept_masked  the row mask's live view + where + widths sum + clamp + the reset fill of both seat masks (formhp_adaptive_k_rt)

Prints ``FORMHP-CXXRUN-S20-GPU part=<name> us_per_op=<x>`` per part and the round's base period; the counts per real RUN round are in the
boot's ``stage=run ON`` line and the selftest's program op list. Asserts only that the measurement is stable (the base measured twice
within 20 us) -- the numbers are the deliverable.

Run (gpuq window, 5090 by NVML name, ~2 min, VRAM ~1 GiB, book mib 1536):
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}') \\
  TRITON_INTERPRET=0 PYTHONPATH=python:test/registered/unit/formhp /srv/flliper/shvllm/.venv/bin/python -m pytest -q -s \\
  test/registered/unit/formhp/test_formhp_cxxrun_s20_gpu_1106.py
"""

from __future__ import annotations

import ctypes
import os
import statistics
import time

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="GPU single test: needs CUDA")

K = 16          # copies of a part per round
ROUNDS = 160    # RUN rounds per measurement
TARGET_MS = 3.0  # the calibrated card load per round (card-bound: the host issues far ahead)
BLOCK = 8


@pytest.fixture(scope="module")
def dev():
    name = torch.cuda.get_device_name(0)
    if "5090" not in name and os.environ.get("FORMHP_CXXRUN_GPU_ANY") != "1":
        pytest.skip(f"card 0 is {name!r}, not the RTX 5090 (resolve it by name into CUDA_VISIBLE_DEVICES)")
    print(f"FORMHP-CXXRUN-S20-GPU card={name}")
    return torch.device("cuda", 0)


def _capture(dev, fn):
    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream(dev).wait_stream(s)
    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(dev)
    return g


class Parts:
    """The parts' ops and the buffers they touch (kept alive by the program)."""

    def __init__(self, dev, rows):
        from flliper.srt.speculative import formhp_round_loop as rl
        from flliper.srt.speculative import formhp_round_record as rrec
        from flliper.srt.speculative import formhp_verify_rowmask as rowmask

        self.dev, self.rows = dev, rows
        i64 = dict(dtype=torch.int64, device=dev)
        self.src = torch.arange(rows, **i64)
        self.dst = [torch.zeros(rows, **i64) for _ in range(K)]
        self.pin8 = torch.zeros(K, dtype=torch.int64).pin_memory()
        self.dev8 = torch.zeros(K, **i64)
        self.word_ring = torch.zeros(8 * K, dtype=torch.int64).pin_memory()
        self.words = torch.zeros(K, **i64)
        self.memset_buf = torch.zeros(K * 16, dtype=torch.int32, device=dev)
        self.tiny = torch.zeros(8, **i64)
        g_tiny = _capture(dev, lambda: self.tiny.add_(1))
        self.graphs = [g_tiny]
        self.ops = {
            "d2d": [rl.Op(rl.OP_D2D, a=int(d.data_ptr()), b=int(self.src.data_ptr()), n=rows * 8, name=f"ab.d2d{i}")
                    for i, d in enumerate(self.dst)],
            "h2d": [rl.Op(rl.OP_H2D, a=int(self.dev8.data_ptr()) + 8 * i, b=int(self.pin8.data_ptr()) + 8 * i, n=8, name=f"ab.h2d{i}")
                    for i in range(K)],
            "d2h": [rl.Op(rl.OP_D2H, a=int(self.pin8.data_ptr()) + 8 * i, b=int(self.dev8.data_ptr()) + 8 * i, n=8, name=f"ab.d2h{i}")
                    for i in range(K)],
            "write64": [rl.Op(rl.OP_WRITE64, a=int(self.dev8.data_ptr()) + 8 * i, b=7, name=f"ab.w64{i}") for i in range(K)],
            "memset": [rl.Op(rl.OP_MEMSET32, a=int(self.memset_buf.data_ptr()) + 64 * i, b=0, n=16, name=f"ab.ms{i}") for i in range(K)],
            "graph": [rl.Op(rl.OP_GRAPH, a=rrec.graph_exec(g_tiny), name=f"ab.graph{i}") for i in range(K)],
        }
        stage = []
        for i in range(K // 2):  # K ops = K/2 word pairs (the epoch words of the tail / the window's round word)
            wr = int(self.word_ring.data_ptr()) + 64 * i
            stage.append(rl.Op(rl.OP_STAGE64, a=wr, b=0, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=8, name=f"ab.stage{i}"))
            stage.append(rl.Op(rl.OP_H2D, a=int(self.words.data_ptr()) + 8 * i, b=wr, n=8, flags=rl.F_RING_B, ring_stride=8, user=8,
                               name=f"ab.stageh2d{i}"))
        self.ops["stage"] = stage
        # the accept forms (graph content; one launch each)
        self.arm = rowmask.RowMaskArm(BLOCK, masks=[torch.ones(rows * BLOCK, dtype=torch.int8, device=dev) for _ in range(2)])
        bs = rows // BLOCK if rows % BLOCK == 0 and rows >= BLOCK else 1
        self.bs = bs
        self.cand = torch.randint(0, 50, (bs, BLOCK), **i64)
        self.tgt = self.cand.clone()
        self.tgt[:, BLOCK // 2] += 1
        self.acc = torch.zeros(bs, **i64)
        self.wid = torch.zeros(bs, **i64)
        self.otok = torch.zeros(bs, BLOCK, **i64)

        def plain():
            self.acc.copy_((self.cand == self.tgt).to(torch.int32).cumprod(1).sum(1))
            self.otok.copy_(self.tgt)

        def masked():
            live = self.arm.live(bs)
            c2 = torch.where(live, self.cand, torch.full_like(self.cand, -1))
            self.acc.copy_((c2 == self.tgt).to(torch.int32).cumprod(1).sum(1))
            self.wid.copy_(live.sum(dim=1))
            self.otok.copy_(self.tgt)
            self.otok.clamp_(min=0)
            self.arm.reset(force=True)

        self.g_plain, self.g_masked = _capture(dev, plain), _capture(dev, masked)
        self.graphs += [self.g_plain, self.g_masked]
        self.ops["accept_plain"] = [rl.Op(rl.OP_GRAPH, a=rrec.graph_exec(self.g_plain), name="ab.accept_plain")]
        self.ops["accept_masked"] = [rl.Op(rl.OP_GRAPH, a=rrec.graph_exec(self.g_masked), name="ab.accept_masked")]


def _period(card, parts_ops, pid, F0, keep):
    import test_formhp_cxxrun_s2b2_gpu_1105 as G

    from flliper.srt.speculative import formhp_df_run as dfr
    from flliper.srt.speculative import formhp_round_loop as rl
    from flliper.srt.speculative import formhp_round_run as rr

    chain, ckeep = dfr.DfRun.chain_ops(card.de, card.te)
    body, bkeep = rr.full_round_body(None, [*chain, *card.prep_ops, *card.verify_ops, *parts_ops], list(card.tail.ops))
    card.load_live((5, 9), (100, 200))
    r = card.eng.run_command(1, F0 - 1)
    assert r.status == rl.DONE
    card.stream.synchronize()
    drv = rr.RunDriver(card.eng, card.ring, rows=G.ROWS, block=G.BLOCK, on_round=lambda o: None)
    drv.install(pid, body, keep=[*bkeep, ckeep, card, *keep])
    th, times = G._watch(card, F0 - 1, ROUNDS + 1)
    assert drv.start(pid, F0, grant=ROUNDS, hold_prev=1)
    end = drv.finish(timeout_s=120.0)
    th.join(60.0)
    assert end.error is None, end
    ts = [times[x] for x in range(F0 + 4, F0 + ROUNDS) if times.get(x)]
    per = [(ts[i + 1] - ts[i]) / 1e3 for i in range(len(ts) - 1)]  # us
    return statistics.median(per)


@pytest.mark.parametrize("rows", [8, 48])  # bs 1 and bs 6 at block 8 (the chain copies and masks scale with the rows)
def test_card_cost_of_the_run_parts(dev, monkeypatch, rows):
    import test_formhp_cxxrun_s2b2_gpu_1105 as G

    from flliper.srt.speculative import formhp_round_run as rr

    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    card = G.Card(dev, target_ms=TARGET_MS)
    parts = Parts(dev, rows)
    try:
        F0, pid, res = 5000, 9, {}
        base = [_period(card, [], pid, F0, [parts])]
        for name, ops in parts.ops.items():
            F0 += ROUNDS + 50
            res[name] = _period(card, ops, pid, F0, [parts])
        F0 += ROUNDS + 50
        base.append(_period(card, [], pid, F0, [parts]))
        b = statistics.mean(base)
        print(f"FORMHP-CXXRUN-S20-GPU rows={rows} base_period_us={base[0]:.1f}/{base[1]:.1f} card_ms={card.card_ms:.2f}")
        for name, per in res.items():
            n = len(parts.ops[name])
            print(f"FORMHP-CXXRUN-S20-GPU rows={rows} part={name} n={n} period_us={per:.1f} us_per_op={(per - b) / n:.2f}")
        ex = (res["accept_masked"] - res["accept_plain"])
        print(f"FORMHP-CXXRUN-S20-GPU rows={rows} masked_minus_plain_accept_us={ex:.2f} (one round, graph content)")
        assert abs(base[0] - base[1]) < 20.0, base  # a stable measurement (else the numbers above are noise)
    finally:
        card.close()
        del parts
        time.sleep(0.1)
