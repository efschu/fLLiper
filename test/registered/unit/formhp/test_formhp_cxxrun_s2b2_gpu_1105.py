"""cxx-dauerschleife-1105 S2b GPU single test (5090 only, no peers, no server): the WHOLE-round composition of formhp_df_run on the card --
three captured CUDA graphs with the real data flow of the DFlash round (PREP reads the prep statics -> the verify input; VERIFY,
nested, a calibrated matmul load + the round's tokens from that input only; TAIL reads the tail statics, writes the persistent
bonus64 / nsl64 + the ring sources), chained per round by ``DfRun.chain_ops`` (engine D2D of device pointers), composed by
``full_round_body``, run by the RunDriver with ``hold_prev=1`` right behind an engine COMMAND round (today's armed path).

Pinned on the card: K RUN rounds byte-identical to the reference; the first RUN round reads the command round's outputs (no first-round
special case); the card's idle time per round stays < 0.5 ms independent of the host's consume time.

Self-checked load: cuBLAS is warmed before the calibration (the first GPU test was blind: its calibration measured the cuBLAS start),
the measured card time must reach 0.5 x the target or the test fails.

Run (5090 by NVML name):
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}') \
  TRITON_INTERPRET=0 PYTHONPATH=python /srv/flliper/shvllm/.venv/bin/python -m pytest -q -s \
  test/registered/unit/formhp/test_formhp_cxxrun_s2b2_gpu_1105.py
VRAM peak ~0.9 GiB (context + cuBLAS ~0.7, W 32 MiB, activations, three graph pools); book mib 1536.
"""

from __future__ import annotations

import os
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="GPU single test: needs CUDA")

from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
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
    print(f"FORMHP-CXXRUN-S2B2-GPU card={name}")
    return torch.device("cuda", 0)


def ref_rounds(n, bonus=(5, 9), length=(100, 200)):
    bonus, length, out = list(bonus), list(length), []
    for _ in range(n):
        toks, commit, nb = [], [], []
        for r in range(ROWS):
            h = (bonus[r] * 1103515245 + length[r] * 12345 + r * 7 + 11) % MOD
            c = 1 + h % BLOCK
            t = [(h // 3 + 31 * j) % V for j in range(BLOCK)]
            toks.extend(t)
            commit.append(c)
            nb.append(t[c - 1])
            bonus[r], length[r] = t[c - 1], length[r] + c
        out.append((toks, commit, nb, list(length)))
    return out


class Card:
    def __init__(self, dev, target_ms=10.0):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.dev = dev
        i64 = dict(dtype=torch.int64, device=dev)
        self.stream = torch.cuda.Stream(dev)
        self.d_sl, self.d_rpi, self.d_bonus = torch.zeros(ROWS, **i64), torch.zeros(ROWS, **i64), torch.zeros(ROWS, **i64)
        self.t_pl, self.t_slpv, self.t_rpi, self.t_sl = (torch.zeros(ROWS, **i64) for _ in range(4))
        self.blk = torch.zeros(ROWS, 2, **i64)
        self.vtok = torch.zeros(ROWS, BLOCK, **i64)
        self.vc = torch.zeros(ROWS, **i64)
        self.out = torch.zeros(ROWS * BLOCK, **i64)
        self.commit = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        self.nsl = torch.zeros(ROWS, **i64)
        self.bonus32 = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        self.bonus64 = torch.zeros(ROWS, **i64)
        self.nsl64 = torch.zeros(ROWS, **i64)
        self.rowid = torch.arange(ROWS, **i64)
        self.j = torch.arange(BLOCK, **i64)
        g = torch.Generator(device=dev).manual_seed(0)
        self.w = (torch.randn(H, H, device=dev, generator=g) / 64).to(torch.bfloat16)
        self.x = torch.randn(ROWS * BLOCK * 8, H, device=dev, generator=g).to(torch.bfloat16)
        self.y = torch.empty_like(self.x)
        self.reps = self._calibrate(target_ms)
        self.g_prep, self.g_ver, self.g_tail = (self._capture(fn) for fn in (self._prep, self._verify, self._tail))
        self.card_ms = self._card_ms()
        assert self.card_ms >= 0.5 * target_ms, f"calibration failed: card_ms={self.card_ms:.2f} vs target {target_ms} ms (reps={self.reps})"
        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="cuda")
        self.drv = rl.CudaDriver(dev, self.stream)
        self.eng = rl.Engine(self.drv, ring=8, spin_timeout_ns=int(10e9))
        ops = lambda gr, name: rl.Op(rl.OP_GRAPH, a=rrec.graph_exec(gr), name=name)  # noqa: E731
        self.prep_ops, self.verify_ops = [ops(self.g_prep, "seg.prep")], [ops(self.g_ver, "graph.verify")]
        tail = rl.Program(keep=[self])
        tail.add(ops(self.g_tail, "seg.tail"))
        for op in self.ring.ops(self.out, self.commit, self.bonus32, self.nsl, ROWS):
            tail.add(op)
        self.tail = tail
        cmd = rl.Program(keep=[self])
        for op in [*self.prep_ops, *self.verify_ops, *tail.ops]:
            cmd.add(op)
        self.eng.set_program(1, cmd)
        self.te = types.SimpleNamespace(outs=(self.out, self.commit, self.nsl, self.bonus32, self.bonus64, self.nsl64),
                                        statics=[self.t_pl, self.t_slpv, self.t_rpi, self.t_sl],
                                        static_names=["prefix_lens", "seq_lens_pre_verify", "req_pool_indices", "seq_lens"])
        self.de = types.SimpleNamespace(statics=[self.d_sl, self.d_rpi, self.d_bonus], static_names=["seq_lens", "req_pool_indices", "bonus_tokens"])

    def _capture(self, fn):
        s = torch.cuda.Stream(self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            fn()  # warm-up (lazy kernels); the state it touches is reset before every use
        torch.cuda.current_stream(self.dev).wait_stream(s)
        torch.cuda.synchronize(self.dev)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        torch.cuda.synchronize(self.dev)
        return gr

    def _prep(self):
        self.blk[:, 0].copy_(self.d_bonus)
        self.blk[:, 1].copy_(self.d_sl)

    def _verify(self):
        y = self.x
        for _ in range(self.reps):
            y = torch.matmul(y, self.w)
        self.y.copy_(y)
        h = (self.blk[:, 0] * 1103515245 + self.blk[:, 1] * 12345 + self.rowid * 7 + 11) % MOD
        self.vc.copy_(1 + h % BLOCK)
        self.vtok.copy_(((h // 3).unsqueeze(1) + 31 * self.j.unsqueeze(0)) % V)

    def _tail(self):
        b = self.vtok.gather(1, (self.vc - 1).unsqueeze(1)).squeeze(1)
        self.out.copy_(self.vtok.reshape(-1))
        self.commit.copy_(self.vc.to(torch.int32))
        self.nsl.copy_(self.t_pl + self.vc)
        self.bonus32.copy_(b.to(torch.int32))
        self.bonus64.copy_(b)
        self.nsl64.copy_(self.nsl)

    def _calibrate(self, target_ms):
        for _ in range(3):  # cuBLAS handle / workspace first: never in the calibration
            torch.matmul(self.x, self.w)
        torch.cuda.synchronize(self.dev)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):
            torch.matmul(self.x, self.w)
        b.record()
        torch.cuda.synchronize(self.dev)
        return max(1, int(round(target_ms / max(a.elapsed_time(b) / 20, 1e-3))))

    def _card_ms(self):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(self.dev)
        a.record()
        for _ in range(10):
            self.g_prep.replay()
            self.g_ver.replay()
            self.g_tail.replay()
        b.record()
        torch.cuda.synchronize(self.dev)
        return a.elapsed_time(b) / 10

    def load_live(self, bonus, length):
        """Today's path: the live inputs into the statics (FutureMap resolve + the _foreach_copy_), on the engine's stream."""
        with torch.cuda.stream(self.stream):
            sl = torch.tensor(length, dtype=torch.int64, device=self.dev)
            bo = torch.tensor(bonus, dtype=torch.int64, device=self.dev)
            rpi = torch.tensor([3, 5], dtype=torch.int64, device=self.dev)
            torch._foreach_copy_([self.d_sl, self.d_rpi, self.d_bonus, self.t_pl, self.t_slpv, self.t_rpi, self.t_sl],
                                 [sl, rpi, bo, sl, sl, rpi, sl])
        self.stream.synchronize()

    def close(self):
        self.eng.close()
        self.ring.close()


def _watch(card, first, n):
    times = {}

    def run():
        for r in range(first, first + n):
            ok, t = rl.wait_u64(card.ring.seq_host(r), r + 1, spin_us=2000.0, nap_us=5.0, timeout_s=30.0)
            times[r] = t if ok else None

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, times


def test_whole_round_chain_on_the_card_is_byte_identical_and_card_idle_is_host_independent(dev, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    card = Card(dev)
    try:
        print(f"FORMHP-CXXRUN-S2B2-GPU card_ms={card.card_ms:.2f} reps={card.reps}")
        chain, ckeep = dfr.DfRun.chain_ops(card.de, card.te)
        body, keep = rr.full_round_body(None, [*chain, *card.prep_ops, *card.verify_ops], list(card.tail.ops))
        res = {}
        for sleep_frac in (0.0, 0.6):
            ref = ref_rounds(40)
            card.load_live((5, 9), (100, 200))
            F0 = 1000 + int(sleep_frac * 1000)
            r = card.eng.run_command(1, F0 - 1)  # round F-1 = today's armed command (its outputs feed the RUN's first round)
            assert r.status == rl.DONE
            card.stream.synchronize()
            # read round F-1's slot NOW: the RUN reuses it from round F+7 on (slot (F-1) % 8; hold_prev only protects it until round F
            # is consumed) -- the first red run read it after the RUN and found round F+23 there = reference round 24, byte-equal
            first = (card.ring.tokens(F0 - 1, ROWS).tolist(), card.ring.commit(F0 - 1, ROWS).tolist())
            got = []

            def consume(o):
                got.append((o.round, (o.tokens.tolist(), o.commit.tolist(), o.bonus.tolist(), o.nsl.tolist())))
                if sleep_frac:
                    time.sleep(sleep_frac * card.card_ms / 1e3)

            drv = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=consume)
            drv.install(7, body, keep=[*keep, ckeep, card])
            th, times = _watch(card, F0 - 1, 30)
            assert drv.start(7, F0, grant=29, hold_prev=1)
            end = drv.finish(timeout_s=60.0)
            th.join(30.0)
            assert end.error is None and end.why == "grant" and end.rounds == 29
            # the command round (F-1) is reference round 0, RUN round F + k is reference round k + 1
            bad = [(rnd, vals) for rnd, vals in got if vals != ref[rnd - F0 + 1]]
            if first != (ref[0][0], ref[0][1]) or bad:
                print(f"FORMHP-CXXRUN-S2B2-GPU RED sleep_frac={sleep_frac}: command round F-1 got {first} want {(ref[0][0], ref[0][1])}")
                for rnd, vals in sorted(got)[:3]:
                    print(f"FORMHP-CXXRUN-S2B2-GPU RED round {rnd} (ref {rnd - F0 + 1}): got {vals} want {ref[rnd - F0 + 1]}")
                print(f"FORMHP-CXXRUN-S2B2-GPU RED differing rounds: {[r for r, _ in bad][:10]}")
            assert first == (ref[0][0], ref[0][1]), "the command round F-1 differs from the reference"
            assert not bad, f"RUN rounds {[r for r, _ in bad][:10]} differ from the reference"
            ts = [times[x] for x in range(F0 + 2, F0 + 29) if times.get(x)]
            per = sorted((ts[i + 1] - ts[i]) / 1e6 for i in range(len(ts) - 1))[len(ts) // 2 - 1]
            # card_ms (back-to-back replays) carries a little launch overhead of its own: idle is reported as max(0, period - card), the raw
            # difference stays in the line (05.11. 5090: -0.013 / -0.068 ms)
            res[sleep_frac] = (per, max(0.0, per - card.card_ms), per - card.card_ms)
        print("FORMHP-CXXRUN-S2B2-GPU period/idle/raw ms", {k: (round(v[0], 3), round(v[1], 3), round(v[2], 3)) for k, v in res.items()})
        free, total = torch.cuda.mem_get_info(dev)
        print(f"FORMHP-CXXRUN-S2B2-GPU mem: torch_reserved={torch.cuda.max_memory_reserved(dev) / 2**20:.0f} MiB card_used={(total - free) / 2**20:.0f} MiB")
        assert res[0.0][1] < 0.5 and res[0.6][1] < 0.5 and abs(res[0.6][1] - res[0.0][1]) < 0.5, res
    finally:
        card.close()
