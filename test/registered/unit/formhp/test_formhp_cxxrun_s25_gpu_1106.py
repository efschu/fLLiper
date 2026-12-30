# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §25 GPU single test (5090 only, no peers, no server), on the real round engine (the s20 composition):

1. the GRAPHCLOCK RUN ring works on the card: per round the engine writes the round into a DEVICE table word (WRITE64, round value), D2Hs
   the table into slot ``round % 16`` of a pinned host ring (F_RING_A) and stamps the slot with a WRITE64 to PINNED HOST memory (UVA) --
   after the run every slot of the last 16 rounds carries its own round, both in the copied table and in the stamp;
2. the round-gap question (230dk under agent load: FORMHP-ROUNDGAP tag=run p50 0.77 / p90 1.33 ms against the 0.5 ms target): the ENGINE
   HOST time per op class (how many us the C++ issue of one stream op / graph launch costs on the host), K extra ops per round against the
   same calibrated round -- the round's host time is what the round gap consists of.

Prints ``FORMHP-CXXRUN-S25-GPU ...``; asserts the ring contents (1) and a stable base (2).

Run (gpuq window, 5090 by NVML name, ~2 min, book mib 1536):
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}') \\
  TRITON_INTERPRET=0 PYTHONPATH=python:test/registered/unit/formhp /srv/flliper/shvllm/.venv/bin/python -m pytest -q -s \\
  test/registered/unit/formhp/test_formhp_cxxrun_s25_gpu_1106.py
"""

from __future__ import annotations

import os
import statistics
import time

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="GPU single test: needs CUDA")

ROUNDS = 120
RING = 16


@pytest.fixture(scope="module")
def dev():
    name = torch.cuda.get_device_name(0)
    if "5090" not in name and os.environ.get("FORMHP_CXXRUN_GPU_ANY") != "1":
        pytest.skip(f"card 0 is {name!r}, not the RTX 5090 (resolve it by name into CUDA_VISIBLE_DEVICES)")
    print(f"FORMHP-CXXRUN-S25-GPU card={name}")
    return torch.device("cuda", 0)


def _run(card, parts_ops, pid, F0, keep, rounds=ROUNDS):
    """One RUN of ``rounds`` rounds with ``parts_ops`` appended to the round body -> (card period us, engine host ms per round, driver)."""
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
    ref: list = []
    hosts: list = []

    def on_round(_o):
        # the round's engine host ms, read right after _instrument appended it (the run's end clears the driver's lists -- 230dl: nan)
        d = ref[0] if ref else None
        if d is not None and d._host:
            hosts.append(float(d._host[-1]))

    drv = rr.RunDriver(card.eng, card.ring, rows=G.ROWS, block=G.BLOCK, on_round=on_round)
    ref.append(drv)
    drv.install(pid, body, keep=[*bkeep, ckeep, card, *keep])
    th, times = G._watch(card, F0 - 1, rounds + 1)
    assert drv.start(pid, F0, grant=rounds, hold_prev=1)
    end = drv.finish(timeout_s=120.0)
    th.join(60.0)
    assert end.error is None, end
    ts = [times[x] for x in range(F0 + 4, F0 + rounds) if times.get(x)]
    per = [(ts[i + 1] - ts[i]) / 1e3 for i in range(len(ts) - 1)]
    host = hosts[4:]
    assert host, "no engine host sample per round (RunDriver._instrument did not run)"
    return statistics.median(per), statistics.median(host), drv


def test_the_graphclock_run_ring_lands_every_round_and_its_stamp_on_the_card(dev, monkeypatch):
    import test_formhp_cxxrun_s2b2_gpu_1105 as G

    from flliper.srt.formhp_capture_gate import gated_pin
    from flliper.srt.speculative import formhp_round_loop as rl
    from flliper.srt.speculative import formhp_round_run as rr

    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    card = G.Card(dev, target_ms=2.0)
    table = torch.zeros((48, 8), dtype=torch.int64, device=dev)
    ring = gated_pin(torch.zeros, (RING, 48, 8), dtype=torch.int64, what="s25gpu")
    st = gated_pin(torch.empty, (RING,), dtype=torch.int64, what="s25gpu")
    st.fill_(-1)
    nb = table.numel() * 8
    ops = [rl.Op(rl.OP_WRITE64, a=int(table.data_ptr()), b=0, flags=rl.F_ROUND_VALUE, name="s25.table_round"),
           rl.Op(rl.OP_D2H, a=int(ring.data_ptr()), b=int(table.data_ptr()), n=nb, flags=rl.F_RING_A, ring_stride=nb, user=RING, name="s25.d2h"),
           rl.Op(rl.OP_WRITE64, a=int(st.data_ptr()), b=0, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=RING, name="s25.stamp")]
    try:
        F0 = 7000
        _per, _host, _drv = _run(card, ops, 11, F0, [table, ring, st], rounds=40)
        torch.cuda.synchronize(dev)
        last = F0 + 40 - 1
        got = {int(st[r % RING]): int(ring[r % RING][0, 0]) for r in range(last - RING + 1, last + 1)}
        print(f"FORMHP-CXXRUN-S25-GPU ring stamps={sorted(got)} tables={[got[k] for k in sorted(got)]}")
        assert sorted(got) == list(range(last - RING + 1, last + 1)), got   # every slot stamped with its own round (WRITE64 to pinned host)
        assert all(k == v for k, v in got.items()), got                     # and its table copy is that round's
    finally:
        card.close()
        time.sleep(0.1)


def test_engine_host_cost_per_op_class(dev, monkeypatch):
    import test_formhp_cxxrun_s20_gpu_1106 as S20
    import test_formhp_cxxrun_s2b2_gpu_1105 as G

    from flliper.srt.speculative import formhp_round_run as rr

    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    card = G.Card(dev, target_ms=S20.TARGET_MS)
    parts = S20.Parts(dev, 8)
    try:
        F0, pid, res = 9000, 13, {}
        b0 = _run(card, [], pid, F0, [parts])
        n_body = len(getattr(b0[2], "programs", {}).get(pid, type("P", (), {"ops": []})).ops)
        for name in ("d2d", "h2d", "d2h", "write64", "memset", "graph", "stage"):
            F0 += ROUNDS + 50
            res[name] = _run(card, parts.ops[name], pid, F0, [parts])
        F0 += ROUNDS + 50
        b1 = _run(card, [], pid, F0, [parts])
        hb = (b0[1] + b1[1]) / 2
        print(f"FORMHP-CXXRUN-S25-GPU base host_ms_per_round={b0[1]:.3f}/{b1[1]:.3f} period_us={b0[0]:.1f}/{b1[0]:.1f} body_ops={n_body}")
        for name, (per, host, _d) in res.items():
            n = len(parts.ops[name])
            print(f"FORMHP-CXXRUN-S25-GPU part={name} n={n} host_us_per_op={(host - hb) * 1e3 / n:.2f} period_us={per:.1f}")
        assert abs(b0[1] - b1[1]) < 0.2, (b0[1], b1[1])   # a stable host base (else the numbers above are noise)
    finally:
        card.close()
        del parts
        time.sleep(0.1)
