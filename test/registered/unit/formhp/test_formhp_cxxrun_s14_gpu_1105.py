# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §14 on the card (the s2b2 GPU card: prep / verify / tail graphs of a calibrated round, the real C++ engine on a
CUDA stream, the cuda result ring):

* the RUN's ``period_ms`` is the CARD's round: equal to the seq-word publish period a watcher thread measures (230cz printed 0.48 ms, the
  host's issue period, against a 20 ms round);
* the round-boundary pause: a run stops at a round it has not begun, the boundary's stream work queued THEN runs before that round (the
  round publishes only after it), the run goes on to its grant (no run end), every round stays byte-identical to the reference.
"""

from __future__ import annotations

import os
import time

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="the round engine on a real CUDA stream")

from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

import test_formhp_cxxrun_s2b2_gpu_1105 as g2  # noqa: E402  (the calibrated card)

dev = g2.dev


def _run(card, F0, grant, on_pause_at=None, sleep_ms=0.0):
    chain, ckeep = dfr.DfRun.chain_ops(card.de, card.te)
    body, keep = rr.full_round_body(None, [*chain, *card.prep_ops, *card.verify_ops], list(card.tail.ops))
    card.load_live((5, 9), (100, 200))
    r = card.eng.run_command(1, F0 - 1)
    assert r.status == rl.DONE
    card.stream.synchronize()
    got = []
    drv = rr.RunDriver(card.eng, card.ring, rows=g2.ROWS, block=g2.BLOCK, on_round=lambda o: got.append(
        (o.round, (o.tokens.tolist(), o.commit.tolist(), o.bonus.tolist(), o.nsl.tolist()))))
    drv.install(7, body, keep=[*keep, ckeep, card])
    th, times = g2._watch(card, F0 - 1, grant + 1)
    assert drv.start(7, F0, grant=grant, hold_prev=1)
    periods = []
    pause = None
    t_end = time.monotonic() + 60.0
    while drv.running is not None and time.monotonic() < t_end:
        drv.poll()
        periods.extend(drv._period)
        drv._period.clear()
        if on_pause_at is not None and pause is None and int(drv.consumed.value) >= F0 + on_pause_at:
            pause = drv.request_pause()
        p = drv.paused_round()
        if p is not None and int(drv.consumed.value) >= p:
            # the boundary's stream work (the swap commit's landings / tier-map edit stand-in): a card sleep on the engine's stream
            ea, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(card.stream):
                ea.record()
                torch.cuda._sleep(int(sleep_ms * 1e-3 * 2.0e9))
                eb.record()
            drv.resume_pause(p)
            pause = ("done", p, ea, eb)
        res = card.eng.wait(0.0005)
        if res is not None:
            end = drv._end(res)
            break
    else:
        raise AssertionError("the run did not end")
    periods.extend(drv._period)
    th.join(30.0)
    return drv, end, got, times, periods, pause


def test_run_period_is_the_cards_round_on_the_card(dev, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    card = g2.Card(dev)
    try:
        drv, end, got, times, periods, _ = _run(card, 3000, 29)
        assert end.error is None and end.why == "grant"
        ts = [times[x] for x in range(3002, 3029) if times.get(x)]
        watch = sorted((ts[i + 1] - ts[i]) / 1e6 for i in range(len(ts) - 1))[len(ts) // 2]
        per = sorted(periods)[len(periods) // 2]
        print(f"FORMHP-CXXRUN-S14-GPU card_ms={card.card_ms:.2f} watcher_period={watch:.3f} run_period={per:.3f} n={len(periods)} "
              f"unseen={drv._unseen}")
        assert len(periods) >= 15, periods
        assert abs(per - watch) < 0.1 * watch, (per, watch)
        assert per >= 0.9 * card.card_ms, (per, card.card_ms)
    finally:
        card.close()


def test_round_boundary_pause_orders_the_boundary_work_before_the_round_and_the_run_goes_on(dev, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    card = g2.Card(dev)
    try:
        sleep_ms = 30.0
        F0 = 5000
        drv, end, got, times, periods, pause = _run(card, F0, 29, on_pause_at=10, sleep_ms=sleep_ms)
        assert end.error is None and end.why == "grant" and end.rounds == 29, end  # the run went on to its grant
        assert pause is not None and pause[0] == "done", pause
        P = pause[1]
        assert F0 + 10 <= P < F0 + 29 and drv.pauses == 1 and int(drv.pause.waits) == 1
        ref = g2.ref_rounds(40)
        bad = [rnd for rnd, vals in got if vals != ref[rnd - F0 + 1]]
        assert not bad, f"rounds {bad[:10]} differ from the reference"
        gap = (times[P] - times[P - 1]) / 1e6
        torch.cuda.synchronize(dev)
        slept = pause[2].elapsed_time(pause[3])
        print(f"FORMHP-CXXRUN-S14-GPU pause at round {P}: publish gap {gap:.2f} ms (card {card.card_ms:.2f} + boundary work {slept:.2f} ms), "
              f"pause_ms={drv.pause_ms}")
        assert slept > 5.0, slept
        assert gap >= 0.9 * card.card_ms + 0.95 * slept, (gap, card.card_ms, slept)  # round P ran AFTER the boundary's stream work
        free, total = torch.cuda.mem_get_info(dev)
        print(f"FORMHP-CXXRUN-S14-GPU mem: torch_reserved={torch.cuda.max_memory_reserved(dev) / 2**20:.0f} MiB "
              f"card_used={(total - free) / 2**20:.0f} MiB")
    finally:
        card.close()
