# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 S2 acceptance on the replay fixture of the Qwen manager (copied here as
vramhaus_replay_faelle_1108.json): 11 real windows of 230v7v (…194905 / …203733) -- lendack_refused 4, mapup 4, short_request 3.

Measured inputs (230v7v …194905, log only): the refusal -> lend spans (lendack "granted after ... ms after the first", 68 episodes, 12 quantiles:
p50 2973 at len//2, p90 9305) and the 64-row pass (FORMHP-PFPAUSE prev_rows=64 extend_ms: n=752, p50 251 ms). Pinned:
  * lendack windows (rest 192-320 rows, the real lend came after 5.6-33 s): the household does NOT wait -- the median span (2973 ms) is not below
    the narrow passes for the rest (3-5 x 251 ms); and the real ack time proves it (every one later than the narrow passes);
  * a long rest (the window: 4488 rows = 71 x 251 ms) waits, bounded by the p90;
  * mapup windows: their 64-row passes come from CHUNK-FIT's price (FORMHP-CHUNK-GRAPH-PRICE off:mapup -> the old, dearer price), no room refusal --
    no household wait (an S3 matter: the pass price during a map-up);
  * short requests (64 uncached tokens): no room refusal, no wait.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import json
import os
import pathlib
import re
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402

VRAMHAUS_ON = True
CASES = json.loads((pathlib.Path(__file__).resolve().parent / "vramhaus_replay_faelle_1108.json").read_text())
V_SPANS_MS = (444, 611, 792, 850, 1076, 1404, 2973, 4083, 5716, 7055, 9305, 33039)
NARROW_MS = 251.0


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _haus():
    clk = _Clock()
    h = vh.Haushalt(0, 32607, clock=clk, sink=vh._LineSink())
    h.wait_spans["ack-land"] = list(map(float, V_SPANS_MS))
    for _ in range(16):
        h.note_prefill_pass(64, NARROW_MS)
    return h, clk


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def _of(kind):
    return [c for c in CASES if c["kind"] == kind]


def test_fixture_has_the_three_kinds():
    assert len(_of("lendack_refused")) == 4 and len(_of("mapup")) == 4 and len(_of("short_request")) == 3


@pytest.mark.parametrize("case", _of("lendack_refused"), ids=lambda c: c["id"])
def test_lendack_window_short_rest_no_wait_and_the_real_ack_proves_it(case):
    room = next(ln for ln in case["lines"] if "FORMHP-CHUNK-ROOM host expert slots give" in ln)
    rest = int(re.search(r"remaining (\d+)\)", room).group(1))
    ack_ms = int(re.search(r"granted after \d+ refused decision\(s\), (\d+) ms after the first", room).group(1))
    h, _ = _haus()
    wait, _b, why = h.room_refused("ack-land", True, rest_rows=rest)
    alt = NARROW_MS * -(-rest // 64)
    assert not wait and "im Median" in why, why
    assert ack_ms > alt          # the real lend came later than the narrow passes needed: not waiting was right


def test_long_rest_waits_bounded_by_the_p90():
    h, _ = _haus()
    wait, bound, _ = h.room_refused("ack-land", True, rest_rows=4488)   # the window
    assert wait and bound == pytest.approx(9305.0)


@pytest.mark.parametrize("case", _of("mapup") + _of("short_request"), ids=lambda c: c["id"])
def test_mapup_and_short_windows_carry_no_room_refusal_and_get_no_wait(case):
    assert not any(vh.classify_refusal(ln) for ln in case["lines"])
    if case["kind"] == "mapup":
        assert any("off:mapup" in ln for ln in case["lines"])   # the pass price is off during the map-up (S3), not a room refusal
    else:
        assert int(case["fields"]["uncached_tokens"] or case["fields"]["pf2_rest_rows"]) <= 64
    vh.arm(0, 32607)
    s = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(haus_refusal=None, haus_refusal_rest=64), chunked_req=None,
                              running_batch=types.SimpleNamespace(reqs=[object()], is_empty=lambda: False))
    assert hooks.haus_room_wait(s) is False
