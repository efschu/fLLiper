# SPDX-License-Identifier: Apache-2.0
"""formhp-pfrefuse-1110 (P1, 10.11.): :func:`formhp_rows.window_refusal` -- the planner's refusal of ONE window BEFORE it is sent.

Since S2a host and peers classify a window with the SAME function (``FormhpExchangeGeometry.is_prefill_window`` is ``window_class`` over the
boot-agreed ladder), so a one-chunk window above ``prefill_floor`` that sits on no decode rung is a prefill piece on BOTH sides and needs no
second verdict -- the wire-width case (``partial_bytes_unequal``) is gone. Pinned: the window-use budget fires first and for every class; a
prefill window on a seat without prefill is refused (``seat_prefill_off``); an ``eager`` count is refused; healthy windows come back None.
MUTANT "window_class always decode" must turn the seat hit off -- the hits hang on the peers' class."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MAX_DECODE_ROWS = 128
BUCKETS = tuple(range(1, 65)) + (80, 96, 128)          # the V100 decode ladder: 1..64 dense, then 80 / 96 / 128


def _call(rows, n_chunks, *, seat_prefill=True, buffer_depth=2, max_uses_per_window=64):
    return R.window_refusal(rows, n_chunks, max_decode_rows=MAX_DECODE_ROWS, decode_buckets=BUCKETS, buffer_depth=buffer_depth,
                            max_uses_per_window=max_uses_per_window, seat_prefill=seat_prefill)


@pytest.mark.parametrize("rows", [1, 8, 40, 64, 80, 96, 128])
def test_a_window_on_a_decode_rung_is_never_refused_even_without_prefill_on_the_seat(rows):
    assert R.window_class(rows, 1, MAX_DECODE_ROWS, BUCKETS) == "decode"
    assert _call(rows, 1) is None
    assert _call(rows, 1, seat_prefill=False) is None             # the seat's prefill limit never touches a decode window


def test_a_one_chunk_window_above_the_floor_on_no_rung_is_a_healthy_prefill_window():
    assert R.window_class(84, 1, MAX_DECODE_ROWS, BUCKETS) == "prefill"    # BOTH sides say prefill since S2a: the host sends the prefill format
    assert _call(84, 1) is None                                             # a healthy window: no refusal, whatever the wire widths are
    key, text = _call(84, 1, seat_prefill=False)
    assert key == "seat_prefill_off" and "84" in text and "this seat takes no prefill rows" in text


def test_a_multi_chunk_window_is_refused_only_by_the_seat_limit():
    assert R.window_class(6000, 3, MAX_DECODE_ROWS, BUCKETS) == "prefill"
    key, _text = _call(6000, 3, seat_prefill=False)
    assert key == "seat_prefill_off"
    assert _call(6000, 3) is None                                   # several chunks with prefill on: nothing to refuse


def test_the_window_use_budget_is_checked_first_and_for_every_class():
    assert _call(8, 129) is not None and _call(8, 129)[0] == "n_chunks_budget"        # (129 - 1) // 2 == 64 uses == the allowance
    key, text = _call(8, 129)
    assert "129" in text and "2" in text and "64" in text
    assert _call(8, 128) is None                                                      # (128 - 1) // 2 == 63 < 64
    assert _call(8, 129, seat_prefill=False)[0] == "n_chunks_budget"                   # the budget wins over the seat limit
    assert _call(84, 129, seat_prefill=False)[0] == "n_chunks_budget"                  # and it fires on a prefill window too


def test_the_eager_count_is_refused_by_name():
    # eager needs a hole BELOW the floor: the dense ladder 1..64 has none, a ladder with rungs 1 and 40 leaves 41..64 empty
    assert R.window_class(50, 1, 64, (1, 40)) == "eager"
    key, text = R.window_refusal(50, 1, max_decode_rows=64, decode_buckets=(1, 40), buffer_depth=2, max_uses_per_window=64, seat_prefill=True)
    assert key == "window_eager" and "50" in text
    assert R.window_class(70, 1, 64, BUCKETS) == "prefill"        # above max_decode_rows 64 the same count is a prefill window, not eager


def test_the_hits_hang_on_the_peers_class_mutant_window_class_always_decode(monkeypatch):
    monkeypatch.setattr(R, "window_class", lambda *a, **k: "decode")
    assert _call(84, 1, seat_prefill=False) is None               # the peers' view says decode -> the seat limit does not apply
    monkeypatch.undo()
    assert _call(84, 1, seat_prefill=False)[0] == "seat_prefill_off"   # the real class is back: the hit returns
