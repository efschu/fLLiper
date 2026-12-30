# SPDX-License-Identifier: Apache-2.0
"""formhp-chunkbudget-1110 (S3): :func:`formhp_rows.chunk_budget_violation` -- the HARD, named boot check behind ``window_refusal``'s
``n_chunks_budget``. One prefill pass carries ``chunked_prefill_size`` rows and falls into ``ceil(cps / sub_chunk_rows)`` chunks; a window rides
``(n - 1) // buffer_depth`` uses on its ``max_uses_per_window`` counter values. Pinned: a normal pass fits, the exact boundary fits and the first
row above it names the breach (chunk count and the biggest pass that fits), chunking off (None / <= 0) checks nothing, and the boot seam in
``formhp_construct`` really calls it and raises ``FORMHP-WINDOW-BUDGET``. MUTANT "always None" would silence the boot check; the source pin keeps it honest.
S3-Auflage adds: mixed-chunk rows (``extra_rows``) count into the SAME pass and are named in the breach; chunking off logs the named
:func:`formhp_rows.chunk_budget_unbounded_note` instead of aborting; and the call is pinned to price the BUILT geometry
(``_xgeo.buffer_depth`` -- the depth after the ring self-test's possible fallback), not the env helper. MUTANT "depth back through
``exchange_buffer_depth()``" must flip the source pin."""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SCR = 2048                     # the exchange's sub-chunk rows (EXCHANGE_KW sub_chunk_rows)
DEPTH = 2                      # the ring depth the check prices (the geometry's own number)
USES = 64                      # FormhpExchangeGeometry's max_uses_per_window default


@pytest.mark.parametrize("cps", [16384, SCR * USES, SCR, 8])
def test_a_pass_that_fits_the_window_is_not_refused(cps):
    # 16384 -> 8 chunks -> (8 - 1) // 2 == 3 uses; 131072 rows -> 64 chunks -> 31 uses; the boundary 262144 -> 128 -> 63 uses
    assert R.chunk_budget_violation(cps, SCR, DEPTH, USES) is None


def test_the_first_row_above_the_boundary_names_the_breach_by_every_number():
    assert R.chunk_budget_violation(USES * DEPTH * SCR, SCR, DEPTH, USES) is None          # 262144 rows -> 128 chunks -> 63 uses: fits
    text = R.chunk_budget_violation(USES * DEPTH * SCR + 1, SCR, DEPTH, USES)              # 262145 -> 129 chunks -> 64 uses: refuse
    assert text is not None and "129" in text and "262144" in text
    assert "2048" in text and "64" in text                                                 # every number the plan needs is in the sentence


def test_a_tighter_window_budget_fires_on_the_same_pass():
    text = R.chunk_budget_violation(16384, SCR, DEPTH, 3)                                   # 8 chunks -> 3 uses on a 3-use window: the boundary itself
    assert text is not None and "8" in text
    assert R.chunk_budget_violation(16384, SCR, DEPTH, 4) is None                           # one more use allowed: fits


@pytest.mark.parametrize("cps", [None, 0, -1])
def test_chunking_off_bounds_no_window(cps):
    assert R.chunk_budget_violation(cps, SCR, DEPTH, USES) is None


def test_the_boot_seam_calls_the_check_and_refuses_by_name():
    src = inspect.getsource(fc)
    assert "chunk_budget_violation(" in src                    # the production seam calls it on every construction
    assert "FORMHP-WINDOW-BUDGET" in src                       # and the refusal is a named boot error
    assert "--chunked-prefill-size" in src                     # the sentence tells the operator which knob to turn


def _budget_call_args(src: str) -> str:
    """The arguments of the boot check's call, scoped: ``chunk_budget_violation(`` searched AFTER ``_xgeo = exchange_geometry(``,
    sliced between balanced parens (mutated texts may nest a helper call, the simple first-paren slice would cut inside it)."""
    geo_at = src.index("_xgeo = exchange_geometry(")
    call_at = src.index("chunk_budget_violation(", geo_at)
    assert call_at > geo_at                                    # the check prices the BUILT geometry, so it must sit behind it
    open_at = src.index("(", call_at)
    depth = 0
    for j in range(open_at, len(src)):
        if src[j] == "(":
            depth += 1
        elif src[j] == ")":
            depth -= 1
            if depth == 0:
                return src[open_at:j + 1]                  # inclusive of the closing paren
    raise AssertionError("chunk_budget_violation call is never closed")


def test_the_boot_check_prices_the_built_geometry_not_the_env_helper():
    args = _budget_call_args(inspect.getsource(fc))
    assert "_xgeo.prefill_sub_chunk_rows" in args and "_xgeo.buffer_depth" in args and "_xgeo.max_uses_per_window" in args
    assert "exchange_buffer_depth()" not in args               # the depth AFTER the ring self-test's possible fallback, not the env helper


def test_mixed_chunk_rows_count_into_the_same_pass_and_are_named():
    # without the mixed lines the pass fits; the same cps PLUS the running decode lines in the SAME pass breaches the budget
    assert R.chunk_budget_violation(USES * DEPTH * SCR, SCR, DEPTH, USES, extra_rows=0) is None   # 262144 -> 128 chunks -> 63 uses: fits
    text = R.chunk_budget_violation(USES * DEPTH * SCR, SCR, DEPTH, USES, extra_rows=8)           # 262152 -> 129 chunks -> 64 uses: refuse
    assert text is not None
    assert "+ 8 mixed decode rows" in text and "129" in text                                      # the mixed count is named with its number
    assert "262136" in text                                                                        # the biggest cps that fits: uses * depth * scr minus the mixed rows
    assert R.chunk_budget_violation(USES * DEPTH * SCR, SCR, DEPTH, USES) is None                  # without extra_rows: unchanged behaviour


def test_the_unbounded_note_names_the_biggest_window_that_fits():
    note = R.chunk_budget_unbounded_note(SCR, DEPTH, USES)                                         # chunking off: a BENANNTER Schutz, no abort
    assert str(USES * DEPTH * SCR) in note                                                         # the biggest window: uses * depth * scr rows
    assert f"{USES * DEPTH} chunks of {SCR}" in note
    assert "FORMHP-WINDOW-REFUSED" in note and "n_chunks_budget" in note                           # refused BY NAME at the host's send entry, not by a parked peer


def test_the_mutant_that_reroutes_the_depth_through_the_env_helper_is_caught():
    src = inspect.getsource(fc).replace("_xgeo.buffer_depth", "exchange_buffer_depth()")           # MUTANT: depth back through the env helper
    args = _budget_call_args(src)
    assert "exchange_buffer_depth()" in args and "_xgeo.buffer_depth" not in args                  # the pin's condition flips: (c) bites the mutant
