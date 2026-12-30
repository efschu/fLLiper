# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HC-MIX transient (formhp-dense-1026, formb22 OOM 26.10.): what one hyper-connection MIX allocates per row, the row-block size
that bounds it, and the MiB the Form B plan books for it. Pure python (no torch): ``GatedResidual`` (layers/hyperconnection.py) executes the
sequence below, ``formhp_plan.hc_mix_transient_mib`` books its peak, and the test measures the executed sequence against both.

The incident. formb22 died on the 5090 inside ``GatedResidual.mix`` (the quantized path), a PREFILL chunk of 16k rows asking 260 MiB with 49 MiB
free. The unfused chain materialised, on top of the normed hyper stream it already holds (``hyper_input_normed``, kept for the combine):

    down [R, L] | up [R, hc*H] | sigmoid(up) [R, hc*H] | w * normed [R, hc*H] | mean [R, H]   (L = hc_lowrank 320, hc 4, H 2560, bf16)
    = 640 + 3 x 20480 + 5120 = 67200 B per row = 1050 MiB at 16384 rows (the peak: up, sigmoid and the product are alive together)

and nothing in the plan books it as such: the prefill-chunk growth post is a slope fitted on formb20's <= 4096-row chunks.

The fix is to not allocate it. Every op of the chain is row-wise, so the mix runs in ROW BLOCKS whose transient peak stays under a budget
(``FLLIPER_FORMHP_HC_MIX_BLOCK_MIB``, default 32 MiB; 0 = one block), frees each intermediate as soon as its consumer ran, and does the sigmoid and the
gate multiply in place (same arithmetic, same rounding: an in-place op writes the value the out-of-place op returns). One block's peak is then the
largest of three stages (bytes per row, bf16, e4m3 activations for the W8A8 lane the rows > 16 take):

    down_linear : q_down [hc*H] (1 B) + per-token scale (4 B) + down [L]                              = 10240 + 4 + 640  = 10884
    up_linear   : w [L] + q_up [L] (1 B) + scale (4 B) + up [hc*H]                                    =  640 + 320 + 4 + 20480 = 21444
    gate_mix    : up -> sigmoid -> * normed, all in the up buffer [hc*H]; the mean goes straight into the output rows = 20480

so ~21 KB per row: 32 MiB at 1565 rows -- independent of the chunk. Blocks are an even split (sizes differ by at most one row), so no block falls
into the <= 16-row W8A16 lane the unblocked chain never used for those rows: the blocked result is bit-identical to the unblocked one.

The booking is ``peak_per_row x`` the largest executed block (``transient_mib``); with blocking off it is the same formula at ``rows`` = the chunk.

Fremdprojekte: none adopted -- row-blocking a pointwise chain is standard practice (sglang / vLLM chunk their prefill for the same reason); nothing
to take.
"""

from __future__ import annotations

from typing import List, Tuple

__all__ = [
    "PLE_SHORT_CONV_STATE_COLS", "PLE_SHORT_CONV_STATE_BUFFERS", "PLE_SHORT_CONV_INDEX_BYTES_PER_ROW", "ple_short_conv_peak_bytes_per_row", "ple_short_conv_transient_mib", "ple_short_conv_legacy_mib", "ple_short_conv_note",
    "STAGES", "stage_bytes_per_row", "peak_bytes_per_row", "legacy_peak_bytes_per_row", "block_rows", "block_sizes", "transient_mib",
    "legacy_transient_mib", "MIN_BLOCK_ROWS", "DEFAULT_BLOCK_MIB", "booking_note",
]

_MIB = 1024 * 1024
#: a block never goes below this (the W8A8 lane starts above 16 rows; a block this size keeps the cutlass tile busy)
MIN_BLOCK_ROWS = 64
#: transient budget of one block, MiB (``FLLIPER_FORMHP_HC_MIX_BLOCK_MIB`` overrides; 0 = unblocked)
DEFAULT_BLOCK_MIB = 32

#: the three stages of one block, in execution order
STAGES: Tuple[str, ...] = ("down_linear", "up_linear", "gate_mix")


def stage_bytes_per_row(hc: int, hidden: int, lowrank: int, act_bytes: int = 2) -> dict:
    k = int(hc) * int(hidden)
    a = int(act_bytes)
    return {
        "down_linear": k * 1 + 4 + int(lowrank) * a,
        "up_linear": int(lowrank) * a + int(lowrank) * 1 + 4 + k * a,
        "gate_mix": k * a,
    }


def peak_bytes_per_row(hc: int = 4, hidden: int = 2560, lowrank: int = 320, act_bytes: int = 2) -> int:
    return max(stage_bytes_per_row(hc, hidden, lowrank, act_bytes).values())


def legacy_peak_bytes_per_row(hc: int = 4, hidden: int = 2560, lowrank: int = 320, act_bytes: int = 2) -> int:
    """The unblocked, nothing-freed chain that died on formb22: down + up + sigmoid + product + mean alive at the mean."""
    k = int(hc) * int(hidden)
    a = int(act_bytes)
    return int(lowrank) * a + 3 * k * a + int(hidden) * a


def block_rows(rows: int, budget_mib: int = DEFAULT_BLOCK_MIB, hc: int = 4, hidden: int = 2560, lowrank: int = 320, act_bytes: int = 2) -> int:
    """Rows of one block for a mix of ``rows`` rows: ``rows`` itself when the budget is 0 or the rows fit; else the budget's worth of rows, at least
    ``MIN_BLOCK_ROWS``."""
    rows = int(rows)
    if budget_mib <= 0 or rows <= 0:
        return rows
    per_row = peak_bytes_per_row(hc, hidden, lowrank, act_bytes)
    return min(rows, max(MIN_BLOCK_ROWS, int(budget_mib) * _MIB // per_row))


def block_sizes(rows: int, block: int) -> List[int]:
    """Even split of ``rows`` into ceil(rows / block) blocks (sizes differ by at most one, larger first)."""
    rows, block = int(rows), max(1, int(block))
    n = -(-rows // block)
    base, extra = divmod(rows, n) if n else (0, 0)
    return [base + (1 if i < extra else 0) for i in range(n)]


def transient_mib(rows: int, budget_mib: int = DEFAULT_BLOCK_MIB, hc: int = 4, hidden: int = 2560, lowrank: int = 320, act_bytes: int = 2) -> float:
    """MiB booked for the mix of a prefill chunk of ``rows`` rows (the peak of the executed block sequence)."""
    blk = block_rows(rows, budget_mib, hc, hidden, lowrank, act_bytes)
    largest = max(block_sizes(rows, blk)) if int(rows) > 0 else 0
    return peak_bytes_per_row(hc, hidden, lowrank, act_bytes) * largest / _MIB


def legacy_transient_mib(rows: int, hc: int = 4, hidden: int = 2560, lowrank: int = 320, act_bytes: int = 2) -> float:
    return legacy_peak_bytes_per_row(hc, hidden, lowrank, act_bytes) * int(rows) / _MIB


def booking_note(rows: int, budget_mib: int = DEFAULT_BLOCK_MIB, hc: int = 4, hidden: int = 2560, lowrank: int = 320, act_bytes: int = 2) -> str:
    blk = block_rows(rows, budget_mib, hc, hidden, lowrank, act_bytes)
    return (
        f"FORMHP-HC-MIX booked {transient_mib(rows, budget_mib, hc, hidden, lowrank, act_bytes):.1f} MiB on the host card: mix transient of a "
        f"{int(rows)}-row prefill chunk = {peak_bytes_per_row(hc, hidden, lowrank, act_bytes)} B/row x {blk} rows per block "
        f"({len(block_sizes(rows, blk))} block(s), budget {int(budget_mib)} MiB; the unblocked chain that died on formb22 would peak at "
        f"{legacy_transient_mib(rows, hc, hidden, lowrank, act_bytes):.0f} MiB)"
    )


# ----------------------------------------------------------------------------------------------------------------------------
# the PLE short conv of a prefill chunk (formb25 OOM 26.10.: ``F.conv1d`` in ``Qwen4ExpPLELayer._short_conv`` asked 140 MiB)
# ----------------------------------------------------------------------------------------------------------------------------
#: formhp-hcpeak-1028: int64 index vectors per row alive at the peak beside the copies (measured on the CPU harness: 25 B/row packed --
#: ``tok_seg`` + ``tok_seg + offs`` at the ``index_select`` --, 17 B/row padded -- the advanced-index gather); booked as four int64
PLE_SHORT_CONV_INDEX_BYTES_PER_ROW = 32


def ple_short_conv_peak_bytes_per_row(hc: int = 4, hidden: int = 2560, act_bytes: int = 2) -> int:
    """Bytes per row of the extend path's peak: THREE ``[rows, hc*hidden]`` copies alive + the index vectors.

    formhp-hcpeak-1028 (review r_qh6 hint 2 on 442c2d1a7): the input ``x`` (``gated_value_normed`` of
    ``Qwen4ExpPLELayer.forward``) is held by the caller's frame for the whole call -- a ``del x`` inside ``_short_conv`` frees
    nothing -- and it is a [rows, C] buffer of its own, not a view. Counted per path (models/qwen4_exp.py):

    * packed (bs > 1, ``_ple_short_conv_packed``): at ``F.conv1d`` x + ``packed`` [C, rows + bs*S] + ``out`` [1, C, rows + bs*S];
      after ``del packed`` at the ``index_select`` x + ``out`` + ``rows_out`` [rows, C]; the SiLU runs in place;
    * padded, one request (``padded_seq`` is ``x.unsqueeze(0)``, a view): at ``F.conv1d`` x + ``conv_input`` [1, C, S + rows] +
      ``conv_output``; after ``del conv_input`` at the gather x + ``conv_output`` + ``rows_out``; the SiLU runs in place.

    Two of them are allocated by the conv, the third is its input; the booking used to count only the two (2 x [rows, C]).

    formhp-plepeak-1028 (FLLIPER_FORMHP_PLE_LOWPEAK, default ON): the same three copies are now the WHOLE PLE layer's peak.
    ``Qwen4ExpPLELayer._forward_lowpeak`` hands x over to the conv, which releases it right after building its input, and frees
    every other intermediate after its last read; at the conv the caller's ``gated_value`` takes x's place (gated_value + conv
    in + conv out, then gated_value + conv out + rows_out; the sum is added into gated_value). MEASURED on the CPU harness
    (test_ple_layer_lowpeak_1028.py, LivePeak over the whole forward): 3.00-3.02 x [rows, C] at 4096 / 16384 rows, one request and
    packed (60.0-60.3 KiB per row) vs 9.50 (190.0 KiB per row: key, value, embeddings, both normed operands, gated_value, x, the
    conv output, the sum, its zeros_like and the where result) for the forward before. With the switch OFF the layer peaks at
    9.5 copies and this booking covers only the conv, as before."""
    return 3 * int(hc) * int(hidden) * int(act_bytes) + PLE_SHORT_CONV_INDEX_BYTES_PER_ROW


def ple_short_conv_legacy_bytes_per_row(hc: int = 4, hidden: int = 2560, act_bytes: int = 2) -> int:
    """The chain that died: padded_seq, conv_input, conv_output, the gathered rows and the silu result all alive at the return (``x`` not
    counted -- the incident's own count, kept as the comparison)."""
    return 5 * int(hc) * int(hidden) * int(act_bytes)


#: columns of the conv window = (kernel 4 - 1) x n-gram dilation 3; six ``[C, window]`` buffers ride along (the state copy and its cast, the extra
#: columns of conv_input, the gathered next state, its cast, the track snapshot): ~1.05 MiB per request at C = 10240
PLE_SHORT_CONV_STATE_COLS = 9
PLE_SHORT_CONV_STATE_BUFFERS = 6


def ple_short_conv_transient_mib(rows: int, hc: int = 4, hidden: int = 2560, act_bytes: int = 2, requests: int = 1) -> float:
    """MiB booked for the short conv of a ``rows``-row prefill chunk (one request: padded rows = rows; several requests pad to the longest one
    and are NOT bounded by this -- named in the plan note) = 3 x [rows, C] (x + the conv's two) + index vectors + the window buffers of each
    request."""
    channels = int(hc) * int(hidden)
    window = PLE_SHORT_CONV_STATE_BUFFERS * channels * PLE_SHORT_CONV_STATE_COLS * int(act_bytes) * int(requests)
    return (ple_short_conv_peak_bytes_per_row(hc, hidden, act_bytes) * int(rows) + window) / _MIB


def ple_short_conv_legacy_mib(rows: int, hc: int = 4, hidden: int = 2560, act_bytes: int = 2) -> float:
    return ple_short_conv_legacy_bytes_per_row(hc, hidden, act_bytes) * int(rows) / _MIB


def ple_short_conv_note(rows: int, hc: int = 4, hidden: int = 2560, act_bytes: int = 2) -> str:
    return (
        f"FORMHP-PLE-CONV booked {ple_short_conv_transient_mib(rows, hc, hidden, act_bytes):.1f} MiB on the host card: short-conv transient of a "
        f"{int(rows)}-row prefill chunk = 3 x [rows, {int(hc) * int(hidden)}] bf16 (gated_value + conv in/out = the whole PLE layer's peak "
        "with FLLIPER_FORMHP_PLE_LOWPEAK, measured 3.00-3.02; the layer before held 9.5) + index = "
        f"{ple_short_conv_peak_bytes_per_row(hc, hidden, act_bytes)} B/row "
        f"(the chain that died on formb25 held 5 copies = {ple_short_conv_legacy_mib(rows, hc, hidden, act_bytes):.0f} MiB; the runtime post's "
        "chunk-growth slope was fitted with that chain: 0.0999 MiB/row vs its 0.0977 MiB/row -- the slope can fall by up to that once a boot measured the fix)"
    )
