# SPDX-License-Identifier: Apache-2.0
"""formhp-qsa-prefilltile-1201 (454): the grid and the workspace of the QSA indexer's PREFILL selection, derived from the card it runs on.

What was wrong.
``qsa_indexer.select_prefill_tokens`` scores every query row against every compressed key of its prefix
(fp32 logits [rows, keys], one key per ``compress_ratio`` tokens) and tiles the ROWS so that one launch's logits fit a FIXED workspace: 128 MiB in
the import of 23.10. (``_QSA_PREFILL_LOGITS_BUDGET_BYTES``), 64 MiB on a PF2b stage card ((95), ``FLLIPER_FORMHP_PF2B_STAGE_CTX_MIB``). The MQA
kernel has ONE thread block per ``block_q`` (= 128 // heads = 16) rows, and that block walks ALL keys serially. At 1M tokens a row is 1 MiB of
logits: a launch carries 128 (64) rows = 8 (4) thread blocks on a card of 170 SMs -- the launch's time grows with the keys, the number of launches
grows with the keys, the card stands nearly idle:

* normal path Z1E80, per round of ~15k rows (FORMHP-PREFILLCLOCK): wall 3178 -> 14 162 ms from depth 0 to 1M, of it ``qsa_card``
  22 -> 10 660 ms (``moe_card`` 1736-2007 flat); fit 1.03 P + 0.00977 P^2 ms (P = depth in 1000 tokens) -- the square is 9.6 of 10.7 s;
* PF2b 524k on the device (Z1E82, stage workspace 32 | 64 | 128 | 256 | 512 MiB): a 3080 computes 321-355 | 258-279 | 230-247 | 208-232 |
  206-226 ms a block -- the depth share halves with every doubling of the tile; 1M: 451-467 ms a block at 64 MiB, 235-247 at 512;
* the kernel alone on the 5090 (bench_qsa_prefill_tiling_1201.py, 2048 rows x 250 000 keys): 16 launches x 7.47 ms = 117.3 ms a block and layer
  (MQA 6.98 of the 7.47; fill / div / mask / top-k 0.5 together); all 2048 rows in ONE launch 13.6 ms.

What this module decides (host ints only, no device read after the first call per card):

* GRID (:func:`resolve_prefill_split`): the launch's thread blocks are ``row groups x split`` -- ``split`` thread blocks share a row group's key
  range in strides of whole 64-key tiles, the same tiles, GEMM, ReLU, head sum and write as before (the logits are bit-identical: the bench's
  ``same=True`` in every case). ``auto`` = as many as fill the card ``CTAS_PER_SM`` times (the card's own SM count), never more than there are
  tiles. Measured, same bench: 12.5 ms a block at 128 MiB (was 117.3), 11.6 at 64 MiB (was 227.8); the memory floor of the formulation (K read
  once per row group at the card's peak bandwidth) is 4.6 ms.
* WORKSPACE (:func:`logits_budget_bytes`): one ``CARD_SHARE``-th of the card's memory, rounded down to a power of two (64 MiB on a 16-32 GiB
  card, 32 on 8 GiB, 128 on 48 GiB) -- no figure of one rig. With the split grid the block time is flat in the workspace (1M on the 5090:
  11.6-14.0 ms from 64 MiB to 2 GiB), so the workspace is only what one launch's fixed cost (~0.3 ms) is worth; it is also what the pool price
  of a prefill pass carries (``formhp_pfpool.qsa_logits_bytes`` reads the same function) and what a PF2b stage carves its context block from
  (``formhp_pfpool.stage_ctx_bytes``, ``auto``).

Switches (the derived values are the default; a number is the emergency brake, not the design):
  ``FLLIPER_QSA_PREFILL_SPLIT``        ``auto`` | ``<int >= 1>`` | ``0`` / ``off`` (the row-only grid of before)
  ``FLLIPER_FORMHP_PF2B_QSA_SPLIT``    the same, read first: a ``FLLIPER_FORMHP_PF2B_*`` name reaches every rank through the PF2b switch file
                                       without a boot (formhp_pf2b_switches) -- for A/B on the running server
  ``FLLIPER_QSA_PREFILL_LOGITS_MIB``   ``auto`` | ``<MiB>``

Fremdprojekte: SGLang 82e7cdcff9 (the parent of the import) carries no QSA prefill indexer (the file came with the import); the split grid is the
form of this repo's own decode kernel (``mqa._tilelang_qsa_mqa_decode_split_kernel``, formhp-idxsplit-1104), taken over; the model vendor's
``ops.qsa.qsa_select_paged_tokens`` (wheel) runs on the V100 stage (formhp_pf2b_compute_1cat) over that stage's page tables and is nearly flat in
the depth there (55-73 -> 88-96 ms a block and layer from 0 to 1M) -- not taken here: the Form B pool hands packed keys, and whether the wheel
carries the kernel for sm_86 / sm_120 is not checked."""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-QSA-PREFILL-TILE"
SPLIT_ENV = "FLLIPER_QSA_PREFILL_SPLIT"
SPLIT_LIVE_ENV = "FLLIPER_FORMHP_PF2B_QSA_SPLIT"
LOGITS_ENV = "FLLIPER_QSA_PREFILL_LOGITS_MIB"
#: keys of one tile of the MQA kernels (``block_n``)
TILE_KEYS = 64
#: thread blocks per SM of an ``auto`` grid. Measured on the 5090 (170 SMs), 250 000 keys: 1 / 2 / 4 per SM = 15.9 / 11.6 / 12.0 ms a block at 64 MiB,
#: 17.1 / 14.5 / 12.5 at 128 MiB, 18.0 / 15.2 / 14.0 at 256 MiB -- the same figure as the decode grid's (indexer_effect.AUTO_CTAS_PER_SM)
CTAS_PER_SM = 4
#: the workspace is this share of the card's memory (rounded down to a power of two)
CARD_SHARE = 256
#: never below this (one row group of 16 rows at 250 000 keys is 16 MiB)
MIN_BYTES = 16 << 20
#: without a CUDA device (the torch reference path, unit tests): the figure of the import
NO_CARD_BYTES = 128 << 20
#: SM count assumed when the device does not say (the resolver's default, as indexer_effect.resolve_split)
NO_CARD_SMS = 170

_CARD: Dict[str, Tuple[int, int]] = {}
_SAID: Dict[str, bool] = {}
STATS: Dict[str, int] = {"launches": 0, "split_launches": 0, "split_max": 0, "ctas_max": 0}


def _spec(*names: str) -> str:
    for n in names:
        raw = os.environ.get(n)
        if raw is not None and str(raw).strip():
            return str(raw).strip().lower()
    return "auto"


def split_spec() -> str:
    """``auto`` | ``<int>`` | ``0`` / ``off`` -- the live name first (PF2b switch file), then the boot name."""
    return _spec(SPLIT_LIVE_ENV, SPLIT_ENV)


def logits_spec() -> str:
    return _spec(LOGITS_ENV)


def card_facts(device=None) -> Tuple[int, int]:
    """(SM count, total bytes) of ``device`` (default: the current CUDA device), read once per card; (0, 0) without one."""
    key = str(device) if device is not None else "current"
    got = _CARD.get(key)
    if got is not None:
        return got
    facts = (0, 0)
    try:
        import torch

        if torch.cuda.is_available():
            dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
            if dev.type == "cuda":
                p = torch.cuda.get_device_properties(dev)
                facts = (int(p.multi_processor_count), int(p.total_memory))
    except Exception:  # noqa: BLE001 -- no device properties: the no-card figures
        facts = (0, 0)
    _CARD[key] = facts
    return facts


def resolve_prefill_split(row_groups: int, keys: int, sm_count: Optional[int], spec: Optional[str] = None) -> int:
    """Thread blocks per row group of the prefill MQA grid; 1 = the row-only grid. Never more than the key range has tiles."""
    spec = split_spec() if spec is None else str(spec).strip().lower()
    if spec in ("0", "off", "false", "no", "1"):
        return 1
    tiles = max(1, -(-int(keys) // TILE_KEYS))
    groups = max(1, int(row_groups))
    if spec == "auto":
        sms = int(sm_count) if sm_count else NO_CARD_SMS
        split = -(-CTAS_PER_SM * sms // groups)
    else:
        try:
            split = int(spec)
        except ValueError:
            split = 1
    return max(1, min(int(split), tiles))


def auto_logits_bytes(total_bytes: int) -> int:
    """One ``CARD_SHARE``-th of the card, rounded down to a power of two, never below ``MIN_BYTES``; ``NO_CARD_BYTES`` without a card."""
    total = int(total_bytes)
    if total <= 0:
        return NO_CARD_BYTES
    share = max(MIN_BYTES, total // CARD_SHARE)
    return 1 << (share.bit_length() - 1)


def logits_budget_bytes(device=None, spec: Optional[str] = None) -> int:
    """The fp32 logits workspace of ONE prefill launch on ``device``: the switch's MiB, else the card's share."""
    spec = logits_spec() if spec is None else str(spec).strip().lower()
    if spec != "auto":
        try:
            mib = float(spec)
        except ValueError:
            mib = 0.0
        if mib > 0:
            return int(mib * 2**20)
    return auto_logits_bytes(card_facts(device)[1])


def note_launch(device, row_groups: int, keys: int, split: int) -> None:
    """Counters + ONE line per card and process at its first split launch (host ints; never raises)."""
    try:
        STATS["launches"] += 1
        if int(split) > 1:
            STATS["split_launches"] += 1
            STATS["split_max"] = max(STATS["split_max"], int(split))
            STATS["ctas_max"] = max(STATS["ctas_max"], int(split) * int(row_groups))
            key = str(device)
            if not _SAID.get(key):
                _SAID[key] = True
                sms, total = card_facts(device)
                logger.info("%s card=%s sms=%d total_mib=%d: prefill MQA on a grid of %d row group(s) x split %d = %d thread blocks over %d keys (%s=%s: "
                            "%d per SM, never more than the %d tiles) -- the row-only grid had %d; workspace of one launch %d MiB (%s=%s: the card / %d, "
                            "a power of two); bit-identical logits (formhp-qsa-prefilltile-1201)", MARK, key, sms, total >> 20, int(row_groups), int(split),
                            int(row_groups) * int(split), int(keys), SPLIT_ENV, split_spec(), CTAS_PER_SM, -(-int(keys) // TILE_KEYS), int(row_groups),
                            logits_budget_bytes(device) >> 20, LOGITS_ENV, logits_spec(), CARD_SHARE)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def reset_for_tests() -> None:
    _CARD.clear()
    _SAID.clear()
    STATS.update(launches=0, split_launches=0, split_max=0, ctas_max=0)
