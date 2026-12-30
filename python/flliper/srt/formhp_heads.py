# SPDX-License-Identifier: Apache-2.0
"""Form B host-only vocabulary heads (formhp-u-1025).

WHAT THE LAYOUT SAYS
--------------------
Under ``--formhp`` the attention host (the 5090) owns the dense set, the KV, the drafter and the vocabulary; the two
peers only run expert tiers. "The vocabulary" is three things:

  target ``embed_tokens``   [vocab, hidden] BF16 (RAM-tier lever aside; formhp_dense_quant keeps it BF16)
  target ``lm_head``        [vocab, hidden] BF16 on the host (default since formhp-densebf16-1030: checkpoint precision);
                            FP8 e4m3 + per-row scale under the measurement switch FLLIPER_FORMHP_HEAD_QUANT=fp8 (C2; online
                            quantiser at load, formhp-fp8-1026)
  DFlash2 draft head        NONE of its own: the draft borrows the target ``lm_head`` module (``models/dflash.py``
                            ``DFlash2DraftModel.lm_head`` is pointed at the target's before capture) and the target
                            ``embed_tokens``; its only vocab-sized tensors are the two selector codebooks
                            ``candidate_selector.{predecessor,successor}_codebook`` [vocab, selector_rank] BF16, which the
                            solo placement builds with tp_size=1 on the host and as a meta draft on the shadows.

FULL VOCAB ON THE HOST, NOTHING ON THE PEERS
--------------------------------------------
There is one predicate for it, :func:`vocab_is_unsharded`:

  * Form A / Form B with a role plan installed (``--rank-role host,worker,worker``): the F13 seam
    (``rank_role.form_a_dense_is_unsharded``) already builds the host's vocabulary with ``enable_tp=False`` and a worker
    gets a ``HostOnlyModule`` placeholder (``form_a_construction.skip_on_worker("embed_tokens" / "lm_head")``).
  * Form B WITHOUT a role plan -- the peer-detached TP=1 host world (branch wip/formhp-t-1025) -- has no installed plan, so the
    F13 predicate is False there. ``FLLIPER_FORMHP_HOST_ONLY_HEADS`` (default ON, read only under ``FLLIPER_FORMHP``) makes the
    vocabulary unsharded in that world too, by the same switch the three build sites already read.

Sites that read the predicate: ``Qwen4ExpModel._build_embed_tokens`` and ``Qwen3VLForConditionalGeneration`` (``lm_head``)
build with ``enable_tp=not vocab_is_unsharded()``; ``LogitsProcessor`` sets ``skip_all_gather``; the DFlash worker
(``speculative/dflash_worker_v2.py``) takes its vocab-LOCAL branch (no embed all-reduce, no hidden-state broadcast, no
candidate/greedy all-gather, no selector-sample broadcast).

This module is pure arithmetic + one log line. It never refuses and never gates (VRAM planning figures
are plan targets, soft at runtime).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, Optional

__all__ = [
    "GIB",
    "HeadsBytes",
    "host_only_heads_enabled",
    "vocab_is_unsharded",
    "heads_bytes",
    "even_shard_rows",
    "sharded_rank_bytes",
    "heads_line",
]

logger = logging.getLogger(__name__)

GIB = 1024 ** 3

#: The Qwen3.8-Flash-Next family: vocab 248320, hidden 2560 (target config and DFlash2-incoai draft config agree), selector rank 256
#: (dflash_config.selector_rank of Qwen3.8-Flash-Next-DFlash2-incoai, tensors candidate_selector.*_codebook BF16 [248320, 256]).
DEFAULT_VOCAB = 248320
DEFAULT_HIDDEN = 2560
DEFAULT_SELECTOR_RANK = 256
#: default vocab padding of VocabParallelEmbedding (DEFAULT_VOCAB_PADDING_SIZE)
VOCAB_PADDING = 64


def host_only_heads_enabled() -> bool:
    """``FLLIPER_FORMHP`` and ``FLLIPER_FORMHP_HOST_ONLY_HEADS`` (default ON). False on every classic boot."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP.get()) and bool(envs.FLLIPER_FORMHP_HOST_ONLY_HEADS.get())


def vocab_is_unsharded() -> bool:
    """True when this process's vocabulary modules (target embed_tokens / lm_head) are built full-vocab with tp_size 1.

    Form A's F13 (role plan installed) OR Form B host-only heads. Decided from process state alone (env + installed
    plan), identical on every rank of a group: a shadow rank holding a ``HostOnlyModule`` and the host holding the real
    module must take the same branch, so this never inspects a module."""
    from flliper.srt.rank_role import form_a_dense_is_unsharded

    return bool(form_a_dense_is_unsharded() or host_only_heads_enabled())


@dataclass(frozen=True)
class HeadsBytes:
    """Bytes of the vocabulary tensors on ONE rank (see :func:`heads_bytes`)."""

    vocab: int
    hidden: int
    selector_rank: int
    tp: int
    rows: int  # rows of the padded vocab this rank holds
    embed: int
    lm_head: int
    codebooks: int  # draft selector codebooks (0 when the drafter has none)

    @property
    def target_heads(self) -> int:
        return self.embed + self.lm_head

    @property
    def total(self) -> int:
        return self.embed + self.lm_head + self.codebooks

    def gib(self, field: str = "total") -> float:
        return getattr(self, field) / GIB if field != "total" else self.total / GIB


def even_shard_rows(vocab: int, tp: int, padding: int = VOCAB_PADDING) -> int:
    """Rows one rank holds in the classic EVEN vocab split (``VocabParallelEmbedding``: padded to
    ``lcm(padding, tp)`` when tp > 1 under a plan, ``tp_vocab_ratios`` never ratio-weights the vocab by default)."""
    pad = math.lcm(int(padding), int(tp)) if tp > 1 else int(padding)
    padded = -(-int(vocab) // pad) * pad
    return padded // int(tp)


def heads_bytes(
    *,
    vocab: int = DEFAULT_VOCAB,
    hidden: int = DEFAULT_HIDDEN,
    head_precision: str = "bf16",  # formhp-densebf16-1030: the checkpoint's BF16 lm_head is the default
    selector_rank: int = DEFAULT_SELECTOR_RANK,
    tp: int = 1,
    drafter: str = "dflash2",
) -> HeadsBytes:
    """Bytes of embed_tokens + lm_head (+ the DFlash2 selector codebooks) one rank holds when the vocabulary is split ``tp``
    ways. ``tp=1`` is the host-only layout. embed_tokens is BF16 (2 B); the lm_head is BF16 (``head_precision='bf16'``) or
    per-channel FP8 E4M3 (1 B per weight + one fp32 scale per row). The codebooks are two BF16 [vocab, selector_rank]
    tables of the DFlash2 draft (0 for the mtp drafter, which has none)."""
    if head_precision not in ("fp8", "bf16", "int8g32"):
        raise ValueError(f"head_precision {head_precision!r} is not 'fp8', 'bf16' or 'int8g32'")
    rows = even_shard_rows(vocab, tp)
    embed = rows * hidden * 2
    if head_precision == "bf16":
        lm_head = rows * hidden * 2
    elif head_precision == "int8g32":
        # formhp-int8g32-1030: int8 codes + one bf16 scale per 32 weights (Marlin W8A16; measurement switch)
        lm_head = rows * hidden + rows * (hidden // 32) * 2
    else:
        lm_head = rows * hidden + rows * 4
    codebooks = 2 * rows * selector_rank * 2 if drafter == "dflash2" else 0
    return HeadsBytes(int(vocab), int(hidden), int(selector_rank), int(tp), rows, embed, lm_head, codebooks)


def sharded_rank_bytes(num_ranks: int, **kw) -> HeadsBytes:
    """What each rank would hold if the vocabulary were split evenly over ``num_ranks`` (the layout Form B does NOT use;
    kept as the counterfactual the plan prints next to the host-only numbers)."""
    return heads_bytes(tp=int(num_ranks), **kw)


def _module_rows_bytes(mod) -> Optional[Dict[str, int]]:
    """{'tp','rows','bytes'} of a built vocab module, None for a placeholder / missing module."""
    hb = getattr(mod, "_embed_host", None)
    if hb is not None:  # formhp-embedhost-1102: the table lives in pinned host RAM; the card holds a one-row placeholder
        return {"tp": int(getattr(mod, "tp_size", 1)), "rows": int(hb.shape[0]), "bytes": 0,
                "host_bytes": int(hb.numel()) * int(hb.element_size())}
    try:  # 05.11.: an MTP draft built under embed_from_target() holds a placeholder whose .weight raises MtpEmbedNotShared until
        # set_embed_and_head_modules shares the target module in -- a placeholder is "None" here (docstring), never a boot death
        w = getattr(mod, "weight", None)
    except Exception:  # noqa: BLE001 -- an instrument line never breaks a boot
        return None
    if w is None:
        return None
    try:
        nbytes = int(w.numel()) * int(w.element_size())
    except Exception:  # noqa: BLE001 -- meta/odd tensors: report rows only
        nbytes = 0
    rows = int(w.shape[0])
    n_k = getattr(mod, "_formhp_int8g32_n_k", None)
    if n_k is not None:
        # formhp-int8g32-1030: a Marlin-packed head is int32 [K/16, 4N] + bf16 scales [K/32, N]: logical rows N, both tensors
        rows = int(n_k[0])
        s = getattr(mod, "weight_scale", None)
        nbytes += int(s.numel()) * int(s.element_size()) if s is not None else 0
    return {"tp": int(getattr(mod, "tp_size", 1)), "rows": rows, "bytes": nbytes}


def heads_line(model_runner) -> str:
    """The one ``FORMHP-HEADS`` line of a rank: what vocabulary modules this process actually holds. Pure read of the built
    model (no collective, no device sync beyond ``numel``)."""
    model = getattr(model_runner, "model", None)
    role = "draft" if getattr(model_runner, "is_draft_worker", False) else (
        "worker" if getattr(model_runner, "is_form_a_worker", False) else "host")
    inner = getattr(model, "model", model)
    parts, total = {}, 0
    for name, mod in (("embed_tokens", getattr(inner, "embed_tokens", None)),
                      ("lm_head", getattr(model, "lm_head", None))):
        info = _module_rows_bytes(mod) if mod is not None else None
        # formhp-embedhost-1102 follow-up (triage 1105): a host-resident table shows its pinned host RAM on the line too --
        # bytes=0 alone reads like "no table"; total_bytes stays the CARD bytes
        parts[name] = ((f"tp={info['tp']} rows={info['rows']} bytes={info['bytes']}"
                        + (f" host_bytes={info['host_bytes']}" if info.get("host_bytes") else "")) if info else "absent bytes=0")
        total += info["bytes"] if info else 0
    return (f"FORMHP-HEADS host_only={int(host_only_heads_enabled())} unsharded={int(vocab_is_unsharded())} role={role} "
            f"tp_rank={getattr(model_runner, 'tp_rank', 0)} embed_tokens[{parts['embed_tokens']}] lm_head[{parts['lm_head']}] "
            f"total_bytes={total} ({total / GIB:.3f} GiB)")


def log_heads_line(model_runner) -> Optional[str]:
    """``ModelRunner.initialize`` seam (after the model is built): log the line once per runner. No-op unless ``--formhp``."""
    if not _formhp_on():
        return None
    line = heads_line(model_runner)
    logger.info(line)
    return line


def _formhp_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP.get())
