"""D2a (forward-paketplan-v8-1104 §4, decode-langkontext-1104 §3/§5 H2/H4): switches and the FEATURE-EFFECT line of the QSA indexer.

Switches (rule 14.10.: new features default ON; each one is a bisect lever, never a hidden fallback):

* ``FLLIPER_QSA_INDEXER_NOFILL`` (formhp-mqafill-1104, H4) -- the decode selection's fp32 logits are NOT pre-filled with -inf. In a captured
  decode graph ``max_model_len`` is the page-table width of the graph (the 1M ceiling = 262144 compressed keys), so the fill wrote
  rows x 1 MiB per QSA layer and round (bs6 verify = 48 rows: 48 MiB x 12 layers ~ 0.58 GiB a round) although every reader of that buffer
  is bounded by the row's own length (see :func:`qsa_indexer.QSAIndexer.select_decode_tokens`).
* ``FLLIPER_QSA_INDEXER_ROPE_NOSYNC`` (formhp-idxsync-1104, plan D2a-1 Nebenbefund) -- ``project_qk`` / ``apply_rope`` no longer read
  ``positions.max().item()`` (one device sync per QSA layer in every eager pass) when the shared RoPE cache is a lazy reserve: its fill is
  owned by ``ModelRunner._ensure_rope_cache_for_batch`` (host numbers, once per batch, before the forward), the same guarantee the main
  attention of the layer reads the very same rows with.
* ``FLLIPER_QSA_INDEXER_SPLIT`` (formhp-idxsplit-1104, H2) -- the decode MQA grid is ``rows x split`` CTAs that stride over the row's LIVE
  key groups (bounded by ``context_lens`` inside the kernel), instead of ``rows x ceil(max_pages / sub_pages)`` = rows x 4096 CTAs at the
  1M page-table width where every CTA loaded Q before it found its group empty. ``auto`` (default) = enough CTAs for ~4 waves of the
  card's SMs; an integer pins the split; ``0``/``off`` = the old grid.
  It removes the empty CTAs only: the K loads stay synchronous (no pipelining, same as the old kernel; see the split kernel's
  docstring in mqa.py), so it promises nothing for the per-depth slope.
* ``FLLIPER_QSA_INDEXER_GROUPED`` (formhp-idxgroup-1105, H3) -- the verify rows of one request (qo_indptr: today arange x 8, with
  M6 the ragged RaggedVerifyLayout) share one CTA row: each K tile is read once per request instead of once per row (8x fewer K
  bytes at verify width 8). Head-sum order may differ from the per-row kernel; the coherence gate decides.

FEATURE-EFFECT ``qsa-indexer`` (one line per window, ``flliper.srt.feature_effect``): fed from the FORMHP-DENSECLOCK-FINE medians of the
sampled attention layers (``attn_block.qkv`` = the main-stream q/k/v(+gate) projection the side-stream indexer overlaps; ``attn_block.
indexer_join`` = the part of the indexer NOT hidden behind it). Metric = qkv + indexer_join in us per attention layer (the critical path
up to the attention); target 120 us (plan v8 D2a-2 acceptance: bs6 KURZ 267 -> <= 120); physics 38 us = the qkv+gate BF16 weights
(68 MB) at 1.79 TB/s with the indexer fully hidden on the side stream (a KURZ context; at depth the indexer's K bytes add, see
``physics_src``). The capture-time fields name what the graphs were built with (fill bytes per round skipped, CTAs per layer).
Cost on the scheduler thread: one dict update per FINE line (once per DENSECLOCK window), nothing per round.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, Optional, Tuple

NAME = "qsa-indexer"
#: plan v8 D2a-2 acceptance (qkv segment bs6 KURZ 267 -> <= 120 us)
TARGET_US = 120.0
#: qkv+gate BF16 weights 68 MB / 1.79 TB/s (5090), the indexer hidden behind it on the side stream
PHYSICS_US = 38.0
#: auto split: CTAs per SM the grid aims for (~4 waves of 128-thread CTAs at 2-4 resident per SM)
AUTO_CTAS_PER_SM = 4

_LOCK = threading.Lock()
#: rows of a captured / launched decode MQA -> (fill bytes skipped, CTAs per layer, split)
_CAPTURED: Dict[int, Tuple[int, int, int, int]] = {}
_REGISTERED = {"done": False}


def _env_flag(name: str, default: bool) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- no environ registry (unit stubs): the raw variable
        raw = str(os.environ.get(name, "") or "").strip().lower()
        if not raw:
            return default
        return raw not in ("0", "false", "off", "no")


def nofill_on() -> bool:
    """H4 switch ``FLLIPER_QSA_INDEXER_NOFILL`` (default ON)."""
    return _env_flag("FLLIPER_QSA_INDEXER_NOFILL", True)


def rope_nosync_on() -> bool:
    """D2a-1 Nebenbefund switch ``FLLIPER_QSA_INDEXER_ROPE_NOSYNC`` (default ON)."""
    return _env_flag("FLLIPER_QSA_INDEXER_ROPE_NOSYNC", True)


#: FEATURE-EFFECT ``qsa-idx-ropesync``: device reads (= syncs) of positions.max() by the indexer per eager call, target 0 (physics 0:
#: the host already knows the bound); counters only, one int add per QSA layer and eager pass
NAME_ROPE = "qsa-idx-ropesync"


def _rope_verdict(f, win_s: float) -> Tuple[str, str, str]:
    reads = int(f.counters.get("read", 0))
    skipped = int(f.counters.get("skipped", 0))
    extra = f"reads={reads} skipped={skipped} switch={int(rope_nosync_on())}"
    if reads == 0 and skipped > 0:
        return "OK", "no_device_max_read_in_the_window's_eager_indexer_calls", extra
    if reads == 0:
        return "NO_EFFECT", "no_eager_indexer_call_in_the_window", extra
    return "IMPL_GAP", "eager_indexer_calls_still_read_positions.max()(non-lazy_cache_or_switch_off)", extra


def note_rope_read(skipped: bool) -> None:
    """One eager indexer RoPE call: ``skipped`` = the device read was left out (lazy reserve), else it was paid."""
    try:
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return
        if NAME_ROPE not in getattr(fe, "_FEATURES", {}):
            fe.register(NAME_ROPE, "device_max_reads_per_eager_indexer_call", 0.0, 0.0, cost="one_int_add_per_QSA_layer_and_eager_pass",
                        lower_is_better=True, physics_src="the_runner_holds_the_host_bound(seq_lens_cpu.max)", verdict_fn=_rope_verdict)
        fe.count(NAME_ROPE, "skipped" if skipped else "read")
    except Exception:  # noqa: BLE001 -- an instrument never breaks the caller
        pass


def grouped_on() -> bool:
    """H3 switch ``FLLIPER_QSA_INDEXER_GROUPED`` (formhp-idxgroup-1105, default ON): the verify rows of one request share a CTA row
    of the decode MQA grid, K read once per request. Needs the split grid (``FLLIPER_QSA_INDEXER_SPLIT`` not off)."""
    return _env_flag("FLLIPER_QSA_INDEXER_GROUPED", True)


def split_spec() -> str:
    """H2 switch ``FLLIPER_QSA_INDEXER_SPLIT``: ``auto`` (default) | ``<int >= 1>`` | ``0``/``off`` (the old grid)."""
    try:
        from flliper.srt.environ import envs

        raw = envs.FLLIPER_QSA_INDEXER_SPLIT.get()
    except Exception:  # noqa: BLE001
        raw = os.environ.get("FLLIPER_QSA_INDEXER_SPLIT", "auto")
    return str(raw if raw is not None else "auto").strip().lower() or "auto"


def resolve_split(rows: int, max_groups: int, sm_count: Optional[int]) -> int:
    """CTAs per row of the split grid (0 = the old full-width grid). ``max_groups`` = key groups the page table can hold
    (ceil(max_pages / sub_pages)); the split never exceeds it, so no CTA is ever wholly past the table. Pure host arithmetic on
    capture-time constants: a captured graph bakes the grid, the LIVE lengths only bound each CTA's loop inside the kernel."""
    spec = split_spec()
    if spec in ("0", "off", "false", "no"):
        return 0
    rows = max(1, int(rows))
    max_groups = max(1, int(max_groups))
    if spec == "auto":
        sms = int(sm_count) if sm_count else 170
        split = -(-AUTO_CTAS_PER_SM * sms // rows)
    else:
        try:
            split = int(spec)
        except ValueError:
            split = 0
        if split <= 0:
            return 0
    return max(1, min(split, max_groups))


def note_launch(rows: int, max_model_len: int, filled: bool, ctas_per_layer: int, split: int, group_q: int = 0) -> None:
    """Capture-time / launch-time record per row count (host ints only, no device read). ``group_q`` = the grouped kernel's row
    bucket (H3; 0 = the per-row kernels)."""
    skipped = 0 if filled else int(rows) * int(max_model_len) * 4
    with _LOCK:
        _CAPTURED[int(rows)] = (skipped, int(ctas_per_layer), int(split), int(group_q))


def captured_summary() -> str:
    with _LOCK:
        items = sorted(_CAPTURED.items())
    if not items:
        return "graphs=-"
    return "graphs=" + ",".join(f"r{r}:fill_skip_mib={s / 2**20:.1f}/ctas={c}/split={p}" + (f"/grouped_q={g}" if g else "")
                                for r, (s, c, p, g) in items)


def _verdict(f, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    vals = f.samples.get("metric", [])
    joins = f.samples.get("join", [])
    qkvs = f.samples.get("qkv", [])
    extra = (f"qkv_p50={fe.fmt(fe.pct(qkvs, 0.5))} join_p50={fe.fmt(fe.pct(joins, 0.5))} nofill={int(nofill_on())} "
             f"rope_nosync={int(rope_nosync_on())} split={split_spec()} grouped={int(grouped_on())} {captured_summary()}")
    if not vals:
        return "NO_EFFECT", "no_FINE_sample_in_the_window", extra
    p90 = fe.pct(vals, 0.9)
    if p90 <= TARGET_US:
        return "OK", "p90_qkv+join_at_or_under_120us(mixed_bs:_the_bs6_rows_drive_the_p90)", extra
    # the target (120) sits above the physics (38): a p90 over the target is never AT_PHYSICS
    return "IMPL_GAP", "indexer_not_hidden_behind_qkv(empty_grid/fill/K_reads_per_row)", extra


def register() -> None:
    if _REGISTERED["done"]:
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(NAME, "qkv+indexer_join_us_per_attn_layer", TARGET_US, PHYSICS_US,
                    cost="none_per_round(capture-time_switches;_one_dict_update_per_DENSECLOCK_window)", lower_is_better=True,
                    physics_src="qkv+gate_bf16_68MB/1.79TB/s;_indexer_hidden_on_the_side_stream(KURZ);_depth_adds_K_bytes/BW",
                    verdict_fn=_verdict)
        _REGISTERED["done"] = True
    except Exception:  # noqa: BLE001 -- an instrument never breaks the caller
        pass


def observe_fine(meds: Dict[str, float]) -> None:
    """FORMHP-DENSECLOCK-FINE hook: ``meds`` = '<kind>_<segment>.<name>' -> median us of the window. Takes the attention block's qkv and
    indexer_join pieces (present only when the indexer ran on the side stream inside the captured verify graph)."""
    try:
        qkv = join = None
        for k, v in meds.items():
            if k.endswith("attn_block.qkv"):
                qkv = float(v)
            elif k.endswith("attn_block.indexer_join"):
                join = float(v)
        if qkv is None or join is None:
            return
        from flliper.srt.layers.attention.qsa import beside

        beside.note(qkv, join)  # qwen-v100-1223: which case this start is in
        from flliper.srt import feature_effect as fe

        if not fe.on():
            return
        register()
        fe.observe(NAME, qkv + join)
        fe.observe(NAME, qkv, key="qkv")
        fe.observe(NAME, join, key="join")
    except Exception:  # noqa: BLE001
        pass


def reset_for_tests() -> None:
    with _LOCK:
        _CAPTURED.clear()
    _REGISTERED["done"] = False


__all__ = ["NAME", "nofill_on", "rope_nosync_on", "grouped_on", "split_spec", "resolve_split", "note_launch", "observe_fine", "register",
           "captured_summary"]
