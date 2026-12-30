# SPDX-License-Identifier: Apache-2.0
"""FORMHP-EMBED-HOST: the target's ``embed_tokens`` table lives in pinned host RAM, not on the 5090 (formhp-embedhost-1102).

WHY. The embedding is a pure row gather -- 6 to 48 rows a decode round (5 KiB each), a prefill chunk's rows once -- and its 248320 x 2560
BF16 table is 1.184 GiB of the host card. 230t (boot_..._bea70cc895_1101_232317.D.log): every GiB of VRAM the host gives back to the expert
arena is worth ~11 to 18 ms of the 105 ms bs6 decode round (cold lookups fall by 150 to 250 per GiB, 74 us each on the CPU tier), and
FORMHP-PLAN books ``embed_head_gib = 2.368`` (embed_tokens + lm_head) on the host. The lm_head is READ every round (bandwidth), the embedding is
not: it belongs in host RAM.

WHAT. Same BF16 bytes as the checkpoint (no requantising), another place. After the build the module's ``weight`` is a one-row
placeholder on the card and the real table is ``module._embed_host`` (pinned CPU memory); the module's own ``weight_loader`` fills THAT table
(tp 1: ``param[:n].copy_(loaded)``), so nothing is ever resident on the card, not even while loading. formhp-embedoffcard-1104: and the module is BUILT on meta
(:func:`build_scope`) -- before, the build cut the table on the card and :func:`install` freed it into a live tag pool that never returned it. The gather is a Triton kernel that reads
the rows straight out of the pinned table over the uplink (UVA: the pinned pointer is a device pointer) and writes the [n, hidden] output on the
card -- no host sync, no staging copy, a plain kernel node, hence CUDA-graph capturable (the decode / verify / draft graphs and the prefill body
call ``embed_tokens`` inside the capture). The DFlash drafter calls the same module (``target_model.get_input_embeddings()``), so both paths
use the one table.

EXACT. Every output row is the table row, bit for bit (a load and a store of the same bf16 words); ``F.embedding`` is a gather too. An id outside
the table writes zeros here (``F.embedding`` would assert); the module's own ``maybe_detect_oob`` runs before the method, as before.

COST. Decode: 48 rows x 5 KiB = 240 KB over the uplink, ~10 us. Prefill: 16384 rows = 80 MB ~ 3 ms against a chunk of ~1.8 s; it queues
behind a cold copy on the shared uplink at worst. Host RAM +1.184 GiB pinned (the rule 06.10: host RAM is never a refusal).

PLAN. ``formhp_construct._measure_posts`` takes the embedding out of ``embed_head_gib`` through :func:`plan_decide` -- the SAME decision function
(:func:`decide`) the build seam runs on the module's facts, here on the checkpoint header's (one BF16 ``embed_tokens.weight`` and no other tensor
of that prefix, a separate lm_head, a DFLASH or no speculative worker, switch on); the elastic expert arena then books the freed ~9.6 slots by
itself. The plan's decision is recorded and the build seam FOLLOWS it: plan said off -> nothing moves; plan said on and the runtime cannot move
the table (or the install raises) -> :func:`_abort`.

SELFTEST. ``HostEmbeddingMethod.process_weights_after_loading`` (the loader calls it for every module that has a quant method, weights loaded, eager;
the first eager gather does it once more if a loader skipped it) gathers 256 ids against the CPU reference on the real kernel path
(``FORMHP-EMBED-HOST selftest``). A FAILED test, like every plan/runtime mismatch, is a HARD STOP with a clear message (:func:`_abort`): the plan
booked the table as 0 on the card before the load, so putting it back would run the card ~9.6 expert slots over its plan (an OOM at the arena or a
boot parked at the hard line) -- and at load time there is no arena yet to shrink by the table's bytes. A one-shot marker file makes the NEXT boot's
plan and runtime agree (switch off for that boot, consumed, named), so Docker's restart comes up clean; the boot after tries again.

SPECULATIVE WORKERS. DFLASH (Form B) reads the embedding through the module. NEXTN / EAGLE share the target's MODULES when the draft is built
without vocab tables (fnFL2 H1b, the Form B MTP drafter) and then read the host table through the module as well (formhp-mtp-embedhost-1105);
EAGLE3, a hot-token map, the draft-KV producer and a solo rank over a sharded vocabulary share the WEIGHT (``get_embed_and_head()``): the
table then stays resident (``speculative_ok``), and ``Qwen3_5ForCausalLM.get_embed_and_head`` refuses by name when it meets a host table anyway.

Switch ``FLLIPER_FORMHP_EMBED_HOST`` (default ON; 0 = the embedding stays resident on the card as before).
Fremdprojekte: vLLM ``--cpu-offload-gb`` (UVA offload: the weight stays in pinned CPU memory and kernels read it through the unified address
space) and SGLang's ``--cpu-offload-gb`` offload whole layer tensors and copy them back per forward -- not graph friendly for one table and not
a row gather; the idea (pinned table + UVA pointer in a kernel) is theirs, the row-gather kernel and the load-into-host path are ours.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import contextlib
import dataclasses
import json
import logging
import os
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn import Parameter

logger = logging.getLogger(__name__)

MARK = "FORMHP-EMBED-HOST"
#: ids checked against the CPU reference by the post-load self-test
SELFTEST_IDS = 256
#: GiB of one expert slot of the plan (512 experts x 48 layers x 2.6367 MiB: formhp_plan geometry), for the delta line
SLOT_GIB = 0.12360


_ON: Optional[bool] = None  # decided once per process
_MARKER_SEEN: Dict[str, Any] = {"info": None}  # the marker this process saw and honoured (the build seam consumes a one-shot one)
#: bumped when the eligibility facts / rules change: a persistent ("mismatch") marker of another revision is stale
CODE_REV = "v4"


def marker_path() -> str:
    return str(os.environ.get("FLLIPER_FORMHP_EMBED_HOST_MARKER", "") or "/var/lib/htsglang/evidence/formhp-embed-host-off.json")


def _fingerprint() -> str:
    """What a persistent marker is valid for: this code revision and the boot's speculative worker / switch values. A change of any of them (a code
    fix, another worker, another switch) makes the marker stale -- the plan tries again."""
    try:
        from flliper.srt.runtime_context import get_server_args

        algo = str(getattr(get_server_args(), "speculative_algorithm", "") or "")
    except Exception:  # noqa: BLE001
        algo = ""
    return f"{CODE_REV}|{algo.upper()}|{os.environ.get('FLLIPER_FORMHP_HEAD_QUANT', '')}"


def read_marker() -> Optional[Dict[str, Any]]:
    """The marker an aborted boot left, or None (absent, unreadable, ``FLLIPER_FORMHP_EMBED_HOST_RETRY=1``, or a persistent one of another
    fingerprint). READ ONLY: the launcher process and the build process must see the same answer for one boot."""
    if str(os.environ.get("FLLIPER_FORMHP_EMBED_HOST_RETRY", "") or "") == "1":
        return None
    mp = marker_path()
    try:
        if not os.path.exists(mp):
            return None
        with open(mp) as f:
            info = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    if info.get("kind") == "mismatch" and info.get("fp") != _fingerprint():
        return None  # stale: the code revision / worker / switch it was written for changed
    return info


def on() -> bool:
    """``FLLIPER_FORMHP_EMBED_HOST`` (default ON), decided ONCE per process and READ-ONLY: the plan (in the launcher AND in the build process) and the
    build seam must read the same answer. A marker left by an aborted boot (:func:`_abort`) switches the feature off: kind ``selftest`` (a failed
    self-test / an install that raised) for exactly ONE boot -- the build process consumes it after its decision (:func:`consume_marker`);
    kind ``mismatch`` (the plan and the runtime disagree on eligibility: systematic) stays until the code revision, the speculative worker or the
    switches change, so a Docker restart loop (on-failure:5) cannot repeat the same abort."""
    global _ON
    if _ON is not None:
        return _ON
    try:
        from flliper.srt.environ import envs

        want = bool(envs.FLLIPER_FORMHP_EMBED_HOST.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_EMBED_HOST", "") or "").strip().lower()
        want = not raw or raw not in ("0", "false", "off", "no")
    if want:
        info = read_marker()
        if info is not None:
            want = False
            _MARKER_SEEN["info"] = info
            logger.warning("%s OFF for this boot: a previous boot aborted (%s: %s at %s; marker %s, kind %s) -- %s", MARK, info.get("kind", "?"),
                           info.get("reason", "?"), info.get("ts", "?"), marker_path(), info.get("kind", "selftest"),
                           "the next boot tries again" if info.get("kind", "selftest") != "mismatch" else
                           "stays off until the code revision / speculative worker / switches change (FLLIPER_FORMHP_EMBED_HOST_RETRY=1 ignores it)")
    _ON = want
    return _ON


def consume_marker() -> None:
    """The BUILD process (the Form B host's model build, ``maybe_install``) removes a one-shot marker after it has taken its decision for this boot;
    a persistent one is kept. Never called by the launcher."""
    info = _MARKER_SEEN.get("info")
    if not info or info.get("kind", "selftest") == "mismatch":
        return
    mp = marker_path()
    try:
        if os.path.exists(mp):
            os.remove(mp)
            logger.warning("%s marker %s consumed by the build process (it ran this boot without the feature; the next boot tries again)", MARK, mp)
    except OSError as exc:
        logger.warning("%s marker %s could not be removed: %s", MARK, mp, exc)
    _MARKER_SEEN["info"] = None


def reset_for_tests() -> None:
    global _ON
    _ON = None
    _MARKER_SEEN["info"] = None
    _PLAN.update(decided=None, nbytes=0, reason="", facts=None)
    _CALLS.clear()


class FormhpEmbedHostAbort(RuntimeError):
    """The embedding cannot live where the plan put it (self-test failed / the runtime refuses what the plan deducted)."""


def _abort(reason: str, kind: str = "selftest") -> None:
    """Hard stop with a clear message -- never a silent run with an arena ~9.6 slots too large. ``kind`` ``selftest`` (a failed self-test, an install
    that raised): a ONE-SHOT marker, the next boot runs without the feature and consumes it. ``mismatch`` (plan and runtime disagree on eligibility):
    a PERSISTENT marker keyed to the code revision / worker / switches, so a restart loop cannot repeat the abort."""
    mp = marker_path()
    try:
        os.makedirs(os.path.dirname(mp), exist_ok=True)
        with open(mp, "w") as f:
            json.dump({"kind": kind, "reason": reason, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(),
                       "fp": _fingerprint(), "plan_facts": _PLAN.get("facts")}, f, default=str)
        where = (f"marker {mp} written ({kind}): the next boot runs with the table resident"
                 + (" until the code revision / speculative worker / switches change" if kind == "mismatch" else ""))
    except OSError as exc:
        where = f"marker {mp} NOT written ({exc}): set FLLIPER_FORMHP_EMBED_HOST=0 for the next boot"
    msg = f"{MARK} ABORT: {reason} -- the plan booked the embedding as 0 on the card; {where}"
    logger.error(msg)
    raise FormhpEmbedHostAbort(msg)


# ---------------------------------------------------------------------------------------------------------------------
# ONE eligibility source: the plan calls it with the checkpoint header's facts, the build seam with the module's
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Facts:
    switch: bool = True
    tp_size: int = 1
    quantized: bool = False      # a quantised table (a quant method other than the plain one / extra tensors next to the weight)
    bits16: bool = True          # bf16 / fp16
    partitioned: bool = False    # ratio-weighted vocabulary
    meta: bool = False           # a probe build
    spec_ok: bool = True         # no speculative worker that reads the embedding WEIGHT (EAGLE / MTP get_embed_and_head)
    tied: bool = False           # no separate lm_head tensor: the plan's embed+head post is the head alone
    two_d: bool = True


def decide(f: Facts) -> Optional[str]:
    """Why the table stays on the card (None = it moves to host RAM)."""
    if not f.switch:
        return "FLLIPER_FORMHP_EMBED_HOST=0"
    if f.meta:
        return "meta build (a probe)"
    if not f.two_d:
        return "no 2-D weight"
    if f.quantized:
        return "quantised table"
    if f.tp_size != 1:
        return f"tp_size {f.tp_size} (a sharded vocabulary)"
    if not f.bits16:
        return "not a 16-bit table"
    if f.partitioned:
        return "ratio-weighted vocabulary"
    if not f.spec_ok:
        return "a speculative worker reads the embedding weight (get_embed_and_head)"
    if f.tied:
        return "tied head (no separate lm_head: the plan's post is the head)"
    return None


def speculative_ok() -> bool:
    """DFLASH reads the embedding through the module (``get_input_embeddings()``). NEXTN / EAGLE (the Form B MTP drafter) does too when its
    draft is built WITHOUT vocab tables and shares the target's MODULES (fnFL2 H1b ``draft_vocab_shared_at_build`` -> ``init_lm_head`` ->
    ``set_embed_and_head_modules``): the draft's ``embed_tokens`` IS the target's module, so it gathers from the host table like the target.
    Only a draft that takes the WEIGHT (``get_embed_and_head()``: EAGLE3, a hot-token map, the draft-KV producer, a solo rank over a sharded
    vocabulary, the share switched off) keeps the table resident.

    MTP live 230cn (formhp-mtp-embedhost-1105): with the table kept on the card the MTP host had ~10 expert slots per layer fewer than DFlash
    (113 vs 123, KVELASTIC slots_per_layer), the module header's 9.6 -- ~700 against ~350 cold lookups per verify round."""
    try:
        from flliper.srt.runtime_context import get_server_args

        sa = get_server_args()
        algo = getattr(sa, "speculative_algorithm", None)
    except Exception:  # noqa: BLE001 -- no server args (tests): no speculative worker
        return True
    a = str(getattr(algo, "name", algo) or "").strip().upper()
    if a in ("", "NONE", "DFLASH"):
        return True
    if a in ("NEXTN", "EAGLE"):
        return draft_shares_vocab_modules(sa)
    return False


def draft_shares_vocab_modules(sa) -> bool:
    """The plan-time mirror of ``eagle_worker_v2.draft_vocab_shared_at_build`` for a NEXTN / EAGLE worker (not EAGLE3 -- the caller checks the
    algorithm): the share switch on, no hot-token map, not the draft-KV producer, and -- under solo placement -- a full-vocabulary module on
    this process (``formhp_heads.vocab_is_unsharded``; Form B host-only heads). Torch-free, never raises (False when unsure)."""
    try:
        from flliper.srt.environ import envs

        if not envs.FLLIPER_PDFLIP_DRAFT_SHARE_EMBED.get():
            return False
        if getattr(sa, "speculative_token_map", None) is not None or getattr(sa, "speculative_draft_kv_only", False):
            return False
        if str(getattr(sa, "speculative_draft_placement", "") or "").strip().lower() == "solo":
            from flliper.srt.formhp_heads import vocab_is_unsharded

            return bool(vocab_is_unsharded())
        return True
    except Exception:  # noqa: BLE001
        return False


def runtime_facts(module: torch.nn.Module, tied: bool = False) -> Facts:
    w = getattr(module, "weight", None)
    meta = bool(w is not None and (getattr(w, "is_meta", False) or w.device.type == "meta"))
    if meta and getattr(module, "_embed_host_build_device", None) is not None:
        meta = False  # formhp-embedoffcard-1104: built on meta ON PURPOSE by :func:`build_scope` (the table is never cut on the card), not a probe
    return Facts(
        switch=on(), tp_size=int(getattr(module, "tp_size", 1)),
        quantized=type(getattr(module, "quant_method", None)) is not _unquantized_method_cls(),
        bits16=bool(w is not None and w.dtype in (torch.bfloat16, torch.float16)),
        partitioned=getattr(module, "vocab_partition_sizes", None) is not None, meta=meta, spec_ok=speculative_ok(), tied=bool(tied),
        two_d=bool(w is not None and w.ndim == 2))


def _config_tie(model_dir: str) -> Optional[bool]:
    """``tie_word_embeddings`` from the checkpoint's config.json (the text config first): the SAME value the build seam reads off ``config``."""
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    t = c.get("text_config") if isinstance(c.get("text_config"), dict) else None
    for src in (t, c):
        if isinstance(src, dict) and "tie_word_embeddings" in src:
            return bool(src["tie_word_embeddings"])
    return False if c else None


def _boot_sources() -> Dict[str, Any]:
    """The facts the runtime reads from live objects, here from the boot's own sources: vocab unsharded (process state), tp size, ratio-weighted
    vocabulary (the explicit vocab family vector), the boot dtype (server args)."""
    out: Dict[str, Any] = {"tp_size": 1, "partitioned": False, "dtype_ok": None}
    try:
        from flliper.srt.formhp_heads import vocab_is_unsharded

        unsharded = bool(vocab_is_unsharded())
    except Exception:  # noqa: BLE001
        unsharded = True
    sa = None
    try:
        from flliper.srt.runtime_context import get_server_args

        sa = get_server_args()
    except Exception:  # noqa: BLE001
        sa = None
    if not unsharded:
        tp = int(getattr(sa, "tp_size", 1) or 1) if sa is not None else 1
        out["tp_size"] = tp
        try:
            from flliper.srt.distributed.utils import tp_vocab_ratios

            out["partitioned"] = tp_vocab_ratios(tp) is not None
        except Exception:  # noqa: BLE001
            out["partitioned"] = False
    dt = str(getattr(sa, "dtype", "") or "").strip().lower() if sa is not None else ""
    if dt:
        out["dtype_ok"] = dt in ("auto", "bfloat16", "bf16", "float16", "half", "fp16")
    return out


def ckpt_facts(entries: Mapping[str, Tuple[int, Optional[Mapping[str, Any]]]], has_head: bool, model_dir: str = "") -> Facts:
    """The same facts as :func:`runtime_facts`, from the checkpoint header (``entries`` = {tensor name: (bytes, header meta {dtype, shape})} of every
    ``embed_tokens.`` tensor outside mtp / visual) and from the sources the build seam reads its values from: ``tie_word_embeddings`` from config.json,
    tp / partition from the process state and the vocab family vector, the boot dtype from the server args."""
    w = [n for n in entries if n.endswith("embed_tokens.weight")]
    one = len(w) == 1 and len(entries) == 1
    meta = entries[w[0]][1] if w else None
    dtype = str((meta or {}).get("dtype", "")).upper()
    shape = (meta or {}).get("shape") or []
    src = _boot_sources()
    tie = _config_tie(model_dir) if model_dir else None
    bits16 = dtype in ("BF16", "F16") and src["dtype_ok"] is not False
    return Facts(switch=on(), tp_size=int(src["tp_size"]), quantized=not one, bits16=bits16, partitioned=bool(src["partitioned"]), meta=False,
                 spec_ok=speculative_ok(), tied=(bool(tie) if tie is not None else not has_head), two_d=len(shape) == 2)


_PLAN: Dict[str, Any] = {"decided": None, "nbytes": 0, "reason": "", "facts": None}


def plan_decide(entries: Mapping[str, Tuple[int, Optional[Mapping[str, Any]]]], has_head: bool, model_dir: str = "") -> int:
    """``formhp_construct._measure_posts``: bytes of the embedding table the plan takes OFF the card's post (0 = it stays booked). Records the
    decision so the build seam follows it (or aborts loudly when it cannot)."""
    f = ckpt_facts(entries, has_head, model_dir)
    why = decide(f)
    w = [n for n in entries if n.endswith("embed_tokens.weight")]
    nbytes = int(entries[w[0]][0]) if (why is None and w) else 0
    _PLAN.update(decided=(why is None), nbytes=nbytes, reason=why or "", facts=dataclasses.asdict(f))
    logger.info("%s plan: facts=%s -> %s", MARK, dataclasses.asdict(f), "embedding off the card post (%.3f GiB)" % (nbytes / 2**30) if nbytes
                else f"kept booked ({why})")
    return nbytes


def plan_decision() -> Optional[bool]:
    """What the plan decided in THIS process (None = no plan ran here)."""
    return _PLAN["decided"]


# ---------------------------------------------------------------------------------------------------------------------
# the gather
# ---------------------------------------------------------------------------------------------------------------------
_KERNEL: Any = None


def _kernel():
    """The Triton row gather (built once). None when Triton is not importable."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL or None
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _gather_rows(ids_ptr, table_ptr, out_ptr, n_table_rows, hidden, BLOCK_H: tl.constexpr):
            row = tl.program_id(0)
            cb = tl.program_id(1)
            tid = tl.load(ids_ptr + row).to(tl.int64)
            offs = cb * BLOCK_H + tl.arange(0, BLOCK_H)
            m = offs < hidden
            ok = (tid >= 0) & (tid < n_table_rows)
            v = tl.load(table_ptr + tid * hidden + offs, mask=m & ok, other=0.0)
            tl.store(out_ptr + row.to(tl.int64) * hidden + offs, v, mask=m)

        _KERNEL = _gather_rows
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s: Triton gather unavailable (%s: %s)", MARK, type(exc).__name__, exc)
        _KERNEL = False
    return _KERNEL or None


def _interpreting() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


def gather(table: torch.Tensor, ids: torch.Tensor, *, block_h: int = 1024) -> torch.Tensor:
    """``table[ids]`` -> ``[*ids.shape, hidden]`` in the table's dtype. ``table``: [rows, hidden] pinned CPU; ``ids`` on the card (the kernel path:
    one launch, no sync, graph capturable) or on the CPU (the plain reference, tests and the self-test)."""
    shape = tuple(ids.shape)
    hidden = int(table.shape[1])
    flat = ids.reshape(-1)
    n = int(flat.numel())
    if not flat.is_cuda or table.is_cuda:
        # no card in play (CPU tests), or a table that is resident after all: the ordinary gather
        out = F.embedding(flat.long().to(table.device), table)
        return out.to(flat.device).reshape(*shape, hidden)
    k = _kernel()
    if k is None or not table.is_pinned():
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"{MARK}: no kernel path (Triton {'missing' if k is None else 'present'}, table pinned={table.is_pinned()}) "
                               "inside a CUDA graph capture")
        out = F.embedding(flat.long().cpu(), table).to(flat.device, non_blocking=False)  # eager fallback: a staged copy
        return out.reshape(*shape, hidden)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    out = torch.empty((n, hidden), dtype=table.dtype, device=flat.device)
    if n:
        k[(n, -(-hidden // block_h))](flat, table, out, int(table.shape[0]), hidden, BLOCK_H=block_h)
    return out.reshape(*shape, hidden)


def gather_interpreted(table: torch.Tensor, ids: torch.Tensor, *, block_h: int = 1024) -> torch.Tensor:
    """The kernel itself on CPU tensors (``TRITON_INTERPRET=1``): what the CPU tests pin against ``F.embedding``."""
    k = _kernel()
    if k is None:
        raise RuntimeError("Triton not importable")
    flat = ids.reshape(-1).contiguous()
    n, hidden = int(flat.numel()), int(table.shape[1])
    out = torch.empty((n, hidden), dtype=table.dtype)
    if n:
        k[(n, -(-hidden // block_h))](flat, table, out, int(table.shape[0]), hidden, BLOCK_H=block_h)
    return out.reshape(*ids.shape, hidden)


# ---------------------------------------------------------------------------------------------------------------------
# the module side
# ---------------------------------------------------------------------------------------------------------------------
def _alloc_host(rows: int, hidden: int, dtype: torch.dtype) -> torch.Tensor:
    # formhp-embedhost-1102c (formb230w: 'Only dense CPU tensors can be pinned'): the model is built under a default-device
    # context (cuda / meta), so a bare torch.empty took that device -- the host table names device="cpu" explicitly
    if torch.cuda.is_available():
        # nemochonk-422b-1222: torch's pinned allocator rounds a block up to a power of two -- the 422B's 2.75 GiB table held 4 GiB of host RAM
        try:
            from flliper.srt.formhp_kvstream import alloc_pinned

            t, _dev = alloc_pinned((int(rows), int(hidden)), dtype)
            if t.is_pinned():
                logger.info("%s table %d x %d: %.2f GiB pinned, exactly its size", MARK, int(rows), int(hidden), t.numel() * t.element_size() / 2**30)
                return t
        except Exception as exc:  # noqa: BLE001 -- named; torch's own pinned block as before
            logger.warning("%s exact pinned table not available (%s: %s): torch's pinned block (rounded up)", MARK, type(exc).__name__, exc)
    return _gated_pin_if(bool(torch.cuda.is_available()), torch.empty, (rows, hidden), dtype=dtype, device="cpu", what="formhp_embed_host._alloc_host")


def _unquantized_method_cls():
    from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod

    return UnquantizedEmbeddingMethod


def _make_method_cls():
    base = _unquantized_method_cls()

    class HostEmbeddingMethod(base):  # type: ignore[misc, valid-type]
        """``UnquantizedEmbeddingMethod`` whose table is the module's pinned host copy (``layer._embed_host``)."""

        def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
            if not getattr(layer, "_embed_host_checked", False) and input_.is_cuda and not torch.cuda.is_current_stream_capturing():
                # a loader that never called process_weights_after_loading: the first eager gather verifies the kernel path once
                if not selftest(layer):
                    return F.embedding(input_.long(), layer.weight)
            return gather(layer._embed_host.data, input_)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            selftest(layer)

    return HostEmbeddingMethod


_METHOD_CLS: Any = None


def method_cls():
    global _METHOD_CLS
    if _METHOD_CLS is None:
        _METHOD_CLS = _make_method_cls()
    return _METHOD_CLS


def reason_ineligible(module: torch.nn.Module, tied: bool = False) -> Optional[str]:
    """Why this embedding module stays on the card (None = it can move): the one decision function on the module's facts."""
    return decide(runtime_facts(module, tied))


#: formhp-embedhost-fix-1102: every call of the build seam and what it did (name, outcome) -- named in the abort of ``verify_after_load``
_CALLS: list = []


def _seam(name: str, outcome: str) -> None:
    _CALLS.append((str(name), str(outcome)))
    if len(_CALLS) > 32:
        del _CALLS[0]


def verify_after_load(model_runner: Any) -> None:
    """``ModelRunner.initialize`` right after ``load_model`` (before the arena is sized into anything): the plan took the table off the card's
    post on the HOST; if the host's target ``embed_tokens`` is not the host-table module, the card is ~1.18 GiB over its plan -- 230u / 230v ran
    into the OOM at the arena that way, silently, because the seam was unreachable. Hard stop with the seam's call log, never a run. Peers,
    workers, the draft runner and every boot whose plan kept the table are untouched."""
    if plan_decision() is not True:
        return
    if getattr(model_runner, "is_draft_worker", False) or getattr(model_runner, "is_form_a_worker", False):
        return
    model = getattr(model_runner, "model", None)
    inner = getattr(model, "model", model)
    emb = getattr(inner, "embed_tokens", None)
    if emb is None or getattr(emb, "weight", None) is None:
        return  # a placeholder / absent vocabulary module (a worker rank): the plan's cut is the host's alone
    if getattr(emb, "_embed_host", None) is not None:
        _seam("verify", "host table in place")
        effect_after_load(emb)
        return
    _abort(f"the plan took the {_PLAN.get('nbytes', 0) / 2**30:.3f} GiB table off the card but the host's embed_tokens is still the resident "
           f"{type(emb).__name__} (weight {tuple(emb.weight.shape)}); seam calls: {_CALLS or 'NONE (the seam was never reached)'}", kind="mismatch")


def _ambient_device() -> torch.device:
    """The device the model build allocates on right now (the loader's ``with torch.device(...)``; ``meta`` in a probe build)."""
    try:
        return torch.get_default_device()
    except Exception:  # noqa: BLE001 -- a torch without the call: the CPU default
        return torch.device("cpu")


def meta_build_on() -> bool:
    """``FLLIPER_FORMHP_EMBED_HOST_META_BUILD`` (default ON; 0 = the table is cut on the card first and freed by :func:`install`, as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_EMBED_HOST_META_BUILD.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_EMBED_HOST_META_BUILD", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


def _meta_build_wanted() -> Optional[str]:
    """None = build the table on ``meta``; else why not. Only where the seam will move the table for sure: the plan took it off the card (the seam
    then installs or aborts -- a meta module never runs), the Form B host world, a card, and not a probe build (already meta)."""
    if not meta_build_on():
        return "FLLIPER_FORMHP_EMBED_HOST_META_BUILD=0"
    if plan_decision() is not True:
        return "the plan kept the table on the card (or no plan ran here)"
    if not on():
        return "FLLIPER_FORMHP_EMBED_HOST off"
    try:
        from flliper.srt.formhp_heads import host_only_heads_enabled

        if not host_only_heads_enabled():
            return "not the Form B host world"
    except Exception as exc:  # noqa: BLE001
        return f"host_only_heads_enabled() unavailable ({type(exc).__name__})"
    if not torch.cuda.is_available():
        return "no card"
    if _ambient_device().type == "meta":
        return "probe build (already meta)"
    return None


@contextlib.contextmanager
def build_scope(name: str):
    """formhp-embedoffcard-1104 (D1): the ``embed_tokens`` module of the Form B host is BUILT on ``meta`` when
    the plan took its table off the card -- the 1.184 GiB table is never cut on the card at all.

    THE FINDING. :func:`install` used to free a table the build had already allocated on the card. The build allocates inside the memory saver's
    ``weights`` tag pool (a live private ``torch.cuda.MemPool``, ``pdflip_memory_saver.tag_mem_pool``), and torch never hands a free segment of a
    live private pool back to the driver: the 1214 MiB segment stayed reserved for the whole boot. The model-level ``hyper_connection_mixer``,
    built next in the same tag (``input_mix_weight_down`` / ``_up``: nn.Linear 10240 x 320 BF16 = 6553600 B each), split its front, and the
    1202 MiB rest stayed free inside it -- 10.5 MiB too small for the lm_head (1271398400 B), which cut its own segment. Every NVFP4 boot since
    02.11. (1102_074700 .. 230br): ``[vram-census] pp0tp0 after load: 1 segment(s) pin 1.17 GiB of inactive reserve: seg 1214MiB active 12``,
    ``PDFLIP-TAG-POOL occupancy tag=weights ... inactive_gib=1.18``, ``FORMHP-OWED-ALLOC PIN free=1202 MiB of a 1214 MiB segment ... pinned by 2
    block(s) 6.25,6.25 MiB`` (snapshot formhp-owed-alloc-793.pickle: blocks 6553600, 6553600 active, 1271398400 inactive = the freed table). The
    plan booked the ~9.6 expert slots as freed; they never arrived (they came back as the chunk room's owed rest, ~16 slots per layer in 230br).

    HERE. ``torch.empty`` without a device follows the innermost ``torch.device`` context, so under ``torch.device("meta")`` the module's weight is a
    meta tensor: no allocation, no segment. :func:`install` puts the one-row placeholder on the device the build would have used (recorded here as
    ``module._embed_host_build_device`` by the builder) and the checkpoint rows go straight into the pinned host table, as before. A plan cut the
    runtime cannot follow still aborts (:func:`maybe_install`): a meta module never runs. Yields ``{"device": <ambient device or None>}``.
    Fremdprojekt: vLLM ``maybe_offload_to_cpu`` (pinned table + UVA view) copies a weight built on the card -- the default pool returns that
    segment, our tag pool does not; hence build-off-card, not copy-and-free. Notaus ``FLLIPER_FORMHP_EMBED_HOST_META_BUILD=0``."""
    state: Dict[str, Any] = {"device": None, "why_not": None}
    why = _meta_build_wanted()
    if why is not None:
        state["why_not"] = why
        yield state
        return
    state["device"] = _ambient_device()
    logger.info("%s meta build: %s is built on meta (its table goes straight to pinned host RAM, never cut on %s) -- formhp-embedoffcard-1104",
                MARK, name, state["device"])
    with torch.device("meta"):
        yield state


def mark_build(module: torch.nn.Module, state: Mapping[str, Any]) -> torch.nn.Module:
    """The builder hands the module built under :func:`build_scope` over: records the device the placeholder belongs on."""
    if state.get("device") is not None:
        module._embed_host_build_device = state["device"]
    return module


#: a segment counts as pinned when its inactive part is at least this large and something in it is live (the vram-census rule)
PIN_MIN_MIB = 64


def pinned_inactive(snapshot: Optional[Mapping[str, Any]] = None, min_inactive_mib: int = PIN_MIN_MIB) -> Tuple[float, int, float]:
    """(MiB of inactive reserve in segments that hold a live block, segment count, MiB of the largest such inactive part) -- the reserved bytes
    nobody can use and ``empty_cache`` cannot return. ``snapshot``: a ``torch.cuda.memory._snapshot()`` dict (tests pass a fake)."""
    if snapshot is None:
        snapshot = torch.cuda.memory._snapshot()
    total = 0
    n = 0
    big = 0
    for seg in (snapshot or {}).get("segments", ()):
        size = int(seg.get("total_size", 0))
        active = int(seg.get("active_size", 0))
        inactive = size - active
        if active <= 0 or inactive < min_inactive_mib * 2**20:
            continue
        total += inactive
        n += 1
        big = max(big, inactive)
    return total / 2**20, n, big / 2**20


def effect_after_load(emb: torch.nn.Module, snapshot: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """formhp-embedoffcard-1104 FEATURE-EFFECT name=embed-host-offcard (one line per boot, after the load, host only): the card's pinned inactive
    reserve. Soll ~0 (the 1214 MiB segment of the freed table is gone); physics 0 (a meta build allocates nothing). HARM when >= the table's size
    (the hole is back). An instrument: never raises, never refuses."""
    try:
        if snapshot is None and not torch.cuda.is_available():
            return None
        mib, n, big = pinned_inactive(snapshot)
        table_mib = float(getattr(emb, "_embed_host_gib", 0.0) or 0.0) * 1024.0
        meta = bool(getattr(emb, "_embed_host_meta_built", False))
        verdict = "HARM" if (table_mib > 0 and big >= 0.9 * table_mib) else "OK"
        why = (f"largest_pinned_{big:.0f}_MiB_>=_0.9_x_table_{table_mib:.0f}_MiB:_the_freed_table_stays_reserved" if verdict == "HARM"
               else f"no_pinned_segment_of_table_size_(largest_{big:.0f}_MiB,_table_{table_mib:.0f}_MiB)")
        line = (f"FEATURE-EFFECT name=embed-host-offcard active={int(meta)} metric=pinned_inactive_mib p50={mib:.0f} p90={mib:.0f} max={big:.0f} "
                f"n={n} target=0 physics=0 physics_src=meta_build_allocates_nothing_on_the_card cost=none verdict={verdict} why={why} "
                f"build={'meta' if meta else 'card'} table_mib={table_mib:.0f}")
        logger.info(line)
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s effect line skipped: %s", MARK, exc)
        return None


def maybe_install(module: torch.nn.Module, name: str = "embed_tokens", *, force: bool = False, tied: bool = False) -> torch.nn.Module:
    """``Qwen4ExpModel._build_embed_tokens`` seam: moves the table to pinned host RAM when it can; returns the module either way. ``force``: CPU
    tests (no card). The plan's decision stands when there is one: a plan that deducted the table and a runtime that cannot move it is an ABORT
    (:func:`_abort`, persistent marker), never a silent run with an arena that is ~9.6 slots too large. This is the BUILD process: it consumes a
    one-shot marker once its decision for the boot is taken."""
    from flliper.srt.formhp_heads import host_only_heads_enabled

    plan = plan_decision()
    if not force and not host_only_heads_enabled():
        if plan is True:  # the plan deducted the table: never a silent classic return
            _seam(name, "host_only_heads_enabled() False at build")
            _abort(f"the plan took the table of {name} off the card but host_only_heads_enabled() is False at the build", kind="mismatch")
        return module  # not the Form B host world (classic boot, Form A): nothing changes, nothing said
    _seam(name, f"called plan={plan}")
    if plan is True:
        logger.info("%s seam reached: %s (plan took the table off the card; deciding on the module)", MARK, name)
    try:
        facts = runtime_facts(module, tied)
        why = decide(facts)
        if plan is False:
            _seam(name, f"plan kept the post ({why})")
            consume_marker()
            if why is None:
                logger.info("%s: %s stays on the card -- the plan kept its post (%s)", MARK, name, _PLAN.get("reason") or "plan decision")
            return module
        if why is None and not force and not torch.cuda.is_available():
            why = "no card"
        if why is not None:
            if plan is True:
                _abort(f"the plan took the {_PLAN['nbytes'] / 2**30:.3f} GiB table off the card but the runtime keeps {name} resident ({why}); "
                       f"plan facts {_PLAN.get('facts')} vs runtime facts {dataclasses.asdict(facts)}", kind="mismatch")
            _seam(name, f"stays resident ({why})")
            consume_marker()
            if why not in ("FLLIPER_FORMHP_EMBED_HOST=0", "meta build (a probe)", "no card"):
                logger.info("%s off for %s: %s", MARK, name, why)
            elif why == "FLLIPER_FORMHP_EMBED_HOST=0":
                logger.info("%s off (FLLIPER_FORMHP_EMBED_HOST=0): %s stays on the card", MARK, name)
            return module
        install(module, name)
        _seam(name, "installed")
    except FormhpEmbedHostAbort:
        raise
    except Exception as exc:  # noqa: BLE001
        if plan is True:
            _abort(f"installing the host table of {name} failed ({type(exc).__name__}: {exc}) after the plan took it off the card")
        logger.warning("%s not installed for %s (%s: %s): the table stays on the card", MARK, name, type(exc).__name__, exc)
    return module


def install(module: torch.nn.Module, name: str = "embed_tokens") -> None:
    old: Parameter = module.weight
    rows, hidden = int(old.shape[0]), int(old.shape[1])
    dtype, device = old.dtype, old.device
    built_on_meta = device.type == "meta" and getattr(module, "_embed_host_build_device", None) is not None
    if built_on_meta:
        device = module._embed_host_build_device  # formhp-embedoffcard-1104: the placeholder goes where the build would have put the table
    attrs = {k: getattr(old, k) for k in ("input_dim", "output_dim") if hasattr(old, k)}
    # a plain tensor, NOT a Parameter: ``nn.Module.__setattr__`` would register a Parameter and ``device_loading_context`` would then copy the 1.2 GiB table
    # to the card for ``process_weights_after_loading`` (the loader reads ``output_dim`` / ``.data`` off it, a tensor carries both)
    host = _alloc_host(rows, hidden, dtype)
    for k, v in attrs.items():
        setattr(host, k, v)
    orig_loader = module.weight_loader  # the module's own loader (tp 1: copies the rows, zero-fills the padding)

    def _loader(param, loaded_weight, *a, **k):
        return orig_loader(module._embed_host, loaded_weight, *a, **k)

    placeholder = Parameter(torch.empty((1, hidden), dtype=dtype, device=device), requires_grad=False)
    for k, v in attrs.items():
        setattr(placeholder, k, v)
    placeholder.weight_loader = _loader
    module._embed_host = host                      # a plain attribute: not a registered parameter (device_loading_context leaves it alone)
    module.weight = placeholder                    # meta build: nothing to free; card build (switch off): frees the card's table here
    module.quant_method = method_cls()()
    module._embed_host_gib = rows * hidden * old.element_size() / 2**30
    del old
    gib = module._embed_host_gib
    module._embed_host_meta_built = bool(built_on_meta)
    logger.info("%s on: %s [%d x %d %s] %.3f GiB %s pinned host RAM (pinned=%d); the gather is a UVA kernel (one row = "
                "%d KiB over the uplink, a plain kernel node: graph capturable); the plan books it as 0 on the card -> +%.1f expert slots "
                "(%.4f GiB per slot); FLLIPER_FORMHP_EMBED_HOST=0 = resident as before", MARK, name, rows, hidden, str(dtype).replace("torch.", ""),
                gib, "built on meta, never on the card, into" if built_on_meta else "moved from the card into",
                int(host.data.is_pinned()), hidden * old_elt(dtype) // 1024, gib / SLOT_GIB, SLOT_GIB)


def old_elt(dtype: torch.dtype) -> int:
    return 2 if dtype in (torch.bfloat16, torch.float16) else 4


def selftest(module: torch.nn.Module) -> bool:
    """Post-load check on the real path. True = the kernel gather equals the CPU reference for SELFTEST_IDS ids (first, last, strided); anything
    else raises :class:`FormhpEmbedHostAbort` (:func:`_abort`: hard stop, one-shot marker for the restart). No card (tests): the CPU reference
    against itself only checks the wiring."""
    host = getattr(module, "_embed_host", None)
    module._embed_host_checked = True
    if host is None:
        return True
    table = host.data
    rows = int(table.shape[0])
    g = torch.Generator().manual_seed(1102)
    ids = torch.randint(0, rows, (SELFTEST_IDS,), generator=g, device="cpu")
    ids[0], ids[-1] = 0, rows - 1
    want = F.embedding(ids, table)
    if not torch.cuda.is_available() or table.is_cuda:
        logger.info("%s selftest (no card: reference only) rows=%d ids=%d", MARK, rows, SELFTEST_IDS)
        return True
    try:
        got = gather(table, ids.to(torch.cuda.current_device())).cpu()
        torch.cuda.synchronize()
        ok = bool(torch.equal(got, want))
        why = "bit-equal to the CPU reference" if ok else f"MISMATCH ({int((got != want).any(dim=1).sum())} of {SELFTEST_IDS} rows differ)"
    except Exception as exc:  # noqa: BLE001
        ok, why = False, f"{type(exc).__name__}: {exc}"
    if ok:
        logger.info("%s selftest PASSED: %d ids through the UVA kernel %s (pinned=%d)", MARK, SELFTEST_IDS, why, int(table.is_pinned()))
        return True
    # NOT back onto the card: the plan took the table's bytes off the card's post before the load, so a resident table would run the card ~9.6 expert
    # slots over its plan (OOM at the arena, or a boot parked at the hard line). Hard stop with a message, one-shot marker for the restart.
    _abort(f"self-test failed ({why})")
    return False
