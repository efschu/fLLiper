# SPDX-License-Identifier: Apache-2.0
"""AP-F (planner workflow 06.10.2026, plan §3 row AP-F, R5b): proposal for the FORM SINGLE CARD (N=1).

N=1 is NOT a pdflip launcher run: ``pdflip/topology.py:50`` ``MIN_CARDS=2`` (``:140`` SINGLE-MODE) excludes one card.  The form
is the normal flliper server (``python -m flliper.launch_server``), and its arguments are ``ServerArgs``
(``python/flliper/srt/server_args.py``).  Hence there is NO launcher oracle here (plan §2 stage B does not apply for N=1):

* **Proposal** = derivation from the model profile (``flliper.model/1``, ``pdflip/model_profile.py``) and card size;
* **Fit** = planner calculation (weights + draft + KV obligation + Mamba pool + reserve against the static budget);
* **Executability** = ``ServerArgs`` parse (:func:`serverargs_parse`, argparse in the child process, without a GPU) PLUS fit.  The parse
  checks flag names, choices and types; ``ServerArgs.__post_init__`` (device detection, compatibility refusals) requires an
  accelerator and does NOT run here -- that is stated in every verdict (``art``), never sold as "checked".
  The verdict is therefore called **"planner calculation"** (``VERDICT_ART``), not "launcher dry run".

STDLIB ONLY.  The dashboard (without a flliper import) loads the file by path; the parse runs in the child process.

Data structure (AP-C takes it over or maps it; plan §2 stage C ``flliper.server/1``)
=============================================================================================
``propose_single`` returns ``{"schema": SCHEMA, "form": "single_card", ...}`` with

* ``flags``: list of entries ``{"flag", "value", "source", "state", "rationale", "verdict"}``

  - ``flag``        CLI name (``--kv-cache-dtype``); ``value`` ``None`` = not set (ServerArgs default applies),
                    ``True`` = switch without a value (``--enable-hierarchical-cache``);
  - ``source``    where the value comes from: ``Model profile (Index|config|geschätzt)``, ``Card profile``, ``Goal``,
                    ``Planner calculation``, ``Docs (file:line)``, ``ServerArgs default``, ``overridden``, ``unverified``;
  - ``state``     ``vorgeschlagen`` | ``übersteuert`` | ``unverified`` (plan §1.1 (3); "solved by the launcher" does not exist for N=1);
  - ``rationale``   text with evidence (file:line) and numbers;
  - ``verdict``     ``{"state": "geht" | "verweigert" | "unverified", "code": None | "FIT-STATIC" | ..., "reason": str,
                    "art": "Planner calculation", "parse": "nicht geprüft" | "ok" | "Fehler" | "veraltet (Alias)"}``.
                    ``nur mit --force`` does not exist for N=1 (no refusal register without a launcher).
* ``fit``: ``{"passt", "line_items": [{"name","mib","source","formel"}], "statisch_summe_mib", "statisch_budget_mib",
  "free_mib" | "missing_mib", "reserve_*", "pre_load_free_mib", "context_driver_mib", "kontext_treiber_herkunft", "kontext_treiber_standard",
  "checks": [{"code","ok","text"}], "max_context_tokens_fit", "notes": [...]}``

  Static budget = ``--mem-fraction-static`` x ``pre_load_free_mib`` (free memory BEFORE model loading, as the runtime computes it,
  model_runner_kv_cache_mixin.py:959-962), NOT x card.  The item "CUDA context + driver" (``context_driver_mib``, default 400 MiB,
  origin unverified, ``goals['pre_load_free_mib']`` replaces it) stands in ``line_items``, but does not count into ``statisch_summe_mib``.
* ``verdict``: ``{"state": "passt" | "passt nicht" | "unverified", "art": "Planner calculation", "text": str}``
* ``relaxations``: steps the planner itself took to make it fit (KV fp8, draft off), each with numbers;
* ``argv``: the ServerArgs argument list (only entries with ``value`` != ``None``);
* ``unverified``: everything that is not evidenced (inputs without a source, unchecked ``__post_init__``).

Every calculation rule names its source (file:line in tree 173161c595).  Numbers without evidence stand as ``unverified``, never guessed.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "flliper.server.single/1"
FORM = "single_card"
VERDICT_ART = "Planner calculation"
MIB = float(1 << 20)

# --- Origin / State / Verdict (Vocabulary) ---------------------------------------------------------------
H_MODEL = "Model profile"
H_CARD = "Card profile"
H_GOAL = "Goal"
H_RULE = "Planner calculation"
H_DOC = "Docs"
H_DEFAULT = "ServerArgs default"
H_OVERRIDE = "overridden"
H_UNKNOWN = "unverified"

Z_PROPOSED = "vorgeschlagen"
Z_OVERRIDDEN = "übersteuert"
Z_UNVERIFIED = "unverified"

V_OK = "geht"
V_NO = "verweigert"
V_UNK = "unverified"

# --- Rules with evidence -------------------------------------------------------------------------------------
#: Target context, if the caller names none: "at least 128K, so that thinking stays preserved"
#: (docs_new/cookbook/autoregressive/OpenBMB/MiniCPM-V-4_6.mdx:63, Qwen3.5 family); limited by the model's max_position_embeddings.
DEFAULT_CONTEXT_TOKENS = 131072
#: Ratio Mamba state : full KV pool in the rest (server_args.py:4405-4409, model_runner_kv_cache_mixin.py:2652-2653/2706-2707).
MAMBA_FULL_MEMORY_RATIO = 0.9
#: Mamba slots per running request with radix cache, without extra_buffer: 1 active + 1 donation + 1 pinned checkpoint
#: (mem_cache/mamba_pool_floor.py:52,57,79,228-261; model_runner_kv_cache_mixin.py:152 ..._RATIO = 3).  ``mamba_hard_floor`` :264 = requests x slots.
MAMBA_SLOTS_PER_REQ_RADIX = 3
MAMBA_SLOTS_PER_REQ_NO_RADIX = 1
#: NEXTN/MTP shape of the cookbook: docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx:245-248 (steps 3, topk 1, draft tokens 4).
NEXTN_STEPS, NEXTN_TOPK, NEXTN_DRAFT_TOKENS = 3, 1, 4
#: HiCache: ``--page-size 64`` zu HiCache (docs_new/docs/advanced_features/hicache_best_practices.mdx:16,90).
HICACHE_PAGE_SIZE = 64
#: Smallest host/device share from which HiCache pays off; below that I leave HiCache out (decision, not evidenced on the metal).
HICACHE_MIN_RATIO = 0.05
#: CUDA context + driver branch, which is already occupied BEFORE model loading.  The runtime measures ``pre_model_load_memory`` = free memory after
#: Context/Init (model_runner.py:2301, utils/common.py:849 ``mem_get_info``) and computes the KV-/Mamba pool as
#: ``frei_nach_Gewichten - pre_model_load_memory x (1 - mem_fraction_static)`` (model_runner_kv_cache_mixin.py:959-962, 987-992), so that is the
#: static budget ``fraction x pre_model_load_memory`` and NOT ``fraction x card``; context + driver count against the budget, not against the reserve.
#: Default value: ~400 MiB MEASURED on the 5090 in pdflip launcher format (boot weg2onebackup2 06.09.2026, launcher.py:253: "CUDA context + BAR1 windows"),
#: on the single server UNOCCUPIED -> the proposal marks the flags that depend on it ``unbelegt``; ``goals['pre_load_free_mib']`` replaces it with a measurement.
CONTEXT_OVERHEAD_DEFAULT_MIB = 400.0
#: ``--max-prefill-tokens`` Standard (server_args.py:1399-1407), wenn chunked_prefill_size <= 0.
_MAX_PREFILL_TOKENS_DEFAULT = 16384

#: Flag -> (key in the value set, display name).  Only these flags are known to the computation; other overrides run as pass-through.
_FLAG_KEYS: Dict[str, str] = {
    "--model-path": "model_path",
    "--no-enable-multimodal": "no_vision",
    "--kv-cache-dtype": "kv_dtype",
    "--context-length": "context",
    "--max-total-tokens": "kv_tokens",
    "--max-running-requests": "seats",
    "--mem-fraction-static": "fraction",
    "--max-mamba-cache-size": "slots",
    "--chunked-prefill-size": "cps",
    "--cuda-graph-max-bs-decode": "max_bs",
    "--enable-hierarchical-cache": "hicache",
    "--hicache-ratio": "hicache_ratio",
    "--page-size": "page_size",
    "--speculative-algorithm": "spec_algo",
    "--speculative-num-steps": "spec_steps",
    "--speculative-eagle-topk": "spec_topk",
    "--speculative-num-draft-tokens": "spec_draft_tokens",
    "--speculative-draft-model-path": "spec_draft_path",
    "--speculative-dflash-block-size": "spec_block",
}
#: Order of the output.
_ORDER: Tuple[str, ...] = tuple(_FLAG_KEYS)
#: Flags that determine the fit computation (its verdict gets ``FIT-*`` when it does not fit).
_FIT_FLAGS = ("--mem-fraction-static", "--max-total-tokens", "--max-mamba-cache-size", "--context-length")


class ProposeSingleError(ValueError):
    """Inputs from which no suggestion can become (model profile without weight sum, card without size) -- named, never guessed."""


# ===========================================================================
# building blocks according to server_args.py
# ===========================================================================


def capacity_tier(gpu_mem_mib: Optional[float], tp_size: int = 1) -> Tuple[int, int]:
    """``(chunked_prefill_size, decode max_bs)`` nach Speicherklasse -- server_args.py:12767-12837 (``_apply_gpu_mem_capacity_defaults``)."""
    if gpu_mem_mib is None:
        return 4096, 160
    g = float(gpu_mem_mib)
    if g < 20 * 1024:
        return 2048, 8
    if g < 35 * 1024:
        return 2048, (24 if tp_size < 4 else 80)
    if g < 60 * 1024:
        return 4096, (32 if tp_size < 4 else 160)
    if g < 160 * 1024:
        return 8192, (256 if tp_size < 4 else 512)
    return 16384, 512


def prefill_graph_sizes(max_bs: int) -> List[int]:
    """Captured prefill graph sizes -- server_args.py:14974-14991 (``_generate_prefill_cuda_graph_batch_sizes``)."""
    sizes = (list(range(4, 33, 4)) + list(range(48, 257, 16)) + list(range(288, 513, 32)) + list(range(576, 1024 + 1, 64))
             + list(range(1280, 4096 + 1, 256)) + list(range(4608, max_bs + 1, 512)))
    return [s for s in sizes if s <= max_bs]


def reserve_mib(total_mib: float, cps: int, max_bs_decode: int, prefill_graph_bs: int, *, cuda: bool = True, tp: int = 1, pp: int = 1) -> float:
    """Reserve for activations and graphs (MiB) -- the ServerArgs heuristic, server_args.py:14509-14536 and :14825-14870:

    ``512 + max(chunked_prefill_size, 2048) x 1.5 + tp x pp / 8 x 1024 + decode max_bs x 2 [+ Zahl der Prefill-Graph-Groessen x 8, nur CUDA]``,
    with more than 60 GiB card at least 10 GiB.  The comment at server_args.py:14487-14499 records that the rig ledger refuted it on 05.08.
    as too high (booked 3968 MiB, free 1766): here it is the UPPER bound; ``goals['reserve_mib']`` replaces it with
    a measured number.  The CUDA context does NOT belong to the reserve: it lies before ``pre_model_load_memory`` and reduces the static budget
    (:func:`pre_load_free`, item "CUDA context + driver" in :func:`account`)."""
    act_tokens = max(int(cps), 2048) if int(cps) > 0 else max(_MAX_PREFILL_TOKENS_DEFAULT, 2048)
    r = 512.0 + act_tokens * 1.5 + tp * pp / 8.0 * 1024.0
    r += int(max_bs_decode) * 2.0
    if cuda:
        r += int(prefill_graph_bs) * 8.0
    if total_mib > 60 * 1024:
        r = max(r, 10.0 * 1024.0)
    return r


def _floor3(x: float) -> float:
    return math.floor(x * 1000.0 + 1e-9) / 1000.0


def _floor_to(n: float, mult: int) -> int:
    n = int(math.floor(n))
    return n - (n % mult) if mult > 1 else n


def _ceil_to(n: float, mult: int) -> int:
    n = int(math.ceil(n))
    return n + (-n % mult) if mult > 1 else n


def pre_load_free(card: Mapping[str, Any], goals: Mapping[str, Any]) -> Tuple[float, float, str, bool]:
    """``(pre_load_free_mib, context_driver_mib, source, ist_standard)``: free memory BEFORE model loading (denominator of ``--mem-fraction-static``
    in the runtime, model_runner_kv_cache_mixin.py:959-962) and the context/driver item that separates it from the card size.
    ``goals['pre_load_free_mib']`` (measured) replaces the default ``card - CONTEXT_OVERHEAD_DEFAULT_MIB``."""
    total = float(card["total_mib"])
    given = goals.get("pre_load_free_mib")
    if given is not None:
        pre = float(given)
        if pre <= 0 or pre > total:
            raise ProposeSingleError("pre_load_free_mib %s must lie in (0, card %.0f MiB]" % (given, total))
        return pre, total - pre, "%s (pre_load_free_mib)" % H_GOAL, False
    pre = total - CONTEXT_OVERHEAD_DEFAULT_MIB
    if pre <= 0:
        raise ProposeSingleError("Card %.0f MiB smaller than the context/driver default %.0f MiB" % (total, CONTEXT_OVERHEAD_DEFAULT_MIB))
    return pre, CONTEXT_OVERHEAD_DEFAULT_MIB, "unverified (measurement in the launcher format, launcher.py:253; not measured on the single server)", True


# ===========================================================================
# Normalize inputs
# ===========================================================================


def normalize_card(card: Mapping[str, Any]) -> Dict[str, Any]:
    """A card (``flliper.hardware/1`` entry OR plain dict) -> ``{name, total_mib, usable_mib, unified, platform, ...}``.

    * ``total_mib``  what the driver reports as total memory (NVML); the denominator of ``--mem-fraction-static``;
    * ``usable_mib`` the addressable ceiling (APU: GTT limit, laptop 25600 MiB); default = ``total_mib``;
    * ``unified``    device and host share memory (APU): the HiCache host pool then counts against ``usable_mib``;
    * ``platform``   ``cuda`` (default) or ``rocm``: without CUDA the prefill graph item of the reserve is dropped
      (``model_executor/cuda_graph_config.py``: ``default_prefill_backend`` is only ``breakable`` on CUDA)."""
    if not isinstance(card, Mapping):
        raise ProposeSingleError("Card is not a dict")
    total = card.get("total_mib")
    src = card.get("total_src") or H_CARD
    if total is None and isinstance(card.get("vram_total_mib"), Mapping):  # flliper.hardware/1
        node = card["vram_total_mib"]
        total, src = node.get("v"), "Card profile (%s)" % node.get("src", "?")
    usable = card.get("usable_mib")
    if total is None and usable is None:
        raise ProposeSingleError("Card without memory size (total_mib / vram_total_mib)")
    total = float(total if total is not None else usable)
    usable = float(usable) if usable is not None else total
    bw = card.get("bandwidth_gbs")
    if bw is None and isinstance(card.get("mem_gbs"), Mapping):
        bw = ((card["mem_gbs"].get("nameplate") or {}).get("v"))
    return {"name": str(card.get("name") or "unbekannt"), "total_mib": total, "usable_mib": min(usable, total) if not card.get("unified") else usable,
            "unified": bool(card.get("unified", False)), "platform": str(card.get("platform") or "cuda"),
            "bandwidth_gbs": bw, "cc": card.get("cc"), "total_src": src, "usable_src": card.get("usable_src") or src}


def card_from_hardware(profile: Mapping[str, Any], ordinal: int = 0) -> Dict[str, Any]:
    """The card ``ordinal`` (order ``cards[].ord``) from a ``flliper.hardware/1`` profile."""
    cards = list(profile.get("cards") or [])
    for c in cards:
        if int(c.get("ord", -1)) == int(ordinal):
            return normalize_card(c)
    if 0 <= ordinal < len(cards):
        return normalize_card(cards[ordinal])
    raise ProposeSingleError("Hardware profile has no card %d (has %d)" % (ordinal, len(cards)))


def _n(profile: Mapping[str, Any], path: str) -> Optional[Mapping[str, Any]]:
    cur: Any = profile
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur if isinstance(cur, Mapping) and "v" in cur else None


def _val(profile: Mapping[str, Any], path: str, default: Any = None) -> Any:
    n = _n(profile, path)
    return default if n is None else n["v"]


def _src(profile: Mapping[str, Any], path: str) -> str:
    n = _n(profile, path)
    return "%s (%s)" % (H_MODEL, n.get("src", "?")) if n else H_UNKNOWN


def model_facts(profile: Mapping[str, Any], draft_profile: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The numbers from ``flliper.model/1`` (and an optional separate draft profile, ``model_profile.estimate_draft``), which the computation requires."""
    unb: List[str] = []
    total = _val(profile, "weights.total_bytes")
    if total is None:
        raise ProposeSingleError("Model profile without weights.total_bytes")
    counts = _val(profile, "arch.layer_counts", {}) or {}
    n_attn = int(_val(profile, "kv.attn_layers", counts.get("attn", 0)) or 0)
    n_lin = int((_val(profile, "state.linear_layers", 0)) or 0)
    cell: Dict[str, float] = {}
    for key in ("auto", "fp8_e4m3"):
        c = _val(profile, "kv.variants.%s.cell_bytes_per_attn_layer_token" % key)
        if c is not None:
            cell[key] = float(c)
    if n_attn and not cell:
        unb.append("KV cell is missing in the model profile (kv.variants)")
    per_req = _val(profile, "state.per_request_bytes")
    if n_lin and per_req is None:
        unb.append("Mamba state per slot is missing in the model profile (state.per_request_bytes)")
    mtp_layers = int(_val(profile, "draft.mtp_layers", 0) or 0)
    mtp_bytes = float(_val(profile, "weights.mtp_bytes", 0) or 0)
    mtp_found = bool(_val(profile, "draft.mtp_tensors_found", False)) or mtp_bytes > 0
    ext: Optional[Dict[str, Any]] = None
    dp = draft_profile if draft_profile is not None else (profile.get("draft") or {}).get("external")
    if isinstance(dp, Mapping):
        kind = _val(dp, "kind", "unbekannt")
        tb = _val(dp, "total_bytes")
        ext = {"path": dp.get("path"), "kind": kind, "total_bytes": float(tb) if tb is not None else None,
               "block_size": _val(dp, "dflash.block_size"), "n_attn": int(_val(dp, "kv.attn_layers", 0) or 0)}
        ck = (dp.get("kv") or {}).get("cell_bytes_per_attn_layer_token") or {}
        ext["cell"] = {k: float(n["v"]) for k, n in ck.items() if isinstance(n, Mapping) and n.get("v") is not None}
        sl = (dp.get("kv") or {}).get("sliding")
        ext["window"] = int(sl["window_tokens"]["v"]) if sl and sl.get("window_tokens") else None
        ext["window_layers"] = int(sl["layers"]["v"]) if sl and sl.get("layers") else None
        if tb is None:
            unb.append("Draft profile without total_bytes")
    kvs = (profile.get("kv") or {}).get("sliding")
    return {
        "path": profile.get("path"), "id": profile.get("id"), "format": _val(profile, "format"),
        "family": _val(profile, "arch.family", "unbekannt"), "hybrid": bool(_val(profile, "arch.hybrid", False)),
        "n_layers": int(_val(profile, "arch.n_layers", 0) or 0), "n_attn": n_attn, "n_lin": n_lin,
        "vision": bool(_val(profile, "arch.vision", False)),
        "total_bytes": float(total), "visual_bytes": float(_val(profile, "weights.visual_bytes", 0) or 0), "mtp_bytes": mtp_bytes,
        "mtp_layers": mtp_layers, "mtp_found": mtp_found and mtp_layers > 0,
        "cell": cell, "per_req": float(per_req) if per_req is not None else None, "maxpos": int(_val(profile, "context.max_position_embeddings", 0) or 0),
        "kv_sliding": bool(kvs), "ext": ext, "unverified": unb,
        "src": {"total": _src(profile, "weights.total_bytes"), "visual": _src(profile, "weights.visual_bytes"), "mtp": _src(profile, "weights.mtp_bytes"),
                "cell": _src(profile, "kv.variants.auto.cell_bytes_per_attn_layer_token"), "state": _src(profile, "state.per_request_bytes"),
                "maxpos": _src(profile, "context.max_position_embeddings")},
    }


# ===========================================================================
# The computation (items, checks)
# ===========================================================================


def _cell_for(F: Mapping[str, Any], dtype: str) -> Tuple[Optional[float], str]:
    """KV cell per attention layer and token for ``--kv-cache-dtype``; ``(None, Grund)`` if not occupied."""
    if dtype in ("auto",):
        return F["cell"].get("auto"), "auto = model dtype"
    if dtype in ("fp8_e4m3", "fp8_e5m2"):
        # fp8_e5m2 has the same byte count; whether e4m3 carries the scale buffer differently than e5m2 is not distinguished in the profile (unoccupied) -> e4m3 cell.
        return F["cell"].get("fp8_e4m3"), "fp8 (1 B + scale buffer)" + ("; e5m2 = e4m3 cell (unverified)" if dtype == "fp8_e5m2" else "")
    if dtype in ("bf16", "bfloat16"):
        return F["cell"].get("auto"), "bf16 = auto cell, applies only if the model dtype is bf16 (unverified, otherwise)"
    return None, "kv_dtype %s: cell not in the model profile (unverified)" % dtype


def account(F: Mapping[str, Any], card: Mapping[str, Any], v: Mapping[str, Any], goals: Mapping[str, Any]) -> Dict[str, Any]:
    """Items and checks for ONE value set ``v`` (keys like ``_FLAG_KEYS`` values).  Used for the proposal AND for overrides."""
    line_items: List[Dict[str, Any]] = []
    notes: List[str] = []
    unb: List[str] = []
    total = float(card["total_mib"])
    usable = float(card["usable_mib"])

    def add(name: str, nbytes: float, source: str, formel: str) -> float:
        mib = nbytes / MIB
        line_items.append({"name": name, "mib": round(mib, 1), "source": source, "formel": formel})
        return mib

    w_main_b = F["total_bytes"] - F["mtp_bytes"] - (F["visual_bytes"] if v.get("no_vision") else 0.0)
    w_main = add("Weights (main model)", w_main_b, F["src"]["total"],
                 "Sum of all tensors - mtp (the target loader skips 'mtp', models/qwen3_5.py:2127-2129)"
                 + (" - vision tower (--no-enable-multimodal, server_args.py:1061-1076)" if v.get("no_vision") else ""))
    spec = v.get("spec_algo")
    draft_kind = None
    w_draft = kv_draft = 0.0
    if spec and str(spec).upper() == "NEXTN":
        draft_kind = "nextn"
        w_draft = add("Weights (draft: MTP head)", F["mtp_bytes"], F["src"]["mtp"], "mtp tensors of the checkpoint (index)")
    elif spec:
        draft_kind = "external"
        e = F["ext"]
        if e and e.get("total_bytes") is not None:
            w_draft = add("Weights (draft: %s)" % e.get("kind"), e["total_bytes"], "%s (%s)" % (H_MODEL, "Draft profile"),
                          "Total bytes of the draft directory; sharing of embedding/lm_head with the goal is unverified in the single server (upper bound)")
        else:
            unb.append("Draft %r without draft profile: weights not calculated" % spec)

    kv_tokens = int(v.get("kv_tokens") or 0)
    dtype = str(v.get("kv_dtype") or "auto")
    cell, cell_note = _cell_for(F, dtype)
    kv_main = 0.0
    kv_bpt = 0.0  # Bytes je Token, Haupt-Pool + Draft
    if F["n_attn"]:
        if cell is None:
            unb.append(cell_note)
        else:
            kv_bpt_main = cell * F["n_attn"]
            kv_main = add("KV pool (main model)", kv_bpt_main * kv_tokens, F["src"]["cell"],
                          "%d tokens x %d attention layers x %.0f B (%s)" % (kv_tokens, F["n_attn"], cell, cell_note))
            kv_bpt += kv_bpt_main
            if F["kv_sliding"]:
                notes.append("Sliding-window layers of the main model are NOT deducted (upper bound)")
    if draft_kind == "nextn" and cell is not None:
        per_tok = cell * F["mtp_layers"]
        kv_draft = add("KV pool (draft: MTP)", per_tok * kv_tokens, F["src"]["cell"],
                       "%d tokens x %d MTP layers x %.0f B (MTP layer = full attention layer, model_profile.estimate_draft)" % (kv_tokens, F["mtp_layers"], cell))
        kv_bpt += per_tok
    elif draft_kind == "external" and F["ext"] and F["ext"].get("cell"):
        e = F["ext"]
        ec = e["cell"].get("fp8_e4m3" if dtype.startswith("fp8") else "auto")
        if ec is not None and e.get("n_attn"):
            tok = kv_tokens
            note = "%d tokens" % kv_tokens
            if e.get("window") and e.get("window_layers") == e.get("n_attn"):
                tok = min(kv_tokens, int(e["window"]))
                note = "min(%d tokens, sliding window %d)" % (kv_tokens, e["window"])
            kv_draft = add("KV pool (draft: %s)" % e.get("kind"), ec * e["n_attn"] * tok, "%s (Draft profile)" % H_MODEL,
                           "%s x %d Layer x %.0f B" % (note, e["n_attn"], ec))
            if tok == kv_tokens:
                kv_bpt += ec * e["n_attn"]
        else:
            unb.append("Draft KV cell not in the draft profile")

    slots = int(v.get("slots") or 0)
    mamba_main = mamba_spec = 0.0
    seats = int(v.get("seats") or 1)
    floor_slots = (MAMBA_SLOTS_PER_REQ_NO_RADIX if goals.get("disable_radix") else MAMBA_SLOTS_PER_REQ_RADIX) * seats
    if F["n_lin"] and F["per_req"] is not None:
        mamba_main = add("Mamba state pool", F["per_req"] * slots, F["src"]["state"],
                         "%d slots x %.2f MiB (conv + ssm of all %d linear layers, one slot)" % (slots, F["per_req"] / MIB, F["n_lin"]))
        if draft_kind:
            D = int(v.get("spec_draft_tokens") or v.get("spec_block") or 0)
            ratio = MAMBA_SLOTS_PER_REQ_NO_RADIX if goals.get("disable_radix") else MAMBA_SLOTS_PER_REQ_RADIX
            capped = min(seats, slots // ratio) if ratio else seats
            mamba_spec = add("Mamba intermediate states (speculation)", F["per_req"] * capped * D, F["src"]["state"],
                             "min(max-running-requests %d, slots/%d) x %d draft tokens x %.2f MiB (model_runner_kv_cache_mixin.py:2736-2745)" % (seats, ratio, D, F["per_req"] / MIB))

    host = 0.0
    host_mib = goals.get("host_ram_mib")
    if card["unified"] and v.get("hicache") and host_mib:
        host = add("HiCache host pool (same memory)", float(host_mib) * MIB, H_GOAL,
                   "APU: device and host share the memory; the host budget of the goal counts against the addressable ceiling")

    static_sum = w_main + w_draft + kv_main + kv_draft + mamba_main + mamba_spec
    # Reserve and static budget (server_args.py:14538-14541: fraction = (gpu_mem - reserved) / gpu_mem)
    cps = int(v.get("cps") or 0)
    pf_max = cps
    if v.get("context"):
        pf_max = min(pf_max, int(v["context"]))
    if kv_tokens:
        pf_max = min(pf_max, kv_tokens)
    reserve_need = goals.get("reserve_mib")
    reserve_src = H_GOAL
    if reserve_need is None:
        reserve_need = reserve_mib(total, cps, int(v.get("max_bs") or 1), len(prefill_graph_sizes(max(pf_max, 0))), cuda=card["platform"] == "cuda")
        reserve_src = "ServerArgs heuristic (server_args.py:14509-14536)"
    fraction = v.get("fraction")
    # Static budget as the runtime computes it: fraction x free memory BEFORE the load (not x card); context + driver come before.
    pre, overhead, overhead_src, overhead_default = pre_load_free(card, goals)
    add("CUDA context + driver (occupied before loading, not in the static budget)", overhead * MIB, overhead_src,
        "Card %.0f MiB - free memory before loading %.0f MiB (model_runner.py:2301 pre_model_load_memory); reduces the budget, not the reserve" % (total, pre))
    budget = float(fraction) * pre if fraction is not None else None
    # APU: the host pool resides in the same memory and narrows the fraction (_plan_values); it is NO reserve.
    reserve_given = (pre - budget - host) if budget is not None else None
    checks: List[Dict[str, Any]] = []
    if budget is None:
        checks.append({"code": "FIT-RESERVE", "ok": False,
                       "text": "Reserve %.0f MiB (%s) leaves no fraction of the free memory %.0f MiB (card %.0f MiB - context/driver %.0f MiB) for --mem-fraction-static" % (reserve_need, reserve_src, pre, total, overhead)})
    else:
        ok_static = static_sum <= budget + 1e-6
        checks.append({"code": "FIT-STATIC", "ok": ok_static,
                       "text": ("Weights + draft + KV + Mamba %.0f MiB %s static budget %.0f MiB (= --mem-fraction-static %.3f x free memory before loading %.0f MiB = card %.0f - context/driver %.0f)%s"
                                % (static_sum, "<=" if ok_static else ">", budget, fraction, pre, total, overhead,
                                   "" if ok_static else "; %.0f MiB are missing" % (static_sum - budget)))})
        ok_res = reserve_given + 1e-6 >= reserve_need
        checks.append({"code": "FIT-RESERVE", "ok": ok_res,
                       "text": ("Reserve %.0f MiB (= (1 - fraction) x free memory%s) %s need %.0f MiB (%s)" % (reserve_given, " - host pool" if host else "", ">=" if ok_res else "<", reserve_need, reserve_src))})
        usable_eff = usable - overhead - host
        if usable < total or host:
            ok_card = budget <= usable_eff + 1e-6
            checks.append({"code": "FIT-CARD", "ok": ok_card,
                           "text": "static budget %.0f MiB %s addressable ceiling %.0f MiB%s" % (
                               budget, "<=" if ok_card else ">", usable_eff, " (minus context/driver %.0f MiB%s)" % (overhead, ", host pool %.0f MiB" % host if host else ""))})
    if v.get("context") and kv_tokens:
        ok_ctx = int(v["context"]) <= kv_tokens
        checks.append({"code": "FIT-CTX", "ok": ok_ctx, "text": "Context %d tokens %s KV pool %d tokens" % (int(v["context"]), "<=" if ok_ctx else ">", kv_tokens)})
    if F["n_lin"]:
        ok_floor = slots >= floor_slots
        checks.append({"code": "MAMBA-FLOOR", "ok": ok_floor,
                       "text": "Mamba slots %d %s lower bound %d (%d requests x %d slots; mamba_pool_floor.py:264)" % (
                           slots, ">=" if ok_floor else "<", floor_slots, seats, floor_slots // max(seats, 1))})
    if v.get("context") and F["maxpos"] and int(v["context"]) > F["maxpos"]:
        notes.append("Context %d is above max_position_embeddings %d of the model: rope extension is unverified" % (int(v["context"]), F["maxpos"]))
    if F["family"] == "moe":
        notes.append("MoE in the single server: all experts must be on the card (no expert offload in this form); partial offloading is a matter for the pdflip launcher (N>=2)")
    if overhead_default:
        notes.append("Context + driver %.0f MiB are the default value (unverified on the single server): the static budget is fraction x (card - context/driver); set the measured pre_model_load_memory as goals['pre_load_free_mib']" % overhead)
    if card["unified"]:
        notes.append("APU: device and host share the memory; torch total memory of the APU is assumed here = addressable ceiling (unverified on the rig)")
    out = {"passt": all(c["ok"] for c in checks) and not unb, "line_items": line_items, "statisch_summe_mib": round(static_sum, 1),
           "statisch_budget_mib": round(budget, 1) if budget is not None else None,
           "reserve_bedarf_mib": round(reserve_need, 1), "reserve_herkunft": reserve_src,
           "reserve_gegeben_mib": round(reserve_given, 1) if reserve_given is not None else None,
           "pre_load_free_mib": round(pre, 1), "context_driver_mib": round(overhead, 1), "kontext_treiber_herkunft": overhead_src,
           "kontext_treiber_standard": overhead_default,
           "checks": checks, "notes": notes, "unverified": unb,
           "kv_bytes_je_token": kv_bpt, "mamba_floor_slots": floor_slots,
           "_numbers": {"w_main": w_main, "w_draft": w_draft, "mamba_spec": mamba_spec, "kv_main": kv_main, "kv_draft": kv_draft, "mamba_main": mamba_main, "host": host}}
    if budget is not None:
        d = budget - static_sum
        out["free_mib" if d >= 0 else "missing_mib"] = round(abs(d), 1)
    return out


# ===========================================================================
# Derivation of the proposal
# ===========================================================================


def _defaults_goals(goals: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    g = {"context_tokens": None, "kv_tokens": None, "seats": 1, "draft": "auto", "kv_dtype": None, "vision": False, "host_ram_mib": None,
         "chunked_prefill_size": None, "reserve_mib": None, "disable_radix": False, "pre_load_free_mib": None}
    for k, val in (goals or {}).items():
        if k not in g:
            raise ProposeSingleError("unknown goal %r (known: %s)" % (k, ", ".join(sorted(g))))
        g[k] = val
    if int(g["seats"]) < 1:
        raise ProposeSingleError("seats must be >= 1")
    return g


def _plan_values(F: Mapping[str, Any], card: Mapping[str, Any], g: Mapping[str, Any], dtype: str, draft: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Minimum values (KV = target context, Mamba = lower bound) for ONE stage of the ladder; if it fits, the rest is distributed."""
    total, usable = float(card["total_mib"]), float(card["usable_mib"])
    pre, overhead, _, _ = pre_load_free(card, g)
    cps_tier, bs_tier = capacity_tier(total)
    cps = int(g["chunked_prefill_size"] or cps_tier)
    seats = int(g["seats"])
    ctx = int(g["context_tokens"] or (min(F["maxpos"], DEFAULT_CONTEXT_TOKENS) if F["maxpos"] else DEFAULT_CONTEXT_TOKENS))
    host = g.get("host_ram_mib")
    hicache = bool(host) and float(host) > 0
    page = HICACHE_PAGE_SIZE if hicache else 1
    kv_goal = _ceil_to(int(g["kv_tokens"] or ctx), page)
    v: Dict[str, Any] = {
        "model_path": F["path"], "no_vision": bool(F["vision"] and not g["vision"]), "kv_dtype": dtype, "context": ctx, "kv_tokens": kv_goal, "seats": seats,
        "cps": cps, "max_bs": min(bs_tier, max(seats, 1)), "hicache": hicache, "page_size": page if hicache else None,
        "slots": (MAMBA_SLOTS_PER_REQ_NO_RADIX if g["disable_radix"] else MAMBA_SLOTS_PER_REQ_RADIX) * seats if F["n_lin"] else None,
        "spec_algo": None, "spec_steps": None, "spec_topk": None, "spec_draft_tokens": None, "spec_draft_path": None, "spec_block": None,
        "hicache_ratio": None,
    }
    if draft == "nextn":
        v.update(spec_algo="NEXTN", spec_steps=NEXTN_STEPS, spec_topk=NEXTN_TOPK, spec_draft_tokens=NEXTN_DRAFT_TOKENS)
    elif draft == "external":
        e = F["ext"] or {}
        block = e.get("block_size")
        v.update(spec_algo="DFLASH", spec_draft_path=e.get("path"), spec_block=int(block) if block else None)
    reserve = g["reserve_mib"]
    if reserve is None:
        reserve = reserve_mib(total, cps, v["max_bs"], len(prefill_graph_sizes(min(cps, ctx, kv_goal))), cuda=card["platform"] == "cuda")
    host_unified = float(host) if (card["unified"] and hicache) else 0.0
    # The runtime applies the fraction to the free memory BEFORE loading (pre_model_load_memory, model_runner_kv_cache_mixin.py:959-962), not to
    # the card: budget = f x pre, reserve (slack) = pre x (1 - f).  Intended: budget = ceiling - context/driver - host pool - reserve.
    f = _floor3(min(0.99, (usable - overhead - host_unified - reserve) / pre)) if pre > 0 else 0.0
    v["fraction"] = f if f > 0 else None
    return v, {"reserve": reserve, "pre": pre, "overhead": overhead, "ctx": ctx, "kv_goal": kv_goal, "page": page, "host_unified": host_unified}


def _spend_rest(F: Mapping[str, Any], card: Mapping[str, Any], g: Mapping[str, Any], v: Dict[str, Any], aux: Mapping[str, Any]) -> None:
    """Remaining Rule Dense (K4, Plan §1.2): what remains in the static budget beyond the required goes in the ServerArgs ratio
    ``mamba_full_memory_ratio`` (0.9, server_args.py:4405) to Mamba slots and KV tokens; without Mamba all to KV."""
    acc = account(F, card, v, g)
    if v.get("fraction") is None or not acc["passt"]:
        return
    slack = acc["statisch_budget_mib"] - acc["statisch_summe_mib"]
    if slack <= 0 or not acc["kv_bytes_je_token"]:
        return
    has_mamba = bool(F["n_lin"] and F["per_req"])
    kv_share = slack / (1.0 + MAMBA_FULL_MEMORY_RATIO) if has_mamba else slack
    extra = int(kv_share * MIB // acc["kv_bytes_je_token"])
    page = int(aux["page"])
    new_tokens = _floor_to(v["kv_tokens"] + extra, page)
    spent = (new_tokens - v["kv_tokens"]) * acc["kv_bytes_je_token"] / MIB
    v["kv_tokens"] = new_tokens
    if has_mamba:
        rest = slack - spent
        v["slots"] = int(v["slots"]) + int(rest * MIB // F["per_req"])


def derive(F: Mapping[str, Any], card: Mapping[str, Any], g: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Value set + helper sizes + ladder steps + computation.  Ladder, if the target does not fit (in this order, only where the target allows it):
    (1) KV fp8 instead of model dtype, (2) drop draft.  The context is NEVER silently cut (it is the target); ``max_context_tokens_fit`` names what fits."""
    # Draft-Wahl
    draft_goal = g["draft"]
    nextn_ok = bool(F["mtp_found"])
    ext_ok = bool(F["ext"] and F["ext"].get("total_bytes") is not None and str(F["ext"].get("kind")) in ("dflash", "dflash2"))
    draft: Optional[str] = None
    if draft_goal in ("auto", "on", "nextn", "external"):
        if draft_goal in ("auto", "on", "external") and ext_ok:
            draft = "external"
        elif draft_goal in ("auto", "on", "nextn") and nextn_ok:
            draft = "nextn"
    dtype_goal = g["kv_dtype"]
    dtype = dtype_goal or "auto"
    relax: List[Dict[str, Any]] = []
    while True:
        v, aux = _plan_values(F, card, g, dtype, draft)
        acc = account(F, card, v, g)
        if acc["passt"]:
            break
        if dtype_goal is None and dtype == "auto" and F["cell"].get("fp8_e4m3") is not None:
            relax.append({"schritt": "KV dtype fp8_e4m3", "reason": "with the model dtype %.0f MiB are missing (KV %.0f MiB)" % (acc.get("missing_mib", 0.0), acc["_numbers"]["kv_main"])})
            dtype = "fp8_e4m3"
            continue
        if draft is not None and draft_goal == "auto":
            relax.append({"schritt": "Draft omitted", "reason": "%.0f MiB are missing; the draft costs %.0f MiB of weights + %.0f MiB KV + %.0f MiB speculation state"
                          % (acc.get("missing_mib", 0.0), acc["_numbers"]["w_draft"], acc["_numbers"]["kv_draft"], acc["_numbers"]["mamba_spec"])})
            draft = None
            continue
        break
    if acc["passt"]:
        _spend_rest(F, card, g, v, aux)
    # HiCache ratio after the final KV pool
    if v.get("hicache"):
        kv_main_mib = (v["kv_tokens"] * F["cell"].get(("fp8_e4m3" if str(v["kv_dtype"]).startswith("fp8") else "auto"), 0.0) * F["n_attn"]) / MIB
        host = float(g["host_ram_mib"])
        ratio = _floor_to(host / kv_main_mib * 100.0, 1) / 100.0 if kv_main_mib > 0 else 0.0
        if ratio < HICACHE_MIN_RATIO:
            v["hicache"] = False
            v["page_size"] = None
            v["hicache_ratio"] = None
            aux = dict(aux, hicache_skipped="Host budget %.0f MiB = %.3f x KV pool %.0f MiB < %.2f" % (host, ratio, kv_main_mib, HICACHE_MIN_RATIO))
        else:
            v["hicache_ratio"] = ratio
            aux = dict(aux, host_kv_mib=round(ratio * kv_main_mib, 1), kv_main_mib=round(kv_main_mib, 1))
        # (Page size was already included in the KV tokens; if HiCache drops out, the pool stays evenly divisible by 64 -- harmless.)
    acc = account(F, card, v, g)
    return v, aux, relax, acc


def max_context_fit(F: Mapping[str, Any], card: Mapping[str, Any], v: Mapping[str, Any], g: Mapping[str, Any]) -> Optional[int]:
    """Largest context (tokens) that the KV pool holds given the remaining values of ``v`` and the static budget of ``v``; ``None`` = not computable."""
    if v.get("fraction") is None:
        return None
    probe = dict(v, kv_tokens=0)
    acc = account(F, card, probe, g)
    if acc["unverified"] or not acc["kv_bytes_je_token"]:
        return None
    room = acc["statisch_budget_mib"] - acc["statisch_summe_mib"]
    tokens = max(0, int(room * MIB // acc["kv_bytes_je_token"]))
    page = int(v.get("page_size") or 1)
    tokens = _floor_to(tokens, page)
    return min(tokens, F["maxpos"]) if F["maxpos"] else tokens


# ===========================================================================
# Eintraege
# ===========================================================================


def _entry(flag: str, value: Any, source: str, rationale: str, *, verdict_state: str = V_OK, code: Optional[str] = None, reason: str = "",
           state: str = Z_PROPOSED) -> Dict[str, Any]:
    return {"flag": flag, "value": value, "source": source, "state": state, "rationale": rationale,
            "verdict": {"state": verdict_state, "code": code, "reason": reason, "art": VERDICT_ART, "parse": "nicht geprüft"}}


def _fmt(x: float) -> str:
    return "%.0f" % x


def build_entries(F: Mapping[str, Any], card: Mapping[str, Any], g: Mapping[str, Any], v: Mapping[str, Any], aux: Mapping[str, Any],
                  relax: Sequence[Mapping[str, Any]], acc: Mapping[str, Any]) -> List[Dict[str, Any]]:
    n = acc["_numbers"]
    failing = {c["code"]: c["text"] for c in acc["checks"] if not c["ok"]}
    fit_state = V_NO if failing else (V_UNK if acc["unverified"] else V_OK)
    fit_code = "+".join(sorted(failing)) if failing else None
    fit_reason = " | ".join(failing.values()) if failing else ("; ".join(acc["unverified"]) if acc["unverified"] else "")
    out: Dict[str, Dict[str, Any]] = {}
    out["--model-path"] = _entry("--model-path", v["model_path"], "%s (%s)" % (H_MODEL, "Path"), "Model folder of profile %s (format %s, %s)" % (F["id"], F["format"], F["family"]))
    if F["vision"]:
        out["--no-enable-multimodal"] = _entry(
            "--no-enable-multimodal", True if v["no_vision"] else None, H_GOAL if v["no_vision"] else H_DEFAULT,
            ("Vision tower off: saves %s MiB of weights (%s); server_args.py:1061-1076 names 879 MiB measured (boot weg2xsn27)" % (_fmt(F["visual_bytes"] / MIB), F["src"]["visual"]))
            if v["no_vision"] else "Goal 'vision': vision tower stays loaded (%s MiB)" % _fmt(F["visual_bytes"] / MIB))
    dtype = str(v["kv_dtype"])
    dreason = "Model dtype (auto)" if dtype == "auto" else "fp8"
    if relax and any(r["schritt"].startswith("KV dtype") for r in relax):
        dreason = "Ladder: " + next(r["reason"] for r in relax if r["schritt"].startswith("KV dtype"))
    elif g["kv_dtype"]:
        dreason = "Goal"
    out["--kv-cache-dtype"] = _entry("--kv-cache-dtype", dtype, H_GOAL if g["kv_dtype"] else H_RULE,
                                     "%s; KV cell %s B per attention layer and token (%s)" % (dreason, _fmt(_cell_for(F, dtype)[0] or 0), F["src"]["cell"]))
    out["--context-length"] = _entry("--context-length", v["context"], H_GOAL if g["context_tokens"] else H_RULE,
                                     ("Goal context" if g["context_tokens"] else "Standard goal min(max_position_embeddings %d, %d) (MiniCPM-V-4_6.mdx:63)" % (F["maxpos"], DEFAULT_CONTEXT_TOKENS)),
                                     verdict_state=V_NO if "FIT-CTX" in failing else V_OK, code="FIT-CTX" if "FIT-CTX" in failing else None, reason=failing.get("FIT-CTX", ""))
    out["--max-total-tokens"] = _entry("--max-total-tokens", v["kv_tokens"], H_RULE,
                                       "KV pool: obligation %d tokens (goal) + rest in the ratio %.1f to Mamba (server_args.py:4405); page size %d; %s MiB" % (
                                           aux["kv_goal"], MAMBA_FULL_MEMORY_RATIO, aux["page"], _fmt(n["kv_main"] + n["kv_draft"])),
                                       verdict_state=fit_state if v["kv_tokens"] else V_UNK, code=fit_code, reason=fit_reason)
    out["--max-running-requests"] = _entry("--max-running-requests", v["seats"], H_GOAL, "Goal 'seats at the same time' (default 1)")
    fr = v.get("fraction")
    out["--mem-fraction-static"] = _entry(
        "--mem-fraction-static", fr, H_RULE,
        ("(ceiling %s MiB - context/driver %s MiB - reserve %s MiB) / free memory before loading %s MiB, rounded down to 3 digits -- the runtime applies the fraction to pre_model_load_memory (model_runner_kv_cache_mixin.py:959-962), not to the card (deviation from server_args.py:14538-14541, which divides by the card); reserve from %s%s" % (
            _fmt(card["usable_mib"] - aux["host_unified"]), _fmt(aux["overhead"]), _fmt(aux["reserve"]), _fmt(aux["pre"]), acc["reserve_herkunft"],
            "; host pool %s MiB deducted (APU)" % _fmt(aux["host_unified"]) if aux["host_unified"] else ""))
        if fr is not None else "Reserve %s MiB (+ context/driver %s MiB) exceeds the card: no fraction possible" % (_fmt(aux["reserve"]), _fmt(aux["overhead"])),
        verdict_state=fit_state if fr is not None else V_NO, code=fit_code if fr is not None else "FIT-RESERVE", reason=fit_reason if fr is not None else "Reserve larger than the card")
    if F["n_lin"] and v.get("slots") is not None:
        out["--max-mamba-cache-size"] = _entry(
            "--max-mamba-cache-size", v["slots"], H_RULE,
            "Lower bound %d (= %d requests x %d slots, mamba_pool_floor.py:264) + rest; per slot %s MiB (%s)" % (
                acc["mamba_floor_slots"], v["seats"], acc["mamba_floor_slots"] // max(v["seats"], 1), _fmt((F["per_req"] or 0) / MIB), F["src"]["state"]),
            verdict_state=fit_state, code=fit_code, reason=fit_reason)
    out["--chunked-prefill-size"] = _entry("--chunked-prefill-size", v["cps"], H_GOAL if g["chunked_prefill_size"] else H_DEFAULT,
                                           "Card class %s MiB (server_args.py:12767-12837); determines the activation reserve" % _fmt(card["total_mib"]))
    out["--cuda-graph-max-bs-decode"] = _entry("--cuda-graph-max-bs-decode", v["max_bs"], H_RULE,
                                               "min(card class default, max-running-requests): larger decode graphs would never be used, their reserve grows with max_bs (server_args.py:14847); canonical name, '--cuda-graph-max-bs' is a deprecated alias (server_args.py:19969-19977)")
    out["--enable-hierarchical-cache"] = _entry(
        "--enable-hierarchical-cache", True if v["hicache"] else None, H_GOAL if v["hicache"] else H_UNKNOWN,
        "Host budget %s MiB present (goal)" % _fmt(float(g.get("host_ram_mib") or 0)) if v["hicache"] else
        ("HiCache off: " + aux["hicache_skipped"] if aux.get("hicache_skipped") else "no host RAM budget in the goal (host_ram_mib): HiCache not proposed"),
        state=Z_PROPOSED if v["hicache"] or aux.get("hicache_skipped") else Z_UNVERIFIED)
    if v["hicache"]:
        out["--hicache-ratio"] = _entry("--hicache-ratio", v["hicache_ratio"], H_RULE,
                                        "Host budget %s MiB / device KV pool %s MiB (main model only; whether the draft pool is included is unverified) -> host KV %s MiB"
                                        % (_fmt(float(g.get("host_ram_mib") or 0)), _fmt(aux.get("kv_main_mib", 0.0)), _fmt(aux.get("host_kv_mib", 0.0))))
        out["--page-size"] = _entry("--page-size", v["page_size"], "%s (hicache_best_practices.mdx:16)" % H_DOC, "HiCache recommendation of the docs: page size 64; the KV pool is rounded to a multiple")
    if v.get("spec_algo"):
        src_d = "Docs (Qwen3.5.mdx:245-248)" if str(v["spec_algo"]).upper() == "NEXTN" else "Draft profile"
        why = ("Draft: MTP head in the checkpoint (%s MiB, %s); NEXTN form of the cookbook" % (_fmt(F["mtp_bytes"] / MIB), F["src"]["mtp"])
               if str(v["spec_algo"]).upper() == "NEXTN" else "Draft: separate directory (%s)" % (F["ext"] or {}).get("kind"))
        out["--speculative-algorithm"] = _entry("--speculative-algorithm", v["spec_algo"], src_d, why)
        if str(v["spec_algo"]).upper() == "NEXTN":
            out["--speculative-num-steps"] = _entry("--speculative-num-steps", v["spec_steps"], src_d, "Cookbook form (Qwen3.5.mdx:246)")
            out["--speculative-eagle-topk"] = _entry("--speculative-eagle-topk", v["spec_topk"], src_d, "linear chain, topk 1 (Qwen3.5.mdx:247)")
            out["--speculative-num-draft-tokens"] = _entry("--speculative-num-draft-tokens", v["spec_draft_tokens"], src_d, "Cookbook form (Qwen3.5.mdx:248); speculation intermediate states calculate with this D")
        else:
            out["--speculative-draft-model-path"] = _entry("--speculative-draft-model-path", v["spec_draft_path"], "%s (Draft profile)" % H_MODEL, "Path of the draft directory")
            if v.get("spec_block"):
                out["--speculative-dflash-block-size"] = _entry("--speculative-dflash-block-size", v["spec_block"], "%s (dflash_config.block_size)" % H_MODEL, "Verification window of the draft")
    else:
        reason = ("no draft available (MTP head/draft profile missing)" if g["draft"] != "off" and not F["mtp_found"] and not F["ext"]
                  else ("Goal: no draft" if g["draft"] == "off" else "Ladder: " + next((r["reason"] for r in relax if r["schritt"].startswith("Draft")), "not chosen")))
        out["--speculative-algorithm"] = _entry("--speculative-algorithm", None, H_RULE, "no draft: " + reason, state=Z_PROPOSED)
    return [out[k] for k in _ORDER if k in out]


def _apply_overrides(entries: List[Dict[str, Any]], overrides: Mapping[str, Any], proposed: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Marks the overridden entries (``proposed`` = the suggested values per flag); the verdicts come from the newly computed fit."""
    by = {e["flag"]: e for e in entries}
    for flag, val in overrides.items():
        if flag in by:
            e = by[flag]
            e["rationale"] = "overridden (proposed was %r): %s" % (proposed.get(flag), e["rationale"])
            e["value"], e["source"], e["state"] = val, H_OVERRIDE, Z_OVERRIDDEN
        else:
            entries.append(_entry(flag, val, H_OVERRIDE, "overridden: the single card calculation does not know this flag; only the ServerArgs parse checks it",
                                  verdict_state=V_UNK, reason="not in the fit calculation", state=Z_OVERRIDDEN))
    return entries


# ===========================================================================
# Public function
# ===========================================================================


def propose_single(model_profile: Mapping[str, Any], card: Mapping[str, Any], goals: Optional[Mapping[str, Any]] = None, *,
                   draft_profile: Optional[Mapping[str, Any]] = None, overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Proposal of the SingleCard form from ``model_profile`` (``flliper.model/1``) and ``card`` (:func:`normalize_card`).

    ``goals`` (all optional): ``context_tokens`` (default min(model maximum, 131072)), ``kv_tokens`` (default = context), ``seats`` (default 1),
    ``draft`` ``auto|on|off|nextn|external`` (default auto: use MTP head or draft profile if it fits), ``kv_dtype`` (``None`` = the planner chooses;
    ``auto`` = model dtype, ``fp8_e4m3`` ...), ``vision`` (default ``False``), ``host_ram_mib`` (HiCache host budget; no HiCache without a spec),
    ``chunked_prefill_size``, ``reserve_mib`` (measured reserve instead of the ServerArgs heuristic), ``disable_radix``,
    ``pre_load_free_mib`` (measured ``pre_model_load_memory`` in MiB, 0 < value <= card; without spec card - ``CONTEXT_OVERHEAD_DEFAULT_MIB``, unverified).
    ``overrides``: ``{flag: value}`` -- every value is settable; the fit is computed ANEW with the overridden values."""
    c = normalize_card(card)
    F = model_facts(model_profile, draft_profile)
    g = _defaults_goals(goals)
    v, aux, relax, acc = derive(F, c, g)
    entries = build_entries(F, c, g, v, aux, relax, acc)
    proposed = {e["flag"]: e["value"] for e in entries}
    unb: List[str] = list(F["unverified"]) + list(acc["unverified"])
    if overrides:
        v2 = dict(v)
        for flag, val in overrides.items():
            key = _FLAG_KEYS.get(flag)
            if key:
                v2[key] = val
                if flag == "--enable-hierarchical-cache":
                    v2["hicache"] = bool(val)
        if "--speculative-algorithm" in overrides and not overrides["--speculative-algorithm"]:
            v2.update(spec_algo=None, spec_steps=None, spec_topk=None, spec_draft_tokens=None, spec_draft_path=None, spec_block=None)
        # The reserve follows the overridden values in account(); the fraction stays the proposed one, FIT-RESERVE shows a gap.
        acc = account(F, c, v2, g)
        v = v2
        entries = build_entries(F, c, g, v, aux, relax, acc)
        entries = _apply_overrides(entries, overrides, proposed)
    borrowed = [k for k, lab in F["src"].items() if "unverified" in lab or "unverified" in lab] + (["Card"] if any(w in str(c.get("total_src")) + str(c.get("usable_src")) for w in ("unverified", "unverified")) else [])
    if borrowed:
        for e in entries:
            if e["state"] == Z_PROPOSED and e["value"] is not None and (e["flag"] in _FIT_FLAGS or e["flag"] in ("--kv-cache-dtype", "--hicache-ratio", "--speculative-algorithm") or "unverified" in e["source"] or "unverified" in e["source"]):
                e["state"] = Z_UNVERIFIED
                e["rationale"] += " [borrowed, unverified: %s]" % ", ".join(borrowed)
    if acc["kontext_treiber_standard"]:
        # The context/driver item is a borrowed default value; everything that depends on the static budget carries that (only if not already overridden).
        for e in entries:
            if e["flag"] in ("--mem-fraction-static", "--max-total-tokens", "--max-mamba-cache-size", "--hicache-ratio") and e["value"] is not None:
                if e["state"] == Z_PROPOSED:
                    e["state"] = Z_UNVERIFIED
                e["rationale"] += " [context + driver %s MiB assumed, unverified on the single server; goals pre_load_free_mib replaces it]" % _fmt(acc["context_driver_mib"])
    max_ctx = max_context_fit(F, c, v, g)
    fit = {k: val for k, val in acc.items() if not k.startswith("_")}
    fit["max_context_tokens_fit"] = max_ctx
    fit["passt"] = bool(acc["passt"])
    nums = acc["_numbers"]
    if fit["passt"]:
        verdict = {"state": "passt", "art": VERDICT_ART,
                   "text": "fits: static %s of %s MiB (= fraction x free before loading; context/driver %s MiB%s; weights %s, draft %s, KV %s, Mamba %s + %s speculation), %s MiB free; reserve %s MiB; context up to %s tokens" % (
                       _fmt(fit["statisch_summe_mib"]), _fmt(fit["statisch_budget_mib"] or 0), _fmt(fit["context_driver_mib"]),
                       " assumed, unverified" if fit["kontext_treiber_standard"] else " (goal)", _fmt(nums["w_main"]), _fmt(nums["w_draft"]),
                       _fmt(nums["kv_main"] + nums["kv_draft"]), _fmt(nums["mamba_main"]), _fmt(nums["mamba_spec"]), _fmt(fit.get("free_mib", 0.0)),
                       _fmt(fit["reserve_gegeben_mib"] or 0), max_ctx if max_ctx is not None else "?")}
    elif acc["unverified"] and not any(not ch["ok"] for ch in acc["checks"]):
        verdict = {"state": "unverified", "art": VERDICT_ART, "text": "cannot be calculated: " + "; ".join(acc["unverified"])}
    else:
        failing = [ch["text"] for ch in acc["checks"] if not ch["ok"]]
        verdict = {"state": "passt nicht", "art": VERDICT_ART,
                   "text": "does not fit: " + " | ".join(failing) + ("; items: weights %s + draft %s + KV %s + Mamba %s + speculation %s MiB; with these values the KV pool holds %s tokens of context" % (
                       _fmt(nums["w_main"]), _fmt(nums["w_draft"]), _fmt(nums["kv_main"] + nums["kv_draft"]), _fmt(nums["mamba_main"]), _fmt(nums["mamba_spec"]),
                       max_ctx if max_ctx is not None else "?"))}
    if acc["kontext_treiber_standard"]:
        unb.append("CUDA context + driver %.0f MiB (default value, measurement in the launcher format launcher.py:253): unverified on the single server; goals['pre_load_free_mib'] = measured pre_model_load_memory"
                   % acc["context_driver_mib"])
    unb.append("ServerArgs.__post_init__ (device detection, compatibility refusals) has not run: needs an accelerator; argparse parse only (serverargs_parse)")
    if c["unified"]:
        unb.append("APU memory model (torch total memory = addressable ceiling) unverified on the rig")
    argv: List[str] = []
    for e in entries:
        if e["value"] is None:
            continue
        argv.append(e["flag"])
        if e["value"] is not True:
            argv.append(str(e["value"]))
    return {"schema": SCHEMA, "form": FORM, "n_cards": 1, "verdikt_art": VERDICT_ART,
            "card": c, "goals": {k: val for k, val in g.items()}, "modell": {"id": F["id"], "path": F["path"], "format": F["format"], "family": F["family"]},
            "flags": entries, "fit": fit, "verdict": verdict, "relaxations": relax, "argv": argv, "parse": None, "unverified": unb}


# ===========================================================================
# Ausfuehrbarkeit: ServerArgs-Parse im Kindprozess
# ===========================================================================

_PARSE_SCRIPT = r'''
import argparse, json, sys
sys.path.insert(0, sys.argv[1])
batch = json.loads(sys.stdin.read())
def emit(obj):
    sys.stdout.write("\nFLLIPER_PARSE_JSON:" + json.dumps(obj) + "\n")
try:
    from flliper.srt.server_args import ServerArgs
except BaseException as e:
    emit({"available": False, "error": "%s: %s" % (type(e).__name__, e)}); sys.exit(0)
class _P(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)
res = []
for argv in batch:
    p = _P(prog="flliper serve")
    ServerArgs.add_cli_args(p)
    row = {"ok": True, "error": None, "flags": {}}
    try:
        ns = p.parse_args(argv)
        for tok in argv:
            if tok.startswith("--") and tok in p._option_string_actions:
                act = p._option_string_actions[tok]
                val = getattr(ns, act.dest, None)
                try:
                    json.dumps(val)
                except TypeError:
                    val = str(val)
                row["flags"][tok] = {"dest": act.dest, "value": val, "deprecated": type(act).__name__.startswith("Deprecated")}
    except BaseException as e:
        row = {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "flags": {}}
    res.append(row)
emit({"available": True, "results": res})
'''


def _tree_python_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(os.path.dirname(here)))


def serverargs_parse_batch(argvs: Sequence[Sequence[str]], *, tree_python: Optional[str] = None, python: Optional[str] = None,
                           timeout_s: float = 180.0) -> Dict[str, Any]:
    """argparse parse of ``ServerArgs.add_cli_args`` in the CHILD PROCESS (import ~8 s, no GPU access: ``CUDA_VISIBLE_DEVICES`` empty).

    ``{"available": bool, "results": [{"ok", "error", "flags": {flag: {"dest","value","deprecated"}}}], "error"}``; ``available=False`` means
    "not checked" (flliper not importable, timeout) -- never "ok"."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    try:
        cp = subprocess.run([python or sys.executable, "-c", _PARSE_SCRIPT, tree_python or _tree_python_dir()], input=json.dumps([list(a) for a in argvs]),
                            capture_output=True, text=True, timeout=timeout_s, env=env)
    except (OSError, subprocess.SubprocessError) as e:
        return {"available": False, "error": "%s: %s" % (type(e).__name__, e), "results": []}
    for line in reversed(cp.stdout.splitlines()):
        if line.startswith("FLLIPER_PARSE_JSON:"):
            return json.loads(line[len("FLLIPER_PARSE_JSON:"):])
    return {"available": False, "error": "no parse result (rc=%s): %s" % (cp.returncode, (cp.stderr or "")[-300:]), "results": []}


def serverargs_parse(argv: Sequence[str], **kw: Any) -> Dict[str, Any]:
    """A single parse; ``{"available", "ok", "error", "flags"}``."""
    r = serverargs_parse_batch([argv], **kw)
    if not r.get("available") or not r.get("results"):
        return {"available": False, "ok": None, "error": r.get("error"), "flags": {}}
    row = r["results"][0]
    return {"available": True, "ok": row["ok"], "error": row["error"], "flags": row["flags"]}


def apply_parse(proposal: Dict[str, Any], parse: Mapping[str, Any]) -> Dict[str, Any]:
    """Enters a parse result into the verdicts: per flag ``verdict.parse`` = ok / error / deprecated (alias); ``proposal['parse']`` = overall result."""
    proposal["parse"] = {k: parse.get(k) for k in ("available", "ok", "error")}
    for e in proposal["flags"]:
        if e["value"] is None:
            continue
        if not parse.get("available"):
            e["verdict"]["parse"] = "nicht geprüft"
            continue
        info = (parse.get("flags") or {}).get(e["flag"])
        if parse.get("ok") and info:
            e["verdict"]["parse"] = "veraltet (Alias)" if info.get("deprecated") else "ok"
        elif not parse.get("ok"):
            named = e["flag"] in str(parse.get("error") or "")
            e["verdict"]["parse"] = "Fehler" if named else "nicht geprüft"
            if named:
                e["verdict"].update(state=V_NO, code="PARSE", reason=str(parse.get("error")))
        else:
            e["verdict"]["parse"] = "nicht geprüft"
    if parse.get("available") and parse.get("ok") is False:
        proposal["verdict"] = {"state": "passt nicht", "art": VERDICT_ART + " + ServerArgs parse", "text": "ServerArgs parse refused: %s" % parse.get("error")}
    elif parse.get("available") and parse.get("ok"):
        proposal["verdict"] = dict(proposal["verdict"], art=VERDICT_ART + " + ServerArgs parse")
    return proposal


def check(proposal: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
    """Proposal + parse in one call (:func:`serverargs_parse`, then :func:`apply_parse`)."""
    return apply_parse(proposal, serverargs_parse(proposal["argv"], **kw))


def format_text(proposal: Mapping[str, Any]) -> str:
    """Short text for log/issue: verdict, items, flags."""
    lines = ["Single card %s: %s" % (proposal["card"]["name"], proposal["verdict"]["text"]), "Items (MiB):"]
    for p in proposal["fit"]["line_items"]:
        lines.append("  %-42s %9.1f  %s" % (p["name"], p["mib"], p["source"]))
    lines.append("Arguments: " + " ".join(proposal["argv"]))
    return "\n".join(lines)
