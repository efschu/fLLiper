# SPDX-License-Identifier: Apache-2.0
"""formhp-planer-rig-1026: the model geometry the Form B plan computes with, read from the CHECKPOINT -- never from this rig.

Finding 26.10.
 Every dimension the plan's computed posts use (hyper-connection mix, peer MoE
sub-chunk buffers, expert bytes per layer, the KV cell) comes from ``config.json`` and the safetensors headers of the
checkpoint being booked. ``SEED`` is the one named start value (the Qwen3.8-Flash-Next text config) for a caller that has no
checkpoint (unit tests, a dry run without the model on disk); every post priced from it says ``seed``.

Fremdprojekte: the config keys are the Hugging Face ``PretrainedConfig`` names the model's own config class reads
(``hidden_size``, ``num_experts``, ``num_experts_per_tok``, ``moe_intermediate_size``, ``hc_count``, ``hc_lowrank``, ...);
the header reader is the plan's own ``formhp_loader_plan.read_tensor_table`` (safetensors JSON headers only).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "fp8": 1, "float8_e4m3fn": 1}



#: formhp-ringplan-1110: verify rows (6 seats x 8 draft rows) a planner view assumes when it does not know the boot's seats; never a silent default
#: of a real boot (``FormHPPosts.measured_formb`` names it in the plan line and logs a warning).
UNKNOWN_SEATS_N_Q = 48

@dataclass(frozen=True)
class ModelGeometry:
    """Dimensions of the text model (the target), as its config states them."""

    hidden: int
    num_layers: int
    num_experts: int
    top_k: int
    moe_intermediate: int
    hc_count: int  # hyper-connection streams (0 = the model has no hyper-connection mix)
    hc_lowrank: int
    act_bytes: int
    attn_layers: int  # full-attention layers (they carry the KV cache)
    kv_heads: int
    head_dim: int
    indexer_kv_heads: int  # sparse-attention indexer cache per attention layer (0 = none)
    indexer_head_dim: int
    expert_layer_bytes: int = 0  # ONE expert in ONE layer as stored (safetensors headers); 0 = not read
    source: str = "unset"
    kind: str = "geometry"  # "geometry" (read from a checkpoint) | "seed" (the named start value)
    index_budget: int = 0  # QSA indexer top-k in cells (2048 on Qwen3.8-Flash-Next); 0 = not read
    index_ratio: int = 0  # QSA compress ratio (4); 0 = not read
    #: nemochonk-1219: width of the rows the routed experts read and write when it is not ``hidden`` (a latent MoE: the Form B
    #: window row, the expert matrices' H); 0 = ``hidden``
    expert_hidden: int = 0
    q_heads: int = 0  # attention q heads of the text model (config num_attention_heads); 0 = not read (the direct int8 verify then books the pack's bound)

    def kv_cell_bytes(self, kv_bytes: int = 1, int8: Optional[bool] = None, streamed: Optional[bool] = None) -> int:
        """KV bytes per token on the CARD over all attention layers: K and V (``kv_bytes`` per element, fp8 = 1) + the indexer's
        compressed key cache (``indexer_head_dim / 2`` B per indexer head). Qwen3.8-Flash-Next: 12 x (2 x 2 x 256 + 64)
        = 13056 B, the cell the formb16 boot logged (``KV pool sizing: cell_size=13056``).

        formhp-kvint8-1102: with ``int8`` (default: ``formhp_kvint8.wanted()``) the K/V cell is int8 codes + one fp16 scale per 64 values (1056 B
        per layer): 12 x (1056 + 64) = 13440 B/token, +384 B (+2.9 %) over fp8.
        formhp-kvstream-1102: with ``streamed`` (default: ``formhp_kvstream.wanted()`` on a QSA model) the K/V live in pinned host RAM and only the
        indexer's compressed keys scale with the tokens on the card: 12 x 64 = 768 B/token (int8 or fp8 alike); the resident ring is a constant
        (:meth:`kv_ring_bytes`)."""
        if int8 is None:
            from flliper.srt import formhp_kvint8 as _ki

            int8 = _ki.wanted()
        if streamed is None:
            streamed = self._streaming_wanted()
        per_layer = 0 if streamed else 2 * int(self.kv_heads) * int(self.head_dim) * int(kv_bytes)
        if int8 and not streamed:
            from flliper.srt import formhp_kvint8 as _ki

            per_layer += _ki.extra_cell_bytes_per_layer(self.kv_heads, self.head_dim, base_kv_bytes=int(kv_bytes))  # review 36 F6: the base cell follows kv_bytes
        per_layer += int(self.indexer_kv_heads) * int(self.indexer_head_dim) // 2
        return int(self.attn_layers) * per_layer

    def kv_int8_pack_scratch_bytes(self, int8: Optional[bool] = None) -> int:
        """review 36 F4: the xqa pack scratch the int8 cell adds over the fp8 cell's e4m3 byte-copy pack (0 unless int8 on a QSA model):
        :func:`formhp_kvint8.xqa_pack_extra_bytes` at this geometry (Qwen3.8-Flash-Next 132 MiB); with the direct int8 verify (P2a, ``q_heads`` known, switch ON) the split-KV partial scratch instead (:func:`verify_direct.partial_scratch_bytes`, ~8 MiB at 24 q heads). Booked in the kv post (``FormHPPosts.kv_int8_pack_bytes``)."""
        from flliper.srt import formhp_kvint8 as _ki

        if int8 is None:
            int8 = _ki.wanted()
        if not int8 or int(self.indexer_kv_heads) <= 0:
            return 0
        if int(self.q_heads) > 0:
            from flliper.srt.layers.attention.qsa import verify_direct as _vd

            if _vd.direct_on():
                # P2a: the int8 verify reads the packed cells directly -- no bf16 pack scratch and no xqa workspace exist; what it needs is the split-KV partial
                # scratch (a row-count-free bound, all q heads of the model = an upper bound of one seat's), booked instead (planning accuracy, not a runtime gate)
                return _vd.partial_scratch_bytes(self.q_heads, self.head_dim, self.kv_heads, (int(self.index_budget) or 2048) + (int(self.index_ratio) or 4) - 1,
                                                 _vd.PLAN_BOOK_SMS)  # rank-invariant (formhp-p2a-plansms-1107): never this process's cuda:0
        return _ki.xqa_pack_extra_bytes(self.kv_heads, self.head_dim, int(self.index_budget) or 2048, int(self.index_ratio) or 4)

    def _streaming_wanted(self) -> bool:
        from flliper.srt import formhp_kvstream as _ks

        return bool(_ks.wanted()) and int(self.indexer_kv_heads) > 0  # a QSA model (an indexer) under --formhp

    def kv_ring_bytes(self, n_q_max: int = UNKNOWN_SEATS_N_Q, kv_bytes: int = 1, streamed: Optional[bool] = None, int8: Optional[bool] = None) -> int:
        """Card bytes of the resident K/V ring (0 unless streamed): K and V, ``slots x 4`` rows each, per attention layer, with the SAFE slot count
        ``n_q_max x (ceil(cap / 4) + 2)`` (cap = top-k + ratio - 1 = 2051) or FLLIPER_FORMHP_KV_STREAM_SLOTS (which wins over ``n_q_max``).
        formhp-ringplan-1110: ``n_q_max`` is the BOOT's rows (``formhp_kvstream.n_q_max_of``: max_running_requests x speculative_num_draft_tokens, the ring
        build's own rule); the default :data:`UNKNOWN_SEATS_N_Q` (48 = 6 seats x 8) is only for a caller that does not know the seats and must say so.
        Qwen3.8-Flash-Next fp8: 12 x 2 x 24720 x 4 x 512 B = 1.13 GiB; int8 (formhp-kvint8-1102): rows of 528 B = 1.17 GiB."""
        if streamed is None:
            streamed = self._streaming_wanted()
        if not streamed:
            return 0
        if int8 is None:
            from flliper.srt import formhp_kvint8 as _ki

            int8 = _ki.wanted()
        from flliper.srt import formhp_kvstream as _ks
        from flliper.srt.environ import envs

        budget = int(self.index_budget) or 2048
        ratio = int(self.index_ratio) or 4
        slots = int(envs.FLLIPER_FORMHP_KV_STREAM_SLOTS.get() or 0) or _ks.safe_slots(int(n_q_max), budget + ratio - 1)
        row = int(self.kv_heads) * int(self.head_dim) * int(kv_bytes)
        if int8:
            from flliper.srt import formhp_kvint8 as _ki

            row = _ki.geometry(self.kv_heads, self.head_dim).row_bytes
        return int(self.attn_layers) * 2 * slots * 4 * row


def _text(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    t = cfg.get("text_config")
    return t if isinstance(t, Mapping) else cfg


def from_config(cfg: Mapping[str, Any], source: str = "config.json") -> ModelGeometry:
    """The geometry of a Qwen3-Next-family config dict (VL or text-only). Missing MoE / hyper-connection keys mean the
    model has none (0), never a borrowed default."""
    t = _text(cfg)
    n = int(t["num_hidden_layers"])
    types = t.get("layer_types")
    if isinstance(types, (list, tuple)) and types:
        attn = sum(1 for x in types if str(x) == "full_attention")
    else:
        every = int(t.get("full_attention_interval") or 1)
        attn = n // every if every > 0 else n
    dt = str(t.get("dtype") or t.get("torch_dtype") or cfg.get("dtype") or "bfloat16").replace("torch.", "")
    return ModelGeometry(
        hidden=int(t["hidden_size"]), num_layers=n, num_experts=int(t.get("num_experts") or 0),
        top_k=int(t.get("num_experts_per_tok") or 0), moe_intermediate=int(t.get("moe_intermediate_size") or 0),
        hc_count=int(t.get("hc_count") or 0), hc_lowrank=int(t.get("hc_lowrank") or 0),
        act_bytes=int(_DTYPE_BYTES.get(dt, 2)), attn_layers=int(attn),
        kv_heads=int(t.get("num_key_value_heads") or 0),
        head_dim=int(t.get("head_dim") or (int(t["hidden_size"]) // max(1, int(t.get("num_attention_heads") or 1)))),
        indexer_kv_heads=int(t.get("indexer_kv_heads") or 0), indexer_head_dim=int(t.get("indexer_head_dim") or 0),
        index_budget=int(t.get("indexer_budget") or 0), index_ratio=int(t.get("indexer_compress_ratio") or 0),
        q_heads=int(t.get("num_attention_heads") or 0),
        source=source, kind="geometry",
    )


def read_config(model_dir: str) -> Optional[Mapping[str, Any]]:
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            got = json.load(fh)
    except (OSError, ValueError, TypeError):
        return None
    return got if isinstance(got, Mapping) else None


def from_ml5_params(model_dir: str) -> Optional[ModelGeometry]:
    """nemochonk-1219: the geometry of a Mistral Large 5 checkpoint (``params.json``, no ``config.json``). Form B's layers are the
    MoE blocks (``num_layers`` = their count), ``hidden`` = the row the experts work on = the MoE latent size (``expert_hidden``
    says so), K/V only in the sparse-MQA blocks (one K/V head, token-exact indexer rows). ``expert_layer_bytes`` 0 = not read from
    headers: the format prices the slot."""
    from flliper.srt.configs.mistral_large_5 import (
        FFN_MOE, MIXER_ATTN, mistral_large_5_config_dict, parse_hybrid_layer_pattern, read_params,
    )

    params = read_params(model_dir)
    if params is None:
        return None
    c = mistral_large_5_config_dict(dict(params))
    blocks = parse_hybrid_layer_pattern(c["hybrid_layer_pattern"])
    latent = int(c["moe_latent_size"])
    return ModelGeometry(
        hidden=latent, num_layers=sum(1 for b in blocks if b.ffn == FFN_MOE), num_experts=int(c["n_routed_experts"]),
        top_k=int(c["num_experts_per_tok"]), moe_intermediate=int(c["moe_intermediate_size"]), hc_count=0, hc_lowrank=0,
        act_bytes=2, attn_layers=sum(1 for b in blocks if b.mixer == MIXER_ATTN), kv_heads=int(c["num_key_value_heads"]),
        head_dim=int(c["head_dim"]), indexer_kv_heads=int(c["index_n_heads"]), indexer_head_dim=int(c["index_head_dim"]),
        index_budget=int(c["index_topk"]), index_ratio=1, q_heads=int(c["num_attention_heads"]), expert_hidden=latent,
        source=f"{os.path.join(model_dir, 'params.json')} (Mistral Large 5: MoE blocks as layers, expert rows = MoE latent)",
        kind="geometry")


def from_deepseek_v41(cfg: Mapping[str, Any], source: str) -> ModelGeometry:
    """DeepSeek-V4.1: every block holds routed experts on rows of ``hidden``. The compressed K = V rows and index keys belong to the four source
    blocks and live in the model's own state (models/deepseek_v41.V41State), not in the runtime's K/V pool. ``expert_layer_bytes`` 0: the format prices the slot."""
    t = _text(cfg)
    return ModelGeometry(
        hidden=int(t["hidden_size"]), num_layers=int(t["num_hidden_layers"]), num_experts=int(t["n_routed_experts"]), top_k=int(t["num_experts_per_tok"]),
        moe_intermediate=int(t["moe_intermediate_size"]), hc_count=int(t["hc_mult"]), hc_lowrank=0, act_bytes=2, attn_layers=len(t["kv_source_layer_ids"]),
        kv_heads=int(t["num_key_value_heads"]), head_dim=int(t["head_dim"]), indexer_kv_heads=1, indexer_head_dim=int(t["index_head_dim"]),
        index_budget=int(t["index_topk"]), index_ratio=1, q_heads=int(t["num_attention_heads"]), source=source, kind="geometry")


def from_checkpoint(model_dir: str) -> Optional[ModelGeometry]:
    """The geometry of the checkpoint at ``model_dir``; None when it has no readable ``config.json`` (and is no Mistral Large 5
    ``params.json`` checkpoint)."""
    ml5 = from_ml5_params(model_dir) if model_dir else None
    if ml5 is not None:                  # (first: an EXL3 export of the family ships a config.json too, in names this reader does not know)
        return ml5
    cfg = read_config(model_dir) if model_dir else None
    if cfg is None:
        return None
    if cfg.get("architectures") == ["DeepseekV41ForCausalLM"]:
        return from_deepseek_v41(cfg, os.path.join(model_dir, "config.json"))
    try:
        geo = from_config(cfg, source=f"{os.path.join(model_dir, 'config.json')}")
    except (KeyError, TypeError, ValueError):
        return None
    eb = expert_layer_bytes_from_headers(model_dir) if geo.num_experts else None
    return replace(geo, expert_layer_bytes=int(eb or 0))


#: The NAMED start value for a caller without a checkpoint: the Qwen3.8-Flash-Next text config (both NVFP4 exports).
#: Every post priced from it is sourced ``seed``; a boot always reads its own checkpoint instead.
SEED = replace(
    from_config({"num_hidden_layers": 48, "full_attention_interval": 4, "hidden_size": 2560, "num_experts": 512,
                 "num_experts_per_tok": 10, "moe_intermediate_size": 640, "hc_count": 4, "hc_lowrank": 320,
                 "dtype": "bfloat16", "num_key_value_heads": 2, "head_dim": 256, "indexer_kv_heads": 1,
                 "indexer_head_dim": 128}),
    # formhp-expfmt-1030: the line format's entry at this geometry (== 2 764 824, the NVFP4 headers of the Qwen3.8-Flash-Next exports)
    expert_layer_bytes=__import__("flliper.srt.expfmt", fromlist=["NVFP4"]).NVFP4.ckpt_layer_bytes(2560, 640),
    source="seed: Qwen3.8-Flash-Next text config (no checkpoint read)", kind="seed")


# formhp-planfmt-1031: the boot's own geometry, process-wide like the boot's expert format (``expfmt.set_current``). The plan's byte
# functions that have no geometry argument (BAR1 slot / swap posts, cold ring, fill transient: ``formhp_plan.expert_layer_bytes()``)
# ask this, never the NVFP4 seed's 2560 x 640 -- a checkpoint of another hidden / intermediate size is priced at its own.
_BOOT_GEO: Optional[ModelGeometry] = None


def set_boot_geometry(geo: Optional[ModelGeometry]) -> None:
    """The geometry of the checkpoint this process boots (``formhp_construct.solve_boot_plan`` sets it); None = back to the seed."""
    global _BOOT_GEO
    _BOOT_GEO = geo


def boot_geometry() -> ModelGeometry:
    """The boot's geometry, else the named seed (a caller without a checkpoint: unit tests, a dry run without the model)."""
    return _BOOT_GEO if _BOOT_GEO is not None else SEED


_EXPERT_RE = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.")


def expert_layer_bytes_from_headers(model_dir: str) -> Optional[int]:
    """Bytes of ONE expert in ONE layer, read from the safetensors headers: every tensor of expert 0 in the first MoE layer
    (weights, block scales, global scales). Checked against expert 1 of the same layer -- a checkpoint whose experts are
    not the same size has no single slot size, and the plan refuses to guess (None)."""
    from flliper.srt.formhp_loader_plan import read_tensor_table

    per: dict = {}
    first_layer = None
    try:
        for name, nbytes, _shard in read_tensor_table(model_dir):
            if name.startswith("mtp."):
                continue
            m = _EXPERT_RE.search(name)
            if not m:
                continue
            layer, expert = int(m.group(1)), int(m.group(2))
            if first_layer is None or layer < first_layer:
                first_layer = layer
                per = {k: v for k, v in per.items() if k[0] == layer}
            if layer == first_layer and expert in (0, 1):
                per[(layer, expert)] = per.get((layer, expert), 0) + int(nbytes)
    except Exception:  # noqa: BLE001 -- unreadable headers: no geometry from them
        return None
    e0, e1 = per.get((first_layer, 0)), per.get((first_layer, 1))
    if not e0 or (e1 is not None and e1 != e0):
        return None
    return int(e0)
