# SPDX-License-Identifier: Apache-2.0
"""Form B loader plan (design nf-formb-design-1025.md section 6 WP7).

Given a checkpoint's ``model.safetensors.index.json`` (299 545 entries on the
NVFP4 Qwen3.8-Flash-Next), the safetensors headers (header bytes only -- never
tensor payloads) and the WP1 plan plus the WP2 placement, this module answers
the boot's first question: WHICH tensors go to WHICH rank, tier or CPU row
group, how many bytes that is, in which order the shards must be read, and
where ``posix_fadvise(DONTNEED)`` fires (section 2.4 loader discipline:
"stream layer by layer, DONTNEED after each shard, so the 63 GiB of experts
do not sit in page cache next to 66 GiB of pinned memory").

Routing is section 2.2's table, as a rule per name pattern, first match wins:

  mtp.*                     -> host card only when the plan was solved with
                                 drafter="mtp"; under the DEFAULT config C2
                                 (DFlash2 drafter) the MTP head is NOT
                                 READ at all ("cpu:draft" = the bytes no
                                 device and no host arena receives:
                                 ``Qwen4Exp.weight_name_needed`` vetoes every
                                 ``mtp`` name before the pread, formhp-
                                 resident-1026). Drafter bytes are measured
                                 from the headers, never known (dealignai
                                 4.856 GiB BF16 vs nvidia 2.513 GiB FP8)
  *.mlp.experts.* (language)-> the WP2 tier of ITS OWN LAYER (placement is
                                 per-layer): host / peer1 / peer2 GPU arenas,
                                 or the CPU cold layout (host RAM)
  *.ple.*                   -> host RAM, pinned (the n-gram table, UVA
                                 gather; ``Qwen4ExpPinnedHostEmbedding`` is
                                 the existing machinery)
  model.visual.*            -> the card that carries_vision (boot plan: the
                                 host, formhp-vision-1026; section 2.2 spec:
                                 peer b);
                                 "skip:not-built" when the boot builds no
                                 tower (--no-enable-multimodal: the tensors
                                 are never read)
  *.embed_tokens*, lm_head* -> host card
  everything else           -> host card (dense: attention, QSA, GDN, HC
                                 mixers, norms, shared experts, routers)

The acceptance arithmetic is exact, not approximate: per-tier routed-expert
bytes are ``slots x slot_bytes`` by construction (a slot is one expert on all
48 layers), so a checkpoint whose expert tensors are short by one scale tensor
shows up as a named gap instead of a rounded match.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.formhp_plan import (
    FormHPPosts,
    FormHPPlan,
    FormHPExpertGeometry,
)
from flliper.srt.formhp_placement import (
    TIER_CPU,
    TIER_HOST,
    TIER_NAME,
    TIER_PEER1,
    TIER_PEER2,
    PlacementTables,
)

__all__ = [
    "LoaderPlanError",
    "DEST_CPU_COLD",
    "DEST_CPU_PINNED",
    "DEST_CPU_DRAFT",
    "DEST_NOT_BUILT",
    "ShardRecord",
    "FormHPLoaderPlan",
    "route_tensor_table",
    "read_tensor_table",
    "build_loader_plan",
    "experts_of_name",
]

DEST_CPU_COLD = "cpu:cold"        # cold-tier expert arena in host RAM
DEST_CPU_PINNED = "cpu:pinned"    # PLE n-gram table, pinned/UVA
DEST_CPU_DRAFT = "cpu:draft"      # drafter weights the plan's drafter choice does not use (C2: the MTP head):
                                  # NOT read by the model loader (weight_name_needed), so neither VRAM nor host RAM
DEST_NOT_BUILT = "skip:not-built" # vision tower of a boot that builds none (--no-enable-multimodal): never read

_DTYPES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}


class LoaderPlanError(ValueError):
    """The checkpoint or the placement does not fit the Form B loader plan."""


def _tensor_bytes(header: Mapping) -> int:
    n = 1
    for s in header["shape"]:
        n *= int(s)
    dt = header["dtype"]
    if dt not in _DTYPES:
        raise LoaderPlanError(f"unknown safetensors dtype {dt!r}")
    return n * _DTYPES[dt]


def _safetensors_header(path: str) -> dict:
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(length))


def experts_of_name(name: str) -> Optional[Tuple[int, int]]:
    """(layer, expert) for a ROUTED language-model expert tensor, else None.
    MTP experts (``mtp.layers.0.mlp.experts.*``) are drafter-internal and
    deliberately NOT matched here -- section 2.2 keeps the drafter whole on
    the host."""
    if not name.startswith("model.language_model.") or ".mlp.experts." not in name:
        return None
    try:
        tail = name.split(".mlp.experts.", 1)[1]
        expert = int(tail.split(".", 1)[0])
        head = name[: name.index(".mlp.experts.")].split(".")
        layer = int(head[head.index("layers") + 1])
    except (ValueError, IndexError) as exc:
        raise LoaderPlanError(f"cannot parse expert coordinates from {name!r}") from exc
    return layer, expert


# --------------------------------------------------------------------------
# The pure router: (name, bytes) pairs in, assignment out. Testable with a
# synthetic table; the real header read is a separate function below.
# --------------------------------------------------------------------------
@dataclass
class ShardRecord:
    shard: str
    bytes_total: int
    bytes_per_dest: Dict[str, int]
    min_expert_layer: int = -1     # -1 when the shard holds no expert tensor
    expert_bytes: int = 0          # bytes of routed language-model experts
    pinned_bytes: int = 0          # bytes of PLE pinned-table tensors
    kind: str = "host"             # "expert" | "pinned" | "host" | "mixed"
    fadvise: str = "DONTNEED"      # section 2.4: every shard is streamed once


@dataclass
class FormHPLoaderPlan:
    bytes_per_dest: Dict[str, int]          # ALL bytes a destination receives
    expert_bytes_per_tier: Dict[int, int]   # routed expert bytes only, per tier
    bytes_per_group: Dict[str, int]
    shards: List[ShardRecord]
    read_order: List[str]
    expert_tensor_count_per_expert: np.ndarray  # [num_experts]
    total_tensors: int
    deviations_gib: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"loader plan: {self.total_tensors} tensors, "
            f"{sum(self.bytes_per_dest.values()) / 2**30:.2f} GiB total",
        ]
        for dest, b in sorted(self.bytes_per_dest.items()):
            lines.append(f"  {dest:16s} {b / 2**30:9.3f} GiB")
        for group, b in sorted(self.bytes_per_group.items()):
            lines.append(f"  group {group:12s} {b / 2**30:9.3f} GiB")
        for name, d in sorted(self.deviations_gib.items()):
            lines.append(f"  deviation {name}: {d:+.3f} GiB vs posts")
        return "\n".join(lines)


def _mb_fmt_note(bytes_per_group, posts) -> str:
    """D4-M1: the MTP read as shipped against its VRAM post in the drafter's format ('' under ckpt)."""
    from flliper.srt import formhp_mtp_basalt as _mb

    fmt = _mb.plan_format()
    if fmt == "ckpt" or not bytes_per_group.get("mtp", 0):
        return ""
    gib = 2**30
    return (f"MTP read {bytes_per_group.get('mtp', 0) / gib:.3f} GiB as shipped -> VRAM post {posts.mtp_gib:.3f} GiB as {fmt} "
            f"(FLLIPER_FORMHP_MTP_FORMAT, formhp_mtp_basalt.mtp_post_bytes)")


def _dest_for_name(name: str, tier_of: np.ndarray, tier_to_dest: Mapping[int, str],
                   drafter: str) -> Tuple[str, str]:
    """(destination, group) by first-match rule order (module docstring).
    Expert tensors are routed by the tier row of THEIR OWN layer: placement
    membership is per-layer (section 4.1), so layer l's expert e goes where
    tier_of[l][e] says, not where layer 0 says. MTP tensors are host-card
    bytes only when the plan's drafter IS the MTP head; under the default
    C2 (DFlash2) the model loader never reads them (``DEST_CPU_DRAFT``)."""
    if name.startswith("mtp."):
        if drafter == "mtp":
            return tier_to_dest[TIER_HOST], "mtp"
        return DEST_CPU_DRAFT, "mtp"
    coords = experts_of_name(name)
    if coords is not None:
        layer, expert = coords
        tier = int(tier_of[layer][expert])
        return tier_to_dest[tier], "routed_experts"
    if ".ple." in name:
        return DEST_CPU_PINNED, "ple"
    if name.startswith("model.visual."):
        return tier_to_dest["peer:vision"], "visual"  # resolved (was the literal key, formhp-resident-1026)
    if ".embed_tokens" in name or name.startswith("lm_head"):
        return tier_to_dest[TIER_HOST], "embed_head"
    return tier_to_dest[TIER_HOST], "dense"


def route_tensor_table(
    entries: Iterable[Tuple[str, int, str]],
    plan: FormHPPlan,
    placement: PlacementTables,
    geometry: FormHPExpertGeometry,
    posts: Optional[FormHPPosts] = None,
    vision_built: bool = True,
) -> FormHPLoaderPlan:
    """Route (name, bytes, shard) triples into the Form B layout.

    ``plan``/``placement`` supply the tier capacities; ``posts`` (optional)
    turn the plan into a CHECKPOINT CONTRACT: the per-group byte totals are
    compared against the posts and every difference is reported in
    ``deviations_gib`` -- that is how the dealignai MTP (4.856 GiB measured vs
    the spec's 2.51 post) becomes a named +2.35 GiB instead of a boot OOM.
    """
    ranks = [c.rank for c in plan.cards]
    roles = [c.role for c in plan.cards]
    if roles[0] != "host" or roles.count("host") != 1 or len(roles) < 2:
        raise LoaderPlanError(f"plan cards must be [host, peer, ...], got {roles}")
    # formhp-v100-1106: one destination per card (host, then every partner in seat order -- the v2 three: host / peer1 / peer2)
    from flliper.srt.formhp_placement import peer_tier as _peer_tier

    tier_to_dest = {TIER_HOST: f"gpu:rank{ranks[0]}"}
    for i in range(1, len(ranks)):
        tier_to_dest[_peer_tier(i - 1)] = f"gpu:rank{ranks[i]}"
    tier_to_dest[TIER_CPU] = DEST_CPU_COLD
    _tiers = [t for t in tier_to_dest if isinstance(t, int)]
    _tiers = [TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU] + [t for t in _tiers if t not in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)]
    vision_rank = [c.rank for c in plan.cards if c.carries_vision]
    if not vision_built:
        tier_to_dest["peer:vision"] = DEST_NOT_BUILT  # formhp-resident-1026: no tower, no bytes anywhere
    elif len(vision_rank) == 1:
        tier_to_dest["peer:vision"] = f"gpu:rank{vision_rank[0]}"
    else:
        tier_to_dest["peer:vision"] = DEST_CPU_PINNED  # section 2.3 lever "vision off-GPU"

    if placement.tier_of.shape[1] != geometry.num_experts:
        raise LoaderPlanError(
            f"placement covers {placement.tier_of.shape[1]} experts, geometry says "
            f"{geometry.num_experts}"
        )
    if placement.tier_of.shape[0] != geometry.num_layers:
        raise LoaderPlanError(
            f"placement covers {placement.tier_of.shape[0]} layers, geometry says "
            f"{geometry.num_layers}; expert routing is per-layer, a placement for "
            "fewer layers cannot route every checkpoint tensor"
        )

    bytes_per_dest: Dict[str, int] = {}
    expert_bytes_per_tier: Dict[int, int] = {t: 0 for t in _tiers}
    bytes_per_group: Dict[str, int] = {}
    shards: Dict[str, ShardRecord] = {}
    expert_hits = np.zeros(geometry.num_experts, np.int64)
    seen_names: set = set()
    total = 0
    n_tensors = 0

    for name, nbytes, shard in entries:
        if name in seen_names:
            raise LoaderPlanError(f"tensor {name!r} appears twice in the table")
        seen_names.add(name)
        coords = experts_of_name(name)
        if coords is not None:
            layer, expert = coords
            if not (0 <= layer < geometry.num_layers):
                raise LoaderPlanError(
                    f"expert tensor {name!r} on layer {layer}, geometry has "
                    f"{geometry.num_layers} layers"
                )
            if not (0 <= expert < geometry.num_experts):
                raise LoaderPlanError(
                    f"expert tensor {name!r} on expert {expert}, geometry has "
                    f"{geometry.num_experts} experts"
                )
        dest, group = _dest_for_name(name, placement.tier_of, tier_to_dest,
                                     plan.drafter)
        bytes_per_dest[dest] = bytes_per_dest.get(dest, 0) + nbytes
        bytes_per_group[group] = bytes_per_group.get(group, 0) + nbytes
        if group == "routed_experts":
            tier = int(placement.tier_of[coords[0]][coords[1]])
            expert_bytes_per_tier[tier] += nbytes
        rec = shards.get(shard)
        if rec is None:
            rec = ShardRecord(shard=shard, bytes_total=0, bytes_per_dest={})
            shards[shard] = rec
        rec.bytes_total += nbytes
        rec.bytes_per_dest[dest] = rec.bytes_per_dest.get(dest, 0) + nbytes
        if dest == DEST_CPU_PINNED:
            rec.pinned_bytes += nbytes
        if coords is not None:
            layer, expert = coords
            expert_hits[expert] += 1
            rec.expert_bytes += nbytes
            rec.min_expert_layer = (
                layer if rec.min_expert_layer < 0 else min(rec.min_expert_layer, layer)
            )
        total += nbytes
        n_tensors += 1

    # Every expert tensor assigned exactly once is by construction (one dest
    # per name); what CAN break is coverage: an expert missing from the
    # checkpoint, or a ragged per-expert tensor count. Both are named here.
    expected_per_expert = None
    hits = expert_hits[expert_hits > 0]
    if hits.size and int(hits.min()) != int(hits.max()):
        raise LoaderPlanError(
            f"ragged expert coverage: experts carry {int(hits.min())}..{int(hits.max())} "
            "tensors; a missing weight_scale changes per-tier bytes"
        )
    if hits.size:
        expected_per_expert = int(hits.max())
    missing = int(np.count_nonzero(expert_hits == 0))
    if missing:
        raise LoaderPlanError(
            f"{missing} of {geometry.num_experts} experts have no routed expert "
            "tensor in the checkpoint"
        )
    for rec in shards.values():
        # Kind by content, so the read-order plan can stream expert shards
        # layer-by-layer and the pinned table once (section 2.4).
        is_expert = rec.expert_bytes == rec.bytes_total and rec.expert_bytes > 0
        is_pinned = rec.pinned_bytes == rec.bytes_total and rec.pinned_bytes > 0
        if is_expert:
            rec.kind = "expert"
        elif is_pinned:
            rec.kind = "pinned"
        elif rec.expert_bytes == 0 and rec.pinned_bytes == 0:
            rec.kind = "host"
        else:
            rec.kind = "mixed"

    # Read order: host-side weights first (attention must be verifiable
    # before anything expert-related moves), expert-bearing shards in
    # ascending min layer (layer-by-layer streaming, section 2.4), pinned
    # table last (it lands in pinned memory, page-cache churn irrelevant).
    def order_key(rec: ShardRecord) -> Tuple[int, int, str]:
        if rec.kind == "pinned":
            return (2, 0, rec.shard)
        if rec.min_expert_layer >= 0:
            return (1, rec.min_expert_layer, rec.shard)
        return (0, 0, rec.shard)

    read_order = [rec.shard for rec in sorted(shards.values(), key=order_key)]

    # per-tier routed bytes must equal slots x slot_bytes EXACTLY (module
    # docstring): this is the WP1/2 cross-check the acceptance test demands.
    # formhp-layerslots-1026: per-layer counts -> the tier's expert-LAYERS over all layers x expert_layer_bytes (equal to
    # slots x slot_bytes on a uniform placement)
    counts = placement.tier_totals() if hasattr(placement, "tier_totals") else {
        t: c * geometry.num_layers for t, c in placement.tier_counts().items()}
    for tier in _tiers:
        slot_count = counts.get(tier, 0)
        want = slot_count * geometry.expert_layer_bytes
        how = f"{slot_count} expert-layers x {geometry.expert_layer_bytes} B"
        if not geometry.uniform_bytes and hasattr(placement, "cap"):
            # formhp-planfmt-1031: a format that prices layers differently (GGUF types per layer): the tier's bytes are the SUM over
            # layers of its count x THAT layer's bytes, not its expert-layers x the largest layer
            want = sum(int(placement.cap(tier, l)) * geometry.bytes_of(l) for l in range(int(geometry.num_layers)))
            how = (f"{slot_count} expert-layers at per-layer bytes ({min(geometry.layer_bytes)}..{max(geometry.layer_bytes)} B)")
        got = expert_bytes_per_tier[tier]
        if got != want:
            raise LoaderPlanError(
                f"tier {TIER_NAME[tier]}: checkpoint routes {got} B of routed "
                f"expert bytes there, plan+placement say {how} = {want} B"
            )

    loader_plan = FormHPLoaderPlan(
        bytes_per_dest=bytes_per_dest,
        expert_bytes_per_tier=expert_bytes_per_tier,
        bytes_per_group=bytes_per_group,
        shards=sorted(shards.values(), key=order_key),
        read_order=read_order,
        expert_tensor_count_per_expert=expert_hits,
        total_tensors=n_tensors,  # WP11b fix: was the byte total (the field and its summary say tensors)
    )

    if posts is not None:
        gib = 2**30
        # D4-M1: under FLLIPER_FORMHP_MTP_FORMAT != ckpt the MTP post is the drafter's VRAM in its format, the read stays the shipped
        # one -- the difference is the conversion, not a deviation (named in the notes below)
        from flliper.srt import formhp_mtp_basalt as _mb

        _mtp_fmt = _mb.plan_format()
        loader_plan.deviations_gib = {
            "mtp": (bytes_per_group.get("mtp", 0) / gib - posts.mtp_gib) if _mtp_fmt == "ckpt" else 0.0,
            "embed_head": bytes_per_group.get("embed_head", 0) / gib - posts.embed_head_gib,
            "vision": bytes_per_group.get("visual", 0) / gib - posts.vision_gib,
            "dense": bytes_per_group.get("dense", 0) / gib - posts.dense_gib,
        }
        loader_plan.deviations_gib = {
            k: round(v, 9) for k, v in loader_plan.deviations_gib.items() if abs(v) > 1e-9
        }
    if posts is not None and _mb_fmt_note(bytes_per_group, posts):
        loader_plan.notes.append(_mb_fmt_note(bytes_per_group, posts))
    loader_plan.notes.append(
        f"expected tensors per expert (layer x tensor-name): {expected_per_expert}"
    )
    return loader_plan


# --------------------------------------------------------------------------
# The reader: safetensors HEADERS only (never payloads).
# --------------------------------------------------------------------------
def read_tensor_table(model_dir: str) -> Iterable[Tuple[str, int, str]]:
    """Yield (name, bytes, shard) for every tensor in every shard of
    ``model_dir``, cross-checked against the shard its index claims it lives
    in. Reads each shard's JSON header only.

    formhp-exl3-1121: the table is what the LOADER reads and the cards hold. An EXL3 checkpoint's dense linears are unpacked to bf16 before
    the load (model_loader/exl3_dense: one cache file beside the checkpoint), so they are priced as those weights -- the packed parts
    (K of 16 bits) would book the host's dense set and head 4 GiB too small. Experts and plain tensors stay as shipped."""
    try:
        from flliper.srt.model_loader import exl3_dense as _xd   # torch-free (numpy + the header reader)

        exl3 = _xd.is_exl3_dir(model_dir)
    except Exception:  # noqa: BLE001 -- no numpy / an unreadable config: the stock table below says what is wrong
        exl3 = False
    if exl3:
        try:
            table = _xd.loaded_tensor_table(model_dir)
        except _xd.Exl3DenseError as exc:
            raise LoaderPlanError(f"{model_dir}: EXL3 tensor table: {exc}") from exc
        yield from table
        return
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        raise LoaderPlanError(f"{model_dir}: no model.safetensors.index.json")
    with open(index_path) as handle:
        weight_map = json.load(handle)["weight_map"]
    for shard in sorted(set(weight_map.values())):
        header = _safetensors_header(os.path.join(model_dir, shard))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            claimed = weight_map.get(name)
            if claimed != shard:
                raise LoaderPlanError(
                    f"tensor {name!r}: header says shard {shard!r}, index says {claimed!r}"
                )
            yield name, _tensor_bytes(meta), shard


def build_loader_plan(
    model_dir: str,
    plan: FormHPPlan,
    placement: PlacementTables,
    geometry: FormHPExpertGeometry,
    posts: Optional[FormHPPosts] = None,
    vision_built: bool = True,
) -> FormHPLoaderPlan:
    return route_tensor_table(read_tensor_table(model_dir), plan, placement, geometry, posts,
                              vision_built=vision_built)
