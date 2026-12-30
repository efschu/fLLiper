# SPDX-License-Identifier: Apache-2.0
"""Form B ("Form HP", host+peers) -- the one-layout decode plan -- as one pure solve.

FORM B, in one sentence: ONE process group on three cards runs the whole round
without a phase flip: the host card (the 5090) keeps every dense part, the KV,
the drafter and a HOT tier of routed experts, the two 3080 peers keep their own
hot expert tiers (the spec put the vision tower on peer2; the boot plan puts it
on the host since formhp-vision-1026), and everything that does not
fit lives in host RAM as the COLD tier, fetched per round over the existing
exchange. There is no P group, no flip, no carrier.

Why this module exists: like Form A, the layout lives or dies on one
subtraction -- how many experts per card stay RESIDENT once every fixed post is
paid for -- and that subtraction must be reviewable as arithmetic with every
post named (design nf-formb-design-1025.md sections 2.2/2.3). What it adds over
``form_a_plan.py`` is the cold tier as a first-class output: Form A spilled
experts to peers over PCIe links, Form B's overflow goes to host RAM, so the
plan must also print the host-RAM ledger (section 2.4) that the cold tier lands
in, and it must say by NAME which post made a card impossible.

Deliberate properties (same discipline as ``form_a_plan.py``):
  * no NVML, no torch, no device: every figure is injected, so the solve runs
    at the desk and inside a test without a driver;
  * the DEFAULT configuration (formhp-densebf16-1030, dense + head as in
    the original checkpoint) is the DFlash2 drafter with the BF16 dense set and the BF16
    lm_head; the earlier C2 (online-FP8 dense + FP8
    lm_head) is a switch. The MTP head is NOT
    VRAM-resident by default -- it is booked only when the caller switches
    ``drafter="mtp"``, which matters because the two NVFP4 checkpoints on this
    box disagree about its size: Qwen3.8-Flash-Next-NVFP4-nvidia carries it in
    FP8 (2.513 GiB, read from its safetensors headers 25.10.),
    Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai in BF16 (4.856 GiB, same
    read). FP8 / int8g32 dense/head are reachable only by explicit switch
    (``dense_precision``/``head_precision``). Drafter choice and precisions
    are explicit inputs of ``solve_form_hp`` with those defaults;
  * NO constant for the drafter weight: whichever drafter is selected, its
    size is a post the caller fills from the checkpoint
    (``mtp_gib_from_tensor_headers`` / ``dflash2_gib_from_tensor_headers``);
    the section-2.3 spec posts are defaults, not verdicts;
  * it never rounds a refusal into a smaller plan: every impossibility is a
    named exception carrying the numbers (the corridor line going below zero
    IS the refusal, section 6 WP1);
  * the host-RAM ledger warns, it never refuses: host RAM
    is territory, so an over-long ledger is a printed flag
    (``over_host_ram``), not an exception.

Provenance of every default: nf-formb-design-1025.md section 2.3 [calc]
(posts as tabulated 25.10.), the section 2.2 placement table, and the real
safetensors headers of both checkpoints (expert tensor bytes 2 764 824 per
expert-layer = gate/up/down U8 [640,1280]x2 + [2560,320], weight_scale
F8_E4M3 [640,160]x2 + [2560,40], weight_scale_2/input_scale F32 scalars;
KV cell_size 14143 from the serving profile).
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "FormHPInfeasible",
    "FormHPCardSetInvalid",
    "FormHPGeometryInvalid",
    "FormHPHostOverBudget",
    "FormHPPeerOverBudget",
    "FormHPLeverInvalid",
    "FormHPConfigInvalid",
    "FormHPCard",
    "FormHPPosts",
    "FormHPExpertGeometry",
    "FormHPLevers",
    "FormHPPlan",
    "solve_form_hp",
    "host_ram_ledger",
    "mtp_gib_from_tensor_headers",
    "dflash2_gib_from_tensor_headers",
    "ple_gib_from_tensor_headers",
    "EXPERT_LAYER_BYTES",
    "EXPERT_LAYER_BYTES_NVFP4_MEASURED",
    "expert_layer_bytes",
    "QWEN38_FLASH_NEXT_GEOMETRY",
    "RIG_CARDS_FORM_B",
    "DRAFTERS",
    "PRECISIONS",
    "SHARED_HC_PRECISIONS",
    "SPEC_SHARED_HC_FP8_SAVINGS_GIB",
    "LM_HEAD_FP8_SAVINGS_GIB",
    "FORMB_MEASURED_POSTS",
    "peer_prefill_transient_mib",
    "peer_runtime_measured_mib",
    "vision_encode_transient_mib",
    "hc_mix_transient_mib",
    "ple_short_conv_transient_mib",
]

_GIB = 1024.0**3
_MIB = 1024.0**2
logger = logging.getLogger(__name__)

#: One routed expert on ONE layer, in bytes, measured 25.10. from the real
#: safetensors headers of BOTH NVFP4 checkpoints (identical quantisation):
#:   weights  2 x 640*1280 + 2560*320      = 2 457 600 B   (FP4 packed, 2/byte)
#:   scales   2 x 640*160 + 2560*40        =   307 200 B   (F8_E4M3, 1 per 16)
#:   scalars  3 x (weight_scale_2 + input_scale) F32 = 24 B
#:   ------------------------------------------------------  total 2 764 824 B
#: This is the 2.637 MiB of section 2.3 stated exactly. The sibling swap
#: executor (layers/moe/formhp_swaps.py, branch wip/formhp-e-1025) carries
#: ``int(2.637*MiB)`` = 2 765 095 -- 271 B per expert-layer too big; at
#: integration it must IMPORT this constant (that branch is not edited here,
#: the merge is the alignment point).
#: formhp-expfmt-1030: no longer a literal -- the NVFP4 format entry's checkpoint bytes at the Qwen3.8-Flash-Next geometry
#: (formhp_expert_format.NVFP4.ckpt_layer_bytes(2560, 640) == 2 764 824, pinned by test_formhp_expfmt_1030). It stays the
#: name of the LINE's default format for the module-level BAR1 bounds below; every byte a boot sizes from goes through
#: :func:`expert_layer_bytes` (the boot's format x the checkpoint geometry).
def _nvfp4_seed_expert_layer_bytes() -> int:
    from flliper.srt.formhp_expert_format import NVFP4

    return NVFP4.ckpt_layer_bytes(2560, 640)


EXPERT_LAYER_BYTES = _nvfp4_seed_expert_layer_bytes()
#: Historical long alias of :data:`EXPERT_LAYER_BYTES` (same object value);
#: the short public name is what sibling modules import.
EXPERT_LAYER_BYTES_NVFP4_MEASURED = EXPERT_LAYER_BYTES


def expert_layer_bytes(fmt=None, geo=None) -> int:
    """formhp-expfmt-1030: ONE routed expert on ONE layer of THIS boot, in bytes: what the boot's expert format books a slot at
    (``ExpertFormat.plan_layer_bytes`` -- the checkpoint payload or the arena slot, the larger; the largest layer for a format that
    prices layers differently: BAR1 posts, rings, payloads) at the checkpoint's geometry (``geo`` with ``hidden`` /
    ``moe_intermediate``; ``fmt`` None = the boot's, formhp_expert_format.current()).
    formhp-planfmt-1031: ``geo`` None = the BOOT's geometry (``formhp_model_geometry.boot_geometry()``: set by the boot plan, the named
    seed 2560 x 640 without one) -- the byte functions without a geometry argument (BAR1 slot / swap posts, cold ring, fill transient)
    price the checkpoint being booked, not the seed. NVFP4 at the seed = :data:`EXPERT_LAYER_BYTES`; INT4 g128 at the seed = 2 534 400."""
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt import formhp_model_geometry as _fmg

    f = fmt if fmt is not None else _ef.current()
    g = geo if geo is not None else _fmg.boot_geometry()
    h = int(getattr(g, "hidden", 0) or 0) or 2560
    i = int(getattr(g, "moe_intermediate", 0) or 0) or 640
    return int(f.plan_layer_bytes(h, i, None))

#: The two drafters Form B can book on the host card; the FIRST is the
#: default (user default configuration C2, DFlash2 is
#: the default drafter, the MTP head is not VRAM-resident unless asked for).
DRAFTERS = ("dflash2", "mtp")
#: Weight precisions the solve understands. The default is ``bf16`` (formhp-densebf16-1030, dense + head in
#: checkpoint precision; ``solve_form_hp`` defaults); ``fp8`` (the former C2) and ``int8g32`` are measurement switches.
#: The order of this tuple carries no meaning.
PRECISIONS = ("fp8", "bf16", "int8g32")
#: formhp-int8g32-1030 (a MEASUREMENT switch):
#: INT8 codes + one bf16 scale per 32 weights = 1 + 2/32 B per weight. Of the BF16 bytes 2n it frees 15n/16; the FP8 saving
#: measured from the checkpoint is n - 4r (r = rows of the FP8 set), so 15/16 of it is <= the true int8g32 saving by
#: 3.75 r B (the dense set: ~3M rows -> ~11 MiB booked too much, never too little).
INT8G32_OF_FP8_SAVING = 15.0 / 16.0
#: share of embed+head an int8g32 lm_head keeps: the head is half the post, int8g32 holds 17/32 of its BF16 bytes
INT8G32_EMBED_HEAD_KEEP = 0.5 + 0.5 * 17.0 / 32.0
#: formhp-sharedhc-1030 (+~0.8 GiB
#: 5090): ``bf16`` (default) = the shared experts and every hyper-connection mixer stay BF16 whatever ``dense_precision`` says;
#: ``follow`` = they belong to the ``dense_precision`` set (the pre-1030 plan; kill switch / measurement arm).
SHARED_HC_PRECISIONS = ("bf16", "follow")
#: GiB of the FP8 dense saving that belongs to the shared experts + HC mixers, read 30.10. from the safetensors headers of the
#: NVIDIA NVFP4 export (the dealignai export has the same BF16 dense shapes): shared experts 144 tensors 0.4395 GiB BF16 ->
#: 0.2204 FP8+scales (0.2190), HC mixers 194 tensors (96 attn + 96 mlp + 2 top-level) 1.1840 -> 0.5959 (0.5883) = 0.8073 GiB.
#: The spec value for posts without the checkpoint census (``FormHPPosts.shared_hc_fp8_savings_gib`` None); a boot with a
#: readable checkpoint books its own census (formhp_construct._measure_posts).
SPEC_SHARED_HC_FP8_SAVINGS_GIB = 0.8073
#: GiB the FP8 lm_head frees at the SECTION 2.3 POST (2.37 GiB embed+head):
#: the rule in ``solve_form_hp`` is "FP8 halves the head, the head is half of
#: embed_head_gib", which at 2.37 GiB is 0.5925 GiB -- the section states
#: "+0.59". Kept as the documented spec instance of that rule, not a constant
#: the solve books.
LM_HEAD_FP8_SAVINGS_GIB = 0.59


# --------------------------------------------------------------------------
# Refusals. One class per seam, so a caller can tell "the host does not fit"
# from "a peer does not fit" from "the card vector is not a Form B card set"
# without parsing a message.
# --------------------------------------------------------------------------
class FormHPInfeasible(ValueError):
    """Base: this Form B configuration cannot be booted as described."""


class FormHPCardSetInvalid(FormHPInfeasible):
    """The card vector is not one host plus at least one expert peer."""


class FormHPGeometryInvalid(FormHPInfeasible):
    """The model geometry handed in is not a Form B geometry."""


class FormHPHostOverBudget(FormHPInfeasible):
    """The host card's fixed posts alone leave less than zero for experts."""


class FormHPPeerOverBudget(FormHPInfeasible):
    """A peer's fixed posts alone leave less than zero for experts."""


class FormHPLeverInvalid(FormHPInfeasible):
    """A lever saves more than the post it is carved from."""


class FormHPConfigInvalid(FormHPInfeasible):
    """A configuration input (drafter, dense_precision, head_precision) is
    not one of the values this solve understands."""


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FormHPCard:
    """One card as Form B sees it (section 2.2 roles).

    ``budget_mib`` is the card's whole Form B budget in MiB (NVML total minus
    the user reserve, which the caller already deducted -- Form B books the
    whole card it is given, the ~1 GiB corridor is a post inside the budget,
    not a subtraction from it). ``carries_vision`` marks the single card that
    holds the vision tower: section 2.2 put it on peer2 (``RIG_CARDS_FORM_B``,
    the spec layout); the boot plan puts it on the HOST (formhp-vision-1026:
    after the peer detach only the host runs model code, so the tower runs
    there unsharded, ``formhp_vision``).
    """

    rank: int
    name: str
    budget_mib: int
    role: str = "peer"  # "host" | "peer"
    carries_vision: bool = False
    #: nemochonk-1220 (v100 S1): the card's arena slot against the plan's slot (``geometry.slot_gib``): an sm70 card's TurboMind arena holds the
    #: expert with fp16 scales per 16 values (Mistral Large 5: 3 932 160 B against the format's 3 342 336 B) -- its slots are bought at ITS bytes,
    #: so the plan books what the card holds. 1.0 = the plan's slot (every card before)
    slot_scale: float = 1.0
    #: qwen-v100-1223: the card computes a share of the cold experts (a Marlin card). False = it builds no cold ring (formhp_construct.cards_without_cold_kernel), so its runtime post does
    #: not hold one (``FormHPPosts.peer_cold_ring_gib``): those MiB are places for experts
    cold_ring: bool = True

    @property
    def budget_gib(self) -> float:
        return self.budget_mib / 1024.0


#: formhp-prefill2-1026: what a prefill CHUNK costs on the host card beyond the small-chunk runtime, as a function of its rows.
#: Anchor: formb12's 4096-row chunk left 747 MiB of cache growth (inside ``FORMB_MEASURED_POSTS["host_runtime_mib"]``). Slope per row MEASURED on
#: formb20 (boot_..._fa76900cf0_1026_112303.D.log, host rank 0, PDFLIP-VRAM-PEAK phase=chunk, cold stream on): transient_mib
#: = peak_allocated - start_allocated of one chunk, largest at 4096 rows 925, smallest at 30 rows 519 (65 rows 548) ->
#: (925 - 519) / (4096 - 30) = 0.0999 MiB per row (~102 KiB: residual / projections / fp32 MoE accumulators per row; the
#: Marlin intermediates and the cold ring are per 2048-row sub-chunk and do not grow with the chunk). Rows above the anchor
#: are booked at this slope; a smaller chunk keeps the anchor (the measured floor of the plan, never trimmed).
PREFILL_GROWTH_MEASURED_ROWS = 4096
PREFILL_GROWTH_MEASURED_MIB = 747.0
PREFILL_TRANSIENT_MIB_PER_ROW = (925.0 - 519.0) / (4096 - 30)


def cold_ring_extra_mib(rows: int) -> float:
    """formhp-pfbw-1026: MiB the host card's stream-all ring of a ``rows``-row chunk holds BEYOND the two-wave ring of
    formhp-prefill2 (that one sits inside the measured posts above): (groups - 2) x wave x one expert-layer, the groups of
    ``formhp_cold_stream.ring_groups_for`` (Basalt's 256 / 384 slots, growing with the chunk). GEOMETRY, booked in the chunk's
    plan need (``formhp_chunk_fit.plan_need_bytes``: the room lends host expert slots when the card lacks it). 0 with the cold
    stream or the ring off."""
    try:
        from flliper.srt.environ import envs
        from flliper.srt.layers.moe.formhp_cold_stream import ring_groups_for

        if not bool(envs.FLLIPER_FORMHP_COLD_STREAM.get()):
            return 0.0
        wave = max(1, int(envs.FLLIPER_FORMHP_COLD_STREAM_WAVE.get()))
        ring = int(envs.FLLIPER_FORMHP_COLD_STREAM_RING.get())
        if ring <= 0:
            return 0.0
        deep = int(envs.FLLIPER_FORMHP_COLD_STREAM_RING_DEEP.get()) or ring
        g = ring_groups_for(int(rows), wave, ring, deep)
    except Exception:  # noqa: BLE001 -- no env registry (unit context): no ring beyond the measured one
        return 0.0
    return max(0, g - 2) * wave * expert_layer_bytes() / _MIB


def cold_group_batch_bytes(rows: int) -> int:
    """§40 (230dq: OOM card0 ``tried 168 MiB`` / ``100 MiB`` right before FORMHP-COLDSTREAM GROUPED OOM n_w 4 x W 32; 230dp
    CXXWARM; PF-LAYERMEM peak_over_start 168 / 361 / 456 MiB at 64 / 320 / 64 rows): the GROUPED cold layer of a scale-consuming format
    (``GpuStreamColdWave._grouped_layer``, formhp-coldgroup-nvfp4-1104 P-g) gathers the layer's used ring slices into one batch
    (``torch.cat`` of w13 / w2 + their scales) and converts THAT once -- a second buffer of the same bytes. Both live through the layer's
    tier calls, on the pass's stream: a FIXED term of every prefill pass that streams cold experts (one layer at a time, reused), never a
    per-row one, and none of the measured posts above (taken before P-g) carry it -- ``tier_transient_excess_bytes`` is 0 for NVFP4.
    Bytes: the experts one grouped layer can gather (the ring of a ``rows``-row window, ``ring_groups(rows)`` x wave slots -- more waves
    run the wave path; at most ``rows`` x top_k distinct lookups) x one expert-layer x 2 (the gathered batch and its converted copy).
    0 without the host's cold stream, with the grouped path off or for a format that converts the ring in place (no scales)."""
    try:
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

        cs = getattr(get_formhp_host_runtime(), "cold_stream", None)
    except Exception:  # noqa: BLE001 -- no host runtime (a peer, a unit context)
        return 0
    if cs is None or not bool(getattr(cs, "grouped_scales", False)) or int(rows) <= 0:
        return 0
    # review s40 M1: no batch can exist where the grouped path never runs -- the fused FP4 path takes the layer (``_grouped_layer`` is skipped), or the window is
    # narrower than the stream-all floor of the policy (half of it: the cell / explore forcing runs the floor's own widths). Not a price of 0 by accident: the term
    # is not booked for a pass that cannot build the batch.
    try:
        if getattr(cs, "fused", None) is not None:
            return 0
        floor = int(getattr(cs, "stream_all_min", 0) or 0)
        if floor > 0 and int(rows) < max(1, floor // 2):
            return 0
    except Exception:  # noqa: BLE001 -- unreadable: the term stays (the price can only be too high)
        pass
    try:
        slots = int(cs.ring_groups(int(rows))) * int(cs.wave)
        from flliper.srt import formhp_model_geometry as _fmg

        k = int(getattr(_fmg.boot_geometry(), "top_k", 0) or 0)
        if k > 0:
            slots = min(slots, int(rows) * k)
        from flliper.srt.layers.moe import formhp_cold_stream as _cs

        # review s40 (proposal 1): the gather reads the LIVE rows of one layer -- once a stream-all layer was seen, no batch holds more slots than the
        # high-water of those counts (x the margin: the tier map can move rows between plan and pass)
        hw = int(getattr(cs, "live_rows_hw", 0) or 0)
        if hw > 0:
            slots = min(slots, int(-(-hw * _cs.GROUP_MARGIN // 1)))
        geo = int(max(0, slots) * expert_layer_bytes() * 2)
        # §47: once this width's bucket has measured grouped batches, their largest (up to this bucket) x GROUP_MARGIN + one expert's pair,
        # never above the geometry bound. Review s47-s49 M4: an unreadable measurement is NOT a price of 0 -- it keeps the geometry bound (named once)
        try:
            m = _cs.group_measured_bytes(int(rows), cs)
        except Exception as _e:  # noqa: BLE001
            m = None
            if not getattr(cold_group_batch_bytes, "_said", False):
                cold_group_batch_bytes._said = True
                logger.warning("FORMHP-COLDSTREAM cold-group price: the measured batch could not be read (%s: %s) -- the geometry bound stays", type(_e).__name__, _e)
        if m:
            return min(geo, int(m * _cs.GROUP_MARGIN) + int(expert_layer_bytes() * 2))
        return geo
    except Exception:  # noqa: BLE001 -- unreadable geometry: the pre-§40 price
        return 0


def cold_group_batch_mib(rows: int) -> float:
    return cold_group_batch_bytes(rows) / _MIB


def prefill_chunk_growth_mib(rows: int) -> float:
    """MiB the plan books for a prefill chunk of ``rows`` rows on the host card (see the constants above)."""
    return PREFILL_GROWTH_MEASURED_MIB + PREFILL_TRANSIENT_MIB_PER_ROW * max(0, int(rows) - PREFILL_GROWTH_MEASURED_ROWS)


#: formhp-ggufroom-1031: the expert format the measured prefill posts above were taken with (formb12 / formb20 / formb66 / formb182:
#: NVFP4 on Marlin) -- their Marlin tier-call buffers are inside every measured number of the chunk price (plan anchor, slope,
#: allocator cache, small-chunk floor, pool seed). A format whose tier call holds more is priced by the DIFFERENCE, as a fixed term
#: of the pass (:func:`tier_transient_excess_bytes`).
MEASURED_TIER_FORMAT = "nvfp4"
_TIER_EXCESS_MEMO: Dict[Tuple[Any, ...], int] = {}


def tier_transient_excess_bytes(rows: int, fmt=None, geo=None) -> int:
    """formhp-ggufroom-1031: bytes ONE prefill tier call of the boot's expert format holds BEYOND the Marlin chain of
    :data:`MEASURED_TIER_FORMAT`, at ``min(rows, DEFAULT_PREFILL_SUB_CHUNK_ROWS)`` tokens (the host tier and every cold wave call
    the kernel per sub-chunk of at most that many rows -- ``formhp_worker_forward`` ``plan_chunks``, ``formhp_cold_stream``
    ``sub_chunk_rows``): a FIXED term of the pass above one sub-chunk, never a per-row one.

    Why (GGUF IQ4_XS boot a1152642b4 ``boot_weg2_dkrnfggufbbar1sw310311322_..._1031_132322.D.log``): FORMHP-PFPOOL PASS id=1 rows=3008
    pool_after_mib=2568 -> mib_per_row 0.8537, and the chunk room for the 15216-row sum was priced 0.8537 x 15360 rows (FORMHP-CHUNK-FIT
    rows=15360 need=10783 MiB after the kept pool's credit; "give 12818 MiB", slots/layer 182 -> 91, arena_mib -9756). The GGUF tier
    call (``gguf_arena._llama``: fp32 gate/up, a ``where`` copy of g / u and of y) holds 343 040 B per token at its peak against the
    Marlin chain's 69 160 B (H 2560, I 640, k 10) -> 535 MiB more per 2048-row sub-chunk, which the per-row ratio of a 3008-row pass
    spread over its rows and multiplied by five for a 15360-row pass. NVFP4 / INT4 g128 / every Marlin entry: 0 exactly (the same
    chain), so their prices stay byte-equal. 0 without an MoE geometry (top_k 0) or when the format cannot be read."""
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt import formhp_model_geometry as _fmg
        from flliper.srt.layers.moe.formhp_exchange import DEFAULT_PREFILL_SUB_CHUNK_ROWS

        f = fmt if fmt is not None else _ef.current()
        if f.name == MEASURED_TIER_FORMAT:
            return 0
        base = _ef.FORMATS[MEASURED_TIER_FORMAT]
        g = geo if geo is not None else _fmg.boot_geometry()
        h = int(getattr(g, "hidden", 0) or 0)
        i = int(getattr(g, "moe_intermediate", 0) or 0)
        k = int(getattr(g, "top_k", 0) or 0)
        a = int(getattr(g, "act_bytes", 0) or 0) or 2
        if h <= 0 or i <= 0 or k <= 0:
            return 0
        c = max(0, min(int(rows), int(DEFAULT_PREFILL_SUB_CHUNK_ROWS)))
        # formhp-ggufpf-1031: + the format's runtime price state (GGUF: the card's fused-chain verdict) -- a verdict that arrives or
        # FAILS re-prices the next pass instead of serving a memo of the other chain
        pk = f.prefill_tier_price_key() if hasattr(f, "prefill_tier_price_key") else None
        key = (f.name, f.descriptor, h, i, k, a, c, os.environ.get("FLLIPER_FORMHP_GGUF_LANE_SKIP"),
               os.environ.get("FLLIPER_FORMHP_GGUF_ARITH"), pk)
        v = _TIER_EXCESS_MEMO.get(key)
        if v is None:
            v = max(0, int(f.prefill_tier_transient_bytes(c, h, i, k, a)) - int(base.prefill_tier_transient_bytes(c, h, i, k, a)))
            if len(_TIER_EXCESS_MEMO) > 4096:
                _TIER_EXCESS_MEMO.clear()
            _TIER_EXCESS_MEMO[key] = v
        return int(v)
    except Exception as exc:  # noqa: BLE001 -- named once; the price keeps the measured posts alone (the pre-1031 price)
        if not _TIER_EXCESS_SAID:
            _TIER_EXCESS_SAID.append(1)
            logger.warning("FORMHP-PLAN tier transient excess not priced (%s: %s): the chunk price keeps the measured posts",
                           type(exc).__name__, exc)
        return 0


_TIER_EXCESS_SAID: List[int] = []


def tier_transient_excess_mib(rows: int, fmt=None, geo=None) -> float:
    """:func:`tier_transient_excess_bytes` in MiB."""
    return tier_transient_excess_bytes(rows, fmt, geo) / _MIB


@dataclass(frozen=True)
class FormHPPosts:
    """The fixed VRAM posts of Form B, in GiB, with their provenance.

    Every number is section 2.3's table line, named as the table names it.
    The drafter posts (``mtp_gib``, ``dflash2_gib``) and the PLE table are NOT
    constants: callers fill them from the checkpoint
    (``mtp_gib_from_tensor_headers`` / ``dflash2_gib_from_tensor_headers`` /
    ``ple_gib_from_tensor_headers``); the values in ``section_2_3()`` are the
    spec's nvidia-checkpoint figures, kept so the acceptance test reproduces
    section 2.3 byte for byte. ``mtp_gib`` only books VRAM when the solve runs
    ``drafter="mtp"`` (C2 default is DFlash2 -- see module docstring).
    """

    dense_gib: float  # attention+QSA+GDN+HC mixers+norms+shared experts+routers, BF16
    embed_head_gib: float  # embed_tokens + lm_head, both BF16, both on the host
    mtp_gib: float  # MTP drafter, booked ONLY when drafter="mtp"; FROM THE CHECKPOINT
    kv_bytes_per_token: int
    context_tokens: int
    gdn_spec_state_gib: float  # GDN recurrent + speculative state
    host_runtime_gib: float
    peer_runtime_gib: float
    dispatch_buffer_gib: float  # exchange buffers, per peer (host: inside runtime)
    vision_gib: float  # vision tower, on the single carries_vision card (boot plan: the host)
    corridor_gib: float  # soft planning corridor per card (section 2.3)
    #: DFlash2 drafter weights (the DEFAULT drafter). Spec post 1.2 GiB; the
    #: real Qwen3.8-Flash-Next-DFlash2-incoai checkpoint measures 1.123297
    #: GiB pure BF16 (read from its safetensors header 25.10., see
    #: ``dflash2_gib_from_tensor_headers``) -- a caller boots with the read
    #: value; the spec post keeps reproducing section 2.3 exactly.
    dflash2_gib: float = 1.2
    #: DFlash2 draft KV/state allowance (section 2.2 "draft KV ~0.1"), added
    #: to dflash2_gib whenever the DFlash2 drafter is booked.
    dflash2_draft_kv_gib: float = 0.1
    #: GiB the online FP8 quantiser frees in the dense post (formhp-fp8-1026). None = the spec's halving of the
    #: whole post (section 2.3's "+3.43" at 6.85). Read from the checkpoint (``formhp_dense_quant.
    #: dense_fp8_census_from_dir``): the quantiser converts only the policy's FP8 set (6.641 GiB BF16 on both NVFP4
    #: exports) and keeps routers / norms / tiny tables / PLE projections BF16 (0.207 GiB), and each FP8 row carries
    #: a 4 B scale -- so it frees 3.3175 GiB, not 3.425: the plan must price what the loader does.
    dense_fp8_savings_gib: Optional[float] = None
    #: formhp-sharedhc-1030: the part of the FP8 dense saving the shared experts + HC mixers contribute (checkpoint census,
    #: ``DenseFp8Census.shared_hc_savings_bytes``). Under ``shared_hc_precision="bf16"`` (default) the solve does NOT take it:
    #: those modules stay BF16. None = ``SPEC_SHARED_HC_FP8_SAVINGS_GIB`` (named spec value).
    shared_hc_fp8_savings_gib: Optional[float] = None
    #: KV bytes per token the MTP layer ADDS on top of ``kv_bytes_per_token``, booked ONLY under ``drafter="mtp"``
    #: (formhp-slots-1026). 0 = already inside ``kv_bytes_per_token`` -- the spec's 14143 is the NEXTN cell (target
    #: 13056 x 13/12) and carries the MTP layer for every drafter, which overbooked the DFlash2 default by 1087 B/token
    #: = 0.27 GiB (formhp-mtp-1026 open point). The measured posts carry the target cell 13056 + 1088 here.
    kv_mtp_extra_bytes_per_token: int = 0
    #: GiB of the vision ENCODE transient (ViT activations at the processor's largest image), booked next to
    #: ``vision_gib`` on the card that carries a BUILT tower (formhp-slots-1026; ``vision_encode_transient_mib``).
    #: 0 = not booked (the spec posts). It is ADDED to the runtime post, not maxed with it: the LM prefill's cached
    #: segments (at most a few hundred MiB each) cannot serve the ViT's 538 MiB fc1 blocks, so after a text prefill the
    #: encode allocates fresh segments.
    vision_transient_gib: float = 0.0
    #: GiB of the hyper-connection MIX transient of a prefill chunk on the host (formhp-dense-1026, formb22 OOM 26.10.): the mix runs in row blocks
    #: under a transient budget and this is the peak of the executed block sequence (``hc_mix_transient_mib``). 0 = not booked (the spec posts).
    #: ADDED to the runtime post: the runtime post's chunk-growth slope was fitted on <= 4096-row chunks with the UNBLOCKED mix and does not
    #: contain a bounded block (see the plan note).
    hc_mix_transient_gib: float = 0.0
    #: GiB of the PLE short conv's prefill transient on the host (formhp-dense-1026, formb25 OOM 26.10.): 3 x [rows, hc*hidden] bf16 (input x + conv in/out, formhp-hcpeak-1028) of the extend
    #: path after the fix (``ple_short_conv_transient_mib``). 0 = not booked (the spec posts). Added to the runtime post like ``hc_mix_transient_gib``.
    #: formhp-plepeak-1028: with FLLIPER_FORMHP_PLE_LOWPEAK (default ON) the same 3 copies are the WHOLE PLE layer's measured peak (gated_value +
    #: conv in/out; the layer before peaked at 9.5 copies). The chunk-growth slope (``PREFILL_TRANSIENT_MIB_PER_ROW``, formb20) was fitted while the
    #: layer held those 9.5 copies and this post is booked ON TOP of it -- likely too high now; re-fit from a low-peak boot (follow-up, not here).
    ple_conv_transient_gib: float = 0.0
    #: qwen-v100-1223: the part of ``peer_runtime_gib`` that is the cold ring (:func:`peer_cold_ring_mib`), so the solve can leave it out on a card that builds none. 0 = the post holds no
    #: ring (the spec posts, a model with its own measured partner items)
    peer_cold_ring_gib: float = 0.0
    #: ... and the part of it that is the zero-copy steps of the decode graphs (:func:`peer_ladder_zc_mib`): a card without a cold path of its own records none
    peer_zc_steps_gib: float = 0.0
    #: What the remainder of ``host_runtime_gib`` above the named items is, printed in the plan's runtime line.
    host_runtime_lump_note: str = "prefill transient / allocator cache (unmeasured at a 4096-row chunk)"
    source: str = "unset"
    #: formhp-planer-1026: the host card's allocator cache (``memory_reserved - memory_allocated``) at the worst point of
    #: a prefill chunk, booked as its OWN post (it used to hide inside ``host_runtime_gib``). Measured from the boots'
    #: ``PDFLIP-VRAM-PEAK`` lines (``allocator_cache_mib_from_logs``), scaled to the chunk by the measured slope. 0 = not
    #: booked separately (the spec posts: their runtime lump still carries it).
    allocator_cache_gib: float = 0.0
    #: formhp-placeregress-1027: the Form B host PREFILL GRAPH POOL (``formhp_pfgraph``, its own graph memory pool, captured after
    #: the decode graphs) as its OWN host post. It was only RELABELLED out of ``host_runtime_gib`` -- the formb16 census that lump
    #: was measured on predates the prefill graphs (formhp-pfgraph-1026, 26.10.) -- so the slot plan booked 0 for it while
    #: the pool budget took 192 MiB off the KV pools and the build measured 440-454 MiB (formb84 7b5337f398
    #: pool_mib=454.0, formb98 d04fcaf411 pool_mib=440.0). 0 = not booked (spec posts, prefill graphs off).
    prefill_graph_pool_gib: float = 0.0
    #: formhp-exprec-1029: VRAM of the expert precision switch on the host card / on each peer (layers/moe/formhp_exprec.ledger_mib:
    #: the decode graph workspace of the int8 / bf16 chain, the ZC fake-quant x buffer under w4a4, on the 5090 the PFFP4 prefill
    #: scratch wave). 0 = not booked (spec posts; every card on Marlin).
    exprec_host_gib: float = 0.0
    exprec_peer_gib: float = 0.0
    #: formhp-kvstream-1102: the card bytes of the resident K/V ring when the QSA K/V live in pinned host RAM (a CONSTANT, not per token: the
    #: ring holds the distinct blocks of one call). 0 = the K/V whole on the card (``kv_bytes_per_token`` then carries them). Booked inside
    #: the kv post (``kv_gib_for``), so the stage machine's elastic part stays the indexer keys alone.
    kv_ring_bytes: int = 0
    #: formhp-kvint8 (review 36 F4): the xqa pack scratch the int8 K/V cell adds over the fp8 cell's e4m3 byte-copy pack (bf16 pack, +1 B per value; a
    #: CONSTANT, shared by every layer: ``ModelGeometry.kv_int8_pack_scratch_bytes``). 0 = not int8 / not booked. Booked inside the kv post like the ring.
    kv_int8_pack_bytes: int = 0
    #: formhp-kvtop-plan-1106: the KV bytes between the elastic START stage and the TOP stage the plan books at once (a CONSTANT, booked
    #: inside the kv post like the ring) -- only where the runtime fixes the stage at the top anyway (FORMHP-KVSTREAM-STAGE: one grow to the
    #: top, then no stage machine) AND external partner cards take the expert slots the host gives up (``fill_external``): the one-time grow
    #: then has nothing to demote. 0 = not booked (every other boot: the same slots and tables). Provenance: "rule" at 0, "geometry"
    #: (the plan's own cell x (top - start)) when booked.
    #: formhp-kv-stage-lean-1111: with the lean stage
    #: (FLLIPER_FORMHP_KV_STAGE_LEAN, default ON) this is ALWAYS 0 -- the boot books the start stage only and the QSA index keys grow by
    #: use at run time; the booking is the LEAN=0 fallback for the fixed-top form (formhp_construct.kv_top_booking).
    kv_top_booked_bytes: int = 0
    #: formhp-planer-1026: provenance of every post, ``((field, kind, note), ...)``, kind one of ``POST_SOURCE_KINDS``.
    #: Read with ``source_of``; written with ``with_post`` / ``with_sources``. A tuple, so the frozen posts stay hashable.
    sources: Tuple[Tuple[str, str, str], ...] = ()

    def source_of(self, name: str) -> Tuple[str, str]:
        """(kind, note) of post ``name``; ("unset", "") when nobody named it."""
        for f, kind, note in reversed(self.sources):
            if f == name:
                return kind, note
        return "unset", ""

    def with_sources(self, **named: Tuple[str, str]) -> "FormHPPosts":
        """The same posts with ``name=(kind, note)`` provenance entries added (the newest entry wins)."""
        add = []
        for name, (kind, note) in named.items():
            _check_source(name, kind)
            add.append((name, kind, str(note)))
        return replace(self, sources=tuple(self.sources) + tuple(add))

    def with_post(self, name: str, value: float, kind: str, note: str, **extra) -> "FormHPPosts":
        """Replace post ``name`` by ``value`` and record where it came from (``extra`` = other plain field updates)."""
        _check_source(name, kind)
        return replace(self, sources=tuple(self.sources) + ((name, kind, str(note)),), **{name: value}, **extra)

    @property
    def kv_gib(self) -> float:
        return self.kv_bytes_per_token * self.context_tokens / _GIB

    def kv_gib_for(self, drafter: str) -> float:
        """The host KV post under ``drafter``: the target cell, plus the MTP layer's cell only when MTP drafts."""
        extra = int(self.kv_mtp_extra_bytes_per_token) if drafter == "mtp" and not _mtp_ring_stub(drafter) else 0
        return ((int(self.kv_bytes_per_token) + extra) * int(self.context_tokens) + int(self.kv_ring_bytes) + int(self.kv_int8_pack_bytes)
                + int(self.kv_top_booked_bytes)) / _GIB

    @classmethod
    def measured_formb(cls, mtp_gib: float, context_tokens: int = 262144,
                       prefill_chunk_tokens: int = PREFILL_GROWTH_MEASURED_ROWS,
                       booked_prefill_transient_mib: float = 0.0, *, geometry: Any = None,
                       host_total_mib: Optional[int] = None, peer_total_mib: Optional[int] = None,
                       boot_measure: Optional[Tuple[float, str]] = None,
                       ring_seats: Optional[Tuple[Any, Any]] = None,
                       ladder_rungs: int = 0) -> "FormHPPosts":
        """The Form B posts MEASURED on the formb boots of 26.10. (formhp-slots-1026), replacing section 2.3's [guess]
        runtime lump and the posts the census contradicts. Every number and its source line is in
        ``FORMB_MEASURED_POSTS`` below; the dense / head / MTP / FP8-saving posts stay the checkpoint reads of
        ``formhp_construct._measure_posts`` (the ledger confirmed them: dense_gib=5.312 vs plan 5.315)."""
        m = FORMB_MEASURED_POSTS
        # formhp-planer-rig-1026 (finding 26.10.): the computed posts
        # take the dimensions of the checkpoint being booked (``geometry``, formhp_model_geometry), the rig-measured posts
        # are "measured" only on the card they were measured on and a named seed elsewhere, and a boot measurement of THIS
        # rig (formhp_boot_measure) replaces the chunk transient + allocator cache
        from flliper.srt import formhp_model_geometry as _fmg

        geo = geometry if geometry is not None else _fmg.SEED
        hc_mib = hc_mix_transient_mib_for(prefill_chunk_tokens, geo)
        if boot_measure is not None:
            got_mib, got_note = boot_measure
            alloc = max(0.0, float(got_mib) - hc_mib - float(booked_prefill_transient_mib))
            alloc_src = ("measured", f"boot measurement of THIS rig: transient + cache {float(got_mib):.0f} MiB at a "
                                     f"{int(prefill_chunk_tokens)}-row chunk ({got_note}) less the hc mix post "
                                     f"{hc_mib:.0f} MiB booked from the geometry")
        else:
            # a chunk transient another post books from the geometry (the hc mix block peak) comes off the slope growth
            alloc, note = allocator_cache_post_mib(
                prefill_chunk_tokens, booked_transient_mib=booked_prefill_transient_mib + hc_mib)
            alloc_src = (rig_kind(host_total_mib, MEASURED_HOST_CARD_MIB),
                         note + rig_note(host_total_mib, MEASURED_HOST_CARD_MIB))
        cell = int(geo.kv_cell_bytes()) if geo.kind == "geometry" else int(m["kv_cell_bytes"])
        # formhp-ringplan-1110: the resident ring is priced by the boot's OWN rows (max_running_requests x speculative_num_draft_tokens, the ring
        # build's rule: formhp_kvstream.n_q_max_of), never by a fixed 6 seats; FLLIPER_FORMHP_KV_STREAM_SLOTS still wins inside kv_ring_bytes
        ring, ring_note = 0, ""
        if geo.kind == "geometry":
            from flliper.srt import formhp_kvstream as _ks

            if ring_seats is not None:
                n_q = _ks.n_q_max_of(ring_seats[0], ring_seats[1])
                ring_note = ring_basis_note(n_q, ring_seats)
            else:
                n_q = _fmg.UNKNOWN_SEATS_N_Q
                ring_note = ring_basis_note(n_q, None)
            ring = int(geo.kv_ring_bytes(n_q_max=n_q))
            if ring and ring_seats is None:
                logger.warning("FORMHP-RINGPLAN: the plan does not know the boot's seats / draft rows -- the resident K/V ring is booked for "
                               "n_q_max %d (6 seats x 8) as an ASSUMPTION; a boot with other seats builds another ring", n_q)
        pack8 = int(geo.kv_int8_pack_scratch_bytes()) if geo.kind == "geometry" else 0
        return cls(
            kv_ring_bytes=ring,
            kv_int8_pack_bytes=pack8,
            dense_gib=6.85,
            embed_head_gib=2.37,
            mtp_gib=mtp_gib,
            kv_bytes_per_token=cell,
            context_tokens=context_tokens,
            gdn_spec_state_gib=m["gdn_spec_state_mib"] / 1024.0,
            host_runtime_gib=(HOST_RUNTIME_NONCACHE_MIB + attention_backends_mib() - HOST_POST_POOL_ITEMS_MIB["attention backends + workspaces"]     # (the census was taken with 384 MiB of it)
                              + pdconc_side_mib() + wide_round_mib() + member_inbox_mib() + draft_vocab_mib() + penalty_tables_mib() + live_audit_mib() + draft_meter_mib() + pf2b_regions_mib(True)
                              - draft_index_list_less_mib()      # (and with the draft's index list, now that it has none)
                              + (EXCHANGE_REGION_HOST_BYTES + pdconc_lane_bytes() + swap_host_zone_bytes()) / _MIB) / 1024.0,
            allocator_cache_gib=alloc / 1024.0,
            peer_runtime_gib=peer_runtime_measured_mib(geo, ladder_rungs=ladder_rungs) / 1024.0,
            peer_cold_ring_gib=peer_cold_ring_mib(geo) / 1024.0,
            peer_zc_steps_gib=peer_ladder_zc_mib(ladder_rungs) / 1024.0,
            dispatch_buffer_gib=(EXCHANGE_REGION_PEER_BYTES + pdconc_lane_bytes() + swap_peer_post_bytes()) / _GIB,
            vision_gib=0.84,
            corridor_gib=1.00,
            dflash2_gib=m["dflash2_on_device_mib"] / 1024.0,
            kv_mtp_extra_bytes_per_token=cell // max(1, int(geo.attn_layers)),
            vision_transient_gib=vision_encode_transient_mib() / 1024.0,
            hc_mix_transient_gib=hc_mib / 1024.0,
            ple_conv_transient_gib=ple_short_conv_transient_mib_for(prefill_chunk_tokens, geo) / 1024.0,
            host_runtime_lump_note=(
                "driver / in-process non-torch / torch non-model runtime (measured: formb16 census less its allocator "
                f"cache {FORMB16_ALLOC_CACHE_MIB:.0f} MiB, which is the allocator-cache post now)"
            ),
            source="measured Form B posts formhp-slots-1026 (formb12 4096-row chunk + formb16 census) + allocator cache "
            "as its own post (formhp-planer-1026)",
        ).with_sources(**measured_formb_sources(prefill_chunk_tokens, alloc, alloc_src, geo=geo,
                                                host_total_mib=host_total_mib, peer_total_mib=peer_total_mib,
                                                ring_note=ring_note, ladder_rungs=ladder_rungs))

    @classmethod
    def section_2_3(cls, mtp_gib: float, context_tokens: int = 262144) -> "FormHPPosts":
        """The posts exactly as nf-formb-design-1025.md section 2.3 tabulates
        them (runtime posts 4.00/1.75 are Form A's measured 3.20/1.45 plus an
        8192-row prefill-chunk allowance the first boot replaces with
        [vram-census] values -- keep the section's numbers until it does).
        The DFlash2 posts keep their field defaults, which ARE the spec's
        (weights 1.2 GiB + draft KV 0.1 GiB, section 2.2/2.3)."""
        return cls(
            dense_gib=6.85,
            embed_head_gib=2.37,
            mtp_gib=mtp_gib,
            kv_bytes_per_token=14143,
            context_tokens=context_tokens,
            gdn_spec_state_gib=0.25,
            host_runtime_gib=4.00,
            peer_runtime_gib=1.75,
            dispatch_buffer_gib=0.20,
            vision_gib=0.84,
            corridor_gib=1.00,
            source="nf-formb-design-1025.md section 2.3 [calc] (runtime posts "
            "from boot fn8ah + 8192-row prefill allowance [guess])",
        ).with_sources(**{f: ("seed", "nf-formb-design-1025.md section 2.3 table") for f in POST_FIELDS})


#: What the host card spends AFTER the KV / mamba pools exist, per named item, in MiB -- MEASURED on the formb11 boot
#: (boot_weg2_dkrnfnvfp4bbar1sw310260645_5dea20603f_1026_064545.D.log, host rank 0, window pool built at page 64):
#:   attention backends (target flashinfer + QSA + the draft backend; float workspace alone 384 MiB):
#:       [vram-idle] after pools free 2.968 GiB -> "Capture draft verify CUDA graph begin ... avail mem=2.45 GB" = 0.518 GiB
#:   draft verify graph: "Capture draft verify CUDA graph end ... mem usage=0.03 GB"            = 31 MiB after the capture; 256 MiB DURING it (bootfix 090623Z) -- booked
#:   post-capture runtime (QSA prewarm, JIT modules, lane windows): avail 2.42 GB -> FORMHP-LOAD-LEDGER free 2.146 GiB = 0.274 GiB
#: The sum (842 MiB) is what an unbooked pool sizing spends out of the corridor (formb8 ended with 0.001 GiB free).
#: Order matters: these are allocated AFTER ``_init_pools``, so the pool budget (``pool_budget_mib``) must leave them.
DRAFT_VERIFY_GRAPH_MIB = 256
#: formhp-bs32go-1111 (boot 092534, NF_FORMB_SEATS=32, DENSE ladder of 28 draft-verify rungs): "PDFLIP-GRAPH-UPLOAD card_free_after" fell 2589 (bs32) -> 1505 (bs24) -> 617 (bs16) -> 93 (bs10)
#: -> 19 MiB over the draft verify capture, ~2.57 GiB of graph-pool growth against the 256 MiB above (measured at 8 seats). The growth is per rung above the 8-seat form: ~92 MiB per
#: rung of that dense ladder = ~96 MiB per seat above 8. Booked from the seat count until a boot with the 15-rung SEAT_LADDER (profile df7dd7c013 / 26f037ecd0) measures it again.
DRAFT_VERIFY_GRAPH_PER_SEAT_ABOVE_8_MIB = 96
#: v100-1224 (FORMHP-DRAFT-CELLS): the 256 MiB are FlashInfer's list of K/V indices for the draft's graphs -- draft rows x context x 4 B = 64 x 1,048,576 x 4 (init_cuda_graph_state) -- and stay as long as
#: the server runs. A draft with int8 cells has an attention of its own and no such list: its post is the graphs' own 31 MiB (above) and the attention's 5 MiB of room.
DRAFT_WINDOW_GRAPH_MIB = 40


def plan_seats() -> int:
    """formhp-bs32-hf7d5-1112: the decode seat count the PLAN prices, known at plan time. The sampling-verify geometry that ``formhp_chunk_fit`` registers (``_VERIFY_GEOM["seats"]``) can
    still be 0 when the pools are sized (it is registered by the host scheduler after the plan), so the order is: that registration when set, else the launch's own
    ``max_running_requests`` (``runtime_context.get_server_args``), else the top rung of its ``cuda_graph_bs_decode`` ladder, else 0 (unknown: the 8-seat booking). Never raises."""
    try:
        from flliper.srt import formhp_chunk_fit as _cfg

        n = int(_cfg._VERIFY_GEOM.get("seats", 0) or 0)
        if n > 0:
            return n
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): ask the server args
        pass
    try:
        from flliper.srt.runtime_context import get_server_args

        sa = get_server_args()
        n = int(getattr(sa, "max_running_requests", 0) or 0)
        if n > 0:
            return n
        lad = getattr(sa, "cuda_graph_bs_decode", None)
        if lad:
            return max(int(b) for b in lad)
    except Exception:  # noqa: BLE001 -- no server args up (bare unit test)
        pass
    return 0


def draft_index_list_less_mib() -> int:
    """What this launch's host does not spend on an index list for its draft (0 = the draft is FlashInfer's, or nobody has asked for its cells yet: the plan does, before it adds up its posts)."""
    from flliper.srt import formhp_draft_cells as dc

    return DRAFT_VERIFY_GRAPH_MIB - DRAFT_WINDOW_GRAPH_MIB if dc.planned() == dc.INT8 else 0


def draft_verify_graph_mib(seats: int) -> int:
    """MiB the draft verify graph capture spends DURING the capture for ``seats`` seats: 256 up to 8 seats, + 96 per seat above 8 (2560 at 32); 216 less for a draft with int8 cells."""
    return DRAFT_VERIFY_GRAPH_MIB - draft_index_list_less_mib() + max(0, int(seats) - 8) * DRAFT_VERIFY_GRAPH_PER_SEAT_ABOVE_8_MIB

#: ... of which FlashInfer's float workspace was this many MiB (its default). pd-v100 1223: a boot that asks for another size books that one (:func:`attention_backends_mib`)
ATTENTION_WORKSPACE_MEASURED_MIB = 384
HOST_POST_POOL_ITEMS_MIB: Mapping[str, int] = {
    "attention backends + workspaces": 530,
    # formhp-roomoom-1110 (bootfix 090623Z: "Capture draft verify CUDA graph ... OutOfMemoryError: Tried to allocate 256.00 MiB ... 155.81 MiB is free" and "CAPTURE-MAP failed ...
    # cuMemCreate(device 6 MiB) ... OUT_OF_MEMORY" with avail mem=0.40 GB at the capture): the 31 MiB of formb11 were the graph's pool AFTER the capture ("mem usage=0.03 GB"); the
    # capture itself allocates 256 MiB (the draft decode's staging) before it. The booked MiB is the MEASURED need of the step, not the post-capture residue: the experts' first
    # placement and the KV pool budget both leave it, and the post-capture runtime / surplus event hands it to the experts as soon as the capture ended.
    "draft verify graph": DRAFT_VERIFY_GRAPH_MIB,
    "post-capture runtime": 281,
}
#: nemochonk-1219 (q1): the PLAN PROFILE of a model whose host runtime is not the Qwen Form B boots' the tables of this module were
#: measured on. Set by the boot plan of that model before anything is booked (``formhp_construct._ml5_plan_profile``), empty for
#: every other boot (the Qwen plan reads the tables as they are). Keys:
#:   "post_pool_items"  {item of HOST_POST_POOL_ITEMS_MIB: MiB measured for the model}
#:   "side_by_need"     True = the host's side posts are booked when THIS boot can need them (formhp_vram_ledger.host_side_items_mib):
#:                      the KV-AHEAD pool with an armed K/V ladder, the copy-ahead slots when cold experts can exist, and the prefill
#:                      pass itself as a fixed post when nobody lends its room
#:   "pass_mib_at_4096" MiB one prefill pass of 4096 rows holds on the host (kept pass pool + the chunk's priced need), measured
#:   "pass_peaks"       ((pass width, MiB, boots, where), ...): the largest hold ever measured by pass width -- the fixed pass post follows them
#:                      (formhp_vram_ledger.pass_peak_mib) instead of the 4096 figure times the width; nemochonk-1222
#:   "pool_seed_mib_per_row" the pass pool's MiB a row until the boot measured a pass of its own (formhp_pfpool.seed_pool_mib_per_row;
#:                      nemochonk-1219 p6), measured; absent = the Qwen boots' seed
#:   "small_floor_mib_per_row" the per-row floor of CHUNK-FIT's small-chunk price (formhp_chunk_fit.small_floor_mib_per_row; nemochonk-1219
#:                      p8), from the model's measured passes; absent = the Qwen boots' constant 0.40
#:   "prefill_graphs_off" why this model's boot builds no prefill graphs and books no pool for them (formhp_pfgraph.pfgraph_off_why); absent = built,
#:                      booked and self-tested; nemochonk-1222
#:   "copy_ahead"       False = the cold stream's copy-ahead cannot run for this model (no slot pair is ever allocated): the plan
#:                      books no 'copy-ahead slots'. Absent / True = booked by the rules of ``host_side_items_mib``. The value is
#:                      the gate's own class question (``formhp_copy_ahead.class_gate``), "copy_ahead_why" its reason
#:   "host_runtime_items" {name: MiB} host runtime items of THIS model beyond the tables (nemochonk-1221 k40: the MXFP8 GEMM workspaces
#:                      the boot selftest makes) -- named items of the host runtime post (``host_runtime_items_gib``); the model's runtime
#:                      post carries their sum (``formhp_construct._measure_posts_ml5``); "host_runtime_items_why" where their MiB
#:                      come from (k41: the last boot's measured reading from the VRAM ledger's store, else the libraries' figures)
#:   "host_item_phases" {item name: ledger phase} the phase a named host runtime item becomes real in, where it is not the table's
#:                      (``formhp_vram_ledger._RUNTIME_ITEM_PHASE``): an item booked before it exists reads as over-booked in the
#:                      boot self-test and hides an unbooked one beside it (k40: the exchange region and the cxxloop recordings land
#:                      after the pools on Mistral Large 5)
#:   "mtp_ring_mib"     MiB of the MTP ring inside the drafter post (noted by the construction when it adds the ring,
#:                      :func:`note_model_profile`); "mtp_ring_phase" the phase the ring becomes real in (the ledger books it apart
#:                      from the drafter's weights)
#:   "source"           where the numbers were read
_MODEL_PROFILE: Dict[str, Any] = {}

#: the ledger phases a profile may name (formhp_vram_ledger.PHASES, repeated here: this module does not import the ledger)
PROFILE_PHASES: Tuple[str, ...] = ("init", "load", "load-draft", "pools", "pools-draft", "capture", "serve")


def set_model_profile(profile: Optional[Mapping[str, Any]]) -> None:
    """Register (or with None / {} clear) the boot's model plan profile. An item the table does not know is refused by name."""
    prof = dict(profile or {})
    unknown = sorted(set(prof.get("post_pool_items") or ()) - set(HOST_POST_POOL_ITEMS_MIB))
    if unknown:
        raise KeyError(f"model plan profile: {unknown} is no item of HOST_POST_POOL_ITEMS_MIB {sorted(HOST_POST_POOL_ITEMS_MIB)}")
    bad = sorted(f"{k} -> {v}" for k, v in dict(prof.get("host_item_phases") or {}).items() if v not in PROFILE_PHASES)
    if prof.get("mtp_ring_phase") is not None and prof["mtp_ring_phase"] not in PROFILE_PHASES:
        bad.append(f"mtp_ring_phase -> {prof['mtp_ring_phase']}")
    if bad:
        raise KeyError(f"model plan profile: {bad} names no ledger phase of {PROFILE_PHASES}")
    _MODEL_PROFILE.clear()
    _MODEL_PROFILE.update(prof)


def note_model_profile(key: str, value: Any) -> bool:
    """nemochonk-1221 (k40): add ONE figure the construction learns after the profile was registered (the MTP ring's MiB) -- only when a
    profile is registered (the Qwen plan has none and stays as it is). True when noted."""
    if not _MODEL_PROFILE:
        return False
    _MODEL_PROFILE[str(key)] = value
    return True


def model_profile() -> Dict[str, Any]:
    return dict(_MODEL_PROFILE)


#: formhp-cublaswf-1028: the post-pool item of the prefill wavefront's persistent children -- K - 1 threads (formhp-vramdiff-1028:
#: range 0 runs on the calling thread) x (cublasCreate's raw driver bytes + torch's cuBLAS workspace of the forward stream). Floor
#: on the 5090: 3 x (56 + 32) = 264 MiB (352 with one child per range cost formb145 144 host rows at every KV stage; formb139 measured
#: 4 x (52.5 drv + 26.4 ws) = 315.4 against the first booking 256); the construction's "FORMHP-PFOVERLAP cublas prewarm ...
#: ws_mib= drv_mib=" measurement raises it for every reader after it (``formhp_pf_overlap.cublas_booking_mib``). Unbooked,
#: formb137 paid it inside its first wavefront chunk and died in cublasCreate.
PF_WAVEFRONT_CUBLAS_ITEM = "prefill wavefront cuBLAS handles + workspaces"
PDCONC_SIDE_ITEM = "pdconc side thread attention workspace + cuBLAS"
#: v100-1224 (FORMHP-DRAFT-VOCAB, speculative/formhp_draft_vocab): made before the draft's capture (:func:`draft_vocab_mib`)
DRAFT_VOCAB_ITEM = "draft vocabulary (order of the head's rows, a byte a draft row)"
#: formhp-cxxloop-1029 (U4b): the C++ round engine's recorded stretches (FORMHP-CXXLOOP stage TAIL) keep their captured segments'
#: tensors in the shared decode capture pool (formhp_commit_graph._TorchGraph) for the life of the process, + FORMHP-ROUND-RNG's
#: counter word. Rule: every new graph pool / recording is booked. Formula, largest key: MAX_BS 8 x block 8 = 64
#: rows; per recorded stretch ~20 live row tensors of <= hidden 2560 x bf16 (accept / commit outputs, the draft-KV projection and
#: k/v of the append, the chained draft's block prep, the selector accept's clones) = 64 x 20 x 5 KiB = 6.25 MiB, + the persistent
#: per-key outputs (out tokens, commit, lengths, bonus: < 4 KiB/key x 64 keys) + 1 MiB RNG self-test transient -> 8 MiB; the
#: pool is shared (a capture reuses what an earlier capture freed), so the largest key, not the sum over keys, sets it. The engine
#: measures the reserved bytes around every recording (FORMHP-CXXLOOP ... pool_mib=) and names it when the total passes this booking.
CXXLOOP_RECORD_ITEM = "C++ round engine recordings (cxxloop)"
CXXLOOP_RECORD_POOL_MIB = 8


#: What they were MEASURED to hold (the engine's own line at the end of the warm-up, ``FORMHP-CXXLOOP stage=tail VRAM``; a DFlash2, 8 batch sizes, 16 keys, three starts: 26, 32 and 34 MiB): the allocator takes one segment, and the
#: driver up to 14 MiB for the executable graphs, which are in no tensor of the formula above. So much, and so much a key.
CXXLOOP_RECORD_SEGMENT_MIB, CXXLOOP_RECORD_KEY_MIB = 20.0, 0.9


def cxxloop_record_keys() -> int:
    """How many rounds the boot records, by its own count (``formhp_cxxwarm.key_census``): one a batch size greedy, one with a temperature, one with a penalty."""
    from flliper.srt import formhp_cxxwarm as cw

    return int(cw.key_census(plan_seats() or 8)["tail"])


def cxxloop_record_pool_mib() -> int:
    """What the plan books for the recordings: as many as the boot makes, at the measured price, and never less than the formula for the launch's rows (formhp-seats-1109: ``8 x rows / 64``, never below 8)."""
    rows = CXXLOOP_RECORD_POOL_MIB * max(1.0, lane_rows_max() / 64.0)
    try:
        return int(math.ceil(max(rows, CXXLOOP_RECORD_SEGMENT_MIB + CXXLOOP_RECORD_KEY_MIB * cxxloop_record_keys())))
    except Exception:  # noqa: BLE001 -- the boot's list of rounds is not importable (bare unit test): the formula alone
        return int(rows)


#: what a model's recordings were MEASURED to hold beyond that formula -- an item of the model's own (profile "host_runtime_items", formhp_construct.ml5_recordings_item)
CXXLOOP_RECORD_MORE_ITEM = "C++ round engine recordings, measured above the formula"


def cxxloop_record_booked_mib() -> int:
    """Everything the plan books for the recordings on the host card: the formula, and the boot model's measured rest."""
    return cxxloop_record_pool_mib() + int(math.ceil(float(dict(_MODEL_PROFILE.get("host_runtime_items") or {}).get(CXXLOOP_RECORD_MORE_ITEM, 0) or 0)))


#: CUDA context of the host card: NVML total 32607 MiB - torch total 31.358 GiB (formb11). Outside torch, inside the card.
#: formhp-vramledger-1029: this is the DRIVER-RESERVED part (NVML total - cudaMemGetInfo total, the same 496 MiB in every
#: boot; the 3080: 20480 - 20055 = 425): no process can allocate it. The in-process CUDA context is the next item.
HOST_CUDA_CONTEXT_MIB = 495
#: formhp-vramledger-1029: what the host process holds on the card BEFORE the weights (CUDA primary context, the modules loaded
#: so far, the process's first device buffers), outside torch's model tensors. MEASURED boot 190b (4cf36229e
#: FORMHP-POOL-BUDGET "pre-load free 30.62 GiB" of the CUDA total 31.358 GiB) = 755 MiB. It was inside the unnamed 1.25 GiB of
#: the runtime lump (formb16: in-process non-torch 1164 MiB); the VRAM ledger's 'init' self-test re-measures it every boot.
HOST_PRELOAD_CONTEXT_MIB = 755
HOST_PRELOAD_CONTEXT_ITEM = "CUDA context + pre-load device buffers (in-process, measured 190b)"
#: Form B exchange region in VRAM: the directed BAR1 region 'formhp-exchange' lives on the PEERS (80.02 MiB each, formb11:
#: "own 80.01974487304688 MiB"); the host's own region is 0.0 MiB (peer -> 5090 BAR1 write does not work; to_host stays
#: host_staged in pinned shared memory). window_bytes = 83906784 (FORMHP-TRANSPORT line).
EXCHANGE_REGION_PEER_BYTES = 83_906_784
#: formhp-push-1026 (H1): the host's inbox is a directed region in the 5090's VRAM ('formhp-exchange-up', edges 3080 -> 5090,
#: the same window_bytes as the peers' region) -- the 3080s write their partials into it (posted writes). Was 0 (host-staged).
EXCHANGE_REGION_HOST_BYTES = EXCHANGE_REGION_PEER_BYTES
#: formhp-pdconc1b-lane-1029 (layers/moe/formhp_lane.py): lane D lies behind the control tail of the SAME exchange window, so the
#: host region AND each peer region grow by its span -- booked here at the largest door slot (formhp_rows.DOOR_ADAPTER_MAX_ROWS)
PDCONC_LANE_ROWS_MAX = 64
PDCONC_LANE_ALIGN = 4096


def lane_rows_max() -> int:
    """formhp-seats-1109: the lane's booking rows = the larger of the old fixed 64 and this launch's decode rows (seats x block, ``formhp_rows.decode_rows``): more than
    8 seats must not under-book the lane (``formhp_lane.lane_extra_bytes`` uses the real rows). Unchanged (64) for <= 8 seats and when no server args are up."""
    try:
        from flliper.srt import formhp_rows
        from flliper.srt.runtime_context import get_server_args

        return max(PDCONC_LANE_ROWS_MAX, int(formhp_rows.decode_rows(get_server_args())))
    except Exception:  # noqa: BLE001 -- bare unit test / no server args
        return PDCONC_LANE_ROWS_MAX


PF2B_REGIONS_ITEM = "pf2b stage regions (formhp_pf2b_boot)"
#: the TP peers of the rig's plan (the 3080s) -- the cards that open the PF2b regions besides the host (formhp_topology.PLANNED_PEERS)
PF2B_TP_PEERS = 2


def pf2b_regions_mib(host: bool) -> int:
    """09.11.
    (the earlier decision is
    superseded): 0 BY DEFAULT -- the PF2b regions are leased per episode (``formhp_pf2b_boot.episode_regions_on``), nothing is booked into the
    plan's expert space (5090 109 seats, 3080 142). The rest of this text is the EMERGENCY form (FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0), where
    the booking follows what is HELD: 0 too when the credit precondition of the planned topology fails or the device smoke is not given
    (formhp-pfwidth-1109 F-A, ``formhp_pf2b_boot.booking_blocked_why``).

    formhp-pf2b-runner-1108 REAL_RUNNER: the PF2b stage regions a TP card opens at CONSTRUCTION -- after the KV / mamba pools were sized
    (model_runner.alloc_memory_pool -> init_memory_pool, model_runner.py:1466, runs before init_cuda_graphs -> _run_formhp_construct,
    model_runner.py:1844). Booked like pdconc_side_mib: in the host's runtime post (the plan's expert space pays) AND its post-pool
    reserve (the KV pool budget leaves it free); on a TP peer in its post. 0 with FLLIPER_FORMHP_PF2B_REGIONS=0 or
    FLLIPER_FORMHP_PF2B_REGIONS_BOOK=0 (default ON; the boot names an unbooked excess, formhp_pf2b_boot.boot_open)."""
    if str(os.environ.get("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return 0   # the booking alone off (the formhp unit conftest pins historic boots' posts with it); the regions still open
    try:
        from flliper.srt import formhp_pf2b_boot as _pbt

        if _pbt.episode_regions_on():
            return 0   # 09.11.: the regions open PER EPISODE out of a lease (formhp_pf2b_epreg) -- nothing to book at boot
        from flliper.srt import formhp_topology as _topo

        n_owners = 1 + _topo.PLANNED_PEERS + _topo.external_peers()
        planned = int(-(-_pbt.planned_bytes(bool(host), n_owners=n_owners) // _MIB))
        if planned <= 0:
            return 0
        # formhp-pfwidth-1109 F-A: book only what is HELD. The PF2b switch stays ON; a region set that cannot open (credit precondition of
        # the planned topology) or whose stage runner cannot run (device smoke not given) is not reserved in the expert-space arithmetic
        # (230v7xa: 92 instead of 109 expert seats on the 5090, given back by REBOOK after the seats were counted).
        why = _pbt.booking_blocked_why(tp_world=1 + PF2B_TP_PEERS)
        if why:
            _log_pf2b_not_booked(bool(host), planned, why)
            return 0
        return planned
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


_PF2B_NOT_BOOKED_LOGGED: set = set()


def _log_pf2b_not_booked(host: bool, planned_mib: int, why: str) -> None:
    """One FORMHP-PF2B-BOOK line per (card kind, reason): what the plan did NOT reserve and why (the effect of F-A on the seat count)."""
    key = (bool(host), str(why))
    if key in _PF2B_NOT_BOOKED_LOGGED:
        return
    _PF2B_NOT_BOOKED_LOGGED.add(key)
    try:
        logging.getLogger(__name__).info(
            "FORMHP-PF2B-BOOK not booked %s: %d MiB of PF2b stage regions stay out of the plan (%s) -- the booking follows what is held "
            "(PF2b stays ON; FLLIPER_FORMHP_PF2B_REGIONS_BOOK=0 books nothing, the REBOOK still hands back an excess at boot)",
            "host" if host else "tp-peer", int(planned_mib), why)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: nemochonk-1223: the item of the one-request round (:func:`wide_round_mib`)
WIDE_ROUND_ITEM = "wide round (graph + key ring)"
#: the item of FORMHP-PENALTY's tables (:func:`penalty_tables_mib`)
PENALTY_ITEM = "penalty tables (token counts + biases of every seat)"
#: the item of what the live audit's thread keeps on the card (:func:`live_audit_mib`)
LIVE_AUDIT_ITEM = "live audit: the buffers of its thread (FORMHP-LIVE-AUDIT)"
#: the item of an instrument, there only where a start asks for it (:func:`draft_meter_mib`)
DRAFT_METER_ITEM = "draft meter: the drafter's rows and what they are held against (DS41 DRAFT METER)"


def pdconc_side_mib() -> int:
    """formhp-pdconc-1029 (formb202pd 30.10. boot death, 'per-rank budget leaves no GPU memory for the KV cache', 203 MiB
    short): thread B's attention workspace + cuBLAS (``formhp_pdconc.side_booking_mib``, PDCONC_SIDE_ITEM) is NEW memory -- not
    part of the formb16 census ``HOST_RUNTIME_NONCACHE_MIB`` measures. Named only inside that measured lump (``host_post_pool_items_mib``)
    it shrank the unnamed rest (0.50 -> 0.04 GiB) instead of the expert space, while the post-pool reserve took the same 472 MiB off
    the KV pool budget: KV paid it twice over its minimum. It is ADDED to the host runtime post here, so the plan's expert space
    (VRAM = experts, elastic) pays it and the KV budget is what it was (the post-pool reserve keeps it free for the allocation at
    detach). 0 while the side path's switches are off."""
    try:
        from flliper.srt import formhp_pdconc as pdc

        return int(pdc.side_booking_mib())
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


def wide_round_mib() -> int:
    """nemochonk-1223 FORMHP-WIDE-ROUND (speculative/formhp_wide_round): the graph and the key ring of the one-request round -- new memory like the item above: named in ``host_post_pool_items_mib`` and ADDED to
    the runtime post of both models (the 95B's is this one plus its own). 0 = switched off."""
    try:
        from flliper.srt.speculative import formhp_wide_round as wr

        return int(wr.booking_mib())
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


#: v100-direkt-1228 (layers/moe/formhp_member_windows): the V100s of the world compute card to card: each has its inbox in its own memory, and the host card's inbox holds their answers too
MEMBER_INBOX_ITEM = "exchange region of the V100s' answers (FORMHP-V100-WINDOWS)"
V100_WINDOW_ITEM = "V100 member: its exchange window, pinned into BAR1 (FORMHP-V100-WINDOWS)"


_MEMBER_WINDOWS_SAID: set = set()


#: what a 3080 holds less than the posts say that were measured while its exchange window was as long as the host's
PEER_WINDOW_ITEM = "peer: the empty part of its exchange window, no longer there (FLLIPER_FORMHP_SHORT_WINDOWS)"


def peer_window_saving_mib() -> int:
    """MiB (whole, rounded down) a 3080's window is shorter than the host's; 0 = as long. Never raises."""
    try:
        from flliper.srt.formhp_construct import planned_exchange_geometry

        g = planned_exchange_geometry()
        return max(0, int((int(g.window_bytes) - int(g.window_bytes_of(1))) // _MIB))
    except Exception as exc:  # noqa: BLE001 -- a card that books too much is safe
        logging.getLogger(__name__).debug("short peer windows not in the plan: %s: %s", type(exc).__name__, exc)
        return 0


def member_window_bytes() -> Tuple[int, int]:
    """(a V100's window, its share of the host card's inbox) in bytes, by the exchange's own arithmetic over the boot's geometry; (0, 0) = no V100 in the world, or the windows are off. Never raises."""
    try:
        from flliper.srt import formhp_topology as _topo
        from flliper.srt.layers.moe import formhp_member_windows as _mw

        if int(_topo.world_member_count()) <= 0 or not _mw.on():
            return 0, 0
        from flliper.srt.formhp_construct import planned_exchange_geometry

        g = planned_exchange_geometry()
        return g.window_bytes_of(g.peers[-1]), g.buffer_depth * g.part_chunk_bytes
    except Exception as exc:  # noqa: BLE001 -- nothing booked is an allocation nobody knows of: said, once a reason
        why = f"{type(exc).__name__}: {exc}"
        if why not in _MEMBER_WINDOWS_SAID:
            _MEMBER_WINDOWS_SAID.add(why)
            logging.getLogger(__name__).warning("FORMHP-V100-WINDOWS not booked in the plan: %s", why)
        return 0, 0


def member_inbox_mib() -> int:
    """What the host card's inbox is larger for the answers of the world's V100s (new memory beside the census lump: added to the runtime post of every model and named in it, like :func:`wide_round_mib`)."""
    _own, share = member_window_bytes()
    if not share:
        return 0
    from flliper.srt import formhp_topology as _topo

    return int(math.ceil(share * _topo.world_member_count() / _MIB))


def draft_vocab_mib() -> int:
    """v100-1224 (FORMHP-DRAFT-VOCAB): the DFlash draft's list on the 5090, new memory beside the census lump -- added to the host runtime post and named in it, as thread B's workspace. 0 while its switch is
    off, and for a model with a profile of its own (Mistral Large 5 and the 422B draft with MTP heads)."""
    if _MODEL_PROFILE:
        return 0
    try:
        from flliper.srt.speculative import formhp_draft_vocab as dv

        return int(dv.booking_mib())
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


def penalty_tables_mib() -> int:
    """FORMHP-PENALTY (speculative/formhp_penalties): how often each seat's answer holds each token, and its biases -- 8 bytes a token and seat, made with the pools. New memory like the
    items above, booked the same way. The vocabulary is the model profile's, else the Qwen's. 0 = switched off, or a model whose rounds with drafts are its own (profile ``own_rounds``: they go one token at a time for such a request)."""
    if _MODEL_PROFILE.get("own_rounds"):
        return 0
    try:
        from flliper.srt.speculative import formhp_penalties as pen

        return int(pen.booking_mib((plan_seats() or 8) + 1, int(_MODEL_PROFILE.get("vocab_size") or pen.VOCAB_QWEN)))
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


def live_audit_mib() -> int:
    """FORMHP-LIVE-AUDIT (layers/moe/formhp_live_audit.Room): the thread that holds the live experts against host storage works in bytes of its own, taken at the first idle boundary and never given back. 0 = switched off."""
    try:
        from flliper.srt.layers.moe.formhp_live_audit import booked_mib

        return int(booked_mib())
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


def draft_meter_mib() -> int:
    """DS41 DRAFT METER (models/deepseek_v41_meter): 0 = nobody has asked for it, as ever but for a measurement."""
    try:
        from flliper.srt.models.deepseek_v41_meter import booked_mib

        return int(booked_mib(plan_seats() or 1))
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


def pdconc_lane_bytes(hidden: int = 2560, top_k: int = 10, rows: Optional[int] = None) -> int:
    """Bytes lane D adds to every exchange region (0 while ``FLLIPER_FORMHP_PDCONC_LANE`` is off): page pad + the larger side --
    host: flags + 2 seats x (header + rows x hidden x fp32); peer: flags + header + rows x (hidden x bf16 + top_k x (id + weight)).
    An upper bound of ``formhp_lane.lane_extra_bytes`` on the NF model (hidden 2560, top-k 10), pinned by its test."""
    v = str(os.environ.get("FLLIPER_FORMHP_PDCONC_LANE", "1") or "1").strip().lower()
    if v in ("0", "false", "no", "off", "n"):
        return 0
    # Q1 pdconc1b S2: FLLIPER_FORMHP_PDCONC=0 is the whole kill switch (formhp_lane.enabled reads the same predicate): no lane, no
    # post. formhp-prefill-first-1104: prefill-first (the code default) is off the same way -- raw env, rank-uniform.
    from flliper.srt import formhp_prefill_first as _pf

    if not _pf.pdconc_env_on():
        return 0
    rows = lane_rows_max() if rows is None else int(rows)
    host = 16 + 2 * (16 + int(rows) * int(hidden) * 4)
    peer = 16 + 16 + int(rows) * int(hidden) * 2 + int(rows) * int(top_k) * 8
    return PDCONC_LANE_ALIGN + max(host, peer)
#: formhp-p2p-1026: the cascade's BAR1 swap region on each peer (formhp_swap_cascade.SwapBar1Lanes, directed host -> peer):
#: SWAP_BAR1_SLOTS DOWN + as many UP slots of one expert each (64 B header + the Marlin codec form, 4 KiB aligned) + the
#: region's bring-up check area (3 ranks x 64 KiB). Booked in the peer dispatch post beside the exchange region.
SWAP_BAR1_SLOTS = 32
SWAP_BAR1_PEER_BYTES = 3 * 64 * 1024 + 2 * SWAP_BAR1_SLOTS * (-(-(64 + EXPERT_LAYER_BYTES + 7 * 64) // 4096) * 4096)
#: formhp-p2pslots-1028: the AUTO slot count (FLLIPER_FORMHP_SWAP_P2P_SLOTS_AUTO) is capped here -- 256 slots = 2 x 256 x 2.7 MiB
#: = 1.35 GiB per 3080, far inside its 32-GiB BAR1; the binding limit is the 3080's VRAM, never the BAR
SWAP_BAR1_AUTO_CAP = 256


def swap_bar1_slot_bytes() -> int:
    """One BAR1 swap slot (64 B header + one expert-layer in the Marlin codec form, 4 KiB aligned) -- the plan's estimate of
    ``SwapBar1Lanes.stride`` (formhp-expfmt-1030: the boot's expert format)."""
    return -(-(64 + expert_layer_bytes() + 7 * 64) // 4096) * 4096


def swap_bar1_peer_bytes(slots: int) -> int:
    """The 3080's ``formhp-swap`` region for ``slots`` DOWN + ``slots`` UP slots (+ the bring-up check area)."""
    return 3 * 64 * 1024 + 2 * int(slots) * swap_bar1_slot_bytes()


def swap_bar1_explicit_slots() -> Optional[int]:
    """formhp-p2pslots-1028: ``FLLIPER_FORMHP_SWAP_P2P_SLOTS`` (> 0) -- an explicit slot count per 3080, BOOKED in the peer
    dispatch post (the plan then gives that 3080 fewer expert slots for it: a trade, decided by whoever sets it). None =
    unset (the plan books ``SWAP_BAR1_SLOTS``; the auto count grows only on measured slack beyond the posts)."""
    raw = str(os.environ.get("FLLIPER_FORMHP_SWAP_P2P_SLOTS", "") or "").strip()
    try:
        v = int(raw) if raw else 0
    except ValueError:
        return None
    return v if v > 0 else None


def swap_direct_on() -> bool:
    """formhp-p2pdirect-1028 ``FLLIPER_FORMHP_SWAP_P2P_DIRECT`` (default on): host <-> 3080 moves straight into the 3080's
    expert slots -- no 'formhp-swap' slot region on the 3080s, no swap UP zone on the 5090."""
    from flliper.srt.layers.moe.formhp_swap_direct import direct_on

    return direct_on()


def swap_peer_post_bytes(num_layers: int = 48) -> int:
    """What the cascade's 3080 side books in the peer dispatch post: the direct path's allocation rounding + self-test tail
    (formhp_swap_direct.direct_peer_post_bytes), else the 'formhp-swap' slot region of the booked slot count."""
    if swap_direct_on():
        from flliper.srt.layers.moe.formhp_swap_direct import direct_peer_post_bytes

        return direct_peer_post_bytes(num_layers, expert_layer_bytes())
    return swap_bar1_peer_bytes(swap_bar1_booked_slots())


def swap_host_zone_bytes() -> int:
    """The swap UP landing zone on the 5090 (formhp-push-1026) -- none on the direct path (the 5090 reads the expert slots)."""
    return 0 if swap_direct_on() else 3 * 64 * 1024 + 2 * SWAP_BAR1_SLOTS * swap_bar1_slot_bytes()  # formhp-expfmt-1030: boot's format


def swap_bar1_booked_slots() -> int:
    """The slot count the plan books per 3080 (and the floor of the auto count)."""
    return swap_bar1_explicit_slots() or SWAP_BAR1_SLOTS


def swap_bar1_auto_slots(free_mib: Optional[float], *, pending_mib: float, keep_mib: float,
                         slot_bytes: Optional[int] = None, floor: Optional[int] = None,
                         cap: int = SWAP_BAR1_AUTO_CAP) -> Tuple[int, str]:
    """formhp-p2pslots-1028 AUTO (``FLLIPER_FORMHP_SWAP_P2P_SLOTS_AUTO``): the slots per 3080 its MEASURED free VRAM pays at
    region-open time, after what is still to come on that card (``pending_mib``: the peer runtime post -- graph capture,
    cold ring, prefill transient; formb169: 1.44 GiB free at the open, 180-202 MiB free (NVML) in steady state) and the keep
    (``keep_mib`` = max(the 1-GB planning line, near-OOM 400 + the user reserve)). A region of N slots takes
    ``2 x N x slot_bytes``; never below ``floor`` (the booked count, paid by the plan), never above ``cap``. Unmeasured
    (None / NaN / <= 0) = the floor. -> (slots, why)."""
    fl = int(swap_bar1_booked_slots() if floor is None else floor)
    sb = int(swap_bar1_slot_bytes() if slot_bytes is None else slot_bytes)
    if free_mib is None or not (float(free_mib) == float(free_mib)) or float(free_mib) <= 0.0 or sb <= 0:
        return fl, "free unmeasured: the booked count"
    spare = float(free_mib) - float(pending_mib) - float(keep_mib)
    n = int(spare * _MIB // (2 * sb)) if spare > 0 else 0
    if n <= fl:
        return fl, (f"free {float(free_mib):.0f} MiB - pending {float(pending_mib):.0f} - keep {float(keep_mib):.0f} pays "
                    f"{max(0, n)} slots <= the booked {fl}")
    n = min(int(cap), n)
    return n, (f"free {float(free_mib):.0f} MiB - pending {float(pending_mib):.0f} - keep {float(keep_mib):.0f} pays {n} "
               f"slots (cap {int(cap)})")
#: formhp-push-1026 (H1c): the swap UP landing zone on the 5090 ('formhp-swap-up', edges 3080 -> 5090): SWAP_BAR1_SLOTS slots per
#: 3080 -- the 3080s write their outgoing experts into it at the PREPARE, the 5090's COMMIT is a local copy.
SWAP_BAR1_HOST_BYTES = 3 * 64 * 1024 + 2 * SWAP_BAR1_SLOTS * (-(-(64 + EXPERT_LAYER_BYTES + 7 * 64) // 4096) * 4096)


#: The Form B posts as MEASURED on the formb boots of 26.10. (formhp-slots-1026), in MiB unless named. Sources are the
#: boots' own lines in /srv/flliper/docker-acceptance/nf-formb/evidence (host rank 0 = RTX 5090, NVML 32607 MiB; peers =
#: RTX 3080, NVML 20480 MiB):
#:   formb16 = boot_..._16c0becbaa_1026_083457.D.log / formb18 = ..._1026_090416.D.log (image 16c0becba, 134/137/137)
#:   formb12 = boot_..._5dea20603f_1026_065748.D.log (the ONLY formb boot with a real 4096-row prefill chunk)
#: kv_cell_bytes        13056  "KV pool sizing: ... cell_size=13056" (12 full-attention layers x (2 x 2 kv heads x 256
#:                              x fp8 + 64 B QSA indexer)); the pool holds max_total_tokens = 262144 rows ("KV Cache is
#:                              allocated ... #tokens: 262144, K size: 1.50 GB, V size: 1.50 GB" = 3.1875 GiB).
#:                              Only the 12 attention layers carry KV; the 36 GDN layers live in the mamba post.
#: gdn_spec_state_mib   418.8  "KV budget posts: mamba state pool=0.384, speculative intermediate state=0.025" (spec 0.25:
#:                              UNDER-booked by 0.16 GiB; max_mamba_cache_size 7, ssm 0.42 GB fp32 state)
#: dflash2_on_device_mib 1280  "[vram-census] pp0tp0-draft after load: model tensors on device 1.25 GiB" ("Load weight
#:                              end ... DFlash2DraftModel ... mem usage=1.26 GB"); the checkpoint reads 1.123, spec 1.2
#: host_runtime_mib     4669   = everything on the host card that is not experts / dense / heads / drafter / KV / mamba
#:                              and not free, at the worst point of a 4096-row chunk:
#:     formb16 worst state (PDFLIP-VRAM-PEAK card_free_mib=1259, reserved 29688, allocated 28644, 12 prefills <= 245 rows):
#:       32607 - 1259 free - 16960 experts (134 slots, ledger expert_gib=16.562) - 5443 dense+heads (3.537 + 1.778)
#:       - 1341 drafter (1280 + 60.7 window-pool KV) - 3264 KV - 419 mamba                       = 3922 (3.83 GiB)
#:       (driver-reserved 496 + in-process non-torch 1164 + torch non-model allocated ~1154 + allocator cache 1044 + ~64
#:       buffers); it holds the target-verify graph (0.27 GB) and the draft-verify graph (0.06 GB)
#:     + the cache a 4096-row chunk leaves behind, measured on formb12 (eager target, same model / chunk / card):
#:       reserved - allocated 1918 at its worst (card_free 455 MiB after 4096 + 3926 + 295 rows), minus its load
#:       leftover 626 (FORMHP-LOAD-LEDGER cached_free_gib=0.611) = 1292; formb16's own growth on small chunks
#:       1044 - 499 (cached_free_gib=0.487) = 545 is already in the 3922                         = +747
#:     section 2.3's 4.00 [guess] was 0.56 GiB short: at a 4096-row chunk the 134-slot plan ends at ~0.45 GiB free on
#:     the 5090 (formb12 did: 455 MiB, 55 MiB above the near-OOM line), not at the 1.00 corridor.
#: peer_idle_non_expert_mib 1319 = what a peer holds besides its experts, formb16/18 (FORMHP-LOAD-LEDGER rank 1/2:
#:                              total_gib=19.585 free_gib=1.779 reserved_gib=17.465 expert_gib=16.933):
#:       driver-reserved 425 ("425 MiB driver-reserved", launcher card inventory) + in-process non-torch
#:       20055 - 17884 - 1822 = 349 + torch reserved non-expert 17884 - 17339 = 545 (exchange region 80.02, other 0.06
#:       GiB, cached_free 0.288); nvidia-smi at runtime 18594/20480 used agrees (1886 MiB free). No peer instrument
#:       exists during a 4096-row chunk, so the peer's prefill transient is COMPUTED (``peer_prefill_transient_mib``).
#:   spec 1.75 runtime + 0.20 dispatch = 1.95 GiB against a measured 1.29 + 0.15 computed: 0.51 GiB / 4 slots per peer.
FORMB_MEASURED_POSTS: Mapping[str, float] = {
    "kv_cell_bytes": 13056,
    "gdn_spec_state_mib": 418.8,
    "dflash2_on_device_mib": 1280.0,
    "host_runtime_mib": 3922.0 + 747.0,
    "peer_idle_non_expert_mib": 425.0 + 349.0 + 545.0,
}


def peer_prefill_transient_mib(sub_chunk_rows: int = 2048, top_k: int = 10, hidden: int = 2560,
                               moe_intermediate: int = 640, num_experts: int = 512, gated: bool = True,
                               act_epilogue: bool = False) -> float:
    """MiB a peer allocates for ONE prefill sub-chunk of the exchange (``exchange_geometry`` prefill_sub_chunk_rows),
    computed from ``fused_marlin_moe``'s own buffers (the "filtered" call keeps every lane): intermediate_cache13
    (rows x top_k x max(gemm1_n, H) BF16; rows x top_k x H with the epilogue activation) + intermediate_cache2 (rows x top_k x I
    BF16) + the wave input (BF16) and output (fp32) + moe_align's sorted ids / expert ids (int32). 2048 x 10 at H 2560 / I 640
    (gated): 100 + 25 + 30 + 0.4 = 155 MiB. nemochonk-1222: the caches are the call's own sizing (formhp_peer_scratch.cache_numels ->
    marlin_call_rules.marlin_cache_numels); ``gated`` / ``act_epilogue`` = formhp_peer_scratch.planned_marlin_call -- Mistral Large 5
    (H 768, I 4096, non-gated, epilogue) 489.4 -> 199.4 MiB a peer.
    COMPUTED, not measured: no peer instrument runs during a 4096-row chunk (named in the plan's source)."""
    from flliper.srt.layers.moe.formhp_peer_scratch import cache_numels

    lanes = int(sub_chunk_rows) * int(top_k)
    n13, n2 = cache_numels(int(sub_chunk_rows), int(top_k), int(hidden), int(moe_intermediate), gated, act_epilogue)
    cache13 = n13 * 2
    cache2 = n2 * 2
    io = int(sub_chunk_rows) * int(hidden) * (2 + 4)
    align = (lanes + int(num_experts) * 64) * 4 * 2
    return (cache13 + cache2 + io + align) / _MIB


def vision_encode_transient_mib(max_pixels: int = 16_777_216, patch: int = 16, temporal_patch: int = 2,
                                channels: int = 3, hidden: int = 1152, intermediate: int = 4304,
                                heads: int = 16) -> float:
    """MiB the vision tower's encode of ONE largest image allocates on its card (formhp-slots-1026), COMPUTED from the
    tower config (Qwen3.8-Flash-Next ``vision_config``: depth 27, hidden 1152, intermediate 4304, 16 heads, patch 16,
    temporal 2) and the processor's ``size.longest_edge`` (16 777 216 px = 65 536 patches): the pixel tensor on the
    card (fp32 as sent + the bf16 cast), the block's input and residual (bf16), fc1 and its activation (bf16 -- the
    peak of a block) and the rotary cos/sin (fp32); the attention is varlen (cu_seqlens), no N^2 term. At the
    processor's maximum: 576 + 288 + 1076 + 36 = 1976 MiB. A capped ``max_pixels`` shrinks it linearly. Not measured:
    no formb boot has encoded an image (they all ran ``--pdflip-vision off``)."""
    patches = int(max_pixels) // (int(patch) * int(patch))
    patch_dim = int(channels) * int(temporal_patch) * int(patch) * int(patch)
    pixels = patches * patch_dim * (4 + 2)
    blocks = 2 * patches * int(hidden) * 2 + 2 * patches * int(intermediate) * 2
    rotary = 2 * patches * (int(hidden) // int(heads)) * 4
    return (pixels + blocks + rotary) / _MIB


def hc_mix_transient_mib(rows: int, budget_mib: Optional[int] = None, hc: int = 4, hidden: int = 2560, lowrank: int = 320,
                         act_bytes: int = 2) -> float:
    """MiB the hyper-connection mix of a ``rows``-row prefill chunk peaks at on the host card (formhp-dense-1026, formb22 OOM): COMPUTED from the
    model's mix geometry (hc 4 x hidden 2560, hc_lowrank 320, bf16) and the row-block budget the mix actually runs under
    (``FLLIPER_FORMHP_HC_MIX_BLOCK_MIB``, ``layers/hc_mix_transient.py``): 21444 B per row x the largest block (1490 rows at a 16384-row chunk and the
    32 MiB budget) = 30.4 MiB; with blocking off (0) the whole chunk is one block (survey: ``legacy_transient_mib`` = 1050 MiB at 16384 rows for the
    chain that died). Not measured: formb23 is the first boot that runs the blocked mix."""
    from flliper.srt.layers import hc_mix_transient as tr

    if budget_mib is None:
        from flliper.srt.environ import envs

        budget_mib = int(envs.FLLIPER_FORMHP_HC_MIX_BLOCK_MIB.get())
    return tr.transient_mib(int(rows), int(budget_mib), hc, hidden, lowrank, act_bytes)


def ple_short_conv_transient_mib(rows: int, hc: int = 4, hidden: int = 2560, act_bytes: int = 2) -> float:
    """MiB the PLE short conv of a ``rows``-row prefill chunk peaks at on the host card (formhp-dense-1026, formb25 OOM): COMPUTED from the stream width
    (hc 4 x hidden 2560, bf16): three ``[rows, 10240]`` copies (the input x the caller holds + conv in/out, formhp-hcpeak-1028) + 32 B of
    index = 61472 B per row (961 MiB at 16384 rows; the chain before the fix held five beside x = 1600 MiB).
    See ``layers/hc_mix_transient.py``. Not measured: formb26 is the first boot to run the fixed extend path.
    formhp-plepeak-1028: with FLLIPER_FORMHP_PLE_LOWPEAK this is the whole PLE layer's peak (CPU harness: 3.00-3.02 copies measured,
    test_ple_layer_lowpeak_1028.py; the layer before held 9.5 = 190 KiB per row)."""
    from flliper.srt.layers import hc_mix_transient as tr

    return tr.ple_short_conv_transient_mib(int(rows), hc, hidden, act_bytes)


def ple_short_conv_transient_mib_for(rows: int, geo: Any) -> float:
    """``ple_short_conv_transient_mib`` at the checkpoint's own stream width (hc x hidden, act bytes; formhp-planer-rig-1026). A
    model without a hyper-connection mix carries ONE stream (hc 1). The seed geometry is the 4 x 2560 bf16 of the docstring above."""
    return ple_short_conv_transient_mib(int(rows), hc=max(1, int(getattr(geo, "hc_count", 0) or 0)), hidden=int(geo.hidden),
                                        act_bytes=int(geo.act_bytes))


#: formhp-planer-rig-1026: the NVML totals of the cards the rig-measured posts were taken on (formb boots 26.10.: RTX 5090
#: host, RTX 3080 peers). A post measured there is "measured" for a card of the same total and a named seed on any other.
MEASURED_HOST_CARD_MIB = 32607
MEASURED_PEER_CARD_MIB = 20480


def rig_kind(total_mib: Optional[int], measured_on_mib: int) -> str:
    """'measured' when the plan's card is the card the number was measured on, else 'seed' (unknown card = seed)."""
    return "measured" if total_mib is not None and int(total_mib) == int(measured_on_mib) else "seed"


def rig_note(total_mib: Optional[int], measured_on_mib: int) -> str:
    if rig_kind(total_mib, measured_on_mib) == "measured":
        return ""
    return (f" -- measured on a {int(measured_on_mib)}-MiB card, a named SEED for "
            + (f"this {int(total_mib)}-MiB card" if total_mib is not None else "an unknown card")
            + " until its own boot measures it")


def hc_mix_transient_mib_for(rows: int, geo: Any) -> float:
    """``hc_mix_transient_mib`` at the checkpoint's own mix geometry; 0 for a model without a hyper-connection mix."""
    if not int(getattr(geo, "hc_count", 0) or 0):
        return 0.0
    return hc_mix_transient_mib(int(rows), hc=int(geo.hc_count), hidden=int(geo.hidden), lowrank=int(geo.hc_lowrank),
                                act_bytes=int(geo.act_bytes))


def peer_prefill_transient_mib_for(geo: Any, sub_chunk_rows: int = 2048) -> float:
    """``peer_prefill_transient_mib`` at the checkpoint's own MoE geometry."""
    if not int(getattr(geo, "num_experts", 0) or 0):
        return 0.0
    # nemochonk-1222: the boot's kind and format decide the caches (no seat in hand: a non-MXFP4 format is priced without the epilogue)
    from flliper.srt.layers.moe.formhp_peer_scratch import planned_marlin_call

    gated, act = planned_marlin_call(None, device=None)
    return peer_prefill_transient_mib(sub_chunk_rows, top_k=int(geo.top_k), hidden=int(geo.hidden),
                                      moe_intermediate=int(geo.moe_intermediate), num_experts=int(geo.num_experts),
                                      gated=gated, act_epilogue=act)


#: formhp-peerpost-1028: the peer runtime post was the formb16/18 idle measurement of 26.10. (1319 MiB non-expert) -- before the
#: peer CUDA graphs (FORMHP-PEERGRAPH graphs=13), the BAR1 swap region, the HC read kernels. Measured against the plan:
#: formb170g (6f9e1d294, boot_..._1028_224300) NVML, three identical samples, idle: 3080s used 19400 / 19362 MiB,
#: free 656 / 694 MiB, reserved 424; plan "budget 20.00 GiB = fixed 2.77 + expert space 17.23 -> 139 slots" leaves
#: 20480 - 2.77 GiB - 139 x 48 x expert-layer ~= 1067 MiB free (the 1-GB corridor + rounding) -> 1067 - 656 = 411 MiB the plan
#: does not book (the worse 3080). Under load formb169 showed 180 / 202 MiB free (a transient: the line is soft there, the
#: near-OOM 400 is hard -- with the gap booked it sits ~590 MiB above it). Added to the post: the corridor is the idle plan
#: again, the 3080s buy ~4 expert slots per layer less.
PEER_RUNTIME_GAP_1028_MIB = 411.0


#: formhp-ladder3080b-1110 (B1, review ladder3080 1110): the 3080 peers capture the ONE decode ladder (1..64 at 8 seats, 67 / 71 rungs at 16 / 32 seats) -- a round graph + an arm
#: graph per rung. Their cost is its OWN ledger entry (``runtime: peer decode graph ladder``, phase capture): rungs x this seed, never a share of the collective 'idle plan gap'.
#: 4 MiB = the upper bound of the 3080 ledger lines (``outside-torch since pools +250`` at 13 graphs vs ``+258`` at 15: <= 4 MiB per rung incl. its arm graph); the V100's
#: ``V100-GRAPH-POOL 64 buckets cost 70.0 MiB`` (~1.1 MiB per graph) is the lower bound.
#: Seed, nach Boot durch FORMHP-PEERGRAPH-POOL-Messwert ersetzen (the line prints the measured MiB per rung incl. its arm graph next to this seed).
PEER_LADDER_GRAPH_SEED_MIB = 4.0
#: The graphs the 411-MiB gap already carries: the gap was MEASURED at 13 graphs (formb170g), so it already holds those graphs' execs AND the one flat torch pool they share (about 100 MiB,
#: not per rung); the 3080s ran 13..15 since (7xb4 13, 7xc3 15) -- the larger of the two, so the ladder post never counts them twice.
PEER_GAP_GRAPHS_INCLUDED = 15
#: What the gap carries ON TOP of those graphs and the ladder can take over: the measured selftest deviation of the phase capture (7xb4 ``booked=19416 used=19177 delta=-240``,
#: 7xc3 ``used=19197 delta=-220``) -- the gap was booked 220-240 MiB higher than the card used. That is slack of the WHOLE card's booking (not a measured part of the graphs), which is
#: why it may be released for the extra rungs; the flat pool is NOT part of it and stays in the gap. At most this is released from the gap for the extra rungs.
PEER_GAP_LADDER_SLACK_MIB = 220.0


def peer_ladder_graph_mib(rungs: int = 0) -> float:
    """The ledger entry ``runtime: peer decode graph ladder`` (phase capture): ``rungs`` x :data:`PEER_LADDER_GRAPH_SEED_MIB`; 0 without a ladder (peer graph off / no launch known)."""
    return max(0, int(rungs or 0)) * PEER_LADDER_GRAPH_SEED_MIB


#: What the zero-copy steps add to a rung's graph on a 3080 (split, three kernels, add -- in every one of 48 layers). 64 round graphs of the Qwen with the steps against 64 without them, the one-start
#: window kernel at the same rows: up to 22 rows 380 MiB (94602ccf9b) against 238 (39cf3cfaa7), up to 45 rows 330 (88a556a333) against 182 (58fcc702f5), at every row 274 against 120. So the steps take
#: 142 to 154 MiB, 2.2 to 2.4 a rung. 0.7 stood here: 296 MiB less the 256 the ladder's own item books, not less the 238 it takes -- 79 MiB a card that no post named. The ladder's item has 18 MiB
#: to spare at 22 rows, so 2.0 covers the two together; what a start takes beyond that, the card books when it has measured it (formhp_peer_graph.book_ladder_rest)
PEER_LADDER_ZC_MIB = 2.0
PEER_LADDER_ZC_ITEM = "runtime: peer decode graph zero-copy steps"
#: v100-1226 (FORMHP-PLAIN-ROUND, formhp_peer_graph.peer_plain_rows): so many whole decode windows (the rows of 1, 2, ... answers) are recorded once more without those steps. Only a card that has the steps
#: records them, so they are booked with them, each at a rung's price (which holds an arm graph, too; the second body needs none of its own)
PEER_PLAIN_ROUNDS = 8


def peer_ladder_zc_mib(rungs: int = 0) -> float:
    """``rungs`` x :data:`PEER_LADDER_ZC_MIB` while a boot can record them: the zero-copy path on (host and 3080s) and the reserve pinned at boot (a CPU tier that is empty has no other row
    for them). A card whose self-test fails records without them (``formhp_zc.PeerZc.test_before_capture``): then this is what it has free."""
    on = lambda k: str(os.environ.get(k, "1") or "1").strip().lower() not in ("0", "false", "off", "no")  # noqa: E731
    n = max(0, int(rungs or 0))
    if not all(map(on, ("FLLIPER_FORMHP_ZC", "FLLIPER_FORMHP_ZC_PEERS", "FLLIPER_FORMHP_RESERVE_PIN"))):
        return 0.0
    return n * PEER_LADDER_ZC_MIB + (min(n, PEER_PLAIN_ROUNDS) * PEER_LADDER_GRAPH_SEED_MIB if on("FLLIPER_FORMHP_PEER_PLAIN_ROUND") else 0.0)


def peer_gap_release_mib(rungs: int, base_gap_mib: float) -> float:
    """How much of the collective gap the ladder entry takes over: the graphs the gap already carried (:data:`PEER_GAP_GRAPHS_INCLUDED` x seed, no double booking) plus at most
    :data:`PEER_GAP_LADDER_SLACK_MIB` of its measured slack for the extra rungs, never more than the ladder entry itself nor the gap. The booking total of 6 / 8 seats (48 / 64 rungs)
    stays as it was; above 70 rungs (32 seats: 71) the ladder exceeds what the gap can give and the total grows by the rest (+4 MiB at 71)."""
    cap = PEER_GAP_GRAPHS_INCLUDED * PEER_LADDER_GRAPH_SEED_MIB + PEER_GAP_LADDER_SLACK_MIB
    return max(0.0, min(float(base_gap_mib), peer_ladder_graph_mib(rungs), cap))


def peer_runtime_gap_mib(rungs: int = 0) -> float:
    """``FLLIPER_FORMHP_PEER_POST_GAP`` (default on): the measured planned-vs-NVML gap of the peer runtime post
    (PEER_RUNTIME_GAP_1028_MIB) less what the decode graph ladder entry takes over (:func:`peer_gap_release_mib`, ``rungs`` = the boot's ladder). ``=0`` turns off ONLY this measured gap:
    the ladder entry (``runtime: peer decode graph ladder``, rungs x seed) and the prefill pieces seed stay booked -- their need is real, so with the gap off the post is the formb16/18
    post PLUS those items, not the formb16/18 post alone."""
    raw = str(os.environ.get("FLLIPER_FORMHP_PEER_POST_GAP", "1") or "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return 0.0
    return PEER_RUNTIME_GAP_1028_MIB - peer_gap_release_mib(rungs, PEER_RUNTIME_GAP_1028_MIB)


#: formhp-v100set-1110 (review of pf3080 B4): the 3080 peers' PREFILL GRAPH PIECES (formhp_peer_pfgraph: ~240 graphs of 5 buckets x 48 layers at ~10 nodes each = about 6 decode
#: graphs of exec memory, + the pool temporaries of the 2048-row bucket 10-20 MiB, + ~11 MiB static buffers) are a PLAN item BEFORE the boot, not only a measurement after it: a SEED,
#: named as one, in the peer runtime post and in the card ledger under the very item the capture books its measurement into (formhp_peer_pfgraph.LEDGER_ITEM = this name: the book()
#: of the capture REPLACES the seed, no second mechanism, no double booking). The V100 measured 170 MiB for its (different) pieces; the 3080 estimate is 30-60 MiB, the seed its
#: upper end. After the first boot with the pieces the measured value stands in for it (``FORMHP-PEER-PFGRAPH ... booked N MiB``).
#: qwen-1226: not a figure any more but counted from what will be recorded (:func:`peer_pf_pieces_seed_mib`), because the measurement comes behind the plan: the experts have the difference by then. The fixed 60 MiB stood
#: against 58, 68, 76 and 86 MiB in four starts, on e1d660cac9 both 3080s were 26 MiB over their line at every wide pass. The parts: the static buffers (their sizes are the pieces' own), the pool the widest piece takes
#: (``formhp_peer_pfgraph.pool_estimate_mib``) and what the driver keeps for a recorded graph: 74 MiB of growth less 40 of pool over 240 pieces.
PEER_PF_PIECE_EXEC_MIB = 0.15

#: formhp-einecode LA12l (boot LA12B5i2, rank 3 CUDA OOM at the PEERGRAPH capture):
#: the V100 WORLD MEMBERS capture the SAME decode ladder as the 3080s but their graphs cost 3.8x the 3080 seed -- MEASURED (FORMHP-PEERGRAPH-POOL, D-log LA12B5h ..._858b519797 Z.8262 / 8272:
#: "64 round graphs cost 976.0 MiB of the card = 15.25 MiB per rung incl. its arm graph against the booked seed 4 MiB per rung", rank 3 AND rank 4; LA12B5i2 Z.8178 rank 4: 956 MiB = 14.94 per rung) --
#: and their prefill graph pieces 236 MiB pool + 12 MiB static = 248 MiB (Z.8259/8261, ``booked_mib=248``) against the 60 MiB seed. Those allocations were NOT in the V100's plan (the member's own estimate
#: said "graph pools 250 MiB (decode 80 + prefill 170, estimates)", the old V100 peer's numbers): the plan gave the card ~970 MiB of experts it then needed for its graphs. Booked now: PER RUNG 16 MiB
#: (measured 15.25 rounded up) and 250 MiB for the pieces; the member's own plan (formhp_v100_experts.vram_plan, ``peer_graph_rungs``) uses the same two constants.
V100_RANK_GRAPH_MIB_PER_RUNG = 16.0
#: qwen-v100-1223: what a rung costs hangs on the kernel starts a layer has in its round graph, and that changed after the 16 was measured. The 15.25 come from 14.11., when rungs above 16 rows ran
#: the prefill pass inside the graph. Since 6cd16e0c04 (18.11.) every rung takes the decode kernels: ONE start a stage over all the card's experts (formhp_v100_launch mode "all"). FORMHP-PEERGRAPH-POOL
#: of BOTH V100s in EVERY Qwen boot since, 18.11. to 23.12.: "64 round graphs cost 338.0 MiB of the card = 5.28 MiB per rung incl. its arm graph" (EXL3 experts: 388 = 6.06). The 16 went on standing
#: in the plan: ~690 MiB a card nobody used. 6.25 covers the largest of these figures. It holds only while the one-start library lies there finished (chunk16, its fall-back, has 34 starts a layer
#: at 64 rows instead of 4) and for the NVFP4 fast form it was measured on; any other card keeps the 16.
V100_RANK_GRAPH_MIB_PER_RUNG_ONE_START = 6.25
V100_RUNG_ENV = "FLLIPER_FORMHP_V100_RUNG_MIB"   # a number = that price for every V100 member (16 = the booking of before)
V100_RANK_PF_PIECES_MIB = 250.0
V100_RANK_DECODE_ITEM = "V100 member: decode graph ladder beyond the peer seed"
V100_RANK_PIECES_ITEM = "V100 member: prefill graph pieces beyond the peer seed"


#: qwen-v100-1223: the card NAMES of this boot whose decode graphs have one start a stage -- told by the V100 ranks themselves in the plan's gather (``BootInputs.v100_one_start``), set by the boot plan
#: before the ledger books the cards; empty = nobody said so: the booking of before.
_BOOT_V100_ONE_START: Dict[str, frozenset] = {"names": frozenset()}


def set_boot_v100_one_start(names: Any) -> None:
    _BOOT_V100_ONE_START["names"] = frozenset(str(n) for n in (names or ()) if n)


def v100_rank_graph_mib_per_rung(name: Optional[str] = None) -> float:
    """The MiB one decode rung (its round graph + its arm graph) of the V100 member ``name`` is booked at -- the ONE figure of the main plan and of the member's own (formhp_construct)."""
    raw = str(os.environ.get(V100_RUNG_ENV, "") or "").strip()
    if raw:
        try:
            return max(PEER_LADDER_GRAPH_SEED_MIB, float(raw))
        except ValueError:
            logger.warning("%s=%r is no number: not used", V100_RUNG_ENV, raw)
    return V100_RANK_GRAPH_MIB_PER_RUNG_ONE_START if name and str(name) in _BOOT_V100_ONE_START["names"] else V100_RANK_GRAPH_MIB_PER_RUNG


def v100_rank_graph_extra_mib(rungs: int, name: Optional[str] = None) -> Dict[str, float]:
    """The V100 world member's named plan posts ON TOP of the peer runtime post (which books the 3080 seeds: ``rungs`` x PEER_LADDER_GRAPH_SEED_MIB and :func:`peer_pf_pieces_seed_mib`): the decode ladder's
    measured per-rung cost less the seed, and the prefill pieces' measured MiB less theirs (0 with ``FLLIPER_FORMHP_PEER_PFGRAPH=0``: nothing built then). Whole MiB, rounded up."""
    out: Dict[str, float] = {}
    r = max(0, int(rungs or 0))
    if r:
        out[V100_RANK_DECODE_ITEM] = float(math.ceil(r * max(0.0, v100_rank_graph_mib_per_rung(name) - PEER_LADDER_GRAPH_SEED_MIB)))
    from flliper.srt import formhp_model_geometry as _fmg

    seed = peer_pf_pieces_seed_mib(_fmg.boot_geometry())
    if seed > 0.0:
        out[V100_RANK_PIECES_ITEM] = float(math.ceil(max(0.0, V100_RANK_PF_PIECES_MIB - seed)))
    return out


#: LA12B5i4/i5 (review A5): the V100 members' PF2b STAGE is a booked post of the V100 expert plan (plan = card - resident - stage - pools - floor), bound to the card NAME
#: (v100a = the x16 card, v100b = the x4 card), never to the rank number (a re-ordered card list must keep each card's figure). The seed is the MAXIMUM of the measured variants of the boot-capture
#: check (planned stage + boot graph pool 160 + pinned windows 83; the layer split changes between boots): v100a 1083 / 1102 -> 1326 / 1345 measured, seed 1381 (XC4B5 'stage_mib=1381');
#: v100b 763 / 769 -> 1006 / 1012 measured (boots f9997aa5f6 / 40bc0d7071), seed 1024. The check's own line names a larger split ('BOOT-CAPTURE-VRAM ... REFUSED', the rank lives).
V100_STAGE_ITEM = "V100 member: PF2b stage (planned + graph pool + pinned windows)"
V100_STAGE_SEED_MIB_BY_NAME = {"v100a": 1381, "v100b": 1024}
V100_STAGE_ENV = "FLLIPER_FORMHP_V100_STAGE_MIB"   # "v100a:1500,v100b:1100" overrides the seeds per card NAME


#: nemochonk-1220 (v100): does the BOOT's model have a PF2b stage path at all (``formhp_pf2b_gate.model_has_stage_path``: the class of the
#: checkpoint's architecture is one the stage path was built for)? None = not asked / unknown -- the stage post is booked as before; False = no stage can run on
#: the card, nothing is booked for it (PF2b is a speed path, 1 Mio. does not need it). Set by the boot plan before the VRAM ledger books the cards.
_BOOT_PF2B_STAGE_PATH: Dict[str, Optional[bool]] = {"has": None}


def set_boot_pf2b_stage_path(has: Optional[bool]) -> None:
    _BOOT_PF2B_STAGE_PATH["has"] = None if has is None else bool(has)


def boot_pf2b_stage_path() -> Optional[bool]:
    return _BOOT_PF2B_STAGE_PATH["has"]


def v100_stage_mib(name: Optional[str]) -> int:
    """The stage MiB the plan books for the V100 member card ``name`` (0 with the stage service off, FLLIPER_FORMHP_PF2B_STAGESVC=0, an unnamed card or a card without a measured seed -- then the
    card books none and the boot-capture check names the gap). ``FLLIPER_FORMHP_V100_STAGE_MIB`` (``name:mib,name:mib``) replaces the seed. nemochonk-1220: 0 when the boot's model
    has no PF2b stage path (:func:`boot_pf2b_stage_path` False) -- no stage can run on the card."""
    if str(os.environ.get("FLLIPER_FORMHP_PF2B_STAGESVC", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return 0
    if not name:
        return 0
    if boot_pf2b_stage_path() is False:
        return 0
    table = dict(V100_STAGE_SEED_MIB_BY_NAME)
    raw = str(os.environ.get(V100_STAGE_ENV, "") or "").strip()
    if raw:
        for part in raw.split(","):
            k, _, v = part.partition(":")
            try:
                table[k.strip()] = int(float(v))
            except ValueError:
                continue
    return max(0, int(table.get(str(name), 0))) + v100_fixed_layers_mib(name)


#: formhp-pf2b-v100fixed-1125 (193): a V100 stage card of the layer-bound form holds the experts of its stage layers WHOLE beside its arena
#: (formhp_pf2b_v100fixed): 512 records of 2 764 880 B = 1350.04 MiB a layer (device: Z1C92 "layer 36 stands WHOLE ... 1.32 GiB").
#: They are part of the card's STAGE post -- the V100 expert plan gives the arena that much less, nothing is booked a second time (Z1C92: a
#: hold of its own on top of the post was refused, "asks 2700 MiB over the card's available 2129 MiB", while the bytes stood inside the post).
V100_FIXED_LAYER_MIB = 1351


def v100_fixed_layers(name: Optional[str]) -> int:
    """Stage layers the cut (``FLLIPER_FORMHP_PF2B_FIXED_CUT``, ``card:l0-l1``) gives the V100 ``name`` in the layer-bound form with the fixed
    stage layers on (``FLLIPER_FORMHP_PF2B_V100_FIXED``, ``FLLIPER_FORMHP_PF2B_LB_POOL``); 0 otherwise or with an unreadable cut (the boot spec
    names that)."""
    if not name:
        return 0
    try:
        from flliper.srt import formhp_pf2b_bootspec as _BS
        from flliper.srt import formhp_pf2b_lbpool as _LBP
        from flliper.srt import formhp_pf2b_v100fixed as _VF

        if not (_LBP.on() and _VF.on()):
            return 0
        rng = _BS.keep_cut().get(str(name).lower())      # (248) the layers that stand for good: FIXED_KEEP where set, else the whole cut (as before)
        return max(0, int(rng[1]) - int(rng[0])) if rng else 0
    except Exception:  # noqa: BLE001 -- a cut that does not parse is the boot spec's named refusal, not the plan's
        return 0


def v100_fixed_layers_mib(name: Optional[str]) -> int:
    return int(v100_fixed_layers(name)) * V100_FIXED_LAYER_MIB


#: one decode expert home on a V100 (the 1Cat record of an expert, formhp-pf2b-v100fixed-1125: 2 764 880 B)
V100_EXPERT_HOME_MIB = 2764880.0 / float(1 << 20)


def v100_fixed_boot_warning(name: Optional[str]) -> Optional[str]:
    """formhp-v100fixedwarn-1129: the price of the fixed stage layers, said at the boot. None without fixed layers on the card.

    METAL: every boot of 26.-29.11. with ``FLLIPER_FORMHP_PF2B_FIXED_CUT=v100b:28-29,v100a:37-40`` (the five-card measuring chains) books
    v100a ``stage_mib=5703`` instead of 1650 and v100b 2651 instead of 1300; v100b has 175-195 free expert homes instead of 2240; the 5090's
    lend victims (``FORMHP-KVELASTIC grow ... demoted=``) that find no V100 home go to the CPU tier and ``FORMHP-TIER-HITS`` reads cpu = 1.6-9.7 %
    of the decode lookups (26 boots) against 0.09 % of the one boot without the cut (3a54af09ed, 28.11.). Nothing said so at the boot;
    the stage post was one number among many. The line names the layers, their MiB and the decode homes they cost for the WHOLE boot
    (the V100 belongs to the stage only DURING a PF2b request). An instrument: the plan is unchanged."""
    n = int(v100_fixed_layers(name))
    if n <= 0:
        return None
    mib = n * V100_FIXED_LAYER_MIB
    homes = int(mib / V100_EXPERT_HOME_MIB)
    return (f"FORMHP-V100-BOOK WARNING card={name}: the PF2b stage holds {n} layer(s) WHOLE on this card from the BOOT on "
            f"(FLLIPER_FORMHP_PF2B_FIXED_CUT) = {mib} MiB of its stage post = about {homes} decode expert homes this card does not have for the "
            f"whole boot -- the 5090's lend victims that find no V100 home go to the CPU tier in DECODE (read FORMHP-TIER-HITS cpu=; boots with "
            f"this cut: 1.6-9.7 % of the decode lookups on the CPU, without it 0.09 %). No boot for service with this cut; the V100 belongs to "
            f"the stage only during a PF2b request")


#: formhp-z2r5-1116 (Z2R-5): the V100 LAND BLOCK (``formhp_arena_1cat.OneCatArenaIO._land_run_block``) holds G mailbox rows on the card (allocated once at the
#: boot) and, while it converts a block, ~13 MiB of torch temporaries an expert of the block (the allocator events of a CPU run: test_formhp_v100_land_block_1116). BOOKED as a named post of every V100 member, G x
#: (2.75 + 13.0) MiB, 0 with ``FLLIPER_FORMHP_V100_LAND_BLOCK=0``. The constants and the formula are the arena module's (``land_block_book_mib``) and the member's own bill's (``formhp_v100_experts.land_block_bytes``): a
#: test pins the three equal (the V100 peer lib runs standalone and cannot import this module).
V100_LAND_BLOCK_ITEM = "V100 member: LAND block buffer + batch temporaries"
V100_LAND_BLOCK_ROW_MIB = 2.75
V100_LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT = 13.0
V100_LAND_BLOCK_DEFAULT_N = 2
V100_LAND_BLOCK_MAX_N = 8


def v100_land_block_mib() -> float:
    """MiB a V100 member books for the LAND block (0 = the switch is off)."""
    if str(os.environ.get("FLLIPER_FORMHP_V100_LAND_BLOCK", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return 0.0
    try:
        g = int(os.environ.get("FLLIPER_FORMHP_V100_LAND_BLOCK_N", str(V100_LAND_BLOCK_DEFAULT_N)))
    except ValueError:
        g = V100_LAND_BLOCK_DEFAULT_N
    g = max(1, min(V100_LAND_BLOCK_MAX_N, g))
    return float(g) * (V100_LAND_BLOCK_ROW_MIB + V100_LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT)


#: v100-direkt-qwen-1228: the landing area of a V100 (layers/moe/formhp_card_station), one allocation of the boot
V100_STATION_ITEM = "V100 member: landing area for the other cards' experts"


def v100_station_mib() -> int:
    """MiB a V100 member books for its landing area (0 = none in this boot)."""
    try:
        from flliper.srt.layers.moe import formhp_card_station as _st

        return int(_st.post_mib())
    except Exception as exc:  # noqa: BLE001 -- named; the area is allocated all the same
        logger.warning("FORMHP-PLAN the V100s' landing area not booked (%s: %s)", type(exc).__name__, exc)
        return 0


#: a V100 whose arena is open to the 5090 (layers/moe/formhp_card_direct): what the driver keeps for its place in BAR1
V100_ARENA_ITEM = "V100 member: the driver's tables of its arena in BAR1"


def v100_member_posts_mib(name: Optional[str], rungs: int, total_mib: int = 0) -> Dict[str, float]:
    """All named posts of the V100 member card ``name`` (``total_mib`` of memory) beyond the peer runtime post: decode ladder, prefill pieces, stage, LAND block, landing area, its arena in BAR1."""
    out = dict(v100_rank_graph_extra_mib(rungs, name))
    st = v100_stage_mib(name)
    if st:
        out[V100_STAGE_ITEM] = float(st)
    lb = v100_land_block_mib()
    if lb > 0.0:
        out[V100_LAND_BLOCK_ITEM] = float(math.ceil(lb))
    from flliper.srt.formhp_vram_ledger import exl3_card_posts_mib

    out.update({k: float(v) for k, v in exl3_card_posts_mib(True).items()})
    m = peer_side_measured_mib("v100")
    if m is not None:
        from flliper.srt.formhp_partner_lend import stage_post_mib

        out = {PEER_SIDE_MEASURED_ITEM: float(m), **{k: float(v) for k, v in stage_post_mib(True).items()}}
    from flliper.srt.formhp_vram_ledger import gguf_card_posts_mib

    out.update({k: float(v) for k, v in gguf_card_posts_mib("v100").items()})      # (measured or not: with other experts)
    own, _share = member_window_bytes()
    if own:                                                  # (measured or not: no V100 had this memory when they were)
        out[V100_WINDOW_ITEM] = float(math.ceil(own / _MIB))
    area = v100_station_mib()
    if area:                                                 # (nor this one)
        out[V100_STATION_ITEM] = float(area)
    from flliper.srt.layers.moe import formhp_card_direct as _cd

    pinned = _cd.tables_mib([total_mib])
    if pinned:                                               # (nor was its arena open to anybody)
        out[V100_ARENA_ITEM] = float(pinned)
    from flliper.srt.formhp_vram_ledger import ram_tables_post_mib

    out.update({k: float(v) for k, v in ram_tables_post_mib().items()})            # (nor had it registered any RAM of the experts)
    return out


#: nemochonk-422b-1225 (no VRAM is held for something that never comes): a partner card's posts BEYOND its runtime post as one MEASURED figure, per kind of card, instead of the sum of the
#: single estimates -- they do not peak together. ``FLLIPER_FORMHP_PEER_SIDE_MIB="peer:330,v100:338"`` (peer = a Marlin card). From the ledger's INVENTORY lines: the posts booked so far less what
#: stayed free above near-OOM at the lowest sample. Unset = the estimates. The form that was measured belongs to the start's settings, never to this file.
#: Below 0 (nemochonk-422b-1225, FORMHP-PARTNER-LEND): the RUNTIME posts hold more than the card ever took beside its experts, since the prefill's staging lies in expert rows -- the experts get it.
PEER_SIDE_ENV = "FLLIPER_FORMHP_PEER_SIDE_MIB"
PEER_SIDE_MEASURED_ITEM = "peer posts beyond the runtime post (measured together)"


def peer_side_measured_mib(kind: str) -> Optional[int]:
    for part in str(os.environ.get(PEER_SIDE_ENV, "") or "").split(","):
        k, _, v = part.partition(":")
        if k.strip() == kind:
            try:
                return int(float(v))
            except ValueError:
                return None
    return None


#: nemochonk-1220 (v17): the Marlin partner card's PREFILL RELIEF BLOCK (layers/moe/formhp_pf_relief.PfReliefPeer: ``peer_slots()`` slots x the
#: boot format's expert-layer bytes, allocated by its MarlinLander at the card's FIRST relieved prefill window and kept for the process; the general pool,
#: ``formhp_pf_relief._persistent``). The executor's docstring puts it "inside the card's booked ``runtime: cold ring`` post" -- the Qwen peer post. A model
#: whose plan profile books its OWN measured peer items (Mistral Large 5: formhp_construct.ML5_POOL_PEER_RUNTIME_ITEMS_MIB, "no cold ring on a peer") holds
#: no such post, and the boots those items were measured on never relieved a window (the relief died at its first window before v15, without v13 no record
#: was wanted). Device 20.12. (B''') 03cdc8f5e1, TP1: "free_mib=747 ... allocated_mib=18411" "FORMHP-PFRELIEF PEER card=1 windows=1
#: experts=1 ... slots=96" "free_mib=421 ... allocated_mib=18717" (+306 MiB = 96 x 3.19, kept); every prefill chunk ONE row --
#: "FORMHP-CHUNK-FIT rows=1 ... peer1 binds 1 rows (free 421 + trimmable 65 - HARD line ... = 86 MiB; measured price 307 + 0.0117 MiB/row ...; BELOW ONE
#: PAGE ...)", 4897 of 4899 such lines; bench b's 14k cold request ran at one row per 178 ms.
PEER_RELIEF_ITEM = "peer prefill relief block (formhp_pf_relief.PfReliefPeer, kept from the first relieved window)"


def peer_relief_block_mib(cards: Optional[Sequence[Any]] = None, seat: Optional[int] = None) -> Tuple[float, str]:
    """nemochonk-1220 (v17): (MiB, why) a Marlin PARTNER card books for its prefill relief block beyond its runtime post -- only where that post holds no
    cold ring the block could sit in: a model plan profile with its own peer items (``peer_runtime_items``); the Qwen peer post books the cold ring and the
    block inside it (0 here). And only where the card builds the executor (``formhp_pf_relief.on()`` and ``peers_on()``, the construction's condition) and
    the form has a compact seat to relieve (``cards``: the partner cards, ``formhp_prefill_compact.seat_prefill_rows``; None = not known: booked) -- no
    compact seat, no relieved window, no block. ``seat`` (with ``cards``): only a MARLIN card builds the executor (the construction's peer path; a V100's
    kernel takes no relief share). Size = ``peer_slots()`` x :func:`expert_layer_bytes` (the lander's ONE block of the codec's fields).
    Never raises: an unreadable switch / size books the device's measured 306 MiB, named."""
    if not (_MODEL_PROFILE.get("peer_runtime_items")):
        return 0.0, "the peer runtime post books the cold ring the relief block sits in (no model peer items)"
    try:
        from flliper.srt.layers.moe import formhp_pf_relief as _PR

        if not _PR.on():
            return 0.0, f"{_PR.ENV}=off: no relief, no block"
        if not _PR.peers_on():
            return 0.0, "the partner cards take no relief share: the host card holds the block (its own post 'prefill relief block')"
        if cards is not None:
            from flliper.srt.formhp_topology import KERNEL_MARLIN
            from flliper.srt.layers.moe.formhp_prefill_compact import seat_prefill_rows

            if seat is not None and 0 <= int(seat) < len(cards) and str(getattr(cards[int(seat)], "kernel", KERNEL_MARLIN)) != KERNEL_MARLIN:
                return 0.0, f"seat {int(seat)} is no Marlin card ({getattr(cards[int(seat)], 'kernel', '?')}): it builds no relief executor"
            if not any(seat_prefill_rows(s, c) == "compact" for s, c in enumerate(cards)):
                return 0.0, "no compact seat in this form: the host relieves nothing, no partner allocates the block"
        eb = int(expert_layer_bytes())
        slots = int(_PR.peer_slots())
        mib = float(math.ceil(slots * eb / _MIB))
        return mib, f"{slots} slots x {eb} B (the boot format's expert-layer) = {mib:.0f} MiB, allocated at the card's first relieved window"
    except Exception as exc:  # noqa: BLE001 -- unknown: booked at the device's measured size rather than left out
        return 306.0, f"not priced ({type(exc).__name__}: {exc}): the device's measured 306 MiB (96 slots x 3.19 MiB, (B''') 15:59:21Z TP1)"


def peer_post_books_cold_ring() -> bool:
    """qwen-uebertrag-1223 (q18): the partner cards' runtime post books a cold ring of 192 experts (the Qwen peer post, :func:`peer_cold_ring_mib`), so a relief block of two shares is booked in it;
    a model profile with its own measured peer items books none, its block is a post of its own (:func:`peer_relief_block_mib`) and stays what it was measured as."""
    return not _MODEL_PROFILE.get("peer_runtime_items")


PEER_PF_PIECES_ITEM = "runtime: peer prefill graph pieces (pool + static buffers, measured)"


def peer_pf_pieces_seed_mib(geo: Any = None, *, sub_chunk_rows: int = 2048, max_decode_rows: int = 64) -> float:
    """What a 3080's prefill graph pieces will take, counted before they are recorded (one per layer and bucket of ``formhp_rows.prefill_ladder``), while ``FLLIPER_FORMHP_PEER_PFGRAPH`` is on (default on); 0 with the pieces
    off (nothing is built then). Static buffers of the widest bucket + the pool its piece takes + the driver's bytes per recorded piece (:data:`PEER_PF_PIECE_EXEC_MIB`), whole MiB, rounded up. The capture books what it
    measures under the same name and says so where that is more."""
    raw = str(os.environ.get("FLLIPER_FORMHP_PEER_PFGRAPH", "1") or "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return 0.0
    from flliper.srt import formhp_model_geometry as _fmg
    from flliper.srt import formhp_rows as _rows

    geo = geo if geo is not None else _fmg.SEED
    S, H, k, E = int(sub_chunk_rows), int(geo.hidden), int(geo.top_k), int(geo.num_experts)
    pieces = int(geo.num_layers) * len(_rows.prefill_ladder(int(max_decode_rows), S))
    static = S * H * int(geo.act_bytes) + S * k * PEER_PF_LOOKUP_BYTES + 4 * S + 4 * E
    pool = S * (3 * H * int(geo.act_bytes) + 64 * k) + 8 * _MIB                                                                   # (= formhp_peer_pfgraph.pool_estimate_mib of the widest bucket; a test holds them together)
    return float(math.ceil((static + pool) / _MIB + pieces * PEER_PF_PIECE_EXEC_MIB))


#: the static buffers' bytes per lookup: expert id, weight and zero (4 each) + the classify workspace's tier 1, slot 2, row 4 and its two lists of 4 a tier (formhp_peer_pfgraph.PeerPfPieces; a test counts them)
PEER_PF_LOOKUP_BYTES = 67


def peer_runtime_measured_mib(geo: Any = None, *, ladder_rungs: int = 0) -> float:
    """The peer runtime post: the measured idle non-expert bytes less the exchange region (booked as the dispatch
    post, so it is not counted twice) plus the prefill sub-chunk transient and the cold ring at the checkpoint's own
    geometry (``geo``; the named seed geometry without a checkpoint), the decode graph ladder entry (formhp-ladder3080b-1110: ``ladder_rungs`` x seed) and the plan gap less
    what that entry took over, plus the SEED of the 3080 prefill graph pieces (:func:`peer_pf_pieces_seed_mib`, formhp-v100set-1110 B4)."""
    from flliper.srt import formhp_model_geometry as _fmg

    geo = geo if geo is not None else _fmg.SEED
    return (FORMB_MEASURED_POSTS["peer_idle_non_expert_mib"] - EXCHANGE_REGION_PEER_BYTES / _MIB
            + peer_prefill_transient_mib_for(geo) + peer_cold_ring_mib(geo) + peer_runtime_gap_mib(ladder_rungs)
            + peer_ladder_graph_mib(ladder_rungs) + peer_ladder_zc_mib(ladder_rungs) + peer_pf_pieces_seed_mib(geo))


def peer_cold_ring_mib(geo: Any = None) -> float:
    """formhp-peercold-1026: a peer stages its share of a prefill window's cold experts in ONE wave of
    ``FLLIPER_FORMHP_COLD_STREAM_WAVE`` slots -- the ggml bytes copied over its link and their Marlin conversion side by side
    (wave x 2 x one expert-layer); 0 with ``FLLIPER_FORMHP_PEER_COLD=0``. Booked in the peer runtime post (a VRAM need is
    planned, never an unbooked peak)."""
    from flliper.srt.environ import envs

    if not bool(envs.FLLIPER_FORMHP_PEER_COLD.get()):
        return 0.0
    # the checkpoint's own expert bytes, or what the boot's format books a slot at when that is more (formhp-planfmt-1031: a seed
    # geometry's NVFP4 constant never under-books another format; the format's slot price of a per-layer format is its largest layer)
    eb = max(int(getattr(geo, "expert_layer_bytes", 0) or 0), expert_layer_bytes(geo=geo))
    from flliper.srt.layers.moe import formhp_peer_cold as _pc

    return _pc.peer_wave() * peer_cold_ring_blobs() * eb / _MIB  # formhp-pfbal2-1031: the 3080s' own wave (default 64)


def peer_cold_ring_blobs() -> int:
    """Blobs per ring row the peer holds at once in a prefill window. formhp-peeroom-1029: the runtime holds raw(l) + Marlin(l)
    + raw(l + 1) -- the prefetch of the next layer's share (``formhp_peer_cold.PEER_RING_BLOBS_PER_ROW`` = 3, the count its own
    lender books) -- while this post booked two: one blob x wave (~84 MiB at wave 32) was an unbooked peak on every 3080
    (formb190 TP2 died 93 MiB short). ``FLLIPER_FORMHP_PEER_PF_BOOK=0`` or the prefetch off = the two blobs of 26.10."""
    from flliper.srt.layers.moe import formhp_peer_scratch as _pscr

    if not _pscr.peer_pf_book_enabled():
        return 2
    from flliper.srt.layers.moe import formhp_peer_cold as _pc

    return int(_pc.peer_ring_blobs()) if _pc._peer_prefetch_enabled() else 2


# --------------------------------------------------------------------------
# formhp-planer-1026: provenance of every post, and the allocator cache as a measured post
# --------------------------------------------------------------------------
#: The kinds a post's number may come from. ``measured`` = a boot's own line (named), ``geometry`` = computed from the
#: checkpoint / config / launch args, ``seed`` = a named start value that the first measurement or checkpoint read replaces,
#: ``rule`` = the rule (the ~1 GiB corridor: VRAM rule 24.10., a PLANNING target, soft at runtime, only near-OOM is hard).
POST_SOURCE_KINDS: Tuple[str, ...] = ("measured", "geometry", "seed", "rule")
#: Every post of ``FormHPPosts`` that carries a number into the solve. ``test_formhp_plan_sources_1026`` holds that each of
#: them has a source on every path a boot takes.
POST_FIELDS: Tuple[str, ...] = (
    "dense_gib", "embed_head_gib", "mtp_gib", "kv_bytes_per_token", "kv_mtp_extra_bytes_per_token", "gdn_spec_state_gib",
    "host_runtime_gib", "allocator_cache_gib", "peer_runtime_gib", "dispatch_buffer_gib", "vision_gib",
    "vision_transient_gib", "corridor_gib", "dflash2_gib", "dflash2_draft_kv_gib", "dense_fp8_savings_gib",
    "hc_mix_transient_gib", "prefill_graph_pool_gib", "exprec_host_gib", "exprec_peer_gib", "shared_hc_fp8_savings_gib",
    "kv_ring_bytes", "kv_int8_pack_bytes", "kv_top_booked_bytes",
)
_BYTES_FIELDS = ("kv_bytes_per_token", "kv_mtp_extra_bytes_per_token", "kv_ring_bytes", "kv_int8_pack_bytes", "kv_top_booked_bytes")
_CONST_BYTES_FIELDS = ("kv_ring_bytes", "kv_int8_pack_bytes", "kv_top_booked_bytes")


def _check_source(name: str, kind: str) -> None:
    if name not in POST_FIELDS:
        raise FormHPConfigInvalid(f"post {name!r} is not a Form B post (POST_FIELDS)")
    if kind not in POST_SOURCE_KINDS:
        raise FormHPConfigInvalid(f"post {name!r}: source kind {kind!r} is not one of {POST_SOURCE_KINDS}")


#: The allocator cache (``reserved - allocated``) the formb16 census carried inside its runtime lump (PDFLIP-VRAM-PEAK
#: reserved 29688 - allocated 28644, small chunks only). It leaves the runtime post and becomes ``allocator_cache_gib``.
FORMB16_ALLOC_CACHE_MIB = 1044.0
#: The host runtime WITHOUT the allocator cache: the formb16 census (3922 MiB, see ``FORMB_MEASURED_POSTS``) less its cache.
HOST_RUNTIME_NONCACHE_MIB = 3922.0 - FORMB16_ALLOC_CACHE_MIB
#: Measured worst ``reserved_mib - allocated_mib`` of the HOST rank's ``PDFLIP-VRAM-PEAK`` lines, per boot, with the boot's
#: prefill chunk (``--chunked-prefill-size``). Read by ``allocator_cache_mib_from_logs``; the plan takes the largest. A new
#: boot log handed in by ``FLLIPER_FORMHP_ALLOC_CACHE_LOGS`` is read the same way and replaces this table.
#:   formb12 boot_..._5dea20603f_1026_065748.D.log           4096 rows  1918 MiB (card_free 455 after 4096 + 3926 + 295 rows)
#:   formb22 boot_weg2_dkrnfnvfp4bbar1sw310261215_55296e14fc_1026_121537.D.log
#:                                                            4096 rows  1896 MiB (3028-row chunk, card_free 93)
ALLOC_CACHE_MEASUREMENTS: Tuple[Tuple[str, int, float], ...] = (
    ("formb12 boot_weg2_..._5dea20603f_1026_065748.D.log", 4096, 1918.0),
    ("formb22 boot_weg2_dkrnfnvfp4bbar1sw310261215_55296e14fc_1026_121537.D.log", 4096, 1896.0),
)


def allocator_cache_mib_from_logs(paths: Iterable[str], rank: int = 0) -> Optional[Tuple[float, int, str]]:
    """(worst reserved - allocated MiB, the boot's chunk rows, note) over the ``PDFLIP-VRAM-PEAK rank=<rank>`` lines of the
    given boot logs; None when no line carries both numbers. Lines are streamed, never slurped."""
    import os
    import re

    kv = re.compile(r"(\w+)=(\S+)")
    chunk_re = re.compile(r"chunked_prefill_size=(\d+)")
    best: Optional[Tuple[float, int, str]] = None
    for path in paths:
        chunk = 0
        try:
            fh = open(path, "rb")
        except OSError:
            continue
        with fh:
            for raw in fh:
                if not chunk and b"chunked_prefill_size=" in raw:
                    m = chunk_re.search(raw.decode("utf-8", "replace"))
                    chunk = int(m.group(1)) if m else 0
                if b"PDFLIP-VRAM-PEAK" not in raw or f"rank={int(rank)} ".encode() not in raw:
                    continue
                d = dict(kv.findall(raw.decode("utf-8", "replace")))
                try:
                    cache = float(int(d["reserved_mib"]) - int(d["allocated_mib"]))
                except (KeyError, ValueError):
                    continue
                if best is None or cache > best[0]:
                    best = (cache, chunk, f"{os.path.basename(path)} rows={d.get('rows', 'na')} card_free_mib="
                                          f"{d.get('card_free_mib', 'na')}")
    if best is None:
        return None
    return best[0], best[1] or PREFILL_GROWTH_MEASURED_ROWS, best[2]


def allocator_cache_post_mib(prefill_chunk_tokens: int = PREFILL_GROWTH_MEASURED_ROWS,
                             logs: Optional[Sequence[str]] = None,
                             booked_transient_mib: float = 0.0) -> Tuple[float, str]:
    """(MiB, source note) of the allocator-cache post at a ``prefill_chunk_tokens`` chunk: the worst MEASURED cache (the
    logs in ``logs`` / ``FLLIPER_FORMHP_ALLOC_CACHE_LOGS`` when they carry PEAK lines, else ``ALLOC_CACHE_MEASUREMENTS``)
    plus the measured per-row slope (formb20, ``PREFILL_TRANSIENT_MIB_PER_ROW``) for the rows the chunk adds above the
    chunk it was measured at. Never below the measurement.

    ``booked_transient_mib``: MiB of the chunk's transient that ANOTHER post already books from the geometry (e.g. a
    per-mix prefill transient at the chunk size). It is taken off the slope growth so the same bytes are never booked
    twice; the measured cache itself is never reduced (it was measured with those transients running)."""
    if logs is None:
        try:
            from flliper.srt.environ import envs

            raw = str(envs.FLLIPER_FORMHP_ALLOC_CACHE_LOGS.get() or "")
        except Exception:  # noqa: BLE001 -- no env registry (unit context): the table
            raw = ""
        logs = [p for p in (x.strip() for x in raw.split(",")) if p]
    got = allocator_cache_mib_from_logs(logs) if logs else None
    if got is not None:
        cache, rows, note = got
    else:
        note, rows, cache = max(ALLOC_CACHE_MEASUREMENTS, key=lambda m: m[2])
    slope = PREFILL_TRANSIENT_MIB_PER_ROW * max(0, int(prefill_chunk_tokens) - int(rows))
    extra = max(0.0, slope - max(0.0, float(booked_transient_mib)))
    return cache + extra, (f"PDFLIP-VRAM-PEAK worst reserved-allocated {cache:.0f} MiB at a {rows}-row chunk ({note})"
                           + (f" + {extra:.0f} MiB for a {int(prefill_chunk_tokens)}-row chunk (formb20 slope "
                              f"{PREFILL_TRANSIENT_MIB_PER_ROW:.4f} MiB/row" + (
                                  f", less {min(slope, float(booked_transient_mib)):.0f} MiB booked by another post"
                                  if booked_transient_mib else "") + ")" if extra or booked_transient_mib else ""))


#: formhp-hostslots-1026: the allocator cache the host card holds in DECODE (no prefill chunk running) -- the only part of the
#: allocator-cache post that stays a FIXED host post while the chunk room lends a prefill chunk's transient from the host expert
#: slots (``FLLIPER_FORMHP_CHUNK_ROOM``, ``formhp_chunk_fit.ChunkFit.room``). MEASURED: formb16 census reserved 29688 - allocated
#: 28644 = 1044 MiB (``FORMB16_ALLOC_CACHE_MIB``). Cross-checks: formb 85223e0a2a (26.10.) PDFLIP-GRAPH-POOL post-capture
#: allocator_cache_mib=1056 (graph-pool private free 656 + general 400); formb66 1121607d80 (right after the room's
#: give-back) allocator_cache_mib=804 (private free 665 + general 139).
DECODE_ALLOC_CACHE_MIB = FORMB16_ALLOC_CACHE_MIB


def chunk_room_posts(posts: "FormHPPosts", host_total_mib: Optional[int] = None) -> "FormHPPosts":
    """formhp-hostslots-1026: the posts with the prefill chunk's transients taken OFF the fixed host posts, for a boot whose
    chunk room is on. formb66 (..._213135.D.log): the plan booked a 16384-row chunk's peak FIXED (allocator cache 3.042 GiB =
    1918 MiB measured at 4096 rows + 1197 MiB slope, PLE conv 641 MiB, HC mix 31 MiB) AND the chunk room lent 3366 MiB of
    host expert slots for the same chunk -> 105 host slots/layer instead of ~130. The chunk fit prices every chunk itself
    (``formhp_chunk_fit.plan_need_bytes``, then the boot's measured sample) against the card's free VRAM and the room lends
    the lack from the expert slots, so the fixed copy was a second booking (VRAM = experts, elastic at
    runtime; the 1-GB line is a plan target, hard only near-OOM). Kept fixed: the DECODE allocator cache
    (``DECODE_ALLOC_CACHE_MIB``, never above the post it replaces). Posts without a separate allocator-cache post (the spec
    posts, a caller's runtime lump) come back unchanged."""
    if not posts.allocator_cache_gib:
        return posts
    decode_gib = min(float(posts.allocator_cache_gib), DECODE_ALLOC_CACHE_MIB / 1024.0)
    lent_mib = (posts.allocator_cache_gib - decode_gib) * 1024.0
    freed = (posts.allocator_cache_gib - decode_gib) + posts.hc_mix_transient_gib + posts.ple_conv_transient_gib
    out = replace(posts, ple_conv_transient_gib=0.0,
                  source=posts.source + f" + chunk room: prefill chunk transients lent from the host expert slots, not "
                  f"fixed (-{freed:.3f} GiB, formhp-hostslots-1026)")
    # formhp-planer-rig-1026: measured on the project rig's host card -> "measured" only on a card of that NVML total, a named
    # seed on any other (None = the caller did not say: kept "measured", the pre-port behaviour of the callers without a card)
    dk = "measured" if host_total_mib is None else rig_kind(host_total_mib, MEASURED_HOST_CARD_MIB)
    dn = "" if host_total_mib is None else rig_note(host_total_mib, MEASURED_HOST_CARD_MIB)
    out = out.with_post(
        "allocator_cache_gib", decode_gib, dk,
        f"DECODE allocator cache {DECODE_ALLOC_CACHE_MIB:.0f} MiB (formb16 census reserved 29688 - allocated 28644; formb "
        f"85223e0a2a PDFLIP-GRAPH-POOL post-capture allocator_cache_mib=1056); the chunk's {lent_mib:.0f} MiB above it is "
        "priced per chunk by FORMHP-CHUNK-FIT and lent by FORMHP-CHUNK-ROOM (formhp-hostslots-1026)" + dn)
    return out.with_post(
        "hc_mix_transient_gib", 0.0, "geometry",
        "0 fixed: the hyper-connection mix block peak of a prefill chunk is in the chunk fit's need and lent by the chunk room "
        "(formhp-hostslots-1026)")


def ring_basis_note(n_q_max: int, ring_seats: Optional[Tuple[Any, Any]]) -> str:
    """formhp-ringplan-1110: what the ring post was priced by, for the PLAN line (the effect names itself): the boot's seats x draft rows, or the
    named assumption when the planner view does not know them; FLLIPER_FORMHP_KV_STREAM_SLOTS (wins over n_q_max) is named when set."""
    from flliper.srt import formhp_kvstream as _ks
    from flliper.srt.environ import envs

    slots = int(envs.FLLIPER_FORMHP_KV_STREAM_SLOTS.get() or 0)
    if ring_seats is not None:
        seats = max(1, int(ring_seats[0] or _ks.DEFAULT_SEATS))
        rows = max(1, int(ring_seats[1] or _ks.DEFAULT_DRAFT_ROWS))
        basis = f"n_q_max {int(n_q_max)} = {seats} seats (max_running_requests) x {rows} draft rows (speculative_num_draft_tokens)"
    else:
        basis = (f"n_q_max {int(n_q_max)} ASSUMED (6 seats x 8): this planner view does not know the boot's seats / draft rows -- "
                 "a boot with other seats builds another ring")
    if slots:
        basis += f"; the slot count is FIXED by FLLIPER_FORMHP_KV_STREAM_SLOTS={slots} (n_q_max does not move it)"
    return basis


def measured_formb_sources(prefill_chunk_tokens: int, alloc_mib: float, alloc_src: Any, *, geo: Any = None,
                           host_total_mib: Optional[int] = None,
                           peer_total_mib: Optional[int] = None, ring_note: str = "",
                           ladder_rungs: int = 0) -> Dict[str, Tuple[str, str]]:
    """The provenance of ``FormHPPosts.measured_formb`` -- one entry per ``POST_FIELDS`` name. A post measured on this
    project's rig is ``measured`` only for a card of the same NVML total, a named ``seed`` on any other card
    (formhp-planer-rig-1026)."""
    from flliper.srt import formhp_model_geometry as _fmg

    geo = geo if geo is not None else _fmg.SEED
    gk = "geometry" if geo.kind == "geometry" else "seed"
    hk, hn = rig_kind(host_total_mib, MEASURED_HOST_CARD_MIB), rig_note(host_total_mib, MEASURED_HOST_CARD_MIB)
    pk, pn = rig_kind(peer_total_mib, MEASURED_PEER_CARD_MIB), rig_note(peer_total_mib, MEASURED_PEER_CARD_MIB)
    if isinstance(alloc_src, tuple):
        alloc_kind, alloc_note = alloc_src
    else:  # a bare note (older callers): the table, judged by the card
        alloc_kind, alloc_note = hk, str(alloc_src) + hn
    return {
        "dense_gib": ("seed", "spec 6.85 GiB BF16 dense set; the checkpoint's FP8 census replaces it (formhp_construct)"),
        "embed_head_gib": ("seed", "spec 2.37 GiB embed_tokens + lm_head; the checkpoint headers replace it"),
        "mtp_gib": ("seed", "caller value; the checkpoint's mtp.* headers replace it"),
        "kv_bytes_per_token": (("geometry", f"{geo.attn_layers} attention layers x (2 x {geo.kv_heads} kv heads x "
                                             f"{geo.head_dim} fp8 + indexer {geo.indexer_kv_heads} x {geo.indexer_head_dim}/2) "
                                             f"from {geo.source}") if geo.kind == "geometry" else
                               ("measured", "formb16 'KV pool sizing: cell_size=13056' (Qwen3.8-Flash-Next; a model "
                                            "property, not a rig one)")),
        "kv_ring_bytes": (gk, "formhp-kvstream-1102: the resident K/V ring (n_q_max x (ceil(cap/4) + 2) slots x 4 rows x K and V x attention layers) when "
                              f"the QSA K/V stream from pinned host RAM, else 0 ({geo.source})" + (f" | {ring_note}" if ring_note else "")),
        "kv_int8_pack_bytes": (gk, "formhp-kvint8 review 36 F4: the bf16 xqa pack scratch the int8 K/V cell adds over the fp8 cell's e4m3 byte-copy pack (2 x 64 rows x stride x "
                                   f"kv heads x head dim, one pair shared by every layer) when the int8 cell is built, else 0 ({geo.source})"),
        "kv_top_booked_bytes": ("rule", "formhp-kvtop-plan-1106: 0 = the KV booked at the elastic start stage only; the boot plan books "
                                "the KV up to the top stage at once only with external partner cards under FORMHP-KVSTREAM-STAGE "
                                "(formhp_construct.kv_top_booking); formhp-kv-stage-lean-1111: always 0 under FLLIPER_FORMHP_KV_STAGE_LEAN "
                                "(default ON) -- the lean stage grows the index keys by use"),
        "kv_mtp_extra_bytes_per_token": (gk, f"one MTP layer next to the {geo.attn_layers} attention layers = cell / "
                                             f"{geo.attn_layers} ({geo.source})"),
        "gdn_spec_state_gib": ("measured", "formb11 bs1 'mamba state pool=0.384, speculative intermediate state=0.025' -- "
                               "does NOT scale with the seats; the GDN geometry post (formhp_gdn_state) replaces it"),
        "host_runtime_gib": (hk, f"formb16 census 3922 MiB less its allocator cache {FORMB16_ALLOC_CACHE_MIB:.0f}" + hn),
        "allocator_cache_gib": (alloc_kind, alloc_note),
        "hc_mix_transient_gib": (gk, f"hyper-connection mix block peak of a {int(prefill_chunk_tokens)}-row chunk "
                                     f"(hc {geo.hc_count} x hidden {geo.hidden}, lowrank {geo.hc_lowrank}; {geo.source})"),
        "prefill_graph_pool_gib": ("rule", "0 here: the boot books the measured prefill graph pool as its own host post while "
                                   "the Form B prefill graphs are on (formhp_construct, formhp-placeregress-1027)"),
        "exprec_host_gib": ("rule", "0 here: the boot books the expert precision's VRAM from the switches (formhp_exprec.ledger_posts, "
                                    "formhp-exprec-1029)"),
        "exprec_peer_gib": ("rule", "0 here: the boot books the expert precision's VRAM from the switches (formhp_exprec.ledger_posts, "
                                    "formhp-exprec-1029)"),
        "peer_runtime_gib": (pk, "formb16/18 peer idle non-expert 1319 MiB - exchange region + computed sub-chunk "
                                 f"transient {peer_prefill_transient_mib_for(geo):.0f} MiB + cold ring "
                                 f"{peer_cold_ring_mib(geo):.0f} MiB + measured plan gap {peer_runtime_gap_mib(ladder_rungs):.0f} MiB (formb170g NVML idle, "
                                 f"FLLIPER_FORMHP_PEER_POST_GAP) + zero-copy steps of the ladder {peer_ladder_zc_mib(ladder_rungs):.0f} MiB + decode graph ladder {peer_ladder_graph_mib(ladder_rungs):.0f} MiB "
                                 f"({int(ladder_rungs or 0)} rungs x {PEER_LADDER_GRAPH_SEED_MIB:g} MiB SEED, formhp-ladder3080b-1110: FORMHP-PEERGRAPH-POOL replaces it after a boot; "
                                 f"the gap gave {peer_gap_release_mib(ladder_rungs, PEER_RUNTIME_GAP_1028_MIB):.0f} MiB to it) + prefill graph pieces SEED "
                                 f"{peer_pf_pieces_seed_mib(geo):.0f} MiB (counted from the pieces to record, replaced by the measurement) ({geo.source})" + pn),
        "dispatch_buffer_gib": ("measured", f"formb11 FORMHP-TRANSPORT window_bytes={EXCHANGE_REGION_PEER_BYTES} + "
                                + (f"formhp-p2pdirect arena allocation rounding + self-test tail {swap_peer_post_bytes()} B "
                                   "(no slot region: the 5090 writes the expert slots)" if swap_direct_on() else
                                   f"formhp-p2p BAR1 swap region {swap_bar1_peer_bytes(swap_bar1_booked_slots())} B "
                                   f"({swap_bar1_booked_slots()} + {swap_bar1_booked_slots()} expert slots)")),
        "vision_gib": ("seed", "spec 0.84 GiB; the checkpoint's visual.* headers replace it"),
        "vision_transient_gib": ("seed", "Qwen3.8 tower defaults at 16.7 MP; the checkpoint's vision_config + processor "
                                 "limit replace it"),
        "corridor_gib": ("rule", "VRAM rule 24.10.: ~1 GiB free per card is a PLANNING target; at runtime soft, only "
                         "near-OOM (< 400 MiB) is hard"),
        "dflash2_gib": ("measured", "formb11 [vram-census] pp0tp0-draft model tensors on device 1.25 GiB"),
        "dflash2_draft_kv_gib": ("seed", "spec 0.1 GiB; the exact window-pool KV (rows x drafter cell) replaces it"),
        "dense_fp8_savings_gib": ("seed", "None = the spec's halving; the checkpoint's FP8 census replaces it"),
        "shared_hc_fp8_savings_gib": ("seed", f"None = spec {SPEC_SHARED_HC_FP8_SAVINGS_GIB} GiB (NVIDIA NVFP4 headers 30.10.); "
                                      "the checkpoint's FP8 census replaces it (formhp-sharedhc-1030)"),
    }


def post_source_lines(posts: "FormHPPosts") -> List[str]:
    """One line per post: value and where it came from (``FORMHP-PLAN post`` lines, launcher dry run and every rank)."""
    out = []
    for name in POST_FIELDS:
        v = getattr(posts, name)
        kind, note = posts.source_of(name)
        if v is None:
            val = "None"
        elif name in _BYTES_FIELDS:
            # review 1107: the ring / pack / top booking are CONSTANT bytes, not per token
            val = f"{int(v)} B" if name in _CONST_BYTES_FIELDS else f"{int(v)} B/token"
        else:
            val = f"{float(v):.3f} GiB"
        out.append(f"post {name} = {val} source={kind}" + (f" ({note})" if note else ""))
    return out


def unsourced_posts(posts: "FormHPPosts") -> List[str]:
    """The posts that carry no source -- the plan names them; the test holds this empty on every boot path."""
    return [n for n in POST_FIELDS if posts.source_of(n)[0] not in POST_SOURCE_KINDS]


#: formhp-pfgraph-1026: bytes per bucket row the breakable prefill graphs keep in the (shared) graph pool, as a multiple of one
#: hc-stream row (hc x hidden x 2 B = 20 KiB): the peak of live intermediates of one layer of a captured chunk -- hc stream, its
#: residual and normed copy, the mix output, the GDN in_proj output (24 KiB/row), the core output, the MoE output buffer -- with
#: margin. formhp-placeregress-1027: MEASURED -- every boot with the prefill graphs in their own pool (formhp-prefill2-1027) printed
#: ``pool_mib=`` 440-454 at buckets up to 512 rows against ``booked_mib=192`` from the old estimate of 16 streams (formb84
#: 7b5337f398 454.0, formb88 066efe0f43 454.0, formb94 5e3fb5873b 442.0, formb98 d04fcaf411 440.0): 43 streams
#: = 512 x 43 x 20 KiB + 32 = 462 MiB covers the largest of them.
PREFILL_GRAPH_STREAMS_PER_ROW = 43
PREFILL_GRAPH_FIXED_MIB = 32


#: {widest bucket: MiB its pool held} where that is more than the line below says: a few rows hold the kernels' own room as well, which does not shrink with them. 128: three starts of the Qwen with the prompt kernels
#: recorded, 210 each time (``pool_mib=`` in FORMHP-PFGRAPH captured); 192: the one start that kept it, before those kernels were
PREFILL_GRAPH_POOL_HELD_MIB: Dict[int, int] = {128: 210, 192: 332}


def prefill_graph_pool_mib(max_rows: int, hc: int = 4, hidden: int = 2560, act_bytes: int = 2,
                           streams: int = PREFILL_GRAPH_STREAMS_PER_ROW, fixed_mib: int = PREFILL_GRAPH_FIXED_MIB) -> int:
    """MiB the host books for the Form B prefill graph pool of its largest bucket (the pool is shared by all buckets and the
    decode graphs, so the largest bucket sets it). 512 rows: 512 x 43 x 20 KiB + 32 = 462 MiB (measured 440-454). Never less than a pool of as many rows or fewer has held (:data:`PREFILL_GRAPH_POOL_HELD_MIB`)."""
    per_row = int(hc) * int(hidden) * int(act_bytes) * int(streams)
    held = max((mib for rows, mib in PREFILL_GRAPH_POOL_HELD_MIB.items() if rows <= int(max_rows)), default=0)
    return max(int(math.ceil(int(max_rows) * per_row / _MIB)) + int(fixed_mib), held)


#: §96 (5-card form 230v5h, VRAM ledger "UNBOOKED +256..288 MiB" from the first prefill on, then the OOM): the shared decode capture pool
#: (``formhp_commit_graph._TorchGraph``: the selacc / commit graphs, recorded lazily after READY) was booked NOWHERE -- pool (0, 27) grew 160 -> 322 MiB in the first
#: minutes (the sampling graphs' temporaries: scaled logits + softmax + filtered probs = 3 copies of rows x vocab x 4 B, plus the dense filter's chunk) beside the
#: 136 MiB "sampling verify" the EAGER path books in the decode cache; both exist at once (a graph's blocks stay reserved while it lives, an eager key's transient is
#: the cache's). Rule: every new graph pool is booked -- by name, from the geometry, not a flat cut.
DECODE_CAPTURE_POOL_ITEM = "decode capture pool (selacc / commit graphs)"
DECODE_CAPTURE_POOL_MARGIN_MIB = 8
DECODE_CAPTURE_POOL_SEED_VERIFY_MIB = 136   # 6 seats x 8 rows x 248320 x 4 B x 3 copies, when the geometry is registered after the plan


def decode_capture_pool_mib() -> int:
    """MiB the host books for the shared decode capture pool: the sampling verify's copies (``formhp_chunk_fit.decode_verify_bytes``; the 136 MiB seed while the
    geometry is not registered yet) + one dense-filter chunk (``formhp_sampler_parity.dense_chunk_mib``) + a small margin; 0 with the selacc graph off or
    FLLIPER_FORMHP_CAPTURE_POOL_BOOK=0."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf

        if not _cf._switch("FLLIPER_FORMHP_CAPTURE_POOL_BOOK") or not _cf._switch("FLLIPER_FORMHP_SELACC_GRAPH"):
            return 0
        verify = int(_cf.decode_verify_bytes()) // _MIB
        if verify <= 0:
            verify = DECODE_CAPTURE_POOL_SEED_VERIFY_MIB
        from flliper.srt.speculative import formhp_sampler_parity as _sp

        return int(verify + math.ceil(max(0.0, _sp.dense_chunk_mib())) + DECODE_CAPTURE_POOL_MARGIN_MIB)
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): nothing booked
        return 0


COW_CHUNK_ITEM = "mamba COW copy chunk (bounded intermediate)"


def cow_chunk_mib() -> int:
    """formhp-roomoom-1110: MiB of the mamba COW copy's bounded intermediate (``FLLIPER_FORMHP_COW_CHUNK_MIB``, default 8; ``MambaPool.copy_from`` gathers in chunks of at most this),
    booked as a boot post: the pool budget and the slot plan leave it free, so the copy at the card's edge never meets a card the plan had spent (7xc4d: 108 MiB at 87.75 MiB free)."""
    try:
        from flliper.srt.environ import envs

        return max(0, int(-(-float(envs.FLLIPER_FORMHP_COW_CHUNK_MIB.get()) // 1)))
    except Exception:  # noqa: BLE001 -- env layer not up: the default
        return 8


def attention_backends_mib() -> int:
    """pd-v100 1223: the post "attention backends + workspaces" for THIS boot's ``FLLIPER_FLASHINFER_WORKSPACE_SIZE``: 530 MiB were measured with a float workspace of 384. In the Qwen boots only
    the drafter's attention plans in it (the target's runs in kernels of its own), 85 MiB at eight sessions -- what is not asked for goes to the experts. Never raises."""
    base = int(HOST_POST_POOL_ITEMS_MIB["attention backends + workspaces"])
    try:
        from flliper.srt.layers.attention.flashinfer_workspace import _default_bytes

        return max(0, base - ATTENTION_WORKSPACE_MEASURED_MIB) + -(-_default_bytes() // (1 << 20))
    except Exception:  # noqa: BLE001 -- env layer not up (bare unit test): the measured post
        return base


def host_post_pool_items_mib() -> Dict[str, int]:
    """The items the host allocates after its pools: the measured ones (``HOST_POST_POOL_ITEMS_MIB``) plus, while the Form B
    prefill graphs are on (``FLLIPER_FORMHP_PFGRAPH`` and ``FLLIPER_FORMHP_GRAPH``), their graph pool (``prefill_graph_pool_mib``)."""
    items = dict(HOST_POST_POOL_ITEMS_MIB)
    items["attention backends + workspaces"] = attention_backends_mib()
    prof_items = _MODEL_PROFILE.get("post_pool_items") or {}
    items.update({k: int(v) for k, v in prof_items.items()})   # nemochonk-1219 (q1): the boot model's measured items
    if "draft verify graph" not in prof_items:
        # formhp-bs32-hf7d5-1112: grows with the seat count (256 up to 8 seats); the count is never "unknown = 8" while the launch knows it.
        # nemochonk-1220 (v100 dfplan): a model profile's MEASURED spec decode graphs of the boot's drafter variant stand instead (they are
        # priced for the launch's seats x verify tokens, formhp_construct.ml5_spec_graphs_mib) -- the seat rule is Qwen's draft verify capture
        items["draft verify graph"] = draft_verify_graph_mib(plan_seats())
    try:
        from flliper.srt import formhp_pfgraph as pf

        if pf.pfgraph_enabled():
            items["prefill graph pool"] = prefill_graph_pool_post_mib(max(pf.configured_buckets()))
    except Exception:  # noqa: BLE001 -- the switch is not readable (bare unit test): the measured items alone
        pass
    mib = draft_vocab_mib()
    if mib > 0:
        items[DRAFT_VOCAB_ITEM] = mib
    mib = cow_chunk_mib()
    if mib > 0:
        items[COW_CHUNK_ITEM] = mib   # formhp-roomoom-1110 (review 3419f7d0fc): the mamba COW copy's bounded intermediate is a NAMED boot post, not a comment
    mib = decode_capture_pool_mib()
    if mib > 0:
        items[DECODE_CAPTURE_POOL_ITEM] = mib
    mib = pf2b_regions_mib(True)
    if mib > 0:
        items[PF2B_REGIONS_ITEM] = mib            # formhp-pf2b-runner-1108: opened at construction, after the pools      # §96: the shared decode capture pool, booked by name (it was growing unbooked after READY)
    if wide_round_mib() > 0:
        items[WIDE_ROUND_ITEM] = wide_round_mib()
    if member_inbox_mib() > 0:
        items[MEMBER_INBOX_ITEM] = member_inbox_mib()
    if penalty_tables_mib() > 0:
        items[PENALTY_ITEM] = penalty_tables_mib()
    if live_audit_mib() > 0:
        items[LIVE_AUDIT_ITEM] = live_audit_mib()
    if draft_meter_mib() > 0:
        items[DRAFT_METER_ITEM] = draft_meter_mib()
    try:
        # formhp-cxxloop-1029 (U4b): the C++ round engine's recordings, while its stage TAIL is on (CXXLOOP_RECORD_POOL_MIB)
        from flliper.srt.speculative import formhp_round_loop as _rl

        if _rl.enabled() and _rl.stage_on("tail") and not _MODEL_PROFILE.get("own_rounds"):
            items[CXXLOOP_RECORD_ITEM] = cxxloop_record_pool_mib()
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): the measured items alone
        pass
    try:
        # formhp-cublaswf-1028 (formb137 CUBLAS_STATUS_ALLOC_FAILED on a wavefront child): the persistent children's cuBLAS
        # handles (cuBLAS's default pool, raw) + torch's workspace per child, made at construction AFTER the pools
        from flliper.srt import formhp_pf_overlap as pfo

        mib = pfo.cublas_booking_mib()
        if mib > 0:
            items[PF_WAVEFRONT_CUBLAS_ITEM] = mib
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): the measured items alone
        pass
    try:
        # formhp-pdconc-1029 (Q1 pdconc1b MUSS 4): thread B's own attention workspace + cuBLAS handle/workspace, allocated at
        # construction by formhp_pdconc.prepare_side_at_construction while the side path's switches are on (0 = off: unchanged)
        from flliper.srt import formhp_pdconc as pdc

        mib = pdc.side_booking_mib()
        if mib > 0:
            items[PDCONC_SIDE_ITEM] = mib
    except Exception:  # noqa: BLE001 -- not importable (bare unit test): the measured items alone
        pass
    return items


#: formhp-422b-1227: what the prefill graphs of the 422B take from the card, by the driver's free bytes before and after their build (``pool_mib=`` in FORMHP-PFGRAPH captured): 808, 808, 818, 818, 830 and
#: 830 MiB in six starts of 26. and 27.12.2026, the width of 512 rows alone. Until then 160 were booked: "use 144" of the INVENTORY counts the live tensors of the graph pools, and a graph's pool is lent to
#: nobody -- 14 pools held 1 338 MiB of the card with 96 in use (27.12.)
ML5_EXL3_GRAPH_POOL_MIB = 830


def _ml5_exl3_graph_pool_mib() -> int:
    """The measured figure for a boot of one-matrix EXL3 experts (the 422B), 0 for every other boot (the general figure stands)."""
    try:
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.expfmt.entry import current_w13_shards

        return ML5_EXL3_GRAPH_POOL_MIB if _ef.current().name == "exl3" and int(current_w13_shards()) == 1 else 0
    except Exception:  # noqa: BLE001 -- no boot format: the general figure
        return 0


def prefill_graph_pool_post_mib(max_rows: int) -> int:
    """What this boot's plan books for its prefill graphs: the model's measured figure where there is one, else the general one of :func:`prefill_graph_pool_mib`. The build holds what it measured
    against THIS number (formhp_pfgraph: "booked_mib="; it named the general 462 on the 422B, whose plan had booked 160)."""
    return _ml5_exl3_graph_pool_mib() or prefill_graph_pool_mib(max_rows)


def prefill_graph_pool_posts(posts: "FormHPPosts") -> "FormHPPosts":
    """formhp-placeregress-1027: ``posts`` with the Form B prefill graph pool booked as its own host post while the prefill
    graphs are on (``host_post_pool_items_mib`` names it then) -- the same MiB the pool budget leaves after the pools, so the
    slot plan and the KV pool budget take it off the card ONCE each and agree. Before, the slot plan relabelled 0.188 GiB of
    the measured runtime lump (formb16, before the prefill graphs existed) as the pool and booked nothing, while the pool budget
    took 192 MiB off the KV pools: formb98 (d04fcaf411) "the KV budget holds 60224 tokens, below the planner's start
    65536", and the build's real 440 MiB came out of the corridor (stationary card_free_mib 1126-1143 beside a
    494 MiB chunk-room rest the give-back could never pay back). Unchanged when the prefill graphs are off or the post is
    already booked."""
    if float(getattr(posts, "prefill_graph_pool_gib", 0.0) or 0.0) > 0:
        return posts
    mib = int(host_post_pool_items_mib().get("prefill graph pool", 0) or 0)
    if mib <= 0:
        return posts
    try:
        from flliper.srt import formhp_pfgraph as pf

        top = max(pf.configured_buckets())
    except Exception:  # noqa: BLE001
        top = 0
    return posts.with_post(
        "prefill_graph_pool_gib", mib / 1024.0, "measured",
        f"Form B prefill graph pool of the {top}-row bucket = {mib} MiB ({PREFILL_GRAPH_STREAMS_PER_ROW} hc rows per bucket row "
        "+ 32, or what a pool of as many rows has held where that is more; measured pool_mib 440-454 of 512 rows: formb84 7b5337f398, formb98 d04fcaf411), booked on top of the measured runtime lump",
        source=posts.source + f" + prefill graph pool {mib} MiB as its own host post (formhp-placeregress-1027)")


def host_post_pool_reserve_mib() -> int:
    """MiB the Form B host pool budget leaves for what is allocated after the pools: the items of ``host_post_pool_items_mib``, or
    ``FLLIPER_FORMHP_POST_POOL_RESERVE_MIB`` (>= 0) when set. A plan input; never a runtime gate."""
    from flliper.srt.environ import envs

    v = int(envs.FLLIPER_FORMHP_POST_POOL_RESERVE_MIB.get())
    return v if v >= 0 else int(sum(host_post_pool_items_mib().values()))


def dflash_window_pool_kv_gib(rows: int, draft_cell_bytes: int) -> float:
    """GiB of the DFlash window pool: ``rows`` (slots + the padding page, ``pool_configurator.window_pool_draft_rows``)
    x the drafter's REAL KV bytes per token (``formhp_solo_draft_cell_bytes``: layers x kv heads x (K + V head dim) x
    element bytes; 10240 B for the 5-layer fp8 drafter, not the target-scaled 5440). formb11: 6149 + 64 rows = 60.7 MiB."""
    return int(rows) * int(draft_cell_bytes) / _GIB


def host_runtime_items_gib(posts: "FormHPPosts") -> Dict[str, float]:
    """The named items that sit INSIDE ``posts.host_runtime_gib``, in GiB. The remainder of the lump is the prefill
    transient + allocator cache (``posts.host_runtime_lump_note`` says whether it is measured -- the measured posts
    take it from formb12's 4096-row chunk, ``FORMB_MEASURED_POSTS``): that remainder is reported, never silently
    trimmed."""
    items = {k: v / 1024.0 for k, v in host_post_pool_items_mib().items()}
    if float(getattr(posts, "prefill_graph_pool_gib", 0.0) or 0.0) > 0:
        # formhp-placeregress-1027: booked as its own post (``prefill_graph_pool_gib``), not inside the measured lump
        items.pop("prefill graph pool", None)
    items["cuda context (outside torch)"] = HOST_CUDA_CONTEXT_MIB / 1024.0
    # formhp-vramledger-1029: the in-process context at load begin, named out of the unnamed rest of the lump
    items[HOST_PRELOAD_CONTEXT_ITEM] = HOST_PRELOAD_CONTEXT_MIB / 1024.0
    items["exchange region (host: push inbox, formhp-push-1026)"] = EXCHANGE_REGION_HOST_BYTES / _GIB
    items["exchange lane D (formhp-pdconc1b-lane-1029)"] = pdconc_lane_bytes() / _GIB
    items["swap UP landing zone (formhp-push-1026)"] = swap_host_zone_bytes() / _GIB  # 0 on the direct path
    # nemochonk-1221 (k40): the model's own host items (the profile's "host_runtime_items"; its runtime post carries their sum)
    for name, mib in dict(_MODEL_PROFILE.get("host_runtime_items") or {}).items():
        items[str(name)] = float(mib) / 1024.0
    return items


def runtime_by_name(posts: "FormHPPosts", why: str) -> "FormHPPosts":
    """ds41-1230: ``posts`` with the host's runtime post as the sum of its named items: what the census had besides (353 MiB of the Qwen's) has a name and a post of its own now. Unchanged where the names say no less already."""
    named = float(sum(host_runtime_items_gib(posts).values()))
    rest = float(posts.host_runtime_gib) - named
    if rest <= 0.0:
        return posts
    return posts.with_post("host_runtime_gib", named, "measured", f"the sum of its named items; the {rest * 1024:.0f} MiB nobody had named were {why}", source=posts.source + " + the host's runtime by its named items alone")


@dataclass(frozen=True)
class FormHPExpertGeometry:
    """The MoE dimensions and what one expert costs on a device."""

    num_experts: int
    num_layers: int
    expert_layer_bytes: int
    source: str = "unset"
    #: formhp-expfmt-gguf-1030: bytes of ONE expert per layer when the format prices layers differently (GGUF: the ggml types
    #: of each layer); empty = every layer costs ``expert_layer_bytes``. With per-layer bytes ``expert_layer_bytes`` is their
    #: MAXIMUM, so every all-layer rounding books the largest layer (never under-booked).
    layer_bytes: Tuple[int, ...] = ()

    @property
    def uniform_bytes(self) -> bool:
        return not self.layer_bytes or len(set(int(b) for b in self.layer_bytes)) == 1

    def bytes_of(self, layer: int) -> int:
        """Bytes of one expert on ``layer``."""
        return int(self.layer_bytes[int(layer)]) if self.layer_bytes else int(self.expert_layer_bytes)

    @classmethod
    def qwen38_flash_next_nvfp4(cls) -> "FormHPExpertGeometry":
        return cls(
            num_experts=512,
            num_layers=48,
            expert_layer_bytes=EXPERT_LAYER_BYTES,
            source="safetensors headers, Qwen3.8-Flash-Next NVFP4 checkpoints "
            "(nvidia and dealignai agree to the byte)",
        )

    @property
    def slot_bytes(self) -> int:
        """Bytes for ONE expert on ALL layers (one "slot", section 2.3) at the LARGEST layer's price -- the unit the solver buys slots
        in (never under-books a per-layer format: GGUF types per layer)."""
        return self.num_layers * self.expert_layer_bytes

    @property
    def layers_sum_bytes(self) -> int:
        """formhp-planfmt-1031: bytes for ONE expert on ALL layers at each layer's OWN price (``layer_bytes``; = :attr:`slot_bytes`
        for a format that prices every layer alike). What a ledger that counts real bytes (host RAM) multiplies, not the solver's unit."""
        if self.layer_bytes:
            return int(sum(int(b) for b in self.layer_bytes))
        return self.slot_bytes

    @property
    def slot_gib(self) -> float:
        return self.slot_bytes / _GIB


#: The only geometry Form B boots with today.
QWEN38_FLASH_NEXT_GEOMETRY = FormHPExpertGeometry.qwen38_flash_next_nvfp4()


@dataclass(frozen=True)
class FormHPLevers:
    """Residency levers of section 2.3 that are NOT configuration defaults:
    each is expressed as the GiB it FREES on the card that owns the post it
    saves, all default 0.0. The three C2 levers of section 2.3 (dense FP8,
    lm_head FP8, DFlash2-instead-of-MTP) became DEFAULTS of the solve on
    25.10. (user default configuration C2) and are now selected there
    (``drafter``/``dense_precision``/``head_precision``); what is left here
    are the per-boot levers. A lever may never exceed its own post, checked
    in ``solve_form_hp`` by name (``FormHPLeverInvalid``)."""

    #: embed rows moved to host RAM (gather of <= 8 rows/round): host
    #: (inside embed_head_gib)
    embed_rows_savings_gib: float = 0.0
    #: vision off-GPU: the vision peer (inside vision_gib)
    vision_off_savings_gib: float = 0.0
    #: KV shrink (only 262144 -> 131072 is a listed lever): host (inside kv)
    kv_shrink_savings_gib: float = 0.0

    def check_against(self, posts: FormHPPosts) -> None:
        for name, saving, post, post_name in (
            ("embed_rows_savings_gib", self.embed_rows_savings_gib,
             posts.embed_head_gib, "embed_head_gib"),
            ("kv_shrink_savings_gib", self.kv_shrink_savings_gib, posts.kv_gib, "kv"),
        ):
            if saving < 0:
                raise FormHPLeverInvalid(f"lever {name} is negative: {saving}")
            if saving > post + 1e-12:
                raise FormHPLeverInvalid(
                    f"lever {name} saves {saving:.2f} GiB but its post "
                    f"{post_name} is only {post:.2f} GiB"
                )
        if self.vision_off_savings_gib < 0 or self.vision_off_savings_gib > posts.vision_gib + 1e-12:
            raise FormHPLeverInvalid(
                f"lever vision_off_savings_gib = {self.vision_off_savings_gib} does not "
                f"fit vision_gib = {posts.vision_gib}"
            )

    def effective_posts(self, posts: FormHPPosts) -> FormHPPosts:
        """Posts with the levers applied, so the solve books the SAVED state."""
        self.check_against(posts)
        return replace(
            posts,
            embed_head_gib=posts.embed_head_gib - self.embed_rows_savings_gib,
            vision_gib=posts.vision_gib - self.vision_off_savings_gib,
            # KV savings shrink the context side of the kv post, not its
            # per-token cell: report it through kv_shrink_savings_gib at solve
            # time rather than mutating the cell (the cell is measured).
        )


# --------------------------------------------------------------------------
# Checkpoint readers (pure stdlib; operate on already-parsed safetensors
# header tables: Mapping name -> {"dtype": str, "shape": [int, ...]}).
# --------------------------------------------------------------------------
_DTYPES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}


def _tensor_bytes(header: Mapping[str, Mapping]) -> int:
    n = 1
    for s in header["shape"]:
        n *= int(s)
    dt = header["dtype"]
    if dt not in _DTYPES:
        raise FormHPGeometryInvalid(f"unknown safetensors dtype {dt!r}")
    return n * _DTYPES[dt]


def _mtp_ring_stub(drafter: str) -> bool:
    """D4-M2a-2: the MTP drafter on its ring keeps a stub draft KV pool -- no MTP KV per token is booked (the ring is booked in mtp_gib,
    formhp_construct). The planner's half of formhp_mtp_ring's one predicate."""
    try:
        from flliper.srt.speculative import formhp_mtp_ring as _mring

        return _mring.stub_planned_env(drafter)
    except Exception:  # noqa: BLE001 -- no env registry (header-only tools): the full post (the larger one)
        return False


def mtp_gib_from_tensor_headers(headers: Iterable[Tuple[str, Mapping]]) -> float:
    """GiB of the MTP drafter inside a TARGET checkpoint: every tensor whose
    name starts with ``mtp.``. The dealignai and nvidia NVFP4 checkpoints
    differ by 2.3 GiB here (BF16 vs FP8 MTP), which is exactly why this is
    read and not known. Booked only when ``drafter="mtp"``."""
    total = sum(_tensor_bytes(h) for name, h in headers if name.startswith("mtp."))
    return total / _GIB


def dflash2_gib_from_tensor_headers(headers: Iterable[Tuple[str, Mapping]]) -> float:
    """GiB of the DFlash2 drafter weights. DFlash2 ships as its OWN small
    checkpoint (Qwen3.8-Flash-Next-DFlash2-incoai: 81 BF16 tensors, measured
    1 206 131 200 B = 1.123297 GiB from its safetensors header 25.10.), so
    EVERY tensor in the given header table belongs to the drafter -- pass the
    drafter checkpoint's headers, not the target's. The draft KV/state is the
    separate ``dflash2_draft_kv_gib`` post (section 2.2)."""
    total = sum(_tensor_bytes(h) for _name, h in headers)
    return total / _GIB


def ple_gib_from_tensor_headers(headers: Iterable[Tuple[str, Mapping]]) -> float:
    """GiB of the PLE pinned table: every tensor with ``.ple.`` in its name."""
    total = sum(_tensor_bytes(h) for name, h in headers if ".ple." in name)
    return total / _GIB


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FormHPPlan:
    cards: Tuple[FormHPCard, ...]
    posts: FormHPPosts  # effective posts (levers applied), for honest reporting
    geometry: FormHPExpertGeometry
    fixed_gib: Tuple[float, ...]
    expert_gib: Tuple[float, ...]
    slots: Tuple[int, ...]
    levers: FormHPLevers
    # The configuration this plan was solved under (user default since formhp-densebf16-1030:
    # drafter="dflash2", dense_precision="bf16", head_precision="bf16" -- checkpoint precision; C2's fp8/fp8 is a switch).
    drafter: str = "dflash2"
    dense_precision: str = "bf16"
    head_precision: str = "bf16"
    #: GiB the drafter post actually costs on the host under this
    #: configuration (0 for a drafter that is not VRAM-resident is impossible
    #: -- both drafters have weights; what C2 drops is the MTP head).
    drafter_post_gib: float = 0.0
    #: formhp-u-1025: True = the vocabulary (embed_tokens + lm_head) is replicated FULL on the host and built on no peer
    #: (``formhp_heads``, the Form B layout); False = the counterfactual even N-way vocab split, kept so the plan can
    #: print what the host-only choice costs the host and frees on the peers.
    host_only_heads: bool = True
    #: GiB of vocabulary (embed + head, at ``head_precision``) the host / each peer books under ``host_only_heads``.
    heads_host_gib: float = 0.0
    heads_peer_gib: float = 0.0
    #: GiB the host's dense set books under ``dense_precision`` (formhp-fp8-1026; FORMHP-LOAD-LEDGER compares it, plus
    #: ``heads_host_gib``, with the parameters the host really holds).
    dense_post_gib: float = 0.0
    #: formhp-sharedhc-1030: the shared-expert + HC-mixer switch the plan was solved under, and the GiB its ``bf16`` keeps on
    #: the host above what ``dense_precision`` would hold for them (inside ``dense_post_gib``; 0 under ``follow`` / BF16 dense)
    shared_hc_precision: str = "bf16"
    shared_hc_keep_gib: float = 0.0
    #: formhp-layerslots-1026: expert-LAYERS each card's expert space buys (``floor(bytes / expert_layer_bytes)``) -- the byte
    #: capacity a per-layer layout (``formhp_layer_slots``) fills; ``slots`` x layers is the all-layer rounding of it.
    expert_layers: Tuple[int, ...] = ()
    #: formhp-expfmt-gguf-1030: the expert space of every card in BYTES (``floor(left GiB x 2**30)``) -- the capacity a per-layer
    #: layout with per-layer bytes (``geometry.layer_bytes``) fills; ``expert_layers`` is the same space in largest-layer units
    expert_bytes: Tuple[int, ...] = ()
    #: formhp-vramledger-1029: every card's fixed terms (GiB, by name) as the solver subtracted them -- the VRAM ledger books
    #: exactly these (``formhp_vram_ledger.entries_for_card``)
    card_terms: Tuple[Mapping[str, float], ...] = ()
    #: formhp-vramledger-1029: the per-card extra posts the solve was given (``card_extra_terms``), kept for a re-solve
    card_extra_terms: Tuple[Mapping[str, float], ...] = ()
    #: formhp-planfmt-1031: host-RAM ledger bytes the boot counted from the real placement and the format's own CPU rows
    #: (``formhp_construct._ledger_bytes_of``): ``(key, bytes)`` pairs, keys ``cold`` (the CPU tier's experts), ``host_copies`` (the
    #: CPU copies of the host card's slot experts), ``peer_arena`` (the peers' expert arenas as a process maps them, formats whose
    #: arena is not born in place), ``ple_table`` (the checkpoint's own PLE table). Empty = the all-layer rounding of the slot
    #: price (:attr:`FormHPExpertGeometry.slot_bytes`) -- every plan of a format that prices every layer alike and whose CPU rows
    #: are its payload (NVFP4) is byte-equal to the one before this field.
    ledger_bytes: Tuple[Tuple[str, int], ...] = ()

    def ledger_bytes_of(self, key: str) -> Optional[int]:
        for k, v in self.ledger_bytes:
            if k == key:
                return int(v)
        return None

    @property
    def residency_total(self) -> int:
        return sum(self.slots)

    @property
    def cold_slots(self) -> int:
        return max(0, self.geometry.num_experts - self.residency_total)

    @property
    def cold_gib(self) -> float:
        cb = self.ledger_bytes_of("cold")  # formhp-planfmt-1031: the placement's own per-layer counts x the layers' CPU-row bytes
        if cb is not None:
            return cb / _GIB
        return self.cold_slots * self.geometry.slot_gib

    @property
    def resident_fraction(self) -> float:
        return self.residency_total / self.geometry.num_experts

    def heads_layout_comparison(self) -> "Dict[str, object] | None":
        """The same cards / posts / geometry solved with the OTHER vocabulary layout (host-only <-> even N-way split):
        slots per card, and the GiB moved. None when the other layout is itself infeasible. A plan LINE, never a gate."""
        try:
            alt = solve_form_hp(
                self.cards, self.posts, self.geometry,
                FormHPLevers(kv_shrink_savings_gib=self.levers.kv_shrink_savings_gib),
                drafter=self.drafter, dense_precision=self.dense_precision, head_precision=self.head_precision,
                shared_hc_precision=self.shared_hc_precision, host_only_heads=not self.host_only_heads, card_extra_terms=self.card_extra_terms or None,
            )
        except FormHPInfeasible:
            return None
        return {"slots": alt.slots, "heads_host_gib": alt.heads_host_gib, "heads_peer_gib": alt.heads_peer_gib,
                "host_only_heads": alt.host_only_heads}

    def heads_line(self) -> str:
        n = len(self.cards)
        if self.host_only_heads:
            head = (f"heads: HOST-ONLY full vocab -- embed+head {self.heads_host_gib:.3f} GiB on rank 0 "
                    f"(head {self.head_precision}), 0 on the {n - 1} peer(s); the draft shares the host lm_head module "
                    f"(no copy; selector codebooks sit inside the drafter post)")
        else:
            head = (f"heads: EVEN {n}-way vocab split -- {self.heads_host_gib:.3f} GiB on every rank "
                    f"(counterfactual layout, not what Form B builds)")
        alt = self.heads_layout_comparison()
        if alt is None:
            return head
        other = "even %d-way split" % n if self.host_only_heads else "host-only"
        delta_host = self.heads_host_gib - float(alt["heads_host_gib"])
        host_slots = self.slots[0] - int(alt["slots"][0])
        peer_slots = [self.slots[i] - int(alt["slots"][i]) for i in range(1, n)]
        return (head + f"; vs the {other}: host {delta_host:+.3f} GiB = {host_slots:+d} slots "
                f"({self.slots[0]} vs {alt['slots'][0]}), peers {[f'{p:+d}' for p in peer_slots]} slots "
                f"({', '.join(str(a) for a in self.slots[1:])} vs {', '.join(str(a) for a in alt['slots'][1:])})")

    def report(self) -> str:
        lines = [
            f"Form B plan -- posts: {self.posts.source}; levers: {self.levers}",
            f"  config: drafter={self.drafter} (host post {self.drafter_post_gib:.3f} GiB), "
            f"dense_precision={self.dense_precision}, head_precision={self.head_precision}; "
            f"host dense post {self.dense_post_gib:.3f} GiB"
            + (f" (FP8 frees {self.posts.dense_gib - self.dense_post_gib:.3f} GiB, "
               + ("measured FP8 set" if self.posts.dense_fp8_savings_gib is not None else "spec: half the post")
               + ")" if self.dense_precision == "fp8" else "")
            + (f" (int8g32 frees {self.posts.dense_gib - self.dense_post_gib:.3f} GiB, 15/16 of the FP8 saving)"
               if self.dense_precision == "int8g32" else "")
            + (f"; shared experts + HC mixers {self.shared_hc_precision}"
               + (f" (BF16 keeps {self.shared_hc_keep_gib:.3f} GiB more on the host than {self.dense_precision})"
                  if self.shared_hc_keep_gib else "")),
            f"  geometry: {self.geometry.num_experts} experts x "
            f"{self.geometry.num_layers} layers, "
            f"{self.geometry.expert_layer_bytes / _MIB:.4f} MiB per expert-layer, "
            f"{self.geometry.slot_gib:.5f} GiB per slot"
            + ("" if self.geometry.uniform_bytes else
               f" (largest layer; the layers' own bytes {min(self.geometry.layer_bytes) / _MIB:.4f}..{max(self.geometry.layer_bytes) / _MIB:.4f} "
               f"MiB, {self.geometry.layers_sum_bytes / _GIB:.5f} GiB per slot summed -- the ledgers count the summed bytes)"),
        ]
        p = self.posts
        kv_cell = int(p.kv_bytes_per_token) + (int(p.kv_mtp_extra_bytes_per_token)
                                                if self.drafter == "mtp" and not _mtp_ring_stub(self.drafter) else 0)
        lines.append(
            f"  host posts: dense {self.dense_post_gib:.3f} + embed/head {self.heads_host_gib:.3f} + drafter "
            f"{self.drafter_post_gib:.3f} + kv {p.kv_gib_for(self.drafter):.3f} ({kv_cell} B/token x "
            f"{p.context_tokens} tokens, attention layers only"
            + (f"; STREAMED: the K/V live in pinned host RAM, + a resident ring of {int(p.kv_ring_bytes) / 2**30:.3f} GiB on the card, "
               "FORMHP-KVSTREAM" if p.kv_ring_bytes else "")
            + (f"; + {int(p.kv_top_booked_bytes) / 2**30:.3f} GiB up to the top stage booked at once (FORMHP-PLAN kv-top)"
               if int(p.kv_top_booked_bytes) else "")
            + f") + gdn/spec state {p.gdn_spec_state_gib:.3f} + runtime "
            f"{p.host_runtime_gib:.3f}"
            + (f" + hc mix transient {p.hc_mix_transient_gib:.3f}" if p.hc_mix_transient_gib else "")
            + (f" + allocator cache {p.allocator_cache_gib:.3f}" if p.allocator_cache_gib else "")
            + (f" + prefill graph pool {p.prefill_graph_pool_gib:.3f}" if p.prefill_graph_pool_gib else "")
            + (f" + ple conv transient {p.ple_conv_transient_gib:.3f}" if p.ple_conv_transient_gib else "")
            + (f" + vision {p.vision_gib:.3f} + vision encode transient {p.vision_transient_gib:.3f}"
               if any(c.role == "host" and c.carries_vision for c in self.cards) else "")
            + f" + corridor {p.corridor_gib:.2f}; peer posts: runtime {p.peer_runtime_gib:.3f} + "
            f"dispatch {p.dispatch_buffer_gib:.3f} + corridor {p.corridor_gib:.2f}"
        )
        for i, c in enumerate(self.cards):
            lines.append(
                f"  rank {c.rank} {c.name} [{c.role}{' +vision' if c.carries_vision else ''}] "
                f"budget {c.budget_gib:.2f} GiB = fixed {self.fixed_gib[i]:.2f} + "
                f"expert space {self.expert_gib[i]:.2f} -> {self.slots[i]} slots"
            )
        lines.append("  " + self.heads_line())
        items = host_runtime_items_gib(self.posts)
        booked = sum(items.values())
        lump = self.posts.host_runtime_gib
        lines.append(
            f"  host runtime {lump:.2f} GiB = named items {booked:.2f} ("
            + ", ".join(f"{k} {v:.3f}" for k, v in items.items())
            + f") + {self.posts.host_runtime_lump_note.split(' (')[0]} {lump - booked:.2f}"
            + (f" ({self.posts.host_runtime_lump_note.split(' (', 1)[1]}" if " (" in self.posts.host_runtime_lump_note
               else "")
            + f"; drafter post includes the draft window-pool KV {self.posts.dflash2_draft_kv_gib * 1024:.1f} MiB"
        )
        lines.append(
            f"  peer dispatch buffer {self.posts.dispatch_buffer_gib * 1024:.1f} MiB holds the BAR1 exchange region "
            f"{EXCHANGE_REGION_PEER_BYTES / _MIB:.2f} MiB"
        )
        lines.append(
            f"  RESIDENT {self.residency_total} of {self.geometry.num_experts} "
            f"({self.resident_fraction * 100:.1f} %); COLD {self.cold_slots} slots "
            f"= {self.cold_gib:.2f} GiB in host RAM"
        )
        ple_backend = ple_backend_of_this_process()
        ledger = host_ram_ledger(self, ple_gib=None, ple_backend=ple_backend)
        lines.append(
            "  host RAM ledger: "
            + ", ".join(f"{k}={v:.2f}" for k, v in ledger["items_gib"].items())
            + f" -> total {ledger['total_gib']:.2f} GiB of "
            f"{ledger['host_ram_gib']:.1f}"
            + ("  [OVER: warn only]" if ledger["over_host_ram"] else "")
            # formhp-hostram-1027: total = PEAK (elastic posts at their bound); at boot only the committed posts
            + f" (peak; at boot {ledger['boot_gib']:.2f} GiB -- elastic: host copies committed per demotion and returned "
            f"after FLLIPER_FORMHP_KV_RESERVE_RELEASE_S unused, the pinned cache up to its bound; standing: room_ram_copy = the "
            f"lend band's permanent copies, built from the first tick (FLLIPER_FORMHP_ROOM_RAM_COPY); ple backend "
            f"{ple_backend or 'unknown: spec post'}"
            + (f", its {ledger['reclaimable_gib']:.2f} GiB table stays in the page cache (reclaimable, not booked)"
               if ledger["reclaimable_gib"] else "") + ")"
            # formhp-hostram2-1027: the same posts by kernel class (each post in exactly one), peak and at boot -- what a
            # watcher sums from PDFLIP-MEM-RANK anon (all processes) / shmem (one copy) / file
            + " | by class: " + ", ".join(f"ledger_{c}_gib={ledger['by_class_gib'][c]:.2f}" for c in LEDGER_CLASSES)
            + " (peak), " + ", ".join(f"ledger_{c}_boot_gib={ledger['boot_by_class_gib'][c]:.2f}" for c in LEDGER_CLASSES)
            + " (at boot)"
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Host RAM ledger (section 2.4). A ledger, not a gate: the rule 06.10. says
# host RAM warns and never refuses, so this returns numbers plus a flag.
# --------------------------------------------------------------------------
#: formhp-hostram-1027: the PLE n-gram table of both NVFP4 checkpoints (spec post; measured 47.745)
PLE_TABLE_GIB = 47.68


def ple_resident_gib(backend: Optional[str], table_gib: float = PLE_TABLE_GIB) -> float:
    """Host RAM the PLE table holds that the kernel cannot take back (formhp-hostram-1026 742ae01a4, carried over: that
    commit never reached the line). ``checkpoint`` maps the checkpoint's own safetensors read-only -- the rows live in the
    page cache (reclaimable, never pinned, never anon; formb91 measured: the model's 125.91 GiB of safetensors had 9.70 GiB
    in the page cache, ``fincore``); ``pinned`` / ``file`` hold the table. None = unknown backend: the spec post."""
    b = (backend or "").strip().lower()
    if b == "checkpoint":
        return 0.0
    return float(table_gib)


def ple_backend_of_this_process(argv: Optional[Sequence[str]] = None) -> Optional[str]:
    """``--ple-offload-backend`` of this process: the global server args (rank processes), else this process's argv (the
    launcher passes the server flags through), else None. Never raises."""
    try:
        from flliper.srt.runtime_context import get_server_args

        sa = get_server_args()
        if sa is not None and getattr(sa, "ple_offload_embedding", None) is not False:
            b = str(getattr(sa, "ple_offload_backend", "") or "")
            if b:
                return b
    except Exception:  # noqa: BLE001 -- no server args in this process (launcher, tests)
        pass
    import sys

    av = list(sys.argv if argv is None else argv)
    for i, a in enumerate(av):
        if a == "--ple-offload-backend" and i + 1 < len(av):
            return str(av[i + 1])
        if a.startswith("--ple-offload-backend="):
            return a.split("=", 1)[1]
        if "--ple-offload-backend " in str(a):  # a profile's --extra-d '...' string arrives as ONE argv element
            rest = str(a).split("--ple-offload-backend ", 1)[1].split()
            if rest:
                return rest[0]
    return None


def host_mem_total_gib(path: str = "/proc/meminfo") -> float:
    """MemTotal of this host in GiB (0.0 when unreadable -- the ledger then reports, it never refuses: host-RAM rule 06.10.)."""
    try:
        with open(path) as fh:
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def _plan_ledger_bytes(plan: Any, key: str) -> Optional[int]:
    """``FormHPPlan.ledger_bytes_of`` for any plan-shaped object (a stub without the field = nothing counted: the all-layer rounding)."""
    for k, v in getattr(plan, "ledger_bytes", ()) or ():
        if k == key:
            return int(v)
    return None


#: formhp-hostram2-1102: the L2 arenas MAPPED in this process (path -> bytes), filled by HiCacheFile._arena_for at each arena it creates
_L2_ARENAS: Dict[str, int] = {}


def note_l2_arena(path: str, nbytes: int) -> float:
    """formhp-hostram2-1102: an L2 arena was mapped (/dev/shm, shared): book its real size. The plan prints the ledger BEFORE the
    arenas exist and booked a fixed 8.00 GiB (FLLIPER_HICACHE_ARENA_GIB's default, the KV arena alone) while the boot maps the KV,
    the QSA-indexer and the Mamba arena (boot 225624: 12.21 + 0.78 + 6.89 = 19.88 GiB). Returns the measured total in GiB and names
    it next to the planned value -- a ledger, never a gate (host RAM warns, never refuses)."""
    _L2_ARENAS[str(path)] = int(nbytes)
    try:  # formhp-hostkonto-1111: the host sub-account books the same bytes the plan ledger carries (pure booking, no giver)
        from flliper.srt import formhp_host_konto as _hk

        if _hk.enabled():
            _hk.konto().set_post("l2_arena:" + os.path.basename(str(path)), int(nbytes),
                                 "arena mapped (file size, resident part follows)")
    except Exception:  # noqa: BLE001 -- a ledger, never the arena
        pass
    tot = sum(_L2_ARENAS.values()) / 2**30
    try:
        logger.info("FORMHP-HOSTRAM-LEDGER L2 arena %s %.2f GiB mapped -> hicache_l2_gib measured %.2f GiB over %d arena(s) "
                    "(planned before the bind: %.2f GiB = the KV arena alone)", os.path.basename(str(path)), int(nbytes) / 2**30, tot,
                    len(_L2_ARENAS), _planned_kv_arena_gib())
    except Exception:  # noqa: BLE001 -- a log line
        pass
    return tot


def _planned_kv_arena_gib() -> float:
    try:
        return float(os.environ.get("FLLIPER_HICACHE_ARENA_GIB", "8") or 8)
    except ValueError:
        return 8.0


#: The pinned posts of the HiCache host pools (formb91 TP0: pin_posts_mib=4209.6), booked while the hierarchical cache is on.
HICACHE_PINNED_GIB = 4.11


def hicache_off() -> bool:
    """True when this server runs WITHOUT the hierarchical cache (``--enable-hierarchical-cache`` not given): no arena is mapped and no host pool is
    pinned, so the ledger books neither. Server args not up (launcher dry run, bare unit test) = False: the posts stay booked."""
    try:
        from flliper.srt.runtime_context import get_server_args

        return getattr(get_server_args(), "enable_hierarchical_cache", None) is False
    except Exception:  # noqa: BLE001 -- not readable: booked as before, the ledger never refuses
        return False


def l2_arena_gib() -> Tuple[float, str]:
    """(GiB, source) of the HiCache L2 arenas: the MEASURED sum of the mapped arenas, or before the bind the KV arena's own size
    (FLLIPER_HICACHE_ARENA_GIB, the same env HiCacheFile._arena_for sizes it from) -- the side and Mamba arenas are booked when mapped.
    0 when the server runs without the hierarchical cache (:func:`hicache_off`)."""
    if _L2_ARENAS:
        return sum(_L2_ARENAS.values()) / 2**30, "measured"
    if hicache_off():
        return 0.0, "off"
    return _planned_kv_arena_gib(), "planned(kv_arena_only)"


def kv_cache_elem_bytes(kv_cache_dtype: str, default: int = 2) -> int:
    """Bytes per K/V element of ``--kv-cache-dtype`` from the resolved torch dtype (review 84 (2b): the string test
    ``1 if 'fp8' in dtype else 2`` booked an int8 cache twice). 'auto' / unknown -> ``default`` (the model dtype's width)."""
    import torch

    name = str(kv_cache_dtype or "").strip().lower()
    table = {"fp8_e4m3": "float8_e4m3fn", "fp8": "float8_e4m3fn", "fp8_e5m2": "float8_e5m2", "int8": "int8",
             "bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16", "half": "float16",
             "float32": "float32", "fp32": "float32"}
    tname = table.get(name)
    if tname is None:
        return int(default)
    dt = getattr(torch, tname, None)
    return int(torch.empty(0, dtype=dt).element_size()) if dt is not None else int(default)


def _host_copy_staged_at_plan() -> bool:
    """nemochonk-1219 (k23): the pool build stages the K/V host copy ONLY when a stage form exists (``formhp_kvstream._host_copy_alloc``,
    A-B1: ``pdflip.d_seat_vram.stage_form()`` names one; else the copy is pinned WHOLE). At plan time the Form B host's role may not be
    published yet (``formhp_kv_elastic.host_process``), so the plan reads the env half of the same rule: the K/V ladder armed
    (``formhp_kv_elastic.armed``: Form B on group D) or a D-seat stage form. Mistral Large 5 (Form B without a pdflip group, boot ks1
    20.12.) planned "kv_stream_gib=0.02" (the 4096-token boot stage at 1 byte) against the "1.13 GiB for 147457 rows" it pinned."""
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        if _ke.armed():
            return True
        from flliper.srt.pdflip import d_seat_vram as _dv

        return _dv.stage_form() is not None
    except Exception:  # noqa: BLE001 -- no form readable: the whole copy (the safe direction of a ledger)
        return False


def kv_stream_host_gib(kv_bytes: int = 1) -> float:
    """GiB of pinned host RAM the FORMHP-KVSTREAM host copy holds for THIS boot: ``attn_layers`` x (K + V) x ``max_total_tokens + page_size`` rows.

    Formed from the same product ``formhp_kvstream.on_line`` prints at build time, from inputs the ledger already has: the boot geometry
    (``formhp_model_geometry.boot_geometry``: attn_layers, kv_heads, head_dim) and the pool depth in the server args. Verified against the boot's own
    line -- ``boot_weg2_dkrnfnvfp4bbar1sw311021758_..._175900.D.log`` line 819 logs "12.00 GiB for 1048640 rows x 12 layers" and this function
    computes 12 x 2 x 512 B x (1048576 + 64) / 2**30 = 12.00 GiB.

    0.0 (= nothing booked) when the stream is switched off, when the geometry is the named SEED rather than a read checkpoint, or when the server
    args are not up (launcher dry run, bare unit test) -- the same "report, never refuse" shape the rest of the ledger uses."""
    try:
        from flliper.srt import formhp_kvstream as _ks

        if not _ks.wanted():
            return 0.0
        from flliper.srt import formhp_model_geometry as _fmg
        from flliper.srt.runtime_context import get_server_args

        geo = _fmg.boot_geometry()
        if geo.kind != "geometry":
            return 0.0
        sa = get_server_args()
        mtt = int(getattr(sa, "max_total_tokens", 0) or 0)
        if mtt <= 0:
            # review 84 (2a): without --max-total-tokens the pool depth is decided later (the KV budget at build time) -- named,
            # not booked as a silent 0 (NF boots set it: server_args max_total_tokens=1048576 in boot 213410 / 225624)
            logger.warning("FORMHP-HOSTRAM-LEDGER kv_stream_gib: --max-total-tokens unset, the streamed K/V host copy is not "
                           "booked at plan time (its bytes appear in the FORMHP-KVSTREAM ON line when the pool is built)")
            return 0.0
        rows = mtt + int(getattr(sa, "page_size", 0) or 0)
        try:  # formhp-hostram-1111: the staged host copy (formhp_hostkv) stands only for the BOOT rows at boot --
            # the boot stage + two pages, not the whole pool (hf6a mispost: 24.75 GiB booked, ~0.41 M used)
            from flliper.srt import formhp_hostkv as _hkv

            if _hkv.staged_on() and _host_copy_staged_at_plan():
                from flliper.srt import formhp_kv_elastic as _ke

                rows = min(rows, int(_ke.boot_tokens()) + 2 * max(1, int(getattr(sa, "page_size", 0) or 0)))
        except Exception:  # noqa: BLE001 -- unstaged or no elastic: the full copy is booked, like before
            pass
        kb = int(kv_bytes)
        dtype = str(getattr(sa, "kv_cache_dtype", "") or "").lower()
        if dtype:
            # nemochonk-1219 (k23): 'auto' stores the K/V in the MODEL dtype (kv_cache_elem_bytes' own default) -- the geometry's activation
            # width, not the fp8 byte of the NF boots (Mistral Large 5, --kv-cache-dtype auto, bf16 rows: the plan booked half the bytes)
            kb = kv_cache_elem_bytes(dtype, int(getattr(geo, "act_bytes", 0) or 0) or kb)
        row_k = int(geo.kv_heads) * int(geo.head_dim) * kb
        from flliper.srt.mem_cache import sparse_mqa_kv_pool as _smqa

        if _smqa.served_kv_int8(dtype or None) and _smqa.kv_int8_fits(int(geo.kv_heads), int(geo.head_dim)):
            # nemochonk-1220 (k36): Mistral Large 5's K / V rows are formhp_kvint8's padded int8 rows (272 B at 1 x 256, not 512 B bf16) --
            # the row the pool streams (model_runner_kv_cache_mixin: the same predicate); 2 097 152 rows x 8 layers: 8.50 GiB instead of 16.00
            row_k = int(_smqa.kv_geometry(int(geo.kv_heads), int(geo.head_dim)).row_bytes)
        return _ks.host_copy_gib(geo.attn_layers, row_k, rows)
    except Exception:  # noqa: BLE001 -- nothing measurable: the post stays unbooked, the ledger never refuses
        return 0.0


def statecache_host_gib(layers: int = 0, slots: int = 0, layer_slot_bytes: int = 0, hot_slots: int = 0,
                        granule: int = 0) -> float:
    """GiB of pinned host RAM the FORMHP-STATECACHE placement holds for this boot's GDN pool: the ids ABOVE the hot
    range (the seat track/donation slots + the anchor rows), backed by ``cuMemCreate`` HOST_NUMA behind the pool's own
    addresses -- driver pages, in no Rss/memcg counter, hence their own ledger class ``driver``.

    Derived path: the plan's own GDN post (``formhp_construct.get_process_boot`` -> ``gdn_post``, the same accessor
    ``formhp_gdn_state.host_pool_slots`` uses); its ``host_bytes`` prices the product already (one source, no second
    derivation). Explicit numbers (tests, dry runs) take the same product through ``formhp_statecache.plan_runs`` +
    ``split_bytes`` -- what the FORMHP-GDN post line names (boot 055626: "pinned host RAM 9.281 GiB
    for 88 snapshot/checkpoint ids ... x 108.00 MiB"; born line: "ids 8..95 in pinned host RAM (NUMA 0) 9504.0 MiB").
    0.0 = no placement (cache off, no GDN layers, boot state not up): nothing booked; a ledger that reports, never
    refuses."""
    try:
        if not int(layers):
            from flliper.srt.formhp_construct import get_process_boot

            got = get_process_boot()
            post = getattr(got[0], "gdn_post", None) if got else None
            return int(getattr(post, "host_bytes", 0) or 0) / _GIB if post is not None else 0.0
        from flliper.srt import formhp_statecache as _sc

        runs = _sc.plan_runs(int(layers), int(slots), int(layer_slot_bytes), int(hot_slots),
                             int(granule) if int(granule) else _sc.DEFAULT_GRANULE)
        return _sc.split_bytes(runs)[1] / _GIB
    except Exception:  # noqa: BLE001 -- nothing measurable: the post stays unbooked, the ledger never refuses
        return 0.0


#: formhp-lendnocpu-1108: the seat count the ledger's ``mailbox_gib`` was sized for (formhp-swapfast2-1027: the 5090 + two 3080s)
MAILBOX_DESIGN_SEATS = 2


def mailbox_per_seat_on() -> bool:
    """formhp-lendnocpu-1108 FLLIPER_FORMHP_MAILBOX_PER_SEAT (default on; 0 = the ledger's bytes split over every seat as before): the mailbox keeps the
    design's slots per seat and direction whatever the seat count (pinned host RAM grows with the seats)."""
    return os.environ.get("FLLIPER_FORMHP_MAILBOX_PER_SEAT", "1").strip().lower() not in ("0", "false", "off", "no", "")


def mailbox_ledger_gib(mailbox_gib: float, n_seats: int) -> float:
    """review lendnocpu-1108 F4: the mailbox's pinned host RAM the ledger books -- ``mailbox_gib`` per MAILBOX_DESIGN_SEATS seats when the mailbox keeps
    its slots per seat (``mailbox_per_seat_on``: the file grows with the seats), else ``mailbox_gib`` (the bytes split over the seats)."""
    if mailbox_per_seat_on() and int(n_seats) > MAILBOX_DESIGN_SEATS:
        return float(mailbox_gib) * int(n_seats) / MAILBOX_DESIGN_SEATS
    return float(mailbox_gib)


def host_ram_ledger(
    plan: FormHPPlan,
    ple_gib: float | None,
    host_ram_gib: Optional[float] = None,
    # formhp-absturz-1027: MEASURED (was 7.5): the processes' own anon at steady state -- formb69 (5ab17f691) TP0 5.74 GiB at
    # 240 s, formb71 (e25f02726) TP1 2.07 + TP2 2.07 + tokenizer 1.09 + detokenizer 1.02 GiB (PDFLIP-MEM-RANK anon_mib) = 12.0
    # formhp-hostram-1027 re-measured formb91 (7af1747e2a, smaps_rollup Pss_Anon, KV reserve excluded): TP0 5.81, TP1 2.02,
    # TP2 2.07, tokenizer/front 1.06, detokenizer 1.00 = 11.96 (+ launcher 0.84 outside the rank set)
    rank_processes_gib: float = 12.0,
    # the HiCache L2 host arena (/dev/shm/pdflip-arena-*): formb91 measured 6.81 GiB mapped / 6.57 resident (KV 5461 x 768 KiB
    # = 4.07 + mamba 45 x 56.1 MiB = 2.47 + 0.26) + the L3 index 0.13 at --hicache-size 4; a bound, not a measurement
    hicache_l2_gib: float | None = None,  # formhp-hostram2-1102: None = l2_arena_gib() (measured arenas, else the KV arena's env size)
    # formhp-chain-1026: 1.0 (was 0.5 = 48 slots per 3080 and direction at the NF model's 2.64 MiB per expert): Basalt
    # moves up to peer_adapt_swaps = 96 experts into each peer per round (generate.cpp:416,5762), and formb43 showed the
    # 48 slots as the job bound (gated mailbox 109595 refusals while the 5090 was saturated) -- 96 slots per peer and
    # direction (4 x 96 x 2.64 MiB). A ledger post (host RAM warns, never refuses).
    # formhp-swapfast2-1027 part 3b: 2.0 (~192 slots per 3080 and direction). formb94/97: every job after the 140k prefill
    # sat at the mailbox bound (peer<->cpu=192 = 96 DOWN + 96 UP per seat, moves=512-710, deferred 1200-3800), so ~3000
    # moves took 5-6 jobs, each with its own PREPARE/ack round trip, round gates and commit fixed cost. Shared pinned host
    # RAM (one file mapping for all three processes), no VRAM.
    mailbox_gib: float = 2.0,
    # formhp-absturz-1027: the CPU copies of the 5090's host-slot experts (standby rows at boot, or the LAZY RESERVE rows a
    # demotion commits -- both bounded by host slots x layers x expert-layer bytes). The OOM boots placed
    # 28.82 GiB in the CPU tier (FORMHP-CPU-PLACE standby=5057) against cold_experts 15.94: 12.9 GiB never booked. None =
    # derived from the plan; formb71: 'RESERVE rows=5154 virtual_gib=13.27'.
    # formhp-hostram-1027: with the lazy reserve (default) this is ELASTIC: 0 at boot, committed per demotion (formb91 peak
    # 7975 MiB), returned after FLLIPER_FORMHP_KV_RESERVE_RELEASE_S unused -- booked at its bound in the PEAK total only.
    host_copies_gib: float | None = None,
    # formhp-absturz-1027 FORMHP-PINCACHE: torch's pinned-host cache, released above this bound (counted as host shmem:
    # formb66 RssShmem rose by exactly pin_torch_held_mib's steps). ELASTIC (formb91 measured 1364 MiB held): bound in PEAK.
    pinned_cache_gib: float | None = None,
    # formhp-hostram-1027: NEVER BOOKED before -- the HiCache host pools registered as pinned posts (pinned_host_budget):
    # formb91 TP0 "Allocating 3.62 GB pinned host memory for MHATokenToKVPoolHost" (the drafter's KV, 353664 slots) + 0.47
    # mamba host + 0.27 qsa_indexer + 0.05 ArenaMHAHostPool = PDFLIP-MEM-RANK pin_posts_mib=4209.6
    # None = HICACHE_PINNED_GIB, or 0 when the server runs without the hierarchical cache (hicache_off)
    hicache_pinned_gib: float | None = None,
    # formhp-hostram-1027: NEVER BOOKED before -- the exchange window /dev/shm/formhp-xchg (formb91 smaps: 0.24 GiB, shared)
    exchange_gib: float = 0.24,
    # formhp-hostram-1102 (task 3): the streamed QSA K/V of the host rank -- PINNED host RAM, the pool's own buffers under FORMHP-KVSTREAM. Never
    # booked before: the plan prints this ledger at plan time, the pool (and the FORMHP-KVSTREAM ON line that names the bytes) comes ~40 s later,
    # and the copy sat in no ledger at all -- measured: boot 145213 printed ledger total 62.76 GiB while its container charged 75.78 GiB (read
    # from docker stats), boot 175900 printed 63.01 with the same stream size. None = derived
    # from the geometry and the server args (``kv_stream_host_gib``); 0.0 = nothing booked (stream switched off).
    kv_stream_gib: float | None = None,
    ple_backend: Optional[str] = None,
    # formhp-cpuswap-1026: the swap's ONE pinned staging ring (formhp_swap_cascade.pin_ring) -- HostSwapStore.stage, the card
    # -> CPU bulk rows and the pinned landing rows take their bytes from it; beyond it pageable (no pinned growth). 0.5 GiB =
    # ~190 experts of 2.77 MB in flight. A ledger post (host RAM warns, never refuses).
    swap_pin_ring_gib: float = 0.5,
    # formhp-lendcopy2-1030 FORMHP-ROOM-RAM-COPY: the lend band's PERMANENT CPU copies (formhp_room_copy) -- the share of the
    # host copies a chunk room of the lend ceiling would demote, held from the first tick on instead of committed per demotion.
    # A STANDING post cut out of the elastic host_copies bound (the peak total is unchanged, the boot total grows by it). None =
    # derived (formhp_room_copy.ledger_gib: FLLIPER_FORMHP_ROOM_RAM_COPY_MIB or the LEND_PCT share; 0 when switched off).
    # Named, never a refusal.
    room_ram_copy_gib: float | None = None,
    # formhp-scledger-1104: the FORMHP-STATECACHE placement's pinned host RAM (GDN pool ids above the hot range,
    # cuMemCreate HOST_NUMA driver pages). Never booked before: the boot NAMES it in the FORMHP-GDN post line (boot
    # 055626: "pinned host RAM 9.281 GiB for 88 snapshot/checkpoint ids") while the host ledger held none of it --
    # audit 1103 found exactly these bytes in the meminfo remainder. None = derived (``statecache_host_gib``: the
    # plan's GDN post ``host_bytes``); 0.0 = no placement, nothing booked.
    # A ledger post (host RAM warns, never refuses).
    gdn_statecache_host_gib: float | None = None,
    # formhp-ankerwalk-1104 (F1): the STATE-FINITE ring's pinned host RAM -- per mamba host pool a small ring of pinned
    # count buffers + events (cudaHostAlloc blocks, the same class the pinned posts are). None = derived
    # (``state_finite.ring_host_gib`` with the plan geometry's layer count); host RAM warns, never refuses.
    state_finite_ring_gib: float | None = None,
    # page-locked RAM the partner cards' processes keep for experts that make room for a long prompt (formhp_pd_room.Stock), at the most. None = derived
    # (formhp_pd_tools.stock_ledger_gib); 0.0 = none, which is so for every model whose experts do not stay on the cards for a prompt. Host RAM warns, never refuses.
    pd_stock_gib: float | None = None,
) -> Dict[str, object]:
    """The host-RAM side of the same subtraction (section 2.4).

    ``ple_gib=None`` means "by ``ple_backend``" (``checkpoint`` -> 0 resident, the table stays in the page cache, booked
    under ``reclaimable_gib``; unknown -> the spec post 47.68); a caller that read the checkpoint passes the measured value
    (both NVFP4 checkpoints measure 47.745). Cold-tier bytes come from the plan, so a lever that frees VRAM and grows the
    cold tier shows up here automatically.

    formhp-hostram-1027: ``total_gib`` is the PEAK the processes can hold at once (committed posts + the elastic posts at
    their bound); ``boot_gib`` is what is committed before the first demotion; ``reclaimable_gib`` (page cache) is never in
    a total. formb91 measured (smaps PSS sum over the container's processes, KV reserve 7.8 GiB committed): 48.06
    GiB, vs the old ledger's 103.60 (47.68 of it the PLE page cache). A ledger, not a gate: host RAM warns, never refuses."""
    if host_copies_gib is None:
        hb = _plan_ledger_bytes(plan, "host_copies")  # formhp-planfmt-1031: per-layer counts x the layers' CPU-row bytes
        if hb is not None:
            host_copies_gib = hb / 2**30
        else:
            g = plan.geometry
            host_copies_gib = (plan.slots[0] if plan.slots else 0) * g.num_layers * g.expert_layer_bytes / 2**30
    if room_ram_copy_gib is None:
        try:
            from flliper.srt import formhp_room_copy as _frc

            room_ram_copy_gib = _frc.ledger_gib(float(host_copies_gib))
        except Exception:  # noqa: BLE001 -- not derivable: no standing post (the bound stays elastic as before)
            room_ram_copy_gib = 0.0
    room_ram_copy_gib = min(max(0.0, float(room_ram_copy_gib)), max(0.0, float(host_copies_gib)))
    host_copies_gib = float(host_copies_gib) - room_ram_copy_gib
    if pinned_cache_gib is None:
        pinned_cache_gib = 6.0
        try:
            from flliper.srt.environ import envs

            pinned_cache_gib = max(0.0, float(envs.FLLIPER_FORMHP_PIN_CACHE_MAX_GIB.get()))
        except Exception:  # noqa: BLE001 -- env layer not up: the default bound
            pass
    reclaimable = 0.0
    if ple_gib is None:
        # formhp-planfmt-1031: the checkpoint's own PLE table (GGUF: ``per_layer_token_embd.weight`` read off the header), not the
        # NVFP4 exports' 47.68 GiB -- when the boot counted one
        tb = _plan_ledger_bytes(plan, "ple_table")
        table_gib = PLE_TABLE_GIB if tb is None else tb / 2**30
        ple_gib = ple_resident_gib(ple_backend, table_gib)
        if ple_gib == 0.0:
            reclaimable += table_gib
    items = {
        "ple_table_gib": ple_gib,
        "cold_experts_gib": plan.cold_gib,
        "host_copies_gib": host_copies_gib,
        "rank_processes_gib": rank_processes_gib,
        "hicache_l2_gib": float(hicache_l2_gib if hicache_l2_gib is not None else l2_arena_gib()[0]),
        # review lendnocpu-1108 F4: per seat (the file of 4 seats holds 2 x the design's bytes) -- the partner seats are the plan's cards beside the host
        "mailbox_gib": mailbox_ledger_gib(mailbox_gib, max(0, len(getattr(plan, "cards", ()) or ()) - 1)),
        "pinned_cache_gib": pinned_cache_gib,
        "swap_pin_ring_gib": swap_pin_ring_gib,
    }
    if kv_stream_gib is None:
        kv_stream_gib = kv_stream_host_gib()
    if kv_stream_gib:
        # a STANDING post (not elastic): the pool's buffers are the host copy from the moment the pool is built
        items["kv_stream_gib"] = float(kv_stream_gib)
    if hicache_pinned_gib is None:
        hicache_pinned_gib = 0.0 if hicache_off() else HICACHE_PINNED_GIB
    if hicache_pinned_gib:
        items["hicache_pinned_gib"] = hicache_pinned_gib
    if exchange_gib:
        items["exchange_gib"] = exchange_gib
    if room_ram_copy_gib:
        items["room_ram_copy_gib"] = room_ram_copy_gib
    if gdn_statecache_host_gib is None:
        gdn_statecache_host_gib = statecache_host_gib()
    if gdn_statecache_host_gib:
        # formhp-scledger-1104: a STANDING post -- the VMM host range is mapped when the pool is born and stays
        items["gdn_statecache_host_gib"] = float(gdn_statecache_host_gib)
    if state_finite_ring_gib is None:
        try:
            from flliper.srt.mem_cache import state_finite as _sfin

            state_finite_ring_gib = _sfin.ring_host_gib(
                layers=int(getattr(plan.geometry, "num_layers", 0) or 0) or None)
        except Exception:  # noqa: BLE001 -- not derivable: the ring stays unbooked, the ledger never refuses
            state_finite_ring_gib = 0.0
    if state_finite_ring_gib:
        # formhp-ankerwalk-1104 (F1): a STANDING post -- the ring buffers are born with the pool and stay; small, named
        items["state_finite_ring_gib"] = float(state_finite_ring_gib)
    if pd_stock_gib is None:
        try:
            from flliper.srt.formhp_pd_tools import stock_ledger_gib

            pd_stock_gib = stock_ledger_gib(plan)
        except Exception:  # noqa: BLE001 -- not derivable: named by the cards' own lines, the ledger never refuses
            pd_stock_gib = 0.0
    if pd_stock_gib:
        items["pd_stock_gib"] = float(pd_stock_gib)
    pa = _plan_ledger_bytes(plan, "peer_arena")
    if pa:
        # formhp-planfmt-1031: a format whose peer arena was MEASURED as the process's RssAnon (ExpertFormat.peer_arena_rss_anon: GGUF)
        # -- formb218 (GGUF, 3d0d75bdb2):
        # TP1 anon 19.33 GiB / TP2 19.13 GiB at steady state = plan expert space 16.79 / 16.54 + 2.5 GiB base, against the ledger's
        # 2 x 2.0 -- the watcher's anon 48.9 GiB stood against the ledger's 19.0 (+29.9 unbooked). Booked like the measurement.
        items["peer_arena_gib"] = pa / 2**30
    elastic = {"host_copies_gib": host_copies_gib, "pinned_cache_gib": pinned_cache_gib}
    total = sum(items.values())
    if host_ram_gib is None:
        # formhp-planer-rig-1026: THIS host's RAM (MemTotal), not the 116 GiB of the project rig
        host_ram_gib = host_mem_total_gib()
    # formhp-hostram2-1027: every post in EXACTLY ONE kernel class, so a watcher compares like with like (formb94:
    # nf_formb_waechter_ext took "shmem = total - rank_processes" = 48.3 GiB against 26.3 measured, while anon 40.2 measured
    # stood against 12.0 -- the RESERVE rows (host_copies) are a PRIVATE ANONYMOUS mapping, i.e. RssAnon of TP0, not shmem).
    classes = {k: ledger_class(k, ple_backend) for k in items}
    by_class = {c: 0.0 for c in LEDGER_CLASSES}
    boot_by_class = {c: 0.0 for c in LEDGER_CLASSES}
    for k, v in items.items():
        by_class[classes[k]] += v
        if k not in elastic:
            boot_by_class[classes[k]] += v
    return {
        "items_gib": items,
        "total_gib": total,
        "boot_gib": total - sum(elastic.values()),
        "elastic_gib": elastic,
        "classes": classes,
        "by_class_gib": by_class,
        "boot_by_class_gib": boot_by_class,
        "reclaimable_gib": reclaimable,
        "ple_backend": ple_backend,
        "host_ram_gib": host_ram_gib,
        "over_host_ram": total > host_ram_gib,
    }


#: formhp-hostram2-1027: the kernel's three resident classes (/proc/<pid>/status RssAnon / RssShmem / RssFile), plus
#: formhp-scledger-1104's fourth: ``driver`` -- pages the DRIVER holds for the process (cuMemCreate HOST_NUMA VMM);
#: audit 1103 measured them in NONE of the meminfo/memcg counters, so a watcher must not fold them into anon/shmem/file
#: (it would hide real growth up to their size); they show in the report line as ledger_driver_gib / *_boot_gib and the
#: watcher takes them out of the total span (see nf_formb_waechter_ext.py).
LEDGER_CLASSES = ("anon", "shmem", "file", "driver")
#: Which class each ledger post's pages are counted in (measured formb91 smaps + formb94 FORMHP-HOSTMEM):
#: * anon  -- the processes' own heap/runtime (rank_processes) and the KV elastic RESERVE rows (host_copies: ``mmap(-1,
#:   MAP_PRIVATE | MAP_ANONYMOUS)``, page-locked by cudaHostRegister but still RssAnon of TP0);
#: * shmem -- the CPU tier memfd (cold_experts; ONE copy mapped by TP0/TP1/TP2), the HiCache L2 arena in /dev/shm, the swap
#:   mailbox and the exchange window (shared files), and every cudaHostAlloc block (torch's pinned cache, the HiCache pinned
#:   posts: the driver maps /dev/zero shared -- formb66 RssShmem rose by exactly pin_torch_held_mib's steps);
#: * file  -- the PLE table on the checkpoint backend (the safetensors mapped read-only: page cache, 0 booked).
_LEDGER_CLASS = {
    "rank_processes_gib": "anon",
    "peer_arena_gib": "anon",  # formhp-planfmt-1031: the peers' not-born-in-place arenas as the process maps them (formb218 RssAnon)
    "host_copies_gib": "anon",
    "pd_stock_gib": "anon",  # page-locked private mappings of the partner cards' processes
    "room_ram_copy_gib": "anon",  # formhp-lendcopy2-1030: the RESERVE rows' permanent band copies (same private anon mapping)
    "cold_experts_gib": "shmem",
    "hicache_l2_gib": "shmem",
    "mailbox_gib": "shmem",
    "pinned_cache_gib": "shmem",
    "hicache_pinned_gib": "shmem",
    "exchange_gib": "shmem",
    "swap_pin_ring_gib": "shmem",  # formhp-cpuswap-1026: the swap staging ring, page-locked once (cudaHostAlloc)
    # formhp-hostram-1102: the streamed K/V host copy -- cudaHostAlloc through the stream's own allocator
    # (formhp_kvstream.alloc_pinned -> formhp_kvs_host_alloc), so it is the same class the pinned posts are: the driver
    # maps it shared and it shows in smaps as anon-shared, NOT in RssAnon. Measured boot 175900, line 1874 (HOST-SHMEM
    # rank0): anon-shared=20.09 GiB/n=60 over 60 mappings with one 16.8 GiB mapping in it, while PDFLIP-MEM-RANK TP0
    # (line ~730) counts rss 69.5 GiB = anon 18.0 + shmem 49.8 -- the shared CPU-tier and arena mappings of ALL THREE
    # ranks land in every rank's RSS, which is why per-rank RSS sums overshoot the container charge.
    "kv_stream_gib": "shmem",
    # formhp-scledger-1104: the STATECACHE VMM range -- cuMemCreate HOST_NUMA driver pages mapped into the HOST rank's
    # own virtual range (the peers hold zero-byte pools). Neither a /dev/shm file nor a cudaHostAlloc /dev/zero block,
    # and no Rss/memcg counter holds them (audit 1103: the bytes sat in the meminfo remainder). Their own class, so the
    # anon/shmem/file comparisons stay like-for-like; the numbers come from the GDN post's host_bytes.
    "gdn_statecache_host_gib": "driver",
    # formhp-ankerwalk-1104: the STATE-FINITE ring -- cudaHostAlloc blocks (torch pinned), the same shared-mapped class
    # the other pinned posts show in (formb66 RssShmem steps).
    "state_finite_ring_gib": "shmem",
}


def ledger_class(key: str, ple_backend: Optional[str] = None) -> str:
    """The kernel class of one ledger post (``LEDGER_CLASSES``). The PLE table (--ple-offload-backend): ``checkpoint`` and
    ``file`` = file (a read-only / sparse file mapping: page cache), ``pinned`` and unknown = shmem (cudaHostAlloc)."""
    if key == "ple_table_gib":
        b = (ple_backend or "").strip().lower()
        if b in ("checkpoint", "file"):
            return "file"
        return "shmem"
    return _LEDGER_CLASS.get(key, "anon")


# --------------------------------------------------------------------------
# The solve
# --------------------------------------------------------------------------
def solve_form_hp(
    cards: Sequence[FormHPCard],
    posts: FormHPPosts,
    geometry: FormHPExpertGeometry,
    levers: FormHPLevers = FormHPLevers(),
    *,
    drafter: str = "dflash2",
    dense_precision: str = "bf16",
    head_precision: str = "bf16",
    shared_hc_precision: str = "bf16",
    host_only_heads: bool = True,
    card_extra_terms: Optional[Sequence[Mapping[str, float]]] = None,
) -> FormHPPlan:
    """Resolve Form B on a concrete card set: resident expert slots per card,
    the cold-tier count and (via ``host_ram_ledger``) the host-RAM ledger.

    The DEFAULT configuration (formhp-densebf16-1030):
    ``drafter="dflash2"`` (the MTP head is then NOT VRAM-resident -- its GiB
    only enter when the caller asks ``drafter="mtp"``), ``dense_precision="bf16"`` and ``head_precision="bf16"``
    (the checkpoint's own precision: the full BF16 dense post and the full embed+head). The earlier C2
is the switch ``dense_precision="fp8"`` (online FP8 halves the BF16 dense post,
    section 2.3's "+3.43" lever at the section's 6.85 GiB post) and ``head_precision="fp8"`` (lm_head FP8 frees a
    quarter of embed+head -- the section's "+0.59" at its 2.37 GiB post); ``int8g32`` likewise (measurement only).

    The subtraction is section 2.3 and nothing else:
      host: budget - dense - embed/head - drafter - KV - GDN/spec state
            - runtime [- vision] - corridor
      peer: budget - runtime - dispatch buffer [- vision] - corridor
    (``[- vision]`` on the one card that ``carries_vision``: the host in the
    boot plan since formhp-vision-1026, peer2 in the section 2.2 spec.)
    What is left buys slots of ``geometry.slot_gib`` (floor -- a half slot is
    not a slot). Slots below ``num_experts`` leave the difference as the COLD
    tier in host RAM; a negative leftover is a named refusal, and the
    corridor line is the one that tips it (WP1 "refusal when corridor < 0").

    ``host_only_heads`` (formhp-u-1025, default True = what Form B builds): embed_tokens + lm_head are replicated FULL on
    the host and on no peer -- the spec's ``embed+head`` post is the host's alone (the formulation of section 2.3, now a
    named plan line). False is the counterfactual even vocab split over every card (the layout the DFLASH solo worker
    was written for, and what formhp-q assumed): each card then books ``embed+head / N`` (host: ``vocab shard``
    on the peers too). Slots are floors of what is left either way; neither value is a runtime gate.
    """
    hosts = [c for c in cards if c.role == "host"]
    peers = [c for c in cards if c.role != "host"]
    if len(cards) < 2:
        raise FormHPCardSetInvalid(
            f"Form B needs one host and at least one expert peer, got "
            f"{len(cards)} card(s)."
        )
    if len(hosts) != 1:
        raise FormHPCardSetInvalid(
            f"Form B needs exactly one host card, got {len(hosts)} "
            f"({[c.name for c in hosts]})."
        )
    if len([c for c in cards if c.carries_vision]) > 1:
        raise FormHPCardSetInvalid(
            "more than one card carries_vision; the vision tower is built on "
            "exactly one card (boot plan: the host, formhp-vision-1026; "
            "section 2.2 spec: peer2)."
        )
    if geometry.num_experts <= 0 or geometry.num_layers <= 0 or geometry.expert_layer_bytes <= 0:
        raise FormHPGeometryInvalid(
            f"empty MoE geometry: {geometry.num_experts} experts, "
            f"{geometry.num_layers} layers, {geometry.expert_layer_bytes} B per expert-layer."
        )

    if drafter not in DRAFTERS:
        raise FormHPConfigInvalid(
            f"drafter={drafter!r} is not one of {DRAFTERS}"
        )
    if dense_precision not in PRECISIONS:
        raise FormHPConfigInvalid(
            f"dense_precision={dense_precision!r} is not one of {PRECISIONS}"
        )
    if head_precision not in PRECISIONS:
        raise FormHPConfigInvalid(
            f"head_precision={head_precision!r} is not one of {PRECISIONS}"
        )
    if shared_hc_precision not in SHARED_HC_PRECISIONS:
        raise FormHPConfigInvalid(
            f"shared_hc_precision={shared_hc_precision!r} is not one of {SHARED_HC_PRECISIONS}"
        )

    eff = levers.effective_posts(posts)

    # Resolve the configuration inputs to actual posts. The FP8 dense post is
    # the BF16 post halved (online FP8 stores 1 B per weight instead of 2;
    # scale overhead is inside the runtime post) -- section 2.3's "+3.43" at
    # its 6.85 GiB post is exactly this halving, stated as a delta. FP8 on
    # the head frees LM_HEAD_FP8_SAVINGS_GIB inside embed+head (validated to
    # fit that post). DFlash2 books its weights + draft KV; the MTP head is
    # booked ONLY under drafter="mtp".
    if drafter == "mtp":
        drafter_post_gib = eff.mtp_gib
    else:
        drafter_post_gib = eff.dflash2_gib + eff.dflash2_draft_kv_gib
    if dense_precision in ("fp8", "int8g32"):
        # formhp-fp8-1026: what the quantiser really frees when the checkpoint was read (the policy's FP8 set halved,
        # minus one fp32 scale per row); the spec's halving of the whole post otherwise. Never more than half.
        saving = eff.dense_gib / 2.0 if eff.dense_fp8_savings_gib is None else float(eff.dense_fp8_savings_gib)
        if not 0.0 <= saving <= eff.dense_gib / 2.0 + 1e-9:
            raise FormHPConfigInvalid(
                f"dense_fp8_savings_gib = {saving:.3f} GiB: FP8 frees at most half of the {eff.dense_gib:.2f} GiB "
                "dense post (1 B per weight instead of 2)"
            )
        shared_hc_keep_gib = 0.0
        if shared_hc_precision == "bf16":
            # formhp-sharedhc-1030 (shared experts + HC mixers BF16): their part of the saving is not taken
            shc = SPEC_SHARED_HC_FP8_SAVINGS_GIB if eff.shared_hc_fp8_savings_gib is None else float(eff.shared_hc_fp8_savings_gib)
            if shc < 0.0:
                raise FormHPConfigInvalid(f"shared_hc_fp8_savings_gib = {shc:.3f} GiB is negative")
            shared_hc_keep_gib = min(shc, saving)
            saving -= shared_hc_keep_gib
        if dense_precision == "int8g32":
            # formhp-int8g32-1030: 2 B of scale per 32 weights instead of 4 B per row (conservative, INT8G32_OF_FP8_SAVING)
            saving *= INT8G32_OF_FP8_SAVING
            shared_hc_keep_gib *= INT8G32_OF_FP8_SAVING
        dense_post_gib = eff.dense_gib - saving
    else:
        dense_post_gib = eff.dense_gib
        shared_hc_keep_gib = 0.0
    if head_precision == "int8g32":
        embed_head_post_gib = eff.embed_head_gib * INT8G32_EMBED_HEAD_KEEP
    elif head_precision == "fp8":
        # lm_head is HALF of embed_head_gib in this model family (embed_tokens
        # and lm_head share the 248320 x 2560 shape; the nvidia checkpoint
        # measures head BF16 1.184 GiB inside embed_head 2.367 GiB). Online
        # FP8 halves the head, so it frees a QUARTER of the post -- at the
        # spec's 2.37 GiB post that is 0.5925 GiB, section 2.3's "+0.59".
        embed_head_post_gib = eff.embed_head_gib * 0.75
    else:
        embed_head_post_gib = eff.embed_head_gib

    n_cards = len(cards)
    heads_host_gib = embed_head_post_gib if host_only_heads else embed_head_post_gib / n_cards
    heads_peer_gib = 0.0 if host_only_heads else embed_head_post_gib / n_cards
    host_fixed_terms = {
        "dense": dense_post_gib,
        "embed+head": heads_host_gib,
        f"drafter[{drafter}]": drafter_post_gib,
        "kv": eff.kv_gib_for(drafter),
        "gdn+spec": eff.gdn_spec_state_gib,
        "runtime": eff.host_runtime_gib,
        **({"allocator cache": eff.allocator_cache_gib} if eff.allocator_cache_gib else {}),
        # formhp-placeregress-1027: the prefill graph pool on top of the measured runtime lump (which predates it)
        **({"prefill graph pool": eff.prefill_graph_pool_gib} if eff.prefill_graph_pool_gib else {}),
    }
    if eff.hc_mix_transient_gib:
        # formhp-dense-1026 (formb22 OOM): the hyper-connection mix's block peak of a prefill chunk, booked next to the runtime post
        host_fixed_terms["hc mix transient"] = eff.hc_mix_transient_gib
    if eff.ple_conv_transient_gib:
        # formhp-dense-1026 (formb25 OOM): the PLE short conv's prefill transient, next to the hc mix's
        host_fixed_terms["ple conv transient"] = eff.ple_conv_transient_gib
    if float(getattr(eff, "exprec_host_gib", 0.0) or 0.0):
        # formhp-exprec-1029: the expert precision switch's own buffers on the host card
        host_fixed_terms["expert precision"] = eff.exprec_host_gib
    host_fixed_terms["corridor"] = eff.corridor_gib
    fixed: List[float] = []
    expert_gib: List[float] = []
    slots: List[int] = []
    expert_layers: List[int] = []
    expert_bytes: List[int] = []
    card_terms: List[Dict[str, float]] = []
    kv_savings = levers.kv_shrink_savings_gib
    extras = tuple(dict(x or {}) for x in (card_extra_terms or ()))
    if extras and len(extras) != len(cards):
        raise FormHPConfigInvalid(f"card_extra_terms has {len(extras)} entries for {len(cards)} cards")
    for ci, c in enumerate(cards):
        if c.role == "host":
            terms = dict(host_fixed_terms)
            terms["kv"] = terms["kv"] - kv_savings
            if c.carries_vision:
                # formhp-vision-1026: the tower runs on the host (unsharded, rank-local) -- booked before the corridor
                corridor = terms.pop("corridor")
                terms["vision"] = eff.vision_gib
                if eff.vision_transient_gib and eff.vision_gib > 0:
                    # formhp-slots-1026: the encode of the processor's largest image, on top of the runtime post
                    terms["vision encode transient"] = eff.vision_transient_gib
                terms["corridor"] = corridor
            if kv_savings and (kv_savings < 0 or kv_savings > posts.kv_gib_for(drafter) + 1e-12):
                raise FormHPLeverInvalid(
                    f"lever kv_shrink_savings_gib = {kv_savings:.2f} does not "
                    f"fit the kv post {posts.kv_gib_for(drafter):.2f} GiB"
                )
            exc = FormHPHostOverBudget
        else:
            terms = {
                "runtime": eff.peer_runtime_gib - (0.0 if c.cold_ring else min(eff.peer_cold_ring_gib + eff.peer_zc_steps_gib, eff.peer_runtime_gib)),
                "dispatch buffer": eff.dispatch_buffer_gib,
            }
            if int(c.rank) < 1 + PF2B_TP_PEERS:
                # formhp-pf2b-runner-1108: a TP peer opens the PF2b stage regions at construction (a V100 peer has its own windows)
                _pf2b = pf2b_regions_mib(False)
                if _pf2b:
                    terms["pf2b stage regions"] = _pf2b / 1024.0
            if heads_peer_gib:
                terms["vocab shard"] = heads_peer_gib
            if float(getattr(eff, "exprec_peer_gib", 0.0) or 0.0):
                terms["expert precision"] = eff.exprec_peer_gib   # formhp-exprec-1029
            if c.carries_vision:
                terms["vision"] = eff.vision_gib
                if eff.vision_transient_gib and eff.vision_gib > 0:
                    terms["vision encode transient"] = eff.vision_transient_gib
            terms["corridor"] = eff.corridor_gib
            exc = FormHPPeerOverBudget
        if extras:
            # formhp-vramledger-1029: the ledger's named posts of this card (host runtime side items, measured remainder),
            # booked before the corridor term (0 under the ledger); a negative remainder gives over-booked MiB back
            corridor = terms.pop("corridor")
            for k, v in extras[ci].items():
                terms[k] = terms.get(k, 0.0) + float(v)
            terms["corridor"] = corridor
        f = sum(terms.values())
        left = c.budget_gib - f
        if left < 0.0:
            raise exc(
                f"rank {c.rank} ({c.name}, {c.role}): fixed posts "
                f"{f:.2f} GiB exceed its budget {c.budget_gib:.2f} GiB by "
                f"{-left:.2f} GiB -- the corridor line ({eff.corridor_gib:.2f} "
                f"GiB) is what pushes it below zero. Posts: "
                + ", ".join(f"{k} {v:.2f}" for k, v in terms.items())
                + "."
            )
        fixed.append(f)
        card_terms.append(dict(terms))
        expert_gib.append(left)
        _sc = max(1.0, float(getattr(c, "slot_scale", 1.0) or 1.0))   # nemochonk-1220: an sm70 card buys its slots at its own arena bytes
        slots.append(int(math.floor(left / (geometry.slot_gib * _sc))))
        expert_layers.append(max(0, int(math.floor(left * _GIB / (geometry.expert_layer_bytes * _sc)))))
        expert_bytes.append(max(0, int(math.floor(left * _GIB))))

    return FormHPPlan(
        cards=tuple(cards),
        posts=eff,
        geometry=geometry,
        fixed_gib=tuple(fixed),
        expert_gib=tuple(expert_gib),
        slots=tuple(slots),
        expert_layers=tuple(expert_layers),
        expert_bytes=tuple(expert_bytes),
        levers=levers,
        drafter=drafter,
        dense_precision=dense_precision,
        head_precision=head_precision,
        shared_hc_precision=shared_hc_precision,
        shared_hc_keep_gib=shared_hc_keep_gib,
        drafter_post_gib=drafter_post_gib,
        host_only_heads=host_only_heads,
        heads_host_gib=heads_host_gib,
        heads_peer_gib=heads_peer_gib,
        dense_post_gib=dense_post_gib,
        card_terms=tuple(card_terms),
        card_extra_terms=extras,
    )


# --------------------------------------------------------------------------
# The rig as Form B boots it (section 2.2): NVML-resolved ids are the caller's
# business; these are the three cards with their nameplate budgets.
# --------------------------------------------------------------------------
def RIG_CARDS_FORM_B() -> List[FormHPCard]:
    return [
        FormHPCard(0, "RTX 5090", 32607, role="host"),
        FormHPCard(1, "RTX 3080 a", 20480, role="peer", carries_vision=False),
        FormHPCard(2, "RTX 3080 b", 20480, role="peer", carries_vision=True),
    ]
