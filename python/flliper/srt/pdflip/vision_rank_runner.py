# SPDX-License-Identifier: Apache-2.0
"""The in-rank vision stage, WIRED: group P, PP0, before the admission.

Runs the model-neutral core (:mod:`flliper.srt.pdflip.vision_rank_stage`) for
every waiting request whose items carry pixels and no embeddings:

    tower on meta -> tail pages out of the free list -> parameters as views
    -> O_DIRECT read into the views -> encode (one image at a time)
    -> rows to the host -> views dropped, tail pages back, empty_cache

WHEN: after the wake RPC, as the first gated step
before an admission. :func:`vision_rank_pass` runs in
``Scheduler.get_new_batch_prefill`` on PP0 right before the admission call
and skips a dormant group itself, so the flip is finished before it starts
and it never touches the flip. It stages
in THE PASS that finds the images, all images waiting at that moment with
ONE tower load, before that pass's admission -- whether or not microbatches
are in flight. The tower takes free KV-tail pages (or free VRAM) that no
in-flight batch owns, and gives them back before the admission. PP0's last
forward may still run on ``forward_stream`` meanwhile: on the tail that costs
nothing, in free VRAM the stage first waits for it (``sync_ms`` in W102), so
the tower never stacks on that forward's workspace (27B review of H125e).

H125e (V1 dkrnfh91visbar1dauer09270822, #1004 SLOT DISAGREEMENT):
the stage used to wait for PP0 to DRAIN and held EVERY waiting request out
of the passes in between. Those passes ran on PP0 only -- it cycled its
in-flight slots to collect their outputs -- while PP1, drained earlier,
parked idle on the next slot. PP0 then admitted the held work two slots
later than the follower that received its row (P log: PP0 "#969N ADMIT
slot=0 fwd_ct=10", PP1 launching slot 1 fwd_ct=10). Row authority keeps the
followers' admissions equal to PP0's; it cannot keep the SLOT equal when PP0
defers admissible work across its own drain. So the stage never defers:
work that is admissible in a pass is admitted in that pass, as without
vision.

A stage that fails aborts its requests BY NAME through an AbortReq injected
at PP0's intake (the request origin): the list rides the chain, every PP rank
drops the same rids in the same pass, and the tokenizer answers with the
W-code. The rig is intact on every path out: the tail pages are returned and
the tower's memory is released before the verdict is logged.

The tokenizer process arms nothing any more: the Task #58 stage (own CUDA
context, band displacement, host-RAM post) is replaced by this one --
``vision_stage_boot.arm_transient_vision`` only hands the images on.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import gc
import logging
import os
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.planner.vision_stage_load import (
    attach_precomputed_embeddings,
    VisionStageLoadRefused,
    find_tower_shard,
    is_gguf_file,
    is_vision_weight,
    map_tower_param_name,
    tower_source_dir,
)
from flliper.srt.pdflip import rank_timing
from flliper.srt.pdflip import vision_rank_stage as vrs
from flliper.srt.pdflip import vision_verdict as _vv
from flliper.srt.pdflip.vision_stage_service import (
    VISION_ENV,
    VISION_GROUP,
    VISION_GROUP_ENV,
    VISION_TRANSIENT,
    W_ARM_REFUSED,
    W_ENCODE,
    W_LOAD,
    W_NO_ROOM,
    W_NOT_ARMED,
    W_STAGE_OK,
    W_TEARDOWN,
    W_TIMEOUT,
)

if TYPE_CHECKING:
    from flliper.srt.pdflip.vision_victim import EncodeAir

logger = logging.getLogger(__name__)

#: NVML reports per-process usage in allocation granules; a residue at or
#: below this is the granule, not a tower tensor (the smallest is 4 KiB, the
#: whole tower 0.86 GiB).
RESIDUE_TOLERANCE_BYTES = 2 * vrs.MIB

#: W110 (F10 Rest, 29.09.): a teardown residue the stage did NOT allocate --
#: a live block on a stream the stage never ran on (another thread of PP0:
#: HiCache, the PP transport, the async forward passes). Named, no verdict.
W_FOREIGN_RESIDUE = "W110b PdFlipVisionForeignResidue"


# ---------------------------------------------------------------------------
# arming (Scheduler.__init__, once)
# ---------------------------------------------------------------------------


def transient_p_boot(env: Optional[Dict[str, str]] = None) -> bool:
    """The launcher's two variables, read exactly like ``vision_mode``."""
    e = os.environ if env is None else env
    if (e.get(VISION_ENV, "") or "").strip() != VISION_TRANSIENT:
        return False
    group = (e.get(VISION_GROUP_ENV, "") or "").strip()
    return not group or group == VISION_GROUP


def arm_rank_stage(scheduler, env: Optional[Dict[str, str]] = None) -> bool:
    """Arm PP0 of a transient P group. Returns whether this rank runs the
    pass. An arming refusal still arms the PASS -- its job is then to abort
    every image by name (W112) instead of letting it reach ``_require_visual``
    -- and is logged once as W111."""
    if formhp_lease_boot(env):
        return arm_formhp_lease_stage(scheduler, env)
    if not transient_p_boot(env):
        return False
    ps = getattr(scheduler, "ps", None)
    if int(getattr(ps, "pp_rank", 0) or 0) != 0:
        return False
    refusal = ""
    tp = int(getattr(ps, "tp_size", 1) or 1)
    hf_config = getattr(getattr(scheduler, "model_config", None), "hf_config", None)
    if tp != 1:
        refusal = (f"PP0 runs tensor parallel {tp}; the tower is built unsharded on this "
                   "rank's own KV tail and would meet sharded linears")
    elif getattr(hf_config, "vision_config", None) is None:
        refusal = "the model config carries no vision_config"
    else:
        try:
            from flliper.srt.environ import envs

            if envs.FLLIPER_VIT_ENABLE_CUDA_GRAPH.get():
                refusal = ("FLLIPER_VIT_ENABLE_CUDA_GRAPH is set; captured ViT graphs keep "
                           "private pools past the stage's teardown")
        except Exception:  # noqa: BLE001 -- the env registry is optional here
            pass
    # H125 (NF): the SOURCE (disk | ram) and the PLACE (auto | kvtail | free),
    # resolved once. Unset = disk + auto, which on a wholly free KV tail is the
    # 27B stage byte for byte. A value the stage does not know is an arming
    # refusal, never a silent default.
    place, source_kind = vrs.PLACE_AUTO, vrs.SOURCE_DISK
    if not refusal:
        try:
            place = vrs.vision_place(env)
            source_kind = vrs.vision_source(env)
        except vrs.VisionRankStageRefused as exc:
            refusal = str(exc)
    scheduler._pdflip_vision_place = place
    scheduler._pdflip_vision_source = None
    # VISION-WEIGHTS (AP1 hook 1/4): the victim source of this rank and the
    # M0 arming line; a refusal arms the pass to abort images by name
    scheduler._pdflip_vision_victims = None
    if not refusal and place == vrs.PLACE_WEIGHTS:
        scheduler._pdflip_vision_victims, refusal = arm_victims(scheduler, env)
    if not refusal and source_kind == vrs.SOURCE_RAM:
        try:
            ram_dir = tower_dir(scheduler.server_args)
        except VisionStageLoadRefused as exc:  # a GGUF without a tower dir: no disk either
            refusal = str(exc)
        else:
            scheduler._pdflip_vision_source = arm_ram_source(ram_dir, env)
    scheduler._pdflip_vision_arm_refusal = refusal
    scheduler._pdflip_vision_origin_aborts = []
    scheduler._pdflip_vision_refused = set()
    scheduler._pdflip_vision_runs = 0
    _vv.arm(scheduler)  # H125f: PP0's half of the verdict gate (pp_size > 1)
    if refusal:
        logger.error("%s -- in-rank vision stage on PP0 NOT armed: %s. Image requests to "
                     "this group are aborted by name (%s); text is unaffected.",
                     W_ARM_REFUSED, refusal, W_NOT_ARMED)
    else:
        src = scheduler._pdflip_vision_source
        logger.info("%s ARMED in-rank: PP0 pid=%d, place=%s (tower on the KV tail%s), "
                    "source=%s (%s, bounce %dx%d MiB), before the admission after the wake",
                    W_STAGE_OK, os.getpid(), place,
                    " never; on victim weight memory, returned and checksummed after the encode"
                    if place == vrs.PLACE_WEIGHTS else
                    "" if place == vrs.PLACE_KVTAIL else
                    ", else in the card's free VRAM" if place == vrs.PLACE_AUTO else
                    " never; the card's free VRAM",
                    src.kind if src is not None else vrs.SOURCE_DISK,
                    f"tmpfs image {src.path}, buffered" if src is not None
                    else "checkpoint shard, O_DIRECT",
                    vrs.BOUNCE_COUNT, vrs.BOUNCE_BYTES // vrs.MIB)
    return True


# ---------------------------------------------------------------------------
# Form B: the leased tower on the host (formhp-vision-lease-1026)
# ---------------------------------------------------------------------------


def formhp_lease_boot(env: Optional[Dict[str, str]] = None) -> bool:
    """A ``--formhp`` process whose launcher published ``FLLIPER_FORMHP_VISION=lease`` (the Form B default)."""
    from flliper.srt.formhp_vision import formhp_vision_lease_active

    return formhp_vision_lease_active(env)


def arm_formhp_lease_stage(scheduler, env: Optional[Dict[str, str]] = None) -> bool:
    """Arm the in-rank stage on the Form B HOST with the leased tower: place ``weights`` always (the victims are the host
    tier's own expert rows, ``pdflip.vision_victim_formhp``), synchronous always (VISION-SYNC LAW), the tower unsharded
    (``build_tower_meta`` builds it with tp 1 on the Form B host). A peer never arms (it leaves the scheduler at the
    detach and holds no tower). A refusal still arms the PASS: every image is then aborted by name (W112) instead of
    reaching a model without a tower. The victim inventory needs the Form B construction; when it is not there yet the
    VICTIM-ARMED line follows after it (``formhp_lease_inventory_line``)."""
    from flliper.srt.formhp_vision import VISION_HOST, formhp_vision_role
    from flliper.srt.pdflip import vision_victim_formhp as vf

    if formhp_vision_role() != VISION_HOST:
        return False
    e = os.environ if env is None else env
    refusal = ""
    hf_config = getattr(getattr(scheduler, "model_config", None), "hf_config", None)
    if getattr(hf_config, "vision_config", None) is None:
        refusal = "the model config carries no vision_config"
    elif str(e.get(VISION_ASYNC_ENV, "") or "").strip().lower() in ("1", "true", "yes", "on"):
        refusal = (f"{VISION_ASYNC_ENV}=1: the Form B lease borrows host expert rows only inside one synchronous pass "
                   "before the admission (VISION-SYNC LAW)")
    else:
        try:
            from flliper.srt.environ import envs

            if envs.FLLIPER_VIT_ENABLE_CUDA_GRAPH.get():
                refusal = ("FLLIPER_VIT_ENABLE_CUDA_GRAPH is set; captured ViT graphs keep private pools past the "
                           "stage's teardown")
        except Exception:  # noqa: BLE001 -- the env registry is optional here
            pass
    source_kind = vrs.SOURCE_DISK
    if not refusal:
        try:
            source_kind = vrs.vision_source(env)
        except vrs.VisionRankStageRefused as exc:
            refusal = str(exc)
    tower_mib, shard = 0.0, ""
    ck = None
    fam = QWEN_TOWER
    if not refusal:
        try:
            fam = tower_family(hf_config)
            shard = fam.find_shard(tower_dir(scheduler.server_args))
            ck = vrs.checkpoint_tensors(shard, fam.is_weight)
            tower_mib = sum(c.nbytes for c in ck) / vrs.MIB
            if not ck:
                refusal = f"no vision tensor in the tower shard {shard}"
        except Exception as exc:  # noqa: BLE001 -- a named arming refusal, never a dead boot
            refusal = f"the tower cannot be read from the checkpoint: {type(exc).__name__}: {exc}"
    scheduler._formhp_vision_lease = True
    scheduler._pdflip_vision_place = vrs.PLACE_WEIGHTS
    scheduler._pdflip_vision_source = None
    scheduler._pdflip_vision_victims = None if refusal else vf.build_source(scheduler)
    if not str(e.get(vrs.SOURCE_ENV, "") or "").strip():
        source_kind = fam.source
    if not refusal and source_kind == vrs.SOURCE_RAM:
        scheduler._pdflip_vision_source = arm_ram_source(tower_dir(scheduler.server_args), env, family=fam)
    scheduler._pdflip_vision_arm_refusal = refusal
    scheduler._pdflip_vision_origin_aborts = []
    scheduler._pdflip_vision_refused = set()
    scheduler._pdflip_vision_runs = 0
    scheduler._formhp_vision_family = fam
    scheduler._formhp_vision_lease_ckpt = ck
    scheduler._formhp_vision_lease_inventory_said = False
    _vv.arm(scheduler)
    if refusal:
        logger.error("%s -- %s ARMED-REFUSED on the Form B host: %s. Image requests are aborted by name (%s); text is "
                     "unaffected.", W_ARM_REFUSED, vf.W_LEASE, refusal, W_NOT_ARMED)
        return True
    logger.info("%s ARMED host pid=%d: the vision tower is NOT resident -- per image request the host borrows rows of its "
                "own resident expert arena (victim=%s, w13/w2 of the host tier; layers of an in-flight swap job are never "
                "lent), reads the tower (%d tensors %.1f MiB, unsharded TP=1) from %s (source=%s), encodes, restores the "
                "rows from a host-RAM image and checksums them (mismatch = W110c, fatal); synchronous, before the "
                "admission, after the last forward | tower family %s", vf.W_LEASE, os.getpid(), vf.KIND_FORMHP_HOST, len(ck),
                tower_mib, shard, source_kind, fam.name)
    formhp_lease_inventory_line(scheduler)
    return True


def formhp_lease_inventory_line(scheduler) -> bool:
    """The M0 VICTIM-ARMED line of the Form B lease (inventory + the plan the stage WILL make), once, as soon as the host
    arenas exist. A plan that cannot hold the tower becomes the arming refusal (images aborted by name). Returns whether
    the line was written (False = the construction is not there yet, retried by the caller later)."""
    from flliper.srt.pdflip import vision_victim as vv

    if not getattr(scheduler, "_formhp_vision_lease", False) or getattr(scheduler, "_formhp_vision_lease_inventory_said",
                                                                        True):
        return False
    source = getattr(scheduler, "_pdflip_vision_victims", None)
    ck = getattr(scheduler, "_formhp_vision_lease_ckpt", None)
    if source is None or not ck:
        return False
    from flliper.srt.pdflip import vision_victim_formhp as vf

    try:
        source.inventory()
        deferred = False
    except vv.VisionVictimPlanRefused:
        deferred = True  # the source names "not constructed" this way; the line comes with the first inventory
    if deferred:
        logger.info("%s inventory deferred: the Form B host tier is constructed after the scheduler (the VICTIM-ARMED line "
                    "follows the construction)", vf.W_LEASE)
        return False
    scheduler._formhp_vision_lease_inventory_said = True
    try:
        line, why = vv.arming_line(source, ck, getattr(scheduler, "_formhp_vision_family", QWEN_TOWER).param_name)
    except Exception as exc:  # noqa: BLE001
        line, why = f"{vv.W_VICTIM_ARMED} victim={source.kind} plan=UNREAD", f"{type(exc).__name__}: {exc}"
    if why:
        scheduler._pdflip_vision_arm_refusal = why
        scheduler._pdflip_vision_victims = None
        logger.error("%s -- %s", line, why)
    else:
        logger.info("%s", line)
    return True


def tower_dir(server_args) -> str:
    """VISION-GGUF: the directory the tower is read from -- ``--model``, or
    for a ``.gguf`` file ``--tokenizer-path`` (``tower_source_dir``; raises
    ``VisionStageLoadRefused`` when that holds no sharded checkpoint).
    ``tokenizer_path`` is read only for a GGUF model."""
    model = str(server_args.model_path)
    if not is_gguf_file(model):
        return model
    return tower_source_dir(model_path=model, tokenizer_path=str(server_args.tokenizer_path or ""))


def arm_victims(scheduler, env: Optional[Dict[str, str]] = None) -> Tuple[Optional[Any], str]:
    """VISION-WEIGHTS: (victim source, refusal). The VISION-SYNC LAW
     holds for this place without exception -- the stage borrows
    weights only inside one synchronous pass, so an explicit
    ``FLLIPER_PDFLIP_VISION_ASYNC`` on is refused by name here."""
    from flliper.srt.pdflip import vision_victim as vv

    e = os.environ if env is None else env
    if str(e.get(VISION_ASYNC_ENV, "") or "").strip().lower() in ("1", "true", "yes", "on"):
        return None, (f"{VISION_ASYNC_ENV}=1 with place=weights: the victims are borrowed only inside "
                      "one synchronous pass before the admission (VISION-SYNC LAW)")
    try:
        source = vv.resolve_source(scheduler)
        shard = find_tower_shard(tower_dir(scheduler.server_args))
        line, why = vv.arming_line(source, vrs.checkpoint_tensors(shard, is_vision_weight), _tower_name)
    except Exception as exc:  # noqa: BLE001 -- a named arming refusal, never a dead boot
        return None, f"{vv.W_VICTIM_PLAN_REFUSED}: {type(exc).__name__}: {exc}"
    (logger.error if why else logger.info)("%s%s", line, f" -- {why}" if why else "")
    return (None if why else source), why


def arm_ram_source(model_dir: str, env: Optional[Dict[str, str]] = None,
                   clock: Callable[[], float] = time.perf_counter,
                   family: Optional["TowerFamily"] = None) -> Optional[vrs.TowerSource]:
    """Stage the tower's extent into a tmpfs image, once per boot (H125,
    ``FLLIPER_PDFLIP_VISION_SOURCE=ram``). Returns the source, or None when the
    staging is refused -- then the stage reads from DISK and says so by name
    (W111); an image request is never refused for its source.

    The host-RAM price is printed here, where it is paid: the image lives in
    shmem, charged to this rank's memory cgroup (``memory.current``), until
    the rank exits (atexit removes it) -- a killed rank leaves it behind, and
    the next boot REUSES it (same shard, size, mtime) instead of writing a
    second copy."""
    t0 = clock()
    fam = family if family is not None else QWEN_TOWER
    try:
        shard = fam.find_shard(model_dir)
        tensors = vrs.checkpoint_tensors(shard, fam.is_weight)
        if fam.source == vrs.SOURCE_RAM:
            src = vrs.tower_in_memory(shard, tensors)
            logger.info("%s SOURCE=ram host_mib=%.1f in memory of this process that is held by nobody (not registered with a card, not locked: it may be swapped out, the next image then waits "
                        "until it is back) in %.0f ms", W_STAGE_OK, src.host_bytes / vrs.MIB, (clock() - t0) * 1e3)
            return src
        src = vrs.stage_tower_to_ram(shard, tensors, vrs.ram_dir(env))
    except Exception as exc:  # noqa: BLE001 -- named, then the disk reads
        logger.error("%s RAM source for the transient tower REFUSED (%s: %s) -- the stage "
                     "reads from DISK (O_DIRECT) instead", W_ARM_REFUSED, type(exc).__name__, exc)
        return None
    e = os.environ if env is None else env
    if (e.get("FLLIPER_PDFLIP_VISION_RAM_KEEP", "") or "").strip() not in ("1", "true", "yes", "on"):
        atexit.register(vrs.remove_ram_image, src)
    logger.info("%s SOURCE=ram image=%s host_mib=%.1f (tmpfs/shmem, charged to memory.current "
                "for the life of this rank) %s in %.0f ms",
                W_STAGE_OK, src.path, src.host_bytes / vrs.MIB,
                "REUSED" if src.reused else "staged", (clock() - t0) * 1e3)
    return src


# ---------------------------------------------------------------------------
# what is pending
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# S66c EMB-CACHE: an image P encoded once is not encoded again
# ---------------------------------------------------------------------------
# rc17 boot 171636, P PP0, pdflip-6-245 / pdflip-8-254: P-KNOWN-IMAGE hit, told
# 96768 (1512 pages; the store's KV is page/anchor-granular), image_end 96799
# -- the last 31 image positions lie past the deepest cached page, so the told
# cannot cover the image and the verdict is STAGE: pixel FETCH 1594-2963 ms
# (ATTACHED wait_ms) plus the tower (~0.6 s) for 210 / 917 new tokens. The
# rows of exactly these two images had been computed by this very rank one
# turn earlier.
#
# In upstream SGLang such rows live in ``MultiModalStaticCache``, keyed by the
# item's content hash (``mm_utils.embedding_cache``, ``get_single``/``set``,
# consulted in ``_get_chunked_embedding_by_item`` before the ViT). On P that
# path is never reached for a staged image: the transient stage decides
# before the embed routine. So the stage keeps its rows in the SAME upstream
# class (its own instance on PP0: the module global is re-made by
# ``kv_cache_builder`` and sized for the in-model ViT path) and, when a
# verdict says STAGE, attaches cached rows instead of fetching pixels and
# loading the tower -- for every pending item or for none. Key: ``item.hash``
# = ``hash_feature(pixels)``, the content hash the prefix is keyed with
# (equal on the known-image path, S70 condition); the row count must equal
# the item's placeholder count and the width the tower's ``out_hidden_size``.
# Rows are stored and handed out as host copies (a request never shares its
# rows tensor with the cache). Bounded in bytes, LRU.
#
# S66c-r B1 (review S66c): the content hash covers the pixel BYTES only, not
# the grid -- a blank A4 page portrait (grid 1x84x60) and landscape (1x60x84)
# hash alike (measured, Qwen2VLImageProcessor) and give 1260 rows each, while
# the tower adds pos_embed interpolated to the grid: other rows. The identity
# of an entry is therefore (hash, image_grid_thw): the key carries the grid,
# the entry carries it again and the attach compares it; an item without a
# readable grid is never stored nor served. (The radix shares such a page
# only under a whole equal prefix, which pins the grid by the ids.)
# ``FLLIPER_PDFLIP_VISION_EMB_CACHE_MB`` (default 1024; 0 = off).
VISION_EMB_CACHE_ENV = "FLLIPER_PDFLIP_VISION_EMB_CACHE_MB"
W_EMB_CACHE = "W102 PdFlipVisionStage EMB-CACHE"
_EMB_CACHE = None


def emb_cache(env: Optional[Dict[str, str]] = None):
    """The stage's row cache (upstream ``MultiModalStaticCache``), or None when off."""
    global _EMB_CACHE
    e = os.environ if env is None else env
    try:
        mb = int(str(e.get(VISION_EMB_CACHE_ENV, "1024") or "1024").strip())
    except ValueError:
        mb = 1024
    if mb <= 0:
        return None
    if _EMB_CACHE is None or int(_EMB_CACHE.max_size) != mb << 20:
        from flliper.srt.mem_cache.multimodal_cache import MultiModalStaticCache

        old = _EMB_CACHE
        _EMB_CACHE = MultiModalStaticCache(mb << 20)
        if old is not None:
            for h, er in old.mm_cache.items():
                _EMB_CACHE.set(h, er)
    return _EMB_CACHE


def _item_grid(it) -> Optional[Tuple[int, ...]]:
    """The item's ``image_grid_thw`` as an int tuple, or None when it cannot be read."""
    msd = getattr(it, "model_specific_data", None)
    g = msd.get("image_grid_thw") if isinstance(msd, dict) else None
    if g is None:
        try:
            g = getattr(it, "image_grid_thw", None)
        except Exception:  # noqa: BLE001 -- MultimodalDataItem.__getattr__ may raise
            g = None
    if g is None:
        return None
    try:
        flat = torch.as_tensor(g).reshape(-1).tolist()
    except Exception:  # noqa: BLE001
        return None
    return tuple(int(x) for x in flat) if flat else None


def _emb_key(h: Any, grid: Tuple[int, ...]) -> Tuple[int, Tuple[int, ...]]:
    return (int(h), grid)


def _item_rows(it) -> int:
    offs = getattr(it, "offsets", None)
    return sum(int(b) - int(a) + 1 for a, b in (() if offs is None else offs))


def _tower_width(scheduler) -> Optional[int]:
    hf = getattr(getattr(scheduler, "model_config", None), "hf_config", None)
    vc = getattr(hf, "vision_config", None)
    w = getattr(vc, "out_hidden_size", None)
    if w is None:
        return None
    deep = getattr(vc, "deepstack_visual_indexes", None) or ()
    return int(w) * (1 + len(deep))


def _publish_rows(items: Sequence[Any]) -> int:
    """VISION-ROWS (rc30 visiontail, ``pdflip/vision_row_store.py``): the same rows, published to the host store
    group D reads -- so D computes a known image's positions in a partial page itself (pdflip-10-516: a second
    flip to P for 179 tokens). Never raises into the stage: a row that is not published is a D miss, P-only as
    before."""
    try:
        from flliper.srt.pdflip import vision_row_store as vrs
        from flliper.srt.runtime_context import get_server_args

        d = vrs.store_dir_for(get_server_args())
        if d is None:
            return 0
        t0 = time.perf_counter()
        n = vrs.publish(items, d)
        if n:
            logger.info("%s PUT items=%d published=%d dir=%s ms=%.1f (P's rows by (content hash, grid) for D)",
                        vrs.TAG, len(items), n, d, (time.perf_counter() - t0) * 1e3)
        return n
    except Exception as exc:  # noqa: BLE001
        logger.warning("VISION-ROWS PUT-FAILED %s: %s -- D keeps refusing these images (P-only)",
                       type(exc).__name__, exc)
        return 0


def emb_cache_store(items: Sequence[Any]) -> int:
    """After an attach: keep each item's rows under its content hash. Returns how many."""
    _publish_rows(items)
    cache = emb_cache()
    if cache is None:
        return 0
    from flliper.srt.mem_cache.multimodal_cache import EmbeddingResult

    n = 0
    for it in items:
        h, rows = getattr(it, "hash", None), getattr(it, "precomputed_embeddings", None)
        if h is None or not isinstance(rows, torch.Tensor) or rows.is_cuda or rows.dim() != 2:
            continue
        if int(rows.shape[0]) != _item_rows(it):
            continue
        grid = _item_grid(it)
        if grid is None:
            continue  # B1: no grid, no identity -- never stored
        er = EmbeddingResult(embedding=rows.detach().clone())
        er.pdflip_grid = grid
        er.pdflip_version = int(er.embedding._version)  # nemochonk-1222: see _cached_rows
        if cache.set(_emb_key(h, grid), er):
            n += 1
    return n


def _note_grid_miss(scheduler, req, it, grid) -> None:
    """H2: a hash that IS cached under another grid is named (the B1 collision class)."""
    cache = emb_cache()
    h = int(getattr(it, "hash"))
    other = [k[1] for k in (cache.mm_cache.keys() if cache is not None else ()) if isinstance(k, tuple) and k[0] == h]
    if not other:
        return
    scheduler._pdflip_vision_emb_grid_miss = getattr(scheduler, "_pdflip_vision_emb_grid_miss", 0) + 1
    logger.info("%s GRID-MISS rid=%s hash=%d grid=%s cached_grids=%s n=%d (same pixel bytes, another grid: the "
                "rows differ -- no attach)", W_EMB_CACHE, req.rid, h, list(grid), [list(g) for g in other],
                scheduler._pdflip_vision_emb_grid_miss)


def _cached_rows(cache, it, width: Optional[int]) -> Optional[torch.Tensor]:
    """The host rows this rank encoded for ``it`` before, or None: no entry under (content hash, grid), or one that does not fit
    the item. nemochonk-1222: the lease host hands the entry itself to the request (no copy), so an entry somebody wrote into is
    another image's rows for every later request: torch counts the writes of a tensor and of all its views (``_version``) --
    a counter that moved since the store drops the entry by name, the image is encoded again."""
    h, grid = getattr(it, "hash", None), _item_grid(it)
    if h is None or grid is None:
        return None
    er = cache.get_single(_emb_key(h, grid))
    if er is not None and getattr(er, "pdflip_grid", None) != grid:
        er = None  # B1 belt: the entry's own grid must equal the item's
    emb = getattr(er, "embedding", None)
    if not isinstance(emb, torch.Tensor) or emb.dim() != 2 or emb.is_cuda:
        return None
    if int(emb.shape[0]) != _item_rows(it) or (width is not None and int(emb.shape[1]) != width):
        return None
    was = getattr(er, "pdflip_version", None)
    if was is not None and int(emb._version) != was:
        cache.free(_emb_key(h, grid), None)
        logger.error("%s WRITTEN-INTO hash=%d grid=%s: %d write(s) into rows other requests share -- the entry is dropped, the image is encoded again",
                     W_EMB_CACHE, int(h), list(grid), int(emb._version) - was)
        return None
    return emb


def emb_cache_attach(scheduler, req) -> bool:
    """A STAGE verdict: attach cached rows to EVERY pending item of ``req`` (True),
    or touch nothing (False).

    nemochonk-1222 (Form B lease host): every image stands for itself -- the ones this rank encoded before get their rows, the
    others stay pending (False: the tower then encodes only THEM). Before, one new screenshot made the tower encode every image
    of the conversation again, 0.5 s each on the 5090 (22.12.: 5 images, encode_ms=2520). And the rows are handed on
    without a copy: 71 MB for 5 screenshots, 15-30 ms of the scheduler thread every turn (``_cached_rows`` guards them)."""
    cache = emb_cache()
    items = pending_items(req)
    if cache is None or not items:
        return False
    each = bool(getattr(scheduler, "_formhp_vision_lease", False))
    width = _tower_width(scheduler)
    have, rows = [], []
    for it in items:
        emb = _cached_rows(cache, it, width)
        if emb is None:
            h, grid = getattr(it, "hash", None), _item_grid(it)
            if h is not None and grid is not None and not cache.has(_emb_key(h, grid)):
                _note_grid_miss(scheduler, req, it, grid)
            if not each:
                return False
            continue
        have.append(it)
        rows.append(emb if each else emb.clone())
    if not have:
        return False
    w = width if width is not None else int(rows[0].shape[1])
    saved = [(it.feature, it.precomputed_embeddings) for it in have]
    try:
        attach_precomputed_embeddings(have, rows, expected_width=w)
    except Exception as exc:  # noqa: BLE001 -- H3: a named fall back to FETCH / STAGE, never half attached
        for it, (f, pe) in zip(have, saved):
            it.feature, it.precomputed_embeddings = f, pe
        logger.warning("%s REFUSED rid=%s %s: %s -- the verdict falls back to FETCH / STAGE", W_EMB_CACHE,
                       req.rid, type(exc).__name__, exc)
        return False
    left = len(items) - len(have)
    scheduler._pdflip_vision_emb_hits = getattr(scheduler, "_pdflip_vision_emb_hits", 0) + 1
    logger.info("%s %s rid=%s items=%d rows=%d entries=%d bytes=%d n=%d (rows this rank encoded before, by "
                "content hash: no pixel fetch, no tower%s)", W_EMB_CACHE, "PART" if left else "HIT", req.rid, len(have),
                sum(int(r.shape[0]) for r in rows), len(cache), int(cache.current_size),
                scheduler._pdflip_vision_emb_hits, f"; {left} image(s) still need theirs" if left else "")
    # A5 (rc30 visiontail review): a hit republishes too -- a file the shared store's LRU (or a crash) dropped while
    # this in-process cache still holds the rows comes back for D on the next turn that uses the image
    _publish_rows(have)
    return not left


def pending_items(req) -> List[Any]:
    """What PP0's vision pass still owes ``req`` (S66): the items with pixels
    and no rows, plus the known images P's tokenizer sent without pixels
    (``p_known_image``) -- those need a verdict before any rank admits it."""
    from flliper.srt.pdflip import p_known_image as _pki

    if getattr(req, "_pdflip_vision_skip", False):
        return []
    return unstaged_items(req) + _pki.featureless_items(req)


def unstaged_items(req) -> List[Any]:
    if getattr(req, "_pdflip_vision_skip", False):
        return []  # W102 SKIP: every image position is inside the admitted prefix
    mm = getattr(req, "multimodal_inputs", None)
    items = getattr(mm, "mm_items", None)
    items = [] if items is None else items  # never truth-tested (tensor class, y7m)
    return [it for it in items
            if getattr(it, "precomputed_embeddings", None) is None
            and getattr(it, "feature", None) is not None]


# ---------------------------------------------------------------------------
# W102 SKIP (MM-XPRICE, 02.10.): no tower for an image the prefix already holds
# ---------------------------------------------------------------------------
# y7h-noH4 P log: ``W102 PdFlipVisionStage run=2 rank=PP0 ...
# legs_ms=(build 55, load 478, encode 20, attach 0, teardown 413)`` for
# pdflip-1-5, whose image positions lay inside the 73088 prefix P read from the
# store (P leg 1: prompt 73112, cached 73088). The encoder skips an item whose
# positions all lie in the prefix (mm_utils ``_get_chunked_prefill_embedding``:
# ``offset_end < prefix_length``) -- loading the tower for it is ~1 s of PP0
# for nothing. The prefix PP0 admits on a store-told group is the told
# (every rank admits exactly told); without the told protocol it
# is the rank's own match. A request whose told is still outstanding but whose
# own match already covers the image waits one pass for it instead of staging:
# the admission cannot take it before its told anyway.

W_STAGE_SKIP = "W102 PdFlipVisionStage SKIP"
SKIP, WAIT, STAGE = "skip", "wait", "stage"

# S66 PROBE-WAIT (NF rc15 boot 092806, P PP0, pdflip-12-340; review S63 (6)):
# the images end at 20556, PP0's store probe answered 42240
# (``PDFLIP-CLAIM-SHORT ... claimed=660 tokens=42240``, ``#257 PROBE-HOLD
# pages=660``), yet the tower ran (load 251, encode 1675) and only
# then came ``#1416d TOLD-PROBE told=42240``. A P that reads from the store
# after its sleep holds NOTHING locally (prefix 0, host hit 0 at the vision
# pass), and its told is published at the top of the pass AFTER the read
# terminated -- for a dormant-held request only once the release has queued it
# (pdflip_store_told, TK path 4), i.e. one pass after the vision pass that
# found it. The local-WAIT above never fires there: every such image was
# staged. rc15, three boots: 31 of 90 tower runs were for images inside the
# prefix P then admitted (82.5 s of PP0, the stage is synchronous).
#
# Now (S66 + S66b):
# a rid held by #1400 ALWAYS waits for its
# told -- neither the tower nor a known-image pixel fetch runs before it. The
# WAIT names why (src): PP0's own store read covers the image (``probe``: the
# anchor-clamped answer ``note_probe_hit`` on the registration head, the
# number the told reuses; ``read``: the completed prefix), a fork twin held
# without a read (``twin-deferred``), a probe not answered yet
# (``probe-pending``), or the probe short of the image (``told-pending``).
# In the paced form the rid waits for its Admit while the Admit can
# still reach the image: told >= image_end, or an S64 raise may still come
# (``paced-raise``); it stages at once only when no raise can come. WAIT
# never skips: SKIP stays ``told >= image_end``, the admission belt
# (:func:`skip_still_covered`) stays. The admission cannot take the request
# before its told anyway (``pdflip_store_told_pending``), so a WAIT costs no
# admission pass -- only the overlap of a tower the told then still needs
# with the read. PP0 alone decides; the followers hold the request until
# PP0's verdict reaches them (H125f).
VISION_PROBE_WAIT_ENV = "FLLIPER_PDFLIP_VISION_PROBE_WAIT"
W_PROBE_WAIT = "W102 PdFlipVisionStage PROBE-WAIT"
W_L3D_WAIT = "W102 PdFlipVisionStage L3D-WAIT"


def probe_wait_on(scheduler=None, env: Optional[Dict[str, str]] = None) -> bool:
    """S66 (default on): resolved once per scheduler -- PP0 alone reads it."""
    cached = getattr(scheduler, "_pdflip_vision_probe_wait_on", None) if scheduler is not None else None
    if cached is not None:
        return bool(cached)
    e = os.environ if env is None else env
    on = str(e.get(VISION_PROBE_WAIT_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    if scheduler is not None:
        try:
            scheduler._pdflip_vision_probe_wait_on = on
        except Exception:  # noqa: BLE001 -- a frozen double keeps no cache
            pass
    return on


def probe_promise(scheduler, req) -> Tuple[Optional[int], str]:
    """(depth, source): the absolute token depth PP0's own store read promises
    for ``req`` before its told -- the larger of the read's completed prefix
    (``completed_prefetch_tokens``: head + loaded) and the probe's
    anchor-clamped answer on the registration head
    (``_prefetch_registered_prefix_len`` + hit pages x page size). ``None``
    when neither has said anything yet."""
    rid = str(getattr(req, "rid", ""))
    tree = getattr(scheduler, "tree_cache", None)
    best: Optional[int] = None
    src = "none"
    fn = getattr(tree, "completed_prefetch_tokens", None)
    if callable(fn):
        try:
            v = fn(rid)
        except Exception:  # noqa: BLE001 -- an accelerator, never a wall
            v = None
        if v is not None:
            best, src = int(v), "read"
    cc = getattr(scheduler, "cache_controller", None) or getattr(tree, "cache_controller", None)
    hits = getattr(cc, "_pdflip_probe_hit_pages", None) if cc is not None else None
    pages = hits.get(rid) if isinstance(hits, dict) else None
    if pages is not None:
        page = int(getattr(cc, "page_size", 1) or 1)
        head = int(getattr(req, "_prefetch_registered_prefix_len", 0) or 0)
        v = head + int(pages) * page
        if best is None or v > best:
            best, src = v, "probe"
    return best, src


def _read_open(scheduler, rid: str) -> bool:
    tree = getattr(scheduler, "tree_cache", None)
    fn = getattr(tree, "prefetch_is_ongoing", None)
    if callable(fn):
        try:
            return bool(fn(rid))
        except Exception:  # noqa: BLE001
            return False
    return rid in (getattr(tree, "ongoing_prefetch", None) or {})


def _probe_wait(scheduler, req, end: int) -> Optional[Tuple[int, str]]:
    """S66: (covered, source) when PP0 waits for an outstanding told on its own
    store probe, else None."""
    if not probe_wait_on(scheduler):
        return None
    rid = str(getattr(req, "rid", ""))
    # paced form (NF rc16, boot 121629, pdflip-2-9: PACED-TOLD
    # told=171776, images end ~21k, the tower ran anyway): between the
    # read-ahead and PP0's PdFlipStoreAdmit the rid has left ``held`` for
    # ``pacing``, the told is known there and ``_pdflip_store_told`` is still
    # empty -- the admission waits for the Admit, so the verdict does too (the
    # Admit's told, maybe a fallback 0 or a floor, decides SKIP or STAGE)
    pace = (getattr(scheduler, "_pdflip_told_pacing", None) or {}).get(rid)
    if pace is not None:
        p_told = int(getattr(pace, "told", 0) or 0)
        if p_told >= end:
            return p_told, "paced"
        # S66b A1 (review S66b): the Admit does NOT only lower the read-ahead told -- the S64 S-1400 (b) raise
        # (pdflip_told_raise, default on) admits told_final > p.told, the depth every follower proved. While a
        # raise can still come the verdict waits for the Admit; the wait is bounded by the paced machinery itself
        # (window, PF Frist, FLLIPER_PDFLIP_S64_TOLD_RAISE_WAIT_S): the Admit pops the rid from pacing and sets the
        # told. Stage at once only when no raise can come (switch off, or this rid's one raise attempt failed).
        raise_pending = False
        try:
            from flliper.srt.managers import pdflip_told_raise as _raise

            if _raise.raise_on():
                rs = (getattr(scheduler, _raise._ATTR, None) or {}).get(rid)
                raise_pending = rs is None or getattr(rs, "state", "") != "failed"
                if rs is not None and getattr(rs, "state", "") in ("issued", "done") and int(rs.target) < end:
                    raise_pending = False  # the one raise of this rid targets a depth short of the image
        except Exception:  # noqa: BLE001 -- unknown: wait for the Admit, it is bounded
            raise_pending = True
        if raise_pending:
            return p_told, "paced-raise"
        return None
    held = getattr(scheduler, "_pdflip_store_held", None)
    if not isinstance(held, dict) or rid not in held:
        return None  # no verdict is coming for it: nothing to wait for
    # S66b (NF rc17 boot 171636, P PP0, pdflip-1-13): a fork twin (#TW) is held by #1400 WITHOUT a store read until
    # its sibling finished -- no probe, no open read -- so the probe rule above staged it: KNOWN-IMAGE FETCH
    # (covered=0 src=local), pixels 1879 ms, tower, and only the sibling's finish
    # released the twin: told=81664 >= image_end 72215, P computed 61 tokens. Whatever PP0's own read says, the told
    # decides and the admission takes nothing before it: while it is outstanding neither the stage nor the pixel
    # fetch runs.
    depth, src = probe_promise(scheduler, req)
    if depth is not None and depth >= end:
        return depth, src
    try:
        from flliper.srt.pdflip import p_twin_defer as _twin

        if _twin.is_deferred(scheduler, rid):
            return 0, "twin-deferred"
    except Exception:  # noqa: BLE001 -- the told-pending wait below holds it anyway
        pass
    if depth is None and _read_open(scheduler, rid):
        return 0, "probe-pending"
    return (0 if depth is None else int(depth)), "told-pending"


def stage_skip_verdict(scheduler, req) -> Tuple[str, int, str]:
    """(verdict, covered, source): ``skip`` when every image position of
    ``req`` lies inside the prefix this group admits it with (the told);
    ``wait`` while a store-told is outstanding -- a rid held always
    waits for its told (S66b), a paced rid for its Admit while the Admit can
    still reach the image (S66b A1) -- or the rank's own match covers the
    image; ``stage`` otherwise."""
    from flliper.srt.pdflip.vision_d_guard import image_end

    end = image_end(req)
    if not end:
        return STAGE, 0, "none"
    if getattr(req, "_pdflip_vision_skip_refuted", False):
        # S66: the admission refuted a skip of this request once -- the next
        # verdict stages it (before, the same told re-skipped it every pass)
        return STAGE, 0, "refuted"
    # prefix_indices is a tensor on the cached path: `tensor or ()` raises on an empty one (y7m P death)
    _pi = getattr(req, "prefix_indices", None)
    local = ((0 if _pi is None else len(_pi))
             + int(getattr(req, "host_hit_length", 0) or 0))
    if getattr(scheduler, "_formhp_solo", False) is True:
        # (images in the disk tier, formhp_l3d): the Form B host's first match of a request is its admission's -- before it
        # ``prefix_indices`` is empty, so after a restart the tower ran (~5 s for five images) for images the disk was bringing back. While
        # the tier holds the request its prefix is being read: wait; then what the card holds NOW decides, the admission's match re-checks
        # (skip_still_covered)
        from flliper.srt import formhp_l3d as _l3d

        if _l3d.holds(req):
            return WAIT, local, "l3d"
        local = max(local, _l3d.card_covers(req))
    if getattr(scheduler, "_pdflip_store_told_armed", False):
        told = (getattr(scheduler, "_pdflip_store_told", None) or {}).get(req.rid)
        if told is not None:
            return (SKIP if int(told) >= end else STAGE), int(told), "told"
        if local >= end:
            return WAIT, local, "local"
        pw = _probe_wait(scheduler, req, end)
        if pw is not None:
            return WAIT, pw[0], pw[1]
        return STAGE, local, "local"
    return (SKIP if local >= end else STAGE), local, "local"


def skip_cached(scheduler, pending: Sequence[Any]) -> Tuple[List[Any], List[Any]]:
    """Split ``pending`` (unstaged image requests on PP0) into (to stage, to
    hold one pass); a request every image position of which is covered is
    marked skipped and leaves both."""
    from flliper.srt.pdflip.vision_d_guard import image_end

    from flliper.srt.pdflip import p_known_image as _pki

    stage, wait = [], []
    for r in pending:
        v, covered, src = stage_skip_verdict(scheduler, r)
        if v == SKIP:
            r._pdflip_vision_skip = True
            scheduler._pdflip_vision_skips = getattr(scheduler, "_pdflip_vision_skips", 0) + 1
            logger.info("%s rid=%s reason=image-cached covered=%d src=%s image_end=%d (no tower: "
                        "every image position lies in the prefix this group admits)",
                        W_STAGE_SKIP, r.rid, covered, src, image_end(r))
        elif v == WAIT:
            if src == "l3d":
                if not getattr(r, "_l3d_vision_wait_said", False):
                    r._l3d_vision_wait_said = True
                    logger.info("%s rid=%s image_end=%d (the disk tier reads this prompt's prefix back: no tower before it is known what is left)",
                                W_L3D_WAIT, r.rid, image_end(r))
            elif src not in ("local",):
                _note_probe_wait(scheduler, r, covered, src)
            wait.append(r)
        elif emb_cache_attach(scheduler, r):
            # S66c: rows this rank encoded before -- the request is staged without the tower
            pass
        elif _pki.featureless_items(r):
            # S66 P-KNOWN-IMAGE: P's tokenizer built this request from known
            # images without pixels; the verdict needs the tower, so the
            # pixels are fetched first and the request is held until they are
            # attached (or refused by name) -- never admitted without rows
            _pki.request_features(scheduler, r, covered=covered, src=src)
            wait.append(r)
        else:
            stage.append(r)
    return stage, wait


def _note_probe_wait(scheduler, req, covered: int, src: str) -> None:
    """One line per rid and source (a wait lasts a pass or a few)."""
    from flliper.srt.pdflip.vision_d_guard import image_end

    said = getattr(scheduler, "_pdflip_vision_probe_wait_said", None)
    if said is None:
        said = {}
        try:
            scheduler._pdflip_vision_probe_wait_said = said
        except Exception:  # noqa: BLE001
            return
    key = (str(req.rid), src)
    if key in said:
        return
    said[key] = True
    while len(said) > 1024:
        said.pop(next(iter(said)))
    scheduler._pdflip_vision_probe_waits = getattr(scheduler, "_pdflip_vision_probe_waits", 0) + 1
    logger.info("%s rid=%s promise=%d src=%s image_end=%d n=%d (told outstanding; PP0's own store "
                "read covers the image -- the verdict waits for the told, the tower does not run "
                "ahead of it)", W_PROBE_WAIT, req.rid, covered, src, image_end(req),
                scheduler._pdflip_vision_probe_waits)


def skip_still_covered(scheduler, req) -> bool:
    """The admission's belt for a skipped request (PP0, after its match):
    False -- and the skip withdrawn, so the next pass stages it -- when the
    prefix it is admitted with no longer covers an image position."""
    from flliper.srt.pdflip.vision_d_guard import image_end

    end = image_end(req)
    _pi = getattr(req, "prefix_indices", None)
    covered = ((0 if _pi is None else len(_pi))
               + int(getattr(req, "host_hit_length", 0) or 0))
    if covered >= end:
        return True
    req._pdflip_vision_skip = False
    req._pdflip_vision_skip_refuted = True  # S66: the next verdict stages, it does not re-skip
    logger.warning("%s-REFUTED rid=%s covered=%d image_end=%d (the admitted prefix ends before "
                   "an image position: the tower is staged in the next pass)",
                   W_STAGE_SKIP, req.rid, covered, end)
    return False


W_ROWS_MISSING = "W102 PdFlipVisionStage ROWS-MISSING"


def rows_missing(scheduler, req) -> Optional[str]:
    """The safety net of the Form B lease host (no resident tower): a message naming ``req`` when one of its images
    reaches at or past the prefix it is admitted with and carries NO rows the forward can take -- attached rows of the
    exact placeholder count, D-side tail rows, or a per-image cache entry --, else None. Such a request must never reach
    the forward: ``get_image_feature`` would raise ``_require_visual`` inside the scheduler thread and the whole server
    would die for one request (230v5m, 230v5p). The caller aborts THIS request by name.
    Inert unless the lease is armed on this scheduler. Not the fix (the rows reach the forward through
    ``mm_utils._get_chunked_embedding_by_item``); what remains when a request still has none."""
    if not getattr(scheduler, "_formhp_vision_lease", False):
        return None
    mm = getattr(req, "multimodal_inputs", None)
    items = getattr(mm, "mm_items", None)
    items = [] if items is None else [it for it in items if it is not None]
    if not items:
        return None
    _pi = getattr(req, "prefix_indices", None)
    covered = (0 if _pi is None else len(_pi)) + int(getattr(req, "host_hit_length", 0) or 0)
    from flliper.srt.managers import mm_utils

    cache = getattr(mm_utils, "embedding_cache", None)
    # a model whose forward reads an image's rows off its item alone: rows anywhere else are none
    alone = getattr(getattr(scheduler, "_formhp_vision_family", None), "rows_on_item", False) is True
    width = _tower_width(scheduler) if alone else None
    bad = []
    for it in items:
        offs = [(int(a), int(b)) for a, b in (getattr(it, "offsets", None) or ())]
        if not offs or max(b for _, b in offs) < covered:
            continue  # every placeholder lies in the prefix: needs no rows (SKIP)
        n = sum(b - a + 1 for a, b in offs)
        pe = getattr(it, "precomputed_embeddings", None)
        if isinstance(pe, torch.Tensor) and pe.dim() == 2 and int(pe.shape[0]) == n and (width is None or int(pe.shape[1]) == width):
            continue
        tail = None if alone else vrs_rows(it)
        if tail is not None and len(offs) == 1 and int(tail.shape[0]) == n:
            continue
        h = None if alone else getattr(it, "hash", None)
        if len(offs) == 1 and cache is not None and h is not None and cache.get_single(h) is not None:
            continue
        bad.append((offs[0][0], offs[-1][1], n, None if not isinstance(pe, torch.Tensor) else int(pe.shape[0])))
    if not bad:
        return None
    return (f"{W_ROWS_MISSING}: rid={getattr(req, 'rid', '?')} has {len(bad)} image(s) past the admitted prefix "
            f"{covered} without vision rows (positions, rows needed, rows attached: {bad[:4]}) and this boot keeps no "
            "resident vision tower -- this request is refused by name, the server keeps serving")


def vrs_rows(it):
    from flliper.srt.pdflip import vision_row_store as _vrs

    return _vrs.rows_of(it)


# ---------------------------------------------------------------------------
# the tower, from the model's own config
# ---------------------------------------------------------------------------


def _tower_name(ckpt_name: str) -> str:
    for prefix in ("model.visual.", "visual."):
        if ckpt_name.startswith(prefix):
            return map_tower_param_name(ckpt_name[len(prefix):])
    raise vrs.VisionRankStageRefused(f"tower tensor {ckpt_name!r} has no visual prefix")


# ---------------------------------------------------------------------------
# the tower FAMILY (nemochonk-1219, f2): what differs between two models' towers
# ---------------------------------------------------------------------------
# The stage was written for the Qwen3-VL-family tower and reads five things off it that are that family's: which checkpoint
# tensors are the tower (a name with "visual"), how a tensor's name becomes the module parameter's, the index file's name,
# the module class, and the forward's work memory. Everything else (victims, lease, checksum, read, attach, cache, the pass)
# is the same for any tower. A config that names another family (``vision_config.tower_family``) gets that family's five;
# a config that names none is the Qwen family, exactly as before.


@dataclass(frozen=True)
class TowerFamily:
    name: str
    is_weight: Callable[[str], bool]                      # a checkpoint tensor of the tower?
    param_name: Callable[[str], str]                      # checkpoint name -> the module parameter's name
    index_names: Tuple[str, ...]                          # the sharded checkpoint's index file
    build: Optional[Callable[[Any, torch.device], Tuple[torch.nn.Module, str]]]   # None: build_tower_meta's own (Qwen)
    work: Callable[[Any, Sequence[Any], Optional[str]], int]                     # peak work bytes of the largest item
    #: the encode's work memory is DECIDED at the Hauptverteiler (``formhp_vram_ledger.scope``), and an image waits for the
    #: room of a prefill series (``lease_waits_for_room``). The tower's weights need no booking (borrowed rows of the expert
    #: arena: no byte is allocated); the activations are a real allocation of up to ``work`` bytes. The Qwen family decides by
    #: the card's measured air (``encode_air_refusal``) and never waits; its work stands in the books all the same.
    book_work: bool = False
    #: where the stage reads the tower when the start names no source (``FLLIPER_PDFLIP_VISION_SOURCE``): ``disk``, or ``ram``
    #: = a copy in memory the system may swap out (``vision_rank_stage.tower_in_memory``)
    source: str = vrs.SOURCE_DISK
    #: the tower goes into the card's room the lent expert rows leave (:func:`in_free_room`) also where it is no file of its
    #: own: its size is known from the checkpoint
    free_room: bool = False
    #: an image is not encoded while every request slot is taken (:func:`no_seat`): it could not be admitted, and the decode
    #: of the request that runs would stand meanwhile
    waits_for_seat: bool = False
    #: the model's forward takes an image's rows from its item (``precomputed_embeddings``) and from nowhere else: the
    #: admission lets no request through whose rows lie in a cache only (:func:`rows_missing`)
    rows_on_item: bool = False

    def find_shard(self, model_dir: str) -> str:
        extra = tower_file() if self.name == "mistral-pixtral" else None
        if extra is not None:
            return extra
        return find_tower_shard(model_dir, selector=self.is_weight, index_names=self.index_names)


def _qwen_work(vc: Any, items: Sequence[Any], backend: Optional[str]) -> int:
    from flliper.srt.pdflip import vision_victim as vv

    return vv.encode_work_for(vc, items, backend)


QWEN_TOWER = TowerFamily("qwen3-vl", is_vision_weight, lambda n: _tower_name(n), ("model.safetensors.index.json",), None,
                         _qwen_work)


def _pixtral_is_weight(name: str) -> bool:
    """A tensor of the tower: the checkpoint's four top-level prefixes, without the quantisation-aware-training leftovers
    some exports carry beside the weights (``...fake_quantizer.qscale_act``: no parameter of the module)."""
    from flliper.srt.configs.mistral_large_5 import VISION_TOWER_PREFIXES

    return name.startswith(VISION_TOWER_PREFIXES) and "fake_quantizer" not in name


#: the ledger's name of a tower that stands in the card's free memory (place=free: an allocation of its own; on lent expert rows it takes no byte)
TOWER_HOLD_NAME = "vision lease: tower"


def tower_hold(nbytes: int, stands: bool = False) -> None:
    """The tower's own memory in the distributor's books: said right in front of its allocation, once more when it ``stands`` (its bytes are out of the card's free value then, no decision takes them off again),
    0 = it is gone. A lent use like the encode's work (:func:`work_scope`): the plan's pass post pays both first. Nobody is asked: the card has been measured for these very bytes a moment before
    (:func:`in_free_room`, ``free_vram_verdict``). A no-op without an armed ledger."""
    from flliper.srt import formhp_vram_ledger as _led

    _led.hold(TOWER_HOLD_NAME, float(nbytes) / vrs.MIB, lent=True, reserved=bool(stands))


@contextlib.contextmanager
def _said(work_bytes: int):
    """The encode's work in the books for as long as it runs, without a question at the card."""
    from flliper.srt import formhp_vram_ledger as _led

    _led.hold(WORK_SCOPE_NAME, float(work_bytes) / vrs.MIB, lent=True)
    try:
        yield
    finally:
        _led.hold(WORK_SCOPE_NAME, 0.0)


def work_scope(fam: "TowerFamily", work_bytes: Optional[int], measured: bool = False):
    """The encode's work memory as a transient of the Hauptverteiler, opened BEFORE the forward allocates and closed with
    it (``formhp_vram_ledger.scope``: refused by name when the card cannot hold it beside what is already promised; a no-op
    without an armed ledger). Where the card has been measured for it already the work is booked and nobody asked again:
    ``measured`` (tower and work together: any place but lent expert rows), and a family that decides by the card's measured
    air (``TowerFamily.book_work`` False).

    Booked as a LENT use (f2i): the encode runs between two forwards of the host (synchronous, before the admission, after
    the last forward) -- in the stretch and the bytes a prefill pass's transient takes, never beside a running pass. The
    book has that transient ONCE: on a card whose chunk room has no lender it is the plan's fixed pass post
    (``formhp_vram_ledger.PASS_POST_NAME``, nemochonk-1219 q1 / p6: "the lent uses are paid by it FIRST, what they take
    beyond it is booked on top"), with a lender it is the open room. An unlent scope stood ON TOP of a book that is full by
    design (device 20.12., host: "booked now 32205 of 32607") -- 717 MiB at 1540 px would have read as 315 MiB more
    booked than the card has. The distributor's decision is unchanged by this: with no room open the whole size is checked
    against the card's MEASURED free value (``CardLedger.scope``, A-lent); a pass pool kept beside the encode counts with
    it, and what both take beyond the pass post is booked on top."""
    if not work_bytes:
        return contextlib.nullcontext()
    if measured or not getattr(fam, "book_work", False):
        return _said(int(work_bytes))
    from flliper.srt import formhp_vram_ledger as _led

    return _led.scope(WORK_SCOPE_NAME, float(work_bytes) / vrs.MIB, lent=True)


#: the ledger's name of the encode's work memory (the watch and FORMHP-VRAMBOSS KONTO show it while an image is encoded)
WORK_SCOPE_NAME = "vision lease: encode work"
#: the reason of the ledger's peak window the encode closes (FORMHP-VRAMLEDGER ... src=carry:<this>)
WORK_WINDOW_WHY = "vision lease: encode end (its work still booked)"


def work_book_line(fam: "TowerFamily", work_bytes: Optional[int]) -> Optional[str]:
    """One line per encode, written while its work scope is open: what the booking stands on (f2j-3). The work is a lent use
    (``work_scope``): the plan's fixed pass post pays the lent uses first -- alone the encode is inside it; BESIDE a pass
    pool another request's prefill series keeps between its passes, both are uses of the same post and what they take
    beyond it stands on top of the entries (allowed at runtime while the measured card holds it -- the scope's own
    decision -- and named here, by the numbers, every time). Returns the line (None: no armed ledger / a family that
    does not book). An instrument: it changes no booking and never raises."""
    if not getattr(fam, "book_work", False) or not work_bytes:
        return None
    try:
        from flliper.srt import formhp_vram_ledger as _led
        from flliper.srt.pdflip import vision_victim_formhp as vf

        card = _led.current()
        if card is None:
            return None
        with card._lock:
            scopes = dict(card.scopes)
            lent = set(card.lent)
        post = card.entries.get(_led.PASS_POST_NAME)
        post_mib = float(post.mib) if post is not None else 0.0
        uses = {k: float(v) for k, v in scopes.items() if k in lent and not str(k).startswith(_led.ROOM_SCOPE_PREFIX)}
        room = sum(float(v) for k, v in scopes.items() if k in lent and str(k).startswith(_led.ROOM_SCOPE_PREFIX))
        entries = float(card.booked_mib("serve", with_scopes=False))
        booked = float(card.booked_mib("serve"))
        over = booked - entries
        where = ("inside the pass post" if post_mib > 0 and over <= 0 else
                 f"{over:.0f} MiB ON TOP of the entries" if over > 0 else "covered")
        line = (f"{vf.W_LEASE} BOOK work_mib={float(work_bytes) / vrs.MIB:.0f} lent uses now="
                f"{{{', '.join(f'{k} {v:.0f}' for k, v in sorted(uses.items()))}}} = {sum(uses.values()):.0f} MiB against the pass "
                f"post {post_mib:.0f} MiB (room open {room:.0f}) -> {where} | booked {booked:.0f} of {int(card.nvml_total_mib)} "
                f"(entries {entries:.0f}){' OVER THE CARD' if booked > float(card.nvml_total_mib) else ''}")
        (logger.warning if over > 0 else logger.info)(line)
        return line
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s BOOK line unavailable: %s: %s", "FORMHP-VISION-LEASE", type(exc).__name__, exc)
        return None


#: the reason the lease gives the pass pool's own give-back (``formhp_pfpool.release``) when it takes the pass post
ROOM_RELEASE_WHY = "vision lease: the encode takes the pass post (no prefill series in flight)"


def lease_book_room(work_mib: float) -> Optional[Dict[str, Any]]:
    """Does an encode of ``work_mib`` stand INSIDE the book's room for a pass -- the plan's fixed pass post plus an open
    lent room -- beside the lent uses that are open right now (a kept pass pool, a chunk's need)? The ledger's own
    arithmetic (``CardLedger.booked_mib``: the post pays the lent uses first, a fresh-priced pass beside the pool it re-uses
    counts once). -> the numbers and ``fits``; None when the book has no such room to ask (no armed ledger, or neither a
    pass post nor an open room: a configuration this question is not asked in). Reads the ledger, changes nothing, never
    raises."""
    try:
        from flliper.srt import formhp_vram_ledger as _led

        card = _led.current()
        if card is None:
            return None
        with card._lock:
            scopes = dict(card.scopes)
            lent = set(card.lent)
            post_mib = float(card._pass_post_locked())
            net = float(card._uses_net_locked())
        uses = {k: float(v) for k, v in scopes.items()
                if k in lent and not str(k).startswith(_led.ROOM_SCOPE_PREFIX) and k != WORK_SCOPE_NAME}
        room = sum(float(v) for k, v in scopes.items() if k in lent and str(k).startswith(_led.ROOM_SCOPE_PREFIX))
        if post_mib <= 0.0 and room <= 0.0:
            return None
        used = max(0.0, sum(uses.values()) - net)
        return {"fits": used + float(work_mib) <= post_mib + room, "uses": uses, "used_mib": used, "post_mib": post_mib,
                "room_mib": room, "work_mib": float(work_mib)}
    except Exception as exc:  # noqa: BLE001 -- an unreadable book decides nothing here (the scope's own decision stands)
        logger.debug("FORMHP-VISION-LEASE room unread: %s: %s", type(exc).__name__, exc)
        return None


def _series_in_flight(scheduler) -> bool:
    """Another request's prefill is between two of its passes (the scheduler's own word for it: the ``continuation`` of
    its prefill batch)."""
    return getattr(scheduler, "chunked_req", None) is not None or bool(getattr(scheduler, "anchor_tails", None))


#: MiB that stay free beside tower and encode in the room the lend gave back (near-OOM)
FREE_LEFT_MIB = 400.0


def taken_mib() -> Tuple[float, float]:
    """MiB the driver calls free and no picture works in: what the user keeps free for others (``--rank-user-reserve-mib``), and the pages of a seat that a map job lays in the next moment. Read in front of the driver's
    figure: pages that land in between count twice then, never not at all."""
    from flliper.srt import formhp_vram_rest as _rest

    seats = sys.modules.get("flliper.srt.formhp_seats")
    return _rest.user_reserve_mib(), float(seats.map_pending_mib()) if seats is not None else 0.0


def tower_file_mib() -> float:
    """MiB of the tower's own file (0 = in the checkpoint: its size is not known here)."""
    try:
        p = tower_file()
        return os.path.getsize(p) / vrs.MIB if p else 0.0
    except OSError:
        return 0.0


def what_helps(work: int, missing: int, kept_mib: float, pixels: int, least: str = "") -> str:
    """How much was missing (``least``: "at least ", where it is reckoned), and the start values with which it would have been enough, by their names in the start scripts."""
    short = -(-int(missing) // int(vrs.MIB))
    fits = int(pixels * max(0.0, 1.0 - missing / max(1, work)) * 0.95) >> 16 << 16          # (the work grows with the patches; a little less than reckoned)
    from flliper.srt.formhp_vram_rest import reserve_set_mib

    asked = max(int(kept_mib), reserve_set_mib())                                         # (the figure that was set, not what others leave of it now)
    say = ([f"RESERVE_MIB={asked - short} instead of {asked} (--rank-user-reserve-mib)"] if kept_mib >= short else []) + (
        [f"MAX_PIXELS={fits} (FLLIPER_MM_IMAGE_MAX_PIXELS: a larger picture is scaled down to it)"] if fits > 0 else [])
    return f"{least}{short} MiB are missing" + (f"; what helps at the start: {' or '.join(say)}" if say else "")


def in_free_room(free_mib: Optional[float], tower_mib: float, work_mib: float, taken: Optional[float] = None) -> bool:
    """nemochonk-422b-1225: an image gets memory in exactly its moment, and all of it goes back to the experts. The tower stands in the room the lent expert rows just left. Their bytes lie in
    the host's RAM anyway, so nothing is copied out before the encode or back behind it (422B: 1 041 + 261 ms of an image's 4 s, and 3.2 GiB of host RAM for that copy); the next decode lends the
    room again. False = the room does not carry both: the lease on expert rows, as before."""
    if free_mib is None or tower_mib <= 0.0:
        return False
    need, mine = int(tower_mib * vrs.MIB), float(free_mib) - (sum(taken_mib()) if taken is None else taken)
    return mine >= tower_mib + work_mib + FREE_LEFT_MIB and vrs.free_vram_verdict(need, int(mine * vrs.MIB), 0)[0]


def no_seat(scheduler) -> bool:
    """Is every request slot taken, by requests that decode or by the one whose prompt is between two passes?"""
    run = list(getattr(getattr(scheduler, "running_batch", None), "reqs", None) or ())
    one = getattr(scheduler, "chunked_req", None)
    n = len(run) + (one is not None and all(r is not one for r in run))
    most = int(getattr(scheduler, "max_running_requests", 0) or 0)
    return 0 < most <= n


def lease_waits_for_seat(scheduler, pending: Sequence[Any]) -> bool:
    """True = the images of ``pending`` wait for a request slot (``TowerFamily.waits_for_seat``), untouched by the card. A tower
    kept in memory the system may have swapped out is brought back meanwhile, by threads of its own."""
    fam = getattr(scheduler, "_formhp_vision_family", None)
    if fam is None or not getattr(fam, "waits_for_seat", False) or not no_seat(scheduler):
        if getattr(scheduler, "_formhp_vision_seat_wait", None) is not None:
            t0, scheduler._formhp_vision_seat_wait = scheduler._formhp_vision_seat_wait, None
            logger.info("FORMHP-VISION-LEASE SEAT free after %.1f s", time.perf_counter() - t0)
        return False
    if getattr(scheduler, "_formhp_vision_seat_wait", None) is None:
        scheduler._formhp_vision_seat_wait = time.perf_counter()
        logger.info("FORMHP-VISION-LEASE SEAT rids=%s: every request slot is taken, the images are encoded when one is free (the decode of the others goes on)", [getattr(r, "rid", "?") for r in pending])
        src = getattr(scheduler, "_pdflip_vision_source", None)
        if src is not None and src.kind == vrs.SOURCE_RAM:
            fetch_ahead(src)
    return True


#: seconds until a picture without room is tried again: beside others though none of them has ended, and alone on the server; and so many tries alone until it is refused
AIR_AGAIN_S, AIR_AGAIN_ALONE_S, AIR_TRIES_ALONE = 5.0, 1.0, 3
#: seconds a picture waits until it gets its turn (:func:`_turn`): under a load that never ends the server never has room by itself. A value of ours, nobody has asked for this one
AIR_TURN_S = 60.0


@dataclass
class AirShort:
    """The encode of a picture and the card it found. Bytes: its work, what the user keeps free for others, the pages of a seat on their way; the reading of the card; the picture's patches and their side; how the tower attends."""

    work: int
    kept: int
    coming: int
    air: Any
    patches: int
    patch: int
    backend: Optional[str]

    @property
    def wanted(self) -> int:
        """So much has to be free at the driver."""
        return self.work + self.kept + self.coming

    def why(self) -> str:
        """The refusal, "" = it fits."""
        from flliper.srt.pdflip import vision_victim as vv

        return vv.encode_air_refusal(work=self.work, air=self.air, patches=self.patches, taken=self.kept + self.coming)

    def of(self, scheduler, req) -> "AirShort":
        """The same card and the pictures of ``req`` alone. All that wait are encoded together, in the memory of the largest: whoever fits alone need not wait with that one."""
        from flliper.srt.pdflip import vision_victim as vv

        hf, items = scheduler.model_config.hf_config, unstaged_items(req)
        return replace(self, work=int(tower_family(hf).work(getattr(hf, "vision_config", None), items, self.backend)), patches=max((vv.item_patches(it) for it in items), default=0))


def _others(scheduler, req: Any) -> frozenset:
    """Who else than ``req`` has memory here: the answers that are being written, a prompt between two passes, a pass whose result is not taken yet."""
    run = [r for b in ("running_batch", "cur_batch", "last_batch") for r in getattr(getattr(scheduler, b, None), "reqs", None) or ()] + [getattr(scheduler, "chunked_req", None)]
    return frozenset(str(r.rid) for r in run if r is not None and r is not req and not r.finished())


def _came(req) -> float:
    """Its place in the order in which they asked."""
    seq = getattr(req, "kv_arrival_seq", None)
    return float("inf") if seq is None else float(seq)


def pictures_due(scheduler, pending: Sequence[Any], clock: Callable[[], float] = time.perf_counter) -> Tuple[List[Any], List[Any]]:
    """(the pictures of ``pending`` that are tried in this pass, those that wait). One whose encode found no room (:func:`air_again`) is tried again once the card has enough free. Beside others also when one of them has ended or
    :data:`AIR_AGAIN_S` have gone by, if the experts can give what is missing: a try takes their rows, and where it cannot succeed they would be missing to everybody who is served, for nothing. Or if it is clear by now that it will
    never fit. The card is looked at once in a tenth of a second at the most. Whoever asked behind a picture that has its turn (:data:`AIR_TURN_S`) waits as well."""
    from flliper.srt import formhp_scheduler_hooks as _hooks

    waits = getattr(scheduler, "_formhp_vision_air_wait", None)
    if not waits:
        return list(pending), []
    now, turn, due, wait = clock(), _turn(scheduler, clock), [], []
    for r in pending:
        st, go = waits.get(str(r.rid)), _came(r) <= turn
        if st is not None and go:
            who = _others(scheduler, r)
            go = not who and bool(st["who"] or now - st["last"] >= AIR_AGAIN_ALONE_S)
            if not go and now - st["looked"] >= 0.1:
                st["looked"] = now
                (free, idle), (kept, coming) = card_air(_rank_device()), taken_mib()
                wanted = st["work"] + int((kept + coming) * vrs.MIB)
                go = free >= wanted
                if not go and (st["who"] - who or now - st["last"] >= AIR_AGAIN_S):
                    free += max(0, idle)
                    go = free + (_hooks.experts_give_mib(scheduler) or 0.0) * vrs.MIB >= wanted or never_enough(scheduler, free, wanted - int(coming * vrs.MIB)) is not None
        (due if go else wait).append(r)
    return due, wait


def never_enough(scheduler, free: int, need: int) -> Optional[int]:
    """The bytes that ``need`` lacks at the least with nobody else on the server and every expert gone that can go; ``free`` = what is free now. None = it is enough then, or that cannot be said."""
    from flliper.srt import formhp_scheduler_hooks as _hooks

    most = _hooks.most_free_mib(scheduler, free / vrs.MIB)
    return None if most is None or most * vrs.MIB >= need else int(need - most * vrs.MIB)


def _turn(scheduler, clock: Callable[[], float] = time.perf_counter) -> float:
    """The place in the order of asking of the oldest picture that has its turn; inf = there is none. It has it when it has waited for :data:`AIR_TURN_S`, and as soon as nobody runs any more who ran then. As long as one of those is
    writing a long answer it is he who holds the picture up, and it helps nobody that everybody else waits: they go on past it. Behind his end nobody is let in before it who asked behind it, so what is left for it to wait for are
    those who came in meanwhile, and they end."""
    now, turn = clock(), float("inf")
    for st in (getattr(scheduler, "_formhp_vision_air_wait", None) or {}).values():
        if now - st["t0"] >= AIR_TURN_S:
            who = _others(scheduler, None)
            st["front"] = st.get("front", who) & who
            if not st["front"]:
                turn = min(turn, st["came"])
    return turn


def behind_the_turn(scheduler, held: Sequence[Any], clock: Callable[[], float] = time.perf_counter) -> List[Any]:
    """Who is not let in for a picture that has its turn: everybody in the queue who asked behind it. Those who run end, and it finds the server empty at the latest. Whoever is no longer in the queue is forgotten."""
    waits = getattr(scheduler, "_formhp_vision_air_wait", None)
    if waits is None:
        return []
    wq = scheduler.waiting_queue
    here = {str(r.rid) for r in wq}
    for rid in [k for k in waits if k not in here]:
        del waits[rid]
    turn, has = _turn(scheduler, clock), {id(r) for r in held}
    late = [r for r in wq if _came(r) > turn] if turn != float("inf") else []
    before = getattr(scheduler, "_formhp_vision_air_behind", frozenset())
    scheduler._formhp_vision_air_behind = frozenset(str(r.rid) for r in late)
    if late and not before:
        logger.info("FORMHP-VISION-LEASE AIR-WAIT a picture has its turn: it has waited for %.0f s and more, and nobody runs any more who ran then; whoever asked behind it (%d now) is let in after it", AIR_TURN_S, len(late))
    return [r for r in late if id(r) not in has]


def air_again(scheduler, req: Any, short: AirShort, clock: Callable[[], float] = time.perf_counter) -> Optional[str]:
    """The encode of ``req``'s picture found no room, the experts and the reserve of the user considered. None = it is tried again (:func:`pictures_due`), else why it is refused. It is where the card would not have enough with
    everything gone that can go: that can be reckoned, nobody has to wait for it. Beside others it waits, for they end and their memory is free. Alone on the server it is tried a few times, for what has to move may be on its
    way."""
    waits = getattr(scheduler, "_formhp_vision_air_wait", None)
    if waits is None:
        waits = scheduler._formhp_vision_air_wait = {}
    now, who, rid, free = clock(), _others(scheduler, req), str(req.rid), int(short.air.free_after)
    st = waits.setdefault(rid, {"t0": now, "came": _came(req), "tries": 0, "alone": 0, "said": float("-inf")})
    st.update(who=who, last=now, looked=now, work=short.work, tries=st["tries"] + 1, alone=0 if who else st["alone"] + 1)
    never = never_enough(scheduler, free + max(0, int(short.air.idle_after)), short.work + short.kept)
    if never is not None or (not who and st["alone"] >= AIR_TRIES_ALONE):
        del waits[rid]
        helps = functools.partial(what_helps, short.work, kept_mib=short.kept / vrs.MIB, pixels=short.patches * short.patch ** 2)
        return helps(missing=short.wanted - free) if never is None else f"with nobody else on the server and every expert gone that can go {helps(missing=never, least='at least ')}"
    if now - st["said"] >= 30.0:
        st["said"] = now
        logger.info("FORMHP-VISION-LEASE AIR-WAIT rid=%s: %d MiB are missing for the encode, %s; tried %d time(s) in %.1f s", rid, (short.wanted - free) // int(vrs.MIB),
                    f"it waits for the {len(who)} request(s) that run beside it" if who else "nobody else runs, it is tried once more", st["tries"], now - st["t0"])
    return None


def fetch_ahead(src: vrs.TowerSource) -> threading.Thread:
    """The tower's copy in memory is looked through once, on threads of its own: what the system has swapped out is back in RAM when
    the stage reads it."""
    def look() -> None:
        t0 = time.perf_counter()
        try:
            n = vrs.warm_host_cache(src.path, 0, src.host_bytes, threads=max(1, src.lanes))
            logger.info("%s FETCH-AHEAD %.0f MiB of the tower looked through in %.0f ms (what lay in the swap is back in RAM)", W_STAGE_OK, n / vrs.MIB, (time.perf_counter() - t0) * 1e3)
        except Exception as exc:  # noqa: BLE001 -- the stage reads it itself, only later
            logger.warning("%s FETCH-AHEAD failed (%s: %s): the stage fetches the tower itself", W_STAGE_OK, type(exc).__name__, exc)

    t = threading.Thread(target=look, name="vision-fetch-ahead", daemon=True)
    t.start()
    return t


def lease_waits_for_room(scheduler, pending: Sequence[Any], clock: Callable[[], float] = time.perf_counter) -> bool:
    """True = the image requests of ``pending`` are held out of THIS pass (the stage's own waiting path: they stay queued
    and the next pass asks again). f2j-5 -- the encode's work is paid by the book's pass post (f2i); beside a pass pool that
    a prefill SERIES of another request keeps between its passes the two together can exceed the post, and what exceeds it
    would stand on top of a book whose entries are the card down to its near-OOM floor (device 20.12. "booked now
    32211 of 32607 ... (floor 400)") -- at the tokenizer's ceiling beside the widest kept pool measured (1208 MiB), 183 MiB
    more than the card has. That does not happen: while such a series is in flight the lease WAITS for its end (named,
    counted); once no series is in flight, what is still kept is stock and goes by the pool's own give-back
    (``formhp_pfpool.release``: the next pass cuts a fresh pool; its segments go to the driver at the stage's own
    ``settle_encode_air``, the AIR line, before a victim moves) -- then the encode alone stands inside the post.

    The waiting path is the stage's own (``vision_rank_pass``: held out of the pass like an image whose stage is in flight
    or whose verdict is outstanding). The Qwen lease has no decision of this kind to take over: it does not book its
    encode's work (``TowerFamily.book_work`` False), so it never asks the book.

    Asked only for a family that books its work, on a card whose book has a pass room (``lease_book_room``); everything
    else is staged as before. A work that does not fit the room even alone (a book whose post is smaller than the work)
    is not this function's case: it is staged and named by ``work_book_line`` (the scope's decision on the measured card
    stands)."""
    fam = getattr(scheduler, "_formhp_vision_family", None)
    if fam is None or not getattr(fam, "book_work", False):
        return False
    state = getattr(scheduler, "_formhp_vision_room_wait", None)
    try:
        vc = scheduler.model_config.hf_config.vision_config
        items = [it for r in pending for it in unstaged_items(r)]       # what run_rank_stage sizes (and work_scope books)
        work_mib = float(fam.work(vc, items, None)) / vrs.MIB if items else 0.0
    except Exception as exc:  # noqa: BLE001 -- the stage itself names an image it cannot size
        logger.debug("FORMHP-VISION-LEASE room wait: work unread (%s: %s)", type(exc).__name__, exc)
        return False
    room = lease_book_room(work_mib) if work_mib > 0 else None
    fits = room is None or room["fits"]
    alone = room is None or work_mib <= room["post_mib"] + room["room_mib"]
    if not fits and alone and _series_in_flight(scheduler):
        if state is None:
            state = scheduler._formhp_vision_room_wait = {"t0": clock(), "passes": 0, "said": clock()}
            logger.info("FORMHP-VISION-LEASE WAIT rids=%s work_mib=%.0f beside lent uses {%s} = %.0f MiB of the pass post "
                        "%.0f MiB (room open %.0f): the encode would stand %.0f MiB on top of the book -- it waits for the "
                        "end of the prefill series in flight (the image requests stay queued; text goes on)",
                        [getattr(r, "rid", "?") for r in pending], work_mib,
                        ", ".join(f"{k} {v:.0f}" for k, v in sorted(room["uses"].items())), room["used_mib"],
                        room["post_mib"], room["room_mib"],
                        room["used_mib"] + work_mib - room["post_mib"] - room["room_mib"])
        elif clock() - state["said"] >= 30.0:
            state["said"] = clock()
            logger.warning("FORMHP-VISION-LEASE WAIT still waiting after %.0f s (%d passes) for the prefill series in flight",
                           clock() - state["t0"], state["passes"])
        state["passes"] += 1
        return True
    released = None
    if not fits and alone:
        # no series in flight: the kept pool is stock, not a pass's memory -- it goes, the encode takes the post
        try:
            from flliper.srt import formhp_pfpool as _pp

            released = int(_pp.release(ROOM_RELEASE_WHY))
        except Exception as exc:  # noqa: BLE001
            logger.warning("FORMHP-VISION-LEASE ROOM: the kept pass pool could not be released (%s: %s)", type(exc).__name__, exc)
        after = lease_book_room(work_mib)
        logger.info("FORMHP-VISION-LEASE ROOM kept pass pool released %s MiB (no prefill series in flight; was {%s}) -> work "
                    "%.0f MiB %s", "n/a" if released is None else f"{released / vrs.MIB:.0f}",
                    ", ".join(f"{k} {v:.0f}" for k, v in sorted(room["uses"].items())), work_mib,
                    "inside the pass post" if (after is None or after["fits"]) else "still beside "
                    + ", ".join(f"{k} {v:.0f}" for k, v in sorted(after["uses"].items())))
    if work_mib > 0:
        # nemochonk-422b-1225: experts in lent rows yield to an image: they fill what nobody needs, and go when it is needed. Here, not at the encode: the stage runs in this same pass of
        # the scheduler thread, no tick grows the lend between
        from flliper.srt import formhp_scheduler_hooks as _hooks

        tower_mib = tower_file_mib()
        if not tower_mib and fam.free_room:
            tower_mib = vrs.slab_bytes(c.nbytes for c in getattr(scheduler, "_formhp_vision_lease_ckpt", None) or ()) / vrs.MIB
        taken = sum(taken_mib())                               # (the lend asks the driver alone: what is not the picture's goes on top)
        free = _hooks.lend_give_room(work_mib + tower_mib + taken, "an image (tower + encode)")
        scheduler._formhp_vision_in_free = in_free_room(free, tower_mib, work_mib, taken)
    if state is not None:
        scheduler._formhp_vision_room_wait = None
        logger.info("FORMHP-VISION-LEASE WAIT over after %.0f ms (%d passes) rids=%s%s", (clock() - state["t0"]) * 1e3,
                    state["passes"], [getattr(r, "rid", "?") for r in pending],
                    "" if released is None else "; the kept pass pool went by its give-back")
    return False


def work_window_close(fam: "TowerFamily", work_bytes: Optional[int]) -> None:
    """The encode is over and its work scope is STILL OPEN: the Hauptverteiler reads the peak of this stretch now, beside
    the booking that covered it (``formhp_vram_ledger.close_window`` -- the call a prefill pass makes at its end, "its
    CHUNK-FIT need still booked"). The tower's forward is no forward of the model runner, so no watch of the ledger falls
    into it; without this reading the encode's allocator peak is charged at the NEXT text forward, when the scope is
    closed -- a peak no booking explains in FORMHP-VRAMLEDGER INVENTORY / UNBOOKED. With it the reading travels with its
    scopes (``src=carry:vision lease: encode end ...``, ``open scopes={vision lease: encode work ...} (as booked when the
    window closed)``). A no-op without an armed ledger; never raises (an instrument)."""
    if not work_bytes:
        return
    from flliper.srt import formhp_vram_ledger as _led

    _led.close_window(WORK_WINDOW_WHY)


#: Hidden-wide blocks of all patches alive at the widest moment of the tower's attention step -- MEASURED (f2j). Read off
#: ``models/pixtral.Attention`` it is 15 (residual, norm, q / k / v; the rotation's two fp32 casts 2 x 2, its two complex
#: products 2 x 2, the two casts back); the device says 17: 20.12., first boot of the lease, eight leases of 784 ..
#: 9240 patches -- ``encode_peak_mib`` = pixels + rope table + 16.99 .. 17.01 hidden-wide blocks in the seven warm ones
#: (59.2 / 75.6 / 78.3 / 78.3 / 118.6 / 392.1 / 634.5 MiB) while 15 were booked: 12-13 % of every encode ran unbooked.
PIXTRAL_ATTN_BLOCKS = 17
#: Booked on top of every encode, whatever the image: the FIRST encode of a boot allocated 8.1 MiB more than the warm
#: ones of the same size (86.4 against 78.3 MiB at 1064 patches: 18.95 blocks instead of 17.01 -- one-time work memory of
#: the first forward, not a term of the geometry). Twice the one measurement; a transient, held for the encode only.
PIXTRAL_FIRST_ENCODE_BYTES = 16 << 20


def pixtral_work_bytes(patches: int, *, hidden: int, intermediate: int, heads: int, in_dim: int, out_hidden: int,
                       merge: int, max_side: int, elem: int = 2) -> int:
    """Peak bytes the Pixtral tower's forward (``models/pixtral``: VisionTransformer -> RMSNorm -> PatchMerger -> adapter)
    allocates for ONE image of ``patches`` patches, term by term (h = one hidden-wide block of all patches, i = one
    intermediate-wide block). Held throughout: the pixels and the 2-D rope table with this image's rows. The phases:

    * embed  -- the conv's output, its flattened copy, the pre-norm's output, the gathered rope rows   = 4 h
    * attn   -- ``PIXTRAL_ATTN_BLOCKS`` h at its widest (measured; ONE image runs without a mask: no pair term)
    * ffn    -- residual, norm, w1 out, its SiLU, w3 out, their product                                 = 2 h + 4 i
    * merge  -- the final rows, their norm, the 2 x 2 regrouped copy (h), the merged rows and the adapter's two
                text-wide blocks of patches / merge^2 rows
    plus ``PIXTRAL_FIRST_ENCODE_BYTES``. Only the attention phase is calibrated: with this tower (intermediate = 3 hidden)
    it is the widest by 3 blocks, the others are read off the code and were never the peak on the device. The stage's
    line carries both numbers for every lease (W102 ``encode_peak_mib`` / ``planned_work_mib``): the booking must not be
    below the peak."""
    p = int(patches)
    head_dim = max(2, hidden // max(1, heads))
    h = p * hidden * elem
    i = p * intermediate * elem
    inputs = p * in_dim * elem
    rope = (int(max_side) ** 2 + p) * (head_dim // 2) * 8
    merged = (p // max(1, merge * merge)) * elem
    merge_phase = 3 * h + merged * (hidden + 2 * out_hidden)
    return int(inputs + rope + max(4 * h, PIXTRAL_ATTN_BLOCKS * h, 2 * h + 4 * i, merge_phase) + PIXTRAL_FIRST_ENCODE_BYTES)


def _pixtral_work(vc: Any, items: Sequence[Any], backend: Optional[str]) -> int:
    from flliper.srt.pdflip import vision_victim as vv

    kw = dict(hidden=int(vc.hidden_size), intermediate=int(vc.intermediate_size), heads=int(vc.num_attention_heads),
              in_dim=int(vc.num_channels) * int(vc.patch_size) ** 2, out_hidden=int(vc.out_hidden_size),
              merge=int(vc.spatial_merge_size), max_side=int(vc.image_size) // int(vc.patch_size))
    return max((pixtral_work_bytes(vv.item_patches(it), **kw) for it in items), default=0)


def _build_pixtral_meta(hf_config: Any, device: torch.device) -> Tuple[torch.nn.Module, str]:
    """Mistral Large 5's Pixtral tower, every parameter on meta in bf16 (the checkpoint's dtype). It holds no collective
    and no TP layer: unsharded on any rank. Its attention is torch's own (``models/pixtral.Attention``), ONE image a call
    without a mask -- it reads no ``mm_attention_backend``, so there is no backend to hold for the encode (None)."""
    from flliper.srt.models.mistral_large_5 import MistralLarge5Vision

    with vrs.params_on_meta(), _default_dtype(torch.bfloat16), torch.device(device):
        module = MistralLarge5Vision(hf_config.vision_config, int(hf_config.hidden_size))
    module.eval()
    return module, None


TOWER_FILE_ENV = "FLLIPER_ML5_VISION_FILE"


def tower_file() -> Optional[str]:
    """nemochonk-422b-1223: the tower's tensors in a file of their own -- a quantised export may drop them while its params.json still describes the tower
    (Mia-AiLab's EXL3 of NemoChonk-Flash-422B: 0 of the original's 276 tensors). None = in the checkpoint; a named file that is not there is refused."""
    p = str(os.environ.get(TOWER_FILE_ENV, "") or "").strip()
    if p and not os.path.isfile(p):
        raise FileNotFoundError(f"{TOWER_FILE_ENV}={p}: no such file -- this boot's checkpoint has no vision tower of its own")
    return p or None


PIXTRAL_TOWER = TowerFamily("mistral-pixtral", _pixtral_is_weight, lambda n: n,
                            ("consolidated.safetensors.index.json", "model.safetensors.index.json"), _build_pixtral_meta,
                            _pixtral_work, book_work=True)


def _ds41_work(vc: Any, items: Sequence[Any], backend: Optional[str]) -> int:
    from flliper.srt.models.deepseek_v41_vision import work_bytes
    from flliper.srt.pdflip import vision_victim as vv

    return max((work_bytes(vv.item_patches(it), vc, int(vc.out_hidden_size)) for it in items), default=0)


def _ds41_is_weight(name: str) -> bool:
    from flliper.srt.models.deepseek_v41_vision import is_weight

    return is_weight(name)


def _build_ds41_meta(hf_config: Any, device: torch.device) -> Tuple[torch.nn.Module, Optional[str]]:
    from flliper.srt.models.deepseek_v41_vision import build_meta

    return build_meta(hf_config, device)


#: DeepSeek-V4.1's own encoder (926 MiB): one request at a time, the image's prompt takes the room of the lent rows anyway
DS41_TOWER = TowerFamily("deepseek-v41", _ds41_is_weight, lambda n: n, ("model.safetensors.index.json",), _build_ds41_meta,
                         _ds41_work, book_work=True, source=vrs.SOURCE_RAM, free_room=True, waits_for_seat=True, rows_on_item=True)
_TOWER_FAMILIES: Dict[str, TowerFamily] = {f.name: f for f in (QWEN_TOWER, PIXTRAL_TOWER, DS41_TOWER)}


def tower_family(hf_config: Any) -> TowerFamily:
    """The family ``hf_config.vision_config`` names (``tower_family``); none named = the Qwen3-VL family. An unknown name
    is refused by name -- never the wrong tower's rules."""
    name = getattr(getattr(hf_config, "vision_config", None), "tower_family", None)
    if not name:
        return QWEN_TOWER
    fam = _TOWER_FAMILIES.get(str(name))
    if fam is None:
        raise vrs.VisionRankStageRefused(f"vision_config.tower_family={name!r}: the in-rank stage knows "
                                         f"{sorted(_TOWER_FAMILIES)}")
    return fam


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    """``set_default_torch_dtype`` with the restore on the error path too --
    a scheduler thread left at bf16 would change every later float tensor."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def attention_backend_scope(backend: Optional[str]):
    """Hold ``mm_attention_backend`` at the tower's backend (None: as is)."""
    if not backend:
        return contextlib.nullcontext()
    from flliper.srt.pdflip.vision_stage_boot import _mm_attention_backend

    return _mm_attention_backend(backend)


def build_tower_meta(hf_config: Any, device: torch.device) -> Tuple[torch.nn.Module, str]:
    """The Qwen3-VL-family tower (27B and Qwen4-Exp share the class), every
    parameter on meta in bf16 (the loader's dtype), buffers real on
    ``device``. Returns (module, attention backend); the backend comes from
    the card's shared-memory ceiling (xsn407) and is held again for the
    encode, because the forward reads the global too."""
    fam = tower_family(hf_config)
    if fam.build is not None:
        return fam.build(hf_config, device)    # another family's tower (Mistral Large 5: Pixtral)
    from flliper.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
    from flliper.srt.runtime_context import get_server_args
    from flliper.srt.pdflip.vision_stage_boot import (
        choose_vision_attention_backend,
        smem_optin_for_torch_index,
    )

    idx = device.index if device.index is not None else torch.cuda.current_device()
    backend, why = choose_vision_attention_backend(
        smem_optin_bytes=smem_optin_for_torch_index(idx), card=idx,
        operator_override=get_server_args().mm_attention_backend)
    logger.info("[vision-attn] in-rank torch_index=%d backend=%s -- %s", idx, backend, why)
    # formhp-vision-lease-1026: on the Form B host the TP group of the boot (3 ranks) is gone after the detach and the
    # peers never run model code -- the tower is built unsharded (the upstream DP-encoder construction: tp_size 1 in
    # every Linear / VisionAttention / pos_embed, no collective in its forward), as the resident host tower is.
    from flliper.srt.formhp_vision import VISION_HOST, formhp_vision_role

    unsharded = formhp_vision_role() == VISION_HOST
    with attention_backend_scope(backend), vrs.params_on_meta(), \
            _default_dtype(torch.bfloat16), torch.device(device):
        module = Qwen3VLMoeVisionModel(
            hf_config.vision_config,
            norm_eps=getattr(hf_config, "rms_norm_eps", 1e-6),
            quant_config=None,
            prefix="model.visual",
            use_data_parallel=unsharded,
        )
    module.eval()
    return module, backend


def encode_items(module: torch.nn.Module, items: Sequence[Any]) -> List[torch.Tensor]:
    """``get_image_feature``'s two lines, ONE ITEM AT A TIME (the activation
    peak is one image, what the prefill transient is booked for), each row
    block to the host -- ``attach_precomputed_embeddings`` refuses device
    rows, and host rows outlive the tower."""
    dev = next(module.parameters()).device
    out = []
    _ms = {}
    for _i, it in enumerate(items):
        _t = time.perf_counter()
        if hasattr(it, "has_cuda_ipc_proxy") and it.has_cuda_ipc_proxy():
            it.reconstruct(dev.index if dev.index is not None else 0)
        pixel = torch.as_tensor(it.feature).to(dev, dtype=module.dtype, non_blocking=True)
        grid = torch.as_tensor(it.image_grid_thw).to(dev)
        rows = module(pixel, grid_thw=grid)
        out.append(rows.to("cpu"))
        del pixel, grid, rows
        _k = "first" if _i == 0 else "rest"
        _ms[_k] = _ms.get(_k, 0.0) + (time.perf_counter() - _t) * 1e3
    try:
        module._pdflip_encode_ms = _ms  # (d) instrument, read by run_rank_stage
    except Exception:  # noqa: BLE001
        pass
    return out


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------


def _nvml_index_of(torch_index: int) -> Optional[int]:
    """NVML index of a torch device, by UUID (never by ordinal)."""
    try:
        from flliper.srt.planner.device_map import norm_uuid
        from flliper.srt.registry.nvml import nvml_session

        want = norm_uuid(torch.cuda.get_device_properties(torch_index).uuid)
        with nvml_session() as pynvml:
            for i in range(int(pynvml.nvmlDeviceGetCount())):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                if norm_uuid(pynvml.nvmlDeviceGetUUID(h)) == want:
                    return i
    except Exception:  # noqa: BLE001 -- unmeasured is reported as n/a
        return None
    return None


def own_card_bytes(device: torch.device) -> Optional[int]:
    """This process's bytes on the card (NVML, per process)."""
    if device.type != "cuda":
        return None
    idx = _nvml_index_of(device.index if device.index is not None else torch.cuda.current_device())
    if idx is None:
        return None
    try:
        from flliper.srt.pdflip.vision_stage_service import own_process_bytes_on_card

        return own_process_bytes_on_card(idx)
    except Exception:  # noqa: BLE001
        return None


def own_torch_bytes(device: torch.device) -> Optional[int]:
    """Bytes this process's tensors hold on the card (torch allocator,
    allocated -- not the cached-but-free segments)."""
    if device.type != "cuda":
        return None
    try:
        return int(torch.cuda.memory_allocated(device))
    except Exception:  # noqa: BLE001
        return None


@dataclass(frozen=True)
class Survivor:
    """One allocator block live after the teardown that was not live before
    the build. ``segment_bytes`` is the cudaMalloc segment it sits in: a live
    block keeps its whole segment from ``empty_cache`` -- a 1-10 MiB request
    is served from a 20 MiB large-buffer segment, which is the NVML
    ``vram_residue_mib=+18/+20`` of the 0928 NF boots."""

    address: int
    size: int
    stream: int
    segment_bytes: int
    segment_type: str
    new_segment: bool
    own: bool


def live_blocks(device: torch.device, snapshot: Optional[Callable[[], Any]] = None
                ) -> Optional[Dict[str, Any]]:
    """{"blocks": {address: (size, stream, segment_bytes, segment_type,
    segment_address)}, "segments": {segment_address}} of every ACTIVE block of
    this process on ``device`` (the caching allocator's own snapshot, every
    pool), or None when it cannot be taken. Host bookkeeping only."""
    if device.type != "cuda" and snapshot is None:
        return None
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        segs = (snapshot or torch.cuda.memory_snapshot)()
    except Exception:  # noqa: BLE001 -- unmeasured is reported as n/a
        return None
    blocks: Dict[int, Tuple[int, int, int, str, int]] = {}
    seg_addrs = set()
    for seg in segs or ():
        if int(seg.get("device", idx)) != int(idx):
            continue
        base = int(seg.get("address", 0))
        seg_addrs.add(base)
        total = int(seg.get("total_size", 0))
        stype = str(seg.get("segment_type", "?"))
        stream = int(seg.get("stream", 0) or 0)
        off = 0
        for b in seg.get("blocks", ()) or ():
            size = int(b.get("size", 0))
            addr = int(b.get("address", base + off))
            off += size
            if str(b.get("state", "")) == "active_allocated":
                blocks[addr] = (size, stream, total, stype, base)
    return {"blocks": blocks, "segments": seg_addrs}


def stage_survivors(before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]],
                    own_streams: Sequence[int]) -> Optional[List[Survivor]]:
    """The blocks live after the teardown that were not live (at that address
    and size) before the build; ``own`` = allocated on a stream the stage ran
    on. None when either snapshot is missing."""
    if before is None or after is None:
        return None
    b0 = before["blocks"]
    own = {int(s) for s in own_streams if s is not None}
    out = []
    for addr, (size, stream, total, stype, base) in sorted(after["blocks"].items()):
        prev = b0.get(addr)
        if prev is not None and prev[0] == size:
            continue
        out.append(Survivor(address=addr, size=size, stream=stream, segment_bytes=total,
                            segment_type=stype, new_segment=base not in before["segments"],
                            own=stream in own))
    return out


def note_survivors(out: "StageOutcome", survivors: Optional[List[Survivor]]) -> None:
    if survivors is None:
        return
    out.survivors = list(survivors)
    out.own_residue_bytes = sum(s.size for s in survivors if s.own)
    out.foreign_residue_bytes = sum(s.size for s in survivors if not s.own)


def _stream_id(stream: Any) -> Optional[int]:
    try:
        return int(stream.cuda_stream) if stream is not None else None
    except Exception:  # noqa: BLE001
        return None


def _fmt_survivors(survivors: Sequence[Survivor], limit: int = 6) -> str:
    parts = [f"{s.size / vrs.MIB:.1f}MiB@{'own' if s.own else 'foreign'}:stream=0x{s.stream:x}"
             f":seg={s.segment_bytes / vrs.MIB:.0f}MiB/{s.segment_type}"
             f"{'/new' if s.new_segment else ''}" for s in survivors[:limit]]
    if len(survivors) > limit:
        parts.append(f"+{len(survivors) - limit} more")
    return ", ".join(parts)


def host_bytes() -> Tuple[Optional[int], Optional[int]]:
    """(cgroup memory.current, this process's RssAnon) in bytes, or None."""
    cur = anon = None
    try:
        with open("/proc/self/cgroup") as fh:
            rel = fh.read().strip().split("::", 1)[-1]
        with open(os.path.join("/sys/fs/cgroup" + rel, "memory.current")) as fh:
            cur = int(fh.read())
    except Exception:  # noqa: BLE001
        cur = None
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("RssAnon:"):
                    anon = int(line.split()[1]) * 1024
                    break
    except Exception:  # noqa: BLE001
        anon = None
    return cur, anon


def _mib_or_na(v: Optional[int]) -> str:
    return "n/a" if v is None else f"{v / vrs.MIB:+.1f}"


def _delta_mib(a: Optional[int], b: Optional[int]) -> str:
    return "n/a" if a is None or b is None else f"{(b - a) / vrs.MIB:+.1f}"


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------


@dataclass
class StageOutcome:
    ok: bool = True
    code: str = W_STAGE_OK
    detail: str = ""
    items: int = 0
    tail_pages: int = 0
    num_pages: int = 0
    tower_bytes: int = 0
    read_bytes: int = 0
    direct: bool = False
    residue_bytes: Optional[int] = None
    #: 29.09.: the stage's OWN residue -- torch.cuda.memory_allocated after the
    #: teardown minus before the build. W110 judges this one: the NVML process
    #: delta (residue_bytes) also moves when the caching allocator keeps a
    #: segment or cuBLAS/cuDNN create a workspace on the first encode (z30j
    #: run=1: NVML +44.0 MiB with every tower tensor released), which is not a
    #: teardown leak. The NVML figure stays in the line as vram_residue_mib.
    torch_residue_bytes: Optional[int] = None
    #: W110 F10-Rest (29.09.): the torch delta is PROCESS-wide -- every thread
    #: of PP0 allocates from the same device counter, and in the async form
    #: whole forward passes run inside the window. The allocator snapshot
    #: before the build and after the teardown names the blocks that survived
    #: (``Survivor``); a block on one of the stage's own streams is the
    #: stage's residue (W110), one on any other stream is foreign (W110b).
    survivors: List["Survivor"] = field(default_factory=list)
    own_residue_bytes: Optional[int] = None
    foreign_residue_bytes: Optional[int] = None
    #: H125: where the tower sat (kvtail | free) and where it came from
    place: str = ""
    source: str = ""
    card: Optional[int] = None
    host_current_delta: str = "n/a"
    host_anon_delta: str = "n/a"
    legs_ms: Dict[str, float] = field(default_factory=dict)
    #: 02.10. (dashboard phase list, rank_timing.note_vision_run): each leg's
    #: wall-clock (start, end) -- legs_ms keeps the perf_counter durations
    legs_wall: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    teardown_ms: Dict[str, float] = field(default_factory=dict)
    encode_ms: Dict[str, float] = field(default_factory=dict)
    #: 27B review of H125e: the wait for PP0's last forward before a tower in
    #: free VRAM (None: not asked -- the tower sat on the KV tail)
    sync_ms: Optional[float] = None
    #: VISION-GC-SKIP-1002: "skipped" (every tower tensor dead after the
    #: strip) | "full" (gc.collect ran) | "" (nothing built); the tensors
    #: still alive after the strip, before any gc
    gc_mode: str = ""
    gc_alive: int = 0
    #: VISION-LOAD-WARM-1002: bytes the read took from the host cache, and
    #: whether the tower's index came from the per-rank cache
    cached_bytes: int = 0
    index_cached: bool = False
    #: VISION-WEIGHTS: the W102 additions of a weights stage, the checksum
    #: verdict, the encode's measured allocator peak vs its planned work, the
    #: host-RAM line, and -- non-empty = W110c -- the FATAL non-return
    victim_fields: str = ""
    checksum: str = ""
    encode_peak_bytes: Optional[int] = None
    planned_work_bytes: Optional[int] = None
    #: the encode found no room (None = something else, or nothing, was wrong)
    air_short: Optional["AirShort"] = None
    #: the load leg: ms out of RAM or off the drive, ms of the copies on the card's clock, ms the reader waited for the card
    load_ms: Dict[str, float] = field(default_factory=dict)
    victim_host_line: str = ""
    fatal: str = ""
    #: formhp-vision-lease-1026: the lent bytes / segments of a weights stage (the FORMHP-VISION-LEASE line)
    victim_bytes: int = 0
    victim_segments: int = 0


class _StageDeadline(vrs.VisionRankStageRefused):
    """W109: the stage's deadline passed between two legs."""


def _check_deadline(deadline_s: Optional[float], t_start: float, clock: Callable[[], float],
                    leg: str) -> None:
    """Plan §6.3: the deadline is checked only BETWEEN legs, never before the
    victims' return (that runs in the finally regardless)."""
    if deadline_s is not None and clock() - t_start > deadline_s:
        raise _StageDeadline(f"{W_TIMEOUT}: {deadline_s:.1f} s passed before the {leg} leg")


def planned_work(fam: "TowerFamily", hf_config: Any, items: Sequence[Any], backend: Optional[str]) -> Optional[int]:
    """Bytes the encode of the largest of ``items`` works in (``TowerFamily.work``), for the books; None = it cannot be said, which is named and stops no image."""
    vc = getattr(hf_config, "vision_config", None)
    if vc is None or not items:
        return None
    try:
        return int(fam.work(vc, items, backend))
    except Exception as exc:  # noqa: BLE001 -- the encode ran in this place before anybody asked for its size
        logger.warning("FORMHP-VISION-LEASE: the encode's work memory cannot be sized (%s: %s), it runs unbooked", type(exc).__name__, exc)
        return None


def _weights_lease(scheduler, module, items, backend, hf_config, device, victims, air, clock, out):
    """VISION-WEIGHTS (hook 2/4): wait for PP0's forward, return the idle
    cache and check the encode's work memory (computed from the real image)
    against the driver's free memory (``settle_encode_air``), then borrow the
    victims (W105b/W111b before any byte moved)."""
    from flliper.srt.pdflip import vision_victim as vv

    out.sync_ms = wait_pp0_forward(scheduler, clock)
    if victims is None:
        raise vv.VisionVictimPlanRefused(f"{vv.W_VICTIM_PLAN_REFUSED}: no victim source armed on PP0")
    vc = getattr(hf_config, "vision_config", None)
    if vc is not None and items:
        out.planned_work_bytes = tower_family(hf_config).work(vc, items, backend)
        patches = max(vv.item_patches(it) for it in items)
        reading, kept, coming = air_of_one_moment(device, air=air, clock=clock)
        beside = out.planned_work_bytes + int((kept + coming) * vrs.MIB)                                  # (the household asks the driver alone: what is not the picture's goes on top of its need)
        if beside + int(FREE_LEFT_MIB * vrs.MIB) > reading.free_after:
            from flliper.srt import formhp_scheduler_hooks as _hooks

            if _hooks.room_for_a_picture(scheduler, beside):
                reading, kept, coming = air_of_one_moment(device, air=air, clock=clock)
        short = AirShort(int(out.planned_work_bytes), int(kept * vrs.MIB), int(coming * vrs.MIB), reading, patches, int(getattr(vc, "patch_size", 16) or 16), backend)
        why = short.why()
        logger.info("%s AIR %s work_mib=%.0f patches=%d kept_for_others_mib=%.0f seat_pages_coming_mib=%.0f verdict=%s", W_STAGE_OK, reading.fields(),
                    out.planned_work_bytes / vrs.MIB, patches, kept, coming, "fits" if not why else vv.W_VICTIM_SHORT)
        if why:
            out.air_short = short
            raise vv.VisionVictimShort(why)
    # the scheduler's own stream was synchronized at the top of the reserve
    # leg, PP0's forward_stream just above: nothing queued reads a victim
    return vv.VictimLease.open(victims, module, clock=clock)


def _close_lease(out: "StageOutcome", lease, device: torch.device, run: int) -> None:
    """VISION-WEIGHTS (hook 3/4): the victims back -- FIRST in the teardown,
    before any teardown step can raise; a failed return is W110c, fatal."""
    sync = (lambda: torch.cuda.current_stream(device).synchronize()) if device.type == "cuda" else None
    why = lease.close(sync=sync)
    # the fatal verdict is written FIRST: nothing below (the field lines, the
    # teardown, the residue reads) may lose it -- and the caller's ``outcome``
    # object outlives a raise out of ``run_rank_stage`` (review S1)
    out.checksum = "ok" if why is None else "MISMATCH" if "MISMATCH" in why else "FAILED"
    if why is not None:
        out.ok = False
        out.code = why.split(":", 1)[0]
        out.fatal = why
        out.detail = f"{why}; {out.detail}" if out.detail else why
    out.legs_ms.update({k: lease.legs_ms[k] for k in ("stash", "restore", "verify") if k in lease.legs_ms})
    out.victim_fields = lease.fields()
    out.victim_host_line = lease.host_line(run)
    out.victim_bytes = int(lease.plan.victim_bytes)
    out.victim_segments = len(lease.plan.segments)


def wait_pp0_forward(scheduler, clock: Callable[[], float] = time.perf_counter) -> float:
    """Wait for the forward PP0 last launched. Without the drain (H125e) the
    stage can run while that forward is still on the card: its workspace comes
    from the caching allocator, so a tower in free VRAM would stack its
    transient on top of it. On the KV tail the tower only takes pages no batch
    owns and nothing stacks. The forward runs on ``forward_stream``, not on
    the scheduler's current stream, so the current-stream sync does not cover
    it. Returns the wait in ms."""
    stream = getattr(scheduler, "forward_stream", None)
    t0 = clock()
    if stream is not None:
        stream.synchronize()
    return (clock() - t0) * 1e3


def card_air(device: torch.device) -> Tuple[int, int]:
    """(cudaMemGetInfo free, this process's reserved-but-unallocated cache)."""
    free, _total = torch.cuda.mem_get_info(device)
    idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return int(free), int(idle)


def settle_encode_air(device: torch.device, *, air: Callable[[torch.device], Tuple[int, int]],
                      clock: Callable[[], float] = time.perf_counter) -> "EncodeAir":
    """VISION-WEIGHTS (metal 10.10., jzmxnp INT8 flip 4096x4096): the encode's air, honestly.

    The idle cache counted as air although it lay in pieces smaller than the
    encode's largest tensor (W107 OOM behind a passed check, see
    ``vision_victim.EncodeAir``). ``empty_cache`` returns every wholly unused
    cached segment to the driver; the air is measured again after it.

    Only on the weights path, after ``wait_pp0_forward`` (PP0's workspace is
    back in the cache) and BEFORE ``VictimLease.open``: no victim view exists
    yet, and between here and the encode only small checksum temporaries are
    allocated (the load's bounce buffers are pinned HOST memory). Safe for the
    rank's memory by the allocator's own semantics (torch 2.11
    ``CUDACachingAllocator.cpp`` ``release_cached_blocks``/``release_blocks``):
    only unsplit blocks with no live allocation are freed, so weight storages
    and every tensor in use stay where they are; a CUDA-graph private pool is
    released only once it is in ``graph_pools_freeable`` (use_count 0, no graph
    left on it), so the captured graphs' pools stay untouched. The stage's
    teardown already calls ``empty_cache`` on the same rank in the same state.
    On a CPU device ``torch.cuda.empty_cache`` is a no-op (CUDA uninitialized)."""
    from flliper.srt.pdflip import vision_victim as vv

    free0, idle0 = air(device)
    t0 = clock()
    torch.cuda.empty_cache()
    ms = (clock() - t0) * 1e3
    free1, idle1 = air(device)
    return vv.EncodeAir(free_before=int(free0), idle_before=int(idle0), free_after=int(free1),
                        idle_after=int(idle1), empty_cache_ms=ms)


def air_of_one_moment(device: torch.device, *, air: Callable[[torch.device], Tuple[int, int]], clock: Callable[[], float] = time.perf_counter) -> Tuple["EncodeAir", float, float]:
    """(the card's air, MiB the user keeps of it, MiB the pages of a seat take in the next moment). The page thread works beside this one: what it lays between the two readings is missing in the driver's figure and was still
    counted as on its way, taken off twice. Both are read again then."""
    for _ in range(4):
        kept, coming = taken_mib()
        reading = settle_encode_air(device, air=air, clock=clock)
        if taken_mib()[1] == coming:
            break
    return reading, kept, coming


def run_rank_stage(scheduler, reqs: Sequence[Any], *, model_dir: str, hf_config: Any,
                   device: torch.device,
                   build: Callable[[Any, torch.device], Tuple[torch.nn.Module, str]] = build_tower_meta,
                   encode: Callable[[torch.nn.Module, Sequence[Any]], List[torch.Tensor]] = encode_items,
                   clock: Callable[[], float] = time.perf_counter,
                   place: str = vrs.PLACE_KVTAIL,
                   source: Optional[vrs.TowerSource] = None,
                   air: Callable[[torch.device], Tuple[int, int]] = card_air,
                   victims: Optional[Any] = None,
                   deadline_s: Optional[float] = None,
                   outcome: Optional["StageOutcome"] = None) -> StageOutcome:
    """One tower load for all ``reqs``. Never raises: the verdict is the
    outcome. The teardown runs on every path, and the residue is measured
    only after the failure (and its traceback, which pins the forward's
    activations) is gone. ``victims`` (place=weights): the armed victim
    source; ``deadline_s``: checked only between legs (W109). ``outcome``:
    the caller's own outcome object, filled in place -- if the teardown or
    a residue read still raises AFTER the victims' return failed (W110c),
    the caller reads ``outcome.fatal`` from it and the crash-stop is not
    lost with the exception (review S1)."""
    from flliper.srt.layers.rotary_embedding import factory as rope_factory
    from flliper.srt.pdflip import vision_victim as vv

    out = outcome if outcome is not None else StageOutcome()
    lease = None
    t_stage0 = clock()
    try:
        fam = tower_family(hf_config)
    except vrs.VisionRankStageRefused as exc:
        out.ok, out.code, out.detail = False, W_LOAD, f"family: {exc}"
        return out
    items = [it for r in reqs for it in unstaged_items(r)]
    out.items = len(items)
    allocator = scheduler.token_to_kv_pool_allocator
    out.num_pages = vrs._allocator_num_pages(allocator)
    page_size = int(getattr(allocator, "page_size", 1) or 1)
    rope_keys = set(rope_factory._ROPE_DICT)
    own0, host0 = own_card_bytes(device), host_bytes()
    torch0 = own_torch_bytes(device)
    touched = False  # did the build start (anything to release)?
    module = res = views = plan = rows = slab = None
    booked = False                                         # the tower stands in the books as memory of its own (place=free)
    on_card = device.type == "cuda"
    # W110 F10-Rest: the allocator's live blocks before the build and the
    # streams the stage allocates on (the scheduler's current one; the read
    # stream joins below) -- the survivors are judged against these
    blocks0 = live_blocks(device) if on_card else None
    own_streams = [_stream_id(torch.cuda.current_stream(device))] if on_card else []
    # 02.10.: the live leg and each leg's wall clock for the dashboard (IPC via
    # rankstats ``vision``); a handful of dict operations, no sync
    run_no = int(getattr(scheduler, "_pdflip_vision_runs", 0) or 0)
    rids = [str(getattr(r, "rid", "?")) for r in reqs]

    def _enter(name: str) -> float:
        w = time.time()
        rank_timing.note_vision_leg(run_no, name, rids, w)
        return w

    leg, t0 = "items", clock()
    w0 = _enter("build")
    try:
        try:
            non_image = [it for it in items if not it.is_image()]
            if non_image:
                raise vrs.VisionRankStageRefused(
                    f"{len(non_image)} non-image item(s) ({non_image[0].modality}); the "
                    "transient stage encodes images only")
            leg = "build"
            touched = True
            module, backend = build(hf_config, device)
            sizes = [p.numel() * p.element_size() for _, p in module.named_parameters()]
            out.tower_bytes = sum(sizes)
            buffers = pages = None
            tail_why = ""
            if place not in (vrs.PLACE_FREE, vrs.PLACE_WEIGHTS):
                try:
                    buffers = vrs.attention_kv_buffers(allocator.get_kvcache())
                    pages = vrs.slots_for(sizes, buffers, out.num_pages, page_size)
                except vrs.VisionRankStageRefused as exc:
                    if place == vrs.PLACE_KVTAIL:
                        raise
                    tail_why = f"no KV tail to place on ({exc})"
            out.legs_ms["build"] = (clock() - t0) * 1e3
            out.legs_wall["build"] = (w0, time.time())
            leg, t0 = "reserve", clock()
            w0 = _enter("reserve")
            if on_card:
                # A freed page may still be read by forward work queued before
                # it was freed; nothing of the tower lands on it before that
                # is done. The scheduler's own stream, not the device: another
                # stream's collective may legitimately wait on a peer.
                torch.cuda.current_stream(device).synchronize()
            if pages is not None:
                res = vrs.reserve_tail_pages(allocator, pages)
                if res is None:
                    tail_why = (f"the KV tail ({pages} of {out.num_pages} pages for "
                                f"{out.tower_bytes / vrs.MIB:.0f} MiB of tower) is not wholly "
                                "free on PP0")
            if place == vrs.PLACE_WEIGHTS:
                lease = _weights_lease(scheduler, module, items, backend, hf_config, device,
                                       victims, air, clock, out)
                out.place = vrs.PLACE_WEIGHTS
                segments = None
            elif res is not None:
                out.place = vrs.PLACE_KVTAIL
                out.tail_pages = res.pages
                segments = vrs.tail_segments(buffers, res, out.num_pages)
            elif place == vrs.PLACE_KVTAIL:
                raise vrs.VisionRankStageRefused(tail_why)
            else:
                # H125: the card's own air, when the tail is not wholly free
                # (auto) or by choice (free). Refused by name when it does not
                # fit -- never a partial placement, never an eviction. Wait for
                # PP0's in-flight forward first, so the air is read after its
                # workspace went back to the cache.
                out.sync_ms = wait_pp0_forward(scheduler, clock)
                need = vrs.slab_bytes(sizes)
                card_free, cache_idle = air(device)
                fits, why = vrs.free_vram_verdict(need, card_free, cache_idle)
                if not fits:
                    raise vrs.VisionRankStageRefused(
                        (f"{tail_why}; " if tail_why else "") + f"free VRAM too small: {why}")
                booked = True
                tower_hold(need)
                slab = torch.empty(need, dtype=torch.uint8, device=device)
                tower_hold(need, stands=True)
                out.place = vrs.PLACE_FREE
                segments = [slab]
                logger.info("%s place=free on PP0 (%s)%s", W_STAGE_OK, why,
                            f" -- {tail_why}" if tail_why else "")
            if lease is None:                              # (a lease has asked for it, and asked the card)
                out.planned_work_bytes = planned_work(fam, hf_config, items, backend)
            out.legs_wall["reserve"] = (w0, time.time())
            _check_deadline(deadline_s, t_stage0, clock, "load")
            leg, t0 = "load", clock()
            w0 = _enter("load")
            views = vrs.place_parameters(
                module, lease.slab() if lease is not None else vrs.SlabAllocator(segments))
            segments = None
            # VISION-LOAD-WARM-1002: the 47-shard index + header once per rank
            shard, ck_tensors, out.index_cached = vrs.tower_index(
                model_dir, fam.find_shard, fam.is_weight, fam.index_names)
            ck_name = fam.param_name
            if lease is not None:  # VISION-WEIGHTS: a row-split tower (AP2) reads its pieces
                ck_tensors, ck_name = vv.split_checkpoint(ck_tensors, lease.split, fam.param_name)
            plan = vrs.plan_checkpoint_into(views, ck_tensors, ck_name)
            src = source if source is not None else vrs.disk_source(shard)
            if src.kind == vrs.SOURCE_RAM and not os.path.exists(src.path):
                # the image left (a cleaned /dev/shm): staged again, named, and
                # the disk read is paid inside this leg
                logger.warning("%s RAM image %s is gone -- staging it again from %s",
                               W_LOAD, src.path, shard)
                src = vrs.stage_tower_to_ram(
                    shard, vrs.checkpoint_tensors(shard, fam.is_weight),
                    os.path.dirname(src.path))
                if scheduler is not None and getattr(scheduler, "_pdflip_vision_source", None) is not None:
                    scheduler._pdflip_vision_source = src
            out.source = src.kind
            stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
            own_streams.append(_stream_id(stream))
            rep = vrs.read_into(src.path, vrs.shift_plan(plan, src.shift), stream=stream,
                                direct=src.direct, cached_first=load_warm_on(), lanes=src.lanes)
            out.read_bytes, out.direct = rep.bytes_read, rep.direct
            out.load_ms = {"fetch": rep.fetch_ms, "copy": rep.copy_ms, "waited": rep.wait_ms}
            out.cached_bytes = rep.cached_bytes
            out.legs_ms["load"] = (clock() - t0) * 1e3
            out.legs_wall["load"] = (w0, time.time())
            _check_deadline(deadline_s, t_stage0, clock, "encode")
            leg, t0 = "encode", clock()
            w0 = _enter("encode")
            peak0 = vv.encode_peak_start(device) if lease is not None or booked else None
            with work_scope(fam, out.planned_work_bytes, measured=lease is None), torch.inference_mode(), attention_backend_scope(backend):
                work_book_line(fam, out.planned_work_bytes)       # what the booking stands on, while the scope is open
                rows = encode(module, items)
                work_window_close(fam, out.planned_work_bytes)   # the ledger reads this stretch's peak under its booking
            if peak0 is not None:
                out.encode_peak_bytes = vv.encode_peak_since(device, peak0)
            # (d): the encode's first item vs the rest (a cold first kernel
            # load shows as first >> per-item rest); encode_items fills it
            out.encode_ms = dict(getattr(module, "_pdflip_encode_ms", {}) or {})
            # Plain tensors, as the tokenizer-process stage handed on: an
            # inference tensor would refuse a later in-place use outside
            # inference mode.
            rows = [r.clone() if r.is_inference() else r for r in rows]
            out.legs_ms["encode"] = (clock() - t0) * 1e3
            out.legs_wall["encode"] = (w0, time.time())
            leg, t0 = "attach", clock()
            w0 = _enter("attach")
            attach_precomputed_embeddings(items, rows, expected_width=int(module.out_hidden_size))
            emb_cache_store(items)  # S66c: kept by content hash for the next turn
            out.legs_ms["attach"] = (clock() - t0) * 1e3
            out.legs_wall["attach"] = (w0, time.time())
        except Exception as exc:  # noqa: BLE001 -- every seam is a named verdict
            out.ok = False
            out.code = (W_NO_ROOM if leg == "reserve"
                        else W_ENCODE if leg in ("items", "encode", "attach") else W_LOAD)
            if isinstance(exc, (vv.VisionVictimShort, vv.VisionVictimPlanRefused, _StageDeadline)):
                out.code = (vv.W_VICTIM_SHORT if isinstance(exc, vv.VisionVictimShort)
                            else vv.W_VICTIM_PLAN_REFUSED if isinstance(exc, vv.VisionVictimPlanRefused)
                            else W_TIMEOUT)
            out.detail = f"{leg}: {type(exc).__name__}: {exc}"
    finally:
        if lease is not None:  # VISION-WEIGHTS: the victims back FIRST (plan §6.1/6.2)
            _close_lease(out, lease, device, int(getattr(scheduler, "_pdflip_vision_runs", 0) or 0))
            lease = None
        t0 = clock()
        # VISION-GC-SKIP (AP5): every tensor the tower held, weakly -- on a
        # weights stage the full gc.collect runs only when one of them is
        # still alive after the strip (a cycle or a traceback holds it)
        refs = [weakref.ref(v) for v in (views or {}).values() if isinstance(v, torch.Tensor)]
        if slab is not None:
            refs.append(weakref.ref(slab))
        w0 = _enter("teardown")
        # VISION-GC-SKIP-1002: every tensor the tower held, weakly -- the full
        # gc.collect below runs only when one of them is still alive after
        # the strip (a cycle or a traceback holds it)
        refs = [] if slab is None else [weakref.ref(slab)]
        refs.extend(weakref.ref(v) for v in (views or {}).values() if isinstance(v, torch.Tensor))
        views = plan = rows = segments = slab = None
        if module is not None:
            refs.extend(_strip_module(module))
        module = None
        for key in set(rope_factory._ROPE_DICT) - rope_keys:
            rope_factory._ROPE_DICT.pop(key, None)
        _tg = clock()
        if touched:
            out.gc_alive = sum(1 for r in refs if r() is not None)
            # 27B weights stage: the skip as ported (AP5); every other place: NF VISION-GC-SKIP-1002 (switch)
            if out.ok and out.gc_alive == 0 and (place == vrs.PLACE_WEIGHTS or gc_skip_on()):
                out.gc_mode = "skipped"
            else:
                gc.collect()
                out.gc_mode = "full"
        _ts = clock()
        if on_card and touched:
            # The encode ran on this stream and the read's copies are already
            # joined (read_into waits on its events): nothing reads the views
            # once this returns.
            torch.cuda.current_stream(device).synchronize()
        _tr = clock()
        if res is not None:
            vrs.return_tail_pages(allocator, res)
        _te = clock()
        if on_card and touched:
            torch.cuda.empty_cache()
        if booked:
            tower_hold(0)
        _t1 = clock()
        out.legs_ms["teardown"] = (_t1 - t0) * 1e3
        out.legs_wall["teardown"] = (w0, time.time())
        # (d) Befund 28.09.: where the 370-470 ms teardown goes (strip, gc,
        # stream sync, tail return, empty_cache) -- instrument only.
        out.teardown_ms = {"strip": (_tg - t0) * 1e3, "gc": (_ts - _tg) * 1e3,
                           "sync": (_tr - _ts) * 1e3, "tail": (_te - _tr) * 1e3,
                           "empty_cache": (_t1 - _te) * 1e3}
    own1, host1 = own_card_bytes(device), host_bytes()
    if own0 is not None and own1 is not None:
        out.residue_bytes = own1 - own0
    torch1 = own_torch_bytes(device)
    if torch0 is not None and torch1 is not None:
        out.torch_residue_bytes = torch1 - torch0
    if on_card:
        note_survivors(out, stage_survivors(blocks0, live_blocks(device), own_streams))
    out.host_current_delta = _delta_mib(host0[0], host1[0])
    out.host_anon_delta = _delta_mib(host0[1], host1[1])
    return out


def _strip_module(module: torch.nn.Module) -> List["weakref.ref"]:
    """Drop every parameter (the views), buffer (the rope cache) and plain
    tensor attribute the tower holds; the module object itself may live on
    in a cycle (graph_runners -> module) until a gc, empty. Returns a weak
    reference to each tensor dropped (VISION-GC-SKIP-1002: all dead = no
    tensor of the tower survives, the full ``gc.collect`` is not needed)."""
    refs: List[weakref.ref] = []

    def _drop(t: Any) -> None:
        if isinstance(t, torch.Tensor):
            try:
                refs.append(weakref.ref(t))
            except TypeError:  # pragma: no cover -- every torch.Tensor is weakref-able
                pass

    for mod in list(module.modules()):
        for name in list(mod._parameters):
            _drop(mod._parameters[name])
            mod._parameters[name] = None
        for name in list(mod._buffers):
            _drop(mod._buffers[name])
            mod._buffers[name] = None
        for name, val in list(vars(mod).items()):
            if isinstance(val, torch.Tensor):
                _drop(val)
                setattr(mod, name, None)
    return refs


def gc_skip_on() -> bool:
    """VISION-GC-SKIP-1002 (default on): the teardown skips the full
    ``gc.collect`` when every tensor of the tower is already dead."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_PDFLIP_ENABLE_VISION_GC_SKIP.get())


def load_warm_on() -> bool:
    """VISION-LOAD-WARM-1002 (default on): the front warms the host cache with
    the tower extent at an image arrival; the stage reads each chunk from that
    cache when it holds it whole (``RWF_NOWAIT``), else O_DIRECT as before."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_PDFLIP_ENABLE_VISION_LOAD_WARM.get())


def log_outcome(out: StageOutcome, rids: Sequence[str], run: int) -> None:
    # 02.10.: the stage as IPC (rankstats ``vision``) for the dashboard phase list
    rank_timing.note_vision_run(run, ok=out.ok, code=out.code, rids=rids, legs_wall=out.legs_wall,
                                legs_ms=out.legs_ms, tower_bytes=out.tower_bytes,
                                place=out.place, card=out.card)
    legs = ", ".join(f"{k} {v:.0f}" for k, v in out.legs_ms.items())
    residue = "n/a" if out.residue_bytes is None else f"{out.residue_bytes / vrs.MIB:+.1f}"
    torch_res = ("n/a" if out.torch_residue_bytes is None
                 else f"{out.torch_residue_bytes / vrs.MIB:+.1f}")
    sync = "n/a" if out.sync_ms is None else f"{out.sync_ms:.1f}"
    line = (f"run={run} rank=PP0 requests={len(rids)} items={out.items} "
            f"place={out.place or 'none'} source={out.source or 'none'} "
            f"card={'n/a' if out.card is None else f'nvml{out.card}'} "
            f"tail_pages={out.tail_pages}/{out.num_pages} tower_mib={out.tower_bytes / vrs.MIB:.1f} "
            f"read={('O_DIRECT' if out.direct else 'BUFFERED') if out.read_bytes else 'none'} "
            f"read_mib={out.read_bytes / vrs.MIB:.1f} "
            f"legs_ms=({legs}) sync_ms={sync} vram_residue_mib={residue} "
            f"torch_residue_mib={torch_res} "
            f"own_residue_mib={_mib_or_na(out.own_residue_bytes)} "
            f"foreign_residue_mib={_mib_or_na(out.foreign_residue_bytes)} "
            f"host_current_delta_mib={out.host_current_delta} host_anon_delta_mib={out.host_anon_delta}")
    if out.encode_ms or out.teardown_ms:  # (d) Befund 28.09.: the two long legs, split
        line += " encode_split_ms=(%s) teardown_split_ms=(%s)" % (
            ", ".join(f"{k} {v:.0f}" for k, v in out.encode_ms.items()),
            ", ".join(f"{k} {v:.0f}" for k, v in out.teardown_ms.items()))
    if out.load_ms:
        line += " load_split_ms=(%s)" % ", ".join(f"{k} {v:.0f}" for k, v in out.load_ms.items())
    if out.gc_mode or out.read_bytes:
        # VISION-GC-SKIP-1002 / VISION-LOAD-WARM-1002
        line += (f" gc={out.gc_mode or 'none'} gc_alive={out.gc_alive} "
                 f"read_cached_mib={out.cached_bytes / vrs.MIB:.1f} "
                 f"index={'cached' if out.index_cached else 'parsed'}")
    if out.place == vrs.PLACE_FREE:                        # tower_mib and this work stand in the distributor's books meanwhile
        line += f" encode_peak_mib={_mib_or_na(out.encode_peak_bytes)} planned_work_mib={_mib_or_na(out.planned_work_bytes)}"
    if out.victim_fields:  # VISION-WEIGHTS: only a weights stage adds these
        line += (f" {out.victim_fields} checksum={out.checksum or 'n/a'} "
                 f"encode_peak_mib={_mib_or_na(out.encode_peak_bytes)} "
                 f"planned_work_mib={_mib_or_na(out.planned_work_bytes)}")
    if out.ok:
        logger.info("%s %s rids=%s", W_STAGE_OK, line, list(rids))
    else:
        logger.error("%s %s rids=%s -- %s", out.code, line, list(rids), out.detail)
    if out.victim_host_line:
        logger.info(out.victim_host_line)
    leak, basis = teardown_leak_bytes(out)
    own = [s for s in out.survivors if s.own]
    foreign = [s for s in out.survivors if not s.own]
    if leak is not None and leak > RESIDUE_TOLERANCE_BYTES:
        logger.error("%s run=%d: this process holds %.1f MiB more on the card after the "
                     "teardown than before the build (%s)%s", W_TEARDOWN, run,
                     leak / vrs.MIB, basis,
                     f" survivors=({_fmt_survivors(own)})" if own else "")
    if out.foreign_residue_bytes is not None and out.foreign_residue_bytes > RESIDUE_TOLERANCE_BYTES:
        # not the stage's: a block another stream allocated inside the window
        # (and, in a segment the window created, what keeps NVML +20 MiB)
        logger.warning("%s run=%d: %.1f MiB live after the teardown on streams the stage never "
                       "ran on -- not the tower's (torch delta %s MiB, stage-own %.1f MiB) "
                       "survivors=(%s)", W_FOREIGN_RESIDUE, run,
                       out.foreign_residue_bytes / vrs.MIB, torch_res,
                       (out.own_residue_bytes or 0) / vrs.MIB, _fmt_survivors(foreign))


def teardown_leak_bytes(out: "StageOutcome") -> Tuple[Optional[int], str]:
    """(bytes, basis) W110 judges: the stage's OWN survivors when the
    allocator snapshot was taken (F10-Rest 29.09.: the torch delta is
    process-wide -- NF z30w-park run=1 +6.5 MiB with every tower tensor
    stripped, the rows on the host), else the torch-allocated delta, else the
    NVML process delta (a rank without torch accounting)."""
    if out.own_residue_bytes is not None:
        return out.own_residue_bytes, "the stage's own surviving blocks (allocator snapshot)"
    if out.torch_residue_bytes is not None:
        return out.torch_residue_bytes, "torch allocated delta"
    if out.residue_bytes is not None:
        return out.residue_bytes, "NVML process delta, torch delta unavailable"
    return None, "unmeasured"


# ---------------------------------------------------------------------------
# the scheduler seam
# ---------------------------------------------------------------------------


def _rank_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _refuse(scheduler, reqs: Sequence[Any], code: str, detail: str) -> None:
    queue = scheduler._pdflip_vision_origin_aborts
    for r in reqs:
        scheduler._pdflip_vision_refused.add(r.rid)
        queue.append((r.rid, f"{code}: {detail}"))


# ---------------------------------------------------------------------------
# (d) async stage: the KV-tail lease held across passes
# (no fixed vision budget stays)
# ---------------------------------------------------------------------------

VISION_ASYNC_ENV = "FLLIPER_PDFLIP_VISION_ASYNC"


def vision_async_on(env: Optional[Dict[str, str]] = None) -> bool:
    """(d) ``1``: the tower's read + encode run on a worker thread and their own
    CUDA stream while the scheduler keeps passing (a KV-tail lease held across
    passes). Default OFF for every profile -- VISION-SYNC LAW
    (both lines): vision runs ONLY synchronously, BEFORE the real
    prefill; spare VRAM goes to MoE experts (NF) and the L15 cache (27B), never
    to a vision tower that sits there across passes. Until then the stage was
    synchronous only because :func:`vision_async_admissible` refused without
    FLLIPER_PDFLIP_P_ROW_VISION_ASYNC; the launcher now refuses either switch on
    (``launcher.vision_async_refusal``). Unset/``0`` = the synchronous stage
    of H125e byte for byte. The async code stays (not reachable by default)."""
    e = os.environ if env is None else env
    return str(e.get(VISION_ASYNC_ENV, "0")).strip().lower() not in ("", "0", "false", "no", "off")


#: the async stage withholds an image request on PP0 for several passes; that
#: is a PP0 admission term (pp_admission_congruence.pp_row_carrier_present)
W_ASYNC_NOT_ADMISSIBLE = "W102b PdFlipVisionAsyncNotAdmissible"


def vision_async_admissible(scheduler) -> Tuple[bool, str]:
    """(d) May PP0 hold an image request out of its passes while the tower
    encodes? Only where no other rank plans a batch, or where the followers
    EXECUTE PP0's row instead of planning for themselves.

    NF rc12z30c -st (f33274eac0) died of exactly this on 28.09.:
    '#631 ROW AUTHORITY DISABLED' on PP1/PP2 (followers plan rank-locally),
    PP0 'W102 ... ASYNC started' held pdflip-6-33, PP1/PP2 '#969 EXTENT n=9
    fwd=1' admitted it anyway and blocked in the proxy receive for a frame PP0
    never owed; PP0's deferred chain-send join expired 120 s later as
    RING COMMIT TIMEOUT. The same shape closed for the prefetch
    withhold, and the same law: PP0 may withhold only when
    ``pp_row_carrier_present`` says the followers execute its row -- here with
    the term ``vision_async`` (FLLIPER_PDFLIP_P_ROW_VISION_ASYNC, default off).
    Otherwise the synchronous stage runs: it stages AND admits in the same
    pass, so every rank admits the same request (the z29b behaviour)."""
    ps = getattr(scheduler, "ps", None)
    pp_size = int(getattr(ps, "pp_size", 1) or 1) if ps is not None else 1
    if pp_size <= 1:
        return True, "single stage"
    try:
        from flliper.srt.managers.pp_admission_congruence import pp_row_carrier_present

        if pp_row_carrier_present(scheduler, term="vision_async"):
            return True, "followers execute PP0's row (term vision_async)"
    except Exception as exc:  # noqa: BLE001 -- unknown carrier = no withhold
        return False, f"carrier unknown ({type(exc).__name__}: {exc})"
    return False, (f"pp_size={pp_size} and the followers plan for themselves (no row carrier "
                   f"for term vision_async) -- a PP0-only hold would split the ranks")


_ASYNC_POOL = None


def _async_pool():
    global _ASYNC_POOL
    if _ASYNC_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _ASYNC_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-vision")
    return _ASYNC_POOL


@dataclass
class AsyncStage:
    """One in-flight stage: the reqs it encodes, the KV-tail LEASE it holds
    (the admission sees those pages as used until :func:`finish_async_stage`
    hands them back), the tower on the lease and the worker's future."""

    reqs: List[Any]
    items: List[Any]
    out: StageOutcome
    module: Any
    res: Any
    allocator: Any
    device: Any
    rope_keys: set
    own0: Optional[int]
    host0: Tuple[Optional[int], Optional[int]]
    future: Any = None
    t_start: float = 0.0
    passes: int = 0
    #: torch-allocated bytes before the build (W110 basis, 29.09.); forward
    #: passes run while the stage is in flight, their transients are freed
    #: again by the time finish_async_stage measures between two passes
    torch0: Optional[int] = None
    #: W110 F10-Rest: live blocks before the build, and the streams the stage
    #: allocates on (the scheduler's at the build/teardown, the worker's)
    blocks0: Optional[Dict[str, Any]] = None
    own_streams: List[Optional[int]] = field(default_factory=list)

    def done(self) -> bool:
        return self.future is not None and self.future.done()


def start_async_stage(scheduler, reqs: Sequence[Any], *, model_dir: str, hf_config: Any,
                      device: torch.device,
                      build: Optional[Callable[[Any, torch.device], Tuple[torch.nn.Module, str]]] = None,
                      encode: Optional[Callable[[torch.nn.Module, Sequence[Any]], List[torch.Tensor]]] = None,
                      source: Optional[vrs.TowerSource] = None,
                      clock: Callable[[], float] = time.perf_counter,
                      submit: Optional[Callable[..., Any]] = None) -> Optional[AsyncStage]:
    """Build the tower on a LEASE of the KV tail and hand read + encode to the
    worker. Returns None when the async form does not apply (a non-image item,
    or the tail is not wholly free -- the synchronous stage then decides and
    names it, place=auto may still use free VRAM there); never raises."""
    from flliper.srt.layers.rotary_embedding import factory as rope_factory

    build = build or build_tower_meta   # resolved at call time (tests patch the module)
    encode = encode or encode_items
    items = [it for r in reqs for it in unstaged_items(r)]
    if not items or any(not it.is_image() for it in items):
        return None
    allocator = scheduler.token_to_kv_pool_allocator
    out = StageOutcome()
    out.items = len(items)
    out.num_pages = vrs._allocator_num_pages(allocator)
    page_size = int(getattr(allocator, "page_size", 1) or 1)
    rope_keys = set(rope_factory._ROPE_DICT)
    own0, host0 = own_card_bytes(device), host_bytes()
    torch0 = own_torch_bytes(device)
    on_card = device.type == "cuda"
    blocks0 = live_blocks(device) if on_card else None
    own_streams = [_stream_id(torch.cuda.current_stream(device))] if on_card else []
    module = res = None
    t0 = clock()
    try:
        module, backend = build(hf_config, device)
        sizes = [p.numel() * p.element_size() for _, p in module.named_parameters()]
        out.tower_bytes = sum(sizes)
        buffers = vrs.attention_kv_buffers(allocator.get_kvcache())
        pages = vrs.slots_for(sizes, buffers, out.num_pages, page_size)
        out.legs_ms["build"] = (clock() - t0) * 1e3
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()  # as the sync stage: freed pages' readers done
        res = vrs.reserve_tail_pages(allocator, pages)
        if res is None:
            raise vrs.VisionRankStageRefused("tail not wholly free")
        out.place = vrs.PLACE_KVTAIL
        out.tail_pages = res.pages
        views = vrs.place_parameters(module, vrs.SlabAllocator(vrs.tail_segments(buffers, res, out.num_pages)))
        shard = find_tower_shard(model_dir)
        plan = vrs.plan_checkpoint_into(views, vrs.checkpoint_tensors(shard, is_vision_weight), _tower_name)
        src = source if source is not None else vrs.disk_source(shard)
        out.source = src.kind
    except Exception as exc:  # noqa: BLE001 -- the sync stage takes over and names it
        logger.info("%s async not taken (%s: %s) -- the synchronous stage decides",
                    W_STAGE_OK, type(exc).__name__, exc)
        if res is not None:
            vrs.return_tail_pages(allocator, res)
        if module is not None:
            _strip_module(module)
        for key in set(rope_factory._ROPE_DICT) - rope_keys:
            rope_factory._ROPE_DICT.pop(key, None)
        return None

    def _work():
        stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        own_streams.append(_stream_id(stream))  # before any allocation on it
        ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        legs = {}
        with ctx:
            t = clock()
            rep = vrs.read_into(src.path, vrs.shift_plan(plan, src.shift), stream=stream,
                                direct=src.direct)
            legs["load"] = (clock() - t) * 1e3
            t = clock()
            with torch.inference_mode(), attention_backend_scope(backend):
                rows = encode(module, items)
            rows = [r.clone() if r.is_inference() else r for r in rows]
            if stream is not None:
                stream.synchronize()
            legs["encode"] = (clock() - t) * 1e3
        return rep, rows, legs

    st = AsyncStage(reqs=list(reqs), items=items, out=out, module=module, res=res,
                    allocator=allocator, device=device, rope_keys=rope_keys,
                    own0=own0, host0=host0, t_start=clock(), torch0=torch0,
                    blocks0=blocks0, own_streams=own_streams)
    st.future = (submit or _async_pool().submit)(_work)
    return st


def finish_async_stage(st: AsyncStage, clock: Callable[[], float] = time.perf_counter) -> StageOutcome:
    """On the scheduler thread, once the worker is done: attach the rows, then
    the teardown of the synchronous stage (the lease goes back LAST, after
    nothing reads the views any more)."""
    from flliper.srt.layers.rotary_embedding import factory as rope_factory

    out = st.out
    try:
        rep, rows, legs = st.future.result()
        out.read_bytes, out.direct = rep.bytes_read, rep.direct
        out.legs_ms.update(legs)
        out.encode_ms = dict(getattr(st.module, "_pdflip_encode_ms", {}) or {})
        t0 = clock()
        attach_precomputed_embeddings(st.items, rows, expected_width=int(st.module.out_hidden_size))
        emb_cache_store(st.items)  # S66c
        out.legs_ms["attach"] = (clock() - t0) * 1e3
    except Exception as exc:  # noqa: BLE001 -- a named verdict, as the sync stage
        out.ok = False
        out.code = W_ENCODE
        out.detail = f"async: {type(exc).__name__}: {exc}"
    t0 = clock()
    rows = None
    _strip_module(st.module)
    st.module = None
    for key in set(rope_factory._ROPE_DICT) - st.rope_keys:
        rope_factory._ROPE_DICT.pop(key, None)
    gc.collect()
    if st.device.type == "cuda":
        torch.cuda.current_stream(st.device).synchronize()
    vrs.return_tail_pages(st.allocator, st.res)
    if st.device.type == "cuda":
        torch.cuda.empty_cache()
    out.legs_ms["teardown"] = (clock() - t0) * 1e3
    out.legs_ms["async_wall"] = (clock() - st.t_start) * 1e3
    out.legs_ms["passes_held"] = float(st.passes)
    own1, host1 = own_card_bytes(st.device), host_bytes()
    if st.own0 is not None and own1 is not None:
        out.residue_bytes = own1 - st.own0
    torch1 = own_torch_bytes(st.device)
    if st.torch0 is not None and torch1 is not None:
        out.torch_residue_bytes = torch1 - st.torch0
    if st.device.type == "cuda":
        # the forward passes of the async window allocate on forward_stream /
        # the PP transport's streams -- foreign by stream, never the stage's
        note_survivors(out, stage_survivors(st.blocks0, live_blocks(st.device), st.own_streams))
    out.host_current_delta = _delta_mib(st.host0[0], host1[0])
    out.host_anon_delta = _delta_mib(st.host0[1], host1[1])
    return out


def vision_rank_pass(scheduler) -> List[Tuple[int, Any]]:
    """Right before PP0's admission. Stages the pending images in this pass
    (H125e: never waits for PP0 to drain, module docstring) and returns the
    requests held out of THIS pass as (index, req) -- only refused ones, the
    caller puts them back with :func:`vision_unpark` until their abort
    lands."""
    inflight = getattr(scheduler, "_pdflip_vision_inflight", None)
    if inflight is not None and (inflight.done() or getattr(scheduler, "pdflip_dormant", False)):
        # (d) the worker is done -- or (defensive; the in-flight stage keeps
        # the group from voting idle, see is_fully_idle) a sleep came anyway:
        # wait it out, the lease must go back before the pools are released
        out = finish_async_stage(inflight)
        scheduler._pdflip_vision_inflight = inflight = None
        log_outcome(out, [r.rid for r in _st_reqs(out)], scheduler._pdflip_vision_runs)
        if not out.ok:
            _refuse(scheduler, _st_reqs(out), out.code, out.detail)
    if getattr(scheduler, "pdflip_dormant", False):
        return []
    wq = scheduler.waiting_queue
    refused = scheduler._pdflip_vision_refused
    if refused:
        refused.intersection_update({r.rid for r in wq})  # an aborted rid leaves the set
    pending = [r for r in wq if r.rid not in refused and pending_items(r)]
    held = [r for r in wq if r.rid in refused]
    if pending and getattr(scheduler, "_formhp_vision_lease", False) and not scheduler._pdflip_vision_arm_refusal and lease_waits_for_seat(scheduler, pending):
        held = pending + held
        pending = []
    if pending:
        # W102 SKIP: a cached image needs no tower; one whose told is still
        # outstanding but locally covered waits a pass for it
        pending, waiting = skip_cached(scheduler, pending)
        held = waiting + held
    if pending and inflight is not None:
        # (d) a stage is in flight: every unstaged image waits (the one in
        # flight and any new one -- the next stage takes those); everything
        # else is admitted in this pass as without vision (H125e)
        inflight.passes += 1
        held = pending + held
        pending = []
    if pending and getattr(scheduler, "_formhp_vision_lease", False) and not scheduler._pdflip_vision_arm_refusal:
        pending, waiting = pictures_due(scheduler, pending)
        held = waiting + held
    if (pending and getattr(scheduler, "_formhp_vision_lease", False) and not scheduler._pdflip_vision_arm_refusal
            and lease_waits_for_room(scheduler, pending)):
        # f2j-5: the encode's work would stand on top of the book beside a prefill series in flight -- the images wait a
        # pass (the stage's own waiting path), everything else is admitted
        held = pending + held
        pending = []
    if pending:
        refusal = scheduler._pdflip_vision_arm_refusal
        started = None
        _async_ok = False
        # VISION-WEIGHTS (hook 4/4): a weights stage is synchronous, always
        if (not refusal and vision_async_on()
                and getattr(scheduler, "_pdflip_vision_place", vrs.PLACE_AUTO) != vrs.PLACE_WEIGHTS):
            _async_ok, _why = vision_async_admissible(scheduler)
            if not _async_ok and not getattr(scheduler, "_pdflip_vision_async_refused_said", False):
                scheduler._pdflip_vision_async_refused_said = True
                logger.warning("%s: %s -- the synchronous stage stages and admits in the same "
                               "pass on every rank", W_ASYNC_NOT_ADMISSIBLE, _why)
        if _async_ok:
            scheduler._pdflip_vision_runs += 1
            try:
                started = start_async_stage(
                    scheduler, pending,
                    model_dir=tower_dir(scheduler.server_args),
                    hf_config=scheduler.model_config.hf_config,
                    device=_rank_device(),
                    source=getattr(scheduler, "_pdflip_vision_source", None),
                )
            except Exception:  # noqa: BLE001 -- the sync stage below decides
                logger.exception("%s async start raised -- synchronous stage", W_STAGE_OK)
                started = None
            if started is None:
                scheduler._pdflip_vision_runs -= 1
            else:
                started.out._reqs = list(pending)
                scheduler._pdflip_vision_inflight = started
                logger.info("%s run=%d ASYNC started rids=%s tail_pages=%d/%d (the lease is held "
                            "until the rows are attached; the passes go on)", W_STAGE_OK,
                            scheduler._pdflip_vision_runs, [r.rid for r in pending],
                            started.out.tail_pages, started.out.num_pages)
                held = pending + held
                pending = []
    if pending:
        refusal = scheduler._pdflip_vision_arm_refusal
        if refusal:
            logger.error("%s rids=%s -- %s", W_NOT_ARMED, [r.rid for r in pending], refusal)
            _refuse(scheduler, pending, W_NOT_ARMED, refusal)
            held = pending + held
        else:
            if getattr(scheduler, "_formhp_vision_lease", False) and not getattr(
                    scheduler, "_formhp_vision_lease_inventory_said", True):
                formhp_lease_inventory_line(scheduler)  # the deferred M0 line, before the first lease
            scheduler._pdflip_vision_runs += 1
            stage_out = StageOutcome()  # outlives a raise: W110c must not (review S1)
            try:
                dev = _rank_device()
                out = run_rank_stage(
                    scheduler, pending,
                    model_dir=tower_dir(scheduler.server_args),
                    hf_config=scheduler.model_config.hf_config,
                    device=dev,
                    place=(vrs.PLACE_FREE if scheduler.__dict__.pop("_formhp_vision_in_free", False)
                           else getattr(scheduler, "_pdflip_vision_place", vrs.PLACE_AUTO)),
                    source=getattr(scheduler, "_pdflip_vision_source", None),
                    victims=getattr(scheduler, "_pdflip_vision_victims", None),
                    outcome=stage_out,
                )
                if dev.type == "cuda":
                    out.card = _nvml_index_of(dev.index if dev.index is not None else 0)
            except Exception as exc:  # noqa: BLE001 -- a stage never kills the group
                logger.exception("%s: the stage raised outside its own verdict", W_LOAD)
                out = StageOutcome(ok=False, code=W_LOAD,
                                   detail=f"stage: {type(exc).__name__}: {exc}")
                if stage_out.fatal:
                    # the victims' return had already failed (W110c) when the
                    # teardown / the residue reads raised: the verdict that
                    # stops the group is the FIRST one, never the later raise
                    out.code = stage_out.fatal.split(":", 1)[0]
                    out.fatal = stage_out.fatal
                    out.checksum = stage_out.checksum
                    out.detail = f"{stage_out.fatal}; {out.detail}"
            if not out.ok and not out.fatal and out.air_short is not None and getattr(scheduler, "_formhp_vision_lease", False):
                # too little room: whose picture does not fit alone either waits, or is refused; the others are tried in the next pass
                for r in pending:
                    short = out.air_short.of(scheduler, r)
                    why = air_again(scheduler, r, short) if short.why() else None
                    if why is not None:
                        out.detail = f"reserve: {short.why()}; {why}"
                        log_outcome(out, [r.rid], scheduler._pdflip_vision_runs)
                        _log_lease(scheduler, out, [r])
                        _refuse(scheduler, [r], out.code, out.detail)
                held = pending + held
                pending = []
            else:
                log_outcome(out, [r.rid for r in pending], scheduler._pdflip_vision_runs)
                if getattr(scheduler, "_formhp_vision_lease", False):
                    _log_lease(scheduler, out, pending)
                    for r in pending:
                        st = (getattr(scheduler, "_formhp_vision_air_wait", None) or {}).pop(str(r.rid), None)
                        if st is not None:
                            logger.info("FORMHP-VISION-LEASE AIR-WAIT rid=%s over after %.1f s, %d tries before this one", r.rid, time.perf_counter() - st["t0"], st["tries"])
            if out.fatal:
                # W110c: the ONE stage verdict that kills the group -- victim
                # weight bytes did not come back, and a forward on them would
                # serve wrong text (raenge-nie-uneins: crash-stop, never go on)
                from flliper.srt.pdflip.vision_victim import VisionVictimNotRestored

                raise VisionVictimNotRestored(
                    f"{out.fatal} -- rids={[r.rid for r in pending]}; the P group stops here, the "
                    "watchdog/launcher restarts it")
            if not out.ok and pending:
                _refuse(scheduler, pending, out.code, out.detail)
                held = pending + held
    # H125f (vision_verdict): on a PP group no stage admits an image before
    # PP0's verdict about it has reached THAT stage over the chain -- PP0
    # holds it here like every follower does in vision_verdict.follower_pass,
    # and all of them release it in the pass that absorbs the verdict.
    if getattr(scheduler, "_pdflip_vision_gate", False):
        # S66: a known image without pixels is pending too -- no verdict on the
        # wire before PP0 skipped it or staged it (the followers hold it alike)
        _vv.queue_verdicts(scheduler, wq, pending_items, scheduler._pdflip_vision_refused)
        held = held + _vv.gate_held(scheduler, wq, held)
    held = held + behind_the_turn(scheduler, held)
    if not held:
        return []
    ids = {id(r) for r in held}
    parked = [(i, r) for i, r in enumerate(wq) if id(r) in ids]
    for i, _ in reversed(parked):
        wq.pop(i)
    return parked


def _log_lease(scheduler, out: StageOutcome, reqs: Sequence[Any]) -> None:
    """formhp-vision-lease-1026: the FORMHP-VISION-LEASE line per image request (never raises: an instrument)."""
    try:
        from flliper.srt.pdflip import vision_victim_formhp as vf

        vc = getattr(getattr(getattr(scheduler, "model_config", None), "hf_config", None), "vision_config", None)
        for line in vf.lease_lines(out, reqs, int(getattr(scheduler, "_pdflip_vision_runs", 0) or 0),
                                   patch_size=int(getattr(vc, "patch_size", 16) or 16), grid_of=_item_grid):
            (logger.info if out.ok else logger.error)(line)
    except Exception as exc:  # noqa: BLE001
        logger.warning("FORMHP-VISION-LEASE line unavailable: %s: %s", type(exc).__name__, exc)


def _st_reqs(out: StageOutcome) -> List[Any]:
    return list(getattr(out, "_reqs", None) or [])


def vision_async_inflight(scheduler) -> bool:
    """(d) an async stage holds a KV-tail lease: the group is not idle."""
    return getattr(scheduler, "_pdflip_vision_inflight", None) is not None


def vision_unpark(scheduler, parked: Sequence[Tuple[int, Any]]) -> None:
    """Put held requests back at their positions (clamped), in order."""
    wq = scheduler.waiting_queue
    for i, req in parked:
        wq.insert(min(i, len(wq)), req)


def take_origin_aborts(scheduler) -> List[Any]:
    """AbortReqs for PP0's intake (the request origin): rank-consistent
    aborts of refused stages, the W-code as the client's finish reason."""
    verdicts = _vv.take_verdicts(scheduler)  # H125f: release before any abort
    queue = getattr(scheduler, "_pdflip_vision_origin_aborts", None)
    if not queue:
        return list(verdicts)
    from http import HTTPStatus

    from flliper.srt.managers.io_struct import AbortReq

    out = [
        AbortReq(rid=rid, finished_reason={
            "type": "abort",
            "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
            "message": msg,
        })
        for rid, msg in queue
    ]
    queue.clear()
    return list(verdicts) + out
