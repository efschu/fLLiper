# SPDX-License-Identifier: Apache-2.0
"""Form B leased vision tower (formhp-vision-lease-1026): the victims are rows of the HOST's own resident expert arena.

On Form B the vision tower is loaded ONLY when an image request comes, never kept resident. Before
this, the resident tower (formhp-vision-1026) cost the host 0.836 GiB of tower weights plus the booked ViT transient --
~22 expert slots per layer, permanently, for a tower most requests never touch.

The Form A machinery does exactly this already (``pdflip.vision_victim`` -- :class:`VictimLease`: the tower's parameters
become VIEWS on victim weight memory, the victim bytes are saved first and written back after the encode, a device
checksum before and after proves the return, the addresses never change, so captured CUDA graphs stay valid). This
module is only the Form B VICTIM SOURCE for it:

* WHICH rows: the host tier's Marlin expert tensors (``w13`` and ``w2`` of every MoE layer, ``MarlinExpertBlock`` of
  ``formhp_construct.get_host_parts().experts.arenas`` -- the very tensors of the model's ``mlp.experts`` the host
  decodes with). One candidate per (layer, tensor); the core plans first-fit-decreasing over the largest and trims each
  victim to the bytes the tower uses (~0.84 GiB of ~10 GiB of host expert bytes: a few layers' w13).
* HOW they come back: :class:`vision_victim.HostImageVictims` -- the used bytes are copied to ONE pageable host-RAM
  image right before the tower is read in (D2H), and written back from it after the encode (H2D); the core then
  compares the device checksum of every victim with the one taken before the move. A mismatch or a failed restore is
  W110c and FATAL (the scheduler pass raises: the host never decodes on foreign bytes). The Form A NF source refills
  from its pinned expert store instead; Form B has no such store for host-resident experts (the CPU tier holds only the
  COLD experts, the checkpoint holds NVFP4, not the Marlin layout), so the host image is the restore source.
* WHO else touches them (R3): the decode / verify windows run on the scheduler thread and are waited for before the
  lease (``vision_rank_runner.wait_pp0_forward`` + the scheduler stream sync); the stage runs synchronously inside one
  scheduler pass, so no window can start while rows are lent. The one other reader is the online swap cascade
  (``formhp_swap_cascade.CascadeSwapDriver``): its background thread copies host experts of the IN-FLIGHT job out of
  their slots, and its commit writes host slots at a round boundary (scheduler thread, never during the lease). Every
  layer named by the in-flight job is therefore not a victim (``cascade_busy_layers``) -- deterministic, no wait.
  The peers never read host expert memory (no P2P, the cascade moves bytes through the host-RAM mailbox); the CPU door
  reads only the CPU tier's arenas.

Planner (``formhp_construct.solve_boot_plan``, ``BootInputs.vision_lease``): no tower post, no ViT post -- the host keeps
the text-only slot count. The encode's ACTIVATIONS are not victim memory (a view cannot serve the allocator): they come
from the allocator's idle prefill transient, checked against the card's measured air before anything moves
(``vision_victim.encode_air_refusal``: a named W105b with the numbers, never a silent cut). The processor's pixel
ceiling (``FLLIPER_MM_IMAGE_MAX_PIXELS``, Form B default 4 MP) bounds that work memory.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch

from flliper.srt.pdflip import vision_victim as vv
from flliper.srt.pdflip.vision_rank_stage import MIB

logger = logging.getLogger(__name__)

__all__ = [
    "KIND_FORMHP_HOST",
    "W_LEASE",
    "VICTIM_FIELDS",
    "FormhpHostExpertVictims",
    "host_blocks",
    "cascade_busy_layers",
    "build_source",
    "lease_lines",
]

#: the W102 ``victim=`` field of a Form B lease
KIND_FORMHP_HOST = "formhp-host-experts"
#: the per-image-request instrument line (one per request of a stage) and the arming line prefix
W_LEASE = "FORMHP-VISION-LEASE"
#: the expert tensors that may lend rows (the large ones; the fp8 scales and global scales are left alone)
VICTIM_FIELDS: Tuple[str, ...] = ("w13", "w2")


def _flat_bytes(t: torch.Tensor) -> Optional[torch.Tensor]:
    """The tensor's own bytes as a flat uint8 view, or None when they are not one contiguous run."""
    if not isinstance(t, torch.Tensor) or t.numel() == 0 or not t.is_contiguous():
        return None
    return t.reshape(-1).view(torch.uint8)


class FormhpHostExpertVictims(vv.HostImageVictims):
    """``VictimSource`` over the host tier's resident expert tensors, restored from a host-RAM image.

    ``blocks()`` -> ``{layer ordinal: MarlinExpertBlock}`` of the host tier (None/empty before the Form B construction:
    W111b by name, nothing moves); ``busy_layers()`` -> the layer ordinals another writer/reader may touch during the
    lease (the cascade's in-flight job). Both are read at EVERY inventory, so the plan always reflects the live state."""

    kind = KIND_FORMHP_HOST

    def __init__(self, *, blocks: Callable[[], Optional[Mapping[int, Any]]],
                 busy_layers: Callable[[], Set[int]] = lambda: set(),
                 joins: Sequence[Callable[[], Any]] = (),
                 fields: Sequence[str] = VICTIM_FIELDS, image: Optional[vv.HostImage] = None):
        super().__init__(image)
        self._blocks = blocks
        self._busy = busy_layers
        self._joins = tuple(joins)
        self._fields = tuple(fields)
        self.excluded_layers: Tuple[int, ...] = ()

    def join(self) -> None:
        """R3: every stream the host's forwards ran on is idle before a row is lent (the runner already waited for
        ``forward_stream`` and its own stream; the spill stream a forward may have been launched on is joined here)."""
        for wait in self._joins:
            wait()

    def _named_storages(self) -> List[Tuple[str, torch.Tensor]]:
        blocks = self._blocks()
        if not blocks:
            raise vv.VisionVictimPlanRefused(
                f"{vv.W_VICTIM_PLAN_REFUSED}: the Form B host tier is not constructed in this process (no host arenas) "
                "-- no expert row to lend the tower")
        busy = set(int(x) for x in (self._busy() or ()))
        self.excluded_layers = tuple(sorted(busy & set(int(k) for k in blocks)))
        out: List[Tuple[str, torch.Tensor]] = []
        seen: Set[int] = set()
        for ordinal in sorted(int(k) for k in blocks):
            if ordinal in busy:
                continue
            blk = blocks[ordinal]
            for f in self._fields:
                v = _flat_bytes(getattr(blk, f, None))
                if v is None:
                    continue
                cap = _elastic_mapped_bytes(ordinal, f)
                if cap is not None:
                    # formhp-bs6-1026: FORMHP-KVELASTIC unmapped this field's tail rows for KV pages -- only the mapped
                    # prefix (the rows the host still decodes with) may be lent; the tail has no pages at all
                    v = v[: max(0, int(cap))]
                    if v.numel() == 0:
                        continue
                rows = _lend_mapped_rows(ordinal)
                if rows is not None:
                    v = v[: rows * (int(getattr(blk, f).numel()) * int(getattr(blk, f).element_size()) // int(getattr(blk, f).shape[0]))]
                    if v.numel() == 0:
                        continue
                ptr = int(v.data_ptr())
                if ptr in seen:  # an alias of bytes already listed is never a second victim
                    continue
                seen.add(ptr)
                out.append((f"{ordinal:03d}.{f}", v))
        return out

    def census(self) -> Dict[str, float]:
        """M0 numbers: layers, candidates, MiB, layers excluded (cascade in flight)."""
        named = self._named_storages()
        return {"layers": len({n.split(".", 1)[0] for n, _v in named}), "candidates": len(named),
                "mib": sum(int(v.numel()) for _n, v in named) / MIB, "excluded": len(self.excluded_layers)}


# ---------------------------------------------------------------------------
# the live accessors (host process)
# ---------------------------------------------------------------------------


def _elastic_mapped_bytes(layer: int, field: str) -> Optional[int]:
    """Bytes of ``field`` of ``layer`` that have pages under FORMHP-KVELASTIC (None: not elastic / not installed)."""
    try:
        from flliper.srt import formhp_kv_elastic as fke
    except Exception:  # noqa: BLE001
        return None
    ex = fke.installed()
    return None if ex is None else ex.arena.mapped_prefix_bytes(int(layer), str(field))


def _lend_mapped_rows(layer: int) -> Optional[int]:
    """nemochonk-422b-1223: rows of ``layer`` with pages of their own under FORMHP-LEND-VMM (None: no such arena). The headroom rows behind them all show ONE
    shared 0xFF page: a tower tensor read into them is lost, and the give-back's checksum cannot see it (0xFF before, 0xFF after)."""
    try:
        from flliper.srt import formhp_lend_vmm as flv

        a = flv.arena()
        return None if a is None else int(a.mapped_rows(int(layer)))
    except Exception:  # noqa: BLE001 -- another host tier
        return None


def host_blocks() -> Optional[Mapping[int, Any]]:
    """``{layer ordinal: MarlinExpertBlock}`` of the host tier, or None before the Form B construction."""
    from flliper.srt.formhp_construct import get_host_parts

    parts = get_host_parts()
    arenas = getattr(getattr(parts, "experts", None), "arenas", None)
    return getattr(arenas, "blocks", None)


def _job_layers(job: Any) -> Iterable[int]:
    for prog in getattr(job, "programs", None) or ():
        layer = getattr(prog, "layer", None)
        if layer is not None:
            yield int(layer)
    for item in getattr(job, "down", None) or ():
        yield int(item[2])  # (seat, k, layer, expert, tier, addr)
    for item in getattr(job, "up", None) or ():
        yield int(item[2])  # (seat, k, layer, expert, peer tier, peer slot, dst tier, dst addr)


def busy_layers_of(driver: Any) -> Set[int]:
    """The layers of the cascade's in-flight job (empty when idle / disabled / no cascade)."""
    if driver is None:
        return set()
    job = getattr(driver, "job", None)
    if job is None or getattr(driver, "state", "idle") == getattr(driver, "IDLE", "idle"):
        return set()
    return set(_job_layers(job))


def cascade_busy_layers() -> Set[int]:
    from flliper.srt.formhp_construct import get_host_parts

    parts = get_host_parts()
    return busy_layers_of(getattr(getattr(parts, "host", None), "driver", None))


def scheduler_stream_joins(scheduler: Any) -> Tuple[Callable[[], Any], ...]:
    """Waits for every CUDA stream the scheduler launches forwards on (``forward_stream``, ``spill_stream``), resolved
    at call time (the scheduler swaps ``forward_stream`` while it spills)."""
    def wait() -> None:
        seen = set()
        for name in ("forward_stream", "spill_stream"):
            st = getattr(scheduler, name, None)
            if st is None or id(st) in seen or not hasattr(st, "synchronize"):
                continue
            seen.add(id(st))
            st.synchronize()

    return (wait,)


def build_source(scheduler: Any = None) -> FormhpHostExpertVictims:
    return FormhpHostExpertVictims(blocks=host_blocks, busy_layers=cascade_busy_layers,
                                   joins=scheduler_stream_joins(scheduler) if scheduler is not None else ())


# ---------------------------------------------------------------------------
# the instrument: one line per image request
# ---------------------------------------------------------------------------


def _req_patches(req: Any, grid_of: Callable[[Any], Optional[Tuple[int, ...]]]) -> Tuple[int, int]:
    """(items, patches) of a request's image items (grid rows t*h*w; an unreadable grid counts 0 patches)."""
    mm = getattr(req, "multimodal_inputs", None)
    items = getattr(mm, "mm_items", None)
    items = [] if items is None else [it for it in items if it is not None]
    patches = 0
    for it in items:
        g = grid_of(it)
        if not g or len(g) % 3:
            continue
        patches += sum(g[i] * g[i + 1] * g[i + 2] for i in range(0, len(g), 3))
    return len(items), patches


def lease_lines(out: Any, reqs: Sequence[Any], run: int, *, patch_size: int,
                grid_of: Callable[[Any], Optional[Tuple[int, ...]]]) -> List[str]:
    """``FORMHP-VISION-LEASE`` -- one line per image request of the stage (the stage loads the tower once for all of
    them, ``shared_by``): the lent MiB, the legs (stash = host image D2H, load = checkpoint read into the views, encode,
    restore = host image H2D, verify = checksum after the return), the checksum verdict and the request's patches /
    pixels (after the processor's ceiling)."""
    legs = dict(getattr(out, "legs_ms", {}) or {})

    def ms(k: str) -> str:
        v = legs.get(k)
        return "n/a" if v is None else f"{float(v):.1f}"

    lines = []
    for r in reqs:
        items, patches = _req_patches(r, grid_of)
        lines.append(
            f"{W_LEASE} rid={getattr(r, 'rid', '?')} run={run} ok={bool(out.ok)} code={out.code} items={items} "
            f"patches={patches} pixels={patches * patch_size * patch_size} "
            f"borrowed_mib={int(getattr(out, 'victim_bytes', 0) or 0) / MIB:.1f} "
            f"segments={int(getattr(out, 'victim_segments', 0) or 0)} "
            f"stash_ms={ms('stash')} load_ms={ms('load')} encode_ms={ms('encode')} restore_ms={ms('restore')} "
            f"verify_ms={ms('verify')} checksum={getattr(out, 'checksum', '') or 'n/a'} shared_by={len(reqs)}"
        )
    return lines
