# SPDX-License-Identifier: Apache-2.0
"""formhp-surplus-1109 F1: VA HEADROOM of the host's expert arena.

The arena of the Form B host is born with exactly the plan's slots; whatever VRAM the plan did not book but the card really has (the KV top the plan took
OUTSIDE the arena and the stage machine paid a second time from it, the planned line against the measured one, an item that never filled) stays free for the
whole boot -- no row can be mapped above the boot rows, there is no address behind them (7xb2: ~2 GiB over the plan line on the 5090 in decode).

Here the host's expert module is born with ``slots + H`` rows (``rows_for``: H = the plan's top-KV booking plus ``FLLIPER_FORMHP_VA_HEADROOM_MIB`` over one
row of every layer, at most the experts a layer has) and the tail rows of its four big fields are UNMAPPED right after their allocation (``unmap_tail``:
virtual addresses only, one layer's tail is the whole transient -- no birth peak). Every consumer sees ``slots + H`` rows (the Marlin call's expert count,
the global-scale rows, the captured graphs); the plan's tables keep their capacity ``slots``, so no slot above it is ever named until the Hauptverteiler raised
the arena's ceiling (``ArenaRows.set_k_cap`` through ``HostKvElastic.grow_ceiling``) and ``set_rows`` mapped the pages. ``formhp_kv_elastic.relattice`` reads
the module's ``_formhp_va_rows`` and builds the lattice with rows_boot = slots, rows_max = slots + H.

Switch ``FLLIPER_FORMHP_VA_HEADROOM`` (default ON; 0 = the arena exactly as booked). Only the ModelOpt NVFP4 expert method unmaps its own tail (the
format of this boot); any other quant method gets no headroom (``quant_supported``). Pure Python, no thread, no timer.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-VA-HEAD"
MIB = 1 << 20
#: extra virtual MiB (beyond the plan's top-KV booking) the arena is born with -- address space only, nothing is mapped for it.
#: formhp-vahead-1110: 2048 MiB / 48 rows was a ceiling of ~4.4 GiB while the 5090 shows 8-11 GiB free over the plan line in prefill (7xc5: frei=8533, the room's lend cap 11.7 GiB):
#: the VA is free (physical pages are mapped per need), so the arena is born with the card's whole growable area -- 16 GiB over the booking, bounded only by the experts a layer has
DEFAULT_EXTRA_MIB = 16384
#: rows per layer at most (the plan arithmetic's own bound is the experts a layer has: ``room`` in ``_plan_rows``; 512 = no cap of its own)
DEFAULT_MAX_ROWS = 512


#: nemochonk-1221 (k48 S1, Bau freigegeben S1-S4; default ON):
#: the Form B HOST's arena gets its headroom WITHOUT the K/V ladder -- the Mistral form runs no group D (formhp_kv_elastic.armed() needs
#: FLLIPER_PDFLIP_GROUP=D), its decode-idle posts (the fixed prefill pass 3058 MiB, the allocator cache's rest) become lent expert rows
ENV_LEND_ROWS = "FLLIPER_FORMHP_LEND_ROWS"
#: k48 S1: the quant config of the Mistral Large 5 experts (``models.mistral_large_5._Ml5ExpertQuant``: MXFP4 E2M1 / E8M0 on Marlin W4A16, the compressed-
#: tensors MXFP4 scheme) -- its scheme unmaps the tail at creation and its in-place repack loops over the head rows only (marlin_utils_fp4)
ML5_EXPERT_QUANT = "ml5-mxfp4-w4a16"


def lend_rows_on() -> bool:
    """``FLLIPER_FORMHP_LEND_ROWS`` (default ON): the headroom of the Form B host without an armed K/V ladder (k48)."""
    return str(os.environ.get(ENV_LEND_ROWS, "1")).strip().lower() not in ("0", "false", "off", "no")


def enabled() -> bool:
    """``FLLIPER_FORMHP_VA_HEADROOM`` (default ON): the host arena is born with virtual rows above the plan's slots."""
    return str(os.environ.get("FLLIPER_FORMHP_VA_HEADROOM", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def extra_mib() -> int:
    try:
        return max(0, int(float(os.environ.get("FLLIPER_FORMHP_VA_HEADROOM_MIB", DEFAULT_EXTRA_MIB))))
    except ValueError:
        return DEFAULT_EXTRA_MIB


def max_rows() -> int:
    try:
        return max(0, int(os.environ.get("FLLIPER_FORMHP_VA_HEADROOM_MAX_ROWS", DEFAULT_MAX_ROWS)))
    except ValueError:
        return DEFAULT_MAX_ROWS


#: the per-layer algorithms of a MIXED_PRECISION checkpoint whose FusedMoE method is ``ModelOptNvFp4FusedMoEMethod`` (modelopt_quant.ModelOptMixedPrecisionConfig.get_quant_method)
_NVFP4_EXPERT_ALGOS = ("NVFP4", "W4A16_NVFP4")


def quant_supported(quant_config: Any, prefix: Optional[str] = None) -> bool:
    """Only the ModelOpt NVFP4 expert method unmaps its own tail at creation (``ModelOptNvFp4FusedMoEMethod.create_weights``).

    formhp-vahead-1110 (7xc5: ``VA-Kopfraum fehlt`` at every surplus event, never a single ``gewachsen`` in any boot): the NF checkpoints (nvidia / dealignai) are
    ``MIXED_PRECISION`` -- their quant config is ``ModelOptMixedPrecisionConfig``, whose experts resolve per prefix to ``ModelOptNvFp4FusedMoEMethod``. The old exact-name test
    (``ModelOptFp4Config`` only) refused them silently: every host module was born as booked, ``k_max == slots_boot``, no virtual row to grow into. A mixed config is supported
    when ITS experts at ``prefix`` resolve to an NVFP4 algorithm (FP8 / block-FP8 experts use a method that does not unmap: no headroom)."""
    name = type(quant_config).__name__
    if name == "ModelOptFp4Config":
        return True
    if name in ("Exl3Config", "GgufRowsConfig"):
        # nemochonk-422b-1222: EXL3 rows (GGUF's as well) are the checkpoint's bytes (no repack that walks the tail) -- on the VMM arena only (the tail is never backed)
        try:
            from flliper.srt import formhp_lend_vmm as _flv

            return _flv.backend() == "vmm"
        except Exception:  # noqa: BLE001 -- not decidable: no headroom
            return False
    try:   # k48 S1: the Mistral Large 5 experts (MXFP4 compressed-tensors scheme: tail unmapped in create_weights, repack over the head rows)
        if callable(getattr(quant_config, "get_name", None)) and str(quant_config.get_name()) == ML5_EXPERT_QUANT:
            return True
    except Exception:  # noqa: BLE001 -- not decidable: no headroom
        return False
    if name == "ModelOptMixedPrecisionConfig" and prefix:
        try:
            if quant_config.is_layer_excluded(prefix):
                return False
            return str(quant_config.resolve_quant_algo(prefix) or "").upper() in _NVFP4_EXPERT_ALGOS
        except Exception:  # noqa: BLE001 -- not decidable: no headroom (the arena as booked)
            return False
    return False


#: torch's caching allocator takes a block below this out of a segment it still holds, when one fits (c10 CachingAllocator: kLargeBuffer = 20 MiB segments); such a field shares its segment and its
#: tail cannot be unmapped alone. A field of this size or more always gets a segment of its own.
SHARED_SEGMENT_BYTES = 20 * MIB


def head_rows_wanted(level_bytes: int, kv_top_bytes: int = 0) -> int:
    """The virtual rows a layer is born with before the experts of the model bound them: the headroom bytes over one row of every layer."""
    return -(-(int(kv_top_bytes) + extra_mib() * MIB) // int(level_bytes)) if int(level_bytes) > 0 else 0


def layer_floor(expert_bytes: int, level_bytes: int) -> int:
    """qwen-v100-1223: the fewest experts of a layer on the host with which EVERY one of the module's four big fields (kept rows + virtual rows) gets a segment of its own, so that its tail can be
    unmapped at its birth. The smallest field is the block scales of w2: one of 27 parts of a gated NVFP4 expert (three matrices, 8 parts codes + 1 part scales each). Qwen: 102 400 B a row, 130 virtual
    rows -> 75. Device: 23.12. a layer with ONE expert, "DISARMED: a tail could not be unmapped at its creation -- 13 MiB" (= 130 rows of that field), the layers behind it without headroom
    for the whole boot; the boots whose smallest layer had 72 experts or more never did that. 1 = no bound (switched off, nothing to unmap)."""
    row = int(expert_bytes) // 27
    if not enabled() or row <= 0:
        return 1
    return max(1, -(-SHARED_SEGMENT_BYTES // row) - min(head_rows_wanted(level_bytes), max_rows()))


def _plan_rows(boot: Any, layer_id: int) -> int:
    """H for ``layer_id`` of the host plan ``boot`` (no env, no process state): the headroom bytes over one level's bytes, bounded."""
    plan = boot.plan
    geo = boot.inputs.geometry
    n_layers = int(boot.num_layers)
    level = sum(int(geo.bytes_of(l)) for l in range(n_layers))
    if level <= 0:
        return 0
    kv_top = int(getattr(getattr(plan, "posts", None), "kv_top_booked_bytes", 0) or 0)
    want = head_rows_wanted(level, kv_top)
    layer = int(layer_id)
    # a layer cannot hold more experts than the model has (nemochonk-1219 (e11): counted from the module's ROWS -- the plan's buffer row is one)
    room = int(boot.num_experts) - int(getattr(boot, "rows_of", boot.slots_of)("host", layer))
    return max(0, min(want, max_rows(), room))


_ROWS_CACHE: Dict[Tuple[int, int], int] = {}


_OFF_SAID: Dict[str, int] = {}


def _off(layer_id: int, why: str) -> int:
    """formhp-vahead-1110: a module born WITHOUT headroom is named once per reason (7xc5 had no line at all: the headroom was off for the whole boot and nobody could see why)."""
    if not _OFF_SAID.get(why):
        _OFF_SAID[why] = 1
        logger.info("%s OFF (first at layer %s): %s -- the host's expert modules are born as booked, the surplus has no virtual rows to grow into", MARK, layer_id, why)
    return 0


def rows_for(layer_id: int, quant_config: Any = None, prefix: Optional[str] = None) -> int:
    """H for the host's expert module of ``layer_id`` (0 = born as booked): the switch is on, this is the armed Form B HOST, the quant method is the NVFP4
    one that unmaps its tail (``prefix`` = the experts' module prefix: a MIXED_PRECISION config resolves its algorithm per prefix), and the memory saver has a span map. Never raises."""
    try:
        if not enabled():
            return 0
        if _DISARMED["why"] is not None:
            return _off(layer_id, "disarmed: " + str(_DISARMED["why"]))
        if quant_config is not None and not quant_supported(quant_config, prefix):
            return _off(layer_id, f"quant config {type(quant_config).__name__} / experts prefix {prefix!r} does not resolve to the NVFP4 method that unmaps its tail")
        from flliper.srt import formhp_kv_elastic as _fke
        from flliper.srt.formhp_construct import get_process_boot

        got = get_process_boot()
        # k48 S1: the K/V ladder's arming OR the lend rows (no group D needed: the Mistral form)
        if got is None or got[1] != "host" or not (_fke.armed() or lend_rows_on()) or not _fke.host_process():
            return 0
        boot = got[0]
        key = (id(boot), int(layer_id))
        h = _ROWS_CACHE.get(key)
        if h is None:
            from flliper.srt import formhp_lend_vmm as _flv

            # k48 way B: the memory saver's span map (its hook preloaded -- the K/V-ladder boots) or, without the hook, the host's own VMM arena
            # (formhp_lend_vmm, the Mistral form: no K/V ladder); a ladder boot needs the span map
            _b = _flv.backend()
            if _b == "tms" or (_b == "vmm" and not _fke.armed()):
                h = _ROWS_CACHE[key] = _plan_rows(boot, int(layer_id))
            else:
                h = 0
            if int(layer_id) == 0:
                logger.info("%s %s: the host's expert modules are born with %d virtual rows behind the plan's slots (tail unmapped at birth; "
                            "FLLIPER_FORMHP_VA_HEADROOM=0 = the arena as booked)", MARK, "ON" if h else "OFF (no span map or no room)", h)
        return int(h)
    except Exception as exc:  # noqa: BLE001 -- the arena as booked
        logger.warning("%s rows_for(layer %s) failed: %s: %s (no headroom)", MARK, layer_id, type(exc).__name__, exc)
        return 0


#: the headroom rows the module under construction is born with (set by the model's MoE block around the FusedMoE construction; read by the quant method)
_SCOPE: "contextvars.ContextVar[int]" = contextvars.ContextVar("formhp.va_head_rows", default=0)


@contextlib.contextmanager
def scope(rows: int):
    token = _SCOPE.set(max(0, int(rows)))
    try:
        yield int(rows)
    finally:
        _SCOPE.reset(token)


def current_rows() -> int:
    return int(_SCOPE.get())


#: formhp-surplus-1109 (review R2b): the process switch -- the first tail that could NOT be unmapped (no span map, an allocation the saver does not know, rc != 0, or a creation path that
#: does not unmap at all) leaves H mapped rows in that layer (~2.8 GiB over all layers would be the OOM direction): from then on ``rows_for`` gives 0, the layers built after it are born as booked
_DISARMED: Dict[str, Any] = {"why": None}
#: w13 data pointer -> head rows unmapped at birth (``formhp_exprec.mapped_slots`` bounds a layer that stays WHOLE by it: the tail has no pages there for good)
_TAIL_BY_PTR: Dict[int, int] = {}


def disarmed() -> Optional[str]:
    return _DISARMED["why"]


def disarm(why: str, mib: float = 0.0) -> None:
    """The first failure ends the headroom for the layers still to be built (named, with the MiB it left mapped). Idempotent."""
    if _DISARMED["why"] is None:
        _DISARMED["why"] = str(why)
        logger.error("%s DISARMED: %s -- %.0f MiB of headroom rows stay MAPPED in this layer until the arena's re-map (relattice unmaps them); the layers built after it are born "
                     "as booked (H = 0). FLLIPER_FORMHP_VA_HEADROOM=0 = never", MARK, why, float(mib))


def tail_rows_at(ptr: int) -> int:
    """Head rows unmapped at birth behind the field that starts at ``ptr`` (0 = none / unknown)."""
    return int(_TAIL_BY_PTR.get(int(ptr), 0))


def unmap_gate(layer: Any, *, born: Any, moe_dev: Any, skip_swizzled: bool) -> bool:
    """The ONE gate of the unmap (review R2b), asked by ``create_weights`` for a module that carries ``_formhp_va_rows``: the plain device path nothing reads whole before the repack
    (no born VMM arena, no host-staged form, the Marlin form's swizzled copies skipped). False = the module was sized with headroom but this path cannot unmap it: the caller disarms."""
    return int(getattr(layer, "_formhp_va_rows", 0) or 0) <= 0 or (born is None and moe_dev is None and bool(skip_swizzled))


def unmap_tail(tensor: Any, head_rows: int, *, spans: Any = None) -> bool:
    """Unmap the last ``head_rows`` rows of ``tensor`` (a fresh ``[slots + H, ...]`` field in its own saver allocation) at once: the saver keeps the virtual addresses, the pages go back.
    The plan is the one ``ArenaRows.relattice`` builds later for this field (``formhp_kv_elastic._alloc_spans`` on geometry rows_boot = rows - H, rows_max = rows): the allocator's slack
    behind the tensor and the granule it shares with a neighbour are never unmapped (review R2a). False = not done (no span map, the allocation is unknown to the saver, rc != 0):
    the caller disarms. Never raises."""
    try:
        head_rows = int(head_rows)
        if head_rows <= 0:
            return True
        from flliper.srt import formhp_kv_elastic as _fke
        from flliper.srt.pdflip import d_seat_vram as V

        sp = V.tms() if spans is None else spans
        if not getattr(sp, "available", False):
            return False
        rows = int(tensor.shape[0])
        keep = rows - head_rows
        if keep <= 0:
            return False
        row_bytes = int(tensor[0].numel()) * int(tensor.element_size())
        ptr = int(tensor.data_ptr())
        info = sp.info(ptr)
        if info is None:
            return False
        size = int(info.size)
        if rows * row_bytes > size:
            return False   # the allocation does not hold the tensor (a view into something else): nothing to judge
        g = V.granule_for(tensor.device) if hasattr(V, "granule_for") else V.GRANULE_DEFAULT
        geom = V.RowTensorGeom("va-head", keep, rows, row_bytes, size)
        plan = _fke._alloc_spans(size, [(geom, 0, 0, keep)], g)
        if sum(int(b) - int(a) for a, b in plan) >= size:
            return True   # nothing whole behind the kept rows (a tail inside one granule): nothing to give back, nothing was mapped extra
        rc = sp.set_spans(ptr, plan, now=True)
        if rc != 0:
            if not getattr(unmap_tail, "_said", False):
                unmap_tail._said = True   # type: ignore[attr-defined]
                logger.warning("%s tail unmap rc=%d (%d rows of %d B): the tail stays mapped until the arena's re-map", MARK, rc, head_rows, row_bytes)
            return False
        return True
    except Exception as exc:  # noqa: BLE001 -- the tail stays mapped, the re-map unmaps it
        if not getattr(unmap_tail, "_said_exc", False):
            unmap_tail._said_exc = True   # type: ignore[attr-defined]
            logger.warning("%s tail unmap failed: %s: %s", MARK, type(exc).__name__, exc)
        return False


def unmap_module_tails(layer: Any, fields: Any, head_rows: int, *, spans: Any = None) -> bool:
    """Unmap the tails of a module's four big fields (``create_weights``): each field's plan, all or the process is disarmed -- with the MiB the fields that could not be unmapped
    left mapped. True = every tail is unmapped (the layer's w13 pointer is registered for ``tail_rows_at``)."""
    head_rows = int(head_rows)
    left = 0.0
    ok_first = False
    for i, t in enumerate(fields):
        if unmap_tail(t, head_rows, spans=spans):
            if i == 0:
                ok_first = True
        else:
            left += head_rows * int(t[0].numel()) * int(t.element_size()) / MIB
    if ok_first:   # (delta review R2c rest) w13's tail has no pages even when a later field failed: mapped_slots must know it
        try:
            _TAIL_BY_PTR[int(fields[0].data_ptr())] = head_rows
        except Exception:  # noqa: BLE001
            pass
    if left > 0.0:
        disarm("a tail could not be unmapped at its creation", left)
        return False
    return True


def reset_for_tests() -> None:
    _ROWS_CACHE.clear()
    _DISARMED["why"] = None
    _TAIL_BY_PTR.clear()
