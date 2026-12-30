"""formhp-capturerung-1111: the boot's decode graph capture maps the growth-zone pairs PER RUNG and only the pairs the rung's rows actually index.

Why (boot 092534, image int11, NF_FORMB_SEATS=32, died): ``formhp_seats.capture_window`` (decode_cuda_graph_runner.capture, one window around the WHOLE runner capture = every
ladder rung) mapped EVERY unmapped zone pair at once: 30 pair ranges, 16200 MiB of which 3240 MiB are VRAM (hot zone) and 12960 MiB pinned host (track zone), held while all 15 rungs
were captured. The first two runners found the room; the third found 67 MiB free and died in ``cuMemCreate`` (``CAPTURE-MAP failed after 4 pair(s) ... CUDA_ERROR_OUT_OF_MEMORY``).
every VRAM consumer is mapped fine-grained by need and given back at once (the graph per rung too), never blocks on hand.

What a rung of the capture reads: the decode capture's input buffers are zeros (``runner_utils/buffers.py`` ``req_pool_indices = torch.zeros``), so every captured row indexes the
mamba slot ``req_index_to_mamba_index_mapping[0]`` (the pad row, a FLOOR id, always mapped), and ``mamba_track_indices`` (zeros too). Instead of trusting that, this module READS
the ids the rung will index (the buffers' first ``size`` rows through the pool's mapping and translate) and maps exactly the zone pairs that contain them, for the rung only,
and unmaps them right after it (reverse order). With the production buffers that is NO pair at all; a runner whose rows index more gets exactly those pairs; the open ledger
scope (``seat_capture_open``) is the pairs of the rung that is being captured, never the sum of the zones.

Two cases are NOT the same thing (review of ea1fa3d9fc, boot 092534's third runner = the DFlash DRAFT-verify runner):
* a runner WITHOUT a hybrid mamba pool (the draft's plain ``ReqToTokenPool``: no ``req_index_to_mamba_index_mapping``, no ``mamba_pool``; ``dflash_worker_v2.py:1557``,
  ``model_runner_kv_cache_mixin.py:4296``) reads no GDN zone at all: 0 pairs for every rung, named ONCE per runner (``reads no zone``);
* a runner WITH a hybrid pool whose ids cannot be read raises :class:`CaptureIdsUnreadable` (named, once per runner, nothing mapped): the capture stops hard instead of mapping
  every pair silently.

Switch ``FLLIPER_FORMHP_CAPTURE_RUNG`` (default ON; 0 = the old whole-runner ``formhp_seats.capture_window``).
"""
from __future__ import annotations

import contextlib
import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-CAPTURE-RUNG"
ENV = "FLLIPER_FORMHP_CAPTURE_RUNG"
_MIB = 1 << 20


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def pair_of_id(zn: dict, i: int) -> Optional[int]:
    """The pair index of the zone ``zn`` that holds id ``i``, None when ``i`` is outside the zone (a floor id, or an id of another zone)."""
    first, n_ids, n_pairs = int(zn["first"]), int(zn["ids"]), len(zn["pairs"])
    if n_pairs <= 0 or n_ids <= 0 or not (first <= int(i) < first + n_ids):
        return None
    width = max(1, n_ids // n_pairs)
    return min(n_pairs - 1, (int(i) - first) // width)


def pairs_for_ids(zones: Dict[str, dict], ids: Sequence[int]) -> List[Tuple[str, int]]:
    """The (zone name, pair) list that holds ``ids``: every zone is asked (the ranges are disjoint), the result is sorted by (name, pair) and has no duplicates."""
    out: Set[Tuple[str, int]] = set()
    for i in ids:
        for name, zn in zones.items():
            p = pair_of_id(zn, i)
            if p is not None:
                out.add((name, p))
    return sorted(out)


class IdsUnreadable(RuntimeError):
    pass


class CaptureIdsUnreadable(RuntimeError):
    """A runner with a hybrid mamba pool whose capture ids cannot be read: the boot's capture stops (named); nothing was mapped."""


def has_hybrid_pool(runner: Any) -> bool:
    """True when the runner's request pool is the hybrid one (it maps a request row to a mamba slot): ``req_index_to_mamba_index_mapping`` and ``mamba_pool``. The draft's plain
    ``ReqToTokenPool`` has neither -- its capture reads no GDN zone."""
    try:
        pool = runner.model_runner.req_to_token_pool
    except Exception:  # noqa: BLE001 -- no pool at all (a stand-in): nothing to read from
        return False
    return getattr(pool, "req_index_to_mamba_index_mapping", None) is not None and getattr(pool, "mamba_pool", None) is not None


def _capture_slot(runner: Any, name: str, size: int):
    """The rows of a capture input buffer the SAME way ``DecodeCudaGraphRunner.capture_prepare`` slices them: ``buffer_registry.get_slot(name).slice_for(bs, num_tokens)`` with the
    uniform ``num_tokens = bs x num_tokens_per_bs`` (a ragged verify capture reads at most as many slots, so this is a superset). None = the registry has no such slot."""
    reg = getattr(runner, "buffer_registry", None)
    if reg is None:
        return None
    if hasattr(reg, "has_slot") and not reg.has_slot(name):
        return None
    ntp = int(getattr(runner, "num_tokens_per_bs", 1) or 1)
    return reg.get_slot(name).slice_for(int(size), int(size) * ntp)


def ids_read_by_rung(runner: Any, size: int) -> List[int]:
    """The physical mamba ids the capture of a rung of ``size`` rows indexes (hot ids and track ids): the capture's own slices of ``req_pool_indices`` / ``mamba_track_indices``
    through the pool's mapping + translate (what ``MambaAttnBackendBase._capture_metadata`` does), plus the pad row 0. [] for a runner without a hybrid pool. Raises
    ``IdsUnreadable`` (named) for a hybrid runner whose buffers cannot be read."""
    if not has_hybrid_pool(runner):
        return []
    try:
        import torch

        pool = runner.model_runner.req_to_token_pool
        mapping = pool.req_index_to_mamba_index_mapping
        n = max(1, int(size))
        rows = _capture_slot(runner, "req_pool_indices", n)
        if rows is None:
            rows = runner.buffers.req_pool_indices[:n]
        rows = rows.to(device=mapping.device, dtype=torch.long)
        ids_t = torch.cat([rows.new_zeros(1), rows])                # the pad row 0 is always read by a padded row
        mamba = mapping[ids_t]
        parts = [mamba]
        tr = _capture_slot(runner, "mamba_track_indices", n)
        if tr is None:
            tr = getattr(getattr(runner, "buffers", None), "mamba_track_indices", None)
            tr = tr[:n] if tr is not None else None
        if tr is not None:
            parts.append(tr.to(device=mapping.device, dtype=torch.long))
        allm = torch.cat(parts)
        tr_fn = getattr(pool, "translate_mamba_indices", None)
        if tr_fn is not None:
            allm = tr_fn(allm)
        return sorted({int(v) for v in allm.tolist() if int(v) >= 0})
    except Exception as exc:  # noqa: BLE001 -- named, the caller stops the capture
        raise IdsUnreadable(f"{type(exc).__name__}: {exc}") from exc


def _seats():
    from flliper.srt import formhp_seats as fs   # late: the seats module imports a lot, and a rank without seats never gets here

    return fs


@contextlib.contextmanager
def rung_scope(runner: Any, size: int, *, driver: Any = None, zero: Any = None, ids: Optional[Sequence[int]] = None):
    """One rung's window: map the zone pairs the rung's rows index (and only them), yield (the rung is captured), give them back in reverse order. Never holds more than the
    rung needs; a map that fails releases what this rung mapped, is named and raises (the boot's capture stops, as the old window did)."""
    fs = _seats()
    from flliper.srt import formhp_statecache as sc

    z = sc.zone_state()
    if z is None or not fs.armed():
        yield
        return
    zones = z["zones"]
    why = "ids"
    try:
        want_ids = list(ids) if ids is not None else ids_read_by_rung(runner, size)
        todo = [(n, p) for (n, p) in pairs_for_ids(zones, want_ids) if not zones[n]["mapped"][p]]
    except IdsUnreadable as exc:
        msg = (f"{MARK} runner={type(runner).__name__} rung {size}: the ids the capture indexes are unreadable ({exc}) on a runner WITH a hybrid mamba pool -- the capture is stopped, "
               "nothing is mapped (no silent map-everything; FLLIPER_FORMHP_CAPTURE_RUNG=0 = the old whole-runner window)")
        logger.error(msg)
        raise CaptureIdsUnreadable(msg) from exc
    hot_n = sum(1 for n, _p in todo if zones[n].get("kind") == "dev")
    mapped_here: List[Tuple[str, int]] = []
    nbytes = 0
    t0 = time.perf_counter()
    fs._ledger_capture(hot_n)   # booked BEFORE the pages exist (formhp-ledgerlive-1110); this rung's pairs only
    try:
        for name, p in todo:
            nbytes += sc.zone_map(name, p, driver=driver, zero=zero if zero is not None else fs._zero_range)
            mapped_here.append((name, p))
    except Exception as exc:  # noqa: BLE001 -- release what this rung mapped, name it, stop the capture
        logger.error("%s rung %s: map failed after %d of %d pair(s): %s: %s -- the graph capture is stopped (it would touch unmapped ids)", MARK, size, len(mapped_here), len(todo),
                     type(exc).__name__, exc)
        if fs._fence_zero_stream():   # formhp-zerofence-1111 (A1, int13): the rung's zero kernels run before its pages go (cuMemUnmap is not stream-ordered; boot int12b Xid 13)
            for name, p in reversed(mapped_here):
                try:
                    sc.zone_unmap(name, p, driver=driver)
                except Exception:  # noqa: BLE001
                    pass
        fs._ledger_capture(0)
        raise
    if mapped_here:
        logger.info("%s rung %s: %d pair range(s) %.1f MiB mapped for this rung (%s), released right after it", MARK, size, len(mapped_here), nbytes / _MIB, why)
    try:
        yield
    finally:
        try:
            import torch

            if mapped_here and torch.cuda.is_available():
                torch.cuda.synchronize()   # the rung's last replays / warm-ups are done before the pages go
        except Exception:  # noqa: BLE001
            pass
        freed = 0
        for name, p in reversed(mapped_here):
            try:
                freed += sc.zone_unmap(name, p, driver=driver)
            except Exception as exc:  # noqa: BLE001
                logger.error("%s rung %s: release of %s pair %d failed: %s: %s", MARK, size, name, p, type(exc).__name__, exc)
        fs._ledger_capture(0)
        if mapped_here:
            logger.info("%s rung %s: %.1f MiB given back (%.1f ms)", MARK, size, freed / _MIB, (time.perf_counter() - t0) * 1e3)


@contextlib.contextmanager
def runner_capture(runner: Any, *, driver: Any = None, zero: Any = None):
    """The window the decode runner's ``capture()`` enters instead of ``formhp_seats.capture_window``: every ``capture_one_shape(size, ...)`` of this runner runs inside its own
    :func:`rung_scope`. At the end the ring streams are reset once (review D6 of the old window: the boot capture's resolves ran on the floor ring)."""
    fs = _seats()
    from flliper.srt import formhp_statecache as sc

    if not enabled():
        with fs.capture_window(driver=driver, zero=zero):   # FLLIPER_FORMHP_CAPTURE_RUNG=0: the old whole-runner window (it does its own ledger verify)
            yield
        return
    z = sc.zone_state()
    rt = fs._RT
    # the first physical event of the boot: the credit the ledger took at its arm stands only if the zones are born unmapped and the ring prefix-mapped (as the old window)
    fs._ledger_seat_verify(z is not None, bool(fs._RING["arenas"]), "graph capture window")
    if z is None or not fs.armed() or (rt is not None and rt.inflight is not None):
        yield
        return
    if not has_hybrid_pool(runner):
        # the draft-verify runner of the DFlash drafter (plain ReqToTokenPool): no GDN zone is indexed by any of its rungs -> nothing is mapped, said once per runner
        pool = getattr(getattr(runner, "model_runner", None), "req_to_token_pool", None)
        logger.info("%s runner=%s reads no zone: its request pool (%s) has no mamba mapping -> 0 pairs mapped for every rung of this capture", MARK, type(runner).__name__,
                    type(pool).__name__)
    orig = runner.capture_one_shape
    had_own = "capture_one_shape" in runner.__dict__
    prev_own = runner.__dict__.get("capture_one_shape")

    def _per_rung(size, *a, **k):
        with rung_scope(runner, int(size), driver=driver, zero=zero):
            return orig(size, *a, **k)

    runner.capture_one_shape = _per_rung
    try:
        yield
    finally:
        if had_own:   # review A5: an instance attribute that was there before (a test double, a patched runner) is put back, not dropped
            runner.capture_one_shape = prev_own
        else:
            runner.__dict__.pop("capture_one_shape", None)
        for st in list(fs._RING["streams"]):
            try:
                st.reset(force=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s CAPTURE-RESET of a ring stream failed: %s: %s", MARK, type(exc).__name__, exc)
