# SPDX-License-Identifier: Apache-2.0
"""T1: a RoPE cos/sin cache that costs its ceiling only when it is reached.

WHY THIS EXISTS
---------------
A context ceiling is a promise, not a consumption: raising it from 393216 to
1048576 should cost nothing until a session actually reaches those positions.
It did not. The cos/sin cache is materialized in full at layer construction
(``_compute_cos_sin_cache`` builds ``max_position_embeddings * scaling_factor``
rows) and then pre-expanded again before CUDA graph capture
(``reserve_rope_cache_for_long_sequences``). Measured on this rig: 440 MiB per
rank at 1048576 with nothing using the context, which the KV sizer then pays
for out of the pool -- 9.0% of it (register 69).

WHY IT CANNOT SIMPLY GROW
-------------------------
``_ensure_cos_sin_cache_length`` grows by ``torch.cat``, i.e. by REALLOCATION.
That is safe today only because the one runtime caller runs before CUDA graph
capture. A captured graph bakes in the ADDRESS of ``cos_sin_cache``; a cache
that reallocates after capture leaves every replayed decode graph reading a
freed buffer. So a lazy cache needs growth with a STABLE POINTER.

HOW
---
Reserve the full ceiling as CUDA *managed* memory (``cuMemAllocManaged``) and
fill it in chunks. Reserving commits no physical pages -- measured 0 MiB for a
256 MiB reservation on this rig -- and pages become resident when the fill
kernel writes them, so the cost tracks the positions actually reached. The
address never moves, so graph replay stays valid.

THE MiB ARE STILL PRICED, JUST NOT PREPAID: ``have`` is a physical-free
reading, so the sizer sees resident pages as they appear. The reachable
commitment is bounded by the pool -- a position beyond the pool's token count
cannot be occupied -- not by the ceiling.

The rows this module writes go through ``_build_cos_sin_rows``, i.e. through
the same ``_cos_sin_cache_inv_freq`` / ``_cos_sin_cache_row_scale`` hooks that
register 47 established for the growth path. A lazy cache that computed its
own frequencies would reintroduce exactly that bug, silently.
"""

from __future__ import annotations

import ctypes
import logging
import weakref
from typing import TYPE_CHECKING, Optional, Set

import torch

from flliper.srt.environ import envs

if TYPE_CHECKING:
    from flliper.srt.layers.rotary_embedding.base import RotaryEmbedding

logger = logging.getLogger(__name__)

CU_MEM_ATTACH_GLOBAL = 1
#: cuMemAdvise advice values (cuda.h CUmem_advise): SET_ACCESSED_BY maps the range into the named device's page tables so an access to a page that
#: is not resident there is served REMOTELY (over PCIe) instead of faulting and migrating the page into VRAM
CU_MEM_ADVISE_SET_ACCESSED_BY = 5
CU_MEM_ADVISE_SET_PREFERRED_LOCATION = 3
#: cuda.h CU_DEVICE_CPU: the host as a location
CU_DEVICE_CPU = -1

# Only classes whose growth hooks are known to reproduce their own
# constructor are eligible. An unknown subclass keeps the eager cache: the
# failure mode of guessing wrong here is silent wrong attention past the
# initial chunk, which is precisely register 47's bug.
_LAZY_SAFE_CLASSES: Set[type] = set()

# Every installed lazy cache, so one runtime hook can serve every model stack
# in the process (the phase-flip instance holds two, plus the draft model).
_LAZY_MODULES: "weakref.WeakSet[RotaryEmbedding]" = weakref.WeakSet()

# Cheapest possible fast path for the per-batch hook: the smallest filled
# count over all installed caches. While a batch stays under it, the hook is
# an int comparison.
_MIN_FILLED: int = 1 << 62


def register_lazy_safe(cls: type) -> type:
    """Mark a RotaryEmbedding subclass as eligible for the lazy cache."""
    _LAZY_SAFE_CLASSES.add(cls)
    return cls


def lazy_cache_enabled() -> bool:
    return bool(envs.FLLIPER_ROPE_LAZY_CACHE.get())


def lazy_chunk_rows() -> int:
    return max(1, int(envs.FLLIPER_ROPE_LAZY_CHUNK_ROWS.get()))


def lazy_min_rows() -> int:
    return int(envs.FLLIPER_ROPE_LAZY_MIN_ROWS.get())


class ManagedRowBuffer:
    """A cos/sin cache buffer whose pages are committed on write.

    Owns a ``cuMemAllocManaged`` reservation and hands out a torch view of it.
    The view is built through ``__cuda_array_interface__`` so the tensor shares
    the reservation rather than copying it -- ``tensor.data_ptr()`` is the
    reservation address and stays constant for the life of this object.
    """

    def __init__(self, rows: int, cols: int, device: torch.device):
        if device.type != "cuda":
            raise RuntimeError(
                f"managed cos/sin buffer needs a CUDA device, got {device}"
            )
        # A context must exist before the driver call, and it must be the
        # context of the device this buffer will be read from.
        torch.cuda.init()
        nbytes = int(rows) * int(cols) * 4  # float32 only, see install()
        self._lib = ctypes.CDLL("libcuda.so.1")
        ptr = ctypes.c_void_p()
        with torch.cuda.device(device):
            rc = self._lib.cuMemAllocManaged(
                ctypes.byref(ptr),
                ctypes.c_size_t(nbytes),
                ctypes.c_uint(CU_MEM_ATTACH_GLOBAL),
            )
        if rc != 0 or not ptr.value:
            raise RuntimeError(f"cuMemAllocManaged({nbytes} B) failed with rc={rc}")
        self._ptr = int(ptr.value)
        self._nbytes = nbytes
        self.accessed_by = self._advise_accessed_by(device)

        class _Interface:
            __cuda_array_interface__ = {
                "shape": (int(rows), int(cols)),
                "typestr": "<f4",
                "data": (self._ptr, False),
                "version": 3,
                "strides": None,
            }

        self.tensor = torch.as_tensor(_Interface(), device=device)
        if self.tensor.data_ptr() != self._ptr:
            raise RuntimeError("torch did not wrap the managed reservation in place")

    def _advise_accessed_by(self, device: torch.device) -> bool:
        """formhp-ropeuvm-1102 (FAB0 boot_..._104755, gpucore.726: ``_fused_qk_rmsnorm_rope_gate_kernel<<<(64,26,1),(128,1,1)>>>`` block (62,7,0), the
        faulting ``LDG.E`` reads the cos/sin cache at POSITION 0 -- ``R20:R21`` (pos x stride) = 0, address = the cache base 0x762592000000, a FILLED row
        of the 65536 -- of a padded token whose position the registry zero-pads: the position is right, the address is in range, the PAGE could not be
        served). The cache is CUDA managed memory: its pages live in VRAM only while the driver keeps them there, and a card at 1 MiB free
        (FORMHP-VRAMLEDGER NEAR-OOM 55 / 1 / 39 MiB the minutes before; a cudaMalloc takes VRAM from managed pages, FORMHP-DRVROOM) has no 2 MiB block to
        fault the page back into. Advised ``SET_ACCESSED_BY`` this device the GPU reads an evicted page through its mapping (PCIe, 256 B per token and
        layer) instead of faulting it back: slower only while the pages are out, never an MMU fault. FLLIPER_ROPE_LAZY_ACCESSED_BY=0 = no advice (the
        old behaviour). Returns True when the driver took it; a refusal is named once and never fails the cache."""
        import os as _os

        if str(_os.environ.get("FLLIPER_ROPE_LAZY_ACCESSED_BY", "") or "").strip().lower() in ("0", "false", "off", "no"):
            return False
        try:
            rc = self._lib.cuMemAdvise(
                ctypes.c_void_p(self._ptr),
                ctypes.c_size_t(self._nbytes),
                ctypes.c_int(CU_MEM_ADVISE_SET_ACCESSED_BY),
                ctypes.c_int(int(device.index if device.index is not None else torch.cuda.current_device())),
            )
        except Exception as exc:  # noqa: BLE001 -- an old driver without the symbol: named, the cache stays as it was
            logger.warning("RoPE lazy cache: cuMemAdvise(ACCESSED_BY) unavailable (%s: %s)", type(exc).__name__, exc)
            return False
        if rc != 0:
            logger.warning("RoPE lazy cache: cuMemAdvise(ACCESSED_BY) refused rc=%s -- an evicted page faults back into VRAM as before", rc)
            return False
        return True

    def prefer_cpu_from_row(self, first_row: int, cols: int) -> bool:
        """formhp-ropeuvm2-1102 (review of ropebound): ``SET_ACCESSED_BY`` stops an EVICTED page from faulting back into a full card; it does not stop the
        FIRST-TOUCH population of the rows that were never filled -- the fill kernel writing rows ``filled..`` makes the driver allocate those pages in VRAM, and on a
        card at 1 MiB free that population is the same failure. The unfilled range [first_row, end) is therefore PREFERRED on the HOST (``SET_PREFERRED_LOCATION``
        = CPU): the fill writes it through the ``ACCESSED_BY`` mapping, the rows stay in host memory, and every read of them is remote (PCIe, 256 B per token and
        layer). The first chunk (the rows every request touches, ``lazy_chunk_rows``) stays where the driver put it. FLLIPER_ROPE_LAZY_UNFILLED_CPU=0 = no advice.
        True when the driver took it; a refusal is named once and never fails the cache."""
        import os as _os

        if str(_os.environ.get("FLLIPER_ROPE_LAZY_UNFILLED_CPU", "") or "").strip().lower() in ("0", "false", "off", "no"):
            return False
        if not getattr(self, "accessed_by", False):
            return False  # without the device mapping a host-preferred range would FAULT on every read: only together with ACCESSED_BY
        off = int(first_row) * int(cols) * 4
        if off >= self._nbytes:
            return False
        try:
            rc = self._lib.cuMemAdvise(
                ctypes.c_void_p(self._ptr + off),
                ctypes.c_size_t(self._nbytes - off),
                ctypes.c_int(CU_MEM_ADVISE_SET_PREFERRED_LOCATION),
                ctypes.c_int(CU_DEVICE_CPU),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("RoPE lazy cache: cuMemAdvise(PREFERRED_LOCATION=CPU) unavailable (%s: %s)", type(exc).__name__, exc)
            return False
        if rc != 0:
            logger.warning("RoPE lazy cache: cuMemAdvise(PREFERRED_LOCATION=CPU) refused rc=%s -- the unfilled rows populate in VRAM as before", rc)
            return False
        return True

    def to_host(self, used_bytes: int, stream: int = 0) -> Optional[str]:
        """qwen-v100-1223 (FORMHP-ROPE-ROWS): the whole table prefers the host, and what is written of it (``used_bytes``) goes there now, in ``stream``: a table whose readers fetch their rows needs no
        place on the card -- where the driver took it away without a word, and no plan had it. None = done, else why not (the table stays as it is). Only with the device's mapping (ACCESSED_BY):
        without it every read would fault the page back. An explicit prefetch moves pages wherever they are told to (CUDA API, cudaMemPrefetchAsync)."""
        if not getattr(self, "accessed_by", False):
            return "the device has no mapping of it (ACCESSED_BY)"
        rc = self._lib.cuMemAdvise(ctypes.c_void_p(self._ptr), ctypes.c_size_t(self._nbytes), ctypes.c_int(CU_MEM_ADVISE_SET_PREFERRED_LOCATION), ctypes.c_int(CU_DEVICE_CPU))
        if rc != 0:
            return f"cuMemAdvise(PREFERRED_LOCATION=CPU) refused rc={rc}"
        n = min(int(used_bytes), self._nbytes)
        rc = self._lib.cuMemPrefetchAsync(ctypes.c_void_p(self._ptr), ctypes.c_size_t(n), ctypes.c_int(CU_DEVICE_CPU), ctypes.c_void_p(int(stream) or None)) if n > 0 else 0
        return None if rc == 0 else f"cuMemPrefetchAsync refused rc={rc}"

    @property
    def ptr(self) -> int:
        return self._ptr

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def __del__(self):
        try:
            if getattr(self, "_ptr", 0):
                self._lib.cuMemFree(ctypes.c_void_p(self._ptr))
                self._ptr = 0
        except Exception:  # interpreter teardown
            pass


class LazyCosSinState:
    """Bookkeeping for one installed lazy cache."""

    def __init__(self, capacity: int, filled: int, ptr: int, backing):
        self.capacity = int(capacity)
        self.filled = int(filled)
        self.ptr = int(ptr)
        self.backing = backing  # ManagedRowBuffer, or a plain tensor (fallback)
        self.managed = isinstance(backing, ManagedRowBuffer)


def _refresh_min_filled() -> None:
    global _MIN_FILLED
    smallest = 1 << 62
    for module in list(_LAZY_MODULES):
        state = getattr(module, "_lazy_cos_sin", None)
        if state is not None:
            smallest = min(smallest, state.filled)
    _MIN_FILLED = smallest


def install(
    module: "RotaryEmbedding",
    capacity_rows: int,
    cols: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Reserve ``capacity_rows`` and fill the first chunk. None means no.

    Returning None is never a failure of the caller's request: it means this
    layer keeps the eager cache it would have had anyway, so the decision is
    always safe to ignore.
    """
    if not lazy_cache_enabled():
        return None
    if type(module) not in _LAZY_SAFE_CLASSES:
        logger.info(
            "RoPE lazy cache declined for %s: growth hooks not verified for this class",
            type(module).__name__,
        )
        return None
    if capacity_rows < lazy_min_rows():
        return None
    if device.type not in ("cuda", "cpu"):
        # meta above all: the weightless worker and the draft-solo shadow build
        # their layers on meta, where a reservation is neither needed nor
        # meaningful, and a meta buffer that claims to be filled would be a lie
        # with a shape.
        logger.info("RoPE lazy cache declined: device %s", device)
        return None
    if dtype != torch.float32:
        # The managed view is typed through __cuda_array_interface__, which has
        # no bf16 typestr, and a non-fp32 cache is the CPU/npu path anyway.
        logger.info("RoPE lazy cache declined: cache dtype %s is not float32", dtype)
        return None

    return reserve(module, capacity_rows, cols, device, dtype)


def reserve(
    module: "RotaryEmbedding",
    capacity_rows: int,
    cols: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Take (or retake) the reservation. Eligibility is the caller's business.

    Split from install() because ENLARGING a reservation must not re-ask
    whether this layer was ever allowed to be lazy: it already is, and a
    re-check that reads an env would silently drop a live lazy cache back to
    eager on the enlarge path.
    """
    filled = min(capacity_rows, lazy_chunk_rows())
    backing = None
    if device.type == "cuda":
        try:
            backing = ManagedRowBuffer(capacity_rows, cols, device)
            cache = backing.tensor
        except Exception as exc:  # driver refused, no UVM, ...
            logger.warning("RoPE lazy cache declined: %s", exc)
            return None
    else:
        # Correctness-identical fallback for CPU tests. It saves NOTHING --
        # the whole capacity is allocated -- and exists so the lazy code path
        # is exercisable without a GPU.
        cache = torch.empty((capacity_rows, cols), dtype=dtype, device=device)
        backing = cache

    if backing is not None and isinstance(backing, ManagedRowBuffer):
        backing.unfilled_cpu = backing.prefer_cpu_from_row(filled, cols)  # BEFORE the first fill touches a page of the tail
    cache[:filled] = module._build_cos_sin_rows(0, filled, device=device, dtype=dtype)
    module._lazy_cos_sin = LazyCosSinState(
        capacity_rows, filled, cache.data_ptr(), backing
    )
    _LAZY_MODULES.add(module)
    _refresh_min_filled()
    logger.info(
        "RoPE lazy cos/sin cache: reserved %d rows (%.1f MiB %s), filled %d, "
        "the rest is committed only when positions reach it",
        capacity_rows,
        capacity_rows * cols * 4 / 2**20,
        ("managed, accessed-by device" + (", unfilled rows host-preferred" if getattr(backing, "unfilled_cpu", False) else "")
         if getattr(backing, "accessed_by", False) else "managed")
        if isinstance(backing, ManagedRowBuffer) else "eager-fallback",
        filled,
    )
    return cache


def unfilled_cpu_published() -> Optional[bool]:
    """pf2b-prefill-pf2b-1111 R7 (11.11.): what the BOOT's reservations really got -- ``backing.unfilled_cpu`` is set by ``reserve`` from the driver's answer to
    ``prefer_cpu_from_row``. True = every managed cache has its unfilled tail host-preferred (the tail costs the card no VRAM); False = at least one managed
    cache's advice was REFUSED (or never given: no ACCESSED_BY), its tail populates in VRAM; None = no managed cache is reserved (nothing published: CPU tests,
    a card without UVM, or before the boot's reservations). A planner that books the stage's RoPE rows reads this instead of assuming the advice took."""
    managed = []
    for module in list(_LAZY_MODULES):
        state = getattr(module, "_lazy_cos_sin", None)
        backing = getattr(state, "backing", None)
        if isinstance(backing, ManagedRowBuffer):
            managed.append(bool(getattr(backing, "unfilled_cpu", False)))
    if not managed:
        return None
    return all(managed)


def note_growth(module: "RotaryEmbedding") -> None:
    _refresh_min_filled()


def drop(module: "RotaryEmbedding") -> None:
    """Forget a cache that stopped being lazy (see base._relinquish_lazy)."""
    _LAZY_MODULES.discard(module)
    _refresh_min_filled()


def written_rows(module) -> int:
    """Rows of ``module.cos_sin_cache`` that carry values.

    With a lazy reserve the TENSOR is the whole reservation, so shape[0] is a
    ceiling, not a fill. Any caller that caches "how long is the cache" to
    decide whether it needs to grow must ask this instead, or it will cache
    the reservation and never grow again.
    """
    state = getattr(module, "_lazy_cos_sin", None)
    if state is not None:
        return int(state.filled)
    cache = getattr(module, "cos_sin_cache", None)
    return int(cache.shape[0]) if cache is not None else 0


def any_installed() -> bool:
    """True only when some layer actually took the lazy path."""
    return bool(_LAZY_MODULES)


def _staged_extra_for(module, staged_extra: int) -> int:
    """The staged row offset belongs ONLY to the staged cache (a staged module carries ``stage_offsets``, see yarn_staged):
    its positions hold OFF[f] inside, every other module reads unshifted positions. One shared bound made the offset
    inflate the draft's reservation past its capacity and relinquish it into an unbudgeted torch.cat."""
    if staged_extra and getattr(module, "stage_offsets", None) is not None:
        return int(staged_extra)
    return 0


def verify_positions_are_filled(max_position: int, staged_extra: int = 0, where: str = "") -> None:
    """Raise if a position would read reservation that was never written.

    The failure this guards is silent by nature -- unwritten managed memory
    reads as whatever was there, not as an error -- so the guard has to be
    explicit, and it has to be able to fail. Costs a device sync at the call
    site, so it is behind FLLIPER_ROPE_LAZY_VERIFY. ``max_position`` is the
    UNSHIFTED bound every unshifted cache reads; ``staged_extra`` lifts it
    per module only for the staged cache.
    """
    for module in list(_LAZY_MODULES):
        state = getattr(module, "_lazy_cos_sin", None)
        bound = max_position + _staged_extra_for(module, staged_extra)
        if state is not None and bound >= state.filled:
            raise AssertionError(
                f"RoPE lazy cache read past the fill at {where}: position "
                f"{bound} >= filled {state.filled} (capacity {state.capacity})"
            )


def min_filled() -> int:
    """The smallest filled count over all installed caches (the fast-path bound: a position below it needs no fill anywhere)."""
    return int(_MIN_FILLED)


def fill_in_place(max_position: int, staged_extra: int = 0, slack: int = 0, staged_need: Optional[int] = None) -> list:
    """formhp-ropelazy-1108: the ENGINE-EVENT fill (RUN offer / join, formhp_rope_event). Like ``ensure_capacity_for_position`` it fills every
    installed cache up to its own bound, but it NEVER reallocates: the C++ round engine's recorded programs and graphs baked the cache address,
    and ``_relinquish_lazy_cos_sin_cache`` moves it without a ``note_realloc`` -- under a live RUN that is a read of freed memory. So:

    * a bound past the reservation is CLAMPED to its last row (filled in place to the capacity) and reported ``clamped``; when even the hard
      bound (``max_position - slack``: the caller's margin taken off) is past it, also ``uncovered`` -- the engine path never reallocates;
    * a cache whose buffer was already replaced (``data_ptr != state.ptr``) is not touched and reported ``moved``.

    Returns one dict per module that needed something (``module`` ``old`` ``new`` ``need`` ``capacity`` ``clamped`` ``uncovered`` ``moved``); an empty list
    when every cache already covers the bound (the fast path: one int comparison). Capture is the caller's check (it names it).

    ``staged_need`` (formhp-yarnstage-run-1108): the STAGED cache's absolute need (per row exclusive end - 1 + OFF[stage], plus the caller's
    margin) instead of ``max_position + staged_extra``; unshifted caches keep ``max_position``."""
    hi = max(int(max_position) + max(0, int(staged_extra)), int(staged_need) if staged_need is not None else 0)
    if hi < _MIN_FILLED:
        return []
    out = []
    for module in list(_LAZY_MODULES):
        state = getattr(module, "_lazy_cos_sin", None)
        if state is None:
            continue
        if staged_need is not None and getattr(module, "stage_offsets", None) is not None:
            need = int(staged_need)
        else:
            need = int(max_position) + _staged_extra_for(module, staged_extra)
        if need < state.filled:
            continue
        ent = dict(module=type(module).__name__, old=int(state.filled), new=int(state.filled), need=need, capacity=int(state.capacity),
                   clamped=False, uncovered=False, moved=False)
        cache = getattr(module, "cos_sin_cache", None)
        if cache is None or int(cache.data_ptr()) != int(state.ptr):
            ent["moved"] = True
            out.append(ent)
            continue
        if need >= state.capacity:
            ent["clamped"] = True
            ent["uncovered"] = need - max(0, int(slack)) >= state.capacity
            need = state.capacity - 1
        if need >= state.filled:
            module._ensure_cos_sin_cache_length(need)   # need < capacity and the pointer is the reservation's: the in-place lazy branch only
        ent["new"] = int(state.filled)
        out.append(ent)
    return out


def ensure_capacity_for_position(max_position: int, staged_extra: int = 0) -> None:
    """Grow every installed lazy cache so its own bound (``max_position``, plus the staged offset for the staged cache)
    is filled.

    Called once per batch from the model runner with host-side numbers, so
    it costs an int comparison on the overwhelming majority of batches and
    never synchronizes with the device.
    """
    if max_position + max(0, int(staged_extra)) < _MIN_FILLED:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        # Never write into a cache while a graph is being recorded: the fill
        # would be baked into the graph and replayed forever. Capture runs on
        # dummy positions well inside the initial chunk, so there is nothing
        # to grow for.
        return
    for module in list(_LAZY_MODULES):
        module._ensure_cos_sin_cache_length(max_position + _staged_extra_for(module, staged_extra))
