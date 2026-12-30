"""Stage 4b: the mamba (GDN) anchor host pool whose rows beyond the
staging slots ARE the mamba arena's slots.

Stage 3/4 gave the KV pages a home in the shared arena and a direct write
into it; the recurrent states still travelled through a 13-slot host anchor
pool (--hicache-mamba-host-mib 600) into the store thread and out again --
the wall the park test died on (xsn187: "host anchor pool exhausted",
controller.write None). Here every arena slot holds one canonical GDN blob
(all layers, all heads; ``MambaBlobSpec``), and this rank owns the byte
ranges of its layers and heads inside it (``temporal_extents`` /
``conv_extents``, the same cut the store reads and writes). The pool keeps
strided views on those ranges, one per local layer and conv segment, so a
backup is a device->host index copy into the view and a load is the
reverse -- no serialisation, no payload copy, no anchor pool.

Ids: [0, S) staging (the old anchor slots, kept for nodes without hashes),
[S, S+A) arena slot id-S, [S+A, S+A+2^22) read placeholders resolved in
place at prefetch time.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import logging
import os
import time
import threading
from typing import Optional, Sequence

import torch

from flliper.srt.mem_cache.memory_pool_host import MambaPoolHost
from flliper.srt.mem_cache.pool_host.copy_order import CopyOrders
from flliper.srt.mem_cache.storage.file.hicache_arena import free_named
from flliper.srt.pdflip import ple_state
from flliper.srt.mem_cache.pool_host.arena_pool import (
    PLACEHOLDERS,
    ArenaMHAHostPool,
    _arena_page_load_mode,
    _pinned_to,
    _select_rows_async,
    index_to_device_async,
    load_index_async,
)

logger = logging.getLogger(__name__)

#: MAMBA-STAGING-HWM: the period of the instrument's line while staging rows are used
MAMBA_STAGING_HWM_LOG_S = 60.0


_STATE_LOAD_N = 0
_BYPASS_N = [0]

#: ANCHOR-BYPASS (14.10.): an anchor blob the mamba arena has no slot for is
#: read from L3 into a host staging row instead of being a miss. Unset = on;
#: 0/false/no/off = the arena-only read (a full arena is a miss after the wait).
ENV_ANCHOR_BYPASS = "FLLIPER_PDFLIP_MAMBA_ANCHOR_BYPASS"


def anchor_bypass_on(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_ANCHOR_BYPASS, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _arena_state_load_block_bytes() -> int:
    try:
        return max(1 << 20, int(os.environ.get("FLLIPER_PDFLIP_ARENA_STATE_LOAD_BLOCK_BYTES", str(256 << 20))))
    except ValueError:
        return 256 << 20


#: DP-NACHLAUF 02.10.: the staging rows' per-layer load with device rows on
#: the card -- gather, pinned, non-blocking H2D, index_copy_ (no host wait on
#: the forward-fenced load stream). Unset = on; 0/false/no/off = the base path.
ENV_MAMBA_REST_DEVICE_ROWS = "FLLIPER_PDFLIP_MAMBA_REST_DEVICE_ROWS"


def mamba_rest_device_rows_on(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_MAMBA_REST_DEVICE_ROWS, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: DP-NACHLAUF 02.10. (N5p b6a6a5c08d, every 27B boot of the day): one
#: start_loading carries TWO mamba transfers on this pool (``PDFLIP-ARENA-STATE-
#: LOAD n=1``/``n=2`` per load, ``mamba.pre_n=66`` = 2 x 33 layers). The single
#: ``_state_loaded_key`` held only the LAST layer-0 key, so on every layer > 0
#: both transfers missed it and ran the per-layer path -- ``device_indices
#: .cpu()`` (a host wait on the load stream, queued behind the KV H2D) and
#: pageable copies: PP0 ``mamba=206`` against 9 ms of timed sub-stages,
#: growing with the KV tokens at ~7 GB/s (2164 tok 52 ms ... 77824 tok 218 ms).
#: Every key whose layer-0 state load ran is remembered (the last 8). Unset =
#: on; 0/false/no/off = the single key.
ENV_MAMBA_STATE_KEYS = "FLLIPER_PDFLIP_MAMBA_STATE_KEYS"


def mamba_state_keys_on(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_MAMBA_STATE_KEYS, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _kernel_on(dev) -> bool:
    """Is there a card behind ``dev`` for the pointer/stride kernel? One door, so the desk can run a state's write on a box without one."""
    return dev.type == "cuda"


def _arrived(dev) -> None:
    """Waits for the current stream (the write's own), nothing else."""
    if dev.type == "cuda":
        torch.cuda.current_stream(dev).synchronize()


_STATE_CLOCK: dict = {}


def _state_clock():
    """What a state's write costs on the card, by the way it took (arena_write.WriteClock: events on the write's own stream, never waited for)."""
    c = _STATE_CLOCK.get("c")
    if c is None:
        from flliper.srt.pdflip import arena_write as _aw

        c = _STATE_CLOCK["c"] = _aw.WriteClock()
    return c


def _state_key_loaded(pool, key) -> bool:
    if getattr(pool, "_state_loaded_key", None) == key:
        return True
    return mamba_state_keys_on() and key in (getattr(pool, "_state_loaded_keys", None) or ())


def _state_key_note(pool, key) -> None:
    pool._state_loaded_key = key
    keys = getattr(pool, "_state_loaded_keys", None)
    if keys is None:
        keys = pool._state_loaded_keys = []
    if key in keys:
        keys.remove(key)
    keys.append(key)
    del keys[:-8]


def _state_key_drop(pool, key) -> None:
    pool._state_loaded_key = None
    keys = getattr(pool, "_state_loaded_keys", None)
    if keys and key in keys:
        keys.remove(key)


def _load_sub(pool) -> dict:
    """H2D phase 1 (a): CPU ms of the mamba state load's sub-stages, summed
    over one start_loading; the hybrid host pool folds them into the
    ``PDFLIP-START-LOADING components_ms`` line as ``mamba.<stage>`` and clears
    them. Instrument only."""
    sub = getattr(pool, "_pdflip_load_sub", None)
    if sub is None:
        sub = pool._pdflip_load_sub = {}
    return sub


def merge_state_extents(comp):
    """H12: the compact extents ``(cursor, arena_off, len)`` merged wherever
    the next one continues the previous one in the arena slot too. The
    compact side is contiguous by construction, so a merged run is ONE copy
    from the slot into the stage row."""
    runs = []
    for cur, off, ln in comp:
        if runs and runs[-1][1] + runs[-1][2] == off and runs[-1][0] + runs[-1][2] == cur:
            runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + ln)
        else:
            runs.append((cur, off, ln))
    return runs


_LIBC = []


def prefault_range(addr: int, n: int) -> bool:
    """MADV_POPULATE_WRITE on [addr, addr + n) (page-rounded): the pages of the tmpfs-backed arena are allocated, zeroed and mapped HERE -- through ctypes, so without the GIL -- instead of inside ``cudaHostRegister``, where the
    driver does it under its lock (hf7d: the registration of a stage starved the scheduler's CUDA calls). What stays inside the driver call is pinning and the device mapping. False = the kernel refused (older than 5.14): the
    registration populates as before."""
    import ctypes

    if not _LIBC:
        _LIBC.append(ctypes.CDLL(None, use_errno=True))
    start = int(addr) & ~4095
    end = (int(addr) + int(n) + 4095) & ~4095
    return int(_LIBC[0].madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), 23)) == 0   # MADV_POPULATE_WRITE


def _state_block_dma(slot_view, dev_stage, slots, runs) -> int:
    """H12: this rank's extents of each slot copied straight from the
    registered mamba arena into the device stage row (no pinned CPU gather).
    Both the pre-pin (pieces of whole slots from slot 0) and the lazy pin
    (runs of whole slots) register whole slots, so an extent -- which never
    leaves its slot -- lies inside one registration. Returns the copies
    issued."""
    for i, slot in enumerate(slots):
        src = slot_view[slot]
        for cur, off, ln in runs:
            dev_stage[i, cur:cur + ln].copy_(src[off:off + ln], non_blocking=True)
    return len(slots) * len(runs)


def _arena_state_load_on() -> bool:
    # xsn337/338: 571-706 ms vs 432 per-layer -- opt-in back then. 19.09. xsn397 (compact
    # stage, only this rank's extents): the wake pass 1039 ms vs 1368-1392 with the
    # per-layer path (48 layers x synchronous pageable copies, the first one waiting
    # out the whole page DMA), flip 3.36 s vs 3.66, needle MATCH -> DEFAULT ON.
    return str(os.environ.get("FLLIPER_PDFLIP_ARENA_STATE_LOAD", "1")).strip().lower() not in ("0", "false", "no", "off")


def _contig_strides(shape):
    strides = []
    acc = 1
    for d in reversed(tuple(shape)):
        strides.append(acc)
        acc *= int(d)
    return tuple(reversed(strides))


class ArenaMambaPoolHost(CopyOrders, MambaPoolHost):
    arena_read = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._arena_init_fields()
        # +254 MiB fix (a): the device state stage is dropped at a sleep
        from flliper.srt.pdflip import sleep_staging as _ss

        _ss.register_mamba_pool(self)

    def _arena_init_fields(self) -> None:
        self.staging_rows = int(self.size)
        self.arena = None
        self.arena_slots = 0           # the ACTIVE slot count (it grows by stage: grow_begin / grow_commit)
        self.id_slots = 0              # formhp-linec-1112: the slot count of the ID space = the file's geometry count (a growing arena must not shift the placeholder ids above the slot ids)
        self.row_slot = None  # never a draft role; keeps the shared helpers on the row path
        self._read_ph_next = 0
        self.id_space = self.staging_rows
        self._backend = None
        self._pdflip_parts = None  # (spec, ratios, rank, layer_lo, layer_hi) from the controller
        self._own_extents: Optional[list] = None
        self._page_bytes = 0
        self._pending: dict = {}
        self._pin = False
        self._pin_base = 0
        self._pin_bytes = 0
        self._pinned = None
        self._t_views: Optional[list] = None      # per local layer: (A, *temporal_shape)
        self._c_views: Optional[list] = None      # per conv buffer: per local layer: [(ch0, n, view)]

    # -- binding -------------------------------------------------------------------
    def ensure_bound(self, storage_backend, role: str = "mamba") -> bool:
        if self.arena is not None:
            return True
        parts = self._pdflip_parts
        blob = getattr(storage_backend, "canonical_mamba_blob", None)
        if parts is None or blob is None:
            return False
        try:
            arena = storage_backend._arena_for(int(blob.total_bytes))
            if arena is None:
                return False
            self.bind(arena, int(blob.total_bytes), parts)
            self._backend = storage_backend
            _reg = getattr(storage_backend, "register_keep_pool", None)
            if callable(_reg):  # EVICT-KEEP: the clock evict passes over the parked anchors
                _reg(arena, self)
            return True
        except Exception as exc:  # noqa: BLE001 - loud, never silent
            logger.error("#1427 mamba arena host pool bind failed: %r", exc)
            return False

    def bind(self, arena, total_bytes: int, parts, pin: bool = True) -> None:
        from flliper.srt.mem_cache.hicache_migrate import conv_extents, temporal_extents

        spec, ratios, rank, lo, hi = parts
        L = int(self.num_mamba_layers)
        if hi - lo != L:
            raise ValueError(f"#1427 mamba window covers {hi - lo} layers, this pool has {L}")
        if len(self.conv_state_shapes) != 1:
            raise ValueError("#1427 the mamba arena views expect exactly one conv buffer")
        t_ext = temporal_extents(spec, list(ratios), int(rank))[lo:hi]
        c_ext = conv_extents(spec, list(ratios), int(rank))[3 * lo: 3 * hi]
        A_act = int(arena.slots)
        A = int(getattr(arena, "slots_max", 0) or A_act)       # formhp-linec-1112: views / bit maps / the id space cover the file's geometry; only the first A_act slots are active and pinned
        slot_bytes = int(arena.slot_bytes)
        if slot_bytes != int(total_bytes):
            raise ValueError(f"#1427 arena slot {slot_bytes} B != mamba blob {total_bytes} B")
        data_off = int(arena.data_offset())
        e_t = int(self.temporal_dtype.itemsize)
        e_c = int(self.conv_dtype.itemsize)
        if slot_bytes % e_t or slot_bytes % e_c:
            raise ValueError("#1427 mamba blob bytes are not a multiple of the state itemsizes")
        t_shape = tuple(int(d) for d in self.temporal_state_shape)
        t_row = int(self.temporal_state_elem_size) * e_t
        conv_shape = tuple(int(d) for d in self.conv_state_shapes[0])
        width = conv_shape[-1]
        per_ch = width * e_c

        def _view(dtype, e, off, shape):
            if off % e:
                raise ValueError(f"#1427 extent offset {off} not aligned to {e}")
            rows_elems = 1
            for d in shape:
                rows_elems *= d
            count = (A - 1) * (slot_bytes // e) + rows_elems
            t = torch.frombuffer(arena._mm, dtype=dtype, count=count, offset=data_off + off)
            return t.as_strided((A,) + tuple(shape), (slot_bytes // e,) + _contig_strides(shape))

        t_views, c_views, extents = [], [], []
        for l in range(L):
            off, ln = int(t_ext[l][0]), int(t_ext[l][1])
            if ln != t_row:
                raise ValueError(f"#1427 temporal extent {ln} B != this pool's row {t_row} B")
            t_views.append(_view(self.temporal_dtype, e_t, off, t_shape))
            extents.append((off, ln))
            segs, ch0 = [], 0
            for j in range(3):
                off_j, ln_j = int(c_ext[3 * l + j][0]), int(c_ext[3 * l + j][1])
                if ln_j % per_ch:
                    raise ValueError(f"#1427 conv extent {ln_j} B is not whole channels of {per_ch} B")
                n_j = ln_j // per_ch
                segs.append((ch0, n_j, _view(self.conv_dtype, e_c, off_j, (n_j, width))))
                extents.append((off_j, ln_j))
                ch0 += n_j
            if ch0 != conv_shape[0]:
                raise ValueError(f"#1427 conv segments cover {ch0} channels, the row has {conv_shape[0]}")
            c_views.append(segs)
        self._t_views = t_views
        self._c_views = [c_views]
        self._own_extents = extents
        self._page_bytes = slot_bytes
        # xsn332: the whole slot as ONE (A, slot_bytes) uint8 view -- the
        # all-layers loader gathers slots into a pinned stage and splits the
        # layers on the device (the KV page loader's shape, 5.9-12 GB/s).
        _buf_all = torch.frombuffer(arena._mm, dtype=torch.uint8)
        self._slot_view = _buf_all[data_off:data_off + A * slot_bytes].view(A, slot_bytes)
        self._state_stage = None
        self._state_loaded_key = None
        self._state_loaded_keys = []
        self._layout = {"L": L, "t_shape": t_shape, "conv_shape": conv_shape, "width": width,
                        "t_ext": [(int(t_ext[l][0]), int(t_ext[l][1])) for l in range(L)],
                        "c_ext": [[(int(c_ext[3 * l + j][0]), int(c_ext[3 * l + j][1])) for j in range(3)] for l in range(L)]}
        # formhp-l3finite-1102: the storage layer content-checks this blob layout on every L2 -> L3 write and L3 -> L2 load (finite +
        # one CRC32 per layer), from exactly the extents validated above
        try:
            from flliper.srt.mem_cache.hicache_storage import register_state_layout

            def _kind(dt):
                return {torch.float32: "f4", torch.float16: "f2", torch.bfloat16: "bf16"}.get(dt, "raw")

            register_state_layout(slot_bytes, [
                [(int(t_ext[l][0]), int(t_ext[l][1]), e_t, _kind(self.temporal_dtype))]
                + [(int(c_ext[3 * l + j][0]), int(c_ext[3 * l + j][1]), e_c, _kind(self.conv_dtype)) for j in range(3)]
                for l in range(L)
            ])
        except Exception as exc:  # noqa: BLE001 - named; the blob then passes unchecked as before
            logger.warning("formhp-l3finite: state layout not registered (%s: %s) -- L3 state blobs pass unchecked", type(exc).__name__, exc)
        # K2B-1102: the device finite check's per-slot bits of THIS arena (state_finite); the L3 writers read them by arena
        from flliper.srt.mem_cache import state_finite as _sf

        _sf.register(arena, self)
        self._pin = bool(pin and torch.cuda.is_available())
        buf = torch.frombuffer(arena._mm, dtype=torch.uint8)
        self._pin_base = int(buf.data_ptr()) + data_off
        self._pin_bytes = slot_bytes
        self._pinned = getattr(arena, "_pinned_slots", None)
        if self._pinned is None:
            self._pinned = arena._pinned_slots = torch.zeros(A, dtype=torch.bool)
        if self._pin and os.environ.get("FLLIPER_HICACHE_ARENA_PREPIN", "1") == "1" and not bool(self._pinned[:A_act].all()):
            # the whole mamba arena registered once at bind (see arena_pool.bind)
            import time as _time
            from flliper.srt.mem_cache.pool_host.arena_pool import _CUDA_HOST_REGISTER_FLAGS, _CUDA_ERROR_ALREADY_REGISTERED
            t0 = _time.perf_counter()
            cudart = torch.cuda.cudart()
            total = A_act * slot_bytes                 # only the ACTIVE slots are registered (and first-touched = host RAM) at bind
            step = max(slot_bytes, ((1 << 30) // slot_bytes) * slot_bytes)
            off = 0
            while off < total:
                n = min(step, total - off)
                rc = cudart.cudaHostRegister(self._pin_base + off, n, _CUDA_HOST_REGISTER_FLAGS)
                if int(rc) not in (0, _CUDA_ERROR_ALREADY_REGISTERED):
                    raise RuntimeError(f"#1436 cudaHostRegister(mamba arena {off}+{n}) failed: {int(rc)}")
                if int(rc):  # formhp-va208-1026: 712 accepted -> named + cleared, never left for torch's launch check
                    from flliper.srt.utils.cuda_tolerated import tolerate

                    tolerate(f"cudaHostRegister(mamba arena {off}+{n})", rc, consequence="already registered, kept as pinned")
                off += n
            self._pinned[:A_act] = True
            logger.info("#1436 mamba arena pre-pinned: %.2f GiB in %.1f s (active %d of %d slots)", total / (1 << 30), _time.perf_counter() - t0, A_act, A)
        self.arena = arena
        from flliper.srt.pdflip import handoff_pending as _hp248e

        _hp248e.bind_arena(self, arena)  # the clock evict finds the anchor order
        self.arena_slots = A_act
        self.id_slots = A
        self.id_space = self.staging_rows + A + PLACEHOLDERS
        logger.info("#1427 mamba arena host pool bound staging=%d slots=%d layers=[%d,%d) extents=%d%s",
                    self.staging_rows, A_act, lo, hi, len(extents), (" slots_max=%d" % A) if A != A_act else "")

    # -- formhp-linec-1112: stage-wise growth of the anchor arena ---------------------
    #: The pages of a stage are registered (cudaHostRegister) on a SIDE THREAD, ONE SLOT PER SCHEDULER PASS, and a slot is activated (arena.c arena_grow) only after it is registered whole (review A2: no claim can ever meet an
    #: active slot that is not pinned). hf7d: (1) 16-MiB pieces put registration boundaries INSIDE an extent and the dma state load (``_state_block_dma``, H12: "an extent never leaves its slot, so it lies inside ONE
    #: registration") got cudaErrorInvalidValue on every copy that spans one -- a registration is therefore a WHOLE SLOT (it was decided against extent-aligned pieces: ``_state_block_dma`` merges touching extents
    #: into runs, the cuts would have to follow those runs, thousands of registrations); (2) 221 back-to-back registrations starved the scheduler's CUDA calls (decode step p50 541 ms against 53 ms): one slot per pass, and the
    #: slot's pages are populated BEFORE the registration (``prefault_range``: MADV_POPULATE_WRITE, no GIL, no driver lock) so that the locked call only pins and maps.
    _GROW_CHUNK = 0   # unused: a registration is a whole slot (kept so that an old FLLIPER_HICACHE_ARENA_GROW_CHUNK_BYTES is harmless)
    _PASS_EV = threading.Event()   # set by every scheduler drain pass (anchor_arena_grow.note_pass): the side thread registers ONE slot per pass

    @classmethod
    def note_scheduler_pass(cls) -> None:
        cls._PASS_EV.set()

    def grow_begin(self, new_active: int) -> bool:
        """Start the growth up to ``new_active`` slots (capped at the file's ``slots_max``): the new slots' pages are registered on a side thread, piece by piece; ``grow_commit`` (scheduler thread, at a drain) activates the slots
        whose pieces are all registered. False = nothing started (no arena, a growth or a shrink is under way, nothing to add)."""
        if self.arena is None or self.__dict__.get("_grow_job") or self.__dict__.get("_shrink_job"):
            return False
        old = int(self.arena_slots)
        want = min(int(new_active), int(self.arena.slots_max))
        if want <= old:
            return False
        job = {"old": old, "want": want, "done": False, "err": None, "chunks": [], "done_slots": 0, "committed": 0, "slot_first_chunk": [],
               "piece_ms": [], "pop_ms": [], "t0": time.perf_counter(), "thread": None}
        self._grow_job = job
        if not (self._pin and os.environ.get("FLLIPER_HICACHE_ARENA_PREPIN", "1") == "1"):
            job["done"] = True
            job["done_slots"] = want - old
            return True
        dev = torch.cuda.current_device()
        base, sb = int(self._pin_base), int(self._pin_bytes)
        prefault_on = os.environ.get("FLLIPER_HICACHE_ARENA_GROW_PREFAULT", "1") == "1"

        def _run():
            try:
                torch.cuda.set_device(dev)
                from flliper.srt.mem_cache.pool_host.arena_pool import _CUDA_HOST_REGISTER_FLAGS

                cudart = torch.cuda.cudart()
                for slot in range(old, want):
                    job["slot_first_chunk"].append(len(job["chunks"]))
                    ptr, n = base + slot * sb, sb
                    if prefault_on:
                        t = time.perf_counter()
                        if not prefault_range(ptr, n):
                            job["prefault_fail"] = job.get("prefault_fail", 0) + 1
                        job["pop_ms"].append((time.perf_counter() - t) * 1000.0)
                    t = time.perf_counter()
                    rc = int(cudart.cudaHostRegister(ptr, n, _CUDA_HOST_REGISTER_FLAGS))
                    job["piece_ms"].append((time.perf_counter() - t) * 1000.0)
                    if rc:   # review A2: ALREADY_REGISTERED is an error here -- a range that is "pinned" by someone else's registration is not ours to unregister at a shrink
                        raise RuntimeError(f"#1436 cudaHostRegister(mamba arena grow slot {slot}) failed: {rc}")
                    job["chunks"].append((ptr, n))
                    job["done_slots"] = slot - old + 1          # the slot is registered whole: it may be activated
                    # ONE slot per scheduler pass: the thread waits for the next drain pass (an event of the scheduler, no clock; the 1 s timeout only keeps an idle scheduler from stalling the growth)
                    ArenaMambaPoolHost._PASS_EV.clear()
                    ArenaMambaPoolHost._PASS_EV.wait(1.0)
            except Exception as exc:  # noqa: BLE001 -- named at the commit; the pieces of the incomplete slot are given back, the finished slots stand
                job["err"] = repr(exc)
                try:
                    rt = torch.cuda.cudart()
                    keep = job["slot_first_chunk"][job["done_slots"]] if job["done_slots"] < len(job["slot_first_chunk"]) else len(job["chunks"])
                    for ptr, _n in job["chunks"][keep:]:
                        rt.cudaHostUnregister(ptr)
                    del job["chunks"][keep:]
                except Exception:  # noqa: BLE001
                    pass
            finally:
                job["done"] = True

        t = threading.Thread(target=_run, name="arena-grow-register", daemon=True)
        job["thread"] = t
        t.start()
        return True

    def grow_commit(self):
        """Scheduler thread, once per drain pass while a growth is under way: activate the slots whose pieces are all registered (arena.c ``arena_grow``), mark them pinned, move ``arena_slots``. Returns
        ``(old_active, new_active, finished, err)`` -- ``finished`` when the side thread is done and every finished slot is committed (the stage is recorded then, the job closed), ``err`` the registration error (a
        failed slot's pieces are already given back; the slots finished before it stand). A C count other than the one asked for (another user changed the arena) is named, the uncommitted registrations are given back and the
        job closed: those slots are pinned lazily."""
        job = self.__dict__.get("_grow_job")
        if job is None:
            return int(self.arena_slots), int(self.arena_slots), True, None
        old0, c = int(job["old"]), int(job["committed"])
        ready = int(job["done_slots"])
        before = int(self.arena_slots)
        if ready > c:
            expect = old0 + ready
            new = int(self.arena.grow(expect))
            if new != expect:
                logger.warning("#1436 mamba arena grow: C and pool diverged -- asked %d slots, the file's active count is now %d (another user process changed the arena? growth is single-user): the uncommitted registrations "
                               "are given back, those slots are pinned lazily by pin_slots", expect, new)
                if self._pin and job["chunks"]:
                    rt = torch.cuda.cudart()
                    first = job["slot_first_chunk"][c] if c < len(job["slot_first_chunk"]) else len(job["chunks"])
                    for ptr, _n in job["chunks"][first:]:
                        rt.cudaHostUnregister(ptr)
                    del job["chunks"][first:]
                self.arena_slots = max(new, before)
                self._grow_job = None
                return before, int(self.arena_slots), True, "diverged"
            self._pinned[old0 + c:expect] = True
            self.arena_slots = expect
            job["committed"] = ready
        finished = bool(job["done"]) and int(job["committed"]) >= int(job["done_slots"])
        if finished:
            self._grow_job = None
            if int(job["committed"]) > 0:
                self.__dict__.setdefault("_grow_stages", []).append((old0, old0 + int(job["committed"]), list(job["chunks"])))
                pm, pp = sorted(job["piece_ms"]), sorted(job["pop_ms"])
                logger.info("#1436 mamba arena grown: slots %d -> %d, %.2f GiB registered in %.1f s on the side thread (%d slot(s), one per scheduler pass; register_ms p50=%.2f p90=%.2f max=%.2f -- the call under the "
                            "driver lock; prefault_ms p50=%.2f p90=%.2f max=%.2f -- outside it, fail=%d)", old0, old0 + int(job["committed"]), int(job["committed"]) * int(self._pin_bytes) / (1 << 30),
                            time.perf_counter() - job["t0"], len(job["chunks"]), pm[len(pm) // 2] if pm else 0.0, pm[int(0.9 * (len(pm) - 1))] if pm else 0.0, pm[-1] if pm else 0.0,
                            pp[len(pp) // 2] if pp else 0.0, pp[int(0.9 * (len(pp) - 1))] if pp else 0.0, pp[-1] if pp else 0.0, int(job.get("prefault_fail", 0)))
        return before, int(self.arena_slots), finished, job.get("err") if finished else None

    def grow_blocking(self, new_active: int) -> int:
        """Begin + wait + commit in one call: NOT for the scheduler thread (tests, offline tools). Returns the active count."""
        if not self.grow_begin(new_active):
            return int(self.arena_slots)
        t = self._grow_job.get("thread")
        if t is not None:
            t.join()
        try:
            self.grow_commit()
        except Exception:  # noqa: BLE001
            logger.warning("#1436 mamba arena grow failed", exc_info=True)
        return int(self.arena_slots)

    def shrink_begin(self, streams=()) -> bool:
        """Give back the LAST grown stage when all its slots are FREE and unreferenced (arena.c ``arena_shrink`` decides under the slot states: the slots are parked at once). The stage is unregistered and its pages returned to tmpfs only
        after an event recorded on every stream that may still read it has completed (``shrink_poll``, review A5) -- never a sync on the scheduler thread. False = nothing started (stage in use / none / a job under way)."""
        stages = self.__dict__.get("_grow_stages")
        if self.arena is None or not stages or self.__dict__.get("_shrink_job") or self.__dict__.get("_grow_job"):
            return False
        lo, hi, _chunks = stages[-1]
        if int(self.arena.shrink(lo)) >= hi:
            return False                             # a slot of the stage is not free: nothing changed
        events = []
        if self._pin and torch.cuda.is_available():
            seen = []
            for st in [torch.cuda.current_stream()] + [x for x in streams if x is not None]:
                if any(st is x for x in seen):
                    continue
                seen.append(st)
                ev = torch.cuda.Event()
                ev.record(st)
                events.append(ev)
        self._shrink_job = {"lo": lo, "hi": hi, "events": events, "thread": None, "dev": (torch.cuda.current_device() if (self._pin and torch.cuda.is_available()) else 0)}
        self.arena_slots = lo
        return True

    def shrink_poll(self):
        """Scheduler thread, at a drain, two steps (review S1: neither the unregister calls nor the fallocate run on the scheduler thread). Step 1, once every event of the job completed: ``cudaHostUnregister`` of the stage's chunks
        and the PUNCH_HOLE go to the side thread ``arena-grow-register``. Step 2, when that thread is done: the bookkeeping. Returns None while a step is pending (or no job); else ``("shrunk", before, after)`` /
        ``("kept", before, after, why)`` (a cudaHostUnregister that failed: no PUNCH_HOLE, review A2b -- the stage is re-activated when nothing of it was unregistered, else it stays parked and registered, named, and asked
        again at the next shrink)."""
        job = self.__dict__.get("_shrink_job")
        if job is None:
            return None
        lo, hi = int(job["lo"]), int(job["hi"])
        stages = self.__dict__["_grow_stages"]
        if job.get("thread") is None:
            if not all(ev.query() for ev in job["events"]):
                return None
            _lo, _hi, chunks = stages[-1]
            job["chunks"] = list(chunks)
            job["done"] = False

            def _run():
                left, failed = list(chunks), None
                try:
                    if self._pin and chunks:
                        if torch.cuda.is_available():
                            torch.cuda.set_device(job["dev"])
                        rt = torch.cuda.cudart()
                        for ptr, n in chunks:
                            rc = int(rt.cudaHostUnregister(ptr))
                            if rc:
                                failed = f"cudaHostUnregister({hex(ptr)}+{n}) failed: {rc}"
                                break
                            left.pop(0)
                            ArenaMambaPoolHost._PASS_EV.clear()
                            ArenaMambaPoolHost._PASS_EV.wait(1.0)   # one chunk per scheduler pass, like the growth
                    if not failed:                  # review A2b: no PUNCH_HOLE after a failed unregister
                        try:
                            self.arena.punch_hole(lo, hi)
                        except Exception as exc:  # noqa: BLE001
                            job["punch_err"] = repr(exc)
                except Exception as exc:  # noqa: BLE001
                    failed = failed or f"shrink thread raised {exc!r}"
                finally:
                    job["left"], job["failed"] = left, failed
                    job["done"] = True

            job["thread"] = threading.Thread(target=_run, name="arena-grow-register", daemon=True)
            job["thread"].start()
            return None
        if not job.get("done"):
            return None
        self._shrink_job = None
        chunks, left, failed = job["chunks"], job["left"], job["failed"]
        stages[-1] = (lo, hi, left)
        if failed:
            if len(left) == len(chunks):
                self.arena.grow(hi)              # nothing was unregistered: the stage is whole again
                self.arena_slots = hi
                logger.warning("#1436 mamba arena shrink: %s -- the stage stays (re-activated), no pages were returned", failed)
                return ("kept", hi, hi, failed)
            logger.warning("#1436 mamba arena shrink: %s after %d of %d chunk(s) -- the stage stays parked and registered (no PUNCH_HOLE), asked again at the next shrink", failed, len(chunks) - len(left), len(chunks))
            return ("kept", hi, lo, failed)
        self._pinned[lo:hi] = False
        if job.get("punch_err"):
            logger.warning("#1436 mamba arena shrink: the pages were not returned to tmpfs: %s", job["punch_err"])
        stages.pop()
        return ("shrunk", hi, lo)

    # -- shared arena helpers (row path, no draft mapping) -------------------------
    pin_slots = ArenaMHAHostPool.pin_slots
    _claim = ArenaMHAHostPool._claim
    _found_complete_list = ArenaMHAHostPool._found_complete_list   # KVLEITER-1022 review A1
    claim_needs_room = ArenaMHAHostPool.claim_needs_room     # S108 A2: the turn end's no-room-making probe
    _evict_for_claim = ArenaMHAHostPool._evict_for_claim     # H81: the claim's room, no disk I/O
    make_secured_room = ArenaMHAHostPool.make_secured_room   # KVLEITER-1022: the turn end's stage-(i) room
    release_tree_rows = ArenaMHAHostPool.release_tree_rows   # H81: the tree reset's release
    take_lost_slots = ArenaMHAHostPool.take_lost_slots   # A2: the anchors a late ack lost

    def complete_write(self, host_indices: torch.Tensor, orders=None) -> int:
        """The page pool's, for the slots the acknowledgement may finish (FORMHP-ACK-BY-WRITE, ``copy_order``): its own order's, copied.
        ``orders``: the write's receipt; the refused slots wait in ``take_refused_orders``."""
        return ArenaMHAHostPool.complete_write(self, self.orders_to_finish(host_indices, orders))

    def abort_write(self, host_indices: torch.Tensor, behind=None) -> None:
        self.order_end([int(r) - self.staging_rows for r in host_indices.reshape(-1).tolist()], "aborted")
        return ArenaMHAHostPool.abort_write(self, host_indices, behind)

    _slots_of = ArenaMHAHostPool._slots_of
    # L15-12c-E2a: the anchor's L2 identity reads the same complete census
    # (self.arena.complete_census); nothing mamba-specific in the body.
    slot_gens = ArenaMHAHostPool.slot_gens
    # xsn356: the borrowed _claim/complete_write/abort_write call these too
    _pend_mark = ArenaMHAHostPool._pend_mark
    _pend_pop = ArenaMHAHostPool._pend_pop
    _pending_mask = None   # the mamba pool keeps the dict only (1 state per node)
    # only the mamba anchor arena reaps orphaned direct claims (its anchor
    # claims are decided per P rank); a form without arena anchor claims (27B:
    # host_anchor_slots) never claims here, so there is nothing to reap.
    _pdflip_reaps_orphan_claims = True
    #: a pending hand-off keeps its END anchor in this arena (the last
    #: chain keys), not every intermediate anchor on its path
    _pdflip_handoff_keep = "anchor"

    def _stems(self, hashes, suffix: str = ""):
        from flliper.srt.mem_cache.hicache_storage import PoolName
        return [self._backend._get_suffixed_key(self._backend._log_key(PoolName.MAMBA, h)) for h in hashes]

    def alloc_write(self, hashes) -> Optional[torch.Tensor]:
        if self.arena is None or self._backend is None or not hashes:
            return None
        slots = self._claim(self._stems(hashes))
        if slots is None:
            return None
        return torch.tensor([self.staging_rows + s for s in slots], dtype=torch.int64)

    def anchor_held(self, last_hash) -> Optional[bool]:
        """y6b (review a54a22e54d F1): does the anchor written under
        ``last_hash`` still have its bytes somewhere -- a COMPLETE arena slot,
        or an L3 copy (the clock evict writes one before it frees an
        unreferenced slot (d); a copy it could not write is ``lost``)?
        A detached anchor-only write (KV only in the store) hands its reference
        back at the ack, so its slot is a clock candidate from then on; this is
        how the tree learns that a ``pdflip_anchor_secured`` mark no longer holds.
        One C lookup; the L3 index only when the arena misses -- S109d:
        the index alone, never a stat. None = cannot tell (unbound pool, no
        opened index)."""
        if self.arena is None or self._backend is None or last_hash is None:
            return None
        stem = self._stems([last_hash])[0]
        slot, state = self.arena.find_slots([stem])[0]
        if slot >= 0 and state == 2:
            return True
        # S109d (no synchronous I/O in the scheduler thread): the L3 side is the shared stem index
        # (the evictor's exact bookkeeping, a shm table) -- no stat. Without an opened index: cannot tell (None).
        listed = getattr(self._backend, "l3_listed", None)
        if not callable(listed) or getattr(self._backend, "_l3idx", None) is None:
            return None
        return bool(listed([stem])[0])

    # -- fnFL2 H19: anchor displacement -----------------------------------------------
    def settled_anchor_slots(self, host_value: Optional[torch.Tensor]) -> Optional[list]:
        """The arena slots of a node's mamba host value when this rank's write
        into them has landed (acked, no pending claim) -- the only anchors a
        displacement may release. None = no arena anchor, or still in flight."""
        if self.arena is None or host_value is None or host_value.numel() == 0:
            return None
        S, A = self.staging_rows, (getattr(self, "id_slots", 0) or self.arena_slots)
        rows = [int(i) - S for i in host_value.cpu().tolist()]
        if any(r < 0 or r >= A for r in rows):
            return None
        if any(r in self._pending for r in rows):
            return None
        return rows

    def write_pending(self, host_value: Optional[torch.Tensor]) -> bool:
        """(367) formhp-capwaitcomplete-1129: at least one ARENA slot of this host value is claimed and not completed yet
        (``_pending``) -- its bytes are written or on their way, the slot is not COMPLETE. ``free`` of such a row discards
        the slot (``free_named(..., "mamba_free_pending")``): no stem finds it, no write-behind copies it. False for a
        staging row, an unbound pool, an empty value. One dict test per row; never raises."""
        try:
            if self.arena is None or host_value is None or not self._pending or host_value.numel() == 0:
                return False
            S = self.staging_rows
            return any((int(i) - S) in self._pending for i in host_value.reshape(-1).cpu().tolist())
        except Exception:  # noqa: BLE001 -- cannot tell: as before
            return False

    def drop_unreferenced(self, slots: Sequence[int]) -> int:
        """Free the displaced anchors' slots once no rank references them.

        (ii): an inner chunk anchor displaced here was dropped with no
        disk copy (arena_drop_unreferenced) -- with NF's anchor interval 0 the
        inner anchors live only in this 32-slot arena, and every fork below
        one re-prefilled from the previous surviving anchor (27B 62e7b80aed:
        8 of 20 clamps). The rank whose release leaves a slot unreferenced now
        pins it, gives it an L3 copy through the claim's own disk half
        (HiCacheFile.arena_secure_to_disk: already on disk -> nothing written),
        unpins and drops. A slot another rank still references is left to
        that rank's drop -- the last releaser writes, once."""
        if self.arena is None or not slots:
            return 0
        slots = [int(s) for s in slots]
        # S109-A2 (review 20.10.): read and queue, never write -- an unreferenced anchor WITHOUT an L3 copy (record AND
        # index) is NOT dropped; it stays COMPLETE in its slot (the clock's keep list holds it) and is queued for the
        # write-behind. Only copied ones leave.
        keep = self._secure_before_drop(slots)
        drop = [s for s in slots if s not in keep]
        return self.arena.drop_unreferenced(drop) if drop else 0

    def _secure_before_drop_now(self, slots) -> dict:
        """S109-A2: the WRITER's form -- the pre-S109-A2 synchronous body (pin, ``arena_secure_to_disk``, unpin), never
        on the scheduler path; the unit tests of the H19 / (ii) LOGIC use it as "the write-behind has run"
        (conftest seam)."""
        arena = self.arena
        out = {"on_disk": 0, "written": 0, "lost": 0}
        try:
            idle = [s for s, r in zip(slots, arena.slot_refs(slots)) if r == 0]
        except Exception as exc:  # noqa: BLE001 - loud; the drop below still re-checks
            logger.warning("#257 ANCHOR-DROP refs unreadable (%r): %d slot(s) not secured", exc, len(slots))
            return out
        pinned = []
        for s in idle:
            # the pin holds the slot COMPLETE while it is written (a CLAIMED
            # slot is never dropped, so it needs no copy)
            if arena.ref_slots([s], +1) != 1:
                continue
            stem = arena.slot_stem(s)
            if stem and arena.find_slots([stem])[0] == (s, 2):
                pinned.append(s)
            else:
                arena.ref_slots([s], -1)
        if not pinned:
            return out
        try:
            secure = getattr(self._backend, "arena_secure_to_disk", None)
            if callable(secure):
                total = int(arena.slot_bytes)
                res = secure(arena, [(s, None, None, total) for s in pinned])
                for k in out:
                    out[k] += int(res.get(k, 0))
            else:
                out["lost"] += len(pinned)
        except Exception as exc:  # noqa: BLE001 - loud, counted as lost
            logger.warning("#257 ANCHOR-DROP disk copy failed (%r): %d anchor(s)", exc, len(pinned))
            out["lost"] += len(pinned) - out["on_disk"] - out["written"]
        finally:
            arena.ref_slots(pinned, -1)
        ArenaMHAHostPool._257_dropped_without_l3 = (
            getattr(ArenaMHAHostPool, "_257_dropped_without_l3", 0) + out["lost"])
        ArenaMHAHostPool._257_written_to_l3 = (
            getattr(ArenaMHAHostPool, "_257_written_to_l3", 0) + out["written"])
        n = getattr(ArenaMambaPoolHost, "_257_anchor_drop_n", 0) + 1
        ArenaMambaPoolHost._257_anchor_drop_n = n
        if n <= 16 or n % 64 == 0 or out["lost"]:
            logger.info("#257 ANCHOR-DROP n=%d anchors=%d l3=on_disk:%d,written:%d dropped_without_l3=%d "
                        "(total written=%d dropped_without_l3=%d)",
                        n, len(pinned), out["on_disk"], out["written"], out["lost"],
                        ArenaMHAHostPool._257_written_to_l3, ArenaMHAHostPool._257_dropped_without_l3)
        return out


    def _secure_before_drop(self, slots) -> set:
        """S109-A2: which of ``slots`` must NOT be dropped -- unreferenced, COMPLETE, and without an L3 copy by the
        write-behind's record AND the index (``l3_secured.check``: memory only; the missing ones are queued for
        the write-behind). A referenced or not-COMPLETE slot is ``drop_unreferenced``'s own business (it never drops
        those). No stat, no write: the pre-S109-A2 synchronous copy (``arena_secure_to_disk`` with fsync, 56 MiB per
        anchor) ran here in the scheduler thread (H19 displacement, park / flush spill room)."""
        arena = self.arena
        try:
            idle = [s for s, r in zip(slots, arena.slot_refs(slots)) if r == 0]
        except Exception as exc:  # noqa: BLE001 - unreadable: keep every slot (fail closed)
            logger.warning("#257 ANCHOR-DROP refs unreadable (%r): %d slot(s) kept", exc, len(slots))
            return set(int(s) for s in slots)
        if not idle:
            return set()
        try:
            states = arena.slot_states(idle)
        except Exception:  # noqa: BLE001
            return set(int(s) for s in idle)
        complete = [s for s, st in zip(idle, states) if int(st) == 2]
        if not complete:
            return set()
        from flliper.srt.mem_cache import l3_secured as _l3s

        ok = _l3s.check(arena, complete, self._backend, writer="anchor_drop")
        keep = {int(s) for s, k in zip(complete, ok.tolist()) if not k}
        n = getattr(ArenaMambaPoolHost, "_257_anchor_drop_n", 0) + 1
        ArenaMambaPoolHost._257_anchor_drop_n = n
        if keep and (n <= 16 or n % 64 == 0):
            logger.info("#257 ANCHOR-DROP S109-A2 n=%d kept=%d of %d unreferenced (no L3 copy yet: queued for the "
                        "write-behind, dropped at a later release once copied)", n, len(keep), len(complete))
        return keep
    def is_arena_id(self, i: int) -> bool:
        return self.staging_rows <= int(i) < self.staging_rows + (getattr(self, "id_slots", 0) or self.arena_slots)

    def is_placeholder(self, i: int) -> bool:
        return int(i) >= self.staging_rows + (getattr(self, "id_slots", 0) or self.arena_slots)

    def alloc_read(self, n: int) -> Optional[torch.Tensor]:
        # (xsn189, D): an UNBOUND pool must not hand out placeholders --
        # nothing could resolve them, the copy path wrote past the staging
        # buffer and the load_back crashed on the stale id. Unbound = the old
        # anchor-slot path.
        if self.arena is None:
            return None  # unbound = no read target, not an anchor slot
        base = self.staging_rows + (getattr(self, "id_slots", 0) or self.arena_slots)
        start = self._read_ph_next
        self._read_ph_next = (start + n) % PLACEHOLDERS
        return (torch.arange(start, start + n, dtype=torch.int64) % PLACEHOLDERS) + base

    def arena_resolve_reads(self, backend, host_indices: torch.Tensor, storage_keys: Sequence[str]):
        """Prefetch: COMPLETE blobs are addressed in place -- slot, reader
        reference, id written over the placeholder. Returns a flag per key:
        True resolved, None = not in the arena (the caller reads the disk)."""
        if not self.ensure_bound(backend):
            return [False] * len(storage_keys)  # Unbound = miss, never the copy path
        stems = [backend._get_suffixed_key(k) for k in storage_keys]
        found = self.arena.find_slots(stems)
        out = []
        for i, (slot, state) in enumerate(found):
            bypass_row = None
            _reffed = False
            if slot < 0 or state != 2:
                # the L3 return path -- a blob on disk is read straight
                # into a fresh slot and completed.
                fill = getattr(backend, "arena_fill_from_disk", None)
                if callable(fill):
                    # ANCHOR-BYPASS: with a staging row in hand the fill does
                    # not wait for arena room -- a FULL arena reads past it
                    bypass_row = self._bypass_row()
                    try:
                        # S24 REF-BEFORE-COMPLETE: take_ref -- the anchor blob is referenced from before its complete
                        _fl = fill(self.arena, [stems[i]], int(self._page_bytes),
                                   room_wait=bypass_row is None, take_ref=True)
                        _reffed = bool(getattr(_fl, "_arena", None) is not None)
                        f = _fl[0]
                    except TypeError:  # a backend without the switches
                        try:
                            f = fill(self.arena, [stems[i]], int(self._page_bytes),
                                     room_wait=bypass_row is None)[0]
                        except TypeError:
                            f = fill(self.arena, [stems[i]], int(self._page_bytes))[0]
                else:
                    f = None
                if f is not None:
                    slot, state = f, 2
            if slot >= 0 and state == 2 and (_reffed or self.arena.ref_slots([slot], +1) == 1):
                if bypass_row is not None:
                    super().free(bypass_row)
                host_indices[i] = self.staging_rows + slot
                out.append(True)
            elif bypass_row is not None:
                # ANCHOR-BYPASS (NF h13 84e787ec96, D TP0, pdflip-10-82):
                # the 32-slot mamba arena was full of the lane-held requests'
                # PARK anchors (PARK-DEMOTE pool=anchor, DISPLACE why=park_first);
                # every lane resume waited the 5 s ROOM-WAIT (rounds=196,
                # claimed=0), D's store vote was 0 (X-GATE store=0 W31) and the
                # request went to P for a full prefill although its 921 KV pages
                # AND its anchor were on disk. The blob is read from L3 straight
                # into a host STAGING row (the pre-arena row path: this rank's
                # extents via HiCacheFile.get -> _get_canonical_slice) -- None =
                # the per-key read of the caller fills it; a failed read releases
                # the row with the transfer's host indices like any miss.
                host_indices[i] = int(bypass_row[0])
                _BYPASS_N[0] += 1
                if _BYPASS_N[0] <= 16 or _BYPASS_N[0] % 256 == 0:
                    logger.info("PDFLIP ANCHOR-BYPASS n=%d stem=%s row=%d (the mamba arena had no slot: "
                                "the anchor blob is read from L3 into a host staging row)",
                                _BYPASS_N[0], stems[i][:24], int(bypass_row[0]))
                out.append(None)
            else:
                # (xsn190): NOT in the arena = an honest miss, exactly
                # as the KV pages (`_arena_page_get`): the arena is the
                # L2, the disk stays the cold tier, and a disk read would have
                # no row to land in (the placeholder is not a buffer). The
                # blob is usually just not COMPLETE yet (another layer shard
                # still writing) -- the prefix is recomputed, nothing crashes.
                out.append(False)
        return out

    def _bypass_row(self):
        """ANCHOR-BYPASS: one free host staging row (the pre-arena row path),
        or None (switch off, or every staging row in use)."""
        if not anchor_bypass_on():
            return None
        try:
            return self._stg_alloc(1, "bypass")  # MAMBA-STAGING-HWM: counted as the bypass path
        except Exception:  # noqa: BLE001 - no row, the old miss
            return None

    # -- transfers -------------------------------------------------------------------
    def state_of(self, part: str, row: int) -> torch.Tensor:
        """The recurrent state ("t") or the convolution's ("c") in this host row as [layer, byte], read where it lies: as direct_handover.Store.state_of has it of the card."""
        slot = int(row) - int(self.staging_rows)
        if self.arena is None or not 0 <= slot < int(self.arena_slots):
            raise RuntimeError(f"host row {int(row)} does not lie in the RAM's arena")
        layers = [v[slot] for v in self._t_views] if part == "t" else [torch.cat([v[slot] for _ch0, _n, v in parts]) for parts in self._c_views[0]]
        return torch.stack([x.reshape(-1).view(torch.uint8) for x in layers])

    def _split(self, host_indices: torch.Tensor):
        hi = host_indices.cpu()
        S, A = self.staging_rows, (getattr(self, "id_slots", 0) or self.arena_slots)
        is_arena = (hi >= S) & (hi < S + A)
        return hi, is_arena

    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend="direct", orders=None):
        if self.arena is None or host_indices.numel() == 0:
            return super().backup_from_device_all_layer(device_pool, host_indices, device_indices, io_backend)
        hi, is_arena = self._split(host_indices)
        if not bool(is_arena.any()):
            return super().backup_from_device_all_layer(device_pool, host_indices, device_indices, io_backend)
        sel = is_arena.nonzero(as_tuple=True)[0]
        # FORMHP-ACK-BY-WRITE: a row whose order no longer holds its slot is not written and is NAMED (it was left out without a word)
        pairs = self.order_rows([(int(r), i) for r, i in zip((hi[sel] - self.staging_rows).tolist(), sel.tolist())], orders)
        if pairs:
            slots = torch.tensor([s for s, _ in pairs], dtype=torch.int64)
            sel = torch.tensor([i for _, i in pairs], dtype=torch.int64)
            self.pin_slots(slots)
            dev = device_pool.mamba_cache.temporal.device
            if device_indices.device.type == "cuda":
                didx_d = device_indices.index_select(0, sel.pin_memory().to(dev, non_blocking=True))
            else:
                didx_d = device_indices[sel].to(dev)
            # K2B-1102: the device finite check of exactly the rows this D2H reads (the staged copy under N2), on the
            # same (write) stream before the copy; the slots carry the answer as a bit the L3 writers read (state_finite)
            from flliper.srt.mem_cache import state_finite as _sf

            _sf.check_before_d2h(self, device_pool.mamba_cache.temporal, device_pool.mamba_cache.conv[0], slots, didx_d)
            if ple_state.enabled():
                # H63c: the PLE side states beside the GDN blob, on the same
                # (write) stream, so the write's ack covers them too
                ple_state.side_write(self.arena, device_pool, slots.tolist(), didx_d)
            if self._mamba_write_kernel(device_pool, slots, didx_d, dev):
                self.order_copied(pairs, orders)
                return self._backup_rest(device_pool, host_indices, device_indices, io_backend, is_arena)
            didx = didx_d.cpu()
            for l in range(int(self.num_mamba_layers)):
                src = device_pool.mamba_cache.temporal[l].index_select(0, didx_d).to("cpu")
                self._t_views[l].index_copy_(0, slots, src)
                srcc = device_pool.mamba_cache.conv[0][l].index_select(0, didx_d).to("cpu")
                for ch0, n, view in self._c_views[0][l]:
                    view.index_copy_(0, slots, srcc[:, ch0:ch0 + n].contiguous())
            self.order_copied(pairs, orders)
        return self._backup_rest(device_pool, host_indices, device_indices, io_backend, is_arena)

    # -- MAMBA-SNAPSHOT-STAGE (N2, 01.10.): the fence without the wait --------------
    #: staging slots of the ring; a slot is reused only after the write op that
    #: read it has finished (its finish event), so two ops in a row never wait
    SNAPSHOT_RING = 2

    def snapshot_rows(self, device_pool, host_indices, device_indices):
        """D2D snapshot of the state rows a write op is about to copy to the
        arena, ON THE CURRENT (compute) STREAM, into a private staging buffer:
        ``(shim_pool, staging_indices, token)``, or None when this op cannot be
        staged (arena unbound, a staging/non-pending host row, PLE side states)
        -- the caller then keeps the MAMBA-SNAPSHOT-FENCE.

        Why: the fence made the compute stream wait for the whole async D2H of
        the state (P PP0, N2 boot 10011623: a 512-token chunk 190 ms instead of
        90, bubble up to 190 ms, P prefill -26 %). The snapshot is what the
        fence protected -- the state as of the issue point, before any later
        forward on the compute stream can change the rows -- taken by a device
        copy that is ordered on the compute stream like any kernel (~0.1 ms for
        a blob share), after which the D2H reads the staging buffer at leisure.
        The staging buffer has stable addresses per ring slot, so the write
        kernel's pointer plan is built once per slot."""
        if self.arena is None or device_indices is None or int(device_indices.numel()) == 0:
            return None
        if ple_state.enabled():
            return None
        try:
            hi, is_arena = self._split(host_indices)
            if not bool(is_arena.all()):
                return None
            if any(int(r) - self.staging_rows not in self._pending for r in hi.tolist()):
                return None
            mc = device_pool.mamba_cache
            temporal = mc.temporal
            conv = mc.conv[0]
        except Exception:  # noqa: BLE001 - an unstageable op keeps the fence
            return None
        dev = temporal.device
        didx = device_indices.to(device=dev, dtype=torch.int64, non_blocking=True)
        n = int(didx.numel())
        ring = self.__dict__.setdefault("_snap_ring", [dict(t=None, c=None, n=0, ev=None)
                                                       for _ in range(self.SNAPSHOT_RING)])
        k = self.__dict__.get("_snap_next", 0) % len(ring)
        self._snap_next = k + 1
        slot = ring[k]
        cur = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
        if slot["ev"] is not None and cur is not None:
            cur.wait_event(slot["ev"])     # only waits when this slot's D2H is still running
        if slot["n"] != n or slot["t"] is None:
            slot["t"] = torch.empty((temporal.shape[0], n) + tuple(temporal.shape[2:]),
                                    dtype=temporal.dtype, device=dev)
            slot["c"] = torch.empty((conv.shape[0], n) + tuple(conv.shape[2:]),
                                    dtype=conv.dtype, device=dev)
            slot["n"] = n
        torch.index_select(temporal, 1, didx, out=slot["t"])
        torch.index_select(conv, 1, didx, out=slot["c"])
        slot["ev"] = None
        from types import SimpleNamespace

        shim = SimpleNamespace(mamba_cache=SimpleNamespace(temporal=slot["t"], conv=[slot["c"]]))
        n_s = self.__dict__.get("_snap_n", 0) + 1
        self._snap_n = n_s
        if n_s <= 8 or (n_s & (n_s - 1)) == 0:
            logger.info("PDFLIP-MAMBA-SNAPSHOT n=%d states=%d slot=%d (D2D snapshot on the compute "
                        "stream; the arena D2H reads the staging copy, the compute stream does not "
                        "wait for it)", n_s, n, k)
        return shim, torch.arange(n, device=dev, dtype=torch.int64), k

    def snapshot_release(self, token, finish_event) -> None:
        """The write op that read staging slot ``token`` finishes at ``finish_event``."""
        ring = self.__dict__.get("_snap_ring")
        if ring is not None and token is not None:
            ring[int(token) % len(ring)]["ev"] = finish_event

    def _mamba_write_kernel(self, device_pool, slots, didx_d, dev) -> bool:
        """xsn351 (py-spy PP0): the per-layer `.to("cpu")` + index_copy_ of the
        node's mamba state ran SYNCHRONOUSLY in the scheduler thread (~30 ms
        per chunk). The pointer/stride kernel writes every piece (temporal row,
        conv channel segments) straight from the card into the pinned slot on
        the write stream; the write op's finish event covers it and the
        complete happens at the ack, as for the KV pages. True = done here.
        qwen-1224 (FORMHP-STATE-SPREAD): the pieces are the kernel's items now, see
        ``arena_write.state_items``; the first write of a boot is read back and compared."""
        from flliper.srt.pdflip import arena_write as _aw
        if not _kernel_on(dev) or getattr(self, "_mamba_kernel_off", False) or _aw.mamba_write_mode() != "kernel":
            return False
        try:
            from flliper.jit_kernel.hicache import transfer_hicache_all_layer_mla
            temporal = device_pool.mamba_cache.temporal
            conv = device_pool.mamba_cache.conv[0]
            # xsn354: the pseudo-layer pointer arrays (52k entries on PP0) do not
            # depend on the slot or the device row -- the kernel adds
            # indices * stride -- so they are built ONCE per pool/device layout
            # and kept on the card; per node only slots and didx cross.
            key = (int(temporal.data_ptr()), int(conv.data_ptr()), str(dev))
            # MAMBA-SNAPSHOT-STAGE: one plan per source (the live pool and each
            # staging slot), so alternating sources never rebuild (and sync)
            plans = self.__dict__.setdefault("_mamba_kern_plans", {})
            plan = plans.get(key)
            if plan is None:
                L = int(self.num_mamba_layers)
                e_t = int(self.temporal_dtype.itemsize)
                e_c = int(self.conv_dtype.itemsize)
                pieces = []
                for l in range(L):
                    t_src = temporal[l]
                    pieces.append((self._t_views[l][0].numel() * e_t, self._t_views[l].data_ptr(),
                                   t_src.data_ptr(), t_src.stride(0) * e_t))
                    c_src = conv[l]
                    per_ch = int(c_src.shape[-1]) * e_c
                    for ch0, n, view in self._c_views[0][l]:
                        pieces.append((n * per_ch, view.data_ptr(),
                                       c_src.data_ptr() + ch0 * per_ch, c_src.stride(0) * e_c))
                # xsn353: fixed element size (1024 B, the KV cell -- its JIT module
                # is cached); pieces that are not whole elements take the copy path.
                kern, rest = _aw.split_pieces(pieces, _aw.mamba_element_bytes())
                if rest:
                    if not getattr(self, "_mamba_rest_said", False):
                        self._mamba_rest_said = True
                        logger.info("PDFLIP-MAMBA-WRITE %d piece(s) are not whole %d-B elements (e.g. %d B): copy mode",
                                    len(rest), _aw.mamba_element_bytes(), int(rest[0][0]))
                    return False
                plan = (key, pieces, len(kern), {})     # {}: what each of the two ways keeps on the card, made at its first write
                if len(plans) >= 8:
                    plans.clear()
                plans[key] = plan
                self._mamba_kern_plan = plan
            _, pieces, n_kern, made = plan
            slots_d = _pinned_to(slots.to(dtype=torch.int64), dev)
            didx_d = didx_d.to(dtype=torch.int64)
            way = "items" if _aw.state_write_spread() and not getattr(self, "_state_items_off", False) else "layers"
            clock = _state_clock()
            t0 = clock.mark()
            if way == "items":
                try:
                    launches = self._state_write_items(transfer_hicache_all_layer_mla, pieces, made, slots_d, didx_d, dev)
                except Exception as exc:  # noqa: BLE001 -- the way of before writes this state, and every later one
                    logger.warning("FORMHP-STATE-SPREAD failed (%s: %s): one worker a state from now on", type(exc).__name__, exc)
                    self._state_items_off, way = True, "layers"
            if way == "layers":
                launches = self._state_write_layers(transfer_hicache_all_layer_mla, pieces, made, slots_d, didx_d, dev)
            clock.stop(t0, way, int(slots.numel()) * n_kern * _aw.mamba_element_bytes())
            if way == "items" and not getattr(self, "_state_items_ok", False):
                if not self._state_write_proof(temporal, conv, slots, didx_d, dev):
                    self._state_items_off = True     # this slot anew, and every later one, the way of before
                    launches, way = self._state_write_layers(transfer_hicache_all_layer_mla, pieces, made, slots_d, didx_d, dev), "layers"
                self._state_items_ok = True
            n = getattr(type(self), "_mamba_kernel_n", 0) + 1
            type(self)._mamba_kernel_n = n
            turned, self._state_way = getattr(self, "_state_way", way) != way, way      # the switch file turned it: the figures of both ways so far
            if n <= 8 or n % 64 == 0 or turned:
                logger.info("PDFLIP-MAMBA-WRITE n=%d states=%d pieces=%d launches=%d mode=kernel way=%s (items = a state's pieces are shared out among all workers of the kernel, "
                            "layers = one worker a state; FLLIPER_FORMHP_STATE_WRITE_SPREAD) card[%s]", n, int(slots.numel()), len(pieces), launches, way, clock.summary())
            return True
        except Exception as exc:  # noqa: BLE001 -- one named fallback, then the copy path
            logger.warning("PDFLIP-MAMBA-WRITE kernel mode failed (%s: %s); copy mode from now on",
                           type(exc).__name__, exc)
            self._mamba_kernel_off = True
            return False

    # -- FORMHP-STATE-SPREAD (qwen-1224): the two ways a state's pieces go through the pointer/stride kernel (arena_write.state_items says why there are two)
    def _state_write_layers(self, transfer, pieces, made, slots_d, didx_d, dev) -> int:
        """The way of xsn351: the pieces are the kernel's pseudo-layers, one worker a state carries them all."""
        from flliper.srt.pdflip import arena_write as _aw

        groups = made.get("layers")
        if groups is None:
            groups = made["layers"] = [(int(es), int(ss), torch.tensor(dps, dtype=torch.uint64).to(dev), torch.tensor(sps, dtype=torch.uint64).to(dev))
                                       for (es, ss), (dps, sps) in _aw.group_pieces(_aw.split_pieces(pieces, _aw.mamba_element_bytes())[0]).items()]
            _arrived(dev)
        for es, ss, ptr_dst, ptr_src in groups:
            transfer(ptr_dst=ptr_dst, indices_dst=slots_d, ptr_src=ptr_src, indices_src=didx_d, cache_src_stride_bytes=ss,
                     cache_dst_stride_bytes=int(self.arena.slot_bytes), element_size=es, block_quota=_aw.write_block_quota())
        return len(groups)

    def _state_write_items(self, transfer, pieces, made, slots_d, didx_d, dev) -> int:
        """The pieces are the kernel's items: every worker of its blocks carries some. One launch a state, so that the indices (two times 0.9 MB on the Qwen) stay small blocks;
        they are made on the card, on the write's own stream, which alone is given them again. 64 bits: the arena may grow while the server runs."""
        from flliper.srt.pdflip import arena_write as _aw

        it = made.get("items")
        if it is None:
            p = _aw.state_items(_aw.split_pieces(pieces, _aw.mamba_element_bytes())[0], int(self.arena.slot_bytes))
            it = made["items"] = (p._replace(dst_off=None, src_off=None), *(torch.from_numpy(a).to(dev) for a in (p.dst_off, p.src_off)),
                                  *(torch.tensor([a], dtype=torch.uint64).to(dev) for a in (p.dst_base, p.src_base)))
            _arrived(dev)
        p, dst_off, src_off, ptr_dst, ptr_src = it
        n = int(slots_d.numel())
        for i in range(n):
            src = src_off.clone()
            for a, b, units in p.src_runs:
                src[a:b] += didx_d[i] * units
            transfer(ptr_dst=ptr_dst, indices_dst=dst_off + slots_d[i] * p.dst_slot, ptr_src=ptr_src, indices_src=src, cache_src_stride_bytes=p.src_unit,
                     cache_dst_stride_bytes=p.dst_unit, element_size=_aw.mamba_element_bytes(), block_quota=_aw.write_block_quota())
        return n

    def _state_write_proof(self, temporal, conv, slots, didx_d, dev) -> bool:
        """The first write by items of a boot (the warm-up's), read back: every byte of every slot against the state row it came from, by the copy path's own views. Waits for
        the write; the rows are a tree's or stand still, the scheduler has started nothing behind them."""
        _arrived(dev)
        bad = []
        for slot, row in zip(slots.tolist(), didx_d.tolist()):
            for l in range(int(self.num_mamba_layers)):
                src = conv[l][row].cpu()
                same = torch.equal(self._t_views[l][slot].contiguous().view(torch.uint8), temporal[l][row].cpu().contiguous().view(torch.uint8)) and all(
                    torch.equal(view[slot].contiguous().view(torch.uint8), src[ch0:ch0 + n].contiguous().view(torch.uint8)) for ch0, n, view in self._c_views[0][l])
                if not same:
                    bad.append((slot, l))
        if bad:
            logger.warning("FORMHP-STATE-SPREAD PROOF FAILED: %d of %d layers of the slot(s) %s differ from their state row (first: slot %d layer %d) -- written again one worker a state, "
                           "and so from now on", len(bad), int(slots.numel()) * int(self.num_mamba_layers), slots.tolist(), *bad[0])
            return False
        logger.info("FORMHP-STATE-SPREAD PROOF PASSED: %d state(s), %d layers each, every byte in the slot as on the card", int(slots.numel()), int(self.num_mamba_layers))
        return True

    def _backup_rest(self, device_pool, host_indices, device_indices, io_backend, is_arena):
        rest = (~is_arena).nonzero(as_tuple=True)[0]
        if rest.numel():
            super().backup_from_device_all_layer(
                device_pool, host_indices[rest.to(host_indices.device)],
                device_indices[rest.to(device_indices.device)], io_backend)

    def backup_accepts_device_indices(self, host_indices, device_indices) -> str:
        """H2: all-arena host ids are written by the kernel (xsn351) or copy
        path above, both of which select the device rows on the card; the
        staging rows' base branch wants host indices."""
        if self.arena is None:
            return "mamba:arena_unbound"
        if host_indices.is_cuda:
            return "mamba:host_ids_on_card"
        _, is_arena = self._split(host_indices)
        if not bool(is_arena.all()):
            return "mamba:staging_rows"
        return ""

    def backup_from_device_indices(self, device_pool, host_indices, device_indices, orders=None):
        # all arena rows (accepted above): _backup_rest is empty, the backend
        # argument is never read
        self.backup_from_device_all_layer(device_pool, host_indices, device_indices, "direct", orders=orders)

    def _load_states_all_layers(self, device_pool, slots, didx) -> None:
        """xsn332/337: this rank's extents of the requested slots (temporal +
        conv, all layers) gathered COMPACTLY into a pinned stage, one H2D per
        block, split on the device. xsn337: copying the whole 78-MiB canonical
        blob per state (every rank's extents) made the pass slower (706 ms);
        the compact stage carries only this rank's bytes.

        H12: in "dma" mode (``_arena_page_load_mode`` of the slot size, the
        default for the 78-MiB blob) the extents go straight from the
        registered arena into the device stage -- fnFL2x104 TP0 spent
        components_ms mamba=91 on two pinned CPU gathers of 58.8 MB."""
        n = int(slots.numel())
        if n == 0:
            return
        lay = self._layout
        dev = device_pool.mamba_cache.temporal[0].device
        _pin = bool(dev.type == "cuda")
        # compact layout: (cursor, off, ln) per extent in layer order: t, c0, c1, c2
        if getattr(self, "_compact", None) is None:
            cur, comp = 0, []
            for l in range(int(lay["L"])):
                off, ln = lay["t_ext"][l]
                comp.append((cur, off, ln)); cur += ln
                for (off_j, ln_j) in lay["c_ext"][l]:
                    comp.append((cur, off_j, ln_j)); cur += ln_j
            self._compact = (comp, cur)
        comp, row_bytes = self._compact
        B = max(1, _arena_state_load_block_bytes() // max(1, row_bytes))
        bb = min(B, n)
        dma = _arena_page_load_mode(self._page_bytes) == "dma"
        if dma:
            runs = merge_state_extents(comp)
        elif self._state_stage is None or self._state_stage.shape[0] < bb or self._state_stage.shape[1] != row_bytes:
            self._state_stage = _gated_pin_if(_pin, torch.empty, (bb, row_bytes), dtype=torch.uint8, what="arena_mamba_pool._load_states_all_layers")
        if getattr(self, "_state_dev_stage", None) is None or self._state_dev_stage.shape[0] < bb \
                or self._state_dev_stage.shape[1] != row_bytes or self._state_dev_stage.device != dev:
            self._state_dev_stage = torch.empty((bb, row_bytes), dtype=torch.uint8, device=dev)
        _sub = _load_sub(self)
        _ta = time.perf_counter()
        slots_cpu = slots.to("cpu", dtype=torch.int64)
        # FLLIPER_HICACHE_LOAD_ASYNC_INDEX: pinned + non_blocking instead of a
        # pageable `.to(dev)` (a host wait on the forward-fenced load stream).
        didx = index_to_device_async(didx, dev) if load_index_async() else didx.to(dev)
        _sub["idx"] = _sub.get("idx", 0.0) + (time.perf_counter() - _ta) * 1000.0
        e_c = int(self.conv_dtype.itemsize)
        t_shape = tuple(lay["t_shape"]); conv_shape = tuple(lay["conv_shape"]); width = int(lay["width"])
        L = int(lay["L"])
        for start in range(0, n, B):
            b = min(B, n - start)
            sl = slots_cpu[start:start + b]
            dev_stage = self._state_dev_stage[:b]
            _tb = time.perf_counter()
            if dma:
                _state_block_dma(self._slot_view, dev_stage, sl.tolist(), runs)
            else:
                stage = self._state_stage[:b]
                for (cur, off, ln) in comp:
                    torch.index_select(self._slot_view[:, off:off + ln], 0, sl, out=stage[:, cur:cur + ln])
                dev_stage.copy_(stage, non_blocking=_pin)
            _tc = time.perf_counter()
            _sub["issue"] = _sub.get("issue", 0.0) + (_tc - _tb) * 1000.0
            d_b = didx[start:start + b]
            k = 0
            for l in range(L):
                cur, _off, ln = comp[k]; k += 1
                src = dev_stage[:, cur:cur + ln].contiguous().view(self.temporal_dtype).view((b,) + t_shape)
                device_pool.mamba_cache.temporal[l].index_copy_(0, d_b, src)
                dst_c = device_pool.mamba_cache.conv[0][l]
                row = torch.empty((b,) + conv_shape, dtype=dst_c.dtype, device=dev)
                ch0 = 0
                for _j in range(3):
                    cur_j, _off_j, ln_j = comp[k]; k += 1
                    n_j = ln_j // (width * e_c)
                    row[:, ch0:ch0 + n_j] = dev_stage[:, cur_j:cur_j + ln_j].contiguous().view(self.conv_dtype).view(b, n_j, width)
                    ch0 += n_j
                dst_c.index_copy_(0, d_b, row)
            _sub["split"] = _sub.get("split", 0.0) + (time.perf_counter() - _tc) * 1000.0
            if _pin and not dma and start + b < n:
                _td = time.perf_counter()
                torch.cuda.current_stream(dev).synchronize()  # the stage is reused by the next block
                _sub["sync"] = _sub.get("sync", 0.0) + (time.perf_counter() - _td) * 1000.0
        # K2B-1102: the same device reduction on the load stream after the H2D (a non-finite load is named and struck)
        from flliper.srt.mem_cache import state_finite as _sf

        _sf.check_after_h2d(self, device_pool.mamba_cache.temporal, device_pool.mamba_cache.conv[0], didx, slots_cpu)
        global _STATE_LOAD_N
        _STATE_LOAD_N += 1
        if _STATE_LOAD_N <= 8 or _STATE_LOAD_N % 64 == 0:
            logger.info("PDFLIP-ARENA-STATE-LOAD n=%d slots=%d own_bytes=%d block=%d mode=%s (this rank's extents, %s, split on device)",
                        _STATE_LOAD_N, n, n * row_bytes, B, "dma" if dma else "cpu",
                        f"{len(runs)} copies per slot from the arena" if dma else "pinned gather + one H2D per block")

    def _load_rest_rows(self, device_pool, host_rows, dev_rows, layer_id, io_backend) -> str:
        """The staging (non-arena) rows of one layer. DP-NACHLAUF 02.10.: with
        the device rows ON THE CARD (P-NOSYNC keeps them there) the base
        path's ``transfer_kv_direct`` calls ``dst_indices.cpu()`` -- a host
        wait on the load stream, which is fenced behind the forward in flight
        (N5d PDFLIP-START-LOADING mamba=345 ms against 9 ms of timed
        sub-stages, right before P's first prefill forward). Here the rows go
        host gather -> pinned -> non-blocking H2D -> ``index_copy_`` with the
        device rows as they are: no host wait. Host rows on the host, device
        rows on the host, a page-first layout or the switch off -> the base
        path. Returns ``"device"`` or ``"base"`` (counted on the line)."""
        dst_t = device_pool.mamba_cache.temporal[layer_id]
        if (not mamba_rest_device_rows_on() or not getattr(dev_rows, "is_cuda", False)
                or getattr(host_rows, "is_cuda", False)
                or getattr(self, "layout", "layer_first") in ("page_first", "page_first_direct")):
            MambaPoolHost.load_to_device_per_layer(self, device_pool, host_rows, dev_rows, layer_id, io_backend)
            return "base"
        hr = host_rows.to(torch.int64)
        dev = dst_t.device
        rows = self.temporal_buffer[layer_id].index_select(0, hr)
        dst_t.index_copy_(0, dev_rows, rows.pin_memory().to(dev, non_blocking=True))
        for conv_idx in range(len(self.conv_state_shapes)):
            dst_c = device_pool.mamba_cache.conv[conv_idx][layer_id]
            rows_c = self.conv_buffer[conv_idx][layer_id].index_select(0, hr)
            dst_c.index_copy_(0, dev_rows, rows_c.pin_memory().to(dev, non_blocking=True))
        return "device"

    def load_to_device_per_layer(self, device_pool, host_indices, device_indices, layer_id, io_backend="direct"):
        if self.arena is None or host_indices.numel() == 0:
            return super().load_to_device_per_layer(device_pool, host_indices, device_indices, layer_id, io_backend)
        # DP-NACHLAUF 02.10. (N5d PDFLIP-START-LOADING mamba=345 ms against
        # timed sub-stages idx 0 + issue 2 + select 0 + split 7): the split of
        # the host rows into arena / staging, run on EVERY layer call before
        # the layer>0 early return -- `pre` (summed), `pre_n` calls. Instrument.
        _tpre = time.perf_counter()
        hi, is_arena = self._split(host_indices)
        if not bool(is_arena.any()):
            return super().load_to_device_per_layer(device_pool, host_indices, device_indices, layer_id, io_backend)
        sel = is_arena.nonzero(as_tuple=True)[0]
        slots = hi[sel] - self.staging_rows
        _subp = _load_sub(self)
        _subp["pre"] = _subp.get("pre", 0.0) + (time.perf_counter() - _tpre) * 1000.0
        _subp["pre_n"] = _subp.get("pre_n", 0.0) + 1.0
        if _arena_state_load_on() and getattr(self, "_slot_view", None) is not None:
            key = (id(host_indices), id(device_indices), int(host_indices.numel()), int(device_indices.numel()))
            if layer_id != 0 and _state_key_loaded(self, key):
                rest = (~is_arena).nonzero(as_tuple=True)[0]
                if rest.numel():
                    _trest = time.perf_counter()
                    _how = self._load_rest_rows(
                        device_pool, host_indices[rest.to(host_indices.device)],
                        device_indices[rest.to(device_indices.device)], layer_id, io_backend)
                    # DP-NACHLAUF: the staging (non-arena) rows' per-layer copies
                    _subp["rest"] = _subp.get("rest", 0.0) + (time.perf_counter() - _trest) * 1000.0
                    _subp["rest_rows"] = float(rest.numel())
                    _subp["rest_" + _how] = _subp.get("rest_" + _how, 0.0) + 1.0
                return  # every layer came with the state load at layer 0
            if layer_id == 0:
                try:
                    _sub = _load_sub(self)
                    _ts = time.perf_counter()
                    if load_index_async():
                        # FLLIPER_HICACHE_LOAD_ASYNC_INDEX: the device rows stay on
                        # the card (selected there when not every row is an arena
                        # row) -- `.cpu()` of the mamba slot tensor is a host wait
                        # on the forward-fenced load stream. Same rows, same order.
                        _didx = (device_indices if bool(is_arena.all())
                                 else _select_rows_async(device_indices, is_arena))
                    else:
                        _didx = device_indices.cpu()[sel]
                    _sub["select"] = _sub.get("select", 0.0) + (time.perf_counter() - _ts) * 1000.0
                    self._load_states_all_layers(device_pool, slots, _didx)
                    _state_key_note(self, key)
                    if ple_state.enabled():
                        # H63c: the anchors' PLE side states into the same
                        # targets, on the load stream (before the PLE read's join);
                        # the rows are selected on the card, never `.cpu()`
                        _tp = time.perf_counter()
                        ple_state.side_read(self.arena, device_pool, slots.tolist(), device_indices, sel)
                        _sub["ple"] = _sub.get("ple", 0.0) + (time.perf_counter() - _tp) * 1000.0
                    rest = (~is_arena).nonzero(as_tuple=True)[0]
                    if rest.numel():
                        _trest = time.perf_counter()
                        _how = self._load_rest_rows(
                            device_pool, host_indices[rest.to(host_indices.device)],
                            device_indices[rest.to(device_indices.device)], layer_id, io_backend)
                        _subp["rest"] = _subp.get("rest", 0.0) + (time.perf_counter() - _trest) * 1000.0
                        _subp["rest_rows"] = float(rest.numel())
                        _subp["rest_" + _how] = _subp.get("rest_" + _how, 0.0) + 1.0
                    return
                except Exception as exc:  # noqa: BLE001 -- one named fallback to the per-layer path
                    logger.warning("PDFLIP-ARENA-STATE-LOAD failed (%s: %s); per-layer path", type(exc).__name__, exc)
                    _state_key_drop(self, key)
        # DP-NACHLAUF: the per-layer path (host waits) -- on the line as
        # mamba.perlayer / perlayer_n, so a key miss can never hide again
        _tpl = time.perf_counter()
        try:
            self._load_layer_per_layer(device_pool, host_indices, device_indices, layer_id, io_backend, sel, slots, is_arena)
        finally:
            _subp = _load_sub(self)
            _subp["perlayer"] = _subp.get("perlayer", 0.0) + (time.perf_counter() - _tpl) * 1000.0
            _subp["perlayer_n"] = _subp.get("perlayer_n", 0.0) + 1.0

    def _load_layer_per_layer(self, device_pool, host_indices, device_indices, layer_id, io_backend, sel, slots, is_arena):
        dst_t = device_pool.mamba_cache.temporal[layer_id]
        dev = dst_t.device
        didx = device_indices.cpu()[sel].to(dev)
        dst_t.index_copy_(0, didx, self._t_views[layer_id].index_select(0, slots).to(dev))
        dst_c = device_pool.mamba_cache.conv[0][layer_id]
        row = torch.empty((int(slots.numel()),) + tuple(dst_c.shape[1:]), dtype=dst_c.dtype)
        for ch0, n, view in self._c_views[0][layer_id]:
            row[:, ch0:ch0 + n] = view.index_select(0, slots)
        dst_c.index_copy_(0, didx, row.to(dev))
        if layer_id == 0 and ple_state.enabled():
            # H63c: the per-layer path's layer 0 carries the PLE side states
            ple_state.side_read(self.arena, device_pool, slots.tolist(), didx)
        rest = (~is_arena).nonzero(as_tuple=True)[0]
        if rest.numel():
            super().load_to_device_per_layer(
                device_pool, host_indices[rest.to(host_indices.device)],
                device_indices[rest.to(device_indices.device)], layer_id, io_backend)

    # -- page accessors: an arena blob is never serialised through this pool ------
    def _iter_page_tensors(self, index: int):
        if self.arena is not None and int(index) >= self.staging_rows:
            raise RuntimeError(f"#1427 mamba host row {int(index)} is an arena slot; it is already in the store")
        return super()._iter_page_tensors(index)

    def set_from_flat_data_page(self, index: int, data_page) -> None:
        if self.arena is not None and int(index) >= self.staging_rows:
            raise RuntimeError(f"#1427 mamba host row {int(index)} is an arena slot; reads resolve in place")
        return super().set_from_flat_data_page(index, data_page)

    # -- allocator -------------------------------------------------------------------
    def free(self, indices: torch.Tensor) -> int:
        if self.arena is None:
            return self._stg_note_free(indices) or super().free(indices)
        idx = indices.cpu() if torch.is_tensor(indices) else torch.as_tensor(indices)
        S, A = self.staging_rows, (getattr(self, "id_slots", 0) or self.arena_slots)
        staging = idx[idx < S]; self._stg_note_free(staging)
        rows = (idx[(idx >= S) & (idx < S + A)] - S).tolist()
        freed = 0
        if staging.numel():
            freed += int(super().free(staging))
        if rows:
            pend = [s for s in rows if s in self._pending]
            fresh, joined, jgens = [], [], []
            begun = self.orders_begun(pend)      # FORMHP-ACK-BY-WRITE: the card may still write into these; they go back with the acknowledgement
            for s in pend:
                if s in begun:
                    continue
                g, is_fresh = self._pending.pop(s)[:2]
                if is_fresh:
                    fresh.append(s)
                else:
                    joined.append(s)
                    jgens.append(g)
            if joined:
                self.arena.unclaim(joined, jgens)   # a join freed unwritten is no longer open
            if fresh:
                free_named(self.arena, fresh, "mamba_free_pending")
            keep = [s for s in rows if s not in pend]
            if keep:
                self.arena.ref_slots(keep, -1)
            freed += len(rows)
        return freed

    # -- MAMBA-STAGING-HWM (16.10.): how many staging rows [0, S) are really used ------
    # The staging rows carry ANCHOR-BYPASS reads (a full arena), transfers without a
    # pre-claimed arena id and whatever the flush takes that way; the arena carries
    # the backups. This instrument names the real need (planner 16.10.: the staging is
    # sized from it): the highest number of rows in use at once, the highest row id,
    # allocations per path (bypass / transfer / flush) and refusals per path. Logged
    # when the high-water mark rises, every MAMBA_STAGING_HWM_LOG_S (60 s) on use,
    # and at every reset (clear). Reads nothing a rank decides on.
    def _stg_state(self) -> dict:
        st = getattr(self, "_stg", None)
        if st is None:
            st = self._stg = {"in_use": set(), "hwm": 0, "max_row": -1, "t": time.monotonic(),
                              "alloc": {"bypass": 0, "transfer": 0, "flush": 0},
                              "refused": {"bypass": 0, "transfer": 0, "flush": 0}}
        return st

    def _stg_line(self, why: str) -> None:
        st = self._stg_state()
        st["t"] = time.monotonic()
        logger.info(
            "MAMBA-STAGING-HWM %s staging=%d in_use=%d hwm=%d max_row=%d alloc bypass=%d transfer=%d flush=%d "
            "refused bypass=%d transfer=%d flush=%d (staging rows [0,S) of the mamba anchor host pool; the arena "
            "carries the backups)",
            why, int(getattr(self, "staging_rows", self.size)), len(st["in_use"]), st["hwm"], st["max_row"],
            st["alloc"]["bypass"], st["alloc"]["transfer"], st["alloc"]["flush"],
            st["refused"]["bypass"], st["refused"]["transfer"], st["refused"]["flush"],
        )

    def _stg_alloc(self, need_size: int, path: str):
        rows = MambaPoolHost.alloc(self, need_size)
        try:
            st = self._stg_state()
            if rows is None:
                st["refused"][path] += 1
            else:
                ids = [int(x) for x in rows.tolist()]
                st["alloc"][path] += len(ids)
                st["in_use"].update(ids)
                st["max_row"] = max([st["max_row"]] + ids)
                if len(st["in_use"]) > st["hwm"]:
                    st["hwm"] = len(st["in_use"])
                    self._stg_line("new-hwm path=%s" % path)
                    return rows
            if time.monotonic() - st["t"] >= MAMBA_STAGING_HWM_LOG_S:
                self._stg_line("periodic")
        except Exception:  # noqa: BLE001 - an instrument never breaks an allocation
            pass
        return rows

    def alloc(self, need_size: int):
        """MAMBA-STAGING-HWM: every staging allocation that is not a bypass read is
        a transfer without a pre-claimed arena id -- 'flush' while the tree's flush
        spill mark is on (set on this pool by the radix cache when it hands it out)."""
        return self._stg_alloc(need_size, "flush" if getattr(self, "_pdflip_flush_tag", False) else "transfer")

    def _stg_note_free(self, indices) -> None:
        try:
            st = self._stg_state()
            ids = indices.tolist() if torch.is_tensor(indices) else list(indices)
            st["in_use"].difference_update(int(x) for x in ids)
        except Exception:  # noqa: BLE001 - an instrument never breaks a free
            pass
        return None

    def clear(self):
        super().clear()
        st = getattr(self, "_stg", None)
        if st is not None:
            self._stg_line("reset")
            st["in_use"].clear()
