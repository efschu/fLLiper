# SPDX-License-Identifier: Apache-2.0
"""Form B CPU tier at boot: a persistent PACKED store of the ggml experts + parallel direct reads into the arenas
(formhp-swapbw-1026, ``FORMHP-CPU-PLACE``).

WHY THIS EXISTS
---------------
Boot formb22 (26.10., int-HEAD 85223e0a2) spent 252 s between ``FORMHP-SWAP mailbox`` and the door
registering 10944 CPU experts: 4656 cold experts + 6288 standby rows (FORMHP-KVELASTIC: every host expert also
gets a CPU row), 10944 x 2.637 MiB = 28.2 GiB.

* ~160 s building the lists (``build_cpu_arenas`` + ``append_standby_rows``): per expert three ``safe_open`` (open the
  shard, parse its header JSON) + ``get_tensor`` out of the mmapped checkpoint (54k major faults) + the native -> ggml
  repack in torch, serially -- 0.18 GB/s (``malloc_use`` 0.8 -> 30.2 GB). The standby rows read the host experts from the
  disk a SECOND time (the loader had just read them for the 5090).
* ~90 s in ``CpuTier.place``: a memcpy of the same 28 GiB into 48 fresh ``MADV_HUGEPAGE`` mappings, first-touch THP
  faults with direct compaction (vmstat compact_stall 224692, compact_fail 134419) -- 1155 % CPU at ~0.3 GB/s. Every
  byte was written twice (the repacked list, then the placed copy): 2 x 28 GB anon at the peak.

WHAT THIS DOES (pattern taken from Basalt, jesdga95/basalt, MIT: ``FileExpertSource`` reads a pre-converted per-layer
expert file with unbuffered ``pread`` straight into the RAM arena, layer by layer on a few threads, adjacent experts as
one range -- no code ported, the layout and the read discipline are):

* the store: one sparse file per layer under ``FLLIPER_FORMHP_CPU_STORE_DIR/<key>/``, expert ``e`` at offset
  ``e x rec`` in the CPU tier's own resident form (ggml NVFP4 blocks: ``gu`` then ``down``, each 4 KiB aligned), plus an
  index ``[E, 5]`` (present, sg, su, sd, crc32). The key hashes the layout version and the checkpoint identity (index
  JSON bytes + every shard's name, size and mtime), so a changed model never reads stale bytes;
* boot: ONE anonymous mapping per layer (hugepage advice as ``CpuTier.place``), rows at ``row x rec``; every needed
  expert the store holds is read by ``pread`` (``O_DIRECT`` when aligned) straight into its row on a pool of threads
  (adjacent rows of adjacent experts as one range), checked against its crc32; every expert it does not hold (first boot,
  changed placement: only the DIFFERENCE) is packed from the checkpoint as before -- on the same threads, each thread
  keeping its shard handles open (no per-projection ``safe_open``) -- written into its row AND into the store;
* the placed experts carry ``_placed`` (+ ``_arena`` for ``pin_cold_arenas``): ``CpuTier.place`` hands them back as they
  are -- no second copy, and the standby rows are filled once;
* the build starts in the BACKGROUND right after the boot plan (``formhp_prepare_process``), overlapping the GPU weight
  load (~68 s on formb22); the construction joins it (``take``);
* ``FORMHP-CPU-PLACE``: experts, GiB, seconds, GB/s, hits / misses / crc misses, read / repack / write seconds (thread
  sums), alloc seconds, the process's major faults over the build, the join wait, the store state (written GiB or the
  named reason it was not written).

The store never refuses a boot: unreadable / full / disabled -> the experts are packed from the checkpoint (named).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import mmap
import os
import resource
import shutil
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-CPU-PLACE"
#: the line format's (NVFP4) layout key; a store of THIS boot is keyed by :func:`layout` (formhp-expfmt-1030: the expert format's
#: ``store_layout`` -- an INT4 g128 boot never reads an NVFP4 store and vice versa, the key and the meta check both differ)
LAYOUT = "formhp-cpu-ggml-nvfp4/1"


def layout() -> str:
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current().store_layout
ALIGN = 4096
IDX_COLS = 5  # present, sg, su, sd, crc32
#: NAMED START VALUE: the store does not write when the file system would keep less than this share of its size free
#: (FLLIPER_FORMHP_CPU_STORE_MIN_FREE_FRAC; /mnt/fast ran at 95 % on 26.10.)
SEED_MIN_FREE_FRAC = 0.05

__all__ = ["CpuTierStore", "StoreGeom", "BuildReport", "build_cpu_tier", "model_key", "prefetch", "take",
           "store_from_env", "ThreadShardSource"]


def _ggml_from_native(ne):
    """formhp-expfmt-1030: a NativeExpert -> the CPU tier's ExpertGGML in the boot's expert format."""
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current().ggml_from_native(ne.gate, ne.up, ne.down)


def _align(n: int, a: int = ALIGN) -> int:
    return -(-int(n) // a) * a


# ---------------------------------------------------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class StoreGeom:
    gu_shape: Tuple[int, ...]
    down_shape: Tuple[int, ...]

    @property
    def gu_bytes(self) -> int:
        return int(np.prod(self.gu_shape))

    @property
    def down_bytes(self) -> int:
        return int(np.prod(self.down_shape))

    @property
    def down_off(self) -> int:
        return _align(self.gu_bytes)

    @property
    def rec(self) -> int:
        return _align(self.gu_bytes) + _align(self.down_bytes)

    @classmethod
    def of(cls, e: Any) -> "StoreGeom":
        return cls(tuple(int(d) for d in e.gu.shape), tuple(int(d) for d in e.down.shape))


def model_key(model_dir: str, extra: str = "") -> str:
    """Hash of the layout version + the checkpoint identity (index JSON bytes, every shard's name / size / mtime)."""
    h = hashlib.sha1()
    h.update(layout().encode())
    h.update(extra.encode())
    from flliper.srt import formhp_expert_format as _ef

    ident = getattr(_ef.current().ops, "checkpoint_identity", None)
    if ident is not None:  # formhp-expfmt-gguf-1030: a checkpoint without a safetensors index names its own identity (GGUF headers)
        h.update(str(ident(model_dir)).encode())
        return h.hexdigest()[:24]
    # nemochonk-1219 (e5): the checkpoint's index by the ONE rule (formhp_boot_measure.index_file: ``model.safetensors.index.json``,
    # read exactly as before; else the Mistral layout's ``consolidated.safetensors.index.json`` -- this open raised for such a
    # checkpoint, so its CPU tier was packed from the checkpoint at every boot even with the store bound)
    from flliper.srt import formhp_boot_measure as _fbm

    idx = _fbm.index_file(model_dir) or os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx, "rb") as f:
        raw = f.read()
    h.update(raw)
    try:
        shards = sorted(set(json.loads(raw)["weight_map"].values()))
    except Exception:  # noqa: BLE001 -- the bytes above already pin the index
        shards = []
    for s in shards:
        st = os.stat(os.path.join(model_dir, s))
        h.update(f"{s}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()[:24]


class CpuTierStore:
    """``<root>/<key>/L{layer}.bin`` (sparse, expert ``e`` at ``e x rec``) + ``L{layer}.idx.npy`` + ``meta.json``."""

    def __init__(self, root: str, key: str, num_layers: int, num_experts: int, *, min_free_frac: float = SEED_MIN_FREE_FRAC):
        self.root = root
        self.key = key
        self.dir = os.path.join(root, key)
        self.L = int(num_layers)
        self.E = int(num_experts)
        self.min_free_frac = float(min_free_frac)
        os.makedirs(self.dir, exist_ok=True)
        self.geom: Optional[StoreGeom] = None
        #: formhp-expfmt-gguf-1030: per-layer row geometry (a format whose row size is a property of the layer: GGUF types)
        self.geoms: Optional[Dict[int, StoreGeom]] = None
        meta = os.path.join(self.dir, "meta.json")
        if os.path.exists(meta):
            try:
                with open(meta) as f:
                    m = json.load(f)
                if m.get("layout") == layout() and int(m.get("experts", -1)) == self.E:
                    if "geoms" in m:
                        self.geoms = {int(l): StoreGeom(tuple(g[0]), tuple(g[1])) for l, g in m["geoms"].items()}
                    else:
                        self.geom = StoreGeom(tuple(m["gu_shape"]), tuple(m["down_shape"]))
            except Exception:  # noqa: BLE001 -- a broken meta = an empty store
                self.geom, self.geoms = None, None
        self._lock = threading.Lock()

    def set_geom(self, g: StoreGeom) -> None:
        if self.geom is not None and self.geom != g:
            raise ValueError(f"store geometry {self.geom} != expert geometry {g}")
        self.geom = g
        tmp = os.path.join(self.dir, f".meta.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump({"layout": layout(), "experts": self.E, "layers": self.L, "gu_shape": list(g.gu_shape),
                       "down_shape": list(g.down_shape)}, f)
        os.replace(tmp, os.path.join(self.dir, "meta.json"))

    def set_geoms(self, gs: Dict[int, StoreGeom]) -> None:
        """formhp-expfmt-gguf-1030: per-layer geometry (meta ``geoms``); a stored layer with another geometry is refused."""
        if self.geoms is not None:
            for l, g in gs.items():
                if l in self.geoms and self.geoms[l] != g:
                    raise ValueError(f"store geometry of layer {l} {self.geoms[l]} != expert geometry {g}")
        self.geoms = {**(self.geoms or {}), **gs}
        tmp = os.path.join(self.dir, f".meta.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump({"layout": layout(), "experts": self.E, "layers": self.L,
                       "geoms": {str(l): [list(g.gu_shape), list(g.down_shape)] for l, g in sorted(self.geoms.items())}}, f)
        os.replace(tmp, os.path.join(self.dir, "meta.json"))

    def bin_path(self, layer: int) -> str:
        return os.path.join(self.dir, f"L{int(layer):03d}.bin")

    def idx_path(self, layer: int) -> str:
        return os.path.join(self.dir, f"L{int(layer):03d}.idx.npy")

    def index(self, layer: int) -> np.ndarray:
        p = self.idx_path(layer)
        try:
            a = np.load(p)
            if a.shape == (self.E, IDX_COLS) and os.path.exists(self.bin_path(layer)):
                return a.astype(np.float64)
        except Exception:  # noqa: BLE001 -- unreadable = empty
            pass
        return np.zeros((self.E, IDX_COLS), np.float64)

    def write_index(self, layer: int, idx: np.ndarray) -> None:
        tmp = os.path.join(self.dir, f".L{int(layer):03d}.{os.getpid()}.idx.tmp.npy")
        np.save(tmp, np.asarray(idx, np.float64))
        os.replace(tmp, self.idx_path(layer))

    def write_room(self, nbytes: int) -> Optional[str]:
        """None when ``nbytes`` more fit above the free-space floor, else the named reason."""
        try:
            du = shutil.disk_usage(self.dir)
        except OSError as e:
            return f"disk usage unreadable: {e}"
        floor = int(self.min_free_frac * du.total)
        if du.free - int(nbytes) < floor:
            return (f"{du.free / 2**30:.1f} GiB free on {self.dir}, writing {nbytes / 2**30:.1f} GiB would pass the "
                    f"free floor {self.min_free_frac:.0%} of {du.total / 2**30:.0f} GiB")
        return None


def store_from_env(model_dir: str, num_layers: int, num_experts: int) -> Tuple[Optional[CpuTierStore], str]:
    """The store of this checkpoint, or ``(None, reason)``: ``FLLIPER_FORMHP_CPU_STORE_DIR`` ("" / "off" = disabled)."""
    from flliper.srt.environ import envs

    root = str(envs.FLLIPER_FORMHP_CPU_STORE_DIR.get() or "").strip()
    if not root or root.lower() in ("0", "off", "none"):
        return None, "disabled (FLLIPER_FORMHP_CPU_STORE_DIR empty)"
    if not model_dir:
        return None, "no model dir"
    if not os.path.isdir(root):
        # never created here: an unbound path would put tens of GiB into the container's own file system. NOT under the
        # HiCache L3 tree either: L3-ROOT-CAP counts every byte under /var/lib/flliper/l3 against the user's 150 GB total.
        return None, (f"store dir {root} does not exist (bind a directory of the host there: "
                      f"-v <directory>:{root})")
    try:
        key = model_key(model_dir)
        frac = float(envs.FLLIPER_FORMHP_CPU_STORE_MIN_FREE_FRAC.get())
        return CpuTierStore(root, key, num_layers, num_experts, min_free_frac=frac), ""
    except Exception as exc:  # noqa: BLE001 -- the store is an accelerator, never a boot gate
        return None, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------------------------------------------------
# the checkpoint source with per-thread shard handles (the miss path)
# ---------------------------------------------------------------------------------------------------------------------
class ThreadShardSource:
    """``native_expert(layer, expert)`` of the checkpoint, each THREAD keeping its ``safe_open`` handles:
    formb22 opened the shard (and parsed its header JSON) three times per expert, 32832 times for the CPU tier. Same
    tensors as ``CheckpointExpertSource`` (same weight map, same name candidates, formhp-expfmt-1030: the expert format's
    boot's load adapter: ``suffixes`` / ``from_tensors``); ``layer_done`` drops the page cache as there."""

    def __init__(self, model_dir: str, fmt: Any = None):
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.formhp_construct import CheckpointExpertSource
        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

        self.model_dir = model_dir
        self.fmt = fmt if fmt is not None else _ef.current()
        self._tl = threading.local()
        # formhp-expfmt-gguf-1030: a format with its own checkpoint reader (GGUF: memory-mapped .gguf shards, thread-safe)
        own = getattr(self.fmt.ops, "expert_source", None)
        self._own = own(model_dir) if own is not None else None
        if self._own is not None:
            return
        self._base = CheckpointExpertSource(model_dir, self.fmt)
        self.wm = checkpoint_weight_map(model_dir)  # parsed once, here, before the threads

    def _handle(self, shard: str):
        hs = getattr(self._tl, "h", None)
        if hs is None:
            hs = self._tl.h = {}
        f = hs.get(shard)
        if f is None:
            from safetensors import safe_open

            f = hs[shard] = safe_open(os.path.join(self.model_dir, shard), framework="pt")
        return f

    def native_expert(self, layer: int, expert: int):
        from flliper.srt.formhp_construct import NativeExpert

        if self._own is not None:
            return self._own.native_expert(layer, expert)
        # formhp-conform-1031 R3: the tensor names are the BOOT'S LOAD ADAPTER's (compressed-tensors ``weight_packed``, GPTQ
        # ``qweight`` / ``qzeros`` / ``g_idx``, AWQ, FP8, MXFP4 ...), never the entry's ``ckpt_suffixes`` (empty for the parametric
        # ``grouped`` entry, the compressed-tensors names for a GPTQ checkpoint). An adapter that reads its own way (gpt-oss: fused
        # tensors per layer) reads through itself.
        from flliper.srt.expfmt.registry import LoadAdapter, expert_base_name

        ad = self.fmt.adapter()
        keys_of = getattr(ad, "expert_keys", None)
        if keys_of is not None:
            # nemochonk-1219 (e12): an adapter with its own NAMES (Mistral Large 5: ``layers.<sublayer>.experts.<e>.w1|w2``, no gate) reads
            # through THIS source's per-thread handles too. It read through its own ``read`` -- ``safe_open`` per tensor, 4 per expert, each
            # parsing the shard's header (1.9-2.5 MB of JSON) with the GIL held: device 19.12.2026 ``FORMHP-ROOM-RAM-COPY copy
            # rows=512 ... ms=57446 ... ms_per_expert=114.64(measured) ... src_ckpt=1507`` and every third prefill chunk stood 38-47 s
            # (``classify_ms=527.8`` instead of 6) for exactly the time a copy job ran. CPU, a shard with a 1.86 MB header: 62.5 ms per
            # expert and a second thread at 0.1 % of its rate (longest gap 18.7 ms); through one handle 0.13 ms and no gap.
            out = []
            for p in ("gate_proj", "up_proj", "down_proj"):
                got = keys_of(self.model_dir, int(layer), int(expert), p)
                if got is None:
                    out.append(None)
                    continue
                base, keys = got
                out.append(ad.from_tensors({suf: self._handle(self.wm[key]).get_tensor(key) for suf, key in keys.items()}, base))
            return NativeExpert(*out)
        if type(ad).read is not LoadAdapter.read:
            return NativeExpert(*(ad.read(self.model_dir, int(layer), int(expert), p) for p in ("gate_proj", "up_proj", "down_proj")))
        sfx = ad.suffixes
        out = {}
        for p in ("gate_proj", "up_proj", "down_proj"):
            base = expert_base_name(self.wm, int(layer), int(expert), p, sfx[0])
            r = {}
            for suf in sfx:
                k = f"{base}.{suf}"
                if k in self.wm:   # optional tensors (g_idx, qzeros, weight vs weight_packed ...) as LoadAdapter.read
                    r[suf] = self._handle(self.wm[k]).get_tensor(k)
            out[p] = ad.from_tensors(r, base)
        return NativeExpert(out["gate_proj"], out["up_proj"], out["down_proj"])

    def layer_done(self, layer: int) -> None:
        if self._own is not None:
            return self._own.layer_done(layer)
        self._base.layer_done(layer)


# ---------------------------------------------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class BuildReport:
    experts: int = 0
    standby: int = 0
    bytes: int = 0
    seconds: float = 0.0
    alloc_s: float = 0.0
    read_s: float = 0.0
    repack_s: float = 0.0
    write_s: float = 0.0
    hits: int = 0
    misses: int = 0
    crc_misses: int = 0
    written: int = 0
    write_skip: str = ""
    store: str = "-"
    direct: int = 0
    threads: int = 0
    majflt: int = 0
    join_wait_s: float = 0.0
    background: bool = False
    error: str = ""
    #: formhp-cputier-thp-1102: MiB of huge-page-backed anonymous memory this build added to the process (-1 = unreadable) and the arena's
    #: MiB it was asked for (MADV_HUGEPAGE): 4 KiB pages cost the CPU tier's DRAM stream 3-10 % (formhp-r-1025)
    thp_mib: int = -1
    thp_of_mib: int = 0

    def line(self) -> str:
        gb = self.bytes / 1e9
        return (f"{MARK} experts={self.experts} standby={self.standby} gib={self.bytes / 2**30:.2f} s={self.seconds:.2f} "
                f"gbps={gb / self.seconds if self.seconds > 0 else 0.0:.2f} hits={self.hits} misses={self.misses} "
                f"crc_misses={self.crc_misses} read_s={self.read_s:.1f} repack_s={self.repack_s:.1f} "
                f"write_s={self.write_s:.1f} alloc_s={self.alloc_s:.2f} threads={self.threads} direct={self.direct} "
                f"majflt={self.majflt} background={int(self.background)} join_wait_s={self.join_wait_s:.2f} "
                f"written_gib={self.written / 2**30:.2f} store={self.store}"
                + (f" thp_mib={self.thp_mib}/{self.thp_of_mib}" if self.thp_mib >= 0 else "")
                + (f" write_skip=({self.write_skip})" if self.write_skip else "")
                + (f" error=({self.error})" if self.error else ""))


def _layer_rows(tables: Any, layer: int, standby: bool) -> Tuple[List[int], Dict[int, int]]:
    from flliper.srt.formhp_construct import _layer_order
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

    rows = list(_layer_order(tables, layer, TIER_CPU))
    holder: Dict[int, int] = {}
    if standby:
        for e in _layer_order(tables, layer, TIER_HOST):
            holder[len(rows)] = int(e)
            rows.append(int(e))
    return rows, holder


def _crc(mv) -> int:
    return zlib.crc32(mv) & 0xFFFFFFFF


#: nemochonk-422b-1222: the checkpoint reader of the rows whose read waits for their final place (:func:`defer_reads_on`)
_DEFERRED: Dict[str, Any] = {"read": None}


def defer_reads_on() -> bool:
    """The rows of a straight-reader format wait for the shared cold file (``FLLIPER_FORMHP_CPU_DEFER_READ=0`` = read at once, copied later, as before)."""
    if str(os.environ.get("FLLIPER_FORMHP_CPU_DEFER_READ", "1")).strip().lower() in ("0", "false", "off", "no"):
        return False
    try:
        from flliper.srt.layers.moe.formhp_peer_cold import peer_cold_enabled

        return bool(peer_cold_enabled())
    except Exception:  # noqa: BLE001 -- no shared file: read at once
        return False


def read_deferred_row(e: Any, gu: torch.Tensor, down: torch.Tensor) -> bool:
    """The checkpoint's bytes of a deferred row ``e`` into ``gu`` / ``down``; False = the row was read already (the caller copies it)."""
    key = getattr(e, "_deferred", None)
    if key is None:
        return False
    _DEFERRED["read"](key[0], key[1], memoryview(gu.reshape(-1).numpy()), memoryview(down.reshape(-1).numpy()))
    return True


def fill_deferred(cpu_arenas: Optional[Dict[int, list]], threads: int = 8) -> int:
    """Behind the relocation: every row still deferred (no shared file, a layer that stayed private) is read into its own place; the reader is closed.
    -> rows read here."""
    rd = _DEFERRED["read"]
    if rd is None:
        return 0
    todo = [e for lst in (cpu_arenas or {}).values() for e in lst if getattr(e, "_deferred", None) is not None]

    def one(e: Any) -> None:
        read_deferred_row(e, e.gu, e.down)
        e._deferred = None

    with ThreadPoolExecutor(max_workers=max(1, int(threads)), thread_name_prefix="formhp-cpu-deferred") as pool:
        list(pool.map(one, todo))
    _DEFERRED["read"] = None
    rd.close()
    return len(todo)


def _pread_into(fd: int, mv: memoryview, off: int) -> int:
    done = 0
    n = len(mv)
    while done < n:
        got = os.preadv(fd, [mv[done:]], off + done)
        if got <= 0:
            break
        done += got
    return done


def build_cpu_tier(source: Any, tables: Any, *, standby: bool = False, store: Optional[CpuTierStore] = None,
                   threads: Optional[int] = None, hugepages: Optional[bool] = None, verify: bool = True,
                   write: bool = True, store_note: str = "") -> Tuple[Dict[int, list], Dict[int, Dict[int, int]], BuildReport]:
    """-> ``(cpu_arenas, standby holder, report)``. ``cpu_arenas[layer][row]`` = placed ``ExpertGGML`` in the order of
    ``build_cpu_arenas`` (+ the host experts behind them when ``standby``, as ``append_standby_rows``)."""
    from flliper.srt.formhp_placement import TIER_CPU
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    t_all = time.perf_counter()
    rep = BuildReport(store=(store.dir if store is not None else (store_note or "-")))
    mf0 = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    thp0 = anon_huge_mib()
    L = int(tables.num_layers)
    plan: Dict[int, List[int]] = {}
    holder: Dict[int, Dict[int, int]] = {}
    for l in range(L):  # every layer, as build_cpu_arenas (an empty list where the CPU tier holds nothing)
        rows, h = _layer_rows(tables, l, standby)
        plan[l] = rows
        if standby:  # append_standby_rows' holder: every layer; none at all without standby rows
            holder[l] = h
        rep.standby += len(h)
    rep.experts = sum(len(v) for v in plan.values())
    if hugepages is None:
        try:
            from flliper.srt.environ import envs

            hugepages = bool(envs.FLLIPER_FORMHP_CPU_HUGEPAGES.get())
        except Exception:  # noqa: BLE001
            hugepages = True
    from flliper.srt.formhp_bg_pin import process_cpus  # formhp-schedcore-1104: not the scheduler's own core alone

    nthreads = int(threads) if threads else max(1, min(16, len(process_cpus())))
    rep.threads = nthreads
    # geometry: the store's, else one packed expert (it lands in its row below, not packed twice)
    first: Optional[Tuple[int, int, Any]] = None
    from flliper.srt import formhp_expert_format as _ef

    _ops = _ef.current().ops
    if (store is not None and getattr(_ops, "cpu_row_reader", None) is not None and defer_reads_on()
            and str(getattr(source, "ckpt", "") or getattr(source, "model_dir", "") or "")):
        # nemochonk-422b-1224: such a row IS the checkpoint's bytes -- a store of them saves nothing, and with one the rows are read or packed HERE first: 80.7 GiB private beside the shared
        # file's 80.7 (the first boot with room to write it: 256 s instead of 2, 81 GB in the swap). A filled store would do the same at every boot (hits are read here)
        store, store_note = None, "the row is the checkpoint's bytes: read once, at its final place (no store)"
    geom_fn = getattr(_ops, "cpu_row_geometry", None)   # formhp-expfmt-gguf-1030: per-layer rows (GGUF)
    row_fn = getattr(_ops, "cpu_row_view", None)
    geom = store.geom if store is not None else None
    geoms: Dict[int, StoreGeom] = {}
    if geom_fn is not None:
        geoms = {l: StoreGeom(*geom_fn(l)) for l, v in plan.items() if v}
        if not geoms:
            return {l: [] for l in plan}, holder, rep
        if store is not None:
            store.set_geoms(geoms)
        geom = None
    elif geom is None:
        l0 = next((l for l, v in plan.items() if v), None)
        if l0 is None:
            return {l: [] for l in plan}, holder, rep
        t0 = time.perf_counter()
        ne = source.native_expert(l0, plan[l0][0])
        e0 = _ggml_from_native(ne)
        rep.repack_s += time.perf_counter() - t0
        geom = StoreGeom.of(e0)
        first = (l0, 0, e0)
        if store is not None:
            store.set_geom(geom)
    if geom is not None:
        geoms = {l: geom for l, v in plan.items() if v}
    # one mapping per layer, rows at row x rec (4 KiB aligned: O_DIRECT lands in place)
    t0 = time.perf_counter()
    maps: Dict[int, mmap.mmap] = {}
    for l, rows in plan.items():
        if not rows:
            continue
        mm = mmap.mmap(-1, _align(len(rows) * geoms[l].rec, 2 << 20), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if hugepages:
            try:
                mm.madvise(mmap.MADV_HUGEPAGE)
            except (OSError, AttributeError):
                pass
        maps[l] = mm
        try:  # formhp-hostmem-1027: FORMHP-HOSTMEM names this mapping's resident bytes (cpu_arena)
            from flliper.srt.formhp_hostmem import register_region

            register_region("cpu_arena", mm, len(mm))
        except Exception:  # noqa: BLE001 -- an instrument never fails the build
            pass
    rep.alloc_s = time.perf_counter() - t0
    idx = {l: (store.index(l) if store is not None else np.zeros((source_E(tables), IDX_COLS))) for l in plan}
    scales: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
    lock = threading.Lock()
    # the work: runs of hits (adjacent rows of adjacent experts), misses one by one
    runs: List[Tuple[int, int, int, List[int]]] = []  # (layer, row0, n, experts)
    misses: List[Tuple[int, int, int]] = []  # (layer, row, expert)
    for l, rows in plan.items():
        ix = idx[l]
        r = 0
        while r < len(rows):
            e = rows[r]
            if first is not None and (l, r) == first[:2]:
                r += 1
                continue
            if ix[e, 0] > 0:
                n = 1
                while (r + n < len(rows) and ix[rows[r + n], 0] > 0 and rows[r + n] == e + n
                       and not (first is not None and (l, r + n) == first[:2])):
                    n += 1
                runs.append((l, r, n, rows[r:r + n]))
                r += n
            else:
                misses.append((l, r, e))
                r += 1
    rep.hits = sum(r[2] for r in runs)
    # the write decision (only the difference is packed and written)
    do_write = bool(store is not None and write)
    if do_write:
        why = store.write_room(sum(geoms[m[0]].rec for m in misses) + (geoms[first[0]].rec if first is not None else 0))
        if why is not None:
            do_write, rep.write_skip = False, why
    elif store is None:
        rep.write_skip = store_note or "no store"
    fds: Dict[int, Tuple[int, int]] = {}  # layer -> (read fd (direct or buffered), direct flag)
    wfds: Dict[int, int] = {}
    if store is not None:
        for l in plan:
            p = store.bin_path(l)
            if any(r[0] == l for r in runs):
                try:
                    fds[l] = (os.open(p, os.O_RDONLY | getattr(os, "O_DIRECT", 0)), 1)
                except OSError:
                    fds[l] = (os.open(p, os.O_RDONLY), 0)
            if do_write:
                wfds[l] = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
    acc = {"read": 0.0, "repack": 0.0, "write": 0.0, "written": 0, "crc_bad": [], "direct": 0}

    def put_expert(l: int, row: int, e: int, g: Any) -> None:
        """A packed expert -> its row (+ the store)."""
        gl = geoms[l]
        rec = gl.rec
        mv = memoryview(maps[l])[row * rec:(row + 1) * rec]
        np.frombuffer(mv, np.uint8, gl.gu_bytes, 0)[:] = g.gu.contiguous().reshape(-1).numpy()
        np.frombuffer(mv, np.uint8, gl.down_bytes, gl.down_off)[:] = g.down.contiguous().reshape(-1).numpy()
        with lock:
            scales[(l, e)] = (float(g.sg), float(g.su), float(g.sd))
        if do_write:
            t0 = time.perf_counter()
            c = _crc(mv)
            fd = wfds[l]
            done = 0
            while done < rec:
                done += os.pwrite(fd, mv[done:], e * rec + done)
            with lock:
                idx[l][e] = (1.0, float(g.sg), float(g.su), float(g.sd), float(c))
                acc["write"] += time.perf_counter() - t0
                acc["written"] += rec

    def do_run(run) -> None:
        l, row0, n, es = run
        rec = geoms[l].rec
        t0 = time.perf_counter()
        fd, direct = fds[l]
        mv = memoryview(maps[l])[row0 * rec:(row0 + n) * rec]
        got = _pread_into(fd, mv, es[0] * rec)
        if got < n * rec and direct:
            # O_DIRECT refused (EINVAL on this file system / alignment) or short: buffered for the rest
            bfd = os.open(store.bin_path(l), os.O_RDONLY)
            try:
                got += _pread_into(bfd, mv[got:], es[0] * rec + got)
            finally:
                os.close(bfd)
        bad = []
        for j, e in enumerate(es):
            ix = idx[l][e]
            if got < (j + 1) * rec or (verify and _crc(mv[j * rec:(j + 1) * rec]) != int(ix[4])):
                bad.append((l, row0 + j, e))
            else:
                with lock:
                    scales[(l, e)] = (float(ix[1]), float(ix[2]), float(ix[3]))
        with lock:
            acc["read"] += time.perf_counter() - t0
            acc["direct"] += int(direct)
            acc["crc_bad"].extend(bad)

    # formhp-422b-1222: a format whose CPU row IS checkpoint bytes reads them straight into the row (no store file to write beside it)
    direct_read = None
    reader_of, model_dir_ = getattr(_ops, "cpu_row_reader", None), str(getattr(source, "ckpt", "") or getattr(source, "model_dir", "") or "")
    if reader_of is not None and not do_write and model_dir_:
        direct_read = reader_of(model_dir_)
    # nemochonk-422b-1222: the shared cold file is these rows' final place (formhp_peer_cold.relocate_into_share) -- they are read THERE, once. Read here first,
    # 78 GiB of private rows stood beside the file's 78 GiB (pinned by every rank at its open): 157 GiB on a host of 126, everything else went to the swap
    # and the copy ran at 0.7 GB/s for two minutes of every boot
    defer = direct_read is not None and defer_reads_on()

    def do_miss(m) -> None:
        l, row, e = m
        t0 = time.perf_counter()
        if defer:
            with lock:
                scales[(l, e)] = (1.0, 1.0, 1.0)
            return
        if direct_read is not None:
            gl = geoms[l]
            mv = memoryview(maps[l])[row * gl.rec:(row + 1) * gl.rec]
            direct_read(l, e, mv[:gl.gu_bytes], mv[gl.down_off:gl.down_off + gl.down_bytes])
            with lock:
                scales[(l, e)] = (1.0, 1.0, 1.0)
                acc["read"] += time.perf_counter() - t0
            return
        ne = source.native_expert(l, e)
        g = _ggml_from_native(ne)
        if StoreGeom.of(g) != geoms[l]:
            raise ValueError(f"expert ({l}, {e}) geometry {StoreGeom.of(g)} != {geoms[l]}")
        dt = time.perf_counter() - t0
        put_expert(l, row, e, g)
        with lock:
            acc["repack"] += dt

    try:
        if first is not None:
            put_expert(first[0], first[1], plan[first[0]][first[1]], first[2])
        with ThreadPoolExecutor(max_workers=nthreads, thread_name_prefix="formhp-cpu-place") as pool:
            list(pool.map(do_run, runs))
            crc_bad = list(acc["crc_bad"])
            rep.crc_misses = len(crc_bad)
            all_miss = misses + crc_bad
            rep.misses = len(all_miss) + (1 if first is not None else 0)
            rep.hits -= len(crc_bad)
            list(pool.map(do_miss, all_miss))
    finally:
        if direct_read is not None:
            if defer:
                _DEFERRED["read"] = direct_read                    # closed by fill_deferred
            else:
                direct_read.close()
        for fd, _d in fds.values():
            os.close(fd)
        for l, fd in wfds.items():
            try:
                os.fdatasync(fd)
            except OSError:
                pass
            os.close(fd)
    if do_write:
        written_layers = {m[0] for m in misses} | {b[0] for b in rep_crc(acc)} | ({first[0]} if first else set())
        for l in written_layers:
            store.write_index(l, idx[l])
    touched = {m[0] for m in misses} | ({first[0]} if first else set())
    for l in sorted(touched):
        try:
            source.layer_done(l)
        except Exception:  # noqa: BLE001
            pass
    # the placed experts
    out: Dict[int, list] = {}
    for l, rows in plan.items():
        if not rows:
            out[l] = []
            continue
        flat = torch.frombuffer(maps[l], dtype=torch.uint8)
        lst = []
        gl = geoms[l]
        rec = gl.rec
        for r, e in enumerate(rows):
            gu = flat[r * rec:r * rec + gl.gu_bytes].view(gl.gu_shape)
            dn = flat[r * rec + gl.down_off:r * rec + gl.down_off + gl.down_bytes].view(gl.down_shape)
            sg, su, sd = scales[(l, e)]
            pe = row_fn(l, gu, dn, sg, su, sd) if row_fn is not None else k.ExpertGGML(gu, dn, sg, su, sd)
            pe._arena = maps[l]
            pe._placed = True
            if defer and not (first is not None and (l, r) == first[:2]):
                pe._deferred = (int(l), int(e))
            lst.append(pe)
        out[l] = lst
    rep.read_s, rep.repack_s, rep.write_s = acc["read"], rep.repack_s + acc["repack"], acc["write"]
    rep.written = int(acc["written"])
    rep.direct = int(acc["direct"] > 0)
    rep.bytes = sum(len(rows) * geoms[l].rec for l, rows in plan.items() if rows)
    rep.seconds = time.perf_counter() - t_all
    rep.majflt = int(resource.getrusage(resource.RUSAGE_SELF).ru_majflt - mf0)
    try:  # formhp-cputier-thp-1102: how much of the arena the kernel backed with 2 MiB pages (an instrument: never fails the build)
        thp1 = anon_huge_mib()
        if thp0 >= 0 and thp1 >= 0:
            rep.thp_mib = max(0, thp1 - thp0)
            rep.thp_of_mib = int(rep.bytes >> 20) if hugepages else 0
            said = thp_verdict(rep.thp_mib, rep.thp_of_mib, bool(hugepages))
            if said:
                logger.warning("%s THP: %s", MARK, said)
    except Exception:  # noqa: BLE001
        pass
    return out, holder, rep


def anon_huge_mib(text: Optional[str] = None) -> int:
    """formhp-cputier-thp-1102: ``AnonHugePages`` (MiB) of this process from ``/proc/self/smaps_rollup`` (``text`` = a test's content); -1 when
    unreadable."""
    try:
        if text is None:
            with open("/proc/self/smaps_rollup") as f:
                text = f.read()
        for ln in text.splitlines():
            if ln.startswith("AnonHugePages:"):
                return int(ln.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return -1


#: a CPU arena less than this share huge-page backed is named (the 4 KiB TLB cost, the host-side remedy)
THP_WARN_FRAC = 0.5


def thp_verdict(thp_mib: int, arena_mib: int, hugepages: bool) -> Optional[str]:
    """The warning for an arena the kernel did not back with 2 MiB pages (None = nothing to say). The cause on this rig is the host's free
    memory: no free 2 MiB block (``/proc/buddyinfo`` has nothing above order 7; ``thp_fault_fallback`` / ``thp_fault_alloc`` ~ 8 to 1 on
    the host, a ``MADV_COLLAPSE`` of 256 MiB answers ENOMEM), so ``MADV_HUGEPAGE`` pages fault in as 4 KiB."""
    if not hugepages or thp_mib < 0 or arena_mib <= 0:
        return None
    if thp_mib >= THP_WARN_FRAC * arena_mib:
        return None
    return (f"only {thp_mib} of {arena_mib} MiB of the CPU arena is huge-page backed: the host's free memory has no 2 MiB blocks (fragmented), "
            "the arena faulted in as 4 KiB pages -- the CPU tier's DRAM stream pays 3-10 % for it (formhp-r-1025 measured 4K vs 2M); remedy on "
            "the host before the boot: `echo 1 > /proc/sys/vm/compact_memory` (then compare thp_mib here)")


def rep_crc(acc: Dict[str, Any]) -> List[Tuple[int, int, int]]:
    return list(acc.get("crc_bad", []))


def source_E(tables: Any) -> int:
    return int(np.asarray(tables.tier_of).shape[1])


# ---------------------------------------------------------------------------------------------------------------------
# background prefetch (from the boot plan) + join at the construction
# ---------------------------------------------------------------------------------------------------------------------
_PREFETCH: Optional[Dict[str, Any]] = None


def _env_threads() -> Optional[int]:
    try:
        from flliper.srt.environ import envs

        n = int(envs.FLLIPER_FORMHP_CPU_STORE_THREADS.get())
        return n if n > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _build_for_boot(boot: Any, standby: bool) -> Tuple[Dict[int, list], Dict[int, Dict[int, int]], BuildReport]:
    model_dir = str(getattr(boot.inputs, "model_dir", "") or "")
    store, why = store_from_env(model_dir, boot.num_layers, boot.num_experts)
    source = ThreadShardSource(model_dir)
    return build_cpu_tier(source, boot.tables, standby=standby, store=store, threads=_env_threads(), store_note=why)


def prefetch(boot: Any, standby: bool) -> bool:
    """Start the CPU tier build in the background (right after the boot plan, before the GPU weight load). False when
    off (``FLLIPER_FORMHP_CPU_PREFETCH=0``) or already started."""
    global _PREFETCH
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_CPU_PREFETCH.get()):
            return False
    except Exception:  # noqa: BLE001
        pass
    if _PREFETCH is not None:
        return False
    slot: Dict[str, Any] = {"key": (id(boot.tables), bool(standby)), "result": None, "error": None,
                            "t0": time.perf_counter()}

    def run():
        try:
            slot["result"] = _build_for_boot(boot, standby)
        except BaseException as exc:  # noqa: BLE001 -- the construction falls back by name
            slot["error"] = exc

    th = threading.Thread(target=run, name="formhp-cpu-tier-prefetch", daemon=True)
    slot["thread"] = th
    _PREFETCH = slot
    th.start()
    logger.info("%s prefetch started in the background (standby=%d): overlaps the GPU weight load", MARK, int(standby))
    return True


def take(boot: Any, standby: bool, fallback: Optional[Callable[[], Tuple[Dict[int, list], Dict[int, Dict[int, int]]]]] = None
         ) -> Tuple[Dict[int, list], Dict[int, Dict[int, int]]]:
    """The CPU tier of this boot: the background build joined (or built now). A failed build falls back to
    ``fallback()`` (the old serial path) by name."""
    global _PREFETCH
    slot, _PREFETCH = _PREFETCH, None
    t0 = time.perf_counter()
    res, err, bg = None, None, False
    if slot is not None and slot["key"] == (id(boot.tables), bool(standby)):
        slot["thread"].join()
        res, err, bg = slot["result"], slot["error"], True
    elif slot is not None:
        slot["thread"].join()  # a stale prefetch (other plan) must not keep writing beside us
    if res is None and err is None:
        try:
            res = _build_for_boot(boot, standby)
        except BaseException as exc:  # noqa: BLE001
            err = exc
    if err is not None or res is None:
        logger.error("%s build FAILED (%s: %s) -- the serial checkpoint path builds the CPU tier", MARK,
                     type(err).__name__, err)
        if fallback is None:
            raise err if err is not None else RuntimeError("no CPU tier")
        return fallback()
    arenas, holder, rep = res
    rep.background = bg
    rep.join_wait_s = time.perf_counter() - t0
    logger.info("%s", rep.line())
    return arenas, holder
