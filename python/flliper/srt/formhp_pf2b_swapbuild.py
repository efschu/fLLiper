"""formhp-pf2b-runner-1108 REAL_RUNNER: the PLACE-SWAP BUILDER of the host -- ``formhp_pf2b_exec.register_swap_builder(build)`` at construction.

One episode's place swap (formhp_pf2b_xfer.PlaceSwap over DeviceXferOps) from what exists, nothing new allocated here:
  arenas       the 3080s' born expert arenas as the 5090 maps them (formhp_swap_direct.DirectLanes ``layouts[seat][layer][field] = (bytes
               per expert, slots)``; each field's REAL offset in the born allocation = ``lanes.ptr(seat, layer, f, 0)`` - the layer's lowest field
               address -- the 3080 views its stage weights at the manifest's byte_off from its allocation base) + each expert's slot from the live tier map (``host_tables``);
  heat         the swap cascade's heat (``driver.heat``, the selections it counts) -- zeros when there is none (named: every tail expert
               then costs the same);
  host rows    the 5090's FREE expert rows per layer: rows of the host tier no expert of the live map points at (existing arena rows, no
               new VRAM); at most the household's grant ``lend_slots`` of the host card per layer when it names one (the booking IS the
               household's: formhp_pf2b_book.begin over formhp_vram_haus.get(card) for every stage card);
  dense need   the HOST's own modules at the stage-site prefixes (skip_on_worker records them on the host: ``HOST_STAGE_SITES``) of every 3080
               segment's layers -- formhp_pf2b_episode.collect_stage_weights; key "<module path>/<tensor name>" (the worker's dense manifest
               key, formhp_pf2b_stagesvc.pack_manifest).
A missing ingredient raises XferRefused BY NAME (formhp_pf2b_exec turns it into the episode's refusal: today's path).
V100 SEGMENTS (F6): no arena move -- their dense weights go fp16 in the V100 seat's weight_table layout through its bulk lane
(formhp_pf2b_v100w.V100WeightJob per V100 card, ``swap.v100_jobs``); the jobs are built here (a missing table entry refuses by name) and
STARTED by ``start_v100_jobs`` once the V100 acked its ARM (its window is zeroed then -- a chunk sent earlier would be wiped).
"""

from __future__ import annotations

import logging
import weakref
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt import formhp_pf2b_xfer as X

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-SWAPBUILD"
#: prefix -> stage kind of every stage-site module the HOST built (form_a_construction.skip_on_worker notes them). The prefix is the
#: CHECKPOINT-style name the construction site passes (it also feeds the quant config), NOT the module path: use ``host_site_paths``.
HOST_STAGE_SITES: Dict[str, str] = {}
#: prefix -> (weakref to the owning module, attribute name): where the site's module sits in the host's module tree
_HOST_SITE_REFS: Dict[str, Tuple[Any, str]] = {}
_ING: Dict[str, Any] = {}


def note_host_site(kind: str, prefix: str, owner: Any = None, attr: Optional[str] = None) -> None:
    HOST_STAGE_SITES[str(prefix)] = str(kind)
    if owner is not None and attr:
        try:
            ref: Any = weakref.ref(owner)
        except TypeError:
            ref = (lambda o=owner: o)
        _HOST_SITE_REFS[str(prefix)] = (ref, str(attr))
    else:
        _HOST_SITE_REFS.pop(str(prefix), None)


def host_site_paths(model: Any) -> Dict[str, str]:
    """{module path: kind} of the host's stage-site modules, the paths read from the host's OWN module tree (``model.named_modules()``) --
    the same paths the worker's shells have (host and worker build the same tree; formhp_pf2b_episode.shell_paths). A site is resolved by the
    identity of ``owner.<attr>``; a site without owner/attr (old call) only counts when its prefix IS a module path of the tree. Sites of
    another tree (the MTP draft) or whose module was never built (the indexer of a non-QSA layer) do not resolve and are skipped."""
    by_id = {id(m): n for n, m in model.named_modules()}
    names = set(by_id.values())
    out: Dict[str, str] = {}
    for prefix, kind in HOST_STAGE_SITES.items():
        ref = _HOST_SITE_REFS.get(prefix)
        if ref is None:
            if prefix in names:
                out[prefix] = kind
            continue
        owner = ref[0]()
        mod = getattr(owner, ref[1], None) if owner is not None else None
        path = by_id.get(id(mod)) if mod is not None else None
        if path is not None:
            out[path] = kind
    return out


def register_ingredients(**kw: Any) -> None:
    """formhp_construct (host): lanes, control, live_map, driver, model, host_blocks, rows_of (layer -> host rows), tiers {rank: tier},
    seat_of {rank: seat}, tp_world, host_tier."""
    _ING.update(kw)


def reset_for_tests() -> None:
    _ING.clear()
    HOST_STAGE_SITES.clear()
    _HOST_SITE_REFS.clear()


def _need(name: str) -> Any:
    v = _ING.get(name)
    if v is None:
        raise X.XferRefused(f"{MARK}: ingredient {name!r} not registered at construction")
    return v


def arenas_from_lanes(lanes: Any, live_map: Any, tiers: Mapping[int, int], seat_of: Mapping[int, int], ranks: Sequence[int]) -> List[X.CardArena]:
    tier_of, slot_of = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in live_map.host_tables()[:2])
    out = []
    for r in ranks:
        seat = int(seat_of[int(r)])
        lay = getattr(lanes, "layouts", {}).get(seat)
        if not lay:
            raise X.XferRefused(f"{MARK}: no born-arena layout of rank {r} (seat {seat}) on the host's lanes")
        fields: Dict[int, Dict[str, X.Field]] = {}
        ptr = getattr(lanes, "ptr", None)
        for l, fd in lay.items():
            fs = {}
            if ptr is not None:
                # the REAL offsets in the born allocation (the 3080 views its stage weights at manifest byte_off from the allocation base):
                # every field of a layer is one exported allocation, its first field at offset 0 (formhp_swap_direct.layer_layout)
                base = {f: int(ptr(seat, int(l), f, 0)) for f in fd}
                b0 = min(base.values())
                for f in fd:
                    per, slots = (int(x) for x in fd[f][:2])
                    fs[f] = X.Field(base[f] - b0, per, slots)
            else:
                raise X.XferRefused(f"{MARK}: the lanes give no field address (ptr) -- the dense manifest's offsets would be guessed")
            fields[int(l)] = fs
        t = int(tiers[int(r)])
        so = {(int(l), int(e)): int(slot_of[l, e]) for l, e in zip(*np.nonzero(tier_of == t))}
        out.append(X.CardArena(card=int(r), tier=t, fields=fields, slot_of=so))
    return out


def host_free_rows(live_map: Any, host_tier: int, rows_of: Callable[[int], int], layers: Sequence[int], cap: int = 0) -> Dict[int, List[int]]:
    tier_of, slot_of = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in live_map.host_tables()[:2])
    out: Dict[int, List[int]] = {}
    for l in layers:
        used = {int(s) for s in slot_of[l][tier_of[l] == int(host_tier)]}
        free = [r for r in range(int(rows_of(int(l)))) if r not in used]
        out[int(l)] = free[: int(cap)] if cap and cap > 0 else free
    return out


HOSTROWS_ENV = "FLLIPER_FORMHP_PF2B_HOSTROWS_MAPPED"


def hostrows_mapped_on() -> bool:
    import os

    return str(os.environ.get(HOSTROWS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def filter_mapped_rows(free: Dict[int, List[int]], host_blocks: Mapping[int, Any], probe: Optional[Callable[[int], bool]] = None) -> Tuple[Dict[int, List[int]], int, int]:
    """pf5j-1113: the 5090's free expert rows that are PHYSICALLY MAPPED. ``host_free_rows`` takes every row of the host experts tensor no expert of the live map points at; but the chunk room lends host expert rows
    (formhp_chunk_fit "host expert slots give N MiB": torch_memory_saver unmaps the arena rows of the lent experts, formhp_kv_elastic ``lent``) -- such a row is "free" in the map and has NO memory behind it. Boot PF5F
    (room 1520 MiB lent on card 0 at the episode's booking "karten_nachher 0:f2483/r1520"): the plan took 1478 host rows (``host_row_cap=-``: the booking asked cards 1 and 2 only, no cap), the first direct read into one of
    them was refused by the native engine ("copy: invalid argument") and the Python re-run faulted the process. A row counts when the driver knows the first and the last byte of every field's row
    (``weight_exchange_bounce.ptr_attrs``: cuPointerGetAttribute, a read that cannot fault; rc 1 = unmapped; a probe that itself fails (-1) never drops a row). -> (filtered, kept, dropped)."""
    if not hostrows_mapped_on():
        return free, sum(len(v) for v in free.values()), 0
    if probe is None:
        try:
            from flliper.srt.pdflip.weight_exchange_bounce import ptr_attrs
        except Exception:  # noqa: BLE001 -- no probe in this process: the rows stay as they were
            return free, sum(len(v) for v in free.values()), 0

        def probe(x: int) -> bool:
            return ptr_attrs(int(x))[0] in (0, -1)
    try:
        from flliper.srt.layers.moe.formhp_swap_direct import _fields, field_rows
    except Exception:  # noqa: BLE001
        return free, sum(len(v) for v in free.values()), 0
    out: Dict[int, List[int]] = {}
    kept = dropped = 0
    for l, rows in free.items():
        blk = host_blocks.get(int(l)) if host_blocks else None
        if blk is None or not rows:
            out[int(l)] = list(rows)
            kept += len(rows)
            continue
        views = []
        for f in _fields():
            try:
                views.append(field_rows(getattr(blk, f)))
            except Exception:  # noqa: BLE001 -- a field without rows: not probed
                continue
        good: List[int] = []
        for r in rows:
            ok = True
            for v in views:
                base = int(v[int(r)].data_ptr())
                n = int(v.shape[1])
                if not (probe(base) and probe(base + n - 1)):
                    ok = False
                    break
            if ok:
                good.append(r)
        kept += len(good)
        dropped += len(rows) - len(good)
        out[int(l)] = good
    return out, kept, dropped


STREAM_ENV = "FLLIPER_FORMHP_PF2B_STREAM_EXPERTS"


def stream_on() -> bool:
    """pf5l3h-1114 (a layer split never refuses for lack of room, the experts that do not fit are STREAMED like the cold rest of a 5090-only prefill). Default ON."""
    import os

    return str(os.environ.get(STREAM_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


class KvCpuPort:
    """pf5l3h-1114: the CPU-tier rows of the STREAMED part of a place swap, on the host's KV-elastic store (``formhp_kv_elastic.installed()``): nothing new is invented --
    * rows: ``append_reserve_rows_layer`` (the CPU tier grows in host RAM by uncommitted RESERVE rows, no host-RAM limit), pinned against KV-AHEAD / the room
      RAM copy / the cascade in ``driver.pinned_cpu_rows`` (the S5e prefill copies' mechanism) for the episode;
    * down: the expert lands in a 5090 SCRATCH row (the swap's BAR1 read), the port keeps its EXACT bytes (the way back is bit-exact, no ggml -> Marlin re-conversion) and converts the
      scratch row down with the mover the KV-AHEAD copy-down uses (``slots_to_cpu_into`` / ``slots_to_cpu``) into the CPU row (``_copy_row_bytes``); ``adopt`` (scheduler thread, before the
      cells go out) is KV-AHEAD's ``_adopt_row`` (scales / filled / pin / door register);
    * the cold stream then computes the expert in the foreign windows (TIER_CPU in the episode map): ``formhp_pf2b_exec.host_tier_partial`` -> ``rt.cold_stream``.
    The rows are host-only (index >= the shared file's rows: ``formhp_peer_cold`` gives a peer only rows < R)."""

    def __init__(self, ex: Any, driver: Any = None):
        self.ex, self.store, self.driver = ex, ex.store, driver
        self.raw: Dict[Tuple[int, int], Tuple[List[Any], Tuple[float, float]]] = {}
        self.scales: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        self.stats = {"captured": 0, "reloaded": 0, "rows": 0, "released": 0, "released_bytes": 0, "captured_bytes": 0}
        self.free_rows_taken: set = set()

    @classmethod
    def from_installed(cls, driver: Any = None) -> Optional["KvCpuPort"]:
        try:
            from flliper.srt import formhp_kv_elastic as K

            ex = K.installed()
            if ex is None or getattr(ex, "store", None) is None or getattr(ex.store, "cpu", None) is None:
                return None
            return cls(ex, driver)
        except Exception:  # noqa: BLE001 -- no KV elastic in this process: no streamed part (the swap then refuses by name)
            return None

    def bases(self, layers: Sequence[int]) -> Dict[int, int]:
        cpu = self.store.cpu
        return {int(l): len(cpu[l]) if l in cpu else 0 for l in layers}

    def _free_registry(self) -> Dict[int, List[int]]:
        """pf5l3i (review PF5L3h B2): the reserve rows earlier episodes of this process created and gave back (unfilled, pages returned to the OS) -- they stay pinned against KV-AHEAD / the cascade
        (``driver.pinned_cpu_rows``) and are used FIRST by the next episode: the CPU tier grows by the largest overhang once, never by one overhang per episode"""
        return self.store.__dict__.setdefault("_pf2b_free_cpu_rows", {})

    def free_rows(self, layers: Sequence[int]) -> Dict[int, List[int]]:
        cpu, reg = self.store.cpu, self._free_registry()
        out: Dict[int, List[int]] = {}
        for l in layers:
            ok = []
            for r in sorted(reg.get(int(l), ())):
                try:
                    row = cpu[int(l)][int(r)]
                except (KeyError, IndexError):
                    continue
                if getattr(row, "_reserve", False) and not getattr(row, "_filled", False):   # still ours: nobody filled it in between
                    ok.append(int(r))
            if ok:
                out[int(l)] = ok
        return out

    def reserve(self, cpu_rows: Mapping[int, Sequence[int]]) -> None:
        """append the plan's rows (the plan numbered them ``base .. base+n``) and pin them; a layer whose list moved since the plan raises by name"""
        from flliper.srt import formhp_kv_elastic as K

        cpu = self.store.cpu
        done: List[int] = []
        try:
            reg = self._free_registry()
            for l, rows in sorted(cpu_rows.items()):
                if not rows:
                    continue
                have = len(cpu[l]) if l in cpu else 0
                old = [int(r) for r in rows if int(r) < have]       # rows an earlier episode gave back
                new = sorted(int(r) for r in rows if int(r) >= have)
                for r in old:
                    row = cpu[l][r]
                    if int(r) not in reg.get(int(l), ()) or not getattr(row, "_reserve", False) or getattr(row, "_filled", False):
                        raise X.XferRefused(f"{MARK}: layer {l}: CPU row {r} is not a free row of this port any more (another writer took it between the plan and the booking)")
                    reg[int(l)].remove(int(r))
                    self.free_rows_taken.add((int(l), int(r)))
                if new:
                    if new != list(range(have, have + len(new))):
                        raise X.XferRefused(f"{MARK}: layer {l}: the CPU tier has {have} rows, the plan numbered its new streamed rows {new[:3]}.. (another writer appended rows in between)")
                    if K.append_reserve_rows_layer(cpu, int(l), len(new)) != len(new):
                        raise X.XferRefused(f"{MARK}: layer {l}: {len(new)} CPU reserve row(s) could not be built (no row geometry)")
                done.append(int(l))
                pin = getattr(self.driver, "pinned_cpu_rows", None) if self.driver is not None else None
                if isinstance(pin, dict):
                    pin.setdefault(int(l), set()).update(int(r) for r in rows)
                self.stats["rows"] += len(rows)
        except BaseException:
            self.release({l: list(cpu_rows[l]) for l in done})
            raise

    def capture(self, l: int, blk: Any, items: Sequence[Tuple[int, int, int, int]]) -> None:
        """items = (expert, src slot, scratch row (holds the expert now), cpu row)"""
        import torch

        from flliper.srt import formhp_kv_elastic as K
        from flliper.srt.layers.moe.formhp_swap_direct import _fields, field_rows

        from flliper.srt.layers.moe.formhp_swap_cascade import block_exact

        for e, _s, r, cr in items:
            # pf5l3i (review PF5L3h B1): the fields AND the f32 exact-scale sidecars (gs13_f32 / gs2_f32) of the scratch row -- the write-back puts the scratch row's sidecar on the original slot
            # (formhp_swap_direct._write_sides), the row's scratch is shared by every expert of the layer: without this every restored expert got ANOTHER expert's global scale
            # one D2H copy per field straight to the host (review a9311b73 A4: the old clone-then-cpu form cloned on the CARD first = an unbooked VRAM transient); ``copy=True`` keeps a CPU stand-in from aliasing the row
            self.raw[(int(l), int(e))] = ([field_rows(getattr(blk, f))[int(r)].detach().to("cpu", copy=True) for f in _fields()], block_exact(blk, int(r)))
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()   # pf5l3m3: THIS stream only (the swap's side stream), never the device -- a device sync waits for the running prefill pass
        mv = K.fill_mover(self.store)
        into = getattr(mv, "slots_to_cpu_into", None) if mv is not None else None
        rows = [int(r) for _e, _s, r, _cr in items]

        def sink(i: int, g: Any) -> None:
            cr = int(items[i][3])
            K._copy_row_bytes(self.store, int(l), cr, g)
            self.scales[(int(l), cr)] = (float(getattr(g, "sg", 1.0)), float(getattr(g, "su", 1.0)), float(getattr(g, "sd", 1.0)))

        if callable(into):
            into(blk, rows, sink)
        elif mv is not None:
            for i, g in enumerate(mv.slots_to_cpu(blk, rows)):
                sink(i, g)
        else:
            from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

            for i, r in enumerate(rows):
                fields, exact = self.store.read(TIER_HOST, int(l), r)
                sink(i, self.store.stage(TIER_CPU, fields, exact))
        self.stats["captured"] += len(items)
        self.stats["captured_bytes"] += sum(int(t.numel()) * int(t.element_size()) for e, *_r in items for t in self.raw[(int(l), int(e))][0])

    def adopt(self, items: Sequence[Tuple[int, int]]) -> None:
        from flliper.srt import formhp_kv_elastic as K

        for l, cr in items:
            K._adopt_row(self.store, int(l), int(cr), self.scales.get((int(l), int(cr)), (1.0, 1.0, 1.0)))

    def reload(self, l: int, blk: Any, items: Sequence[Tuple[int, int, int]]) -> None:
        """items = (expert, original slot, scratch row): the exact bytes back into the scratch row (the swap then writes it onto the slot)"""
        import torch

        from flliper.srt.layers.moe.formhp_swap_direct import _fields, field_rows

        from flliper.srt.layers.moe.formhp_swap_cascade import _side_view1

        for e, _s, r in items:
            raw = self.raw.get((int(l), int(e)))
            if raw is None:
                raise X.XferRefused(f"{MARK}: layer {l} expert {e}: no kept bytes to restore (the streamed expert would be lost)")
            fl, exact = raw
            for f, t in zip(_fields(), fl):
                field_rows(getattr(blk, f))[int(r)].copy_(t)
            for name, val in (("gs13_f32", exact[0]), ("gs2_f32", exact[1])):
                side = getattr(blk, name, None)
                if side is not None:
                    _side_view1(side, int(r)).fill_(float(val))      # NaN is kept as NaN: ``_write_sides`` then leaves the slot's own value (the 3080 block had none)
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()   # pf5l3m3: THIS stream only (the swap's side stream), never the device -- a device sync waits for the running prefill pass
        self.stats["reloaded"] += len(items)

    def release(self, rows: Mapping[int, Sequence[int]]) -> None:
        """the episode's end (moved back, acked): the rows' pages go back to the OS NOW (``HostSwapStore.release_cpu_row``: unpin, MADV_DONTNEED, unfilled -- the hook ``release_reserve`` uses, which would
        wait ``hold_s`` and only for rows no CPU expert referenced) and the rows join the free registry the next episode uses first (pf5l3i, review PF5L3h B2: host-RAM leak of one overhang per episode).
        They stay pinned in ``driver.pinned_cpu_rows`` (KV-AHEAD / the cascade never take a row of the registry)."""
        rel = getattr(self.store, "release_cpu_row", None)
        reg = self._free_registry()
        rss0 = rss_mib()
        for l, rs in rows.items():
            for r in rs:
                try:
                    row = self.store.cpu[int(l)][int(r)]
                    if getattr(row, "_reserve", False) and getattr(row, "_filled", False) and callable(rel):
                        got = int(rel(int(l), int(r)) or 0)
                        self.stats["released_bytes"] += got
                        if got > 0:
                            self.stats["released"] += 1
                    if getattr(row, "_reserve", False):
                        row._filled = False
                        if int(r) not in reg.setdefault(int(l), []):
                            reg[int(l)].append(int(r))
                except Exception:  # noqa: BLE001
                    pass
                self.scales.pop((int(l), int(r)), None)
        gone = [k for k in self.raw if k[0] in {int(l) for l in rows}]
        for k in gone:
            self.raw.pop(k, None)
        logger.info("%s STREAM-RELEASE rows=%d released_pages=%d (%.1f MiB) free_registry=%d host_rss_mib %.0f -> %.0f (the rows' pages went back at the episode's end; the rows are reused by the next episode)", MARK,
                    sum(len(r) for r in rows.values()), self.stats["released"], self.stats["released_bytes"] / 2 ** 20, sum(len(v) for v in reg.values()), rss0, rss_mib())


def rss_mib() -> float:
    """this process' resident set, MiB (/proc/self/status VmRSS; -1 = unreadable) -- the instrument of the host-RAM check per episode"""
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return float(ln.split()[1]) / 1024.0
    except Exception:  # noqa: BLE001
        pass
    return -1.0


def filter_bounded_rows(free: Dict[int, List[int]], live_map: Any) -> Tuple[Dict[int, List[int]], int]:
    """pf5l3j (PF5L3i boot episode 5, "FORMHP-MAP-BOUND: 270 host cell(s) at arena rows without pages (L4/e67->row103>=25 ...) -- record refused before any map write" -> passes=0): the rows the swap
    points a moved expert at must lie below the map's OWN bound (``formhp_control.register_row_bound`` = ``ArenaRows.mapped_rows``: the rows with pages, the leading rows of the household's level) --
    ``apply_cells`` refuses a cell at or above it WHOLE. ``filter_mapped_rows`` asks the driver about single addresses and kept rows above that prefix (lent-away rows, a probe that failed answers 'mapped');
    a row counts for the swap only when BOTH say so. -> (rows below the bound, rows dropped). No bound registered (tests, peers) = nothing dropped."""
    try:
        from flliper.srt.layers.moe.formhp_control import _row_bound_of

        fn = _row_bound_of(live_map)
    except Exception:  # noqa: BLE001
        fn = None
    if fn is None:
        return free, 0
    out: Dict[int, List[int]] = {}
    dropped = 0
    for l, rows in free.items():
        try:
            b = int(fn(int(l)))
        except Exception:  # noqa: BLE001 -- an unreadable bound: the layer's rows stay out (never a cell above an unknown bound)
            b = 0
        good = [r for r in rows if int(r) < b]
        dropped += len(rows) - len(good)
        out[int(l)] = good
    return out, dropped


class RowsPending(RuntimeError):
    """formhp-pf5l2-1113: the rows booked for this episode are not mapped yet -- not a refusal: ``formhp_pf2b_exec._swap`` asks again at the next event (bounded)."""


ROWSNEED_ENV = "FLLIPER_FORMHP_PF2B_ROWS_NEED_CHECK"


def rows_need_check_on() -> bool:
    import os

    return str(os.environ.get(ROWSNEED_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rows_need_lower_bound(arenas: Sequence[X.CardArena], need: Mapping[int, Sequence[Tuple[str, int]]]) -> Tuple[int, int, int]:
    """pf5k-1113: (rows, dense bytes, expert bytes): a LOWER BOUND of the 5090 host rows the place swap must be given. The dense tensors of a stage card are written into slots a moved-out expert frees; one
    freed slot of a layer frees ``per`` bytes in EVERY field of that layer, i.e. one expert's bytes (``sum per`` over the layer's fields), so at least ``ceil(dense bytes / expert bytes)`` experts must leave the
    card -- to the 5090's host rows (``plan_xfer``: a moved expert takes one host row of ITS layer) or, for the part the free slots below the tail take, within the card. Boot PF5F: dense_mib=3776.5, expert_moves=1429,
    host_rows=1478 -- the bound (3776.5 MiB / ~2.64 MiB) is the 1429. Intra moves only fill the SAME card's free slots, which do not exist on a full born arena, so the bound is the rows needed there."""
    out_rows = out_dense = 0
    exp_b = 0
    for ar in arenas:
        nb = sum(int(n) for _k, n in need.get(ar.card, ()))
        if nb <= 0:
            continue
        per_exp = max((sum(int(g.per) for g in fs.values()) for fs in ar.fields.values() if fs), default=0)
        if per_exp <= 0:
            continue
        free_slots = 0   # slots already free on the card (arena slots minus experts it holds): they take dense bytes without moving an expert
        by_layer: Dict[int, int] = {}
        for (l, _e), _s in ar.slot_of.items():
            by_layer[l] = by_layer.get(l, 0) + 1
        for l, fs in ar.fields.items():
            if fs:
                free_slots += max(0, next(iter(fs.values())).slots - by_layer.get(l, 0))
        out_rows += max(0, -(-nb // per_exp) - free_slots)
        out_dense += nb
        exp_b = max(exp_b, per_exp)
    return out_rows, out_dense, exp_b


def rows_state_line(free: Mapping[int, Sequence[int]], n_unmapped: int, lb_rows: int, exp_b: int, haus: Any = None) -> str:
    """pf5l-1113: ONE line per episode that builds a swap (before the need check): what the 5090's rows look like at that event, so the room question can be answered from the next boot's log instead of
    guessed (PF5k: mapped free rows 19..270 of ~10k free in the map while the chunk room held 1.5-8.2 GiB). Per layer: how many MAPPED free rows (min / median / max over the layers), the need
    (lower bound, rows and MiB), and the card-0 household's figures (room lent, mapped experts, free, slot MiB, lend ceiling) -- the numbers a pre-lend booking would be sized with."""
    per = sorted(len(v) for v in free.values()) or [0]
    med = per[len(per) // 2]
    hs = "household=-"
    try:
        s = haus.snapshot
        hs = (f"household[card0]: room={s.room_mib():.0f} MiB experts={float((s.owners or {}).get('experts', -1.0)):.0f} MiB free={s.free_mib:.0f} MiB slot={s.slot_mib:.1f} MiB "
              f"room_ceiling={s.room_ceiling_mib:.0f} MiB")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    booked = "booked=-"
    try:   # z1b24-1115: the booked levels / MiB of the household beside the mapped rows this build counts (boot Z1B23: booked 11 levels, counted 0 -- the two were never on one line)
        from flliper.srt import formhp_vram_haus as _vh9

        rb = dict(_vh9.BOSS._pf2b_rows)
        ex = _vh9.BOSS._surplus_ex()
        booked = ("booked=" + (",".join(f"ep{int(k)}:{float(v['mib']):.0f}MiB/{int(v['levels'])}lv" for k, v in sorted(rb.items())) or "none")
                  + (f" k_cap={int(ex.arena.k_cap)} slots_boot={int(ex.arena.slots_boot)}" if ex is not None and hasattr(ex, "arena") else ""))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return (f"{MARK} ROWS-STATE {booked} mapped_free_rows={sum(per)} per_layer[min/med/max]={per[0]}/{med}/{per[-1]} unmapped_free_in_map={int(n_unmapped)} need_rows>={int(lb_rows)} "
            f"need_mib>={lb_rows * exp_b / 2 ** 20:.0f} ({exp_b / 2 ** 20:.2f} MiB per row) {hs}")


def rows_geometry(host_blocks: Mapping[int, Any], used: Mapping[int, int], rows_of: Callable[[int], int], probe: Optional[Callable[[int], bool]] = None) -> Dict[str, Any]:
    """pf5l2-1113: the GEOMETRY of the 5090's expert rows per layer: ``rows`` = the tensor's rows (``rows_of``), ``used`` = rows an expert of the live map points at, ``level`` = how many LEADING rows the driver knows
    (the lattice level k: rows below it are mapped, the tail is unmapped; a binary search over the first field's row addresses, assuming a monotone lattice -- ~log2(rows) probes per layer; a probe that fails (-1) counts as
    mapped, never a refusal). It answers what PF5k left open: are the rows above the occupied ones part of the same lattice (can a map-up reach them), or is the arena full at k = used."""
    if probe is None:
        try:
            from flliper.srt.pdflip.weight_exchange_bounce import ptr_attrs
        except Exception:  # noqa: BLE001
            return {}

        def probe(x: int) -> bool:
            return ptr_attrs(int(x))[0] in (0, -1)
    try:
        from flliper.srt.layers.moe.formhp_swap_direct import _fields, field_rows
    except Exception:  # noqa: BLE001
        return {}
    f0 = _fields()[0]
    rows, lev = {}, {}
    for l, blk in host_blocks.items():
        try:
            v = field_rows(getattr(blk, f0))
        except Exception:  # noqa: BLE001
            continue
        n = int(v.shape[0])
        rows[int(l)] = n
        lo, hi = 0, n          # invariant: rows [0, lo) known, rows [hi, n) unknown
        while lo < hi:
            mid = (lo + hi) // 2
            if probe(int(v[mid].data_ptr())):
                lo = mid + 1
            else:
                hi = mid
        lev[int(l)] = lo
    return {"rows": rows, "used": {int(l): int(u) for l, u in used.items()}, "level": lev}


def geometry_line(g: Mapping[str, Any]) -> str:
    def mm(d: Mapping[int, int]) -> str:
        v = sorted(int(x) for x in d.values()) or [0]
        return f"{v[0]}/{v[len(v) // 2]}/{v[-1]}"

    if not g:
        return f"{MARK} ROWS-GEOMETRY unavailable (no probe / no host blocks)"
    return (f"{MARK} ROWS-GEOMETRY per layer [min/med/max]: tensor_rows={mm(g['rows'])} occupied_by_experts={mm(g['used'])} mapped_level_k={mm(g['level'])} "
            f"(k = leading rows the driver knows; free MAPPED rows per layer = k - occupied when the occupied ones sit below k)")


def check_rows_need(arenas: Sequence[X.CardArena], need: Mapping[int, Sequence[Tuple[str, int]]], free: Mapping[int, Sequence[int]], n_unmapped: int = 0, *,
                    can_stream: bool = False, stream_now: bool = False) -> int:
    """pf5k-1113: raise :class:`XferRefused` (named, with the numbers) when the lower bound of the rows the swap must take exceeds the MAPPED free rows; the plan would refuse later anyway ("no layer can free N
    contiguous bytes within the 5090's free rows") after the whole build. Boot PF5J: 24-27 mapped rows kept of ~9700 free in the map (the chunk room holds the rest), the need ~1430 rows (3776 MiB of dense)."""
    if not rows_need_check_on():
        return 0
    lb_rows, lb_dense, exp_b = rows_need_lower_bound(arenas, need)
    have = sum(len(v) for v in free.values())
    try:   # pf5l-1113: the state line, once per swap build
        from flliper.srt import formhp_vram_haus as _vh

        logger.info("%s", rows_state_line(free, n_unmapped, lb_rows, exp_b, _vh.get(0) if hasattr(_vh, "get") else None))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the build
        pass
    if lb_rows > have and can_stream:
        # pf5l3h-1114: the missing rows are no refusal -- the experts the 5090 has no row for are STREAMED. While the booked rows are still being mapped the build waits
        # (bounded by the executor, ``stream_now`` after the bound); otherwise it goes on at once and the plan streams the overflow.
        try:
            from flliper.srt import formhp_vram_haus as _vh4

            st4, note4 = _vh4.BOSS.pf2b_rows_state()
        except Exception:  # noqa: BLE001
            st4, note4 = "none", ""
        if st4 == "pending" and not stream_now:
            raise RowsPending(f"{MARK}: {lb_rows} mapped 5090 rows are needed, {have} stand; {note4}")
        if have <= 0:
            # pf5l3m4-1114 (PF5L3m3 boot 40bc0d7071 Z.16251-16260: ``mapped_free_rows=0 ... need_rows>=839`` then ``XferRefused: no layer can free 83886080 contiguous bytes ... (rows per layer: {})``): streaming needs
            # ONE 5090 row per layer for the scratch (formhp_pf2b_xfer.plan_xfer ``needs_scratch``) -- with no mapped row anywhere there is nothing to stream through. That is no lack of room to route around, it is a
            # swap need the Hauptverteiler was not given (the want stayed queued / unserved): said as such, BEFORE the plan, with the household's own reading.
            raise X.XferRefused(f"{MARK}: the swap's rows were not booked at the Hauptverteiler: {lb_rows} mapped 5090 rows are needed (at least one per layer for the scratch of the streamed part), {have} stand "
                                f"({n_unmapped} more are free in the map but UNMAPPED: lent to the chunk room); household: {note4 or 'no booking'}")
        logger.info("%s STREAM need_rows>=%d mapped_free_rows=%d: at least %d moved expert(s) have no 5090 row and are STREAMED from CPU-tier rows (no room is no refusal)",
                    MARK, lb_rows, have, lb_rows - have)
        return lb_rows - have
    if lb_rows > have:
        try:   # formhp-pf5l2-1113: rows booked for this episode whose map-up is in flight: wait for them (the executor counts the events), do not refuse yet
            from flliper.srt import formhp_vram_haus as _vh3

            st3, note3 = _vh3.BOSS.pf2b_rows_state()
        except Exception:  # noqa: BLE001
            st3, note3 = "none", ""
        if st3 == "pending":
            raise RowsPending(f"{MARK}: {lb_rows} mapped 5090 rows are needed, {have} stand; {note3}")
        raise X.XferRefused(f"{MARK}: the stages' dense weights ({lb_dense / 2 ** 20:.0f} MiB) need at least {lb_rows} 5090 expert rows ({exp_b / 2 ** 20:.2f} MiB each) to be moved out of the stage cards, the 5090 has "
                            f"{have} MAPPED free row(s) ({n_unmapped} more are free in the map but UNMAPPED: lent to the chunk room) -- the episode runs today's path")
    return 0


BUFSWAP_CLEAR_ENV = "FLLIPER_FORMHP_PF2B_BUFSWAP_CLEAR"
_BUFSWAP_SAID = {"n": 0}


def bufswap_clear_on() -> bool:
    """formhp-pf2b-bufswap-1121 (default ON): the place swap is built only once the buffer-swap executor has no group in flight; ``0`` = build beside it."""
    import os

    return str(os.environ.get(BUFSWAP_CLEAR_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _nudge_published() -> None:
    """formhp-pf2b-layerbound-1121 (23): a switch the executor PUBLISHED waits for a round head of the DECODE -- inside a prefill none comes. Device Z1B47
    (a decode had just ended): 'BUFSWAP-WAIT ... 0 group(s) in flight and 1 published' at every forward of the prefill, the episode ended in
    its swap phase with passes=0. The same wait as formhp-ackring-1121 (main line, step 36): the armed partner cards apply the record at the IDLE ring. They are
    told IDLE, given the time of a few of their idle polls (2 ms each), and told BUSY again -- the pass of today's path follows in this same forward. The host's
    side of the switch commits at the cascade's next boundary, the build is asked again at the next forward. Never raises."""
    try:
        import time as _t

        from flliper.srt import formhp_peerwake as _pw

        _pw.ring_idle()
        _t.sleep(0.02)
        _pw.ring_busy()
        _BUFSWAP_SAID["nudged"] = int(_BUFSWAP_SAID.get("nudged", 0)) + 1
        if _BUFSWAP_SAID["nudged"] <= 3:
            logger.info("%s BUFSWAP-WAIT nudge #%d: a published switch waits for a decode round head that a prefill does not bring -- IDLE to the partner cards "
                        "(they apply its record), 20 ms, BUSY", MARK, _BUFSWAP_SAID["nudged"])
    except Exception:  # noqa: BLE001
        pass


#: formhp-pf2b-bufdrain-1127 (296): the build waits a moment for the buffer-swap executor's loads in flight instead of a whole forward (default
#: on; 0 = asked again at the next forward, as before)
BUFSWAP_DRAIN_ENV = "FLLIPER_FORMHP_PF2B_BUFSWAP_DRAIN"
BUFSWAP_DRAIN_MS_ENV = "FLLIPER_FORMHP_PF2B_BUFSWAP_DRAIN_MS"
BUFSWAP_DRAIN_MS = 300.0
DRAIN_STATS: Dict[str, float] = {"asked": 0, "cleared": 0, "left": 0, "ms": 0.0, "max_ms": 0.0, "dropped": 0}


def bufswap_drain_on() -> bool:
    import os

    return str(os.environ.get(BUFSWAP_DRAIN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def bufswap_drain_ms() -> float:
    import os

    try:
        return max(0.0, float(os.environ.get(BUFSWAP_DRAIN_MS_ENV, "") or BUFSWAP_DRAIN_MS))
    except ValueError:
        return BUFSWAP_DRAIN_MS


def _bufswap_drain(bx: Any) -> bool:
    """formhp-pf2b-bufdrain-1127 (296): groups in flight, no published switch -- wait here, bounded, until their loads have ended, and drop them as
    the executor's own boundary under the hold does (BufSwapHost._pf2b_hold_tick: "a group whose loads have ALL ended is dropped -- its copies sit
    in rows nobody routes to"). -> True = the executor is clear NOW.

    Z1D71 / Z1D72 / Z1D73, operation and the measured series: in 2 of 29, 6 of 14 and 4 of 12 episodes "PREP phases ms: ... swap 1596-2817 ..."
    where the others say "swap 149-262" -- "BUFSWAP-WAIT the buffer-swap executor still has 1 group(s) in flight and 0 published ... the build
    is asked again at the next forward": a decode had just ended, one of its heat-exchange loads (a few rows of 2.6 MiB each) was still being
    written, and the build gave the whole forward away -- a bridging pass of 4096 rows, 1.3-1.9 s (72k requests: 22.5 / 24.3 s where 21-22 s
    are made without it). The load itself ends within milliseconds; nothing is launched under the hold. The partner cards are told IDLE for
    the wait (they serve their lanes at the idle ring, as for a published switch) and BUSY again. A published switch is not waited for here
    (it commits at the cascade's boundary: :func:`_nudge_published`). Never raises; unknown = not clear (the next forward asks again)."""
    import time as _t

    if not bufswap_drain_on():
        return False
    S = DRAIN_STATS
    S["asked"] += 1
    t0 = _t.monotonic()
    budget = bufswap_drain_ms() / 1e3
    n0, dropped = len(bx.flights), 0
    pw = None
    try:
        from flliper.srt import formhp_peerwake as _pw

        _pw.ring_idle()
        pw = _pw
    except Exception:  # noqa: BLE001 -- no ring (a desk test): the wait alone
        pw = None
    try:
        while True:
            ready = bx.collect()
            if ready:
                gone = {id(f) for f in ready}
                bx.flights = [f for f in bx.flights if id(f) not in gone]
                bx._xchg_sig = None
                dropped += len(ready)
            if not bx.flights or bx.switched or _t.monotonic() - t0 >= budget:
                break
            _t.sleep(0.001)
    except Exception as exc:  # noqa: BLE001 -- named; the next forward asks again
        logger.warning("%s BUFSWAP-DRAIN unreadable (%s: %s): asked again at the next forward", MARK, type(exc).__name__, str(exc)[:120])
    finally:
        if pw is not None:
            try:
                pw.ring_busy()
            except Exception:  # noqa: BLE001
                pass
    ms = (_t.monotonic() - t0) * 1e3
    S["ms"] += ms
    S["max_ms"] = max(float(S["max_ms"]), ms)
    S["dropped"] += dropped
    try:
        if dropped:
            from flliper.srt.layers.moe import formhp_bufswap_exec as _bxm

            _bxm.STATS["pf2b_dropped_groups"] = _bxm.STATS.get("pf2b_dropped_groups", 0) + dropped
    except Exception:  # noqa: BLE001
        pass
    clear = bool(bx.idle_for_pf2b())
    S["cleared" if clear else "left"] += 1
    n = int(S["asked"])
    if n <= 6 or n % 32 == 0 or not clear:
        logger.info("%s BUFSWAP-DRAIN #%d: %d group(s) in flight at the build -- %s after %.0f ms (%d dropped; cleared %d of %d asks, max %.0f ms; "
                    "%s=0 = asked again at the next forward; formhp-pf2b-bufdrain-1127)", MARK, n, n0,
                    "clear, the build goes on in this forward" if clear else f"{len(bx.flights)} still in flight / {len(bx.switched)} published: asked "
                    "again at the next forward", ms, dropped, int(S["cleared"]), n, float(S["max_ms"]), BUFSWAP_DRAIN_ENV)
    return clear


def bufswap_hold(driver: Any) -> Optional[str]:
    """Ask the cascade's buffer-swap executor (``driver._bufswap``, formhp_bufswap_exec.BufSwapHost) to stand clear of this episode's place swap. None = clear
    (no executor, the switch off, or nothing in flight); else the reason the build waits -- the caller raises :class:`RowsPending` (asked again at the next
    forward, an event). The hold stays until :func:`bufswap_release` (the episode's end line). Never raises."""
    try:
        bx = getattr(driver, "_bufswap", None) if driver is not None else None
        if bx is None or not bufswap_clear_on() or not callable(getattr(bx, "hold_for_pf2b", None)):
            return None
        bx.hold_for_pf2b(True, "pf2b place swap")
        if bx.idle_for_pf2b():
            return None
        if bx.flights and not bx.switched and _bufswap_drain(bx):
            return None                # (296) the loads in flight ended while we waited: the build goes on in THIS forward
        if not bx.flights and bx.switched:
            _nudge_published()
        _BUFSWAP_SAID["n"] += 1
        note = (f"the buffer-swap executor still has {len(bx.flights)} group(s) in flight and {len(bx.switched)} published -- their rows are free in the tables "
                f"only; it launches nothing more and the build is asked again at the next forward (wait {_BUFSWAP_SAID['n']})")
        if _BUFSWAP_SAID["n"] <= 3 or _BUFSWAP_SAID["n"] % 64 == 0:
            logger.info("%s BUFSWAP-WAIT %s", MARK, note)
        return note
    except Exception as exc:  # noqa: BLE001 -- the guard never breaks a build
        logger.warning("%s BUFSWAP-WAIT unreadable (%s: %s): the build goes on without the guard", MARK, type(exc).__name__, exc)
        return None


def bufswap_release(why: str = "") -> None:
    """The episode ended (every end path: ``formhp_pf2b_exec._line``): the executor may launch again. Idempotent, never raises."""
    try:
        bx = getattr(_ING.get("driver"), "_bufswap", None)
        if bx is not None and callable(getattr(bx, "hold_for_pf2b", None)):
            bx.hold_for_pf2b(False, why)
    except Exception:  # noqa: BLE001
        pass


#: formhp-pf2b-layerbound-1121 (27): the MoE block's dense modules a stage card needs beside its stage sites -- the router, the shared expert and its gate
MOE_DENSE_ATTRS = ("gate", "shared_expert", "shared_expert_gate")


def moe_dense_paths(model: Any, layers: Sequence[int]) -> List[str]:
    """Module paths of the MoE-side dense modules of ``layers`` in the HOST's tree (``<layer>.mlp.gate`` / ``.shared_expert`` / ``.shared_expert_gate``; only
    modules that exist and hold tensors). Device Z1B51, the first stage pass that reached a layer's MoE: "'NoneType' object is not callable" at
    ``mlp.gate(h)`` -- a Form B peer's block has neither router nor shared expert, and the stage sites (``skip_on_worker``) never named them. A model without
    a decoder-loop module (a test double) has none."""
    try:
        import torch

        from flliper.srt.formhp_pf2b_meta import find_layer_model

        lm = find_layer_model(model)
    except Exception:  # noqa: BLE001
        return []
    by_id = {id(m): n for n, m in model.named_modules()}
    out: List[str] = []
    for l in sorted({int(x) for x in layers}):
        if not (0 <= l < len(lm.layers)):
            continue
        mlp = getattr(lm.layers[l], "mlp", None)
        if mlp is None or getattr(mlp, "topk", None) is None:
            continue
        for a in MOE_DENSE_ATTRS:
            m = getattr(mlp, a, None)
            p = by_id.get(id(m)) if isinstance(m, torch.nn.Module) else None
            if p is not None and any(True for _ in m.parameters()):
                out.append(p)
    return out


def dense_need(model: Any, layers_by_card: Mapping[int, Sequence[int]], moe_dense: bool = True) -> Tuple[Dict[int, List[Tuple[str, int]]], Dict[str, Any]]:
    """``moe_dense`` False (formhp_pf2b_densefree: what the host may release for the episode) leaves the routers / shared experts out -- they stay on the 5090."""
    from flliper.srt import formhp_pf2b_episode as EP
    from flliper.srt.formhp_pf2b_shells import layer_of

    if not HOST_STAGE_SITES:
        raise X.XferRefused(f"{MARK}: no stage sites noted on the host (skip_on_worker records them at model construction)")
    sites = host_site_paths(model)
    if not sites:
        raise X.XferRefused(f"{MARK}: none of the {len(HOST_STAGE_SITES)} noted stage sites resolves to a module of the host's tree")
    need: Dict[int, List[Tuple[str, int]]] = {}
    srcs: Dict[str, Any] = {}
    for card, layers in layers_by_card.items():
        want = {int(x) for x in layers}
        paths = sorted(p for p in sites if layer_of(p) in want)
        if not paths:
            raise X.XferRefused(f"{MARK}: card {card}: no stage-site module in layers {sorted(want)[:6]}")
        if moe_dense:
            paths = paths + [p for p in moe_dense_paths(model, sorted(want)) if p not in paths]
        for p, tens in EP.collect_stage_weights(model, paths).items():
            for n, t in tens.items():
                k = f"{p}/{n}"
                srcs[k] = t
                need.setdefault(int(card), []).append((k, int(t.numel()) * int(t.element_size())))
    return need, srcs


def planned_rows_mib(plan: Any, model_runner: Any = None) -> Optional[float]:
    """pf5l3e-1113: the MiB of 5090 host rows the place swap of ``plan`` takes AT LEAST (:func:`rows_need_lower_bound` x the row size), read like :func:`build` does but WITHOUT building
    anything or raising: None when the ingredients are not there (the caller then asks the household in full)."""
    try:
        from flliper.srt import formhp_pf2b_lbpool as _LBP
        from flliper.srt import formhp_pf2b_program as P

        if _LBP.on():
            return 0.0     # formhp-pf2b-layerbound-1121: no expert moves to the 5090
        tp_world = int(_ING.get("tp_world", 3))
        by_card: Dict[int, List[int]] = {}
        for s in plan.stages:
            r = int(P.RANKS[s.card])
            if r == 0 or r >= tp_world:
                continue
            by_card.setdefault(r, []).extend(range(int(s.l0), int(s.l1)))
        if not by_card:
            return 0.0
        arenas = arenas_from_lanes(_need("lanes"), _need("live_map"), _need("tiers"), _need("seat_of"), sorted(by_card))
        need, _srcs = dense_need(_need("model"), by_card)
        rows, _dense, exp_b = rows_need_lower_bound(arenas, need)
        return float(rows) * float(exp_b) / float(1 << 20)
    except Exception:  # noqa: BLE001
        return None


def build(plan: Any, booking: Any, model_runner: Any, *, stream: bool = False) -> Optional[X.PlaceSwap]:
    """The registered builder: PlaceSwap of the episode (request_begin already armed with the dense sources), None when no stage card
    needs a dense move (every segment on the 5090)."""
    from flliper.srt import formhp_pf2b_lbpool as _LBP
    from flliper.srt import formhp_pf2b_program as P

    if _LBP.on():
        # formhp-pf2b-layerbound-1121: every stage card computes its block ALONE -- no expert moves to the 5090, no table changes. The swap object
        # only plans and writes at the ARM (formhp_pf2b_lbswap.LayerSwap.place); the executor's hold of the buffer-swap executor is the same as the place swap's.
        from flliper.srt import formhp_pf2b_lbswap as _LBS

        if any(int(P.RANKS[s.card]) != 0 and int(s.l1) > int(s.l0) for s in plan.stages):
            _bw = bufswap_hold(_ING.get("driver"))
            if _bw is not None:
                raise RowsPending(f"{MARK}: {_bw}")
        for k in ("lanes", "control", "live_map", "model", "host_blocks", "tiers", "seat_of"):
            _need(k)
        sw = _LBS.build(plan, booking, model_runner, _ING)
        if sw is not None:
            v100_st = dict(getattr(sw, "v100_stages", None) or {})
            if v100_st:
                # formhp-pf2b-v100stage-1124 (147): the dense weights of a V100 stage's layers travel as before -- the weight jobs of the
                # multi-sender form (v100_jobs: formhp_pf2b_v100w, the bulk lane; the executor's phase "v100w" starts them behind the ARM ack).
                # Its EXPERTS are the card's own business (it lands them itself at the ARM: formhp_pf2b_compute_1cat.lb_pool_routed).
                names = {int(r): str(c) for c, r in P.RANKS.items()}
                sw.v100_jobs = list(v100_jobs([(names[int(r)], int(ls[0]), int(ls[-1]) + 1) for r, ls in sorted(v100_st.items()) if ls]))
            logger.info("%s LAYERBOUND swap built: cards %s%s (nothing is written before the ARM; FLLIPER_FORMHP_PF2B_LAYERBOUND=0 = the multi-sender form)", MARK,
                        {c: (ls[0], ls[-1]) for c, ls in sorted(sw.by_card.items())},
                        f" + V100 stage(s) {({r: (ls[0], ls[-1]) for r, ls in sorted(v100_st.items())})} with {len(getattr(sw, 'v100_jobs', ()) or ())} "
                        "weight job(s) (their experts land on the card itself at the ARM)" if v100_st else "")
        return sw
    tp_world = int(_ING.get("tp_world", 3))
    by_card: Dict[int, List[int]] = {}
    v100: List[Tuple[str, int, int]] = []
    for s in plan.stages:
        r = int(P.RANKS[s.card])
        if r == 0:
            continue
        if r >= tp_world:
            v100.append((str(s.card), int(s.l0), int(s.l1)))
            continue
        by_card.setdefault(r, []).extend(range(int(s.l0), int(s.l1)))
    if by_card or v100:
        # formhp-pf2b-bufswap-1121: the executor's open loads target rows the tables still call free -- the build waits until they are gone (see bufswap_hold)
        _bw = bufswap_hold(_ING.get("driver"))
        if _bw is not None:
            raise RowsPending(f"{MARK}: {_bw}")
    jobs = v100_jobs(v100) if v100 else []
    if not by_card:
        return V100OnlySwap(jobs) if jobs else None
    lanes, live_map, control = _need("lanes"), _need("live_map"), _need("control")
    model = _need("model")
    tiers, seat_of = _need("tiers"), _need("seat_of")
    rows_of = _need("rows_of")
    host_tier = int(_ING.get("host_tier", 0))
    driver = _ING.get("driver")
    arenas = arenas_from_lanes(lanes, live_map, tiers, seat_of, sorted(by_card))
    L = int(np.asarray(live_map.host_tables()[0]).shape[0])
    heat = getattr(driver, "heat", None) if driver is not None else None
    heat = np.zeros((L, int(np.asarray(live_map.host_tables()[0]).shape[1])), np.float64) if heat is None else np.asarray(heat, np.float64)
    cap = 0
    g0 = getattr(booking, "grants", {}).get(0) if booking is not None else None
    if g0 is not None:
        cap = int(getattr(g0, "lend_slots", 0) or 0)
    free = host_free_rows(live_map, host_tier, rows_of, range(L), cap=cap)
    try:   # pf5l2-1113: the lattice geometry, once per swap build (the instrument that decides what a rows booking must do)
        _t, _s = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in live_map.host_tables()[:2])
        _used = {int(l): int((_t[l] == int(host_tier)).sum()) for l in range(L)}
        logger.info("%s", geometry_line(rows_geometry(_need("host_blocks"), _used, rows_of)))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the build
        pass
    free, n_kept, n_unmapped = filter_mapped_rows(free, _need("host_blocks"))        # pf5j-1113: only rows with memory behind them
    if n_unmapped:
        logger.info("%s HOSTROWS mapped: %d host row(s) kept, %d free in the map but UNMAPPED (lent to the chunk room) left out of the plan", MARK, n_kept, n_unmapped)
    free, n_unbounded = filter_bounded_rows(free, live_map)       # pf5l3j: rows above the map's own row bound are no rows for a cell
    if n_unbounded:
        logger.info("%s HOSTROWS bounded: %d free mapped row(s) lie at or above the map's row bound (ArenaRows.mapped_rows) and are left out of the plan; %d row(s) remain", MARK, n_unbounded, sum(len(v) for v in free.values()))
    need, srcs = dense_need(model, by_card)
    port = _ING.get("cpu_port") if _ING.get("cpu_port") is not None else (KvCpuPort.from_installed(driver) if stream_on() else None)
    # pf5k-1113: refuse BEFORE the plan when the mapped rows cannot hold what the stages must move out -- pf5l3h-1114: unless the overflow can be STREAMED (then it is the plan's overflow)
    check_rows_need(arenas, need, free, int(n_unmapped) + int(n_unbounded), can_stream=port is not None, stream_now=bool(stream))   # pf5l3j2 (A4): the rows above the map's bound are lent to the room too -- named in the count
    xplan = X.plan_xfer(arenas, heat, need, free, host_tier=host_tier, cpu_rows_base=(port.bases(range(L)) if port is not None else None),
                        cpu_rows_free=(port.free_rows(range(L)) if port is not None else None))
    if xplan.to_cpu:
        _r0 = rss_mib()
        port.reserve(xplan.cpu_rows)
        logger.info("%s STREAM-RESERVE rows=%d (reused=%d new=%d) host_rss_mib=%.0f", MARK, sum(len(r) for r in xplan.cpu_rows.values()),
                    sum(1 for l, rs in xplan.cpu_rows.items() for r in rs if (l, r) in port.free_rows_taken), sum(1 for l, rs in xplan.cpu_rows.items() for r in rs if (l, r) not in port.free_rows_taken), _r0)
    ops = X.DeviceXferOps(lanes=lanes, control=control, live_map=live_map, seat_of={int(r): int(seat_of[r]) for r in by_card},
                          host_blocks=_need("host_blocks"), scratch_rows=xplan.scratch_rows, at_boundary=lambda: True,
                          cascade_idle=(lambda: driver is None or getattr(driver, "state", None) == getattr(driver, "IDLE", None)),
                          release=_ING.get("release"), plan=xplan, arenas=arenas, driver=driver, rows_api=_ING.get("rows_api"), cpu_port=port)
    sw = X.PlaceSwap(xplan, ops)
    sw.v100_jobs = jobs
    sw.hold_cb = _swap_hold_cb(sw)
    sw.request_begin(srcs)
    logger.info("%s %s heat=%s host_row_cap=%s", MARK, X.xfer_line(xplan), "cascade" if getattr(driver, "heat", None) is not None
                else "none(uniform)", cap or "-")
    return sw


def _swap_hold_cb(sw: Any) -> Callable[[bool], None]:
    """pf5l3i (review (a)): the household's hold while this swap holds experts on 5090 rows without a rows booking behind them (formhp_vram_haus.pf2b_swap_hold)"""
    def cb(on: bool, floors: Any = None) -> None:
        from flliper.srt import formhp_vram_haus as _vh

        _vh.BOSS.pf2b_swap_hold(id(sw), bool(on), floors)
    return cb


def v100_jobs(segments: Sequence[Tuple[str, int, int]]) -> List[Any]:
    """F6: one weights job per V100 SEGMENT (card, l0, l1) over the 5090's own decoder layers; a missing table entry refuses by name."""
    from flliper.srt import formhp_pf2b_v100w as VW
    from flliper.srt.formhp_pf2b_meta import find_layer_model

    model = _need("model")
    try:
        layers = find_layer_model(model).layers
    except Exception as exc:  # noqa: BLE001
        raise X.XferRefused(f"{MARK}: V100 weights: {exc}") from exc
    table, src = VW.load_table()
    out = []
    for card, l0, l1 in segments:
        job = VW.build_job(card, layers, l0, l1, table=table, table_source=src)
        if job.missing:
            raise X.XferRefused(f"{MARK}: V100 {card} [{l0},{l1}): {len(job.missing)} weight(s) not writable fp16 (first: {job.missing[0]})")
        out.append(job)
    return out


class V100OnlySwap:
    """A plan whose only non-host stages are V100s: nothing moves in the arenas (``ready`` at once); it carries the weights jobs."""

    def __init__(self, jobs: Sequence[Any]):
        self.v100_jobs = list(jobs)
        self.state = "active"
        self.plan = None

    @property
    def ready(self) -> bool:
        return self.state == "active"

    def step(self) -> bool:
        return self.state != "idle"

    def request_end(self) -> None:
        self.state = "idle"


def bulk_lane_bytes() -> int:
    """S5a: the bytes of ONE bulk lane in a V100 owner's region (the ``bulk`` part holds one lane per V100 SEGMENT of the episode): the lane's
    header + two framed slots of ``formhp_pf2b_v100w.BULK_CHUNK`` (``lane(j) = bulk.offset + j x lane``) -- the size ``start_v100_jobs`` views."""
    from flliper.srt import formhp_pf2b_v100w as VW

    slot = -(-VW_framed(VW.BULK_CHUNK) // 64) * 64
    return 64 + 2 * slot


def start_v100_jobs(swap: Any, bw: Any, episode: int, li_of: Mapping[str, int], *, stream: Any = None) -> int:
    """After the V100s acked ARM: attach each job's bulk sender (the lane = the job's slice of the V100 owner's ``bulk`` part, viewed through the
    mapping the host holds of that region like any other part: ``bw.view(Route("bulk", host, v100 rank, ..., j x lane, lane))``; the host's credit
    words in its credit region at block BULK_BAND + li) and queue every chunk. -> chunks queued. A V100 without a ``bulk`` part raises by name (exec:
    the episode ends named). S5a: no provider, no ``externals``."""
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt import formhp_pf2b_epreg as EPR
    from flliper.srt import formhp_pf2b_order as OR
    from flliper.srt import formhp_pf2b_v100w as VW
    from flliper.srt.formhp_pf2b_regions import Route

    n = 0
    lane_n = bulk_lane_bytes()
    slot = (lane_n - 64) // 2
    seen: Dict[str, int] = {}
    for job in list(getattr(swap, "v100_jobs", ()) or ()):
        rank = int(OR.RANKS[job.card])
        j = seen.get(job.card, 0)
        seen[job.card] = j + 1
        try:
            lane = bw.view(Route("bulk", 0, rank, EPR.BULK_REGION, j * lane_n, lane_n), "src")
        except (KeyError, ValueError) as exc:
            raise X.XferRefused(f"{MARK}: no bulk part for {job.card} segment {j} in its region ({type(exc).__name__}: {str(exc)[:100]}): "
                                "the plan's layout carries one lane per V100 segment (formhp_pf2b_epreg.layout bulk_bytes)") from exc
        li = int(li_of[job.card])
        job.sender = VW.BulkSender(lane, slot, bw.own("credit"), BT.bulk_credit_offset(li), episode=int(episode), stream=stream)
        n += job.run()
        logger.info("%s", job.line(int(episode)))
    return n


def VW_framed(n: int) -> int:
    from flliper.srt.formhp_pf2b_frame import framed_bytes

    return int(framed_bytes(int(n)))


def register_from_construct(*, lanes: Any, control: Any, live_map: Any, driver: Any, model: Any, moe_blocks: Sequence[Tuple[int, Any]],
                            tp_world: int, host_blocks: Optional[Mapping[int, Any]] = None) -> str:
    """formhp_construct (host, after the runtime is installed): the ingredients + the builder. -> '' or why the builder will refuse (named,
    never raises). ``host_blocks`` = {layer ordinal: MarlinExpertBlock} of the host tier (the lanes' read / write runs take them)."""
    try:
        from flliper.srt import formhp_pf2b_exec as EX
        from flliper.srt.formhp_placement import TIER_HOST, peer_tier

        blocks = {i: m for i, (_lid, m) in enumerate(moe_blocks)}

        def rows_of(l: int) -> int:
            ex = getattr(blocks.get(int(l)), "experts", None)
            for _n, t in (ex.named_parameters() if ex is not None else ()):
                if t.dim() > 0:
                    return int(t.shape[0])
            return 0

        peers = range(1, int(tp_world))
        register_ingredients(lanes=lanes, control=control, live_map=live_map, driver=driver, model=model, rows_of=rows_of,
                             tiers={r: peer_tier(r - 1) for r in peers}, seat_of={r: r - 1 for r in peers}, tp_world=int(tp_world),
                             host_tier=TIER_HOST, host_blocks=dict(host_blocks) if host_blocks else None)
        missing = [k for k in ("lanes", "control", "live_map", "model", "host_blocks") if _ING.get(k) is None]
        why = f"ingredient(s) {missing} missing: every episode with a 3080 segment refuses by name" if missing else ""
        EX.register_swap_builder(build)
        try:
            # formhp-pf2b-bootcut-1202 (471): the HOST derives the boot's layer-bound cut HERE, at the boot -- not at its first episode. Z1E93
            # (7cf29133c1) 02.12.: the members had derived ("TP3 / TP4 ... LB-CUT derived"), the host did it inside the first episode's
            # cut (" TP0 ... LB-CUT derived"), on the scheduler thread, between the plan and the LEND.
            # CORRECTED (472): this is NOT why that episode ran over three cards -- (471)'s message said so and was wrong. The plan
            # already carried "v100_qsa=None", one second BEFORE the derivation, and Z1E91 (no derivation in the image, hand-set chain g25zr38ks)
            # shows the same line. The cause and its fix: formhp_pf2b_qsa.FACTS_REFRESH_ENV.
            from flliper.srt import formhp_pf2b_bootspec as _bs471

            _t471 = __import__("time").perf_counter()
            _cut471, _why471 = _bs471.lb_cut()
            logger.info("%s the boot's layer-bound cut on the host: %s in %.0f ms (derived at the boot, not at the first episode; formhp-pf2b-bootcut-1202)",
                        MARK, "derived" if _cut471 is not None else f"none ({_why471})", (__import__("time").perf_counter() - _t471) * 1e3)
        except Exception as exc:  # noqa: BLE001 -- the first cut derives it then, as before
            logger.warning("%s the boot's layer-bound cut not derived at the boot: %s: %s", MARK, type(exc).__name__, exc)
        try:   # formhp-densefree-1110: the executor releases the 5090's dense copies per episode when the saver has the span map (installs the planner's capability report too)
            from flliper.srt import formhp_pf2b_densefree as DF

            DF.install()
        except Exception as exc:  # noqa: BLE001 -- the 5090 then keeps its copies (credit 0, named)
            logger.warning("%s dense release not installed: %s: %s", MARK, type(exc).__name__, exc)
        logger.info("%s registered%s", MARK, f" ({why})" if why else "")
        return why
    except Exception as exc:  # noqa: BLE001 -- PF2b then refuses 'no place-swap builder', named
        logger.warning("%s not registered: %s: %s", MARK, type(exc).__name__, exc)
        return f"{type(exc).__name__}: {exc}"
