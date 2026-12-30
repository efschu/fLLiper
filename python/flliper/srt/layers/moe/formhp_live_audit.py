# SPDX-License-Identifier: Apache-2.0
"""formhp-e1fix-1103 N2 (review e1fix v3; boot 230bf 03.11.): the LIVE expert homes against host storage, bit-exact.

Why: a live slot that holds wrong bytes is invisible to every gate that compares a copy with its own source. 230bf: the expert
(47, 296) sat in a peer1 slot with non-finite global scales from job 1199's commit until the server was stopped (22:36),
the cascade itself disabled -- greedy decode emitted ``elif n == !1:``. A finite garbage word would not even trip the
NaN guard. The only independent reference is host storage: the packed CPU-tier store (``formhp_cpu_store``, crc32 per record), the
same record the room RAM copy and the live-corrupt rescue read.

What: a SAMPLE of live homes per tier -- the 5090 slots (``host``), each 3080 (``peer1`` / ``peer2``) and the CPU rows (``cpu``) --
re-landed into scratch rows exactly as the cascade lands a slot into a CPU row (``ExpertLayoutMover.slots_into_rows``, not deferred;
a 3080 slot read over the direct lanes first, ``read_fields``), compared bit-exact (gu, down, sg / su / sd) with the store record of
the same expert (``RowSource.reference``). Without a store (``FLLIPER_FORMHP_CPU_STORE_DIR=off``) an NVFP4 expert is held against the checkpoint's, repacked as the store's records are, a quarter as
often (:data:`CKPT_SLOWER`), and what differs is named only. An EXL3 expert is the checkpoint's own bytes in every home and is held against the file itself
(:class:`FileRows`), whether a storage was opened or not; an MXFP4 one is, too, its bytes brought into the cards' order on the processor (:class:`CardRows`). What the audit goes by and how long a round through all of them takes, or why
it does not run, stands in the log once (:func:`_say`). A non-finite scale on the way is a finding as well.
Once at the first idle boundary after the boot (``FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N`` per tier, 16) and then every
``FLLIPER_FORMHP_LIVE_AUDIT_S`` (30 s) ``FLLIPER_FORMHP_LIVE_AUDIT_N`` per tier (2). Lines: ``FORMHP-LIVE-AUDIT`` per audit, an ERROR
line per finding, FEATURE-EFFECT ``live-slot-audit`` (checked / differ per tier; target 0 findings, physics 0).

Where it runs (closed budget): the picks are made on the scheduler thread at a round boundary (a few dict / array reads), the
comparison on the audit's OWN thread with its own CUDA stream. It starts only while the cascade is idle (no job staged / in flight)
or disabled, and the cascade does not plan a new job while it runs (``skips['audit_busy']``) -- the audit never shares the mover /
lanes with a staging, and no commit can recycle a sampled home. Anything else that edits the live map meanwhile (a KV-elastic grow)
bumps the map's version: the audit's results are then discarded (``map_moved``). Measured per audit: ``audit_ms`` (its thread) and the
cascade's planning delay = the same.

ONE HOME AT A TIME (qwen-1224). An audit of 48 homes read for 475 to 998 ms in one go, every ten seconds: the exchange planned nothing meanwhile, and the thread sat on the
scheduler's core (11 of 40 slow prompt passes lay beside one). Now the audit's thread takes the next home of a round through all of them (``_next_home``) and reads its bytes from host storage, which needs
nobody to stand; at a round boundary with the exchange idle the scheduler says go if the expert still lives there, the exchange stands while the ONE slot is read, and the comparison is made behind it. A map
that moves costs one home. The exchange stands a tenth of the time at the most (:data:`SLICE_SHARE`). How many homes an audit takes follows from how often each is to be looked at: every live expert of
the 5090 once in 30 minutes, every other one in two hours (``FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN``), at least ``_N`` a tier. A home whose bytes are wrong is looked at again at once -- the second time it
is confirmed, and the rescue takes it at the next boundary --, and behind it whoever came with the same exchange and whoever lives in its layer on the same card (:meth:`LiveAudit._suspects`).
``FLLIPER_FORMHP_LIVE_AUDIT_SLICE=0``: in one go, as before. The core: a thread the
scheduler starts leaves its core before its first line (``FLLIPER_FORMHP_SCHED_CORE_LEAVE``, formhp_sched_core), this one like every other.

ITS OWN ROOM (qwen-1229). A look took its buffers from the allocator on the audit's own stream, where nobody's cached blocks fit: a new segment of 20 MiB from the driver, which nobody had booked, given back with the next trim of
the cache. On a full card it was refused, and the look did not take place. Now the thread has one segment of its own, taken once and booked (:class:`Room`). A look that is refused all the same is counted and said, and its home comes
again.

A finding is named (tier, layer, expert, home, what differs) and NOT pinned by the quarantine (that would keep a corrupt expert
where it is); the rescue of an audit finding (re-home from host storage, as the live-corrupt rescue does) is the next step.

Switch: ``FLLIPER_FORMHP_LIVE_AUDIT`` (default ON, rule 14.10.).
"""

from __future__ import annotations

import contextlib
import logging
import os
import random
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-LIVE-AUDIT"
FE_NAME = "live-slot-audit"
TIERS = (("host", 0), ("peer1", 1), ("peer2", 2), ("cpu", 3))


def rows_foreign() -> bool:
    """formhp-auditrows-1126 (278): do rows of the tier map carry another expert than the map names right now (a layer-bound PF2b episode
    between its placement's begin and its put-back's end, formhp_pf2b_lbswap.rows_foreign)? False where that module was never loaded."""
    import sys  # noqa: PLC0415

    m = sys.modules.get("flliper.srt.formhp_pf2b_lbswap")
    try:
        return bool(m is not None and m.rows_foreign())
    except Exception:  # noqa: BLE001
        return False


def placements_begun() -> int:
    import sys  # noqa: PLC0415

    m = sys.modules.get("flliper.srt.formhp_pf2b_lbswap")
    try:
        return int(m.placements_begun()) if m is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def tiers_of(drv: Any) -> Tuple[Tuple[str, int], ...]:
    """formhp-v100-1106: the tiers this audit reads -- host, every SWAPPING partner (its slots are Marlin rows the mailbox BAR reads;
    a static partner such as the V100 keeps its own format and is not audited here), cpu. The v2 driver: ``TIERS``."""
    try:
        from flliper.srt.formhp_placement import tier_name
        from flliper.srt.layers.moe.formhp_swap_cascade import _peer_tiers_obj

        peers = tuple(_peer_tiers_obj(drv))
    except Exception:  # noqa: BLE001 -- a stub driver
        return TIERS
    if peers == (1, 2):
        return TIERS
    return (("host", 0),) + tuple((tier_name(t), int(t)) for t in peers) + (("cpu", 3),)


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_LIVE_AUDIT", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def period_s() -> float:
    return max(1.0, _env_f("FLLIPER_FORMHP_LIVE_AUDIT_S", 30.0))


def n_per_tier(boot: bool) -> int:
    return max(1, int(_env_f("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N" if boot else "FLLIPER_FORMHP_LIVE_AUDIT_N", 16 if boot else 2)))


def ask(drv: Any, cells: Any, why: str) -> None:
    """Whoever lives in these (tier, layer) is looked at next, before the rounds through all homes go on, and without waiting for the next audit's turn. Asked twice, looked at twice."""
    if on():
        asked = drv.__dict__.setdefault("_audit_asked", [])
        asked += [(int(t), int(l), str(why)) for t, l in cells]


def in_slices() -> bool:
    """``FLLIPER_FORMHP_LIVE_AUDIT_SLICE`` (1): the audit takes one home at a time; 0 = the whole audit in one go, as before."""
    return str(os.environ.get("FLLIPER_FORMHP_LIVE_AUDIT_SLICE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


#: the share of the time the exchange may stand for an open audit; and how many homes in a row may fall to a map that moves before the audit is given up
SLICE_SHARE = 0.1
SLICE_LOST = 16


def sweep_min(tier: int) -> float:
    """``FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN`` ("30,120"): in how many minutes every live expert of the 5090 / of any other tier has been looked at once; 0 = no such aim (``_N`` a tier alone)."""
    parts = str(os.environ.get("FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN", "") or "30,120").split(",")
    try:
        return max(0.0, float(parts[0] if int(tier) == 0 else parts[-1]))
    except ValueError:
        return 30.0 if int(tier) == 0 else 120.0


#: an expert repacked from the checkpoint takes this audit's thread 8 to 32 ms, one of the store 2: its rounds through the tiers take this many times as long
CKPT_SLOWER = 4


MIB = 1 << 20
#: just over a MiB: the smallest block that lies in one of the allocator's segments for large blocks
KEEP = MIB + 512


def look_segments(expert_bytes: int, copies: int) -> Tuple[int, int]:
    """(MiB of the segment for blocks above a MiB, segments of 2 MiB for those below) that hold what one look has on the card at once: ``copies`` times an expert's four fields. The codes of the first matrix are two thirds of it at the
    most, those of the second one a third, their scales a twelfth and half of that; what may fall on either side of the MiB counts on both. The large one is made of whole 20 MiB: in so many the allocator takes them of the driver where its
    segments grow (expandable_segments, on after the boot), and one of 20 it makes for anything below 10 where they do not."""
    large, small = 0, []
    for share in (2 / 3, 1 / 3, 1 / 12, 1 / 24):
        n = int(share * int(expert_bytes)) + 512
        large += copies * n if n > MIB else 0
        small += [min(n, MIB)] * copies if 0.85 * n <= MIB else []
    bins: List[int] = []
    for n in sorted(small, reverse=True):
        at = next((i for i, used in enumerate(bins) if used + n <= 2 * MIB - 512), None)
        if at is None:
            bins.append(n)
        else:
            bins[at] += n
    return -(-(large + KEEP + MIB) // (20 * MIB)) * 20, len(bins) + 1


def _storage_comes() -> bool:
    """Does this boot open a storage of packed experts? (The room's copy does, which comes with the elastic K/V.)"""
    from flliper.srt.formhp_kv_elastic import armed  # noqa: PLC0415
    from flliper.srt.formhp_room_copy import room_ram_copy_on  # noqa: PLC0415

    return bool(armed() and room_ram_copy_on())


def look_mib() -> Tuple[int, int]:
    """.. for this boot's experts. Who holds a slot against the file has a partner's as it came over; the others gather the fields out of a slot besides, and make the bytes of the CPU rows of them."""
    from flliper.srt.formhp_plan import expert_layer_bytes  # noqa: PLC0415

    kind = _file_kind()
    return look_segments(expert_layer_bytes(), 1 if kind is FileRows or (kind is not None and not _storage_comes()) else 3)


def booked_mib() -> int:
    """What the plan books (formhp_plan.live_audit_mib). 0 = nobody will look: switched off, or there is nothing that the live experts could be held against, neither the file nor a storage."""
    if not on() or not (_file_kind() is not None or _storage_comes()):
        return 0
    large, small = look_mib()
    return large + 2 * small


def _bytes_on(dev: Any, n: int) -> torch.Tensor:
    return torch.empty(int(n), dtype=torch.uint8, device=dev)


class Room:
    """The audit's bytes on the card, on its stream. A block that is never freed lies in every one of its segments, so no trim of the cache takes them. Between two looks the rest is taken as well: nobody counts it as free."""

    def __init__(self, dev: Any, large: int, small: int):
        self.dev, size = dev, int(large) * MIB
        self.mib = int(large) + 2 * int(small)
        for _ in range(3):                                                      # (a trim on another thread may take the segment back before the block lies in it)
            whole = _bytes_on(dev, size)
            at = whole.data_ptr()
            del whole
            first = _bytes_on(dev, KEEP)
            if at <= first.data_ptr() < at + size:
                break
        self.sizes = [size - KEEP] + [MIB, MIB - 512] * int(small)
        self.stay, self.rest = [first], [_bytes_on(dev, self.sizes[0])]
        for _ in range(int(small)):                                             # one segment after the other: each is full before the next one is asked for
            self.stay.append(_bytes_on(dev, 512))
            self.rest += [_bytes_on(dev, MIB), _bytes_on(dev, MIB - 512)]

    def give(self) -> None:
        self.rest.clear()

    def take(self) -> None:
        self.rest += [_bytes_on(self.dev, n) for n in self.sizes]


def homes_an_audit(tier: int, homes: int, boot: bool, slower: int = 1) -> int:
    """How many homes of ``tier`` one audit takes, of ``homes`` live ones."""
    m = sweep_min(tier) * slower
    return min(int(homes), max(n_per_tier(boot), -int(-(int(homes) * period_s()) // (60.0 * m)) if m > 0 else 0))


def scan_cpu_without_row(tt: Any) -> List[Tuple[int, int]]:
    """formhp-gs0c-1110 state invariant: ``[(layer, expert)]`` of the experts the map puts on the CPU tier WITHOUT a CPU row (``cpu_row < 0``) --
    7xc4d: (47, 200), whose "bytes" were the last (unwritten) reserve row. Named at once (ERROR with the first ones), counted
    (``cpu_without_row`` of the audit); the writer that made it is named by ``formhp_control.check_cpu_rows`` at the cell door."""
    tier_of, row = np.asarray(tt.tier_of), np.asarray(tt.cpu_row)
    ls, es = np.nonzero((tier_of == 3) & (row < 0))
    out = [(int(l), int(e)) for l, e in zip(ls.tolist(), es.tolist())]
    if out:
        logger.error("%s INVARIANT TIER_CPU without cpu_row: %d expert(s), first %s (a CPU expert with no row computes from no bytes; "
                     "the cell door FORMHP-CPU-ROW names the writer)", MARK, len(out), out[:8])
    return out


def live_form(x: float) -> float:
    """formhp-auditfix-1104: a host-storage scale (the exact fp32 of the checkpoint) as a card landing leaves it -- the processed bf16
    global scale (``global_scale_f32_to_marlin``) read back to fp32 (``global_scale_marlin_to_f32``). A 5090 / 3080 slot without an
    exact sidecar, and a CPU row landed from a card, carry exactly this value."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: PLC0415

    t = torch.tensor([float(x)], dtype=torch.float32)
    return float(nl.global_scale_marlin_to_f32(nl.global_scale_f32_to_marlin(t))[0])


def scales_match(live: Tuple[float, ...], store: Tuple[float, ...]) -> bool:
    """formhp-auditfix-1104 (230bh 04.11.: every sampled home a FINDING, ``bytes_equal=True scales=(0.000193595886..)
    store=(0.000193277999..)``): a live scale equals its store scale EXACTLY (an exact sidecar, a row built from the store) or in the
    LIVE FORMAT (the bf16 path of a card landing). Bit-exact either way; anything else differs."""
    if len(live) != len(store):
        return False
    for a, b in zip(live, store):
        a, b = float(a), float(b)
        if a == b:
            continue
        if not (np.isfinite(a) and np.isfinite(b)) or a != live_form(b):
            return False
    return True


def _fe():
    try:
        from flliper.srt import feature_effect as fe  # noqa: PLC0415

        if FE_NAME not in fe._FEATURES:
            fe.register(FE_NAME, "findings_per_audit", 0.0, 0.0,
                        cost="audit_thread:audit_ms_per_period;scheduler_thread:picks_us;cascade_planning_paused:audit_ms",
                        lower_is_better=True, physics_src="0_(every_live_home_equals_host_storage)", verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _counter_tiers(f: Any) -> List[str]:
    """formhp-v100-1106: the v2 tier names, then every further partner whose counters the audit wrote."""
    base = [t for t, _ in TIERS]
    extra = sorted({k[: -len("_checked")] for k in getattr(f, "counters", {}) if k.endswith("_checked")} - set(base))
    return base[:3] + extra + base[3:]


def _verdict(f: Any, win_s: float):
    def last(k: str) -> float:
        v = f.samples.get(k, [])
        return float(v[-1]) if v else 0.0

    tot = sum(f.samples.get("metric", []))
    extra = " ".join(f"{t}_checked={int(f.counters.get(t + '_checked', 0))} {t}_differ={int(f.counters.get(t + '_differ', 0))}"
                     for t in _counter_tiers(f))
    short = int(f.counters.get("no_room", 0))
    extra += f" audit_ms={last('audit_ms'):.1f} map_moved={int(f.counters.get('map_moved', 0))} no_room={short}"
    if tot > 0:
        return "HARM", f"{int(tot)} live home(s) differ from host storage", extra
    if short:
        return "IMPL_GAP", f"{short} look(s) did not take place: no room on the card", extra
    return "OK", "every sampled live home equals host storage", extra


#: the forms whose rows are the checkpoint's bytes wherever they lie
FILE_FORMS = ("exl3", "gguf")


class FileRows:
    """Host storage of such a form (:data:`FILE_FORMS`): an expert straight out of the file, field by field. Nothing is repacked, so nothing is rounded, and a card's row
    is compared as it is. (A V100 looks at its own rows the same way: ``formhp_v100_bytes``.)"""
    store = None
    #: 8 to 11 MB out of the file take about as long as a record of the store
    slower = 1
    what, static = "the checkpoint's file", "each looks at its own: FORMHP-V100-BYTES"

    def __init__(self, model_dir: str):
        self.dir = str(model_dir)
        self.file: Any = None                                                   # (its tensors' places, where they are read once)

    def rows(self, l: int, e: int, hidden: int, inter: int, ram: bool = False) -> Dict[str, torch.Tensor]:
        """What the home of expert (l, e) has to hold, field by field. ``ram``: a row in RAM (here the same bytes)."""
        from flliper.srt import formhp_expert_format as _ef  # noqa: PLC0415

        if _ef.current().name == "gguf":
            from flliper.srt.layers.moe.formhp_rows_check import File  # noqa: PLC0415

            self.file = self.file or File(self.dir)
            return {f: t.clone() for f, t in self.file.fields(int(l), int(e)).items()}
        from flliper.srt.layers.moe.formhp_v100_experts_exl3 import expert_record  # noqa: PLC0415

        return expert_record(self.dir, int(l), int(e), int(hidden), int(inter))

    def of_ram(self, l: int, blk: Any, row: Any) -> Dict[str, torch.Tensor]:
        """What the row in RAM holds, in the same fields."""
        from flliper.srt.expfmt.kernel_impl.exl3_rows import fields_of_rows  # noqa: PLC0415
        from flliper.srt.layers.moe.formhp_rows_check import ram_fields  # noqa: PLC0415

        if not hasattr(row, "k13"):
            return ram_fields(l, row)
        return {f: x[0] for f, x in fields_of_rows(row.gu.reshape(1, -1), row.down.reshape(1, -1), blk.hidden, blk.inter, row.k13, row.k2, views=True).items()}


class CardRows(FileRows):
    """Host storage of a form whose bytes the loading only brings into the cards' order and rounds nowhere (MXFP4: ``marlin_grouped.card_order``): an expert out of the file, brought into that order on the processor. The loading does
    that with a kernel of the card, this without one, so an expert that was wrong from the first round on is found as well. A row in RAM is the record's own form."""
    #: 20 ms of a processor for one expert
    slower = CKPT_SLOWER
    what, static = "the checkpoint's file, its bytes brought into the cards' order on the processor", "a format of their own"

    def rows(self, l: int, e: int, hidden: int, inter: int, ram: bool = False) -> Dict[str, torch.Tensor]:
        from flliper.srt.expfmt.kernel_impl import grouped_cpu, marlin_grouped  # noqa: PLC0415
        from flliper.srt.layers.moe.formhp_cpu_store import ThreadShardSource  # noqa: PLC0415

        self.file = self.file or ThreadShardSource(self.dir)                    # (the list of all tensors is read here: on the audit's thread)
        d, x = self.file.fmt.descriptor, self.file.native_expert(int(l), int(e))
        if not ram:
            return marlin_grouped.card_bytes(d, x.gate, x.up, x.down)
        r = grouped_cpu.cpu_rows(d, x.gate, x.up, x.down)
        return {"gu": r.gu, "down": r.down}

    def of_ram(self, l: int, blk: Any, row: Any) -> Dict[str, torch.Tensor]:
        return {"gu": row.gu, "down": row.down}


def _file_kind() -> Any:
    """The source for a boot whose experts hold the checkpoint's bytes in every home, as they are (:data:`FILE_FORMS`) or in the cards' order: it needs nobody to open a storage. None = this boot's do not."""
    from flliper.srt import formhp_expert_format as _ef  # noqa: PLC0415

    fmt = _ef.current()
    name = str(getattr(fmt, "name", ""))
    if name == "grouped":
        from flliper.srt.expfmt.kernel_impl.marlin_grouped import card_order  # noqa: PLC0415

        return CardRows if card_order(fmt.descriptor) else None
    return FileRows if name in FILE_FORMS else None


def file_rows() -> Tuple[Optional[FileRows], str]:
    """(the source of such a server, "") or (None, why not)."""
    kind = _file_kind()
    if kind is None:
        return None, ""
    from flliper.srt.runtime_context import get_server_args  # noqa: PLC0415

    d = str(getattr(get_server_args(), "model_path", "") or "")
    return (kind(d), "") if os.path.isdir(d) else (None, f"the model {d!r} is no directory of this machine, its experts' bytes are nowhere to be read")


class LiveAudit:
    """One per cascade driver (``CascadeSwapDriver._live_audit``)."""

    def __init__(self, drv: Any, source: Any, seed: int = 0):
        self.drv, self.src = drv, source
        self.rng = random.Random(seed)
        self.busy = False
        self.t_last: Optional[float] = None
        self.audits = 0
        self.last: Dict[str, Any] = {}
        self._thread: Optional[threading.Thread] = None
        self._stream = None
        self.seen: Dict[Tuple[int, int, int, int], int] = {}   # v5b (6): findings per home (confirmed at the second)
        self.open: Optional[Dict[str, Any]] = None             # qwen-1224: the audit that takes one home at a time
        self._work: Any = None                                 # .. its thread's queue
        self.round: Dict[int, List[int]] = {}                  # .. the homes of a tier nobody has looked at in this round
        self.round_of: Dict[int, int] = {}                     # .. how many the round began with
        self.round_at: Dict[int, float] = {}                   # .. and when
        self._room: Optional[Room] = None
        self.no_room = 0                                       # looks that did not take place because the card had no room for them
        self.beyond = self._own_looks = 0                      # MiB a look took beyond the room, looks in it

    def from_ckpt(self) -> bool:
        """The bytes it holds the live experts against are the checkpoint's: there is no store."""
        return getattr(self.src, "store", self) is None

    def slower(self) -> int:
        return int(getattr(self.src, "slower", CKPT_SLOWER)) if self.from_ckpt() else 1

    def tiers(self) -> Tuple[Tuple[str, int], ...]:
        """The tiers whose homes this audit can read."""
        return tuple(x for x in tiers_of(self.drv) if self.reads(x[1]))

    def reads(self, t: int) -> bool:
        if t in (0, 3) or not isinstance(self.src, FileRows):
            return True
        from flliper.srt.formhp_placement import peer_seat  # noqa: PLC0415

        paths = getattr(getattr(getattr(self.drv, "mailbox", None), "bar", None), "paths", None)
        return paths is not None and paths.ok(-1, int(peer_seat(t)))            # (nobody reads a V100: it looks at its rows itself)

    # -- scheduler thread ----------------------------------------------------------------------------------------------
    def due(self, now: float) -> bool:
        if self.busy or not on() or self.src is None:
            return False
        o = self.__dict__.get("open")
        if o is not None:
            if now < o["next"]:
                return False
        elif self.t_last is not None and now - self.t_last < period_s() and not self.drv.__dict__.get("_audit_asked"):
            return False
        d = self.drv
        if getattr(d, "disabled", None) is None and getattr(d, "state", None) != getattr(d, "IDLE", "idle"):
            return False
        done = getattr(d, "_done", None)
        if done is not None and not done.is_set():
            return False
        up = getattr(d, "_up_idle", None)
        return not (callable(up) and not up())

    def picks(self, n: int) -> List[Tuple[str, int, int, int, int]]:
        """(tier name, tier, layer, expert, home) -- ``n`` random live homes per tier out of the executor's host tables."""
        tt = self.drv.executor.tables
        tier_of = np.asarray(tt.tier_of)
        out = [(name, t, l, e, self._home(t, l, e)) for name, t, l, e in self._asked_for()]
        self.cpu_without_row = scan_cpu_without_row(tt)   # formhp-gs0c-1110: the state invariant, the whole mirror (48 x 512), every audit
        for name, t in self.tiers():
            ls, es = np.nonzero(tier_of == t)
            if ls.size == 0:
                continue
            for i in self.rng.sample(range(int(ls.size)), min(n, int(ls.size))):
                l, e = int(ls[i]), int(es[i])
                home = int(np.asarray(tt.cpu_row)[l, e]) if t == 3 else int(np.asarray(tt.slot_of)[l, e])
                out.append((name, t, l, e, home))
        return out

    def maybe_start(self, now: Optional[float] = None, background: bool = True) -> bool:
        now = time.monotonic() if now is None else now
        if not self.due(now):
            return False
        if rows_foreign():
            # formhp-auditrows-1126 (278): a layer-bound episode holds rows that carry another expert than the map names -- no audit until
            # its put-back (asked again at the next boundary; the interval is not spent)
            self.rows_out_waits = int(getattr(self, "rows_out_waits", 0)) + 1
            return False
        if background and (self.__dict__.get("open") is not None or in_slices()):
            return self._go(now)
        picks = self.picks(n_per_tier(boot=self.audits == 0))
        if not picks:
            self.t_last = now
            return False
        version = int(getattr(getattr(self.drv, "live_map", None), "version", 0))
        self.busy = True
        self.drv._audit_busy = True
        self.t_last = now
        if not background:
            self._run(picks, version)
            return True
        self._thread = threading.Thread(target=self._run, args=(picks, version), name="formhp-live-audit", daemon=True)
        self._thread.start()
        return True

    def _go(self, now: float) -> bool:
        """qwen-1224, the scheduler's part, at a round boundary with the exchange idle: an audit is opened, or the home whose bytes the audit's thread has fetched is read NOW. -> does the exchange stand?"""
        o, tt = self.open, self.drv.executor.tables
        if o is None:
            self.cpu_without_row = scan_cpu_without_row(tt)
            tier_of, boot = np.asarray(tt.tier_of), self.audits == 0
            o = {"left": [], "got": None, "slices": 0, "longest": 0.0, "lost": 0, "next": 0.0, "ready": None, "first": [], "asked": set()}
            for name, t in self.tiers():
                n = homes_an_audit(t, int((tier_of == t).sum()), boot, self.slower())
                if n:
                    o["left"].append([name, t, n])
            self.t_last = now
            if not o["left"]:
                return False
            self.open = o
            if self._work is None:
                import queue

                self._work = queue.SimpleQueue()
                self._thread = threading.Thread(target=self._loop, args=(self._work,), name="formhp-live-audit", daemon=True)
                self._thread.start()
            self._work.put(None)
            return False
        ready = o["ready"]
        if ready is None:                                                       # its bytes are still on the way from host storage
            return False
        o["ready"] = None
        _name, t, l, e, home, _ref = ready
        if self._home(t, l, e) != home:                                         # the expert has moved on meanwhile
            self._work.put(None)
            return False
        self.busy = True
        self.drv._audit_busy = True
        self._work.put((ready, int(getattr(getattr(self.drv, "live_map", None), "version", 0))))
        return True

    def _home(self, t: int, l: int, e: int) -> int:
        """Where expert (l, e) lives if it lives on tier ``t``, else -1."""
        tt = self.drv.executor.tables
        if int(np.asarray(tt.tier_of)[l, e]) != t:
            return -1
        return int(np.asarray(tt.cpu_row)[l, e]) if t == 3 else int(np.asarray(tt.slot_of)[l, e])

    # -- the audit's thread --------------------------------------------------------------------------------------------
    def _loop(self, work: Any) -> None:
        while True:
            job = work.get()
            if job == "end":
                return
            try:
                if job is not None:
                    self._look(*job)
                self._fetch()
            except Exception as exc:  # noqa: BLE001 -- the audit never breaks the cascade
                self.open = None
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("formhp_live_audit", exc)
                logger.warning("%s failed: %s: %s", MARK, type(exc).__name__, exc)
            finally:
                if self.busy:
                    self._let_go()

    def _next_home(self, t: int) -> Optional[Tuple[int, int, int]]:
        """The next home of the round through tier ``t``: every live expert once, in a random order, then again from the map of that day. None = nobody lives there."""
        for _ in range(2):
            order = self.round.get(t) or []
            while order:
                l, e = divmod(order.pop(), int(np.asarray(self.drv.executor.tables.tier_of).shape[1]))
                home = self._home(t, l, e)
                if home >= 0:
                    return l, e, home
            if self.round_of.get(t):
                logger.info("%s ROUND %s: each of the %d live experts that lived there when it began has been looked at or has moved on, in %.3g min", MARK, dict((t_, n) for n, t_ in tiers_of(self.drv)).get(t, t), self.round_of[t],
                            (time.monotonic() - self.round_at[t]) / 60.0)
            tier_of = np.asarray(self.drv.executor.tables.tier_of)
            ls, es = np.nonzero(tier_of == t)
            order = (ls * tier_of.shape[1] + es).tolist()
            self.rng.shuffle(order)
            self.round[t], self.round_of[t], self.round_at[t] = order, len(order), time.monotonic()
        return None

    def round_min(self, t: int) -> float:
        """In how many minutes each live expert of tier ``t`` has had its turn if every audit begins on time."""
        n = int((np.asarray(self.drv.executor.tables.tier_of) == t).sum())
        return n / homes_an_audit(t, n, False, self.slower()) * period_s() / 60.0 if n else 0.0

    def _asked_for(self) -> List[Tuple[str, int, int, int]]:
        """Who lives where somebody has asked for a look (:func:`ask`), each once: (tier name, tier, layer, expert)."""
        asked, names, out, why = self.drv.__dict__.get("_audit_asked"), dict((t, n) for n, t in self.tiers()), {}, []
        while asked:                                                            # (the scheduler's thread puts them in, one by one they are taken out)
            t, l, w = asked.pop(0)
            if t in names:
                out.update(dict.fromkeys((names[t], t, l, int(e)) for e in np.nonzero(np.asarray(self.drv.executor.tables.tier_of)[l] == t)[0]))
                why.append(w)
        if out:
            logger.warning("%s %d expert(s) of layer(s) %s are looked at now, before the round goes on: %s", MARK, len(out), sorted({x[2] for x in out}), "; ".join(dict.fromkeys(why)))
        return list(out)

    def _fetch(self) -> None:
        """The next home of the open audit and its bytes from host storage; behind the last one the audit's line."""
        o = self.open
        if o is None:
            return
        while True:
            if self.drv.__dict__.get("_audit_asked"):
                o["first"] += self._asked_for()
            if not (o["first"] or o["left"]):
                break
            if o["first"]:                                                      # a suspect goes before the round
                name, t, l, e = o["first"].pop(0)
                home = self._home(t, l, e)
                if home < 0:
                    continue
            else:
                name, t, n = tier = o["left"].pop(0)                            # the tiers in turn
                pick = self._next_home(t)
                if pick is None:
                    continue
                if n > 1:
                    tier[2] = n - 1
                    o["left"].append(tier)
                l, e, home = pick
            ref = self._store(self._like(t, l, home), l, e)
            if ref is None:
                self._count(o, name, "skipped", "no store record", t, l, e, home)
                continue
            o["ready"] = (name, t, l, e, home, ref)
            return
        got = o["got"] or {"res": self._none(), "findings": [], "conf": [], "moved": True, "rows_out": False, "ms": 0.0}
        self._finish(got, slices=o["slices"], longest=o["longest"])
        self.open = None                                                        # only now: the next audit begins when this one has said what it found

    def _none(self) -> Dict[str, Dict[str, int]]:
        return {name: {"checked": 0, "differ": 0, "skipped": 0} for name, _ in tiers_of(self.drv)}

    def _count(self, o: Dict[str, Any], name: str, v: str, why: str, t: int, l: int, e: int, home: int) -> None:
        got = o["got"]
        if got is None:
            got = o["got"] = {"res": self._none(), "findings": [], "conf": [], "moved": False, "rows_out": False, "ms": 0.0}
        if v == "skipped":
            got["res"][name]["skipped"] += 1
            return
        got["res"][name]["checked"] += 1
        if v != "equal":
            got["res"][name]["differ"] += 1
            got["findings"].append(f"{name} layer={l} expert={e} home={home} {v}: {why}")
            if not self._confirm(t, l, e, home, v, why):
                o["first"].insert(0, (name, t, l, e))                           # once more, before anything else: the second time it counts
            o["first"] += self._suspects(o, t, l, e)

    def _suspects(self, o: Dict[str, Any], t: int, l: int, e: int) -> List[Tuple[str, int, int, int]]:
        """Who may be wrong for the same reason as expert (l, e) on tier ``t``: whoever came to its place with the same exchange (the driver's ``_recent_moves``), and whoever lives in the same layer on the
        same card. Each exchange and each layer once an audit."""
        names, out = {t_: n for n, t_ in tiers_of(self.drv)}, []
        moves = list(getattr(self.drv, "_recent_moves", None) or ())            # (layer, expert, tier, home, exchange), the newest behind
        job = next((m[4] for m in reversed(moves) if (int(m[0]), int(m[1])) == (l, e)), None)
        if job is not None and ("exchange", job) not in o["asked"]:
            o["asked"].add(("exchange", job))
            out += [(int(m[2]), int(m[0]), int(m[1])) for m in moves if m[4] == job]
        if ("layer", t, l) not in o["asked"]:
            o["asked"].add(("layer", t, l))
            out += [(t, l, int(x)) for x in np.nonzero(np.asarray(self.drv.executor.tables.tier_of)[l] == t)[0]]
        seen, first = {(t, l, e)} | {x[1:] for x in o["first"]}, []
        for x in out:
            if x not in seen and x[0] in names and self._home(*x) >= 0:         # not who has moved on since
                seen.add(x)
                first.append((names[x[0]], *x))
        if first:
            logger.warning("%s %d expert(s) that came with the same exchange as layer %d expert %d (%s) or live in its layer on that card are looked at now, before the round goes on", MARK, len(first), l, e,
                           "exchange %s" % job if job is not None else "no recent exchange")
        return first

    def _confirm(self, t: int, l: int, e: int, home: int, v: str, why: str) -> bool:
        """v5b (6): a non-finite scale, or the same home found twice: CONFIRMED -> the rescue at the next boundary."""
        key = (t, l, e, home)
        self.seen[key] = self.seen.get(key, 0) + 1
        if v != "nonfinite" and self.seen[key] < 2:
            return False
        if v != "nonfinite" and self.from_ckpt():
            # an incident stops the exchange and ends in a rescue or in the server's halt: not on the word of a reference that no card has proven yet
            logger.error("%s CONFIRMED tier=%d layer=%d expert=%d home=%d (%s) against the checkpoint: named only, nothing is replaced", MARK, t, l, e, home, v)
            return True
        from flliper.srt.layers.moe import formhp_nan_response as _nr  # noqa: PLC0415

        logger.error("%s CONFIRMED tier=%d layer=%d expert=%d home=%d (%s) -> rescue", MARK, t, l, e, home, v)
        _nr.confirmed(l, e, t, home, f"audit {v}: {why}")
        return True

    def _look(self, ready: Tuple[Any, ...], version: int) -> None:
        """The exchange stands: the ONE home is read, the exchange goes on, and what was read is compared."""
        o, (name, t, l, e, home, ref), t0, refused = self.open, ready, time.perf_counter(), self.no_room
        try:
            got = self._read([(name, t, l, e, home)], version, ref=ref)         # .. of a partner or the 5090: the bytes alone; a CPU row is compared where it lies
        finally:
            ms = (time.perf_counter() - t0) * 1e3
            self._let_go()
        o["slices"] += 1
        o["longest"], o["next"] = max(o["longest"], ms), time.monotonic() + ms / 1e3 * (1.0 / SLICE_SHARE - 1.0)
        if got["moved"] or got["rows_out"]:                                     # nothing of it counts; another one in its place
            o["lost"] += 1
            if o["lost"] >= SLICE_LOST:
                o["left"] = []
                if o["got"] is not None:
                    o["got"]["moved"] = True
                return
            row = next((x for x in o["left"] if x[0] == name), None)
            if row is not None:
                row[2] += 1
            else:
                o["left"].append([name, t, 1])
            return
        o["lost"] = 0
        if self.no_room > refused:                                              # it was not looked at: it comes again, as the last one of the round
            self.round.setdefault(t, []).insert(0, int(l) * int(np.asarray(self.drv.executor.tables.tier_of).shape[1]) + int(e))
        v, why = got["one"]
        if callable(v):                                                         # the bytes of a slot: the comparison needs nobody to stand
            v, why = v()
        self._count(o, name, v, why, t, l, e, home)
        o["got"]["ms"] += ms

    def _looked(self, t: int) -> str:
        n = int(self.round_of.get(t, 0))
        return f"{n - len(self.round.get(t) or ())} of {n}" + (f" in {(time.monotonic() - self.round_at[t]) / 60.0:.3g} min" if n else "")

    def _let_go(self) -> None:
        self.busy = False
        self.drv._audit_busy = False
        try:  # formhp-cascadewake-1109: the cascade's idle advance skipped planning while the audit read -- its end is the event
            from flliper.srt.layers.moe import formhp_cascade_wake as _cw

            _cw.notify("audit-off")
        except Exception:  # noqa: BLE001
            pass

    @contextlib.contextmanager
    def _in_its_room(self, dev: Any) -> Iterator[None]:
        """Around one look, on the audit's stream: its room is free for it, and taken again behind it. (Behind a look that raised its buffers may still be alive: then the next one takes it.)"""
        if dev is None:
            yield
            return
        if self._room is None:
            self._room = Room(dev, *look_mib())
        self._room.give()
        yield
        try:
            self._room.take()
        except torch.cuda.OutOfMemoryError:                                     # (a buffer of the look is still on its way back: it stays in the room's segments, the next look finds it there)
            self._room.give()
        self._own_looks += 1
        if self._own_looks <= 8 or self._own_looks % 512 == 0:
            self._beyond(int(self._stream.cuda_stream))

    def _beyond(self, me: int) -> None:
        """Does the audit's stream hold more than its room? Then a look needed more than was booked for it: said by name, the size of it stands in :func:`look_segments`."""
        from flliper.srt.formhp_chunk_fit import _segments_snapshot_direct  # noqa: PLC0415 -- (without the allocator's history: that took 200 to 500 ms)

        mib = sum(int(x["total_size"]) for x in _segments_snapshot_direct()[0] if int(x.get("stream", -1)) == me) // MIB - self._room.mib
        if mib > 0 and mib != self.beyond:
            self.beyond = mib
            logger.error("%s UNBOOKED: a look took %d MiB beyond the %d its thread keeps for them", MARK, mib, self._room.mib)

    def _refused(self, exc: BaseException) -> None:
        self.no_room += 1
        if self.no_room <= 3 or self.no_room % 32 == 0:
            logger.error("%s NO ROOM n=%d: a look did not take place, the card had no memory for it: %s", MARK, self.no_room, str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__)
        fe = _fe()
        if fe is not None:
            fe.count(FE_NAME, "no_room")

    def _scratch(self, like: Any) -> Any:
        r = type("AuditRow", (), {})()
        r.gu, r.down = torch.empty_like(like.gu), torch.empty_like(like.down)
        return r

    def _store(self, like: Any, l: int, e: int) -> Any:
        if isinstance(self.src, FileRows):
            b = self.drv.store.host.blocks[l]
            return self.src.rows(l, e, b.hidden, b.inter, ram=like == "ram")
        ref = self._scratch(like)
        got = (getattr(self.src, "reference", None) or self.src._from_store)(ref, int(l), int(e))
        return None if got is None else (ref, tuple(float(x) for x in got))

    def _like(self, t: int, l: int, home: int) -> Any:
        if isinstance(self.src, FileRows):
            return "ram" if t == 3 else None
        st = self.drv.store
        return st.cpu[l][0] if t != 3 else st.cpu[l][home]

    def _compare(self, t: int, l: int, e: int, home: int, ref: Any = None, later: bool = False) -> Tuple[Any, str]:
        """-> (verdict 'equal' | 'differ' | 'nonfinite' | 'skipped', detail). ``ref`` = the bytes from host storage, read before. ``later``: a slot's bytes are taken here and (a function that compares them,
        "") is returned: only the taking needs the exchange to stand."""
        if isinstance(self.src, FileRows):
            return self._compare_rows(t, l, e, home, self._store(self._like(t, l, home), l, e) if ref is None else ref, later)
        from flliper.srt.layers.moe.formhp_swap_cascade import FormhpControlError, _row_scales  # noqa: PLC0415

        d = self.drv
        st = d.store
        like = self._like(t, l, home)
        ref = self._store(like, l, e) if ref is None else ref
        if ref is None:
            return "skipped", "no store record"
        ref_row, ref_sc = ref
        if t == 3:
            # v5b (6): only a row with an EVEN, unchanged write sequence counts (a foreign write -- KV-AHEAD, the room copy -- running
            # on it would read as a false finding)
            rs = getattr(st, "row_seq", None)
            q0 = int(rs(l, home)) if callable(rs) else 0
            if q0 & 1:
                return "skipped", f"row seq {q0} odd (a write is running)"
            row = st.cpu[l][home]
            sc = (float(row.sg), float(row.su), float(row.sd))
            same = torch.equal(row.gu, ref_row.gu) and torch.equal(row.down, ref_row.down) and scales_match(sc, ref_sc)
            if callable(rs) and int(rs(l, home)) != q0:
                return "skipped", f"row seq moved {q0}->{int(rs(l, home))} during the compare"
            return ("equal" if same else ("nonfinite" if not all(np.isfinite(sc)) else "differ")), f"row scales={sc} store={ref_sc}"
        if t == 0:
            blk, idx = st.host.blocks[l], int(home)
        else:
            from flliper.srt.formhp_placement import peer_seat  # noqa: PLC0415 -- formhp-v100-1106: the seat of any partner code

            blk = d.mailbox.bar.read_fields(int(peer_seat(t)), 0, [(l, e, int(home), 0)], st.host.blocks[l])
            idx = 0
        tmp = self._scratch(like)
        try:
            got = d.mover.slots_into_rows([(blk, [idx])], [tmp], defer=False)
        except FormhpControlError as exc:
            return "nonfinite", str(exc)[:120]
        sc = tuple(float(x) for x in _row_scales(got[0]))

        def judge() -> Tuple[str, str]:
            b_ok = torch.equal(tmp.gu, ref_row.gu) and torch.equal(tmp.down, ref_row.down)
            if b_ok and scales_match(sc, ref_sc):
                return "equal", ""
            return ("nonfinite" if not all(np.isfinite(sc)) else "differ"), f"bytes_equal={b_ok} scales={sc} store={ref_sc}"

        return (judge, "") if later else judge()

    def _compare_rows(self, t: int, l: int, e: int, home: int, want: Dict[str, torch.Tensor], later: bool) -> Tuple[Any, str]:
        """:meth:`_compare` for rows that are the file's bytes."""
        from flliper.srt.layers.moe.formhp_v100_bytes import differs  # noqa: PLC0415

        st, blk = self.drv.store, self.drv.store.host.blocks[l]

        def judge(got: Dict[str, torch.Tensor]) -> Tuple[str, str]:
            bad = differs(got, want)
            return ("differ" if bad else "equal"), ", ".join(f"{f}: {n} bytes from byte {at} on" if n >= 0 else f"{f}: another size" for f, n, at in bad)

        if t == 3:                                                              # (compared where it lies, and only if nobody writes it meanwhile: as above)
            rs, row = getattr(st, "row_seq", None), st.cpu[l][home]
            q0 = int(rs(l, home)) if callable(rs) else 0
            if q0 & 1:
                return "skipped", f"row seq {q0} odd (a write is running)"
            v = judge(self.src.of_ram(l, blk, row))
            q1 = int(rs(l, home)) if callable(rs) else 0
            return v if q1 == q0 else ("skipped", f"row seq moved {q0}->{q1} during the compare")

        def raw(x: torch.Tensor) -> torch.Tensor:
            return x.view(torch.uint8) if x.element_size() == 1 else x          # (scales of 8 bits: a card does not copy every such type as what it is)

        if t == 0:
            rows = {f: raw(getattr(blk, f)[int(home)]) for f in want}
        else:
            from flliper.srt.formhp_placement import peer_seat  # noqa: PLC0415

            # (over this card and not straight into the RAM: from one mapped address to another the driver copies with the processor, some MB a second out of a card)
            rows = {f: raw(torch.empty_like(getattr(blk, f)[0])) for f in want}
            self.drv.mailbox.bar.paths.pull(int(peer_seat(t)), int(l), int(home), rows)
        got = {f: self._host_side(f, x) for f, x in rows.items()}
        if blk.w13.is_cuda:
            torch.cuda.current_stream(blk.w13.device).synchronize()
        return (lambda: judge(got), "") if later else judge(got)

    def _host_side(self, f: str, x: torch.Tensor) -> torch.Tensor:
        """``x`` in host memory; of a card's it is there when the stream is through. One buffer a field: one home is looked at after the other."""
        if not x.is_cuda:
            return x.clone()
        side = self.__dict__.setdefault("_side", {})
        s = side.get(f)
        if s is None or s.shape != x.shape or s.dtype != x.dtype:
            from flliper.srt.formhp_capture_gate import gated_pin  # noqa: PLC0415

            s = side[f] = gated_pin(torch.empty, tuple(x.shape), dtype=x.dtype, what="live_audit_side")
        return s.copy_(x, non_blocking=True)

    def _run(self, picks: List[Tuple[str, int, int, int, int]], version: int) -> None:
        try:
            self._finish(self._read(picks, version))
        except Exception as exc:  # noqa: BLE001 -- the audit never breaks the cascade
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

            note_poison("formhp_live_audit", exc)
            logger.warning("%s failed: %s: %s", MARK, type(exc).__name__, exc)
        finally:
            self._let_go()

    def _read(self, picks: List[Tuple[str, int, int, int, int]], version: int, ref: Any = None) -> Dict[str, Any]:
        """The homes ``picks`` against host storage. -> what was found, and whether the map moved or a placement took rows meanwhile (then nothing of it counts). ``ref`` (one pick, its bytes from host
        storage): "one" = its verdict, or the function that finds it from the bytes taken here."""
        t0, one = time.perf_counter(), ("skipped", "")
        gen0, rows_out = placements_begun(), False      # (278)
        res = {name: {"checked": 0, "differ": 0, "skipped": 0} for name, _ in tiers_of(self.drv)}
        findings: List[str] = []
        conf_list: List[Tuple[int, int, int, int, str, str]] = []
        dev = getattr(getattr(self.drv, "mover", None), "device", None)
        ctx = None
        card = dev if isinstance(dev, torch.device) and dev.type == "cuda" and torch.cuda.is_available() else None
        if card is not None:
            if self._stream is None:
                from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # noqa: PLC0415

                from flliper.srt.formhp_devorder import named_stream  # noqa: PLC0415

                with CAPTURE_GATE.foreign("live_audit_stream"):
                    torch.cuda.set_device(dev)
                    # (nobody else's: torch hands 32 out in turn, and a segment another one has on the same stream is counted as this one's and takes the block that is to keep the room's own)
                    self._stream = named_stream(dev, "live-audit")
            ctx = torch.cuda.stream(self._stream)
        if ctx is not None:
            ctx.__enter__()
        try:
            from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # noqa: PLC0415

            try:
                from flliper.srt.formhp_kv_elastic import arena_read_fence as _arena_read_fence  # noqa: PLC0415
            except Exception:  # noqa: BLE001 -- no KV elastic in this build: read as before
                import contextlib as _cl  # noqa: PLC0415

                @_cl.contextmanager
                def _arena_read_fence():
                    yield True

            moved_early = False
            for name, t, l, e, home in picks:
                try:
                    # formhp-auditfix-1104 (230bh cudaErrorStreamCaptureInvalidated): every device call of this
                    # thread -- the BAR1 read, the re-landing, the engine copies, the stream syncs -- as a READER of the capture
                    # gate: it waits while a graph is recorded, a recording waits for it (one pick, ~5-30 ms)
                    # formhp-auditfence-1126 (277): the pick READS under the arena's take fence, and only while the map is the one the
                    # picks were sampled from. Z1D64: a segmentation fault in a native thread while this thread stood in the
                    # engine's "h2c_gather" of one 5090 slot, in the second of a room lend's unmap -- a map edit only discarded the
                    # RESULT ("map_moved"), the read of a home whose pages were going was fenced by nothing. A map that moved ends the
                    # audit here (its results are discarded anyway); a take in flight makes the pick wait, then the version says no.
                    with _arena_read_fence() as fenced:
                        if not fenced:
                            v, why = "skipped", "an arena take holds the fence"
                            self.fence_skips = int(getattr(self, "fence_skips", 0)) + 1
                        elif int(getattr(getattr(self.drv, "live_map", None), "version", 0)) != int(version):
                            moved_early = True
                            v, why = "skipped", "the live map moved: no further read (formhp-auditfence-1126)"
                        elif rows_foreign() or placements_begun() != gen0:
                            # (278) a layer-bound placement began: its rows carry a stage's experts under an unchanged map
                            moved_early = rows_out = True
                            v, why = "skipped", "a layer-bound placement holds rows: no further read (formhp-auditrows-1126)"
                        else:
                            with CAPTURE_GATE.foreign("live_audit"), self._in_its_room(card):
                                v, why = self._compare(t, l, e, home) if ref is None else self._compare(t, l, e, home, ref=ref, later=True)
                except Exception as exc:  # noqa: BLE001 -- one unreadable home is named, the audit goes on
                    v, why = "skipped", f"{type(exc).__name__}: {str(exc)[:80]}"
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        self._refused(exc)
                if ref is not None and not moved_early:
                    one = (v, why)
                    continue
                if moved_early:
                    res[name]["skipped"] += 1
                    self.moved_stops = int(getattr(self, "moved_stops", 0)) + 1
                    break
                if v == "skipped":
                    res[name]["skipped"] += 1
                    continue
                res[name]["checked"] += 1
                if v != "equal":
                    res[name]["differ"] += 1
                    findings.append(f"{name} layer={l} expert={e} home={home} {v}: {why}")
                    conf_list.append((t, l, e, home, v, why))
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
                from flliper.srt.formhp_capture_gate import CAPTURE_GATE  # noqa: PLC0415

                with CAPTURE_GATE.foreign("live_audit_sync"):
                    self._stream.synchronize()
        moved = int(getattr(getattr(self.drv, "live_map", None), "version", 0)) != int(version)
        # (278) a placement that began during the audit (also one that began and ended: the put-back wrote rows) discards it like a map edit
        rows_out = bool(rows_out or rows_foreign() or placements_begun() != gen0)
        return {"res": res, "findings": findings, "conf": conf_list, "moved": moved, "rows_out": rows_out, "one": one, "ms": (time.perf_counter() - t0) * 1e3}

    def _finish(self, got: Dict[str, Any], slices: int = 1, longest: Optional[float] = None) -> None:
        """The audit's one line, its findings, and what is confirmed."""
        res, findings, conf_list, moved, rows_out, ms = got["res"], got["findings"], got["conf"], got["moved"], got["rows_out"], got["ms"]
        self.audits += 1
        self.last = {"res": res, "findings": findings, "audit_ms": ms, "map_moved": moved or rows_out, "rows_out": rows_out}
        parts = " ".join(f"{n}={r['checked']}/{r['differ']}/{r['skipped']}" for n, r in res.items())
        if rows_out and not moved:
            self.rows_out_audits = int(getattr(self, "rows_out_audits", 0)) + 1
            logger.info("%s audit=%d rows_out=1 (a layer-bound placement began during the audit: its rows carry a stage's experts under an "
                        "unchanged map -- results discarded, %d finding(s) NOT named; #%d; formhp-auditrows-1126) audit_ms=%.1f", MARK,
                        self.audits, len(findings), self.rows_out_audits, ms)
            moved = True
        elif moved:
            logger.info("%s audit=%d map_moved=1 (a map edit during the audit: results discarded) audit_ms=%.1f", MARK,
                        self.audits, ms)
        else:
            logger.info("%s audit=%d checked/differ/skipped %s findings=%d no_room=%d audit_ms=%.1f (live homes vs host storage, bit-exact; "
                        "the cascade did not plan meanwhile)%s", MARK, self.audits, parts, len(findings), self.no_room, ms,
                        "" if longest is None else f" for one home at a time, {longest:.1f} ms at the most, {slices} times; round through the 5090: {self._looked(0)}, the others: "
                                                   + ", ".join(self._looked(t) for _n, t in tiers_of(self.drv) if t))
            for f in findings:
                logger.error("%s FINDING %s -- a live home differs from host storage (it computes with these bytes now)", MARK, f)
            for t, l, e, home, v, why in conf_list:
                self._confirm(t, l, e, home, v, why)
        fe = _fe()
        if fe is not None:
            if moved:
                fe.count(FE_NAME, "map_moved")
            else:
                fe.observe(FE_NAME, float(len(findings)))
                fe.observe(FE_NAME, ms, key="audit_ms")
                for n, r in res.items():
                    fe.count(FE_NAME, n + "_checked", r["checked"])
                    fe.count(FE_NAME, n + "_differ", r["differ"])


#: what the log was told last, and when this process ticked first
_SAID: Dict[str, Any] = {"line": None, "first": None}
#: host storage is opened during the start: after this many seconds of rounds it does not come any more
SOURCE_LATE_S = 60.0


def _say(runs: bool, what: str) -> None:
    """Once, and again when it changes: what the audit holds the live experts against, or why it does not run. Unsaid, an audit that never ran looks like one that found nothing."""
    if _SAID["line"] != (runs, what):
        _SAID["line"] = (runs, what)
        (logger.info if runs else logger.warning)("%s %s: %s", MARK, "ON" if runs else "OFF, nobody looks at the bytes the live experts compute with", what)


def _covers(drv: Any, src: Any) -> str:
    aud, every = LiveAudit(drv, src), tiers_of(drv)
    mine, blind = aud.tiers(), [n for n, t in every if not aud.reads(t)]
    there = {int(t) for t in np.unique(np.asarray(drv.executor.tables.tier_of)) if int(t) >= 0} - {t for _n, t in every}
    what = "the packed store" if getattr(src, "store", src) is not None else str(getattr(src, "what", "the checkpoint"))
    return (f"the live experts of {', '.join(n for n, _t in mine)} are held against {what}" + (f"; those of {', '.join(blind)} are NOT looked at: this card does not read their rows" if blind else "")
            + (f"; those of {len(there)} static partner card(s) are not looked at ({getattr(src, 'static', 'a format of their own')})" if there else "")
            + "; a round, in which each has its turn once, takes " + ", ".join(f"{n} {aud.round_min(t):.3g} min" for n, t in mine if aud.round_min(t)))


def tick(drv: Any) -> None:
    """From ``CascadeSwapDriver.tick`` (scheduler thread, every boundary): start an audit when one is due."""
    if not on():
        return _say(False, "FLLIPER_FORMHP_LIVE_AUDIT=0")
    a = getattr(drv, "_live_audit", None)
    if a is None:
        from flliper.srt.layers.moe.formhp_swap_cascade import _AUDIT  # noqa: PLC0415

        src, no = _AUDIT.get("source"), ""
        if src is None:
            src, no = file_rows()
        if src is None:
            now = time.monotonic()
            if _SAID["first"] is None:
                _SAID["first"] = now
            why = no or _AUDIT.get("why") or ("nobody opened the experts' host storage (the room's copy in host RAM does, which comes with the elastic K/V)" if now - _SAID["first"] >= SOURCE_LATE_S else "")
            return _say(False, why) if why else None
        a = drv._live_audit = LiveAudit(drv, src)
        _say(True, _covers(drv, src))
    a.maybe_start()
