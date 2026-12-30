# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 way B): the 5090 host's expert arena with VA headroom on its OWN
VMM reservation -- no memory-saver hook, no ``--enable-memory-saver``.

Why: S1a (A/B: e1f209f1cc with the patched torch_memory_saver hook preloaded and ``--enable-memory-saver``) failed the CXXWARM determinism
check WITH and WITHOUT the headroom ("by=engine != python": out tokens of row 3 of bs3; next_token_logits_buffer row 5 of bs5)
-- the hook itself breaks the engine/python identity on this form. The headroom needs only an address range whose tail has no pages.

Basalt's mechanism (read first): ``src/core/vmm.cpp:186-236`` (reserve; map = cuMemCreate + cuMemMap + cuMemSetAccess for the
own device only; unmap), ``src/core/expert_cache.cpp:171-229`` (one reserved range for the expert arena, physical segments; an elastic tail of
granule-sized segments lent to the KV pools), ``:286-342`` (shrink: synchronize, unmap the tail, retire its residency -- the experts become misses;
grow: map again, "the new slots are empty until the caller fills them", ``restore`` names the refilled ones), ``:496-515`` (no eviction,
deliberately), ``src/core/expert_tier_ram.cpp:127-135`` (one span per layer, each with its swap spare). Ours, the same, from what this tree has:
  * ``layers/moe/formhp_arena_vmm.alloc_layer_fields`` (the V100 lend arena, v100lend-peer-1110, on ``mem_cache/kv_vmm_backing.KvVmmArena``): every
    field ONE reservation, the layers back to back, granule chunks with a reference count (``ChunkLedger``), every unbacked chunk on ONE shared 0xFF
    replacement page (a stray read is e4m3 NaN, never a fault; no address ever changes) -- Basalt's segmented arena;
  * the boot rows of every layer CLAIMED at once (backed), the H headroom rows left on the replacement page -- Basalt's open with an elastic tail;
  * :class:`VmmLendArena`: the ``formhp_kv_elastic.ArenaRows`` face (``rows_of`` / ``mapped_rows`` / ``set_rows`` / ``set_k_cap``) the lend rows
    (``formhp_lend_rows``, S2-S4) drive: a grow CLAIMS the lent rows (Basalt's grow, the fill is the exchange's free-place promotion), the give-back
    RELEASES them after the switch onto the standby rows (Basalt's shrink + retire; our "miss" is the 3080 copy, not the CPU pool).
Deviations (ours, named): three cards -- the retire is the zero-copy switch onto the 3080 standby (formhp_lend_rows); the lend goes to the
prefill pass pool, not to KV pools; Basalt's swap spare is the boot rows' buffer row (the exchange keeps it free).

Switch ``FLLIPER_FORMHP_LEND_ROWS_BACKEND`` = auto (default: the memory saver's span map when its hook is preloaded -- the K/V-ladder boots --, else
this VMM arena when the card has VMM) | vmm | tms | off. Pure Python on the construction path, no thread, no timer.

A LEVEL COMES WHOLE (:meth:`VmmLendArena.prepare`): its rows are switched on when every page of them is mapped, may be used and is zero -- ``backed_to`` moves behind the wait for the card. Zero, not whatever the
memory held: a row is written whole by the expert that moves in, but where the table still names somebody in a row that has no memory, that entry becomes readable with the row (formhp_row_guard, whose order rests on
"the memory is there and zero"), and an order to zero that is overtaken by an expert's copy takes a part of him away. A level that fails half way is given back whole and is in no book.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import sys
import threading
import time
import types
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from flliper.srt.formhp_blocking_sync import wait_done
from flliper.srt.formhp_vram_rest import leaving

logger = logging.getLogger(__name__)

MARK = "FORMHP-LEND-VMM"
ENV_BACKEND = "FLLIPER_FORMHP_LEND_ROWS_BACKEND"
MIB = 1 << 20
#: the ledger's post of the arena's own overhead: the replacement page and the granule rounding of the boot claims
LEDGER_NAME = "lend rows VMM: replacement page + granule rounding (FORMHP-LEND-VMM)"

#: ``FLLIPER_FORMHP_LEND_ZERO_ONCE`` (also in the switch file, read at every level): the page thread waits once a level for the card that zeroes the level's new pages, behind the last of them; 0 = behind every
#: piece that brings a new page, about 200 times a level, each time until the card has a moment for it beside the rounds. Who may use the level learns of it behind the wait, either way
ZERO_ONCE_ENV = "FLLIPER_FORMHP_LEND_ZERO_ONCE"

_STATE: Dict[str, Any] = {"backend": None, "arena": None, "views": None, "why": ""}
_VIEWS: "contextvars.ContextVar[Optional[Dict[str, Any]]]" = contextvars.ContextVar("formhp.lend_vmm_views", default=None)


def _env() -> str:
    return str(os.environ.get(ENV_BACKEND, "auto") or "auto").strip().lower()


def zero_once_on() -> bool:
    return str(os.environ.get(ZERO_ONCE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _tms_available() -> bool:
    try:
        from flliper.srt.pdflip import d_seat_vram as _V

        return bool(getattr(_V.tms(), "available", False))
    except Exception:  # noqa: BLE001
        return False


def _vmm_available() -> Tuple[bool, str]:
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "no CUDA device"
        from flliper.srt.layers.moe import formhp_arena_vmm as _av

        a = _av.device_attrs(int(torch.cuda.current_device()))
        return (int(a.get("vmm", -1)) == 1), f"attr vmm={a.get('vmm')}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def backend() -> str:
    """'tms' | 'vmm' | '' -- decided ONCE per process (the first headroom question), named in one line."""
    b = _STATE["backend"]
    if b is not None:
        return b
    want = _env()
    tms = _tms_available()
    vmm, why = (False, "not asked") if want in ("tms", "off") else _vmm_available()
    if want == "off":
        b, why = "", "FLLIPER_FORMHP_LEND_ROWS_BACKEND=off"
    elif want == "tms":
        b = "tms" if tms else ""
        why = "the memory saver's span map" if tms else "tms asked, no span map (the hook is not preloaded)"
    elif want == "vmm":
        b = "vmm" if vmm else ""
    else:   # auto
        b = "tms" if tms else ("vmm" if vmm else "")
        why = "the memory saver's span map (its hook is preloaded)" if tms else why
    _STATE["backend"], _STATE["why"] = b, why
    logger.info("%s backend=%s (%s; %s=%s)", MARK, b or "none", why, ENV_BACKEND, want)
    return b


class VmmLendArena:
    """The ``ArenaRows`` face over ONE ``VmmFields`` that holds the host tier modules' big fields of every layer (``alloc_layer_fields``)."""

    def __init__(self, vf: Any, layers: Sequence[int], n_boot: Mapping[int, int], h: Mapping[int, int], row_bytes: Mapping[str, Any],
                 offsets: Mapping[str, Mapping[int, int]], ptrs: Optional[Mapping[str, Mapping[int, int]]] = None):
        self.vf = vf
        self.layers = [int(l) for l in layers]
        self.layer_rows = {int(l): int(n_boot[l]) for l in layers}
        self.layer_va = {int(l): int(h[l]) for l in layers}
        self.slots_boot = max(self.layer_rows.values()) if self.layer_rows else 0
        self.k_max = self.slots_boot + (max(self.layer_va.values()) if self.layer_va else 0)
        self.rows_on = self.k_cap = self.slots_boot
        self.plan_gen = 0
        #: {field: {layer: bytes of one row}}: the layers' rows need not be of one size (GGUF)
        self.row_bytes = {str(f): {l: int(b[l] if isinstance(b, Mapping) else b) for l in self.layers} for f, b in row_bytes.items()}
        self.level_bytes = sum(sum(d.values()) for d in self.row_bytes.values())
        self.off = {str(f): {int(l): int(o) for l, o in d.items()} for f, d in offsets.items()}
        ptrs = ptrs or {}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, name=f, ptr=int((ptrs.get(f) or {}).get(l, 0)), geom=types.SimpleNamespace(row_bytes=rb[l]))
                        for l in self.layers for f, rb in self.row_bytes.items()]
        self.elastic = bool(self.tensors)
        self.reason = ""
        #: the last shrink's ms by part (:meth:`_back_parts`); {} = none yet
        self.last_back: Dict[str, float] = {}
        #: ({layer: rows with memory}) -> None, as ``ArenaRows.on_rows``: told in front of an unmap, behind the fence, and behind a map (formhp_row_guard). What it raises ends the step before anything changed hands
        self.on_rows: Any = None
        self.stats: Dict[str, float] = {"grows": 0, "shrinks": 0, "refused": 0, "grow_ms": 0.0, "shrink_ms": 0.0, "prepared": 0, "prepare_ms": 0.0}
        #: nemochonk-1221 (k48 (i) d): the levels whose rows are BACKED -- [slots_boot, backed_to); ``rows_on`` <= backed_to. The page thread
        #: (``prepare``) backs levels beside the rounds, the scheduler thread only switches backed levels on (``set_rows``). ``_lock`` serializes the
        #: ledger (the page thread's claims, the scheduler thread's releases); ``_job`` is the one prepare job in flight.
        self.backed_to = self.rows_on
        self._lock = threading.Lock()
        self._job: Optional[Dict[str, Any]] = None
        self._worker: Any = None

    def rows_of(self, layer: int, k: int) -> int:
        """Rows of ``layer`` at level ``k``: its boot rows, plus the depth above the boot level (uniform), at most its headroom; never below the boot rows
        (they stay backed for the life of the process -- the lend only ever adds rows above them)."""
        b = int(self.layer_rows.get(int(layer), self.slots_boot))
        d = int(k) - int(self.slots_boot)
        return b + max(0, min(d, int(self.layer_va.get(int(layer), 0))))

    def mapped_rows(self, layer: int) -> int:
        return self.rows_of(int(layer), self.rows_on)

    def _tell(self, k: int) -> None:
        if self.on_rows is not None:
            self.on_rows({l: self.rows_of(l, k) for l in self.layers})

    def set_k_cap(self, k: int) -> int:
        self.k_cap = max(self.slots_boot, min(self.k_max, int(k)))
        return int(self.k_cap)

    def _spans(self, lo_k: int, hi_k: int) -> List[Tuple[str, int, int]]:
        out = []
        for l in self.layers:
            a, b = self.rows_of(l, lo_k), self.rows_of(l, hi_k)
            if b <= a:
                continue
            for f, rb in self.row_bytes.items():
                o = self.off[f][l]
                out.append((f, o + a * rb[l], o + b * rb[l]))
        return out

    def _worker_get(self) -> Any:
        if self._worker is None:
            from flliper.srt.formhp_hostkv import HostKvWorker

            self._worker = HostKvWorker(inline=False)
        return self._worker

    def prepare(self, k: int) -> str:
        """The rows up to level ``k`` backed BESIDE the rounds -- formhp_hostkv's principle ("an uncovered ask never maps on the scheduler thread"):
        9f22f5027f "GROW 0 -> 12 lent levels ... in 1080.4 ms", a8a55e3a10 "GROW 0 -> 10 ... in 184.4 ms", 18-90 ms a level of cuMemCreate / Map /
        SetAccess / memset on the scheduler thread in a decode. The page thread claims level by level (each level its own claim, k48 (i) c), and
        ``backed_to`` grows with every whole level; the scheduler thread switches on what is backed (``set_rows``: an assignment).
        -> 'ready' (backed up to k), 'running' (a job maps), 'started', 'refused' (the last job could not back a level: no room on the card)."""
        k = max(self.slots_boot, min(self.k_max, int(k)))
        if k <= self.backed_to:
            return "ready"
        job = self._job
        if job is not None and not job["done"].is_set():
            return "running"
        if job is not None and job.get("error") and not job.get("seen"):
            job["seen"] = True
            return "refused"
        job = {"target": k, "done": threading.Event(), "cancel": False, "error": None, "t0": time.perf_counter(), "levels": 0, "ms": 0.0, "parts": {}}
        self._job = job
        dev = getattr(self.vf, "dev", None)

        def run() -> None:
            try:
                start, lock, cpu, before = time.perf_counter() - job["t0"], 0.0, time.thread_time(), self._fill_clock()
                ctx = contextlib.nullcontext()
                if dev is not None:
                    import torch

                    if torch.cuda.is_available():
                        ctx = torch.cuda.device(dev)       # the thread's current device: cuMemsetD8 needs the context
                with ctx:
                    while not job["cancel"]:
                        t = time.perf_counter()
                        with self._lock:
                            lock += time.perf_counter() - t
                            kk = int(self.backed_to)
                            if kk >= int(job["target"]):
                                break
                            done: List[Tuple[str, int, int]] = []
                            self.vf.coming = (int(job["target"]) - kk) * self.level_bytes       # (formhp_talks_pages: whose pages are taken last)
                            try:
                                many = getattr(self.vf, "claim_many", None) if zero_once_on() else None
                                with leaving():                        # (how many levels may stand was worked out a while ago, on another thread)
                                    if many is not None:
                                        many(self._spans(kk, kk + 1))  # (all or nothing by itself)
                                    else:
                                        for f, lo, hi in self._spans(kk, kk + 1):
                                            self.vf.claim(f, lo, hi)
                                            done.append((f, lo, hi))
                            except Exception as exc:  # noqa: BLE001 -- no room: the level's claims go back, the job ends named
                                try:
                                    if done:
                                        self.vf.release_many(done)
                                except Exception:  # noqa: BLE001
                                    pass
                                job["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                                break
                            job["levels"] += 1
                            job["ms"] = (time.perf_counter() - job["t0"]) * 1e3
                            job["parts"] = self._fill_parts(before, job["ms"], start, lock, time.thread_time() - cpu)
                            self.backed_to = kk + 1                # (last: who sees the level finds what it took)
            finally:
                self.vf.coming = None
                job["ms"] = (time.perf_counter() - job["t0"]) * 1e3
                self.stats["prepared"] += job["levels"]
                self.stats["prepare_ms"] += job["ms"]
                job["done"].set()

        self._worker_get().run(run)
        return "started"

    def _stop_job(self, wait_s: float = 5.0) -> None:
        """A give-back while the page thread maps: it stops after the level it maps (at most one level's claims to wait for)."""
        job = self._job
        if job is not None and not job["done"].is_set():
            job["cancel"] = True
            wait_done(job["done"], wait_s)

    def stop_prepare(self) -> None:
        """main-1224: the page thread stands still from here on, until the next :meth:`prepare` -- who reads the card's free bytes and ``backed_to`` behind this reads both of one moment."""
        self._stop_job()

    def trim(self, k: int) -> int:
        """nemochonk-422b-1223: no level above ``k`` (nor above the switched-on ones) is mapped or being mapped any more. A prefill whose lent levels all fit
        gave nothing back -- and the page thread went on backing the rest of its target beside the pass (nacht20 23.12.: GROW 0 -> 2 of 15 levels,
        the 4096-row pass launched, 4.3 GiB of levels were still to come: OOM). -> the prepared levels given back."""
        k = max(int(self.rows_on), min(self.k_max, int(k)))
        job = self._job
        if self.backed_to <= k and (job is None or job["done"].is_set() or int(job["target"]) <= k):
            return 0
        self._stop_job()
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()                    # the page thread's fills
        with self._lock:
            top = int(self.backed_to)
            if top <= k:
                return 0
            self.vf.release_many([sp for kk in range(top, k, -1) for sp in self._spans(kk - 1, kk)])
            self.backed_to = k
        self.stats["trimmed"] = self.stats.get("trimmed", 0) + top - k
        return top - k

    def _fill_clock(self) -> Dict[str, float]:
        """ms so far in the calls that back a page (``KvVmmArena.span_ms``) and in the ledger beside them."""
        calls, led = getattr(getattr(self.vf, "arena", None), "span_ms", None) or {}, getattr(self.vf, "ledger", None)
        out = {k: float(calls.get(k, 0.0)) for k in ("n", "unsink", "create", "probe", "map", "access")}
        out.update({k: float(getattr(led, "ms_" + k, 0.0) or 0.0) for k in ("zero", "settle", "lock")})
        out["times"] = float(getattr(led, "n_settle", 0) or 0)
        return out

    def _fill_parts(self, before: Mapping[str, float], whole: float, start: float, lock: float, ran: float) -> Dict[str, float]:
        """What a job of the page thread has backed so far, taken apart (ms; ``formhp_lend_clock.fill_text`` says it): the driver's calls a page takes, the order to zero it, the waits for the card that zeroes,
        for a lock and until the thread began, ``books`` = the rest of ``whole``; ``ran`` = how long the thread itself was running in all of it."""
        d = {k: v - before.get(k, 0.0) for k, v in self._fill_clock().items()}
        out = {"pages": d["n"], "unsink": d["unsink"], "create": d["create"] - d["probe"], "probe": d["probe"], "map": d["map"], "access": d["access"], "zero": d["zero"] - d["settle"], "card": d["settle"],
               "lock": d["lock"] + lock * 1e3, "start": start * 1e3}
        out["books"] = max(0.0, whole - sum(v for k, v in out.items() if k != "pages"))
        out["ran"], out["times"] = ran * 1e3, d["times"]
        return out

    def _back_clock(self) -> Dict[str, float]:
        clock = getattr(getattr(self.vf, "arena", None), "back_clock", None)
        return clock() if callable(clock) else {}

    def _back_parts(self, before: Mapping[str, float], whole: float, thread: float, card: float) -> Dict[str, float]:
        """One shrink taken apart (from seconds, into ms): the pages that went; the four driver calls a page takes (``kv_vmm_backing.BACK_PARTS``); ``card`` = the wait for the card, ``thread`` = for the page
        thread; ``books`` = the rest of ``whole``: the ledger's counts and lists, the row guard."""
        after = self._back_clock()
        out = {k: (after[k] - before.get(k, 0.0)) * (1.0 if k == "pages" else 1e3) for k in after}
        out["card"] = out.get("card", 0.0) + card * 1e3
        out["thread"] = thread * 1e3
        out["books"] = max(0.0, whole * 1e3 - sum(v for k, v in out.items() if k != "pages"))
        return out

    def set_rows(self, k: int) -> int:
        """Rows up to level ``k``: a grow switches on levels the page thread backed (``prepare``; an assignment) and claims the rest here (all or
        nothing -- the path without a page thread); a shrink gives every level above ``k`` back -- the switched-on and the prepared ones (the page
        thread stopped first, the device fenced, released onto the replacement page). -> 0 or rc 2 (a claim the card could not back; nothing of it
        stays), 3 (copies into rows of this card that the card has not been given yet: nothing is released)."""
        import torch

        k = max(self.slots_boot, min(self.k_max, int(k)))
        if k == self.rows_on:
            return 0
        t0 = time.perf_counter()
        if k > self.rows_on and k <= self.backed_to:
            self._tell(k)
            self.rows_on = int(k)                       # the rows are backed: switching them on is an assignment
            self.plan_gen += 1
            self.stats["grows"] += 1
            self.stats["grow_ms"] += (time.perf_counter() - t0) * 1e3
            return 0
        if k > self.rows_on:
            self._stop_job()
            done: List[Tuple[str, int, int]] = []
            try:
                # nemochonk-1221 (k48 (i) c, 9f22f5027f / a8a55e3a10: the first forward after a PARTIAL give-back routed garbage on every rank): the
                # ledger counts CLAIMS per granule (formhp_arena_vmm._claim_u / _release_many_u: +1 / -1 for every granule a span overlaps, 0 =
                # decommitted). One claim over all new levels, then a release of its upper part, dropped the granule the cut runs through to 0 --
                # the last kept row's bytes went to the 0xFF replacement page under a live expert. Every LEVEL is its own claim now, and a shrink
                # releases whole levels: a granule two levels share holds two counts, the kept level's stays (Basalt's shrink keeps every segment
                # that holds a kept byte, expert_cache.cpp:291-292)
                with self._lock, leaving():
                    for kk in range(int(self.backed_to), k):
                        for f, lo, hi in self._spans(kk, kk + 1):
                            self.vf.claim(f, lo, hi)
                            done.append((f, lo, hi))
            except Exception as exc:  # noqa: BLE001 -- ArenaCommitRefused (OOM) and every other failure: the claims of this call go back
                try:
                    if done:
                        with self._lock:
                            self.vf.release_many(done)
                except Exception:  # noqa: BLE001
                    pass
                self.stats["refused"] += 1
                logger.warning("%s grow %d -> %d refused: %s: %s (nothing of it stays mapped)", MARK, self.rows_on, k, type(exc).__name__, str(exc)[:160])
                return 2
            self.backed_to = int(k)
            self._tell(k)
            self.stats["grows"] += 1
            self.stats["grow_ms"] += (time.perf_counter() - t0) * 1e3
        else:
            self._stop_job()
            t_thread, before = time.perf_counter(), self._back_clock()
            rf = sys.modules.get("flliper.srt.layers.moe.formhp_ram_refill")
            if rf is not None and not rf.copies_out():
                return 3                                # nemochonk-422b-1225: experts on their way out of the RAM that no fence would wait for -- the rows stay
            top = max(int(self.backed_to), int(self.rows_on))
            spans = [sp for kk in range(top, k, -1) for sp in self._spans(kk - 1, kk)]   # whole levels, the claims as they were made
            # Basalt's shrink: the device first (expert_cache.cpp:294) -- no read of a row that goes may be in flight
            t_card = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_card = time.perf_counter() - t_card
            self._tell(k)                               # behind the last reader, in front of the unmap
            with self._lock:
                self.vf.release_many(spans)
                self.backed_to = int(k)
            t1 = time.perf_counter()
            self.last_back = self._back_parts(before, t1 - t0, t_thread - t0, t_card)
            self.stats["shrinks"] += 1
            self.stats["shrink_ms"] += (t1 - t0) * 1e3
        self.rows_on = int(k)
        self.plan_gen += 1
        return 0

    def census(self) -> str:
        try:
            return (f"VMM arena: {len(self.tensors)} fields, committed {self.vf.committed_bytes() / MIB:.0f} MiB, experts {self.vf.experts_bytes() / MIB:.0f} MiB, "
                    f"rows {self.slots_boot} + up to {self.k_max - self.slots_boot} a layer")
        except Exception:  # noqa: BLE001
            return "VMM arena"


def alloc_host_fields(dev: Any, layers: Sequence[int], n_boot: Mapping[int, int], h: Mapping[int, int],
                      row_specs: Mapping[Any, Any]) -> Optional[Dict[int, Dict[str, Any]]]:
    """The host tier modules' big fields of EVERY layer on one VMM reservation each (``alloc_layer_fields``, demand mode: nothing backed), then the boot
    rows of every layer claimed (backed, zero); the H headroom rows stay on the replacement page. -> {layer: {field: tensor [n_boot + h, *row]}} or
    None (named): the caller builds the modules WITHOUT headroom then. ``row_specs`` = {field: (shape of a row, dtype)}, or {layer: {field: ..}} where the layers' rows differ in size (GGUF)."""
    import torch

    from flliper.srt.layers.moe import formhp_arena_vmm as _av

    t0 = time.perf_counter()
    form = lambda some: {str(f): (tuple(int(d) for d in shape), dtype, 0) for f, (shape, dtype) in some.items()}  # noqa: E731
    alike = not row_specs or isinstance(next(iter(row_specs)), str)
    given = form(row_specs) if alike else {int(l): form(d) for l, d in row_specs.items()}
    of = _av.specs_by_layer(given, layers)
    specs = tuple(of[int(layers[0])]) if len(layers) else ()
    n = {int(l): int(n_boot[l]) + int(h[l]) for l in layers}
    vf, tens, why = _av.alloc_layer_fields(torch.device(dev), given, n, [int(l) for l in layers], log=logger.info, demand=True)
    if vf is None:
        logger.warning("%s OFF: %s -- the host's tier modules are born as booked (no headroom)", MARK, why)
        _STATE["why"] = why
        return None
    rb = {f: {int(l): _av.slot_bytes(*of[int(l)][f][:2]) for l in layers} for f in specs}
    off: Dict[str, Dict[int, int]] = {f: {} for f in specs}
    cur = {f: 0 for f in specs}
    for l in layers:
        for f in specs:
            off[f][int(l)] = cur[f]
            cur[f] += rb[f][int(l)] * n[int(l)]
    try:
        for l in layers:
            for f in specs:
                o = off[f][int(l)]
                vf.claim(f, o, o + rb[f][int(l)] * int(n_boot[l]))
    except Exception as exc:  # noqa: BLE001 -- the boot rows cannot be backed: the plain allocation, named (the reservation goes)
        logger.warning("%s OFF: the boot rows could not be backed (%s: %s) -- the host's tier modules are born as booked", MARK, type(exc).__name__, str(exc)[:200])
        try:
            vf.close()
        except Exception:  # noqa: BLE001
            pass
        return None
    views = {int(l): {f: tens[f][int(l)] for f in specs} for l in layers}
    arena = VmmLendArena(vf, layers, n_boot, h, rb, off, ptrs={f: {int(l): int(views[int(l)][f].data_ptr()) for l in layers} for f in specs})
    _STATE["arena"], _STATE["views"] = arena, views
    over = max(0.0, (vf.committed_bytes() - vf.experts_bytes()) / MIB) + 2.0
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.hold(LEDGER_NAME, over)
    except Exception:  # noqa: BLE001
        pass
    logger.info("%s ON: %d layers x %d fields on one VMM reservation per field, boot rows %d..%d backed (%.0f MiB committed, %.0f MiB experts), "
                "headroom %d..%d rows a layer on the 0xFF replacement page (no address changes; booked overhead %.1f MiB) in %.2f s -- no memory-saver hook",
                MARK, len(views), len(specs), min(n_boot.values()), max(n_boot.values()), vf.committed_bytes() / MIB, vf.experts_bytes() / MIB,
                min(h.values()), max(h.values()), over, time.perf_counter() - t0)
    return views


@contextlib.contextmanager
def views_scope(views: Optional[Dict[str, Any]]):
    """Around ONE tier module's construction: the fields ``create_weights`` takes instead of allocating (the ``_born`` seam of the 3080 peers)."""
    token = _VIEWS.set(views)
    try:
        yield views
    finally:
        _VIEWS.reset(token)


def current_views() -> Optional[Dict[str, Any]]:
    return _VIEWS.get()


def arena() -> Optional[VmmLendArena]:
    return _STATE["arena"]


#: the replacement page the arena's unbacked rows point to (one granule; booked with the rounding in LEDGER_NAME)
REPLACEMENT_BYTES = 2 * MIB


def device_bytes() -> int:
    """nemochonk-1221 (k48): the arena's bytes on the card OUTSIDE torch's allocator -- the backed chunks + the replacement page, i.e. what the 'experts' post
    and LEDGER_NAME book (formhp_vram_ledger leaves them out of its measured outside-torch post). 0 without the arena. Never raises."""
    a = _STATE["arena"]
    if a is None:
        return 0
    try:
        return int(a.vf.committed_bytes()) + REPLACEMENT_BYTES
    except Exception:  # noqa: BLE001
        return 0


def reset_for_tests() -> None:
    _STATE.update(backend=None, arena=None, views=None, why="")
