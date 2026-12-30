"""formhp-pf2b-vorrat-1123 (56) -- plan step 4, first part: the 5090's stream of a layer-bound PF2b episode reads the expert records with a reader of
its OWN, out of the kernel's page cache.

MEASURED (Z1B80 8fadb404dc): "5090 at the episode's end: ... streamed ... gib=741.0 ... ms=300669 ... split_ms[sync=161 pre=104565
get=156002 land=25148 tier=14304 rel=317]" -- 87 % of the stream is fetching the records on the host side, the copy to the card runs at 29.5 GiB/s.
* the source: "FORMHP-FORMSTORE OPEN marlin-nvfp4 /mnt/fast/.../marlin-nvfp4-v1.bin: ring 3877 records = 10237 MiB pinned=1 ... readers 4, o_direct=1";
  formhp_formstore's own note: O_DIRECT "3.3-3.4 GB/s ... against ~55 GB/s RAM", "1 reader 2.6 GB/s, 2-8 readers 3.3-3.4 GB/s" -- the NVMe is saturated.
* the 105 s of ``ready_or_prefetch`` and a part of ``get_many``: FormStore._victim / _victim_nowait walk past every KEPT record (the experts a prefill
  room lent, ``set_keep``) for each record they place -- in Python, under the ring's lock.
* the page cache, measured on the host 23.11. (dd, the same file): cold 4 GiB in 2.65 s (1.5 GiB/s, one buffered reader), warm 4 GiB
  in 0.24-0.28 s (14-17 GiB/s); MemAvailable 34-35 GiB.

The RAM condition (22.11.: nothing fixed on top; plan 0a item 2): the
store's RAM is the PAGE CACHE -- nothing pinned, nothing booked, the kernel takes it back when anything else needs the memory.

``FormDirect`` (the interface FormWave uses of a store: ``get_many`` / ``release_after`` / ``release_now``; no ring, no LRU, no lock on the reading path):
* a record is read straight from the form file into a slot of a small pinned staging block (2 waves = 128 records = 338 MiB, allocated once per process)
  and copied to the card from there; a slot is used again when the copies out of it completed (the caller's event);
* a layer that was WARMED is read through a buffered descriptor (the page cache), every other layer through O_DIRECT (it is not pulled into the cache:
  what the budget does not hold stays on the NVMe, the cache does not thrash);
* ``warm(layers)``: side threads read the layers' region of the file through the buffered descriptor in the order the pass will use them, while the
  episode is prepared (~19 s between its plan and its READY) -- up to MemAvailable less a margin (default 3 GiB);
  a layer is called warm when its region was read whole.

The shared FormStore (ring, keep set, readers) is not touched: today's prefill and the decode read as before.
``FLLIPER_FORMHP_PF2B_LB_DIRECT=0`` = the shared ring (the form before); ``FLLIPER_FORMHP_PF2B_LB_WARM=0`` = no warming (every layer O_DIRECT)."""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-FORMDIRECT"
ENV = "FLLIPER_FORMHP_PF2B_LB_DIRECT"
ENV_WARM = "FLLIPER_FORMHP_PF2B_LB_WARM"
ENV_MARGIN = "FLLIPER_FORMHP_PF2B_LB_WARM_MARGIN_MIB"
ENV_READERS = "FLLIPER_FORMHP_PF2B_LB_DIRECT_READERS"
ENV_SLOTS = "FLLIPER_FORMHP_PF2B_LB_DIRECT_SLOTS"
MIB = 1 << 20
WARM_CHUNK = 8 * MIB
#: (60) records of ONE read call: consecutive experts of a layer lie one stride apart in the file, so a run of them is one vectored read into their slots
RUN_MAX = 32
WARM_THREADS = 8      # (58) Z1B86: 4 buffered readers warmed 30.4 GiB in 18.5 s (1.64 GiB/s) -- done 3 s AFTER the READY; O_DIRECT readers reach 3.3-3.4 GB/s here


def _env_on(name: str, default: bool = True) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    return default if not raw else raw not in ("0", "false", "no", "off")


def _env_i(name: str, default: int) -> int:
    try:
        return int(float(str(os.environ.get(name, "") or default)))
    except ValueError:
        return int(default)


def on() -> bool:
    return _env_on(ENV)


def warm_on() -> bool:
    return _env_on(ENV_WARM)


ENV_AHEAD = "FLLIPER_FORMHP_PF2B_LB_READ_AHEAD"


def read_ahead_on() -> bool:
    """(64) default OFF. Read-ahead (59) was measured in three boots and gained nothing: the stream's read wait per block 0.98 s without it (Z1B87:
    "get=25609", 26 blocks) against 0.94-1.10 s with it (Z1B88 24965 / 25, Z1B89 25347 / 23, Z1B91 22670 / 24), 13 % of the records read ahead were given
    up, and it needs 1.36 GiB more pinned host RAM. The readers are not waiting for work, they are at the machine's copy rate: 8 readers copy page cache
    into a large buffer at 8.7-9.0 GiB/s on the host AND in the idle server container (23.11.; 22-25 GiB/s only into small re-used buffers that stay
    in the cpu cache); the episode reads at 7.1 GiB/s beside the copies to the card. The card cannot read the file's pages directly either:
    cudaHostRegister on a read-only file mapping answers 801 (not supported) with cudaHostRegisterReadOnly, 1 without it (3080, same container)."""
    return _env_on(ENV_AHEAD, False)


def mem_available_bytes(path: str = "/proc/meminfo") -> Optional[int]:
    """MemAvailable of the machine (the kernel's own estimate; pages of the form file already in the cache count as available). None = unreadable."""
    try:
        with open(path, "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


class FormDirectError(RuntimeError):
    pass


_PIN_SAID = [0]


def _pin_reader() -> None:
    """formhp-pf2b-vorrat-1123 (63): a reader thread's first act -- off the scheduler's core. Z1B87 / Z1B88 / Z1B89 (23.11.): "page_cache=...
    reader_ms=... = 0.8-1.0 GiB/s per reader", 8 readers ~7 GiB/s in all, whether one call per record or one per run of 6 -- and read-ahead made the computing
    thread slower ("layer by layer ... 1739 ms a block" against 1266). The same boots: "FORMHP-BG-PIN thread=scheduler-main tid=1080 pinned cpus=[15, 31] (own
    core 15, FORMHP-SCHED-CORE ...)". A thread inherits the affinity of the thread that starts it: the pools' workers are started by the scheduler thread at
    their first job, so all 8 readers ran on the scheduler's ONE core (its two hyper-threads) beside the computing thread. The host reads the same file with
    8 Python readers on free cores at 14.7-21.2 GiB/s. The readers pin themselves to the background cpus as every other side thread of the server does
    (formhp_bg_pin.pin_background_thread: "cpus=[17, 18, 19, 20, 21, 24, 25, 26, 27, 28]"), without the nice step (they are on the request's path)."""
    try:
        from flliper.srt import formhp_bg_pin as _bp

        line = _bp.pin_background_thread(threading.current_thread().name, nice=0)
        if line and _PIN_SAID[0] < 2:
            _PIN_SAID[0] += 1
            logger.info("%s reader %s", MARK, line)
    except Exception as exc:  # noqa: BLE001 -- named once: the reader keeps the inherited cpus
        if _PIN_SAID[0] < 2:
            _PIN_SAID[0] += 1
            logger.info("%s reader thread not pinned to the background cpus (%s: %s): it keeps the cpus of the thread that started it", MARK,
                        type(exc).__name__, str(exc)[:100])


class FormDirect:
    """See the module text. One per process and form file (:func:`for_store`)."""

    def __init__(self, path: str, data_off: int, stride: int, rec_bytes: int, n_layers: int, n_experts: int, *, bad: Any = (), slots: int = 0,
                 readers: int = 0, block_factory: Optional[Callable[[int], Any]] = None, open_fn: Callable[..., int] = os.open,
                 pread_fn: Callable[..., int] = os.preadv):
        self.path, self.data_off, self.stride, self.rec_bytes = str(path), int(data_off), int(stride), int(rec_bytes)
        self.L, self.E = int(n_layers), int(n_experts)
        self.bad = frozenset((int(l), int(e)) for l, e in bad)
        self._pread = pread_fn
        self.fd_buf = open_fn(self.path, os.O_RDONLY)
        try:
            self.fd_dir: Optional[int] = open_fn(self.path, os.O_RDONLY | getattr(os, "O_DIRECT", 0)) if getattr(os, "O_DIRECT", 0) else None
        except OSError:   # a filesystem without O_DIRECT: buffered reads for every layer (named in the line)
            self.fd_dir = None
        # 128 records = two waves (338 MiB pinned); with read-ahead on ((59), off by default since (64)) a layer's experts + two waves = 640 (1.7 GiB)
        n = max(2, int(slots or _env_i(ENV_SLOTS, 640 if read_ahead_on() else 128)))
        if block_factory is None:
            from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

            block_factory = PinnedBlock
        self.block = block_factory(n * self.stride)
        self.n_slots = n
        self.free: List[int] = list(range(n - 1, -1, -1))
        self.held: Dict[Tuple[int, int], int] = {}                 # key -> its staging slot until the caller releases it
        self.pending: List[Tuple[Any, List[int]]] = []             # (the copies' event, the slots it frees), oldest first
        #: (59) records read AHEAD (``read_ahead``): key -> (its staging slot, the read's Future); a ``get_many`` of the key takes the slot over
        self.ahead: Dict[Tuple[int, int], Tuple[int, Any]] = {}
        self.readers = max(1, int(readers or _env_i(ENV_READERS, 8)))
        self._slock = threading.Lock()                              # the counters (the readers update them once per read)
        self.pool = ThreadPoolExecutor(self.readers, thread_name_prefix="pf2b-formdirect", initializer=_pin_reader)
        #: (58) the warming has readers of its own: the episode's reads never queue behind a layer's long warm parts
        self.wpool = ThreadPoolExecutor(WARM_THREADS, thread_name_prefix="pf2b-formdirect-warm", initializer=_pin_reader)
        #: the layers whose region was read whole through the buffered descriptor (rebound, never mutated: the readers take the same object)
        self.cached_layers: frozenset = frozenset()
        self._warm_stop = threading.Event()
        self._warm_thread: Optional[threading.Thread] = None
        self.warm_stats: Dict[str, Any] = {"layers": 0, "bytes": 0, "ms": 0.0, "budget": 0, "avail": 0, "asked": 0}
        self.stats: Dict[str, Any] = {"records": 0, "bytes": 0, "read_ms": 0.0, "cached": 0, "direct": 0, "cached_ms": 0.0, "direct_ms": 0.0, "slot_waits": 0, "bad": 0,
                      "ahead": 0, "ahead_hits": 0, "ahead_dropped": 0, "reads": 0}
        logger.info("%s OPEN %s: %d staging records = %d MiB pinned=%d, readers %d, o_direct=%d, record %d B (stride %d); a warmed layer is read through "
                    "the page cache, every other one O_DIRECT (%s=0 = the shared ring)", MARK, self.path, n, (n * self.stride) >> 20,
                    int(bool(getattr(self.block, "pinned", False))), self.readers, int(self.fd_dir is not None), self.rec_bytes, self.stride, ENV)

    # -- the store interface FormWave uses ----------------------------------------------------------------------------------------------------
    def has(self, layer: int, expert: int) -> bool:
        return 0 <= int(layer) < self.L and 0 <= int(expert) < self.E and (int(layer), int(expert)) not in self.bad

    def _slot(self) -> int:
        """A free staging slot; none free: the oldest copies out of the block are waited for (their event) and their slots come back."""
        while not self.free:
            if not self.pending and self.ahead:
                self._drop_ahead()              # (59) records read ahead and not asked for hold the last slots: they give way to a record that IS asked
                continue
            if not self.pending:
                raise FormDirectError(f"{MARK}: every one of the {self.n_slots} staging records is held and no copy is pending -- a caller did not release its records")
            ev, slots = self.pending.pop(0)
            self.stats["slot_waits"] += 1
            if ev is not None:
                ev.synchronize()
            self.free.extend(slots)
        return self.free.pop()

    def _slot_nowait(self) -> Optional[int]:
        """A free staging slot without waiting: the copies whose event already completed give their slots back; None when every slot is in use."""
        if not self.free:
            while self.pending:
                ev, slots = self.pending[0]
                if ev is not None and not ev.query():
                    break
                self.pending.pop(0)
                self.free.extend(slots)
        return self.free.pop() if self.free else None

    def _drop_ahead(self, keep_layer: Optional[int] = None) -> int:
        """The records read ahead that nobody asked for (an expert that became resident / was not routed) give their slots back -- every layer but
        ``keep_layer``. The read is waited for (a slot is never handed on while a reader writes into it)."""
        n = 0
        for key in [k for k in self.ahead if keep_layer is None or k[0] != int(keep_layer)]:
            slot, fut = self.ahead.pop(key)
            try:
                fut.result()
            except Exception:  # noqa: BLE001 -- the read failed: nothing to keep
                pass
            self.free.append(slot)
            n += 1
        self.stats["ahead_dropped"] += n
        return n

    def read_ahead(self, keys: Sequence[Tuple[int, int]]) -> int:
        """formhp-pf2b-vorrat-1123 (59): start reading the records of ``keys`` (ONE layer: the next one the pass computes) into free staging slots NOW, on the
        reader pool -- the caller goes on computing; its ``get_many`` of these keys later takes the slots over (and waits only for a read still running).
        Z1B86: of a 54.3 s episode 30.4 s were the stream's reads, issued layer by layer between the tier calls -- the card computed nothing meanwhile.
        Never waits for a slot (only free ones are taken; what does not fit is read by ``get_many`` as before); records of an OTHER layer read ahead and
        never asked for are given up first. -> the reads started."""
        keys = [(int(l), int(e)) for l, e in keys]
        if not keys or not read_ahead_on():
            return 0
        self._drop_ahead(keep_layer=keys[0][0])
        take: List[Tuple[Tuple[int, int], int]] = []
        for key in keys:
            if key in self.ahead or key in self.held or not self.has(*key):
                continue
            slot = self._slot_nowait()
            if slot is None:
                break
            take.append((key, slot))
        futs = self._submit(take)
        for key, slot in take:
            self.ahead[key] = (slot, futs[key])
        self.stats["ahead"] += len(take)
        return len(take)

    def _runs(self, items: Sequence[Tuple[Tuple[int, int], int]]) -> List[List[Tuple[Tuple[int, int], int]]]:
        """formhp-pf2b-vorrat-1123 (60): ``items`` = (key, staging slot); -> runs of CONSECUTIVE experts of one layer (at most RUN_MAX each), each run ONE read.
        Z1B88 (88e0366c05): "page_cache=47290 (121.8 GiB, reader_ms=150654 = 0.8 GiB/s per reader)" -- one read call per 2.6 MiB record, 465 a layer;
        after each the reader waits for the interpreter lock the computing thread holds (the read's time on the line includes that wait). The same file read
        on the host by 8 Python readers WITHOUT a busy main thread: 14.7-21.2 GiB/s (1.8-2.65 per reader). Read-ahead (59) changed nothing for that reason
        ("get=24965" against 25609 without it): the readers were busy all the time, 8 x 0.8 GiB/s."""
        runs: List[List[Tuple[Tuple[int, int], int]]] = []
        for key, slot in sorted(items):
            last = runs[-1] if runs else None
            if last is not None and len(last) < RUN_MAX and last[-1][0][0] == key[0] and last[-1][0][1] + 1 == key[1]:
                last.append((key, slot))
            else:
                runs.append([(key, slot)])
        return runs

    def _read_run(self, run: Sequence[Tuple[Tuple[int, int], int]]) -> int:
        """One vectored read: the records of ``run`` (consecutive experts of one layer) into their staging slots. -> the records read."""
        layer, e0 = run[0][0]
        off = self.data_off + (int(layer) * self.E + int(e0)) * self.stride
        cached = int(layer) in self.cached_layers or self.fd_dir is None
        bufs = [self.block.view(slot * self.stride, self.stride) for _k, slot in run]
        t0 = time.perf_counter()
        n = self._pread(self.fd_buf if cached else self.fd_dir, bufs, off)
        dt = (time.perf_counter() - t0) * 1e3
        if int(n) < (len(run) - 1) * self.stride + self.rec_bytes:
            raise FormDirectError(f"{self.path}: short read of {len(run)} record(s) from (layer {layer}, expert {e0}): {n} B")
        with self._slock:
            st = self.stats
            st["records"] += len(run)
            st["bytes"] += len(run) * self.rec_bytes
            st["cached" if cached else "direct"] += len(run)
            st["cached_ms" if cached else "direct_ms"] += dt
            st["reads"] += 1
        return len(run)

    def _submit(self, items: Sequence[Tuple[Tuple[int, int], int]]) -> Dict[Tuple[int, int], Any]:
        """key -> the Future of the read (one per run) that fills its slot."""
        out: Dict[Tuple[int, int], Any] = {}
        for run in self._runs(items):
            fut = self.pool.submit(self._read_run, run)
            for key, _slot in run:
                out[key] = fut
        return out

    def get_many(self, keys: Sequence[Tuple[int, int]]) -> List[Optional[Any]]:
        """The records of ``keys`` as views of the staging block (None for a bad / unknown / unreadable one), read in parallel. Each stays valid until the
        caller's :meth:`release_after` event of that key completes -- the caller MUST call it (or :meth:`release_now`)."""
        out: List[Optional[Any]] = [None] * len(keys)
        jobs: List[Tuple[int, Tuple[int, int], int, Any]] = []
        fresh: List[Tuple[Tuple[int, int], int]] = []
        for i, (l, e) in enumerate(keys):
            key = (int(l), int(e))
            if not self.has(*key) or key in self.held:
                self.stats["bad"] += 1
                continue
            got = self.ahead.pop(key, None)             # (59) read ahead: the slot is taken over, its read may still run
            if got is not None:
                slot, fut = got
                self.stats["ahead_hits"] += 1
            else:
                slot, fut = self._slot(), None
                fresh.append((key, slot))
            self.held[key] = slot
            jobs.append((i, key, slot, fut))
        t0 = time.perf_counter()
        futs = self._submit(fresh)                      # (60) consecutive experts as one read
        err = None
        for i, key, slot, fut in jobs:
            try:
                (fut if fut is not None else futs[key]).result()
            except Exception as exc:  # noqa: BLE001 -- the record is not served, its slot goes back
                err = err or exc
                self.held.pop(key, None)
                self.free.append(slot)
                continue
            out[i] = self.block.t[slot * self.stride: slot * self.stride + self.rec_bytes]
        self.stats["read_ms"] += (time.perf_counter() - t0) * 1e3
        if err is not None:
            logger.info("%s read refused: %s: %s (those records are not served)", MARK, type(err).__name__, str(err)[:160])
        return out

    def release_after(self, layer: int, expert: int, event: Any) -> None:
        slot = self.held.pop((int(layer), int(expert)), None)
        if slot is None:
            return
        if self.pending and self.pending[-1][0] is event:
            self.pending[-1][1].append(slot)
        else:
            self.pending.append((event, [slot]))

    def release_now(self, layer: int, expert: int) -> None:
        slot = self.held.pop((int(layer), int(expert)), None)
        if slot is not None:
            self.free.append(slot)

    def begin_episode(self) -> None:
        """The counters of :meth:`line` start over (an episode's own figures); the warm layers and the staging block stay."""
        if self.ahead:
            self._drop_ahead()
        self.stats = {"records": 0, "bytes": 0, "read_ms": 0.0, "cached": 0, "direct": 0, "cached_ms": 0.0, "direct_ms": 0.0, "slot_waits": 0, "bad": 0,
                      "ahead": 0, "ahead_hits": 0, "ahead_dropped": 0, "reads": 0}

    # -- warming ----------------------------------------------------------------------------------------------------------------------------------
    def layer_bytes(self) -> int:
        return self.E * self.stride

    def warm_plan(self, layers: Sequence[int], avail: Optional[int] = None, margin: Optional[int] = None) -> Tuple[List[int], int, int]:
        """(the layers to warm -- the first of ``layers`` in their order that fit, their bytes, MemAvailable as read): the budget is MemAvailable less the
        margin (FLLIPER_FORMHP_PF2B_LB_WARM_MARGIN_MIB, default 3072); an unreadable MemAvailable warms nothing."""
        got = mem_available_bytes() if avail is None else avail
        if got is None:
            return [], 0, 0
        room = int(got) - int(_env_i(ENV_MARGIN, 3072) * MIB if margin is None else margin)
        lb = self.layer_bytes()
        take = [int(l) for l in layers if 0 <= int(l) < self.L][: max(0, room // lb)]
        return take, len(take) * lb, int(got)

    def warm(self, layers: Sequence[int], *, avail: Optional[int] = None, margin: Optional[int] = None, wait: bool = False) -> int:
        """Start reading the region of ``layers`` (in their order, as far as the budget holds) through the buffered descriptor on side threads; a layer
        read whole is warm from then on. A warming still running is stopped first. -> the number of layers that will be warmed. ``wait``: tests."""
        self.stop_warm()
        if not warm_on():
            self.cached_layers = frozenset()
            return 0
        take, nbytes, got = self.warm_plan(layers, avail, margin)
        self.cached_layers = frozenset(l for l in self.cached_layers if l in set(take))     # a layer outside the new budget goes back to O_DIRECT
        self.warm_stats = {"layers": 0, "bytes": 0, "ms": 0.0, "budget": nbytes, "avail": got, "asked": len(list(layers))}
        if not take:
            logger.info("%s WARM nothing: MemAvailable %s MiB leaves no layer (%d MiB each) above the margin", MARK, "?" if not got else got >> 20,
                        self.layer_bytes() >> 20)
            return 0
        self._warm_stop = stop = threading.Event()
        t = threading.Thread(target=self._warm_run, args=(list(take), stop), name="pf2b-formdirect-warm", daemon=True)
        self._warm_thread = t
        t.start()
        if wait:
            t.join()
        return len(take)

    def stop_warm(self) -> None:
        t = self._warm_thread
        if t is not None and t.is_alive():
            self._warm_stop.set()
            t.join(timeout=5.0)
        self._warm_thread = None

    def _warm_layer(self, layer: int, stop: threading.Event) -> int:
        """One layer's region through the buffered descriptor, in WARM_THREADS parts side by side -> the bytes read (the whole region, or less when stopped)."""
        lb = self.layer_bytes()
        base = self.data_off + int(layer) * lb
        part = -(-lb // WARM_THREADS)

        def run(a: int, b: int) -> int:
            buf = bytearray(WARM_CHUNK)
            mv = memoryview(buf)
            done = 0
            while a < b and not stop.is_set():
                n = self._pread(self.fd_buf, [mv[: min(WARM_CHUNK, b - a)]], a)
                if int(n) <= 0:
                    break
                a += int(n)
                done += int(n)
            return done

        futs = [self.wpool.submit(run, base + i * part, min(base + lb, base + (i + 1) * part)) for i in range(WARM_THREADS)]
        return sum(int(f.result()) for f in futs)

    def _warm_run(self, layers: List[int], stop: threading.Event) -> None:
        t0 = time.perf_counter()
        ws = self.warm_stats
        try:
            for l in layers:
                if stop.is_set():
                    break
                n = self._warm_layer(l, stop)
                ws["bytes"] += n
                if n >= self.layer_bytes():
                    self.cached_layers = self.cached_layers | {int(l)}
                    ws["layers"] += 1
        except Exception as exc:  # noqa: BLE001 -- named: the layers not warmed are read O_DIRECT
            logger.info("%s WARM stopped by %s: %s", MARK, type(exc).__name__, str(exc)[:160])
        ws["ms"] = (time.perf_counter() - t0) * 1e3
        logger.info("%s WARM %s: %d of %d layers (%d asked) = %.1f GiB in %.1f s (%.2f GiB/s); MemAvailable was %d MiB, budget %d MiB (the layers' region read "
                    "through the page cache; %s=0 = off)", MARK, "stopped" if stop.is_set() else "done", int(ws["layers"]), len(layers), int(ws["asked"]),
                    ws["bytes"] / 2**30, ws["ms"] / 1e3, (ws["bytes"] / 2**30) / max(1e-3, ws["ms"] / 1e3), int(ws["avail"]) >> 20, int(ws["budget"]) >> 20,
                    ENV_WARM)

    def line(self) -> str:
        s, w = self.stats, self.warm_stats
        gib = s["bytes"] / 2**30
        rg = self.rec_bytes / 2**30
        per = lambda n_, ms_: (n_ * rg) / max(1e-3, ms_ / 1e3)        # noqa: E731 -- GiB per reader-second of that source
        return (f"records={s['records']} in {s['reads']} reads gib={gib:.1f} read_ms={s['read_ms']:.0f} ({gib / max(1e-3, s['read_ms'] / 1e3):.1f} GiB/s) page_cache={s['cached']} "
                f"({s['cached'] * rg:.1f} GiB, reader_ms={s['cached_ms']:.0f} = {per(s['cached'], s['cached_ms']):.1f} GiB/s per reader) o_direct={s['direct']} "
                f"({s['direct'] * rg:.1f} GiB, reader_ms={s['direct_ms']:.0f} = {per(s['direct'], s['direct_ms']):.2f} GiB/s per reader) "
                f"read_ahead={s['ahead']} (taken {s['ahead_hits']}, given up {s['ahead_dropped']}) "
                f"slot_waits={s['slot_waits']} bad={s['bad']} warm_layers={len(self.cached_layers)} (warmed {w['bytes'] / 2**30:.1f} GiB "
                f"in {w['ms'] / 1e3:.1f} s, budget {int(w['budget']) >> 20} MiB)")


_INSTANCES: Dict[str, FormDirect] = {}
_LOCK = threading.Lock()


def for_store(store: Any) -> Optional[FormDirect]:
    """The process's FormDirect over ``store``'s form file (its header fields are the store's); None: the switch is off, the store names no file, or its records are not in it (``FormStore.extents``)."""
    if not on():
        return None
    path = getattr(store, "path", None)
    if not path or getattr(store, "extents", None) is not None:
        return None
    with _LOCK:
        fd = _INSTANCES.get(str(path))
        if fd is None:
            fd = _INSTANCES[str(path)] = FormDirect(str(path), int(store.data_off), int(store.stride), int(store.rec_bytes), int(store.L), int(store.E),
                                                    bad=getattr(store, "bad", ()))
        return fd


def reset_for_tests() -> None:
    with _LOCK:
        for fd in _INSTANCES.values():
            fd.stop_warm()
        _INSTANCES.clear()
