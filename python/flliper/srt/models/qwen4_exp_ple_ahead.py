"""formhp-pleahead-1027 PLE-AHEAD: the PLE table from disk is never the prefill's critical path on a rank that reads ahead.


THE FLIP LINE'S ANSWER (htsglang, ported to fLLiper): H32 (5cd7496ff2, ``qwen4_exp_ple_prefetch``) read chunk n+1 while
chunk n computed, and H43 (0244277a30, ``qwen4_exp_ple_admit``) read chunk 0 from the request's intake or the front's hint
while P woke. On P a 262144-row read (~1.4 s, ARC-warm) hid behind 3-5.6 s forwards, so ``wait_ms`` read 0. Neither
used O_DIRECT or io_uring, and neither read more than one chunk ahead.

WHY FORM B STILL WAITS. Measured on formb98/99/101, i.e. f8e2ad38e6 and ed66dd754, all with ``--ple-offload-backend
checkpoint``:

* Form B boots as group D, and ``ple_admission_wanted`` leaves D out. A first chunk is read inside its own forward:
  ``chunk=0 rows=65536 ready=none wait_ms=480-540``, and range B of the same chunk ``rows=63488 ready=none 522 ms``.
* H32 queued the next chunk at the scheduler's static 16384 tokens (262144 rows), but the chunk fit ran 8.5-12.6k-token
  chunks. That is twice the rows needed, read in roughly the time the ~1.7 s forward it was meant to hide behind takes.
* The read is cold, about 130k rows/s at QD 16. The host keeps ~3 GiB available and the 47.7 GiB table does not stay
  in the page cache.
* One chunk is TWO gathers (the wavefront's range A, then B), but H32's ring holds one read for one gather.

THE MECHANISM HERE, on a rank where ``ple_admission_wanted`` is False and ``FLLIPER_QWEN4_PLE_AHEAD`` is on (default):

* SPANS. A span is the rows of one token range ``[start, end)`` of one request. The rows are hashed on the host with
  the layer's own n-gram hash (the H32 mirror) and read into one slot of a ring of ``FLLIPER_QWEN4_PLE_AHEAD_SLOTS``
  page-locked memfd slots. Each slot holds one chunk (the static chunk size, so the ring never remaps).
* WHO POSTS. ``publish_ple_next_chunk`` runs in the scheduler before the forward and posts three kinds of span:
  - this forward's own chunk (``cur``), read from the publish on rather than from the gather;
  - the next ``FLLIPER_QWEN4_PLE_AHEAD_CHUNKS`` chunks at the EFFECTIVE width (``next``);
  - the first chunk at intake (``admit``). The scheduler names its start with the read-only prefix peek, the same walk
    the D match probe uses.
* WHO READS. A background thread (``ple-ahead``) reads spans in priority order: a waited-on span first, then ``cur``,
  then ``next`` k, then ``admit``. It reads in pieces of ``FLLIPER_QWEN4_PLE_AHEAD_PIECE_ROWS`` rows, in TOKEN order,
  so range A's rows land before range B's. Each piece is one gather of the existing pread worker processes, and the
  workers hold one read at a time; ``_LockedProcs`` serializes the thread and the gather's own reads.
* THE GATHER. Each gather (A, then B, or one gather for a sequential chunk) maps its rows onto the forward's layout:
  - it waits only for the rows of its own span;
  - it compares every row with the prediction and reads the rows that differ on the spot;
  - it reads rows no span covers into the H32 scratch slots;
  - then it copies with one H2D per segment.
  Bytes are those of the serial gather (same keys, same zero rows); correctness never rests on a prediction.
* PLE-QD. The workers open the files ``POSIX_FADV_RANDOM`` and announce each task's pages with ``POSIX_FADV_WILLNEED``
  (``qwen4_exp_ple_pread_worker._willneed``), so a cold read runs at the device's queue depth instead of threads x 1.

INSTRUMENT. Every gather logs ``FORMHP-PLE-WAIT`` beside its ``PLE-PREFETCH`` line (same fields as H32's, so its
parsers keep working). ``wait_ms`` is the host time the forward stood on the table, a span wait plus on-the-spot reads;
the target is 0. ``chunk_wait_ms`` sums the forward's gathers, and ``lead_ms`` is how long before the gather its span
was posted.

Host RAM: AHEAD_SLOTS x (static chunk x rows per token x row bytes), page-locked. For 16384 x 16 x 160-320 B that is
40-80 MiB a slot, allocated as spans need them. The table itself is never pinned.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import List, Optional, Tuple

import torch

from flliper.srt.environ import envs
from flliper.srt.models import qwen4_exp_ple_prefetch as _pf
from flliper.srt.pdflip.abort_match import rid_hit as _abort_rid_hit
from flliper.srt.pdflip import rank_timing as _rank_timing

logger = logging.getLogger(__name__)

MARK = "FORMHP-PLE-WAIT"
#: an admission older than this is dropped (H43's TTL)
PLE_AHEAD_ADMIT_TTL_S = 300.0
#: a cur/next span of a request that is absent from this many published forwards is dropped
PLE_AHEAD_IDLE_FORWARDS = 4
_PRIO_URGENT = -1
_PRIO_ADMIT = 10
#: a gather never waits longer than this for its span (a stuck read): it then reads the rows itself, named
PLE_AHEAD_WAIT_MAX_S = 20.0
#: qwen-1224 (FORMHP-PLE-INTAKE): 1 (default) = the intake reads what a prompt's first pass can take, and a span whose forward is past holds no slot; 0 = as before (a boot switch, also in the
#: runtime switch file). WHAT WAS SEEN (start 16e, 5184b5a4d5, 24.12.2026): 11 of 21 prompts of 8 192 tokens and more stood at the table in their FIRST pass, 237 ms the median, 657 the longest; no
#: later pass ever did. A prompt of 196 309 tokens behind a question of 896 had 896 of them read at its intake -- the width of the pass before --, its ranges B and C waited 129 + 79 ms.:
#: "skipped:no_slot", 325 of 557 intakes: a short question's rows come by the small path, so its intake's span was never "used" and kept one of the four slots for the TTL's 300 s.
INTAKE_ENV = "FLLIPER_FORMHP_PLE_INTAKE"


def intake_on() -> bool:
    return str(os.environ.get(INTAKE_ENV, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


class _LockedProcs:
    """The pread worker processes, shared by the read-ahead thread and the gather thread: the workers take ONE read at
    a time (``PlePreadProcs._inflight``), so every submit .. join pair and every remap holds ``lock``."""

    def __init__(self, inner: _pf.PlePreadProcs) -> None:
        self._inner = inner
        self.lock = threading.Lock()
        self._holder: Optional[int] = None

    # -- read-through ------------------------------------------------------------
    @property
    def n_procs(self) -> int:
        return self._inner.n_procs

    @property
    def slot_fds(self):
        return self._inner.slot_fds

    @property
    def slot_bytes(self):
        return self._inner.slot_bytes

    def pids(self):
        return self._inner.pids()

    # -- serialized -----------------------------------------------------------------
    def read(self, slot: int, dest: torch.Tensor, keys: torch.Tensor) -> Tuple[float, float]:
        """One read, start to end. Returns (seconds waited for the lock, read seconds of the slowest worker)."""
        t = time.monotonic()
        with self.lock:
            got = time.monotonic() - t
            seq = self._inner.submit(slot, dest, keys)
            return got, self._inner.join(seq)

    def submit(self, slot: int, dest: torch.Tensor, keys: torch.Tensor, step: int = 0) -> int:
        """H32's API (the small path): the lock is held until this thread's ``join``."""
        self.lock.acquire()
        try:
            seq = self._inner.submit(slot, dest, keys, step)
        except BaseException:
            self.lock.release()
            raise
        self._holder = threading.get_ident()
        return seq

    def join(self, seq: int) -> float:
        try:
            return self._inner.join(seq)
        finally:
            if self._holder == threading.get_ident():
                self._holder = None
                self.lock.release()

    def ready(self, seq: int) -> bool:
        return self._inner.ready(seq)

    def map_slot(self, slot: int, nbytes: int) -> None:
        with self.lock:
            self._inner.map_slot(slot, nbytes)

    def close(self) -> None:
        self._inner.close()


class _Span:
    __slots__ = ("rid", "start", "end", "tokens", "lead", "kind", "prio", "t_post", "k", "ids", "rows", "done",
                 "dead", "idle", "order", "keys", "used", "spent", "last")

    def __init__(self, rid, start, end, tokens, lead, kind, prio, k, order):
        self.rid, self.start, self.end = str(rid), int(start), int(end)
        self.tokens, self.lead, self.kind, self.prio = tokens, int(lead), kind, int(prio)
        self.t_post = time.monotonic()
        self.k = int(k)  # ring index
        self.ids: Optional[torch.Tensor] = None  # predicted row ids (set by the thread)
        self.keys: Optional[torch.Tensor] = None
        self.rows = 0  # target rows = (end - start) x rows per token
        self.done = 0  # rows read, a prefix in token order
        self.dead = False
        self.idle = 0
        self.order = int(order)
        self.used = False  # a gather took rows from it
        self.spent = False  # qwen-1224: the forward it was read for has its rows: the next post may have the slot (behind the copy to the card)
        self.last = False  # qwen-1224: a forward was published that ends with it or behind it

    def covers(self, t: int) -> bool:
        return self.start <= t < self.end


class PleAheadGather(_pf.PlePrefetchGather):
    """:class:`PlePrefetchGather` whose large gathers read ahead (module docstring). The small path (``gather_small``,
    NF-PLE-SMALL) is the parent's; its reads go through the same serialized workers."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._n_ring = max(1, int(envs.FLLIPER_QWEN4_PLE_AHEAD_SLOTS.get()))
        self._piece = max(256, int(envs.FLLIPER_QWEN4_PLE_AHEAD_PIECE_ROWS.get()))
        self._slots.extend(_pf._Slot() for _ in range(self._n_ring))
        self._owner: List[Optional[_Span]] = [None] * self._n_ring
        self._spans: List[_Span] = []
        self._cv = threading.Condition(threading.Lock())
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self._err: Optional[BaseException] = None
        self._reading_k = -1
        self._order = 0
        self._vocab: Optional[tuple] = None
        self._H: Optional[int] = None  # rows per token
        self._cap_tokens = 0
        self._width = 0
        self._layout: Optional[tuple] = None
        self._cursor = 0
        self._part = 0
        self._fwd_wait_s = 0.0
        self._scratch_k = 0
        self.stats.update({"ahead_posted": 0, "ahead_no_slot": 0, "ahead_hit_rows": 0, "ahead_spot_rows": 0,
                           "ahead_uncovered_rows": 0, "ahead_wait_s": 0.0, "ahead_pieces": 0, "admits": 0})
        _pf._AHEAD_SINKS.append(self)
        if envs.FLLIPER_QWEN4_PLE_AHEAD_ADMIT.get():
            from flliper.srt.models import qwen4_exp_ple_admit as _admit

            _admit._SINKS.append(self)

    # -- lifecycle ---------------------------------------------------------------------------------------------------
    def _ring_k(self, i: int) -> int:
        return _pf.PLE_PREFETCH_DEPTH + int(i)

    def _ensure_workers(self):
        if self._workers is None:
            inner = _pf.PlePreadProcs(
                self._files,
                self._table.row_bytes,
                depth=_pf.PLE_PREFETCH_DEPTH + self._n_ring,
                procs=self._n_procs,
                threads=self._threads,
                delay_s=self._delay_s,
            )
            self._workers = _LockedProcs(inner)
            self._thread = threading.Thread(target=self._run, name="ple-ahead", daemon=True)
            self._thread.start()
            logger.info(
                "PLE-PREFETCH on: %d pread worker processes x %d threads (pids %s), %d shared slots (H32 %d + ahead "
                "ring %d), PLE-AHEAD: this forward's chunk read from its publish, %d next chunk(s), the intake's "
                "first chunk; pieces of %d rows on thread ple-ahead; workers direct=%s fadv_random=%s willneed=%s",
                inner.n_procs, self._threads, inner.pids(), _pf.PLE_PREFETCH_DEPTH + self._n_ring,
                _pf.PLE_PREFETCH_DEPTH, self._n_ring, int(envs.FLLIPER_QWEN4_PLE_AHEAD_CHUNKS.get()), self._piece,
                bool(envs.FLLIPER_QWEN4_PLE_PREAD_DIRECT.get()),
                bool(envs.FLLIPER_QWEN4_PLE_PREAD_FADV_RANDOM.get()), bool(envs.FLLIPER_QWEN4_PLE_PREAD_WILLNEED.get()),
            )
        return self._workers

    def _disable(self) -> None:
        with self._cv:
            self._stop = True
            for sp in self._spans:
                sp.dead = True
            self._spans = []
            self._owner = [None] * self._n_ring
            self._cv.notify_all()
        if self in _pf._AHEAD_SINKS:
            _pf._AHEAD_SINKS.remove(self)
        from flliper.srt.models import qwen4_exp_ple_admit as _admit

        if self in _admit._SINKS:
            _admit._SINKS.remove(self)
        w, t = self._workers, self._thread
        if t is not None and t is not threading.current_thread():
            # a piece in flight finishes (at most one piece); only then are the worker pipes closed -- never a pipe
            # closed under a thread still reading it (its fd number could be reused under the read)
            t.join(timeout=10.0)
            if t.is_alive() and w is not None:
                w.close()  # hung workers: closing their stdin ends them, the thread's read then fails and it exits
                t.join(timeout=5.0)
        self._thread = None
        super()._disable()  # unmaps every slot (H32's and the ring's); the workers are already gone

    # -- the hasher -----------------------------------------------------------------------------------------------------
    def _hash_ready(self) -> bool:
        r = getattr(self._hasher, "ple_hash_ready", None)
        return True if r is None else bool(r())

    def _rows_per_token(self) -> Optional[int]:
        if self._H is None and self._hash_ready():
            probe = self._hasher(torch.zeros(4, dtype=torch.int64), 0)
            self._H = max(1, int(probe.numel()) // 4)
        return self._H

    # -- posting (scheduler thread) -----------------------------------------------------------------------------
    def on_publish(self, hint: _pf.PleChunkHint) -> None:
        """``publish_ple_next_chunk``, before the forward: retire what this forward has passed, post its reads."""
        if self._disabled or hint is None:
            return
        if hint.cap:
            self._cap_tokens = max(self._cap_tokens, int(hint.cap))
        if hint.chunk_size:
            self._width = int(hint.chunk_size)
        with self._cv:
            self._retire(hint.layout)
            for rid, _c0, c1 in hint.layout or ():       # (a pass whose rows come without a gather of ours tells :meth:`_spend` nothing: its spans go at the next pass)
                for sp in self._spans:
                    if sp.rid == rid and sp.end <= c1:
                        sp.last = True
        if self._vocab is None or self._rows_per_token() is None or not hint.ahead:
            return  # no large gather ran in this process yet: the gathers read for themselves
        for kind, rid, s, e, tokens, lead, prio in hint.ahead:
            self._post(kind, rid, s, e, tokens, lead, prio)

    def _retire(self, layout) -> None:
        """Spans the forward has passed (a request's span ending at or before its chunk's start) and spans of
        requests that left. Called under ``_cv``."""
        now = time.monotonic()
        died = False
        at = {}
        for rid, c0, _c1 in layout or ():
            at.setdefault(rid, c0)
        keep = []
        for sp in self._spans:
            if sp.dead:
                died = True
                continue
            if sp.rid in at:
                sp.idle = 0
                if sp.end <= at[sp.rid]:
                    sp.dead = True
            elif sp.used or sp.spent or (sp.last and intake_on()):
                # served, and its request is not in this batch: its prefill moved on or ended (a single-chunk
                # request's span would otherwise hold its slot for the TTL / idle forwards and starve the ring)
                sp.dead = True
            elif sp.kind == "admit":
                if now - sp.t_post > PLE_AHEAD_ADMIT_TTL_S:
                    sp.dead = True
            else:
                sp.idle += 1
                if sp.idle > PLE_AHEAD_IDLE_FORWARDS:
                    sp.dead = True
            if not sp.dead:
                keep.append(sp)
            else:
                died = True
        self._spans = keep
        if died:
            # formhp-plecpu-1027 PLE-CPU: a gather may be waiting on a span that just died (``_wait_rows`` no longer polls)
            self._cv.notify_all()

    def read_from(self, rid: str, start: int) -> int:
        """Tokens of ``rid`` from ``start`` on whose rows lie in the ring by now, without a hole."""
        H, t = int(self._H or 0), int(start)
        if H <= 0:
            return 0
        with self._cv:
            for sp in sorted((x for x in self._spans if x.rid == str(rid) and not x.dead), key=lambda x: x.start):
                if sp.covers(t):
                    t = max(t, sp.start + (sp.done // H if sp.ids is not None else 0))
                    if t < sp.end:
                        break
        return t - int(start)

    def _spend_when_done(self) -> None:
        if self._layout and self._cursor >= sum(c1 - c0 for _r, c0, c1 in self._layout) * int(self._H or 1):      # the last range of the pass has its rows
            self._spend()

    def _free_ring(self, prio: int) -> Optional[int]:
        """A ring index no live span owns, whose last H2D is done and that the thread is not reading into; else the
        index of a lower-priority span not yet waited on (evicted). Called under ``_cv``."""
        live = {sp.k for sp in self._spans if not sp.dead and not sp.spent}
        for i in range(self._n_ring):
            k = self._ring_k(i)
            if i not in live and k != self._reading_k and _pf._slot_free(self._slots[k]):
                for sp in [x for x in self._spans if x.k == i]:      # (spent: nobody asks for its rows any more)
                    sp.dead = True
                    self._spans.remove(sp)
                return i
        victim = None
        for sp in self._spans:
            k = self._ring_k(sp.k)
            if sp.prio > prio and sp.prio != _PRIO_URGENT and k != self._reading_k and _pf._slot_free(self._slots[k]):
                if victim is None or (sp.prio, -sp.order) > (victim.prio, -victim.order):
                    victim = sp
        if victim is None:
            return None
        victim.dead = True
        self._spans.remove(victim)
        self._cv.notify_all()  # formhp-plecpu-1027: a waiter on the victim re-reads its state (no poll any more)
        self.stats["ahead_evicted"] = self.stats.get("ahead_evicted", 0) + 1
        return victim.k

    def _post(self, kind, rid, s, e, tokens, lead, prio) -> str:
        """Post the part of ``[s, e)`` of ``rid`` that no live span covers yet (``tokens`` = lead + [s, e)). A range wider than a slot (a pass of 24 576 or 32 768 rows, formhp_piece) takes as many
        as it needs -- the slots keep the size of the scheduler's static chunk --, and what lies behind a part that is read already is posted, too. -> the first part's verdict."""
        base, end, said = int(s) - int(lead), int(e), ""
        while True:
            v, s = self._post_part(kind, rid, int(s), end, tokens, base, prio)
            said = said or v
            if v != "posted" or s >= end or not intake_on():
                return said

    def _post_part(self, kind, rid, s: int, e: int, tokens, base: int, prio) -> Tuple[str, int]:
        """The first part of ``[s, e)`` nobody covers, as much of it as one slot takes. -> (verdict, where it ends)"""
        H = self._H
        with self._cv:
            for sp in sorted((x for x in self._spans if x.rid == rid and not x.dead), key=lambda x: x.start):
                if sp.covers(s):
                    s = sp.end
                elif s < sp.start < e:
                    e = sp.start
            if e <= s:
                return "covered", e
            i = self._free_ring(prio)
            if i is None:
                self.stats["ahead_no_slot"] += 1
                return "skipped:no_slot", s
            # the slot as it IS (sized by the gather thread, never remapped while a span owns it)
            cap_rows = int(self._slots[self._ring_k(i)].rows)
            if cap_rows // H < e - s:
                e = s + cap_rows // H
            if e <= s:
                return "skipped:slot", s
            new_lead = min(s, _pf.PLE_PREFETCH_LEAD_TOKENS)
            lo = (s - new_lead) - base
            if lo < 0:
                return "skipped:lead", s
            sp = _Span(rid, s, e, tokens[lo : lo + new_lead + (e - s)], new_lead, kind, prio, i, self._order)
            sp.rows = (e - s) * H
            self._order += 1
            self._owner[i] = sp
            self._spans.append(sp)
            self.stats["ahead_posted"] += 1
            self._cv.notify_all()
        return "posted", e

    def _spend(self) -> None:
        """qwen-1224 (FORMHP-PLE-INTAKE): this forward's gathers have run, so the spans that end inside it have done what they were read for -- the ones no gather took rows from included (a short question's
        rows come by the small path). The next post may have their slots, once their copies to the card are through (:meth:`_free_ring`)."""
        if not self._layout or not intake_on():
            return
        with self._cv:
            for rid, _c0, c1 in self._layout:
                for sp in self._spans:
                    if sp.rid == rid and sp.end <= c1:
                        sp.spent = True

    def _slot_rows(self) -> int:
        """Rows of one ring slot: the static chunk (the effective width as long as nobody named it) x rows per token. A wider pass takes several slots (:meth:`_post`)."""
        return max((self._cap_tokens or self._width) if intake_on() else max(self._cap_tokens, self._width), _pf.PLE_SMALL_CUR_TOKENS) * int(self._H or 1)

    # -- H43's sink API (qwen4_exp_ple_admit: admit_ple_request / drop_ple_admission / note_ple_batch) -----------
    def admit(self, rid: str, ids, chunk_size: Optional[int], *, dormant: bool = False, source: str = "queue",
              start: int = 0) -> str:
        """The intake's first chunk (the scheduler's prefix peek names ``start``). Read at the lowest priority:
        never before a running chunk's own rows."""
        if self._disabled:
            return "skipped:disabled"
        if self._vocab is None or self._rows_per_token() is None:
            return "skipped: no prefill gather in this process yet"
        n = len(ids)
        start = max(0, int(start))
        # qwen-1224: the scheduler names what the first pass can take (Scheduler._ple_first_width); the width of the pass before says nothing about it
        width = int((chunk_size or self._width) if intake_on() else (self._width or chunk_size) or 0)
        if start >= n or width <= 0:
            return "skipped:nothing"
        end = min(n, start + width)
        lead = min(start, _pf.PLE_PREFETCH_LEAD_TOKENS)
        tokens = _pf._as_int64(ids[start - lead : end])
        v = self._post("admit", rid, start, end, tokens, lead, _PRIO_ADMIT)
        self.stats["admits"] += 1
        logger.info("PLE-AHEAD admit rid=%s start=%d end=%d tokens=%d source=%s verdict=%s",
                    rid, start, end, end - start, source, v)
        return f"ahead:{v}"

    def drop(self, rid: Optional[str], *, abort_all: bool = False, reason: str = "abort") -> int:
        n = 0
        with self._cv:
            for sp in self._spans:
                if not sp.dead and (abort_all or (rid is not None and _abort_rid_hit(sp.rid, rid))):
                    sp.dead = True
                    n += 1
            self._spans = [sp for sp in self._spans if not sp.dead]
            self._cv.notify_all()
        return n

    def forget_served(self, batch: tuple) -> None:
        """H43 hook: the spans retire at ``on_publish``."""
        return None

    def prewarm(self, *, vocab_start: int, vocab_end: Optional[int]) -> str:
        """The vocab range and the hash constants before the first gather (the first intake can then read)."""
        if self._disabled:
            return "disabled"
        end = self._table.total_rows if vocab_end is None else vocab_end
        self._vocab = (int(vocab_start), int(end))
        warm = getattr(self._hasher, "ple_hash_warm", None)
        if warm is not None:
            warm()
        self._ensure_workers()
        return "warm"

    # -- the read-ahead thread ------------------------------------------------------------------------------------
    def _pick(self) -> Optional[_Span]:
        best = None
        for sp in self._spans:
            if sp.dead or (sp.ids is not None and sp.done >= sp.rows):
                continue
            if best is None or (sp.prio, sp.order) < (best.prio, best.order):
                best = sp
        return best

    def _run(self) -> None:
        try:
            while True:
                with self._cv:
                    sp = None
                    while not self._stop:
                        sp = self._pick()
                        if sp is not None:
                            break
                        # formhp-plecpu-1027 PLE-CPU: no timeout -- work for this thread appears only through ``_post``
                        # (notify_all under ``_cv``) and a stop only through ``_disable`` (set + notify_all under
                        # ``_cv``); the predicate is re-read under the lock, so no wake-up is lost. The 1.0 s poll woke an
                        # idle thread (GIL, a scheduler-process thread) every second for nothing.
                        self._cv.wait()
                    if self._stop:
                        return
                    k = self._ring_k(sp.k)
                    vocab = self._vocab
                if sp.ids is None:
                    try:
                        self._hash_span(sp, k, vocab)
                    except Exception as exc:  # noqa: BLE001 -- one span's hash: that span is read by its gathers
                        with self._cv:
                            sp.dead = True
                            self._cv.notify_all()
                        self.stats["ahead_hash_failed"] = self.stats.get("ahead_hash_failed", 0) + 1
                        logger.warning("PLE-AHEAD rid=%s span [%d, %d): hash failed (%s: %s), its gathers read it",
                                       sp.rid, sp.start, sp.end, type(exc).__name__, str(exc)[:160])
                    continue
                r0 = sp.done
                r1 = min(sp.rows, r0 + self._piece)
                with self._cv:
                    if sp.dead:
                        continue
                    self._reading_k = k
                try:
                    self._workers.read(k, torch.arange(r0, r1), sp.keys[r0:r1])
                finally:
                    with self._cv:
                        self._reading_k = -1
                with self._cv:
                    sp.done = r1
                    self.stats["ahead_pieces"] += 1
                    self._cv.notify_all()
        except BaseException as exc:  # noqa: BLE001 -- named; the gathers fall back to the serial gather
            with self._cv:
                if not self._stop:
                    self._err = exc
                    logger.error("PLE-AHEAD thread stopped (%s: %s); the next gather falls back to the serial "
                                 "gather", type(exc).__name__, str(exc)[:200])
                self._cv.notify_all()

    def _hash_span(self, sp: _Span, k: int, vocab: tuple) -> None:
        """The span's predicted row ids and keys (the layer's hash on the host), on the thread."""
        ids = self._hasher(sp.tokens, sp.lead).to(torch.int64).reshape(-1)
        if int(ids.numel()) != sp.rows or self._slots[k].bytes is None or self._slots[k].rows < sp.rows:
            with self._cv:
                sp.dead = True  # the hash does not match the span's token count: its gathers read for themselves
                self._cv.notify_all()
            return
        n_in = (ids >= vocab[0]) & (ids < vocab[1]) & (ids < self._table.total_rows)
        keys = _pf.ple_row_keys(ids, n_in, self._table, self._file_index)
        with self._cv:
            sp.keys, sp.ids = keys, ids
            self._cv.notify_all()

    # -- the gather ---------------------------------------------------------------------------------------------------------
    def _queue_next(self, hint, k: int, vocab: tuple, w) -> str:
        """H32's next-chunk read: posted by ``on_publish`` here (the small path calls this)."""
        return "ahead"

    def _ensure_ring(self) -> None:
        """Every ring slot sized to one static chunk (page-locked, mapped by the workers) -- once, on the gather
        thread (the CUDA registration belongs to the device's thread); never remapped later."""
        rows = self._slot_rows()
        for i in range(self._n_ring):
            k = self._ring_k(i)
            if self._slots[k].rows < rows and self._owner_free(i):
                self._ensure_rows(k, rows)
        with self._cv:
            self._cv.notify_all()

    def _owner_free(self, i: int) -> bool:
        with self._cv:
            return all(sp.dead or sp.spent or sp.k != i for sp in self._spans) and self._reading_k != self._ring_k(i)

    def _find(self, rid: str, t: int) -> Tuple[Optional[_Span], int]:
        """The live span of ``rid`` that covers token ``t``, else (None, the next span's start or -1)."""
        nxt = -1
        with self._cv:
            for sp in self._spans:
                if sp.dead or sp.rid != rid:
                    continue
                if sp.covers(t):
                    return sp, -1
                if sp.start > t and (nxt < 0 or sp.start < nxt):
                    nxt = sp.start
        return None, nxt

    def _segments(self, cur: int, n: int) -> List[tuple]:
        """Rows ``[cur, cur + n)`` of this forward's layout -> (lo, hi, span or None, first row in the span), lo/hi
        relative to this gather."""
        H = self._H
        if not self._layout or not H:
            return [(0, n, None, 0)]
        segs = []
        pos = 0
        end = cur + n
        for rid, c0, c1 in self._layout:
            prow = (c1 - c0) * H
            lo, hi = max(cur, pos), min(end, pos + prow)
            r = lo
            while r < hi:
                t = c0 + (r - pos) // H
                sp, nxt = self._find(rid, t)
                if sp is not None:
                    srow = (t - sp.start) * H + (r - pos) % H
                    take = min(hi - r, sp.rows - srow)
                    segs.append((r - cur, r - cur + take, sp, srow))
                else:
                    stop = hi if nxt < 0 else min(hi, pos + (nxt - c0) * H)
                    take = max(1, stop - r)
                    segs.append((r - cur, r - cur + take, None, 0))
                r += take
            pos += prow
        tail = max(0, pos - cur)
        if tail < n:
            segs.append((tail, n, None, 0))
        return [s for s in segs if s[1] > s[0]]

    def _wait_rows(self, sp: _Span, upto: int) -> Tuple[float, bool, bool]:
        """Block until ``sp`` has ``upto`` rows. Returns (seconds waited, rows ready, ready without a wait)."""
        with self._cv:
            if sp.ids is not None and sp.done >= upto and not sp.dead:
                return 0.0, True, True
            sp.prio = _PRIO_URGENT
            self._cv.notify_all()
            t = time.monotonic()
            while not (sp.dead or self._err is not None or self._stop or (sp.ids is not None and sp.done >= upto)):
                if time.monotonic() - t > PLE_AHEAD_WAIT_MAX_S:
                    sp.dead = True
                    self.stats["ahead_wait_timeout"] = self.stats.get("ahead_wait_timeout", 0) + 1
                    logger.error("PLE-AHEAD rid=%s span [%d, %d) not read after %.0f s (done %d of %d rows): "
                                 "dropped, the gather reads its rows itself", sp.rid, sp.start, sp.end,
                                 PLE_AHEAD_WAIT_MAX_S, sp.done, sp.rows)
                    break
                # formhp-plecpu-1027 PLE-CPU: no 0.5 s poll. Every writer of the predicate (rows read, hash done/failed,
                # span dead: retire/evict/drop/disable, error, stop) notifies under ``_cv``; the wait is bounded by the
                # remaining PLE_AHEAD_WAIT_MAX_S so a stuck read is still dropped after that long, as before.
                self._cv.wait(max(0.001, PLE_AHEAD_WAIT_MAX_S - (time.monotonic() - t)))
            if self._err is not None:
                raise _pf.PleWorkerLost(f"PLE-AHEAD thread failed: {self._err}")
            return time.monotonic() - t, (not sp.dead and sp.ids is not None and sp.done >= upto), False

    def _gather_into(self, flat_ids, out, vocab_start, vocab_end, small_launch=None):
        from flliper.srt.layers.prefill_timing import log_ple_gather
        from flliper.srt.models.qwen4_exp_ple_table import note_ple_prefill_rows

        t0 = time.monotonic()
        if self._err is not None:
            raise _pf.PleWorkerLost(f"PLE-AHEAD thread failed: {self._err}")
        hint = _pf.take_ple_next_chunk(self._last_gen)
        if hint is not None:
            self._last_gen = hint.gen
            self._rest = None
            self._layout, self._cursor, self._part, self._fwd_wait_s = hint.layout, 0, 0, 0.0
        if small_launch is not None:
            got = self._gather_small_into(flat_ids, out, vocab_start, vocab_end, hint, small_launch, t0)
            if got is not None:
                self._cursor += int(flat_ids.numel())
                self._spend_when_done()
            return got
        self._harvest_small()
        ids = flat_ids.detach().reshape(-1).cpu().to(torch.int64)
        n = int(ids.numel())
        dim = self._table.embedding_dim
        if out.numel() != n * dim or (out.dim() >= 1 and out.shape[-1] != dim):
            raise ValueError(f"PLE pread gather: output {tuple(out.shape)} does not match {n} ids x {dim}")
        if n == 0:
            return out
        if vocab_end is None:
            vocab_end = self._table.total_rows
        vocab = (int(vocab_start), int(vocab_end))
        in_range = (ids >= vocab_start) & (ids < vocab_end) & (ids < self._table.total_rows)
        note_ple_prefill_rows(ids[in_range])  # fnFL2 H29a, as the serial gather
        w = self._ensure_workers()
        if self._vocab != vocab:
            with self._cv:
                if self._vocab is not None:
                    for sp in self._spans:  # a prediction keyed for another vocab range is never used
                        sp.dead = True
                    self._spans = []
                self._vocab = vocab
        warm = getattr(self._hasher, "ple_hash_warm", None)
        if warm is not None:
            warm()
        self._rows_per_token()
        if hint is not None and hint.cap:
            self._cap_tokens = max(self._cap_tokens, int(hint.cap))
        self._ensure_ring()

        span_wait_s = spot_s = lock_s = gather_s = 0.0
        hit = spot = uncovered = 0
        lead_s = -1.0
        srcs, ready = set(), "none"
        flat_out = out.reshape(n, dim)
        used = {}
        segs = self._segments(self._cursor, n)
        self._cursor += n
        for lo, hi, sp, srow in segs:
            m = hi - lo
            k = None
            if sp is not None:
                waited, ok, instant = self._wait_rows(sp, srow + m)
                span_wait_s += waited
                if ok:
                    k = self._ring_k(sp.k)
                    sp.used = True
                    srcs.add(sp.kind)
                    lead_s = max(lead_s, t0 - sp.t_post)
                    ready = ("yes" if instant else "no") if ready in ("none", "yes") else ready
                    pred = sp.ids[srow : srow + m]
                    miss = torch.nonzero(ids[lo:hi] != pred).flatten()
                    hit += m - int(miss.numel())
                    if miss.numel():
                        keys = _pf.ple_row_keys(ids[lo:hi][miss], in_range[lo:hi][miss], self._table, self._file_index)
                        tr = time.monotonic()
                        got, rs = w.read(k, miss + srow, keys)
                        spot_s += time.monotonic() - tr
                        lock_s += got
                        gather_s += rs
                        spot += int(miss.numel())
                        # invariant: slot row r holds the row of sp.ids[r] -- a later gather mapped onto these rows
                        # compares against what the slot really holds, never against the stale prediction
                        with self._cv:
                            sp.ids[srow + miss] = ids[lo:hi][miss]
            if k is None:
                # no span covers these rows (a first forward, a full ring, a request below the ahead size): read now
                k = self._scratch_k
                self._scratch_k = (self._scratch_k + 1) % _pf.PLE_PREFETCH_DEPTH
                self._slots[k].wait_copy()
                self._ensure_rows(k, m)
                srow = 0
                keys = _pf.ple_row_keys(ids[lo:hi], in_range[lo:hi], self._table, self._file_index)
                tr = time.monotonic()
                got, rs = w.read(k, torch.arange(m), keys)
                spot_s += time.monotonic() - tr
                lock_s += got
                gather_s += rs
                uncovered += m
            slot = self._slots[k]
            flat_out[lo:hi].copy_(self._rows_view(slot, srow + m)[srow:], non_blocking=out.is_cuda and slot.pinned)
            used[k] = slot
        if flat_out.data_ptr() != out.data_ptr():
            out.copy_(flat_out.reshape(out.shape))
        if out.is_cuda:
            for slot in used.values():
                slot.event = torch.cuda.Event()
                slot.event.record()

        self._spend_when_done()
        wait_s = span_wait_s + spot_s
        self._fwd_wait_s += wait_s
        wall = time.monotonic() - t0
        chunk = self._gathers
        if hint is None:
            hint = _pf._HINT
        if hint is not None and hint.cur_start >= 0 and hint.chunk_size > 0:
            chunk = hint.cur_start // hint.chunk_size
        part = self._part
        self._part += 1
        self._gathers += 1
        zero_rows = n - int(in_range.sum())
        read_rows = spot + uncovered
        src = "+".join(sorted(srcs)) if srcs else "none"
        if srcs and uncovered:
            src += "+spot"
        self.stats["gathers"] += 1
        self.stats["rows"] += n
        self.stats["hit_rows"] += hit
        self.stats["read_rows"] += read_rows
        self.stats["wait_s"] += wait_s
        self.stats["ahead_hit_rows"] += hit
        self.stats["ahead_spot_rows"] += spot
        self.stats["ahead_uncovered_rows"] += uncovered
        self.stats["ahead_wait_s"] += wait_s
        with self._cv:
            live = sum(1 for sp in self._spans if not sp.dead)
        _rank_timing.note_ple("prefill", wall * 1000.0, hit=hit, miss=read_rows, wait_ms=wait_s * 1000.0,
                              nbytes=read_rows * int(self._table.row_bytes))
        logger.info(
            "PLE-PREFETCH chunk=%d rows=%d ready=%s wait_ms=%.1f gather_ms=%.1f "
            "hit_rows=%d read_rows=%d host_ms=%.1f next=ahead:%d procs=%d src=%s",
            chunk, n, ready, wait_s * 1000.0, gather_s * 1000.0, hit, read_rows, wall * 1000.0, live, w.n_procs, src,
        )
        logger.info(
            "%s chunk=%d part=%d rows=%d wait_ms=%.1f span_wait_ms=%.1f spot_ms=%.1f lock_ms=%.1f hit_rows=%d "
            "spot_rows=%d uncovered_rows=%d src=%s ready=%s lead_ms=%.1f chunk_wait_ms=%.1f host_ms=%.1f "
            "(ms this gather's forward stood on the PLE table; target 0)",
            MARK, chunk, part, n, wait_s * 1000.0, span_wait_s * 1000.0, spot_s * 1000.0, lock_s * 1000.0, hit, spot,
            uncovered, src, ready, lead_s * 1000.0 if lead_s >= 0 else -1.0, self._fwd_wait_s * 1000.0,
            wall * 1000.0,
        )
        log_ple_gather(n, zero_rows, wall, w.n_procs * self._threads)
        return out


def ple_ahead_armed() -> bool:
    """A read-ahead gather lives in this process (the scheduler then names the intake's first-chunk start)."""
    return bool(_pf._AHEAD_SINKS) and envs.FLLIPER_QWEN4_PLE_AHEAD_ADMIT.get()


def table_read(rid: str, start: int) -> Optional[int]:
    """qwen-1224 (FORMHP-PIECE): the tokens of ``rid`` from ``start`` on whose rows of the table are read; None = nothing reads ahead in this process, the table sets a pass no limit."""
    for g in _pf._AHEAD_SINKS:
        return g.read_from(rid, start)
    return None


_PEEK_WARNED = [False]


def ple_ahead_intake_start(tree_cache, req, page_size: int = 1) -> Optional[int]:
    """Where ``req``'s first chunk starts: its usable prefix read off the tree WITHOUT touching it
    (``d_match_probe.peek_admission_match``, the D match probe's walk), floored to the page. None = unknown (the
    intake then reads nothing; the chunk's publish still reads it ahead of its gathers)."""
    try:
        from flliper.srt.pdflip import d_match_probe as _dmp

        ids = getattr(req, "origin_input_ids", None)
        if not ids or len(ids) < 2 or tree_cache is None:
            return None
        dev, host, _key = _dmp.peek_admission_match(tree_cache, ids, getattr(req, "extra_key", None), len(ids) - 1)
        s = int(dev) + int(host)
        page = max(1, int(page_size or 1))
        return max(0, min((s // page) * page, len(ids) - 1))
    except Exception as exc:  # noqa: BLE001 -- the intake read is an optimisation; named once
        if not _PEEK_WARNED[0]:
            _PEEK_WARNED[0] = True
            logger.warning("PLE-AHEAD intake: prefix peek unavailable (%s: %s); first chunks are read from their "
                           "publish", type(exc).__name__, str(exc)[:200])
        return None
