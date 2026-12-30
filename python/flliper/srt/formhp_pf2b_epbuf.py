# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-epbuf-1123 (70): the EPISODE BUFFER -- what the stage cards displace lies in pinned RAM while the episode stands, and nowhere else.

Plan 0a: item 2,
item 9 / 10,
item 14.

What was there (Z1B95 c31c54d716, 23.11.): a 3080's stage needs the rows of the layers it does not compute; the experts in them -- experts of the
5090's layers -- were OVERWRITTEN, read back from the form ring at the end ("SWITCH back ... ring 8041 ... 6572.0 ms", RawFill ~1.3 GiB/s per card), and
the 5090, which computes exactly these experts, streamed them out of the page cache meanwhile ("record reader ... gib=101.6 ... 5.0 GiB/s" = 20.4 s of a
37.3 s episode). The same bytes were thrown away on one card and fetched from disk for the other.

Now, on parts that exist:
* the buffer = ``formhp_formstore.PinnedBlock`` over a ``/dev/shm`` file, created by the 5090's process for ONE episode (in the background while the
  episode is prepared: fresh pinned RAM costs 5.5-7.1 GiB/s, measured 23.11.) and released at its end -- nothing is held for good;
* a record of it has the form ring's layout (``stride``, the codec's field offsets, the exact scale pair), so the 5090 lands it with the writer it has
  (``formhp_swap_cascade.land_records``);
* a 3080 SAVES its rows into records and LOADS them back with the swap engine's moves job (``formhp_swap_engine.run_moves``: one 2D copy per field and run
  of neighbouring rows, D2H / H2D by the copy engine) -- commanded as runs of the ROWS XPUT record (``formhp_peer_rows``; the seat word names the buffer);
* the 5090's stream asks :class:`EpBufStore` first: a saved expert comes H2D out of pinned RAM, every other one from the store it had.

Switch ``FLLIPER_FORMHP_PF2B_EPBUF`` (default on; 0 = the form ring / page cache as before). Whatever of it does not work -- the buffer
not ready, a card's save refused -- falls back per card to the ring, by name: no row is ever left without its expert.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-EPBUF"
ON_ENV = "FLLIPER_FORMHP_PF2B_EPBUF"
#: the seat word of an XPUT run that addresses the episode buffer instead of another card (formhp_peer_rows.xput_cells: seats 0..127)
SEAT_LOAD, SEAT_DROP, SEAT_META, SEAT_SAVE = 123, 124, 125, 126
SIDECARS = ("gs13_f32", "gs2_f32")
SHM_DIR = "/dev/shm"


def mode() -> str:
    """``FLLIPER_FORMHP_PF2B_EPBUF``: "off" (0, the DEFAULT since (75)), "episode" (1: made for every episode, released at its end), "keep" (made at the first
    episode of a boot and kept: pinned for good).

    WHY OFF BY DEFAULT (measured, a trial feature of my own that does not pay is switched off without asking). The mechanics work --
    Z1B98: SAVE / LOAD 23-24 GB/s per 3080, "SWITCH back ... back_ms=1302.0" instead of 6.9-15 s, the stream took 60.1 GiB out of pinned RAM,
    tok_s=1145. But MAKING the buffer for every episode costs more than it brings: 22 GiB take 7.0-7.9 s (fill 3.8-4.7 | register 2.9-3.2), a normal pass of
    the 5090 ran 11 s instead of 3 s meanwhile, the preparation took 20 s instead of 13 s, the first episode of a boot has none (the exact table: 3.6 s), and
    Z1C00: the normal path finished the 60k request (25.7 s) before the episode was ready at all. "keep" has none of these costs after the first
    episode, but pins ~22 GiB for good. That much is not everybody's to give, so it is no default."""
    v = str(os.environ.get(ON_ENV, "0")).strip().lower()
    if v in ("keep", "kept", "2"):
        return "keep"
    return "off" if v in ("", "0", "false", "off", "no") else "episode"


def on() -> bool:
    return mode() != "off"


def keep_on() -> bool:
    return mode() == "keep"


def is_buf_seat(seat: int) -> bool:
    return int(seat) in (SEAT_LOAD, SEAT_DROP, SEAT_META, SEAT_SAVE)


def default_token() -> int:
    """The buffer's name on this boot: the pid of the process that started the ranks (the 5090's and the 3080s' common parent) -- a stage card can look
    for the buffer before the host's first record names it (:func:`peer_preattach`). The META run still carries the token: a card whose parent is
    another process simply finds nothing early and attaches when the record comes."""
    return int(os.getppid())


def meta_path(token: int) -> str:
    return os.path.join(SHM_DIR, f"flliper-pf2b-epbuf-{int(token)}.json")


def data_path(token: int, episode: int) -> str:
    return os.path.join(SHM_DIR, f"flliper-pf2b-epbuf-{int(token)}-{int(episode)}.bin")


def mem_available_mib() -> int:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) >> 10
    except Exception:  # noqa: BLE001
        pass
    return -1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# HOST: the exact scale pairs of every expert (read once per boot)
# ---------------------------------------------------------------------------------------------------------------------------------------------

_EXACT: Dict[str, Any] = {}
_EXACT_LOCK = threading.Lock()


def exact_table(path: str, data_off: int, stride: int, n_layers: int, n_experts: int, exact_off: int) -> Any:
    """float32 ``[L, E, 2]``: the exact fp32 global-scale pair of every form record of ``path`` -- 8 bytes each, read ONCE per boot (24 576 small reads,
    kept in ~200 KiB), NaN where a read failed.

    WHY (formhp-pf2b-epbuf-1123 (72), Z1B96 / Z1B97 23.11.: "REFUSED (NACK) XPUT ... save: a block of this card does not fit the buffer's
    record layout (fields / widths / exact sidecars)", 0 rows saved in four episodes): a 3080's arena block carries NO exact sidecar (it computes with the
    rounded scale field; ``formhp_swap_cascade._block_exact_rows``: "NaN where the block has no sidecar"), so the card cannot write the record's exact
    pair. The 5090's stream needs it (it lands a record with a finite pair only -- a stale sidecar would be a wrong scale). The pair is a property of the
    expert, not of the card that holds it: the host writes it into the record from this table. With it a saved record is the form file's record."""
    import numpy as np

    key = f"{path}:{int(data_off)}:{int(stride)}:{int(exact_off)}"
    with _EXACT_LOCK:
        got = _EXACT.get(key)
        if got is not None:
            return got
        t0 = time.perf_counter()
        tab = np.full((int(n_layers), int(n_experts), 2), np.nan, np.float32)
        bad = 0
        fd = os.open(path, os.O_RDONLY)
        try:
            for l in range(int(n_layers)):
                for e in range(int(n_experts)):
                    b = os.pread(fd, 8, int(data_off) + (l * int(n_experts) + e) * int(stride) + int(exact_off))
                    if len(b) == 8:
                        tab[l, e] = np.frombuffer(b, np.float32)
                    else:
                        bad += 1
        finally:
            os.close(fd)
        _EXACT[key] = tab
        logger.info("%s the exact scale pairs of %d x %d experts read once for this boot in %.0f ms (%d finite, %d unreadable) -- a record a stage card saves "
                    "gets its pair from here", MARK, int(n_layers), int(n_experts), (time.perf_counter() - t0) * 1e3,
                    int(np.isfinite(tab).all(axis=2).sum()), bad)
        return tab


# ---------------------------------------------------------------------------------------------------------------------------------------------
# HOST: the buffer of one episode
# ---------------------------------------------------------------------------------------------------------------------------------------------

class EpBuf:
    """One episode's buffer in the 5090's process. ``offsets`` = the form codec's ``{field: (record offset, bytes)}``, ``exact_off`` = the record offset
    of the exact fp32 scale pair (8 B). Records are handed out card by card (:meth:`assign`); a card's records are visible to the stream only after its
    save was acked (:meth:`publish`)."""

    def __init__(self, n_records: int, stride: int, rec_bytes: int, offsets: Mapping[str, Tuple[int, int]], exact_off: int, *, episode: int,
                 token: Optional[int] = None, block: Any = None, exact: Any = None):
        self.n, self.stride, self.rec_bytes = int(n_records), int(stride), int(rec_bytes)
        self.offsets = {str(f): (int(o), int(b)) for f, (o, b) in offsets.items()}
        self.exact_off = int(exact_off)
        self.episode = int(episode)
        self.token = int(default_token() if token is None else token)
        self.path = data_path(self.token, self.episode)
        self.nbytes = self.n * self.stride
        self.next = 0
        self.cards: Dict[int, Tuple[int, int]] = {}                       # card -> (first record, records)
        self.where: Dict[int, Dict[Tuple[int, int], int]] = {}            # card -> {(layer, expert): record}
        self.live: Dict[Tuple[int, int], int] = {}                        # published: what the stream may take
        self.rows: Dict[int, List[Tuple[int, int, int]]] = {}             # card -> [(layer, row, record)]
        self.stats = {"served": 0, "served_bytes": 0, "not_finite": 0, "saved": 0, "loaded": 0, "exact_written": 0}
        #: float32 [L, E, 2] (:func:`exact_table`) or None: the exact pair of a published record is written from it (a card without sidecars wrote none)
        self.exact = exact
        self.alive = True
        self.t_make = 0.0
        self.t_fill = self.t_reg = 0.0
        self._own_file = False
        if block is None:
            from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

            try:
                os.unlink(self.path)
            except OSError:
                pass
            # FILL first, REGISTER after: the kernel gives the file its pages without any CUDA call (the scheduler thread's CUDA calls are not held up
            # by a multi-second registration that must fault every page in), then the registration only pins pages that are there
            t0 = time.perf_counter()
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.posix_fallocate(fd, 0, self.nbytes)
            finally:
                os.close(fd)
            self._own_file = True
            t1 = time.perf_counter()
            block = PinnedBlock.attach(self.path, self.nbytes)
            self.t_fill, self.t_reg = t1 - t0, time.perf_counter() - t1
            self.t_make = self.t_fill + self.t_reg
        self.blk = block
        tmp = meta_path(self.token) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"path": self.path, "nbytes": self.nbytes, "n": self.n, "stride": self.stride, "rec_bytes": self.rec_bytes,
                       "offsets": {f: list(v) for f, v in self.offsets.items()}, "exact_off": self.exact_off, "episode": self.episode}, fh)
        os.replace(tmp, meta_path(self.token))

    @property
    def pinned(self) -> bool:
        return bool(getattr(self.blk, "pinned", False))

    def assign(self, card: int, items: Sequence[Tuple[int, int, int]]) -> Optional[List[Tuple[int, int, int]]]:
        """``items`` = (layer, row, expert) of the rows card ``card`` saves -> [(layer, row, record)] in (layer, row) order (neighbouring rows get
        neighbouring records: the save is a few 2D copies), or None when the buffer has no room for all of them (nothing assigned: the card's rows
        are restored the way they were before this buffer existed)."""
        its = sorted((int(l), int(r), int(e)) for l, r, e in items)
        if not self.alive or self.next + len(its) > self.n:
            return None
        rec0 = self.next
        self.next += len(its)
        self.cards[int(card)] = (rec0, len(its))
        self.where[int(card)] = {(l, e): rec0 + i for i, (l, _r, e) in enumerate(its)}
        self.rows[int(card)] = [(l, r, rec0 + i) for i, (l, r, _e) in enumerate(its)]
        return list(self.rows[int(card)])

    def publish(self, card: int) -> int:
        """The card's save was acked: its records are what the 5090's stream takes from now on. -> records published."""
        w = self.where.get(int(card), {})
        if self.exact is not None and self.exact_off >= 0 and w:
            import numpy as np
            import torch

            view = self.blk.t
            for (l, e), idx in w.items():
                pair = self.exact[int(l), int(e)]
                if bool(np.isfinite(pair).all()):
                    o = idx * self.stride + self.exact_off
                    view[o:o + 8].view(torch.float32).copy_(torch.from_numpy(np.ascontiguousarray(pair)))
                    self.stats["exact_written"] += 1
        self.live.update(w)
        self.stats["saved"] += len(w)
        return len(w)

    def forget(self, card: int) -> None:
        """The card's save did not happen: nothing of it is served, nothing of it is loaded back."""
        for k in self.where.pop(int(card), {}):
            self.live.pop(k, None)
        self.rows.pop(int(card), None)
        self.cards.pop(int(card), None)

    def record(self, layer: int, expert: int) -> Any:
        """The pinned record of a published expert (a uint8 view of ``rec_bytes``), or None: not here, or its exact scale pair is not finite (the
        stream's landing would keep a stale scale for it -- it then comes from the store, as before)."""
        idx = self.live.get((int(layer), int(expert)))
        if idx is None or not self.alive:
            return None
        import torch

        r = self.blk.t[idx * self.stride: idx * self.stride + self.rec_bytes]
        if self.exact_off >= 0 and not bool(torch.isfinite(r[self.exact_off:self.exact_off + 8].view(torch.float32)).all()):
            self.live.pop((int(layer), int(expert)), None)
            self.stats["not_finite"] += 1
            return None
        return r

    def reset(self, episode: int) -> None:
        """A KEPT buffer at the next episode's begin (no row is out): the directory starts empty, the bytes and every process's mapping stay."""
        self.episode = int(episode)
        self.next = 0
        self.cards, self.where, self.live, self.rows = {}, {}, {}, {}
        self.stats = {k: 0 for k in self.stats}

    def release(self) -> None:
        if not self.alive:
            return
        self.alive = False
        self.live = {}
        try:
            os.unlink(meta_path(self.token))
        except OSError:
            pass
        rel = getattr(self.blk, "release", None)
        try:
            if callable(rel):
                rel()
        finally:
            self.blk = None
            if self._own_file:
                try:
                    os.unlink(self.path)
                except OSError:
                    pass

    def line(self) -> str:
        s = self.stats
        return (f"{MARK} episode={self.episode} buffer {self.nbytes >> 20} MiB ({self.n} records, pinned={int(self.pinned)}, made in {self.t_make * 1e3:.0f} ms"
                f"{f' = {self.nbytes / 2**30 / self.t_make:.1f} GiB/s' if self.t_make > 0 else ''} [fill {self.t_fill * 1e3:.0f} | register "
                f"{self.t_reg * 1e3:.0f}]) used {self.next} | saved {s['saved']} (exact pairs from the table: {s['exact_written']}) loaded {s['loaded']} | "
                f"the 5090's stream took {s['served']} record(s) = {s['served_bytes'] / 2**30:.1f} GiB out of it (exact pair not finite: {s['not_finite']})")


class Prep:
    """The buffer of an episode made on a thread of its own while the episode is prepared. ``get()`` -> the buffer, or None (not ready yet, or it could
    not be made: ``why``). Never raises; ``release()`` gives back whatever was made."""

    def __init__(self, make: Callable[[], EpBuf], episode: int = 0):
        self.buf: Optional[EpBuf] = None
        self.why = ""
        self.episode = int(episode)
        self.done = threading.Event()
        self._gone = False
        self.t0 = time.perf_counter()
        self.th = threading.Thread(target=self._run, args=(make,), name="pf2b-epbuf-make", daemon=True)
        self.th.start()

    def _run(self, make: Callable[[], EpBuf]) -> None:
        try:
            try:   # off the scheduler's core (a thread born on the scheduler thread inherits its cpu set)
                from flliper.srt import formhp_bg_pin as _bg

                _bg.pin_background_thread("pf2b-epbuf-make")
            except Exception:  # noqa: BLE001
                pass
            b = make()
            if self._gone:
                b.release()
            else:
                self.buf = b
        except Exception as exc:  # noqa: BLE001
            self.why = f"{type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("%s episode=%d the buffer could not be made (%s) -- the rows come from the form ring as before", MARK, self.episode, self.why)
        finally:
            self.done.set()

    def get(self) -> Optional[EpBuf]:
        b = self.buf
        return b if (self.done.is_set() and b is not None and b.alive) else None

    def release(self) -> None:
        self._gone = True
        b, self.buf = self.buf, None
        if b is not None:
            b.release()


def ring_prefetch(ring: Any, tier_of: Any, host_layers: Sequence[int], card_tiers: Sequence[int], skip_layers: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """formhp-pf2b-ringfirst-1123 (73): while the episode is prepared, the records of the 5090's layers that NO Marlin card holds (the V100s', the CPU
    tier's) are read into the shared form ring in the background -- as many as it has slots for without evicting a kept record (``FormStore.prefetch``:
    its own readers, never a kept slot) -- and kept there until the episode's end. ``skip_layers`` first go last (the layers the stream's own reader
    warms). -> the keys whose reads were started (the caller adds them to the ring's keep set and takes them out again at the end)."""
    keys = ring_candidates(tier_of, host_layers, card_tiers, skip_layers)
    with ring.lock:
        todo = [k for k in keys if ring.has(*k) and k not in ring.lru]
    n = int(ring.prefetch(todo)) if todo else 0
    return todo[:n]


def ring_candidates(tier_of: Any, host_layers: Sequence[int], card_tiers: Sequence[int], skip_layers: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """The (layer, expert) keys of the 5090's layers that none of ``card_tiers`` holds, in the order they are read in (``skip_layers`` last)."""
    import numpy as np

    T = np.asarray(tier_of)
    marlin = {int(t) for t in card_tiers}
    skip = [int(l) for l in skip_layers]
    order = [int(l) for l in host_layers if int(l) not in skip] + [int(l) for l in host_layers if int(l) in skip]
    keys: List[Tuple[int, int]] = []
    for l in order:
        row = T[l]
        keys += [(l, int(e)) for e in np.flatnonzero(~np.isin(row, list(marlin))).tolist()]
    return keys


#: formhp-pf2b-fillmarlin-1125 (220): the fill ahead asks for the MARLIN stage cards only (default on; 0 = every stage card counts as a holder, as before)
FILL_MARLIN_ENV = "FLLIPER_FORMHP_PF2B_FILL_AHEAD_MARLIN"


def fill_marlin_on() -> bool:
    return str(os.environ.get(FILL_MARLIN_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def fill_ahead_cards(stages: Sequence[Any], v100_cards: Any) -> Tuple[List[Any], List[Any]]:
    """formhp-pf2b-fillmarlin-1125 (220): whose rows does the placement fill "from the ring"? -> (the stage cards the MARLIN ring fills, the others).

    (115) reads ahead "the experts of the stage cards' layers that neither the 5090 nor a stage card holds (the V100s', the CPU tier's)". Since the
    V100 are stage cards themselves (five cards) the caller's set of holders named their tiers too -- and a V100 holds its experts in ITS form
    (1Cat NVFP4): it can hand none of them to a 3080, whose rows take Marlin records. Z1D24 (66e57a5681), every episode alike:
    "FILL ahead: 785 record(s) ... 0 of them not in the ring", then "WHERE card=1 ... own=1221 peer2=1222 peer4=654 cpu=643 peer3=452 host=416 |
    card=2 ... peer4=679 peer3=467 cpu=9", "FILL card=rank1 ... rows=1749 ... mib=4611.9 wall_ms=2052.6 gib_s=2.19", "rank2 ... rows=1155 ...
    gib_s=1.87", "SWITCH place ... ring 2112.7" of "place_ms=2853.8" -- the 2252 records of the V100s' experts came from the FILE at the
    placement, in the seam in which no pass runs (LOOP-ITER-SLOW-STACK: formstore.get_many waiting for a read), 2.1 s an episode; the same ring
    is pinned on those cards and their boot probe reads 7.4-10 GB/s out of pinned memory. Z1C30's finding again, by another door.

    So: a V100 stage card is NO holder for the fill, and ITS stage layers ask nothing of the Marlin ring (it loads them in its own form from its
    own store). ``v100_cards`` = the names of the cards that do not take Marlin records (formhp_pf2b_stages.V100_CARDS)."""
    v = {str(c) for c in (v100_cards or ())}
    if not fill_marlin_on():
        return list(stages), []
    return [s for s in stages if str(getattr(s, "card", "")) not in v], [s for s in stages if str(getattr(s, "card", "")) in v]


#: formhp-pf2b-fillgive-1124 (164): the stream's LAST-needed records make room for the fill records that are read ahead (default on; 0 = the
#: 5090's records in the ring are never the victims, the rest of the fill is read from the file when its turn comes -- the rule of (115))
FILL_GIVE_ENV = "FLLIPER_FORMHP_PF2B_FILL_GIVE"
#: the last fill_ahead's figures (an instrument for the caller's line): stream records that made room, slots that were free / held by nobody
FILL_LAST: Dict[str, int] = {"given": 0, "free": 0, "others": 0}


def fill_give_on() -> bool:
    return str(os.environ.get(FILL_GIVE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def fill_ahead(ring: Any, tier_of: Any, stage_layers: Sequence[int], stage_tiers: Sequence[int], host_layers: Sequence[int],
               host_tiers: Sequence[int], skip_layers: Sequence[int] = (), give: Optional[bool] = None) -> Tuple[int, int, int]:
    """formhp-pf2b-fillahead-1124 (115): the records the place swap will copy to the stage cards "from the ring" are read INTO the ring while today's
    passes still run -- the experts of the stage cards' layers that neither the 5090 nor a stage card holds (the V100s', the CPU tier's).
    -> (reads started, records wanted, of them not in the ring before).

    Z1C30 (a7fab54b1d), every episode alike: "FILL card=rank1 ... rows=1621 ... mib=4274.4 wall_ms=2073.7 gib_s=2.01", "SWITCH place
    ... (card->card 1063, 3080<->3080 2475, ring 3205) ... place_ms=2658.3 [... | ring 2090.9 | ...]" -- 8.4 GiB at 2 GiB/s a card, the rate of the
    file behind the ring (each record is read when its turn comes), inside the part between LEND and READY in which no pass runs. The same cards
    take 10.6 GiB out of the ring in 1.33 s at the episode's end ("BACK ... gib_s=7.83"). The plan is known two forwards before the LEND.

    WHO MAKES ROOM -- formhp-pf2b-fillgive-1124 (164). The ring is too small for the stream's records AND the fill's at once (Z1C60, a8b3908118:
    "FILL ahead: 3243 record(s) ..., 2205 of them not in the ring -- 407 read(s) started ... (ring: 13960 slots, 13960 in it, 0 free,
    2592 kept" beside 13 582 stream candidates). (115) kept every stream record for the call, so only what nobody needed made room: 407 of 2205.
    The other 1798 were read from the file at the placement, one by one ("SWITCH place ... ring 1743.1" ms for 8.4 GiB), and THEIR victims were
    the ring's OLDEST records that are not kept -- the stream records of the layers the last pass touched first, i.e. the layers the next pass
    needs FIRST; the take-over at the READY then read 2865 records back while the pass already ran ("the file reader 1027", "slot_waits=94").
    The same number of records changes places either way; now it happens ahead and at the other end: every missing fill record is read in the
    background here, and room is made by the stream records the pass needs LAST -- the end of the stream's read order (``ring_candidates``: the
    layers its own reader warms into the page cache, then the highest layers). The take-over at the READY reads exactly those back, in that
    order, into the slots of the fill records the placement has copied by then. ``give`` False / the switch off: the rule of (115).

    A hint: the swap's lease reads whatever is missing."""
    want = ring_candidates(tier_of, stage_layers, stage_tiers)
    _note_again(ring, "fill", want)             # (356) the next episode's fill asks for these again
    with ring.lock:
        todo = [k for k in want if ring.has(*k) and k not in ring.lru]
        # (115b) the fill records that ALREADY lie in the ring become its newest: between here and the LEND today's passes lend again, and each
        # lend reads its victims into the ring over the OLDEST records that are not kept -- the fill records of the episode before (last touched
        # at its fill) were exactly those. Z1C39 (5932a00c78): "FILL ahead: 3295 wanted, 523 of them not in the ring" (306, 193,
        # 550, 198, 904) and still "FILL card=rank1 ... wall_ms=1741.5 gib_s=2.46" (2.06-3.02): the file's rate, not the ring's 8.4.
        touch = getattr(ring.lru, "move_to_end", None)
        if callable(touch):
            for k in want:
                if k in ring.lru:
                    touch(k)
    FILL_LAST.update(given=0, free=0, others=0)
    if not todo:
        return 0, len(want), 0
    old = frozenset(getattr(ring, "keep", frozenset()) or ())
    mine = ring_candidates(tier_of, host_layers, host_tiers, skip_layers)      # the stream's read order: needed first ... needed last
    wanted = frozenset(want)
    with ring.lock:
        present = [k for k in mine if k in ring.lru]
        pset = frozenset(present)
        # slots that hold no record: the store's free list, or what its size leaves beside the records it holds
        free = max(len(getattr(ring, "free_slots", ()) or ()), int(getattr(ring, "n_slots", 0) or 0) - len(ring.lru))
        others = sum(1 for k in ring.lru if k not in old and k not in pset and k not in wanted)
    short = max(0, len(todo) - free - others)
    n_give = min(len(present), short) if (fill_give_on() if give is None else bool(give)) else 0
    kept_stream = present[: len(present) - n_give] if n_give else present
    FILL_LAST.update(given=int(n_give), free=int(free), others=int(others))
    # the fill records that lie in the ring are kept for the call too: a read of this call never takes the slot of another one
    ring.set_keep(old | frozenset(kept_stream) | frozenset(k for k in want if k not in todo))
    try:
        started = int(ring.prefetch(todo, limit=len(todo)))
    finally:
        ring.set_keep(old)
    return started, len(want), len(todo)


#: (96) the last take-over's figures (an instrument for the caller's line): reads started, candidates already in the ring that were kept, candidates in all
TAKE_LAST: Dict[str, int] = {"started": 0, "present": 0, "candidates": 0}


def ring_take_over(ring: Any, tier_of: Any, host_layers: Sequence[int], card_tiers: Sequence[int],
                   skip_layers: Sequence[int] = ()) -> Tuple[List[Tuple[int, int]], frozenset]:
    """formhp-pf2b-ringep-1123 (82): for the episode the shared form ring belongs to the 5090's layers.

    The ring keeps the records of every expert a prefill room lent (``FormStore.set_keep``: the room's hand-back copies them from pinned memory -- FORM-PREFETCH
    "store prefetched=2229 prefetch_hits=1971", Z1C05). In an episode the kept records of the layers the STAGE CARDS compute are dead weight until the
    episode's end -- about a third of the ring -- while the experts of the 5090's layers that no Marlin card holds come from the file for every piece:
    Z1C05 "5090 stream records by source: episode buffer 15831 (53 %), form ring 5424 (18 %), the file reader 8551 (28 %)", and (73) found
    "shared form ring: 240 record(s)" worth of free slots. Here: the keep shrinks to the 5090's layers, :func:`ring_prefetch` reads the 5090's records into
    what that frees, and the keep becomes kept-of-its-layers + those. -> (the keys read in, the kept keys set free -- :func:`ring_give_back` reads them back)."""
    host = {int(l) for l in host_layers}
    old = frozenset(getattr(ring, "keep", frozenset()) or ())
    keep_in = frozenset(k for k in old if int(k[0]) in host)
    dropped = old - keep_in
    # formhp-pf2b-ringkeep-1124 (96): what the episode needs and the ring ALREADY holds is kept before anything is read in. Z1C16 (f643c21dbf):
    # "taken over at the READY: 7003 record(s) ... read into it ... (ring before: 13960 slots, 13960 in it, 0 free, 0 being read, 3408 kept" -- 14 252
    # candidates, 7249 of them in the ring but not in its keep. The 7003 reads took their slots from exactly those (a prefetch evicts what is not kept,
    # oldest first), and every later wave's ready_or_prefetch did the same to the next ones: "5090 stream records by source: ... form ring 34526 (69 %),
    # the file reader 15457 (30 %)" over four passes -- ~3900 records a pass from the file, pass after pass, with a ring of the right size.
    cand = ring_candidates(tier_of, host_layers, card_tiers, skip_layers)
    _note_again(ring, "stream", cand)           # (356) the next episode's stream asks for these again
    with ring.lock:
        present = frozenset(k for k in cand if k in ring.lru)
    ring.set_keep(keep_in | present)
    keys = ring_prefetch(ring, tier_of, host_layers, card_tiers, skip_layers)
    ring.set_keep(keep_in | present | frozenset(keys))
    TAKE_LAST.update(started=len(keys), present=len(present), candidates=len(cand))
    # the episode's own keys (what leaves the keep at its end): the reads it started and the present ones it newly kept -- never a key that was kept before
    return list(keys) + sorted(present - old), dropped


#: (232b) the last re-take's figures: reads started, candidates found in the ring that were not kept yet, candidates the ring had no slot for
MORE_LAST: Dict[str, int] = {"started": 0, "present": 0, "left": 0}


def ring_take_more(ring: Any, tier_of: Any, host_layers: Sequence[int], card_tiers: Sequence[int],
                   skip_layers: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """formhp-pf2b-ringmore-1125 (232b): the take-over AGAIN, for what the 5090 lost since the READY.

    :func:`ring_take_over` counts the candidates ONCE, at the READY. An expert of the 5090's layers that leaves the card after it (a room
    that grew in the episode: Z1D34 "KVELASTIC grow ... demoted=1476", 446 of them in the 5090's own layers) is no candidate of that count:
    its record is not kept, mostly not in the ring, and the stream's file reader serves it at EVERY piece ("the file reader 9776 (9 %)" over
    15 pieces). Here: the candidates as the tier table stands NOW; what is in the ring joins the keep, what is not is read into it in the
    background (the same reads, the same victims: never a kept slot). -> the keys that joined the episode's keep (they leave it at its end
    like the READY's); [] = nothing changed (the common case: one pass over the table, no lock held long)."""
    old = frozenset(getattr(ring, "keep", frozenset()) or ())
    cand = ring_candidates(tier_of, host_layers, card_tiers, skip_layers)
    with ring.lock:
        present = frozenset(k for k in cand if k in ring.lru)
        todo = [k for k in cand if k not in present and ring.has(*k)]
    fresh = present - old
    MORE_LAST.update(started=0, present=len(fresh), left=len(todo))
    if not todo and not fresh:
        return []
    ring.set_keep(old | present)
    n = int(ring.prefetch(todo, limit=len(todo))) if todo else 0
    with ring.lock:
        got = [k for k in todo if k in ring.lru]
    ring.set_keep(old | present | frozenset(got))
    MORE_LAST.update(started=int(n), left=len(todo) - len(got))
    return list(got) + sorted(fresh)


#: (356) the last give-back's figures of ``touch_again``: records the episode's users remembered, of them in the ring (made its newest)
AGAIN_LAST: Dict[str, int] = {"remembered": 0, "in_ring": 0}


def _note_again(ring: Any, part: str, keys: Any) -> None:
    """formhp-ring-again-1129 (356): tell the ring which records this user asks for again (``FormStore.remember``). Never raises; a ring without
    the method (a test's stand-in, the episode buffer) is left alone."""
    fn = getattr(ring, "remember", None)
    if callable(fn):
        try:
            fn(part, keys)
        except Exception:  # noqa: BLE001 -- a note
            pass


def ring_give_back(ring: Any, mine: Any, dropped: Any) -> int:
    """The episode's end, BEFORE the room's hand-back: the keys the episode added leave the keep, the kept keys it set free are kept again and read back
    into the ring in the background (the hand-back's fill then finds them in pinned memory as before; what is not back yet it reads from the file).
    -> the reads started."""
    mine = frozenset(mine or ())
    dropped = frozenset(dropped or ())
    ring.set_keep((frozenset(getattr(ring, "keep", frozenset()) or ()) - mine) | dropped)
    # (356) the episode's records -- its fill, its stream, its put-back -- become the ring's newest: what reads a record before the next
    # episode takes the slots of everything else first
    AGAIN_LAST.update(remembered=0, in_ring=0)
    _ta = getattr(ring, "touch_again", None)
    if callable(_ta):
        try:
            _n, _in = _ta()
            AGAIN_LAST.update(remembered=int(_n), in_ring=int(_in))
        except Exception:  # noqa: BLE001 -- an order of the ring's entries: the episode's end never fails on it
            pass
    if not dropped:
        return 0
    with ring.lock:
        todo = [k for k in sorted(dropped) if ring.has(*k) and k not in ring.lru]
    return int(ring.prefetch(todo, limit=len(todo))) if todo else 0


def displaced_count(tier_of: Any, by_card: Mapping[int, Sequence[int]], tier_of_card: Mapping[int, int]) -> int:
    """The records an episode's buffer needs at most: the experts the stage cards hold of layers NO stage card computes (the 5090's layers) -- every one
    of their rows may be taken for the episode. Pure arithmetic over the host copy of the tier table."""
    import numpy as np

    T = np.asarray(tier_of)
    stage_layers = {int(l) for ls in by_card.values() for l in ls}
    rest = [l for l in range(int(T.shape[0])) if l not in stage_layers]
    if not rest:
        return 0
    return int(sum(int((T[rest] == int(tier_of_card[int(c)])).sum()) for c in by_card))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# HOST: the stream's store
# ---------------------------------------------------------------------------------------------------------------------------------------------

class EpBufStore:
    """The store of the 5090's stream (``formhp_pf2b_lbswap.FormWave``: ``get_many`` / ``release_after`` / ``release_now`` and the hints) with the
    episode buffer in front: an expert a stage card saved comes out of pinned RAM, every other one from ``inner`` exactly as before."""

    def __init__(self, inner: Any, buf_fn: Callable[[], Optional[EpBuf]], ring: Any = None):
        self.inner, self.buf_fn = inner, buf_fn
        self._mine: set = set()
        #: formhp-pf2b-ringfirst-1123 (73): the shared form ring (``formhp_formstore.FormStore``, pinned, registered at boot) when ``inner`` is the stream's
        #: own file reader: a record that lies in the ring NOW is taken from there -- pinned RAM, no file read. Z1B98: of a 33.7 s episode 17.0 s
        #: were the reader's ``get`` (50.5 GiB at 3.0 GiB/s: the experts the V100s and the CPU tier hold), while the CPU tier's experts (the 5090's own
        #: room victims, ~2100) lay in the ring all along (``FormStore.set_keep``: the normal prefill keeps them there for its hand-back).
        self.ring = ring
        self._ring_mine: set = set()
        self.counts = {"buffer": 0, "ring": 0, "inner": 0}

    def __getattr__(self, name: str) -> Any:        # stats, layers, cached_layers, warm ...: the inner store's
        return getattr(self.inner, name)

    def get_many(self, keys: Sequence[Tuple[int, int]]) -> List[Any]:
        b = self.buf_fn()
        out: List[Any] = [None] * len(keys)
        miss, at = [], []
        for i, (l, e) in enumerate(keys):
            r = b.record(l, e) if b is not None else None
            if r is None:
                miss.append((int(l), int(e)))
                at.append(i)
            else:
                out[i] = r
                self._mine.add((int(l), int(e)))
                b.stats["served"] += 1
                b.stats["served_bytes"] += int(b.rec_bytes)
                self.counts["buffer"] += 1
        ring = self.ring
        if ring is not None and miss:
            try:   # what lies in the ring NOW (landed, not being read): a look under its lock, then its own get_many (a hit: the pinned slot, held until the release)
                with ring.lock:
                    here = {k for k in miss if k in ring.lru and k not in ring.inflight}
            except Exception:  # noqa: BLE001 -- no ring look: the reader serves them
                here = set()
            if here:
                pick = [(i, k) for i, k in zip(at, miss) if k in here]
                for (i, k), r in zip(pick, ring.get_many([k for _i, k in pick])):
                    if r is not None:
                        out[i] = r
                        self._ring_mine.add(k)
                        self.counts["ring"] += 1
                rest = [(i, k) for i, k in zip(at, miss) if out[i] is None]
                at, miss = [i for i, _k in rest], [k for _i, k in rest]
        if miss:
            for i, r in zip(at, self.inner.get_many(miss)):
                out[i] = r
            self.counts["inner"] += len(miss)
        return out

    def pinned_now(self, keys: Sequence[Tuple[int, int]]) -> List[bool]:
        """formhp-pf2b-roomcache-1123 (79): per key -- would ``get_many`` serve it from pinned memory NOW (the episode buffer, or a landed slot of the
        shared ring)? A look: nothing is taken, read or counted. The stream's room cache takes the others first (each of them costs a file read per piece)."""
        b = self.buf_fn()
        ring = self.ring
        out: List[bool] = []
        with (ring.lock if ring is not None else contextlib.nullcontext()):
            for l, e in keys:
                k = (int(l), int(e))
                if b is not None and b.record(k[0], k[1]) is not None:
                    out.append(True)
                else:
                    out.append(bool(ring is not None and k in ring.lru and k not in ring.inflight))
        return out

    def release_after(self, layer: int, expert: int, ev: Any) -> None:
        k = (int(layer), int(expert))
        if k in self._mine:
            self._mine.discard(k)       # a buffer record is not a ring slot: nothing to give back
            return
        if k in self._ring_mine:
            self._ring_mine.discard(k)
            self.ring.release_after(layer, expert, ev)
            return
        self.inner.release_after(layer, expert, ev)

    def release_now(self, layer: int, expert: int) -> None:
        k = (int(layer), int(expert))
        if k in self._mine:
            self._mine.discard(k)
            return
        if k in self._ring_mine:
            self._ring_mine.discard(k)
            self.ring.release_now(layer, expert)
            return
        self.inner.release_now(layer, expert)

    def sources_line(self) -> str:
        c = self.counts
        n = max(1, sum(c.values()))
        return (f"records by source: episode buffer {c['buffer']} ({100 * c['buffer'] // n} %), form ring {c['ring']} ({100 * c['ring'] // n} %), "
                f"the file reader {c['inner']} ({100 * c['inner'] // n} %)")

    def _rest(self, keys: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        b = self.buf_fn()
        live = b.live if b is not None else {}
        lru = getattr(self.ring, "lru", None) or {}
        return [k for k in keys if (int(k[0]), int(k[1])) not in live and (int(k[0]), int(k[1])) not in lru]

    def ready_or_prefetch(self, keys: Sequence[Tuple[int, int]]) -> Any:
        fn = getattr(self.inner, "ready_or_prefetch", None)
        rest = self._rest(keys)
        return fn(rest) if callable(fn) and rest else None

    def read_ahead(self, keys: Sequence[Tuple[int, int]]) -> Any:
        fn = getattr(self.inner, "read_ahead", None)
        rest = self._rest(keys)
        return fn(rest) if callable(fn) and rest else 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# PEER: a 3080's side
# ---------------------------------------------------------------------------------------------------------------------------------------------

class PeerBuf:
    """A stage card's mapping of the episode buffer: attached by the host's token (the meta file names path, size and record layout), pinned in THIS
    process's CUDA runtime (``PinnedBlock.attach``), dropped at the episode's end. ``save`` / ``load`` = one moves job each."""

    def __init__(self, token: int, attach: Optional[Callable[[str, int], Any]] = None):
        self.token = int(token)
        with open(meta_path(self.token)) as fh:
            m = json.load(fh)
        self.meta = m
        self.path, self.nbytes, self.n = str(m["path"]), int(m["nbytes"]), int(m["n"])
        self.stride, self.rec_bytes, self.exact_off = int(m["stride"]), int(m["rec_bytes"]), int(m["exact_off"])
        self.offsets = {str(f): (int(v[0]), int(v[1])) for f, v in m["offsets"].items()}
        self.episode = int(m["episode"])
        t0 = time.perf_counter()
        if attach is None:
            from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

            attach = PinnedBlock.attach
        self.blk = attach(self.path, self.nbytes)
        self.t_attach = time.perf_counter() - t0
        self.pinned = bool(getattr(self.blk, "pinned", False))

    def _table(self, by_layer: Mapping[int, List[Tuple[int, int]]], blocks: Mapping[int, Any], save: bool) -> Tuple[Optional[Tuple[Any, Any, Any, Any]], str]:
        """((fields, moves, device, a tensor of the card), '') of one job, or (None, why) -- the exact reason (Z1B96 / Z1B97: one sentence for five causes
        cost two boots). The exact sidecars travel only where THIS card has them (a 3080 has none: the host writes the record's pair, :func:`exact_table`)."""
        import numpy as np

        from flliper.srt.layers.moe import formhp_swap_direct as sd
        from flliper.srt.layers.moe import formhp_swap_engine as se

        base = int(self.blk.ptr)
        parts, mv = [], []
        dev = host = None
        want = list(sd._fields())
        missing = [f for f in want if f not in self.offsets]
        if missing:
            return None, f"the buffer's record has no field(s) {missing} (it names {sorted(self.offsets)}; this card's fields {want})"
        for g, (layer, its) in enumerate(sorted(by_layer.items())):
            blk = blocks[int(layer)]
            sides = [nm for nm in SIDECARS if getattr(blk, nm, None) is not None] if self.exact_off >= 0 else []
            if len(sides) not in (0, len(SIDECARS)):
                return None, f"layer {layer}: the block carries {sides} but not both exact sidecars"
            rows = se.fields_array(len(want) + len(sides))
            for i, f in enumerate(want):
                t = getattr(blk, f, None)
                geo = sd._field_geo(t) if t is not None else None
                if geo is None:
                    return None, f"layer {layer} field {f}: {'no such tensor on the block' if t is None else 'not a contiguous [slots, ...] tensor'}"
                near, per, n_near = int(geo[0]), int(geo[1]), int(geo[2])
                if per != int(self.offsets[f][1]):
                    return None, f"layer {layer} field {f}: {per} B per expert on this card, {self.offsets[f][1]} B in the record"
                far = base + int(self.offsets[f][0])
                rows[i] = (near, far, per, per, self.stride, n_near, self.n, g, se.FIELD_COPY) if save else \
                          (far, near, per, self.stride, per, self.n, n_near, g, se.FIELD_COPY)
            for c, nm in enumerate(sides):
                sg = sd._side_geo(getattr(blk, nm))
                if sg is None:
                    return None, f"layer {layer} sidecar {nm}: not a contiguous float32 [slots] tensor"
                n_side = int(getattr(blk, nm).shape[0])
                far = base + self.exact_off + 4 * c
                rows[len(want) + c] = (int(sg[0]), far, 4, int(sg[1]), self.stride, n_side, self.n, g, se.FIELD_COPY) if save else \
                                      (far, int(sg[0]), 4, self.stride, int(sg[1]), self.n, n_side, g, se.FIELD_COPY)
            t0 = getattr(blk, want[0])
            if dev is None:
                dev, host = t0.device, t0
            elif t0.device != dev:
                return None, f"layer {layer}: its block lies on {t0.device}, the others on {dev}"
            parts.append(rows)
            mv.extend((g, int(row), int(rec)) if save else (g, int(rec), int(row)) for row, rec in its)
        if not parts:
            return None, "no rows"
        a = np.asarray(mv, dtype=np.int32).reshape(-1, 3)
        moves = se.moves_array(int(a.shape[0]))
        moves["group"], moves["src_slot"], moves["dst_slot"] = a[:, 0], a[:, 1], a[:, 2]
        return (np.concatenate(parts), moves, dev, host), ""

    def move(self, runs: Sequence[Tuple[int, int, int, int]], blocks: Mapping[int, Any], save: bool) -> Tuple[Optional[int], str]:
        """``runs`` = (layer, row0, n, record0). -> (bytes, '') or (None, why): nothing is guaranteed moved."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        by_layer: Dict[int, List[Tuple[int, int]]] = {}
        for l, r0, n, rec0 in runs:
            if int(rec0) < 0 or int(rec0) + int(n) > self.n:
                return None, f"records {rec0}..{int(rec0) + int(n) - 1} outside the buffer's {self.n}"
            by_layer.setdefault(int(l), []).extend((int(r0) + k, int(rec0) + k) for k in range(int(n)))
        t, why = self._table(by_layer, blocks, save)
        if t is None:
            return None, f"this card's blocks do not fit the buffer's record layout: {why}"
        fields, moves, dev, host = t
        info = se.run_moves(dev, host, fields, moves, what="epbuf_save" if save else "epbuf_load", ce_min=0, large_sm=False)
        if info is None:
            return None, "the swap engine did not take the job"
        return int(info.get("bytes", 0)), ""

    def drop(self) -> None:
        rel = getattr(self.blk, "release", None)
        self.blk = None
        if callable(rel):
            rel()


#: PEER: the attached buffer of this process (one episode at a time) and what it did
_PEER: Dict[str, Any] = {"buf": None, "attach": None, "early": 0}
_PEER_LOCK = threading.Lock()


def _peer_attach(token: int, how: str) -> Tuple[Optional["PeerBuf"], str]:
    """The buffer the meta file of ``token`` names NOW, attached in this process (kept when it is the one already attached; an older episode's mapping
    is dropped first). -> (buffer, '') or (None, why)."""
    with _PEER_LOCK:
        pb: Optional[PeerBuf] = _PEER["buf"]
        try:
            with open(meta_path(int(token))) as fh:
                cur = str(json.load(fh)["path"])
        except Exception as exc:  # noqa: BLE001
            return None, f"no meta file of token {token} ({type(exc).__name__})"
        if pb is not None and pb.token == int(token) and pb.path == cur and os.path.exists(cur):
            return pb, ""
        if pb is not None:
            pb.drop()
            _PEER["buf"] = None
        try:
            pb = PeerBuf(int(token), _PEER["attach"])
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:120]}"
        _PEER["buf"] = pb
    logger.info("%s PEER attached the buffer of episode %d (%s): %d MiB in %.0f ms = %.1f GiB/s (mmap + cudaHostRegister in this process), pinned=%d", MARK,
                pb.episode, how, pb.nbytes >> 20, pb.t_attach * 1e3, pb.nbytes / 2**30 / max(1e-9, pb.t_attach), int(pb.pinned))
    return pb, ""


def peer_drop(why: str = "the episode is over on this card", force: bool = False) -> bool:
    """PEER: whatever this process still maps of an episode buffer goes (unregistered, unmapped). -> True when there was one. Called by the DROP run
    (``force``) and, record or no record, at the card's ROWS RETURN (formhp_peer_rows.apply) -- there a KEPT buffer (:func:`keep_on`) stays mapped."""
    if keep_on() and not force:
        return False
    with _PEER_LOCK:
        pb, _PEER["buf"] = _PEER["buf"], None
    if pb is None:
        return False
    try:
        pb.drop()
    finally:
        logger.info("%s PEER dropped its mapping of the buffer of episode %d (%d MiB; %s)", MARK, pb.episode, pb.nbytes >> 20, why)
    return True


def peer_preattach(wait_s: float = 20.0, token: Optional[int] = None, sleep: Callable[[float], None] = time.sleep) -> Optional[threading.Thread]:
    """PEER, at the episode's LEND (early in its preparation): attach the episode buffer on a thread of its own as soon as the host has made it -- the
    registration of ~20 GiB in this process is then over before the placement asks for the save. Looks for the meta file of the common parent's token
    for ``wait_s`` seconds; finds nothing (switched off, another parent, the host made none) -> nothing happens, the record's META run attaches then."""
    if not on():
        return None
    tok = int(default_token() if token is None else token)

    def work() -> None:
        try:
            from flliper.srt import formhp_bg_pin as _bg

            _bg.pin_background_thread("pf2b-epbuf-attach")
        except Exception:  # noqa: BLE001
            pass
        t_end = time.perf_counter() + float(wait_s)
        seen = getattr(_PEER["buf"], "path", None)
        while time.perf_counter() < t_end:
            try:
                with open(meta_path(tok)) as fh:
                    cur = str(json.load(fh)["path"])
            except Exception:  # noqa: BLE001 -- not made yet
                cur = None
            if cur is not None and cur != seen:
                pb, why = _peer_attach(tok, "early, in the background")
                if pb is not None:
                    _PEER["early"] = int(_PEER["early"]) + 1
                else:
                    logger.info("%s PEER early attach of token %d not done (%s): the record's META run attaches", MARK, tok, why)
                return
            sleep(0.05)

    th = threading.Thread(target=work, name="pf2b-epbuf-attach", daemon=True)
    th.start()
    return th


def peer_runs(runs: Sequence[Tuple[int, int, int, int, int, int]], blocks_fn: Callable[[], Mapping[int, Any]], job: int = 0) -> Tuple[Optional[int], str]:
    """PEER: the buffer runs of one XPUT record -- (layer, row0, n, seat, 0, record0 | token) with the seat one of SEAT_META / SEAT_SAVE / SEAT_LOAD /
    SEAT_DROP. META first (attach), then the saves, then the loads, then the drop. -> (bytes, '') or (None, why)."""
    meta = [r for r in runs if int(r[3]) == SEAT_META]
    drop = [r for r in runs if int(r[3]) == SEAT_DROP]
    total = 0
    pb: Optional[PeerBuf] = _PEER["buf"]
    for r in meta:
        pb, why = _peer_attach(int(r[5]), "at the record")
        if pb is None:
            return None, f"the episode buffer of token {int(r[5])} could not be attached: {why}"
    for seat, save in ((SEAT_SAVE, True), (SEAT_LOAD, False)):
        part = [(int(r[0]), int(r[1]), int(r[2]), int(r[5])) for r in runs if int(r[3]) == seat]
        if not part:
            continue
        if pb is None:
            return None, "no episode buffer attached on this card (no META run before the first save / load)"
        t0 = time.perf_counter()
        moved, why = pb.move(part, blocks_fn(), save)
        if moved is None:
            return None, f"{'save' if save else 'load'}: {why}"
        ms = (time.perf_counter() - t0) * 1e3
        total += int(moved)
        logger.info("%s PEER %s job=%d: %d row(s) in %d run(s), %.1f MiB in %.1f ms = %.2f GB/s (wall, incl. the job's build and wait; pinned=%d)", MARK,
                    "SAVE rows -> buffer" if save else "LOAD buffer -> rows", int(job), sum(p[2] for p in part), len(part), moved / 2**20, ms,
                    moved / max(1e-9, ms / 1e3) / 1e9, int(pb.pinned))
    if drop:
        peer_drop("the host's DROP run", force=True)
    return total, ""
