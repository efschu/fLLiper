# SPDX-License-Identifier: Apache-2.0
"""formhp-rtsplit-1106 FORMHP-RTSPLIT: where the round trip of a prefill window goes, per window and per partner seat.

Why (plan-1106 P2, design rules §1 "measure before building"): the prefill split
(formhp_pfbal) prices every partner card with a fixed per-window term ``rt`` (boot 230eb, small passes: rt_priced_ms median 97 ms
a pass, 1.7-2.5 ms a window). Modelled on the 197 small-pass PFBAL lines of that boot the water-fill level falls by ~30 ms if rt
halves and by ~59 ms if it vanishes -- the one lever left for the 3080s' idle time. But rt is the estimator's RESIDUAL ("arrival
beyond the predicted SM finish", RoundTripEstimator): nobody knows how much of it is the request landing and the peer noticing
it, how much the peer's Python / launch work, how much the peer's GPU + partial put, how much the host's read. This module stamps
those five instants, where the code already writes, and joins them on the side thread.

The five instants of one window (chunk 0 .. last chunk), ``time.perf_counter_ns`` = CLOCK_MONOTONIC, one clock for every process
of the host:

  host   put_begin / put_end   the host thread around the FIRST ``place_request_chunk`` of the window to that seat
  peer   wake                  right after ``await_request`` returned (the flag spin ended, the rows are unpacked)
  peer   send                  right before ``send_partial`` (every launch of the window is issued; the GPU may still run)
  peer   flag                  right after ``send_partial`` returned (partial put + arrival flag written)
  host   collect_begin / _end  around the window's ``collect_chunk`` calls; ``read_ms`` = the host's read after the flag

  put_ms    = put_end - put_begin           the host's put call
  land_ms   = wake - put_end                request lands on the peer + the spin notices it (negative -> 0, counted)
  launch_ms = send - wake                   the peer's Python / launch work for the window
  gpu_ms    = flag - send                   the peer's GPU tail + partial put + flag
  slack_ms  = collect_begin - flag          >0 the partial was in before the host looked, <0 the host waited for it
  pull_ms   = the host's read after the flag (``ex.last_collect``)

``rt_share_ms`` (the benefit measure, per SMALL pass = tokens <= small_rows, one-chunk windows) = sum over the pass's windows of
``max over seats (land + launch)`` + ``pull``: the part of the 3080 branch that is neither its GPU work nor the host's own put.
Soll: <= half of the split's priced rt (the line prints ``rt_priced_ms`` beside it), because halving rt is worth ~-30 ms a pass.

Transport of the peers' stamps: a tiny shared file ``/dev/shm/formhp-rtsplit-<key>`` (key = hash of the shared cold arena's path,
which every rank of the group holds; ppid without a cold arena). Layout: header[8] | DEPTH x SEATS x LAYERS x 8 int64; a peer
writes its record's words and the TAG word LAST (``round * 1000 + layer + 1``): the host joins only records whose tag matches.
DEPTH 4 rounds so the side thread (1 s tick) never reads a slot the next pass overwrote.

Nothing here runs in the decode round path (§3c): the hooks sit in the PREFILL window code (``n_chunks > 1 or rows >
max_decode_rows``), they are two ``perf_counter_ns`` calls and a few int stores; no device read, no sync, no lock. The join, the
percentiles, the line and the FE observation run on the side thread (``feature_effect.add_collector``); without that thread
(tests) the host round end processes the rounds that are older than ``PROCESS_AGE_S``.

Interface for other peer processes (the V100 peer, ``formhp_v100_peer.py`` -- NOT touched here): ``PeerStamper.open(share_path, seat)``
then ``begin(round, layer)`` after the request arrived (chunk 0), ``sent(round, layer)`` before the partial leaves (chunk 0),
``done(round, layer, rows, n_chunks)`` after the partial's flag (last chunk). ``seat`` = ``geometry.seat_of(rank)``. A seat without
stamps is reported UNPAIRED (host-side numbers only), never guessed.

Fremdprojekte: the same shape as Basalt's per-layer event timeline (src/prefill/prefill.cpp, MIT) and NCCL/Nsight timelines; both need
a profiler run or a trace file, not a line per 20 s inside the server, so nothing was imported.
"""

from __future__ import annotations

import atexit
import collections
import hashlib
import logging
import mmap
import os
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-RTSPLIT"
FE_NAME = "pf-rt-split"
SEATS = 8
LAYERS = 64
DEPTH = 16
REC = 8
HDR = 8
MAGIC = 0x52545350_4C495431   # "RTSPLIT1"
SIZE = (HDR + DEPTH * SEATS * LAYERS * REC) * 8
#: record words
W_TAG, W_WAKE, W_SEND, W_FLAG, W_ROWS, W_NCH = 0, 1, 2, 3, 4, 5
LOG_EVERY_S = 20.0
SMALL_ROWS_DEFAULT = 1024
#: Soll of rt_share_ms: half of what the split prices (the model says -30 ms a pass for that); until the split has priced a round
#: the line carries this absolute figure (half of 230eb's 97 ms priced median)
TARGET_MS = 48.0
#: the host's side thread has a round this old (s) before the join reads the peers' last stamps
PROCESS_AGE_S = 0.03
MAX_SAMPLES = 4096
DIR = "/dev/shm"


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the knob missing (tests with a stub env): the default
        return default


def enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_RTSPLIT", True))


def small_rows() -> int:
    v = int(_env("FLLIPER_FORMHP_RTSPLIT_SMALL_ROWS", SMALL_ROWS_DEFAULT))
    return v if v > 0 else SMALL_ROWS_DEFAULT


def key_for(share_path: str = "") -> str:
    """The rendezvous key every rank of the group derives alone: the shared cold arena's path (identical on all ranks), else the parent
    pid (the TP ranks are siblings)."""
    if share_path:
        return hashlib.sha1(str(share_path).encode()).hexdigest()[:12]
    return f"ppid{os.getppid()}"


def path_for(key: str, directory: Optional[str] = None) -> str:
    return os.path.join(directory or DIR, f"formhp-rtsplit-{key}")


def tag_of(round_no: int, layer: int) -> int:
    return int(round_no) * 1000 + int(layer) + 1


# ---------------------------------------------------------------------------------------------------------------------------------
# the shared board
# ---------------------------------------------------------------------------------------------------------------------------------
class Board:
    """The mapped stamp file. ``create`` (host) truncates a fresh file; ``attach`` (a peer) maps an existing one whose magic matches."""

    def __init__(self, mm: mmap.mmap, path: str, creator: bool):
        self.mm = mm
        self.path = path
        self.creator = creator
        self.a = np.frombuffer(mm, dtype=np.int64, count=SIZE // 8)

    @classmethod
    def create(cls, path: str) -> "Board":
        # review 86-3: no O_TRUNC -- truncating a file a peer of an earlier attach still maps would SIGBUS it; the size is set, the old content invalidated (magic first),
        # zeroed, and the magic written LAST so an attaching peer sees a complete header
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.ftruncate(fd, SIZE)
            mm = mmap.mmap(fd, SIZE, flags=mmap.MAP_SHARED)
        finally:
            os.close(fd)
        b = cls(mm, path, True)
        b.a[0] = 0
        b.a[1:] = 0
        b.a[1] = time.perf_counter_ns()
        b.a[0] = MAGIC
        return b

    @classmethod
    def attach(cls, path: str) -> Optional["Board"]:
        try:
            fd = os.open(path, os.O_RDWR)
        except OSError:
            return None
        try:
            if os.fstat(fd).st_size != SIZE:
                return None
            mm = mmap.mmap(fd, SIZE, flags=mmap.MAP_SHARED)
        except (OSError, ValueError):
            return None
        finally:
            os.close(fd)
        b = cls(mm, path, False)
        if int(b.a[0]) != MAGIC:
            return None
        return b

    def base(self, round_no: int, seat: int, layer: int) -> int:
        return HDR + (((int(round_no) % DEPTH) * SEATS + int(seat)) * LAYERS + int(layer)) * REC

    def tag_live(self, round_no: int, seat: int, layer: int) -> int:
        """The record's tag word as it stands now (review 86-2: re-read after the snapshot copy -- a slot a later round overwrote, or a peer mid-write, reads another tag / 0)."""
        return int(self.a[self.base(round_no, seat, layer) + W_TAG])

    def snap(self, round_no: int) -> np.ndarray:
        """Copy of one round's slot: ``[SEATS, LAYERS, REC]`` int64."""
        o = HDR + (int(round_no) % DEPTH) * SEATS * LAYERS * REC
        return self.a[o : o + SEATS * LAYERS * REC].reshape(SEATS, LAYERS, REC).copy()

    def close(self) -> None:
        try:
            self.a = None  # type: ignore[assignment]
            self.mm.close()
        except Exception:  # noqa: BLE001
            pass
        if self.creator:
            try:
                os.unlink(self.path)
            except OSError:
                pass


# ---------------------------------------------------------------------------------------------------------------------------------
# the peer's stamps
# ---------------------------------------------------------------------------------------------------------------------------------
class PeerStamper:
    """What a partner process calls (three int stores per window). Attaches lazily: the host creates the file with its first prefill
    window, a peer that finds none yet retries at most every ``RETRY_S`` and meanwhile stamps nothing."""

    RETRY_S = 2.0

    def __init__(self, share_path: str, seat: int, directory: Optional[str] = None):
        self.path = path_for(key_for(share_path), directory)
        self.seat = int(seat)
        self.board: Optional[Board] = None
        self._next_try = 0.0
        self._said = False
        self.stamped = 0

    @classmethod
    def open(cls, share_path: str, seat: int, directory: Optional[str] = None) -> Optional["PeerStamper"]:
        return cls(share_path, seat, directory) if enabled() else None

    def _b(self) -> Optional[Board]:
        if self.board is not None:
            return self.board
        now = time.monotonic()
        if now < self._next_try:
            return None
        self._next_try = now + self.RETRY_S
        self.board = Board.attach(self.path)
        if self.board is not None and not self._said:
            self._said = True
            try:
                logger.info("%s peer seat=%d attached %s (stamps wake / send / flag of every prefill window; the host joins them)",
                            MARK, self.seat, self.path)
            except Exception:  # noqa: BLE001
                pass
        return self.board

    def begin(self, round_no: int, layer: int) -> None:
        """Right after the request of chunk 0 arrived: the tag is cleared first, so a half-written record is never joined."""
        b = self._b()
        if b is None or not 0 <= self.seat < SEATS or not 0 <= layer < LAYERS:
            return
        i = b.base(round_no, self.seat, layer)
        a = b.a
        a[i + W_TAG] = 0
        a[i + W_WAKE] = time.perf_counter_ns()
        a[i + W_SEND] = 0
        a[i + W_FLAG] = 0

    def sent(self, round_no: int, layer: int) -> None:
        b = self.board
        if b is None or not 0 <= self.seat < SEATS or not 0 <= layer < LAYERS:
            return
        b.a[b.base(round_no, self.seat, layer) + W_SEND] = time.perf_counter_ns()

    def done(self, round_no: int, layer: int, rows: int, n_chunks: int) -> None:
        """Right after the (last) partial's flag was written: rows / chunks, then the TAG word last."""
        b = self.board
        if b is None or not 0 <= self.seat < SEATS or not 0 <= layer < LAYERS:
            return
        i = b.base(round_no, self.seat, layer)
        a = b.a
        a[i + W_FLAG] = time.perf_counter_ns()
        a[i + W_ROWS] = int(rows)
        a[i + W_NCH] = int(n_chunks)
        a[i + W_TAG] = tag_of(round_no, layer)
        self.stamped += 1


# ---------------------------------------------------------------------------------------------------------------------------------
# the host: window records, the join, the line
# ---------------------------------------------------------------------------------------------------------------------------------
def _pct(v: Sequence[float], q: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    return float(s[min(len(s) - 1, int(round(q * (len(s) - 1))))])


def _f(v: float) -> str:
    return f"{v:.2f}"


class _Acc:
    """Samples since the last line."""

    def __init__(self) -> None:
        self.seat: Dict[int, Dict[str, List[float]]] = {}
        self.cnt: Dict[int, Dict[str, int]] = {}
        self.share: List[float] = []
        self.gpu: List[float] = []
        self.pull: List[float] = []
        self.wait: List[float] = []
        self.priced: List[float] = []
        self.small_passes = 0
        self.large_passes = 0
        self.large: Dict[Tuple[int, str], List[float]] = {}     # (seat, term) -> ms of every window of the large passes
        self.multi_windows = 0
        self.windows = 0

    def put(self, d: Dict[str, List[float]], k: str, v: float) -> None:
        lst = d.setdefault(k, [])
        if len(lst) < MAX_SAMPLES:
            lst.append(float(v))

    def seat_d(self, s: int) -> Dict[str, List[float]]:
        return self.seat.setdefault(int(s), {})

    def seat_c(self, s: int) -> Dict[str, int]:
        return self.cnt.setdefault(int(s), {"paired": 0, "unpaired": 0, "neg_land": 0, "early": 0, "late": 0})


#: nemochonk-422b-1224: (round, {seat: ms a window from "request seen" to "answer out", the mean over the layers}) of the last large passes
LARGE_WORK: Any = collections.deque(maxlen=16)


class HostSide:
    def __init__(self, board: Board, *, small: Optional[int] = None, log_every_s: float = LOG_EVERY_S, emit=None, fe_on: bool = True):
        self.board = board
        self.small = int(small) if small else small_rows()
        self.log_every_s = float(log_every_s)
        self.emit = emit if emit is not None else logger.info
        self.fe_on = bool(fe_on)
        self._puts: Dict[Tuple[int, int, int], List[int]] = {}
        self._cur_round = -1
        self._wins: List[Tuple[Any, ...]] = []
        self.queue: Deque[Tuple[Any, ...]] = collections.deque(maxlen=16)
        self._lock = threading.Lock()
        self.acc = _Acc()
        self._t_emit = time.monotonic()
        self.lines = 0
        self.last_line = ""
        self.rounds_joined = 0
        self._fe_ready = False

    # -- stamps (scheduler thread, prefill windows only) -----------------------------------------------------------------------
    def put_begin(self, round_no: int, layer: int, seat: int) -> None:
        if int(layer) == 0 and self._cur_round != int(round_no):
            # review 86-1: layer 0 of a new round -- windows no round end collected (a prefill round that never closed) never join the next pass
            self._cur_round = int(round_no)
            self._wins = []
            self._puts.clear()
        k = (int(round_no), int(layer), int(seat))
        if k not in self._puts:
            self._puts[k] = [time.perf_counter_ns(), 0]

    def put_end(self, round_no: int, layer: int, seat: int) -> None:
        r = self._puts.get((int(round_no), int(layer), int(seat)))
        if r is not None and r[1] == 0:
            r[1] = time.perf_counter_ns()

    def window_end(self, round_no: int, layer: int, rows: int, n_chunks: int, seats: Sequence[int], c0_ns: int, c1_ns: int,
                   spin_ms: float, read_ms: float) -> None:
        pts = []
        for s in seats:
            r = self._puts.pop((int(round_no), int(layer), int(s)), None)
            pts.append((int(s), r[0] if r else 0, r[1] if r else 0))
        self._wins.append((int(layer), int(rows), int(n_chunks), tuple(pts), int(c0_ns), int(c1_ns), float(spin_ms), float(read_ms)))

    def round_end(self, round_no: int, tokens: int, rt_priced_ms: float = 0.0, side_alive: bool = False) -> None:
        wins, self._wins = self._wins, []
        self._puts.clear()
        if wins:
            self.queue.append((int(round_no), int(tokens), float(rt_priced_ms), wins, time.monotonic()))
        if not side_alive:
            self.process(min_age_s=PROCESS_AGE_S)

    def collect(self) -> None:
        """The side thread's collector entry: rounds older than PROCESS_AGE_S, so the peers' last stamps are in."""
        self.process(min_age_s=PROCESS_AGE_S)

    # -- the join (side thread; inline only without it) ------------------------------------------------------------------------
    def process(self, min_age_s: float = 0.0, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            while self.queue and now - self.queue[0][4] >= min_age_s:
                try:
                    ent = self.queue.popleft()
                except IndexError:
                    break
                try:
                    self._join(ent)
                except Exception:  # noqa: BLE001 -- an instrument never breaks the server
                    logger.exception("%s: a round could not be joined", MARK)
            if now - self._t_emit >= self.log_every_s:
                self._t_emit = now
                self._summarize(self.log_every_s)

    def _join(self, ent: Tuple[Any, ...]) -> None:
        round_no, tokens, priced, wins, _t = ent
        snap = self.board.snap(round_no)
        acc = self.acc
        self.rounds_joined += 1
        if tokens > self.small:
            acc.large_passes += 1
            self._join_large(round_no, wins, snap)
            return
        share = gpu = pull = wait = 0.0
        n_one = 0
        for (layer, rows, n_chunks, pts, c0, c1, spin_ms, read_ms) in wins:
            acc.windows += 1
            if n_chunks != 1:
                acc.multi_windows += 1
                continue
            n_one += 1
            worst_ll = worst_gpu = 0.0
            for (seat, tb, te) in pts:
                sd, sc = acc.seat_d(seat), acc.seat_c(seat)
                rec = snap[seat, layer] if 0 <= seat < SEATS and 0 <= layer < LAYERS else None
                if tb and te:
                    acc.put(sd, "put", (te - tb) / 1e6)
                if rec is None or int(rec[W_TAG]) != tag_of(round_no, layer) or not (tb and te):
                    sc["unpaired"] += 1
                    continue
                wake, send, flag = int(rec[W_WAKE]), int(rec[W_SEND]), int(rec[W_FLAG])
                if not (wake and send and flag) or self.board.tag_live(round_no, seat, layer) != tag_of(round_no, layer):
                    sc["unpaired"] += 1      # review 86-2 (seqlock): torn / overwritten between the snapshot and now
                    continue
                sc["paired"] += 1
                land = (wake - te) / 1e6
                if land < 0:
                    sc["neg_land"] += 1
                    land = 0.0
                launch = (send - wake) / 1e6
                gp = (flag - send) / 1e6
                slack = (c0 - flag) / 1e6
                sc["early" if slack >= 0 else "late"] += 1
                acc.put(sd, "land", land)
                acc.put(sd, "launch", launch)
                acc.put(sd, "gpu", gp)
                acc.put(sd, "slack", slack)
                worst_ll = max(worst_ll, land + launch)
                worst_gpu = max(worst_gpu, gp)
            share += worst_ll
            gpu += worst_gpu
            pull += read_ms
            wait += max(0.0, (c1 - c0) / 1e6)
        if n_one:
            share_all = share + pull
            acc.small_passes += 1
            acc.share.append(share_all)
            acc.gpu.append(gpu)
            acc.pull.append(pull)
            acc.wait.append(wait)
            acc.priced.append(priced)
            self._fe_observe(share_all)

    def _join_large(self, round_no: int, wins: Any, snap: Any) -> None:
        """nemochonk-422b-1223: the stamps of a LARGE pass were written and thrown away. device nacht29: the split charged the 5090's own overload to the peers (rt 57 instead of
        27 ms a window) because its only clock is the 5090's wait. Here is the peers' own: ``land`` = the request was put -> the peer saw it (the host's lateness and the
        way), ``work`` = seen -> its answer is out (all chunks), ``slack`` < 0 = the 5090 did wait for it."""
        d = self.acc.large
        mine: Dict[int, List[float]] = {}
        for (layer, _rows, _n, pts, c0, _c1, _spin, _read) in wins:
            for (seat, tb, te) in pts:
                rec = snap[seat, layer] if 0 <= seat < SEATS and 0 <= layer < LAYERS else None
                if rec is None or not (tb and te) or int(rec[W_TAG]) != tag_of(round_no, layer) or self.board.tag_live(round_no, seat, layer) != tag_of(round_no, layer):
                    continue
                wake, flag = int(rec[W_WAKE]), int(rec[W_FLAG])
                if wake and flag:
                    mine.setdefault(int(seat), []).append((flag - wake) / 1e6)
                    for k, v in (("put", te - tb), ("land", max(0, wake - te)), ("work", flag - wake), ("slack", c0 - flag)):
                        d.setdefault((seat, k), []).append(v / 1e6)
        if mine:   # nemochonk-422b-1224: the split learns from it (PfBal._learn_work); one append, read on the round thread
            LARGE_WORK.append((int(round_no), {s: sum(v) / len(v) for s, v in mine.items()}))

    def _say_large(self, acc: Any) -> None:
        if acc.large:
            med = lambda s, k: _f(_pct(acc.large.get((s, k), []), 0.5))  # noqa: E731
            logger.info("%s-LARGE passes=%d %s (ms a window, medians: put = the host's put call, land = put -> the peer saw the request, work = seen -> its answer is out, "
                        "slack < 0 = the 5090 waited for it)", MARK, acc.large_passes, " ".join(
                            f"seat{s}=n:{len(acc.large[(s, 'work')])},put:{med(s, 'put')},land:{med(s, 'land')},work:{med(s, 'work')},slack:{med(s, 'slack')}"
                            for s in sorted({k[0] for k in acc.large})))

    def _fe_observe(self, v: float) -> None:
        if not self.fe_on:
            return
        try:
            from flliper.srt import feature_effect as fe

            if not self._fe_ready:
                fe.register(FE_NAME, "rt_share_ms=sum_windows(max_seat(land+launch))+pull_per_small_prefill_pass", TARGET_MS, None,
                            cost="the 3080 branch's non-GPU latency in the small pass; halving the split's priced rt is ~-30 ms a pass",
                            physics_src="unknown(the stamps decide)", verdict_fn=_fe_verdict)
                self._fe_ready = True
            fe.observe(FE_NAME, float(v))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _summarize(self, window_s: float) -> None:
        acc, self.acc = self.acc, _Acc()
        self._say_large(acc)
        if not acc.windows and not acc.large_passes:
            return
        seats = []
        for s in sorted(set(acc.seat) | set(acc.cnt)):
            d, c = acc.seat.get(s, {}), acc.cnt.get(s, {"paired": 0, "unpaired": 0})
            if c.get("paired", 0) == 0:
                seats.append(f"seat{s}=UNPAIRED(n={c.get('unpaired', 0)},put_ms:{_f(_pct(d.get('put', []), 0.5))})")
                continue
            def pp(k: str) -> str:
                v = d.get(k, [])
                return f"{_f(_pct(v, 0.5))}/{_f(_pct(v, 0.9))}"
            n = c["paired"]
            seats.append(f"seat{s}=n:{n},put_ms:{pp('put')},land_ms:{pp('land')},launch_ms:{pp('launch')},gpu_ms:{pp('gpu')},"
                         f"slack_ms:{pp('slack')},early_pct:{100.0 * c['early'] / max(1, n):.0f},neg_land:{c['neg_land']}")
        sh50, sh90 = _pct(acc.share, 0.5), _pct(acc.share, 0.9)
        pr = _pct(acc.priced, 0.5)
        target = 0.5 * pr if pr > 0 else TARGET_MS
        line = (f"{MARK} window_s={window_s:.0f} small_passes={acc.small_passes} large_passes={acc.large_passes} windows={acc.windows} "
                f"multi_chunk_windows={acc.multi_windows} small_rows={self.small} "
                f"rt_share_ms=p50:{_f(sh50)},p90:{_f(sh90)} soll<={target:.1f}(half of rt_priced_ms p50 {_f(pr)}) "
                f"pass_gpu_ms_p50={_f(_pct(acc.gpu, 0.5))} pass_pull_ms_p50={_f(_pct(acc.pull, 0.5))} "
                f"pass_collect_span_ms_p50={_f(_pct(acc.wait, 0.5))} " + " ".join(seats) + " "
                "(per seat p50/p90 in ms over the one-chunk windows of the small passes: put = the host's put call; land = request "
                "lands + the peer's spin notices it; launch = the peer's Python / launch work; gpu = the peer's GPU tail + partial put "
                "+ flag; slack > 0 = the partial was in before the host looked, < 0 = the host waited; rt_share = sum over a pass's "
                "windows of max over seats (land + launch) + the host's read after the flag; UNPAIRED = the seat writes no stamps)")
        self.last_line = line
        self.lines += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass


def _fe_verdict(f, win_s):
    """A pure instrument: it grades nothing, it names the reading (FINDING label, feature_effect module doc)."""
    from flliper.srt import feature_effect as fe

    v = fe.pct(f.samples.get("metric", []), 0.9) if f.samples.get("metric") else 0.0
    n = int(f.seen.get("metric", 0))
    return "RT_SHARE", f"rt_share p90 {fe.fmt(v)} ms over {n} small passes (target {fe.fmt(TARGET_MS)}); the components are on FORMHP-RTSPLIT", f"passes={n}"


# ---------------------------------------------------------------------------------------------------------------------------------
# the process-wide host object
# ---------------------------------------------------------------------------------------------------------------------------------
_HOST: Dict[str, Any] = {"obj": None, "tried": False}


def host(share_path: str = "") -> Optional[HostSide]:
    """The host's recorder (created on the first prefill window; None when the knob is off or the file cannot be made)."""
    if _HOST["tried"]:
        return _HOST["obj"]
    _HOST["tried"] = True
    if not enabled():
        try:
            logger.info("%s ON=0 (FLLIPER_FORMHP_RTSPLIT=0)", MARK)
        except Exception:  # noqa: BLE001
            pass
        return None
    try:
        path = path_for(key_for(share_path))
        board = Board.create(path)
        h = HostSide(board)
        atexit.register(board.close)
        try:
            from flliper.srt import feature_effect as fe

            fe.add_collector(h.collect)
        except Exception:  # noqa: BLE001
            pass
        _HOST["obj"] = h
        logger.info("%s ON=1 board=%s seats<=%d depth=%d small_rows=%d line every %.0f s (stamps: host put/collect, peer wake/send/flag "
                    "on one CLOCK_MONOTONIC; FEATURE-EFFECT name=%s metric rt_share_ms, target %.0f ms or half of rt_priced; env "
                    "FLLIPER_FORMHP_RTSPLIT=0 = off)", MARK, path, SEATS, DEPTH, h.small, h.log_every_s, FE_NAME, TARGET_MS)
        return h
    except Exception as exc:  # noqa: BLE001 -- an instrument
        try:
            logger.warning("%s ON=0: the board could not be made (%s: %s)", MARK, type(exc).__name__, exc)
        except Exception:  # noqa: BLE001
            pass
        return None


def side_alive() -> bool:
    try:
        from flliper.srt import feature_effect as fe

        return bool(fe.side_alive())
    except Exception:  # noqa: BLE001
        return False


def reset_for_tests() -> None:
    _HOST["obj"] = None
    _HOST["tried"] = False
