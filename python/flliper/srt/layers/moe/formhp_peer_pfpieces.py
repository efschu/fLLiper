# SPDX-License-Identifier: Apache-2.0
"""formhp-pf3080-1110: the PREFILL PIECE pattern of every peer card, ONE class (the rule: host, 3080 and V100 are treated alike, nothing built twice).

Stdlib only. The V100 peer (``formhp_v100_peer.py``, lean hull v100_rank.py) and the 3080 peers (``formhp_peer_pfgraph.py``) import this very module as a package
module (einecode S2: one tree, one module object).

A PIECE is the graph of ONE (layer, bucket B): ``wait_pf`` (chunk k off the wire into static buffers) -> the card's expert pass at the fixed width B -> ``put_pf``
(the partial back). All ``layers * C`` pieces of a window are enqueued at once, layer-major and chunk-minor, in the order the host sends them; the device spins
inside the kernels gate the order and the credit (v100-pfgraph-abi-1109.md). What this class owns is everything that
needs no card and is tested on the CPU: the bucket route, the in-order enqueue, the capture order (the biggest bucket FIRST, ONE pool for all of them), the
counters, the FEATURE-EFFECT line and the NAMED defect path (eager, counted). The card supplies the card-bound callables (the piece body, the graph factory, the
capture context, the sync, the dry-run bookkeeping) and its own ladder / bucket functions (the V100 restates them -- ``python -I`` cannot import formhp_rows --
and a test pins both copies against ``formhp_rows``).

Parameters that differ per card family and nothing else: the error class raised for a protocol break, the log mark and the FEATURE-EFFECT name
(``FORMHP-V100-PFGRAPH`` / ``v100-pf-graph`` for the V100, ``FORMHP-PEER-PFGRAPH`` / ``peer-pf-graph`` for the 3080), and the optional extra fields of the effect line.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

#: the live eager counter: a line at the FIRST and at every 64th eager window of a reason (by count, never by a clock)
EAGER_LINE_EVERY = 64
#: the FEATURE-EFFECT line comes at the first two windows and every 512th (by count)
EFFECT_LINE_EVERY = 512


#: ``eager_live_line``: no seat field (a 3080 peer has no seat number); a V100 passes its seat (even None, written as before)
_NO_SEAT = object()


def eager_live_line(by: Dict[str, int], reason: str, rows: int, chunks: int, total: int, *, rank: int, seat: Any = _NO_SEAT,
                    label: str = "V100 EAGER", every: int = EAGER_LINE_EVERY, quiet: bool = False) -> Optional[str]:
    """formhp-v100eagerlive-1110 (shared by every peer card, formhp-pf3080-1110 "ein Code"): count one eager round under ``reason`` in ``by`` (the breakdown of
    the peer's eager_rounds) and return the live line ``<label> reason=<r> bs=- rows=<dense rows> chunks=<n> n=<events of this reason> total=<``total``> rank=
    [seat=]`` at the 1st and then at every ``every``-th event of that reason (a count at the eager branch, never a clock); None when no line is due. ``total`` is the
    number of ALL eager rounds, this one included. ``bs`` is not known to a peer (the header names rows and chunks only) and reads ``-``. The V100 label is
    ``V100 EAGER`` (the watchers grep it, devtools check_sitze16_boot / v100_eager_historie), the 3080 peers write ``3080 EAGER`` with the same fields.
    ``quiet``: count only, never a line (the event's own line was written elsewhere: ``PrefillGraphs.note_eager`` for a prefill defect -- no double live lines)."""
    n = by[reason] = by.get(reason, 0) + 1
    if quiet:
        return None
    if n == 1 or n % max(1, int(every)) == 0:
        return (f"{label} reason={reason} bs=- rows={int(rows)} chunks={int(chunks)} n={n} total={int(total)} rank={rank}"
                + (f" seat={seat}" if seat is not _NO_SEAT else ""))
    return None


#: formhp-pfstueckzeit-1122 FORMHP-PEER-PFTIME: the device's time sums of the pieces of ONE window (kernel words FORMHP_PF_T_*, ns)
PFTIME_MARK = "FORMHP-PEER-PFTIME"
#: (field of the line, kernel word): sums over the window's pieces
PFTIME_SUMS = (("req0", "FORMHP_PF_T_REQ0"), ("req", "FORMHP_PF_T_REQ"), ("gap", "FORMHP_PF_T_GAP"), ("recv", "FORMHP_PF_T_RECV"), ("mid", "FORMHP_PF_T_MID"),
               ("credit", "FORMHP_PF_T_CREDIT"), ("send", "FORMHP_PF_T_SEND"), ("flag", "FORMHP_PF_T_FLAG"))
PFTIME_LEGEND = ("(device ns of the piece kernels summed over the window's pieces, in ms: req0 = wait for the request of chunk 0 of a layer (the host's dense "
                 "layers lie in it); req = wait for the request of a later chunk (the HOST is late); gap = the stream between two pieces; recv = header + row "
                 "copy; mid = the expert pass; credit = wait until the host consumed the slot's previous partial (the HOST is late); send = rows into the host's "
                 "slot + fence; flag = read-back + flags; late = pieces that really waited (> 20 us); us_per_piece: req over the chunks k > 0, the others over all)")


def piece_time(K: Any, pf: Sequence[int]) -> Optional[Dict[str, float]]:
    """The time words of a window's ``pf_state`` copy as ms (and the two counts); None when the kernel source has no time words (an older library)."""
    if "FORMHP_PF_T0" not in K:
        return None
    out: Dict[str, float] = {name: int(pf[int(K[key])]) / 1e6 for name, key in PFTIME_SUMS}
    out["req_late"] = int(pf[int(K["FORMHP_PF_N_REQ_LATE"])])
    out["credit_late"] = int(pf[int(K["FORMHP_PF_N_CREDIT_LATE"])])
    out["req_max"] = int(pf[int(K["FORMHP_PF_T_REQ_MAX"])]) / 1e6
    out["credit_max"] = int(pf[int(K["FORMHP_PF_T_CREDIT_MAX"])]) / 1e6
    return out


def piece_time_line(t: Dict[str, float], *, rank: int, seat: Any, round_no: int, bucket: int, n_chunks: int, layers: int, pieces: int, win_ms: float,
                    empty: bool = False) -> str:
    """One line per multi-chunk window: where the card's time went, per phase of a piece, and who made it wait."""
    later = max(1, int(layers) * max(0, int(n_chunks) - 1))    # the pieces of the chunks k > 0
    n = max(1, int(pieces))
    own = t["gap"] + t["recv"] + t["mid"] + t["send"] + t["flag"]            # the card's own time
    host = t["req"] + t["credit"]                                            # the card waited for the host inside a layer
    per = ",".join(f"{name}:{(t[name] * 1e3 / (later if name == 'req' else n)):.0f}" for name, _k in PFTIME_SUMS if name != "req0")
    return (f"{PFTIME_MARK} rank={rank} seat={seat} round={round_no} bucket={bucket} chunks={n_chunks} pieces={pieces} empty={int(bool(empty))} win_ms={win_ms:.1f} "
            f"req0_ms={t['req0']:.1f} req_ms={t['req']:.1f} req_late={t['req_late']}/{later} req_max_ms={t['req_max']:.2f} gap_ms={t['gap']:.1f} "
            f"recv_ms={t['recv']:.1f} mid_ms={t['mid']:.1f} credit_ms={t['credit']:.1f} credit_late={t['credit_late']}/{n} credit_max_ms={t['credit_max']:.2f} "
            f"send_ms={t['send']:.1f} flag_ms={t['flag']:.1f} own_ms={own:.1f} waits_for_host_ms={host:.1f} us_per_piece={per} {PFTIME_LEGEND}")


def split_prefill_header(word: int) -> Tuple[int, int, bool]:
    """Header word 3 of a prefill request -> (dense rows, rows in the slot, compact). Compact (formhp-pfcompact-1106): bit 31 | dense << 16 | n
    (n <= dense hit rows follow); full: the word is the row count."""
    word = int(word) & 0xFFFFFFFF
    if word & 0x80000000:
        return (word >> 16) & 0x7FFF, word & 0xFFFF, True
    return word, word, False


def window_order(layers: int, n_chunks: int) -> List[Tuple[int, int]]:
    """The (layer, chunk) order the host sends a window in and the pieces are enqueued in: layer-major, chunk-minor (48 * C entries)."""
    return [(L, k) for L in range(int(layers)) for k in range(int(n_chunks))]


class PrefillGraphs:
    """The captured prefill pieces of one peer: ``graphs[(layer, bucket)]``, the ladder, the stats, and the named defect path."""

    WIN_MS_KEEP = 4096
    #: the NOT-CAPTURED boot line's word for "no larger captured bucket" and the FALLBACK line's tail: the V100 refuses to join (join_refusal), the 3080 peers keep
    #: serving (their decode graphs stay) and run such windows on the named + counted eager defect path
    NO_SUBSTITUTE = "NONE (eager defect path)"
    NO_LARGER_NOTE = "no larger one = the windows of that bucket run the eager defect path, counted"

    def __init__(self, layers: int, ladder: Sequence[int], sub_chunk_rows: int, *, bucket_for: Callable[[Sequence[int], int, int], int],
                 rank: int = 0, emit: Callable[[str], None] = print, error: type = RuntimeError, mark: str = "FORMHP-PEER-PFGRAPH",
                 effect_name: str = "peer-pf-graph", effect_extra: Optional[Callable[[], str]] = None, eager_every: int = EAGER_LINE_EVERY):
        self.layers, self.ladder, self.S, self.rank, self.emit = int(layers), tuple(int(b) for b in ladder), int(sub_chunk_rows), int(rank), emit
        self.bucket_for, self.error, self.mark, self.effect_name, self.effect_extra = bucket_for, error, str(mark), str(effect_name), effect_extra
        self.eager_every = max(1, int(eager_every))
        self.graphs: Dict[Tuple[int, int], Any] = {}
        self.missing: Dict[int, str] = {}          # bucket -> why its pieces are not there (a named capture failure)
        self.off_why: Optional[str] = None         # the whole path is off: the reason (named)
        self.off_expected = False                  # True: no window of this kind is ever sent (prefill=False seat) -- not a defect
        self.capture_order: List[int] = []
        self.pool_mib = 0
        self.static_mib = 0
        self.pool_token: Any = None
        self.dev: Dict[str, Any] = {}              # the kernels' own counters (pf_state), read at the end of the peer
        self._named: set = set()
        self.route_key = ""                        # formhp-v100eagerlive-1110: the STABLE short name of the last route() defect (the live line's reason suffix)
        self.route_up_from = 0                     # formhp-v100eagerlive-1110: the window's OWN bucket when route() served it in a larger one, else 0
        self._effect_n = 0
        self.stats: Dict[str, Any] = {"windows": 0, "pieces": 0, "eager_prefill": 0, "eager_why": {}, "hist": {}, "pad_rows": 0, "cap_rows": 0, "bucket_up": 0,
                                       "multi_windows": 0, "chunks": 0, "win_ms_sum": 0.0, "c0_hit_rows": 0, "c0_dense_rows": 0}
        self._win_ms: List[float] = []             # the last WIN_MS_KEEP window wall times (ms), measured at the window's edge

    # ---------------------------------------------------------------------------------------------------------------- capture
    def off(self, why: str, *, expected: bool = False) -> None:
        self.off_why, self.off_expected = str(why), bool(expected)
        self.emit(f"{self.mark} OFF rank={self.rank}: {why}" + ("" if expected else " -- prefill windows run the EAGER defect path, counted (eager_prefill)"))

    def capture(self, body: Callable[[int, int], None], *, new_graph: Callable[[], Any], capture_ctx: Callable[[Any, Any], Any], prepare: Callable[[], None],
                sync: Callable[[], None], check: Callable[[int, int], None], free_mib: Callable[[], int], pool: Any = None,
                after_bucket: Optional[Callable[[int], None]] = None, skip_bucket: Optional[Callable[[int], Optional[str]]] = None) -> Any:
        """One graph per (layer, bucket), the BIGGEST bucket first (the smaller captures reuse the bigger one's pool memory), every capture in the ONE
        pool handed in (the decode round graphs' pool) -- never the PF2b stage's. Per piece: a DRY warm-up (the abort word set, so the receive drains and
        the pass runs on masked rows: kernels are loaded and compiled HERE, never in a capture), the capture, a DRY replay and its check. A bucket whose
        capture fails is dropped as a whole and NAMED (``FALLBACK next-larger``: its windows run in the next larger CAPTURED bucket, see :meth:`route`; with none the eager defect path); the others stay. ``skip_bucket(B)`` (the 3080's VRAM guard) returns a reason to
        leave a bucket out BEFORE it is captured -- named the same way, the others stay. Returns the last pool handle."""
        t0, mib0 = time.time(), int(free_mib())
        for B in sorted(self.ladder, reverse=True):
            got: Dict[int, Any] = {}
            why_skip = skip_bucket(B) if skip_bucket is not None else None
            try:
                if why_skip is not None:
                    raise RuntimeError(why_skip)
                for L in range(self.layers):
                    prepare()
                    body(L, B)
                    sync()
                    g = new_graph()
                    with capture_ctx(g, pool):
                        body(L, B)
                    pool = g.pool()
                    got[L] = g
                    g.replay()
                    sync()
                    check(L, B)
            except Exception as exc:  # noqa: BLE001 -- named; the rest of the ladder is still captured
                why = f"{type(exc).__name__}: {exc}"[:300]
                self.missing[B] = why
                self.emit(f"{self.mark} FALLBACK next-larger (bucket {B}: {why}) -- windows of this width run in the next larger CAPTURED bucket (padded as usual, "
                          f"route()); {self.NO_LARGER_NOTE}")
                got = {}
            if got:
                for L, g in got.items():
                    self.graphs[(L, B)] = g
                self.capture_order.append(B)
            if after_bucket is not None:
                after_bucket(B)
        self.pool_token = pool
        self.pool_mib = max(0, mib0 - int(free_mib()))
        if self.missing:   # formhp-v100eagerlive-1110: ONE boot line with every bucket that was not captured and who serves its windows instead
            self.emit(f"{self.mark} NOT-CAPTURED rank={self.rank} buckets={sorted(self.missing)} -- "
                      + "; ".join(f"{b}: {self.missing[b][:120]} -> served by {self.substitute(b) or self.NO_SUBSTITUTE}" for b in sorted(self.missing)))
        self.emit(f"{self.mark} captured {len(self.graphs)} prefill pieces ({self.layers} layers x buckets {sorted(b for b in self.ladder if b not in self.missing)}, "
                  f"biggest first) in {time.time() - t0:.1f}s, pool {self.pool_mib} MiB (shared with the decode round graphs)")
        return pool

    # ---------------------------------------------------------------------------------------------------------------- serve
    def _complete(self, B: int) -> bool:
        """The pieces of bucket ``B`` are all there (every layer captured, no named capture failure)."""
        return B not in self.missing and all((L, B) in self.graphs for L in range(self.layers))

    def substitute(self, B: int) -> Optional[int]:
        """formhp-v100eagerlive-1110: the smallest CAPTURED bucket >= ``B`` (B itself when it is captured), None when there is none."""
        for r in self.ladder:
            if int(r) >= int(B) and self._complete(int(r)):
                return int(r)
        return None

    def join_refusal(self) -> Optional[str]:
        """formhp-v100eagerlive-1110: the line that names why this peer must not join, or None. The BIGGEST bucket (S, the one every multi-chunk window
        and every chunk of one uses) has no larger bucket to fall back to: when its capture failed, its windows would run eager. The V100 peer refuses to
        join BY NAME (bucket and reason) instead; the 3080 peers (decode graphs stay, formhp_peer_pfgraph) keep the named + counted eager defect path.
        A smaller bucket that failed is served by the next larger captured one (route)."""
        if not self.ladder:
            return None
        top = int(self.ladder[-1])
        if self._complete(top):
            return None
        why = self.missing.get(top) or "pieces not captured"
        return f"prefill bucket {top} (the biggest, S) is not captured: {why} -- no larger bucket to serve its windows; refused instead of running them eager"

    def route(self, dense0: int, n_chunks: int) -> Tuple[Optional[int], str]:
        """(bucket, "") for a window the graph path serves, else (None, why) -- the why names the defect path. formhp-v100eagerlive-1110: a bucket whose capture
        failed is replaced by the next larger CAPTURED one (the rows are padded further, as ceil does anyway; ``route_up_from`` = the window's own bucket);
        only when there is none (the biggest one is missing) is the window a defect. ONE route for every peer card."""
        B = self.bucket_for(self.ladder, dense0, n_chunks)   # a chunk over S raises (protocol)
        # ``route_key`` = the STABLE short name of the defect (the live line's reason suffix); the why below carries numbers
        self.route_up_from = 0
        if self.off_why is not None:
            self.route_key = "pf_graph_off"
            return None, self.off_why
        R = self.substitute(B)
        if R is None:
            self.route_key = "bucket_missing" if B in self.missing else "pieces_missing"
            return None, (f"bucket {B}: {self.missing[B]}" if B in self.missing else f"bucket {B}: pieces not captured") + " (no larger captured bucket)"
        self.route_key = ""
        self.route_up_from = B if R != B else 0
        return R, ""

    def enqueue(self, B: int, n_chunks: int) -> int:
        """All ``layers * n_chunks`` pieces of one window, in the order the host sends them (layer-major, chunk-minor). No wait in between: the device
        spins of the pieces gate the order. Returns the piece count."""
        gs = [self.graphs[(L, int(B))] for L in range(self.layers)]   # all there before anything launches
        n = 0
        for g in gs:
            for _ in range(int(n_chunks)):
                g.replay()
                n += 1
        return n

    def note_window(self, B: int, dense0: int, n_chunks: int, pieces: int, *, win_ms: Optional[float] = None, hit0: Optional[int] = None) -> Optional[str]:
        """Book one served window; the FEATURE-EFFECT line when it is due (the first two and every 512th window: by count, never by a clock).
        ``win_ms``: the window's wall time (perf_counter at its two edges); ``hit0``: the hit rows of chunk 0 (a compact header's n; the eager round's
        ``compact_rows`` counters are gone on this path, only chunk 0 is seen at layer 0 -- exact sums need device counters)."""
        s = self.stats
        s["windows"] += 1
        s["pieces"] += int(pieces)
        s["chunks"] += int(n_chunks)
        if win_ms is not None:
            s["win_ms_sum"] += float(win_ms)
            self._win_ms.append(float(win_ms))
            if len(self._win_ms) > self.WIN_MS_KEEP:
                del self._win_ms[: len(self._win_ms) - self.WIN_MS_KEEP]
        if hit0 is not None:
            s["c0_hit_rows"] += int(hit0)
            s["c0_dense_rows"] += int(dense0)
        s["hist"][int(B)] = s["hist"].get(int(B), 0) + 1
        if int(n_chunks) == 1:   # exact padding only for a single chunk: the last chunk of a window is padded blind (layer 0 does not know its size)
            s["pad_rows"] += int(B) - int(dense0)
            s["cap_rows"] += int(B)
        else:
            s["multi_windows"] += 1
        self._effect_n += 1
        if self._effect_n <= 2 or self._effect_n % EFFECT_LINE_EVERY == 0:
            return self.effect_line()
        return None

    def note_eager(self, why: str, dense0: int, n_chunks: int) -> None:
        """The window runs the eager round although it is a prefill window: a DEFECT PATH, counted at every window and NAMED live per reason -- a line at the
        first and at every ``eager_every``-th (64th) window of that reason (a count, not a clock)."""
        s = self.stats
        s["eager_prefill"] += 1
        n = s["eager_why"][why] = s["eager_why"].get(why, 0) + 1
        if n == 1 or n % self.eager_every == 0:
            self._named.add(why)
            self.emit(f"{self.mark} EAGER rank={self.rank}: a prefill window ({n_chunks} chunk(s), {dense0} dense rows in chunk 0) runs the eager round: "
                      f"{why} -- defect path, counted (eager_prefill must be 0; this reason {n}x, {s['eager_prefill']}x in all)")

    def note_up(self, own: int, used: int) -> None:
        """formhp-v100eagerlive-1110: a window of bucket ``own`` ran in the captured bucket ``used`` > own (its own capture failed at the boot): counted
        (stats bucket_up, on the FEATURE-EFFECT line) and named once per own bucket; NOT an eager window."""
        self.stats["bucket_up"] += 1
        key = f"up:{own}"
        if key not in self._named:
            self._named.add(key)
            self.emit(f"{self.mark} UP rank={self.rank}: a window of bucket {own} runs in the captured bucket {used} (capture of {own}: {self.missing.get(own, '?')[:160]})"
                      " -- padded, under the graph, not eager (bucket_up counts them)")

    def pad_ratio(self) -> float:
        return (self.stats["pad_rows"] / self.stats["cap_rows"]) if self.stats["cap_rows"] else 0.0

    def win_pct(self, q: float) -> float:
        v = sorted(self._win_ms)
        return v[min(len(v) - 1, int(q * len(v)))] if v else 0.0

    def effect_line(self) -> str:
        s = self.stats
        return (f"FEATURE-EFFECT name={self.effect_name} metric=eager_prefill side=peer rank={self.rank} prefill_graph_pieces={s['pieces']} "
                f"windows={s['windows']} eager_prefill={s['eager_prefill']} pad_ratio={self.pad_ratio():.3f} pool_mib={self.pool_mib} "
                f"static_mib={self.static_mib} buckets={','.join(str(b) for b in sorted(set(self.ladder) - set(self.missing)))} "
                f"hist={dict(sorted(s['hist'].items()))} multi_chunk_windows={s['multi_windows']} chunks={s['chunks']} "
                f"win_ms_p50={self.win_pct(0.5):.2f} win_ms_p90={self.win_pct(0.9):.2f} ms_per_piece={s['win_ms_sum'] / max(1, s['pieces']):.3f} "
                f"c0_hit_rows={s['c0_hit_rows']} c0_dense_rows={s['c0_dense_rows']} bucket_up={s['bucket_up']}"
                + ("".join(f" dev_{k}={v}" for k, v in self.dev.items()))
                + ((" " + extra) if (extra := (self.effect_extra() if self.effect_extra is not None else "")) else ""))
