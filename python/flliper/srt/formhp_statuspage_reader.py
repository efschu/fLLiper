# SPDX-License-Identifier: Apache-2.0
"""formhp-statusseite-1109: the REFERENCE READER of the Form B round engine's live status page -- standard library only (mmap, struct, os,
glob), so the server TUI on the host loads this file by path (``python3 -I``) without the flliper package, torch or the venv.

The page (layout v2, v1 still readable: ``layers/moe/formhp_csrc/formhp_statuspage.h``, table) is a
file in the container's ``/dev/shm`` (``FLLIPER_FORMHP_SHM_DIR``): ``formhp-status-r<rank>-<pid>.page``; from the host through
``/proc/<container pid>/root/dev/shm``. The engine thread writes one 128-byte record per round into a ring of 256 and the header's ``head``
(records published) behind it; each record has its own sequence word (2n+1 while record n is written, 2n+2 once complete): a read is valid
when the word is 2n+2 before AND after the data were copied. Python's three separate reads (seq, data, seq) are ordered by the program on
x86-64 (TSO keeps loads in order) -- the C++ reader side would need an acquire fence between the data and the second seq load.

The reader never writes to the page and never blocks the writer: a record being written (odd) or already overwritten (a later seq) is
reported, not waited for.

    python3 -I formhp_statuspage_reader.py --pid <container pid>           # newest page of that container, one summary
    python3 -I formhp_statuspage_reader.py --dir /dev/shm --follow         # every new round as it comes (10 Hz poll)
"""

from __future__ import annotations

import glob
import mmap
import os
import struct
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

MAGIC = 0x5054415453504846  # b"FHPSTATP" little-endian
VERSION = 2               # what the writer (formhp_statuspage.Page) stamps; tuisignal-1109 S2: record word 15 upper half = gen, seat blocks
SUPPORTED_VERSIONS = (1, 2)   # what this reader reads (v1: gen 0, no seat blocks)
HDR = 4096
REC = 128
RING = 256
TOTAL = HDR + REC * RING

OFF_HEAD = 64
OFF_ENGINE = 128
OFF_PREFILL = 256
NONE_ROUND = 0xFFFFFFFFFFFFFFFF

# tuisignal-1109 S2: the seat blocks (Sitzblock, Zeile -> Anfrage), two slots, written by Python at a composition event only
OFF_SEATS = 320
SEAT_STRIDE = 320
SEAT_SLOTS = 2
SEAT_ROWS = 8
SEAT_ENTRY = 32
SEAT_HDR = 32
SEAT_BYTES = SEAT_HDR + SEAT_ROWS * SEAT_ENTRY

PAGE_GLOB = "formhp-status-*.page"

# header: magic Q, version I, header_bytes I, total Q, rec_bytes I, ring_n I, pid I, rank i, created Q, created_rt Q, flags Q, head Q,
# tid Q, attach_ns Q  (bytes 0..87)
_HDR_FMT = struct.Struct("<QIIQIIIiQQQQQQ")
# record words 1..15 (bytes 8..127)
_REC_FMT = struct.Struct("<QQQQQiiHHIQ8sIIIIQiiIIII")
# engine block words 1..11 (bytes 136..223)
_ENG_FMT = struct.Struct("<IiQQQIIQQQqqii")
_U64 = struct.Struct("<Q")
_SEAT_HEAD = struct.Struct("<QQII")
_SEAT_ROW = struct.Struct("<QIIIIQ")        # rid64, prompt, out0, limit, cached, reserved
assert _SEAT_HEAD.size == SEAT_HDR - 8 and _SEAT_ROW.size == SEAT_ENTRY

assert _HDR_FMT.size == 88 and _REC_FMT.size == REC - 8 and _ENG_FMT.size == 88

PHASES = {0: "none", 1: "decode_run", 2: "decode_cmd", 3: "other_cmd", 4: "prefill"}
STATUS = {0: "ok", 1: "declined", 2: "error"}
STATES = {0: "idle", 1: "run", 2: "command", 3: "closed"}
END_STATUS = {0: "-", 1: "done", 2: "declined", 3: "error", 4: "stopped"}
WHY = {0: "-", 1: "boundary", 2: "stop_id", 3: "length", 4: "mapper", 5: "grant", 6: "ring", 7: "all_retired"}
FLAG_ATTACHED, FLAG_CLOSED = 1, 2


class PageError(RuntimeError):
    """Not a status page this reader understands (magic / version / sizes) -- by name, never a guess."""


@dataclass
class Record:
    n: int
    round: int
    t_begin_ns: int
    wall_ns: int
    spin_ns: int
    host_ns: int
    program: int
    ops: int
    phase: int
    status: int
    bs: int
    acc_round: Optional[int]
    acc: Tuple[int, ...]
    acc_sum: int
    acc_rows: int
    live_mask: int
    retired: int
    slow_ns: int
    slow_op: int
    slow_kind: int
    prefill_tokens: int
    why: int
    lag: int
    gen: int = 0     # tuisignal-1109 S2: low 32 bits of the steady gate's composition generation (0 = COMMAND round / v1 page)

    @property
    def phase_name(self) -> str:
        return PHASES.get(self.phase, str(self.phase))

    @property
    def status_name(self) -> str:
        return STATUS.get(self.status, str(self.status))


@dataclass
class EngineState:
    state: int
    program: int
    since_ns: int
    first_round: int
    runs: int
    end_status: int
    end_why: int
    end_round: int
    end_rounds: int
    end_t_ns: int
    end_why_row: int
    end_why_value: int
    end_error_code: int
    end_error_op: int

    @property
    def state_name(self) -> str:
        return STATES.get(self.state, str(self.state))


@dataclass
class SeatRow:
    rid64: int        # int(rid[:16], 16); 0 = no hex rid
    prompt: int
    out0: int
    limit: int        # max_new_tokens, 0 = default
    cached: int


@dataclass
class SeatBlock:
    """One composition's rows: row i of the round records with this ``gen`` is ``rows_list[i]`` (i < min(rows, SEAT_ROWS))."""
    slot: int
    gen: int
    t_ns: int
    rows: int
    rows_list: Tuple[SeatRow, ...]


def raw_words(n: int, data: Tuple) -> Record:
    (rnd, t0, wall, spin, host, prog, ops, phase, status, bs, acc_round, acc, acc_sum, acc_rows, live, retired, slow_ns, slow_op,
     slow_kind, pf, why, lag, gen) = data
    return Record(n=n, round=rnd, t_begin_ns=t0, wall_ns=wall, spin_ns=spin, host_ns=host, program=prog, ops=ops, phase=phase,
                  status=status, bs=bs, acc_round=None if acc_round == NONE_ROUND else acc_round,
                  acc=tuple(acc[:acc_rows]) if acc_round != NONE_ROUND else (), acc_sum=acc_sum, acc_rows=acc_rows, live_mask=live,
                  retired=retired, slow_ns=slow_ns, slow_op=slow_op, slow_kind=slow_kind, prefill_tokens=pf, why=why, lag=lag, gen=gen)


def check_header(buf, size: int) -> Dict[str, int]:
    """The header's fields; PageError when this is not a v1 page of the size the file has."""
    if size < 88:
        raise PageError(f"status page: {size} B is shorter than its header")
    (magic, version, hdr, total, rec, ring, pid, rank, created, created_rt, flags, head, tid, attach_ns) = _HDR_FMT.unpack_from(buf, 0)
    if magic != MAGIC:
        raise PageError(f"status page: magic {magic:#x} != {MAGIC:#x}")
    if version not in SUPPORTED_VERSIONS:
        raise PageError(f"status page: version {version}, this reader reads {SUPPORTED_VERSIONS}")
    if hdr != HDR or rec != REC or ring != RING or total != TOTAL:
        raise PageError(f"status page: header/record/ring/total {hdr}/{rec}/{ring}/{total} != {HDR}/{REC}/{RING}/{TOTAL}")
    if size < total:
        raise PageError(f"status page: file {size} B < total {total} B")
    return {"version": version, "total": total, "pid": pid, "rank": rank, "created_mono_ns": created, "created_real_ns": created_rt,
            "flags": flags, "head": head, "writer_tid": tid, "attach_ns": attach_ns}


class StatusPageReader:
    """Read-only mapping of one status page. :meth:`poll` = the TUI's 10 Hz call: every record since the last poll + the engine block."""

    def __init__(self, path: str):
        self.path = path
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size < HDR:
                raise PageError(f"status page {path}: {size} B")
            self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        finally:
            os.close(fd)
        self.size = size
        self.hdr = check_header(self.mm, size)
        self.cursor = 0          # the next record index poll() wants
        self.lost = 0            # records overwritten before a poll reached them (ring overflow)
        self.retries = 0         # reads that met a record being written and read it again
        self.round_gen: Dict[int, int] = {}   # round -> gen of the records seen (resolves the gen an accept[] belongs to, see acc_gen)

    def close(self) -> None:
        try:
            self.mm.close()
        except (BufferError, ValueError):
            pass

    def header(self) -> Dict[str, int]:
        return check_header(self.mm, self.size)

    def head(self) -> int:
        return _U64.unpack_from(self.mm, OFF_HEAD)[0]

    def flags(self) -> int:
        return _U64.unpack_from(self.mm, 56)[0]

    def read_record(self, n: int, tries: int = 3) -> Tuple[Optional[Record], str]:
        """Record n: (record, "ok") or (None, "lost") when a later record took the slot, (None, "busy") when it stayed in work for
        ``tries`` reads, (None, "future") when it was never published."""
        off = HDR + (n % RING) * REC
        want = 2 * n + 2
        for _ in range(max(1, tries)):
            s1 = _U64.unpack_from(self.mm, off)[0]
            if s1 != want:
                if s1 > want + 1:
                    return None, "lost"
                if s1 < 2 * n + 1:
                    return None, "future"
                self.retries += 1      # 2n+1: being written right now
                continue
            data = _REC_FMT.unpack_from(self.mm, off + 8)
            s2 = _U64.unpack_from(self.mm, off)[0]
            if s2 == s1:
                return raw_words(n, data), "ok"
            if s2 > want + 1:
                return None, "lost"
            self.retries += 1
        return None, "busy"

    def read_raw(self, n: int, tries: int = 3) -> Tuple[Optional[Tuple], str]:
        """The 15 data words of record n under the same protocol (the tests' synthetic writer checks them word by word)."""
        off = HDR + (n % RING) * REC
        want = 2 * n + 2
        for _ in range(max(1, tries)):
            s1 = _U64.unpack_from(self.mm, off)[0]
            if s1 != want:
                if s1 > want + 1:
                    return None, "lost"
                if s1 < 2 * n + 1:
                    return None, "future"
                continue
            data = struct.unpack_from("<15Q", self.mm, off + 8)
            if _U64.unpack_from(self.mm, off)[0] == s1:
                return data, "ok"
        return None, "busy"

    def records_since(self, n0: int, limit: int = RING) -> Tuple[List[Record], int, int]:
        """(records n0.. up to head - 1 that are still in the ring, lost count, next cursor)."""
        head = self.head()
        first = max(int(n0), head - RING, 0)
        lost = max(0, first - int(n0))
        out: List[Record] = []
        n = first
        while n < head and len(out) < limit:
            r, why = self.read_record(n)
            if r is not None:
                out.append(r)
            elif why == "lost":
                lost += 1
            elif why in ("busy", "future"):
                break   # the writer is on it: the next poll takes it
            n += 1
        return out, lost, n

    def seats(self, tries: int = 3) -> List[SeatBlock]:
        """The seat blocks (tuisignal-1109 S2) that are complete and written at least once, each read under its own seqlock (cseq even and
        unchanged around the copy); a block being written is retried ``tries`` times, then skipped (the next poll takes it). v1 page: [].
        Newest composition last (by ``gen`` order of writing: ``t_ns``)."""
        if self.hdr.get("version", 1) < 2:
            return []
        out: List[SeatBlock] = []
        for k in range(SEAT_SLOTS):
            off = OFF_SEATS + k * SEAT_STRIDE
            for _ in range(max(1, tries)):
                c1 = _U64.unpack_from(self.mm, off)[0]
                if c1 & 1:
                    self.retries += 1
                    continue
                if c1 == 0:
                    break    # never written
                gen, t_ns, rows, _res = _SEAT_HEAD.unpack_from(self.mm, off + 8)
                n = min(rows, SEAT_ROWS)
                lst = tuple(SeatRow(*_SEAT_ROW.unpack_from(self.mm, off + SEAT_HDR + SEAT_ENTRY * r)[:5]) for r in range(n))
                if _U64.unpack_from(self.mm, off)[0] == c1:
                    out.append(SeatBlock(slot=k, gen=gen, t_ns=t_ns, rows=rows, rows_list=lst))
                    break
                self.retries += 1
        out.sort(key=lambda b: b.t_ns)
        return out

    def acc_gen(self, rec: Record) -> int:
        """The composition generation the record's ``acc[]`` belongs to. Record n carries the accept of ``acc_round`` (lag records back), which can
        belong to the OLD composition when n is one of the first records after a switch: the gen of the record that WAS round ``acc_round``
        (every issued round has its own record) is the right one. Falls back to the record's own gen when that record was not seen."""
        if rec.acc_round is None:
            return rec.gen
        return self.round_gen.get(rec.acc_round, rec.gen)

    def rows_for(self, rec: Record, seats: Optional[List[SeatBlock]] = None) -> Optional[SeatBlock]:
        """The seat block that maps the rows of ``rec.acc`` to requests: the block whose gen is the one the accept belongs to (``acc_gen``).
        None = no such block (the page is v1, the block is not written yet or was replaced by two newer compositions): the caller keeps the
        row unmapped, never maps through another generation."""
        gen = self.acc_gen(rec) & 0xFFFFFFFF
        if gen == 0:
            return None      # a COMMAND round / v1 page carries no generation
        # the NEWEST block of that gen wins (seats() is oldest first): a gen that two blocks carry is the younger composition's
        for b in reversed(self.seats() if seats is None else seats):
            if b.gen == gen:
                return b
        return None

    def poll(self, limit: int = RING) -> Tuple[List[Record], Optional[EngineState]]:
        recs, lost, nxt = self.records_since(self.cursor, limit)
        rg = self.round_gen
        for r in recs:
            rg[r.round] = r.gen
        if len(rg) > 4 * RING:     # bounded: keep the newest 2 rings' worth of rounds
            for k in sorted(rg)[: len(rg) - 2 * RING]:
                del rg[k]
        self.lost += lost
        self.cursor = nxt
        return recs, self.engine()

    def engine(self, tries: int = 3) -> Optional[EngineState]:
        for _ in range(max(1, tries)):
            e1 = _U64.unpack_from(self.mm, OFF_ENGINE)[0]
            if e1 & 1:
                continue
            data = _ENG_FMT.unpack_from(self.mm, OFF_ENGINE + 8)
            if _U64.unpack_from(self.mm, OFF_ENGINE)[0] == e1:
                return EngineState(*data)
        return None


def find_pages(directory: str = "/dev/shm") -> List[str]:
    """The status pages in ``directory``, newest (largest created_mono_ns) first; unreadable / foreign files are skipped."""
    found: List[Tuple[int, str]] = []
    for p in glob.glob(os.path.join(directory, PAGE_GLOB)):
        try:
            with open(p, "rb") as f:
                head = f.read(88)
            created = _HDR_FMT.unpack_from(head, 0)[8] if len(head) == 88 and _U64.unpack_from(head, 0)[0] == MAGIC else -1
        except OSError:
            continue
        if created >= 0:
            found.append((created, p))
    return [p for _c, p in sorted(found, reverse=True)]


def container_dir(pid: int, inner: str = "/dev/shm") -> str:
    """The container's shm seen from the host: /proc/<container pid>/root/<inner>."""
    return f"/proc/{int(pid)}/root{inner}"


def summary(recs: List[Record], eng: Optional[EngineState], now_ns: Optional[int] = None) -> str:
    now_ns = time.monotonic_ns() if now_ns is None else now_ns
    # the effective round: t_begin of consecutive OK records of the same decode phase (RUN: the lag spin clocks the issue to the card)
    ok = [r for r in recs if r.status == 0 and r.phase in (1, 2)]
    per = [b.t_begin_ns - a.t_begin_ns for a, b in zip(ok, ok[1:]) if b.n == a.n + 1 and b.phase == a.phase]
    per.sort()
    p50 = per[len(per) // 2] / 1e6 if per else 0.0
    acc = sum(r.acc_sum for r in recs if r.acc_round is not None)
    span = (recs[-1].t_begin_ns - recs[0].t_begin_ns) / 1e9 if len(recs) > 1 else 0.0
    last = recs[-1] if recs else None
    eng_s = "engine=?" if eng is None else (f"engine={eng.state_name} since={(now_ns - eng.since_ns) / 1e6:.0f}ms "
                                            f"last_end={END_STATUS.get(eng.end_status, eng.end_status)}/{WHY.get(eng.end_why, eng.end_why)}")
    if last is None:
        return f"rounds=0 {eng_s}"
    return (f"rounds={len(recs)} last_round={last.round} phase={last.phase_name} bs={last.bs} ms_round_p50={p50:.2f} "
            f"tok={acc} tok_s={acc / span if span > 0 else 0.0:.1f} acc_last={list(last.acc)} {eng_s}")


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="read the Form B round engine's live status page")
    ap.add_argument("--pid", type=int, help="container pid on the host (docker inspect -f '{{.State.Pid}}' ...)")
    ap.add_argument("--dir", default=None, help="directory holding the page (default /dev/shm, or the container's via --pid)")
    ap.add_argument("--path", default=None, help="the page file itself")
    ap.add_argument("--follow", action="store_true", help="poll at --hz and print every new round")
    ap.add_argument("--hz", type=float, default=10.0)
    a = ap.parse_args(argv)
    path = a.path
    if path is None:
        d = a.dir or (container_dir(a.pid) if a.pid else "/dev/shm")
        pages = find_pages(d)
        if not pages:
            print(f"no status page in {d}", file=sys.stderr)
            return 2
        path = pages[0]
    rd = StatusPageReader(path)
    print(f"{path}: {rd.hdr}")
    rd.cursor = max(0, rd.head() - RING)
    if not a.follow:
        recs, eng = rd.poll()
        print(summary(recs, eng))
        return 0
    try:
        while True:
            recs, eng = rd.poll()
            for r in recs:
                print(f"n={r.n} round={r.round} {r.phase_name}/{r.status_name} bs={r.bs} wall={r.wall_ns / 1e6:.2f}ms "
                      f"spin={r.spin_ns / 1e6:.2f}ms host={r.host_ns / 1e6:.2f}ms acc[{r.acc_round}]={list(r.acc)} why={WHY.get(r.why, r.why)}")
            time.sleep(1.0 / max(0.1, a.hz))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
