# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXRUN S2b: the PLE stage of a DFlash round INSIDE the RUN (cxx-dauerschleife-1105 §11). Boot 230cx (05.11.): the NF model keeps
its PLE table on the host, the profile runs the AUTONOMOUS stage (fnFL2 H73, ``FLLIPER_PDFLIP_PLE_STAGE_AUTONOMOUS=1``) in EVERY round,
and the RUN refused it (``by=ple_stage``) -- a refusal of the normal case is a defect (design rules §3d).

What the autonomous stage does per round (models/qwen4_exp_ple_decode_pread.py ``begin_ple_verify_stage`` -> ``_post_verify_round``
-> ``PleDecodeStager.post`` / ``arm_gate``; ``disarm_ple_verify_gate`` after the forward):
  * DEVICE: ctx = [n-gram history of every request (``pool.get_ngram_context(pool.get_mamba_indices(rows))``) | the verify row];
    the round number into the stager's ``seq_t``, the windows into the part's mailbox (D2H into the memfd), THEN the round number into
    the mailbox ``flag`` (a second copy on the same stream); ``expect <- seq`` for the verify graph's gate; after the verify
    ``expect <- -1``;
  * HOST: the round number (a process counter ``_GATE_SEQ``, +1 per round) and one ROUND message per pread worker (``ping_on_stream``:
    a host function behind the mailbox copies writes it into the workers' pipes; the workers sleep on the pipe, read the flag, hash,
    pread into the stage, publish their done words).
So it is device work plus ONE stream-ordered announcement whose only per-round host value is the round number = affine in the engine
round. In the RUN (variant a of the order: device work belongs in the program):
  * ``ple.seq``      ONE stream write (cuStreamWriteValue64, the engine's WRITE64 with the round value): the round number = engine round
                     + seq_base straight into a fixed DEVICE word -- affine on the device, no host staging slot, no H2D copy (5090
                     single test ad878309c: STAGE64 + H2D + note cost 0.55 ms per round over the card time; the write is a stream
                     memory op of a few bytes); seq_base = ``_GATE_SEQ`` + 1 - first round, set per RUN start;
  * ``ple.post``     ONE captured segment: history gather + ctx + seq_t / windows / flag / expect copies (reads the fixed word, the
                     static request rows, the worker's fixed block buffer);
  * ``ple.note``     the built-in NATIVE op ``formhp_rl_native_note`` (formhp_round_loop.cpp): the ROUND message with the same affine round
                     number, written by a host function on a side stream behind an event of the round stream (PLE-CPU pattern) --
                     never before the mailbox copies, never stale, no Python, no GIL, no sync;
  * after the verify: ``ple.disarm`` MEMSET32 ``expect <- -1`` (int64 -1 = two all-ones words).
Per consumed round (lagged): ``_GATE_SEQ`` follows (round + seq_base), so today's next round numbers on.

Correctness never rests on the stage (the module's own rule): a stage row is taken only under its own id, a gate that times out reads
through HMM. A wrong or missing post costs time, never bytes -- so the part needs no byte self-test; its effect shows in the RUN period
(FE cxxloop-run) and in the stager's kernel counters.

Not here (named): the BONUS-early post of the tail (``post_ple_bonus_stage``, a read-ahead of the next row's first 16 rows) -- the
recorded tail skips it already today (capture guard); its rows come with the verify post (bytes unchanged, a little later).
Refused: a host-staged PLE round (H40/H69) -> ``ple_host``; a shape the mailbox does not hold -> ``ple_shape``; no native note
library / driver -> ``ple_note``.

Fremdprojekte: Basalt (MIT) off-card embedding reads ride its window's host thread (serve/), not portable to the pread workers; the
in-house PLE-WAKE host function (qwen4_exp_ple_direct_reader.cpp ``ple_dr_post_note``) is the pattern of the note op.
"""

from __future__ import annotations

import ctypes
import logging
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from flliper.srt.speculative import formhp_round_loop as rl

logger = logging.getLogger(__name__)

MARK = "FORMHP-CXXRUN"
#: the pread workers' request struct (qwen4_exp_ple_prefetch._REQ "<IQIIQ": kind, seq, slot, n, arg) and its ROUND kind
REQ = struct.Struct("<IQIIQ")
KIND_ROUND = 5
SEQ_OFF = 4
PART_VERIFY = 0


def _pread_mod():
    from flliper.srt.models import qwen4_exp_ple_decode_pread as m

    return m


def round_message(bs: int, cols: int, part: int = PART_VERIFY, width: int = 0, slot: int = 0) -> bytes:
    """The ROUND message of ``PlePreadProcs.ping`` / ``ping_on_stream`` with seq 0 (the note op writes the round number at SEQ_OFF)."""
    arg = ((int(part) & 0xFF) << 32) | ((int(width) & 0xFFFF) << 16) | (int(cols) & 0xFFFF)
    return REQ.pack(KIND_ROUND, 0, int(slot), int(bs), arg)


GATE_MARK = "PLE-GATE-RUN"
#: formhp-plegate-1110: the proof reads the PINNED counter copies every Nth consumed round (host memory, no sync); a gather round that is
#: neither a pass nor a timeout is "unarmed" -- tolerated up to this many rounds (the copies lag the device by a few rounds)
GATE_PROOF_EVERY = 4
GATE_UNARMED_SLACK = 8
#: a proof line at most this often; what happened in between rolls into the next line (flushed at the first read after the gap)
GATE_LINE_GAP_S = 5.0
#: totals of this process for whoever wants them (FE / tests)
GATE_RUN_STATS = {"rounds": 0, "pass": 0, "timeout": 0, "unarmed_est": 0, "missed": 0, "lines": 0}


class GateProof:
    """formhp-plegate-1110: the RUN's proof line for the PLE gate (Xid 13, xid13-swaplink-1110). Since the RUN printed no
    ``PLE-DECODE-PREAD`` line, so a gate that ran out (workers later than its bound: every row of the round read through HMM from the
    cold table) and a round that was never armed were invisible. Per consumed round (lagged, on the consumer's thread, nothing on the
    round path) it reads the stagers' pinned counter copies (refreshed by the ``ple.post`` segment, :meth:`PleRun.plan`) and counts:

      * path A, ``gate_timeout``: the gate WAS armed and gave up (``done < expect`` after its bound);
      * path B, ``unarmed_est``: rounds the RUN replayed minus gates that passed or timed out -- the gather ran without an armed gate;
      * ``worker_missed``: rounds a pread worker gave up (it never sets its done word, so its gate always waits out the bound).

    One named line per event class, throttled to one per ``GATE_LINE_GAP_S`` (what falls in between is carried to the next line), no
    timer: a line can only come from a read that saw an event."""

    def __init__(self, stagers, clock=time.monotonic, every: int = GATE_PROOF_EVERY, slack: int = GATE_UNARMED_SLACK,
                 gap_s: float = GATE_LINE_GAP_S):
        self.stagers = tuple(st for st in stagers if callable(getattr(st, "run_gate_delta", None)))
        self.clock, self.every, self.slack, self.gap_s = clock, max(1, int(every)), int(slack), float(gap_s)
        self.rounds = self.passed = self.timeouts = self.k_rows = self.k_hit = 0
        self.pending_timeouts = 0
        self.unarmed_logged = 0
        self.missed_base = 0
        self.last_line: Optional[float] = None
        self.lines = 0
        for st in self.stagers:
            st.run_gate_baseline()
            self.missed_base += int(st.worker_missed_total()) if callable(getattr(st, "worker_missed_total", None)) else 0

    @property
    def gates(self) -> int:
        """Armed or not, every gated stager's gather runs once per round."""
        return sum(1 for st in self.stagers if getattr(st, "gated", True))

    def unarmed_est(self) -> int:
        return max(0, self.rounds * self.gates - self.passed - self.timeouts)

    def missed(self) -> int:
        total = sum(int(st.worker_missed_total()) for st in self.stagers if callable(getattr(st, "worker_missed_total", None)))
        return max(0, total - self.missed_base)

    def on_round(self, round_no: int) -> Optional[str]:
        """The line printed by this call, or None (tests read it)."""
        self.rounds += 1
        if self.rounds % self.every:
            return None
        for st in self.stagers:
            d = st.run_gate_delta()
            if d is None:
                continue
            self.passed += d[0]
            self.timeouts += d[1]
            self.pending_timeouts += d[1]
            self.k_rows += d[2]
            self.k_hit += d[3]
        est = self.unarmed_est()
        GATE_RUN_STATS.update(rounds=GATE_RUN_STATS["rounds"] + self.every, **{"pass": self.passed, "timeout": self.timeouts,
                                                                              "unarmed_est": est, "missed": self.missed()})
        timeout_event = self.pending_timeouts > 0
        unarmed_event = est - self.unarmed_logged >= self.slack
        if not (timeout_event or unarmed_event):
            return None
        now = self.clock()
        if self.last_line is not None and now - self.last_line < self.gap_s:
            return None
        self.last_line = now
        self.lines += 1
        GATE_RUN_STATS["lines"] += 1
        if timeout_event:
            path = "A(armed, the gate ran out: the pread workers were later than %d polls, every row of those rounds went through HMM)" % max(
                (int(getattr(st, "_gate_spins", 0)) for st in self.stagers), default=0)
        else:
            path = "B(the gather ran without an armed gate: the post was declined, the stage is off, or the round was not armed at the RUN seam)"
        line = ("%s gate_timeout=+%d total_timeout=%d total_pass=%d run_rounds=%d unarmed_est=%d worker_missed=%d kernel_rows=%d "
                "kernel_hit=%d round=%d path=%s" % (GATE_MARK, self.pending_timeouts, self.timeouts, self.passed, self.rounds, est,
                                                    self.missed(), self.k_rows, self.k_hit, int(round_no), path))
        self.pending_timeouts = 0
        self.unarmed_logged = est
        logger.warning(line)
        return line


@dataclass
class PlePlan:
    pre: List[Any]
    post: List[Any]
    keep: List[Any]
    seq_base: int
    stagers: tuple = ()
    notes: List[Any] = field(default_factory=list)
    proof: Optional[GateProof] = None

    def on_round(self, round_no: int) -> None:
        """Lagged, per consumed RUN round: the process round counter follows the RUN's round numbers; the gate proof counts the round."""
        m = _pread_mod()
        m._GATE_SEQ = max(int(m._GATE_SEQ), int(round_no) + int(self.seq_base))
        if self.proof is not None:
            try:
                self.proof.on_round(int(round_no))
            except Exception as exc:  # noqa: BLE001 -- the proof never costs a round; named once
                logger.warning("%s proof failed (%s: %s): switched off for this run", GATE_MARK, type(exc).__name__, exc)
                self.proof = None

    def on_end(self, last_round: int) -> None:
        """formhp-plegate-weg-c-1110 (Weg D): the RUN ended after round ``last_round`` was ISSUED. ``on_round`` follows only the rounds the
        scheduler CONSUMED, and a round it dropped (``round_batch_mismatch`` / ``_void``, an error in ``result`` before ``cxxrun_result`` reached
        ``on_round``) never moves the counter although its pread workers already took that round number (``seq <= worker.seq`` -> they skip a repeat,
        their done word is already >= expect): the next Python round / RUN would reuse the number, its gate would pass at once on the STALE stage and
        every row of the round would read through HMM. The counter goes to the last ISSUED round, monotone (a larger number is harmless)."""
        m = _pread_mod()
        m._GATE_SEQ = max(int(m._GATE_SEQ), int(last_round) + int(self.seq_base))


def _cuda_driver() -> Tuple[int, int, int]:
    """(cuLaunchHostFunc, cuEventRecord, cuStreamWaitEvent) from libcuda, 0s when absent."""
    try:
        h = ctypes.CDLL("libcuda.so.1")
        return tuple(int(ctypes.cast(getattr(h, n), ctypes.c_void_p).value or 0)
                     for n in ("cuLaunchHostFunc", "cuEventRecord", "cuStreamWaitEvent"))  # type: ignore[return-value]
    except (OSError, AttributeError):
        return 0, 0, 0


def _record_with_recorder(stretch: Callable[[], None], ring: int) -> Tuple[List[Any], List[Any]]:
    """The stretch captured once into engine ops (formhp_round_record.Recorder: private capture stream, the capture gate)."""
    from flliper.srt.speculative import formhp_round_record as rrec

    rec = rrec.Recorder("df-ple", round_no=0, ring=ring)
    with rec:
        stretch()
    prog = rec.program()
    if rec.words:
        raise rrec.RecordUnsupported("the PLE post baked a per-round word")
    return list(prog.ops), [prog.keep, rec]


def seq_op(seq_dev: torch.Tensor, seq_base: int) -> Any:
    """The round number as ONE stream write into the device word: value = engine round + ``seq_base`` (no host slot, no H2D)."""
    return rl.Op(rl.OP_WRITE64, a=int(seq_dev.data_ptr()), b=int(seq_base) & 0xFFFFFFFFFFFFFFFF, flags=rl.F_ROUND_VALUE, name="ple.seq")


class PleRun:
    """One worker's PLE part of the RUN. ``record(stretch) -> (ops, keep)``, ``driver() -> (launch, record, wait)`` and ``side() ->
    (stream handle, event handle)`` are injectable (the CPU tests run the stretch on host tensors and the note without a driver)."""

    def __init__(self, record: Optional[Callable] = None, driver: Optional[Callable] = None, side: Optional[Callable] = None,
                 ring: int = 8, L: Optional[ctypes.CDLL] = None):
        self.record = record or (lambda fn: _record_with_recorder(fn, ring))
        self.driver = driver or _cuda_driver
        self.side = side
        self.ring = int(ring)
        self.L = L
        self._cache: Dict[tuple, Tuple[tuple, List[Any], List[Any], Any]] = {}
        self._side_cache: Optional[Tuple[int, int, Any]] = None
        self.posts = 0

    def _side(self, device: Any) -> Tuple[int, int]:
        if self.side is not None:
            return self.side()
        if self._side_cache is None:
            s = torch.cuda.Stream(device=device)
            ev = torch.cuda.Event()
            ev.record(s)  # the handle exists from its first record on
            self._side_cache = (int(s.cuda_stream), int(ev.cuda_event), (s, ev))
        return self._side_cache[0], self._side_cache[1]

    def plan(self, stage: Any, pool: Any, rows_static: torch.Tensor, tokens: torch.Tensor, width: int, first_round: int, seq_base: Optional[int] = None,
             record: bool = True):
        """The PLE ops of every round of a RUN starting at ``first_round`` (None: no PLE stage in this round shape) or a refusal name.
        S-E1 step 2 (the successor composition inside a RUN): ``seq_base`` = the RUN's own sequence offset (the process round counter lags the consumer, so a
        mid-RUN plan must CONTINUE the numbering, not read it), ``record=False`` = never capture mid-RUN (a capture inside a RUN would invalidate on the engine
        thread's launches): a shape not recorded yet is the refusal ``ple_record_cold``."""
        if stage is None:
            return None
        if not getattr(stage, "autonomous", False):
            return "ple_host"
        stagers = tuple(st for st in getattr(stage, "stagers", ()) if getattr(st, "autonomous", False) and getattr(st, "active", False))
        if not stagers:
            return None
        bs = int(rows_static.shape[0])
        m = _pread_mod()
        try:
            hist_cols = int(pool.get_ngram_context(pool.get_mamba_indices(rows_static[:1]).long()).shape[1]) if bs else 0
        except Exception as exc:  # noqa: BLE001
            return f"ple_shape: history {exc!r}"[:60]
        cols = hist_cols + int(width)
        for st in stagers:
            p = st.params()
            n = bs * max(0, cols - p.ngram_size + 1) * (p.ngram_size - 1) * p.heads_per_ngram
            if bs * cols > int(st._ctx_cap) or cols > 0xFFFF or not 0 < n <= int(st.capacity):
                return "ple_shape"
            if not st._ensure_auto():
                return "ple_shape"
        dev = tokens.device
        key = (bs, cols, int(rows_static.data_ptr()), int(tokens.data_ptr()),
               tuple((id(st), int(st._mbox[PART_VERIFY][0].data_ptr()), int(st._mbox[PART_VERIFY][1].data_ptr())) for st in stagers))
        ent = self._cache.get(key)
        if ent is None and not record:
            return "ple_record_cold"
        if ent is None:
            seq_dev = torch.zeros(1, dtype=torch.int64, device=dev)  # written per round by the engine's WRITE64 (round + seq_base)
            ctx = torch.zeros(bs, cols, dtype=torch.int64, device=dev)
            seq_ts = [st._seq_on(dev, PART_VERIFY) for st in stagers]
            expects = [e[0] for st in stagers for e in st._gate_dev.values()]

            def stretch() -> None:
                hist = pool.get_ngram_context(pool.get_mamba_indices(rows_static).long())
                ctx[:, :hist_cols].copy_(hist.to(torch.int64))
                ctx[:, hist_cols:].copy_(tokens.reshape(bs, int(width)).to(torch.int64))
                for st, seq_t in zip(stagers, seq_ts):
                    flag, windows = st._mbox[PART_VERIFY]
                    seq_t.copy_(seq_dev)
                    windows[: bs * cols].copy_(ctx.reshape(-1), non_blocking=ctx.is_cuda)
                    flag.copy_(seq_t, non_blocking=ctx.is_cuda)
                for e in expects:
                    e.copy_(seq_dev)
                for st in stagers:
                    # formhp-plegate-1110: the gate/kernel counters of the rounds so far into their PINNED host copies -- device work of the
                    # recorded segment (stream-ordered D2H, nothing waits), so the RUN proof (GateProof) reads host memory only
                    snap = getattr(st, "snapshot_counters", None)
                    if callable(snap):
                        snap()

            try:
                ops, keep = self.record(stretch)
            except Exception as exc:  # noqa: BLE001 -- a recording failure costs the PLE part of this shape (named)
                return f"ple_record: {type(exc).__name__}"[:60]
            ent = self._cache[key] = ((seq_dev, ctx, seq_ts, expects), ops, keep, stagers)
        (seq_dev, ctx, seq_ts, expects), ops, keep, stagers = ent
        seq_base = int(m._GATE_SEQ) + 1 - int(first_round) if seq_base is None else int(seq_base)
        pre = [seq_op(seq_dev, seq_base), *ops]
        launch, record, wait = self.driver()
        side_stream, side_event = self._side(tokens.device) if launch and record and wait else (0, 0)
        notes = []
        for st in stagers:
            w = st._workers
            procs = list(getattr(w, "_procs", ()) or ())
            fds = [int(p.stdin.fileno()) for p in procs]
            if not fds or len(fds) > rl.NOTE_FDS:
                return "ple_note"
            note = rl.NoteC()
            for i, fd in enumerate(fds):
                note.fds[i] = fd
            note.nfds = len(fds)
            msg = round_message(bs, cols)
            note.len = len(msg)
            for i, b in enumerate(msg):
                note.msg[i] = b
            note.seq_off, note.seq_add = SEQ_OFF, seq_base & 0xFFFFFFFFFFFFFFFF
            note.launch_host, note.event_record, note.stream_wait = int(launch), int(record), int(wait)
            note.side_stream, note.event = int(side_stream), int(side_event)
            notes.append(note)
            pre.append(rl.note_op(note, "ple.note", self.L))
        post = [rl.Op(rl.OP_MEMSET32, a=int(e.data_ptr()), b=0xFFFFFFFF, n=2 * int(e.numel()), name="ple.disarm") for e in expects]
        self.posts += 1
        return PlePlan(pre=pre, post=post, keep=[keep, ent[0], notes], seq_base=seq_base, stagers=stagers, notes=notes,
                       proof=GateProof(stagers))
