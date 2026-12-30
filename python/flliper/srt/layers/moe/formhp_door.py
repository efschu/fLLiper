# SPDX-License-Identifier: Apache-2.0
"""Form B spin-door protocol: spec, mailbox layout, wait/abort primitives (WP6).

Design: (s3'/s6/s7),
section 4.4 (door flags), risk R6. This module is the SINGLE SOURCE of the protocol
constants; ``formhp_door_protocol.h`` next to it is generated from ``DOOR_CONSTANTS``
below (``python -m flliper.srt.layers.moe.formhp_door --emit-header``) and is what the
later CUDA kernels (WP15: store kernel, spin kernel, abort) and the C++ CPU poller
include. A test regenerates the header and compares it byte for byte, and compiles it
with gcc to compare the inline functions against the Python ones, so the two sides cannot
drift. Nothing here touches CUDA; it is stdlib only.

WHAT A DOOR IS
--------------
One *door* connects the producer (the host card's captured decode graph, "P") with one
*consumer* (the CPU tier poller, or a peer card's replay loop; one door per consumer).
Per MoE layer P runs: store payload, release fence, store ``REQ = seq``; then spins on
``DONE >= seq``, acquire fence, reads the response payload. The consumer spins on
``REQ >= next``, acquire fence, reads the payload, computes, stores the response payload,
release fence, stores ``DONE = seq``. ``seq = round * layers_per_round + layer + 1``: ONE
absolute, strictly monotone counter per door, never reset per round (a per-round reset has a
gap at the round boundary; this is the NCCL sliding-window argument already adopted in
``barlink_bar1_pipe_ext.py``). All waits are ``>=`` on a u64, so a skipped value cannot
lose a wakeup; 0 means "never".

TEMPLATES (adopted, not copied)
-------------------------------
* Basalt (jesdga95/basalt @ 8d73a39, MIT) ``src/kernels/cuda/elementwise.cu``
  ``doorbell_publish_*`` / ``doorbell_wait_kernel`` and ``dec_moe.cuh`` ``dm_abort`` /
  ``dm_mix_wait_kernel``: payload stores, ``__threadfence_system()``, then ONE store of the
  sequence word; the waiter loops on ``*flag >= ring`` and fences after the pass; an abort
  raises an abort word, writes a diagnostic record and RELEASES the other side's wait word
  by storing UINT32_MAX (every ``>=`` wait then passes); the first aborter wins (atomicCAS);
  the record's reason word is published LAST, after a fence.
* ``barlink_bar1_pipe_ext.py`` wait macros (``PIPE_WAIT_DATA``): u64 absolute step counters,
  a deadline (``capCycles``) checked on every failed read, and the host abort word probed
  only once per ``BARLINK_BAR1_HOST_MASK + 1`` = 1024 failed reads (``PROBE_MASK`` here).
  NCCL ``prims_simple.h`` supplies the counter discipline.

WDSPIN-1023 / cross-card wait cycles (why deadlines and one-block spin kernels)
-------------------------------------------------------------------------------
Two histories of this tree decide the shape of the protocol:

1. ``barlink_bar1.py`` ``grid_threshold_default`` (MPS note): a cooperative grid cannot start
   while another client's spin block is resident; two groups' spins then form a WAIT CYCLE
   across the cards that only the cycle deadline breaks (repro scjhru S1: rounds of 20.6 /
   61.7 / 62.0 s = multiples of the 60e9-cycle cap; metal ndktv4: both groups froze in the same
   second). Consequence for the door: spin kernels are ONE block each (no co-residency
   demand), every wait has a deadline, and the deadline turns into an ABORT, never into a
   silent continue. A Form B window has a second cycle candidate the model covers: the host
   graph waits for the CPU poller while the poller waits for the host's ``REQ`` (any
   descheduling of one party stalls the other).
2. ``barlink_abort_gate.make_poll_wait_event`` (WDSPIN-1023, NF rc36p D, 23.10.): a watchdog
   thread that spun in ``stream.synchronize()`` burned 1037 s CPU in 37 min on CCD0 and
   starved the D schedulers. Consequence for the CPU poller: it must NOT spin without end on
   a core it shares with the scheduler. The poller spins ``POLLER_SPIN_NS`` after a
   request, then backs off with ``POLLER_SLEEP_NS`` sleeps while idle (between rounds the
   wait has no deadline, inside a round it has ``DEADLINE_REQ_NS``); it must be pinned and
   ``nice``d so the in-round wait is never descheduled (design 4.4).

THE CPU-DESCHEDULED CASE
------------------------
If the poller is descheduled longer than ``DEADLINE_DONE_NS``, P's wait expires: P
re-reads ``DONE`` once (the verdict is made on a FRESH load, never on a stale cache), then
raises abort ``DEADLINE_DONE`` and releases the consumer's wait words. The late poller then
finds its abort mirror set (or ``REQ == RELEASE_WORD``) and exits without publishing a stale
``DONE`` that anybody consumes. The poller's heartbeat word (``OFF_BEAT``) is copied into
the diagnostic record at abort time so the post-mortem can tell "descheduled/dead" (beat
unchanged) from "slow compute" (beat advancing).

ABORT PROPAGATION
-----------------
Every participant has its OWN abort mirror (the host card's is in host-mapped memory, a peer's
lives in its own VRAM and is written by put): a wait must poll a LOCAL word. The aborter
claims the diag record, writes every OTHER mirror, then its own (the order the explorer verified),
then releases the word it normally writes, then fences; mirrors are STICKY (set-if-zero, never cleared inside an epoch: a clear at round start
-- as ``barlink_bar1_pipe_ext.py`` does for its per-launch device word -- would lose an abort
raised before it). ``formhp_door_model.py`` is the executable model of all this, with an
exhaustive interleaving explorer and mutants that must be caught.

NOT MODELLED (stated, so nobody assumes it): reader-side load reordering (the acquire fence
after the spin stands for it), PCIe completion timing, the real size of the payload (one
tagged word stands for it), more than one outstanding ``seq`` per door (lockstep: P publishes
``seq + 1`` only after reading the response to ``seq``; ``NSLOT = 1`` is therefore enough and
the payload slot index is ``seq % NSLOT``).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

U64_MASK = (1 << 64) - 1

# ---------------------------------------------------------------------------------------
# The constants. ONE list; the C header is generated from it. (name, value, comment).
# ---------------------------------------------------------------------------------------
DOOR_CONSTANTS: List[Tuple[str, int, str]] = [
    ("FORMHP_DOOR_PROTOCOL_VERSION", 1, "bump on ANY layout or word-encoding change"),
    ("FORMHP_DOOR_WORD_BYTES", 8, "every protocol word is one aligned u64 (single posted PCIe store)"),
    ("FORMHP_DOOR_LINE_BYTES", 128, "each cross-writer word sits on its own line (no false sharing, one WC unit)"),
    # control block of one door (offsets from the door base)
    ("FORMHP_DOOR_OFF_REQ", 0, "written by P, spun on by the consumer"),
    ("FORMHP_DOOR_OFF_DONE", 128, "written by the consumer, spun on by P"),
    ("FORMHP_DOOR_OFF_BEAT", 256, "consumer heartbeat (poll-loop counter), diagnostic only"),
    ("FORMHP_DOOR_OFF_DIAG", 384, "abort record, 16 u64 words, published BEFORE the abort word"),
    ("FORMHP_DOOR_DIAG_WORDS", 16, "size of the abort record"),
    ("FORMHP_DOOR_CTRL_BYTES", 1024, "control block size; payload slots start here"),
    # group abort block (one abort mirror per participant)
    ("FORMHP_ABORT_MIRROR_BYTES", 128, "one mirror per participant, one line each"),
    ("FORMHP_ABORT_MAX_PARTICIPANTS", 8, "host card + peers + CPU poller + spare"),
    # participant index = abort-mirror index = the `who` byte of an abort word it raises (WP15)
    ("FORMHP_PARTICIPANT_HOST", 0, "the host card (producer P)"),
    ("FORMHP_PARTICIPANT_CPU", 1, "the CPU poller (consumer C)"),
    ("FORMHP_PARTICIPANT_PEER0", 2, "first peer card replay loop"),
    ("FORMHP_PARTICIPANT_PEER1", 3, "second peer card replay loop"),
    ("FORMHP_WHO_WATCHDOG", 9, "`who` of an abort raised by the external watchdog (not a participant: >= MAX_PARTICIPANTS)"),
    # abort record (DIAG_WORDS u64 words at OFF_DIAG); word 1 is stored LAST (the record is complete once it is nonzero)
    ("FORMHP_DIAG_CLAIM", 0, "claim word: first aborter CAS 0 -> its abort word; only the claim winner writes the record"),
    ("FORMHP_DIAG_PUBLISHED", 1, "the winner's abort word, stored after every other diag field (+ fence)"),
    ("FORMHP_DIAG_BEAT", 2, "copy of the consumer heartbeat at abort time (unchanged = descheduled/dead, advancing = slow)"),
    ("FORMHP_DIAG_REQ_SEEN", 3, "REQ word as the aborter last read it"),
    ("FORMHP_DIAG_DONE_SEEN", 4, "DONE word as the aborter last read it"),
    ("FORMHP_DIAG_WANT", 5, "the seq the aborter was waiting for / processing"),
    ("FORMHP_DIAG_ELAPSED_NS", 6, "how long the aborter had waited"),
    ("FORMHP_DIAG_LAST_VALUE", 7, "last value read from the awaited word"),
    # device-resident state words of the producer's graph (u64, VRAM, never PCIe) (WP15)
    ("FORMHP_DSTATE_ROUND", 0, "absolute round counter; advanced by the round-advance kernel at the end of the round"),
    ("FORMHP_DSTATE_ABORT", 1, "sticky local abort word (0 = running): later kernels of the graph drain without touching the door"),
    ("FORMHP_DSTATE_LAST_CODE", 2, "WAIT_* result of the last wait"),
    ("FORMHP_DSTATE_LAST_VALUE", 3, "value the last wait read"),
    ("FORMHP_DSTATE_WAIT_NS", 4, "duration of the last wait"),
    ("FORMHP_DSTATE_SEQ", 5, "seq of the last wait"),
    ("FORMHP_DSTATE_LATE", 6, "DONE waits that outlived the deadline while the poller heartbeat advanced (waited on, not aborted)"),
    ("FORMHP_DSTATE_DEADLINE_NS", 7, "boot window: floor of the host's DONE / partial-arrival deadlines in ns, 0 = none (formhp-bootwindow-1220)"),
    ("FORMHP_DSTATE_WORDS", 8, "size of the state array in u64 words"),
    # load / claim policies of the GPU kernels (WP15)
    ("FORMHP_LD_ACQUIRE", 0, "spin loads are ld.acquire.sys (default)"),
    ("FORMHP_LD_RELAXED_FENCE", 1, "spin loads are ld.relaxed.sys, one fence.acq_rel.sys after the pass"),
    ("FORMHP_LD_MMIO", 2, "ld.mmio.relaxed.sys (barlink LA_MMIO) for a peer BAR, fence after the pass"),
    ("FORMHP_CLAIM_ATOMIC", 0, "claim by atom.cas.sys (needs PCIe atomics towards host memory)"),
    ("FORMHP_CLAIM_LOADSTORE", 1, "claim by load+store (no atomics; two simultaneous aborters may tear the diag record, never liveness)"),
    # sentinels / encodings
    ("FORMHP_DOOR_RELEASE_WORD", U64_MASK, "stored into a wait word by an aborter: every >= wait passes"),
    ("FORMHP_DOOR_SEQ_BITS", 48, "abort word packs the seq into its low 48 bits"),
    # abort reasons (high byte of the abort word; 0 = not aborted)
    ("FORMHP_ABORT_NONE", 0, ""),
    ("FORMHP_ABORT_DEADLINE_DONE", 1, "P waited past DEADLINE_DONE_NS for the consumer's DONE"),
    ("FORMHP_ABORT_DEADLINE_REQ", 2, "consumer waited past DEADLINE_REQ_NS inside a round for P's REQ"),
    ("FORMHP_ABORT_PEER_GONE", 3, "out-of-band watchdog: a participant process is provably gone"),
    ("FORMHP_ABORT_PROTOCOL", 4, "stamp / seq / row-count check failed (stale or skipped request)"),
    ("FORMHP_ABORT_OVERFLOW", 5, "more rows or ids than the mailbox slot holds"),
    ("FORMHP_ABORT_HOST_RELEASE", 6, "released by the host (orderly stop)"),
    ("FORMHP_ABORT_CPU_TIER", 7, "the CPU-tier batch entry point returned an error (WP15)"),
    # wait results
    ("FORMHP_WAIT_OK", 0, "condition met, payload valid"),
    ("FORMHP_WAIT_ABORTED", 1, "abort mirror set or RELEASE_WORD seen: leave, publish nothing"),
    ("FORMHP_WAIT_TIMEOUT", 2, "deadline passed after one fresh re-read: caller raises abort"),
    # spin policy
    ("FORMHP_DOOR_PROBE_MASK", 1023, "abort mirror probed once per 1024 failed reads (barlink HOST_MASK)"),
    ("FORMHP_DOOR_DEADLINE_DONE_NS", 1_000_000_000, "P's wait on DONE; 1 s: the 50 ms [guess] aborted 7 of 10 soaks (gaps of 50 ms - 2 s of the poller under host load, formb gpu window 25.10.)"),
    ("FORMHP_DOOR_DEADLINE_REQ_NS", 1_000_000_000, "consumer's in-round wait on REQ; same gap evidence as DEADLINE_DONE_NS"),
    ("FORMHP_DOOR_DEADLINE_PREFILL_NS", 2_000_000_000, "prefill sub-chunk waits (a chunk is ~0.7-1.8 s) [guess]"),
    ("FORMHP_DOOR_POLLER_SPIN_NS", 200_000, "CPU poller spins this long after a request, then sleeps"),
    ("FORMHP_DOOR_POLLER_SLEEP_NS", 50_000, "idle back-off sleep (WDSPIN-1023: never an unbounded spin)"),
    ("FORMHP_DOOR_POLLER_PROBE_MASK", 15, "the CPU poller's own mirror is a local cache line, not a PCIe read: probe every 16th failed read"),
    ("FORMHP_DOOR_STORE_THREADS", 256, "threads of the one-block store kernel"),
    # response copy (formhp-o-1025): the GPU pulls the f32 response over PCIe; one read at a time costs one PCIe round trip each
    ("FORMHP_DOOR_COPY_THREADS", 512, "threads of the one-block response-copy / wait+copy kernels (<= FORMHP_DOOR_COPY_THREADS_MAX)"),
    ("FORMHP_DOOR_COPY_THREADS_MAX", 512, "launch bound of the copy kernels"),
    ("FORMHP_DOOR_COPY_UNROLL", 10, "independent 16 B PCIe reads in flight per copy thread (10 x 512 x 16 B = one full 8-row response)"),
    ("FORMHP_DOOR_COPY_UNROLL_MAX", 10, "register array bound of the copy kernels"),
    ("FORMHP_COPY_SERIAL", 0, "legacy copy: one 16 B read per thread per loop trip (A/B baseline)"),
    ("FORMHP_COPY_MLP", 1, "separate copy kernel, FORMHP_DOOR_COPY_UNROLL reads in flight per thread"),
    ("FORMHP_COPY_FUSED", 2, "wait and copy in ONE one-block kernel (thread 0 spins, the block then pulls the response): default"),
    ("FORMHP_TRACE_STRIDE", 8, "u64 words per layer in the optional GPU timestamp trace (endpoint.trace)"),
    ("FORMHP_TRACE_STORE_ENTER", 0, "%globaltimer when the store kernel starts"),
    ("FORMHP_TRACE_REQ_STORED", 1, "%globaltimer after REQ = seq was stored"),
    ("FORMHP_TRACE_WAIT_ENTER", 2, "%globaltimer when the wait starts"),
    ("FORMHP_TRACE_WAIT_OK", 3, "%globaltimer when the wait returned"),
    ("FORMHP_TRACE_COPY_END", 4, "%globaltimer when the response copy finished"),
    ("FORMHP_TRACE_SEAT0_SEEN", 5, "exchange trace: %globaltimer when peer seat 0's partial was seen (0 = seat had no entries, not waited on)"),
    ("FORMHP_TRACE_SEAT1_SEEN", 6, "exchange trace: same for peer seat 1"),
    ("FORMHP_TRACE_SEATS_STAMPED", 7, "exchange trace: 1 = the tier-skip wait kernel wrote SEAT0/1_SEEN this layer (0 there = skipped seat)"),
    ("FORMHP_TRACE_DOOR_SKIPPED", 5, "door trace: 1 = the layer had no CPU-tier entries, the DONE wait was deferred to the next store"),
    ("FORMHP_TRACE_FLAG_SEEN", 5, "PEER trace: %globaltimer when the request flag was seen (the host uses SEAT0/1_SEEN for its seats)"),
    ("FORMHP_TRACE_FENCED", 7, "PEER trace: %globaltimer after the peer put kernel's payload stores + system fence, before the read-back and the flag"),
    ("FORMHP_TRACE_PUT_GO", 6, "DOOR trace, grid put (FORMHP-PUTGRID): %globaltimer when the leader published GO (settles + seat counts done)"),
    ("FORMHP_TRACE_PUT_PAYLOAD", 7, "DOOR trace, grid put: %globaltimer when the last block entered the flag tail (every payload fenced)"),
    # default geometry of the mailbox payload (Qwen3.8-Flash-Next)
    ("FORMHP_DOOR_MAX_ROWS", 8, "T <= 8 rows per window (MTP depth 3 / DFlash2 block 4 = 4)"),
    ("FORMHP_DOOR_HIDDEN", 2560, ""),
    ("FORMHP_DOOR_TOPK", 10, ""),
    ("FORMHP_DOOR_LAYERS_PER_ROUND", 48, "dense seq stride; the consumer's skip/lost check relies on it"),
    ("FORMHP_DOOR_NSLOT", 1, "lockstep => one payload slot per direction"),
]

C = {name: value for name, value, _ in DOOR_CONSTANTS}

# 26.10.: a missed DONE/REQ deadline aborts the whole rank, and under host CPU load the poller misses 1 s while alive
# (formb19b: FormhpGraphWindowAborted deadline_done, door_wait median 209 ms). Until the wait
# follows the poller heartbeat instead of a fixed deadline, a boot can widen them: FLLIPER_<name>=<ns>; unset keeps
# the table value. The deadlines reach the kernels as launch arguments, so the override needs no rebuild.
for _name in ("FORMHP_DOOR_DEADLINE_DONE_NS", "FORMHP_DOOR_DEADLINE_REQ_NS", "FORMHP_DOOR_DEADLINE_PREFILL_NS"):
    _raw = __import__("os").environ.get("FLLIPER_" + _name, "").strip()
    if _raw:
        C[_name] = int(_raw)

PROTOCOL_VERSION = C["FORMHP_DOOR_PROTOCOL_VERSION"]
WORD_BYTES = C["FORMHP_DOOR_WORD_BYTES"]
LINE_BYTES = C["FORMHP_DOOR_LINE_BYTES"]
OFF_REQ = C["FORMHP_DOOR_OFF_REQ"]
OFF_DONE = C["FORMHP_DOOR_OFF_DONE"]
OFF_BEAT = C["FORMHP_DOOR_OFF_BEAT"]
OFF_DIAG = C["FORMHP_DOOR_OFF_DIAG"]
DIAG_WORDS = C["FORMHP_DOOR_DIAG_WORDS"]
CTRL_BYTES = C["FORMHP_DOOR_CTRL_BYTES"]
RELEASE_WORD = C["FORMHP_DOOR_RELEASE_WORD"]
SEQ_BITS = C["FORMHP_DOOR_SEQ_BITS"]
PROBE_MASK = C["FORMHP_DOOR_PROBE_MASK"]

ABORT_NONE = C["FORMHP_ABORT_NONE"]
ABORT_DEADLINE_DONE = C["FORMHP_ABORT_DEADLINE_DONE"]
ABORT_DEADLINE_REQ = C["FORMHP_ABORT_DEADLINE_REQ"]
ABORT_PEER_GONE = C["FORMHP_ABORT_PEER_GONE"]
ABORT_PROTOCOL = C["FORMHP_ABORT_PROTOCOL"]
ABORT_OVERFLOW = C["FORMHP_ABORT_OVERFLOW"]
ABORT_HOST_RELEASE = C["FORMHP_ABORT_HOST_RELEASE"]
ABORT_CPU_TIER = C["FORMHP_ABORT_CPU_TIER"]
PARTICIPANT_HOST = C["FORMHP_PARTICIPANT_HOST"]
PARTICIPANT_CPU = C["FORMHP_PARTICIPANT_CPU"]
WHO_WATCHDOG = C["FORMHP_WHO_WATCHDOG"]
MIRROR_BYTES = C["FORMHP_ABORT_MIRROR_BYTES"]
DIAG_CLAIM = C["FORMHP_DIAG_CLAIM"]
DIAG_PUBLISHED = C["FORMHP_DIAG_PUBLISHED"]
DIAG_BEAT = C["FORMHP_DIAG_BEAT"]
DIAG_REQ_SEEN = C["FORMHP_DIAG_REQ_SEEN"]
DIAG_DONE_SEEN = C["FORMHP_DIAG_DONE_SEEN"]
DIAG_WANT = C["FORMHP_DIAG_WANT"]
DIAG_ELAPSED_NS = C["FORMHP_DIAG_ELAPSED_NS"]
DIAG_LAST_VALUE = C["FORMHP_DIAG_LAST_VALUE"]
WAIT_OK = C["FORMHP_WAIT_OK"]
WAIT_ABORTED = C["FORMHP_WAIT_ABORTED"]
WAIT_TIMEOUT = C["FORMHP_WAIT_TIMEOUT"]

ABORT_REASON_NAMES = {
    ABORT_NONE: "none",
    ABORT_DEADLINE_DONE: "deadline_done",
    ABORT_DEADLINE_REQ: "deadline_req",
    ABORT_PEER_GONE: "peer_gone",
    ABORT_PROTOCOL: "protocol",
    ABORT_OVERFLOW: "overflow",
    ABORT_HOST_RELEASE: "host_release",
    ABORT_CPU_TIER: "cpu_tier",
}


def _align(n: int, a: int = LINE_BYTES) -> int:
    return (n + a - 1) // a * a


# ---------------------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------------------
def door_seq(round_idx: int, layer: int, layers_per_round: int = C["FORMHP_DOOR_LAYERS_PER_ROUND"]) -> int:
    """Absolute sequence number of (round, layer); first value is 1 (0 = never)."""
    if round_idx < 0 or not 0 <= layer < layers_per_round:
        raise ValueError(f"bad (round, layer) = ({round_idx}, {layer}) for {layers_per_round} layers")
    seq = round_idx * layers_per_round + layer + 1
    if seq >= (1 << SEQ_BITS):
        raise OverflowError("door seq exceeds 48 bits")
    return seq


def split_seq(seq: int, layers_per_round: int = C["FORMHP_DOOR_LAYERS_PER_ROUND"]) -> Tuple[int, int]:
    """Inverse of :func:`door_seq`."""
    if seq < 1:
        raise ValueError("seq 0 is 'never'")
    return divmod(seq - 1, layers_per_round)


def abort_word(reason: int, who: int, seq: int) -> int:
    """``reason(8) | who(8) | seq(48)``; always nonzero for ``reason >= 1``."""
    if not 1 <= reason <= 0xFF or not 0 <= who <= 0xFF:
        raise ValueError("abort reason must be 1..255 and who 0..255")
    return (reason << 56) | (who << 48) | (seq & ((1 << SEQ_BITS) - 1))


def decode_abort_word(word: int) -> Tuple[int, int, int]:
    """-> (reason, who, seq)."""
    return (word >> 56) & 0xFF, (word >> 48) & 0xFF, word & ((1 << SEQ_BITS) - 1)


def wait_satisfied(value: int, want: int) -> bool:
    """The ONE wait predicate: unsigned ``value >= want`` (RELEASE_WORD passes every wait)."""
    return value >= want


# ---------------------------------------------------------------------------------------
# Mailbox layout
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MailboxLayout:
    """Byte layout of one door (control block + request slots + response slots)."""

    max_rows: int = C["FORMHP_DOOR_MAX_ROWS"]
    hidden: int = C["FORMHP_DOOR_HIDDEN"]
    topk: int = C["FORMHP_DOOR_TOPK"]
    nslot: int = C["FORMHP_DOOR_NSLOT"]

    # request slot: x bf16[max_rows, hidden] | ids i32[max_rows, topk] | w f32[max_rows, topk] | trailer line
    @property
    def req_rows_bytes(self) -> int:
        return self.max_rows * self.hidden * 2

    @property
    def req_ids_off(self) -> int:
        return _align(self.req_rows_bytes, 16)

    @property
    def req_w_off(self) -> int:
        return self.req_ids_off + _align(self.max_rows * self.topk * 4, 16)

    @property
    def req_trailer_off(self) -> int:
        return _align(self.req_w_off + self.max_rows * self.topk * 4)

    @property
    def req_slot_bytes(self) -> int:
        return self.req_trailer_off + LINE_BYTES

    # response slot: partial f32[max_rows, hidden] | trailer line
    @property
    def resp_rows_bytes(self) -> int:
        return self.max_rows * self.hidden * 4

    @property
    def resp_trailer_off(self) -> int:
        return _align(self.resp_rows_bytes)

    @property
    def resp_slot_bytes(self) -> int:
        return self.resp_trailer_off + LINE_BYTES

    # door-level offsets
    @property
    def req_base(self) -> int:
        return CTRL_BYTES

    @property
    def resp_base(self) -> int:
        return self.req_base + self.nslot * self.req_slot_bytes

    @property
    def total_bytes(self) -> int:
        return self.resp_base + self.nslot * self.resp_slot_bytes

    def req_slot_off(self, seq: int) -> int:
        return self.req_base + (seq % self.nslot) * self.req_slot_bytes

    def resp_slot_off(self, seq: int) -> int:
        return self.resp_base + (seq % self.nslot) * self.resp_slot_bytes

    def regions(self) -> List[Tuple[str, int, int]]:
        """Every named byte range (name, offset, length); ranges must not overlap."""
        out = [
            ("req_word", OFF_REQ, WORD_BYTES),
            ("done_word", OFF_DONE, WORD_BYTES),
            ("beat_word", OFF_BEAT, WORD_BYTES),
            ("diag", OFF_DIAG, DIAG_WORDS * WORD_BYTES),
        ]
        for s in range(self.nslot):
            b = self.req_base + s * self.req_slot_bytes
            out += [
                (f"req{s}.rows", b, self.req_rows_bytes),
                (f"req{s}.ids", b + self.req_ids_off, self.max_rows * self.topk * 4),
                (f"req{s}.w", b + self.req_w_off, self.max_rows * self.topk * 4),
                (f"req{s}.trailer", b + self.req_trailer_off, 2 * WORD_BYTES),
            ]
            b = self.resp_base + s * self.resp_slot_bytes
            out += [
                (f"resp{s}.rows", b, self.resp_rows_bytes),
                (f"resp{s}.trailer", b + self.resp_trailer_off, 2 * WORD_BYTES),
            ]
        return out


def check_layout(layout: MailboxLayout) -> None:
    """Raise AssertionError if regions overlap, leave the control block, or misalign a word."""
    regs = sorted(layout.regions(), key=lambda r: r[1])
    for name, off, ln in regs:
        assert off % WORD_BYTES == 0, f"{name} @ {off} not word aligned"
        assert off + ln <= layout.total_bytes, f"{name} past the end"
    for (n1, o1, l1), (n2, o2, l2) in zip(regs, regs[1:]):
        assert o1 + l1 <= o2, f"{n1} [{o1},{o1 + l1}) overlaps {n2} [{o2},{o2 + l2})"
    # cross-writer control words each own a line
    for off in (OFF_REQ, OFF_DONE, OFF_BEAT, OFF_DIAG):
        assert off % LINE_BYTES == 0
    assert OFF_DIAG + DIAG_WORDS * WORD_BYTES <= CTRL_BYTES
    assert layout.req_base % LINE_BYTES == 0 and layout.resp_base % LINE_BYTES == 0


# ---------------------------------------------------------------------------------------
# Byte-level mailbox (reference for the C++ poller and for the tests)
# ---------------------------------------------------------------------------------------
class BytesMailbox:
    """A door over a bytearray: aligned u64 loads/stores plus slot trailers.

    Python stores are sequentially consistent, so this class checks LAYOUT and WORD ENCODING,
    not memory ordering (ordering is the model's job, ``formhp_door_model.py``)."""

    def __init__(self, layout: MailboxLayout = MailboxLayout()):
        check_layout(layout)
        self.layout = layout
        self.buf = bytearray(layout.total_bytes)

    def load_u64(self, off: int) -> int:
        if off % WORD_BYTES:
            raise ValueError("unaligned u64 load")
        return int.from_bytes(self.buf[off : off + 8], "little")

    def store_u64(self, off: int, value: int) -> None:
        if off % WORD_BYTES:
            raise ValueError("unaligned u64 store")
        self.buf[off : off + 8] = (value & U64_MASK).to_bytes(8, "little")

    # producer side
    def publish_request(self, seq: int, n_rows: int, payload: bytes = b"") -> None:
        lay = self.layout
        if n_rows > lay.max_rows:
            raise OverflowError("n_rows exceeds the mailbox slot")
        base = lay.req_slot_off(seq)
        if payload:
            if len(payload) > lay.req_trailer_off:
                raise OverflowError("payload exceeds the request slot")
            self.buf[base : base + len(payload)] = payload
        self.store_u64(base + lay.req_trailer_off, n_rows)
        self.store_u64(base + lay.req_trailer_off + WORD_BYTES, seq)  # stamp
        # <- release fence on hardware: payload and trailer before the flag
        self.store_u64(OFF_REQ, seq)

    def read_response(self, seq: int) -> Tuple[int, int]:
        """-> (n_rows, stamp). The caller checks ``stamp == seq`` (PROTOCOL abort otherwise)."""
        base = self.layout.resp_slot_off(seq) + self.layout.resp_trailer_off
        return self.load_u64(base), self.load_u64(base + WORD_BYTES)

    # consumer side
    def read_request(self, seq: int) -> Tuple[int, int]:
        base = self.layout.req_slot_off(seq) + self.layout.req_trailer_off
        return self.load_u64(base), self.load_u64(base + WORD_BYTES)

    def publish_response(self, seq: int, n_rows: int, payload: bytes = b"") -> None:
        lay = self.layout
        base = lay.resp_slot_off(seq)
        if payload:
            if len(payload) > lay.resp_trailer_off:
                raise OverflowError("payload exceeds the response slot")
            self.buf[base : base + len(payload)] = payload
        self.store_u64(base + lay.resp_trailer_off, n_rows)
        self.store_u64(base + lay.resp_trailer_off + WORD_BYTES, seq)
        self.store_u64(OFF_DONE, seq)

    def beat(self) -> None:
        self.store_u64(OFF_BEAT, (self.load_u64(OFF_BEAT) + 1) & U64_MASK)


# ---------------------------------------------------------------------------------------
# Wait primitive (reference implementation of the spin loop; the model mirrors its steps)
# ---------------------------------------------------------------------------------------
def spin_wait(
    load_word: Callable[[], int],
    want: int,
    load_abort: Callable[[], int],
    deadline_ns: Optional[int],
    clock_ns: Callable[[], int] = time.monotonic_ns,
    probe_mask: int = PROBE_MASK,
    relax: Callable[[], None] = lambda: None,
) -> Tuple[int, int]:
    """Spin until ``load_word() >= want``. -> (WAIT_* code, last value read).

    * ``RELEASE_WORD`` passes the compare and is reported as ABORTED.
    * The abort mirror is probed once per ``probe_mask + 1`` failed reads, after the flag read.
    * At the deadline ONE fresh read decides (OK if the word arrived meanwhile), so a verdict
      is never made on a stale value. ``deadline_ns=None`` = idle wait: no deadline, but the
      abort mirror is still probed.
    """
    t0 = clock_ns()
    fails = 0
    while True:
        v = load_word()
        if wait_satisfied(v, want):
            return (WAIT_ABORTED if v == RELEASE_WORD else WAIT_OK), v
        fails += 1
        if (fails & probe_mask) == 0 and load_abort() != 0:
            return WAIT_ABORTED, v
        if deadline_ns is not None and clock_ns() - t0 > deadline_ns:
            v = load_word()  # the fresh read
            if wait_satisfied(v, want):
                return (WAIT_ABORTED if v == RELEASE_WORD else WAIT_OK), v
            if load_abort() != 0:
                return WAIT_ABORTED, v
            return WAIT_TIMEOUT, v
        relax()


# ---------------------------------------------------------------------------------------
# C header generation
# ---------------------------------------------------------------------------------------
_HEADER_FUNCS = r"""
#ifdef __CUDACC__
#define FORMHP_HD __host__ __device__
#else
#define FORMHP_HD
#endif

FORMHP_HD static inline uint64_t formhp_door_seq(uint64_t round, uint64_t layer, uint64_t layers_per_round)
{
    return round * layers_per_round + layer + 1u;
}

FORMHP_HD static inline uint64_t formhp_abort_word(uint64_t reason, uint64_t who, uint64_t seq)
{
    return (reason << 56) | (who << 48) | (seq & ((1ull << FORMHP_DOOR_SEQ_BITS) - 1ull));
}

FORMHP_HD static inline uint64_t formhp_abort_reason(uint64_t word) { return (word >> 56) & 0xffu; }
FORMHP_HD static inline uint64_t formhp_abort_who(uint64_t word) { return (word >> 48) & 0xffu; }
FORMHP_HD static inline uint64_t formhp_abort_seq(uint64_t word) { return word & ((1ull << FORMHP_DOOR_SEQ_BITS) - 1ull); }

FORMHP_HD static inline uint64_t formhp_align_line(uint64_t n)
{
    return (n + FORMHP_DOOR_LINE_BYTES - 1u) / FORMHP_DOOR_LINE_BYTES * FORMHP_DOOR_LINE_BYTES;
}
FORMHP_HD static inline uint64_t formhp_align16(uint64_t n) { return (n + 15u) / 16u * 16u; }

/* request slot: x bf16[rows,hidden] | ids i32[rows,topk] | w f32[rows,topk] | trailer line (n_rows, stamp) */
FORMHP_HD static inline uint64_t formhp_req_ids_off(uint64_t rows, uint64_t hidden)
{
    return formhp_align16(rows * hidden * 2u);
}
FORMHP_HD static inline uint64_t formhp_req_w_off(uint64_t rows, uint64_t hidden, uint64_t topk)
{
    return formhp_req_ids_off(rows, hidden) + formhp_align16(rows * topk * 4u);
}
FORMHP_HD static inline uint64_t formhp_req_trailer_off(uint64_t rows, uint64_t hidden, uint64_t topk)
{
    return formhp_align_line(formhp_req_w_off(rows, hidden, topk) + rows * topk * 4u);
}
FORMHP_HD static inline uint64_t formhp_req_slot_bytes(uint64_t rows, uint64_t hidden, uint64_t topk)
{
    return formhp_req_trailer_off(rows, hidden, topk) + FORMHP_DOOR_LINE_BYTES;
}
/* response slot: partial f32[rows,hidden] | trailer line (n_rows, stamp) */
FORMHP_HD static inline uint64_t formhp_resp_trailer_off(uint64_t rows, uint64_t hidden)
{
    return formhp_align_line(rows * hidden * 4u);
}
FORMHP_HD static inline uint64_t formhp_resp_slot_bytes(uint64_t rows, uint64_t hidden)
{
    return formhp_resp_trailer_off(rows, hidden) + FORMHP_DOOR_LINE_BYTES;
}
FORMHP_HD static inline uint64_t formhp_req_slot_off(uint64_t seq, uint64_t rows, uint64_t hidden, uint64_t topk, uint64_t nslot)
{
    return FORMHP_DOOR_CTRL_BYTES + (seq % nslot) * formhp_req_slot_bytes(rows, hidden, topk);
}
FORMHP_HD static inline uint64_t formhp_resp_base(uint64_t rows, uint64_t hidden, uint64_t topk, uint64_t nslot)
{
    return FORMHP_DOOR_CTRL_BYTES + nslot * formhp_req_slot_bytes(rows, hidden, topk);
}
FORMHP_HD static inline uint64_t formhp_resp_slot_off(uint64_t seq, uint64_t rows, uint64_t hidden, uint64_t topk, uint64_t nslot)
{
    return formhp_resp_base(rows, hidden, topk, nslot) + (seq % nslot) * formhp_resp_slot_bytes(rows, hidden);
}
FORMHP_HD static inline uint64_t formhp_door_total_bytes(uint64_t rows, uint64_t hidden, uint64_t topk, uint64_t nslot)
{
    return formhp_resp_base(rows, hidden, topk, nslot) + nslot * formhp_resp_slot_bytes(rows, hidden);
}

/* The wait predicate (one for every wait in the protocol). RELEASE_WORD passes it by construction. */
FORMHP_HD static inline int formhp_wait_satisfied(uint64_t value, uint64_t want) { return value >= want; }
"""


def emit_header() -> str:
    lines = [
        "/* GENERATED by python -m flliper.srt.layers.moe.formhp_door --emit-header. DO NOT EDIT.",
        " * Source of truth: DOOR_CONSTANTS in formhp_door.py (a test regenerates this file and",
        " * compares it byte for byte). Design: nf-formb-design-1025.md 3.1 / 4.4 / R6 (WP6).",
        " * Templates: Basalt (MIT) elementwise.cu doorbell_*, dec_moe.cuh dm_abort; barlink_bar1_pipe_ext.py. */",
        "#ifndef FORMHP_DOOR_PROTOCOL_H",
        "#define FORMHP_DOOR_PROTOCOL_H",
        "#include <stdint.h>",
        "",
    ]
    for name, value, comment in DOOR_CONSTANTS:
        if value == U64_MASK:
            lit = "0xffffffffffffffffull"
        elif value >= (1 << 31):
            lit = f"{value}ull"
        else:
            lit = str(value)
        lines.append(f"#define {name} {lit}" + (f"  /* {comment} */" if comment else ""))
    lines.append(_HEADER_FUNCS.rstrip("\n"))
    lines.append("")
    lines.append("#endif /* FORMHP_DOOR_PROTOCOL_H */")
    return "\n".join(lines) + "\n"


def header_path() -> str:
    import os

    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_door_protocol.h")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--emit-header", action="store_true", help="write formhp_door_protocol.h next to this module")
    ap.add_argument("--check", action="store_true", help="exit 1 if the committed header differs")
    a = ap.parse_args(argv)
    text = emit_header()
    path = header_path()
    if a.check:
        try:
            cur = open(path).read()
        except OSError:
            cur = None
        if cur != text:
            print(f"{path} is out of date; run --emit-header", file=sys.stderr)
            return 1
        return 0
    if a.emit_header:
        with open(path, "w") as f:
            f.write(text)
        print(f"wrote {path}")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
