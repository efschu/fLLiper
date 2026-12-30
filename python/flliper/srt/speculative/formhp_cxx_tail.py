# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXLOOP stage TAIL (formhp-cxxloop-1029, U4): the post-verify stretch of a Form B greedy decode round -- accept, GDN
commit, publish, draft-KV append and the chained draft of round N+1 (FORMHP-DSTEP a_pred .. x_chain) -- as ONE command of the C++
round engine instead of Python, plus the round's results through a mapped RESULT RING instead of per-round pinned D2H tensors.

Measured cost of the stretch on the scheduler thread (FORMHP-DSTEP, boot 190b 4cf36229e, medians over the line's rounds; ms):
bs1 a_pred 0.01 + a_acc 0.37 + a_mamba 0.17 + a_pub 0.32 + x_kv 0.82 + x_end 0.06 + x_chain 2.01 = 3.76;
bs6 0.02 + 0.81 + 0.34 + 0.66 + 1.54 + 0.07 + 3.31 = 6.75 -- every one of them pure dispatch (a few kernels each), slowed by the
GIL competition of the swap cascade's threads (host-bound rounds: 19 of 130 bs1 lines, round wall 19.0 ms instead of 16.2).

How (formhp_round_record.py). The first eligible round of a KEY (bs, track rows, track interval, adaptive-K state, the draft
plan's signature) runs the Python stretch as before -- that round's result -- and then RECORDS the same stretch once, from the
same Python code, on fixed STATIC inputs (the batch's per-round tensors are copied into statics every round: one
``_foreach_copy_``). The recorded program (captured segments + the commit graph + the draft graph + engine event ops + the ring
copies and the fenced sequence word) is then run by the engine as the SELF-TEST: every op of the stretch writes the same values to
the same places again (accept slot, FutureMap rows, draft KV of already-mapped slots, the GDN states, the chained draft block),
so the state after the engine's run must equal the state after Python's run BYTE FOR BYTE -- compared on the accept outputs, the
FutureMap rows, the drafted block of N+1, checksums of every GDN / conv / PLE state tensor the commit writes and of the draft KV
pool, and the ring's copies. PASS arms the key (``FORMHP-CXXLOOP SELFTEST PASS``); any difference keeps the key on Python for the
process (``FORMHP-CXXLOOP SELFTEST FAIL`` with the first differing field).

Armed rounds: the worker copies the round's live inputs into the statics, drains the mapper's pending frees, submits the command
and returns as soon as the engine has queued the stretch (GIL released while it does); the mapper's host bookkeeping (epoch, free
bound, upper bound, snapshot poll), the FutureMap freshness flag, the draft-chain token and the next draft input are done in Python
exactly as the stretch would have done them. The scheduler receives CPU tensors over the ring slot (``copy_to_cpu`` passes CPU
tensors through; its copy-done event, recorded behind the forward stream, covers the engine's ring copies).

Per-round gates in Python before every armed command (cheap host reads; any miss = the Python stretch this round, counted by
reason): greedy, or sampling with the round RNG + the selector accept graph (sampling_rng_off / sampling_plain /
sampling_draft_rng / sampling_selacc_off), no logprob / hidden-state return (a grammar's masks are on the logits already: :func:`dflash_grammar_gate`), the accept tail mode with the native accept, no vocab-parallel
argmax, the chained draft's launch gates (gate_launch on round N's exact host lengths), the mapper's free bound for the round's two
translates, the draft wrapper's last plan signature == the recorded one (the constant plan of full windows), the static inputs'
shapes, the forward stream the engine was made for.

U4b (formb192 / formb193b metal, 29.10.):
* The recording runs the stretch on the recorder's capture stream; the draft-window mapper's owner-stream gate now accepts it as
  the stand-in for the forward stream (formhp_round_record.stands_for). Before, every sync-free mapper path fell back to the
  foreign-stream exact section -- ``.item()`` + synchronize inside the capture -- and capture_end only said "operation failed
  due to a previous error during capture" (formb193b). Every Python mapper body (drain, exact section, snapshot poll)
  and every one-time eager self-test / fallback switch in the stretch now refuses inside a recording BEFORE any CUDA call
  (RecordUnsupported, the recorder keeps the stretch's own exception with its file:line in the FAIL line).
* A failed recording leaves nothing behind: host state restored, host attributes the stretch pointed at engine-recorded events
  (WAR barrier) undone, no fallback switch flipped (fused KV / Triton accept / draft chain), the warm-up counters of the
  commit / segment graphs untouched. A capture that ended INVALID retires a shared graph pool (8 per device before every
  capture there is refused): the stage then stops for the process instead of risking the next one.
* The self-test probe reads only rows it checked on the host (formb193b: it indexed the draft KV pool with round
  N+1's GLOBAL slots -- the chained draft had rewritten the buffer -- and the out-of-bounds gather killed the card).
* Keys: + narrowed adaptive-K window (its accept reads and resets the device row mask) + sampling rounds of the DFlash2 selector
  accept, whose random draws come from FORMHP-ROUND-RNG's device counter word (formhp_round_rng.py) -- the word is saved before
  the Python run and put back before the engine run, so the self-test compares byte for byte, RNG word included.

Q1 review d00a85445 (29.10.): M1 a pool retirement anywhere in a recording (retired count before/after) stops the stage; the
side-stream join never raises. M2 no PASS without a state compare (draft KV rows + mamba slots, no probe error), decided before
the engine run. M3 every recording measured on every path (torch reserved + driver free = incl. the exec instantiation) + the
per-key statics/outputs, keys/64 in the line (FORMHP-CXXLOOP stage=tail VRAM). M4 a mismatching / broken-off engine run puts the
RNG word back, stops the stage and names the requests (SELFTEST STATE OVERWRITTEN). S4 the key's long-lived outputs live outside
the shared capture pool. S5 a recaptured nested graph forces a new recording. S6 dead keys give their program slot back. S8 a
greedy transition round is no sampling key.

formhp-cxxtailon-1102 (319 SELFTEST FAIL over 138 boots since 29.10., not one PASS, ``engine=0`` everywhere; NF 26a8d41081 boot 1102_145213):
(A) the self-test sweep now holds ``AdaptiveKRuntime.arm``'s row masks (every ``/narrow/`` key: the engine re-ran on a reset mask and accepted
more); (B) inside a recording the BF16-GEMV workspace is the forward stream's (formhp_bf16_gemv._recording_owner: every non-narrow key's
recorded draft-KV append ran cuBLAS while the eager stretch ran the raced kernel -- the draft KV / lattice / block differed from the first
draft-KV row on); (C) an invalid capture that retired only the recordings' OWN pool costs its key (with the chain token guard), a shared-pool
retirement or MAX_RECORD_FAILURES still stops the stage; a round whose chained draft planned beside a side read (no host signature) waits /
defers (``RecordDeferred``) instead of costing the key.

Switches (default ON): ``FLLIPER_FORMHP_CXXLOOP`` (0 = everything the Python path), ``FLLIPER_FORMHP_CXXLOOP_TAIL``
(0 = this stage off), ``FLLIPER_FORMHP_CXXLOOP_WARMUP`` (Python rounds of a key before its recording, default 4),
``FLLIPER_FORMHP_CXXLOOP_EVERY`` (one FORMHP-CXXLOOP line per N engine/Python decisions, default 1024; 0 = none).

Fremdprojekte: see formhp_round_loop.py / formhp_round_record.py (Basalt MIT verify.cpp run_begin/run_end + stage_batch shape,
in-house PEERLOOP / COMMITGRAPH patterns); no code copied.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import logging
import os
import time
from time import perf_counter as _perf  # S5 timers (a test may replace the module's ``time``)
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from flliper.srt.speculative import formhp_pyshare as _pyshare   # formhp-pyshare-1109: the honest python_share / card-wait counters (stdlib only)
from flliper.srt.speculative import formhp_penalties as _penalties_mod   # FORMHP-PENALTY: penalties counted on the card
from flliper.srt.speculative import formhp_python_rounds as _pyr   # nemochonk-1224: which request brought a round to Python, and how many rounds of each request (stdlib only)
from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_record_reads as rrd
from flliper.srt.speculative import formhp_round_record as rr
from flliper.srt.speculative import formhp_round_rng as rrng

logger = logging.getLogger(__name__)

MARK = rl.MARK
def ring_depth() -> int:
    """S-E1 step 1 (Zielbild 2 "Rueckdruck" [ZP-20]): the depth of the result / staging ring, ``FLLIPER_FORMHP_CXXLOOP_RING_DEPTH`` (default 64, 4..1024).
    A ring buffers the consumer's PEAKS (the scheduler thread's GIL / GC / pass spikes, p90 357 ms), never a standing backlog: 64 rounds are ~1.1 s
    at bs1 (17.6 ms) and ~2.5 s at bs5 / bs6 (before: 8 = 4-5 rounds ahead of the consumer, ~0.1-0.2 s, ``bp_ms`` 6 s per boot). Read once at import."""
    try:
        n = int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", "64") or 64))
    except ValueError:
        n = 64
    return max(4, min(1024, n))


RING = ring_depth()
#: formhp-seats-1109 (stage 4): 8 -> 32 requests per recorded round (bs > MAX_BS leaves the C++ round engine for the Python path); the ResultRing slot grows by the same factor
MAX_BS = 32
#: clean recording failures (RecordUnsupported before the capture went invalid) after which the stage stops for the process
MAX_RECORD_FAILURES = 6
#: §15 / bs32-1110 A1: the tail's program slots 0..TAIL_PID_END-1 (the ranges of every stage come from ONE source: formhp_round_loop)
TAIL_PID_END = rl.TAIL_PID_END
#: S5 regression (regression-boots-1105.md, 601ddeb6b5: x_cxx 26.3 ms per round on average, the RUN armed in 16 of 640 rounds): a key's
#: learning costs are BOUNDED -- at most MAX_TESTS_PER_KEY self-test rounds (recording + engine re-run + compare, each a few hundred ms;
#: a REARM re-records within the same budget), MAX_DEFERS_PER_KEY deferred recordings and MAX_WAITS_PER_KEY rounds past its warm-up whose
#: gates stayed closed; then the key is LOCKED (one DEFECT line) and its rounds pay nothing of the stage any more
MAX_TESTS_PER_KEY = int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_MAX_TESTS", "4") or 4))
MAX_DEFERS_PER_KEY = int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_MAX_DEFERS", "8") or 8))
MAX_WAITS_PER_KEY = int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_MAX_WAITS", "256") or 256))
#: formhp-cxxtailon-1102 (review 46): a streak of decode rounds without a self-test (closed gates / deferrals) raises a WARNING past
#: this many rounds or seconds -- an alarm, never a gate
SELFTEST_WAIT_ALARM_N = int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_WAIT_ALARM_N", "50") or 50))
SELFTEST_WAIT_ALARM_S = float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_WAIT_ALARM_S", "300") or 300)


def key_isolation_on() -> bool:
    """``FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION`` (default on, formhp-cxxfix2-1101): a refused key (nothing recorded yet, a clean refusal inside a
    recording) leaves the other keys alone; 0 = any failed self-test stops the stage for the process, as before."""
    return os.environ.get("FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION", "1").strip().lower() not in ("0", "false", "off", "no")


def _chain_guard_on() -> bool:
    """formhp-cxxbadtok-1101: the chained draft clamps / counts an invalid bonus id (dflash_worker_v2._chain_sanitize_bonus), so the
    device fault that took ranks down after a broken recording (formb230b/c, 230p, 230o) cannot happen: failures stay per key."""
    return os.environ.get("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "1").strip().lower() not in ("0", "false", "off", "no")


def _row_facts(c: Any) -> str:
    """formhp-cxxrows-1101: per row what can split a batch into differently treated rows (230r: the engine's bonus was invalid for the
    first 3 of 6 / 2-3 of 5 rows only): temperature (greedy rows), top-k / top-p / min_p, the adaptive verify width. An instrument: never raises."""
    try:
        si = getattr(getattr(c, "batch", None), "sampling_info", None)
        parts = []
        for name in ("temperatures", "top_ks", "top_ps", "min_ps"):
            t = getattr(si, name, None)
            if isinstance(t, torch.Tensor):
                parts.append(f"{name}={[round(float(x), 3) for x in t.reshape(-1).tolist()[:8]]}")
        dt = getattr(c, "draft_tokens", None)
        if isinstance(dt, torch.Tensor) and dt.dim() == 2:
            parts.append(f"draft_tokens_neg_per_row={[(int((r < 0).sum())) for r in dt[:8]]}")
        return " ".join(parts) or "-"
    except Exception as exc:  # noqa: BLE001
        return f"? ({exc!r})"


SENTINEL = -2   # formhp-cxxsentinel-1101: no token id, length or count is ever -2


def _sentinel_fill(named: List[tuple]) -> List[tuple]:
    """Fill each tensor with SENTINEL (device stream work) and return the (name, tensor) pairs that took it (integer tensors only)."""
    out = []
    for name, t in named:
        if isinstance(t, torch.Tensor) and t.numel() > 0 and not t.is_floating_point():
            t.fill_(SENTINEL)
            out.append((name, t))
    return out


def _sentinel_unwritten(named: List[tuple]) -> List[str]:
    """After the engine run: the tensors (with positions) that still hold SENTINEL -- never written by the recorded program."""
    res = []
    for name, t in named:
        try:
            hit = (t == SENTINEL).reshape(-1).nonzero().reshape(-1)
            if hit.numel():
                res.append(f"{name}[{','.join(str(int(i)) for i in hit[:8].tolist())}{',...' if hit.numel() > 8 else ''} of {t.numel()}]")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            res.append(f"{name}: {exc!r}")
    return res


def _key_str(key: tuple) -> str:
    """bs1/track=True/interval=256[/narrow][/sampling=...] -- the key as the log lines name it."""
    bs, track, interval = key[0], key[1], key[2]
    out = f"bs{bs}/track={track}/interval={interval}"
    if len(key) > 3 and key[3]:
        out += "/narrow"
    if len(key) > 4 and key[4] is not None:
        out += "/sampling=" + ",".join(str(x) for x in key[4])
    if len(key) > 5 and key[5]:
        out = f"{key[5]}/{out}"   # formhp-mtp-cxxtail-1105: the drafter's own key part (e.g. mtp/w4) in front
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# the mapped result ring
# ---------------------------------------------------------------------------------------------------------------------------------
class ResultRing:
    """Per round one slot in mapped pinned host memory (cudaHostAlloc Portable|Mapped, formhp_door_runtime.HostMemory; anonymous
    mmap in the CPU tests). Byte layout of a slot: [0] u64 seq (= round + 1, written LAST by a fenced stream write), [64..]
    out_tokens int64 [MAX_BS * block], commit int32 [MAX_BS], bonus int32 [MAX_BS], nsl int64 [MAX_BS]."""

    def __init__(self, block: int, ring: int = RING, backend: str = "auto", tok_dtype: torch.dtype = torch.int64):
        from flliper.srt.layers.moe.formhp_door_runtime import HostMemory

        self.block = int(block)
        self.ring = int(ring)
        # formhp-mtp-cxxtail-1105 (E3): the MTP/EAGLE accept's ``predict`` is int32 (eagle_utils.eagle_sample), DFlash's out_tokens int64
        self.tok_dtype = tok_dtype
        tok_size = torch.tensor([], dtype=tok_dtype).element_size()
        # S-E1 step 1: bytes 8..23 of the slot's header = E (commit epoch) and the generation of the row table (written by the engine's gate per issued round)
        self.off_epoch = 8
        self.off_gen = 16
        self.off_tokens = 64
        self.off_commit = self.off_tokens + tok_size * MAX_BS * self.block
        self.off_bonus = self.off_commit + 4 * MAX_BS
        self.off_nsl = self.off_bonus + 4 * MAX_BS
        self.slot_bytes = (self.off_nsl + 8 * MAX_BS + 63) // 64 * 64
        self.mem = HostMemory(self.slot_bytes * self.ring, backend=backend)
        self.host = int(self.mem.ptr)
        self.dev = int(self.mem.dev_ptr)
        self._buf = (ctypes.c_char * (self.slot_bytes * self.ring)).from_address(self.host)
        self.bytes = torch.frombuffer(self._buf, dtype=torch.uint8)

    def slot(self, round_no: int) -> int:
        return int(round_no) % self.ring

    def seq_host(self, round_no: int) -> int:
        return self.host + self.slot(round_no) * self.slot_bytes

    def seq_dev(self) -> int:
        return self.dev  # + (round % ring) * slot_bytes by the engine (RING_A)

    def _view(self, round_no: int, off: int, n: int, dtype: torch.dtype) -> torch.Tensor:
        base = self.slot(round_no) * self.slot_bytes + off
        size = torch.tensor([], dtype=dtype).element_size()
        return self.bytes[base: base + n * size].view(dtype)

    def tokens(self, round_no: int, bs: int) -> torch.Tensor:
        return self._view(round_no, self.off_tokens, bs * self.block, self.tok_dtype)

    def commit(self, round_no: int, bs: int) -> torch.Tensor:
        return self._view(round_no, self.off_commit, bs, torch.int32)

    def bonus(self, round_no: int, bs: int) -> torch.Tensor:
        return self._view(round_no, self.off_bonus, bs, torch.int32)

    def nsl(self, round_no: int, bs: int) -> torch.Tensor:
        return self._view(round_no, self.off_nsl, bs, torch.int64)

    def seq(self, round_no: int) -> int:
        return int(ctypes.c_uint64.from_address(self.seq_host(round_no)).value)

    def epoch(self, round_no: int) -> int:
        """E of the round (the commit epoch its gate stamped when it issued it; 0 = never stamped: COMMAND rounds / a program without the RUN gate)."""
        return int(ctypes.c_uint64.from_address(self.seq_host(round_no) + self.off_epoch).value)

    def gen(self, round_no: int) -> int:
        """The generation of the row table the round was composed from (0 = never stamped)."""
        return int(ctypes.c_uint64.from_address(self.seq_host(round_no) + self.off_gen).value)

    def ops(self, out_tokens: torch.Tensor, commit: torch.Tensor, bonus: torch.Tensor, nsl: torch.Tensor, bs: int) -> List[rl.Op]:
        """The engine's ring copies of one round (D2H into the round's slot) and the fenced sequence word."""
        st = self.slot_bytes
        out = []
        for t, off, dt, name in ((out_tokens, self.off_tokens, self.tok_dtype, "ring.tokens"), (commit, self.off_commit, torch.int32, "ring.commit"),
                                 (bonus, self.off_bonus, torch.int32, "ring.bonus"), (nsl, self.off_nsl, torch.int64, "ring.nsl")):
            if t.dtype != dt or not t.is_contiguous():
                raise rr.RecordUnsupported(f"ring: {name} is {t.dtype} / contiguous={t.is_contiguous()}, wants contiguous {dt}")
            out.append(rl.Op(rl.OP_D2H, a=self.host + off, b=int(t.data_ptr()), n=int(t.numel()) * t.element_size(), flags=rl.F_RING_A,
                             ring_stride=st, user=self.ring, name=name))
        out.append(rl.Op(rl.OP_WRITE64, a=self.dev, b=1, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=st, user=self.ring,
                         name="ring.seq", tag=rl.MAX_TAGS - 1))
        return out

    def close(self) -> None:
        self.bytes = None
        self._buf = None
        self.mem.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# keys, statics, entries
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Entry:
    key: tuple
    state: str = "warm"  # warm -> armed / dead
    seen: int = 0
    pid: int = -1
    dead: Optional[str] = None
    statics: List[torch.Tensor] = field(default_factory=list)
    swaps: List[Tuple[Any, str, int]] = field(default_factory=list)  # (owner, attr, statics index)
    rec: Optional[rr.Recorder] = None
    outs: Optional[Tuple[torch.Tensor, ...]] = None  # out_tokens, commit, nsl, bonus32, bonus64, nsl64 (the recorded tensors)
    plan_sig: Any = None
    program: Any = None
    selector_after: Any = None  # the DFlash2 (candidate_ids, q) views the recorded chained draft leaves for the next accept
    #: cxx-dauerschleife-1105 S2b (2): the attribute name of every static (prefix_lens, seq_lens_pre_verify, req_pool_indices, seq_lens,
    #: [mamba_track_indices], [sampling tensors]) -- formhp_df_run chains the previous round's outputs into them by name
    static_names: List[str] = field(default_factory=list)
    #: §13.3: {"words", "i0", "i1", "bonus", "nsl"} -- the chained draft's op span + its input tensors (None: not recorded)
    lead: Any = None
    fingerprint: Tuple[int, ...] = ()  # data pointers of the persistent buffers the recording reads (pools, tables, graph outputs)
    #: formhp-capgate-ab-1103 (B): the next recording of this key runs the InvalidTrace (set by an INVALIDATED recording); used once per key
    trace_next: bool = False
    trace_retry_used: bool = False
    #: §52: the key's INVALIDATED recordings that earned a (traced) retry -- a key that PASSED earns its retry back (230dy: bs6 selacc passed the
    #: traced retry, went stale, its next recording went INVALIDATED again and the spent retry killed it)
    invalid_n: int = 0
    #: S5: the key's learning budget (self-test rounds, deferred recordings, closed-gate rounds past its warm-up)
    tests: int = 0
    defers: int = 0
    waits: int = 0
    last_why: str = ""  # §14d: the last reason a round of this key ran the Python stretch (CXXWARM's BOOT FAIL names it)
    #: nemochonk-1219 (G2): the key's mask static may hold something else than "everything allowed" (a constrained round, a recording,
    #: a check round wrote it) -- the next round without a mask writes the ones back ONCE; a clean static is left untouched
    gmask_dirty: bool = False


# ---------------------------------------------------------------------------------------------------------------------------------
# nemochonk-1219 (G2): a constrained round stays in the engine -- the grammar's logit mask is a round INPUT, its kernel is in EVERY recording
# ---------------------------------------------------------------------------------------------------------------------------------
# THE METAL. Mistral operation 20.12. (candidate boot, chk_front): 'FORMHP-CXXLOOP DEFECT python_round reason=grammar n=639' -- every
# round of a request with a response format ran its post-verify stretch in Python (23.9 ms against 20.7 ms a round, front's f1h boot); after
# d2 it is the last reason a round of the operation leaves the engine (no Python round after READY).
# WHAT A CONSTRAINED ROUND DOES DIFFERENTLY inside the recorded stretch: ONE call -- eagle_utils.eagle_sample applies the round's bit mask
# to the target's logits (``verify_input.grammar.apply_vocab_mask(logits=next_token_logits, vocab_mask=vocab_mask)``) before it picks.
# The mask itself is built on the host BEFORE the stretch (spec_utils.generate_token_bitmask, uploaded by the worker) -- data, like the
# sampling parameters of d2. So (after the device price below): the mask is a STATIC of every key and the kernel is part of
# EVERY recording; a round without a constrained request reads a mask of ones (the kernel then stores nothing: logits unchanged), a
# constrained round copies its mask in. No key of its own, no second warm-up, the keys' self-test covers the kernel.
# PRICE of the kernel with a mask of ones, measured on the 5090 (nc_mask_kern.py, 20.12., 100
# kernels in one graph replay): 0.0041 ms at 32 rows x 262 144 (bf16 0.0034, 4 rows 0.0013); the bound was 0.05 ms a round.
# The mask static is written ONLY when it has to be: a constrained round copies its mask (the static is then "dirty"), the next round
# without one writes the ones back once, every further round leaves it untouched (:meth:`CxxTail._copy_statics`).
# WHICH GRAMMAR OBJECTS: the recording holds apply_token_bitmask_inplace_triton. A request's grammar object is taken when ITS
# apply_vocab_mask gives the same bytes as that kernel -- probed ONCE per grammar class on the device with random logits and a random
# mask (:meth:`GrammarMask.same_kernel`), not assumed from the class name; another class keeps the Python stretch, named
# ``grammar_backend``. FLLIPER_FORMHP_CXXLOOP_GRAMMAR (default 1); =0: a constrained round is refused as ``grammar``.
GRAMMAR_ATTR = "vocab_mask"


def grammar_on() -> bool:
    return os.environ.get("FLLIPER_FORMHP_CXXLOOP_GRAMMAR", "1") != "0"


class MaskApplier:
    """Stands in for a request's grammar object while a key RECORDS on a round without a constrained request: eagle_sample asks
    ``verify_input.grammar`` for ``apply_vocab_mask``; this one calls the bit-mask kernel the constrained rounds replay."""

    def __init__(self, fn: Callable[..., Any]):
        self.fn = fn

    def apply_vocab_mask(self, logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        self.fn(logits, vocab_mask)


def _grammar_class_key(g: Any) -> tuple:
    inner = getattr(g, "grammar", None)
    return (type(g).__module__, type(g).__qualname__, type(inner).__qualname__ if inner is not None else "-")


class GrammarMask:
    """The process's facts about the grammar mask as a round input: the kernel, the masks of ones (one per shape), which grammar
    classes apply their mask with that kernel, and the counts the lines print."""

    def __init__(self) -> None:
        self._kern: Any = None
        self._kern_err: Optional[str] = None
        self._ones: Dict[tuple, torch.Tensor] = {}
        self._cls: Dict[tuple, bool] = {}
        self.mask_rounds = 0          # engine rounds that copied a request's mask in
        self.ones_writes = 0          # rounds that wrote the ones back (once after a constrained round / a recording)
        self.mask_checks: Dict[str, int] = {}   # self-test check rounds WITH a request's mask, by key family ("greedy" / "sampling")

    def kernel(self) -> Any:
        if self._kern is None and self._kern_err is None:
            try:
                from flliper.kernels.ops.grammar.bitmask_ops import (
                    apply_token_bitmask_inplace_triton as _k,
                )

                self._kern = _k
            except Exception as exc:  # noqa: BLE001 -- no triton here: constrained rounds keep the Python stretch, by name
                self._kern_err = f"{type(exc).__name__}: {exc}"
                logger.warning("%s GRAMMAR stage=tail: the bit-mask kernel is not importable (%s) -- constrained rounds keep the Python "
                               "stretch (reason grammar_kernel)", MARK, self._kern_err)
        return self._kern

    def usable(self) -> bool:
        return grammar_on() and self.kernel() is not None

    def ones(self, rows: int, words: int, device: Any) -> torch.Tensor:
        key = (int(rows), int(words), str(device))
        t = self._ones.get(key)
        if t is None:
            t = self._ones[key] = torch.full((int(rows), int(words)), -1, dtype=torch.int32, device=device)
        return t

    def is_ones(self, t: Any) -> bool:
        return any(t is v for v in self._ones.values())

    def gate(self, has_grammar: bool, mask: Any, grammar: Any, logits: Any) -> str:
        """'' = the round's mask can be the static's content; else the reason the round keeps the Python stretch."""
        if not grammar_on():
            return "grammar" if (has_grammar or mask is not None) else ""
        if self.kernel() is None:
            return "grammar_kernel" if (has_grammar or mask is not None) else ""
        if mask is None:
            return ""
        if not (isinstance(mask, torch.Tensor) and mask.dtype == torch.int32 and mask.dim() == 2
                and isinstance(logits, torch.Tensor) and mask.device == logits.device and mask.shape[0] == logits.shape[0]):
            return "grammar_mask"
        if grammar is None or getattr(grammar, "apply_vocab_mask", None) is None:
            return "grammar_object"
        return "" if self.same_kernel(grammar, logits) else "grammar_backend"

    def same_kernel(self, grammar: Any, logits: torch.Tensor) -> bool:
        key = _grammar_class_key(grammar)
        ok = self._cls.get(key)
        if ok is None:
            ok, how = self._probe(grammar, logits)
            self._cls[key] = ok
            logger.log(logging.INFO if ok else logging.WARNING,
                       "%s GRAMMAR stage=tail class=%s.%s(%s): its apply_vocab_mask %s the recorded bit-mask kernel (%s) -> constrained "
                       "rounds of this class %s", MARK, key[0].rsplit(".", 1)[-1], key[1], key[2], "==" if ok else "!=", how,
                       "run in the engine" if ok else "keep the Python stretch (reason grammar_backend)")
        return ok

    def _probe(self, grammar: Any, logits: torch.Tensor) -> Tuple[bool, str]:
        """One eager comparison on the device: random logits (the round's dtype), a random mask -- the class's own application against
        the kernel. Equal bytes, and the mask must have bitten (some -inf, some not)."""
        try:
            gen = torch.Generator(device="cpu").manual_seed(1219)
            rows, width = 3, 4096 + 96
            l0 = torch.randn(rows, width, generator=gen).to(device=logits.device, dtype=logits.dtype)
            m = torch.randint(0, 1 << 31, (rows, (width + 31) // 32), generator=gen, dtype=torch.int64).to(torch.int32).to(logits.device)
            m[:, ::3] = ~m[:, ::3]   # sign bits too
            a, b = l0.clone(), l0.clone()
            grammar.apply_vocab_mask(logits=a, vocab_mask=m)
            self.kernel()(b, m)
            cut = int(torch.isinf(b).sum())
            if not torch.equal(a, b):
                return False, f"{int((a != b).sum())} of {a.numel()} probe values differ"
            if cut == 0 or cut == b.numel():
                return False, f"the probe mask cut {cut} of {b.numel()} values: no witness"
            return True, f"{rows} x {width} random logits, {cut} values cut, equal bytes"
        except Exception as exc:  # noqa: BLE001 -- a class that cannot be probed is not taken
            return False, f"probe failed: {type(exc).__name__}: {exc}"

    def warm(self, logits: torch.Tensor, mask: torch.Tensor) -> None:
        """The kernel's build for this logits dtype BEFORE a capture (a JIT build inside a recording is host work the program would
        not replay): one eager call on a clone of the round's logits with a mask of ones."""
        k = self.kernel()
        if k is not None:
            k(logits.detach().clone(), self.ones(mask.shape[0], mask.shape[1], mask.device))

    def item(self, owner: Any, mask: Any, logits: Any, vocab: Optional[int]) -> Optional[Tuple[Any, str, torch.Tensor]]:
        """The key's mask static as ``_statics_for`` lists it: the round's mask, or the ones of that shape ([rows of the logits,
        ceil(vocab / 32)]). None with the switch off / without the kernel (the keys then have no mask static at all)."""
        if not self.usable() or not isinstance(logits, torch.Tensor):
            return None
        if isinstance(mask, torch.Tensor):
            return (owner, GRAMMAR_ATTR, mask)
        v = int(vocab) if vocab else int(logits.shape[-1])
        return (owner, GRAMMAR_ATTR, self.ones(int(logits.shape[0]), (min(v, int(logits.shape[-1])) + 31) // 32, logits.device))

    def note_check(self, key: tuple, masked: bool) -> None:
        if masked:
            fam = "sampling" if (len(key) > 4 and key[4] is not None) else "greedy"
            self.mask_checks[fam] = self.mask_checks.get(fam, 0) + 1

    def describe(self) -> str:
        checks = ",".join("%s:%d" % kv for kv in sorted(self.mask_checks.items())) or "-"
        classes = ",".join("%s(%s):%s" % (k[1], k[2], "ok" if v else "python") for k, v in sorted(self._cls.items())) or "-"
        return (f"grammar={'on' if self.usable() else 'off'} mask_rounds={self.mask_rounds} ones_writes={self.ones_writes} "
                f"mask_checks={checks} classes={classes}")


GRAMMAR = GrammarMask()


def dflash_grammar_gate(mask: Any, logits: Any) -> str:
    """'' = the stretch of a constrained DFlash round runs in the engine, else why it stays in Python. (First written for the DFlash drafts of Mistral Large 5, 20.12.2026.)

    Other than in the MTP's stage above, the WORKER applies the round's masks, to the verify logits, in place and in front of the stretch (dflash_worker_v2: ``_grammar_masks``, then
    ``verify_input.grammar.apply_vocab_mask``, then ``_cxx_tail.round``). The stretch -- accept on those logits, commit, publish, the drafter's K/V, the chained draft -- reads no grammar and no mask: the recorded
    program of a key is the same with one and without, no static, no kernel of its own. Asked here is only whether the masks were these logits' (int32 bits, one row a row of logits, the same card).
    ``FLLIPER_FORMHP_CXXLOOP_GRAMMAR`` (the MTP's switch, 1; also in the switch file): 0 = a constrained round is refused as ``grammar``. A round that waited for the previous result in front of its launch has
    another reason to stay in Python (``deferred``): this helps where the overlap is kept (speculative/spec_grammar_overlap)."""
    if not grammar_on():
        return "grammar"
    if mask is None:
        return ""          # no grammar of the batch refuses anything in this round
    if not (isinstance(mask, torch.Tensor) and mask.dtype == torch.int32 and mask.dim() == 2
            and isinstance(logits, torch.Tensor) and mask.device == logits.device and mask.shape[0] == logits.shape[0]):
        return "grammar_mask"
    return ""


@dataclass
class RoundCtx:
    """What the worker hands the stage for one round (all of it host objects / tensors the stretch reads)."""

    batch: Any
    bs: int
    prefix_lens: torch.Tensor
    seq_lens_pre_verify: Optional[torch.Tensor]
    on_publish: Any
    draft_input: Any
    logits_output: Any
    sampling_info: Any
    vocab_target_predict: Any
    grammar_vocab_mask: Any
    ak_widths: Any
    seq_lens_cpu_ready: Any
    #: formhp-cxxfix2-1101 (review): the verify's draft tokens of round N (the accept's ``candidates``) -- in the worker it is
    #: ``self._draft_block_tokens_buf[:bs]`` (dflash_worker_v2 l.4698), a view the sweep covers through the worker's buffer; carried so the
    #: self-test can prove that (and sweep it itself when it is not)
    draft_tokens: Any = None


# Words per checksum slice. A sum with dtype=int64 materializes the slice as int64 (8 B/word), so the transient of one slice is
# CHECKSUM_SLICE_WORDS * 8 B = 42 MiB, independent of the state size (formb192: one sum over a 3.32 GiB state asked for 6.64 GiB).
# A multiple of 21 (= 3 * 7), so every slice starts on the [::3] and [1::7] grids and the sums equal the unsliced ones.
CHECKSUM_SLICE_WORDS = 21 << 18


def _checksum(ts: List[torch.Tensor]) -> List[int]:
    """64-bit checksums of raw bytes by REDUCTIONS only (no copy of the big state tensors): the int32 word sum plus two strided
    sub-sums, taken slice by slice so the int64 transient stays at CHECKSUM_SLICE_WORDS * 8 B. Self-test only; a non-contiguous
    tensor counts as -1 unless it is small enough to flatten."""
    out = []
    for t in ts:
        if t is None or t.numel() == 0:
            out.append(0)
            continue
        b = t.detach()
        if not b.is_contiguous():
            if b.numel() > CHECKSUM_SLICE_WORDS:
                out.append(-1)
                continue
            b = b.contiguous()
        nbytes = b.numel() * b.element_size()
        w = b.reshape(-1).view(torch.int32) if nbytes % 4 == 0 else b.reshape(-1).view(torch.uint8)
        acc = torch.zeros(3, dtype=torch.int64, device=w.device)
        for lo in range(0, w.numel(), CHECKSUM_SLICE_WORDS):
            s = w[lo:lo + CHECKSUM_SLICE_WORDS]
            acc[0] += torch.sum(s, dtype=torch.int64)
            acc[1] += torch.sum(s[::3], dtype=torch.int64)
            acc[2] += torch.sum(s[1::7], dtype=torch.int64)
        s1, s2, s3 = (int(x) for x in acc.tolist())
        out.append((s1 * 1000003 + s2) * 1000033 + s3)
    return out


def _round_mamba_slots(hl: Any, batch: Any) -> torch.Tensor:
    """The mamba pool slots this round's stretch writes: the batch's cache slots plus its track slots."""
    md = hl.linear_attn_backend.forward_metadata
    idx = [md.mamba_cache_indices.reshape(-1)]
    track = getattr(batch, "mamba_track_indices", None)
    if track is not None:
        idx.append(track.reshape(-1))
    return torch.cat([i.to(torch.int64) for i in idx])


def _rows(t: torch.Tensor, slots: List[int], n_slots: int) -> List[torch.Tensor]:
    """The slot rows of a pool tensor ([layers, slots, ...] or [slots, ...]) as views, one contiguous row per (layer, slot):
    no gather (a GDN slot is ~2 MiB per layer, a gather of a bs6 round would be an unbooked ~1 GiB) and never a byte past
    the rows the round touches. A tensor without a slot axis is small state and goes whole."""
    if t.dim() >= 2 and t.shape[1] == n_slots:
        return [t[layer, s] for layer in range(t.shape[0]) for s in slots]
    if t.dim() >= 1 and t.shape[0] == n_slots:
        return [t[s] for s in slots]
    if t.numel() > CHECKSUM_SLICE_WORDS:
        raise RuntimeError(f"pool tensor {tuple(t.shape)} has no slot axis of {n_slots}")
    return [t]


# formb228/229c: every self-test key failed on "pool tensor (36, 7, 8, 10240, 3) has no slot axis of 64" -- the probe read
# every bundle tensor by MAMBA SLOT, but only conv/ssm are slot-indexed. The commit (formhp_commit_graph.commit_body) reads the
# intermediate conv/ssm scratch by BATCH POSITION and writes the ReplaySSM ring (d/k/g/rawv/rawk + cursors) by REQUEST ROW
# (req_pool_indices), so the C++ tail never armed on any format. Each field is now read on the axis that indexes it.
_SLOT_FIELDS = ("conv", "ssm")
_POS_FIELDS = ("inter_conv", "inter_ssm")
_RING_FIELDS = ("d", "k", "g", "rawv", "rawk")
_CURSOR_PROBE_FIELDS = ("write_pos", "cache_base", "is_flush")


def _rows_on(t: torch.Tensor, idx: List[int], layered: bool) -> List[torch.Tensor]:
    """Row views of ``t`` at ``idx`` on its index axis (1 under a leading layer axis, else 0); indices past the axis are
    dropped on the host (never a device index that was not checked against the tensor it indexes)."""
    axis = 1 if layered and t.dim() >= 2 else 0
    n = int(t.shape[axis])
    ok = [int(i) for i in idx if 0 <= int(i) < n]
    if axis == 1:
        return [t[layer, i] for layer in range(t.shape[0]) for i in ok]
    return [t[i] for i in ok]


def _bundle_rows(b: Any, slots: List[int], n_slots: int, positions: List[int], req_rows: List[int]) -> List[torch.Tensor]:
    """The rows of a live CommitBundle the post-verify stretch reads or writes, each field on its own index axis."""
    out: List[torch.Tensor] = []
    for name in _SLOT_FIELDS:
        t = getattr(b, name, None)
        if isinstance(t, torch.Tensor):
            out.extend(_rows(t, slots, n_slots))
    for name in _POS_FIELDS:
        t = getattr(b, name, None)
        if isinstance(t, torch.Tensor):
            out.extend(_rows_on(t, positions, layered=True))
    for name in _RING_FIELDS:
        t = getattr(b, name, None)
        if isinstance(t, torch.Tensor):
            out.extend(_rows_on(t, req_rows, layered=True))
    for name in _CURSOR_PROBE_FIELDS:
        t = getattr(b, name, None)
        if isinstance(t, torch.Tensor):
            out.extend(_rows_on(t, req_rows, layered=False))
    for state, inter in getattr(b, "ple_pairs", ()):
        out.extend(_rows(state, slots, n_slots))
        out.extend(_rows_on(inter, positions, layered=inter.dim() >= 3) if inter.numel() > CHECKSUM_SLICE_WORDS else [inter])
    return out


def _mem_snapshot() -> Optional[Tuple[int, int]]:
    """(torch reserved bytes, driver free bytes) of the current device, or None without CUDA."""
    try:
        if not torch.cuda.is_available():
            return None
        reserved = int(torch.cuda.memory_stats().get("reserved_bytes.all.current", 0))
        free, _total = torch.cuda.mem_get_info()
        return reserved, int(free)
    except Exception:  # noqa: BLE001
        return None


def _hybrid_linear(be: Any) -> Any:
    """The HybridLinearAttnBackend (the GDN commit's owner) under the target's backend (itself, or a HybridAttnBackend's half)."""
    for cand in (be, getattr(be, "decode_backend", None), getattr(be, "prefill_backend", None)):
        if cand is not None and hasattr(cand, "linear_attn_backend"):
            return cand
    return None


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-cxxfix-1101: the self-test must not touch the state of the real requests it runs on, and must re-run on the INPUTS of the stretch
# ---------------------------------------------------------------------------------------------------------------------------------
# formb229d (first boot to COMPARE since 02670a764): ``SELFTEST FAIL stage=tail key=bs1/.../sampling=True,True,False,20,20: engine != python:
# out_tokens: python=[3262, 178219, ...] engine=[4294967295, 40472, ...]`` followed by ``STATE OVERWRITTEN``. Cause: the self-test re-runs the
# recorded stretch AFTER the Python stretch on "the same inputs", but the stretch's own last stage (the chained draft of round N+1) writes
# into the very buffers round N's accept READS -- ``candidates = w._draft_block_tokens_buf[:bs]`` (dflash_worker_v2 l.4365: the block the chain
# leaves for N+1), the selector's candidate ids / q rows (``w._selector_sample`` views), the verify's global slot buffer, the mapper's tables,
# the FutureMap rows, the ReplaySSM cursors (write_pos += commit_len: not idempotent). The engine's re-run accepted round N+1's block against round
# N's target logits: tokens of another round (and -1 where nothing was accepted). The armed rounds are unaffected (their inputs are not yet
# overwritten: the previous round's chain wrote them in stream order); only the re-run on post-stretch state was wrong.
#
# So: (1) every small persistent device tensor the stretch can read or write (the worker's, the pool mapper's, the FutureMap's, the adaptive-K
# runtime's, the draft input's attributes, one level into lists / tuples / dicts; the selector's views come with the worker's tuple) is
# snapshotted BEFORE the Python run and put back before the engine run, together with the GDN / conv / ReplaySSM rows of the round (host copies);
# the per-round input tensors the statics are made from are cloned before the run too (the Python run may update them in place);
# (2) the state AFTER the Python run is snapshotted (small tensors on the device, big rows on the host) and put back after ANY engine run that
# fails, breaks off or differs -- the requests keep exactly the Python run's state, nothing is overwritten; (3) after the engine run every
# swept tensor must equal the Python run's value (named in the FAIL line); a rollback that itself fails is the only OVERWRITTEN case.
SWEEP_MAX_ELEMS = 1 << 22


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()


def _tensors_of(v: Any, label: str, depth: int = 0) -> List[Tuple[str, torch.Tensor]]:
    if isinstance(v, torch.Tensor):
        return [(label, v)]
    if depth >= 2:
        return []
    out: List[Tuple[str, torch.Tensor]] = []
    if isinstance(v, (list, tuple)) and len(v) <= 64:
        for i, x in enumerate(v):
            out.extend(_tensors_of(x, f"{label}[{i}]", depth + 1))
    elif isinstance(v, dict) and len(v) <= 64:
        for k, x in v.items():
            out.extend(_tensors_of(x, f"{label}[{k!r}]", depth + 1))
    return out


def selftest_quiesce() -> bool:
    """``FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE`` (default 1; 0 = the comparison): the self-test's engine run starts on a QUIESCED device
    (the scheduler's stream and every other noted replay / fence stream synchronized, not only the calling thread's). The second run of a self-test round is covered by no barrier --
    the round's read-done event was published by the Python run -- so whatever another stream still has queued would be read half-written
    by the engine's run and never by a round of the service (nemochonk-1219 d1g; device 19./20.12.: one row of a rejected position, the
    FIRST engine run the odd one in 2 of 5 cases, later runs back on the Python run's bits with nothing put back)."""
    return str(os.environ.get("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", "1")).strip() != "0"


def quiesce_names() -> Optional[set]:
    """d1h: WHICH noted streams the quiesce settles -- None = all (``1``), the empty set = none (``0``), else the names of a comma list
    (``sched`` the scheduler's stream, ``futuremap`` the FutureMap's download stream, ``plan``, ``forward``): to name the one that matters."""
    v = str(os.environ.get("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", "1")).strip().lower()
    if v in ("", "1", "true", "on", "all"):
        return None
    if v in ("0", "false", "off", "none"):
        return set()
    return {x.strip() for x in v.split(",") if x.strip()}


def _quiesce() -> None:
    """The streams that may read / write what a recording baked (formhp_round_record: the scheduler's stream is noted there as a fence
    stream, the engine's as a replay stream) are synchronized one by one, then the calling thread's. NOT the whole device: a stream of the
    card parked on a wait-for-value of the exchange would never return."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return
    want = quiesce_names()
    for name, st in rr.replay_streams_named():
        if want is None or name in want:
            try:
                st.synchronize()
            except Exception as _gone:  # noqa: BLE001 -- a stand-in stream
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("formhp_cxx_tail._quiesce", _gone)
    torch.cuda.current_stream().synchronize()


def page_facts(sh: Dict[str, Any]) -> str:
    """nemochonk-1219 (d1g): the page-table rows of the round (position -> slot of every request's W positions; a stage's ``_round_page``)
    at the self-test's sample points against 'before the Python run' -- for the FAIL line. A row that changed names a writer the put-back
    does not know (the pool is not swept); rows equal at every point leave only a write that came and went DURING a run."""
    p0 = sh.get("page0")
    if p0 is None:
        return ""
    names = ["after the Python run", "after the engine run"] + [f"after re-run {i + 1}" for i in range(len(sh.get("page_r") or []))]
    snaps = [sh.get("page1"), sh.get("page2")] + list(sh.get("page_r") or [])
    out = []
    for n, s_ in zip(names, snaps):
        if s_ is None or s_.shape != p0.shape:
            out.append(f"{n}: n/a")
            continue
        ne = s_ != p0
        out.append(f"{n}: same" if not bool(ne.any()) else
                   f"{n}: DIFFERENT at (request, position) {torch.nonzero(ne).tolist()[:8]} now {s_[ne].tolist()[:8]} before {p0[ne].tolist()[:8]}")
    return f" | page-table rows of the round against before the Python run ({tuple(p0.shape)}): " + "; ".join(out)


def tap_facts(sh: Dict[str, Any]) -> str:
    """nemochonk-1219 (d1i): the stage taps of the draft model's layer (a stage's ``_tap_snap``: name -> [rows, n]) after the Python run,
    the engine run and every re-run -- per run the FIRST stage (by name order) whose rows differ from the Python run's, the rows, and for
    the first such row the routed experts of both runs word for word. For the FAIL line."""
    ref = sh.get("tap1")
    if not ref:
        return ""
    runs = [("engine", sh.get("tap2"))] + [(f"re-run {i + 1}", t) for i, t in enumerate(sh.get("tap_r") or [])]
    out = []
    for label, cur in runs:
        if not cur:
            out.append(f"{label}: n/a")
            continue
        first, rows_txt = None, []
        for name in sorted(ref):
            a, b = ref[name], cur.get(name)
            if b is None or a.shape != b.shape:
                continue
            rows = [int(r) for r in torch.nonzero((a.contiguous().view(a.shape[0], -1) != b.contiguous().view(b.shape[0], -1)).any(dim=1)).reshape(-1).tolist()]
            if rows:
                rows_txt.append(f"{name} rows {rows[:6]}")
                first = first or (name, rows[0])
        if first is None:
            out.append(f"{label}: every stage == python")
            continue
        ids_name = next((n for n in sorted(ref) if "ids" in n), None)
        ids_txt = ""
        if ids_name is not None and cur.get(ids_name) is not None:
            r = first[1]
            ids_txt = f"; row {r} experts python {ref[ids_name][r].tolist()} this run {cur[ids_name][r].tolist()}"
        out.append(f"{label}: FIRST differing stage '{first[0]}' ({'; '.join(rows_txt)}){ids_txt}")
    return " | stage taps against the Python run -- " + " || ".join(out)


def diff_reruns() -> int:
    """``FLLIPER_FORMHP_CXXLOOP_DIFF_RERUNS`` (default 3, 0 = none): how often the engine runs the recorded stretch AGAIN on the same inputs
    after a self-test whose only difference lies in the swept small state (nemochonk-1219 d1f, :meth:`CxxTail._diff_reruns`)."""
    try:
        return max(0, int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_DIFF_RERUNS", "3") or 0)))
    except ValueError:
        return 3


def collect_small(objs: List[Tuple[str, Any]], dev_type: str, max_elems: int = SWEEP_MAX_ELEMS,
                  skipped: Optional[List[str]] = None) -> List[Tuple[str, torch.Tensor]]:
    """The small persistent device tensors held by the attributes of ``objs`` (``(label, object)``), deduplicated by storage view.
    ``skipped`` (nemochonk-1219 d1d): gets ``name[elements]`` of every device tensor left out for its SIZE -- a tensor above ``max_elems`` is
    neither put back nor compared, and until now nothing said so (Mistral, 8 seats, full draft head: the draft extend's logits buffer of
    32 x 262 144 elements was outside every key's compare; the keys read 'engine run == python run on every compared byte')."""
    seen = set()
    out: List[Tuple[str, torch.Tensor]] = []
    for label, o in objs:
        if o is None:
            continue
        d = o.__dict__ if hasattr(o, "__dict__") and not isinstance(o, dict) else (o if isinstance(o, dict) else None)
        if d is None:
            continue
        for k, v in list(d.items()):
            for name, t in _tensors_of(v, f"{label}.{k}"):
                try:
                    if skipped is not None and t.device.type == dev_type and t.numel() > max_elems and not t.is_meta:
                        tag = f"{name}[{int(t.numel())}]"
                        if tag not in skipped:
                            skipped.append(tag)
                    if t.device.type != dev_type or t.numel() == 0 or t.numel() > max_elems or t.requires_grad or t.is_meta:
                        continue
                    key = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
                except Exception:  # noqa: BLE001 -- an exotic tensor: not swept
                    continue
                if key in seen:
                    continue
                seen.add(key)
                out.append((name, t))
    return out


def snap_small(named: List[Tuple[str, torch.Tensor]]) -> List[torch.Tensor]:
    return [t.detach().clone() for _n, t in named]


def put_small(named: List[Tuple[str, torch.Tensor]], snaps: List[torch.Tensor]) -> None:
    for (_n, t), s in zip(named, snaps):
        t.copy_(s)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality (a NaN pattern in an uninitialised scratch buffer is equal to itself; ``torch.equal`` says it is not)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.bool:
        return bool(torch.equal(a, b))
    return bool(torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))


def diff_small(named: List[Tuple[str, torch.Tensor]], snaps: List[torch.Tensor], limit: int = 8) -> List[str]:
    """Names of the swept tensors whose live value differs from ``snaps`` (at most ``limit`` named, then a count)."""
    bad = [n for (n, t), s in zip(named, snaps) if not _bits_equal(t.detach(), s)]
    return bad[:limit] + ([f"... +{len(bad) - limit} more"] if len(bad) > limit else [])


def small_diff_detail(named: List[Tuple[str, torch.Tensor]], snaps: List[torch.Tensor]) -> str:
    """nemochonk-1219 (d1b): WHERE the first differing swept tensor differs -- 'small state differs after the engine run: [name]' named the
    tensor and nothing else, so a mismatch in rows nobody reads (a rejected position's scratch) and a real one read the same (Mistral boot
    19.12., key mtp/w4/bs7: every result compare equal, 'dext_buffers.next_token_logits_buffer' different). One string for the FAIL
    line: shape / dtype, how many elements differ, which rows of the leading dimension (first 12 + count), the column span in the first bad
    row, the largest absolute difference and non-finite counts. Only ever built on a failure; never raises."""
    try:
        for (n, t), s_ in zip(named, snaps):
            a, b = t.detach(), s_.detach()
            if _bits_equal(a, b):
                continue
            if a.shape != b.shape or a.dtype != b.dtype:
                return f" [{n}: shape/dtype {tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}]"
            ne = (a != b) if not a.dtype.is_floating_point else ~((a == b) | (torch.isnan(a) & torch.isnan(b)))
            cnt = int(ne.sum().item())
            out = f" [{n}: {tuple(a.shape)} {str(a.dtype).replace('torch.', '')}, {cnt} of {a.numel()} elements differ"
            if cnt == 0:
                return out + " only in their bit patterns (signed zeros / NaN payloads)]"
            if a.dim() >= 2:
                rows = torch.nonzero(ne.reshape(a.shape[0], -1).any(dim=1)).reshape(-1)
                r0 = int(rows[0].item())
                cols = torch.nonzero(ne.reshape(a.shape[0], -1)[r0]).reshape(-1)
                out += (f"; rows {[int(x) for x in rows[:12].tolist()]}{'...' if rows.numel() > 12 else ''} ({rows.numel()} of {a.shape[0]})"
                        f"; in row {r0}: {cols.numel()} columns, {int(cols[0].item())}..{int(cols[-1].item())}")
            else:
                idx = torch.nonzero(ne.reshape(-1)).reshape(-1)
                out += f"; at {[int(x) for x in idx[:12].tolist()]}{'...' if idx.numel() > 12 else ''}"
            if a.dtype.is_floating_point:
                fa, fb = a.float(), b.float()
                fin = torch.isfinite(fa) & torch.isfinite(fb)
                mx = float((fa - fb).abs()[fin].max().item()) if bool(fin.any()) else float("nan")
                out += f"; max |engine - python| {mx:.3e} (python max |x| {float(fb[torch.isfinite(fb)].abs().max().item()) if bool(torch.isfinite(fb).any()) else float('nan'):.3e})"
                nf = int((~torch.isfinite(fa)).sum().item()), int((~torch.isfinite(fb)).sum().item())
                if nf != (0, 0):
                    out += f"; non-finite engine {nf[0]} python {nf[1]}"
            return out + "]"
    except Exception as exc:  # noqa: BLE001 -- an instrument on a failure path
        return f" [detail unreadable: {type(exc).__name__}: {exc}]"
    return ""


def host_take(views: List[torch.Tensor]) -> List[torch.Tensor]:
    """Host copies of the big row views (pageable: the copy synchronizes), never a device allocation of the state's size."""
    return [v.detach().to("cpu", copy=True) if v.device.type != "cpu" else v.detach().clone() for v in views]


def host_put(views: List[torch.Tensor], shadow: List[torch.Tensor]) -> None:
    for v, h in zip(views, shadow):
        v.copy_(h)


#: formhp-cxxfix2-1101: the largest graph-owned input (logits / context hidden) the self-test clones (bytes); a bigger one = no shadow
GRAPH_INPUT_MAX_BYTES = 256 << 20


def graph_inputs(logits_output: Any, hidden_attr: str) -> List[torch.Tensor]:
    """formhp-cxxfix2-1101: the tensors the stretch's accept / KV append READ that live in a CUDA-graph pool -- the target's logits and the
    context hidden states of the verify forward (live objects, not copies). The graph pool is shared: the chained draft forward of round
    N+1 (the stretch's last stage) writes intermediates onto memory the verify graph's outputs occupied, so after the Python stretch they
    hold the DRAFT graph's values, and an engine re-run of the accept on them reads garbage (formb230n: bonus 2 and first token
    0xFFFFFFFF in the boot, constant across boots -- a sampler on flat / junk logits; draft KV rows and GDN checksums differ too)."""
    out: List[torch.Tensor] = []
    for name in ("next_token_logits", hidden_attr):
        t = getattr(logits_output, name, None)
        if isinstance(t, torch.Tensor):
            if t.numel() * t.element_size() > GRAPH_INPUT_MAX_BYTES:
                raise RuntimeError(f"{name} is {t.numel() * t.element_size() >> 20} MiB: too big to shadow")
            out.append(t)
    return out


def graph_input_names(logits_output: Any, hidden_attr: str) -> List[str]:
    """The names of ``graph_inputs``' tensors, in its order (taken before the stretch: it releases the hidden attribute)."""
    return [n for n in ("next_token_logits", hidden_attr) if isinstance(getattr(logits_output, n, None), torch.Tensor)]


def own_bonus32(like: torch.Tensor) -> torch.Tensor:
    """formhp-cxxfix2-1101: the ring's int32 bonus slot -- the key's OWN buffer (contiguous, int32, ``like``'s shape), written by the
    recorded program from the round's bonus tokens. The worker's ``_bonus_id_bufs`` only exist after a GREEDY Triton accept ran: a
    sampling-only process (selector accept) has none (formb230n bs2: ``no int32 bonus slot buffer`` killed every bs2 key), and
    after one greedy round the slot holds that round's value, not this one's."""
    return torch.empty(tuple(like.reshape(-1).shape), dtype=torch.int32, device=like.device)


def _h58_tail(w: Any, name: str) -> None:
    """M1'a (forward-paketplan-v4-1103, review v3 K-1): the DECODE-HOST-SPLIT boundary ``name`` of the worker's round feed
    (``DflashRoundSplit.cxx_tail_begin`` / ``cxx_tail_end``): DEXT_BEGIN/END around the engine command on the forward stream,
    the round tagged ``cxx``. An instrument: never raises into the round."""
    try:
        getattr(w._h58_round, name)()
    except Exception:  # noqa: BLE001 -- an instrument never stops a round
        pass


class CxxTail:
    """The stage of one DFLASH worker (the Form B solo host)."""

    def __init__(self, worker, rank: int = 0):
        self.w = worker
        self.rank = int(rank)
        self.entries: Dict[tuple, Entry] = {}
        self.engine: Optional[rl.Engine] = None
        self.ring: Optional[ResultRing] = None
        self._stream_handle: Optional[int] = None
        self._next_pid = 0
        self.warmup = int(float(rl._env("FLLIPER_FORMHP_CXXLOOP_WARMUP", "4")))
        self.every = int(float(rl._env("FLLIPER_FORMHP_CXXLOOP_EVERY", "1024")))
        self.counts: Dict[str, int] = {}
        self.engine_rounds = 0
        self.python_rounds = 0
        self.python_warm = 0   # formhp-pyshare-1109: of python_rounds, the rounds of a batch that carries a CXXWARM rid (boot phases, by design)
        self._host_us: List[float] = []
        self._decisions = 0
        self.disabled: Optional[str] = None
        self.record_failures = 0
        self._wait_n, self._wait_t0, self._wait_by, self._wait_alarm_t = 0, None, {}, None  # review 46: self-test starvation streak
        self.wait_alarms = 0
        self.pool_mib = 0.0  # measured device memory of all recordings (booked: formhp_plan.cxxloop_record_booked_mib)
        self.last_pool_line = ""
        self._named: set = set()
        #: cxx-dauerschleife-1105 S2b (3): the key of the LAST round when it ran on the engine (None: that round was Python), and the
        #: FutureMap its publish wrote -- a RUN is offered only right behind an engine round of the same key (formhp_df_run.offer)
        self.last_engine_key: Optional[tuple] = None
        self.last_fm: Any = None
        self._x_ms: Dict[str, List[float]] = {}
        self._free_pids: List[int] = []
        self.selacc_switches = 0
        self.dflash_mask_rounds = 0
        self._round_kind = "idle"
        self._py_tail_ms = 0.0
        self.locked = 0

    # ---- bookkeeping ----------------------------------------------------------------------------------------------------------
    def _no(self, why: str) -> None:
        e = getattr(self, "_cur_e", None)
        if e is not None:
            e.last_why = str(why)
        self._fe_count(why)
        self.counts[why] = self.counts.get(why, 0) + 1
        self.python_rounds += 1
        c = getattr(self, "_cur_c", None)
        warm = _ctx_is_warm(c)   # formhp-pyshare-1109: a CXXWARM boot round is no live Python round
        if warm:
            self.python_warm += 1
        batch = getattr(c, "batch", None)
        _pyr.note(why, batch)   # nemochonk-1224: the round counts for each of its requests; their last line says how many and why
        python_round_defect(why, self.rank, warm=warm, what=lambda: _pyr.what(why, batch, self.w, self._round_grammar(c)))
        self._tick()

    def _fe_count(self, why: str) -> None:
        _fe_count(why)

    @staticmethod
    def _round_grammar(c: Any) -> Any:
        """The grammar object of the round's mask, for the line that names it."""
        return getattr(getattr(getattr(c, "fwd", None), "verify_input", None), "grammar", None)

    def _tick(self) -> None:
        self._decisions += 1
        if self.every > 0 and self._decisions % self.every == 0 and self.rank == 0:
            try:
                self.line()
            except Exception:  # noqa: BLE001
                pass

    def line(self) -> None:
        hu = sorted(self._host_us)
        med = hu[len(hu) // 2] if hu else 0.0
        mx = hu[-1] if hu else 0.0
        st = self.engine.stats() if self.engine is not None else {}
        tr = self.engine.trace(0, 64) if self.engine is not None else []
        ew = sorted(int(t.wall_ns) / 1e3 for t in tr)
        xs = []
        for kind in ("armed", "test", "idle"):
            v = sorted(self._x_ms.get(kind, ()))
            xs.append(f"{kind}={v[len(v) // 2]:.3f}/{v[-1]:.1f}(n={len(v)})" if v else f"{kind}=-")
        self._x_ms = {}
        logger.info("%s rank=%d stage=tail x_cxx_ms %s locked=%d (S5: the stage's own host time per round by kind, p50/max; idle = a round of a "
                    "key that is neither armed nor in its self-test round -- must be ~0; test excludes the Python stretch itself)", MARK,
                    self.rank, " ".join(xs), self.locked)
        logger.info(
            "%s rank=%d stage=tail engine=%d python=%d python_warm=%d by=%s keys=%d armed=%d host_us=%.0f/%.0f engine_issue_us=%.0f "
            "graphs=%d native=%d stream_ops=%d errors=%d dflash_mask_rounds=%d (the round's post-verify stretch a_pred..x_chain as ONE C++ engine "
            "command: host_us = the scheduler thread's time for it incl. statics copy + bookkeeping, engine_issue_us = the engine's "
            "time to queue it; dflash_mask_rounds = of them with a grammar's masks on their logits; FLLIPER_FORMHP_CXXLOOP_TAIL=0 = Python)",
            MARK, self.rank, self.engine_rounds, self.python_rounds, self.python_warm,
            ",".join(f"{k}:{v}" for k, v in sorted(self.counts.items())) or "-",
            len(self.entries), sum(1 for e in self.entries.values() if e.state == "armed"), med, mx,
            ew[len(ew) // 2] if ew else 0.0, st.get("graphs", 0), st.get("native", 0), st.get("stream_ops", 0), st.get("errors", 0), self.dflash_mask_rounds,
        )
        self._host_us = []
        self.counts = {}

    def _name_once(self, tag: str, msg: str, *args, level=logging.WARNING) -> None:
        if tag in self._named:
            return
        self._named.add(tag)
        logger.log(level, msg, *args)

    # ---- the engine --------------------------------------------------------------------------------------------------------
    def _ensure_engine(self) -> bool:
        if self.disabled is not None:
            return False
        cur = torch.cuda.current_stream()
        h = int(cur.cuda_stream)
        if self.engine is not None:
            return h == self._stream_handle
        try:
            drv = rl.CudaDriver(cur.device, cur)
            drv.order_event = None  # the engine queues on the forward stream itself: Python's queued work is already ahead of it
            self.engine = rl.Engine(drv, ring=RING)
            self.ring = ResultRing(int(self.w.block_size), RING)
            self.engine.status_ring(self.ring)  # formhp-statusseite-1109: the page's accept counts (setup only)
            self._stream_handle = h
            rr.note_replay_stream(cur, "forward")  # formhp-cxxwriteguard-v2-1102: a retired buffer is fenced on the stream the engine replays on
            logger.info("%s stage=tail engine up: stream=%#x ring=%d slots x %d B (mapped pinned), lib=%s", MARK, h, RING,
                        self.ring.slot_bytes, getattr(rl.lib(), "_name", "?"))
            return True
        except Exception as exc:  # noqa: BLE001 -- the Python stretch stays
            self.disabled = f"engine setup failed: {exc!r}"
            logger.warning("%s stage=tail OFF for this process: %s", MARK, self.disabled)
            return False

    # ---- eligibility ------------------------------------------------------------------------------------------------------
    # ---- nemochonk-1224 (FORMHP-PENALTY, formhp_penalties): a round of requests with penalties, for both drafters ----------------------
    # Its accept applies them from tables at fixed addresses and counts what it took into them; the seats are a static of every key. A key of its own: a round without any records and runs nothing of it.
    @staticmethod
    def _penalty_tag(c: Any) -> Tuple[Optional[str], str]:
        """The key's part ("" = nothing the card counts), or (None, why the round stays in Python): a shape the kernels do not take."""
        pen = getattr(getattr(c, "sampling_info", None), "penalties", None)
        if pen is None:
            return "", ""
        why = pen.unfit(getattr(c.logits_output, "next_token_logits", None), c.draft_tokens)
        return (None, f"penalty_{why}") if why else (_penalties_mod.TAG, "")

    @staticmethod
    def _penalty_views(c: Any) -> List[torch.Tensor]:
        """The counts of the round's seats: the accept adds to them, so they are state like the GDN rows -- put back in front of the engine's run, compared behind it."""
        pen = getattr(getattr(c, "sampling_info", None), "penalties", None)
        return pen.pool.views(pen.seats) if pen is not None else []

    @staticmethod
    def _penalty_tables(c: Any) -> List[Tuple[str, torch.Tensor]]:
        """The tables whose addresses the recording holds."""
        pen = getattr(getattr(c, "sampling_info", None), "penalties", None)
        return [(f"penalties.{n}", t) for n, t in pen.pool.tables()] if pen is not None else []

    def _key(self, c: RoundCtx) -> Tuple[Optional[tuple], str]:
        w = self.w
        b = c.batch
        bs = int(c.bs)
        from flliper.srt.speculative.dflash_worker_v2 import _is_all_greedy, _rt_mamba_interval

        if bs < 1 or bs > MAX_BS:
            return None, "bs"
        if getattr(w, "_solo_is_shadow", False):
            return None, "shadow"
        if not w.__dict__.get("_accept_tail_mode", False):
            return None, "no_accept_tail"
        samp = None
        if not _is_all_greedy(c.sampling_info) or getattr(w, "_selector_sample", None) is not None:
            samp, why = self._sampling_key(c)
            if samp is None:
                return None, why
        ptag, why = self._penalty_tag(c)
        if ptag is None:
            return None, why
        if getattr(b, "has_grammar", False) or c.grammar_vocab_mask is not None:
            gwhy = dflash_grammar_gate(c.grammar_vocab_mask, getattr(c.logits_output, "next_token_logits", None))
            if gwhy:
                return None, gwhy
        if getattr(b, "return_logprob", False):
            return None, "logprob"
        if getattr(b, "return_hidden_states", False):
            return None, "hidden"
        if c.vocab_target_predict is not None:
            return None, "vocab_argmax"
        # formhp-cxxloop-1029 (U4b): a narrowed adaptive-K window is its own key (its accept reads the device row mask and resets it:
        # device ops the recording takes; the widths themselves are device data of the round, never baked)
        narrow = c.ak_widths is not None
        st = w.__dict__.get("_draft_chain")
        if st is None or getattr(st, "mode", "off") != "armed":
            return None, "chain_not_armed"
        if c.seq_lens_cpu_ready is None:
            return None, "deferred"
        m = getattr(w, "_solo_pool_mapper", None)
        if m is None or not getattr(m, "sync_free", False):
            return None, "mapper"
        if c.logits_output is None or c.logits_output.next_token_logits is None:
            return None, "no_logits"
        track = getattr(b, "mamba_track_indices", None) is not None
        key = (bs, track, int(_rt_mamba_interval(b)), narrow, samp)
        return ((*key, ptag.lstrip("/")) if ptag else key), ""

    def _sampling_key(self, c: RoundCtx) -> Tuple[Optional[tuple], str]:
        """formhp-cxxloop-1029 (U4b): a sampling round is recordable when every random draw of the stretch comes from the device
        counter word (FORMHP-ROUND-RNG: the accept's two blocks, the chained draft's in-graph selector draw) and the accept is the
        DFlash2 selector accept in its segment graph. Returns (the host values the recorded program is specific to, "") or
        (None, reason)."""
        w = self.w
        si = c.sampling_info
        dev = c.batch.seq_lens.device
        if rrng.active(dev) is None:
            return None, "sampling_rng_off"
        if getattr(w, "_selector_sample", None) is None:
            return None, "sampling_plain"  # the non-selector chain accept: not recorded (no Form B round takes it)
        ds = getattr(w, "_draft_sampler", None)
        if ds is None or getattr(ds, "rng", None) is None:
            return None, "sampling_draft_rng"
        seg = w.__dict__.get("_selacc_seg")
        if seg is None or not seg.on:
            return None, "sampling_selacc_off"
        di = c.draft_input
        from flliper.srt.speculative.dflash_worker_v2 import _is_all_greedy

        if _is_all_greedy(si):
            # Q1 S8: a greedy batch carrying a selector sample (a sampling -> greedy transition round) is no sampling key
            return None, "sampling_transition"
        from flliper.srt.speculative.dflash_worker_v2 import _selacc_family_on

        if _selacc_family_on() and all(isinstance(getattr(si, a, None), torch.Tensor) for a in ("temperatures", "top_ks", "top_ps", "min_ps")):
            # §15 (sampling as data, design (b)): ONE sampling key per bs -- the flags / top-k shape are a variant of the selector-accept
            # family, whose launch the armed round switches per batch (``switch_selacc``)
            return ("selacc",), ""
        return (bool(getattr(si, "need_top_k_sampling", False)), bool(getattr(si, "need_top_p_sampling", False)),
                bool(getattr(si, "need_min_p_sampling", False)), getattr(di, "max_top_k", None),
                getattr(di, "uniform_top_k_value", None)), ""

    def _statics_for(self, e: Entry, c: RoundCtx) -> List[Tuple[Any, str, Optional[torch.Tensor]]]:
        """(owner, attr, live tensor) of every per-round tensor the stretch reads from the batch / sampling info; the two locals
        (prefix_lens, seq_lens_pre_verify) go as owner None."""
        b = c.batch
        si = c.sampling_info
        items: List[Tuple[Any, str, Optional[torch.Tensor]]] = [
            (None, "prefix_lens", c.prefix_lens),
            (None, "seq_lens_pre_verify", c.seq_lens_pre_verify),
            (b, "req_pool_indices", b.req_pool_indices),
            (b, "seq_lens", b.seq_lens),
        ]
        if getattr(b, "mamba_track_indices", None) is not None:
            items.append((b, "mamba_track_indices", b.mamba_track_indices))
        if si is not None:
            for a in ("temperatures", "top_ks", "top_ps", "min_ps"):
                t = getattr(si, a, None)
                if isinstance(t, torch.Tensor) and t.is_cuda:
                    items.append((si, a, t))
        return items

    # ---- one round ----------------------------------------------------------------------------------------------------------
    def round(self, c: RoundCtx, py_tail: Callable[..., tuple]) -> Optional[tuple]:
        """None = the caller runs ``py_tail`` itself; else (out_tokens, commit_lens, new_seq_lens, next_draft_input). S5: the stage's own
        host time per round, by kind (``x_cxx_ms`` armed / test / idle -- idle = a round of a key that is not armed and not in its self-test
        round: it must cost ~0)."""
        t0 = _perf()
        self._round_kind = "idle"
        self._py_tail_ms = 0.0
        self._cur_c = c   # formhp-pyshare-1109: one store; ``_no`` reads the batch's rids only when a Python round is named
        try:
            return self._round(c, py_tail)
        finally:
            self._cur_c = None
            dt = (_perf() - t0) * 1e3
            kind = self._round_kind
            if kind == "test":
                dt -= float(getattr(self, "_py_tail_ms", 0.0))  # the Python stretch itself is the round's work, not the stage's
            self._x_ms.setdefault(kind, []).append(max(0.0, dt))
            if len(self._x_ms[kind]) > 4096:
                del self._x_ms[kind][:2048]
            _fe_observe_x(kind, dt)

    def _lock(self, e: Entry, why: str) -> None:
        """S5: the key's learning budget is spent -- it stays on the Python stretch, its rounds pay nothing of the stage (no warm-up count, no
        gate check, no recording, no self-test). One DEFECT line per key."""
        e.state, e.dead = "dead", f"locked: {why}"
        self._drop_program(e)
        self.locked += 1
        logger.error("%s DEFECT key_locked stage=tail key=%s by=%s (tests=%d/%d defers=%d/%d waits=%d/%d): the key stays on the Python "
                     "stretch; no further warm-up / recording / self-test in this process", MARK, _key_str(e.key), why, e.tests,
                     MAX_TESTS_PER_KEY, e.defers, MAX_DEFERS_PER_KEY, e.waits, MAX_WAITS_PER_KEY)
        self._no("key_locked")

    def _round(self, c: RoundCtx, py_tail: Callable[..., tuple]) -> Optional[tuple]:
        self.last_engine_key = None
        self._cur_e = None
        if self.disabled is not None:
            self._no("disabled")
            return None
        key, why = self._key(c)
        if key is None:
            self._no(why)
            return None
        e = self.entries.get(key)
        if e is None:
            e = self.entries[key] = Entry(key)
        self._cur_e = e
        if e.state == "dead":
            self._no("dead")
            return None
        if e.state == "warm":
            e.seen += 1
            if e.seen <= self.warmup:
                self._no("warmup")
                return None
            if e.tests >= MAX_TESTS_PER_KEY:
                self._lock(e, f"{e.tests} self-test rounds without arming (MAX_TESTS_PER_KEY, FLLIPER_FORMHP_CXXLOOP_MAX_TESTS)")
                return None
            if e.defers >= MAX_DEFERS_PER_KEY:
                self._lock(e, f"{e.defers} deferred recordings (FLLIPER_FORMHP_CXXLOOP_MAX_DEFERS)")
                return None
            why = self._launch_gates(c) or self._record_gate()
            if why:
                # formhp-cxxfix2-1101: the chained draft would not launch on this round -> nothing to record; the key stays warm and the
                # next round whose gates are open takes the self-test (no key dies for a closed gate) -- S5: at most MAX_WAITS_PER_KEY rounds
                # chain_gate (a row shorter than the draft window: the lengths only grow) costs one host test and passes by itself; every
                # other closed gate counts towards the key's wait budget
                e.waits += 0 if why == "chain_gate" else 1
                if e.waits > MAX_WAITS_PER_KEY:
                    self._lock(e, f"{e.waits - 1} rounds past its warm-up with a closed gate (last: {why}; FLLIPER_FORMHP_CXXLOOP_MAX_WAITS)")
                    return None
                self._no(f"selftest_wait_{why}")
                self._note_wait(why)
                return None
            if not self._ensure_engine():
                self._no("engine")
                return None
            self._wait_reset()
            e.tests += 1
            self._round_kind = "test"
            return self._selftest(e, c, py_tail)
        # armed
        self._round_kind = "armed"
        return self._engine_round(e, c)

    def _grammar_gate(self, has_grammar: bool, mask: Any, grammar: Any, logits: Any) -> str:
        """nemochonk-1219 (G2): '' or the reason a round keeps the Python stretch for its grammar (see GrammarMask.gate)."""
        return GRAMMAR.gate(bool(has_grammar), mask, grammar, logits)

    def _copy_statics(self, e: Entry, items, srcs: Optional[List[Any]] = None, written: bool = False) -> None:
        """The round's inputs into the key's statics (one ``_foreach_copy_``). ``srcs`` = the tensors to copy from when they are not the
        items' own (the self-test's clones from before the Python run). nemochonk-1219 (G2): the mask static is written only when it has
        to be -- a request's mask is copied (the static is dirty from then on), the ones are written back ONCE after that, a clean static
        is not touched. ``written`` = a record / check copy: whatever lands in the mask static, the next armed round settles it."""
        dst: List[torch.Tensor] = []
        src: List[torch.Tensor] = []
        if srcs is None:
            srcs = [t for (_o, _a, t) in items]
        for (_o, a, t), s, x in zip(items, e.statics, srcs):
            if t is None or s is None or x is None:
                continue
            if a == GRAMMAR_ATTR and not written:
                if GRAMMAR.is_ones(t):
                    if not e.gmask_dirty:
                        continue
                    e.gmask_dirty = False
                    GRAMMAR.ones_writes += 1
                else:
                    e.gmask_dirty = True
                    GRAMMAR.mask_rounds += 1
            elif a == GRAMMAR_ATTR:
                e.gmask_dirty = True
            dst.append(s)
            src.append(x)
        if dst:
            torch._foreach_copy_(dst, src)

    def _live_ok(self, e: Entry, c: RoundCtx, items) -> bool:
        if len(items) != len(e.statics):
            return False
        for (_o, _a, t), s in zip(items, e.statics):
            if t is None or s is None:
                if (t is None) != (s is None):
                    return False
                continue
            if t.shape != s.shape or t.dtype != s.dtype or t.device != s.device:
                return False
        return True

    def _fingerprint(self, c: RoundCtx) -> Tuple[int, ...]:
        """The data pointers of every persistent buffer the recorded stretch reads or writes: a pool re-allocated / re-pointed
        (KV elastic, a regrown workspace, a recaptured verify graph) makes the recording stale -> the key records again."""
        w = self.w
        ptrs: List[int] = []
        names: List[str] = []
        _cur = ["?"]

        def add(t: Any) -> None:
            ptrs.append(int(t.data_ptr()) if isinstance(t, torch.Tensor) else 0)
            names.append(_cur[0])

        for n, t in self._penalty_tables(c):
            _cur[0] = n
            add(t)
        lo = c.logits_output
        _cur[0] = "logits.next_token_logits"
        add(getattr(lo, "next_token_logits", None))
        _cur[0] = "logits.context_hidden"
        add(getattr(lo, self._ctx_hidden_attr(), None))
        m = w._solo_pool_mapper
        for n in ("map", "_free", "_slot_global", "_slot_tail", "_slot_epoch", "_counters"):
            _cur[0] = "mapper." + n
            add(getattr(m, n, None))
        _cur[0] = "target.req_to_token"
        add(w.model_runner.req_to_token_pool.req_to_token)
        _cur[0] = "draft.req_to_token"
        add(w.draft_model_runner.req_to_token_pool.req_to_token)
        pool = getattr(w.draft_model_runner, "token_to_kv_pool", None)
        for n in ("k_buffer", "v_buffer"):
            b = getattr(pool, n, None)
            _cur[0] = f"draft_kv.{n}[0]"
            add(b[0] if isinstance(b, (list, tuple)) and b else b)
            _cur[0] = f"draft_kv.{n}[-1]"
            add(b[-1] if isinstance(b, (list, tuple)) and b else None)
        fm = getattr(getattr(c.on_publish, "func", None), "__self__", None)
        _cur[0] = "futuremap.new_seq_lens_buf"
        add(getattr(fm, "new_seq_lens_buf", None))
        _cur[0] = "futuremap.output_tokens_buf"
        add(getattr(fm, "output_tokens_buf", None))
        hl = _hybrid_linear(w.target_worker.model_runner.attn_backend)
        _cur[0] = "mamba"
        if hl is not None:
            try:
                mc = hl.linear_attn_backend.req_to_token_pool.get_speculative_mamba2_params_all_layers()
                add(getattr(mc, "temporal", None))
                conv = getattr(mc, "conv", None)
                add(conv[0] if isinstance(conv, (list, tuple)) and conv else conv)
                md = getattr(hl.linear_attn_backend, "forward_metadata", None)
                add(getattr(md, "mamba_cache_indices", None))
            except Exception:  # noqa: BLE001 -- a pool without these: nothing to compare
                ptrs.append(-1)
                names.append("mamba")
        _cur[0] = "worker.round_buffers"
        add(getattr(w, "_draft_block_tokens_buf", None))
        add(getattr(w, "_draft_verify_out_cache_loc_buf", None))
        add(getattr(w, "_draft_probs_buf", None))  # U4b: the selector accept's dense q (grows with bs)
        # formhp-stablebuf-1101 (review): every re-allocatable round buffer of the worker -- the fused accept slots (accept_len |
        # commit | bonus | nsl | out_tokens), the per-tensor slot lists, the draft block ids, the solo hidden-state buffer: a re-allocation
        # (batch outgrew the capacity) re-records the key instead of launching a program that still writes / reads the old addresses
        for n in ("_accept_bonus_flats", "_bonus_id_bufs", "_out_tokens_bufs", "_commit_lens_bufs", "_new_seq_lens_bufs"):
            v = getattr(w, n, None)
            for t in (v if isinstance(v, (list, tuple)) else [v]):
                add(t)
        add(getattr(w, "_draft_block_ids_buf", None))
        add(getattr(w, "_solo_hs_buf", None))
        # formhp-recpool-1102: the rest of the two re-allocation groups (``_ensure_draft_block_buffers`` moves positions / block end together with the
        # ids, ``_alloc_fused_accept_bonus_buffers`` the accept-tail views and targets together with the flats): each group already had a member in the
        # fingerprint, so a move changed it -- named here so a future split of a group cannot leave one behind
        add(getattr(w, "_draft_block_positions_buf", None))
        add(getattr(w, "_draft_block_end_buf", None))
        add(getattr(w, "_accept_tail_targets", None))
        for pair in (getattr(w, "_accept_tail_mamba_bufs", None) or ()):
            for t in (pair if isinstance(pair, (list, tuple)) else [pair]):
                add(t)
        # formhp-cxxwriteguard-1102 (formb230ai 20:57:4x: MMU fault in _fused_norm_rope_kernel_stacked writing k_out -- the fused KV helper's
        # workspace, re-allocated by a 923-row prefill after the recordings): the buffers the recorded draft-KV append WRITES (the
        # helper's workspaces) and reads (its cos/sin cache), plus the re-allocation generation every growable buffer reports
        # (formhp_round_record.note_realloc) -- a move anywhere re-records every key, named in the FORMHP-CXXLOOP REARM line
        h = getattr(w, "_fused_kv_helper", None)
        for n in ("_proj_workspace", "_k_workspace", "_v_workspace"):
            _cur[0] = "fused_kv_helper." + n
            add(getattr(h, n, None) if h is not None else None)
        _cur[0] = "fused_kv_helper.rotary_emb.cos_sin_cache"
        add(getattr(getattr(h, "rotary_emb", None), "cos_sin_cache", None) if h is not None else None)
        ptrs.append(int(rr.realloc_generation()))
        names.append("realloc_generation")
        self._fp_names = names
        return tuple(ptrs)

    def _launch_gates(self, c: RoundCtx) -> str:
        """The per-round gates a round must pass for its chained draft to LAUNCH (and for the stretch's two translates to fit): the draft chain's
        structure, ``gate_launch`` on the round's exact host lengths, the mapper's owner stream and free bound. Shared by the armed rounds and --
        formhp-cxxfix2-1101 (formb230o, bs2 narrow: ``the recording planned no draft wrapper``) -- by the self-test: a round whose chain
        does not launch records a stretch WITHOUT its draft forward, and that key died (and took the stage with it) for a gate that was
        merely closed on that round. Returns the reason or ''."""
        w = self.w
        from flliper.srt.speculative import dflash_draft_chain as _dc

        why = w._draft_chain_struct(c.batch, c.seq_lens_cpu_ready)
        if why is not None:
            return "chain_struct"
        block = int(w.block_size)
        _ld = getattr(w, "_draft_len_data", None)
        g = _dc.gate_launch(seq_lens_exact=c.batch.seq_lens_cpu, nxt_kv_lens=c.draft_input.nxt_kv_lens_cpu, bs=int(c.bs), block=block,
                            window=w.draft_window_size, len_data=bool(_ld()) if callable(_ld) else False,
                            real_bs=_dc.real_bs(c.batch, int(c.bs)))  # formhp-roundpad2-1110: a padded round's gates count the real rows
        if g is not None:
            return "chain_gate"
        m = w._solo_pool_mapper
        if not m._on_owner_stream() or getattr(m, "_in_exact", True):
            return "mapper_stream"
        need = 2 * int(c.bs) * block
        if need > m._host_free_lb:
            m._poll_snapshot()
            if need > m._host_free_lb:
                return "mapper_bound"
        return ""

    @staticmethod
    def _record_gate() -> str:
        """formhp-cxxtailon-1102: a self-test round must be one whose chained draft plans from HOST lengths -- the recording keeps that plan by
        its signature (flashinfer_backend._cxx_record_plan_copies). Beside a PDCONC side read the draft plans from the device indptrs
        (formhp-drafthostplan-side-1102, ``_draft_host_plan`` returns None) and has no signature: 230z7 every recording died on
        ``RecordUnsupported: draft plan: the wrapper's last plan has no host signature`` and each counted as a failure. Such a round now
        waits (key warm, counted ``selftest_wait_side_read``); a side read that starts during the round still meets ``RecordDeferred``."""
        import sys as _sys

        fb = _sys.modules.get("flliper.srt.layers.attention.flashinfer_backend")  # loaded in every server; a unit context has nothing to wait for
        guard = getattr(fb, "_side_read_guard", None) if fb is not None else None
        if guard is None:
            return ""
        snap_on = getattr(fb, "_draft_plan_snapshot_on", None)
        if snap_on is not None and snap_on():
            # review 46 (SHOULD D): with the draft plan's device-indptr read-back (flashinfer_backend._draft_plan_host_snapshot) every round's
            # draft plan carries a signature, side read or not -- no round waits for it, the self-test cannot starve behind side reads
            return ""
        try:
            return "side_read" if guard() else ""
        except Exception:  # noqa: BLE001
            return ""

    def _gates(self, e: Entry, c: RoundCtx) -> str:
        w = self.w
        fp = self._fingerprint(c)
        if fp != e.fingerprint:
            # formhp-cxxwriteguard-1102: which buffer moved, named (the key does not launch the stale program again; it records again)
            names = list(getattr(self, "_fp_names", []) or [])
            old = tuple(e.fingerprint or ())
            moved = [names[i] if i < len(names) else f"#{i}" for i in range(max(len(fp), len(old)))
                     if (fp[i] if i < len(fp) else None) != (old[i] if i < len(old) else None)]
            self._name_once(f"rearm:{_key_str(e.key)}:{','.join(moved[:4])}",
                            "%s REARM stage=tail key=%s: the recording is stale -- moved since it was made: %s -> the key records again "
                            "(formhp-cxxwriteguard-1102)", MARK, _key_str(e.key), ",".join(moved[:8]) or "-", level=logging.WARNING)
            e.state, e.seen = "warm", 0  # a re-pointed buffer: record this key again (same program id) after its warm-up
            return "fingerprint"
        why = self._launch_gates(c)
        if why:
            return why
        for wr, sig in e.rec.plan_sigs:
            if getattr(wr, "_formhp_plan_sig", None) != sig:
                return "plan_sig"
        for look, g in getattr(e.rec, "nested_owners", ()):
            try:
                cur = look()
            except Exception:  # noqa: BLE001
                cur = None
            if cur is not g:
                self._drop_program(e)
                e.state, e.seen = "warm", 0  # Q1 S5: the owner recaptured a nested graph: record this key again
                return "nested_graph"
        why = self.switch_selacc(e, getattr(c, "sampling_info", None), getattr(c, "draft_input", None), reinstall=True)
        if why:
            return why
        if int(torch.cuda.current_stream().cuda_stream) != self._stream_handle:
            return "stream"
        return ""

    def switch_selacc(self, e: Entry, sampling_info: Any, draft_input: Any, reinstall: bool = False) -> str:
        """§15 (sampling as data, design (b)): point every switchable launch of the key's program (the selector-accept family) at the
        graph of THIS batch's variant (flags, top-k shape, filter order). '' = done; ``selacc_capture`` = the variant has no graph yet (the
        Python round warms + captures it: a few ms, named by FORMHP-SEGGRAPH ``new variant``); ``reinstall``: the engine program of the key
        is set again when a launch changed (the tail command; a RUN builds its body from the patched ops)."""
        sw = getattr(getattr(e, "rec", None), "switches", None)
        if not sw:
            return ""
        from flliper.srt.speculative.dflash_worker_v2 import selacc_variant

        var = selacc_variant(sampling_info, draft_input)
        changed = False
        for op, (seg, fam, _rec_var) in sw:
            g = seg.variant_graph(fam, var)
            if g is None:
                return "selacc_capture"
            ex = int(rr.graph_exec(getattr(g, "_g", g)))
            if int(op.a) != ex:
                op.a = ex
                if e.program is not None and not any(k is g for k in e.program.keep):
                    # review M1 (06.11.): once per variant graph -- the keep list grew by one per switch and every RUN install copies it
                    e.program.keep.append(g)
                changed = True
        if changed:
            self.selacc_switches += 1
            if reinstall and e.program is not None and e.pid >= 0 and self.engine is not None:
                self.engine.set_program(e.pid, e.program)
        return ""

    def _engine_round(self, e: Entry, c: RoundCtx) -> Optional[tuple]:
        w = self.w
        items = self._statics_for(e, c)
        if not self._live_ok(e, c, items):
            self._no("statics_shape")
            return None
        # formhp-cxxwriteguard-v21-1102 (review 75b a): the engine launches on its own thread -- from the fingerprint gate until run_command
        # returned (its last launch enqueued) a re-allocation on another thread parks its old buffer unfenced; the close fences it and reaps
        rr.engine_window_open()
        try:
            why = self._gates(e, c)
            if why:
                self._no(why)
                return None
            # M1'a (review A): DEXT_BEGIN before the command's first op -- the stretch from the verify end to here is the
            # round's PRE (the gates run on the host, the card idles); gpu_cxx_idle counts it. No-op with the split off.
            _h58_tail(w, "cxx_tail_begin")
            t0 = time.perf_counter()
            m = w._solo_pool_mapper
            bs = int(c.bs)
            block = int(w.block_size)
            self._copy_statics(e, items)   # (G2: the mask static only when it has to be written)
            m._drain_pending()
            epoch = int(m._epoch)
            r = self.engine.run_command(e.pid, epoch, timeout_s=60.0)
        finally:
            rr.engine_window_close()
        if r.status != rl.DONE:
            # an engine error after ops were queued: the stream state is unknown -> loud, and the stage is off for the process
            msg = self.engine.describe_error(r)
            self.disabled = f"engine round failed: {msg}"
            logger.error("%s stage=tail ENGINE ERROR (stage off for the process): %s", MARK, msg)
            raise RuntimeError(f"{MARK} engine tail round failed: {msg}")
        _h58_tail(w, "cxx_tail_end")  # M1'a: DEXT_END behind the command's last queued op
        # the stretch's host bookkeeping, exactly as the Python stretch does it
        m._epoch = epoch + 1  # the chained draft's begin_round
        n = 2 * bs * block  # x_kv translate + draft translate (n_max = bs * block each)
        m._alloc_ub_total += n
        m._host_free_lb -= n
        m._poll_snapshot()
        fm = getattr(c.on_publish, "func", None)
        fm_obj = getattr(fm, "__self__", None)
        if fm_obj is not None and hasattr(fm_obj, "_publish_fresh"):
            fm_obj._publish_fresh = True
        out_tokens, commit, nsl, bonus32, bonus64, nsl64 = e.outs
        from flliper.srt.speculative.draft_worker_common import make_draft_input_v2

        # formhp-cxxloop-1029 (U4b): the rest of the stretch's host effects -- the adaptive-K accept leaves the row mask's flags
        # down (its fill is in the program), the chained draft leaves the selector sample of the next accept (None on greedy),
        # attributes that point at events the engine records (WAR barrier) point there again
        ak = self._ak()
        if ak is not None:
            ak.arm.armed = False
            ak.narrowed = False
        w._selector_sample = e.selector_after
        if e.rec is not None:
            e.rec.apply_host_sets()
        next_draft_input = make_draft_input_v2(bonus_tokens=bonus64, new_seq_lens=nsl64)
        self._chain_token(c, next_draft_input, e)
        w._release_target_context_hidden(c.logits_output)
        ring = self.ring
        out = (ring.tokens(epoch, bs), ring.commit(epoch, bs), nsl, next_draft_input)
        self.engine_rounds += 1
        self.dflash_mask_rounds += int(c.grammar_vocab_mask is not None)
        _pyshare.note_engine_tail_round()   # formhp-pyshare-1109: a round whose stretch ran on the engine (the share's denominator)
        self.last_engine_key = e.key
        self.last_fm = fm_obj
        self._host_us.append((time.perf_counter() - t0) * 1e6)
        _fe_engine(self._host_us[-1] / 1e3)
        self._tick()
        return out

    def _chain_token(self, c: RoundCtx, next_draft_input, e: Optional[Entry] = None) -> None:
        w = self.w
        from flliper.srt.speculative import dflash_draft_chain as _dc

        st = w.__dict__.get("_draft_chain")
        tok = _dc.ChainToken(fwd_seq=int(w._fwd_seq), bs=_dc.real_bs(c.batch, int(c.bs)), rows=_dc.batch_rows(c.batch.reqs),
                             future_slots=_dc.real_slots(c.batch), selector_sample=w._selector_sample, prep=None,
                             prot=_dc.batch_prot(c.batch.reqs), outs_of=e)  # formhp-dchain-remap-1103: gate 5 for the engine's chain too
        next_draft_input.formhp_chain_mark = tok
        st.pending = tok
        st.launched += 1

    # ---- recording + self-test ----------------------------------------------------------------------------------------------
    def _ak(self) -> Any:
        rt = self.w.__dict__.get("_formhp_adaptive_k_rt", None)
        return rt or None

    def _sweep_objects(self, c: RoundCtx) -> List[Tuple[str, Any]]:
        """The objects whose small persistent device tensors the self-test snapshots before the Python run, puts back before the engine run
        and compares after it (``collect_small``: one level into attributes / lists / dicts, never into another object).

        formhp-cxxtailon-1102 (NF 26a8d41081, boot_..._1102_145213: EVERY ``/narrow/`` key failed with
        ``engine != python: out_tokens ... commit: python=[2, 2, 2] engine=[3, 3, 4]`` -- the engine accepted MORE, every time): a narrowed
        adaptive-K window lives in the row masks of ``AdaptiveKRuntime.arm`` (formhp_verify_rowmask.RowMaskArm.masks). The accept reads them
        (``widths_tensor`` / ``accept_candidates``) and ``after_accept`` resets them to all ones. ``arm`` is an OBJECT attribute of the runtime,
        so the sweep of ``adaptive_k`` never reached the masks: the Python run left them all ones, the put-back did not restore the narrowed
        window, and the engine's re-run accepted over the full block. The arm is swept on its own now (its host ring is pinned CPU memory and
        stays out by device type; its host flags ``armed`` / ``narrowed`` are in ``_host_state``)."""
        w = self.w
        ak = self._ak()
        fm = getattr(getattr(c.on_publish, "func", None), "__self__", None)
        return [("worker", w), ("mapper", w._solo_pool_mapper), ("futuremap", fm), ("adaptive_k", ak),
                ("adaptive_k.arm", getattr(ak, "arm", None) if ak is not None else None),
                ("draft_input", getattr(c, "draft_input", None)),
                ("verify", {"draft_tokens": getattr(c, "draft_tokens", None)})]

    def _host_state(self) -> Dict[str, Any]:
        w = self.w
        m = w._solo_pool_mapper
        st = w.__dict__.get("_draft_chain")
        ak = self._ak()
        return {
            "slot": w._accept_bonus_buffer_slot,
            "last_flat": w.__dict__.get("_accept_bonus_last_flat"),
            "last_slot": w.__dict__.get("_accept_tail_last_slot"),
            "epoch": m._epoch,
            "alloc_ub": m._alloc_ub_total,
            "free_lb": m._host_free_lb,
            "pending": st.pending if st is not None else None,
            "launched": st.launched if st is not None else None,
            "selector": w._selector_sample,
            # formhp-cxxloop-1029 (U4b): the adaptive-K row mask's host flags (a narrowed round's accept resets them)
            "ak": (ak.arm.armed, ak.narrowed) if ak is not None else None,
        }

    def _ctx_hidden_attr(self) -> str:
        return "cross_aux_hidden_states" if getattr(self.w, "_cross_dual_capture", False) else "hidden_states"

    def _restore(self, s: Dict[str, Any]) -> None:
        w = self.w
        m = w._solo_pool_mapper
        st = w.__dict__.get("_draft_chain")
        w._accept_bonus_buffer_slot = s["slot"]
        w.__dict__["_accept_bonus_last_flat"] = s["last_flat"]
        w.__dict__["_accept_tail_last_slot"] = s["last_slot"]
        m._epoch = s["epoch"]
        m._alloc_ub_total = s["alloc_ub"]
        m._host_free_lb = s["free_lb"]
        if st is not None:
            st.pending = s["pending"]
            st.launched = s["launched"]
        w._selector_sample = s["selector"]
        ak = self._ak()
        if ak is not None and s.get("ak") is not None:
            ak.arm.armed, ak.narrowed = s["ak"]

    def _probe_rows(self, c: RoundCtx, glocs: torch.Tensor) -> Tuple[List[int], List[int], List[str]]:
        """The state rows the stretch writes, as HOST-CHECKED indices (formb193b: the probe indexed the small draft KV pool with
        round N+1's GLOBAL slot ids -- the chained draft had already overwritten the buffer it read -- and the out-of-bounds
        gather killed the card). ``glocs``: round N's global verify slots, cloned BEFORE the stretch ran. Draft KV rows = their
        draft-slot translation through the mapper (a clamped, in-bounds gather of the map), slot 0 (the hole) and anything not
        below the pool's row count dropped on the host; mamba slots = the verify's cache slots + track slots, bounds-checked on
        the host. Never a device index that was not checked against the tensor it indexes."""
        w = self.w
        notes: List[str] = []
        kv_rows: List[int] = []
        try:
            m = w._solo_pool_mapper
            pool = w.draft_model_runner.token_to_kv_pool
            k0 = pool.k_buffer[0] if isinstance(pool.k_buffer, (list, tuple)) else pool.k_buffer
            n_rows = int(k0.shape[0])
            n_map = int(m.map.numel())
            g = glocs.reshape(-1).to(torch.int64)
            d = m.map[g.clamp(0, n_map - 1)].to(torch.int64).cpu().tolist()
            for gi, di in zip(g.cpu().tolist(), d):
                if 0 <= gi < n_map and 0 < di < n_rows and di not in kv_rows:
                    kv_rows.append(int(di))
        except Exception as exc:  # noqa: BLE001 -- named in the verdict line
            notes.append(f"kv rows n/a ({exc!r})")
        mamba, mnote = self._mamba_slots(c)
        if mnote:
            notes.append(mnote)
        return kv_rows, mamba, notes

    def _mamba_slots(self, c: RoundCtx) -> Tuple[List[int], str]:
        """The round's mamba slots (verify cache slots + track slots), bounds-checked on the host; ([], note) when unreadable. Known BEFORE
        the stretch runs (the batch's own indices)."""
        w = self.w
        mamba: List[int] = []
        try:
            hl = _hybrid_linear(w.target_worker.model_runner.attn_backend)
            if hl is None:
                raise RuntimeError("no HybridLinearAttnBackend under the target backend")
            caches = hl.linear_attn_backend.req_to_token_pool.get_speculative_mamba2_params_all_layers()
            n_slots = int(caches.temporal.shape[1])
            for s in _round_mamba_slots(hl, c.batch).cpu().tolist():
                if 0 <= int(s) < n_slots and int(s) not in mamba:
                    mamba.append(int(s))
        except Exception as exc:  # noqa: BLE001
            return [], f"mamba slots n/a ({exc!r})"
        return mamba, ""

    def _shadow_state_views(self, c: RoundCtx) -> List[torch.Tensor]:
        """Live row views of the persistent state the stretch reads or writes besides the draft K/V rows -- host-shadowed before the Python
        run, put back before the engine's re-run and after a failing one. Here: the round's GDN / conv / ReplaySSM rows of the target's
        speculative pool (a hook: a stage whose target keeps no such pool names its own state). Raises when unreadable."""
        mamba_pre, mnote = self._mamba_slots(c)
        if mnote or not mamba_pre:
            raise RuntimeError(mnote or "no mamba slots")
        return self._gdn_views(c, mamba_pre)

    def _gdn_views(self, c: RoundCtx, mamba: List[int]) -> List[torch.Tensor]:
        """Live row views of the GDN / conv / ReplaySSM / PLE state the commit reads or writes for this round (the probe's checksums,
        the self-test's host shadows). Raises when the bundle is not readable."""
        from flliper.srt.layers.attention.formhp_commit_graph import live_bundle

        w = self.w
        bs = int(c.bs)
        hl = _hybrid_linear(w.target_worker.model_runner.attn_backend)
        if hl is None:
            raise RuntimeError("no HybridLinearAttnBackend under the target backend")
        caches = hl.linear_attn_backend.req_to_token_pool.get_speculative_mamba2_params_all_layers()
        n_slots = int(caches.temporal.shape[1])
        req_rows = [int(r) for r in c.batch.req_pool_indices.reshape(-1).to("cpu").tolist()]
        return _bundle_rows(live_bundle(hl, caches), mamba, n_slots, list(range(bs)), req_rows)

    def _kv_views(self, kv_rows: List[int]) -> List[torch.Tensor]:
        pool = self.w.draft_model_runner.token_to_kv_pool
        out: List[torch.Tensor] = []
        for name in ("k_buffer", "v_buffer"):
            v = getattr(pool, name, None)
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                if isinstance(x, torch.Tensor):
                    out.extend(x[r] for r in kv_rows)
        return out

    def _probe(self, c: RoundCtx, outs: tuple, kv_rows: List[int], mamba: List[int]) -> Dict[str, Any]:
        """The state the stretch writes, as clones (small) and checksums (big) of ONLY the rows ``_probe_rows`` named (row views
        by host ints: no gather, never a byte of an uncommitted VMM page). Synchronizes the stream (self-test only)."""
        w = self.w
        bs = int(c.bs)
        out_tokens, commit, nsl, ndi = outs
        torch.cuda.current_stream().synchronize()
        fm = getattr(getattr(c.on_publish, "func", None), "__self__", None)
        p: Dict[str, Any] = {
            "out_tokens": out_tokens.detach().reshape(-1).to("cpu").clone(),
            "commit": commit.detach().reshape(-1).to("cpu").clone(),
            "nsl": nsl.detach().reshape(-1).to("cpu").clone(),
            "bonus": ndi.bonus_tokens.detach().reshape(-1).to("cpu").clone(),
            "draft_block": w._draft_block_tokens_buf[:bs].detach().to("cpu").clone(),
        }
        rng = rrng.active(out_tokens.device)
        if rng is not None:
            p["rng_word"] = rng.counter.detach().to("cpu").clone()
        if fm is not None:
            idx = c.batch.req_pool_indices.to(torch.int64)
            n = int(fm.new_seq_lens_buf.shape[0])
            p["fm_nsl"] = fm.new_seq_lens_buf[idx.clamp(0, n - 1)].to("cpu").clone()
        big: List[torch.Tensor] = []
        try:
            big.extend(self._gdn_views(c, mamba))
        except Exception as exc:  # noqa: BLE001 -- named in the verdict line
            p["mamba_probe_error"] = repr(exc)
        try:
            big.extend(self._kv_views(kv_rows))
        except Exception as exc:  # noqa: BLE001
            p["kv_probe_error"] = repr(exc)
        big.extend(self._penalty_views(c))   # behind the rest: what each request's answer holds so far
        p["big"] = _checksum(big)
        p["big_n"] = len(big)
        return p

    @staticmethod
    def _diff(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[str]:
        """Every differing compared field (formhp-cxxfix-1101: not only the first -- one boot must show the whole picture), up to 6."""
        found: List[str] = []
        for k in a:
            if k.endswith("_error"):
                continue
            va, vb = a[k], b.get(k)
            if isinstance(va, torch.Tensor):
                if not isinstance(vb, torch.Tensor) or va.shape != vb.shape or not torch.equal(va, vb):
                    found.append(f"{k}: python={va.tolist()[:16]} engine={vb.tolist()[:16] if isinstance(vb, torch.Tensor) else vb}")
            elif va != vb:
                if k == "big":
                    bad = [i for i, (x, y) in enumerate(zip(va, vb)) if x != y]
                    found.append(f"state checksum differs in {len(bad)} of {len(va)} tensors (first {bad[:4]})")
                else:
                    found.append(f"{k}: python={va} engine={vb}")
        return " | ".join(found[:6]) + (f" | ... +{len(found) - 6} more" if len(found) > 6 else "") if found else None

    def _log_graph_inputs_moved(self, c: RoundCtx, sh: Dict[str, Any]) -> None:
        """formhp-cxxfix2-1101 (review): ONCE per process, right after the Python stretch -- did the verify's graph-pool inputs (logits, context
        hidden) change under the stretch, and is the verify's draft-token object covered by the sweep? The pool aliasing the put-back relies on
        is not provable from the code; this line decides the mechanism on the next boot (moved=[] with a failing self-test = the logits are not
        the cause)."""
        if getattr(self, "_gin_logged", False):
            return
        self._gin_logged = True
        try:
            gin, pre = sh.get("gin", []), sh.get("gin_pre", [])
            names = list(sh.get("gin_names", []))
            moved = [names[i] if i < len(names) else f"#{i}" for i, (t, p) in enumerate(zip(gin, pre)) if not _bits_equal(t.detach(), p)]
            dt = getattr(c, "draft_tokens", None)
            blk = getattr(self.w, "_draft_block_tokens_buf", None)
            if isinstance(dt, torch.Tensor) and isinstance(blk, torch.Tensor):
                lo, hi = blk.untyped_storage().data_ptr(), blk.untyped_storage().data_ptr() + blk.untyped_storage().nbytes()
                cover = "a view of the worker's _draft_block_tokens_buf (swept with it)" if lo <= dt.untyped_storage().data_ptr() < hi \
                    else "NOT the worker's buffer (swept on its own)"
            else:
                cover = "n/a"
            logger.info("%s SELFTEST graph inputs after the Python stretch: %d of %d changed %s; verify draft tokens: %s", MARK, len(moved),
                        len(gin), moved, cover)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.info("%s SELFTEST graph-input probe failed: %r", MARK, exc)

    def _selftest(self, e: Entry, c: RoundCtx, py_tail: Callable[..., tuple]) -> tuple:
        """This round: the Python stretch (its result is the round's), then the recording, then the engine runs the recorded
        stretch again on the same inputs; the written state must not change."""
        pre = self._host_state()
        epoch0 = self._round_no(c)
        hid_attr = self._ctx_hidden_attr()
        fingerprint = self._fingerprint(c)
        hidden = getattr(c.logits_output, hid_attr)  # the stretch releases it; the recording reads it again
        # round N's global verify slots + the RNG word, BEFORE the stretch (its chained draft rewrites the slot buffer for N+1)
        glocs = self._pre_slots(c)
        rng = rrng.active(glocs.device)
        word0 = rng.save() if rng is not None else None
        # formhp-cxxfix-1101: the state BEFORE the stretch -- every small persistent tensor it can read or write, the round's GDN / conv /
        # ReplaySSM rows (host copies) and the per-round inputs the statics are made from (the Python run may update them in place)
        sh: Dict[str, Any] = {"small": [], "small_pre": [], "gdn": [], "gdn_pre": [], "items_pre": None, "gin": [], "gin_pre": [], "ok": True,
                              "why": ""}
        try:
            self._small_skipped = []   # d1d: what the sweep leaves out for its size, named on the PASS line
            sh["small"] = collect_small(self._sweep_objects(c), glocs.device.type, skipped=self._small_skipped)
            if rng is not None:
                sh["small"].append(("rng.counter", rng.counter))
            sh["gdn"] = [*self._shadow_state_views(c), *self._penalty_views(c)]
            sh["items_pre"] = [None if t is None else t.detach().clone() for (_o, _a, t) in self._statics_for(e, c)]
            # formhp-cxxfix2-1101: the graph-pool inputs of the accept / KV append (logits, context hidden) as the verify left them
            sh["gin"] = graph_inputs(c.logits_output, self._ctx_hidden_attr())
            sh["gin_names"] = graph_input_names(c.logits_output, self._ctx_hidden_attr())   # named NOW: the stretch sets the hidden attribute to None
            sh["gin_pre"] = [t.detach().clone() for t in sh["gin"]]
            _sync()
            sh["small_pre"] = snap_small(sh["small"])
            sh["page_fn"] = lambda: self._round_page(c, glocs)   # d1g: the round's page-table rows, sampled at every point of the self-test
            sh["page0"] = sh["page_fn"]()
            sh["gdn_pre"] = host_take(sh["gdn"])
        except Exception as exc:  # noqa: BLE001 -- no shadow = no engine run on real state: the key is judged without a re-run
            sh["ok"], sh["why"] = False, f"{type(exc).__name__}: {exc}"
        py_out = self._call_py(py_tail, c)
        self._log_graph_inputs_moved(c, sh)
        word1 = rng.save() if rng is not None else None  # Q1 M4: the word after the Python run (put back on every failure)
        post = self._host_state()
        try:
            kv_rows, mamba, notes = self._probe_rows(c, glocs)
            ref = self._probe(c, py_out, kv_rows, mamba)
            if sh["ok"]:  # the state AFTER the stretch: what a failing engine run is rolled back to
                sh["small_post"] = snap_small(sh["small"])
                sh["page1"] = sh["page_fn"]() if sh.get("page_fn") else None
                sh["tap1"] = self._tap_snap()
                sh["gdn_post"] = host_take(sh["gdn"])
                sh["kv"] = self._kv_views(kv_rows)
                sh["kv_post"] = host_take(sh["kv"])
        except Exception as exc:  # noqa: BLE001
            self._kill(e, f"probe failed: {exc!r}", stage_off=False)   # nothing recorded yet
            return py_out
        # Q1 M2: a PASS needs compared state -- the round's draft KV rows AND mamba slots, no probe error. Decided BEFORE the
        # recording and the engine run, so a key that cannot be compared never touches the round's state a second time.
        errs = [f"{k}={v}" for k, v in ref.items() if k.endswith("_error")] + list(notes)
        if self._compare_gap(kv_rows, mamba) or errs:
            self._kill(e, f"no state to compare (draft KV rows {len(kv_rows)}, mamba slots {len(mamba)}"
                          f"{'; ' + '; '.join(errs) if errs else ''}): a PASS without a state compare is no PASS", stage_off=False)
            return py_out
        if not sh["ok"]:
            self._kill(e, f"no shadow of the round's state ({sh['why']}): the engine never re-runs the stretch on real requests without "
                          "one (formhp-cxxfix-1101)", stage_off=False)
            return py_out
        snap0 = _mem_snapshot()  # Q1 M3: measured around the recording .. set_program, on every path
        try:
            return self._record_and_test(e, c, py_tail, py_out, pre, post, epoch0, hid_attr, fingerprint, hidden, rng, word0,
                                         word1, kv_rows, mamba, ref, sh)
        finally:
            self._book_pool(snap0, e)

    def _record_and_test(self, e: Entry, c: RoundCtx, py_tail, py_out, pre, post, epoch0, hid_attr, fingerprint, hidden, rng,
                         word0, word1, kv_rows, mamba, ref, sh) -> tuple:
        """Record the stretch (:meth:`_record_stretch`), install the program (:meth:`_install`) and let the engine re-run it on the same
        round's inputs (:meth:`_check_run`). formhp-mtp-cxxtail-1105 (E3): split into the three steps so the MTP stage can record on one
        round and check on the next (formhp_mtp_cxx_tail.MtpCxxTail); the DFlash stage runs them back to back as before."""
        bundle = self._record_stretch(e, c, py_tail, py_out, pre, post, epoch0, hid_attr, hidden, sh)
        if bundle is None:
            return py_out
        try:
            self._install(e, c, fingerprint, bundle)
        except Exception as exc:  # noqa: BLE001
            self._kill(e, f"engine self-test run failed: {exc!r}")
            return py_out
        return self._check_run(e, c, py_out, post, epoch0, rng, word0, word1, kv_rows, mamba, ref, sh)

    def _record_stretch(self, e: Entry, c: RoundCtx, py_tail, py_out, pre, post, epoch0, hid_attr, hidden, sh) -> Optional[tuple]:
        """The recording of the stretch on the key's statics (filled from the inputs as they were BEFORE the Python run). Returns
        (rec, rec_out, persist, bonus32, selector_after), or None after a failed recording (handled here: deferred / failed / retired)."""
        dev = py_out[0].device
        dev_index = dev.index if dev.index is not None else (torch.cuda.current_device() if dev.type == "cuda" else -1)
        retired0 = rr.pool_retired(dev_index)
        shared0 = rr.shared_pool_retired(dev_index)  # formhp-cxxtailon-1102: the graphs' budget, apart from the recordings' own pool
        # --- record (the stretch's host state as it was BEFORE the Python run, so the recording takes the same slot / epoch) ---
        items = self._statics_for(e, c)
        e.statics = [None if t is None else torch.empty_like(t) for (_o, _a, t) in items]
        e.static_names = [a for (_o, a, _t) in items]
        # formhp-cxxfix-1101: from the inputs as they were BEFORE the Python run (clones in ``sh``), not from the live tensors after it
        torch._foreach_copy_([s for s in e.statics if s is not None], [t for t in sh["items_pre"] if t is not None])
        e.gmask_dirty = True   # G2: the mask static now holds this round's clone -- the next armed round settles it
        # Q1 S4: the key's long-lived outputs (the scheduler's lengths, the next draft input) live OUTSIDE the shared capture pool:
        # the recorded stretch copies into them at its end, so no other key's intermediate can ever sit on their addresses
        py_ndi = py_out[3]
        persist = [torch.empty_like(t) for t in self._persist_srcs(py_out)]
        bonus32 = own_bonus32(py_ndi.bonus_tokens)  # formhp-cxxfix2-1101: the ring's int32 bonus, written by the program itself
        swaps = []
        rec = self._new_recorder(epoch0)
        # formhp-capgate-ab-1103 (B): the InvalidTrace (a ctypes probe per return event: the gate's hold grows by ~2-3 us an event) runs only on the
        # traced retry after an INVALIDATED recording of this key, and that hold raises the readers' bound so no foreign call overruns into it
        traced = bool(e.trace_next) and rrd.invalid_trace_on()
        e.trace_next = False
        if traced:
            rec.gate_reader_s = trace_reader_s()
        rec_out = None
        selector_after = None
        self._restore(pre)
        try:
            from flliper.srt import formhp_dstep as _dstep

            for (o, a, _t), s in zip(items, e.statics):
                if o is not None:
                    swaps.append((o, a, getattr(o, a)))
                    setattr(o, a, s)
            for o, a, v in self._record_overrides(c):   # formhp-mtp-cxxtail-1105: host attributes the recording sees otherwise (MTP: no host lists)
                swaps.append((o, a, getattr(o, a)))
                setattr(o, a, v)
            rec_onp = self._rec_on_publish(c, e.statics, items)
            setattr(c.logits_output, hid_attr, hidden)
            readlog = self._make_readlog(rec, items, e.statics, c, sh, traced)  # (positional: test seams patch it with *a)
            with _dstep.suspended(), rec, (readlog if readlog is not None else contextlib.nullcontext()), self._record_fence():
                rec_out = self._call_py_rec(py_tail, c, e.statics, rec_onp)
                for dst, src in zip(persist, self._persist_srcs(rec_out)):
                    dst.copy_(src)  # captured: the program's last stream work before the ring copies
                bonus32.copy_(rec_out[3].bonus_tokens.reshape(-1))
                if callable(getattr(rec, "join", None)):   # (a stand-in recorder has none)
                    rec.join()   # qwen-v100-1223 (FORMHP-GDN-ASIDE): what ran beside the stretch is done before the round says so (the ring's sequence word)
            selector_after = self._selector_after()  # what the recorded chained draft leaves for round N+1's accept
            self._emit_readlog(readlog, e, rec)
        except Exception as exc:  # noqa: BLE001
            self._emit_readlog(locals().get("readlog"), e, rec)
            for o, a, v in reversed(swaps):
                setattr(o, a, v)
            self._release_hidden(c, hid_attr, hidden)
            rec.undo_host_sets()
            self._restore(post)
            self._note_invalid_site(rec, locals().get("readlog"))
            retired = rr.pool_retired(dev_index) > retired0
            if isinstance(exc, rr.RecordDeferred) and not retired and getattr(rec, "capture_error", None) is None:
                self._defer(e, rec, exc)   # formhp-cxxtailon-1102: a property of this round, not of the key
                return None
            self._record_failed(e, rec, exc, retired=retired, shared_retired=rr.shared_pool_retired(dev_index) > shared0)
            return None
        if rr.pool_retired(dev_index) > retired0:  # Q1 M1: a capture recovery happened inside a recording that still returned
            for o, a, v in reversed(swaps):
                setattr(o, a, v)
            self._release_hidden(c, hid_attr, hidden)
            rec.undo_host_sets()
            self._restore(post)
            self._note_invalid_site(rec, readlog)
            self._record_failed(e, rec, RuntimeError("shared capture pool retired during the recording"), retired=True,
                                shared_retired=rr.shared_pool_retired(dev_index) > shared0)
            return None
        for o, a, v in reversed(swaps):
            setattr(o, a, v)
        self._release_hidden(c, hid_attr, hidden)
        rec.undo_host_sets()  # until the engine has run the program, the Python round's own events are the truth
        self._restore(post)
        return rec, rec_out, persist, bonus32, selector_after

    def _install(self, e: Entry, c: RoundCtx, fingerprint: Tuple[int, ...], bundle: tuple) -> Any:
        """The recorded program (+ the ring copies of the round) into the engine's program table; the entry keeps the recording, its outputs
        and its fingerprint. Raises on a recording that is not complete (the caller kills the key)."""
        rec, rec_out, persist, bonus32, selector_after = bundle
        bs = int(c.bs)
        out_tokens, commit, _nsl, _ndi = rec_out
        self._recording_complete(rec)
        prog = rec.program()
        nsl = persist[0]
        for op in self.ring.ops(out_tokens.reshape(-1), commit.reshape(-1), bonus32, nsl.reshape(-1), bs):
            prog.add(op)
        pid = e.pid if e.pid >= 0 else self._alloc_pid(e)  # a re-recorded key keeps its program id
        if pid < 0:
            raise rr.RecordUnsupported(f"no tail program slot (0..{TAIL_PID_END - 1} held by: {self._pid_holders()})")
        prog.rows, prog.kind = bs, rl.PK_DECODE  # formhp-statusseite-1109: the status page's bs / phase of this program's rounds
        self.engine.set_program(pid, prog)
        e.fingerprint = fingerprint
        e.pid, e.rec, e.program = pid, rec, prog
        e.outs = (out_tokens, commit, nsl, bonus32) + tuple(persist[1:])
        e.plan_sig = tuple(sig for _w, sig in rec.plan_sigs)
        e.selector_after = selector_after
        # cxx-dauerschleife-1105 §13.3: the chained draft's span in the program (the LEAD draft of a RUN after a batch change)
        marks = getattr(rec, "marks", {}) or {}
        mt = getattr(rec, "mark_tensors", {}) or {}
        if "chain_begin" in marks and "chain_end" in marks and marks["chain_end"] > marks["chain_begin"]:
            nw = 2 * len(getattr(rec, "words", []) or [])
            ins = mt.get("chain_begin", ())
            e.lead = {"words": nw, "i0": nw + int(marks["chain_begin"]), "i1": nw + int(marks["chain_end"]),
                      "bonus": ins[0] if len(ins) > 0 else None, "nsl": ins[1] if len(ins) > 1 else None}
        else:
            e.lead = None
        return prog

    def _check_run(self, e: Entry, c: RoundCtx, py_out, post, epoch0, rng, word0, word1, kv_rows, mamba, ref, sh) -> tuple:
        """The engine runs the key's program on the stretch's inputs as they were BEFORE this round's Python run (statics hold them; the RNG
        word is put back to where the Python run started, so the engine draws the same numbers); every compared byte must equal the Python
        run's. PASS arms the key (:meth:`_passed`); a failure rolls the round's state back to the Python run's and kills the key."""
        w = self.w
        bs = int(c.bs)
        rec, prog = e.rec, e.program
        out_tokens, commit, nsl, bonus32 = e.outs[:4]
        engine_ran = False
        try:
            saved = self._host_state()
            self._drain()
            # formhp-cxxfix-1101: the stretch's inputs go back to what they were before the Python run (the chained draft of N+1 had
            # overwritten the block / selector rows / slot buffers round N's accept reads; the ReplaySSM cursors had advanced)
            engine_ran = True   # from here a failure rolls the state back (the puts below already change it)
            put_small(sh["small"], sh["small_pre"])
            host_put(sh["gdn"], sh["gdn_pre"])
            # formhp-cxxfix2-1101: the verify's logits / context hidden live in a shared graph pool and were overwritten by the stretch's
            # chained draft forward: back to what the accept read (in place, the addresses the recording baked in)
            for live, pre_t in zip(sh.get("gin", []), sh.get("gin_pre", [])):
                live.copy_(pre_t)
            restore_bad = diff_small(sh["small"], sh["small_pre"]) + [f"graph input {i}" for i, (t_, p_) in enumerate(zip(sh.get("gin", []), sh.get("gin_pre", [])))
                                                                   if not _bits_equal(t_.detach(), p_)]
            # formhp-cxxtailon-1102 (review 46, A): the narrowed adaptive-K window must be back before the engine runs -- named, never silent
            sh["mask_putback"] = self._mask_putback(sh)
            if not sh["mask_putback"][2]:
                raise RuntimeError(f"row mask put-back did not hold (pre-run narrowed rows {sh['mask_putback'][0]}, now {sh['mask_putback'][1]})")
            if word0 is not None:
                rng.restore(word0)
            self._pre_run_guard(c, py_out, ref, sh, e)   # formhp-cxxguard-1101: before ANY run with device-assert risk
            bad0 = w.chain_bad_tokens(reset=True) if hasattr(w, "chain_bad_tokens") else 0
            # formhp-cxxsentinel-1101 (review: "outputs born in the capture pool that an empty segment never writes"): every output of the
            # recorded stretch is filled with a sentinel before the engine runs; whatever still holds it afterwards was never written
            # by the program -- the missing work is named instead of guessed (230n: the engine's first token stayed 0xFFFFFFFF)
            # only the program's END outputs (read by the ring / the scheduler after the run, never by the program itself): a -2 in an
            # input the program reads (rec.new_seq_lens -> positions / cache_loc, commit -> KV append) could fault (review)
            sentinel_outs = _sentinel_fill(self._sentinel_targets(e))
            _quiesce()   # d1g: nothing of another stream is in flight when the engine's run starts (see selftest_quiesce)
            with rr.engine_window():   # formhp-cxxwriteguard-v21-1102: the self-test run launches on the engine thread too
                r = self.engine.run_command(e.pid, epoch0, timeout_s=60.0)
            if r.status != rl.DONE:
                raise RuntimeError(f"engine: {self.engine.describe_error(r)}")
            self._engine_settled()
            try:
                _sync()
                sh["page2"] = sh["page_fn"]() if sh.get("page_fn") else None
                sh["tap2"] = self._tap_snap()
            except Exception:  # noqa: BLE001 -- an instrument
                sh["page2"] = None
            unwritten = _sentinel_unwritten(sentinel_outs)
            if unwritten:
                logger.error("%s SELFTEST SENTINEL key=%s: outputs the recorded program never wrote: %s (recording: %s)", MARK, _key_str(e.key),
                             "; ".join(unwritten), rec.describe())
            bad = w.chain_bad_tokens(reset=True) if hasattr(w, "chain_bad_tokens") else 0
            if bad:
                # formhp-cxxbadtok-1101: the recorded stretch handed the chained draft an invalid bonus id (the guard clamped it, the
                # rank lives); the engine's accept wrote no valid token there -- the recording is wrong for this key
                raise RuntimeError(f"engine run produced {bad} invalid bonus id(s) for the chained draft (clamped by the chain token "
                                   f"guard; before the run {bad0}); engine out_tokens {out_tokens.reshape(-1).tolist()[:16]} bonus32 "
                                   f"{bonus32.tolist()[:8]} | python out_tokens {ref['out_tokens'].tolist()[:16]} bonus "
                                   f"{ref['bonus'].tolist()[:8]} commit {ref['commit'].tolist()[:8]} | rows {_row_facts(c)}")
            rec.apply_host_sets()  # the engine re-ran the stretch: its events are now the last ones recorded
            self._restore(saved)
            got = self._probe(c, self._engine_outs(e), kv_rows, mamba)
            # the ring's copies of the same round
            ring_tok = self.ring.tokens(epoch0, bs).clone()
            ring_commit = self.ring.commit(epoch0, bs).clone()
            ring_seq = self.ring.seq(epoch0)
        except Exception as exc:  # noqa: BLE001
            if engine_ran:
                self._rollback(e, c, sh, rng, word1, post, f"engine self-test run failed: {exc!r}")
            else:
                self._kill(e, f"engine self-test run failed: {exc!r}")
            return py_out
        d = self._diff(ref, got)
        if d is None and not torch.equal(ring_tok, ref["out_tokens"]):
            d = f"ring tokens {ring_tok.tolist()[:16]} != {ref['out_tokens'].tolist()[:16]}"
        if d is None and not torch.equal(ring_commit, ref["commit"].to(torch.int32)):
            d = f"ring commit {ring_commit.tolist()} != {ref['commit'].tolist()}"
        if d is None and ring_seq != epoch0 + 1:
            d = f"ring sequence word {ring_seq} != {epoch0 + 1}"
        # formhp-cxxfix-1101: every swept small tensor must hold the Python run's value after the engine's run (the engine writes what
        # Python wrote -- and nothing else)
        try:
            bad = diff_small(sh["small"], sh["small_post"])
        except Exception as exc:  # noqa: BLE001
            bad = [f"compare failed: {exc!r}"]
        if bad:
            try:   # nemochonk-1219 (d6): swept tensors a stage names as ARITHMETIC of a chain whose summation order is free -> the tolerance contract
                bad = self._small_tolerant(e, c, sh, bad)
            except Exception as exc:  # noqa: BLE001 -- on any doubt the difference stands
                logger.warning("%s SELFTEST tolerance reading failed (%s: %s): the difference stands", MARK, type(exc).__name__, exc)
        if bad:
            only_small = d is None
            d = (d + " | " if d else "") + f"small state differs after the engine run: {bad}"
            try:   # nemochonk-1219 (d1b): where it differs, and the round's accepted lengths (a row beyond a request's accepted length is read by nobody)
                d += small_diff_detail(sh["small"], sh["small_post"]) + f" commit {ref['commit'].reshape(-1).tolist()[:32]}"
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            try:   # nemochonk-1219 (d1f): the stage's facts of the differing rows (whose rows, which slots / positions / inputs)
                d += self._small_diff_facts(e, c, ref, sh, bad, kv_rows)
            except Exception as exc:  # noqa: BLE001 -- an instrument
                d += f" | facts n/a ({type(exc).__name__}: {exc})"
            if only_small:
                try:   # nemochonk-1219 (d1f): is the ENGINE equal to itself on these inputs? (before the rollback: the state is rolled back after it anyway)
                    d += self._diff_reruns(e, sh, rng, word0, epoch0, bad)
                except Exception as exc:  # noqa: BLE001 -- an instrument; the rollback below puts the round's state back whatever a re-run left
                    d += f" | engine re-run probe failed ({type(exc).__name__}: {exc})"
            try:   # d1g
                d += tap_facts(sh)
                _qn = quiesce_names()
                d += page_facts(sh) + (f" | quiesced before the engine runs: {'all' if _qn is None else sorted(_qn) or 'none'} of "
                                       f"{sorted(n for n, _s in rr.replay_streams_named())}")
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        if d is not None and restore_bad:   # formhp-cxxfix2-1101: the put-back itself did not hold (the engine ran on other inputs)
            d += f" | the put-back before the engine run did not hold: {restore_bad}"
        if d is not None:
            self._rollback(e, c, sh, rng, word1, post, f"engine != python: {d}")
            return py_out
        left = self._mask_at_rest(e, "after the engine run", sh.get("mask_putback"))
        if left is not None:   # review 46 (A): the recorded accept did not put the mask to rest -- the key fails by name
            self._kill(e, left, stage_off=False)
            return py_out
        self._passed(e, rec, prog, ref, kv_rows, mamba)
        self.python_rounds += 1
        self._tick()
        return py_out

    def _passed(self, e: Entry, rec: Any, prog: Any, ref: Dict[str, Any], kv_rows: List[int], mamba: List[int]) -> None:
        e.state = "armed"
        e.trace_retry_used = False  # §52: a key that passed earns its traced retry back (bounded per key: invalid_retries)
        logger.info("%s SELFTEST PASS stage=tail key=%s: %s; engine run == python run on every compared byte (accept outputs, "
                    "FutureMap rows, draft block of N+1, %d state row checksums over %d draft KV rows + %d mamba slots, ring%s); "
                    "program %d ops: %s", MARK, _key_str(e.key), rec.describe(), ref.get("big_n", 0), len(kv_rows), len(mamba),
                    ", RNG word" if "rng_word" in ref else "", len(prog.ops), prog.describe())

    # ---- formhp-mtp-cxxtail-1105 (E3): the DFlash-specific pieces of the self-test as hooks (the DFlash body is the default) ---------
    def _round_no(self, c: RoundCtx) -> int:
        """The engine round this round stands for (the ring slot, the recording's round): the draft-window mapper's epoch."""
        return int(self.w._solo_pool_mapper._epoch)

    def _pre_slots(self, c: RoundCtx) -> torch.Tensor:
        """Round N's slots, cloned BEFORE the stretch (its chained draft rewrites the slot buffer for N+1)."""
        return self.w._draft_verify_out_cache_loc_buf[: int(c.bs)].clone()

    def _call_py(self, py_tail: Callable[..., tuple], c: RoundCtx) -> tuple:
        t0 = _perf()
        try:
            return py_tail(c.prefix_lens, c.seq_lens_pre_verify, c.on_publish)
        finally:
            self._py_tail_ms = (_perf() - t0) * 1e3

    def _call_py_rec(self, py_tail: Callable[..., tuple], c: RoundCtx, statics: List[Any], rec_onp: Any) -> tuple:
        return py_tail(statics[0], statics[1], rec_onp)

    def _rec_on_publish(self, c: RoundCtx, statics: List[Any], items: List[tuple]) -> Any:
        """The round's FutureMap publish bound to the STATIC request indices (the recording scatters through them every round)."""
        onp = c.on_publish
        stat_rpi = statics[2]
        return functools.partial(onp.func, stat_rpi, *onp.args[1:], **(onp.keywords or {})) if isinstance(onp, functools.partial) else onp

    def _persist_srcs(self, out: tuple) -> List[torch.Tensor]:
        """The stretch's long-lived outputs copied into the key's own buffers at the program's end: [new_seq_lens, then the next draft
        input's tensors]; ``e.outs`` = (out_tokens, commit, new_seq_lens, bonus32, *the rest)."""
        return [out[2], out[3].bonus_tokens, out[3].new_seq_lens]

    def _engine_outs(self, e: Entry) -> tuple:
        """The engine run's results in the stretch's 4-tuple shape (for :meth:`_probe`)."""
        import types as _types

        out_tokens, commit, nsl, _bonus32, bonus64, _nsl64 = e.outs
        return out_tokens, commit, nsl, _types.SimpleNamespace(bonus_tokens=bonus64)

    def _sentinel_targets(self, e: Entry) -> List[tuple]:
        out_tokens, _commit, nsl, bonus32, bonus64, nsl64 = e.outs
        return [("out_tokens", out_tokens), ("persist.new_seq_lens", nsl), ("persist.bonus64", bonus64), ("persist.nsl64", nsl64),
                ("bonus32", bonus32)]

    def _recording_complete(self, rec: Any) -> None:
        if not rec.plan_sigs:
            raise rr.RecordUnsupported("the recording planned no draft wrapper (no draft forward recorded?)")

    def _new_recorder(self, round_no: int) -> Any:
        return rr.Recorder("tail", round_no=round_no, ring=RING)

    def _record_overrides(self, c: RoundCtx) -> List[Tuple[Any, str, Any]]:
        return []

    def _selector_after(self) -> Any:
        """The DFlash2 selector sample the recorded chained draft leaves for the next accept (None on greedy)."""
        return self.w._selector_sample

    def _record_fence(self) -> Any:
        return contextlib.nullcontext()

    def _release_hidden(self, c: RoundCtx, hid_attr: str, hidden: Any) -> None:
        """After the recording: the target context hidden as the Python stretch leaves it (DFlash: released)."""
        setattr(c.logits_output, hid_attr, None)

    def _drain(self) -> None:
        self.w._solo_pool_mapper._drain_pending()

    def _engine_settled(self) -> None:
        """After run_command returned (every op queued on the stream): a device's stream orders the reads below behind the engine's work;
        the host-simulated stream of the CPU tests is drained here."""
        drv = getattr(self.engine, "driver", None)
        drain = getattr(drv, "drain", None)
        if callable(drain):
            drain()

    def _compare_gap(self, kv_rows: List[int], mamba: List[int]) -> Optional[str]:
        """Why the probe has no state to compare (a PASS needs draft KV rows AND mamba slots), or None."""
        if not kv_rows or not mamba:
            return f"draft KV rows {len(kv_rows)}, mamba slots {len(mamba)}"
        return None

    # ---- formhp-cxxguard-1101 -----------------------------------------------------------------------------------------------
    def _make_readlog(self, rec: Any, items: Any, statics: Any, c: RoundCtx, sh: Dict[str, Any], trace: bool = False) -> Optional[Any]:
        """The recording's read log (formhp_record_reads.ReadLog): which named persistent tensors each captured segment reads, and where the index
        tensors of the index-like ops come from. None = off / not buildable (an instrument never blocks a recording)."""
        try:
            if not rrd.guard_on():
                return None
            nm = rrd.NameMap()
            for n, t in sh.get("small", []) or []:
                nm.add("small:" + n, t)
            for (o, a, _t), st in zip(items, statics):
                if st is not None:
                    nm.add("static:" + a, st)
            for n, t in zip(sh.get("gin_names", []) or [], sh.get("gin", []) or []):
                nm.add("gin:" + n, t)
            nm.add("verify.draft_tokens", getattr(c, "draft_tokens", None))
            nm.add("worker._draft_block_tokens_buf", getattr(self.w, "_draft_block_tokens_buf", None))
            # formhp-cxxtailon-1102 (review 46, C): the capture status after every aten op names where an invalid capture went invalid
            # formhp-capgate-1103: + the return-granular trace that names the invalidating call when it is no aten op (own or foreign)
            # formhp-capgate-ab-1103 (B): only on the traced retry of a key whose capture went INVALIDATED (``trace``)
            tr = rrd.InvalidTrace() if trace and rrd.invalid_trace_on() else None
            return rrd.ReadLog(nm.finish(), lambda: int(getattr(rec, "_seg", 0)), probe=rrd.capture_status, peek=rrd.peek_error, trace=tr)
        except Exception as exc:  # noqa: BLE001
            logger.info("%s RECORD-READS not available: %r", MARK, exc)
            return None

    def _emit_readlog(self, readlog: Optional[Any], e: Entry, rec: Any = None) -> None:
        self._emit_gate(rec, e)
        if readlog is None:
            return
        try:
            readlog.emit(_key_str(e.key))
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _emit_gate(rec: Any, e: Entry) -> None:
        """formhp-capgate-1103: the foreign capture-unsafe calls (torch.cuda.synchronize / empty_cache / cudaHostRegister / Unregister) this
        recording's capture gate held off -- each of them would have run INSIDE the capture (FEATURE-EFFECT: a non-empty line is a capture
        the gate kept valid). Silent when none waited."""
        named = getattr(rec, "gate_named", None) if rec is not None else None
        traced = getattr(rec, "gate_reader_s", None) is not None if rec is not None else False
        if not named and not traced:
            return
        try:
            from flliper.srt import formhp_capture_gate as _cg

            c = _cg.CAPTURE_GATE.counters
            logger.warning("%s CAPTURE-GATE key=%s held off %d foreign CUDA call(s) during the recording: %s; recording %s (gate totals: holds=%d "
                           "waited_readers=%d overrun=%d busy=%d calls=%d wait_ms_total=%.1f wait_ms_max=%.1f writer_wait_ms_total=%.1f; overrun = a call that waited out "
                           "its bound and then ran beside the capture)",
                           MARK, _key_str(e.key), len(named or ()), "; ".join(f"{w}@{t} {cs} waited {ms:.1f} ms" for w, t, cs, ms in (named or ())) or "-",
                           rec.gate_note() if hasattr(rec, "gate_note") else "-", c["holds"], c["waited_readers"], c["overrun"], c["busy"], c["calls"],
                           c["wait_ms_total"], c["wait_ms_max"], c["writer_wait_ms_total"])
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _vocab(self) -> Optional[int]:
        for path in (("draft_model_runner", "model_config"), ("target_worker", "model_runner", "model_config")):
            o: Any = self.w
            try:
                for a in path:
                    o = getattr(o, a)
                v = int(getattr(o, "vocab_size"))
                if v > 0:
                    return v
            except Exception:  # noqa: BLE001
                continue
        return None

    def _pre_run_guard(self, c: RoundCtx, py_out: tuple, ref: Dict[str, Any], sh: Dict[str, Any], e: Entry) -> None:
        """formhp-cxxguard-1101: 230p died in a device-side assert -- ``index_select`` with index -1 in the engine's first run of a key; a device
        assert kills the rank, no ``except`` sees it. So before the engine's run every token tensor the recorded program READS must hold ids in
        [0, vocab): the verify's draft tokens, the worker's draft block, the Python run's bonus tokens and its committed out_tokens (the inputs and the
        reference the engine must reproduce). A finding raises: the key is rolled back to the Python run's state (``_rollback``), nothing was launched.
        Not coverable here: a -1 the engine itself produces (the recorded outputs, e.g. bonus32, are written by the run). Token-named swept tensors
        holding negatives are only named (a sentinel can be legal there)."""
        if not rrd.guard_on():
            return
        w = self.w
        bs = int(c.bs)
        vocab = self._vocab()
        blk = getattr(w, "_draft_block_tokens_buf", None)
        if isinstance(blk, torch.Tensor) and blk.dim() == 2 and blk.shape[0] >= bs:
            blk = blk[:bs]
        try:
            commit = [int(x) for x in ref["commit"].reshape(-1).tolist()]
        except Exception:  # noqa: BLE001
            commit = None
        out_tok = py_out[0] if len(py_out) > 0 else None
        checks = [("verify.draft_tokens", getattr(c, "draft_tokens", None), None),
                  ("worker._draft_block_tokens_buf", blk, None),
                  ("python.bonus_tokens", getattr(py_out[3], "bonus_tokens", None) if len(py_out) > 3 else None, None),
                  ("python.out_tokens[:commit]", out_tok if isinstance(out_tok, torch.Tensor) and out_tok.dim() == 2 else None, commit)]
        found = rrd.token_guard(checks, vocab)
        soft = []
        try:
            soft = rrd.token_guard([(n, t, None) for n, t in rrd.token_named(sh.get("small", []) or [])], None)
        except Exception:  # noqa: BLE001
            pass
        if soft and not getattr(self, "_guard_soft_logged", False):
            self._guard_soft_logged = True
            logger.info("%s GUARD token-named swept tensors with negative entries (named, not aborting): %s", MARK, "; ".join(soft[:8]))
        if found:
            logger.error("%s GUARD ABORT stage=tail key=%s: a token tensor the recorded program reads holds an invalid id (%s; vocab %s) -- no engine run "
                         "was started (a device assert would have killed the rank); the key stays on the Python stretch",
                         MARK, _key_str(e.key), "; ".join(found), vocab)
            raise RuntimeError("pre-run guard: " + "; ".join(found))
        logger.info("%s GUARD ok stage=tail key=%s: draft tokens, draft block, bonus and committed out_tokens hold ids in [0,%s)", MARK, _key_str(e.key), vocab)

    def _small_tolerant(self, e: Entry, c: RoundCtx, sh: Dict[str, Any], bad: List[str]) -> List[str]:
        """nemochonk-1219 (d6): the names of ``bad`` that stay a failure. A stage overrides it for swept tensors that are the arithmetic result
        of kernels whose summation order is free (layers/formhp_tolerance: boot self-tests judge arithmetic in tolerance,
        never by bits; moved bytes, token ids and counters stay exact). The base stage has none: every difference stands."""
        return bad

    def _tap_snap(self) -> Optional[Dict[str, torch.Tensor]]:
        """nemochonk-1219 (d1i): clones of the draft model's stage taps as the last pass left them (a stage that has them; base: None)."""
        return None

    def _round_page(self, c: RoundCtx, glocs: torch.Tensor) -> Optional[torch.Tensor]:
        """nemochonk-1219 (d1g): a clone of the page-table rows the round's passes read (a stage that knows them; the base stage: None)."""
        return None

    def _small_diff_facts(self, e: Entry, c: RoundCtx, ref: Dict[str, Any], sh: Dict[str, Any], bad: List[str], kv_rows: List[int]) -> str:
        """nemochonk-1219 (d1f): what a stage knows about the rows of a differing small tensor (text for the FAIL line; the base stage: nothing)."""
        return ""

    def _diff_reruns(self, e: Entry, sh: Dict[str, Any], rng: Any, word0: Any, epoch0: int, bad: List[str]) -> str:
        """nemochonk-1219 (d1f): the engine's run differs from the Python run ONLY in swept small state -- is the engine equal to ITSELF?
        The recorded stretch runs :func:`diff_reruns` more times on the same inputs (the same put-back as the check run: small state, GDN /
        conv / ReplaySSM rows, graph inputs, RNG word, host bookkeeping); after each, every differing tensor is read: ``=engine1`` (the first
        engine run's bits), ``=python`` (the Python run's bits) or ``other``. All ``=engine1``: the engine reproduces itself, the Python run
        (or an input the put-back does not hold) is the other side. A mix: the stretch is not bit-reproducible on one set of inputs -- no
        byte compare of that tensor can hold, whatever ran it. WHY (device 19.12., Mistral, subset draft head): one row of
        the draft extend's logits differed by 8.9e-03 at |x| <= 19 with every compared input and result equal, the key before had passed
        its first check on the same recording. Runs before the rollback, which puts the Python run's state back after ANY engine run."""
        n = diff_reruns()
        idx = {nm: i for i, (nm, _t) in enumerate(sh.get("small", []))}
        names = [x for x in bad if x in idx]
        if n <= 0 or not names or self.engine is None:
            return ""
        first = {nm: sh["small"][idx[nm]][1].detach().clone() for nm in names}
        seen: List[str] = []
        for _ in range(n):
            saved = self._host_state()
            self._drain()
            put_small(sh["small"], sh["small_pre"])
            host_put(sh["gdn"], sh["gdn_pre"])
            for live, pre_t in zip(sh.get("gin", []), sh.get("gin_pre", [])):
                live.copy_(pre_t)
            if not self._mask_putback(sh)[2]:
                raise RuntimeError("row mask put-back did not hold")
            if word0 is not None:
                rng.restore(word0)
            _sync()   # the put-backs above are copies on THIS thread's stream; the engine launches on its own (the check run's put-back compare syncs)
            _quiesce()
            with rr.engine_window():
                r = self.engine.run_command(e.pid, epoch0, timeout_s=60.0)
            if r.status != rl.DONE:
                raise RuntimeError(f"engine: {self.engine.describe_error(r)}")
            self._engine_settled()
            e.rec.apply_host_sets()
            self._restore(saved)
            _sync()
            if sh.get("page_fn"):
                sh.setdefault("page_r", []).append(sh["page_fn"]())
            sh.setdefault("tap_r", []).append(self._tap_snap())
            v = []
            for nm in names:
                live = sh["small"][idx[nm]][1].detach()
                v.append("=engine1" if _bits_equal(live, first[nm]) else "=python" if _bits_equal(live, sh["small_post"][idx[nm]]) else "other")
            seen.append("/".join(v))
        if hasattr(self.w, "chain_bad_tokens"):
            self.w.chain_bad_tokens(reset=True)
        kinds = set("/".join(seen).split("/"))
        reading = ("the engine reproduces itself: the Python run (or an input the put-back does not hold) is the other side" if kinds == {"=engine1"}
                   else "the first engine run was the odd one: later runs give the Python run's bits" if kinds == {"=python"}
                   else "NOT bit-reproducible on one set of inputs")
        return f" | {n} engine re-run(s) on the same inputs, {' / '.join(names)}: [{', '.join(seen)}] -- {reading}"

    def _rollback(self, e: Entry, c: RoundCtx, sh: Dict[str, Any], rng: Any, word1: Any, post: Dict[str, Any], why: str) -> None:
        """formhp-cxxfix-1101: the engine's re-run failed / broke off / differs: the round's state goes back to the Python run's (small tensors,
        GDN / conv / ReplaySSM rows, the draft KV rows, RNG word, host bookkeeping) and the KEY dies -- the requests lose nothing. Only a
        rollback that itself fails is the OVERWRITTEN case (stage off for the process, requests named)."""
        try:
            _sync()
            put_small(sh["small"], sh["small_post"])
            host_put(sh["gdn"], sh["gdn_post"])
            host_put(sh["kv"], sh["kv_post"])
            if rng is not None and word1 is not None:
                rng.restore(word1)
            self._restore(post)
            _sync()
        except Exception as exc:  # noqa: BLE001
            self._overwritten(e, c, rng, word1, f"{why}; ROLLBACK FAILED ({exc!r})")
            return
        left = self._mask_at_rest(e, "after the rollback", sh.get("mask_putback"))   # formhp-cxxtailon-1102 (review 46, A)
        if left is not None:
            why = f"{why}; {left}"
        # formb230b (both NVFP4 boots): after a rolled-back key the stage stayed on, the next new key (first bs6 round)
        # was recorded the same broken way ("The CUDA Graph is empty") and the host rank died with a device fault (SIGABRT after the
        # GPU coredump). An engine run that differs means the RECORDING is wrong, not the key: no further key is recorded in this
        # process (before cxxfix the OVERWRITTEN path did the same and no boot died).
        # formhp-cxxbadtok-1101: that device fault is the chained draft's embedding of a -1 bonus (formb230p/230o GPU cores:
        # indexSelectSmallIndex, index 0xFFFFFFFF). With the chain's token guard on (the id is clamped and counted, the embedding cannot
        # fault) a broken recording costs its key, not the rank: the stage stays on for the other keys (features that bring
        # speed are fixed, never switched off).
        if _chain_guard_on():
            self._kill(e, f"{why}; the round's state was restored to the Python run's: no request state was changed (key only: the "
                          "chain token guard keeps the rank alive)", stage_off=False)
            return
        self.disabled = f"an engine re-run differed from the Python run ({_key_str(e.key)}): the recording is not trusted for any key"
        self._kill(e, f"{why}; the round's state was restored to the Python run's (small state, GDN rows, draft KV rows, RNG word): "
                      "no request state was changed")
        logger.error("%s stage=tail OFF for this process: %s -- every round runs the Python stretch", MARK, self.disabled)
        self._drop_all()

    def _overwritten(self, e: Entry, c: RoundCtx, rng: Any, word1: Any, why: str) -> None:
        """Q1 M4: the engine ran the stretch a second time and the result is not the Python one (or the run broke off): the
        round's state (target GDN/conv rows, draft KV rows, FutureMap rows, the chained draft block) may now be the ENGINE's,
        while the round reports the Python tokens. Not repairable from here: the RNG word goes back to the Python run's end,
        the stage stops for the process, and the affected requests are named."""
        if rng is not None and word1 is not None:
            try:
                rng.restore(word1)
            except Exception:  # noqa: BLE001
                pass
        self._kill(e, why)
        rids = []
        try:
            rids = [str(getattr(r, "rid", "?")) for r in getattr(c.batch, "reqs", [])]
        except Exception:  # noqa: BLE001
            pass
        self.disabled = f"self-test engine run left the round's state overwritten ({why})"
        logger.error("%s SELFTEST STATE OVERWRITTEN stage=tail key=%s rids=%s: the engine's re-run of the stretch differs from the "
                     "Python run (or broke off) -- these requests' state (GDN/conv rows, draft KV, FutureMap, the next draft block) "
                     "may no longer match their reported tokens; stage OFF for this process", MARK, _key_str(e.key), rids)
        self._drop_all()

    def _drop_program(self, e: Entry) -> None:
        """Q1 S6: a dead or re-recorded key gives its program slot back (empty program) and frees its recording. §15: a DEAD key's slot
        goes back to the free list (recycled by the next new key); a re-recorded key keeps its id."""
        if e.pid >= 0 and self.engine is not None:
            try:
                self.engine.set_program(e.pid, rl.Program())
            except Exception:  # noqa: BLE001 -- the engine may be busy / gone: the references still go
                pass
        if e.pid >= 0 and e.state == "dead":
            self._free_pids.append(int(e.pid))
            e.pid = -1
        e.rec = e.program = e.outs = None
        e.statics = []

    def _alloc_pid(self, e: Entry) -> int:
        """§15 (230dc ``no_slot`` 70x; and the tail counted its ids up to MAX_PROGRAMS straight through the prep range
        and the RUN range -- an engine program of another stage overwrote a recorded tail): the tail's ids live in
        0..TAIL_PID_END-1; a dead / locked key's id is recycled first. -1 = none free."""
        if self._free_pids:
            return self._free_pids.pop(0)
        if self._next_pid < TAIL_PID_END:
            self._next_pid += 1
            return self._next_pid - 1
        return -1

    def _pid_holders(self) -> str:
        held = sorted((x.pid, x.state, _key_str(x.key)) for x in self.entries.values() if x.pid >= 0)
        return ", ".join(f"{p}:{st}:{k}" for p, st, k in held[:12]) + (f" (+{len(held) - 12})" if len(held) > 12 else "")

    def _drop_all(self) -> None:
        for x in self.entries.values():
            self._drop_program(x)

    def _book_pool(self, snap0: Optional[Tuple[int, int]], e: Optional[Entry] = None) -> None:
        """Q1 M3 (rule 29.10.: every recording is booked, exactly): the device memory one recording took, on EVERY path (pass,
        record failure, engine failure) -- the caching allocator's reserved-bytes growth AND the driver's free-memory drop
        (``mem_get_info``) between the start of the recording and the end of ``set_program`` / the failure; the driver figure
        includes the graph exec instantiation (not in torch's allocator). Process-wide, so an upper bound. Plus the per-key
        statics + outputs (normal allocator, summed over keys -- they do not share). One line per recording; past the booking a
        named WARNING (the 1 GB line is a plan target, never a gate)."""
        snap1 = _mem_snapshot()
        torch_mib = drv_mib = 0.0
        if snap0 is not None and snap1 is not None:
            torch_mib = max(0.0, (snap1[0] - snap0[0]) / float(1 << 20))
            drv_mib = max(0.0, (snap0[1] - snap1[1]) / float(1 << 20))
        add = max(torch_mib, drv_mib)
        self.pool_mib += add
        keyed = 0
        for x in self.entries.values():
            for t in list(x.statics or []) + list(x.outs or ()):
                if isinstance(t, torch.Tensor):
                    keyed += t.numel() * t.element_size()
        keyed_mib = keyed / float(1 << 20)
        try:
            from flliper.srt.formhp_plan import cxxloop_record_booked_mib

            booked = cxxloop_record_booked_mib()
        except Exception:  # noqa: BLE001
            booked = 0
        keys = sum(1 for x in self.entries.values() if x.pid >= 0 and x.program is not None)
        total = self.pool_mib + keyed_mib
        self.last_pool_line = (f"pool_mib=+{add:.1f} (torch +{torch_mib:.1f}, driver +{drv_mib:.1f}) recordings_total={self.pool_mib:.1f} "
                               f"keyed_mib={keyed_mib:.2f} total={total:.1f} booked={booked} keys={keys}/{rl.MAX_PROGRAMS}")
        logger.info("%s stage=tail VRAM key=%s %s", MARK, _key_str(e.key) if e is not None else "-", self.last_pool_line)
        if booked and total > booked:
            self._name_once("pool_over", "%s stage=tail recordings hold %.1f MiB of device memory, booked %d MiB "
                            "(formhp_plan.cxxloop_record_booked_mib): raise the booking to the measured value", MARK, total, booked)

    def _defer(self, e: Entry, rec: Any, exc: BaseException) -> None:
        """formhp-cxxtailon-1102: the recording met a refusal of THIS ROUND (:class:`formhp_round_record.RecordDeferred`, raised before any CUDA
        call, the capture ended clean): the key stays warm past its warm-up, so the next round whose gates are open records it again. No
        recording failure is charged, nothing of the program table changes; named once per reason, counted per round."""
        why = getattr(rec, "failed", None) or f"{type(exc).__name__}: {exc}"
        e.state = "warm"
        e.seen = max(int(e.seen), int(self.warmup))
        e.defers += 1
        e.tests = max(0, e.tests - 1)  # a deferred recording is charged to the deferral budget, not to the self-test budget
        if getattr(rec, "gate_reader_s", None) is not None:
            # formhp-capgate-ab-1103 (B, review F-b): a deferred TRACED retry (GateBusy after the recorder's 0.1 s, a round refusal) keeps its
            # trace -- the next attempt is the traced retry, not an untraced one that would kill the key without a diagnosis
            e.trace_next = True
        self._name_once(f"defer:{str(exc)[:64]}", "%s SELFTEST DEFERRED stage=tail key=%s: %s -- a property of this round, not of the key: the "
                        "key stays warm and records again on the next round whose gates are open (no recording failure charged)",
                        MARK, _key_str(e.key), why, level=logging.INFO)
        self._no("selftest_wait_deferred")
        self._note_wait("deferred")

    # ---- formhp-cxxtailon-1102 (review 46): starvation alarm, invalid-capture site, row-mask check -------------------------------
    def _note_wait(self, why: str) -> None:
        """A decode round on which a warm key past its warm-up did NOT take its self-test (a closed gate or a deferral). Counted per streak
        (reset when a self-test runs); past SELFTEST_WAIT_ALARM_N rounds or SELFTEST_WAIT_ALARM_S seconds of such a streak a WARNING names the
        reasons -- once, then again every SELFTEST_WAIT_ALARM_S while it lasts. Review 27 / 46: a gate that is closed on every round would keep
        the engine unarmed silently."""
        now = time.monotonic()
        if self._wait_t0 is None:
            self._wait_t0 = now
        self._wait_n += 1
        self._wait_by[why] = self._wait_by.get(why, 0) + 1
        dt = now - self._wait_t0
        if self._wait_n < SELFTEST_WAIT_ALARM_N and dt < SELFTEST_WAIT_ALARM_S:
            return
        if self._wait_alarm_t is not None and now - self._wait_alarm_t < SELFTEST_WAIT_ALARM_S:
            return
        self._wait_alarm_t = now
        self.wait_alarms += 1
        logger.warning("%s SELFTEST STARVED stage=tail: %d decode rounds over %.0f s without a self-test (by=%s) -- no key can arm while "
                       "this lasts (alarm at %d rounds or %.0f s; FLLIPER_FORMHP_CXXLOOP_WAIT_ALARM_N / _S)", MARK, self._wait_n, dt,
                       ",".join(f"{k}:{v}" for k, v in sorted(self._wait_by.items())), SELFTEST_WAIT_ALARM_N, SELFTEST_WAIT_ALARM_S)

    def _wait_reset(self) -> None:
        self._wait_n, self._wait_t0, self._wait_by, self._wait_alarm_t = 0, None, {}, None

    @staticmethod
    def _note_invalid_site(rec: Any, readlog: Any) -> None:
        """Condition C: the read log's verdict on where the capture went invalid, kept on the recorder for the FAIL line."""
        try:
            if readlog is not None and hasattr(readlog, "invalid_site"):
                rec.invalid_site = readlog.invalid_site()
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _arm_masks(self) -> List[torch.Tensor]:
        ak = self._ak()
        arm = getattr(ak, "arm", None) if ak is not None else None
        return [m for m in (getattr(arm, "masks", None) or []) if isinstance(m, torch.Tensor)]

    @staticmethod
    def _masked_rows(ts: List[torch.Tensor]) -> int:
        return int(sum(int((t == 0).sum()) for t in ts))

    def _mask_putback(self, sh: Dict[str, Any]) -> Tuple[int, int, bool]:
        """(narrowed rows in the pre-run snapshot, narrowed rows now, put-back held) over the adaptive-K row masks the sweep holds."""
        pre, now, held = 0, 0, True
        for (n, t), p in zip(sh.get("small", []), sh.get("small_pre", [])):
            if n.startswith("adaptive_k.arm.masks"):
                pre += self._masked_rows([p])
                now += self._masked_rows([t])
                held = held and _bits_equal(t.detach(), p)
        return pre, now, held

    def _mask_at_rest(self, e: Entry, where: str, putback: Optional[Tuple[int, int, bool]]) -> Optional[str]:
        """Review 46 (A): after the self-test (pass or rollback) every row mask must be at rest -- all ones, as ``after_accept`` leaves it; a
        narrowed mask left behind would cut the next full-width verify. One MASKCHECK line per self-test of a narrow key (or whenever a mask is
        left narrowed); a left mask is put to rest and returned as the FAIL reason."""
        masks = self._arm_masks()
        if not masks:
            return None
        left = self._masked_rows(masks)
        narrow = bool(e.key[3]) if len(e.key) > 3 else False
        if left == 0 and not narrow:
            return None
        pb = (f"pre-run narrowed rows {putback[0]}, after the put-back {putback[1]}, put-back {'held' if putback[2] else 'NOT held'}"
              if putback is not None else "put-back not reached")
        if left == 0:
            logger.info("%s MASKCHECK stage=tail key=%s (%s): %s; masks at rest after the self-test", MARK, _key_str(e.key), where, pb)
            return None
        for m in masks:
            m.fill_(1)
        ak = self._ak()
        try:
            ak.arm.armed, ak.narrowed = False, False
        except Exception:  # noqa: BLE001
            pass
        why = f"row mask LEFT NARROWED after the self-test ({where}): {left} masked row(s) ({pb}); masks put to rest"
        logger.error("%s MASKCHECK FAIL stage=tail key=%s: %s", MARK, _key_str(e.key), why)
        return why

    def _record_failed(self, e: Entry, rec: Any, exc: BaseException, retired: bool = False,
                       shared_retired: Optional[bool] = None) -> None:
        """A recording that raised. The stretch's own exception is the cause (the recorder keeps it with its file:line). The stage stops for
        the process after MAX_RECORD_FAILURES failed recordings, and -- at once -- when a capture ended INVALID and cost the SHARED capture pool
        a retirement (formhp_commit_graph._TorchGraph, at most 8 per device before every graph capture there is refused: that budget belongs
        to the verify / commit / draft graphs).

        formhp-cxxtailon-1102 (NF 26a8d41081, boot_..._1102_145213: ONE bs1 key's capture ended invalid -- ``#1006 ... CUDA error:
        operation failed due to a previous error during capture`` -- and ``stage=tail OFF for this process: a recording invalidated its capture``
        took every other key with it; the same in 230v/230w/230x): since a4113e560 the recordings capture into their OWN pool, an invalid
        recording retires that pool only (``drop_recording_pool``: the next recording takes a fresh pool + anchor, the side stream and the
        generator are recovered by ``_TorchGraph._recover``) and the shared pool's count does not move (that boot: ``pool retired (0/8)``). With
        the chain token guard on (the -1 embedding fault behind formb230b/c cannot happen) such a failure costs its KEY, counted towards
        MAX_RECORD_FAILURES like any other. ``shared_retired`` None = not known apart: an invalid capture then counts as a shared retirement
        (the conservative old rule). Guard off / ``FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION=0``: every invalid capture stops the stage, as before."""
        why = getattr(rec, "failed", None) or f"{type(exc).__name__}: {exc}"
        cap = getattr(rec, "capture_error", None)
        # Q1 M1: the retirement count decides (a capture_end in nested() / engine_ops() or a capture_begin retires a pool too,
        # and arrives here as an ordinary exception of the stretch); the recorder's own markers stay as a second source
        invalid = retired or cap is not None or str(why).startswith("capture invalid")
        shared = bool(retired) if shared_retired is None else bool(shared_retired)
        isolate = _chain_guard_on() and key_isolation_on()
        # formhp-capgate-ab-1103 (B, review F-a): the failure that earns the key its traced retry is NOT charged -- a key costs at most ONE
        # recording failure towards MAX_RECORD_FAILURES, as before the retry existed (charged twice, 3 deterministically invalid keys would
        # have turned the stage off for every key)
        retry = bool(invalid and isolate and not shared and not e.trace_retry_used and rrd.invalid_trace_on()
                     and e.invalid_n < invalid_retries())
        if not retry:
            self.record_failures += 1
        # formb230b/c: the next recording after ANY failed one took the rank down -- the chained draft's -1 embedding (formhp-cxxbadtok-1101);
        # with the chain token guard on that fault cannot happen, so a failed recording costs its key only
        site = getattr(rec, "invalid_site", None) if invalid else None   # formhp-cxxtailon-1102 (review 46, C): the cause, not only the echo
        gate = f" [{rec.gate_note()}]" if hasattr(rec, "gate_note") else ""   # formhp-capgate-ab-1103 (B): the recording's duration
        if invalid:   # formhp-capgate-cover-1103: name the suspects at once (held-off calls, gate cost counters, the threads working right now)
            try:
                from flliper.srt import formhp_capture_gate as _cg_diag

                gate += " " + _cg_diag.diag_text()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        msg = (f"recording failed: {why}" + (f" [capture_end: {cap}]" if cap else "") + (f" [invalid at: {site}]" if site else "") + gate
               + (" (invalid capture in the recordings' own pool: this key only)" if invalid and isolate and not shared else "")
               + (f" [invalid_n={int(e.invalid_n)}/{int(invalid_retries())} retries used before this failure, trace_retry_used={int(bool(e.trace_retry_used))}]"
                  if invalid else ""))   # review s51-s54 L1 (§52): the retry counter in the line, per key
        if retry:
            # formhp-capgate-ab-1103 (B): ONE traced retry for a key whose own-pool capture went INVALIDATED (sporadic: 2 of ~11 bs1/narrow
            # recordings) -- the retry runs the InvalidTrace, which names the invalidating call if it strikes again, and the key may arm
            # (a second invalid recording kills it as before; the pool, the side stream and the generator were recovered like for any key)
            e.trace_retry_used, e.trace_next = True, True
            e.invalid_n += 1
            e.state, e.seen = "warm", max(int(e.seen), int(self.warmup))
            self._drop_program(e)
            logger.error("%s SELFTEST INVALID stage=tail key=%s (one traced retry on a later round, InvalidTrace on): %s", MARK, _key_str(e.key), msg)
            self._no("selftest_retry_traced")
        else:
            self._kill(e, msg, stage_off=not _chain_guard_on())
        if (invalid and (shared or not isolate)) or self.record_failures >= MAX_RECORD_FAILURES:
            self.disabled = ("a recording invalidated its capture (a shared graph pool retired)" if invalid and (shared or not isolate)
                             else f"{self.record_failures} recordings failed")
            logger.error("%s stage=tail OFF for this process: %s -- every round runs the Python stretch", MARK, self.disabled)
            self._drop_all()

    def _kill(self, e: Entry, why: str, stage_off: bool = True) -> None:
        """This key stays on the Python stretch. ``stage_off``: whether the whole stage stops for the process -- True for anything that touched a
        recording or the engine (formb230c: a second recording after a failed one took the rank down), False (formhp-cxxfix2-1101, formb230o: one
        bs2 key refused took bs1 with it, never tested) for a refusal BEFORE anything was recorded (no capture touched). A clean refusal INSIDE a
        recording stays stage-off (formb230b / 230c: a second recording after a failed one took the rank down; test_formhp_cxxloop_1029).
        ``FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION=0`` = every kill stops the stage, as before."""
        e.state = "dead"
        e.dead = why
        self._drop_program(e)
        logger.error("%s SELFTEST FAIL stage=tail key=%s (this key stays on the Python stretch): %s", MARK, _key_str(e.key), why)
        self._no("selftest_fail")
        # formb230c (first key: "the recording planned no draft wrapper", NOT the rollback path): the stage stayed on, the
        # next key's recording captured an empty graph and the host rank died in a device fault right after it (GPU coredump,
        # SIGABRT) -- the same as both 230b boots. No self-test passed on any boot of the night; a second recording after a failed one
        # is what kills the rank. Any failed self-test turns the stage off for the process (230a did so through OVERWRITTEN).
        if not self.disabled and (stage_off or not key_isolation_on()):
            self.disabled = f"a self-test failed ({_key_str(e.key)}): no further key is recorded in this process"
            logger.error("%s stage=tail OFF for this process: %s -- every round runs the Python stretch", MARK, self.disabled)
            self._drop_all()


# ---- formhp-feffect-1102 FEATURE-EFFECT name=cxxloop-tail -------------------------------------------------------------------------------
#: hypothesis: an armed round's scheduler-thread time for the post-verify stretch <= 1 ms (the Python stretch: 5.9-8.0 ms median a round,
#: boot 145213 FORMHP-DSTEP a_pred..x_chain); physics unknown (review 65: no measured floor of an armed round's host work -- the engine's own
#: issue time runs on the engine thread, not here); the stage has an effect only when the rounds run on the engine -- none = NO_EFFECT, under
#: half = IMPL_GAP with the reasons named
FE_NAME = "cxxloop-tail"
FE_TARGET_MS, FE_PHYSICS_MS = 1.0, None


def invalid_retries() -> int:
    """§52 ``FLLIPER_FORMHP_CXXLOOP_INVALID_RETRIES`` (4): INVALIDATED recordings per key that get a traced retry (a PASS between two of them
    re-arms the retry; past the bound the key dies as before). 1 = the old one-retry-per-key rule."""
    try:
        return max(0, int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_INVALID_RETRIES", "") or 4)))
    except ValueError:
        return 4


def trace_reader_s() -> float:
    """formhp-capgate-ab-1103 (B): ``FLLIPER_FORMHP_CXXLOOP_TRACE_READER_S`` (5.0): the foreign calls' wait bound while a TRACED recording holds the
    capture gate (the trace lengthens the hold by ~2-3 us per return event; the default reader bound of 2 s must not let a waiting call overrun
    into the capture under diagnosis). A flat value, not derived from a measured hold (review F-b, optional): no traced hold has been measured
    yet -- an untraced recording held tens of ms, ~1e5 traced return events add <= 0.3 s, so 5 s keeps a >10x margin, and it is paid at most
    once per key (the one traced retry). The INVALID / FAIL / CAPTURE-GATE lines now carry each hold's ms (``Recorder.gate_note``): the value
    can be calibrated from the first traced boot."""
    try:
        return max(0.0, float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_TRACE_READER_S", "") or 5.0))
    except ValueError:
        return 5.0


def _fe_verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    eng = int(f.seen.get("metric", 0))
    py = int(f.counters.get("python", 0))
    whys = sorted(((k[4:], int(v)) for k, v in f.counters.items() if k.startswith("why:")), key=lambda kv: -kv[1])[:3]
    by = ",".join(f"{k}:{v}" for k, v in whys) or "-"
    share = eng / (eng + py) if eng + py else 0.0
    extra = f"engine_rounds={eng} python_rounds={py} engine_share={share:.2f} python_by={by}"
    if eng == 0:
        return "NO_EFFECT", f"no round ran on the engine (python by {by})", extra
    if share < 0.5:
        return "IMPL_GAP", f"only {share:.0%} of the rounds on the engine (python by {by})", extra
    v, why = fe.default_verdict(f)
    return v, why, extra


def _fe_register():
    from flliper.srt import feature_effect as fe

    return fe.register(FE_NAME, "host_ms_per_engine_round", FE_TARGET_MS, FE_PHYSICS_MS, cost="engine_thread+recordings_vram",
                       physics_src="unknown(no_measured_floor_of_an_armed_round's_host_work)", verdict_fn=_fe_verdict)


def _fe_count(why: str) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _fe_register()
        fe.count(FE_NAME, "python")
        fe.count(FE_NAME, "why:" + str(why))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fe_observe_x(kind: str, ms: float) -> None:
    """S5: the stage's own host ms of a round, by kind (FE ``cxxloop-tail`` components ``x_cxx_ms_armed`` / ``_test`` / ``_idle``)."""
    try:
        from flliper.srt import feature_effect as fe

        _fe_register()
        fe.observe(FE_NAME, max(0.0, float(ms)), f"x_cxx_ms_{kind}")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fe_engine(host_ms: float) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _fe_register()
        fe.observe(FE_NAME, float(host_ms))
    except Exception:  # noqa: BLE001
        pass


# ---- formhp-cxxnopy-1105: a Python round is a DEFECT
# -- never silent: its own line (the first of every reason at once, then one summary per
# PY_DEFECT_EVERY Python rounds) and FEATURE-EFFECT ``cxxloop-python`` (metric = share of the decode rounds that ran the stretch in Python,
# target 0, physics 0).
# formhp-pyshare-1109 (entkopplung-stand-7xb2-1109 P1): the share is now COUNTED, not observed per Python round -- py_live / (py_live + eng_tail +
# run), the C++ RUN rounds included (formhp_pyshare); a round of a batch that carries a CXXWARM rid (the boot's own recording / capturing /
# self-test phases, a Python round by design before READY -- the scheduler counts them apart as warm_fallbacks, §62) is ``py_warm``: one INFO line
# per reason and boot, no DEFECT line, no share.
PY_FE = _pyshare.PY_FE
PY_DEFECT_EVERY = int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_DEFECT_EVERY", "64") or 64))
_PY_DEFECT: Dict[str, Any] = {"n": 0, "by": {}, "said": set(), "warm": 0, "warm_by": {}, "warm_said": set()}


def _ctx_is_warm(c: Any) -> bool:
    """The round's batch carries a request of the boot's CXXWARM phases (the rule of ``_warm_batch`` in formhp_round_run_sched)."""
    try:
        from flliper.srt import formhp_cxxwarm as _cw

        return any(_cw.is_warm_rid(getattr(r, "rid", None)) for r in (getattr(getattr(c, "batch", None), "reqs", None) or ()))
    except Exception:  # noqa: BLE001
        return False


def python_round_defect(why: str, rank: int = 0, warm: bool = False, what: Optional[Callable[[], Tuple[str, str]]] = None) -> None:
    """One decode round ran the post-verify stretch in Python (``why`` = the tail's reason; ``what``: the field, class or value behind it and the request that brought it, asked only when the
    line is printed). ``warm`` (the batch carries a CXXWARM rid): counted as
    ``py_warm`` with one INFO line per reason, no DEFECT; else ``FORMHP-CXXLOOP DEFECT python_round`` and ``py_live``."""
    d = _PY_DEFECT
    if warm:
        d["warm"] += 1
        d["warm_by"][why] = d["warm_by"].get(why, 0) + 1
        _pyshare.note_python_round(warm=True)
        if why not in d["warm_said"]:
            d["warm_said"].add(why)
            logger.info("%s python_round warm reason=%s n=%d total=%d rank=%d (a round of the boot's own CXXWARM phases: Python by design before READY, "
                        "counted as py_warm in FEATURE-EFFECT %s, not a DEFECT; the scheduler's count of them is warm_fallbacks)",
                        MARK, why, d["warm_by"][why], d["warm"], int(rank), PY_FE)
        return
    d["n"] += 1
    d["by"][why] = d["by"].get(why, 0) + 1
    _pyshare.note_python_round(warm=False)
    if why not in d["said"] or (PY_DEFECT_EVERY > 0 and d["n"] % PY_DEFECT_EVERY == 0):
        d["said"].add(why)
        try:
            it, rid = what() if what is not None else ("-", "-")
        except Exception as exc:  # noqa: BLE001 -- the line stands without it
            it, rid = f"n/a:{type(exc).__name__}", "-"
        logger.error("%s DEFECT python_round reason=%s n=%d total=%d rank=%d by=%s what=%s rid=%s (a decode round in Python: the fallback is excluded; "
                     "FEATURE-EFFECT %s target 0)", MARK, why, d["by"][why], d["n"], int(rank),
                     ",".join(f"{k}:{v}" for k, v in sorted(d["by"].items())), it, rid, PY_FE)


def reset_defect_for_tests() -> None:
    _PY_DEFECT.update(n=0, by={}, said=set(), warm=0, warm_by={}, warm_said=set())
    _pyshare.reset_for_tests()


def for_worker(worker) -> Optional[CxxTail]:
    """The stage of this worker (made on first use), or None (switched off / not the Form B solo host's DFLASH worker)."""
    t = worker.__dict__.get("_cxx_tail_stage")
    if t is not None:
        return t if t is not False and t.disabled is None else None
    if not rl.enabled() or not rl.stage_on("tail") or not torch.cuda.is_available():
        worker.__dict__["_cxx_tail_stage"] = False  # decided once per process (the switches are read at the first decode round)
        return None
    if getattr(worker, "_solo_is_shadow", False) or getattr(worker, "_solo_pool_mapper", None) is None:
        worker.__dict__["_cxx_tail_stage"] = False
        return None
    t = CxxTail(worker, rank=int(getattr(worker, "tp_rank", 0)))
    worker.__dict__["_cxx_tail_stage"] = t
    logger.info("%s stage=tail armed for selftest (FLLIPER_FORMHP_CXXLOOP_TAIL=1; warmup %d rounds per key)", MARK, t.warmup)
    return t
