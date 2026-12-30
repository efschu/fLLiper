# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXRUN S2b part (1) (cxx-dauerschleife-1105 §8): the DFlash VERIFY START as a recorded program, self-tested WITHOUT running
the verify twice.

Why not the tail's self-test. The tail / E3 self-test runs the stretch in Python, puts the state back, runs the engine on the same
inputs and compares bytes. For the Form B verify that would replay the verify graph twice -- every replay is a protocol round of the
two 3080 peers (PEERLOOP via door / round words): one peer round too many = desync or hang. So:

* RECORD (round N, after Python's own verify launch of that round): the verify start -- ``_verify_prep`` (DFlashVerifyInput +
  ``prepare_for_verify``) and the target forward (``DecodeCudaGraphRunner.execute``: ``load_batch`` = the graph's static inputs +
  attention metadata, then the replay) -- runs once more inside a :class:`formhp_round_record.Recorder` on the key's STATICS (the
  per-round tensors ``batch.seq_lens`` / ``batch.req_pool_indices``). Nothing executes: the prep kernels land in captured segments, the
  verify graph's replay becomes ONE nested op (full_cuda_graph_backend), the window's host halves are skipped while recording
  (decode_cuda_graph_runner). A host value baked into the recording is refused by :class:`formhp_record_reads.HostInputFence` (named
  site); no nested verify graph = ``no_verify_graph``.
  The program is split: PREP = every op before the nested verify graph; VERIFY = the nested op.
* CHECK (the next ``FLLIPER_FORMHP_CXXRUN_PREP_CHECKS`` rounds of the key, 2): Python's own prep writes the graph's static inputs
  (``load_batch``); right there, BEFORE the replay, :func:`after_load` snapshots the compare set (the runner's input buffers + the
  attention backend's tensors up to ``SNAP_CAP_MIB``), copies the live per-round tensors into the statics, runs PREP as one engine
  COMMAND on the forward stream (it rewrites the same buffers), synchronizes (check rounds only, like every self-test round) and
  compares byte for byte. Equal -> the check counts; different -> the Python bytes are put back BEFORE the replay (the verify reads
  Python's inputs: the round stays correct), the key dies with the first differing buffer named. Either way the verify replays ONCE.
* After the checks the key's prep is PASS: :meth:`DfFull.parts` hands (prep ops, verify op, keep) to the full-round composition
  (part 2, ``formhp_round_run.full_round_body``).

Named refusals per key / round (``FORMHP-CXXRUN stage=full ... by=``): grammar, logprob, sampling_adjust (penalties / custom
processor / vocab mask / logit bias: host-driven verify logits adjustments), ple_host (a host-staged PLE round; the autonomous stage
of the boot profile runs in the RUN), eager (no decode graph), recording failures (the recorder's text), check FAIL (the buffer). Switch ``FLLIPER_FORMHP_CXXRUN_FULL``
(default ON, under ``FLLIPER_FORMHP_CXXLOOP_RUN``), ``FLLIPER_FORMHP_CXXRUN_PREP_WARMUP`` (4 Python rounds per key first).
"""

from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative.formhp_segment_graph import bytes_equal_chunked as _eq_chunked  # formhp-eqchunk-1121: the self-test's compare in pieces

logger = logging.getLogger(__name__)

MARK = "FORMHP-CXXRUN"
SNAP_CAP_MIB = 64.0
_SNAP_DEVICE = "cuda"  # the CPU tests compare host tensors
NESTED_PREFIX = "graph."
#: S5 (regression-boots-1105.md): a recorded key's check waits at most this many rounds OF ITS BATCH SIZE that cannot check it (another graph
#: key / dtype / item count), then it dies by name; rounds of other batch sizes cost nothing (§15c)
MAX_CHECK_WAITS = int(float(os.environ.get("FLLIPER_FORMHP_CXXRUN_MAX_CHECK_WAITS", "256") or 256))
#: §14c: a key's recording may be deferred (a property of the round) at most this many times, then it dies by name
MAX_DEFERS = int(float(os.environ.get("FLLIPER_FORMHP_CXXRUN_MAX_DEFERS", "8") or 8))
#: the engine's program slots (bs32-1110 A1: ONE source, formhp_round_loop): the tail counts up from 0, the prep programs take
#: PREP_PID_BEGIN..PREP_PID_END-1 (80..119), the full-round programs of formhp_df_run the range after it (S2b (2) §9.6)
PREP_PID_BEGIN, PREP_PID_END = rl.PREP_PID_BEGIN, rl.PREP_PID_END


def stage_on() -> bool:
    return rl.stage_on("run") and rl._on("FLLIPER_FORMHP_CXXRUN_FULL")


def _int_env(name: str, default: int) -> int:
    try:
        return int(float(rl._env(name, str(default))))
    except ValueError:
        return default


@dataclass
class Entry:
    key: tuple
    state: str = "warm"          # warm -> checking -> pass | dead
    seen: int = 0
    checks_left: int = 0
    passes: int = 0
    check_waits: int = 0  # S5: rounds the pending check waited for a round of the key's shape
    defers: int = 0  # §14c: deferred recordings (RecordDeferred: capture gate busy, a growth inside the recording, ...)
    retried: bool = False  # §15: the one retry after an invalidated capture is used
    dead: Optional[str] = None
    pid: int = -1
    stamp: int = 0  # bs32-1110 A1: record order (slot recycling)
    prep: List[Any] = field(default_factory=list)
    verify: List[Any] = field(default_factory=list)
    keep: List[Any] = field(default_factory=list)
    statics: List[torch.Tensor] = field(default_factory=list)
    #: S2b (2): the attribute name of every static, in order (seq_lens, req_pool_indices, then the caller's extra items: bonus_tokens,
    #: mamba_track_indices) -- formhp_df_run chains the previous round's device outputs into them by name
    static_names: List[str] = field(default_factory=list)
    runner: Any = None
    rec: Any = None              # the recorder (its host sets are re-applied per RUN round, formhp_df_run)


def snap_set(runner: Any) -> List[Tuple[str, torch.Tensor]]:
    """The compare set of the verify graph's inputs: every tensor of ``runner.buffers`` and of the attention backend (depth 1, CUDA,
    contiguous), largest first excluded beyond ``SNAP_CAP_MIB`` (a KV pool is no graph input written by the prep)."""
    out: List[Tuple[str, torch.Tensor]] = []
    seen = set()

    def walk(prefix: str, obj: Any) -> None:
        if obj is None:
            return
        d = getattr(obj, "__dict__", None)
        if not isinstance(d, dict):
            return
        for k, v in list(d.items()):
            ts = [(f"{prefix}.{k}", v)] if isinstance(v, torch.Tensor) else (
                [(f"{prefix}.{k}[{i}]", x) for i, x in enumerate(v) if isinstance(x, torch.Tensor)] if isinstance(v, (list, tuple)) else [])
            for name, t in ts:
                if t.device.type == _SNAP_DEVICE and t.is_contiguous() and t.numel() > 0 and t.data_ptr() not in seen:
                    seen.add(t.data_ptr())
                    out.append((name, t))

    walk("buffers", getattr(runner, "buffers", None))
    walk("attn", getattr(runner, "attn_backend", None))
    out.sort(key=lambda nt: nt[1].numel() * nt[1].element_size())
    cap, tot, keep = SNAP_CAP_MIB * 2**20, 0, []
    for name, t in out:
        nb = t.numel() * t.element_size()
        if tot + nb > cap:
            break
        tot += nb
        keep.append((name, t))
    return keep


def _sync(eng: Any) -> None:
    drv = getattr(eng, "driver", None)
    if callable(getattr(drv, "drain", None)):
        drv.drain()  # the host-simulated stream (CPU tests)
    else:
        torch.cuda.current_stream().synchronize()


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


class DfFull:
    def __init__(self, worker: Any, engine_fn: Callable[[], Optional[Any]]):
        self.w = worker
        self.engine_fn = engine_fn
        self.entries: Dict[tuple, Entry] = {}
        #: §15b (230dd: prep:bs4 RECORDED + 1 check, then prep:bs1 RECORDED and took the ONE pending slot -- bs4 stayed in
        #: ``checking`` without a check round until the CXXWARM BOOT FAIL by=checking): EVERY recorded key in ``checking``, by key; a
        #: verify round checks the key of its own shape (:meth:`after_load`), the others count a wait
        self.checking: Dict[tuple, Entry] = {}
        self.warmup = _int_env("FLLIPER_FORMHP_CXXRUN_PREP_WARMUP", 4)
        self.checks = max(1, _int_env("FLLIPER_FORMHP_CXXRUN_PREP_CHECKS", 2))
        self.counts: Dict[str, int] = {}
        self._said: set = set()
        self._pid = PREP_PID_BEGIN  # the tail's programs count up from 0; the full-round stage keeps its own range of the engine's slots (formhp_round_loop)
        self._stamp = 0  # bs32-1110 A1: record order of the prep programs (the slot recycling takes the least recent first)
        #: S2b (2): the live per-round tensors of the CURRENT round (aligned with the key's statics) + extra compare buffers (the
        #: worker's block-prep outputs), set by the worker before its verify launch while a check is pending (:meth:`set_live`)
        self.live_now: Optional[List[Any]] = None
        self.compare_extra: List[Tuple[str, torch.Tensor]] = []

    @property
    def pending(self) -> Optional[Entry]:
        """A key in ``checking`` (the oldest), else None -- the worker hands the round's live tensors only while one exists."""
        for e in self.__dict__.setdefault("checking", {}).values():
            return e
        return None

    @pending.setter
    def pending(self, e: Optional[Entry]) -> None:
        tab = self.__dict__.setdefault("checking", {})
        if e is None:
            tab.clear()
        else:
            tab[e.key] = e

    def checking_for(self, bs: int) -> bool:
        """Review M2 (06.11.): a key of this batch size is in ``checking`` (its first static's rows == bs) -- the worker prepares the
        round's live tensors / compare buffers only then (a key of a bs that never returns costs nothing and holds no buffer)."""
        for e in self.__dict__.get("checking", {}).values():
            if e.state == "checking" and e.statics and _rows(e.statics[0]) == int(bs):
                return True
        return False

    def _done(self, e: Entry) -> None:
        """``e`` left ``checking`` (pass / dead): out of the table; the runner's lookup goes when no key of it checks any more."""
        if self.checking.get(e.key) is e:
            del self.checking[e.key]
        if e.runner is not None and not any(o.runner is e.runner for o in self.checking.values()) and _PENDING.get(id(e.runner)) is self:
            _PENDING.pop(id(e.runner), None)

    # ---- refusals ---------------------------------------------------------------------------------------------------------------
    def _no(self, by: str) -> Optional[str]:
        self.counts[by] = self.counts.get(by, 0) + 1
        if by not in self._said:
            self._said.add(by)
            logger.info("%s stage=full OFF by=%s (today's verify start for these rounds)", MARK, by)
        return by

    def refusal(self, batch: Any, ple_stage: Any = None, ak_widths: Any = None, adjust_noop: bool = True,
                can_graph: bool = True) -> Optional[str]:
        """S2b (PLE / sampling / adaptive K in the RUN, design rules §3d: no refusal for the normal case of the boot profile):
        * sampling (temperature / top-k / top-p) is no refusal -- the verify start does not depend on it, the sampling accept + round
          RNG live in the recorded tail; only verify logits ADJUSTMENTS (penalties, custom processor, vocab mask, logit bias) are host-
          state-driven per round: ``sampling_adjust``;
        * the autonomous PLE stage (fnFL2 H73, the profile's PLE_STAGE_AUTONOMOUS=1) is no refusal -- formhp_ple_run posts it per RUN
          round; a HOST-staged PLE round (H40/H69: the scheduler thread hashes + preads per round) is ``ple_host``;
        * a narrowed adaptive-K window is no refusal -- the prep does not read the widths, the RUN arms the frozen row mask per round."""
        if getattr(batch, "has_grammar", False):
            return self._no("grammar")
        if getattr(batch, "return_logprob", False):
            return self._no("logprob")
        if not adjust_noop:
            return self._no("sampling_adjust")
        if ple_stage is not None and getattr(ple_stage, "dead", False):
            # formhp-plegate-weg-c-1110: stages exist, none alive -- the verify graph gathers un-armed (go 0, HMM): Python rounds warm it per round
            return self._no("ple_dead")
        if ple_stage is not None and not getattr(ple_stage, "autonomous", False):
            return self._no("ple_host")
        if not can_graph:
            return self._no("eager")
        return None

    # ---- record (after Python's own verify launch of a round) -----------------------------------------------------------------
    def set_live(self, live: List[Any], compare_extra: Optional[List[Tuple[str, torch.Tensor]]] = None) -> None:
        """S2b (2): the round's live per-round tensors in the order of the key's statics (seq_lens, req_pool_indices, the extra items) and
        the worker buffers the PREP rewrites beside the graph inputs (block ids / positions / verify slots / draft block) -- the check
        copies ``live`` into the statics and compares ``compare_extra`` too. The worker calls it only while a check is pending."""
        self.live_now = list(live)
        self.compare_extra = list(compare_extra or [])

    def after_verify(self, key: tuple, batch: Any, runner: Any, record_fn: Callable[[], Any], round_no: int,
                     overrides: Optional[List[Tuple[Any, str, Any]]] = None,
                     extra_items: Optional[List[Tuple[Any, str]]] = None) -> None:
        e = self.entries.get(key)
        if e is None:
            e = self.entries[key] = Entry(key)
        if e.state != "warm":
            return
        e.seen += 1
        if e.seen <= self.warmup:
            return
        eng = self.engine_fn()
        if eng is None:
            self._no("engine")
            return
        from flliper.srt.speculative import formhp_record_reads as rrd
        from flliper.srt.speculative import formhp_round_record as rrec

        items = [(batch, "seq_lens"), (batch, "req_pool_indices"), *(extra_items or ())]
        live = [getattr(o, a, None) for o, a in items]
        if not all(isinstance(t, torch.Tensor) for t in live):
            self._kill(e, "per-round input is not a tensor")
            return
        e.statics = [torch.empty_like(t) for t in live]
        e.static_names = [a for _o, a in items]
        torch._foreach_copy_(e.statics, live)
        swaps = []
        rec = rrec.Recorder("df-prep", round_no=round_no, ring=getattr(getattr(eng, "cfg", None), "ring", 8) or 8)
        try:
            for (o, a), s in zip(items, e.statics):
                swaps.append((o, a, getattr(o, a)))
                setattr(o, a, s)
            for o, a, v in overrides or ():  # host lists the recording must not see (GPU-only prep path, like E3)
                if o is not None and hasattr(o, a):
                    swaps.append((o, a, getattr(o, a)))
                    setattr(o, a, v)
            readlog = None
            if rrd.invalid_trace_on():
                try:   # §101 (Fix 9 of vram-budget-5090-1106.md): 3 of 7 boots lost the FIRST stage=full recording of a width to "previous error during capture", the retry always passed and
                    # nothing named the invalidating call: the read log + InvalidTrace of the tail recorder run beside this recording too (boot / warm-up only, once per key)
                    readlog = rrd.ReadLog(rrd.NameMap().finish(), lambda: int(getattr(rec, "_seg", 0)), probe=rrd.capture_status, peek=rrd.peek_error,
                                          trace=rrd.InvalidTrace())
                except Exception:  # noqa: BLE001 -- an instrument
                    readlog = None
            with rec, (readlog if readlog is not None else contextlib.nullcontext()), rrd.HostInputFence():
                record_fn()
        except Exception as exc:  # noqa: BLE001 -- a recording failure costs this key, never the round
            rec.undo_host_sets()
            _site = ""
            try:
                _rl = locals().get("readlog")
                if _rl is not None:
                    _site = " | INVALIDATING-CALL " + _rl.invalid_site()
            except Exception:  # noqa: BLE001 -- an instrument
                _site = ""
            if isinstance(exc, rrec.RecordDeferred) and getattr(rec, "capture_error", None) is None:
                # §14c (230da: "record: RecordDeferred: capture gate busy" killed prep:bs2 -> CXXWARM BOOT FAIL): a refusal of THIS
                # ROUND (raised before any CUDA call of the capture) -- the key stays warm past its warm-up and records again on a later round,
                # as the tail does (formhp_cxx_tail._defer); at most MAX_DEFERS, then dead by name
                e.defers += 1
                if e.defers > MAX_DEFERS:
                    self._kill(e, f"locked: {e.defers - 1} deferred recordings (FLLIPER_FORMHP_CXXRUN_MAX_DEFERS), last: {exc}")
                    return
                e.seen = max(int(e.seen), int(self.warmup))
                e.statics = []
                e.static_names = []
                self._no("defer")
                if "defer_line" not in self._said:
                    self._said.add("defer_line")
                    logger.info("%s stage=full DEFERRED key=%s: %s -- a property of this round, not of the key: it records again on a later "
                                "round (no failure charged; at most %d)", MARK, key, exc, MAX_DEFERS)
                return
            msg = str(exc)
            if ("previous error during capture" in msg or "capture invalid" in msg or getattr(rec, "capture_error", None) is not None) \
                    and not e.retried:
                # §15 (230dc: prep:bs1 "fwl_copies: input D2D: CUresult 901 (operation failed due to a previous error during
                # capture)", right behind the first-use Triton module loads of the bs1 kernels -- a cold module load invalidates any capture
                # running beside it, once): ONE retry on a later round (as the tail's traced retry), then dead as before
                e.retried = True
                e.seen = max(int(e.seen), int(self.warmup))
                e.statics = []
                e.static_names = []
                self._no("retry_invalid")
                logger.warning("%s stage=full RECORD INVALID key=%s (one retry on a later round): %s%s", MARK, key, msg.splitlines()[0] if msg else "", _site)
                return
            self._kill(e, f"record: {type(exc).__name__}: {msg.splitlines()[0] if msg else ''}{_site}")
            return
        finally:
            for o, a, v in reversed(swaps):
                setattr(o, a, v)
        rec.undo_host_sets()
        try:
            prog = rec.program()
        except Exception as exc:  # noqa: BLE001
            self._kill(e, f"program: {exc}")
            return
        idx = [i for i, op in enumerate(prog.ops) if op.kind == rl.OP_GRAPH and str(op.name).startswith(NESTED_PREFIX)]
        if len(idx) != 1:
            self._kill(e, "no_verify_graph" if not idx else f"{len(idx)} nested graphs")
            return
        k = idx[0]
        if rec.words:
            self._kill(e, f"per-round words in the prep ({','.join(w.name for w in rec.words)})")
            return
        # the ops behind the nested verify graph (a post-replay read-done event of the WAR barrier) belong to the verify part
        e.prep, e.verify = list(prog.ops[:k]), list(prog.ops[k:])
        e.keep = [prog.keep, rec, e.statics]
        e.rec = rec
        p = rl.Program(keep=e.keep)
        for op in e.prep:
            p.add(op)
        pid = self._take_pid(e)
        if pid < 0:
            self._kill(e, f"no program slot (prep programs {PREP_PID_BEGIN}..{PREP_PID_END - 1} taken)")
            return
        e.pid = pid
        try:
            eng.set_program(e.pid, p)
        except Exception as exc:  # noqa: BLE001
            self._kill(e, f"install: {exc}")
            return
        e.runner = runner
        e.state = "checking"
        e.checks_left = self.checks
        self.checking[key] = e  # §15b: beside every other key still checking (never replaces one)
        _PENDING[id(runner)] = self
        logger.info("%s stage=full RECORDED key=%s prep_ops=%d (%s) -- checks=%d", MARK, key, len(e.prep), rec.describe(), self.checks)

    def _take_pid(self, e: Entry) -> int:
        """bs32-1110 A1: a prep program slot -- a fresh one while the range lasts, then (as formhp_df_run recycles its RUN slots) the slot of
        the least recently recorded entry whose program no check needs any more (state ``pass`` or ``dead``; a key in ``checking`` keeps its
        slot). The prep program of a passed key is only run by its check rounds (the RUN composes its own program from the prep ops), so the
        slot is free once the key left ``checking``; the entry keeps its state and gives up only the slot (``pid`` -1). -1 = none free."""
        self._stamp += 1
        e.stamp = self._stamp
        if self._pid < PREP_PID_END:
            self._pid += 1
            return self._pid - 1
        cands = [o for o in self.entries.values() if o is not e and o.pid >= 0 and o.state in ("pass", "dead")]
        if not cands:
            return -1
        old = min(cands, key=lambda o: o.stamp)
        pid, old.pid = old.pid, -1
        self.counts["slot_recycled"] = self.counts.get("slot_recycled", 0) + 1
        if self.counts["slot_recycled"] in (1, 10, 100, 1000):
            logger.info("%s stage=full slot recycled n=%d pid=%d from key=%s (state %s) for key=%s (%d prep slots %d..%d)", MARK,
                        self.counts["slot_recycled"], pid, old.key, old.state, e.key, PREP_PID_END - PREP_PID_BEGIN, PREP_PID_BEGIN,
                        PREP_PID_END - 1)
        return pid

    # ---- check (inside the runner's execute, after Python's load_batch, before the replay) -------------------------------------
    def after_load(self, runner: Any, batch: Any) -> None:
        cands = [e for e in self.checking.values() if e.runner is runner and e.state == "checking"]
        if not cands:
            return
        eng = self.engine_fn()
        if eng is None:
            return
        live = self.live_now if self.live_now is not None else [getattr(batch, "seq_lens", None), getattr(batch, "req_pool_indices", None)]
        self.live_now = None
        extra, self.compare_extra = self.compare_extra, []  # review M2: the round's buffers are not held past this round
        # §15b: the key of THIS round among every key in ``checking`` -- its statics' shapes = the live tensors' shapes, and its graph key
        # = the runner's replay key of this round (the worker's key carries str(runner._replay_graph_key)); every other key checking on
        # this runner waits for a round of its own (S5: decided BEFORE the snapshot, at most MAX_CHECK_WAITS rounds, then dead by name)
        gk = getattr(runner, "_replay_graph_key", _NO_GK)
        e = None
        for c in cands:
            if len(live) == len(c.statics) and all(isinstance(t, torch.Tensor) and t.shape == s.shape and t.dtype == s.dtype
                                                   for t, s in zip(live, c.statics)) \
                    and (gk is _NO_GK or len(c.key) < 3 or c.key[2] == str(gk)):
                e = c
                break
        rbs = _rows(live[0]) if live else -1
        for c in cands:
            if c is e:
                continue
            # §15c (230de: prep:bs5 recorded in a growbs phase, then 256 rounds of bs1-4 before the bs5 phase -> "locked", BOOT
            # FAIL): a wait is a round of the key's OWN batch size that still cannot check it (another graph key / dtype / item count). A
            # round of another batch size can never check the key -- it costs no budget: a key of a batch size that does not occur waits
            # without a limit until its rounds come (live as at boot)
            if rbs < 0 or rbs != _rows(c.statics[0] if c.statics else None):
                continue
            c.check_waits += 1
            if c.check_waits > MAX_CHECK_WAITS:
                self._kill(c, f"locked: {c.check_waits - 1} rounds of its batch size that could not check it (another graph key / dtype / items) (FLLIPER_FORMHP_CXXRUN_MAX_CHECK_WAITS)")
        if e is None:
            return
        named = snap_set(runner)
        seen = {int(t.data_ptr()) for _n, t in named}
        for n, t in extra:  # S2b (2): the block prep's outputs (worker buffers) beside the graph inputs
            if isinstance(t, torch.Tensor) and t.is_contiguous() and t.numel() > 0 and int(t.data_ptr()) not in seen:
                seen.add(int(t.data_ptr()))
                named.append((n, t))
        snap = [t.clone() for _n, t in named]
        torch._foreach_copy_(e.statics, live)
        res = eng.run_command(e.pid, 0)
        _sync(eng)  # check rounds only (a self-test round, like the tail's)
        if int(res.status) != rl.DONE:
            self._putback(named, snap)
            self._kill(e, f"engine: {eng.describe_error(res)}")
            return
        for (name, t), s in zip(named, snap):
            if not _eq_chunked(_bytes(t), _bytes(s)):   # formhp-eqchunk-1121: in pieces -- torch.equal built a mask as large as the buffer (62 MiB unbooked, the boot OOMs of 20./21.11.)
                self._putback(named, snap)  # the verify reads PYTHON's inputs: this round stays correct
                self._kill(e, f"check FAIL: {name} differs after the engine's prep")
                return
        e.checks_left -= 1
        e.passes += 1
        logger.info("%s stage=full SELFTEST CHECK PASS key=%s (%d buffers compared, %d left)", MARK, e.key, len(named), e.checks_left)
        if e.checks_left <= 0:
            e.state = "pass"
            self._done(e)
            logger.info("%s stage=full SELFTEST PASS key=%s: the verify start runs as engine ops (prep %d ops + the verify graph)", MARK, e.key,
                        len(e.prep))

    @staticmethod
    def _putback(named: List[Tuple[str, torch.Tensor]], snap: List[torch.Tensor]) -> None:
        torch._foreach_copy_([t for _n, t in named], snap)

    def _kill(self, e: Entry, why: str) -> None:
        e.state, e.dead = "dead", why
        self._done(e)
        self._no("key_dead")
        logger.warning("%s stage=full SELFTEST FAIL key=%s: %s -- the key keeps today's verify start", MARK, e.key, why)

    def parts(self, key: tuple) -> Optional[Tuple[List[Any], List[Any], List[Any], List[torch.Tensor]]]:
        """(prep ops, verify ops, keep, statics) of a PASSED key, else None."""
        e = self.entries.get(key)
        if e is None or e.state != "pass":
            return None
        return e.prep, e.verify, e.keep, e.statics

    def entry(self, key: tuple) -> Optional[Entry]:
        """S2b (2): the PASSED entry of ``key`` (statics by name, the recorder for its host sets), else None."""
        e = self.entries.get(key)
        return e if e is not None and e.state == "pass" else None


def for_worker(worker: Any) -> Optional[DfFull]:
    st = worker.__dict__.get("_cxx_df_full")
    if st is not None:
        return st or None
    if not stage_on() or not torch.cuda.is_available() or getattr(worker, "_solo_is_shadow", False):
        worker.__dict__["_cxx_df_full"] = False
        return None
    from flliper.srt.speculative import formhp_cxx_tail as ct

    def engine() -> Optional[Any]:
        t = ct.for_worker(worker)
        if t is None or not t._ensure_engine():
            return None
        return t.engine

    st = worker.__dict__["_cxx_df_full"] = DfFull(worker, engine)
    logger.info("%s stage=full ON (FLLIPER_FORMHP_CXXRUN_FULL; warmup %d, checks %d)", MARK, st.warmup, st.checks)
    return st


def active_for(runner: Any) -> Optional[DfFull]:
    """The stage whose check is pending on ``runner`` (one global lookup per verify replay when nothing is pending)."""
    return _PENDING.get(id(runner))


@contextlib.contextmanager
def no_check_on(runner: Any):
    """nemochonk-1223 (FORMHP-SHORT-READ): the verify replays inside are no decode rounds -- a check that waits for one of its batch size neither rewrites their inputs nor counts them as rounds that could
    not check it."""
    held = _PENDING.pop(id(runner), None)
    try:
        yield
    finally:
        if held is not None:
            _PENDING.setdefault(id(runner), held)


def _rows(t: Any) -> int:
    """The batch size of a per-round tensor (its first dimension), -1 for anything else."""
    return int(t.shape[0]) if isinstance(t, torch.Tensor) and t.dim() > 0 else -1


_PENDING: Dict[int, DfFull] = {}
_NO_GK = object()
