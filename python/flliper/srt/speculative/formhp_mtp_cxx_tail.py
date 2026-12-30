# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CXXLOOP stage TAIL for the MTP / NEXTN-EAGLE drafter (formhp-mtp-cxxtail-1105, D4 E2/E3).

Why. Under DFlash the C++ round engine runs ~99 % of the rounds' post-verify stretch with 0.7 ms host time a round (230bw
``FORMHP-CXXLOOP ... engine=40648 python=312``). Under MTP the whole round ran in Python: boot 230cv (23e70c1cf, MTP, int8) DSTEP bs1
wall 27.75 ms = d_fwd 2.65 + v_load 2.51 + v_replay/post ~1.1 + v_tail 3.75 + x_kv 2.01 + s_rest 10.62. Expected saving of this stage:
~3-6 ms a bs1 round (v_tail's accept + a_mamba + a_pub + x_kv as ONE engine command, GIL released).

E2 (this module's first half + ``EAGLEWorkerV2._mtp_round_tail``): the stretch accept (``_verify_accept``) -> FutureMap publish -> draft
extend (``_draft_extend_for_decode``; its MTP layer writes the round's K/V into the ring, ``formhp_mtp_ring.attend``) is ONE Python function
with a FIXED signature ``(batch, verify hand-over, on_publish, h58 clock) -> GenerationBatchResult``, bit-identical to the stretch it replaced
(AST digest, test_formhp_mtp_e2_round_tail_1105). :class:`MtpRoundCtx` is what the worker hands the stage; :func:`call_tail` adapts the
result to the stage's 4-tuple (out_tokens, commit, new_seq_lens, next_draft_input) with the full ``GenerationBatchResult`` riding along.
The MTP probes (what the self-test compares, row by row, host-checked indices only):

* the round's RING CELLS ``seat * CELLS + pos % CELLS`` for pos in [seq_len, seq_len + W) of every request (the draft extend's K/V rows;
  the draft KV pool's rows from the verify's out_cache_loc when the ring is off);
* accept_length / verified_id (``accept_lens`` / ``predict``), new_seq_lens, the bonus token;
* the draft extend's hidden state + its top-k pick (the next round's draft input);
* the GDN slots of the target (the base stage's ``_mamba_slots`` / ``_gdn_views``, unchanged).

E3 (:class:`MtpCxxTail`, below the E2 half): recording + self-test on the existing infrastructure (formhp_round_record.Recorder, formhp_round_loop.Engine,
formhp_cxx_tail.CxxTail's sweep / put-back / rollback / probe compare / key isolation / ring / VRAM booking): a subclass, not a copy; the
DFlash-specific pieces of the base are hooks with the DFlash body as default. MTP-specific:

* keys ``mtp/bs<n>/w<W>[/track][/sampling=target]`` -- greedy chain (topk 1), verify graphed, draft extend graphed, no grammar / logprob /
  hidden-state return, no rejection sampling / DSA seed / survival probe / spec trace / position probe / index-race guard /
  c128 clear; every other round runs the Python stretch, counted by its reason (``FORMHP-CXXLOOP ... spec=mtp ... by=...``).
  qwen-mtp-1224: the per-layer embedding's early read of the bonus row (fnFL2 H73) is no refusal any more (:meth:`MtpCxxTail._ple_bonus_live`);
  nemochonk-1219 (d2): a SAMPLING round has its own key per batch size (``_sampling_key``: target-only sampling with the parameters as
  data, the coins from FORMHP-ROUND-RNG's device word; switch ``FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING``, default on);
  nemochonk-1219 (G2): a CONSTRAINED round (grammar) is no refusal any more and has NO key of its own -- the grammar's logit mask is a
  static of every key and its kernel is part of every recording (formhp_cxx_tail.GrammarMask: a round without a constrained request
  reads a mask of ones; switch ``FLLIPER_FORMHP_CXXLOOP_GRAMMAR``, default on). "no grammar" above holds with that switch off;
* CROSS-ROUND self-test: the key RECORDS on round N (no engine run), and the engine's run is compared with the Python run on the NEXT
  ``FLLIPER_FORMHP_CXXLOOP_MTP_CHECKS`` (default 2) rounds of that key, on THEIR inputs -- a per-round host value the recording baked in
  (a length list, a host plan) shows as engine != python there, while a same-round test would compare it with itself;
* HOST-INPUT FENCE: an H2D copy from host memory inside the recording (``torch.tensor(list).to(cuda)``, ``cuda_t.copy_(cpu_t)``) is refused
  BEFORE it runs (RecordUnsupported, named with its site) -- pinned, such a value would be frozen into every replayed round; pageable,
  it would invalidate the capture with only capture_end's echo as the cause;
* the recording hides ``batch.seq_lens_cpu`` (prepare_for_draft_extend then takes its GPU-only path: no host lists); the scheduler's
  ``_forward_isolation`` restores every ScheduleBatch field after the forward, so the batch's host effects need no replay;
* the round number is the stage's own counter (no draft-window mapper epoch under MTP), ring tokens int32 (``predict``).

Switches (default ON): ``FLLIPER_FORMHP_CXXLOOP`` / ``FLLIPER_FORMHP_CXXLOOP_TAIL`` (the DFlash stage's, shared),
``FLLIPER_FORMHP_CXXLOOP_MTP`` (0 = this MTP stage off), ``FLLIPER_FORMHP_CXXLOOP_MTP_CHECKS`` (cross-round checks before a key arms).
Lines: ON line ``FORMHP-CXXLOOP stage=tail spec=mtp ON ...``, ``FEATURE-EFFECT name=cxxloop-tail ... spec=mtp ... round_ms_engine=...``,
``FORMHP-CXXLOOP rank=0 stage=tail spec=mtp engine=.. python=.. by=..``; FORMHP-DSTEP marks ``x_cxx`` on engine rounds, DECODE-HOST-SPLIT
DEXT_BEGIN/END + the ``cxx`` tag around the engine command.

Fremdprojekte: Basalt (MIT, Basalt b9f9b125) -- src/core/mtp.cpp ``MtpDrafter::record_round`` (catch-up forward over the T
accepted rows + the first draft row from staged inputs, ``mtp_stage``) and ``capture_cond`` (the chain's steps as conditional graph nodes),
src/program/generate.cpp kPairTheta / "the chain runs on past its window" (the draft of N+1 at the end of N): the shape, no code copied.
In-house: formhp_cxx_tail (the DFlash stage this subclasses), formhp_round_record (recorder), formhp_round_loop (engine), formhp_record_reads.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

SPEC = "mtp"
#: nemochonk-1219 (d2): the per-row sampling parameters the accept of a sampling round reads (eagle_utils.eagle_sample); nemochonk-1223: min_ps too (eagle_utils._min_p_filter)
SAMPLING_TENSORS = ("temperatures", "top_ks", "top_ps", "min_ps")


# ---------------------------------------------------------------------------------------------------------------------------------
# E2: the round context, the fixed tail signature and the probes
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class MtpRoundCtx:
    """What the MTP worker hands the stage for one round. ``fwd`` = ``eagle_worker_v2._VerifyFwd`` (the target forward's hand-over);
    ``logits_output`` / ``draft_tokens`` / ``sampling_info`` mirror its fields for the base stage's generic sweeps."""

    batch: Any
    bs: int
    fwd: Any
    on_publish: Any
    h58_t: float
    verify_width: int
    logits_output: Any = None
    draft_tokens: Any = None
    sampling_info: Any = None

    @classmethod
    def of(cls, batch: Any, fwd: Any, on_publish: Any, h58_t: float) -> "MtpRoundCtx":
        vi = fwd.verify_input
        return cls(batch=batch, bs=int(fwd.bs), fwd=fwd, on_publish=on_publish, h58_t=float(h58_t),
                   verify_width=int(getattr(vi, "draft_token_num", 0) or 0), logits_output=fwd.logits_output,
                   draft_tokens=getattr(vi, "draft_token", None), sampling_info=getattr(batch, "sampling_info", None))


class MtpTailOut(tuple):
    """The stage's 4-tuple view of one stretch's result -- (out_tokens = ``predict`` [bs*W] int32, commit = ``accept_lens`` [bs] int32,
    new_seq_lens [bs] int64, next_draft_input) -- with the stretch's full ``GenerationBatchResult`` as ``.res`` (what the worker returns)."""

    res: Any = None

    @classmethod
    def of(cls, res: Any) -> "MtpTailOut":
        t = cls((res.next_token_ids, res.accept_lens, res.new_seq_lens, res.next_draft_input))
        t.res = res
        return t


def call_tail(py_tail: Callable[..., Any], c: MtpRoundCtx, on_publish: Any = None) -> MtpTailOut:
    """Run the fixed-signature stretch ``py_tail(batch, fwd, on_publish, h58_t)`` for ``c`` (``on_publish`` overrides the round's: the
    recording binds the FutureMap scatter to the static request indices)."""
    return MtpTailOut.of(py_tail(c.batch, c.fwd, c.on_publish if on_publish is None else on_publish, c.h58_t))


def pre_slots(batch: Any, bs: int, width: int) -> torch.Tensor:
    """Round N's slot facts, cloned BEFORE the stretch (its draft extend rebinds / the next round reuses the buffers): int64
    ``[req_pool_indices (bs) | seq_lens (bs) | out_cache_loc (bs * width, -1 where absent)]`` on the batch's device."""
    rpi = batch.req_pool_indices.reshape(-1)[:bs].to(torch.int64)
    sl = batch.seq_lens.reshape(-1)[:bs].to(torch.int64)
    ocl = getattr(batch, "out_cache_loc", None)
    if isinstance(ocl, torch.Tensor) and ocl.numel() >= bs * width:
        ocl = ocl.reshape(-1)[: bs * width].to(torch.int64)
    else:
        ocl = torch.full((bs * width,), -1, dtype=torch.int64, device=rpi.device)
    return torch.cat([rpi, sl, ocl]).clone()


def split_pre(pre: torch.Tensor, bs: int, width: int) -> Tuple[List[int], List[int], List[int]]:
    """(seats, seq_lens, out_cache_loc) of :func:`pre_slots` as host ints (the self-test's host read)."""
    v = [int(x) for x in pre.reshape(-1).to("cpu").tolist()]
    return v[:bs], v[bs: 2 * bs], v[2 * bs: 2 * bs + bs * width]


def ring_cells(seats: List[int], seq_lens: List[int], width: int, n_seats: int, cells: int) -> List[int]:
    """The ring cells the round's draft extend writes: ``seat * cells + pos % cells`` for pos in [seq_len, seq_len + width) of every
    request, checked on the host (a seat outside the ring or a negative position is dropped -- the ring writes those to its HOLE row,
    formhp_mtp_ring.MtpDraftRing.write); deduplicated, in request order."""
    out: List[int] = []
    for s, sl in zip(seats, seq_lens):
        if not (0 <= int(s) < int(n_seats)) or int(sl) < 0:
            continue
        for j in range(int(width)):
            cell = int(s) * int(cells) + (int(sl) + j) % int(cells)
            if cell not in out:
                out.append(cell)
    return out


def pool_rows(out_cache_loc: List[int], n_rows: int) -> List[int]:
    """The draft KV pool rows of the round (ring off): the verify's slots, slot 0 (the hole) and anything past the pool dropped."""
    out: List[int] = []
    for r in out_cache_loc:
        if 0 < int(r) < int(n_rows) and int(r) not in out:
            out.append(int(r))
    return out


def ring_views(ring: Any, cells: List[int]) -> List[torch.Tensor]:
    """Row views (no gather) of the ring's K and V at ``cells`` (host-checked against the ring's row count)."""
    out: List[torch.Tensor] = []
    for buf in (getattr(ring, "k", None), getattr(ring, "v", None)):
        if isinstance(buf, torch.Tensor):
            n = int(buf.shape[0])
            out.extend(buf[c] for c in cells if 0 <= int(c) < n)
    return out


_BITS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits_as(t: Any, dtype: Any) -> Any:
    """nemochonk-1220 (d7): the probe's raw bits of a float (``_cpu``) read back as the float they were -- the tolerant compare judges
    numbers, not bits. Anything else (a float already, no / a non-float dtype, a width that does not match) comes back as it is."""
    if (isinstance(t, torch.Tensor) and isinstance(dtype, torch.dtype) and dtype.is_floating_point and not t.is_floating_point()
            and t.element_size() == torch.empty(0, dtype=dtype).element_size()):
        return t.contiguous().view(dtype)
    return t


def _cpu(t: Any) -> Optional[torch.Tensor]:
    """A host clone; a floating tensor as its raw bits (a NaN pattern equals itself, ``torch.equal`` on floats says it does not)."""
    if not isinstance(t, torch.Tensor):
        return None
    h = t.detach().reshape(-1).to("cpu").clone()
    if h.is_floating_point() and h.element_size() in _BITS:
        h = h.contiguous().view(_BITS[h.element_size()])
    return h


def probe_outputs(out: tuple, bs: int) -> Dict[str, Any]:
    """The stretch's results as host clones: verified ids (``predict``), accept_length, new_seq_lens, the bonus token, and the draft
    extend's next-round input (top-k index / p, hidden state). Missing fields are named ``*_error`` (the base compare skips those keys
    and the PASS rule refuses a probe with an error)."""
    out_tokens, commit, nsl, ndi = out
    p: Dict[str, Any] = {"out_tokens": _cpu(out_tokens), "commit": _cpu(commit), "nsl": _cpu(nsl),
                         "bonus": _cpu(getattr(ndi, "bonus_tokens", None))}
    for name in ("topk_index", "topk_p", "hidden_states"):
        t = getattr(ndi, name, None)
        if isinstance(t, torch.Tensor):
            p["draft_" + name] = _cpu(t)
            if t.is_floating_point():
                # nemochonk-1220 (d7): ``_cpu`` keeps a float as its raw bits; the tolerant compare (MtpCxxTail._diff, TOL_FIELDS) needs
                # the dtype to read the bits back as numbers. Equal in both runs, so the base compare passes over it.
                p["draft_" + name + "_dtype"] = t.dtype
        else:
            p[f"draft_{name}_error"] = f"next_draft_input.{name} is {type(t).__name__}"
    for k in ("out_tokens", "commit", "nsl", "bonus"):
        if p[k] is None:
            p[f"{k}_error"] = f"{k} missing"
            p.pop(k)
    return p


# ---------------------------------------------------------------------------------------------------------------------------------
# E3: the stage (a subclass of the DFlash stage: recording, engine, sweep / put-back / rollback, ring and booking are the base's)
# ---------------------------------------------------------------------------------------------------------------------------------
from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_record_reads as rrd  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_record as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_rng as rrng  # noqa: E402  (nemochonk-1219 d2: the sampling key's eligibility)

MARK = rl.MARK


def stage_on() -> bool:
    """``FLLIPER_FORMHP_CXXLOOP_MTP`` (default on): 0 = the MTP round's stretch stays Python."""
    return os.environ.get("FLLIPER_FORMHP_CXXLOOP_MTP", "1").strip().lower() not in ("0", "false", "off", "no")


def sampling_on() -> bool:
    """``FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING`` (default on): 0 = a sampling round keeps the Python stretch (the stage of before)."""
    return os.environ.get("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING", "1").strip().lower() not in ("0", "false", "off", "no")


def checks_n() -> int:
    """``FLLIPER_FORMHP_CXXLOOP_MTP_CHECKS`` (default 2, at least 1): cross-round engine-vs-Python checks before a recorded key arms."""
    try:
        return max(1, int(float(os.environ.get("FLLIPER_FORMHP_CXXLOOP_MTP_CHECKS", "2") or 2)))
    except ValueError:
        return 2


def _cur_stream_handle() -> int:
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return int(torch.cuda.current_stream().cuda_stream)
    except Exception:  # noqa: BLE001
        pass
    return 0


def _flag(fn: Callable[[], Any]) -> bool:
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001 -- a probe that cannot be read is no reason to refuse
        return False


class MtpCxxTail(ct.CxxTail):
    """The C++ tail stage of one NEXTN/EAGLE (MTP) worker -- the Form B solo host's. ``round`` returns the round's
    ``GenerationBatchResult`` (self-test rounds: the Python stretch's, armed rounds: the engine's) or None = the caller runs the stretch."""

    def __init__(self, worker: Any, rank: int = 0):
        super().__init__(worker, rank)
        self.spec = SPEC
        self.width = int(getattr(worker, "speculative_num_draft_tokens", 0) or 0)
        self.checks = checks_n()
        self._checks_left: Dict[tuple, int] = {}
        self._round = 0
        self.last_was_engine = False
        self._t_last: Optional[float] = None
        self._last_path: Optional[str] = None
        self._round_ms: Dict[str, List[float]] = {"engine": [], "python": []}
        self.recorder_factory: Optional[Callable[[int], Any]] = None   # CPU tests: a stand-in recorder
        self.fence_target = "cuda"
        self.recorded = 0
        self.checked = 0
        self._static_why: Optional[str] = None

    # ---- the round ----------------------------------------------------------------------------------------------------------
    def round(self, c: MtpRoundCtx, py_tail: Callable[..., Any]) -> Optional[Any]:
        self._cur_c = c   # ``_no`` reads the batch of a round it sends to Python: whose fault, and whether it is one of the boot's own (nemochonk-1224: those counted as live ones here)
        try:
            return self._round_of(c, py_tail)
        finally:
            self._cur_c = None

    def _round_of(self, c: MtpRoundCtx, py_tail: Callable[..., Any]) -> Optional[Any]:
        self._round += 1
        self._clock()
        self.last_was_engine = False
        if self.disabled is not None:
            self._no("disabled")
            return None
        key, why = self._key(c)
        if key is None:
            self._no(why)
            return None
        e = self.entries.get(key)
        if e is None:
            e = self.entries[key] = ct.Entry(key)
        if e.state == "dead":
            self._no("dead")
            return None
        if e.state == "warm":
            e.seen += 1
            if e.seen <= self.warmup:
                self._no("warmup")
                return None
            why = self._launch_gates(c)
            if why:
                self._no(f"selftest_wait_{why}")
                self._note_wait(why)
                return None
            if not self._ensure_engine():
                self._no("engine")
                return None
            self._wait_reset()
            return self._res(self._selftest(e, c, py_tail))   # the Python stretch is the round's; the key records (no engine run)
        if e.state == "recorded":
            why = self._gates(e, c)
            if why:
                self._no(f"check_wait_{why}")
                return None
            return self._res(self._selftest(e, c, py_tail))
        return self._engine_round(e, c)

    @staticmethod
    def _res(out: Any) -> Any:
        return getattr(out, "res", out)

    def _clock(self) -> None:
        """The round period (round start to round start) on the path the PREVIOUS round took -- the effective round time the FE line carries."""
        now = time.perf_counter()
        if self._t_last is not None and self._last_path is not None:
            ms = (now - self._t_last) * 1e3
            lst = self._round_ms[self._last_path]
            if len(lst) < 4096:
                lst.append(ms)
            _fe_round(self._last_path, ms)
        self._t_last = now
        self._last_path = "python"

    def _fe_count(self, why: str) -> None:
        _fe_count(why)

    # ---- keys and gates -------------------------------------------------------------------------------------------------------
    def _key(self, c: MtpRoundCtx) -> Tuple[Optional[tuple], str]:
        w = self.w
        b = c.batch
        bs = int(c.bs)
        f = c.fwd
        if bs < 1 or bs > ct.MAX_BS:
            return None, "bs"
        if getattr(w, "_spec_solo_active", False) and not getattr(w, "_spec_solo_is_host", True):
            return None, "shadow"
        if int(getattr(w, "speculative_num_steps", 0) or 0) == 0:
            return None, "zero_step"
        if int(getattr(w, "topk", 1) or 1) != 1:
            return None, "topk"
        fm_ = getattr(b, "forward_mode", None)
        if fm_ is not None and _flag(fm_.is_idle):
            return None, "idle"
        if getattr(f, "wl_worker", False):
            return None, "weightless"
        si = c.sampling_info
        samp = None
        if si is not None and not bool(getattr(si, "is_all_greedy", True)):
            samp, why = self._sampling_key(c)
            if samp is None:
                return None, why
        if si is not None and any(getattr(si, a, None) is not None for a in ("acc_additive_penalties", "acc_scaling_penalties", "logit_bias")):
            return None, "penalty"             # the host counts (the switch is off, the kernels failed their self-test)
        ptag, why = self._penalty_tag(c)   # nemochonk-1224: penalties the card counts are recordable, under a key of their own
        if ptag is None:
            return None, why
        if si is not None and bool(getattr(si, "has_custom_logit_processor", False)):
            return None, "logit_processor"
        if getattr(b, "return_logprob", False):
            return None, "logprob"
        if getattr(b, "return_hidden_states", False):
            return None, "hidden"
        if c.logits_output is None or getattr(c.logits_output, "next_token_logits", None) is None:
            return None, "no_logits"
        # nemochonk-1219 (G2): a constrained round is no longer refused -- its mask is a static of the key, the kernel is in every
        # recording (formhp_cxx_tail.GrammarMask). Refused by name: the switch (``grammar``), a mask that is no device bit mask of the
        # logits' rows (``grammar_mask``), no grammar object (``grammar_object``), a class whose mask application is not the recorded
        # kernel's (``grammar_backend``, probed once per class), no kernel in this process (``grammar_kernel``).
        gwhy = self._grammar_gate(getattr(b, "has_grammar", False), getattr(f, "vocab_mask", None),
                                  getattr(getattr(f, "verify_input", None), "grammar", None), c.logits_output.next_token_logits)
        if gwhy:
            return None, gwhy
        if self._static_why is None:
            self._static_why = self._probe_gates()   # process-level facts (switches, samplers, side stages): read once
        if self._static_why:
            return None, self._static_why
        track = getattr(b, "mamba_track_indices", None) is not None
        return (bs, track, 0, False, samp, f"{SPEC}/w{int(c.verify_width)}{ptag}"), ""

    def _sampling_key(self, c: MtpRoundCtx) -> Tuple[Optional[tuple], str]:
        """nemochonk-1219 (d2): a SAMPLING round of the MTP worker is recordable -- one key per batch size, the sampling parameters are DATA.
        THE METAL. Mistral operation 19.12. (8 seats, boot): 'FORMHP-CXXLOOP DEFECT python_round reason=sampling n=425 total=448' --
        every request with a temperature ran its whole post-verify stretch in Python; only the greedy test requests reached the engine.
        WHY IT IS RECORDABLE. The accept of a sampling round (eagle_utils.eagle_sample, the branch behind ``is_all_greedy``) is device work
        with no host decision in it: softmax(logits / temperatures), top_k_renorm_prob(top_ks), top_p_renorm_prob(top_ps), min_p (min_ps),
        tree_speculative_sampling_target_only -- temperatures / top_ks / top_ps / min_ps are per-row tensors (a greedy row inside a sampling batch is
        top_k 1), so the flags are no part of the program. Its ONE host-bound input was the random draw (torch.rand: the generator's offset
        moves in CUDAGraph.replay() only); ``_verify_coins`` now draws both blocks from FORMHP-ROUND-RNG's device counter word, and the
        base stage's self-test already saves / restores that word around the Python and the engine run (formhp_cxx_tail: rng.save / restore).
        The drafter stays greedy top-1 (no draft-side draw). Refused by name: the switch, a round source that is not decided / failed
        (``sampling_rng_off``: the first sampling round draws eagerly and decides it), a per-request seed (``sampling_seed``: host-derived
        coins), sampling tensors that are not tensors (``sampling_info``). -> ((..,), "") or (None, reason)."""
        if not sampling_on():
            return None, "sampling"
        si = c.sampling_info
        if rrng.active(c.batch.seq_lens.device) is None:
            return None, "sampling_rng_off"
        if getattr(si, "sampling_seed", None) is not None:
            return None, "sampling_seed"
        if not all(isinstance(getattr(si, a, None), torch.Tensor) for a in SAMPLING_TENSORS):
            return None, "sampling_info"
        return ("target",), ""

    def _probe_gates(self) -> str:
        """The process-level reasons the stretch does host work a recording cannot replay (instruments, samplers, side stages)."""
        w = self.w
        dw = getattr(w, "_draft_worker", None)
        sa = getattr(w, "server_args", None)
        if bool(getattr(sa, "speculative_use_rejection_sampling", False)):
            return "rejection"
        if bool(getattr(dw, "seed_dsa_topk_from_draft_extend", False)):
            return "dsa_seed"
        if getattr(dw, "survival_probe", None) is not None:
            return "survival_probe"
        if getattr(getattr(dw, "draft_runner", None), "device_timer", None):
            return "device_timer"
        try:
            from flliper.srt.speculative import eagle_worker_v2 as _ew

            if _ew._spec_trace_rounds() > 0:
                return "spec_trace"
            if _flag(_ew.accept_position_probe.probe_enabled):
                return "position_probe"
            if _flag(_ew.index_race_guard.is_enabled):
                return "index_guard"
        except Exception:  # noqa: BLE001 -- a unit context without the worker module
            pass
        try:
            from flliper.srt.speculative.spec_utils import SIMULATE_ACC_LEN

            if SIMULATE_ACC_LEN > 0:
                return "simulate_acc"
        except Exception:  # noqa: BLE001
            pass
        try:
            kv = w.token_to_kv_pool_allocator.get_kvcache()
            if getattr(kv, "clear_unaccepted_c128_draft_states", None) is not None:
                return "c128"
        except Exception:  # noqa: BLE001
            pass
        return ""   # qwen-mtp-1224: the early PLE read of the bonus row (_ple_bonus_live) refused the whole stage here -- it does not any more

    def _ple_bonus_live(self) -> bool:
        """Does this process read the PLE rows of the bonus token early (fnFL2 H73, ``FLLIPER_PDFLIP_PLE_STAGE_BONUS_EARLY`` with the
        autonomous pread workers)? Named in the ON line; it was a refusal of the stage until qwen-mtp-1224.

        WHY IT IS NONE. The Qwen's operation has it on (boot 24.12.: 'PLE-DECODE-PREAD autonomous: ... bonus rows early: on'), the
        Mistral has no per-layer embedding: with the refusal every MTP round of the Qwen would have run its stretch in Python
        (by=ple_bonus) and no key would ever arm. The post is a READ-AHEAD: ``post_ple_bonus_stage`` returns False under a capture, so it is
        in no recording, and an engine round hands the workers the bonus row together with the other verify rows
        (``begin_ple_verify_stage`` in front of the verify) -- the same rows, the same bytes, read a little later. The DFlash stage has
        lived with exactly this since formhp-hostlayer-1026 (formhp_ple_run.py, 'Not here (named)'). A Python round still posts early."""
        try:
            import sys

            m = sys.modules.get("flliper.srt.models.qwen4_exp_ple_decode_pread")
            if m is None or not getattr(m, "_LIVE_BONUS", False):
                return False
            model = self.w.target_worker.model_runner.model
            return any(getattr(st, "bonus_early", False) for st in m._stagers_of(model))
        except Exception:  # noqa: BLE001
            return False

    def _dext_runner(self) -> Any:
        dw = getattr(self.w, "_draft_worker", None)
        return getattr(dw, "cuda_graph_runner_for_draft_extend", None)

    def _launch_gates(self, c: MtpRoundCtx) -> str:
        """Per-round: the verify ran graphed (its logits / hidden live in the verify graph's static outputs the recording bakes), the round
        is not narrowed (a narrowed width takes the eager draft extend), the draft extend's graph takes this batch size."""
        if not bool(getattr(c.fwd, "can_run_cuda_graph", False)):
            return "verify_eager"
        if self.width and int(c.verify_width) != self.width:
            return "narrowed"
        gr = self._dext_runner()
        if gr is None:
            return "dext_eager"
        cbs = getattr(gr, "capture_bs", None)
        if cbs is None or not len(cbs) or int(c.bs) > int(max(cbs)):
            return "dext_bs"
        return ""

    def _record_gate(self) -> str:
        return ""

    def _gates(self, e: ct.Entry, c: MtpRoundCtx) -> str:
        fp = self._fingerprint(c)
        if fp != e.fingerprint:
            names = list(getattr(self, "_fp_names", []) or [])
            old = tuple(e.fingerprint or ())
            moved = [names[i] if i < len(names) else f"#{i}" for i in range(max(len(fp), len(old)))
                     if (fp[i] if i < len(fp) else None) != (old[i] if i < len(old) else None)]
            self._name_once(f"rearm:{ct._key_str(e.key)}:{','.join(moved[:4])}",
                            "%s REARM stage=tail spec=mtp key=%s: the recording is stale -- moved since it was made: %s -> the key records again",
                            MARK, ct._key_str(e.key), ",".join(moved[:8]) or "-", level=logging.WARNING)
            self._drop_program(e)
            e.state, e.seen = "warm", 0
            return "fingerprint"
        why = self._launch_gates(c)
        if why:
            return why
        for look, g in getattr(e.rec, "nested_owners", ()):
            try:
                cur = look()
            except Exception:  # noqa: BLE001
                cur = None
            if cur is not g:
                self._drop_program(e)
                e.state, e.seen = "warm", 0
                return "nested_graph"
        if _cur_stream_handle() != self._stream_handle:
            return "stream"
        return ""

    def _ensure_engine(self) -> bool:
        if self.disabled is not None:
            return False
        h = _cur_stream_handle()
        if self.engine is not None:
            return h == self._stream_handle
        try:
            cur = torch.cuda.current_stream()
            drv = rl.CudaDriver(cur.device, cur)
            drv.order_event = None
            self.engine = rl.Engine(drv, ring=ct.RING)
            self.ring = ct.ResultRing(self.width, ct.RING, tok_dtype=torch.int32)
            self.engine.status_ring(self.ring)  # formhp-statusseite-1109: the page's accept counts (setup only)
            self._stream_handle = int(cur.cuda_stream)
            rr.note_replay_stream(cur, "forward")
            logger.info("%s stage=tail spec=mtp engine up: stream=%#x ring=%d slots x %d B (mapped pinned, int32 tokens x %d)", MARK,
                        self._stream_handle, ct.RING, self.ring.slot_bytes, self.width)
            return True
        except Exception as exc:  # noqa: BLE001
            self.disabled = f"engine setup failed: {exc!r}"
            logger.warning("%s stage=tail spec=mtp OFF for this process: %s", MARK, self.disabled)
            return False

    # ---- statics, fingerprint, sweep ------------------------------------------------------------------------------------------
    def _statics_for(self, e: ct.Entry, c: MtpRoundCtx) -> List[Tuple[Any, str, Optional[torch.Tensor]]]:
        """The per-round tensors the stretch reads: the batch's request indices / lengths / verify slots / track slots and the verify input's
        chain (draft tokens + retrieve tables) -- copied into the key's statics every armed round (one ``_foreach_copy_``)."""
        b = c.batch
        items: List[Tuple[Any, str, Optional[torch.Tensor]]] = [(b, "req_pool_indices", b.req_pool_indices), (b, "seq_lens", b.seq_lens)]
        for a in ("out_cache_loc", "mamba_track_indices"):
            t = getattr(b, a, None)
            if isinstance(t, torch.Tensor):
                items.append((b, a, t))
        vi = c.fwd.verify_input
        for a in ("draft_token", "retrieve_index", "retrieve_next_token", "retrieve_next_sibling"):
            t = getattr(vi, a, None)
            if isinstance(t, torch.Tensor):
                items.append((vi, a, t))
        if len(e.key) > 4 and e.key[4] is not None:
            # nemochonk-1219 (d2): a sampling key reads the round's sampling parameters as data (per-row tensors of the batch's sampling info)
            si = c.sampling_info
            for a in SAMPLING_TENSORS:
                items.append((si, a, getattr(si, a, None)))
        # nemochonk-1219 (G2): the grammar's logit mask -- the round's, or the ones of its shape (a round without a constrained request)
        gi = ct.GRAMMAR.item(c.fwd, getattr(c.fwd, "vocab_mask", None), getattr(c.logits_output, "next_token_logits", None),
                             getattr(c.sampling_info, "vocab_size", None))
        if gi is not None:
            items.append(gi)
        return items

    def _rec_on_publish(self, c: MtpRoundCtx, statics: List[Any], items: List[tuple]) -> Any:
        import functools

        onp = c.on_publish
        idx = [i for i, (o, a, _t) in enumerate(items) if o is c.batch and a == "req_pool_indices"]
        if not isinstance(onp, functools.partial) or not idx:
            return onp
        return functools.partial(onp.func, statics[idx[0]], *onp.args[1:], **(onp.keywords or {}))

    def _record_overrides(self, c: MtpRoundCtx) -> List[Tuple[Any, str, Any]]:
        """The recording sees no host length mirror: prepare_for_draft_extend takes its GPU-only path (device lengths, no host lists that
        an H2D would freeze into the program). The scheduler's _forward_isolation restores every batch field after the forward."""
        b = c.batch
        ov: List[Tuple[Any, str, Any]] = [(b, "seq_lens_cpu", None)] if getattr(b, "seq_lens_cpu", None) is not None else []
        if ct.GRAMMAR.usable():
            # nemochonk-1219 (G2): the recording applies the mask static in eagle_sample on EVERY round. A recording round without a
            # constrained request has no grammar object to ask -> the stand-in that calls the same kernel; the kernel is built for this
            # logits dtype before the capture begins (this hook runs before the recorder opens).
            vi = c.fwd.verify_input
            lg = c.logits_output.next_token_logits
            e = getattr(self, "_cur_e", None)
            names = list(getattr(e, "static_names", None) or [])
            if e is not None and ct.GRAMMAR_ATTR in names:
                ct.GRAMMAR.warm(lg, e.statics[names.index(ct.GRAMMAR_ATTR)])
            if getattr(vi, "grammar", None) is None:
                if not hasattr(vi, "grammar"):
                    vi.grammar = None   # (a verify input without the field: the base restores the attribute it read)
                ov.append((vi, "grammar", ct.MaskApplier(ct.GRAMMAR.kernel())))
        return ov

    def _record_fence(self) -> Any:
        return rrd.HostInputFence(self.fence_target)

    def _selector_after(self) -> Any:
        return None   # no selector sample on the MTP path

    def _ring(self) -> Any:
        from flliper.srt.speculative import formhp_mtp_ring as _mring

        return _mring.active()

    def _hybrid(self) -> bool:
        try:
            return ct._hybrid_linear(self.w.target_worker.model_runner.attn_backend) is not None
        except Exception:  # noqa: BLE001
            return False

    def _own_rows(self) -> Any:
        """The draft MODEL when it keeps its K/V rows itself (nemochonk-1219: ``round_rows`` / ``round_row_views`` /
        ``round_buffers``, e.g. ``MistralLarge5MTP`` -- rows by position in its own static buffers, not in the draft KV pool), else None."""
        m = getattr(getattr(getattr(self.w, "_draft_worker", None), "draft_runner", None), "model", None)
        return m if (m is not None and hasattr(m, "round_rows") and hasattr(m, "round_row_views")) else None

    def _shadow_state_views(self, c: MtpRoundCtx) -> List[torch.Tensor]:
        if self._hybrid():
            return super()._shadow_state_views(c)
        # A target without a speculative recurrent pool: its accept commits nothing the stretch could write (Mistral Large 5 keeps
        # its sequence state itself and commits the accepted tokens at the NEXT verify pass). What the stretch writes is the
        # drafter's rows of this round -- the state that goes back before the engine's re-run.
        own = self._own_rows()
        if own is None:
            raise RuntimeError("no HybridLinearAttnBackend under the target backend and the drafter declares no rows of its own "
                               "(round_rows): this target's round state is unknown to the stage")
        seats, sl, _ocl = split_pre(self._pre_slots(c), int(c.bs), int(c.verify_width))
        rows = own.round_rows(seats, sl, int(c.verify_width))
        if not rows:
            raise RuntimeError("the drafter's own rows of this round are empty (seat or position outside its buffers)")
        return own.round_row_views(rows)

    def _fm(self, c: MtpRoundCtx) -> Any:
        return getattr(getattr(c.on_publish, "func", None), "__self__", None)

    def _fingerprint(self, c: MtpRoundCtx) -> Tuple[int, ...]:
        """The data pointers of every persistent buffer the recorded stretch reads or writes; a move makes the recording stale (REARM)."""
        w = self.w
        ptrs: List[int] = []
        names: List[str] = []

        def add(name: str, t: Any) -> None:
            ptrs.append(int(t.data_ptr()) if isinstance(t, torch.Tensor) else 0)
            names.append(name)

        lo = c.logits_output
        add("logits.next_token_logits", getattr(lo, "next_token_logits", None))
        for n, t in self._penalty_tables(c):
            add(n, t)
        add("logits.hidden_states", getattr(lo, "hidden_states", None))
        ring = self._ring()
        for n in ("k", "v", "valid_from"):
            add(f"mtp_ring.{n}", getattr(ring, n, None))
        own = self._own_rows()
        if own is not None:   # nemochonk-1219: the drafter's own row buffers (the recorded draft extend holds their addresses)
            for n, t in sorted((own.round_buffers() or {}).items()):
                add(f"draft_own.{n}", t)
        try:
            add("target.req_to_token", w.target_worker.model_runner.req_to_token_pool.req_to_token)
        except Exception:  # noqa: BLE001
            add("target.req_to_token", None)
        dw = getattr(w, "_draft_worker", None)
        dr = getattr(dw, "draft_runner", None)
        add("draft.req_to_token", getattr(getattr(dr, "req_to_token_pool", None), "req_to_token", None))
        pool = getattr(dr, "token_to_kv_pool", None)
        for n in ("k_buffer", "v_buffer", "index_k_buffer_pool"):   # d1c: + the indexer keys of a sparse-MQA runtime pool (a slot's third row)
            try:
                bb = getattr(pool, n, None)
                add(f"draft_kv.{n}[0]", bb[0] if isinstance(bb, (list, tuple)) and bb else bb)
            except Exception:  # noqa: BLE001 -- the MTP stub pool refuses reads (formhp_mtp_ring.guard_stub_pool)
                add(f"draft_kv.{n}[0]", None)
        rule = getattr(dw, "mtp_rule", None)
        for n, t in sorted((rule.buffers() if rule is not None else {}).items()):   # qwen-mtp-1224: the recorded accept reads and counts there
            add(f"mtp_rule.{n}", t)
        fm = self._fm(c)
        add("futuremap.new_seq_lens_buf", getattr(fm, "new_seq_lens_buf", None))
        add("futuremap.output_tokens_buf", getattr(fm, "output_tokens_buf", None))
        gr = self._dext_runner()
        buf = getattr(gr, "buffers", None)
        for n in ("input_ids", "hidden_states", "out_cache_loc", "positions", "seq_lens", "req_pool_indices"):
            add(f"dext.buffers.{n}", getattr(buf, n, None))
        if self._hybrid():
            try:
                hl = ct._hybrid_linear(w.target_worker.model_runner.attn_backend)
                mc = hl.linear_attn_backend.req_to_token_pool.get_speculative_mamba2_params_all_layers()
                add("mamba.temporal", getattr(mc, "temporal", None))
                conv = getattr(mc, "conv", None)
                add("mamba.conv", conv[0] if isinstance(conv, (list, tuple)) and conv else conv)
                add("mamba.cache_indices", getattr(getattr(hl.linear_attn_backend, "forward_metadata", None), "mamba_cache_indices", None))
            except Exception:  # noqa: BLE001
                ptrs.append(-1)
                names.append("mamba")
        ptrs.append(int(rr.realloc_generation()))
        names.append("realloc_generation")
        self._fp_names = names
        return tuple(ptrs)

    def _sweep_objects(self, c: MtpRoundCtx) -> List[Tuple[str, Any]]:
        w = self.w
        dw = getattr(w, "_draft_worker", None)
        gr = self._dext_runner()
        ring = self._ring()
        return [("worker", w), ("draft_worker", dw), ("dext_runner", gr), ("dext_buffers", getattr(gr, "buffers", None)),
                ("futuremap", self._fm(c)), ("mtp_ring", {"valid_from": getattr(ring, "valid_from", None)}),
                ("verify", {"draft_tokens": c.draft_tokens})]

    #: the draft extend's output buffer: [seats x width, draft vocabulary], row r = request r // width, draft position r % width
    DEXT_LOGITS = "dext_buffers.next_token_logits_buffer"
    #: the draft extend's static inputs the facts line reads for a differing row's request
    DEXT_INPUTS = ("out_cache_loc", "positions", "input_ids")

    # ---- nemochonk-1219 (d6): the head's ARITHMETIC is judged by the tolerance contract, everything else by bits ------------------------
    # THE RULE (layers/formhp_tolerance.py): a kernel chain is
    # judged against its reference by a relative bound, never by bits -- the summation order, split-K and atomics are free; what stays
    # exact is not arithmetic: moved bytes, token ids, counters. THE CASE: the MTP head's MoE layer aligns its lanes with the in-tree sgl
    # align, whose sort places an expert's lanes with atomicAdd (jit_kernel/csrc/moe/moe_align_kernel.cu); Marlin cuts its k loop by the
    # block's rank (marlin_moe/marlin_template.h), so a row that lands in an expert's first or second block gets other bf16 bits
    # (formhp-detalign-1031 described it; the deterministic drop-in was removed 07.11. on). This stage compared the
    # head's outputs byte for byte -- the DFlash drafter it was built for has no MoE layer (models/dflash.py). Device 19./20.12.: 13
    # located failures in 5 boots, in every one ONLY the draft extend's logits buffer differed (2.1e-03 .. 1.3e-02 at |x| <= 28), every
    # result compare equal; stage taps (boot_decode7): first differing stage = the experts' sum, 6 of 6, routed experts word for word equal.
    # WHAT IS TOLERANT: the draft extend's logits buffer (swept state) and the next draft input's hidden state / top-k probability (the
    # same layer's output at the read row). The logits are float32 but carry the bf16 rounding of the head's output, so all three are
    # judged at the bf16 profile (tol_pair: 2^-6 of max(|ref|, 1/4 of the tensor's largest |ref|), about 4 bf16 steps).
    # WHAT STAYS EXACT: verified ids, accept lengths, new lengths, bonus (the accept reads the TARGET's logits, before the head runs), the
    # next draft's top-1 id (a token id), FutureMap rows, the ring, the draft K / V / indexer-key rows (written before the MoE), every
    # other swept tensor. Every use is logged (SELFTEST TOL) and counted (``tol_hits``).
    # MEASURED (device 20.12., boot_decode9_e81e91bc11, strict verdict, 128 checks): BOOT OK, 16 of 16 keys armed, 0 failures, 4 TOL
    # lines -- each the logits buffer alone, largest |engine - python| 6.2e-03, worst deviation 7.812e-03 of the allowed 1.562e-02. That
    # worst value is exactly ONE bf16 step (0.125 at values around 16): the float32 difference pushed single values across a bf16
    # rounding boundary; the bound is 2 to 4 steps. The read row never moved (no use for the two result fields in 128 rounds).
    # THE RESIDUAL, as a number: a key still dies when the next draft's top-1 id differs -- that needs the READ row of a request to move
    # (1 of 4 rows of a request, and only when its expert sits in a split block) AND two of its logits to be closer than the move (~1e-02
    # at a spread of ~30 over 65 792 ids, a top-1 margin that small is rare: order 1 %). Seen: 0 read rows among ~21 moved rows in 17
    # cases. Order of magnitude: (3 % of check rounds move a row) x (~10 % that it is a read row) x (~1 % near-tie) = ~3e-05 a check
    # round, ~1e-03 a boot at the default 2 checks x 16 keys. The FAIL line then reads 'draft_topk_index: python=[..] engine=[..]' with
    # every other field equal and the stage taps naming '5 experts sum' -- that is this case, not a new fault: boot again; if it ever
    # shows twice, the contract's tie rule (formhp_tolerance.tol_topk with the logits as evidence) is the next step.
    TOL_SMALL = ("dext_buffers.next_token_logits_buffer",)
    TOL_FIELDS = ("draft_hidden_states", "draft_topk_p")
    # v100 (CXXWARM BOOT FAIL 21.12.2026, 7eb1a1e675, key tail:mtp/w4/bs6: row 22 = request 5 draft position 2, REJECTED; "3 engine
    # re-run(s) ... =engine1 x3 -- the engine reproduces itself"): since the drafter's subset head runs its 2-bit SCREEN (formhp_mtp_draft_vocab
    # .subset_logits_screen, dvB / v100 3a-3c) the logits buffer is -inf except a row's rescored candidates, and the candidate SET follows
    # the approximate scores of the head's input -- the input the MoE moves by one bf16 step (above). A candidate at the last place can then
    # sit on a neighbouring column: tol_pair refused that as "non-finite values differ" although it is the same free arithmetic. The logits
    # buffer is now judged as SCREENED rows (layers/formhp_tolerance.tol_screened: equal candidate counts, at most SCREEN_SWAPS_MAX moved,
    # never a row's top, the common candidates at the bf16 profile); the TOL line names the moved candidates.
    TOL_SCREENED = ("dext_buffers.next_token_logits_buffer",)

    @staticmethod
    def _tol(ref_t: torch.Tensor, cand_t: torch.Tensor, screened: bool = False) -> Tuple[bool, float, float, float]:
        """(within the contract, worst relative deviation, the allowed one, the largest |engine - python|) of the Python run's tensor and
        the engine run's.
        WHY THE bf16 PROFILE FOR EVERY ONE OF THEM, ALSO THE float32 LOGITS -- do not 'correct' this to the tensor's own dtype: the
        contract's bound is 'about 4 ulp of the dtype' of the ARITHMETIC under test. The head computes in bfloat16; its logits buffer is
        float32 only because the head's last product widens (hidden bf16 x lm_head bf16, accumulated in float32), so one bf16 step of one
        hidden element moves a logit by up to ~|w| x 2^-8 of that element -- thousands of float32 ulps. Measured on the device (13 located
        cases, 19./20.12.): 2.1e-03 .. 1.3e-02 at max |x| 15 .. 28. The float32 profile (2^-12) allows 4.4e-03 at |x| = 18 and would fail
        at least 3 of those 13 for an effect the contract declares free; the bf16 profile (2^-6 of max(|ref|, 1/4 of the tensor's largest
        |ref|)) allows >= 0.059 there, and a real fault (a wrong row, a wrong expert, a buffer that was not written) is O(1): it fails
        under either (test_the_heads_arithmetic_is_judged_in_tolerance_and_ids_stay_exact holds the three mutants).
        ``screened`` (TOL_SCREENED): the rows are the screen's -inf rows -- tol_screened (a candidate moved at the screen's boundary)."""
        from flliper.srt.layers.formhp_tolerance import TOL_REL, tol_pair, tol_screened

        a, b = ref_t.detach(), cand_t.detach()
        allowed = float(TOL_REL[torch.bfloat16])
        if a.shape != b.shape or not a.is_floating_point() or not b.is_floating_point():
            return False, float("inf"), allowed, float("inf")
        ok, _why, worst = (tol_screened if screened else tol_pair)(a.to(torch.bfloat16), b.to(torch.bfloat16))
        d = (a.float() - b.float()).abs()
        fin = torch.isfinite(d)
        return bool(ok), float(worst), allowed, (float(d[fin].max()) if bool(fin.any()) else float("nan"))

    @staticmethod
    def _screen_moves(ref_t: torch.Tensor, cand_t: torch.Tensor) -> str:
        """The TOL line's words for candidates the screen placed on other columns (tol_screened's text), or ''."""
        from flliper.srt.layers.formhp_tolerance import tol_screened

        ok, why, _w = tol_screened(ref_t.detach().to(torch.bfloat16), cand_t.detach().to(torch.bfloat16))
        return f"; {why}" if ok and why else ""

    def _tol_note(self, e: Any, what: List[str]) -> None:
        self.tol_hits = int(getattr(self, "tol_hits", 0)) + 1
        logger.info("%s SELFTEST TOL stage=tail spec=mtp key=%s round=%s: engine and python differ within the tolerance contract in %s "
                    "(bf16 profile of layers/formhp_tolerance; the head's MoE aligns its lanes with atomics -- the summation order is free); "
                    "no failure, count=%d", MARK, ct._key_str(e.key) if e is not None else "?", getattr(self, "_round", "?"),
                    "; ".join(what), self.tol_hits)

    @staticmethod
    def _tol_txt(name: str, worst: float, allowed: float, max_abs: float) -> str:
        return (f"{name}: largest |engine - python| {max_abs:.3e}, worst deviation {worst:.3e} of the allowed {allowed:.3e} "
                f"(relative to max(|ref|, 1/4 of the tensor's largest |ref|))")

    def _small_tolerant(self, e: ct.Entry, c: MtpRoundCtx, sh: Dict[str, Any], bad: List[str]) -> List[str]:
        named = {n: (t, s_) for (n, t), s_ in zip(sh["small"], sh["small_post"])}
        keep: List[str] = []
        notes: List[str] = []
        for n in bad:
            if n in self.TOL_SMALL and n in named:
                live, post = named[n]
                scr = n in getattr(self, "TOL_SCREENED", ())
                ok, worst, allowed, max_abs = self._tol(post, live, screened=scr)   # the reference is the Python run
                if ok:
                    moves = self._screen_moves(post, live) if scr else ""
                    notes.append(self._tol_txt(n, worst, allowed, max_abs) + moves + ct.small_diff_detail([(n, live)], [post]))
                    continue
            keep.append(n)
        if notes:
            self._tol_note(e, notes)
        return keep

    def _diff(self, a: Dict[str, Any], b: Dict[str, Any]) -> Optional[str]:   # noqa: D401 -- the base compare with the tolerant fields judged first
        b2 = dict(b)
        notes: List[str] = []
        for k in self.TOL_FIELDS:
            va, vb = a.get(k), b2.get(k)
            if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor) and va.shape == vb.shape and not torch.equal(va, vb):
                # d7 (device 20.12., boot f17df3bd44): the probe holds these fields as raw bits (``_cpu``) -- judged as bits,
                # ``_tol`` refused every difference (not a float) and the key died on one bf16 step of the read row's hidden state.
                ok, worst, allowed, max_abs = self._tol(_bits_as(va, a.get(k + "_dtype")), _bits_as(vb, b2.get(k + "_dtype")))
                if ok:
                    notes.append(self._tol_txt(k, worst, allowed, max_abs))
                    b2[k] = va
        if notes:
            self._tol_note(None, notes)
        return ct.CxxTail._diff(a, b2)

    def _tap_snap(self) -> Optional[Dict[str, torch.Tensor]]:
        """d1i: Mistral Large 5's MTP head taps its layer's stages when FLLIPER_ML5_MTP_TAP=1 (models/mistral_large_5._tap); cloned here."""
        try:
            import sys

            m = sys.modules.get("flliper.srt.models.mistral_large_5")
            taps = getattr(m, "_MTP_TAP", None) if m is not None else None
            return {k: v.detach().clone() for k, v in taps.items()} if taps else None
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    def _round_page(self, c: MtpRoundCtx, glocs: torch.Tensor) -> Optional[torch.Tensor]:
        """d1g: ``req_to_token[seat, seq_len : seq_len + W]`` of every request of the round ([bs, W] slots; the pool the scheduler writes and
        the draft extend's layers read inside their forward), cloned. None when the stage cannot name them -- never raises."""
        try:
            bs, width = int(c.bs), int(c.verify_width)
            pre = glocs.reshape(-1)
            seats, sl = pre[:bs].to(torch.int64), pre[bs: 2 * bs].to(torch.int64)
            page = self.w._draft_worker.draft_runner.req_to_token_pool.req_to_token
            pos = (sl[:, None] + torch.arange(width, device=sl.device)[None, :]).clamp_(0, int(page.shape[1]) - 1)
            return page[seats[:, None].to(page.device), pos.to(page.device)].clone()
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    def _small_diff_facts(self, e: ct.Entry, c: MtpRoundCtx, ref: Dict[str, Any], sh: Dict[str, Any], bad: List[str], kv_rows: List[int]) -> str:
        """nemochonk-1219 (d1f): the rows of a differing draft-extend logits buffer by REQUEST -- which draft position, accepted / read /
        rejected (the round reads row ``r * width + accepted - 1`` and keeps the K/V of the accepted positions; a rejected position's row is
        the head's logits of a token the target refused), the request's slots / positions / input ids as the draft extend got them, and
        whether two rows of the pass write ONE slot (``index_copy_`` / an indexed store with a duplicate index keeps either row -- the
        K/V and the indexer key each on their own). A reading for the FAIL line; no verdict depends on it."""
        if self.DEXT_LOGITS not in bad:
            return ""
        named = dict(sh["small"])
        post = {n: s_ for (n, _t), s_ in zip(sh["small"], sh["small_post"])}
        a, b = named[self.DEXT_LOGITS].detach(), post[self.DEXT_LOGITS].detach()
        if a.shape != b.shape or a.dim() != 2:
            return ""
        width, bs = max(1, int(self.width or c.verify_width or 1)), int(c.bs)
        commit = [int(x) for x in ref["commit"].reshape(-1).tolist()]
        ne = (a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)) if a.dtype == torch.float32 else (a != b)
        rows = [int(r) for r in torch.nonzero(ne.any(dim=1)).reshape(-1).tolist()]
        parts = []
        for r in rows[:6]:
            q, j = r // width, r % width
            if q >= len(commit) or q >= bs:
                parts.append(f"row {r}: beyond the batch ({bs} requests)")
                continue
            kind = "READ by the round" if j == commit[q] - 1 else "accepted" if j < commit[q] else "rejected"
            ins = []
            for nm in self.DEXT_INPUTS:
                t = named.get(f"dext_buffers.{nm}")
                if isinstance(t, torch.Tensor) and t.numel() >= (q + 1) * width:
                    ins.append(f"{nm} {t.reshape(-1)[q * width:(q + 1) * width].tolist()}")
            parts.append(f"row {r}: request {q} draft position {j}, accepted {commit[q]} -> {kind}; " + ", ".join(ins))
        ocl = named.get("dext_buffers.out_cache_loc")
        slots = ""
        if isinstance(ocl, torch.Tensor) and ocl.numel() >= bs * width:
            v = [int(x) for x in ocl.reshape(-1)[: bs * width].tolist()]
            slots = (f"; the pass's {bs * width} slots: {len(set(v))} distinct, {sum(1 for x in v if x <= 0)} at the hole (<= 0), "
                     f"{len(kv_rows)} compared as state rows")
        return " | " + " | ".join(parts) + slots

    def _host_state(self) -> Dict[str, Any]:
        return {}

    def _restore(self, s: Dict[str, Any]) -> None:
        pass

    def _ctx_hidden_attr(self) -> str:
        return "hidden_states"

    def _release_hidden(self, c: MtpRoundCtx, hid_attr: str, hidden: Any) -> None:
        setattr(c.logits_output, hid_attr, hidden)   # the MTP stretch keeps the target hidden (the result carries logits_output)

    # ---- the self-test pieces (hooks of the base) -----------------------------------------------------------------------------
    def _round_no(self, c: MtpRoundCtx) -> int:
        return int(self._round)

    def _pre_slots(self, c: MtpRoundCtx) -> torch.Tensor:
        return pre_slots(c.batch, int(c.bs), int(c.verify_width))

    def _call_py(self, py_tail: Callable[..., Any], c: MtpRoundCtx) -> MtpTailOut:
        return call_tail(py_tail, c)

    def _call_py_rec(self, py_tail: Callable[..., Any], c: MtpRoundCtx, statics: List[Any], rec_onp: Any) -> MtpTailOut:
        return call_tail(py_tail, c, on_publish=rec_onp)

    def _persist_srcs(self, out: tuple) -> List[torch.Tensor]:
        ndi = out[3]
        return [out[2], ndi.bonus_tokens, ndi.topk_p, ndi.topk_index, ndi.hidden_states]

    def _engine_outs(self, e: ct.Entry) -> tuple:
        import types as _types

        out_tokens, commit, nsl, _b32, bonus, topk_p, topk_index, hidden = e.outs
        return out_tokens, commit, nsl, _types.SimpleNamespace(bonus_tokens=bonus, topk_p=topk_p, topk_index=topk_index, hidden_states=hidden)

    def _sentinel_targets(self, e: ct.Entry) -> List[tuple]:
        out_tokens, _commit, nsl, bonus32, bonus, _topk_p, topk_index, _hidden = e.outs
        return [("out_tokens", out_tokens), ("persist.new_seq_lens", nsl), ("bonus32", bonus32), ("persist.bonus", bonus),
                ("persist.topk_index", topk_index)]

    def _recording_complete(self, rec: Any) -> None:
        if int(getattr(rec, "n_nested", 0) or 0) < 1:
            raise rr.RecordUnsupported("the recording replayed no graph (the draft extend's graph was not recorded?)")

    def _new_recorder(self, round_no: int) -> Any:
        if self.recorder_factory is not None:
            return self.recorder_factory(round_no)
        return rr.Recorder("tail-mtp", round_no=round_no, ring=ct.RING)

    def _drain(self) -> None:
        pass

    def _sync(self) -> None:
        if self.engine is not None:
            self._engine_settled()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.current_stream().synchronize()

    def _compare_gap(self, kv_rows: List[int], mamba: List[int]) -> Optional[str]:
        if not kv_rows:
            return "no ring cells / draft KV rows"
        if self._hybrid() and not mamba:
            return "no mamba slots of a hybrid target"
        return None

    def _probe_rows(self, c: MtpRoundCtx, glocs: torch.Tensor) -> Tuple[List[int], List[int], List[str]]:
        notes: List[str] = []
        bs, width = int(c.bs), int(c.verify_width)
        rows: List[int] = []
        try:
            seats, sl, ocl = split_pre(glocs, bs, width)
            ring = self._ring()
            own = self._own_rows()
            if ring is not None:
                rows = ring_cells(seats, sl, width, int(ring.geo.seats), int(ring.geo.cells))
            elif own is not None:
                rows = own.round_rows(seats, sl, width)   # the drafter keeps its rows itself: [seq_len, seq_len + W) of each seat
            else:
                k0 = self._pool_k0()
                rows = pool_rows(ocl, int(k0.shape[0]))
        except Exception as exc:  # noqa: BLE001
            notes.append(f"ring cells n/a ({exc!r})")
        mamba: List[int] = []
        if self._hybrid():
            mamba, mnote = self._mamba_slots(c)
            if mnote:
                notes.append(mnote)
        return rows, mamba, notes

    def _pool_k0(self) -> torch.Tensor:
        pool = self.w._draft_worker.draft_runner.token_to_kv_pool
        return pool.k_buffer[0] if isinstance(pool.k_buffer, (list, tuple)) else pool.k_buffer

    def _kv_views(self, kv_rows: List[int]) -> List[torch.Tensor]:
        ring = self._ring()
        if ring is not None:
            return ring_views(ring, kv_rows)
        own = self._own_rows()
        if own is not None:
            return own.round_row_views(kv_rows)
        pool = self.w._draft_worker.draft_runner.token_to_kv_pool
        out: List[torch.Tensor] = []
        for name in ("k_buffer", "v_buffer"):
            v = getattr(pool, name, None)
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                if isinstance(x, torch.Tensor):
                    out.extend(x[r] for r in kv_rows)
        # nemochonk-1219 (d1c): EVERY per-slot buffer the draft extend writes belongs to the round's state. The runtime pool of a sparse-MQA model
        # (mem_cache/sparse_mqa_kv_pool.SparseMqaTokenToKVPool, since s4a) holds a third row a slot beside K and V -- the INDEXER KEY
        # (``index_k_buffer_pool[layer]``, row = K/V slot) -- which the stretch's draft extend writes and its top-k pick reads. The self-test
        # named K and V only: between its Python run and its engine run the keys of the round's slots stayed as the first run left them (not put
        # back), and they were never compared. Device 19.12. (8 seats, subset head): 'SELFTEST FAIL ... key=mtp/w4/bs5 ...
        # dext_buffers.next_token_logits_buffer: (32, 65792) float32, 65784 of 2105344 elements differ; rows [14] (1 of 32) ... max |engine -
        # python| 8.942e-03 ... commit [1, 1, 1, 2, 1]' -- one row of the draft extend differs between two runs on the same inputs.
        for x in (getattr(pool, "index_k_buffer_pool", None) or ()):
            if isinstance(x, torch.Tensor) and x.dim() >= 1 and int(x.shape[0]) > 0:
                out.extend(x[r] for r in kv_rows if 0 <= int(r) < int(x.shape[0]))
        return out

    def _probe(self, c: MtpRoundCtx, outs: tuple, kv_rows: List[int], mamba: List[int]) -> Dict[str, Any]:
        """The round's results (verified ids, accept_length, new lengths, bonus, the draft extend's top-k + hidden) as host clones, the
        FutureMap rows, and checksums of the round's ring cells (or draft KV rows) and GDN rows. Synchronizes (self-test only)."""
        self._sync()
        p = probe_outputs(outs, int(c.bs))
        fm = self._fm(c)
        if fm is not None and isinstance(getattr(fm, "new_seq_lens_buf", None), torch.Tensor):
            idx = c.batch.req_pool_indices.to(torch.int64)
            n = int(fm.new_seq_lens_buf.shape[0])
            p["fm_nsl"] = fm.new_seq_lens_buf[idx.clamp(0, n - 1)].to("cpu").clone()
        big: List[torch.Tensor] = []
        if self._hybrid():
            try:
                big.extend(self._gdn_views(c, mamba))
            except Exception as exc:  # noqa: BLE001
                p["mamba_probe_error"] = repr(exc)
        try:
            big.extend(self._kv_views(kv_rows))
        except Exception as exc:  # noqa: BLE001
            p["kv_probe_error"] = repr(exc)
        big.extend(self._penalty_views(c))   # behind the rest: what each request's answer holds so far
        p["big"] = ct._checksum(big)
        p["big_n"] = len(big)
        return p

    def _pre_run_guard(self, c: MtpRoundCtx, py_out: tuple, ref: Dict[str, Any], sh: Dict[str, Any], e: ct.Entry) -> None:
        """formhp-cxxguard-1101 for the MTP stretch: the tokens the recorded program READS (the verify's draft tokens) and the Python run's
        verified ids / bonus it must reproduce hold ids in [0, vocab) -- before any engine run (a device assert kills the rank)."""
        if not rrd.guard_on():
            return
        vocab = self._vocab()
        checks = [("verify.draft_token", c.draft_tokens, None),
                  ("python.predict", py_out[0] if isinstance(py_out[0], torch.Tensor) else None, None),
                  ("python.bonus_tokens", getattr(py_out[3], "bonus_tokens", None), None)]
        found = rrd.token_guard(checks, vocab)
        if found:
            logger.error("%s GUARD ABORT stage=tail spec=mtp key=%s: a token tensor holds an invalid id (%s; vocab %s) -- no engine run",
                         MARK, ct._key_str(e.key), "; ".join(found), vocab)
            raise RuntimeError("pre-run guard: " + "; ".join(found))

    def _vocab(self) -> Optional[int]:
        try:
            v = int(self.w.target_worker.model_runner.model_config.vocab_size)
            return v if v > 0 else None
        except Exception:  # noqa: BLE001
            return None

    # ---- record on round N, check on the next rounds --------------------------------------------------------------------------
    def _record_and_test(self, e: ct.Entry, c: MtpRoundCtx, py_tail, py_out, pre, post, epoch0, hid_attr, fingerprint, hidden, rng,
                         word0, word1, kv_rows, mamba, ref, sh) -> tuple:
        if e.state == "recorded":
            # the cross-round check: THIS round's inputs (cloned before its Python run) into the key's statics, then the engine's run of
            # the program recorded on an earlier round is compared with this round's Python run (a baked per-round host value differs here)
            items = self._statics_for(e, c)
            if not self._live_ok(e, c, items):
                self._drop_program(e)
                e.state, e.seen = "warm", 0
                self._no("check_statics_shape")
                return py_out
            self._copy_statics(e, items, srcs=sh["items_pre"], written=True)
            # G2: a check round WITH a request's mask that cuts something (a mask of a request that is still in its think block is all
            # ones: no witness for the kernel) -- counted by key family; one device read, on check rounds only
            gidx = [i for i, (_o, a, _t) in enumerate(items) if a == ct.GRAMMAR_ATTR]
            gpre = sh["items_pre"][gidx[0]] if gidx else None
            ct.GRAMMAR.note_check(e.key, isinstance(getattr(c.fwd, "vocab_mask", None), torch.Tensor) and gpre is not None
                                  and bool((gpre != -1).any()))
            self.checked += 1
            return self._check_run(e, c, py_out, post, epoch0, rng, word0, word1, kv_rows, mamba, ref, sh)
        bundle = self._record_stretch(e, c, py_tail, py_out, pre, post, epoch0, hid_attr, hidden, sh)
        if bundle is None:
            return py_out
        try:
            prog = self._install(e, c, fingerprint, bundle)
        except Exception as exc:  # noqa: BLE001
            self._kill(e, f"recording not installable: {exc!r}")
            return py_out
        e.state = "recorded"
        self._checks_left[e.key] = self.checks
        self.recorded += 1
        logger.info("%s RECORDED stage=tail spec=mtp key=%s: %s; program %d ops -- the engine's run is compared with the Python run on the "
                    "next %d round(s) of this key, on THEIR inputs (cross-round self-test)", MARK, ct._key_str(e.key), e.rec.describe(),
                    len(prog.ops), self.checks)
        self.python_rounds += 1
        self._tick()
        return py_out

    def _passed(self, e: ct.Entry, rec: Any, prog: Any, ref: Dict[str, Any], kv_rows: List[int], mamba: List[int]) -> None:
        left = int(self._checks_left.get(e.key, 1)) - 1
        self._checks_left[e.key] = left
        what = (f"accept_length / verified ids / new lengths / bonus / draft top-k + hidden, FutureMap rows, {ref.get('big_n', 0)} state row "
                f"checksums over {len(kv_rows)} ring cells + {len(mamba)} GDN slots, ring")
        sk = list(getattr(self, "_small_skipped", None) or [])
        if sk:   # nemochonk-1219 (d1d): the tensors the sweep left out for their size are NOT part of 'every compared byte' -- said by name
            what += f"; NOT compared (above {ct.SWEEP_MAX_ELEMS} elements): {', '.join(sk[:6])}" + (f" +{len(sk) - 6} more" if len(sk) > 6 else "")
        if left > 0:
            e.state = "recorded"
            logger.info("%s SELFTEST CHECK PASS stage=tail spec=mtp key=%s round=%d: engine == python on this round's inputs (%s); %d more "
                        "check(s) before the key arms", MARK, ct._key_str(e.key), self._round, what, left)
            return
        e.state = "armed"
        logger.info("%s SELFTEST PASS stage=tail spec=mtp key=%s: %s; engine run == python run on every compared byte over %d cross-round "
                    "check(s) (%s); program %d ops: %s", MARK, ct._key_str(e.key), rec.describe(), self.checks, what, len(prog.ops),
                    prog.describe())

    # ---- the armed round ------------------------------------------------------------------------------------------------------
    def _engine_round(self, e: ct.Entry, c: MtpRoundCtx) -> Optional[Any]:
        from flliper.srt.managers.scheduler_components import decode_host_split as _h58

        items = self._statics_for(e, c)
        if not self._live_ok(e, c, items):
            self._no("statics_shape")
            return None
        rr.engine_window_open()
        try:
            why = self._gates(e, c)
            if why:
                self._no(why)
                return None
            # DECODE-HOST-SPLIT as on the Python path (verify_ms closes at the stretch, DEXT_BEGIN .. DEXT_END + dext_ms around it); the
            # engine command is the round's whole post-verify stretch, tagged cxx (formhp-cxxloop M1'a)
            h58_t = _h58.note_span("verify_ms", c.h58_t)
            _h58.mark(_h58.MARK_DEXT_BEGIN)
            _h58.tag_cxx_tail()
            t0 = time.perf_counter()
            self._copy_statics(e, items)   # (G2: the mask static only when it has to be written)
            rnd = int(self._round)
            r = self.engine.run_command(e.pid, rnd, timeout_s=60.0)
        finally:
            rr.engine_window_close()
        if r.status != rl.DONE:
            msg = self.engine.describe_error(r)
            self.disabled = f"engine round failed: {msg}"
            logger.error("%s stage=tail spec=mtp ENGINE ERROR (stage off for the process): %s", MARK, msg)
            raise RuntimeError(f"{MARK} engine MTP tail round failed: {msg}")
        _h58.mark(_h58.MARK_DEXT_END)
        _h58.note_span("dext_ms", h58_t)
        fm = self._fm(c)
        if fm is not None and hasattr(fm, "_publish_fresh"):
            fm._publish_fresh = True
        if e.rec is not None:
            e.rec.apply_host_sets()
        res = self._make_result(c, e, rnd)
        self.engine_rounds += 1
        self.last_was_engine = True
        self._last_path = "engine"
        self._host_us.append((time.perf_counter() - t0) * 1e6)
        _fe_engine(self._host_us[-1] / 1e3)
        self._tick()
        return res

    def _make_result(self, c: MtpRoundCtx, e: ct.Entry, rnd: int) -> Any:
        """The round's GenerationBatchResult as ``_verify_accept`` + ``_draft_extend_for_decode`` build it: verified ids / accept lengths from
        the round's ring slot (CPU, mapped; the scheduler's copy-done event covers the engine's ring copies), the lengths and the next draft
        input from the key's persistent buffers (read by the next round's draft in stream order)."""
        from flliper.srt.speculative.eagle_worker_v2 import EagleDraftInput, GenerationBatchResult

        f = c.fwd
        bs = int(c.bs)
        _ot, _cm, nsl, _b32, bonus, topk_p, topk_index, hidden = e.outs
        ndi = EagleDraftInput(bonus_tokens=bonus)
        ndi.topk_p, ndi.topk_index, ndi.hidden_states = topk_p, topk_index, hidden
        return GenerationBatchResult(
            logits_output=f.logits_output, next_token_ids=self.ring.tokens(rnd, bs), can_run_cuda_graph=f.can_run_cuda_graph,
            speculative_num_draft_tokens=int(c.verify_width), next_draft_input=ndi, accept_lens=self.ring.commit(rnd, bs), new_seq_lens=nsl,
            routed_experts_output=getattr(f.forward_batch_output, "routed_experts_output", None),
            indexer_topk_output=getattr(f.forward_batch_output, "indexer_topk_output", None),
            extra_keep_alive_refs=[f.verify_forward_batch])

    # ---- lines ----------------------------------------------------------------------------------------------------------------
    def line(self) -> None:
        hu = sorted(self._host_us)
        med = hu[len(hu) // 2] if hu else 0.0
        rm = {k: sorted(v) for k, v in self._round_ms.items()}
        r50 = {k: (v[len(v) // 2] if v else 0.0) for k, v in rm.items()}
        logger.info("%s rank=%d stage=tail spec=mtp engine=%d python=%d by=%s keys=%d armed=%d recorded=%d checks=%d host_us=%.0f/%.0f "
                    "round_ms_engine=%.2f round_ms_python=%.2f %s (the MTP round's accept .. draft extend as ONE C++ engine command; round_ms = "
                    "round start to round start on that path; FLLIPER_FORMHP_CXXLOOP_MTP=0 = Python; grammar: mask_rounds = engine rounds "
                    "that carried a request's mask, FLLIPER_FORMHP_CXXLOOP_GRAMMAR)", MARK, self.rank, self.engine_rounds,
                    self.python_rounds, ",".join(f"{k}:{v}" for k, v in sorted(self.counts.items())) or "-", len(self.entries),
                    sum(1 for x in self.entries.values() if x.state == "armed"), self.recorded, self.checked, med, hu[-1] if hu else 0.0,
                    r50["engine"], r50["python"], ct.GRAMMAR.describe())
        self._host_us = []
        self.counts = {}
        self._round_ms = {"engine": [], "python": []}


def on_line(t: "MtpCxxTail") -> str:
    return (f"{MARK} stage=tail spec=mtp ON warmup={t.warmup} checks={t.checks} width={t.width} ring={ct.RING} max_bs={ct.MAX_BS} "
            f"every={t.every} fence=host-input ple_bonus_early={'python-rounds-only' if t._ple_bonus_live() else 'none'} "
            f"(the MTP round's accept .. publish .. draft extend recorded once per key and replayed by the C++ "
            f"engine after {t.checks} cross-round self-test(s); FLLIPER_FORMHP_CXXLOOP_MTP=0 = Python)")


def for_worker(worker: Any) -> Optional[MtpCxxTail]:
    """The MTP stage of this worker (made on first use), or None (switched off / not the Form B solo host's MTP worker). The decision and
    its ON / OFF line are once per process."""
    t = worker.__dict__.get("_cxx_tail_stage_mtp")
    if t is not None:
        return t if t is not False and t.disabled is None else None
    why = None
    if not rl.enabled():
        why = "FLLIPER_FORMHP_CXXLOOP=0"
    elif not rl.stage_on("tail"):
        why = "FLLIPER_FORMHP_CXXLOOP_TAIL=0"
    elif not stage_on():
        why = "FLLIPER_FORMHP_CXXLOOP_MTP=0"
    elif not _formhp_on():
        why = "not Form B (FLLIPER_FORMHP=0)"
    elif getattr(worker, "_spec_solo_active", False) and not getattr(worker, "_spec_solo_is_host", True):
        why = "solo shadow (no rounds)"
    elif not torch.cuda.is_available():
        why = "no CUDA"
    if why is not None:
        worker.__dict__["_cxx_tail_stage_mtp"] = False
        logger.info("%s stage=tail spec=mtp OFF: %s", MARK, why)
        return None
    t = MtpCxxTail(worker, rank=int(getattr(worker, "tp_rank", 0) or 0))
    worker.__dict__["_cxx_tail_stage_mtp"] = t
    _fe_register()
    logger.info("%s", on_line(t))
    return t


def _formhp_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP.get())
    except Exception:  # noqa: BLE001
        return os.environ.get("FLLIPER_FORMHP", "0").strip().lower() in ("1", "true", "on", "yes")


# ---- FEATURE-EFFECT name=cxxloop-tail (spec=mtp) ----------------------------------------------------------------------------------
#: the same feature name as the DFlash stage (one drafter per process); the extra fields start with ``spec=mtp`` and carry the round time
#: of both paths. Hypothesis: an armed round's scheduler-thread time for the stretch <= 1 ms (Python: v_tail 3.75 + x_kv 2.01 ms at bs1,
#: 230cv); the round itself should drop by ~3-6 ms at bs1 (round_ms_engine vs round_ms_python).
def _fe_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    v, why, extra = ct._fe_verdict(f, win_s)
    from flliper.srt import feature_effect as fe

    def p50(k: str) -> str:
        xs = f.samples.get(k) or []
        return fe.fmt(fe.pct(xs, 0.5)) if xs else "-"

    return v, why, f"spec=mtp {extra} round_ms_engine={p50('round_ms_engine')} round_ms_python={p50('round_ms_python')}"


def _fe_register() -> Any:
    from flliper.srt import feature_effect as fe

    return fe.register(ct.FE_NAME, "host_ms_per_engine_round", ct.FE_TARGET_MS, ct.FE_PHYSICS_MS, cost="engine_thread+recordings_vram",
                       physics_src="unknown(no_measured_floor_of_an_armed_round's_host_work)", verdict_fn=_fe_verdict)


def _fe_count(why: str) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _fe_register()
        fe.count(ct.FE_NAME, "python")
        fe.count(ct.FE_NAME, "why:" + str(why))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fe_engine(host_ms: float) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _fe_register()
        fe.observe(ct.FE_NAME, float(host_ms))
    except Exception:  # noqa: BLE001
        pass


def _fe_round(path: str, ms: float) -> None:
    try:
        from flliper.srt import feature_effect as fe

        _fe_register()
        fe.observe(ct.FE_NAME, float(ms), key=f"round_ms_{path}")
    except Exception:  # noqa: BLE001
        pass
