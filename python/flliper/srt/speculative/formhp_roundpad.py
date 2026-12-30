# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUNDPAD (bs32-1110 package (c), branch desk/formhp-bs32pad-1110): the DFlash worker's round on the SIZE OF THE LADDER RUNG, not on the real batch size.

Why. The C++ round engine's keys (``CxxTail._key``, ``DfFull`` prep keys) carry the REAL batch size (``bs = len(batch.seq_lens)``, dflash_worker_v2.py:5115) because the recording
binds the shapes of that many rows (``_live_ok``, ``DfFull.after_load``). A batch of 13 requests therefore had a key of its own while its graph is the rung-16 graph. With the round
padded to the rung, bs 13 / 14 / 15 / 16 share ONE key (the rung's), the engine needs one key family per rung (15 at 32 seats, not 32), and no in-between size ever learns live in
Python (nothing in the round path in Python). Package (a) (warm phases for every bs) is the fall-back and falls away once this is live-green.

STAGE 2 (this file's second half): the wrapper :func:`run_padded` that ``DFlashWorkerV2.forward_batch_generation`` calls first -- pad at the entry, run the SAME round on the padded batch (it
re-enters ``forward_batch_generation`` with ``_roundpad_busy`` set, so the keys / recordings / graphs all see ``bs = rung``), unpad at the exit (tensors, ``on_publish``, the next draft
input), a prerequisite check before the first padded run of a rung and a hard self-check after it (named ``FORMHP-ROUNDPAD FALLBACK why=...`` back to package (a)).
Why padded rows are safe by the pool's own convention: request-pool row 0 is the padding row (its ``req_to_token`` entries map KV slot 0), ``req_index_to_mamba_index_mapping[0] = 0``
and mamba slot 0 is "reserved as a dummy write target for padded tokens" (``MambaSlotAllocator.clear``: free slots start at 1, ``slot_used[0]`` stays False). The prerequisite check
VERIFIES exactly that before it pads; it does not assume it.

What the first half is (STAGE 1, CPU-tested building blocks):
* :func:`rung_for` / :func:`key_bs` -- the rung of a batch size (ladder explicit, ``formhp_rows.seat_ladder``), and the bs a key carries;
* :class:`PadPlan` -- ``real`` / ``rung`` / the live-row mask (int8 [rung], 1 = a real request; the SAME form the adaptive-K row mask has: padded rows are masked, route no expert);
* :func:`pad_rows` / :func:`unpad_rows` -- one per-round tensor padded with a named fill / cut back;
* :func:`pad_fields` / :func:`unpad_fields` -- a SHALLOW COPY of a batch-like object with the named attributes padded (the scheduler's batch is never mutated);
* :data:`ROUND_INVENTORY` -- the audit of every per-row field of the round (batch, draft input, result), its pad value, and what still needs the device to prove (stage 2).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

ENV = "FLLIPER_FORMHP_ROUNDPAD"

#: the audit of the round's per-row state (dflash_worker_v2.forward_batch_generation, lines 5042-6395). ``fill``: the value a padded row carries; ``why``: what makes it safe
#: (the same convention the target graph runner uses for its own padded rows: row 0 of the request pool = the padding row, PAD slot, token 0, length 1).
#: ``proof``: what the device must still show (stage 2, first boot).
ROUND_INVENTORY: Dict[str, Dict[str, Tuple[Any, str, str]]] = {
    "batch": {
        "req_pool_indices": (0, "row 0 of the request pool is the padding row (its req_to_token entries map the PAD slot)", "verify out_cache_loc of padded rows lands on the PAD slot, no real KV is written"),
        "seq_lens": (1, "length 1: one position, inside the pad row's mapped range", "positions / attention of padded rows read only the pad slot"),
        "seq_lens_cpu": (1, "host mirror of seq_lens", "same"),
        "mamba_track_indices": (0, "track slot 0 = the reserved dummy slot (what schedule_batch.set_mamba_track_indices_from_reqs gives a row without a next track slot)", "a padded row has seq_len 1: it never crosses the track grid (lcm of page / chunk / interval >= 256), so its steps_to_track is -1 and the write is skipped; a write would land on dummy slot 0"),
        "mamba_track_mask": (0, "False: no track of a padded row (the real rows' mask is seq_lens_cpu % interval == 0; the pad row has seq_len 1)", "same"),
        "mamba_track_seqlens": (0, "0", "same"),
        "req_pool_indices_cpu": (0, "host mirror of req_pool_indices: row 0 = the padding row", "same"),
        "multimodal_inputs": (None, "host list, one entry per request: None (a batch with a multimodal request is not plain and keeps its real bs)", "the padded list has the rung's length, every entry None"),
        "sampling_info": (None, "per-row tensors (temperature / top_p / top_k / min_p / seed) padded with the greedy defaults", "a padded row never draws; sampling keys are rung-keyed"),
    },
    "draft_input": {
        "bonus_tokens": (0, "token 0", "padded rows feed token 0 into the draft block; masked at the accept"),
        "nxt_kv_lens_cpu": (1, "host mirror", "the draft window of a padded row is length 1"),
        "new_seq_lens": (1, "length 1", "unpadded again at the result"),
    },
    "result": {
        "accept_lens": (None, "cut to [:real]", "the scheduler's rows are the real ones"),
        "next_token_ids": (None, "cut to the real rows", "the commit publishes real rows only"),
        "num_correct_drafts_per_req_cpu": (None, "list cut to [:real]", "aggregates (num_correct_drafts, num_block_accept_tokens) must not count padded rows"),
    },
}

#: the open stage-2 items, named (each is a boot-time proof, not a guess): FutureMap relay of the padded next_draft_input, the device draft chain's per-row block
#: (``formhp_chain_mark`` is dropped by a row-count change), the fused draft-KV helper workspace rows, the scalar aggregates of the result, the host lists of the result.
STAGE2_PROOFS = (
    "futuremap-relay-of-padded-next-draft-input",
    "device-draft-chain-block-rows",
    "fused-draft-kv-helper-workspace-rows",
    "result-scalar-aggregates-exclude-padded-rows",
    "result-host-lists-cut-to-real-rows",
    "padded-rows-write-only-the-pad-slot",
)


def enabled() -> bool:
    """``FLLIPER_FORMHP_ROUNDPAD`` (default ON; 0 = the keys carry the real bs and package (a)'s warm phases for every bs apply)."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rung_for(bs: int, ladder: Sequence[int]) -> Optional[int]:
    """The rung a batch of ``bs`` requests replays (the smallest ladder entry >= bs), None when none fits (a batch above the top rung runs unpadded)."""
    fit = [int(b) for b in ladder if int(b) >= int(bs)]
    return min(fit) if fit else None


def key_bs(bs: int, ladder: Sequence[int], padded: Optional[bool] = None) -> int:
    """The batch size a tail / prep KEY carries: the rung when the round is padded (bs 13..16 -> 16), the real bs otherwise. ``padded`` None = :func:`enabled`."""
    on = enabled() if padded is None else bool(padded)
    r = rung_for(bs, ladder) if on else None
    return int(r) if r is not None else int(bs)


@dataclass(frozen=True)
class PadPlan:
    real: int
    rung: int

    @property
    def pad(self) -> int:
        return self.rung - self.real

    def active(self) -> bool:
        return self.rung > self.real

    def mask(self, device: Any = "cpu") -> torch.Tensor:
        """int8 [rung]: 1 for the real requests, 0 for the padded rows (the adaptive-K row-mask form: a masked row routes no expert and draws nothing)."""
        m = torch.zeros(self.rung, dtype=torch.int8, device=device)
        m[: self.real] = 1
        return m


def plan_for(real_bs: int, ladder: Sequence[int]) -> Optional[PadPlan]:
    """The padding of a round of ``real_bs`` requests, or None (disabled, no rung, or already exactly on a rung)."""
    if not enabled():
        return None
    return _plan(real_bs, ladder)


def _plan(real_bs: int, ladder: Sequence[int]) -> Optional[PadPlan]:
    r = rung_for(real_bs, ladder)
    if r is None or r <= int(real_bs):
        return None
    return PadPlan(int(real_bs), int(r))


def pad_rows(t: Optional[torch.Tensor], plan: PadPlan, fill: Any, dim: int = 0) -> Optional[torch.Tensor]:
    """``t`` (``plan.real`` rows along ``dim``) with ``plan.pad`` rows of ``fill`` appended -- a NEW tensor (the input is never written)."""
    if t is None:
        return None
    if int(t.shape[dim]) != plan.real:
        raise ValueError(f"pad_rows: {int(t.shape[dim])} rows along dim {dim}, the plan says {plan.real}")
    shape = list(t.shape)
    shape[dim] = plan.pad
    return torch.cat([t, torch.full(shape, fill, dtype=t.dtype, device=t.device)], dim=dim)


def unpad_rows(t: Optional[torch.Tensor], plan: PadPlan, dim: int = 0) -> Optional[torch.Tensor]:
    """The first ``plan.real`` rows of a rung-sized tensor (a slice view; ``narrow`` only for the unused dim != 0 form)."""
    if t is None:
        return None
    if int(t.shape[dim]) != plan.rung:
        raise ValueError(f"unpad_rows: {int(t.shape[dim])} rows along dim {dim}, the plan says {plan.rung}")
    return t[: plan.real] if dim == 0 else t.narrow(dim, 0, plan.real)


def pad_fields(obj: Any, plan: PadPlan, spec: Mapping[str, Any]) -> Any:
    """A shallow copy of ``obj`` with every attribute named in ``spec`` ({name: fill}) padded to the rung (tensors via :func:`pad_rows`; a host int list is extended; a missing
    / None attribute is left alone). ``obj`` itself is untouched."""
    out = copy.copy(obj)
    for name, fill in spec.items():
        v = getattr(obj, name, None)
        if v is None:
            continue
        if isinstance(v, torch.Tensor):
            setattr(out, name, pad_rows(v, plan, fill))
        elif isinstance(v, list):
            setattr(out, name, list(v) + [fill] * plan.pad)
    return out


def unpad_fields(obj: Any, plan: PadPlan, names: Sequence[str]) -> Any:
    """``obj`` with the named rung-sized attributes cut back to the real rows (tensors narrowed, lists sliced). Mutates ``obj`` (it is the round's own result)."""
    for name in names:
        v = getattr(obj, name, None)
        if v is None:
            continue
        if isinstance(v, torch.Tensor):
            setattr(obj, name, unpad_rows(v, plan))
        elif isinstance(v, list):
            if len(v) != plan.rung:
                raise ValueError(f"unpad_fields: {name} has {len(v)} entries, the plan says {plan.rung}")
            setattr(obj, name, v[: plan.real])
    return obj




# ======================================================================================================================================================
# STAGE 2: the wrapper (roundpad2-1110: no allocation, no scan, no cat / narrow per padded round)
# ======================================================================================================================================================
import logging  # noqa: E402

logger = logging.getLogger(__name__)
MARK = "FORMHP-ROUNDPAD"
NOT_PADDED = object()

#: the plain greedy / selector-sampling round only: anything that keeps a per-row host or device structure the padding does not rebuild stays on the real bs (named once per reason)
_NON_PLAIN_SAMPLING = ("grammars", "vocab_mask", "logit_bias", "penalizer_orchestrator", "custom_logit_processor", "custom_params")
_DRAFT_PAD = (("bonus_tokens", 0), ("new_seq_lens", 1), ("nxt_kv_lens_cpu", 1))
#: formhp-cxxwarm-direkt-b3-1113 (CX1B3, BS16F boot: ``NOT PADDED why=unpadded-row-field:req_pool_indices_cpu,multimodal_inputs`` and ``why=mamba-track-indices`` -- the
#: padding never ran, ``FORMHP-ROUNDPAD ON`` 0 times): the per-row batch tensors the padding rebuilt not yet, with the pad value of a padded row. Same ring buffers as the other row fields.
_BATCH_ROW_PADS = (("req_pool_indices_cpu", 0), ("mamba_track_indices", 0), ("mamba_track_mask", 0), ("mamba_track_seqlens", 0))
_LOGITS_ROW_FIELDS = ("next_token_logits", "hidden_states", "cross_aux_hidden_states")
_SAMPLING_PAD = (("temperatures", 1.0), ("top_ps", 1.0), ("top_ks", 1), ("min_ps", 0.0), ("sampling_seed", 0), ("rids_int", 0), ("bootstrap_room_ids_int", 0))

#: how many rounds a padded input buffer rests before its slot is written again. Device buffers are stream-ordered (one forward stream) and the host mirrors
#: are read synchronously inside the round, so 2 would do; 3 keeps a one-round overlap margin for a consumer that outlives the round on the host.
RING = 3
#: the per-rung evidence line (alloc_per_round / chain_kept) is printed once, at this padded round of the rung
EVIDENCE_AT = 16


class RoundPadUnsupported(Exception):
    """A prerequisite of the padding does not hold on this pool / batch: the round stays on the real bs, named."""


def _say_once(worker: Any, key: str, line: str, *args: Any, level: int = logging.INFO) -> None:
    said = worker.__dict__.setdefault("_roundpad_said", set())
    if key not in said:
        said.add(key)
        logger.log(level, line, *args)


def _cut(t: torch.Tensor, n: int) -> torch.Tensor:
    """The first ``n`` rows (a slice VIEW of the round's own result: no storage, no kernel; ``torch.narrow`` is not on the round path)."""
    return t[:n]


def plain_batch(batch: Any, draft_input: Any) -> Tuple[bool, str]:
    """Is this the plain decode round the padding rebuilds completely? (-> (ok, why-not))"""
    fm = getattr(batch, "forward_mode", None)
    if fm is None or fm.is_idle() or fm.is_extend():
        return False, "not-a-decode-round"
    if getattr(batch, "is_extend_in_batch", False):
        return False, "extend-in-batch"
    for a in ("return_logprob", "return_hidden_states", "has_grammar"):
        if getattr(batch, a, False):
            return False, a
    mm = getattr(batch, "multimodal_inputs", None)
    if isinstance(mm, (list, tuple)) and any(x is not None for x in mm):
        return False, "multimodal-inputs"
    si = getattr(batch, "sampling_info", None)
    if si is not None:
        for a in _NON_PLAIN_SAMPLING:
            v = getattr(si, a, None)
            if v is not None and (not isinstance(v, (list, tuple, dict)) or len(v) > 0):
                return False, f"sampling-{a}"
        if getattr(si, "has_custom_logit_processor", False):
            return False, "sampling-custom-logit-processor"
        from flliper.srt.speculative import formhp_penalties

        if formhp_penalties.asked(batch):                        # (counted on the card by the seats of the round's own requests: a padded row has none)
            return False, "sampling-penalties"
    if draft_input is None or getattr(draft_input, "bonus_tokens", None) is None:
        return False, "no-draft-input"
    return True, ""


#: row-sized attributes of the batch the round overwrites before it reads them (``prepare_for_verify`` sets ``input_ids`` / ``out_cache_loc``): they never need padding
_OVERWRITTEN = ("input_ids", "out_cache_loc", "reqs")


def unhandled_row_fields(batch: Any, plan: PadPlan) -> list:
    """Names of batch attributes that hold ``plan.real`` rows (a tensor with that leading size, a list of that length) and that the padding does NOT rebuild -- the safe default: a batch with
    such a field keeps its real bs and the name goes to the log (the first boot names what is left to port). A ``vars(batch)`` SCAN: the wrapper runs it once per (real bs, attribute count),
    never per round."""
    handled = {"req_pool_indices", "seq_lens", "seq_lens_cpu", "orig_seq_lens", "spec_info", "sampling_info", "multimodal_inputs", *(n for n, _f in _BATCH_ROW_PADS), *_OVERWRITTEN}
    out = []
    for name, v in vars(batch).items():
        if name in handled:
            continue
        if isinstance(v, torch.Tensor) and v.dim() >= 1 and int(v.shape[0]) == plan.real:
            out.append(name)
        elif isinstance(v, (list, tuple)) and len(v) == plan.real and plan.real > 1:
            out.append(name)
    return out


class PadFrame:
    """The padding of ONE rung, born once (the warm phases run every bs before READY, so the first padded round of a rung is a boot-time round) and reused by every later round:

    * ``bufs`` / ``heads`` -- per input field, ``RING`` rung-sized buffers pre-filled with the pad value (req row 0 / length 1 / token 0 ...) and, for every real size below the rung,
      the prebuilt head view ``buf[:real]``. A round does ``heads[k][real].copy_(src)``: the real rows go in, the pad rows were written at birth -- the decode graph runner's own pattern
      (``DecodeCudaGraphRunner`` copies the raw rows into its persistent buffers and relies on the pre-filled padding). No ``torch.cat``, no new tensor.
    * ``b_shell`` / ``di_shell`` / ``si_shell`` -- the padded view objects of batch / draft input / sampling info, refreshed by ``__dict__.clear(); update(real)`` (C-level, no scan; stale
      attributes of an earlier round cannot survive, e.g. a ``formhp_chain_mark``).
    * ``pub`` / ``ready`` -- the persistent callables for ``on_publish`` / the deferred host read (no closure per round).
    """

    __slots__ = ("rung", "k", "bufs", "heads", "b_shell", "di_shell", "si_shell", "bs_fn", "pub", "ready", "scanned", "late", "rounds", "hit0", "reals", "nones")

    def __init__(self, rung: int) -> None:
        self.rung = int(rung)
        self.k = 0
        self.bufs: Dict[str, list] = {}
        self.heads: Dict[str, list] = {}
        self.b_shell = self.di_shell = self.si_shell = None
        self.bs_fn = lambda r=self.rung: r      # ScheduleBatch.batch_size() is len(reqs): the padded view answers with the rung (the prep key's check asks it)
        self.pub = _Pub(self)
        self.ready = _ReadyPad(self)
        self.scanned: Dict[int, tuple] = {}
        self.late = 0                            # buffers born after the first round of this rung (a field that showed up late): named, never silent
        self.rounds = 0
        self.hit0 = None
        self.reals: set = set()
        self.nones: Dict[int, list] = {}         # real -> the rung-long list of None (the padded ``multimodal_inputs``), built once per real size

    def none_list(self, real: int) -> list:
        lst = self.nones.get(real)
        if lst is None:
            lst = self.nones[real] = [None] * self.rung
        return lst

    def make(self, key: str, src: torch.Tensor, fill: Any) -> list:
        r = self.rung
        bufs = [torch.full((r, *src.shape[1:]), fill, dtype=src.dtype, device=src.device) for _ in range(RING)]
        self.bufs[key] = bufs
        self.heads[key] = [[None] + [b[:n] for n in range(1, r)] for b in bufs]
        if self.rounds:
            self.late += 1
            logger.warning("%s LATE-BUFFER rung=%d key=%s born after the first padded round (a field that was None at birth); counted in alloc_per_round", MARK, r, key)
        return bufs

    def put(self, key: str, real: int, src: torch.Tensor, fill: Any) -> torch.Tensor:
        """The real rows of ``src`` into the current ring slot of ``key``; returns the rung-sized buffer (pad rows untouched since birth)."""
        if int(src.shape[0]) != real:
            # CX3B5 (BS16F boot 13:58: "The size of tensor a (11) must match the size of tensor b (12)" at ``put("d.new_seq_lens", 11, ..)``): a row field whose length is not the
            # round's row count is never copied into a [real] head (a crash of the scheduler thread) -- a named refusal; run_padded leaves THIS round on its real bs
            raise RoundPadUnsupported(f"{key} has {int(src.shape[0])} rows, the round has {real}")
        bufs = self.bufs.get(key)
        if bufs is None:
            bufs = self.make(key, src, fill)
        self.heads[key][self.k][real].copy_(src)
        return bufs[self.k]


class _Pub:
    __slots__ = ("fr", "fn", "real")

    def __init__(self, fr: PadFrame) -> None:
        self.fr, self.fn, self.real = fr, None, 0

    def __call__(self, t: Any) -> Any:
        if isinstance(t, torch.Tensor) and int(t.shape[0]) == self.fr.rung:
            t = t[: self.real]
        return self.fn(t)


class _ReadyPad:
    """The scheduler's deferred host read, then the padded host mirrors from the real ones (the same ring slot as this round's other inputs)."""

    __slots__ = ("fr", "fn", "batch", "real")

    def __init__(self, fr: PadFrame) -> None:
        self.fr, self.fn, self.batch, self.real = fr, None, None, 0

    def __call__(self) -> Any:
        fr, batch, real = self.fr, self.batch, self.real
        r = self.fn()
        sl = getattr(batch, "seq_lens_cpu", None)
        if isinstance(sl, torch.Tensor):
            fr.b_shell.seq_lens_cpu = fr.put("b.seq_lens_cpu", real, sl, 1)
            fr.b_shell.seq_lens_sum = int(batch.seq_lens_sum) + fr.rung - real
        di = batch.spec_info
        nk = getattr(di, "nxt_kv_lens_cpu", None)
        if isinstance(nk, torch.Tensor):
            fr.di_shell.nxt_kv_lens_cpu = fr.put("d.nxt_kv_lens_cpu", real, nk, 1)
            fr.di_shell.nxt_kv_lens_sum = int(di.nxt_kv_lens_sum) + fr.rung - real
        return r


def _rung_table(d: dict, ladder: Sequence[int]) -> Tuple[int, ...]:
    """index = real bs -> its rung (0 = not padded: on a rung, above the top rung). Built once per ladder."""
    cur = d.get("_roundpad_rungs")
    if cur is not None and (cur[0] is ladder or cur[0] == ladder):
        return cur[1]
    top = max((int(b) for b in ladder), default=0)
    tab = (0,) + tuple((lambda p: (p.rung if p is not None else 0))(_plan(n, ladder)) for n in range(1, top + 1))
    d["_roundpad_rungs"] = (ladder, tab)
    return tab


def real_rows(batch: Any, bs: int) -> int:
    """The number of REAL requests of a round whose tensors may be padded to a rung (the padded view carries ``roundpad_real``; every other batch is its own count)."""
    r = getattr(batch, "roundpad_real", None)
    return int(r) if r else int(bs)


def real_slots(batch: Any) -> Any:
    """The scheduler's own ``req_pool_indices`` object of the round (the FutureMap-slot identity the next round's ``spec_info.future_indices`` points at), also from a padded view."""
    r = getattr(batch, "roundpad_rpi", None)
    return r if r is not None else batch.req_pool_indices


def _refresh(shell: Any, src: Any) -> dict:
    d = shell.__dict__
    d.clear()
    d.update(src.__dict__)
    return d


def pad_sampling_into(fr: PadFrame, si: Any, real: int) -> Any:
    """The sampling info of the padded view (greedy defaults in the pad rows; flags unchanged: a padded row never changes ``is_all_greedy``)."""
    if si is None:
        return None
    if fr.si_shell is None:
        fr.si_shell = copy.copy(si)
    d = _refresh(fr.si_shell, si)
    rows = real
    for name, fill in _SAMPLING_PAD:
        v = d.get(name)
        if isinstance(v, torch.Tensor) and v.dim() >= 1 and int(v.shape[0]) == rows:
            d[name] = fr.put("s." + name, real, v, fill)
    return fr.si_shell


def unpad_result(res: Any, real: int, rung: int, block: int) -> Any:
    """The round's result on the REAL rows: tensors cut (slice views), the next draft input cut (host mirror and its sum rebuilt), the logits rows cut. Aggregates the worker returns are
    per-row tensors only (the scalar counters of the scheduler's result are computed by the scheduler from ``accept_lens``)."""
    nt = real * int(block)
    if getattr(res, "accept_lens", None) is not None:
        res.accept_lens = _cut(res.accept_lens, real)
    if getattr(res, "new_seq_lens", None) is not None:
        res.new_seq_lens = _cut(res.new_seq_lens, real)
    ids = getattr(res, "next_token_ids", None)
    if isinstance(ids, torch.Tensor) and int(ids.shape[0]) == rung * int(block):
        res.next_token_ids = _cut(ids, nt)
    lo = getattr(res, "logits_output", None)
    if lo is not None:
        for name in _LOGITS_ROW_FIELDS:
            v = getattr(lo, name, None)
            if isinstance(v, torch.Tensor) and v.dim() >= 1 and int(v.shape[0]) == rung * int(block):
                setattr(lo, name, _cut(v, nt))
    nd = getattr(res, "next_draft_input", None)
    if nd is not None:
        for name, _f in _DRAFT_PAD:
            v = getattr(nd, name, None)
            if isinstance(v, torch.Tensor) and v.dim() >= 1 and int(v.shape[0]) == rung:
                setattr(nd, name, _cut(v, real))
        n = getattr(nd, "nxt_kv_lens_cpu", None)
        if isinstance(n, torch.Tensor) and getattr(nd, "nxt_kv_lens_sum", None) is not None:
            nd.nxt_kv_lens_sum = int(n.sum())
    return res


def check_pad_convention(worker: Any) -> None:
    """Prerequisite (once per process): the pool's padding convention really is what the padding relies on -- row 0 of the request pool maps KV slot 0, its mamba mapping is slot 0 and mamba
    slot 0 is the reserved dummy slot (never allocated). Raises :class:`RoundPadUnsupported` naming the first violation."""
    pool = getattr(getattr(worker, "model_runner", None), "req_to_token_pool", None)
    if pool is None:
        raise RoundPadUnsupported("no-request-pool")
    r2t = getattr(pool, "req_to_token", None)
    if isinstance(r2t, torch.Tensor) and int(r2t[0].abs().sum().item()) != 0:
        raise RoundPadUnsupported("pad-row-0-is-mapped")
    mp = getattr(pool, "mamba_pool", None)
    if mp is None:
        return                                            # no recurrent state: nothing else to protect
    mapping = getattr(pool, "req_index_to_mamba_index_mapping", None)
    if not isinstance(mapping, torch.Tensor):
        raise RoundPadUnsupported("no-mamba-mapping")
    if int(mapping[0].item()) != 0:
        raise RoundPadUnsupported(f"pad-row-mamba-slot-is-{int(mapping[0].item())}-not-0")
    alloc = getattr(pool, "mamba_allocator", None)
    used = getattr(alloc, "slot_used", None)
    if isinstance(used, torch.Tensor) and bool(used[0].item()):
        raise RoundPadUnsupported("mamba-slot-0-is-allocated")
    free = getattr(alloc, "free_slots", None)
    if isinstance(free, torch.Tensor) and int((free == 0).sum().item()) != 0:
        raise RoundPadUnsupported("mamba-slot-0-is-on-the-free-list")


def _fallback(worker: Any, why: str) -> None:
    worker.__dict__["_roundpad_off"] = why
    logger.warning("%s FALLBACK why=%s -- the round keeps the real batch size (package (a): every bs is warmed, no padding)", MARK, why)


def _frame(d: dict, rung: int) -> PadFrame:
    frames = d.get("_roundpad_frames")
    if frames is None:
        frames = d["_roundpad_frames"] = {}
    fr = frames.get(rung)
    if fr is None:
        fr = frames[rung] = PadFrame(rung)
    return fr


def _pad_round(fr: "PadFrame", batch: Any, di: Any, real: int, rung: int) -> None:
    """The padding of one round into the rung's ring slot (the shells' attribute dicts are refreshed, the scheduler's batch is never written). Raises :class:`RoundPadUnsupported` for a row
    field whose length is not ``real`` (see ``PadFrame.put``)."""
    put = fr.put
    pad = rung - real
    if fr.b_shell is None:
        fr.b_shell = copy.copy(batch)
        fr.di_shell = copy.copy(di)
    bd = _refresh(fr.b_shell, batch)
    bd["req_pool_indices"] = put("b.req_pool_indices", real, batch.req_pool_indices, 0)
    bd["seq_lens"] = put("b.seq_lens", real, batch.seq_lens, 1)
    sl = bd.get("seq_lens_cpu")
    if isinstance(sl, torch.Tensor):
        bd["seq_lens_cpu"] = put("b.seq_lens_cpu", real, sl, 1)
    ssum = bd.get("seq_lens_sum")
    if ssum is not None:
        bd["seq_lens_sum"] = int(ssum) + pad
    ob = bd.get("orig_seq_lens")
    if isinstance(ob, torch.Tensor):
        bd["orig_seq_lens"] = put("b.orig_seq_lens", real, ob, 1)
    for _nm, _fill in _BATCH_ROW_PADS:
        v = bd.get(_nm)
        if isinstance(v, torch.Tensor) and v.dim() >= 1:
            bd[_nm] = put("b." + _nm, real, v, _fill)
    mm = bd.get("multimodal_inputs")
    if isinstance(mm, (list, tuple)):
        if len(mm) != real:
            raise RoundPadUnsupported(f"multimodal_inputs has {len(mm)} entries, the round has {real}")
        bd["multimodal_inputs"] = fr.none_list(real)
    dd = _refresh(fr.di_shell, di)
    dd["bonus_tokens"] = put("d.bonus_tokens", real, di.bonus_tokens, 0)
    nsl = dd.get("new_seq_lens")
    if isinstance(nsl, torch.Tensor):
        if int(nsl.shape[0]) != real:
            # CX3B5: ``new_seq_lens`` is a LEGACY field of DFlashDraftInputV2 (dflash_info_v2.py:63 "DFLASH relays via FutureMap so these are unused"): the FutureMap resolve fills bonus_tokens
            # (overlap_utils.py:~837) but never this one, and filter_batch returns early when ``future_indices`` is set (dflash_info_v2.py:316-318) -- after a request finished it keeps the
            # PRE-filter length (12 beside 11 rows, BS16F). No reader in the round (the worker only WRITES the next one); the round's own committed lengths are batch.seq_lens
            # (resolve_seq_lens: ``batch.seq_lens = new_seq_lens_buf[fi]``), so those stand in.
            nsl = batch.seq_lens
        dd["new_seq_lens"] = put("d.new_seq_lens", real, nsl, 1)
    nk = dd.get("nxt_kv_lens_cpu")
    if isinstance(nk, torch.Tensor):
        dd["nxt_kv_lens_cpu"] = put("d.nxt_kv_lens_cpu", real, nk, 1)
        if dd.get("nxt_kv_lens_sum") is not None:
            dd["nxt_kv_lens_sum"] = int(dd["nxt_kv_lens_sum"]) + pad
    bd["spec_info"] = fr.di_shell
    bd["sampling_info"] = pad_sampling_into(fr, getattr(batch, "sampling_info", None), real)
    bd["batch_size"] = fr.bs_fn
    bd["roundpad_real"] = real                       # the chain gates count REAL rows (dflash_draft_chain.real_rows)
    bd["roundpad_rpi"] = batch.req_pool_indices      # the scheduler's slot object (what the next round's spec_info.future_indices names)


def run_padded(worker: Any, batch: Any, on_publish: Any, seq_lens_cpu_ready: Any, ladder: Sequence[int]) -> Any:
    """Called first by ``forward_batch_generation``. -> :data:`NOT_PADDED` (the caller runs the round as before) or the round's result on the real rows.

    Per padded round: the exits (a table lookup), ``plain_batch`` (a few attribute reads), one ``copy_`` of the real rows per input field into the rung's prebuilt buffer, two dict refreshes,
    the round, slice views of its results. No ``torch.cat`` / ``narrow`` / ``empty`` / ``clone``, no ``vars()`` scan (that runs once per (real bs, attribute count))."""
    d = worker.__dict__
    if d.get("_roundpad_busy") or d.get("_roundpad_off"):
        return NOT_PADDED
    # hotfix 10.11. (7xc5b2-Boot): never pad inside a CUDA graph capture -- the capture runs each rung's own bs, and _self_check's
    # host reads (al.to("cpu"), .item()) are illegal there ("Cannot copy between CPU and CUDA tensors during CUDA graph capture").
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return NOT_PADDED
    on = d.get("_roundpad_on")
    if on is None:
        on = d["_roundpad_on"] = enabled()           # read once per worker, not per round
    if not on:
        return NOT_PADDED
    try:
        real = len(batch.seq_lens)                   # the cheap exits first (bs <= 8, on a rung, above the top rung): one table lookup per round
    except Exception:  # noqa: BLE001 -- an idle / foreign batch has no row tensors: not ours
        return NOT_PADDED
    tab = _rung_table(d, ladder)
    rung = tab[real] if real < len(tab) else 0
    if not rung:
        return NOT_PADDED
    di = getattr(batch, "spec_info", None)
    ok, why = plain_batch(batch, di)
    if not ok:
        if why not in ("not-a-decode-round", "extend-in-batch"):
            _say_once(worker, "np:" + why, "%s NOT PADDED why=%s (this round keeps its real bs)", MARK, why)
        return NOT_PADDED
    fr = _frame(d, rung)
    fp = len(batch.__dict__)
    sc = fr.scanned.get(real)
    if sc is None or sc[0] != fp:
        sc = fr.scanned[real] = (fp, tuple(unhandled_row_fields(batch, PadPlan(real, rung))))
    if sc[1]:
        _say_once(worker, "np:rows:" + ",".join(sc[1]), "%s NOT PADDED why=unpadded-row-field:%s (this round keeps its real bs; the field is not rebuilt by the padding yet)", MARK, ",".join(sc[1]))
        return NOT_PADDED
    if "_roundpad_convention" not in d:
        try:
            check_pad_convention(worker)
            d["_roundpad_convention"] = True
        except RoundPadUnsupported as exc:
            _fallback(worker, str(exc))
            return NOT_PADDED
        except Exception as exc:  # noqa: BLE001 -- a prerequisite that cannot be read is a prerequisite that failed
            _fallback(worker, f"prerequisite-unreadable:{type(exc).__name__}:{exc}")
            return NOT_PADDED
    block = d.get("_roundpad_block")
    if block is None:
        block = int(getattr(worker, "block_size", 0) or 0)
        if block <= 0:
            _fallback(worker, "no-block-size")
            return NOT_PADDED
        d["_roundpad_block"] = block
    checked = d.setdefault("_roundpad_checked", set())
    first = rung not in checked
    pad = rung - real

    # ---- pad: the real rows into the rung's buffers (ring slot of this round) ----------------------------------------------------------------------
    fr.k = (fr.k + 1) % RING
    try:
        _pad_round(fr, batch, di, real, rung)
    except RoundPadUnsupported as exc:   # CX3B5: a field of the wrong length -- this round keeps its real bs, named once per reason; the scheduler's batch was never touched
        _say_once(worker, "np:len:" + str(exc), "%s NOT PADDED why=row-length:%s (this round keeps its real bs)", MARK, exc)
        return NOT_PADDED
    padded = fr.b_shell
    pub = None
    if on_publish is not None:
        pub = fr.pub
        pub.fn, pub.real = on_publish, real
    ready = None
    if seq_lens_cpu_ready is not None:
        ready = fr.ready
        ready.fn, ready.batch, ready.real = seq_lens_cpu_ready, batch, real
    if first:
        _say_once(worker, f"on:{rung}", "%s ON rung=%d real_bs=%d alloc_per_round=0 chain_kept=pending (bs %d..%d share the keys of rung %d; padded rows: req row 0 / KV slot 0 / mamba slot 0)", MARK, rung, real,
                  rung - 1, rung, rung)
        st0 = d.get("_draft_chain")
        fr.hit0 = int(getattr(st0, "hit", 0)) if st0 is not None else None
    d["_roundpad_busy"] = True
    try:
        res = worker.forward_batch_generation(padded, on_publish=pub, seq_lens_cpu_ready=ready)
    finally:
        d["_roundpad_busy"] = False
    if first:
        _self_check(worker, padded, res, PadPlan(real, rung), block)
        checked.add(rung)
    # what ``prepare_for_verify`` wrote on the batch it was handed (the padded view) goes back to the scheduler's batch, cut to the real rows
    ocl = getattr(padded, "out_cache_loc", None)
    if isinstance(ocl, torch.Tensor) and int(ocl.shape[0]) == rung * block:
        batch.out_cache_loc = ocl[: real * block]
    for a in ("forward_mode", "capture_hidden_mode"):
        if a in padded.__dict__:
            setattr(batch, a, padded.__dict__[a])
    iid = getattr(padded, "input_ids", None)
    if isinstance(iid, torch.Tensor) and int(iid.shape[0]) == rung * block:
        batch.input_ids = iid[: real * block]
    unpad_result(res, real, rung, block)
    d["_roundpad_rounds"] = d.get("_roundpad_rounds", 0) + 1
    fr.rounds += 1
    if fr.rounds == EVIDENCE_AT:
        _evidence(worker, fr, real)
    return res


def _evidence(worker: Any, fr: PadFrame, real: int) -> None:
    """The boot evidence line of a rung (once, at its EVIDENCE_AT-th padded round): buffers born after the first round / chain blocks that survived the padding."""
    st = worker.__dict__.get("_draft_chain")
    kept = "na"
    if st is not None and fr.hit0 is not None:
        kept = 1 if int(getattr(st, "hit", 0)) > fr.hit0 else 0
    logger.info("%s rung=%d real_bs=%d alloc_per_round=%s chain_kept=%s rounds=%d", MARK, fr.rung, real, 0 if not fr.late else f"{fr.late}-late-buffers", kept, fr.rounds)


def _self_check(worker: Any, padded: Any, res: Any, plan: PadPlan, block: int) -> None:
    """The hard check of the FIRST padded round of a rung (one device read, never per round): the padded rows wrote only the pad slot, the round's per-row outputs have the rung's shape and
    sane values. A violation sets the fallback and RAISES (a loud failure of this round, never a silent wrong result)."""
    try:
        ocl = getattr(padded, "out_cache_loc", None)
        if isinstance(ocl, torch.Tensor) and int(ocl.shape[0]) == plan.rung * block and plan.pad:
            bad = int((ocl[plan.real * block:] != 0).sum().item())
            if bad:
                raise RoundPadUnsupported(f"padded-rows-kv-loc-not-pad-slot:{bad}")
        for nm in ("mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens"):   # CX1B3: the pad rows never carry a track slot / mask (one read, first round of a rung)
            tv = getattr(padded, nm, None)
            if isinstance(tv, torch.Tensor) and int(tv.shape[0]) == plan.rung and plan.pad:
                badt = int((tv[plan.real:] != 0).sum().item())
                if badt:
                    raise RoundPadUnsupported(f"padded-rows-{nm}-not-zero:{badt}")
        al = getattr(res, "accept_lens", None)
        if not isinstance(al, torch.Tensor) or int(al.shape[0]) != plan.rung:
            raise RoundPadUnsupported(f"accept-lens-shape:{None if al is None else tuple(al.shape)}")
        a = al.to("cpu")
        if int(a[: plan.real].min().item()) < 1 or int(a[: plan.real].max().item()) > block:
            raise RoundPadUnsupported(f"real-accept-lens-out-of-range:{a[: plan.real].tolist()}")
        ids = getattr(res, "next_token_ids", None)
        if not isinstance(ids, torch.Tensor) or int(ids.shape[0]) != plan.rung * block:
            raise RoundPadUnsupported("next-token-ids-shape")
    except RoundPadUnsupported as exc:
        _fallback(worker, str(exc))
        raise RuntimeError(f"{MARK} self-check FAILED on the first padded round of rung {plan.rung} (real {plan.real}): {exc} -- named fallback set; this round is failed loudly") from exc
    logger.info("%s padded rows wrote only pad slot=ok rung=%d real=%d kv_loc=0 mamba_slot=0 accept_real=[1,%d]", MARK, plan.rung, plan.real, block)


def worker_ladder(worker: Any) -> Sequence[int]:
    """The captured decode ladder of this launch (``formhp_rows``: the explicit ``--cuda-graph-bs-decode`` list, else the dense 1..max_running which pads nothing). Cached on the worker."""
    d = worker.__dict__
    lad = d.get("_roundpad_ladder")
    if lad is None:
        try:
            from flliper.srt import formhp_rows as _fr
            from flliper.srt.runtime_context import get_server_args

            lad = tuple(int(b) for b in _fr._capture_bs(get_server_args()))
        except Exception:  # noqa: BLE001 -- no ladder, no padding
            lad = ()
        d["_roundpad_ladder"] = lad
    return lad
