# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DRAFT-CHAIN (formhp-devdraft-b3-1028, Basalt port b3): the draft of round N+1 is launched at the END of round N, directly
behind verify N + its draft-KV append on the card, instead of at the start of round N+1 through the host.

Why. Basalt's decode window runs verify -> draft -> next verify on the GPU timeline with no host round trip between them
(``src/core/verify.cpp:3519-3527`` event kinds verify / commit / draft / idle-before-next-verify; ``src/spec/mtp.cpp:1040-1274``
the captured draft graphs). The DFLASH round (dflash_worker_v2.forward_batch_generation) drafts at the start of its own round:
block prep -> compact window rebuild -> draft forward -> selector, then the verify. With the early draft
(FLLIPER_PDFLIP_D_EARLY_DRAFT) that draft is already queued before the host waits for round N, but its host work (FORMHP-DSTEP
d_build + d_load + d_replay + d_fwd + d_sel + d_blk, formb164 bs1 ~2.5 ms) still sits between the round start and the verify
launch. Here it moves to the end of round N, behind the verify launch.

Every input of the draft of N+1 exists on the device at the end of round N: the bonus token and the post-verify lengths
(round N's accept), the draft KV of the committed tokens (round N's x_kv append), the target ``req_to_token`` rows (allocated by
``prepare_for_decode``), the request rows of the batch. The host values the draft PLAN reads are known too when every row is at
least one draft window long (page size 1: the compact length is ``min(len, W) == W``, the early-draft fact). The chained draft
runs the SAME code (the worker's ``_host_draft``) with round N's outputs in place of what round N+1's FutureMap resolve would
hand it -- the same values -- so the block is byte-identical to the one round N+1 would draft.

The four gates (all needed; tests/mutants in test_formhp_devdraft_b3_1028.py):

  1. KV reserve -- the target slots of N+1's block ``[seq_{N+1}, seq_{N+1} + B)`` exist only if ``prepare_for_decode`` of round N
     already allocated them: ``nxt_kv_lens[i] >= seq_N[i] + 2B`` (``seq_{N+1} <= seq_N + B``) on the EXACT host lengths of round N.
     The reserve goes from ``B + L`` to ``B + L + L`` while the chain is requested (:func:`reserve_extra`, hooked into
     mem_cache.common.get_alloc_reserve_per_decode, so the scheduler's admission estimate counts it too).
  2. Length >= W in every row -- at launch on round N's exact lengths, at consume as round N+1's own early-draft gate.
  3. Batch unchanged -- same bs, same requests in the same rows (object identity + req_pool_idx), and no other forward of this
     worker between the launch and the consume (a prefill / idle forward would move the draft RNG, the sampler buffers and the
     mapper between the two).
  4. Validity mark per request on the FutureMap relay -- round N's ``next_draft_input`` carries the chain token, and round N+1's
     ``spec_info`` must be that very object with its ``future_indices`` still the FutureMap slots round N relayed into
     (``DFlashDraftInputV2.filter_batch`` / ``merge_batch`` drop the mark; a filter re-slices ``future_indices``).
  5. No radix rewrite of a row's committed slots (formhp-dchain-remap-1103) -- every row's ``cache_protected_len`` is the one it had
     at the launch. Under overlap scheduling the result of a request's LAST prefill chunk is processed after the next decode round
     (the first one with that request) was launched, i.e. after its chained draft; that result's ``cache_unfinished_req`` inserts the
     prompt and, when the tree already holds the same tokens (a second request over the same conversation), frees the request's
     fresh slots and rewrites its ``req_to_token`` row to the tree's slots (unified_radix_cache ``_insert_helper`` dedup +
     ``req_to_token_pool.write``). The window of round N+1 then reads the OTHER copy's draft KV (same tokens, other bytes); the
     chained block read the request's own copy. Every rewrite of the protected range moves ``cache_protected_len`` (the write is
     ``[cache_protected_len, len(new_indices))``), so the host count is exact, no device read. Notaus
     ``FLLIPER_FORMHP_CHAIN_REMAP_GATE=0``.

Any gate violated at consume: the pre-drafted block is dropped (counted by reason) and the round drafts as before; the chained
writes (block KV of N+1 in the draft pool, window rows, the selector's buffers) are rewritten by that draft, row by row with the
same values for an unchanged row (the window-pool mapper maps an already-mapped slot to the same draft slot).

Self-test (boot): the first round whose chained block passes every gate drafts AGAIN the old way and compares bitwise -- the
block tokens of every greedy row and the selector's candidate lattice of every row (sampled rows draw fresh philox uniforms per
replay, the lattice is drawn before them). ``FORMHP-DRAFT-CHAIN self-test PASSED`` arms the chain; FAILED (or an error anywhere
in the chain) keeps the old path for the process. formhp-dchain-remap-1103: the inputs are held fixed -- the target slots of every
row's window are snapshotted before the chained draft and read again before the old-path draft; a row whose window moved (a writer
gate 5 does not see) is not a fixed input, the test is DEFERRED to a later round (never passed on it), at most
``FLLIPER_FORMHP_DRAFT_CHAIN_SELFTEST_TRIES`` (default 3) times. A failure confined to draft-cold rows (cold mark, or zero-KV hole
entries in the row's draft window) is retried in a later round within the same budget; a failure on a warm row, a block-prep
difference or an exhausted budget keeps the old path for the process. Switch ``FLLIPER_FORMHP_DRAFT_CHAIN`` (default on; 0/false/no/off = old path,
and no extra reserve). Stats line every ``FLLIPER_FORMHP_DRAFT_CHAIN_EVERY`` consume decisions (default 1024; 0 = none).

Preconditions (structural, logged once): the host's TP group is a world of one (Form B after the peer detach -- no collective in
the draft section, so a launched-then-dropped draft cannot desync a rank), the early draft armed, the compact draft cache with
page size 1, the Triton block prep, overlap scheduling (a deferred length read).

Fremdprojekte: Basalt (MIT) verify->draft->verify ordering; vLLM V1 ``GPUModelRunner.propose_draft_token_ids`` drafts step N+1
inside step N right after sampling, with a per-request discard mask (Apache-2.0); sglang spec-v2 EAGLE
``_draft_extend_for_decode`` at the end of the round (Apache-2.0, already in tree). None is code-portable into this worker (C++
engine / persistent input batch / EAGLE top-k state); the ordering, the device-length inputs and the per-request drop are taken.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_DRAFT_CHAIN"
EVERY_ENV = "FLLIPER_FORMHP_DRAFT_CHAIN_EVERY"
TAG = "FORMHP-DRAFT-CHAIN"
DIAG_TAG = "FORMHP-DRAFT-CHAIN-DIFF"
#: formhp-dchain-cause-1102: a side-read chunk's FINISH (draft-KV write of the prompt, mapper translate) counts as a forward of this
#: worker for gate 3. FLLIPER_FORMHP_CHAIN_FINISH_GATE=0 = the old count (only forward_batch_generation / forward_extend_prepare).
FINISH_GATE_ENV = "FLLIPER_FORMHP_CHAIN_FINISH_GATE"
#: the self-test's failure names the differing input (window slots / window K bytes / hole slot / forward path) instead of only
#: "candidate lattice differs"; read once per process, at the failure. FLLIPER_FORMHP_DRAFT_CHAIN_DIAG=0 = the short line only.
DIAG_ENV = "FLLIPER_FORMHP_DRAFT_CHAIN_DIAG"
#: formhp-dchain-remap-1103: gate 5 (a radix rewrite of a row's committed slots between launch and consume drops the block). 0 = off.
REMAP_GATE_ENV = "FLLIPER_FORMHP_CHAIN_REMAP_GATE"
#: formhp-dchain-remap-1103: how many self-test rounds may be deferred (moved inputs) or retried (failure on draft-cold rows only)
#: before the chain goes off for the process. 0 = the first such round already turns it off.
TRIES_ENV = "FLLIPER_FORMHP_DRAFT_CHAIN_SELFTEST_TRIES"
DEFAULT_TRIES = 3
DEFAULT_EVERY = 1024

#: consume-time drop reasons (gate 2 / 3 / 4) and launch-time skip reasons (gate 1 / 2 + structure)
DROP_REASONS = ("batch", "fwd", "mark", "slots", "remap", "short", "selftest", "none")
SKIP_REASONS = ("kv_reserve", "short", "struct", "deferred", "error")


def switch_on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def finish_gate_on() -> bool:
    return str(os.environ.get(FINISH_GATE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def diag_on() -> bool:
    return str(os.environ.get(DIAG_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def remap_gate_on() -> bool:
    return str(os.environ.get(REMAP_GATE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def selftest_tries() -> int:
    raw = str(os.environ.get(TRIES_ENV, "") or "").strip()
    if not raw:
        return DEFAULT_TRIES
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("%s %s=%r is not an integer -> %d", TAG, TRIES_ENV, raw, DEFAULT_TRIES)
        return DEFAULT_TRIES


def _formhp_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP", "") or "").strip().lower() in ("1", "true", "yes", "on")


def every() -> int:
    raw = str(os.environ.get(EVERY_ENV, "") or "").strip()
    if not raw:
        return DEFAULT_EVERY
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("%s %s=%r is not an integer -> %d", TAG, EVERY_ENV, raw, DEFAULT_EVERY)
        return DEFAULT_EVERY


def reserve_extra(server_args: Any, commit_lag: int) -> int:
    """Gate 1's reserve: one more verify commit (``commit_lag``, = max draft tokens under overlap) per decode request, only on a
    Form B DFLASH rank with the chain requested and overlap on (``commit_lag > 0``). 0 everywhere else -- the reserve of every
    other configuration is untouched."""
    if int(commit_lag) <= 0 or not switch_on() or not _formhp_on():
        return 0
    algo = str(getattr(server_args, "speculative_algorithm", "") or "").upper()
    if algo != "DFLASH":
        return 0
    return int(commit_lag)


# ---------------------------------------------------------------------------------------------------------------------------------
# gates (pure, CPU)
# ---------------------------------------------------------------------------------------------------------------------------------
def gate_launch(
    *,
    seq_lens_exact: Optional[torch.Tensor],
    nxt_kv_lens: Optional[torch.Tensor],
    bs: int,
    block: int,
    window: Optional[int],
    len_data: bool = False,
    real_bs: Optional[int] = None,
) -> Optional[str]:
    """Launch-time gates on round N's EXACT host lengths (None = launch). Gate 2: every row >= the window (then every row of N+1
    too: decode lengths never shrink) -- not under the draft's lengths-as-data plan (``len_data``, cxx-dauerschleife-1105 §16: the
    plan on the length bounds takes any row length <= the bound, the device lengths reach the kernels on the device). Gate 1: the allocation
    watermark of every row covers N+1's whole block.

    ``real_bs`` (formhp-roundpad2-1110): a round padded to a ladder rung has ``bs`` = the rung rows in its host mirrors; the pad rows carry the pad fill (length 1), which is neither
    >= the window nor a kv reserve. Only the first ``real_bs`` rows are requests: the gates count THEM (without it every padded intermediate bs lost its pre-drafted chain block)."""
    if seq_lens_exact is None or nxt_kv_lens is None or window is None or bs <= 0:
        return "deferred"
    lo = seq_lens_exact.reshape(-1).tolist()  # host tensors of <= max_running_requests rows: plain ints, no torch op per round
    up = nxt_kv_lens.reshape(-1).tolist()
    if len(lo) != int(bs) or len(up) != int(bs):
        return "deferred"
    if real_bs is not None and 0 < int(real_bs) < int(bs):
        lo, up = lo[: int(real_bs)], up[: int(real_bs)]
    if min(lo) < int(window) and not len_data:
        return "short"
    if any(u < l + 2 * int(block) for l, u in zip(lo, up)):
        return "kv_reserve"
    return None


@dataclass
class ChainToken:
    """The pre-drafted block of round N+1, as launched at the end of round N (host facts only; the block lives in the worker's
    draft buffers until round N+1 consumes or redrafts it)."""

    fwd_seq: int
    bs: int
    rows: Tuple[Tuple[int, int], ...]
    future_slots: Any
    selector_sample: Any = None
    #: self-test mode only: clones of the chained block prep (block ids, positions, verify slots) for the bitwise compare
    prep: Optional[Tuple[torch.Tensor, ...]] = None
    #: self-test mode only: the draft-side state right after the chained draft (``probe_dict``), for the failure's input diff
    probe: Optional[dict] = None
    #: gate 5 (formhp-dchain-remap-1103): every row's ``cache_protected_len`` at the launch (None = gate off)
    prot: Optional[Tuple[int, ...]] = None
    #: self-test mode only: the TARGET slots of every row's window ``[len - W, len)``, snapshotted before the chained draft read them
    twin: Optional[torch.Tensor] = None
    #: qwen-1224 (FORMHP-RUN-WRONG-ROW): the tail recording that ran round N -- its persistent outputs hold these rows' lengths and bonus tokens, nobody else's do (None = the Python stretch made the block)
    outs_of: Any = None


def real_bs(batch: Any, bs: int) -> int:
    """The number of REAL requests of the round (formhp-roundpad2-1110): the padded view of FORMHP-ROUNDPAD carries ``roundpad_real``; any other batch is its own ``bs``. The chain token
    and both gates count against this number, so a batch padded to its rung neither fails the launch gates on pad rows nor drops the block at the consume gate (``bs != token.bs``)."""
    r = getattr(batch, "roundpad_real", None)
    return int(r) if r else int(bs)


def real_slots(batch: Any) -> Any:
    """The scheduler's own ``req_pool_indices`` of the round (also from a padded view): the FutureMap-slot object the next round's ``spec_info.future_indices`` names (gate 4)."""
    r = getattr(batch, "roundpad_rpi", None)
    return r if r is not None else batch.req_pool_indices


def batch_rows(reqs: Sequence[Any]) -> Tuple[Tuple[int, int], ...]:
    return tuple((id(r), int(getattr(r, "req_pool_idx", -1) if getattr(r, "req_pool_idx", None) is not None else -1)) for r in reqs)


def batch_prot(reqs: Sequence[Any]) -> Optional[Tuple[int, ...]]:
    """Gate 5's host fact: every row's ``cache_protected_len`` (the end of the range a radix insert may rewrite), or None with the
    gate off (formhp-dchain-remap-1103)."""
    if not remap_gate_on():
        return None
    return tuple(int(getattr(r, "cache_protected_len", 0) or 0) for r in reqs)


def gate_consume(
    token: Optional[ChainToken],
    *,
    draft_input: Any,
    reqs: Sequence[Any],
    bs: int,
    fwd_seq: int,
    early_draft: bool,
) -> Optional[str]:
    """Consume-time gates (None = take the chained block). Gate 3: same bs, same requests in the same rows, no other forward of
    this worker in between. Gate 4: round N+1's spec_info is the relayed next_draft_input that carries this token, and its
    ``future_indices`` are still the FutureMap slots round N relayed into. Gate 5: no radix rewrite of a row's committed slots
    (``cache_protected_len`` unchanged). Gate 2: round N+1's own early-draft verdict."""
    if token is None:
        return "none"
    if int(bs) != int(token.bs) or batch_rows(reqs) != token.rows:
        return "batch"
    if int(fwd_seq) != int(token.fwd_seq) + 1:
        return "fwd"
    if getattr(draft_input, "formhp_chain_mark", None) is not token:
        return "mark"
    if getattr(draft_input, "future_indices", None) is not token.future_slots:
        return "slots"
    if token.prot is not None and tuple(int(getattr(r, "cache_protected_len", 0) or 0) for r in reqs) != token.prot:
        return "remap"
    if not early_draft:
        return "short"
    return None


# ---------------------------------------------------------------------------------------------------------------------------------
# self-test compare
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class ChainSnapshot:
    tokens: torch.Tensor
    greedy: torch.Tensor
    candidates: Optional[torch.Tensor] = None


def snapshot(draft_tokens: torch.Tensor, greedy: torch.Tensor, candidates: Optional[torch.Tensor]) -> ChainSnapshot:
    return ChainSnapshot(
        tokens=draft_tokens.detach().clone(),
        greedy=greedy.detach().to(torch.bool).clone(),
        candidates=None if candidates is None else candidates.detach().clone(),
    )


_PREP_NAMES = ("block_ids", "positions", "verify_slots")


def compare(
    snap: ChainSnapshot,
    draft_tokens: torch.Tensor,
    candidates: Optional[torch.Tensor],
    *,
    prep_then: Optional[Sequence[torch.Tensor]] = None,
    prep_now: Optional[Sequence[torch.Tensor]] = None,
    skip_rows: Sequence[int] = (),
) -> Tuple[bool, str]:
    """Bitwise: the block prep the chain ran at the end of round N against round N+1's own (bonus anchor, positions, verify slots
    -- gate 1's slots), the block of every greedy row (anchor + drafted tokens) and the candidate lattice of every row. Host reads
    only (once per process)."""
    bad = []
    if prep_then is None or prep_now is None:
        bad.append("block prep snapshot missing")
    else:
        for name, x, y in zip(_PREP_NAMES, prep_then, prep_now):
            xc, yc = x.detach().to("cpu"), y.detach().to("cpu")
            if xc.shape != yc.shape:
                bad.append(f"{name} shape {tuple(xc.shape)} != {tuple(yc.shape)}")
            elif not torch.equal(xc, yc):
                rows = torch.nonzero((xc != yc).reshape(xc.shape[0], -1).any(dim=1)).reshape(-1).tolist()
                bad.append(f"{name} differs in rows {rows}")
    # formhp-dchain-cold-1101 (formb230p): rows of a DRAFT-COLD request (its prefix came back without draft KV: the window rows hold
    # the previous occupants' bytes / holes, other writers' slots move between the two drafts) are not comparable -- the block and the
    # lattice of the other rows are. The block prep (anchor, positions, verify slots) is host-derived and stays compared for every row
    skip = sorted(set(int(r) for r in skip_rows))
    nrows = int(draft_tokens.shape[0])
    keep = torch.tensor([i not in skip for i in range(nrows)], dtype=torch.bool)
    a = snap.tokens.to("cpu")
    b = draft_tokens.detach().to("cpu")
    g = snap.greedy.to("cpu").reshape(-1)
    if a.shape != b.shape:
        return False, "; ".join(bad + [f"block shape {tuple(a.shape)} != {tuple(b.shape)}"])
    if int(g.numel()) != int(a.shape[0]):
        return False, "; ".join(bad + [f"greedy mask rows {int(g.numel())} != bs {int(a.shape[0])}"])
    g = g & keep if int(g.numel()) == nrows else g
    if bool(g.any()):
        diff = (a[g] != b[g]).any(dim=1)
        if bool(diff.any()):
            rows = torch.nonzero(g).reshape(-1)[diff].tolist()
            bad.append(f"block differs in greedy rows {rows}")
    ncand = 0
    if snap.candidates is not None:
        if candidates is None:
            bad.append("candidate lattice missing on the old path")
        else:
            ca = snap.candidates.to("cpu")
            cb = candidates.detach().to("cpu")
            if ca.shape != cb.shape:
                bad.append(f"candidate shape {tuple(ca.shape)} != {tuple(cb.shape)}")
            elif not torch.equal(ca[keep], cb[keep]):
                rows = torch.nonzero((ca != cb).reshape(ca.shape[0], -1).any(dim=1) & keep).reshape(-1).tolist()
                bad.append(f"candidate lattice differs in rows {rows}")
            ncand = int(ca[keep].numel())
    if bad:
        return False, "; ".join(bad)
    return True, (f"rows={int(a.shape[0])} greedy_rows={int(g.sum())} block_ids={int(a.numel())} candidates={ncand}"
                  + (f"; draft-cold rows {skip} not compared" if skip else ""))


def moved_rows(then: Optional[torch.Tensor], now: Optional[torch.Tensor]) -> Optional[list]:
    """formhp-dchain-remap-1103: the rows whose window TARGET slots differ between the snapshot before the chained draft and the one
    before the old-path draft (None = no snapshot: nothing known, nothing excused). A shape change moves every row."""
    if then is None or now is None:
        return None
    a, b = then.detach().to("cpu"), now.detach().to("cpu")
    if a.shape != b.shape:
        return list(range(int(max(a.shape[0], b.shape[0]))))
    return torch.nonzero((a != b).reshape(a.shape[0], -1).any(dim=1)).reshape(-1).tolist()


def failure_rows(
    snap: ChainSnapshot,
    draft_tokens: torch.Tensor,
    candidates: Optional[torch.Tensor],
    *,
    prep_then: Optional[Sequence[torch.Tensor]],
    prep_now: Optional[Sequence[torch.Tensor]],
) -> Tuple[bool, list]:
    """formhp-dchain-remap-1103: ``(prep_equal, rows)`` of a failed compare -- whether the host-derived block prep is equal, and the
    rows whose greedy block or candidate lattice differ. A missing snapshot / shape change counts as a prep difference (never
    retried)."""
    if prep_then is None or prep_now is None:
        return False, []
    for x, y in zip(prep_then, prep_now):
        xc, yc = x.detach().to("cpu"), y.detach().to("cpu")
        if xc.shape != yc.shape or not torch.equal(xc, yc):
            return False, []
    a, b = snap.tokens.to("cpu"), draft_tokens.detach().to("cpu")
    if a.shape != b.shape:
        return False, []
    rows = set()
    g = snap.greedy.to("cpu").reshape(-1)
    if int(g.numel()) == int(a.shape[0]) and bool(g.any()):
        rows |= set(torch.nonzero(g & (a != b).any(dim=1)).reshape(-1).tolist())
    if snap.candidates is not None:
        if candidates is None:
            return False, []
        ca, cb = snap.candidates.to("cpu"), candidates.detach().to("cpu")
        if ca.shape != cb.shape:
            return False, []
        rows |= set(torch.nonzero((ca != cb).reshape(ca.shape[0], -1).any(dim=1)).reshape(-1).tolist())
    return True, sorted(rows)


def failure_retryable(prep_equal: bool, rows: Sequence[int], cold_rows: Sequence[int]) -> bool:
    """A failed self-test is retried only when the block prep is equal and EVERY differing row is draft-cold by evidence (cold mark
    or zero-KV hole entries in its draft window). A warm row that differs is a chain defect: never retried."""
    return bool(prep_equal and rows and set(int(r) for r in rows) <= set(int(r) for r in cold_rows))


# ---------------------------------------------------------------------------------------------------------------------------------
# self-test failure diagnosis (pure, CPU): which INPUT of the draft differs between the chained draft and the old-path draft
# ---------------------------------------------------------------------------------------------------------------------------------
def describe_lattice(ca: torch.Tensor, cb: torch.Tensor, rows: Sequence[int], limit: int = 3) -> str:
    """The candidate-lattice difference of the named rows: how many entries differ, at which draft positions, whether the per-position
    candidate SETS are equal (order only: a tie / ranking effect) or the members differ (a different hidden state), and the first
    differing entry. ``ca`` / ``cb`` are [rows, positions, top_k] on the CPU."""
    out = []
    for r in list(rows)[:limit]:
        a, b = ca[r], cb[r]
        flat = a.reshape(a.shape[0], -1) != b.reshape(b.shape[0], -1)
        pos = torch.nonzero(flat.any(dim=1)).reshape(-1).tolist()
        sets_equal = [bool(torch.equal(a[p].sort().values, b[p].sort().values)) for p in pos]
        k0 = int(torch.nonzero(flat[pos[0]])[0, 0]) if pos else -1
        first = f"pos {pos[0]} k {k0}: {int(a[pos[0]].reshape(-1)[k0])} -> {int(b[pos[0]].reshape(-1)[k0])}" if pos else "-"
        out.append(
            f"row {r}: {int(flat.sum())}/{int(flat.numel())} entries differ, positions {pos}, "
            f"{'same candidate sets (order only)' if sets_equal and all(sets_equal) else 'different candidate members'} "
            f"({sets_equal}), first {first}"
        )
    return "; ".join(out)


def probe_dict(
    *,
    fwd_seq: int,
    bs: int,
    window_slots: Optional[torch.Tensor] = None,
    window_k_sum: Optional[torch.Tensor] = None,
    hole_k_sum: Optional[int] = None,
    hole_v_sum: Optional[int] = None,
    holes_total: Optional[int] = None,
    reclaims: Optional[int] = None,
    graph: Optional[bool] = None,
    greedy: Optional[Sequence[bool]] = None,
    temps: Optional[Sequence[float]] = None,
) -> dict:
    """What the draft READS besides the block prep (which the compare already checks): the window rows of the draft's req_to_token
    (draft-slot space; 0 = the reserved hole slot), a per-row byte sum of the window's draft K (layer 0), the byte sums of K / V in the
    hole slot itself, the mapper's hole / reclaim counters, whether the draft forward was a graph replay, the rows' sampling mode."""
    return dict(fwd_seq=int(fwd_seq), bs=int(bs), window_slots=window_slots, window_k_sum=window_k_sum, hole_k_sum=hole_k_sum,
                hole_v_sum=hole_v_sum, holes_total=holes_total, reclaims=reclaims, graph=graph,
                greedy=None if greedy is None else list(greedy), temps=None if temps is None else list(temps))


def _norm_probe(d: Optional[dict]) -> Optional[dict]:
    """The probe's device tensors read to the host (the failure's one sync): tensors to CPU, 0-dim sums to ints, masks to lists."""
    if d is None:
        return None
    out = dict(d)
    for k in ("window_slots", "window_k_sum"):
        if isinstance(out.get(k), torch.Tensor):
            out[k] = out[k].detach().to("cpu")
    for k in ("hole_k_sum", "hole_v_sum"):
        if isinstance(out.get(k), torch.Tensor):
            out[k] = int(out[k].detach().to("cpu"))
    for k in ("greedy", "temps"):
        v = out.get(k)
        if isinstance(v, torch.Tensor):
            out[k] = [round(float(x), 4) if k == "temps" else bool(x) for x in v.detach().to("cpu").reshape(-1).tolist()]
    return out


def describe_probe(then: Optional[dict], now: Optional[dict], after: Optional[dict] = None) -> str:
    """The difference between the draft-side state right after the chained draft (``then``), at the self-test's start before the old
    draft (``now``) and after it (``after``). Names every input that moved; an input that did not move is named as unchanged, so a
    line without a difference says which suspects the failure rules out."""
    if then is None or (now is None and after is None):
        return "no probe (the probe raised or the pool is not reachable)"
    then, now, after = _norm_probe(then), _norm_probe(now), _norm_probe(after)
    last = after if after is not None else now
    parts = []
    parts.append(f"forward counter of this worker advanced by {int(last['fwd_seq']) - int(then['fwd_seq'])} between the chained draft and "
                 "the old draft (1 = only round N+1's own forward; more = a foreign forward moved the draft state)")
    for key, label in (("hole_k_sum", "hole slot K byte-sum"), ("hole_v_sum", "hole slot V byte-sum")):
        vals = [d.get(key) for d in (then, now, after) if d is not None]
        if all(v is None for v in vals):
            continue
        parts.append(f"{label} {' -> '.join('-' if v is None else str(v) for v in vals)}" + (" (MOVED)" if len(set(vals)) > 1 else " (unchanged)"))
    ws0, ws1 = then.get("window_slots"), last.get("window_slots")
    if ws0 is not None and ws1 is not None:
        if ws0.shape != ws1.shape:
            parts.append(f"window slot rows shape {tuple(ws0.shape)} -> {tuple(ws1.shape)}")
        else:
            moved = torch.nonzero((ws0 != ws1).any(dim=1)).reshape(-1).tolist()
            holes0 = (ws0 == 0).sum(dim=1).tolist()
            holes1 = (ws1 == 0).sum(dim=1).tolist()
            parts.append("window slots moved in rows " + (str(moved) if moved else "none (identical)") + f"; hole entries per row {holes0} -> {holes1}")
    k0, k1 = then.get("window_k_sum"), last.get("window_k_sum")
    if k0 is not None and k1 is not None and k0.shape == k1.shape:
        moved = torch.nonzero(k0 != k1).reshape(-1).tolist()
        parts.append("window K bytes changed in rows " + (str(moved) if moved else "none (identical)"))
    for key, label in (("holes_total", "mapper hole reads"), ("reclaims", "mapper reclaim events")):
        a, b = then.get(key), last.get(key)
        if a is not None and b is not None:
            parts.append(f"{label} {a} -> {b}")
    if then.get("graph") is not None or last.get("graph") is not None:
        parts.append(f"draft forward graph replay chained={then.get('graph')} old={last.get('graph')}")
    if then.get("greedy") is not None:
        parts.append(f"rows greedy={then['greedy']} temps={then.get('temps')}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------------------------------------------------------------
# per-worker state
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass
class DraftChainState:
    """One per DFLASH worker. ``mode``: 'selftest' (chained blocks are launched, the first consumable one is checked against the
    old draft), 'armed' (consumed), 'off' (old path for the process)."""

    mode: str = "selftest"
    pending: Optional[ChainToken] = None
    every: int = DEFAULT_EVERY
    launched: int = 0
    hit: int = 0
    decisions: int = 0
    drop: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in DROP_REASONS})
    skip: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in SKIP_REASONS})
    struct_reason: Optional[str] = None
    #: formhp-dchain-remap-1103: self-test rounds deferred (moved inputs) or retried (failure on draft-cold rows only) so far
    retries: int = 0
    tries: int = DEFAULT_TRIES

    @classmethod
    def from_env(cls) -> Optional["DraftChainState"]:
        if not switch_on():
            logger.info("%s off (%s=0): the draft of round N+1 runs at the start of round N+1 as before", TAG, ENV)
            return None
        st = cls(every=every(), tries=selftest_tries())
        logger.info(
            "%s on (%s, default on): the draft of round N+1 is launched at the end of round N behind verify N; gates "
            "kv_reserve(nxt >= seq + 2B) / len>=W / batch unchanged / FutureMap mark; self-test before the first use; stats every "
            "%d decisions (%s)", TAG, ENV, st.every, EVERY_ENV,
        )
        return st

    @property
    def active(self) -> bool:
        return self.mode in ("selftest", "armed")

    def disable(self, why: str) -> None:
        if self.mode != "off":
            logger.warning("%s OFF for this process: %s -- every round drafts at its own start (old path)", TAG, why)
        self.mode = "off"
        self.pending = None

    def spend_try(self) -> bool:
        """One deferred / retried self-test round (formhp-dchain-remap-1103). True = within the budget (the test runs again in a later
        round), False = the budget is spent (the caller turns the chain off)."""
        if self.retries >= int(self.tries):
            return False
        self.retries += 1
        return True

    def note_skip(self, reason: str) -> None:
        self.skip[reason] = self.skip.get(reason, 0) + 1

    def note_struct(self, reason: str) -> None:
        if self.struct_reason != reason:
            self.struct_reason = reason
            logger.info("%s not launched: %s (structural; old path while it holds)", TAG, reason)
        self.note_skip("struct")

    def take(self) -> Optional[ChainToken]:
        tok, self.pending = self.pending, None
        return tok

    def note_drop(self, reason: str) -> None:
        self.drop[reason] = self.drop.get(reason, 0) + 1
        self._decided()

    def note_hit(self) -> None:
        self.hit += 1
        self._decided()

    def _decided(self) -> None:
        self.decisions += 1
        if self.every and self.decisions % self.every == 0:
            logger.info("%s", self.stats_line())

    def stats_line(self) -> str:
        drops = sum(v for k, v in self.drop.items() if k != "none")
        return (
            f"{TAG} stats mode={self.mode} decisions={self.decisions} launched={self.launched} hit={self.hit} "
            f"dropped={drops} drop_by=" + ",".join(f"{k}:{self.drop.get(k, 0)}" for k in DROP_REASONS if k != "none")
            + f" no_chain={self.drop.get('none', 0)} skip_launch_by=" + ",".join(f"{k}:{self.skip.get(k, 0)}" for k in SKIP_REASONS)
            + (f" struct={self.struct_reason}" if self.struct_reason else "")
            + " (decisions = DFLASH host decode rounds; hit = rounds that verified the block drafted at the end of the round"
            " before; dropped = a pre-drafted block a gate threw away, the round drafted the old way; no_chain = nothing was"
            " pre-drafted for that round, see skip_launch_by)"
        )
