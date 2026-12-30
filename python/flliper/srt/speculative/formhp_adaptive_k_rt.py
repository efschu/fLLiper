# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ADAPTIVE-K runtime glue of the DFlash worker (formhp-adaptk-1028): controller (``formhp_adaptive_k``) + row mask
(``formhp_verify_rowmask``) + the verify span events + the accept's view of the widths + the boot self-test + the log line.

Per decode window, in the worker's order:
  ``before_verify``   host only: harvest landed span events, the window period, ``choose`` the widths, arm the row mask (one H2D), record
                      the span start event. Returns the widths when any seat is narrowed, else None (the default path, nothing armed).
  ``after_launch``    record the span end event behind the verify launch.
  ``accept_candidates`` greedy accepts: candidates with column j >= w_s set to -1 (no target id equals -1, so every greedy accept --
                      eager, Triton, native accept tail -- stops at w_s - 1 drafts and takes the bonus from row <= w_s - 1, which the
                      masked window computed exactly).
  ``widths_tensor``   sampling accept: the chain is cut at node w_s - 1 (``dflash_utils.truncate_chain_next_token``).
  ``after_accept``    out_tokens >= 0 (positions past the commit held the -1 sentinel), mask back to all ones.
  ``on_verify_complete_cpu`` (scheduler result processor, CPU ints, launch order) -> controller learning.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Any, Deque, List, Optional, Sequence, Tuple

import torch

from flliper.srt.speculative import formhp_adaptive_k as ak
from flliper.srt.speculative import formhp_verify_rowmask as rowmask

logger = logging.getLogger(__name__)

_ATTR = "_formhp_adaptive_k_rt"


def for_worker(worker: Any) -> Optional["AdaptiveKRuntime"]:
    """The worker's runtime (built on the first decode window), or None when the switch is off / no Form B window mask exists."""
    d = worker.__dict__
    rt = d.get(_ATTR, None)
    if rt is None:
        rt = False
        if rowmask.enabled() and rowmask.window_masks():
            try:
                rt = AdaptiveKRuntime(worker)
            except Exception as e:  # noqa: BLE001 -- an optimisation never breaks the round: full width
                logger.warning("FORMHP-ADAPTIVE-K off: runtime not built (%s)", e)
                rt = False
        d[_ATTR] = rt
    return rt or None


def note_other_forward(worker: Any) -> None:
    """A prefill / idle forward ran: the next decode window's period is not a window period."""
    rt = worker.__dict__.get(_ATTR, None)
    if rt:
        rt.other_forwards += 1


def _model_top_k(worker: Any) -> Tuple[int, int]:
    try:
        cfg = worker.target_worker.model_runner.model_config.hf_text_config
        return int(getattr(cfg, "num_experts_per_tok", 0) or 0), int(getattr(cfg, "num_experts", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0, 0


def _int_env_ak(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, str(default)) or default))
    except (TypeError, ValueError):
        return int(default)


def _rank_uniform() -> bool:
    """The choice reads host state only: valid where the verify's process group is a world of one (Form B host after the detach)."""
    try:
        from flliper.srt.distributed import get_tp_group

        return int(get_tp_group().world_size) == 1
    except Exception:  # noqa: BLE001
        return False


def selftest_accept(device, block: int, *, seed: int = 20261028) -> Tuple[bool, str]:
    """The accept with widths vs spec decoding with a block of w, bit for bit, on the live device (greedy rule: the eager accept and,
    when importable, the Triton accept the worker uses). Also: full widths write an all-ones mask. ``(ok, why)``; synchronises."""
    from flliper.srt.speculative.dflash_utils import compute_dflash_correct_drafts_and_bonus

    g = torch.Generator(device="cpu").manual_seed(seed)
    bs, b = 6, int(block)
    for trial in range(8):
        target = torch.randint(0, 50, (bs, b), generator=g, dtype=torch.int64)
        cand = torch.randint(0, 50, (bs, b), generator=g, dtype=torch.int64)
        # plant accepted runs of random length
        for s in range(bs):
            run = int(torch.randint(0, b, (1,), generator=g))
            cand[s, 1 : 1 + run] = target[s, :run]
        widths = torch.randint(1, b + 1, (bs,), generator=g, dtype=torch.int64)
        if trial == 0:
            widths.fill_(b)
        live = torch.arange(b).view(1, b) < widths.view(bs, 1)
        cand_d, target_d = cand.to(device), target.to(device)
        sent = torch.where(live.to(device), cand_d, torch.full_like(cand_d, -1))
        acc, bon = compute_dflash_correct_drafts_and_bonus(candidates=sent, target_predict=target_d)
        acc, bon = acc.cpu(), bon.cpu()
        for s in range(bs):
            w = int(widths[s])
            a_ref, b_ref = compute_dflash_correct_drafts_and_bonus(candidates=cand[s : s + 1, :w], target_predict=target[s : s + 1, :w])
            if int(acc[s]) != int(a_ref[0]) or int(bon[s]) != int(b_ref[0]):
                return False, f"eager accept seat {s} w={w}: ({int(acc[s])},{int(bon[s])}) != block-of-w ({int(a_ref[0])},{int(b_ref[0])})"
        if trial == 0 and not torch.equal(sent, cand_d):
            return False, "full widths changed the candidates"
        try:
            from flliper.srt.speculative.dflash_worker_v2 import _compute_dflash_accept_bonus_triton_unchecked as tri
        except Exception:  # noqa: BLE001
            tri = None
        if tri is not None and torch.device(device).type == "cuda":
            al = torch.empty(bs, dtype=torch.int32, device=device)
            cl = torch.empty(bs, dtype=torch.int32, device=device)
            bo = torch.empty(bs, dtype=torch.int32, device=device)
            ot = torch.empty((bs, b), dtype=torch.int64, device=device)
            nl = torch.empty(bs, dtype=torch.int64, device=device)
            pl = torch.full((bs,), 100, dtype=torch.int64, device=device)
            try:
                tri(candidates=sent, target_top1=target_d, accept_lens_out=al, commit_lens_out=cl, bonus_ids_out=bo,
                    out_tokens_out=ot, prefix_lens=pl, new_seq_lens_out=nl)
            except Exception as e:  # noqa: BLE001 -- the worker falls back to the eager accept on the same failure
                logger.info("FORMHP-ADAPTIVE-K self-test: Triton accept not runnable here (%s), eager graded", e)
            else:
                if not (torch.equal(al.cpu().to(torch.int64), acc.to(torch.int64)) and torch.equal(bo.cpu().to(torch.int64), bon)):
                    return False, "Triton accept with widths differs from the eager accept"
                if not torch.equal(cl.cpu().to(torch.int64), acc.to(torch.int64) + 1):
                    return False, "Triton commit lengths with widths differ"
    host = torch.zeros(4 * b, dtype=torch.int8)
    rowmask.fill_host_mask(host, [b] * 4, b)
    if not bool((host == 1).all()):
        return False, "full widths do not write an all-ones mask"
    rowmask.fill_host_mask(host, [1, 3], b)
    exp = [1] + [0] * (b - 1) + [1, 1, 1] + [0] * (b - 3) + [0] * (2 * b)
    if host.tolist() != exp:
        return False, f"mask layout {host.tolist()} != {exp}"
    return True, "ok"


def selftest_sampling_chain(device, block: int, *, seed: int = 20261029, vocab: int = 64) -> Tuple[bool, str]:
    """The DFlash2 selector's sampling accept kernel (reject_sampling.speculative_sampling_classic_kernel, DSpark accept_sampling)
    with verify widths on the 8-block == the same kernel on a block of w, bit for bit (accepted count and final token), with the
    SAME uniforms -- the RNG draw of accept_sampling is (bs, block-1) + (bs,) at any width, so the stream position (and the selacc
    graph's RNG offsets) are those of a full-width round. Widths all = block == no widths. ``(ok, why)``; synchronises."""
    from flliper.srt.speculative.reject_sampling import chain_speculative_sampling_triton as chain

    g = torch.Generator(device="cpu").manual_seed(seed)
    bs, b, V = 6, int(block), int(vocab)

    def run(cand, tp, dp, uni, unif, lens):
        n, slots = cand.shape
        pred = torch.full((n * slots,), -7, dtype=torch.int32, device=device)
        acc_idx = torch.full((n, slots), -7, dtype=torch.int32, device=device)
        atn = torch.full((n,), -7, dtype=torch.int32, device=device)
        ridx = torch.arange(n * slots, dtype=torch.int64, device=device).view(n, slots)
        chain(predicts=pred, accept_index=acc_idx, accept_token_num=atn, candidates=cand, retrive_index=ridx,
              retrive_next_token=ridx, retrive_next_sibling=ridx, uniform_samples=uni,
              uniform_samples_for_final_sampling=unif, target_probs=tp, draft_probs=dp, threshold_single=1.0,
              threshold_acc=1.0, deterministic=True, verify_lens=lens)
        a = atn.cpu().to(torch.int64)
        # clamped only for the lookup: an unwritten count (-7) must fail the comparison, not raise (and a launch recorder runs nothing)
        last = acc_idx.cpu().to(torch.int64)[torch.arange(n), a.clamp(0, slots - 1)].clamp(0, n * slots - 1)
        return a, pred.cpu().to(torch.int64)[last]

    for trial in range(6):
        tp = torch.softmax(torch.randn((bs, b, V), generator=g) * 2.0, dim=-1)
        tp[:, :, V - 1] = 0.0  # token V-1 has p = 0: the w = 1 reference's always-rejected draft (below)
        dp = torch.softmax(torch.randn((bs, b - 1, V), generator=g) * 2.0, dim=-1)
        # drafts mostly from the target's top token so chains run long
        top = tp.argmax(-1)
        cand = torch.where(torch.rand((bs, b), generator=g) < 0.8, top.roll(1, dims=1), torch.randint(0, V, (bs, b), generator=g))
        uni = torch.rand((bs, b - 1), generator=g)
        unif = torch.rand((bs,), generator=g)
        widths = torch.randint(1, b + 1, (bs,), generator=g)
        if trial == 0:
            widths.fill_(b)
        d = lambda t: t.to(device)  # noqa: E731
        a, tok = run(d(cand), d(tp), d(dp), d(uni), d(unif), d(widths.to(torch.int32)))
        if trial == 0:
            a0, tok0 = run(d(cand), d(tp), d(dp), d(uni), d(unif), None)
            if not (torch.equal(a, a0) and torch.equal(tok, tok0)):
                return False, "sampling: widths all = block differ from no widths"
        for s in range(bs):
            w = int(widths[s])
            if w >= 2:
                ra, rt = run(d(cand[s : s + 1, :w].contiguous()), d(tp[s : s + 1, :w].contiguous()),
                             d(dp[s : s + 1, : w - 1].contiguous()), d(uni[s : s + 1, : w - 1].contiguous()), d(unif[s : s + 1]), None)
            else:
                # a block of 1 cannot be launched (NUM_SLOTS=1 breaks TritonGPUCoalesce on sm_120, formb173): its exact twin is a
                # block of 2 whose draft is always rejected -- p(V-1) = 0 and q = 0 -> coin * 0 < 0 fails; the residual
                # relu(p - 0) is p bit for bit, i.e. the final token is sampled from target row 0 exactly as a block of 1 would
                c2 = cand[s : s + 1, :2].clone()
                c2[0, 1] = V - 1
                ra, rt = run(d(c2), d(tp[s : s + 1, :2].contiguous()), d(torch.zeros((1, 1, V))),
                             d(uni[s : s + 1, :1].contiguous()), d(unif[s : s + 1]), None)
            if int(a[s]) != int(ra[0]) or int(tok[s]) != int(rt[0]):
                return False, (f"sampling seat {s} w={w}: ({int(a[s])},{int(tok[s])}) != block-of-w ({int(ra[0])},{int(rt[0])})")
            if int(a[s]) > w - 1:
                return False, f"sampling seat {s} accepted {int(a[s])} > w-1={w - 1}"
    return True, "ok"


def _warm_batch(reqs: Any) -> bool:
    """§50: a FORMHP-CXXWARM request is in the batch (rid prefix ``formhp-cxxwarm-``)."""
    if not reqs:
        return False
    try:
        from flliper.srt import formhp_cxxwarm as _cw

        return any(_cw.is_warm_rid(getattr(r, "rid", None)) for r in reqs)
    except Exception:  # noqa: BLE001
        return False


def _warm_narrow(reqs: Any) -> bool:
    """A batch of the boot's FORMHP-CXXWARM narrow phase (rid ``formhp-cxxwarm-narrow-..-narrow-..``)."""
    if not reqs:
        return False
    from flliper.srt import formhp_cxxwarm as _cw

    return all(_cw.is_narrow_rid(getattr(r, "rid", None)) for r in reqs)


class AdaptiveKRuntime:
    SPAN_RING = 8

    def __init__(self, worker: Any):
        self.worker = worker
        self.block = int(worker.block_size)
        top_k, experts = _model_top_k(worker)
        self.rank = int(getattr(worker, "tp_rank", 0) or 0)
        self.ctrl = ak.AdaptiveK(self.block, top_k, experts, rank=self.rank)
        self.arm = rowmask.RowMaskArm(self.block)
        self.device = self.arm.masks[0].device
        self.tested = False
        self.other_forwards = 0
        self._last: Optional[Tuple[float, int, int, int]] = None  # (t, bs, other_forwards, rows) of the previous verify launch
        self._spans: Deque[Tuple[Any, Any, int, int]] = deque()
        self._ev0: Any = None
        self._cur: Optional[Tuple[int, int]] = None  # (bs, rows) of the launched verify
        self.narrowed = False
        #: §15 (narrow as data, one round-engine key per batch size, not one per narrow / wide): while the controller
        #: chooses the widths, EVERY window takes the masked accept form -- the greedy accept reads the block through the row mask, the
        #: sampling accepts get the widths tensor, the mask is filled back to ones after the accept. A wide window is the same form on a
        #: mask that is all ones (identical tokens: the chain kernel with verify_lens = block is the full chain), so narrow and wide rounds
        #: share one recorded tail. FLLIPER_FORMHP_AK_MASKED_FORM=0: the per-round form (a narrow and a wide key).
        self.masked = False
        self._masked_on = os.environ.get("FLLIPER_FORMHP_AK_MASKED_FORM", "1").strip().lower() not in ("0", "false", "off", "no")
        logger.info(
            "FORMHP-ADAPTIVE-K armed: block=%d top_k=%d experts=%d mask_rows=%d (rows >= w per seat masked out of the MoE)",
            self.block, top_k, experts, self.arm.rows,
        )

    # -- per window ------------------------------------------------------------------------------------------------
    def _harvest(self) -> None:
        while self._spans:
            e0, e1, bs, rows = self._spans[0]
            if not e1.query():
                break
            self._spans.popleft()
            try:
                self.ctrl.observe_span(bs, rows, float(e0.elapsed_time(e1)))
            except Exception:  # noqa: BLE001 -- an event that never recorded (exception path): drop it
                pass

    def before_verify(self, batch: Any, bs: int, *, forced: Optional[str] = None) -> Optional[List[int]]:
        """``forced``: why this window must verify the full block ("grammar", "logprob"), None = the controller chooses."""
        if self.arm.armed:
            self.arm.reset()  # belt: a round that raised between arm and accept
        self.narrowed = False
        self.masked = False
        self._cur = None
        self._ev0 = None  # §61 (review s48-s50 L1): a clock event of a window whose after_launch never ran (a verify that raised) must not pair with this window
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        self._harvest()
        now = time.perf_counter()
        last = self._last
        reqs0 = getattr(batch, "reqs", None)
        warm = _warm_batch(reqs0)
        if warm:
            # §50 (230dx bs6: k_hist 1:0.63|8:0.36, accept 1.38; the bs6 window fit -118.7+965.9U from FORMHP-CXXWARM windows of 336 ms):
            # the warm phases' rounds record / self-test their keys -- no cost sample of a decode window, and no period may start at one
            self._spans.clear()
            last = None
        if last is not None and last[1] == bs and last[2] == self.other_forwards:
            per = (now - last[0]) * 1000.0
            if self.ctrl.period_plausible(bs, per):  # an idle gap (no request) is not a window period: x4 the EWMA AND x4 the floor of the accepted periods (§61)
                self.ctrl.observe_period(bs, last[3], per)  # the previous window's rows: this round waited for its device work
        if not self.tested and self.ctrl.enabled:
            self.tested = True
            try:
                ok, why = selftest_accept(self.device, self.block)
                if ok and self.device.type == "cuda":
                    ok, why2 = selftest_sampling_chain(self.device, self.block)
                    why = f"greedy ok, sampling {why2}" if ok else why2
            except Exception as e:  # noqa: BLE001
                ok, why = False, f"raised {e!r}"
            (logger.info if ok else logger.error)("FORMHP-ADAPTIVE-K self-test %s: %s", "PASSED" if ok else "FAILED -> full width", why)
            if not ok:
                self.ctrl.disable(f"self-test: {why}")
        reqs = getattr(batch, "reqs", None)
        keys = [getattr(r, "rid", i) for i, r in enumerate(reqs)] if reqs is not None and len(reqs) == bs else list(range(bs))
        uniform = _rank_uniform()
        if forced is None and self.ctrl.enabled and uniform and _warm_narrow(reqs):
            # FORMHP-CXXWARM (cxx-dauerschleife-1105 §12.3): the boot's narrow phase records the narrow round-engine keys -- every seat
            # verifies block - 2 rows (the controller is not asked: it has no statistics yet at boot)
            widths = [max(2, self.block - 2)] * bs
        elif forced is None and self.ctrl.enabled and uniform:
            widths = self.ctrl.choose(keys)
        else:
            if self.ctrl.enabled and not uniform:
                self.ctrl.disable("the verify group is not a world of one (rank-local widths would mask different rows)")
            reason = forced if forced is not None else ("tp" if not uniform else f"off:{self.ctrl.disabled_reason or '?'}")
            widths = self.ctrl.choose_full(keys, reason=reason)
        line = self.ctrl.maybe_line()
        if line is not None and self.rank == 0:
            logger.info(line)
        self._last = None if warm else (now, bs, self.other_forwards, sum(widths))
        narrowed = self.arm.arm(widths, bs)
        self.narrowed = narrowed
        self.masked = bool(self._masked_on and forced is None and self.ctrl.enabled and uniform and bs * self.block <= self.arm.rows)
        if self.device.type == "cuda" and not warm:
            self._ev0 = torch.cuda.Event(enable_timing=True)
            self._ev0.record()
        self._cur = (bs, sum(widths))
        return list(widths) if narrowed else None

    def run_started(self) -> None:
        """§50: a C++ RUN starts -- its rounds verify without this runtime's per-window clock, so the next Python window's period would span
        the whole RUN (650-1000 ms at 13-20 rounds; let through by ``per < 4 x prev`` once warm-up windows had inflated ``prev``, and then
        self-reinforcing: the bs6 fit's slope 800 ms per unit width, the controller verified width 1). No period starts before a RUN."""
        self._last = None

    def after_launch(self) -> None:
        if self._cur is None or self._ev0 is None:
            return
        e1 = torch.cuda.Event(enable_timing=True)
        e1.record()
        self._spans.append((self._ev0, e1, self._cur[0], self._cur[1]))
        if len(self._spans) > self.SPAN_RING:
            self._spans.popleft()
        self._ev0 = None

    def accept_candidates(self, candidates: torch.Tensor, bs: int) -> torch.Tensor:
        live = self.arm.live(bs)
        return torch.where(live, candidates, -1)  # §24: a scalar other (one kernel less than full_like + where; s20 bs6 masked +23 us)

    def widths_tensor(self, bs: int) -> torch.Tensor:
        return self.arm.live(bs).sum(dim=1)

    def widths_now(self, bs: int, widths: Optional[Sequence[int]]) -> Optional[List[int]]:
        """§15: the round's widths in the masked form (a wide window: [block] * bs), None outside it (``widths`` as before_verify gave)."""
        if not self.masked:
            return list(widths) if widths is not None else None
        return list(widths) if widths is not None else [self.block] * int(bs)

    def after_accept(self, out_tokens: Optional[torch.Tensor]) -> None:
        if (self.narrowed or self.masked) and out_tokens is not None:
            out_tokens.clamp_(min=0)
        self.arm.reset(force=self.masked)
        self.narrowed = False

    def abort(self) -> None:
        self.arm.reset()
        self.narrowed = False
        self._ev0 = None
        self._cur = None

    def on_verify_complete_cpu(self, correct: Sequence[int]) -> None:
        if not correct:
            return
        self.ctrl.observe_result(correct)

    # -- §22: the RUN (C++ round engine) and the controller --------------------------------------------------------------------
    # 230di restart 01:02-01:08: the RUN took the widths of the last PYTHON round and kept them frozen for every run that followed
    # back to back (and for a lead run of another batch of the same bs); its rounds were never learned (no ``choose`` pushed a pending
    # window, so ``observe_result`` found nothing). CXXWARM's random-token prompts made the controller choose width 1 for 56 % of the
    # windows -> bs1..5 sampling runs locked at width 1: accept_length exactly 1.00 for 2047 rounds, ~58 instead of ~128 tok/s.
    def run_widths(self, batch: Any, bs: int) -> List[int]:
        """The widths of a RUN that starts now: the controller's FRESH choice for this batch (its models carry what the previous runs'
        rounds taught it, :meth:`note_run_round`), and every ``FLLIPER_FORMHP_AK_RUN_FULL_EVERY``-th start (default 4) per bs the
        full block -- a run is many windows, so the controller's per-window re-measurement (FULL_EVERY) must exist at run scale, else a
        narrow width never sees the positions it masks out."""
        reqs = getattr(batch, "reqs", None)
        keys = [getattr(r, "rid", i) for i, r in enumerate(reqs)] if reqs is not None and len(reqs) == bs else list(range(bs))
        full = [self.block] * int(bs)
        starts = self.__dict__.setdefault("_run_starts", {})
        n = starts[int(bs)] = starts.get(int(bs), 0) + 1
        every = max(1, _int_env_ak("FLLIPER_FORMHP_AK_RUN_FULL_EVERY", 4))
        if not self.ctrl.enabled or not _rank_uniform() or n % every == 0:
            widths = full
        else:
            widths = list(self.ctrl.choose(keys, run_start=n))  # §51: priced by the RUN rounds' card time, probe cadence per RUN start
            if self.ctrl.pending:
                self.ctrl.pending.pop()  # the run's rounds record their own windows (note_run_round), not this choice
        self.__dict__["_run_keys"] = list(keys)
        return [max(1, min(self.block, int(w))) for w in widths]

    def note_run_round(self, keys: Sequence[Any], widths: Sequence[int]) -> None:
        """One consumed RUN round verified ``widths``: its window is queued like a Python round's choice, so the scheduler's
        ``on_verify_complete_cpu`` for this round teaches the controller (glob + seat models) instead of finding no pending window."""
        try:
            exp = sum(ak.expected_tokens(self.ctrl.seat_model(k).p, int(w)) for k, w in zip(keys, widths))
        except Exception:  # noqa: BLE001 -- stats only
            exp = 0.0
        self.ctrl.pending.append((list(keys), [int(w) for w in widths], float(exp), None))
        while len(self.ctrl.pending) > 8:
            self.ctrl.pending.popleft()

    def note_run_cost(self, bs: int, rows: int, card_ms: float) -> None:
        """§51: the consumed RUN round just queued by :meth:`note_run_round` took ``card_ms`` on the card (§45 stamps) for ``rows`` verified
        rows of ``bs`` seats -- the RUN widths' cost sample (the widths are frozen for the RUN, so every round is a clean sample) and the
        round's effective tok/s once its accepts land. One FORMHP-AK-CARDCOST line every CARD_LINE_EVERY such rounds (rank 0)."""
        self.ctrl.observe_card(int(bs), int(rows), float(card_ms))
        line = self.ctrl.maybe_card_line()
        if line is not None and self.rank == 0:
            logger.info(line)
