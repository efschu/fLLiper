# SPDX-License-Identifier: Apache-2.0
"""formhp-p2b-1107: the ONE numeric tolerance contract of the boot self-tests (two named profiles: ELEMENTWISE = :func:`tol_pair` / :func:`tol_named` / :func:`tol_topk`, and LEAN = :func:`lean_close`, the lean MoE chain's relative L2 + largest-error bound, whose fused silu / atomics / k-stripe order warrant a wider band) and variant selections.
A kernel, a variant, a fused path or a graph replay is judged against its reference by a relative bound per dtype -- never
by bits: the summation order, split-K and atomics are free. Integer tensors that are routing decisions (top-k ids) agree as a SET per row. What stays exact is not
arithmetic: bytes that were MOVED (swap slots, caches copied), token ids, counters, and 'this buffer was not written' checks."""

from __future__ import annotations

from typing import Tuple

import torch

#: formhp-p2b-1107: the tolerance contract of a candidate / a new kernel against the reference (no bit-identity criterion; the summation order,
#: split-K and atomics are free): the per-element deviation relative to the reference (floored at a share of the tensor scale), per dtype -- about 4 ulp of the dtype.
TOL_REL = {torch.bfloat16: 2.0 ** -6, torch.float16: 2.0 ** -9, torch.float32: 2.0 ** -12}


#: the floor of the per-element reference magnitude, as a share of the tensor's largest |ref|: an element far below the tensor's scale is judged against 25 % of
#: that scale (rounding noise of intermediates is relative to the tensor's scale, not to a near-zero output), so a wrong value of any visible element is caught
FLOOR_SHARE = 0.25

#: the absolute bound against an all-zero reference (it has no scale to be relative to): TOL_REL of the dtype times 2^-6 -- noise, not a value
ZERO_ABS = {torch.bfloat16: 2.0 ** -12, torch.float16: 2.0 ** -15, torch.float32: 2.0 ** -18}


def tol_pair(a, b, ids: bool = False) -> Tuple[bool, str, float]:
    """(ok, why, worst) of ONE tensor pair under the tolerance contract: ``a`` = the reference, ``b`` = the candidate. Float tensors, element by element:
    ``|b - a| <= TOL_REL[dtype] * max(|a|, FLOOR_SHARE * max|a|)`` (about 4 ulp of the dtype; non-finite values must sit on the same elements); ``worst`` = the largest
    |b - a| / max(|a|, FLOOR_SHARE * max|a|). Integer tensors are refused unless ``ids=True`` (the top-k ids of one row, which agree as a SET: the one integer set semantics this module has -- token ids, counters
    and moved bytes compare exactly, elsewhere); ``None`` on both sides is a match; a shape mismatch or a field
    on one side only fails. The summation order, split-K and atomics are free: there is no bit-identity criterion."""
    if (a is None) != (b is None):
        return False, "present on one side only", float("inf")
    if a is None:
        return True, "", 0.0
    if a.shape != b.shape:
        return False, f"shape {tuple(a.shape)} vs {tuple(b.shape)}", float("inf")
    if not a.is_floating_point():
        if not ids:
            return False, f"integer tensor ({a.dtype}) is no arithmetic result: compare it exactly, or pass ids=True for top-k ids", float("inf")
        if not torch.equal(a.sort(dim=-1).values, b.sort(dim=-1).values):
            return False, "id sets differ", float("inf")
        return True, "", 0.0
    af, bf = a.float(), b.float()
    if not torch.equal(torch.isfinite(af), torch.isfinite(bf)):
        return False, "non-finite values differ", float("inf")
    fin = torch.isfinite(af)
    af, bf = af[fin], bf[fin]
    if not af.numel():
        return True, "", 0.0
    scale = float(af.abs().max())
    floor = FLOOR_SHARE * scale
    if scale == 0.0:
        # a zero reference carries no scale: the candidate may sit within an ABSOLUTE rounding-noise bound of it (not exactly 0)
        dev = float((af - bf).abs().max())
        ztol = ZERO_ABS.get(a.dtype, 2.0 ** -18)
        return (dev <= ztol), ("" if dev <= ztol else f"reference is all zero, candidate off by {dev:.2e} (allowed {ztol:.2e} absolute)"), (0.0 if dev <= ztol else float("inf"))
    rel = float(((af - bf).abs() / af.abs().clamp_min(floor)).max())
    tol = TOL_REL.get(a.dtype, 2.0 ** -12)
    if not rel <= tol:
        return False, f"off by {rel:.2e} (allowed {tol:.2e}; reference floor {FLOOR_SHARE:.2f} of its max)", rel
    return True, "", rel


#: v100 (CXXWARM BOOT FAIL 21.12.2026, boot 7eb1a1e675, key tail:mtp/w4/bs6): a SCREENED tensor's row is written only at its
#: CANDIDATES (-inf elsewhere) and the candidate SET is chosen by APPROXIMATE scores of the row's input -- the MTP draft head's 2-bit screen
#: (speculative/formhp_mtp_draft_vocab.subset_logits_screen: the best 64, with a long list 128, of the 64-row blocks' two winners by the q8 x 2-bit score, then the
#: exact rescore). When the row's input moves by free arithmetic (the head's MoE: atomics-aligned lanes + Marlin's block-ranked k loop, one
#: bf16 step -- speculative/formhp_mtp_cxx_tail.py, the d6 note), a candidate at the set's BOUNDARY can be replaced by its neighbour in the
#: approximate order: the -inf pattern of the row moves, and :func:`tol_pair` ("non-finite values differ") refuses what is the same free
#: arithmetic one step earlier. Simulated 21.12. on the head's geometry (65 792 rows, H 3072, 64 candidates, 10 % of the input one bf16
#: step off): 1 swap in 5 of 12 random and 3 of 12 peaked rows, never more. With 94 528 rows and 128 candidates: at most 2 in any of 24 rows. The rule (:func:`tol_screened`): equal candidate counts, at most
#: SCREEN_SWAPS_MAX candidates replaced, never a row's largest value, and the common candidates under :func:`tol_pair`. A real fault -- another
#: row's logits, a stale or unwritten row, a lost top candidate, a NaN -- moves most candidates or the top: refused.
SCREEN_SWAPS_MAX = 8


def tol_screened(a, b, swaps_max: int = SCREEN_SWAPS_MAX) -> Tuple[bool, str, float]:
    """(ok, why, worst) of a pair of SCREENED tensors ``[rows, columns]`` (a = the reference, b = the candidate; see SCREEN_SWAPS_MAX): rows
    whose finite elements sit on the same columns are :func:`tol_pair`'s case. A row whose finite columns differ is accepted when (1) both
    sides hold the same number of finite values (the screen's candidate count), (2) at most ``swaps_max`` of them sit on other columns,
    (3) none of those is its side's largest value of the row, and (4) its other non-finite values agree (only -inf may move: a NaN or +inf on
    one side is a fault). Then every common candidate is judged by :func:`tol_pair` over the whole tensor (its scale and floor). ``why``
    names the moved candidates when they are accepted (``ok`` and a non-empty text)."""
    if a is None or b is None or a.shape != b.shape or not a.is_floating_point() or not b.is_floating_point() or a.dim() < 2:
        return tol_pair(a, b)
    af, bf = a.float().reshape(a.shape[0], -1), b.float().reshape(b.shape[0], -1)
    fa, fb = torch.isfinite(af), torch.isfinite(bf)
    if torch.equal(fa, fb):
        return tol_pair(a, b)
    if not (torch.equal(torch.isnan(af), torch.isnan(bf)) and torch.equal(af == float("inf"), bf == float("inf"))):
        return False, "non-finite values differ beyond the screen's -inf (a NaN or +inf on one side)", float("inf")
    only_a, only_b = fa & ~fb, fb & ~fa
    moved = []
    for r in torch.nonzero((only_a | only_b).any(dim=1)).reshape(-1).tolist():
        na, nb = int(fa[r].sum()), int(fb[r].sum())
        s = int(only_a[r].sum())
        if na != nb or na == 0:
            return False, f"row {r}: {na} against {nb} finite values (the screen's candidate count differs)", float("inf")
        if s > int(swaps_max):
            return False, f"row {r}: {s} of {na} candidates on other columns (more than {int(swaps_max)}: not the screen's boundary)", float("inf")
        top_a, top_b = float(af[r][fa[r]].max()), float(bf[r][fb[r]].max())
        if bool((af[r][only_a[r]] >= top_a).any()) or bool((bf[r][only_b[r]] >= top_b).any()):
            return False, f"row {r}: a candidate on one side only is its row's largest value (the screen's boundary is never its top)", float("inf")
        moved.append(f"row {r}: {s} of {na} at the boundary (out {[int(c) for c in torch.nonzero(only_a[r]).reshape(-1).tolist()]} "
                     f"in {[int(c) for c in torch.nonzero(only_b[r]).reshape(-1).tolist()]})")
    a2, b2 = af.clone(), bf.clone()
    a2[only_a] = float("-inf")
    b2[only_b] = float("-inf")
    ok, why, worst = tol_pair(a2.to(a.dtype).reshape(a.shape), b2.to(b.dtype).reshape(b.shape))
    if not ok:
        return False, f"common candidates {why}", worst
    return True, "screened rows, candidates moved at the boundary: " + "; ".join(moved), worst


def tol_topk(ref_ids, ref_w, cand_ids, cand_w, logits=None) -> Tuple[bool, str, float]:
    """(ok, why, worst) of a top-k routing result: ids and weights are ONE fact (a weight belongs to the expert at its position). Per row both sides are ordered
    by expert id and the weights follow the SAME permutation, then the ids must be equal and the weights within the float tolerance. A variant that only reorders
    (ids and weights alike) is therefore accepted; one that reorders the ids and leaves the weights in the reference order puts weights at the wrong experts and
    is refused. Duplicate ids in a row are not a top-k; they sort stably.
    TIE AT THE BOUNDARY (review F1): with ``logits`` (the REFERENCE's router logits [rows, E], fp32) a row whose id sets differ is accepted when the experts
    that differ (on either side) have logits within the fp32 tolerance of one another -- a different expert may sit at the k-th place when it ties the one it
    replaces; the weights are then compared on the COMMON experts only (the swapped ones carry the tied weight). Without ``logits`` the id sets must be equal."""
    if (ref_ids is None) != (cand_ids is None) or (ref_w is None) != (cand_w is None):
        return False, "ids / weights present on one side only", float("inf")
    if ref_ids is None and ref_w is None:
        return True, "", 0.0
    if ref_ids is None or ref_w is None:     # one of the two alone: no pairing to keep, the plain contract
        a, b = (ref_ids, cand_ids) if ref_ids is not None else (ref_w, cand_w)
        return tol_pair(a, b, ids=ref_ids is not None)
    if ref_ids.shape != cand_ids.shape or ref_w.shape != cand_w.shape or ref_ids.shape != ref_w.shape:
        return False, f"shape ids {tuple(ref_ids.shape)} vs {tuple(cand_ids.shape)}, weights {tuple(ref_w.shape)} vs {tuple(cand_w.shape)}", float("inf")
    ri, ci = ref_ids.long().sort(dim=-1, stable=True), cand_ids.long().sort(dim=-1, stable=True)
    rw = torch.gather(ref_w, -1, ri.indices)
    cw = torch.gather(cand_w, -1, ci.indices)
    same_rows = (ri.values == ci.values).all(dim=-1)
    if bool(same_rows.all()):
        ok, why, worst = tol_pair(rw, cw)
        return ok, (f"weights at the matched experts {why}" if not ok else ""), worst
    if logits is None:
        return False, "id sets differ", float("inf")
    lg = logits.float().cpu()
    keep = same_rows.cpu()
    parts_r, parts_c = [rw[same_rows]], [cw[same_rows]]
    for r in torch.nonzero(~same_rows).flatten().tolist():
        sr, sc_ = set(ri.values[r].tolist()), set(ci.values[r].tolist())
        diff = sorted(sr ^ sc_)
        row_l = lg[r]
        if max(diff) >= int(row_l.numel()) or min(diff) < 0:
            return False, f"row {r}: id sets differ (an id outside the logits)", float("inf")
        vals = row_l[diff]
        band = TOL_REL[torch.float32] * max(float(row_l.abs().max()), 1e-6)
        if not bool(torch.isfinite(vals).all()) or float(vals.max() - vals.min()) > band:
            return False, f"row {r}: experts {diff} differ beyond a tie (logit spread {float(vals.max() - vals.min()):.2e} > {band:.2e})", float("inf")
        common = sorted(sr & sc_)
        mr = torch.tensor([i for i, e in enumerate(ri.values[r].tolist()) if e in sr & sc_], dtype=torch.long)
        mc = torch.tensor([i for i, e in enumerate(ci.values[r].tolist()) if e in sr & sc_], dtype=torch.long)
        if common:
            parts_r.append(rw[r][mr].reshape(1, -1))
            parts_c.append(cw[r][mc].reshape(1, -1))
    worst = 0.0
    for pr_, pc_ in zip(parts_r, parts_c):
        if pr_.numel():
            ok, why, rel = tol_pair(pr_, pc_)
            if not ok:
                return False, f"weights at the matched experts {why}", rel
            worst = max(worst, rel)
    return True, "", worst


def tol_named(names, refs, cands, logits=None) -> Tuple[bool, str, float]:
    """(ok, why, worst) over aligned tensors by field name: the pair ``ids`` / ``weights`` goes through :func:`tol_topk` (together, once), every other field
    through :func:`tol_pair`. ``logits`` = the reference's router logits, the evidence for a tie at the top-k boundary (:func:`tol_topk`). ``why`` names the failing
    field."""
    names = list(names)
    refs, cands = list(refs), list(cands)
    if logits is None and "logits" in names:
        logits = refs[names.index("logits")]
    worst = 0.0
    done = set()
    if "ids" in names and "weights" in names:
        i, w = names.index("ids"), names.index("weights")
        ok, why, rel = tol_topk(refs[i], refs[w], cands[i], cands[w], logits)
        if not ok:
            return False, f"ids/weights: {why}", rel
        worst = max(worst, rel)
        done = {i, w}
    for k, (nm, a, b) in enumerate(zip(names, refs, cands)):
        if k in done:
            continue
        ok, why, rel = tol_pair(a, b)
        if not ok:
            return False, f"{nm}: {why}", rel
        worst = max(worst, rel)
    return True, "", worst


def tol_objs(ref, cand, names) -> Tuple[bool, str, float]:
    """:func:`tol_named` over two objects with those attributes (``ref`` = the reference, ``cand`` = the candidate; a missing attribute counts as None). For the
    HC read's result tuples: ids and weights are judged as one fact."""
    return tol_named(names, [getattr(ref, n, None) for n in names], [getattr(cand, n, None) for n in names])


# ---- profile 2: the lean MoE chain (formhp-p3-1107; merged here so the module stays the ONE source) ----------------------------------------------------
#: formhp-p3-1107: the lean chain is checked against the old chain in TOLERANCE, not in bits (no bit-equality criterion for kernels). The
#: fused silu_and_mul + zero kernel, the atomics align and the Marlin k-stripe order change the last bf16 place of single elements; a real fault (a
#: lane read that was not written, a wrong expert, a wrong scale) is O(1) of the output. Relative L2 over the whole output and the largest element
#: error against the largest magnitude.
LEAN_REL_L2_MAX = 0.02
LEAN_MAX_ABS_FRAC = 0.1


def lean_close(a: torch.Tensor, b: torch.Tensor) -> bool:  # a = candidate, b = reference
    """Same dtype and shape, both finite where the reference is, relative L2 <= :data:`LEAN_REL_L2_MAX` and max |a - b| <= :data:`LEAN_MAX_ABS_FRAC` x max |b|."""
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    af, bf = a.detach().float(), b.detach().float()
    if bool(torch.isnan(af).any()) != bool(torch.isnan(bf).any()):
        return False
    ok = ~torch.isnan(bf)
    if not bool(ok.any()):
        return True
    d = (af[ok] - bf[ok])
    ref = bf[ok]
    scale = float(ref.abs().max())
    if scale == 0.0:
        return bool((d == 0).all())
    rel = float(d.norm() / ref.norm().clamp_min(1e-30))
    return rel <= LEAN_REL_L2_MAX and float(d.abs().max()) <= LEAN_MAX_ABS_FRAC * scale


