# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100, prefill, condition 2c of the decision on FP16): what the end of the model says -- the final hidden rows of a
prefill at chosen positions, written to files, so that the logits of two ways of computing (FP16 / BF16 prefill, two BF16 runs, the CPU oracle) can be
compared position by position outside the server (KL, first place).

OFF unless FLLIPER_ML5_LOGIT_TAP is set (the runtime switch file carries it): ``<step>:<rid prefix>`` -- of the requests whose id STARTS WITH the prefix
the rows at positions step - 1, 2 step - 1, ... are written. The prefix is required: a request that did not ask for it is never written (the rows are
its text's hidden states). Files: FLLIPER_ML5_LOGIT_TAP_DIR, default ``ml5-tap`` beside the runtime switch file; one a pass and request,
``<rid>_<first position>.pt`` = {"rid", "positions" int64 [R], "hidden" [R, D] in the model's dtype, "rows" the pass's}.

``<step>+draft:<rid prefix>`` (the Qwen): what the DFlash2 reads of the target comes along, "draft" [Q, features, D] at "draft_positions" [Q] -- EVERY row the pass captured for it, whatever the step. With
the two a drafter can be run outside the server on the target's own features, and what it could have had accepted be told from what the server got. 26 KB a token: for prompts of a few thousand."""
from __future__ import annotations

import logging
import os
import re
import time
from typing import List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

ENV, DIR_ENV = "FLLIPER_ML5_LOGIT_TAP", "FLLIPER_ML5_LOGIT_TAP_DIR"
_SAID: set = set()


def wanted() -> Optional[Tuple[int, str, bool]]:
    """(step, rid prefix, with the drafter's features), or None = off. A value without a step >= 1 or without a prefix is off, named once."""
    v = str(os.environ.get(ENV, "") or "")
    if v in ("", "0"):
        return None
    m = re.fullmatch(r"(\d+)(\+draft)?:(\S+)", v)
    if m is None or int(m.group(1)) < 1:
        if v not in _SAID:
            _SAID.add(v)
            logger.warning("ML5-LOGIT-TAP off: %s=%r is not <step>[+draft]:<rid prefix>", ENV, v)
        return None
    return int(m.group(1)), m.group(3), bool(m.group(2))


def directory() -> str:
    d = os.environ.get(DIR_ENV, "")
    if d:
        return d
    from flliper.srt import formhp_pf2b_switches as sw

    return os.path.join(os.path.dirname(sw.path() or "") or "/tmp", "ml5-tap")


def take_prompt(hidden: torch.Tensor, forward_batch, draft: Optional[Sequence[torch.Tensor]] = None, draft_rows: Optional[Tuple[int, int]] = None) -> List[str]:
    """:func:`take` for a model whose positions are no plain count (the Qwen's rotary ones, three a row where images can be): the rows of a pass are its requests' from their prefix on."""
    lens, before = getattr(forward_batch, "extend_seq_lens", None), getattr(forward_batch, "extend_prefix_lens", None)
    if wanted() is None or lens is None or before is None:
        return []
    pos = [torch.arange(p, p + n, device=hidden.device) for p, n in zip((int(v) for v in before.tolist()), (int(v) for v in lens.tolist()))]
    if sum(int(p.numel()) for p in pos) != int(hidden.shape[0]) or not pos:
        logger.warning("ML5-LOGIT-TAP nothing of a pass of %d rows: its requests have %d", int(hidden.shape[0]), sum(int(p.numel()) for p in pos))      # padded, or the last ones alone
        return []
    return take(hidden, torch.cat(pos), forward_batch, draft, draft_rows)


@torch.no_grad()
def take(hidden: torch.Tensor, positions: torch.Tensor, forward_batch, draft: Optional[Sequence[torch.Tensor]] = None, draft_rows: Optional[Tuple[int, int]] = None) -> List[str]:
    """The rows of one prefill pass ``hidden`` [T, D] at ``positions`` [T]. -> the files written (a wait for the card: a measuring mode). ``draft``: the features captured for the drafter, a tensor a layer, of
    the pass's rows ``draft_rows`` (None = of all)."""
    want = wanted()
    if want is None:
        return []
    mode = getattr(forward_batch, "forward_mode", None)
    rids = getattr(forward_batch, "rids", None)
    lens = getattr(forward_batch, "extend_seq_lens", None)
    if mode is None or mode.is_decode_or_idle() or rids is None or lens is None:
        return []
    step, prefix, with_draft = want
    out, off = [], 0
    lo, hi = draft_rows if draft_rows is not None else (0, int(hidden.shape[0]))
    if with_draft and (not draft or any(int(t.shape[0]) != hi - lo for t in draft)):
        logger.warning("ML5-LOGIT-TAP without the drafter's features: %s", f"tensors of {[int(t.shape[0]) for t in draft]} rows for the rows {lo} .. {hi}" if draft else "this pass captured none")
        with_draft = False
    for rid, n in zip(rids, (int(v) for v in lens.tolist())):
        a, off = off, off + n
        if not str(rid).startswith(prefix):
            continue
        pos = positions[a:off].to(torch.int64)
        idx = ((pos + 1) % step == 0).nonzero().flatten()
        if int(idx.numel()) == 0:
            continue
        if hidden.is_cuda:
            torch.cuda.synchronize(hidden.device)                  # the pass itself is not this instrument's time
        t0 = time.perf_counter()
        d = directory()
        os.makedirs(d, exist_ok=True)
        p = pos[idx].cpu()
        path = os.path.join(d, f"{re.sub(r'[^A-Za-z0-9._-]', '_', str(rid))}_{int(pos[0])}.pt")
        got = {"rid": str(rid), "positions": p, "hidden": hidden[a:off].index_select(0, idx).cpu(), "rows": n}
        x, y = max(a, lo), min(off, hi)
        if with_draft and x < y:
            got.update(draft=torch.stack([t[x - lo: y - lo] for t in draft], 1).cpu(), draft_positions=positions[x:y].to(torch.int64).cpu())
        torch.save(got, path + ".tmp")
        os.replace(path + ".tmp", path)
        out.append(path)
        logger.info("ML5-LOGIT-TAP %d rows of %s (positions %d .. %d of a pass of %d) -> %s in %.1f ms", int(p.numel()), rid, int(p[0]), int(p[-1]), n, path, (time.perf_counter() - t0) * 1e3)
    return out
