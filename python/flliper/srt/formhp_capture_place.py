"""formhp-bootfix-1110: the place a CUDA graph capture needs is waited for, never given up by dropping to EAGER (never eager).

The Form B boot ...090623 (d15fc67a69) found 0.40 GB free at the capture's begin (the boot before: 4.94 GB): the TARGET capture died at its first ``cuMemCreate`` (``FORMHP-SEATS CAPTURE-MAP
failed ... CUDA_ERROR_OUT_OF_MEMORY``) and fell back to ``FORMHP-GRAPH FALLBACK eager``, the draft capture died at 256 MiB the same way. One rule for both:

  an OOM in a capture releases the place this process can give (``empty_cache``), waits -- bounded by ``FLLIPER_FORMHP_DRAFT_GRAPH_PLACE_WAIT_S``, ending at the first reading -- until the card's
  live free covers the failed allocation + the near-OOM line, and captures again (``FLLIPER_FORMHP_DRAFT_GRAPH_RETRIES`` more attempts, each named). A capture that stays lost is a NAMED
  :class:`TargetGraphCaptureDefect` that ends the boot -- no eager runner. Failures that are no OOM keep their own named fallback. ``FLLIPER_FORMHP_GRAPH_EAGER_OK=1`` is the user's explicit
  switch for the old target fallback (default off). The place as a boot post of the Hauptverteiler (before the expert first placement) is its owner's (formhp_vram_haus), not decided here."""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Optional

from flliper.srt.environ import envs

logger = logging.getLogger(__name__)

_UNIT_MIB = {"gib": 1024.0, "mib": 1.0, "kib": 1.0 / 1024.0}


class TargetGraphCaptureDefect(RuntimeError):
    """The Form B host's decode/verify cuda graph capture stayed lost after the named retries: the boot ends here, the target runner is never left eager silently."""


def _chain_text(exc: Optional[BaseException]) -> str:
    out, seen, cur = [], set(), exc
    while cur is not None and id(cur) not in seen and len(out) < 8:
        seen.add(id(cur))
        out.append(f"{type(cur).__name__}: {cur}")
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return " <- ".join(out)


def is_oom(exc: BaseException) -> bool:
    t = _chain_text(exc).lower()
    return "outofmemory" in t or "out of memory" in t or "cuda_error_out_of_memory" in t


def failed_alloc_mib(exc: BaseException) -> float:
    """The allocation the OOM names ("Tried to allocate 256.00 MiB" / "cuMemCreate(device 6 MiB)"), 0 when it names none."""
    t = _chain_text(exc)
    m = re.search(r"tried to allocate ([0-9.]+) (gib|mib|kib)", t, re.I) or re.search(r"cumemcreate\(device ([0-9.]+) (gib|mib|kib)", t, re.I)
    return float(m.group(1)) * _UNIT_MIB[m.group(2).lower()] if m else 0.0


def place_wait(device, gpu_id, need_gb: float) -> float:
    """Release what this process can give (``empty_cache``) and wait, bounded, until the live free covers ``need_gb``. -> the last free (GB)."""
    import torch

    from flliper.srt import utils as _u

    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    deadline = time.monotonic() + max(0.0, float(envs.FLLIPER_FORMHP_DRAFT_GRAPH_PLACE_WAIT_S.get()))
    free = _u.get_available_gpu_memory(device, gpu_id, distributed=False)
    while free < need_gb and time.monotonic() < deadline:
        time.sleep(0.25)
        free = _u.get_available_gpu_memory(device, gpu_id, distributed=False)
    return float(free)


def retry_after_oom(runner, exc: BaseException, run: Callable[[], None], prepare: Optional[Callable[[BaseException], None]] = None) -> Optional[BaseException]:
    """``exc`` is the capture's failure. -> None: a retry captured. -> an exception: not an OOM (or the eager switch is on, or a retry failed otherwise) -- the caller's old named
    fallback takes it. Raises :class:`TargetGraphCaptureDefect` when the OOM stays after the retries."""
    if not is_oom(exc) or envs.FLLIPER_FORMHP_GRAPH_EAGER_OK.get():
        return exc
    from flliper.srt.formhp_vram_ledger import NEAR_OOM_MIB

    attempts = 1 + max(0, int(envs.FLLIPER_FORMHP_DRAFT_GRAPH_RETRIES.get()))
    last = exc
    for n in range(1, attempts):
        need_gb = (failed_alloc_mib(last) + float(NEAR_OOM_MIB)) / 1024.0
        if prepare is not None:
            prepare(last)   # the dry sentinel / the stream state of the failed attempt (re-raises a stream still capturing)
        free = place_wait(getattr(runner, "device", None), getattr(runner, "gpu_id", 0), need_gb)
        logger.warning(
            "FORMHP-GRAPH OOM attempt %d/%d: %s -- place released (empty_cache), free now %.2f GB against the %.2f GB the capture asked (failed allocation + near-OOM line); capturing again",
            n, attempts, _chain_text(last)[:300], free, need_gb,
        )
        try:
            run()
        except Exception as e2:  # noqa: BLE001 -- classified: an OOM goes on, anything else is the caller's named fallback
            last = e2
            if not is_oom(e2):
                return e2
            continue
        logger.info("FORMHP-GRAPH CAPTURED after %d attempt(s) (the earlier OOM(s) released the place)", n + 1)
        return None
    msg = (
        f"FORMHP-GRAPH DEFECT: the host's decode/verify cuda graph capture failed after {attempts} attempt(s) with an OOM: {_chain_text(last)[:400]} -- the target runner is never left eager; "
        "the boot ends here. The place for the capture must be a boot post of the Hauptverteiler before the expert first placement "
        "(FLLIPER_FORMHP_GRAPH_EAGER_OK=1 = the old named eager fallback, the decision only)"
    )
    logger.error(msg)
    raise TargetGraphCaptureDefect(msg) from last
