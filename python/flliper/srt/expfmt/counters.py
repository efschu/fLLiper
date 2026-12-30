# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030 4/n: counters per kernel that RAN -- stage x card x format (x the kernel library's choice).

Every stage's Python dispatch point calls :func:`count` (the Marlin tier call, the CPU tier's pool run, the zero-copy assist,
the cold-ring converter). What a captured CUDA graph replays, or what the C++ door poller computes without a Python call, is
counted where Python issued it (the capture / the request), not per replay -- the line says ``python-dispatched``.
:func:`line` renders ``FORMHP-EXPFMT kernels ...``; ``pdflip.rankstats`` writes the snapshot into the rank's stats record
(key ``expfmt``) and logs the line in its period when the counts moved. Lock-free: one dict increment under the GIL.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

_COUNTS: Dict[Tuple[str, str, str, str], int] = {}
_KERNEL: Dict[Tuple[str, str, str], str] = {}
_CARD: Dict[int, str] = {}
_LAST_LINE: Dict[str, Any] = {"snap": None}


def card_of(device: Any) -> str:
    """'sm86' / 'sm120' for a CUDA device (cached per index), 'cpu' otherwise."""
    try:
        if getattr(device, "type", "cpu") != "cuda":
            return "cpu"
        idx = int(device.index if device.index is not None else 0)
        got = _CARD.get(idx)
        if got is None:
            import torch

            maj, mnr = torch.cuda.get_device_capability(idx)
            got = _CARD[idx] = f"sm{maj}{mnr}"
        return got
    except Exception:  # noqa: BLE001 -- an instrument never breaks a call
        return "?"


def count(stage: str, device: Any = None, n: int = 1, fmt: Any = None) -> None:
    """One (or ``n``) dispatched kernel call(s) of ``stage`` on ``device`` in the boot's format (``fmt`` None = current)."""
    try:
        if fmt is None:
            from flliper.srt.expfmt.entry import current

            fmt = current()
        card = card_of(device) if device is not None else "cpu"
        kk = (stage, card, fmt.name)
        kern = _KERNEL.get(kk)
        if kern is None:
            try:
                cc = int(card[2:]) if card.startswith("sm") else None
                kern = fmt.stage_kernel(stage, cc).name
            except Exception:  # noqa: BLE001 -- no descriptor / refused: still counted, named
                kern = "?"
            _KERNEL[kk] = kern
        key = (stage, card, fmt.name, kern)
        _COUNTS[key] = _COUNTS.get(key, 0) + int(n)
    except Exception:  # noqa: BLE001
        pass


def snapshot() -> Dict[str, int]:
    return {f"{s}/{c}/{f}:{k}": v for (s, c, f, k), v in sorted(_COUNTS.items())}


def line(only_if_changed: bool = False) -> Optional[str]:
    snap = snapshot()
    if not snap or (only_if_changed and snap == _LAST_LINE["snap"]):
        return None
    _LAST_LINE["snap"] = snap
    return "FORMHP-EXPFMT kernels (python-dispatched, cumulative) " + " ".join(f"{k}={v}" for k, v in snap.items())


def reset_for_tests() -> None:
    _COUNTS.clear()
    _KERNEL.clear()
    _LAST_LINE["snap"] = None
