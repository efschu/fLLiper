# SPDX-License-Identifier: Apache-2.0
"""ML5-EXPERTS-WAY: which kernel computes the 5090's own experts of a wide prefill pass of Mistral Large 5.

Two do the same products over the same packed 4-bit weights: the tree's Marlin kernel (BF16 instructions) and jit_kernel/ml5_experts_halves (every BF16 activation as two E4M3 halves on
the block-scaled FP8 instruction). Which one is faster is a question of POWER, not of arithmetic: the second has nearly twice the rate at the same clock and pulls the clock down once the
card meets its limit (a first card probe at 400 W: Marlin 222 W at 2400 MHz, a first form of the halves 359 W at 1425 MHz). The limit need not stay where it is, and a few per cent are
worth taking. So nothing about it is written down here: the first wide pass of a boot runs both on the card, under the limit that is set, with this
arena's own experts and with groups as large as the operation's (one range of a wide pass: rows an expert mean 162, median 69; FORMHP-PFTIER), each long enough to settle the clock,
and every pass width takes the faster one. A changed limit is met by the next start.

``FLLIPER_ML5_EXPERTS_PREFILL_KERNEL`` = auto (default) | marlin | halves, in the runtime switch file too: both kernels in one boot on the same prompts. What counts is the time of a prompt,
not of the kernel: a kernel that slows the steps around it through the card's clock shows only there.

One line at the decision, with the times, the power, the clock and the choice of every width. The check in front of it: both kernels against a float64 reference on a few of the arena's
experts; one that does not hold turns this way off and names it, Marlin serves."""
from __future__ import annotations

import contextlib
import logging
import math
import os
import statistics
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "ML5-EXPERTS-WAY"
ENV = "FLLIPER_ML5_EXPERTS_PREFILL_KERNEL"
WORDS = ("auto", "marlin", "halves")
#: the rows both kernels are timed at; a pass takes the choice of the nearest width not above it (the narrowest one below the first)
WIDTHS = (1024, 2048, 4096)
#: the halves have to be this much faster to be taken: the spread of the timing
MARGIN = 0.98
#: seconds a kernel runs at a width: long enough for the clock to settle under the limit
SETTLE_S = 0.35
#: how far a kernel may sit from the float64 reference in ANY row (relative to that row): BF16 sums of thousands of terms, twice. One wrong row in a thousand has to show
ROW_MAX = 4e-2

_state: Dict[int, Dict[str, Any]] = {}
_force: List[Optional[str]] = [None]
#: windows each kernel computed since the last :func:`counts`
_ran = {"marlin": 0, "halves": 0}


def word() -> str:
    w = str(os.environ.get(ENV, "auto") or "auto").strip().lower()
    return w if w in WORDS else "auto"


def reset_for_tests() -> None:
    _state.clear()
    _force[0] = None
    _ran.update(marlin=0, halves=0)


def minute() -> str:
    """The minute line's words (ml5_mxfp8.PrefillWays: what the prefill really took): the wide windows of the experts a kernel since the last line, "" when there were none."""
    m, h = counts()
    return f" | experts, wide windows: {h} on the halves, {m} on Marlin" if m or h else ""


def counts() -> Tuple[int, int]:
    """(windows on Marlin, windows on the halves) since the last call; the counters start over."""
    r = _ran["marlin"], _ran["halves"]
    _ran.update(marlin=0, halves=0)
    return r


@contextlib.contextmanager
def _forced(kernel: str) -> Iterator[None]:
    old, _force[0] = _force[0], kernel
    try:
        yield
    finally:
        _force[0] = old


def width_of(rows: int) -> int:
    """The timed width a pass of ``rows`` rows goes by."""
    return max([w for w in WIDTHS if w <= rows] or [WIDTHS[0]])


def takes(rows: int, w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, k: int, n: int, clamp: float, scratch_bytes: int) -> bool:
    """Does this window's products run on the halves? Asked by fused_marlin_moe for Mistral Large 5's experts at Marlin's 64-row blocks. The first eager call decides (:func:`_decide`)."""
    if _force[0] is not None:
        return _force[0] == "halves"
    w = word()
    if w == "marlin":
        _ran["marlin"] += 1
        return False
    from flliper.jit_kernel import ml5_experts_halves as H

    dev = w1.device
    key = int(dev.index or 0) if dev.type == "cuda" else -1
    st = _state.get(key)
    if st is None:
        if H.unfit_device(dev) is not None:
            _state[key] = st = {"ok": False, "table": {}}                     # another card (a 3080): Marlin, nothing to say
        elif torch.cuda.is_current_stream_capturing():
            return False                                                       # nothing is decided inside a recording
        else:
            st = _decide(key, w1, s1, w2, s2, k, n, clamp)
    on = bool(st["ok"]) and H.unfit(k, n, scratch_bytes) is None and (w == "halves" or st["table"].get(width_of(rows)) == "halves")
    _ran["halves" if on else "marlin"] += 1
    return on


def run(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_padded: torch.Tensor,
        weights: torch.Tensor, out: torch.Tensor, scratch: torch.Tensor, n: int, top_k: int, clamp: float) -> None:
    """Both products and the activation between them into ``out`` [M * top_k, K]; ``scratch``: Marlin's cache between the two products, as bytes -- no memory of its own."""
    from flliper.jit_kernel import ml5_experts_halves as H

    f = weights if weights.dtype == torch.float32 and weights.is_contiguous() else weights.float().contiguous()
    H.run(x, w1, s1, w2, s2, sorted_ids, expert_ids, num_padded, f, out, scratch.reshape(-1).view(torch.uint8), n, top_k, clamp)


# -- the decision ----------------------------------------------------------------------------------------------------------------------------------------------
class _Card:
    """The card's clock (MHz), power (W) and limit while something runs, read beside it (NVML, read only)."""

    def __init__(self, index: int):
        self.rows: List[Tuple[int, float]] = []
        self.limit: Optional[float] = None
        self._on = True
        self._t = threading.Thread(target=self._loop, args=(index,), daemon=True)
        self._t.start()

    def _loop(self, index: int) -> None:
        try:
            import pynvml as nv

            nv.nvmlInit()
            h = nv.nvmlDeviceGetHandleByIndex(index)
            self.limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
            while self._on:
                self.rows.append((int(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)), nv.nvmlDeviceGetPowerUsage(h) / 1000.0))
                time.sleep(0.02)
        except Exception:  # noqa: BLE001 -- the times decide; clock and power only explain them
            pass

    def end(self) -> str:
        self._on = False
        self._t.join(1.0)
        half = self.rows[len(self.rows) // 2:]                                 # the settled part
        return f"{statistics.median(a for a, _ in half):.0f} MHz {statistics.median(b for _, b in half):.0f} W" if half else "clock unread"


def window(rows: int, slots: int, top_k: int, k: int, device: torch.device, seed: int = 1223) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x [rows, K] BF16, ids int32 [rows, top_k] with -1 for the lanes of other cards, weights BF16) of one window as the operation has them: 6 of 10 lanes on this card, their experts'
    shares log-normal like the measured groups (mean over median 162 / 69)."""
    g = torch.Generator(device=device).manual_seed(seed)
    share = torch.randn(slots, device=device, generator=g) * math.sqrt(2.0 * math.log(162.0 / 69.0))
    own = max(1, min(slots, round(0.6 * top_k)))
    noise = -torch.log(-torch.log(torch.rand(rows, slots, device=device, generator=g).clamp(1e-7, 1.0 - 1e-7)))
    ids = torch.full((rows, top_k), -1, dtype=torch.int32, device=device)
    ids[:, :own] = (share[None] + noise).topk(own, -1).indices.to(torch.int32)
    order = torch.rand(rows, top_k, device=device, generator=g).argsort(-1)
    ids = ids.gather(1, order)
    w = torch.softmax(torch.randn(rows, top_k, device=device, generator=g), -1).to(torch.bfloat16)
    x = torch.randn(rows, k, device=device, generator=g).to(torch.bfloat16)
    return x, ids, torch.where(ids >= 0, w, torch.zeros_like(w))


def _call(kernel: str, x, ids, weights, w1, s1, w2, s2, clamp: float) -> torch.Tensor:
    """The operation's own call of its experts, on ``kernel``."""
    from flliper.srt.layers.moe import filtered_lanes
    from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe_impl

    with _forced(kernel), filtered_lanes.active():
        return fused_marlin_moe_impl(hidden_states=x, w1=w1, w2=w2, w1_scale=s1, w2_scale=s2, gating_output=weights, topk_weights=weights.float(), topk_ids=ids,
                                     global_num_experts=int(w1.shape[0]), num_bits=4, activation="clamped_relu2", is_gated=False, clamp_limit=clamp)


def check(w1, s1, w2, s2, k: int, n: int, clamp: float, rows: int = 1024, experts: int = 3, call=None) -> Tuple[Optional[str], str]:
    """(why the halves do not hold or None, the line's words): both kernels against the float64 reference, on ``rows`` rows over the arena's first ``experts`` experts -- groups of
    hundreds of rows, ones that end inside a tile and inside a group of 16, lanes of other cards."""
    from flliper.jit_kernel import ml5_experts_halves as H

    call = _call if call is None else call
    dev, e = w1.device, min(experts, int(w1.shape[0]))
    g = torch.Generator(device=dev).manual_seed(7)
    x = torch.randn(rows, k, device=dev, generator=g).to(torch.bfloat16)
    ids = torch.randint(-1, e, (rows, 2), device=dev, generator=g, dtype=torch.int32)
    ids[: 5] = 0
    ids[5: 22, 0], ids[5: 22, 1] = e - 1, -1
    weights = torch.where(ids >= 0, torch.rand(rows, 2, device=dev, generator=g), torch.zeros((), device=dev)).to(torch.bfloat16)
    want = torch.zeros(rows, k, dtype=torch.float64, device=dev)
    for i in range(e):
        c1, z1 = H.unpack_ref(w1[i], n, k), H.scales_ref(s1[i], n, k)
        c2, z2 = H.unpack_ref(w2[i], k, n), H.scales_ref(s2[i], k, n)
        y = H.reference(x, c1, z1, c2, z2, clamp)
        want += y * torch.where(ids == i, weights, torch.zeros_like(weights)).double().sum(-1, keepdim=True)
    size = want.norm(dim=-1)
    base = size.clamp_min(float(size.median()) * 0.1)                          # a row without a lane of ours has to stay (nearly) nothing, on the scale of the others
    off = {name: float(((call(name, x, ids, weights, w1, s1, w2, s2, clamp).double() - want).norm(dim=-1) / base).nan_to_num(nan=9.9).max()) for name in ("marlin", "halves")}
    said = f"the worst of {rows} rows over {e} experts sits off float64 by {off['marlin']:.1e} (Marlin), {off['halves']:.1e} (halves)"
    bad = off["halves"] > ROW_MAX or off["halves"] > max(4.0 * off["marlin"], 1e-2)
    return (said if bad else None), said


def _time(kernel: str, args: Tuple, index: int, seconds: float) -> Tuple[float, str, Optional[float]]:
    """(ms of one window, "clock power", the limit in W): whole windows back to back for ``seconds``."""
    _call(kernel, *args)
    torch.cuda.synchronize(args[0].device)
    card, out, end = _Card(index), [], time.time() + seconds
    while time.time() < end or not out:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(4):
            _call(kernel, *args)
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) / 4)
    said = card.end()
    return statistics.median(out[len(out) // 2:]), said, card.limit


def choose(times: Dict[int, Tuple[float, float]]) -> Dict[int, str]:
    """{width: "halves" | "marlin"} from {width: (Marlin ms, halves ms)}."""
    return {w: ("halves" if h < MARGIN * m else "marlin") for w, (m, h) in times.items()}


def _decide(key: int, w1, s1, w2, s2, k: int, n: int, clamp: float) -> Dict[str, Any]:
    t0, st = time.time(), {"ok": False, "table": {}}                          # type: float, Dict[str, Any]
    _state[key] = st                                                           # the calls below come back here: decided = Marlin until the end
    try:
        why, said = check(w1, s1, w2, s2, k, n, clamp)
        if why is not None:
            logger.error("%s SELFTEST FAILED: %s -- the way is off, Marlin computes every pass", MARK, why)
            return st
        times, words, limit = {}, [], None
        for rows in WIDTHS:
            x, ids, w = window(rows, int(w1.shape[0]), 10, k, w1.device)
            args = (x, ids, w, w1, s1, w2, s2, clamp)
            m, cm, limit = _time("marlin", args, key, SETTLE_S)
            h, ch, _ = _time("halves", args, key, SETTLE_S)
            times[rows] = (m, h)
            words.append(f"{rows} rows: Marlin {m:.2f} ms ({cm}), halves {h:.2f} ms ({ch}), x{m / h:.2f}")
        st["table"], st["ok"] = choose(times), True
        logger.info("%s SELFTEST OK: %s | timed %.1f s under a limit of %s W | %s | taken: %s (%s=auto | marlin | halves, in the switch file too)", MARK, said, time.time() - t0,
                    f"{limit:.0f}" if limit else "?", " | ".join(words), ", ".join(f"{w} {c}" for w, c in st["table"].items()), ENV)
    except Exception as exc:  # noqa: BLE001 -- the kernel before serves
        st["ok"], st["table"] = False, {}
        logger.error("%s SELFTEST FAILED: %s: %s -- the way is off, Marlin computes every pass", MARK, type(exc).__name__, str(exc)[:300])
    return st
