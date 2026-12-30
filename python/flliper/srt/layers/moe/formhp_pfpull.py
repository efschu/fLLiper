# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: the 5090 reads the 3080s' partials with its SMs (zero-copy loads through the BAR1 mapping) instead of one
copy-engine memcpy per chunk, when a boot-time measurement on the first pulled chunk says it is faster
(formhp-prefill2-1027, ``FORMHP-PFPULL``).

Finding (formb74, boot ``..._da041cf993_1026_223949``, round 194, 14537 rows): ``collect_ms=1844.5`` of ``wall_ms=3399.7``;
FORMHP-PFPY ``seat0=pull:1518.6 seat1=pull:1510.4`` for 48 x 8 chunks of ~2048 rows x 2560 x bf16 ~= 3.57 GB per seat =
2.35 GB/s per seat; formb69 round 4281 (2517 rows) 1.75 GB/s, round 2492 (6272 rows) 3.7 GB/s. The same switch carries
posted WRITES 5090 -> 3080 at 12.7-21 GB/s (barlink bandwidth-correction.md, formb-gpu-window-1025.md section 5). The pull is
a NON-posted read by the 5090's copy engine (``DirectedRegion.get`` = ``cudaMemcpyAsync`` from the 3080's static BAR1 window,
mapped write-combining and registered as IO memory, ``barlink_bar1.register_io``): one read stream's throughput is its
outstanding read requests x 128 B / the round trip through the switch -- ~2.3 GB/s means a few KiB in flight. The 3080 cannot
write into the 5090 on this rig (no static 5090 BAR1 window, PAT WC conflict: the 208 strand's push), so the partial must be
READ; what can change is HOW MANY reads are in flight. An SM kernel reading the same device pointer (the window's
``cudaHostGetDevicePointer`` address, the one the captured exchange kernels already STORE into) keeps thousands of 128-B
loads outstanding (every warp of every block) -- the classic zero-copy pattern.

THE PATH: ``sm`` = the header (16 B) by the copy engine as before + the payload by one bf16 -> fp32 conversion kernel on the
seat's pull stream that loads straight from the 3080's out-slot (no staging copy; the fp32 result is bit-identical to the
copy-engine bf16 widened by the add) -> the add into ``total`` as before; the consumed flag goes back on the seat stream
behind that kernel, exactly where it went behind the copy.

THE CHOICE IS MEASURED, ON METAL, ON THE FIRST PULLED CHUNK OF EACH 3080: both reads of the same out-slot (copy engine and
SM kernel), CUDA-event timed, compared element for element; ``sm`` only when equal AND at least ``SM_MIN_GAIN`` x faster,
else ``ce``. ``FLLIPER_FORMHP_PULL_SM`` = ``auto`` (default, the measurement decides), ``1`` (sm, still byte-checked), ``0``
(copy engine). One ``FORMHP-PFPULL`` line per 3080 with both rates and the verdict; a failure in the sm path falls back to
the copy engine for the rest of the boot, named.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFPULL"
#: the SM read must beat the copy engine by this factor to be chosen (measurement noise of one sample)
SM_MIN_GAIN = 1.2
#: reads timed per path in the self-test (the first is a warm-up of the kernel / mapping)
SELFTEST_REPS = 2


def mode_from_env() -> str:
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_FORMHP_PULL_SM.get()).strip().lower()
    except Exception:  # noqa: BLE001 -- unit context
        v = "auto"
    return {"1": "sm", "true": "sm", "on": "sm", "sm": "sm", "0": "ce", "false": "ce", "off": "ce", "ce": "ce"}.get(v, "auto")


class _DevView:
    """``__cuda_array_interface__`` over a raw device pointer (the 3080's out-slot as this card sees it)."""

    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, ptr: int, shape: Tuple[int, ...], typestr: str):
        self.__cuda_array_interface__ = {"shape": tuple(int(s) for s in shape), "typestr": typestr,
                                         "data": (int(ptr), False), "version": 3, "strides": None}


def peer_view(ptr: int, count: int, hidden: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A CUDA tensor aliasing ``count x hidden`` elements of ``dtype`` at device pointer ``ptr`` (no copy)."""
    if dtype != torch.bfloat16:
        raise ValueError(f"{MARK}: the sm read widens bf16 partials, got {dtype}")
    # torch has no '<V2'-style bf16 typestr: alias as int16 and reinterpret (same bytes)
    t = torch.as_tensor(_DevView(ptr, (count, hidden), "<i2"), device=device)
    return t.view(torch.bfloat16)


def sm_read(out_f32: torch.Tensor, src: torch.Tensor) -> None:
    """The SM read: one bf16 -> fp32 conversion kernel whose loads hit ``src`` (the peer window) directly."""
    out_f32.copy_(src)


class PullChooser:
    """Host side, per exchange: ``mode`` per seat after its self-test; the measured line."""

    def __init__(self, emit: Optional[Callable[[str], None]] = None, want: Optional[str] = None):
        self.want = mode_from_env() if want is None else want
        self.emit = emit if emit is not None else logger.info
        self.mode: Dict[int, str] = {}
        self.results: Dict[int, Dict[str, Any]] = {}
        self.fallbacks = 0

    def decided(self, seat: int) -> Optional[str]:
        return self.mode.get(int(seat))

    def decide(self, seat: int, peer: int, nbytes: int, ce_ms: float, sm_ms: Optional[float], equal: Optional[bool],
               error: str = "") -> str:
        """Fold one self-test into the seat's mode and print the line."""
        if self.want == "ce":
            pick, why = "ce", "env=0"
        elif sm_ms is None or equal is None:
            pick, why = "ce", f"sm unavailable ({error or 'no device pointer'})"
        elif not equal:
            pick, why = "ce", "sm read DIFFERS from the copy engine"
        elif self.want == "sm":
            pick, why = "sm", "env=1 (bytes equal)"
        elif sm_ms * SM_MIN_GAIN <= ce_ms:
            pick, why = "sm", f"sm >= {SM_MIN_GAIN:g}x faster, bytes equal"
        else:
            pick, why = "ce", f"sm not {SM_MIN_GAIN:g}x faster"
        self.mode[int(seat)] = pick
        gb = nbytes / 1e6
        res = {"peer": int(peer), "bytes": int(nbytes), "ce_ms": float(ce_ms), "sm_ms": sm_ms, "equal": equal, "pick": pick,
               "why": why}
        self.results[int(seat)] = res
        line = (f"{MARK} seat={seat} peer={peer} bytes={nbytes} ce_ms={ce_ms:.3f} ce_gbps={gb / ce_ms if ce_ms > 0 else 0.0:.2f} "
                + (f"sm_ms={sm_ms:.3f} sm_gbps={gb / sm_ms if sm_ms and sm_ms > 0 else 0.0:.2f} " if sm_ms is not None else
                   "sm_ms=- sm_gbps=- ")
                + f"equal={'-' if equal is None else int(bool(equal))} pick={pick} want={self.want} why={why} (the 3080's "
                  "prefill partial READ by the 5090: ce = one copy-engine memcpy from its BAR1 window, sm = a conversion "
                  "kernel loading the window directly (many reads in flight); measured on this boot's first pulled chunk)")
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return pick

    def fall_back(self, seat: int, exc: BaseException) -> None:
        self.fallbacks += 1
        self.mode[int(seat)] = "ce"
        logger.warning("%s FALLBACK ce seat=%d fallbacks=%d: %s: %s (the copy engine reads this 3080's partials for the rest "
                       "of the boot)", MARK, seat, self.fallbacks, type(exc).__name__, str(exc)[:300])


def selftest(read_ce: Callable[[], torch.Tensor], read_sm: Optional[Callable[[], torch.Tensor]], stream: Any,
             reps: int = SELFTEST_REPS, timer: Optional[Callable[[Callable[[], torch.Tensor]], Tuple[torch.Tensor, float]]] = None
             ) -> Tuple[float, Optional[float], Optional[bool], str]:
    """Time ``read_ce`` (returns the bf16 payload on this card) and ``read_sm`` (returns it widened to fp32) on ``stream``
    with CUDA events (``timer``: tests); compare. Returns (ce_ms, sm_ms or None, equal or None, error)."""

    def cuda_timed(fn):
        out, ms = None, 0.0
        for i in range(max(1, int(reps))):
            with torch.cuda.stream(stream):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(stream)
                out = fn()
                b.record(stream)
            b.synchronize()
            ms = float(a.elapsed_time(b))  # the last (warm) sample
        return out, ms

    timed = timer if timer is not None else cuda_timed
    ce_out, ce_ms = timed(read_ce)
    if read_sm is None:
        return ce_ms, None, None, "no sm path"
    try:
        sm_out, sm_ms = timed(read_sm)
    except Exception as exc:  # noqa: BLE001 -- named in the verdict
        return ce_ms, None, None, f"{type(exc).__name__}: {str(exc)[:160]}"
    equal = bool(torch.equal(ce_out.to(torch.float32), sm_out))
    return ce_ms, sm_ms, equal, ""
