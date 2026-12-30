# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-DENSE-H): the wide dense products of a PROMPT pass -- the mixers' and the attentions' projections, BF16 rows x BF16 weights -- with FP16 sums folded into FP32
(jit_kernel/bf16_f16gemm; csrc/gemm/bf16_f16gemm.cuh says why the values stay the same).

What ran: ``F.linear`` -> cuBLAS, FP32 sums. MEASURED on the empty 5090 with the model's weights (23.12.2026, start13b_karte.py): right -- 99.97 % of the values are those of :func:`rounded`,
errors 0.886 of a row's own rounding against cuBLAS's 0.849 (in projections) and 1.247 (out projections) -- and at 2 048 rows a product takes 0.246 .. 0.755 ms against 0.306 .. 0.882, 14 - 20 % less.
But worked without a pause under the card's 400 W it needs so much more power that the clock falls to 1 342 MHz (cuBLAS 2 377): 1.9 % slower at 6 144 rows, 10.3 % at 8 192. The 95B's gain (273.4 -> 261.8
ms, out_w16e_1222_100247) was against sums of another kernel, not against cuBLAS. So today cuBLAS serves; at a higher power limit the race below may say otherwise, and then nobody has to come back here.

THE CARD DECIDES, once a weight SHAPE, at the boot (:func:`decide_at_boot`, behind the other prompt kernels' tests), else on the first wide product of that shape: the layer's own weight against FP64.
Until 24.12.2026 the first prompt behind a start did it: three shapes, 6 s inside its first pass (start 15c). The new way has to be as exact as an exact computation
WITH ITS OWN ROUNDINGS (:func:`rounded`), within :data:`OVER`, no value further out than :data:`FAR_OVER` times that form's furthest, and faster than cuBLAS where the card works without a pause (formhp_card_timer.sustained_us). Anything else
keeps cuBLAS for the shape, with a line. ``FLLIPER_FORMHP_DENSE_H`` (also in the switch file, read at every product): auto (default) | 1 = every shape that passed, whatever the clock said | 0 = cuBLAS.

Only modules a model marks take part (:func:`mark`): another model's products stay what they are.

Fremdprojekte: Basalt v0.10.0 (MIT) multiplies its BF16 projections with FP32 sums (dense_tc_pair); cuBLAS has no FP16 sums for BF16 operands; the persistent tile loop is v100's (ml5_w8a16_f16gemm)."""
from __future__ import annotations

import logging
import math
import os
import weakref
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.jit_kernel import bf16_f16gemm as K

logger = logging.getLogger(__name__)

TAG = "FORMHP-DENSE-H"
ENV = "FLLIPER_FORMHP_DENSE_H"
BOOT_ENV = "FLLIPER_FORMHP_DENSE_H_BOOT"
#: rows below which nobody asks (a decode round, a short pass)
MIN_ROWS = 1024
#: rows of the pass the product is judged on (spread over it), the columns judged at a time (an FP64 weight slice of 1024 x 2560 is 21 MB), and the widths one product is timed at
TEST_ROWS, TEST_COLS, TIME_ROWS = 256, 1024, (2048, 6144)
#: root mean square of the errors against :func:`rounded`'s, and the largest against that form's largest
OVER, FAR_OVER = 1.02, 1.5


class Cell(NamedTuple):
    rows: int
    today_us: Optional[float]
    new_us: Optional[float]

    @property
    def new(self) -> bool:
        return self.new_us is not None and (self.today_us is None or self.new_us < self.today_us)


class Verdict:
    def __init__(self) -> None:
        self.ok: Optional[bool] = None
        self.why = ""
        self.broke = False                                                     # the test itself could not be run (no memory, ..): no word about the kernel
        self.cells: List[Cell] = []
        self.launches = 0


#: (card, N, K) -> what the card said about this shape
VERDICTS: Dict[Tuple[int, int, int], Verdict] = {}
#: the modules a model marked, in its own order (weak: a model that goes takes its entries along)
MARKED: List[Any] = []
#: free bytes below which the boot leaves a shape to the first wide pass (the race's largest product: 6144 rows in, 16384 values a row out, a few of them in flight)
BOOT_ROOM = 1 << 30


def way() -> str:
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_FORMHP_DENSE_H.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(ENV, "auto")
    v = v.strip().lower()
    return "0" if v in ("0", "off", "false", "no") else "1" if v in ("1", "on", "true", "yes") else "auto"


def boot_on() -> bool:
    """:data:`BOOT_ENV` (default on): the race runs at the boot, not in the first prompt."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_DENSE_H_BOOT.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        return os.environ.get(BOOT_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def mark(*layers: Any) -> None:
    """These linear modules' prompt products may take the new way (a model's own choice)."""
    for m in layers:
        if m is not None:
            m._dense_half = True
            MARKED.append(weakref.ref(m))


def wmax_of(w: torch.Tensor) -> float:
    """The largest magnitude in a weight, looked up once a weight (again when it was written or moved)."""
    try:
        ver = int(w._version)
    except Exception:  # noqa: BLE001 -- an inference tensor counts no versions
        ver = -1
    key = (int(w.data_ptr()), ver, tuple(w.shape))
    kept = w.__dict__.get("_dense_half_max") if hasattr(w, "__dict__") else None
    if kept is None or kept[0] != key:
        lo, hi = torch.aminmax(w.detach())
        big = max(abs(float(lo)), abs(float(hi)))
        kept = (key, big)
        try:
            w._dense_half_max = kept
        except Exception:  # noqa: BLE001
            pass
    return kept[1]


def _on_card(x: torch.Tensor) -> bool:
    return bool(x.is_cuda)


def _capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def product(x: torch.Tensor, w: torch.Tensor, wmax: float) -> torch.Tensor:
    rows, k = int(x.shape[0]), int(x.shape[1])
    scratch = torch.empty(K.scratch_bytes(rows, k), dtype=torch.uint8, device=x.device)
    y = torch.empty((rows, int(w.shape[0])), dtype=torch.bfloat16, device=x.device)
    return K.gemm_into(x, w, wmax, y, scratch)


def maybe(layer: Any, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """``x`` x the layer's weight, or None: cuBLAS computes it."""
    if not getattr(layer, "_dense_half", False) or bias is not None or x.dim() != 2 or int(x.shape[0]) < MIN_ROWS or not _on_card(x):
        return None
    w, how = layer.weight, way()
    if how == "0" or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_contiguous() or int(x.stride(1)) != 1:
        return None
    key = (int(x.device.index or 0), int(w.shape[0]), int(w.shape[1]))
    v = VERDICTS.get(key)
    if v is None:
        if _capturing():
            return None                                                        # judged on the first product outside a recording
        v = VERDICTS[key] = Verdict()
        decide(v, x, w)
    if not v.ok or (how == "auto" and v.cells and not min(v.cells, key=lambda c: abs(math.log(int(x.shape[0]) / c.rows))).new):
        return None
    big = wmax_of(w)
    if K.unfit(x.device, key[1], key[2], big) is not None:                      # one layer's weight too large for the sums: that layer alone
        return None
    v.launches += 1
    return product(x, w, big)


# ------------------------------------------------------------------------------------------------- before the first prompt
def boot_rows(k: int, device: Any, n: int = 0) -> torch.Tensor:
    """[n, k] BF16 rows as a prompt's look to a product: columns of very different size, a few far above all others (the verdict is relative to an exact computation on the same rows)."""
    g = torch.Generator(device="cpu").manual_seed(k)
    x = torch.randn(int(n) or TEST_ROWS, int(k), generator=g) * torch.exp(0.7 * torch.randn(int(k), generator=g))
    x[:, 5::701] *= 30.0
    return x.to(device=device, dtype=torch.bfloat16)


def _room() -> int:
    """Bytes a test can take: what the card can really still give (formhp_card_room: not the free blocks the pools and the recorded graphs keep to themselves). Unreadable = none."""
    if not torch.cuda.is_available():
        return 1 << 62
    from flliper.srt.formhp_card_room import available_bytes

    return int(available_bytes() or 0)


def decide_at_boot() -> int:
    """qwen-1224: every marked shape judged and timed before the server answers anybody (qsa.rows_prewarm.run_boot_prewarm, beside the other prompt kernels). A shape the boot has no room for, or whose test could
    not be run, stays open for the first wide pass, as before. -> shapes decided. Never raises."""
    done = 0
    try:
        if way() == "0" or not boot_on() or _capturing():
            return 0
        for ref in list(MARKED):
            layer = ref()
            w = getattr(layer, "weight", None)
            if w is None or not _on_card(w) or w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_contiguous():
                continue
            key = (int(w.device.index or 0), int(w.shape[0]), int(w.shape[1]))
            if key in VERDICTS:
                continue
            room = _room()
            if room < BOOT_ROOM:
                logger.warning("%s N=%d K=%d not judged at the boot: %d MiB to work in, %d wanted -- the first wide pass does it", TAG, key[1], key[2], room >> 20, BOOT_ROOM >> 20)
                continue
            v = VERDICTS[key] = Verdict()
            decide(v, boot_rows(key[2], w.device), w)
            if v.broke:
                del VERDICTS[key]                                              # asked again by the first wide pass, where the room is another one
                continue
            done += 1
    except Exception as exc:  # noqa: BLE001 -- the first wide pass decides what is left
        logger.warning("%s the boot's test ended early (%s: %s) -- the first wide pass decides what is left", TAG, type(exc).__name__, exc)
    return done


# ------------------------------------------------------------------------------------------------- the card's verdict
def rounded(x: torch.Tensor, w: torch.Tensor, fold: int = K.FOLD) -> torch.Tensor:
    """What the kernels' own roundings alone make of ``x`` [M, K] x ``w`` [N, K]^T: the rows scaled to 1 <= max < 2 and both operands in FP16, sixteen products at a time added exactly and the sum
    rounded to FP16, every ``fold`` products added up in FP32, the result rounded to BF16 -- in FP64, nothing else rounded."""
    h = lambda t: t.to(torch.float16).double()  # noqa: E731
    big = x.float().abs().amax(1, keepdim=True)
    back = torch.exp2(torch.floor(torch.log2(big.clamp_min(2.0 ** -126)))).double()
    a, b, k = h((x.double() / back).float()), h(w.float()), int(x.shape[1])
    total = torch.zeros((int(x.shape[0]), int(w.shape[0])), dtype=torch.float32, device=x.device)
    for at in range(0, k, fold):
        acc = torch.zeros_like(total, dtype=torch.float64)
        for j in range(at, min(k, at + fold), 16):
            acc = h((acc + a[:, j:j + 16] @ b[:, j:j + 16].t()).float())
        total = total + acc.float()
    return (total.double() * back).float().to(torch.bfloat16)


def errors(y: torch.Tensor, want: torch.Tensor, unit: torch.Tensor) -> Tuple[int, float, float, float]:
    e = (y.double() - want) / unit
    return e.numel(), float(e.pow(2).sum()), float(e.sum()), float(e.abs().max())


class Pool:
    def __init__(self) -> None:
        self.n, self.sq, self.sum, self.far = 0, 0.0, 0.0, 0.0

    def add(self, e: Tuple[int, float, float, float]) -> None:
        self.n, self.sq, self.sum, self.far = self.n + e[0], self.sq + e[1], self.sum + e[2], max(self.far, e[3])

    rms = property(lambda self: (self.sq / max(1, self.n)) ** 0.5)
    mean = property(lambda self: self.sum / max(1, self.n))

    def line(self) -> str:
        return f"rms={self.rms:.4f} mean={self.mean:+.4f} largest={self.far:.2f}"


def judge(x: torch.Tensor, w: torch.Tensor, way_: Any, cols: int = TEST_COLS) -> Tuple[Optional[str], str]:
    """(why the product ``way_(x, w)`` is not as exact as its own roundings let it be, or None; the figures). The unit is what one rounding to BF16 is off by, taken over the output's row: a value that
    cancels out keeps the size of the others."""
    got, cu = way_(x, w), torch.nn.functional.linear(x, w)
    if not bool(torch.isfinite(got.float()).all()):
        return "values are not finite", ""
    new, own, today = Pool(), Pool(), Pool()
    xd = x.double()
    for at in range(0, int(w.shape[0]), cols):
        part = w[at: at + cols]
        want = xd @ part.double().t()
        unit = (want.pow(2).mean(1, keepdim=True).sqrt() * 2.0 ** -9).clamp_min(1e-300)
        for pool, y in ((new, got[:, at: at + cols]), (own, rounded(x, part)), (today, cu[:, at: at + cols])):
            pool.add(errors(y, want, unit))
    said = f"errors in units of the row's own rounding: {new.line()}; an exact computation with the same roundings {own.line()}; cuBLAS {today.line()}"
    if new.rms > OVER * own.rms or new.far > FAR_OVER * own.far or abs(new.mean) > abs(own.mean) + 6.0 * own.rms / max(1, new.n) ** 0.5 + 0.01:
        return f"less exact than its own roundings let it be (allowed {OVER} times the root mean square, {FAR_OVER} times the largest)", said
    return None, said


def timing(x: torch.Tensor, w: torch.Tensor, big: float, card: Any = None, widths: Sequence[int] = TIME_ROWS) -> Tuple[List[Cell], str]:
    """The race: both ways in turn, each without a pause -- at the card's power limit what one product takes behind a pause says nothing."""
    from flliper.srt.layers.formhp_card_timer import TorchCard, sustained_us

    cells, said, card = [], [], TorchCard(x.device) if card is None else card
    for n in widths:
        rows = x[torch.arange(n, device=x.device) % int(x.shape[0])]
        old, new = sustained_us((lambda: torch.nn.functional.linear(rows, w), lambda: product(rows, w, big)), card)
        cells.append(Cell(n, old, new))
        f = lambda v: "?" if v is None else f"{v / 1e3:.3f}"  # noqa: E731
        said.append(f"rows={n} cuBLAS {f(old)} ms new {f(new)} -> {'NEW' if cells[-1].new else 'cuBLAS'}")
        del rows
    return cells, "; ".join(said)


def decide(v: Verdict, x: torch.Tensor, w: torch.Tensor) -> None:
    n, k = int(w.shape[0]), int(w.shape[1])
    v.ok = False
    with torch.no_grad():
        try:
            from flliper.srt.layers.hc_read_prompt import _formb_peer

            big = wmax_of(w)
            v.why = ("a stage card of the pipeline prefill (not built there)" if _formb_peer() else K.unfit(x.device, n, k, big)) or ""
            if v.why:
                logger.warning("%s N=%d K=%d OFF: %s -> cuBLAS", TAG, n, k, v.why)
                return
            rows = x[torch.linspace(0, int(x.shape[0]) - 1, min(TEST_ROWS, int(x.shape[0])), device=x.device).long()]
            why, said = judge(rows, w, lambda a, b: product(a, b, big))
            v.ok, v.why = why is None, why or said
            (logger.info if v.ok else logger.error)("%s N=%d K=%d self-test %s (%s)", TAG, n, k, "PASSED" if v.ok else f"FAILED: {why} -> cuBLAS", said)
            if v.ok:
                v.cells, said = timing(x, w, big)
                logger.info("%s N=%d K=%d a product in a row of them without a pause: %s", TAG, n, k, said)
        except Exception as exc:  # noqa: BLE001 -- cuBLAS is always there
            v.ok, v.why, v.broke = False, f"{type(exc).__name__}: {exc}", True
            logger.error("%s N=%d K=%d could not be judged (%s) -> cuBLAS", TAG, n, k, v.why)
        finally:
            if x.is_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()                                       # the test's rows go back before the next stage of the boot looks at the card
