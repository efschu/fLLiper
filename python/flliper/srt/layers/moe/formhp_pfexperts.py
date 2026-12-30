# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-PFEXPERTS): a tier's routed experts over a prompt's rows through a kernel of their own (jit_kernel/experts_prompt_w4a16), on the 5090 and on the 3080s.

What ran: Marlin's two products over ALL ten pairs of a row, a sub-chunk of 2048 rows a call. A tier owns 20 - 30 % of them, 32 pairs an expert on a 3080, and Marlin multiplies whole tiles of 64;
its second cache is zeroed before and summed after, 100 MB each way. Run 9a82c284cd (23.12.2026, 14 042 rows): 230 ms on the 5090 (85 TFLOPS of 252), 629 ms on a 3080 (23 of 59).

The new kernel: only this tier's pairs, sorted by expert; an expert's last tile multiplies only the groups of 16 rows that hold one; FP16 sums folded into FP32 every 64 values of K; the
activation inside the first product; nothing zeroed. Same operands (W4A16: the activations keep their BF16 digits), same meaning, the same two caches.

THE BOOT DECIDES, each card for itself: the arena's own experts against an FP32 form, beside Marlin on the same rows, by the tolerance contract; then both kernels' CARD time at a few widths with
pairs spread as in the operation. A call takes the one that was faster at the width nearest to its own. A failure of any kind keeps Marlin, with an ERROR line.
``FLLIPER_FORMHP_PFEXPERTS`` (also in the switch file, read at every call; what a graph has recorded stays): auto (default) | 1 = every width once it passed | 0 = Marlin.

A SHORT PASS, TOO (nemochonk-1224). A follow-up question brings some 170 rows, and from 65 to 255 rows both ways missed it: the decode window's one start ends at 64, this kernel began at 256. Marlin's chain
of many launches cost the 5090's thread 26 to 30 ms a pass there, 14 to 16 at 301 to 1 000 rows (16m, 24.12.2026, FORMHP-PFPY host_tier), and in such a pass everything waits for the thread. So the narrow
widths (:data:`NARROW_ROWS`) have a race of their own: the tier's call as the window makes it, both ways in turn WITHOUT A PAUSE -- then the slower of the thread and the card sets the time of a call. No race
won, no new kernel there. ``FLLIPER_FORMHP_PFEXPERTS_MIN_ROWS`` (65; 256 = as before; also in the switch file).

TWO ARENAS IN ONE CALL (FORMHP-COLD-BESIDE). A wide pass streams the experts nobody holds from host RAM and computed them in calls of their own behind the card's own ones: seven more a layer, a tenth
of the pairs, half the time of an own call. Start 12b (23.12.2026), a pass of 13 000 - 16 000 rows: 62 - 130 ms of the 5090 and 53 - 75 of its host thread. With ``beside`` an id from the arena's number
of places on is one of the streamed block (``formhp_marlin_grouped.Beside``). The start of the host card tests it over the arenas of two layers and races both forms WITHOUT A PAUSE
(two kernels that won alone lost at 400 W); only the winner is taken. ``FLLIPER_FORMHP_COLD_BESIDE`` (switch file, every window): auto (default) | 1 = once it passed | 0 = in calls of their own.

Fremdprojekte: Marlin (IST-DASLab / vLLM, Apache-2.0: the layout, the frame), Basalt v0.10.0 (MIT: persistent blocks that walk the call's items, the grouping on the card); Basalt's own prompt
experts for NVFP4 round the activations to FP4 (src/prefill/moe_fp4.cu) and are no choice here (W4A16)."""
from __future__ import annotations

import contextlib
import logging
import math
import os
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.jit_kernel import experts_prompt_w4a16 as K

logger = logging.getLogger(__name__)

TAG = "FORMHP-PFEXPERTS"
ENV = "FLLIPER_FORMHP_PFEXPERTS"
TAG_TWO = "FORMHP-COLD-BESIDE"
ENV_TWO = "FLLIPER_FORMHP_COLD_BESIDE"
#: the race of the two forms: streamed experts a layer and their share of a row's places (start 12b: 22 - 78 a layer, the coldest ones), rows of a sub-chunk
COLD_EXPERTS, COLD_SHARE = 32, 0.03
ENV_MIN = "FLLIPER_FORMHP_PFEXPERTS_MIN_ROWS"
#: rows of a call below which Marlin computes it (a decode window has at most 64); from WIDE_ROWS on it is a wide pass's sub-chunk
MIN_ROWS, WIDE_ROWS = 65, 256
TEST_ROWS, TEST_EXPERTS = 600, 9
TIME_ROWS = (512, 1024, 2048)
#: the short pass: the widths of its race and of its self-test, this card's share of a row's places there (16m: 60 % of the lookups the 5090, 16 % a 3080), the race's burst and what of it is not counted
NARROW_ROWS, NARROW_TEST_ROWS = (96, 192), 100
HOST_NARROW, PEER_NARROW = 0.6, 0.16
NARROW_BURST_S, NARROW_SETTLE_S = 0.12, 0.04
#: how much farther out than Marlin where Marlin itself is outside the contract
USE_SLACK, MEAN_SLACK = 1.25, 1.10
#: the share of a row's places that is this card's in a wide pass (FORMHP-PFTIER, run 9a82c284cd: 29.4 % the 5090, 22.0 and 21.8 % the 3080s)
HOST_SHARE, PEER_SHARE = 0.29, 0.22
#: bytes a row the boot's look at the kernels holds, beside what stays free
BOOT_BYTES_PER_ROW, FREE_MIB = 170_000, 400


class Cell(NamedTuple):
    rows: int
    marlin_us: Optional[float]
    new_us: Optional[float]

    @property
    def new(self) -> bool:
        return self.new_us is not None and (self.marlin_us is None or self.new_us < self.marlin_us)


class PromptState:
    """One verdict a process: a rank drives one card, all its layers have one shape."""

    ok: Optional[bool] = None      # None = not looked at yet
    why: str = ""
    cells: List[Cell] = []
    narrow: List[Cell] = []        # the short pass's widths, both ways as the window calls them; empty = not judged: Marlin
    calls: int = 0                 # calls the new kernel has computed
    two: Optional[bool] = None     # over two arenas: None = not looked at (a card that streams nothing), else whether it may
    two_why: str = ""
    two_us: Tuple[Optional[float], Optional[float]] = (None, None)      # a sub-chunk's own and streamed experts without a pause: in calls of their own, in one
    two_calls: int = 0


#: a held scratch's tables (its caches are shared by the calls of one stream, and so are these): device, bytes -> the tensor; a graph keeps the one it recorded
_HELD: Dict[Tuple[str, int], torch.Tensor] = {}


def reset_for_tests() -> None:
    global _FORCED
    PromptState.ok, PromptState.why, PromptState.cells, PromptState.narrow, PromptState.calls, _FORCED = None, "", [], [], 0, None
    PromptState.two, PromptState.two_why, PromptState.two_us, PromptState.two_calls = None, "", (None, None), 0
    _HELD.clear()


def way(name: str = ENV) -> str:
    try:
        from flliper.srt.environ import envs

        v = str(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(name, "auto")
    v = v.strip().lower()
    return "0" if v in ("0", "off", "false", "no", "marlin") else "1" if v in ("1", "on", "true", "yes") else "auto"


def cell_for(rows: int, cells: Sequence[Cell]) -> Optional[Cell]:
    """The measured width nearest to ``rows`` (by ratio)."""
    return min(cells, key=lambda c: abs(math.log(rows / c.rows))) if cells and rows > 0 else None


def min_rows() -> int:
    try:
        from flliper.srt.environ import envs

        n = int(getattr(envs, ENV_MIN).get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        n = MIN_ROWS
    return max(MIN_ROWS, n)


#: only while a race runs (at construction, before anybody computes): True = the new kernel, False = Marlin, whatever the verdict
_FORCED: Optional[bool] = None


@contextlib.contextmanager
def _only(new: bool):
    global _FORCED
    old, _FORCED = _FORCED, bool(new)
    try:
        yield
    finally:
        _FORCED = old


def takes(rows: int) -> bool:
    """Does the new kernel compute a call of ``rows`` rows now."""
    if _FORCED is not None:
        return _FORCED and rows >= MIN_ROWS
    st, w = PromptState, way()
    if st.ok is not True or w == "0" or rows < min_rows():
        return False
    if rows < WIDE_ROWS:
        c = cell_for(rows, st.narrow)
        return c is not None and (w == "1" or c.new)
    c = cell_for(rows, st.cells)
    return w == "1" or c is None or c.new


def takes_beside(rows: int) -> bool:
    """Does one call of ``rows`` rows compute this card's own experts and a streamed block now."""
    st, w = PromptState, way(ENV_TWO)
    if st.two is not True or w == "0" or rows < WIDE_ROWS or not takes(rows):
        return False
    apart, one = st.two_us
    return w == "1" or (one is not None and apart is not None and one < apart)


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA: no capture
        return False


def rooms(rows: int, topk: int, experts: int, k: int, i: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(table, h, y): the caches Marlin would take, out of the held scratch where there is one; the tables beside them, held as well."""
    from flliper.srt.layers.moe.formhp_peer_scratch import take_caches

    lanes, need = rows * topk, K.table_bytes(rows, topk, experts)
    held = take_caches(lanes * k, lanes * i, dtype, device)
    if held is None:
        return (torch.empty(need, dtype=torch.uint8, device=device), torch.empty((lanes, i), dtype=dtype, device=device), torch.empty((lanes, k), dtype=dtype, device=device))
    size = 1 << max(16, (need - 1).bit_length())
    table = _HELD.get((str(device), size))
    if table is None:
        table = _HELD[(str(device), size)] = torch.empty(size, dtype=torch.uint8, device=device)
    return table, held[1].view(lanes, i), held[0].view(lanes, k)


def compute(x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, block: Any = None) -> torch.Tensor:
    rows, topk, e = int(x.shape[0]), int(ids.shape[1]), int(arena.w13.shape[0]) + (int(block.w13.shape[0]) if block is not None else 0)
    table, h, y = rooms(rows, topk, e, int(arena.w13.shape[1]) * 16, int(arena.w2.shape[1]) * 16, x.dtype, x.device)
    ids, weight = ids.contiguous(), weight.to(torch.float32).contiguous()
    if block is None:
        K.run(x, arena, ids, weight, table, h, y, out)
    else:
        K.run_beside(x, arena, block, ids, weight, table, h, y, out)
    return out


def maybe(x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, *, out_fp32: bool, add: Any, scaling: Optional[float], inplace: bool, beside: Any = None) -> Optional[torch.Tensor]:
    """The tier's partial through the new kernel -- [T, H] in x's dtype, or in FP32 plus ``add`` (a tensor or a thunk) --, or None = Marlin computes this call. ``beside``
    (``formhp_marlin_grouped.Beside``): the ids from ``beside.first`` on are places of ``beside.block``; None then = the caller computes the two apart."""
    rows = int(x.shape[0])
    if rows < MIN_ROWS or PromptState.ok is not True or not takes(rows) or scaling not in (None, 1.0) or x.dtype != torch.bfloat16:
        return None
    if K.unfit_block(arena) is not None or not x.is_contiguous():
        return None
    if beside is not None and (not takes_beside(rows) or int(beside.first) != int(arena.w13.shape[0]) or K.unfit_beside(arena, beside.block) is not None):
        return None
    try:
        out = compute(x, arena, ids, weight, torch.empty(x.shape, dtype=torch.float32, device=x.device) if out_fp32 else x if inplace else torch.empty_like(x), beside.block if beside is not None else None)
    except Exception as exc:  # noqa: BLE001 -- refused before its last launch: x is as it was, Marlin computes this call and every one after it
        from flliper.srt.distributed.device_communicators.barlink_abort_gate import is_poison_error

        if is_poison_error(exc):
            raise
        if beside is not None:
            PromptState.two, PromptState.two_why = False, f"{type(exc).__name__}: {exc}"
            logger.error("%s raised (%s) at %d rows -> the streamed experts in calls of their own from here on", TAG_TWO, PromptState.two_why, rows)
            return None
        PromptState.ok, PromptState.why = False, f"{type(exc).__name__}: {exc}"
        logger.error("%s raised (%s) at %d rows -> Marlin from here on", TAG, PromptState.why, rows)
        return None
    PromptState.calls += 1
    PromptState.two_calls += beside is not None
    more = add() if callable(add) else add      # (a thunk may have nothing to add: no shared expert, or the window's tail adds it)
    if more is not None:
        out += more
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------- the boot
def rows_as_in_operation(rows: int, slots: Sequence[int], topk: int, hidden: int, share: float, device: Any, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x, ids, weight): every place is this tier's with probability ``share``; the experts' popularity falls as 1 / (rank + 3) -- 2048 rows on 58 experts of the 5090: half of them under 60 pairs,
    the first 630 (run 9a82c284cd: 50 and 1960) --, none twice in a row's places."""
    g = torch.Generator(device=device).manual_seed(seed)
    s = torch.as_tensor(list(slots), dtype=torch.int32, device=device)
    u = torch.rand((rows, len(slots)), generator=g, device=device).clamp_(1e-9, 1 - 1e-7)
    score = -torch.log(torch.arange(len(slots), device=device, dtype=torch.float32) + 3.0)[None] - torch.log(-torch.log(u))
    k = min(topk, len(slots))
    pick = s[torch.topk(score, k, dim=1).indices]
    ids = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    ids[:, :k] = torch.where(torch.rand((rows, k), generator=g, device=device) < share, pick, torch.full_like(pick, -1))
    weight = torch.softmax(torch.randn((rows, topk), generator=g, device=device), dim=1)
    x = (torch.randn((rows, hidden), generator=g, device=device) * torch.exp(torch.randn((rows, 1), generator=g, device=device))).to(torch.bfloat16)
    return x, ids, weight


def selftest(arena: Any, slots: Sequence[int], topk: int, device: Any, marlin: Callable, rows: int) -> Tuple[bool, str]:
    """A few of the arena's experts, one with many pairs, one with a single one: inside the tolerance contract against the FP32 form, or, where Marlin is not, no farther out than Marlin."""
    from flliper.srt.layers import hc_mix_fp8_fused as fm

    step = max(1, len(slots) // TEST_EXPERTS)
    some = list(slots)[::step][:TEST_EXPERTS]
    x, ids, weight = rows_as_in_operation(rows, some, topk, int(arena.w13.shape[1]) * 16, 0.4, device, 1223)
    lone = some[-1]                                                                # exactly one pair for the last one, in the last row
    ids[ids == lone] = -1
    ids[rows - 1, topk - 1] = lone
    want, terms = K.reference(x, arena, ids, weight, dtype=torch.float32)
    want, terms = want.to(torch.bfloat16), terms.float()
    got = compute(x, arena, ids, torch.where(ids >= 0, weight, torch.full_like(weight, float("nan"))), torch.empty_like(x))
    wide = compute(x, arena, ids, weight, torch.empty(x.shape, dtype=torch.float32, device=x.device))
    old = marlin(x, ids, weight)
    if not bool(torch.isfinite(got).all()) or not bool(torch.isfinite(wide).all()):
        return False, "not finite"
    dead = ~(ids >= 0).any(1)
    if bool((got[dead] != 0).any()) or bool((wide[dead] != 0).any()):
        return False, "a row without a pair here is not zero"
    if bool((wide.to(torch.bfloat16) != got).any()) and float((wide - got.float()).abs().max()) > float(got.float().abs().max()) * 2.0 ** -7:
        return False, "the FP32 result is not the BF16 one"
    e, r = fm.ErrStats(got, want, terms), fm.ErrStats(old, want, terms)
    if not e.use <= 1.0 and not (e.use <= USE_SLACK * r.use and e.mean_abs <= MEAN_SLACK * r.mean_abs):
        return False, f"{e.line()}; Marlin {r.line()}"
    return True, f"rows={rows} experts={len(some)} pairs={int((ids >= 0).sum())} tol_use={e.use:.3f} (Marlin {r.use:.3f}) mean_abs={e.mean_abs:.2e} ({r.mean_abs:.2e})"


def timing(arena: Any, slots: Sequence[int], topk: int, share: float, device: Any, marlin: Callable, widths: Sequence[int], card: Any = None) -> Tuple[List[Cell], str]:
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us

    cells, said = [], []
    card = TorchCard(device) if card is None else card
    for n in widths:
        x, ids, weight = rows_as_in_operation(n, slots, topk, int(arena.w13.shape[1]) * 16, share, device, 5 + n)
        out = torch.empty_like(x)
        old = launch_us(lambda: marlin(x, ids, weight), card, reps=9, warmup=1)
        new = launch_us(lambda: compute(x, arena, ids, weight, out), card, reps=9, warmup=1)
        cells.append(Cell(n, old, new))
        f = lambda v: "?" if v is None else f"{v / 1e3:.3f}"  # noqa: E731
        rate = "" if not new else f" ({9.83e-6 * int((ids >= 0).sum()) * int(arena.w13.shape[1]) * int(arena.w2.shape[1]) / 6400 / new * 1e6:.0f} TFLOPS)"
        said.append(f"rows={n} pairs={int((ids >= 0).sum())} Marlin {f(old)} ms new {f(new)}{rate} -> {'NEW' if cells[-1].new else 'Marlin'}")
    return cells, "; ".join(said)


def race_narrow(tier: Callable, slots: Sequence[int], topk: int, hidden: int, share: float, device: Any, max_rows: int, card: Any = None) -> Tuple[List[Cell], str]:
    """A short pass's call as the window makes it (``tier(x, places, weights)``), by Marlin and by the new kernel in turn without a pause: microseconds a call, the thread's or the card's, whichever is
    slower."""
    from flliper.srt.layers.formhp_card_timer import TorchCard, sustained_us

    cells, said, card = [], [], TorchCard(device) if card is None else card
    for n in NARROW_ROWS:
        if n > max_rows:
            continue
        x, ids, weight = rows_as_in_operation(n, slots, topk, hidden, share, device, 5 + n)
        weight = torch.where(ids >= 0, weight, torch.zeros_like(weight))

        def by(new: bool) -> None:
            with _only(new):
                tier(x, ids, weight)

        old, new = sustained_us([lambda: by(False), lambda: by(True)], card, burst_s=NARROW_BURST_S, settle_s=NARROW_SETTLE_S)
        if old is None or new is None:
            continue
        cells.append(Cell(n, old, new))
        said.append(f"rows={n} pairs={int((ids >= 0).sum())} Marlin {old:.0f} us new {new:.0f} -> {'NEW' if cells[-1].new else 'Marlin'}")
    return cells, "; ".join(said)


class TwoRows(NamedTuple):
    """A sub-chunk of a wide pass on the card that streams: its own places, the streamed block's places, both as one call has them."""

    x: torch.Tensor
    weight: torch.Tensor
    own: torch.Tensor
    cold: torch.Tensor
    both: torch.Tensor


def two_rows(rows: int, slots: Sequence[int], cold: Sequence[int], first: int, topk: int, hidden: int, share: float, cold_share: float, device: Any, seed: int) -> TwoRows:
    x, own, weight = rows_as_in_operation(rows, slots, topk, hidden, share, device, seed)
    _x, other, _w = rows_as_in_operation(rows, cold, topk, 16, cold_share / max(1e-6, 1.0 - share), device, seed + 1)
    other = torch.where(own < 0, other, torch.full_like(other, -1))
    return TwoRows(x, weight, own, other, torch.where(other >= 0, other + int(first), own))


def selftest_beside(arena: Any, slots: Sequence[int], block: Any, cold: Sequence[int], topk: int, device: Any, rows: int) -> Tuple[bool, str]:
    """Experts of two layers in one call: inside the tolerance contract against the FP32 form of each, or no farther out than the same kernel in two calls. A call that mixes the arenas up computes
    another layer's experts."""
    from flliper.srt.layers import hc_mix_fp8_fused as fm

    pick = lambda v: list(v)[:: max(1, len(v) // TEST_EXPERTS)][:TEST_EXPERTS]  # noqa: E731
    r = two_rows(rows, pick(slots), pick(cold), int(arena.w13.shape[0]), topk, int(arena.w13.shape[1]) * 16, 0.4, 0.2, device, 2312)
    (a, ma), (b, mb) = (K.reference(r.x, z, i, r.weight, dtype=torch.float32) for z, i in ((arena, r.own), (block, r.cold)))
    want, terms = (a + b).to(torch.bfloat16), (ma + mb).float()
    fp32 = lambda: torch.empty(r.x.shape, dtype=torch.float32, device=r.x.device)  # noqa: E731
    one = compute(r.x, arena, r.both, torch.where(r.both >= 0, r.weight, torch.full_like(r.weight, float("nan"))), fp32(), block)
    two = compute(r.x, arena, r.own, r.weight, fp32()) + compute(r.x, block, r.cold, r.weight, fp32())
    if not bool(torch.isfinite(one).all()):
        return False, "not finite"
    dead = ~(r.both >= 0).any(1)
    if bool((one[dead] != 0).any()):
        return False, "a row without a pair here is not zero"
    e, t = fm.ErrStats(one.to(torch.bfloat16), want, terms), fm.ErrStats(two.to(torch.bfloat16), want, terms)
    if not e.use <= 1.0 and not (e.use <= USE_SLACK * t.use and e.mean_abs <= MEAN_SLACK * t.mean_abs):
        return False, f"{e.line()}; in two calls {t.line()}"
    return True, f"rows={rows} own pairs={int((r.own >= 0).sum())} streamed={int((r.cold >= 0).sum())} tol_use={e.use:.3f} (in two calls {t.use:.3f})"


def race_beside(arena: Any, slots: Sequence[int], block: Any, cold: Sequence[int], topk: int, share: float, device: Any, rows: int, card: Any = None) -> Tuple[Tuple[Optional[float], Optional[float]], str]:
    """One sub-chunk as the cold stream had it computed (the own experts, the streamed ones, their sum into the pass's) against one call, in turn and without a pause."""
    from flliper.srt.layers.formhp_card_timer import TorchCard, sustained_us

    card = TorchCard(device) if card is None else card
    r = two_rows(rows, slots, list(cold)[:COLD_EXPERTS], int(arena.w13.shape[0]), topk, int(arena.w13.shape[1]) * 16, share, COLD_SHARE, device, 77)
    out, total = (torch.zeros(r.x.shape, dtype=torch.float32, device=r.x.device) for _ in range(2))

    def apart() -> None:
        compute(r.x, arena, r.own, r.weight, out)
        total.add_(compute(r.x, block, r.cold, r.weight, torch.empty_like(r.x)).to(torch.float32))

    a, o = sustained_us([apart, lambda: compute(r.x, arena, r.both, r.weight, out, block)], card)
    f = lambda v: "?" if v is None else f"{v / 1e3:.3f}"  # noqa: E731
    return (a, o), (f"{rows} rows, {len(slots)} own experts with {int((r.own >= 0).sum())} pairs, {min(len(cold), COLD_EXPERTS)} streamed with {int((r.cold >= 0).sum())}, without a pause: in calls of their "
                    f"own {f(a)} ms, in one {f(o)} -> {'IN ONE' if a and o and o < a else 'APART'}")


def boot_beside(arena: Any, slots: Sequence[int], block: Any, cold: Sequence[int], *, topk: int, share: float, max_rows: int, device: Any, card: Any = None) -> Optional[bool]:
    """The host card's verdict about one call over its own arena and a streamed block, after :func:`boot`; ``block`` = the filled front of another layer's arena. Never raises."""
    st, device = PromptState, torch.device(device)
    if st.two is not None:
        return st.two
    if way(ENV_TWO) == "0" or st.ok is not True:
        st.two, st.two_why = False, f"{ENV_TWO}=0 at the boot" if way(ENV_TWO) == "0" else "the kernel itself is off"
        logger.warning("%s OFF: %s -> the streamed experts in calls of their own", TAG_TWO, st.two_why)
        return False
    with torch.no_grad():
        try:
            why = K.unfit_beside(arena, block) or (None if len(slots) >= 2 and len(cold) >= 2 else f"{len(slots)} and {len(cold)} filled places")
            rows = min(max(TIME_ROWS), int(max_rows))
            if why is None and device.type == "cuda":
                from flliper.srt.formhp_card_room import available_bytes

                free = int(available_bytes(device) or 0) - (FREE_MIB << 20)
                if rows * BOOT_BYTES_PER_ROW > free:
                    why = f"no room for the look at it ({rows * BOOT_BYTES_PER_ROW >> 20} MiB needed, {max(0, free) >> 20} there)"
            if why is not None:
                st.two, st.two_why = False, why
                logger.warning("%s OFF: %s -> the streamed experts in calls of their own", TAG_TWO, why)
                return False
            ok, why = selftest_beside(arena, slots, block, cold, topk, device, min(TEST_ROWS, max_rows))
            st.two, st.two_why = bool(ok), why
            (logger.info if ok else logger.error)("%s self-test %s (%s)", TAG_TWO, "PASSED" if ok else "FAILED -> the streamed experts in calls of their own", why)
            if ok:
                st.two_us, said = race_beside(arena, slots, block, cold, topk, share, device, rows, card)
                logger.info("%s %s", TAG_TWO, said)
        except Exception as exc:  # noqa: BLE001 -- the two calls are always there
            st.two, st.two_why = False, f"{type(exc).__name__}: {exc}"
            logger.error("%s could not be judged (%s) -> the streamed experts in calls of their own", TAG_TWO, st.two_why)
        finally:
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    return st.two


def boot_narrow(arena: Any, slots: Sequence[int], *, topk: int, share: float, max_rows: int, marlin: Callable, tier: Callable) -> bool:
    """The short pass's verdict, after :func:`boot`. Never raises; without one Marlin computes such a pass as before."""
    st, device = PromptState, arena.w13.device
    if st.ok is not True:
        return False
    with torch.no_grad():
        try:
            ok, why = selftest(arena, slots, topk, device, marlin, NARROW_TEST_ROWS)
            if ok:
                st.narrow, why = race_narrow(tier, slots, topk, int(arena.w13.shape[1]) * 16, share, device, max_rows)
            (logger.info if ok else logger.error)("%s a short pass's call without a pause, the thread's time or the card's: %s", TAG, (why or "nothing could be timed -> Marlin") if ok else f"self-test FAILED -> Marlin ({why})")
        except Exception as exc:  # noqa: BLE001 -- Marlin is always there
            st.narrow = []
            logger.error("%s the short pass could not be judged (%s: %s) -> Marlin there", TAG, type(exc).__name__, exc)
        finally:
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    return bool(st.narrow)


def _filled(arena: Any) -> List[int]:
    """The arena's places that are memory and hold an expert."""
    from flliper.srt.layers.moe.formhp_exprec import mapped_slots

    n = mapped_slots(arena)
    gs = torch.stack((arena.gs13[:n].reshape(-1).float(), arena.gs2[:n].reshape(-1).float()))
    return torch.nonzero((torch.isfinite(gs) & (gs > 0)).all(0)).reshape(-1).tolist()


def front(arena: Any, places: int) -> Any:
    """The first ``places`` places of an arena, as a block of its own (views)."""
    import dataclasses

    from flliper.srt.layers.quantization.nvfp4_expert_layouts import MARLIN_BLOCK_FIELDS

    return dataclasses.replace(arena, **{f: getattr(arena, f)[:places] for f in MARLIN_BLOCK_FIELDS if getattr(arena, f, None) is not None})


def at_construction(experts: Any, *, topk: int, share: float, max_rows: int, scratch: Any = None, streams: bool = False) -> Optional[bool]:
    """construct_rank's one line: :func:`boot` on the first layer's arena, over the places that are memory and hold an expert; ``scratch`` = a peer's held caches (its pieces' scope: the calls here
    run on another stream than the windows and must not pin it); ``streams`` = this card streams experts from host RAM: :func:`boot_beside` with the second layer's as the block. Never raises."""
    try:
        from flliper.srt.layers.moe import formhp_marlin_grouped as mg

        blocks = getattr(getattr(experts, "arenas", None), "blocks", None) or {}
        if not blocks:
            return None
        arena = blocks[min(blocks)]
        if K.unfit_block(arena) is not None:                                       # another expert format: this kernel says nothing about it
            logger.info("%s not for these experts (%s) -> Marlin", TAG, K.unfit_block(arena))
            return None
        slots = _filled(arena)

        def marlin(x, ids, weight):
            return mg._old_chain(x, arena, ids, weight, mg.check_marlin_call(x, arena, ids, weight, "filtered"), None, False, None)

        with contextlib.ExitStack() as hold:
            if scratch is not None:
                hold.enter_context(scratch.piece_scope())
                hold.enter_context(scratch.active())
            ok = boot(arena, slots, topk=int(topk), share=float(share), max_rows=int(max_rows), marlin=marlin, device=arena.w13.device)
            boot_narrow(arena, slots, topk=int(topk), share=HOST_NARROW if streams else PEER_NARROW, max_rows=int(max_rows), marlin=marlin, tier=lambda x, i, w: experts(min(blocks), x, i, w))
            if streams and len(blocks) > 1:
                second = blocks[sorted(blocks)[1]]
                cold = [s for s in _filled(second) if s < 2 * COLD_EXPERTS]        # its front: with the arena's own places fewer than 1024
                boot_beside(arena, slots, front(second, 2 * COLD_EXPERTS), cold, topk=int(topk), share=float(share), max_rows=int(max_rows), device=arena.w13.device)
            return ok
    except Exception as exc:  # noqa: BLE001 -- Marlin is always there
        logger.error("%s could not be looked at (%s: %s) -> Marlin", TAG, type(exc).__name__, exc)
        return None


def boot(arena: Any, slots: Sequence[int], *, topk: int, share: float, max_rows: int, marlin: Callable, device: Any) -> Optional[bool]:
    """At construction, the arena filled, before a window or a graph: the verdict of this card. ``slots``: places of ``arena`` that hold an expert. Never raises. -> the verdict."""
    st, device = PromptState, torch.device(device)
    if way() == "0" and st.ok is None:
        logger.warning("%s OFF: %s=0 at the boot (not judged: the switch file cannot turn it on) -> Marlin", TAG, ENV)
        st.ok, st.why = False, "off at the boot"
        return False
    if st.ok is not None:
        return st.ok
    with torch.no_grad():
        try:
            why = K.unfit(arena, device)
            if why is None and len(slots) < 2:
                why = f"{len(slots)} filled places in the arena's layer"
            widths = [w for w in TIME_ROWS if w <= max_rows]
            if why is None and device.type == "cuda":
                from flliper.srt.formhp_card_room import available_bytes

                free = int(available_bytes(device) or 0) - (FREE_MIB << 20)
                widths = [w for w in widths if w * BOOT_BYTES_PER_ROW <= free]
                if TEST_ROWS * BOOT_BYTES_PER_ROW > free:
                    why = f"no room for the look at it ({TEST_ROWS * BOOT_BYTES_PER_ROW >> 20} MiB needed, {max(0, free) >> 20} there)"
            if why is not None:
                st.ok, st.why = False, why
                logger.warning("%s OFF: %s -> Marlin", TAG, why)
                return False
            ok, why = selftest(arena, slots, topk, device, marlin, min(TEST_ROWS, max_rows))
            st.ok, st.why = bool(ok), why
            (logger.info if ok else logger.error)("%s self-test %s (%s)", TAG, "PASSED" if ok else "FAILED -> Marlin", why)
            if ok:
                st.cells, said = timing(arena, slots, topk, share, device, marlin, widths)
                logger.info("%s a tier's experts over a sub-chunk, card time: %s", TAG, said or "no width fits")
                if not any(c.new_us is not None and c.marlin_us is not None for c in st.cells):
                    st.cells = []
                    logger.error("%s no width could be timed: the new kernel serves every width UNTIMED (%s=0 = Marlin)", TAG, ENV)
        except Exception as exc:  # noqa: BLE001 -- Marlin is always there
            st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
            logger.error("%s could not be judged (%s) -> Marlin", TAG, st.why)
        finally:
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    return st.ok
