# SPDX-License-Identifier: Apache-2.0
"""v100-1223 (FORMHP-WINDOW-ONE): a tier's experts of a decode window in ONE kernel start (jit_kernel/experts_window_w4a16), on the 3080s and on the 5090.

What runs without it: align, first product, activation, second product, sum -- six starts for the Qwen (formhp_moe_lean), more for the Mistral's kind of experts (fused_marlin_moe). Start 13 of 23.12.,
one session: 55.7 us of a 3080 for 29 us of weights, 61 us of the 5090 for 19. What a start costs and what each product loses while it fills and empties the card is the rest.

THE BOOT DECIDES, each card for itself, before a window is recorded: the kernel against an FP64 form of the arena's own bits, then both ways in recorded graphs that go through the card's layers, with rows
spread as in the operation. A window takes the way that was faster at the row count nearest to its own. A failure of any kind keeps today's chain, with an ERROR line.
``FLLIPER_FORMHP_WINDOW_ONE``: auto (default) | 1 = every window once it passed | 0 = today's chain. Read when a window is recorded: a recorded graph keeps its way until the next start.
``FLLIPER_FORMHP_WINDOW_ONE_UPTO`` (a search, empty by default; read at the start): the border is set, not measured -- a card whose race moved it by a few rows is not the card that is to be
looked for (:func:`pinned`).

Fremdprojekte: Basalt v0.10.0 (MIT) and ingine-batch (Apache-2.0) for the tile, Marlin (Apache-2.0) for the packing; what is taken from whom stands in the kernel's head. Basalt's own decode experts need
sm_90 instructions and another layout of the weights."""
from __future__ import annotations

import contextlib
import logging
import math
import os
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.jit_kernel import experts_window_w4a16 as K

logger = logging.getLogger(__name__)

TAG = "FORMHP-WINDOW-ONE"
ENV = "FLLIPER_FORMHP_WINDOW_ONE"
UPTO_ENV = "FLLIPER_FORMHP_WINDOW_ONE_UPTO"
MAX_ROWS = K.MAX_ROWS
RACE_ROWS = (1, 2, 4, 8, 16, 32, 64)
#: windows a recorded graph of the race holds (each on another layer's experts), and how often it is replayed
PASSES, REPLAYS = 16, 7
#: share of a row's places that is this card's in a DECODE round (FORMHP-TIER-HITS of 24.12.2026: the Qwen's start 16a over 23 920 rounds 69.5 % the 5090 and 13.6 % each 3080, the Mistral's c28 over
#: 2 004 rounds 77 % and 11 to 12 %). Until then the shares of a prompt's pass stood here, 30 and 25 %: the 5090 was timed with less than half of its experts, a 3080 with twice its own, and the row
#: count from which a 3080 goes back to today's chain was that of another load.
HOST_SHARE, PEER_SHARE = 0.70, 0.13
#: a recorded window has room for so many sessions; a session's rows lie one behind the other and ask for much the same experts. With SAME of what a row draws taken over from its session's first row eight
#: rows name 32 experts of the 5090 (independent rows: 46); the server counted 30 (GRAPHCLOCK host_experts_med)
SESSIONS, SAME = 8, 0.5
#: the largest deviation from FP64 in units of the terms' magnitudes: the activations carry 11 bits, everything else more (the CPU bench: 1.3e-4 at most; today's chain rounds them to 8)
LIMIT = 2.0 ** -10


class Cell(NamedTuple):
    rows: int
    chain_us: float
    one_us: float
    experts: float = 0.0                       # different ones a window, on this card

    @property
    def one(self) -> bool:
        return self.one_us < self.chain_us


class State:
    """One verdict a process: a rank drives one card, all its layers have one shape."""

    ok: Optional[bool] = None                  # None = not looked at
    why: str = ""
    shape: Optional[K.Shape] = None
    cells: List[Cell] = []
    counters: Optional[torch.Tensor] = None    # of the recorded windows: they run one after the other, as the lean chain's lock workspace has it
    aside: bool = False                        # today's chain is being asked for (the race)
    upto: Optional[int] = None                 # the rows up to which this card takes it, whatever the race says (UPTO_ENV)


def reset_for_tests() -> None:
    State.ok, State.why, State.shape, State.cells, State.counters, State.aside, State.upto = None, "", None, [], None, False, None


def pinned(rank: Optional[int]) -> Optional[int]:
    """What ``FLLIPER_FORMHP_WINDOW_ONE_UPTO`` says for the card of ``rank``: the row count up to which a window takes the one start. ``45,64,45`` = the ranks 0, 1 and 2; an empty place, a rank
    behind the last one or no value = the race decides. Anything that is no row count is refused: a start that is to repeat another one must not measure instead."""
    said = _said(UPTO_ENV, "").strip()
    places = said.split(",") if said else []
    try:
        upto = [None if not p.strip() else int(p) for p in places]
        if any(n is not None and not 0 <= n <= MAX_ROWS for n in upto):
            raise ValueError
    except ValueError:
        raise ValueError(f"{UPTO_ENV}={said!r}: a row count from 0 to {MAX_ROWS} for each rank, divided by commas (45,64,45), an empty place where the race decides") from None
    return upto[rank] if rank is not None and 0 <= int(rank) < len(upto) else None


def _said(name: str, default: str) -> str:
    try:
        from flliper.srt.environ import envs

        return str(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        return os.environ.get(name, default)


def way() -> str:
    v = _said(ENV, "auto").strip().lower()
    return "0" if v in ("0", "off", "false", "no") else "1" if v in ("1", "on", "true", "yes", "all") else "auto"


def takes(rows: int) -> bool:
    """Does the one start compute a window of ``rows`` rows recorded now."""
    st, w = State, way()
    if st.ok is not True or st.aside or w == "0" or not 0 < rows <= MAX_ROWS:
        return False
    if st.upto is not None:
        return rows <= st.upto
    if w == "1" or not st.cells:
        return True
    return min(st.cells, key=lambda c: abs(math.log(rows / c.rows))).one


@contextlib.contextmanager
def aside():
    """Inside: today's chain computes every window."""
    was, State.aside = State.aside, True
    try:
        yield
    finally:
        State.aside = was


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA: no capture
        return False


def _kind() -> Any:
    from flliper.srt.expfmt.entry import current_kind

    return current_kind()


def compute(shape: K.Shape, x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, *, blocks: int = 0) -> torch.Tensor:
    """The partial, FP32 [T, H]. A recorded window counts on the counters all of them share, an eager one on its own."""
    rows, topk = int(ids.shape[0]), int(ids.shape[1])
    h = torch.empty((rows * topk, shape.i), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((rows, shape.k), dtype=torch.float32, device=x.device)
    recorded = _capturing() and State.counters is not None
    counters = State.counters if recorded else torch.zeros(K.words(rows, topk), dtype=torch.int64, device=x.device)
    K.run(shape, x, arena, ids, weight, h, counters, out, blocks)
    return out


def maybe(x: torch.Tensor, arena: Any, ids: torch.Tensor, weight: torch.Tensor, *, out_fp32: bool, add: Any, scaling: Optional[float], own: bool = False) -> Optional[torch.Tensor]:
    """The tier's partial of a window through the one start, or None = today's chain computes this call. FP32 plus ``add`` (a tensor or a thunk) with ``out_fp32``; else in x's dtype, or, where the
    caller takes the pass's ``own`` precision, the FP32 sums as they are."""
    rows = int(x.shape[0])
    if State.ok is not True or not takes(rows) or scaling not in (None, 1.0) or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return None
    if int(ids.shape[1]) > K.MAX_TOPK or K.shape_of(arena, _kind()) != State.shape:
        return None
    if _capturing() and State.counters is None:
        return None
    out = compute(State.shape, x, arena, ids.contiguous(), weight.to(torch.float32).contiguous())
    more = add() if callable(add) else add      # (a window without a shared expert: its thunk ends the experts' time and has nothing to add)
    if more is not None:
        out += more
    return out if out_fp32 or own else out.to(x.dtype)


# ----------------------------------------------------------------------------------------------------------------------------------------------- the boot
def as_in_operation(rows: int, places: Sequence[int], topk: int, hidden: int, share: float, device: Any, seed: int, session: int = 1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x, ids, weight): every place of a row is this card's with probability ``share``; the experts' popularity falls as 1 / (rank + 3), none twice in a row (formhp_pfexperts.rows_as_in_operation).
    ``session``: so many rows behind each other are one session's (:data:`SAME`)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.as_tensor(list(places), dtype=torch.int32)
    s = s[torch.randperm(s.numel(), generator=g)]
    u = torch.rand((rows, s.numel()), generator=g).clamp_(1e-9, 1 - 1e-7)
    if session > 1:
        u = torch.where(torch.rand(u.shape, generator=g) < SAME, u[torch.arange(rows) // session * session], u)
    score = -torch.log(torch.arange(s.numel(), dtype=torch.float32) + 3.0)[None] - torch.log(-torch.log(u))
    k = min(topk, s.numel())
    pick = s[torch.topk(score, k, dim=1).indices]
    ids = torch.full((rows, topk), -1, dtype=torch.int32)
    ids[:, :k] = torch.where(torch.rand((rows, k), generator=g) < share, pick, torch.full_like(pick, -1))
    weight = torch.where(ids >= 0, torch.softmax(torch.randn((rows, topk), generator=g), dim=1), torch.zeros(()))
    x = (torch.randn((rows, hidden), generator=g) * torch.exp(0.5 * torch.randn((rows, 1), generator=g))).to(torch.bfloat16)
    return x.to(device), ids.to(device), weight.to(device)


def deviation(got: torch.Tensor, want: torch.Tensor, terms: torch.Tensor) -> float:
    """The largest one in units of the terms' magnitudes; infinite where something is not finite or a row without an expert here is not zero."""
    if not bool(torch.isfinite(got).all()) or bool((got[terms.sum(1) == 0] != 0).any()):
        return float("inf")
    return float(((got.double() - want).abs() / terms.clamp(min=1e-30)).max())


def selftest(shape: K.Shape, arena: Any, places: Sequence[int], topk: int, device: Any, chain: Callable, blocks: int = 0) -> Tuple[bool, str]:
    """Against the FP64 form of the arena's bits, eager and recorded: a row, a session, every place here, an expert that needs several packs, rows without an expert, no expert at all."""
    some = list(places)[:: max(1, len(places) // 12)][:12]
    worst, old, recorded = 0.0, 0.0, None
    for n, (rows, share) in enumerate(((1, 1.0), (8, 0.25), (8, 1.0), (MAX_ROWS, 0.3), (20, 0.5), (8, 0.0))):
        x, ids, weight = as_in_operation(rows, some, topk, shape.k, share, device, 1223 + n)
        if rows == 20:                                                             # three packs of one expert, and rows nobody here serves
            ids[ids == some[0]] = -1
            ids[:, 0] = some[0]
            ids[17:] = -1
            weight = torch.where(ids >= 0, weight + 0.01, torch.zeros_like(weight))
        want, terms = K.reference(shape, x, arena, ids, weight)
        e = deviation(compute(shape, x, arena, ids, weight, blocks=blocks), want, terms)
        if not e < LIMIT:
            return False, f"{rows} rows, {share:.0%} of the places here: a deviation of {e:.2e} from FP64 (limit {LIMIT:.2e})"
        worst, old = max(worst, e), max(old, deviation(chain(x, arena, ids, weight, None).float(), want, terms))
        if rows == 8 and share == 1.0 and device.type == "cuda":                   # the same window out of a graph, three times: the counters go on from replay to replay
            from flliper.srt.layers.moe.formhp_marlin_grouped import _CudaCapture

            card = _CudaCapture(device)
            replay, out = card.capture(lambda: [compute(shape, x, arena, ids, weight, blocks=blocks) for _ in range(2)])
            for _ in range(3):
                for o in out:
                    o.fill_(float("nan"))
                replay()
                card.sync()
                recorded = max(deviation(o, want, terms) for o in out)
                if not recorded < LIMIT:
                    return False, f"out of a recorded graph: a deviation of {recorded:.2e} (limit {LIMIT:.2e}), counters {State.counters[:3].tolist()}"
            card.close()
    return True, f"largest deviation from FP64 {worst:.1e} of {LIMIT:.1e} (today's chain {old:.1e}){'' if recorded is None else f', recorded {recorded:.1e}'}"


def race(shape: K.Shape, arenas: Sequence[Any], places: Sequence[Sequence[int]], topk: int, share: float, device: Any, chain: Callable, rows: Sequence[int], *, added: bool, blocks: int = 0,
         card: Any = None, session: int = 1) -> List[Cell]:
    """us a window, today's chain and the one start, each in a graph of :data:`PASSES` windows on one layer after the other (their weights cold). ``added``: the host's window, a second partial on top.
    The two graphs take turns: a 3080 under its power limit slows down within a millisecond, and what was timed second lost up to 24 % against itself (card probe, 23.12.)."""
    from flliper.srt.layers.moe.formhp_marlin_grouped import _CudaCapture

    def medians(replays: Sequence[Callable]) -> List[float]:
        n = len(replays)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(n * REPLAYS + 1)]
        for replay in replays:
            replay()
        for i, e in enumerate(ev):
            e.record()
            if i < n * REPLAYS:
                replays[i % n]()
        ev[-1].synchronize()
        took = [a.elapsed_time(b) for a, b in zip(ev, ev[1:])]
        return [sorted(took[i::n])[REPLAYS // 2] * 1e3 / PASSES for i in range(n)]

    cells = []
    for t in rows:
        draws = [(arenas[i % len(arenas)], *as_in_operation(t, places[i % len(arenas)], topk, shape.k, share, device, 31 * t + i, session)) for i in range(PASSES)]
        extra = torch.ones((t, shape.k), dtype=torch.bfloat16, device=device) if added else None

        def one(x, arena, ids, weight, extra):
            out = compute(shape, x, arena, ids, weight, blocks=blocks)
            return out if extra is None else out.add_(extra)

        graphs = [_CudaCapture(device) if card is None else card(device) for _ in range(2)]
        taped = [g.capture(lambda f=form: [f(x, a, ids, w, extra) for a, x, ids, w in draws]) for g, form in zip(graphs, (chain, one))]
        cells.append(Cell(t, *medians([replay for replay, _out in taped]), sum(int(torch.unique(ids[ids >= 0]).numel()) for _a, _x, ids, _w in draws) / PASSES))
        del taped
        for g in graphs:
            g.close()
    return cells


def _filled(arena: Any) -> List[int]:
    """The arena's places that are memory and hold an expert."""
    try:
        from flliper.srt.layers.moe.formhp_exprec import mapped_slots

        n = int(mapped_slots(arena))
    except Exception:  # noqa: BLE001 -- a line without places that are not mapped
        n = int(arena.w13.shape[0])
    if n <= 0:
        return []
    ok = torch.ones(n, dtype=torch.bool, device=arena.s13.device)
    for f in ("gs13", "gs2"):
        g = getattr(arena, f, None)
        if g is not None:
            g = g[:n].reshape(n, -1).float()
            ok &= (torch.isfinite(g) & (g > 0)).all(1)
    for f in ("s13", "s2"):                                                        # a place never written: every scale zero
        ok &= getattr(arena, f)[:n, 0].reshape(n, -1).view(torch.uint8).ne(0).any(1)
    return torch.nonzero(ok).reshape(-1).tolist()


def _ranges(rows: Sequence[int]) -> str:
    return ", ".join(str(r) for r in rows) if rows else "none"


def at_construction(experts: Any, *, host: bool, topk: int, max_rows: int, rank: Optional[int] = None) -> Optional[bool]:
    """construct_rank: the arenas are full, no window is recorded yet. Raises for nothing but a border that is none (:func:`pinned`). -> the verdict."""
    State.upto = pinned(rank)
    try:
        from flliper.srt.layers.moe import formhp_marlin_grouped as mg

        blocks = getattr(getattr(experts, "arenas", None), "blocks", None) or {}
        arenas = [blocks[l] for l in sorted(blocks)]
        if not arenas or State.ok is not None:
            return State.ok
        kind = _kind()

        def chain(x, arena, ids, weight, add):
            with aside():
                return mg.marlin_masked_moe(x, arena, ids, weight, mode=getattr(experts, "mode", None), masked_weights=True, out_fp32=host, add=add)

        return boot(arenas, kind, topk=int(topk), max_rows=int(max_rows), share=HOST_SHARE if host else PEER_SHARE, added=bool(host), chain=chain, device=arenas[0].w13.device)
    except Exception as exc:  # noqa: BLE001 -- today's chain is always there
        State.ok, State.why = False, f"{type(exc).__name__}: {exc}"
        logger.error("%s could not be looked at (%s) -> today's chain", TAG, State.why)
        return False


def boot(arenas: Sequence[Any], kind: Any, *, topk: int, max_rows: int, share: float, added: bool, chain: Callable, device: Any) -> bool:
    st, device = State, torch.device(device)
    shape = K.shape_of(arenas[0], kind)
    why = f"{ENV}=0" if way() == "0" else shape if isinstance(shape, str) else K.unfit_device(device) or (f"{topk} experts a row" if topk > K.MAX_TOPK else None)
    if why is not None:
        st.ok, st.why = False, why
        logger.warning("%s OFF: %s -> today's chain", TAG, why)
        return False
    with torch.no_grad():
        try:
            layers = [a for a in arenas if K.shape_of(a, kind) == shape][:PASSES]
            places = [_filled(a) for a in layers]
            layers, places = [a for a, p in zip(layers, places) if len(p) >= 2], [p for p in places if len(p) >= 2]
            if not layers:
                st.ok, st.why = False, "no layer holds two experts"
                logger.warning("%s OFF: %s -> today's chain", TAG, st.why)
                return False
            K.load(shape)
            st.shape, st.counters = shape, torch.zeros(K.words(MAX_ROWS, K.MAX_TOPK), dtype=torch.int64, device=device)
            ok, why = selftest(shape, layers[0], places[0], topk, device, chain)
            if ok:
                st.cells = race(shape, layers, places, topk, share, device, chain, [r for r in RACE_ROWS if r <= max(8, max_rows)], added=added,
                                session=max(1, max_rows // SESSIONS))
            st.ok, st.why = bool(ok), why
        except Exception as exc:  # noqa: BLE001 -- today's chain is always there
            st.ok, st.why = False, f"{type(exc).__name__}: {exc}"
        finally:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()                                           # the graphs' pools and the reference's matrices: nobody has booked them
    if not st.ok:
        st.cells, st.counters = [], None
        logger.error("%s self-test FAILED -> today's chain (%s)", TAG, st.why)
        return False
    on = [r for r in range(1, max(8, max_rows) + 1) if takes(r)]
    logger.info("%s %s: %s in one start instead of today's chain, %s; us a window, today -> one start: %s; %s (%s=0 = today's chain)", TAG,
                "ON at every row count" if len(on) == max(8, max_rows) else f"ON at rows {_ranges(on)}" if on else "nowhere the faster",
                "this card's experts" + (" and the sum with the shared one" if added else "") + (f" (the border is SET, not measured: {UPTO_ENV}, {st.upto} rows on this card)" if st.upto is not None else ""), shape, ", ".join(f"{c.rows} rows {c.chain_us:.1f} -> {c.one_us:.1f}" + (f" ({c.experts:.0f} experts)" if c.experts else "") for c in st.cells), st.why, ENV)
    return True
