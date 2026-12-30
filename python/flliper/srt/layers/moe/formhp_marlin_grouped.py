# SPDX-License-Identifier: Apache-2.0
"""Marlin masked-id grouped call over ONE tier's experts (design nf-formb-design-1025.md section 3.1 s4/s5, WP15).

In Form B every GPU tier (host card, peer1, peer2) holds a stack of Marlin experts (its arena: ``S``
slots, :class:`~flliper.srt.layers.quantization.nvfp4_expert_layouts.MarlinExpertBlock`) and the router's
top-k ids are LOGICAL. ``formhp_classify_kernel`` turns them into per-tier masked id lists
(``ids_by_tier[t]``: arena slot where the lookup belongs to tier ``t``, ``-1`` elsewhere). This module is
the call that consumes one such list:

    partial_t = marlin_masked_moe(x, arena_t, ids_by_tier[t], topk_weights)

``fused_marlin_moe`` runs only over the experts of the local tier. Four forms of the call (``mode``):

* ``"filtered"`` (DEFAULT since 26.10.): the upstream EP mask (``filtered_lanes``): ``moe_align_block_size`` puts -1 lanes
  in blocks with expert id -1 and the Marlin kernels skip those blocks, the second GEMM's cache being zeroed first. The
  25.10. Form B GPU window (formb-gpu-window-1025.md, section "(1)") measured that ``compact`` never beats it: 2.0-3.7x
  slower at decode in a graph with the torch align, a tie at T<=8 with the formhp-s Triton align and a loss from T=32 up,
  and 0-30 % slower at prefill sizes; so the default is the fast one everywhere, with no token threshold.
* ``"auto"`` (opt-in via ``FLLIPER_FORMHP_MARLIN_CALL=auto``): ``compact`` for windows of up to
  ``FLLIPER_FORMHP_MARLIN_COMPACT_MAX_TOKENS`` (8) tokens, ``filtered`` for larger ones, and ``compact`` only while the
  one-program Triton align runs (see ``resolve_mode``); the A/B form of the compact call.
* ``"compact"`` (formhp-n 25.10.): ``fused_marlin_moe(..., compact_lanes=True)`` -- the aligned
  structure (``formhp_compact_align.compact_align``) is built from the live lanes only, so it holds exactly the
  blocks of the PRESENT experts; lanes with id -1 get no block, nothing for the GEMMs to step over. The Marlin
  GEMMs address the arena by ``expert_ids[block]`` (no weight gather, no copy). The 25.10. GPU window found the
  masked form below costs as much as the full call at decode (a ~250-275 us floor, compact == masked within
  0.5 %), so compact is neutral there and drops the -1 blocks from the structure. Results equal the masked form
  bit for bit on the CPU emulation (test_formhp_marlin_compact_n.py).
* ``"zero_row"``: fallback for a runner without the skip: unserved lanes point at slot 0 with weight 0 (every
  lane still runs through the GEMMs).

The partial outputs of the tiers sum to the full MoE output (each lookup is in exactly one tier; tested against
a dense reference in test_formhp_marlin_grouped_wp15.py). ``FLLIPER_FORMHP_MARLIN_CALL`` selects the form (default ``filtered``).

``wave_inputs`` is the compacted form for the prefill scratch: the tier's unique experts of a chunk
(``TierWindow.uniq_slot``) and the per-lookup rank in that list (``compact_by_tier``), so a scratch of
``capacity`` experts converted from the arena (``nvfp4_expert_layout_kernels.marlin_to_native_gpu(arena,
ids=slots)``) is addressed with ``compact_ids`` instead of arena slots. The number of unique experts is
bounded by the tier capacity, so the slice is static (graph safe).

``check_marlin_call`` validates the call's shapes without running anything (works on ``meta`` tensors):
the CPU gate for the GPU call.
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import LEAN_MAX_ABS_FRAC, LEAN_REL_L2_MAX, lean_close, tol_pair  # noqa: F401  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import dataclasses
import os
import weakref
from typing import Any, NamedTuple, Optional, Tuple

import torch

from flliper.srt.layers.moe import filtered_lanes
from flliper.srt.layers.quantization.nvfp4_expert_layouts import MARLIN_TILE, MarlinExpertBlock

#: resolved lazily; tests (and GPU-less shape checks) replace it with a stub of the same signature
FUSED_MARLIN_MOE = None
#: formhp-pfmarlin-1028: the op's Python body (fused_marlin_moe_impl), called directly when FLLIPER_FORMHP_MARLIN_DIRECT
FUSED_MARLIN_IMPL = None

MODES = ("auto", "compact", "filtered", "zero_row")

#: form of the tier call when ``mode`` is not given: filtered (-1 mask, DEFAULT: the fastest form at decode and prefill on
#: both card types, 25.10. window) | auto (compact up to COMPACT_MAX_TOKENS_ENV tokens, else filtered) | compact (present
#: experts only) | zero_row (slot-0 weight-0 fallback)
MARLIN_CALL_ENV = "FLLIPER_FORMHP_MARLIN_CALL"
DEFAULT_MODE = "filtered"
#: ``auto`` (opt-in; not the default): windows of at most this many tokens (decode / verify / draft) take the compact form; larger ones (prefill
#: chunks) take ``filtered``. 25.10. window (5090, real fused_marlin_moe, 134-expert tier): at decode every form sits on
#: the same ~250-275 us floor (compact == masked within 0.5 %); at prefill sizes ``filtered`` is 1.4-2.2x faster than
#: ``zero_row`` (2285 vs 4950 us at T=8192). The compact form has no prefill measurement of its own yet
#: (tools/formhp_marlin_call_bench.py has it), so prefill stays on the measured ``filtered`` until it is.
COMPACT_MAX_TOKENS_ENV = "FLLIPER_FORMHP_MARLIN_COMPACT_MAX_TOKENS"
#: Default 8 (formhp-s GPU window 25.10., formb-gpu-window-1025.md "formhp-s"; Triton align 6.2 us on the 5090 / 6.9 us on
#: the 3080 at T=4, bit-identical): compact ties filtered at T<=8 but loses from T=32 up (+9.6 us 5090 / +16 us 3080; dead
#: tier 28.8 vs 16.5 us). A DFlash2 window at bs1 is 4 tokens, so it still runs compact; prefill and larger batches filtered.
DEFAULT_COMPACT_MAX_TOKENS = 8


def resolve_mode(mode: Optional[str] = None, tokens: Optional[int] = None, slots: Optional[int] = None) -> str:
    """The concrete form of a call: ``mode`` as given, else the env knob, else :data:`DEFAULT_MODE`; ``auto`` picks
    compact for ``tokens`` <= the threshold and ``filtered`` above (``tokens`` None = compact). Validated by name.
    formhp-s guard: ``auto`` takes compact only while the fast one-program align is what ``compact_align`` will run
    (``slots`` known and beyond the Triton limit, or ``FLLIPER_FORMHP_COMPACT_ALIGN=torch``, -> ``filtered``): the
    ~15-launch torch reference made compact lose 2-3.7x at decode in the 25.10. window."""
    if mode is None:
        mode = os.environ.get(MARLIN_CALL_ENV, DEFAULT_MODE) or DEFAULT_MODE
    if mode not in MODES:
        raise MarlinCallError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "auto":
        raw = os.environ.get(COMPACT_MAX_TOKENS_ENV, "")
        limit = int(raw) if raw.strip() else DEFAULT_COMPACT_MAX_TOKENS  # "0" is a real value: pins decode to filtered
        mode = "compact" if tokens is None or tokens <= limit else "filtered"
        if mode == "compact" and not _fast_align(slots):
            mode = "filtered"
    return mode


def _fast_align(slots: Optional[int]) -> bool:
    from flliper.srt.layers.moe import formhp_compact_align as CA

    if os.environ.get(CA.COMPACT_ALIGN_ENV, "") == "torch":
        return False
    return slots is None or CA.triton_supported(slots)


#: qwen-uebertrag-1223: rows of a call from which formhp_pfexperts is asked (its MIN_ROWS; a decode window never gets here; nemochonk-1224: a short pass does)
PROMPT_ROWS = 65


#: v100-1223: rows of a call up to which formhp_window_one is asked (its MAX_ROWS, a decode window)
WINDOW_ROWS = 64


class MarlinCallError(ValueError):
    """The grouped Marlin call's inputs violate the contract."""


class Beside(NamedTuple):
    """qwen-1223 (FORMHP-COLD-BESIDE): a second block of experts in a tier call, of any format -- a prefill pass's experts from host RAM beside the card's own. The call's ids from ``first`` (the
    number of places of the tier's arena) on are places of ``block``."""

    block: Any
    first: int


@dataclasses.dataclass(frozen=True)
class MarlinCallPlan:
    tokens: int
    topk: int
    slots: int
    hidden: int
    inter: int
    mode: str
    block_size_m: int  # what fused_marlin_moe will pick for these shapes (informational)
    output_shape: Tuple[int, int]


def _block_size_m(m: int, topk: int, e: int) -> int:
    for bs in (8, 16, 32, 48, 64):
        if m * topk / e / bs < 0.9:
            return bs
    return 64


#: formhp-pfmarlin-1028: id(arena) -> (weakref(arena), hidden, weakrefs of its six tensors) whose contract passed; a field re-assigned
#: to another tensor re-checks. WEAK references only (formb162, e1f63c8ee: TP1 OOM -- the peer converts every cold wave
#: into a FRESH MarlinExpertBlock and passes it here; strong references kept every converted wave on the card); an entry leaves
#: the cache when its arena dies.
_ARENA_OK: dict = {}


def _remember_arena(arena: MarlinExpertBlock, h: int, ts) -> None:
    key = id(arena)

    def _gone(ref, key=key):
        ent = _ARENA_OK.get(key)
        if ent is not None and ent[0] is ref:  # not a newer arena that took the same id
            _ARENA_OK.pop(key, None)

    try:
        _ARENA_OK[key] = (weakref.ref(arena, _gone), h, tuple(weakref.ref(t) for t in ts))
    except TypeError:  # an arena (or a field) without weakref support: not cached, checked per call as before
        _ARENA_OK.pop(key, None)


def _check_arena(arena: MarlinExpertBlock, h: int) -> None:
    """The arena half of :func:`check_marlin_call` (shapes / dtypes of the Marlin blocks against ``h``); raises MarlinCallError.
    formhp-expfmt-1030: the contract is the arena's expert format's (``ExpertFormat.check_marlin_block``: group, scale dtype,
    global scale yes/no -- NVFP4 fp8 / 16 + gs; INT4 g128 bf16 / 128, no gs), read from the arena itself."""
    from flliper.srt import formhp_expert_format as _ef

    if arena.hidden != h:
        raise MarlinCallError(f"arena hidden {arena.hidden} != hidden_states {h}")
    try:
        fmt = _ef.format_of_marlin_block(arena)
    except _ef.ExpertFormatError as exc:
        raise MarlinCallError(str(exc)) from exc
    why = fmt.check_marlin_block(arena, h)
    if why is not None:
        raise MarlinCallError(why)


def check_marlin_call(
    hidden_states: torch.Tensor,
    arena: MarlinExpertBlock,
    ids_local: torch.Tensor,
    topk_weights: torch.Tensor,
    mode: Optional[str] = None,
) -> MarlinCallPlan:
    """Shape/dtype contract of :func:`marlin_masked_moe`; no kernel, no data access (meta tensors work)."""
    if mode is not None and mode not in MODES:
        raise MarlinCallError(f"mode must be one of {MODES}, got {mode!r}")
    if hidden_states.dim() != 2:
        raise MarlinCallError(f"hidden_states must be [T, H], got {tuple(hidden_states.shape)}")
    if hidden_states.dtype not in (torch.bfloat16, torch.float16):
        raise MarlinCallError(f"hidden_states must be bf16/fp16, got {hidden_states.dtype}")
    t, h = hidden_states.shape
    mode = resolve_mode(mode, t, arena.num_experts)
    if ids_local.dim() != 2 or ids_local.shape[0] != t:
        raise MarlinCallError(f"ids_local must be [T={t}, k], got {tuple(ids_local.shape)}")
    if ids_local.dtype != torch.int32:
        raise MarlinCallError(f"ids_local must be int32 (ids_by_tier of the classify kernel), got {ids_local.dtype}")
    if tuple(topk_weights.shape) != tuple(ids_local.shape):
        raise MarlinCallError(f"topk_weights {tuple(topk_weights.shape)} != ids_local {tuple(ids_local.shape)}")
    s = arena.num_experts
    # formhp-pfmarlin-1028: the arena's shape / dtype contract is a property of the arena (fixed at boot; swaps write in place),
    # checked once per arena object instead of on each of the ~200 calls a prefill round makes per card; a failing arena is never
    # remembered, so it raises on every call. The per-call checks (h, ids, weights) stay above.
    ts = tuple(t for t in (arena.w13, arena.w2, arena.s13, arena.s2, arena.gs13, arena.gs2) if t is not None)  # expfmt: no gs = INT4
    ent = _ARENA_OK.get(id(arena))
    if (ent is None or ent[0]() is not arena or ent[1] != h or len(ent[2]) != len(ts)
            or any(r() is not t for r, t in zip(ent[2], ts))):
        _check_arena(arena, h)
        _remember_arena(arena, h, ts)
    inter = arena.inter
    k = ids_local.shape[1]
    return MarlinCallPlan(t, k, s, h, inter, mode, _block_size_m(t, k, max(s, 1)), (t, h))


def _direct_on(hidden_states: Optional[torch.Tensor] = None) -> bool:
    """formhp-pfmarlin-1028 ``FLLIPER_FORMHP_MARLIN_DIRECT`` (default on): the tier calls the op's Python body directly -- the
    custom op (``torch.ops.flliper.fused_marlin_moe``) boxed ~16 keyword arguments through the dispatcher into the Python
    fallback and back, ~40 us a call with the GIL held (measured on meta tensors: 52 us, 14.5 of them the fake's empty_like), ~200
    calls a prefill round per card. Under torch.compile the op stays (it is what makes the call opaque to dynamo)."""
    v = os.environ.get("FLLIPER_FORMHP_MARLIN_DIRECT", "1").strip().lower()
    if v in ("0", "false", "off", "no"):
        return False
    if hidden_states is not None and hidden_states.device.type != "cuda":
        return False  # meta / CPU contract calls keep the op (its fake impl); the body only runs on a card
    try:
        return not torch.compiler.is_compiling()
    except Exception:  # noqa: BLE001 -- an older torch: no compile check, the direct call
        return True


def _resolve_fused(hidden_states: Optional[torch.Tensor] = None):
    global FUSED_MARLIN_MOE, FUSED_MARLIN_IMPL
    if _direct_on(hidden_states):
        if FUSED_MARLIN_IMPL is None:
            from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as _fm

            FUSED_MARLIN_IMPL = _fm.fused_marlin_moe_impl
        return FUSED_MARLIN_IMPL
    if FUSED_MARLIN_MOE is None:
        from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

        FUSED_MARLIN_MOE = fused_marlin_moe
    return FUSED_MARLIN_MOE


#: formhp-moewin-1029: the lean chain's boot self-test verdict (None = not run yet, True = within tolerance on this card, False = off)
_LEAN = {"ok": None, "why": ""}


def lean_selftest_reset() -> None:
    _LEAN["ok"], _LEAN["why"] = None, ""


def _widen_add(out: torch.Tensor, add) -> torch.Tensor:
    """The host total of the old chain: ``part.to(float32)`` (MarlinTierExperts) ``+ shared.to(float32)`` (the window)."""
    a = add() if callable(add) else add
    part = out.to(torch.float32)
    return (part if a is None else part + a.to(torch.float32)).contiguous()


def lean_lane_masks(k: int):
    """formhp-leanlane-1031: the lane masks of the self-test's MIXED rows (True = the lane's expert sits in THIS tier), a fixed list, no
    chance: every lane position dead alone (``k`` masks) and live alone (``k``), both parities, the three residues of ``lane % 3`` (what
    the host / the peers / the CPU keep of one routing when it is split three ways), both halves. Every one has a -1 lane and a live lane
    when ``k >= 3``; the all-dead and the all-live row are the callers' own fixed rows (``lean_lane_mask``)."""
    lane = torch.arange(k)
    out = []
    for i in range(k):
        out.append(lane != i)  # one -1 lane at position i
    for i in range(k):
        out.append(lane == i)  # one live lane at position i
    out += [lane % 2 == 0, lane % 2 == 1]
    out += [lane % 3 == c for c in range(3)]
    out += [lane < (k + 1) // 2, lane >= (k + 1) // 2]
    return out


def lean_lane_mask(T: int, k: int, rot: int = 0) -> torch.Tensor:
    """bool [T, k] (CPU), True = live lane. Deterministic (formhp-leanlane-1031): for ``T >= 8`` row 0 is entirely -1 and the last row
    entirely live; the other rows walk :func:`lean_lane_masks` from ``rot`` on (T = 48, k = 10: every mask of the list once); for
    ``T < 8`` every row is a mixed one (T = 1: ONE -1 lane among live ones, never the vacuous all-dead row). Every call has at least
    one -1 lane and (``T >= 2``) one live lane, whatever the data."""
    masks = lean_lane_masks(k)
    out = torch.zeros(T, k, dtype=torch.bool)
    big = T >= 8
    for r in range(T):
        if big and r == 0:
            continue
        if big and r == T - 1:
            out[r] = True
            continue
        out[r] = masks[((r - 1 if big else r) + int(rot)) % len(masks)]
    return out


def lean_lane_ids(live: torch.Tensor, slots: int, gen, dev) -> torch.Tensor:
    """int32 [T, k] on ``dev``: -1 where ``live`` is False, else arena slots dealt out BALANCED (formhp-leanlane-1031): the live lanes
    in row-major order take the slots of one random permutation round-robin, so no slot is routed more than ``ceil(live / slots)`` lanes
    (and one token never routes twice to the same slot, as top-k never does).

    Why balanced. ``moe_align_block_size`` (> 64 buckets) sorts a block's tokens by ``atomicAdd`` -- the order of an expert's tokens
    changes from launch to launch -- and Marlin's stripe partition cuts the k loop by the BLOCK's rank among the live blocks, so the same
    token gets another fp32 summation order (other bf16 bits) when it lands in the expert's second block instead of its first. An
    expert with more live lanes than ``block_size_m`` makes the lean-vs-old comparison depend on that race: formb2xx 31.10. 12:10 TP0
    (and 30.10. 21:51) failed at rows=48 with 53 (+33) of 122880 outputs in rows 36 (47), the same counts in both boots, the 1029 form
    failing as well, row 47 without any -1 lane. Uniform random slots put such an expert into ~5 % of the data sets (T = 48, slots 134).

    formhp-p3-1107: both chains call the in-tree sgl align again (the deterministic drop-in is removed), so the order of an expert's
    lanes is the atomics order and the balanced data are what keeps this bitwise lean-vs-old self-test free of that race."""
    T, k = int(live.shape[0]), int(live.shape[1])
    flat = live.reshape(-1)
    n = int(flat.sum())
    ids = torch.full((T * k,), -1, dtype=torch.int32)
    if n:
        perm = torch.randperm(max(1, int(slots)), generator=gen, device=dev).to("cpu").to(torch.int32)
        dealt = perm[torch.arange(n) % perm.numel()]
        ids[flat] = dealt
    return ids.reshape(T, k).to(dev)


def max_lanes_per_slot(ids: torch.Tensor) -> int:
    """The most live lanes any one slot carries (the -1 lanes are no block's tokens): the self-test's own check that its data cannot
    hit the sort-order race (see :func:`lean_lane_ids`) and the number its failure line names."""
    live = ids[ids >= 0]
    return int(torch.bincount(live.long()).max()) if live.numel() else 0


# formhp-p3-1107 / p2b-1107: the lean chain's tolerance PROFILE (relative L2 + largest element error) lives in the one tolerance module; re-exported here


def _lean_live_slots(arena, plan) -> int:
    """formhp-leanslots-1110 (Xid 13 in formb230v7xc5b): how many leading slots of ``arena`` the self-tests may deal ids from.

    ``plan.slots`` = ``arena.num_experts`` counts the VA-HEAD tail (slots + H rows, the tail UNMAPPED from birth, formhp_va_head) and
    the KV-elastic unmapped rows; Marlin's gemm1 loads an expert's w13 tiles with cp.async, so an id on an unmapped row is an MMU fault
    (7xc5b D.log: TP0 died in the first eager self-test, ~63 % of the lanes on slots 80..215). The bound is
    :func:`formhp_exprec.mapped_slots` (it knows both). The call's ``num_experts`` stays ``plan.slots`` (the real call's shape); only the
    DEALT ids stop at this bound. If the bound cannot be read the self-test FAILS with the reason -- there is no silent fall back to
    ``plan.slots`` (that is exactly the fault)."""
    from flliper.srt.layers.moe import formhp_exprec as _xp

    try:
        mapped = int(_xp.mapped_slots(arena))
    except Exception as exc:  # noqa: BLE001 -- named failure instead of a blind launch over unmapped rows
        raise MarlinCallError(f"FORMHP-MOE-LEAN self-test cannot read the mapped slot bound ({type(exc).__name__}: {exc})") from exc
    return max(1, min(int(plan.slots), mapped))


def _lean_wall(ids: torch.Tensor, live: int, what: str = "self-test") -> None:
    """formhp-leanslots-1110: the wall before a launch -- no dealt id may reach a slot at or above ``live`` (the mapped bound). One host
    sync, only in the self-tests (never in the round path); a named failure instead of an Xid on the card."""
    if ids.numel():
        hi = int(ids.max())
        if hi >= int(live):
            raise MarlinCallError(f"FORMHP-MOE-LEAN {what} ids reach slot {hi} >= mapped {int(live)}")


def _lean_selftest(hidden_states, arena, ids_local, plan, routed_scaling_factor, old_chain, live=None) -> bool:
    """Both chains on SYNTHETIC inputs of the call's shape (random activations, slots of this arena dealt out balanced with a FIXED -1
    pattern: :func:`lean_lane_mask` -- formhp-leanlane-1031, masked random weights, a random shared-expert add): the warm-up windows' own inputs may hold no live lane of this tier (a DRY peer
    window reads zeroed buffers), and a dead tier proves nothing. Exact bits of both forms (bf16 partial, fp32 total + add)."""
    from flliper.srt.layers.moe import formhp_moe_lean as _lean

    dev = hidden_states.device
    T, Hd = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    k = int(ids_local.shape[1])
    g = torch.Generator(device=dev).manual_seed(1029)
    h = torch.randn(T, Hd, generator=g, device=dev).to(hidden_states.dtype)
    if live is None:
        live = _lean_live_slots(arena, plan)
    # formhp-leanslots-1110: ids only from the MAPPED slots (the VA-HEAD tail / unmapped KV-elastic rows would fault); num_experts stays plan.slots
    ids = lean_lane_ids(lean_lane_mask(T, k), live, g, dev)  # formhp-leanlane-1031: fixed -1 pattern, balanced slots
    _lean_wall(ids, live, "self-test")
    w = torch.rand(T, k, generator=g, device=dev, dtype=torch.float32)
    w = torch.where(ids >= 0, w, torch.zeros_like(w))
    add = torch.randn(T, Hd, generator=g, device=dev).to(hidden_states.dtype)
    mine_b = _lean.lean_marlin_moe(h, arena, ids, w, num_experts=plan.slots, routed_scaling_factor=routed_scaling_factor)
    mine_f = _lean.lean_marlin_moe(h, arena, ids, w, num_experts=plan.slots, out_fp32=True, add=add,
                                   routed_scaling_factor=routed_scaling_factor)
    ref_b = old_chain(h, ids, w)
    ref_f = _widen_add(ref_b, add)

    return lean_close(mine_b, ref_b) and lean_close(mine_f, ref_f)


#: formhp-moelean-fix-1029: rows of the captured self-test (bs1 / bs6 verify windows of 8 rows per seat, and the single row) and replays
LEAN_CAPTURE_ROWS = (1, 8, 48)
LEAN_CAPTURE_REPLAYS = 3


class _CudaCapture:
    """CUDA-graph harness of the captured lean self-test: every graph of one test shares ONE private pool (as the server's verify graphs
    of all batch sizes share theirs, so a later graph's temporaries reuse an earlier one's freed blocks). ``capture_error_mode`` is
    thread-local: the door poller / swap lanes keep issuing CUDA calls on their threads while this thread captures. No empty_cache, no
    gc (``torch.cuda.graph`` would do both)."""

    def __init__(self, device):
        self.device = device
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream(device=device)
        self.graphs = []

    def capture(self, fn):
        g = torch.cuda.CUDAGraph()
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        # formhp-peeroom-1029: the barlink watchdog's device reads stand aside for the capture (formb190 / formb188c TP2: its status
        # copy landed in this harness's capture -- a pooled stream shared by both -- and invalidated the capture-diag graph, whose
        # private pool torch then never released). This harness captured outside parallel_state.graph_capture, the one place that
        # paused the poll.
        from flliper.srt.distributed.device_communicators import barlink_abort_gate as _gate

        with _gate.pause_polling(), torch.cuda.stream(self.stream):
            g.capture_begin(pool=self.pool, capture_error_mode="thread_local")
            try:
                out = fn()
            finally:
                g.capture_end()
        cur.wait_stream(self.stream)
        self.graphs.append(g)
        return g.replay, out

    def side_stream(self):
        return torch.cuda.Stream(device=self.device)

    def sync(self):
        torch.cuda.current_stream(self.device).synchronize()

    def close(self):
        self.sync()
        self.graphs.clear()


def _lean_capture_inputs(T, Hd, k, slots, dtype, dev, gen, *, dirty: bool):
    """Static inputs of one captured call: ``dirty`` = the dirtying graph's (NaN activations, every lane live, so every scratch row it
    touches ends NaN); else the filtered form -- the fixed -1 pattern of :func:`lean_lane_mask` (experts on the peers / the CPU), row 0
    entirely -1, the last row (T >= 8) entirely live, weights +0.0 on the -1 lanes (the window's tier inputs)."""
    h = torch.empty(T, Hd, device=dev, dtype=dtype)
    ids = torch.empty(T, k, device=dev, dtype=torch.int32)
    w = torch.empty(T, k, device=dev, dtype=torch.float32)
    add = torch.empty(T, Hd, device=dev, dtype=dtype)
    _lean_capture_fill(h, ids, w, add, slots, gen, dirty=dirty)
    return h, ids, w, add


def _lean_capture_fill(h, ids, w, add, slots, gen, *, dirty: bool, rot: int = 0) -> None:
    T, k = int(ids.shape[0]), int(ids.shape[1])
    dev = h.device
    if dirty:
        h.fill_(float("nan"))
        ids.copy_(torch.randint(0, max(1, slots), (T, k), generator=gen, device=dev, dtype=torch.int32))
        w.copy_(torch.rand(T, k, generator=gen, device=dev, dtype=torch.float32))
        add.fill_(float("nan"))
        _lean_wall(ids, slots, "capture self-test (dirty fill)")  # formhp-leanslots-1110: ``slots`` here is the MAPPED bound
        return
    h.copy_(torch.randn(T, h.shape[1], generator=gen, device=dev).to(h.dtype))
    # formhp-leanlane-1031: a FIXED -1 pattern (every lane position dead alone / live alone, parities, the three residues of lane % 3 = a
    # host / peers / CPU split of one routing, halves; row 0 all dead, last row all live; ``rot`` walks it per replay) and balanced slots
    # (no slot above ceil(live / slots) lanes): the comparison cannot depend on the chance of the data, nor on moe_align's atomics order
    i = lean_lane_ids(lean_lane_mask(T, k, rot), slots, gen, dev)
    ids.copy_(i)
    _lean_wall(ids, slots, "capture self-test")  # formhp-leanslots-1110: ``slots`` here is the MAPPED bound
    wv = torch.rand(T, k, generator=gen, device=dev, dtype=torch.float32)
    w.copy_(torch.where(i >= 0, wv, torch.zeros_like(wv)))
    add.copy_(torch.randn(T, h.shape[1], generator=gen, device=dev).to(add.dtype))


def _lean_capture_selftest(hidden_states, arena, plan, routed_scaling_factor, old_chain, *, legacy: bool = False, harness=None,
                           rows=LEAN_CAPTURE_ROWS, replays: int = LEAN_CAPTURE_REPLAYS):
    """formhp-moelean-fix-1029: the lean chain as the windows run it -- CAPTURED -- against the eager old chain, bit for bit.

    formb183 (f49a81e1a): the eager self-test passed (host T=48, peers T=1) while the captured windows decoded '!!!!' (accept 1.00; root:
    the shared expert's gate block reused across streams, formhp-sharedside-fix-1029 -- outside this call). An eager comparison proves
    nothing about the form the windows replay, so the test that gates the lean chain now also runs the captured form:
    rows 1 / 8 / 48, host total (fp32, shared expert produced on a SIDE stream and joined in the add thunk, as FORMHP-SHARED-SIDE) and
    peer partial (bf16), each one graph replayed ``replays`` times with fresh inputs copied into its static buffers; before every replay
    a dirtying graph (same shapes, captured right after it in the SAME pool, NaN activations, every lane live) is replayed, so every
    scratch block the two share starts with NaN -- a row the lean chain reads without writing it shows. Returns ``(ok, why)``.
    ``legacy`` runs the 1029 form (no cache3.zero_, ids re-read in the epilog) through the same test (diagnosis only)."""
    from flliper.srt.layers.moe import formhp_moe_lean as _lean

    dev = hidden_states.device
    if harness is None:
        if not (hidden_states.is_cuda and torch.cuda.is_available()):
            return True, "captured form not tested (no card)"
        harness = _CudaCapture(dev)
    Hd = int(hidden_states.shape[1])
    k = int(plan.topk)
    slots = int(plan.slots)  # the call's num_experts (shape of the real call)
    dtype = hidden_states.dtype
    gen = torch.Generator(device=dev).manual_seed(20261029)
    cases = 0
    try:
        # formhp-leanslots-1110: ids only from the MAPPED slots (VA-HEAD tail / unmapped KV-elastic rows fault in Marlin's cp.async B loads)
        live_slots = _lean_live_slots(arena, plan)
        for T in rows:
            for form in ("host", "peer"):
                live = _lean_capture_inputs(T, Hd, k, live_slots, dtype, dev, gen, dirty=False)
                dirt = _lean_capture_inputs(T, Hd, k, live_slots, dtype, dev, gen, dirty=True)

                def make(inp):
                    h, ids, w, add = inp

                    def fn():
                        if form == "peer":
                            return _lean.lean_marlin_moe(h, arena, ids, w, num_experts=slots,
                                                         routed_scaling_factor=routed_scaling_factor, legacy=legacy)
                        side = harness.side_stream()
                        cur = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
                        if cur is not None:
                            side.wait_stream(cur)
                            with torch.cuda.stream(side):
                                a = add.clone()  # the shared expert's output, made on the side stream
                        else:
                            a = add.clone()

                        def thunk():
                            if cur is not None:
                                cur.wait_stream(side)
                                a.record_stream(cur)
                            return a

                        return _lean.lean_marlin_moe(h, arena, ids, w, num_experts=slots, out_fp32=True, add=thunk,
                                                     routed_scaling_factor=routed_scaling_factor, legacy=legacy)

                    return fn

                # eager warm-up of this exact call first (JIT / Triton specialisations compiled and loaded outside the capture)
                make(live)()
                harness.sync()
                replay_live, out_live = harness.capture(make(live))
                replay_dirt, _ = harness.capture(make(dirt))
                for r in range(int(replays)):
                    _lean_capture_fill(*live, live_slots, gen, dirty=False, rot=r)
                    _lean_capture_fill(*dirt, live_slots, gen, dirty=True)
                    replay_dirt()
                    replay_live()
                    harness.sync()
                    h, ids, w, add = live
                    ref = old_chain(h, ids, w)
                    if form == "host":
                        ref = _widen_add(ref, add)
                    iv = torch.int32 if ref.dtype == torch.float32 else torch.int16
                    if out_live.dtype != ref.dtype or tuple(out_live.shape) != tuple(ref.shape):
                        return False, f"rows={T} {form} replay {r}: {out_live.dtype}{tuple(out_live.shape)} vs {ref.dtype}{tuple(ref.shape)}"
                    a_i, b_i = out_live.contiguous().view(iv), ref.contiguous().view(iv)
                    if not lean_close(out_live, ref):
                        bad = a_i != b_i
                        bad_rows = bad.any(dim=1)
                        dead_rows = (ids < 0).any(dim=1)
                        # formhp-leanlane-1031: what separates a lean-chain fault from the reference's own run-to-run noise -- the old
                        # chain run once more (a reference that differs from ITSELF proves nothing about the lean chain) and the most
                        # lanes one slot carries (above block_size_m the sort order of moe_align decides the bits, see lean_lane_ids)
                        try:
                            ref2 = old_chain(h, ids, w)
                            if form == "host":
                                ref2 = _widen_add(ref2, add)
                            self_diff = int((ref2.contiguous().view(iv) != b_i).sum())
                        except Exception as exc:  # noqa: BLE001 -- diagnosis only
                            self_diff = f"n/a ({type(exc).__name__})"
                        return False, (f"rows={T} {form} replay {r}: {int(bad.sum())} of {bad.numel()} outputs differ in rows "
                                       f"{bad_rows.nonzero().flatten().tolist()[:8]} (rows with a -1 lane among them: "
                                       f"{int((bad_rows & dead_rows).sum())}/{int(bad_rows.sum())}, non-finite outputs: "
                                       f"{int((~torch.isfinite(out_live.float())).sum())}; old chain vs itself: {self_diff} outputs "
                                       f"differ; most live lanes on one slot: {max_lanes_per_slot(ids)})")
                    cases += 1
    except Exception as exc:  # noqa: BLE001 -- a captured form that cannot even run is not proven: the old chain serves
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        try:
            harness.close()
        except Exception:  # noqa: BLE001
            pass
    return True, (f"{cases} replays within the tolerance (rows {'/'.join(map(str, rows))} x host+side-join / peer, {int(replays)} each behind a "
                  f"dirtying graph in the same pool)")


def _lean_or_none(hidden_states, arena, ids_local, topk_weights, plan, out_fp32, add, routed_scaling_factor, old_chain):
    """formhp-moewin-1029 FORMHP-MOE-LEAN (layers/moe/formhp_moe_lean.py): the lean chain's result, or ``None`` = take the old chain.
    The first eager call on a card runs the self-test (:func:`_lean_selftest`); a mismatch switches the lean chain off for the process
    (logged ERROR); a capture before that verdict keeps the old chain (it cannot synchronise for the comparison)."""
    from flliper.srt.layers.moe import formhp_moe_lean as _lean
    from flliper.srt.expfmt.entry import current_kernel_words as _kind_words

    if _kind_words():
        # nemochonk-1219: the lean chain is the gated SwiGLU program (gate / up split of the first GEMM); another expert kind
        # takes the old chain (fused_marlin_moe with the kind's words) until the lean chain knows it
        return None
    if not _lean.lean_applies(hidden_states, arena, plan.mode):
        return None
    ok = _LEAN["ok"]
    if ok is False:
        return None
    if ok is None:
        if _lean._capturing():
            return None
        import logging

        log = logging.getLogger(__name__)
        mapped = "n/a"
        try:
            # formhp-leanslots-1110: the mapped bound first (a read failure = FAILED with the reason, no fall back to plan.slots)
            live_slots = _lean_live_slots(arena, plan)
            mapped = str(live_slots)
            ok = _lean_selftest(hidden_states, arena, ids_local, plan, routed_scaling_factor, old_chain, live=live_slots)
            why = "within tolerance" if ok else "outside tolerance"
        except Exception as exc:  # noqa: BLE001 -- the lean chain is an optimisation: the old chain serves
            ok, why = False, f"{type(exc).__name__}: {exc}"
        if ok:
            # formhp-moelean-fix-1029: the captured form gates it too (an eager comparison says nothing about the replayed graph); the 1029
            # form (no cache3.zero_, ids re-read) runs through the same captured test for the log only
            ok_c, why_c = _lean_capture_selftest(hidden_states, arena, plan, routed_scaling_factor, old_chain)
            ok, why = bool(ok_c), f"eager within tolerance; captured: {why_c}"
            if not ok_c:
                log.error("FORMHP-MOE-LEAN CAPTURE SELF-TEST FAILED -> old chain for this boot (%s, %s)", why_c, hidden_states.device)
            try:
                ok_l, why_l = _lean_capture_selftest(hidden_states, arena, plan, routed_scaling_factor, old_chain, legacy=True)
                log.warning("FORMHP-MOE-LEAN capture-diag 1029 form (no cache3.zero_, ids re-read in the epilog): %s (%s)",
                            "within tolerance captured too" if ok_l else "DIFFERS captured", why_l)
            except Exception as exc:  # noqa: BLE001 -- diagnosis only
                log.warning("FORMHP-MOE-LEAN capture-diag skipped (%s: %s)", type(exc).__name__, exc)
        _LEAN["ok"] = bool(ok)
        _LEAN["why"] = f"T={int(hidden_states.shape[0])} k={int(ids_local.shape[1])} slots={plan.slots} mapped={mapped}: {why}"
        (log.info if ok else log.error)(
            "FORMHP-MOE-LEAN self-test %s (%s, %s): masked weights, one captured workspace, epilog = masked sum-reduce "
            "(+ fp32 widen + shared add) against fused_marlin_moe_impl [%s]", "PASSED" if ok else "FAILED -> old chain", _LEAN["why"],
            hidden_states.device, _lean.act_state())
        if not ok:
            return None
    return _lean.lean_marlin_moe(hidden_states, arena, ids_local, topk_weights, num_experts=plan.slots, out_fp32=out_fp32, add=add,
                                 routed_scaling_factor=routed_scaling_factor)


def marlin_masked_moe(
    hidden_states: torch.Tensor,
    arena: MarlinExpertBlock,
    ids_local: torch.Tensor,
    topk_weights: torch.Tensor,
    mode: Optional[str] = None,
    workspace: Optional[torch.Tensor] = None,
    inplace: bool = False,
    routed_scaling_factor: Optional[float] = None,
    *,
    masked_weights: bool = False,
    out_fp32: bool = False,
    add=None,
    beside: Optional[Beside] = None,
    own_precision: bool = False,
) -> torch.Tensor:
    """Partial MoE output of ONE tier: ``sum over lanes with ids_local >= 0`` of
    ``w * down(silu(gate(x)) * up(x))`` through ``fused_marlin_moe`` over the tier's arena
    (``arena`` = ``S`` Marlin experts; ``ids_local`` = ``ids_by_tier[t]`` of the classify kernel).

    Lanes with id -1 contribute exactly 0. Returns [T, H] in ``hidden_states.dtype``. The caller adds the
    shared expert / other tiers' partials (sum is the MoE output). ``mode`` None = ``FLLIPER_FORMHP_MARLIN_CALL``
    else ``filtered`` (module docstring).

    formhp-moewin-1029 (FORMHP-MOE-LEAN): ``masked_weights`` = the caller's ``topk_weights`` are already +0.0 on the -1 lanes (the
    captured windows' tier inputs), which lets the lean chain serve the call; ``out_fp32`` = return ``result.to(float32)``;
    ``own_precision`` (v100-1223): the caller also takes FP32 where the pass sums in FP32 (FORMHP-WINDOW-ONE), instead of having it rounded by a start of its own;
    ``add`` (needs ``out_fp32``; a tensor or a thunk evaluated after the expert GEMMs) = ``+ add.to(float32)``. Every combination equals
    the old chain bit for bit (the old chain computes the same widen / add in torch).

    ``beside`` (:class:`Beside`): the ids from ``beside.first`` on are places of ``beside.block``. One call where a kernel of this arena takes two blocks (``takes_beside``), else the two calls and
    their sum -- any format, any kernel: the same partial."""
    from flliper.srt import formhp_expert_format as _ef

    if beside is not None:
        return _moe_beside(hidden_states, arena, ids_local, topk_weights, beside, mode=mode, routed_scaling_factor=routed_scaling_factor, out_fp32=out_fp32, add=add)
    foreign = bool(getattr(arena, "foreign", False))  # formhp-coldh2d-1031: a non-Marlin stack of a Marlin-arena format (grouped-blk)
    if foreign or _ef.has_foreign_arenas():
        # formhp-expfmt-1030: a registered format with its own arena kind (e.g. GGUF super-blocks, mmq / mmvq) serves its tier call
        fmt = _ef.format_of_arena(arena)
        if fmt.arena_kind != _ef.ARENA_MARLIN or foreign:
            return fmt.ops.masked_moe(hidden_states, arena, ids_local, topk_weights, mode=mode, workspace=workspace,
                                      inplace=inplace, routed_scaling_factor=routed_scaling_factor,
                                      masked_weights=masked_weights, out_fp32=out_fp32, add=add)
    plan = check_marlin_call(hidden_states, arena, ids_local, topk_weights, mode)
    from flliper.srt.expfmt import counters as _fxc

    _fxc.count("gpu_arena", hidden_states.device, fmt=_ef.format_of_marlin_block(arena))  # formhp-expfmt-1030 4/n
    if add is not None and not out_fp32:
        raise MarlinCallError("an add needs out_fp32 (the host total)")
    if hidden_states.is_cuda:
        # formhp-exprec-1029: the expert precision of this card + phase (FLLIPER_FORMHP_EXP_{DECODE,PREFILL}_{5090,3080}); None = w4a16
        # on Marlin, the unchanged call below. Every tier call of every card passes here (host graph, peer graph, prefill, cold apply).
        from flliper.srt.layers.moe import formhp_exprec as _xp

        dec = _xp.decide(hidden_states)
        if dec is not None and not _exprec_reads(arena):
            dec = None  # formhp-expfmt-1030: the w4a4 / w4a8 chains decode E2M1 codes -- another format runs its Marlin W4A16
        if dec is not None:
            return _xp.masked_moe(hidden_states, arena, ids_local, topk_weights, dec, out_fp32=out_fp32, add=add,
                                  routed_scaling_factor=routed_scaling_factor, inplace=inplace)
    if plan.tokens <= WINDOW_ROWS and masked_weights and plan.mode == "filtered" and not inplace and workspace is None:
        # v100-1223 FORMHP-WINDOW-ONE: a decode window in one kernel start, where this card's boot found that the faster way (any kind of expert the kernel knows)
        from flliper.srt.layers.moe import formhp_window_one as _wo

        res = _wo.maybe(hidden_states, arena, ids_local, topk_weights, out_fp32=out_fp32, add=add, scaling=routed_scaling_factor, own=own_precision)
        if res is not None:
            return res
    if plan.tokens >= PROMPT_ROWS and plan.mode == "filtered" and workspace is None:
        # qwen-uebertrag-1223 FORMHP-PFEXPERTS: a prompt's rows, where this card's boot found the kernel of their own faster (same operands, same partial)
        from flliper.srt.layers.moe import formhp_pfexperts as _px

        res = _px.maybe(hidden_states, arena, ids_local, topk_weights, out_fp32=out_fp32, add=add, scaling=routed_scaling_factor, inplace=inplace)
        if res is not None:
            return res
    if masked_weights and not inplace and workspace is None:
        res = _lean_or_none(hidden_states, arena, ids_local, topk_weights, plan, out_fp32, add, routed_scaling_factor,
                            lambda h, i, w: _old_chain(h, arena, i, w, plan, None, False, routed_scaling_factor))
        if res is not None:
            return res
    out = _old_chain(hidden_states, arena, ids_local, topk_weights, plan, workspace, inplace, routed_scaling_factor)
    return _widen_add(out, add) if out_fp32 else out


def takes_beside(rows: int) -> bool:
    """qwen-1223: does ONE call of ``rows`` rows compute this card's own experts and a second block now. Asked before a pass's streamed experts are made ready for it: without such a kernel they keep
    their own calls. The one so far is the prompt's NVFP4 kernel (formhp_pfexperts); a kernel for another kind of expert (Marlin's, the clamped relu2 of the Mistral models) says so here."""
    from flliper.srt.layers.moe import formhp_pfexperts as _px

    return int(rows) >= PROMPT_ROWS and _px.takes_beside(int(rows))


def _moe_beside(h, arena, ids, weights, beside: Beside, *, mode, routed_scaling_factor, out_fp32, add):
    if add is not None and not out_fp32:
        raise MarlinCallError("an add needs out_fp32 (the host total)")
    if int(h.shape[0]) >= PROMPT_ROWS and resolve_mode(mode, int(h.shape[0]), arena.num_experts) == "filtered":
        from flliper.srt.layers.moe import formhp_pfexperts as _px

        res = _px.maybe(h, arena, ids, weights, out_fp32=out_fp32, add=add, scaling=routed_scaling_factor, inplace=False, beside=beside)
        if res is not None:
            return res
    none = torch.full_like(ids, -1)
    parts = [marlin_masked_moe(h, block, i, weights, mode=mode, routed_scaling_factor=routed_scaling_factor, out_fp32=True)
             for block, i in ((arena, torch.where(ids < beside.first, ids, none)), (beside.block, torch.where(ids >= beside.first, ids - beside.first, none)))]
    out = parts[0] + parts[1]
    more = add() if callable(add) else add      # (a thunk may have nothing to add: no shared expert, or the window's tail adds it)
    if more is not None:
        out = out + more.to(torch.float32)
    return out if out_fp32 else out.to(h.dtype)


def _exprec_reads(arena) -> bool:
    """formhp-expfmt-1030: whether the arena's expert format is one the precision chains (formhp_exprec) can read."""
    from flliper.srt import formhp_expert_format as _ef

    try:
        return bool(_ef.format_of_marlin_block(arena).exprec_chains)
    except _ef.ExpertFormatError:
        return False


def _marlin_format_words(arena, common: dict) -> None:
    from flliper.srt import formhp_expert_format as _ef

    try:
        d = _ef.format_of_marlin_block(arena).descriptor
    except _ef.ExpertFormatError:
        d = None
    if d is not None and (int(d.bits) != 4 or d.number == "fp8-e4m3"):
        common["num_bits"] = int(d.bits)
        common["is_fp8"] = d.number == "fp8-e4m3"
    from flliper.srt.expfmt.entry import current_kernel_words

    common.update(current_kernel_words())      # nemochonk-1219: the expert kind (non-gated / activation / clamp); {} = SwiGLU
    for key, field in (("w1_zeros", "z13"), ("w2_zeros", "z2"), ("g_idx1", "g13idx"), ("g_idx2", "g2idx"),
                       ("sort_indices1", "sort13"), ("sort_indices2", "sort2")):
        t = getattr(arena, field, None)
        if t is not None:
            common[key] = t


def _old_chain(hidden_states, arena, ids_local, topk_weights, plan, workspace, inplace, routed_scaling_factor):
    if plan.mode == "compact":
        # dead lanes are in no block (their weights are never read) and their output rows are zeroed by the call
        weights, live = topk_weights, None
    else:
        live = ids_local >= 0
        weights = torch.where(live, topk_weights, torch.zeros_like(topk_weights))
    fused = _resolve_fused(hidden_states)
    common = dict(
        hidden_states=hidden_states,
        w1=arena.w13,
        w2=arena.w2,
        w1_scale=arena.s13,
        w2_scale=arena.s2,
        gating_output=weights,  # only gating_output.shape[0] is read (token-count assert)
        topk_weights=weights,
        # formhp-expfmt-1030: None for a format without a global scale -> fused_marlin_moe.get_scalar_type picks uint4b8 (bf16
        # group scales, group size from the scale shape); NVFP4's gs selects float4_e2m1f as before
        w1_global_scale=getattr(arena, "gs13", None),
        w2_global_scale=getattr(arena, "gs2", None),
        workspace=workspace,
        num_bits=4,
        inplace=inplace,
        routed_scaling_factor=routed_scaling_factor,
    )
    # formhp-expfmt-1030: the arena's format decides the Marlin call's code width / fp8 / zero points / act_order (read from the
    # format, never fixed); NVFP4 / INT4 g128 pass exactly the words above (4 bit, no zeros, no g_idx)
    _marlin_format_words(arena, common)
    if plan.mode == "compact":
        return fused(topk_ids=ids_local, global_num_experts=plan.slots, expert_map=None, compact_lanes=True, **common)
    if plan.mode == "filtered":
        with filtered_lanes.active():
            return fused(topk_ids=ids_local, global_num_experts=plan.slots, expert_map=None, **common)
    safe_ids = torch.where(live, ids_local, torch.zeros_like(ids_local))
    return fused(topk_ids=safe_ids, global_num_experts=plan.slots, expert_map=None, **common)


def wave_inputs(win, tier: int, capacity: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The prefill scratch's inputs for ``tier`` from a ``TierWindow`` of ``formhp_classify_kernel``:
    ``slots`` int32 [capacity] -- arena slots of the unique experts routed to the tier in this window,
    ascending expert id, padding clamped to slot 0 (never addressed: ``compact_ids`` only points below the
    unique count) -- and ``compact_ids`` int32 [T, k] -- rank in that list where the lookup belongs to the
    tier, -1 elsewhere. ``capacity`` is the tier's slot count (an upper bound of its unique experts).
    Use: ``scratch = marlin_to_native_gpu(arena, ids=slots)``; run the native call with ``compact_ids``."""
    if capacity <= 0 or capacity > win.uniq_slot.shape[1]:
        raise MarlinCallError(f"capacity {capacity} outside 1..{win.uniq_slot.shape[1]}")
    slots = win.uniq_slot[tier, :capacity].clamp(min=0).to(torch.int32).contiguous()
    return slots, win.compact_by_tier[tier]
