# SPDX-License-Identifier: Apache-2.0
"""pf2bspec-b2-1113: the HOST writes the BOOT SPEC of a V100 stage seat into the handshake offer (``pf2b_offer["boot_spec"]``).

Why (boot E4b, 13.11.): ``V100Peer._start_stage`` (formhp_v100_peer) READS ``boot_spec`` from the host's offer and calls
``formhp_pf2b_compute_1cat.set_boot_spec`` before ``install_seat`` runs the boot capture -- but NOTHING wrote the key (``git log --all -G`` over every branch: only readers),
so every V100 peer logged ``BOOT-SPEC none`` and ``BOOT-CAPTURE refused: no boot spec``, ``stage_compute`` stayed 0 and the planner's V100 stages were refused at every ARM.

What the spec is: the SAME dict the ARM builds for an episode's segment of this card (``formhp_pf2b_compute_1cat.spec_dict_of_segment``), built from a synthetic stage
order of the FIXED layer split -- by construction every field the graphs bake (layer kinds, geometry, rope theta, moe / weights, hand-off inbox layout, aux layers,
slot / page capacity) is what an episode's ARM spec has, so ``V100Stage.fit_reason`` accepts the episode as long as it asks for the same range.

The fixed split:

* ``FLLIPER_FORMHP_PF2B_FIXED_CUT`` (profile token, ``card:l0-l1`` comma list, e.g. ``v100a:20-30,v100b:30-39``); a layer no listed card owns belongs to the 5090;
* else the planner's own cut of a NOMINAL episode (``formhp_pf2b_stages.plan``: every card of the form a stage candidate, no gain threshold, no V100 QSA -- a GDN-only
  V100 range is valid for every episode, text or image, any prefix; the V100's free VRAM at the boot is a named assumption, ``FIXED_V100_FREE_ENV``).

The seats report the range they captured (``pf2b_stage_info.boot_layers``) and the planner then holds such a card to exactly that range
(``formhp_pf2b_stages.set_boot_ranges``). A seat whose spec cannot be built gets none: the old named refusal (``BOOT-SPEC none``) stands, the cause on one line here.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-BOOTSPEC"
FIXED_CUT_ENV = "FLLIPER_FORMHP_PF2B_FIXED_CUT"
FIXED_W_ENV = "FLLIPER_FORMHP_PF2B_FIXED_W"                  # the hand-off width the boot captures (default 2048: the planner's usual choice)
FIXED_REQS_ENV = "FLLIPER_FORMHP_PF2B_FIXED_REQS"            # request slots the boot sizes the pools for (an episode with more is refused by name)
FIXED_PREFIX_ENV = "FLLIPER_FORMHP_PF2B_FIXED_PREFIX"        # the largest prefix the boot sizes the page tables / RoPE for
FIXED_V100_FREE_ENV = "FLLIPER_FORMHP_PF2B_FIXED_V100_FREE_MIB"   # the V100 free VRAM the nominal boot plan assumes (no seat has measured yet at the join)
DEFAULT_W = 2048
DEFAULT_REQS = 2
#: pf5l3h-1114: the most request slots the boot sizes the V100 pools for when the count is derived from the V100's free VRAM (``FLLIPER_FORMHP_PF2B_FIXED_REQS`` set = that value, as before)
MAX_DERIVED_REQS = 4
DERIVE_ENV = "FLLIPER_FORMHP_PF2B_FIXED_REQS_FROM_FREE"        # default ON: the request slots come from the V100's free VRAM, not a fixed 2
DEFAULT_PREFIX = 131072
DEFAULT_V100_FREE_MIB = 8192.0
#: the nominal episode the planner cuts for: this many micro-batches of the width
NOMINAL_MBS = 4
LAYERS = 48

_LOCK = threading.Lock()
_CACHE: Dict[str, Any] = {"key": None, "cut": None, "why": ""}


def _int_env(name: str, default: int) -> int:
    try:
        v = int(str(os.environ.get(name, "") or "").strip() or default)
    except ValueError:
        return int(default)
    return v if v > 0 else int(default)


def derive_on() -> bool:
    return str(os.environ.get(DERIVE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


_REQS_CACHE: Dict[Any, Tuple[int, str]] = {}


def derived_reqs(width: int, prefix0: int, free_mib: Optional[float] = None, *, planner: Optional[Any] = None) -> Tuple[int, str]:
    """pf5l3h-1114 (PF5L3e boot: 4 of 13 episodes ran without a V100 stage because "the episode has 3 requests, its boot pools hold 2" / "ends at ... tokens"): the request slots the boot pools
    are sized for, derived from the V100's FREE VRAM through the planner's own VRAM model (``formhp_pf2b_stages.vram`` via ``planned_chain``) instead of a fixed 2. The largest R in
    DEFAULT_REQS..MAX_DERIVED_REQS for which the nominal episode still plans STAGES with the SAME V100 ranges as at DEFAULT_REQS (a larger count must not push layers off the V100 -- the capture is
    sized for one fixed cut) at the V100 free figure (``free_mib``; ``FLLIPER_FORMHP_PF2B_FIXED_V100_FREE_MIB``, else the nominal 8192 MiB: no seat has measured at the join -- UNMEASURED
    on the device). -> (R, the named line). Any failure = DEFAULT_REQS, named."""
    free = float(free_mib) if free_mib else float(os.environ.get(FIXED_V100_FREE_ENV, "") or DEFAULT_V100_FREE_MIB)
    key = (int(width), int(prefix0), round(free), id(planner) if planner else 0)
    with _LOCK:
        if key in _REQS_CACHE:
            return _REQS_CACHE[key]
    chain_of = planner or planned_chain

    def v100_ranges(ch):
        from flliper.srt.formhp_pf2b_program import is_external as _is_ext   # formhp-pf2b-world-1121

        return sorted((c, a, b) for c, a, b in ch if _is_ext(c))

    try:
        base = v100_ranges(chain_of(int(width), DEFAULT_REQS, int(prefix0)))
        got, why = DEFAULT_REQS, "no larger count fits"
        for r in range(DEFAULT_REQS + 1, MAX_DERIVED_REQS + 1):
            try:
                if v100_ranges(chain_of(int(width), r, int(prefix0))) != base:
                    why = f"{r} requests change the V100 ranges at {free:.0f} MiB free"
                    break
            except RuntimeError as exc:   # no stage plan at this count
                why = f"{r} requests: {str(exc)[:80]}"
                break
            got = r
        out = (got, f"{got} request slots from the V100 free VRAM {free:.0f} MiB (the planner's VRAM model; {why}; max {MAX_DERIVED_REQS})")
    except Exception as exc:  # noqa: BLE001 -- the fixed count, named
        out = (DEFAULT_REQS, f"{DEFAULT_REQS} request slots (the derivation failed: {type(exc).__name__}: {str(exc)[:100]})")
    with _LOCK:
        _REQS_CACHE[key] = out
    logger.info("%s FIXED_REQS %s", MARK, out[1])
    return out


def boot_reqs(width: Optional[int] = None, prefix0: Optional[int] = None) -> int:
    """the request slots of the boot spec: ``FLLIPER_FORMHP_PF2B_FIXED_REQS`` when set, else (default ON) derived from the V100's free VRAM (:func:`derived_reqs`), else DEFAULT_REQS"""
    if str(os.environ.get(FIXED_REQS_ENV, "") or "").strip():
        return _int_env(FIXED_REQS_ENV, DEFAULT_REQS)
    if not derive_on():
        return DEFAULT_REQS
    return derived_reqs(int(width) if width else _int_env(FIXED_W_ENV, DEFAULT_W), int(prefix0) if prefix0 else _int_env(FIXED_PREFIX_ENV, DEFAULT_PREFIX))[0]


def boot_width() -> int:
    """The micro-batch width the boot spec (and so the V100 boot capture) is built for (``FLLIPER_FORMHP_PF2B_FIXED_W``, default 2048)."""
    return _int_env(FIXED_W_ENV, DEFAULT_W)


def boot_capacity(width: Optional[int] = None, reqs: Optional[int] = None, prefix0: Optional[int] = None) -> Tuple[int, int]:
    """(request slots, tokens per request) the boot spec sizes the V100 pools for: ``reqs`` requests, each of ``prefix0`` + ``NOMINAL_MBS`` micro-batches of ``width`` (what ``boot_spec_for_rank`` builds:
    ``rest_tokens=W * NOMINAL_MBS``, ``prefix0=P0``, ``max_reqs=R``)."""
    W = int(width) if width else _int_env(FIXED_W_ENV, DEFAULT_W)
    P0 = int(prefix0) if prefix0 else _int_env(FIXED_PREFIX_ENV, DEFAULT_PREFIX)
    R = int(reqs) if reqs else boot_reqs(W, P0)
    return R, P0 + W * NOMINAL_MBS


def parse_cut(text: Optional[str]) -> Dict[str, Tuple[int, int]]:
    """``"v100a:20-30,v100b:30-39"`` -> ``{"v100a": (20, 30), "v100b": (30, 39)}``. Raises ValueError naming the entry (a bad token must not become a silent
    different split)."""
    out: Dict[str, Tuple[int, int]] = {}
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            card, rng = part.split(":")
            a, b = rng.split("-")
            l0, l1 = int(a), int(b)
        except ValueError:
            raise ValueError(f"{FIXED_CUT_ENV}: entry {part!r} is not card:l0-l1") from None
        card = card.strip().lower()
        if not card or not 0 <= l0 < l1:
            raise ValueError(f"{FIXED_CUT_ENV}: entry {part!r}: need a card name and 0 <= l0 < l1")
        if card in out:
            raise ValueError(f"{FIXED_CUT_ENV}: card {card!r} listed twice")
        out[card] = (l0, l1)
    return out


#: formhp-pf2b-v100fixed-episodic-1126 (248): ``card:l0-l1`` like the cut -- the V100 stage layers whose expert blocks stand FOR GOOD on the card (inside its
#: stage post of the boot plan). Default: the card's whole cut, as before. A card's other cut layers are built for each episode and dropped at its END
#: (formhp_pf2b_v100fixed.episodic_layers): the boot captures the stage for the WHOLE cut (graphs, pools -- they lie in system RAM between episodes), but only
#: the kept layers' 1.35 GiB a layer are taken from the card's decode experts for good. ``card:N-N`` = keep none.
FIXED_KEEP_ENV = "FLLIPER_FORMHP_PF2B_FIXED_KEEP"


def keep_cut() -> Dict[str, Tuple[int, int]]:
    """{card: (l0, l1)} of the stage layers that stand for good: the card's ``FIXED_KEEP`` range clamped into its ``FIXED_CUT`` range, else the cut's range.
    An unreadable KEEP entry raises ValueError like the cut's (a bad token must not become a silent different split).

    (468) Without ``FIXED_CUT`` and with the boot's derived layer-bound cut (:func:`lb_cut`): NO layer of a V100's range stands for good -- ``(l0, l0)``.
    What the operating chain sets by hand
    (FIXED_KEEP=v100b:28-28,v100a:37-37). At the plan (before the construction: no boot plan, no runner) there is no derived cut yet and the answer is {} --
    ``formhp_plan.v100_fixed_layers`` books 0 fixed layers, which is the same statement."""
    if not str(os.environ.get(FIXED_CUT_ENV, "") or "").strip():
        lb, _why = lb_cut()
        return {c: (int(a), int(a)) for c, (a, _b) in lb.v100.items()} if lb is not None else {}
    cut = parse_cut(os.environ.get(FIXED_CUT_ENV, ""))
    out = dict(cut)
    for part in str(os.environ.get(FIXED_KEEP_ENV, "") or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            card, rng = part.split(":")
            a, b = rng.split("-")
            k0, k1 = int(a), int(b)
        except ValueError:
            raise ValueError(f"{FIXED_KEEP_ENV}: entry {part!r} is not card:l0-l1") from None
        card = card.strip().lower()
        if card not in cut or k0 > k1:
            raise ValueError(f"{FIXED_KEEP_ENV}: entry {part!r}: the card is not in {FIXED_CUT_ENV} or l0 > l1")
        l0, l1 = cut[card]
        k0, k1 = max(l0, k0), min(l1, k1)
        out[card] = (k0, max(k0, k1))
    return out


def chain_of_cut(cut: Mapping[str, Tuple[int, int]], layers: int = LAYERS, host: str = "5090") -> List[Tuple[str, int, int]]:
    """The contiguous chain ``[(card, l0, l1), ...]`` over ``[0, layers)`` of a cut: the listed cards in layer order, every gap held by the host. Raises ValueError on
    overlapping ranges or a range beyond the model."""
    segs = sorted(((str(c), int(a), int(b)) for c, (a, b) in cut.items()), key=lambda x: (x[1], x[2]))
    out: List[Tuple[str, int, int]] = []
    at = 0
    for c, a, b in segs:
        if b > layers:
            raise ValueError(f"{c}[{a},{b}) is beyond the {layers} layers")
        if a < at:
            raise ValueError(f"{c}[{a},{b}) overlaps the range before it (up to layer {at})")
        if a > at:
            out.append((host, at, a))
        out.append((c, a, b))
        at = b
    if at < layers:
        out.append((host, at, layers))
    return out


def planned_chain(width: int, reqs: int, prefix0: int, live: bool = True) -> List[Tuple[str, int, int]]:
    """The planner's chain of a nominal episode, ``[(card, l0, l1), ...]`` in layer order: every card of the form a stage candidate (a V100's free VRAM = the named
    assumption), no gain threshold (PF2b is the standing split here, not a per-episode gamble), V100 QSA off (a GDN-only range fits every episode). The WHOLE chain, not
    only the V100 ranges: the neighbours of a V100 decide the framing of its hand-off links. Raises RuntimeError naming why there is none."""
    from flliper.srt import formhp_pf2b_stages as S

    free = float(os.environ.get(FIXED_V100_FREE_ENV, "") or DEFAULT_V100_FREE_MIB)
    snap = {c: (free, "boot-nominal", 0) for c in sorted(S.V100_CARDS)}
    rows = [int(width)] * NOMINAL_MBS
    prev = S.boot_ranges()
    try:
        S.set_boot_ranges(None)              # the nominal cut is the planner's free cut, never a pinned one
        p = S.plan(rows, int(prefix0), rs=S.rates(v100_free=snap, live=bool(live)), requests=int(reqs), v100_qsa=False, min_gain=-1.0e9, widths=(int(width),))
    finally:
        S.set_boot_ranges(prev)
    if getattr(p, "verdict", "") != "stages":
        raise RuntimeError(f"the planner's nominal episode has no stage plan (verdict {getattr(p, 'verdict', '?')}: {str(getattr(p, 'reason', '') or '-')[:120]})")
    return [(st.card, int(st.l0), int(st.l1)) for st in p.stages if st.layers > 0]


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-bootcut-1202 (468): the boot derives the layer-bound cut the start chain sets by hand (FIXED_CUT + LB_CUT + FIXED_KEEP).
#
#
# Device, a chain WITHOUT the three hand-set values (g25zr38kg, Z1E90 fb18d5e4c3, 02.12.): "FORMHP-PF2B-BOOTSPEC fixed cut none -- source: no fixed
# cut: RuntimeError: the planner's nominal episode has no stage plan (verdict pf2a: vram / rules: no cut fits ...)", both V100 "BOOT-CAPTURE refused: no boot
# spec", every episode of the boot ran over three cards (1 M tokens 172-180 s against 155-167 s over five). Recomputed without the device: at the boot's
# depth (FIXED_PREFIX 1 048 576) the planner's own VRAM model gives the 3080s no layer (at run time, 1 M: "CUT 3080b 0-2, 3080a 3-3, v100b 4-18, ...");
# at 131 072 / 524 288 it plans "v100b[0,1)3080a[1,9)3080b[9,16)v100a[16,19)5090[19,48)" -- the V100 sizes of the hand-set cut (1 and 3), on ranges the
# layer-bound cut can never give them: it lays the 5090 FIRST (formhp_pf2b_lbswap.recut), and a V100 computes exactly its boot range or nothing.
#
# So the boot lays the chain once, with the rule of the run time: the 5090 first, the partner cards behind it in the planner's order; a V100 at the size the
# planner's nominal episode gives it; a CUDA partner card as many layers as it HOLDS at the boot's deepest episode (``formhp_pf2b_lbswap.partner_fits``,
# the arithmetic of the placement, (464)). Measured with that layout set by hand (g25zr38kt, Z1E91 e21b28c637, 02.12., "READY
# stages=5090:[0,28),v100b:[28,29),3080a:[29,37),3080b:[37,45),v100a:[45,48)"): 523 695 tokens 111.8 (first of the boot) / 82.5 s, 1 008 556 tokens
# 165.2 / 155.0 s, every answer right, no ARM refused.
#
# EVERY RANK PROCESS derives it for itself (a V100 member builds its own boot spec, ``formhp_pf2b_stagesvc._member_boot_spec``; the host cuts the
# episodes): the inputs are the same everywhere -- this launch's environment, the planner's seeds (no live rates), the BOOT PLAN's placement tables
# (``formhp_construct.get_process_boot``: which card owns how many experts of a layer, the expert's bytes) and the runner's config. The card's arena as the
# plan dealt it stands for the live arena; the dense weights of a layer are the planner's figures. The host's run-time cut still asks the live arena at
# every episode ((464)): a card that does not hold its boot size there gives layers back, and a V100 that leaves its boot range that way is left out of
# that episode by name -- never a wrong range.
#
# Not derived (named): no pace cap -- a partner card takes all it holds (the hand-over clock of every measured chain shows the 5090 as the pace:
# "until the next block's put 49-78 ms"); the V100's free VRAM of the nominal episode is the named assumption of before.
# ``FLLIPER_FORMHP_PF2B_BOOT_LB_CUT`` (default on; 0 = the planner's nominal chain as before).
BOOT_LB_ENV = "FLLIPER_FORMHP_PF2B_BOOT_LB_CUT"
_RUNNER: Dict[str, Any] = {"ref": None}
_LB: Dict[str, Any] = {"key": None, "cut": None}
LB_STATS: Dict[str, int] = {"derived": 0, "asked": 0, "fits_asked": 0}


def boot_lb_on() -> bool:
    return str(os.environ.get(BOOT_LB_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def note_runner(model_runner: Any) -> None:
    """The process' model runner (its config sizes a stage card's pools). Called by the construction of every rank; a weak reference."""
    import weakref

    try:
        _RUNNER["ref"] = weakref.ref(model_runner)
    except TypeError:
        _RUNNER["ref"] = lambda: model_runner


def _runner() -> Any:
    r = _RUNNER.get("ref")
    return r() if callable(r) else None


@dataclasses.dataclass(frozen=True)
class LbCut:
    """The boot's layer-bound cut: ``order`` = the partner cards behind the host in chain order, each with its size -- 0 = a CUDA partner card in FRONT of
    every V100 (its size is the episode's, the 5090 takes up the difference); a V100 at its boot size; a CUDA partner card that stands BEHIND a V100 at
    the size that keeps that V100 on its range. ``ranges`` = the chain of the boot's deepest episode, ``v100`` = the external cards' ranges (what their
    boot capture records), ``left`` = V100 the chain cannot place (no hand-off V100 -> V100), ``src`` = how it was derived."""

    order: Tuple[Tuple[str, int], ...]
    ranges: Tuple[Tuple[str, int, int], ...]
    v100: Mapping[str, Tuple[int, int]]
    left: Mapping[str, str]
    src: str


def plan_ingredients() -> Optional[Dict[str, Any]]:
    """What ``formhp_pf2b_lbswap.partner_fits`` reads, built from THIS process' boot plan: per CUDA partner card an arena with the rows the plan dealt it a
    layer (every row holds one of its experts), the placement's tier table, the dense weights of a layer at the planner's figures. None without a boot plan."""
    import types

    import numpy as np

    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_pf2b_program as PG
    from flliper.srt import formhp_pf2b_stages as S
    from flliper.srt import formhp_pf2b_xfer as X

    got = FC.get_process_boot()
    if got is None:
        return None
    boot = got[0]
    T = np.asarray(boot.tables.tier_of)
    L = int(T.shape[0])
    geo = boot.inputs.geometry
    fam = S.families(L)
    tiers = {int(PG.RANKS[c]): int(FC.TIER_OF_ROLE[f"peer{int(PG.RANKS[c])}"]) for c in PG.PARTNER_CARDS}
    seat_of = {int(PG.RANKS[c]): i for i, c in enumerate(PG.PARTNER_CARDS)}

    def row_bytes(l: int) -> int:
        return int(geo.expert_layer_bytes) if getattr(geo, "uniform_bytes", True) else int(geo.bytes_of(int(l)))

    def arenas_fn(ranks: Sequence[int]) -> List[Any]:
        out = []
        for r in ranks:
            tier = tiers[int(r)]
            fields, slot_of = {}, {}
            for l in range(L):
                own = np.nonzero(T[l] == tier)[0]
                fields[l] = {"plan": X.Field(0, row_bytes(l), int(len(own)))}
                for i, e in enumerate(own):
                    slot_of[(l, int(e))] = i
            out.append(X.CardArena(card=int(r), tier=tier, fields=fields, slot_of=slot_of))
        return out

    def dense_need_fn(by: Mapping[int, Sequence[int]]) -> Tuple[Dict[int, List[Tuple[str, int]]], Dict[str, Any]]:
        return ({int(r): [("the planner's figures", int(sum(float(S.QSA_W_MIB if fam[int(l)] else S.GDN_W_MIB) for l in ls) * (1 << 20)))]
                 for r, ls in by.items()}, {})

    return {"lanes": "boot plan", "live_map": types.SimpleNamespace(host_tables=lambda: (T, T)), "tiers": tiers, "seat_of": seat_of,
            "arenas_fn": arenas_fn, "dense_need_fn": dense_need_fn}


def host_room_from_boot() -> Optional[Tuple[float, str]]:
    """formhp-pf2b-hostroom-1202 (474): (MiB, how) -- the host card's room from THIS process' boot plan: the rows the plan dealt the host tier a layer x
    the row's bytes = its expert arena, and of that what the lend rule gives (formhp_pf2b_stages.room_ceiling_rule = formhp_chunk_fit.room_ceiling_bytes).
    Every rank process holds the same plan tables, so every rank gets the same number. None without a boot plan.
    Device (Z1E95 b0af01828f): "slots_per_layer=134 (arena 14790.0 MiB mapped" -> "room ceiling 12572 MiB"."""
    import numpy as np

    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_pf2b_stages as S

    got = FC.get_process_boot()
    if got is None:
        return None
    boot = got[0]
    T = np.asarray(boot.tables.tier_of)
    geo = boot.inputs.geometry
    host = int(FC.TIER_OF_ROLE["host"])

    def row_bytes(l: int) -> int:
        return int(geo.expert_layer_bytes) if getattr(geo, "uniform_bytes", True) else int(geo.bytes_of(int(l)))

    rows = [int((T[l] == host).sum()) for l in range(int(T.shape[0]))]
    if not rows or max(rows) <= 0:
        return None
    mapped = sum(n * row_bytes(l) for l, n in enumerate(rows))
    ceiling = S.room_ceiling_rule(mapped, lambda k: sum(min(int(k), n) * row_bytes(l) for l, n in enumerate(rows)))
    mib = float(1 << 20)
    return ceiling / mib, (f"host tier {host}: {min(rows)}" + (f"-{max(rows)}" if max(rows) != min(rows) else "") + f" row(s) a layer x {len(rows)} layers = "
                           f"{mapped / mib:.0f} MiB of expert arena, of it the lend rule's {ceiling / mib:.0f} MiB")


def expert_arena_from_boot() -> Optional[Dict[int, float]]:
    """formhp-pf2b-cardrates-1202 (478): rank -> MiB of expert arena the boot plan dealt that card (its rows a layer x the row's bytes) -- the planner's
    ``expert_mib`` for a card without a built-in row. Every rank process holds the same plan tables. None without a boot plan."""
    import numpy as np

    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_pf2b_stages as S

    got = FC.get_process_boot()
    if got is None:
        return None
    boot = got[0]
    T = np.asarray(boot.tables.tier_of)
    geo = boot.inputs.geometry
    out: Dict[int, float] = {}
    for rank in range(len(S.CARDS)):
        try:
            tier = int(FC.TIER_OF_ROLE["host" if rank == 0 else f"peer{rank}"])
        except KeyError:
            continue
        b = sum(int((T[l] == tier).sum()) * (int(geo.expert_layer_bytes) if getattr(geo, "uniform_bytes", True) else int(geo.bytes_of(int(l)))) for l in range(int(T.shape[0])))
        if b > 0:
            out[rank] = b / float(1 << 20)
    return out or None


def _lay(host: str, partners: Sequence[str], sizes: Mapping[str, int], layers: int) -> List[Tuple[str, int, int]]:
    """The run-time rule (formhp_pf2b_lbswap.recut): the host first with what is left, the partner cards behind it in order."""
    rest = int(layers) - sum(int(sizes[c]) for c in partners)
    out, l = [(host, 0, rest)], rest
    for c in partners:
        out.append((c, l, l + int(sizes[c])))
        l += int(sizes[c])
    return out


def _size_chain(host: str, front: Sequence[str], seps: Sequence[str], v100: Sequence[str], cuda: Sequence[str], size0: Mapping[str, int], shape: Any, ing: Any,
                layers: int, ple_min: int) -> Tuple[List[str], Dict[str, int], Dict[str, str]]:
    """(the chain's partner order, every partner's size, what was said) for ONE assignment of the CUDA cards: ``front`` before the first V100, ``seps`` between
    the V100. Every CUDA card as many layers as it holds at the deepest episode. Raises RuntimeError naming why this assignment cannot be laid."""
    from flliper.srt import formhp_pf2b_lbswap as LS

    partners = list(front)
    for i, v in enumerate(v100):
        partners.append(v)
        if i < len(seps):
            partners.append(seps[i])
    sizes = {c: int(size0[c]) for c in v100}
    room = int(layers) - sum(sizes.values()) - int(ple_min)
    if cuda and room < len(cuda):
        raise RuntimeError(f"{len(cuda)} CUDA partner card(s) and {sum(sizes.values())} V100 layer(s) leave the 5090 less than its {ple_min} PLE layer(s)")
    for c in cuda:
        sizes[c] = max(1, room // len(cuda))

    def tight() -> Optional[Tuple[str, str]]:
        """The CUDA card with the largest range that does not hold it at the deepest episode (None = every one holds its range)."""
        lay = {c: (a, b) for c, a, b in _lay(host, partners, sizes, layers)}
        worst = None
        for c in cuda:
            others = [x for o in cuda if o != c for x in range(*lay[o])]
            LB_STATS["fits_asked"] += 1
            ok, why = LS.partner_fits(c, range(*lay[c]), shape, len(partners), others, ing=ing)
            if ok is None:
                raise RuntimeError(f"what {c} holds is not countable in this process ({why})")
            if ok is False and (worst is None or sizes[c] > sizes[worst[0]]):
                worst = (c, why)
        return worst

    said: Dict[str, str] = {}
    for _ in range(int(layers) * max(1, len(cuda)) + 1):          # one layer back a round: bounded
        t = tight()
        if t is None:
            break
        if sizes[t[0]] <= 1:
            raise RuntimeError(f"{t[0]} does not hold ONE stage layer at the boot's deepest episode ({t[1]})")
        sizes[t[0]] -= 1
        said[t[0]] = f"{t[0]} holds {sizes[t[0]]}, not {sizes[t[0]] + 1}: {t[1]}"
    for _ in range(int(layers)):                                    # a card the shrinking of ANOTHER one moved onto lighter layers takes one more where it holds it
        grown = False
        for c in cuda:
            if int(layers) - sum(sizes.values()) - 1 < ple_min:
                break
            sizes[c] += 1
            if tight() is None:
                grown = True
            else:
                sizes[c] -= 1
        if not grown:
            break
    return partners, sizes, said


def derive_lb_cut(chain: Sequence[Tuple[str, int, int]], shape: Any, ing: Any, layers: int = LAYERS, used_prefix: int = 0) -> LbCut:
    """The layer-bound cut of the boot from the planner's nominal ``chain`` (which cards take part, their order among the V100 and among the CUDA partner
    cards, the V100 sizes), the deepest episode's ``shape`` and the cards' ingredients. Raises RuntimeError naming why there is none.

    The chain, from its END: the last V100, a CUDA partner card, the V100 before it, ... -- between two V100 always a CUDA card (there is no hand-off edge
    V100 -> V100: Z1E91, chain g25zr38ks = both V100 at the tail, 02.12. "card=v100b episode=2 ARM refused: ... KeyError: 'FORMHP-PF2B-REGIONS:
    rank 4 has no bound edge into rank 3 of hand'"), the CUDA cards that separate nothing in FRONT of the first V100. So the last V100's range hangs on
    nothing but its own size, and every other V100's range on the sizes of the cards BEHIND it only; a CUDA card in front of every V100 is free: it takes
    what it holds at each episode and the 5090 the rest."""
    from flliper.srt import formhp_pf2b_lbswap as LS
    from flliper.srt import formhp_pf2b_program as PG
    from flliper.srt import formhp_pf2b_stages as S

    host = next((c for c, r in PG.RANKS.items() if int(r) == 0), "5090")
    size0: Dict[str, int] = {}
    for c, a, b in chain:
        if c != host and int(b) > int(a):
            size0[c] = size0.get(c, 0) + int(b) - int(a)
    v100_all = [c for c in size0 if PG.is_external(c)]
    cuda = [c for c in size0 if not PG.is_external(c)]
    if not v100_all:
        raise RuntimeError("the planner's nominal chain gives no V100 a stage")
    # one V100 more than there are CUDA cards to stand between them (the first of them right behind the 5090); the planner's LAST ones stay
    v100 = v100_all[-(len(cuda) + 1):]
    left = {c: f"no CUDA partner card is left to stand between it and {v100[0]} (no hand-off V100 -> V100)" for c in v100_all if c not in v100}
    ple_min = (max(int(x) for x in S.PLE_LAYERS) + 1) if S.PLE_LAYERS else 1
    n_sep = max(0, len(v100) - 1)
    # (470) WHICH CUDA card stands between two V100: the one that holds the most there. Its size is the boot's for good; a card in front adapts at every
    # episode. Z1E92 (404e78f581) 02.12., the planner's order (3080b between the V100): "3080b holds 7, not 8: ... 2440 row(s) are left for 2445
    # the stage needs" -- five rows; the two cards of one kind are not dealt the same experts a layer. Every assignment is laid and sized, the one with
    # the most layers behind a V100 is taken (then the most CUDA layers in all; the planner's own order first among equals).
    import itertools

    default = tuple(cuda[len(cuda) - n_sep:]) if n_sep else ()
    cands = ([default] + [q for q in itertools.permutations(cuda, n_sep) if q != default]) if n_sep else [()]
    best = None
    last_err: Optional[BaseException] = None
    for cand in cands:
        try:
            got = _size_chain(host, [c for c in cuda if c not in cand], list(cand), v100, cuda, size0, shape, ing, layers, ple_min)
        except RuntimeError as exc:
            if "not countable" in str(exc):
                raise
            last_err = exc
            continue
        score = (sum(got[1][c] for c in cand), sum(got[1][c] for c in cuda))
        if best is None or score > best[0]:
            best = (score, cand, got)
    if best is None:
        raise last_err if last_err is not None else RuntimeError("no chain could be laid")
    seps = list(best[1])
    partners, sizes, said = best[2]
    tried = len(cands)
    ranges = _lay(host, partners, sizes, layers)
    fam = S.families(int(layers))
    cut = {c: (a, b) for c, a, b in ranges if c in v100}
    bad = [f"{c} {a}-{b - 1}" for c, (a, b) in cut.items() if any(int(x) in set(int(y) for y in S.PLE_LAYERS) for x in range(a, b))]
    if bad:
        raise RuntimeError(f"the chain would give a PLE layer to {', '.join(bad)}")
    qsa = {c: [l for l in range(a, b) if fam[l]] for c, (a, b) in cut.items()}
    src = (f"the boot's layer-bound cut (formhp-pf2b-bootcut-1202): the 5090 first, then "
           f"{', '.join((f'{c} {sizes[c]}' if (c in v100 or c in seps) else f'{c} (what it holds at each episode; {sizes[c]} at the deepest)') for c in partners)}"
           f" -- a V100 at the size of the planner's nominal episode{f' (planned at prefix {int(used_prefix)})' if used_prefix else ''}, between two V100 a CUDA "
           f"partner card at what it holds at the boot's deepest episode -- of {tried} assignment(s) the one with the most layers there"
           f"{' (' + '; '.join(said[c] for c in seps if c in said) + ')' if any(c in said for c in seps) else ''}; "
           f"V100 QSA layer(s) {({c: q for c, q in qsa.items() if q}) or 'none'}; nothing of a V100's range stands for good"
           f"{'; no stage: ' + ', '.join(f'{c} ({w})' for c, w in left.items()) if left else ''}; {BOOT_LB_ENV}=0 = the planner's nominal chain as before")
    order = tuple((c, int(sizes[c]) if (c in v100 or c in seps) else 0) for c in partners)
    return LbCut(order=order, ranges=tuple((c, int(a), int(b)) for c, a, b in ranges), v100=cut, left=left, src=src)


def lb_cut(width: Optional[int] = None, reqs: Optional[int] = None, prefix0: Optional[int] = None) -> Tuple[Optional[LbCut], str]:
    """(the boot's derived layer-bound cut, "") or (None, why): None with ``FIXED_CUT`` set (the token decides), the switch off, or while this process has
    no boot plan / runner yet. Only a derived cut is remembered (a later ask tries again). Never raises."""
    LB_STATS["asked"] += 1
    if str(os.environ.get(FIXED_CUT_ENV, "") or "").strip():
        return None, f"{FIXED_CUT_ENV} is set"
    if not boot_lb_on():
        return None, f"{BOOT_LB_ENV}=0"
    try:
        W = int(width) if width else _int_env(FIXED_W_ENV, DEFAULT_W)
        P0 = int(prefix0) if prefix0 else _int_env(FIXED_PREFIX_ENV, DEFAULT_PREFIX)
        R = int(reqs) if reqs else boot_reqs(W, P0)
        key = f"{W}|{P0}|{R}|{os.environ.get(FIXED_V100_FREE_ENV, '')}"
        with _LOCK:
            if _LB["key"] == key and _LB["cut"] is not None:
                return _LB["cut"], ""
        mr = _runner()
        if mr is None:
            return None, "this process has not noted its model runner yet"
        ing = plan_ingredients()
        if ing is None:
            return None, "this process has no boot plan yet"
        import types

        from flliper.srt import formhp_pf2b_lbswap as LS

        chain, used, last = None, P0, ""
        while chain is None:                                       # the planner's own depth model may have no stage plan at the boot's depth: the next shallower one
            try:
                chain = planned_chain(W, R, used, live=False)
            except RuntimeError as exc:
                last = str(exc)
                if used <= DEFAULT_PREFIX:
                    return None, f"the planner's nominal episode has no stage plan down to prefix {DEFAULT_PREFIX} ({last[:140]})"
                used = max(DEFAULT_PREFIX, used // 2)
        shape = LS.episode_shape(types.SimpleNamespace(prefix0=P0, tokens=W * NOMINAL_MBS, width=W, requests=R), mr, getattr(mr, "model", None), R)
        if shape is None:
            return None, "the pools' geometry is not readable from this process' runner"
        cut = derive_lb_cut(chain, shape, ing, used_prefix=(used if used != P0 else 0))
        with _LOCK:
            _LB.update(key=key, cut=cut)
        LB_STATS["derived"] += 1
        logger.info("%s LB-CUT derived: %s -- %s", MARK, "".join(f"{c}[{a},{b})" for c, a, b in cut.ranges), cut.src)
        return cut, ""
    except Exception as exc:  # noqa: BLE001 -- named; the caller keeps the way of before
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"


def fixed_chain(width: int, reqs: int, prefix0: int) -> Tuple[Optional[List[Tuple[str, int, int]]], str]:
    """(the fixed chain, source line) -- the token first, else the planner's nominal chain; (None, why) when there is neither or no V100 holds a range. Computed ONCE per
    boot and parameter set (both V100 seats must see one split)."""
    key = f"{os.environ.get(FIXED_CUT_ENV, '')}|{width}|{reqs}|{prefix0}|{os.environ.get(FIXED_V100_FREE_ENV, '')}"
    with _LOCK:
        if _CACHE["key"] == key:
            return _CACHE["cut"], _CACHE["why"]
    chain: Optional[List[Tuple[str, int, int]]] = None
    try:
        raw = str(os.environ.get(FIXED_CUT_ENV, "") or "").strip()
        if raw:
            chain, src = chain_of_cut(parse_cut(raw)), f"{FIXED_CUT_ENV}={raw}"
        else:
            lb, lb_why = lb_cut(width, reqs, prefix0)
            if lb is not None:
                # (468) the V100 ranges of the boot's layer-bound cut, as a chain with the host in the gaps -- the form of the token's chain
                chain, src = chain_of_cut(dict(lb.v100)), lb.src
            else:
                chain = planned_chain(width, reqs, prefix0)
                src = (f"the planner's nominal episode (W={width} reqs={reqs} prefix0={prefix0}, V100 free assumed {os.environ.get(FIXED_V100_FREE_ENV, '') or DEFAULT_V100_FREE_MIB} MiB, "
                       f"no V100 QSA; no layer-bound boot cut: {lb_why})")
        from flliper.srt.formhp_pf2b_program import is_external as _is_ext2   # formhp-pf2b-world-1121

        if not any(_is_ext2(c) for c, _a, _b in chain):
            chain, src = None, f"{src}: no V100 holds a range"
    except Exception as exc:  # noqa: BLE001 -- named; the seats then keep the old refusal
        chain, src = None, f"no fixed cut: {type(exc).__name__}: {str(exc)[:160]}"
    with _LOCK:
        _CACHE.update(key=key, cut=chain, why=src)
    logger.info("%s fixed cut %s -- source: %s", MARK, "".join(f"{c}[{a},{b})" for c, a, b in (chain or ())) or "none", src)
    return chain, src


#: (308) the boot spec carries the DFLASH capture layers of the seat's range (default ON; 0 = a boot spec without aux, as before)
BOOT_AUX_ENV = "FLLIPER_FORMHP_PF2B_BOOT_AUX"


def boot_aux_ids(ids: Any) -> Tuple[int, ...]:
    """(308) The capture ids the boot spec is built with: the host's registered DFLASH capture ids (``formhp_pf2b_boot.register_model``), sorted --
    empty when the model has none, the ids are not known, or the switch is off."""
    if str(os.environ.get(BOOT_AUX_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return ()
    try:
        return tuple(sorted({int(i) for i in (ids or ())}))
    except Exception:  # noqa: BLE001 -- ids of an unknown shape: a boot spec without aux, as before
        return ()


def boot_spec_for_rank(geometry: Any, rank: int, *, width: Optional[int] = None, reqs: Optional[int] = None, prefix0: Optional[int] = None) -> Tuple[Optional[Dict[str, Any]], str]:
    """(the spec dict of the V100 seat ``rank``, "") or (None, why). ``geometry`` = the host's exchange geometry (the handshake's). Never raises."""
    try:
        from flliper.srt import formhp_pf2b_boot as BT
        from flliper.srt import formhp_pf2b_compute_1cat as C1
        from flliper.srt import formhp_pf2b_exec as EX
        from flliper.srt import formhp_pf2b_order as OR
        from flliper.srt import formhp_pf2b_program as PG
        from flliper.srt import formhp_pf2b_regions as RG

        W = int(width) if width else _int_env(FIXED_W_ENV, DEFAULT_W)
        P0 = int(prefix0) if prefix0 else _int_env(FIXED_PREFIX_ENV, DEFAULT_PREFIX)
        R = int(reqs) if reqs else boot_reqs(W, P0)
        names = {int(v): str(k) for k, v in PG.RANKS.items()}
        card = names.get(int(rank))
        if card is None:
            return None, f"rank {rank} is no card of the form ({sorted(names)})"
        chain, src = fixed_chain(W, R, P0)
        if chain is None:
            return None, src
        if card not in {c for c, _a, _b in chain}:
            return None, f"the fixed cut gives {card} no range ({src})"
        # nominal episode extent: whole micro-batches (no tail width: the boot captures [W, n] for n = 1..R only), the prefix the page tables / RoPE are sized for
        # formhp-pf2b-bootaux-1128 (308): the boot spec names the DFLASH capture layers of the seat's range exactly like every episode's ARM spec
        # (formhp_pf2b_exec: the order's aux = bool(aux ids); the V100's ARM: plan_regions(aux_layers=ids), offer["dflash_layers"]) -- the capture
        # is BAKED into the layer's graph (formhp_pf2b_compute_1cat "stage.aux"), so V100Stage.fit_reason refuses an episode whose capture layers
        # differ from the boot's. The spec was built with aux=False: unseen while no V100 range held one of the ids. Z1D80 (d25530bf3b),
        # the first cut with a capture layer on a V100 (v100b [24,28), ids [5, 15, 25, 35, 45]): "card=v100b episode=1 ARM refused: ... StageRefused:
        # warm rewire refused: aux capture layers differ" -- every episode of the boot would have run today's path.
        aux_ids = boot_aux_ids(BT._HOST.get("aux_ids"))
        order = OR.order_from_plan(chain, W, 2, episode=0, max_reqs=R, kv_depth=4, prefix0=P0, rest_tokens=W * NOMINAL_MBS, aux=bool(aux_ids))
        mine = order.mine(int(rank))
        if not mine:
            return None, f"{card} holds no segment of the chain {chain}"
        ms = BT.all_owner_geometry(geometry)
        padded, _pad = EX.link_segments(order.plan_segments())
        tpw = sum(1 for k in PG.RANKS if not PG.is_external(k))     # the TP cards (5090 + the 3080s) are the ranks below the V100 seats (formhp_pf2b_program.RANKS)
        owners = tuple(sorted({int(geometry.host_rank), *(int(p) for p in geometry.peers)} | set(range(tpw))))
        rp = RG.plan_regions(ms, padded, PG.HandoffLayout(width=W, depth=2), ranks=PG.RANKS, tp_world=tpw, host=EX.HOST, kv_depth=4, requests=R,
                             qsa=EX._qsa_layers(max(b for _c, _a, b in order.plan_segments())), aux_layers=tuple(aux_ids), owners=owners)
        # (268) the model facts (the GDN norm's gate, ...) ride in the boot spec like in every episode spec: the boot capture BAKES the gate
        _facts = BT.host_model_facts()
        offer: Dict[str, Any] = {"model": _facts} if _facts else {}
        if aux_ids:
            offer["dflash_layers"] = list(aux_ids)     # (308) as the ARM's offer: only THESE layers of the segment are capture layers
        d = C1.spec_dict_of_segment(order, mine[0], int(rank), rp, offer)
        if aux_ids and d.get("aux"):
            logger.info("%s rank %s: the boot spec bakes the DFLASH capture of layer(s) %s (the model's capture ids %s; %s=0 = a boot spec without, "
                        "as before (308))", MARK, rank, list(d["aux"]["layers"]), list(aux_ids), BOOT_AUX_ENV)
        C1.StageSpec.from_dict(d)                      # the peer builds it the same way: a spec that does not stand here must not travel
        return d, ""
    except Exception as exc:  # noqa: BLE001 -- a seat without a spec keeps the old named refusal; the cause is on the line below
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
        logger.warning("%s rank %s: no boot spec could be built (%s) -- the seat keeps the named refusal 'no boot spec'", MARK, rank, why)
        return None, why


def reset_for_tests() -> None:
    _RUNNER["ref"] = None
    _LB.update(key=None, cut=None)
    with _LOCK:
        _CACHE.update(key=None, cut=None, why="")
